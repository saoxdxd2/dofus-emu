"""Harvest the 8 per-account encounter-training pair kernels after they finish.

Post-launch pipeline for the bundles ``tools/launch_pairs.py`` pushed (one
Kaggle account per class pair, slot -> username/class-pair map reused from
that module): poll every slot's kernel status, snapshot live logs, pull
outputs to real disk, inventory what landed, and optionally run the paired
policy-vs-heuristic eval per checkpoint.

Run (from anywhere; paths below resolve from this file):
  python3 dofus-network/tools/harvest_kernels.py status
  python3 dofus-network/tools/harvest_kernels.py status 0 3
  python3 dofus-network/tools/harvest_kernels.py --dry-run status
  python3 dofus-network/tools/harvest_kernels.py logs 0 --seconds 30
  python3 dofus-network/tools/harvest_kernels.py pull 3
  python3 dofus-network/tools/harvest_kernels.py eval 0 --boards 32

Auth model (mirrors ``tools/kaggle_fallback.sh``'s ``kaggle_as`` exactly):
slot 0 is the primary account and runs plain ``kaggle`` (default
``~/.kaggle/access_token``); slots 1-7 run through the helper as
``kaggle_as <slot>`` (slot 1 = ``access_token_fallback``, slots 2-7 =
``access_token_fallback<N>``). No token is ever read or printed here -- the
helper reads the token file itself.

Outputs land on real disk under ``/home/sao/kaggle-out/slot<N>/`` by
default. ``/tmp`` on this host is a nearly-full tmpfs, so out-roots under
``/tmp``/``/var/tmp`` are refused unless ``--allow-tmp`` is passed
explicitly (tests/emergencies only). ``pull`` writes ``inventory.json``
(pkls/reports/logs/other with byte sizes) next to the pulled files;
``logs`` writes ``logs.txt``; ``eval`` appends one JSON row per checkpoint
to ``paired_eval.jsonl`` in the slot dir.

``logs`` uses ``kernels logs -f`` (replay + live tail), never plain
``kernels logs``: the plain form does not reliably replay a finished or
running session the way ``-f`` does. The snapshot runs for ``--seconds``
seconds, is killed, and only the last ``--tail-lines`` lines are kept.

``eval`` is opt-in (separate subcommand, never part of status/pull). The
``compare_policies.py`` CLI only accepts ``--policy name=ckpt.pkl`` -- its
heuristic is the *opponent*, there is no heuristic-as-player arm -- so this
tool implements that arm internally (the same construction as the
harvest-smoke ``/tmp/opencode/w49-harvestsmoke/heuristic_arm.py`` pattern:
``cp.load_boards``/``cp.rollout``/``cp.summarize``/``cp.paired`` verbatim,
plus one rollout where team 0 plays ``heuristic_actions``; no ``/tmp``
import). Boards per checkpoint come from the dataset pack matching the
checkpoint's class/tier (``enc_<class>_<tier>.npz``, falling back to
``enc_<class>_default.npz``) under
``kaggle/encounter_training/dataset/``. Eval imports
``compare_policies``/``combat`` lazily, so status/logs/pull and ``--dry-run``
stay light stdlib-only operations.

``--dry-run`` (before or after the subcommand) prints the exact kaggle
command per slot and executes nothing. Per-slot auth/not-found failures are
reported as rows/errors for that slot and never abort the remaining slots;
``status`` exits 0 once a table was produced, 1 only if every slot failed
to answer. Single-slot subcommands (logs/pull/eval) exit 1 on their slot's
failure, 2 on usage/guard errors.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

THIS = Path(__file__).resolve()
TOOLS = THIS.parent
NETWORK = TOOLS.parent
REPO_ROOT = NETWORK.parent
FALLBACK_SH = TOOLS / "kaggle_fallback.sh"
DEFAULT_OUT_ROOT = Path("/home/sao/kaggle-out")
DEFAULT_DATASET_DIR = NETWORK / "kaggle" / "encounter_training" / "dataset"
TMP_ROOTS = (Path("/tmp"), Path("/var/tmp"))

# Slot map is owned by launch_pairs.py; reuse it so the two tools cannot
# drift. Fallback constants keep this tool runnable if that import breaks.
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
try:
    import launch_pairs as _launch_pairs

    PAIRS = _launch_pairs.PAIRS
    KNOWN_USERNAMES = _launch_pairs.KNOWN_USERNAMES
    KERNEL_SLUG = _launch_pairs.KERNEL_SLUG
except Exception:  # pragma: no cover - launch_pairs is stdlib-only sibling
    PAIRS = [
        ("bellaphone", "cra"),
        ("ecaflip", "eniripsa"),
        ("enutrof", "feca"),
        ("foggernaut", "iop"),
        ("masqueraider", "osamodas"),
        ("pandawa", "rogue"),
        ("sacrier", "sadida"),
        ("sram", "xelor"),
    ]
    KNOWN_USERNAMES = {
        0: "tajdinenizar", 1: "uzumakihh", 2: "areyouoknn", 3: "saofrvpn",
        4: "nizartajdine", 5: "nuzartg", 6: "nephissunny", 7: "ghjkfh",
    }
    KERNEL_SLUG = "dofusfarm-encounter-training"

ALL_CLASSES = [c for pair in PAIRS for c in pair]
# Tool-written artifacts inside a slot dir: never inventoried as outputs.
INVENTORY_EXCLUDE = {"inventory.json", "paired_eval.jsonl"}
KNOWN_STATUSES = (
    "COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCELLED", "FAILED",
    "PREPARING", "PENDING",
)


# --------------------------------------------------------------------------
# Slots, kernel refs, auth shapes, command construction
# --------------------------------------------------------------------------

def parse_slot(value) -> int:
    """Slot int from ``3`` or ``slot3``; argparse type / pure helper."""
    s = str(value).strip()
    if s.lower().startswith("slot"):
        s = s[4:]
    try:
        slot = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"slot must be an int 0..{len(PAIRS) - 1} (or slot<N>): {value!r}")
    if not 0 <= slot < len(PAIRS):
        raise argparse.ArgumentTypeError(
            f"slot out of range 0..{len(PAIRS) - 1}: {value!r}")
    return slot


def kernel_ref(slot: int) -> str:
    parse_slot(slot)
    return f"{KNOWN_USERNAMES[slot]}/{KERNEL_SLUG}"


def auth_mode(slot: int) -> str:
    """``primary`` for slot 0 (default token), else ``fallback``."""
    return "primary" if parse_slot(slot) == 0 else "fallback"


def auth_description(slot: int) -> str:
    slot = parse_slot(slot)
    if slot == 0:
        return "primary (~/.kaggle/access_token)"
    fname = ("access_token_fallback" if slot == 1
             else f"access_token_fallback{slot}")
    return f"fallback via kaggle_as {slot} (~/.kaggle/{fname})"


def kaggle_argv(slot: int, kaggle_args) -> list[str]:
    """Exact execution argv for one kaggle call as ``slot``.

    Slot 0 runs plain ``kaggle`` (primary token; this is what
    ``kaggle_as 0`` in kaggle_fallback.sh does). Slots 1-7 source the
    fallback helper and run ``kaggle_as <slot>`` so the per-slot token
    file is read by the helper, never by this tool.
    """
    slot = parse_slot(slot)
    args = [str(a) for a in kaggle_args]
    if slot == 0:
        return ["kaggle", *args]
    inner = f"source {shlex.quote(str(FALLBACK_SH))}; kaggle_as {slot} {shlex.join(args)}"
    return ["bash", "-c", inner]


def format_command(argv) -> str:
    return shlex.join([str(a) for a in argv])


def status_command(slot: int) -> list[str]:
    return kaggle_argv(slot, ["kernels", "status", kernel_ref(slot)])


def logs_command(slot: int) -> list[str]:
    return kaggle_argv(slot, ["kernels", "logs", "-f", kernel_ref(slot)])


def pull_command(slot: int, out_dir: Path, force: bool = False) -> list[str]:
    args = ["kernels", "output", kernel_ref(slot), "-p", str(out_dir)]
    if force:
        args.append("-o")
    return kaggle_argv(slot, args)


def _print_command(argv, note: str | None = None) -> None:
    if note:
        print(f"# {note}")
    print(format_command(argv))


def run_kaggle(slot: int, kaggle_args, timeout: float = 120) -> subprocess.CompletedProcess:
    """Run one kaggle call as ``slot``; never raises on nonzero exit/timeout."""
    argv = kaggle_argv(slot, kaggle_args)
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return subprocess.CompletedProcess(
            argv, 124, out, f"{err}\ntimed out after {timeout}s".strip())
    except OSError as exc:
        return subprocess.CompletedProcess(argv, 127, "", f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------
# Out-dir guard (real disk only)
# --------------------------------------------------------------------------

def resolve_out_root(value, allow_tmp: bool = False) -> Path:
    """Resolved out root; refuses /tmp trees (near-full tmpfs) by default."""
    root = Path(value).expanduser().resolve()
    if not allow_tmp:
        for tmp in TMP_ROOTS:
            try:
                root.relative_to(tmp.resolve())
            except ValueError:
                continue
            raise ValueError(
                f"refusing out dir under {tmp} (tmpfs, nearly full): {root}; "
                f"use {DEFAULT_OUT_ROOT} or pass --allow-tmp explicitly")
    return root


def slot_dir_for(out_root: Path, slot: int) -> Path:
    slot = parse_slot(slot)
    d = out_root / f"slot{slot}"
    if d.parent != out_root:
        raise ValueError(f"refusing unexpected slot dir: {d}")
    return d


# --------------------------------------------------------------------------
# Status parsing / failure classification
# --------------------------------------------------------------------------

def parse_kernel_status(text: str) -> str:
    """Extract the status word from `kernels status` output.

    Live shape: ``<ref> has status "KernelWorkerStatus.ERROR"`` -- take the
    suffix after the last dot. Falls back to a bare status keyword, then to
    the first non-empty line (truncated).
    """
    t = text or ""
    m = re.search(r'has status\s+"?([^"\s]+)"?', t)
    if m:
        return m.group(1).rsplit(".", 1)[-1].upper()
    m = re.search(r"\b(" + "|".join(KNOWN_STATUSES) + r")\b", t.upper())
    if m:
        return m.group(1)
    for line in t.splitlines():
        line = line.strip()
        if line:
            return line[:80]
    return "UNKNOWN"


def classify_failure(returncode: int, stdout: str = "", stderr: str = "") -> str:
    """``OK`` / ``AUTH-FAIL`` / ``NOT-FOUND`` / ``ERROR`` for one slot call."""
    if returncode == 0:
        return "OK"
    text = f"{stdout or ''}\n{stderr or ''}"
    low = text.lower()
    if any(s in low for s in ("401", "unauthorized", "invalid token",
                              "access token", "authentication failed",
                              "no token file")):
        return "AUTH-FAIL"
    if any(s in low for s in ("cannot access kernel", "wrong kernel slug",
                              "404", "does not exist", "no such kernel",
                              "kernel not found")):
        return "NOT-FOUND"
    if "403" in low or "permission" in low and "denied" in low:
        return "AUTH-FAIL"
    return "ERROR"


def _first_line(*texts: str) -> str:
    for t in texts:
        for line in (t or "").splitlines():
            line = line.strip()
            if line:
                return line[:120]
    return ""


# --------------------------------------------------------------------------
# Logs snapshot / tail trimming
# --------------------------------------------------------------------------

def trim_tail_lines(text: str, max_lines: int | None) -> str:
    """Last ``max_lines`` lines of ``text`` (``None``/``0`` = keep all)."""
    if not text or not max_lines or max_lines <= 0:
        return text or ""
    lines = text.splitlines(keepends=True)
    if len(lines) <= max_lines:
        return text
    return "".join(lines[-max_lines:])


def _safe_proc_kill(proc) -> None:
    kill = getattr(proc, "kill", None)
    if not callable(kill):
        return
    try:
        kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _kill_process_group(proc, pgid=None) -> None:
    """SIGKILL ``proc``'s whole process group; never raises for gone groups.

    Slots 1-7 launch as ``bash -c 'source ...; kaggle_as N ...'``, so
    ``proc`` is only the bash wrapper: killing just it orphans the kaggle
    child, which keeps the stdout pipe open and blocks the follow-up
    ``communicate()`` on a live kernel. The group kill takes wrapper and
    child together. ``pgid`` may be passed when the leader was already
    reaped (normal-exit sweep): under ``start_new_session=True`` the
    group id is the leader's pid, captured at launch before any reap
    makes ``os.getpgid(pid)`` fail. Test fakes without a pid (or without
    a session of their own) fall back to ``proc.kill()``.
    """
    if pgid is None:
        pid = getattr(proc, "pid", None)
        if pid is None:
            _safe_proc_kill(proc)
            return
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError, OSError):
            _safe_proc_kill(proc)
            return
        if pgid != pid:
            # Not a session leader (factory ignored start_new_session):
            # that pgid is the caller's own group — never killpg it.
            _safe_proc_kill(proc)
            return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        _safe_proc_kill(proc)


def snapshot_logs(argv, seconds: float = 30, tail_lines: int | None = 1000,
                  popen_factory=subprocess.Popen):
    """Run ``kernels logs -f`` for ``seconds``, kill it, return (rc, tail).

    ``-f`` replays the log then tails live; a still-running kernel never
    exits on its own, so the timeout/kill is the snapshot boundary. A
    finished kernel may exit quickly with the full replay in stdout.
    The child runs in its own session (``start_new_session=True``) so the
    timeout path can SIGKILL the whole process group — the bash wrapper
    is only the leader; the kaggle child holding the stdout pipe must
    die with it, or the reap ``communicate()`` blocks on the live tail.
    The normal-exit path sweeps the group too, for grandchildren the
    wrapper left behind. Returns ``(returncode, trimmed_text)``.
    """
    proc = popen_factory(argv, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1,
                         start_new_session=True)
    # start_new_session=True makes the leader its own group leader, so
    # pid == pgid; capture now — after a normal exit/reap getpgid(pid)
    # would fail even if grandchildren linger in the group. A factory
    # that ignored start_new_session leaves proc in the caller's group:
    # verify instead of trusting pid, and fall back to proc.kill().
    pgid = getattr(proc, "pid", None)
    if pgid is not None:
        try:
            actual_pgid = os.getpgid(pgid)
        except (ProcessLookupError, PermissionError, OSError):
            actual_pgid = pgid  # fast exit under start_new_session: pid is pgid
        if actual_pgid != pgid:
            pgid = None
    try:
        out, _ = proc.communicate(timeout=seconds)
        rc = proc.returncode if proc.returncode is not None else 0
        _kill_process_group(proc, pgid=pgid)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc, pgid=pgid)
        out, _ = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -9
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return rc, trim_tail_lines(out or "", tail_lines)


# --------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------

def inventory_kind(rel_path: str) -> str:
    name = Path(rel_path).name
    if name.startswith("report_") and name.endswith(".json"):
        return "report"
    if name.endswith(".pkl"):
        return "checkpoint"
    if name.endswith((".log", ".txt")):
        return "log"
    return "other"


def inventory_from_entries(slot: int, entries, pulled_at: str | None = None) -> dict:
    """Inventory dict from ``(relative_path, size_bytes)`` pairs.

    Tool artifacts (inventory.json / paired_eval.jsonl) are excluded.
    Files are sorted by path; counts/total are over the kept entries.
    """
    slot = parse_slot(slot)
    files = []
    for rel, size in entries:
        rel = str(rel)
        if Path(rel).name in INVENTORY_EXCLUDE:
            continue
        files.append({"path": rel, "size_bytes": int(size),
                      "kind": inventory_kind(rel)})
    files.sort(key=lambda f: f["path"])
    counts: dict[str, int] = {}
    for f in files:
        counts[f["kind"]] = counts.get(f["kind"], 0) + 1
    return {
        "slot": slot,
        "kernel": kernel_ref(slot),
        "classes": list(PAIRS[slot]),
        "pulled_at": pulled_at or datetime.now(timezone.utc).isoformat(),
        "total_bytes": sum(f["size_bytes"] for f in files),
        "counts": counts,
        "files": files,
    }


def build_inventory(slot: int, slot_dir: Path,
                    pulled_at: str | None = None) -> dict:
    slot_dir = Path(slot_dir)
    entries = []
    if slot_dir.is_dir():
        for p in sorted(slot_dir.rglob("*")):
            if p.is_file():
                entries.append((str(p.relative_to(slot_dir)), p.stat().st_size))
    return inventory_from_entries(slot, entries, pulled_at=pulled_at)


def find_checkpoints(slot_dir: Path) -> list[Path]:
    slot_dir = Path(slot_dir)
    if not slot_dir.is_dir():
        return []
    return sorted(p for p in slot_dir.rglob("*.pkl") if p.is_file())


# --------------------------------------------------------------------------
# Eval: boards-pack mapping + heuristic-as-player arm (lazy heavy imports)
# --------------------------------------------------------------------------

def boards_pack_for_checkpoint(ckpt, dataset_dir=None) -> Path | None:
    """Dataset pack for a checkpoint file name, or None if unmappable.

    ``encounter_policy_<class>_<tier>.pkl`` -> ``enc_<class>_<tier>.npz`` if
    present, else ``enc_<class>_default.npz``. Unknown class -> None
    (refusing to eval a checkpoint on the wrong class's boards).
    """
    dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    stem = Path(ckpt).stem
    if stem.startswith("encounter_policy_"):
        stem = stem[len("encounter_policy_"):]
    cls = next((c for c in sorted(ALL_CLASSES, key=len, reverse=True)
                if stem == c or stem.startswith(c + "_")), None)
    if cls is None:
        return None
    exact = dataset_dir / f"enc_{stem}.npz"
    if exact.is_file():
        return exact
    default = dataset_dir / f"enc_{cls}_default.npz"
    return default if default.is_file() else None


def lean_summary(summary: dict) -> dict:
    """Summary rows for paired_eval.jsonl: headline rates only, no per-mob."""
    keep = ("boards", "win", "loss", "undecided", "mean_rounds",
            "mean_hp_differential", "obs_width", "layout")
    return {k: summary[k] for k in keep if k in summary}


def append_eval_row(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _load_eval_stack():
    """Lazy import of compare_policies/combat (numpy+env; heavy, CPU-pinned)."""
    for k, v in (("DOFUS_FIGHT_BACKEND", "numpy"), ("JAX_PLATFORMS", "cpu"),
                 ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
                 ("OMP_NUM_THREADS", "2"),
                 ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")):
        os.environ.setdefault(k, v)
    for p in (str(TOOLS), str(NETWORK)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np  # noqa: F401  (re-exported via namespace below)
    import compare_policies as cp
    from combat.encounter.backend import XP
    from combat.encounter.checkpoint import load_params_config
    from combat.encounter.env import Config, initial_state, step
    from combat.encounter.heuristic import heuristic_actions

    return SimpleNamespace(cp=cp, XP=XP, load_params_config=load_params_config,
                           Config=Config, initial_state=initial_state,
                           step=step, heuristic_actions=heuristic_actions,
                           np=np)


def _heuristic_rollout(stack, spec, tables, cfg, steps):
    """Team 0 plays heuristic_actions on every actor (heuristic vs heuristic).

    Equivalent of the harvest-smoke heuristic_arm.py arm, generalized off
    its hard-coded cases: same full-board state/step as cp.rollout, player
    actions from the heuristic instead of a policy.
    """
    np = stack.np
    state = stack.initial_state(spec, tables, cfg)
    for _ in range(steps):
        if bool(np.asarray(state["done"]).all()):
            break
        acts = stack.heuristic_actions(state, tables, cfg)
        acts = {k: stack.XP.asarray(np.asarray(acts[k]))
                for k in ("move", "spell", "target")}
        state = stack.step(state, acts, tables, cfg)
    winner = np.asarray(state["winner"])
    hp = np.asarray(state["hp"])
    max_hp = np.asarray(state["max_hp"])
    alive = np.asarray(state["alive"])
    return {
        "winner": winner,
        "round": np.asarray(state["round"]),
        "player_hp_frac": hp[:, 0] / np.maximum(max_hp[:, 0], 1.0),
        "enemy_hp_frac": ((hp[:, 1:] * alive[:, 1:]).sum(axis=1)
                          / np.maximum((max_hp[:, 1:] * alive[:, 1:]), 1.0)),
        "boards": int(winner.size),
    }


def run_eval_checkpoint(stack, ckpt: Path, pack: Path, boards_n: int) -> dict:
    """One checkpoint vs the heuristic arm on ``pack`` (paired by construction)."""
    cp = stack.cp
    cfg = stack.Config(max_rounds=24, sequential_casts=True)
    spec, tables, monster_ids = cp.load_boards(Path(pack), boards_n)
    steps = 4 * cfg.max_rounds * cfg.n_actors
    params, _saved = stack.load_params_config(Path(ckpt))
    params = cp.as_xp(params)
    pol = cp.rollout(params, spec, tables, cfg, "heuristic", "greedy",
                     seed=991, steps=steps)
    heur = _heuristic_rollout(stack, spec, tables, cfg, steps)
    boss = spec.get("boss")
    return {
        "checkpoint": Path(ckpt).name,
        "boards_path": str(pack),
        "boards": int(boards_n),
        "policy": lean_summary(cp.summarize(pol, monster_ids, boss=boss)),
        "heuristic": lean_summary(cp.summarize(heur, monster_ids, boss=boss)),
        "paired_policy_minus_heuristic": cp.paired(pol, heur),
    }


# --------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------

def cmd_status(slots: list[int], dry_run: bool) -> int:
    if dry_run:
        for slot in slots:
            _print_command(status_command(slot),
                           note=f"slot{slot} {kernel_ref(slot)} "
                                f"classes={','.join(PAIRS[slot])} "
                                f"auth={auth_description(slot)}")
        return 0
    rows = []
    answered = 0
    for slot in slots:
        res = run_kaggle(slot, ["kernels", "status", kernel_ref(slot)],
                         timeout=120)
        if res.returncode == 0:
            answered += 1
            status = parse_kernel_status(res.stdout)
            detail = ""
        else:
            status = classify_failure(res.returncode, res.stdout, res.stderr)
            detail = _first_line(res.stderr, res.stdout)
        rows.append((slot, status, detail))
    print(f"{'slot':>4}  {'user':<16} {'classes':<24} {'auth':<9} "
          f"{'status':<12} detail")
    for slot, status, detail in rows:
        print(f"{slot:>4}  {KNOWN_USERNAMES[slot]:<16} "
              f"{','.join(PAIRS[slot]):<24} {auth_mode(slot):<9} "
              f"{status:<12} {detail}")
    return 0 if answered else 1


def cmd_logs(slot: int, seconds: float, tail_lines: int, out_root: Path,
             allow_tmp: bool, out_file, dry_run: bool) -> int:
    slot_dir = slot_dir_for(out_root, slot)
    dest = Path(out_file).expanduser() if out_file else slot_dir / "logs.txt"
    argv = logs_command(slot)
    if dry_run:
        _print_command(argv, note=f"slot{slot} {kernel_ref(slot)} "
                                  f"auth={auth_description(slot)} "
                                  f"(snapshot {seconds}s, tail {tail_lines} "
                                  f"lines -> {dest})")
        return 0
    if seconds <= 0:
        print("--seconds must be > 0", file=sys.stderr)
        return 2
    try:
        resolve_out_root(out_root, allow_tmp=allow_tmp)
        if out_file:
            resolve_out_root(dest.parent, allow_tmp=allow_tmp)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    rc, text = snapshot_logs(argv, seconds=seconds, tail_lines=tail_lines)
    header = (f"# slot{slot} {kernel_ref(slot)}\n"
              f"# cmd: {format_command(argv)}\n"
              f"# snapshot_seconds: {seconds} rc: {rc}\n")
    dest.write_text(header + text, encoding="utf-8")
    print(f"slot{slot}: wrote {dest} ({len(text.splitlines())} log lines, rc={rc})")
    if rc != 0 and not text.strip():
        print(f"slot{slot}: logs failed ({classify_failure(rc, text)}); "
              f"see {dest}", file=sys.stderr)
        return 1
    return 0


def cmd_pull(slot: int, out_root: Path, force: bool, dry_run: bool) -> int:
    slot_dir = slot_dir_for(out_root, slot)
    argv = pull_command(slot, slot_dir, force=force)
    if dry_run:
        _print_command(argv, note=f"slot{slot} {kernel_ref(slot)} "
                                  f"auth={auth_description(slot)} "
                                  f"-> {slot_dir} (+ inventory.json)")
        return 0
    slot_dir.mkdir(parents=True, exist_ok=True)
    res = run_kaggle(slot, ["kernels", "output", kernel_ref(slot),
                            "-p", str(slot_dir)] + (["-o"] if force else []),
                     timeout=900)
    if res.stdout:
        print(res.stdout, end="" if res.stdout.endswith("\n") else "\n")
    if res.returncode != 0:
        print(f"slot{slot}: pull failed rc={res.returncode} "
              f"({classify_failure(res.returncode, res.stdout, res.stderr)}): "
              f"{_first_line(res.stderr, res.stdout)}", file=sys.stderr)
        return 1
    inv = build_inventory(slot, slot_dir)
    inv_path = slot_dir / "inventory.json"
    inv_path.write_text(json.dumps(inv, indent=1) + "\n", encoding="utf-8")
    print(f"slot{slot}: pulled to {slot_dir} "
          f"checkpoints={inv['counts'].get('checkpoint', 0)} "
          f"reports={inv['counts'].get('report', 0)} "
          f"files={len(inv['files'])} bytes={inv['total_bytes']} "
          f"-> {inv_path}")
    return 0


def cmd_eval(slot: int, out_root: Path, boards_n: int, dataset_dir,
             dry_run: bool) -> int:
    slot_dir = slot_dir_for(out_root, slot)
    ckpts = find_checkpoints(slot_dir)
    if dry_run:
        if not ckpts:
            print(f"# slot{slot}: no .pkl checkpoints in {slot_dir}; "
                  f"would eval each vs heuristic arm (boards={boards_n})")
            return 0
        for ckpt in ckpts:
            pack = boards_pack_for_checkpoint(ckpt, dataset_dir)
            print(f"# slot{slot} checkpoint={ckpt} "
                  f"boards_pack={pack} boards={boards_n} "
                  f"(policy vs heuristic-as-player, greedy, paired)")
        return 0
    if not ckpts:
        print(f"slot{slot}: no .pkl checkpoints in {slot_dir} "
              f"(pull first?)", file=sys.stderr)
        return 1
    try:
        stack = _load_eval_stack()
    except Exception as exc:
        print(f"slot{slot}: eval stack import failed: {exc!r}",
              file=sys.stderr)
        return 1
    rows_path = slot_dir / "paired_eval.jsonl"
    failures = 0
    for ckpt in ckpts:
        row = {"slot": slot, "kernel": kernel_ref(slot),
               "ts": datetime.now(timezone.utc).isoformat(),
               "checkpoint": ckpt.name}
        pack = boards_pack_for_checkpoint(ckpt, dataset_dir)
        try:
            if pack is None:
                raise ValueError(
                    f"no boards pack for {ckpt.name} under {dataset_dir}")
            t0 = time.time()
            row.update(run_eval_checkpoint(stack, ckpt, pack, boards_n))
            row["seconds"] = round(time.time() - t0, 1)
        except Exception as exc:
            failures += 1
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"slot{slot} {ckpt.name}: FAIL {row['error']}",
                  file=sys.stderr)
        else:
            pol, heur = row["policy"], row["heuristic"]
            gap = row["paired_policy_minus_heuristic"]["win_rate_gap"]
            print(f"slot{slot} {ckpt.name}: policy win={pol['win']:.4f} "
                  f"loss={pol['loss']:.4f} und={pol['undecided']:.4f} | "
                  f"heuristic win={heur['win']:.4f} loss={heur['loss']:.4f} "
                  f"und={heur['undecided']:.4f} | paired_gap={gap:+.4f}",
                  flush=True)
        append_eval_row(rows_path, row)
    print(f"slot{slot}: appended {len(ckpts)} row(s) -> {rows_path}"
          + (f" ({failures} failed)" if failures else ""))
    return 1 if failures else 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _effective(args, name, fallback=None):
    return getattr(args, name, fallback)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="harvest_kernels.py",
        description="Poll/snapshot/pull/inventory/eval the 8 pair kernels "
                    "(see module docstring).")
    p.add_argument("--dry-run", action="store_true",
                   help="print exact kaggle commands, execute nothing")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT),
                   help=f"harvest root on real disk (default: {DEFAULT_OUT_ROOT})")
    p.add_argument("--allow-tmp", action="store_true",
                   help="allow out root under /tmp (default: refused; "
                        "the host tmpfs is nearly full)")

    def common(sub):
        # SUPPRESS defaults: --dry-run/--out-root/--allow-tmp may appear
        # before or after the subcommand without clobbering each other.
        sub.add_argument("--dry-run", action="store_true",
                         default=argparse.SUPPRESS)
        sub.add_argument("--out-root", default=argparse.SUPPRESS,
                         help=f"override harvest root (default: {DEFAULT_OUT_ROOT})")
        sub.add_argument("--allow-tmp", action="store_true",
                         default=argparse.SUPPRESS)

    sub = p.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="per-slot kernel status table (all 8 by default)")
    st.add_argument("slots", nargs="*", type=parse_slot,
                    help="slot(s) 0-7 (default: all)")
    common(st)

    lo = sub.add_parser("logs", help="kernels logs -f snapshot to file")
    lo.add_argument("slot", type=parse_slot)
    lo.add_argument("--seconds", type=float, default=30.0,
                    help="snapshot duration before kill (default: 30)")
    lo.add_argument("--tail-lines", type=int, default=1000,
                    help="keep only the last N log lines (0 = all; default: 1000)")
    lo.add_argument("--out", default=None,
                    help="log file path (default: <out-root>/slot<N>/logs.txt)")
    common(lo)

    pu = sub.add_parser("pull", help="kernels output -> <out-root>/slot<N>/ + inventory.json")
    pu.add_argument("slot", type=parse_slot)
    pu.add_argument("--force", action="store_true",
                    help="pass -o (force re-download)")
    common(pu)

    ev = sub.add_parser("eval", help="paired policy-vs-heuristic eval per checkpoint (opt-in)")
    ev.add_argument("slot", type=parse_slot)
    ev.add_argument("--boards", "--board-count", dest="boards", type=int,
                    default=32,
                    help="boards per pack (default: 32)")
    ev.add_argument("--dataset-dir", default=None,
                    help="boards pack dir (default: kaggle/encounter_training/dataset)")
    common(ev)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dry_run = bool(_effective(args, "dry_run", False))
    allow_tmp = bool(_effective(args, "allow_tmp", False))
    try:
        out_root = resolve_out_root(
            _effective(args, "out_root", str(DEFAULT_OUT_ROOT)),
            allow_tmp=allow_tmp)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.cmd == "status":
        slots = args.slots or list(range(len(PAIRS)))
        return cmd_status(slots, dry_run)
    if args.cmd == "logs":
        return cmd_logs(args.slot, args.seconds, args.tail_lines, out_root,
                        allow_tmp, args.out, dry_run)
    if args.cmd == "pull":
        return cmd_pull(args.slot, out_root, args.force, dry_run)
    if args.cmd == "eval":
        return cmd_eval(args.slot, out_root, args.boards, args.dataset_dir,
                        dry_run)
    return 2  # pragma: no cover - argparse required=True


if __name__ == "__main__":
    sys.exit(main())
