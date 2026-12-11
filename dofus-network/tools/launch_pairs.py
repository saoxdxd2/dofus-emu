"""Render + verify the 8 per-account encounter-training pair bundles.

One Kaggle account per class pair (16 classes, builder discovery order).
Each slot renders a GPU kernel bundle (``kaggle_entry.py`` +
``kernel-metadata.json``) with its pair baked in via
``build_encounter_training.render_entry_to_dir(only_classes=pair)`` under
``/tmp/opencode/pairbundles/slot<N>/`` -- bundles never land in the repo.
The public dataset ``tajdinenizar/dofusfarm-encounters-gen`` is referenced
by every slot's metadata; no dataset is staged or uploaded here.

Run (from the repo root; all paths below resolve from this file):
  python3 dofus-network/tools/launch_pairs.py           # dry-run (default)
  python3 dofus-network/tools/launch_pairs.py --slots 3 # one slot, dry-run
  python3 dofus-network/tools/launch_pairs.py --push    # render+verify, then push

Quota: ``--quota-hours H`` (default 30) is threaded into every slot's
``render_entry_to_dir(quota_hours=H)`` so the baked ladder attempt cap
follows the slot's remaining quota (30h->14, 10.67h->8 clamp floor);
``--quota-hours-slot0 H`` overrides slot 0 only. Per-slot dry-run output
prints the baked ``ladder_attempts_cap`` parsed from the rendered entry.

``--stop-after-first-class`` threads ``stop_after_first_class=True``
into every slot's render (baked STOP_AFTER_FIRST_CLASS): each pair
kernel trains its first class through boss, then exits cleanly for
harvest/relaunch of the second class. Default off = legacy pairs.

Dry-run is the default: render and verify only, then print the exact
per-slot push commands. Pushing happens only with explicit ``--push`` and
only via ``tools/kaggle_fallback.sh``'s ``kaggle_as <slot>`` (slot 0 =
primary ``~/.kaggle/access_token``, slot 1 = ``access_token_fallback``,
slots 2-7 = ``access_token_fallback<N>``). No token is ever printed: the
optional username discovery runs ``kaggle config view`` with
``KAGGLE_API_TOKEN`` set from the slot's token file and extracts only the
``username:`` line, scrubbing the token from anything it captures.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import py_compile
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

THIS = Path(__file__).resolve()
TOOLS = THIS.parent
NETWORK = TOOLS.parent
REPO_ROOT = NETWORK.parent
BUILDER_PATH = TOOLS / "build_encounter_training.py"
FALLBACK_SH = TOOLS / "kaggle_fallback.sh"
DEFAULT_OUT_ROOT = Path("/tmp/opencode/pairbundles")
ALLOWED_OUT_BASE = Path("/tmp/opencode")

KERNEL_SLUG = "dofusfarm-encounter-training"
DATASET_SLUG = "tajdinenizar/dofusfarm-encounters-gen"

# Class pairs in builder discovery order, one pair per account slot.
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

# Slot -> Kaggle username, discovered 2026-12-10 via `kaggle config view`
# with KAGGLE_API_TOKEN set per slot (usernames are not secret). Used only
# as a fallback when live discovery is unavailable/skipped; a discovered
# username always wins because kernel-metadata id must name the account
# that will push.
KNOWN_USERNAMES = {
    0: "tajdinenizar",
    1: "uzumakihh",
    2: "areyouoknn",
    3: "saofrvpn",
    4: "nizartajdine",
    5: "nuzartg",
    6: "nephissunny",
    7: "ghjkfh",
}

# kernel-metadata.json contract for these bundles (id is per-slot).
EXPECTED_METADATA = {
    "title": "DofusFarm Encounter Training",
    "code_file": "kaggle_entry.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [DATASET_SLUG],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_encounter_training", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import builder: {BUILDER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def token_path(slot: int) -> Path:
    # Mirrors kaggle_as in tools/kaggle_fallback.sh exactly.
    if slot == 0:
        return Path.home() / ".kaggle" / "access_token"
    if slot == 1:
        return Path.home() / ".kaggle" / "access_token_fallback"
    return Path.home() / ".kaggle" / f"access_token_fallback{slot}"


def discover_username(slot: int) -> str | None:
    """Username for a slot via `kaggle config view`; None if undiscoverable.

    The token is passed only through the environment and is scrubbed from
    all captured output; only the parsed username ever leaves this helper.
    """
    try:
        token = token_path(slot).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not token:
        return None
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    try:
        proc = subprocess.run(
            ["kaggle", "config", "view"], env=env, capture_output=True,
            text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = (proc.stdout or "").replace(token, "<redacted>")
    m = re.search(r"^-\s*username:\s*(\S+)\s*$", out, re.MULTILINE)
    return m.group(1) if m else None


def resolve_username(slot: int, discover: bool) -> tuple[str | None, str]:
    discovered = discover_username(slot) if discover else None
    if discovered:
        known = KNOWN_USERNAMES.get(slot)
        if known and discovered != known:
            print(f"slot{slot}: discovered username {discovered} != known "
                  f"{known}; using discovered", file=sys.stderr)
        return discovered, "discovered"
    known = KNOWN_USERNAMES.get(slot)
    return (known, "known") if known else (None, "unknown")


def push_command(slot: int, slot_dir: Path) -> str:
    """Canonical push command, runnable from the repo root."""
    inner = (f"source dofus-network/tools/kaggle_fallback.sh; "
             f"kaggle_as {slot} kernels push -p {slot_dir}")
    return f"bash -c {shlex.quote(inner)}"


def run_push(slot: int, slot_dir: Path) -> int:
    inner = (f"source {shlex.quote(str(FALLBACK_SH))}; "
             f"kaggle_as {slot} kernels push -p {shlex.quote(str(slot_dir))}")
    proc = subprocess.run(["bash", "-c", inner], cwd=REPO_ROOT)
    return proc.returncode


def quota_for_slot(slot: int, quota_hours: float,
                   overrides: dict[int, float] | None = None) -> float:
    """Quota for one slot: per-slot override dict wins, else the base."""
    if overrides and overrides.get(slot) is not None:
        return float(overrides[slot])
    return float(quota_hours)


def parse_ladder_attempts_cap(text: str) -> int | None:
    """Baked LADDER_ATTEMPTS_CAP from rendered entry text, else None."""
    m = re.search(r"^LADDER_ATTEMPTS_CAP\s*=\s*(\d+)\s*$", text, re.MULTILINE)
    return int(m.group(1)) if m else None


def parse_stop_after_first_class(text: str) -> bool | None:
    """Baked STOP_AFTER_FIRST_CLASS from rendered entry text, else None."""
    m = re.search(r"^STOP_AFTER_FIRST_CLASS\s*=\s*(True|False)\s*$", text,
                  re.MULTILINE)
    return (m.group(1) == "True") if m else None


def verify_entry(entry: Path, pair, builder) -> list[str]:
    """Per-entry checks: py_compile, ONLY_CLASSES line, _train_devices sites."""
    failures = []
    text = entry.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="pairbundle-verify-") as td:
        try:
            py_compile.compile(str(entry), cfile=os.path.join(td, "kaggle_entry.pyc"),
                               doraise=True)
        except py_compile.PyCompileError as exc:
            failures.append(f"py_compile failed: {exc}")
            return failures
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        failures.append(f"ast.parse failed: {exc}")
        return failures

    m = re.search(r"^ONLY_CLASSES\s*=\s*(.+)$", text, re.MULTILINE)
    if not m:
        failures.append("ONLY_CLASSES line missing")
    else:
        try:
            baked = ast.literal_eval(m.group(1).strip())
        except (SyntaxError, ValueError) as exc:
            failures.append(f"ONLY_CLASSES line unparseable: {exc}")
        else:
            expected = builder._normalize_only_classes(pair)
            if baked != expected:
                failures.append(
                    f"ONLY_CLASSES={baked!r} != expected {expected!r}")

    if parse_ladder_attempts_cap(text) is None:
        failures.append("LADDER_ATTEMPTS_CAP line missing/unparseable")

    # Call sites, not textual hits: the def line also contains the name, so
    # count AST Call nodes. The builder template passes --devices at exactly
    # two sites (ladder loop + boss stage).
    calls = sum(
        1 for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_train_devices")
    if calls != 2:
        failures.append(f"_train_devices call sites={calls} != 2")
    return failures


def verify_metadata(meta_path: Path, username: str) -> list[str]:
    failures = []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"kernel-metadata.json invalid: {exc}"]
    expected_id = f"{username}/{KERNEL_SLUG}"
    if meta.get("id") != expected_id:
        failures.append(f"metadata id={meta.get('id')!r} != {expected_id!r}")
    for key, want in EXPECTED_METADATA.items():
        if meta.get(key) != want:
            failures.append(f"metadata {key}={meta.get(key)!r} != {want!r}")
    return failures


def parse_slots(spec: str | None) -> list[int]:
    if not spec:
        return list(range(len(PAIRS)))
    try:
        slots = sorted({int(p) for p in spec.replace(",", " ").split()})
    except ValueError:
        raise SystemExit(f"--slots: not a comma list of ints: {spec!r}")
    bad = [s for s in slots if not 0 <= s < len(PAIRS)]
    if bad or not slots:
        raise SystemExit(f"--slots: out of range 0..{len(PAIRS) - 1}: {spec!r}")
    return slots


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true",
                      help="render+verify, then push every selected slot "
                           "(default: dry-run, render+verify+print only)")
    mode.add_argument("--dry-run", action="store_false", dest="push",
                      help="render+verify and print push commands (default)")
    p.add_argument("--slots", default=None, metavar="LIST",
                   help="comma list of slots to render, e.g. 0,3 (default: all 8)")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT),
                   help=f"bundle root under {ALLOWED_OUT_BASE} "
                        f"(default: {DEFAULT_OUT_ROOT})")
    p.add_argument("--no-discover", action="store_true",
                   help="skip `kaggle config view` discovery; use the known "
                        "slot->username mapping baked in above")
    p.add_argument("--quota-hours", type=float, default=30.0, metavar="HOURS",
                   help="quota hours threaded to render_entry_to_dir for "
                        "every slot (default 30 -> LADDER_ATTEMPTS_CAP 14 "
                        "for a 2-class pair, as before)")
    p.add_argument("--quota-hours-slot0", type=float, default=None,
                   metavar="HOURS",
                   help="per-slot quota override for slot 0 only "
                        "(default: --quota-hours applies)")
    p.add_argument("--stop-after-first-class", action="store_true",
                   help="bake STOP_AFTER_FIRST_CLASS=True into every "
                        "slot render: train first class through boss, "
                        "then exit cleanly for harvest/relaunch "
                        "(default: off, legacy pair behaviour)")
    args = p.parse_args(argv)

    flat = [c for pair in PAIRS for c in pair]
    if len(flat) != len(set(flat)):
        print("PAIRS contains duplicate classes", file=sys.stderr)
        return 1

    out_root = Path(args.out_root).expanduser().resolve()
    try:
        out_root.relative_to(ALLOWED_OUT_BASE.resolve())
    except ValueError:
        print(f"--out-root must be under {ALLOWED_OUT_BASE}: {out_root}",
              file=sys.stderr)
        return 1

    quota_overrides = ({0: args.quota_hours_slot0}
                       if args.quota_hours_slot0 is not None else {})

    builder = load_builder()
    slots = parse_slots(args.slots)
    failures: dict[int, list[str]] = {}
    rendered: list[tuple[int, str, tuple, Path]] = []

    for slot in slots:
        pair = PAIRS[slot]
        username, source = resolve_username(slot, discover=not args.no_discover)
        if not username:
            failures[slot] = [f"username undiscoverable for slot {slot} "
                              f"(no kaggle config view result, no known mapping)"]
            continue

        slot_dir = out_root / f"slot{slot}"
        if slot_dir.parent != out_root:
            failures[slot] = [f"refusing unexpected bundle dir: {slot_dir}"]
            continue
        if slot_dir.is_dir():
            shutil.rmtree(slot_dir)
        entry = builder.render_entry_to_dir(
            slot_dir, only_classes=pair,
            quota_hours=quota_for_slot(slot, args.quota_hours,
                                       quota_overrides),
            stop_after_first_class=args.stop_after_first_class)
        meta = builder.kernel_metadata(tpu=False)
        meta["id"] = f"{username}/{KERNEL_SLUG}"
        (slot_dir / "kernel-metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        slot_failures = verify_entry(entry, pair, builder)
        slot_failures += verify_metadata(slot_dir / "kernel-metadata.json", username)
        names = sorted(p.name for p in slot_dir.iterdir())
        if names != ["kaggle_entry.py", "kernel-metadata.json"]:
            slot_failures.append(f"bundle contents {names} != "
                                 "['kaggle_entry.py', 'kernel-metadata.json']")
        if slot_failures:
            failures[slot] = slot_failures
        else:
            rendered.append((slot, username, pair, slot_dir))
            entry_text = entry.read_text(encoding="utf-8")
            cap = parse_ladder_attempts_cap(entry_text)
            stop = parse_stop_after_first_class(entry_text)
            print(f"slot{slot} user={username} ({source}) "
                  f"classes={','.join(pair)} dir={slot_dir} "
                  f"entry_bytes={entry.stat().st_size} "
                  f"only_classes={list(builder._normalize_only_classes(pair))} "
                  f"ladder_attempts_cap={cap} "
                  f"stop_after_first_class={stop} "
                  f"_train_devices_sites=2 OK")

    for slot, errs in sorted(failures.items()):
        for err in errs:
            print(f"slot{slot}: FAIL {err}", file=sys.stderr)

    print(f"# Push (run from repo root {REPO_ROOT}):")
    # Push commands are printed for every rendered slot even if another
    # slot failed, so a single bad slot never hides the other commands.
    printable = [(s, u, pr, d) for s, u, pr, d in rendered]
    if failures:
        for slot in slots:
            if slot in failures:
                print(f"# slot{slot}: NOT rendered "
                      f"({'; '.join(failures[slot])})")
    for slot, _username, _pair, slot_dir in printable:
        print(push_command(slot, slot_dir))

    if failures:
        print(f"FAILED: {len(failures)}/{len(slots)} slot(s) failed verification",
              file=sys.stderr)
        return 1
    print(f"OK: {len(rendered)}/{len(slots)} bundle(s) rendered+verified "
          f"under {out_root}")

    if not args.push:
        print("dry-run: no pushes performed (pass --push to push)")
        return 0

    push_failures = []
    for slot, _username, _pair, slot_dir in rendered:
        print(f"pushing slot{slot}: kaggle_as {slot} kernels push -p {slot_dir}",
              flush=True)
        rc = run_push(slot, slot_dir)
        print(f"slot{slot}: push rc={rc}")
        if rc != 0:
            push_failures.append(slot)
    if push_failures:
        print(f"push FAILED for slot(s): {push_failures}", file=sys.stderr)
        return 1
    print(f"OK: pushed {len(rendered)} slot(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
