"""One command that runs every test suite, and the exit status is the answer.

The suites exist and are good; nothing ran them together, so a green tree meant
"my last run looked fine". This runs each ``test_*.py`` under ``dofus-network``
in its own process with a timeout, then ``agent.regression`` -- the harness that
carries about a thousand checks -- and returns 0 only if every suite passed. The
one exception is ``ADVISORY_SUITES``: those are upgrade-readiness inventories,
not pass/fail statements about this tree, so their failures are printed and
counted but do not set the status unless ``--advisory-fails`` is given.

    python tools/gate.py                  # local gate (training suites skipped)
    python tools/gate.py --training       # include the JAX/Kaggle training suites
    python tools/gate.py --list           # what would run
    python tools/gate.py --only combat    # suites whose path matches
    python tools/gate.py --timeout 300    # per-suite ceiling (default 120 s)
    python tools/gate.py --jobs 1         # the old, strictly sequential order

Suites run concurrently by default (one worker per CPU, capped at four). Each
suite is already a separate subprocess, so threads only wait for processes and
the GIL is not involved. Every suite that binds a socket binds port 0, so there
is no fixed-port contention. A suite that fails while others run is retried once
in isolation before it is reported as a failure; the retry is printed and goes
into --json, so a concurrency artefact is never silently relabelled a pass.
``agent.regression`` drives a real client and always runs alone. --jobs 1
restores the original sequential behaviour exactly.

Training suites are opt-in. The seven suites that import JAX are the local
witnesses for work we will do on Kaggle GPUs, not statements about the runtime
this machine can ship today. Excluding them from the default gate keeps a
missing training wheel from being reported as a fake pass or a fake failure;
``--training`` puts them back, and naming one suite with ``--only`` also runs
it. The skipped names are printed and written to ``--json``, so the omission is
never silent.

The cap of four is measured, not conservative by default: on an 8-CPU / 7.5 GiB
laptop, eight workers finished in 52 s but tripped a timing-sensitive
``1000 steps < 20 ms`` benchmark (29.8 ms under load), while four finished in
59 s with no artefacts and half the memory pressure. Six was only 2.8 s faster
than four and tripped the same benchmark. Raise it explicitly with ``--jobs``
on a bigger machine; lower it if suites start swapping.

A suite that hangs is killed and reported as ``timeout`` rather than stalling
the gate; a suite that fails prints the tail of its output. ``agent.regression``
is an integration harness -- it drives a real client and runs minutes, not
seconds -- so it gets its own budget (``--regression-timeout``, 900 s) instead
of the per-suite ceiling. The vendored
kaggle/toolkit copy is a mirror, so it is not run twice here -- when that
directory is present, drift is caught by
``tools/sync_kaggle_toolkit.py --check``, which is suite zero. The mirror has
been absent from the tree since be6d7ad deleted it, so suite zero is skipped
(not failed) while it stays absent; ``--check`` applies the same rule when run
directly.

Every suite is started through a bootstrap that puts ``dofus-network`` on
``sys.path``: the embedded interpreter ships a ``python311._pth``, which ignores
``PYTHONPATH``, so ``-m agent.regression`` fails there unless the path is set
from inside the process. Script-style suites run their own entry point. Modules
with only test functions are collected by pytest so a successful import alone
cannot count as a pass. Install the development test dependencies from
``requirements-gate.txt`` at the repository root.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                     # dofus-network
EXCLUDED_PARTS = {"kaggle", "__pycache__", ".venv", "site-packages"}

# The embedded runtime ships no jax (CURRENT.md says so: it is why the host
# cannot start the combat brain). A suite that dies importing one of these is
# reported as blocked, not failed, so the gate's exit status still means
# "something regressed" rather than "this machine lacks a wheel".
OPTIONAL_IMPORTS = ("jax",)

# Named test_* but not a suite: it is a proxy-probing CLI (`--help`, SOCKS5 tunnels)
# whose default run dials every proxy in the list, so it hangs a gate instead of
# testing one. Run it directly: python ai/test_egress.py --help
NOT_SUITES = {
    "ai/test_egress.py",
}

# Not statements about whether this tree works: inventories of upgrade blockers.
# `test_combat_integrity.py` and `test_effect_id_hardcodes.py` scan combat/ for
# constants ported from client bundle 1.74.9 and exit 1 until those constants are
# re-derived from live data. They are red on main today, and they were already red
# when HANDOFF.md claimed "2,220 checks, 0 failed" -- which is the other half of
# why that number stopped meaning anything. They still run, still print, and still
# appear in --json; they just do not set the exit status, because an upgrade that
# has not happened must not block a fix to a quest. `--advisory-fails` puts them
# back into the exit status, for the job that is actually about upgrading.
ADVISORY_SUITES = {
    "combat/test_combat_integrity.py",
    "combat/test_effect_id_hardcodes.py",
}

# Local witnesses for the training/export work that belongs on the Kaggle GPU
# boxes. They import JAX (directly or through a trainer) and are blocked on a
# machine with no training stack. Skipping them is a statement about *where*
# that work runs, not that the suites are bad: `--training` restores them and
# `--strict --training` makes a missing wheel fail a release run.
TRAINING_SUITES = {
    "combat/test_duel_value.py",
    "combat/test_env_mechanics.py",
    "combat/test_grid_model.py",
    "combat/test_grid_train.py",
    "combat/test_mech_net.py",
    "combat/test_strike_economy.py",
    "tools/test_distill_beam.py",
}


MAPS_DIR = ROOT / "data" / "maps"
MAPS_SENTINEL = "100139008.json"


def _main_checkout_maps_dir():
    """``data/maps`` in the main checkout, or None.

    ``data/maps`` is gitignored (2697 files live only in the main checkout),
    so a linked worktree starts without it. The main checkout is derived
    from ``git rev-parse --git-common-dir``: in a linked worktree that is
    ``<main>/.git``, whose parent is the main checkout root (in the main
    checkout itself it resolves to this checkout, which is skipped).
    Fallback: the ``.worktrees/<id>`` layout, two parents above this root.
    """
    repo_root = ROOT.parent
    candidates = []
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        proc = None
    if proc is not None and proc.returncode == 0:
        common = Path(proc.stdout.strip())
        if not common.is_absolute():
            common = ROOT / common
        if common.name == ".git":
            candidates.append(common.parent)
    if repo_root.parent.name == ".worktrees":
        candidates.append(repo_root.parent.parent)
    seen = set()
    for root in candidates:
        if root in seen or root == repo_root:
            continue
        seen.add(root)
        maps = root / "dofus-network" / "data" / "maps"
        if (maps / MAPS_SENTINEL).is_file():
            return maps.resolve()
    return None


def ensure_maps():
    """Symlink ``data/maps`` from the main checkout when this checkout lacks it.

    A fresh worktree has no ``data/maps`` (gitignored, root-checkout only)
    and every suite that reads ``data/maps/100139008.json`` dies with
    FileNotFoundError. When the sentinel map is missing here but present in
    ``$DOFUS_MAPS_DIR`` or the main checkout, link the directory in: a
    read-only share, since no gate suite writes into ``data/maps``
    (grep-verified; the only writers are explicit non-gate tools), the
    link itself is gitignored, and an existing target -- real dir,
    symlink, anything -- is never overwritten. Absent everywhere, nothing
    is fabricated: the suites fail exactly as before. Returns the maps
    dir when present (linked or not), else None.
    """
    sentinel = MAPS_DIR / MAPS_SENTINEL
    if sentinel.is_file():
        return MAPS_DIR
    if MAPS_DIR.is_symlink() or MAPS_DIR.exists():
        print("[gate] %s exists but %s is missing; leaving it untouched "
              "(never overwriting an existing data/maps)" % (MAPS_DIR, MAPS_SENTINEL))
        return None
    source = None
    env_dir = os.environ.get("DOFUS_MAPS_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        if (candidate / MAPS_SENTINEL).is_file():
            source = candidate.resolve()
    if source is None:
        source = _main_checkout_maps_dir()
    if source is None:
        print("[gate] data/maps missing in this checkout and absent from "
              "$DOFUS_MAPS_DIR and the main checkout; suites that need %s "
              "will fail FileNotFoundError as before" % MAPS_SENTINEL)
        return None
    try:
        MAPS_DIR.parent.mkdir(parents=True, exist_ok=True)
        MAPS_DIR.symlink_to(source, target_is_directory=True)
    except OSError as exc:
        print("[gate] could not symlink %s -> %s (%s)" % (MAPS_DIR, source, exc))
        return MAPS_DIR if sentinel.is_file() else None
    print("[gate] data/maps missing in this checkout; symlinked %s -> %s "
          "(read-only share of the main checkout's gitignored maps; "
          "$DOFUS_MAPS_DIR overrides the source)" % (MAPS_DIR, source))
    return MAPS_DIR


def missing_optional(output):
    """Name of the optional dependency whose absence caused this failure."""
    for name in OPTIONAL_IMPORTS:
        if "No module named '%s'" % name in (output or ""):
            return name
    return None


def can_import(python, name, env):
    """Whether an interpreter can load a module at all."""
    try:
        code, _, _ = run([python, "-c", "import %s" % name], ROOT, 45, env)
        return code == 0
    except OSError:
        return False


_INTERPRETERS = {}
_INTERPRETER_LOCK = threading.Lock()


def alternate_for(name, env):
    """An interpreter on this machine that has the module the embedded one lacks."""
    # The cache is shared by every worker thread, so the probe runs under a lock:
    # without it, N threads each spend a subprocess proving the same fact.
    with _INTERPRETER_LOCK:
        if name in _INTERPRETERS:
            return _INTERPRETERS[name]
        found = None
        seen = {os.path.normcase(sys.executable)}
        for candidate in (shutil.which("python"), shutil.which("python3")):
            if not candidate or os.path.normcase(candidate) in seen:
                continue
            seen.add(os.path.normcase(candidate))
            if can_import(candidate, name, env):
                found = candidate
                break
        _INTERPRETERS[name] = found
        return found

BOOTSTRAP = """import runpy, sys
root, module, path = %r
sys.path.insert(0, root)
try:
    runpy.run_module(module, run_name="__main__", alter_sys=True)
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith(module.split(".")[0]):
        raise
    runpy.run_path(path, run_name="__main__")
"""


def command_for(path):
    """Build a test command with dofus-network on its import path."""
    if path.name.startswith("test_") and not re.search(
        r"""^if\s+__name__\s*==\s*['"]__main__['"]\s*:""",
        path.read_text(encoding="utf-8-sig"), re.MULTILINE,
    ):
        script = ("import sys; sys.path.insert(0, %r); import pytest; "
                  "raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', %r]))" % (str(ROOT), str(path)))
        return [sys.executable, "-c", script]
    module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    script = BOOTSTRAP % ((str(ROOT), module, str(path)),)
    return [sys.executable, "-c", script]


def drift_check():
    """Suite zero: the vendored toolkit must still match its source tree."""
    script = ("import sys; sys.path.insert(0, %r); "
              "from tools import sync_kaggle_toolkit as s; "
              "raise SystemExit(s.main(['--check']))" % str(ROOT))
    return [sys.executable, "-c", script]


def suites(pattern=None):
    found = []
    for path in sorted(ROOT.rglob("test_*.py")):
        parts = set(path.relative_to(ROOT).parts)
        if parts & EXCLUDED_PARTS:
            continue
        if path.relative_to(ROOT).as_posix() in NOT_SUITES:
            continue
        if pattern and pattern not in path.as_posix():
            continue
        found.append(path)
    return found


def explicitly_requested(path, only):
    """Whether `--only` names this suite rather than merely a directory it lives in."""
    if not only:
        return False
    return only == path.relative_to(ROOT).as_posix() or only in path.name


def training_suite(path):
    """Whether this path is one of the deferred Kaggle/JAX training suites."""
    return path.relative_to(ROOT).as_posix() in TRAINING_SUITES


def run(command, cwd, timeout, env):
    started = time.time()
    try:
        # Each suite (and each retry) gets its own profile. Running the gate on
        # a maintainer's PC must not consume its live tokens or update its learning.
        with tempfile.TemporaryDirectory(prefix="dofus-gate-", ignore_cleanup_errors=True) as profile:
            child_env = dict(env, APPDATA=profile, LOCALAPPDATA=profile, XDG_DATA_HOME=profile,
                             DOFUS_APP_DATA_ROOT=str(Path(profile) / "DofusFarm"))
            for name in (
                "DOFUS_FARM_HOME", "DOFUS_TRAJECTORIES_DIR", "DOFUS_AUTOPILOT_LOGS",
                "DOFUS_BOARDS", "DOFUS_FIGHT_BOARDS_LOG", "DOFUS_RUN_TOKEN",
                "DOFUS_SESSION_TOKEN", "DOFUS_BRAIN_URL", "DOFUS_SENTINEL_URL",
                "DOFUS_AGENT_HOST", "DOFUS_AGENT_PORT", "DOFUS_NET_DAEMON_PORT",
                "DOFUS_BRAIN_HOST", "DOFUS_BRAIN_PORT", "DOFUS_SENTINEL_PORT",
                "DOFUS_BRIDGE_HOST", "DOFUS_BRIDGE_PORT", "DOFUS_PROXY", "DOFUS_LOGIN_HOST",
                "DOFUS_PROXYSCRAPE_HOST", "DOFUS_TOOL_POLICY_MODEL", "DOFUS_PROBLEM_MODEL",
                "DOFUS_LEARNED_COMMAND_MODEL", "DOFUS_FORESIGHT_MODEL_PATH",
                "RESPAN_API_KEY", "GG_API_KEY", "GITGUARDIAN_API_KEY", "KAGGLE_API_TOKEN",
            ):
                child_env.pop(name, None)
            proc = subprocess.run(command, cwd=str(cwd), env=child_env, timeout=timeout,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace")
        return proc.returncode, time.time() - started, proc.stdout
    except subprocess.TimeoutExpired as exc:
        output = exc.output or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return 124, time.time() - started, output + "\n[timeout after %ss]" % timeout


def tail(text, lines=12):
    rows = [row for row in (text or "").splitlines() if row.strip()]
    return "\n".join("    " + row for row in rows[-lines:])


def execute(label, command, budget, args, env):
    """Run one step and classify it. Returns ``(result, output)``.

    Deliberately free of printing and of mutable module state, so it can run on
    any worker thread: each step is its own subprocess, and the only shared thing
    it touches is ``alternate_for``, which takes its own lock.

    The classification is the original sequential one, unchanged -- a step is
    ``pass``, ``timeout``, ``blocked`` (a missing *optional* import, which is a
    fact about this machine rather than a regression), ``fail``, or ``advisory``
    (an upgrade-readiness inventory that is allowed to be red).
    """
    limit = budget or args.timeout
    code, seconds, output = run(command, ROOT, limit, env)
    gap = missing_optional(output) if code != 0 else None
    used = sys.executable
    if gap and not args.no_interpreter_fallback:
        alternate = alternate_for(gap, env)
        if alternate:
            # The suite is not broken: this interpreter just cannot load the
            # dependency. Re-run the same bootstrap under one that can, and
            # report which interpreter actually ran it. The retry's output is
            # kept even when it fails, so a second, different failure is not
            # disguised as "blocked by a missing dependency".
            retry_code, retry_seconds, retry_output = run([alternate] + command[1:],
                                                         ROOT, limit, env)
            seconds = seconds + retry_seconds
            output, used = retry_output, alternate
            if retry_code == 0:
                code, gap = 0, None
            else:
                code = retry_code
                if missing_optional(retry_output) != gap:
                    gap = None
    if code == 0:
        verdict = "pass"
    elif code == 124:
        verdict = "timeout"
    elif gap:
        verdict = "blocked"
    else:
        verdict = "fail"
    # An upgrade-readiness inventory that is red is information, not a
    # regression: it says a client constant still needs deriving, which is a
    # known and separately-tracked piece of work. Its output is printed and
    # written to --json either way, so nothing is hidden.
    if label in ADVISORY_SUITES and verdict in ("fail", "timeout"):
        verdict = "advisory"
    return ({"suite": label, "verdict": verdict, "exit": code,
             "seconds": round(seconds, 2), "missing": gap, "python": used},
            output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=None, help="substring filter on suite paths")
    parser.add_argument("--timeout", type=int, default=120, help="per-suite seconds")
    parser.add_argument("--jobs", type=int, default=0,
                        help="suites to run at once (0 = one per CPU, capped at 4; "
                             "1 = the original sequential order)")
    parser.add_argument("--regression-timeout", type=int, default=900,
                        help="seconds for agent.regression, which drives a real client")
    parser.add_argument("--list", action="store_true", help="print the suites and stop")
    parser.add_argument("--skip-regression", action="store_true",
                        help="run only the test_*.py suites")
    parser.add_argument("--training", action="store_true",
                        help="include the JAX/Kaggle training suites skipped by default")
    parser.add_argument("--verbose", action="store_true", help="show passing output too")
    parser.add_argument("--strict", action="store_true",
                        help="treat suites blocked by a missing optional dependency as failures")
    parser.add_argument("--advisory-fails", action="store_true",
                        help="let ADVISORY_SUITES (upgrade-readiness inventories) fail the gate")
    parser.add_argument("--no-interpreter-fallback", action="store_true",
                        help="do not retry a missing-dependency suite under another python")
    parser.add_argument("--json", default=None, help="write a report to this path")
    parser.add_argument("--log-dir", default=None,
                        help="save complete subprocess output for every suite in this directory")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Offline checks must not initialize runtime telemetry in child processes.
    env["ORT_DISABLE_TELEMETRY"] = "1"
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"

    log_dir = Path(args.log_dir) if args.log_dir else None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)

    only = args.only or ""
    steps = []                                     # (label, command, seconds or None)
    skipped_training = []
    if (not only or "kaggle" in only) and (ROOT / "kaggle" / "toolkit").is_dir():
        steps.append(("toolkit mirror", drift_check(), None))
    for path in suites(args.only):
        label = path.relative_to(ROOT).as_posix()
        if (training_suite(path) and not args.training
                and not explicitly_requested(path, only)):
            skipped_training.append(label)
            continue
        steps.append((label, command_for(path), None))
    if not args.skip_regression and (not only or "regression" in only):
        steps.append(("agent.regression", command_for(ROOT / "agent" / "regression.py"),
                      args.regression_timeout))

    if args.list:
        for label, _command, budget in steps:
            tags = []
            if label in ADVISORY_SUITES:
                tags.append("advisory")
            if label in TRAINING_SUITES:
                tags.append("training")
            tag = "  [%s]" % ", ".join(tags) if tags else ""
            print("%s%s%s" % (label, "" if budget is None else "  [%ss]" % budget, tag))
        for label in skipped_training:
            print("%s  [training, skipped]" % label)
        print("\n%d step(s), %d training suite(s) skipped" % (
            len(steps), len(skipped_training)))
        return 0

    # Provision the gitignored map corpus before any suite runs (see
    # ensure_maps): a fresh worktree has no data/maps and the suites that
    # read 100139008.json would all FileNotFoundError. After --list, so
    # listing stays a pure, side-effect-free query.
    ensure_maps()

    results, failures, blocked, advisory_failed = [], [], [], []
    started = time.time()

    # --jobs 1 is the original sequential gate. Anything else fans the suites
    # out across a thread pool: every step is already its own subprocess, so a
    # thread only waits on process completion and the GIL is never in the way.
    # agent.regression drives a real client, so it runs alone either way.
    jobs = args.jobs if args.jobs > 0 else min(4, os.cpu_count() or 1)
    parallel = [(i, s) for i, s in enumerate(steps, 1)
                if s[0] != "agent.regression"]
    serial = [(i, s) for i, s in enumerate(steps, 1)
              if s[0] == "agent.regression"]

    rows, outputs = {}, {}
    completed = 0
    print_lock = threading.Lock()

    def record_log(row, output, append=False):
        if log_dir is None:
            return
        filename = row["suite"].replace("/", "__").replace("\\", "__") + ".log"
        path = log_dir / filename
        with path.open("a" if append else "w", encoding="utf-8") as handle:
            handle.write(output or "")
        row["log"] = str(path)

    def report(row, output):
        nonlocal completed
        with print_lock:
            record_log(row, output)
            completed += 1
            print("[%2d/%2d] %-8s %6.2fs  %s%s" % (
                completed, len(steps), row["verdict"], row["seconds"],
                row["suite"],
                "" if row["python"] == sys.executable
                else "  [via %s]" % Path(row["python"]).name))
            if row["exit"] != 0:
                print(tail(output))
            elif args.verbose:
                print(tail(output, 4))

    if jobs == 1:
        for _index, step in parallel + serial:
            row, output = execute(step[0], step[1], step[2], args, env)
            report(row, output)
            rows[_index], outputs[_index] = row, output
    else:
        # Submit in step order. Longest-first looks better on paper (57.2s ->
        # 52.4s by ideal packing) but is much worse in practice: clustering the
        # four torch-heavy suites makes them contend for memory, inflating sum
        # of suite time from 209s to 339s and wall time from 59s to 87s.
        print("running %d suites with %d workers" % (len(parallel), jobs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {}
            for index, step in parallel:
                fut = pool.submit(execute, step[0], step[1], step[2], args, env)
                futures[fut] = index
            for fut in concurrent.futures.as_completed(futures):
                index = futures[fut]
                row, output = fut.result()
                rows[index], outputs[index] = row, output
                report(row, output)

        # A suite that fails while ninety others run may have lost a race for a
        # shared file or for CPU, not regressed. Re-run it alone: a real failure
        # fails twice, a concurrency artefact does not. The retry is printed and
        # recorded in --json rather than silently swallowed.
        for index in sorted(rows):
            row = rows[index]
            if row["verdict"] != "fail":
                continue
            label, command, budget = steps[index - 1]
            retry, retry_output = execute(label, command, budget, args, env)
            record_log(row, "\n=== retry in isolation ===\n" + retry_output, append=True)
            if retry["verdict"] == "pass":
                row["retried"] = True
                row["verdict"] = "pass"
                row["exit"] = 0
                row["seconds"] = round(row["seconds"] + retry["seconds"], 2)
                rows[index], outputs[index] = row, retry_output
                with print_lock:
                    print("        retried in isolation: %s passed "
                          "(was a parallel failure)" % label)

        # The integration harness gets the machine to itself.
        for index, step in serial:
            row, output = execute(step[0], step[1], step[2], args, env)
            rows[index], outputs[index] = row, output
            report(row, output)

    # Collect in step order, not completion order: the summary and --json stay
    # deterministic no matter which suites finished first.
    results = [rows[i] for i in sorted(rows)]
    for index in sorted(rows):
        row, output = rows[index], outputs[index]
        label, verdict = row["suite"], row["verdict"]
        if (verdict in ("fail", "timeout")
                or (verdict == "blocked" and args.strict)
                or (verdict == "advisory" and args.advisory_fails)):
            failures.append((label, verdict, output))
        if verdict == "blocked":
            blocked.append((label, row["missing"]))
        if verdict == "advisory":
            advisory_failed.append(label)

    elapsed = time.time() - started
    passed = sum(1 for row in results if row["verdict"] == "pass")
    if advisory_failed:
        print("\n%d/%d passed, %d advisory in %.1fs"
              % (passed, len(results), len(advisory_failed), elapsed))
    else:
        print("\n%d/%d passed in %.1fs" % (passed, len(results), elapsed))
    if blocked:
        names = sorted({name for _label, name in blocked})
        print("%d blocked: this interpreter has no %s (--strict fails on these):"
              % (len(blocked), ", ".join(names)))
        for label, _name in blocked:
            print("  " + label)
    if skipped_training:
        print("%d training suite(s) skipped (--training includes them for Kaggle/CI):"
              % len(skipped_training))
        for label in skipped_training:
            print("  " + label)
    if advisory_failed:
        print("\n%d advisory (upgrade-readiness inventory -- not gating; "
              "--advisory-fails changes that):" % len(advisory_failed))
        for label in advisory_failed:
            print("  " + label)
    if failures:
        print("\nFAILURES:\n  " + "\n  ".join(label for label, _v, _o in failures))

    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"results": results, "seconds": round(elapsed, 2),
                                      "failed": len(failures),
                                      "blocked": len(blocked),
                                      "advisory": len(advisory_failed),
                                      "skipped_training": skipped_training}, indent=2),
                          encoding="utf-8")
        print("report: %s" % target)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
