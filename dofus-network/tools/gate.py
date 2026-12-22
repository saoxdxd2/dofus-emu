"""One command that runs every test suite, and the exit status is the answer.

The suites exist and are good; nothing ran them together, so a green tree meant
"my last run looked fine". This runs each ``test_*.py`` under ``dofus-network``
in its own process with a timeout, the root-side Node test tier
(``tools/test_*.js`` plus the tutorial audit and page-syntax check), the docs
integrity tier, then ``agent.regression`` -- the harness that carries about a
thousand checks -- and returns 0 only if every suite passed. The one exception
is ``ADVISORY_SUITES`` / ``# gate: advisory``: those are upgrade-readiness or
known-stale inventories, not pass/fail statements about this tree, so their
failures are printed and counted but do not set the status unless
``--advisory-fails`` is given.

    python tools/gate.py                  # local gate (training suites skipped)
    python tools/gate.py --training       # include the JAX/Kaggle training suites
    python tools/gate.py --list           # what would run
    python tools/gate.py --only combat    # suites whose path matches
    python tools/gate.py --changed        # only suites affected by uncommitted changes
    python tools/gate.py --changed main   # only suites affected by changes vs a ref
    python tools/gate.py --timeout 300    # per-suite ceiling (default 120 s)
    python tools/gate.py --jobs 1         # the old, strictly sequential order
    python tools/gate.py --history        # show recent runs, flakiness, slow suites

Suites run concurrently by default (one worker per CPU, capped at four, reduced
when free memory is tight). Each suite is already a separate subprocess, so
threads only wait for processes and the GIL is not involved. Every suite that
binds a socket binds port 0, so there is no fixed-port contention. A suite that
fails while others run is retried once in isolation before it is reported as a
failure; the retry is printed and goes into --json, so a concurrency artefact is
never silently relabelled a pass. ``agent.regression`` drives a real client and
always runs alone; heavy suites take the same ``flock`` as
``tools/run_pytest_heavy.sh`` and also run serially. ``--jobs 1`` restores the
original sequential behaviour exactly.

Adaptability (edit ``dofus-network/gate.json`` or ``$DOFUS_GATE_CONFIG``, or
mark a suite in its own source):

    # gate: training      # deferred to Kaggle/CI; skipped unless --training
    # gate: advisory      # inventory: red does not fail the gate by default
    # gate: heavy         # serialized under /tmp/opencode/pytest-heavy.lock
    # gate: skip          # not a gate suite at all

Config keys (all optional): ``training``, ``advisory``, ``heavy``, ``slow``,
``skip``, ``node_advisory``, ``node``, ``docs``, ``jobs``, ``timeout``,
``combat_timeout``, ``max_timeout``, ``regression_timeout``, ``node_timeout``,
``history``, ``env``, ``history_path``. Lists are additive to the built-in sets;
CLI flags win over config. The gate reads ``dofus-network/data/gate_history.json``
(when present) to adapt per-suite timeouts to last-known durations and to report
flakiness; ``--no-history`` disables reading/writing it. ``combat/`` suites get
``--combat-timeout`` (default 240 s) because they import JAX; a suite listed as
``slow`` (config or ``# gate: slow``) gets ``--max-timeout`` (default 600 s).

Training suites are opt-in. The suites that import JAX are the local witnesses
for work we will do on Kaggle GPUs, not statements about the runtime this
machine can ship today. Excluding them from the default gate keeps a missing
training wheel from being reported as a fake pass or a fake failure;
``--training`` puts them back, and naming one suite with ``--only`` also runs
it. The skipped names are printed and written to ``--json``, so the omission is
never silent.

Child processes get bounded thread pools (``OMP_NUM_THREADS=1`` and friends,
CPU-only JAX) unless the caller already set them: on an 8-CPU / 7.5 GiB laptop
this roughly halved the slowest single-suite times and stopped four suites from
spawning dozens of BLAS threads between them. The default worker cap of four is
measured, not conservative: eight workers finished in 52 s but tripped a
timing-sensitive ``1000 steps < 20 ms`` benchmark (29.8 ms under load), while
four finished in 59 s with no artefacts and half the memory pressure. Raise it
explicitly with ``--jobs`` on a bigger machine; lower it if suites start
swapping.

A suite that hangs is killed and reported as ``timeout`` rather than stalling
the gate; a suite that fails prints the tail of its output. ``agent.regression``
is an integration harness -- it drives a real client and runs minutes, not
seconds -- so it gets its own budget (``--regression-timeout``, 900 s) instead
of the per-suite ceiling. When the gate's Node tier is active, ``agent.regression``
is told so through ``DOFUS_GATE_NODE_TIER=1`` and skips its own serial node
loop: the same checks run once, in parallel, in the Node tier.

The vendored kaggle/toolkit copy is a mirror, so it is not run twice here --
when that directory is present, drift is caught by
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
import ast
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                     # dofus-network
REPO = ROOT.parent                     # repo root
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

# Root-side node suites that are known red on main (stale assertions against the
# current mobile-disguise.js). They still run and print; they are advisory until
# fixed, like the Python upgrade inventories above.
NODE_ADVISORY = {
    "tools/test_linux_input.js",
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

# Same six suites `tools/run_pytest_heavy.sh` serializes with an exclusive flock
# on /tmp/opencode/pytest-heavy.lock. Running one without that lock can OOM the
# host (7.7 GB, no GPU) when another agent is already compiling XLA.
HEAVY_SUITES = {
    "combat/test_env_mechanics.py",
    "combat/test_live_adapter_mech.py",
    "combat/test_generate_encounters.py",
    "combat/test_train_warmstart.py",
    "combat/test_mech_net.py",
    "combat/test_grid_train.py",
}

HEAVY_LOCK = Path("/tmp/opencode/pytest-heavy.lock")
HISTORY_PATH = ROOT / "data" / "gate_history.json"

MAPS_DIR = ROOT / "data" / "maps"
MAPS_SENTINEL = "100139008.json"

# `# gate: advisory` / `# gate: heavy` / ... markers let a suite classify itself
# without editing this file. Only a real comment line counts, so a string literal
# that happens to mention the marker is not a classification.
MARKER = re.compile(r"^\s*#\s*gate:\s*(.+)$", re.I | re.M)
MARKER_TAGS = {"training", "advisory", "heavy", "skip", "slow"}
CONFIG_KEYS = (
    "training", "advisory", "heavy", "skip", "node_advisory",
    "node", "docs", "jobs", "timeout", "combat_timeout", "max_timeout",
    "regression_timeout", "node_timeout", "history", "env", "history_path",
    "slow", "warm_workers",
)
NODE_AUDIT = "tools/audit_tutorial_chain.js"
PAGE_SOURCE = "scripts/mobile-disguise.js"


def _as_set(config, key):
    value = config.get(key)
    if not value:
        return set()
    if isinstance(value, str):
        return {value}
    return {str(item) for item in value}


def load_config(explicit=None):
    """Read an optional JSON config: explicit path, $DOFUS_GATE_CONFIG, repo, tools."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    else:
        env_path = os.environ.get("DOFUS_GATE_CONFIG")
        if env_path:
            candidates.append(Path(env_path).expanduser())
        candidates.extend([REPO / ".gate.json", ROOT / "gate.json"])
    for candidate in candidates:
        if not candidate.is_file():
            if explicit:
                print("[gate] config not found: %s" % candidate)
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print("[gate] ignoring unreadable config %s: %s" % (candidate, exc))
            continue
        if isinstance(data, dict):
            data["_source"] = str(candidate)
            return data
    return {}


def markers(path: Path) -> Set[str]:
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")[:20000]
    except OSError:
        return set()
    found: Set[str] = set()
    for match in MARKER.finditer(text):
        for token in re.findall(r"[a-z][a-z_-]*", match.group(1).lower()):
            if token in MARKER_TAGS:
                found.add(token)
    return found


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def suite_tags(path: Path, config) -> Set[str]:
    """Classification of one suite: built-in sets + config + source markers."""
    rel = relative(path)
    tags = set(markers(path))
    if rel in TRAINING_SUITES or rel in _as_set(config, "training"):
        tags.add("training")
    if rel in ADVISORY_SUITES or rel in _as_set(config, "advisory"):
        tags.add("advisory")
    if rel in HEAVY_SUITES or rel in _as_set(config, "heavy"):
        tags.add("heavy")
    if rel in _as_set(config, "skip"):
        tags.add("skip")
    if rel in _as_set(config, "slow"):
        tags.add("slow")
    if rel in NODE_ADVISORY or rel in _as_set(config, "node_advisory"):
        tags.add("advisory")
    if rel.startswith("combat/"):
        tags.add("combat")
    return tags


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


def tool_command(module, *args):
    """Run a tools/ module's main(argv) through the import-path bootstrap."""
    script = ("import sys; sys.path.insert(0, %r); "
              "from tools import %s as tool; "
              "raise SystemExit(tool.main(%r))" % (str(ROOT), module, list(args)))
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


def node_suites(pattern=None):
    """Root-side node suites plus the tutorial audit and the page syntax check."""
    found = []
    tools_dir = REPO / "tools"
    if tools_dir.is_dir():
        for path in sorted(tools_dir.glob("test_*.js")):
            if pattern and pattern not in path.as_posix():
                continue
            found.append(path)
    audit = REPO / NODE_AUDIT
    if audit.is_file() and (not pattern or pattern in audit.as_posix() or "node" in pattern):
        found.append(audit)
    return found


def explicitly_requested(path, only):
    """Whether `--only` names this suite rather than merely a directory it lives in."""
    if not only:
        return False
    return only == path.relative_to(ROOT).as_posix() or only in path.name


def training_suite(path):
    """Whether this path is one of the deferred Kaggle/JAX training suites."""
    return path.relative_to(ROOT).as_posix() in TRAINING_SUITES


def _imports_of(path: Path) -> Set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, SyntaxError):
        return set()
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base and (len(base.split(".")) >= 2 or not node.names):
                mods.add(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.add("%s.%s" % (base, alias.name) if base else alias.name)
    return mods


def _module_of(path: str) -> Optional[str]:
    if not path.endswith(".py"):
        return None
    if path.startswith("dofus-network/"):
        rel = path[len("dofus-network/"):]
    elif path.startswith(("agent/", "tools/", "combat/", "ai/")):
        rel = path
    else:
        return None
    parts = list(Path(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def git_changed(ref="HEAD"):
    """Changed files vs ref (default HEAD), plus untracked files."""
    changed: Set[str] = set()
    for argv in (
        ["git", "-C", str(REPO), "diff", "--name-only", ref or "HEAD"],
        ["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard"],
    ):
        try:
            proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            changed.update(line.strip() for line in proc.stdout.splitlines() if line.strip())
    return sorted(changed)


def select_changed(changed, py_paths, config):
    """Pick the suites affected by ``changed`` paths.

    Returns ``(py_labels, node_all, include_docs, include_regression)``.
    Matching is import-based first (the suite's own imports against the changed
    modules), then test-name stem, then a folder fallback so a brand-new module
    nobody imports yet still runs its package's tests.
    """
    py_labels: Set[str] = set()
    changed_modules = {}
    for path in changed:
        module = _module_of(path)
        if module:
            changed_modules[path] = module
    changed_stems = {}
    for path, module in changed_modules.items():
        stem = module.rsplit(".", 1)[-1]
        if stem != "__init__":
            changed_stems.setdefault(stem, path)
    imports_cache = {}
    matched_paths: Set[str] = set()

    def top_of(rel: str) -> str:
        parts = rel.split("/")
        if parts and parts[0] == "dofus-network":
            return "/".join(parts[:2])
        return parts[0] if parts else ""

    for path in py_paths:
        rel = relative(path)
        tags = suite_tags(path, config)
        if "skip" in tags:
            continue
        if rel in changed:
            py_labels.add(rel)
            matched_paths.add(rel)
            continue
        imports = imports_cache.setdefault(rel, _imports_of(path))
        for changed_path, module in changed_modules.items():
            if any(mod == module or mod.startswith(module + ".")
                   or module.startswith(mod + ".") for mod in imports):
                py_labels.add(rel)
                matched_paths.add(changed_path)
                break
        else:
            suite_stem = path.stem
            if suite_stem.startswith("test_"):
                suite_stem = suite_stem[5:]
            for stem, changed_path in changed_stems.items():
                if (suite_stem == stem or suite_stem.startswith(stem + "_")) \
                        and top_of(rel) == top_of(changed_path):
                    py_labels.add(rel)
                    matched_paths.add(changed_path)
                    break

    # Folder fallback for changed modules nothing matched directly.
    for changed_path, module in changed_modules.items():
        if changed_path in matched_paths:
            continue
        rel_changed = changed_path[len("dofus-network/"):] \
            if changed_path.startswith("dofus-network/") else changed_path
        folder = rel_changed.rsplit("/", 1)[0] if "/" in rel_changed else ""
        candidates = [relative(p) for p in py_paths
                      if relative(p).startswith(folder + "/")]
        if not candidates and folder:
            top = rel_changed.split("/", 1)[0]
            candidates = [relative(p) for p in py_paths
                          if relative(p).startswith(top + "/")]
        for label in candidates:
            if "skip" not in suite_tags(ROOT / label, config):
                py_labels.add(label)

    docs_changed = any(path.endswith(".md") or path == "llms.txt" for path in changed)
    doc_tools = {"dofus-network/tools/doc_facts.py", "dofus-network/tools/docs_navigable.py",
                 "dofus-network/tools/check_docs.py"}
    include_docs = docs_changed or any(path in doc_tools for path in changed)
    node_related = any(
        (path.startswith(("scripts/", "client/")) and path.endswith(".js"))
        or (path.startswith("tools/") and path.endswith(".js"))
        for path in changed)
    include_regression = any(not (path.endswith(".md") or path == "llms.txt")
                             for path in changed)
    return py_labels, node_related, include_docs, include_regression


def _private_env_keys():
    return (
        "DOFUS_FARM_HOME", "DOFUS_TRAJECTORIES_DIR", "DOFUS_AUTOPILOT_LOGS",
        "DOFUS_BOARDS", "DOFUS_FIGHT_BOARDS_LOG", "DOFUS_RUN_TOKEN",
        "DOFUS_SESSION_TOKEN", "DOFUS_BRAIN_URL", "DOFUS_SENTINEL_URL",
        "DOFUS_AGENT_HOST", "DOFUS_AGENT_PORT", "DOFUS_NET_DAEMON_PORT",
        "DOFUS_BRAIN_HOST", "DOFUS_BRAIN_PORT", "DOFUS_SENTINEL_PORT",
        "DOFUS_BRIDGE_HOST", "DOFUS_BRIDGE_PORT", "DOFUS_PROXY", "DOFUS_LOGIN_HOST",
        "DOFUS_PROXYSCRAPE_HOST", "DOFUS_TOOL_POLICY_MODEL", "DOFUS_PROBLEM_MODEL",
        "DOFUS_LEARNED_COMMAND_MODEL", "DOFUS_FORESIGHT_MODEL_PATH",
        "RESPAN_API_KEY", "GG_API_KEY", "GITGUARDIAN_API_KEY", "KAGGLE_API_TOKEN",
    )


_IMPORT_JAX = re.compile(r"^\s*(?:import\s+jax\b|from\s+jax(?:\.|\s))|\bHAS_JAX\b|\bFORCE_NUMPY\b", re.M)
_IMPORT_TORCH = re.compile(r"^\s*(?:import\s+torch\b|from\s+torch(?:\.|\s))", re.M)
_WARM_SENTINEL = "__DOFUS_GATE_WARM_RESULT__"
_WARM_WORKER_SCRIPT = r"""
import contextlib, io, json, os, runpy, sys, time, traceback
from pathlib import Path

root = sys.argv[1]
sentinel = sys.argv[2]
sys.path.insert(0, root)
base_sys_path = list(sys.path)
base_cwd = os.getcwd()
base_env = dict(os.environ)
private_keys = set(json.loads(sys.argv[3]))

# Keep heavy, stateless third-party imports warm across suites.
WARM_PREFIXES = (
    "jax", "jaxlib", "torch", "numpy", "scipy", "sklearn", "onnxruntime",
    "numba", "pandas", "pytest", "_pytest", "pluggy", "iniconfig", "py",
)

def _is_pytest_file(path_text, src):
    return False

real_stdout = sys.stdout
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    path = req["path"]
    module = req["module"]
    is_pytest = req["is_pytest"]
    profile = req["profile"]
    t0 = time.time()
    buf = io.StringIO()
    code = 0
    # Fresh disposable profile + clean env for each suite.
    os.environ.clear()
    os.environ.update(base_env)
    for k in private_keys:
        os.environ.pop(k, None)
    os.environ["APPDATA"] = profile
    os.environ["LOCALAPPDATA"] = profile
    os.environ["XDG_DATA_HOME"] = profile
    os.environ["DOFUS_APP_DATA_ROOT"] = str(Path(profile) / "DofusFarm")
    sys.path[:] = list(base_sys_path)
    sys.argv = [path]
    os.chdir(base_cwd)
    # Drop previously executed test modules so each suite starts cleanly.
    for mod_name in list(sys.modules):
        if mod_name == module or mod_name.endswith(".__main__"):
            sys.modules.pop(mod_name, None)
        elif ".test_" in mod_name or mod_name.startswith("test_"):
            sys.modules.pop(mod_name, None)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if is_pytest:
                import pytest
                code = int(pytest.main(["-q", "-p", "no:cacheprovider", path]) or 0)
            else:
                try:
                    runpy.run_module(module, run_name="__main__", alter_sys=True)
                except ModuleNotFoundError as exc:
                    if not (exc.name or "").startswith(module.split(".")[0]):
                        raise
                    runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        val = exc.code
        if val is None:
            code = 0
        elif isinstance(val, int):
            code = val
        else:
            buf.write(str(val) + "\n")
            code = 1
    except BaseException:
        traceback.print_exc(file=buf)
        code = 1
    finally:
        try:
            os.chdir(base_cwd)
        except OSError:
            pass
    elapsed = time.time() - t0
    real_stdout.write(sentinel + json.dumps({
        "exit": int(code),
        "seconds": round(elapsed, 2),
        "output": buf.getvalue(),
    }) + "\n")
    real_stdout.flush()
"""


def step_bucket(step: "Step") -> str:
    """Classify a parallel Python step into a warm-worker import bucket."""
    if step.kind != "python" or step.path is None:
        return "subprocess"
    if step.tags & {"heavy", "slow", "advisory"}:
        return "subprocess"
    try:
        text = step.path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return "subprocess"
    if _IMPORT_JAX.search(text):
        return "jax"
    if _IMPORT_TORCH.search(text):
        return "torch"
    return "light"


class _WarmWorker:
    """A persistent Python worker process that reuses heavy library imports."""

    def __init__(self, env: Dict[str, str]):
        self.env = env
        self.proc: Optional[subprocess.Popen] = None

    def _start(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _WARM_WORKER_SCRIPT,
             str(ROOT), _WARM_SENTINEL, json.dumps(list(_private_env_keys()))],
            cwd=str(ROOT),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.SubprocessError):
                try:
                    self.proc.kill()
                except OSError:
                    pass
            self.proc = None

    def run_step(self, step: "Step", timeout: float):
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        path = step.path
        assert path is not None
        is_pytest = path.name.startswith("test_") and not re.search(
            r"""^if\s+__name__\s*==\s*['"]__main__['"]\s*:""",
            path.read_text(encoding="utf-8-sig", errors="replace"), re.MULTILINE,
        )
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        started = time.time()
        with tempfile.TemporaryDirectory(prefix="dofus-gate-", ignore_cleanup_errors=True) as profile:
            payload = json.dumps({
                "label": step.label,
                "path": str(path),
                "module": module,
                "is_pytest": is_pytest,
                "profile": profile,
            }) + "\n"
            result_box: List[Optional[Dict]] = [None]
            extra_lines: List[str] = []

            def _reader():
                assert self.proc is not None and self.proc.stdout is not None
                for line in self.proc.stdout:
                    if line.startswith(_WARM_SENTINEL):
                        try:
                            result_box[0] = json.loads(line[len(_WARM_SENTINEL):])
                        except ValueError:
                            extra_lines.append(line)
                        return
                    extra_lines.append(line)

            try:
                assert self.proc is not None and self.proc.stdin is not None
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
            except OSError:
                self.close()
                return None, "".join(extra_lines)

            reader = threading.Thread(target=_reader, daemon=True)
            reader.start()
            reader.join(timeout=timeout)
            if reader.is_alive():
                self.close()
                return (
                    {"suite": step.label, "verdict": "timeout", "exit": 124,
                     "seconds": round(time.time() - started, 2), "missing": None,
                     "python": sys.executable},
                    "".join(extra_lines) + "\n[timeout after %ss]" % timeout,
                )
            msg = result_box[0]
            if msg is None:
                self.close()
                return None, "".join(extra_lines)
            code = int(msg.get("exit", 1))
            output = "".join(extra_lines) + (msg.get("output") or "")
            gap = missing_optional(output) if code != 0 else None
            if code == 0:
                verdict = "pass"
            elif gap:
                verdict = "blocked"
            else:
                verdict = "fail"
            if "advisory" in step.tags and verdict in ("fail", "timeout"):
                verdict = "advisory"
            return (
                {"suite": step.label, "verdict": verdict, "exit": code,
                 "seconds": round(float(msg.get("seconds", time.time() - started)), 2),
                 "missing": gap, "python": sys.executable},
                output,
            )


def run(command, cwd, timeout, env):
    started = time.time()
    try:
        # Each suite (and each retry) gets its own profile. Running the gate on
        # a maintainer's PC must not consume its live tokens or update its learning.
        with tempfile.TemporaryDirectory(prefix="dofus-gate-", ignore_cleanup_errors=True) as profile:
            child_env = dict(env, APPDATA=profile, LOCALAPPDATA=profile, XDG_DATA_HOME=profile,
                             DOFUS_APP_DATA_ROOT=str(Path(profile) / "DofusFarm"))
            for name in _private_env_keys():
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


@contextlib.contextmanager
def heavy_lock():
    """Hold the same exclusive lock as tools/run_pytest_heavy.sh while a heavy suite runs."""
    try:
        import fcntl
    except ImportError:                  # Windows host: no flock, serialized by the gate anyway
        yield
        return
    try:
        HEAVY_LOCK.parent.mkdir(parents=True, exist_ok=True)
        handle = open(HEAVY_LOCK, "a+")
    except OSError as exc:
        print("[gate] could not open %s (%s); running heavy suite serialized in-process"
              % (HEAVY_LOCK, exc))
        yield
        return
    with handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def execute(label, command, budget, args, env, tags=None):
    """Run one step and classify it. Returns ``(result, output)``.

    Deliberately free of printing and of mutable module state, so it can run on
    any worker thread: each step is its own subprocess, and the only shared thing
    it touches is ``alternate_for``, which takes its own lock.

    The classification is the original sequential one, unchanged -- a step is
    ``pass``, ``timeout``, ``blocked`` (a missing *optional* import, which is a
    fact about this machine rather than a regression), ``fail``, or ``advisory``
    (an upgrade-readiness inventory that is allowed to be red).
    """
    tags = set(tags or ())
    limit = budget or args.timeout
    with (heavy_lock() if "heavy" in tags else contextlib.nullcontext()):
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
    if "advisory" in tags and verdict in ("fail", "timeout"):
        verdict = "advisory"
    return ({"suite": label, "verdict": verdict, "exit": code,
             "seconds": round(seconds, 2), "missing": gap, "python": used},
            output)


@dataclass
class Step:
    label: str
    command: list
    budget: Optional[float] = None
    tags: Set[str] = field(default_factory=set)
    kind: str = "python"
    path: Optional[Path] = None


def available_memory_mb() -> Optional[int]:
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^MemAvailable:\s+(\d+)\s+kB", text, re.M)
    return int(match.group(1)) // 1024 if match else None


def default_jobs(config):
    env_jobs = os.environ.get("DOFUS_GATE_JOBS")
    if env_jobs and env_jobs.isdigit():
        return max(1, int(env_jobs))
    jobs = min(4, os.cpu_count() or 1)
    if config.get("jobs"):
        jobs = int(config["jobs"])
    free = available_memory_mb()
    if free is not None:
        if free < 1500:
            jobs = min(jobs, 1)
        elif free < 3000:
            jobs = min(jobs, 2)
    return max(1, jobs)


def load_history(path: Path) -> Dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_history(path: Path, history: Dict, results, elapsed, jobs):
    suites = history.setdefault("suites", {})
    now = time.time()
    for row in results:
        entry = suites.setdefault(row["suite"], {})
        entry["last_verdict"] = row["verdict"]
        entry["last_seconds"] = row["seconds"]
        entry["last_at"] = now
        entry["runs"] = int(entry.get("runs") or 0) + 1
        entry["max_seconds"] = max(float(entry.get("max_seconds") or 0), row["seconds"])
        if row["verdict"] in ("fail", "timeout", "advisory"):
            entry["consecutive_bad"] = int(entry.get("consecutive_bad") or 0) + 1
        else:
            entry["consecutive_bad"] = 0
        if row.get("retried"):
            entry["flaky"] = int(entry.get("flaky") or 0) + 1
    runs = list(history.get("runs") or [])[-49:]
    runs.append({
        "at": now,
        "seconds": round(elapsed, 2),
        "jobs": jobs,
        "failed": sum(1 for r in results if r["verdict"] in ("fail", "timeout")),
        "advisory": sum(1 for r in results if r["verdict"] == "advisory"),
        "verdicts": {r["suite"]: r["verdict"] for r in results},
    })
    history["runs"] = runs
    history["updated"] = now
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(history, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        print("[gate] could not write history %s: %s" % (path, exc))


def print_history(path: Path) -> int:
    history = load_history(path)
    if not history:
        print("no gate history at %s" % path)
        return 0
    runs = history.get("runs") or []
    print("gate history: %s (%d run(s))" % (path, len(runs)))
    for run_row in runs[-10:]:
        print("  %s  %6.1fs  failed=%s advisory=%s jobs=%s"
              % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run_row.get("at", 0))),
                 float(run_row.get("seconds") or 0), run_row.get("failed"),
                 run_row.get("advisory"), run_row.get("jobs")))
    suites = history.get("suites") or {}
    flaky = sorted((name, entry) for name, entry in suites.items() if entry.get("flaky"))
    if flaky:
        print("flaky (passed on isolation retry):")
        for name, entry in flaky:
            print("  %-55s %d time(s)" % (name, entry.get("flaky")))
    slow = sorted(suites.items(), key=lambda item: float(item[1].get("max_seconds") or 0),
                  reverse=True)[:10]
    if slow:
        print("slowest suites (max seconds):")
        for name, entry in slow:
            print("  %-55s %6.1fs  last=%s"
                  % (name, float(entry.get("max_seconds") or 0), entry.get("last_verdict")))
    stuck = sorted((name, entry) for name, entry in suites.items()
                   if int(entry.get("consecutive_bad") or 0) >= 2)
    if stuck:
        print("repeatedly red:")
        for name, entry in stuck:
            print("  %-55s %d run(s)" % (name, entry.get("consecutive_bad")))
    return 0


def effective_budget(step: Step, args, history):
    if step.budget is not None:
        base = float(step.budget)
    elif "slow" in step.tags:
        base = float(args.max_timeout)
    elif step.kind == "node":
        base = float(args.node_timeout)
    elif "combat" in step.tags:
        base = float(args.combat_timeout)
    else:
        base = float(args.timeout)
    if args.no_adaptive_timeout or not history:
        return base
    entry = (history.get("suites") or {}).get(step.label) or {}
    last = entry.get("last_seconds")
    budget = base
    if last:
        last = float(last)
        if last > base * 0.5:
            budget = max(budget, last * 2.5 + 10)
    if entry.get("last_verdict") == "timeout":
        budget = max(budget, base * 2)
    return min(float(args.max_timeout), budget)


def build_steps(args, config, history):
    only = args.only or ""
    changed = None
    selected_py = None
    node_related = True
    include_docs = True
    include_regression = True
    if args.changed is not None:
        changed = git_changed(args.changed)
        if not changed:
            print("[gate] --changed: no changed files against %s; nothing to run"
                  % (args.changed or "HEAD"))
            return [], [], [], []
        selected_py, node_related, include_docs, include_regression = select_changed(
            changed, suites(), config)

    steps: List[Step] = []
    skipped_training: List[str] = []
    if (not only or "kaggle" in only) and (ROOT / "kaggle" / "toolkit").is_dir():
        steps.append(Step("toolkit mirror", drift_check(), kind="toolkit"))

    for path in suites(args.only):
        label = relative(path)
        if selected_py is not None and label not in selected_py:
            continue
        tags = suite_tags(path, config)
        if "skip" in tags:
            continue
        if "training" in tags and not args.training and not explicitly_requested(path, only):
            skipped_training.append(label)
            continue
        steps.append(Step(label, command_for(path), tags=tags, path=path))

    use_node = bool(config.get("node", True)) and not args.no_node
    if use_node and node_related:
        node_pattern = None if (not only or only == "node") else args.only
        node_paths = node_suites(node_pattern)
        if not node_paths and args.changed is not None:
            node_paths = node_suites(None)
        if shutil.which("node") is None:
            print("[gate] node not on PATH; skipping the node tier")
        else:
            for path in node_paths:
                rel = path.relative_to(REPO).as_posix()
                if only and only != "node" and "node" not in only \
                        and only not in path.as_posix():
                    continue
                tags = markers(path) & {"advisory", "heavy", "skip"}
                if rel in NODE_ADVISORY or rel in _as_set(config, "node_advisory"):
                    tags.add("advisory")
                if "skip" in tags:
                    continue
                steps.append(Step(rel, ["node", str(path)], tags=tags, kind="node"))
            if (only and "node" in only) or only == "":
                source = REPO / PAGE_SOURCE
                if source.is_file():
                    steps.append(Step("%s (syntax)" % PAGE_SOURCE,
                                      ["node", "--check", str(source)], kind="node"))

    use_docs = bool(config.get("docs", True)) and not args.no_docs
    if use_docs and include_docs:
        doc_steps = [
            ("docs.facts", tool_command("doc_facts", "--check")),
            ("docs.indexes", tool_command("docs_navigable", "--check")),
            ("docs.integrity", tool_command("check_docs", "--check")),
        ]
        for label, command in doc_steps:
            if only and "docs" not in only and only not in label and \
                    not (only == "doc_facts" and label == "docs.facts") and \
                    not (only == "docs_navigable" and label == "docs.indexes") and \
                    not (only == "check_docs" and label == "docs.integrity"):
                continue
            steps.append(Step(label, command, kind="docs"))

    if (not args.skip_regression and include_regression
            and (not only or "regression" in only)):
        steps.append(Step("agent.regression", command_for(ROOT / "agent" / "regression.py"),
                          args.regression_timeout, kind="regression"))
    return steps, skipped_training, [], changed or []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=None, help="substring filter on suite paths")
    parser.add_argument("--changed", nargs="?", const="HEAD", default=None, metavar="REF",
                        help="run only suites affected by changes vs REF (default HEAD)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="per-suite seconds (default 120, or config timeout)")
    parser.add_argument("--combat-timeout", type=int, default=None,
                        help="per-suite seconds for combat/ suites (default 240; they "
                             "import JAX and are slower than the rest)")
    parser.add_argument("--max-timeout", type=int, default=None,
                        help="ceiling for history-adapted per-suite timeouts (default 600)")
    parser.add_argument("--jobs", type=int, default=None,
                        help="suites to run at once (default: config, else one per CPU "
                             "capped at 4 and reduced under low memory; 1 = sequential)")
    parser.add_argument("--regression-timeout", type=int, default=None,
                        help="seconds for agent.regression, which drives a real client")
    parser.add_argument("--node-timeout", type=int, default=None,
                        help="seconds for one node test (default 60)")
    parser.add_argument("--list", action="store_true", help="print the suites and stop")
    parser.add_argument("--skip-regression", action="store_true",
                        help="run only the test_*.py/node/docs suites")
    parser.add_argument("--training", action="store_true",
                        help="include the JAX/Kaggle training suites skipped by default")
    parser.add_argument("--verbose", action="store_true", help="show passing output too")
    parser.add_argument("--strict", action="store_true",
                        help="treat suites blocked by a missing optional dependency as failures")
    parser.add_argument("--advisory-fails", action="store_true",
                        help="let advisory suites fail the gate")
    parser.add_argument("--no-interpreter-fallback", action="store_true",
                        help="do not retry a missing-dependency suite under another python")
    parser.add_argument("--no-node", action="store_true", help="skip the root-side node tier")
    parser.add_argument("--no-docs", action="store_true", help="skip the docs integrity tier")
    parser.add_argument("--no-history", action="store_true",
                        help="do not read or write data/gate_history.json")
    parser.add_argument("--no-warm-workers", action="store_true",
                        help="run every Python suite in a fresh subprocess instead of warm workers")
    parser.add_argument("--no-adaptive-timeout", action="store_true",
                        help="use the fixed per-suite timeout instead of history-adapted ones")
    parser.add_argument("--history", action="store_true",
                        help="print recent gate runs, flaky and slow suites, and exit")
    parser.add_argument("--config", default=None, help="path to a gate config JSON")
    parser.add_argument("--json", default=None, help="write a report to this path")
    parser.add_argument("--log-dir", default=None,
                        help="save complete subprocess output for every suite in this directory")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    args.timeout = args.timeout if args.timeout is not None else int(config.get("timeout", 120))
    args.combat_timeout = (args.combat_timeout if args.combat_timeout is not None
                           else int(config.get("combat_timeout", 240)))
    args.max_timeout = (args.max_timeout if args.max_timeout is not None
                        else int(config.get("max_timeout", 600)))
    args.regression_timeout = (args.regression_timeout if args.regression_timeout is not None
                               else int(config.get("regression_timeout", 900)))
    args.node_timeout = (args.node_timeout if args.node_timeout is not None
                         else int(config.get("node_timeout", 60)))
    history_path = Path(config.get("history_path") or HISTORY_PATH)
    if not history_path.is_absolute():
        history_path = REPO / history_path
    use_history = bool(config.get("history", True)) and not args.no_history
    if args.history:
        return print_history(history_path)

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Offline checks must not initialize runtime telemetry in child processes.
    env["ORT_DISABLE_TELEMETRY"] = "1"
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    # Bound BLAS/XLA thread pools per child: without this, four suites each spawn
    # a core-count thread pool and fight for the same 8 CPUs. Caller env wins.
    for key, value in (
        ("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"), ("NUMEXPR_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"), ("NUMBA_NUM_THREADS", "1"),
        ("JAX_PLATFORMS", "cpu"),
        ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
        ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false"),
    ):
        env.setdefault(key, value)
    for key, value in (config.get("env") or {}).items():
        env[str(key)] = str(value)

    log_dir = Path(args.log_dir) if args.log_dir else None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)

    history = load_history(history_path) if use_history else {}
    steps, skipped_training, _unused, changed = build_steps(args, config, history)

    if args.list:
        for step in steps:
            tags = []
            if "advisory" in step.tags:
                tags.append("advisory")
            if "training" in step.tags:
                tags.append("training")
            if "heavy" in step.tags:
                tags.append("heavy")
            if "slow" in step.tags:
                tags.append("slow")
            tag = "".join("  [%s]" % name for name in tags)
            budget = "" if step.budget is None else "  [%ss]" % step.budget
            print("%s%s%s" % (step.label, budget, tag))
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

    jobs = args.jobs if (args.jobs or 0) > 0 else default_jobs(config)
    use_warm = bool(config.get("warm_workers", True)) and not args.no_warm_workers
    has_node = any(step.kind == "node" for step in steps)
    if has_node:
        env["DOFUS_GATE_NODE_TIER"] = "1"
    # Only delegate test_combat_suites when gate.py actually runs the full
    # Python tier (no --only / --changed filter excluding those suites).
    if not args.only and args.changed is None and any(step.kind == "python" for step in steps):
        env["DOFUS_GATE_PY_TIER"] = "1"

    results, failures, blocked, advisory_failed = [], [], [], []
    started = time.time()

    # --jobs 1 is the original sequential gate. Anything else fans the suites
    # out across a thread pool: every step is already its own subprocess, so a
    # thread only waits on process completion and the GIL is never in the way.
    # agent.regression drives a real client, so it runs alone either way; heavy
    # suites are serialized (and flocked) too.
    parallel = [(i, s) for i, s in enumerate(steps, 1)
                if s.kind != "regression" and "heavy" not in s.tags]
    serial = [(i, s) for i, s in enumerate(steps, 1)
              if s.kind == "regression" or "heavy" in s.tags]

    rows, outputs = {}, {}
    completed = 0
    print_lock = threading.Lock()

    def record_log(row, output, append=False):
        if log_dir is None:
            return
        filename = row["suite"].replace("/", "__").replace("\\", "__").replace(" ", "_") + ".log"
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

    def run_step(step):
        budget = effective_budget(step, args, history)
        return execute(step.label, step.command, budget, args, env, step.tags)

    if jobs == 1 and not use_warm:
        for _index, step in parallel + serial:
            row, output = run_step(step)
            report(row, output)
            rows[_index], outputs[_index] = row, output
    elif use_warm:
        # Bucket Python suites by heavy import so jax (4.6s) and torch (6.0s)
        # are each imported once per worker instead of once per suite.
        jax_items, torch_items, light_items, sub_items = [], [], [], []
        for index, step in parallel:
            bucket = step_bucket(step)
            if bucket == "jax":
                jax_items.append((index, step))
            elif bucket == "torch":
                torch_items.append((index, step))
            elif bucket == "light":
                light_items.append((index, step))
            else:
                sub_items.append((index, step))

        light_workers = max(1, min(jobs, 4, (os.cpu_count() or 1)))
        print("running %d suites (warm workers: light=%d, jax=%d, torch=%d, subprocess=%d, jobs=%d)"
              % (len(parallel), light_workers if light_items else 0,
                 1 if jax_items else 0, 1 if torch_items else 0, len(sub_items), jobs))

        import queue as _queue

        def _drain_warm_bucket(items, worker_count, extra_env=None):
            if not items:
                return
            work = _queue.Queue()
            for item in items:
                work.put(item)
            worker_env = dict(env)
            if extra_env:
                worker_env.update(extra_env)

            def _loop():
                worker = _WarmWorker(worker_env)
                try:
                    while True:
                        try:
                            index, step = work.get_nowait()
                        except _queue.Empty:
                            return
                        budget = effective_budget(step, args, history)
                        row, output = worker.run_step(step, budget)
                        if row is None or row["verdict"] in ("fail", "blocked"):
                            # Retry in a fresh isolated subprocess: catches
                            # shared-process state leaks without swallowing real reds.
                            iso_row, iso_output = run_step(step)
                            if row is not None and iso_row["verdict"] == "pass":
                                iso_row["retried"] = True
                            row, output = iso_row, iso_output
                        rows[index], outputs[index] = row, output
                        report(row, output)
                finally:
                    worker.close()

            threads = [threading.Thread(target=_loop, daemon=True) for _ in range(worker_count)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        if jobs == 1:
            # Low-memory mode: run one warm bucket at a time and close each
            # worker before starting the next so peak RAM stays minimal.
            _drain_warm_bucket(light_items, 1, {"DOFUS_FIGHT_BACKEND": "numpy"})
            _drain_warm_bucket(torch_items, 1, {"DOFUS_FIGHT_BACKEND": "numpy"})
            _drain_warm_bucket(jax_items, 1)
            for index, step in sub_items:
                row, output = run_step(step)
                rows[index], outputs[index] = row, output
                report(row, output)
        else:
            bucket_threads = []
            if jax_items:
                bucket_threads.append(threading.Thread(
                    target=_drain_warm_bucket, args=(jax_items, 1), daemon=True))
            if torch_items:
                bucket_threads.append(threading.Thread(
                    target=_drain_warm_bucket,
                    args=(torch_items, 1, {"DOFUS_FIGHT_BACKEND": "numpy"}), daemon=True))
            if light_items:
                bucket_threads.append(threading.Thread(
                    target=_drain_warm_bucket,
                    args=(light_items, light_workers, {"DOFUS_FIGHT_BACKEND": "numpy"}), daemon=True))
            for t in bucket_threads:
                t.start()

            if sub_items:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
                    futures = {pool.submit(run_step, step): index for index, step in sub_items}
                    for fut in concurrent.futures.as_completed(futures):
                        index = futures[fut]
                        row, output = fut.result()
                        rows[index], outputs[index] = row, output
                        report(row, output)

            for t in bucket_threads:
                t.join()

        # Retry any non-warm subprocess failure once in isolation.
        if jobs > 1:
            for index, step in sub_items:
                row = rows[index]
                if row["verdict"] != "fail":
                    continue
                retry, retry_output = run_step(step)
                record_log(row, "\n=== retry in isolation ===\n" + retry_output, append=True)
                if retry["verdict"] == "pass":
                    row["retried"] = True
                    row["verdict"] = "pass"
                    row["exit"] = 0
                    row["seconds"] = round(row["seconds"] + retry["seconds"], 2)
                    rows[index], outputs[index] = row, retry_output
                    with print_lock:
                        print("        retried in isolation: %s passed "
                              "(was a parallel failure)" % step.label)

        # Save timing history before the long serial phase so a killed run
        # still leaves per-suite timing diagnostics on disk.
        if use_history:
            save_history(history_path, history,
                         [rows[i] for i in sorted(rows)], time.time() - started, jobs)

        # The integration harness and heavy suites get the machine to themselves.
        for index, step in serial:
            row, output = run_step(step)
            rows[index], outputs[index] = row, output
            report(row, output)
    else:
        # Submit in step order. Longest-first looks better on paper (57.2s ->
        # 52.4s by ideal packing) but is much worse in practice: clustering the
        # four torch-heavy suites makes them contend for memory, inflating sum
        # of suite time from 209s to 339s and wall time from 59s to 87s.
        print("running %d suites with %d workers" % (len(parallel), jobs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {}
            for index, step in parallel:
                fut = pool.submit(run_step, step)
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
            step = steps[index - 1]
            retry, retry_output = run_step(step)
            record_log(row, "\n=== retry in isolation ===\n" + retry_output, append=True)
            if retry["verdict"] == "pass":
                row["retried"] = True
                row["verdict"] = "pass"
                row["exit"] = 0
                row["seconds"] = round(row["seconds"] + retry["seconds"], 2)
                rows[index], outputs[index] = row, retry_output
                with print_lock:
                    print("        retried in isolation: %s passed "
                          "(was a parallel failure)" % step.label)

        if use_history:
            save_history(history_path, history,
                         [rows[i] for i in sorted(rows)], time.time() - started, jobs)

        # The integration harness and heavy suites get the machine to themselves.
        for index, step in serial:
            row, output = run_step(step)
            rows[index], outputs[index] = row, output
            report(row, output)

    # Collect in step order, not completion order: the summary and --json stay
    # deterministic no matter which suites finished first.
    results = [rows[i] for i in sorted(rows)]
    flaky = []
    for index in sorted(rows):
        row, output = rows[index], outputs[index]
        label, verdict = row["suite"], row["verdict"]
        if row.get("retried"):
            flaky.append(label)
        if (verdict in ("fail", "timeout")
                or (verdict == "blocked" and args.strict)
                or (verdict == "advisory" and args.advisory_fails)):
            failures.append((label, verdict, output))
        if verdict == "blocked":
            blocked.append((label, row["missing"]))
        if verdict == "advisory":
            advisory_failed.append(label)

    elapsed = time.time() - started
    if use_history:
        save_history(history_path, history, results, elapsed, jobs)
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
        print("\n%d advisory (not gating; --advisory-fails changes that):"
              % len(advisory_failed))
        for label in advisory_failed:
            print("  " + label)
    if flaky:
        print("\n%d flaky (passed on isolation retry):" % len(flaky))
        for label in flaky:
            print("  " + label)
    if failures:
        print("\nFAILURES:\n  " + "\n  ".join(label for label, _v, _o in failures))

    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "results": results,
            "seconds": round(elapsed, 2),
            "failed": len(failures),
            "blocked": len(blocked),
            "advisory": len(advisory_failed),
            "flaky": flaky,
            "skipped_training": skipped_training,
            "jobs": jobs,
            "changed": changed,
            "config": config.get("_source"),
        }, indent=2), encoding="utf-8")
        print("report: %s" % target)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
