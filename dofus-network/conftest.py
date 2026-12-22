"""Root conftest for dofus-network pytest runs.

Pytest imports this module before any test module under dofus-network/,
so setting JAX and BLAS/OpenMP thread caps here protects direct pytest
runs even when launched without tools/run_pytest_heavy.sh or gate.py.
Uses setdefault so caller-provided env always wins.

Also auto-tags collected tests with `heavy`, `training`, and `advisory`
markers matching tools/gate.py so `pytest -m "not heavy and not training"`
works out of the box, and skips the CLI tool `ai/test_egress.py`.
"""
import os
from pathlib import Path

import pytest

# Thread & memory caps (setdefault: caller env wins).
for _key, _value in (
    ("JAX_PLATFORMS", "cpu"),
    ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
    ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false"),
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMBA_NUM_THREADS", "1"),
    ("ORT_DISABLE_TELEMETRY", "1"),
    ("DOTNET_CLI_TELEMETRY_OPTOUT", "1"),
):
    os.environ.setdefault(_key, _value)

_ROOT = Path(__file__).resolve().parent

# Proxy-probing CLI named test_*.py, not a pytest suite.
collect_ignore = ["ai/test_egress.py"]

_HEAVY_SUITES = frozenset({
    "combat/test_env_mechanics.py",
    "combat/test_live_adapter_mech.py",
    "combat/test_generate_encounters.py",
    "combat/test_train_warmstart.py",
    "combat/test_mech_net.py",
    "combat/test_grid_train.py",
})

_TRAINING_SUITES = frozenset({
    "combat/test_duel_value.py",
    "combat/test_env_mechanics.py",
    "combat/test_grid_model.py",
    "combat/test_grid_train.py",
    "combat/test_mech_net.py",
    "combat/test_strike_economy.py",
    "tools/test_distill_beam.py",
})

_ADVISORY_SUITES = frozenset({
    "combat/test_combat_integrity.py",
    "combat/test_effect_id_hardcodes.py",
})


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    for item in items:
        try:
            rel = Path(str(item.fspath)).resolve().relative_to(_ROOT).as_posix()
        except ValueError:
            continue
        if rel in _HEAVY_SUITES:
            item.add_marker(pytest.mark.heavy)
        if rel in _TRAINING_SUITES:
            item.add_marker(pytest.mark.training)
        if rel in _ADVISORY_SUITES:
            item.add_marker(pytest.mark.advisory)


@pytest.fixture(scope="session")
def monsters_full():
    """Session-cached `data/cache/monsters_full.json` (read-only)."""
    import json
    path = _ROOT / "data" / "cache" / "monsters_full.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def live_graph():
    """Session-cached `combat.encounter.live_adapter.load_graph()` tuple."""
    from combat.encounter.live_adapter import load_graph
    return load_graph()
