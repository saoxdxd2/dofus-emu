#!/usr/bin/env bash
# run_pytest_fast.sh — fast local pytest runner for light (non-heavy, non-training) suites.
#
# Usage (from repo root or dofus-network/):
#   dofus-network/tools/run_pytest_fast.sh
#   dofus-network/tools/run_pytest_fast.sh combat/test_aura.py -q
#   dofus-network/tools/run_pytest_fast.sh --durations=20
#
# What it does:
#   - Forces DOFUS_FIGHT_BACKEND=numpy (skips 4.6s JAX import + XLA compile).
#   - Excludes `heavy`, `training`, and `advisory` markers automatically unless
#     caller supplies `-m`.
#   - Uses pytest-xdist (`-n <jobs> --dist loadfile`) if installed, otherwise
#     runs serially in a single warm process.
#   - Sets safe thread caps (caller env wins).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NETWORK_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(dirname "$NETWORK_DIR")"

if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PY="$REPO_ROOT/.venv/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

: "${DOFUS_FIGHT_BACKEND:=numpy}"; export DOFUS_FIGHT_BACKEND
: "${OMP_NUM_THREADS:=1}"; export OMP_NUM_THREADS
: "${OPENBLAS_NUM_THREADS:=1}"; export OPENBLAS_NUM_THREADS
: "${MKL_NUM_THREADS:=1}"; export MKL_NUM_THREADS
: "${NUMEXPR_NUM_THREADS:=1}"; export NUMEXPR_NUM_THREADS
: "${VECLIB_MAXIMUM_THREADS:=1}"; export VECLIB_MAXIMUM_THREADS
: "${NUMBA_NUM_THREADS:=1}"; export NUMBA_NUM_THREADS
: "${PYTHONUNBUFFERED:=1}"; export PYTHONUNBUFFERED

ARGS=("$@")
has_marker=0
for arg in "${ARGS[@]}"; do
    case "$arg" in
        -m|-m?*|--markers) has_marker=1 ;;
    esac
done
if [[ "$has_marker" -eq 0 ]]; then
    ARGS+=(-m "not heavy and not training and not advisory")
fi

has_n=0
for arg in "${ARGS[@]}"; do
    case "$arg" in
        -n|-n?*|--numprocesses|--numprocesses=*) has_n=1 ;;
    esac
done
if [[ "$has_n" -eq 0 ]] && "$PY" -c "import importlib.metadata as m; m.version('pytest-xdist')" >/dev/null 2>&1; then
    JOBS="${DOFUS_PYTEST_JOBS:-4}"
    ARGS+=(-n "$JOBS" --dist loadfile)
fi

cd "$NETWORK_DIR"
exec "$PY" -m pytest "${ARGS[@]}"
