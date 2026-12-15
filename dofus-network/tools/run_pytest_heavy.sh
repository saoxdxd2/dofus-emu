#!/usr/bin/env bash
# run_pytest_heavy.sh — serialize heavy JAX pytest suites on this 7.7GB host.
#
# Usage (from dofus-network/, in agent dispatches):
#   tools/run_pytest_heavy.sh combat/test_env_mechanics.py -q
#   tools/run_pytest_heavy.sh combat/test_mech_net.py combat/test_grid_train.py -q
#   tools/run_pytest_heavy.sh combat/test_buff_valuation41.py -q   # light: no lock
#
# Why: several agents running heavy JAX suites at once OOM the host
# (each XLA compile spikes GBs). If ANY argument names a heavy suite
# (test_env_mechanics, test_live_adapter_mech, test_generate_encounters,
# test_train_warmstart, test_mech_net, test_grid_train — matched as a
# substring of any arg, so paths, ::node ids and -k expressions count),
# this wrapper takes an exclusive flock on /tmp/opencode/pytest-heavy.lock
# via flock(1) and holds it for the whole pytest run, waiting indefinitely
# for a previous heavy run to finish. Light suites run unlocked.
# Do NOT parallelize heavy suites yourself (no xdist, no background &):
# the flock is the serialization mechanism.
#
# Memory/thread caps are setdefault (caller env wins):
#   JAX_PLATFORMS=cpu
#   XLA_PYTHON_CLIENT_PREALLOCATE=false
#   OMP_NUM_THREADS=2
#   XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
#     (probed valid on jax 0.9.0: an unknown XLA_FLAGS entry aborts the
#      run with "Unknown flag in XLA_FLAGS"; this flag runs clean)
#   PYTHONUNBUFFERED=1
# PYTHON env var overrides the interpreter (default python3, invoked as
# `python3 -m pytest` so cwd-based combat.* imports resolve).
# Appends `-p no:cacheprovider` unless the caller already passes -p.
# Exit status is pytest's exit status.
set -u

LOCK_FILE="/tmp/opencode/pytest-heavy.lock"
PY="${PYTHON:-python3}"

: "${JAX_PLATFORMS:=cpu}"; export JAX_PLATFORMS
: "${XLA_PYTHON_CLIENT_PREALLOCATE:=false}"; export XLA_PYTHON_CLIENT_PREALLOCATE
: "${OMP_NUM_THREADS:=2}"; export OMP_NUM_THREADS
: "${XLA_FLAGS:=--xla_cpu_multi_thread_eigen=false}"; export XLA_FLAGS
: "${PYTHONUNBUFFERED:=1}"; export PYTHONUNBUFFERED

# --- ensure-maps: parity with ensure_maps() in tools/gate.py ---
# data/maps is gitignored (2697 files, main checkout only), so a fresh
# linked worktree has none and suites FileNotFoundError on
# data/maps/100139008.json. If missing here but present in $DOFUS_MAPS_DIR
# or the main checkout (git-common-dir's parent; fallback: the
# .worktrees/<id> layout), symlink the dir in. Read-only share: no gate
# suite writes into data/maps (grep-verified; only explicit non-gate
# tools do). Existing target (real dir, working symlink) untouched; a
# broken symlink is removed and re-provisioned. A relative
# $DOFUS_MAPS_DIR is absolutized first (ln -s would otherwise store it
# verbatim, to be resolved from the link's dir -- a broken link).
# Absent everywhere, suites fail as before.
ensure_maps() {
  local network_dir repo_root target sentinel source common main_root env_dir
  network_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  repo_root="$(dirname "$network_dir")"
  target="$network_dir/data/maps"
  sentinel="$target/100139008.json"
  if [ -f "$sentinel" ]; then
    return 0
  fi
  if [ -L "$target" ] && [ ! -e "$target" ]; then
    # Broken symlink (e.g. a verbatim relative $DOFUS_MAPS_DIR stored by
    # an older version): remove the link only -- never a real dir/file --
    # and fall through to re-provision.
    printf '[run_pytest_heavy] %s is a broken symlink; removing it and re-provisioning\n' "$target" >&2
    rm -f "$target"
  elif [ -e "$target" ] || [ -L "$target" ]; then
    printf '[run_pytest_heavy] %s exists but %s is missing; leaving it untouched\n' "$target" "$sentinel" >&2
    return 0
  fi
  source=""
  if [ -n "${DOFUS_MAPS_DIR:-}" ]; then
    env_dir="${DOFUS_MAPS_DIR}"
    case "$env_dir" in
      "~/"*) env_dir="${HOME:-}/${env_dir#"~/"}" ;;
      "~") env_dir="${HOME:-}" ;;
    esac
    if [ -f "$env_dir/100139008.json" ]; then
      source="$(cd "$env_dir" 2>/dev/null && pwd)"
    fi
  fi
  if [ -z "$source" ]; then
    common="$(git -C "$network_dir" rev-parse --git-common-dir 2>/dev/null)"
    case "$common" in
      "") ;;
      /*) ;;
      *) common="$network_dir/$common" ;;
    esac
    if [ -n "$common" ] && [ "$(basename "$common")" = ".git" ]; then
      main_root="$(dirname "$common")"
      if [ "$main_root" != "$repo_root" ] && [ -f "$main_root/dofus-network/data/maps/100139008.json" ]; then
        source="$main_root/dofus-network/data/maps"
      fi
    fi
    if [ -z "$source" ] && [ "$(basename "$(dirname "$repo_root")")" = ".worktrees" ]; then
      main_root="$(dirname "$(dirname "$repo_root")")"
      if [ -f "$main_root/dofus-network/data/maps/100139008.json" ]; then
        source="$main_root/dofus-network/data/maps"
      fi
    fi
  fi
  if [ -z "$source" ]; then
    printf '[run_pytest_heavy] data/maps missing here and absent from $DOFUS_MAPS_DIR and the main checkout; suites that need 100139008.json will fail FileNotFoundError as before\n' >&2
    return 0
  fi
  mkdir -p "$(dirname "$target")"
  if ln -s "$source" "$target"; then
    printf '[run_pytest_heavy] data/maps missing in this checkout; symlinked %s -> %s (read-only share, gitignored)\n' "$target" "$source" >&2
  else
    printf '[run_pytest_heavy] ERROR: could not symlink %s -> %s\n' "$target" "$source" >&2
  fi
  return 0
}
ensure_maps

ARGS=("$@")
has_plugin=0
for arg in "${ARGS[@]}"; do
  case "$arg" in
    -p|-p?*|--plugin|--plugin=*) has_plugin=1 ;;
  esac
done
if [ "$has_plugin" -eq 0 ]; then
  ARGS+=(-p no:cacheprovider)
fi

heavy=0
for arg in "$@"; do
  case "$arg" in
    *test_env_mechanics*|*test_live_adapter_mech*|*test_generate_encounters*|*test_train_warmstart*|*test_mech_net*|*test_grid_train*) heavy=1 ;;
  esac
done

if [ "$heavy" -eq 1 ]; then
  if ! command -v flock >/dev/null 2>&1; then
    echo "[run_pytest_heavy] ERROR: flock not found in PATH; cannot serialize heavy suite" >&2
    exit 127
  fi
  mkdir -p "$(dirname "$LOCK_FILE")"
  exec 9>>"$LOCK_FILE"
  printf '[run_pytest_heavy] %s heavy suite: waiting for exclusive flock on %s (blocks until prior heavy run exits)\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$LOCK_FILE" >&2
  flock -x 9
  flock_status=$?
  if [ "$flock_status" -ne 0 ]; then
    printf '[run_pytest_heavy] ERROR: flock -x 9 failed (exit %s) on %s; refusing to run heavy suite unlocked\n' "$flock_status" "$LOCK_FILE" >&2
    exec 9>&-
    exit 127
  fi
  printf '[run_pytest_heavy] %s flock acquired: running pytest serialized\n' "$(date '+%Y-%m-%d %H:%M:%S')" >&2
  "$PY" -m pytest "${ARGS[@]}"
  status=$?
  exec 9>&-
  exit "$status"
fi

exec "$PY" -m pytest "${ARGS[@]}"
