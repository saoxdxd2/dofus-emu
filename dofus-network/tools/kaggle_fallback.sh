#!/usr/bin/env bash
# Kaggle auth fallback helper.
#
# Primary credential stays as-is (~/.kaggle/access_token, current account).
# Fallback token (second account) lives OUTSIDE the repo at
#   ~/.kaggle/access_token_fallback   (chmod 600, never commit)
# or override its path with KAGGLE_FALLBACK_TOKEN_FILE.
#
# Usage:
#   source tools/kaggle_fallback.sh   # defines kaggle_fb + use_fallback_if_needed
#   kaggle_fb quota                   # primary first; fallback only on failure
#   use_fallback_if_needed            # export KAGGLE_API_TOKEN=fallback when
#                                     # primary quota TPU remaining == 0 or auth fails
#   tools/kaggle_fallback.sh run kernels status <slug>   # standalone exec mode
#
# Multi-account slots (one key per 2 classes, 8 accounts for 16 classes):
#   primary                  ~/.kaggle/access_token              (classes 1-2)
#   ~/.kaggle/access_token_fallback        (classes 3-4)
#   ~/.kaggle/access_token_fallback2..7    (classes 5-16)
# Run a command as a specific slot:  kaggle_as 3 quota   (slot 0 = primary)

FALLBACK_FILE="${KAGGLE_FALLBACK_TOKEN_FILE:-$HOME/.kaggle/access_token_fallback}"

_kaggle_fallback_token() {
    [ -f "$FALLBACK_FILE" ] && tr -d '\r\n' <"$FALLBACK_FILE"
}

use_fallback_if_needed() {
    local tok q
    tok="$(_kaggle_fallback_token)"
    if [ -z "$tok" ]; then
        echo "[kaggle-fallback] no fallback token at $FALLBACK_FILE" >&2
        return 1
    fi
    q="$(kaggle quota 2>/dev/null)"
    if [ $? -ne 0 ] || ! printf '%s' "$q" | grep -q "TPU"; then
        echo "[kaggle-fallback] primary auth check failed -> using fallback token" >&2
        export KAGGLE_API_TOKEN="$tok"
        return 0
    fi
    # TPU remaining == 0 (e.g. "TPU  20.00h  0.00h  20.00h") -> primary spent
    if printf '%s' "$q" | awk '$1=="TPU" && $3=="0.00h" {found=1} END{exit !found}'; then
        echo "[kaggle-fallback] primary TPU quota exhausted -> using fallback token" >&2
        export KAGGLE_API_TOKEN="$tok"
        return 0
    fi
    echo "[kaggle-fallback] primary OK, keeping current credentials" >&2
    return 0
}

kaggle_fb() {
    kaggle "$@" && return 0
    local rc=$?
    if use_fallback_if_needed; then
        echo "[kaggle-fallback] retrying with fallback: kaggle $*" >&2
        kaggle "$@"
        return $?
    fi
    return $rc
}

# kaggle_as <slot> <args…>: run kaggle as account slot (0=primary, 1=fallback, 2..7=fallback2..7)
kaggle_as() {
    local slot="$1"; shift
    local f
    if [ "$slot" = "0" ] || [ -z "$slot" ]; then
        kaggle "$@"
        return $?
    elif [ "$slot" = "1" ]; then
        f="$HOME/.kaggle/access_token_fallback"
    else
        f="$HOME/.kaggle/access_token_fallback$slot"
    fi
    [ -f "$f" ] || { echo "[kaggle-fallback] no token file for slot $slot: $f" >&2; return 1; }
    KAGGLE_API_TOKEN="$(tr -d '\r\n' <"$f")" kaggle "$@"
}

if [ "${BASH_SOURCE[0]:-}" = "$0" ] && [ "${1:-}" = "run" ]; then
    shift
    source "$0" 2>/dev/null || true
    kaggle_fb "$@"
    exit $?
fi
