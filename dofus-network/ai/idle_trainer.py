"""Idle trainer (D32): training runs when nothing else does, candidates only.

The live loop writes `autopilot.<instance>.lock` while it drives a client, and
the desktop bridge answers `/agent/health` whenever a window is open.  This
trainer refuses to start if any autopilot lock exists or the bridge answers:
when the machine is busy the CPU belongs to play, not to training.  When the
last loop ends the run has just produced data, and that is the moment a round
costs nothing.

What a run does:

* **prompt** (default): one self-improvement round over the labelled/captured
  utterances (`ai/self_improve.py`).  The learned phrase table is memory, not
  a model artifact, and is only replaced when `agent.self_improve.gate`
  accepts the candidate on held-out data; every promotion is backed up under
  `data/self_improve/rollback/`.
* **verifier**: resumes `ai/train_verifier_head.py` from the last checkpoint
  and writes `models/verifier_head.candidate.onnx` only -- never the live
  artifact.  The gate decision is recorded in the round ledger; adopting the
  candidate is a deliberate `ai/self_improve.py --backend verifier --rounds 1`.

Usage (what `desktop/AiPanel.cs` starts after the last loop exits)::

    python ai/idle_trainer.py --once --max-seconds 90
    python ai/idle_trainer.py --once --backend verifier --max-seconds 90
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.paths import app_data_root  # noqa: E402


def active_locks(root: Optional[Path] = None) -> List[Path]:
    """Every autopilot lock file currently present (per-instance and legacy)."""
    base = Path(root) if root is not None else app_data_root()
    found: List[Path] = []
    try:
        found.extend(sorted(base.glob("autopilot*.lock")))
    except OSError:
        pass
    legacy = REPO_ROOT / "autopilot.lock"
    if legacy.is_file():
        found.append(legacy)
    return [path for path in found if path.is_file()]


def bridge_busy() -> bool:
    """Whether a desktop client bridge is answering health checks."""
    try:
        from agent import bridge
        return bool(bridge.reachable())
    except Exception:  # noqa: BLE001 - no bridge module/answer means nobody is playing
        return False


def refusal_reason(root: Optional[Path] = None) -> Optional[str]:
    """Why training must not start right now, or None when the machine is idle."""
    locks = active_locks(root)
    if locks:
        return "autopilot lock present: %s" % ", ".join(path.name for path in locks)
    if bridge_busy():
        return "client bridge is answering"
    return None


def run_once(max_seconds: float = 90.0, backend: str = "prompt",
             root: Optional[Path] = None, learning: Optional[Path] = None,
             epochs: int = 60) -> Dict[str, Any]:
    reason = refusal_reason(root)
    if reason:
        return {"ok": True, "ran": False, "reason": reason}
    from ai import self_improve as rounds

    started = time.time()
    if backend == "verifier":
        result = rounds.run_verifier_rounds(
            rounds=1, root=root, epochs=epochs, max_seconds=max_seconds,
            allow_promote=False)
    else:
        result = rounds.run_prompt_rounds(
            rounds=1, learning=learning, root=root, max_seconds=max_seconds)
    result["ran"] = True
    result["seconds"] = round(time.time() - started, 2)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    from agent.jsonio import utf8_console
    utf8_console()
    parser = argparse.ArgumentParser(description="Idle trainer: candidate-only self-improvement")
    parser.add_argument("--once", action="store_true",
                        help="run one round and exit (what the desktop host starts)")
    parser.add_argument("--max-seconds", type=float, default=90.0)
    parser.add_argument("--interval", type=float, default=300.0,
                        help="wait between rounds when not --once")
    parser.add_argument("--backend", choices=("prompt", "verifier"), default="prompt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--learning", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.once:
        result = run_once(args.max_seconds, args.backend, args.root, args.learning,
                          args.epochs)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif not result.get("ran"):
            print("idle trainer idle: %s" % result.get("reason"))
        else:
            promoted = int(result.get("promoted") or 0)
            print("idle trainer finished in %.2fs: %s"
                  % (float(result.get("seconds") or 0.0),
                     "promoted %d candidate(s)" % promoted if promoted
                     else "no promotion"))
        return 0

    while True:
        reason = refusal_reason(args.root)
        if reason:
            print("idle trainer waiting: %s" % reason, flush=True)
            time.sleep(max(1.0, args.interval))
            continue
        result = run_once(args.max_seconds, args.backend, args.root, args.learning,
                          args.epochs)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
