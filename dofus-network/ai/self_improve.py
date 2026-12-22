"""Self-improvement rounds: resume, train briefly, score held-out, promote only on gain.

D34's loop, implemented over the two artifacts this project can actually score
without a live account:

* **prompt** (default, fast, offline): the learned prompt table
  (`data/prompt_learning.json`) -- exact phrases plus the tiny Naive Bayes tool
  classifier from `agent/self_improve.py`.  Each round resumes from the live
  table, learns the training split of the labelled utterances, scores the
  held-out split as `accuracy - 0.5 * ECE`, and replaces the live table only if
  `agent.self_improve.gate` accepts the candidate.  Every decision lands in
  `data/self_improve/rounds.jsonl`; a promotion backs up the incumbent so
  `--rollback` restores it.
* **verifier**: `ai/train_verifier_head.py` resumed from the last checkpoint,
  scored on `data/verifier_sft/val.jsonl` through ONNX Runtime with the same
  gate.  Candidate artifacts are `models/verifier_head.candidate.onnx`; the
  live artifact is only replaced after the gate accepts it.

Usage (from ``dofus-network``)::

    python ai/self_improve.py --rounds 3
    python ai/self_improve.py --backend verifier --rounds 1
    python ai/self_improve.py --status
    python ai/self_improve.py --rollback data/prompt_learning.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import self_improve as SI  # noqa: E402
from agent.prompt_engine import understand  # noqa: E402

LABELLED = REPO_ROOT / "data" / "utterances" / "labelled.jsonl"
CAPTURE = REPO_ROOT / "data" / "utterances" / "capture.jsonl"
VERIFIER_TRAIN = REPO_ROOT / "data" / "verifier_sft" / "train.jsonl"
VERIFIER_VAL = REPO_ROOT / "data" / "verifier_sft" / "val.jsonl"
VERIFIER_TRAINER = REPO_ROOT / "ai" / "train_verifier_head.py"
VERIFIER_LIVE = REPO_ROOT / "models" / "verifier_head.onnx"
VERIFIER_CANDIDATE = REPO_ROOT / "models" / "verifier_head.candidate.onnx"
VERIFIER_PT = REPO_ROOT / "models" / "verifier_head.pt"
VERIFIER_CANDIDATE_PT = REPO_ROOT / "models" / "verifier_head.candidate.pt"


# -- prompt backend --------------------------------------------------------

def _load_utterance_rows(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = set()
    for path in paths:
        for row in SI._read_jsonl(Path(path)):
            text = row.get("goal") or row.get("text") or row.get("utterance")
            if not text or not row.get("tool"):
                continue
            key = SI.normalize(text)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"goal": str(text), "tool": str(row["tool"]),
                         "args": row.get("args") or {}})
    return rows


def split_rows(rows: Sequence[Dict[str, Any]], holdout_mod: int = 4
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic train/holdout split by a hash of the normalized text."""
    train: List[Dict[str, Any]] = []
    holdout: List[Dict[str, Any]] = []
    for row in rows:
        digest = hashlib.sha1(SI.normalize(row["goal"]).encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % holdout_mod
        (holdout if bucket == 0 else train).append(row)
    if len(holdout) < 8 or len(train) < 8:
        holdout = list(rows[::3])
        train = [row for i, row in enumerate(rows) if i % 3 != 0]
    return train, holdout


def _predict_with(learner: SI.PromptLearner):
    def predict(row: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        understanding = understand(row["goal"], allow_llm=False, learner=learner)
        return understanding.to_command(), understanding.confidence
    return predict


def _learn_rows(learner: SI.PromptLearner, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from agent.commands import from_tool

    for row in rows:
        command = from_tool(row["tool"], row.get("args") or {}, row["goal"])
        learner.record(row["goal"], command, source="labelled")
    fit = learner.fit_tool_model(rows)
    learner.save()
    return fit


def run_prompt_rounds(*, rounds: int = 3, learning: Optional[Path] = None,
                      root: Optional[Path] = None, max_seconds: float = 0.0,
                      holdout_mod: int = 4, rows: Optional[Sequence[Dict[str, Any]]] = None,
                      json_out: bool = False) -> Dict[str, Any]:
    """Run `rounds` prompt-table rounds; return the ledger rows they wrote."""
    learning = Path(learning) if learning is not None else SI.learning_path()
    root = Path(root) if root is not None else SI.DATA_DIR
    rows = list(rows) if rows is not None else _load_utterance_rows([LABELLED, CAPTURE])
    if len(rows) < SI.MIN_TRAIN_ROWS:
        result = {"backend": "prompt", "ok": False,
                  "reason": "not enough labelled utterances (%d)" % len(rows),
                  "rounds": []}
        if json_out:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    train, holdout = split_rows(rows, holdout_mod)
    live = SI.PromptLearner(learning)
    incumbent_eval = SI.score_predictions(holdout, _predict_with(live))
    started = time.time()
    written: List[Dict[str, Any]] = []
    promoted = 0
    for round_no in range(1, max(1, rounds) + 1):
        if max_seconds and time.time() - started > max_seconds:
            break
        # Resume from the live table: a promoted round becomes the next
        # round's starting point; a rejected one leaves the incumbent intact.
        candidate = SI.PromptLearner(learning)
        candidate.aliases = copy.deepcopy(live.aliases)
        candidate.model = copy.deepcopy(live.model)
        _learn_rows(candidate, train)
        candidate_eval = SI.score_predictions(holdout, _predict_with(candidate))
        decision = SI.gate(incumbent_eval, candidate_eval)
        row: Dict[str, Any] = {
            "kind": "round", "backend": "prompt", "round": round_no,
            "at": SI._now_iso(), "ts": time.time(),
            "train_rows": len(train), "holdout_rows": len(holdout),
            "incumbent": {k: incumbent_eval.get(k) for k in
                          ("n", "accuracy", "ece", "score", "non_inert")},
            "candidate": {k: candidate_eval.get(k) for k in
                          ("n", "accuracy", "ece", "score", "non_inert")},
            "promoted": bool(decision["promote"]),
            "reason": decision["reason"],
            "misses": candidate_eval.get("misses", [])[:5],
        }
        if decision["promote"]:
            with tempfile.NamedTemporaryFile(
                    "w", suffix=".json", delete=False, encoding="utf-8") as handle:
                candidate_path = Path(handle.name)
            try:
                candidate.path = candidate_path
                candidate.save()
                promotion = SI.promote_artifact(candidate_path, learning,
                                                reason=decision["reason"], root=root)
                row["promotion"] = {k: promotion.get(k) for k in
                                    ("sha256", "backup", "artifact")}
            finally:
                try:
                    candidate_path.unlink()
                except OSError:
                    pass
            live = SI.PromptLearner(learning)
            incumbent_eval = candidate_eval
            promoted += 1
        SI._append_jsonl(root / "rounds.jsonl", row)
        written.append(row)
        if not json_out:
            print("round %d: %s (candidate %.4f vs incumbent %.4f, ECE %.3f)"
                  % (round_no, "PROMOTED" if decision["promote"] else "rejected",
                     float(candidate_eval["score"]),
                     float((row["incumbent"] or {}).get("score") or 0.0),
                     float(candidate_eval["ece"])))
    result = {"backend": "prompt", "ok": True, "rounds": written,
              "promoted": promoted, "entries": len(live.aliases),
              "model": {"rows": int((live.model or {}).get("rows") or 0),
                        "tools": len((live.model or {}).get("tools") or [])},
              "learning": str(learning)}
    if json_out:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# -- verifier backend ------------------------------------------------------

def _verifier_rows(path: Path) -> List[Dict[str, Any]]:
    return SI._read_jsonl(Path(path))


def _eval_verifier(onnx_path: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Score a verifier head ONNX artifact on labelled rows."""
    from agent.verifier import VERDICTS, features

    if not Path(onnx_path).is_file() or len(rows) == 0:
        return {"n": 0, "accuracy": 0.0, "ece": 0.0, "score": 0.0,
                "non_inert": False, "labels": []}
    import numpy as np
    import onnxruntime as ort

    xs, ys = [], []
    for row in rows:
        target = row.get("target") or {}
        vid = target.get("verdict_id")
        if vid is None:
            verdict = target.get("verdict")
            if verdict not in VERDICTS:
                continue
            vid = VERDICTS.index(verdict)
        xs.append(features(str(row.get("tool") or ""), bool(row.get("ok")),
                           row.get("error"), row.get("obs_before"), row.get("obs_after"),
                           float(row.get("latency_ms") or 0.0)))
        ys.append(int(vid))
    if not xs:
        return {"n": 0, "accuracy": 0.0, "ece": 0.0, "score": 0.0,
                "non_inert": False, "labels": []}
    x = np.asarray(xs, dtype="float32")
    y = np.asarray(ys, dtype="int64")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"features": x})[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = [bool(p == t) for p, t in zip(preds, y)]
    accuracy = sum(correct) / len(correct)
    calibration = SI.ece([float(c) for c in conf], correct)
    return {"n": len(correct), "accuracy": round(accuracy, 4),
            "ece": round(calibration, 4),
            "score": round(accuracy - 0.5 * calibration, 4),
            "non_inert": len(set(int(p) for p in preds)) > 1,
            "labels": sorted(set(int(p) for p in preds))}


def run_verifier_rounds(*, rounds: int = 1, root: Optional[Path] = None,
                        epochs: int = 80, max_seconds: float = 0.0,
                        allow_promote: bool = True,
                        json_out: bool = False) -> Dict[str, Any]:
    root = Path(root) if root is not None else SI.DATA_DIR
    if not VERIFIER_TRAIN.is_file():
        result = {"backend": "verifier", "ok": False,
                  "reason": "missing %s" % VERIFIER_TRAIN, "rounds": []}
        if json_out:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    holdout = _verifier_rows(VERIFIER_VAL if VERIFIER_VAL.is_file() else VERIFIER_TRAIN)
    incumbent_eval = _eval_verifier(VERIFIER_LIVE, holdout) if VERIFIER_LIVE.is_file() else None
    started = time.time()
    written: List[Dict[str, Any]] = []
    promoted = 0
    for round_no in range(1, max(1, rounds) + 1):
        if max_seconds and time.time() - started > max_seconds:
            break
        command = [sys.executable, str(VERIFIER_TRAINER),
                   "--train", str(VERIFIER_TRAIN),
                   "--val", str(VERIFIER_VAL if VERIFIER_VAL.is_file() else VERIFIER_TRAIN),
                   "--out", str(VERIFIER_CANDIDATE),
                   "--save-pt", str(VERIFIER_CANDIDATE_PT),
                   "--epochs", str(max(1, epochs))]
        if VERIFIER_PT.is_file():
            command += ["--init", str(VERIFIER_PT)]
        try:
            proc = subprocess.run(command, cwd=str(REPO_ROOT), capture_output=True,
                                  text=True, timeout=(max_seconds or 300))
            ok = proc.returncode == 0 and VERIFIER_CANDIDATE.is_file()
            error = None if ok else (proc.stderr or proc.stdout or "").strip()[-300:]
        except Exception as exc:  # noqa: BLE001 - record the failure, keep the ledger
            ok, error = False, "%s: %s" % (type(exc).__name__, exc)
        if not ok:
            row = {"kind": "round", "backend": "verifier", "round": round_no,
                   "at": SI._now_iso(), "ts": time.time(), "promoted": False,
                   "reason": "training failed: %s" % error}
            SI._append_jsonl(root / "rounds.jsonl", row)
            written.append(row)
            break
        candidate_eval = _eval_verifier(VERIFIER_CANDIDATE, holdout)
        decision = SI.gate(incumbent_eval, candidate_eval)
        row = {"kind": "round", "backend": "verifier", "round": round_no,
               "at": SI._now_iso(), "ts": time.time(),
               "incumbent": incumbent_eval, "candidate": candidate_eval,
               "promoted": bool(decision["promote"]) and allow_promote,
               "reason": decision["reason"] if allow_promote
               else "candidate only: %s" % decision["reason"]}
        if decision["promote"] and allow_promote:
            promotion = SI.promote_artifact(VERIFIER_CANDIDATE, VERIFIER_LIVE,
                                            reason=decision["reason"], root=root)
            if VERIFIER_CANDIDATE_PT.is_file():
                SI.promote_artifact(VERIFIER_CANDIDATE_PT, VERIFIER_PT,
                                    reason="resumable checkpoint for " + decision["reason"],
                                    root=root)
            row["promotion"] = {k: promotion.get(k) for k in ("sha256", "backup", "artifact")}
            incumbent_eval = candidate_eval
            promoted += 1
        SI._append_jsonl(root / "rounds.jsonl", row)
        written.append(row)
        if not json_out:
            print("verifier round %d: %s (score %.4f vs %.4f, ECE %.3f)"
                  % (round_no, "PROMOTED" if decision["promote"] else "rejected",
                     float(candidate_eval["score"]),
                     float((incumbent_eval or {}).get("score") or 0.0),
                     float(candidate_eval["ece"])))
    result = {"backend": "verifier", "ok": True, "rounds": written,
              "promoted": promoted}
    if json_out:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# -- CLI -------------------------------------------------------------------

def status(root: Optional[Path] = None, learning: Optional[Path] = None,
           json_out: bool = False) -> Dict[str, Any]:
    root = Path(root) if root is not None else SI.DATA_DIR
    learning = Path(learning) if learning is not None else SI.learning_path()
    learner = SI.PromptLearner(learning)
    rows = SI._read_jsonl(root / "rounds.jsonl")
    state = SI._read_state(root)
    doc = {"learning": learner.stats(),
           "model": {"rows": int((learner.model or {}).get("rows") or 0),
                     "tools": len((learner.model or {}).get("tools") or [])},
           "rounds": len(rows), "last_rounds": rows[-5:],
           "current": state.get("current") or {}}
    if json_out:
        print(json.dumps(doc, ensure_ascii=False, indent=2))
    else:
        print("prompt table: %d entries (%d active), classifier trained on %d rows"
              % (doc["learning"]["entries"], doc["learning"]["active"],
                 doc["model"]["rows"]))
        print("rounds recorded: %d" % doc["rounds"])
        for row in rows[-5:]:
            print("  %s %s round %s: %s"
                  % (row.get("at", ""), row.get("backend", ""), row.get("round", ""),
                     "promoted" if row.get("promoted") else ("rejected: " + str(row.get("reason")))))
    return doc


def main(argv: Optional[Sequence[str]] = None) -> int:
    from agent.jsonio import utf8_console
    utf8_console()
    parser = argparse.ArgumentParser(description="Self-improvement rounds with a held-out gate")
    parser.add_argument("--backend", choices=("prompt", "verifier"), default="prompt")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--learning", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--rollback", type=Path, default=None,
                        help="restore the most recent backup of this artifact")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.status:
        status(args.root, args.learning, args.json)
        return 0
    if args.rollback is not None:
        row = SI.rollback_artifact(args.rollback, root=args.root or SI.DATA_DIR)
        print(json.dumps(row or {"ok": False, "reason": "no backup found"},
                         ensure_ascii=False, indent=2))
        return 0 if row else 1
    if args.backend == "verifier":
        result = run_verifier_rounds(rounds=args.rounds, root=args.root,
                                     epochs=args.epochs, max_seconds=args.max_seconds,
                                     json_out=args.json)
    else:
        result = run_prompt_rounds(rounds=args.rounds, learning=args.learning,
                                   root=args.root, max_seconds=args.max_seconds,
                                   json_out=args.json)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
