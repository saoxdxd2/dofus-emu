#!/usr/bin/env python3
"""Compare TTT variants on the shipped map-relation corpus.

Prequential: score a border with the current head, then learn from its outcome.
Heads reset at segment boundaries. The trunk is a locally trained ONNX export
whose feature hash must match the dataset, otherwise the comparison is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from agent.ttt_head import TTTHead
from agent.ttt_variants import MesaHead, SurpriseHead


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # average ranks on ties
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def hidden_rows(session, data) -> np.ndarray:
    cand = np.asarray(data["live_cand"], dtype=np.float32)
    ctx = np.asarray(data["live_ctx"], dtype=np.float32)
    mask = np.asarray(data["live_mask"], dtype=np.float32)
    out = []
    for i in range(len(cand)):
        c = cand[i:i + 1]
        m = mask[i:i + 1]
        x = ctx[i:i + 1]
        graph, live, hidden = session.run(None, {"cand": c, "ctx": x, "mask": m})
        pick = int(data["live_chosen"][i])
        out.append(np.asarray(hidden, dtype=np.float64)[0][pick])
    return np.asarray(out)


def run_head(kind: str, w, b, h: np.ndarray, y: np.ndarray,
             segment: np.ndarray) -> Tuple[List[float], object]:
    if kind == "frozen":
        head = TTTHead(w, b, lr=0.0)
    elif kind == "sgd":
        head = TTTHead(w, b, lr=0.05)
    elif kind == "surprise":
        head = SurpriseHead(w, b, threshold=0.05)
    elif kind == "mesa":
        head = MesaHead(w, b, lam=1.0)
    elif kind == "mesa_surprise":
        head = MesaHead(w, b, lam=1.0, surprise_threshold=0.05)
    else:
        raise ValueError(kind)
    scores = []
    last = None
    for row, target, seg in zip(h, y, segment):
        if last is not None and int(seg) != last:
            head.reset()
        last = int(seg)
        scores.append(float(np.asarray(head.logits(row)).reshape(-1)[0]))
        head.update(row, float(target))
    return scores, head


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/map_relations")
    p.add_argument("--model", default="/tmp/local_attn/map_attention.onnx")
    p.add_argument("--head-json", default="/tmp/local_attn/ttt_head.json")
    args = p.parse_args()

    data = np.load(Path(args.data) / "map_relations.npz", allow_pickle=False)
    meta = json.loads((Path(args.data) / "manifest.json").read_text(encoding="utf-8"))
    import onnxruntime as ort
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    model_meta = json.loads((Path(args.model).with_name("report.json")).read_text(encoding="utf-8"))
    if model_meta["feature_order_hash"] != meta["feature_order_hash"]:
        raise SystemExit("feature hash mismatch -- refuse to compare")
    payload = json.loads(Path(args.head_json).read_text(encoding="utf-8"))
    w, b = payload["w"], float(payload["b"])

    h = hidden_rows(session, data)
    y = np.asarray(data["live_moved"], dtype=np.float64)
    seg = np.asarray(data["live_segment"])
    result = {}
    for kind in ("frozen", "sgd", "surprise", "mesa", "mesa_surprise"):
        scores, head = run_head(kind, w, b, h, y, seg)
        result[kind] = {"auc": auc(y, scores), "diagnostics": head.diagnostics()
                        if hasattr(head, "diagnostics") else {}}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
