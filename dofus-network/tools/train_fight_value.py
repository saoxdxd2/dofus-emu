"""Learned fight-data treatment: train a value net V(state) -> survival return,
then score every turn with out-of-fold advantages instead of hand formulas.

This replaces the hand-written safety/defect scorer (treat_fight_data.py):
the network learns what a good fight state is from outcomes, and the data
treatment (weights, defect discovery) falls out of its predictions.

Data rules (poison removal, verified against captures):
  * Poutch Ingball fights excluded entirely (dummy HP scaling is fake).
  * Surrender fight ids excluded explicitly (all overlap the dummy set).
  * `won` derived from the final tick when the outcome join is missing
    (my_hp==0 -> loss; all enemies at 0 -> win); fights still unknown are
    dropped from training and scoring.
  * Split is group-by-fight (no tick leakage between train and val), and
    the scores written out are strictly out-of-fold.

Target (survival-first, lexicographic collapsed to one scalar):
  return = 0.8 * won + 0.2 * final_hp_fraction
  a loss can never score above 0.2, a win never below 0.8.

Outputs:
  data/dataset_v2/fight_value_scores.jsonl  (turn + v_hat + advantage + weight)
  models/fight_value.onnx                   (final net, all data)
  models/fight_value.json                   (feature list, norms, metrics)

Run: python3 tools/train_fight_value.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "dataset_v2" / "fight_turns.jsonl"
OUT_SCORES = ROOT / "data" / "dataset_v2" / "fight_value_scores.jsonl"
OUT_ONNX = ROOT / "models" / "fight_value.onnx"
OUT_META = ROOT / "models" / "fight_value.json"

SURRENDER_IDS = {1607, 1628, 1631, 1633, 1634, 1637, 1638}
DUMMY_NAME = "Poutch Ingball"
FEATURES = [
    "hp_frac", "round_norm", "dist_norm", "n_enemies_norm", "enemy_hp_frac",
    "ap_norm", "mp_norm", "dmg_dealt", "dmg_taken",
    "cum_dealt_norm", "cum_taken_norm", "hp_frac_prev",
]
BETA = 0.5            # AWR temperature for weight = exp(adv / beta)
WON_W = 0.8           # survival-first: win floor / loss ceiling
SEED = 7


def load_fights() -> dict[tuple, list[dict]]:
    raw = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in raw:
        by[(r.get("source"), r.get("fight_id"))].append(r)
    for k in by:
        by[k].sort(key=lambda t: (t.get("round") or 0))
    return by


def is_dummy(ticks: list[dict]) -> bool:
    names = {e.get("name") for t in ticks for e in (t.get("enemies") or [])}
    return DUMMY_NAME in names


def fight_outcome(ticks: list[dict]) -> float | None:
    """Survival-first return in [0, 1]; None if genuinely unknown."""
    won = next((t.get("won") for t in ticks if t.get("won") is not None), None)
    if won is None:
        # derive from final tick: dead -> loss, all enemies at 0 -> win
        last = ticks[-1]
        enemies = last.get("enemies") or []
        my_hp = last.get("my_hp")
        if my_hp == 0:
            won = False
        elif enemies and all((e.get("hp") or 0) <= 0 for e in enemies):
            won = True
        else:
            return None
    hp0 = next((t.get("my_hp") for t in ticks if t.get("my_hp") is not None), None)
    hpN = next((t.get("my_hp") for t in reversed(ticks) if t.get("my_hp") is not None), None)
    hp_frac = 0.0 if not hp0 else max(0.0, min(1.0, (hpN or 0) / hp0))
    return WON_W * float(bool(won)) + (1.0 - WON_W) * hp_frac


def turn_features(ticks: list[dict]) -> list[dict]:
    hp0 = next((t.get("my_hp") for t in ticks if t.get("my_hp") is not None), 100) or 100
    ehp0 = None
    for t in ticks:
        ens = t.get("enemies") or []
        if ens:
            ehp0 = sum((e.get("hp") or 0) for e in ens)
            break
    ehp0 = ehp0 or 1
    max_round = max((t.get("round") or 1) for t in ticks) or 1
    out = []
    cum_dealt = cum_taken = 0.0
    hp_prev = None
    for t in ticks:
        ens = t.get("enemies") or []
        dealt = float(t.get("dmg_dealt_prev") or 0)
        taken = float(t.get("dmg_taken_prev") or 0)
        cum_dealt += max(0.0, dealt)
        cum_taken += max(0.0, taken)
        my_hp = t.get("my_hp")
        hp_frac = max(0.0, min(1.0, (my_hp or 0) / hp0))
        dist = t.get("min_enemy_dist")
        ap = t.get("my_ap")
        mp = t.get("my_mp")
        feats = {
            "hp_frac": hp_frac,
            "round_norm": (t.get("round") or 1) / 20.0,
            "dist_norm": (float(dist) / 14.0) if dist is not None else 1.0,
            "n_enemies_norm": len(ens) / 4.0,
            "enemy_hp_frac": min(2.0, sum((e.get("hp") or 0) for e in ens) / ehp0) if ens else 0.0,
            "ap_norm": (ap / 6.0) if ap is not None else 0.5,
            "mp_norm": (mp / 3.0) if mp is not None else 0.5,
            "dmg_dealt": max(-1.0, min(2.0, dealt / 60.0)),
            "dmg_taken": max(0.0, min(2.0, taken / 60.0)),
            "cum_dealt_norm": min(3.0, cum_dealt / 300.0),
            "cum_taken_norm": min(3.0, cum_taken / 300.0),
            "hp_frac_prev": hp_prev if hp_prev is not None else hp_frac,
        }
        out.append(feats)
        hp_prev = hp_frac
    return out


class ValueNet(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def stratified_folds(fights: list[tuple], n_folds: int = 5) -> list[list[tuple]]:
    """Round-robin deal wins/losses so each fold sees both classes."""
    rng = random.Random(SEED)
    wins = [f for f in fights if f[1] >= 0.5]
    losses = [f for f in fights if f[1] < 0.5]
    rng.shuffle(wins)
    rng.shuffle(losses)
    folds: list[list[tuple]] = [[] for _ in range(n_folds)]
    for i, f in enumerate(wins):
        folds[i % n_folds].append(f)
    for i, f in enumerate(losses):
        folds[i % n_folds].append(f)
    return [f for f in folds if f]


def train_fold(X_train, y_train, X_val, y_val, n_in, epochs=400, patience=50):
    torch.manual_seed(SEED)
    model = ValueNet(n_in)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    best = math.inf
    best_state = None
    stale = 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(xv), yv).item()
        if vloss < best - 1e-4:
            best = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    fights_all = load_fights()

    usable: dict[tuple, tuple[list[dict], float]] = {}
    dropped = defaultdict(int)
    for key, ticks in fights_all.items():
        if key[1] in SURRENDER_IDS:
            dropped["surrender"] += 1
            continue
        if is_dummy(ticks):
            dropped["dummy"] += 1
            continue
        ret = fight_outcome(ticks)
        if ret is None:
            dropped["unknown_outcome"] += 1
            continue
        usable[key] = (ticks, ret)

    # feature matrix per fight
    data: dict[tuple, tuple[np.ndarray, float, list[dict]]] = {}
    for key, (ticks, ret) in usable.items():
        feats = turn_features(ticks)
        X = np.array([[f[c] for c in FEATURES] for f in feats], dtype=np.float64)
        data[key] = (X, ret, feats)

    keys = sorted(data.keys(), key=str)
    folds = stratified_folds([(k, data[k][1]) for k in keys])
    print(f"fights usable={len(data)} folds={len(folds)} dropped={dict(dropped)}")

    oof = np.full(len(keys), np.nan)
    key_index = {k: i for i, k in enumerate(keys)}
    fold_metrics = []
    fold_models: dict[int, tuple] = {}
    for fi, fold in enumerate(folds):
        val_set = {k for k, _ in fold}
        train_keys = [k for k in keys if k not in val_set]
        val_keys = [k for k in keys if k in val_set]
        if not train_keys or not val_keys:
            continue
        Xtr = np.vstack([data[k][0] for k in train_keys])
        ytr = np.concatenate([np.full(data[k][0].shape[0], data[k][1]) for k in train_keys])
        Xva = np.vstack([data[k][0] for k in val_keys])
        yva = np.concatenate([np.full(data[k][0].shape[0], data[k][1]) for k in val_keys])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xva = (Xva - mu) / sd
        model, vloss = train_fold(Xtr, ytr, Xva, yva, len(FEATURES))
        fold_models[fi] = (model, mu, sd)
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(Xva, dtype=torch.float32))).numpy()
        # fold-level fight prediction = mean over turns
        per_fight = {}
        row = 0
        for k in val_keys:
            n = data[k][0].shape[0]
            per_fight[k] = float(p[row:row + n].mean())
            row += n
        for k, v in per_fight.items():
            oof[key_index[k]] = v
        acc = sum(1 for k in val_keys if (per_fight[k] >= 0.5) == (data[k][1] >= 0.5)) / len(val_keys)
        fold_metrics.append(dict(fold=fi, val_fights=len(val_keys), val_loss=round(vloss, 4),
                                 fight_acc=round(acc, 3), val_wins=int(sum(data[k][1] >= 0.5 for k in val_keys))))
        print(f"  fold {fi}: val_fights={len(val_keys)} loss={vloss:.4f} fight_acc={acc:.3f}")

    # per-turn out-of-fold value = fight's fold model applied per turn
    # (retrain per fold storing per-turn preds for honest turn-level scores)
    turn_v = np.full(sum(data[k][0].shape[0] for k in keys), np.nan)
    cursor = 0
    turn_owner = []
    for k in keys:
        n = data[k][0].shape[0]
        turn_owner.extend([k] * n)
        cursor += n
    cursor = 0
    for fi, fold in enumerate(folds):
        val_set = {k for k, _ in fold}
        val_keys = [k for k in keys if k in val_set]
        if fi not in fold_models or not val_keys:
            continue
        model, mu, sd = fold_models[fi]
        model.eval()
        with torch.no_grad():
            for k in val_keys:
                Xk = (data[k][0] - mu) / sd
                p = torch.sigmoid(model(torch.tensor(Xk, dtype=torch.float32))).numpy()
                idx = [i for i, o in enumerate(turn_owner) if o == k]
                for i, pv in zip(idx, p):
                    turn_v[i] = pv

    # scores: advantage = actual return - V(state); AWR weight
    scored = []
    advs = []
    rows = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key_rows: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_key_rows[(r.get("source"), r.get("fight_id"))].append(r)
    idx = 0
    for k in keys:
        ticks_ret = data[k][1]
        feats = data[k][2]
        tick_rows = sorted(by_key_rows[k], key=lambda t: (t.get("round") or 0))
        n = data[k][0].shape[0]
        for j in range(n):
            v = float(turn_v[idx + j])
            adv = ticks_ret - v
            w = float(np.clip(math.exp(adv / BETA), 0.1, 5.0))
            advs.append(adv)
            src_row = tick_rows[j] if j < len(tick_rows) else {}
            scored.append({
                **src_row,
                "v_hat": round(v, 4),
                "return": round(ticks_ret, 4),
                "advantage": round(adv, 4),
                "sample_weight": round(w, 3),
                "quality_tag": "better_than_expected" if adv > 0.1 else (
                    "worse_than_expected" if adv < -0.1 else "as_expected"),
            })
        idx += n

    OUT_SCORES.parent.mkdir(parents=True, exist_ok=True)
    with OUT_SCORES.open("w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # final net on all data for deployment/reuse
    Xall = np.vstack([data[k][0] for k in keys])
    yall = np.concatenate([np.full(data[k][0].shape[0], data[k][1]) for k in keys])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-8
    final, final_loss = train_fold((Xall - mu) / sd, yall,
                                   (Xall - mu) / sd, yall, len(FEATURES), epochs=600)
    final.eval()
    with torch.no_grad():
        p_all = torch.sigmoid(final(torch.tensor((Xall - mu) / sd, dtype=torch.float32))).numpy()
    fight_p = []
    cursor = 0
    for k in keys:
        n = data[k][0].shape[0]
        fight_p.append((k, float(p_all[cursor:cursor + n].mean()), data[k][1]))
        cursor += n
    acc = sum(1 for _, p, r in fight_p if (p >= 0.5) == (r >= 0.5)) / len(fight_p)

    export_kwargs = dict(
        input_names=["features"], output_names=["return_logit"],
        dynamic_axes={"features": {0: "batch"}, "return_logit": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(final,
                          (torch.tensor(((Xall[:1] - mu) / sd), dtype=torch.float32),),
                          str(OUT_ONNX), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(final,
                          (torch.tensor(((Xall[:1] - mu) / sd), dtype=torch.float32),),
                          str(OUT_ONNX), **export_kwargs)
    meta = dict(
        features=FEATURES, mean=[float(x) for x in mu], std=[float(x) for x in sd],
        beta=BETA, won_w=WON_W,
        fights_scored=len(keys), turns_scored=len(scored),
        fight_acc=round(acc, 3), train_loss=round(final_loss, 4),
        folds=fold_metrics,
        worse_than_expected=sum(1 for r in scored if r["quality_tag"] == "worse_than_expected"),
        better_than_expected=sum(1 for r in scored if r["quality_tag"] == "better_than_expected"),
        dropped=dict(dropped),
    )
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    advs = np.array(advs)
    print(json.dumps(meta, indent=2))
    # learned defect discovery: worst mean-advantage fights
    fight_adv = defaultdict(list)
    for r in scored:
        fight_adv[(r.get("source"), r.get("fight_id"))].append(r["advantage"])
    worst = sorted(fight_adv.items(), key=lambda kv: float(np.mean(kv[1])))[:6]
    print("worst mean-advantage fights (learned, not hand-flagged):")
    for k, a in worst:
        print(f"  {k}: mean_adv={float(np.mean(a)):.3f} turns={len(a)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
