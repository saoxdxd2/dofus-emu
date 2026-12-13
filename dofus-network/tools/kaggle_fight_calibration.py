"""Kaggle fight-calibration runner.

Builds encounter shards, rolls the shipped self-play policy through the batched
JAX environment, fits a sim-sourced ``FightCalibrator``, and writes a held-out
report plus a coverage atlas. This is *not* the live promotion path: see
``docs/FIGHT_CALIBRATION_KAGGLE.md`` and ``combat/encounter/calibrate.py``.

Run from ``dofus-network``:

    python tools/kaggle_fight_calibration.py --smoke
    python tools/kaggle_fight_calibration.py --samples 8192 --chunk 4096

On Kaggle the repo snapshot and ``data/cache`` live in a private dataset; add
that dataset to the notebook and run the same command with ``--repo`` pointing
at the mounted copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_DEFAULT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from combat.encounter import model  # noqa: E402
from combat.encounter.build_dataset import build  # noqa: E402
from combat.encounter.checkpoint import config_from_payload  # noqa: E402
from combat.encounter.env import MECH_TABLES, SUMMON_TABLES, initial_state, observe  # noqa: E402
from combat.encounter.labels import _enemy_facts, _player_facts  # noqa: E402
from combat.encounter.train import make_eval_rollout  # noqa: E402
from combat.fight_estimate import (  # noqa: E402
    FEATURE_NAMES,
    FightCalibrator,
    calibration_report,
    estimate_from_facts,
    fit_calibrator,
)

SPEC_KEYS = (
    "hp", "max_hp", "ap_max", "mp_max", "power", "res", "dist",
    "initiative", "alive", "first_team", "level", "monster_id", "boss", "group",
    # Tackle columns (w49-tackleadmit2): optional [B,N] keys env
    # presence-gates on; legacy packs carry neither.
    "tackle_block", "tackle_evade",
)

# `env.observe` widens the per-spell token when the corpus carries the optional
# mechanics / summon columns (``combat/encounter/env.py:485-505``). The shipped
# checkpoints predate both blocks: ``models/encounter_selfplay.pkl`` reads
# 13 + spells*9 = 49 features, while a corpus built today yields 13 + spells*17
# = 81, which crashes the first matmul. Every one of those columns is optional in
# ``env.step`` too (``if "spell_kill" in tables``), so dropping the block plays
# the legacy fight the checkpoint was trained on instead of failing.
OBS_BASE_FEATURES = 13   # 8 actor columns + 5 resists
SPELL_FEATURES = 9       # ap, rmin, rmax, dmg, heal, element, ally, dmg/ap, heal/ap
MECH_FEATURES = 5
SUMMON_FEATURES = 3


def _obs_width(cfg: Any, *, mech: bool, summons: bool) -> int:
    per_spell = (SPELL_FEATURES + (MECH_FEATURES if mech else 0)
                 + (SUMMON_FEATURES if summons else 0))
    return OBS_BASE_FEATURES + int(cfg.spells) * per_spell


def _project_tables(tables: Dict[str, Any], feat_dim: int,
                    cfg: Any) -> Tuple[Dict[str, Any], str]:
    """Drop the optional spell blocks a checkpoint has no weights for."""
    full = _obs_width(cfg, mech=True, summons=True)
    mech_only = _obs_width(cfg, mech=True, summons=False)
    legacy = _obs_width(cfg, mech=False, summons=False)
    if feat_dim in (0, None, full):
        return tables, "full"
    if feat_dim == mech_only:
        drop = set(SUMMON_TABLES)
        mode = "mechanics"
    elif feat_dim == legacy:
        drop = {*MECH_TABLES, *SUMMON_TABLES}
        mode = "legacy"
    else:
        raise SystemExit(
            f"checkpoint feat_dim={feat_dim} matches no observation width "
            f"(full={full}, mechanics={mech_only}, legacy={legacy})")
    kept = {key: value for key, value in tables.items() if key not in drop}
    return kept, mode


# ---------------------------------------------------------------------------
# shard construction


def _families(args: argparse.Namespace) -> List[Dict[str, Any]]:
    base = {
        "samples": args.samples,
        "max_enemies": 4,
        "allies": 1,
        "slots": 4,
        "level_min": 1,
        "level_max": 60,
        "boss_prob": 0.15,
        "group_weights": (0.25, 0.35, 0.25, 0.15),
        "enemy_level_bonus": 4,
        "enemy_level_low": -1,
    }
    families = {
        "solo": {"fit": True},
        "boss": {"fit": True, "boss_prob": 0.35},
        "groups": {"fit": True, "group_weights": (0.10, 0.20, 0.30, 0.40)},
        "ood": {"fit": False, "level_min": 61, "level_max": 80},
    }
    names = [name.strip() for name in args.families.split(",") if name.strip()]
    out: List[Dict[str, Any]] = []
    for name in names:
        if name not in families:
            raise SystemExit(f"unknown family {name!r}; choose from {sorted(families)}")
        spec = {**base, **families[name], "name": name}
        out.append(spec)
    return out


def _build_shard(repo: Path, out_dir: Path, spec: Dict[str, Any], split: str,
                 seed: int, touch_dir: Optional[Path]) -> Optional[Path]:
    path = out_dir / "shards" / f"{spec['name']}_{split}.npz"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {}
    touch = None
    if touch_dir is not None:
        from combat.encounter.touch_source import TouchData
        touch = TouchData(touch_dir)
    try:
        data = build(
            int(spec["samples"]), seed,
            max_enemies=int(spec["max_enemies"]),
            level_min=int(spec["level_min"]),
            level_max=int(spec["level_max"]),
            boss_prob=float(spec["boss_prob"]),
            group_weights=tuple(spec["group_weights"]),
            allies=int(spec["allies"]),
            slots=int(spec["slots"]),
            enemy_level_bonus=int(spec["enemy_level_bonus"]),
            enemy_level_low=int(spec["enemy_level_low"]),
            touch=touch, stats=stats,
        )
    except (SystemExit, ValueError) as exc:
        print(f"[build] skip {spec['name']} {split}: {exc}", flush=True)
        return None
    np.savez_compressed(path, **data)
    meta = {
        "family": spec["name"], "split": split, "seed": seed,
        "samples": int(spec["samples"]), "allies": int(spec["allies"]),
        "enemies": int(spec["max_enemies"]), "slots": int(spec["slots"]),
        "level_min": int(spec["level_min"]), "level_max": int(spec["level_max"]),
        "boss_prob": float(spec["boss_prob"]),
        "group_weights": list(spec["group_weights"]),
        "source_stats": stats,
        "touch": str(touch_dir) if touch_dir else None,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[build] {path} ({int(spec['samples'])} boards)", flush=True)
    return path


# ---------------------------------------------------------------------------
# rollouts and rows


def _run_shard(path: Path, params: Any, cfg: Any, heads: int, chunk: int,
               rollout: Any, with_value: bool,
               seed: int, feat_dim: int) -> List[Dict[str, Any]]:
    with np.load(path) as data:
        n = int(data["hp"].shape[0])
        spec = {key: jnp.asarray(data[key]) for key in SPEC_KEYS if key in data.files}
        tables = {key: jnp.asarray(data[key]) for key in data.files
                  if key.startswith("spell_")}
    tables, _mode = _project_tables(tables, feat_dim, cfg)
    state0 = initial_state(spec, tables, cfg)
    winners: List[np.ndarray] = []
    values: List[np.ndarray] = []
    for start in range(0, n, max(1, chunk)):
        stop = min(start + max(1, chunk), n)
        sl = slice(start, stop)
        state_chunk = {key: value[sl] for key, value in state0.items()}
        table_chunk = {key: value[sl] for key, value in tables.items()}
        key = jax.random.fold_in(jax.random.PRNGKey(seed), start)
        final = rollout(params, state_chunk, table_chunk, key)
        winners.append(np.asarray(final["winner"]))
        if with_value:
            obs, glob, mask = observe(state_chunk, table_chunk, cfg,
                                      acting_team=state_chunk["acting_team"])
            raw = np.asarray(model.forward(params, obs, glob, mask,
                                           heads=heads)["value"])
            acting = np.asarray(state_chunk["acting_team"])
            values.append(np.where(acting == 0, raw, -raw))
    winner = np.concatenate(winners) if winners else np.zeros(0, dtype=np.int32)
    value = np.concatenate(values) if values else np.zeros(0, dtype=np.float32)

    spec_np = {key: np.asarray(value_) for key, value_ in spec.items()}
    table_np = {key: np.asarray(value_) for key, value_ in tables.items()}
    rows: List[Dict[str, Any]] = []
    for b in range(n):
        player = _player_facts(spec_np, table_np, b,
                               int(spec_np["ap_max"][b, 0]))
        enemy = _enemy_facts(spec_np, b, int(cfg.allies))
        estimate = estimate_from_facts(player, enemy)
        bootstrap = estimate_from_facts(player, enemy, bootstrap=True)
        row: Dict[str, Any] = {
            "source": "sim",
            "session": "kaggle_fight_calibration",
            "shard": path.stem,
            "board": b,
            "features": estimate["features"],
            "raw_score": estimate["raw_score"],
            "won": bool(winner[b] == 0),
            "draw": bool(winner[b] == 2),
            "bootstrap_allowed": bool(bootstrap["allowed"]),
            "bootstrap_reason": bootstrap["blocked_reason"],
            "player_level": int(spec_np["level"][b, 0]),
            "enemy_levels": [int(m.level) for m in enemy.members],
            "enemy_hp": round(float(enemy.total_hp), 1),
        }
        if value.size:
            row["value"] = float(value[b])
        rows.append(row)
    wins = sum(1 for row in rows if row["won"])
    draws = int((winner == 2).sum())
    print(f"[roll] {path.stem}: {n} boards, wins {wins}, "
          f"losses {n - wins - draws}, draws {draws}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# fitting and metrics


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _fit(rows: Sequence[Dict[str, Any]], features: Sequence[str],
         l2: float = 1.0, iterations: int = 3000,
         learning_rate: float = 0.15) -> Optional[FightCalibrator]:
    """Vectorised form of ``combat.fight_estimate.fit_calibrator``."""
    usable = [row for row in rows
              if isinstance(row.get("features"), dict)
              and isinstance(row.get("won"), bool)]
    if len(usable) < 20:
        return None
    x = np.asarray([[float(row["features"][name]) for name in features]
                    for row in usable], dtype=np.float64)
    y = np.asarray([1.0 if row["won"] else 0.0 for row in usable],
                   dtype=np.float64)
    n = int(y.size)
    positives = float(y.sum())
    if positives <= 0.0 or positives >= n:
        return None
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0.0] = 1.0
    z = (x - mean) / scale
    weights = np.zeros(len(features), dtype=np.float64)
    intercept = math.log(positives / (n - positives))
    step = learning_rate / n
    for _ in range(max(1, int(iterations))):
        error = _sigmoid(intercept + z @ weights) - y
        intercept -= step * float(error.sum())
        weights -= step * (z.T @ error + l2 * weights)
    return FightCalibrator(
        features=[str(name) for name in features],
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=weights.tolist(),
        intercept=float(intercept),
        n=n,
        source="sim",
    )


def _auc(prediction: np.ndarray, label: np.ndarray) -> Optional[float]:
    n = int(label.size)
    positives = float(label.sum())
    negatives = n - positives
    if positives <= 0 or negatives <= 0:
        return None
    order = np.argsort(prediction, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_pred = prediction[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_pred[j + 1] == sorted_pred[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[label == 1].sum() - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def _ece(prediction: np.ndarray, label: np.ndarray, bins: int = 10) -> Optional[float]:
    if prediction.size == 0:
        return None
    index = np.clip((prediction * bins).astype(int), 0, bins - 1)
    total = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if mask.any():
            total += float(mask.mean()) * abs(
                float(prediction[mask].mean()) - float(label[mask].mean()))
    return total


def _metrics(prediction: np.ndarray, label: np.ndarray) -> Dict[str, Any]:
    if prediction.size == 0:
        return {"n": 0}
    eps = 1e-6
    clipped = np.clip(prediction, eps, 1.0 - eps)
    return {
        "n": int(label.size),
        "wins": int(label.sum()),
        "losses": int(label.size - label.sum()),
        "ece": _ece(prediction, label),
        "brier": float(np.mean((prediction - label) ** 2)),
        "log_loss": float(-np.mean(label * np.log(clipped)
                                   + (1.0 - label) * np.log(1.0 - clipped))),
        "accuracy": float(np.mean((prediction >= 0.5) == (label >= 0.5))),
        "auc": _auc(prediction, label),
    }


def _bootstrap_ci(prediction: np.ndarray, label: np.ndarray, draws: int = 500,
                  seed: int = 0) -> Dict[str, Any]:
    if prediction.size == 0:
        return {"ece_low": None, "ece_high": None}
    rng = np.random.default_rng(seed)
    values: List[float] = []
    for _ in range(draws):
        index = rng.integers(0, prediction.size, prediction.size)
        ece = _ece(prediction[index], label[index])
        if ece is not None:
            values.append(ece)
    if not values:
        return {"ece_low": None, "ece_high": None}
    low, high = np.percentile(values, [2.5, 97.5])
    return {"ece_low": float(low), "ece_high": float(high)}


def _bucket_report(rows: Sequence[Dict[str, Any]],
                   prediction: np.ndarray,
                   label: np.ndarray) -> Dict[str, Any]:
    buckets: Dict[str, List[int]] = {}

    def key_of(row: Dict[str, Any]) -> str:
        features = row["features"]
        gap = float(features.get("level_gap", 0.0))
        group = int(features.get("group_size", 0.0))
        boss = int(features.get("has_boss", 0.0))
        ratio = float(features.get("hp_ratio", 0.0))
        gap_bucket = ("<=-10" if gap <= -10 else "-9..-1" if gap < 0
                      else "0" if gap == 0 else "1..9" if gap <= 9 else ">=10")
        ratio_bucket = ("<0.5" if ratio < 0.5 else "0.5-0.75" if ratio < 0.75
                        else "0.75-1.0" if ratio <= 1.0 else ">1.0")
        return f"gap={gap_bucket}|group={group}|boss={boss}|hp={ratio_bucket}"

    for index, row in enumerate(rows):
        buckets.setdefault(key_of(row), []).append(index)
    out: Dict[str, Any] = {}
    for name, indices in sorted(buckets.items()):
        p = prediction[indices]
        y = label[indices]
        out[name] = {
            "n": len(indices),
            "win_rate": float(y.mean()),
            "mean_p": float(p.mean()),
            "ece": _ece(p, y),
            "supported": len(indices) >= 50,
        }
    return out


def _bootstrap_shadow(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """How the current live guard (bootstrap envelope) behaves on sim boards."""
    total = len(rows)
    if not total:
        return {}
    allowed = [row for row in rows if row.get("bootstrap_allowed")]
    refused = [row for row in rows if not row.get("bootstrap_allowed")]
    wins = [row for row in rows if row["won"]]
    losses = [row for row in rows if not row["won"] and not row["draw"]]
    refused_wins = sum(1 for row in refused if row["won"])
    allowed_losses = sum(1 for row in allowed if not row["won"] and not row["draw"])
    reasons: Dict[str, int] = {}
    for row in refused:
        reason = str(row.get("bootstrap_reason") or "unknown")
        prefix = "bootstrap refused — "
        if reason.startswith(prefix):
            reason = reason[len(prefix):]
        reason = reason.split(";")[0].strip() or "unknown"
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "n": total,
        "allowed": len(allowed),
        "refused": len(refused),
        "allowed_win_rate": (sum(1 for row in allowed if row["won"]) / len(allowed)
                             if allowed else None),
        "refused_wins": refused_wins,
        "refused_win_fraction": (refused_wins / len(wins) if wins else None),
        "allowed_losses": allowed_losses,
        "allowed_loss_fraction": (allowed_losses / len(losses) if losses else None),
        "refusal_reasons": dict(sorted(reasons.items(), key=lambda item: -item[1])[:10]),
    }


def _support_envelope(train: Sequence[Dict[str, Any]],
                      val: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    envelope: Dict[str, Any] = {}
    outside = 0
    for name in FEATURE_NAMES:
        values = [float(row["features"][name]) for row in train
                  if isinstance(row.get("features"), dict) and name in row["features"]]
        if not values:
            continue
        low, high = min(values), max(values)
        envelope[name] = {"min": low, "max": high}
    for row in val:
        features = row.get("features")
        if not isinstance(features, dict):
            continue
        if any(name in envelope and not (envelope[name]["min"] <= float(features[name])
                                         <= envelope[name]["max"])
               for name in envelope):
            outside += 1
    envelope["_val_outside"] = outside
    envelope["_val_n"] = len(val)
    return envelope


# ---------------------------------------------------------------------------
# artifacts


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _scored(rows: Sequence[Dict[str, Any]],
            fitted: FightCalibrator) -> Tuple[List[Dict[str, Any]],
                                             np.ndarray, np.ndarray]:
    kept: List[Dict[str, Any]] = []
    predictions: List[float] = []
    labels: List[float] = []
    for row in rows:
        prediction = fitted.predict(row["features"])
        if prediction is None:
            continue
        kept.append(row)
        predictions.append(prediction)
        labels.append(1.0 if row["won"] else 0.0)
    return (kept, np.asarray(predictions, dtype=np.float64),
            np.asarray(labels, dtype=np.float64))


def _live_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("won"), bool) and isinstance(row.get("features"), dict):
            rows.append(row)
    return rows


def _git_sha(repo: Path) -> Optional[str]:
    try:
        result = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        return result.stdout.strip() or None if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=8192,
                        help="boards per shard")
    parser.add_argument("--chunk", type=int, default=4096,
                        help="boards per JIT call")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val-seed-offset", type=int, default=1000)
    parser.add_argument("--families", default="solo,boss,groups,ood")
    parser.add_argument("--opponent", choices=("heuristic", "random"),
                        default="heuristic")
    parser.add_argument("--max-ece", type=float, default=0.10)
    parser.add_argument("--touch-dir", type=Path, default=None)
    parser.add_argument("--live-rows", type=Path, default=None)
    parser.add_argument("--with-value", action="store_true")
    parser.add_argument("--parity", action="store_true",
                        help="compare the vectorised fit with fit_calibrator")
    parser.add_argument("--enforce", action="store_true",
                        help="exit 1 when the sim gate fails")
    parser.add_argument("--smoke", action="store_true",
                        help="256 boards, one family, no OOD shard")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.samples = 256
        args.chunk = 128
        args.families = "solo"
        args.parity = True
    repo = args.repo.resolve()
    out = (args.out or repo / "kaggle" / "fight_calibration" / "out").resolve()
    checkpoint = (args.checkpoint or repo / "models" / "encounter_selfplay.pkl").resolve()
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)

    payload = pickle.loads(checkpoint.read_bytes())
    cfg = config_from_payload(payload)
    params = jax.tree_util.tree_map(jnp.asarray, payload["params"])
    heads = int(payload.get("heads", 4))
    feat_dim = int(payload.get("feat_dim") or 0)
    _, obs_mode = _project_tables({key: None for key in (*MECH_TABLES, *SUMMON_TABLES)},
                                  feat_dim, cfg)
    print(f"[init] device={jax.devices()[0]} config={cfg} heads={heads}", flush=True)
    print(f"[init] checkpoint feat_dim={feat_dim or 'unset'} -> observation "
          f"{obs_mode} ({_obs_width(cfg, mech=obs_mode != 'legacy', summons=obs_mode == 'full')} "
          f"features)", flush=True)

    families = _families(args)
    rollout = jax.jit(make_eval_rollout(cfg, 2 * int(cfg.max_rounds),
                                        opponent=args.opponent))
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    ood_rows: List[Dict[str, Any]] = []
    for spec in families:
        for split, seed in (("train", args.seed),
                            ("val", args.seed + args.val_seed_offset)):
            path = _build_shard(repo, out, spec, split, seed, args.touch_dir)
            if path is None:
                continue
            rows = _run_shard(path, params, cfg, heads, args.chunk, rollout,
                              args.with_value, seed, feat_dim)
            if not spec.get("fit", True):
                ood_rows.extend(rows)
            elif split == "train":
                train_rows.extend(rows)
            else:
                val_rows.extend(rows)

    if not train_rows or not val_rows:
        raise SystemExit("need both train and validation rows; check the build logs")

    fitted = _fit(train_rows, FEATURE_NAMES)
    if fitted is None:
        raise SystemExit("cannot fit: need >=20 rows with both classes")

    val_kept, val_pred, val_label = _scored(val_rows, fitted)
    metrics = _metrics(val_pred, val_label)
    metrics["ece_ci"] = _bootstrap_ci(val_pred, val_label)
    report = calibration_report(fitted, val_rows)
    report["held_out"] = metrics
    report["observation_mode"] = obs_mode
    report["checkpoint_feat_dim"] = feat_dim

    baseline_pred = np.asarray([float(row.get("raw_score") or 0.0)
                                for row in val_kept], dtype=np.float64)
    baseline = _metrics(np.clip(baseline_pred, 0.0, 1.0), val_label)
    report["baseline"] = baseline

    passed = bool(
        metrics.get("ece") is not None
        and metrics["ece"] <= args.max_ece
        and metrics.get("brier") is not None
        and baseline.get("brier") is not None
        and metrics["brier"] <= baseline["brier"]
        and metrics.get("auc") is not None
        and baseline.get("auc") is not None
        and metrics["auc"] >= baseline["auc"])
    report["gate"] = {
        "max_ece": args.max_ece,
        "passed": passed,
        "rule": "ece <= max_ece and brier <= raw_score and auc >= raw_score",
    }

    if args.parity:
        subset = train_rows[:500]
        reference = fit_calibrator(subset)
        vectorised = _fit(subset, FEATURE_NAMES)
        if reference is not None and vectorised is not None and reference.coef:
            # Same rows, same objective: this isolates the fitter, not the data.
            diff = max(abs(a - b) for a, b in zip(reference.coef, vectorised.coef))
            print(f"[parity] max |coef diff| vs fit_calibrator on {len(subset)} rows "
                  f"= {diff:.6g}", flush=True)

    (out / "fight_calibrator.sim.json").write_text(
        json.dumps(fitted.to_dict(), indent=1), encoding="utf-8")
    (out / "calibration_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")

    ood_kept, ood_pred, ood_label = _scored(ood_rows, fitted)
    atlas = {
        "buckets": _bucket_report(val_kept, val_pred, val_label),
        "support": _support_envelope(train_rows, val_rows),
        "bootstrap_shadow": {
            "val": _bootstrap_shadow(val_rows),
            "ood": _bootstrap_shadow(ood_rows) if ood_rows else {},
        },
        "ood": (_bucket_report(ood_kept, ood_pred, ood_label)
                if ood_kept else {}),
    }
    (out / "coverage_atlas.json").write_text(json.dumps(atlas, indent=1),
                                             encoding="utf-8")

    live_path = args.live_rows or repo / "trajectories" / "fight_outcomes.jsonl"
    live = _live_rows(live_path)
    live_report: Dict[str, Any] = {"n": len(live), "path": str(live_path)}
    if live:
        live_kept, live_pred, live_label = _scored(live, fitted)
        live_report.update({
            "wins": int(live_label.sum()),
            "mean_p": float(live_pred.mean()) if live_pred.size else None,
            "descriptive_only": len(live_kept) < 20,
            "metrics": _metrics(live_pred, live_label),
        })
    (out / "sim_vs_live.json").write_text(json.dumps(live_report, indent=1),
                                          encoding="utf-8")

    _write_jsonl(out / "labels_train.jsonl", train_rows)
    _write_jsonl(out / "labels_val.jsonl", val_rows)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(repo),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "config": {"allies": cfg.allies, "enemies": cfg.enemies,
                   "spells": cfg.spells, "max_rounds": cfg.max_rounds},
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "checkpoint_feat_dim": feat_dim,
        "observation_mode": obs_mode,
        "args": {key: (str(value) if isinstance(value, Path) else value)
                 for key, value in vars(args).items()},
        "rows": {"train": len(train_rows), "val": len(val_rows),
                 "ood": len(ood_rows), "live": len(live)},
        "gate": report["gate"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                       encoding="utf-8")

    print(json.dumps({
        "train": len(train_rows), "val": len(val_rows), "ood": len(ood_rows),
        "ece": metrics.get("ece"), "brier": metrics.get("brier"),
        "baseline_brier": baseline.get("brier"), "auc": metrics.get("auc"),
        "baseline_auc": baseline.get("auc"), "gate": "pass" if passed else "FAIL",
        "out": str(out),
    }, indent=1), flush=True)
    if args.enforce and not passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
