"""Supervised trainer for the 560-cell combat core.

This trains the grid encoder to rank the solver's legal plans on the synthetic
solver-distillation corpus (`combat.grid_synth`). It is not live combat: the
labels are the solver's own plan scores.

Capacity is 487,811 parameters by default, not 30.7M. The larger model was ~20k
parameters per training example on this corpus and plateaued at CE 2.26 against a
2.77 uniform baseline; see `grid_model` for the readout changes that go with the
smaller shape.

Metrics are reported against two reference points that make them readable:
`ce_uniform` (log 16, what knowing nothing scores) and `ce_floor` (mean log of the
winning-set size, the best any model can do on tied labels). `top1` alone is not
interpretable here -- 96% of boards are tied, so it is ~0.95 for free.

The label is a distribution over plans, not an index. Where the solver has one
best plan that is a one-hot; where it is indifferent over a set the target is
uniform on that set and the loss is the KL to it. See `grid_dataset._plans` for
why the corpus no longer drops tied boards -- they are 96% of it.

    python -m combat.grid_train --hidden 64 --cell-layers 1 \
        --fighter-layers 1 --plan-layers 1 --epochs 1 --batch 8
    python -m combat.grid_train --hidden 768 --epochs 4 --batch 8
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import logging
logger = logging.getLogger(__name__)

try:
    from combat import grid_model
except ImportError:  # Kaggle standalone: grid_model.py sits beside this script
    import grid_model


#: Divisor that maps a solver plan score (raw damage-like units: `dealt` plus a
#: kill bonus plus utility, so roughly -500..3000) onto the value head's range.
#: This was an inline ``/ 1000.0`` literal feeding ``tanh``; the head is now
#: linear, so this is a plain unit scale and the loss is Huber, which does not
#: saturate the way a bounded target behind ``tanh`` did.
VALUE_SCALE = 1000.0


def _tree_zeros(params) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, params)


def adam_init(params) -> Any:
    return {"m": _tree_zeros(params), "v": _tree_zeros(params), "t": 0}


def adam_update(params, grads, opt, lr: float = 3e-4) -> Any:
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = opt["t"] + 1
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, 1.0 / (norm + 1e-6))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g,
                               opt["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g,
                               opt["v"], grads)
    mh = jax.tree_util.tree_map(lambda x: x / (1 - b1 ** t), m)
    vh = jax.tree_util.tree_map(lambda x: x / (1 - b2 ** t), v)
    params = jax.tree_util.tree_map(
        lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, mh, vh)
    return params, {"m": m, "v": v, "t": t}

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "combat_grid_synth"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "models" / "combat_grid"


#: (array key, trailing width, name of the constant that sets it)
_WIDTHS = (
    ("cells", grid_model.CELL_FEATS, "CELL_FEATS"),
    ("fighters", grid_model.FIGHTER_FEATS, "FIGHTER_FEATS"),
    ("plans", grid_model.PLAN_FEATS, "PLAN_FEATS"),
)


def _load(path: Path, limit: int = 0) -> Dict[str, jax.Array]:
    """Load one split, refusing a tensor whose last axis the model cannot eat.

    The width check exists because the failure it prevents is invisible. A
    12-wide corpus fed to a 14-input ``cell_in`` does not raise here; it raises
    deep inside a jitted matmul, after the params are built and the first batch
    is resident, with a shape message that names neither the file nor the
    encoder. Worse, if the widths happened to agree by accident (say a corpus
    built for a 12-channel encoder and a model widened to 12 for some other
    reason) it would train happily on misaligned channels and simply score
    worse -- a silent regression with no traceback at all.

    So: fail on read, name the file, name the constant, and print the command
    that regenerates the corpus. ``combat.grid_synth`` is the only thing that
    writes these tensors, and it reads the width from ``grid_dataset._cells``,
    so re-running it is always the correct repair.
    """
    data = np.load(path)
    out = {}
    for key, width, const in _WIDTHS:
        if key not in data:
            raise SystemExit("%s has no %r array; regenerate the corpus:\n"
                             "  python -m combat.grid_synth --out %s"
                             % (path, key, path.parent))
        got = data[key].shape[-1]
        if int(got) != int(width):
            raise SystemExit(
                "%s: %s is %d-wide but grid_model.%s is %d.\n"
                "The corpus predates the encoder. Regenerate it:\n"
                "  python -m combat.grid_synth --out %s"
                % (path, key, got, const, width, path.parent))
    for key in ("cells", "cell_mask", "fighters", "fighter_mask",
                "plans", "plan_mask", "scores", "labels"):
        value = data[key]
        if limit and value.shape[0] > limit:
            value = value[:limit]
        out[key] = jnp.asarray(value)
    # A corpus written before the soft label existed carries only the hard one.
    # Treat it as a one-hot target rather than refusing the file: the arithmetic
    # is identical for a unique best plan, which is all such a corpus contains.
    if "targets" in data:
        targets = data["targets"]
        if limit and targets.shape[0] > limit:
            targets = targets[:limit]
        out["targets"] = jnp.asarray(targets, dtype=jnp.float32)
    else:
        hard = np.asarray(out["labels"])
        onehot = np.zeros((hard.shape[0], grid_model.MAX_PLANS), dtype=np.float32)
        onehot[np.arange(hard.shape[0]), hard.astype(np.int32)] = 1.0
        out["targets"] = jnp.asarray(onehot)
    return out


def _batch(data: Dict[str, jax.Array], indices: np.ndarray) -> Dict[str, jax.Array]:
    return {key: value[indices] for key, value in data.items()}


def _loss(params, batch) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    out = grid_model.forward(
        params, batch["cells"], batch["cell_mask"],
        batch["fighters"], batch["fighter_mask"],
        batch["plans"], batch["plan_mask"])
    logp = jax.nn.log_softmax(out["scores"], axis=-1)
    # Cross-entropy against the solver's *soft* label. When the solver has one
    # best plan this is the ordinary -log p(label); when it is indifferent over a
    # set of k plans the target is uniform on that set and the loss is the KL
    # between the model's distribution and "any of these is fine". That is the
    # whole reason the corpus stopped rejecting ties: 96% of boards are tied, and
    # a hard label there would have to invent a preference.
    ce = -jnp.mean(jnp.sum(batch["targets"] * logp, axis=-1))
    best = jnp.sum(batch["targets"] * batch["scores"], axis=-1)
    value_target = best / VALUE_SCALE
    # Huber, not squared error: the solver's scores have a long upper tail (a
    # kill bonus is a whole max-HP bar), and a handful of those rows used to
    # dominate the value gradient.
    vloss = jnp.mean(_huber(out["value"], value_target))
    rows = jnp.arange(logp.shape[0])
    picked = out["scores"].argmax(axis=-1)
    top1 = jnp.mean((batch["targets"][rows, picked] > 0.0).astype(jnp.float32))
    return ce + 0.1 * vloss, {"ce": ce, "vloss": vloss, "top1": top1}


def _huber(pred: Any, target: Any, delta: float = 1.0) -> Any:
    error = pred - target
    absolute = jnp.abs(error)
    quadratic = jnp.minimum(absolute, delta)
    return 0.5 * quadratic ** 2 + delta * (absolute - quadratic)


@jax.jit
def _eval_step(params, cells, cell_mask, fighters, fighter_mask,
               plans, plan_mask, targets) -> Any:
    """One evaluation batch, compiled.

    Returns ``(ce_sum, hits, floor_sum, pair_correct, pair_total)``. ``top1``
    alone is a misleading number on this corpus: 96% of boards are tied, so
    "did you name a winner" is satisfied by almost any ordering and a model that
    learned nothing still scores ~0.95. The two additions make the number
    interpretable:

    * ``floor_sum`` -- ``log k`` per row, k = size of the winning set. That is the
      best cross-entropy any model can reach, so ``ce`` is only meaningful next
      to it (and next to ``log 16 = 2.77``, the knowing-nothing value).
    * ``pair_correct`` -- over (winner, non-winner) *pairs*, is the winner scored
      higher? Ties sit inside the winning set and are excluded by construction,
      so this does not inherit the inflation that makes ``top1`` useless here.

    Eager `grid_model.forward` over 30.7 M parameters costs tens of seconds per
    batch on CPU: attention over 560 cells is dispatched one op at a time. The
    training step was jitted and this was not, so validation -- which runs every
    epoch and again at the end -- dominated a run that was assumed to be
    compute-bound on the gradients. Measured: a 16-step training run with 128
    rows per split did not finish in 15 minutes, almost all of it here.
    """
    out = grid_model.forward(params, cells, cell_mask, fighters, fighter_mask,
                             plans, plan_mask)
    logp = jax.nn.log_softmax(out["scores"], axis=-1)
    ce = -jnp.sum(jnp.sum(targets * logp, axis=-1))
    picked = out["scores"].argmax(-1)
    hit = jnp.sum(targets[jnp.arange(logp.shape[0]), picked] > 0.0)
    winners = jnp.sum(targets > 0.0, axis=-1)
    floor = jnp.sum(jnp.log(jnp.maximum(winners, 1.0)))

    scores = out["scores"]
    win = (targets > 0.0)[:, :, None]
    lose = (targets <= 0.0)[:, None, :]
    ordered = (scores[:, :, None] - scores[:, None, :]) > 0.0
    valid = win & lose
    pair_correct = jnp.sum((ordered & valid).astype(jnp.float32))
    pair_total = jnp.sum(valid.astype(jnp.float32))
    return ce, hit, floor, pair_correct, pair_total


def evaluate(params, data: Dict[str, jax.Array], batch_size: int) -> Dict[str, float]:
    if not data["labels"].shape[0]:
        return {"rows": 0}
    ce = hit = floor = pair_correct = pair_total = 0.0
    rows = int(data["labels"].shape[0])
    for start in range(0, rows, batch_size):
        batch = _batch(data, np.arange(start, min(rows, start + batch_size)))
        part = _eval_step(params, batch["cells"], batch["cell_mask"],
                          batch["fighters"], batch["fighter_mask"],
                          batch["plans"], batch["plan_mask"],
                          batch["targets"])
        ce += float(part[0])
        hit += float(part[1])
        floor += float(part[2])
        pair_correct += float(part[3])
        pair_total += float(part[4])
    uniform = float(np.log(grid_model.MAX_PLANS))
    result = {
        "rows": rows,
        "ce": ce / rows,
        # Best achievable CE on this corpus: the mean log of the winning-set size.
        "ce_floor": floor / rows,
        # What a model that learned nothing would score.
        "ce_uniform": uniform,
        "top1": hit / rows,
        "pairwise": (pair_correct / pair_total) if pair_total else None,
        "pairwise_pairs": pair_total,
    }
    span = uniform - result["ce_floor"]
    result["gap_closed"] = ((uniform - result["ce"]) / span) if span > 1e-9 else None
    return result


def _load_stats(data_dir: Path) -> Optional[Dict[str, Any]]:
    """Frozen per-channel statistics written by ``grid_dataset.write_splits``."""
    path = Path(data_dir) / "manifest.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("normalizer")
    except (ValueError, OSError):
        return None


def _normalise(data: Dict[str, jax.Array],
               stats: Optional[Dict[str, Any]]) -> Dict[str, jax.Array]:
    """Standardise the three input streams with the frozen training statistics.

    Applied here, and identically in ``grid_infer``, so the two sides cannot
    disagree about the input scale -- which is the failure the hand-written
    ``/20`` versus ``/32`` was.
    """
    if not stats:
        return data
    cells, fighters, plans = grid_model.apply_stats(
        data["cells"], data["fighters"], data["plans"], stats)
    out = dict(data)
    out.update({"cells": cells, "fighters": fighters, "plans": plans})
    return out


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=grid_model.DEFAULT_HIDDEN)
    parser.add_argument("--cell-layers", type=int, default=grid_model.DEFAULT_CELL_LAYERS)
    parser.add_argument("--fighter-layers", type=int, default=grid_model.DEFAULT_FIGHTER_LAYERS)
    parser.add_argument("--plan-layers", type=int, default=grid_model.DEFAULT_PLAN_LAYERS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-pairwise", type=float, default=0.5,
                        help="verification threshold: pairwise ranking accuracy")
    parser.add_argument("--allow-below-floor", action="store_true",
                        help="write the checkpoint even when the ranker does not beat chance")
    args = parser.parse_args(argv)
    train = _load(args.data / "train.npz", args.limit)
    val = _load(args.data / "val.npz", args.limit)
    test = _load(args.data / "test.npz", args.limit)
    if not train["labels"].shape[0]:
        # The recorded corpus is pass-only, so this is the expected state of a
        # fresh checkout. Point at the generator that produces actionable rows
        # instead of at the empty directory.
        print("no training rows. Build the synthetic curriculum first:\n"
              "  python -m combat.grid_synth --curriculum 200 --out %s" % args.data)
        return 2
    # One set of frozen statistics, fit on train only, applied to all three
    # splits here and to the live tensors in `grid_infer`.
    stats = _load_stats(args.data)
    if not stats:
        print("warning: no normalizer in %s/manifest.json; training on raw "
              "features. Regenerate the corpus so inference can match."
              % args.data)
    train = _normalise(train, stats)
    val = _normalise(val, stats)
    test = _normalise(test, stats)
    params = grid_model.init_params(
        jax.random.PRNGKey(args.seed), hidden=args.hidden,
        cell_layers=args.cell_layers, fighter_layers=args.fighter_layers,
        plan_layers=args.plan_layers)
    print("params", grid_model.param_count(params), "train", train["labels"].shape[0],
          "val", val["labels"].shape[0], "test", test["labels"].shape[0])
    opt = adam_init(params)
    grad = jax.jit(jax.value_and_grad(_loss, has_aux=True))
    history = []
    rng = np.random.default_rng(args.seed)
    indices = np.arange(int(train["labels"].shape[0]))
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(indices)
        total = 0.0
        count = 0
        for start in range(0, len(indices), args.batch):
            batch = _batch(train, indices[start:start + args.batch])
            (loss, aux), grads = grad(params, batch)
            params, opt = adam_update(params, grads, opt, args.lr)
            total += float(loss)
            count += 1
        row = {"epoch": epoch, "loss": total / max(1, count)}
        if val["labels"].shape[0]:
            row["val"] = evaluate(params, val, args.batch)
        history.append(row)
        print(json.dumps(row, sort_keys=True))
    metrics = {"history": history, "config": {
        "hidden": args.hidden, "cell_layers": args.cell_layers,
        "fighter_layers": args.fighter_layers, "plan_layers": args.plan_layers,
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
    }}
    if test["labels"].shape[0]:
        metrics["test"] = evaluate(params, test, args.batch)
        print("test", json.dumps(metrics["test"], sort_keys=True))

    # Verification before live boards. This used to compare `top1` against the
    # corpus's "uniform-guess floor", which cannot fail informatively: 96% of
    # boards are tied, so naming any winner scores ~0.95 and a model that learned
    # nothing passes. The check is now pairwise ranking -- can the model order a
    # winner above a non-winner more often than chance? That is the only claim a
    # ranker makes, and it is not inflated by ties, which sit inside the winning
    # set and are excluded from the pairs.
    evaluated = metrics.get("test") or (history[-1].get("val") if history else None)
    verified = True
    if evaluated and evaluated.get("rows"):
        pairwise = evaluated.get("pairwise")
        passed = pairwise is not None and float(pairwise) > float(args.min_pairwise)
        metrics["verification"] = {
            "pairwise": pairwise,
            "threshold": args.min_pairwise,
            "top1": evaluated.get("top1"),
            "ce": evaluated.get("ce"),
            "ce_floor": evaluated.get("ce_floor"),
            "ce_uniform": evaluated.get("ce_uniform"),
            "gap_closed": evaluated.get("gap_closed"),
            "passed": passed,
        }
        print("verification", json.dumps(metrics["verification"], sort_keys=True))
        verified = passed or args.allow_below_floor
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "model.pkl").open("wb") as handle:
        pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params),
                     "config": metrics["config"], "metrics": metrics,
                     "normalizer": stats}, handle)
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", args.out)
    if not verified:
        print("checkpoint written but verification FAILED: pairwise ranking is not "
              "above chance, so this ranker is noise; pass --allow-below-floor to "
              "accept it deliberately")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
