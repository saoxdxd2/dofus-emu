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


#: Weight on the value (duel outcome) term. The value head is auxiliary -- the
#: ranker is served from `scores` -- so it is a small share of the total. It used
#: to be 0.1 on a target derived from the policy labels, which made it dead
#: weight; it now predicts the actual result, so the weight buys real information
#: about whether a position was won.
VALUE_WEIGHT = 0.2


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
    # Duel result for the side that owned each board: 1.0 won, 0.0 lost, 0.5
    # unknown/drawn. Absent in a live corpus, in which case every row carries no
    # outcome information and the value term is a constant 0.5 target -- the
    # policy loss still trains, which is the behaviour that existed before.
    if "outcomes" in data:
        outcomes = data["outcomes"]
        if limit and outcomes.shape[0] > limit:
            outcomes = outcomes[:limit]
        out["outcomes"] = jnp.asarray(outcomes, dtype=jnp.float32)
    else:
        out["outcomes"] = jnp.full((int(out["labels"].shape[0]),), 0.5,
                                   dtype=jnp.float32)
    return out


def _batch(data: Dict[str, jax.Array], indices: np.ndarray) -> Dict[str, jax.Array]:
    return {key: value[indices] for key, value in data.items()}


def _outcomes(batch: Dict[str, jax.Array]) -> Any:
    """Per-row duel results, defaulting to neutral when a corpus has none.

    ``outcomes`` is optional: ``_load`` fills it for splits recorded before duel
    results were carried through, but ``_loss`` and ``evaluate`` are also called
    with dicts assembled by hand (tests, tools). 0.5 is neutral on both sides of
    the contract -- as a row weight it gives ``0.5 + 0.5 = 1.0`` (no
    reweighting), and as a value target it sits on the decision boundary, so a
    corpus without outcomes trains the policy loss exactly as before and leaves
    the value head with no signal rather than a wrong one.

    Defined once, here, because the alternative is a default repeated in every
    caller and drifting apart.
    """
    value = batch.get("outcomes")
    if value is None:
        value = jnp.full((batch["targets"].shape[0],), 0.5, dtype=jnp.float32)
    return value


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
    #
    # Each row is weighted by the duel it came from (0.5 lost .. 1.5 won), so the
    # ranker spends its capacity on lines that actually led somewhere. This is a
    # reweighting of *which boards* matter, not a way to separate plans inside a
    # tied set: the solver plays its own top pick every turn, so the played plan
    # is always a member of the winning set and the outcome cannot say which
    # member was better. Doing that needs counterfactual rollouts per plan.
    outcomes = _outcomes(batch)
    weights = 0.5 + outcomes
    ce = -(jnp.sum(weights * jnp.sum(batch["targets"] * logp, axis=-1))
           / jnp.sum(weights))
    # The value head now predicts the actual result of the duel. It used to
    # regress `tanh(best / 1000)` -- a monotone function of the very labels the
    # policy loss already consumes, so it added no information, and the tanh
    # saturated it at birth (the shipped checkpoint emitted -1.0 with gradient 0).
    # An outcome is information the policy target does not contain.
    outcome = jnp.clip(outcomes, 0.0, 1.0)
    vloss = jnp.mean(_binary_cross_entropy_with_logits(out["value"], outcome))
    rows = jnp.arange(logp.shape[0])
    picked = out["scores"].argmax(axis=-1)
    top1 = jnp.mean((batch["targets"][rows, picked] > 0.0).astype(jnp.float32))
    return ce + VALUE_WEIGHT * vloss, {"ce": ce, "vloss": vloss, "top1": top1}


def _binary_cross_entropy_with_logits(logits: Any, target: Any) -> Any:
    # max(x, 0) - x * t + log(1 + exp(-|x|)); stable for large |x|.
    return (jnp.maximum(logits, 0.0) - logits * target
            + jnp.log1p(jnp.exp(-jnp.abs(logits))))


@jax.jit
def _eval_step(params, cells, cell_mask, fighters, fighter_mask,
               plans, plan_mask, targets, outcomes) -> Any:
    """One evaluation batch, compiled.

    Returns ``(ce_sum, hits, floor_sum, pair_correct, pair_total, value_bce_sum)``.
    ``top1`` alone is a misleading number on this corpus: 96% of boards are tied,
    so "did you name a winner" is satisfied by almost any ordering and a model
    that learned nothing still scores ~0.95. The additions make the number
    interpretable:

    * ``floor_sum`` -- ``log k`` per row, k = size of the winning set. That is the
      best cross-entropy any model can reach, so ``ce`` is only meaningful next
      to it (and next to ``log 16 = 2.77``, the knowing-nothing value).
    * ``pair_correct`` -- over (winner, non-winner) *pairs*, is the winner scored
      higher? Ties sit inside the winning set and are excluded by construction,
      so this does not inherit the inflation that makes ``top1`` useless here.
    * ``value_bce`` -- can the model tell a won position from a lost one? This is
      the only term fed by a signal the solver's own scores do not contain.

    Eager `grid_model.forward` over the full encoder costs tens of seconds per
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
    value_bce = jnp.sum(_binary_cross_entropy_with_logits(
        out["value"], jnp.clip(outcomes, 0.0, 1.0)))
    return ce, hit, floor, pair_correct, pair_total, value_bce


def evaluate(params, data: Dict[str, jax.Array], batch_size: int) -> Dict[str, float]:
    if not data["labels"].shape[0]:
        return {"rows": 0}
    ce = hit = floor = pair_correct = pair_total = value_bce = 0.0
    rows = int(data["labels"].shape[0])
    for start in range(0, rows, batch_size):
        batch = _batch(data, np.arange(start, min(rows, start + batch_size)))
        part = _eval_step(params, batch["cells"], batch["cell_mask"],
                          batch["fighters"], batch["fighter_mask"],
                          batch["plans"], batch["plan_mask"],
                          batch["targets"], _outcomes(batch))
        ce += float(part[0])
        hit += float(part[1])
        floor += float(part[2])
        pair_correct += float(part[3])
        pair_total += float(part[4])
        value_bce += float(part[5])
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
        "value_bce": value_bce / rows,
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


def _train_one(args, data_dir: Path, out_path: Path,
               slug: Optional[str] = None) -> int:
    """Train one ranker from ``data_dir`` and write it to ``out_path``.

    Shared by the generalist (``--out/model.pkl``), a single specialist
    (``--slug``) and the per-class sweep (``--all-classes``). Keeping one body
    for the three is the point: the split loading, the frozen-normaliser lookup
    and the verification gate cannot drift between a hand-run generalist and a
    swept specialist, which is exactly how the first checkpoint shipped with a
    different input scale than the code that loaded it.

    ``slug`` is written into the checkpoint. A specialist that was routed to the
    wrong class would otherwise load happily and answer confidently about a
    board it was never trained on, and nothing downstream could tell.
    """
    data_dir = Path(data_dir)
    out_path = Path(out_path)
    train = _load(data_dir / "train.npz", args.limit)
    val = _load(data_dir / "val.npz", args.limit)
    test = _load(data_dir / "test.npz", args.limit)
    if not train["labels"].shape[0]:
        # The recorded corpus is pass-only, so this is the expected state of a
        # fresh checkout. Point at the generator that produces actionable rows
        # instead of at the empty directory.
        print("no training rows in %s. Build the synthetic curriculum first:\n"
              "  python -m combat.grid_synth --curriculum 200 --out %s"
              % (data_dir, data_dir))
        return 2
    # One set of frozen statistics, fit on train only, applied to all three
    # splits here and to the live tensors in `grid_infer`.
    stats = _load_stats(data_dir)
    if not stats:
        print("warning: no normalizer in %s/manifest.json; training on raw "
              "features. Regenerate the corpus so inference can match." % data_dir)
    train = _normalise(train, stats)
    val = _normalise(val, stats)
    test = _normalise(test, stats)
    params = grid_model.init_params(
        jax.random.PRNGKey(args.seed), hidden=args.hidden,
        cell_layers=args.cell_layers, fighter_layers=args.fighter_layers,
        plan_layers=args.plan_layers)
    print("slug", slug or "-", "params", grid_model.param_count(params),
          "train", train["labels"].shape[0], "val", val["labels"].shape[0],
          "test", test["labels"].shape[0])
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
    metrics = {"history": history, "slug": slug, "config": {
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
            "value_bce": evaluated.get("value_bce"),
            "passed": passed,
        }
        print("verification", json.dumps(metrics["verification"], sort_keys=True))
        verified = passed or args.allow_below_floor
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params),
                     "config": metrics["config"], "metrics": metrics,
                     "normalizer": stats, "slug": slug}, handle)
    # `model.pkl` -> `model.metrics.json`, `<slug>.pkl` -> `<slug>.metrics.json`:
    # a per-class sweep writes fifteen checkpoints into one directory, and a
    # single shared metrics file would leave only the last class's numbers.
    out_path.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", out_path)
    if not verified:
        print("checkpoint written but verification FAILED: pairwise ranking is not "
              "above chance, so this ranker is noise; pass --allow-below-floor to "
              "accept it deliberately")
        return 1
    return 0


def _train_all_classes(args) -> int:
    """Train one specialist per class subdirectory written by ``grid_dataset``.

    Layout is ``<data>/<slug>/{train,val,test}.npz`` with a per-class manifest
    carrying that class's own frozen normaliser. Classes are discovered from
    disk rather than from a hard-coded breed list, so a corpus that only covers
    the breeds the ladder actually plays cannot silently train empty
    specialists, and a class the corpus gained needs no code change here.

    The worst exit code wins: one class that fails verification fails the sweep,
    even if the other fourteen passed.
    """
    root = Path(args.data)
    slugs = (sorted(p.name for p in root.iterdir()
                    if p.is_dir() and (p / "train.npz").is_file())
             if root.is_dir() else [])
    if not slugs:
        print("no per-class splits under %s. Rebuild the corpus so each board "
              "carries a `breed` (grid_synth) and grid_dataset splits it by "
              "class." % root)
        return 2
    worst = 0
    for slug in slugs:
        print("=== %s ===" % slug)
        code = _train_one(args, root / slug,
                          Path(args.out) / (slug + ".pkl"), slug=slug)
        worst = max(worst, code)
    print("swept", len(slugs), "classes into", args.out)
    return worst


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
    parser.add_argument("--slug", default=None,
                        help="class slug; writes <out>/<slug>.pkl (per-class routing)")
    parser.add_argument("--all-classes", action="store_true",
                        help="train one specialist per <data>/<slug>/ subdirectory")
    parser.add_argument("--min-pairwise", type=float, default=0.5,
                        help="verification threshold: pairwise ranking accuracy")
    parser.add_argument("--allow-below-floor", action="store_true",
                        help="write the checkpoint even when the ranker does not beat chance")
    args = parser.parse_args(argv)
    if args.all_classes:
        return _train_all_classes(args)
    # A slug is a routing key, so the file name has to carry it: `grid_infer`
    # resolves `models/combat_grid/<slug>.pkl` and falls back to `model.pkl` for
    # the generalist. Writing a specialist to `model.pkl` would silently replace
    # the fallback with one class's opinion.
    name = (args.slug + ".pkl") if args.slug else "model.pkl"
    return _train_one(args, args.data, Path(args.out) / name, slug=args.slug)


if __name__ == "__main__":
    raise SystemExit(main())
