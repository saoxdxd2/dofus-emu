"""560-cell combat encoder.

This is the spatial companion to ``combat/encounter/model.py``. The encounter
actor is a set-transformer over fighter tokens; it cannot see the board. This
model reads:

* 560 cell tokens (walkable/LoS flags, occupancy, distance, visibility),
* fighter tokens (HP/AP/MP, cell, team, resists, boss flags),
* plan tokens (the solver's stratified legal plans and their predicted effects),

and returns a score per plan plus a value. It ranks legal plans; it never invents
an action, spell id or cell.

The forward pass runs on whichever array backend exists -- jax when installed
(training box, jit-compiled), numpy otherwise (installed embedded interpreter,
eager) -- through ``combat.grid_backend``.

Architecture notes (2026-12-09, capacity and readout rework):

* The plan score is no longer a bilinear ``plan_i . q / sqrt(d)`` against one
  fixed board vector. That readout scores each plan *in isolation*, so it cannot
  express "A beats B" -- which is exactly what a preference label asserts. Plans
  now cross-attend to the board context and are scored by a per-token head.
* The bilinear form also had no temperature, so the softmax started
  over-confident (measured entropy 1.5 against a max of log 16 = 2.77) and the
  cross-entropy gradient was weak from step one. ``score_temp`` is now learned.
* The value head was ``tanh``-bounded behind a He-scaled last layer, so it was
  born saturated: the shipped checkpoint emitted exactly -1.0 with tanh' = 0.0
  and could never learn. It is now a linear head over attention-pooled context.
* The default width is 128, not 768. 30.7M parameters against a corpus of ~1500
  boards is ~20k parameters per example; the recorded run plateaued at CE 2.26
  against a 2.77 uniform baseline and a 1.93 tied-set floor.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, Optional, Tuple
import logging
logger = logging.getLogger(__name__)

import numpy as np

try:
    from combat.grid_backend import (XP, f32, relu, softmax, rsqrt, tree_map,
                                     tree_leaves, random, HAS_JAX, BACKEND)
except ImportError:  # Kaggle standalone: grid_backend.py sits beside this file
    from grid_backend import (XP, f32, relu, softmax, rsqrt, tree_map,
                              tree_leaves, random, HAS_JAX, BACKEND)

NEG = f32(-1.0e9)

CELL_FEATS = 14
FIGHTER_FEATS = 20
PLAN_FEATS = 16
MAX_FIGHTERS = 16
MAX_PLANS = 16
#: How many cell tokens reach the transformer. A fight touches a fraction of the
#: 560-cell map: everything outside the walkable/LOS/reachable set is padded zeros
#: that attention still pays O(N^2) for. 128 keeps every cell a plan can name
#: (20-150 on the recorded maps) while cutting attention by 19x at N=560.
DEFAULT_ACTIVE_CELLS = 128
MIN_ACTIVE_CELLS = 16
DEFAULT_HIDDEN = 128
DEFAULT_CELL_LAYERS = 1
DEFAULT_FIGHTER_LAYERS = 1
DEFAULT_PLAN_LAYERS = 1
DEFAULT_HEADS = 4

#: Index of the plan feature carrying the cell the plan acts on, written by
#: ``grid_dataset.plan_rows`` as ``cell_id / NB_CELLS``, or -1 when the plan names
#: no cell. ``prune_board`` reads it so a cell a plan can name is never pruned.
PLAN_TARGET_CELL_FEAT = 14

#: Salience bonus for a cell some plan acts on. Larger than any prior term in
#: ``cell_salience`` (max ~5.5) so such a cell always survives pruning -- dropping
#: it would hide the plan's own target from the model that has to rank it.
PLAN_CELL_BONUS = 100.0


def _block(key: Any, hidden: int) -> Dict[str, Any]:
    keys = iter(random.split(key, 8))
    return {
        "ln1": _ln_init(next(keys), hidden),
        "qkv": _dense(next(keys), hidden, 3 * hidden),
        "out": _dense(next(keys), hidden, hidden),
        "ln2": _ln_init(next(keys), hidden),
        "mlp1": _dense(next(keys), hidden, 2 * hidden),
        "mlp2": _dense(next(keys), 2 * hidden, hidden),
    }


def _ln_init(key: Any, width: int) -> Tuple[Any, Any]:
    return XP.ones((width,)), XP.zeros((width,))


def _dense(key: Any, fan_in: int, fan_out: int,
           scale: float = 2.0) -> Tuple[Any, Any]:
    w = random.normal(key, (fan_in, fan_out)) * XP.sqrt(
        f32(scale / max(1, fan_in)))
    return w, XP.zeros((fan_out,), dtype=f32)


def _ln(x: Any, wb: Tuple[Any, Any]) -> Any:
    g, b = wb
    mean = XP.mean(x, axis=-1, keepdims=True)
    var = XP.mean(XP.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * rsqrt(var + 1e-5) * g + b


def cell_salience(cells: Any, cell_mask: Any) -> Any:
    """Per-cell importance prior, from the features the encoder already receives.

    Pre-attention pruning has to be cheap: computing it must cost less than the
    attention it removes. This is one pass over the cell tensor, no geometry, no
    fighter loop -- the interesting cells are already labelled as such by
    ``grid_dataset._cells``:

        occupied (|4|)      somebody is standing there
        reachable_now (13)  the character can stand there this turn
        covered_by_enemy (12) standing there gets hit
        los_from_me (3)     a spell can be cast there
        walkable (2)        at least a legal cell
        1 - distance (6)    tie-break towards the fight

    Cells outside ``cell_mask`` are pushed to NEG so they only survive when
    every cell is masked out.

    This is a *prior*, not a learned scorer. A learned one would need a per-cell
    supervision target, and the pruning gather (``take_along_axis``) carries no
    gradient into the salience weights anyway -- indices are integers. What
    matters for correctness is that no cell a plan can name is ever dropped, and
    ``prune_board`` guarantees that separately.
    """
    walk = cells[..., 2]
    los = cells[..., 3]
    occupied = XP.abs(cells[..., 4])
    distance = cells[..., 6]
    covered = cells[..., 12]
    reachable = cells[..., 13]
    score = (2.0 * occupied + 1.5 * reachable + 1.0 * covered
             + 1.0 * los + 0.5 * walk + 0.5 * (1.0 - distance))
    # A deterministic tie-break by cell id. Most of a map scores exactly 0, and
    # numpy's argsort, jax's top_k and torch's topk do not agree on which of
    # several equal values they return first -- so without this the ONNX export
    # and the trained model would gather different (equally irrelevant) cells and
    # the parity check would fail for no real reason.
    total = int(cells.shape[1])
    score = score - XP.arange(total) * f32(1e-6)
    return XP.where(cell_mask, score, NEG)


def plan_cell_hits(plans: Any, total_cells: int) -> Any:
    """``[B, total_cells]`` bool: does any plan name this cell?

    Reads ``PLAN_TARGET_CELL_FEAT``, which ``grid_dataset.plan_rows`` writes as
    ``cell_id / NB_CELLS`` (or -1 for a plan that names no cell). Rounding
    recovers the id exactly because the divisor is the same cell count.
    """
    column = plans[..., PLAN_TARGET_CELL_FEAT]
    named = column >= 0.0
    ids = XP.rint(XP.where(named, column * f32(total_cells), f32(0.0)))
    ids = XP.clip(ids, 0, total_cells - 1).astype(XP.int32)
    matches = (ids[:, :, None] == XP.arange(total_cells)[None, None, :])
    return XP.any(matches & named[:, :, None], axis=1)


def _top_k(scores: Any, k: int) -> Any:
    if HAS_JAX:
        import jax
        return jax.lax.top_k(scores, int(k))[1]
    # numpy: argsort is O(N log N) on 560 floats -- ~9 us, two orders below the
    # attention it removes. jax's top_k exists so the jitted path stays static.
    return XP.argsort(-XP.asarray(scores), axis=-1)[:, :int(k)].astype(XP.int32)


def prune_board(cells: Any, cell_mask: Any,
                active_cells: int = DEFAULT_ACTIVE_CELLS,
                plans: Any = None) -> Tuple[Any, Any, Any]:
    """Gather the top-``active_cells`` tokens per board before the transformer.

    Returns ``(cells, cell_mask, index)``; ``index`` is ``[B, k]`` so a caller can
    map a pruned token back to its cell id. ``active_cells <= 0`` or a budget at
    least as large as the tensor disables pruning and returns the inputs.

    When ``plans`` is given, every cell some plan names gets ``PLAN_CELL_BONUS``
    so it cannot be pruned. Without that guarantee the salience prior could drop
    a plan's own target cell, and the ranker would score that plan against a
    board it can no longer see -- silently, and only on some boards.
    """
    total = int(cells.shape[1])
    if active_cells is None or int(active_cells) <= 0 or int(active_cells) >= total:
        return cells, cell_mask, None
    k = max(MIN_ACTIVE_CELLS, int(active_cells))
    k = min(k, total)
    salience = cell_salience(cells, cell_mask)
    if plans is not None:
        salience = salience + f32(PLAN_CELL_BONUS) * plan_cell_hits(plans, total)
    index = _top_k(salience, k)
    gathered = XP.take_along_axis(cells, index[..., None], axis=1)
    mask = XP.take_along_axis(cell_mask, index, axis=1)
    return gathered, mask, index


def attention_flops(tokens: int, width: int, layers: int, heads: int,
                    batch: int = 1) -> int:
    """Multiply-adds in the N^2 terms alone (scores and weighted sum).

    This is what pruning changes by (560/128)^2 = 19.1x. The projections are O(N)
    and do not scale with the active set the same way; ``stack_flops`` reports the
    whole cell stack, where the projection term dominates and the honest saving
    is lower than 19x.
    """
    del heads  # each head is a slice of the same width; the total is unchanged
    return int(batch * layers * 2 * tokens * tokens * width)


def stack_flops(tokens: int, width: int, layers: int, batch: int = 1) -> int:
    """Total multiply-adds in the cell stack: QKV/out/MLP plus the N^2 terms."""
    per_layer = 4 * tokens * width * width + 2 * tokens * tokens * width
    return int(batch * layers * per_layer)


def _split_heads(x: Any, heads: int, tokens: int, width: int) -> Any:
    return x.reshape(-1, tokens, heads, width // heads).transpose(0, 2, 1, 3)


def _merge_heads(x: Any, tokens: int, width: int) -> Any:
    return x.transpose(0, 2, 1, 3).reshape(-1, tokens, width)


def _attention(p: Dict[str, Any], x: Any, mask: Any,
               heads: int) -> Any:
    batch, tokens, width = x.shape
    qkv = _dense_apply(x, p["qkv"]).reshape(
        batch, tokens, 3, heads, width // heads)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    logits = XP.einsum("bhtd,bhsd->bhts", q, k) / XP.sqrt(
        f32(width // heads))
    logits = XP.where(mask[:, None, None, :], logits, NEG)
    probs = softmax(logits, axis=-1)
    out = XP.einsum("bhts,bhsd->bhtd", probs, v)
    out = out.transpose(0, 2, 1, 3).reshape(batch, tokens, width)
    return _dense_apply(out, p["out"])


def _cross_attention(p: Dict[str, Any], x: Any, context: Any,
                     context_mask: Any, heads: int) -> Any:
    """``x`` (the queries) attends to ``context`` (the keys and values)."""
    batch, tokens, width = x.shape
    sources = int(context.shape[1])
    q = _split_heads(_dense_apply(x, p["xq"]), heads, tokens, width)
    k = _split_heads(_dense_apply(context, p["xk"]), heads, sources, width)
    v = _split_heads(_dense_apply(context, p["xv"]), heads, sources, width)
    logits = XP.einsum("bhtd,bhsd->bhts", q, k) / XP.sqrt(
        f32(width // heads))
    logits = XP.where(context_mask[:, None, None, :], logits, NEG)
    probs = softmax(logits, axis=-1)
    out = XP.einsum("bhts,bhsd->bhtd", probs, v)
    return _dense_apply(_merge_heads(out, tokens, width), p["xo"])


def _attention_pool(x: Any, query: Any, mask: Any) -> Any:
    """Masked single-query attention pooling -> ``[B, width]``.

    A mean pool cannot down-weight padding or say which tokens matter. This can,
    for the cost of one vector plus a softmax.
    """
    width = int(x.shape[-1])
    logits = XP.einsum("btd,d->bt", x, query) / XP.sqrt(f32(width))
    logits = XP.where(mask, logits, NEG)
    weights = softmax(logits, axis=-1)[..., None]
    return XP.sum(x * weights, axis=1)


def init_params(key: Any,
                cell_feats: int = CELL_FEATS,
                fighter_feats: int = FIGHTER_FEATS,
                plan_feats: int = PLAN_FEATS,
                hidden: int = DEFAULT_HIDDEN,
                cell_layers: int = DEFAULT_CELL_LAYERS,
                fighter_layers: int = DEFAULT_FIGHTER_LAYERS,
                plan_layers: int = DEFAULT_PLAN_LAYERS,
                heads: int = DEFAULT_HEADS) -> Dict[str, Any]:
    keys = iter(random.split(key, 64))
    p: Dict[str, Any] = {}
    p["cell_in"] = _dense(next(keys), cell_feats, hidden)
    p["cell_type"] = XP.zeros((hidden,))
    p["cell_blocks"] = [_block(next(keys), hidden)
                        for _ in range(cell_layers)]
    p["fighter_in"] = _dense(next(keys), fighter_feats, hidden)
    p["fighter_type"] = XP.zeros((hidden,))
    p["fighter_blocks"] = [_block(next(keys), hidden)
                           for _ in range(fighter_layers)]
    p["plan_in"] = _dense(next(keys), plan_feats, hidden)
    p["plan_type"] = XP.zeros((hidden,))
    p["plan_blocks"] = [_block(next(keys), hidden)
                        for _ in range(plan_layers)]

    # Plans attend to the board (cells and fighters) before being scored. This is
    # the readout change: plan i's score may now depend on the board *and* on the
    # other plans, instead of being one dot product against a fixed vector.
    p["xln"] = _ln_init(next(keys), hidden)
    p["xq"] = _dense(next(keys), hidden, hidden)
    p["xk"] = _dense(next(keys), hidden, hidden)
    p["xv"] = _dense(next(keys), hidden, hidden)
    p["xo"] = _dense(next(keys), hidden, hidden)
    p["score"] = _dense(next(keys), hidden, 1)
    # Learned inverse temperature. The bilinear readout had none, so the softmax
    # started at entropy 1.5 against a max of log 16 = 2.77 and the CE gradient
    # was weak from step one.
    p["score_temp"] = XP.ones((), dtype=f32)

    p["value_q"] = XP.zeros((hidden,), dtype=f32)
    p["value1"] = _dense(next(keys), hidden, hidden)
    p["value2"] = _dense(next(keys), hidden, 1)
    return p


def _dense_apply(x: Any, wb: Tuple[Any, Any]) -> Any:
    return x @ wb[0] + wb[1]


def _pool(x: Any, mask: Any) -> Any:
    weights = mask[..., None].astype(f32)
    return XP.sum(x * weights, axis=1) / XP.maximum(
        XP.sum(weights, axis=1), 1.0)


def _encode(x: Any, blocks: list, mask: Any, heads: int) -> Any:
    for block in blocks:
        h = _ln(x, block["ln1"])
        x = x + _attention(block, h, mask, heads)
        h = _ln(x, block["ln2"])
        h = relu(_dense_apply(h, block["mlp1"]))
        h = _dense_apply(h, block["mlp2"])
        x = x + h
    return x


def forward(params: Dict[str, Any],
            cells: Any, cell_mask: Any,
            fighters: Any, fighter_mask: Any,
            plans: Any, plan_mask: Any,
            heads: int = DEFAULT_HEADS,
            active_cells: int = DEFAULT_ACTIVE_CELLS) -> Dict[str, Any]:
    """cells [B,560,Fc], fighters [B,16,Ff], plans [B,16,Fp] -> scores/value.

    ``active_cells`` prunes the cell tensor before the first transformer layer
    (see ``prune_board``); pass 0 to run over all 560 tokens, which is what the
    pruning parity test compares against.
    """
    cells, cell_mask, cell_index = prune_board(cells, cell_mask, active_cells,
                                               plans)
    cell = relu(_dense_apply(cells, params["cell_in"]))
    cell = cell + params["cell_type"]
    cell = _encode(cell, params["cell_blocks"], cell_mask, heads)

    fighter = relu(_dense_apply(fighters, params["fighter_in"]))
    fighter = fighter + params["fighter_type"]
    fighter = _encode(fighter, params["fighter_blocks"], fighter_mask, heads)

    plan = relu(_dense_apply(plans, params["plan_in"]))
    plan = plan + params["plan_type"]
    plan = _encode(plan, params["plan_blocks"], plan_mask, heads)

    # One context for both readouts: the surviving cells plus the fighters.
    context = XP.concatenate([cell, fighter], axis=1)
    context_mask = XP.concatenate([cell_mask, fighter_mask], axis=-1)

    # Readout: each plan looks at the board, then gets its own scalar.
    plan = plan + _cross_attention(params, _ln(plan, params["xln"]),
                                   context, context_mask, heads)
    scores = _dense_apply(plan, params["score"])[..., 0] * params["score_temp"]
    scores = XP.where(plan_mask, scores, NEG)

    pooled = _attention_pool(context, params["value_q"], context_mask)
    value = _dense_apply(relu(_dense_apply(pooled, params["value1"])),
                         params["value2"])[:, 0]

    # ``cell_index`` is None when pruning is off. ``prune_board`` documents it as
    # "so a caller can map a pruned token back to its cell id", but ``forward``
    # used to drop it on the floor, so no caller could ever get it.
    return {"scores": scores, "value": value, "cell_index": cell_index}


def param_count(params: Any) -> int:
    return int(sum(int(x.size) for x in tree_leaves(params)))


def fit_stats(cells: np.ndarray, fighters: np.ndarray,
              plans: np.ndarray) -> Dict[str, Any]:
    """Per-channel mean/std for the three streams, fit on TRAIN only.

    Every channel used to be hand-scaled with a magic constant (``/1000``,
    ``min(1.0, x / 30.0)``, and a ``/20`` that disagreed with the cell tensor's
    ``/32``). Those constants are how a scaling bug could sit in the encoder
    unnoticed. Fitting the statistics once, freezing them into the checkpoint and
    applying the same numbers at inference makes the two sides agree by
    construction.
    """
    def _stats(array: np.ndarray) -> Dict[str, list]:
        flat = array.reshape(-1, array.shape[-1]).astype(np.float64)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return {"mean": mean.tolist(), "std": std.tolist()}

    return {
        "cells": _stats(cells),
        "fighters": _stats(fighters),
        "plans": _stats(plans),
    }


def apply_stats(cells: Any, fighters: Any, plans: Any,
                stats: Optional[Dict[str, Any]]) -> Tuple[Any, Any, Any]:
    """Standardise the three streams with the frozen training statistics.

    ``None`` is a pass-through, so a checkpoint without stats still runs; the
    caller is expected to have refused it already.
    """
    if not stats:
        return cells, fighters, plans

    def _apply(array: Any, block: Dict[str, Any]) -> Any:
        mean = XP.asarray(np.asarray(block["mean"], dtype=np.float32))
        std = XP.asarray(np.asarray(block["std"], dtype=np.float32))
        return (array - mean) / std

    return (_apply(cells, stats["cells"]),
            _apply(fighters, stats["fighters"]),
            _apply(plans, stats["plans"]))


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-params", action="store_true")
    parser.add_argument("--forward-check", action="store_true")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--cell-layers", type=int, default=DEFAULT_CELL_LAYERS)
    parser.add_argument("--fighter-layers", type=int, default=DEFAULT_FIGHTER_LAYERS)
    parser.add_argument("--plan-layers", type=int, default=DEFAULT_PLAN_LAYERS)
    parser.add_argument("--active-cells", type=int, default=DEFAULT_ACTIVE_CELLS,
                        help="cell tokens kept before attention (0 = all 560)")
    args = parser.parse_args(argv)
    if not HAS_JAX:
        # init_params draws from the random stream, which needs jax. On a numpy
        # backend we can still report the architecture but cannot initialise or
        # run a forward pass -- that is training-box work.
        logger.debug("params <jax required to initialise> hidden", args.hidden,
              "layers", args.cell_layers, args.fighter_layers, args.plan_layers,
              "backend", BACKEND)
        logger.debug("forward-check skipped: numpy backend is inference only")
        return 0
    import jax  # noqa: import only on the training box; guarded by HAS_JAX
    params = init_params(jax.random.PRNGKey(0),
                         hidden=args.hidden,
                         cell_layers=args.cell_layers,
                         fighter_layers=args.fighter_layers,
                         plan_layers=args.plan_layers)
    count = param_count(params)
    logger.debug("params", count, "hidden", args.hidden,
          "layers", args.cell_layers, args.fighter_layers, args.plan_layers)
    if args.forward_check:
        cells = XP.zeros((2, 560, CELL_FEATS), dtype=f32)
        cell_mask = XP.ones((2, 560), dtype=bool)
        # A realistic board: me at 300, two reachable cells, an enemy at 320.
        for cell_id in (300, 301, 302, 320):
            cells = cells.at[0, cell_id, 2].set(1.0)
            cells = cells.at[0, cell_id, 3].set(1.0)
        for cell_id in (301, 302):
            cells = cells.at[0, cell_id, 13].set(1.0)
        cells = cells.at[0, 320, 4].set(-1.0)
        fighters = XP.zeros((2, MAX_FIGHTERS, FIGHTER_FEATS), dtype=f32)
        fighter_mask = XP.ones((2, MAX_FIGHTERS), dtype=bool)
        plans = XP.zeros((2, MAX_PLANS, PLAN_FEATS), dtype=f32)
        plan_mask = XP.ones((2, MAX_PLANS), dtype=bool)
        out = forward(params, cells, cell_mask, fighters, fighter_mask,
                      plans, plan_mask, active_cells=args.active_cells)
        logger.debug("active cells", args.active_cells, "scores", out["scores"].shape, "finite",
              bool(XP.isfinite(out["scores"]).all()),
              "value", out["value"].shape,
              bool(XP.isfinite(out["value"]).all()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
