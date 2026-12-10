"""Shared policy/value network for encounter self-play.

One set of weights plays both sides: actor tokens carry only information that
is relative to the acting team, so a policy that wins as the player also wins
as the monsters. That symmetry is what makes self-play a valid training signal
rather than two networks chasing each other.

Size is a deployment decision, not an accident: the host budget for a combat
head is under 1M parameters, and this pilot stays far below it (~0.2M at the
default width). The TPU is for rolling out many independent fights, not for a
large model.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from combat.encounter.backend import (Array, XP, log_softmax, random, relu,
                                       rsqrt, softmax)

from combat.encounter.env import Config


Params = Dict[str, Any]
NEG = XP.float32(-1.0e9)

# Dest-cell head contract (flag-gated parallel head; env/train decoding of the
# dest choice is a follow-up, this layer only carries the head through params,
# checkpoint and admission). 560 is `grid_arenas.NB_CELLS` -- one logit per
# arena cell -- kept local so importing the contract does not widen the import
# graph. The flag *is* the param tree: the head exists iff params carry a
# `dest` (alias `dest_cell`) entry, and `forward` only emits it when the caller
# also asks (`dest_cell=True`). Old checkpoints have no such entry and load and
# score exactly as before.
DEST_CELLS = 560
DEST_PARAM_KEYS = ("dest", "dest_cell")


def dest_head(params: Params):
    """The dest-cell head `(W, b)` in `params`, or None when the flag is off."""
    for key in DEST_PARAM_KEYS:
        if key in params:
            return params[key]
    return None


def dense(key: Array, fan_in: int, fan_out: int,
          scale: float = 2.0) -> Tuple[Array, Array]:
    w = random.normal(key, (fan_in, fan_out)) * XP.sqrt(XP.float32(scale / max(1, fan_in)))
    return w, XP.zeros((fan_out,), dtype=XP.float32)


def _ln_init(key: Array, width: int) -> Tuple[Array, Array]:
    return XP.ones((width,)), XP.zeros((width,))


def init_params(key: Array, feat_dim: int, global_dim: int,
                cfg: Config, hidden: int = 96, heads: int = 4,
                layers: int = 2, dest_cell: bool = False) -> Params:
    keys = iter(random.split(key, 64))
    p: Params = {}
    p["enc1"] = dense(next(keys), feat_dim, hidden)
    p["enc2"] = dense(next(keys), hidden, hidden)
    p["glob"] = dense(next(keys), global_dim, hidden)
    p["ln_in"] = _ln_init(next(keys), hidden)
    p["blocks"] = []
    for _ in range(layers):
        p["blocks"].append({
            "ln1": _ln_init(next(keys), hidden),
            "qkv": dense(next(keys), hidden, 3 * hidden),
            "out": dense(next(keys), hidden, hidden),
            "ln2": _ln_init(next(keys), hidden),
            "mlp1": dense(next(keys), hidden, 2 * hidden),
            "mlp2": dense(next(keys), 2 * hidden, hidden),
        })
    p["move"] = dense(next(keys), hidden, getattr(cfg, "n_moves", getattr(cfg, "moves", 3)))
    p["spell"] = dense(next(keys), hidden, cfg.n_spells)
    p["t_q"] = dense(next(keys), hidden, hidden)
    p["t_k"] = dense(next(keys), hidden, hidden)
    p["t_bias"] = XP.zeros((cfg.n_spells, cfg.n_actors), dtype=XP.float32)
    p["value1"] = dense(next(keys), 2 * hidden, hidden)
    p["value2"] = dense(next(keys), hidden, 1, scale=1.0)
    # Drawn last, after every legacy head, so requesting the dest head cannot
    # shift the draws (hence the weights) of an otherwise identical init.
    # A `cfg.dest_cell` attribute (once env carries one) also requests it.
    if bool(dest_cell) or bool(getattr(cfg, "dest_cell", False)):
        p["dest"] = dense(next(keys), hidden, DEST_CELLS)
    return p


def identity_block(hidden: int) -> Dict[str, Any]:
    """One pre-LN transformer block that is exactly the identity map.

    The trunk block (`trunk`) is residual in both sub-blocks:

        tokens += attention(ln1(tokens))          # ends in dense `out`
        tokens += mlp2(relu(mlp1(ln2(tokens))))   # ends in dense `mlp2`

    Zeroing the OUTPUT projection of each sub-block (`out` and `mlp2`,
    weights and biases) therefore zeroes each residual branch for every
    input, whatever the layer norms and upstream projections compute, and
    the block returns its input tokens unchanged -- bit for bit, because a
    finite residual stream plus an all-zero branch is the stream itself.

    The upstream projections (`qkv`, `mlp1`) are NOT zero: they are the
    deterministic tiled identity `[I I I]` / `[I I]`, so the activations the
    output projections read are the (layer-normed) tokens themselves. A
    fully-zero block would be a dead block -- the gradient into `out`/`mlp2`
    is the outer product of that activation with the incoming residual
    gradient, and a zero activation can never wake the block up. With a
    live activation the output projections receive gradient on the first
    step and the block starts learning from there. Deterministic tiling
    also means the graft needs no RNG key and disturbs no draw sequence.
    Layer norms match `init_params` (ones/zeros); they are inert here
    because both branches they feed are multiplied by zero downstream.
    """
    hidden = int(hidden)
    if hidden < 1:
        raise ValueError(f"hidden must be positive, got {hidden}")
    eye = XP.eye(hidden, dtype=XP.float32)
    return {
        "ln1": (XP.ones((hidden,), dtype=XP.float32),
                XP.zeros((hidden,), dtype=XP.float32)),
        "qkv": (XP.concatenate([eye, eye, eye], axis=1),
                XP.zeros((3 * hidden,), dtype=XP.float32)),
        "out": (XP.zeros((hidden, hidden), dtype=XP.float32),
                XP.zeros((hidden,), dtype=XP.float32)),
        "ln2": (XP.ones((hidden,), dtype=XP.float32),
                XP.zeros((hidden,), dtype=XP.float32)),
        "mlp1": (XP.concatenate([eye, eye], axis=1),
                 XP.zeros((2 * hidden,), dtype=XP.float32)),
        "mlp2": (XP.zeros((2 * hidden, hidden), dtype=XP.float32),
                 XP.zeros((hidden,), dtype=XP.float32)),
    }


def pad_depth(params: Params, from_layers: int, to_layers: int) -> Params:
    """Warm-start `params` at a greater trunk depth by appending identity blocks.

    Returns a new param tree whose `blocks` list is the original blocks
    followed by `(to_layers - from_layers)` `identity_block`s at the END of
    the trunk (just before the heads read the tokens), so the padded
    network computes exactly the function the original did: every original
    key, shape and array is preserved, and each appended block passes the
    residual stream through unchanged (see `identity_block`).

    `to_layers == from_layers` is a copy with the same blocks; a shallower
    target or a `from_layers` that disagrees with the block list refuses,
    because there is no identity answer for dropping trained blocks or for
    grafting onto a tree that is not the one the caller described. The
    input tree is not mutated.
    """
    from_layers, to_layers = int(from_layers), int(to_layers)
    blocks = params["blocks"]
    if from_layers < 0 or to_layers < from_layers:
        raise ValueError(
            f"pad_depth cannot pad {from_layers} -> {to_layers} layers; "
            f"padding only appends identity blocks (to_layers >= from_layers >= 0)")
    if len(blocks) != from_layers:
        raise ValueError(
            f"params carry {len(blocks)} blocks but from_layers={from_layers}; "
            f"pad_depth grafts onto the block list it is given, so the counts must agree")
    padded = dict(params)
    padded["blocks"] = list(blocks)
    if to_layers == from_layers:
        return padded
    try:
        hidden = int(params["enc1"][0].shape[1])
    except (KeyError, IndexError, TypeError, AttributeError):
        if not blocks:
            raise ValueError(
                "pad_depth cannot infer the hidden width from params with no "
                "'enc1' entry and no existing blocks") from None
        hidden = int(blocks[0]["out"][0].shape[1])
    for i, block in enumerate(blocks):
        want = {"qkv": (hidden, 3 * hidden), "out": (hidden, hidden),
                "mlp1": (hidden, 2 * hidden), "mlp2": (2 * hidden, hidden)}
        for key, shape in want.items():
            if tuple(block[key][0].shape) != shape:
                raise ValueError(
                    f"block {i} '{key}' has shape {tuple(block[key][0].shape)}, "
                    f"expected {shape} at hidden={hidden}; refusing to graft "
                    f"identity blocks of a different width")
    padded["blocks"] = list(blocks) + [
        identity_block(hidden) for _ in range(to_layers - from_layers)]
    return padded


def _dense_apply(x: Array, wb: Tuple[Array, Array]) -> Array:
    w, b = wb
    return x @ w + b


def _ln(x: Array, wb: Tuple[Array, Array]) -> Array:
    g, b = wb
    centered = x - XP.mean(x, axis=-1, keepdims=True)
    var = XP.mean(XP.square(centered), axis=-1, keepdims=True)
    return centered * rsqrt(var + 1e-5) * g + b


def _attention(p: Dict[str, Any], x: Array, mask: Array,
               heads: int) -> Array:
    batch, tokens, width = x.shape
    qkv = _dense_apply(x, p["qkv"]).reshape(batch, tokens, 3, heads,
                                             width // heads)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    logits = XP.einsum("bhtd,bhsd->bhts", q, k) / XP.sqrt(
        XP.float32(width // heads))
    logits = XP.where(mask[:, None, None, :], logits, NEG)
    probs = softmax(logits, axis=-1)
    out = XP.einsum("bhts,bhsd->bhtd", probs, v)
    out = out.transpose(0, 2, 1, 3).reshape(batch, tokens, width)
    return _dense_apply(out, p["out"])


def trunk(params: Params, obs: Array, glob: Array, attn_mask: Array,
          heads: int = 4) -> Array:
    """`forward`'s trunk: the encoder, the global token and the transformer blocks.

    Returns the actor tokens [B,N,H] and the global token [B,H]. Split out because a weight-space
    edit on a head is solved from the activation that head reads, and the alternative is a second
    copy of this walk in a tool -- which would be a different network the moment this one changed.
    """
    x = relu(_dense_apply(obs, params["enc1"]))
    x = relu(_dense_apply(x, params["enc2"]))
    g = relu(_dense_apply(glob, params["glob"]))[:, None, :]
    tokens = XP.concatenate([g, x], axis=1)                 # [B, 1+N, H]
    mask = XP.concatenate(
        [XP.ones((obs.shape[0], 1), dtype=bool), attn_mask], axis=1)
    tokens = _ln(tokens, params["ln_in"])
    for block in params["blocks"]:
        h = _ln(tokens, block["ln1"])
        tokens = tokens + _attention(block, h, mask, heads)
        h = _ln(tokens, block["ln2"])
        h = relu(_dense_apply(h, block["mlp1"]))
        h = _dense_apply(h, block["mlp2"])
        tokens = tokens + h
    return tokens[:, 1:], tokens[:, 0]


def forward(params: Params, obs: Array, glob: Array,
            attn_mask: Array, heads: int = 4,
            dest_cell: bool = False) -> Dict[str, Array]:
    """obs [B,N,F], glob [B,G], attn_mask [B,N] -> logits and value [B].

    The dest-cell logits `[B,N,560]` appear only when the caller requests them
    (`dest_cell=True`) *and* the param tree carries the head; either one alone
    keeps the legacy output dict byte-identical.
    """
    hidden = params["enc1"][0].shape[1]
    actors, global_token = trunk(params, obs, glob, attn_mask, heads)
    move = _dense_apply(actors, params["move"])
    spell = _dense_apply(actors, params["spell"])
    q = _dense_apply(actors, params["t_q"])
    k = _dense_apply(actors, params["t_k"])
    att = XP.einsum("bih,bjh->bij", q, k) / XP.sqrt(
        XP.float32(hidden))
    target = att[:, :, None, :] + params["t_bias"][None, None, :, :]
    count = XP.maximum(XP.sum(attn_mask, axis=1, keepdims=True), 1.0)
    value, _ = value_readout(params, actors, global_token, attn_mask, count)
    out: Dict[str, Array] = {"move": move, "spell": spell,
                             "target": target, "value": value}
    head = dest_head(params) if dest_cell else None
    if head is not None:
        w, b = head
        if tuple(w.shape) != (hidden, DEST_CELLS) \
                or tuple(b.shape) != (DEST_CELLS,):
            raise ValueError(
                f"dest-cell head shape {(tuple(w.shape), tuple(b.shape))} does not "
                f"match ({(hidden, DEST_CELLS)}, {(DEST_CELLS,)}) (hidden, cells)")
        out["dest"] = _dense_apply(actors, head)
    return out


def value_readout(params: Params, actors: Array, global_token: Array,
                  attn_mask: Array, count: Array) -> Tuple[Array, Array]:
    """The value head's estimate and the activation its last layer reads.

    Split out of `forward` so there is one implementation of the pooling: `value2` is a linear
    read of the tensor returned here, so a weight-space edit on the value head is solvable in
    closed form from cached (activation, terminal outcome) pairs, and the tool solving it has to
    see exactly the tensor `forward` sees rather than re-deriving the mean over attended actors.
    """
    pooled = (XP.sum(XP.where(attn_mask[..., None], actors, 0.0), axis=1)
              / count)
    pooled = XP.concatenate([pooled, global_token], axis=-1)
    hidden = relu(_dense_apply(pooled, params["value1"]))
    value = XP.tanh(_dense_apply(hidden, params["value2"]))[:, 0]
    return value, hidden


def _dest_entry(table: Dict[str, Array], what: str) -> Array:
    for key in ("dest", "dest_cell"):
        if key in table:
            return table[key]
    raise ValueError(
        f"dest_cell=True but {what} has no 'dest' entry; run forward with "
        f"dest_cell=True on params carrying the dest head first")


def greedy_actions(logits: Dict[str, Array], masks: Dict[str, Array], cfg: Config,
                   dest_cell: bool = False):
    """Greedy move/spell/target per actor.

    With `dest_cell=True` the parallel dest-cell choice `[B,N]` (argmax over
    the 560 cells) joins the dict under `"dest"`; defaulting False leaves
    every existing caller byte-identical, dest logits in the dict or not.
    """
    move = XP.argmax(XP.where(masks["move"], logits["move"], NEG), axis=-1)
    spell = XP.argmax(XP.where(masks["spell"], logits["spell"], NEG), axis=-1)
    target_logits = XP.take_along_axis(logits["target"], spell[..., None, None], axis=2)[:, :, 0]
    target_mask = XP.take_along_axis(masks["target"], spell[..., None, None], axis=2)[:, :, 0]
    target = XP.argmax(XP.where(target_mask, target_logits, NEG), axis=-1)
    actions: Dict[str, Array] = {
        "move": move.astype(XP.int32), "spell": spell.astype(XP.int32),
        "target": XP.where(spell < cfg.spells, target, 0).astype(XP.int32)}
    if dest_cell:
        dest_logits = XP.where(_dest_entry(masks, "masks"),
                               _dest_entry(logits, "logits"), NEG)
        actions["dest"] = XP.argmax(dest_logits, axis=-1).astype(XP.int32)
    return actions


def factor_logp(logits: Dict[str, Array], masks: Dict[str, Array],
                actions: Dict[str, Array],
                cfg: Config, dest_cell: bool = False) -> Tuple[Array, Array]:
    """Per-actor log-probability and entropy of stored actions.

    The target distribution is conditioned on the sampled spell, matching the
    rollout. Pass has no target choice and contributes no target entropy.
    Behind `dest_cell=True` the dest-cell factor (an independent categorical
    over the 560 cells, per actor) adds its log-prob and entropy; defaulting
    False keeps the legacy move/spell/target factor byte-identical.
    """
    move_logits = XP.where(masks["move"], logits["move"], NEG)
    spell_logits = XP.where(masks["spell"], logits["spell"], NEG)
    chosen = XP.take_along_axis(
        logits["target"], actions["spell"][..., None, None], axis=2)[:, :, 0, :]
    chosen = XP.where(
        XP.take_along_axis(masks["target"], actions["spell"][..., None, None],
                            axis=2)[:, :, 0, :], chosen, NEG)

    move_lp = log_softmax(move_logits, axis=-1)
    spell_lp = log_softmax(spell_logits, axis=-1)
    target_lp = log_softmax(chosen, axis=-1)
    lp = (XP.take_along_axis(move_lp, actions["move"][..., None], -1)[..., 0]
          + XP.take_along_axis(spell_lp, actions["spell"][..., None], -1)[..., 0]
          + XP.where(actions["spell"] < cfg.spells,
                      XP.take_along_axis(target_lp,
                                          actions["target"][..., None], -1)[..., 0],
                      0.0))
    ent = (-XP.sum(XP.exp(move_lp) * move_lp, axis=-1)
           - XP.sum(XP.exp(spell_lp) * spell_lp, axis=-1)
           - XP.where(actions["spell"] < cfg.spells,
                       -XP.sum(XP.exp(target_lp) * target_lp, axis=-1), 0.0))
    if dest_cell:
        dest_logits = XP.where(_dest_entry(masks, "masks"),
                               _dest_entry(logits, "logits"), NEG)
        dest_lp = log_softmax(dest_logits, axis=-1)
        lp = lp + XP.take_along_axis(
            dest_lp, _dest_entry(actions, "actions")[..., None], -1)[..., 0]
        ent = ent - XP.sum(XP.exp(dest_lp) * dest_lp, axis=-1)
    return lp, ent
