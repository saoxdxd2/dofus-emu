"""Token policy/value network (spike §2): spell-as-token + pointer head.

Behind `train.py --token-model` (default OFF = legacy MLP path in
`model.py`, bit-identical). The trunk is a 44-token transformer
(d_model=128, 4 pre-LN blocks, 4 heads, FF 2d) over the typed tokens
from `tokens.py`: per-type projections + learned type embeddings
(5 types) + a learned class embedding row (16 classes,
`tokens.TOKEN_CLASSES`). Heads emit byte-shape-compatible outputs
with `model.forward` so `env.action_masks`, `sample_actions`,
`greedy_actions` and `factor_logp` apply unchanged:

* `move`   [B, N, 3]      -- dense read of each actor token
* `spell`  [B, N, S+1]    -- pointer: dot(actor@spell_q, own spells@spell_k)
* `target` [B, N, S+1, N] -- pointer: dot(spell@target_q, actor@target_k)
* `value`  [B]            -- `model.value_readout` pattern (masked-mean
                             actors concatenated with the global token)
* `dest`   [B, N, 560]    -- only when the param tree carries the head
                             and the caller asks (`dest_cell=True`),
                             the `model.forward` contract verbatim.

`mover_idx` [B] computes only the acting actor's head rows and
zero-pads the rest back to full [B, N, ...] -- the sequential-sliced
twin of `train._policy_logits` (trunk and value still run full-batch;
the padded rows are masked illegal downstream). The pointer spell
head is the generalization mechanism: spell slots carry sourced
mechanics features, so an unseen kit is new tokens with known
semantics and zero new parameters, and slot permutation is an
architecture symmetry rather than something training must learn
(spike REPORT §2). No checkpoint compatibility with `model.py`
trees exists or is bridged (REPORT §6.8).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from combat.encounter import tokens as token_schema
from combat.encounter.backend import (Array, XP, random, relu, rsqrt,
                                      softmax)
from combat.encounter.model import DEST_CELLS, dest_head, value_readout

Params = Dict[str, Any]
NEG = XP.float32(-1.0e9)

D_MODEL = 128
LAYERS = 4
HEADS = 4
N_CLASSES = len(token_schema.TOKEN_CLASSES)

# Stored-trajectory batch keys for the token arrays (train.prepare_batch
# flattening + make_loss reconstruction read these names).
TOK_BATCH_KEYS = ("tok_actor", "tok_spell", "tok_summon", "tok_zone",
                  "tok_global", "tok_actor_mask", "tok_spell_mask",
                  "tok_zone_mask", "tok_class_ids")


def dense(key: Array, fan_in: int, fan_out: int,
          scale: float = 2.0) -> Tuple[Array, Array]:
    w = random.normal(key, (fan_in, fan_out)) * XP.sqrt(XP.float32(scale / max(1, fan_in)))
    return w, XP.zeros((fan_out,), dtype=XP.float32)


def _ln_init(width: int) -> Tuple[Array, Array]:
    return XP.ones((width,)), XP.zeros((width,))


def init_params(key: Array, cfg=None, *, d_model: int = D_MODEL,
                layers: int = LAYERS, heads: int = HEADS,
                n_classes: int = N_CLASSES,
                dest_cell: bool = False) -> Params:
    """Fresh token-model params. `cfg` duck-typed like `model.init_params`
    (n_moves / dest_cell read when present); head widths derive from the
    token feature widths, never from the legacy obs layout."""
    if int(d_model) % int(heads):
        raise ValueError(f"d_model {d_model} must divide into {heads} heads")
    keys = iter(random.split(key, 128))
    d = int(d_model)
    p: Params = {}
    p["emb_actor"] = dense(next(keys), token_schema.FEATURE_WIDTHS["actor"], d)
    p["emb_spell"] = dense(next(keys), token_schema.FEATURE_WIDTHS["spell"], d)
    p["emb_summon"] = dense(next(keys), token_schema.FEATURE_WIDTHS["summon"], d)
    p["emb_zone"] = dense(next(keys), token_schema.FEATURE_WIDTHS["zone"], d)
    p["emb_global"] = dense(next(keys), token_schema.FEATURE_WIDTHS["global"], d)
    # Spike smoke init: small class rows, zero type rows.
    p["class_emb"] = random.normal(next(keys), (int(n_classes), d)) * XP.float32(0.1)
    p["type_emb"] = XP.zeros((5, d), dtype=XP.float32)
    p["ln_in"] = _ln_init(d)
    p["blocks"] = []
    for _ in range(int(layers)):
        p["blocks"].append({
            "ln1": _ln_init(d),
            "qkv": dense(next(keys), d, 3 * d),
            "out": dense(next(keys), d, d),
            "ln2": _ln_init(d),
            "mlp1": dense(next(keys), d, 2 * d),
            "mlp2": dense(next(keys), 2 * d, d),
        })
    p["spell_q"] = dense(next(keys), d, d)
    p["spell_k"] = dense(next(keys), d, d)
    p["target_q"] = dense(next(keys), d, d)
    p["target_k"] = dense(next(keys), d, d)
    n_moves = int(getattr(cfg, "n_moves", getattr(cfg, "moves", 3)) or 3) if cfg is not None else 3
    p["move"] = dense(next(keys), d, n_moves)
    p["value1"] = dense(next(keys), 2 * d, d)
    p["value2"] = dense(next(keys), d, 1, scale=1.0)
    # Drawn last, after every other head (the model.py dest contract).
    if bool(dest_cell) or bool(getattr(cfg, "dest_cell", False)):
        p["dest"] = dense(next(keys), d, DEST_CELLS)
    return p


def param_count(params) -> int:
    """Total scalar count of a param tree (dict/list/tuple of arrays)."""
    total = 0
    stack = [params]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        elif node is None:
            continue
        else:
            shape = getattr(node, "shape", None)
            if shape is None:
                import numpy as _np
                shape = _np.asarray(node).shape
            n = 1
            for s in shape:
                n *= int(s)
            total += n
    return int(total)


def _dense_apply(x, wb):
    w, b = wb
    return x @ w + b


def _ln(x, wb):
    g, b = wb
    centered = x - XP.mean(x, axis=-1, keepdims=True)
    var = XP.mean(XP.square(centered), axis=-1, keepdims=True)
    return centered * rsqrt(var + 1e-5) * g + b


def _attention(p, x, mask, heads):
    batch, toks, width = x.shape
    qkv = _dense_apply(x, p["qkv"]).reshape(batch, toks, 3, heads, width // heads)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    logits = XP.einsum("bhtd,bhsd->bhts", q, k) / XP.sqrt(
        XP.float32(width // heads))
    logits = XP.where(mask[:, None, None, :], logits, NEG)
    probs = softmax(logits, axis=-1)
    out = XP.einsum("bhts,bhsd->bhtd", probs, v)
    out = out.transpose(0, 2, 1, 3).reshape(batch, toks, width)
    return _dense_apply(out, p["out"])


def trunk(params: Params, toks: Dict[str, Array], heads: int = HEADS):
    """Project the typed tokens, assemble the 44-token sequence and run
    the pre-LN blocks. Returns (actors [B,N,d], global [B,d],
    spells [B,N,S+1,d])."""
    actor = XP.asarray(toks["actor"])
    batch, n_actors = actor.shape[0], actor.shape[1]
    if "spell_flat" in toks:
        spell_flat = XP.asarray(toks["spell_flat"])
    else:
        spell = XP.asarray(toks["spell"])
        spell_flat = spell.reshape(
            batch, spell.shape[1] * spell.shape[2], spell.shape[3])
    s_width = spell_flat.shape[1] // n_actors
    glob = XP.asarray(toks["global"])
    class_ids = XP.clip(XP.asarray(toks["class_ids"]).astype(XP.int32),
                        0, params["class_emb"].shape[0] - 1)
    g = (_dense_apply(glob, params["emb_global"])
         + params["class_emb"][class_ids]
         + params["type_emb"][0])
    seq = XP.concatenate([
        g[:, None, :],
        _dense_apply(actor, params["emb_actor"]) + params["type_emb"][1],
        _dense_apply(spell_flat, params["emb_spell"]) + params["type_emb"][2],
        _dense_apply(XP.asarray(toks["summon"]), params["emb_summon"]) + params["type_emb"][3],
        _dense_apply(XP.asarray(toks["zone"]), params["emb_zone"]) + params["type_emb"][4],
    ], axis=1)
    spell_mask = XP.asarray(toks["spell_mask"]).astype(bool).reshape(
        batch, spell_flat.shape[1])
    mask = XP.concatenate([
        XP.ones((batch, 1), dtype=bool),
        XP.asarray(toks["actor_mask"]).astype(bool),
        spell_mask,
        XP.ones((batch, XP.asarray(toks["summon"]).shape[1]), dtype=bool),
        XP.asarray(toks["zone_mask"]).astype(bool),
    ], axis=1)
    x = _ln(seq, params["ln_in"])
    for block in params["blocks"]:
        h = _ln(x, block["ln1"])
        x = x + _attention(block, h, mask, heads)
        h = _ln(x, block["ln2"])
        h = relu(_dense_apply(h, block["mlp1"]))
        x = x + _dense_apply(h, block["mlp2"])
    actors = x[:, 1:1 + n_actors]
    spells = x[:, 1 + n_actors:1 + n_actors + spell_flat.shape[1]].reshape(
        batch, n_actors, s_width, x.shape[-1])
    return actors, x[:, 0], spells


def forward(params: Params, toks: Dict[str, Array], *,
            heads: int = HEADS, dest_cell: bool = False,
            mover_idx: Optional[Array] = None) -> Dict[str, Array]:
    """Token dict -> {move, spell, target, value[, dest]} with the legacy
    `model.forward` shapes. `mover_idx` [B] (sequential mode) computes
    only the acting actor's head rows, zero-padded back to [B, N, ...].
    """
    actors, global_token, spells = trunk(params, toks, heads)
    batch, n_actors = actors.shape[0], actors.shape[1]
    d = actors.shape[-1]
    actor_mask = XP.asarray(toks["actor_mask"]).astype(bool)
    count = XP.maximum(XP.sum(actor_mask, axis=1, keepdims=True).astype(XP.float32), 1.0)
    value, _hidden = value_readout(params, actors, global_token, actor_mask, count)
    scale = XP.sqrt(XP.float32(d))
    head = dest_head(params) if dest_cell else None
    if head is not None:
        w, b = head
        if tuple(w.shape) != (d, DEST_CELLS) or tuple(b.shape) != (DEST_CELLS,):
            raise ValueError(
                f"dest-cell head shape {(tuple(w.shape), tuple(b.shape))} does not "
                f"match ({(d, DEST_CELLS)}, {(DEST_CELLS,)}) (hidden, cells)")

    if mover_idx is None:
        move = _dense_apply(actors, params["move"])
        sq = _dense_apply(actors, params["spell_q"])
        sk = _dense_apply(spells, params["spell_k"])
        spell_logits = XP.einsum("bih,bish->bis", sq, sk) / scale
        tq = _dense_apply(spells, params["target_q"])
        tk = _dense_apply(actors, params["target_k"])
        target = XP.einsum("bish,bjh->bisj", tq, tk) / scale
        out: Dict[str, Array] = {"move": move, "spell": spell_logits,
                                 "target": target, "value": value}
        if head is not None:
            out["dest"] = _dense_apply(actors, head)
        return out

    idx = XP.asarray(mover_idx).astype(XP.int32)
    rows = XP.arange(batch)
    act = actors[rows, idx]                       # [B, d]
    own_spells = spells[rows, idx]                # [B, S+1, d]
    move_row = _dense_apply(act, params["move"])
    sq = _dense_apply(act, params["spell_q"])
    sk = _dense_apply(own_spells, params["spell_k"])
    spell_row = XP.einsum("bh,bsh->bs", sq, sk) / scale
    tq = _dense_apply(own_spells, params["target_q"])
    tk = _dense_apply(actors, params["target_k"])
    target_row = XP.einsum("bsh,bjh->bsj", tq, tk) / scale

    def _pad(row):
        return XP.zeros((batch, n_actors) + row.shape[1:],
                        dtype=row.dtype).at[rows, idx].set(row)

    out = {"move": _pad(move_row), "spell": _pad(spell_row),
           "target": _pad(target_row), "value": value}
    if head is not None:
        out["dest"] = _pad(_dense_apply(act, head))
    return out


def tokens_from_batch(batch: Dict[str, Array]) -> Dict[str, Array]:
    """Flattened PPO batch (`tok_*` keys, leading batch axis) -> the
    token dict `forward` reads."""
    spell = batch["tok_spell"]
    return {
        "actor": batch["tok_actor"], "spell": spell,
        "spell_flat": spell.reshape(
            spell.shape[0], spell.shape[1] * spell.shape[2], spell.shape[3]),
        "summon": batch["tok_summon"], "zone": batch["tok_zone"],
        "global": batch["tok_global"],
        "actor_mask": batch["tok_actor_mask"],
        "spell_mask": batch["tok_spell_mask"],
        "zone_mask": batch["tok_zone_mask"],
        "class_ids": batch["tok_class_ids"],
    }
