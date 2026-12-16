"""Self-play PPO for the encounter environment.

Run a short CPU smoke first::

    python -m combat.encounter.train --data <encounters.npz> --samples 64 \
        --iters 20 --out models/encounter_selfplay.pkl

The same script is the Kaggle entry point. It shards the batch across every
local JAX device with ``pmap`` when more than one is visible (two T4s, or eight
TPU chips), and falls back to one device for CPU smoke tests. ``--samples`` is
the only knob that should change between a laptop smoke and a full run.

Why PPO and not model-free search: the environment is cheap, the episode is
short, and the quantity we need is a calibrated win probability, not a
leaderboard score. PPO's value head is trained on the same rollouts that
produce the policy, so the value is evaluated on the distribution the policy
actually creates.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import os
import pickle
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:  # the installed interpreter has no jax (see combat/encounter/backend.py)
    # Training itself needs jax (grad, pmap, lax.scan); the warm-start and report helpers are
    # plain numpy and have to stay importable and testable on the fallback interpreter.
    jax = None
    jnp = np

from combat.encounter import model
from combat.encounter import model2
from combat.encounter import tokens as token_builder
from combat.encounter.checkpoint import dest_cell_from_payload
from combat.encounter.env import (MECH_TABLES, RULE_KINDS, SUMMON_TABLES,
                                  Config, _dest_raw_from_abs, action_masks,
                                  initial_state, observe, sample_actions,
                                  sample_random_actions, step,
                                  terminal_reward)


def _release_host_memory() -> None:
    """Reclaim freed host RAM at attempt boundaries; never raises.

    A retry-until-beaten ladder runs many attempts in one process, and the
    salvaged kernel-v2 run leaked ~0.5-1.1GB of host RSS per attempt
    (2,086 -> 30,559MiB over 44 attempts) while the GPUs stayed healthy.
    Every `train()` call builds fresh jit/pmap closures (the rollout scan,
    eval, baseline, adam/grad steps), and JAX keys its in-RAM
    trace/executable caches partly on function identity -- so each
    attempt's compiled artifacts are dead weight once the attempt ends,
    yet the process-global caches retain them for the life of the process
    (DESIGN H1: the retained-per-attempt leak). `jax.clear_caches()` at
    the attempt boundaries (post-baseline + pre-return, once per helper
    call) drops them; the next attempt recompiles, and the entry's disk
    compilation cache absorbs most of that cost. Then `gc.collect()`
    drops unreachable cycles left by rollout/eval buffers, and glibc
    `malloc_trim(0)` returns the freed heap pages to the OS instead of
    keeping them in the arena for the next attempt to re-fault. Each step
    is guarded independently: no jax, no ctypes, no glibc, or no
    `malloc_trim` symbol is a no-op for that step only, and no step may
    raise into training.
    """
    try:
        if jax is not None:
            jax.clear_caches()
    except Exception:
        pass
    try:
        gc.collect()
    except Exception:
        pass
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (ImportError, OSError, AttributeError):
        pass


# ---------------------------------------------------------------------------
# Deterministic baseline cache (w49-opttrain)
#
# `train()` opens every attempt with a params-free heuristic-vs-heuristic
# rollout over the full corpus (`_compute_baseline_row` below). The rollout
# is deterministic (no RNG key anywhere in the baseline body), so repeated
# attempts in one ladder process recompute bit-identical metrics for
# 20-35s apiece. The cache below is in-process only (a ladder entry calls
# `train()` repeatedly in one process) and bounded to 4 entries, FIFO
# eviction (a hit does NOT refresh an entry's position).
#
# Key identity for the data file is the cheap resolved-path + size +
# mtime_ns triple, NOT a content hash: staleness risk is a corpus file
# replaced in place within the process lifetime while preserving both
# size and mtime_ns (e.g. `cp -p` of a same-size rebuild), which would
# serve the stale baseline until the process exits. The training rollouts
# themselves always read the freshly loaded tables, so only the reported
# baseline row can be stale in that pathological case; restart the
# process (or touch the file to a new mtime) to invalidate.
# ---------------------------------------------------------------------------

_BASELINE_CACHE_MAX_ENTRIES = 4
_baseline_cache: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()


def _clear_baseline_cache() -> None:
    _baseline_cache.clear()


def _file_identity(path) -> Tuple[str, Optional[int], Optional[int]]:
    """Cheap data-file identity: (resolved path, size, mtime_ns)."""
    p = Path(path)
    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = str(p)
    try:
        st = p.stat()
    except OSError:
        return (resolved, None, None)
    return (resolved, int(st.st_size), int(st.st_mtime_ns))


def _baseline_cache_key(*, data, samples, seed, opponent_arg, opponent,
                        empirical_kits, cfg, length, n_boards):
    """Everything the baseline row depends on, and nothing it does not.

    Included: data-file identity (path+size+mtime_ns, see the staleness
    note above), the --samples slice and loaded board count, the seed and
    both the requested and resolved opponent choices, the empirical-kits
    identity when the empirical opponent was requested, the full env
    `Config` (allies/enemies/spells/max_rounds/sequential/stochastic/
    dest_cell/...) and the rollout length derived from it.

    Deliberately excluded: `--blind` (the baseline rollout never observes;
    both sides are scripted), hidden/layers/`--init` (the baseline is
    params-free), devices/minibatch/epochs/lr (training-loop knobs), and
    the oversample weights (baseline covers the unsliced corpus).
    Excluding the seed/opponent would also be numerics-safe today (the
    body is deterministic heuristic-vs-heuristic), but they stay in the
    key conservatively so a future baseline change that gains an RNG or
    opponent dependence cannot silently serve cross-config rows.
    """
    kits_id = _file_identity(empirical_kits) if empirical_kits else None
    return (
        _file_identity(data),
        None if samples is None else int(samples),
        int(n_boards),
        None if seed is None else int(seed),
        str(opponent_arg),
        str(opponent),
        kits_id,
        cfg,
        int(length),
    )


def _cached_baseline_row(key, compute):
    """Return `_compute_baseline_row`'s row for `key`, caching deep copies.

    `compute` runs only on a miss. The stored entry and every returned
    row are independent deep copies, so caller mutation of a returned
    dict (or of the dict `compute` produced) can never poison the cache.
    FIFO eviction at `_BASELINE_CACHE_MAX_ENTRIES`: hits do not reorder.
    """
    if key in _baseline_cache:
        return copy.deepcopy(_baseline_cache[key])
    row = compute()
    _baseline_cache[key] = copy.deepcopy(row)
    while len(_baseline_cache) > _BASELINE_CACHE_MAX_ENTRIES:
        _baseline_cache.popitem(last=False)
    return copy.deepcopy(row)


def _resolve_eval_boards_mid(args) -> int:
    """`--eval-boards-mid` with the CLI default for hand-built namespaces."""
    raw = getattr(args, "eval_boards_mid", 256)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"--eval-boards-mid must be an integer, got {raw!r}")
    if value < 0:
        raise ValueError(
            f"--eval-boards-mid must be >= 0 (0 = legacy full-corpus "
            f"mid evals), got {value}")
    return value


def _parser_bool(text):
    """argparse `type=` for `--eval-greedy[=BOOL]`: true/false spellings.

    `BooleanOptionalAction` rejects an explicit `--eval-greedy=False`
    (its documented off-switch is `--no-eval-greedy`), but ladder argv
    and operator docs spell the off form with `=False`; accept both.
    """
    v = str(text).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def _resolve_eval_greedy(args) -> bool:
    """`--eval-greedy` with the CLI default (True) for hand-built namespaces."""
    raw = getattr(args, "eval_greedy", True)
    if raw is None or isinstance(raw, bool):
        return True if raw is None else raw
    if isinstance(raw, str):
        return _parser_bool(raw)
    return bool(raw)


def _eval_plan(it, iters, eval_every, eval_boards_mid, n_boards):
    """(is_eval, is_full, n_eval_boards) for iteration `it`.

    Intermediate evals (`it % eval_every == 0` and `it < iters`) run on
    the first `eval_boards_mid` boards when that is > 0 and smaller than
    the corpus; a subset covering the whole corpus is a full eval. The
    final iteration always evaluates the full corpus, whatever
    `eval_every` says, and `eval_boards_mid == 0` restores the legacy
    full-corpus eval at every eval point.
    """
    n_boards = int(n_boards)
    if eval_every is None or int(eval_every) <= 0:
        is_eval = it == iters
    else:
        is_eval = (it % int(eval_every) == 0) or it == iters
    if not is_eval:
        return (False, False, 0)
    if it == iters:
        return (True, True, n_boards)
    mid = int(eval_boards_mid or 0)
    if mid <= 0:
        return (True, True, n_boards)
    n_eval = min(mid, n_boards)
    return (True, n_eval >= n_boards, n_eval)


def _heuristic_actions(state, tables, cfg, masks=None, precomputed=None):
    """The scripted opponent, imported where it is used.

    `heuristic.py` imports jax at module scope; importing it here keeps this module (and the
    warm-start/report helpers in it) loadable on the numpy-only interpreter, without which the
    pad contract cannot even be tested on the machine that ships it.

    `masks`/`precomputed` are the rollout's already-computed policy masks and
    the per-tables corpus-constant bundle (see
    `heuristic.precompute_tables`); passing them avoids recomputing
    `action_masks` and `_buff_info` inside the heuristic on every micro-step.
    Both default to None, which keeps the old recompute-everything behaviour.
    """
    from combat.encounter.heuristic import heuristic_actions
    return heuristic_actions(state, tables, cfg,
                             precomputed=precomputed, masks=masks)


def _heuristic_precompute(tables):
    """`heuristic.precompute_tables(tables)`, lazily imported like the above."""
    from combat.encounter.heuristic import precompute_tables
    return precompute_tables(tables)


def _empirical_actions(state, tables, cfg, key, kits_mat,
                       deterministic: bool = False):
    """Per-monster empirical opponent actions, imported where it is used.

    Lazily imported for the same reason as `_heuristic_actions` above:
    `opponent_empirical.py` imports jax at module scope, and this module has
    to stay loadable on the numpy-only interpreter.

    Called batched, directly on the full [B, N] state: `empirical_actions`'
    fallback target is now `where(tm[B,N,N], 0.0, -1.0)`, so the scalar
    broadcasts at any batch size. The per-actor `emp_has_kit` blend stays
    outside, in `_opponent_actions`.
    """
    from combat.encounter.opponent_empirical import empirical_actions
    return empirical_actions(state, tables, cfg, key, kits_mat,
                             deterministic=deterministic)


def _load_empirical_kits(path):
    """`opponent_empirical.load_empirical(path)`, lazily imported like the above."""
    from combat.encounter.opponent_empirical import load_empirical
    return load_empirical(path)


def _policy_logits(params, obs, glob, amask, state, cfg):
    """`model.forward` with the action heads sliced to the acting actor.

    Sequential mode only (`cfg.sequential_casts` with a `turn_pos` in state):
    the trunk (encoder + transformer) and the value readout still run over
    every actor token because the acting token's representation and the
    per-board value pool over the full cast -- slicing those would change
    the numbers. What is sliced is the per-token heads (`move`/`spell`/
    `t_q`/`t_k` dense applies and the target attention row), which are
    independent per actor: only the `turn_pos` row is computed, then
    zero-padded back to [B,N,...] so downstream sampling keeps its exact
    full-batch shapes (and therefore its RNG draws); the padded rows are
    masked illegal and discarded by `env.step`'s sequential gather. In
    team-step mode several actors act per board, so there is no single row
    to slice and this is plain `model.forward`.

    The head arithmetic mirrors `model.forward` (same dense applies, same
    `t_bias`, same `value_readout`); keep the two in sync if the heads change.
    """
    if not (getattr(cfg, "sequential_casts", False) and "turn_pos" in state):
        return model.forward(
            params, obs, glob, amask,
            dest_cell=bool(getattr(cfg, "dest_cell", False)))
    actors, glob_token = model.trunk(params, obs, glob, amask)
    hidden = params["enc1"][0].shape[1]
    count = jnp.maximum(jnp.sum(amask, axis=1, keepdims=True), 1.0)
    value, _hidden = model.value_readout(params, actors, glob_token,
                                         amask, count)
    idx = state["turn_pos"]                                   # [B]
    rows = jnp.arange(obs.shape[0])
    act = actors[rows, idx]                                   # [B,H]
    move_w, move_b = params["move"]
    spell_w, spell_b = params["spell"]
    tq_w, tq_b = params["t_q"]
    tk_w, tk_b = params["t_k"]
    move_row = act @ move_w + move_b                          # [B,M]
    spell_row = act @ spell_w + spell_b                       # [B,S+1]
    q_row = act @ tq_w + tq_b                                 # [B,H]
    k_all = actors @ tk_w + tk_b                              # [B,N,H] context
    att_row = jnp.einsum("bh,bjh->bj", q_row, k_all) / jnp.sqrt(
        jnp.float32(hidden))                                  # [B,N]
    target_row = att_row[:, None, :] + params["t_bias"][None, :, :]
    batch, n_actors = obs.shape[0], obs.shape[1]
    move = jnp.zeros((batch, n_actors, move_row.shape[-1]),
                     dtype=move_row.dtype).at[rows, idx].set(move_row)
    spell = jnp.zeros((batch, n_actors, spell_row.shape[-1]),
                      dtype=spell_row.dtype).at[rows, idx].set(spell_row)
    target = jnp.zeros((batch, n_actors) + target_row.shape[1:],
                       dtype=target_row.dtype).at[rows, idx].set(target_row)
    out = {"move": move, "spell": spell, "target": target, "value": value}
    _dest_head = model.dest_head(params) \
        if bool(getattr(cfg, "dest_cell", False)) else None
    if _dest_head is not None:
        # S5 dest row (seq-sliced twin of the plain forward): only the
        # acting token's dest logits are computed, zero-padded back to
        # [B, N, 560] like the other heads; non-acting rows are masked
        # illegal downstream, exactly as move/spell padding is.
        _dw, _db = _dest_head
        dest_row = act @ _dw + _db                                # [B, 560]
        out["dest"] = jnp.zeros(
            (batch, n_actors, dest_row.shape[-1]),
            dtype=dest_row.dtype).at[rows, idx].set(dest_row)
    return out


def _token_policy_logits(params, toks, state, cfg):
    """`model2.forward` on live tokens, sequential-sliced like
    `_policy_logits`: with a `turn_pos` the acting actor's head rows
    only (zero-padded back to full shapes inside `model2.forward`),
    else the full-batch heads. Head shapes are the legacy contract,
    so masks/sampling downstream are unchanged."""
    mover = state["turn_pos"] if (
        getattr(cfg, "sequential_casts", False) and "turn_pos" in state) else None
    return model2.forward(
        params, toks,
        dest_cell=bool(getattr(cfg, "dest_cell", False)), mover_idx=mover)


def _observe_shapes(state, tables, cfg):
    """`(obs_shape, glob_shape, amask_shape)` `observe` would emit for
    this state/tables/cfg -- shape metadata only, no tensor computed.

    Mirrors `env.observe`'s presence-gated widths exactly (w52-perf):
    actor block 7 + power feats (1 scalar, or `power.shape[2]` for a
    per-element vector board) + 5 resists, + `len(RULE_KINDS)+2` on a
    rule board; spell block 9, +5 with the full mech table set, +3
    with the full summon table set, times the corpus spell axis;
    +5 own-cell block iff the state carries the `cell_obs` marker.
    Global vector 9, +4 pool block iff `pool_hp` in state, +4 rule
    block on a rule board. `blind` zeroes values, never widths, so it
    does not enter. Pinned against live `observe` shapes in
    `test_w52_perf.py` so env width changes fail loudly here."""
    batch, n = state["team"].shape
    power_w = int(state["power"].shape[2]) if state["power"].ndim == 3 else 1
    base = 7 + power_w + 5
    has_rules = "rule_kind" in state
    if has_rules:
        base += len(RULE_KINDS) + 2
    f_dim = 9
    if all(key in tables for key in MECH_TABLES):
        f_dim += 5
    if all(key in tables for key in SUMMON_TABLES):
        f_dim += 3
    obs_w = base + int(tables["spell_ap"].shape[2]) * f_dim
    if "cell_obs" in state:
        obs_w += 5
    glob_w = 9 + (4 if "pool_hp" in state else 0) + (4 if has_rules else 0)
    return (batch, n, obs_w), (batch, glob_w), tuple(state["alive"].shape)


def _zero_observe(state, tables, cfg):
    """Zero `observe` twin at the live shapes (`_observe_shapes`).

    Token-mode rollouts store this in place of the real legacy
    observation: the token loss recomputes policy/value from `tok_*`
    only (`make_loss` -> `model2.tokens_from_batch`), so the legacy
    obs/glob/amask values are dead in token mode -- but their shapes
    are load-bearing downstream (`prepare_batch` flattening and the
    train loop's `batch["obs"].shape[0]` row counts), which is why
    the placeholder keeps the exact widths instead of shrinking."""
    obs_shape, glob_shape, amask_shape = _observe_shapes(state, tables, cfg)
    return (jnp.zeros(obs_shape, dtype=jnp.float32),
            jnp.zeros(glob_shape, dtype=jnp.float32),
            jnp.zeros(amask_shape, dtype=bool))


def _inject_token_static_tables(tables, spec, data_path):
    """Host-side token statics for one corpus, injected into `tables`
    (the `emp_has_kit` pattern; every array leads with the board axis,
    so oversample resampling, device sharding and mid-eval slicing
    carry them with their boards):

    * `token_kg_enemy`/`token_kg_summoner`/`token_kg_cov` [B, N, S] --
      kill-gate derivation from spells.jsonl effect-141 rows
      (`tokens.killgate_arrays`); when the jsonl is unavailable (e.g.
      the Kaggle bundle, which stages no game_graph file) the gated
      pack columns `spell_kill_enemy`/`spell_kill_summoner` are the
      fallback, and with neither the arrays are zeros with coverage
      0 (never a crash, never read as evidence).
    * `token_actor_boss` [B, N] from spec `boss`; 
      `token_actor_monster_present` [B, N] is the `monster_id>0` bit
      (the id value itself is never injected as a feature).
    * `token_class_ids` [B] from the pack `_classes` column sliced by
      the same tail-start `load_encounters(samples)` used, canonical
      `tokens.CLASS_VOCAB` (unknown/absent -> 0).
    * `token_max_summons` [B, N] from pack `max_summons` when present.
    * `token_is_boss_pack` [B] from pack `boss_pack` (scalar or
      per-row) else any spec boss flag.
    """
    spell_ids = (np.asarray(tables["spell_ids"]) if "spell_ids" in tables
                 else np.zeros(tuple(spec["hp"].shape)
                               + (int(np.asarray(tables["spell_ap"]).shape[2]),),
                               dtype=np.int32))
    spells_index = None
    try:
        spells_index = token_builder.load_spells_index()
    except (OSError, ValueError, KeyError) as exc:
        print(f"[token-model] spells.jsonl unavailable ({exc}); "
              "kill-gate falls back to gated pack columns / zeros")
    kg_enemy, kg_summoner, kg_cov = token_builder.killgate_arrays(
        spell_ids, spells_index=spells_index,
        gated_enemy=(np.asarray(tables["spell_kill_enemy"])
                     if "spell_kill_enemy" in tables else None),
        gated_summoner=(np.asarray(tables["spell_kill_summoner"])
                        if "spell_kill_summoner" in tables else None))
    tables["token_kg_enemy"] = jnp.asarray(kg_enemy)
    tables["token_kg_summoner"] = jnp.asarray(kg_summoner)
    tables["token_kg_cov"] = jnp.asarray(kg_cov)
    if "boss" in spec:
        tables["token_actor_boss"] = jnp.asarray(
            np.asarray(spec["boss"], dtype=np.float32))
    if "monster_id" in spec:
        tables["token_actor_monster_present"] = jnp.asarray(
            (np.asarray(spec["monster_id"]) > 0).astype(np.float32))
    n_boards = int(np.asarray(spec["hp"]).shape[0])
    class_ids = np.zeros(n_boards, dtype=np.int32)
    is_boss_pack = None
    try:
        with np.load(data_path) as z:
            n_full = int(z["hp"].shape[0])
            start = max(0, n_full - n_boards)
            if "_classes" in z.files:
                raw = [str(c) for c in z["_classes"][start:start + n_boards]]
                class_ids = np.array(
                    [token_builder.CLASS_VOCAB.get(c.strip().lower(), 0)
                     for c in raw], dtype=np.int32)
            if "max_summons" in z.files:
                tables["token_max_summons"] = jnp.asarray(
                    z["max_summons"][start:start + n_boards].astype(np.float32))
            if "boss_pack" in z.files:
                bp = np.asarray(z["boss_pack"])
                if bp.size == 1:
                    is_boss_pack = np.full(
                        n_boards, float(bp.reshape(-1)[0]), np.float32)
                elif bp.size == n_full:
                    is_boss_pack = bp[start:start + n_boards].astype(np.float32)
    except Exception as exc:  # unreadable pack: statics stay at defaults
        print(f"[token-model] pack statics unavailable ({exc}); "
              "class/max_summons/boss_pack default to zeros")
    if is_boss_pack is None:
        if "boss" in spec:
            is_boss_pack = np.any(
                np.asarray(spec["boss"]), axis=1).astype(np.float32)
        else:
            is_boss_pack = np.zeros(n_boards, dtype=np.float32)
    tables["token_class_ids"] = jnp.asarray(class_ids)
    tables["token_is_boss_pack"] = jnp.asarray(is_boss_pack)
    valid = spell_ids > 0
    cov_frac = float(kg_cov[valid].mean()) if bool(valid.any()) else 0.0
    print(json.dumps({"token_model": True, "kg_coverage": cov_frac,
                      "class_ids": sorted({int(c) for c in class_ids})},
                     sort_keys=True))
    return tables


def _ensure_dest_head(params, cfg, seed: int):
    """Default-fill the dest head on a pre-S5 (legacy) param tree.

    Behind `cfg.dest_cell`, a resumed legacy checkpoint has no `dest`
    entry: graft a fresh head from a DEDICATED key (never the training
    stream, so the run's RNG sequence is unchanged) and leave every
    legacy array untouched. No-op when the flag is off or the head is
    already present. `model.init_params` draws the head itself on a
    fresh run, so this only fires on warmstart resumes."""
    if not bool(getattr(cfg, "dest_cell", False)):
        return params
    if model.dest_head(params) is not None:
        return params
    hidden = int(params["enc1"][0].shape[1])
    graft = model.dense(jax.random.PRNGKey(int(seed) + 777), hidden,
                        model.DEST_CELLS)
    return {**params, "dest": graft}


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

TABLE_KEYS = ("spell_ap", "spell_rmin", "spell_rmax", "spell_damage",
              "spell_heal", "spell_element", "spell_ally")
SPEC_KEYS = ("hp", "max_hp", "ap_max", "mp_max", "power", "res", "dist",
             "initiative", "alive", "first_team", "level", "monster_id",
             "boss", "group",
             # Boss-rule columns (notes/boss_rules_contract.md). Optional: a corpus without
             # them passes nothing through, exactly as before.
             "rule_kind", "rule_p1", "rule_p2", "rule_p3",
             # Grid columns (destcell prerequisite slice a). Optional like the
             # rule columns: a pack that carries actor cell/arena threads them
             # into spec for later grid threading; packs without them load
             # exactly as before.
             "cell", "arena_id",
             # Tackle columns (w49-tackleadmit; emitted by BD/GE regime
             # packs, w49-tackleemit). Optional like the rule/grid columns:
             # `initial_state` presence-gates env tackle on BOTH keys, so a
             # pack carrying them activates tackle in training/eval while a
             # pack without them (legacy, FightAdapter live boards) loads
             # exactly as before -- gate stays OFF, no invented zeros.
             "tackle_block", "tackle_evade")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT = REPO_ROOT / "models" / "encounter_selfplay.pkl"
DEFAULT_EMPIRICAL_KITS = (REPO_ROOT / "data" / "game_graph"
                          / "enemy_kits_empirical.json")


def table_keys(data) -> Tuple[str, ...]:
    """Every spell table a corpus carries, base columns first.

    The mechanic columns must not be a flag to turn on. A caller that iterated the fixed
    `TABLE_KEYS` silently dropped them, so `--data encounters_boss_mech_*` trained a policy that
    could neither see a pushback nor be hurt by one -- a corpus and a fight disagreeing in code
    that looks correct. Deriving the list from the file means a future column cannot be lost the
    same way.
    """
    names = list(getattr(data, "files", None)) if hasattr(data, "files") else list(data)
    extra = tuple(k for k in names
                  if k.startswith("spell_") and k not in TABLE_KEYS)
    missing = [k for k in TABLE_KEYS if k not in names]
    if missing:
        raise KeyError("corpus has no %s; a table set that is not the shipped seven is a "
                      "different observation and must not be trained on half-quietly"
                      % ", ".join(missing))
    return TABLE_KEYS + extra


def load_encounters(path: Path, samples: Optional[int] = None
                    ) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    data = np.load(path)
    n = int(data["hp"].shape[0])
    take = n if samples is None else min(int(samples), n)
    start = 0 if take == n else max(0, n - take)
    tables = {k: jnp.asarray(data[k][start:start + take]) for k in table_keys(data)}
    spec = {k: jnp.asarray(data[k][start:start + take])
            for k in SPEC_KEYS if k in data}
    return tables, spec


def _emp_has_kit(monster_ids, kits_mat, spell_ids=None) -> np.ndarray:
    """Host-side per-actor empirical-kit presence, shape of `monster_ids`.

    True only where the actor is a real monster (`monster_id > 0`), its id is
    inside the kits matrix, and that monster's kit row carries probability
    mass. Player slots (id 0), unknown ids and zero rows are all False, which
    is what routes those actors to the heuristic opponent in the empirical
    blend -- an unknown monster must fall back, never crash the gather.

    When `spell_ids` (the same `[..., S]` table `empirical_actions` gathers
    by) is given, row mass alone is not enough: at least one spell offered to
    that actor must carry kit mass for its monster. A kit row disjoint from
    the offered spells (Hell Mina 4318: kit 7488-7498 vs corpus 9253/9255/
    9279) would otherwise make every offered spell `log(1e-9)` lose to the
    pass logit, degenerating to a pass-only opponent instead of the
    heuristic fallback. `train()` precomputes this once at kits-load, so the
    overlap gather here is `[..., S]` once per run, never per step.
    Without `spell_ids` the legacy row-mass semantics apply unchanged.

    A device-resident (jax array) kits matrix -- the `train()` load path,
    `load_empirical` returns device arrays -- takes the gather on device
    and transfers only the small bool result to the host: `np.asarray`
    on the whole dense [monster, spell] matrix would copy it host-side
    (~282MiB at production shape) on every boss attempt just to compute
    a `[..., ]` mask (DESIGN H3). Same semantics as the numpy path below;
    the matrix's values and dtype are untouched either way.
    """
    if jax is not None and isinstance(kits_mat, jax.Array):
        mids_d = jnp.asarray(monster_ids)
        if kits_mat.ndim != 2 or kits_mat.shape[0] == 0 or kits_mat.shape[1] == 0:
            return np.zeros(mids_d.shape, dtype=bool)
        in_range_d = (mids_d > 0) & (mids_d < kits_mat.shape[0])
        clipped_d = jnp.clip(mids_d, 0, kits_mat.shape[0] - 1)
        if spell_ids is None:
            row_has_d = jnp.sum(kits_mat, axis=1) > 0
            return np.asarray(in_range_d & row_has_d[clipped_d], dtype=bool)
        sids_d = jnp.asarray(spell_ids)
        if sids_d.ndim != mids_d.ndim + 1 or sids_d.shape[:-1] != mids_d.shape:
            return np.zeros(mids_d.shape, dtype=bool)
        in_cols_d = (sids_d >= 0) & (sids_d < kits_mat.shape[1])
        clipped_sids_d = jnp.clip(sids_d, 0, kits_mat.shape[1] - 1)
        overlap_d = (kits_mat[clipped_d[..., None], clipped_sids_d] > 0) & in_cols_d
        return np.asarray(in_range_d & jnp.any(overlap_d, axis=-1), dtype=bool)
    mids = np.asarray(monster_ids)
    rows = np.asarray(kits_mat)
    if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] == 0:
        return np.zeros(mids.shape, dtype=bool)
    in_range = (mids > 0) & (mids < rows.shape[0])
    clipped = np.clip(mids, 0, rows.shape[0] - 1)
    if spell_ids is None:
        row_has = rows.sum(axis=1) > 0
        return in_range & row_has[clipped]
    sids = np.asarray(spell_ids)
    if sids.ndim != mids.ndim + 1 or sids.shape[:-1] != mids.shape:
        return np.zeros(mids.shape, dtype=bool)
    in_cols = (sids >= 0) & (sids < rows.shape[1])
    clipped_sids = np.clip(sids, 0, rows.shape[1] - 1)
    overlap = (rows[clipped[..., None], clipped_sids] > 0) & in_cols
    return in_range & overlap.any(axis=-1)


STOCHASTIC_TABLES = ("spell_dmg_min", "spell_dmg_max")


def require_stochastic_tables(tables, cfg: Config, source: str = "corpus") -> None:
    """Refuse dice damage on a corpus that cannot roll dice.

    `env.step` gates the stochastic branch on `"spell_dmg_min" in tables` and
    otherwise falls through to the EV damage column, so requesting
    `--stochastic-damage` against a pre-dice corpus (build_dataset output
    without spell_dmg_min/max) trained EV damage while every artifact said
    dice. Fail here, at the training entry, naming the missing columns.
    """
    if not getattr(cfg, "stochastic_damage", False):
        return
    missing = [k for k in STOCHASTIC_TABLES if k not in tables]
    if missing:
        raise ValueError(
            f"stochastic_damage requested but {source} lacks {', '.join(missing)}; "
            "env.step would silently fall back to EV damage (spell_damage) for every "
            "cast. Rebuild the corpus with dice tables (spell_dmg_min/spell_dmg_max, "
            "e.g. a generated *_dice pack) or drop --stochastic-damage")


def _win_rate(mask: np.ndarray, winner: np.ndarray) -> Optional[float]:
    return float((winner[mask] == 0).mean()) if bool(mask.any()) else None


def _segment_win_rates(seg_winner, seg_end, board_mask=None):
    """Unified-collector segment win/loss rates (player, enemy, draw).

    Flag-on replacement for the legacy `traj["winner"]` reads in the
    training row: `_stamp_final` stamps the post-scan carry, which
    after a `seg_end` reset is the fresh tray -- so flag-on win rates
    must come from the per-segment `seg_winner` stamps on `seg_end`
    rows instead. Each finished segment counts once (a board with
    three finished episodes weights three times, unlike the legacy
    one-winner-per-board denominator). `seg_winner`/`seg_end` are
    `[T, B]` single-device or `[D, T, B]` pmap; `board_mask` selects
    boards on the flattened board axis (`[B]`, resp. `[D*B]` in
    device-major order -- the same order the legacy
    `rollout_*_np` arrays and a reshaped pmap `winner` use), so
    subgroup rates keep the `_win_rate(mask, ...)` shape. Returns
    `(None, None, None)` when the selection finished no segment,
    mirroring `_win_rate` on an empty mask.
    """
    return _segment_win_rates_np(
        np.asarray(seg_winner), np.asarray(seg_end), board_mask)


def _segment_win_rates_np(sw, se, board_mask=None):
    """Numpy core of `_segment_win_rates` for host-resident stamps.

    The train loop transfers `seg_winner`/`seg_end` once per iteration
    and scores the overall + subgroup rates from the same numpy arrays
    (w52-perf: previously every subgroup call re-transferred both
    arrays). Same arithmetic on the same values -- bit-identical."""
    if sw.ndim == 3:  # pmap [D, T, B] -> boards [D*B, T]
        sw_b = np.transpose(sw, (0, 2, 1)).reshape(-1, sw.shape[1])
        se_b = np.transpose(se, (0, 2, 1)).reshape(-1, se.shape[1])
    elif sw.ndim == 2:  # single-device [T, B] -> boards [B, T]
        sw_b = sw.T
        se_b = se.T
    else:
        raise ValueError(
            f"_segment_win_rates: seg_winner must be [T, B] or "
            f"[D, T, B], got shape {tuple(sw.shape)}")
    if board_mask is not None:
        mask = np.asarray(board_mask).reshape(-1)
        if mask.shape[0] != sw_b.shape[0]:
            raise ValueError(
                f"_segment_win_rates: board_mask length {mask.shape[0]} "
                f"does not match {sw_b.shape[0]} rollout boards")
        sw_b = sw_b[mask]
        se_b = se_b[mask]
    winners = sw_b[se_b]
    if winners.size == 0:
        return (None, None, None)
    return (float((winners == 0).mean()), float((winners == 1).mean()),
            float((winners == 2).mean()))


def _per_mob_win_rates(monster_ids: np.ndarray, allies: int,
                       winner: np.ndarray) -> Dict[str, Any]:
    """Per-monster win gate for the stat-ladder curriculum.

    A mob counts as beaten when the policy won at least one board containing
    it ("win one match against every mob, then nerf"). Boards containing
    several mobs count toward each of them.
    """
    out: Dict[str, Any] = {}
    if monster_ids.size == 0:
        return out
    enemy_ids = monster_ids[:, allies:]
    for mid in np.unique(enemy_ids):
        if int(mid) <= 0:
            continue
        boards = np.any(enemy_ids == mid, axis=1)
        n = int(boards.sum())
        if not n:
            continue
        wins = int((winner[boards] == 0).sum())
        losses = int((winner[boards] == 1).sum())
        # A stall is not a loss. On the max-tier corpus 56% of boards hit the round cap with
        # the boss at 9% HP, and reporting those as "not beaten" hid the difference between a
        # policy that cannot win and a fight that cannot end. The gate still requires a win;
        # these two numbers say *why* a mob is unbeaten.
        undecided = n - wins - losses
        out[str(int(mid))] = {"boards": n, "wins": wins, "losses": losses,
                              "undecided": undecided,
                              "win_rate": wins / n, "beaten": wins > 0}
    return out


def _unbeaten_ids(per_mob) -> list:
    """Sorted enemy ids with no win in `per_mob` (ladder-budget v2 log).

    `per_mob` maps str(mid) -> {beaten, win_rate, ...} as written by
    `_per_mob_win_rates`; anything not explicitly beaten counts unbeaten.
    """
    ids = []
    for mid, m in (per_mob or {}).items():
        if isinstance(m, dict) and not m.get("beaten"):
            try:
                ids.append(int(mid))
            except (TypeError, ValueError):
                continue
    return sorted(ids)


def _resolve_oversample_unbeaten_weight(args) -> float:
    """Effective unbeaten-mob weight cap for one `train()` attempt.

    Precedence: explicit `--oversample-unbeaten-weight`, then the legacy
    explicit `--oversample-max-w` (> 0; the ladder entry passes it from
    its baked `LADDER_OVERSAMPLE_MAX_W`/env), then
    `DOFUS_OVERSAMPLE_MAX_W`, then the 12.0 default. Both CLI args use a
    None/0 sentinel default (rather than a literal 12.0) so an explicit
    pass is distinguishable from the default; `_board_weights` then
    hard-caps the result to [1, 12].
    """
    def _positive(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if f > 0 else None

    explicit = _positive(getattr(args, "oversample_unbeaten_weight", None))
    if explicit is not None:
        return explicit
    legacy = _positive(getattr(args, "oversample_max_w", 0) or 0)
    if legacy is not None:
        return legacy
    env = _positive(os.environ.get("DOFUS_OVERSAMPLE_MAX_W"))
    if env is not None:
        return env
    return 12.0


def _board_weights(monster_np, allies, per_mob, max_w=12.0):
    """Per-board oversampling weights from a prior attempt's `per_mob`.

    Ladder-budget v2 (DESIGN §5), strengthened (w49-stubbornfix2): an
    unbeaten mob weighs `max_w` (12.0 by default, hard-capped [1, 12]),
    a beaten-but-fragile mob (win_rate < 0.5) weighs 2.0, everything else
    floors at 1.0. A board's weight is the max over its enemy mobs. If
    boosted boards (weight > 1) would take more than 30% of total weight
    mass, the excess is scaled down tier-first: fragile boards scale
    toward the floor first and the unbeaten tier keeps its full weight
    whenever unbeaten mass plus fragile-at-floor fits the 30% target.
    Unbeaten boards scale (proportionally, excess-only, weight never
    below the 1.0 floor) only when they must to reach exactly 30% --
    the old uniform scaling collapsed every boost to the floor once
    boosted boards alone exceeded the target mass. When every board is
    boosted, or boosted boards alone already exceed 30% at floor weight,
    no scaling can reach 30% and the honest share is reported.
    Returns (weights float64[N], stats dict).
    """
    monster_np = np.asarray(monster_np)
    n = int(monster_np.shape[0]) if monster_np.ndim >= 1 else 0
    weights = np.ones(n, dtype=np.float64)
    stats = {"n_boards": n, "n_boosted_boards": 0, "weight_max": 1.0,
             "boosted_mass_share": 0.0, "unbeaten_mobs": 0}
    if n == 0 or not per_mob:
        return weights, stats
    try:
        cap = float(max_w)
    except (TypeError, ValueError):
        cap = 12.0
    if not cap > 0:
        cap = 12.0
    cap = min(12.0, max(1.0, cap))
    mob_w: Dict[int, float] = {}
    unbeaten_mobs = 0
    for mid, m in per_mob.items():
        try:
            mid_i = int(mid)
        except (TypeError, ValueError):
            continue
        if not isinstance(m, dict):
            continue
        if not m.get("beaten"):
            mob_w[mid_i] = cap
            unbeaten_mobs += 1
        else:
            wr = m.get("win_rate")
            if wr is not None and float(wr) < 0.5:
                mob_w[mid_i] = min(2.0, cap)
            else:
                mob_w[mid_i] = 1.0
    stats["unbeaten_mobs"] = unbeaten_mobs
    if monster_np.ndim == 2:
        enemy = monster_np[:, int(allies):]
    else:
        enemy = monster_np.reshape(n, -1)
    for i in range(n):
        w = 1.0
        for mid in enemy[i]:
            mid_i = int(mid)
            if mid_i > 0:
                w = max(w, mob_w.get(mid_i, 1.0))
        weights[i] = w
    boosted = weights > 1.0
    if bool(boosted.any()):
        floor_boards = int((~boosted).sum())
        total = float(weights.sum())
        share = float(weights[boosted].sum()) / total if total > 0 else 0.0
        if share > 0.30 and floor_boards > 0:
            target = 0.30 / 0.70 * floor_boards
            # Tier by pre-scaling weight: unbeaten boards sit at the cap
            # (a fragile board also lands there when cap <= 2, which correctly
            # makes it unbeaten-tier: there is no cheaper tier to sacrifice).
            unbeaten_mask = boosted & (weights >= cap)
            fragile_mask = boosted & ~unbeaten_mask
            if bool(fragile_mask.any()):
                n_fragile = int(fragile_mask.sum())
                unbeaten_mass = float(weights[unbeaten_mask].sum())
                fragile_target = target - unbeaten_mass
                if fragile_target >= n_fragile:
                    excess_f = float((weights[fragile_mask] - 1.0).sum())
                    if excess_f > 0:
                        s_f = (fragile_target - n_fragile) / excess_f
                        s_f = min(1.0, max(0.0, s_f))
                        weights[fragile_mask] = (
                            1.0 + s_f * (weights[fragile_mask] - 1.0))
                else:
                    weights[fragile_mask] = 1.0
            # Unbeaten tier scales only if the post-fragile mass still
            # busts the target; excess-only scaling keeps every weight
            # >= 1.0 (never 0). When even unbeaten-at-floor busts the
            # target the share stays honestly above 30% (log above).
            if (bool(unbeaten_mask.any())
                    and float(weights[boosted].sum()) > target):
                n_unbeaten = int(unbeaten_mask.sum())
                fragile_mass = float(weights[fragile_mask].sum())
                unbeaten_target = target - fragile_mass
                excess_u = float((weights[unbeaten_mask] - 1.0).sum())
                if excess_u > 0:
                    s_u = (unbeaten_target - n_unbeaten) / excess_u
                    s_u = min(1.0, max(0.0, s_u))
                    weights[unbeaten_mask] = (
                        1.0 + s_u * (weights[unbeaten_mask] - 1.0))
    boosted = weights > 1.0
    total = float(weights.sum())
    stats["n_boosted_boards"] = int(boosted.sum())
    stats["weight_max"] = float(weights.max()) if n else 1.0
    stats["boosted_mass_share"] = (
        float(weights[boosted].sum()) / total if total > 0 and bool(boosted.any()) else 0.0)
    return weights, stats


def _resample_indices(weights, size, seed):
    """With-replacement board indices, deterministic per `seed`.

    A dedicated numpy Generator: resampling never advances the jax PRNG
    stream (`--seed`) the training loop splits, so given the same weights
    and oversample seed the training corpus is identical run to run, and
    uniform (no weights file) keeps the legacy loop bit-for-bit.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size == 0:
        raise ValueError("_resample_indices: empty weights")
    if int(size) < 0:
        raise ValueError("_resample_indices: negative size")
    total = float(w.sum())
    if not total > 0:
        raise ValueError("_resample_indices: weights carry no mass")
    rng = np.random.default_rng(int(seed))
    return rng.choice(w.size, size=int(size), replace=True, p=w / total)


def _load_mob_weights(path):
    """`per_mob` dict from a ladder oversample file, or None if unusable.

    Accepts the bare per_mob mapping the entry writes and a
    {"per_mob": {...}} wrapper. Missing/corrupt/empty never raises here:
    the caller logs and falls back to the uniform corpus (DESIGN §5).
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(raw, dict) and isinstance(raw.get("per_mob"), dict):
        raw = raw["per_mob"]
    if not isinstance(raw, dict) or not raw:
        return None
    return raw


def _per_rule_win_rates(rule_kind: Optional[np.ndarray], allies: int,
                        winner: np.ndarray) -> Dict[str, Any]:
    """Per-boss-rule win rates, keyed by rule kind name, for `--report-json`.

    Same denominator rule as `_per_mob_win_rates`: a board counts once per distinct kind its
    *enemy* slots carry, and several kinds on one board count toward each. The names come from
    `env.RULE_KINDS` -- the code that writes the column owns the vocabulary, so a new kind is
    one entry there and nothing here. A corpus without the column returns `{}` and the caller
    omits the section, leaving every pre-boss report byte-identical.
    """
    out: Dict[str, Any] = {}
    if rule_kind is None or rule_kind.size == 0:
        return out
    from combat.encounter.env import RULE_KINDS
    enemy_kinds = np.asarray(rule_kind)[:, allies:]
    for kind in np.unique(enemy_kinds):
        k = int(kind)
        if k < 0:
            continue
        if k >= len(RULE_KINDS):
            raise ValueError(f"corpus carries rule_kind {k} but env.RULE_KINDS has "
                             f"{len(RULE_KINDS)} entries; the corpus and the env were built "
                             f"from different contract versions")
        boards = np.any(enemy_kinds == k, axis=1)
        n = int(boards.sum())
        if not n:
            continue
        wins = int((winner[boards] == 0).sum())
        losses = int((winner[boards] == 1).sum())
        undecided = n - wins - losses
        out[RULE_KINDS[k]] = {"boards": n, "wins": wins, "losses": losses,
                              "undecided": undecided, "win_rate": wins / n}
    return out


def _check_init_geometry(payload: Dict[str, Any], hidden: int, layers: int,
                         head: int) -> Tuple[int, int, int]:
    """Refuse a checkpoint whose *architecture* differs from the requested one.

    Only the input widths may differ (that is the net2net pad); hidden width and
    action-head width are exact, and trunk depth must already match -- a shallower
    checkpoint is grafted to the requested depth by `_pad_init_depth` before this
    check runs, so by the time it gets here the depth is the requested one. A
    deeper checkpoint still refuses: padding can append identity blocks, never
    drop trained ones.
    """
    params = payload["params"]
    got = (int(payload.get("hidden", params["enc1"][0].shape[1])),
           int(payload.get("layers", len(params["blocks"]))),
           int(params["spell"][0].shape[1]))
    if got != (int(hidden), int(layers), int(head)):
        raise ValueError(
            f"initial checkpoint geometry {got} does not match requested "
            f"{(int(hidden), int(layers), int(head))} (hidden, layers, head width)")
    return got


def _pad_init_depth(payload: Dict[str, Any], to_layers: int) -> Dict[str, Any]:
    """Graft identity blocks onto a shallower checkpoint's trunk (depth warm start).

    The depth analogue of `_pad_init_observation`: resuming a 2-layer checkpoint
    into a `--layers 4` run appends two identity blocks at the end of the trunk
    stack (`model.pad_depth`), so the grafted network computes exactly the
    function the checkpoint did and only then learns to use the extra depth.
    Equal depth is returned unchanged (a block-list copy); a deeper checkpoint
    refuses here, naming both depths -- there is no identity answer for dropping
    trained blocks. Identity blocks are zero-init output projections over a
    deterministic tiled-identity upstream (see `model.identity_block`), so the
    graft needs no RNG key and leaves the training stream untouched, exactly as
    `_ensure_dest_head` leaves it when it grafts that head.

    Returns a new payload with `layers` metadata updated to `to_layers`; the
    input payload is not mutated. Hidden width and head width are untouched --
    `_check_init_geometry` still gates those (and depth, after this graft).
    """
    params = payload["params"]
    from_layers = int(payload.get("layers", len(params["blocks"])))
    to_layers = int(to_layers)
    if to_layers < from_layers:
        raise ValueError(
            f"initial checkpoint has {from_layers} layers but {to_layers} were "
            f"requested; a deeper checkpoint cannot be depth-grafted down "
            f"(padding appends identity blocks, it never drops trained ones) -- "
            f"train with --layers {from_layers} or resume from a checkpoint of "
            f"at most {to_layers} layers")
    padded = model.pad_depth(params, from_layers, to_layers)
    return {**payload, "params": padded, "layers": to_layers}


# `env.observe` layout arithmetic, mirrored here because the warm-start padder has to place
# zero rows where the wider observation puts its new blocks (env.py observe: base actor block,
# optional boss-rule block, then per-spell blocks; globals: base, optional pool, optional rules).
# Segment widths: actor base 13 = 7 status + 1 power + 5 resists (17 with per-element
# power: the power slot at offset 7 becomes 5 slots, one per element, resists shift +4);
# boss rules 16 one-hot + window + progress per actor; per spell 9 base, then 5 mech, then
# 3 summon numbers.
_ACTOR_BASE_FEAT = 13
_ACTOR_PRE_FEAT = 7
_POWER_FEAT = 1
_POWER_VEC_FEAT = 5
_SPELL_BASE_FEAT = 9
_MECH_FEAT = 5
_SUMMON_FEAT = 3
_RULE_FEAT = len(RULE_KINDS) + 2
_CELL_FEAT = 5
_GLOB_BASE = 9
_POOL_GLOB = 4
_RULE_GLOB = 4

# An observation layout is `(has_rules, has_mech, has_summons, has_powervec[,
# has_cell_obs])`. At the default 4 spells the widths are: legacy 49/9, mech 69/9,
# boss 67/13, summon 61/13, boss+mech 87/13, boss+summon 79/17, mech+summon 81/13,
# boss+mech+summon 99/17, powervec 53/9 (every other layout likewise +4 feat with
# powervec, globals unchanged), and every cell_obs variant +5 feat with globals
# unchanged (54/9, 86/13, ...). The pool globals sit BEFORE the rule globals in
# `observe`'s glob list, so widening boss -> boss+summon must move the old rule rows
# from 9..12 to 13..16, not append after them. A 3-tuple reads as powervec=False
# (and cell=False). Canonical form mirrors `class_registry._canon_layout`: a layout
# without the cell flag stays the legacy 4-tuple, so every pre-S6 layout tuple
# compares equal unchanged; only cell layouts carry the fifth flag.
def _canon_layout(flags) -> Tuple[bool, ...]:
    """Canonical layout tuple for 3-5 flags (trailing cell=False drops)."""
    five = (tuple(bool(v) for v in flags) + (False,) * 5)[:5]
    return five if five[4] else five[:4]


def _flags5(layout: Tuple[bool, ...]) -> Tuple[bool, bool, bool, bool, bool]:
    """A layout spelling as the full 5-flag tuple (short forms pad False)."""
    canon = _normalize_layout(layout)
    return tuple(canon) + (False,) * (5 - len(canon))


_ALL_LAYOUTS = tuple(
    _canon_layout((rules, mech, summons, powervec, cell))
    for cell in (False, True)
    for rules in (False, True) for mech in (False, True)
    for summons in (False, True) for powervec in (False, True))


def _normalize_layout(layout) -> Tuple[bool, ...]:
    if isinstance(layout, dict):
        def pick(*names):
            for name in names:
                if name in layout:
                    return bool(layout[name])
            return None
        got = (pick("rules", "has_rules", "boss_rules"),
               pick("mech", "has_mech", "mechanics"),
               pick("summons", "has_summons", "summon"))
        if any(v is None for v in got):
            raise ValueError(
                f"observation layout dict needs rules/mech/summons keys, got {layout!r}")
        powervec = pick("powervec", "power_vec", "power")
        cell = pick("cell", "cell_obs", "has_cell", "cellobs")
        return _canon_layout(got + (False if powervec is None else powervec,
                                     False if cell is None else cell))
    try:
        items = tuple(layout)
    except TypeError:
        raise ValueError(
            "observation layout must be (has_rules, has_mech, has_summons"
            "[, has_powervec[, has_cell_obs]]), "
            f"got {layout!r}") from None
    if len(items) not in (3, 4, 5):
        raise ValueError(
            "observation layout must be (has_rules, has_mech, has_summons"
            "[, has_powervec[, has_cell_obs]]), "
            f"got {layout!r}")
    return _canon_layout(tuple(bool(v) for v in items))


def _layout_name(layout: Tuple[bool, ...]) -> str:
    rules, mech, summons, powervec, cell = _flags5(layout)
    parts = []
    if rules:
        parts.append("boss-rules")
    if mech:
        parts.append("mech")
    if summons:
        parts.append("summon")
    if powervec:
        parts.append("powervec")
    if cell:
        parts.append("cell")
    return "+".join(parts) if parts else "legacy"


def _layout_dims(layout: Tuple[bool, ...],
                 spells: int) -> Tuple[int, int]:
    rules, mech, summons, powervec, cell = _flags5(layout)
    per_spell = (_SPELL_BASE_FEAT + (_MECH_FEAT if mech else 0)
                 + (_SUMMON_FEAT if summons else 0))
    actor = _ACTOR_BASE_FEAT + ((_POWER_VEC_FEAT - _POWER_FEAT) if powervec else 0)
    feat = (actor + spells * per_spell
            + (_RULE_FEAT if rules else 0)
            + (_CELL_FEAT if cell else 0))
    glob = _GLOB_BASE + (_POOL_GLOB if summons else 0) + (_RULE_GLOB if rules else 0)
    return feat, glob


def _feat_segments(layout: Tuple[bool, ...],
                   spells: int) -> Tuple[Tuple[Any, int], ...]:
    """`(key, width)` actor-feature blocks in `env.observe` order for one layout."""
    rules, mech, summons, powervec, cell = _flags5(layout)
    # The base block is split at the power slot (offset 7) so widening it to
    # five per-element slots scatters the resists +4 and leaves the four new
    # power rows zero instead of shifting every later block by hand.
    segments = [(("actor_pre",), _ACTOR_PRE_FEAT),
                (("power",), _POWER_VEC_FEAT if powervec else _POWER_FEAT),
                (("actor_res",), _ACTOR_BASE_FEAT - _ACTOR_PRE_FEAT - _POWER_FEAT)]
    if rules:
        segments.append((("rules",), _RULE_FEAT))
    for s in range(int(spells)):
        segments.append((("spell", s, "base"), _SPELL_BASE_FEAT))
        if mech:
            segments.append((("spell", s, "mech"), _MECH_FEAT))
        if summons:
            segments.append((("spell", s, "summon"), _SUMMON_FEAT))
    if cell:
        # S6 own-cell block: end-appended after the spell block (every legacy
        # feature keeps its index), presence-gated on the `cell_obs` marker.
        segments.append((("cell",), _CELL_FEAT))
    return tuple(segments)


def _glob_segments(layout: Tuple[bool, ...]) -> Tuple[Tuple[Any, int], ...]:
    """`(key, width)` global blocks in `env.observe` order: base, pool, then rules.

    The cell block adds no globals, so a cell layout's segments are its
    non-cell counterpart's, byte for byte.
    """
    rules, mech, summons, _powervec, _cell = _flags5(layout)
    segments = [(("glob_base",), _GLOB_BASE)]
    if summons:
        segments.append((("glob_pool",), _POOL_GLOB))
    if rules:
        segments.append((("glob_rules",), _RULE_GLOB))
    return tuple(segments)


def _observe_layout(tables, state) -> Tuple[bool, ...]:
    """The layout `env.observe` emits for this corpus/state.

    Mirrors observe's own presence gates: rules come from `"rule_kind" in state`, the mech and
    summon spell blocks from complete table groups (a partial group emits nothing), the
    pool globals ride on the summon tables via `initial_state`'s `pool_hp`, per-element
    power from a 3-D `state["power"]`, and the own-cell block from the `"cell_obs" in state`
    marker alone (never `"cell" in state`: grid physics stamps cells on packs that keep
    their legacy width), exactly as `class_registry.emitted_layout` reads it. The result
    is canonical: a markerless state reads as the legacy 4-tuple.
    """
    return _canon_layout(("rule_kind" in state,
                          all(k in tables for k in MECH_TABLES),
                          all(k in tables for k in SUMMON_TABLES),
                          getattr(state.get("power"), "ndim", 2) == 3,
                          "cell_obs" in state))


def _scatter_rows(old_w: np.ndarray, source_segments, target_segments,
                  new_dim: int) -> np.ndarray:
    """Place each source block's rows at the same block's offset in the wider layout."""
    def spans(segments):
        out, pos = {}, 0
        for key, width in segments:
            out[key] = (pos, pos + width)
            pos += width
        return out
    src, tgt = spans(source_segments), spans(target_segments)
    new_w = np.zeros((int(new_dim),) + old_w.shape[1:], dtype=old_w.dtype)
    for key, (a, b) in src.items():
        if key not in tgt:
            raise ValueError(
                f"observation block {key} is absent from the target layout; "
                "padding can only add blocks, never drop one the checkpoint reads")
        c, d = tgt[key]
        # Only the power block ever changes width (1 scalar slot -> 5
        # per-element slots). Copy anchored at the first slot and leave the
        # rest zero: on an embedded legacy observation (the scalar value in
        # all five slots) the padded pre-activation is then exactly the
        # original -- replicating the row into all five would count it 5x.
        # The reverse (5 -> 1) never reaches here: layout candidates are
        # supersets only, so powervec -> scalar is refused upstream.
        n = min(b - a, d - c)
        new_w[c:c + n] = old_w[a:a + n]
    return new_w


def _pad_init_observation(payload: Dict[str, Any], feat_dim: int,
                          global_dim: int, *, spells: Optional[int] = None,
                          source_layout=None,
                          target_layout=None) -> Dict[str, Any]:
    """net2net warm start: scatter the checkpoint's input rows into the wider layout.

    `env.observe` does not append new blocks at the end of the actor token: the boss-rule
    block sits at offset 13, before every spell block, and the mech/summon numbers follow
    each spell's own 9-number base block. At 4 spells that means, e.g., mech columns for
    spell `s` at `13 + 14s + 9` (69 wide) and, with boss rules too, at `31 + 14s + 9` (87).
    Appending zero rows at the end therefore hands spell 1's weights to spell 0's mech
    columns -- this helper instead copies every block to the offset the target layout
    assigns it and leaves the new blocks' rows exactly zero, which is net2net identity on
    every observation the old checkpoint read. Globals scatter the same way (base, pool,
    rules), so the old 9->13 appends stay appends and boss -> boss+summon moves the rule
    rows past the new pool block.

    The layouts are `(has_rules, has_mech, has_summons, has_powervec[, has_cell_obs])`
    (3-tuples read as powervec=False and cell=False; widening to powervec turns the actor
    block's single power slot at offset 7 into five per-element slots and shifts the resists
    after it by +4; widening to cell_obs appends the 5-row own-cell block after the spell
    blocks -- zero rows, globals untouched -- so a salvaged legacy checkpoint grafts onto a
    cell corpus with identical outputs on block-zero observations).
    `target_layout` should be
    passed by callers that know the corpus (`_observe_layout`); `source_layout`/`spells` are
    inferred from the checkpoint widths and its spell head when omitted. Inference refuses
    when the widths match no layout, when the target drops a block the source reads, or when
    they match several layouts (at 6 spells, boss-only and summon-only are both 85/13):
    guessing would silently scramble the warm start.

    Operates on the pickle payload before the caller converts to the training backend: the
    arrays are numpy here (the checkpoint was written with `np.asarray`), so this works on the
    numpy branch of `combat.encounter.backend` with no jax imported. Returns a new payload; the
    input is not mutated.
    """
    params = payload["params"]
    enc1_w, enc1_bias = params["enc1"]
    glob_w, glob_bias = params["glob"]
    enc1_w = np.asarray(enc1_w)
    glob_w = np.asarray(glob_w)
    old_feat = int(enc1_w.shape[0])
    old_glob = int(glob_w.shape[0])
    feat_dim, global_dim = int(feat_dim), int(global_dim)
    if old_feat > feat_dim or old_glob > global_dim:
        raise ValueError(
            f"initial checkpoint observation is {old_feat}/{old_glob} wide, the corpus is "
            f"{feat_dim}/{global_dim}; a wider checkpoint cannot be narrowed by padding")
    src_given = _normalize_layout(source_layout) if source_layout is not None else None
    tgt_given = _normalize_layout(target_layout) if target_layout is not None else None

    if spells is not None:
        if int(spells) < 1:
            raise ValueError(f"spells must be positive, got {spells!r}")
        spell_options = [int(spells)]
    else:
        head_spells = None
        spell_head = params.get("spell") if isinstance(params, dict) else None
        if spell_head is not None:
            try:
                head_spells = int(np.asarray(spell_head[0]).shape[1]) - 1
            except (IndexError, TypeError, ValueError):
                head_spells = None
        if head_spells and head_spells >= 1:
            spell_options = [head_spells]
        else:
            # No explicit count and no head to read it from: spells whose smallest possible
            # token (13 + 9 per spell) fits the narrower width are the only candidates.
            spell_options = list(range(1, max(1, (min(old_feat, feat_dim)
                                                   - _ACTOR_BASE_FEAT)
                                                  // _SPELL_BASE_FEAT) + 1))

    candidates = []
    for n_spells in spell_options:
        src_options = (src_given,) if src_given is not None else _ALL_LAYOUTS
        tgt_options = (tgt_given,) if tgt_given is not None else _ALL_LAYOUTS
        for src in src_options:
            if _layout_dims(src, n_spells) != (old_feat, old_glob):
                continue
            for tgt in tgt_options:
                if _layout_dims(tgt, n_spells) != (feat_dim, global_dim):
                    continue
                # Compare full 5-flag tuples: plain zip would truncate a
                # 4-tuple source or target and let a dropped cell block
                # (cell -> legacy) through as a superset.
                if all((not s) or t for s, t in zip(_flags5(src), _flags5(tgt))):
                    candidates.append((n_spells, src, tgt))
    if not candidates:
        raise ValueError(
            f"initial checkpoint observation {old_feat}/{old_glob} -> {feat_dim}/{global_dim} "
            f"matches no widening between env.observe layouts for spells="
            f"{spell_options} (source_layout={src_given}, target_layout={tgt_given}); "
            "refusing to guess where the new rows belong")
    if len(candidates) > 1:
        shown = ", ".join(
            f"spells={n} {_layout_name(s)}->{_layout_name(t)}" for n, s, t in candidates)
        raise ValueError(
            f"initial checkpoint observation {old_feat}/{old_glob} -> "
            f"{feat_dim}/{global_dim} is ambiguous across env.observe layouts ({shown}); "
            "pass explicit spells/source_layout/target_layout instead of guessing")
    n_spells, src, tgt = candidates[0]

    new_params = dict(params)
    new_params["enc1"] = (
        _scatter_rows(enc1_w, _feat_segments(src, n_spells),
                      _feat_segments(tgt, n_spells), feat_dim),
        np.asarray(enc1_bias))
    new_params["glob"] = (
        _scatter_rows(glob_w, _glob_segments(src), _glob_segments(tgt), global_dim),
        np.asarray(glob_bias))
    new_payload = dict(payload)
    new_payload["params"] = new_params
    if "feat_dim" in new_payload:
        new_payload["feat_dim"] = int(feat_dim)
    if "global_dim" in new_payload:
        new_payload["global_dim"] = int(global_dim)
    return new_payload


def _shard_inputs(tree, n_dev: int):
    """Split the leading batch axis into one chunk per pmap device."""
    return jax.tree_util.tree_map(
        lambda x: x.reshape((n_dev, x.shape[0] // n_dev) + x.shape[1:]), tree)


def _merge_time_device(value: jax.Array) -> jax.Array:
    """[D,T,B,...] pmap trajectory -> [D,T*B,...] for one device's PPO batch."""
    return value.reshape(
        (value.shape[0], value.shape[1] * value.shape[2]) + value.shape[3:])


def _resolve_device_layout(requested: int, available: int,
                           batch_size: int) -> Tuple[int, int, int]:
    """`(n_dev, usable_boards, dropped_boards)` for sharding the corpus.

    Requested devices are honoured (capped at what is visible and at the
    board count); the trailing boards that would make the batch indivisible
    are dropped instead of silently decrementing the device count, so an
    8-core TPU with 10 boards keeps 8 devices and drops 2 boards. The caller
    logs the drop. Single-device requests are the identity: `(1, B, 0)`.
    """
    available = max(1, int(available))
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    requested = int(requested)
    wanted = available if requested <= 0 else min(requested, available)
    n_dev = min(max(1, wanted), batch_size)
    usable = (batch_size // n_dev) * n_dev
    return n_dev, usable, batch_size - usable


def _minibatch_plan(n_per_device: int, minibatch: int,
                    n_dev: int) -> Tuple[int, int, int]:
    """`(per_device_minibatch, steps_per_epoch, dropped_rows_per_device)`.

    `--minibatch` is a *global* step size (the single-device meaning), split
    evenly across devices: each device contributes `minibatch // n_dev`
    rows per step and the pmap grads are pmean-averaged, so the number of
    updates per epoch matches the single-device loop. The last partial
    slice on each device is dropped (its size is reported so the caller can
    log it); a global size that does not divide by the device count floors
    the per-device slice. For `n_dev=1` the sizing is the identity, though
    the single-device loop keeps its own partial-tail handling.
    """
    n_per_device, minibatch, n_dev = int(n_per_device), int(minibatch), int(n_dev)
    if n_dev < 1:
        raise ValueError(f"n_dev must be positive, got {n_dev}")
    if minibatch < 1:
        raise ValueError(f"minibatch must be positive, got {minibatch}")
    per_device = minibatch // n_dev
    if per_device < 1:
        raise ValueError(
            f"--minibatch {minibatch} is smaller than the device count {n_dev}; "
            "raise --minibatch or lower --devices")
    steps = n_per_device // per_device
    if steps < 1:
        raise ValueError(
            f"per-device minibatch {per_device} (global {minibatch} over {n_dev} "
            f"devices) exceeds the {n_per_device} transitions each device holds; "
            "raise --samples or lower --minibatch")
    return per_device, steps, n_per_device - steps * per_device


def _permute_pmap_batch(batch: Dict[str, Any], perm) -> Dict[str, Any]:
    """Apply one row permutation to axis 1 of every `[D, rows, ...]` leaf."""
    return {k: v[:, perm] for k, v in batch.items()}


def _slice_pmap_minibatch(batch: Dict[str, Any], start: int,
                          per_device: int) -> Dict[str, Any]:
    """Rows `[start:start+per_device]` of each device's slice of a pmap batch."""
    start, per_device = int(start), int(per_device)
    return {k: v[:, start:start + per_device] for k, v in batch.items()}


def _gather_pmap_minibatch(batch: Dict[str, Any], idx) -> Dict[str, Any]:
    """Rows `idx` of each device's slice of a pmap batch (axis 1).

    `idx` is one epoch-permutation slice `perm[start:start+width]`;
    gathering it here replaces the train loop's whole-batch
    `_permute_pmap_batch` copy + slice copy with a single per-step
    gather of exactly the step's rows (w52-perf). Same rows, same
    order: `_slice_pmap_minibatch(_permute_pmap_batch(b, p), s, w)`
    is `{k: v[:, p[s:s+w]]}` by definition."""
    return {k: v[:, idx] for k, v in batch.items()}


def _gather_batch_rows(batch: Dict[str, Any], idx) -> Dict[str, Any]:
    """Per-row leaves of a single-device batch gathered by `idx` (axis 0).

    Row/non-row detection mirrors `_slice_single_minibatch`: leaves
    whose leading axis is the per-row axis (`valid`/`obs` shape[0])
    are gathered, 0-d scalars and non-row leaves pass through
    untouched. Replaces the train loop's whole-batch permute copy:
    gathering `perm[start:start+width]` per step touches each row
    once per epoch instead of permute-copy + slice-copy (w52-perf);
    the gathered rows are byte-identical to slicing the permuted
    batch."""
    row_count = None
    for key in ("valid", "obs"):
        if key in batch and jnp.asarray(batch[key]).ndim >= 1:
            row_count = int(jnp.asarray(batch[key]).shape[0])
            break
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        arr = jnp.asarray(value)
        if arr.ndim == 0 or (row_count is not None
                             and int(arr.shape[0]) != row_count):
            out[key] = arr
            continue
        out[key] = arr[idx]
    return out


def _slice_single_minibatch(batch: Dict[str, Any], start: int, width: int,
                            pad_tail: bool = False) -> Dict[str, Any]:
    """Rows `[start:start+width]` of a single-device batch, tail-padded on request.

    `pad_tail=False` (default, flag-off legacy) is exactly the old
    `tree_map(lambda x: x[start:start+width], batch)` slice: the final
    partial slice keeps its short width. `pad_tail=True` (the caller
    passes it only under `--gather-active`) zero-pads a short slice to
    the full `width` -- every per-row leaf the slice carries is padded
    (`obs/glob/amask`, every `tok_*`, `move/spell/target[/dest]`,
    `*_mask`, `logp/value/ret/valid`, `actor_mask` and, when present,
    `team/done_before/learned`), pad rows carry `valid=False`, and no
    real row is dropped. Scalars (0-d leaves) and leaves whose leading
    axis is not the per-row axis are passed through untouched.

    Why: under `--gather-active` the row count is `N_valid`, which
    varies per iteration, so an unpadded final slice has a new width
    each iteration and the jitted grad (`jax.jit` in `train`) retraces
    ~once per iteration with unbounded shape-cache growth. Padding the
    tail to `args.minibatch` makes every grad-step shape `== width`
    (the pmap path already has fixed width via `_minibatch_plan` +
    `_slice_pmap_minibatch`, and drops its tail instead -- single
    device must pad, not drop, to keep epoch coverage). This also
    covers `N_valid < width` in this branch: the loop makes a single
    slice, padded to `width`. Pad rows contribute exactly zero
    loss/gradient through the masked reductions in `make_loss`
    (`valid=False` + zero fields), the same mechanism as the pmap
    max-pad in `_gather_active_batch`.
    """
    start, width = int(start), int(width)
    if width < 1:
        raise ValueError(f"minibatch width must be positive, got {width}")
    if start < 0:
        raise ValueError(f"minibatch start must be nonnegative, got {start}")
    row_count = None
    for key in ("valid", "obs"):
        if key in batch and jnp.asarray(batch[key]).ndim >= 1:
            row_count = int(jnp.asarray(batch[key]).shape[0])
            break
    out: Dict[str, Any] = {}
    row_keys = []
    sliced_width = None
    for key, value in batch.items():
        arr = jnp.asarray(value)
        if arr.ndim == 0 or (row_count is not None
                             and int(arr.shape[0]) != row_count):
            out[key] = arr
            continue
        sliced = arr[start:start + width]
        out[key] = sliced
        row_keys.append(key)
        if sliced_width is None:
            sliced_width = int(sliced.shape[0])
    if pad_tail and sliced_width is not None and sliced_width < width:
        missing = width - sliced_width
        for key in row_keys:
            arr = out[key]
            out[key] = jnp.concatenate(
                [arr, jnp.zeros((missing,) + arr.shape[1:], dtype=arr.dtype)],
                axis=0)
        if "valid" in row_keys and int(out["valid"].shape[0]) == width:
            # Zero padding already writes False for a bool `valid`;
            # set it explicitly so the invariant does not depend on dtype.
            out["valid"] = out["valid"].at[sliced_width:].set(False)
    return out


def _opponent_actions(state, tables, cfg, opponent: str,
                      key: jax.Array, masks=None,
                      precomputed=None, kits_mat=None) -> Tuple[Dict[str, jax.Array], jax.Array]:
    """Actions for the monster side, and a mask of steps the policy owns.

    `masks` is the caller's already-computed `action_masks` for this state:
    the rollout body computes it for the policy anyway, so the heuristic and
    random opponents reuse it instead of recomputing it per micro-step.

    The empirical opponent blends per actor on the host-computed
    `emp_has_kit` table `train()` injects (real monster id present in the
    kits matrix with a nonzero row overlapping its offered spells): actors
    with a usable kit play
    `opponent_empirical.empirical_actions`, everyone else -- player slots,
    unknown ids, corpora without the column, a missing kits file -- plays
    the heuristic. The presence checks are dict-shape only, so under jit
    tracing an unusable empirical setup resolves to heuristic at trace time
    instead of crashing a gather inside the scan.
    """
    if opponent == "self":
        return None, jnp.ones_like(state["done"])
    if opponent == "heuristic":
        return (_heuristic_actions(state, tables, cfg, masks=masks,
                                   precomputed=precomputed),
                state["acting_team"] == 0)
    if opponent == "empirical":
        if (kits_mat is None or "monster_id" not in tables
                or "spell_ids" not in tables or "emp_has_kit" not in tables):
            return (_heuristic_actions(state, tables, cfg, masks=masks,
                                       precomputed=precomputed),
                    state["acting_team"] == 0)
        emp = _empirical_actions(state, tables, cfg, key, kits_mat)
        heur = _heuristic_actions(state, tables, cfg, masks=masks,
                                  precomputed=precomputed)
        has = tables["emp_has_kit"]
        blended = {k: jnp.where(has, emp[k], heur[k])
                   for k in ("move", "spell", "target")}
        if "dest" in heur:
            # S5 dual-decode: the empirical opponent carries no dest
            # (absent -> legacy move path in `step`); kit rows take
            # their own-cell raw dest (no destination instruction --
            # the S5 no-op the rollout opponent blend below uses for
            # dest-less opponents), and only non-kit rows ride the
            # heuristic dest computed for the heuristic's own spell.
            # Riding heur["dest"] on kit rows paired the empirical
            # spell/target with a dest named for a different cast.
            _cell = state.get("cell", jnp.full_like(state["team"], -1))
            _own_dest = _dest_raw_from_abs(_cell, _cell)
            blended["dest"] = jnp.where(has, _own_dest, heur["dest"])
        return blended, state["acting_team"] == 0
    if masks is None:
        masks = action_masks(state, tables, cfg)
    return sample_random_actions(key, masks, cfg), state["acting_team"] == 0


def _effective_max_hp(max_hp, erosion_total=None,
                      cfg: Optional[Config] = None):
    """Effective max HP: the denominator every train-side HP fraction
    reads (`w49-erosionvalue`).

    Env state keeps base `max_hp` immutable and accumulates permanent
    `erosion_total`; the ceiling a fighter can actually be healed to /
    killed through is `base - erosion_total` (env `_eff_max`, obs
    `hp_ratio`). Cap-draw partial credit in `shaped_terminal_reward`
    pooled summed `final_hp` over summed BASE max, so erosion progress
    was invisible to the reward. Denominators are now
    `max(base - erosion_total, 1)` per fighter, then pooled per team
    exactly as before.

    Legacy guards, bit for bit: no `erosion_total` (absent/legacy
    state or hand-built trajectory) returns the base array unchanged,
    and `cfg.erosion=False` ignores a carried erosion array entirely,
    so gate-off denominators are the pre-erosion ones exactly."""
    base = jnp.asarray(max_hp)
    if erosion_total is None:
        return base
    if cfg is not None and not getattr(cfg, "erosion", True):
        return base
    return jnp.maximum(base - jnp.asarray(erosion_total), 1.0)


PBRS_LAMBDA_DEFAULT = 0.95
PBRS_GAMMA_STEP = 0.99
# Asymmetric potential weights (user spec, w49-pbrspatch update):
# Phi_a(s) = 0.40*(1 - opp_frac) - 0.15*(1 - self_frac) - 0.10*self_eroded_frac
# for acting team a, where self_eroded_frac is the CUMULATIVE eroded
# fraction (state erosion_total / base max_hp, permanent -- never the
# active 776 buff, so heal-cycling cannot farm it). Weight check:
# w_enemy 0.40 > w_ally 0.15 + 0.10 * w_ero (0.10) = 0.16, so pure enemy
# progress always dominates combined ally damage + erosion terms.
# Each pooled fraction is clamped to [0, 1] at the collector, so Phi
# in [-0.25, 0.40] and |Phi| <= 0.65 by construction (range width 0.65
# bounds total shaping; a single large hit can still move Phi by more
# than the classic 0.20 delta guidance -- the spec weights override
# that guidance deliberately). Phi(s_term) = 0 exactly, by the
# terminal-potential pin in `_pbrs_shaping_rewards`/`_pbrs_gae_returns`.
_PHI_W_ENEMY = 0.40
_PHI_W_ALLY = 0.15
_PHI_W_ERODED = 0.10


def _validate_pbrs_flags(gae_lambda):
    """PBRS flag domain (w49-pbrspatch update): GAE is mandatory with
    PBRS, so lambda is confined to [0.90, 0.95] -- lambda=1 would
    telescope the shaping away Monte-Carlo style and is rejected.
    Discount is not user-configurable: see `_pbrs_gamma`."""
    lam = float(PBRS_LAMBDA_DEFAULT if gae_lambda is None else gae_lambda)
    if not 0.90 <= lam <= 0.95:
        raise ValueError(
            f"PBRS requires gae_lambda in [0.90, 0.95], got {lam!r}")
    return lam


# Unified collector (w51 S3, COLLECTOR.md §(b)): pilot horizon when
# --unified-collector is on and --rollout-horizon is not passed.
UNIFIED_DEFAULT_HORIZON = 256


def _resolve_unified_collector(args, sequential: bool, pbrs: bool):
    """Resolve + validate `--unified-collector`/`--rollout-horizon`.

    Returns `(unified_on, resolved_horizon)`: flag OFF (the default;
    hand-built namespaces without the attribute read False) returns
    `(False, None)` and `--rollout-horizon` is ignored entirely --
    validation-neutral, so a stray horizon value cannot refuse a
    legacy run. Flag ON requires sequential mode and PBRS (team mode
    is refused v1: its step is a whole team turn, so the collector's
    flip/absorb accounting does not apply, and the legacy MC
    broadcast has no per-segment slot for the bootstrap) and a
    positive horizon; an omitted horizon resolves to the pilot
    `UNIFIED_DEFAULT_HORIZON` (256). Refusals mirror the
    token-model/init refusal in `train()` (ValueError naming the
    flags to pass/drop).
    """
    if not bool(getattr(args, "unified_collector", False)):
        return (False, None)
    if not bool(sequential):
        raise ValueError(
            "--unified-collector requires --sequential: team mode is "
            "refused in v1 (a team step is a whole team turn, so the "
            "unified collector's per-micro flip/absorb accounting "
            "does not apply); pass --sequential or drop "
            "--unified-collector")
    if not bool(pbrs):
        raise ValueError(
            "--unified-collector requires --pbrs: the per-segment "
            "bootstrap/terminal injection is only defined inside the "
            "PBRS GAE (the legacy terminal broadcast has no "
            "per-segment slot); pass --pbrs or drop "
            "--unified-collector")
    raw = getattr(args, "rollout_horizon", None)
    if raw is None:
        return (True, UNIFIED_DEFAULT_HORIZON)
    try:
        horizon = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"--rollout-horizon must be an integer, got {raw!r}")
    if horizon <= 0:
        raise ValueError(
            f"--rollout-horizon must be positive under "
            f"--unified-collector, got {horizon}")
    return (True, horizon)


def _resolve_absorb_forced_pass(args=None, cfg=None):
    """Resolve `--absorb-forced-pass` (explicit > cfg attr > False).

    An `absorb_forced_pass` attribute PRESENT on `args` wins outright
    (the argparse store_true default False counts as present, exactly
    as the explicit-arg tier in `make_rollout`'s gather-active gate);
    an args namespace without the attribute (hand-built) falls back to
    `cfg.absorb_forced_pass`, and absent both the result is False.
    `train()` calls this with `args` only, threading the result into
    the run's single `Config` construction -- the one cfg object every
    factory in `train()` (train rollout single/pmap, eval sampled +
    greedy, heuristic baseline) then shares, so eval/baseline see the
    SAME absorb setting as the training rollout by construction.

    Interaction verdicts (absorb ON is allowed with both collectors;
    no refusal):
    * Unified collector: allowed. `env.step` caps each call at <=1
      team flip (caller's micro included), and the unified body counts
      flips by the before/after acting-team diff around each `step`
      call (the learned micro, and each enemy micro inside
      `_absorb_enemy`), so each per-call diff is exact (0 or 1) and
      `flips_total` -- hence the PBRS `gamma = 0.99**flips` -- stays
      exact even when absorbed micros span the flip.
    * Legacy collector: allowed. No flips stamp exists, so
      `_pbrs_gamma` infers a flip from consecutive collected `team`
      stamps, which is exact iff each collected transition spans <=1
      flip -- the env cap guarantees precisely that. The legacy MC
      terminal broadcast is unaffected (it never reads flips).
    * Non-sequential Configs: inert -- the env dispatch gates
      absorption on `sequential_casts`.
    """
    if args is not None and hasattr(args, "absorb_forced_pass"):
        return bool(getattr(args, "absorb_forced_pass"))
    if cfg is not None:
        return bool(getattr(cfg, "absorb_forced_pass", False))
    return False


def _phi_components_from_state(state, cfg: Config):
    """Pooled per-team fractions [B, 4] for the PBRS potential:
    [frac_team0, frac_team1, eroded_team0, eroded_team1] where frac is
    summed hp over summed EFFECTIVE max HP (the same denominators
    `shaped_terminal_reward` pools) and eroded is summed CUMULATIVE
    erosion_total (permanent state erosion, not any active buff)
    over summed BASE max HP, each clamped to [0, 1]
    (the clamp is what proves the |Phi| <= 0.65 bound above). No
    erosion state (gate-off/legacy) reads eroded=0. Done rows stamp
    all-zero components."""
    hp = jnp.asarray(state["hp"])
    max_hp = jnp.asarray(state["max_hp"])
    erosion = (state.get("erosion_total")
               if "erosion_total" in state else None)
    eff_max = _effective_max_hp(max_hp, erosion, cfg)
    if erosion is None or not getattr(cfg, "erosion", True):
        erosion = jnp.zeros_like(max_hp)

    def _pair(num, den):
        def _frac(slc):
            d = jnp.sum(den[..., slc], axis=-1)
            return jnp.clip(jnp.sum(num[..., slc], axis=-1)
                            / jnp.where(d > 0, d, 1.0), 0.0, 1.0)
        return _frac(slice(None, cfg.allies)), _frac(slice(cfg.allies, None))

    frac0, frac1 = _pair(hp, eff_max)
    ero0, ero1 = _pair(jnp.asarray(erosion), max_hp)
    comp = jnp.stack([frac0, frac1, ero0, ero1], axis=-1).astype(jnp.float32)
    return jnp.where(state["done"][..., None], jnp.float32(0.0), comp)


def _potentials_from_components(comp):
    """(Phi_team0, Phi_team1) [.., ] from phi components [.., 4]:
    Phi_a reads team a as self and the other team as opponent, so
    Phi_team1 is the ally/enemy-swapped mirror, not a negation."""
    comp = jnp.asarray(comp, dtype=jnp.float32)
    frac0, frac1 = comp[..., 0], comp[..., 1]
    ero0, ero1 = comp[..., 2], comp[..., 3]
    phi0 = (_PHI_W_ENEMY * (1.0 - frac1) - _PHI_W_ALLY * (1.0 - frac0)
            - _PHI_W_ERODED * ero0)
    phi1 = (_PHI_W_ENEMY * (1.0 - frac0) - _PHI_W_ALLY * (1.0 - frac1)
            - _PHI_W_ERODED * ero1)
    return phi0.astype(jnp.float32), phi1.astype(jnp.float32)


def _phi_from_state(state, cfg: Config):
    """Team-0 scalar potential Phi_0(s_t) stamped by the collector
    from the pre-step state's hp / max_hp / erosion_total (via the
    components above). Done rows stamp exactly 0 -- the terminal
    potential is 0 by construction, which is what makes the shaping
    rewards telescope to -Phi(s_0) at gamma=1 (see
    `_pbrs_shaping_rewards`). Collector-side only: env.py is
    untouched. Storage at the sequential max shape (T=1200, B=512):
    phi 2.5MB + phi_comp [T,B,4] 9.8MB = 12.3MB, <2% of the ~1GB obs
    trajectory at that shape."""
    phi0, _ = _potentials_from_components(_phi_components_from_state(state, cfg))
    return jnp.where(state["done"], jnp.float32(0.0), phi0).astype(jnp.float32)


def _phi_and_components(state, cfg: Config):
    """`(phi, phi_comp)` collector stamps from ONE components compute.

    The rollout bodies stamp both; `_phi_from_state` internally
    recomputes the components `_phi_components_from_state` stamps, so
    calling both per micro-step paid the pooled-or-dead `[B, N]` work
    twice (w52-perf). Deriving phi from the stamped components via
    `_potentials_from_components` is the identical expression
    `_phi_from_state` evaluates (same done-row zeroing), so the
    stamps are bit-identical."""
    comp = _phi_components_from_state(state, cfg)
    phi0, _ = _potentials_from_components(comp)
    phi = jnp.where(state["done"], jnp.float32(0.0), phi0).astype(jnp.float32)
    return phi, comp


def _stamp_final(out, state, cfg: Config):
    """Stamp the terminal snapshot every rollout producer returns.

    Shared by `rollout`/`chunked`/`pmap_chunked` (which previously
    repeated these lines) so the three cannot drift on the
    denominator fields `prepare_batch` reads: base `final_max_hp`
    plus, on an erosion board, `final_erosion_total` -- consumers
    derive effective denominators via `_effective_max_hp`, mirroring
    env's derive-at-consumer ceiling. Gate-off or legacy states
    carry no erosion key, exactly as env creates none."""
    out["winner"] = state["winner"]
    out["final_hp"] = state["hp"]
    out["final_max_hp"] = state["max_hp"]
    out["final_round"] = state["round"]
    if "erosion_total" in state and getattr(cfg, "erosion", True):
        out["final_erosion_total"] = state["erosion_total"]
    return out


# Spec-static state keys for `_reset_where` (COLLECTOR.md §(b)): identity
# fields `step` carries untouched (pinned tray-vs-step by
# combat/test_unified_collector.py S0 static-invariance tests, arena
# stacks `[B,560,560]` included), so the reset `where` skips them --
# tray == carry there by construction, and resetting would be a pure
# copy. Every other key present in the tray resets from the tray on a
# finished board; keys absent from the tray keep the carry value.
_STATIC_EXCLUDE = frozenset((
    "team", "max_hp", "ap_max", "mp_max", "power", "res", "initiative",
    "level", "push_bonus", "push_reduction", "heals", "fixed_damage",
    "flat_reduction", "monster_id", "rule_kind", "rule_p1", "rule_p2",
    "rule_p3", "tackle_block", "tackle_evade", "arena_id",
    "arena_dist_stack", "arena_los_stack", "arena_walk_stack",
    "arena_neigh_stack", "arena_pool_ids", "cell_obs",
))


def _reset_where(state, tray, done):
    """Auto-reset: finished boards take the tray, live boards keep carry.

    `done` is [B]; per key the mask broadcasts over trailing axes.
    Spec-static keys (`_STATIC_EXCLUDE`) and keys absent from `tray`
    always keep the carry value. Device-side tree `where` -- no host
    sync, safe inside the unified scan body every iteration."""
    done = jnp.asarray(done, dtype=bool)
    out = {}
    for key, value in state.items():
        if key in _STATIC_EXCLUDE or key not in tray:
            out[key] = value
            continue
        ndim = int(getattr(value, "ndim", 0))
        if ndim == 0:
            out[key] = value
            continue
        mask = done.reshape(done.shape + (1,) * (ndim - 1))
        out[key] = jnp.where(mask, tray[key], value)
    return out


def _enemy_absorb_bound(cfg: Config, tray, tables) -> int:
    """True worst-case micro-steps in one enemy team turn (host int).

    Derived at trace time from the reset tray + spec tables, NOT from
    `cfg.casts_per_turn`: that cap is enforced only by the legacy
    team-step cast loop (env.py:5945 `for _ in range(cfg.casts_per_turn)`
    inside `step`, env.py:5151). Sequential mode (`_step_sequential`,
    env.py:7785) has NO aggregate cast cap -- its masks enforce only
    AP (`can_cast = act & (ap >= ap_cost)`, env.py:10486) and the
    per-spell turn cap when limit tables are present
    (`spell_max_cast_turn`, env.py:10491), and the actor ends via
    `auto_done = ap < min_ap` (env.py:9427) or
    `pass_done = moved_before | ~want_move` (env.py:9426). An AP-rich
    board (`ap_max=12`, cost 1, `casts_per_turn=4`) therefore runs 12
    casts per enemy -- the old `enemies*(casts_per_turn+2)` bound (6
    per enemy) was false in sequential mode.

    Derivation (every quantity sourced from tray/tables at trace time):
      * AP budget per enemy actor: tray `ap_max` (env.py:3243) +
        positive tray `ap_mod` (env.py:3247; turn refill reads
        `max(ap_max + ap_mod, 0)`, env.py:9835), max over enemy actors
        (`team == 1`; all actors if the tray carries no `team`).
      * Minimum positive spell AP cost: min over enemy rows of
        tables `spell_ap` (`ap_cost`, env.py:10449) with cost > 0.
        AP casts per enemy <= ceil(budget / min_positive_cost)
        (conservative ceil; each cast spends >= that minimum).
      * Finite per-turn caps: tables `spell_max_cast_turn`
        (env.py:10491; values <= 0 mean UNLIMITED, env.py:10492-10493)
        -- the sum over slots counts as a bound only when EVERY slot
        of that enemy is finite (> 0); used via the reviewer's
        `max(ap_bound, finite_sum)`.
      * Zero-cost slots (w51-unifieds2fix2): the min-positive AP
        candidate covers only positive-cost casts. A slot with
        `spell_ap <= 0` is legal at any AP (`ap >= ap_cost`,
        env.py:10486) and, with `min_ap` taken over its slots
        (env.py:9425), `auto_done = ap < min_ap` (env.py:9427) can
        never fire from it -- so a zero-cost slot without a finite
        `spell_max_cast_turn > 0` cap for that same (enemy row,
        slot) repeats unboundedly inside one enemy turn. This is
        the mixed-cost hole: one uncapped 0-cost spell plus one
        positive-cost spell still has a positive AP candidate, but
        no finite bound.
      * Per enemy: `2 + max(ap_bound, finite_sum)` -- the `+2` covers
        one move-only micro (pass_done needs `moved | ~want_move`)
        and one closing pass micro when the last cast leaves AP for
        another (no auto_done). Total: `enemies * (2 + casts)`.

    Refuses unified absorption (ValueError) when neither bound exists:
    no positive `spell_ap` cost among enemies (all free/absent, so AP
    cannot cap casts) AND no finite `spell_max_cast_turn` cover; and
    also when ANY enemy-usable slot has `spell_ap <= 0` without a
    finite `spell_max_cast_turn > 0` for that slot, even if a
    positive-cost AP candidate exists. "Enemy-usable" mirrors the
    candidate computation exactly: the same `team == 1` enemy-row
    selection over `spell_ap` slots (all actors when the tray has
    no `team`; all rows when no enemy row is present).

    Residual: AP-mod gains earned mid-turn (spell_ap_delta / contrat,
    env.py ap_mod machinery) are not tray-visible at trace time, so
    this derivation cannot see them; `_absorb_enemy`'s truncated flag
    + the learned=False backstop in the unified body keep stamps
    honest if the bound is ever exceeded despite this derivation.
    """
    enemies = int(cfg.enemies)
    if enemies <= 0:
        return 0
    ap_max = np.asarray(tray["ap_max"], dtype=np.float64)
    n = ap_max.shape[-1]
    budget = ap_max.reshape(-1, n).copy()
    if "ap_mod" in tray:
        budget = budget + np.maximum(
            np.asarray(tray["ap_mod"], dtype=np.float64).reshape(-1, n), 0.0)
    if "team" in tray:
        enemy = (np.asarray(tray["team"]).reshape(-1, n) == 1)
    else:
        enemy = np.ones_like(budget, dtype=bool)
    budget_max = float(np.max(np.where(enemy, budget, -np.inf))) \
        if np.any(enemy) else 0.0
    budget_max = max(budget_max, 0.0)
    candidates = []
    e_costs = None
    e_caps = None
    if "spell_ap" in tables:
        costs = np.asarray(tables["spell_ap"], dtype=np.float64)
        costs = costs.reshape(-1, n, costs.shape[-1])
        e_costs = costs[enemy] if np.any(enemy) else costs.reshape(-1, costs.shape[-1])
        pos = e_costs[e_costs > 0]
        if pos.size:
            min_pos = float(np.min(pos))
            candidates.append(int(np.ceil(budget_max / min_pos)))
    if "spell_max_cast_turn" in tables:
        caps = np.asarray(tables["spell_max_cast_turn"], dtype=np.float64)
        caps = caps.reshape(-1, n, caps.shape[-1])
        e_caps = caps[enemy] if np.any(enemy) else caps.reshape(-1, caps.shape[-1])
        if e_caps.size and bool(np.all(e_caps > 0)):
            candidates.append(int(np.max(np.sum(e_caps, axis=1))))
    refuse_msg = (
        "unified collector refused: no finite enemy-turn bound "
        "derivable from tray/tables (an enemy-usable spell with "
        "spell_ap<=0 lacks a finite spell_max_cast_turn>0 cap for "
        "that slot, or no positive spell_ap cost / finite "
        "spell_max_cast_turn caps cover every enemy spell); "
        "absorb bound would be unbounded -- refusing to run "
        "unified=True on this board")
    if e_costs is not None and e_costs.size:
        # Mixed-cost hole (w51-unifieds2fix2): a positive AP candidate
        # does not bound a 0-cost slot. Refuse when any enemy slot
        # with spell_ap<=0 has no finite >0 cap for that same slot
        # (absent/mismatched cap table counts as no finite cap).
        zero_cost = e_costs <= 0
        if bool(np.any(zero_cost)):
            if e_caps is None or e_caps.shape != e_costs.shape:
                raise ValueError(refuse_msg)
            finite_cap = np.isfinite(e_caps) & (e_caps > 0)
            if bool(np.any(zero_cost & ~finite_cap)):
                raise ValueError(refuse_msg)
    if not candidates:
        raise ValueError(refuse_msg)
    return enemies * (2 + max(candidates))


def _traced_enemy_absorb_bound(cfg: Config, tray, tables):
    """Device twin of `_enemy_absorb_bound` for jit/pmap traces.

    Same derivation from tray `ap_max`/`ap_mod`/`team` and tables
    `spell_ap`/`spell_max_cast_turn`, as a traced int32 scalar (the
    host helper concretizes and cannot run on tracers). When neither
    component is finite the traced casts collapse to 0 and the bound
    to `enemies*2`: the host refusal in `_refuse_unbounded_enemy_absorb`
    fires pre-scan on every production driver (chunked/pmap_chunked,
    and rollout when called eagerly); under a caller-side jit the
    truncation backstop is the remaining guard.

    Option (b) (w51-unifieds2fix2): host-gate reliance for the
    zero-cost-uncapped refusal is EXPLICIT and authoritative. There
    is no traced-raise pattern in train.py (only `_is_tracer`
    dispatch in `_scan_enemy_bound`/`_refuse_unbounded_enemy_absorb`),
    and a host raise on a traced value is impossible, so this twin
    does not raise: chunked and pmap_chunked run
    `_refuse_unbounded_enemy_absorb` -> `_enemy_absorb_bound`
    BEFORE any jit/pmap scan, and eager `_scan_chunk_unified`
    reaches the host helper via `_scan_enemy_bound`'s concrete
    branch before its scan. Under a caller-side jit/pmap of
    `rollout` this twin cannot refuse; the truncation /
    learned=False backstop remains the guard there (pre-existing
    residual). For host-allowed boards this twin does not understate
    the host bound: its casts are >= the host AP candidate (same
    budget/min-positive derivation) and >= the finite-sum candidate
    when every enemy cap is finite, so traced bound >= host bound
    (pinned equal on the zero-cost-capped positive control). The
    no-enemy fallback mirrors the host (w51-unifieds2fix3): when
    `jnp.any(enemy)` is false the min-positive / finite-cap
    selections use an all-ones effective mask while the AP budget
    stays 0. The `max(ap_bound, finite_sum)` semantics are otherwise
    unchanged."""
    enemies = int(cfg.enemies)
    if enemies <= 0:
        return jnp.int32(0)
    ap_max = jnp.asarray(tray["ap_max"], dtype=jnp.float32)
    budget = ap_max
    if "ap_mod" in tray:
        budget = budget + jnp.maximum(
            jnp.asarray(tray["ap_mod"], dtype=jnp.float32), 0.0)
    if "team" in tray:
        enemy = jnp.asarray(tray["team"]) == 1
    else:
        enemy = jnp.ones_like(ap_max, dtype=bool)
    any_enemy = jnp.any(enemy)
    # Host no-enemy fallback (w51-unifieds2fix3): min-positive and
    # finite-cap selections run over ALL rows when no enemy row is
    # present, while the AP budget stays 0 in that case.
    effective = jnp.where(any_enemy, enemy, jnp.ones_like(enemy))
    budget_max = jnp.where(
        any_enemy,
        jnp.maximum(
            jnp.max(jnp.where(enemy, budget, jnp.float32(-1.0))), 0.0),
        jnp.float32(0.0))
    casts = jnp.zeros((), dtype=jnp.float32)
    if "spell_ap" in tables:
        costs = jnp.asarray(tables["spell_ap"], dtype=jnp.float32)
        min_pos = jnp.min(jnp.where(
            effective[..., None] & (costs > 0), costs, jnp.inf))
        ap_casts = jnp.where(
            jnp.isfinite(min_pos),
            jnp.ceil(budget_max / jnp.where(min_pos > 0, min_pos, 1.0)),
            0.0)
        casts = jnp.maximum(casts, ap_casts)
    if "spell_max_cast_turn" in tables:
        caps = jnp.asarray(tables["spell_max_cast_turn"], dtype=jnp.float32)
        finite_actor = jnp.all(
            jnp.where(effective[..., None], caps > 0, True), axis=-1)
        limit_sum = jnp.sum(jnp.where(caps > 0, caps, 0.0), axis=-1)
        limit_bound = jnp.max(jnp.where(
            finite_actor & effective, limit_sum, 0.0))
        casts = jnp.maximum(casts, limit_bound)
    return (enemies * (2 + casts)).astype(jnp.int32)


def _is_tracer(value) -> bool:
    return bool(jax is not None and jax.core is not None
                and isinstance(value, jax.core.Tracer))


def _scan_enemy_bound(cfg: Config, tray, tables):
    """Bound for `_scan_chunk_unified`: host int when tray/tables are
    concrete (refusal fires here), traced scalar under jit/pmap."""
    if _is_tracer(tray.get("ap_max")) or _is_tracer(tables.get("spell_ap")):
        return _traced_enemy_absorb_bound(cfg, tray, tables)
    return _enemy_absorb_bound(cfg, tray, tables)


def _refuse_unbounded_enemy_absorb(cfg: Config, tray, tables, opponent) -> None:
    """Host-side refusal gate for the chunked/pmap drivers: raises
    ValueError (via `_enemy_absorb_bound`) when no finite bound is
    derivable, including any enemy-usable `spell_ap <= 0` slot
    without a finite `spell_max_cast_turn > 0` cap for that slot
    (w51-unifieds2fix2). This gate is authoritative pre-scan for
    the traced twin (see `_traced_enemy_absorb_bound` option (b)).
    No-op under a trace (tracer inputs) or for self-play
    (no absorption, bound unused)."""
    if opponent == "self":
        return
    if _is_tracer(tray.get("ap_max")) if tray is not None else False:
        return
    _enemy_absorb_bound(cfg, tray, tables)


def _padback_length(sim_steps: int, length: int, chunk: int,
                    gather_active: bool) -> int:
    """Trajectory length after pad-back (`make_rollout.chunked` sites).

    Flag OFF (default): `length` -- the legacy full-length pad, so every
    flag-off shape/pin is untouched. Flag ON (`--gather-active`): the
    next chunk-multiple at or after the collected steps, capped at
    `length` -- `sim_steps <= target < sim_steps + chunk` (or
    `target == length` when the horizon itself was exhausted). The
    chunk loop increments `t` by `chunk` (final chunk clipped to
    `length`), so a collected count is already a chunk-multiple except
    at the horizon cap, and flag-on pad-back therefore adds no rows in
    practice; the rounding only bites if the loop's step ever changes.

    Why dropping the synthetic pad rows is exact under gather-active:
    pad rows are `done_before=True`/`learned=False` zeros, hence
    `valid = ~done_before & learned` is False on every one -- the
    gather in `prepare_batch` drops them regardless of how many there
    are. The PBRS GAE recursion is also unaffected: in reverse it
    meets the trailing done rows first, and a done row resets the
    carry (`adv/val/phi/gam_prod=1/has_next=False`) to exactly the
    scan's initial carry, so collected rows see identical deltas,
    discounts and terminal injection with or without the tail. They
    never resurrect as valid rows: truncated-away rows are absent,
    and any retained pad rows (target > sim_steps) keep
    `done_before=True`/`learned=False`."""
    sim_steps, length, chunk = int(sim_steps), int(length), int(chunk)
    if not gather_active or chunk <= 0 or sim_steps >= length:
        return length
    target = ((sim_steps + chunk - 1) // chunk) * chunk
    return min(target, length)


def make_rollout(cfg: Config, length: int, opponent: str = "self", blind: tuple = (),
                 kits_mat=None, token_model: bool = False,
                 gather_active=None, unified=None, horizon=None,
                 reset_state=None, pbrs=None):
    # Pad-back truncation gate: explicit `gather_active` wins (train()
    # threads the --gather-active arg here, exactly as it threads it
    # into `prepare_batch` -- `Config` is frozen and carries no such
    # field, so `cfg.gather_active` alone could never be set by a real
    # run); omitted resolves from `cfg.gather_active` for hand-built
    # cfgs. Resolved per chunked call so a cfg mutated between
    # construction and call is honoured.
    def _padback_on() -> bool:
        if gather_active is not None:
            return bool(gather_active)
        return bool(getattr(cfg, "gather_active", False))
    # Unified collector gate (w51 S2, COLLECTOR.md §(b)): explicit
    # `unified` wins; omitted (None) resolves from a hand-built cfg's
    # `unified`/`unified_collector` attr, else OFF -- the default.
    # Flag OFF keeps every legacy body/driver below byte-identical.
    # `horizon` is the collected-rows-per-env H (None -> `length`);
    # `reset_state` is the factory-default reset tray (per-call
    # `reset_state` on the drivers below wins, else the call's own
    # state0 -- the rollout-aligned tray, cf. oversampled train_state0
    # in train()). `pbrs` resolves exactly as prepare_batch resolves
    # it (explicit wins, else cfg.pbrs, else False) and only selects
    # the `pbrs_terminal` ordering of in-scan seg_term stamps.
    def _unified_on() -> bool:
        if unified is not None:
            return bool(unified)
        return bool(getattr(cfg, "unified", False)
                    or getattr(cfg, "unified_collector", False))

    def _pbrs_on() -> bool:
        if pbrs is not None:
            return bool(pbrs)
        return bool(getattr(cfg, "pbrs", False))

    def _horizon() -> int:
        return int(length if horizon is None else horizon)

    def _tray_for(state0, reset_state_arg):
        if reset_state_arg is not None:
            return reset_state_arg
        if reset_state is not None:
            return reset_state
        return state0
    # Acting-actor slicing (w47): in sequential mode the policy heads and the
    # heuristic's mask/buff recomputation are sliced to the acting actor (see
    # `_policy_logits`); `observe`, the transformer trunk and `env.step` stay
    # full-batch because the acting token attends over the whole cast, the
    # value pools over it, and `step` takes [B,N] actions (its sequential
    # gather is env.py -- slicing inside step/observe needs an env change).
    # `precomputed` below is the per-tables corpus-constant heuristic bundle,
    # built once per scan/chunk instead of per micro-step.
    def body_fn(params, tables, kits_mat_arg=None, precomputed=None):
        def body(carry, _):
            state, key = carry
            k1, k2 = jax.random.split(key)
            masks = action_masks(state, tables, cfg)
            toks = None
            if token_model:
                # w52-perf: the token loss reads only `tok_*`
                # (`make_loss` -> `model2.tokens_from_batch`), so the
                # legacy observe is dead compute + dead storage in
                # token mode. Stamp the zero twin at the live shapes
                # (row-count/shape consumers downstream unchanged);
                # legacy mode below keeps the real observe untouched.
                obs, glob, amask = _zero_observe(state, tables, cfg)
                toks = token_builder.build_tokens_from_state(state, tables, cfg)
                logits = _token_policy_logits(params, toks, state, cfg)
            else:
                obs, glob, amask = observe(state, tables, cfg, blind=blind)
                logits = _policy_logits(params, obs, glob, amask, state, cfg)
            acts = sample_actions(k1, logits, masks, cfg)
            policy_logp = acts["logp"]
            _policy_dest = acts.get("dest")
            own = jnp.ones_like(state["done"])
            if opponent != "self":
                other, _ = _opponent_actions(state, tables, cfg, opponent, k2,
                                             masks=masks,
                                             precomputed=precomputed,
                                             kits_mat=kits_mat_arg)
                use_other = state["acting_team"] == 1
                acts = {k: jnp.where(use_other[:, None], other[k], acts[k])
                        for k in ("move", "spell", "target")}
                if _policy_dest is not None:
                    # S5: opponent rows never inherit the policy's dest
                    # (and vice versa). A dest-less opponent (legacy
                    # heuristic off-grid, empirical rows) decodes to
                    # its own cell -- `step` reads that as no
                    # destination instruction, i.e. the legacy move.
                    if "dest" in other:
                        _other_dest = other["dest"]
                    else:
                        _cell = state.get(
                            "cell",
                            jnp.full_like(state["team"], -1))
                        _other_dest = _dest_raw_from_abs(_cell, _cell)
                    acts = {**acts, "dest": jnp.where(
                        use_other[:, None], _other_dest, _policy_dest)}
                own = ~use_other
            # One components compute for both stamps (w52-perf; the
            # phi stamp remains computed flag-off too -- trajectories
            # carry the keys unconditionally, see test_padback pins).
            _phi, _phi_comp = _phi_and_components(state, cfg)
            out = {
                "obs": obs, "glob": glob, "amask": amask,
                "move": acts["move"], "spell": acts["spell"],
                "target": acts["target"], "logp": policy_logp,
                "value": logits["value"], "team": state["acting_team"],
                # PBRS collector stamp (w49-pbrspatch): Phi(s_t) pre-step,
                # from hp/max_hp/erosion_total in this same state; 0 on
                # done rows. `prepare_batch` consumes it only under the
                # --pbrs flag and never flattens it into the loss batch.
                "phi": _phi,
                "phi_comp": _phi_comp,
                "done_before": state["done"], "learned": own,
                "move_mask": masks["move"], "spell_mask": masks["spell"],
                "target_mask": masks["target"], "actor_mask": masks["actor"],
            }
            if toks is not None:
                # Token trajectory the PPO loss recomputes from (the
                # `obs` twin): prepare_batch flattens `tok_*` keys by
                # the same leading time*board rule as obs/masks.
                out.update({
                    "tok_actor": toks["actor"], "tok_spell": toks["spell"],
                    "tok_summon": toks["summon"], "tok_zone": toks["zone"],
                    "tok_global": toks["global"],
                    "tok_actor_mask": toks["actor_mask"],
                    "tok_spell_mask": toks["spell_mask"],
                    "tok_zone_mask": toks["zone_mask"],
                    "tok_class_ids": toks["class_ids"],
                })
            if "dest" in acts:
                # Key names are load-bearing: `prepare_batch` flattens
                # ndim-3 `dest` and `_mask`-suffixed `dest_mask`.
                out["dest"] = acts["dest"]
                out["dest_mask"] = masks["dest"]
            state = step(state, acts, tables, cfg, key=k2)
            return (state, k2), out
        return body

    # --- Unified collector body (w51 S2, COLLECTOR.md §(b)) ----------
    # Separate body, legacy `body_fn` above untouched: one scan iteration
    # stamps exactly one collected (learned) row. Enemy micros are
    # absorbed inside the body (prefix + post-row), never stamped;
    # finished boards auto-reset in place via `_reset_where`. Stamps
    # flag-on only: flips/seg_end/seg_term/seg_winner per row, plus
    # boot_* / episodes_done post-scan (prepare_batch S1 consumes them).
    def _absorb_enemy(state, key, tables, kits_mat_arg, precomputed,
                      enemy_bound):
        """Absorb one enemy turn device-side; no enemy rows stamped.

        Returns (state, flips[B] int32, absorbed_any[B], key_out,
        truncated[B] bool). Mirrors env.py
        `_step_sequential_absorb_forced_pass`'s batched freeze: boards
        that are not absorbing (acting != 1, done, or converged this
        call) ride a synthetic done=True state through `step` (a no-op
        there) with done/winner restored from the snapshot taken at
        their convergence. Per micro: masks recomputed,
        `_opponent_actions` on a fresh key split, one `step`. Flips
        count acting changes on absorbing boards that stay live
        (`~new.done`). The loop bound `enemy_bound` is the true
        worst-case enemy-turn length derived from tray+tables (see
        `_enemy_absorb_bound` / `_traced_enemy_absorb_bound`, plumbed
        by `_scan_chunk_unified`); exceeding it leaves the board at
        acting==1 unconverged, reported per-board as `truncated` --
        the unified body then refuses to policy-sample an enemy row
        (learned=False backstop) and the row's flips stamp stays as
        counted, so a still-exceeded bound can undercount flips by
        the remainder the next prefix absorbs and discards."""
        if opponent == "self":
            return (state, jnp.zeros_like(state["done"], dtype=jnp.int32),
                    jnp.zeros_like(state["done"]), key,
                    jnp.zeros_like(state["done"]))
        absorbing0 = (state["acting_team"] == 1) & ~state["done"]
        conv0 = ~absorbing0

        def _cond(carry):
            _st, conv, _fl, _sd, _sw, _k, cnt = carry
            return jnp.any(~conv) & (cnt < enemy_bound)

        def _absorb_body(carry):
            st, conv, fl, sd, sw, k, cnt = carry
            absorb = ~conv
            frozen = dict(st)
            frozen["done"] = jnp.where(conv, True, st["done"])
            frozen["winner"] = jnp.where(conv, sw, st["winner"])
            masks_e = action_masks(frozen, tables, cfg)
            k_e, k_next = jax.random.split(k)
            other, _ = _opponent_actions(frozen, tables, cfg, opponent, k_e,
                                         masks=masks_e,
                                         precomputed=precomputed,
                                         kits_mat=kits_mat_arg)
            acts_e = other
            if bool(getattr(cfg, "dest_cell", False)) and "dest" not in acts_e:
                # Legacy mirror: a dest-less opponent decodes to its own
                # cell (no destination instruction) under dest mode.
                _cell = frozen.get("cell",
                                   jnp.full_like(frozen["team"], -1))
                acts_e = {**acts_e, "dest": _dest_raw_from_abs(_cell, _cell)}
            nxt = step(frozen, acts_e, tables, cfg, key=k_e)
            fl_now = absorb & (nxt["acting_team"] != st["acting_team"]) \
                & ~nxt["done"]
            fl = fl + fl_now.astype(fl.dtype)
            newly = absorb & (nxt["done"] | (nxt["acting_team"] != 1))
            conv = conv | newly
            sd = jnp.where(newly, nxt["done"], sd)
            sw = jnp.where(newly, nxt["winner"], sw)
            return nxt, conv, fl, sd, sw, k_next, cnt + 1

        init = (state, conv0,
                jnp.zeros_like(state["done"], dtype=jnp.int32),
                state["done"], state["winner"], key,
                jnp.zeros((), dtype=jnp.int32))
        (out_state, conv, flips, sd, sw, key_out, _cnt) = jax.lax.while_loop(
            _cond, _absorb_body, init)
        out_state = dict(out_state)
        out_state["done"] = jnp.where(conv, sd, out_state["done"])
        out_state["winner"] = jnp.where(conv, sw, out_state["winner"])
        truncated = absorbing0 & ~conv & (out_state["acting_team"] == 1) \
            & ~out_state["done"]
        return out_state, flips, absorbing0, key_out, truncated

    def unified_body_fn(params, tables, tray, kits_mat_arg=None,
                        precomputed=None, enemy_bound=0):
        def body(carry, _):
            state, key = carry
            acting_start = state["acting_team"]
            done_start = state["done"]
            # (1) Prefix absorb: a fresh tray / reset board may open on
            # the enemy team. Its flips belong to no predecessor row
            # (discarded). A prefix that ends the fight (sole ally killed
            # before acting) stamps a terminal-only row below.
            if opponent != "self":
                k_pre, _k_main = jax.random.split(key)
                state_pa, _pre_flips, _pre_any, k_pre_out, _trunc_pre = \
                    _absorb_enemy(state, k_pre, tables, kits_mat_arg,
                                  precomputed, enemy_bound)
                prefix_terminal = state_pa["done"] & (acting_start == 1) \
                    & ~done_start
                k1, k2 = jax.random.split(k_pre_out)
            else:
                state_pa = state
                prefix_terminal = jnp.zeros_like(state["done"])
                k1, k2 = jax.random.split(key)
            winner_pre = state_pa["winner"]
            hp_pre = state_pa["hp"]
            max_hp_pre = state_pa["max_hp"]
            ero_pre = state_pa.get("erosion_total")
            # Terminal-only boards stamp dummy finite obs/value from the
            # post-reset (tray) state: resetting state_pa on exactly
            # those boards merges both branches into one forward. Their
            # seg_term still reads the pre-reset terminal snapshot.
            state_row = _reset_where(state_pa, tray, prefix_terminal)
            # Backstop (w51-unifieds2fix): never policy-sample an enemy
            # row. If the prefix absorb truncated with the board still
            # acting==1 live (bound exhausted -- unreachable for casts
            # under the tray+tables traced bound, whose +2 covers the
            # move/pass micros), this row stamps learned=False: the
            # post-row absorb retries the remainder under the heuristic
            # and the stamps stay honest (flips as counted, possible
            # gamma undercount documented in `_absorb_enemy`). A
            # post-row truncation surfaces the same way: the NEXT row
            # re-enters here still acting==1 (prefix retry truncated
            # too) and is forced learned=False; the current row was
            # sampled as ally and stays learned.
            enemy_row = (opponent != "self") \
                & (state_row["acting_team"] == 1)
            # (2) Stamp the learned row pre-step, exactly as legacy
            # (observe/masks/policy-or-token/sample, phi/phi_comp
            # pre-step). done_before is always False on learned rows by
            # construction (post-prefix, post-reset carry); terminal-only
            # rows stamp the pre-reset done=True.
            masks = action_masks(state_row, tables, cfg)
            toks = None
            if token_model:
                # w52-perf: zero legacy twin in token mode, exactly as
                # the legacy body (token loss reads `tok_*` only; the
                # placeholder keeps the compacted batch's shapes).
                obs, glob, amask = _zero_observe(state_row, tables, cfg)
                toks = token_builder.build_tokens_from_state(
                    state_row, tables, cfg)
                logits = _token_policy_logits(params, toks, state_row, cfg)
            else:
                obs, glob, amask = observe(state_row, tables, cfg,
                                           blind=blind)
                logits = _policy_logits(params, obs, glob, amask,
                                        state_row, cfg)
            acts = sample_actions(k1, logits, masks, cfg)
            _phi, _phi_comp = _phi_and_components(state_row, cfg)
            out = {
                "obs": obs, "glob": glob, "amask": amask,
                "move": acts["move"], "spell": acts["spell"],
                "target": acts["target"], "logp": acts["logp"],
                "value": logits["value"], "team": state_row["acting_team"],
                "phi": _phi,
                "phi_comp": _phi_comp,
                "done_before": jnp.where(prefix_terminal, True,
                                         state_row["done"]),
                "learned": ~prefix_terminal & ~(enemy_row),
                "move_mask": masks["move"], "spell_mask": masks["spell"],
                "target_mask": masks["target"], "actor_mask": masks["actor"],
            }
            if toks is not None:
                out.update({
                    "tok_actor": toks["actor"], "tok_spell": toks["spell"],
                    "tok_summon": toks["summon"], "tok_zone": toks["zone"],
                    "tok_global": toks["global"],
                    "tok_actor_mask": toks["actor_mask"],
                    "tok_spell_mask": toks["spell_mask"],
                    "tok_zone_mask": toks["zone_mask"],
                    "tok_class_ids": toks["class_ids"],
                })
            if "dest" in acts:
                out["dest"] = acts["dest"]
                out["dest_mask"] = masks["dest"]
            # (3) One learned micro. Terminal-only boards ride the same
            # step frozen (synthetic done, snapshot winner restored):
            # their dummy acts never move the environment.
            step_state = dict(state_row)
            step_state["done"] = jnp.where(prefix_terminal, True,
                                           state_row["done"])
            step_state["winner"] = jnp.where(prefix_terminal, winner_pre,
                                             state_row["winner"])
            state_s1 = step(step_state, acts, tables, cfg, key=k2)
            state_s1 = dict(state_s1)
            state_s1["done"] = jnp.where(prefix_terminal, True,
                                        state_s1["done"])
            state_s1["winner"] = jnp.where(prefix_terminal, winner_pre,
                                           state_s1["winner"])
            flips_learned = jnp.where(
                prefix_terminal, jnp.int32(0),
                ((state_s1["acting_team"] != state_row["acting_team"])
                 & ~state_s1["done"]).astype(jnp.int32))
            # (4) Post-row enemy absorption until acting != 1 or done.
            # opponent == "self": no absorption -- both teams are learned
            # rows and flips are the learned micro's alone.
            if opponent != "self":
                state_s2, flips_abs, _abs_any, key_out, _trunc_post = \
                    _absorb_enemy(state_s1, k2, tables, kits_mat_arg,
                                  precomputed, enemy_bound)
            else:
                state_s2, flips_abs, key_out = state_s1, jnp.int32(0), k2
            flips_total = (flips_learned + flips_abs).astype(jnp.int32)
            # (5) Segment end on THIS row: seg_term is the acting-frame
            # shaped terminal of the segment just finished (traced every
            # row, masked by where(seg_end)); terminal-only rows read
            # their pre-reset snapshot in the pre-prefix acting frame
            # (no learned row exists to inject it -- GAE cuts carry there
            # and emits ret=0, COLLECTOR §(b) step 1).
            seg_end = state_s2["done"]
            pbrs_term = _pbrs_on()
            term_normal = shaped_terminal_reward(
                state_s2["winner"], state_row["acting_team"], state_s2["hp"],
                cfg, final_max_hp=state_s2["max_hp"],
                final_erosion_total=state_s2.get("erosion_total"),
                pbrs_terminal=pbrs_term)
            term_prefix = shaped_terminal_reward(
                winner_pre, acting_start, hp_pre, cfg,
                final_max_hp=max_hp_pre, final_erosion_total=ero_pre,
                pbrs_terminal=pbrs_term)
            seg_term = jnp.where(
                seg_end,
                jnp.where(prefix_terminal, term_prefix, term_normal),
                jnp.float32(0.0)).astype(jnp.float32)
            seg_winner = jnp.where(
                seg_end,
                jnp.where(prefix_terminal, winner_pre, state_s2["winner"]),
                jnp.asarray(-1, dtype=state_s2["winner"].dtype)
                ).astype(jnp.int32)
            out["flips"] = flips_total
            out["seg_end"] = seg_end
            out["seg_term"] = seg_term
            out["seg_winner"] = seg_winner
            # (6) Auto-reset in place; the next row stamps the tray.
            state_next = _reset_where(state_s2, tray, seg_end)
            return (state_next, key_out), out
        return body

    def _boot_stamps(state_t, params, tables):
        """One extra forward on the post-scan carry state_T (outside the
        scan body): boot_value (legacy observe or token logits per mode),
        boot_phi_comp, boot_team. GAE ignores boot on columns whose last
        row is seg_end (carry is then already the reset tray)."""
        if token_model:
            toks_t = token_builder.build_tokens_from_state(state_t, tables, cfg)
            boot_value = _token_policy_logits(params, toks_t, state_t, cfg)["value"]
        else:
            obs_t, glob_t, amask_t = observe(state_t, tables, cfg, blind=blind)
            boot_value = _policy_logits(params, obs_t, glob_t, amask_t,
                                        state_t, cfg)["value"]
        return (boot_value,
                _phi_components_from_state(state_t, cfg),
                state_t["acting_team"])

    def rollout(params, state0, tables, key, reset_state=None):
        if _unified_on():
            # Fixed-H unified scan (callers jit/pmap it themselves, as
            # legacy): one `_scan_chunk_unified(H)` + boot stamps. The
            # tray is an explicit scan argument, never a closure const.
            tray = _tray_for(state0, reset_state)
            state, _, out, boot_value, boot_phi_comp, boot_team = \
                _scan_chunk_unified(_horizon(), params, state0, tables, key,
                                    kits_mat, tray)
            out = dict(out)
            _stamp_final(out, state, cfg)
            out["boot_value"] = boot_value
            out["boot_phi_comp"] = boot_phi_comp
            out["boot_team"] = boot_team
            out["episodes_done"] = jnp.sum(
                out["seg_end"], axis=0).astype(jnp.int32)
            return out
        # The empirical opponent's fallback leg is the heuristic, so it
        # shares the per-tables precompute bundle.
        pre = (_heuristic_precompute(tables)
               if opponent in ("heuristic", "empirical") else None)
        # Fixed-length rollout: kept for API compatibility (callers pmap/jit
        # it themselves); `train()` drives the chunked paths below, which
        # thread the kits matrix as an explicit scan argument.
        (state, _), out = jax.lax.scan(body_fn(params, tables, kits_mat, pre),
                                       (state0, key), None, length=length)
        return _stamp_final(out, state, cfg)

    def _scan_chunk(n, params, state, tables, key, kits_mat_arg=None):
        # Outside the scan: the heuristic bundle is a function of the tables
        # only, so under the chunk jit/pmap it is computed once per chunk
        # invocation instead of once per micro-step inside the scan body.
        # `kits_mat_arg` is threaded as an explicit argument (not captured
        # as a closure constant, DESIGN H3): the empirical gather reads the
        # same device-resident values, but the compiled scan does not embed
        # the dense matrix as a per-compile constant, and one compiled
        # executable serves every attempt whose kits shape/dtype match.
        pre = (_heuristic_precompute(tables)
               if opponent in ("heuristic", "empirical") else None)
        (state, key), out = jax.lax.scan(
            body_fn(params, tables, kits_mat_arg, pre),
            (state, key), None, length=n)
        return state, key, out

    # Static-length scan, jitted once per chunk size (full chunk + remainder).
    scan_jit = jax.jit(_scan_chunk, static_argnums=0)

    def _scan_chunk_unified(n, params, state, tables, key, kits_mat_arg=None,
                            tray=None):
        # Unified twin of `_scan_chunk`: same explicit scan args (kits
        # matrix + reset tray threaded, never closure constants), one
        # fixed-H scan, then the boot forward on the carry state_T
        # inside the same jit/pmap so pmap shards boot per device.
        # `tray=None` falls back to the scan's starting state (the
        # rollout-aligned tray the drivers pass when no explicit tray
        # was supplied).
        if tray is None:
            tray = state
        # Traced absorb bound from tray+tables (w51-unifieds2fix): host
        # int + refusal when concrete, traced scalar under jit/pmap.
        # Self-play absorbs nothing, so the derivation is skipped.
        enemy_bound = _scan_enemy_bound(cfg, tray, tables) \
            if opponent != "self" else 0
        pre = (_heuristic_precompute(tables)
               if opponent in ("heuristic", "empirical") else None)
        (state, key), out = jax.lax.scan(
            unified_body_fn(params, tables, tray, kits_mat_arg, pre,
                            enemy_bound),
            (state, key), None, length=n)
        boot_value, boot_phi_comp, boot_team = _boot_stamps(
            state, params, tables)
        return state, key, out, boot_value, boot_phi_comp, boot_team

    scan_jit_unified = jax.jit(_scan_chunk_unified, static_argnums=0)

    def chunked(params, state0, tables, key, chunk: int = 100,
                reset_state=None):
        """Single-device rollout that stops once every board is done.

        Measured 84-93% of the fixed-length scan is post-fight padding. The
        chunk loop ends early when all boards are done; the trajectory is
        zero-padded back to `length` with done_before=1 rows, which the loss
        masks out (valid = ~done_before & learned), so training semantics are
        unchanged. One host sync per chunk (100 steps) is the only cost.

        Under `--gather-active` (make_rollout's `gather_active` gate,
        resolved from `cfg.gather_active` when omitted) the pad-back stops
        at the next chunk-multiple instead of `length` (`_padback_length`):
        the gather drops those done_before=1 rows anyway, and the PBRS
        GAE carry reset on a trailing done row is identical to the
        scan's initial carry, so collected/valid rows are unchanged.
        """
        if _unified_on():
            # Unified: one static-H scan, no 100-chunk host loop, no
            # pad-back (COLLECTOR §(b)). `chunk` is ignored flag-on.
            horizon = _horizon()
            tray = _tray_for(state0, reset_state)
            _refuse_unbounded_enemy_absorb(cfg, tray, tables, opponent)
            state, _key, out, boot_value, boot_phi_comp, boot_team = \
                scan_jit_unified(horizon, params, state0, tables, key,
                                 kits_mat, tray)
            out = dict(out)
            _stamp_final(out, state, cfg)
            out["boot_value"] = boot_value
            out["boot_phi_comp"] = boot_phi_comp
            out["boot_team"] = boot_team
            out["episodes_done"] = jnp.sum(
                out["seg_end"], axis=0).astype(jnp.int32)
            out["sim_steps"] = np.asarray(horizon, dtype=np.int32)
            return out
        state = state0
        outs = []
        t = 0
        while t < length:
            n = min(chunk, length - t)
            state, key, out = scan_jit(n, params, state, tables, key, kits_mat)
            outs.append(out)
            t += n
            # The one remaining host sync per chunk: the early-exit check.
            if bool(np.all(np.asarray(state["done"]))):
                break
        # Device-resident stacking (w47): concat/pad stay on the device as
        # jax arrays for `prepare_batch`/PPO; no NumPy round-trip of the
        # [T,B,...] trajectory between rollout and the loss.
        if len(outs) == 1:
            out = dict(outs[0])
        else:
            out = {k: jnp.concatenate([o[k] for o in outs], axis=0)
                   for k in outs[0]}
        sim_steps = t
        target = _padback_length(sim_steps, length, chunk, _padback_on())
        if sim_steps < target:
            pad = target - sim_steps
            for k, v in list(out.items()):
                shape = (pad,) + v.shape[1:]
                zeros = (jnp.ones(shape, dtype=bool) if k == "done_before"
                         else jnp.zeros(shape, dtype=v.dtype))
                out[k] = jnp.concatenate([v, zeros], axis=0)
        _stamp_final(out, state, cfg)
        out["sim_steps"] = np.asarray(sim_steps, dtype=np.int32)
        return out

    # pmap chunked rollout: the same `_scan_chunk` scan and the same
    # break/pad loop as `chunked`, driven over sharded `[D, B, ...]` inputs.
    # The scan itself is not restructured; only the driver gains a device
    # axis, and the done check syncs once per chunk across every device.
    _pmap_chunk_fns: Dict[int, Any] = {}
    _pmap_unified_fns: Dict[int, Any] = {}

    def pmap_chunked(params, state0, tables, key, chunk: int = 100,
                     reset_state=None):
        if _unified_on():
            # Unified pmap: one static-H pmap scan; the reset tray rides
            # `run_chunk`'s in_axes as a sharded arg beside state (the
            # dev_state0 pattern), boot stamps computed per shard inside
            # `_scan_chunk_unified`. No host loop, no pad-back.
            horizon = _horizon()
            tray = _tray_for(state0, reset_state)
            _refuse_unbounded_enemy_absorb(cfg, tray, tables, opponent)

            def run_chunk_unified(params_, state_, tables_, key_, tray_):
                fn = _pmap_unified_fns.get(horizon)
                if fn is None:
                    fn = jax.pmap(
                        lambda p, s, t, k, km, tr, _n=horizon:
                            _scan_chunk_unified(_n, p, s, t, k, km, tr),
                        axis_name="data",
                        in_axes=(None, 0, 0, 0, None, 0))
                    _pmap_unified_fns[horizon] = fn
                return fn(params_, state_, tables_, key_, kits_mat, tray_)

            state, _key, out, boot_value, boot_phi_comp, boot_team = \
                run_chunk_unified(params, state0, tables, key, tray)
            out = dict(out)
            _stamp_final(out, state, cfg)
            out["boot_value"] = boot_value
            out["boot_phi_comp"] = boot_phi_comp
            out["boot_team"] = boot_team
            out["episodes_done"] = jnp.sum(
                out["seg_end"], axis=1).astype(jnp.int32)
            out["sim_steps"] = np.asarray(horizon, dtype=np.int32)
            return out
        def run_chunk(n, params_, state_, tables_, key_):
            fn = _pmap_chunk_fns.get(n)
            if fn is None:
                # Kits matrix is a replicated pmap argument (`in_axes=None`
                # broadcasts the one device-resident matrix to every
                # device), never a closure constant in the compiled scan.
                fn = jax.pmap(
                    lambda p, s, t, k, km, _n=n: _scan_chunk(_n, p, s, t, k, km),
                    axis_name="data", in_axes=(None, 0, 0, 0, None))
                _pmap_chunk_fns[n] = fn
            return fn(params_, state_, tables_, key_, kits_mat)

        state = state0
        outs = []
        t = 0
        while t < length:
            n = min(chunk, length - t)
            state, key, out = run_chunk(n, params, state, tables, key)
            outs.append(out)
            t += n
            if bool(np.all(np.asarray(state["done"]))):
                break
        # Device-resident stacking, as in `chunked` above (axis 1 is time
        # for the [D,T,B,...] pmap trajectory).
        if len(outs) == 1:
            out = dict(outs[0])
        else:
            out = {k: jnp.concatenate([o[k] for o in outs], axis=1)
                   for k in outs[0]}
        sim_steps = t
        target = _padback_length(sim_steps, length, chunk, _padback_on())
        if sim_steps < target:
            pad = target - sim_steps
            for k, v in list(out.items()):
                shape = (v.shape[0], pad) + v.shape[2:]
                zeros = (jnp.ones(shape, dtype=bool) if k == "done_before"
                         else jnp.zeros(shape, dtype=v.dtype))
                out[k] = jnp.concatenate([v, zeros], axis=1)
        _stamp_final(out, state, cfg)
        out["sim_steps"] = np.asarray(sim_steps, dtype=np.int32)
        return out

    return rollout, chunked, pmap_chunked


def _make_eval_body_fn(cfg: Config, opponent: str, player: str, blind: tuple,
                       token_model: bool = False):
    """`make_body(params, tables) -> scan body` for one eval step, shared by
    the fixed-length and chunked eval rollouts below so the two cannot drift."""
    def make_body(params, tables):
        # Same acting-actor slicing as `make_rollout` (see `_policy_logits`):
        # sequential heads on the acting row only, heuristic reuses the
        # masks/precomputed bundle instead of recomputing them per step.
        # The bundle is a function of the tables only, so it is built once
        # per scan/chunk here instead of once per micro-step in the body.
        pre = _heuristic_precompute(tables) if opponent == "heuristic" else None
        def body(carry, _):
            state, key = carry
            k1, k2 = jax.random.split(key)
            masks = action_masks(state, tables, cfg)
            if player == "random":
                chosen = sample_random_actions(k1, masks, cfg)
            else:
                if token_model:
                    toks = token_builder.build_tokens_from_state(state, tables, cfg)
                    logits = _token_policy_logits(params, toks, state, cfg)
                else:
                    # w52-perf: observe only on the one branch that
                    # reads it (legacy learned/greedy) -- the random
                    # and token branches above never consumed obs,
                    # and observe is pure (no RNG), so deferring it
                    # cannot move any action.
                    obs, glob, amask = observe(state, tables, cfg,
                                               blind=blind)
                    logits = _policy_logits(params, obs, glob, amask, state, cfg)
                _use_dest = (bool(getattr(cfg, "dest_cell", False))
                             and "dest" in masks and "dest" in logits)
                chosen = (model.greedy_actions(logits, masks, cfg,
                                               dest_cell=_use_dest) if player == "greedy"
                          else sample_actions(k1, logits, masks, cfg))
            if opponent == "random":
                other = sample_random_actions(k2, masks, cfg)
            elif opponent == "heuristic":
                other = _heuristic_actions(state, tables, cfg, masks=masks,
                                           precomputed=pre)
            else:
                other = None
            if other is not None:
                use_other = state["acting_team"] == 1
                acts = {k: jnp.where(use_other[:, None], other[k], chosen[k])
                        for k in ("move", "spell", "target")}
                if "dest" in chosen and "dest" in other:
                    acts = {**acts, "dest": jnp.where(
                        use_other[:, None], other["dest"], chosen["dest"])}
                elif "dest" in chosen:
                    _cell = state.get("cell",
                                      jnp.full_like(state["team"], -1))
                    acts = {**acts, "dest": jnp.where(
                        use_other[:, None],
                        _dest_raw_from_abs(_cell, _cell), chosen["dest"])}
            else:
                acts = chosen
            state = step(state, acts, tables, cfg, key=k2)
            return (state, k2), None
        return body
    return make_body


def make_eval_rollout(cfg: Config, length: int, opponent: str = "random",
                      player: str = "learned", blind: tuple = (),
                      token_model: bool = False):
    """A player policy (learned or uniform-random) against a fixed opponent."""
    make_body = _make_eval_body_fn(cfg, opponent, player, blind,
                                   token_model=token_model)

    def rollout(params, state0, tables, key):
        (state, _), _ = jax.lax.scan(make_body(params, tables), (state0, key),
                                     None, length=length)
        return state
    return rollout


def make_eval_chunked_rollout(cfg: Config, length: int, opponent: str = "random",
                              player: str = "learned", blind: tuple = (),
                              token_model: bool = False):
    """Chunked early-exit eval: the training rollout's scan/break loop.

    Same per-chunk jitted scan as `make_rollout.chunked`, stopped once every
    board is done instead of running the full fixed scan (480 micro-steps in
    the sequential entry config, most of it post-fight padding). The key
    threading inside each chunk is identical to the fixed scan, and done
    boards are frozen by `step`, so the returned final state (winner/hp/
    round) is the fixed scan's state at the all-done point. One host sync
    per chunk; the returned callable is the python driver, not jitted.
    """
    make_body = _make_eval_body_fn(cfg, opponent, player, blind,
                                   token_model=token_model)

    def _scan_chunk(n, params, state, tables, key):
        (state, key), _ = jax.lax.scan(make_body(params, tables), (state, key),
                                       None, length=n)
        return state, key

    scan_jit = jax.jit(_scan_chunk, static_argnums=0)

    def chunked(params, state0, tables, key, chunk: int = 100):
        state = state0
        t = 0
        while t < length:
            n = min(chunk, length - t)
            state, key = scan_jit(n, params, state, tables, key)
            t += n
            if bool(np.all(np.asarray(state["done"]))):
                break
        return state
    return chunked


def _make_eval_chunked_rollout_with_player(cfg: Config, length: int,
                                           opponent: str, blind: tuple,
                                           player: str,
                                           token_model: bool = False):
    """`make_eval_chunked_rollout(..., player=player)`, wrapper-tolerant.

    External wrappers of `make_eval_chunked_rollout` that predate the
    `player` kwarg (test recorders patching the module attribute) would
    raise TypeError on the greedy construction; detect the parameter
    instead and fall back to their legacy (sampled) rollout so such
    wrappers keep recording the evals they always recorded. The real
    factory always accepts `player`. `token_model` rides the same
    detection: a wrapper that predates it is constructed without it
    (legacy sampled behaviour, exactly as for `player`).
    """
    make = make_eval_chunked_rollout
    try:
        params = inspect.signature(make).parameters
    except (TypeError, ValueError):
        params = {}
    _varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                 for p in params.values())
    kwargs = {}
    if "player" in params or _varkw:
        kwargs["player"] = player
    if token_model and ("token_model" in params or _varkw):
        kwargs["token_model"] = token_model
    return make(cfg, length, opponent=opponent, blind=blind, **kwargs)


def make_baseline_rollout(cfg: Config, length: int):
    """Both sides on the scripted opponent: the environment's fair-fight rate."""
    def rollout(state0, tables):
        pre = _heuristic_precompute(tables)
        def body(state, _):
            return step(state, _heuristic_actions(state, tables, cfg,
                                                  precomputed=pre),
                        tables, cfg), None
        state, _ = jax.lax.scan(body, state0, None, length=length)
        return state
    return jax.jit(rollout)


def make_baseline_chunked_rollout(cfg: Config, length: int):
    """Chunked early-exit baseline: same loop as the chunked eval rollout.

    Deterministic (no key in the body), so chunk boundaries cannot change
    the trajectory; the loop just stops once every board is done.
    """
    def _scan_chunk(n, state, tables):
        pre = _heuristic_precompute(tables)
        def body(state, _):
            return step(state, _heuristic_actions(state, tables, cfg,
                                                  precomputed=pre),
                        tables, cfg), None
        state, _ = jax.lax.scan(body, state, None, length=n)
        return state

    scan_jit = jax.jit(_scan_chunk, static_argnums=0)

    def chunked(state0, tables, chunk: int = 100):
        state = state0
        t = 0
        while t < length:
            n = min(chunk, length - t)
            state = scan_jit(n, state, tables)
            t += n
            if bool(np.all(np.asarray(state["done"]))):
                break
        return state
    return chunked


def _compute_baseline_row(cfg: Config, length: int, state0, tables,
                          group_np, boss_np, first_np) -> Dict[str, Any]:
    """The uncached params-free baseline: both sides on the heuristic.

    `group_np`/`boss_np`/`first_np` are the full-corpus board-grouping
    arrays `train()` derives from spec/state0 (passed in so the caller
    derives them once and reuses them for rollout/eval metrics). This is
    the exact computation the pre-cache `train()` inlined; the caller
    wraps it in `_cached_baseline_row`.
    """
    baseline = make_baseline_chunked_rollout(cfg, length)(state0, tables)
    bw = np.asarray(baseline["winner"])
    baseline_row = {
        "baseline_heuristic_player_win": float((bw == 0).mean()),
        "baseline_heuristic_enemy_win": float((bw == 1).mean()),
        "baseline_heuristic_draw": float((bw == 2).mean()),
        "baseline_rounds": float(np.asarray(baseline["round"]).mean()),
    }
    for group_size in range(1, cfg.enemies + 1):
        baseline_row[f"baseline_heuristic_player_win_group{group_size}"] = \
            _win_rate(group_np == group_size, bw)
    baseline_row["baseline_heuristic_player_win_boss"] = _win_rate(boss_np, bw)
    baseline_row["baseline_heuristic_player_win_non_boss"] = _win_rate(~boss_np, bw)
    baseline_row["baseline_heuristic_player_win_first"] = _win_rate(first_np == 0, bw)
    baseline_row["baseline_heuristic_player_win_second"] = _win_rate(first_np == 1, bw)
    # Denominators, so a bucket's win rate is not read as stronger than it is:
    # 17.8% over 9 boards and 17.8% over 900 are different facts.
    baseline_row["baseline_boards"] = int(len(bw))
    baseline_row["baseline_boards_boss"] = int(boss_np.sum())
    baseline_row["baseline_boards_first"] = int((first_np == 0).sum())
    baseline_row["baseline_boards_second"] = int((first_np == 1).sum())
    for group_size in range(1, cfg.enemies + 1):
        baseline_row[f"baseline_boards_group{group_size}"] = int(
            (group_np == group_size).sum())
    return baseline_row


def shaped_terminal_reward(winner, acting_team, final_hp=None, cfg: Optional[Config] = None,
                           final_max_hp=None, final_erosion_total=None,
                           pbrs_terminal: bool = False):
    """Training-only terminal return: cap-draw partial credit (w49-stubbornfix2).

    `env.terminal_reward` is untouched (eval/heuristic semantics keep
    winner==2 at 0); this shaping lives only in `prepare_batch`, the one
    place PPO returns are built. The env conflates two winner==2 endings
    and `final_hp` separates them exactly:

    * cap/timeout -- both teams still have a living actor at the end, so
      nobody was killed: partial credit
      `clamp(acting_hp_frac - other_hp_frac, -1, 0)` when `final_max_hp`
      is available, where each side's fraction is its fighters' summed
      final HP over summed EFFECTIVE max HP (per-actor slots only;
      summon pools are a separate env field and are excluded).
      Effective means `max(final_max_hp - final_erosion_total, 1)` per
      fighter when `final_erosion_total` is carried and `cfg.erosion`
      is on (`w49-erosionvalue`; real rollouts always carry it via
      `_stamp_final`) -- the same ceiling obs `hp_ratio` reads, so
      erosion progress moves this credit instead of being invisible
      behind base-max denominators. Absent erosion, or
      `cfg.erosion=False`, the denominator is `final_max_hp` verbatim
      and the fraction is bit-identical to the pre-erosion pin. For
      the trained player (team 0) this is exactly
      `clamp(player_hp_frac - enemy_hp_frac, -1, 0)`; team 1 mirrors it,
      keeping self-play symmetric. ~90% of stubborn non-wins are cap
      draws (e.g. 81% enemy HP left): the old flat -1 gave those episodes
      no gradient distinguishing a near-kill from a stall, while this
      credit is still <= 0 and strictly better only by HP margin
      actually banked. Without `final_max_hp` the fractions are
      unknowable and the legacy flat -1 stands (real rollouts always
      carry `final_max_hp`; direct legacy callers keep the old pin).
    * mutual death -- no living actor on either side (simultaneous trade,
      reflect/DoT double-kill): 0, unchanged. Both sides did kill the
      other; that is a genuine draw, not a stall, and scoring it -1 would
      punish lines that secure the kill while dying.
    * elimination (winner 0/1) and unfinished (winner -1, rollout horizon
      exhausted without a kill): env semantics (+1 acting team wins, else
      -1), which already scores an unfinished episode as a loss.

    In heuristic-opponent training only player-team (team 0) steps are
    valid. Without `final_hp`/`cfg` the cap-vs-mutual split is unknowable
    and the env return is returned unchanged (real rollouts always carry
    final_hp). No other shaping is added; GAE/returns are untouched
    beyond this terminal value.

    PBRS terminal ordering (`pbrs_terminal=True`, only passed by
    `prepare_batch` under `--pbrs`; default False keeps every legacy
    pin above bit-identical -- existing test suites pass unchanged).
    All training terminal returns are SHIFTED +1.0 so every outcome
    is >= 0: with negative returns, boundary gamma<1 would discount
    negatives toward 0 and pay a survival bonus (a 50%-progress loss
    at round 10, -0.70*0.99**10 = -0.633, would lose to a zero-
    progress stall draw at round 60, -0.90*0.99**60 = -0.492).
    Shifted, discounting strictly rewards faster wins and earlier
    damage (0.30*0.99**10 = +0.271 > 0.10*0.99**60 = +0.055). With
    `enemy_eff_frac` the acting team's opposing pooled effective-HP
    fraction (same effective denominators as the cap partial above)
    and progress p = 1 - enemy_eff_frac:

    * win: 2.0;
    * cap draw (winner 2, both alive): `0.10 + 0.6*p` in [0.10,
      0.70] -- a zero-progress stall draw pays exactly 0.10, so any
      death with p > 1/6 (0.6p > 0.10) strictly beats stalling;
    * elimination loss (winner is the opposing team, acting team
      dead, enemy alive): `0.6*p` in [0, 0.60] -- zero progress
      pays exactly 0.0, 70% progress pays 0.42;
    * mutual death: 1.0 (env 0 shifted; sits between the draw band
      max 0.70 and the win 2.0 -- a genuine trade outranks any
      cap draw but not a win);
    * unfinished (winner -1): 0.0 (env -1 shifted).

    Without `final_max_hp` the fractions are unknowable and the
    legacy values above stand even under the flag. Strict canonical
    chain pinned in test_pbrs: win (2.0) > high-progress loss (0.57
    at 95% progress) > zero-progress stall draw (0.10) >
    zero-progress death (0.0). The loss and cap-draw bands still
    overlap at high progress (a near-kill cap draw approaches
    0.70, above any loss): the ordering is strict on the canonical
    scenarios, by design of the stated bands.
    """
    base = terminal_reward(winner, acting_team)
    if final_hp is None or cfg is None:
        return base
    final_hp = jnp.asarray(final_hp)
    player_alive = jnp.any(final_hp[..., :cfg.allies] > 0, axis=-1)
    enemy_alive = jnp.any(final_hp[..., cfg.allies:] > 0, axis=-1)
    cap_draw = (jnp.asarray(winner) == 2) & player_alive & enemy_alive
    if final_max_hp is None:
        return jnp.where(cap_draw, jnp.float32(-1.0), base).astype(jnp.float32)
    # Effective denominators (see docstring): a no-op returning the
    # array verbatim when erosion is absent or `cfg.erosion=False`.
    final_max_hp = _effective_max_hp(final_max_hp, final_erosion_total, cfg)

    def _frac(hp, max_hp):
        denom = jnp.sum(max_hp, axis=-1)
        return jnp.sum(hp, axis=-1) / jnp.where(denom > 0, denom, 1.0)

    player_frac = _frac(final_hp[..., :cfg.allies], final_max_hp[..., :cfg.allies])
    enemy_frac = _frac(final_hp[..., cfg.allies:], final_max_hp[..., cfg.allies:])
    player_partial = jnp.clip(player_frac - enemy_frac, -1.0, 0.0)
    enemy_partial = jnp.clip(enemy_frac - player_frac, -1.0, 0.0)
    partial = jnp.where(jnp.asarray(acting_team) == 0,
                        player_partial, enemy_partial)
    legacy = jnp.where(cap_draw, partial, base).astype(jnp.float32)
    if not pbrs_terminal:
        return legacy
    # PBRS terminal ordering (see docstring): progress-scaled loss and
    # cap-draw bands; wins, mutual death and unfinished horizons keep
    # the env base exactly.
    acting = jnp.asarray(acting_team)
    winner_arr = jnp.asarray(winner)
    acting_alive = jnp.where(acting == 0, player_alive, enemy_alive)
    opp_alive = jnp.where(acting == 0, enemy_alive, player_alive)
    opp_frac = jnp.where(acting == 0, enemy_frac, player_frac)
    elim_loss = ((winner_arr == 0) | (winner_arr == 1)) & (winner_arr != acting) \
        & opp_alive & ~acting_alive
    progress = jnp.float32(1.0) - opp_frac
    loss_value = jnp.float32(0.6) * progress
    cap_value = jnp.float32(0.10) + jnp.float32(0.6) * progress
    # +1 shift (see docstring): win 2.0, mutual death 1.0, unfinished
    # 0.0 fall out of the env base; only cap/loss use the bands above.
    shifted_base = base + jnp.float32(1.0)
    return jnp.where(cap_draw, cap_value,
                     jnp.where(elim_loss, loss_value,
                               shifted_base)).astype(jnp.float32)


def _pbrs_gamma(team, done_before, sequential: bool, flips=None):
    """Per-transition discount gamma_t [T,B] (boundary-only discount).

    Legacy team mode: 0.99 on every step (0.99**120 ~ 0.30 over a
    maximal 120-step team-mode episode). Sequential mode: 0.99 only
    where the acting team flips between step t and t+1 (a team-turn
    boundary, read straight off the traj `team` sequence), 1.0 on
    intra-turn micro-steps -- a naive per-micro-step 0.99 would give
    0.99**1200 ~ 5.7e-6 and crush the terminal signal. Both modes
    therefore discount the terminal reward by the same ~0.30 over a
    maximal episode (<=120 flips / <=120 steps).

    `flips` (exact per-row acting-team flip stamps from the unified
    collector, S2): sequential mode ONLY -- gamma = 0.99**flips --
    so a collected transition spanning a whole absorbed enemy turn
    (learned micro + enemy micros = 2 flips) discounts exactly
    0.99**2 instead of relying on the <=1-flip inference above.
    Chosen semantics: in team mode a stamp is IGNORED and the legacy
    per-step inference is returned byte-identical (team steps are
    whole turns, flips are defined only for sequential collected
    transitions, and train() refuses unified+team in S3 anyway)."""
    team = jnp.asarray(team)
    if not sequential:
        return jnp.full(team.shape, jnp.float32(PBRS_GAMMA_STEP),
                        dtype=jnp.float32)
    if flips is not None:
        return (jnp.float32(PBRS_GAMMA_STEP)
                ** jnp.asarray(flips, dtype=jnp.int32)).astype(jnp.float32)
    is_team0 = team == 0
    flip_next = jnp.concatenate(
        [is_team0[1:] != is_team0[:-1],
         jnp.zeros((1,) + team.shape[1:], dtype=bool)], axis=0) \
        if team.shape[0] else jnp.zeros_like(is_team0)
    return jnp.where(flip_next, jnp.float32(PBRS_GAMMA_STEP),
                     jnp.float32(1.0)).astype(jnp.float32)


def _pbrs_shaping_rewards(phi, team, done_before, learned=None, gamma=1.0,
                          phi_comp=None):
    """PBRS shaping rewards F_t [T,B], acting-team relative.

    F_t = gamma_t * Phi_{a_t}(s_{t+1}) - Phi_{a_t}(s_t), where a_t is
    step t's acting team and Phi_a is that team's asymmetric
    potential. With `phi_comp` [T,B,4] both frames are rebuilt from
    components (done rows read potential 0); without it, `phi` is the
    team-0 scalar and the team-1 frame falls back to its negation
    (hand-built fixtures only -- real collectors stamp components).
    The next potential is pinned to 0 beyond an episode end: the row
    after a done row, and the sentinel past the last row, both read 0
    regardless of any padding stored there. Hence at gamma=1 for a
    single-acting-team episode the rewards telescope exactly:
    sum_t F_t = -Phi(s_0). At the boundary discount they telescope
    only approximately, by design. Zero on done rows and on
    non-learned (opponent) transitions -- shaping crosses no done or
    opponent gap."""
    phi = jnp.asarray(phi, dtype=jnp.float32)
    team = jnp.asarray(team)
    done_before = jnp.asarray(done_before, dtype=bool)
    if phi.shape[0] == 0:
        return jnp.zeros_like(phi)
    if phi_comp is not None:
        phi0, phi1 = _potentials_from_components(
            jnp.asarray(phi_comp, dtype=jnp.float32))
    else:
        phi0 = phi
        phi1 = -phi
    phi0 = jnp.where(done_before, jnp.float32(0.0), phi0)
    phi1 = jnp.where(done_before, jnp.float32(0.0), phi1)
    is0 = team == 0
    phi_t = jnp.where(is0, phi0, phi1)
    tail = jnp.zeros((1,) + phi.shape[1:], dtype=phi.dtype)
    phi0_next = jnp.concatenate([phi0[1:], tail], axis=0)
    phi1_next = jnp.concatenate([phi1[1:], tail], axis=0)
    next_done = jnp.concatenate(
        [done_before[1:],
         jnp.ones((1,) + done_before.shape[1:], dtype=bool)], axis=0)
    phi0_next = jnp.where(next_done, jnp.float32(0.0), phi0_next)
    phi1_next = jnp.where(next_done, jnp.float32(0.0), phi1_next)
    phi_next = jnp.where(is0, phi0_next, phi1_next)
    gamma_t = jnp.asarray(gamma, dtype=jnp.float32)
    rewards = gamma_t * phi_next - phi_t
    rewards = jnp.where(done_before, jnp.float32(0.0), rewards)
    if learned is not None:
        rewards = jnp.where(jnp.asarray(learned, dtype=bool),
                            rewards, jnp.float32(0.0))
    return rewards.astype(jnp.float32)


def _pbrs_gae_returns(phi, value, team, done_before, learned, terminal_ret,
                      lam: float = 0.95, sequential: bool = False,
                      phi_comp=None, flips=None, seg_end=None,
                      boot_value=None, boot_team=None, boot_phi_comp=None):
    """GAE returns ret_t = A_t + V_t [T,B] for the PBRS path (mandatory
    lambda < 1: lambda=1 Monte-Carlo would telescope the shaping
    rewards away into a constant -Phi(s_0) offset on every return).

    The recursion runs over ACTIVE LEARNED steps only
    (`learned & ~done_before`): intervening enemy micro-steps are
    folded into the preceding learned transition s_t -> s_{next
    learned} -- its shaping reads Phi at the next learned pre-state
    (enemy damage during the gap included), its discount is the
    product of the per-original-step boundary gammas over the gap,
    and lambda decays once per learned step, never across padding
    or enemy turns. The acting-relative shifted terminal reward is
    injected once at the last learned step of each episode segment,
    where F = -Phi(s_last) exactly (terminal potential Phi(s_term)
    = 0 by construction, never gamma*Phi(s_term) with a nonzero raw
    terminal potential). delta_t = r_t + gamma_fold * V(s_{next
    learned}) - V(s_t) is formed in the fixed team-0 frame -- r, V
    and A are sign-flipped by `team[t]`, so V bootstraps in step t's
    frame across team flips (self-play) -- and the recursion is cut
    at every episode end: done rows reset the carry, so no advantage
    mass leaks across a `done_before` boundary. Non-learned and done
    rows emit ret=0 (masked out of the loss regardless).

    Unified-collector plumbing (all optional, every default None =
    legacy behavior bit-identical): `flips` feeds `_pbrs_gamma`;
    `seg_end` [T,B] stamps the LAST row of each segment (on the row,
    unlike `done_before` which stamps the first row after), so the
    cut applies to the INBOUND carry at a seg_end row
    (`has_next &= ~seg_end_t` -- terminal injection via the caller's
    `terminal_ret` (= seg_term) and no value/advantage look-ahead
    across the boundary), while the outbound carry to the previous
    (same-segment) row is preserved; an INACTIVE seg_end row
    (terminal-only empty segment) additionally resets the outbound
    carry, exactly like a legacy done row. Bootstrap: when seg_end
    AND boot_value/boot_team are given, the reverse-scan init per
    column is `has_next = active[-1] & ~seg_end[-1]`,
    `val_next = boot_sign*boot_value` (team-0 frame, as `v0` below)
    and `phi*_next` from `_potentials_from_components(boot_phi_comp)`
    (zeros when `boot_phi_comp` is None); any boot param absent (or
    seg_end absent) leaves the init exactly the legacy zeros. Carry
    shapes stay [B], so the scan stays shape-stable."""
    phi = jnp.asarray(phi, dtype=jnp.float32)
    value = jnp.asarray(value, dtype=jnp.float32)
    team = jnp.asarray(team)
    done_before = jnp.asarray(done_before, dtype=bool)
    learned = jnp.asarray(learned, dtype=bool)
    terminal_ret = jnp.asarray(terminal_ret, dtype=jnp.float32)
    if phi.shape[0] == 0:
        return jnp.zeros_like(phi)
    sign = jnp.where(team == 0, jnp.float32(1.0), jnp.float32(-1.0))
    gamma_t = _pbrs_gamma(team, done_before, sequential, flips=flips)
    if phi_comp is not None:
        phi0, phi1 = _potentials_from_components(
            jnp.asarray(phi_comp, dtype=jnp.float32))
    else:
        phi0, phi1 = phi, -phi
    phi0 = jnp.where(done_before, jnp.float32(0.0), phi0)
    phi1 = jnp.where(done_before, jnp.float32(0.0), phi1)
    is0 = team == 0
    phi_act = jnp.where(is0, phi0, phi1)  # Phi_{a_t}(s_t) per row
    v0 = sign * value                     # value in team-0 frame
    active = learned & (~done_before)
    lam_f = jnp.float32(lam)
    zero_b = jnp.zeros_like(v0[0])
    one_b = jnp.ones_like(v0[0])
    if seg_end is not None:
        seg_end_b = jnp.asarray(seg_end, dtype=bool)
        cut_t_all = seg_end_b  # inbound cut at the stamped row itself
        done_t_all = seg_end_b & (~active)  # outbound reset: inactive only
    else:
        cut_t_all = jnp.zeros_like(done_before)
        done_t_all = done_before

    def _step(carry, xs):
        adv_next, val_next, phi0_next, phi1_next, gam_prod, has_next = carry
        (v_t0, phi0_t, phi1_t, phi_t_act, term_t, gam_t, sign_t,
         is0_t, active_t, done_t, cut_t) = xs
        # Folded discount to the next active step: this row's own
        # gamma times the product accumulated over enemy rows
        # between here and that step (reverse-accumulated below).
        gam_fold = gam_t * gam_prod
        # seg_end stamps THIS (segment-last) row: cut the inbound
        # carry here; legacy cut_t is all-False, so has_eff is
        # bit-identical to has_next off the unified path.
        has_eff = has_next & (~cut_t)
        phi_next_act = jnp.where(is0_t, phi0_next, phi1_next)
        shaping = jnp.where(has_eff,
                            gam_fold * phi_next_act - phi_t_act,
                            -phi_t_act)  # terminal: F = -Phi(s_last)
        reward_act = jnp.where(has_eff, shaping, shaping + term_t)
        delta = sign_t * reward_act \
            + jnp.where(has_eff, gam_fold * val_next,
                        jnp.float32(0.0)) - v_t0
        adv = delta + jnp.where(has_eff,
                                gam_fold * lam_f * adv_next,
                                jnp.float32(0.0))
        ret_out = jnp.where(active_t, sign_t * (adv + v_t0),
                            jnp.float32(0.0))
        new_adv = jnp.where(done_t, zero_b,
                            jnp.where(active_t, adv, adv_next))
        new_val = jnp.where(done_t, zero_b,
                            jnp.where(active_t, v_t0, val_next))
        new_phi0 = jnp.where(done_t, zero_b,
                             jnp.where(active_t, phi0_t, phi0_next))
        new_phi1 = jnp.where(done_t, zero_b,
                             jnp.where(active_t, phi1_t, phi1_next))
        new_gam = jnp.where(done_t, one_b,
                            jnp.where(active_t, one_b, gam_prod * gam_t))
        new_has = jnp.where(done_t, jnp.zeros_like(has_next),
                            jnp.where(active_t,
                                      jnp.ones_like(has_next), has_next))
        return (new_adv, new_val, new_phi0, new_phi1, new_gam,
                new_has), ret_out

    xs = (v0[::-1], phi0[::-1], phi1[::-1], phi_act[::-1],
          terminal_ret[::-1], gamma_t[::-1], sign[::-1], is0[::-1],
          active[::-1], done_t_all[::-1], cut_t_all[::-1])
    if (seg_end is not None and boot_value is not None
            and boot_team is not None):
        boot_sign = jnp.where(jnp.asarray(boot_team) == 0,
                              jnp.float32(1.0), jnp.float32(-1.0))
        val_init = boot_sign * jnp.asarray(boot_value, dtype=jnp.float32)
        has_init = active[-1] & (~seg_end_b[-1])
        if boot_phi_comp is not None:
            phi0_init, phi1_init = _potentials_from_components(
                jnp.asarray(boot_phi_comp, dtype=jnp.float32))
        else:
            phi0_init, phi1_init = zero_b, zero_b
        init = (zero_b, val_init, phi0_init, phi1_init, one_b, has_init)
    else:
        init = (zero_b, zero_b, zero_b, zero_b, one_b,
                jnp.zeros_like(v0[0], dtype=bool))
    if jax is not None:
        _, ret_rev = jax.lax.scan(_step, init, xs)
    else:
        carry = init
        rows = []
        for i in range(xs[0].shape[0]):
            carry, row = _step(carry, tuple(x[i] for x in xs))
            rows.append(row)
        ret_rev = jnp.stack(rows, axis=0) if rows else v0
    return ret_rev[::-1].astype(jnp.float32)


def _gather_active_batch(flat: Dict[str, jax.Array],
                         pmap: bool = False) -> Dict[str, jax.Array]:
    """Compact an already-flattened PPO batch to its valid (active) rows.

    Flag-on path only (see `prepare_batch`): advantages/returns have
    already been computed on the unflattened trajectory, so this helper
    only re-indexes rows. Every leaf in `flat` is per-row -- single
    device `[T*B, ...]`, pmap `[D, T*B, ...]` -- and is gathered by the
    same indices (time-major order preserved): `obs/glob/amask`, every
    `tok_*`, `move/spell/target[/dest]`, `logp/value/ret/valid`,
    `*_mask`, `actor_mask` and, on the single-device path where the
    flag-off flatten also emits them, `team/done_before/learned`. No
    leaf is metadata-broadcast: `winner`, `final_*`, `phi/phi_comp` and
    `sim_steps` never enter `flat` (they are consumed pre-gather to
    compute `ret`). A leaf that is not per-row raises instead of being
    silently broadcast, since a missed per-row field would corrupt the
    loss alignment and the minibatch permute alike.

    Single device: exact dense `[N_valid, ...]` with `valid` all-True
    (its gathered values). Pmap: ragged per-shard counts would break
    the uniform-shape grad pmap, so each shard is zero-padded to the
    uniform width `max_d N_valid_d` (one host sync of `valid` per call
    -- the indices/width must cross to the host either way); pad rows
    carry `valid=False` (zeros in every other field), so the masked
    reductions in `make_loss` give them exactly zero loss/gradient.
    """
    valid = np.asarray(flat["valid"])
    if not pmap:
        rows = int(valid.size)
        idx = np.flatnonzero(valid.reshape(-1))
        out = {}
        for key, value in flat.items():
            arr = jnp.asarray(value)
            if arr.ndim == 0 or arr.shape[0] != rows:
                raise ValueError(
                    f"gather-active: batch field {key!r} with shape "
                    f"{arr.shape} is not per-row [{rows}, ...]; refusing "
                    "to broadcast it silently")
            out[key] = arr[idx]
        return out
    if valid.ndim != 2:
        raise ValueError(
            f"gather-active: pmap valid must be [D, T*B], got shape "
            f"{valid.shape}")
    n_dev, rows = valid.shape
    idxs = [np.flatnonzero(valid[d]) for d in range(n_dev)]
    width = max((idx.size for idx in idxs), default=0)
    out = {}
    for key, value in flat.items():
        arr = jnp.asarray(value)
        if arr.ndim < 2 or arr.shape[0] != n_dev or arr.shape[1] != rows:
            raise ValueError(
                f"gather-active: pmap batch field {key!r} with shape "
                f"{arr.shape} is not per-row [{n_dev}, {rows}, ...]; "
                "refusing to broadcast it silently")
        chunks = []
        for d, idx in enumerate(idxs):
            chunk = arr[d, idx] if idx.size else arr[d, :0]
            missing = width - int(idx.size)
            if missing:
                chunk = jnp.concatenate(
                    [chunk, jnp.zeros((missing,) + arr.shape[2:],
                                       dtype=arr.dtype)], axis=0)
            chunks.append(chunk)
        out[key] = jnp.stack(chunks, axis=0)
    return out


def prepare_batch(traj: Dict[str, jax.Array], cfg: Config,
                  pbrs=None, gae_lambda=None,
                  gather_active=None) -> Dict[str, jax.Array]:
    """Flatten a rollout trajectory for `make_loss` (unchanged).

    Flag OFF (default; `pbrs` resolves from `cfg.pbrs` when a caller
    carries it there): returns are the legacy terminal broadcast from
    `shaped_terminal_reward`, bit-identical to the pre-PBRS code for
    every trajectory, phi or not -- existing pin suites pass
    unchanged. Flag ON (`--pbrs`): returns are `_pbrs_gae_returns`
    computed pre-flatten (mandatory GAE lambda in [0.90, 0.95],
    default 0.95; boundary-only discount from `_pbrs_gamma` keyed on
    `cfg.sequential_casts`) and emitted into the same flat["ret"],
    with the shaped terminal reward carrying the PBRS terminal
    ordering; `make_loss` (adv = ret - value, normalized) is
    untouched. A PBRS trajectory without a stamped `phi` reads
    Phi=0 (GAE over the terminal reward only); `phi_comp`, when
    stamped, supersedes the scalar for the asymmetric potential.

    `--gather-active` (default OFF; resolves from `cfg.gather_active`
    when a caller carries it there, mirroring `pbrs`): after `ret` is
    computed exactly as above -- PBRS GAE pre-flatten on `[T,B]`
    adjacency, legacy terminal broadcast likewise -- every per-row
    leaf of the flat batch is gathered by `valid = ~done_before &
    learned` into dense `[N_valid, ...]` (single device) or max-padded
    `[D, max_d N_valid_d, ...]` (pmap; pad rows `valid=False`, zero
    loss contribution -- see `_gather_active_batch`). Flag OFF returns
    the flattened dict untouched, byte-identical to the pre-flag code.
    Flag ON is semantics-identical, not bit-identical: the masked
    reductions in `make_loss` sum over `N_valid` rows instead of
    `T*B` (float32 reassociation only).

    Unified-collector stamps (S1 plumbing; keys absent on every
    legacy trajectory, so the paths above are untouched): when
    `seg_term` is present it replaces the shaped winner broadcast
    as `terminal_ret`, stamp keys (`flips/seg_end/seg_term/
    seg_winner/boot_*/episodes_done`) are excluded from the flat
    batch in both paths, and the PBRS call consumes flips/seg_end/
    boot stamps (pmap via `_tb` transposes / boot reshapes)."""
    if gather_active is None:
        gather_active = bool(getattr(cfg, "gather_active", False))
    if pbrs is None:
        pbrs = bool(getattr(cfg, "pbrs", False))
    if pbrs:
        gae_lambda = _validate_pbrs_flags(
            gae_lambda if gae_lambda is not None
            else getattr(cfg, "gae_lambda", PBRS_LAMBDA_DEFAULT))
    sequential = bool(getattr(cfg, "sequential_casts", False))
    if traj["team"].ndim == 3:
        # pmap trajectory: [D,T,B,...]. Each device owns one D slice and its own
        # T*B transitions, so the loss and gradient run per device and are
        # averaged with pmean.
        D, T, B = traj["team"].shape
        flat = {}
        for key, value in traj.items():
            if key.startswith("final_") or key in (
                    "winner", "team", "done_before", "learned", "sim_steps",
                    "phi", "phi_comp", "flips", "seg_end", "seg_term",
                    "seg_winner", "boot_value", "boot_phi_comp", "boot_team",
                    "episodes_done"):
                continue
            flat[key] = _merge_time_device(value)
        winner = jnp.broadcast_to(traj["winner"][:, None, :], (D, T, B))
        team = traj["team"]
        # final_hp is [D,B,N]; the leading-1 time axis broadcasts over T.
        final_hp = traj.get("final_hp")
        if final_hp is not None:
            final_hp = final_hp[:, None, :, :]
        final_max_hp = traj.get("final_max_hp")
        if final_max_hp is not None:
            final_max_hp = final_max_hp[:, None, :, :]
        # final_erosion_total is [D,B,N] like final_max_hp; absent on
        # gate-off/legacy trajectories, where shaped_terminal_reward
        # keeps the base denominators verbatim.
        final_erosion_total = traj.get("final_erosion_total")
        if final_erosion_total is not None:
            final_erosion_total = final_erosion_total[:, None, :, :]
        if "seg_term" in traj:
            # Unified stamps: per-segment terminal, already acting-
            # frame shaped; the legacy winner broadcast is unused.
            terminal_ret = jnp.asarray(traj["seg_term"], dtype=jnp.float32)
        else:
            terminal_ret = shaped_terminal_reward(
                winner, team, final_hp, cfg, final_max_hp=final_max_hp,
                final_erosion_total=final_erosion_total,
                pbrs_terminal=bool(pbrs))
        if pbrs:
            # Pre-flatten GAE over [D,T,B]: transpose to [T, D*B] columns
            # (each (device, board) column is an independent episode),
            # run the recursion, transpose back -- mirrors the pmap
            # merge above without leaking phi into the flat batch.
            phi_p = traj.get("phi")
            if phi_p is None:
                phi_p = jnp.zeros((D, T, B), dtype=jnp.float32)
            comp_p = traj.get("phi_comp")

            def _tb(x):
                return jnp.transpose(x, (1, 0, 2)).reshape(T, D * B)

            def _tb4(x):
                return jnp.transpose(x, (1, 0, 2, 3)).reshape(T, D * B, 4)

            def _tb_boot(x):
                # [D,B] boot stamps -> [D*B] columns, same (d, b)
                # column order _tb produces ([T, D*B]).
                return jnp.asarray(x).reshape(D * B)

            def _stamp(x):
                return None if x is None else _tb(x)

            boot_phi_p = traj.get("boot_phi_comp")
            ret_tb = _pbrs_gae_returns(
                _tb(phi_p), _tb(traj["value"]), _tb(team),
                _tb(traj["done_before"]), _tb(traj["learned"]),
                _tb(terminal_ret), lam=gae_lambda, sequential=sequential,
                phi_comp=None if comp_p is None else _tb4(comp_p),
                flips=_stamp(traj.get("flips")),
                seg_end=_stamp(traj.get("seg_end")),
                boot_value=(None if traj.get("boot_value") is None
                            else _tb_boot(traj["boot_value"])),
                boot_team=(None if traj.get("boot_team") is None
                           else _tb_boot(traj["boot_team"])),
                boot_phi_comp=(None if boot_phi_p is None
                               else jnp.asarray(boot_phi_p).reshape(D * B, 4)))
            ret = jnp.transpose(
                ret_tb.reshape(T, D, B), (1, 0, 2)).reshape(D, T * B)
        else:
            ret = terminal_ret.reshape(D, T * B)
        learned = _merge_time_device(traj["learned"])
        valid = (~_merge_time_device(traj["done_before"])) & learned
        flat["ret"] = ret
        flat["valid"] = valid
        flat["actor_mask"] = _merge_time_device(traj["actor_mask"])
        return _gather_active_batch(flat, pmap=True) if gather_active else flat

    T, B = traj["team"].shape
    flat = {}
    for key, value in traj.items():
        if key.startswith("final_") or key in (
                "phi", "phi_comp", "flips", "seg_end", "seg_term",
                "seg_winner", "boot_value", "boot_phi_comp", "boot_team",
                "episodes_done"):
            continue
        if key in ("obs", "glob", "amask") or key.startswith("tok_"):
            # `tok_*` (token-model trajectories): same leading
            # time*board flatten as obs; class_ids [T, B] flattens to
            # [T*B] through the empty trailing shape. Legacy
            # trajectories carry no tok_ keys, so this is inert there.
            flat[key] = value.reshape((T * B,) + value.shape[2:])
        elif key.endswith("_mask"):
            flat[key] = value.reshape((T * B,) + value.shape[2:])
        elif value.ndim == 2:
            flat[key] = value.reshape(T * B)
        elif value.ndim == 3:
            flat[key] = value.reshape((T * B,) + value.shape[2:])
    winner = jnp.broadcast_to(traj["winner"][None, :], (T, B))
    team = traj["team"]
    # final_hp is [B,N]; the leading-1 time axis broadcasts over T.
    final_hp = traj.get("final_hp")
    if final_hp is not None:
        final_hp = final_hp[None, :, :]
    final_max_hp = traj.get("final_max_hp")
    if final_max_hp is not None:
        final_max_hp = final_max_hp[None, :, :]
    # final_erosion_total is [B,N] like final_max_hp; absent on
    # gate-off/legacy trajectories, where shaped_terminal_reward
    # keeps the base denominators verbatim.
    final_erosion_total = traj.get("final_erosion_total")
    if final_erosion_total is not None:
        final_erosion_total = final_erosion_total[None, :, :]
    if "seg_term" in traj:
        terminal_ret = jnp.asarray(traj["seg_term"], dtype=jnp.float32)
    else:
        terminal_ret = shaped_terminal_reward(
            winner, team, final_hp, cfg, final_max_hp=final_max_hp,
            final_erosion_total=final_erosion_total, pbrs_terminal=bool(pbrs))
    if pbrs:
        phi_s = traj.get("phi")
        if phi_s is None:
            phi_s = jnp.zeros((T, B), dtype=jnp.float32)
        ret = _pbrs_gae_returns(
            phi_s, traj["value"], team, traj["done_before"],
            traj["learned"], terminal_ret,
            lam=gae_lambda, sequential=sequential,
            phi_comp=traj.get("phi_comp"), flips=traj.get("flips"),
            seg_end=traj.get("seg_end"),
            boot_value=traj.get("boot_value"),
            boot_team=traj.get("boot_team"),
            boot_phi_comp=traj.get("boot_phi_comp")).reshape(T * B)
    else:
        ret = terminal_ret.reshape(T * B)
    learned = traj["learned"].reshape(T * B)
    valid = (~traj["done_before"]).reshape(T * B) & learned
    flat["ret"] = ret
    flat["valid"] = valid
    flat["actor_mask"] = traj["actor_mask"].reshape((T * B, cfg.n_actors))
    return _gather_active_batch(flat) if gather_active else flat


def make_loss(cfg: Config, ent_coef: float = 0.01, token_model: bool = False):
    def loss_fn(params, batch):
        # S5: the dest factor joins only when cfg asks AND the batch
        # carries a stored dest/dest_mask AND params carry the head --
        # a legacy batch (or legacy params) scores the byte-identical
        # legacy loss, so resumed pre-S5 trajectories train clean.
        use_dest = (bool(getattr(cfg, "dest_cell", False))
                    and "dest" in batch and "dest_mask" in batch
                    and model.dest_head(params) is not None)
        if token_model:
            # Token loss recomputes from the stored tok_* trajectory
            # (the obs twin); factor_logp/masks below are the legacy
            # contract, shared unchanged.
            logits = model2.forward(
                params, model2.tokens_from_batch(batch), dest_cell=use_dest)
        else:
            logits = model.forward(params, batch["obs"], batch["glob"],
                                   batch["amask"], dest_cell=use_dest)
        actions = {"move": batch["move"], "spell": batch["spell"],
                   "target": batch["target"]}
        masks = {"move": batch["move_mask"], "spell": batch["spell_mask"],
                 "target": batch["target_mask"]}
        if use_dest:
            actions["dest"] = batch["dest"]
            masks["dest"] = batch["dest_mask"]
        logp, ent = model.factor_logp(logits, masks, actions, cfg,
                                      dest_cell=use_dest)
        valid = batch["valid"].astype(jnp.float32)
        adv = batch["ret"] - batch["value"]
        count = jnp.maximum(jnp.sum(valid), 1.0)
        mean = jnp.sum(jnp.where(valid > 0, adv, 0.0)) / count
        var = jnp.sum(jnp.where(valid > 0, (adv - mean) ** 2, 0.0)) / count
        adv = (adv - mean) / jnp.sqrt(var + 1e-6)
        actor = batch["actor_mask"] & (batch["valid"][:, None])
        actor_count = jnp.maximum(jnp.sum(actor.astype(jnp.float32)), 1.0)
        ratio = jnp.exp(logp - batch["logp"])
        clipped = jnp.clip(ratio, 0.8, 1.2)
        pg = -jnp.sum(jnp.where(
            actor, jnp.minimum(ratio * adv[:, None], clipped * adv[:, None]), 0.0
        )) / actor_count
        vf = jnp.sum(jnp.where(
            batch["valid"], (logits["value"] - batch["ret"]) ** 2, 0.0)) / count
        entropy = jnp.sum(jnp.where(actor, ent, 0.0)) / actor_count
        return pg + 0.5 * vf - ent_coef * entropy, {
            "pg": pg, "vf": vf, "entropy": entropy,
            "adv": jnp.mean(jnp.where(batch["valid"], adv, 0.0)),
        }
    return loss_fn


def make_grad_step(loss_fn):
    """Per-device loss/gradient, averaged across the pmap axis."""
    def step(params, batch):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, batch)
        loss = jax.lax.pmean(loss, "data")
        aux = jax.tree_util.tree_map(
            lambda value: jax.lax.pmean(value, "data"), aux)
        grads = jax.tree_util.tree_map(
            lambda value: jax.lax.pmean(value, "data"), grads)
        return (loss, aux), grads
    return step


def _cast_rate(traj: Dict[str, jax.Array], cfg: Config) -> float:
    # w52-perf: reduce on device, transfer two count scalars in one
    # sync. The old form pulled the full [T, B, N] spell + actor_mask
    # trajectory to the host (~31MB/iter at ENTRY shape) just to sum
    # them. Integer sums are exact, so the returned rate is identical.
    actor = jnp.asarray(traj["actor_mask"]).astype(bool)
    hit = (jnp.asarray(traj["spell"]) < cfg.spells) & actor
    vals = np.asarray(jnp.stack([jnp.sum(hit), jnp.sum(actor)]))
    if int(vals[1]) == 0:
        return 0.0
    return float(int(vals[0]) / int(vals[1]))


def train(args: argparse.Namespace) -> Dict[str, Any]:
    if args.hidden < 1 or args.layers < 0:
        raise ValueError("hidden must be positive and layers nonnegative")
    # Forced-pass absorption (default OFF): resolved once here and
    # threaded into this single construction -- the cfg object shared
    # by the train rollout (single-dev and pmap), every eval factory
    # and the baseline row below, so all see the same setting.
    cfg = Config(allies=args.allies, enemies=args.enemies,
                 max_rounds=args.max_rounds, spells=args.spells,
                 sequential_casts=bool(getattr(args, "sequential", False)),
                 stochastic_damage=bool(getattr(args, "stochastic_damage", False)),
                 absorb_forced_pass=_resolve_absorb_forced_pass(args),
                 dest_cell=bool(getattr(args, "dest_cell", False)))
    # Token model (default OFF = legacy `model.py` path bit-identical):
    # hand-built namespaces without the attribute read False.
    token_model = bool(getattr(args, "token_model", False))
    if token_model and getattr(args, "init", None):
        raise ValueError(
            "--token-model cannot warm-start from a legacy --init "
            "checkpoint: the token param tree shares no shapes with "
            "`model.py` (spike REPORT §6.8, no checkpoint compatibility); "
            "train the token model from scratch or drop --token-model")
    # PBRS resolved ONCE here (w51 S3): the same bool feeds the
    # lambda validation, the make_rollout factory (`pbrs=`, selecting
    # the in-scan seg_term ordering) and prepare_batch below -- no
    # divergent getattr/cfg resolutions between collector and GAE.
    pbrs_on = bool(getattr(args, "pbrs", False))
    if pbrs_on:
        _validate_pbrs_flags(getattr(args, "gae_lambda", PBRS_LAMBDA_DEFAULT))
    # Unified collector (default OFF = legacy chunked collector
    # bit-identical): validates sequential+pbrs+horizon and resolves
    # the horizon (None -> 256 flag-on; ignored flag-off).
    unified_collector, rollout_horizon = _resolve_unified_collector(
        args, bool(cfg.sequential_casts), pbrs_on)
    # Gather-active (default OFF): compact the PPO batch to valid rows
    # in prepare_batch (after returns are computed), so the learner
    # forwards/backwards only active rows. Orthogonal to --token-model
    # and --pbrs; hand-built namespaces without the attribute read False.
    gather_active = bool(getattr(args, "gather_active", False))
    eval_boards_mid = _resolve_eval_boards_mid(args)
    length = 2 * cfg.max_rounds
    if cfg.sequential_casts:
        # Worst-case micro-steps to the round cap: per round, both teams'
        # actors each take at most (move + casts + pass) micro-steps, and
        # casts are AP-bounded to ~2 typical. The *2 multiplier matches the
        # worst case at typical 2-cast turns without padding the scan far
        # past episode end (the previous (1+casts_per_turn) multiplier
        # padded every rollout ~1.7x and blew the trajectory-batch memory
        # that OOM'd the 24.5GiB gather at batch 1024).
        length = length * cfg.n_actors * 2
    tables, spec = load_encounters(Path(args.data), args.samples)
    # Empirical opponent setup (training rollouts only; eval/best-iter stay
    # heuristic-driven below so checkpoints remain comparable across runs).
    # `opponent_empirical.empirical_actions` gathers kits by
    # `tables["monster_id"]` x `tables["spell_ids"]`, so inject monster_id
    # from spec (zeros if the corpus carries none) plus the host-computed
    # per-actor `emp_has_kit` blend mask. A missing kits file -- or a corpus
    # with no spell_ids to gather by -- warns and falls back to the
    # heuristic opponent instead of failing the run.
    opponent = args.opponent
    kits_mat = None
    kits_path = None
    if opponent == "empirical":
        kits_path = Path(getattr(args, "empirical_kits", None)
                         or DEFAULT_EMPIRICAL_KITS)
        if "monster_id" in spec:
            tables["monster_id"] = spec["monster_id"]
        else:
            tables["monster_id"] = jnp.zeros(spec["hp"].shape, dtype=jnp.int32)
        if not kits_path.is_file():
            tables["emp_has_kit"] = jnp.zeros(spec["hp"].shape, dtype=bool)
            print(f"[empirical] kits file not found at {kits_path}; "
                  "falling back to heuristic opponent")
            opponent = "heuristic"
        elif "spell_ids" not in tables:
            tables["emp_has_kit"] = jnp.zeros(spec["hp"].shape, dtype=bool)
            print("[empirical] corpus carries no spell_ids; "
                  "falling back to heuristic opponent")
            opponent = "heuristic"
        else:
            kits_mat = _load_empirical_kits(kits_path)
            # Device tables + device kits: `_emp_has_kit` gathers on device
            # and only the small bool mask crosses to the host (H3).
            emp_has = _emp_has_kit(tables["monster_id"], kits_mat,
                                   tables["spell_ids"])
            tables["emp_has_kit"] = jnp.asarray(emp_has)
            print(f"[empirical] kits {kits_path} shape={tuple(kits_mat.shape)} "
                  f"actors_with_kit={int(emp_has.sum())}/{emp_has.size}")
            if not bool(emp_has.any()):
                # w52-perf: zero usable-kit coverage over the whole
                # corpus -> the blend in `_opponent_actions` picks
                # the heuristic leg on every actor, so the empirical
                # leg (its own internal `action_masks` recompute
                # included) is pure waste. Downgrade exactly like the
                # missing-kits branches above: actions bit-identical
                # (blend `where(False, emp, heur)` == heur, dest leg
                # included), and the empirical branch consumes no
                # surviving RNG (the rollout key returned to `step`
                # is the caller's split, never the opponent's).
                # Subset tables (oversample/shards) can only lose
                # coverage, never gain it, so the empty-corpus check
                # stays sound downstream.
                opponent = "heuristic"
                kits_mat = None
                print("[empirical] no actor carries a usable kit; "
                      "falling back to heuristic opponent")
    require_stochastic_tables(tables, cfg, source=str(args.data))
    slots = int(spec["hp"].shape[1])
    if slots != cfg.n_actors:
        # The architecture is permutation-invariant over actors, so the same weights run at any
        # party size -- which is exactly why a party arm was never trained: `Config` defaulted to
        # one ally, so every checkpoint on disk is a solo arm relabelled at evaluation time, and
        # `t_bias` (shape [spells, n_actors]) came out fresh zeros when the label changed.
        raise ValueError(
            f"{args.data} carries {slots} actor slots but --allies {cfg.allies} + "
            f"--enemies {cfg.enemies} asks for {cfg.n_actors}")
    kit_width = int(tables["spell_ap"].shape[2])
    if kit_width != cfg.spells:
        # The head can only name slots 0..spells-1 plus pass at `spells`, and step()
        # clamps an out-of-range gather to the kit's last column. Training a 4-wide
        # head on a 6-wide corpus would therefore report "pass" while reading the
        # fifth real spell's AP and damage, and never let the policy reach the sixth.
        raise ValueError(
            f"{args.data} carries {kit_width} spell columns but --spells is "
            f"{cfg.spells}; build the corpus with --slots {cfg.spells} or train with "
            f"--spells {kit_width}")
    if token_model:
        _inject_token_static_tables(tables, spec, Path(args.data))
    state0 = initial_state(spec, tables, cfg)
    blind = tuple(part for part in args.blind.split(",") if part)
    obs0, glob0, _ = observe(state0, tables, cfg, blind=blind)
    if token_model:
        # Fixed spike geometry (d128/L4/4heads); --hidden/--layers are
        # legacy-net knobs and do not resize the token trunk.
        params = model2.init_params(
            jax.random.PRNGKey(args.seed), cfg,
            dest_cell=bool(getattr(cfg, "dest_cell", False)))
        print(json.dumps({
            "token_model": True, "params": model2.param_count(params),
            "d_model": model2.D_MODEL, "layers": model2.LAYERS,
            "heads": model2.HEADS, "n_classes": model2.N_CLASSES,
            "dest_cell": bool(getattr(cfg, "dest_cell", False)),
            "feature_widths": token_builder.FEATURE_WIDTHS,
        }, sort_keys=True))
    else:
        params = model.init_params(jax.random.PRNGKey(args.seed), obs0.shape[-1],
                                   glob0.shape[-1], cfg,
                                   hidden=args.hidden, layers=args.layers)
    if args.init:
        with Path(args.init).open("rb") as fh:
            init_payload = pickle.load(fh)
        # Param-tree presence is the dest flag: resuming a dest
        # checkpoint without --dest-cell must not train legacy and
        # re-stamp dest_cell=False over params carrying the head.
        # OR (never clear) so explicit --dest-cell still works and a
        # legacy checkpoint leaves the flag exactly as given.
        if dest_cell_from_payload(init_payload):
            cfg = replace(cfg, dest_cell=True)
        init_params = init_payload["params"]
        want_feat, want_glob = int(obs0.shape[-1]), int(glob0.shape[-1])
        # Depth graft, the trunk analogue of the observation pad below: a
        # shallower checkpoint (e.g. a salvaged 2-layer policy) warm-starts a
        # deeper run (--layers 4) by appending identity blocks, which needs no
        # RNG and changes no output. Equal depth is untouched; a deeper
        # checkpoint falls through to _check_init_geometry, which refuses it.
        from_layers = int(init_payload.get("layers", len(init_params["blocks"])))
        if from_layers < int(args.layers):
            init_payload = _pad_init_depth(init_payload, int(args.layers))
            init_params = init_payload["params"]
            print(f"[init] padded depth {from_layers}->{int(args.layers)} "
                  f"(identity blocks)")
        _check_init_geometry(init_payload, args.hidden, args.layers, cfg.n_spells)
        got_feat = int(init_params["enc1"][0].shape[0])
        got_glob = int(init_params["glob"][0].shape[0])
        # A wider corpus is a net2net warm start, not an error: refusing would mean no boss
        # or mech run can resume from the shipped 49-wide checkpoint. A narrower corpus
        # cannot recover the rows the checkpoint already reads. The target layout comes from
        # this corpus's own tables/state (the same gates `observe` reads), so the padder
        # scatters zero rows into the boss/mech/summon blocks at their observed offsets
        # instead of appending them where spell weights already sit.
        if (got_feat, got_glob) != (want_feat, want_glob):
            init_payload = _pad_init_observation(
                init_payload, want_feat, want_glob, spells=cfg.spells,
                target_layout=_observe_layout(tables, state0))
            print(f"[init] padded observation {got_feat}->{want_feat} (enc1), "
                  f"{got_glob}->{want_glob} (glob)")
        params = jax.tree_util.tree_map(jnp.asarray, init_payload["params"])
        # S5: a legacy warmstart under --dest-cell default-fills the
        # dest head (dedicated key); a dest checkpoint keeps its head.
        params = _ensure_dest_head(params, cfg, args.seed)
        print(f"initialised from {args.init}")
    opt = adam_init(params)

    available = len(jax.local_devices())
    batch_size = int(state0["hp"].shape[0])
    n_dev, usable_boards, dropped_boards = _resolve_device_layout(
        int(getattr(args, "devices", 0)), available, batch_size)
    if dropped_boards:
        print(f"[devices] devices={n_dev} available={available} "
              f"batch={batch_size} usable_boards={usable_boards} "
              f"dropped_boards={dropped_boards} (trailing boards dropped so "
              "the batch shards evenly; device count is not decremented)")
    print(json.dumps({"devices": n_dev, "available": available,
                      "batch": batch_size, "usable_boards": usable_boards,
                      "dropped_boards": dropped_boards}, sort_keys=True))

    # Ladder-budget v2 oversampling (DESIGN §5): resample the TRAINING
    # corpus once per attempt from the previous attempt's per_mob weights.
    # Eval/baseline/checkpoint-samples below keep the full state0/tables;
    # only the rollout inputs (and the rollout-side group/boss/first/slot
    # arrays sliced by the same train_idx) see the resample. Identity
    # whenever there is no usable weights file, one board, or a smoke run
    # (--samples < 256), so legacy invocations are untouched.
    train_state0, train_tables = state0, tables
    train_idx = None
    oversample_stats: Optional[Dict[str, Any]] = None
    _mw_path = str(getattr(args, "mob_weights_json", "") or "")
    if _mw_path:
        _samples_arg = getattr(args, "samples", None)
        if _samples_arg is not None and int(_samples_arg) < 256:
            print(f"[oversample] disabled for --samples {_samples_arg} "
                  "(<256 smoke); uniform training corpus")
        else:
            _per_mob_w = _load_mob_weights(_mw_path)
            if _per_mob_w is None:
                print(f"[oversample] weights file {_mw_path} missing/corrupt/"
                      "empty; uniform training corpus")
            elif usable_boards > 0 and batch_size > 1:
                _monster_np_w = (np.asarray(spec["monster_id"])
                                 if "monster_id" in spec
                                 else np.zeros(spec["hp"].shape, dtype=np.int64))
                _max_w = _resolve_oversample_unbeaten_weight(args)
                _weights_w, _stats_w = _board_weights(
                    _monster_np_w, cfg.allies, _per_mob_w, _max_w)
                _seed_w = int(getattr(args, "oversample_seed", 0) or 0)
                train_idx = _resample_indices(_weights_w, usable_boards, _seed_w)
                oversample_stats = {**_stats_w, "seed": _seed_w}
                print(json.dumps({"oversample": oversample_stats}, sort_keys=True))
                train_state0 = jax.tree_util.tree_map(
                    lambda x: x[train_idx], state0)
                train_tables = jax.tree_util.tree_map(
                    lambda x: x[train_idx], tables)

    loss_fn = make_loss(cfg, ent_coef=getattr(args, "ent_coef", 0.01),
                        token_model=token_model)
    # Unified (w51 S3): only the TRAIN rollout factory sees the
    # horizon -- `train_length` replaces `length` there flag-on;
    # eval/baseline factories below keep the legacy `length`
    # untouched. Flag-off `train_length is length` and the explicit
    # unified/horizon/pbrs kwargs resolve exactly as the omitted
    # defaults did (cfg carries no such fields), so the legacy
    # bodies are bit-identical. The reset tray is NOT a factory
    # kwarg: it differs single-device (train_state0) vs pmap
    # (dev_state0 shards), so it is threaded per call in the loop.
    train_length = rollout_horizon if unified_collector else length
    rollout_fn, chunked_rollout, pmap_chunked_rollout = make_rollout(
        cfg, train_length, opponent=opponent, blind=blind, kits_mat=kits_mat,
        token_model=token_model, gather_active=gather_active,
        unified=unified_collector, horizon=rollout_horizon, pbrs=pbrs_on)
    # Eval rollouts reuse the chunked early-exit scan (one host sync per
    # 100-step chunk, stopped when every board is done) instead of a fixed
    # full-length scan; they stay unsharded over the full corpus because
    # the eval metrics and best_iter selection cover every board, whereas
    # the pmap training rollout drops trailing boards to shard evenly.
    eval_random = make_eval_chunked_rollout(cfg, length, opponent="random",
                                            blind=blind, token_model=token_model)
    eval_heur = make_eval_chunked_rollout(cfg, length, opponent="heuristic",
                                          blind=blind, token_model=token_model)
    # Greedy beaten gate (w49-stubbornfix2): full-corpus evals -- the sole
    # authority for mobs_beaten/top-level counts/best_iter -- run the
    # player greedily (argmax) on a fixed key derived from --seed, instead
    # of one sampled realization split from the training stream per eval.
    # Subset mid-evals stay on the sampled rollouts above; the heuristic
    # baseline row is params-free and unchanged. Dice/opponent-random
    # draws inside the greedy rollouts consume the fixed keys, so the
    # gate is deterministic run-to-run for a given --seed. --no-eval-greedy
    # (or --eval-greedy=False) restores the legacy sampled gate.
    eval_greedy_enabled = _resolve_eval_greedy(args)
    eval_random_greedy = None
    eval_heur_greedy = None
    greedy_eval_keys = None
    if eval_greedy_enabled:
        eval_random_greedy = _make_eval_chunked_rollout_with_player(
            cfg, length, opponent="random", blind=blind, player="greedy",
            token_model=token_model)
        eval_heur_greedy = _make_eval_chunked_rollout_with_player(
            cfg, length, opponent="heuristic", blind=blind, player="greedy",
            token_model=token_model)
        _eval_seed = int(getattr(args, "seed", 1) or 0)
        greedy_eval_keys = jax.random.split(
            jax.random.PRNGKey((_eval_seed + 7919) & 0xFFFFFFFF))
    # One jitted Adam step for the whole run (same jit distill_beam applies
    # to adam_update); lr is constant per run, so this compiles once.
    adam_step = jax.jit(adam_update)

    if n_dev > 1:
        shard_state0 = jax.tree_util.tree_map(
            lambda x: x[:usable_boards], train_state0)
        shard_tables = jax.tree_util.tree_map(
            lambda x: x[:usable_boards], train_tables)
        dev_state0 = _shard_inputs(shard_state0, n_dev)
        dev_tables = _shard_inputs(shard_tables, n_dev)
        rollout = pmap_chunked_rollout
        grad = jax.pmap(make_grad_step(loss_fn), axis_name="data",
                        in_axes=(None, 0))
    else:
        # Chunked early-exit rollout: skips the post-fight padding that made
        # up 84-93% of the fixed scan (see make_rollout.chunked).
        rollout = chunked_rollout
        grad = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    initial_alive = np.asarray(spec["alive"])
    group_np = (np.asarray(spec["group"]) if "group" in spec
                else initial_alive[:, cfg.allies:].sum(axis=1).astype(np.int32))
    boss_np = (np.any(np.asarray(spec["boss"]), axis=1) if "boss" in spec
               else np.zeros(initial_alive.shape[0], dtype=bool))
    first_np = np.asarray(state0["acting_team"])
    monster_np = (np.asarray(spec["monster_id"]) if "monster_id" in spec
                  else np.zeros(initial_alive.shape, dtype=np.int64))
    rule_kind_np = (np.asarray(spec["rule_kind"]) if "rule_kind" in spec else None)
    last_per_mob: Dict[str, Any] = {}
    last_per_rule: Dict[str, Any] = {}
    # Params-free baseline, served from the in-process cache on a hit
    # (see `_baseline_cache_key`); a miss computes exactly as before.
    baseline_row = _cached_baseline_row(
        _baseline_cache_key(
            data=args.data,
            samples=getattr(args, "samples", None),
            seed=getattr(args, "seed", 1),
            opponent_arg=getattr(args, "opponent", "heuristic"),
            opponent=opponent,
            # Resolved kits_path, not the raw arg: a falsy
            # --empirical-kits resolves to DEFAULT_EMPIRICAL_KITS in
            # setup above, so raw-None/"" and explicit-default must
            # (and now do) share one cache key.
            empirical_kits=(kits_path
                            if getattr(args, "opponent", None) == "empirical"
                            else None),
            cfg=cfg, length=length,
            n_boards=int(state0["hp"].shape[0])),
        lambda: _compute_baseline_row(cfg, length, state0, tables,
                                      group_np, boss_np, first_np))
    print(json.dumps(baseline_row, sort_keys=True))
    # Attempt boundary (post-baseline): the baseline rollout's host buffers
    # are consumed, and on a retry this also trims the previous attempt's
    # freed heap before the training loop allocates its own.
    _release_host_memory()
    slots = np.arange(cfg.n_actors)[None, :]
    player_slots = initial_alive & (slots < cfg.allies)
    enemy_slots = initial_alive & (slots >= cfg.allies)
    # Training-rollout metrics index `traj` winners, which cover only the
    # usable (device-sharded) boards; baseline/eval below still cover the
    # full corpus, so they keep the unsliced arrays above.
    _roll_idx = train_idx if train_idx is not None else slice(usable_boards)
    rollout_group_np = group_np[_roll_idx]
    rollout_boss_np = boss_np[_roll_idx]
    rollout_first_np = first_np[_roll_idx]
    rollout_player_slots = player_slots[_roll_idx]
    rollout_enemy_slots = enemy_slots[_roll_idx]
    # Intermediate-eval subset (selection/logging only; training and the
    # final full-corpus eval are untouched): the first `eval_boards_mid`
    # boards of the eval corpus, sliced once here and reused at every mid
    # eval so each mid eval sees the identical boards. Full state0/tables
    # stay intact for the final eval and best-checkpoint selection.
    n_boards_full = int(state0["hp"].shape[0])
    mid_state0 = mid_tables = None
    if 0 < eval_boards_mid < n_boards_full:
        mid_state0 = jax.tree_util.tree_map(
            lambda x: x[:eval_boards_mid], state0)
        mid_tables = jax.tree_util.tree_map(
            lambda x: x[:eval_boards_mid], tables)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint() -> Dict[str, Any]:
        if token_model:
            hidden = int(params["emb_actor"][0].shape[1])
            feat_dim = int(token_builder.FEATURE_WIDTHS["actor"])
            global_dim = int(token_builder.FEATURE_WIDTHS["global"])
        else:
            hidden = int(params["enc1"][0].shape[1])
            feat_dim = int(obs0.shape[-1])
            global_dim = int(glob0.shape[-1])
        payload = {
            "params": jax.tree_util.tree_map(np.asarray, params),
            "config": cfg.__dict__,
            "hidden": hidden, "heads": 4,
            "layers": len(params["blocks"]),
            "feat_dim": feat_dim,
            "global_dim": global_dim,
            "dest_cell": bool(getattr(cfg, "dest_cell", False)),
            "samples": int(state0["hp"].shape[0]),
            "metrics": metrics,
            "baseline": baseline_row,
            "data": str(args.data),
            # what the checkpoint was *not* told, recorded in the artifact itself: an evaluation
            # that hands this model the mechanic features it never saw is not an evaluation of
            # this model, and the width alone cannot tell the difference -- 81 is 81 either way.
            "blind": list(blind),
        }
        if token_model:
            # Token checkpoints are a disjoint param tree (no legacy
            # compatibility); the marker is added only on this path so
            # legacy payloads keep their exact key set.
            payload["token_model"] = True
            payload["token_feature_widths"] = dict(
                token_builder.FEATURE_WIDTHS)
            payload["token_params"] = int(model2.param_count(params))
        return payload

    key = jax.random.PRNGKey(args.seed)
    metrics = []
    best_eval: Optional[float] = None
    stale_evals = 0
    # Best-checkpoint selection: the enutrof run regressed 87->81 mobs beaten
    # between attempts because the LAST weights were kept. Keep the checkpoint
    # with the most mobs beaten (tiebreak eval win rate) instead.
    best_score: Optional[Tuple[int, float]] = None
    best_payload: Optional[Dict[str, Any]] = None
    best_per_mob: Dict[str, Any] = {}
    best_per_rule: Dict[str, Any] = {}
    best_iter = 0
    # Mid-eval fallback tracking: subset evals never set best_iter above;
    # they only keep the best subset checkpoint so an attempt stopped
    # (e.g. --max-minutes) before its first full eval still saves that
    # checkpoint instead of falling through to the raw last weights.
    best_mid_score: Optional[Tuple[int, float]] = None
    best_mid_payload: Optional[Dict[str, Any]] = None
    best_mid_per_mob: Dict[str, Any] = {}
    best_mid_per_rule: Dict[str, Any] = {}
    best_mid_iter = 0
    last_eval_was_full = False
    t_train_start = time.time()
    for it in range(1, args.iters + 1):
        key, k_roll = jax.random.split(key)
        # Unified reset tray (w51 S3): the rollout-aligned tray --
        # `train_state0` single-device (oversample-resampled above,
        # never the full-corpus state0), its `dev_state0` shard on
        # the pmap path (the same shard args the pmap driver expects
        # beside state). Threaded per call flag-on only; flag-off
        # calls are byte-identical to the legacy invocations.
        if n_dev > 1:
            traj = rollout(
                params, dev_state0, dev_tables,
                jax.random.split(k_roll, n_dev),
                **({"reset_state": dev_state0} if unified_collector else {}))
        else:
            traj = rollout(
                params, train_state0, train_tables, k_roll,
                **({"reset_state": train_state0} if unified_collector else {}))
        batch = prepare_batch(
            traj, cfg, pbrs=pbrs_on,
            gae_lambda=getattr(args, "gae_lambda", PBRS_LAMBDA_DEFAULT),
            gather_active=gather_active)
        # Per-minibatch losses stay on device and are stacked below: one
        # host sync per iteration (the mean over the stacked array) instead
        # of a float() per minibatch step, which also blocked the async
        # pipeline before every Adam step. Grads are untouched.
        loss_arrays = []
        aux_arrays: Dict[str, list] = {}

        def _record_loss(loss_value, aux):
            loss_arrays.append(loss_value)
            for _k, _v in aux.items():
                aux_arrays.setdefault(_k, []).append(_v)

        minibatch = int(getattr(args, "minibatch", 0) or 0)
        if minibatch > 0 and n_dev == 1:
            # Minibatch PPO epochs (PureJaxRL/CleanRL pattern): the legacy
            # loop took only `epochs` full-batch gradient steps per rollout
            # collection, starving learning at any batch size and making the
            # loss memory-bound (OOM at batch 4063). Shuffled minibatches
            # give epochs * (B*T/minibatch) updates per collection at flat
            # memory. The multi-device equivalent is the `elif` below.
            # Under --gather-active the tail slice is zero-padded
            # (`valid=False`) to full `args.minibatch` width instead of
            # being taken short: `N_valid` varies per iteration, so a
            # short tail would retrace the jitted grad (above) ~once per
            # iteration. Flag-off keeps the legacy short tail; rows are
            # never dropped here (the pmap `elif` drops its tail).
            n0 = int(batch["obs"].shape[0])
            for _ep in range(args.epochs):
                key, k_perm = jax.random.split(key)
                perm = jax.random.permutation(k_perm, n0)
                # w52-perf: gather each step's permuted rows directly
                # instead of permuting a whole-batch copy per epoch
                # and slicing a second copy out of it. The perm draw
                # and the row order are unchanged (same key split,
                # `batch[perm[s:s+w]]`), so every minibatch -- and
                # therefore every gradient -- is identical.
                for _mb_start in range(0, n0, args.minibatch):
                    _mb = _slice_single_minibatch(
                        _gather_batch_rows(
                            batch, perm[_mb_start:_mb_start + args.minibatch]),
                        0, args.minibatch,
                        pad_tail=gather_active)
                    (loss, aux), grads = grad(params, _mb)
                    params, opt = adam_step(params, grads, opt, lr=args.lr)
                    _record_loss(loss, aux)
        elif minibatch > 0:
            # Multi-device minibatch PPO: `--minibatch` stays a global step
            # size, split evenly across devices (see `_minibatch_plan`). Each
            # device permutes its own shard with the same permutation and
            # contributes its slice; the pmap grad step pmeans the gradients,
            # so loss memory stays flat instead of the full-batch epochs
            # that OOM'd at 24.5GiB. The last partial per-device slice is
            # dropped and logged, never silently taken short.
            n_per_dev = int(batch["obs"].shape[1])
            per_dev_mb, mb_steps, dropped_rows = _minibatch_plan(
                n_per_dev, minibatch, n_dev)
            if dropped_rows or minibatch % n_dev:
                print(f"[minibatch] devices={n_dev} global_minibatch={minibatch} "
                      f"per_device={per_dev_mb} steps_per_epoch={mb_steps} "
                      f"dropped_rows_per_device={dropped_rows} "
                      "(last partial slice dropped per device per epoch)")
            for _ep in range(args.epochs):
                key, k_perm = jax.random.split(key)
                perm = jax.random.permutation(k_perm, n_per_dev)
                # w52-perf: per-step gather of the step's permuted
                # rows (same permutation draw and row order as the
                # old whole-batch permute + slice; see the
                # single-device branch above).
                for _step in range(mb_steps):
                    _mb = _gather_pmap_minibatch(
                        batch, perm[_step * per_dev_mb:
                                    (_step + 1) * per_dev_mb])
                    (loss, aux), grads = grad(params, _mb)
                    _record_loss(loss[0], {k: v[0] for k, v in aux.items()})
                    grads = jax.tree_util.tree_map(lambda value: value[0], grads)
                    params, opt = adam_step(params, grads, opt, lr=args.lr)
        else:
            for _ in range(args.epochs):
                if n_dev > 1:
                    (loss, aux), grads = grad(params, batch)
                    _record_loss(loss[0], {k: v[0] for k, v in aux.items()})
                    grads = jax.tree_util.tree_map(lambda value: value[0], grads)
                else:
                    (loss, aux), grads = grad(params, batch)
                    _record_loss(loss, aux)
                params, opt = adam_step(params, grads, opt, lr=args.lr)
        # Per-iteration host counts, reduced on device and transferred
        # once below (w52-perf): [cast_hit, cast_actors, valid,
        # learned, done, episodes]. Integer sums are exact, so every
        # row field derived from them is identical to the old numpy
        # reductions -- cast_rate included, which previously pulled
        # the full [T, B, N] spell/actor_mask trajectory to the host
        # (~31MB/iter at ENTRY shape) just to sum it. The episodes
        # slot carries the unified segment count flag-on
        # (`episodes_done` stamp when present, else the `seg_end`
        # sum, evaluated exactly as the old branch did) and 0
        # flag-off, where it is never read.
        _cast_actor_dev = jnp.asarray(traj["actor_mask"]).astype(bool)
        if unified_collector:
            _episodes_src = (traj["episodes_done"]
                             if "episodes_done" in traj else traj["seg_end"])
            _episodes_dev = jnp.sum(jnp.asarray(_episodes_src))
        else:
            _episodes_dev = jnp.zeros((), dtype=jnp.int32)
        _counts_dev = jnp.stack([
            jnp.sum((jnp.asarray(traj["spell"]) < cfg.spells)
                    & _cast_actor_dev),
            jnp.sum(_cast_actor_dev),
            jnp.sum(jnp.asarray(batch["valid"])),
            jnp.sum(jnp.asarray(traj["learned"])),
            jnp.sum(jnp.asarray(traj["done_before"])),
            _episodes_dev])
        # Single host sync per iteration: stack [loss, *aux] per-step means
        # into one [1+K, steps] array and take float()s of its row means.
        # Row fields below keep reading losses[-1] (now the iteration mean,
        # previously the last minibatch's values; logging only).
        _aux_keys = list(aux_arrays)
        _stacked = np.asarray(jnp.stack(
            [jnp.stack(loss_arrays)]
            + [jnp.stack(aux_arrays[_k]) for _k in _aux_keys]))
        _means = _stacked.mean(axis=1)
        losses = [(float(_means[0]),
                   {_k: float(_means[_i + 1]) for _i, _k in enumerate(_aux_keys)})]
        _counts = np.asarray(_counts_dev)
        # Training-row metrics reads of the `_stamp_final` stamps
        # (w51 S3 metrics gate): flag-on the traj winner/final_*
        # stamps describe the post-scan carry -- the reset tray for
        # any board whose last row was `seg_end` -- not the finished
        # segments, so every such read is replaced flag-on:
        #   * `traj["winner"]` -> seg_winner-derived segment rates
        #     (player_win/enemy_win/draw + group/boss/first subgroups)
        #   * `traj["final_hp"/"final_max_hp"/"final_erosion_total"/
        #     "final_round"]` -> rounds/player_hp_left/enemy_hp_left
        #     read None flag-on (no per-segment hp/round stamp
        #     exists; tray full-HP values would silently corrupt).
        # Flag-off computes the legacy values with the identical
        # expressions below. Eval/baseline reads further down keep
        # their legacy (non-unified) rollouts untouched.
        if unified_collector:
            # One transfer of the seg stamps per iteration (w52-perf):
            # the overall rate here and every subgroup rate below read
            # these host arrays via `_segment_win_rates_np` instead of
            # re-transferring both stamps per call.
            _seg_winner_np = np.asarray(traj["seg_winner"])
            _seg_end_np = np.asarray(traj["seg_end"])
            (player_win_rate, enemy_win_rate,
             draw_rate) = _segment_win_rates_np(_seg_winner_np,
                                                _seg_end_np)
            episodes_done_total = int(_counts[5])
            rounds_val = None
            player_hp_left = None
            enemy_hp_left = None
        else:
            # Two batched transfers (ints, floats) instead of five
            # separate `np.asarray` syncs (w52-perf): the same arrays
            # cross once, concatenated on device, and every numpy
            # expression below runs on bit-identical values.
            # hp_left diagnostics read the same EFFECTIVE denominators
            # as the reward (absent/gate-off erosion returns base
            # verbatim).
            _nwin = int(jnp.asarray(traj["winner"]).size)
            _ints_np = np.asarray(jnp.concatenate([
                jnp.asarray(traj["winner"]).reshape(-1),
                jnp.asarray(traj["final_round"]).reshape(-1)]))
            win = _ints_np[:_nwin]
            final_round = _ints_np[_nwin:]
            _eff_max_dev = _effective_max_hp(
                traj["final_max_hp"], traj.get("final_erosion_total"), cfg)
            _nhp = int(jnp.asarray(traj["final_hp"]).size)
            _floats_np = np.asarray(jnp.concatenate([
                jnp.asarray(traj["final_hp"]).reshape(-1),
                jnp.asarray(_eff_max_dev).reshape(-1)]))
            final_hp = _floats_np[:_nhp].reshape(-1, cfg.n_actors)
            final_max = _floats_np[_nhp:].reshape(-1, cfg.n_actors)
            player_win_rate = float((win == 0).mean())
            enemy_win_rate = float((win == 1).mean())
            draw_rate = float((win == 2).mean())
            rounds_val = float(final_round.mean())
            player_hp_left = float((
                (final_hp * rollout_player_slots).sum(axis=1)
                / np.maximum((final_max * rollout_player_slots).sum(axis=1), 1.0)
            ).mean())
            enemy_hp_left = float((
                (final_hp * rollout_enemy_slots).sum(axis=1)
                / np.maximum((final_max * rollout_enemy_slots).sum(axis=1), 1.0)
            ).mean())
        # The stacked losses' one host sync per iter (above): losses[-1] is
        # already the iteration-mean (loss, aux) as python floats, read back
        # here for the row's loss/pg/vf/entropy/adv fields.
        _last_loss, _last_aux = losses[-1]
        last_loss = float(_last_loss)
        last_aux = {k: float(v) for k, v in _last_aux.items()}
        cast_rate_val = (0.0 if int(_counts[1]) == 0
                         else float(int(_counts[0]) / int(_counts[1])))
        row = {
            "iter": it,
            "loss": last_loss,
            "pg": last_aux["pg"],
            "vf": last_aux["vf"],
            "entropy": last_aux["entropy"],
            # Learning-signal diagnostics: a PPO update with zero valid steps
            # is a silent no-op (pg=vf=entropy=0), which is indistinguishable
            # from "the NN cannot learn" without these counters.
            # Padded denominator (traj rows), not batch["valid"].size:
            # under --gather-active the valid vector is the dense
            # [N_valid] (or max-padded pmap) slice, so reading its size
            # would silently report valid_steps twice. Flag-off the
            # two sizes are identical.
            # w52-perf: counts from the one stacked device transfer
            # above; batch_steps from shape metadata (no transfer at
            # all -- the old form pulled the whole team array host-side
            # just to read its size).
            "batch_steps": int(jnp.asarray(traj["team"]).size),
            "valid_steps": int(_counts[2]),
            "learned_steps": int(_counts[3]),
            "done_steps": int(_counts[4]),
            "sim_steps": (int(np.asarray(traj["sim_steps"])) if "sim_steps" in traj
                          else int(length)),
            "adv": last_aux.get("adv"),
            "player_win": player_win_rate,
            "enemy_win": enemy_win_rate,
            "draw": draw_rate,
            "cast_rate": cast_rate_val,
            "rounds": rounds_val,
            "player_hp_left": player_hp_left,
            "enemy_hp_left": enemy_hp_left,
        }
        if unified_collector:
            # Additive segment-count fields flag-on only (the
            # eval_boards/eval_greedy pattern: existing keys keep
            # their meaning, new keys appear only on the new path).
            # `episodes` is the short alias of the `episodes_done`
            # stamp sum.
            row["episodes_done"] = episodes_done_total
            row["episodes"] = episodes_done_total
            for group_size in range(1, cfg.enemies + 1):
                row[f"player_win_group{group_size}"] = _segment_win_rates_np(
                    _seg_winner_np, _seg_end_np,
                    board_mask=rollout_group_np == group_size)[0]
            row["player_win_boss"] = _segment_win_rates_np(
                _seg_winner_np, _seg_end_np,
                board_mask=rollout_boss_np)[0]
            row["player_win_non_boss"] = _segment_win_rates_np(
                _seg_winner_np, _seg_end_np,
                board_mask=~rollout_boss_np)[0]
            row["player_win_first"] = _segment_win_rates_np(
                _seg_winner_np, _seg_end_np,
                board_mask=rollout_first_np == 0)[0]
            row["player_win_second"] = _segment_win_rates_np(
                _seg_winner_np, _seg_end_np,
                board_mask=rollout_first_np == 1)[0]
        else:
            for group_size in range(1, cfg.enemies + 1):
                row[f"player_win_group{group_size}"] = _win_rate(
                    rollout_group_np == group_size, win)
            row["player_win_boss"] = _win_rate(rollout_boss_np, win)
            row["player_win_non_boss"] = _win_rate(~rollout_boss_np, win)
            row["player_win_first"] = _win_rate(rollout_first_np == 0, win)
            row["player_win_second"] = _win_rate(rollout_first_np == 1, win)
        _is_eval, _eval_full, _n_eval = _eval_plan(
            it, args.iters, args.eval_every, eval_boards_mid, n_boards_full)
        if _is_eval:
            if _eval_full:
                _ev_state0, _ev_tables = state0, tables
                _ev_group, _ev_boss = group_np, boss_np
                _ev_first, _ev_monster, _ev_rule = first_np, monster_np, rule_kind_np
            else:
                _ev_state0, _ev_tables = mid_state0, mid_tables
                _ev_group = group_np[:_n_eval]
                _ev_boss = boss_np[:_n_eval]
                _ev_first = first_np[:_n_eval]
                _ev_monster = monster_np[:_n_eval]
                _ev_rule = rule_kind_np[:_n_eval] if rule_kind_np is not None else None
            _greedy_gate = bool(eval_greedy_enabled and _eval_full)
            if _greedy_gate:
                _k_eval, _k_heur = greedy_eval_keys
                final = eval_random_greedy(params, _ev_state0, _ev_tables, _k_eval)
                w = np.asarray(final["winner"])
                row["eval_random_player_win"] = float((w == 0).mean())
                row["eval_random_draw"] = float((w == 2).mean())
                final = eval_heur_greedy(params, _ev_state0, _ev_tables, _k_heur)
            else:
                key, k_eval, k_heur = jax.random.split(key, 3)
                final = eval_random(params, _ev_state0, _ev_tables, k_eval)
                w = np.asarray(final["winner"])
                row["eval_random_player_win"] = float((w == 0).mean())
                row["eval_random_draw"] = float((w == 2).mean())
                final = eval_heur(params, _ev_state0, _ev_tables, k_heur)
            w = np.asarray(final["winner"])
            row["eval_heuristic_player_win"] = float((w == 0).mean())
            row["eval_heuristic_draw"] = float((w == 2).mean())
            row["eval_heuristic_player_win_boss"] = _win_rate(_ev_boss, w)
            row["eval_heuristic_player_win_first"] = _win_rate(_ev_first == 0, w)
            row["eval_heuristic_player_win_second"] = _win_rate(_ev_first == 1, w)
            for group_size in range(1, cfg.enemies + 1):
                row[f"eval_heuristic_player_win_group{group_size}"] = _win_rate(
                    _ev_group == group_size, w)
            # Additive eval-shape markers (existing keys unchanged): rows
            # consumers read extra keys tolerantly, and `eval_subset`
            # separates subset metrics from full-corpus authority.
            row["eval_boards"] = int(_n_eval)
            row["eval_subset"] = bool(not _eval_full)
            row["eval_greedy"] = bool(_greedy_gate)
            last_per_mob = _per_mob_win_rates(_ev_monster, cfg.allies, w)
            last_per_rule = _per_rule_win_rates(_ev_rule, cfg.allies, w)
            _unb = _unbeaten_ids(last_per_mob)
            print(f"[eval] unbeaten mobs iter {it}: {_unb} (n={len(_unb)})"
                  + ("" if _eval_full else f" subset_boards={_n_eval}"),
                  flush=True)
            row["mobs_total"] = len(last_per_mob)
            row["mobs_beaten"] = sum(1 for m in last_per_mob.values() if m["beaten"])
            score = (row["mobs_beaten"], float(row["eval_heuristic_player_win"]))
            if _eval_full:
                # Sole best_iter/best-checkpoint authority: the final-iter
                # (and any legacy full) eval. Mid subset evals never land here.
                if best_score is None or score > best_score:
                    best_score = score
                    best_payload = checkpoint()
                    best_per_mob = last_per_mob
                    best_per_rule = last_per_rule
                    best_iter = it
            elif best_mid_score is None or score > best_mid_score:
                best_mid_score = score
                best_mid_payload = checkpoint()
                best_mid_per_mob = last_per_mob
                best_mid_per_rule = last_per_rule
                best_mid_iter = it
            row["best_iter"] = best_iter
            last_eval_was_full = _eval_full
        metrics.append(row)
        print(json.dumps(row, sort_keys=True))
        # Conditioned stops (user rule): stop as soon as the tier's win gate
        # passes instead of burning fixed iterations; bail out of a tier that
        # shows no eval progress; never exceed a wall-clock budget. The final
        # checkpoint and --report-json are still written after the break, so
        # the ladder's advancement gate reads the true state.
        # "All mobs beaten" is a full-corpus claim: a subset eval must not
        # trip it (last_per_mob then covers only the subset boards).
        all_beaten_now = last_eval_was_full and bool(last_per_mob) and all(
            m["beaten"] for m in last_per_mob.values())
        all_beaten_best = bool(best_per_mob) and all(m["beaten"] for m in best_per_mob.values())
        if getattr(args, "stop_all_mobs_beaten", False) and (all_beaten_now or all_beaten_best):
            print(f"[stop] all mobs beaten at iter {it}; conditioned stop")
            break
        # Patience also reads full-corpus win rates only: subset win rates
        # are not comparable to the full-eval best, so mid evals neither
        # reset nor exhaust the stale counter.
        if args.patience_evals > 0 and _is_eval and last_eval_was_full:
            ev = row.get("eval_heuristic_player_win")
            if ev is not None:
                if best_eval is None or ev > best_eval + 0.005:
                    best_eval = ev
                    stale_evals = 0
                else:
                    stale_evals += 1
                if stale_evals >= args.patience_evals:
                    print(f"[stop] no eval improvement for {stale_evals} evals "
                          f"(best {best_eval:.4f}); conditioned stop at iter {it}")
                    break
        if args.max_minutes > 0 and (time.time() - t_train_start) > args.max_minutes * 60:
            print(f"[stop] wall-clock budget {args.max_minutes}min reached at iter {it}")
            break
        if args.save_every and it % args.save_every == 0:
            with out.open("wb") as fh:
                pickle.dump(checkpoint(), fh)
            print(f"checkpoint {out} at {it}")
    # Save the BEST-eval checkpoint, not the last: late-iteration regressions
    # (enutrof 87->81 mobs) must not be what the ladder carries forward.
    # Fallback chain: full-eval best -> best mid-eval subset checkpoint
    # (attempt stopped before any full eval) -> last weights (no eval at
    # all, e.g. iters=0). `best_iter` stays full-only in every branch, so
    # report consumers never read a subset row as the authoritative best.
    if best_payload is not None:
        payload = best_payload
        selection = "best_eval"
        _saved_desc = f"best iter {best_iter}"
    elif best_mid_payload is not None:
        payload = best_mid_payload
        selection = "best_mid_eval"
        _saved_desc = f"best mid-eval iter {best_mid_iter} (no full eval)"
    else:
        payload = checkpoint()
        selection = "last"
        _saved_desc = f"best iter {args.iters}"
    report_per_mob = best_per_mob or best_mid_per_mob or last_per_mob
    report_per_rule = best_per_rule or best_mid_per_rule or last_per_rule
    with out.open("wb") as fh:
        pickle.dump(payload, fh)
    print(f"saved {out} ({_saved_desc})")
    if getattr(args, "report_json", ""):
        # Top-level mob counts are full-corpus claims and only a
        # full-corpus eval selection (`best_eval`) may make them. A
        # best-mid/last selection gates them to the safe 0/0/False
        # shape: the builder's `_ladder_exit` returns BEATEN only on
        # all_mobs_beaten and PROMOTE-THRESHOLD only when mobs_total
        # is truthy (`mobs_total and tier_best >= total - deficit`),
        # so 0/0 can neither exit beaten nor promote (plateau/cap
        # stay attempt-count exits). Subset counts survive in
        # mid_eval_mobs_* (best subset eval) only; per_mob/rules stay
        # the saved checkpoint's detail, scoped by `selection`.
        _full_selection = selection == "best_eval"
        report = {
            "data": str(args.data),
            "out": str(out),
            "iters": int(args.iters),
            "selection": selection,
            "best_iter": best_iter,
            "best_mid_iter": int(best_mid_iter),
            "eval_boards_mid": int(eval_boards_mid),
            "mobs_total": len(report_per_mob) if _full_selection else 0,
            "mobs_beaten": (sum(1 for m in report_per_mob.values()
                                 if m["beaten"])
                            if _full_selection else 0),
            "all_mobs_beaten": (_full_selection and bool(report_per_mob)
                                and all(m["beaten"]
                                        for m in report_per_mob.values())),
            "mid_eval_mobs_total": len(best_mid_per_mob),
            "mid_eval_mobs_beaten": sum(
                1 for m in best_mid_per_mob.values() if m["beaten"]),
            "per_mob": report_per_mob,
            "rows": metrics,
        }
        # Only a boss corpus has the column; a pre-boss report keeps its exact shape.
        if report_per_rule:
            report["rules"] = report_per_rule
        if oversample_stats is not None:
            report["oversample"] = oversample_stats
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report {rp} mobs_beaten={report['mobs_beaten']}/{report['mobs_total']}")
    # Attempt boundary: checkpoint and report are on disk (consumed by the
    # ladder loop); reclaim host RAM before returning to it.
    _release_host_memory()
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="encounters.npz from build_dataset")
    p.add_argument("--allies", type=int, default=1,
                   help="player slots, as the corpus meta says. The default of 1 is why every "
                        "checkpoint before 2026-11-06 is a solo arm; a party arm needs this set "
                        "to match the corpus, or the run refuses instead of training a solo "
                        "policy on a party board")
    p.add_argument("--enemies", type=int, default=4, help="enemy slots, as the corpus meta says")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--samples", type=int, default=None,
                   help="use at most this many encounters (CPU smoke uses 64)")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--report-json", default="",
                   help="write all metric rows plus the per-mob win gate to this JSON path")
    p.add_argument("--stop-all-mobs-beaten", action="store_true",
                   help="conditioned stop: end training as soon as every mob on the set is beaten")
    p.add_argument("--patience-evals", type=int, default=0,
                   help="conditioned stop: bail after N evals without >0.005 win-rate improvement")
    p.add_argument("--max-minutes", type=float, default=0,
                   help="conditioned stop: wall-clock budget for this training call")
    p.add_argument("--ent-coef", type=float, default=0.01,
                   help="entropy bonus weight; raise against cast-rate collapse")
    p.add_argument("--minibatch", type=int, default=0,
                   help="global trajectory minibatch size for PPO update epochs "
                        "(0 = legacy full-batch epochs; on multiple devices the "
                        "global size is split evenly across devices and the "
                        "last partial per-device slice is dropped and logged)")
    p.add_argument("--sequential", action="store_true",
                   help="sequential-cast micro-step turns (env flag; rollout length scales up)")
    p.add_argument("--absorb-forced-pass", action="store_true",
                   help="absorb forced-pass micros inside env step "
                        "(sequential only; synthetic hold+pass while the "
                        "next actor is pass-only, <=1 team flip per step "
                        "call; default OFF = one micro per step "
                        "bit-identical)")
    p.add_argument("--dest-cell", action="store_true",
                   help="dest-cell head + decode (grid specs only; "
                        "inert on pairwise corpora)")
    p.add_argument("--token-model", action="store_true",
                   help="token-transformer policy (combat.encounter.model2 "
                        "+ tokens: spell-as-token pointer head, "
                        "d128/L4/4heads; default OFF = legacy model.py "
                        "path bit-identical)")
    p.add_argument("--pbrs", action="store_true",
                   help="PBRS + GAE training returns: per-step shaping "
                        "from the collector phi stamps plus the PBRS "
                        "terminal ordering injected once at episode "
                        "end; off (default) reproduces the legacy "
                        "terminal broadcast bit-identically")
    p.add_argument("--gae-lambda", type=float, default=0.95,
                   help="GAE lambda under --pbrs, must be in "
                        "[0.90, 0.95] (GAE is mandatory: lambda=1 "
                        "telescopes the shaping away). Discount is "
                        "boundary-only and mode-derived, not a flag")
    p.add_argument("--gather-active", action="store_true",
                   help="compact the PPO batch to valid (active) rows "
                        "in prepare_batch after returns/GAE are computed "
                        "on the pre-gather trajectory: single-device "
                        "exact dense [N_valid, ...], pmap max-padded to "
                        "the largest per-shard N_valid (pad rows "
                        "valid=False, zero loss). Default OFF = legacy "
                        "flattened [T*B, ...] batch bit-identical")
    p.add_argument("--unified-collector", action="store_true",
                   help="unified collector for the TRAIN rollout only: "
                        "one fixed-horizon scan of collected rows per env "
                        "with in-scan enemy absorption, per-segment "
                        "seg_term/seg_winner stamps and auto-reset to the "
                        "rollout-aligned tray; requires --sequential and "
                        "--pbrs (team mode refused v1). Default OFF = "
                        "legacy chunked collector bit-identical")
    p.add_argument("--rollout-horizon", type=int, default=None,
                   help="collected rows per env per iteration under "
                        "--unified-collector (default 256 when unified "
                        "is on; ignored entirely when unified is off)")
    p.add_argument("--stochastic-damage", action="store_true",
                   help="sample dice damage in step (needs spell_dmg_min/max tables)")
    p.add_argument("--max-rounds", type=int, default=60,
                      help="fight round cap (env Config default mirrors this; "
                           "beyond 60 rounds a fight is hanging/stalling -- "
                           "erosion + damage must conclude by then)")
    p.add_argument("--spells", type=int, default=4,
                   help="real spell slots per actor, matching the corpus --slots; "
                        "the head is spells+1 because the last choice is pass")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mob-weights-json", default="",
                   help="per_mob JSON from the previous attempt (ladder-budget "
                        "v2 oversampling); missing/corrupt/empty falls back to "
                        "the uniform training corpus, eval is always full-corpus")
    p.add_argument("--oversample-seed", type=int, default=0,
                   help="seed for the training-corpus resample (independent of "
                        "--seed, which drives the jax training stream)")
    p.add_argument("--oversample-max-w", type=float, default=0.0,
                   help="legacy unbeaten-mob board weight cap, hard-capped "
                        "at 12 (0 = --oversample-unbeaten-weight / env "
                        "DOFUS_OVERSAMPLE_MAX_W, else 12); the ladder entry "
                        "passes this from its baked constant")
    p.add_argument("--oversample-unbeaten-weight", type=float, default=None,
                   help="unbeaten-mob board weight (effective default 12; "
                        "explicit pass wins over --oversample-max-w and the "
                        "env; hard-capped [1, 12] in _board_weights)")
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--devices", type=int, default=0,
                   help="local devices to pmap over (0 = all visible)")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-boards-mid", type=int, default=256,
                   help="boards for intermediate evals (iter %% eval-every, "
                        "before the final iter): first N boards of the eval "
                        "corpus, logged with eval_subset=true and excluded "
                        "from best_iter/best-checkpoint selection; the final "
                        "iter always evals the full corpus (0 = legacy "
                        "full-corpus intermediate evals)")
    p.add_argument("--eval-greedy", nargs="?", const=True, default=True,
                   type=_parser_bool, metavar="BOOL",
                   help="full-corpus evals (mobs_beaten/top-level counts/"
                        "best_iter authority) use greedy argmax player "
                        "actions on a fixed --seed-derived key (default "
                        "true); subset mid-evals stay sampled; "
                        "--eval-greedy=False or --no-eval-greedy restores "
                        "the legacy sampled gate")
    p.add_argument("--no-eval-greedy", action="store_false",
                   dest="eval_greedy", default=argparse.SUPPRESS,
                   help="legacy sampled-player full evals (see --eval-greedy)")
    p.add_argument("--save-every", type=int, default=100,
                   help="write a checkpoint every N iterations (0 disables)")
    p.add_argument("--blind", default="",
                   help="comma list of observation blocks to zero while leaving the widths "
                        "alone: mechanics, summons, pool. This is the input-ablation arm: "
                        "zeroing the table columns instead changes the fight itself, because "
                        "`step` spends them and the scripted opponent prices an instant kill")
    p.add_argument("--opponent", choices=("heuristic", "random", "self", "empirical"),
                   default="heuristic",
                   help="monster side during training; self = both sides learned; "
                        "empirical = per-monster empirical kits where known, "
                        "heuristic elsewhere (eval stays heuristic)")
    p.add_argument("--empirical-kits", default=str(DEFAULT_EMPIRICAL_KITS),
                   help="enemy_kits_empirical.json for --opponent empirical "
                        "(missing file warns and falls back to heuristic)")
    p.add_argument("--init", default=None, help="params pickle to resume from")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
