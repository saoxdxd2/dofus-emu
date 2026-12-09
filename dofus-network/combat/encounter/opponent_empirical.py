"""Empirical mob opponent learned from harvested live casts.

Drop-in replacement for heuristic_actions as the training/eval opponent.
Spell choice: per-monster empirical distribution over observed casts,
hierarchically smoothed toward the family (race) pool — mobs rotate
spells and cast ally-targeted utility, neither of which the damage-greedy
heuristic ever predicts (measured: heuristic spell agreement 20% overall,
27.8% on damaging subset; tools/opponent_agreement.py).
Target: damaging spells -> lowest-HP living opponent; utility -> most
injured ally. Movement: toward when the chosen spell is out of range.

Kits are plain JSON ({monster_id: {spell_id: prob}}) built offline by
tools/build_empirical_kits.py; load_empirical turns them into a dense
[monster, spell] matrix for traced gathers inside rollout jits.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np

from combat.encounter.env import Config, action_masks, dist_summary


def build_probs(observed: Dict[int, Counter], static_by_id: Dict[int, List[int]],
                race_by_id: Dict[int, object], alpha: float = 5.0) -> Dict[int, Dict[int, float]]:
    """Hierarchically smoothed spell-choice distributions per monster."""
    family_counts: Dict[object, Counter] = defaultdict(Counter)
    for mid, counter in observed.items():
        for sid, n in counter.items():
            family_counts[race_by_id.get(mid)][sid] += n
    family_total = {r: sum(c.values()) for r, c in family_counts.items()}
    probs: Dict[int, Dict[int, float]] = {}
    for mid in set(static_by_id) | set(observed):
        race = race_by_id.get(mid)
        fam = family_counts.get(race, Counter())
        ftotal = max(1, family_total.get(race, 0))
        spells = set(static_by_id.get(mid, [])) | set(observed.get(mid, {})) | set(fam)
        if not spells:
            continue
        statik = set(static_by_id.get(mid, []))
        weights = {}
        for sid in spells:
            if sid < 0 or sid > 10_000_000:
                continue  # sentinel refs (e.g. 2**32+1) in static kit lists
            w = observed.get(mid, Counter()).get(sid, 0) \
                + alpha * (fam.get(sid, 0) / ftotal) * 10.0 \
                + (0.5 if sid in statik else 0.0)
            weights[sid] = w
        total = sum(weights.values()) or 1.0
        probs[mid] = {sid: w / total for sid, w in weights.items()}
    return probs


def load_empirical(path) -> jax.Array:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    max_mid = max((int(k) for k in raw), default=0)
    max_sid = max((int(s) for d in raw.values() for s in d
                   if 0 <= int(s) <= 10_000_000), default=0)
    mat = np.zeros((max_mid + 1, max_sid + 1), dtype=np.float32)
    for mid_s, dist in raw.items():
        for sid_s, p in dist.items():
            sid = int(sid_s)
            if 0 <= sid <= 10_000_000:
                mat[int(mid_s), sid] = float(p)
    return jnp.asarray(mat)


def empirical_actions(state, tables, cfg: Config, key, kits_mat,
                      deterministic: bool = False):
    """Factored actions for every actor, empirical-opponent style.

    Signature mirrors heuristic_actions (state, tables, cfg, ...) plus the
    kit matrix and an RNG key. Only the acting team's actions are consumed
    by the caller (same contract as heuristic_actions in rollouts).
    """
    masks = action_masks(state, tables, cfg)
    B, N = state["hp"].shape
    mids = jnp.clip(tables["monster_id"], 0, kits_mat.shape[0] - 1)
    sids = jnp.clip(tables["spell_ids"], 0, kits_mat.shape[1] - 1)
    probs = kits_mat[mids[:, :, None], sids]  # [B,N,S]
    pass_logit = jnp.full((B, N, 1), -3.0, dtype=jnp.float32)
    full_logits = jnp.concatenate([jnp.log(probs + 1e-9), pass_logit], axis=-1)
    neg = -1.0e9
    spell_logits = jnp.where(masks["spell"], full_logits, neg)
    if deterministic:
        spell = jnp.argmax(spell_logits, axis=-1)
    else:
        spell = jax.random.categorical(key, spell_logits)
    bidx = jnp.arange(B)[:, None]
    aidx = jnp.arange(N)[None, :]
    idx = jnp.minimum(spell, cfg.spells - 1)
    dmg_chosen = tables["spell_damage"][bidx, aidx, idx]
    is_dmg = (spell < cfg.spells) & (dmg_chosen > 0)
    hp = state["hp"]; max_hp = state["max_hp"]; team = state["team"]; alive = state["alive"]
    opp_mask = alive[:, None, :] & (team[:, None, :] != team[:, :, None])
    hp_masked = jnp.where(opp_mask, hp[:, None, :], jnp.full_like(hp[:, None, :], 1e18))
    lowest_opp = jnp.argmin(hp_masked, axis=-1)
    frac_missing = (max_hp - hp) / jnp.maximum(max_hp, 1.0)
    ally_mask = alive[:, None, :] & (team[:, None, :] == team[:, :, None])
    frac_masked = jnp.where(ally_mask, frac_missing[:, None, :], -1.0)
    most_injured = jnp.argmax(frac_masked, axis=-1)
    target = jnp.where(is_dmg, lowest_opp,
                       jnp.where(spell < cfg.spells, most_injured, 0))
    tm = jnp.take_along_axis(masks["target"], idx[:, :, None, None], axis=2)[:, :, 0, :]
    legal_t = jnp.take_along_axis(tm, jnp.clip(target, 0, N - 1)[:, :, None], axis=-1)[:, :, 0]
    fallback_t = jnp.argmax(jnp.where(tm, jnp.zeros_like(hp), -1.0), axis=-1)
    target = jnp.where(legal_t, target, fallback_t)
    target = jnp.where(spell < cfg.spells, target, 0).astype(jnp.int32)

    rmin_c = tables["spell_rmin"][bidx, aidx, idx]
    rmax_c = tables["spell_rmax"][bidx, aidx, idx]
    dist_a = dist_summary(state, cfg)
    move = jnp.where((spell < cfg.spells) & (dist_a > rmax_c), 0,
                     jnp.where((spell < cfg.spells) & (dist_a < rmin_c), 2, 1))
    move_legal = jnp.take_along_axis(masks["move"], move[:, :, None], axis=-1)[:, :, 0]
    move = jnp.where(move_legal, move, 1).astype(jnp.int32)
    return {"move": move, "spell": spell.astype(jnp.int32), "target": target}
