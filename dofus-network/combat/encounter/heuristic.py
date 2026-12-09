"""A deterministic opponent for the first training phase.

Self-play from a random policy mostly produces draws: neither side closes or
casts, and a 20-round cap turns the episode into a zero. That is a poor value
target and an even poorer policy gradient. The baseline here is deliberately
simple and readable — close if out of range, cast the best affordable spell at
the weakest valid target, heal the ally with the most missing HP — so the
learned policy has an opponent that actually finishes fights. Once the value
head has signal, the trainer can switch to self-play.

This is a training baseline, never a live policy: it has no map, no line of
sight and no spell cooldowns.
"""

from __future__ import annotations

from typing import Dict

# Same rule as env.py and model.py: the array library comes from the backend shim, so the scripted
# opponent runs on an installed copy (numpy, no jax) instead of only on the training box. Importing
# `jax` here directly kept `train.py`'s baseline unreachable on every jax-less host, and it was
# invisible because the training box always has jax.
from combat.encounter.backend import XP as jnp, at, jax

from combat.encounter.env import (Config, _HEAL_POWER_INDEX, _as_pairwise,
                                  _dist_legacy, _power_row_pick, _vec_or_scalar,
                                  action_masks, dist_summary)


def action_values(state: Dict[str, jax.Array], tables: Dict[str, jax.Array],
                  cfg: Config, attention: jax.Array = None, weight: float = 0.0):
    """The score tensor behind the scripted rule: [B, caster, spell, target], illegal at -1e9.

    Exposed because a channel that adds to a score has to be *priced against the score's own units*.
    A bid count of 0-4 added to a damage value in the hundreds is inert by arithmetic, not by
    design, and the only honest way to choose the weight is to look at the gap it must overturn.
    """
    masks = action_masks(state, tables, cfg)
    team = state["team"]
    acting = state["acting_team"][:, None]
    acting_actor = state["alive"] & (team == acting)

    # Per-spell power mirrors env exactly: reused env pickers, no duplicated
    # mapping -- damage reads the spell element's slot (neutral 0 -> earth 1,
    # `_power_row_pick`), heals read the fire/intelligence slot
    # (`_HEAL_POWER_INDEX`). state["power"] is [B,N] scalar or [B,N,5]
    # per-element; the scalar branch is the original broadcast, unchanged.
    element = tables["spell_element"]                         # [B,N,S]
    if state["power"].ndim == 2:
        power = (100.0 + state["power"]) / 100.0              # [B,N]
        damage = tables["spell_damage"] * power[:, :, None]   # [B,N,S]
        heal = tables["spell_heal"] * power[:, :, None]       # [B,N,S]
    else:
        bsz, n_actors, n_spells = element.shape
        power_rows = jnp.repeat(state["power"].reshape(bsz * n_actors, -1),
                                n_spells, axis=0)             # [B*N*S,5]
        flat_element = element.reshape(bsz * n_actors * n_spells)
        spell_power = _power_row_pick(
            power_rows, flat_element).reshape(element.shape)  # [B,N,S]
        heal_power = _power_row_pick(
            power_rows,
            jnp.full_like(flat_element, _HEAL_POWER_INDEX)).reshape(element.shape)
        damage = tables["spell_damage"] * ((100.0 + spell_power) / 100.0)
        heal = tables["spell_heal"] * ((100.0 + heal_power) / 100.0)
    onehot = jax_one_hot(tables["spell_element"], 5)          # [B,N,S,5]
    # Resistance of each *target* to each caster's spell element:
    # state.res [B,T,E], onehot [B,C,S,E] -> [B,C,S,T].
    target_res = jnp.einsum("bte,bcse->bcst", state["res"], onehot)
    damage = damage[:, :, :, None] * (1.0 - target_res / 100.0)
    if "spell_damage_elem" in tables:
        # Per-element pricing mirrors env: each element's EV scales by its
        # own power slot (neutral slot 0 reads earth, scalar boards
        # broadcast) and takes the *target's* resistance for that element,
        # summed over elements. No floor here -- the scalar branch above
        # never floored either; this is expected value in the same units.
        # Per-row authority mirrors env's `_vec_or_scalar` (env.py:376-383):
        # a row whose RAW vector sums to > 0 is priced by the vector even
        # when resistance zeroes it, while a zero raw vector is a legacy
        # scalar-only row (every official player row in an elem-present
        # Touch pack) and keeps the scalar total above -- spell-element
        # power pick (neutral -> earth) and resistance already applied
        # there. Heals never enter this block: they keep the scalar
        # `spell_heal` at the fire slot above, vector or no vector.
        vec = tables["spell_damage_elem"]                    # [B,C,S,5]
        if state["power"].ndim == 2:
            pf = (100.0 + state["power"]) / 100.0            # [B,C]
            priced = vec * pf[:, :, None, None]              # [B,C,S,5]
        else:
            pw = state["power"]                              # [B,C,5]
            pw = jnp.concatenate([pw[:, :, 1:2], pw[:, :, 1:]], axis=2)
            priced = vec * ((100.0 + pw) / 100.0)[:, :, None, :]
        vec_damage = jnp.einsum("bcse,bte->bcst", priced,
                                1.0 - state["res"] / 100.0)  # [B,C,S,T]
        # env's helper decides [rows] totals from a [rows,5] raw vector.
        # Transposing targets first puts the [B*C*S] row axis last, where
        # its condition broadcasts, so one helper call decides every
        # target for a (batch, caster, spell) row.
        n_targets = vec_damage.shape[3]
        vec_t = jnp.transpose(vec_damage, (3, 0, 1, 2)).reshape(n_targets, -1)
        scalar_t = jnp.transpose(damage, (3, 0, 1, 2)).reshape(n_targets, -1)
        picked = _vec_or_scalar(vec_t, scalar_t, vec.reshape(-1, vec.shape[-1]))
        damage = jnp.transpose(
            picked.reshape((n_targets,) + vec_damage.shape[:3]), (1, 2, 3, 0))
    hp_ratio = state["hp"] / jnp.maximum(state["max_hp"], 1.0)
    heal = heal[:, :, :, None] * (1.0 - hp_ratio[:, None, None, :])
    real_value = jnp.where(tables["spell_ally"][:, :, :, None],
                           heal, jnp.maximum(damage, 0.0))    # [B,N,S,T]
    # An instant kill is not a large damage number: it ends an actor whatever the bar says, and an
    # opponent that ranks spells by damage alone walks past its own. Measured, not assumed: on
    # 1,024 real boss boards zeroing *every* enemy mechanic column changed not one final HP value,
    # while zeroing the player's changed 52 and flipped 26 outcomes -- the scripted side simply
    # never expressed the 162 kill slots it was dealt. Price the removal above any damage the same
    # cast could do, and only on a target this actor can actually remove.
    kill = tables.get("spell_kill")
    if kill is not None:
        removable = ((team[:, :, None] != team[:, None, :])
                     & state["alive"][:, None, :])            # [B,N,T]
        real_value = real_value + (1.0e6 * kill.astype(real_value.dtype)[:, :, :, None]
                                   * removable[:, :, None, :])
    legal = masks["target"]
    value = jnp.full(legal.shape, -1.0e9, dtype=real_value.dtype)
    value = at(value)[:, :, :cfg.spells, :].set(real_value)
    value = jnp.where(legal, value, -1.0e9)
    if attention is not None:
        # no truth test on `weight`: inside a scan it can be a traced scalar, and `weight=0` must
        # stay exactly the shipped rule -- adding zero to a score is bit-identical, so the parity
        # holds without a Python branch
        value = value + weight * jnp.where(
            legal, jnp.asarray(attention, dtype=value.dtype)[:, None, None, :], 0.0)
    return value, legal, acting_actor


def heuristic_actions(state: Dict[str, jax.Array],
                      tables: Dict[str, jax.Array],
                      cfg: Config,
                      attention: jax.Array = None,
                      weight: float = 0.0) -> Dict[str, jax.Array]:
    """One team's turn. `attention` is the team's shared bid -- a [B,T] count of how many allies
    this actor's own first-hop plan already aimed at each target -- and `weight` prices it.

    With `weight=0`, which is every existing caller, this is the same arithmetic it always was. The
    wire is deliberately not a negotiation: one hop, computed from each actor's own uncoordinated
    preference, then read back by everyone. That is what makes it a *channel* rather than a planner,
    and what keeps it inside a `lax.scan`.

    The bid must be weighted against the units of the score it enters -- see `action_values`.
    """
    value, legal, acting_actor = action_values(state, tables, cfg, attention, weight)
    flat = value.reshape(value.shape[0], value.shape[1], -1)
    best = jnp.argmax(flat, axis=-1)
    n_targets = cfg.n_actors
    spell = best // n_targets
    target = best % n_targets
    has_real = jnp.any(legal[:, :, :cfg.spells, :], axis=(2, 3))
    spell = jnp.where(has_real, spell, cfg.spells)
    target = jnp.where(has_real, target, 0)

    # Movement is priced off the distance summary: the authored scalar on a
    # legacy board (bit-identical), the nearest living enemy on a pairwise
    # board. Per-target legality itself comes from `action_masks`, which is
    # already pairwise; the chosen ally target's own pair gap is applied to
    # the move below on vector boards.
    dist = dist_summary(state, cfg)[..., None]
    rmin = jnp.maximum(tables["spell_rmin"], 1)
    rmax = jnp.minimum(tables["spell_rmax"], cfg.max_dist)
    gap = jnp.clip(dist, rmin, rmax) - dist
    # If no spell can land this turn, pass while walking toward the closest
    # affordable enemy spell's range. Padding has no legal range on the board.
    candidate = (~tables["spell_ally"] & (tables["spell_ap"] <= state["ap"][..., None])
                 & (rmin <= rmax))
    nearest = jnp.argmin(jnp.where(candidate, jnp.abs(gap), jnp.inf), axis=2)
    destination = jnp.where(spell < cfg.spells, spell, nearest)[..., None]
    # Ally casts ignore distance only on legacy boards, where the env keeps
    # its bypass. On a pairwise board the walk is priced against the chosen
    # ally's own pair distance (below), so no zeroing applies there. Holding
    # is also preferable when the actor has no affordable enemy spell to move
    # into range for.
    legacy = _dist_legacy(state)
    gap = jnp.where(tables["spell_ally"] & legacy[:, None, None], 0, gap)
    delta = jnp.take_along_axis(gap, destination, axis=2)[..., 0]
    pair = _as_pairwise(state["dist"])
    pair_chosen = jnp.take_along_axis(pair, target[:, :, None], axis=2)[:, :, 0]
    rmin_chosen = jnp.take_along_axis(tables["spell_rmin"], destination, axis=2)[:, :, 0]
    rmax_chosen = jnp.take_along_axis(tables["spell_rmax"], destination, axis=2)[:, :, 0]
    ally_chosen = jnp.take_along_axis(
        tables["spell_ally"], destination, axis=2)[:, :, 0]
    pair_gap = (jnp.clip(pair_chosen, rmin_chosen,
                         jnp.maximum(rmax_chosen, rmin_chosen)) - pair_chosen)
    delta = jnp.where(ally_chosen & ~legacy, pair_gap, delta)
    away = 4 if cfg.n_moves == 5 else 2
    move = jnp.where(delta < 0, 0, jnp.where(delta > 0, away, 1))
    move = jnp.where(acting_actor & (has_real | jnp.any(candidate, axis=2)), move, 1)
    return {"move": move.astype(jnp.int32),
            "spell": jnp.where(acting_actor, spell, cfg.spells).astype(jnp.int32),
            "target": jnp.where(acting_actor, target, 0).astype(jnp.int32)}


def jax_one_hot(values: jax.Array, depth: int) -> jax.Array:
    """One-hot that tolerates the -1 padding element."""
    clipped = jnp.clip(values.astype(jnp.int32), 0, depth - 1)
    return jnp.eye(depth, dtype=jnp.float32)[clipped]
