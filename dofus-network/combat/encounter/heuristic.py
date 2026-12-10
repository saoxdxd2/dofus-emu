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

from combat.encounter.env import (Config, LIMIT_TABLES, _HEAL_POWER_INDEX,
                                  _as_pairwise, _dist_legacy, _grid_ctx,
                                  _grid_pair_matrix, _power_row_pick,
                                  _vec_or_scalar, action_masks, dist_summary)


def _buff_info(tables: Dict[str, jax.Array]):
    """`(is_buff, ally_eff)`: which spell rows are buffs/stat-ups, and the ally
    flag with those rows corrected.

    Optional buff columns (any may be absent; absent => legacy behaviour):
      - `spell_buff_resist` [B,N,S,5] percent resist per element (Feathering 210-214).
      - `spell_buff_ap` [B,N,S] flat AP granted.
      - `spell_buff_mp` [B,N,S] flat MP granted.
      - `spell_buff_power` [B,N,S] percent damage/power granted.
      - `spell_shield` [B,N,S] flat shield/DR granted (HP-equivalent).

    `live_adapter.spell_row_from_level` sets `ally = dmg == 0 and heal > 0`, so a
    pure buff row can ship damage 0 / heal 0 / ally False and the env mask offers
    it only on enemies. Present buff signal => ally-targeted here regardless of
    shipped `spell_ally`. Positive `spell_ap_delta`/`spell_mp_delta` also count as
    buff signal (env already applies them).
    """
    ally = tables["spell_ally"]
    signals = []
    resist = tables.get("spell_buff_resist")
    if resist is not None:
        signals.append(jnp.sum(jnp.clip(jnp.asarray(resist), 0.0, None), axis=-1) > 0)
    for key in ("spell_buff_ap", "spell_buff_mp", "spell_buff_power", "spell_buff_range",
                "spell_shield", "spell_buff_shield"):
        col = tables.get(key)
        if col is not None:
            signals.append(jnp.asarray(col) > 0.0)
    for key in ("spell_range_buff",):
        col = tables.get(key)
        if col is not None:
            signals.append(jnp.asarray(col) > 0.0)
    for key in ("spell_ap_delta", "spell_mp_delta"):
        col = tables.get(key)
        if col is not None:
            signals.append(jnp.asarray(col) > 0.0)
    if not signals:
        return None, ally
    is_buff = signals[0]
    for sig in signals[1:]:
        is_buff = is_buff | sig
    # Don't reclassify damaging/kill rows as buffs (mixed rows stay damage).
    dmg = jnp.asarray(tables["spell_damage"]) > 0.0
    heal = jnp.asarray(tables.get("spell_heal", jnp.zeros_like(tables["spell_damage"]))) > 0.0
    kill = tables.get("spell_kill")
    has_kill = jnp.asarray(kill) > 0.0 if kill is not None else jnp.zeros_like(dmg)
    dmg_like = dmg | has_kill
    vec = tables.get("spell_damage_elem")
    if vec is not None:
        dmg_like = dmg_like | (jnp.sum(jnp.abs(jnp.asarray(vec)), axis=-1) > 0.0)
    is_buff = is_buff & ~dmg_like
    return is_buff, ally | is_buff


def precompute_tables(tables: Dict[str, jax.Array]) -> Dict[str, object]:
    """Corpus-constant heuristic inputs for one table set, computed once.

    Everything here is a pure function of `tables` (never of `state`), so a
    training scan can build it once before the scan and pass it to every
    micro-step instead of recomputing it per step: the buff classification
    (`_buff_info` over the [B,N,S(,5)] buff/damage columns), the spell-element
    one-hot, the per-row damage-vector presence flag, and the clipped buff
    duration. Values are identical to the inline computations they replace;
    `masks` are state-dependent and are not part of this bundle (callers that
    already computed `action_masks` for the policy pass those separately).
    """
    pre: Dict[str, object] = {
        "buff_info": _buff_info(tables),
        "onehot": jax_one_hot(tables["spell_element"], 5),
    }
    if "spell_damage_elem" in tables:
        pre["vec_rows"] = jnp.sum(
            jnp.asarray(tables["spell_damage_elem"]), axis=-1) > 0.0
    if "spell_duration" in tables:
        dur = tables["spell_duration"].astype(jnp.float32)
        pre["duration"] = jnp.where(dur < 0.0, 6.0, jnp.clip(dur, 1.0, 6.0))
    return pre


def _resolve_precomputed(precomputed, buff_info, masks):
    """Normalize the optional precomputed inputs shared by the entry points.

    `precomputed` is either a dict from `precompute_tables` (any of
    `buff_info`/`onehot`/`vec_rows`/`duration`, plus optionally `masks`), a
    bare `(is_buff, ally_eff)` buff-info tuple, or None. Explicit `buff_info`/
    `masks` arguments win over dict entries. Returns `(pre, buff_info, masks)`
    with `pre` a dict or None; all-None means compute everything inline,
    exactly as before.
    """
    pre = None
    if precomputed is not None:
        if isinstance(precomputed, dict):
            pre = precomputed
        elif isinstance(precomputed, (tuple, list)) and len(precomputed) == 2:
            if buff_info is None:
                buff_info = (precomputed[0], precomputed[1])
        else:
            raise TypeError(
                "precomputed must be a dict from precompute_tables(), a "
                "(is_buff, ally_eff) tuple, or None")
    if pre is not None:
        if buff_info is None and "buff_info" in pre:
            buff_info = pre["buff_info"]
        if masks is None and "masks" in pre:
            masks = pre["masks"]
    return pre, buff_info, masks


def action_values(state: Dict[str, jax.Array], tables: Dict[str, jax.Array],
                  cfg: Config, attention: jax.Array = None, weight: float = 0.0,
                  precomputed=None, *, buff_info=None, masks=None):
    """The score tensor behind the scripted rule: [B, caster, spell, target], illegal at -1e9.

    Exposed because a channel that adds to a score has to be *priced against the score's own units*.
    A bid count of 0-4 added to a damage value in the hundreds is inert by arithmetic, not by
    design, and the only honest way to choose the weight is to look at the gap it must overturn.
    """
    pre, buff_info, masks = _resolve_precomputed(precomputed, buff_info, masks)
    if masks is None:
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
    _onehot = pre.get("onehot") if pre is not None else None
    onehot = _onehot if _onehot is not None else jax_one_hot(
        tables["spell_element"], 5)          # [B,N,S,5]
    # Resistance of each *target* to each caster's spell element:
    # state.res [B,T,E], onehot [B,C,S,E] -> [B,C,S,T].
    target_res = jnp.einsum("bte,bcse->bcst", state["res"], onehot)
    damage = damage[:, :, :, None] * (1.0 - target_res / 100.0)
    scalar_damage = damage            # pre-vector total, for buff EV below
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
    is_buff, ally_eff = buff_info if buff_info is not None else _buff_info(tables)
    if is_buff is None:
        real_value = jnp.where(tables["spell_ally"][:, :, :, None],
                               heal, jnp.maximum(damage, 0.0))    # [B,N,S,T]
    else:
        # --- buff/stat-up valuation: expected value of the buff -------------
        # Buffs are priced as HP-equivalent EV over their duration, capped and
        # discounted so they never outrank a real kill and don't spam.
        # incoming_e[t]: opposing team's per-turn EV in element e against t
        # (each opposing actor repeats its best per-AP damaging line for its
        # full AP budget). Same EV basis as damage selection.
        scalar_elem = scalar_damage[:, :, :, :, None] * onehot[:, :, :, None, :]
        if "spell_damage_elem" in tables:
            vec_elem = jnp.einsum("bcse,bte->bcste", priced,
                                  1.0 - state["res"] / 100.0)   # [B,C,S,T,E]
            _vec_rows = pre.get("vec_rows") if pre is not None else None
            vec_rows = _vec_rows if _vec_rows is not None else (
                jnp.sum(tables["spell_damage_elem"], axis=-1) > 0)
            dmg_elem = jnp.where(vec_rows[:, :, :, None, None],
                                 vec_elem, scalar_elem)
        else:
            dmg_elem = scalar_elem                       # [B,C,S,T,E]
        ap_cost = tables["spell_ap"]
        valid_hit = ((dmg_elem > 0.0)
                     & ~ally_eff[:, :, :, None, None]
                     & (ap_cost[:, :, :, None, None] > 0.0)
                     & (ap_cost[:, :, :, None, None]
                        <= state["ap_max"][:, :, None, None, None])
                     & state["alive"][:, :, None, None, None])
        per_ap = jnp.where(valid_hit,
                           dmg_elem / jnp.maximum(
                               ap_cost[:, :, :, None, None], 1.0), 0.0)
        turn_ev = (jnp.max(per_ap, axis=2)
                   * state["ap_max"][:, :, None, None])  # [B,A,T,E] per actor
        opposing = team[:, :, None] != team[:, None, :]  # [B,A,T]
        incoming = jnp.sum(jnp.where(opposing[:, :, :, None], turn_ev, 0.0),
                           axis=1)                       # [B,T,E]
        incoming_total = jnp.sum(incoming, axis=-1)      # [B,T]
        # Recipient's best damaging turn: max over opposing targets of
        # turn_ev summed over elements (one AP budget, spent once). Used
        # to price MP/range enablement (below), mirroring the AP unlock.
        best_turn_ev = jnp.max(
            jnp.where(opposing, jnp.sum(turn_ev, axis=-1), 0.0), axis=2)  # [B,A]
        _duration = pre.get("duration") if pre is not None else None
        if _duration is not None:
            duration = _duration
        elif "spell_duration" in tables:
            dur = tables["spell_duration"].astype(jnp.float32)
            duration = jnp.where(dur < 0.0, 6.0, jnp.clip(dur, 1.0, 6.0))
        else:
            duration = jnp.ones_like(ap_cost)
        # Diminishing returns / anti-spam: no buff when pointless.
        # Optional `spell_cooldown` (>0 means unavailable) or
        # `spell_buff_active` (per-target) zero the value.
        usable = jnp.ones_like(ap_cost, dtype=bool)
        cd = tables.get("spell_cooldown")
        if cd is not None:
            usable = usable & (jnp.asarray(cd) <= 0.0)
        active = tables.get("spell_buff_active")         # [B,N,S,T] or [B,T]
        if active is not None:
            active = jnp.asarray(active)
            if active.ndim == 2:
                active = active[:, None, None, :]
            elif active.ndim == 3:
                # [B,N,T] or [B,S,T] ambiguous; assume [B,N,T]
                active = active[:, :, None, :]
            usable_t = usable[:, :, :, None] & (active <= 0.0)
        else:
            usable_t = usable[:, :, :, None]

        buff_value = jnp.zeros_like(damage)
        resist = tables.get("spell_buff_resist")
        if resist is not None:
            # Marginal prevention only: points of buff past the 100 cap
            # (base+buff crossing) prevent nothing. `incoming` is
            # post-resist, so recover per-element PRE-resist incoming
            # and credit the marginal fraction of that -- guarding
            # base res >= 100 (denominator would vanish; incoming is
            # already 0 there and the marginal fraction is 0).
            base_res = jnp.asarray(state["res"])          # [B,T,E]
            buff_resist = jnp.clip(jnp.asarray(resist), 0.0, 100.0)  # [B,C,S,E]
            marginal = (jnp.clip(base_res[:, None, None, :, :]
                                 + buff_resist[:, :, :, None, :], 0.0, 100.0)
                        - jnp.clip(base_res, 0.0, 100.0)[:, None, None, :, :]) / 100.0
            denom = jnp.maximum(1.0 - base_res / 100.0, 1.0e-3)
            pre_incoming = jnp.where(base_res >= 100.0, 0.0,
                                     incoming / denom)   # [B,T,E]
            prevented = (jnp.einsum("bcste,bte->bcst", marginal, pre_incoming)
                         * jnp.minimum(duration[:, :, :, None], 3.0))
            prevented = jnp.minimum(prevented, state["hp"][:, None, None, :] * 0.5)
            # Only meaningful when there is incoming damage to prevent.
            prevented = jnp.where(incoming_total[:, None, None, :] > 0.0,
                                  prevented, 0.0)
            buff_value = buff_value + prevented

        # Caster's own best per-AP damage (for AP/power buff valuation).
        self_hit = ((dmg_elem > 0.0)
                    & ~ally_eff[:, :, :, None, None]
                    & (ap_cost[:, :, :, None, None] > 0.0))
        self_per_ap = jnp.where(self_hit,
                                dmg_elem / jnp.maximum(ap_cost[:, :, :, None, None], 1.0),
                                0.0)
        # [B,C] best total per-AP across spells/targets/elements
        self_best_per_ap = jnp.max(jnp.sum(self_per_ap, axis=-1), axis=(2, 3))
        remaining_casts = jnp.maximum(state["ap_max"][:, :, None, None]
                                      / jnp.maximum(ap_cost[:, :, :, None], 1.0), 1.0)
        remaining_casts = jnp.minimum(remaining_casts, 4.0)

        ap_buff = tables.get("spell_buff_ap")
        if ap_buff is not None:
            gain = jnp.clip(jnp.asarray(ap_buff), 0.0, 12.0)
            outgoing = jnp.sum(jnp.where(opposing[:, :, :, None], turn_ev, 0.0), axis=2)
            outgoing_total = jnp.sum(outgoing, axis=-1)  # [B,A]
            out_per_ap = outgoing_total / jnp.maximum(state["ap_max"], 1.0)  # [B,A]
            # Base: extra AP converts to damage at recipient's per-AP rate.
            val = (gain[:, :, :, None] * out_per_ap[:, None, None, :]
                   * jnp.minimum(duration[:, :, :, None], 3.0))
            # Enable: recipient has a damaging spell that is unaffordable now but
            # affordable with gain (range/LoS ignored - this is a coarse heuristic).
            dmg_total = jnp.sum(dmg_elem, axis=-1)  # [B,C,S,T]
            is_dmg = (dmg_total > 0.0) & ~ally_eff[:, :, :, None] & (ap_cost[:, :, :, None] > 0.0)
            # best damage per potential caster
            caster_best_dmg = jnp.max(jnp.where(is_dmg, dmg_total, 0.0), axis=(2, 3))  # [B,C]
            caster_min_ap = jnp.min(jnp.where(is_dmg, ap_cost[:, :, :, None], jnp.inf), axis=(2, 3))  # [B,C]
            # recipient T benefits if T has a spell unaffordable now but affordable with gain
            # Use recipient's own spell rows: index by target as caster slot.
            tgt_best_dmg = caster_best_dmg[:, None, None, :]  # [B,1,1,T]
            tgt_min_ap = caster_min_ap[:, None, None, :]
            tgt_ap_max = state["ap_max"][:, None, None, :]
            unlock = (tgt_min_ap < jnp.inf) & (tgt_min_ap > tgt_ap_max) & (tgt_min_ap <= tgt_ap_max + gain[:, :, :, None])
            val = val + jnp.where(unlock, tgt_best_dmg * 0.35 * jnp.minimum(duration[:, :, :, None], 2.0), 0.0)
            has_dmg_line = tgt_min_ap < jnp.inf
            val = jnp.where((outgoing_total[:, None, None, :] > 0.0) | (has_dmg_line & (gain[:, :, :, None] > 0)), val, 0.0)
            val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            buff_value = buff_value + val

        mp_buff = tables.get("spell_buff_mp")
        if mp_buff is not None:
            gain = jnp.clip(jnp.asarray(mp_buff), 0.0, 6.0)
            # MP only valuable when out of range now but a legal hit exists within gain.
            dist = dist_summary(state, cfg)
            # can any damaging spell of target hit an enemy if dist reduced by gain?
            # approximate: target currently out of range of its best spell
            # Use incoming_total>0 as proxy "there is a fight" and dist pressure.
            dist_gap = jnp.clip(dist[:, None, None, :] - 1.0, 0.0, float(cfg.max_dist))
            in_reach = dist_gap <= gain[:, :, :, None]
            needs_move = dist_gap > 0.0
            # Enabled-hit EV (mirrors AP unlock 0.35): MP is worth the
            # fraction of the hit it unlocks, not a flat rate per point.
            val = jnp.where(needs_move & in_reach,
                            best_turn_ev[:, None, None, :] * 0.35
                            * jnp.minimum(duration[:, :, :, None], 2.0),
                            0.0)
            val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            buff_value = buff_value + val

        power_buff = tables.get("spell_buff_power")
        if power_buff is not None:
            pct = jnp.clip(jnp.asarray(power_buff), 0.0, 300.0) / 100.0
            outgoing = jnp.sum(jnp.where(opposing[:, :, :, None], turn_ev, 0.0), axis=2)
            outgoing_total = jnp.sum(outgoing, axis=-1)  # [B,A]
            val = (pct[:, :, :, None]
                   * outgoing_total[:, None, None, :]
                   * jnp.minimum(duration[:, :, :, None], 3.0))
            val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            buff_value = buff_value + jnp.where(outgoing_total[:, None, None, :] > 0.0, val, 0.0)

        # Positive ap/mp deltas are existing env mechanics (MECH_TABLES) - value them.
        for key, kind in (("spell_ap_delta", "ap"), ("spell_mp_delta", "mp")):
            col = tables.get(key)
            if col is None:
                continue
            if kind == "ap" and tables.get("spell_buff_ap") is not None:
                continue
            if kind == "mp" and tables.get("spell_buff_mp") is not None:
                continue
            gain = jnp.clip(jnp.asarray(col), 0.0, 12.0)
            if kind == "ap":
                outgoing = jnp.sum(jnp.where(opposing[:, :, :, None], turn_ev, 0.0), axis=2)
                outgoing_total = jnp.sum(outgoing, axis=-1)
                out_per_ap = outgoing_total / jnp.maximum(state["ap_max"], 1.0)
                val = (gain[:, :, :, None] * out_per_ap[:, None, None, :]
                       * jnp.minimum(duration[:, :, :, None], 3.0))
                val = jnp.where(outgoing_total[:, None, None, :] > 0.0, val, 0.0)
                val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            else:
                dist = dist_summary(state, cfg)
                dist_gap = jnp.clip(dist[:, None, None, :] - 1.0, 0.0, float(cfg.max_dist))
                in_reach = dist_gap <= gain[:, :, :, None]
                needs_move = dist_gap > 0.0
                val = jnp.where(needs_move & in_reach,
                                best_turn_ev[:, None, None, :] * 0.35
                                * jnp.minimum(duration[:, :, :, None], 2.0),
                                0.0)
                val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            buff_value = buff_value + val

        range_buff = tables.get("spell_buff_range")
        if range_buff is None:
            range_buff = tables.get("spell_range_buff")
        if range_buff is not None:
            gain = jnp.clip(jnp.asarray(range_buff), 0.0, 12.0)
            dist = dist_summary(state, cfg)
            # Value range if it enables an attack: nearest enemy out of max range but within gain.
            # Approximate: any opposing actor exists and distance gap closable.
            enemy_alive = ((team[:, :, None] != team[:, None, :])
                           & state["alive"][:, None, :])
            # dist is [B,T] distance from team perspective? In this env dist is per-actor.
            # Use dist_gap vs gain similar to mp.
            dist_gap = jnp.clip(dist[:, None, None, :] - 1.0, 0.0, float(cfg.max_dist))
            in_reach = dist_gap <= gain[:, :, :, None]
            needs = dist_gap > 0.0
            val = jnp.where(needs & in_reach,
                            best_turn_ev[:, None, None, :] * 0.35
                            * jnp.minimum(duration[:, :, :, None], 2.0),
                            0.0)
            val = jnp.minimum(val, state["hp"][:, None, None, :] * 0.5)
            buff_value = buff_value + val

        shield = tables.get("spell_shield")
        if shield is None:
            shield = tables.get("spell_buff_shield")
        if shield is not None:
            sh = jnp.clip(jnp.asarray(shield), 0.0, None)
            # Shield value = min(shield, expected incoming over duration).
            val = jnp.minimum(sh[:, :, :, None] * jnp.minimum(duration[:, :, :, None], 3.0),
                             incoming_total[:, None, None, :] * jnp.minimum(duration[:, :, :, None], 3.0))
            val = jnp.minimum(val, state["hp"][:, None, None, :])
            val = jnp.where(incoming_total[:, None, None, :] > 0.0, val, 0.0)
            buff_value = buff_value + val

        # Pointless / unavailable buffs score 0 and are not selectable.
        buff_value = jnp.where(usable_t, buff_value, 0.0)
        near = 1.0 - jnp.clip(dist_summary(state, cfg), 0.0, float(cfg.max_dist)) / float(cfg.max_dist)
        has_real_buff = buff_value > 0.0
        buff_value = jnp.where(has_real_buff,
                               buff_value + (1.0e-3 * near[:, None, None, :]
                                             + 1.0e-5 * (1.0 - hp_ratio)[:, None, None, :]),
                               0.0)
        buff_value = jnp.where(is_buff[:, :, :, None], buff_value, 0.0)
        # Mark unusable/pointless buff slots as illegal so we pass instead of spamming.
        unusable_buff = is_buff[:, :, :, None] & (~usable_t | ~has_real_buff)
        real_value = jnp.where(ally_eff[:, :, :, None],
                               heal + buff_value,
                               jnp.maximum(damage, 0.0))    # [B,N,S,T]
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
    if is_buff is not None:
        # The env mask keys ally-ness off `spell_ally`, so a buff row the
        # adapter shipped ally=False is offered only on enemies. Rebuild
        # its target legality the ally way (same team incl. self, alive,
        # AP affordable, env range rule below -- not range-ignored), for
        # buff slots only; every other slot keeps the env mask verbatim.
        act_corr = acting_actor
        if getattr(cfg, "sequential_casts", False) and "turn_pos" in state:
            act_corr = act_corr & (
                jnp.arange(cfg.n_actors)[None, :] == state["turn_pos"][:, None])
            if "actor_done" in state:
                act_corr = act_corr & ~state["actor_done"]
        # Env range rule for ally casts, mirrored from action_masks/step
        # (`range_ok`): pairwise distance inside [rmin, rmax] over the
        # MP-reachable interval (the walk+snap in step lands on a reachable
        # legal distance, so current-distance-only would wrongly reject
        # casts the env accepts after walking), with the ally+dist_legacy
        # bypass and the vector self-pair pinned at 0. Grid boards read
        # arena BFS distance in place of the pairwise entry, exactly as
        # action_masks does; alignment/LoS stay step-enforced there (the
        # sequential failsafe ends the turn if one slips through). Without
        # this intersection the rebuild above admitted ally casts the env
        # rejects on range (e.g. rmax=0 rows), and the illegal retry never
        # terminated the actor's turn.
        _pair = _as_pairwise(state["dist"])                  # [B,N,T]
        _legacy = _dist_legacy(state)                        # [B]
        _gctx = _grid_ctx(state)
        if _gctx is not None:
            _raw = _grid_pair_matrix(_gctx, _gctx["cell"])
            _valid = (_gctx["row_valid"][:, None, None]
                      & (_gctx["cell"][:, :, None] >= 0)
                      & (_gctx["cell"][:, None, :] >= 0))
            _pair = jnp.where(_valid, _raw, _pair)
        _reach_lo = jnp.maximum(_pair - state["mp"][:, :, None], 1.0)
        _reach_hi = jnp.minimum(_pair + state["mp"][:, :, None],
                                float(cfg.max_dist))
        _self_vec = (jnp.eye(cfg.n_actors, dtype=bool)[None, :, :]
                     & ~_legacy[:, None, None])
        _reach_lo = jnp.where(_self_vec, _pair, _reach_lo)
        _reach_hi = jnp.where(_self_vec, _pair, _reach_hi)
        _in_range = ((_reach_lo[:, :, None, :]
                      <= tables["spell_rmax"][:, :, :, None])
                     & (tables["spell_rmin"][:, :, :, None]
                        <= _reach_hi[:, :, None, :]))       # [B,N,S,T]
        _range_ok = jnp.where(
            ally_eff[:, :, :, None] & _legacy[:, None, None, None],
            jnp.ones_like(_in_range), _in_range)
        buff_legal = (act_corr[:, :, None, None]
                      & (state["ap"][:, :, None, None]
                         >= tables["spell_ap"][:, :, :, None])
                      & (team[:, :, None, None] == team[:, None, None, :])
                      & state["alive"][:, None, None, :]
                      & _range_ok)
        # Cast limits, mirrored from action_masks (per-turn/per-fight caps,
        # cooldown counters, per-target cap): the rebuild above otherwise
        # re-offers a capped buff every micro-step, and each retry is a
        # no-op in env (measured: self-buff lands once, arms its cooldown,
        # then loops at the leftover AP for the rest of the scan).
        if any(_k in tables for _k in LIMIT_TABLES):
            _bsz = state["hp"].shape[0]
            _sdim = tables["spell_ap"].shape[2]
            _cturn = state.get("cast_turn_counts",
                               jnp.zeros((_bsz, cfg.n_actors, _sdim)))
            _cfight = state.get("cast_fight_counts",
                                jnp.zeros((_bsz, cfg.n_actors, _sdim)))
            _ctarget = state.get(
                "cast_target_counts",
                jnp.zeros((_bsz, cfg.n_actors, _sdim, cfg.n_actors)))
            if "cast_cooldowns" in state:
                _cd = state["cast_cooldowns"]
            elif "spell_initial_cooldown" in tables:
                _cd = jnp.maximum(
                    jnp.asarray(tables["spell_initial_cooldown"],
                                dtype=jnp.float32), 0.0)
            else:
                _cd = jnp.zeros((_bsz, cfg.n_actors, _sdim))
            _lim_ok = (_cd[:, :, :_sdim] <= 0.0)[:, :, :, None]
            if "spell_max_cast_turn" in tables:
                _lim = tables["spell_max_cast_turn"]
                _lim_ok = _lim_ok & ((_lim <= 0.0)
                                     | (_cturn < _lim))[:, :, :, None]
            if "spell_max_cast_fight" in tables:
                _lim = tables["spell_max_cast_fight"]
                _lim_ok = _lim_ok & ((_lim <= 0.0)
                                     | (_cfight < _lim))[:, :, :, None]
            if "spell_max_cast_target" in tables:
                _lim = tables["spell_max_cast_target"]
                _lim_ok = _lim_ok & ((_lim[:, :, :, None] <= 0.0)
                                     | (_ctarget < _lim[:, :, :, None]))
            buff_legal = buff_legal & _lim_ok
        full_buff = jnp.zeros(legal.shape[:3], dtype=bool)
        full_buff = at(full_buff)[:, :, :cfg.spells].set(is_buff)
        full_legal = jnp.zeros(legal.shape, dtype=bool)
        full_legal = at(full_legal)[:, :, :cfg.spells, :].set(buff_legal)
        legal = jnp.where(full_buff[:, :, :, None], full_legal, legal)
        if unusable_buff is not None:
            full_bad = jnp.zeros(legal.shape, dtype=bool)
            full_bad = at(full_bad)[:, :, :cfg.spells, :].set(unusable_buff)
            legal = legal & ~full_bad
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
                      weight: float = 0.0,
                      precomputed=None, *,
                      buff_info=None, masks=None) -> Dict[str, jax.Array]:
    """One team's turn. `attention` is the team's shared bid -- a [B,T] count of how many allies
    this actor's own first-hop plan already aimed at each target -- and `weight` prices it.

    With `weight=0`, which is every existing caller, this is the same arithmetic it always was. The
    wire is deliberately not a negotiation: one hop, computed from each actor's own uncoordinated
    preference, then read back by everyone. That is what makes it a *channel* rather than a planner,
    and what keeps it inside a `lax.scan`.

    The bid must be weighted against the units of the score it enters -- see `action_values`.

    Buff sequencing (DB preference): measured monster turns cast damage
    first and buff with leftover AP in 5 of 6 buff sequences, buffing
    first mostly when damage is infeasible. So when a legal damaging
    cast and a legal buff both fit the actor's remaining AP this step,
    buff entries are masked for this step only -- the damage fires now
    and the buff, still legal on the next step with the remainder,
    fires then (per-action sequential loop). When damage is infeasible
    or the pair does not fit, no mask applies and raw value decides:
    at Feathering scale prevented (~3.6) loses to a full damage cast
    (~18), so AP-scarce turns still hit first.
    """
    # Buff info is resolved once here and shared with `action_values` (which
    # previously computed it, then this function computed it again). Callers
    # in a scan pass `precompute_tables(tables)` / the masks they already
    # computed for the policy, so neither is recomputed per micro-step.
    pre, buff_info, masks = _resolve_precomputed(precomputed, buff_info, masks)
    if buff_info is None:
        buff_info = _buff_info(tables)
    _pre = dict(pre) if pre is not None else {}
    _pre["buff_info"] = buff_info
    value, legal, acting_actor = action_values(
        state, tables, cfg, attention, weight,
        precomputed=_pre, buff_info=buff_info, masks=masks)
    is_buff, ally_eff = buff_info
    if is_buff is not None:
        real_legal = legal[:, :, :cfg.spells, :]              # [B,N,S,T]
        legal_spell = jnp.any(real_legal, axis=3)              # [B,N,S]
        spell_ap = tables["spell_ap"]
        dmg_ap = jnp.min(jnp.where(
            legal_spell & ~ally_eff & ~is_buff, spell_ap, jnp.inf), axis=2)
        buff_ap = jnp.min(jnp.where(
            legal_spell & is_buff, spell_ap, jnp.inf), axis=2)
        both_fit = (jnp.isfinite(dmg_ap) & jnp.isfinite(buff_ap)
                    & (dmg_ap + buff_ap <= state["ap"]))      # [B,N]
        # Prefer buff before attack when both fit at turn start (full AP).
        # Never defer a lethal kill. Only once (fresh turn) to avoid buff spam.
        full_dmg = jnp.zeros(value.shape[:3], dtype=bool)
        full_dmg = at(full_dmg)[:, :, :cfg.spells].set(~ally_eff & ~is_buff)
        kill_now = jnp.any(jnp.where(full_dmg[:, :, :, None], value, -1.0e9) >= 1.0e6,
                           axis=(2, 3))
        fresh_turn = state["ap"] >= state["ap_max"] - 1e-6
        defer = both_fit & ~kill_now & fresh_turn
        value = jnp.where(full_dmg[:, :, :, None] & defer[:, :, None, None],
                          -1.0e9, value)
        # After first action (not fresh turn), don't re-buff if a damage action is legal.
        has_dmg = jnp.any(jnp.where(full_dmg[:, :, :, None], legal, False), axis=(2, 3))
        full_buff = jnp.zeros(value.shape[:3], dtype=bool)
        full_buff = at(full_buff)[:, :, :cfg.spells].set(is_buff)
        value = jnp.where(full_buff[:, :, :, None] & (~fresh_turn)[:, :, None, None] & has_dmg[:, :, None, None],
                          -1.0e9, value)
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
    candidate = (~ally_eff & (tables["spell_ap"] <= state["ap"][..., None])
                 & (rmin <= rmax))
    nearest = jnp.argmin(jnp.where(candidate, jnp.abs(gap), jnp.inf), axis=2)
    destination = jnp.where(spell < cfg.spells, spell, nearest)[..., None]
    # Ally casts ignore distance only on legacy boards, where the env keeps
    # its bypass. On a pairwise board the walk is priced against the chosen
    # ally's own pair distance (below), so no zeroing applies there. Holding
    # is also preferable when the actor has no affordable enemy spell to move
    # into range for.
    legacy = _dist_legacy(state)
    # `ally_eff`, not raw `spell_ally`: a shipped buff row carries
    # ally=False (adapter: ally = dmg==0 and heal>0) yet `_buff_info`
    # reclassifies it ally-targeted. Keying the walk off the raw flag
    # priced a legacy buff against the buff row's own range-1 window at
    # the enemy distance and walked instead of holding.
    gap = jnp.where(ally_eff & legacy[:, None, None], 0, gap)
    delta = jnp.take_along_axis(gap, destination, axis=2)[..., 0]
    pair = _as_pairwise(state["dist"])
    pair_chosen = jnp.take_along_axis(pair, target[:, :, None], axis=2)[:, :, 0]
    rmin_chosen = jnp.take_along_axis(tables["spell_rmin"], destination, axis=2)[:, :, 0]
    rmax_chosen = jnp.take_along_axis(tables["spell_rmax"], destination, axis=2)[:, :, 0]
    ally_chosen = jnp.take_along_axis(
        ally_eff, destination, axis=2)[:, :, 0]
    pair_gap = (jnp.clip(pair_chosen, rmin_chosen,
                         jnp.maximum(rmax_chosen, rmin_chosen)) - pair_chosen)
    delta = jnp.where(ally_chosen & ~legacy[:, None], pair_gap, delta)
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
