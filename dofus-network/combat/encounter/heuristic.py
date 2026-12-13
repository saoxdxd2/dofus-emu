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
                                  _as_pairwise, _dest_abs_table,
                                  _dest_raw_from_abs, _dist_legacy, _grid_ctx,
                                  _grid_pair, _grid_pair_matrix, _heal_stat_row,
                                  _power_row_pick,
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
      - `spell_range_delta` [B,N,S] positive caster-range delta and
        `spell_range_spell_delta` [B,N,S] per-spell delta (either sign)
        and `spell_range_lock` [B,N,S] boostability toggle: the range
        family `live_adapter._apply_range_columns` flips pure rows to
        ally, so they are buff signals here too. `spell_range_steal`
        is NOT a buff signal (steals are enemy-targeted, no ally flip
        at the adapter; valuing a steal needs a victim range pool the
        env does not carry yet -- see `_effective_rmax`).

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
    # Range-modifier family (spell_range_* tables, live_adapter
    # MECH_TABLE_ROW_KEYS): positive caster delta, any-signed per-spell
    # delta and the lock toggle mirror the adapter's pure-row ally flip
    # (`_apply_range_columns`). Valuation credits only the positive
    # parts (below); a negative/toggle-only row prices 0 here and is
    # marked unusable downstream, exactly like a pointless buff.
    _rd = tables.get("spell_range_delta")
    if _rd is not None:
        signals.append(jnp.asarray(_rd) > 0.0)
    _psd = tables.get("spell_range_spell_delta")
    if _psd is not None:
        signals.append(jnp.asarray(_psd) != 0.0)
    _lock = tables.get("spell_range_lock")
    if _lock is not None:
        signals.append(jnp.asarray(_lock) != 0.0)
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


def _per_spell_range_delta(tables: Dict[str, jax.Array]):
    """Per-spell range delta resolved onto the spell it MODIFIES: [B,N,S].

    Semantics verified in `mechanics.range_columns_for_effects` (281 + /
    294 -, `value` flat magnitude, `diceNum` = referenced spell id): the
    emitted `spell_range_spell_delta` sits on the CARRIER row and
    `spell_range_spell` carries the referenced id (0 = none), so the
    delta for slot S is the sum over carrier slots C of this actor with
    `spell_range_spell == spell_ids[S]`. Cross-row resolution needs the
    `spell_ids` table (live_adapter always stages it); without it (or
    without the ref table) the ref cannot be resolved to a slot and the
    delta is attributed to the carrier row itself -- the synthetic-table
    convention, documented here rather than silently dropped. A carrier
    whose ref is its own id matches itself under either reading.
    """
    psd = jnp.asarray(tables["spell_range_spell_delta"])     # [B,N,S]
    ref = tables.get("spell_range_spell")
    ids = tables.get("spell_ids")
    if (ref is None or ids is None or jnp.asarray(ids).shape != psd.shape
            or jnp.asarray(ref).shape != psd.shape):
        return psd
    ref = jnp.asarray(ref)
    ids = jnp.asarray(ids)
    match = (ids[:, :, :, None] == ref[:, :, None, :]) & (ref[:, :, None, :] != 0.0)
    return jnp.sum(jnp.where(match, psd[:, :, None, :], 0.0), axis=-1)


def _effective_rmax(tables: Dict[str, jax.Array]):
    """Effective max range [B,N,S], or None when no range table rides.

    Presence-gated on `spell_range_spell_delta` (the per-spell family):
    `eff_rmax = max(spell_rmax + per-spell delta, spell_rmin)` -- pack
    range plus the resolved per-spell delta, floored at min range so a
    large negative delta (294) collapses the window to the minimum
    instead of inverting it. Absent table => None and every consumer
    uses raw `spell_rmax`, bit-identical to the pre-wave heuristic.

    The caster delta (`spell_range_delta`, 117/136 +, 116/135 -) is
    deliberately NOT folded in here: it is a pool grant landing AFTER
    the carrier cast (on the caster's later spells), not a change to
    any slot's own cast range, and no range-pool state rides `state`
    yet. It is valued where it belongs -- as enabled-hit buff EV in
    `action_values` (positive part only, mirroring `spell_buff_range`
    which prices the same 117/136 rows). Its gate is likewise already
    consumed at pricing: `mechanics.range_columns_for_effects` prices
    the carrier delta 0 when the level's explicit `range_can_boost`
    is False, and NO `range_can_boost` table exists (row carriage only,
    live_adapter tables block) -- so the emitted amount IS the ungated
    signal and this module never re-derives the gate. `spell_range_`
    `steal` (320, unsigned) and `spell_range_lock` (signed toggle) are
    likewise not folded in: both mutate a range pool/lock state the
    env wave owns; here the lock only mirrors the adapter ally flip
    in `_buff_info`.
    """
    if tables.get("spell_range_spell_delta") is None:
        return None
    rmax = jnp.asarray(tables["spell_rmax"])
    rmin = jnp.asarray(tables["spell_rmin"])
    return jnp.maximum(rmax + _per_spell_range_delta(tables), rmin)


def _zone_credit(tables: Dict[str, jax.Array]):
    """Zone placement credit [B,N,S], or None when no zone table rides.

    Consumes `spell_zone_damage` (trap/glyph payload EV, rows summed at
    pricing), gated on `spell_zone_kind`: 1 trap / 2 glyph are the spawn
    kinds and separate cleanly (`mechanics.ZONE_KIND_BY_EFFECT`), so
    only kinds 1-2 credit -- bomb/trigger/dissipate kinds (3-7) and
    kind 0 credit 0 even if summed damage leaked onto the row (the
    one-slot kind is last-row-wins while damage sums). With no kind
    table at all, positive damage alone is treated as a spawn.

    Valuation rule (mechanics-neutral, no env zone semantics assumed):
    credit = zone_damage * 1/(1 + min(radius, 6)) * (0.5 if trap else 1)
    on enemy-targeted rows only. `spell_zone_radius` is the zone size
    token verbatim (first integer of the undecoded zone string; point
    zones price 0): the 1/(1+r) factor is the coarse expected-
    occupancy discount -- a point placement on the targeted enemy
    credits in full, each extra radius step spreads the same payload
    over more cells. The discount saturates at r=6 (sentinel size
    tokens such as 60/61/63 ride verbatim in the table and must not
    crater a placement to zero on a guessed decode). The trap factor
    is the one-shot entry trigger: a trap pays once, when entered,
    and may never be entered; a glyph (kind 2) pays its occupants,
    so it credits at the full discounted payload. No caster power or
    target resistance is applied: `zone_damage` is already the payload
    dominant-element EV and no payload element rides the zone tables.
    Teleport/swap/carry/throw tables are NOT consumed here (deferred
    to the env wave that owns their execution semantics).
    """
    zd = tables.get("spell_zone_damage")
    if zd is None:
        return None
    zd = jnp.clip(jnp.asarray(zd), 0.0, None)
    kind = tables.get("spell_zone_kind")
    if kind is not None:
        kind = jnp.asarray(kind)
        spawn = (kind == 1.0) | (kind == 2.0)
        trap = kind == 1.0
    else:
        spawn = jnp.ones_like(zd, dtype=bool)
        trap = jnp.zeros_like(zd, dtype=bool)
    radius = tables.get("spell_zone_radius")
    if radius is not None:
        radius = jnp.minimum(jnp.clip(jnp.asarray(radius), 0.0, None), 6.0)
    else:
        radius = jnp.zeros_like(zd)
    factor = (1.0 / (1.0 + radius)) * jnp.where(trap, 0.5, 1.0)
    ally = jnp.asarray(tables["spell_ally"]).astype(bool)
    return jnp.where(spawn & ~ally, zd * factor, 0.0)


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
    # Range/zone tables are pure functions of `tables` (never of state),
    # so they precompute like the buff columns above; absent tables
    # stage nothing and consumers fall back to the raw spell_rmax /
    # zero credit, bit-identical to the pre-wave behaviour.
    _eff_rmax = _effective_rmax(tables)
    if _eff_rmax is not None:
        pre["eff_rmax"] = _eff_rmax
    _zone = _zone_credit(tables)
    if _zone is not None:
        pre["zone_credit"] = _zone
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
    # Effective range / zone credit for this table set (see
    # `_effective_rmax` / `_zone_credit`); precomputed entries win,
    # inline computation is the same pure function of `tables`. Both
    # are None when their tables are absent, leaving every consumer
    # on the legacy raw-range / zero-credit path.
    eff_rmax = pre.get("eff_rmax") if pre is not None else None
    if eff_rmax is None:
        eff_rmax = _effective_rmax(tables)
    zone_credit = pre.get("zone_credit") if pre is not None else None
    if zone_credit is None:
        zone_credit = _zone_credit(tables)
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
        # Heal stat mirrors env `_heal_stat_row` (fire slot minus slot-0
        # power anchor on vec boards; the flat healBonus env adds on
        # regime vec boards is not priced here -- opponent EV only).
        heal_power = _heal_stat_row(power_rows).reshape(element.shape)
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
        if range_buff is None:
            # Caster range delta as the range grant (same 117/136 rows
            # priced into `spell_range_delta`): the emitted amount is
            # already gated at pricing -- mechanics prices it 0 on an
            # explicit range_can_boost False and no gate table exists
            # -- so a positive emitted delta is exactly "ungated".
            # The clip below keeps only the positive part; tables
            # carrying BOTH spell_buff_range and spell_range_delta
            # (live_adapter packs) take the buff_range branch above
            # and never double-count. Negative deltas (116/135) price
            # gain 0 here: reducing own range is never cast for value.
            range_buff = tables.get("spell_range_delta")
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

        # Per-spell range carrier (281/294): the cast grants the delta
        # to ONE referenced spell of the caster's own kit, so the
        # credit lands on the caster itself (self-target only below),
        # sized by that referenced spell's best post-resist damage --
        # the same enabled-hit fraction as the range block above
        # (0.35 x EV x min(duration, 2), capped at half the caster's
        # HP), gated on the caster actually being out of reach but
        # within the granted delta. Positive deltas only: a negative
        # carrier (294) shrinks its own kit and prices 0 (unusable,
        # never cast for value). Without spell_ids/ref carriage the
        # referenced spell cannot be identified; the caster's best
        # damaging slot stands in (same fallback as
        # `_per_spell_range_delta`), never a guessed spell.
        _psd = tables.get("spell_range_spell_delta")
        if _psd is not None:
            _gain = jnp.clip(jnp.asarray(_psd), 0.0, 12.0)
            _slot_best = jnp.max(jnp.where(
                ~ally_eff[:, :, :, None], jnp.maximum(damage, 0.0), 0.0),
                axis=3)                                    # [B,C,S]
            _ids = tables.get("spell_ids")
            _ref = tables.get("spell_range_spell")
            if (_ids is not None and _ref is not None
                    and jnp.asarray(_ids).shape == _slot_best.shape
                    and jnp.asarray(_ref).shape == _slot_best.shape):
                _match = ((jnp.asarray(_ids)[:, :, :, None]
                           == jnp.asarray(_ref)[:, :, None, :])
                          & (jnp.asarray(_ref)[:, :, None, :] != 0.0))
                _ref_best = jnp.max(jnp.where(
                    _match, _slot_best[:, :, :, None], 0.0), axis=2)
                _has_ref = jnp.any(_match, axis=2)         # [B,C,carrier]
            else:
                _ref_best = jnp.max(_slot_best, axis=2)[:, :, None]
                _ref_best = jnp.broadcast_to(
                    _ref_best, _slot_best.shape)
                _has_ref = jnp.ones_like(_slot_best, dtype=bool)
            _dist_c = dist_summary(state, cfg)             # [B,C]
            _gap_c = jnp.clip(_dist_c - 1.0, 0.0, float(cfg.max_dist))
            _enabled = ((_gain > 0.0) & _has_ref
                        & (_gap_c[:, :, None] > 0.0)
                        & (_gap_c[:, :, None] <= _gain))
            _val = jnp.where(
                _enabled,
                0.35 * _ref_best * jnp.minimum(duration, 2.0), 0.0)
            _val = jnp.minimum(_val, state["hp"][:, :, None] * 0.5)
            _self = jnp.eye(cfg.n_actors, dtype=_val.dtype)[None, :, None, :]
            buff_value = buff_value + _val[:, :, :, None] * _self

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
    # Hostile steal / AP-MP-strip credit: a landed steal heals the caster
    # for half its post-resist damage and negative ap/mp deltas strip the
    # target's pools for their duration -- gains to the caster's side the
    # plain damage number never sees. Mirrors env: heal-back capped at the
    # caster's missing HP and priced on spell_steal_element; AP loss at the
    # target's per-AP damage rate over duration (the AP-buff formula with
    # gain=-delta); MP loss at the unlock fraction the MP-buff formula pays.
    _hostile = ~ally_eff[:, :, :, None]
    _steal_credit = jnp.zeros_like(real_value)
    if "spell_steal_damage" in tables:
        _se = (tables["spell_steal_element"]
               if "spell_steal_element" in tables else tables["spell_element"])
        # Steal credit prices on effective power/resist when the state
        # carries the pools (env step-entry fold), raw state otherwise.
        _eff_pow = state["power"]
        if "power_mod" in state:
            _eff_pow = (_eff_pow + state["power_mod"][:, :, None]
                        if _eff_pow.ndim == 3 else _eff_pow + state["power_mod"])
        _eff_res = (state["res"] + state["resist_mod"]
                    if "resist_mod" in state else state["res"])
        if _eff_pow.ndim == 2:
            _spow = _eff_pow[:, :, None]                     # [B,C,S] percent
        else:
            _bsz, _na, _ns = _se.shape
            _spow = _power_row_pick(
                jnp.repeat(_eff_pow.reshape(_bsz * _na, -1), _ns, axis=0),
                _se.reshape(_bsz * _na * _ns)).reshape(_se.shape)
        _sres = jnp.einsum("bte,bcse->bcst", _eff_res, jax_one_hot(_se, 5))
        _spost = (jnp.clip(jnp.asarray(tables["spell_steal_damage"]), 0.0, None)[:, :, :, None]
                  * ((100.0 + _spow) / 100.0)[:, :, :, None]
                  * (1.0 - _sres / 100.0))
        _missing = jnp.maximum(state["max_hp"] - state["hp"], 0.0)  # [B,C]
        _steal_credit = jnp.minimum(jnp.maximum(0.5 * _spost, 0.0),
                                    _missing[:, :, None, None])
    _ap_cost = tables["spell_ap"]
    _per_ap = jnp.where(_hostile & (_ap_cost[:, :, :, None] > 0.0),
                        damage / jnp.maximum(_ap_cost[:, :, :, None], 1.0), 0.0)
    _tgt_per_ap = jnp.max(_per_ap, axis=(2, 3))              # [B,T]
    _tgt_best_turn = _tgt_per_ap * state["ap_max"]           # [B,T]
    if "spell_duration" in tables:
        _sdur = jnp.asarray(tables["spell_duration"]).astype(jnp.float32)
        _sdur = jnp.where(_sdur < 0.0, 6.0, jnp.clip(_sdur, 1.0, 6.0))
    else:
        _sdur = jnp.ones_like(_ap_cost)
    _ap_credit = jnp.zeros_like(real_value)
    _apd = tables.get("spell_ap_delta")
    if _apd is not None:
        _loss = jnp.clip(-jnp.asarray(_apd), 0.0, 12.0)     # [B,C,S]
        _ap_credit = (_loss[:, :, :, None] * _tgt_per_ap[:, None, None, :]
                      * jnp.minimum(_sdur[:, :, :, None], 3.0))
        _ap_credit = jnp.minimum(_ap_credit, state["hp"][:, None, None, :] * 0.5)
    _mp_credit = jnp.zeros_like(real_value)
    _mpd = tables.get("spell_mp_delta")
    if _mpd is not None:
        _loss = jnp.clip(-jnp.asarray(_mpd), 0.0, 6.0)
        _gap = jnp.clip(dist_summary(state, cfg) - 1.0, 0.0,
                        float(cfg.max_dist))[:, None, None, :]
        _mp_credit = jnp.where((_gap > 0.0) & (_gap <= _loss[:, :, :, None]),
                               _tgt_best_turn[:, None, None, :] * 0.35
                               * jnp.minimum(_sdur[:, :, :, None], 2.0), 0.0)
        _mp_credit = jnp.minimum(_mp_credit,
                                 state["hp"][:, None, None, :] * 0.5)
    real_value = real_value + jnp.where(
        _hostile, _steal_credit + _ap_credit + _mp_credit, 0.0)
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
        kill_credit = kill.astype(real_value.dtype)[:, :, :, None]
        # w49-killgate: when the corpus carries the mask-gate columns
        # (env.KILL_GATE_TABLES), credit only kills the env gate would
        # actually fire -- enemy category permit, no `P` relation token,
        # and the target's species inside the spell's `F` list when it
        # has one (species-less state reads 0, so F-kills credit
        # nobody, exactly as env._kill_fires). Legacy corpora without
        # the columns keep the unconditional credit above, bit for bit.
        if all(k in tables for k in ("spell_kill_creatures",
                                     "spell_kill_enemy",
                                     "spell_kill_summoner")):
            _enemy_ok = ((jnp.asarray(tables["spell_kill_enemy"]) > 0)
                         & ~(jnp.asarray(tables["spell_kill_summoner"]) > 0)
                         )                                    # [B,N,S]
            _creatures = jnp.asarray(tables["spell_kill_creatures"])
            _species = state.get("monster_id")
            if _species is None:
                _species = jnp.zeros_like(team)
            _f_ok = jnp.any(
                (_creatures[:, :, :, None, :] > 0)
                & (_creatures[:, :, :, None, :]
                   == _species[:, None, None, :, None].astype(
                       _creatures.dtype)), axis=-1)           # [B,N,S,T]
            _has_f = jnp.any(_creatures > 0, axis=-1)[:, :, :, None]
            _gate_ok = _enemy_ok[:, :, :, None] & jnp.where(
                _has_f, _f_ok, jnp.ones_like(_f_ok))
            kill_credit = kill_credit * _gate_ok.astype(kill_credit.dtype)
        real_value = real_value + (1.0e6 * kill_credit
                                   * removable[:, :, None, :])
    if zone_credit is not None:
        # Glyph/trap placement credit (see `_zone_credit` for the
        # rule): the payload EV is target-independent at pricing, so
        # it broadcasts over targets and only opposing living targets
        # collect it; the env legality mask below still gates who can
        # be targeted at all. All-zero zone tables add exactly 0.
        _enemy_tgt = ((team[:, :, None] != team[:, None, :])
                      & state["alive"][:, None, :])          # [B,N,T]
        real_value = real_value + (zone_credit[:, :, :, None]
                                   * _enemy_tgt[:, :, None, :])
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
        # Effective max range (pack rmax + resolved per-spell delta,
        # floored at rmin; raw rmax when no range table rides): the
        # mirror must admit exactly the casts the priced range window
        # admits, or a delta-extended buff is rebuilt illegal here
        # while the env walk+snap would land it.
        _rmax_src = eff_rmax if eff_rmax is not None else tables["spell_rmax"]
        _in_range = ((_reach_lo[:, :, None, :]
                      <= _rmax_src[:, :, :, None])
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
    # Walk pricing against the effective range window (pack rmax +
    # resolved per-spell delta, floored at rmin): a delta-extended
    # spell needs no approach the raw window would demand, and a
    # delta-shrunk one needs more. Raw rmax when no range table rides
    # (bit-identical legacy movement).
    _eff_move = pre.get("eff_rmax") if pre is not None else None
    if _eff_move is None:
        _eff_move = _effective_rmax(tables)
    _rmax_move = _eff_move if _eff_move is not None else tables["spell_rmax"]
    rmax = jnp.minimum(_rmax_move, cfg.max_dist)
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
    rmax_chosen = jnp.take_along_axis(_rmax_move, destination, axis=2)[:, :, 0]
    ally_chosen = jnp.take_along_axis(
        ally_eff, destination, axis=2)[:, :, 0]
    pair_gap = (jnp.clip(pair_chosen, rmin_chosen,
                         jnp.maximum(rmax_chosen, rmin_chosen)) - pair_chosen)
    delta = jnp.where(ally_chosen & ~legacy[:, None], pair_gap, delta)
    away = 4 if cfg.n_moves == 5 else 2
    move = jnp.where(delta < 0, 0, jnp.where(delta > 0, away, 1))
    move = jnp.where(acting_actor & (has_real | jnp.any(candidate, axis=2)), move, 1)
    out = {"move": move.astype(jnp.int32),
           "spell": jnp.where(acting_actor, spell, cfg.spells).astype(jnp.int32),
           "target": jnp.where(acting_actor, target, 0).astype(jnp.int32)}
    if getattr(cfg, "dest_cell", False):
        # S5 dual-decode: in dest mode the heuristic names a raw dest
        # consistent with its chosen spell (kind1: nearest walkable
        # unoccupied cell to the target, solver precedent; zone kinds
        # 1/2: the target cell; anything else: its own cell, which
        # `step` reads as no destination instruction so the legacy
        # direction walk above is preserved). Emitted only on grid
        # rows behind the cfg flag; legacy return is untouched.
        _ctx = _grid_ctx(state)
        if _ctx is not None:
            out["dest"] = _heuristic_dest(state, tables, cfg, _ctx,
                                          spell, target)
    return out


def _heuristic_dest(state, tables, cfg, ctx, spell, target):
    """Raw dest indices [B, N] for `heuristic_actions`' chosen actions."""
    batch, n = state["team"].shape
    rows = jnp.arange(batch)[:, None]
    own = ctx["cell"]                                       # [B, N]
    tgt_cell = own[rows, target]                            # [B, N]
    slot = jnp.clip(spell, 0, cfg.spells - 1)
    real = spell < cfg.spells
    def _chosen(key):
        if key not in tables:
            return jnp.zeros((batch, n))
        return jnp.take_along_axis(tables[key], slot[..., None],
                                   axis=2)[..., 0]
    kind1 = real & (_chosen("spell_teleport_kind") == 1.0)
    _zk = _chosen("spell_zone_kind")
    zone = real & ((_zk == 1.0) | (_zk == 2.0))
    cand = jnp.arange(560)[None, None, :]                   # [1,1,560]
    arena_b = jnp.broadcast_to(ctx["arena"][:, None, None],
                               (batch, n, 560))
    cand_b = jnp.broadcast_to(cand, (batch, n, 560))
    d_tc = _grid_pair(ctx, arena_b, cand_b, tgt_cell[:, :, None])
    p = ctx["wstack"].shape[0]
    walk = jnp.take(ctx["wstack"].reshape(-1),
                    jnp.clip(arena_b, 0, p - 1) * 560 + cand_b).astype(bool)
    carried = state.get("carried_by",
                        jnp.full((batch, n), -1, dtype=jnp.int32))
    occ_src = state["alive"] & (carried < 0)
    idx = jnp.arange(n)
    occ = jnp.any(occ_src[:, None, None, :]
                  & (ctx["cell"][:, None, None, :] == cand_b[..., None])
                  & (idx[None, :, None, None] != idx[None, None, None, :]),
                  axis=-1)
    score = jnp.where(ctx["row_valid"][:, None, None] & walk & ~occ
                      & (d_tc < 999), d_tc, 9999.0)
    near_tgt = jnp.argmin(score, axis=2).astype(jnp.int32)
    intended = own
    intended = jnp.where(zone, tgt_cell, intended)
    intended = jnp.where(kind1, near_tgt, intended)
    raw = _dest_raw_from_abs(own, intended)
    own_raw = _dest_raw_from_abs(own, own)
    # Unrepresentable intended displacement: own-cell is the
    # no-instruction dest for walk/kind1 rows (`step` reads
    # dest == start as legacy walk / teleport no-op). It is NOT
    # absent for zone rows: `_zone_cast_apply` takes any walkable
    # decoded dest as the placement centre, so own-cell spawned the
    # zone at the caster's feet. For a zone row the absent
    # representation is a dest_mask-masked raw -- the first raw
    # whose decoded absolute cell is -1 (off-lattice), the same
    # exclusion `_dest_mask` applies. `_dest_abs_from_raw` decodes
    # it to abs -1, which the zone spawn reads as "no dest" and
    # falls back to the S4 target-cell centre. (Raw -1 would decode
    # the same way but sits outside the 560 mask/logit axis every
    # gather consumer indexes; the masked raw is always in-axis.
    # No masked raw exists only for the centre-point actor, where
    # every lattice target is representable, so the -1 there is
    # unreachable for a lattice target.)
    dest = jnp.where(raw >= 0, raw, own_raw)
    abs_tab = _dest_abs_table(own)                            # [B, N, 560]
    masked_any = jnp.any(abs_tab < 0, axis=2)
    masked_raw = jnp.argmin(jnp.where(abs_tab < 0, cand, 9999),
                            axis=2).astype(jnp.int32)
    zone_absent = jnp.where(masked_any, masked_raw, jnp.int32(-1))
    dest = jnp.where(zone & (raw < 0), zone_absent, dest)
    return dest.astype(jnp.int32)


def jax_one_hot(values: jax.Array, depth: int) -> jax.Array:
    """One-hot that tolerates the -1 padding element."""
    clipped = jnp.clip(values.astype(jnp.int32), 0, depth - 1)
    return jnp.eye(depth, dtype=jnp.float32)[clipped]
