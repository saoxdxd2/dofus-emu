"""Score live cell-level plans with the learned encounter value head.

The encounter policy was trained on a coarse, five-actor abstraction. That is
enough to rank the battle solver's candidate turns: a candidate carries the
resulting cell and HP of every fighter, so we can project it into the same
observation the value head was trained on and ask for P(win).

This is a bridge, not a replacement for the solver. Enemy rows now come from the
enemy spell facts the board actually carries. When the client has not loaded
them yet the rows are zero and the observation contract marks the value ranker
unready; the synthetic ``enemy_loadout`` fallback is deliberately gone. The
solver still owns legality, line of sight, MP costs and damage.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

from combat.encounter.backend import XP, jit
import numpy as np

from combat.battle_solver import (BattleSolver, Board, Fighter, TurnPlan,
                                  enemy_character)
from combat.damage_calculator import CharacterStats
from combat.encounter import model
from combat.encounter.env import (
    COOLDOWN_MOD_TABLES, DAMAGE_ELEM_TABLES, DISPEL_TABLES,
    DURATION_CUT_TABLES, GRID_ALIGN_TABLES, HOT_TABLES, IMMUNITY_TABLES,
    KILL_GATE_TABLES, LIMIT_TABLES, MECH_TABLES, ROLL_CLAMP_TABLES,
    SELF_TABLES, SHIELD_TABLES, STATE_TABLES, STEAL_TABLES, SUMMON_TABLES,
    Config, initial_state, observe,
)
from combat.encounter.mechanics import (KILL_CREATURE_SLOTS,
                                        effect_prices_kill, kill_mask_columns)

ELEMENTS = ("neutral", "earth", "fire", "water", "air")
ELEMENT_INDEX = {name: index for index, name in enumerate(ELEMENTS)}
TABLE_KEYS = ("spell_ap", "spell_rmin", "spell_rmax", "spell_damage",
              "spell_heal", "spell_element", "spell_ally")

# --- observation layouts (mirrors `train._normalize_layout/_layout_dims`) --
# A layout is `(has_rules, has_mech, has_summons, has_powervec[, has_cell_obs])`.
# At the default 4 spells the widths are: legacy 49/9, mech 69/9, boss 67/13,
# summon 61/13, boss+mech 87/13, boss+summon 79/17, mech+summon 81/13,
# boss+mech+summon 99/17, powervec variants +4 feat (53/9, 73/9, ...), and
# every cell_obs variant +5 feat with globals unchanged (54/9, 58/9, ...).
# Canonical form: no cell flag -> the legacy 4-tuple, so every pre-S6
# layout spelling/result compares equal unchanged.
# `env.observe` presence-gates the widening: the mech block rides on all
# `MECH_TABLES`, the summon block (+ pool globals) on all `SUMMON_TABLES`,
# the rule block (+ rule globals) on `rule_kind` in the spec, the
# per-element power block on a 3-D `power` spec array, and the own-cell
# block on the `cell_obs` spec marker. Allocating exactly
# the table set the layout names is what makes a 69/87-wide checkpoint
# servable; allocating the legacy set for a wide checkpoint (or vice
# versa) scores a different observation than the one it was trained on.
LEGACY_LAYOUT = (False, False, False, False)


def _canon_layout(flags) -> Tuple[bool, ...]:
    """Canonical layout tuple for 3-5 flags (trailing cell=False drops)."""
    five = (tuple(bool(v) for v in flags) + (False,) * 5)[:5]
    return five if five[4] else five[:4]


def _flags5(layout, spells: int = 4) -> Tuple[bool, bool, bool, bool, bool]:
    """A layout spelling as the full 5-flag tuple (short forms pad False)."""
    canon = normalize_layout(layout, spells)
    return tuple(canon) + (False,) * (5 - len(canon))

#: TB/TE tick columns. `env` gates them on the individual table names (no
#: named tuple), and `live_adapter` emits them under its mech block, so the
#: pair is named here once for the wide serving set.
TRIGGERED_TABLES = ("spell_triggered_start_of_turn",
                    "spell_triggered_end_of_turn")

#: Per-element `[B, N, S, 5]` wide tables and the per-target buff-active
#: table `[B, N, S, N]` (all-zero in the adapter: no per-target buffed
#: state at row-build, zeros are exactly absent behaviour).
_ELEM_TABLES = ("spell_buff_resist",) + tuple(DAMAGE_ELEM_TABLES)

_LAYOUT_NAMES = {
    "legacy": (False, False, False, False),
    "mech": (False, True, False, False),
    "boss": (True, False, False, False),
    "rules": (True, False, False, False),
    "boss-rules": (True, False, False, False),
    "boss_rules": (True, False, False, False),
    "summon": (False, False, True, False),
    "summons": (False, False, True, False),
    "boss+mech": (True, True, False, False),
    "boss-mech": (True, True, False, False),
    "boss+summon": (True, False, True, False),
    "mech+summon": (False, True, True, False),
    "boss+mech+summon": (True, True, True, False),
    "powervec": (False, False, False, True),
}


def layout_dims(layout, spells: int = 4) -> Tuple[int, int]:
    """(per-actor features, globals) `env.observe` emits for `layout`."""
    rules, mech, summons, powervec, cell = _flags5(layout, spells)
    feat = 13 + (4 if powervec else 0) + (18 if rules else 0) \
        + (5 if cell else 0) \
        + int(spells) * (9 + (5 if mech else 0) + (3 if summons else 0))
    glob = 9 + (4 if summons else 0) + (4 if rules else 0)
    return feat, glob


def _all_layouts():
    return tuple(
        _canon_layout((rules, mech, summons, powervec, cell))
        for cell in (False, True)
        for rules in (False, True) for mech in (False, True)
        for summons in (False, True) for powervec in (False, True))


def layout_for_width(width, spells: int = 4):
    """The unique layout emitting `width`, or None when no layout matches.

    `width` is a per-actor feature count (`69`) or a `(feat, glob)` pair
    (`(69, 9)`). Ambiguous widths (possible at spell counts other than 4,
    e.g. 85/13 at 6 spells is boss-only and summon+powervec) also return
    None: the caller must name a layout explicitly rather than guess.
    """
    if isinstance(width, (list, tuple)):
        if len(width) != 2:
            return None
        want = (int(width[0]), int(width[1]))
        matches = [lay for lay in _all_layouts()
                   if layout_dims(lay, spells) == want]
    else:
        try:
            feat = int(width)
        except (TypeError, ValueError):
            return None
        matches = [lay for lay in _all_layouts()
                   if layout_dims(lay, spells)[0] == feat]
    return matches[0] if len(matches) == 1 else None


def normalize_layout(value, spells: int = 4):
    """Canonical layout for any layout spelling.

    Accepts None (legacy), a `(feat, glob)` pair or bare feat count (via
    `layout_for_width`), a 3-/4-/5-tuple of flags, a train-style dict
    (`rules`/`mech`/`summons`/`powervec`/`cell_obs`), or a name (`"mech"`,
    `"boss+mech"`, `"49/9"`, any of those with a `+cell` suffix, or plain
    `"cell"`). Unknown widths raise `ValueError`: serving a
    checkpoint under a guessed layout would score a different observation.
    """
    if value is None:
        return LEGACY_LAYOUT
    if isinstance(value, bool):
        raise ValueError(f"observation layout must not be a bool, got {value!r}")
    if isinstance(value, int):
        lay = layout_for_width(value, spells)
        if lay is None:
            raise ValueError(
                f"no observation layout emits {value} per-actor features "
                f"at spells={spells}")
        return lay
    if isinstance(value, str):
        text = value.strip().lower()
        cell = False
        if text == "cell":
            return (False, False, False, False, True)
        if text.endswith("+cell"):
            cell = True
            text = text[:-len("+cell")]
        base = None
        if text in _LAYOUT_NAMES:
            base = _LAYOUT_NAMES[text]
        elif "/" in text:
            feat, glob = text.split("/", 1)
            base = layout_for_width((int(feat), int(glob)), spells)
        elif text.isdigit():
            base = normalize_layout(int(text), spells)
        if base is not None:
            return _canon_layout(tuple(base) + (cell,))
        raise ValueError(f"unknown observation layout {value!r}")
    if isinstance(value, dict):
        if any(k in value for k in ("rules", "has_rules", "boss_rules",
                                     "mech", "has_mech", "mechanics",
                                     "summons", "has_summons", "summon",
                                     "cell", "cell_obs", "has_cell")):
            def pick(*names, default=False):
                for name in names:
                    if name in value:
                        return bool(value[name])
                return default
            return _canon_layout(
                (pick("rules", "has_rules", "boss_rules"),
                 pick("mech", "has_mech", "mechanics"),
                 pick("summons", "has_summons", "summon"),
                 pick("powervec", "power_vec", "power"),
                 pick("cell", "cell_obs", "has_cell", "cellobs")))
        feat = value.get("feat", value.get("width", value.get("obs_width",
                       value.get("feat_dim"))))
        if feat is not None:
            glob = value.get("glob", value.get("global_dim", value.get("glob_dim")))
            lay = layout_for_width((feat, glob) if glob is not None else feat,
                                   spells)
            if lay is not None:
                return lay
        raise ValueError(f"observation layout dict not understood: {value!r}")
    items = tuple(value)
    if len(items) == 2 and all(isinstance(v, int) and not isinstance(v, bool)
                               for v in items):
        lay = layout_for_width(items, spells)
        if lay is None:
            raise ValueError(
                f"no observation layout emits {items[0]}/{items[1]} at "
                f"spells={spells}")
        return lay
    if len(items) in (3, 4, 5):
        return _canon_layout(tuple(bool(v) for v in items))
    raise ValueError(f"observation layout must be a width, flags, name or "
                     f"dict, got {value!r}")


#: feat width -> layout at the default 4 spells (the canonical five first:
#: 49 legacy, 69 mech, 87 boss+mech, 67 boss, 61 summon).
WIDTH_LAYOUTS = {
    layout_dims(lay, 4)[0]: lay for lay in _all_layouts()
}


def _resolve_layout(cfg: Config, obs_width=None, params=None):
    """Layout for one serving call: explicit width, else the checkpoint's.

    Precedence: an explicit `obs_width` (any `normalize_layout` spelling),
    then the width declared by `params` (`class_registry.observation_width`
    -- a well-formed but unknown width raises, refusing to guess), then a
    `obs_width`/`layout` attribute a caller pinned on `cfg`, else legacy.
    """
    if obs_width is not None:
        return normalize_layout(obs_width, cfg.spells)
    if params is not None:
        try:
            from combat.encounter.class_registry import observation_width
            width = observation_width(params)
        except Exception:  # noqa: BLE001 - malformed params: the forward will say so
            width = None
        if width is not None:
            return normalize_layout(width, cfg.spells)
    for attr in ("obs_width", "layout", "observation_width"):
        pinned = getattr(cfg, attr, None)
        if pinned is not None:
            return normalize_layout(pinned, cfg.spells)
    return LEGACY_LAYOUT


def wide_table_keys(layout) -> Tuple[str, ...]:
    """Ordered non-legacy table keys for `layout` (legacy keys excluded).

    The observed blocks are gated exactly as `env.observe` gates them --
    `MECH_TABLES` iff mech, `SUMMON_TABLES` iff summons -- while the
    physics-only families (triggered/state/shield/buff/limits/duration-cut
    and kin/self/per-element vectors) ride on every widened layout: they
    change no observation width, and `initial_state` creates their state
    from mere presence, zero columns staying inert.
    """
    _rules, mech, summons, _powervec, _cell = _flags5(layout)
    keys = ["spell_dmg_min", "spell_dmg_max", "spell_ids"]
    if mech:
        keys += list(MECH_TABLES)
        # Kill-gate columns ride the mech block exactly as in
        # `live_adapter`'s `mech_tables` staging (gate tables beside
        # `spell_kill`): physics-only (`env.KILL_GATE_TABLES`, never
        # observed), so the layout widths above are unchanged. A
        # non-mech layout prices no `spell_kill`, so the gate would be
        # inert there and stays unallocated bit for bit.
        keys += list(KILL_GATE_TABLES)
    keys += list(TRIGGERED_TABLES)
    keys += list(STATE_TABLES)
    keys += list(SHIELD_TABLES)
    keys += ["spell_buff_ap", "spell_buff_mp", "spell_buff_power",
             "spell_buff_range", "spell_buff_resist", "spell_buff_shield",
             "spell_buff_active"]
    # Range-modifier family + boostability gate, teleport/swap/carry/
    # throw/zone family, and grid-alignment carriage: physics-only like
    # the families above (env consumes by presence, observe never emits
    # them), staged from adapter rows through `MECH_TABLE_ROW_KEYS`.
    keys += ["spell_range_delta", "spell_range_spell_delta",
             "spell_range_spell", "spell_range_steal", "spell_range_lock",
             "spell_range_lock_spell", "spell_range_can_boost",
             "spell_teleport_kind", "spell_teleport_ref", "spell_swap",
             "spell_carry", "spell_throw", "spell_zone_kind",
             "spell_zone_radius", "spell_zone_shape",
             "spell_zone_damage", "spell_zone_spell",
             "spell_zone_endturn", "spell_zone_duration",
             "spell_zone_elem"]
    keys += list(GRID_ALIGN_TABLES)
    if summons:
        keys += list(SUMMON_TABLES)
    keys += list(DAMAGE_ELEM_TABLES)
    keys += list(LIMIT_TABLES)
    keys += list(DURATION_CUT_TABLES)
    keys += list(DISPEL_TABLES)
    keys += list(ROLL_CLAMP_TABLES)
    keys += list(STEAL_TABLES)
    keys += list(HOT_TABLES)
    keys += list(IMMUNITY_TABLES)
    keys += list(COOLDOWN_MOD_TABLES)
    keys += list(SELF_TABLES)
    # The `rules` flag changes only the spec (rule columns), never tables;
    # the `cell` flag likewise (cell/cell_obs spec columns, no table keys).
    return tuple(keys)


def table_keys_for_layout(layout) -> Tuple[str, ...]:
    """All spell-table keys `_allocate_encounter` emits for `layout`."""
    lay = normalize_layout(layout)
    if lay == LEGACY_LAYOUT:
        return TABLE_KEYS
    return TABLE_KEYS + wide_table_keys(lay)


_MECH_ROW_MAPS = None


def _mech_row_maps():
    """(scalar, per-element) table-key -> row-key staging from the adapter.

    `combat.encounter.live_adapter` owns the priced-row vocabulary its
    `FightAdapter.build` stages into tables (`MECH_TABLE_ROW_KEYS` /
    `MECH_ELEM_TABLE_ROW_KEYS`); serving copies rows through that mapping
    instead of re-deriving keys. A failed import degrades to zero-filled
    wide tables (the mech columns then price as no-ops, never a crash).
    """
    global _MECH_ROW_MAPS
    if _MECH_ROW_MAPS is None:
        try:
            from combat.encounter.live_adapter import (
                MECH_ELEM_TABLE_ROW_KEYS, MECH_TABLE_DEFAULTS,
                MECH_TABLE_ROW_KEYS)
            _MECH_ROW_MAPS = (MECH_TABLE_ROW_KEYS, MECH_ELEM_TABLE_ROW_KEYS,
                              MECH_TABLE_DEFAULTS)
        except Exception:  # noqa: BLE001 - wide tables stay zero, see docstring
            _MECH_ROW_MAPS = ((), (), {})
    return _MECH_ROW_MAPS


def _resists(fighter: Fighter) -> List[float]:
    return [float(fighter._percent(name)) for name in ELEMENTS]


def _matcher_positive(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _published_resists(fighter: Fighter) -> Optional[List[Optional[float]]]:
    """Matcher resist vector from published `resist_percent` only.

    The presence signal is the tuple/dict itself, never its values: shipped
    grades include all-zero resist vectors (3009 of 14203 grades in
    `monsters.jsonl`), so a published all-zero tuple is a real constraint
    while an empty one is unpublished. Unpublished elements stay None
    (unconstrained) under `monster_match` semantics; `_resists` above
    remains the numeric observation-spec fill.
    """
    raw = getattr(fighter, "resist_percent", ()) or ()
    items = raw.items() if isinstance(raw, dict) else raw
    vec: List[Optional[float]] = [None] * len(ELEMENTS)
    published = False
    try:
        iterator = iter(items)
    except TypeError:
        return None
    for item in iterator:
        try:
            name, value = item
        except (TypeError, ValueError):
            continue
        idx = ELEMENT_INDEX.get(str(name).strip().lower())
        if idx is None or value is None or isinstance(value, bool):
            continue
        try:
            vec[idx] = float(value)
        except (TypeError, ValueError):
            continue
        published = True
    return vec if published else None


def _board_attributed_damage(board: Board) -> Dict[Any, Dict[Any, List[float]]]:
    """`{source_id: {spell_id: [dealt, ...]}}` from the board's live_data ring.

    Runs `combat.live_data._fight_actions` attribution over the board's
    `source_payload` (the `battle_log`/`last_actions` shapes it selects
    between), so each enemy cast carries the damage it actually dealt.
    Any failure -- no payload, no live_data, junk rows -- yields `{}`,
    which leaves every cast damage-free exactly as before.
    """
    payload = getattr(board, "source_payload", None)
    if not isinstance(payload, dict):
        return {}
    try:
        from combat.live_data import _fight_actions
        rows = _fight_actions(payload)
    except Exception:  # noqa: BLE001 - no attribution: damage-free casts
        return {}
    out: Dict[Any, Dict[Any, List[float]]] = {}
    try:
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            source = row.get("source_id", row.get("source"))
            spell = row.get("spell_id", row.get("spell"))
            dealt = row.get("dealt")
            if source is None or spell is None or dealt is None:
                continue
            if isinstance(dealt, bool):
                continue
            try:
                spell_id = int(spell)
                value = float(dealt)
            except (TypeError, ValueError):
                continue
            if value > 0:
                out.setdefault(source, {}).setdefault(
                    spell_id, []).append(value)
    except Exception:  # noqa: BLE001 - junk attribution constrains nothing
        return {}
    return out


def _spawn_tracker_for(board: Board,
                       spawn_hp_by_id: Optional[Dict[Any, float]]
                       ) -> Dict[Any, float]:
    """First-seen-HP tracker for one fight: explicit dict, else board's.

    An explicit `spawn_hp_by_id` always wins (and the board stash is left
    untouched) -- that is the durable home across polls, because live
    callers reparse a fresh `Board` per payload and only a caller-held
    dict survives that. With no explicit dict, a dict stashed on the
    `Board` instance (`_spawn_hp_by_id`) carries sightings between
    allocation calls on that same board object; a new board starts
    empty, so its first sighting is that poll's hp. Reset = clear the
    explicit dict, pass a fresh one, or `reset_spawn_hp_tracking(board)`.
    """
    if spawn_hp_by_id is not None:
        return spawn_hp_by_id
    tracker = getattr(board, "_spawn_hp_by_id", None)
    if not isinstance(tracker, dict):
        tracker = {}
        try:
            board._spawn_hp_by_id = tracker  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - un-stashable board: per-call dict
            pass
    return tracker


def _record_spawn_hp(spawn_hp_by_id: Dict[Any, float], fighter_id: Any,
                     hp: Any) -> Optional[float]:
    """Record a positive hp sighting first time only; return first-seen."""
    if fighter_id is None or isinstance(fighter_id, bool):
        return _matcher_positive(hp)
    try:
        if fighter_id not in spawn_hp_by_id:
            value = _matcher_positive(hp)
            if value is not None:
                spawn_hp_by_id[fighter_id] = value
        return spawn_hp_by_id.get(fighter_id)
    except TypeError:  # unhashable id: stateless first sight = this hp
        return _matcher_positive(hp)


def reset_spawn_hp_tracking(board: Optional[Board] = None,
                            spawn_hp_by_id: Optional[Dict[Any, float]] = None
                            ) -> None:
    """Reset first-seen-HP tracking for a new fight.

    Clears the explicit dict when given and/or the board-stashed dict.
    The next sighting of each fighter id is then its new spawn_hp.
    """
    if spawn_hp_by_id is not None:
        spawn_hp_by_id.clear()
    if board is not None:
        tracker = getattr(board, "_spawn_hp_by_id", None)
        if isinstance(tracker, dict):
            tracker.clear()


def _record_board_spawn_hp(board: Board, cfg: Config,
                           spawn_hp_by_id: Optional[Dict[Any, float]]
                           ) -> None:
    """Record this board's enemy sightings without building columns.

    The legacy-layout allocation builds no identity profile, but its
    sightings still count: a widened allocation later in the same fight
    must send the hp first seen here, not that later poll's hp.
    """
    tracker = _spawn_tracker_for(board, spawn_hp_by_id)
    for fighter in board.enemies[:cfg.enemies]:
        _record_spawn_hp(tracker, fighter.id, fighter.hp)


def _distance(board: Board, first: int, second: int) -> float:
    return float(max(1, board.cells.distance(first, second)))


# Damage depends on the target's stats, not its cell; these stand-ins are
# immutable and shared across every decision instead of being rebuilt per row.
_DUMMY_FOE = Fighter(
    id=-1, name="dummy", cell=0, team="enemy", hp=10_000_000, max_hp=10_000_000,
    ap=0, mp=0, shield=0, level=1, alive=True, by_me=False,
)
_DUMMY_ALLY = Fighter(
    id=-2, name="dummy-ally", cell=0, team="player", hp=1, max_hp=10_000_000,
    ap=0, mp=0, shield=0, level=1, alive=True, by_me=False,
)


def _spell_rows(board: Board, spells, caster: CharacterStats,
                damage_target: Fighter, heal_target: Fighter,
                include_mech: bool = False
                ) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spell in spells:
        damage = heal = 0.0
        element = 0
        ally = False
        if spell.has_damage:
            result = BattleSolver._estimate(
                board, spell, caster, damage_target, "damage")
            damage = float(result.expected_value) if result else 0.0
            effects = spell.damage_effects
            if effects:
                element = ELEMENT_INDEX.get(
                    (effects[0].element or "NEUTRAL").lower(), 0)
        if spell.has_heal:
            result = BattleSolver._estimate(
                board, spell, caster, heal_target, "heal")
            heal = float(result.expected_value) if result else 0.0
            ally = not spell.has_damage
        # Mechanic columns off the spell's own already-priced properties
        # (`LiveSpell.mechanic_rolls/protection`, the solver's pricing --
        # no new damage math here; damage/heal/element above stay the
        # `BattleSolver._estimate` values the legacy path has always
        # used). Adapter-priced rows (graph level rows, with TB/TE ticks,
        # per-element vectors and buffs the live payload cannot price)
        # arrive through the `*_rows` parameters instead and are copied
        # verbatim in `_fill_encounter`. Triggered ticks have no field on
        # `LiveSpell`, so internally built rows carry none -- zeros are
        # the env's inert default.
        mech_extra: Dict[str, Any] = {}
        if include_mech:
            _ap_gain, _mp_gain, ap_loss, mp_loss, push_roll, pull_roll = \
                spell.mechanic_rolls
            protection = spell.protection
            shield = protection.points(
                max(1, int(getattr(caster, "max_hp", 1) or 1))) \
                if protection is not None and protection.is_priced else 0.0
            # 141 is the kill effect id (`live_adapter._KILL_IDS`).
            kill = any(e.effect_id == 141 for e in spell.effects)
            # Kill-gate columns decoded by `mechanics.kill_mask_columns`
            # (the one mask parser; never re-derived here). `LiveEffect`
            # carries no mask today, so the decode reads an attached
            # `target_mask`/`targetMask` when a payload shape supplies
            # one and otherwise keeps the legacy permit (empty-mask
            # priced row -> `kill_enemy=1`, exactly the pre-gate kill).
            gate_cols = kill_mask_columns(
                [{"effect_id": e.effect_id,
                  "target_mask": getattr(e, "target_mask", None)
                  or getattr(e, "targetMask", None) or ""}
                 for e in spell.effects],
                lambda eff: effect_prices_kill(
                    eff, eff["effect_id"] == 141, require_enemy=True))
            mech_extra = {
                "kill": 1.0 if kill else 0.0,
                "push": float(push_roll - pull_roll),
                # Target deltas: losses land on the victim; gains are
                # caster-side buffs in the solver's semantics and are not
                # target AP/MP the env would subtract.
                "ap_delta": float(-ap_loss),
                "mp_delta": float(-mp_loss),
                "duration": float(max((e.duration or 0)
                                      for e in spell.effects) or 0),
                "shield_points": float(shield),
                "max_cast_turn": float(spell.max_cast_per_turn or 0),
                "max_cast_target": float(spell.max_cast_per_target or 0),
                "min_cast_interval": float(spell.min_cast_interval or 0),
                **gate_cols,
            }
            has_mech = bool(kill or push_roll or pull_roll or ap_loss
                            or mp_loss or shield or spell.is_summon)
        else:
            has_mech = False
        if damage > 0 or heal > 0 or has_mech:
            rows.append({
                "id": spell.id, "ap": float(max(1, spell.ap_cost)),
                "rmin": float(max(0, spell.min_range)),
                "rmax": float(max(0, spell.max_range)),
                "damage": damage, "heal": heal,
                "element": element, "ally": ally,
                **mech_extra,
            })
    return rows


def _player_spell_rows(board: Board, character, plan: TurnPlan,
                       include_mech: bool = False
                       ) -> List[Dict[str, Any]]:
    """The live spells as the abstract table, with stats folded into damage."""
    return _spell_rows(board, board.spells, character,
                       _DUMMY_FOE, _DUMMY_ALLY, include_mech=include_mech)


def _pick_player_spells(rows: List[Dict[str, Any]], plan: TurnPlan,
                        slots: int) -> List[Dict[str, Any]]:
    """Best four by impact, but never drop a spell the chosen plan casts."""
    by_id = {row["id"]: row for row in rows}
    ranked = sorted(rows, key=lambda row: max(row["damage"], row["heal"]),
                    reverse=True)
    picked = ranked[:slots]
    planned = [action.spell_id for action in plan.actions
               if action.kind == "cast"]
    for spell_id in planned:
        if any(row["id"] == spell_id for row in picked):
            continue
        if spell_id in by_id:
            if len(picked) >= slots:
                picked[-1] = by_id[spell_id]
            else:
                picked.append(by_id[spell_id])
    while len(picked) < slots:
        picked.append({"id": 0, "ap": 6.0, "rmin": 0.0, "rmax": 0.0,
                       "damage": 0.0, "heal": 0.0, "element": 0,
                       "ally": False})
    return picked[:slots]


def _empty_spell_row() -> Dict[str, Any]:
    # `empty` is explicit because id 0 is a real spell id: the starting weapon
    # (hammer, punch) is cast as spell 0. Without the flag the policy's choice
    # of that weapon reads as "empty slot" downstream.
    return {"id": 0, "ap": 6.0, "rmin": 0.0, "rmax": 0.0,
            "damage": 0.0, "heal": 0.0, "element": 0, "ally": False,
            "empty": True}


def _enemy_rows(board: Board, fighter: Fighter, slots: int,
                include_mech: bool = False
                ) -> Tuple[List[Dict[str, Any]], bool]:
    """The enemy's own spells, or zeros when the client has not loaded them.

    The second value says whether any real damage/heal row was found. The
    caller must not rank plans with the value head when it is false: a synthetic
    monster loadout would be a guess, not an observation.
    """
    player = board.me
    if player is None or not fighter.spells:
        return [_empty_spell_row() for _ in range(slots)], False
    caster = enemy_character(fighter)
    rows = _spell_rows(board, fighter.spells, caster, player, fighter,
                       include_mech=include_mech)
    rows.sort(key=lambda row: max(row["damage"], row["heal"]), reverse=True)
    known = bool(rows)
    rows = rows[:slots]
    while len(rows) < slots:
        rows.append(_empty_spell_row())
    return rows, known


def _boss_columns(board: Board, cfg: Config, layout,
                  spawn_hp_by_id: Optional[Dict[Any, float]] = None
                  ) -> Dict[str, Any]:
    """Per-slot monster identity + boss-rule columns for one board.

    Identity sources, in order: an explicit `creature_generic_id` on the
    fighter (payload-declared beats inferred, as in `class_registry`), then
    the lazy `monster_match.resolve` over the fighter's observed casts +
    observable profile (via `live_adapter.boss_spec_columns`, whose lazy
    import means an absent identity module resolves nothing instead of
    crashing serving). Resolved ids feed `boss_rules.columns_for`;
    `boss` is the fighter's own flag widened by any nonzero rule.

    `spawn_hp_by_id` is the per-fight first-seen-HP dict (see
    `_spawn_tracker_for` for homes and reset): every enemy's positive
    hp is recorded on first sight -- even when max_hp publishes or the
    generic id is already known -- and the profile sends that ORIGINAL
    value as `spawn_hp` only when no max_hp publishes. A published
    max_hp therefore suppresses the key byte-for-byte, while a later
    poll that drops max_hp still sends the true first-seen hp.

    Two-phase damage: casts carry observed damage when the board's
    live_data attribution (or fighter-attached shapes) provides it --
    `dealt` per cast off the payload ring -- and the profile carries
    the player's published resists (`target_res`) as pricing context.
    The two-phase re-resolve itself lives in
    `live_adapter.boss_spec_columns` (shared with `FightAdapter.build`);
    damage-free boards send damage-free casts and no context keys.
    """
    n = cfg.n_actors
    ids = np.zeros(n, dtype=np.int32)
    boss = np.zeros(n, dtype=bool)
    enemies = list(board.enemies[:cfg.enemies])
    spawn_tracker = _spawn_tracker_for(board, spawn_hp_by_id)
    for fighter in enemies:
        _record_spawn_hp(spawn_tracker, fighter.id, fighter.hp)
    for slot, fighter in enumerate(enemies, start=1):
        boss[slot] = bool(getattr(fighter, "is_boss", False))
        generic = getattr(fighter, "creature_generic_id", None)
        if generic:
            ids[slot] = int(generic)
    missing = [slot for slot in range(1, len(enemies) + 1) if not ids[slot]]
    if missing:
        try:
            from combat.encounter.live_adapter import boss_spec_columns
        except Exception:  # noqa: BLE001 - unresolved, never a crash
            boss_spec_columns = None
        # Shared damage-casts helpers (same lazy-home pattern): a failed
        # import degrades to damage-free casts, the historical build.
        _casts_with_damage = None
        _damage_lists_from_sources = None
        if boss_spec_columns is not None:
            try:
                from combat.encounter.live_adapter import (
                    _casts_with_observed_damage, _damage_lists_from_sources)
                _casts_with_damage = _casts_with_observed_damage
            except Exception:  # noqa: BLE001 - damage-free casts stand
                _casts_with_damage = None
                _damage_lists_from_sources = None
        # live_data attribution over this board's payload ring, keyed by
        # source fighter id; `{}` when the board carries no payload.
        board_damage = _board_attributed_damage(board)
        # Phase-2 target resists: the player's published resists (the
        # target the enemy casts were actually priced against). None
        # when unpublished -- pricing then applies the zero default.
        target_res = _published_resists(board.me) if board.me is not None \
            else None
        if boss_spec_columns is not None:
            casts: Dict[int, Any] = {}
            profiles: Dict[int, Any] = {}
            for slot in missing:
                fighter = enemies[slot - 1]
                # Casts from the payload-published spell-id list when it
                # carries any (`Board._fighter` derives `spell_ids` from
                # the parsed descriptors when the payload publishes no
                # list, so the descriptor pass serves directly-built
                # fighters whose `spell_ids` is still empty).
                spell_ids: List[int] = []
                for value in getattr(fighter, "spell_ids", ()) or ():
                    if value is None or isinstance(value, bool):
                        continue
                    try:
                        spell_ids.append(int(value))
                    except (TypeError, ValueError):
                        continue
                if not spell_ids:
                    spell_ids = [int(s.id)
                                 for s in getattr(fighter, "spells", ())
                                 or ()]
                # Observed damage threaded into the casts (phase 2 in
                # `boss_spec_columns` prices against it): live_data
                # attribution off this board's payload ring first, the
                # fighter's own attached attribution shapes next, and
                # board `last_actions` only when neither produced any.
                # No damage anywhere -> the shared helper returns the
                # exact damage-free cast list built above, byte for byte.
                damage_lists: Dict[Any, Any] = {}
                if _damage_lists_from_sources is not None:
                    sources = [board_damage.get(fighter.id)]
                    for attr in ("observed_damage", "dealt",
                                 "observed_casts", "casts"):
                        sources.append(getattr(fighter, attr, None))
                    damage_lists = _damage_lists_from_sources(sources)
                    if not damage_lists:
                        last_rows = []
                        for row in getattr(board, "last_actions", ()) or ():
                            if not isinstance(row, dict):
                                continue
                            source = row.get("source_id", row.get("source"))
                            if source == fighter.id:
                                last_rows.append(row)
                        if last_rows:
                            damage_lists = _damage_lists_from_sources(
                                [last_rows])
                if _casts_with_damage is not None:
                    casts[slot] = _casts_with_damage(spell_ids,
                                                     damage_lists)
                else:
                    casts[slot] = [{"spell_id": sid} for sid in spell_ids]
                # Omit absent fields entirely: `monster_match` treats
                # every present field as an exact (tolerance-0) grade
                # constraint, so sentinels (max_hp=0 for a payload that
                # omits enemy max_hp, all-zero unpublished resists,
                # current ap/mp) zeroed the candidate set. Only maxima
                # actually published, when > 0, constrain; dodges stay
                # None when unpublished, so a published 0 still sends.
                profile: Dict[str, Any] = {}
                number = _matcher_positive(getattr(fighter, "max_hp", None))
                if number is not None:
                    profile["max_hp"] = number
                else:
                    # max_hp unpublished: first-seen hp is the matcher
                    # necessary condition (grade life_points >= spawn_hp).
                    # Recorded above for every enemy, so a first sight
                    # here sends this poll's hp and later polls keep it.
                    spawn = _record_spawn_hp(spawn_tracker, fighter.id,
                                             fighter.hp)
                    if spawn is not None:
                        profile["spawn_hp"] = spawn
                number = _matcher_positive(getattr(fighter, "level", None))
                if number is not None:
                    profile["level"] = number
                res = _published_resists(fighter)
                if res is not None:
                    profile["res"] = res
                number = _matcher_positive(getattr(fighter, "max_ap", None))
                if number is not None:
                    profile["ap_max"] = number
                number = _matcher_positive(getattr(fighter, "max_mp", None))
                if number is not None:
                    profile["mp_max"] = number
                if getattr(fighter, "ap_dodge", None) is not None:
                    profile["ap_dodge"] = fighter.ap_dodge
                if getattr(fighter, "mp_dodge", None) is not None:
                    profile["mp_dodge"] = fighter.mp_dodge
                if getattr(fighter, "name", None):
                    profile["name"] = fighter.name
                # Phase-2 pricing context (ignored by matcher phase 1):
                # published player resists as the damage target, and a
                # published enemy power when the fighter carries one.
                # Absent context sends no keys -- byte-identical profile.
                if target_res is not None:
                    profile["target_res"] = target_res
                caster_power = _matcher_positive(
                    getattr(fighter, "caster_power", None)
                    or getattr(fighter, "power", None)
                    or getattr(fighter, "permanent_damage_percent", None))
                if caster_power is not None:
                    profile["caster_power"] = caster_power
                profiles[slot] = profile
            try:
                frag = boss_spec_columns(casts, profiles, n, None)
            except Exception:  # noqa: BLE001 - unresolved, never a crash
                frag = {}
            if frag.get("monster_id") is not None:
                found = np.asarray(frag["monster_id"])[0]
                ids = np.where(found > 0, found, ids).astype(np.int32)
            if frag.get("boss") is not None:
                boss = boss | np.asarray(frag["boss"])[0].astype(bool)
    rule_cols = None
    if normalize_layout(layout, cfg.spells)[0] or bool(ids.any()):
        try:
            from combat.encounter import boss_rules
            rule_cols = boss_rules.columns_for(ids.tolist(), n)
        except Exception:  # noqa: BLE001 - unreadable rule table: zero rules
            rule_cols = {
                "rule_kind": np.zeros(n, dtype=np.int32),
                "rule_p1": np.zeros(n, dtype=np.float32),
                "rule_p2": np.zeros(n, dtype=np.float32),
                "rule_p3": np.zeros(n, dtype=np.float32),
            }
        if rule_cols is not None:
            boss = boss | (np.asarray(rule_cols["rule_kind"]) != 0)
    return {"monster_id": ids, "boss": boss, "rule_cols": rule_cols}


def _allocate_encounter(cfg: Config, batch: int, obs_width=None,
                        layout=None
                        ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Zero tables/spec for `batch` boards at the layout `obs_width` names.

    Default (no width) is the legacy 49/9 set, allocated exactly as before:
    same keys, same order, same dtypes. A widened layout appends the wide
    table families after the legacy seven (see `wide_table_keys`), a
    per-element `power` spec when powervec, `monster_id`/`boss` spec
    columns on every widened layout, the `rule_*` spec columns when
    the layout carries boss rules, and `cell`/`cell_obs` spec columns
    when it carries the own-cell block -- the presence gates
    `env.observe` and `env.initial_state` key on, so the emitted
    observation width matches the checkpoint that declared `obs_width`.
    """
    lay = normalize_layout(
        layout if layout is not None else obs_width, cfg.spells)
    rules, _mech, _summons, powervec, cell = \
        tuple(lay) + (False,) * (5 - len(lay))
    n = cfg.n_actors
    tables = {key: np.zeros((batch, n, cfg.spells), dtype=np.float32)
              for key in TABLE_KEYS if key not in ("spell_element", "spell_ally")}
    tables["spell_element"] = np.zeros((batch, n, cfg.spells), dtype=np.int32)
    tables["spell_ally"] = np.zeros((batch, n, cfg.spells), dtype=bool)
    if lay != LEGACY_LAYOUT:
        for key in wide_table_keys(lay):
            if key in _ELEM_TABLES:
                tables[key] = np.zeros((batch, n, cfg.spells, 5),
                                       dtype=np.float32)
            elif key == "spell_buff_active":
                tables[key] = np.zeros((batch, n, cfg.spells, n),
                                       dtype=np.float32)
            elif key == "spell_kill_creatures":
                # Gate F-id vector ([B, N, S, KILL_CREATURE_SLOTS],
                # 0-padded) -- shape/dtype identical to the
                # `build_dataset` emission.
                tables[key] = np.zeros(
                    (batch, n, cfg.spells, KILL_CREATURE_SLOTS),
                    dtype=np.float32)
            elif key == "spell_ids":
                tables[key] = np.full((batch, n, cfg.spells), -1,
                                      dtype=np.int32)
            else:
                tables[key] = np.zeros((batch, n, cfg.spells),
                                       dtype=np.float32)
    spec = {
        "hp": np.zeros((batch, n), dtype=np.float32),
        "max_hp": np.zeros((batch, n), dtype=np.float32),
        "ap_max": np.zeros((batch, n), dtype=np.float32),
        "mp_max": np.zeros((batch, n), dtype=np.float32),
        "power": np.zeros((batch, n, 5) if powervec else (batch, n),
                          dtype=np.float32),
        "res": np.zeros((batch, n, 5), dtype=np.float32),
        "dist": np.full((batch, n), 12.0, dtype=np.float32),
        "initiative": np.zeros((batch, n), dtype=np.float32),
        "alive": np.zeros((batch, n), dtype=bool),
        "first_team": np.zeros((batch,), dtype=np.int32),
    }
    if lay != LEGACY_LAYOUT:
        spec["monster_id"] = np.zeros((batch, n), dtype=np.int32)
        spec["boss"] = np.zeros((batch, n), dtype=bool)
        if rules:
            spec["rule_kind"] = np.zeros((batch, n), dtype=np.int32)
            spec["rule_p1"] = np.zeros((batch, n), dtype=np.float32)
            spec["rule_p2"] = np.zeros((batch, n), dtype=np.float32)
            spec["rule_p3"] = np.zeros((batch, n), dtype=np.float32)
        if cell:
            # Own-cell block carriage (S6): per-actor cells (-1 padding)
            # beside the batch marker the presence gate keys on. Written
            # per row by `_fill_encounter`; absent layouts allocate no
            # cell keys at all, so their spec stays byte-identical.
            spec["cell"] = np.full((batch, n), -1, dtype=np.int32)
            spec["cell_obs"] = np.ones((batch,), dtype=np.int32)
    return tables, spec


_FOLD_STAT_KEYS = ("strength", "intelligence", "chance", "agility",
                   "power", "damage", "heals")


def _serving_fold_stats(board):
    """Published character stats for the serving fold, or None.

    Present iff the board's `my_stats` payload carries a nonzero
    fold-relevant value (element stats / power / universal flat /
    heals): the all-zero default board keeps the legacy scalar
    broadcast bit for bit. `Board.character_stats()` is the reader
    (battle_solver), so the fold reads exactly the stats
    `_player_spell_rows` priced with.
    """
    stats = getattr(board, "my_stats", None)
    if not isinstance(stats, dict):
        return None
    present = False
    for key in _FOLD_STAT_KEYS:
        value = stats.get(key)
        if value is None:
            continue
        try:
            if float(value) != 0.0:
                present = True
                break
        except (TypeError, ValueError):
            continue
    if not present:
        return None
    try:
        return board.character_stats()
    except Exception:  # noqa: BLE001 - stub boards: legacy scalar stands
        return None


def _raw_spell_ev(spell):
    """(damage_elem[5], heal, element) raw normal-line EV for a LiveSpell.

    Mean roll per deduped effect line (`damage_effects`/`heal_effects`
    grade dedup), no stat/power/flat/crit/resist fold: the generated-
    pack raw channel the per-element power fold composes with.
    """
    dmg_vec = [0.0] * 5
    for eff in spell.damage_effects:
        idx = ELEMENT_INDEX.get((eff.element or "NEUTRAL").lower(), 0)
        dmg_vec[idx] += (float(eff.min_roll) + float(eff.max_roll)) / 2.0
    heal = sum((float(e.min_roll) + float(e.max_roll)) / 2.0
               for e in spell.heal_effects)
    element = (ELEMENT_INDEX.get(
        (spell.damage_effects[0].element or "NEUTRAL").lower(), 0)
        if spell.damage_effects else 0)
    return dmg_vec, heal, element


def _rawify_rows(rows, board):
    """Raw-EV copies of internal (``id``-keyed) serving rows.

    `_spell_rows` prices damage/heal through the character's stats
    (BattleSolver/DofusDamageCalculator), so a serving fold on the
    power channel would compose twice; rows built that way are
    re-priced raw here (selection already happened on folded impact).
    Adapter rows (``spell_id``-keyed, raw-priced by contract) and
    empty padding rows pass through untouched, as do ids the board
    spells do not carry.
    """
    by_id = {}
    for spell in getattr(board, "spells", None) or ():
        sid = getattr(spell, "id", None)
        if sid is not None:
            by_id.setdefault(int(sid), spell)
    if not by_id:
        return rows
    out = []
    for row in rows:
        if row.get("empty") or "spell_id" in row or row.get("id") is None:
            out.append(row)
            continue
        spell = by_id.get(int(row["id"]))
        if spell is None:
            out.append(row)
            continue
        raw = dict(row)
        dmg_vec, heal, element = _raw_spell_ev(spell)
        raw["damage"] = float(sum(dmg_vec))
        raw["heal"] = float(heal)
        raw["element"] = int(element)
        raw["damage_elem"] = tuple(dmg_vec)
        out.append(raw)
    return out


def _fill_encounter(board: Board, plan: TurnPlan, cfg: Config,
                    tables: Dict[str, np.ndarray],
                    spec: Dict[str, np.ndarray], index: int, first_team: int,
                    player_rows: Optional[Sequence[Dict[str, Any]]],
                    player_candidates: Optional[Sequence[Dict[str, Any]]],
                    enemy_rows: Optional[Dict[int, Sequence[Dict[str, Any]]]],
                    layout=LEGACY_LAYOUT,
                    boss_columns: Optional[Dict[str, Any]] = None,
                    spawn_hp_by_id: Optional[Dict[Any, float]] = None
                    ) -> None:
    enemies = board.enemies
    player = board.me
    hp = spec["hp"]
    max_hp = spec["max_hp"]
    ap_max = spec["ap_max"]
    mp_max = spec["mp_max"]
    power = spec["power"]
    res = spec["res"]
    dist = spec["dist"]
    initiative = spec["initiative"]
    alive = spec["alive"]

    scalar_map, elem_map, scalar_defaults = _mech_row_maps()
    include_mech = normalize_layout(layout, cfg.spells) != LEGACY_LAYOUT

    def fill_rows(actor: int, rows: Sequence[Dict[str, Any]]) -> None:
        for slot, row in enumerate(rows[:cfg.spells]):
            tables["spell_ap"][index, actor, slot] = row["ap"]
            tables["spell_rmin"][index, actor, slot] = row["rmin"]
            tables["spell_rmax"][index, actor, slot] = row["rmax"]
            tables["spell_damage"][index, actor, slot] = row["damage"]
            tables["spell_heal"][index, actor, slot] = row["heal"]
            tables["spell_element"][index, actor, slot] = row["element"]
            tables["spell_ally"][index, actor, slot] = row["ally"]
            if include_mech:
                # Wide columns through the adapter's row-key staging: a
                # row carrying `kill`/`triggered_start_of_turn`/... (or the
                # table-shaped key itself) lands verbatim; a missing key
                # is the inert default (0, or -1 for `spell_cooldown_set`).
                for table_key, row_key in scalar_map:
                    if table_key not in tables:
                        continue
                    if row_key in row:
                        value = row[row_key]
                    elif table_key in row:
                        value = row[table_key]
                    else:
                        value = scalar_defaults.get(table_key, 0.0)
                    tables[table_key][index, actor, slot] = \
                        float(value) if value is not None else \
                        scalar_defaults.get(table_key, 0.0)
                for table_key, row_key in elem_map:
                    if table_key not in tables:
                        continue
                    value = row.get(row_key, row.get(table_key))
                    if value is not None:
                        tables[table_key][index, actor, slot] = \
                            np.asarray(value, dtype=np.float32)
                if "spell_kill_creatures" in tables:
                    # Kill-gate staging, `build_dataset`/`live_adapter`
                    # precedent verbatim: decoded row keys
                    # (`kill_creatures`/`kill_enemy`/`kill_summoner`,
                    # or the table-shaped spellings) land as-is; a row
                    # predating them reads the legacy permit
                    # (`kill_enemy` = its own `kill`), so rows with no
                    # adapter gate data keep the pre-gate unconditional
                    # kill outcome bit for bit while adapter-priced
                    # rows gate for real in the env.
                    for ci, cid in enumerate(
                            (row.get("kill_creatures")
                             or row.get("spell_kill_creatures") or [])
                            [:KILL_CREATURE_SLOTS]):
                        tables["spell_kill_creatures"][
                            index, actor, slot, ci] = float(cid)
                    enemy = row.get("kill_enemy")
                    if enemy is None:
                        enemy = row.get("spell_kill_enemy")
                    if enemy is None:
                        enemy = 1.0 if row.get(
                            "kill", row.get("spell_kill")) else 0.0
                    tables["spell_kill_enemy"][index, actor, slot] = \
                        float(enemy)
                    summoner = row.get("kill_summoner")
                    if summoner is None:
                        summoner = row.get("spell_kill_summoner", 0.0)
                    tables["spell_kill_summoner"][index, actor, slot] = \
                        float(summoner)
                if "spell_ids" in tables:
                    if row.get("empty"):
                        tables["spell_ids"][index, actor, slot] = -1
                    else:
                        raw_id = row.get("spell_id", row.get("id", -1))
                        tables["spell_ids"][index, actor, slot] = \
                            int(raw_id) if raw_id is not None else -1

    player_cell = int(plan.final_cell)
    if player is not None:
        if "cell" in spec:
            # Cell-layout carriage: slot 0 is the board after `plan`,
            # so it carries the plan's landing cell.
            spec["cell"][index, 0] = player_cell
        hp[index, 0] = float(plan.final_hp.get(player.id, player.hp))
        max_hp[index, 0] = float(max(1, player.max_hp))
        ap_max[index, 0] = float(max(1, player.max_ap or board.my_ap))
        mp_max[index, 0] = float(max(1, player.max_mp or board.my_mp))
        res[index, 0] = _resists(player)
        initiative[index, 0] = float(player.level)
        fold_stats = _serving_fold_stats(board) if power.ndim == 3 else None
        if fold_stats is not None:
            # Serving fold (w49-foldfix2): published character stats ride
            # the per-element power channel exactly as the generated-pack
            # regime fold does -- scalar power on the slot-0 anchor (env
            # heals read fire minus slot 0 = intelligence), power+stat on
            # each element slot (neutral reads earth/STR), universal flat
            # (`fixed_damage`) and flat heals on the regime spec keys,
            # lazily allocated so absent-stats boards keep their exact
            # spec. Elemental flats (`damage_<elem>`) have no per-element
            # fixed channel in the env spec and are not carried.
            # Internal rows are re-priced raw below so the fold composes
            # exactly once (adapter rows arrive raw-priced). Absent stats
            # keep the legacy scalar broadcast verbatim.
            _p = float(getattr(fold_stats, "power", 0) or 0)
            power[index, 0] = [
                _p,
                _p + float(getattr(fold_stats, "strength", 0) or 0),
                _p + float(getattr(fold_stats, "intelligence", 0) or 0),
                _p + float(getattr(fold_stats, "chance", 0) or 0),
                _p + float(getattr(fold_stats, "agility", 0) or 0),
            ]
            if "heals" not in spec:
                spec["heals"] = np.zeros_like(hp)
            if "fixed_damage" not in spec:
                spec["fixed_damage"] = np.zeros_like(hp)
            spec["heals"][index, 0] = float(
                getattr(fold_stats, "heals", 0) or 0)
            spec["fixed_damage"][index, 0] = float(
                getattr(fold_stats, "damage", 0) or 0)
        else:
            power[index, 0] = 10.0 + float(player.level)
        alive[index, 0] = bool(player.alive and hp[index, 0] > 0)
        if player_rows is None:
            candidates = list(player_candidates) if player_candidates is not None \
                else _player_spell_rows(board, board.character_stats(), plan,
                                         include_mech=include_mech)
            if fold_stats is not None:
                candidates = _rawify_rows(candidates, board)
            rows = _pick_player_spells(candidates, plan, cfg.spells)
        else:
            rows = list(player_rows)[:cfg.spells]
            while len(rows) < cfg.spells:
                rows.append(_empty_spell_row())
            if fold_stats is not None:
                rows = _rawify_rows(rows, board)
        fill_rows(0, rows)

    for offset, fighter in enumerate(enemies[:cfg.enemies], start=1):
        if "cell" in spec:
            spec["cell"][index, offset] = int(fighter.cell)
        hp[index, offset] = float(plan.final_hp.get(fighter.id, fighter.hp))
        max_hp[index, offset] = float(max(1, fighter.max_hp))
        ap_max[index, offset] = float(max(1, fighter.max_ap or fighter.ap))
        mp_max[index, offset] = float(max(1, fighter.max_mp or fighter.mp))
        res[index, offset] = _resists(fighter)
        initiative[index, offset] = float(fighter.level)
        # Enemy power is the harvested permanent_damage_percent: 10 for every
        # live_fights2 fighter, boss or trash (the bridge's old
        # 10+level / 10+1.5*level split was invented per path).
        power[index, offset] = 10.0
        alive[index, offset] = bool(fighter.alive and hp[index, offset] > 0)
        if enemy_rows is not None and fighter.id in enemy_rows:
            rows = list(enemy_rows[fighter.id])
        else:
            rows, _known = _enemy_rows(board, fighter, cfg.spells,
                                       include_mech=include_mech)
        fill_rows(offset, rows)

    live_enemies = [f for f, keep in zip(enemies[:cfg.enemies], alive[index, 1:])
                    if keep]
    if player is not None and player.alive:
        if live_enemies:
            dist[index, 0] = min(_distance(board, player_cell, f.cell)
                                 for f in live_enemies)
        for offset, fighter in enumerate(enemies[:cfg.enemies], start=1):
            if alive[index, offset]:
                dist[index, offset] = _distance(board, fighter.cell, player_cell)
    if include_mech and "monster_id" in spec:
        cols = boss_columns
        if cols is None:
            cols = _boss_columns(board, cfg, layout,
                                 spawn_hp_by_id=spawn_hp_by_id)
        spec["monster_id"][index] = np.asarray(cols["monster_id"])
        spec["boss"][index] = np.asarray(cols["boss"], dtype=bool)
        if "rule_kind" in spec and cols.get("rule_cols") is not None:
            for key in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
                spec[key][index] = np.asarray(cols["rule_cols"][key])
    spec["first_team"][index] = int(first_team)


def _encounter_output(tables, spec, as_jax: bool) -> Any:
    if not as_jax:
        return tables, spec
    return ({key: XP.asarray(value) for key, value in tables.items()},
            {key: XP.asarray(value) for key, value in spec.items()})


def board_encounter(board: Board, plan: TurnPlan, cfg: Config,
                    first_team: int = 1,
                    player_rows: Optional[Sequence[Dict[str, Any]]] = None,
                    player_candidates: Optional[Sequence[Dict[str, Any]]] = None,
                    enemy_rows: Optional[Dict[int, Sequence[Dict[str, Any]]]] = None,
                    as_jax: bool = True,
                    obs_width=None,
                    spawn_hp_by_id: Optional[Dict[Any, float]] = None
                    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Project the live board after ``plan`` into the encounter tensors.

    ``first_team`` is 0 for the live actor (the player is acting now) and 1 for
    the value head after the player's plan (the monsters act next). ``player_rows``
    lets the live actor pin the exact four spells it bound to the policy slots;
    the value head keeps its own impact-based selection.

    ``as_jax=False`` keeps the tensors as NumPy when the caller immediately hands
    them to a jitted function; JAX converts the leaves during dispatch. Building
    seventeen individual JAX arrays here first was measurable in the live turn.

    ``obs_width`` selects the table set (see `normalize_layout`): default
    legacy 49/9, bit-identical to the pre-widening allocation.

    ``spawn_hp_by_id`` threads the per-fight first-seen-HP dict into
    `_boss_columns` (see `_spawn_tracker_for`): pass the same dict on
    every poll of one fight and clear/replace it for the next fight.
    """
    layout = _resolve_layout(cfg, obs_width)
    tables, spec = _allocate_encounter(cfg, 1, layout=layout)
    if layout != LEGACY_LAYOUT:
        boss_columns = _boss_columns(board, cfg, layout,
                                     spawn_hp_by_id=spawn_hp_by_id)
    else:
        boss_columns = None
        _record_board_spawn_hp(board, cfg, spawn_hp_by_id)
    _fill_encounter(board, plan, cfg, tables, spec, 0, first_team,
                    player_rows, player_candidates, enemy_rows,
                    layout=layout, boss_columns=boss_columns,
                    spawn_hp_by_id=spawn_hp_by_id)
    return _encounter_output(tables, spec, as_jax)


def board_encounters(board: Board, plans: Sequence[TurnPlan], cfg: Config,
                     first_team: int = 1,
                     player_candidates: Optional[Sequence[Dict[str, Any]]] = None,
                     enemy_rows: Optional[Dict[int, Sequence[Dict[str, Any]]]] = None,
                     as_jax: bool = True,
                     obs_width=None,
                     spawn_hp_by_id: Optional[Dict[Any, float]] = None
                     ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Project a whole candidate batch into one set of encounter tensors.

    The previous ranker built one 1-sample JAX tree per plan and concatenated
    seventeen arrays. Allocating the batch once removes those per-plan device
    transfers and the concatenate tree; the value head still sees exactly the
    same per-candidate rows.

    ``spawn_hp_by_id`` is threaded to `_boss_columns` once for the whole
    batch (see `board_encounter`); sightings record even at the legacy
    layout, where no identity profile is built.
    """
    plans = list(plans)
    layout = _resolve_layout(cfg, obs_width)
    tables, spec = _allocate_encounter(cfg, len(plans), layout=layout)
    if layout != LEGACY_LAYOUT:
        boss_columns = _boss_columns(board, cfg, layout,
                                     spawn_hp_by_id=spawn_hp_by_id)
    else:
        boss_columns = None
        _record_board_spawn_hp(board, cfg, spawn_hp_by_id)
    for index, plan in enumerate(plans):
        _fill_encounter(board, plan, cfg, tables, spec, index, first_team,
                        None, player_candidates, enemy_rows,
                        layout=layout, boss_columns=boss_columns,
                        spawn_hp_by_id=spawn_hp_by_id)
    return _encounter_output(tables, spec, as_jax)


@partial(jit, static_argnums=(3,))
def _batch_value(params: Dict[str, Any],
                 tables: Dict[str, Array],
                 spec: Dict[str, Array],
                 cfg: Config) -> Array:
    """Value for a whole candidate batch in one compiled program."""
    state = initial_state(spec, tables, cfg)
    acting = XP.ones((spec["hp"].shape[0],), dtype=XP.int32)
    obs, glob, mask = observe(state, tables, cfg, acting_team=acting)
    return model.forward(params, obs, glob, mask)["value"]


def score_plan(params: Dict[str, Any], board: Board, plan: TurnPlan,
               cfg: Optional[Config] = None, obs_width=None,
               spawn_hp_by_id: Optional[Dict[Any, float]] = None) -> float:
    """Player-perspective value-head estimate in [-1, 1]; +1 is a certain win.

    The value head predicts the *acting* team's result. After the player's
    plan the monsters act next, so the raw head is the monsters' value and the
    player's score is its negation. Draws sit at zero.

    ``spawn_hp_by_id`` threads the per-fight first-seen-HP dict (see
    `board_encounter`); the caller owns its lifetime/reset.
    """
    cfg = cfg or Config(max_rounds=24)
    player = board.me
    if player is not None and (not player.alive or player.hp <= 0):
        return -1.0
    if not board.enemies:
        return 1.0
    layout = _resolve_layout(cfg, obs_width, params=params)
    tables, spec = board_encounter(board, plan, cfg, as_jax=False,
                                   obs_width=layout,
                                   spawn_hp_by_id=spawn_hp_by_id)
    return -float(_batch_value(params, tables, spec, cfg)[0])


def _tactical_bonus(plan: TurnPlan) -> float:
    """Break value-head ties toward damage and kills.

    The value head was trained on coarse encounters and can saturate at +1 on
    a state that is already won. Within that plateau, the solver's damage and
    kill count are the better signal. The weight is tiny on purpose: it never
    overrides a meaningful difference in win probability.
    """
    return (1e-4 * min(float(plan.expected_damage), 1000.0)
            + 1e-3 * len(plan.kills))


def rank_plans(params: Dict[str, Any], board: Board,
               plans: Sequence[TurnPlan],
               cfg: Optional[Config] = None,
               obs_width=None,
               spawn_hp_by_id: Optional[Dict[Any, float]] = None
               ) -> List[Tuple[float, TurnPlan]]:
    """Candidates sorted by player win value, best first.

    Ties are broken by the solver's damage/kill estimate so a certain win
    picks the lethal plan rather than passing. The spell tables that do not
    depend on the candidate are built once per board, and all candidate values
    are produced by one compiled batch instead of one eager forward each.

    ``spawn_hp_by_id`` threads the per-fight first-seen-HP dict through
    `board_encounters` (see `board_encounter`); pass the same dict on
    every poll of one fight, clear/replace it for the next fight.
    """
    cfg = cfg or Config(max_rounds=24)
    plans = list(plans)
    if not plans:
        return []
    player = board.me
    if player is not None and (not player.alive or player.hp <= 0):
        return sorted([(-1.0 + _tactical_bonus(plan), plan) for plan in plans],
                      key=lambda item: item[0], reverse=True)
    if not board.enemies:
        return sorted([(1.0 + _tactical_bonus(plan), plan) for plan in plans],
                      key=lambda item: item[0], reverse=True)

    layout = _resolve_layout(cfg, obs_width, params=params)
    include_mech = layout != LEGACY_LAYOUT
    player_candidates = _player_spell_rows(
        board, board.character_stats(), plans[0], include_mech=include_mech)
    enemy_cache = {fighter.id: _enemy_rows(
                       board, fighter, cfg.spells, include_mech=include_mech)[0]
                   for fighter in board.enemies[:cfg.enemies]}
    # A varying batch size makes JAX recompile the value program for every
    # distinct candidate count. Pad to a small fixed ladder and score the
    # duplicates too, then keep only the real candidates.
    original = list(plans)
    batch = 8 if len(original) <= 8 else 1 << (len(original) - 1).bit_length()
    plans = original + [original[-1]] * (batch - len(original))
    tables, spec = board_encounters(
        board, plans, cfg, player_candidates=player_candidates,
        enemy_rows=enemy_cache, as_jax=False, obs_width=layout,
        spawn_hp_by_id=spawn_hp_by_id)
    values = np.asarray(_batch_value(params, tables, spec, cfg))
    scored = [(-float(value) + _tactical_bonus(plan), plan)
              for value, plan in zip(values[:len(original)], original)]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored
