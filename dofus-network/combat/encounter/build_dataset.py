"""Build a batched encounter dataset from the game data already in the repo.

Sources, and what is real in each row:

* class spells come from ``data/cache/official_class_spells.json`` (official
  Dofus Touch encyclopedia): AP cost, range, element, damage and heal rolls;
* monster HP, AP, MP, level and the five resistances come from
  ``data/cache/monsters_full.json`` grades;
* only the monsters' attack *shape* is modelled: an enemy has a melee, a
  ranged, a heavy and a long line whose base damage scales with its grade
  level. The cache does not map monsters to spell ids, and inventing that
  mapping here would be worse than naming it. Live fights remain the authority.

Output is one ``.npz`` with the environment tables [B,N,S] and the initial
spec [B,N,...], so the TPU kernel does not need the multi-megabyte caches.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from combat.encounter.mechanics import (  # noqa: E402
    BUFF_AP_EFFECTS, BUFF_MP_EFFECTS, BUFF_POWER_EFFECTS, ELEMENT_DAMAGE,
    KILL_CREATURE_SLOTS, STEAL_ELEMENTS, SWAP_EFFECT, TELEPORT_KIND_BY_EFFECT,
    columns_from_record, crit_probability, encode_official,
    trigger_columns_for_effects)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPELLS_PATH = REPO_ROOT / "data" / "cache" / "official_class_spells.json"
MONSTERS_PATH = REPO_ROOT / "data" / "cache" / "monsters_full.json"
DEFAULT_OUT = None

ELEMENTS = ("neutral", "earth", "fire", "water", "air")

# w42 user-declared default-stat regime: the START of the "start reducing
# slowly" curriculum ladder (default -> max -> high -> mid -> low -> real;
# win-gated advance lives in train.py). This is the sheet the user
# declared, verbatim: AP12 MP6 range6 summons6 resists35% element1500
# power150 AP-parry30 MP-parry30 AP-reduction30 MP-reduction30 wisdom150
# crit50 crit-dmg100 vitality4500 fixed-damage150 collision50 heals50
# lock50 dodge50. There is no push-damage stat anywhere to remove
# (verified: no push-damage table/stat in the repo); push-vs-wall damage
# rides the carried `collision` number below.
#
# Mapping onto the existing channels: vitality4500 -> hp, element1500
# + power150 -> the per-element power row (`folded_power_row`, sampled
# subset from `pick_loadout`, fixed values, no uniform draw; damage
# stays raw -- emitted x17.5 composed once in env), resists35% -> spec
# `res` 35 on every element (fixed, not the legacy per-board rng draw),
# AP12/MP6 -> the `ap_max`/`mp_max` caps. Everything else is CARRIED
# ONLY (fixed_damage/heals are consumed by env on vec boards): written into
# the spec arrays so the fields survive spec writes, with no consumer in
# this module (downstream live_adapter/env consumption is other workers'
# scope). `dodge50` is carried both as the generic `dodge` and as the
# shipped grade pair `pa_dodge`/`pm_dodge` (the keys monster grades
# carry), so a grade-real enemy and a regime player share one schema.
# `lock`/`dodge` additionally derive the env tackle stats at the end of
# `build` (regime packs only): `tackle_block` := spec `lock`,
# `tackle_evade` := spec `dodge`, the [B, N] float32 pair
# `env.initial_state` presence-gates on -- player/ally slots carry the
# declared sheet's lock/dodge verbatim (BD sources no player agility, so
# no fold is invented there), enemy slots carry their grade's sourced
# tackleBlock/tackleEvade bases plus the client agility/10 fold into
# both (w52: `trunc(agility/10)`, script.js:61388 -- see the enemy loop;
# raw Touch grades backfilled through the same seam initiative agility
# already uses, community-cache grades ship neither field and stay
# honest 0.0). Legacy `regime=None` packs stamp neither pair (no sourced
# lock/dodge/agility exists on that path), so the env presence gate
# stays OFF there.
# Legacy behaviour is the default: `regime=None` everywhere below, which
# adds no spec keys and consumes no different RNG draws (proven by the
# w42 SHA pin over build(8, 5) in test_stats_defaults42.py).
# w52 note: that pin re-baselines -- the client level pick changes
# which legacy spell rows price (see `_client_level_pick`); the pin
# impact is flagged with before/after hashes in the w52 handoff, not
# silently re-pinned here.
DEFAULT_REGIME: Dict[str, float] = {
    "ap_max": 12.0,
    "mp_max": 6.0,
    "range_bonus": 6.0,
    "max_summons": 6.0,
    "res": 35.0,
    "element": 1500.0,
    "power": 150.0,
    "ap_parry": 30.0,
    "mp_parry": 30.0,
    "ap_reduction": 30.0,
    "mp_reduction": 30.0,
    "wisdom": 150.0,
    "crit_chance": 50.0,
    "crit_damage": 100.0,
    "hp": 4500.0,
    "fixed_damage": 150.0,
    "collision": 50.0,
    "heals": 50.0,
    "lock": 50.0,
    "dodge": 50.0,
    "pa_dodge": 50.0,
    "pm_dodge": 50.0,
}

# Spec arrays written only in regime mode (player slots read
# DEFAULT_REGIME; enemy slots read their grade's real wisdom/pa_dodge/
# pm_dodge where the grade ships them and 0.0 elsewhere -- the enemy
# side stays grade-real, never regime-inflated).
CARRIED_SPEC_KEYS = (
    "wisdom", "pa_dodge", "pm_dodge",
    "ap_parry", "mp_parry", "ap_reduction", "mp_reduction",
    "lock", "dodge", "heals", "collision", "fixed_damage",
    "max_summons", "crit_chance", "crit_damage", "range_bonus",
)


def _resolve_regime(regime: Any) -> Optional[Dict[str, float]]:
    """`None` (legacy, bit-identical) | `"default"` | a partial mapping
    merged over DEFAULT_REGIME (scalar values). Unknown names refuse."""
    if regime is None:
        return None
    if isinstance(regime, str):
        if regime == "default":
            return dict(DEFAULT_REGIME)
        raise ValueError(f"unknown regime {regime!r} (expected 'default')")
    out = dict(DEFAULT_REGIME)
    for key, value in dict(regime).items():
        out[str(key)] = float(value)
    return out


def folded_power_row(regime: Any, elements: Any) -> np.ndarray:
    """Per-element power row [5] (env element order) for a regime player.

    The declared sheet carries two percentages that the env formula reads
    additively: scalar `power` on every element, and the regime `element`
    stat on each sampled element of this board's subset -- so a sampled
    slot is power+element (1650 on the default sheet: x17.5 in env
    pricing) and every unsampled slot is the scalar power (150: x2.5).
    This is the ONE fold application for a generated pack: the row rides
    spec `power` [B, N, 5] into the env, whose pickers price
    damage/heals/ticks/steals from it; spell damage columns stay raw dice
    EV (no `_boosted`-style damage fold on this path, or the fold would
    apply twice).

    `elements` is the board's sampled subset (env indices; a lone int is
    a mono subset). Sampling shape mirrors BD `pick_loadout` (focus
    count 70/25/5 mono/hybrid/tri over the class trio); magnitudes are
    the user's declared sheet (full element stat on every sampled
    element, not BD's secondary-fraction draw).

    Neutral (slot 0) is written as the scalar power: pricing never reads
    slot 0 (env `_power_row_pick`/`_power_row_elems` redirect neutral to
    the earth/STR slot -- client `_computeDamage` likewise prices
    neutral on strength), so neutral/weapon damage folds x17.5 exactly
    when earth is in the sampled subset and stays x2.5 otherwise. A
    neutral entry (0) in the subset folds the earth slot for the same
    reason: slot 0 itself is never read. No separate STR constant exists
    anywhere in BD/GE code to invent (BD `pick_loadout` draws its subset
    from the damage elements present, `stats` keyed by element).

    `regime` is a resolved regime mapping (or `"default"`); a legacy
    `None` regime has no declared element stat to fold and refuses.
    """
    resolved = _resolve_regime(regime)
    if resolved is None:
        raise ValueError("folded_power_row needs a regime (legacy has no "
                         "declared element stat to fold)")
    if isinstance(elements, (int, np.integer)):
        subset = [int(elements)]
    else:
        subset = [int(e) for e in elements]
    row = np.full((5,), float(resolved["power"]), dtype=np.float32)
    for elem in subset:
        if not 0 <= elem < 5:
            raise ValueError(f"element must be in 0..4, got {elem}")
        row[1 if elem == 0 else elem] = (
            float(resolved["power"]) + float(resolved["element"]))
    return row

# w35/w36 physics columns (env table families DURATION_CUT / DISPEL /
# ROLL_CLAMP / STEAL / IMMUNITY / COOLDOWN_MOD / SELF): row keys as typed
# by `mechanics` (`columns_from_record` / `mechanic_columns`) and
# `touch_source.slot` for steal. Registered in `build` and written per
# row in both write loops like `spell_shield`: keys always present,
# values real where the row source types them, env defaults
# (`cooldown_set` -1.0 = unset, rest 0.0) otherwise. `self_damage_elem`
# is the [B,N,S,5] vector sibling, handled by `_self_damage_elem_vec`.
PHYSICS_KEYS = ("duration_cut", "dispel_spell", "dispel_all", "roll_clamp",
                "roll_clamp_duration", "steal_damage", "steal_element",
                "immunity_spell", "immunity_duration", "cooldown_mod_spell",
                "cooldown_mod", "cooldown_set", "self_damage", "self_heal")
PHYSICS_DEFAULTS = {"cooldown_set": -1.0}

# w49 wave2 physics columns (buff / range / teleport-zone families +
# grid-align + the range boostability gate + the mult duration pair):
# row keys as typed by
# `mechanics` (`mechanic_columns` / `columns_from_record`; Touch rows
# spread the mechanic columns, official rows read them off the typed
# record). Registered like `PHYSICS_KEYS` above -- additive keys only,
# no RNG draws, written per row in both write loops at env defaults
# where the source types nothing (zeros, except `range_can_boost` 1.0 =
# boostable: only an explicit False on a level gates, mirroring
# `live_adapter._apply_range_columns`). `invis_duration` (effect-150
# invisibility armed rounds, `mechanics.invis_columns_for_effects`:
# last priced row verbatim, -1 permanent) rides the same tuple -- the
# env's physics-only `spell_invis_duration` table, 0.0 on rows pricing
# no 150. `buff_resist` is the [B,N,S,5]
# vector sibling and `buff_active` the all-zero [B,N,S,N] table, both
# registered beside `spell_self_damage_elem` in `build`.
# Damage multipliers (w49-multbd, the 2800-family follow-up BD missed):
# the scalar `mult_{dealt,received}_duration` pair rides this list (the
# existing registration/write loops carry them, -1 permanent verbatim);
# the [B,N,S,5] `mult_{dealt,received}` vectors are the vector siblings
# registered beside `spell_buff_resist` and written by the vec loops,
# exactly the shapes `live_adapter` stages (`spell_mult_*`,
# `env.MULT_TABLES`, physics-only, never observed -- presence in a pack
# turns the env pools on, all-zero rows arm nothing).
WAVE2_PHYSICS_KEYS = ("buff_ap", "buff_mp", "buff_power", "buff_range",
                      "buff_shield", "buff_duration", "invis_duration",
                      "range_delta",
                      "range_spell_delta", "range_spell", "range_steal",
                      "range_lock",
                      "range_lock_spell", "range_can_boost",
                      "teleport_kind", "teleport_ref", "swap", "carry",
                      "throw", "zone_kind", "zone_radius", "zone_shape",
                      "zone_damage",
                      "zone_spell", "zone_endturn", "zone_duration",
                      "zone_elem", "test_los", "cast_in_line",
                      "cast_in_diagonal",
                      "mult_dealt_duration", "mult_received_duration")
WAVE2_PHYSICS_DEFAULTS = {"range_can_boost": 1.0}

# w49 bestelem-BD columns (best-element 1200 + damage-type heal routing):
# row keys as priced by the BD mirror of `live_adapter`'s
# `_best_component` / `_heal_routing_component` (`_bd_bestelem_heal_components`
# below, over the same game-graph rows those components read) and by
# `touch_source.slot` on the Touch enemy path. Unlike PHYSICS/WAVE2 above
# these register in `build` ONLY under `mech_tables=True` (the
# live_adapter gate): a legacy build carries none of the four keys and
# stays bit-identical (LEGACY_SHA256 pin). `heal_elem` is a scalar env
# element code (neutral0 earth1 fire2 water3 air4, sentinels 5=best /
# 6=without-boost), NOT a trailing-5 vector -- the `[B, N, S]` scalar
# shape `live_adapter` stages and `env.BEST_ELEM_TABLES` /
# `env.HEAL_ROUTE_TABLES` gather.
BESTELEM_HEAL_KEYS = ("best_damage", "heal_elem", "heal_pct", "heal_bonus")

# Trigger-rule columns (788 punishment-power + 293 charge; row keys as
# priced by `mechanics.trigger_columns_for_effects`, staged by
# `live_adapter._apply_trigger_columns` into the env's physics-only
# `spell_punishment_*` / `spell_charge_*` tables, `env.TRIGGER_TABLES`).
# Registered in `build` ONLY under `mech_tables=True` (the bestelem /
# live_adapter gate): a legacy build carries none of the five keys and
# stays bit-identical (LEGACY_SHA256 pin), written per row in both
# write loops at 0.0 where the source types nothing (arms nothing).
# Player rows price off the joined game-graph level
# (`_bd_trigger_components` below, the bestelem join); Touch enemy
# rows type none today (`mechanic_columns` prices no trigger keys),
# so they read honest zeros until that builder carries them.
TRIGGER_KEYS = ("punishment_cap", "punishment_duration", "charge_basic",
                "charge_spell", "charge_duration")
# Mirrored literals from `live_adapter` (BD must not import live_adapter,
# see the summon join note): effect id 1200 "(best element)" and the
# routed-heal family -> env element codes (81/108/407 fire slot 2 -- 108
# is worded "(Fire)", 81/407 carry no element word and the client heal
# switch defaults to intelligence; 3011 Neutral also defaults to the
# intelligence slot in env; 143 without-boost sentinel 6; 3013 best
# sentinel 5; 3009 earth 1, 3007 water 3, 3005 air 4).
_BD_BEST_DAMAGE_EFFECT = 1200
_BD_HEAL_ROUTED_ELEMENT = {81: 2, 108: 2, 143: 6, 407: 2, 3005: 4, 3007: 3,
                           3009: 1, 3011: 0, 3013: 5}
_BD_HEAL_PCT_EFFECTS = frozenset({1109})


def _avg(roll: Dict[str, Any]) -> float:
    return (float(roll.get("min_roll") or 0) + float(roll.get("max_roll") or 0)) / 2.0


def _client_level_pick(entries, threshold, level_of):
    """One level row by the client's own selection rule.

    Client `Spell#setLevelByPlayerLevel` (`client/beautified/script.js:
    65359-65366`) walks `spell.spellLevels` in stored order: at the first
    level whose `minPlayerLevel` exceeds the player level it calls
    `setLevel(i)`, which resolves to index `i - 1`
    (`_getSpellLevelByLevel`, script.js:65376, `spellLevels[e - 1]`) --
    i.e. the PREVIOUS stored level; when no level exceeds, it calls
    `setLevel(t.length)`, the last stored level. Stored order is client
    order (`mechanics.py:547-551`: spells.jsonl stored order matches
    `class_Spells.spellLevels` for every shipped spell), so entries are
    walked as stored and never sorted by their level key (sorting breaks
    the non-monotonic spells 2429/2519/2532). On the monotonic breed
    tier patterns (`[b, b, b, b, b+50, b+100]`, all 352 breed spells)
    this is exactly last-of-tie among eligible levels -- the behaviour
    the old Python `max` (first-tie wins) got wrong. First-exceeding at
    index 0 has no previous level (the client's `setLevel(0)` is invalid
    there); BD's pre-existing fallback is the first row, kept.
    """
    items = list(entries or [])
    if not items:
        return None
    threshold = int(threshold)
    for i, entry in enumerate(items):
        if int(level_of(entry) or 0) > threshold:
            return items[i - 1] if i else items[0]
    return items[-1]


def _spell_at_level(spell: Dict[str, Any], level: int) -> Optional[Dict[str, Any]]:
    levels = spell.get("levels") or []
    if not levels:
        return None
    return _client_level_pick(
        levels, level, lambda row: int(row.get("required_level") or 0))


def _spell_row(spell: Dict[str, Any], level_data: Dict[str, Any]) -> Dict[str, Any]:
    """Turn one official spell level into the simulator's five numbers."""
    damage_by_element: Dict[str, float] = {}
    heal = 0.0
    for effect in level_data.get("normal_effects") or []:
        roll = effect.get("damage") or {}
        element = str(roll.get("element") or "").upper()
        if element == "HEAL":
            heal += _avg(roll)
        elif element in {e.upper() for e in ELEMENTS}:
            damage_by_element[element] = damage_by_element.get(element, 0.0) + _avg(roll)
        h = effect.get("heal") or {}
        if h:
            heal += _avg(h)
    if damage_by_element:
        element = max(damage_by_element, key=damage_by_element.get)
        damage = damage_by_element[element]
        elem_index = [e.upper() for e in ELEMENTS].index(element)
        ally = False
    else:
        damage = 0.0
        elem_index = 0
        ally = heal > 0
    return {
        "id": spell.get("id"),
        "name": spell.get("name"),
        "ap": float(level_data.get("ap_cost") or 6),
        "rmin": float(level_data.get("min_range") or 0),
        "rmax": float(level_data.get("max_range") or 0),
        "damage": damage,
        "heal": heal if ally else 0.0,
        "element": elem_index,
        "ally": ally,
    }


GG_PATH = REPO_ROOT / "data" / "game_graph"
RAW_SPELL_LEVELS_PATH = REPO_ROOT.parent / "recon" / "static" / "raw" / "class_SpellLevels.json"

# Shipped-limit join counters for the official rows below: how many official
# level rows resolved their limits by exact level id, by the nearest graph
# level, or not at all. Reset and snapshotted into `stats` by `build`.
OFFICIAL_LIMIT_JOIN: Dict[str, int] = {"exact": 0, "nearest": 0, "unmatched": 0}

_GRAPH_LIMIT_INDEX: Optional[Tuple[Dict[int, Dict[str, float]],
                                   Dict[int, List[Tuple[int, Dict[str, float]]]]]] = None


def _graph_limit_index() -> Tuple[Dict[int, Dict[str, float]],
                                  Dict[int, List[Tuple[int, Dict[str, float]]]]]:
    """Graph spell levels keyed for the official-row limit join, loaded once.

    `data/game_graph/spells.jsonl` carries the shipped limit fields
    (`max_cast_per_turn`/`target`/`fight`, `initial_cooldown`,
    `global_cooldown`); `min_cast_interval` it does not, so that one comes
    from the raw `class_SpellLevels` table by level id -- the same bridge
    `live_adapter._raw_level_intervals` uses for the live path. Returns
    `(by_level_id, by_spell)` where `by_spell` lists
    `(min_player_level, limits)` per spell. A missing file degrades to
    empty indexes (every official row unmatched, limits zero), exactly the
    pre-join behaviour.
    """
    global _GRAPH_LIMIT_INDEX
    if _GRAPH_LIMIT_INDEX is None:
        by_level_id: Dict[int, Dict[str, float]] = {}
        by_spell: Dict[int, List[Tuple[int, Dict[str, float]]]] = {}
        graph_path = GG_PATH / "spells.jsonl"
        if graph_path.is_file():
            intervals: Dict[int, int] = {}
            if RAW_SPELL_LEVELS_PATH.is_file():
                raw = json.loads(RAW_SPELL_LEVELS_PATH.read_text(
                    encoding="utf-8", errors="replace"))
                for key, lv in raw.items():
                    if isinstance(lv, dict):
                        try:
                            intervals[int(key)] = int(lv.get("minCastInterval") or 0)
                        except (TypeError, ValueError):
                            continue
            for line in graph_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                sp = json.loads(line)
                for lv in sp.get("levels") or []:
                    limits = {
                        "max_cast_turn": float(lv.get("max_cast_per_turn") or 0),
                        "max_cast_target": float(lv.get("max_cast_per_target") or 0),
                        "max_cast_fight": float(lv.get("max_cast_per_fight") or 0),
                        "initial_cooldown": float(lv.get("initial_cooldown") or 0),
                        "global_cooldown": float(lv.get("global_cooldown") or 0),
                        "min_cast_interval": float(
                            lv.get("min_cast_interval")
                            or intervals.get(int(lv["level_id"]), 0)),
                    }
                    by_level_id[int(lv["level_id"])] = limits
                    by_spell.setdefault(int(sp["spell_id"]), []).append(
                        (int(lv.get("min_player_level") or 0), limits))
        _GRAPH_LIMIT_INDEX = (by_level_id, by_spell)
    return _GRAPH_LIMIT_INDEX


def _official_level_limits(spell_id: Any, level_data: Dict[str, Any],
                           ) -> Dict[str, float]:
    """Shipped limits for one official spell level, joined from the graph.

    The official encyclopedia rows (`official_class_spells.json`) type no
    limit columns the env reads, and 1,034 of their 1,980 levels carry a
    per-turn cap (547 per-target) the corpus used to register as unlimited.
    Join, in order: the exact graph level when the official row carries a
    `spell_level_id` (330 of 1,980 do); else the spell's graph level by
    the client stored-order rule (`_client_level_pick` on
    `min_player_level` at the official row's `required_level` -- the
    graph rows are indexed in spells.jsonl stored order); else zeros,
    counted unmatched. The chosen kind is tallied in
    `OFFICIAL_LIMIT_JOIN`.
    """
    by_level_id, by_spell = _graph_limit_index()
    level_id = level_data.get("spell_level_id")
    if level_id is not None and int(level_id) in by_level_id:
        OFFICIAL_LIMIT_JOIN["exact"] += 1
        return dict(by_level_id[int(level_id)])
    try:
        sid = int(spell_id)
    except (TypeError, ValueError):
        sid = -1
    cands = by_spell.get(sid) or []
    if not cands:
        OFFICIAL_LIMIT_JOIN["unmatched"] += 1
        return {"max_cast_turn": 0.0, "max_cast_target": 0.0,
                "max_cast_fight": 0.0, "initial_cooldown": 0.0,
                "global_cooldown": 0.0, "min_cast_interval": 0.0}
    OFFICIAL_LIMIT_JOIN["nearest"] += 1
    required = int(level_data.get("required_level") or 0)
    pick = _client_level_pick(cands, required, lambda entry: entry[0])
    return dict(pick[1])


# Graph summon join for the official rows (w49-summonretain): the
# encyclopedia prose types no species id (`encode_official` always carries
# `summon_ids=[]`), so a summon spell is invisible to this builder unless
# its species are joined from `data/game_graph/spells.jsonl` by spell id --
# the same id space the limits join above already reads. Priced-summon
# effect ids are live_adapter's `_SUMMON_IDS` (181/1011/1008, mirrored here
# as literals because BD must not import live_adapter); 180/405 are the
# retention-only double/replace ids (see live_adapter
# `_SUMMON_RETENTION_IDS`): they join as a `creates_double` flag and price
# no body. Per graph level this indexes the damage legs
# `live_adapter._summon_line` prices through `expected_damage` -- the
# strongest tier per element (normal and crit tiers separately) plus the
# level's crit probability -- feeding `_bd_summon_line`'s species-kit
# maximum, the BD mirror of the live damage leg. BD must not import
# live_adapter, so the live helpers are replicated verbatim below
# (`_price_effects`' damage branch, `_blended_by_elem`'s average,
# `_crit_probability`, `_crit_ctx_from_grade`); the parity test in
# test_stats_defaults42.py guards the replication against drift.
_GRAPH_SUMMON_INDEX: Optional[Tuple[Dict[int, list], Dict[int, dict]]] = None
_GRAPH_SUMMON_IDS = (181, 1011, 1008)
_GRAPH_DOUBLE_IDS = (180, 405)
# Graph utility join (w49-utilityretain), the mirror of
# `live_adapter._is_utility_effects` on effect ids: teleport kinds + swap
# (`mechanics.TELEPORT_KIND_BY_EFFECT` keys / `SWAP_EFFECT`), AP/MP/power
# buff grants (`mechanics.BUFF_*_EFFECTS`), and invisibility 150 as a
# literal (the priced `invis_duration` column rides the w49-invisbuilder
# chain; retention is by effect id, the live_adapter precedent).
_GRAPH_UTILITY_IDS = (frozenset(TELEPORT_KIND_BY_EFFECT) | {SWAP_EFFECT, 150}
                      | set(BUFF_AP_EFFECTS) | set(BUFF_MP_EFFECTS)
                      | set(BUFF_POWER_EFFECTS))
# live_adapter.EFFECT_ELEMENT mirrored: mechanics' ELEMENT_DAMAGE /
# STEAL_ELEMENTS carry the same id set (damage 96-100, steals 82/91-95)
# under the same element names, and ELEMENTS is the env element order,
# so the derived map is that literal (monster_mech's override of
# EFFECT_ELEMENT re-asserts the 91-100 values and carries no 82).
_GRAPH_EFFECT_ELEMENT: Dict[int, int] = {
    eid: ELEMENTS.index(name)
    for eid, name in {**ELEMENT_DAMAGE, **STEAL_ELEMENTS}.items()
}
# live_adapter._CRIT_HIT_KEYS / _CRIT_DMG_KEYS, mirrored as literals.
_GRAPH_CRIT_HIT_KEYS = ("critical_hit", "criticalHit",
                        "critical_hit_bonus", "crit_bonus")
_GRAPH_CRIT_DMG_KEYS = ("damage_critical", "critical_damage",
                        "damage_critical_bonus", "crit_damage")


def _graph_by_elem(effects) -> Dict[int, float]:
    """Strongest-per-element average damage of one effect tier.

    The damage branch of `live_adapter._price_effects` verbatim (no heal
    branch: summon damage prices damage only): `dice_num`/`dice_side`
    are the roll MIN/MAX, sentinel rows (`lo >= 10000` or
    `hi >= 100000`) are skipped, duplicate rows are tiers and only the
    strongest average per element survives (dict insertion order is the
    first-seen element order, exactly as live's).
    """
    by_elem: Dict[int, float] = {}
    for eff in effects or []:
        if not isinstance(eff, dict):
            continue
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue  # sentinel/mechanic rows, as live
        eid = eff.get("effect_id")
        if eid in _GRAPH_EFFECT_ELEMENT and (lo or hi):
            elem = _GRAPH_EFFECT_ELEMENT[eid]
            avg = (lo + hi) / 2.0
            prev = by_elem.get(elem)
            if prev is None or avg > prev:
                by_elem[elem] = avg
    return by_elem


def _graph_critical_effects(level_row: Dict[str, Any]) -> list:
    """The level's crit effect list under either graph key spelling
    (`live_adapter._critical_effects`, verbatim)."""
    for key in ("critical_effects", "criticalEffect"):
        effs = level_row.get(key)
        if effs:
            return effs
    return level_row.get("critical_effects") or []


def _graph_crit_probability_raw(level_row: Dict[str, Any]) -> float:
    """The level's shipped crit probability `cp`, before any caster bonus
    (`live_adapter._crit_probability`'s extraction, verbatim)."""
    cp = None
    for key in ("crit_probability", "criticalHitProbability",
                "critical_hit_probability"):
        if level_row.get(key) is not None:
            cp = level_row.get(key)
            break
    try:
        return float(cp or 0)
    except (TypeError, ValueError):
        return 0.0


def _bd_ctx_stat(ctx: Any, keys) -> float:
    """First numeric stat in `ctx` (or its nested stat dicts) under `keys`,
    else 0 (`live_adapter._ctx_stat`, verbatim)."""
    if not isinstance(ctx, dict):
        return 0.0
    for source in (ctx, ctx.get("stats") or {}, ctx.get("my_stats") or {},
                   ctx.get("characteristics") or {},
                   ctx.get("characteristic") or {}):
        if not isinstance(source, dict):
            continue
        for key in keys:
            val = source.get(key)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
    return 0.0


def _bd_grade_crit_ctx(grade: Any) -> Tuple[float, float]:
    """`(critical_hit_bonus, damage_critical_bonus)` readable from the
    summoned species' grade -- `live_adapter._crit_ctx_from_grade` with no
    actor (the `_summon_line` call shape): grades ship neither field, so
    both read 0.0 on the shipped graph, priced through the same seam
    either way."""
    return (_bd_ctx_stat(grade, _GRAPH_CRIT_HIT_KEYS),
            _bd_ctx_stat(grade, _GRAPH_CRIT_DMG_KEYS))


def _bd_level_damage(normal_by: Dict[int, float], crit_by: Dict[int, float],
                     cp: float, crit_hit_bonus: float,
                     crit_damage_bonus: float) -> float:
    """Dominant-element crit-blended EV of one graph level: the damage
    scalar of `live_adapter.expected_damage` with no level resolver (the
    `_summon_line` call shape -- plain rows only, no execute expansion).

    Blend verbatim: `p = 0 if cp == 0 else clamp(cp + crit_hit_bonus,
    1, 100) / 100` (`_crit_probability`); when `p > 0` and a crit tier
    priced, each element blends `(1-p)*normal + p*(crit + bonus)` -- the
    bonus lands only on elements carrying a crit tier, an element present
    on one side blends against 0 on the other (`_blended_by_elem`'s
    average). The dominant element is then the blended maximum, first
    maximal in blended map order (live's `max` pick).
    """
    p = (0.0 if cp == 0 else
         min(100.0, max(1.0, cp + crit_hit_bonus)) / 100.0)
    by_elem = normal_by
    if p > 0 and crit_by:
        blended: Dict[int, float] = {}
        elems = list(normal_by) + [e for e in crit_by if e not in normal_by]
        for elem in elems:
            n = normal_by.get(elem)
            c = crit_by.get(elem)
            blended[elem] = (
                (1.0 - p) * (n if n is not None else 0.0)
                + p * ((c + crit_damage_bonus) if c is not None else 0.0))
        by_elem = blended
    if by_elem:
        elem = max(by_elem, key=lambda e: by_elem[e])
        return float(by_elem[elem])
    return 0.0


def _graph_summon_index():
    """`(by_spell, monsters)` from the game graph, loaded once.

    `by_spell`: {spell_id: [(min_player_level, [species ids],
    creates_double, normal_by_elem, crit_by_elem, crit_probability),
    ...]} in shipped level order, the last three from `_graph_by_elem` /
    `_graph_crit_probability_raw` (the `_bd_level_damage` legs);
    `monsters`: {monster_id: {"grades": [...], "spell_ids": [...]}}.
    A missing graph file degrades to empty indexes (no row joins a
    summon), exactly the pre-join behaviour.
    """
    global _GRAPH_SUMMON_INDEX
    if _GRAPH_SUMMON_INDEX is None:
        by_spell: Dict[int, list] = {}
        graph_path = GG_PATH / "spells.jsonl"
        if graph_path.is_file():
            for line in graph_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                sp = json.loads(line)
                entries = []
                for lv in sp.get("levels") or []:
                    species: List[int] = []
                    creates_double = False
                    utility = False
                    for eff in lv.get("effects") or []:
                        if not isinstance(eff, dict):
                            continue
                        eid = int(eff.get("effect_id")
                                  or eff.get("effectId") or -1)
                        if eid in _GRAPH_SUMMON_IDS:
                            species.append(
                                int(eff.get("dice_num")
                                    or eff.get("diceNum") or 0))
                        elif eid in _GRAPH_DOUBLE_IDS:
                            creates_double = True
                        if eid in _GRAPH_UTILITY_IDS:
                            utility = True
                    entries.append((int(lv.get("min_player_level") or 0),
                                    species, creates_double,
                                    _graph_by_elem(lv.get("effects") or []),
                                    _graph_by_elem(
                                        _graph_critical_effects(lv)),
                                    _graph_crit_probability_raw(lv),
                                    utility))
                if entries:
                    by_spell[int(sp["spell_id"])] = entries
        monsters: Dict[int, dict] = {}
        monsters_path = GG_PATH / "monsters.jsonl"
        if monsters_path.is_file():
            for line in monsters_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                mon = json.loads(line)
                monsters[int(mon["monster_id"])] = {
                    "grades": mon.get("grades") or [],
                    "spell_ids": mon.get("spell_ids") or [],
                }
        _GRAPH_SUMMON_INDEX = (by_spell, monsters)
    return _GRAPH_SUMMON_INDEX


def _graph_summon_at(spell_id: Any, required_level: int):
    """`([species ids], creates_double)` for one spell at a required level.

    Graph level by the `_official_level_limits` rule (`_client_level_pick`
    over the stored-order entries at `required_level`). Unknown spell ->
    ([], False).
    """
    try:
        sid = int(spell_id)
    except (TypeError, ValueError):
        return [], False
    entries = (_graph_summon_index()[0].get(sid) or [])
    if not entries:
        return [], False
    pick = _client_level_pick(entries, required_level, lambda e: e[0])
    return list(pick[1]), bool(pick[2])


def _graph_utility_at(spell_id: Any, required_level: int) -> bool:
    """Graph utility flag for one spell at a required level (nearest graph
    level by the `_official_level_limits` rule, as `_graph_summon_at`):
    True when that level carries invisibility/teleport/swap or an
    AP/MP/power buff effect (`_GRAPH_UTILITY_IDS`). Unknown spell -> False.
    """
    try:
        sid = int(spell_id)
    except (TypeError, ValueError):
        return False
    entries = (_graph_summon_index()[0].get(sid) or [])
    if not entries:
        return False
    pick = _client_level_pick(entries, required_level, lambda e: e[0])
    return bool(pick[6])


def _bd_summon_line(ids: List[int], level: int):
    """`(bodies, hp_each, damage_each)` for one BD player summon row.

    The BD mirror of `live_adapter._summon_line` (which BD cannot import:
    live_adapter is outside the encounter bundle's module set): bodies are
    the joined species resolving in the graph monsters; hp/damage are the
    FIRST resolved species homogenised -- nearest grade to `level` by
    absolute level distance (first-minimum tie-break, `min` semantics),
    that grade's `life_points`, and the strongest damage line of that
    species' kit at that grade's level, priced exactly as live prices it
    (`_bd_level_damage`: strongest tier per element, sentinel rows
    skipped, dominant element only, crit tier blended at the level's
    crit probability with the grade's crit bonuses; depth 1 plain rows
    only, no execute expansion -- a kit summon row contributes only its
    own plain damage, never its summons).
    """
    by_spell, monsters = _graph_summon_index()
    real = [int(i) for i in (ids or []) if int(i) > 0 and int(i) in monsters]
    if not real:
        return 0, 0.0, 0.0
    mon = monsters[real[0]]
    grades = mon.get("grades") or []
    if not grades:
        return 0, 0.0, 0.0
    nearest = min(grades,
                  key=lambda g: abs(int(g.get("level") or 0) - int(level)))
    ref_level = int(nearest.get("level") or level)
    # Summoned species are monsters: crit ctx from the grade (live's
    # `_crit_ctx_from_grade(nearest)` in `_summon_line`).
    crit_hit_bonus, crit_damage_bonus = _bd_grade_crit_ctx(nearest)
    damage = 0.0
    for sid in mon.get("spell_ids") or []:
        try:
            entries = by_spell.get(int(sid)) or []
        except (TypeError, ValueError):
            continue
        if not entries:
            continue
        pick = _client_level_pick(entries, ref_level, lambda e: e[0])
        damage = max(damage, _bd_level_damage(
            pick[3], pick[4], pick[5], crit_hit_bonus, crit_damage_bonus))
    return len(real), float(nearest.get("life_points") or 0.0), float(damage)


# Graph best/heal join for the official rows (w49-bestelembd): the
# encyclopedia prose types no effect ids (a "(best element)" line carries
# no damage dict, a heal line no element), so the 1200 / routed-heal
# components price off the same game-graph level the limits and summon
# joins above read -- the exact snake-row dicts `live_adapter`'s
# `_best_component` / `_heal_routing_component` consume. Indexed once as
# `{spell_id: [(min_player_level, level_row)]}` with `level_row` carrying
# only `effects` / `critical_effects` / `crit_probability` verbatim.
_GRAPH_BESTELEM_INDEX: Optional[Dict[int, list]] = None


def _graph_bestelem_index() -> Dict[int, list]:
    global _GRAPH_BESTELEM_INDEX
    if _GRAPH_BESTELEM_INDEX is None:
        by_spell: Dict[int, list] = {}
        graph_path = GG_PATH / "spells.jsonl"
        if graph_path.is_file():
            for line in graph_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                sp = json.loads(line)
                entries = []
                for lv in sp.get("levels") or []:
                    entries.append((
                        int(lv.get("min_player_level") or 0),
                        {"effects": lv.get("effects") or [],
                         "critical_effects": lv.get("critical_effects") or [],
                         "crit_probability": lv.get("crit_probability") or 0}))
                if entries:
                    by_spell[int(sp["spell_id"])] = entries
        _GRAPH_BESTELEM_INDEX = by_spell
    return _GRAPH_BESTELEM_INDEX


def _bd_strongest_tier(effects):
    """Strongest `(avg, lo, hi)` dice tier -- BD mirror of
    `live_adapter._strongest_dice_tier` (sentinel-guarded, first
    strongest wins ties)."""
    best = None
    for eff in effects or []:
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue
        avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
        if best is None or avg > best[0]:
            best = (avg, float(lo), float(hi))
    return best


def _bd_bestelem_heal_components(spell_id: Any, required_level: int):
    """`(best_damage, heal_elem, heal_pct, heal_bonus)` for one official
    row -- the BD mirror of `live_adapter._best_component` (1200 amount,
    element never chosen at row-build) and `_heal_routing_component`
    (routed-heal element code + 1109 percent), ctx-free exactly as the
    live components price a ctx-less caster (crit bonus and heal bonus
    both 0.0; no BD row carries a caster ctx at load time). The graph
    level joins by the `_official_level_limits` rule
    (`_client_level_pick` over the stored-order entries at
    `required_level`); unknown spell / missing graph ->
    `(0.0, 2.0, 0.0, 0.0)`, the live defaults (fire-slot heal code 2).

    Residuals vs the full live path, by construction of this input:
    graph rows carry no `triggers` and this join carries no
    execute-spell resolver, so the live components' partition (I-only)
    and exec-expansion legs never fire here -- on this same dict the
    live components return these same values (cross-pinned in
    test_bestelemheal). Pure best-element rows stay dropped by the
    loadout filter above (official damage 0 / heal 0, the pre-existing
    BD prose blindness); mixed rows carry the components.
    """
    try:
        sid = int(spell_id)
    except (TypeError, ValueError):
        return 0.0, 2.0, 0.0, 0.0
    entries = _graph_bestelem_index().get(sid) or []
    if not entries:
        return 0.0, 2.0, 0.0, 0.0
    level_row = _client_level_pick(
        entries, int(required_level or 0), lambda e: e[0])[1]
    effects = level_row.get("effects") or []

    best_damage = 0.0
    priced = _bd_strongest_tier([e for e in effects
                   if e.get("effect_id") == _BD_BEST_DAMAGE_EFFECT
                   and (e.get("dice_num") or e.get("dice_side"))])
    if priced is not None:
        best_damage = priced[0]
        p = crit_probability(level_row)
        if p > 0:
            crit = _bd_strongest_tier(
                [e for e in (level_row.get("critical_effects") or [])
                         if e.get("effect_id") == _BD_BEST_DAMAGE_EFFECT
                         and (e.get("dice_num") or e.get("dice_side"))])
            if crit is not None:
                best_damage = (1.0 - p) * priced[0] + p * crit[0]
    flat = [e for e in effects
            if e.get("effect_id") in _BD_HEAL_ROUTED_ELEMENT
            and (e.get("dice_num") or e.get("dice_side"))]
    heal_elem = 2
    routed = _bd_strongest_tier(flat)
    if routed is not None:
        for eff in flat:
            lo = eff.get("dice_num") or 0
            hi = eff.get("dice_side") or lo
            if lo >= 10000 or hi >= 100000:
                continue
            avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
            if avg == routed[0]:
                heal_elem = _BD_HEAL_ROUTED_ELEMENT[int(eff["effect_id"])]
                break
    heal_pct = 0.0
    for eff in effects:
        if eff.get("effect_id") not in _BD_HEAL_PCT_EFFECTS:
            continue
        lo = eff.get("dice_num") or 0
        if lo >= 10000:
            continue
        heal_pct = max(heal_pct, float(lo))
    return float(best_damage), float(heal_elem), float(heal_pct), 0.0


def _bd_trigger_components(spell_id: Any, required_level: int):
    """Trigger-rule row keys for one official row -- the BD mirror of
    `live_adapter`'s `_apply_trigger_columns` staging off
    `mechanics.trigger_columns_for_effects` (788-power cap/duration +
    293 charge basic/spell/duration). Priced off the same joined
    game-graph level as `_bd_bestelem_heal_components` (the same index,
    the same nearest-level rule: the encyclopedia prose types no effect
    ids, so a "Punishment of #2..." line carries nothing to price).
    Exec-carried rows are NOT expanded here (no resolver on this path --
    the live path's residual, shared with the bestelem join above);
    the graph level's own effects price verbatim. Unknown spell /
    missing graph -> all-zero dict (arms nothing, the live defaults).
    """
    out = {key: 0.0 for key in TRIGGER_KEYS}
    try:
        sid = int(spell_id)
    except (TypeError, ValueError):
        return out
    entries = _graph_bestelem_index().get(sid) or []
    if not entries:
        return out
    level_row = _client_level_pick(
        entries, int(required_level or 0), lambda e: e[0])[1]
    out.update(trigger_columns_for_effects(level_row.get("effects") or []))
    return out


def load_class_loadouts(level: int,
                        payload: Optional[Dict[str, Any]] = None
                        ) -> List[Tuple[str, List[Dict[str, Any]]]]:
    if payload is None:
        payload = json.loads(SPELLS_PATH.read_text(encoding="utf-8"))
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    for cls in payload.get("classes") or []:
        rows: List[Dict[str, Any]] = []
        for spell in cls.get("spells") or []:
            lv = _spell_at_level(spell, level)
            if lv is None:
                continue
            row = _spell_row(spell, lv)
            # Summon join (w49-summonretain): species ids + the
            # double/replace flag from the graph level nearest the
            # official row's required level. A pure summon/double spell
            # (damage 0, heal 0) was dropped here before this join -- the
            # row never existed for `pick_loadout` to retain.
            summon_ids, creates_double = _graph_summon_at(
                spell.get("id"), int(lv.get("required_level") or 0))
            # Utility join (w49-utilityretain), same shape: prose types no
            # teleport/buff/invis effect ids either, so a pure utility
            # spell (damage 0, heal 0) was dropped here before this join.
            utility = _graph_utility_at(
                spell.get("id"), int(lv.get("required_level") or 0))
            if row["damage"] > 0 or row["heal"] > 0 or summon_ids \
                    or creates_double or utility:
                # The same sentence the environment reads for a monster, read for the player:
                # 264 of 1,980 class spell levels push and 36 steal MP. `encode_official` prices
                # damage identically to `_spell_row` on all 1,980, so this is one cast described
                # twice, not a second opinion.
                try:
                    rec = encode_official(lv)
                except ValueError:
                    # A summon-only prose row the encyclopedia encoder
                    # refuses (no recognised effect): no honest row to
                    # keep. Damage/heal rows never raised here before.
                    continue
                row.update(columns_from_record(rec))
                # Shipped cast limits joined from the graph level (see
                # `_official_level_limits`): without this every class row
                # registered 0 = unlimited and generated kits recast spells
                # the client forbids.
                row.update(_official_level_limits(spell.get("id"), lv))
                # Best-element / routed-heal components off the joined
                # graph level (see `_bd_bestelem_heal_components`): row
                # keys only here -- `build` registers the tables solely
                # under `mech_tables=True`, so legacy packs never read
                # them and stay bit-identical.
                (_bd_best, _bd_helem, _bd_hpct, _bd_hbonus) = \
                    _bd_bestelem_heal_components(
                        spell.get("id"), int(lv.get("required_level") or 0))
                row["best_damage"] = _bd_best
                row["heal_elem"] = _bd_helem
                row["heal_pct"] = _bd_hpct
                row["heal_bonus"] = _bd_hbonus
                # Trigger-rule components off the same joined graph
                # level (`_bd_trigger_components`): row keys here --
                # `build` registers/writes the tables in both loops,
                # zeros where the joined level carries no 788/293 row.
                row.update(_bd_trigger_components(
                    spell.get("id"), int(lv.get("required_level") or 0)))
                row["summon_ids"] = summon_ids
                row["creates_double"] = bool(creates_double)
                row["utility"] = bool(utility)
                rows.append(row)
        if rows:
            out.append((cls.get("name") or str(cls.get("breed_id")), rows))
    return out


def _boosted(row: Dict[str, Any], stat: float) -> Dict[str, Any]:
    """A copy of a spell row with the character's elemental stat folded in.

    The environment has one global ``power``; a real build puts most of its
    stats into one or two elements. Folding the elemental stat into the spell
    damage makes the focused spell stronger in the observation, which is the
    tradeoff the policy has to learn: a focused element can beat a weaker
    off-element spell even when the target resists it.

    Legacy (`regime=None`) packs price through this scalar bake only.
    Regime packs (:func:`pick_loadout` regime mode) use `_raw_tagged`
    instead: damage stays raw dice and the stat rides the per-element
    power channel (`folded_power_row`), so the fold composes exactly
    once (w49-foldfix contract unification -- the pre-unification regime
    path baked x16 into scalar damage and paid env power x2.5 again,
    x40 total, an accidental double-composition).
    """
    out = dict(row)
    out["damage"] = float(row["damage"]) * (100.0 + stat) / 100.0
    out["_elem_stat"] = float(stat)
    return out


def _raw_tagged(row: Dict[str, Any], stat: float) -> Dict[str, Any]:
    """A copy of a spell row with raw damage untouched, stat tagged.

    The regime-mode twin of `_boosted`: `_fill_ally` reads `_elem_stat`
    off the picked rows to build the board's folded power row; the tag
    itself is never written into a pack array.
    """
    out = dict(row)
    out["_elem_stat"] = float(stat)
    return out


def _summon_representative(rows: List[Dict[str, Any]]):
    """The one summon spell a regime kit retains, or None.

    Mirror of `live_adapter.player_kit_pins`' summon representative on BD
    rows: candidates are rows carrying joined species (`summon_ids`) or
    the retention-only double/replace flag (`creates_double`); the
    representative is the highest priced damage, ties to the lowest spell
    id (BD rows carry no `_rank_damage` -- their `damage` is the priced
    figure the loadout itself ranks by). Classes with no candidate
    (Feca/Iop in the shipped census) reserve nothing and keep the legacy
    loadout below.
    """
    cands = [r for r in rows
             if r.get("summon_ids") or r.get("creates_double")]
    if not cands:
        return None
    return min(cands, key=lambda r: (-float(r.get("damage") or 0.0),
                                     int(r.get("id") or 0)))


def _utility_representative(rows: List[Dict[str, Any]]):
    """The one utility spell a regime kit retains, or None.

    Mirror of `live_adapter.player_kit_pins`' utility representative on BD
    rows: candidates carry the graph utility join (`utility`, from
    `_graph_utility_at`) or a priced utility column (`teleport_kind != 0`,
    `swap > 0`, `buff_ap`/`buff_mp`/`buff_power > 0`, or `invis_duration`
    when the invisbuilder chain has priced it onto the row); the
    representative is the highest priced damage, ties to the lowest spell
    id. Classes with no candidate reserve nothing.
    """
    def _is_utility(r):
        return bool(r.get("utility")
                    or float(r.get("teleport_kind") or 0.0) != 0.0
                    or float(r.get("swap") or 0.0) > 0
                    or float(r.get("buff_ap") or 0.0) > 0
                    or float(r.get("buff_mp") or 0.0) > 0
                    or float(r.get("buff_power") or 0.0) > 0
                    or float(r.get("invis_duration") or 0.0) != 0.0)

    cands = [r for r in rows if _is_utility(r)]
    if not cands:
        return None
    return min(cands, key=lambda r: (-float(r.get("damage") or 0.0),
                                     int(r.get("id") or 0)))


def pick_loadout(rows: List[Dict[str, Any]], slots: int = 4,
                 rng: Optional[np.random.Generator] = None,
                 level: int = 60, regime: Any = None) -> List[Dict[str, Any]]:
    """A character build: one focused element usually, two sometimes, three rarely.

    Real builds put their stats into one or two elements, so the loadout is not
    spread across every element. The focused spells carry the character's
    elemental stat; a secondary element is weaker; off-element spells are kept
    only when the class has nothing better (or as the heal/utility slot).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    damage = [r for r in rows if not r["ally"] and r["damage"] > 0]
    heals = [r for r in rows if r["ally"] and r["heal"] > 0]
    heals.sort(key=lambda r: (r["heal"] / max(r["ap"], 1.0)), reverse=True)
    by_element: Dict[int, List[Dict[str, Any]]] = {}
    for row in damage:
        by_element.setdefault(int(row["element"]), []).append(row)
    for element, group in by_element.items():
        group.sort(key=lambda r: (r["damage"] / max(r["ap"], 1.0)), reverse=True)
    elements = sorted(by_element)
    if not elements:
        return [{"ap": 6.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
                 "heal": 0.0, "element": 0, "ally": False} for _ in range(slots)]

    draw = float(rng.random())
    focus_count = 1 if draw < 0.70 else 2 if draw < 0.95 else 3
    focus_count = min(focus_count, len(elements))
    primary = int(rng.choice(elements))
    focus = [primary]
    others = [e for e in elements if e != primary]
    if focus_count > 1 and others:
        extra = rng.choice(others, size=min(focus_count - 1, len(others)),
                           replace=False)
        focus.extend(int(e) for e in np.atleast_1d(extra))

    # Regime: the fold is the declared fixed element1500 on every sampled
    # element (no uniform draw for the magnitude; the legacy secondary
    # fraction draw below is still consumed so the regime RNG stream
    # keeps BD's draw order). Legacy: the level-scaled draw.
    resolved = _resolve_regime(regime)
    primary_stat = (float(resolved["element"]) if resolved is not None
                    else 30.0 + float(rng.uniform(2.5, 4.5)) * level)
    stats = {primary: primary_stat}
    for element in focus[1:]:
        _frac = float(rng.uniform(0.25, 0.50))
        stats[element] = (primary_stat if resolved is not None
                          else primary_stat * _frac)
    # Regime mode: raw damage + stat tags (fold rides the power channel,
    # composing once); legacy mode: the scalar bake, bit-identical.
    _apply_stat = _raw_tagged if resolved is not None else _boosted

    damage_slots = slots - (1 if heals else 0)
    picked: List[Dict[str, Any]] = []
    picked_ids = set()
    secondary_slots = len(focus) - 1
    primary_slots = max(1, damage_slots - secondary_slots)
    for element in focus:
        take = primary_slots if element == primary else 1
        for row in by_element.get(element, [])[:take]:
            key = row.get("id") or id(row)
            if key in picked_ids:
                continue
            picked_ids.add(key)
            picked.append(_apply_stat(row, stats[element]))

    # A class with only one spell in its focused element still needs a full
    # bar. Fill from the same element first, then from the other elements at
    # their unh boosted damage.
    fill_order = [e for e in focus] + [e for e in elements if e not in focus]
    for element in fill_order:
        for row in by_element.get(element, []):
            if len(picked) >= damage_slots:
                break
            key = row.get("id") or id(row)
            if key in picked_ids:
                continue
            picked_ids.add(key)
            picked.append(_apply_stat(row, stats.get(element, 0.0)))
        if len(picked) >= damage_slots:
            break

    if heals:
        picked = picked[:slots - 1] + [heals[0]]

    # Summon retention (w49-summonretain, regime/default packs only;
    # legacy `regime=None` consumes no draws and stays bit-identical):
    # mirror kitpins' kill>heal>summon priority on this builder's slots.
    # The representative (`_summon_representative`) replaces the single
    # lowest-damage picked slot that is neither a kill row nor the heal
    # slot; if every damage slot is a kill row it replaces the
    # lowest-damage non-heal slot; a representative already picked (a
    # summon spell that also deals damage, picked by element above) frees
    # the slot and nothing is replaced. Slot count is invariant -- the
    # replacement is in place -- and archetype identity survives: the
    # focused-element picks keep every slot except that one victim.
    if resolved is not None:
        rep = _summon_representative(rows)
        if rep is not None and picked:
            rep_key = rep.get("id") or id(rep)
            picked_keys = {e.get("id") or id(e) for e in picked}
            if rep_key not in picked_keys:
                def _is_heal(entry):
                    return bool(entry.get("ally")
                                and float(entry.get("heal") or 0.0) > 0)
                pool = [i for i, e in enumerate(picked)
                        if not e.get("kill") and not _is_heal(e)]
                if not pool:
                    pool = [i for i, e in enumerate(picked)
                            if not _is_heal(e)]
                if pool:
                    victim = min(
                        pool,
                        key=lambda i: (float(picked[i].get("damage") or 0.0), i))
                    picked[victim] = _apply_stat(
                        rep, stats.get(int(rep.get("element") or 0), 0.0))

    # Utility retention (w49-utilityretain, regime/default packs only;
    # legacy `regime=None` stays bit-identical): mirror `player_kit_pins`'
    # utility pin -- last in kill>heal>summon>weapon>powerbuff>utility
    # order (BD carries no weapon/power pins, so kill/heal/summon slots
    # are the protected set here). The representative
    # (`_utility_representative`) replaces the single lowest-damage picked
    # slot that is neither a kill row, the heal slot, nor a retained
    # summon; established pins are never eaten (no fallback pool), and a
    # representative already picked -- by element, or as the summon
    # replacement, or as a power-buff row -- frees the slot.
    if resolved is not None:
        rep = _utility_representative(rows)
        if rep is not None and picked:
            rep_key = rep.get("id") or id(rep)
            picked_keys = {e.get("id") or id(e) for e in picked}
            if rep_key not in picked_keys:
                def _is_heal(entry):
                    return bool(entry.get("ally")
                                and float(entry.get("heal") or 0.0) > 0)
                pool = [i for i, e in enumerate(picked)
                        if not e.get("kill") and not _is_heal(e)
                        and not e.get("summon_ids")
                        and not e.get("creates_double")]
                if pool:
                    victim = min(
                        pool,
                        key=lambda i: (float(picked[i].get("damage") or 0.0), i))
                    picked[victim] = _apply_stat(
                        rep, stats.get(int(rep.get("element") or 0), 0.0))
    while len(picked) < slots:
        picked.append({"ap": 6.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
                       "heal": 0.0, "element": 0, "ally": False})
    return picked[:slots]


def enemy_loadout(level: int, slots: int = 4) -> List[Dict[str, Any]]:
    """A named abstraction: melee / ranged / heavy / long, scaled by level."""
    return [
        {"ap": 3.0, "rmin": 1.0, "rmax": 1.0, "damage": 5.0 + 0.5 * level,
         "heal": 0.0, "element": 0, "ally": False},
        {"ap": 3.0, "rmin": 2.0, "rmax": 5.0, "damage": 4.0 + 0.35 * level,
         "heal": 0.0, "element": 0, "ally": False},
        {"ap": 4.0, "rmin": 1.0, "rmax": 2.0, "damage": 8.0 + 0.75 * level,
         "heal": 0.0, "element": 0, "ally": False},
        {"ap": 5.0, "rmin": 3.0, "rmax": 6.0, "damage": 6.0 + 0.6 * level,
         "heal": 0.0, "element": 0, "ally": False},
    ][:slots]


def player_stats(level: int, regime: Any = None) -> Dict[str, Any]:
    """The one place a character's numbers are defined, shared by the corpus and the planner.

    The generator used to write these as inline expressions; a pre-fight plan that wanted the same
    character had to duplicate them, and two copies of a stat table is how a planner starts disagreeing
    with the thing it plans for. `res` stays out: no client table gives a player's per-element
    resistance, so the corpus randomises it and the planner refuses to invent it.

    `regime=None` is that legacy sheet exactly. `regime="default"` (or a
    partial mapping merged over DEFAULT_REGIME) returns the w42 declared
    sheet instead: vitality4500 as hp at any level, AP12/MP6 caps, power150,
    res35 (declared, so it may be carried here -- the legacy refusal above is
    about inventing it), the primary `element` fold value, and every carried
    field in CARRIED_SPEC_KEYS.
    """
    resolved = _resolve_regime(regime)
    if resolved is not None:
        out: Dict[str, Any] = {
            "hp": float(resolved["hp"]),
            "ap_max": float(resolved["ap_max"]),
            "mp_max": float(resolved["mp_max"]),
            "power": float(resolved["power"]),
            "level": float(level),
            "res": float(resolved["res"]),
            "element": float(resolved["element"]),
        }
        for key in CARRIED_SPEC_KEYS:
            out[key] = float(resolved[key])
        return out
    hp = 60.0 + 12.0 * level
    return {
        "hp": hp,
        "ap_max": min(12.0, 6.0 + level // 8),
        "mp_max": min(6.0, 3.0 + level // 20),
        "power": 10.0 + 1.0 * level,
        "level": float(level),
    }


def _self_damage_elem_vec(row: Dict[str, Any]) -> Optional[np.ndarray]:
    """Row `self_damage_elem` as a length-5 vector, or None to leave zeros.

    No current corpus row source types it (official rows price none;
    Touch slots drop the 1017 exec subtree `live_adapter` prices as a
    scalar element index), so this is the future-priced path: a
    length-5 row vector copies verbatim in env element order (like
    `damage_elem`); a scalar rides the live-adapter convention and
    carries the row's `self_damage` amount at its element index --
    the per-element AMOUNTS contract `generate_encounters` staging
    expands to (vector sums to `spell_self_damage`), and the form
    the env worker consumes. An idx-only row types no amount, so
    the slot reads 0.0.
    """
    vec = row.get("self_damage_elem")
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 0:
        out = np.zeros((5,), dtype=np.float32)
        if 0 <= int(arr) < 5:
            out[int(arr)] = float(row.get("self_damage") or 0.0)
        return out
    if arr.size != 5:
        raise ValueError(f"self_damage_elem must be scalar or length 5, "
                         f"got shape {arr.shape}")
    return arr.reshape(5)


def _fill_ally(b: int, a: int, level: int,
               by_level: Dict[int, List[Tuple[str, List[Dict[str, Any]]]]],
               slots: int, rng: np.random.Generator,
               tables: Dict[str, np.ndarray], spec: Dict[str, np.ndarray],
               stats: Dict[str, Any], meta_classes: List[str],
               party_classes: np.ndarray, regime: Any = None,
               mech_tables: bool = False) -> None:
    classes = by_level[level]
    cls_name, rows = classes[int(rng.integers(len(classes)))]
    if a == 0:
        meta_classes.append(cls_name)
    else:
        party_classes[b, a] = cls_name
    loadout = pick_loadout(rows, slots, rng, level, regime=regime)
    for s, row in enumerate(loadout):
        tables["spell_ap"][b, a, s] = row["ap"]
        tables["spell_rmin"][b, a, s] = row["rmin"]
        tables["spell_rmax"][b, a, s] = row["rmax"]
        tables["spell_damage"][b, a, s] = row["damage"]
        tables["spell_heal"][b, a, s] = row["heal"]
        tables["spell_element"][b, a, s] = row["element"]
        tables["spell_ally"][b, a, s] = row["ally"]
        for key in ("kill", "push", "ap_delta", "mp_delta", "duration",
                    "triggered_start_of_turn", "triggered_end_of_turn",
                    "state_add", "state_remove", "state_duration"):
            value = float(row.get(key, 0.0))
            tables["spell_" + key][b, a, s] = value
            if key not in ("duration", "state_duration") and value:
                stats["player_slots_with_a_forced_effect"] = \
                    stats.get("player_slots_with_a_forced_effect", 0) + 1
        # Official rows price no shield (0.0 via columns_from_record); the
        # write is explicit so a future player shield row lands instead of
        # silently dropping, exactly like the enemy loop below.
        tables["spell_shield"][b, a, s] = float(row.get("shield_points", 0.0))
        # Effect-776 erosion bonus off the row when typed (official
        # prose rows: `columns_from_record` prices "N% Erosion" lines);
        # written like shield so a future player 776 row lands instead
        # of silently dropping. 0.0 = arms nothing (env base 10% only).
        tables["spell_erosion_pct"][b, a, s] = float(row.get("erosion_pct", 0.0))
        tables["spell_erosion_duration"][b, a, s] = float(
            row.get("erosion_duration", 0.0))
        # Eroded-HP damage (1092-1096) + shield splash (2850/2851),
        # written like erosion so a typed row lands instead of
        # silently dropping. 0.0 pays nothing (env gates on > 0).
        tables["spell_eroded_pct"][b, a, s] = float(row.get("eroded_pct", 0.0))
        tables["spell_eroded_elem"][b, a, s] = float(row.get("eroded_elem", 0.0))
        tables["spell_splash_pct"][b, a, s] = float(row.get("splash_pct", 0.0))
        # w49-killgate kill-mask gate columns off the row
        # (`columns_from_record`: decoded mask, or the legacy permit
        # `kill_enemy = kill` on official prose with no mask to decode);
        # written like erosion so a typed row lands instead of silently
        # dropping -- the env gate never opens on their absence.
        for _ci, _cid in enumerate(
                (row.get("kill_creatures") or [])[:KILL_CREATURE_SLOTS]):
            tables["spell_kill_creatures"][b, a, s, _ci] = float(_cid)
        tables["spell_kill_enemy"][b, a, s] = float(row.get(
            "kill_enemy", 1.0 if row.get("kill") else 0.0))
        tables["spell_kill_summoner"][b, a, s] = float(
            row.get("kill_summoner", 0.0))
        # AP/MP parry deltas off the row when typed (official prose
        # rows price none -- `columns_from_record` reads 0 there);
        # written like erosion so a future player parry row lands
        # instead of silently dropping. 0.0 arms nothing.
        tables["spell_parry_ap"][b, a, s] = float(row.get("parry_ap", 0.0))
        tables["spell_parry_mp"][b, a, s] = float(row.get("parry_mp", 0.0))
        tables["spell_parry_duration"][b, a, s] = float(
            row.get("parry_duration", 0.0))
        tables["spell_parry_trigger_mask"][b, a, s] = float(
            row.get("parry_trigger_mask", 0.0))
        # Summon columns (w49-summonretain, regime packs only -- legacy
        # regime=None packs read the registered zeros bit for bit, like
        # the enemy Touch loop's writes below): priced here, not in
        # `slot()`, because the caster level that decides the summoned
        # species' grade is this loop's `level`. Rows type joined species
        # ids (`summon_ids`); double-only rows (`creates_double`, no
        # species priced) write zeros and stay retention-only casts.
        if regime is not None and row.get("summon_ids"):
            _bodies, _hp_each, _dmg_each = _bd_summon_line(
                row.get("summon_ids") or [], int(level))
            for _skey, _sval in (
                    ("spell_summon_bodies", _bodies),
                    ("spell_summon_hp", _hp_each),
                    ("spell_summon_damage", _dmg_each)):
                if _skey in tables:
                    tables[_skey][b, a, s] = float(_sval)
            if _bodies:
                stats["player_slots_with_a_summon"] = (
                    stats.get("player_slots_with_a_summon", 0) + 1)
                stats["player_summon_bodies"] = (
                    stats.get("player_summon_bodies", 0) + _bodies)

        for key in ("damage_elem", "triggered_start_of_turn_elem",
                    "triggered_end_of_turn_elem", "buff_resist",
                    "mult_dealt", "mult_received"):
            vec = row.get(key)
            if vec is not None:
                tables["spell_" + key][b, a, s] = vec
        # Shipped cast limits, joined onto the class row at load time
        # (`_official_level_limits`); a row from any other builder reads 0
        # = unlimited.
        for key in ("max_cast_turn", "max_cast_target", "max_cast_fight",
                    "initial_cooldown", "global_cooldown",
                    "min_cast_interval"):
            tables["spell_" + key][b, a, s] = float(row.get(key, 0.0))
        # w35/w36 physics columns, priced off the row when its source
        # types them (official rows: zeros and `cooldown_set` -1.0 from
        # `columns_from_record`), env defaults otherwise.
        for key in PHYSICS_KEYS:
            tables["spell_" + key][b, a, s] = float(
                row.get(key, PHYSICS_DEFAULTS.get(key, 0.0)))
        # w49 wave2 physics columns off the row when typed (official
        # rows: buff/range/telezone/grid values from
        # `columns_from_record`, `range_can_boost` untagged -> 1.0),
        # env defaults otherwise.
        for key in WAVE2_PHYSICS_KEYS:
            tables["spell_" + key][b, a, s] = float(
                row.get(key, WAVE2_PHYSICS_DEFAULTS.get(key, 0.0)))
        # Best-element / routed-heal components + trigger-rule columns
        # (mech-gated, like the live staging): official rows carry them
        # from the graph joins in `load_class_loadouts`; a row from any
        # other builder reads the live staging defaults (0.0).
        if mech_tables:
            for key in BESTELEM_HEAL_KEYS + TRIGGER_KEYS:
                tables["spell_" + key][b, a, s] = float(row.get(key, 0.0))
        vec = _self_damage_elem_vec(row)
        if vec is not None:
            tables["spell_self_damage_elem"][b, a, s] = vec

    # `pstats`, not `stats`: this name shadowed the counters dict the caller passes in, so
    # the first truncated kit in the run raised KeyError and the meta's `source_stats`
    # described only the last board. The generator could not run at all until it moved.
    pstats = player_stats(level, regime=regime)
    player_hp = pstats["hp"]
    spec["hp"][b, a] = player_hp
    spec["max_hp"][b, a] = player_hp
    spec["ap_max"][b, a] = pstats["ap_max"]
    spec["mp_max"][b, a] = pstats["mp_max"]
    if regime is not None:
        # Regime (w49-foldfix contract unification): damage stays raw and
        # the fold rides the per-element power channel exactly once --
        # sampled subset = elements whose picked rows carry a positive
        # `_elem_stat` tag from `pick_loadout`. The pre-unification path
        # baked x16 into scalar damage here AND paid env power x2.5
        # (x40 double-composition); legacy packs below keep that bake.
        _subset = {int(row.get("element") or 0) for row in loadout
                   if float(row.get("_elem_stat") or 0.0) > 0.0}
        spec["power"][b, a] = folded_power_row(regime, _subset)
    else:
        # Scalar on purpose, including on the Touch path: `pick_loadout`
        # already folded the build's per-element stats into spell damage
        # (`_boosted`), so a per-element spec vector here would scale the
        # focused spells twice. The env's scalar picker applies this one
        # number to every element, heal and tick slot alike, which is
        # exactly the pre-vector arithmetic.
        spec["power"][b, a] = pstats["power"]
    if regime is not None:
        # Declared resists35%: fixed on every element, no rng draw (the
        # draw's absence shifts later draws in regime corpora only --
        # legacy builds keep the exact legacy draw sequence below).
        spec["res"][b, a] = float(pstats["res"])
        # Carried-only regime fields (see DEFAULT_REGIME): present in
        # the spec so no downstream write drops them; nothing here
        # consumes them yet.
        for key in CARRIED_SPEC_KEYS:
            spec[key][b, a] = float(pstats[key])
    else:
        spec["res"][b, a] = rng.integers(0, 20, size=5)
    # Scalar scratch (converted to pairwise at the end of `build`).
    spec["dist"][b, a] = rng.integers(1, 9)
    # Player initiative: no strength stat exists on this build (the focused
    # element stat is folded into spell damage, not carried as strength), so
    # the same documented unverified fallback as live_adapter applies:
    # 4 x level (the one harvested player sample is initiative 107 ==
    # strength 107 at level 25, where 4 x level = 100).
    spec["initiative"][b, a] = 4.0 * float(level)
    spec["alive"][b, a] = True
    spec["level"][b, a] = level


def _spawn_zone_mask(zone: Any, nb_cells: int) -> Optional[np.ndarray]:
    """Normalise one deployment zone to a bool ``[nb_cells]`` mask or None.

    Accepted forms: a bool mask (or bool sequence) of length ``nb_cells``, or
    an iterable of cell ids. ``None`` and empty zones normalise to ``None``,
    which is what keeps a board without zone data on the legacy uniform draw.
    """
    if zone is None:
        return None
    if isinstance(zone, (set, frozenset)):
        zone = sorted(int(c) for c in zone)
    arr = np.asarray(zone)
    if arr.dtype == bool:
        mask = arr.ravel().astype(bool)
        if mask.size != int(nb_cells):
            raise ValueError("spawn zone mask has %d cells, expected %d"
                             % (mask.size, int(nb_cells)))
        return mask if bool(mask.any()) else None
    cells = arr.ravel()
    if cells.size == 0:
        return None
    ids = cells.astype(np.int64)
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= int(nb_cells)):
        raise ValueError("spawn zone cell outside [0, %d)" % int(nb_cells))
    mask = np.zeros(int(nb_cells), dtype=bool)
    mask[ids] = True
    return mask


def _resolve_spawn_zones(spawn_mask: Any, arena_id: int,
                         arena: Any) -> Tuple[Optional[np.ndarray],
                                              Optional[np.ndarray]]:
    """``(player_zone, enemy_zone)`` bool masks for one arena, or Nones.

    ``spawn_mask`` is either a mapping ``arena_id -> zone(s)`` or one zone
    applied to every arena. A per-arena value is a single zone for both
    teams, ``(player_zone, enemy_zone)``, a ``[2, nb_cells]`` bool array, or
    a mapping keyed by ``0``/``1``, ``"team1"``/``"team2"`` or
    ``"player"``/``"enemy"``. Entries may be None (that team falls back).
    """
    if spawn_mask is None:
        return (None, None)
    nb_cells = int(np.asarray(arena.walkable).size)
    value: Any = None
    if isinstance(spawn_mask, Mapping):
        if int(arena_id) in spawn_mask:
            value = spawn_mask[int(arena_id)]
        elif str(int(arena_id)) in spawn_mask:
            value = spawn_mask[str(int(arena_id))]
    else:
        value = spawn_mask
    if value is None:
        return (None, None)
    if isinstance(value, Mapping):
        def _pick(*keys: Any) -> Any:
            for key in keys:
                if key in value:
                    return value[key]
            return None

        return (_spawn_zone_mask(_pick(0, "team1", "player"), nb_cells),
                _spawn_zone_mask(_pick(1, "team2", "enemy"), nb_cells))
    if isinstance(value, np.ndarray) and value.ndim == 2 and value.shape[0] == 2:
        return (_spawn_zone_mask(value[0], nb_cells),
                _spawn_zone_mask(value[1], nb_cells))
    if (isinstance(value, (tuple, list)) and len(value) == 2 and all(
            e is None or isinstance(e, (np.ndarray, list, tuple, set, frozenset))
            for e in value)):
        return (_spawn_zone_mask(value[0], nb_cells),
                _spawn_zone_mask(value[1], nb_cells))
    mask = _spawn_zone_mask(value, nb_cells)
    return (mask, mask)


def build(samples: int, seed: int, max_enemies: int = 4,
          level_min: int = 1, level_max: int = 60,
          allies: int = 1, enemies: int = 4, slots: int = 4,
          boss_prob: float = 0.15,
          group_weights: Tuple[float, ...] = (0.25, 0.35, 0.25, 0.15),
          enemy_level_bonus: int = 4, enemy_level_low: int = -1, touch=None,
          stats: Optional[Dict[str, Any]] = None,
          grid: bool = False, regime: Any = None,
          boss_shuffle: bool = False,
          spawn_mask: Any = None,
          mech_tables: bool = False) -> Dict[str, np.ndarray]:
    """Build one pack. ``spawn_mask`` (grid mode only, default None) is the
    deployment-zone seam: per-arena fight-start placement zones (see
    ``_resolve_spawn_zones`` for the accepted shapes). ``None`` -- and any
    arena/team a mask does not cover -- keeps the legacy uniform
    main-component draw, so packs built without zone data are bit-identical.
    No shipped placement-zone table exists yet (``spawn_pools.jsonl`` is
    per-subarea monster pools; ``class_MapPositions.json`` carries no
    placement cells), so this wires the seam only and invents no zones.

    ``mech_tables`` (default False) is the live_adapter gate for the
    four best-element/routed-heal tables: off, none of them registers
    and the pack is bit-identical to legacy; on, both write loops carry
    the row components at `[B, N, S]`.
    """
    resolved_regime = _resolve_regime(regime)
    rng = np.random.default_rng(seed)
    stats = stats if stats is not None else {}
    stats.update({"source": "dofus touch client data tables" if touch else
                  "data/cache (community database + invented enemy loadouts)",
                  "clamped_low_hp": 0, "truncated_kits": 0, "real_kit_slots": 0,
                  "invented_slots": 0})
    if resolved_regime is not None:
        stats["player_regime"] = "default"
    if boss_shuffle:
        stats["boss_shuffle"] = True
    if mech_tables:
        stats["mech_tables"] = True
    monsters = touch.monster_rows() if touch is not None else json.loads(
        MONSTERS_PATH.read_text(encoding="utf-8"))
    monsters = [m for m in monsters if m.get("grades")]
    if touch is not None:
        # Some species have no kit, or only summons, heals and repositioning buffs. Keeping
        # them would teach the policy enemies that cannot threaten the player, and hide how
        # many were dropped -- so the pool needs at least one damaging line, and it is counted.
        kept = [m for m in monsters
                if any(r["damage"] for r in touch.kit(int(m["id"]), slots, 1))]
        stats["monsters_used"] = len(kept)
        stats["monsters_dropped_no_priced_spell"] = len(monsters) - len(kept)
        monsters = kept
    payload = json.loads(SPELLS_PATH.read_text(encoding="utf-8"))
    OFFICIAL_LIMIT_JOIN.update({"exact": 0, "nearest": 0, "unmatched": 0})
    by_level = {lvl: load_class_loadouts(lvl, payload)
                for lvl in range(level_min, level_max + 1)}
    stats["official_limit_join"] = dict(OFFICIAL_LIMIT_JOIN)
    by_level = {lvl: rows for lvl, rows in by_level.items() if rows}
    if not by_level:
        raise SystemExit("no class spells for the requested level range")
    levels = sorted(by_level)

    # Index every real grade by its level. Picking the "nearest" grade of a
    # chosen monster was not enough: a species whose first grade is level 90
    # became a level-2 enemy, which made the dataset nonsense (28k HP duels).
    by_grade_level: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    boss_by_grade_level: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for monster in monsters:
        bucket = boss_by_grade_level if monster.get("is_boss") else by_grade_level
        for grade in monster["grades"]:
            bucket.setdefault(int(grade.get("level") or 0), []).append(
                (monster, grade))
    grade_levels = sorted(by_grade_level)
    boss_grade_levels = sorted(boss_by_grade_level)
    # Real bosses are not "a taller random monster near your level": a species is met in a
    # specific dungeon that recommends a specific level. Use that pairing when it is known.
    boss_by_dungeon_level: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    if touch is not None:
        for dungeon_level, species_ids in touch.boss_levels().items():
            for species_id in species_ids:
                monster = next((m for m in monsters if int(m["id"]) == species_id), None)
                if monster:
                    grade = min(monster["grades"], key=lambda g: abs(
                        int(g.get("level") or 0) - dungeon_level) or 0)
                    boss_by_dungeon_level.setdefault(int(dungeon_level), []).append(
                        (monster, grade))
    stats["dungeon_levels_with_bosses"] = len(boss_by_dungeon_level)

    n = allies + enemies
    table_keys = ("spell_ap", "spell_rmin", "spell_rmax", "spell_damage",
                  "spell_heal", "spell_element", "spell_ally",
                  "spell_kill", "spell_kill_enemy", "spell_kill_summoner",
                  "spell_push", "spell_ap_delta", "spell_mp_delta",
                  "spell_duration", "spell_summon_bodies", "spell_summon_hp",
                  "spell_summon_damage", "spell_triggered_start_of_turn",
                  "spell_triggered_end_of_turn", "spell_state_add",
                  "spell_state_remove", "spell_state_duration", "spell_shield",
                  "spell_erosion_pct", "spell_erosion_duration",
                  "spell_eroded_pct", "spell_eroded_elem", "spell_splash_pct",
                  "spell_parry_ap", "spell_parry_mp", "spell_parry_duration",
                  "spell_parry_trigger_mask",
                  "spell_max_cast_turn", "spell_max_cast_target",
                  "spell_max_cast_fight", "spell_initial_cooldown",
                  "spell_global_cooldown", "spell_min_cast_interval")
    tables = {k: np.zeros((samples, n, slots), dtype=np.float32)
              for k in table_keys}
    tables["spell_element"] = np.zeros((samples, n, slots), dtype=np.int32)
    tables["spell_ally"] = np.zeros((samples, n, slots), dtype=bool)
    # The mechanic columns. The player's rows stay zero for now: the class-spell database describes
    # those effects in prose and the encoder that would type them has not been wired into this
    # generator, so a player spell that dispels is still invisible here -- recorded rather than
    # silently assumed, because an absent column and a zero column mean the same thing to the
    # environment and only one of them is true. The triggered/state columns below are registered
        # the same way (`row.get(key, 0)` at every write loop): neither source row builder emits
        # them yet -- `columns_from_record` types no TB/TE/state, `touch.kit` drops duration!=0
        # effects -- so they read zero until those builders do, instead of being absent.
        # `spell_shield` is registered the same way and written from each row's
        # `shield_points` key: `touch.kit` prices it (flat/%HP/%level at grade
        # ctx), official-class rows carry 0.0 from `columns_from_record`.
        # the same way (`row.get(key, 0)` at every write loop): `columns_from_record` types no
        # TB/TE/state, so official rows read zero there, while Touch rows carry the tick scalars
        # (and vectors below) from `touch_source.slot`.
    # the same way (`row.get(key, 0)` at every write loop): neither source row builder emits
    # them yet -- `columns_from_record` types no TB/TE/state, `touch.kit` drops duration!=0
    # effects -- so they read zero until those builders do, instead of being absent.
    # `spell_shield` is registered the same way and written from each row's
    # `shield_points` key: `touch.kit` prices it (flat/%HP/%level at grade
    # ctx), official-class rows carry 0.0 from `columns_from_record`.
    for key in ("spell_kill", "spell_kill_enemy", "spell_kill_summoner",
                "spell_push", "spell_ap_delta", "spell_mp_delta",
                "spell_duration", "spell_summon_bodies", "spell_summon_hp",
                "spell_summon_damage", "spell_triggered_start_of_turn",
                "spell_triggered_end_of_turn", "spell_state_add",
                "spell_state_remove", "spell_state_duration", "spell_shield",
                "spell_erosion_pct", "spell_erosion_duration",
                "spell_eroded_pct", "spell_eroded_elem", "spell_splash_pct",
                "spell_parry_ap", "spell_parry_mp", "spell_parry_duration",
                "spell_parry_trigger_mask",
                "spell_max_cast_turn", "spell_max_cast_target",
                "spell_max_cast_fight", "spell_initial_cooldown",
                "spell_global_cooldown", "spell_min_cast_interval"):
        tables[key] = np.zeros((samples, n, slots), dtype=np.float32)
    # w35/w36 physics columns, registered like `spell_shield` above:
    # additive keys only (no RNG draws, no legacy array touched -- the
    # mech-emission precedent in this builder is already unconditional,
    # and `live_adapter`'s `mech_tables` gate has no counterpart here),
    # written per row in both loops below at env defaults
    # (`cooldown_set` -1.0 = unset) where the source types nothing.
    for key in PHYSICS_KEYS:
        tables["spell_" + key] = np.full(
            (samples, n, slots), PHYSICS_DEFAULTS.get(key, 0.0),
            dtype=np.float32)
    # w49 wave2 physics columns, registered the same way (additive keys,
    # env defaults where untyped -- `range_can_boost` 1.0 = boostable).
    # `buff_resist` is the per-element vector sibling; `buff_active` is
    # all-zero by contract (no per-target already-buffed state at
    # row-build, exactly as the live adapter emits it). The mult vectors
    # (`spell_mult_{dealt,received}` [B,N,S,5]) register beside
    # `spell_buff_resist` below; their duration pair rides the scalar
    # WAVE2 list above (live_adapter `MECH_TABLE_ROW_KEYS` shapes).
    for key in WAVE2_PHYSICS_KEYS:
        tables["spell_" + key] = np.full(
            (samples, n, slots), WAVE2_PHYSICS_DEFAULTS.get(key, 0.0),
            dtype=np.float32)
    tables["spell_buff_resist"] = np.zeros(
        (samples, n, slots, 5), dtype=np.float32)
    # Damage-multiplier vectors (2800s, w49-multbd): [B,N,S,5] per side in
    # `mechanics.MULT_CHANNELS` order, the `spell_buff_resist` sibling
    # shape `live_adapter` stages for `env.MULT_TABLES`. Zeros price
    # nothing (official prose rows carry honest zeros from
    # `columns_from_record`); Touch rows land their priced vectors here.
    tables["spell_mult_dealt"] = np.zeros(
        (samples, n, slots, 5), dtype=np.float32)
    tables["spell_mult_received"] = np.zeros(
        (samples, n, slots, 5), dtype=np.float32)
    tables["spell_buff_active"] = np.zeros(
        (samples, n, slots, n), dtype=np.float32)
    tables["spell_self_damage_elem"] = np.zeros(
        (samples, n, slots, 5), dtype=np.float32)
    # w49-killgate kill-gate F-id vector ([B, N, S, 8], 0-padded),
    # registered like the scalars above; both write loops below fill it
    # from each row's `kill_creatures` (env.KILL_GATE_TABLES consumer).
    tables["spell_kill_creatures"] = np.zeros(
        (samples, n, slots, KILL_CREATURE_SLOTS), dtype=np.float32)
    # Best-element / routed-heal tables (w49-bestelembd) and the
    # trigger-rule tables (788/293, w51-emitcomplete): registered
    # ONLY under `mech_tables=True` -- the live_adapter gate -- so the
    # legacy build carries none of the nine keys and its hash is
    # untouched. Scalar `[B, N, S]` float32 like every other spell
    # table here; `heal_elem` is the scalar env element code.
    if mech_tables:
        for key in BESTELEM_HEAL_KEYS + TRIGGER_KEYS:
            tables["spell_" + key] = np.zeros(
                (samples, n, slots), dtype=np.float32)

    spec = {
        "hp": np.zeros((samples, n), dtype=np.float32),
        "max_hp": np.zeros((samples, n), dtype=np.float32),
        "ap_max": np.zeros((samples, n), dtype=np.float32),
        "mp_max": np.zeros((samples, n), dtype=np.float32),
        # Regime packs carry per-element power [B, N, 5] (w49-foldfix);
        # legacy packs keep the scalar [B, N] allocation bit for bit.
        # Enemy scalar writes below broadcast across the vec rows.
        "power": (np.zeros((samples, n, 5), dtype=np.float32)
                  if resolved_regime is not None
                  else np.zeros((samples, n), dtype=np.float32)),
        "res": np.zeros((samples, n, 5), dtype=np.float32),
        # Scalar scratch during the draw loop below (the enemy draw reads the
        # player's slot): converted to the pairwise [B, N, N] matrix the env
        # consumes once every sample is drawn -- see the end of `build`.
        "dist": np.zeros((samples, n), dtype=np.float32),
        "initiative": np.zeros((samples, n), dtype=np.float32),
        "alive": np.zeros((samples, n), dtype=bool),
        "first_team": np.zeros((samples,), dtype=np.int32),
        "level": np.zeros((samples, n), dtype=np.float32),
        "monster_id": np.zeros((samples, n), dtype=np.int32),
        "boss": np.zeros((samples, n), dtype=bool),
        "group": np.zeros((samples,), dtype=np.int32),
    }
    # Carried regime fields: registered only in regime mode, exactly like
    # the grid keys below, so a legacy build() keeps its pre-w42 key set
    # bit for bit. Player slots read DEFAULT_REGIME; enemy slots keep
    # their grade's real wisdom/pa_dodge/pm_dodge (written in the enemy
    # loop) and 0.0 on the player-only fields.
    if resolved_regime is not None:
        for key in CARRIED_SPEC_KEYS:
            spec[key] = np.zeros((samples, n), dtype=np.float32)
    meta_classes: List[str] = []
    # Only ever written into the file when a party exists: an `allies=1` corpus must come out with
    # the same key set it had before, or the parity check is a different file, not the same boards.
    party_classes = np.zeros((samples, max(allies, 1)), dtype="<U24")
    if allies > 1:
        party_classes[:, 0] = ""
    # (monster_id, grade) -> raw Touch grade fields the monster_rows
    # translation drops (agility/tackleBlock/tackleEvade), filled on
    # first use per grade.
    raw_grade_cache: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}

    for b in range(samples):
        level = int(levels[int(rng.integers(len(levels)))])
        for a in range(allies):
            # Ally 0 is the character every published number describes. The rest of the party is
            # drawn with the same calls, in the same order, per actor -- so with `allies=1` the
            # board consumes exactly the random numbers it used to and every existing corpus stays
            # bit-for-bit reproducible. That is the parity gate, not a nicety: a generator that
            # quietly re-rolls the solo boards invalidates every paired delta measured on them.
            _fill_ally(b, a, level, by_level, slots, rng, tables, spec, stats,
                       meta_classes, party_classes, regime=resolved_regime,
                       mech_tables=mech_tables)

        # Most live encounters are the tutorial's one leader or a small group.
        # The old 50/30/15/5 mix made half the data a 1v1 the trained policy
        # almost always won; this mix spends more rows on the groups that are
        # actually hard, and a boss is a boss plus at most one add.
        # The enemy bar has to describe a fight a party can be in: at 4 allies a fixed 1-4 group
        # mix would be 4 actors against 1-4 monsters with nothing to coordinate about, so the
        # weights renormalise over the group sizes this configuration can actually hold. With
        # `enemies == max_enemies` this is the identical draw set as today, which is what keeps the
        # solo corpora reproducible.
        sizes = np.arange(1, min(max_enemies, enemies) + 1)
        weights = np.asarray(group_weights, dtype=float)[:sizes.size]
        weights = weights / weights.sum()
        group = int(rng.choice(sizes, p=weights))
        can_boss = bool(boss_grade_levels or boss_by_dungeon_level)
        boss_slot = allies if (can_boss and rng.random() < boss_prob) else -1
        if boss_slot >= 0 and boss_shuffle:
            # w43: a boss pinned to the first enemy slot teaches
            # boss==slot1. Draw the slot uniformly over the enemy bar
            # this configuration can hold (`sizes` above); the spec
            # boss flag follows the drawn slot in the loop below. This
            # draw exists only on the shuffle path, so with the flag
            # off the RNG stream -- and every legacy pack -- is
            # bit-identical to before.
            boss_slot = allies + int(rng.integers(int(sizes.size)))
        if boss_slot >= 0:
            group = min(group, 2)
            if boss_shuffle:
                # The shuffled slot must exist on the board: extend the
                # group to hold it when it sits past the boss+1 cap.
                group = max(group, boss_slot - allies + 1)
        spec["group"][b] = group
        enemy_inits = []
        for e in range(group):
            slot = allies + e
            target = max(1, level + int(rng.integers(enemy_level_low,
                                                     enemy_level_bonus + 1)))
            is_boss = slot == boss_slot
            if is_boss and boss_by_dungeon_level:
                # A boss comes from the dungeon that recommends it, at that dungeon's level.
                nearest = min(boss_by_dungeon_level, key=lambda l: abs(l - target))
                pool_rows = boss_by_dungeon_level[nearest]
                stats["boss_rows_from_dungeon_table"] = \
                    stats.get("boss_rows_from_dungeon_table", 0) + 1
            else:
                levels_for_pick = boss_grade_levels if is_boss else grade_levels
                if not levels_for_pick:
                    is_boss = False
                    levels_for_pick = grade_levels
                nearby = [g for g in levels_for_pick if abs(g - target) <= 2]
                if not nearby:
                    nearby = [g for g in levels_for_pick if abs(g - target) <= 5]
                if not nearby:
                    nearest = min(levels_for_pick, key=lambda g: abs(g - target))
                    nearby = [nearest]
                bucket = int(rng.choice(nearby))
                pool_rows = (boss_by_grade_level if is_boss else by_grade_level)[bucket]
            monster, grade = pool_rows[int(rng.integers(len(pool_rows)))]
            glevel = float(grade.get("level") or 1)
            hp = float(grade.get("life_points") or (30 + 15 * glevel))
            # A few species carry raid-sized HP at a low grade (a level-2 Germe has 5000).
            # The clip exists for the community cache's invented grades; the client's own
            # grades are real, and clipping a 5,900 HP boss to 1,860 is not caution, it is
            # a different monster. So the clip is off on the touch path and counted here.
            if touch is None:
                clipped = min(hp, 60.0 + (30.0 if is_boss else 20.0) * glevel)
                if clipped < hp:
                    stats["clamped_low_hp"] += 1
                hp = clipped
            spec["hp"][b, slot] = hp
            spec["max_hp"][b, slot] = hp
            spec["ap_max"][b, slot] = min(12.0, max(3.0, float(grade.get("action_points") or 4)))
            spec["mp_max"][b, slot] = min(6.0, max(1.0, float(grade.get("movement_points") or 3)))
            # Enemy power is the harvested permanent_damage_percent: 10 for
            # every live_fights2 fighter, boss or trash, and env `power` is
            # exactly that percent bonus. (Was boss 10+1.5*level / trash 0,
            # two different inventions on the two paths.)
            spec["power"][b, slot] = 10.0
            spec["res"][b, slot] = [
                float(grade.get(f"{e_}_res") or 0) for e_ in ELEMENTS]
            spec["dist"][b, slot] = float(np.clip(
                spec["dist"][b, 0] + rng.integers(-1, 3), 1, 12))
            # Enemy initiative is 4 x grade agility, exact on every harvested
            # live_fights2 monster. Touch grades carry agility in the raw
            # tables (monster_rows() drops the field, so read it back through
            # touch.monster/touch.grades, keyed by grade number); a grade
            # dict carrying "agility" wins directly. The community cache
            # grades carry no agility at all (verified key set), so there the
            # initiative is the documented unverified fallback 4 x level.
            # The same raw backfill supplies the grade tackle bases for the
            # regime tackle stats below (raw Touch grades carry
            # `tackleBlock`; `tackleEvade` has no grade field -- client
            # bases are 0 and the agility fold carries it, see below).
            agility = grade.get("agility")
            tackle_block_base = grade.get("tackleBlock")
            if tackle_block_base is None:
                tackle_block_base = grade.get("tackle_block")
            tackle_evade_base = grade.get("tackleEvade")
            if tackle_evade_base is None:
                tackle_evade_base = grade.get("tackle_evade")
            if touch is not None and (agility is None
                                      or tackle_block_base is None
                                      or tackle_evade_base is None):
                _tkey = (int(monster.get("id") or 0), int(grade.get("grade") or -1))
                if _tkey not in raw_grade_cache:
                    raw_grade_cache[_tkey] = None
                    _tmon = touch.monster(_tkey[0]) if hasattr(touch, "monster") else None
                    if _tmon is not None:
                        for _tg in touch.grades(_tmon):
                            if int(_tg.get("grade") or -1) == _tkey[1]:
                                raw_grade_cache[_tkey] = {
                                    "agility": _tg.get("agility"),
                                    "tackleBlock": _tg.get("tackleBlock"),
                                    "tackleEvade": _tg.get("tackleEvade")}
                                break
                _raw_grade = raw_grade_cache[_tkey]
                if _raw_grade is not None:
                    if agility is None:
                        agility = _raw_grade.get("agility")
                    if tackle_block_base is None:
                        tackle_block_base = _raw_grade.get("tackleBlock")
                    if tackle_evade_base is None:
                        tackle_evade_base = _raw_grade.get("tackleEvade")
            spec["initiative"][b, slot] = (4.0 * float(agility)
                                          if agility is not None else 4.0 * glevel)
            spec["alive"][b, slot] = True
            spec["level"][b, slot] = glevel
            spec["monster_id"][b, slot] = int(monster.get("id") or 0)
            spec["boss"][b, slot] = bool(is_boss)
            if resolved_regime is not None:
                # Stop dropping the shipped grade fields: Touch and
                # game-graph grades carry wisdom/pa_dodge/pm_dodge, the
                # community cache ships none (0.0 there, never invented).
                # The rest of the carried schema is player-regime only
                # and stays 0.0 on the enemy side -- except lock/dodge,
                # which carry the grade's sourced tackle stats into the
                # emission at the end of `build`: base tackleBlock (raw
                # Touch backfill above; no grade tackleEvade field
                # exists, base 0) plus the client agility fold
                # `trunc(agility/10)` added to BOTH stats
                # (`script.js:61388`: agility buffs add `~~(e / 10)` to
                # tackleEvade and tackleBlock; monster display block =
                # `(tackleBlock || 0) + floor(agility * S)`,
                # script.js:48390; harvested fighters confirm it --
                # Purple Piwi grade 5 agility 50 / tackleBlock 0 ships
                # tackle 5/5). Cache grades ship neither agility nor
                # tackleBlock, so both read the honest 0.0 there.
                spec["wisdom"][b, slot] = float(grade.get("wisdom") or 0.0)
                spec["pa_dodge"][b, slot] = float(grade.get("pa_dodge") or 0.0)
                spec["pm_dodge"][b, slot] = float(grade.get("pm_dodge") or 0.0)
                _agility_fold = (math.trunc(float(agility) / 10.0)
                                   if agility is not None else 0.0)
                spec["lock"][b, slot] = (float(tackle_block_base or 0.0)
                                         + _agility_fold)
                spec["dodge"][b, slot] = (float(tackle_evade_base or 0.0)
                                          + _agility_fold)
            enemy_inits.append(spec["initiative"][b, slot])
            kit = (touch.kit(int(monster.get("id") or 0), slots,
                             int(grade.get("grade") or 1)) if touch is not None else None)
            if kit is not None:
                if len(monster.get("spells") or []) > slots:
                    stats["truncated_kits"] += 1
                stats["real_kit_slots"] += sum(
                    1 for r in kit
                    if r["damage"] or r["heal"]
                    or any(r.get(k) for k in ("kill", "push", "ap_delta", "mp_delta",
                                              "summon_ids")))
            for s, row in enumerate(kit or enemy_loadout(int(glevel), slots)):
                tables["spell_ap"][b, slot, s] = row["ap"]
                tables["spell_rmin"][b, slot, s] = row["rmin"]
                tables["spell_rmax"][b, slot, s] = row["rmax"]
                tables["spell_damage"][b, slot, s] = row["damage"]
                tables["spell_heal"][b, slot, s] = row["heal"]
                tables["spell_element"][b, slot, s] = row["element"]
                tables["spell_ally"][b, slot, s] = row["ally"]
                for key in ("kill", "push", "ap_delta", "mp_delta", "duration",
                            "triggered_start_of_turn", "triggered_end_of_turn",
                            "state_add", "state_remove", "state_duration"):
                    tables["spell_" + key][b, slot, s] = float(row.get(key, 0.0))
                    if key not in ("duration", "state_duration") and row.get(key):
                        stats["enemy_slots_with_a_forced_effect"] = (
                            stats.get("enemy_slots_with_a_forced_effect", 0) + 1)
                # Shield points priced by touch.kit at this grade's ctx
                # (`shield_points` key; invented loadout rows carry none ->
                # 0.0). Without this write the env presence-gate never
                # opens and pure shield rows become zero-effect casts.
                tables["spell_shield"][b, slot, s] = float(
                    row.get("shield_points", 0.0))
                # Effect-776 erosion bonus priced by touch.kit
                # (`mechanic_columns` off the raw level; invented
                # enemy lines carry none -> 0.0, arms nothing).
                tables["spell_erosion_pct"][b, slot, s] = float(
                    row.get("erosion_pct", 0.0))
                tables["spell_erosion_duration"][b, slot, s] = float(
                    row.get("erosion_duration", 0.0))
                # Eroded-HP damage (1092-1096) + shield splash
                # (2850/2851) priced by touch.kit's mechanic_columns;
                # invented enemy lines carry none -> 0.0, pays nothing.
                tables["spell_eroded_pct"][b, slot, s] = float(
                    row.get("eroded_pct", 0.0))
                tables["spell_eroded_elem"][b, slot, s] = float(
                    row.get("eroded_elem", 0.0))
                tables["spell_splash_pct"][b, slot, s] = float(
                    row.get("splash_pct", 0.0))
                # w49-killgate kill-mask gate columns off the Touch row
                # (`mechanic_columns` decode spread by `slot()`); invented
                # enemy lines type none and read the legacy permit off
                # their own `kill` (0 there), like the player loop.
                for _ci, _cid in enumerate(
                        (row.get("kill_creatures") or [])[:KILL_CREATURE_SLOTS]):
                    tables["spell_kill_creatures"][b, slot, s, _ci] = float(_cid)
                tables["spell_kill_enemy"][b, slot, s] = float(row.get(
                    "kill_enemy", 1.0 if row.get("kill") else 0.0))
                tables["spell_kill_summoner"][b, slot, s] = float(
                    row.get("kill_summoner", 0.0))
                # AP/MP parry deltas priced by touch.kit
                # (`mechanic_columns` off the raw level; invented
                # enemy lines carry none -> 0.0, arms nothing). The
                # readiness mask rides the row's own `triggers` field.
                tables["spell_parry_ap"][b, slot, s] = float(
                    row.get("parry_ap", 0.0))
                tables["spell_parry_mp"][b, slot, s] = float(
                    row.get("parry_mp", 0.0))
                tables["spell_parry_duration"][b, slot, s] = float(
                    row.get("parry_duration", 0.0))
                tables["spell_parry_trigger_mask"][b, slot, s] = float(
                    row.get("parry_trigger_mask", 0.0))
                for key in ("damage_elem", "triggered_start_of_turn_elem",
                            "triggered_end_of_turn_elem", "buff_resist",
                            "mult_dealt", "mult_received"):
                    vec = row.get(key)
                    if vec is not None:
                        tables["spell_" + key][b, slot, s] = vec
                # Shipped cast limits, off the Touch row when there is one
                # (`touch_source.slot` carries them); invented enemy lines
                # and zero padding carry none, registering 0 = unlimited.
                for key in ("max_cast_turn", "max_cast_target", "max_cast_fight",
                            "initial_cooldown", "global_cooldown",
                            "min_cast_interval"):
                    tables["spell_" + key][b, slot, s] = float(row.get(key, 0.0))
                # w35/w36 physics columns off the Touch row when there
                # is one (`mechanic_columns` / steal pricing in
                # `touch_source.slot`); invented enemy lines type none
                # and read the env defaults registered above.
                for key in PHYSICS_KEYS:
                    tables["spell_" + key][b, slot, s] = float(
                        row.get(key, PHYSICS_DEFAULTS.get(key, 0.0)))
                # w49 wave2 physics columns off the Touch row when there
                # is one (buff/range/telezone/grid-align values spread
                # from `mechanic_columns`, `range_can_boost` carried by
                # the slot); invented enemy lines type none and read
                # the registered defaults (`range_can_boost` 1.0).
                for key in WAVE2_PHYSICS_KEYS:
                    tables["spell_" + key][b, slot, s] = float(
                        row.get(key, WAVE2_PHYSICS_DEFAULTS.get(key, 0.0)))
                # Best-element / routed-heal components + trigger-rule
                # columns off the Touch row (`touch_source.slot`
                # carriage types the bestelem four; it types no trigger
                # keys today -- honest 0.0 there); invented enemy lines
                # type none and read the live staging defaults.
                if mech_tables:
                    for key in BESTELEM_HEAL_KEYS + TRIGGER_KEYS:
                        tables["spell_" + key][b, slot, s] = float(
                            row.get(key, 0.0))
                vec = _self_damage_elem_vec(row)
                if vec is not None:
                    tables["spell_self_damage_elem"][b, slot, s] = vec
                # Bodies, per body's HP, per body's best damage line -- resolved here rather than in
                # `slot()` because the grade that decides them is the *summoner's*, which this loop
                # knows and the row builder does not.
                bodies, hp_each, dmg_each = (
                    touch.summon_line(row.get("summon_ids") or [], int(glevel))
                    if touch is not None else (0, 0.0, 0.0))
                tables["spell_summon_bodies"][b, slot, s] = float(bodies)
                tables["spell_summon_hp"][b, slot, s] = hp_each
                tables["spell_summon_damage"][b, slot, s] = dmg_each
                if bodies:
                    stats["enemy_slots_with_a_summon"] = (
                        stats.get("enemy_slots_with_a_summon", 0) + 1)
                    stats["summon_bodies"] = stats.get("summon_bodies", 0) + bodies
                    if dmg_each == 0.0:
                        stats["summon_slots_that_cannot_attack"] = (
                            stats.get("summon_slots_that_cannot_attack", 0) + 1)
        for a in range(1, allies):
            # The party is drawn *after* the monsters, deliberately. Ally 0's draws above are the
            # exact sequence every published corpus was built with, so an `allies=1` board still
            # consumes the same randoms and stays bit-identical; putting the extra allies at the end
            # keeps that guarantee instead of trading it for a prettier ordering.
            #
            # Their initiative is drawn here too, in the same scale as ally 0's, because
            # `first_team` compares against it below -- an ally given a constant initiative would
            # decide the opening turn by fiat, and a party corpus whose initiative is synthetic
            # would make every coordination gain an artifact of who acts first.
            _fill_ally(b, a, level, by_level, slots, rng, tables, spec, stats,
                       meta_classes, party_classes, regime=resolved_regime,
                       mech_tables=mech_tables)

        fastest = max(enemy_inits) if enemy_inits else -1.0
        # The client gives initiative to the *side*, so with a party the opening turn is the best
        # roller among the allies, not just the leader's -- otherwise a 4v4 would be decided by one
        # actor's number and the coordination gain would be confounded with who gets to act first.
        best_ally = float(np.asarray(spec["initiative"][b, :allies]).max())
        spec["first_team"][b] = 0 if best_ally >= fastest else 1

    # Pairwise emission from the same scalar draws, in the same RNG order (no
    # extra draws, so every other column of every board is unchanged): the
    # authored scalar reads as distance to the opposing reference, so a
    # cross-team pair averages the two scalars (the enemy scalars were drawn
    # as player-scalar + jitter, so player<->enemy pairs stay at the authored
    # engagement distance) and a same-team pair takes their separation along
    # that axis. Diagonal 0; dead padding slots keep finite values.
    _scalar = spec["dist"]
    _team = (np.arange(n) >= allies)
    _cross = _team[None, :, None] != _team[None, None, :]
    _avg = np.clip(np.round((_scalar[:, :, None] + _scalar[:, None, :]) / 2.0), 1, 12)
    _sep = np.clip(np.abs(_scalar[:, :, None] - _scalar[:, None, :]), 1, 12)
    spec["dist"] = np.where(_cross, _avg, _sep).astype(np.float32)
    _idx = np.arange(n)
    spec["dist"][:, _idx, _idx] = 0.0

    # Optional grid mode: real-arena cells + arena_id. Off by default so
    # legacy packs remain byte-identical. Dist stays the pairwise draw above;
    # env.initial_state re-gathers dist from cells for grid rows.
    #
    # Deployment zones (`spawn_mask`, default None): when a per-arena zone
    # covers a team, that team's living slots are drawn without replacement
    # from (zone & main component) instead of the whole main component, and
    # already-chosen cells are excluded so slots never collide. A team whose
    # zone is missing, empty, or smaller than its living slots falls back to
    # the uniform main-component draw. When neither team is zoned for an
    # arena the board takes the exact legacy single `sample_spawn_cells`
    # call below, so grid packs without zone data stay bit-identical.
    if grid:
        from combat.encounter import grid_arenas as _ga
        pool = _ga.arena_pool()
        cells = np.full((samples, n), -1, dtype=np.int32)
        arena_ids = np.full((samples,), -1, dtype=np.int32)
        for b in range(samples):
            aid = int(pool[int(rng.integers(0, len(pool)))])
            arena = _ga.get_arena(aid, with_los=True)
            # sample enough for all living slots; dead/padding keep -1.
            alive_slots = [i for i in range(n) if spec["alive"][b, i]]
            if len(alive_slots) > 0:
                zone_player, zone_enemy = _resolve_spawn_zones(
                    spawn_mask, aid, arena)
                if zone_player is None and zone_enemy is None:
                    sp = _ga.sample_spawn_cells(arena, len(alive_slots), rng)
                    for k, i in enumerate(alive_slots):
                        cells[b, i] = int(sp[k])
                else:
                    stats["spawn_zone_boards"] = int(
                        stats.get("spawn_zone_boards", 0)) + 1
                    main_mask = _ga.main_component_mask(arena.walkable)
                    chosen: set = set()
                    for team, zone in ((0, zone_player), (1, zone_enemy)):
                        team_slots = [i for i in alive_slots
                                      if (0 if i < allies else 1) == team]
                        if not team_slots:
                            continue
                        cand = np.flatnonzero(
                            main_mask if zone is None else main_mask & zone)
                        if chosen:
                            cand = cand[~np.isin(cand, list(chosen))]
                        if cand.size < len(team_slots):
                            # Zone present but too small here: uniform fallback.
                            cand = np.flatnonzero(main_mask)
                            if chosen:
                                cand = cand[~np.isin(cand, list(chosen))]
                        if cand.size < len(team_slots):
                            raise ValueError(
                                "arena %d has %d main-component cells, need %d"
                                % (aid, cand.size, len(team_slots)))
                        picks = rng.choice(
                            cand.astype(np.int32), size=len(team_slots),
                            replace=False).astype(np.int32)
                        for k, i in enumerate(team_slots):
                            cells[b, i] = int(picks[k])
                            chosen.add(int(picks[k]))
            arena_ids[b] = aid
        spec["cell"] = cells
        spec["arena_id"] = arena_ids
        # S6 own-cell marker: a grid pack's spec carries it, so `observe`
        # end-appends the 5-dim cell block; non-grid packs never stamp it.
        spec["cell_obs"] = np.ones((samples,), dtype=np.int32)
    if resolved_regime is not None:
        # Tackle emission (w49-tackleemit, w52 enemy sourcing): env's
        # presence gate reads the FINAL [B, N] float32 stats
        # `tackle_block`/`tackle_evade` off the spec (`initial_state`
        # stamps state iff BOTH keys are present). Derived verbatim from
        # the lock/dodge stamped in the loops above -- player/ally slots
        # carry the declared (or partial-regime) lock/dodge (BD sources
        # no player agility, so no agility/10 fold is invented there),
        # enemy slots carry their grade's tackleBlock/tackleEvade bases
        # plus `trunc(agility/10)` to both stats (client
        # script.js:61388, display script.js:48390; cache grades ship
        # neither field and keep honest 0.0). Legacy regime=None packs
        # never reach here: no sourced lock/dodge/agility exists on that
        # path, so no keys are stamped and the gate stays OFF.
        spec["tackle_block"] = spec["lock"].astype(np.float32)
        spec["tackle_evade"] = spec["dodge"].astype(np.float32)
    data = {**tables, **spec, "_classes": np.asarray(meta_classes)}
    if allies > 1:
        data["_party_classes"] = party_classes
    return data


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output .npz path (required)")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-enemies", type=int, default=4)
    parser.add_argument("--allies", type=int, default=1,
                        help="party size on the player's side; 1 is every published corpus and 4 is "
                             "a real group. The monster bar keeps its published width (4) at any "
                             "party size, so --allies 4 is a 4v4 on 8 actor slots and --allies 4 "
                             "--max-enemies 1 is a 4v1 boss kill. ally 0's draws are unchanged at "
                             "any value, which is what the parity test checks.")
    parser.add_argument("--level-min", type=int, default=1)
    parser.add_argument("--level-max", type=int, default=60)
    parser.add_argument("--boss-prob", type=float, default=0.15)
    parser.add_argument("--slots", type=int, default=4,
                        help="spell heads per actor; the client's kits are wider than 4 "
                             "for 31.4%% of bosses, so a boss corpus wants 6")
    parser.add_argument("--group-weights", default="0.25,0.35,0.25,0.15")
    parser.add_argument("--enemy-level-bonus", type=int, default=4)
    parser.add_argument("--enemy-level-low", type=int, default=-1,
                        help="lowest level offset for an enemy, relative to the player. "
                             "Negative means the player out-levels the pack, which is how "
                             "the readiness question a pre-fight plan has to answer is priced.")
    parser.add_argument("--touch-dir", type=Path, default=None,
                        help="fetched Dofus Touch tables (fetch_touch_data.py output); without"
                             " it the enemy attack lines stay invented")
    parser.add_argument("--grid", action="store_true",
                        help="emit grid-mode cells+arena_id (real map arenas); default off")
    parser.add_argument("--mech-tables", action="store_true",
                        help="emit best-element/routed-heal tables "
                             "(spell_best_damage/spell_heal_elem/"
                             "spell_heal_pct/spell_heal_bonus); default off, "
                             "legacy packs stay bit-identical")
    parser.add_argument("--boss-shuffle", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="place a boss in a uniformly random enemy slot "
                             "(default on for packs built through this CLI; "
                             "--no-boss-shuffle restores the legacy first-slot "
                             "boss). build() itself defaults to off")
    parser.add_argument("--regime", default="", choices=["", "default"],
                        help="player-stat regime: empty = legacy sheet (default, "
                             "bit-identical packs); 'default' = the w42 declared "
                             "sheet (DEFAULT_REGIME: hp4500, AP12/MP6, power150, "
                             "res35, primary element1500 fold, carried fields)")
    args = parser.parse_args(argv)
    if args.out is None:
        parser.error("--out is required: pass an explicit output .npz path")

    touch = None
    if args.touch_dir is not None:
        from combat.encounter.touch_source import TouchData
        touch = TouchData(args.touch_dir)
    group_weights = tuple(float(part) for part in args.group_weights.split(","))
    stats: Dict[str, Any] = {}
    data = build(args.samples, args.seed, max_enemies=args.max_enemies,
                 level_min=args.level_min, level_max=args.level_max,
                 boss_prob=args.boss_prob, group_weights=group_weights,
                 enemy_level_bonus=args.enemy_level_bonus,
                 enemy_level_low=args.enemy_level_low, slots=args.slots,
                 allies=args.allies,
                 touch=touch, stats=stats, grid=args.grid,
                 regime=args.regime or None,
                 mech_tables=bool(args.mech_tables),
                 boss_shuffle=bool(args.boss_shuffle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    meta = {
        "samples": args.samples, "seed": args.seed,
        "allies": args.allies, "enemies": args.max_enemies,
        # Recorded here and not in the npz: `Config(allies=..)` is what makes a corpus readable, so
        # the number has to live next to the knobs that produced it -- a 4v4 file scored with a 1v4
        # config is 4 dead allies and a wrong team split, and nothing in the arrays would say so.
        "max_enemies": args.max_enemies, "slots": args.slots,
        "level_min": args.level_min, "level_max": args.level_max,
        "boss_prob": args.boss_prob,
        "boss_shuffle": bool(args.boss_shuffle),
        "group_weights": list(group_weights),
        "enemy_level_bonus": args.enemy_level_bonus,
        "enemy_level_low": args.enemy_level_low,
        "source_spells": str(SPELLS_PATH.relative_to(REPO_ROOT)),
        "source_monsters": str(args.touch_dir) if touch else str(
            MONSTERS_PATH.relative_to(REPO_ROOT)),
        "enemy_spells": ("each monster's own kit from the client's SpellLevels table"
                         if touch else
                         "melee/ranged/heavy scaled by grade level; monster-to-spell"
                         " ids are not in the cache"),
        "still_invented": ("player power, engagement distance, group size "
                           "(enemy initiative = 4x grade agility, enemy power = "
                           "harvested permanent_damage_percent 10)"
                           if touch else
                           "player power, engagement distance, group size,"
                           " every enemy attack line, and enemy initiative "
                           "(cache grades carry no agility: documented 4x-level "
                           "fallback; enemy power = harvested "
                           "permanent_damage_percent 10)"),
        "source_stats": stats,
        "touch_summary": touch.summary() if touch else None,
        "player_build": "one focused element 70%, two 25%, three 5%; elemental"
                        " stat folded into the spell damage",
        "grid": bool(args.grid),
        "mech_tables": bool(args.mech_tables),
        "regime": args.regime or "legacy",
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({args.samples} encounters)")
    print(json.dumps({"source": stats.get("source"),
                      "monsters_used": stats.get("monsters_used"),
                      "dropped_no_priced_spell": stats.get("monsters_dropped_no_priced_spell"),
                      "real_kit_slots": stats.get("real_kit_slots"),
                      "truncated_kits": stats.get("truncated_kits"),
                      "clamped_low_hp": stats.get("clamped_low_hp"),
                      "player_slots_with_a_forced_effect":
                          stats.get("player_slots_with_a_forced_effect"),
                      "enemy_slots_with_a_forced_effect":
                          stats.get("enemy_slots_with_a_forced_effect"),
                      "enemy_slots_with_a_summon": stats.get("enemy_slots_with_a_summon"),
                      "summon_bodies": stats.get("summon_bodies"),
                      "summon_slots_that_cannot_attack":
                          stats.get("summon_slots_that_cannot_attack")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
