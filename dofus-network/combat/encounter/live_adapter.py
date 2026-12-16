"""Canonical live fight -> combat.encounter adapter + action-stream replay.

Builds encounter spec/tables (the exact tensors `combat.encounter.env`
consumes) from a recorded live fight (fight_capture segment) joined with
the extracted game graph, then replays the recorded casts through
`env.step` and compares predicted vs recorded transitions.

Fidelity honesty (by construction):
  * Env damage is deterministic expected value (no dice in step), so HP
    error per step measures dice/crit variance + model mismatch combined.
  * Env geometry is 1-D inter-team distance: cells, LoS and placement are
    unsupported and reported, not approximated silently.
  * Env applies ONE cast per actor per team step; additional recorded
    casts in the same turn are counted as unmapped-turn-overflow.
  * Unknowns (player resists/power, initiatives, enemy level) are filled
    with documented defaults and listed in the report.

Run: python3 -m combat.encounter.live_adapter [--fight-id 3440]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from combat.encounter import env as enc_env  # noqa: E402
from combat.encounter.env import Config  # noqa: E402
from combat.encounter.mechanics import (BUFF_EFFECT_IDS,  # noqa: E402
                                        ERODED_EFFECTS,
                                        EROSION_EFFECTS,
                                        EXECUTE_SPELL_EFFECTS,
                                        PARRY_EFFECTS,
                                        RANGE_EFFECT_IDS,
                                        SHIELD_EFFECTS,
                                        SPLASH_EFFECTS,
                                        TELEZONE_EFFECT_IDS,
                                        KILL_CREATURE_SLOTS,
                                        buff_columns_for_effects,
                                        effect_prices_kill,
                                        eroded_columns_for_effects,
                                        erosion_columns_for_effects,
                                        multiplier_columns_for_effects,
                                        grid_align_columns_for_level,
                                        kill_mask_columns,
                                        kill_mask_permits_enemy,
                                        EXEC_RIDER_TAG,
                                        parry_columns_for_effects,
                                        invis_columns_for_effects,
                                        range_can_boost_of,
                                        range_columns_for_effects,
                                        resolve_executed_effects,
                                        resolve_executed_effects_framed,
                                        shield_points_for_effects,
                                        splash_columns_for_effects,
                                        telezone_columns_for_effects,
                                        trigger_columns_for_effects,
                                        zone_radius_of)  # noqa: E402

ELEMENTS = ("neutral", "earth", "fire", "water", "air")
# effect_id -> element index, per combat/duel.py EFFECT_BY_ELEMENT order
# (100 neutral, 97 earth, 99 fire, 96 water, 98 air); monster_mech agrees.
# The base literal is element-correct on its own -- damage 96-100 and steals
# 91-95 (91 water=3, 92 earth=1, 93 air=4, 94 fire=2, 95 neutral=0) plus the
# fixed Neutral steal 82=0 -- so correctness survives the `monster_mech`
# override below failing to import. That override carries no 82, so 82 lives
# only here. It is kept: it re-asserts the shipped 91-100 values at runtime.
EFFECT_ELEMENT = {100: 0, 97: 1, 99: 2, 96: 3, 98: 4,
                  82: 0, 91: 3, 92: 1, 93: 4, 94: 2, 95: 0}
try:  # prefer the repo's own mapping when importable
    from combat.monster_mech import DAMAGE_EFFECTS as _MECH_DMG
    for _eid, _ename in _MECH_DMG.items():
        if str(_ename).lower() in ELEMENTS:
            EFFECT_ELEMENT[int(_eid)] = ELEMENTS.index(str(_ename).lower())
except Exception:
    pass
# `class_Effects` words 81 and 143 "(HP restored)", the same wording as 108 --
# all three are plain heals, matching `battle_solver.HEAL_EFFECT_IDS`. Only
# the damage component of a steal is modelled (see `mechanics.STEAL_ELEMENTS`):
# heal-back-to-caster is not, so no steal id belongs in this set.
HEAL_EFFECTS = {81, 108, 143}
# Damage-type heal routing (w49 bestelemheal, census family #1): the rest
# of the client's HEALING set (`class_Effects` wordings verified 2026-12:
# 3005 Air, 3007 Water, 3009 Earth, 3011 Neutral, 3013 best element, 407
# no boost-name) plus 1109 %-of-max. These ids stay OUT of HEAL_EFFECTS
# above -- that set is the legacy `expected_damage` heal line (`{81,108,
# 143}` pinned by test) -- and price only under mech gating, through
# `_heal_routing_component` -> `spell_heal_elem`/`spell_heal_pct`/
# `spell_heal_bonus`, exactly the `_steal_component` shape. Values are
# env element indices (neutral 0, earth 1, fire 2, water 3, air 4) with
# env's sentinels 5 = best-element argmax (3013) and 6 = without-boost
# (143: client WITHOUT_BOOST multiplier 1). 81/108/407 route to the fire
# slot -- 108 is worded "(Fire)"; 81 "without element" and 407 carry no
# element word, and the client heal switch's default branch is the
# intelligence stat (script.js:86853-55); 3011 Neutral hits the same
# default. 90 (dispatch %-of-caster-HP) is NOT routed: 0 class spells
# and its base is caster current HP, not target max -- follow-up.
HEAL_ROUTED_ELEMENT = {81: 2, 108: 2, 143: 6, 407: 2, 3005: 4, 3007: 3,
                       3009: 1, 3011: 0, 3013: 5}
HEAL_PCT_EFFECTS = frozenset({1109})
_HEAL_BONUS_KEYS = ("heals", "heal_bonus", "healBonus")
# Steal ids stay out of HEAL_EFFECTS: their heal-back half is priced apart
# (`_steal_component` -> `spell_steal_damage`) and paid by the env at half the
# steal component's post-resist damage, client-preview style.
# Effect 1200 "(best element)" is still absent from EFFECT_ELEMENT and
# from the legacy `expected_damage` line (zero damage there, pinned by
# test): no shipped handler prices it caster-independently, and picking
# an element at row-build would invent caster stats row-building does
# not carry. Under mech gating it prices like the 1207 steal component
# (`_best_component` -> `spell_best_damage`, pre-power/resist EV), and
# the ENV picks the element at cast time from the caster's power slots
# (argmax, client tie-break; scalar omni boards pick earth). Row-build
# therefore never chooses an element for 1200 -- it only carries the
# amount across. See env.BEST_ELEM_TABLES for the full verdict.
BEST_DAMAGE_EFFECT_ID = 1200

GG = ROOT / "data" / "game_graph"
DSV2 = ROOT / "data" / "dataset_v2"
MONSTERS_FULL_PATH = ROOT / "data" / "cache" / "monsters_full.json"

_RAW_TRIGGERS = None  # (normal, crit) level_id -> [triggers per effect], lazily loaded once
_RAW_INTERVALS = None  # level_id -> minCastInterval, lazily loaded once
_RAW_RANGE_BOOST = None  # level_id -> rangeCanBeBoosted, lazily loaded once


def _raw_level_trigger_tables():
    """`((normal_triggers), (crit_triggers))` from the shipped `class_SpellLevels`.

    `data/game_graph/spells.jsonl` is a generated artifact that predates the
    `triggers` column (on both `effects` and `critical_effects`);
    `extract_game_graph.effect_row` now emits it, but the checked-in graph has
    not been regenerated. Reading the raw class table is the bridge, keyed by
    `level_id` and effect order (the extractor preserves the client's effect
    order; the raw crit list is `criticalEffect`). A missing file degrades to
    "no triggers", which is exactly the pre-patch behaviour. The crit table
    exists so `_partition_damage` can price a crit effect in the trigger
    partition it actually belongs to (shipped mixed levels mirror their
    partitions in the crit list, e.g. 2343 I+TB).
    """
    global _RAW_TRIGGERS
    if _RAW_TRIGGERS is None:
        raw_path = ROOT.parent / "recon" / "static" / "raw" / "class_SpellLevels.json"
        triggers: Dict[int, List[Optional[str]]] = {}
        crit_triggers: Dict[int, List[Optional[str]]] = {}
        if raw_path.is_file():
            raw = json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
            for key, lv in raw.items():
                if not isinstance(lv, dict):
                    continue
                try:
                    lid = int(key)
                    triggers[lid] = [e.get("triggers")
                                     for e in (lv.get("effects") or [])
                                     if isinstance(e, dict)]
                    crit_triggers[lid] = [e.get("triggers")
                                          for e in (lv.get("criticalEffect") or [])
                                          if isinstance(e, dict)]
                except (TypeError, ValueError):
                    continue
        _RAW_TRIGGERS = (triggers, crit_triggers)
    return _RAW_TRIGGERS


def _raw_level_triggers() -> Dict[int, List[Optional[str]]]:
    return _raw_level_trigger_tables()[0]


def _raw_level_crit_triggers() -> Dict[int, List[Optional[str]]]:
    return _raw_level_trigger_tables()[1]


# --- execute-spell expansion (792/793/1160/2160/2953/1017, 2873 deferred) --
# Client-proven semantics live in `mechanics.resolve_executed_effects_framed`
# (w36 frames: 793 = 792 frame; 2160/2953 = 1160 frame; 1017 inverted --
# its subtree is stashed on the expanded row and priced into the
# physics-only self tables by `_self_damage_pricing`, never into parent
# damage; 2873 symmetrical is deferred there for the grid wave and only
# counts as skipped):
# dice_num = executed spell id, dice_side = 1-based rank into that spell's
# levels in `spells.jsonl` stored order (= client `class_Spells.spellLevels`
# order for every shipped spell; NOT min_player_level order -- spells
# 2429/2519/2532 prove stored order is the client order). Row-build inlines
# executed effects into a shallow copy of the parent level (BOTH tiers) so
# the existing pricers (expected/lumped damage, TB/TE partition,
# mechanic/state columns, summon ids, condition retention) handle them
# unchanged. Parent ap/range/cooldown are the parent level's either way.
# Tier selection is the client's `_computeSpell` rule (script.js:86215):
# rank picks the exec level ROW (`setLevel`, :65376), then crit list iff
# `(incoming crit flag OR normal list empty) AND crit list non-empty`,
# flag propagating to nested execs (:86359). The NORMAL tier therefore
# reaches crit-only targets through the empty-normal fallback (spell
# 6061 via 6063 level 26721: crit 98 dice 17-19), and the CRIT tier
# prices exec crit lists where present (spell 4005 level 21547: crit
# tier 110.5 from 4004's crit list, beating the parent crit row's 55.5;
# spell 630 level 2698: crit exec rank 3 falls back to normal dice 50).
def _levels_by_spell(levels: Dict[int, dict]) -> Dict[int, List[dict]]:
    """Graph levels grouped by spell_id, preserving `load_graph` insertion
    (= `spells.jsonl` stored = client rank) order within each spell."""
    by_spell: Dict[int, List[dict]] = {}
    for lv in (levels or {}).values():
        try:
            sid = int(lv.get("spell_id"))
        except (TypeError, ValueError, OverflowError):
            continue
        by_spell.setdefault(sid, []).append(lv)
    return by_spell


def _level_resolver_for(levels: Dict[int, dict]):
    """`mechanics.resolve_executed_effects` resolver over a levels table."""
    by_spell = _levels_by_spell(levels)
    return lambda spell_id: by_spell.get(int(spell_id)) or []


def _has_execute_effect(effects) -> bool:
    return any(isinstance(e, dict)
               and int(e.get("effect_id") or e.get("effectId") or -1)
               in EXECUTE_SPELL_EFFECTS for e in (effects or []))


def _expanded_level_row(level_row: dict, level_resolver) -> dict:
    """Parent level with execute riders inlined in BOTH tiers (normal list
    at flag False, crit list at flag True -- see the block comment above),
    or the row itself when neither tier carries a rider (identity:
    non-parent rows stay bit-identical and no copy is paid).
    Skipped-branch counts are not threaded into rows; the framed helper's
    return carries them for tests/callers that ask.

    1017-inverted subtree rows are NOT inlined into `effects`/
    `critical_effects` (they damage/heal the parent caster, so inlining
    them would double-count them as parent-target damage); they are
    stashed on the copy as `_exec_inverted_effects` /
    `_exec_inverted_critical_effects` for `_self_damage_pricing` and
    `_self_state_columns`. Deferred 2873 rows contribute nothing in
    either list."""
    if level_resolver is None or not isinstance(level_row, dict):
        return level_row
    effects = level_row.get("effects") or []
    crit_effects = _critical_effects(level_row)
    if not (_has_execute_effect(effects) or _has_execute_effect(crit_effects)):
        return level_row
    expanded, inverted, _skipped = resolve_executed_effects_framed(
        effects, level_resolver,
        parent_spell_id=level_row.get("spell_id"),
        parent_level_id=level_row.get("level_id"))
    out = {**level_row, "effects": expanded,
           "_exec_inverted_effects": inverted,
           "_exec_inverted_critical_effects": []}
    if crit_effects:
        expanded_crit, inverted_crit, _skipped = \
            resolve_executed_effects_framed(
                crit_effects, level_resolver,
                parent_spell_id=level_row.get("spell_id"),
                parent_level_id=level_row.get("level_id"), critical=True)
        # Preserve the row's own crit key spelling.
        crit_key = "critical_effects" if level_row.get("critical_effects") \
            is not None else "criticalEffect"
        out[crit_key] = expanded_crit
        out["_exec_inverted_critical_effects"] = inverted_crit
    return out


def _expand_effects(level_row: dict, effects, level_resolver, critical=False):
    """`_expanded_level_row` for pricers handed a bare effect list of one
    tier (`critical=True` when the list is the level's crit list).
    Normal-frame only (`resolve_executed_effects`): 1017-inverted rows
    are excluded here and priced separately by `_self_damage_pricing`."""
    if level_resolver is None:
        return list(effects or [])
    expanded, _skipped = resolve_executed_effects(
        list(effects or []), level_resolver,
        parent_spell_id=(level_row or {}).get("spell_id"),
        parent_level_id=(level_row or {}).get("level_id"),
        critical=critical)
    return expanded
def _raw_level_intervals() -> Dict[int, int]:
    """`level_id -> minCastInterval` from the shipped `class_SpellLevels`.

    Same bridge as `_raw_level_triggers`: `data/game_graph/spells.jsonl` has
    no `min_cast_interval` column, so `load_graph` backfills it positionally
    by level id. 6,252 of 21,656 raw levels carry a nonzero interval
    (259 at the 63 sentinel, 1 at 99); a missing file degrades to {} --
    every level reads interval 0, exactly the pre-column behaviour.
    """
    global _RAW_INTERVALS
    if _RAW_INTERVALS is None:
        raw_path = ROOT.parent / "recon" / "static" / "raw" / "class_SpellLevels.json"
        intervals: Dict[int, int] = {}
        if raw_path.is_file():
            raw = json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
            for key, lv in raw.items():
                if not isinstance(lv, dict):
                    continue
                try:
                    intervals[int(key)] = int(lv.get("minCastInterval") or 0)
                except (TypeError, ValueError):
                    continue
        _RAW_INTERVALS = intervals
    return _RAW_INTERVALS


def _raw_level_range_boost() -> Dict[int, bool]:
    """`level_id -> rangeCanBeBoosted` from the shipped `class_SpellLevels`.

    Same bridge as `_raw_level_intervals`: `data/game_graph/spells.jsonl`
    has no `range_can_boost` column, so `load_graph` backfills it by level
    id. A missing raw level (or a missing file) degrades to True --
    ungated, exactly the pre-column pricing -- while a shipped False is
    carried verbatim and gates the caster range delta at row-build (see
    `mechanics.range_columns_for_effects`).
    """
    global _RAW_RANGE_BOOST
    if _RAW_RANGE_BOOST is None:
        raw_path = ROOT.parent / "recon" / "static" / "raw" / "class_SpellLevels.json"
        boosts: Dict[int, bool] = {}
        if raw_path.is_file():
            raw = json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
            for key, lv in raw.items():
                if not isinstance(lv, dict) or "rangeCanBeBoosted" not in lv:
                    continue
                try:
                    boosts[int(key)] = bool(lv.get("rangeCanBeBoosted"))
                except (TypeError, ValueError):
                    continue
        _RAW_RANGE_BOOST = boosts
    return _RAW_RANGE_BOOST


def cellpoint(cell: int) -> Tuple[int, int]:
    t = cell % 14 - cell // 28
    return (t + 19, t + cell // 14)


def manhattan(a: int, b: int) -> int:
    pa, pb = cellpoint(a), cellpoint(b)
    return abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])


def _load_names_to_ids(monsters, path=None) -> Dict[str, List[int]]:
    """`name -> [monster_id, ...]` multimap from `data/cache/monsters_full.json`.

    One bucket per distinct `name_fr`/`name_en`/`name_es` string, ids sorted
    ascending and filtered to ids present in the monsters graph (`monsters`).
    This is only a fallback: `load_graph`'s English `name_to_id` is consulted
    first, so a name resolving there keeps its id -- unless the incumbent has
    no grade at the actor's hp and a fallback candidate does (see
    `resolve_monster_id`). A missing or malformed cache degrades to `{}`
    (English-only behaviour), never raises.
    """
    try:
        resolved = Path(path) if path is not None else MONSTERS_FULL_PATH
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, list):
        return {}
    buckets: Dict[str, set] = {}
    for row in raw:
        if not isinstance(row, dict):
            continue
        try:
            mid = int(row.get("id"))
        except (TypeError, ValueError, OverflowError):
            continue
        if mid not in monsters:
            continue
        for key in ("name_fr", "name_en", "name_es"):
            name = row.get(key)
            if isinstance(name, str) and name:
                buckets.setdefault(name, set()).add(mid)
    return {name: sorted(ids) for name, ids in buckets.items()}


def load_graph(monsters_full_path=None):
    levels: Dict[int, dict] = {}
    spell_of_level: Dict[int, int] = {}
    for line in (GG / "spells.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sp = json.loads(line)
        for lv in sp.get("levels") or []:
            effects = lv.get("effects") or []
            if any("triggers" not in e for e in effects):
                # The generated graph predates the column; backfill it from the
                # raw class table so a `TB` effect can be told from an instant one.
                raw = _raw_level_triggers().get(int(lv["level_id"])) or []
                for pos, eff in enumerate(effects):
                    if "triggers" not in eff and pos < len(raw):
                        eff["triggers"] = raw[pos]
            crit_effects = lv.get("critical_effects") or []
            if crit_effects and any("triggers" not in e for e in crit_effects):
                # Same bridge for the crit list: `_partition_damage` prices a
                # crit effect in its own trigger partition, which needs the
                # trigger the generated graph dropped.
                raw_crit = _raw_level_crit_triggers().get(int(lv["level_id"])) or []
                for pos, eff in enumerate(crit_effects):
                    if "triggers" not in eff and pos < len(raw_crit):
                        eff["triggers"] = raw_crit[pos]
            if "min_cast_interval" not in lv:
                # Same raw bridge as triggers: the checked-in graph predates
                # the column, so backfill it by level id (0 when the raw
                # table is absent -- the pre-column behaviour).
                lv["min_cast_interval"] = _raw_level_intervals().get(
                    int(lv["level_id"]), 0)
            if "range_can_boost" not in lv:
                # Same raw bridge: the checked-in graph predates the
                # column, so backfill it by level id (True/ungated when
                # the raw table carries no row -- the pre-column behaviour).
                lv["range_can_boost"] = _raw_level_range_boost().get(
                    int(lv["level_id"]), True)
            levels[lv["level_id"]] = {**lv, "spell_id": sp["spell_id"]}
            spell_of_level[lv["level_id"]] = sp["spell_id"]
    monsters = {json.loads(l)["monster_id"]: json.loads(l)
                for l in (GG / "monsters.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    name_to_id = {}
    for l in (DSV2 / "entities_monsters.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            name_to_id[r["name"]] = r["id"]
    names_to_ids = _load_names_to_ids(monsters, monsters_full_path)
    return levels, monsters, name_to_id, names_to_ids


def resolve_monster_id(name, hp, name_to_id, names_to_ids, monsters) -> Optional[int]:
    """Monster id for an actor display name, or `None` if unresolved.

    The shared logic behind `FightAdapter.resolve_actor`, usable without a
    `Config` or adapter instance (the offline kit tools call it directly
    with the maps returned by `load_graph`): the English dataset map
    (`name_to_id`, last-row-wins) is consulted first. One exception: when
    the incumbent has no grade with `life_points == hp` but a fr/en/es
    multimap (`names_to_ids`) candidate does, that candidate wins (lowest
    id on a tie) -- the last-row-wins incumbent is a collision artifact,
    e.g. "Count Harebourg" -> 4468 (all grades 6000) hiding 3416 (grade 1
    13000). `hp=None` never overrides: the incumbent is returned as-is.
    Only on a miss in the English map does the multimap apply outright.
    `hp=0` likewise never overrides (see below).
    With multiple fallback candidates the winner is the one whose closest
    graph grade `life_points` is nearest `hp` (the `grade_for_hp` notion),
    ties to the lowest id; a single candidate ignores `hp`, and `hp=None`
    picks the lowest candidate id.

    `hp=0` is not `hp=None` on the fallback path: it picks the candidate
    whose closest grade is nearest 0 (e.g. "Arakne" -> 246, whose grades
    start at 29, over 52, whose start at 480). Callers with no per-actor
    hp in scope (the kit tools) pass 0, matching `FightAdapter.build`'s
    `actor.get("hp") or 0`, so 0 is the no-hp sentinel there, not a
    sighting at 0 lp: it never triggers the exact-hp override above.
    """
    if not name:
        return None
    mid = (name_to_id or {}).get(name)
    candidates = (names_to_ids or {}).get(name) or []
    if mid is not None:
        if not hp:
            # hp=None / hp=0 (no-hp sentinel): incumbent as-is, no override.
            return mid

        def has_exact_grade(candidate) -> bool:
            grades = ((monsters or {}).get(candidate) or {}).get("grades") or []
            return any(isinstance(g, dict) and g.get("life_points") == hp
                       for g in grades)

        if has_exact_grade(mid):
            return mid
        exact = [c for c in candidates if c != mid and has_exact_grade(c)]
        return min(exact) if exact else mid
    if not candidates:
        return None
    if len(candidates) == 1 or hp is None:
        return min(candidates)

    def distance(candidate):
        grades = ((monsters or {}).get(candidate) or {}).get("grades") or []
        if not grades:
            return float("inf")
        return min(abs((g.get("life_points") or 0) - hp) for g in grades)

    return min(candidates, key=lambda candidate: (distance(candidate), candidate))


# --- crit EV blend -------------------------------------------------------
# Scout-verified client formula (script.js:4371 `totalCriticalHitRate`):
#   p = 0 if cp == 0 else clamp(cp + actor_critical_hit_bonus, 1, 100) / 100
# and the crit roll itself gains the actor's damage_critical bonus
# (script.js:87053; solver damage_calculator.py:271-273). Wisdom does NOT
# enter crit (dodge/XP only, script.js:48389) -- no wisdom term anywhere here.
# `criticalFailureProbability` is 0 on all 21,656 shipped levels
# (`crit_failure_probability` max is 0 over spells.jsonl), so there is no
# failure term to blend; a test sweeps the shipped graph to keep that true.
_CRIT_HIT_KEYS = ("critical_hit", "criticalHit", "critical_hit_bonus", "crit_bonus",
                  "crit_chance")
_CRIT_DMG_KEYS = ("damage_critical", "critical_damage", "damage_critical_bonus",
                  "crit_damage")
# Push-damage stats for the collision formula (client effects 414/416/417
# are ACTION_CHARACTER_BOOST_PUSH_DAMAGE/*_REDUCTION spell effects, not
# payload fields -- see combat/world_model.py's effect-id table). The
# character-stats field spellings are the client's own (`pushDamageBonus` /
# `pushDamageReduction` on the stats object script.js builds from the
# server payload). No Python live payload carries them today -- traced:
# `observation.STAT_KEYS`, harvested `my_stats` samples (strength/int/.../
# critical_hit only), and `class_Monsters` grades (level/hp/ap/mp/dodges/
# wisdom/resists/agility/tackleBlock) have no push field -- so both read
# 0.0 by construction until a capture builder threads the character-sheet
# stats through (follow-up, not invented here).
_PUSH_BONUS_KEYS = ("pushDamageBonus", "push_damage_bonus")
_PUSH_REDUCTION_KEYS = ("pushDamageReduction", "push_damage_reduction")


def _ctx_stat(ctx, keys) -> float:
    """First numeric stat in `ctx` (or its nested stat dicts) under `keys`, else 0."""
    if not isinstance(ctx, dict):
        return 0.0
    for source in (ctx, ctx.get("stats") or {}, ctx.get("my_stats") or {},
                   ctx.get("characteristics") or {}, ctx.get("characteristic") or {}):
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


def _crit_ctx_from_actor(actor) -> Dict[str, float]:
    """Crit bonuses readable from a fighter/actor dict, defensively.

    Player fighters in captures carry no crit fields directly
    (`my_stats.critical_hit` is where the capture puts it, sampled constant
    0); this reads `critical_hit`/`damage_critical` off the fighter dict or
    its nested `stats`/`my_stats`/`characteristics` dicts when present and
    defaults to 0 -- exactly the sampled-capture value -- when absent.
    """
    return {"critical_hit": _ctx_stat(actor, _CRIT_HIT_KEYS),
            "damage_critical": _ctx_stat(actor, _CRIT_DMG_KEYS),
            # Flat healBonus (`heals` on duel/battle_solver stat dicts):
            # carries on the same ctx so `_heal_routing_component` reads
            # it under mech gating; absence is 0, the sampled-capture value.
            "heals": _ctx_stat(actor, _HEAL_BONUS_KEYS)}


def _crit_ctx_from_grade(grade, actor=None) -> Dict[str, float]:
    """Crit bonuses for a monster grade: none shipped, so 0 by construction.

    `class_Monsters` grades carry level/hp/ap/mp/dodges/wisdom/resists/
    agility/tackleBlock only -- there is no critical_hit or damage_critical
    grade field (weapons add flat crit bonuses, Items only). Read
    defensively anyway so a future graph regeneration carrying the fields
    prices through the same seam instead of being silently dropped.
    """
    ctx = _crit_ctx_from_actor(grade)
    if actor is not None:
        actor_ctx = _crit_ctx_from_actor(actor)
        ctx = {key: ctx[key] or actor_ctx[key] for key in ctx}
    return ctx


def _push_ctx_from_actor(actor) -> Dict[str, float]:
    """Push bonus/reduction readable from a fighter/actor dict, defensively.

    Same seam as `_crit_ctx_from_actor` (fighter dict or its nested
    `stats`/`my_stats`/`characteristics` dicts, 0.0 when absent): shipped
    captures carry no push fields, so live boards price the collision
    formula at the client base until the capture builder threads the
    character-sheet `pushDamageBonus`/`pushDamageReduction` through.
    """
    return {"push_bonus": _ctx_stat(actor, _PUSH_BONUS_KEYS),
            "push_reduction": _ctx_stat(actor, _PUSH_REDUCTION_KEYS)}


def _push_ctx_from_grade(grade, actor=None) -> Dict[str, float]:
    """Push bonus/reduction for a monster grade: none shipped, so 0 by
    construction (grades carry no push field -- see `_crit_ctx_from_grade`);
    read defensively from grade then actor exactly like the crit ctx."""
    ctx = _push_ctx_from_actor(grade)
    if actor is not None:
        actor_ctx = _push_ctx_from_actor(actor)
        ctx = {key: ctx[key] or actor_ctx[key] for key in ctx}
    return ctx


def _crit_probability(level_row: dict, caster_ctx=None) -> float:
    """Critical-hit probability for one cast -- THE seam for the crit term.

    `p = 0 if cp == 0 else clamp(cp + bonus, 1, 100) / 100`, where `cp` is
    the spell level's critical-hit probability (`crit_probability` in the
    jsonl graph, `criticalHitProbability` in raw class tables) and `bonus`
    is the caster's `critical_hit` stat from `caster_ctx` (see
    `_crit_ctx_from_actor` / `_crit_ctx_from_grade` for what row-build can
    actually supply per path: monsters 0, player from fighter stats if
    present else 0). A stat term enters ONLY here: blend callers pass the
    ctx through and never recompute `p` themselves.
    """
    cp = None
    for key in ("crit_probability", "criticalHitProbability", "critical_hit_probability"):
        if level_row.get(key) is not None:
            cp = level_row.get(key)
            break
    try:
        cp = float(cp or 0)
    except (TypeError, ValueError):
        cp = 0.0
    if cp == 0:
        return 0.0
    bonus = _ctx_stat(caster_ctx, _CRIT_HIT_KEYS)
    return min(100.0, max(1.0, cp + bonus)) / 100.0


def _critical_damage_bonus(caster_ctx=None) -> float:
    """Flat damage added to a crit roll (`damage_critical` stat), else 0."""
    return _ctx_stat(caster_ctx, _CRIT_DMG_KEYS)


def _critical_effects(level_row: dict) -> List[dict]:
    """The level's crit effect list under either graph key spelling."""
    for key in ("critical_effects", "criticalEffect"):
        effs = level_row.get(key)
        if effs:
            return effs
    return level_row.get("critical_effects") or []


def _price_effects(effects) -> Tuple[Dict[int, Tuple[float, float, float]], float]:
    """`(by_elem, heal)`: strongest-per-element tiers + max heal, pre-crit.

    `dice_num`/`dice_side` are the roll MIN/MAX (battle_solver convention),
    and duplicate same-id rows are tiers: the strongest applies.
    """
    by_elem: Dict[int, Tuple[float, float, float]] = {}
    heal = 0.0
    for eff in effects or []:
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue  # sentinel/mechanic rows (e.g. spell 2174 rolls of 10000)
        val = eff.get("value") or 0
        avg = (lo + hi) / 2.0 if (lo or hi) else float(val)
        eid = eff.get("effect_id")
        if eid in HEAL_EFFECTS:
            heal = max(heal, avg)
        elif eid in EFFECT_ELEMENT and (lo or hi):
            elem = EFFECT_ELEMENT[eid]
            prev = by_elem.get(elem)
            if prev is None or avg > prev[0]:
                by_elem[elem] = (avg, float(lo), float(hi))
    return by_elem, heal


def _blended_by_elem(normal_by, crit_by, p: float, crit_bonus: float
                     ) -> Dict[int, Tuple[float, float, float]]:
    """Element-wise crit EV: `(1-p)*normal + p*(crit + bonus)` per element.

    Crit bonus, per element: the client computes each elementary damage
    separately (`_computeDamage`, beautified/script.js:87044) and, on a
    crit, adds the caster's `criticalDamageBonus` to that element's
    damage bonus (`w += h`, script.js:87096 with `h` read at
    script.js:87053) before the per-element resistance applies. So the
    bonus lands in the crit component of EVERY element carrying a crit
    tier -- the summed EV carries `p*bonus` once per crit element, not
    once per cast and not on the dominant element only. (Elements with
    no crit tier get no bonus: `(crit + bonus) if crit else 0`.)

    Blending happens BEFORE the dominant-element pick (the bonus shifts
    every crit element equally, so the dominant pick is unchanged by it).
    Bounds blend analogously --
    `(1-p)*min + p*(crit_min + bonus)`, same for max -- because
    `dmg_min`/`dmg_max` are the roll bounds the sequential stochastic path
    draws from, and a crit roll's bounds shift by the same flat bonus. An
    element present on only one side blends against 0 on the other (no
    bonus on a side with no crit tier for that element).
    """
    out: Dict[int, Tuple[float, float, float]] = {}
    elems = list(normal_by) + [e for e in crit_by if e not in normal_by]
    for elem in elems:
        n = normal_by.get(elem)
        c = crit_by.get(elem)
        out[elem] = (
            (1.0 - p) * (n[0] if n else 0.0) + p * ((c[0] + crit_bonus) if c else 0.0),
            (1.0 - p) * (n[1] if n else 0.0) + p * ((c[1] + crit_bonus) if c else 0.0),
            (1.0 - p) * (n[2] if n else 0.0) + p * ((c[2] + crit_bonus) if c else 0.0),
        )
    return out


def _damage_effects_from(effects) -> List[dict]:
    picked = []
    for eff in effects or []:
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue
        if eff.get("effect_id") not in EFFECT_ELEMENT or not (lo or hi):
            continue
        picked.append(eff)
    return picked


def _crit_damage_effects(level_row: dict, level_resolver=None) -> List[dict]:
    """Damage-classified crit effects -- the set the blend prices on the crit side.

    With `level_resolver` the crit list expands at flag True first, so
    exec crit lists (and empty-normal fallbacks) price the crit tier.
    """
    return _damage_effects_from(_expand_effects(
        level_row, _critical_effects(level_row), level_resolver,
        critical=True))


def _vec_from_by_elem(by_elem) -> Tuple[Tuple[float, ...], Tuple[float, ...],
                                        Tuple[float, ...], int]:
    """`(vec, min_vec, max_vec, dominant)` in env element order from a
    `_price_effects`/`_blended_by_elem` map. Dominant is the same pick
    `expected_damage` makes (first maximal entry in map order)."""
    vec = [0.0] * 5
    dmin = [0.0] * 5
    dmax = [0.0] * 5
    for elem, (avg, lo, hi) in (by_elem or {}).items():
        vec[elem] = avg
        dmin[elem] = lo
        dmax[elem] = hi
    dominant = max(by_elem, key=lambda e: by_elem[e][0]) if by_elem else 0
    return tuple(vec), tuple(dmin), tuple(dmax), int(dominant)


def expected_damage_by_elem(level_row: dict, caster_ctx=None,
                            level_resolver=None
                            ) -> Tuple[Tuple[float, ...], float, Tuple[float, ...],
                                       Tuple[float, ...]]:
    """`(vec, heal, min_vec, max_vec)`: per-element expected damage (env
    element order) with the crit EV-blend applied per element.

    The multi-element twin of `expected_damage`: same tier rule (strongest
    per element), same blend, but every element's EV is kept instead of
    only the dominant one's -- a real multi-element cast pays all of them
    (Pink Piwi's Steamy Pecking, spell 7669: fire 8-10 + air 8-10, EV 9+9
    = 18, where the dominant-only price is 9). Heal stays the normal
    line's EV, exactly as in `expected_damage`.
    """
    by_elem, heal = _price_effects(_expand_effects(
        level_row, level_row.get("effects") or [], level_resolver))
    p = _crit_probability(level_row, caster_ctx)
    if p > 0:
        crit_by, _crit_heal = _price_effects(_expand_effects(
            level_row, _critical_effects(level_row), level_resolver,
            critical=True))
        if crit_by:
            by_elem = _blended_by_elem(by_elem, crit_by, p,
                                       _critical_damage_bonus(caster_ctx))
    vec, dmin, dmax, _elem = _vec_from_by_elem(by_elem)
    return vec, heal, dmin, dmax


def expected_damage(level_row: dict, caster_ctx=None,
                    level_resolver=None) -> Tuple[float, int, float, float, float]:
    """(damage, element_idx, heal, dmg_min, dmg_max) — dominant-element
    expected value with its roll bounds, mirroring
    combat/encounter/build_dataset._spell_row semantics, plus the crit
    EV-blend: `(1-p)*normal + p*crit` element-wise (see `_crit_probability`
    for `p`, `_blended_by_elem` for bounds/heal). Heal stays the normal
    line's EV: the blend prices damage only. With `p == 0`, no crit damage
    effects, or no crit list, the returned tuple is bit-identical to the
    pre-blend normal-only price. With `level_resolver`, 792/1160 riders
    inline per tier first (normal at flag False, crit at flag True; see
    `_expanded_level_row`); without one this prices the parent level
    alone, exactly as before.
    """
    by_elem, heal = _price_effects(
        _expand_effects(level_row, level_row.get("effects") or [], level_resolver))
    p = _crit_probability(level_row, caster_ctx)
    if p > 0:
        # Crit tier expands at flag True (client selection): exec crit
        # lists price here -- spell 4005 level 21547 blends 110.5, not
        # the parent crit row's 55.5.
        crit_by, _crit_heal = _price_effects(_expand_effects(
            level_row, _critical_effects(level_row), level_resolver,
            critical=True))
        if crit_by:
            by_elem = _blended_by_elem(by_elem, crit_by, p,
                                       _critical_damage_bonus(caster_ctx))
    if by_elem:
        elem = max(by_elem, key=lambda e: by_elem[e][0])
        dmg, dmin, dmax = by_elem[elem]
        return dmg, elem, heal, dmin, dmax
    return 0.0, 0, heal, 0.0, 0.0


def _inverted_effects(level_row: dict, level_resolver=None,
                      critical: bool = False) -> List[dict]:
    """1017-inverted subtree rows of one tier: the stash on an expanded
    row (`_expanded_level_row`) when present, else a framed expansion of
    the raw row with `level_resolver`, else []."""
    key = ("_exec_inverted_critical_effects" if critical
           else "_exec_inverted_effects")
    if isinstance(level_row, dict) and key in level_row:
        return list(level_row.get(key) or [])
    if level_resolver is None or not isinstance(level_row, dict):
        return []
    effects = (_critical_effects(level_row) if critical
               else (level_row.get("effects") or []))
    if not _has_execute_effect(effects):
        return []
    _exp, inverted, _sk = resolve_executed_effects_framed(
        effects, level_resolver,
        parent_spell_id=level_row.get("spell_id"),
        parent_level_id=(level_row.get("level_id")
                         if level_row.get("level_id") is not None
                         else level_row.get("id")),
        critical=critical)
    return inverted


def _self_damage_pricing(level_row: dict, caster_ctx=None,
                         level_resolver=None) -> Tuple[float, int, float]:
    """`(self_damage, self_damage_elem, self_heal)` for a 1017 parent:
    the inverted subtree priced exactly the way `expected_damage` prices
    a normal-frame exec subtree -- strongest tier per element, dominant
    pick, crit EV-blend element-wise at the PARENT level's crit
    probability (the client propagates the parent cast's crit flag into
    the exec cast; the exec caster's own crit stats are the same
    residual 792 already carries). Heal is the normal tier's max, like
    `expected_damage`'s heal.

    Frame: exec caster = parent target, exec victim = parent caster.
    The env applies `self_damage` with the exec caster's power (the
    parent target's power slot) against the parent caster's resist of
    `self_damage_elem`, and `self_heal` at the exec caster's power,
    capped by max_hp. Scalar dominant element, not a per-element
    vector: this base prices every spell (normal execs included) by the
    dominant-element tier rule with scalar power, so a summed vector
    would price the same exec spell higher through 1017 than through
    793/1160. TB/TE-triggered inverted damage is lumped into
    `self_damage` instantly (no self-dot tables this wave; shipped
    direct 1017 exec damage carries no TB/TE trigger)."""
    inv_normal = _inverted_effects(level_row, level_resolver)
    inv_crit = _inverted_effects(level_row, level_resolver, critical=True)
    if not inv_normal and not inv_crit:
        return 0.0, 0, 0.0
    by_elem, heal = _price_effects(inv_normal)
    p = _crit_probability(level_row, caster_ctx)
    if p > 0 and inv_crit:
        crit_by, _crit_heal = _price_effects(inv_crit)
        if crit_by:
            by_elem = _blended_by_elem(by_elem, crit_by, p,
                                       _critical_damage_bonus(caster_ctx))
    if by_elem:
        elem = max(by_elem, key=lambda e: by_elem[e][0])
        return by_elem[elem][0], int(elem), heal
    return 0.0, 0, heal


def _self_state_columns(level_row: dict, level_resolver=None) -> Dict[str, float]:
    """State identity of the 1017-inverted subtree (950 adds / 951 removes
    land on the parent caster, the exec target): last row in shipped
    effect order wins, mirroring `mechanic_columns_jsonl`. Normal tier
    only, like every other state column. Shipped measure (w36 probe over
    the graph, direct branches following all expandable siblings): 12
    parent levels reach a 950 through a 1017 subtree -- enough to carry
    the scatter rather than leave it lumped on the cast target."""
    out = {"state_add_self_id": 0.0, "state_add_self_duration": 0.0,
           "state_remove_self_id": 0.0}
    for eff in _inverted_effects(level_row, level_resolver):
        eid = int(eff.get("effect_id") or eff.get("effectId") or -1)
        if eid in _STATE_ADD_IDS:
            out["state_add_self_id"] = float(eff.get("value") or 0.0)
            out["state_add_self_duration"] = float(eff.get("duration") or 0)
        elif eid in _STATE_REMOVE_IDS:
            out["state_remove_self_id"] = float(eff.get("value") or 0.0)
    return out


def _apply_self_columns(row: dict, level_row: dict, caster_ctx=None,
                        level_resolver=None) -> dict:
    """Copy the 1017 self-damage/self-heal/self-state columns onto a build
    row, in place. Callers gate this on `mech_tables=True` only, exactly
    like the tick/state/summon keys: with `mech_tables=False` the row
    gains no self keys and the tables carry no self columns, while the
    parent damage exclusion (inverted rows never enter normal pricing)
    applies in both modes."""
    dmg, elem, heal = _self_damage_pricing(level_row, caster_ctx,
                                           level_resolver)
    row["self_damage"] = dmg
    row["self_damage_elem"] = elem
    row["self_heal"] = heal
    row.update(_self_state_columns(level_row, level_resolver))
    return row


def spell_row_from_level(level_row: dict, caster_ctx=None, level_resolver=None) -> dict:
    dmg, elem, heal, dmin, dmax = expected_damage(level_row, caster_ctx, level_resolver)
    return {
        "spell_id": level_row["spell_id"],
        "ap": float(level_row.get("ap_cost") or 0),
        "rmin": float(level_row.get("min_range") or 0),
        "rmax": float(level_row.get("range") or 0),
        "damage": dmg,
        "dmg_min": dmin,
        "dmg_max": dmax,
        "heal": heal if dmg == 0 else 0.0,
        "element": elem,
        "ally": dmg == 0 and heal > 0,
    }


def _is_triggered_damage_effect(eff: dict, trigger: str) -> bool:
    """`triggers == trigger`, timed, and a plain damage dice (not a sentinel row)."""
    if str(eff.get("triggers") or "") != trigger:
        return False
    if int(eff.get("duration") or 0) <= 0:
        return False
    eid = eff.get("effect_id")
    if eid not in EFFECT_ELEMENT:
        return False
    lo = eff.get("dice_num") or 0
    hi = eff.get("dice_side") or lo
    if lo >= 10000 or hi >= 100000:
        return False
    return bool(lo or hi)


def _is_tb_damage_effect(eff: dict) -> bool:
    """`triggers == "TB"`, timed, and a plain damage dice (not a sentinel row)."""
    return _is_triggered_damage_effect(eff, "TB")


def _is_te_damage_effect(eff: dict) -> bool:
    """`triggers == "TE"`, timed, and a plain damage dice (not a sentinel row)."""
    return _is_triggered_damage_effect(eff, "TE")


def _damage_effects(level_row: dict) -> List[dict]:
    """Damage-classified effects: the set `expected_damage` prices (and the old
    pure-trigger detector used) -- a roll in `EFFECT_ELEMENT` (damage 96-100
    plus steals 82/91-95) that is not a sentinel/mechanic row. Heal ids and
    effect 1200 are not damage here.
    """
    return _damage_effects_from(level_row.get("effects") or [])


def _partition_damage(level_row: dict, caster_ctx=None,
                      level_resolver=None) -> Optional[Tuple[Tuple[float, int, float, float],
                                                         Optional[Tuple[float, int, int]],
                                                         Optional[Tuple[float, int, int]]]]:
    """Split a level's damage effects by `triggers` in {I, TB, TE}.

    Returns `(instant, tb, te)`: `instant` is `expected_damage`'s
    `(damage, element, dmg_min, dmg_max)` over the `I` partition alone,
    `tb`/`te` are `(per-tick damage, element, duration)` over their partitions
    (`None` when that partition is empty). Each partition prices its effects
    on that partition only, so duplicate same-id rows are tiers within the
    partition (strongest per element, then dominant element) -- never summed,
    and never tiered across partitions. Membership is `EFFECT_ELEMENT`, so
    steal partitions (82, 91-95) tick their damage component; the
    heal-back-to-caster half of a steal is priced apart by
    `_steal_component` (instant partition only).

    Crit blend, per partition: the partition STRUCTURE (which triggers
    exist, their durations, every fallback guard) is determined by the
    NORMAL damage effects exactly as before this channel existed. Pricing
    inside each existing partition then blends element-wise with the crit
    damage effects carrying the same trigger (`load_graph` backfills those
    triggers from the raw class table; crit lists mirror the normal
    partitions on shipped mixed levels). Residuals, stated rather than
    hidden: a crit damage effect whose trigger has no normal partition (or
    no trigger at all) is ignored by partition pricing -- the lumped path
    still blends it -- and a tick partition arms at the NORMAL partition's
    duration even when the crit tick's duration differs (spell 469 level
    2343: normal TB duration 1, crit TB duration 3; the per-tick EV blends,
    the armed timer is the normal one).

    Returns `None` -- stay lumped-instant, zero ticks, exactly the pre-split
    row -- when the level has no damage effects, or any damage effect carries
    a trigger outside {I, TB, TE}, or a TB/TE partition has a
    `duration <= 0`, or durations within one tick partition are non-uniform
    (the shipped TB/TE partitions are uniform, so this is a guard, not a
    shipped path). A level carrying both TB and TE partitions at different
    durations also falls back: the one `spell_duration` column cannot arm two
    timers at two durations (no shipped level carries TB and TE together).

    With `level_resolver`, 792/1160 riders inline per tier before
    partitioning: NORMAL (flag False) sets structure, so an executed
    TB/TE tick creates and prices its partition here; the crit tiers
    blend from the CRIT list expanded at flag True.
    """
    maps = _partition_maps(level_row, caster_ctx, level_resolver)
    if maps is None:
        return None
    instant_by, tb_by, te_by, durations = maps

    def dominant(by_elem):
        if by_elem:
            elem = max(by_elem, key=lambda e: by_elem[e][0])
            dmg, dmin, dmax = by_elem[elem]
            return dmg, int(elem), dmin, dmax
        return 0.0, 0, 0.0, 0.0

    instant = dominant(instant_by)
    tb = None
    if tb_by is not None:
        dmg, elem, _dmin, _dmax = dominant(tb_by)
        tb = (dmg, elem, durations["TB"])
    te = None
    if te_by is not None:
        dmg, elem, _dmin, _dmax = dominant(te_by)
        te = (dmg, elem, durations["TE"])
    return instant, tb, te


def _partition_maps(level_row: dict, caster_ctx=None, level_resolver=None):
    """`(instant_by, tb_by, te_by, durations)` or `None` (stay lumped).

    Each map is the blended per-element pricing of that trigger partition
    alone; `tb_by`/`te_by` are `None` when their partition is empty.
    Shared by the dominant pick (`_partition_damage`) and the per-element
    vectors (`_partition_damage_by_elem`) so the two cannot drift.

    Structure and fallback guards come from the NORMAL damage effects:
    `None` when there are none, when any carries a trigger outside
    {I, TB, TE}, when a TB/TE partition has `duration <= 0` or
    non-uniform durations, or when TB and TE durations differ (the one
    `spell_duration` column cannot arm two durations). Crit blend is per
    partition: each existing partition blends element-wise with the crit
    damage effects carrying the same trigger. Residuals: a crit damage
    effect whose trigger has no normal partition (or none at all) is
    ignored here -- the lumped path still blends it -- and a tick arms at
    the NORMAL partition's duration even when the crit tick's differs
    (spell 469 level 2343: normal TB duration 1, crit TB duration 3).

    With `level_resolver`, 792/1160 riders inline per tier before
    partitioning: NORMAL (flag False) sets structure, so an executed
    TB/TE tick creates and prices its partition here; the crit tiers
    blend from the CRIT list expanded at flag True.
    """
    effects = _damage_effects_from(_expand_effects(
        level_row, level_row.get("effects") or [], level_resolver))
    if not effects:
        return None
    if any(str(eff.get("triggers") or "") not in ("I", "TB", "TE")
           for eff in effects):
        return None
    parts = {trigger: [eff for eff in effects
                       if str(eff.get("triggers") or "") == trigger]
             for trigger in ("I", "TB", "TE")}
    durations: Dict[str, int] = {}
    for trigger in ("TB", "TE"):
        if parts[trigger]:
            ds = {int(eff.get("duration") or 0) for eff in parts[trigger]}
            if len(ds) != 1 or next(iter(ds)) <= 0:
                return None
            durations[trigger] = next(iter(ds))
    if (len(durations) == 2
            and durations["TB"] != durations["TE"]):
        return None

    p = _crit_probability(level_row, caster_ctx)
    crit_parts = {trigger: [] for trigger in ("I", "TB", "TE")}
    if p > 0:
        for eff in _crit_damage_effects(level_row, level_resolver):
            trig = str(eff.get("triggers") or "")
            if trig in crit_parts:
                crit_parts[trig].append(eff)

    def price_map(partition, trigger):
        by, _heal = _price_effects(partition)
        if p > 0 and crit_parts[trigger]:
            crit_by, _crit_heal = _price_effects(crit_parts[trigger])
            if crit_by:
                by = _blended_by_elem(
                    by, crit_by, p, _critical_damage_bonus(caster_ctx))
        return by

    instant_by = price_map(parts["I"], "I")
    tb_by = price_map(parts["TB"], "TB") if parts["TB"] else None
    te_by = price_map(parts["TE"], "TE") if parts["TE"] else None
    return instant_by, tb_by, te_by, durations


def _partition_damage_by_elem(level_row: dict, caster_ctx=None, level_resolver=None):
    """Per-element twin of `_partition_damage` over the same maps.

    Returns `(instant, tb, te)` or `None` under exactly the same guards.
    `instant` is `(vec, dominant_elem, min_vec, max_vec)`; `tb`/`te` are
    `(vec, dominant_elem, duration)` or `None`. Every element's EV is
    kept, so a multi-element tick arms all of its elements.
    """
    maps = _partition_maps(level_row, caster_ctx, level_resolver)
    if maps is None:
        return None
    instant_by, tb_by, te_by, durations = maps
    vec, dmin, dmax, elem = _vec_from_by_elem(instant_by)
    instant = (vec, elem, dmin, dmax)
    tb = None
    if tb_by is not None:
        tvec, _tmin, _tmax, telem = _vec_from_by_elem(tb_by)
        tb = (tvec, telem, durations["TB"])
    te = None
    if te_by is not None:
        tvec, _tmin, _tmax, telem = _vec_from_by_elem(te_by)
        te = (tvec, telem, durations["TE"])
    return instant, tb, te


def _triggered_damage(level_row: dict, trigger: str, caster_ctx=None,
                      level_resolver=None) -> Optional[Tuple[float, int, int]]:
    """`(per_tick_expected_damage, element_idx, duration)` for one partition.

    The level is partitioned by trigger (see `_partition_damage`): the `TB`
    (resp. `TE`) partition prices and ticks even when an `I` partition is also
    present, where the old pure-only detector refused the whole level. Returns
    `None` when that partition is empty or the level falls back to lumped.
    Pure levels give the same tuple the pure-only detector gave: the partition
    is then every damage effect, priced by `expected_damage`'s tier rule.
    """
    split = _partition_damage(level_row, caster_ctx, level_resolver)
    if split is None:
        return None
    if trigger == "TB":
        return split[1]
    if trigger == "TE":
        return split[2]
    return None


def triggered_start_of_turn(level_row: dict, caster_ctx=None,
                            level_resolver=None) -> Optional[Tuple[float, int, int]]:
    """`(per_tick_expected_damage, element_idx, duration)` for the TB partition.

    A mixed I+TB level (spell 469 level 2343: effect 99 `I` dice 11-25
    duration 0 plus effect 99 `TB` dice 10 duration 1) returns its TB
    partition `(10.0, Fire, 1)`; the `I` partition prices the instant hit in
    the row builder. Fallback levels (see `_partition_damage`) return `None`
    and stay lumped on the immediate path.
    """
    return _triggered_damage(level_row, "TB", caster_ctx, level_resolver)


def triggered_end_of_turn(level_row: dict, caster_ctx=None,
                          level_resolver=None) -> Optional[Tuple[float, int, int]]:
    """`(per_tick_expected_damage, element_idx, duration)` for the TE partition.

    End-of-turn twin of `triggered_start_of_turn`. Spell 282 level 1406
    (`Flechette Empoisonnee`, effect 100 dice 1-5, duration 3) is the pure
    shipped witness; spell 1014 level 5536 (effect 97 `I` 26-35 plus effect
    97 `TE` 11-35 duration 2) is the mixed one.
    """
    return _triggered_damage(level_row, "TE", caster_ctx, level_resolver)


def _triggered_heal(level_row: dict, trigger: str, caster_ctx=None,
                    level_resolver=None):
    """`(per_tick_expected_heal, duration)` for one heal trigger partition.

    Mirror of the damage TB/TE partition guards: heal effects (the legacy
    81/108/143 `HEAL_EFFECTS` plus the routed family -- 3005/3007/3009/
    3011/3013/407, w49 bestelemheal) carrying `triggers == trigger` with a
    positive, uniform duration. Shipped counts (raw `class_SpellLevels`):
    TB 89 instances over 25 spells (e.g. spell 728 level 4100, effect 108
    16-20 for 4), TE 5 over 1 (spell 283 level 1411, effect 108 11-40 for
    3). The per-tick EV is the `_price_effects` max-heal rule over the
    partition, normal tier only -- `expected_damage` likewise keeps heal
    on the normal line (the crit blend prices damage only). The routed
    ids price here by direct max-avg (legacy `_price_effects` still only
    counts `HEAL_EFFECTS`, unchanged); on a legacy-id partition the two
    computations are identical. `None` when the partition is empty or its
    durations are non-uniform/non-positive: the heal then stays on the
    lumped instant line exactly as before (fallback, stated not hidden).
    Mech-gated caller only (`_apply_triggered_split`).
    """
    part = [eff for eff in _expand_effects(
                level_row, level_row.get("effects") or [], level_resolver)
            if (eff.get("effect_id") in HEAL_EFFECTS
                or eff.get("effect_id") in HEAL_ROUTED_ELEMENT)
            and str(eff.get("triggers") or "") == trigger]
    if not part:
        return None
    durations = {int(eff.get("duration") or 0) for eff in part}
    # Duration -1 is the client's permanent buff: it ticks every boundary and
    # never expires (2 shipped TB heal rows). 0 is not a timer at all.
    if len(durations) != 1 or next(iter(durations)) == 0:
        return None
    heal = 0.0
    for eff in part:
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue
        avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
        heal = max(heal, avg)
    return heal, next(iter(durations))


def _best_steal_element(level_row: dict) -> int:
    """Element index for a 1207 best-element steal on one level row.

    Template channel (`class_Effects` 1207 "(best-element steal)", like
    1200 "(best element)"): the element is the caster's best/dominant one,
    and row-building carries no caster stats -- `_crit_ctx_from_grade`
    supplies crit bonuses only, and monster grades ship no element stat
    (`class_Monsters` grades carry level/hp/ap/mp/dodges/wisdom/resists/
    agility). The one dominant-element channel a level row itself carries
    is its own damage effects, so 1207 resolves to that row's dominant
    damage element: strongest-per-element tier over the normal effects'
    `EFFECT_ELEMENT` rows (96-100 plus the fixed steals 82/91-95), then the
    argmax -- the same dominant pick `expected_damage` makes. The crit
    list is consulted only when the normal list prices no element.
    Fallback (documented residual): a pure-1207 level (e.g. spell 9591)
    carries no sibling element row, so 1207 prices at element 0 (neutral),
    the same index every pricer's no-element default returns; the amount
    still prices. (The shipped resolver `advisor.spells._best_element_roll`
    takes the caster's focus element and defaults to earth without one --
    a player-build choice row-building cannot make for monster rows.)
    """
    for effects in (level_row.get("effects") or [],
                    _critical_effects(level_row)):
        picked = [eff for eff in (effects or [])
                  if eff.get("effect_id") in EFFECT_ELEMENT
                  and (eff.get("dice_num") or eff.get("dice_side"))]
        by_elem, _heal = _price_effects(picked)
        if by_elem:
            return max(by_elem, key=lambda e: by_elem[e][0])
    return 0


def _steal_component(level_row: dict, caster_ctx=None) -> Tuple[float, int]:
    """`(expected_steal_damage, element_idx)` -- the steal half of a cast.

    The client's preview pays a steal effect's damage and heals the caster by
    half of it, recomputed post-resist (`_computeDamage(i, {extraMultiplier:
    .5})` over `EFFECTS_IDS.STEALING` = {82, 91, 92, 93, 94, 95, 1207}). This
    prices the same component with the damage pricer restricted to the steal
    ids: fixed steals 82/91-95 through `EFFECT_ELEMENT`, and 1207
    best-element under the resolved element of `_best_steal_element`
    (strongest 1207 tier merged into that element's slot) -- strongest tier
    per element, dominant element, crit-blended exactly like the instant
    damage it rides beside. Partition-aware like `_partition_damage`: when
    the level splits by trigger, only the instant (`I`) partition's steals
    heal back (tick steals pay damage per tick with no client-previewed
    heal-back); on a fallback level every steal row is in the lumped instant
    and prices here. `(0.0, 0)` when the level carries no steal row.
    Only called under mech tables (`_apply_family_columns`), so the legacy
    damage column is untouched: 1207 stays out of `EFFECT_ELEMENT`.
    """
    def steals(effects):
        return [eff for eff in (effects or [])
                if eff.get("effect_id") in _STEAL_IDS
                and eff.get("effect_id") in EFFECT_ELEMENT
                and (eff.get("dice_num") or eff.get("dice_side"))]

    def best_steals(effects):
        return [eff for eff in (effects or [])
                if eff.get("effect_id") == _BEST_ELEMENT_STEAL_ID
                and (eff.get("dice_num") or eff.get("dice_side"))]

    def strongest_best(effects):
        """Strongest-tier `(avg, lo, hi)` over 1207 rows, sentinel-guarded
        exactly like `_price_effects` (tiers: duplicate rows, strongest)."""
        best = None
        for eff in effects:
            lo = eff.get("dice_num") or 0
            hi = eff.get("dice_side") or lo
            if lo >= 10000 or hi >= 100000:
                continue
            avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
            if best is None or avg > best[0]:
                best = (avg, float(lo), float(hi))
        return best

    def merge_best(by_elem, effects, elem):
        priced = strongest_best(effects)
        if priced is not None:
            prev = by_elem.get(elem)
            if prev is None or priced[0] > prev[0]:
                by_elem[elem] = priced
        return by_elem

    split = _partition_damage(level_row, caster_ctx)
    if split is not None:
        normal = [eff for eff in steals(level_row.get("effects") or [])
                  if str(eff.get("triggers") or "") == "I"]
        crit = [eff for eff in steals(_critical_effects(level_row))
                if str(eff.get("triggers") or "") == "I"]
        normal_best = [eff for eff in best_steals(level_row.get("effects") or [])
                       if str(eff.get("triggers") or "") == "I"]
        crit_best = [eff for eff in best_steals(_critical_effects(level_row))
                     if str(eff.get("triggers") or "") == "I"]
    else:
        normal = steals(level_row.get("effects") or [])
        crit = steals(_crit_damage_effects(level_row))
        normal_best = best_steals(level_row.get("effects") or [])
        crit_best = best_steals(_critical_effects(level_row))
    if not normal and not normal_best:
        return 0.0, 0
    best_elem = _best_steal_element(level_row)
    by_elem, _heal = _price_effects(normal)
    by_elem = merge_best(by_elem, normal_best, best_elem)
    p = _crit_probability(level_row, caster_ctx)
    if p > 0 and (crit or crit_best):
        crit_by, _crit_heal = _price_effects(crit)
        crit_by = merge_best(crit_by, crit_best, best_elem)
        if crit_by:
            by_elem = _blended_by_elem(by_elem, crit_by, p,
                                       _critical_damage_bonus(caster_ctx))
    if not by_elem:
        return 0.0, 0
    elem = max(by_elem, key=lambda e: by_elem[e][0])
    return by_elem[elem][0], elem


def _strongest_dice_tier(effects):
    """Strongest-tier `(avg, lo, hi)` over dice rows, sentinel-guarded
    exactly like `_price_effects` (tiers: duplicate rows, strongest)."""
    best = None
    for eff in effects:
        lo = eff.get("dice_num") or 0
        hi = eff.get("dice_side") or lo
        if lo >= 10000 or hi >= 100000:
            continue
        avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
        if best is None or avg > best[0]:
            best = (avg, float(lo), float(hi))
    return best


def _best_component(level_row: dict, caster_ctx=None) -> float:
    """`(expected_best_element_damage)` -- the 1200 component's EV.

    Mirror of `_steal_component`'s 1207 half: strongest 1200 tier,
    crit-blended exactly like instant damage (crit bonus only when a
    crit tier exists), partition-aware (instant `I` rows only when the
    level splits by trigger; TB/TE best ticks are not priced -- no
    shipped class level carries a triggered 1200 row). The ELEMENT is
    deliberately not resolved here: row-building carries no per-element
    caster stats to argmax over (see the note at `BEST_DAMAGE_EFFECT_ID`),
    so the amount rides mech-only `spell_best_damage` and the env picks
    the element at cast time from the caster's power slots. Only called
    under mech tables (`_apply_family_columns`): the legacy damage
    column and `expected_damage` stay bit-identical (1200 contributes
    zero there, pinned by test)."""
    def best_rows(effects):
        return [eff for eff in (effects or [])
                if eff.get("effect_id") == BEST_DAMAGE_EFFECT_ID
                and (eff.get("dice_num") or eff.get("dice_side"))]

    split = _partition_damage(level_row, caster_ctx)
    if split is not None:
        normal = [eff for eff in best_rows(level_row.get("effects") or [])
                  if str(eff.get("triggers") or "") == "I"]
        crit = [eff for eff in best_rows(_critical_effects(level_row))
                if str(eff.get("triggers") or "") == "I"]
    else:
        normal = best_rows(level_row.get("effects") or [])
        crit = best_rows(_critical_effects(level_row))
    priced = _strongest_dice_tier(normal)
    if priced is None:
        return 0.0
    p = _crit_probability(level_row, caster_ctx)
    if p > 0:
        crit_priced = _strongest_dice_tier(crit)
        if crit_priced is not None:
            return ((1.0 - p) * priced[0]
                    + p * (crit_priced[0] + _critical_damage_bonus(caster_ctx)))
    return priced[0]


def _heal_routing_component(level_row: dict, caster_ctx=None,
                            level_resolver=None):
    """`(heal_elem, instant_heal_or_None, heal_pct, heal_bonus)` for one
    level row -- the builder half of env's routed heal.

    Flat component: strongest row among `HEAL_ROUTED_ELEMENT` (normal
    tier only, like every heal line here), its env element code, and its
    EV -- or `None` when the row carries no flat heal row, leaving the
    caller's heal column exactly as priced. Partition-aware like the
    instant line `_apply_triggered_split` leaves: when a TB/TE heal
    partition split off (extended `_triggered_heal`), only non-TB/TE
    rows price the instant; on a guard-failed/fallback level every flat
    row stays lumped instant. Pct component: strongest 1109 `dice_num`
    (percent points -- client `e.diceNum * targetEffMax / 100`,
    script.js:86592; `dice_side` is 0 on shipped 1109 rows and is not
    averaged). Bonus: the caster ctx's flat `heals` stat (0 when the
    caster carries none -- every shipped monster grade). Mech-gated
    caller only (`_apply_family_columns`)."""
    effects = _expand_effects(level_row, level_row.get("effects") or [],
                              level_resolver)
    hot = (_triggered_heal(level_row, "TB", caster_ctx, level_resolver)
           or _triggered_heal(level_row, "TE", caster_ctx, level_resolver))

    def instant(eff):
        return not hot or str(eff.get("triggers") or "") not in ("TB", "TE")

    flat = [eff for eff in effects
            if eff.get("effect_id") in HEAL_ROUTED_ELEMENT
            and (eff.get("dice_num") or eff.get("dice_side")) and instant(eff)]
    priced = _strongest_dice_tier(flat)
    tick_elem = None
    if priced is None and hot:
        # Pure TB/TE routed heal (e.g. spell 11221's 3013 tick): no
        # instant row prices, but the HoT arm must still route by the
        # tick partition's element -- strongest routed row overall.
        _tick_rows = [eff for eff in effects
                      if eff.get("effect_id") in HEAL_ROUTED_ELEMENT
                      and (eff.get("dice_num") or eff.get("dice_side"))]
        _tick_priced = _strongest_dice_tier(_tick_rows)
        if _tick_priced is not None:
            tick_elem = 2
            for eff in _tick_rows:
                lo = eff.get("dice_num") or 0
                hi = eff.get("dice_side") or lo
                if lo >= 10000 or hi >= 100000:
                    continue
                avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
                if avg == _tick_priced[0]:
                    tick_elem = HEAL_ROUTED_ELEMENT[int(eff["effect_id"])]
                    break
    if priced is not None:
        # Element of the strongest row (first strongest wins ties, the
        # `_price_effects` tier walk's keep-> rule).
        heal_elem = 2
        for eff in flat:
            lo = eff.get("dice_num") or 0
            hi = eff.get("dice_side") or lo
            if lo >= 10000 or hi >= 100000:
                continue
            avg = (lo + hi) / 2.0 if (lo or hi) else float(eff.get("value") or 0)
            if avg == priced[0]:
                heal_elem = HEAL_ROUTED_ELEMENT[int(eff["effect_id"])]
                break
        instant_heal = priced[0]
    else:
        heal_elem, instant_heal = (tick_elem if tick_elem is not None else 2), None
    heal_pct = 0.0
    for eff in effects:
        if eff.get("effect_id") not in HEAL_PCT_EFFECTS or not instant(eff):
            continue
        lo = eff.get("dice_num") or 0
        if lo >= 10000:
            continue
        heal_pct = max(heal_pct, float(lo))
    heal_bonus = _ctx_stat(caster_ctx, _HEAL_BONUS_KEYS)
    return heal_elem, instant_heal, heal_pct, heal_bonus


def _apply_triggered_split(row: dict, level_row: dict, caster_ctx=None,
                           level_resolver=None) -> dict:
    """Set the mech-table tick columns and the I-only instant on `row` in place.

    Callers gate this on `mech_tables=True` only: with `mech_tables=False` the
    row keeps the lumped instant (TB/TE damage included, never ticking),
    bit-identical to the pre-split fight. Under mech tables a fallback level
    (`_partition_damage` is `None`) likewise keeps its lumped instant apart
    from zero tick columns. A tick partition arms at its own duration
    (the mechanic-max duration across every effect is not used for it); with
    no `I` partition the instant stays zero and the row element is the tick's,
    as the pure channels already did. `heal`/`ally` are left as
    `spell_row_from_level` set them.

    Per-element columns (same gating): `damage_elem` and the two tick
    vectors carry every element's EV from `_partition_damage_by_elem`
    (the lumped `expected_damage_by_elem` vector on a fallback), and the
    scalar companions switch to summed semantics -- `damage` is the sum
    of the instant vector, `dmg_min`/`dmg_max` the summed bounds, the
    tick scalars the summed tick vectors. `element` stays the dominant
    element (the argmax), so `observe`'s element feature and every
    dominant-keyed reader keep their meaning; only the magnitude the
    scalar column carries changes, and only inside a mech-gated pack.
    A mono-element spell's row is unchanged apart from the new keys.
    """
    split = _partition_damage(level_row, caster_ctx, level_resolver)
    tb = split[1] if split is not None else None
    te = split[2] if split is not None else None
    row["triggered_start_of_turn"] = tb[0] if tb else 0.0
    row["triggered_end_of_turn"] = te[0] if te else 0.0
    vec_split = _partition_damage_by_elem(level_row, caster_ctx, level_resolver)
    if vec_split is None:
        vec, _heal, dmin_vec, dmax_vec = expected_damage_by_elem(
            level_row, caster_ctx, level_resolver)
        row["damage_elem"] = vec
        row["triggered_start_of_turn_elem"] = (0.0,) * 5
        row["triggered_end_of_turn_elem"] = (0.0,) * 5
        row["damage"] = sum(vec)
        row["dmg_min"] = sum(dmin_vec)
        row["dmg_max"] = sum(dmax_vec)
    # Heal-over-time twin: TB/TE heal partitions arm timers on the target and
    # pay per tick instead of once now, so a split heal partition leaves the
    # instant line (its EV would otherwise be paid twice -- instantly by
    # `spell_heal` and again per tick). A guard-failed partition (None from
    # `_triggered_heal` with rows present) keeps the lumped instant heal.
    hot_tb = _triggered_heal(level_row, "TB", caster_ctx, level_resolver)
    hot_te = _triggered_heal(level_row, "TE", caster_ctx, level_resolver)
    row["triggered_start_of_turn_heal"] = hot_tb[0] if hot_tb else 0.0
    row["triggered_end_of_turn_heal"] = hot_te[0] if hot_te else 0.0
    if hot_tb or hot_te:
        instant_heal_effects = [
            eff for eff in (level_row.get("effects") or [])
            if eff.get("effect_id") in HEAL_EFFECTS
            and str(eff.get("triggers") or "") not in ("TB", "TE")]
        _by_elem, instant_heal = _price_effects(instant_heal_effects)
        row["heal"] = instant_heal
        # A pure heal-over-time spell (spell 728: TB heal only) has no instant
        # heal line left; it stays an ally cast so the env can land it on the
        # ally it then ticks on -- `ally` was priced off the lumped heal.
        if instant_heal == 0.0 and float(row.get("damage", 0.0)) == 0.0:
            row["ally"] = True
    if split is None:
        if hot_tb or hot_te:
            row["duration"] = float((hot_tb or hot_te)[1])
        return row
    (ivec, elem, dmin_vec, dmax_vec), itb, ite = vec_split
    row["damage_elem"] = ivec
    row["triggered_start_of_turn_elem"] = itb[0] if itb else (0.0,) * 5
    row["triggered_end_of_turn_elem"] = ite[0] if ite else (0.0,) * 5
    row["triggered_start_of_turn"] = sum(row["triggered_start_of_turn_elem"])
    row["triggered_end_of_turn"] = sum(row["triggered_end_of_turn_elem"])
    dmg = sum(ivec)
    row["damage"] = dmg
    row["dmg_min"] = sum(dmin_vec)
    row["dmg_max"] = sum(dmax_vec)
    tick = tb or te
    if dmg > 0:
        row["element"] = elem
    elif tick:
        row["element"] = tick[1]
    if tick:
        # Armed duration is the tick partition's own (both partitions share it
        # when both are present; `_partition_damage` fell back otherwise).
        row["duration"] = float(tick[2])
    elif hot_tb or hot_te:
        # No damage tick to borrow the duration from: the HoT timers arm at
        # their own partition duration. (A level carrying both a damage tick
        # and a heal tick at different durations keeps the damage tick's --
        # no shipped level carries TB damage and TB heal together.)
        row["duration"] = float((hot_tb or hot_te)[1])
    return row


def _rank_damage(row: dict) -> float:
    """Damage used to order a kit: an instant hit plus a fresh poison's first tick.

    `triggered_start_of_turn` / `triggered_end_of_turn` are only present on
    mech-tables rows, where a pure-TB/TE spell's instant `damage` is zeroed, so
    instant+tick reproduces the pre-patch averaged damage exactly; a mixed
    I+tick spell ranks by its I instant plus its first tick. Without mech
    tables the tick keys are absent and this is just `damage`, bit-identical to
    main -- the tick columns enter the ranking only when `mech_tables` set them.
    Under mech tables `damage` itself is the summed per-element EV (see
    `_apply_triggered_split`), so a multi-element spell now ranks by what
    the cast actually pays -- Steamy Pecking (7669) ranks at 18 beside
    Aqueous Pecking (7653), not at its old dominant-only 9.
    """
    return (float(row.get("damage", 0.0))
            + float(row.get("best_damage", 0.0))
            + float(row.get("triggered_start_of_turn", 0.0))
            + float(row.get("triggered_end_of_turn", 0.0))
            + float(row.get("triggered_start_of_turn_heal", 0.0))
            + float(row.get("triggered_end_of_turn_heal", 0.0)))


# Condition-carrying spells compete with damage for the four kit slots. Same retention
# rule as `touch_source.kit`: after damage/heal rank, prefer a spell that also kills,
# displaces or summons. Without it a four-damage kit crowds out the one boss spell that
# carries a mechanic; measured on the shipped monster table, 61 of 357 condition-carrying
# boss species lose at least one condition spell to plain top-4 damage truncation.
# Classification ids come from `mechanic.NAMED_KIND` (kill 141; push 5/1041/1103;
# pull 6/1042/3029; summon 181/1011); AP/MP variations cannot be typed without
# the effects vocabulary.
_KILL_IDS = {141}
# Weapon-hit line: effect 100 is the "(Neutral damage)" id every weapon
# class carries (`advisor/build_effect_map.py`'s curated weapon_damage
# mapping) and the id on capture weapon rows (`is_weapon=True`, spell_id
# 0, e.g. level 10461). No breed book carries it operator-side -- breed
# kits are class spells only -- so an unpinned damage-ranked top-4 always
# crowds the ~5.5-damage weapon row out; the player-kit pin below keeps
# the weapon castable when the kit source actually carries it (harvested
# kits, and the weapon row generate_encounters appends to class kits).
_WEAPON_HIT_IDS = {100}
# 1103 is ACTION_FIGHT_PUSH_NO_DAMAGE ("Pushes back #1 cell(s)", byte-identical
# template to 5); 3029 is ACTION_CHARACTER_PULL_WITH_DAMAGE ("Attracts by #1
# cell(s)"). Both classify in mechanics.NAMED_KIND too; the explicit sets keep
# the columns_jsonl branches correct even on a vocabulary miss. 3029's damage
# half is NOT priced (0-damage pull, negative push column): the client does
# compute it (script.js:86688 push-damage formula, gated by the doesDamage
# flag the pull branch sets from 3029 at :88372), but the amount needs the
# runtime displaced-cell count, the obstacle index, and caster level/push
# bonuses -- none of which a row-build has. Normal pushes (5/1041) are
# unpriced for the same reason; consistency wins over inventing a force.
_PUSH_IDS = {5, 1041, 1103}
_PULL_IDS = {6, 1042, 3029}
# Timer/dispel/clamp families compete for kit slots on retention alone, like
# the positional kinds: 1075 cuts effect durations, 406 removes the effects of
# the spell in its `value`, 132 dispels broadly, 781/782 clamp the holder's
# damage rolls for their duration. All five are physics-only env columns
# (zero damage/heal of their own, modulo rows shipped beside them).
_TIMER_DISPEL_CLAMP_IDS = {1075, 406, 132, 781, 782, 1044, 1035, 1036, 1045}
# 1207 (best-element steal; `class_Effects` "#1{~1~2 to }#2 (best-element
# steal)", category 2 / characteristic 0 / bonusType 0 like 91-95) is in the
# client's STEALING set but has no caster-independent element in
# EFFECT_ELEMENT. `_steal_component` prices it under mech tables only (the
# legacy damage column stays 0, `EFFECT_ELEMENT` unchanged): its element is
# resolved per level row from that row's dominant damage element -- see
# `_best_steal_element`. 1200 "(best element)" damage stays unpriced (no
# steal half, same residual as before).
_STEAL_IDS = {82, 91, 92, 93, 94, 95, 1207}
_BEST_ELEMENT_STEAL_ID = 1207
# 1008 joins 181/1011: its shipped `class_Effects` text is "Summons #1",
# byte-identical to both (see `mechanics.NAMED_KIND`). 180/405 are not here:
# different shipped texts, different semantics, and no species payload priced.
_SUMMON_IDS = {181, 1011, 1008}
# Retention-only summon category for `player_kit_pins` (w49-summonretain):
# 180 "Creates a double of the caster" (Sram 74, the only breed-book carrier)
# and 405 "Kills and replaces with a summon" (no breed-book carrier in the
# shipped census) are summon-shaped casts doctrinally, but price no species
# body -- `_summon_ids`/`_apply_summon_columns` stay on `_SUMMON_IDS` above,
# so a retained double/replace row carries zero summon columns exactly as
# today. Retention only: the pin guarantees the cast is in the kit; the env
# still has no double/replace physics to apply.
_SUMMON_RETENTION_IDS = _SUMMON_IDS | {180, 405}
# Retention-only utility category for `player_kit_pins` /
# `_utility_pin_for_spell_ids` (w49-utilityretain): effect 150 "Makes the
# character invisible" (monster 462's spell 6323, Sram-family invisibility)
# ranks ~0 damage, so the top-`cfg.spells` damage cut always evicted it and
# `spell_invis_duration` read all-zero on kits whose book carried the cast.
# Retention is by effect id alone -- the range-family precedent above (a
# gated-to-zero row still retains, labelled unpriced) -- because the priced
# `invis_duration` column rides the separate w49-invisbuilder chain
# (`mechanics.invis_columns_for_effects`); the predicate is identical on the
# expanded effect rows either way. Teleport/swap and AP/MP/power buffs join
# via their priced columns (`telezone_columns_for_effects`
# teleport_kind/swap, `buff_columns_for_effects` buff_ap/mp/power) -- see
# `_is_utility_effects`.
_INVIS_IDS = {150}
# Shield grants (kind `other` in mechanics; amount rides the explicit id
# set) and priced buff grants (`mechanics.BUFF_EFFECT_IDS`: AP/MP/range/
# power/%resist) compete for kit slots like summons: a priced shield/buff
# is a real cast, not a zero row. Retention only -- ranking stays
# damage/heal-first. The range-modifier family (`mechanics.RANGE_EFFECT_IDS`:
# caster ±117/136/116/135, per-spell 281/294, steal 320, toggles 282/2995)
# joins on the same terms: retention is by effect id, so a gated-to-zero
# caster delta still retains its row labelled unpriced. The
# teleport/swap/carry/throw/zone family (`mechanics.TELEZONE_EFFECT_IDS`:
# teleport 4/1106/1105/1100/1099/2949, swap 8, carry 50, throw 51, trap
# 400, glyphs 401/402/1091, bomb ops 1009/1190/1191, triggers
# 1025/1026, dissipate 2018/2019, aura ids) joins on the same terms --
# carry in particular was live-retention-excluded until this wave (see
# the positional note below): it has no KINDS entry, so its row now
# retains by effect id alone, labelled unpriced in the feature vocab.
_CONDITION_IDS = (_KILL_IDS | _PUSH_IDS | _PULL_IDS | _SUMMON_IDS
                  | _TIMER_DISPEL_CLAMP_IDS | set(SHIELD_EFFECTS)
                  | set(EROSION_EFFECTS) | set(ERODED_EFFECTS)
                  | set(SPLASH_EFFECTS) | set(PARRY_EFFECTS)
                  | set(BUFF_EFFECT_IDS) | set(RANGE_EFFECT_IDS)
                  | set(TELEZONE_EFFECT_IDS))
# State identity by effect id, not by kind: 950's `value` is the state id it
# adds and 951's `value` the id it removes. 952 ("#3 state deactivated", a
# notification -- see mechanics.NAMED_KIND) carries neither.
_STATE_ADD_IDS = {950}
_STATE_REMOVE_IDS = {951}


# Positional kinds compete for kit slots: glyph (400/401/1091), teleport
# (4 and variants) and swap (8) already exist in `mechanics.KINDS`. Their
# retention was ranking-only; since this wave they also price into the
# presence-gated telezone tables (`spell_teleport_kind`/... -- pricing +
# emission only, the env scalar-distance physics still cannot express
# positions/zones, so nothing applies them in `env.step` yet). Carry (50)
# has no KINDS entry (adding one would widen features) and types `other`
# in the vocabulary, so its live retention is by effect id
# (`TELEZONE_EFFECT_IDS` above), never by kind -- the shield/range shape.
_CONDITION_KINDS = {"kill", "push", "pull", "summon", "ap_gain", "ap_loss",
                     "mp_gain", "mp_loss", "glyph", "teleport", "swap"}


def _spell_conditions(level_row: dict, vocab=None, level_resolver=None) -> bool:
    effects = _expand_effects(level_row, level_row.get("effects") or [],
                              level_resolver)
    ids = {int(e.get("effect_id") or e.get("effectId") or -1)
           for e in effects if isinstance(e, dict)}
    if ids & (_CONDITION_IDS - _KILL_IDS):
        return True
    kinds = getattr(vocab if vocab is not None else _mechanic_vocab(), "kind", {}) or {}
    # Kill retention rides the same mask/delay-aware predicate as the
    # `kill` column, enemy-gated (mechanics.effect_prices_kill,
    # require_enemy=True): a summon-only kill (`a`/`P`/`F`-own, e.g.
    # Harpooners 3212 `a,F3287`) no longer retains its kit as a kill
    # condition -- it still retains via its sibling summon effect when
    # it carries one. The vocabulary fallback below drops "kill" so it
    # cannot re-retain one by kind alone (w49-killgate; the rider leg
    # is w49-killpricefix).
    if any(effect_prices_kill(
            e, int(e.get("effect_id") or e.get("effectId") or -1) in _KILL_IDS
            or kinds.get(int(e.get("effect_id") or e.get("effectId") or -1))
            == "kill", mask=level_row.get("masks"), require_enemy=True)
            for e in effects if isinstance(e, dict)):
        return True
    return any(kinds.get(eid) in (_CONDITION_KINDS - {"kill"}) for eid in ids)


def _is_utility_effects(effects) -> bool:
    """Utility retention predicate (w49-utilityretain): one cast carries
    invisibility (effect 150, `_INVIS_IDS` retention), a teleport/swap line
    (priced `teleport_kind != 0` / `swap > 0`), or a positive AP/MP/power
    buff grant (priced `buff_ap`/`buff_mp`/`buff_power > 0` -- power is the
    established power-buff pin's column, reused here so a power row picked
    by that pin also satisfies utility and frees the slot)."""
    effs = [e for e in (effects or []) if isinstance(e, dict)]
    if any(int(e.get("effect_id") or e.get("effectId") or -1) in _INVIS_IDS
           for e in effs):
        return True
    tz = telezone_columns_for_effects(effs)
    if tz["teleport_kind"] != 0 or tz["swap"] > 0:
        return True
    buff = buff_columns_for_effects(effs)
    return buff["buff_ap"] > 0 or buff["buff_mp"] > 0 or buff["buff_power"] > 0


# ------------------------------------------------------------------ mech tables
# `mechanic_columns` (mechanics.py) reads raw-D2O `spelllevels` (camelCase
# keys, a `MechanicVocabulary` from `effects_fr`); `data/game_graph/
# spells.jsonl` carries the *same* effects in repo convention (snake_case
# keys), and one shared vocabulary lives at
# `recon/static/raw/class_Effects.json`. Reading it needs a small adapter,
# NOT a second classifier: kinds come from `MechanicVocabulary`. Dice
# reading is literal in BOTH conventions (client
# `getMinMaxDamageFromRawEffect`, script.js:66221-66234):
# `diceNum`/`diceSide` (`dice_num`/`dice_side`) are the roll MIN/MAX --
# `max = diceSide ? diceSide : diceNum` -- NOT an NdS roll (spell 8's
# earth row is 27-29, EV 28, never 27d29); sentinel rows price 0.
# `_roll_mean` below keeps its separate value-inclusive reading
# (`value + (min + max)/2`, `dice_side == 0` means `max == min`) for the
# AP/MP/duration-cut families, unchanged.
_AP_LOSS, _AP_GAIN = {"ap_loss"}, {"ap_gain"}
_MP_LOSS, _MP_GAIN = {"mp_loss"}, {"mp_gain"}
# AP/MP steal ids (`class_Effects` "Steals #1.. AP/MP", unsigned templates):
# `mechanics.NAMED_KIND` types them ap_loss/mp_loss, so a vocabulary built
# from that table already agrees -- these explicit sets keep the columns
# correct on a vocabulary miss (the _KILL_IDS/_PUSH_IDS precedent above),
# where the kind would otherwise default to "other" and price 0. The
# negative twins 101/168 (AP) and 127/169 (MP) are NOT here: they classify
# by their explicit minus/bonusType and need no id rescue.
_AP_STEAL_IDS, _MP_STEAL_IDS = {84, 440}, {77, 441}


def _roll_mean(effect: dict) -> float:
    lo = float(effect.get("dice_num") or 0.0)
    hi_raw = float(effect.get("dice_side") or 0.0)
    hi = hi_raw if hi_raw > 0 else lo
    return float(effect.get("value") or 0.0) + (lo + hi) / 2.0


# Living Aura family (effects 3055-3079; env AURA_* block): one scalar
# kind slot per cast plus the spawn's priced ring payload. Kind codes
# are env's `_AK_*` values (1 spawn ... 9 dispel); 3059 is the area
# spec riding a spawn (never a kind op of its own) and 3077 ("Changes
# an Aura's effects") has no env kind and no shipped row. One-slot
# precedent (teleport/zone/state): the LAST kind-op row wins for
# kind/duration, the last 3059 row wins for radius/stride/blocks and
# the last 3061 row for delta -- multi-op rows (13573 carries 3069
# then 3065) lump to their last op, the telezone residual shape.
AURA_KIND_BY_EFFECT = {3055: 1.0, 3057: 1.0, 3061: 2.0, 3063: 3.0,
                       3065: 4.0, 3067: 5.0, 3069: 6.0, 3073: 7.0,
                       3075: 8.0, 3079: 9.0}
AURA_SPAWN_EFFECTS = frozenset({3055, 3057})
# Element badges carried as 950 states on spawn rows, mapped to env
# element indices (ELEMENTS order): verified over spells.jsonl --
# every 1334 row's damage lines are 98 (air, idx 4), every 1335 row's
# are 96 (water, idx 3), every 1336 row's are 97 (earth, idx 1).
AURA_STATE_ELEM = {1334: 4.0, 1335: 3.0, 1336: 1.0}
# Heal payload ids beyond `HEAL_EFFECTS`: the elemental/best-element
# "HP restored" variants from class_Effects (3005 air / 3007 water /
# 3009 earth / 3011 neutral / 3013 best) plus 407 (same "(HP restored)"
# wording as 81/143). Only ever priced at an aura ring position --
# the row's own `heal` column keeps the `HEAL_EFFECTS` reading.
AURA_HEAL_EFFECTS = HEAL_EFFECTS | {407, 3005, 3007, 3009, 3011, 3013}


def _aura_roll_ev(effect: dict) -> float:
    """forceMinMax EV of one aura payload effect (jsonl snake_case).

    Mirrors `mechanics._shield_base_roll` exactly: `value + (lo+hi)/2`
    with `hi == lo` when the side is 0 (a fixed roll), sentinel rows
    (`lo >= 10000 or hi >= 100000`) pricing 0 like `_price_effects`.
    """
    lo = float(effect.get("dice_num") or 0.0)
    hi = float(effect.get("dice_side") or 0.0)
    if lo >= 10000 or hi >= 100000:
        return 0.0
    return float(effect.get("value") or 0.0) + (lo + (hi if hi > 0 else lo)) / 2.0


def _aura_columns_for_effects(effects, caster_level=None,
                              caster_max_hp=None) -> Dict[str, object]:
    """Living Aura scalars + priced ring vectors for one level's effects.

    Scalars (env `spell_aura_*`, kind/radius/... columns): kind from
    `AURA_KIND_BY_EFFECT` (last op wins), radius = the 3059 zone size
    verbatim (`zone_radius_of`, `C4` -> 4.0), stride = 3059 `dice_num`,
    blocks = 3059 `value`, delta = 3061 signed `dice_num`, duration =
    the winning kind-op row's own `duration` verbatim (shipped spawns
    carry 0 = permanent as spawned), spell = 0.0 (no aura effect
    carries a payload spell ref; env reads the cast spell itself).
    Elem (env index 0..4, aura rows only -- ordinary rows read the
    neutral 0.0 the env never consults at kind 0), first sourced
    hit wins: 3063 `dice_num`
    when in 0..4 (shipped 1 earth / 3 water / 4 air, agreeing with
    each row's own damage lines), else the 950 element badge
    (`AURA_STATE_ELEM`), else the dominant damage line's element
    (`EFFECT_ELEMENT`, e.g. the 3055 fire rows carry no badge), else
    neutral 0.0 -- never a guessed element.

    Ring vectors (length = this list's length, zero-based at payload
    effect positions): priced only on a spawn row carrying a 3059
    spec, at the client positions `p = 1 + zoneSize + stride*b` for
    `b < blocks` (script.js:87699-702; env `_aura_fire` re-indexes
    the same way). Damage-family effects (`EFFECT_ELEMENT`, the
    `_damage_effects_from` set -- 1200 best-element stays 0 per the
    row-build rule, no caster-stat channel) price `_aura_roll_ev`
    into `aura_ring_dmg[p]`; shield effects price through
    `shield_points_for_effects` (flat `_shield_base_roll`, %HP/%level
    at the caller's caster ctx else 0) and heal-family effects
    (`AURA_HEAL_EFFECTS`) price `_aura_roll_ev` into
    `aura_ring_heal[p]`; everything else prices 0. Crit lines are
    not blended (shield/heal precedent; every shipped spawn level
    carries crit probability 0 and no crit list). The list priced is
    the caller's (exec-expanded in `mechanic_columns_jsonl`): shipped
    spawns carry no 792/1160 riders, so expanded == shipped order.
    """
    effs = [e for e in (effects or []) if isinstance(e, dict)]
    out: Dict[str, object] = {
        "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
        "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
        "aura_stride": 0.0, "aura_blocks": 0.0,
        "aura_ring_dmg": [0.0] * len(effs),
        "aura_ring_heal": [0.0] * len(effs)}
    area = None
    spawn_seen = False
    aura_seen = False
    elem_3063 = None
    elem_state = None
    for effect in effs:
        eid = int(effect.get("effect_id") or -1)
        if eid in AURA_KIND_BY_EFFECT:
            aura_seen = True
            out["aura_kind"] = AURA_KIND_BY_EFFECT[eid]
            out["aura_duration"] = float(effect.get("duration") or 0.0)
            if eid in AURA_SPAWN_EFFECTS:
                spawn_seen = True
        if eid == 3059:
            aura_seen = True
            area = effect
        elif eid == 3061:
            out["aura_delta"] = float(effect.get("dice_num") or 0.0)
        elif eid == 3063:
            dn = int(effect.get("dice_num") or 0)
            elem_3063 = float(dn) if 0 <= dn <= 4 else None
        elif eid == 950:
            badge = AURA_STATE_ELEM.get(int(effect.get("value") or 0))
            if badge is not None:
                elem_state = badge
    if area is not None:
        out["aura_radius"] = float(zone_radius_of(area))
        out["aura_stride"] = float(area.get("dice_num") or 0.0)
        out["aura_blocks"] = float(area.get("value") or 0.0)
    if not aura_seen:
        pass  # elem is aura-row carriage only (zone_elem precedent)
    elif elem_3063 is not None:
        out["aura_elem"] = elem_3063
    elif elem_state is not None:
        out["aura_elem"] = elem_state
    else:
        best_ev, best_elem = -1.0, 0.0
        for effect in effs:
            eid = int(effect.get("effect_id") or -1)
            if eid not in EFFECT_ELEMENT:
                continue
            if not ((effect.get("dice_num") or 0)
                    or (effect.get("dice_side") or 0)):
                continue
            ev = _aura_roll_ev(effect)
            if ev > best_ev:
                best_ev, best_elem = ev, float(EFFECT_ELEMENT[eid])
        out["aura_elem"] = best_elem
    if spawn_seen and area is not None:
        ring_dmg = out["aura_ring_dmg"]
        ring_heal = out["aura_ring_heal"]
        zone_size = int(out["aura_radius"])
        stride = int(out["aura_stride"])
        for b in range(max(int(out["aura_blocks"]), 0)):
            p = 1 + zone_size + stride * b
            if not 0 <= p < len(effs):
                continue
            effect = effs[p]
            eid = int(effect.get("effect_id") or -1)
            if eid in EFFECT_ELEMENT:
                if (effect.get("dice_num") or 0) or (effect.get("dice_side") or 0):
                    ring_dmg[p] += _aura_roll_ev(effect)
            elif eid in SHIELD_EFFECTS:
                ring_heal[p] += shield_points_for_effects(
                    [effect], caster_level, caster_max_hp)
            elif eid in AURA_HEAL_EFFECTS:
                ring_heal[p] += _aura_roll_ev(effect)
    return out


def _mechanic_vocab():
    """`MechanicVocabulary` from the repo's synced `class_Effects` table."""
    import json as _json
    from combat.encounter.mechanics import MechanicVocabulary
    repo_root = Path(__file__).resolve().parent.parent.parent
    root = repo_root.parent / "recon" / "static" / "raw" / "class_Effects.json"
    if not root.is_file():
        return MechanicVocabulary({})
    raw = _json.loads(root.read_text(encoding="utf-8"))
    rows = list(raw.values()) if isinstance(raw, dict) else raw
    keyed = {str(r.get("id") or k): r for k, r in
             (raw.items() if isinstance(raw, dict) else enumerate(rows))}
    return MechanicVocabulary(keyed)


def mechanic_columns_jsonl(level_row: dict, vocab=None,
                           level_resolver=None, caster_level=None,
                           caster_max_hp=None,
                           zone_level_resolver=None) -> Dict[str, float]:
    """kill/push/ap_delta/mp_delta/duration for one `spells.jsonl` level.

    Same five physics columns `mechanic_columns` produces for raw D2O; only the
    key convention and roll expectation differ. Unknown effect ids are `other`.

    Also carries state identity: effect 950's `value`/`duration` as
    `state_add_id`/`state_add_duration`, effect 951's `value` as
    `state_remove_id`. One scalar per level -- when a level carries several
    950/951 rows the last in shipped effect order wins (env applies a cast by
    overwriting its one slot the same way). `state_add_duration` is the 950
    row's own duration verbatim, -1 included, never the mechanic-max above.
    Carrying a state gives no damage rank: `_rank_damage` is untouched.
    The range family rides the same dict (`range_delta` gated on this
    level's `range_can_boost`, `range_spell_delta`/`range_spell`,
    `range_steal`, `range_lock`/`range_lock_spell` ungated -- see
    `mechanics.range_columns_for_effects`). The teleport/zone family
    rides it too (`teleport_kind`/`teleport_ref`, `swap`, `carry`,
    `throw`, `zone_kind`/`zone_radius`/`zone_damage`/`zone_spell`,
    row-only `bomb_count`/`aura` -- see
    `mechanics.telezone_columns_for_effects`); trap/glyph payload
    damage resolves through `zone_level_resolver` when handed one
    (the row builders pass the levels-table resolver there, separate
    from `level_resolver` because their rows arrive exec-expanded and
    re-expanding them here would double-count every rider), else
    through `level_resolver`, else payload damage prices 0. The
    Living Aura family rides it too (`aura_kind`/`aura_radius`/
    `aura_delta`/`aura_elem`/`aura_spell`/`aura_duration`/
    `aura_stride`/`aura_blocks` scalars plus the priced
    `aura_ring_dmg`/`aura_ring_heal` vectors -- see
    `_aura_columns_for_effects`; the row-only `aura` flag above is
    telezone carriage and stays).
    With `level_resolver`, 792/1160 riders inline first, so an executed
    level's kill/push/ap/mp/state columns price on the parent row. State
    attribution is lumped (see `_expanded_level_row`): a 792 exec-caster
    self-state lands on the parent target's columns, the only channel the
    row shape has.
    """
    vocab = vocab if vocab is not None else _mechanic_vocab()
    kinds = getattr(vocab, "kind", {}) or {}
    out = {"kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
           "kill_summoner": 0.0, "push": 0.0, "ap_delta": 0.0, "mp_delta": 0.0,
           "duration": 0.0,
           "state_add_id": 0.0, "state_add_duration": 0.0, "state_remove_id": 0.0,
           # Shield points at build: flat 1040 needs no ctx; %level (2849)
           # reads `caster_level`, %HP (1039) reads `caster_max_hp` -- both
           # resolved by the row builders where the grade/fighter is known.
           # No ctx -> the % families price 0, never a guessed unit.
           "shield_points": shield_points_for_effects(
               level_row.get("effects") or [], caster_level, caster_max_hp),
           "duration_cut": 0.0, "dispel_spell": 0.0, "dispel_all": 0.0,
           "roll_clamp": 0.0, "roll_clamp_duration": 0.0,
           "immunity_spell": 0.0, "immunity_duration": 0.0,
           "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0, "cooldown_set": -1.0,
           "range_delta": 0.0, "range_spell_delta": 0.0, "range_spell": 0.0,
           "range_steal": 0.0, "range_lock": 0.0, "range_lock_spell": 0.0,
           "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
           "carry": 0.0, "throw": 0.0, "zone_kind": 0.0, "zone_radius": 0.0,
           "zone_shape": 0.0, "zone_min_size": 0.0, "zone_width": 0.0,
           "zone_min_width": 0.0, "zone_los": 0.0,
           "zone_damage": 0.0, "zone_spell": 0.0, "bomb_count": 0.0,
           "zone_endturn": 0.0, "zone_duration": 0.0, "zone_elem": 0.0,
           "aura": 0.0,
           "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
           "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
           "aura_stride": 0.0, "aura_blocks": 0.0,
           "aura_ring_dmg": [], "aura_ring_heal": [],
           "test_los": 0.0, "cast_in_line": 0.0,
           "cast_in_diagonal": 0.0,
           "buff_duration": 0.0,
           "erosion_pct": 0.0, "erosion_duration": 0.0,
           "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
           "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
           "parry_trigger_mask": 0.0,
           "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
           "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
           "invis_duration": 0.0}
    expanded = _expand_effects(level_row, level_row.get("effects") or [],
                               level_resolver)
    # Range-modifier family (see `mechanics.range_columns_for_effects`):
    # caster delta gated on THIS level's explicit range_can_boost (backfilled
    # by `load_graph`; absent on a synthetic row prices ungated), per-spell
    # delta / steal / lock toggles ungated. Exec-carried range rows lump
    # onto the parent (the summon attribution residual).
    _range_boost = range_can_boost_of(level_row)
    out.update(range_columns_for_effects(expanded, _range_boost))
    # Teleport/zone family (see `mechanics.telezone_columns_for_effects`):
    # kind/ref/radius/spell off the expanded list; trap/glyph payload
    # damage resolves via `zone_level_resolver` (row builders) or
    # `level_resolver` (direct callers), else prices 0. Exec-carried
    # telezone rows lump onto the parent (the range residual).
    _zone_resolver = zone_level_resolver if zone_level_resolver is not None \
        else level_resolver
    out.update(telezone_columns_for_effects(expanded, _zone_resolver))
    # Heuristic buff columns (see `mechanics.buff_columns_for_effects`):
    # positive AP/MP/range/power/%resist grants off the same expanded list;
    # `buff_shield` rides the expanded shield pricing, `shield_points` above
    # keeps its pre-existing parent-list pricing untouched.
    buff = buff_columns_for_effects(expanded, caster_level, caster_max_hp,
                                    range_can_boost=_range_boost)
    out.update({"buff_ap": buff["buff_ap"], "buff_mp": buff["buff_mp"],
                "buff_power": buff["buff_power"],
                "buff_range": buff["buff_range"],
                "buff_resist": list(buff["buff_resist"]),
                "buff_duration": buff.get("buff_duration", 0.0),
                "buff_shield": buff["buff_shield"]})
    # Erosion bonus (776) off the same expanded list (see
    # `mechanics.erosion_columns_for_effects`); exec-carried rows lump
    # onto the parent (the range/buff attribution residual).
    out.update(erosion_columns_for_effects(expanded))
    # Eroded-HP damage (1092-1096) + shield splash (2850/2851) off the
    # same expanded list, lumped the same way (see
    # `mechanics.eroded_columns_for_effects` /
    # `mechanics.splash_columns_for_effects`).
    out.update(eroded_columns_for_effects(expanded))
    out.update(splash_columns_for_effects(expanded))
    # Parry deltas (160-163) off the same expanded list (see
    # `mechanics.parry_columns_for_effects`); the readiness mask reads
    # each row's backfilled `triggers` field, exec-carried rows lump
    # onto the parent (the same attribution residual).
    out.update(parry_columns_for_effects(expanded))
    # Damage multipliers (2800s/1171-72) off the same expanded list (see
    # `mechanics.multiplier_columns_for_effects`); same lump residual.
    out.update(multiplier_columns_for_effects(expanded))
    # Trigger rules (788-power punishment + 293 charge; see
    # `mechanics.trigger_columns_for_effects`) off the same expanded
    # list, exec-carried rows lumping onto the parent like erosion.
    out.update(trigger_columns_for_effects(expanded))
    # Invisibility armed rounds (150) off the same expanded list (see
    # `mechanics.invis_columns_for_effects`); exec-lump residual alike.
    out.update(invis_columns_for_effects(expanded))
    # Living Aura family off the same expanded list (see
    # `_aura_columns_for_effects`); ring positions index the expanded
    # list, which equals the shipped order on every shipped spawn
    # (no exec riders there -- the telezone lump residual above).
    out.update(_aura_columns_for_effects(expanded, caster_level,
                                         caster_max_hp))
    # Cast-geometry carriage (grid-align): the graph level's own
    # need_los/cast_in_line/cast_in_diagonal fields, never effect-priced
    # (see `mechanics.grid_align_columns_for_level`).
    out.update(grid_align_columns_for_level(level_row))
    for effect in expanded:
        eid = int(effect.get("effect_id") or -1)
        kind = kinds.get(eid) or "other"
        duration = int(effect.get("duration") or 0)
        if duration:
            out["duration"] = max(out["duration"], float(duration))
        # Timer/dispel/clamp families. `dice_num`/`dice_side` here are the
        # jsonl min/max convention: 1075 ships `dice_side` 0 with the signed
        # delta in `dice_num`, so the cut is `value + dice_num` (last row
        # wins, one scalar slot -- see `mechanics.mechanic_columns`). 406's
        # `value` is the originated spell id; 781/782 arm roll clamp for the
        # row's own duration.
        if eid == 1075:
            if int(effect.get("dice_side") or 0):
                out["duration_cut"] = _roll_mean(effect)
            else:
                out["duration_cut"] = (float(effect.get("value") or 0.0)
                                       + float(effect.get("dice_num") or 0.0))
        elif eid == 406:
            out["dispel_spell"] = float(effect.get("value") or 0.0)
        elif eid == 132:
            out["dispel_all"] = 1.0
        elif eid == 781:
            out["roll_clamp"] = -1.0
            out["roll_clamp_duration"] = float(duration)
        elif eid == 782:
            out["roll_clamp"] = 1.0
            out["roll_clamp_duration"] = float(duration)
        elif eid == 1044:
            out["immunity_spell"] = float(effect.get("dice_num") or 0.0)
            out["immunity_duration"] = float(duration)
        elif eid == 1035:
            out["cooldown_mod_spell"] = float(effect.get("dice_num") or 0.0)
            out["cooldown_mod"] = float(effect.get("value") or 0.0)
        elif eid == 1036:
            out["cooldown_mod_spell"] = float(effect.get("dice_num") or 0.0)
            out["cooldown_mod"] = -float(effect.get("value") or 0.0)
        elif eid == 1045:
            out["cooldown_mod_spell"] = float(effect.get("dice_num") or 0.0)
            out["cooldown_set"] = float(effect.get("value") or 0.0)
        if eid in _STATE_ADD_IDS:
            out["state_add_id"] = float(effect.get("value") or 0.0)
            out["state_add_duration"] = float(duration)
        elif eid in _STATE_REMOVE_IDS:
            out["state_remove_id"] = float(effect.get("value") or 0.0)
        amount = _roll_mean(effect)
        if eid in _KILL_IDS or kind == "kill":
            # Mask/delay-aware kill pricing (mechanics.effect_prices_kill,
            # the single shared predicate): enemy-permitting masks only
            # (w49-killgate Design Z) -- summon-replace rows (`a,F3287`
            # &c) price 0, as does an execute rider (792/1160-inlined)
            # without an enemy mask at delay 0 (Double's delayed
            # self-frame 7629 rider). The env gate still decides
            # per-target on priced rows (`A,F<id>` &c).
            if effect_prices_kill(effect, True,
                                  mask=level_row.get("masks"),
                                  require_enemy=True):
                out["kill"] = 1.0
        elif eid in _PUSH_IDS or kind == "push":
            out["push"] += amount
        elif eid in _PULL_IDS or kind == "pull":
            out["push"] -= amount
        elif eid in _AP_STEAL_IDS or kind in _AP_LOSS:
            out["ap_delta"] -= amount
        elif kind in _AP_GAIN:
            out["ap_delta"] += amount
        elif eid in _MP_STEAL_IDS or kind in _MP_LOSS:
            out["mp_delta"] -= amount
        elif kind in _MP_GAIN:
            out["mp_delta"] += amount
    # Env kill-gate columns off the priced kill rows (mechanics.
    # `kill_mask_columns`): priced = classified kill AND
    # `effect_prices_kill`, so an unpriced rider gates nothing.
    out.update(kill_mask_columns(
        expanded,
        lambda e: (int(e.get("effect_id") or -1) in _KILL_IDS
                   or kinds.get(int(e.get("effect_id") or -1)) == "kill")
        and effect_prices_kill(e, True, require_enemy=True)))
    return out


def _apply_limit_columns(row: dict, level_row: dict) -> dict:
    """Copy the shipped cast-limit fields onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the TB/TE tick
    and state keys: with `mech_tables=False` the row gains no limit keys and
    stays bit-identical to the pre-limit fight. Values are the graph level's
    own fields verbatim (`spells.jsonl` snake_case, from `class_SpellLevels`);
    0 (and a negative `global_cooldown`, e.g. -1 on spell 4's levels) means
    unlimited to the env -- see `env.LIMIT_TABLES`.
    """
    row["max_cast_turn"] = float(level_row.get("max_cast_per_turn") or 0)
    row["max_cast_target"] = float(level_row.get("max_cast_per_target") or 0)
    row["max_cast_fight"] = float(level_row.get("max_cast_per_fight") or 0)
    row["initial_cooldown"] = float(level_row.get("initial_cooldown") or 0)
    row["global_cooldown"] = float(level_row.get("global_cooldown") or 0)
    # `min_cast_interval` is backfilled onto graph levels by `load_graph`
    # from the raw class table (the graph carries no column); a level row
    # built any other way reads 0 = no interval, per the client formula.
    row["min_cast_interval"] = float(level_row.get("min_cast_interval") or 0)
def _apply_family_columns(row: dict, level_row: dict, mech: dict,
                          caster_ctx=None) -> dict:
    """Copy the duration-cut / dispel / roll-clamp / steal columns onto a row.

    Callers gate this on `mech_tables=True` only, exactly like the TB/TE tick
    and state keys: off, rows carry none of these keys and the fight is
    bit-identical to the pre-family one. The first five ride `mech` (the
    effect-id reading in `mechanic_columns_jsonl`); the steal pair is priced
    by `_steal_component` because it needs the crit-blend pricer, not a
    vocabulary lookup. None of them feed `_rank_damage` beyond the existing
    condition retention in `_spell_conditions`.
    """
    row["duration_cut"] = mech.get("duration_cut", 0.0)
    row["dispel_spell"] = mech.get("dispel_spell", 0.0)
    row["dispel_all"] = mech.get("dispel_all", 0.0)
    row["roll_clamp"] = mech.get("roll_clamp", 0.0)
    row["roll_clamp_duration"] = mech.get("roll_clamp_duration", 0.0)
    steal_damage, steal_element = _steal_component(level_row, caster_ctx)
    row["steal_damage"] = steal_damage
    row["steal_element"] = float(steal_element)
    # Best-element 1200 + routed-heal components (w49 bestelemheal):
    # amounts only -- the env resolves the element at cast time from the
    # caster's power slots (1200 and the 3013 heal share that pick).
    # The flat heal amount reprices the instant line for the routed ids
    # the legacy `HEAL_EFFECTS` pricer never counted (3005/3007/3009/
    # 3011/3013/407), under the same heal-if-no-damage rule
    # `spell_row_from_level` applies; a pure routed/pct heal row becomes
    # an ally row so the env can land it (a 1109-only row priced heal 0 /
    # ally False before this wave and could never mend). Mech-gated by
    # the caller, exactly like the steal pair above.
    row["best_damage"] = _best_component(level_row, caster_ctx)
    _heal_elem, _instant_heal, _heal_pct, _heal_bonus = \
        _heal_routing_component(level_row, caster_ctx)
    row["heal_elem"] = float(_heal_elem)
    row["heal_pct"] = float(_heal_pct)
    row["heal_bonus"] = float(_heal_bonus)
    if _instant_heal is not None and float(row.get("damage", 0.0)) == 0.0:
        row["heal"] = _instant_heal
    if float(row.get("damage", 0.0)) == 0.0 and (
            float(row.get("heal", 0.0)) > 0.0 or _heal_pct > 0.0):
        row["ally"] = True
    row["immunity_spell"] = mech.get("immunity_spell", 0.0)
    row["immunity_duration"] = mech.get("immunity_duration", 0.0)
    row["cooldown_mod_spell"] = mech.get("cooldown_mod_spell", 0.0)
    row["cooldown_mod"] = mech.get("cooldown_mod", 0.0)
    row["cooldown_set"] = mech.get("cooldown_set", -1.0)
    return row


def _apply_state_columns(row: dict, mech: dict) -> dict:
    """Copy the state-identity columns onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the TB/TE tick
    keys: with `mech_tables=False` the row gains no state keys and stays
    bit-identical to the pre-state fight.
    """
    row["state_add_id"] = mech.get("state_add_id", 0.0)
    row["state_add_duration"] = mech.get("state_add_duration", 0.0)
    row["state_remove_id"] = mech.get("state_remove_id", 0.0)
    return row


def _apply_shield_columns(row: dict, mech: dict) -> dict:
    """Copy the shield amount onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the state
    keys: off, rows carry no shield key and stay bit-identical. A pure
    shield row (no damage, no heal) becomes an ally row -- shipped shield
    masks are caster-side, and a hostile flag would make the cast
    uncastable on the caster's own side in the env. Mixed damage+shield
    rows keep their hostile flag; the env grants that shield half to the
    caster (see env's shield-gain site).
    """
    row["shield_points"] = mech.get("shield_points", 0.0)
    if row["shield_points"] > 0 and row.get("damage", 0.0) == 0 \
            and row.get("heal", 0.0) == 0:
        row["ally"] = True
    return row


def _apply_erosion_columns(row: dict, mech: dict) -> dict:
    """Copy the effect-776 erosion bonus onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the
    shield keys: off, rows carry no erosion keys and stay
    bit-identical. Unlike `_apply_shield_columns` there is NO ally
    flip: the env arms the bonus on the cast's chosen target, shipped
    776 masks run both ways (victim 'A' Pressure-style rows and
    caster-side 'C'/'a' rows in the graph), and no published decode
    picks between them per row -- the row keeps the ally flag
    `spell_row_from_level` priced (hostile unless heal-only), so a
    shipped victim-debuff row arms its victim. The caster-masked
    residual is the repo-wide unresolved mask decode (see the
    `mechanics` module header), stated rather than guessed.
    """
    row["erosion_pct"] = float(mech.get("erosion_pct", 0.0) or 0.0)
    row["erosion_duration"] = float(mech.get("erosion_duration", 0.0) or 0.0)
    return row


def _apply_eroded_columns(row: dict, mech: dict) -> dict:
    """Copy the eroded-HP damage (1092-1096) onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the
    erosion keys: off, rows carry no eroded keys and stay bit-identical.
    No ally flip (the `_apply_erosion_columns` reading): the env pays
    the percent on a landed hostile cast against the target's eroded
    pool, and shipped 1094 masks are victim-side ('a,A').
    """
    row["eroded_pct"] = float(mech.get("eroded_pct", 0.0) or 0.0)
    row["eroded_elem"] = float(mech.get("eroded_elem", 0.0) or 0.0)
    return row


def _apply_splash_columns(row: dict, mech: dict) -> dict:
    """Copy the shield-splash percent (2850/2851) onto a build row.

    Callers gate this on `mech_tables=True` only, exactly like the
    erosion keys. No ally flip: the percent is paid to the caster
    from the damage this cast inflicts, whatever the row's target
    side (shipped splash rows ride damaging casts).
    """
    row["splash_pct"] = float(mech.get("splash_pct", 0.0) or 0.0)
    return row


def _apply_parry_columns(row: dict, mech: dict) -> dict:
    """Copy the AP/MP parry deltas onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the
    erosion keys: off, rows carry no parry keys and stay bit-identical.
    NO ally flip, on the erosion reasoning: the env arms the pool on
    the cast's chosen target, shipped parry masks run both ways
    (2965 `a,A`, Weakness `A`, Magic Protection `a,A`), and no
    published decode picks between them per row -- the row keeps the
    ally flag `spell_row_from_level` priced. Signed deltas ride
    verbatim (160/161 positive, 162/163 negative); the readiness mask
    is 0 on instant rows, so an instant parry arms an inert pool.
    """
    row["parry_ap"] = float(mech.get("parry_ap", 0.0) or 0.0)
    row["parry_mp"] = float(mech.get("parry_mp", 0.0) or 0.0)
    row["parry_duration"] = float(mech.get("parry_duration", 0.0) or 0.0)
    row["parry_trigger_mask"] = float(
        mech.get("parry_trigger_mask", 0.0) or 0.0)
    return row


def _apply_mult_columns(row: dict, mech: dict) -> dict:
    """Copy the damage-multiplier amounts onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the buff
    keys: off, rows carry no mult keys and stay bit-identical. Amounts
    ride `mech` (priced by `mechanics.multiplier_columns_for_effects` in
    `mechanic_columns_jsonl`): signed dealt/received stat deltas per
    channel (melee/distance/weapon/spells/indirect) plus each side's
    armed rounds (-1 permanent verbatim). No ally flip for received-only
    or negative-dealt rows (victim-side debuffs keep their hostile flag;
    the env arms dealt negatives on the target): a pure row carrying a
    POSITIVE dealt grant becomes an ally row, mirroring
    `_apply_buff_columns`, so a self-buff like Exaltation is castable on
    self/allies. Staged as the physics-only `spell_mult_*` tables
    (`env.MULT_TABLES`, never observed).
    """
    row["mult_dealt"] = [float(x) for x in (mech.get("mult_dealt") or [0.0] * 5)]
    row["mult_received"] = [float(x) for x in
                            (mech.get("mult_received") or [0.0] * 5)]
    row["mult_dealt_duration"] = float(mech.get("mult_dealt_duration", 0.0) or 0.0)
    row["mult_received_duration"] = float(
        mech.get("mult_received_duration", 0.0) or 0.0)
    if any(v > 0 for v in row["mult_dealt"]) \
            and row.get("damage", 0.0) == 0 and row.get("heal", 0.0) == 0:
        row["ally"] = True
    return row


def _apply_trigger_columns(row: dict, mech: dict) -> dict:
    """Copy the 788/293 trigger columns onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the
    erosion keys: off, rows carry no trigger keys and stay
    bit-identical. Zero on every non-trigger row; physics-only like
    erosion (`env.TRIGGER_TABLES`, never observed).
    """
    row["punishment_cap"] = float(mech.get("punishment_cap", 0.0) or 0.0)
    row["punishment_duration"] = float(
        mech.get("punishment_duration", 0.0) or 0.0)
    row["charge_basic"] = float(mech.get("charge_basic", 0.0) or 0.0)
    row["charge_spell"] = float(mech.get("charge_spell", 0.0) or 0.0)
    row["charge_duration"] = float(mech.get("charge_duration", 0.0) or 0.0)
    return row


def _apply_invis_columns(row: dict, mech: dict) -> dict:
    """Copy the effect-150 invisibility armed rounds onto a build row.

    Callers gate this on `mech_tables=True` only, exactly like the
    erosion keys: off, rows carry no `invis_duration` key, the staged
    `spell_invis_duration` table is absent, and the env keeps its
    legacy state_add==150 fallback route bit for bit. NO ally flip,
    for the `_apply_erosion_columns` reason: the env arms on the
    cast's chosen target and shipped 150 masks run both ways --
    caster-side self rows (`6145` mask `a`) and hostile rows (`8080`
    mask `A`, duration -1) -- so a pure invisibility row keeps the
    ally flag `spell_row_from_level` priced. (`6145` still becomes
    castable on allies via its priced +MP buff in
    `_apply_buff_columns`, which runs beside this.)
    """
    row["invis_duration"] = float(mech.get("invis_duration", 0.0) or 0.0)
    return row


def _apply_buff_columns(row: dict, mech: dict) -> dict:
    """Copy the heuristic buff amounts onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the shield
    keys: off, rows carry no buff keys and stay bit-identical. A pure buff
    row (no damage, no heal) becomes an ally row, mirroring
    `_apply_shield_columns` -- `spell_row_from_level` ships it
    damage 0 / heal 0 / ally False, which the env would offer only on
    enemies; `heuristic._buff_info` also fixes ally-ness at valuation
    time, but the env mask keys off `spell_ally`. Mixed damage+buff rows
    keep their hostile flag (the heuristic likewise excludes damage-like
    rows from its buff signal). `buff_shield` falls back to the existing
    `shield_points` amount when a mech dict predates the buff keys.
    """
    row["buff_ap"] = float(mech.get("buff_ap", 0.0) or 0.0)
    row["buff_mp"] = float(mech.get("buff_mp", 0.0) or 0.0)
    row["buff_power"] = float(mech.get("buff_power", 0.0) or 0.0)
    row["buff_range"] = float(mech.get("buff_range", 0.0) or 0.0)
    row["buff_resist"] = [float(x) for x in (mech.get("buff_resist") or [0.0] * 5)]
    # Exact buff armed rounds (last priced buff row's duration, -1
    # permanent verbatim -- `-1.0 or 0.0` keeps -1.0): the buff/range
    # pools arm from this when carried, else fall back to `duration`.
    # 0.0 on a row pricing no buff row, so the fallback is preserved.
    row["buff_duration"] = float(mech.get("buff_duration", 0.0) or 0.0)
    row["buff_shield"] = float(mech.get(
        "buff_shield", mech.get("shield_points", 0.0)) or 0.0)
    if (row["buff_ap"] > 0 or row["buff_mp"] > 0 or row["buff_power"] > 0
            or row["buff_range"] > 0 or row["buff_shield"] > 0
            or any(v > 0 for v in row["buff_resist"])) \
            and row.get("damage", 0.0) == 0 and row.get("heal", 0.0) == 0:
        row["ally"] = True
    return row


def _apply_range_columns(row: dict, level_row: dict, mech: dict) -> dict:
    """Copy the range-modifier amounts + the boostability carriage onto a
    build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the buff
    keys: off, rows carry no range keys and stay bit-identical. Amounts
    ride `mech` (priced by `mechanics.range_columns_for_effects` in
    `mechanic_columns_jsonl`, caster delta already gated there on this
    level's explicit `range_can_boost`); `range_can_boost` itself is
    1.0 unless the level explicitly carries False (`load_graph` backfills
    shipped levels from the raw class table, the `touch_source` slot
    rows carry the same float) -- carriage on the row, and staged as the
    `spell_range_can_boost` table by the mech block in `build`.

    Ally flip mirrors `_apply_buff_columns`: a pure row (no damage/heal)
    whose range effect lands caster-side becomes ally -- shipped masks
    are caster-side for the positive/per-spell/toggle families (117 `a`,
    281/294/282 `C`, 2995 `a,A`), so the env offers the cast on the
    caster's own side. A pure steal (320, mask `A`) and a negative caster
    delta (116, mask `A`) never flip: their amounts stay signed/unsigned
    on a hostile row. Residual: mask is not carried per-effect, so a
    hypothetical enemy-targeted 294 would misflip -- no shipped row
    targets one (2737 mask `C`).
    """
    row["range_delta"] = float(mech.get("range_delta", 0.0) or 0.0)
    row["range_spell_delta"] = float(mech.get("range_spell_delta", 0.0) or 0.0)
    row["range_spell"] = float(mech.get("range_spell", 0.0) or 0.0)
    row["range_steal"] = float(mech.get("range_steal", 0.0) or 0.0)
    row["range_lock"] = float(mech.get("range_lock", 0.0) or 0.0)
    row["range_lock_spell"] = float(mech.get("range_lock_spell", 0.0) or 0.0)
    row["range_can_boost"] = 0.0 if range_can_boost_of(level_row) is False \
        else 1.0
    if (row["range_delta"] > 0 or row["range_spell_delta"] != 0
            or row["range_lock"] != 0) \
            and row.get("damage", 0.0) == 0 and row.get("heal", 0.0) == 0:
        row["ally"] = True
    return row


def _apply_telezone_columns(row: dict, mech: dict) -> dict:
    """Copy the teleport/swap/carry/throw/zone amounts onto a build row.

    Callers gate this on `mech_tables=True` only, exactly like the range
    keys: off, rows carry no telezone keys and stay bit-identical.
    Amounts ride `mech` (priced by
    `mechanics.telezone_columns_for_effects` in
    `mechanic_columns_jsonl`, trap/glyph payload damage resolved there
    through the levels resolver). `bomb_count` (signed 1190/1191 count)
    stays row carriage only (no emission table); `aura` (1.0 aura
    rider present) likewise rides the row beside the aura tables
    `_apply_aura_columns` stages below. No ally flip:
    teleport/swap/zone masks land on both sides (`a,A` shipped for the
    teleport variants and 400), so the row keeps `spell_row_from_level`'s
    hostile flag exactly as the pre-wave positional rows did.
    """
    row["teleport_kind"] = float(mech.get("teleport_kind", 0.0) or 0.0)
    row["teleport_ref"] = float(mech.get("teleport_ref", 0.0) or 0.0)
    row["swap"] = float(mech.get("swap", 0.0) or 0.0)
    row["carry"] = float(mech.get("carry", 0.0) or 0.0)
    row["throw"] = float(mech.get("throw", 0.0) or 0.0)
    row["zone_kind"] = float(mech.get("zone_kind", 0.0) or 0.0)
    row["zone_radius"] = float(mech.get("zone_radius", 0.0) or 0.0)
    row["zone_shape"] = float(mech.get("zone_shape", 0.0) or 0.0)
    row["zone_damage"] = float(mech.get("zone_damage", 0.0) or 0.0)
    row["zone_spell"] = float(mech.get("zone_spell", 0.0) or 0.0)
    # Zone timing columns verbatim (`zone_duration` -1 permanent is
    # truthy, so the `or 0.0` keeps it; absent/0.0 reads 0).
    row["zone_endturn"] = float(mech.get("zone_endturn", 0.0) or 0.0)
    row["zone_duration"] = float(mech.get("zone_duration", 0.0) or 0.0)
    row["zone_elem"] = float(mech.get("zone_elem", 0.0) or 0.0)
    row["bomb_count"] = float(mech.get("bomb_count", 0.0) or 0.0)
    row["aura"] = float(mech.get("aura", 0.0) or 0.0)
    return row


def _apply_aura_columns(row: dict, mech: dict) -> dict:
    """Copy the Living Aura scalars + ring vectors onto a build row.

    Callers gate this on `mech_tables=True` only, exactly like the
    telezone keys above: off, rows carry no aura keys and stay
    bit-identical. Amounts ride `mech` (priced by
    `_aura_columns_for_effects` in `mechanic_columns_jsonl`), the ring
    vectors as plain lists over the level's effect positions (staging
    pads them to the adapter's widest shipped spawn list). The
    telezone `aura` flag above stays row carriage beside these.
    Build_dataset carries no `spell_aura_*` registration on this base
    (its Touch rows type only the telezone flag) and the serving
    staging in `plan_value` allocates no aura tables -- both are
    stated follow-ups outside this wave's write-set, so packs built
    here consume the tables and those two paths stay aura-inert.
    """
    for key in ("aura_kind", "aura_radius", "aura_delta", "aura_elem",
                "aura_spell", "aura_duration", "aura_stride",
                "aura_blocks"):
        row[key] = float(mech.get(key, 0.0) or 0.0)
    row["aura_ring_dmg"] = [float(v) for v in (mech.get("aura_ring_dmg")
                                               or [])]
    row["aura_ring_heal"] = [float(v) for v in (mech.get("aura_ring_heal")
                                                or [])]
    return row


def _apply_grid_align(row: dict, level_row: dict, mech: Optional[dict] = None) -> dict:
    """Copy the cast-geometry carriage onto a build row, in place.

    Callers gate this on `mech_tables=True` only, exactly like the range
    keys: off, rows carry no grid-align keys and stay bit-identical.
    Values are the level's own cast-geometry facts (1.0 = the cast
    requires line-of-sight / a straight line / a diagonal), priced by
    `mechanics.grid_align_columns_for_level` into `mech`
    (`mechanic_columns_jsonl` reads the graph spellings need_los /
    cast_in_line / cast_in_diagonal; a mech dict predating the keys
    falls back to the level row's own fields, raw or graph spelling).
    No ally flip: alignment constrains geometry, not the target side.
    """
    mech = mech or {}
    grid = grid_align_columns_for_level(level_row)
    for key in ("test_los", "cast_in_line", "cast_in_diagonal"):
        row[key] = float(mech.get(key, grid.get(key, 0.0)) or 0.0)
    return row


def _pick_level(levels: Dict[int, dict], spell_id: int, ref_level: int) -> Optional[dict]:
    """The level `_rows_for_spell_ids` casts for `spell_id` at `ref_level`.

    The client's own stored-order rule (`Spell#setLevelByPlayerLevel`,
    client/beautified/script.js:65359-65366, mirrored from
    build_dataset `_client_level_pick` at 97a88fd): walk the spell's
    levels in stored order; at the first level whose
    `min_player_level` exceeds `ref_level`, take the PREVIOUS stored
    level (`setLevel(i)` resolves to index `i - 1`, :65376); when no
    level exceeds, take the last stored level. Stored order here is
    the `levels` dict insertion order filtered by spell, which
    `load_graph` builds in spells.jsonl `levels` list order -- client
    order, never sorted (sorting breaks the non-monotonic spells
    2429/2519/2532). On the monotonic breed tier patterns
    (`[b, b, b, b, b+50, b+100]`) this is last-of-tie among eligible
    levels, where the old first-tie `max` priced the wrong row.
    First-exceeding at index 0 has no previous level (the client's
    `setLevel(0)` is invalid there); build_dataset's pre-existing
    fallback -- the first row -- is kept. `None` when the spell has
    no level in the graph. Shared with summon pricing so a summoned
    species' kit is levelled exactly the way a fielded kit is -- one
    level-selection rule, not two (BD/live summon parity pins this).
    """
    cands = [lv for lv in levels.values() if lv["spell_id"] == spell_id]
    if not cands:
        return None
    ref_level = int(ref_level or 0)
    for i, lv in enumerate(cands):
        if int(lv.get("min_player_level") or 0) > ref_level:
            return cands[i - 1] if i else cands[0]
    return cands[-1]


def _summon_ids(level_row: dict, level_resolver=None) -> List[int]:
    """Species ids a level summons: `dice_num` of every 181/1011/1008 row, in
    shipped effect order, duplicates kept (one row per body is the touch
    reading this mirrors -- see `_summon_line`). With `level_resolver`,
    summons carried by executed spells (792/1160) inline too -- lumped to
    the parent caster's row/env pool regardless of exec caster (see
    `_expanded_level_row` for the 792 residual)."""
    return [int(eff.get("dice_num") or eff.get("diceNum") or 0)
            for eff in _expand_effects(level_row, level_row.get("effects") or [],
                                       level_resolver)
            if int(eff.get("effect_id") or eff.get("effectId") or -1) in _SUMMON_IDS]


def _summon_line(level_row: dict, summoner_level: int, monsters: Dict[int, dict],
                 levels: Dict[int, dict]) -> Tuple[float, float, float]:
    """`(bodies, hp_each, damage_each)` for one summon cast -- the live-graph
    mirror of `touch_source.TouchData.summon_line`, which `build_dataset`
    emits for the Touch corpus. Callers gate this on `mech_tables=True` only,
    exactly like the TB/TE tick and state keys: off, rows carry no summon keys
    and the fight is bit-identical to the pre-summon one.

    Bodies: the count of summon rows whose species resolves in `monsters`
    (touch's `real` filter: id > 0 and a published monster). INHERITED
    ASSUMPTION, not a shipped fact: `bodies=len(rows)` is not provable from the
    shipped tables alone. Spell 318 carries five rows of five different
    species per level and spells 41/218 carry one row whose `dice_side`
    climbs 1..6 across spell levels, so the same tables equally fit
    `dice_side` being a grade/variant selector rather than a body count.
    `dice_side` is ignored here exactly as `touch_source` ignores it, and the
    homogenisation below is a known residual carried over from that path --
    do not present either as proven.

    HP/damage are homogenised to the FIRST resolved species (`real[0]`):
    nearest grade to the summoner's level by absolute level distance
    (first-minimum tie-break, as `touch_source`'s `min`), that grade's
    `life_points`, and the strongest plain damage line of that species' kit
    at that grade's level. Multi-species casts are therefore priced as bodies
    of the first species -- spell 318's five species all price as 992.

    Recursion guard: damage is priced from PLAIN rows only --
    `spell_row_from_level` on the `_pick_level` level of each kit spell,
    never via `_rows_for_spell_ids`. The row builder would re-enter summon
    pricing for the species' own summon spells (a species summoning a species
    summoning itself is a shipped shape, not a hypothetical), and its
    retention sort, TB/TE split and vocabulary reload are all irrelevant to a
    damage maximum. A kit summon row therefore contributes only its plain
    damage (usually 0) and its own summons are never priced: depth is 1 by
    construction, no cap flag needed. Execute-spell riders are likewise not
    expanded in this kit-damage max (plain rows only, as above) -- a kit
    spell whose damage arrives only via 792/1160 still prices 0 here; the
    PARENT row's own summon columns do inline exec-carried summons via
    `_expanded_level_row` at row-build. A species with no resolvable kit --
    monster 237 "Living Bag", whose only spell id is the sentinel
    4294967297 -- prices damage 0 with HP intact, as touch records it.
    """
    real = [mid for mid in _summon_ids(level_row) if mid > 0 and mid in monsters]
    if not real:
        return 0.0, 0.0, 0.0
    species = monsters[real[0]] or {}
    grades = species.get("grades") or []
    if not grades:
        return 0.0, 0.0, 0.0
    nearest = min(grades, key=lambda g: abs(int(g.get("level") or 0) - int(summoner_level)))
    ref_level = int(nearest.get("level") or summoner_level)
    # Summoned species are monsters: no crit grade fields shipped (bonus 0).
    crit_ctx = _crit_ctx_from_grade(nearest)
    damage = 0.0
    for sid in species.get("spell_ids") or []:
        lv = _pick_level(levels, int(sid), ref_level)
        if lv is not None:
            damage = max(damage, float(spell_row_from_level(lv, crit_ctx)["damage"]))
    return float(len(real)), float(nearest.get("life_points") or 0.0), float(damage)


def _apply_summon_columns(row: dict, level_row: dict, summoner_level: int,
                          monsters: Dict[int, dict], levels: Dict[int, dict]) -> dict:
    """Copy the summon columns onto a build row, in place (see `_summon_line`
    for the pricing, the bodies assumption and the recursion guard)."""
    bodies, hp_each, dmg_each = _summon_line(level_row, summoner_level, monsters, levels)
    row["summon_bodies"] = bodies
    row["summon_hp"] = hp_each
    row["summon_damage"] = dmg_each
    return row


# Canonical mech-emission staging, shared with the live serving path
# (`combat.plan_value`): table key -> row key for every scalar `[B, N, S]`
# column `FightAdapter.build` emits under `mech_tables=True` (the block at
# the `if self.mech_tables:` staging in `build`), in that block's emission
# order. Rows are the priced dicts the `_apply_*_columns` helpers and
# `spell_row_from_level` build (`kill/push/...`, `state_add_id/...`,
# `shield_points`, `buff_ap/...`, `summon_bodies/...`, `max_cast_turn/...`,
# `duration_cut/...`, `self_damage/...`, `dmg_min/dmg_max`), so a serving
# caller copies adapter-priced rows through this one mapping instead of
# re-deriving keys or re-pricing. `spell_ids` is staged the same way in
# `build` (outside the mech block) and rides along here.
MECH_TABLE_ROW_KEYS: Tuple[Tuple[str, str], ...] = (
    ("spell_dmg_min", "dmg_min"),
    ("spell_dmg_max", "dmg_max"),
    ("spell_kill", "kill"),
    ("spell_push", "push"),
    ("spell_ap_delta", "ap_delta"),
    ("spell_mp_delta", "mp_delta"),
    ("spell_duration", "duration"),
    ("spell_triggered_start_of_turn", "triggered_start_of_turn"),
    ("spell_triggered_end_of_turn", "triggered_end_of_turn"),
    ("spell_state_add", "state_add_id"),
    ("spell_state_remove", "state_remove_id"),
    ("spell_state_duration", "state_add_duration"),
    ("spell_shield", "shield_points"),
    ("spell_erosion_pct", "erosion_pct"),
    ("spell_erosion_duration", "erosion_duration"),
    ("spell_eroded_pct", "eroded_pct"),
    ("spell_eroded_elem", "eroded_elem"),
    ("spell_splash_pct", "splash_pct"),
    ("spell_parry_ap", "parry_ap"),
    ("spell_parry_mp", "parry_mp"),
    ("spell_parry_duration", "parry_duration"),
    ("spell_parry_trigger_mask", "parry_trigger_mask"),
    ("spell_mult_dealt_duration", "mult_dealt_duration"),
    ("spell_mult_received_duration", "mult_received_duration"),
    ("spell_punishment_cap", "punishment_cap"),
    ("spell_punishment_duration", "punishment_duration"),
    ("spell_charge_basic", "charge_basic"),
    ("spell_charge_spell", "charge_spell"),
    ("spell_charge_duration", "charge_duration"),
    ("spell_invis_duration", "invis_duration"),
    ("spell_buff_ap", "buff_ap"),
    ("spell_buff_mp", "buff_mp"),
    ("spell_buff_power", "buff_power"),
    ("spell_buff_range", "buff_range"),
    ("spell_buff_shield", "buff_shield"),
    ("spell_buff_duration", "buff_duration"),
    ("spell_summon_bodies", "summon_bodies"),
    ("spell_summon_hp", "summon_hp"),
    ("spell_summon_damage", "summon_damage"),
    ("spell_max_cast_turn", "max_cast_turn"),
    ("spell_max_cast_target", "max_cast_target"),
    ("spell_max_cast_fight", "max_cast_fight"),
    ("spell_initial_cooldown", "initial_cooldown"),
    ("spell_global_cooldown", "global_cooldown"),
    ("spell_min_cast_interval", "min_cast_interval"),
    ("spell_duration_cut", "duration_cut"),
    ("spell_dispel_spell", "dispel_spell"),
    ("spell_dispel_all", "dispel_all"),
    ("spell_roll_clamp", "roll_clamp"),
    ("spell_roll_clamp_duration", "roll_clamp_duration"),
    ("spell_steal_damage", "steal_damage"),
    ("spell_steal_element", "steal_element"),
    ("spell_best_damage", "best_damage"),
    ("spell_heal_elem", "heal_elem"),
    ("spell_heal_pct", "heal_pct"),
    ("spell_heal_bonus", "heal_bonus"),
    ("spell_triggered_start_of_turn_heal", "triggered_start_of_turn_heal"),
    ("spell_triggered_end_of_turn_heal", "triggered_end_of_turn_heal"),
    ("spell_immunity_spell", "immunity_spell"),
    ("spell_immunity_duration", "immunity_duration"),
    ("spell_cooldown_mod_spell", "cooldown_mod_spell"),
    ("spell_cooldown_mod", "cooldown_mod"),
    ("spell_cooldown_set", "cooldown_set"),
    ("spell_self_damage", "self_damage"),
    ("spell_self_damage_elem", "self_damage_elem"),
    ("spell_self_heal", "self_heal"),
    ("spell_range_delta", "range_delta"),
    ("spell_range_spell_delta", "range_spell_delta"),
    ("spell_range_spell", "range_spell"),
    ("spell_range_steal", "range_steal"),
    ("spell_range_lock", "range_lock"),
    ("spell_range_lock_spell", "range_lock_spell"),
    ("spell_range_can_boost", "range_can_boost"),
    ("spell_teleport_kind", "teleport_kind"),
    ("spell_teleport_ref", "teleport_ref"),
    ("spell_swap", "swap"),
    ("spell_carry", "carry"),
    ("spell_throw", "throw"),
    ("spell_zone_kind", "zone_kind"),
    ("spell_zone_radius", "zone_radius"),
    ("spell_zone_shape", "zone_shape"),
    ("spell_zone_damage", "zone_damage"),
    ("spell_zone_spell", "zone_spell"),
    ("spell_zone_endturn", "zone_endturn"),
    ("spell_zone_duration", "zone_duration"),
    ("spell_zone_elem", "zone_elem"),
    ("spell_test_los", "test_los"),
    ("spell_cast_in_line", "cast_in_line"),
    ("spell_cast_in_diagonal", "cast_in_diagonal"),
    ("spell_aura_kind", "aura_kind"),
    ("spell_aura_radius", "aura_radius"),
    ("spell_aura_delta", "aura_delta"),
    ("spell_aura_elem", "aura_elem"),
    ("spell_aura_spell", "aura_spell"),
    ("spell_aura_duration", "aura_duration"),
    ("spell_aura_stride", "aura_stride"),
    ("spell_aura_blocks", "aura_blocks"),
)

#: Per-element `[B, N, S, 5]` twin of `MECH_TABLE_ROW_KEYS`, same contract.
MECH_ELEM_TABLE_ROW_KEYS: Tuple[Tuple[str, str], ...] = (
    ("spell_mult_dealt", "mult_dealt"),
    ("spell_mult_received", "mult_received"),
    ("spell_buff_resist", "buff_resist"),
    ("spell_damage_elem", "damage_elem"),
    ("spell_triggered_start_of_turn_elem", "triggered_start_of_turn_elem"),
    ("spell_triggered_end_of_turn_elem", "triggered_end_of_turn_elem"),
)

#: Aura ring `[B, N, S, R]` twin (R = adapter widest shipped spawn
#: payload list, see `FightAdapter._aura_ring_r`): same row-key
#: contract, staged by `build` itself (the vector width is dynamic,
#: so the scalar/elem serving maps in `plan_value` cannot carry it).
MECH_RING_TABLE_ROW_KEYS: Tuple[Tuple[str, str], ...] = (
    ("spell_aura_ring_dmg", "aura_ring_dmg"),
    ("spell_aura_ring_heal", "aura_ring_heal"),
)

#: Scalar default for a mech table whose row carries no value. Every column
#: is 0 (absent column == no effect) except `spell_cooldown_set`, whose
#: build default is -1 ("no set" -- see `_apply_family_columns`), and
#: `spell_range_can_boost`, whose carriage default is 1.0 (only an
#: explicit False on the level gates -- see `_apply_range_columns`).
MECH_TABLE_DEFAULTS: Dict[str, float] = {"spell_cooldown_set": -1.0,
                                         "spell_range_can_boost": 1.0}


def _matcher_float(value: object) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _matcher_positive(value: object) -> Optional[float]:
    number = _matcher_float(value)
    return number if number is not None and number > 0 else None


def _actor_spawn_key(actor: dict):
    """Tracker key for one raw actor: its `id`, else a name-tagged key.

    Id-less captures (single-foe polls in practice) still track across
    builds by name; the tuple tag keeps a name from colliding with a
    numeric/string id of an unrelated actor.
    """
    fid = actor.get("id")
    if fid is not None and not isinstance(fid, bool):
        return fid
    name = actor.get("name")
    return ("name", name) if name else None


def _first_seen_spawn_hp(spawn_hp_by_id: Optional[Dict[object, float]],
                         key: object, hp_value: object) -> Optional[float]:
    """First positive hp sighting for `key`, recorded on first sight only.

    With no tracker (or no usable key) this sighting IS the first sight,
    so its hp is returned statelessly. A missing/non-positive sighting
    never overwrites -- nor invents -- a recorded value.
    """
    current = _matcher_positive(hp_value)
    if spawn_hp_by_id is None or key is None or isinstance(key, bool):
        return current
    try:
        if key not in spawn_hp_by_id and current is not None:
            spawn_hp_by_id[key] = current
        return spawn_hp_by_id.get(key, current)  # type: ignore[arg-type]
    except TypeError:  # unhashable key: stateless first sight
        return current


def _raw_resist_vector(raw: object) -> Optional[List[Optional[float]]]:
    """Published resist vector (None elements unconstrained), or None.

    Publication is presence of a value, never its magnitude: all-zero
    grades are real in `monsters.jsonl` (3009 of 14203), so an explicit
    all-zero dict/list sends zeros while an absent/empty one sends
    nothing.
    """
    vec: List[Optional[float]] = [None] * len(ELEMENTS)
    published = False
    if isinstance(raw, dict):
        for key, value in raw.items():
            name = str(key).strip().lower()
            for suffix in ("_percent", "_res", "_resistance"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            if name not in ELEMENTS:
                continue
            number = _matcher_float(value)
            if number is not None:
                vec[ELEMENTS.index(name)] = number
                published = True
    elif isinstance(raw, (list, tuple)):
        for idx, value in enumerate(raw[: len(ELEMENTS)]):
            number = _matcher_float(value)
            if number is not None:
                vec[idx] = number
                published = True
    return vec if published else None


def _actor_resist_vector(actor: dict) -> Optional[List[Optional[float]]]:
    for key in ("resist_percent", "res", "resists", "resist"):
        if actor.get(key) is not None:
            return _raw_resist_vector(actor.get(key))
    return None


def _actor_spell_ids(actor: dict) -> List[int]:
    """Published spell ids on a raw actor dict: its `spell_ids` list when
    non-empty, else ids off any `spells` descriptors it carries."""
    ids: List[int] = []

    def add(value: object) -> None:
        if value is None or isinstance(value, bool):
            return
        try:
            ids.append(int(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass

    raw = actor.get("spell_ids")
    if isinstance(raw, (list, tuple, set)):
        for value in raw:
            add(value)
    if ids:
        return ids
    spells = actor.get("spells")
    if isinstance(spells, (list, tuple)):
        for spell in spells:
            if isinstance(spell, dict):
                for key in ("spell_id", "spellId", "spell", "id"):
                    if key in spell:
                        add(spell.get(key))
                        break
            elif isinstance(spell, (int, float)) and not isinstance(
                    spell, bool):
                add(spell)
            else:
                for attr in ("spell_id", "spellId", "spell", "id"):
                    if hasattr(spell, attr):
                        add(getattr(spell, attr))
                        break
    return ids


# --- matcher damage profile: observed-damage threading + two-phase pricing --
# `monster_match.resolve` damage semantics (landed): casts may carry observed
# damage (`damage`/`dealt`/`observed_damage`/`loss`/`mean`), grouped per spell
# to a median; a profile `expected_damage` map (per candidate
# `{monster_id: {spell_id: expected}}`) keeps only candidates whose expected
# value lies within +/-40% of the median, failing open to the pre-damage set.
# The caller (here) prices expectations; `monster_match` never prices itself.
# Observed shapes threaded in: per-cast `dealt` rows from
# `combat.live_data._fight_actions` attribution, and the aggregated
# `observed_damage` slots `live_data.build_from_boards` publishes
# (`{spell_id, hits, total, mean, ...}`, keyed `name|level|spell_id` in the
# dict form). Damage-free sources return damage-free casts byte-identically.
_DAMAGE_CAST_KEYS = ("damage", "dealt", "observed_damage", "loss", "mean")

#: Serving-path enemy power constant (`FightAdapter.build` and
#: `plan_value._fill_encounter` both write 10 into the enemy power slot:
#: harvested `permanent_damage_percent` on every live_fights2 fighter).
#: Used only when neither the actor nor the profile publishes a power.
_DEFAULT_ENEMY_POWER = 10.0


def _damage_value_of_row(row: dict) -> Optional[float]:
    """Positive observed damage off one cast/slot dict, else None.

    Precedence mirrors `monster_match._item_damage` (the cast keys), with
    the aggregated-slot fallback `total / hits` when no mean-like key is
    present. Non-positive values carry no constraint (a shielded/zero hit
    publishes no attribution), matching `monster_match`.
    """
    for key in _DAMAGE_CAST_KEYS:
        if key in row:
            number = _matcher_float(row.get(key))
            if number is not None and number > 0:
                return number
    total = _matcher_float(row.get("total"))
    hits = _matcher_float(row.get("hits"))
    if total is not None and hits is not None and total > 0 and hits > 0:
        return total / hits
    return None


def _row_spell_id(row: dict) -> Optional[int]:
    for key in ("spell_id", "spellId", "spell", "id"):
        if key in row:
            number = _matcher_float(row.get(key))
            return int(number) if number is not None else None
    return None


def _damage_lists_from_source(source) -> Dict[int, List[float]]:
    """`{spell_id: [observed damages]}` from any published damage shape.

    Absorbs single cast/slot dicts, lists of casts or aggregated slots,
    and `{spell_id: damage | [damages] | slot-dict}` maps (including
    `live_data`'s `name|level|spell_id` slot keys). Junk and
    non-positive values are skipped; an unrecognized shape yields `{}`.
    """
    out: Dict[int, List[float]] = {}

    def add(sid, value) -> None:
        if sid is None or value is None or isinstance(value, bool):
            return
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if number > 0:
            out.setdefault(int(sid), []).append(number)

    def add_row(row) -> None:
        if not isinstance(row, dict):
            return
        add(_row_spell_id(row), _damage_value_of_row(row))

    def add_value(sid, value) -> None:
        if isinstance(value, dict):
            number = _damage_value_of_row(value)
            add(sid if number is not None else _row_spell_id(value), number)
        elif isinstance(value, (list, tuple)):
            for item in value:
                add_value(sid, item)
        else:
            add(sid, value)

    try:
        if isinstance(source, dict):
            if _row_spell_id(source) is not None and (
                    any(key in source for key in _DAMAGE_CAST_KEYS)
                    or "total" in source):
                add_row(source)
            else:
                for key, value in source.items():
                    sid = _matcher_float(key)
                    if sid is None and isinstance(key, str) and "|" in key:
                        sid = _matcher_float(key.rsplit("|", 1)[-1])
                    add_value(int(sid) if sid is not None else None, value)
        elif isinstance(source, (list, tuple, set)):
            for row in source:
                add_row(row)
    except Exception:  # noqa: BLE001 - junk damage sources constrain nothing
        return out
    return out


def _damage_lists_from_sources(sources) -> Dict[int, List[float]]:
    """Merge `_damage_lists_from_source` over several sources, in order."""
    merged: Dict[int, List[float]] = {}
    for source in sources or ():
        if source is None:
            continue
        for sid, values in _damage_lists_from_source(source).items():
            merged.setdefault(sid, []).extend(values)
    return merged


def _casts_with_observed_damage(spell_ids, damage_lists) -> List[dict]:
    """Casts for `monster_match`: `dealt` folded in when damage is known.

    With no usable damage the output is exactly the historical
    damage-free `[{"spell_id": sid}, ...]`. With damage, each observed
    value becomes its own cast (so `monster_match` medians real per-cast
    rolls), and damage-only spells (attributed casts the published kit
    list never carried) append after the kit ids.
    """
    ids = list(spell_ids or ())
    if not damage_lists:
        return [{"spell_id": sid} for sid in ids]
    casts: List[dict] = []
    seen = set()
    for sid in ids:
        if sid is None or isinstance(sid, bool):
            continue
        try:
            sid = int(sid)
        except (TypeError, ValueError):
            continue
        seen.add(sid)
        values = damage_lists.get(sid)
        if values:
            casts.extend({"spell_id": sid, "dealt": float(value)}
                         for value in values)
        else:
            casts.append({"spell_id": sid})
    for sid, values in damage_lists.items():
        if sid not in seen and values:
            casts.extend({"spell_id": sid, "dealt": float(value)}
                         for value in values)
    return casts


def _casts_damage_spells(casts) -> List[int]:
    """Spell ids carrying positive observed damage, in first-seen order."""
    out: List[int] = []
    seen = set()
    try:
        items = list(casts) if casts is not None else []
    except TypeError:
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = _row_spell_id(item)
        if sid is None or sid in seen:
            continue
        if _damage_value_of_row(item) is not None:
            seen.add(sid)
            out.append(sid)
    return out


def _pricing_grade(grades, profile: dict) -> dict:
    """The candidate grade `monster_match` phase 1 matched, for pricing.

    First grade (shipped order) satisfying every present profile field
    (`life_points` vs `max_hp`/`spawn_hp`, level, AP/MP maxima, resists),
    else the closest-HP grade (`grade_for_hp`). `{}` when no grades ship.
    """
    grades = [g for g in (grades or []) if isinstance(g, dict)]
    if not grades:
        return {}
    profile = profile or {}
    max_hp = _matcher_positive(profile.get("max_hp")
                               or profile.get("life_points"))
    spawn_hp = _matcher_positive(profile.get("spawn_hp"))
    level_want = _matcher_positive(profile.get("level"))
    ap_want = _matcher_positive(profile.get("ap_max")
                                or profile.get("max_ap")
                                or profile.get("action_points"))
    mp_want = _matcher_positive(profile.get("mp_max")
                                or profile.get("max_mp")
                                or profile.get("movement_points"))
    res_want = profile.get("res")
    res_vec: List[Optional[float]] = [None] * len(ELEMENTS)
    if isinstance(res_want, (list, tuple)) and len(res_want) == len(ELEMENTS):
        res_vec = [_matcher_float(value) for value in res_want]
    for grade in grades:
        life = _matcher_float(grade.get("life_points"))
        if max_hp is not None and life != max_hp:
            continue
        if max_hp is None and spawn_hp is not None and (
                life is None or life < spawn_hp):
            continue
        if level_want is not None and _matcher_float(
                grade.get("level")) != level_want:
            continue
        if ap_want is not None and _matcher_float(
                grade.get("action_points")) != ap_want:
            continue
        if mp_want is not None and _matcher_float(
                grade.get("movement_points")) != mp_want:
            continue
        matched = True
        for idx, name in enumerate(ELEMENTS):
            if res_vec[idx] is not None and _matcher_float(
                    grade.get(f"{name}_res")) != res_vec[idx]:
                matched = False
                break
        if matched:
            return grade
    return grade_for_hp(grades, int(max_hp or spawn_hp or 0))


def _expected_damage_map(candidates, damage_spells, profile, monsters,
                         levels, target_resists,
                         caster_power) -> Dict[int, Dict[int, float]]:
    """`{monster_id: {spell_id: expected post-resist damage}}` by pricing.

    The dice/crit EV comes from the existing row pricers -- the same
    `_expanded_level_row` + per-element EV `_rows_for_spell_ids` uses
    (`expected_damage_by_elem`, the multi-element twin of
    `spell_row_from_level`'s dominant-only price: a real multi-element
    cast pays every element, so the dominant pick underprices it by the
    summed elements). The post-resist application mirrors the env's
    per-element formula (`floor(dmg * (100+power)/100 * (100-res)/100)`):
    caster power is the candidate's published context (default the
    serving paths' enemy-power constant), resists are the TARGET's
    (the player the monster hits), never the candidate's own defensive
    resists. Levels pick per candidate grade (`_pick_level` at the
    matched grade's level / crit ctx from that grade), exactly like the
    rows `FightAdapter.build` fields for that monster. Fail-open per
    spell and per candidate: any pricing failure omits that entry.
    """
    out: Dict[int, Dict[int, float]] = {}
    if not candidates or not damage_spells or not levels:
        return out
    profile = profile or {}
    power = _matcher_float(caster_power)
    if power is None:
        power = _DEFAULT_ENEMY_POWER
    res_vec = _raw_resist_vector(target_resists)
    res_eff = [float(res_vec[idx]) if res_vec is not None
               and res_vec[idx] is not None else 0.0
               for idx in range(len(ELEMENTS))]
    level_resolver = _level_resolver_for(levels)
    for mid in candidates:
        try:
            row = (monsters or {}).get(mid) or {}
            grade = _pricing_grade(row.get("grades") or [], profile)
        except Exception:  # noqa: BLE001 - unpriceable candidate: omit it
            continue
        ref_level = int(_matcher_positive(grade.get("level"))
                        or _matcher_positive(profile.get("level")) or 1)
        caster_ctx = _crit_ctx_from_grade(grade)
        per: Dict[int, float] = {}
        for sid in damage_spells:
            try:
                lv = _pick_level(levels, int(sid), ref_level)
                if lv is None:
                    continue
                lvx = _expanded_level_row(lv, level_resolver)
                vec, _heal, _dmin, _dmax = expected_damage_by_elem(
                    lvx, caster_ctx)
                total = 0.0
                for elem, base in enumerate(vec):
                    if not base or base <= 0:
                        continue
                    factor = ((100.0 + power) / 100.0
                              * (100.0 - res_eff[elem]) / 100.0)
                    if factor > 0:
                        total += float(int(float(base) * factor))
                if total > 0:
                    per[int(sid)] = float(total)
            except Exception:  # noqa: BLE001 - unpriceable spell: omit it
                continue
        if per:
            out[int(mid)] = per
    return out


#: Lazily loaded `(levels, monsters)` for damage pricing when the caller
#: supplies neither (the `plan_value` path passes `monsters=None`). The
#: adapter primes it from its own graph in `__init__` so the build path
#: never reloads the shipped tables just to price a candidate.
_DAMAGE_GRAPH_CACHE = None


def _damage_pricing_graph():
    global _DAMAGE_GRAPH_CACHE
    if _DAMAGE_GRAPH_CACHE is None:
        try:
            levels, monsters, _names, _multi = load_graph()
            _DAMAGE_GRAPH_CACHE = (levels, monsters)
        except Exception:  # noqa: BLE001 - no graph: pricing is a no-op
            _DAMAGE_GRAPH_CACHE = (None, None)
    return _DAMAGE_GRAPH_CACHE


def _identity_profile(actor: dict,
                      grade: Optional[dict],
                      spawn_hp_by_id: Optional[Dict[object, float]] = None
                      ) -> Dict[str, object]:
    """`monster_match` profile for one enemy actor: published fields only.

    Raw actor/payload maxima win (`max_hp`/`life_points`, `max_ap`/
    `ap_max`/`action_points`, `level`, published resists/dodges); the
    graph grade supplies a field only when the actor publishes none.
    A missing grade therefore yields a raw-only profile. Never sources
    the observation spec arrays built in `FightAdapter.build` (their
    documented fills -- actor hp as max_hp, current-or-6 ap, zero
    resists -- are sentinels under the matcher's tolerance-0 exact
    grade constraints) and never falls back to current `ap`/`mp`.

    The one current-hp use is `spawn_hp`: when no max_hp publishes
    (actor nor grade), the first-seen hp recorded in `spawn_hp_by_id`
    (see `_first_seen_spawn_hp`) feeds the matcher's necessary
    condition `life_points >= spawn_hp`. Recording happens on every
    call -- even when a published max_hp suppresses the key -- so a
    later poll that loses max_hp still sends the original sighting.
    With no tracker, this call's hp is the first sight by definition.
    """
    grade = grade or {}
    profile: Dict[str, object] = {}
    max_hp = (_matcher_positive(actor.get("max_hp"))
              or _matcher_positive(actor.get("life_points"))
              or _matcher_positive(grade.get("life_points")))
    spawn_hp = _first_seen_spawn_hp(spawn_hp_by_id,
                                    _actor_spawn_key(actor),
                                    actor.get("hp"))
    if max_hp is not None:
        profile["max_hp"] = max_hp
    elif spawn_hp is not None:
        profile["spawn_hp"] = spawn_hp
    level = (_matcher_positive(actor.get("level"))
             or _matcher_positive(grade.get("level")))
    if level is not None:
        profile["level"] = level
    vec: List[Optional[float]] = [None] * len(ELEMENTS)
    for idx, name in enumerate(ELEMENTS):
        number = _matcher_float(grade.get(f"{name}_res"))
        if number is not None:
            vec[idx] = number
    raw_vec = _actor_resist_vector(actor)
    if raw_vec is not None:
        for idx, value in enumerate(raw_vec):
            if value is not None:
                vec[idx] = value
    if any(value is not None for value in vec):
        profile["res"] = vec
    ap_max = (_matcher_positive(actor.get("max_ap"))
              or _matcher_positive(actor.get("ap_max"))
              or _matcher_positive(actor.get("action_points"))
              or _matcher_positive(grade.get("action_points"))
              or _matcher_positive(grade.get("ap_max"))
              or _matcher_positive(grade.get("max_ap")))
    if ap_max is not None:
        profile["ap_max"] = ap_max
    mp_max = (_matcher_positive(actor.get("max_mp"))
              or _matcher_positive(actor.get("mp_max"))
              or _matcher_positive(actor.get("movement_points"))
              or _matcher_positive(grade.get("movement_points"))
              or _matcher_positive(grade.get("mp_max"))
              or _matcher_positive(grade.get("max_mp")))
    if mp_max is not None:
        profile["mp_max"] = mp_max
    for profile_key, keys, grade_key in (
            ("ap_dodge", ("ap_dodge", "pa_dodge", "apDodge"), "pa_dodge"),
            ("mp_dodge", ("mp_dodge", "pm_dodge", "mpDodge"), "pm_dodge")):
        for source, source_keys in ((actor, keys), (grade, (grade_key,))):
            number = None
            for key in source_keys:
                if source.get(key) is not None:
                    number = _matcher_float(source.get(key))
                    break
            if number is not None:
                profile[profile_key] = int(number)
                break
    if actor.get("name"):
        profile["name"] = actor.get("name")
    # Damage-pricing context only (unknown to `monster_match` phase 1,
    # which ignores it): a published caster power prices phase-2
    # expectations; absent/powerless actors send no key, preserving the
    # historical profile byte for byte.
    for key in ("caster_power", "power", "permanent_damage_percent"):
        if actor.get(key) is not None:
            number = _matcher_float(actor.get(key))
            if number is not None:
                profile["caster_power"] = number
            break
    return profile


def boss_spec_columns(casts_by_slot: Dict[int, object],
                      profiles_by_slot: Dict[int, dict],
                      n_actors: int,
                      monsters: Optional[Dict[int, dict]] = None,
                      levels: Optional[Dict[int, dict]] = None,
                      target_resists=None
                      ) -> Dict[str, np.ndarray]:
    """Boss identity columns for one board, or `{}` when unresolved.

    `casts_by_slot` / `profiles_by_slot` map actor slot -> observed casts /
    observable stat block for `combat.encounter.monster_match.resolve`
    (its contract: `resolve(casts, profile) -> {"monster_id": ...}`).
    The import is lazy and total: a missing module (the identity worker's
    file lands in a parallel worktree) or a raising resolver means
    "unresolved", never a crashed build/allocation -- the caller then
    keeps its legacy spec bit for bit.

    Two-phase damage disambiguation (the shared serving path: both
    `plan_value._boss_columns` and `FightAdapter.build` resolve through
    here, with their historical four-argument call unchanged): phase 1
    is the resolve above on the casts+profile exactly as before. Only
    when phase 1 leaves several candidates AND the casts carry observed
    damage (`dealt`/`mean`/...) does phase 2 price each candidate's
    damaging spells (`_expected_damage_map`, post-resist vs the target
    resist context -- profile `target_res`, else the `target_resists`
    argument, else zeros -- at the candidate's caster-power context)
    and re-resolve with `expected_damage` added to a profile copy.
    Pricing is fail-open everywhere: an exception, an empty candidate
    set, missing grade/level data, or an empty priced map leaves the
    phase-1 result standing. With damage-free casts this function makes
    exactly the one historical resolve call per slot.

    On a resolution the fragment carries batched `[1, n_actors]` spec
    arrays: `monster_id` (0 = unresolved slot) and `boss`, plus the
    `boss_rules.columns_for` rule block (`rule_kind/rule_p1/rule_p2/
    rule_p3`) when a resolved monster is a boss or carries a nonzero
    rule -- emitting an all-zero rule block for an ordinary resolved
    trash monster would widen every board to the boss layout for no
    rule, so the widening is gated on the boss actually being there.
    """
    try:
        from combat.encounter.monster_match import resolve
    except Exception:  # noqa: BLE001 - absent module == unresolved, by contract
        return {}

    def resolved_id(result) -> Optional[int]:
        def as_int(value) -> Optional[int]:
            if isinstance(value, bool) or value is None:
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        if isinstance(result, dict):
            return as_int(result.get("monster_id"))
        if isinstance(result, (int, float)):
            return as_int(result)
        return as_int(getattr(result, "monster_id", None))

    def candidate_ids(result) -> List[int]:
        def as_int(value) -> Optional[int]:
            if isinstance(value, bool) or value is None:
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        if isinstance(result, dict):
            raw = result.get("candidates")
            if isinstance(raw, (list, tuple)):
                out = [mid for mid in (as_int(v) for v in raw)
                       if mid is not None]
                if out:
                    return out
            single = resolved_id(result)
            return [single] if single else []
        single = resolved_id(result)
        return [single] if single else []

    ids = [0] * int(n_actors)
    any_resolved = False
    for slot, profile in (profiles_by_slot or {}).items():
        slot = int(slot)
        if not 0 <= slot < len(ids):
            continue
        slot_casts = casts_by_slot.get(slot, ())
        try:
            result = resolve(slot_casts, profile or {})
        except Exception:  # noqa: BLE001 - a raising resolver resolves nothing
            result = None
        mid = resolved_id(result)
        if mid is None:
            # Phase 2 (damage): only a multi-candidate phase 1 with
            # observed damage on the casts can narrow further. Every
            # failure below leaves phase 1 standing (still unresolved).
            candidates = candidate_ids(result)
            damage_spells = _casts_damage_spells(slot_casts)
            if len(candidates) > 1 and damage_spells:
                prof = profile if isinstance(profile, dict) else {}
                expected: Dict[int, Dict[int, float]] = {}
                try:
                    price_levels = levels
                    price_monsters = monsters
                    if price_levels is None or price_monsters is None:
                        cached_levels, cached_monsters = \
                            _damage_pricing_graph()
                        if price_levels is None:
                            price_levels = cached_levels
                        if price_monsters is None:
                            price_monsters = cached_monsters
                    tgt_res = prof.get("target_res", target_resists)
                    caster_power = prof.get("caster_power")
                    expected = _expected_damage_map(
                        candidates, damage_spells, prof, price_monsters,
                        price_levels, tgt_res, caster_power)
                except Exception:  # noqa: BLE001 - pricing fault: phase 1 stands
                    expected = {}
                if expected:
                    try:
                        result2 = resolve(
                            slot_casts,
                            {**prof, "expected_damage": expected})
                    except Exception:  # noqa: BLE001 - phase-1 result stands
                        result2 = None
                    if candidate_ids(result2):
                        mid = resolved_id(result2)
        if mid:
            ids[slot] = mid
            any_resolved = True
    if not any_resolved:
        return {}
    try:
        from combat.encounter import boss_rules
        cols = boss_rules.columns_for(ids, int(n_actors))
    except Exception:  # noqa: BLE001 - identity stands even if the rule table is unreadable
        cols = {"rule_kind": np.zeros(int(n_actors), dtype=np.int32),
                "rule_p1": np.zeros(int(n_actors), dtype=np.float32),
                "rule_p2": np.zeros(int(n_actors), dtype=np.float32),
                "rule_p3": np.zeros(int(n_actors), dtype=np.float32)}
    boss = np.zeros(int(n_actors), dtype=bool)
    for slot, mid in enumerate(ids):
        row = (monsters or {}).get(mid) if mid else None
        boss[slot] = bool((row or {}).get("is_boss")
                          or (row or {}).get("is_mini_boss")
                          or int(cols["rule_kind"][slot]) != 0)
    out: Dict[str, np.ndarray] = {
        "monster_id": np.asarray(ids, dtype=np.int32)[None, :],
        "boss": boss[None, :],
    }
    if bool(boss.any()):
        for key in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
            out[key] = np.asarray(cols[key])[None, :]
    return out


def grade_for_hp(grades: List[dict], hp: int) -> dict:
    if not grades:
        return {}
    exact = [g for g in grades if g.get("life_points") == hp]
    if exact:
        return exact[0]
    return min(grades, key=lambda g: abs((g.get("life_points") or 0) - hp))


def grade_for_claim(grades: List[dict], grade_no) -> dict:
    """The exact grade row numbered `grade_no`, else `{}`.

    A generator-claimed identity (`claimed_monster_id`/`claimed_grade`
    on the fighter -- generate_encounters stamps the row it sampled)
    beats hp re-resolution: `life_points` collides across grades of one
    species (603 grades 4 and 5 both sit at 1700), so first-exact-hp
    stamps a different grade's resists (w52 audit: 25 boss actors),
    and same-name variants re-resolve to the wrong species entirely
    (3988 by name lands on variant 4603: 4 more actors). The claimed
    `(monster_id, grade)` row is the grade the board itself claims
    (its `level`/`hp` columns are that row's), so emission follows it
    verbatim instead of re-resolving.
    """
    if grade_no is None:
        return {}
    for g in grades or []:
        if isinstance(g, dict) and g.get("grade") == grade_no:
            return g
    return {}


class FightAdapter:
    def __init__(self, cfg: Config, mech_tables: bool = False, monsters_full_path=None):
        self.cfg = cfg
        self.mech_tables = bool(mech_tables)
        (self.levels, self.monsters, self.name_to_id,
         self.names_to_ids) = load_graph(monsters_full_path)
        self.assumptions: List[str] = []
        # Per-instance first-seen hp (actor id -> hp), the default
        # tracker for `build` polls on this adapter. Lives until
        # `reset_spawn_hp_tracking`, a new adapter, or a caller-supplied
        # dict taking over; `replay_segment` always passes a fresh
        # per-segment dict instead, so segments never inherit it.
        self._spawn_hp_by_id: Dict[object, float] = {}
        # Learned enemy kits (observed live casts union static lists): static
        # class_Monsters spell lists are incomplete vs behavior (measured:
        # 12 of 24 observed (monster,spell) pairs absent from static kits).
        self.learned_kits: Dict[str, List[int]] = {}
        learned_path = GG / "enemy_kits_learned.jsonl"
        if learned_path.is_file():
            for line in learned_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.learned_kits[r["name"]] = r.get("union_spell_ids") or []
        # Prime the damage-pricing graph cache with this adapter's own
        # graph (same dict objects row-building prices from, synthetic
        # level insertions included) so `boss_spec_columns` phase-2
        # pricing on the build path never reloads the shipped tables.
        global _DAMAGE_GRAPH_CACHE
        if _DAMAGE_GRAPH_CACHE is None:
            _DAMAGE_GRAPH_CACHE = (self.levels, self.monsters)
        # Aura ring width: the widest shipped spawn payload list
        # (13 effects over spells.jsonl 3055/3057 levels, verified at
        # emission time), constant per adapter so every mech pack
        # stacks at one R. Floor 1 keeps the env ring gather safe on
        # an aura-free graph; staging truncates longer lists to it.
        _spawn_lens = [
            len(lv.get("effects") or [])
            for lv in self.levels.values()
            if any(isinstance(e, dict)
                   and int(e.get("effect_id") or e.get("effectId") or -1)
                   in AURA_SPAWN_EFFECTS
                   for e in (lv.get("effects") or []))]
        self._aura_ring_r = max([1] + _spawn_lens)

    def reset_spawn_hp_tracking(self) -> None:
        """Clear this adapter's first-seen-hp dict (new fight)."""
        tracker = getattr(self, "_spawn_hp_by_id", None)
        if isinstance(tracker, dict):
            tracker.clear()

    def resolve_actor(self, name, hp=None) -> Optional[int]:
        """Monster id for an actor display name, or `None` if unresolved.

        The English dataset map (`name_to_id`, last-row-wins) is consulted
        first, with one exception: an incumbent with no grade at `hp`
        yields to a fr/en/es multimap candidate with an exact-hp grade
        (see `resolve_monster_id`). Only on a miss does the multimap
        (`names_to_ids`, loaded once in `__init__`) apply outright. With
        multiple fallback candidates the winner is the one whose closest
        graph grade `life_points` is nearest `hp` (the `grade_for_hp`
        notion), ties to the lowest id; a single candidate ignores `hp`.
        Delegates to the module-level `resolve_monster_id`, which the
        offline kit tools share.
        """
        return resolve_monster_id(name, hp, self.name_to_id,
                                  self.names_to_ids, self.monsters)

    def _enemy_grade(self, actor):
        """`(monster_id, grade)` for one enemy fighter.

        A generator-claimed identity wins (`claimed_monster_id` +
        `claimed_grade` on the fighter, stamped by
        generate_encounters from the exact monsters.jsonl row it
        sampled): that `(monster_id, grade)` row verbatim, so pack
        resists/wisdom/dodges are the claimed grade's even when
        `life_points` collides across grades or the display name is
        shared by a variant species. A claimed species whose grade
        number is absent/stale stays on the claimed species with the
        nearest-hp grade. Unclaimed fighters (live captures) keep the
        legacy name + closest-hp resolution.
        """
        claimed_mid = actor.get("claimed_monster_id")
        if claimed_mid is not None:
            try:
                claimed_mid = int(claimed_mid)
            except (TypeError, ValueError):
                claimed_mid = None
        if claimed_mid is not None and claimed_mid in self.monsters:
            grades = (self.monsters.get(claimed_mid) or {}).get("grades") or []
            row = grade_for_claim(grades, actor.get("claimed_grade"))
            if row:
                return claimed_mid, row
            return claimed_mid, grade_for_hp(grades, actor.get("hp") or 0)
        mid = self.resolve_actor(actor.get("name"), actor.get("hp") or 0)
        mon = self.monsters.get(mid) if mid is not None else None
        return mid, grade_for_hp((mon or {}).get("grades") or [],
                                 actor.get("hp") or 0)

    def _rows_for_spell_ids(self, spell_ids: List[int], ref_level: int,
                            caster_ctx=None, caster_max_hp=None) -> List[dict]:
        rows = []
        picked = []   # (row, has_condition)
        vocab = _mechanic_vocab()
        # Execute-spell riders (792/1160) inline at row-build (see
        # `_expanded_level_row`): built from the CURRENT levels table so
        # synthetic levels inserted by tests resolve too. Damage/mech
        # columns price from the expanded level in both mech modes -- the
        # executed spell's damage is ordinary cast damage, like the crit
        # blend -- while the split/state/summon KEYS stay mech-gated.
        level_resolver = _level_resolver_for(self.levels)
        for sid in spell_ids:
            lv = _pick_level(self.levels, sid, ref_level)
            if lv is None:
                continue
            lvx = _expanded_level_row(lv, level_resolver)
            row = spell_row_from_level(lvx, caster_ctx)
            mech = mechanic_columns_jsonl(lvx, vocab,
                                          caster_level=ref_level,
                                          caster_max_hp=caster_max_hp,
                                          zone_level_resolver=level_resolver)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "duration": mech["duration"],
                        "kill_creatures": mech["kill_creatures"],
                        "kill_enemy": mech["kill_enemy"],
                        "kill_summoner": mech["kill_summoner"]})
            if self.mech_tables:
                # Split by trigger (I instant / TB tick / TE tick); only here --
                # mech_tables=False above keeps the lumped row, exec riders
                # included, without tick/state/summon keys.
                _apply_triggered_split(row, lvx, caster_ctx)
                _apply_state_columns(row, mech)
                _apply_shield_columns(row, mech)
                _apply_erosion_columns(row, mech)
                _apply_eroded_columns(row, mech)
                _apply_splash_columns(row, mech)
                _apply_parry_columns(row, mech)
                _apply_mult_columns(row, mech)
                _apply_trigger_columns(row, mech)
                _apply_invis_columns(row, mech)
                _apply_buff_columns(row, mech)
                _apply_range_columns(row, lv, mech)
                _apply_telezone_columns(row, mech)
                _apply_aura_columns(row, mech)
                _apply_grid_align(row, lv, mech)
                _apply_limit_columns(row, lv)
                _apply_family_columns(row, lv, mech, caster_ctx)
                _apply_self_columns(row, lvx, caster_ctx)
                # Summoner level on this path is the `ref_level` the caller
                # passed: for enemies, the selected grade's level.
                _apply_summon_columns(row, lvx, ref_level, self.monsters, self.levels)
            picked.append((row, _spell_conditions(lvx)))
        picked.sort(key=lambda rc: (-_rank_damage(rc[0]), -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def player_kit_pins(self, player_spells: List[dict]) -> List[int]:
        """Retention pins for the player slot (slot 0):
        [kill?, heal?, summon?, weapon?, power-buff?, utility?].

        Kit policy (tools/generate_encounters.py passes the result as
        `pins={0: ...}` into `build`; enemy slots never receive these
        pins): within the `cfg.spells` cap, one slot is guaranteed to
        each mechanic the class book carries at this kit's picked
        levels --

          * kill: a spell whose expanded (792/1160 rider-inlined) level
            carries an ENEMY-ELIGIBLE priced kill row
            (`mechanics.effect_prices_kill` with `require_enemy=True` --
            the mask must permit an opposing actor, and executed riders
            additionally need delay 0; 141 is the only `NAMED_KIND` kill
            id). Summon-only kills (`a`/`P`/`F`-own, e.g. Harpooners
            3212 `a,F3287`) price `spell_kill=0` (w49-killgate Design Z:
            the client category gate rejects opposing actors for them,
            pools aside) and no longer pin AS KILLS; a DIRECT
            restricted 141 additionally gates the summon pin below
            (w49-foldfix -- execute-rider 141s exempt);
          * heal: a spell whose RAW heal (`expected_damage`'s heal,
            before `spell_row_from_level` zeroes it on any spell that
            also deals damage) is > 0. Mixed heal+damage spells count
            as heal-retained here even though their priced row carries
            `heal=0` -- selection must not rank them 0; a pure heal
            (damage == 0) is preferred when the book has one, because
            its row really carries the heal column;
          * summon: a spell whose expanded level carries a summon
            effect (`_SUMMON_RETENTION_IDS`: the `_SUMMON_IDS` set
            `_summon_ids` prices bodies from, plus the retention-only
            double/replace ids 180/405 -- Sram's double, spell 74, is
            summon-retained here while pricing no body, see
            `_SUMMON_RETENTION_IDS`), unless it also carries a direct
            creature/summoner-restricted 141 (`kill_enemy=0` priced
            equivalent: eniripsa 5471, foggernaut 3212 -- w49-foldfix pin
            gate below; execute-rider 141s do not restrict);
          * weapon: the weapon-hit spell -- a capture row flagged
            `is_weapon`, or an expanded level carrying effect 100
            (`_WEAPON_HIT_IDS`, neutral damage) with priced damage > 0.
            Its rank is tiny beside class damage spells, so without the
            pin the top-`cfg.spells` cut always evicts it and the kit
            has no neutral/STR-line hit at all;
          * power-buff: a spell whose expanded level prices
            `buff_power > 0` (`mechanics.buff_columns_for_effects` --
            effect 138, the %power characteristic). Its damage rank is
            typically 0, so the same cut evicts it and the
            `spell_buff_power` column reads all-zero on the player
            slot even though the book (and the pricing) carry the buff;
          * utility (w49-utilityretain): a spell whose expanded level is
            utility-typed (`_is_utility_effects`: invisibility effect 150,
            a teleport/swap line, or a positive AP/MP/power buff grant).
            The power-buff pin above covers only the power leg; AP/MP
            buffs, teleports and invisibility ranked ~0 damage and were
            crowded out the same way (the mobmechanics evidence is
            enemy-side -- monster 462's invisibility 6323 -- and player
            books carry the same shapes: Sram 6145 invisibility, Iop
            teleport 8113, Feca swap 6801). Order justification: utility
            joins LAST, after power-buff, so the five established pins
            keep their relative order (kits already saturated by them
            change only by displacing damage fill, never by reordering
            or double-displacing an established pin) while still ranking
            above pure damage fill -- an invisibility/teleport cast is a
            survival/positional option the damage top-`cfg.spells` cut
            must not silently delete.

        One spell may satisfy several categories (e.g. Enutrof 6821 is
        kill+summon); it is pinned once and frees the slot. Classes
        lacking a category reserve nothing; a kit with none of the
        six returns [] and `apply_pins` then reproduces the legacy
        damage-ranked top-`cfg.spells` kit bit for bit. Pin order is
        the truncation priority when categories exceed the slot cap
        (weapon replaces the lowest-ranked damage spell first, the
        power-buff next, utility last). Representative per category:
        highest `_rank_damage`, ties to the lowest spell id (heal: pure
        first, then highest raw heal, then rank).

        Hard damage floor (w49-foldfix, applied last): unless the pin
        list itself already carries >= 2 non-weapon damage pins (the
        `_floor_rows` flag -- conditional utility exemption, adjudication
        B), pins are capped at `cfg.spells - 2`; exempt pins stand full
        up to the cap (the list is trimmed to `cfg.spells` after the
        weapon pin is displaced, so tail pins beyond the cap -- already
        truncated by the simulated kit downstream -- cannot leave the
        list over-full for the forced loop), displacing the weapon pin
        only when the list exceeds the cap. The simulated final kit
        must then carry >= 2 non-weapon damage spells with >= 1
        repeatable (`min_cast_interval == 0` or
        `max_cast_per_turn >= 2`) whenever the book supplies such
        spells; a missing damage/repeatable slot force-pins the
        best-ranked such spell, dropping the lowest-priority pin when
        full. Residual edge: if the book carries < 2 non-weapon damage
        spells, or none repeatable, the loop exits with the best kit
        available (the repeatable leg is waived when no repeatable
        damage spell exists).
        Foggernaut's book damage spells were previously evicted by
        heal+weapon+buff pins, leaving the weapon as its only damage
        column; the floor retains two book damage spells there.
        This method prices `player_spells` rows the same way `build`'s
        player branch does; the enemy branch of `build` derives only
        the utility pin via `_utility_pin_for_spell_ids` (same predicate
        and representative rule) when the caller pinned nothing for
        that slot.
        """
        level_resolver = _level_resolver_for(self.levels)
        kill_c, heal_c, summon_c, weapon_c, buff_c, utility_c = [], [], [], [], [], []
        # Per-spell record for the damage-floor pass below (w49-foldfix):
        # (sid, rank, is_nonweapon_damage, repeatable) in input order.
        _floor_rows = []
        for sp in player_spells or []:
            lv = self.levels.get(sp.get("spell_level_id"))
            if not lv:
                continue
            lvx = _expanded_level_row(lv, level_resolver)
            row = spell_row_from_level(lvx, None)
            _sid = row.get("spell_id")
            if _sid is None:
                _sid = sp.get("id")
            if _sid is None:
                continue
            sid = int(_sid)
            rank = _rank_damage(row)
            eff_ids = {int(e.get("effect_id") or e.get("effectId") or -1)
                       for e in (lvx.get("effects") or [])
                       if isinstance(e, dict)}
            # Kill pin eligibility is the enemy-eligible priced kill, not
            # the bare id (see the docstring): direct 141 with an
            # enemy-permitting (or unknown) mask, execute riders only
            # with enemy mask + delay 0. In killgate-column terms this is
            # exactly `kill_enemy > 0` on the priced row.
            if any(effect_prices_kill(
                    e, int(e.get("effect_id") or e.get("effectId") or -1)
                    in _KILL_IDS, mask=lvx.get("masks"), require_enemy=True)
                    for e in (lvx.get("effects") or []) if isinstance(e, dict)):
                kill_c.append((-rank, sid))
            # Restricted-kill pin gate (w49-foldfix): a direct 141 whose
            # mask does not permit an enemy actor (creature/summoner
            # shapes `a,P,F<own>` / `a,F<own>` -- eniripsa 5471, foggernaut
            # 3212, masqueraider 9759, osamodas 9633/9643) prices
            # `kill_enemy=0` and can never fire on an opposing actor, so
            # it must not evict a damage spell from a 4-slot kit. The kill
            # pin above already refuses it; the gate additionally refuses
            # the SUMMON pin such a summon-replace would otherwise take
            # (5471's actual retention path at base -- measured census:
            # every eni/fog/osa level-20 summon carrier is restricted).
            # Execute-rider 141s are excluded (Sram Double's delayed
            # self-frame rider keeps its 180 summon pin), as are
            # empty-mask rows (legacy permit). A gated spell can still
            # enter the kit by damage rank; these carriers price 0 damage.
            def _mask_of(e):
                return (e.get("target_mask") or e.get("targetMask")
                        or lvx.get("masks") or "")
            restricted_kill = any(
                int(e.get("effect_id") or e.get("effectId") or -1) in _KILL_IDS
                and not e.get(EXEC_RIDER_TAG)
                and str(_mask_of(e)).strip()
                and not kill_mask_permits_enemy(str(_mask_of(e)))
                for e in (lvx.get("effects") or []) if isinstance(e, dict))
            dmg_raw, _elem, heal_raw, _dmin, _dmax = expected_damage(lvx, None)
            if heal_raw > 0:
                heal_c.append((0 if dmg_raw == 0 else 1,
                                -float(heal_raw), -rank, sid))
            if eff_ids & _SUMMON_RETENTION_IDS and not restricted_kill:
                summon_c.append((-rank, sid))
            if bool(sp.get("is_weapon")) or (eff_ids & _WEAPON_HIT_IDS
                                             and rank > 0):
                weapon_c.append((-rank, sid))
            if buff_columns_for_effects(
                    lvx.get("effects") or [])["buff_power"] > 0:
                buff_c.append((-rank, sid))
            if _is_utility_effects(lvx.get("effects") or []):
                utility_c.append((-rank, sid))
            _is_weapon_cand = bool(sp.get("is_weapon")) or (
                bool(eff_ids & _WEAPON_HIT_IDS) and rank > 0)
            _repeatable = (
                float(lv.get("min_cast_interval") or 0) == 0.0
                or float(lv.get("max_cast_per_turn") or 0) >= 2.0)
            _floor_rows.append((sid, rank,
                                dmg_raw > 0 and not _is_weapon_cand,
                                _repeatable))
        pins: List[int] = []
        for cand in (min(kill_c) if kill_c else None,
                     min(heal_c) if heal_c else None,
                     min(summon_c) if summon_c else None,
                     min(weapon_c) if weapon_c else None,
                     min(buff_c) if buff_c else None,
                     min(utility_c) if utility_c else None):
            if cand is not None and cand[-1] not in pins:
                pins.append(cand[-1])
        # Hard damage floor (w49-foldfix): the final kit (pins, then rest
        # by rank -- `apply_pins` semantics, simulated here on the loop
        # ranks) must carry >= 2 non-weapon damage spells, >= 1 of them
        # repeatable (min_cast_interval == 0 or max_cast_per_turn >= 2,
        # the shipped limit fields). Conditional utility exemption
        # (adjudication B): keep the full pin list iff >= 2 pins carry
        # the `_floor_rows` non-weapon-damage flag; when that exempt
        # list exceeds the cap, displace the weapon pin only (remove
        # the weapon representative, order of the rest preserved) --
        # the weapon is pin-dependent (`apply_pins` treats spell 0 as
        # an ordinary ranked row once unpinned) -- and trim the result
        # to the cap (also when no weapon pin was displaced): tail pins
        # past the cap were already truncated by `_kit_of` downstream,
        # so trimming changes no kit, but it makes len(utility) <= cap
        # on entry to the forced loop, so its drop-last-then-append
        # path can fire (drop to cap-1, then append) instead of
        # dropping the last pin and breaking at len >= cap without
        # appending the repeatable/damage candidate. Otherwise slice
        # pins at spells-2 exactly as before (priority order kept). If
        # the simulated kit still misses the floor, the forced loop
        # below appends damage spells only (best missing damage, else
        # best missing repeatable), dropping the last -- lowest-
        # priority, i.e. utility when present -- pin when the list is
        # full, so the repeatable leg is enforced there too, whenever
        # the book supplies a candidate outside the kit. Residual
        # edge: with < 2 non-weapon damage spells in the book (or none
        # repeatable) the loop breaks with the best kit available.
        # Below 4 slots the floor is unsatisfiable by construction and
        # the category pins stand verbatim.
        spells_cap = int(getattr(self.cfg, "spells", 4))
        if spells_cap >= 4 and _floor_rows:
            _ranked_all = [sid for sid, _r, _d, _rep in
                           sorted(_floor_rows, key=lambda t: -t[1])]
            _dmg_ids = {sid for sid, _r, d, _rep in _floor_rows if d}
            _rep_ids = {sid for sid, _r, d, rep in _floor_rows if d and rep}
            _by_rank_dmg = [sid for sid in _ranked_all if sid in _dmg_ids]

            def _kit_of(pin_list):
                seen = set(pin_list)
                rest = [s for s in _ranked_all if s not in seen]
                return (list(pin_list) + rest)[:spells_cap]

            if sum(1 for s in pins if s in _dmg_ids) >= 2:
                utility = list(pins)
                if len(utility) > spells_cap and weapon_c:
                    _weapon_pin = min(weapon_c)[-1]
                    if _weapon_pin in utility:
                        utility.remove(_weapon_pin)
                utility = utility[:spells_cap]
            else:
                utility = pins[:max(0, spells_cap - 2)]
            forced: List[int] = []
            for _ in range(8):
                planned = utility + forced
                kit = _kit_of(planned)
                kit_dmg = [s for s in kit if s in _dmg_ids]
                if len(kit_dmg) >= 2 and (
                        any(s in _rep_ids for s in kit_dmg) or not _rep_ids):
                    break
                if len(kit_dmg) < 2:
                    cand = next((s for s in _by_rank_dmg if s not in kit), None)
                else:
                    cand = next((s for s in _by_rank_dmg
                                 if s in _rep_ids and s not in kit), None)
                if cand is None:
                    break
                if len(planned) >= spells_cap and utility:
                    utility = utility[:-1]
                if len(utility) + len(forced) >= spells_cap:
                    break
                forced.append(cand)
            pins = utility + forced
        return pins

    def _utility_pin_for_spell_ids(self, spell_ids: List[int],
                                   ref_level: int,
                                   caster_ctx=None) -> Optional[int]:
        """Enemy-side utility retention representative (w49-utilityretain).

        The shared `apply_pins` truncation in `build` is the code path
        GE enemy kits ride (GE passes pins only for slot 0), so enemy
        kits were truncated purely by damage rank and dropped utility
        casts -- monster 462's invisibility 6323 (effect 150) ranked
        below the top-`cfg.spells` damage spells and never survived.
        Same predicate and representative rule as `player_kit_pins`'
        utility category (`_is_utility_effects`; highest `_rank_damage`,
        ties to the lowest spell id) on the enemy kit's id list at the
        selected grade's level: the one utility spell the kit keeps.
        `None` when the kit carries no utility spell (legacy kit).
        """
        level_resolver = _level_resolver_for(self.levels)
        best = None
        for sid in spell_ids or []:
            lv = _pick_level(self.levels, sid, ref_level)
            if lv is None:
                continue
            lvx = _expanded_level_row(lv, level_resolver)
            if not _is_utility_effects(lvx.get("effects") or []):
                continue
            cand = (-_rank_damage(spell_row_from_level(lvx, caster_ctx)),
                    int(sid))
            if best is None or cand < best:
                best = cand
        return best[1] if best is not None else None

    def build(self, fighters: List[dict], player_spells: List[dict],
              pins: Optional[Dict[int, List[int]]] = None,
              map_id: Optional[int] = None,
              spawn_hp_by_id: Optional[Dict[object, float]] = None):
        """fighters: capture fight_start fighters. Returns (spec, tables, slots).

        `spawn_hp_by_id` is the first-seen-hp tracker threaded into
        `_identity_profile`: an explicit dict wins (caller owns its
        lifetime -- same dict across one fight's polls, clear/replace
        for the next); `None` uses this adapter's instance dict, which
        persists across `build` polls until `reset_spawn_hp_tracking`
        (or a new adapter). `replay_segment` passes a fresh dict.
        """
        cfg = self.cfg
        n = cfg.n_actors
        if spawn_hp_by_id is not None:
            spawn_tracker = spawn_hp_by_id
        else:
            spawn_tracker = getattr(self, "_spawn_hp_by_id", None)
            if not isinstance(spawn_tracker, dict):
                spawn_tracker = {}
                self._spawn_hp_by_id = spawn_tracker
        player = next(f for f in fighters if f.get("is_me"))
        enemies = [f for f in fighters if not f.get("is_me")][: cfg.enemies]
        actors = [player] + enemies
        self.assumptions += [
            "player resists/power = 0 (not in capture)",
            "initiative: captured value when present, else 4x grade agility "
            "(enemies) / strength (player), else the documented 4x-level "
            "fallback (spec first_team stays 0 in the adapter; the "
            "generators derive it from these initiative values)",
            "enemy power = 10 (harvested permanent_damage_percent, every "
            "live_fights2 fighter)",
            "enemy grade: claimed (monster_id, grade) row when the fighter "
            "carries claimed_monster_id/claimed_grade, else closest "
            "life_points to recorded start hp; wisdom/pa_dodge/pm_dodge "
            "stamped verbatim from that grade row; tackle_block/"
            "tackle_evade = raw tackleBlock/tackleEvade bases (evade "
            "base 0 -- no shipped grade field) plus trunc(agility/10) "
            "to both (script.js:61388), player slots verbatim from a "
            "fighter-carried pair else 0 (grades ship no lock/dodge)",
            "actor level: fighter `level` (player also `my_stats.level`), "
            "else the enemy grade's level, else 1 (the documented "
            "last-resort fallback this build already uses for initiative); "
            "push bonus/reduction from payload pushDamageBonus/"
            "pushDamageReduction when present, else 0 (no shipped live "
            "payload or monster grade carries them)",
        ]

        def apply_pins(rows: List[dict], pin_ids: List[int]) -> List[dict]:
            pinned, seen = [], set()
            by_id = {}
            for r in rows:
                by_id.setdefault(r["spell_id"], r)
            for sid in pin_ids:
                if sid in by_id and sid not in seen:
                    pinned.append(by_id[sid]); seen.add(sid)
            rest = sorted((r for r in rows if r["spell_id"] not in seen),
                          key=lambda r: -_rank_damage(r))
            return (pinned + rest)[: cfg.spells]

        def row_for(actor, slot_idx):
            is_player = slot_idx == 0
            # Absent key (not an empty list) means the caller pinned
            # nothing for this slot: the player branch keeps the legacy
            # damage-ranked kit (GE passes {} for harvested kits), the
            # enemy branch derives the shared utility pin below. An
            # explicit pin list -- even empty -- always wins.
            caller_pins = (pins or {}).get(slot_idx)
            pin_ids = caller_pins if caller_pins is not None else []
            if is_player:
                rows = []
                # Player crit bonuses come off the fighter dict when a
                # capture carries them (nested `my_stats` included); sampled
                # captures carry no such field / constant 0, so shipped
                # pricing is the cp-only clamp. See `_crit_ctx_from_actor`.
                crit_ctx = _crit_ctx_from_actor(actor)
                level_resolver = _level_resolver_for(self.levels)
                for sp in player_spells:
                    lv = self.levels.get(sp.get("spell_level_id"))
                    if lv:
                        # Execute-spell riders inline (see `_rows_for_spell_ids`).
                        lvx = _expanded_level_row(lv, level_resolver)
                        row = spell_row_from_level(lvx, crit_ctx)
                        if self.mech_tables:
                            # Shield ctx: caster level from the actor or the
                            # picked level's min_player_level, caster max HP
                            # from the fighter's hp.
                            _shield_level = int(actor.get("level")
                                                or lv.get("min_player_level") or 1)
                            mech = mechanic_columns_jsonl(
                                lvx, _mechanic_vocab(),
                                caster_level=_shield_level,
                                caster_max_hp=float(actor.get("hp") or 0),
                                zone_level_resolver=level_resolver)
                            row.update({"kill": mech["kill"], "push": mech["push"],
                                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                                        "duration": mech["duration"],
                                        "kill_creatures": mech["kill_creatures"],
                                        "kill_enemy": mech["kill_enemy"],
                                        "kill_summoner": mech["kill_summoner"]})
                            # Split by trigger (I instant / TB tick / TE tick);
                            # only under mech_tables -- off keeps the lumped row.
                            _apply_triggered_split(row, lvx, crit_ctx)
                            _apply_state_columns(row, mech)
                            _apply_shield_columns(row, mech)
                            _apply_erosion_columns(row, mech)
                            _apply_eroded_columns(row, mech)
                            _apply_splash_columns(row, mech)
                            _apply_parry_columns(row, mech)
                            _apply_mult_columns(row, mech)
                            _apply_trigger_columns(row, mech)
                            _apply_invis_columns(row, mech)
                            _apply_buff_columns(row, mech)
                            _apply_range_columns(row, lv, mech)
                            _apply_telezone_columns(row, mech)
                            _apply_aura_columns(row, mech)
                            _apply_grid_align(row, lv, mech)
                            _apply_limit_columns(row, lv)
                            _apply_family_columns(row, lv, mech, crit_ctx)
                            _apply_self_columns(row, lvx, crit_ctx)
                            # The player path has no grade and no `ref_level`.
                            # Capture/live fighters do NOT carry `level`
                            # (verified: fight_capture player fighters 26/26
                            # lack it, live_fights polls 175/175 lack it;
                            # tools/generate_encounters.py builds player
                            # fighters without it and tools/replay_losses.py
                            # strips it), so the picked level row's own
                            # `min_player_level` is the level source real
                            # callers actually have -- spell 41 level 205
                            # (min 51) prices species 237 at its level-6 grade.
                            # An explicit actor `level` still wins when a
                            # caller supplies one; 1 is the last resort.
                            # Enemy rows instead price at their grade level
                            # via `_rows_for_spell_ids`' `ref_level`.
                            _apply_summon_columns(
                                row, lvx,
                                int(actor.get("level")
                                    or lv.get("min_player_level") or 1),
                                self.monsters, self.levels)
                        rows.append(row)
                    else:
                        rows.append({"spell_id": sp.get("id"), "ap": float(sp.get("ap_cost") or 0),
                                     "rmin": float(sp.get("min_range") or 0),
                                     "rmax": float(sp.get("range") or 0), "damage": 0.0,
                                     "heal": 0.0, "element": 0, "ally": False})
                return apply_pins(rows, pin_ids)
            mid, grade = self._enemy_grade(actor)
            mon = self.monsters.get(mid) if mid is not None else None
            if mon is None:
                self.assumptions.append(f"enemy {actor.get('name')} not resolved in graph")
                return []
            kit = self.learned_kits.get(actor.get("name")) or (mon.get("spell_ids") or [])
            # Enemy crit bonuses: monster grades ship no critical_hit /
            # damage_critical field, so this is 0 on every shipped enemy
            # (read defensively in `_crit_ctx_from_grade`).
            crit_ctx = _crit_ctx_from_grade(grade, actor)
            if caller_pins is None:
                # Enemy utility retention (w49-utilityretain): GE passes
                # pins only for slot 0, so this branch truncated purely
                # by damage rank and dropped utility casts (monster
                # 462's invisibility 6323). Derive the same utility pin
                # the player path uses (`_utility_pin_for_spell_ids`)
                # through the shared `apply_pins` truncation; it
                # displaces only the lowest-ranked damage fill.
                _upin = self._utility_pin_for_spell_ids(
                    kit, grade.get("level") or 1, crit_ctx)
                if _upin is not None:
                    pin_ids = [_upin]
            # Shield %HP scales on the grade's life_points (the same source
            # build() writes into the enemy max_hp slot below); %level on
            # the grade level via `ref_level`.
            return apply_pins(self._rows_for_spell_ids(
                kit, grade.get("level") or 1, caster_ctx=crit_ctx,
                caster_max_hp=float(grade.get("life_points")
                                    or actor.get("hp") or 0)), pin_ids)

        slots: Dict[int, List[dict]] = {}
        for idx, actor in enumerate(actors):
            slots[idx] = row_for(actor, idx)

        def table_elem(key):
            arr = np.zeros((1, n, cfg.spells, 5), dtype=np.float32)
            for ai, rows in slots.items():
                for si, r in enumerate(rows):
                    arr[0, ai, si] = r.get(key) or (0.0,) * 5
            return arr

        def table(key, cast):
            arr = np.zeros((1, n, cfg.spells), dtype=np.float32)
            for ai, rows in slots.items():
                for si, r in enumerate(rows):
                    arr[0, ai, si] = cast(r)
            return arr

        tables = {
            "spell_ap": table("ap", lambda r: r["ap"]),
            "spell_damage": table("damage", lambda r: r["damage"]),
            "spell_heal": table("heal", lambda r: r["heal"]),
            "spell_rmin": table("rmin", lambda r: r["rmin"]),
            "spell_rmax": table("rmax", lambda r: r["rmax"]),
            "spell_element": table("element", lambda r: float(r["element"])),
            "spell_ally": table("ally", lambda r: 1.0 if r["ally"] else 0.0),
        }
        tables["spell_dmg_min"] = table("dmg_min", lambda r: r.get("dmg_min", 0.0))
        tables["spell_dmg_max"] = table("dmg_max", lambda r: r.get("dmg_max", 0.0))
        # Condition physics the env applies when present (MECH_TABLES); absent = old
        # fight bit for bit. Opt-in per adapter, because `observe` widens its output
        # when these keys are present, and a 49-wide checkpoint would refuse to read
        # it. `_rows_for_spell_ids` fills monster mechanic fields; player `row_for`
        # fills kill/push/ap_delta/mp_delta/duration when `mech_tables`. `mech_tables`
        # controls whether `tables` includes output `spell_*`; `.get` defaults remain
        # zero. Kit membership/selection is unchanged.
        if self.mech_tables:
            tables["spell_kill"] = table("kill", lambda r: r.get("kill", 0.0))
            # Env kill-gate columns (physics-only like shield/state:
            # `env.KILL_GATE_TABLES`, not MECH_TABLES, so `observe`
            # width is unchanged). Summon-replace kills price
            # `spell_kill=0` (Design Z, above); these columns carry the
            # decoded `target_mask` of the PRICED rows the env gate
            # fires on (creature ids padded with 0 to
            # KILL_CREATURE_SLOTS, enemy/summoner flags). A
            # row predating the gate keys reads the legacy permit
            # (`kill_enemy` defaults to its own `kill`), so mixed kits
            # degrade to pre-gate behaviour row-wise, never a block.
            _kc = np.zeros((1, n, cfg.spells, KILL_CREATURE_SLOTS),
                           dtype=np.float32)
            for ai, rows in slots.items():
                for si, r in enumerate(rows):
                    for ci, cid in enumerate(
                            (r.get("kill_creatures") or [])[:KILL_CREATURE_SLOTS]):
                        _kc[0, ai, si, ci] = float(cid)
            tables["spell_kill_creatures"] = _kc
            tables["spell_kill_enemy"] = table(
                "kill_enemy",
                lambda r: r.get("kill_enemy", 1.0 if r.get("kill") else 0.0))
            tables["spell_kill_summoner"] = table(
                "kill_summoner", lambda r: r.get("kill_summoner", 0.0))
            tables["spell_push"] = table("push", lambda r: r.get("push", 0.0))
            tables["spell_ap_delta"] = table("ap_delta", lambda r: r.get("ap_delta", 0.0))
            tables["spell_mp_delta"] = table("mp_delta", lambda r: r.get("mp_delta", 0.0))
            tables["spell_duration"] = table("duration", lambda r: r.get("duration", 0.0))
            # Per-tick damage of the start-of-turn ("TB") partition: the poison
            # column. Optional like every other mechanic table -- absent means the
            # env never ticks, and a zero column ticks for nothing. The instant
            # `spell_damage` of the same spell carries only its `I` partition
            # (0 for a pure-TB spell), so the cast is not paid twice.
            tables["spell_triggered_start_of_turn"] = table(
                "triggered_start_of_turn", lambda r: r.get("triggered_start_of_turn", 0.0))
            # Per-tick damage of the end-of-turn ("TE") partition: independent
            # of the TB column above -- it ticks at the victim's own turn end,
            # not its start -- and its instant likewise carries only `I`.
            tables["spell_triggered_end_of_turn"] = table(
                "triggered_end_of_turn", lambda r: r.get("triggered_end_of_turn", 0.0))
            # State identity (950 value/duration, 951 value): physics-only
            # columns like TB/TE -- env stores/removes the id, `observe`
            # never emits them (not in MECH_TABLES), so width is unchanged.
            tables["spell_state_add"] = table(
                "state_add_id", lambda r: r.get("state_add_id", 0.0))
            tables["spell_state_remove"] = table(
                "state_remove_id", lambda r: r.get("state_remove_id", 0.0))
            tables["spell_state_duration"] = table(
                "state_add_duration", lambda r: r.get("state_add_duration", 0.0))
            # Shield points per cast (physics-only like TB/TE/state: env
            # absorbs before HP, `observe` never emits it). Zero on every
            # non-shield row; absent entirely with mech_tables=False.
            tables["spell_shield"] = table(
                "shield_points", lambda r: r.get("shield_points", 0.0))
            # Erosion bonus (effect 776; physics-only like shield:
            # env arms it on the cast target, `observe` never emits
            # them -- `env.EROSION_TABLES`, not MECH_TABLES). Zero on
            # every non-776 row; absent entirely with
            # mech_tables=False, so legacy packs keep the exact key
            # set and base-10% erosion only.
            tables["spell_erosion_pct"] = table(
                "erosion_pct", lambda r: r.get("erosion_pct", 0.0))
            tables["spell_erosion_duration"] = table(
                "erosion_duration", lambda r: r.get("erosion_duration", 0.0))
            # Eroded-HP damage (1092-1096) + shield splash (2850/2851;
            # physics-only like erosion: env pays them at the cast
            # site, `observe` never emits them -- `env.ERODED_TABLES` /
            # `env.SPLASH_TABLES`, not MECH_TABLES). Zero on every
            # non-carrier row; absent entirely with mech_tables=False,
            # so legacy packs keep the exact key set and pay neither.
            tables["spell_eroded_pct"] = table(
                "eroded_pct", lambda r: r.get("eroded_pct", 0.0))
            tables["spell_eroded_elem"] = table(
                "eroded_elem", lambda r: r.get("eroded_elem", 0.0))
            tables["spell_splash_pct"] = table(
                "splash_pct", lambda r: r.get("splash_pct", 0.0))
            # AP/MP parry deltas (effects 160-163; physics-only like
            # erosion: env arms a parry pool on the cast target and
            # fires it on readiness hits -- `env.PARRY_TABLES`, not
            # MECH_TABLES). Zero on every non-parry row; absent
            # entirely with mech_tables=False, so legacy packs keep
            # the exact key set and their (mispriced) ap_delta rows
            # play out exactly as before.
            tables["spell_parry_ap"] = table(
                "parry_ap", lambda r: r.get("parry_ap", 0.0))
            tables["spell_parry_mp"] = table(
                "parry_mp", lambda r: r.get("parry_mp", 0.0))
            tables["spell_parry_duration"] = table(
                "parry_duration", lambda r: r.get("parry_duration", 0.0))
            tables["spell_parry_trigger_mask"] = table(
                "parry_trigger_mask",
                lambda r: r.get("parry_trigger_mask", 0.0))
            # Damage multipliers (2800s; physics-only like erosion:
            # `env.MULT_TABLES`, never observed). Signed stat deltas per
            # channel [B,N,S,5] per side plus each side's armed rounds
            # (-1 permanent verbatim). Zero rows price nothing; absent
            # entirely with mech_tables=False, so legacy packs keep the
            # exact key set and no multiplier state is created.
            tables["spell_mult_dealt"] = table_elem("mult_dealt")
            tables["spell_mult_received"] = table_elem("mult_received")
            tables["spell_mult_dealt_duration"] = table(
                "mult_dealt_duration",
                lambda r: r.get("mult_dealt_duration", 0.0))
            tables["spell_mult_received_duration"] = table(
                "mult_received_duration",
                lambda r: r.get("mult_received_duration", 0.0))
            # Trigger rules (788-power / 293 charge; physics-only like
            # erosion: env accrues them from fight events, `observe`
            # never emits them -- `env.TRIGGER_TABLES`, not MECH_TABLES).
            # Zero on every non-trigger row; absent entirely with
            # mech_tables=False, so legacy packs keep the exact key set
            # and no trigger state is created.
            tables["spell_punishment_cap"] = table(
                "punishment_cap", lambda r: r.get("punishment_cap", 0.0))
            tables["spell_punishment_duration"] = table(
                "punishment_duration",
                lambda r: r.get("punishment_duration", 0.0))
            tables["spell_charge_basic"] = table(
                "charge_basic", lambda r: r.get("charge_basic", 0.0))
            tables["spell_charge_spell"] = table(
                "charge_spell", lambda r: r.get("charge_spell", 0.0))
            tables["spell_charge_duration"] = table(
                "charge_duration", lambda r: r.get("charge_duration", 0.0))
            # Invisibility armed rounds (effect 150; physics-only like
            # erosion: env arms its pool from this column verbatim, -1
            # permanent, `observe` never emits it -- `env.INVIS_TABLES`,
            # not MECH_TABLES). Zero on every non-150 row; absent
            # entirely with mech_tables=False, so legacy packs keep the
            # exact key set and the env's state_add==150 fallback route.
            tables["spell_invis_duration"] = table(
                "invis_duration", lambda r: r.get("invis_duration", 0.0))
            # Heuristic buff columns (`heuristic._buff_info` reads them via
            # `tables.get`: any positive column signs the row an ally buff
            # and prices it per kind). Presence-gated on this same flag, so
            # a `mech_tables=False` board keeps its exact legacy key set and
            # `spell_buff_shield` simply mirrors `spell_shield`'s amount
            # (the heuristic prefers `spell_shield` when both are present,
            # so the grant is never double-counted). `spell_buff_active`
            # [1,N,S,N] is all-zero here: row-building carries no per-target
            # already-buffed state, and the heuristic reads only `> 0` as
            # active (anti-spam mask), so zeros are exactly absent
            # behaviour with the column present at the contracted shape.
            tables["spell_buff_ap"] = table(
                "buff_ap", lambda r: r.get("buff_ap", 0.0))
            tables["spell_buff_mp"] = table(
                "buff_mp", lambda r: r.get("buff_mp", 0.0))
            tables["spell_buff_power"] = table(
                "buff_power", lambda r: r.get("buff_power", 0.0))
            tables["spell_buff_range"] = table(
                "buff_range", lambda r: r.get("buff_range", 0.0))
            tables["spell_buff_resist"] = table_elem("buff_resist")
            tables["spell_buff_shield"] = table(
                "buff_shield", lambda r: r.get("buff_shield", 0.0))
            tables["spell_buff_active"] = np.zeros(
                (1, n, cfg.spells, n), dtype=np.float32)
            # Exact buff armed rounds (`env.BUFF_POOL_TABLES`): the last
            # priced buff row's own duration per spell (see
            # `mechanics.buff_columns_for_effects`), -1 permanent
            # verbatim. 0 on rows pricing no buff row, which the env
            # reads as the `spell_duration` fallback -- so a mech pack
            # carrying this key plays bit-identically wherever the buff
            # duration equals the fallback, and exactly where it differs
            # (e.g. shipped spell 884: buff MP 1 turn, spell_duration 3).
            tables["spell_buff_duration"] = table(
                "buff_duration", lambda r: r.get("buff_duration", 0.0))
            # Summon pool columns (`env.SUMMON_TABLES`): bodies / HP each /
            # damage each, priced in `_summon_line` from the graph grades.
            # Physics AND input off the same presence gate, like every column
            # above: with `mech_tables=False` none of the three keys exist and
            # the env keeps its no-pool fight bit for bit. Zero rows (every
            # non-summon spell) summon nothing but still create the pool
            # arrays, exactly as the Touch corpus path emits them.
            tables["spell_summon_bodies"] = table(
                "summon_bodies", lambda r: r.get("summon_bodies", 0.0))
            tables["spell_summon_hp"] = table(
                "summon_hp", lambda r: r.get("summon_hp", 0.0))
            tables["spell_summon_damage"] = table(
                "summon_damage", lambda r: r.get("summon_damage", 0.0))
            # Per-element damage vectors (physics-only, `env.DAMAGE_ELEM_TABLES`):
            # instant + TB/TE tick EVs per element, set by
            # `_apply_triggered_split` under this same flag. Present only
            # here, so a legacy pack carries no vector and `spell_damage`
            # keeps its dominant-element meaning bit for bit; in a mech
            # pack the env prices the vectors per element and the scalar
            # column carries their sum (observe width unchanged).
            tables["spell_damage_elem"] = table_elem("damage_elem")
            tables["spell_triggered_start_of_turn_elem"] = table_elem(
                "triggered_start_of_turn_elem")
            tables["spell_triggered_end_of_turn_elem"] = table_elem(
                "triggered_end_of_turn_elem")
            # Shipped cast limits (`env.LIMIT_TABLES`): physics-only columns
            # like TB/TE/state -- `observe` never emits them (not in
            # MECH_TABLES), so width is unchanged. Gated on mech_tables
            # exactly like every column above: off, none of the six keys
            # exist, the env creates no counters, and the fight is
            # bit-identical to the pre-limit one. 0 = unlimited (no
            # interval, no cap).
            tables["spell_max_cast_turn"] = table(
                "max_cast_turn", lambda r: r.get("max_cast_turn", 0.0))
            tables["spell_max_cast_target"] = table(
                "max_cast_target", lambda r: r.get("max_cast_target", 0.0))
            tables["spell_max_cast_fight"] = table(
                "max_cast_fight", lambda r: r.get("max_cast_fight", 0.0))
            tables["spell_initial_cooldown"] = table(
                "initial_cooldown", lambda r: r.get("initial_cooldown", 0.0))
            tables["spell_global_cooldown"] = table(
                "global_cooldown", lambda r: r.get("global_cooldown", 0.0))
            tables["spell_min_cast_interval"] = table(
                "min_cast_interval", lambda r: r.get("min_cast_interval", 0.0))
            # Duration-cut / dispel / roll-clamp / steal / heal-over-time
            # columns: physics-only like TB/TE and state (env applies them,
            # `observe` never emits them), presence-gated on this same flag,
            # so a `mech_tables=False` board keeps its exact legacy key set.
            tables["spell_duration_cut"] = table(
                "duration_cut", lambda r: r.get("duration_cut", 0.0))
            tables["spell_dispel_spell"] = table(
                "dispel_spell", lambda r: r.get("dispel_spell", 0.0))
            tables["spell_dispel_all"] = table(
                "dispel_all", lambda r: r.get("dispel_all", 0.0))
            tables["spell_roll_clamp"] = table(
                "roll_clamp", lambda r: r.get("roll_clamp", 0.0))
            tables["spell_roll_clamp_duration"] = table(
                "roll_clamp_duration", lambda r: r.get("roll_clamp_duration", 0.0))
            tables["spell_steal_damage"] = table(
                "steal_damage", lambda r: r.get("steal_damage", 0.0))
            tables["spell_steal_element"] = table(
                "steal_element", lambda r: r.get("steal_element", 0.0))
            # Best-element 1200 amount + routed-heal triple (physics-only,
            # `env.BEST_ELEM_TABLES` / `env.HEAL_ROUTE_TABLES`): env picks
            # the 1200/heal elements at cast time from the caster's power
            # slots; `observe` never emits them. Presence-gated on this
            # same flag: with `mech_tables=False` none of the four keys
            # exist, 1200 prices zero and heals keep the legacy fire slot.
            tables["spell_best_damage"] = table(
                "best_damage", lambda r: r.get("best_damage", 0.0))
            tables["spell_heal_elem"] = table(
                "heal_elem", lambda r: r.get("heal_elem", 0.0))
            tables["spell_heal_pct"] = table(
                "heal_pct", lambda r: r.get("heal_pct", 0.0))
            tables["spell_heal_bonus"] = table(
                "heal_bonus", lambda r: r.get("heal_bonus", 0.0))
            tables["spell_triggered_start_of_turn_heal"] = table(
                "triggered_start_of_turn_heal",
                lambda r: r.get("triggered_start_of_turn_heal", 0.0))
            tables["spell_triggered_end_of_turn_heal"] = table(
                "triggered_end_of_turn_heal",
                lambda r: r.get("triggered_end_of_turn_heal", 0.0))
            tables["spell_immunity_spell"] = table(
                "immunity_spell", lambda r: r.get("immunity_spell", 0.0))
            tables["spell_immunity_duration"] = table(
                "immunity_duration", lambda r: r.get("immunity_duration", 0.0))
            tables["spell_cooldown_mod_spell"] = table(
                "cooldown_mod_spell", lambda r: r.get("cooldown_mod_spell", 0.0))
            tables["spell_cooldown_mod"] = table(
                "cooldown_mod", lambda r: r.get("cooldown_mod", 0.0))
            tables["spell_cooldown_set"] = table(
                "cooldown_set", lambda r: r.get("cooldown_set", -1.0))
            # 1017 inverted-exec self columns (physics-only, not observed).
            tables["spell_self_damage"] = table(
                "self_damage", lambda r: r.get("self_damage", 0.0))
            tables["spell_self_damage_elem"] = table(
                "self_damage_elem", lambda r: float(r.get("self_damage_elem", 0)))
            tables["spell_self_heal"] = table(
                "self_heal", lambda r: r.get("self_heal", 0.0))
            # Range-modifier family (physics-only like the columns above:
            # the env range pool consuming them is follow-up work, so
            # `observe` never emits them and width is unchanged).
            # Presence-gated on this same flag: with `mech_tables=False`
            # none of the six keys exist and the fight is bit-identical.
            # Shapes follow the spell-keyed conventions: three signed
            # `[B,N,S]` amounts (`spell_range_delta` caster ±117/136/
            # 116/135 gated on the row level's range_can_boost,
            # `spell_range_spell_delta` per-spell ±281/294, unsigned
            # `spell_range_steal` 320 EV), the signed lock flag
            # `spell_range_lock` (+1 = 2995 non-modifiable, -1 = 282
            # modifiable, 0 = none, the roll_clamp shape), and the two
            # referenced-spell scalars `spell_range_spell` /
            # `spell_range_lock_spell` (0 = none, the immunity_spell /
            # dispel_spell shape), and the boostability gate
            # `spell_range_can_boost` (1.0 unless the level explicitly
            # carries False -- the row carriage in `_apply_range_columns`;
            # the table default mirrors it, so a row with no carriage
            # reads boostable, never gated).
            tables["spell_range_delta"] = table(
                "range_delta", lambda r: r.get("range_delta", 0.0))
            tables["spell_range_spell_delta"] = table(
                "range_spell_delta", lambda r: r.get("range_spell_delta", 0.0))
            tables["spell_range_spell"] = table(
                "range_spell", lambda r: r.get("range_spell", 0.0))
            tables["spell_range_steal"] = table(
                "range_steal", lambda r: r.get("range_steal", 0.0))
            tables["spell_range_lock"] = table(
                "range_lock", lambda r: r.get("range_lock", 0.0))
            tables["spell_range_lock_spell"] = table(
                "range_lock_spell", lambda r: r.get("range_lock_spell", 0.0))
            tables["spell_range_can_boost"] = table(
                "range_can_boost", lambda r: r.get("range_can_boost", 1.0))
            # Teleport/swap/carry/throw/zone family (physics-only like
            # the columns above: the env position/zone application
            # consuming them is follow-up work, so `observe` never emits
            # them and width is unchanged). Presence-gated on this same
            # flag: with `mech_tables=False` none of the thirteen keys exist
            # and the fight is bit-identical. Shapes follow the
            # spell-keyed conventions: `spell_teleport_kind` is the
            # variant code (1 dest-cell 4, 2 symmetric 1106, 3
            # other-side 1105, 4 prev-pos 1100, 5 turn-start 1099,
            # 6 specific-cell 2949, 0 none; last row wins) with its
            # payload scalar `spell_teleport_ref` (dice payload verbatim
            # -- NOT a spell id, no teleport effect references one --
            # except 2949 whose cell rides the `;NNN` zone), the three
            # presence flags `spell_swap`/`spell_carry`/`spell_throw`,
            # and the zone triple-plus-ref: `spell_zone_kind` (1 trap
            # 400, 2 glyph 401/402/1091, 3 bomb 1009/1190/1191,
            # 4 trigger-traps 1025, 5 trigger-glyphs 1026,
            # 6 dissipate-glyphs 2018, 7 dissipate-traps 2019),
            # `spell_zone_radius` (first size token of the zone string,
            # verbatim -- see `mechanics.zone_radius_of`), unsigned
            # `spell_zone_damage` (trap/glyph payload EV resolved at
            # row-build through the levels resolver, rows sum), and
            # `spell_zone_spell` (the payload spell id, 0 = none, the
            # range_spell shape), plus the zone timing triple:
            # `spell_zone_endturn` (1.0 iff the winning zone row is
            # effect 402), `spell_zone_duration` (that row's own
            # duration verbatim, -1 permanent preserved), and
            # `spell_zone_elem` (payload dominant element index,
            # ELEMENTS order). `bomb_count` carriage stays on the
            # row only (no table); the `aura` flag likewise rides the
            # row beside the spell_aura_* tables staged below.
            tables["spell_teleport_kind"] = table(
                "teleport_kind", lambda r: r.get("teleport_kind", 0.0))
            tables["spell_teleport_ref"] = table(
                "teleport_ref", lambda r: r.get("teleport_ref", 0.0))
            tables["spell_swap"] = table(
                "swap", lambda r: r.get("swap", 0.0))
            tables["spell_carry"] = table(
                "carry", lambda r: r.get("carry", 0.0))
            tables["spell_throw"] = table(
                "throw", lambda r: r.get("throw", 0.0))
            tables["spell_zone_kind"] = table(
                "zone_kind", lambda r: r.get("zone_kind", 0.0))
            tables["spell_zone_radius"] = table(
                "zone_radius", lambda r: r.get("zone_radius", 0.0))
            tables["spell_zone_shape"] = table(
                "zone_shape", lambda r: r.get("zone_shape", 0.0))
            tables["spell_zone_damage"] = table(
                "zone_damage", lambda r: r.get("zone_damage", 0.0))
            tables["spell_zone_spell"] = table(
                "zone_spell", lambda r: r.get("zone_spell", 0.0))
            tables["spell_zone_endturn"] = table(
                "zone_endturn", lambda r: r.get("zone_endturn", 0.0))
            tables["spell_zone_duration"] = table(
                "zone_duration", lambda r: r.get("zone_duration", 0.0))
            tables["spell_zone_elem"] = table(
                "zone_elem", lambda r: r.get("zone_elem", 0.0))
            # Grid-alignment carriage (physics-only, `env.GRID_ALIGN_TABLES`:
            # env enforces in grid mode, `observe` never emits them, so
            # width is unchanged). Presence-gated on this same flag: with
            # `mech_tables=False` none of the three keys exist and the
            # board plays unconstrained, bit-identical to before. 1.0 =
            # the cast requires line-of-sight (`spell_test_los`, graph
            # `need_los` / raw `castTestLos`), a straight line
            # (`spell_cast_in_line`), or a diagonal
            # (`spell_cast_in_diagonal`), priced off the level row by
            # `_apply_grid_align`.
            tables["spell_test_los"] = table(
                "test_los", lambda r: r.get("test_los", 0.0))
            tables["spell_cast_in_line"] = table(
                "cast_in_line", lambda r: r.get("cast_in_line", 0.0))
            tables["spell_cast_in_diagonal"] = table(
                "cast_in_diagonal", lambda r: r.get("cast_in_diagonal", 0.0))
            # Living Aura family (physics-only, `env.AURA_TABLES`:
            # env consumes them on grid boards, `observe` never emits
            # them, so width is unchanged). Presence-gated on this
            # same flag: with `mech_tables=False` none of the ten
            # keys exist, the env creates no aura state, and the
            # board is bit-identical to before. Shapes follow env's
            # gathers: eight scalars `[B, N, S]`, ring vectors
            # `[B, N, S, R]` padded/truncated to the adapter ring
            # width (widest shipped spawn payload list, constant per
            # adapter so generated packs stack across encounters;
            # longer exec-expanded lists truncate -- shipped spawns
            # are all within the width).
            tables["spell_aura_kind"] = table(
                "aura_kind", lambda r: r.get("aura_kind", 0.0))
            tables["spell_aura_radius"] = table(
                "aura_radius", lambda r: r.get("aura_radius", 0.0))
            tables["spell_aura_delta"] = table(
                "aura_delta", lambda r: r.get("aura_delta", 0.0))
            tables["spell_aura_elem"] = table(
                "aura_elem", lambda r: r.get("aura_elem", 0.0))
            tables["spell_aura_spell"] = table(
                "aura_spell", lambda r: r.get("aura_spell", 0.0))
            tables["spell_aura_duration"] = table(
                "aura_duration", lambda r: r.get("aura_duration", 0.0))
            tables["spell_aura_stride"] = table(
                "aura_stride", lambda r: r.get("aura_stride", 0.0))
            tables["spell_aura_blocks"] = table(
                "aura_blocks", lambda r: r.get("aura_blocks", 0.0))
            _ring_r = int(getattr(self, "_aura_ring_r", 1) or 1)

            def _ring_table(row_key):
                arr = np.zeros((1, n, cfg.spells, _ring_r),
                               dtype=np.float32)
                for ai, rows in slots.items():
                    for si, r in enumerate(rows):
                        vec = r.get(row_key) or []
                        if vec:
                            arr[0, ai, si, :min(len(vec), _ring_r)] = \
                                vec[:_ring_r]
                return arr

            tables["spell_aura_ring_dmg"] = _ring_table("aura_ring_dmg")
            tables["spell_aura_ring_heal"] = _ring_table("aura_ring_heal")
        _ids = np.full((1, n, cfg.spells), -1, dtype=np.int32)
        for _ai, _rows in slots.items():
            for _si, _r in enumerate(_rows):
                _ids[0, _ai, _si] = int(_r["spell_id"])
        tables["spell_ids"] = _ids
        tables["spell_ally"] = tables["spell_ally"].astype(bool)
        tables["spell_element"] = tables["spell_element"].astype(np.int32)

        hp = np.zeros((1, n), dtype=np.float32)
        max_hp = np.ones((1, n), dtype=np.float32)
        ap_max = np.zeros((1, n), dtype=np.float32)
        mp_max = np.zeros((1, n), dtype=np.float32)
        res = np.zeros((1, n, 5), dtype=np.float32)
        dist = np.zeros((1, n, n), dtype=np.float32)
        initiative = np.zeros((1, n), dtype=np.float32)
        alive = np.zeros((1, n), dtype=bool)
        power = np.zeros((1, n), dtype=np.float32)
        # Actor level + push stats for the env collision formula
        # (w49-fidelity1): presence-gated there on spec `level`, exactly
        # like build_dataset, whose spec carries `level` unconditionally
        # (player fill in `_fill_ally`, enemy fill from the drawn grade).
        # Emitted unconditionally here too -- NOT under mech_tables -- so
        # live boards reach the client formula in both modes; padding
        # slots keep the build_dataset 0 fill. Push rows are 0 unless the
        # payload carries them (see `_push_ctx_from_actor`).
        level = np.zeros((1, n), dtype=np.float32)
        push_bonus = np.zeros((1, n), dtype=np.float32)
        push_reduction = np.zeros((1, n), dtype=np.float32)
        # w52 enemy grade stats (fetched-verbatim, never scaled): the
        # resolved grade row's wisdom/pa_dodge/pm_dodge on enemy slots
        # (the w42 carried keys BD stamps the same way in regime mode --
        # the adapter stamped none, so GE regime packs zeroed every
        # enemy), plus the tackle pair from the raw class_Monsters
        # grade of the same (monster_id, grade), mirrored from
        # build_dataset at 97a88fd: base tackleBlock (raw grades carry
        # it; tackleEvade has no shipped grade field anywhere -- base
        # 0) plus the client agility fold `trunc(agility/10)` added to
        # BOTH stats (script.js:61388 ~~(e/10); display block
        # :48390; harvested Purple Piwi grade 5 agility 50 /
        # tackleBlock 0 ships tackle 5/5). Source picked: the grade
        # dict first, then the raw backfill seam below (the same join
        # initiative agility already uses) -- not capture fighters,
        # whose carried pair has no species/grade key to join on.
        # Player slot: a fighter-carried pair verbatim (no fold
        # invented), else 0; GE regime overwrites it from lock/dodge.
        wisdom = np.zeros((1, n), dtype=np.float32)
        pa_dodge = np.zeros((1, n), dtype=np.float32)
        pm_dodge = np.zeros((1, n), dtype=np.float32)
        tackle_block = np.zeros((1, n), dtype=np.float32)
        tackle_evade = np.zeros((1, n), dtype=np.float32)
        base_dist = 0
        grades_used = {}

        def raw_grade_row(mid, grade_no):
            """Raw class_Monsters grade row, cached per adapter.

            The game-graph grades drop `agility`/`tackleBlock` (they
            keep `wisdom`); the raw Touch grades carry both and match
            the graph grades grade for grade (verified over all 14203
            grades: life_points and wisdom agree), so
            `(monster_id, grade)` is an exact join, not a proxy.
            Loaded lazily on first enemy use.
            """
            cache = getattr(self, "_raw_grade_rows", None)
            if cache is None:
                cache = {}
                raw_path = ROOT.parent / "recon" / "static" / "raw" / "class_Monsters.json"
                if raw_path.is_file():
                    raw = json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
                    for row in (raw.values() if isinstance(raw, dict) else raw):
                        if not isinstance(row, dict):
                            continue
                        for g in (row.get("grades") or []):
                            if isinstance(g, dict):
                                cache[(int(row.get("id") or g.get("monsterId") or -1),
                                       int(g.get("grade") or -1))] = g
                self._raw_grade_rows = cache
            return cache.get((int(mid or -1), int(grade_no or -1))) or {}

        for idx, actor in enumerate(actors):
            hp[0, idx] = actor.get("hp") or 0
            alive[0, idx] = (actor.get("hp") or 0) > 0
            ap_max[0, idx] = actor.get("ap") or 6
            # Fetched MP 0 is real (1,117/14,203 grades): a falsy
            # `or 3` rewrote it to 3 (w52 audit, 3944/3972/4649). The
            # 3 fallback now binds only when mp is absent/None.
            mp_max[0, idx] = (actor.get("mp") if actor.get("mp") is not None
                              else 3)
            if idx == 0:
                max_hp[0, idx] = actor.get("hp") or 1
                # Player initiative. The one harvested sample (live_fights2,
                # all six fights are the same character) has initiative 107
                # == strength 107 in my_stats, at level 25-26 with agility 0:
                # strength is the only stat that matches, but n=1 character,
                # so it is used only when a fighter actually carries it. A
                # captured `initiative` field is that fighter's own ground
                # truth and wins over both. Absent both, the unverified
                # fallback is 4 x level (level 25 -> 100, near the sampled
                # 107 at that level; level defaults to 1 when absent).
                stats = actor.get("my_stats") or {}
                if actor.get("initiative") is not None:
                    initiative[0, idx] = float(actor["initiative"])
                elif actor.get("strength") is not None:
                    initiative[0, idx] = float(actor["strength"])
                elif stats.get("strength") is not None:
                    initiative[0, idx] = float(stats["strength"])
                else:
                    initiative[0, idx] = 4.0 * float(actor.get("level") or 1)
                # Collision-formula level: the fighter's own `level` when
                # the caller/payload carries it (generator fighters do --
                # "level": args.player_level / boss_level; battle_solver
                # fighter rows do), else `my_stats.level` through the same
                # nested-stats seam as strength above, else the documented
                # last-resort 1 (captures' player fighters carry neither:
                # verified lack at `row_for` above -- a picked spell's
                # `min_player_level` is that spell's requirement, not the
                # actor's level, so it is not substituted here).
                level[0, idx] = float(actor.get("level") or stats.get("level") or 1)
                _push = _push_ctx_from_actor(actor)
                push_bonus[0, idx] = _push["push_bonus"]
                push_reduction[0, idx] = _push["push_reduction"]
                # Player tackle pair: fighter-carried values verbatim
                # when present (no agility fold invented for players --
                # BD sources no player agility either), else 0. GE
                # regime packs overwrite this slot from lock/dodge.
                for _arr, _key in ((tackle_block, "tackle_block"),
                                   (tackle_evade, "tackle_evade")):
                    if actor.get(_key) is not None:
                        _arr[0, idx] = float(actor[_key])
            else:
                mid, grade = self._enemy_grade(actor)
                grades_used[actor.get("name")] = {"monster_id": mid, "grade": grade.get("grade"),
                                                  "level": grade.get("level")}
                # Invariant: max_hp never below current hp, even when the
                # resolved grade's life_points sits below the actor hp.
                max_hp[0, idx] = max(grade.get("life_points") or actor.get("hp") or 0,
                                     actor.get("hp") or 0) or 1
                res[0, idx] = [grade.get("neutral_res") or 0, grade.get("earth_res") or 0,
                               grade.get("fire_res") or 0, grade.get("water_res") or 0,
                               grade.get("air_res") or 0]
                # w52 grade-verbatim stamps (no clamp/cap/scale; a
                # fetched 0 or negative passes through): wisdom and
                # the PA/MP dodges from the resolved grade row -- the
                # claimed row for generator fighters, so this is the
                # exact (monster_id, grade) the board claims.
                for _arr, _gkey in ((wisdom, "wisdom"), (pa_dodge, "pa_dodge"),
                                    (pm_dodge, "pm_dodge")):
                    _val = grade.get(_gkey)
                    _arr[0, idx] = float(_val) if _val is not None else 0.0
                # Tackle pair (BD mirror, 97a88fd): bases from the
                # grade dict (`tackleBlock`/`tackle_block`,
                # `tackleEvade`/`tackle_evade`), else the raw row of
                # the same (monster_id, grade); evade base stays 0
                # when no source ships it (verified: 0 raw grades
                # carry tackleEvade). Fold = trunc(agility/10) --
                # trunc toward zero, agility -25 -> -2 -- added to
                # BOTH. Unresolved/raw-missing reads honest 0 + fold 0.
                _raw_row = raw_grade_row(mid, grade.get("grade"))
                _agility = grade.get("agility")
                if _agility is None:
                    _agility = _raw_row.get("agility")
                _block_base = grade.get("tackleBlock")
                if _block_base is None:
                    _block_base = grade.get("tackle_block")
                if _block_base is None:
                    _block_base = _raw_row.get("tackleBlock")
                _evade_base = grade.get("tackleEvade")
                if _evade_base is None:
                    _evade_base = grade.get("tackle_evade")
                if _evade_base is None:
                    _evade_base = _raw_row.get("tackleEvade")
                _fold = (math.trunc(float(_agility) / 10.0)
                         if _agility is not None else 0.0)
                tackle_block[0, idx] = float(_block_base or 0.0) + _fold
                tackle_evade[0, idx] = float(_evade_base or 0.0) + _fold
                # Claimed fighters ride the claimed row's MP verbatim
                # (incl. fetched 0), never the falsy-or-3 rewrite above.
                if (actor.get("claimed_monster_id") is not None
                        and grade.get("movement_points") is not None):
                    mp_max[0, idx] = float(grade["movement_points"])
                # Enemy initiative is 4 x grade agility, exact on every
                # harvested live_fights2 monster (Purple Piwi grade 2:
                # agility 38, initiative 152; Blue Piwi grade 5: 50 -> 200).
                # A captured fighter's own initiative is ground truth and
                # wins; the raw Touch table supplies agility where the graph
                # grade dropped it. Last resort is the unverified fallback
                # 4 x grade level, documented here rather than randomised.
                if actor.get("initiative") is not None:
                    initiative[0, idx] = float(actor["initiative"])
                else:
                    agility = _agility
                    if agility is not None:
                        initiative[0, idx] = 4.0 * float(agility)
                    else:
                        initiative[0, idx] = 4.0 * float(grade.get("level") or 1)
                # Harvested permanent_damage_percent is 10 for every
                # live_fights2 fighter, foes included, and env `power` is
                # exactly that percent bonus. Enemies carry the constant;
                # the player slot stays 0 (callers own player power).
                power[0, idx] = 10.0
                # Collision-formula level: a fighter-carried `level` wins
                # (the `_identity_profile` precedence), else the resolved
                # grade's own level -- the same grade build() already
                # prices resists/initiative from -- else the last-resort 1.
                level[0, idx] = float(actor.get("level") or grade.get("level") or 1)
                _push = _push_ctx_from_grade(grade, actor)
                push_bonus[0, idx] = _push["push_bonus"]
                push_reduction[0, idx] = _push["push_reduction"]
        if len(actors) > 1 and actors[0].get("cell") is not None and actors[1].get("cell") is not None:
            base_dist = manhattan(actors[0]["cell"], actors[1]["cell"])
        # Pairwise Manhattan from the recorded cells, exact for every pair
        # whose cells are both known; pairs touching a cell-less or padding
        # slot fall back to the player<->first-foe base distance, diagonal 0.
        for i in range(n):
            for j in range(n):
                if i == j:
                    dist[0, i, j] = 0.0
                elif (i < len(actors) and j < len(actors)
                      and actors[i].get("cell") is not None
                      and actors[j].get("cell") is not None):
                    dist[0, i, j] = float(manhattan(actors[i]["cell"], actors[j]["cell"]))
                else:
                    dist[0, i, j] = float(base_dist)
        # Tackle (w52): the enemy branch above stamps both keys from
        # the grade (raw tackle bases + trunc(agility/10) fold, the
        # build_dataset 97a88fd mirror), so env's both-keys gate reads
        # sourced values on live boards; unresolved/raw-missing slots
        # read the honest 0 base (+0 fold with no agility). Player
        # slot: fighter-carried pair verbatim else 0. No lock/dodge
        # keys are emitted (no grade field ships them) -- that is the
        # coordination note for generate_encounters'
        # _write_default_regime, which derives its tackle pair from
        # spec lock/dodge: it keeps pre-stamped enemy tackle values
        # (both keys) and stamps only the player slot from the regime.
        spec = {
            "hp": hp, "max_hp": max_hp, "ap_max": ap_max, "mp_max": mp_max,
            "power": power, "res": res, "dist": dist,
            "initiative": initiative, "alive": alive,
            "first_team": np.zeros((1,), dtype=np.int32),
            "level": level, "push_bonus": push_bonus,
            "push_reduction": push_reduction,
            "wisdom": wisdom, "pa_dodge": pa_dodge, "pm_dodge": pm_dodge,
            "tackle_block": tackle_block, "tackle_evade": tackle_evade,
        }
        # Boss identity, live style: resolve each enemy slot from its priced
        # kit + observable profile (`boss_spec_columns`, lazy
        # `monster_match` import inside it -- absent module or no resolution
        # leaves this spec exactly as built above). A resolved boss adds
        # `monster_id`/`boss` and the `boss_rules.columns_for` rule block.
        _casts = {ai: [{"spell_id": r.get("spell_id")} for r in rows]
                  for ai, rows in slots.items()}
        _profiles: Dict[int, dict] = {}
        for idx, actor in enumerate(actors):
            if idx == 0:
                continue
            _mid, _grade = self._enemy_grade(actor)
            # Published-fields-only profile (`_identity_profile`): with
            # no grade it is built from raw actor presence alone, never
            # from the sentinel-filled spec arrays above (actor hp as
            # max_hp, current-or-6 ap_max, zero resists), which under
            # the matcher's tolerance-0 constraints resolved nothing.
            _profiles[idx] = _identity_profile(actor, _grade, spawn_tracker)
            # Phase-2 pricing context (matcher phase 1 ignores the key):
            # the player's published resists are the target resists the
            # enemy's observed `dealt` was actually taken against.
            _tgt_vec = _actor_resist_vector(player)
            if _tgt_vec is not None:
                _profiles[idx]["target_res"] = _tgt_vec
            _raw_ids = _actor_spell_ids(actor)
            # Observed damage threaded into the casts: per-cast `dealt`
            # rows or aggregated `observed_damage` slots the actor dict
            # carries (live_data shapes). Absent damage sources leave
            # the casts exactly as the historical damage-free build.
            _damage_lists = _damage_lists_from_sources(
                [actor.get(key) for key in
                 ("observed_damage", "dealt", "damage", "observed_casts",
                  "casts")])
            if _raw_ids:
                _casts[idx] = _casts_with_observed_damage(
                    _raw_ids, _damage_lists)
            elif _damage_lists:
                _casts[idx] = _casts_with_observed_damage(
                    [r.get("spell_id") for r in _casts.get(idx, ())],
                    _damage_lists)
        spec.update(boss_spec_columns(_casts, _profiles, n, self.monsters))
        # Grid mode (opt-in by presence): emit per-actor cell + arena_id only
        # when every slotted actor carries a recorded cell and an arena can be
        # resolved. Missing cell/map => no grid keys => pairwise replay/step,
        # which is the documented fallback. A grid spec also stamps the S6
        # `cell_obs` marker, so grid packs carry the own-cell obs block;
        # pairwise specs never do.
        cells = np.full((1, n), -1, dtype=np.int32)
        all_cells = True
        for idx, actor in enumerate(actors):
            c = actor.get("cell")
            if c is None:
                all_cells = False
                break
            cells[0, idx] = int(c)
        _map_id = int(map_id) if map_id is not None else None
        if _map_id is None:
            for actor in actors:
                # map_id may be attached by caller (replay passes it via build kw).
                if actor.get("_map_id") is not None:
                    _map_id = int(actor["_map_id"])
                    break
        map_id = _map_id
        if all_cells and map_id is not None:
            try:
                from combat.encounter import grid_arenas as _ga
                _ga.get_arena(map_id, with_los=True)
                spec["cell"] = cells
                spec["arena_id"] = np.asarray([map_id], dtype=np.int32)
                spec["cell_obs"] = np.ones((1,), dtype=np.int32)
            except Exception:
                pass
        slot_spells = {ai: [r["spell_id"] for r in rows] for ai, rows in slots.items()}
        return spec, tables, slot_spells, grades_used


def replay_segment(segment: List[dict], adapter: FightAdapter) -> dict:
    cfg = adapter.cfg
    start = next(r for r in segment if r.get("event") == "fight_start")
    fighters0 = start.get("fighters") or []
    player_spells = start.get("spells") or []
    _pins: Dict[int, List[int]] = defaultdict(list)
    _pid = next(f["id"] for f in fighters0 if f.get("is_me"))
    _eids = [f["id"] for f in fighters0 if not f.get("is_me")]
    for _r in segment:
        for _x in (_r.get("new_log") or []):
            if _x.get("type") == "GameActionFightSpellCastMessage":
                _slot = 0 if _x.get("source") == _pid else (
                    1 + _eids.index(_x.get("source")) if _x.get("source") in _eids else 1)
                if _x.get("spell") not in _pins[_slot]:
                    _pins[_slot].append(_x.get("spell"))
    _map_id = start.get("map_id")
    # Per-fight first-seen-hp dict, local to this replay: `build` runs
    # once from the fight_start sighting (the segment's first poll), so
    # that hp is spawn_hp when max_hp is unpublished, and a fresh dict
    # per segment resets tracking between fights on a reused adapter.
    _spawn_hp_by_id: Dict[object, float] = {}
    spec, tables, slot_spells, grades_used = adapter.build(
        fighters0, player_spells, pins=dict(_pins), map_id=_map_id,
        spawn_hp_by_id=_spawn_hp_by_id)
    state = enc_env.initial_state(spec, tables, cfg)
    # `build`'s spec arrays are numpy; `env.step` indexes `dist` through the
    # backend's `.at`, which needs a backend array. Converting here (this
    # module only) keeps a pass-first replay from dying on
    # `'numpy.ndarray' object has no attribute 'at'` before any step lands.
    try:
        from combat.encounter.backend import XP as _XP
        state = {**state, "dist": _XP.asarray(state["dist"])}
    except Exception:
        pass

    player_id = next(f["id"] for f in fighters0 if f.get("is_me"))
    enemy_ids = [f["id"] for f in fighters0 if not f.get("is_me")]
    def slot_of(fid):
        if fid == player_id:
            return 0
        return 1 + enemy_ids.index(fid) if fid in enemy_ids else 1

    # recorded ticks for comparison snapshots
    ticks = [r for r in segment if r.get("event") == "fight_tick"]
    def snapshot_after(idx):
        # nearest tick at/after action index idx in segment order: use last tick seen so far in order
        return ticks[idx] if idx < len(ticks) else (ticks[-1] if ticks else None)

    actions: List[dict] = []
    snaps: List[Tuple[int, dict]] = []  # (segment idx, row with fighters)
    for seg_idx, r in enumerate(segment):
        if r.get("fighters"):
            snaps.append((seg_idx, r))
        for x in (r.get("new_log") or []):
            actions.append({**x, "_snap": r, "_seg_idx": seg_idx})
    casts = [a for a in actions if a.get("type") == "GameActionFightSpellCastMessage"]

    def snap_before_idx(seg_idx: int):
        prev = snaps[0][1] if snaps else start
        for idx, row in snaps:
            if idx >= seg_idx:
                return prev
            prev = row
        return prev

    def snap_at_or_after(seg_idx: int):
        for idx, row in snaps:
            if idx >= seg_idx:
                return row
        return snaps[-1][1] if snaps else start

    def snap_dist(snap_row):
        fs = {f.get("id"): f for f in (snap_row.get("fighters") or [])}
        pcell = (fs.get(player_id) or {}).get("cell")
        if pcell is None:
            pcell = snap_row.get("my_cell")
        ocell = None
        for f in (snap_row.get("fighters") or []):
            if not f.get("is_me"):
                ocell = f.get("cell")
                break
        if ocell is None and snap_row.get("enemy_cells"):
            ocell = snap_row["enemy_cells"][0]
        if pcell is None or ocell is None:
            return None
        return manhattan(pcell, ocell)

    def snap_actor_dists(snap_row):
        """Per-actor distance to nearest opponent from a snapshot's cells."""
        fs = snap_row.get("fighters") or []
        out = {}
        for f in fs:
            c = f.get("cell")
            if c is None:
                continue
            opps = [o for o in fs if bool(o.get("is_me")) != bool(f.get("is_me"))
                    and o.get("cell") is not None]
            if opps:
                out[f.get("id")] = min(manhattan(c, o["cell"]) for o in opps)
        return out

    def snap_pairwise_matrix(snap_row, slot_actors):
        """[N, N] pairwise Manhattan aligned to slots from a snapshot's cells.

        Pairs whose cells are both recorded are exact; the rest keep the env
        matrix's current entry (scalar fallback if a legacy state slips in).
        """
        cells = {f.get("id"): f.get("cell") for f in (snap_row.get("fighters") or [])
                 if f.get("cell") is not None}
        mat = np.zeros((cfg.n_actors, cfg.n_actors), dtype=np.float32)
        cur = np.asarray(state["dist"])
        for i in range(cfg.n_actors):
            for j in range(cfg.n_actors):
                if i == j:
                    continue
                idi = slot_actors[i].get("id") if i < len(slot_actors) else None
                idj = slot_actors[j].get("id") if j < len(slot_actors) else None
                if idi in cells and idj in cells:
                    mat[i, j] = float(manhattan(cells[idi], cells[idj]))
                elif cur.ndim == 3:
                    mat[i, j] = float(cur[0, i, j])
                elif cur.ndim == 2:
                    mat[i, j] = float(cur[0, i])
        return mat

    def sync_pairwise_dist(snap_row, slot_actors):
        """Re-impose recorded geometry on the env state.

        Grid mode (state carries `cell` + a valid arena stack): update
        per-actor cells from the snapshot where known and re-gather the
        pairwise dist matrix from the arena distance stack. Pairs with a
        missing cell keep the current matrix entry. This keeps replay on
        the grid path when the capture carried map+cells (so LoS/range are
        judged on arena geometry), and falls back silently when it didn't.

        Pairwise mode: re-impose the snapshot's pairwise Manhattan matrix.
        """
        from combat.encounter.backend import XP
        if "cell" in state and "arena_dist_stack" in state and "arena_id" in state:
            cells = {f.get("id"): f.get("cell") for f in (snap_row.get("fighters") or [])
                     if f.get("cell") is not None}
            cell_arr = np.asarray(state["cell"]).copy()
            for i, act in enumerate(slot_actors):
                if i >= cell_arr.shape[1]:
                    break
                cid = act.get("id")
                if cid in cells and cells[cid] is not None:
                    cell_arr[0, i] = int(cells[cid])
            arena = int(np.asarray(state["arena_id"])[0])
            dist_mat = np.asarray(state["dist"])[0].copy()
            if arena >= 0:
                dstack = np.asarray(state["arena_dist_stack"])
                if arena < dstack.shape[0]:
                    cb = cell_arr[0]
                    valid = cb >= 0
                    if valid.any():
                        sub = dstack[arena][np.clip(cb, 0, 559)[:, None],
                                           np.clip(cb, 0, 559)[None, :]].astype(np.float32)
                        sub = np.clip(sub, 0.0, float(cfg.max_dist))
                        ok = valid[:, None] & valid[None, :]
                        dist_mat = np.where(ok, sub, dist_mat)
                        np.fill_diagonal(dist_mat, 0.0)
            return {**state, "cell": XP.asarray(cell_arr),
                    "dist": XP.asarray([dist_mat], dtype=XP.float32)}
        mat = snap_pairwise_matrix(snap_row, slot_actors)
        return {**state, "dist": XP.asarray([mat], dtype=XP.float32),
                "dist_scalar_legacy": XP.asarray([False])}

    # -- Phase 1.5 instrumentation -------------------------------------------
    # Per-actor-step clean definition (replaces the old global
    # `unmapped_so_far`-nonempty poison, which discarded most comparisons
    # after the first inserted pass step):
    #   * an actor's compare entry is `clean` iff no cast BY THAT ACTOR was
    #     unmapped (spell not bound / AP overflow) since the last poll
    #     snapshot consumed -- dirt resets when a step's comparison snapshot
    #     is a new poll row, because per-step deltas re-baseline there;
    #   * inserted pass steps (replay alignment steps carrying the pass
    #     sentinel `spell == cfg.spells`) never dirty anyone: they are not
    #     recorded casts, so they cannot poison other actors' comparisons;
    #   * `cast_bound` per actor is the same test over the current interval
    #     only, and a step's `all_casts_bound` requires every recorded cast
    #     in the interval bound. Delta-HP entries are `clean` only under
    #     both (a victim's delta is contaminated by the caster's missed
    #     cast even when the victim itself dirtied nothing).
    _slot_actors_all = [next(f for f in fighters0 if f.get("is_me"))] + \
                       [f for f in fighters0 if not f.get("is_me")]
    _clean_state = {"since_poll": set(), "interval": set(), "prev_snap_seg": None}

    def _note_unmapped(slot):
        _clean_state["interval"].add(int(slot))

    def snap_at_or_after_idx(seg_idx: int):
        for idx, row in snaps:
            if idx >= seg_idx:
                return idx, row
        return (snaps[-1][0], snaps[-1][1]) if snaps else (seg_idx, start)

    def _actors_compare(snap):
        rec_by_id = {}
        if snap:
            for f in snap.get("fighters") or []:
                rec_by_id[f.get("id")] = f
        comp = {}
        for si, f in enumerate(_slot_actors_all):
            rf = rec_by_id.get(f.get("id")) or {}
            rhp, rap, rmp = rf.get("hp"), rf.get("ap"), rf.get("mp")
            env_hp = float(state["hp"][0, si]) if si < cfg.n_actors else 0.0
            env_ap = float(state["ap"][0, si]) if si < cfg.n_actors else 0.0
            env_mp = float(state["mp"][0, si]) if si < cfg.n_actors else 0.0
            if "alive" in state and si < cfg.n_actors:
                env_alive = bool(state["alive"][0, si])
            else:
                env_alive = env_hp > 0
            comp[str(f.get("id"))] = {
                "slot": si, "actor_id": f.get("id"),
                "env_hp": env_hp, "recorded_hp": rhp,
                "hp_abs_err": (abs(env_hp - rhp) if rhp is not None else None),
                "env_ap": env_ap, "recorded_ap": rap,
                "ap_abs_err": (abs(env_ap - rap) if rap is not None else None),
                "env_mp": env_mp, "recorded_mp": rmp,
                "mp_abs_err": (abs(env_mp - rmp) if rmp is not None else None),
                "env_alive": env_alive,
                "recorded_alive": (bool(rhp > 0) if rhp is not None else None),
            }
        return comp

    def _hp_compare_from(actors_compare):
        return {aid: {"env_hp": c["env_hp"], "recorded_hp": c["recorded_hp"],
                      "abs_err": c["hp_abs_err"]}
                for aid, c in actors_compare.items()}

    def _finish_clean(actors_compare, snap_seg):
        """Stamp `clean`/`cast_bound` on entries; return step-level clean info."""
        if snap_seg != _clean_state["prev_snap_seg"]:
            _clean_state["since_poll"] = set()
        effective = _clean_state["since_poll"] | _clean_state["interval"]
        all_bound = not _clean_state["interval"]
        clean_ids, dirty_ids = [], []
        for aid, entry in actors_compare.items():
            entry["cast_bound"] = entry["slot"] not in _clean_state["interval"]
            entry["clean"] = entry["slot"] not in effective
            (clean_ids if entry["clean"] else dirty_ids).append(entry["actor_id"])
        _clean_state["since_poll"] = set(effective)
        _clean_state["interval"] = set()
        _clean_state["prev_snap_seg"] = snap_seg
        return {"clean_actors": clean_ids, "dirty_actors": dirty_ids,
                "all_casts_bound": all_bound}

    def _winner_of():
        # Captures carry `won=None` (unrecorded): never invent a winner.
        for row in segment:
            if row.get("won") is not None:
                return row.get("won")
        return start.get("won")

    def _summarize_steps(steps):
        """Delta-HP per step (vs previous step / fight-start baseline) plus
        the Phase 1.5 aggregates. Mutates steps with `step_index` and
        `delta_hp_compare`; returns the additive aggregate dict."""
        prev_env = {}
        prev_rec = {}
        for f in _slot_actors_all:
            prev_env[str(f.get("id"))] = float(f.get("hp") or 0)
            prev_rec[str(f.get("id"))] = f.get("hp")
        hp_errs, clean_hp_errs = [], []
        ap_errs, mp_errs = [], []
        delta_errs, clean_delta_errs = [], []
        alive_agree = alive_total = unresolved = 0
        env_death: Dict[str, Optional[int]] = {}
        rec_death: Dict[str, Optional[int]] = {}
        seen_rec = set()
        for step_idx, step in enumerate(steps):
            step["step_index"] = step_idx
            delta_comp = {}
            for aid, entry in (step.get("actors_compare") or {}).items():
                if entry.get("hp_abs_err") is not None:
                    hp_errs.append(entry["hp_abs_err"])
                    if entry.get("clean"):
                        clean_hp_errs.append(entry["hp_abs_err"])
                if entry.get("ap_abs_err") is not None:
                    ap_errs.append(entry["ap_abs_err"])
                if entry.get("mp_abs_err") is not None:
                    mp_errs.append(entry["mp_abs_err"])
                # Env death is recorded whether or not a poll ever recorded
                # this actor: gating it on `recorded_alive` left an unseen
                # actor with env=rec=None, which then counted as an exact
                # death-step match it never earned.
                if entry.get("env_alive") is False and aid not in env_death:
                    env_death[aid] = step_idx
                if entry.get("recorded_alive") is not None:
                    alive_total += 1
                    seen_rec.add(aid)
                    if entry.get("env_alive") == entry.get("recorded_alive"):
                        alive_agree += 1
                    if aid not in rec_death and entry.get("recorded_alive") is False:
                        rec_death[aid] = step_idx
                else:
                    unresolved += 1
                env_delta = entry["env_hp"] - prev_env.get(aid, entry["env_hp"])
                rhp = entry.get("recorded_hp")
                pr = prev_rec.get(aid)
                rec_delta = (rhp - pr) if (rhp is not None and pr is not None) else None
                d_err = (abs(env_delta - rec_delta)
                         if rec_delta is not None else None)
                d_clean = bool(entry.get("clean") and step.get("all_casts_bound"))
                delta_comp[aid] = {"env_delta_hp": env_delta,
                                   "recorded_delta_hp": rec_delta,
                                   "abs_err": d_err, "clean": d_clean}
                if d_err is not None:
                    delta_errs.append(d_err)
                    if d_clean:
                        clean_delta_errs.append(d_err)
                prev_env[aid] = entry["env_hp"]
                prev_rec[aid] = rhp
            step["delta_hp_compare"] = delta_comp

        def _mean_max(xs):
            return ((sum(xs) / len(xs)) if xs else None,
                    (max(xs) if xs else None))

        hp_mean, hp_max = _mean_max(hp_errs)
        cl_mean, cl_max = _mean_max(clean_hp_errs)
        ap_mean, ap_max = _mean_max(ap_errs)
        mp_mean, mp_max = _mean_max(mp_errs)
        d_mean, d_max = _mean_max(delta_errs)
        cd_mean, cd_max = _mean_max(clean_delta_errs)
        # Exactness is defined only for actors a poll actually recorded
        # (`seen_rec`): an unseen actor's missing recorded step is not a
        # match, so its `exact` is None and it leaves both the exact
        # numerator and the seen denominator below. `death_step_total`
        # therefore counts seen actors only; `death_step_seen` names that
        # denominator explicitly for consumers summing exact/total.
        death_steps = {}
        for f in _slot_actors_all:
            aid = str(f.get("id"))
            e_step, r_step = env_death.get(aid), rec_death.get(aid)
            seen = aid in seen_rec
            death_steps[aid] = {"env_first_death_step": e_step,
                                "recorded_first_death_step": r_step,
                                "exact": (e_step == r_step) if seen else None,
                                "seen": seen}
        death_seen = sum(1 for d in death_steps.values() if d["seen"])
        unresolved_actors = [f.get("id") for f in _slot_actors_all
                             if str(f.get("id")) not in seen_rec]
        return {
            "hp_abs_err_mean": hp_mean, "hp_abs_err_max": hp_max,
            "ap_abs_err_mean": ap_mean, "ap_abs_err_max": ap_max,
            "mp_abs_err_mean": mp_mean, "mp_abs_err_max": mp_max,
            "clean_hp_abs_err_mean": cl_mean, "clean_hp_abs_err_max": cl_max,
            "clean_comparisons": len(clean_hp_errs),
            "delta_hp_abs_err_mean": d_mean, "delta_hp_abs_err_max": d_max,
            "delta_comparisons": len(delta_errs),
            "clean_delta_hp_abs_err_mean": cd_mean,
            "clean_delta_hp_abs_err_max": cd_max,
            "clean_delta_comparisons": len(clean_delta_errs),
            "alive_agreement": (alive_agree / alive_total) if alive_total else None,
            "alive_agree": alive_agree, "alive_total": alive_total,
            "death_steps": death_steps,
            "death_step_exact": sum(1 for d in death_steps.values()
                                     if d["exact"] is True),
            "death_step_total": death_seen,
            "death_step_seen": death_seen,
            "unresolved_comparisons": unresolved,
            "unresolved_actors": unresolved_actors,
            "winner": _winner_of(),
        }

    if getattr(cfg, "sequential_casts", False):
        seq_steps: List[dict] = []
        seq_unmapped = Counter()
        _slot_actors = [next(f for f in fighters0 if f.get("is_me"))] + \
                       [f for f in fighters0 if not f.get("is_me")]
        for cast in casts:
            want_slot = slot_of(cast.get("source"))
            want_team = 0 if cast.get("source") == player_id else 1
            _inserted_pass = 0
            for _guard in range(2 * cfg.n_actors + 2):
                if bool(state["done"][0]):
                    break
                if int(state["acting_team"][0]) == want_team \
                        and int(state["turn_pos"][0]) == want_slot:
                    break
                _pass = {"move": np.ones((1, cfg.n_actors), dtype=np.int32),
                         "spell": np.full((1, cfg.n_actors), cfg.spells, dtype=np.int32),
                         "target": np.zeros((1, cfg.n_actors), dtype=np.int32)}
                state = enc_env.step(state, _pass, tables, cfg)
                seq_unmapped["inserted_pass_step"] += 1
                _inserted_pass += 1  # alignment only: never dirties clean flags
            if bool(state["done"][0]):
                seq_unmapped["fight_already_done"] += 1
                _note_unmapped(want_slot)
                continue
            sid = cast.get("spell")
            if sid not in slot_spells.get(want_slot, []):
                seq_unmapped[f"spell_not_bound:{sid}"] += 1
                _note_unmapped(want_slot)
                continue
            s_slot = slot_spells[want_slot].index(sid)
            if float(state["ap"][0, want_slot]) \
                    < float(tables["spell_ap"][0, want_slot, s_slot]) - 1e-6:
                seq_unmapped["ap_overflow_casts"] += 1
                _note_unmapped(want_slot)
                continue
            _pd = snap_actor_dists(snap_before_idx(cast.get("_seg_idx", 0)))
            if _pd:
                state = sync_pairwise_dist(snap_before_idx(cast.get("_seg_idx", 0)),
                                           _slot_actors)
            _mv = 1
            if not bool(state["moved"][0, want_slot]):
                _adb = snap_actor_dists(snap_before_idx(cast.get("_seg_idx", 0)))
                _ada = snap_actor_dists(cast.get("_snap") or start)
                _db, _da = _adb.get(cast.get("source")), _ada.get(cast.get("source"))
                _mv = 0 if (_db is not None and _da is not None and _da < _db) else (
                    2 if (_db is not None and _da is not None and _da > _db) else 1)
            acts = {"move": np.ones((1, cfg.n_actors), dtype=np.int32),
                    "spell": np.full((1, cfg.n_actors), cfg.spells, dtype=np.int32),
                    "target": np.zeros((1, cfg.n_actors), dtype=np.int32)}
            acts["spell"][0, want_slot] = s_slot
            acts["move"][0, want_slot] = _mv
            acts["target"][0, want_slot] = (slot_of(cast.get("target"))
                                            if cast.get("target") is not None else 0)
            state = enc_env.step(state, acts, tables, cfg)
            snap_seg, snap = snap_at_or_after_idx(cast.get("_seg_idx", 0))
            env_hp = [float(state["hp"][0, i]) for i in range(cfg.n_actors)]
            actors_comp = _actors_compare(snap)
            clean_info = _finish_clean(actors_comp, snap_seg)
            seq_steps.append({"team": want_team, "spell_id": sid, "actor_slot": want_slot,
                              "spell_slot": int(s_slot),
                              "target_slot": int(acts["target"][0, want_slot]),
                              "env_hp": env_hp,
                              "env_ap": [float(state["ap"][0, i]) for i in range(cfg.n_actors)],
                              "env_mp": [float(state["mp"][0, i]) for i in range(cfg.n_actors)],
                              "recorded_tick_round": snap.get("round") if snap else None,
                              "hp_compare": _hp_compare_from(actors_comp),
                              "actors_compare": actors_comp,
                              "inserted_pass_steps": _inserted_pass,
                              **clean_info,
                              "env_done": bool(state["done"][0]),
                              "unmapped_so_far": dict(seq_unmapped)})
        _agg = _summarize_steps(seq_steps)
        _tt = 0
        _prev_team = None
        for _c in casts:
            _t = 0 if _c.get("source") == player_id else 1
            if _t != _prev_team:
                _tt += 1
                _prev_team = _t
        return {
            "fight_id": start.get("fight_id"),
            "map_id": start.get("map_id"),
            "actors": [{"slot": i, "name": f.get("name"), "id": f.get("id"),
                        "is_me": bool(f.get("is_me"))} for i, f in enumerate(fighters0)],
            "slot_spells": {str(k): v for k, v in slot_spells.items()},
            "grades_used": grades_used,
            "assumptions": adapter.assumptions,
            "casts_recorded": len(casts), "team_turns": _tt,
            "steps_replayed": len(seq_steps),
            "unmapped": dict(seq_unmapped),
            **_agg,
            "steps": seq_steps,
            "caveats": [
                "sequential micro-step replay: one env step per recorded cast",
                "env damage is deterministic expected value: per-step HP error "
                "includes live dice/crit variance by construction",
                "player resists/power and initiatives are documented defaults, "
                "not recorded values",
                "recorder poll gaps can omit casts; per-actor clean flags mark "
                "comparisons with no unmapped cast by that actor since the last "
                "poll (inserted pass steps never dirty them; see dirty_actors)",
            ],
            "unsupported_fields": ["cells/LoS/placement (env is 1-D distance)",
                                   "dice variance (env damage is crit-blended expected value)",
                                   "effects/durations beyond mech-table columns",
                                   "multiple spells per actor-turn beyond env AP-loop repeats"],
        }

    steps_report = []
    unmapped = Counter()
    # group casts into contiguous same-team runs = env team turns
    runs: List[List[dict]] = []
    for c in casts:
        team = 0 if c.get("source") == player_id else 1
        if runs and runs[-1][0] == team:
            runs[-1][1].append(c)
        else:
            runs.append([team, [c]])

    tick_cursor = 0
    for team, run_casts in runs:
        if bool(state["done"][0]):
            unmapped["fight_already_done"] += len(run_casts)
            break
        # env expects the acting team to match state; step flips each call.
        acting_now = int(state["acting_team"][0])
        _inserted_pass = 0
        if acting_now != team:
            # insert a pass step for the other team (recorded turn order mismatch)
            pass_actions = {"move": np.ones((1, cfg.n_actors), dtype=np.int32),
                            "spell": np.full((1, cfg.n_actors), cfg.spells, dtype=np.int32),
                            "target": np.zeros((1, cfg.n_actors), dtype=np.int32)}
            state = enc_env.step(state, pass_actions, tables, cfg)
            unmapped["inserted_pass_step"] += 1
            _inserted_pass = 1  # alignment only: never dirties clean flags
        acts = {"move": np.ones((1, cfg.n_actors), dtype=np.int32),
                "spell": np.full((1, cfg.n_actors), cfg.spells, dtype=np.int32),
                "target": np.zeros((1, cfg.n_actors), dtype=np.int32)}
        # Env applies ALL acting-team actors in one step (factored actions),
        # so map the first recorded cast per actor in this run; further
        # casts by the same actor are absorbed by the env AP loop (which
        # repeats that actor's assigned spell) when the AP budget covers
        # them, else counted as overflow.
        assigned: Dict[int, dict] = {}
        ap_spent: Dict[int, float] = defaultdict(float)
        for c in run_casts:
            a_slot = slot_of(c.get("source"))
            s_id = c.get("spell")
            if s_id not in slot_spells.get(a_slot, []):
                unmapped[f"spell_not_bound:{s_id}"] += 1
                _note_unmapped(a_slot)
                continue
            s_slot = slot_spells[a_slot].index(s_id)
            ap_spent[a_slot] += float(tables["spell_ap"][0, a_slot, s_slot])
            if a_slot in assigned:
                continue
            assigned[a_slot] = c
            acts["spell"][0, a_slot] = s_slot
            acts["target"][0, a_slot] = (slot_of(c.get("target"))
                                         if c.get("target") is not None else 0)
            _adb = snap_actor_dists(snap_before_idx(c.get("_seg_idx", 0)))
            _ada = snap_actor_dists(c.get("_snap") or start)
            _db, _da = _adb.get(c.get("source")), _ada.get(c.get("source"))
            acts["move"][0, a_slot] = 0 if (_db is not None and _da is not None and _da < _db) else (
                2 if (_db is not None and _da is not None and _da > _db) else 1)
        for a_slot, spent in ap_spent.items():
            if spent > float(spec["ap_max"][0, a_slot]) + 1e-6:
                unmapped["ap_overflow_casts"] += 1
                _note_unmapped(a_slot)
        first = run_casts[0]
        actor_slot = slot_of(first.get("source"))
        sid = first.get("spell")
        spell_slot = int(acts["spell"][0, actor_slot])
        target_slot = int(acts["target"][0, actor_slot])
        # Sync dist from recorded cells: the pre-cast snapshot's pairwise
        # Manhattan matrix is re-imposed for all slots before the step, so a
        # melee cast on a far foe is illegal in replay exactly as it would be
        # judged pairwise there.
        _pd = snap_actor_dists(snap_before_idx(first.get("_seg_idx", 0)))
        if _pd:
            _slot_actors = [next(f for f in fighters0 if f.get("is_me"))] + \
                           [f for f in fighters0 if not f.get("is_me")]
            state = sync_pairwise_dist(snap_before_idx(first.get("_seg_idx", 0)),
                                       _slot_actors)
        state = enc_env.step(state, acts, tables, cfg)
        # compare vs the recorded snapshot at/after the run's LAST cast
        snap_seg, snap = snap_at_or_after_idx(run_casts[-1].get("_seg_idx", 0))
        tick_cursor += 1
        env_hp = [float(state["hp"][0, i]) for i in range(cfg.n_actors)]
        actors_comp = _actors_compare(snap)
        clean_info = _finish_clean(actors_comp, snap_seg)
        steps_report.append({"team": team, "spell_id": sid, "actor_slot": actor_slot,
                             "spell_slot": int(spell_slot), "target_slot": int(target_slot),
                             "env_hp": env_hp,
                             "env_ap": [float(state["ap"][0, i]) for i in range(cfg.n_actors)],
                             "env_mp": [float(state["mp"][0, i]) for i in range(cfg.n_actors)],
                             "recorded_tick_round": snap.get("round") if snap else None,
                             "hp_compare": _hp_compare_from(actors_comp),
                             "actors_compare": actors_comp,
                             "inserted_pass_steps": _inserted_pass,
                             **clean_info,
                             "env_done": bool(state["done"][0]),
                             "unmapped_so_far": dict(unmapped)})

    _agg = _summarize_steps(steps_report)
    return {
        "fight_id": start.get("fight_id"),
        "map_id": start.get("map_id"),
        "actors": [{"slot": i, "name": f.get("name"), "id": f.get("id"), "is_me": bool(f.get("is_me"))}
                   for i, f in enumerate(fighters0)],
        "slot_spells": {str(k): v for k, v in slot_spells.items()},
        "grades_used": grades_used,
        "assumptions": adapter.assumptions,
        "casts_recorded": len(casts), "team_turns": len(runs),
        "steps_replayed": len(steps_report),
        "unmapped": dict(unmapped),
        **_agg,
        "steps": steps_report,
        "caveats": [
            "recorder new_log is poll-based: casts between polls can be missing "
            "from the segment, so late comparisons may include damage from "
            "unrecorded casts (see unmapped_so_far per step)",
            "env damage is deterministic expected value: per-step HP error "
            "includes live dice/crit variance by construction",
            "player resists/power and initiatives are documented defaults, "
            "not recorded values",
        ],
        "unsupported_fields": ["cells/LoS/placement (env is 1-D distance)",
                               "dice variance (env damage is crit-blended expected value)",
                               "effects/durations beyond mech-table columns",
                               "multiple casts per turn beyond the first"]
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fight-id", type=int, default=3440)
    ap.add_argument("--capture", default="/tmp/opencode/fight_capture.jsonl")
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.capture).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    segs: List[dict] = []
    cur: Optional[List[dict]] = None
    for r in rows:
        if r.get("event") == "fight_start":
            cur = [r]; segs.append(cur)
        elif cur is not None:
            cur.append(r)
        if r.get("event") == "fight_end":
            cur = None
    seg = next((s for s in segs if s[0].get("fight_id") == args.fight_id), None)
    if seg is None:
        print(f"fight {args.fight_id} not in capture; segments: {[s[0].get('fight_id') for s in segs]}")
        return 1
    adapter = FightAdapter(Config())
    report = replay_segment(seg, adapter)
    out = ROOT / "data" / "game_graph" / f"sim_parity_fight_{args.fight_id}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("fight_id", "map_id", "slot_spells", "grades_used", "casts_recorded",
                       "team_turns", "steps_replayed", "unmapped", "hp_abs_err_mean", "hp_abs_err_max")},
                     indent=2))
    for s in report["steps"]:
        print(s)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
