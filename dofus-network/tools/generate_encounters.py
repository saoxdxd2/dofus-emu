"""Generate encounter corpora from game-graph spawn pools.

Samples subareas/monsters from the extracted game graph (spawn pools +
exact grades + learned enemy kits), places them on real map cells, and
emits an encounters.npz in the exact schema combat/encounter/train.py
consumes (same keys/dtypes as kaggle/tpu_selfplay/dataset/encounters.npz).

Player = the harvested live character (spells/hp from a live_fights
capture). Enemy group sizes follow the empirical distribution of the
harvested fights. This is Phase 4 generation: labels come from env
outcomes during training, not from a teacher.

Run: python3 tools/generate_encounters.py [--samples 4096] [--seed 11]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.env import Config  # noqa: E402
from combat.encounter.live_adapter import FightAdapter, manhattan  # noqa: E402
from combat.encounter.build_dataset import (  # noqa: E402
    CARRIED_SPEC_KEYS, DEFAULT_REGIME, _resolve_regime, folded_power_row)

GG = ROOT / "data/game_graph"
OUT = GG / "encounters_gen.npz"

# Per-class element sets for the `--build` budget-split archetypes ONLY
# (`build_shares`): env element order indices earth 1, fire 2, water 3,
# air 4; neutral 0 is never a budget-split element -- neutral damage
# scales with the strength stat, so in `%power` terms it reads the
# earth slot. Every breed carries exactly three of {earth, fire, water,
# air} plus neutral. Keyed by the distinctive breed-name token
# (breeds.jsonl names are codename forms, e.g. "Bellaphone Aura"),
# matched longest-first so e.g. "sacrier" wins over the "cra" substring
# inside it. The regime fold does NOT sample from this table: its pool
# is the kit's damage elements present per board (`_kit_damage_elements`,
# BD `pick_loadout` semantics, neutral included) -- w49-foldfix2 no
# longer folds over this hand table.
ELEMENT_INDEX = {"neutral": 0, "earth": 1, "fire": 2, "water": 3, "air": 4}
CLASS_ELEMENTS = {
    "feca": ("earth", "fire", "water"),
    "osamodas": ("air", "fire", "water"),
    "osa": ("air", "fire", "water"),
    "enutrof": ("earth", "fire", "water"),
    "enu": ("earth", "fire", "water"),
    "sram": ("air", "earth", "fire"),
    "xelor": ("air", "fire", "water"),
    "ecaflip": ("air", "earth", "water"),
    "eca": ("air", "earth", "water"),
    "eniripsa": ("air", "fire", "water"),
    "eni": ("air", "fire", "water"),
    "iop": ("air", "earth", "fire"),
    "cra": ("air", "earth", "fire"),
    "sadida": ("earth", "fire", "water"),
    "sacrier": ("air", "earth", "water"),
    "pandawa": ("air", "earth", "water"),
    "panda": ("air", "earth", "water"),
    "rogue": ("air", "fire", "water"),
    "roublard": ("air", "fire", "water"),
    "masqueraider": ("air", "earth", "water"),
    "masqueraid": ("air", "earth", "water"),
    "masq": ("air", "earth", "water"),
    "foggernaut": ("earth", "fire", "water"),
    "foggernauts": ("earth", "fire", "water"),
    "fog": ("earth", "fire", "water"),
    "bellaphone": ("air", "earth", "water"),
    "bella": ("air", "earth", "water"),
}

# w35/w36 physics columns (env families DURATION_CUT / DISPEL / ROLL_CLAMP /
# STEAL / IMMUNITY / COOLDOWN_MOD / SELF_TABLES in combat/encounter/env.py):
# registered only under --mech-tables like the other optional columns, so
# legacy packs keep their exact key set. Defaults mirror env.py's gather
# mapping (spell_cooldown_set -1.0 sentinel for unset, rest 0.0).
PHYSICS_COLUMNS = (
    "spell_duration_cut", "spell_dispel_spell", "spell_dispel_all",
    "spell_roll_clamp", "spell_roll_clamp_duration",
    "spell_steal_damage", "spell_steal_element",
    "spell_immunity_spell", "spell_immunity_duration",
    "spell_cooldown_mod_spell", "spell_cooldown_mod", "spell_cooldown_set",
    "spell_self_damage", "spell_self_damage_elem", "spell_self_heal",
)
PHYSICS_DEFAULTS = {col: (-1.0 if col == "spell_cooldown_set" else 0.0)
                    for col in PHYSICS_COLUMNS}

# Heuristic buff columns (live_adapter emits spell_buff_* only under
# mech_tables=True, priced by mechanics.buff_columns_for_effects) plus the
# heal-over-time tick columns (env.HOT_TABLES). Registered only under
# --mech-tables like every other optional column, so legacy packs keep
# their exact key set. `spell_buff_resist` is the per-element vector
# [B, N, S, 5]; `spell_buff_active` is per-target [B, N, S, N] (all-zero
# from the adapter: no already-buffed state at row-build time).
# `spell_buff_duration` [B, N, S] is the exact buff armed rounds (last
# priced buff row's duration, -1 permanent verbatim; env reads 0 as its
# spell_duration fallback), so a buff whose turns differ from the
# mechanic-max spell_duration arms its own rounds in regen packs.
BUFF_COLUMNS = (
    "spell_buff_ap", "spell_buff_mp", "spell_buff_power", "spell_buff_range",
    "spell_buff_resist", "spell_buff_shield", "spell_buff_active",
    "spell_buff_duration",
)
HOT_COLUMNS = (
    "spell_triggered_start_of_turn_heal", "spell_triggered_end_of_turn_heal",
)

# Invisibility armed rounds (live_adapter emits spell_invis_duration
# only under mech_tables=True, priced by
# mechanics.invis_columns_for_effects: last priced effect-150 row's
# duration verbatim, -1 permanent). Physics-only (env.INVIS_TABLES);
# registered only under --mech-tables like every other optional
# column, so legacy packs keep their exact key set and the env's
# state_add==150 fallback route.
INVIS_COLUMNS = (
    "spell_invis_duration",
)

# w49 grid-alignment carriage (live_adapter emits spell_test_los /
# spell_cast_in_line / spell_cast_in_diagonal only under
# mech_tables=True, priced off the level row by `_apply_grid_align`)
# plus the range boostability gate (spell_range_can_boost, 1.0 unless
# the level explicitly carries False). Registered only under
# --mech-tables like every other optional column, so legacy packs keep
# their exact key set; values flow from the adapter tables through
# `_pack_row_source` like every other mech column.
GRID_ALIGN_COLUMNS = (
    "spell_test_los", "spell_cast_in_line", "spell_cast_in_diagonal",
    "spell_range_can_boost",
)

# w49 telezone/range carriage (live_adapter emits the teleport/swap/
# carry/throw/zone family and the range-modifier amounts only under
# mech_tables=True, priced by mechanics.telezone_columns_for_effects /
# range_columns_for_effects in mechanic_columns_jsonl). These were
# never registered here, so --mech-tables packs silently dropped them
# at savez and teleport/range mechanics stayed dead in generated packs
# (regenprep blocker 1). Registered only under --mech-tables like every
# other optional column, so legacy packs keep their exact key set;
# values flow from the adapter tables through `_pack_row_source` in
# both write loops (boss and non-boss) like every other mech column.
# `spell_range_can_boost` already rides GRID_ALIGN_COLUMNS above.
TELEZONE_COLUMNS = (
    "spell_teleport_kind", "spell_teleport_ref", "spell_swap",
    "spell_carry", "spell_throw", "spell_zone_kind", "spell_zone_radius",
    "spell_zone_shape",
    "spell_zone_damage", "spell_zone_spell", "spell_zone_endturn",
    "spell_zone_duration", "spell_zone_elem",
)
RANGE_COLUMNS = (
    "spell_range_delta", "spell_range_spell_delta", "spell_range_spell",
    "spell_range_steal", "spell_range_lock", "spell_range_lock_spell",
)

# Living Aura family (live_adapter emits spell_aura_* only under
# mech_tables=True, priced by `_aura_columns_for_effects` in
# mechanic_columns_jsonl; env AURA_TABLES consumption): eight scalars
# [B, N, S] plus the ring vectors [B, N, S, R] priced per payload
# effect position. Registered only under --mech-tables like every
# other optional column, so legacy packs keep their exact key set;
# values flow from the adapter tables through `_pack_row_source` in
# both write loops (boss and non-boss) like every other mech column.
# R is the adapter's widest shipped spawn payload list, constant
# across one generator run, so packs stack.
AURA_COLUMNS = (
    "spell_aura_kind", "spell_aura_radius", "spell_aura_delta",
    "spell_aura_elem", "spell_aura_spell", "spell_aura_duration",
    "spell_aura_stride", "spell_aura_blocks", "spell_aura_ring_dmg",
    "spell_aura_ring_heal",
)

# w49 bestelemheal carriage (live_adapter emits spell_best_damage and the
# spell_heal_elem/spell_heal_pct/spell_heal_bonus routed-heal triple only
# under mech_tables=True, priced by `_best_component` /
# `_heal_routing_component` into scalar `table()` columns in
# FightAdapter.build). These were never registered here, so
# --mech-tables packs dropped them at savez and the env presence gates
# (BEST_ELEM_TABLES / HEAL_ROUTE_TABLES) stayed closed in generated packs
# (telezone/range precedent above). Registered only under --mech-tables
# like every other optional column, so legacy packs keep their exact key
# set; values flow from the adapter tables through `_pack_row_source` in
# both write loops (boss and non-boss) like every other mech column. All
# four are scalar [B, N, S] columns -- `spell_heal_elem` is a scalar
# element-index code per spell, NOT an `_elem` amount vector.
BESTELEM_HEAL_COLUMNS = (
    "spell_best_damage", "spell_heal_elem", "spell_heal_pct",
    "spell_heal_bonus",
)

# AP/MP parry + damage-multiplier + trigger-rule carriage (live_adapter
# stages spell_parry_*/spell_mult_*/spell_punishment_*/spell_charge_*
# only under mech_tables=True -- MECH_TABLE_ROW_KEYS /
# MECH_ELEM_TABLE_ROW_KEYS, priced by mechanics.parry_columns_for_effects
# (160-163), multiplier_columns_for_effects (2800s) and
# trigger_columns_for_effects (788/293); env PARRY_TABLES / MULT_TABLES /
# TRIGGER_TABLES consumption). These were never registered here, so
# --mech-tables packs dropped them at savez: 2965's parry priced -10 AP
# in the adapter but shipped packs carried neither the parry pool nor
# the multiplier/trigger physics (v19 audit §3 items 1,2,4). Registered
# only under --mech-tables like every other optional column, so legacy
# packs keep their exact key set; values flow from the adapter tables
# through `_pack_row_source` in both write loops. The mult pair is the
# [B, N, S, 5] vector sibling (MULT_CHANNELS order); durations are the
# scalar armed-rounds pair (-1 permanent verbatim).
PARRY_COLUMNS = (
    "spell_parry_ap", "spell_parry_mp", "spell_parry_duration",
    "spell_parry_trigger_mask",
)
MULT_COLUMNS = (
    "spell_mult_dealt", "spell_mult_received",
    "spell_mult_dealt_duration", "spell_mult_received_duration",
)
TRIGGER_COLUMNS = (
    "spell_punishment_cap", "spell_punishment_duration",
    "spell_charge_basic", "spell_charge_spell", "spell_charge_duration",
)

# w42/w49 player-stat ladder, slow-descent order: the user-declared
# default sheet STARTS the ladder, then the reduced tiers descend
# slowly as FULL-REGIME scalings of that sheet (max -> high -> mid ->
# low -> real); train.py's win gate advances a tier only after every
# mob is beaten at the current one. The enemy side takes no tier: it
# stays grade-real in every pack, untouched by every player write here.
STATS_PRESET_LADDER = ("default", "max", "high", "mid", "low", "real")

# w49 slow descent (user decision): the reduced tiers are NOT the old
# harvested power/res/hp tuples. Each is DEFAULT_REGIME x factor,
# applied to EVERY declared stat, round-half-up to int, floors AP/MP
# min 2, range/summons min 1, all others min 0 (no floor binds at
# these factors). Per-tier player vectors (hp/ap/mp/range/summons/
# res/element/power/parry/reduction/wisdom/crit/critdmg/fixed/
# collision/heals/lock/dodge/pa/pm):
#   default x1.00: 4500/12/6/6/6/35/1500/150/30/30/30/30/150/50/100/
#                  150/50/50/50/50/50/50
#   max     x0.90: 4050/11/5/5/5/32/1350/135/27/27/27/27/135/45/90/
#                  135/45/45/45/45/45/45
#   high    x0.75: 3375/9/5/5/5/26/1125/113/23/23/23/23/113/38/75/
#                  113/38/38/38/38/38/38
#   mid     x0.60: 2700/7/4/4/4/21/900/90/18/18/18/18/90/30/60/
#                  90/30/30/30/30/30/30
#   low     x0.45: 2025/5/3/3/3/16/675/68/14/14/14/14/68/23/45/
#                  68/23/23/23/23/23/23
SLOW_DESCENT_FACTORS = {"max": 0.90, "high": 0.75, "mid": 0.60, "low": 0.45}

# Harvested floor tier only: (power, res, hp_mult) verbatim, final tier.
STATS_PRESETS = {
    "real": (20, 0.0, 1.0),
}

# Carried spec keys a regime pack registers (BD's carried schema
# plus the BD primary-fold value itself). The regime `element` stat is
# CONSUMED by the regime fold below (`_apply_regime_fold`): written onto
# the primary element's slot of a per-element [B, N, 5] player power row
# (power+element there, scalar power elsewhere -- exactly one fold, in
# the power channel the env prices through its pickers; spell damage
# columns stay raw adapter dice EV). It is also carried as a spec key,
# scaled with its tier, for sheet evidence. `--build` budget-split packs
# keep their pre-existing shares semantics and take no fold.
DEFAULT_REGIME_SPEC_KEYS = CARRIED_SPEC_KEYS + ("element",)

# Tackle spec keys (env presence gate, w49-tackleemit): derived in
# `_write_default_regime` from the stamped spec lock/dodge -- NOT regime
# dict entries, so they stay out of DEFAULT_REGIME_SPEC_KEYS (whose
# values the regime dict carries verbatim). Registered in pack rows
# under the same `_preset_regime` gate as the carried keys.
TACKLE_SPEC_KEYS = ("tackle_block", "tackle_evade")


def _scaled_regime(factor: float):
    """DEFAULT_REGIME x `factor`, round-half-up to int per stat.

    Floors: ap_max/mp_max min 2, range_bonus/max_summons min 1, every
    other stat min 0. Returned through build_dataset's partial-regime
    merge (`_resolve_regime`, BD:96-108) as a full regime dict.
    Player-side only: this never reads or writes any enemy array.
    """
    partial = {}
    for key, value in DEFAULT_REGIME.items():
        scaled = int(float(value) * float(factor) + 0.5)
        if key in ("ap_max", "mp_max"):
            scaled = max(2, scaled)
        elif key in ("range_bonus", "max_summons"):
            scaled = max(1, scaled)
        else:
            scaled = max(0, scaled)
        partial[key] = float(scaled)
    return _resolve_regime(partial)


def regime_for_stats_preset(name: str):
    """Full player regime for a `--stats-preset` tier, or None.

    `default` is DEFAULT_REGIME exact; max/high/mid/low are its
    slow-descent scalings (SLOW_DESCENT_FACTORS); `real` (and empty)
    has no regime -- the harvested floor keeps its legacy writes.
    """
    if name == "default":
        return dict(DEFAULT_REGIME)
    if name in SLOW_DESCENT_FACTORS:
        return _scaled_regime(SLOW_DESCENT_FACTORS[name])
    return None


def stats_preset_tier(name: str, base_hp: float = 0.0):
    """`(power, res, hp_mult)` for a `--stats-preset` tier.

    Regime tiers (`default` and the slow-descent max/high/mid/low)
    read power/res from their regime and derive the hp multiplier
    from the encounter's own base player HP, so hp_mult x base lands
    on the regime hp in both the normal and the boss-curve paths
    (`_write_default_regime` then pins the exact regime hp). `real`
    is the pre-existing harvested tuple.
    """
    regime = regime_for_stats_preset(name)
    if regime is not None:
        mult = (float(regime["hp"]) / float(base_hp)
                if base_hp else 1.0)
        return (float(regime["power"]), float(regime["res"]), mult)
    return STATS_PRESETS[name]


def _write_default_regime(spec, regime=None) -> None:
    """Pin the player slot to a regime sheet on an adapter spec.

    `regime=None` is the w42 declared sheet (DEFAULT_REGIME exact);
    a mapping is merged over DEFAULT_REGIME via `_resolve_regime`,
    so the slow-descent tiers pin their scaled values through the
    same helper. Consumed channels: hp/max_hp, ap_max, mp_max, res
    on every element (power is the caller's tier-channel write, so
    --build archetype splits keep working). Carried only: every
    DEFAULT_REGIME_SPEC_KEYS entry on the player slot. Enemy slots
    keep whatever the adapter wrote (grade-real wisdom/pa_dodge/
    pm_dodge and grade-sourced tackle pair since w52; zeros on the
    other new keys); this helper never touches them. Tackle pair:
    player slot
    copied from the stamped lock/dodge below (adapter slots carry
    no lock/dodge, so the legacy enemy copy is 0.0).
    Enemy tackle exception (w52): the adapter stamps both tackle
    keys from the grade (raw tackle bases + trunc(agility/10) fold --
    no lock/dodge keys ride along), so pre-stamped enemy values
    survive this write (the lock copy would zero them); a bare spec
    with no pre-stamp keeps the legacy lock copy on every slot.
    """
    reg = dict(DEFAULT_REGIME) if regime is None else _resolve_regime(regime)
    spec["hp"][0, 0] = float(reg["hp"])
    spec["max_hp"][0, 0] = float(reg["hp"])
    spec["ap_max"][0, 0] = float(reg["ap_max"])
    spec["mp_max"][0, 0] = float(reg["mp_max"])
    spec["res"][0, 0, :] = float(reg["res"])
    n = int(np.asarray(spec["hp"]).shape[1])
    for key in DEFAULT_REGIME_SPEC_KEYS:
        arr = spec.get(key)
        if arr is None:
            arr = np.zeros((1, n), dtype=np.float32)
            spec[key] = arr
        arr[0, 0] = float(reg[key])
    # Tackle (env.initial_state presence-gates on BOTH keys): copy the
    # spec lock/dodge just stamped onto the player slot (tier-scaled
    # under slow descent; declared sheet verbatim, no fold). Enemy
    # slots: pre-stamped tackle_block/tackle_evade (FightAdapter's
    # grade-sourced pair, w52 -- stamped WITHOUT lock/dodge keys)
    # survive verbatim; copying lock/dodge there would zero the
    # fetched values. An unstamped key keeps the legacy copy
    # (adapter carries no lock/dodge, so 0.0 on enemy slots).
    for _tk, _lk in (("tackle_block", "lock"), ("tackle_evade", "dodge")):
        _pre = spec.get(_tk)
        _arr = _pre if _pre is not None else np.zeros((1, n), dtype=np.float32)
        _vals = np.array(np.asarray(spec[_lk], dtype=np.float32)[0, :],
                         dtype=np.float32)
        if _pre is not None and _vals.shape[0] > 1:
            _vals[1:] = np.asarray(_pre, dtype=np.float32)[0, 1:]
        _arr[0, :] = _vals
        spec[_tk] = _arr


def _class_elements(class_name: str):
    """The class's three build elements, env order (earth, fire, water, air)."""
    key = str(class_name).lower()
    for token in sorted(CLASS_ELEMENTS, key=len, reverse=True):
        if token in key:
            return tuple(sorted(CLASS_ELEMENTS[token],
                                  key=ELEMENT_INDEX.__getitem__))
    raise ValueError(
        f"no known element set for class {class_name!r} "
        f"(known: {sorted(set(CLASS_ELEMENTS) - {'osa', 'enu', 'eca', 'eni', 'panda', 'masq', 'fog', 'bella'})})")


def build_shares(build: str, class_name: str, build_element: str = ""):
    """`(chosen_elements, shares[5])` for a `--build` archetype.

    Budget-split table (shares of the tier budget B, env order
    neutral/earth/fire/water/air, neutral slot always 0 -- neutral reads the
    earth slot in the env):
      mono    [(earth|fire|water|air chosen)]            B in one element
      hybrid  [first two class elements, or named pair]   B/2 + B/2
      omni    [all three class elements]                  B/3 x 3
    Defaults are deterministic: mono = first class element in env order,
    hybrid = first two. `--build-element` overrides (one name for mono,
    `earth,fire` for hybrid); an element outside the class set refuses --
    a build cannot invest in an element the class does not carry.
    """
    elems = _class_elements(class_name)
    want = str(build_element or "").strip().lower()
    if build == "omni":
        if want:
            raise ValueError("--build-element does not apply to --build omni "
                             "(omni invests in all three class elements)")
        chosen = elems
    elif build == "mono":
        if not want:
            chosen = elems[:1]
        else:
            if "," in want or want not in ELEMENT_INDEX:
                raise ValueError(f"--build mono takes one element name, got {build_element!r}")
            if want not in elems:
                raise ValueError(
                    f"{want!r} is not a {class_name} build element (class set: "
                    f"{', '.join(elems)}); mono cannot invest outside the class set")
            chosen = (want,)
    elif build == "hybrid":
        if not want:
            chosen = elems[:2]
        else:
            pair = tuple(p.strip().lower() for p in want.split(","))
            if len(pair) != 2 or len(set(pair)) != 2 or any(
                    p not in ELEMENT_INDEX for p in pair):
                raise ValueError(
                    f"--build hybrid takes a pair like 'earth,fire', got {build_element!r}")
            outside = [p for p in pair if p not in elems]
            if outside:
                raise ValueError(
                    f"{', '.join(outside)} not in the {class_name} element set "
                    f"({', '.join(elems)}); hybrid cannot invest outside the class set")
            chosen = pair
    else:
        raise ValueError(f"unknown --build {build!r} (expected omni, mono or hybrid)")
    shares = np.zeros(5, dtype=np.float64)
    for name in chosen:
        shares[ELEMENT_INDEX[name]] = 1.0 / len(chosen)
    return chosen, shares


def _write_player_power(spec, budget, shares) -> None:
    """Write the player slot's power. `shares is None` is the legacy scalar
    write, byte-identical to before. With build shares the pack's power
    becomes [B, N, 5]: every actor's scalar broadcasts (monsters have no
    per-element stats), then the player row is replaced by budget*shares."""
    if shares is None:
        spec["power"][0, 0] = budget
        return
    if spec["power"].ndim == 2:
        spec["power"] = np.repeat(
            np.asarray(spec["power"])[..., None], 5, axis=2).astype(np.float32)
    spec["power"][0, 0] = (float(budget) * shares).astype(np.float32)


def _apply_regime_fold(spec, regime, subset) -> None:
    """Fold a regime's `element` stat onto the player power row.

    The pack's power becomes [B, N, 5] (every actor's scalar broadcasts,
    monsters included -- they have no per-element stats), then the player
    row is replaced by `folded_power_row` for this board's sampled
    subset: scalar regime power everywhere, power+element on each
    sampled element. This is the single fold application on the
    generated-pack path: env pricing (damage_elem / ticks / steals /
    zones through `_power_row_elems`/`_power_for`, heals through the
    fire slot) reads it, and the adapter's raw per-element dice EV in
    `spell_damage_elem` is left untouched.
    """
    if spec["power"].ndim == 2:
        spec["power"] = np.repeat(
            np.asarray(spec["power"])[..., None], 5, axis=2).astype(np.float32)
    spec["power"][0, 0] = folded_power_row(regime, subset)


def _kit_damage_elements(tables):
    """Env indices (0..4) the player kit actually damages with.

    The regime-fold sampling pool, mirroring BD `pick_loadout`'s
    elements-present draw (`build_dataset.pick_loadout`:
    `elements = sorted(by_element)` over damage rows, neutral
    included): summed `spell_damage_elem` over the player row when
    the vector is priced, else `spell_damage` grouped by
    `spell_element`. Neutral (0) is a sampled candidate element --
    a neutral subset folds the earth slot in `folded_power_row`
    (neutral prices on STR), BD's subset-conditional neutral fold.
    """
    vec = tables.get("spell_damage_elem")
    if vec is not None:
        summed = np.asarray(vec, dtype=np.float64)[0, 0].sum(axis=0)
        if float(summed.sum()) > 0.0:
            return [e for e in range(5) if summed[e] > 0.0]
    elem = np.asarray(tables["spell_element"])[0, 0].astype(np.int64)
    dmg = np.asarray(tables["spell_damage"], dtype=np.float64)[0, 0]
    present = [int(np.clip(elem[s], 0, 4)) for s in range(dmg.shape[0])
               if dmg[s] > 0.0]
    return sorted(set(present))


def _pack_row_source(k, spec, tables, cfg):
    """One encounter's [N, S] (or [N, S, 5] for `_elem`) row for pack key `k`.

    Priced where the adapter tables (or spec) carry the key -- those values
    already encode the fighter/spell row pricing -- else the zero-default
    fallback, with PHYSICS_DEFAULTS overriding the fill (spell_cooldown_set
    -1.0, matching env.py). Legacy keys keep the pre-existing fallback
    byte for byte (0.0 fill, `_elem` -> trailing 5).
    """
    if k in tables:
        src = np.asarray(tables[k])
    elif k in spec:
        src = np.asarray(spec[k])
    else:
        if k == "spell_buff_resist":
            shape = (1, cfg.n_actors, cfg.spells, 5)
        elif k in ("spell_mult_dealt", "spell_mult_received"):
            # Multiplier channel vectors ([B, N, S, 5], MULT_CHANNELS
            # order) -- same trailing-5 fallback as buff_resist, so a
            # pack whose adapter predates them mis-shapes nothing.
            shape = (1, cfg.n_actors, cfg.spells, 5)
        elif k == "spell_kill_creatures":
            # Env kill-gate F-id vector ([B, N, S, 8], 0-padded;
            # mechanics.KILL_CREATURE_SLOTS) -- the `_elem` trailing-5
            # fallback would mis-shape a pack whose adapter predates it.
            from combat.encounter.mechanics import KILL_CREATURE_SLOTS
            shape = (1, cfg.n_actors, cfg.spells, KILL_CREATURE_SLOTS)
        elif k == "spell_buff_active":
            shape = (1, cfg.n_actors, cfg.spells, cfg.n_actors)
        elif k.endswith("_elem"):
            shape = (1, cfg.n_actors, cfg.spells, 5)
        else:
            shape = (1, cfg.n_actors, cfg.spells)
        return np.full(shape, PHYSICS_DEFAULTS.get(k, 0.0),
                       dtype=np.float32)[0]
    if k == "spell_self_damage_elem" and src.ndim == 3:
        # live_adapter prices this column as a scalar dominant-element index
        # per spell ([1, N, S]); the pack contract is the per-element amount
        # vector ([B, N, S, 5] once stacked). Expand the priced index by the
        # priced spell_self_damage amount, so the vector sums to the scalar
        # column exactly like spell_damage_elem sums to spell_damage. With
        # no priced amount source the vector stays all-zero (the default).
        vec = np.zeros(src.shape + (5,), dtype=np.float32)
        dmg_src = tables.get("spell_self_damage",
                             spec.get("spell_self_damage")
                             if hasattr(spec, "get") else None)
        if dmg_src is not None:
            try:
                amt = np.broadcast_to(np.asarray(dmg_src, dtype=np.float32),
                                      src.shape)
            except ValueError:
                amt = None
            if amt is not None:
                idx = np.clip(src.astype(np.int64), 0, 4)
                np.put_along_axis(vec, idx[..., None],
                                  np.ascontiguousarray(amt)[..., None], axis=-1)
        return vec[0]
    return src[0]


def _sample_grid_cells(arena, count, rng):
    """`count` spawn cells from `arena` for a `--grid` board.

    `grid_arenas.sample_spawn_cells` expects a numpy Generator (that is
    what build_dataset passes); this module's rng is a `random.Random`,
    so derive a seeded Generator from it. Grid boards only -- the
    non-grid path never reaches here, so legacy packs are unchanged.
    """
    from combat.encounter import grid_arenas as _ga
    return _ga.sample_spawn_cells(
        arena, count, np.random.default_rng(rng.getrandbits(64)))


def main() -> int:
    ap = argparse.ArgumentParser(
        epilog="Player-stat ladder (--stats-preset), slow-descent order: "
               "default -> max -> high -> mid -> low -> real. `default` is "
               "the w42 declared sheet (hp4500, AP12/MP6, power150, res35, "
               "element1500 folded per board onto the sampled subset's "
               "power slots, plus the carried parry/reduction/"
               "wisdom/crit/lock/dodge/heals/collision/fixed-damage/"
               "max_summons/range fields); max/high/mid/low are that sheet "
               "scaled x0.90/x0.75/x0.60/x0.45 (round-half-up int per stat), "
               "and `real` is the harvested floor (power20, res0); the "
               "win-gated advance between tiers lives in "
               "combat/encounter/train.py. The enemy side stays grade-real "
               "under every tier.")
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--player-level", type=int, default=20)
    ap.add_argument("--groups", default="",
                    help="comma list of enemy-group sizes to sample (curriculum filter)")
    ap.add_argument("--include-bosses", action="store_true",
                    help="allow boss/miniboss monsters into the pool (final curriculum tier)")
    ap.add_argument("--real-stats", action="store_true",
                    help="fix player power/resist/hp at harvested-real values (held-out sets)")
    ap.add_argument("--class-name", default="",
                    help="breed name: build the player kit from that class's spells at --player-level")
    ap.add_argument("--build", default="", choices=["", "omni", "mono", "hybrid"],
                    help="player power archetype: split the tier budget B across the "
                         "class's elements (mono B in one, hybrid B/2+B/2, omni B/3 in "
                         "each of the class's three) and emit per-element power "
                         "[B,N,5]. Empty = legacy scalar power (unchanged packs).")
    ap.add_argument("--build-element", default="",
                    help="mono: the one element; hybrid: a pair like 'earth,fire'. "
                         "Defaults: mono = first class element in earth/fire/water/air "
                         "order, hybrid = first two. Must be in the class element set. "
                         "Without --build on a regime --stats-preset tier, fixes the "
                         "fold subset to that one element on every board (default: "
                         "per-board mono/hybrid/tri sample over the kit's damage "
                         "elements present, neutral included -- BD pool).")
    ap.add_argument("--grid", action="store_true",
                    help="emit grid-mode encounters (arena_id + per-actor cell, "
                         "real-map arenas from grid_arenas.pool); default off = "
                         "legacy pairwise packs, byte-identical to before.")
    ap.add_argument("--stats-preset", default="",
                    choices=["", "default", "max", "high", "mid", "low", "real"],
                    help="fixed player-stat tier for the win-gated curriculum "
                         "(default->max->high->mid->low->real; `default` = the "
                         "w42 declared sheet, see --help epilog). "
                         "Empty = random per-encounter sampling.")
    ap.add_argument("--mech-tables", action="store_true",
                    help="emit spell_kill/push/ap_delta/mp_delta/duration so observe() "
                         "widens, plus the physics-only triggered/state columns, the "
                         "w35/w36 physics columns (duration-cut/dispel/roll-clamp/"
                         "steal/immunity/cooldown-mod/self-damage), the heuristic "
                         "buff columns and the heal-over-time tick columns, the "
                         "summon columns and the per-element damage vectors "
                         "(spell_damage_elem + tick vectors; spell_damage then "
                         "carries the summed EV) the adapter computes under the "
                         "same flag; matching checkpoints must have the wider "
                         "observation (train.py zero-pads on --init)")
    ap.add_argument("--boss-pack", action="store_true",
                    help="every board carries a boss from the papycha rule table at its "
                         "dungeon-fetched grade (the monsters.jsonl grade nearest the "
                         "level its dungeon recommends, stats as-is), with its mechanic "
                         "in the rule columns")
    ap.add_argument("--boss-supported-only", action="store_true",
                    help="restrict --boss-pack to bosses whose condition the env simulates")
    ap.add_argument("--boss-player-ap", type=int, default=12,
                    help="PLACEHOLDER AP for boss-pack characters (a level-100+ build, not the "
                         "harvested level-20 sheet's 6 AP)")
    ap.add_argument("--boss-player-mp", type=int, default=5,
                    help="PLACEHOLDER MP for boss-pack characters")
    ap.add_argument("--hp-per-level", type=float, default=0.08,
                    help="PLACEHOLDER player HP curve above the harvested level-20 sheet: "
                         "hp = base * (1 + this * (level-20)). Real level-200 stats have not "
                         "been captured; the value is recorded in the npz metadata.")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    adapter = FightAdapter(Config(), mech_tables=bool(getattr(args, "mech_tables", False)))
    cfg = adapter.cfg

    pools = [json.loads(l) for l in (GG / "spawn_pools.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pools = [p for p in pools if p["monster_ids"]]
    monsters = adapter.monsters

    # empirical group-size distribution from harvested fights
    sizes = Counter()
    for path in sorted((GG / "live_fights").glob("fight_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        n_en = 0
        for poll in rec.get("polls") or []:
            foes = [f for f in (poll.get("fighters") or []) if not f.get("is_me")]
            n_en = max(n_en, len({f.get("id") for f in foes}))
        if n_en:
            sizes[min(n_en, cfg.enemies)] += 1
    size_choices = sorted(sizes) or [1, 2, 3]
    size_weights = [sizes[s] for s in size_choices] or [1, 1, 1]
    if args.groups:
        keep = {int(x) for x in args.groups.split(",") if x.strip()}
        pairs = [(s, w) for s, w in zip(size_choices, size_weights) if s in keep]
        size_choices = [s for s, _w in pairs]
        size_weights = [w for _s, w in pairs]
    print("group size empirical:", dict(sizes))

    # player loadout from first harvested fight
    first = json.loads(sorted((GG / "live_fights").glob("fight_*.json"))[0].read_text(encoding="utf-8"))
    player_spells = first.get("spells") or []
    # The harvested kit's weapon row (capture spell_id 0, `is_weapon`,
    # effect-100 weapon-hit line): breed books carry class spells only,
    # so a `--class-name` kit built from the breed table alone silently
    # drops the weapon spell the harvested character actually casts.
    # `kit_for_level` re-appends this exact row (fallback: the
    # spells.jsonl id-0 level row), and `player_kit_pins` retains it.
    harvested_weapon = next(
        (dict(sp) for sp in player_spells
         if sp.get("is_weapon") or sp.get("id") == 0), None)
    class_spell_ids = None
    kit_cache = {}
    pins_cache = {}
    by_spell = {}

    def player_pins_for(level, kit_rows):
        """Player-slot retention pins for a class kit at `level`.

        Returns {0: [...]} -- slot 0 is the player; enemy slots never
        receive pins (enemy generation is untouched). The pin list is
        `FightAdapter.player_kit_pins`'s retention policy (1 kill /
        1 heal / 1 summon / 1 weapon / 1 power-buff guaranteed within
        the 4-spell cap when the class book carries that mechanic at
        this level, in that pin order; mixed heal+damage spells count
        as heal-retained), cached per level
        because boss packs span levels 100..200. No class kit (the
        harvested level-20 character) -> {}: legacy packs unchanged.
        """
        if not class_spell_ids:
            return {}
        if level not in pins_cache:
            pins_cache[level] = {0: adapter.player_kit_pins(kit_rows)}
        return pins_cache[level]

    def kit_for_level(level):
        """The class kit at a level, cached: boss packs span levels 100..200."""
        if not class_spell_ids:
            return player_spells
        if level not in kit_cache:
            rows = []
            for sid in class_spell_ids:
                sp = by_spell.get(sid)
                if not sp or not sp.get("levels"):
                    continue
                elig = [lv for lv in sp["levels"]
                        if (lv.get("min_player_level") or 0) <= level]
                lv = (max(elig, key=lambda x: x.get("min_player_level") or 0) if elig
                      else sp["levels"][0])
                rows.append({"id": sid, "name": f"spell{sid}", "level": 1,
                             "spell_level_id": lv["level_id"],
                             "ap_cost": lv.get("ap_cost"),
                             "min_range": lv.get("min_range"),
                             "range": lv.get("range")})
            # Weapon retention at the source: breed books carry no
            # weapon spell, so append the harvested kit's weapon row
            # (spell_id 0, effect-100 line) verbatim when present,
            # else the spells.jsonl id-0 level row at this level.
            # `player_kit_pins` then guarantees it a slot; without the
            # row here there is nothing for the pin to retain.
            if all(r["id"] != 0 for r in rows):
                if harvested_weapon is not None:
                    rows.append(dict(harvested_weapon))
                elif by_spell.get(0) and by_spell[0].get("levels"):
                    sp0 = by_spell[0]
                    elig0 = [lv for lv in sp0["levels"]
                             if (lv.get("min_player_level") or 0) <= level]
                    lv0 = (max(elig0, key=lambda x: x.get("min_player_level") or 0)
                           if elig0 else sp0["levels"][0])
                    rows.append({"id": 0, "name": "spell0", "level": 1,
                                 "spell_level_id": lv0["level_id"],
                                 "ap_cost": lv0.get("ap_cost"),
                                 "min_range": lv0.get("min_range"),
                                 "range": lv0.get("range"),
                                 "is_weapon": True})
            kit_cache[level] = rows
        return kit_cache[level]

    if args.class_name:
        breeds = [json.loads(l) for l in
                  (GG / "breeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        want = args.class_name.lower()
        breed = next((b for b in breeds if want in str(b.get("name") or "").lower()), None)
        if breed is None:
            raise SystemExit(f"breed {args.class_name!r} not in game graph "
                             f"({[b.get('name') for b in breeds][:15]})")
        class_spell_ids = list(breed.get("spells") or [])
        # resolve each to its best level row <= player level, keep the spell's
        # own level id so the adapter can price it exactly
        by_spell = {}
        for line in (GG / "spells.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sp = json.loads(line)
            # id 0 rides along as the weapon-row fallback for
            # `kit_for_level` when the harvested kit carries no weapon.
            if sp["spell_id"] in class_spell_ids or sp["spell_id"] == 0:
                by_spell[sp["spell_id"]] = sp
        player_spells = kit_for_level(args.player_level)
        print(f"class kit {args.class_name}: {len(player_spells)} spells at level {args.player_level}")
    if args.boss_pack and not class_spell_ids:
        raise SystemExit("--boss-pack needs --class-name: a boss board is played at the boss's "
                         "own level, so the kit must come from the breed table, not from the "
                         "harvested level-20 character")
    p0 = next((p for p in (first.get("polls") or []) if p.get("fighters")), {})
    me = next((f for f in p0.get("fighters") or [] if f.get("is_me")), {})
    # Build archetype resolved once, before any sampling: no RNG is consumed
    # here, and without --build `build_shares_arr` stays None so every power
    # write below is the legacy scalar assignment and packs are unchanged.
    build_shares_arr = None
    build_chosen = ()
    if args.build:
        if not args.class_name:
            raise SystemExit("--build needs --class-name: the element set a build "
                             "invests in is per-class")
        try:
            build_chosen, build_shares_arr = build_shares(
                args.build, args.class_name, args.build_element)
        except ValueError as exc:
            raise SystemExit(str(exc))
        print(f"build {args.build}: budget split over {', '.join(build_chosen)} "
              f"(tier budget B as the total across those elements)")
    player_hp, player_ap, player_mp = me.get("hp") or 200, me.get("ap") or 6, me.get("mp") or 3

    def grade_in_band(mon, lo, hi):
        # Band [lo, hi], uniform over the monster's grades in it. Strict at
        # the bottom: no fallback to below-band grades (that fallback put
        # level-404 bosses into a level-20 training set). No HP cap: the old
        # life_points <= 1500 filter passed only 80/1291 in-band grades at
        # player level 200 and 289/1190 at level 100, silently restricting
        # high-level packs to the weakest sliver of the band; at level 20 it
        # passed everything, so the distortion was level-dependent. If the
        # band is empty for this monster, widen upward only: to the next
        # grade tier above `hi`, by at most one band width -- species that
        # top out below `lo` stay out, and far-above raid grades stay out.
        grades = [g for g in (mon.get("grades") or [])
                  if lo <= (g.get("level") or 0) <= hi
                  and (g.get("life_points") or 0) > 0]
        if not grades:
            above = [g for g in (mon.get("grades") or [])
                     if hi < (g.get("level") or 0) <= hi + (hi - lo)
                     and (g.get("life_points") or 0) > 0]
            if above:
                nxt = min(g.get("level") or 0 for g in above)
                grades = [g for g in above if (g.get("level") or 0) == nxt]
        return rng.choice(grades) if grades else None

    # `dist` arrives pairwise [N, N] from `adapter.build` (Manhattan between
    # the sampled cells), so the stacked pack column is [B, N, N] with no
    # generator-side geometry of its own.
    def first_team_of(spec, n_fighters):
        # The side holding the highest initiative acts first (ties to the
        # player side, as in build_dataset). Was hardcoded 0, so generated
        # packs always opened on the player whatever the monsters carried.
        inits = np.asarray(spec["initiative"], dtype=float)[0]
        if n_fighters < 2 or inits[0] >= inits[1:n_fighters].max():
            return 0
        return 1

    rows = {k: [] for k in ("spell_ap", "spell_damage", "spell_heal", "spell_rmin", "spell_rmax",
                            "spell_element", "spell_ally", "spell_dmg_min", "spell_dmg_max",
                            "spell_ids", "hp", "max_hp", "ap_max", "mp_max",
                            "power", "res", "dist", "initiative", "alive")}
    if args.mech_tables:
        # Every optional column the adapter emits under mech_tables=True
        # (live_adapter.FightAdapter.build): the five MECH_TABLES observe()
        # widens on, the TB/TE tick columns, the state-id columns, the
        # summon columns, the physics-only shield column, the
        # physics-only erosion columns (effect 776), the physics-only
        # invisibility column (effect 150, INVIS_COLUMNS), the w35/w36
        # PHYSICS_COLUMNS, the BUFF_COLUMNS and the HOT_COLUMNS, the
        # GRID_ALIGN_COLUMNS, the TELEZONE_COLUMNS + RANGE_COLUMNS
        # (teleport/swap/carry/throw/zone + range-modifier amounts),
        # the AURA_COLUMNS (Living Aura scalars + ring vectors), the
        # BESTELEM_HEAL_COLUMNS (1200 best-element amount + routed-heal
        # elem/pct/bonus triple), and the PARRY_COLUMNS /
        # MULT_COLUMNS / TRIGGER_COLUMNS (160-163 parry deltas, 2800s
        # multiplier vectors + duration pair, 788/293 punishment/charge).
        # Registering
        # only the five left generated packs
        # without ticks/state/summons even though the adapter computed them.
        # Gated on the flag exactly like the adapter, so legacy packs keep
        # the pre-fix key set and values byte for byte.
        for _mk in ("spell_kill", "spell_kill_creatures", "spell_kill_enemy",
                    "spell_kill_summoner", "spell_push", "spell_ap_delta",
                    "spell_mp_delta",
                    "spell_duration", "spell_triggered_start_of_turn",
                    "spell_triggered_end_of_turn", "spell_state_add",
                    "spell_state_remove", "spell_state_duration",
                    "spell_summon_bodies", "spell_summon_hp",
                    "spell_summon_damage", "spell_shield",
                    "spell_erosion_pct", "spell_erosion_duration",
                    "spell_eroded_pct", "spell_eroded_elem",
                    "spell_splash_pct",
                    "spell_damage_elem",
                    "spell_triggered_start_of_turn_elem",
                    "spell_triggered_end_of_turn_elem",
                    "spell_max_cast_turn",
                    "spell_max_cast_target", "spell_max_cast_fight",
                    "spell_initial_cooldown", "spell_global_cooldown",
                    "spell_min_cast_interval") + PHYSICS_COLUMNS \
                + BUFF_COLUMNS + HOT_COLUMNS + INVIS_COLUMNS \
                + GRID_ALIGN_COLUMNS + TELEZONE_COLUMNS + RANGE_COLUMNS \
                + AURA_COLUMNS + BESTELEM_HEAL_COLUMNS \
                + PARRY_COLUMNS + MULT_COLUMNS + TRIGGER_COLUMNS:
            rows[_mk] = []
    _preset_regime = regime_for_stats_preset(args.stats_preset)
    if _preset_regime is not None:
        # Carried regime columns ([B, N] scalars off the spec): registered
        # under every regime tier (default + slow-descent max/high/mid/
        # low), so those packs carry the full-regime player slot;
        # `real`/no-preset packs keep their exact legacy key set.
        # `_write_default_regime` fills the player slot;
        # `_pack_row_source` reads them off the spec like hp/power.
        # The tackle pair rides the same gate (stamped by
        # `_write_default_regime` from the spec lock/dodge).
        for _ck in DEFAULT_REGIME_SPEC_KEYS:
            rows[_ck] = []
        for _tk in TACKLE_SPEC_KEYS:
            rows[_tk] = []
    # Regime fold sampling pool (w49-foldfix): resolved once, before any
    # Regime fold sampling pool (w49-foldfix2): resolved once, before any
    # sampling -- no RNG is consumed here. The fold subset is sampled PER
    # BOARD at the write site (BD pick_loadout shape: focus count
    # mono 70% / hybrid 25% / tri 5% over the BD pool, primary uniform
    # then extras uniform without replacement; full element stat on every
    # sampled element per the declared sheet). Pool: `--build-element`
    # names a mono subset used on every board; else the kit's damage
    # elements present per board (`_kit_damage_elements`, BD
    # pick_loadout's elements-present pool, neutral included -- aligned
    # w49-foldfix2; the hand CLASS_ELEMENTS trio no longer feeds the
    # fold, only the --build budget shares). The fold itself applies
    # only on regime tiers without --build shares (the budget-split
    # archetypes keep their pinned semantics); legacy and `real` packs
    # keep scalar power bit for bit and consume no draws here.
    fold_named_idx = None
    if _preset_regime is not None and build_shares_arr is None:
        _want_el = str(args.build_element or "").strip().lower()
        if _want_el:
            if _want_el not in ELEMENT_INDEX:
                raise SystemExit(
                    f"--build-element {args.build_element!r} is not an element "
                    f"name (known: {', '.join(ELEMENT_INDEX)})")
            fold_named_idx = ELEMENT_INDEX[_want_el]
            print(f"regime fold: mono subset {{{_want_el}}} on every board")
        else:
            print("regime fold: per-board mono/hybrid/tri sample over "
                  "the kit's damage elements present (BD pool)")

    def _fold_subset(tables):
        """This board's sampled element subset (env indices), BD shape."""
        if fold_named_idx is not None:
            return {fold_named_idx}
        pool = _kit_damage_elements(tables)
        if not pool:
            return set()
        draw = rng.random()
        count = 1 if draw < 0.70 else 2 if draw < 0.95 else 3
        count = min(count, len(pool))
        primary = rng.choice(pool)
        subset = {primary}
        rest = [e for e in pool if e != primary]
        if count > 1 and rest:
            subset.update(rng.sample(rest, min(count - 1, len(rest))))
        return subset
    if args.grid:
        # Grid-mode carriage off the adapter spec: per-actor cells, the
        # arena id and the S6 `cell_obs` marker, registered only under
        # --grid so legacy packs keep their exact key set.
        # `_pack_row_source` reads them off the spec like hp/power.
        # w49-gridfix coexists: it also registers cell/arena_id in `meta`
        # below (fail-loud if the spec lacks them) and its int32 `out`
        # write at pack assembly overwrites these row values with the
        # identical spec values; `cell_obs` has no meta counterpart and
        # ships only via this rows registration.
        for _gk in ("cell", "arena_id", "cell_obs"):
            rows[_gk] = []
    # cell/arena_id stay empty (and unwritten) unless --grid: the adapter
    # emits spec["cell"] [1, N] int32 / spec["arena_id"] [1] only when a map
    # resolved, and both branches append from it under --grid below.
    meta = {"level": [], "monster_id": [], "boss": [], "group": [], "_classes": [],
            "first_team": [], "cell": [], "arena_id": []}
    band_lo, band_hi = args.player_level - 5, args.player_level + 15

    boss_table = []
    mates_by_subarea = {}
    if args.boss_pack:
        from combat.encounter import boss_rules
        rows.update({k: [] for k in boss_rules.RULE_COLUMNS})
        boss_table = [r for r in boss_rules.load_rules()
                      if r["monster_id"] in monsters
                      and (not args.boss_supported_only
                           or (r.get("supported", True) and r.get("primitive") != "none"))]
        # w46 fetched grades (correction pass): a boss's grade is FETCHED
        # from monsters.jsonl as-is, paired with its dungeon the way
        # build_dataset.boss_by_dungeon_level pairs them (BD:642-646) --
        # the species is met in a dungeon that recommends a specific
        # level, and the fetched grade is the monster grade whose level
        # is nearest that dungeon level (BD:643). GE's game graph carries
        # that grouping as papycha_boss_map.json ({dungeon, level,
        # monster_ids} per dungeon); Touch's dungeons_fr.json, which BD
        # joins through, is not part of GG. No uniform draw over all
        # grades, no cap, no scaling: fetched stats are the boss's real
        # stats. Species with no dungeon entry (the 4 Tynril variants in
        # the full table; none under --boss-supported-only) have no
        # fetched anchor and leave the draw pool.
        _papycha = json.loads((GG / "papycha_boss_map.json")
                              .read_text(encoding="utf-8"))
        dungeon_level_by_monster = {}
        for _entry in _papycha:
            for _mid in _entry.get("monster_ids") or []:
                dungeon_level_by_monster[int(_mid)] = int(_entry.get("level") or 0)
        _boss_rows_before = len(boss_table)
        boss_table = [r for r in boss_table
                      if dungeon_level_by_monster.get(int(r["monster_id"]))]
        if not boss_table:
            raise SystemExit("no boss rows resolve in the monster table")
        for mon in monsters.values():
            for sub in mon.get("subareas") or []:
                mates_by_subarea.setdefault(sub, []).append(mon["monster_id"])
        print(f"boss pack: {len(boss_table)} boss rows "
              f"({_boss_rows_before - len(boss_table)} without a papycha dungeon level excluded), "
              f"supported only={args.boss_supported_only}, "
              f"player HP curve=base*(1+{args.hp_per_level}*(level-20)) [PLACEHOLDER]")

    _attempts = 0
    while len(meta["group"]) < args.samples and _attempts < args.samples * 4:
        _attempts += 1
        if boss_table:
            row = rng.choice(boss_table)
            mon = monsters[row["monster_id"]]
            # Fetched grade (w46, BD:643 precedent): the monster grade
            # whose level is nearest the level this species' dungeon
            # recommends, stats exactly as shipped in monsters.jsonl.
            # The pre-w46 uniform draw over all grades put raid grades
            # (monster level 440/800+) on ordinary boards; the fetch
            # clusters grades at dungeon levels instead. Ties take the
            # first grade at the minimal distance, as BD's min() does.
            # No artificial level cap on the fetched grade: a level-200
            # dungeon boss whose shipped grades sit at monster level 220
            # enters at 220, fetched as-is.
            dungeon_level = dungeon_level_by_monster[int(row["monster_id"])]
            grades = [g for g in (mon.get("grades") or [])
                      if (g.get("life_points") or 0) > 0
                      and 1 <= int(g.get("level") or 0)]
            if not grades:
                continue
            # The boss enters at its fetched grade, not at the player's band
            # and not under the 1500 HP trash-mob cap: its HP and resists
            # ARE the mechanic.
            grade = min(grades, key=lambda g: abs(
                int(g.get("level") or 0) - dungeon_level) or 0)
            # The character side is capped at level 200; the fetched boss
            # grade can sit above it. Kit / player level clamp, boss
            # grade fetch does not.
            boss_level = max(1, min(200, int(grade.get("level") or args.player_level)))
            player_spells = kit_for_level(boss_level)
            _grid_map = None
            if args.grid:
                from combat.encounter import grid_arenas as _ga
                _pool = _ga.arena_pool()
                _grid_map = int(_pool[int(rng.randrange(len(_pool)))])
                _arena = _ga.get_arena(_grid_map, with_los=True)
                _cells = _sample_grid_cells(_arena, 1 + cfg.enemies, rng)
                pcell = int(_cells[0])
            else:
                pcell = rng.randrange(560)
            fighters = [{"id": 4404438, "name": "Myai", "cell": pcell,
                         "hp": player_hp * (1.0 + args.hp_per_level * max(0, boss_level - 20)),
                         "ap": args.boss_player_ap, "mp": args.boss_player_mp, "is_me": True,
                         # No harvested strength exists for a boss-pack level;
                         # the adapter's documented fallback is 4 x level.
                         "level": boss_level}]
            ecell = pcell
            if args.grid:
                ecell = int(_cells[1]); _ei = 2
            else:
                ecell = pcell
                for _try in range(50):
                    cand = rng.randrange(560)
                    if 2 <= manhattan(pcell, cand) <= 10:
                        ecell = cand
                        break
                _ei = 2
            # w52: the fighter carries the claimed (monster_id, grade)
            # row it was sampled from -- the adapter stamps that exact
            # grade's resists/wisdom/dodges/tackle instead of
            # re-resolving by name+hp (first-exact-life / same-name
            # variant drift). MP is verbatim: fetched 0 stays 0 (the
            # falsy `or 3` rewrote 3944/3972/4649 to 3); 3 binds only
            # when the grade field is absent.
            fighters.append({"id": -1, "name": mon.get("name_id"), "cell": ecell,
                             "hp": grade.get("life_points") or 100,
                             "ap": grade.get("action_points") or 6,
                             "mp": (grade.get("movement_points")
                                    if grade.get("movement_points") is not None else 3),
                             "is_me": False,
                             "claimed_monster_id": int(row["monster_id"]),
                             "claimed_grade": grade.get("grade")})
            levels = [boss_level, int(grade.get("level") or 0)]
            mids = [0, int(row["monster_id"])]
            bosses = [False, True]
            # Adds come from the boss's own subarea at the boss's own level, so the
            # fight is the dungeon's fight rather than a boss next to level-20 trash.
            mate_pool = [m for s in (mon.get("subareas") or [])
                         for m in mates_by_subarea.get(s, []) if m != row["monster_id"]]
            rng.shuffle(mate_pool)
            for mate_id in mate_pool:
                if len(fighters) > cfg.enemies:
                    break
                mate = monsters.get(mate_id) or {}
                mate_ref = int(grade.get("level") or boss_level)
                mate_grades = [g for g in (mate.get("grades") or [])
                               if abs(int(g.get("level") or 0) - mate_ref) <= 20]
                if not mate_grades:
                    continue
                mg = rng.choice(mate_grades)
                if args.grid:
                    mcell = int(_cells[_ei]); _ei += 1
                else:
                    mcell = pcell
                    for _try in range(50):
                        cand = rng.randrange(560)
                        if 2 <= manhattan(pcell, cand) <= 10:
                            mcell = cand
                            break
                # Claimed (monster_id, grade) + verbatim MP: see the
                # boss fighter above (w52).
                fighters.append({"id": -len(fighters), "name": mate.get("name_id"),
                                 "cell": mcell, "hp": mg.get("life_points") or 100,
                                 "ap": mg.get("action_points") or 6,
                                 "mp": (mg.get("movement_points")
                                        if mg.get("movement_points") is not None else 3),
                                 "is_me": False,
                                 "claimed_monster_id": int(mate_id),
                                 "claimed_grade": mg.get("grade")})
                levels.append(int(mg.get("level") or 0))
                mids.append(int(mate_id))
                bosses.append(bool(mate.get("is_boss") or mate.get("is_mini_boss")))
            if len(fighters) > 2:
                # w44 boss shuffle, mirroring build_dataset.boss_shuffle
                # (w43): the boss sat in the first enemy slot on every
                # board, which teaches boss==slot1. Draw its slot
                # uniformly over the enemy slots on this board and move
                # the boss fighter there; fighters/levels/mids/bosses
                # move together, so the adapter spec, the boss flag and
                # the rule columns (computed from mids below) all follow
                # the drawn slot. The draw lives only on this boss-pack
                # path -- none when no boss is placed, and none for a
                # solo boss (no placement choice) -- so non-boss
                # generation stays bit-identical.
                _boss_pos = rng.randrange(1, len(fighters))
                for _lst in (fighters, levels, mids, bosses):
                    _lst.insert(_boss_pos, _lst.pop(1))
            # Player-slot kit pins only (slot 0): boss-critical kill /
            # heal / summon spells survive the damage-top-4 truncation.
            spec, tables, _slots, _grades = adapter.build(
                fighters, player_spells,
                pins=player_pins_for(boss_level, player_spells),
                map_id=_grid_map)
            if args.stats_preset:
                # `real` pins the harvest (resist_percent 0 on every
                # live_fights2 poll); regime tiers derive power/res/
                # hp_mult from their (scaled) regime and this
                # boss-curve base HP, then pin the regime sheet below.
                _pw, _rs, _hp_mult = stats_preset_tier(
                    args.stats_preset, float(spec["hp"][0, 0]))
            else:
                _pw, _rs, _hp_mult = (20, 10.0, 1.0)
            _write_player_power(spec, _pw, build_shares_arr)
            spec["res"][0, 0, :] = _rs
            spec["hp"][0, 0] *= _hp_mult
            spec["max_hp"][0, 0] *= _hp_mult
            if _preset_regime is not None:
                _write_default_regime(spec, _preset_regime)
                if build_shares_arr is None:
                    _apply_regime_fold(spec, _preset_regime,
                                       _fold_subset(tables))
            for k in rows:
                if k in boss_rules.RULE_COLUMNS:
                    continue
                rows[k].append(_pack_row_source(k, spec, tables, cfg))
            rule_cols = boss_rules.columns_for(mids + [0] * (cfg.n_actors - len(mids)),
                                               cfg.n_actors)
            for k, v in rule_cols.items():
                rows[k].append(v)
            levels += [0] * (cfg.n_actors - len(levels))
            mids += [0] * (cfg.n_actors - len(mids))
            bosses += [False] * (cfg.n_actors - len(bosses))
            meta["level"].append(levels[: cfg.n_actors])
            meta["monster_id"].append(mids[: cfg.n_actors])
            meta["boss"].append(bosses[: cfg.n_actors])
            meta["group"].append(len(fighters) - 1)
            meta["_classes"].append(args.class_name or "Sram")
            meta["first_team"].append(first_team_of(spec, len(fighters)))
            if args.grid:
                if "cell" not in spec or "arena_id" not in spec:
                    raise SystemExit(
                        "w49-gridfix: --grid set but adapter spec lacks "
                        "cell/arena_id (missing="
                        f"{[k for k in ('cell', 'arena_id') if k not in spec]}, "
                        f"map_id={_grid_map}); refusing silent pairwise fallback")
                meta["cell"].append(
                    np.asarray(spec["cell"], dtype=np.int32)[0])
                meta["arena_id"].append(
                    int(np.asarray(spec["arena_id"])[0]))
            continue
        pool = rng.choice(pools)
        n_en = min(rng.choices(size_choices, weights=size_weights)[0], len(pool["monster_ids"]), cfg.enemies)
        eligible = pool["monster_ids"] if args.include_bosses else [
            m for m in pool["monster_ids"]
            if not (monsters.get(m) or {}).get("is_boss")
            and not (monsters.get(m) or {}).get("is_mini_boss")]
        if not eligible:
            continue
        chosen = rng.sample(eligible, min(n_en, len(eligible)))
        _grid_map = None
        if args.grid:
            from combat.encounter import grid_arenas as _ga
            _pool = _ga.arena_pool()
            _grid_map = int(_pool[int(rng.randrange(len(_pool)))])
            _arena = _ga.get_arena(_grid_map, with_los=True)
            _cells = _sample_grid_cells(_arena, 1 + len(chosen), rng)
            pcell = int(_cells[0])
        else:
            pcell = rng.randrange(560)
        fighters = [{"id": 4404438, "name": "Myai", "cell": pcell, "hp": player_hp,
                     "ap": player_ap, "mp": player_mp, "is_me": True,
                     # The harvested sheet carries no strength field; the
                     # adapter falls back to its documented 4 x level.
                     "level": args.player_level}]
        levels = [args.player_level]
        mids = [0]
        bosses = [False]
        _ei = 1
        for mid in chosen:
            mon = monsters.get(mid)
            if mon is None:
                continue
            grade = grade_in_band(mon, band_lo, band_hi)
            if grade is None:
                continue
            if args.grid:
                ecell = int(_cells[_ei]); _ei += 1
            else:
                # random cell at Manhattan distance 2..10 from the player
                ecell = pcell
                for _try in range(50):
                    cand = rng.randrange(560)
                    d = manhattan(pcell, cand)
                    if 2 <= d <= 10:
                        ecell = cand
                        break
            # Claimed (monster_id, grade) + verbatim MP: see the boss
            # fighter above (w52).
            fighters.append({"id": -len(fighters), "name": mon.get("name_id"),
                             "cell": ecell, "hp": grade.get("life_points") or 100,
                             "ap": grade.get("action_points") or 6,
                             "mp": (grade.get("movement_points")
                                    if grade.get("movement_points") is not None else 3),
                             "is_me": False,
                             "claimed_monster_id": int(mid),
                             "claimed_grade": grade.get("grade")})
            levels.append(grade.get("level") or 0)
            mids.append(mid)
            bosses.append(bool(mon.get("is_boss") or mon.get("is_mini_boss")))
        if len(fighters) < 2:
            continue
        # adapter resolves enemy by NAME (dataset_v2 names); game_graph names are
        # text ids in some builds -- resolve via dataset_v2 id->name when needed
        # Player-slot kit pins only (slot 0), as on the boss path above.
        spec, tables, _slots, _grades = adapter.build(
            fighters, player_spells,
            pins=player_pins_for(args.player_level, player_spells),
            map_id=_grid_map)
        # Stat curriculum: sample the player's power/resists/hp multiplier per
        # encounter (max-stats regimes down to harvested-real values), so the
        # policy learns mechanics across regimes instead of only at the
        # nerfed defaults (power=0/resist=0) the adapter defaults to.
        if args.real_stats or args.stats_preset == "real":
            _write_player_power(spec, 20, build_shares_arr)
            spec["res"][0, 0, :] = 10.0
            spec["power"][0, 0] = 20
            # Harvested player resist_percent is 0 in every element on every
            # live_fights2 poll (160 polls). The regime tiers keep their
            # scaled regime resists; only the real values pin 0.
            spec["res"][0, 0, :] = 0.0
            _hp_mult = 1.0
        elif args.stats_preset:
            # Fixed tiers of the win-gated ladder: start at the default
            # declared sheet, then max stats, nerf only after the policy
            # beats every mob at the current tier.
            _pw, _rs, _hp_mult = stats_preset_tier(
                args.stats_preset, float(spec["hp"][0, 0]))
            _write_player_power(spec, _pw, build_shares_arr)
            spec["res"][0, 0, :] = _rs
        else:
            _pw = rng.choices([0, 20, 60, 150], weights=[3, 3, 2, 1])[0]
            _write_player_power(spec, _pw, build_shares_arr)
            spec["res"][0, 0, :] = rng.uniform(0, 30)
            _hp_mult = rng.choices([1.0, 1.2, 1.5], weights=[4, 3, 2])[0]
        spec["hp"][0, 0] *= _hp_mult
        spec["max_hp"][0, 0] *= _hp_mult
        if _preset_regime is not None:
            # Exact regime sheet on top of the tier channel (the
            # mult above lands on the regime hp within float rounding;
            # this pin is exact, and adds the AP/MP caps + carried keys
            # at their scaled values). Player slot only.
            _write_default_regime(spec, _preset_regime)
            if build_shares_arr is None:
                # Regime fold (w49-foldfix): the declared element stat
                # lands on this board's sampled slots of a [B, N, 5]
                # player power row; damage columns stay raw adapter EV.
                _apply_regime_fold(spec, _preset_regime,
                                   _fold_subset(tables))
        for k in rows:
            rows[k].append(_pack_row_source(k, spec, tables, cfg))
        levels += [0] * (cfg.n_actors - len(levels))
        mids += [0] * (cfg.n_actors - len(mids))
        bosses += [False] * (cfg.n_actors - len(bosses))
        meta["level"].append(levels[: cfg.n_actors])
        meta["monster_id"].append(mids[: cfg.n_actors])
        meta["boss"].append(bosses[: cfg.n_actors])
        meta["group"].append(len(fighters) - 1)
        meta["_classes"].append(args.class_name or "Sram")
        meta["first_team"].append(first_team_of(spec, len(fighters)))
        if args.grid:
            if "cell" not in spec or "arena_id" not in spec:
                raise SystemExit(
                    "w49-gridfix: --grid set but adapter spec lacks "
                    "cell/arena_id (missing="
                    f"{[k for k in ('cell', 'arena_id') if k not in spec]}, "
                    f"map_id={_grid_map}); refusing silent pairwise fallback")
            meta["cell"].append(
                np.asarray(spec["cell"], dtype=np.int32)[0])
            meta["arena_id"].append(
                int(np.asarray(spec["arena_id"])[0]))

    out = {k: np.stack(v) for k, v in rows.items()}
    out["spell_element"] = out["spell_element"].astype(np.int32)
    out["spell_ids"] = out["spell_ids"].astype(np.int32)
    out["spell_ally"] = out["spell_ally"].astype(bool)
    out["alive"] = out["alive"].astype(bool)
    out["level"] = np.asarray(meta["level"], dtype=np.float32)
    out["monster_id"] = np.asarray(meta["monster_id"], dtype=np.int32)
    out["boss"] = np.asarray(meta["boss"], dtype=bool)
    out["group"] = np.asarray(meta["group"], dtype=np.int32)
    out["_classes"] = np.asarray(meta["_classes"])
    out["first_team"] = np.asarray(meta["first_team"], dtype=np.int32)
    # Grid keys written only under --grid (both branches fail loud above if
    # the adapter spec lacked them), so non-grid packs keep their exact
    # legacy key set.
    if args.grid:
        out["cell"] = np.asarray(meta["cell"], dtype=np.int32)
        out["arena_id"] = np.asarray(meta["arena_id"], dtype=np.int32)
    # Provenance, not training input: a boss corpus must carry the fact that its player
    # stats above level 20 come from a placeholder curve, or a later win rate gets read
    # as a measurement of a real level-200 character.
    out["boss_pack"] = np.asarray(bool(args.boss_pack))
    out["player_hp_per_level"] = np.asarray(float(args.hp_per_level))
    out["player_stats_source"] = np.asarray(
        "harvested_level20_plus_placeholder_hp_curve" if args.boss_pack else "harvested_level20")
    # Provenance for a build pack only: written solely under --build, so a
    # no-flag pack keeps its exact legacy key set and values.
    if build_shares_arr is not None:
        out["power_build"] = np.asarray(args.build)
        out["power_build_elements"] = np.asarray(",".join(build_chosen))
    # Provenance for regime tiers only: written solely under a regime
    # --stats-preset (default/slow-descent), so `real`/no-preset packs
    # keep their exact legacy key set.
    if _preset_regime is not None:
        out["stats_preset"] = np.asarray(args.stats_preset)
    # Provenance for the regime fold (w49-foldfix): written only when the
    # fold subset is pack-constant (named `--build-element` mono); the
    # per-board sampled-subset packs carry no key -- their subsets are
    # readable from the folded power rows themselves -- and legacy/
    # `real`/`--build` packs keep their exact key set.
    if fold_named_idx is not None:
        out["power_fold_element"] = np.asarray(
            str(args.build_element).strip().lower())
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(meta['group'])} encounters, group sizes {Counter(meta['group'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
