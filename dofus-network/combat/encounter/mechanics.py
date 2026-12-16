"""What a spell *does*, as the client's own tables say -- in a shape a network can read.

The encounter board used to carry seven numbers per spell slot (AP cost, two ranges, damage,
heal, element, ally-side). Everything a boss spell does besides putting a number on a health bar
was discarded before it reached the model: `touch_source.slot()` returns `None` unless the level
has a positive damage or heal line, which measured on the real kits drops 949 of 1,775 boss spell
levels (53.5%) and takes at least one spell away from 456 of 519 boss species. A policy cannot be
trained to react to a mechanic it is never told exists, so no amount of weight editing gets a summon,
a state or a pushback into the fight.

This module turns a `SpellLevel` row into a typed feature record:

  * `kind`  -- what the cast puts on the board, classified from the client's *own* fields
               (`category`, `bonusType`, `characteristic`) and, where those do not name it, the
               description template of the effect id. Not a hand-picked id list: the vocabulary
               is computed over all 700 published effect definitions.
  * `stat`  -- which characteristic a modifier moves, keyed by the client's characteristic id
               rather than by a name I would have to guess.
  * `when`  -- duration, delay, triggers, stack limit, casts per turn/target/fight, cooldown.
  * `where` -- range, line-of-sight, line/diagonal casting, cells that must be free or taken,
               and the raw target mask string, kept as an opaque categorical code.

`where` and `when` are deliberately not interpreted here. The mask alphabet (`a,A`, `h,m,i,s`,
`E869,A`, ...) is the client's private notation and I have no published decode for it; inventing
one is how a "summon" became a "hit" in the last pass. It ships as an input the network learns
from, and only the kinds whose *physics* `combat.encounter.env` actually simulates are marked
`MODELLED`. The rest are visible, countable and labelled as not-yet-simulated.

    python -m combat.encounter.mechanics            # coverage of the real boss kits
    python -m combat.encounter.mechanics --json
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# The kinds a cast can put on the board. Order is the feature layout: never renumber, append.
KINDS = (
    "damage", "heal", "kill", "summon", "glyph", "state_add", "cleanse",
    "push", "pull", "swap", "teleport", "ap_gain", "ap_loss", "mp_gain", "mp_loss",
    "stat_up", "stat_down", "other",
)
KIND_INDEX = {name: i for i, name in enumerate(KINDS)}

# Mechanics the environment applies for real. A kind that is not here reaches the network as an
# input and reaches the fight as nothing: the corpus has to say so rather than imply otherwise.
MODELLED = frozenset({"damage", "heal", "kill", "push", "pull", "ap_gain", "ap_loss",
                      "mp_gain", "mp_loss", "stat_up", "stat_down"})

# Effect ids whose semantics are settled by the client's own text, not by inference.
# 952 "#3 state deactivated" is the notification printed when a state ends (98
# shipped rows, 85 on state 56), not an add: the `_STATE` regex below would
# type it `state_add`, so it is settled here as `other`.
# 1008's shipped `class_Effects` text is "Summons #1" -- byte-identical to 181
# and 1011 -- so it is a summon here too (57 shipped spell-level rows in the
# graph carry it, e.g. spell 2796 "Grenados" diceNum 3113). 180 "Creates a
# double of the caster" and 405 "Kills and replaces with a summon" are
# different texts with different semantics and stay untyped by this map.
NAMED_KIND = {
    141: "kill", 181: "summon", 1011: "summon", 1008: "summon", 400: "glyph", 401: "glyph", 1091: "glyph",
    950: "state_add", 951: "cleanse", 952: "other", 132: "cleanse", 406: "cleanse",
    4: "teleport", 5: "push", 1041: "push", 6: "pull", 1042: "pull", 8: "swap",
    # 402's shipped template is byte-identical to 401's ("Sets a grade #2
    # glyph"), so it is a glyph here too.
    402: "glyph",
    # 1103 "Pushes back #1 cell(s)" is byte-identical to 5 (the client's
    # ACTION_FIGHT_PUSH_NO_DAMAGE); 3029 "Attracts by #1 cell(s)" is 6's pull
    # with damage (ACTION_CHARACTER_PULL_WITH_DAMAGE) -- the pull half prices
    # here, the damage half does not (see `live_adapter` module notes: the
    # client's push-damage formula needs the runtime displaced-cell count).
    1103: "push", 3029: "pull",
    # Teleport variants, templates unambiguous: 1106 symmetric, 1105 to the
    # other side of the caster, 1100 to the previous position, 1099 to the
    # turn-start cell, 2949 to a specific cell. Retention + label only --
    # the scalar-distance env cannot express landing cells.
    1106: "teleport", 1105: "teleport", 1100: "teleport", 1099: "teleport",
    2949: "teleport",
    # Damage *reduction* on the recipient (105/265/164 "Reduces damage by
    # ...", 1163 "x#1% damage sustained") used to fall through the generic
    # `"damage" in body` rule and price as outgoing damage in `encode_level`
    # (1163's shipped 95/63 roll reads 3,040 EV). Wrong direction: honest
    # `other` (unmodelled) beats wrong-direction damage until a DR kind is
    # sanctioned. 2850/2851 "Shield Splash (#1% of damage inflicted)" is a
    # damage-outcome-scaled shield, not an instant amount, so it is `other`
    # here; the percent rides `splash_columns_for_effects` below into the
    # env's physics-only `spell_splash_pct` table (env.SPLASH_TABLES).
    # 164 ("Reduces damage by #1%", percent form
    # of the same sentence) joins the set on the same semantics
    # (battle_solver.PROTECTION_EFFECT_KINDS groups it the same way).
    105: "other", 164: "other", 265: "other", 1163: "other", 2850: "other",
    2851: "other",
    # Shield grants (1040 flat, 1039 % of HP, 2849 % of level): no KINDS
    # entry fits without lying (`stat_up` would apply a % modifier, `heal`
    # would land on HP), so the kind label is `other` and the amount rides
    # the explicit `SHIELD_EFFECTS` id set below, checked before any
    # fallthrough in the adapters -- the STEAL_EFFECTS precedent, in mirror
    # image (steals borrow `damage` because env applies their damage half;
    # no existing kind applies a shield pool).
    1039: "other", 1040: "other", 2849: "other",
    # Erosion bonus (776 "#1% Erosion", characteristic 75): the generic
    # characteristic fallthrough (bonusType 0 -> sign +1) types it
    # `stat_up`, which would price a victim-side debuff as a friendly
    # stat gain -- the shield error in mirror image. Settled `other`
    # here like the shield ids above; the amount rides the explicit
    # `EROSION_EFFECTS` set below and arms the env's physics-only
    # `spell_erosion_*` tables (env.EROSION_TABLES).
    776: "other",
    # Eroded-HP damage (1092-1096 "#1% of the target's eroded HP inflicted
    # as <element> damage", category 2): the templates carry the word
    # "damage", so the generic fallthrough typed them `damage` and the
    # dice read as a flat hit -- a % of a runtime erosion pool is not a
    # flat amount. Settled `other` here like the shield ids; the percent
    # + element ride `eroded_columns_for_effects` below into the env's
    # physics-only `spell_eroded_*` tables (env.ERODED_TABLES). 1204
    # (best-element twin) stays unsettled and unpriced: its element is
    # the caster-stat channel owned by the best-element wave, and
    # row-building carries no caster stats to pick it with.
    1092: "other", 1093: "other", 1094: "other", 1095: "other",
    1096: "other",
    # AP/MP parry (160 "+# AP Parry" char27, 161 "+# MP Parry" char28 -- the
    # dodgePA/dodgePM boosts; 162 "-# AP Parry", 163 "-# MP Parry" -- the
    # deboosts, client `ACTION_CHARACTER_DEBOOST_ACTION_POINTS_LOST_DODGE`
    # :48945 / script.js:49410 `dodgePALostProbability`): neither removes
    # AP/MP itself, so the generic `_AP`/`_MP` wording rule below must
    # never type them `ap_loss`/`mp_loss` (2965's 162:10 priced into
    # `spell_ap_delta=-10` and armed in env as a timed drain -- the fake
    # AP-lock traced in mobmechanics REPORT.md sA). Settled `other` like
    # the shield/erosion ids above (KINDS width is a checkpoint contract);
    # the signed amounts + duration + damage-readiness trigger mask ride
    # the explicit PARRY sets below into the env's physics-only
    # `spell_parry_*` tables.
    160: "other", 161: "other", 162: "other", 163: "other",
    # Damage dealt/received percent multipliers (2800-2815, 3031/3033/3035/
    # 3037) plus the generic final-damage pair 1171/1172: the client's stat
    # map (beautified/script.js:49410) routes each id to a
    # dealt/receivedDamageMultiplier{Melee,Distance,Weapon,Spells,Indirect}
    # characteristic, accumulated at :87072 and applied at :86726 (dealt,
    # pre-resist) / :87160 (received, post-resist) -- see
    # `multiplier_columns_for_effects` below. The generic wording fallthrough
    # typed the dealt ids `damage` ("...damage inflicted") and priced the
    # percent roll as outgoing damage in `encode_level` -- wrong direction
    # entirely (census w49-effectfamilies row 2: 17 Exaltations on 2812).
    # Settled `other` here like the shield/erosion ids; amounts ride the
    # explicit MULT_* sets below. 1159 (received-HEAL multiplier) and 114
    # (MULTIPLY_DAMAGES) stay out: heal-side / monster-test families, not
    # this damage-multiplier wave.
    2800: "other", 2801: "other", 2802: "other", 2803: "other",
    2804: "other", 2805: "other", 2806: "other", 2807: "other",
    2808: "other", 2809: "other", 2810: "other", 2811: "other",
    2812: "other", 2813: "other", 2814: "other", 2815: "other",
    3031: "other", 3033: "other", 3035: "other", 3037: "other",
    1171: "other", 1172: "other",
    # AP/MP steals: shipped templates are the unsigned "Steals #1{~1~2 to }#2
    # AP/MP" with bonusType 0, so the generic sign rule in `classify_effect`
    # (bonus 0 -> sign +1) typed 84/440 `ap_gain` and 77/441 `mp_gain` and
    # both `mechanic_columns` paths priced them as the victim GAINS. The
    # prose path (`encode_official`'s _OFFICIAL_KIND) already types the same
    # sentences `ap_loss`/`mp_loss`; settle the ids here so every id-based
    # path agrees. The negative twins 101/168 (AP) and 127/169 (MP) carry an
    # explicit minus/bonusType -1 and already classify as losses -- unchanged.
    84: "ap_loss", 440: "ap_loss", 77: "mp_loss", 441: "mp_loss",
    # Range-modifier family (amounts ride the explicit RANGE_* sets below,
    # checked before any fallthrough by the adapters -- the shield
    # precedent): 281 "Increases the range of the spell #1 by #3" and 294
    # "Reduces #1's range by #3" are spell-scoped deltas keyed by the
    # spell id in `diceNum` with the flat delta in `value`; 320 "Steals
    # #1{~1~2 to }#2 range" is a forceMinMax steal amount; 282 "#1's range
    # becomes modifiable" / 2995 "Makes the #1 spell's range
    # non-modifiable" are boostability toggles keyed by the spell id in
    # `diceNum`. All five fall through to `other` today (category 3/0,
    # characteristic 0), settled here so no future wording rule re-types
    # them. 135 "Reduces caster's range by #1{~1~2 to }#2" (characteristic
    # 19, operator "-", bonusType 0) fell through to `stat_up` because the
    # sign rule reads its unsigned template as a gain -- the steal-shape
    # error -- so it is `other` here with its signed amount in the
    # explicit caster-delta set below. 116 ("-#1... Range", bonusType -1)
    # and 117/136 (bonusType +1) keep their correct `stat_down`/`stat_up`
    # kinds; their range amounts ride the same explicit sets.
    281: "other", 294: "other", 320: "other", 282: "other", 2995: "other",
    135: "other",
    # Teleport/swap/carry/throw/zone family (amounts ride the explicit
    # TELEZONE_* sets below, checked before any fallthrough by the
    # adapters -- the shield/range precedent; KINDS width is a checkpoint
    # contract, so no new kind is widened in for carry/throw/trap/bomb/
    # aura/dissipate). Teleport and swap keep their existing `teleport`/
    # `swap` kinds (4/1106/1105/1100/1099/2949, 8 above) and the trap 400
    # keeps its historical KINDS lump `glyph` (401/402/1091 alongside it):
    # the physics table's `spell_zone_kind` code distinguishes trap (1)
    # from glyph (2), and retyping 400 here would silently move every
    # glyph-retention consumer. 50 "Carries the target" / 51 "Throws the
    # target" fall through to `other` today (category 0, characteristic
    # 0); settled here so they can never be re-typed by wording. Bomb ops
    # 1009 "Activate a bomb", 1025 "Trigger traps", 1026 "Trigger
    # glyphs" likewise fall through to `other`. 1190 "+#1 bombs" /
    # 1191 "-#1 bombs" (characteristic 93, operator +/-) fall through to
    # `stat_up`/`stat_down` -- the 135 range error, a bomb count typed as
    # a stat -- so both are settled `other` with the signed count in the
    # explicit bomb-count pricing below. Dissipate 2018 (glyphs) / 2019
    # (traps) fall through to `other` as well.
    50: "other", 51: "other", 1009: "other", 1025: "other", 1026: "other",
    1190: "other", 1191: "other", 2018: "other", 2019: "other",
    # Aura ops (even ids 3056/3058/... carry no `class_Effects` row and
    # ship 0 levels; 3071 is an unrelated category-3 row): every defined
    # aura id falls through to `other` today. Emission is deferred (see
    # the TELEZONE block -- aura casts ship their own damage lines and
    # the aura spawn/area/effects riders do not fit the one-slot zone
    # shape), but the settlement + retention id set keep a pure aura row
    # from being re-typed or dropped.
    3055: "other", 3057: "other", 3059: "other", 3061: "other",
    3063: "other", 3065: "other", 3067: "other", 3069: "other",
    3073: "other", 3075: "other", 3079: "other",
}
# 406 is the spell-scoped sibling of 132: its shipped template is "Removes the
# effects of #3" and the client's `dispelSpell` removes every buff whose
# casting spell id equals that #3 -- a cleanse keyed on origin, which is what
# the env's `spell_dispel_spell` column prices. 1075/781/782 get no NAMED_KIND
# row: their templates ("#1 duration of effects", "...effects minimised /
# maximised") already fall through to "other", and `KINDS` width is a
# checkpoint contract -- their physics ride physics-only tables instead.
DURATION_CUT_EFFECT = 1075
DISPEL_SPELL_EFFECT = 406
DISPEL_ALL_EFFECTS = (132,)
UNLUCKY_EFFECT = 781
MAXIMIZE_EFFECT = 782
# 1044 `FightTemporarySpellImmunityEffect`: `diceNum` is the ONE immune spell
# id (the buff stacks keyed by it client-side; the env keeps one slot,
# residual noted in env). 1035 adds `value` turns to a spell's remaining
# cooldown, 1036 removes `value`, 1045 sets it -- all keyed by the spell id in
# `diceNum`, with `value` the turn count (NOT the 406 arrangement).
IMMUNITY_EFFECT = 1044
COOLDOWN_ADD_EFFECT = 1035
COOLDOWN_REMOVE_EFFECT = 1036
COOLDOWN_SET_EFFECT = 1045
ELEMENT_DAMAGE = {96: "water", 97: "earth", 98: "air", 99: "fire", 100: "neutral"}

# Steal effects (`class_Effects`): 82 is the fixed Neutral steal, 91-95 the
# element steals. Each carries category=2, characteristic=0, bonusType=0 and a
# template with no minus sign, so the generic fallthrough typed every one of
# them `stat_up` -- while `live_adapter.expected_damage` already priced 91-95
# as damage and the env only simulates the damage component. They therefore
# classify as "damage" here: the damage component only. The heal-back-to-caster
# half is priced by the adapters into the physics-only `spell_steal_damage`
# column and paid by the env (client preview: half the post-resist steal
# damage, capped at missing HP); no new KINDS entry is added either way,
# because feature width is a checkpoint contract.
STEAL_ELEMENTS = {82: "neutral", 91: "water", 92: "earth", 93: "air", 94: "fire",
                  95: "neutral"}
STEAL_EFFECTS = frozenset(STEAL_ELEMENTS)

# MP-based damage + no-boost sets (w52-fix-pricing), extracted this session
# from the client bundle `client/beautified/script.js:66863`
# (`A.EFFECTS_IDS.MP_BASED_DAMAGE` / `A.NO_BOOST` assignments, constant ids
# resolved against the TypeActions enum in the same bundle):
#   MP_BASED_DAMAGE = {1012 neutral, 1013 air, 1014 water, 1015 fire,
#                      1016 earth} -- `_computeDamage` multiplies the
#                      post-resist Q by R = currentMP/maxMP (:87065,
#                      applied :87160, truncated :87163).
#   NO_BOOST = {144 lost-without-boost, 82 steal-without-boost,
#               407 heal-no-boost} -- `_computeDamage` sets
#              `ignoreCasterStats` for these (:87072), zeroing stat/
#              statBonus/w/O/h (:87088 area); helper `d` (:86720) also
#              zeroes combo. 407 is a HEAL row: the heal path checks the
#              separate WITHOUT_BOOST={143} (:66863, :86845-54), so 407
#              heals still scale and only {144, 82} gate damage pricing.
#              1201 (LOST_NO_BOOST_FROM_BEST_ELEMENT) and 1208 (MP-based
#              from best element) are set members of NEITHER table in the
#              bundle and stay out -- the extracted sets, not the names,
#              govern. Element indices below are env order
#              (neutral/earth/fire/water/air, `ELEMENTS`).
MP_BASED_ELEMENTS = {1012: 0, 1013: 4, 1014: 3, 1015: 2, 1016: 1}
MP_BASED_EFFECTS = frozenset(MP_BASED_ELEMENTS)
NO_BOOST_EFFECTS = frozenset({144, 82, 407})
NO_BOOST_DAMAGE_EFFECTS = frozenset({144, 82})
STEAL_NO_BOOST_EFFECT = 82

# Effect 90 dispatch heal (script.js:86592): `% of caster CURRENT hp`
# (`diceNum * T / 100`, T = caster lifePoints); the heal loop floors the
# pct term per effect (:86857). Client preview flips a SELF target to
# FIXED damage -- server behaviour unverified (SERVERCHECKLIST row 17);
# env prices it as a heal per w52-fix-pricing (heal audit (g)#15).
DISPATCH_HEAL_EFFECT = 90
DISPATCH_HEAL_EFFECTS = frozenset({DISPATCH_HEAL_EFFECT})

# Damage-reduction ids settled as `other` in NAMED_KIND above (recipient-side
# reduction, not outgoing damage). Exported so adapters/tests can pin the set
# without re-deriving it from sentences.
DAMAGE_REDUCTION_EFFECTS = frozenset({105, 164, 265, 1163, 2850})

# Shield-grant ids (see the NAMED_KIND note): explicit id set checked before
# fallthrough by the adapters, kind label `other`, amount in `shield_points`.
# 1040 flat points, 1039 percent of the caster's max HP (the client's
# ACTION_CHARACTER_BOOST_SHIELD_BASED_ON_CASTER_LIFE; battle_solver's
# ProtectionProfile prices the same fraction on max HP), 2849 percent of the
# caster's level. Every shipped row of all three carries diceSide/dice_side
# 0 (verified over class_SpellLevels and spells.jsonl: 332+152+83 raw rows),
# so the base roll is the fixed `diceNum` (+ `value`, always 0 shipped).
SHIELD_FLAT_EFFECTS = frozenset({1040})
SHIELD_PCT_HP_EFFECTS = frozenset({1039})
SHIELD_PCT_LEVEL_EFFECTS = frozenset({2849})
SHIELD_EFFECTS = SHIELD_FLAT_EFFECTS | SHIELD_PCT_HP_EFFECTS | SHIELD_PCT_LEVEL_EFFECTS

# Erosion-bonus id (776 ACTION_CHARACTER_BOOST_PERMANENT_DAMAGE_PERCENT,
# "#1{~1~2 to }#2% Erosion", characteristic 75, forceMinMax): a cast
# carrying it raises the TARGET's incoming-erosion rate by that many
# percent points for the row's own duration (client script.js:86617/
# :86632 add the rolled amount to `erosionPercentBonus`; :87161 prices
# `(10 + bonus)/100`). Kind label `other` (see NAMED_KIND); amount +
# duration ride `erosion_columns_for_effects` below into the env's
# physics-only `spell_erosion_pct` / `spell_erosion_duration` tables.
EROSION_EFFECT = 776
EROSION_EFFECTS = frozenset({EROSION_EFFECT})

# Invisibility id (150 "Makes the character invisible", characteristic 24,
# `class_Effects`: `useDice` False -- the row carries NO amount, every
# shipped row is dice 0/0 with `value` 0 (six aura rows carry `value` 1),
# so presence of the row is the pricing, never a roll). Census over
# `class_SpellLevels` and `data/game_graph/spells.jsonl` (identical):
# 144 normal-effect rows on 137 levels / 58 spells (Sram Invisibility
# 6145 among them), durations {1: 63, 2: 50, 3: 20, -1: 11} -- the five
# permanent spells are 3151, 6637, 8080, 8090, 9351. Duration rides
# `invis_columns_for_effects` below into the env's physics-only
# `spell_invis_duration` table (env.INVIS_TABLES, w49-invisimpl contract:
# verbatim armed rounds, -1 permanent, 0 = no invisibility on the slot).
# The kind label stays the characteristic fallthrough (`stat_up`, rolled
# amount 0 on every shipped row) -- no NAMED_KIND settlement, so the
# kinds/features channel is bit-identical; the explicit id set below is
# what every pricer checks.
INVIS_EFFECT = 150
INVIS_EFFECTS = frozenset({INVIS_EFFECT})

# Eroded-HP damage (w49-indirect): 1092-1096
# ACTION_CHARACTER_LIFE_POINTS_LOST_BASED_ON_TARGET_MISSING_MAX_LIFE_*
# (client script.js:49287-91 enum, :66863 TARGET_EROSION_DAMAGE set,
# :87163 damage calc): a cast pays `pct`% of the target's eroded HP
# (base max minus effective max -- the env's `erosion_total`) as that
# row's element damage, through resistance and with no caster-power
# scaling in the client formula (`n(K, erosionPercent, resist, share)`
# at :87163 takes the resist percent, not the power stat). Element
# index is env order (neutral 0, earth 1, fire 2, water 3, air 4);
# 1094 (Iop Sword of Fate 8293) is Fire. Kind label `other` (see
# NAMED_KIND); amount + element ride `eroded_columns_for_effects`
# below into the env's physics-only `spell_eroded_pct` /
# `spell_eroded_elem` tables. 1204 (best element) is excluded: no
# caster-stat channel at row-build (see the 1200 note below).
ERODED_ELEMENT = {1092: 0, 1093: 4, 1094: 2, 1095: 3, 1096: 1}
ERODED_EFFECTS = frozenset(ERODED_ELEMENT)

# Shield Splash (2850/2851 "#1% of damage inflicted", forceMinMax,
# boost): on a landed hit the caster gains shield points equal to
# that percent of the damage the cast inflicts (client enum
# ACTION_FIGHT_SPLASH_SHIELD = 2851, script.js:49356; the preview
# handler for the pair rides the damage calc's buff switch, and no
# shipped row carries both splash ids). Kind label `other` (see
# NAMED_KIND); the percent rides `splash_columns_for_effects` below
# into the env's physics-only `spell_splash_pct` table, paid beside
# the steal heal-back (env SPLASH_TABLES).
SPLASH_EFFECTS = frozenset({2850, 2851})
# AP/MP parry ids (160/161 boosts, 162/163 deboosts; characteristics
# 27/28, `forceMinMax` in `class_Effects`): kind label `other` (see
# NAMED_KIND); the signed amount, the row's own duration, and the
# damage-readiness element mask ride `parry_columns_for_effects` below
# into the env's physics-only `spell_parry_ap` / `spell_parry_mp` /
# `spell_parry_duration` / `spell_parry_trigger_mask` tables, which arm
# a per-actor parry pool on the cast target. Pricing is
# `_shield_base_roll`'s forceMinMax reading in either key convention
# (census over the shipped raw levels: 162 is fixed side-0 on all 62
# rows, 163 on all but one side-20 row, 160/161 ranged on a minority),
# so no NdS reading ever applies. Rows carry their readiness in the
# effect row's own `triggers` field (client EffectInstanceDice): most
# parry rows ship `I` (instant -- the dodge modifier lands at cast and
# no damage-readiness follows) and price mask 0, spell 1064's 162/163
# rows ship bare `D` (any damage received), and spell 2965's 162 row
# ships `DN|DE|DF|DA` (damage of neutral/earth/fire/air -- every element
# but Water; the mobmechanics REPORT.md sA wiki trace). The env arms
# the pool on every parry cast and fires it only on a matching
# readiness hit (see env.PARRY_TABLES).
PARRY_AP_UP_EFFECTS = frozenset({160})
PARRY_MP_UP_EFFECTS = frozenset({161})
PARRY_AP_DOWN_EFFECTS = frozenset({162})
PARRY_MP_DOWN_EFFECTS = frozenset({163})
PARRY_EFFECTS = (PARRY_AP_UP_EFFECTS | PARRY_MP_UP_EFFECTS
                 | PARRY_AP_DOWN_EFFECTS | PARRY_MP_DOWN_EFFECTS)
# Element letter -> bit, env element order (neutral, earth, fire, water,
# air): the `D<x>` readiness tokens of the shipped trigger alphabet.
PARRY_TRIGGER_ELEMENTS = {"N": 0, "E": 1, "F": 2, "W": 3, "A": 4}
PARRY_TRIGGER_ALL = 31.0


def parry_trigger_mask(triggers: Any) -> float:
    """Element-readiness bitmask of one effect row's `triggers` field.

    Bit `e` (env element order) is set when damage of element `e`
    counts as a readiness hit for the row: a bare `D` token sets all
    five bits; two-character `DN`/`DE`/`DF`/`DW`/`DA` tokens set their
    own bit (unioned over `|`-separated tokens, so 2965's
    `DN|DE|DF|DA` prices 23 = every element but Water). Any other
    `D`-prefixed token is still a damage readiness (ranged/melee/
    trap qualifiers the env cannot split -- no shipped parry row
    carries one, the census above), except tokens carrying the
    turn-timing markers `TB`/`TE`, which are turn-boundary timings,
    not on-hit readiness, and price 0. `I` (instant), `m`, empty and
    absent price 0: the row lands at cast with no readiness.
    """
    mask = 0
    for token in str(triggers or "").split("|"):
        token = token.strip()
        if token == "D":
            return PARRY_TRIGGER_ALL
        if len(token) == 2 and token.startswith("D") \
                and token[1] in PARRY_TRIGGER_ELEMENTS:
            mask |= 1 << PARRY_TRIGGER_ELEMENTS[token[1]]
        elif token.startswith("D") and "TB" not in token and "TE" not in token:
            return PARRY_TRIGGER_ALL
    return float(mask)


def parry_columns_for_effects(effects) -> Dict[str, float]:
    """Signed AP/MP parry deltas + duration + readiness mask (160-163).

    Returns `{"parry_ap", "parry_mp", "parry_duration",
    "parry_trigger_mask"}` -- the row keys the adapters stage into the
    env's `spell_parry_*` tables. `parry_ap` sums 160 (+) and 162 (-)
    rows, `parry_mp` sums 161 (+) and 163 (-), each at the
    `_shield_base_roll` forceMinMax EV (sentinel rows 0). The duration
    is the last priced row's own `duration` verbatim (-1 permanent
    included, the erosion precedent); the mask unions the priced
    rows' `parry_trigger_mask` readiness bits (instant rows add 0).
    Crit lines are not blended: like heal/shield, the normal line's
    amount is the row's -- a crit 2965 (162:12) prices 10, exactly as
    the ap_delta path it replaces priced the normal line.
    """
    out = {"parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
           "parry_trigger_mask": 0.0}
    for effect in effects or []:
        if not isinstance(effect, dict):
            continue
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        if eid in PARRY_AP_UP_EFFECTS:
            key, sign = "parry_ap", 1.0
        elif eid in PARRY_AP_DOWN_EFFECTS:
            key, sign = "parry_ap", -1.0
        elif eid in PARRY_MP_UP_EFFECTS:
            key, sign = "parry_mp", 1.0
        elif eid in PARRY_MP_DOWN_EFFECTS:
            key, sign = "parry_mp", -1.0
        else:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        out[key] += sign * amount
        out["parry_duration"] = float(int(effect.get("duration") or 0))
        out["parry_trigger_mask"] = float(
            int(out["parry_trigger_mask"])
            | int(parry_trigger_mask(effect.get("triggers"))))
    return out

# Effect 1200 "(best element)" is deliberately in neither set above: its element
# depends on the caster's own stats, and row-building carries none (see
# `live_adapter` for the shipped-handler evidence). It stays excluded rather
# than inventing an element for it.

# The `{~1~2 to }` slot marker and `#N` substitutions carry the dice, not the meaning.
_TEMPLATE = re.compile(r"#\d|\{~1~2 to\s*-?\}|~1~2|\{\}")
_AP = re.compile(r"\baction points?\b|\bAP\b", re.I)
_MP = re.compile(r"\bmovement points?\b|\bMP\b|\bPO\b|\bPM\b", re.I)
_HEAL = re.compile(r"hp restored|life|heal|soin", re.I)
_STOLEN = re.compile(r"steal|volent", re.I)
_STATE = re.compile(r"\bstate\b|\betat\b", re.I)


def _template_words(text: str) -> str:
    return _TEMPLATE.sub(" ", text or "").strip()


def _signed(text: str) -> Tuple[int, str]:
    """(sign, body) from a template that begins or ends with a minus."""
    body = _template_words(text)
    return (-1 if body.lstrip().startswith("-") else 1), body.strip("-+ ").strip()


def classify_effect(defn: Dict[str, Any]) -> str:
    """One kind per published effect definition, from the client's fields and wording."""
    eid = int(defn.get("id") or -1)
    if eid in NAMED_KIND:
        return NAMED_KIND[eid]
    if eid in ELEMENT_DAMAGE:
        return "damage"
    # Steals before the AP/MP/heal wording and the category==2 stat fallthrough:
    # their templates name no stat, and "damage" here is the damage component
    # only -- heal-back-to-caster is not modelled (see STEAL_ELEMENTS).
    if eid in STEAL_EFFECTS:
        return "damage"
    text = defn.get("descriptionId") or ""
    sign, body = _signed(text)
    category = int(defn.get("category") or 0)
    characteristic = int(defn.get("characteristic") or 0)
    bonus = int(defn.get("bonusType") or 0) or sign

    if _AP.search(body):
        return "ap_gain" if bonus > 0 else "ap_loss"
    if _MP.search(body):
        return "mp_gain" if bonus > 0 else "mp_loss"
    if _STATE.search(body) and "removes" not in body.lower():
        return "state_add"
    if _HEAL.search(body):
        return "heal"
    if "damage" in body.lower():
        return "damage"
    # `characteristic` is the client's own enum of which stat a modifier moves, and it is set on
    # most of them -- including several the `category` field leaves at 0, which is why typing on
    # category alone mislabelled 200+ boss effect instances as `other`.
    if characteristic or category == 2:
        return "stat_up" if bonus > 0 else "stat_down"
    return "other"


# The client's `characteristic` field is a stat *slot*, not a mechanic. All eight characteristic-16
# effects share the slot "damage", and the wording says three different things: 105 and 265 reduce
# the damage the recipient *takes*, 112/121/137/142 raise the damage the recipient *deals*, 145
# lowers it. Typing the slot would have collapsed a shield into a buff -- the same class of error
# as the 9,999 kill sentinel -- so the state is read off the sentence the client publishes, and an
# effect whose sentence does not match stays untyped rather than guessed.
_STATE_NAME = (
    (re.compile(r"dommages? (?:r[ée]duits?(?: de)?|diminu[ée]s?(?: de)?|absorb[ée]?s? de?)"
                r"|damage(?:s)? (?:reduced? by|absorbed? by|diminished by)", re.I), "shield"),
    (re.compile(r"^[\s\-]*#?\d?.*dommages?.*(?:augment[ée]s?|multipli)"
                r"|^-\s*#?\d?.*\bdommages?\b"
                r"|(?:physical )?damage(?:s)? (?:increased by|multiplied by)", re.I), "power"),
)


def classify_state(defn: Dict[str, Any]) -> str:
    """'shield' | 'power' | '' -- from the client's own sentence about the effect."""
    text = str(defn.get("name") or defn.get("description") or "")
    for pattern, state in _STATE_NAME:
        if pattern.search(text):
            return state
    return ""


class MechanicVocabulary:
    """effect id -> kind, for every definition the client publishes."""

    def __init__(self, effects: Dict[str, Any]):
        self.kind: Dict[int, str] = {}
        self.characteristic: Dict[int, int] = {}
        self.state: Dict[int, str] = {}
        for row in effects.values():
            eid = int(row.get("id") or -1)
            self.kind[eid] = classify_effect(row)
            self.characteristic[eid] = int(row.get("characteristic") or 0)
            self.state[eid] = classify_state(row)

    def __getitem__(self, effect_id: int) -> str:
        return self.kind.get(int(effect_id), "other")


# Damage-roll reading (client `getMinMaxDamageFromRawEffect`, beautified
# script.js:66221-66234): `diceNum`/`diceSide` are the literal roll
# MIN/MAX -- `min = diceNum`, `max = diceSide ? diceSide : diceNum` -- NOT
# an NdS roll (spell 8's earth row is 27-29, EV 28, never 27d29 = 405).
# The buff variant (:66203-66220) additionally adds `value` to both
# bounds; that reading is `_shield_base_roll` below and stays unchanged
# (buff pricing is not this function's business). Sentinel/mechanic rows
# (`lo >= 10000 or hi >= 100000`, the `_price_damage_rows` exclusion)
# price 0. Both key conventions ride: raw D2O `diceNum`/`diceSide` and
# jsonl `dice_num`/`dice_side`.
# `EffectInstanceDice` reuses `diceNum`/`diceSide` as payload for effects
# that do not roll: a summon writes the monster id, a glyph writes a
# four-digit zone code, and the execute-spell effects below
# (792/793/1160/2160/2953/1017) write `diceNum` = executed spell id,
# `diceSide` = level rank. Those paths read the fields directly and
# never price this amount (their kinds ignore it in `encode_level`), so
# they are untouched.
def roll_expectation(effect: Dict[str, Any]) -> Tuple[float, bool]:
    """`(amount, is_dice)` under the client damage reading above.

    `is_dice` is honest: True iff a `lo > 0` roll priced the amount
    (a sentinel row prices 0 and reads False). With no roll, the
    client's fallback applies: `value` when positive, else 0
    (script.js:66228-66233)."""
    lo = _int_field(effect, "diceNum", "dice_num")
    hi = _int_field(effect, "diceSide", "dice_side")
    if lo >= 10000 or hi >= 100000:
        return 0.0, False
    if lo > 0:
        return (lo + (hi if hi else lo)) / 2.0, True
    value = float((effect or {}).get("value") or 0.0)
    return (value, False) if value > 0 else (0.0, False)


# Execute-spell effects (client preview paths, script.js setLevel(diceSide)):
# 792 casts the executed spell BY the parent spell's target, 1160 BY the
# parent caster, both on the parent target for damage/heal purposes. Params
# are `diceNum` = executed spell id, `diceSide` = 1-based level rank into
# that spell's level list; `value` is unused by preview (962 normal + 285
# crit shipped rows carry value != 0 -- ignored here). Rank order is the
# client's own `spellLevels` order: `spells.jsonl` stored order matches
# `class_Spells.spellLevels` for every shipped spell, while sorting by
# `minPlayerLevel` does not (spells 2429/2519/2532 are non-monotonic in
# stored order and client order follows stored), so resolvers must return
# levels in stored/client order, never min-level order.
#
# Sibling frames (w36, scout-verified client preview paths, script.js):
#   793 WITH_ANIMATION: SPELL_ON_TARGET_TARGET_IS_CASTER=3 -- frame
#     identical to 792 (exec caster = parent target, exec target = parent
#     target).
#   2160 GLOBAL_LIMITATION: SPELL_ON_FIRST_TARGET=6 -- first-target
#     tracking lives in the preview handler only; the frame collapses to
#     caster=parent caster, target=parent target (= 1160 frame).
#   2953 ON_CELL: SPELL_ON_TARGET=2 (= 1160 frame).
#   1017 ON_SOURCE: SPELL_ON_CASTER_TARGET_IS_CASTER=1 -- exec caster =
#     parent target, exec target = parent CASTER (the victim flips).
#     Exec damage therefore damages the parent caster and exec heals heal
#     it; its subtree is returned separately by
#     `resolve_executed_effects_framed` and never enters normal pricing.
#   2873 SYMMETRICAL: SPELL_ON_SYMMETRY=18 -- exec target cell is
#     `getCellBySymmetry(casterCell, targetCell)`, which needs board
#     positions this scalar-distance machinery does not have. DEFERRED to
#     the grid wave: classified exec-family for retention/counting, its
#     expansion is skipped and counted, it contributes nothing.
# Unknown ids 2905/2947/2945/3023 stay `other` (genuinely absent from all
# client bundles -- ACTION gaps); 666 ACTION_NOOP likewise stays `other`.
EXECUTE_SPELL_FRAMES = {
    792: "target_caster",    # exec caster = exec target = parent target
    793: "target_caster",    # identical frame to 792
    1160: "normal",          # exec caster = parent caster, target = parent target
    2160: "normal",          # first-target frame collapses to 1160 in preview
    2953: "normal",          # SPELL_ON_TARGET
    1017: "inverted",        # exec caster = parent target, target = parent caster
    2873: "symmetrical",     # deferred: needs getCellBySymmetry positions
}
EXECUTE_DEFERRED_EFFECTS = frozenset({2873})
EXECUTE_EXPANDABLE_EFFECTS = frozenset(
    eid for eid in EXECUTE_SPELL_FRAMES if eid not in EXECUTE_DEFERRED_EFFECTS)
EXECUTE_SPELL_EFFECTS = frozenset(EXECUTE_SPELL_FRAMES)

# Provenance stamp on execute-rider KILL rows (w49-killpricefix, ported and
# extended by w49-killgate): expansion appends shallow copies of executed
# levels' 141 rows carrying `EXEC_RIDER_TAG`, so the pricers can tell a
# parent row from an inlined rider after flattening (row-builds expand
# once and downstream pricers usually read the flat list with no resolver
# left to re-derive provenance from -- see `effect_prices_kill`). Only 141
# rows are stamped/copied: every other rider row passes through verbatim
# (identity and equality preserved), and the kill predicates are the sole
# consumers of the stamp.
EXEC_RIDER_TAG = "_exec_rider"
KILL_EFFECT_ID = 141


def _int_field(row: Dict[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        val = (row or {}).get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError, OverflowError):
                return default
    return default


def _resolver_levels(level_resolver: Any, spell_id: int) -> List[Dict[str, Any]]:
    """Levels for `spell_id` in client rank order, from a callable or mapping resolver."""
    if level_resolver is None or not spell_id:
        return []
    # No broad except: a resolver with the wrong shape must fail loud here,
    # not silently price every exec branch as skipped.
    levels = level_resolver(int(spell_id)) if callable(level_resolver) \
        else level_resolver.get(int(spell_id))
    if not levels:
        return []
    if isinstance(levels, dict):
        return [levels]
    return [lv for lv in levels if isinstance(lv, dict)]


def _root_rank(level_resolver: Any, spell_id: int, level_id: Any) -> Optional[int]:
    if level_id is None:
        return None
    for rank, lv in enumerate(_resolver_levels(level_resolver, spell_id), 1):
        lv_id = lv.get("level_id")
        if lv_id is None:
            lv_id = lv.get("id")
        if lv_id == level_id or (lv_id is not None and str(lv_id) == str(level_id)):
            return rank
    return None


def _level_tier_lists(level: Dict[str, Any]) -> Tuple[List[Dict[str, Any]],
                                                      List[Dict[str, Any]]]:
    """`(normal, crit)` effect lists of one resolved level row, either key
    convention (`effects`/`critical_effects` jsonl, `effects`/
    `criticalEffect` raw)."""
    normal = (level or {}).get("effects") or []
    crit = (level or {}).get("critical_effects") or []
    if not crit:
        crit = (level or {}).get("criticalEffect") or []
    return list(normal), list(crit)


def _select_tier_effects(level: Dict[str, Any], critical: bool):
    """Client list selection for one executed level (script.js:86215
    `_computeSpell`): `(critical_flag OR normal empty) AND crit non-empty`
    selects the crit list and propagates flag True; otherwise the normal
    list selects and the flag drops to False for nested execs. Returns
    `(selected_effects, outgoing_critical_flag)`."""
    normal, crit = _level_tier_lists(level)
    if crit and (critical or not normal):
        return crit, True
    return normal, False


def resolve_executed_effects_framed(
        effects: List[Dict[str, Any]], level_resolver: Any,
        parent_spell_id: Any = None, parent_level_id: Any = None,
        parent_rank: Any = None,
        critical: bool = False) -> Tuple[List[Dict[str, Any]],
                                         List[Dict[str, Any]], int]:
    """Inline executed-spell effects (792/793/1160/2160/2953/1017, plus the
    deferred 2873) into a parent effect list, frame-aware.

    Returns `(expanded, inverted, skipped)`: `expanded` is the parent
    effects verbatim (execute rows included -- every downstream pricer
    already ignores exec ids) with each executed level's effects APPENDED
    in encounter order, depth-first (appended 141 rows are copies stamped
    `EXEC_RIDER_TAG` so kill pricing can tell rider from parent -- see
    `effect_prices_kill`; all other rows pass through verbatim), EXCEPT
    rows whose victim is the
    parent caster: a 1017 subtree (exec target = parent caster) goes to
    `inverted` instead, so no normal pricer can double-count it into
    parent-target damage. Frames compose along the walk by victim
    identity: crossing a 1017 toggles the victim, crossing a normal or
    target_caster exec keeps it (792/793 move the exec caster to the
    current target, never the victim), so a 1160 nested inside a 1017
    subtree stays inverted while a second 1017 inside it returns to the
    normal list. `skipped` counts exec branches that contributed nothing:
    rank 0, rank past the executed spell's level list, unknown executed
    spell, cycle stops, and every deferred 2873 encounter (grid wave:
    `getCellBySymmetry` needs positions). `value` is ignored (see above).

    `level_resolver` is a callable `spell_id -> [level, ...]` (or a mapping
    spell_id -> levels) returning levels in CLIENT rank order (see the
    ordering note on `EXECUTE_SPELL_EFFECTS`); rank `diceSide` picks
    `levels[diceSide - 1]` -- the level ROW first (client `setLevel(rank)`,
    script.js:65376), then the tier list within that row. Effect rows may
    use either key convention (`effectId`/`diceNum`/`diceSide` raw,
    `effect_id`/`dice_num`/`dice_side` jsonl); appended rows keep the
    executed level's own convention, which the tolerant pricers in both
    paths already read.

    Tier selection follows the client `_computeSpell` rule (script.js:
    86215, propagated to triggered/exec spells at :86359): with incoming
    flag `critical`, an executed level contributes its CRIT list when
    `(critical OR its normal list is empty) AND its crit list is
    non-empty`, and that choice propagates flag True to nested execs;
    otherwise it contributes its normal list and the flag drops to False.
    So CRIT-tier expansion (pass the parent crit list with
    `critical=True`) selects exec crit lists where present, while
    NORMAL-tier expansion (`critical=False`) reaches a crit-only target's
    crit list through the empty-normal fallback (spell 6061 via 6063:
    normal empty, crit 98 dice 17-19). Anomaly rules are tier-independent:
    rank 0 / past the level-row list skips in both tiers.

    Cycles are detected on the expansion PATH as `(spell_id, rank)` nodes,
    seeded with the parent level when the caller supplies it
    (`parent_spell_id` + `parent_level_id`, as live/touch row-build do, or
    an explicit `parent_rank`). Node identity is the level, not the spell:
    shipped self-executions to a DIFFERENT rank are real mechanics (spell
    630 level 2698 executes spell 630 rank 2 for its whole damage line;
    spell 4011 executes itself rank 2 to summon), while a same-level
    self-exec (spell 2534 rank 1 -> rank 1) stops immediately. The path --
    not a global visited set -- is the chain, so sibling branches executing
    the same spell (spell 4030's three 792s into 4031) each expand. With
    only `parent_spell_id` known, any execution of that spell is blocked
    (spellId-chain mode). Shipped cycles are real (521 cyclic spell graph
    SCCs in `spells.jsonl`: 516 self-loop spells, one of which -- 4204 --
    also sits in a 2-cycle, + 6 two-cycles), so cycle-stop IS the shipped
    semantics here; the longest cycle-free expansion chain over shipped
    levels is 7 edges.

    Only the parent list passed in is expanded, flagged by `critical`:
    pricers expand the parent NORMAL list with `critical=False` and the
    parent CRIT list with `critical=True`, each through the selection
    rule above, so both tiers price executed damage (spell 4005 level
    21547: crit tier 110.5 from exec 4004's crit list, not the parent
    crit row's 55.5).

    Attribution residual (documented, lumped): rows carry one pool per
    spell slot armed by `env` on the PARENT caster's team, so a summon (or
    caster-framed state) reached through 792/793 -- whose real exec caster
    is the parent target, on the opposing team -- is lumped to the parent
    caster's team. No per-effect team channel exists in the row/tables
    shape. Shipped count over all normal levels: 76 branches (61 parent
    levels) reach a summon through a 792 subtree, vs 35 branches (24
    levels) through 1160, whose exec caster IS the parent caster and whose
    team attribution is therefore correct as lumped. A 1017 subtree never
    reaches this lump: its rows go to `inverted` (victim = parent caster)
    and are priced only into the live self-damage/self-heal/state-self
    tables; its summons/kills/positional kinds pool nowhere this wave
    (shipped 1017 subtrees: 1 parent reaches a summon, 1 a kill).
    """
    base = list(effects or [])
    if level_resolver is None or not any(
            _int_field(e, "effectId", "effect_id", default=-1) in EXECUTE_SPELL_EFFECTS
            for e in base if isinstance(e, dict)):
        return base, [], 0
    root_node = None
    spell_block = None
    if parent_spell_id is not None:
        try:
            psid = int(parent_spell_id)
        except (TypeError, ValueError, OverflowError):
            psid = 0
        if psid:
            rank = parent_rank
            if rank is None:
                rank = _root_rank(level_resolver, psid, parent_level_id)
            if rank is not None:
                try:
                    root_node = (psid, int(rank))
                except (TypeError, ValueError, OverflowError):
                    spell_block = psid
            else:
                spell_block = psid
    out = list(base)
    inverted_out: List[Dict[str, Any]] = []
    skipped = 0

    def walk(effs, chain, flag, victim_is_root_caster):
        nonlocal skipped
        for eff in effs or []:
            if not isinstance(eff, dict):
                continue
            eid = _int_field(eff, "effectId", "effect_id", default=-1)
            if eid not in EXECUTE_SPELL_EFFECTS:
                continue
            if eid in EXECUTE_DEFERRED_EFFECTS:
                # 2873 SYMMETRICAL: exec target cell needs
                # getCellBySymmetry(casterCell, targetCell) -- positions
                # the scalar-distance machinery does not carry. Deferred
                # to the grid wave: counted, contributes nothing.
                skipped += 1
                continue
            target = _int_field(eff, "diceNum", "dice_num")
            rank = _int_field(eff, "diceSide", "dice_side")
            levels = _resolver_levels(level_resolver, target)
            if target <= 0 or rank < 1 or rank > len(levels):
                skipped += 1
                continue
            node = (target, rank)
            if node in chain or (spell_block is not None and target == spell_block):
                skipped += 1
                continue
            level_effects, next_flag = _select_tier_effects(levels[rank - 1], flag)
            frame_inverted = victim_is_root_caster
            if EXECUTE_SPELL_FRAMES.get(eid) == "inverted":
                frame_inverted = not victim_is_root_caster
            (inverted_out if frame_inverted else out).extend(
                {**e, EXEC_RIDER_TAG: True}
                if isinstance(e, dict)
                and _int_field(e, "effectId", "effect_id", default=-1)
                == KILL_EFFECT_ID else e
                for e in level_effects)
            walk(level_effects, chain | {node}, next_flag, frame_inverted)

    walk(base, {root_node} if root_node is not None else set(), bool(critical),
         False)
    return out, inverted_out, skipped


def resolve_executed_effects(effects: List[Dict[str, Any]], level_resolver: Any,
                             parent_spell_id: Any = None, parent_level_id: Any = None,
                             parent_rank: Any = None,
                             critical: bool = False) -> Tuple[List[Dict[str, Any]], int]:
    """Normal-frame expansion only: `(expanded, skipped)` (see
    `resolve_executed_effects_framed` for the full semantics). Inverted
    1017-subtree rows are routed away from `expanded` -- they land on the
    parent caster, so pricing them here would double-count them as
    parent-target damage; live row-building prices them into its
    self-damage/self-heal tables via the framed helper. Deferred 2873
    branches count in `skipped` and contribute nothing."""
    expanded, _inverted, skipped = resolve_executed_effects_framed(
        effects, level_resolver, parent_spell_id=parent_spell_id,
        parent_level_id=parent_level_id, parent_rank=parent_rank,
        critical=critical)
    return expanded, skipped


def _expanded_effects(level: Dict[str, Any], level_resolver: Any,
                      critical: bool = False) -> List[Dict[str, Any]]:
    """One tier's effects with execute-spell riders inlined (resolver
    optional): the level's normal list at `critical=False`, its crit list
    at `critical=True` -- the flag the client propagates into exec casts
    (see `resolve_executed_effects`). Normal-frame only: 1017-inverted
    rows are excluded (they land on the caster, not the target) and
    deferred 2873 rows contribute nothing."""
    normal, crit = _level_tier_lists(level)
    effects = crit if critical else normal
    if level_resolver is None:
        return list(effects)
    parent_spell = level.get("spell_id")
    if parent_spell is None:
        parent_spell = level.get("spellId")
    parent_level = level.get("level_id")
    if parent_level is None:
        parent_level = level.get("id")
    expanded, _skipped = resolve_executed_effects(
        effects, level_resolver, parent_spell_id=parent_spell,
        parent_level_id=parent_level, critical=critical)
    return expanded


def _shield_base_roll(effect: Dict[str, Any]) -> float:
    """Base roll of one shield effect, in either key convention.

    The three shield builders carry `forceMinMax` and every shipped row has
    side 0 (the fixed amount): `value + diceNum`. A hypothetical ranged row
    reads min/max the same way `live_adapter._roll_mean` does --
    `value + (lo + hi) / 2`, `hi == lo` when the side is 0. Sentinel rows
    (lo >= 10000 or hi >= 100000) price 0, mirroring `_price_effects`.
    Accepts raw D2O (`diceNum`/`diceSide`) and jsonl snake_case keys alike.
    """
    lo = effect.get("dice_num")
    if lo is None:
        lo = effect.get("diceNum") or 0
    hi = effect.get("dice_side")
    if hi is None:
        hi = effect.get("diceSide") or 0
    lo, hi = float(lo or 0), float(hi or 0)
    if lo >= 10000 or hi >= 100000:
        return 0.0
    return float(effect.get("value") or 0.0) + (lo + (hi if hi > 0 else lo)) / 2.0 \
        if hi > 0 else float(effect.get("value") or 0.0) + lo


def shield_points_for_effects(effects, caster_level=None, caster_max_hp=None) -> float:
    """Shield points one cast grants, at build time (normal effects only).

    Amounts are computed where the caster's level/max HP are known -- the
    row builders pass them (enemy grade level/life_points, player actor
    level-or-min_player_level and fighter hp); a `%` family without its
    caster input prices 0 rather than guessing a unit. Multiple shield
    rows sum, as battle_solver's ProtectionProfile sums them. Crit lines
    are not blended: like heal, the shield stays the normal line's EV.
    """
    total = 0.0
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        if eid not in SHIELD_EFFECTS:
            continue
        base = _shield_base_roll(effect)
        if eid in SHIELD_FLAT_EFFECTS:
            total += base
        elif eid in SHIELD_PCT_HP_EFFECTS:
            if caster_max_hp:
                total += base * float(caster_max_hp) / 100.0
        elif eid in SHIELD_PCT_LEVEL_EFFECTS:
            if caster_level:
                total += base * float(caster_level) / 100.0
    return total


def erosion_columns_for_effects(effects) -> Dict[str, float]:
    """Erosion-bonus percent points + duration one cast arms (effect 776).

    Returns `{"erosion_pct", "erosion_duration"}` in percent points /
    target turns -- the row keys the adapters stage into the env's
    `spell_erosion_pct` / `spell_erosion_duration` tables. Pricing is
    `_shield_base_roll`'s forceMinMax reading (`value + (lo+hi)/2`,
    `hi == lo` when the side is 0, sentinel rows 0) in either key
    convention: every shipped 776 row is a fixed side-0 amount (299
    normal levels in both `class_SpellLevels` and `spells.jsonl`,
    pcts 1-100, durations 1-5 plus five permanent -1 rows), so the
    EV is the fixed `diceNum` (+ `value`, always 0 shipped). Multiple
    776 rows on one level sum their percent points (the shield/
    buff multiple-row rule; no shipped level carries two) and the
    last priced row's duration wins verbatim (-1 permanent included,
    mirroring `state_duration`). Crit lines are not blended: like
    heal/shield, the normal line's amount is the row's.
    """
    out = {"erosion_pct": 0.0, "erosion_duration": 0.0}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        if int(eid or -1) != EROSION_EFFECT:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        out["erosion_pct"] += amount
        out["erosion_duration"] = float(int(effect.get("duration") or 0))
    return out


def invis_columns_for_effects(effects) -> Dict[str, float]:
    """Invisibility armed rounds one cast applies (effect 150).

    Returns `{"invis_duration"}` in target turns -- the row key the
    adapters stage into the env's `spell_invis_duration` table (env
    arms its invisibility pool from that column verbatim: -1 permanent,
    0 = the slot applies no invisibility). Pricing is presence, not a
    roll (see the `INVIS_EFFECT` census note): effect 150 is
    `useDice` False with dice 0/0 on every shipped row, so the buff
    family's amount gate cannot apply -- a `_shield_base_roll` amount
    would read 0.0 on the whole census. What carries over from
    `buff_columns_for_effects` is the armed-rounds rule: the last
    *priced* 150 row's own `duration` wins verbatim (-1 permanent
    included, mirroring `buff_duration` / `erosion_duration`), and
    sentinel rows (dice lo >= 10000 or hi >= 100000, the
    `_shield_base_roll` thresholds) price nothing and do not win. A
    level pricing no 150 row keeps 0.0. Multiple shipped rows exist
    (6145 carries two identical 150s; 5298 level 24565 carries
    duration-1 then duration-2 rows) -- one scalar slot, last row
    wins, like every other single-slot duration here. Crit lines are
    not blended: like buff/erosion/heal, the normal line's row is the
    spell slot's.
    """
    out = {"invis_duration": 0.0}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        if int(eid or -1) != INVIS_EFFECT:
            continue
        lo = effect.get("dice_num")
        if lo is None:
            lo = effect.get("diceNum") or 0
        hi = effect.get("dice_side")
        if hi is None:
            hi = effect.get("diceSide") or 0
        if float(lo or 0) >= 10000 or float(hi or 0) >= 100000:
            continue
        out["invis_duration"] = float(int(effect.get("duration") or 0))
    return out


def eroded_columns_for_effects(effects) -> Dict[str, float]:
    """Eroded-HP damage percent + element one cast carries (1092-1096).

    Returns `{"eroded_pct", "eroded_elem"}` in percent points / env
    element index -- the row keys the adapters stage into the env's
    `spell_eroded_pct` / `spell_eroded_elem` tables. Pricing mirrors
    `erosion_columns_for_effects`: `_shield_base_roll`'s forceMinMax
    reading in either key convention (every shipped row is a fixed
    side-0 percent: 8293's 1094 ships 22/0). Multiple priced rows sum
    their percents (the shield/buff multiple-row rule); the element
    is the largest-percent row's (no shipped level mixes elements).
    Sentinel/zero rows price nothing. Crit lines are not blended:
    like heal/shield, the normal line's amount is the row's.
    """
    out = {"eroded_pct": 0.0, "eroded_elem": 0.0}
    _best = -1.0
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        if eid not in ERODED_ELEMENT:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        out["eroded_pct"] += amount
        if amount >= _best:
            _best = amount
            out["eroded_elem"] = float(ERODED_ELEMENT[eid])
    return out


def splash_columns_for_effects(effects) -> Dict[str, float]:
    """Shield-splash percent one cast carries (2850/2851).

    Returns `{"splash_pct"}` in percent points -- the row key the
    adapters stage into the env's `spell_splash_pct` table. Pricing
    mirrors `erosion_columns_for_effects` (forceMinMax EV via
    `_shield_base_roll`, either key convention; shipped rows are
    fixed side-0 percents: Rogue Strategy 8577 ships 50, Bellaphone
    Nogdra 13769 ships 200, Chillgust/Lagoon ship 40). Multiple
    priced rows sum their percents; sentinel/zero rows price
    nothing. Crit lines are not blended (the normal line's row).
    """
    out = {"splash_pct": 0.0}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        if int(eid or -1) not in SPLASH_EFFECTS:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        out["splash_pct"] += amount
    return out


def _row_lo_hi(effect) -> Tuple[float, float]:
    """`(lo, hi)` dice bounds of one effect row in either key convention,
    `hi = lo` when the side is 0 (the `_shield_base_roll` reading)."""
    lo = effect.get("dice_num")
    if lo is None:
        lo = effect.get("diceNum") or 0
    hi = effect.get("dice_side")
    if hi is None:
        hi = effect.get("diceSide") or 0
    lo, hi = float(lo or 0), float(hi or 0)
    return lo, (hi if hi > 0 else lo)


def mp_based_columns_for_effects(effects) -> Dict[str, float]:
    """MP-based damage EV + env element one cast carries (1012-1016).

    Returns `{"mp_damage", "mp_damage_elem"}` -- the row keys the
    adapters stage into the env's presence-gated `spell_mp_damage` /
    `spell_mp_damage_elem` tables (env.MP_BASED_TABLES; builders wire
    them in a later regen wave). Amount is the literal min/max EV
    `(lo + hi) / 2` of `_price_damage_rows` (client
    `getMinMaxDamageFromRawEffect`, script.js:66205-34; `value` only
    when both bounds are 0), strongest tier per element then the
    dominant element -- the `_price_damage_rows` pick verbatim, so a
    future builder emitting these tables prices exactly like
    `spell_damage_elem`. The element rides the EFFECT ID's own map
    (`MP_BASED_ELEMENTS`), never a dominant-spell-element guess:
    the shipped rows are one per level (1016: 191-210, 1012: 61-70).
    Sentinel rows (lo >= 10000 or hi >= 100000) price nothing, like
    `_damage_rows`. Crit lines are not blended (the normal line).
    `spell_damage_elem` cannot carry this today (builders price
    1012-1016 as other/0 -- damage audit (j)), hence the component
    tables, mirroring `spell_best_damage` (env.BEST_ELEM_TABLES).
    """
    out = {"mp_damage": 0.0, "mp_damage_elem": 0.0}
    by_elem: Dict[int, float] = {}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        if eid not in MP_BASED_ELEMENTS:
            continue
        lo, hi = _row_lo_hi(effect)
        if lo >= 10000 or hi >= 100000:
            continue
        amt = (lo + hi) / 2.0 if (lo or hi) else float(effect.get("value") or 0.0)
        if amt <= 0:
            continue
        elem = MP_BASED_ELEMENTS[eid]
        if amt > by_elem.get(elem, -1.0):
            by_elem[elem] = amt
    if by_elem:
        elem = max(by_elem, key=lambda e: by_elem[e])
        out["mp_damage"] = by_elem[elem]
        out["mp_damage_elem"] = float(elem)
    return out


def no_boost_columns_for_effects(effects) -> Dict[str, float]:
    """No-boost presence flags one cast carries (slots {144, 82, 407}).

    Returns `{"no_boost", "steal_no_boost"}` in {0.0, 1.0} -- the row
    keys staged into env's `spell_no_boost` / `spell_steal_no_boost`
    tables (env.NO_BOOST_TABLES). `no_boost` gates the DAMAGE line
    (144 lost-without-boost, and 82 whose steal damage rides the main
    line like every steal); `steal_no_boost` gates only the steal
    heal-back component (82 alone). 407 sets neither: it is a heal
    row and the client heal path scales it (WITHOUT_BOOST={143}
    only, script.js:86845-54; heal audit (b)#4) -- the damage-side
    `NO_BOOST[P]` check (:87072) never sees it. Presence pricing
    (the invis precedent): the flag is the row's presence, no roll.
    """
    out = {"no_boost": 0.0, "steal_no_boost": 0.0}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        if eid in NO_BOOST_DAMAGE_EFFECTS:
            out["no_boost"] = 1.0
        if eid == STEAL_NO_BOOST_EFFECT:
            out["steal_no_boost"] = 1.0
    return out


def dispatch_heal_columns_for_effects(effects) -> Dict[str, float]:
    """Dispatch-heal percent points one cast carries (effect 90).

    Returns `{"heal_dispatch_pct"}` in percent points of the CASTER's
    current HP -- the row key staged into env's `spell_heal_dispatch_pct`
    table (env.HEAL_DISPATCH_TABLES). The percent is `diceNum` verbatim
    (script.js:86592 `e.diceNum * T / 100` -- NOT a min/max EV: shipped
    rows are fixed side-0 percents, e.g. spell 2456's 200 and 50), and
    multiple priced 90 rows SUM (the client loop adds each effect's
    term, :86856-58; audit (g)#15: 200+50 at caster 1000 HP = 2500).
    Sentinel rows (diceNum >= 10000) price nothing. Crit lines are not
    blended (the normal line's percent).
    """
    out = {"heal_dispatch_pct": 0.0}
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        if int(eid or -1) != DISPATCH_HEAL_EFFECT:
            continue
        lo, _hi = _row_lo_hi(effect)
        if lo >= 10000 or lo <= 0:
            continue
        out["heal_dispatch_pct"] += lo
    return out


# Damage-multiplier family (2800-2815, 3031-3037, generic 1171/1172).
# Client stat map (beautified/script.js:49410) sends each id to one of five
# characteristics per side; `_computeDamage` accumulates E/S percent points
# at :87072 -- (dist<=1 ? Melee : Distance) + (isWeapon ? Weapon : Spells)
# [+ Indirect when indirect] -- applies dealt at :86726
# (`s = trunc(...) * (1 + E/100)`, pre-resist, inside `d()`) and received at
# :87160 (`Q *= (100 - S)/100` after `S = 100 - S` at :87093, post-resist).
# Amounts below are signed STAT DELTAS in percent points, exactly what the
# client's buff application adds to the characteristic:
#   dealt    BOOST_* +amt, DEBOOST_* -amt (2800/2804/2808/2812/3031,
#            2801/2805/2809/2813/3033);
#   received BOOST_* -amt, DEBOOST_* +amt (2802/2806/2810/2814/3035,
#            2803/2807/2811/2815) -- "boost received" RAISES damage taken
#            because S is subtracted from 100 (2814's shipped sentence is
#            "-5% Spell Resistance", the exact instance the env's
#            Contrat x1.05 models; see env.CONTRAT_*).
# 1171/1172 are the generic final-damage pair (client applies them
# post-hoc on NORMAL damages at :86983-87); env casts are all spells, so
# they fold into the Spells channel here.
# Deviation (named, not silent): the literal :49410 sign flags invert the
# Distance dealt pair (2804->!1, 2805->!0) and the Indirect received pair
# (3035->!0, 3037->!1) against their shipped `class_Effects` sentences
# ("+#% ranged damage inflicted" / "+% indirect damage suffered"). The
# semantic signs above follow the sentences + the 2814 precedent.
# unverified: server-side sign for 2804/3035 — decode a recorded Roulette
# (7449) cast's damage deltas vs the pre-cast board to confirm.
MULT_CHANNELS = ("melee", "distance", "weapon", "spells", "indirect")
MULT_DEALT_SIGNS = {
    2800: (0, 1.0), 2801: (0, -1.0), 2804: (1, 1.0), 2805: (1, -1.0),
    2808: (2, 1.0), 2809: (2, -1.0), 2812: (3, 1.0), 2813: (3, -1.0),
    3031: (4, 1.0), 3033: (4, -1.0), 1171: (3, 1.0), 1172: (3, -1.0),
}
MULT_RECEIVED_SIGNS = {
    2802: (0, -1.0), 2803: (0, 1.0), 2806: (1, -1.0), 2807: (1, 1.0),
    2810: (2, -1.0), 2811: (2, 1.0), 2814: (3, -1.0), 2815: (3, 1.0),
    3035: (4, -1.0), 3037: (4, 1.0),
}
MULTIPLIER_EFFECTS = frozenset(MULT_DEALT_SIGNS) | frozenset(MULT_RECEIVED_SIGNS)


def multiplier_columns_for_effects(effects) -> Dict[str, Any]:
    """Dealt/received multiplier percent points one cast arms, per channel.

    Returns `{"mult_dealt", "mult_received"}` 5-vectors in MULT_CHANNELS
    order (melee, distance, weapon, spells, indirect) of signed stat deltas
    (see the MULT_* note above) plus `mult_dealt_duration` /
    `mult_received_duration`: the last *priced* row of each side's own
    `duration` verbatim (-1 permanent included, mirroring
    `erosion_columns_for_effects` / `buff_duration`). Pricing is
    `_shield_base_roll`'s forceMinMax EV (every shipped 28xx row is a fixed
    amount with side 0 -- the amount percent -- so the EV is the fixed
    `diceNum`/`value`); sentinel/zero rows price nothing and do not win the
    duration slot. Multiple rows of a channel sum (the shield/buff
    multiple-row rule): Exaltation's three delay-staggered 2812 rows
    (3/3/4, delays 0/1/2, duration -1) price one +10 permanent grant --
    the delay stagger is NOT modelled (residual, shared with every buff
    column), and masked-split rows (Psychopath Mask's allied/self 2800s)
    likewise sum into the one row amount. Crit lines are not blended:
    like heal/shield/erosion, the normal line's amount is the row's.
    Stage into the env's physics-only `spell_mult_*` tables
    (env.MULT_TABLES); row keys here keep the `mult_` prefix of the
    `buff_`/`erosion_` row conventions.
    """
    out: Dict[str, Any] = {
        "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
        "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
    }
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        signed = MULT_DEALT_SIGNS.get(eid)
        side = "mult_dealt" if signed is not None else None
        if signed is None:
            signed = MULT_RECEIVED_SIGNS.get(eid)
            side = "mult_received" if signed is not None else None
        if signed is None:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        channel, sign = signed
        out[side][channel] += sign * amount
        out[side + "_duration"] = float(int(effect.get("duration") or 0))
    return out


# Trigger-rule families (env physics only; see env.TRIGGER_TABLES): effects
# whose amount is NOT granted at cast time but accrues from later fight
# events on the holder. Census over spells.jsonl + class_Effects (w49):
#   Punishment 788 "Punishment of #2 for #3 turn(s)" (ACTION_CHARACTER_
#             PUNISHMENT): `diceNum` is the punished characteristic's effect
#             id, `diceSide` the accumulation cap, `duration` the buff
#             turns. The power flavour (diceNum 138, the Power boost) ships
#             on Sacrier Martyr Punishment 5937 (cap 100-300 by level,
#             duration 4; official text "increases it again each time
#             damage is received", flat 138 row beside it) and Spectral
#             Glow 12355 (138 row cap 400 dur 2 beside a 407 row). The
#             client accumulates the server-sent per-hit amount into the
#             buff's param1 (BasicBuff.addBuff, beautified script.js
#             :61187-88 `setParam1(getParam1() + e.getParam2())`), i.e. +1
#             power per HP of damage taken, capped at diceSide; env adds
#             the cast's nominal (post-resist, pre-shield) damage. The 407
#             (heal) and 118/123/126 punishment flavours (Vital Punishment
#             6313, Bloodthirsty Punishment 3055, Heroism 6805's siblings)
#             are NOT priced here -- deferred, never guessed.
#   Charge     293 "Increases #1's basic damage by #3": `diceNum` is the
#             referenced spell whose basic damage grows, `value` the flat
#             points per row, `duration` the buff turns. Player-kit
#             carriers are few (census over breeds.jsonl kits): Enutrof
#             Prime of Life 12507 (two rows, ref 12507, +30 each, dur 1 --
#             "the spell's damage increases for subsequent castings"),
#             Iop Sword of Fate 8293 / Iop's Wrath 8119, Cra Punitive
#             Arrow 5811 / Plaguing Arrow 12439, Sadida 191/4762,
#             Eniripsa Exhausting Word 5701. Rows for one referenced spell
#             SUM (the client stacks 293 buffs, addBuff :61184-85); a row
#             for a different spell overwrites the one slot (the
#             range-spell precedent). 293 is deliberately NOT settled in
#             NAMED_KIND: it falls through to `damage` today but prices 0
#             there (diceNum is a spell id, >= 10000 sentinel in
#             `_shield_base_roll`), so retyping would only churn pins.
PUNISHMENT_EFFECT = 788
PUNISHMENT_POWER_EFFECT = 138
CHARGE_EFFECT = 293


def punishment_columns_for_effects(effects) -> Dict[str, float]:
    """Punishment-power cap + duration one cast arms (effect 788/138).

    Returns `{"punishment_cap", "punishment_duration"}` -- the row keys
    the adapters stage into env's `spell_punishment_cap` /
    `spell_punishment_duration` tables. `diceSide` is the cap verbatim
    (never a roll: `useDice` is False on the 788 template) and the last
    138-flavoured row wins (one scalar slot; shipped levels carry at
    most one). Non-138 flavours price 0 here (see the census note).
    """
    out = {"punishment_cap": 0.0, "punishment_duration": 0.0}
    for effect in effects or []:
        if not isinstance(effect, dict):
            continue
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        if eid != PUNISHMENT_EFFECT:
            continue
        if _int_field(effect, "diceNum", "dice_num") != PUNISHMENT_POWER_EFFECT:
            continue
        cap = float(_int_field(effect, "diceSide", "dice_side"))
        if cap <= 0:
            continue
        out["punishment_cap"] = cap
        out["punishment_duration"] = float(int(effect.get("duration") or 0))
    return out


def charge_columns_for_effects(effects) -> Dict[str, float]:
    """Spell-scoped basic-damage charge one cast arms (effect 293).

    Returns `{"charge_basic", "charge_spell", "charge_duration"}` --
    the row keys staged into env's `spell_charge_basic` /
    `spell_charge_spell` / `spell_charge_duration` tables. `value` is
    the flat points verbatim (NOT a roll: diceNum is the referenced
    spell id, diceSide ships 0); rows for the same referenced spell
    sum their points and keep the last row's duration, a row for a
    different spell overwrites (one slot, range-spell precedent).
    """
    out = {"charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0}
    for effect in effects or []:
        if not isinstance(effect, dict):
            continue
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        if eid != CHARGE_EFFECT:
            continue
        ref = _int_field(effect, "diceNum", "dice_num")
        if not ref:
            continue
        amount = float(effect.get("value") or 0.0)
        if out["charge_spell"] == float(ref):
            out["charge_basic"] += amount
        else:
            out["charge_spell"] = float(ref)
            out["charge_basic"] = amount
        out["charge_duration"] = float(int(effect.get("duration") or 0))
    return out


def trigger_columns_for_effects(effects) -> Dict[str, float]:
    """Both trigger families one cast arms (788-power + 293 charge)."""
    out = punishment_columns_for_effects(effects)
    out.update(charge_columns_for_effects(effects))
    return out


# Buff-grant families priced into `heuristic._buff_info`'s optional columns
# (`spell_buff_ap`/`spell_buff_mp`/`spell_buff_power`/`spell_buff_range`/
# `spell_buff_resist`/`spell_buff_shield`, heuristic.py:30-80: any positive
# column signs the row an ally buff). Every id is read off the shipped
# `recon/static/raw/class_Effects.json` template + characteristic (+ the
# `classify_effect` kind it yields):
#   AP     111 "#1{~1~2 to }#2 AP" char1 bonus+1 (ap_gain);
#          120 "+#1{~1~2 to }#2 AP" char0 (ap_gain via the leading '+').
#   MP     128 "#1{~1~2 to }#2 MP" char23 bonus+1 (mp_gain);
#           78 "+#1{~1~2 to }#2 MP" char0 (mp_gain via '+').
#   Range  117 "#1{~1~2 to }#2 Range" char19 bonus+1 (stat_up);
#          136 "Increases caster's range by #1{~1~2 to }#2" char19 (stat_up).
#   Power  138 "#1{~1~2 to }#2 Power" char17 bonus+1 (stat_up): the %power
#          characteristic (`spell_buff_power` is clipped to [0,300]% there).
#   Resist 210 "#1{~1~2 to }#2% Earth Resistance" char33, 211 Water char35,
#          212 Air char36, 213 Fire char34, 214 Neutral char37 (all stat_up;
#          heuristic.py cites the Feathering 210-214 rows). 1076
#          "#1{~1~2 to }#2% Resistance" char101 names no element, so it
#          prices every element slot.
# Deliberately NOT priced (0, never guessed): the negative twins (168/169
# AP/MP, 116/135 range, 186 power, 215-219 resist% -- debuff direction, and
# the columns are positive-grant signals), steals (84/440 AP, 77/441 MP --
# `ap_loss`/`mp_loss` in NAMED_KIND, debuff direction on the recipient),
# parries (160-163 char27/28 -- priced by `parry_columns_for_effects`
# into the env's `spell_parry_*` tables instead, never as buff grants),
# spell-cost/reduction scopes (285/2985,
# 410/412 char82/83), flat resist points (240-244 char54-58 bonus+1: the
# column is %resist, flat points are a different unit), PvP resist
# (250-254, 260-264), power scopes (226 traps char69, 1054 spells char98,
# 1144 weapons char103), and the characteristic-16 "Damage" family
# (112/121/137/142/165: flat damage on the recipient's dealt damage, not
# %power; 105/265/164 are damage-*taken* reduction, `other` in NAMED_KIND).
BUFF_AP_EFFECTS = frozenset({111, 120})
BUFF_MP_EFFECTS = frozenset({128, 78})
BUFF_RANGE_EFFECTS = frozenset({117, 136})
BUFF_POWER_EFFECTS = frozenset({138})
# Element slot = index in ELEMENTS ("neutral", "earth", "fire", "water",
# "air") below -- the env/heuristic resist-vector order.
BUFF_RESIST_ELEMENT = {210: 1, 211: 3, 212: 4, 213: 2, 214: 0}
BUFF_RESIST_ALL_EFFECT = 1076
BUFF_EFFECT_IDS = frozenset(
    BUFF_AP_EFFECTS | BUFF_MP_EFFECTS | BUFF_RANGE_EFFECTS | BUFF_POWER_EFFECTS
    | set(BUFF_RESIST_ELEMENT) | {BUFF_RESIST_ALL_EFFECT})

# Range-modifier family beyond the positive 117/136 buff pair above. Every
# id is read off the shipped `class_Effects` template + operator (+ the
# `classify_effect` kind it yields, now settled in NAMED_KIND):
#   Caster delta  117 "#1{~1~2 to }#2 Range" char19 bonus+1 (stat_up);
#                  136 "Increases caster's range by #1{~1~2 to }#2" char19
#                  (stat_up); 116 "-#1{~1~2 to -}#2 Range" char19 bonus-1
#                  (stat_down); 135 "Reduces caster's range by
#                  #1{~1~2 to }#2" char19 operator "-" (other, see
#                  NAMED_KIND). All four are `forceMinMax`: `dice_num`/
#                  `dice_side` are roll MIN/MAX, EV via `_shield_base_roll`
#                  exactly like the buff pricing. 135 ships 0 rows in the
#                  raw/jsonl tables today; the id rides the set so a Touch
#                  row carrying it prices negative instead of `stat_up`.
#   Per-spell     281 "Increases the range of the spell #1 by #3" (14
#                  shipped spells; `diceNum` = referenced spell id,
#                  `value` = flat delta, `diceSide` 0 -- NOT a roll, so
#                  `_shield_base_roll` must never price it: it would add
#                  the spell id); 294 "Reduces #1's range by #3" (spell
#                  2737 only, same payload shape).
#   Steal         320 "Steals #1{~1~2 to }#2 range", forceMinMax (122
#                  shipped instances, enemy mask): the amount moves from
#                  the victim to the caster.
#   Lock toggles  282 "#1's range becomes modifiable" (`diceNum` =
#                  referenced spell, shipped once: spell 9649 -> 9657);
#                  2995 "Makes the #1 spell's range non-modifiable"
#                  (shipped once: spell 10551 -> 51). Both payloads are
#                  the referenced spell id in `diceNum`.
RANGE_CASTER_UP_EFFECTS = BUFF_RANGE_EFFECTS            # 117, 136
RANGE_CASTER_DOWN_EFFECTS = frozenset({116, 135})
RANGE_CASTER_EFFECTS = RANGE_CASTER_UP_EFFECTS | RANGE_CASTER_DOWN_EFFECTS
RANGE_SPELL_UP_EFFECT = 281
RANGE_SPELL_DOWN_EFFECT = 294
RANGE_SPELL_EFFECTS = frozenset({RANGE_SPELL_UP_EFFECT, RANGE_SPELL_DOWN_EFFECT})
RANGE_STEAL_EFFECT = 320
RANGE_MODIFIABLE_EFFECT = 282        # referenced spell becomes boostable
RANGE_NONMODIFIABLE_EFFECT = 2995    # referenced spell becomes locked
RANGE_LOCK_EFFECTS = frozenset({RANGE_MODIFIABLE_EFFECT,
                                RANGE_NONMODIFIABLE_EFFECT})
RANGE_EFFECT_IDS = frozenset(
    RANGE_CASTER_EFFECTS | RANGE_SPELL_EFFECTS | RANGE_LOCK_EFFECTS
    | {RANGE_STEAL_EFFECT})


def range_can_boost_of(level: Dict[str, Any]) -> Optional[bool]:
    """Per-level `rangeCanBeBoosted` gate: True/False when a level row
    carries it (raw `rangeCanBeBoosted` or graph `range_can_boost`), else
    None (unknown/ungated). Only an explicit False gates pricing; an
    absent field -- every pre-backfill graph row and every synthetic row
    built before this wave -- prices exactly as before, so carriage is
    opt-in by data, never a silent zero."""
    if not isinstance(level, dict):
        return None
    for key in ("range_can_boost", "rangeCanBeBoosted"):
        if key in level and level[key] is not None:
            val = level[key]
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() in ("1", "true", "yes")
            try:
                return bool(int(val))
            except (TypeError, ValueError, OverflowError):
                return None
    return None


def _grid_align_flag(source: Dict[str, Any], *keys: str) -> float:
    """1.0 when the first present of `keys` on `source` is truthy, else 0.0.

    Grid-alignment carriage under its three spellings (`castTestLos` raw
    spelllevels, `need_los` graph rows, `los` typed records): the first
    spelling a source carries wins, mirroring `range_can_boost_of`'s
    two-spelling lookup above. Absent everywhere reads unconstrained
    (0.0) -- the pre-emission read, never a guessed constraint.
    """
    if not isinstance(source, dict):
        return 0.0
    for key in keys:
        if key in source and source[key] is not None:
            return 1.0 if source[key] else 0.0
    return 0.0


def grid_align_columns_for_level(level: Dict[str, Any]) -> Dict[str, float]:
    """Cast-geometry row keys (`test_los`/`cast_in_line`/`cast_in_diagonal`).

    1.0 when the level requires line-of-sight / a straight line / a
    diagonal, read off the same source fields the feature record types
    (`castTestLos`/`castInLine`/`castInDiagonal` on raw level rows);
    graph rows carry the snake spellings (`need_los`/`cast_in_line`/
    `cast_in_diagonal`) and typed records the short ones (`los`/`line`/
    `diagonal`). Physics only: `env` refuses unconstrained-grid casts
    violating a set flag in grid mode (env.GRID_ALIGN_TABLES); every
    other consumer ignores the keys exactly as before.
    """
    return {
        "test_los": _grid_align_flag(level, "castTestLos", "need_los",
                                     "test_los", "los"),
        "cast_in_line": _grid_align_flag(level, "castInLine", "cast_in_line",
                                         "line"),
        "cast_in_diagonal": _grid_align_flag(level, "castInDiagonal",
                                             "cast_in_diagonal", "diagonal"),
    }


def range_columns_for_effects(effects,
                              range_can_boost: Optional[bool] = None
                              ) -> Dict[str, float]:
    """Range-modifier amounts one cast carries (normal effects, either key
    convention). Returns:

    `range_delta`        signed caster-range delta: 117/136 positive,
                         116/135 negative, each the forceMinMax EV
                         (`_shield_base_roll`: `value + (lo+hi)/2`, sentinel
                         rows 0). GATED: when `range_can_boost is False`
                         this prices 0 -- the shipped pin is spell 505's
                         136 row (level rangeCanBeBoosted False). The gate
                         keys on the CARRIER level row handed in here,
                         the only level a row-build prices against.
    `range_spell_delta`  signed delta on ONE referenced spell (281 +, 294
                         -): `diceNum`/`dice_num` is the spell id, `value`
                         the flat magnitude (abs), `diceSide` ignored.
                         NOT gated by the carrier level's flag: shipped
                         pairings are explicit spell-scoped overrides of
                         non-boostable spells (2736/2737 -> 2734, all three
                         levels rangeCanBeBoosted False; the same shape
                         links most 281 carriers to False referenced
                         spells), and 282 exists precisely to flip a
                         False spell's boostability -- gating the explicit
                         delta on the static flag would price the shipped
                         family at ~0. One scalar slot: a second row for
                         the same spell accumulates, a row for a different
                         spell overwrites (last wins, the immunity/
                         dispel-spell precedent; shipped residual: spell
                         10239 carries two different referenced spells).
    `range_spell`        that referenced spell id (0 = none).
    `range_steal`        320 forceMinMax EV, unsigned (rows sum). NOT
                         gated: a steal moves range by the victim's own
                         pool, not by the carrier level's boostability.
    `range_lock`         boostability toggle on the referenced spell:
                         +1 = 2995 non-modifiable, -1 = 282 modifiable,
                         0 = none (the roll_clamp signed-flag shape).
                         Last row wins. NOT gated -- the toggle IS the
                         gate state, so pricing it 0 on a False level
                         would erase spell 9649's only unlock row.
    `range_lock_spell`   the toggle's referenced spell id (0 = none).
    """
    out: Dict[str, float] = {
        "range_delta": 0.0, "range_spell_delta": 0.0, "range_spell": 0.0,
        "range_steal": 0.0, "range_lock": 0.0, "range_lock_spell": 0.0}
    gated = range_can_boost is False
    for effect in effects or []:
        if not isinstance(effect, dict):
            continue
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        if eid in RANGE_CASTER_EFFECTS:
            if gated:
                continue
            amount = _shield_base_roll(effect)
            if amount <= 0:
                continue
            out["range_delta"] += amount if eid in RANGE_CASTER_UP_EFFECTS \
                else -amount
        elif eid in RANGE_SPELL_EFFECTS:
            ref = _int_field(effect, "diceNum", "dice_num")
            if not ref:
                continue
            amount = abs(float(effect.get("value") or 0.0))
            delta = amount if eid == RANGE_SPELL_UP_EFFECT else -amount
            if out["range_spell"] == float(ref):
                out["range_spell_delta"] += delta
            else:
                out["range_spell"] = float(ref)
                out["range_spell_delta"] = delta
        elif eid == RANGE_STEAL_EFFECT:
            amount = _shield_base_roll(effect)
            if amount > 0:
                out["range_steal"] += amount
        elif eid in RANGE_LOCK_EFFECTS:
            ref = _int_field(effect, "diceNum", "dice_num")
            out["range_lock"] = 1.0 if eid == RANGE_NONMODIFIABLE_EFFECT \
                else -1.0
            out["range_lock_spell"] = float(ref)
    return out


# Teleport / swap / carry / throw / zone-spawn family. Every id is read
# off the shipped `class_Effects` template (+ the `classify_effect` kind
# it yields, settled in NAMED_KIND above):
#   Teleport  4 "Teleports to the targeted cell" (319 shipped levels;
#             `diceNum` = 1..6 payload, 63 sentinel on 20 rows, carried
#             verbatim as the ref); 1106 "Symmetric teleportation
#             relative to the target", 1105 "...to the other side of the
#             caster", 1100 "...to previous position" (`diceNum` 0/1
#             switch flag shipped), 1099 "...to the cell where they
#             started their turn", 2949 "Teleports to a specific cell"
#             (the cell rides the `;NNN` zone string, `diceNum` 0).
#             Union over the six ids: 252 spells / 578 levels shipped.
#   Swap      8 "Switches positions" (151 spells; no payload).
#   Carry     50 "Carries the target" (4 spells), throw 51 "Throws the
#             target" (6 spells); no payload.
#   Trap      400 "Sets a grade #2 trap" (85 spells): `diceNum` =
#             referenced payload spell id, `diceSide` = 1-based grade
#             rank into that spell's level list, `value` = colour code.
#   Glyph     401/402 "Sets a grade #2 glyph", 1091 "Places a grade #2
#             Glyph" (121/51/112 spells): same payload shape as 400.
#   Bomb ops  1009 "Activate a bomb" (target mask names the bomb
#             fighters, e.g. `F3112`: no dice, no ref spell), 1190
#             "+#1{~1~2 to }#2 bombs" / 1191 "-#1... bombs" (forceMinMax
#             signed bomb COUNT in the dice, never damage), 1025
#             "Trigger traps", 1026 "Trigger glyphs".
#   Dissipate 2018 "Dissipate the target's glyphs", 2019 "...traps".
#   Aura      3055/3057 spawn, 3059 area, 3061 size, 3063 element, 3065
#             release/recall, 3067 reset, 3069 trigger, 3073 repel-out,
#             3075 attract-to, 3079 remove (only the odd ids have
#             `class_Effects` rows; `diceNum`/`diceSide`/`value` are
#             aura id / size / colour payloads, not rolls).
# KINDS labels stay as they are: teleport/swap/glyph keep their entries,
# 400 stays in the `glyph` lump, and carry/throw/bomb/trigger/dissipate/
# aura settle as `other` (see NAMED_KIND). The distinctions this wave
# adds live in the physics-only `telezone_columns_for_effects` codes:
#   `teleport_kind` 0 none, 1 dest-cell (4), 2 symmetric (1106),
#             3 other-side (1105), 4 previous-position (1100),
#             5 turn-start (1099), 6 specific-cell (2949); last row wins.
#   `teleport_ref`  that row's payload verbatim: `diceNum` for
#             4/1100/others (all shipped 0 except 4's 1..6/63 and
#             1100's 0/1), the `;NNN` cell for 2949. NOT a spell id --
#             no teleport effect references a spell -- shaped like
#             `range_spell` only in being the second scalar of the pair.
#   `zone_kind`   0 none, 1 trap (400), 2 glyph (401/402/1091),
#             3 bomb (1009/1190/1191), 4 trigger-traps (1025),
#             5 trigger-glyphs (1026), 6 dissipate-glyphs (2018),
#             7 dissipate-traps (2019); last row wins (one slot).
#   `zone_spell`  trap/glyph referenced payload spell id (`diceNum`),
#             0 for the bomb/trigger/dissipate kinds and for none.
#   `zone_damage` trap/glyph payload pricing: the referenced spell's
#             level at the row's grade rank (`diceSide`, clamped),
#             exec-inline expanded, priced dominant-element EV by the
#             shared damage port (`_price_damage_rows` over
#             `_damage_rows`). Rows SUM (spell 13 lv61 places three
#             glyphs; the slot prices every spawn the cast places).
#             0 when no resolver is handed in (the Touch NdS convention
#             must never feed the min/max port -- touch rows price kind/
#             radius/ref only) and for bomb/trigger/dissipate kinds,
#             which carry no dice of their own this wave.
#   `zone_endturn` 1.0 iff the winning (last) zone row is effect 402
#             (`ACTION_FIGHT_ADD_GLYPH_CASTING_SPELL_ENDTURN`, client
#             script.js:49079); 401 and the 1091 glyph-aura spawn carry
#             no ENDTURN name and price 0.0. The client lumps
#             401/402/1091 (`GLYPH_TRIGGERING_SPELLS`), so this split
#             exists only here: env ticks 402-kind glyphs at the
#             occupant's turn end and 401/1091 at their turn start.
#   `zone_duration` the winning zone row's own `duration` field
#             VERBATIM (-1 = permanent included), never the
#             mechanic-max `spell_duration` (0-floored, rider-inflated:
#             `mechanic_columns` below). Last zone row wins, like
#             kind/radius/spell.
#   `zone_elem`   payload dominant element index (`ELEMENTS` order:
#             neutral 0, earth 1, fire 2, water 3, air 4) from the
#             same `_price_damage_rows` pick that prices
#             `zone_damage`; over summed spawn rows the element of
#             the largest-damage row (0 when none prices damage).
#   `aura`        1.0 when any aura id rides the cast. Row carriage
#             only: no emission table this wave. Aura does not fit the
#             zone shape -- a spawn is a multi-effect rider (3055/3057
#             + 3059 area + the cast's own damage/shield lines, e.g.
#             shipped spells 13579/13683) whose size/element/effects
#             ops (3061/3063/3077-family) mutate it later; pricing one
#             scalar kind/radius/damage now would freeze the spawn
#             snapshot as if it were the aura. DEFERRED to the wave
#             that applies zones in env, which owns the aura entity.
TELEPORT_KIND_BY_EFFECT = {
    4: 1.0,        # to the targeted cell
    1106: 2.0,     # symmetric relative to the target
    1105: 3.0,     # to the other side of the caster
    1100: 4.0,     # to previous position
    1099: 5.0,     # to the turn-start cell
    2949: 6.0,     # to a specific cell (`;NNN` zone)
}
TELEPORT_EFFECTS = frozenset(TELEPORT_KIND_BY_EFFECT)
SWAP_EFFECT = 8
CARRY_EFFECT = 50
THROW_EFFECT = 51
TRAP_EFFECT = 400
GLYPH_EFFECTS = frozenset({401, 402, 1091})
ZONE_SPAWN_EFFECTS = frozenset({TRAP_EFFECT} | GLYPH_EFFECTS)
BOMB_ACTIVATE_EFFECT = 1009
BOMB_ADD_EFFECT = 1190
BOMB_REMOVE_EFFECT = 1191
TRIGGER_TRAP_EFFECT = 1025
TRIGGER_GLYPH_EFFECT = 1026
DISSIPATE_GLYPH_EFFECT = 2018
DISSIPATE_TRAP_EFFECT = 2019
ZONE_KIND_BY_EFFECT = {
    400: 1.0, 401: 2.0, 402: 2.0, 1091: 2.0,
    1009: 3.0, 1190: 3.0, 1191: 3.0,
    1025: 4.0, 1026: 5.0, 2018: 6.0, 2019: 7.0,
}
AURA_EFFECTS = frozenset({
    3055, 3057, 3059, 3061, 3063, 3065, 3067, 3069, 3073, 3075, 3079})
TELEZONE_EFFECT_IDS = frozenset(
    TELEPORT_EFFECTS | {SWAP_EFFECT, CARRY_EFFECT, THROW_EFFECT}
    | set(ZONE_KIND_BY_EFFECT) | AURA_EFFECTS)

_ZONE_CELL = re.compile(r"^;(\d+)")


def _zone_string(effect: Dict[str, Any]) -> str:
    """Effect zone verbatim: jsonl `zone`, raw D2O `rawZone` (Touch rows
    carry neither -- zone reads empty, radius 0)."""
    for key in ("zone", "rawZone"):
        val = (effect or {}).get(key)
        if val is not None:
            return str(val)
    return ""


_ZONE_INT_TOKEN = re.compile(r"^\s*([+-]?\d+)")

# Client zone grammar. Sources (client/beautified/script.js): defaults
# `AREA_SIZE=1, MIN_AREA_SIZE=0, EFFICIENCY=10, MAX_EFFICIENCY_APPLY=4,
# WIDTH=1, MIN_WIDTH=0, LOS=false` (:2024-2032); `parseZone`
# (:48510-48552) -- token 1 is `zoneSize`, token 2 is `zoneMinSize`
# only for `hasMinSize` shapes (table :49427-49554, rows below), else
# efficiency; `l` forces size/min 0 (:48522); `R` is special-cased
# (:48523, tokens size,width,minSize,minWidth,efficiency,maxEfficiency,
# LOS with JS `Boolean(token)` -- `Boolean("0")` is true); arity 4/5
# always fill min/efficiency (/LOS at :48550). Shape fns
# (:65763-65858) mapped in `getSpellEffectZone`'s table
# (:65897-65991); `withoutCenter` shapes start at `zoneMinSize || 1`
# (:66001); null/missing shapes fall back to the centre (:66013).
_ZONE_HAS_MIN_SIZE = frozenset("XTCQ+#-UR")
_ZONE_KNOWN_SHAPES = frozenset("XLTPDCOQVW+#*/-GIUaAR")  # EFFECT_SHAPES keys, :49427-49554
_ZONE_BARE_SIZE_ONE = frozenset("XUTCGQ+V")  # parseZone arity-0 specials, :48526-48533


def _zone_int_token(token: str) -> int:
    """JS `parseInt(token, 10)` over shipped tokens (plain integers;
    a non-numeric token reads 0 here instead of NaN -- no shipped zone
    token is non-numeric)."""
    match = _ZONE_INT_TOKEN.match(str(token or ""))
    return int(match.group(1)) if match else 0


def parse_zone(text: Any) -> Dict[str, Any]:
    """Port of the client's `parseZone` (script.js:48510-48552) over one
    zone string. Returns `shape/size/min_size/efficiency/
    max_efficiency/width/min_width/los` (ints; `los` a bool).

    Documented deviation: `;NNN...` specific-cell lists return
    size/min 0 -- their tokens are cell ids, not sizes, and the client
    preview ignores them (`z[";"]` is null, :65904, centre fallback
    :66013), where a literal JS port would misread arity-1 cell ids as
    sizes. Every other glyph follows the token grammar above,
    including bare-glyph defaults (arity 0: the eight specials at
    :48526-48533 and the AREA_SIZE default both read size 1)."""
    zone = str(text or "")
    shape = zone[:1]
    tokens = zone[1:].split(",") if len(zone) > 1 else []
    out: Dict[str, Any] = {
        "shape": shape, "size": 1, "min_size": 0, "efficiency": 10,
        "max_efficiency": 4, "width": 1, "min_width": 0, "los": False}
    if shape == ";":
        out.update(size=0, min_size=0)
        return out
    if shape == "l":
        out.update(size=0, min_size=0, efficiency=0, max_efficiency=0)
        return out
    if shape == "R":
        def _tok(i: int) -> Any:
            return tokens[i] if i < len(tokens) and tokens[i] != "" else None
        if _tok(0) is not None:
            out["size"] = _zone_int_token(_tok(0))
        if _tok(1) is not None:
            out["width"] = _zone_int_token(_tok(1))
        if _tok(2) is not None:
            out["min_size"] = _zone_int_token(_tok(2))
        if _tok(3) is not None:
            out["min_width"] = _zone_int_token(_tok(3))
        if _tok(4) is not None:
            out["efficiency"] = _zone_int_token(_tok(4))
        if _tok(5) is not None:
            out["max_efficiency"] = _zone_int_token(_tok(5))
        out["los"] = _tok(6) is not None
        return out
    if len(tokens) == 0:
        if shape in _ZONE_BARE_SIZE_ONE:
            out["size"] = 1
        return out
    if len(tokens) == 1:
        out["size"] = _zone_int_token(tokens[0])
        return out
    if len(tokens) == 2:
        out["size"] = _zone_int_token(tokens[0])
        if shape not in _ZONE_KNOWN_SHAPES:
            return out
        if shape in _ZONE_HAS_MIN_SIZE:
            out["min_size"] = _zone_int_token(tokens[1])
        else:
            out["efficiency"] = _zone_int_token(tokens[1])
        return out
    if len(tokens) == 3:
        out["size"] = _zone_int_token(tokens[0])
        if shape not in _ZONE_KNOWN_SHAPES:
            return out
        if shape in _ZONE_HAS_MIN_SIZE:
            out["min_size"] = _zone_int_token(tokens[1])
            out["efficiency"] = _zone_int_token(tokens[2])
        else:
            out["efficiency"] = _zone_int_token(tokens[1])
            out["max_efficiency"] = _zone_int_token(tokens[2])
        return out
    if len(tokens) == 4:
        out["size"] = _zone_int_token(tokens[0])
        out["min_size"] = _zone_int_token(tokens[1])
        out["efficiency"] = _zone_int_token(tokens[2])
        out["max_efficiency"] = _zone_int_token(tokens[3])
        return out
    if len(tokens) == 5:
        out["size"] = _zone_int_token(tokens[0])
        out["min_size"] = _zone_int_token(tokens[1])
        out["efficiency"] = _zone_int_token(tokens[2])
        out["max_efficiency"] = _zone_int_token(tokens[3])
        out["los"] = tokens[4] != ""
        return out
    # Arity > 5 has no JS switch case: defaults stand (shipped only on
    # `;` cell lists, handled above).
    return out


def zone_radius_of(effect: Dict[str, Any]) -> float:
    """Effective zone size of one effect row: `parseZone`'s `zoneSize`
    (script.js:48510-48552) over the row's zone string -- token 1 for
    sized shapes (`C3,0,0` -> 3, `X1,1` -> 1, sentinels such as
    60/61/63 carried as shipped), the AREA_SIZE default 1 for bare
    glyphs, 0 for `l` zones (:48522). Inventory guards carried from
    the pre-grammar reading: an empty zone, a `;NNN` specific-cell
    list (its tokens are cell ids, priced by `_teleport_ref_of`
    instead), and the bare `P` point carry radius 0."""
    zone = _zone_string(effect).strip()
    if not zone or zone.startswith(";") or zone == "P":
        return 0.0
    return float(parse_zone(zone)["size"])


def zone_min_size_of(effect: Dict[str, Any]) -> float:
    """Raw `zoneMinSize` token of one effect row (see `parse_zone`):
    token 2 for `hasMinSize` shapes (`C3,1` -> 1; script.js:49427-
    49554), the arity-4/5 slot otherwise, 0 when the grammar carries
    none (`l`, `;...`, bare glyphs, efficiency-token shapes). This is
    the PARSED min; each shape fn consumes it per its own rule --
    ring fns include the centre iff min == 0 (:65763-65852), `Q`/`#`
    start at `max(min, 1)` (:66001), `W` never centres (:65826),
    `O` rings at exactly size (:65839-41), `I` rings size..39
    (:65843-45) -- which is why the shape code rides beside it."""
    zone = _zone_string(effect).strip()
    if not zone:
        return 0.0
    return float(parse_zone(zone)["min_size"])


# Zone shape codes (`zone_shape`, emitted as `spell_zone_shape`):
# codes 1-7 are the pre-existing env raster contracts (unchanged);
# codes 8-16 are new glyphs the env raster wave consumes next (until
# then the env fallthrough treats them as code 7 -- this wave ships
# the decode only, see the w52 report). Per glyph, the client fn
# (`getSpellEffectZone` table, script.js:65897-65991):
#   1 `C`     fn `n` Manhattan rings min..size (:65763)
#   2 `X`     fn `o` orth rays min..size (:65774)
#   3 `+`     fn `a` diagonal rays min..size (:65781)
#   4 `G`     fn `s` Chebyshev rings min..size (:65795)
#   5 centre  null shapes `P A a D Z ; l` (+ key `0`) (:65898-65905)
#             and `B`, absent from both client tables (searched
#             :65897-65991 and :49427-49554) -> error+centre (:66013)
#   6 `L`/`/` fn `u` forward ray along sign(centre-caster) (:65834)
#   7 `T`/`-` fn `f` both-ways ray along (dir_y, -dir_x) (:65847)
#   8 `O`     fn `p` = fn `n` at exactly size: the RING, no centre
#             (:65839-41) -- was miscoded 1 (disc) before this wave
#   9 `Q`     fn `o` orth rays, withoutCenter (:65966-70)
#   10 `#`    fn `a` diagonal rays, withoutCenter (:65971-75)
#   11 `*`    fn `r` orth+diagonal star (:65788)
#   12 `V`    fn `c` forward cone widening perpendicular (:65805)
#   13 `W`    fn `d` Chebyshev rings, centre never (:65826)
#   14 `U`    fn `l` two diagonal points per ring behind the aim
#             (:65815)
#   15 `I`    fn `h` Manhattan rings size..39 (`w = 39`, :65888)
#             (:65843-45)
#   16 `R`    fn `m` rotated rectangle minWidth..width x
#             minSize..size (:65854-57); consumes `zone_width` /
#             `zone_min_width` beside size/min (:48523)
# 0 = legacy: empty zone, and glyphs absent from both client tables
# (no shipped glyph is absent except `B`, centre above) -- the env's
# pre-existing BFS diamond applies exactly as before.
ZONE_SHAPE_BY_LETTER = {
    "C": 1.0, "X": 2.0, "+": 3.0, "G": 4.0,
    "P": 5.0, "A": 5.0, "a": 5.0, "D": 5.0, "Z": 5.0, ";": 5.0,
    "l": 5.0, "B": 5.0, "0": 5.0,
    "L": 6.0, "/": 6.0, "T": 7.0, "-": 7.0,
    "O": 8.0, "Q": 9.0, "#": 10.0, "*": 11.0, "V": 12.0, "W": 13.0,
    "U": 14.0, "I": 15.0, "R": 16.0,
}


def zone_shape_of(effect: Dict[str, Any]) -> float:
    """Zone shape code of one effect row (see `ZONE_SHAPE_BY_LETTER`):
    the zone string's first glyph, 0.0 for an empty zone or a glyph
    with no client rule (the env legacy-diamond reading)."""
    zone = _zone_string(effect).strip()
    if not zone:
        return 0.0
    return ZONE_SHAPE_BY_LETTER.get(zone[0], 0.0)


def _teleport_ref_of(effect: Dict[str, Any], eid: int) -> float:
    """Teleport payload verbatim: the `;NNN` cell for 2949 (its
    specific cell rides the zone string), else `diceNum`/`dice_num`
    (4's 1..6/63, 1100's 0/1 switch flag, 0 everywhere else shipped)."""
    if eid == 2949:
        match = _ZONE_CELL.match(_zone_string(effect).strip())
        if match:
            return float(int(match.group(1)))
    return float(_int_field(effect, "diceNum", "dice_num"))


def _zone_payload_damage_elem(ref_spell: int, grade: int,
                                level_resolver: Any) -> Tuple[float, int]:
    """`(dominant-element EV, element index)` of one trap/glyph
    payload: the referenced spell's level at 1-based grade rank
    `grade` (clamped into the list, `diceSide` 0 reads rank 1),
    tier-selected by the client rule, exec-inline expanded, then
    priced by the shared damage port (the element is that pick's
    dominant element, `ELEMENTS` order). No resolver (or an unknown
    ref) prices (0, 0) -- never a guessed die: the Touch NdS rows
    must not feed the min/max port (see the port header below)."""
    if level_resolver is None or not ref_spell:
        return 0.0, 0
    levels = _resolver_levels(level_resolver, int(ref_spell))
    if not levels:
        return 0.0, 0
    rank = min(max(int(grade or 1), 1), len(levels))
    selected, _flag = _select_tier_effects(levels[rank - 1], False)
    expanded, _skipped = resolve_executed_effects(
        selected, level_resolver, parent_spell_id=int(ref_spell),
        parent_level_id=levels[rank - 1].get("level_id")
        if levels[rank - 1].get("level_id") is not None
        else levels[rank - 1].get("id"))
    priced = _price_damage_rows(_damage_rows({"effects": expanded}))
    return priced[0], int(priced[1])


def _zone_payload_damage(ref_spell: int, grade: int, level_resolver: Any) -> float:
    """Dominant-element EV of one trap/glyph payload (see
    `_zone_payload_damage_elem`, which also carries its element)."""
    return _zone_payload_damage_elem(ref_spell, grade, level_resolver)[0]


def telezone_columns_for_effects(effects,
                                 level_resolver: Any = None) -> Dict[str, float]:
    """Teleport/swap/carry/throw/zone amounts one cast carries (normal
    effects, either key convention). See the TELEZONE block above for
    the code tables. One scalar teleport slot and one scalar zone slot
    (last row wins for kind/ref/radius/min/width/spell, the state/lock
    precedent); `zone_damage` and the signed `bomb_count` SUM over
    their rows. `zone_min_size`/`zone_width`/`zone_min_width`/
    `zone_los` carry the rest of the `parseZone` grammar verbatim
    (widths default 1/0 off `R` rows, script.js:48523; `zone_los` is
    the arity-5/`R`-token LOS flag, JS `Boolean(token)`)."""
    out: Dict[str, float] = {
        "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
        "carry": 0.0, "throw": 0.0, "zone_kind": 0.0, "zone_radius": 0.0,
        "zone_shape": 0.0, "zone_min_size": 0.0, "zone_width": 0.0,
        "zone_min_width": 0.0, "zone_los": 0.0,
        "zone_damage": 0.0, "zone_spell": 0.0, "bomb_count": 0.0,
        "aura": 0.0, "zone_endturn": 0.0, "zone_duration": 0.0,
        "zone_elem": 0.0}
    _zone_elem_best = -1.0
    for effect in effects or []:
        if not isinstance(effect, dict):
            continue
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        if eid in TELEPORT_KIND_BY_EFFECT:
            out["teleport_kind"] = TELEPORT_KIND_BY_EFFECT[eid]
            out["teleport_ref"] = _teleport_ref_of(effect, eid)
        elif eid == SWAP_EFFECT:
            out["swap"] = 1.0
        elif eid == CARRY_EFFECT:
            out["carry"] = 1.0
        elif eid == THROW_EFFECT:
            out["throw"] = 1.0
        elif eid in ZONE_KIND_BY_EFFECT:
            out["zone_kind"] = ZONE_KIND_BY_EFFECT[eid]
            out["zone_radius"] = zone_radius_of(effect)
            out["zone_shape"] = zone_shape_of(effect)
            out["zone_min_size"] = zone_min_size_of(effect)
            _parsed_zone = parse_zone(_zone_string(effect).strip())
            out["zone_width"] = float(_parsed_zone["width"])
            out["zone_min_width"] = float(_parsed_zone["min_width"])
            out["zone_los"] = 1.0 if _parsed_zone["los"] else 0.0
            # Winning-row timing columns: 402 alone is the ENDTURN
            # family (401/1091 price 0.0), and duration is this row's
            # own `duration` verbatim -- -1 permanent survives, unlike
            # the mechanic-max `duration` in `mechanic_columns`.
            out["zone_endturn"] = 1.0 if eid == 402 else 0.0
            out["zone_duration"] = float(_int_field(effect, "duration"))
            ref = _int_field(effect, "diceNum", "dice_num")
            out["zone_spell"] = float(ref) if eid in ZONE_SPAWN_EFFECTS \
                else 0.0
            if eid in ZONE_SPAWN_EFFECTS:
                grade = _int_field(effect, "diceSide", "dice_side")
                _row_dmg, _row_elem = _zone_payload_damage_elem(
                    ref, grade, level_resolver)
                out["zone_damage"] += _row_dmg
                if _row_dmg >= _zone_elem_best:
                    _zone_elem_best = _row_dmg
                    out["zone_elem"] = float(_row_elem)
            else:
                _zone_elem_best = -1.0
                out["zone_elem"] = 0.0
            if eid in (BOMB_ADD_EFFECT, BOMB_REMOVE_EFFECT):
                amount = _shield_base_roll(effect)
                out["bomb_count"] += amount if eid == BOMB_ADD_EFFECT \
                    else -amount
        elif eid in AURA_EFFECTS:
            out["aura"] = 1.0
    return out


def buff_columns_for_effects(effects, caster_level=None,
                             caster_max_hp=None,
                             range_can_boost: Optional[bool] = None
                             ) -> Dict[str, Any]:
    """Buff amounts one cast grants, per heuristic column (normal effects).

    Returns `buff_ap`/`buff_mp`/`buff_power`/`buff_range` scalars,
    `buff_resist` a 5-vector in ELEMENTS order, `buff_duration` the armed
    rounds for the buff/range pools (env `spell_buff_duration`), and
    `buff_shield` from `shield_points_for_effects` (1040 flat / 1039 %HP /
    2849 %level; a % family without its caster input prices 0, never a
    guessed unit). `buff_duration` is the last *priced* buff row's own
    `duration` verbatim (-1 permanent included, mirroring
    `state_duration` / `erosion_duration`): sentinel (amount 0) and
    range-gated rows price nothing and do not win; a spell pricing no
    buff row keeps 0.0, which the env reads as "fall back to
    `spell_duration`".
    Multiple rows of a family sum, like shield. Unknown/negative families
    price 0 (see the set notes above). `range_can_boost=False` (explicit
    only; absent prices as before) gates the range family to 0, mirroring
    `range_columns_for_effects`' caster-delta gate.

    Pricing: every priced family above is `forceMinMax` in `class_Effects`,
    so `diceNum`/`diceSide` (raw) resp. `dice_num`/`dice_side` (jsonl) are
    roll MIN/MAX and the EV is `_shield_base_roll`'s `value + (lo+hi)/2`
    (`hi == lo` when the side is 0; sentinel rows `lo >= 10000` or
    `hi >= 100000` price 0) -- the client buff variant
    (`getBuffMinMaxDamageFromRawEffect`, script.js:66203-66220), which
    adds `value` to both bounds. `roll_expectation` is the sibling
    *damage* reading (script.js:66221-66234, no `value` add) and does
    not price these rows -- most shipped buffs are fixed amounts with
    side 0, where a damage-style fallback would price the common case
    at 0 (e.g. 111 dice 1/0 is +1 AP, spell 261 level 1301).
    """
    out: Dict[str, Any] = {
        "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_range": 0.0,
        "buff_resist": [0.0] * 5,
        "buff_duration": 0.0,
        "buff_shield": shield_points_for_effects(
            effects, caster_level, caster_max_hp),
    }
    for effect in effects or []:
        eid = effect.get("effectId")
        if eid is None:
            eid = effect.get("effect_id")
        eid = int(eid or -1)
        if eid in BUFF_RESIST_ELEMENT:
            slot = BUFF_RESIST_ELEMENT[eid]
        elif eid == BUFF_RESIST_ALL_EFFECT:
            slot = -1
        elif eid in BUFF_AP_EFFECTS or eid in BUFF_MP_EFFECTS \
                or eid in BUFF_RANGE_EFFECTS or eid in BUFF_POWER_EFFECTS:
            slot = -2
        else:
            continue
        amount = _shield_base_roll(effect)
        if amount <= 0:
            continue
        # A range row gated off prices no pool, so its duration must not
        # win the armed-rounds slot either (the branch below re-checks).
        if eid in BUFF_RANGE_EFFECTS and range_can_boost is False:
            continue
        out["buff_duration"] = float(int(effect.get("duration") or 0))
        if slot >= 0:
            out["buff_resist"][slot] += amount
        elif slot == -1:
            for i in range(5):
                out["buff_resist"][i] += amount
        elif eid in BUFF_AP_EFFECTS:
            out["buff_ap"] += amount
        elif eid in BUFF_MP_EFFECTS:
            out["buff_mp"] += amount
        elif eid in BUFF_RANGE_EFFECTS:
            # The range gate (see `range_columns_for_effects`): buff_range
            # is the positive half of the same caster delta, so an explicit
            # False level prices both at 0 rather than dead-signalling one
            # through the heuristic while pricing the other into the
            # physics table. Absent/True keeps the pre-existing price.
            if range_can_boost is False:
                continue
            out["buff_range"] += amount
        else:
            out["buff_power"] += amount
    return out


MASK_CODES = 32          # opaque target-mask categories, hashed into this many buckets


def mask_code(target_mask: Any) -> int:
    return zlib.crc32(str(target_mask or "").encode()) % MASK_CODES if target_mask else -1


# --- Kill-mask decode (w49-killgate) ---------------------------------------
# Effect 141 ("kill the target") is gated in the client by `target_mask`
# (`verifySpellEffectMask`, script.js:66354-66478): a category token must
# admit the target (opposing monster `AM`, opposing summon `AIJ`, opposing
# player `AHL`, allies `a...`, self `caC` -- :66382 regex filter, no match
# -> false at :66388), then every detailed token must hold: `F<n>` creature
# id (`:66435-36`, multiple F tokens OR together into `I.F`), `P` summoner
# relation (`:66448-49`), `v<n>`/`V<n>` HP% (`:66451-55`). The mask used to
# reach pricing only as the opaque `mask_code` hash above, so every 141
# priced an unconditional enemy kill (killsus REPORT.md sections 1/4). The
# helpers below decode exactly the tokens the env kill gate and the kit
# pins need; `v`/`V` HP% tokens are deliberately not decoded here (5
# shipped kill rows carry them, none in a player book -- REPORT.md
# section 3 -- and the env has no HP%-kill pricing channel today).
KILL_CREATURE_SLOTS = 8       # env `spell_kill_creatures` trailing width (max shipped F count is 6)
_KILL_ENEMY_TOKENS = frozenset({"A", "M"})   # opposing-actor category tokens: A (any foe), M (enemy monster)


def kill_mask_tokens(target_mask: Any) -> Tuple[str, ...]:
    """Comma-split mask tokens with the client's `#` (all-states) marker and
    per-token `*` (caster-side) prefix stripped (script.js:66374, :66409)."""
    return tuple(tok.strip().lstrip("*")
                 for tok in str(target_mask or "").replace("#", "").split(",")
                 if tok.strip())


def _mask_token_alpha(token: str) -> str:
    alpha = ""
    for ch in token:
        if ch.isalpha():
            alpha += ch
        else:
            break
    return alpha


def kill_mask_creature_ids(target_mask: Any) -> Tuple[int, ...]:
    """`F<n>` creature ids in mask order (script.js `F` case: OR over tokens)."""
    out = []
    for tok in kill_mask_tokens(target_mask):
        if _mask_token_alpha(tok) == "F":
            digits = tok[1:]
            if digits.isdigit():
                out.append(int(digits))
    return tuple(out)


def kill_mask_permits_enemy(target_mask: Any) -> bool:
    """True when a category token admits an opposing actor: `A` (any foe) or
    `M` (enemy monster, script.js:66382 "AM" verbatim). Lowercase `a`/`m`
    are the ally-side twins and never permit. A token like `AM` does not
    count -- the client regex `^[AM][0-9]*$` rejects it as a category too."""
    return any(_mask_token_alpha(tok) in _KILL_ENEMY_TOKENS
               for tok in kill_mask_tokens(target_mask))


def kill_mask_has_summoner(target_mask: Any) -> bool:
    """True when a `P` token requires the summoner relation (script.js:66448:
    target is self, own summon, or summon-of-summon of the caster)."""
    return any(_mask_token_alpha(tok) == "P"
               for tok in kill_mask_tokens(target_mask))


def effect_prices_kill(effect: Dict[str, Any], classified_kill: bool,
                       mask: Any = None, *, require_enemy: bool = False) -> bool:
    """Whether one effect row already classified as a kill (effect 141, by
    id or by vocabulary kind) prices the env's `kill`/`spell_kill` column.
    The single mask/delay-aware predicate shared by both pricers
    (`mechanic_columns`, `live_adapter.mechanic_columns_jsonl`), the
    player-kit kill pin and the enemy-kit condition retention:

    * Pricing AND pin/retention eligibility (`require_enemy=True`, the
      mode every caller now uses -- w49-killgate addendum, Design Z per
      the killsus fix direction): the mask must permit an ENEMY actor
      (`kill_mask_permits_enemy` -- `A`/`M` category token; `v`/`V` HP%
      riders on such a token, e.g. `A,V99`, still count, documented
      residual). Summon-replace kills (`a`/`P`/`F`-own, e.g. foggernaut
      3212 `a,F3287`) price `spell_kill=0`: in the env their only legal
      target is the caster's own summon pool, never an opposing actor
      (the client category gate rejects opposing targets before `F`/`P`
      are even evaluated), so a retained 1.0 would only feed the policy
      observation and the heuristic credit a kill that can never fire.
      Rider rows (792/1160-inlined, stamped `EXEC_RIDER_TAG` by
      expansion) additionally need `delay == 0` -- Sram Double's executed
      7629 row (141, mask `a`, delay 3, the double's own death frame)
      must not price a cast-time kill on the parent target
      (w49-killpricefix). An empty/unknown mask keeps the legacy direct
      permit (synthetic rows ship mask-less; riders still need an
      explicit enemy token under the rule above). The env kill gate
      (`env._kill_fires`) remains as the per-target defence for priced
      rows whose mask restricts further (`A,F<id>`, any `P` token).
    * `require_enemy=False` keeps the pre-gate direct-row permit for
      callers that only ask "is this classified a kill at all".

    `mask` is the fallback mask when the row itself carries none (either
    key convention reads: `target_mask` jsonl / `targetMask` raw; callers
    pass the spell/level row's `masks` field -- traced: jsonl levels carry
    the mask per effect, so the fallback only fires on synthetic rows)."""
    if not classified_kill or not isinstance(effect, dict):
        return False
    raw = (effect.get("target_mask") or effect.get("targetMask")
           or mask or "")
    if effect.get(EXEC_RIDER_TAG):
        if _int_field(effect, "delay"):
            return False
        return kill_mask_permits_enemy(raw)
    if require_enemy and str(raw).strip():
        return kill_mask_permits_enemy(raw)
    return True


def kill_mask_columns(effects: Any, is_priced_kill: Any) -> Dict[str, Any]:
    """Env kill-gate columns off the PRICED kill rows of one level:
    `kill_creatures` (the `F<n>` union in first-seen order, capped at
    `KILL_CREATURE_SLOTS` -- shipped max is 6), `kill_enemy` (any priced
    row's mask permits an enemy actor) and `kill_summoner` (any priced
    row carries `P`). `is_priced_kill(effect)` is the caller's classifier
    ANDed with `effect_prices_kill`, so a delayed/self-frame rider 141
    contributes nothing (its unpriced kill must not gate the direct row).
    A priced row with an empty mask sets `kill_enemy` (unknown mask =
    legacy permit, the pricer precedent above)."""
    creatures: List[int] = []
    enemy = 0.0
    summoner = 0.0
    for e in effects or []:
        if not isinstance(e, dict) or not is_priced_kill(e):
            continue
        raw = e.get("target_mask") or e.get("targetMask") or ""
        if not str(raw).strip():
            enemy = 1.0
            continue
        for cid in kill_mask_creature_ids(raw):
            if cid not in creatures and len(creatures) < KILL_CREATURE_SLOTS:
                creatures.append(cid)
        if kill_mask_permits_enemy(raw):
            enemy = 1.0
        if kill_mask_has_summoner(raw):
            summoner = 1.0
    return {"kill_creatures": creatures, "kill_enemy": enemy,
            "kill_summoner": summoner}


def encode_level(level: Dict[str, Any], vocab: MechanicVocabulary,
                elements: Tuple[str, ...] = ("neutral", "earth", "fire", "water",
                                             "air"),
                level_resolver: Any = None,
                caster_level: Optional[float] = None,
                caster_max_hp: Optional[float] = None) -> Dict[str, Any]:
    """The full typed record of one spell level, before any policy decision is made about it.

    With `level_resolver`, execute-spell riders are inlined first
    (see `resolve_executed_effects`); without one the record is the parent
    level alone, bit-identical to before the channel existed. The
    1017-inverted subtree is excluded from this record (its kinds/damage
    land on the caster; live self tables price them, and the feature
    width has no channel for them this wave).
    """
    kinds = [0.0] * len(KINDS)
    stat = [0.0] * 2                     # [+ on that characteristic, - on it]
    stat_chars = [0] * 2
    damage = heal = 0.0
    per_element = [0.0] * len(elements)
    duration = 0
    delayed = 0
    summoned: List[int] = []
    masks = []
    expanded = _expanded_effects(level, level_resolver)
    buff = buff_columns_for_effects(expanded, caster_level, caster_max_hp)
    for effect in expanded:
        # Either key convention (raw `effectId`/`diceNum` or jsonl
        # `effect_id`/`dice_num`): the amount is `roll_expectation`'s
        # literal client damage reading in both (see its header).
        eid = _int_field(effect, "effectId", "effect_id", default=-1)
        kind = vocab[eid]
        amount, is_dice = roll_expectation(effect)
        duration_raw = _int_field(effect, "duration")
        has_duration = duration_raw != 0
        if kind == "damage":
            damage += amount
            element = ELEMENT_DAMAGE.get(eid) or STEAL_ELEMENTS.get(eid)
            if element:
                per_element[elements.index(element)] += amount
        elif kind == "heal":
            heal += amount
        elif kind == "summon":
            summoned.append(_int_field(effect, "diceNum", "dice_num"))
        elif kind in ("stat_up", "stat_down"):
            slot = 0 if kind == "stat_up" else 1
            stat[slot] += amount
            stat_chars[slot] = vocab.characteristic.get(eid, 0)
        kinds[KIND_INDEX[kind]] += 1.0
        if has_duration:
            duration = max(duration, duration_raw)
        if _int_field(effect, "delay"):
            delayed += 1
        masks.append(mask_code(effect.get("targetMask")
                               or effect.get("target_mask")))

    dominant = max(range(len(elements)), key=lambda i: per_element[i]) if damage > 0 else 0
    # TB/TE tick and state identity, extracted from the raw effects with the
    # live-adapter partition/state semantics (see `triggered_state_columns`).
    # Carried on the record so `columns_from_record` can emit the tick/state
    # columns without re-walking effects; `damage`/`duration` keep their
    # existing meanings here (literal min/max EV per row, mechanic-max),
    # and the tick's own armed duration travels separately as
    # `triggered_duration`.
    _split, _tick_state = _triggered_state_and_partition(level, level_resolver)
    _tick = (_split[1] or _split[2]) if _split else None
    return {
        **_tick_state,
        "triggered_duration": float(_tick[2]) if _tick else 0.0,
        "ap": float(_int_field(level, "apCost", "ap_cost")),
        "rmin": float(_int_field(level, "minRange", "min_range")),
        "rmax": float(_int_field(level, "range", "max_range")),
        "damage": damage,
        "heal": heal,
        # Shield points on the recipient side (kind `other`, amount explicit):
        # flat rows price without ctx, %level/%HP rows need the caster inputs.
        "shield_points": shield_points_for_effects(
            level.get("effects") or [], caster_level, caster_max_hp),
        # Erosion bonus off the expanded normal list (776; see
        # `erosion_columns_for_effects`): percent points + the row's
        # own duration, carried for `columns_from_record` to emit.
        **erosion_columns_for_effects(expanded),
        # Eroded-HP damage (1092-1096) + shield splash (2850/2851) off
        # the same expanded list (see `eroded_columns_for_effects` /
        # `splash_columns_for_effects`); exec-carried rows lump onto
        # the parent (the range/buff attribution residual).
        **eroded_columns_for_effects(expanded),
        **splash_columns_for_effects(expanded),
        # Parry deltas off the expanded normal list (160-163; see
        # `parry_columns_for_effects`): signed AP/MP parry, the row's
        # own duration, and the damage-readiness element mask.
        **parry_columns_for_effects(expanded),
        # Damage multipliers off the expanded normal list (2800s/1171-72;
        # see `multiplier_columns_for_effects`): signed dealt/received stat
        # deltas per channel + each side's armed rounds, kind `other` so no
        # damage roll is priced for them above.
        **multiplier_columns_for_effects(expanded),
        # Invisibility armed rounds off the expanded normal list (150;
        # see `invis_columns_for_effects`): last priced row verbatim.
        **invis_columns_for_effects(expanded),
        # Heuristic buff columns (see `buff_columns_for_effects`): positive
        # grants only, priced off the expanded normal list like the kinds
        # above; `buff_shield` reuses the shield_points pricing on that list.
        "buff_ap": buff["buff_ap"], "buff_mp": buff["buff_mp"],
        "buff_power": buff["buff_power"], "buff_range": buff["buff_range"],
        "buff_resist": list(buff["buff_resist"]),
        "buff_duration": buff.get("buff_duration", 0.0),
        "buff_shield": buff["buff_shield"],
        "element": dominant,
        "per_element": per_element,
        "kinds": kinds,
        "kind_total": sum(kinds),
        "stat": stat,
        "stat_characteristic": stat_chars,
        "duration": duration,
        "delayed": delayed,
        "summon_ids": summoned,
        "mask_codes": masks,
        "casts_per_turn": int(level.get("maxCastPerTurn") or 0),
        "casts_per_target": int(level.get("maxCastPerTarget") or 0),
        "casts_per_fight": int(level.get("maxCastPerFight") or 0),
        "initial_cooldown": int(level.get("initialCooldown") or 0),
        "stack": int(level.get("maxStack") or 0),
        "cooldown": int(level.get("globalCooldown") or 0) or int(level.get("minCastInterval") or 0),
        "los": bool(_int_field(level, "castTestLos", "cast_test_los",
                               "need_los", "needLos")),
        "line": bool(_int_field(level, "castInLine", "cast_in_line")),
        "diagonal": bool(_int_field(level, "castInDiagonal",
                                    "cast_in_diagonal")),
        "needs_free_cell": bool(_int_field(level, "needFreeCell",
                                           "need_free_cell",
                                           "needs_free_cell")),
        "needs_taken_cell": bool(_int_field(level, "needTakenCell",
                                            "need_taken_cell",
                                            "needs_taken_cell")),
        "critical": float(_int_field(level, "criticalHitProbability",
                                     "crit_probability",
                                     "critical_hit_probability")),
        "failure": float(level.get("criticalFailureProbability") or 0),
        "states_required": list(level.get("statesRequired") or []),
        "states_forbidden": list(level.get("statesForbidden") or []),
    }


# --------------------------------------------------------------------------- features
# The network's spell token. Every number here is a fact about the spell, not a verdict about
# whether it is worth casting: `damage` used to be the only magnitude the model saw, which made a
# dispel and a debuff indistinguishable from a pass.
FEATURE_WIDTH = (
    5                                   # ap, rmin, rmax, log damage, log heal
    + 5                                 # element one-hot
    + len(KINDS)                        # what the cast puts on the board
    + 2 + 2                             # stat magnitudes and their characteristic ids
    + 7                                 # duration, delay, cast caps, stack, cooldown
    + 5                                 # los, line, diagonal, free cell, taken cell
    + 2                                 # crit chance, failure chance
    + MASK_CODES + 1                    # target mask bucket one-hot (+ "no mask" slot)
)


def feature_row(rec: Dict[str, Any], max_dist: float = 12.0) -> List[float]:
    import math
    out: List[float] = []
    out += [rec["ap"] / 12.0, rec["rmin"] / max_dist, rec["rmax"] / max_dist,
            math.log1p(max(rec["damage"], 0.0)) / math.log(301.0),
            math.log1p(max(rec["heal"], 0.0)) / math.log(301.0)]
    element = [0.0] * 5
    element[int(rec["element"]) % 5] = 1.0
    out += element
    out += [min(1.0, k / 4.0) for k in rec["kinds"]]
    out += [rec["stat"][0] / 50.0, -rec["stat"][1] / 50.0,
            rec["stat_characteristic"][0] / 128.0, rec["stat_characteristic"][1] / 128.0]
    out += [rec["duration"] / 6.0, float(rec["delayed"]) / 2.0,
            rec["casts_per_turn"] / 4.0, rec["casts_per_target"] / 2.0,
            rec["casts_per_fight"] / 2.0, rec["stack"] / 3.0, rec["cooldown"] / 6.0]
    out += [float(rec["los"]), float(rec["line"]), float(rec["diagonal"]),
            float(rec["needs_free_cell"]), float(rec["needs_taken_cell"])]
    out += [rec["critical"] / 100.0, rec["failure"] / 100.0]
    mask = [0.0] * (MASK_CODES + 1)
    for code in rec["mask_codes"]:
        mask[MASK_CODES if code < 0 else code] = 1.0
    out += mask
    return out


def modelled(rec: Dict[str, Any]) -> bool:
    return any(v > 0 for k, v in zip(KINDS, rec["kinds"]) if k in MODELLED)


def unmodelled(rec: Dict[str, Any]) -> List[str]:
    return [k for k, v in zip(KINDS, rec["kinds"]) if v > 0 and k not in MODELLED]


_OFFICIAL_KIND = (
    (re.compile(r"damage\)", re.I), "damage"),
    # "Steals" is not one mechanic. The client writes "Steals 2 AP" and "Steals 10 Intelligence"
    # with the same verb, and the environment treats them differently: one removes action points
    # for a round, the other moves a characteristic. Keyed off the noun the sentence steals *of*.
    (re.compile(r"steals?[^\(]*?\b(action points?|ap)\b", re.I), "ap_loss"),
    (re.compile(r"steals?[^\(]*?\b(movement points?|mp|pm)\b", re.I), "mp_loss"),
    (re.compile(r"heal|life points", re.I), "heal"),
    (re.compile(r"summon|invoke", re.I), "summon"),
    (re.compile(r"pushes? (back|away)|repel", re.I), "push"),
    (re.compile(r"\bpull|draw|attract", re.I), "pull"),
    (re.compile(r"teleport", re.I), "teleport"),
    # "state deactivated" is the 952 notification above, not an add -- the
    # generic state wording below must not re-type it on the official path.
    (re.compile(r"deactivated", re.I), "other"),
    (re.compile(r"state|curse|bless", re.I), "state_add"),
    (re.compile(r"removes? (all|the)", re.I), "cleanse"),
    (re.compile(r"steals?", re.I), "stat_down"),
    (re.compile(r"action points?", re.I), "ap_gain"),
    (re.compile(r"movement points?", re.I), "mp_gain"),
)
_TURNS = re.compile(r"\((\d+) ?turns?\)", re.I)
# Effect-776 prose ("15% Erosion (2 turns)"): percent points before the
# noun, turns in the shared `_TURNS` tail. Recovery rows ("Recover 5%
# eroded health", effects 3001/3003) say "eroded", not "Erosion", so the
# noun form keeps them out.
_EROSION_TEXT = re.compile(r"(\d+)%\s*Erosion\b", re.I)
# The number a sentence pays with: "Steals 2 AP", "Pushback 4 cells". The "(3 turns)" tail is
# duration, not magnitude, so it is removed before the first digit is taken.
_AMOUNT = re.compile(r"(\d+)")


def encode_official(spell: Dict[str, Any]) -> Dict[str, Any]:
    """The same typed record, built from the encyclopedia's own wording.

    The client's monster tables give effect ids; the class-spell database gives sentences and a
    normalised characteristics block, nested under `levels` -- one entry per spell level, of which
    the first is what the game casts. Both describe the same cast, and the network must not care
    which source a spell came from, so this returns the identical dict shape, with duration read
    out of the "(3 turns)" the encyclopedia writes into the effect text.

    A record that yields no cost, no range and no effect is refused rather than encoded as zeros:
    the first version of this function read the top-level spell record, where none of those fields
    live, and silently produced a zero feature row for all 330 player spells.
    """
    levels = spell.get("levels")
    if isinstance(levels, list) and levels:
        spell = levels[0]
    kinds = [0.0] * len(KINDS)
    amounts = [0.0] * len(KINDS)
    per_element = [0.0] * len(ELEMENT_INDEX_LIST)
    damage = heal = 0.0
    duration = 0
    erosion_pct = 0.0
    erosion_duration = 0.0
    for group in ("normal_effects",):
        # One record describes one cast. The encyclopedia's `critical_effects` line is the same
        # cast on a crit, with its own numbers ("13 to 15" against "10 to 12", "Steals 20
        # Intelligence" against 10), and all 1,122 levels that have one word it differently. Adding
        # the two lines made a pushback of 1 cell read as 2 and doubled the damage of every crit
        # spell -- while the corpus reads normal-only, so the two encoders of the same spell
        # disagreed by exactly that factor.
        for effect in (spell.get(group) or []):
            text = (effect.get("text") or "").strip()
            roll = effect.get("damage") or {}
            amount = 0.0
            if roll:
                lo, hi = float(roll.get("min_roll") or 0), float(roll.get("max_roll") or 0)
                amount = (lo + hi) / 2.0
                element = str(roll.get("element") or "NEUTRAL").lower()
                if element in ELEMENTS:
                    per_element[ELEMENTS.index(element)] += amount
                    damage += amount
                    kinds[KIND_INDEX["damage"]] += 1.0
            turns = _TURNS.search(text)
            if turns:
                duration = max(duration, int(turns.group(1)))
            # Effect-776 prose line: percent points sum across lines
            # (the effect-row rule in `erosion_columns_for_effects`),
            # the line's own "(N turns)" is the armed duration (last
            # priced line wins, like `state_duration`).
            erosion_line = _EROSION_TEXT.search(text)
            if erosion_line:
                erosion_pct += float(erosion_line.group(1))
                erosion_duration = float(int(turns.group(1))) if turns else 0.0
            if not roll:
                for pattern, kind in _OFFICIAL_KIND:
                    if pattern.search(text):
                        kinds[KIND_INDEX[kind]] += 1.0
                        body = _TURNS.sub(" ", text)
                        digits = _AMOUNT.search(body)
                        amounts[KIND_INDEX[kind]] += float(digits.group(1)) if digits else 1.0
                        if kind == "heal":
                            heal += (float(digits.group(1)) if digits else 0.0)
                        break
    # A spell with lines in several elements hits with one of them per cast, chosen by the
    # character's build -- 24 Sram and Ecaflip levels publish three equal rolls. Summing them
    # priced a 4-7 Air/Earth/Fire spell as 21 damage, three times what the same spell costs in
    # the corpus generator, which takes its strongest element.
    damage = max(per_element) if per_element else 0.0
    dominant = max(range(len(per_element)), key=lambda i: per_element[i]) if damage > 0 else 0
    chars = spell.get("raw_characteristics") or {}

    def _yes(key: str) -> float:
        return 1.0 if str(chars.get(key, "")).lower().startswith("y") else 0.0

    # The encyclopedia prose carries no TB/TE timing and no state ids, so the
    # tick/state columns are honest zeros here (`columns_from_record` below
    # still emits the keys); only effect-row records (`encode_level`) can
    # fill them from the client's `triggers`/`value` fields.
    rec = {"triggered_start_of_turn": 0.0, "triggered_end_of_turn": 0.0,
           "state_add": 0.0, "state_remove": 0.0, "state_duration": 0.0,
           "triggered_duration": 0.0,
           "ap": float(spell.get("ap_cost") or spell.get("actionPoints") or 0),
           "rmin": float(spell.get("min_range") or 0),
           "rmax": float(spell.get("max_range") or 0),
           "damage": damage, "heal": heal, "shield_points": 0.0,
           # Erosion bonus off the prose lines above (776; 0 where no
           # line says "N% Erosion").
           "erosion_pct": erosion_pct, "erosion_duration": erosion_duration,
            # Parry prose ("-10 AP Parry") prices nothing here: the
            # encyclopedia sentences carry no `triggers` readiness field,
            # so an official-prose parry would price mask 0 (instant)
            # anyway -- honest zeros, never a guessed readiness.
            "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
            "parry_trigger_mask": 0.0,
           # No buff amounts price from prose: explicit 0 (= the env's
           # spell_duration fallback at the arm site), never a guess.
           "buff_duration": 0.0,
           # Invisibility likewise prices nothing from prose (the
           # buff_duration rule): explicit 0.0 = the slot applies no
           # invisibility in the env's column route.
           "invis_duration": 0.0,
           "element": dominant,
           "per_element": per_element, "kinds": kinds, "kind_total": sum(kinds),
           "amounts": amounts,
           "stat": [0.0, 0.0], "stat_characteristic": [0, 0], "duration": duration,
           "delayed": 0, "summon_ids": [], "mask_codes": [],
           "casts_per_turn": int(spell.get("max_cast_per_turn") or 0),
           "casts_per_target": 0, "casts_per_fight": 0, "stack": 0, "cooldown": 0,
           "los": bool(_yes("Line of sight")), "line": bool(_yes("Cast in a straight line only")),
           "diagonal": False, "needs_free_cell": False, "needs_taken_cell": False,
           "critical": 0.0, "failure": 0.0, "states_required": [], "states_forbidden": []}
    if not (rec["ap"] or rec["rmax"] or rec["kind_total"] or damage or heal):
        raise ValueError("this encyclopedia spell exposes no cost, no range and no recognised "
                         "effect -- the fields are being read from the wrong level of the record, "
                         "and encoding it as zeros would put a fake spell on the board")
    return rec


# `observe` and the corpus keep elements as an index; `encode_official` needs the same tuple.
ELEMENTS = ("neutral", "earth", "fire", "water", "air")
ELEMENT_INDEX_LIST = ELEMENTS

# ------------------------------------------------------------------- triggered/state
# Canonical semantics: `combat.encounter.live_adapter._partition_damage` /
# `_triggered_damage` (TB/TE partition, per-element tier-max then dominant,
# tick armed at its own partition's uniform duration, fallbacks lumped) and
# the state handling in `live_adapter.mechanic_columns_jsonl` /
# `_apply_state_columns` (950 `value` = state id added with its own duration
# verbatim, -1 included, last row wins; 951 `value` = state id removed; 952
# carries neither). This is a deliberate *duplicate*, not an import: the live
# helpers read graph snake_case rows (`effect_id`/`dice_num`/`dice_side` =
# roll min/max) through `live_adapter.EFFECT_ELEMENT`, while the Touch corpus
# rows are raw spelllevels (`effectId`/`diceNum`/`diceSide`, same numerals --
# the client's `getMinMaxDamageFromRawEffect` reads them min/max too), and
# `live_adapter` is outside this change's write-set. The cross-path tests in
# `test_mechanics_vocab` pin the two implementations to the same values on
# the shipped vectors; if they ever drift, that test is where it shows.
# Pricing note: partition prices use the live min/max expectation
# `(lo + hi) / 2` with `hi = diceSide or lo` (a fixed roll), exactly like
# `live_adapter.expected_damage` AND `roll_expectation` -- one literal
# client damage reading (script.js:66221-66234) now shared by
# `encode_level` and the partition. (`touch_source`'s own instant loop
# keeps its legacy NdS `_expected` outside mechanics; untouched here.)
STATE_ADD_EFFECTS = frozenset({950})
STATE_REMOVE_EFFECTS = frozenset({951})
TRIGGERED_STATE_KEYS = ("triggered_start_of_turn", "triggered_end_of_turn",
                        "state_add", "state_remove", "state_duration")
DAMAGE_ELEMENT_INDEX = {eid: ELEMENTS.index(name) for eid, name in
                        {**ELEMENT_DAMAGE, **STEAL_ELEMENTS}.items()}


def _effect_row(effect: Dict[str, Any]) -> Tuple[int, int, int, float, int, str]:
    """(effect_id, lo, hi, value, duration, triggers) for either key convention."""
    def _int(*keys: str) -> int:
        for key in keys:
            if effect.get(key) is not None:
                return int(effect.get(key) or 0)
        return 0

    eid = _int("effectId", "effect_id") or -1
    lo = _int("diceNum", "dice_num")
    hi = _int("diceSide", "dice_side") or lo
    return (eid, lo, hi, float(effect.get("value") or 0.0),
            _int("duration"), str(effect.get("triggers") or ""))


def _damage_rows(level: Dict[str, Any]) -> List[Tuple[int, int, int, float, int, str]]:
    """Damage-classified effects, mirroring `live_adapter._damage_effects`:
    a roll in EFFECT_ELEMENT (96-100 plus steals 82/91-95) that is not a
    sentinel/mechanic row (`lo >= 10000 or hi >= 100000`)."""
    picked = []
    for effect in (level.get("effects") or []):
        row = _effect_row(effect)
        _eid, lo, hi = row[0], row[1], row[2]
        if lo >= 10000 or hi >= 100000:
            continue
        if row[0] not in DAMAGE_ELEMENT_INDEX or not (lo or hi):
            continue
        picked.append(row)
    return picked


def _price_damage_rows(rows: List[Tuple[int, int, int, float, int, str]]
                       ) -> Tuple[float, int, float, float]:
    """`(damage, element_idx, dmg_min, dmg_max)`: strongest tier per element,
    then dominant element -- `live_adapter.expected_damage`'s rule, verbatim."""
    by_elem: Dict[int, Tuple[float, float, float]] = {}
    for eid, lo, hi, value, _duration, _triggers in rows:
        avg = (lo + hi) / 2.0 if (lo or hi) else float(value)
        elem = DAMAGE_ELEMENT_INDEX[eid]
        prev = by_elem.get(elem)
        if prev is None or avg > prev[0]:
            by_elem[elem] = (avg, float(lo), float(hi))
    if not by_elem:
        return 0.0, 0, 0.0, 0.0
    elem = max(by_elem, key=lambda e: by_elem[e][0])
    dmg, dmin, dmax = by_elem[elem]
    return dmg, elem, dmin, dmax


def has_triggered_damage(level: Dict[str, Any]) -> bool:
    """Any damage-classified effect (sentinels excluded) triggers TB or TE."""
    return any(row[5] in ("TB", "TE") for row in _damage_rows(level))


def _triggered_state_and_partition(level: Dict[str, Any], level_resolver: Any = None):
    """(partition, tick/state columns) in one effect walk of the partition.

    State columns use the `build_dataset` row-key names (`state_add` /
    `state_remove` / `state_duration`, where live_adapter calls them
    `state_add_id` / `state_remove_id` / `state_add_duration`): 950's
    `value` and its own duration verbatim (-1 included), last row wins;
    951's `value`; 952 nothing. With `level_resolver`, execute-spell
    riders inline first (the partition and the state walk both read the
    expanded list); without one, bit-identical to the parent level alone.
    """
    split = partition_damage(level, level_resolver=level_resolver)
    tb = split[1] if split else None
    te = split[2] if split else None
    out = {"triggered_start_of_turn": float(tb[0]) if tb else 0.0,
           "triggered_end_of_turn": float(te[0]) if te else 0.0,
           "state_add": 0.0, "state_remove": 0.0, "state_duration": 0.0}
    for effect in _expanded_effects(level, level_resolver):
        eid, _lo, _hi, value, duration, _triggers = _effect_row(effect)
        if eid in STATE_ADD_EFFECTS:
            out["state_add"] = float(value)
            out["state_duration"] = float(duration)
        elif eid in STATE_REMOVE_EFFECTS:
            out["state_remove"] = float(value)
    return split, out


def triggered_state_columns(level: Dict[str, Any],
                            level_resolver: Any = None) -> Dict[str, float]:
    """The five TB/TE/state row values for one raw (or graph-shaped) level."""
    return _triggered_state_and_partition(level, level_resolver)[1]


def mechanic_columns(level: Dict[str, Any],
                     vocab: Optional[MechanicVocabulary] = None,
                     level_resolver: Any = None,
                     caster_level: Optional[float] = None,
                     caster_max_hp: Optional[float] = None) -> Dict[str, float]:
    """The five numbers the environment needs to *apply* a mechanic, not just describe it.

    This is the single place that decides which effect ids drain action points, which push, and
    which kill: `combat/encounter/touch_source.py` used to carry its own id map, and two lists of
    ids that can drift apart is how a "summon" ended up priced as a hit. A spell can now reach the
    board with no damage line at all and still change the fight, which is the difference between
    typing a mechanic and simulating it.

    Also carries the TB/TE tick and state-identity columns
    (`triggered_state_columns`): when a tick partition exists the `duration`
    column is the tick partition's own uniform duration, mirroring
    `live_adapter._apply_triggered_split`; fallback levels keep the
    mechanic-max duration above and zero ticks.
    """
    vocab = vocab or MechanicVocabulary({})
    out = {"kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
           "kill_summoner": 0.0, "push": 0.0, "ap_delta": 0.0, "mp_delta": 0.0,
           "duration": 0.0,
           "shield_points": shield_points_for_effects(
               level.get("effects") or [], caster_level, caster_max_hp),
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
           "aura": 0.0, "zone_endturn": 0.0, "zone_duration": 0.0,
           "zone_elem": 0.0, "test_los": 0.0, "cast_in_line": 0.0,
           "cast_in_diagonal": 0.0,
           "erosion_pct": 0.0, "erosion_duration": 0.0,
           "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
            "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
            "parry_trigger_mask": 0.0,
           "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
           "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
           "invis_duration": 0.0}
    expanded = _expanded_effects(level, level_resolver)
    # Range-modifier family (see `range_columns_for_effects`): caster delta
    # gated on this level's explicit rangeCanBeBoosted, per-spell delta /
    # steal / lock toggles ungated. Exec-carried range rows lump onto the
    # parent level (the summon attribution residual).
    _range_boost = range_can_boost_of(level)
    out.update(range_columns_for_effects(expanded, _range_boost))
    # Cast-geometry carriage (grid-align): read off the level's own
    # castTestLos/castInLine/castInDiagonal fields (the same source
    # `encode_level` types into los/line/diagonal), never effect-priced.
    out.update(grid_align_columns_for_level(level))
    # Teleport/swap/carry/throw/zone family (see
    # `telezone_columns_for_effects`): kind/ref/radius/spell priced off
    # the expanded list; trap/glyph payload damage resolves through
    # the same `level_resolver` (absent -- the Touch call passes none
    # -- payload damage prices 0, kind/radius/ref still ride).
    # Exec-carried telezone rows lump onto the parent level (the
    # summon/range attribution residual).
    out.update(telezone_columns_for_effects(expanded, level_resolver))
    # Heuristic buff columns (see `buff_columns_for_effects`): positive AP/
    # MP/range/power/%resist grants off the same expanded list; the shield
    # half reuses `shield_points_for_effects` on that list.
    buff = buff_columns_for_effects(expanded, caster_level, caster_max_hp,
                                    range_can_boost=_range_boost)
    out.update({"buff_ap": buff["buff_ap"], "buff_mp": buff["buff_mp"],
                "buff_power": buff["buff_power"],
                "buff_range": buff["buff_range"],
                "buff_resist": list(buff["buff_resist"]),
                "buff_duration": buff.get("buff_duration", 0.0),
                "buff_shield": buff["buff_shield"]})
    # Erosion bonus (776) off the same expanded list; exec-carried
    # rows lump onto the parent (the range/buff attribution residual).
    out.update(erosion_columns_for_effects(expanded))
    # Eroded-HP damage (1092-1096) + shield splash (2850/2851) off
    # the same expanded list, lumped the same way.
    out.update(eroded_columns_for_effects(expanded))
    out.update(splash_columns_for_effects(expanded))
    # Parry deltas (160-163) off the same expanded list; exec-carried
    # rows lump onto the parent (the same attribution residual).
    out.update(parry_columns_for_effects(expanded))
    # Damage multipliers (2800s/1171-72) off the same expanded list; same
    # exec-lump residual. Kinds are settled `other` in NAMED_KIND, so the
    # kind loop below prices no damage for them.
    out.update(multiplier_columns_for_effects(expanded))
    # Invisibility armed rounds (150) off the same expanded list; the
    # exec-lump residual above applies identically.
    out.update(invis_columns_for_effects(expanded))
    for effect in expanded:
        eid = int(effect.get("effectId") or -1)
        kind = vocab.kind.get(eid) or classify_effect(
            {"id": eid, "descriptionId": "", "category": 0, "bonusType": 0,
             "characteristic": 0})
        # Push/pull/AP/MP amounts keep the value-inclusive literal roll
        # (`_shield_base_roll`: `value + (lo+hi)/2`, sentinel rows 0) --
        # the jsonl twin's `_roll_mean` parity in `live_adapter`. The
        # pure damage reading (`roll_expectation`, no `value` add) is
        # for damage/heal/stat amounts in `encode_level` only.
        amount = _shield_base_roll(effect)
        duration = int(effect.get("duration") or 0)
        if duration:
            out["duration"] = max(out["duration"], float(duration))
        # Timer/dispel/clamp families (client `script.js` handlers):
        # 1075 carries its signed delta in `diceNum` with `diceSide` 0 on every
        # shipped row (436 instances, only -10..-1 and a few +1/+2), so the
        # cut is that fixed number, not a roll; last row wins when a level
        # carries several (spell 49 carries -1 and -2 under different masks --
        # the env has one target, so one scalar, documented residual).
        # 406's `value` is the spell id whose effects are removed (client
        # `dispelSpell`: `e === s.castingSpell.spell.id`). 781 arms roll
        # minimisation, 782 maximisation, for the row's own duration.
        if eid == DURATION_CUT_EFFECT:
            sides = _int_field(effect, "diceSide", "dice_side")
            if sides:
                cut_amount = _shield_base_roll(effect)
            else:
                cut_amount = (float(effect.get("value") or 0)
                              + float(effect.get("diceNum") or 0))
            out["duration_cut"] = cut_amount
        elif eid == DISPEL_SPELL_EFFECT:
            out["dispel_spell"] = float(effect.get("value") or 0)
        elif eid in DISPEL_ALL_EFFECTS:
            out["dispel_all"] = 1.0
        elif eid == UNLUCKY_EFFECT:
            out["roll_clamp"] = -1.0
            out["roll_clamp_duration"] = float(duration)
        elif eid == MAXIMIZE_EFFECT:
            out["roll_clamp"] = 1.0
            out["roll_clamp_duration"] = float(duration)
        elif eid == IMMUNITY_EFFECT:
            out["immunity_spell"] = float(effect.get("diceNum") or 0)
            out["immunity_duration"] = float(duration)
        elif eid == COOLDOWN_ADD_EFFECT:
            out["cooldown_mod_spell"] = float(effect.get("diceNum") or 0)
            out["cooldown_mod"] = float(effect.get("value") or 0)
        elif eid == COOLDOWN_REMOVE_EFFECT:
            out["cooldown_mod_spell"] = float(effect.get("diceNum") or 0)
            out["cooldown_mod"] = -float(effect.get("value") or 0)
        elif eid == COOLDOWN_SET_EFFECT:
            out["cooldown_mod_spell"] = float(effect.get("diceNum") or 0)
            out["cooldown_set"] = float(effect.get("value") or 0)
        if kind == "kill":
            # Mask/delay-aware kill pricing (see `effect_prices_kill`):
            # enemy-permitting masks only -- summon-replace rows
            # (`a,F3287` &c) and self-frame/delayed execute riders
            # (Double 7629) price 0; the env gate still decides
            # per-target on the priced rows (`A,F<id>` &c).
            if effect_prices_kill(effect, True, mask=level.get("masks"),
                                  require_enemy=True):
                out["kill"] = 1.0
        elif kind == "push":
            out["push"] += amount
        elif kind == "pull":
            out["push"] -= amount
        elif kind == "ap_loss":
            out["ap_delta"] -= amount
        elif kind == "ap_gain":
            out["ap_delta"] += amount
        elif kind == "mp_loss":
            out["mp_delta"] -= amount
        elif kind == "mp_gain":
            out["mp_delta"] += amount
    # Env kill-gate columns off the priced kill rows (see
    # `kill_mask_columns`): the `F<n>` creatures / enemy / summoner mask
    # decode the env gate reads per cast. Priced = classified kill AND
    # `effect_prices_kill`, so an unpriced rider contributes nothing.
    def _is_priced_kill(e: Dict[str, Any]) -> bool:
        eid = int(e.get("effectId") or -1)
        kind_e = vocab.kind.get(eid) or classify_effect(
            {"id": eid, "descriptionId": "", "category": 0, "bonusType": 0,
             "characteristic": 0})
        return kind_e == "kill" and effect_prices_kill(
            e, True, require_enemy=True)

    out.update(kill_mask_columns(expanded, _is_priced_kill))
    split, tick_state = _triggered_state_and_partition(level, level_resolver)
    out.update(tick_state)
    tick = (split[1] or split[2]) if split else None
    if tick:
        out["duration"] = float(tick[2])
    return out


def columns_from_record(rec: Dict[str, Any]) -> Dict[str, float]:
    """The environment columns, read off a typed record instead of effect ids.

    `mechanic_columns` walks a monster spell's `effects` list; the class-spell encyclopedia
    describes the same cast in prose, which `encode_official` has already typed into `kinds`.
    Deriving the columns from the record keeps one mapping from semantics to physics: a spell that
    the encoder says drains AP drains AP in the fight, whichever table it came from.

    The TB/TE tick and state columns ride along: explicit `triggered_*` /
    `state_*` values on the record (as `encode_level` stores them) win;
    a level-shaped record carrying `effects` has them computed with the
    live-adapter partition/state semantics; anything else -- official
    prose records included -- reads honest zeros, because neither TB/TE
    timing nor state ids survive that prose. When a tick exists, `duration`
    is the tick partition's own duration (`triggered_duration`, or the
    partition computed from `effects`), exactly as the live row builder
    arms it; fallback records keep their mechanic-max duration.
    """
    k = rec.get("kinds") or []
    a = rec.get("amounts") or []

    def count(name: str) -> float:
        i = KIND_INDEX[name]
        return float(a[i]) if i < len(a) else (float(k[i]) if i < len(k) else 0.0)

    computed: Dict[str, float] = {}
    tick_duration = float(rec.get("triggered_duration") or 0.0) or None
    # Erosion fallback, same shape as the tick/state `computed` read
    # below: an explicit record key wins (`encode_level` /
    # `encode_official` always carry theirs); a level-shaped record
    # carrying raw `effects` but no keys prices 776 off the rows;
    # anything else reads honest 0.
    _erosion_fb = (erosion_columns_for_effects(rec.get("effects") or [])
                   if rec.get("effects") is not None
                   and rec.get("erosion_pct") is None else None)
    # Eroded-HP / shield-splash fallbacks, same shape as the erosion
    # fallback above: explicit record keys win, a level-shaped record
    # carrying raw `effects` but no keys prices off the rows, anything
    # else reads honest 0 (official prose prices none of these).
    _eroded_fb = (eroded_columns_for_effects(rec.get("effects") or [])
                  if rec.get("effects") is not None
                  and rec.get("eroded_pct") is None else None)
    _splash_fb = (splash_columns_for_effects(rec.get("effects") or [])
                  if rec.get("effects") is not None
                  and rec.get("splash_pct") is None else None)
    # Parry fallback, same shape: an explicit record key wins
    # (`encode_level` always carries them); a level-shaped record
    # carrying raw `effects` but no keys prices 160-163 off the rows;
    # anything else reads honest 0 (mask 0 = instant, never triggered).
    _parry_fb = (parry_columns_for_effects(rec.get("effects") or [])
                 if rec.get("effects") is not None
                 and rec.get("parry_ap") is None else None)
    # Multiplier fallback, same shape: an explicit record key wins
    # (`encode_level` / `mechanic_columns` always carry theirs); a
    # level-shaped record carrying raw `effects` but no keys prices the
    # 28xx rows off them; anything else (official prose) reads honest 0.
    _mult_fb = (multiplier_columns_for_effects(rec.get("effects") or [])
                if rec.get("effects") is not None
                and rec.get("mult_dealt") is None else None)
    # Buff-duration fallback, same shape: an explicit record key wins
    # (`encode_level` always carries one, 0.0 included); a level-shaped
    # record carrying raw `effects` but no key prices the last priced
    # buff row's duration off those rows; anything else (official prose,
    # which prices no buff amounts) reads honest 0 -- the env then
    # falls back to `spell_duration`, exactly as before this column.
    _buff_dur_fb = (buff_columns_for_effects(rec.get("effects") or [])
                    if rec.get("effects") is not None
                    and rec.get("buff_duration") is None else None)
    # Invisibility fallback, same shape: an explicit record key wins
    # (`encode_level` carries one, `encode_official` carries 0.0); a
    # level-shaped record carrying `effects` but no key prices the last
    # priced 150 row's duration off those rows; anything else honest 0.
    _invis_fb = (invis_columns_for_effects(rec.get("effects") or [])
                 if rec.get("effects") is not None
                 and rec.get("invis_duration") is None else None)
    if rec.get("effects") is not None:
        split, computed = _triggered_state_and_partition(rec)
        tick = (split[1] or split[2]) if split else None
        if tick_duration is None and tick:
            tick_duration = float(tick[2])
    # Kill-gate fallback, same shape: explicit record keys win
    # (`encode_level` carries them once its own pricers run); a
    # level-shaped record carrying raw `effects` but no keys prices the
    # gate columns off its priced 141 rows; anything else -- official
    # prose, whose sentence carries no mask -- prices the legacy permit
    # (`kill_enemy` = the kill itself: mask unknown, env gate passes
    # exactly as the pre-gate fight did).
    _kill_gate_fb = (kill_mask_columns(
        rec.get("effects") or [],
        lambda e: _int_field(e, "effectId", "effect_id", default=-1)
        == KILL_EFFECT_ID and effect_prices_kill(e, True, require_enemy=True))
        if rec.get("effects") is not None
        and rec.get("kill_enemy") is None else None)
    _kill_legacy_enemy = (1.0 if (k[KIND_INDEX["kill"]]
                                  if KIND_INDEX["kill"] < len(k) else 0)
                          else 0.0)
    out = {
        "kill": 1.0 if (k[KIND_INDEX["kill"]] if KIND_INDEX["kill"] < len(k) else 0) else 0.0,
        "kill_creatures": (list(rec["kill_creatures"])
                           if rec.get("kill_creatures") is not None
                           else (_kill_gate_fb or {}).get("kill_creatures", [])),
        "kill_enemy": float(rec["kill_enemy"]
                            if rec.get("kill_enemy") is not None
                            else (_kill_gate_fb or {}).get("kill_enemy",
                                                          _kill_legacy_enemy)),
        "kill_summoner": float(rec["kill_summoner"]
                               if rec.get("kill_summoner") is not None
                               else (_kill_gate_fb or {}).get("kill_summoner", 0.0)),
        "push": count("push") - count("pull"),
        "ap_delta": count("ap_gain") - count("ap_loss"),
        "mp_delta": count("mp_gain") - count("mp_loss"),
        "duration": float(rec.get("duration") or 0.0),
        # Official-prose records price no shield (encode_official sets 0):
        # the encyclopedia sentence carries no caster level/HP to scale %.
        "shield_points": float(rec.get("shield_points") or 0.0),
        # Erosion bonus off the record (776): explicit keys win,
        # else the effects fallback above, else honest 0.
        "erosion_pct": float(rec.get("erosion_pct")
                             if rec.get("erosion_pct") is not None
                             else (_erosion_fb or {}).get("erosion_pct", 0.0) or 0.0),
        "erosion_duration": float(rec.get("erosion_duration")
                                  if rec.get("erosion_duration") is not None
                                  else (_erosion_fb or {}).get("erosion_duration", 0.0) or 0.0),
        # Eroded-HP damage (1092-1096) + shield splash (2850/2851) off
        # the record, explicit keys winning like erosion above.
        "eroded_pct": float(rec.get("eroded_pct")
                            if rec.get("eroded_pct") is not None
                            else (_eroded_fb or {}).get("eroded_pct", 0.0) or 0.0),
        "eroded_elem": float(rec.get("eroded_elem")
                             if rec.get("eroded_elem") is not None
                             else (_eroded_fb or {}).get("eroded_elem", 0.0) or 0.0),
        "splash_pct": float(rec.get("splash_pct")
                            if rec.get("splash_pct") is not None
                            else (_splash_fb or {}).get("splash_pct", 0.0) or 0.0),
        # Parry deltas off the record (160-163): explicit keys win,
        # else the effects fallback above, else honest 0.
        "parry_ap": float(rec.get("parry_ap")
                          if rec.get("parry_ap") is not None
                          else (_parry_fb or {}).get("parry_ap", 0.0) or 0.0),
        "parry_mp": float(rec.get("parry_mp")
                          if rec.get("parry_mp") is not None
                          else (_parry_fb or {}).get("parry_mp", 0.0) or 0.0),
        "parry_duration": float(rec.get("parry_duration")
                                if rec.get("parry_duration") is not None
                                else (_parry_fb or {}).get("parry_duration", 0.0) or 0.0),
        "parry_trigger_mask": float(rec.get("parry_trigger_mask")
                                     if rec.get("parry_trigger_mask") is not None
                                     else (_parry_fb or {}).get("parry_trigger_mask", 0.0) or 0.0),
        # Damage multipliers off the record: explicit keys win, else the
        # effects fallback above, else honest zeros (official prose).
        # Durations keep -1.0 verbatim (`-1.0 or 0.0` keeps -1.0).
        "mult_dealt": [float(x) for x in (
            rec.get("mult_dealt")
            if rec.get("mult_dealt") is not None
            else (_mult_fb or {}).get("mult_dealt") or [0.0] * 5)],
        "mult_received": [float(x) for x in (
            rec.get("mult_received")
            if rec.get("mult_received") is not None
            else (_mult_fb or {}).get("mult_received") or [0.0] * 5)],
        "mult_dealt_duration": float(rec.get("mult_dealt_duration")
                                     if rec.get("mult_dealt_duration") is not None
                                     else (_mult_fb or {}).get("mult_dealt_duration", 0.0) or 0.0),
        "mult_received_duration": float(rec.get("mult_received_duration")
                                        if rec.get("mult_received_duration") is not None
                                        else (_mult_fb or {}).get("mult_received_duration", 0.0) or 0.0),
        # The encyclopedia path carries prose, not effect ids: no duration-cut,
        # dispel-by-spell or roll-clamp row can be priced from it, so the
        # official corpus simply has no such casts (presence-gated env).
        "duration_cut": 0.0, "dispel_spell": 0.0, "dispel_all": 0.0,
        "roll_clamp": 0.0, "roll_clamp_duration": 0.0,
        "immunity_spell": 0.0, "immunity_duration": 0.0,
        "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0, "cooldown_set": -1.0,
        # Range-modifier family off the record (effect-id pricing lives in
        # `range_columns_for_effects`; a prose/level record carrying the
        # keys wins, anything else reads honest 0 -- the family defaults).
        "range_delta": float(rec.get("range_delta") or 0.0),
        "range_spell_delta": float(rec.get("range_spell_delta") or 0.0),
        "range_spell": float(rec.get("range_spell") or 0.0),
        "range_steal": float(rec.get("range_steal") or 0.0),
        "range_lock": float(rec.get("range_lock") or 0.0),
        "range_lock_spell": float(rec.get("range_lock_spell") or 0.0),
        # Teleport/zone family off the record (same honest-zero rule as
        # range: a prose/level record carrying the keys wins, anything
        # else reads the family defaults).
        "teleport_kind": float(rec.get("teleport_kind") or 0.0),
        "teleport_ref": float(rec.get("teleport_ref") or 0.0),
        "swap": float(rec.get("swap") or 0.0),
        "carry": float(rec.get("carry") or 0.0),
        "throw": float(rec.get("throw") or 0.0),
        "zone_kind": float(rec.get("zone_kind") or 0.0),
        "zone_radius": float(rec.get("zone_radius") or 0.0),
        "zone_shape": float(rec.get("zone_shape") or 0.0),
        "zone_min_size": float(rec.get("zone_min_size") or 0.0),
        "zone_width": float(rec.get("zone_width") or 0.0),
        "zone_min_width": float(rec.get("zone_min_width") or 0.0),
        "zone_los": float(rec.get("zone_los") or 0.0),
        "zone_damage": float(rec.get("zone_damage") or 0.0),
        "zone_spell": float(rec.get("zone_spell") or 0.0),
        "bomb_count": float(rec.get("bomb_count") or 0.0),
        "aura": float(rec.get("aura") or 0.0),
        # Zone timing columns off the record verbatim (`zone_duration`
        # -1 permanent included; `-1.0 or 0.0` keeps -1.0, only an
        # absent/0.0 value reads the 0 default).
        "zone_endturn": float(rec.get("zone_endturn") or 0.0),
        "zone_duration": float(rec.get("zone_duration") or 0.0),
        "zone_elem": float(rec.get("zone_elem") or 0.0),
        # Grid-alignment carriage off the record: explicit row keys win,
        # then the typed record's los/line/diagonal (encode_level /
        # encode_official), then a level-shaped record's raw/graph
        # spellings. Absent everywhere reads unconstrained 0.0.
        "test_los": _grid_align_flag(rec, "test_los", "los", "castTestLos",
                                     "need_los"),
        "cast_in_line": _grid_align_flag(rec, "cast_in_line", "line",
                                         "castInLine"),
        "cast_in_diagonal": _grid_align_flag(rec, "cast_in_diagonal",
                                             "diagonal", "castInDiagonal"),
        # Heuristic buff columns off the record (`encode_level` prices them
        # from effect ids; official-prose records carry none -> honest 0).
        "buff_ap": float(rec.get("buff_ap") or 0.0),
        "buff_mp": float(rec.get("buff_mp") or 0.0),
        "buff_power": float(rec.get("buff_power") or 0.0),
        "buff_range": float(rec.get("buff_range") or 0.0),
        "buff_resist": [float(x) for x in (rec.get("buff_resist") or [0.0] * 5)],
        # Exact buff armed rounds off the record (last priced buff row,
        # -1 permanent included: `-1.0 or 0.0` keeps -1.0), else the
        # effects fallback above, else honest 0 (= env spell_duration
        # fallback at the arm site).
        "buff_duration": float(rec.get("buff_duration")
                               if rec.get("buff_duration") is not None
                               else (_buff_dur_fb or {}).get("buff_duration", 0.0) or 0.0),
        "buff_shield": float(rec.get("buff_shield") or 0.0),
        # Invisibility armed rounds off the record (last priced 150 row,
        # -1 permanent verbatim: `-1.0 or 0.0` keeps -1.0), else the
        # effects fallback above, else honest 0. Explicit 0.0 on a prose
        # record stays 0.0 (`is not None` wins over the fallback).
        "invis_duration": float(rec.get("invis_duration")
                                if rec.get("invis_duration") is not None
                                else (_invis_fb or {}).get("invis_duration", 0.0) or 0.0),
    }
    for key in TRIGGERED_STATE_KEYS:
        value = rec.get(key)
        out[key] = float(value) if value is not None else float(computed.get(key, 0.0))
    if tick_duration:
        out["duration"] = float(tick_duration)
    return out


# --------------------------------------------------------------------------- damage pricing port
# `partition_damage` / `lumped_damage` are the mechanics-side port of
# `live_adapter._partition_damage` / `expected_damage` (damage only; heal is
# not priced here). They exist so the Touch/corpus path can price a level
# exactly the way the live adapter prices it -- same tier rule (strongest
# per element, then dominant element), same trigger partitions, same crit
# EV-blend -- instead of carrying a third pricer that drifts. Convention:
# `spells.jsonl`-shaped rows (and raw `class_SpellLevels` rows) where
# `dice_num`/`diceSide` are the roll MIN/MAX. This is NOT the Touch
# `spelllevels_fr` NdS convention `touch_source._expected` prices; feeding
# NdS rows here would misprice, and `touch_source.slot` does not call these
# yet (its pricer is unchanged, out of this port's scope). The
# `lumped_damage_by_elem` / `partition_damage_by_elem` twins below keep
# every element's blended EV instead of the dominant pick, over the same
# maps and guards -- the dominant functions above are unchanged.
_PORT_ELEMENT = {**ELEMENT_DAMAGE, **STEAL_ELEMENTS}
_PORT_CRIT_HIT_KEYS = ("critical_hit", "criticalHit", "critical_hit_bonus", "crit_bonus")
_PORT_CRIT_DMG_KEYS = ("damage_critical", "critical_damage", "damage_critical_bonus",
                       "crit_damage")


def _port_ctx_stat(ctx, keys) -> float:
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


def crit_probability(level: Dict[str, Any], caster_ctx=None) -> float:
    """Crit probability -- the mechanics-side seam, mirroring
    `live_adapter._crit_probability` exactly (scout-verified client formula,
    script.js:4371): `0 if cp == 0 else clamp(cp + bonus, 1, 100)/100`.
    `cp` reads `crit_probability` (jsonl) or `criticalHitProbability`
    (raw); `bonus` is the caster's `critical_hit` from `caster_ctx`
    (monsters: no grade field ships it, so 0; player: fighter stats when
    present). Wisdom never enters. `criticalFailureProbability` is 0 on
    every shipped level, so no failure term exists to blend.
    """
    cp = None
    for key in ("crit_probability", "criticalHitProbability", "critical_hit_probability"):
        if level.get(key) is not None:
            cp = level.get(key)
            break
    try:
        cp = float(cp or 0)
    except (TypeError, ValueError):
        cp = 0.0
    if cp == 0:
        return 0.0
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_HIT_KEYS)
    return min(100.0, max(1.0, cp + bonus)) / 100.0


def _port_critical_effects(level: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("critical_effects", "criticalEffect"):
        effs = level.get(key)
        if effs:
            return effs
    return level.get("critical_effects") or []


def _port_by_element(effects) -> Dict[int, Tuple[float, float, float]]:
    by_elem: Dict[int, Tuple[float, float, float]] = {}
    for eff in effects or []:
        eid = eff.get("effect_id")
        if eid is None:
            eid = eff.get("effectId")
        lo = eff.get("dice_num")
        if lo is None:
            lo = eff.get("diceNum") or 0
        hi = eff.get("dice_side")
        if hi is None:
            hi = eff.get("diceSide")
        hi = hi or lo
        if lo >= 10000 or hi >= 100000:
            continue
        name = _PORT_ELEMENT.get(eid)
        if name is None or not (lo or hi):
            continue
        elem = ELEMENTS.index(name)
        avg = (lo + hi) / 2.0
        prev = by_elem.get(elem)
        if prev is None or avg > prev[0]:
            by_elem[elem] = (avg, float(lo), float(hi))
    return by_elem


def _port_blend(normal_by, crit_by, p: float, bonus: float):
    """Element-wise `(1-p)*normal + p*(crit + bonus)` before dominant pick;
    bounds blend analogously (see `live_adapter._blended_by_elem`)."""
    out: Dict[int, Tuple[float, float, float]] = {}
    for elem in list(normal_by) + [e for e in crit_by if e not in normal_by]:
        n = normal_by.get(elem)
        c = crit_by.get(elem)
        out[elem] = (
            (1.0 - p) * (n[0] if n else 0.0) + p * ((c[0] + bonus) if c else 0.0),
            (1.0 - p) * (n[1] if n else 0.0) + p * ((c[1] + bonus) if c else 0.0),
            (1.0 - p) * (n[2] if n else 0.0) + p * ((c[2] + bonus) if c else 0.0),
        )
    return out


def _port_dominant(by_elem) -> Tuple[float, int, float, float]:
    if by_elem:
        elem = max(by_elem, key=lambda e: by_elem[e][0])
        dmg, dmin, dmax = by_elem[elem]
        return dmg, elem, dmin, dmax
    return 0.0, 0, 0.0, 0.0


def _port_blended(level, effects, p: float, bonus: float, crit_effects=None):
    by_elem = _port_by_element(effects)
    if p > 0:
        crit_by = _port_by_element(
            crit_effects if crit_effects is not None
            else _port_critical_effects(level))
        if crit_by:
            by_elem = _port_blend(by_elem, crit_by, p, bonus)
    return by_elem


def lumped_damage(level: Dict[str, Any], caster_ctx=None,
                  level_resolver=None) -> Tuple[float, int, float, float]:
    """`(damage, element_idx, dmg_min, dmg_max)` over all damage effects --
    the port of `live_adapter.expected_damage` minus its heal return.
    With `level_resolver`, execute-spell riders inline per tier: normal
    list at flag False, crit list at flag True (client selection rule);
    without one, bit-identical."""
    p = crit_probability(level, caster_ctx)
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_DMG_KEYS)
    crit_effects = _expanded_effects(level, level_resolver, critical=True) \
        if level_resolver is not None else None
    return _port_dominant(_port_blended(
        level, _expanded_effects(level, level_resolver), p, bonus,
        crit_effects))


def partition_damage(level: Dict[str, Any], caster_ctx=None, level_resolver=None):
    """`(instant, tb, te)` mirroring `live_adapter._partition_damage`.

    Structure and fallback guards come from the NORMAL damage effects;
    each existing partition blends element-wise with the crit damage
    effects carrying the same trigger. `None` -- lumped -- under exactly
    the live guards (no damage effects, trigger outside {I, TB, TE},
    non-positive or non-uniform tick durations, TB/TE duration mismatch).
    """
    def is_damage(eff) -> bool:
        eid = eff.get("effect_id")
        if eid is None:
            eid = eff.get("effectId")
        lo = eff.get("dice_num")
        if lo is None:
            lo = eff.get("diceNum") or 0
        hi = eff.get("dice_side")
        if hi is None:
            hi = eff.get("diceSide")
        hi = hi or lo
        if lo >= 10000 or hi >= 100000:
            return False
        return eid in _PORT_ELEMENT and bool(lo or hi)

    # Execute-spell riders inline per tier: NORMAL list (flag False) sets
    # structure and pricing, so an exec TB/TE tick arms; crit tiers blend
    # from the CRIT list expanded at flag True. No resolver -> exactly the
    # pre-exec price.
    effects = [e for e in _expanded_effects(level, level_resolver) if is_damage(e)]
    if not effects:
        return None
    if any(str(e.get("triggers") or "") not in ("I", "TB", "TE") for e in effects):
        return None
    parts = {t: [e for e in effects if str(e.get("triggers") or "") == t]
             for t in ("I", "TB", "TE")}
    durations: Dict[str, int] = {}
    for trigger in ("TB", "TE"):
        if parts[trigger]:
            ds = {int(e.get("duration") or 0) for e in parts[trigger]}
            if len(ds) != 1 or next(iter(ds)) <= 0:
                return None
            durations[trigger] = next(iter(ds))
    if len(durations) == 2 and durations["TB"] != durations["TE"]:
        return None
    p = crit_probability(level, caster_ctx)
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_DMG_KEYS)
    crit_parts = {t: [] for t in ("I", "TB", "TE")}
    if p > 0:
        crit_source = _expanded_effects(level, level_resolver, critical=True) \
            if level_resolver is not None else _port_critical_effects(level)
        for eff in crit_source:
            if is_damage(eff) and str(eff.get("triggers") or "") in crit_parts:
                crit_parts[str(eff.get("triggers") or "")].append(eff)

    def price(partition, trigger):
        by_elem = _port_by_element(partition)
        if p > 0 and crit_parts[trigger]:
            crit_by = _port_by_element(crit_parts[trigger])
            if crit_by:
                by_elem = _port_blend(by_elem, crit_by, p, bonus)
        return _port_dominant(by_elem)

    instant = price(parts["I"], "I")
    tb = None
    if parts["TB"]:
        d = price(parts["TB"], "TB")
        tb = (d[0], d[1], durations["TB"])
    te = None
    if parts["TE"]:
        d = price(parts["TE"], "TE")
        te = (d[0], d[1], durations["TE"])
    return instant, tb, te


def _port_vec(by_elem):
    """`(vec, min_vec, max_vec, dominant)` in env element order -- the
    per-element twin of `_port_dominant` over the same blended map."""
    vec = [0.0] * 5
    dmin = [0.0] * 5
    dmax = [0.0] * 5
    for elem, (avg, lo, hi) in (by_elem or {}).items():
        vec[elem] = avg
        dmin[elem] = lo
        dmax[elem] = hi
    dominant = max(by_elem, key=lambda e: by_elem[e][0]) if by_elem else 0
    return tuple(vec), tuple(dmin), tuple(dmax), int(dominant)


def lumped_damage_by_elem(level: Dict[str, Any], caster_ctx=None):
    """`(vec, element_idx, min_vec, max_vec)`: per-element expected damage
    over all damage effects -- the port of
    `live_adapter.expected_damage_by_elem`. Every element's blended EV is
    kept (`_port_blend` adds `damage_critical` to each crit element's crit
    component, as the client does per elementary damage), so the sum is
    what a multi-element cast pays before resistance."""
    p = crit_probability(level, caster_ctx)
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_DMG_KEYS)
    vec, dmin, dmax, elem = _port_vec(
        _port_blended(level, level.get("effects") or [], p, bonus))
    return vec, elem, dmin, dmax


def partition_damage_by_elem(level: Dict[str, Any], caster_ctx=None):
    """`(instant, tb, te)` mirroring `live_adapter._partition_damage_by_elem`
    over exactly `partition_damage`'s guards: `instant` is
    `(vec, element_idx, min_vec, max_vec)`, `tb`/`te` are
    `(vec, element_idx, duration)` or `None`, and the whole return is
    `None` under the same fallback conditions."""
    def is_damage(eff) -> bool:
        eid = eff.get("effect_id")
        if eid is None:
            eid = eff.get("effectId")
        lo = eff.get("dice_num")
        if lo is None:
            lo = eff.get("diceNum") or 0
        hi = eff.get("dice_side")
        if hi is None:
            hi = eff.get("diceSide")
        hi = hi or lo
        if lo >= 10000 or hi >= 100000:
            return False
        return eid in _PORT_ELEMENT and bool(lo or hi)

    effects = [e for e in (level.get("effects") or []) if is_damage(e)]
    if not effects:
        return None
    if any(str(e.get("triggers") or "") not in ("I", "TB", "TE") for e in effects):
        return None
    parts = {t: [e for e in effects if str(e.get("triggers") or "") == t]
             for t in ("I", "TB", "TE")}
    durations: Dict[str, int] = {}
    for trigger in ("TB", "TE"):
        if parts[trigger]:
            ds = {int(e.get("duration") or 0) for e in parts[trigger]}
            if len(ds) != 1 or next(iter(ds)) <= 0:
                return None
            durations[trigger] = next(iter(ds))
    if len(durations) == 2 and durations["TB"] != durations["TE"]:
        return None
    p = crit_probability(level, caster_ctx)
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_DMG_KEYS)
    crit_parts = {t: [] for t in ("I", "TB", "TE")}
    if p > 0:
        for eff in _port_critical_effects(level):
            if is_damage(eff) and str(eff.get("triggers") or "") in crit_parts:
                crit_parts[str(eff.get("triggers") or "")].append(eff)

    def price_vec(partition, trigger):
        by_elem = _port_by_element(partition)
        if p > 0 and crit_parts[trigger]:
            crit_by = _port_by_element(crit_parts[trigger])
            if crit_by:
                by_elem = _port_blend(by_elem, crit_by, p, bonus)
        return _port_vec(by_elem)

    ivec, idmin, idmax, ielem = price_vec(parts["I"], "I")
    instant = (ivec, ielem, idmin, idmax)
    tb = None
    if parts["TB"]:
        tvec, _tmin, _tmax, telem = price_vec(parts["TB"], "TB")
        tb = (tvec, telem, durations["TB"])
    te = None
    if parts["TE"]:
        tvec, _tmin, _tmax, telem = price_vec(parts["TE"], "TE")
        te = (tvec, telem, durations["TE"])
    return instant, tb, te


# --------------------------------------------------------------------------- report
def _load(root: Path, name: str) -> Dict[str, Any]:
    return json.loads((root / name).read_text(encoding="utf-8"))


def report(root: Path) -> Dict[str, Any]:
    vocab = MechanicVocabulary(_load(root, "effects_en.json"))
    levels = _load(root, "spelllevels_en.json")
    monsters = _load(root, "monsters_en.json")
    by_spell: Dict[int, List[Dict[str, Any]]] = {}
    for row in levels.values():
        by_spell.setdefault(int(row["spellId"]), []).append(row)
    for rows in by_spell.values():
        rows.sort(key=lambda r: int(r.get("id") or 0))

    boss_ids = [int(m["id"]) for m in monsters.values()
                if m.get("isBoss") or m.get("isMiniBoss")]
    kinds = {k: 0 for k in KINDS}
    total = is_modelled = 0
    species_with_state = species_with_summon = 0
    for mid in boss_ids:
        monster = monsters[str(mid)]
        had_state = had_summon = False
        for spell_id in (monster.get("spells") or []):
            rows = by_spell.get(int(spell_id)) or []
            if not rows:
                continue
            rec = encode_level(rows[0], vocab)
            total += 1
            for k, v in zip(KINDS, rec["kinds"]):
                if v > 0:
                    kinds[k] += 1
            if rec["kinds"][KIND_INDEX["state_add"]] > 0:
                had_state = True
            if rec["kinds"][KIND_INDEX["summon"]] > 0:
                had_summon = True
            if modelled(rec):
                is_modelled += 1
        species_with_state += int(had_state)
        species_with_summon += int(had_summon)
    return {"boss_species": len(boss_ids), "boss_spell_levels": total,
            "levels_with_a_modelled_effect": is_modelled,
            "levels_with_only_unmodelled_effects": total - is_modelled,
            "species_that_put_a_state_on_the_board": species_with_state,
            "species_that_summon": species_with_summon,
            "effect_instances_by_kind": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
            "feature_width": FEATURE_WIDTH}


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import os
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get(
        "DOFUS_EVIDENCE",
        str(Path.home() / "Documents" / "dofus-evidence")) + os.sep + "touch-data")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    out = report(Path(args.root))
    if args.json:
        print(json.dumps(out, indent=1, sort_keys=True))
    else:
        for key, value in out.items():
            print("%-42s %s" % (key, value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
