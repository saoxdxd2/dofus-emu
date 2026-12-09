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
    950: "state_add", 951: "cleanse", 952: "other", 132: "cleanse",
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
    # sanctioned. 2850 "Shield Splash (#1% of damage inflicted)" is a
    # damage-outcome-scaled shield, not an instant amount, so it is `other`
    # here and priced nowhere. 164 ("Reduces damage by #1%", percent form
    # of the same sentence) joins the set on the same semantics
    # (battle_solver.PROTECTION_EFFECT_KINDS groups it the same way).
    105: "other", 164: "other", 265: "other", 1163: "other", 2850: "other",
    # Shield grants (1040 flat, 1039 % of HP, 2849 % of level): no KINDS
    # entry fits without lying (`stat_up` would apply a % modifier, `heal`
    # would land on HP), so the kind label is `other` and the amount rides
    # the explicit `SHIELD_EFFECTS` id set below, checked before any
    # fallthrough in the adapters -- the STEAL_EFFECTS precedent, in mirror
    # image (steals borrow `damage` because env applies their damage half;
    # no existing kind applies a shield pool).
    1039: "other", 1040: "other", 2849: "other",
}
ELEMENT_DAMAGE = {96: "water", 97: "earth", 98: "air", 99: "fire", 100: "neutral"}

# Steal effects (`class_Effects`): 82 is the fixed Neutral steal, 91-95 the
# element steals. Each carries category=2, characteristic=0, bonusType=0 and a
# template with no minus sign, so the generic fallthrough typed every one of
# them `stat_up` -- while `live_adapter.expected_damage` already priced 91-95
# as damage and the env only simulates the damage component. They therefore
# classify as "damage" here: the damage component only. The heal-back-to-caster
# half of a steal is NOT modelled (no new KINDS entry: feature width and
# checkpoint compatibility), the same residual class as a mixed triggered level.
STEAL_ELEMENTS = {82: "neutral", 91: "water", 92: "earth", 93: "air", 94: "fire",
                  95: "neutral"}
STEAL_EFFECTS = frozenset(STEAL_ELEMENTS)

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


# `EffectInstanceDice` reuses `diceNum`/`diceSide` as payload for effects that do not roll: a
# summon writes the monster id, a glyph writes a four-digit zone code. Real dice are <=100 sides.
def roll_expectation(effect: Dict[str, Any]) -> Tuple[float, bool]:
    dice = int(effect.get("diceNum") or 0)
    sides = int(effect.get("diceSide") or 0)
    base = float(effect.get("value") or 0)
    if dice and 1 <= sides <= 100 and dice <= 100:
        return base + dice * (sides + 1) / 2.0, True
    if base:
        return base, False
    return 0.0, False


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


MASK_CODES = 32          # opaque target-mask categories, hashed into this many buckets


def mask_code(target_mask: Any) -> int:
    return zlib.crc32(str(target_mask or "").encode()) % MASK_CODES if target_mask else -1


def encode_level(level: Dict[str, Any], vocab: MechanicVocabulary,
                elements: Tuple[str, ...] = ("neutral", "earth", "fire", "water",
                                             "air"),
                caster_level: Optional[float] = None,
                caster_max_hp: Optional[float] = None) -> Dict[str, Any]:
    """The full typed record of one spell level, before any policy decision is made about it."""
    kinds = [0.0] * len(KINDS)
    stat = [0.0] * 2                     # [+ on that characteristic, - on it]
    stat_chars = [0] * 2
    damage = heal = 0.0
    per_element = [0.0] * len(elements)
    duration = 0
    delayed = 0
    summoned: List[int] = []
    masks = []
    for effect in (level.get("effects") or []):
        eid = int(effect.get("effectId") or -1)
        kind = vocab[eid]
        amount, is_dice = roll_expectation(effect)
        has_duration = int(effect.get("duration") or 0) != 0
        if kind == "damage":
            damage += amount
            element = ELEMENT_DAMAGE.get(eid) or STEAL_ELEMENTS.get(eid)
            if element:
                per_element[elements.index(element)] += amount
        elif kind == "heal":
            heal += amount
        elif kind == "summon":
            summoned.append(int(effect.get("diceNum") or 0))
        elif kind in ("stat_up", "stat_down"):
            slot = 0 if kind == "stat_up" else 1
            stat[slot] += amount
            stat_chars[slot] = vocab.characteristic.get(eid, 0)
        kinds[KIND_INDEX[kind]] += 1.0
        if has_duration:
            duration = max(duration, int(effect.get("duration") or 0))
        if int(effect.get("delay") or 0):
            delayed += 1
        masks.append(mask_code(effect.get("targetMask")))

    dominant = max(range(len(elements)), key=lambda i: per_element[i]) if damage > 0 else 0
    return {
        "ap": float(level.get("apCost") or 0),
        "rmin": float(level.get("minRange") or 0),
        "rmax": float(level.get("range") or 0),
        "damage": damage,
        "heal": heal,
        # Shield points on the recipient side (kind `other`, amount explicit):
        # flat rows price without ctx, %level/%HP rows need the caster inputs.
        "shield_points": shield_points_for_effects(
            level.get("effects") or [], caster_level, caster_max_hp),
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
        "stack": int(level.get("maxStack") or 0),
        "cooldown": int(level.get("globalCooldown") or 0) or int(level.get("minCastInterval") or 0),
        "los": bool(level.get("castTestLos")),
        "line": bool(level.get("castInLine")),
        "diagonal": bool(level.get("castInDiagonal")),
        "needs_free_cell": bool(level.get("needFreeCell")),
        "needs_taken_cell": bool(level.get("needTakenCell")),
        "critical": float(level.get("criticalHitProbability") or 0),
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

    rec = {"ap": float(spell.get("ap_cost") or spell.get("actionPoints") or 0),
           "rmin": float(spell.get("min_range") or 0),
           "rmax": float(spell.get("max_range") or 0),
           "damage": damage, "heal": heal, "shield_points": 0.0,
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


def mechanic_columns(level: Dict[str, Any],
                     vocab: Optional[MechanicVocabulary] = None,
                     caster_level: Optional[float] = None,
                     caster_max_hp: Optional[float] = None) -> Dict[str, float]:
    """The five numbers the environment needs to *apply* a mechanic, not just describe it.

    This is the single place that decides which effect ids drain action points, which push, and
    which kill: `combat/encounter/touch_source.py` used to carry its own id map, and two lists of
    ids that can drift apart is how a "summon" ended up priced as a hit. A spell can now reach the
    board with no damage line at all and still change the fight, which is the difference between
    typing a mechanic and simulating it.
    """
    vocab = vocab or MechanicVocabulary({})
    out = {"kill": 0.0, "push": 0.0, "ap_delta": 0.0, "mp_delta": 0.0, "duration": 0.0,
           "shield_points": shield_points_for_effects(
               level.get("effects") or [], caster_level, caster_max_hp)}
    for effect in (level.get("effects") or []):
        eid = int(effect.get("effectId") or -1)
        kind = vocab.kind.get(eid) or classify_effect(
            {"id": eid, "descriptionId": "", "category": 0, "bonusType": 0,
             "characteristic": 0})
        amount, _ = roll_expectation(effect)
        duration = int(effect.get("duration") or 0)
        if duration:
            out["duration"] = max(out["duration"], float(duration))
        if kind == "kill":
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
    return out


def columns_from_record(rec: Dict[str, Any]) -> Dict[str, float]:
    """The five environment columns, read off a typed record instead of effect ids.

    `mechanic_columns` walks a monster spell's `effects` list; the class-spell encyclopedia
    describes the same cast in prose, which `encode_official` has already typed into `kinds`.
    Deriving the columns from the record keeps one mapping from semantics to physics: a spell that
    the encoder says drains AP drains AP in the fight, whichever table it came from.
    """
    k = rec.get("kinds") or []
    a = rec.get("amounts") or []

    def count(name: str) -> float:
        i = KIND_INDEX[name]
        return float(a[i]) if i < len(a) else (float(k[i]) if i < len(k) else 0.0)

    return {
        "kill": 1.0 if (k[KIND_INDEX["kill"]] if KIND_INDEX["kill"] < len(k) else 0) else 0.0,
        "push": count("push") - count("pull"),
        "ap_delta": count("ap_gain") - count("ap_loss"),
        "mp_delta": count("mp_gain") - count("mp_loss"),
        "duration": float(rec.get("duration") or 0.0),
        # Official-prose records price no shield (encode_official sets 0):
        # the encyclopedia sentence carries no caster level/HP to scale %.
        "shield_points": float(rec.get("shield_points") or 0.0),
    }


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
# yet (its pricer is unchanged, out of this port's scope).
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


def _port_blended(level, effects, p: float, bonus: float):
    by_elem = _port_by_element(effects)
    if p > 0:
        crit_by = _port_by_element(_port_critical_effects(level))
        if crit_by:
            by_elem = _port_blend(by_elem, crit_by, p, bonus)
    return by_elem


def lumped_damage(level: Dict[str, Any], caster_ctx=None) -> Tuple[float, int, float, float]:
    """`(damage, element_idx, dmg_min, dmg_max)` over all damage effects --
    the port of `live_adapter.expected_damage` minus its heal return."""
    p = crit_probability(level, caster_ctx)
    bonus = _port_ctx_stat(caster_ctx, _PORT_CRIT_DMG_KEYS)
    return _port_dominant(_port_blended(level, level.get("effects") or [], p, bonus))


def partition_damage(level: Dict[str, Any], caster_ctx=None):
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
