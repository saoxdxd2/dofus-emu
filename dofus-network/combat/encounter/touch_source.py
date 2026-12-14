"""Real Dofus Touch monster data, read from the tables the client itself serves.

The fetched corpus lives outside the repository (see the note in
`dofus-evidence/touch-data/manifest.json`) because `dofus-network/data/**` is picked up by
the installer's file walk and the payload budget is 60 MiB.

What is real here: species, boss flags, per-grade level/HP/AP/MP, the five element
resistances, PA/PM dodge, wisdom, and each monster's actual spell kit with its AP cost,
range, line/LoS rules and dice. What is still invented by the caller: initiative,
`power`, engagement distance, and how many monsters stand together -- the client's data
host publishes no monster-team or AI table (probed 2026-11-05: `MonsterTeams`,
`MonsterGroups`, `Teams`, `Groups` all answer 400, and `build/script.js` contains no
`MonsterTeam` string at all).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from combat.battle_solver import ELEMENT_BY_EFFECT, HEAL_EFFECT_IDS
from combat.encounter.mechanics import (EXECUTE_SPELL_EFFECTS,
                                        RANGE_EFFECT_IDS,
                                        TELEZONE_EFFECT_IDS, NAMED_KIND,
                                        MechanicVocabulary,
                                        has_triggered_damage, lumped_damage,
                                        mechanic_columns, partition_damage,
                                        partition_damage_by_elem,
                                        range_can_boost_of,
                                        resolve_executed_effects)
from combat.encounter.mechanics import (NAMED_KIND, STEAL_ELEMENTS,
                                        MechanicVocabulary, mechanic_columns)

SUMMON_EFFECTS = frozenset(eid for eid, kind in NAMED_KIND.items() if kind == "summon")

# Best-element 1200 + damage-type heal routing carriage (w49-bestelembd):
# mirrored literals from `live_adapter` (`BEST_DAMAGE_EFFECT_ID`,
# `HEAL_ROUTED_ELEMENT`, `HEAL_PCT_EFFECTS`) -- this builder cannot
# import live_adapter (bundle module set, the mechanics-port
# constraint). Values are env element codes with env's sentinels
# 5 = best element (3013) and 6 = without boost (143); 81/108/407 route
# to the fire slot 2 (client default branch, see live_adapter).
BEST_DAMAGE_EFFECT_ID = 1200
HEAL_ROUTED_ELEMENT = {81: 2, 108: 2, 143: 6, 407: 2, 3005: 4, 3007: 3,
                       3009: 1, 3011: 0, 3013: 5}
HEAL_PCT_EFFECTS = frozenset({1109})

ELEMENTS = ("neutral", "earth", "fire", "water", "air")
ELEMENT_INDEX = {name: i for i, name in enumerate(ELEMENTS)}
DAMAGE_KINDS = {96: "WATER", 97: "EARTH", 98: "AIR", 99: "FIRE", 100: "NEUTRAL"}
# Effect ids read off the client's own Effects table (French text, 2026-11-05):
# 181 "Invoque : #1", 141 "Tue la cible", 401/1091 "Pose un glyphe de rang #2",
# 950 "Etat #3" / 951 "Enleve l'etat #3", 104 "Faire perdre un PA (esquive)",
# 112 "#1 Dommages" with characteristic 16, 792/950/951 carry a state id.
MECHANIC_BY_EFFECT = {
    181: "invoke", 141: "kill", 400: "glyph", 401: "glyph", 1091: "glyph",
    950: "state_add", 951: "state_remove", 132: "cleanse",
    4: "teleport", 5: "push", 6: "pull", 1041: "pushed", 1042: "pulled", 8: "swap",
    50: "carry", 84: "ap_steal", 101: "ap_loss", 133: "ap_loss", 168: "ap_loss",
    111: "ap_gain", 120: "ap_gain", 128: "mp_gain", 169: "mp_loss", 104: "tackled",
    # Same-sentence variants (mechanics.NAMED_KIND): 402's template is
    # byte-identical to 401's glyph; 1103 to 5's push (no-damage push);
    # 3029 pull-with-damage (pull priced, damage not -- push-damage needs
    # the runtime displaced count); teleport variants 1106/1105/1100/1099/
    # 2949 templates name unambiguous landings. Damage-reduction ids
    # (105/164/265/1163) and shield ids carry NO entry here on purpose:
    # slot() prices shields via mechanics' explicit SHIELD_EFFECTS set, and
    # DR ids are `other` in the shared vocabulary -- neither is a Touch
    # mechanic label, and 105 was never in DAMAGE_KINDS (slot damage was
    # never its mispricing path; encode_level's kind-based EV sum was).
    402: "glyph", 1103: "push", 3029: "pull",
    1106: "teleport", 1105: "teleport", 1100: "teleport", 1099: "teleport",
    2949: "teleport",
    # Teleport/zone family completion (mechanics.TELEZONE_EFFECT_IDS):
    # throw 51 mirrors carry 50; bomb activate 1009 and the signed bomb
    # counts 1190/1191 share the `bomb` label (count sign rides the
    # `bomb_count` column); triggers 1025/1026 and dissipates
    # 2018/2019 (glyph/trap distinguished in `zone_kind`, lumped here
    # like the 400 trap in `glyph` above); aura ids (odd, defined --
    # see mechanics). All are Touch-local labels: the shared vocabulary
    # types every one of these `other` except teleport/swap/glyph.
    51: "throw", 1009: "bomb", 1190: "bomb", 1191: "bomb",
    1025: "trigger_trap", 1026: "trigger_glyph",
    2018: "dissipate", 2019: "dissipate",
    3055: "aura", 3057: "aura", 3059: "aura", 3061: "aura", 3063: "aura",
    3065: "aura", 3067: "aura", 3069: "aura", 3073: "aura", 3075: "aura",
    3079: "aura",
}
# The environment cannot spawn an actor, place a glyph or hold a state yet
# (`battle_solver`: "Traps, glyphs, swap, carry, states and area zones are still not
# planned"), so these are counted and reported instead of being priced as if they were
# ordinary damage. Faking them would teach the policy that a summon is a hit.
# Teleport is in the same class: the scalar distance env cannot express where a
# cast lands, so a retained teleport-only spell is labelled unmodelled exactly
# like glyph/swap/carry rather than reading as a modelled zero-damage hit.
UNMODELLED = frozenset({"invoke", "glyph", "state_add", "state_remove", "swap",
                        "carry", "teleport", "throw", "bomb", "trigger_trap",
                        "trigger_glyph", "dissipate", "aura"})
LETHAL = 9999.0          # retired: an instakill is the `kill` column now, see TouchData.slot
FEATURE_DAMAGE_CEILING = 301.0   # env.py observes log1p(damage)/log(301)


def _expected(roll: Dict[str, Any]) -> float:
    """Expected value of one damage/heal line, or 0.0 when it is not a die.

    `diceNum`/`diceSide` double as payload for non-rolling effects: a summon writes the
    monster id as `diceNum`, a glyph writes `10001d15000`. No Dofus die has four-digit
    sides, so anything outside a real die is not damage and must not be summed.
    """
    dice = int(roll.get("diceNum") or 0)
    side = int(roll.get("diceSide") or 0)
    base = float(roll.get("value") or 0)
    if dice and 1 <= side <= 100 and dice <= 100:
        return base + dice * (side + 1) / 2.0
    if base and base <= 1000.0:
        return base
    return 0.0


class TouchData:
    """The monsters, spell levels and effect vocabulary as the Touch client serves them."""

    def __init__(self, root: Path):
        root = Path(root)
        for name in ("monsters_fr.json", "spelllevels_fr.json", "effects_fr.json"):
            if not (root / name).is_file():
                raise FileNotFoundError("%s missing from %s -- run fetch_touch_data.py"
                                        % (name, root))
        self.monsters = json.loads((root / "monsters_fr.json").read_text(encoding="utf-8"))

        def optional(name: str) -> Dict[str, Any]:
            path = root / name
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

        # Only needed to pair a boss with the level its own dungeon recommends.
        self.subareas = optional("subareas_fr.json")
        self.dungeons = optional("dungeons_fr.json")
        self.levels = json.loads((root / "spelllevels_fr.json").read_text(encoding="utf-8"))
        self.effects = json.loads((root / "effects_fr.json").read_text(encoding="utf-8"))
        # The fetched JSON publishes an effect's fields but not its sentence, and the sentence is
        # the only thing that separates "Dommages réduits de 20" (a shield on the recipient) from
        # "+20 Dommages" (a buff on the dealer): both are characteristic 16, and typing the slot
        # instead of the verb would call a defensive buff a damage increase -- the same class of
        # error as the 9,999 kill sentinel. The names are in the same fetch's touch.db, so merge
        # them in when it is present and type nothing when it is not, rather than guessing.
        db = root / "touch.db"
        if db.is_file():
            import sqlite3
            con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
            try:
                for row in con.execute("select id, name from effects"):
                    key = str(row[0])
                    target = (self.effects.get(key) if isinstance(self.effects, dict)
                              else None)
                    if target is None and isinstance(self.effects, dict):
                        for k, v in self.effects.items():
                            if int(v.get("id") or -1) == row[0]:
                                target = v
                                break
                    if target is not None and row[1]:
                        target["name"] = row[1]
            finally:
                con.close()
        # The effect vocabulary is typed once, in `mechanics`, and shared: this module used to
        # carry its own id map, and two lists that can drift apart is how a summon ended up being
        # priced as a hit.
        self.vocab = MechanicVocabulary(self.effects)
        self.by_spell: Dict[int, List[Dict[str, Any]]] = {}
        for row in self.levels.values():
            self.by_spell.setdefault(int(row["spellId"]), []).append(row)
        for rows in self.by_spell.values():
            rows.sort(key=lambda r: int(r.get("id") or 0))
        # Rank order for execute-spell expansion (792/1160, mechanics.
        # resolve_executed_effects): this id sort IS the rank order used
        # below. Proven on the shipped raw tables: id order equals the
        # client's `class_Spells.spellLevels` order for every spell except
        # 2322/2323, and neither is an executed-spell target (0 of 1,377
        # shipped targets differ), so diceSide indexing is rank-correct
        # for every shipped exec. Sorting by `minPlayerLevel` instead
        # would be WRONG: client order follows stored order even where
        # minPlayerLevel is non-monotonic (2429/2519/2532 in the raw
        # tables; 2519/2532 ARE exec targets). Residual: the fetched
        # spelllevels_fr.json object order is discarded by this sort; if a
        # future fetch makes 2322/2323 exec targets, rank there needs the
        # class_Spells list, which this loader does not fetch.

    def monster(self, monster_id: int) -> Optional[Dict[str, Any]]:
        return self.monsters.get(str(monster_id))

    def grades(self, monster: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(monster.get("grades") or [])

    def summon_line(self, ids: List[int], level: int) -> Tuple[int, float, float]:
        """(bodies, HP each, damage each) for one summon cast, all from the client's tables.

        A summon writes its species id into `diceNum` and one entry per body, so five entries of one
        id is five bodies. Their HP comes from the summoned species' own grade nearest the
        summoner's level (353 distinct species are summoned by the published monster table, and they
        carry 5-10 grades each, so the level match is real and not a flat guess). Their damage is the
        strongest line of that species' own kit: 212 of the 353 have one; the other 141 are class
        companions whose spell lists are sentinel ids, and for those the body arrives with HP and no
        attack, which is recorded in the corpus counters rather than filled in.
        """
        real = [int(i) for i in (ids or []) if int(i) > 0 and self.monster(int(i))]
        if not real:
            return 0, 0.0, 0.0
        monster = self.monster(real[0]) or {}
        grades = self.grades(monster)
        if not grades:
            return 0, 0.0, 0.0
        nearest = min(grades, key=lambda g: abs(int(g.get("level") or 0) - int(level)))
        grade_no = int(nearest.get("grade") or 1)
        kit = [r for r in self.kit(real[0], 4, grade_no) if r]
        damage = max([r["damage"] for r in kit], default=0.0)
        return len(real), float(nearest.get("lifePoints") or 0.0), float(damage)

    def kit(self, monster_id: int, slots: int, grade: int = 1) -> List[Dict[str, Any]]:
        """The monster's own spells, in the simulator's seven-number slot shape.

        Slot choice is by expected damage (then healing), because the model has a fixed
        number of spell heads; monsters whose kit is wider than `slots` are truncated and
        the caller reports how many were.
        """
        monster = self.monster(monster_id) or {}
        # Shield %level/%HP scale on this grade's level/lifePoints -- the
        # grade row the tier number selects (first grade when the tier is
        # not published, the same fallback the spec() index clamp uses).
        grades = self.grades(monster)
        grade_row = next((g for g in grades
                          if int(g.get("grade") or 1) == int(grade)),
                         grades[0] if grades else {})
        shield_ctx = {"caster_level": float(grade_row.get("level") or 0) or None,
                      "caster_max_hp": float(grade_row.get("lifePoints") or 0) or None}
        rows = []
        for spell_id in (monster.get("spells") or []):
            level = self._level_for(spell_id, grade)
            if level is None:
                continue
            row = self.slot(level, **shield_ctx)
            if row is not None:
                rows.append(row)
        rows.sort(key=lambda r: (-r["damage"], -r["heal"],
                                 -any(r.get(k) for k in ("kill", "push", "ap_delta",
                                                         "mp_delta", "summon_ids"))
                                 or -(r.get("shield_points", 0.0) > 0)
                                 or -(r.get("erosion_pct", 0.0) > 0)
                                 or -(r.get("eroded_pct", 0.0) > 0)
                                 or -(r.get("splash_pct", 0.0) > 0)))
        empty = {"ap": 6.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
                 "damage_elem": [0.0] * 5,
                 "heal": 0.0, "element": 0, "ally": False,
                 "kill": 0.0, "push": 0.0, "ap_delta": 0.0, "mp_delta": 0.0,
                 "duration": 0.0, "shield_points": 0.0,
                 "erosion_pct": 0.0, "erosion_duration": 0.0,
                 "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
                 "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
                 "parry_trigger_mask": 0.0, "summon_ids": [],
                 "triggered_start_of_turn": 0.0, "triggered_end_of_turn": 0.0,
                 "state_add": 0.0, "state_remove": 0.0, "state_duration": 0.0,
                 "max_cast_turn": 0.0, "max_cast_target": 0.0,
                 "max_cast_fight": 0.0, "initial_cooldown": 0.0,
                 "global_cooldown": 0.0, "min_cast_interval": 0.0,
                 "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
                 "heal_bonus": 0.0}
        while len(rows) < slots:
            rows.append(dict(empty))
        return rows[:slots]

    def _execute_resolver(self):
        """Resolver for `resolve_executed_effects`: `TouchData.by_spell`
        levels in the id order sorted in `__init__` (rank order -- see the
        note there). `getattr` because `slot` is called on constructor-less
        instances in the suite; absent the table, exec riders skip (counted
        by the helper, discarded here) rather than raising."""
        by_spell = getattr(self, "by_spell", None) or {}
        return lambda spell_id: by_spell.get(int(spell_id)) or []

    def _expanded_level(self, level: Dict[str, Any]) -> Dict[str, Any]:
        """Parent level with exec riders (792/793/1160/2160/2953) inlined, or the level itself
        when it carries no rider. Touch pricing then runs unchanged on the
        expanded effects: damage/heal sums in `slot`, `mechanic_columns`
        (raw NdS convention, same rows), summon ids. Parent ap/range stay
        the parent level's. Tier: NORMAL expansion (flag False), so a
        crit-only exec target contributes its crit list through the
        client's empty-normal fallback (spell 6061 via 6063). Touch prices
        no crit tier at all (pre-existing: `slot` sums the normal list),
        so crit-list exec rows in a parent crit list are not expanded
        here -- the live/mechanics-port crit pricing is the tiered path.
        Touch has no TB/TE tick columns either, so an exec tick
        contributes its duration/mechanic columns here but, like every
        touch TB row, no tick damage -- pre-existing touch residual, not
        exec-specific."""
        effects = (level or {}).get("effects") or []
        if not any(int(e.get("effectId") or e.get("effect_id") or -1)
                   in EXECUTE_SPELL_EFFECTS for e in effects if isinstance(e, dict)):
            return level
        expanded, _skipped = resolve_executed_effects(
            effects, self._execute_resolver(),
            parent_spell_id=level.get("spellId") or level.get("spell_id"),
            parent_level_id=level.get("id") if level.get("id") is not None
            else level.get("level_id"))
        return {**level, "effects": expanded}

    def _level_for(self, spell_id: int, grade: int = 1) -> Optional[Dict[str, Any]]:
        """The spell level the game actually casts: always the first one.

        Monster *grade* is a difficulty tier and spell level is a progression step; mapping
        one onto the other was my error, and it cost 55% of the corpus its enemy damage.
        The live client settles it: 999 of 999 observed monster casts in the player's own
        fight boards carried spell_level 1, including grade-2 and grade-3 monsters.
        """
        rows = self.by_spell.get(int(spell_id)) or []
        return rows[0] if rows else None

    def slot(self, level: Dict[str, Any], caster_level: Optional[float] = None,
             caster_max_hp: Optional[float] = None) -> Optional[Dict[str, Any]]:
        # Execute-spell riders (792/1160) inline first; everything below --
        # sums, mechanic columns, summon ids, retention -- prices the
        # expanded effect list exactly as a flat level.
        level = self._expanded_level(level)
        damage = 0.0
        damage_elem = [0.0] * 5
        heal = 0.0
        counts: Dict[str, float] = {}
        mechanics: set = set()
        # Steal / heal-over-time halves, priced apart from the instant lines
        # below exactly like the live adapter: timed effects are skipped for
        # the instant damage/heal (the `duration` continue), so a steal row
        # here is instant-only by construction and a TB/TE heal row arms a
        # tick instead of paying now. Strongest-per-element dominant for
        # steals; max-EV uniform-duration partition for HoT heals.
        steal_by_elem: Dict[str, float] = {}
        hot: Dict[str, Tuple[float, int]] = {}
        for trigger in ("TB", "TE"):
            part = [e for e in (level.get("effects") or [])
                    if int(e.get("effectId") or -1) in HEAL_EFFECT_IDS | {81}
                    and str(e.get("triggers") or "") == trigger]
            durations = {int(e.get("duration") or 0) for e in part}
            if part and len(durations) == 1 and next(iter(durations)) != 0:
                hot[trigger] = (max(_expected(e) for e in part),
                                next(iter(durations)))
        for effect in (level.get("effects") or []):
            effect_id = int(effect.get("effectId") or -1)
            kind = MECHANIC_BY_EFFECT.get(effect_id)
            if kind:
                mechanics.add(kind)
            # "Tue la cible" used to be written into the damage line as a 9,999 sentinel, because
            # nothing else in the simulator could express removal. `env.step` now applies the kill
            # column for real, so the sentinel is a lie twice over: the fight reads a 9,999-damage
            # spell (which kills anyway, so the mechanic column never mattered and an ablation of
            # every enemy mechanic changed 0 of 1,024 boards' final HP), and the observation shows a
            # network a boss's most decisive spell as a number 33x any real hit. The kill is the
            # `kill` column now, and the damage line stays whatever the client actually priced.
            if int(effect.get("duration") or 0) != 0:
                # Not this cast's instant damage/heal in the legacy pricing
                # below. TB/TE damage and 950/951 state rows also land here
                # (they are timed by definition); they are *not* dropped --
                # `mechanic_columns`/`partition_damage` below re-read them
                # into the tick/state columns and the retention predicate,
                # and tick spells get their instant repriced by partition.
                continue          # over-time buff, not this cast's damage or heal
            amount = _expected(effect)
            if effect_id in STEAL_ELEMENTS and amount > 0:
                elem_name = STEAL_ELEMENTS[effect_id]
                if amount > steal_by_elem.get(elem_name, 0.0):
                    steal_by_elem[elem_name] = amount
            if effect_id in HEAL_EFFECT_IDS or effect_id in (81,):
                heal += amount
                counts["HEAL"] = counts.get("HEAL", 0.0) + amount
            elif (effect_id in DAMAGE_KINDS or effect_id in ELEMENT_BY_EFFECT
                  or effect_id in STEAL_ELEMENTS):
                # Steal ids price their damage component here too (the
                # heal-back half rides `steal_damage` above): 91-95 arrive
                # via ELEMENT_BY_EFFECT, but the fixed Neutral steal 82 is
                # in neither map, so a pure-82 level priced no damage and
                # `slot` dropped it below. STEAL_ELEMENTS names its element.
                damage += amount
                element = (DAMAGE_KINDS.get(effect_id)
                           or (ELEMENT_BY_EFFECT.get(effect_id)
                               or ("steal", STEAL_ELEMENTS[effect_id].upper()))[1])
                counts[element] = counts.get(element, 0.0) + amount
                idx = ELEMENT_INDEX.get(str(element).lower())
                if idx is not None:
                    damage_elem[idx] += amount
        # `getattr`, not `self.vocab`: `slot` is called in the suite without the constructor (the
        # purity of the row builder is what is under test), and `mechanic_columns` classifies an
        # unknown effect id from the client's own fields when it has no vocabulary, which is the
        # same answer -- just not the cached one.
        # Shield points ride the shared mechanics pricing (explicit
        # SHIELD_EFFECTS ids; flat 1040 needs no ctx, %level/%HP read the
        # caster inputs -- `kit()` resolves them from the monster's grade,
        # a bare slot() falls back to the level's own minPlayerLevel for
        # %level and prices %HP at 0 rather than guessing an HP). Timed
        # shield effects price here even though the loop above skips
        # duration != 0 rows for damage/heal: a 1-turn shield is still the
        # cast's shield.
        columns = mechanic_columns(
            level, getattr(self, "vocab", None),
            caster_level=(caster_level if caster_level is not None
                          else level.get("minPlayerLevel")),
            caster_max_hp=caster_max_hp)
        # Steal / HoT halves priced apart above (instant steal EV + element,
        # TB/TE heal ticks); `mechanic_columns` now also carries the
        # duration-cut / dispel / roll-clamp / immunity / cooldown-mod
        # readings, which ride the same row spread below.
        steal_elem = max(steal_by_elem, key=steal_by_elem.get) if steal_by_elem else None
        columns["steal_damage"] = steal_by_elem[steal_elem] if steal_elem else 0.0
        columns["steal_element"] = ELEMENT_INDEX[steal_elem] if steal_elem else 0
        columns["triggered_start_of_turn_heal"] = hot.get("TB", (0.0, 0))[0]
        columns["triggered_end_of_turn_heal"] = hot.get("TE", (0.0, 0))[0]
        # Best-element 1200 amount + routed-heal components (BD mech
        # carriage, w49-bestelembd): the live `_best_component` /
        # `_heal_routing_component` rules -- strongest instant tier,
        # elem of the strongest routed row, 1109 percent points off
        # `diceNum` -- priced in THIS builder's NdS `_expected`
        # convention (its damage lines sum `_expected` per row; no
        # crit tier exists on this path, pre-existing). Heal bonus is
        # 0.0: no monster grade carries a `heals` stat (the live
        # ctx-less value). Timed (duration != 0) routed rows stay with
        # the HoT/tick columns above -- the routed tick-elem
        # reassignment is a live-path residual here, like every Touch
        # TB row. The four keys ride the `**columns` spread below for
        # every retained row, exactly like the steal pair.
        best_damage = 0.0
        routed_heal = None  # (amount, env element code), strongest tier
        heal_pct = 0.0
        for eff in (level.get("effects") or []):
            if int(eff.get("duration") or 0) != 0:
                continue
            eid = int(eff.get("effectId") or eff.get("effect_id") or -1)
            if eid == BEST_DAMAGE_EFFECT_ID:
                best_damage = max(best_damage, _expected(eff))
            elif eid in HEAL_ROUTED_ELEMENT:
                amt = _expected(eff)
                if amt > 0 and (routed_heal is None or amt > routed_heal[0]):
                    routed_heal = (amt, HEAL_ROUTED_ELEMENT[eid])
            elif eid in HEAL_PCT_EFFECTS:
                lo = int(eff.get("diceNum") or eff.get("dice_num") or 0)
                if lo < 10000:
                    heal_pct = max(heal_pct, float(lo))
        columns["best_damage"] = best_damage
        columns["heal_elem"] = float(routed_heal[1]) if routed_heal else 2.0
        columns["heal_pct"] = heal_pct
        columns["heal_bonus"] = 0.0
        if hot and "duration" not in columns:
            columns["duration"] = float(max(d for _v, d in hot.values()))
        # A summon writes its species id into `diceNum` and one entry per body into `diceSide`, so
        # five entries with the same id is five of the same creature. Carrying the ids here (and not
        # a resolved stat line) is deliberate: the grade that decides the creature's HP belongs to
        # the *summoner's* level, which only the generator knows.
        columns["summon_ids"] = [int(e.get("diceNum") or 0) for e in (level.get("effects") or [])
                                 if int(e.get("effectId") or 0) in SUMMON_EFFECTS]
        summoned = [i for i in columns["summon_ids"] if i > 0 and self.monster(i)]
        # TB/TE partition (mechanics.partition_damage, the live-adapter
        # semantics): a split level with a tick partition reprices the instant
        # from the I partition alone -- pure TB/TE therefore instants at 0,
        # never double-counted with its tick -- priced per-element tier-max
        # then dominant, element from the instant partition when it hits and
        # from the tick otherwise, exactly like `live_adapter._apply_triggered_split`.
        # A TB/TE level the partition refuses (duration <= 0, non-uniform tick
        # durations, TB+TE at distinct durations) falls back lumped: every
        # damage effect tier-maxed into the instant, ticks zero. Every other
        # spell keeps the legacy loop above bit-for-bit -- in particular a
        # non-triggered spell's `_expected` pricing is untouched, and a pure
        # I heal/buff with duration > 0 still drops (it has no tick/state
        # column to retain it by). Tick/state values themselves ride in
        # `columns` from `mechanic_columns`.
        split = partition_damage(level)
        # Per-element tick vectors for the pure-tick element override below,
        # from the same partition's by-element twin (identical guards and
        # pricing as `split`): a refused partition (lumped fallback) reads
        # zero here and its element rides `triggered_element` instead.
        vec_split = partition_damage_by_elem(level)
        tick_elem = {"TB": list(vec_split[1][0]) if vec_split and vec_split[1] else [0.0] * 5,
                     "TE": list(vec_split[2][0]) if vec_split and vec_split[2] else [0.0] * 5}
        tick = (split[1] or split[2]) if split else None
        triggered_element = None
        if split is not None and tick:
            instant = split[0]
            damage = instant[0]
            triggered_element = instant[1] if instant[0] > 0 else tick[1]
        elif split is None and has_triggered_damage(level):
            lumped = lumped_damage(level)
            damage = lumped[0]
            if lumped[0] > 0:
                triggered_element = lumped[1]
        # Positional kinds (glyph/trap 400/401/1091/402, teleport 4 + variants,
        # swap 8, carry 50, throw 51, bomb ops, triggers, dissipate, aura)
        # retain the slot too, via this module's own effect-id map: they get no
        # damage/heal line and no env physics (scalar-dist obs cannot express a
        # position or a zone), but the spell occupies its kit slot labelled
        # unmodelled instead of vanishing -- the summon pattern before physics.
        # TB/TE ticks and 950/951 state identity retain the slot the same way:
        # a pure poison instants at 0 and a state-only cast carries no damage
        # line, so without this both vanish from the kit (952 is in neither
        # map, so the notification row retains nothing, as live).
        # Pure routed heal (no classic heal line priced above) carries
        # its EV in `heal` so the cast can pay -- the live
        # `_apply_family_columns` repricing under its heal-if-no-damage
        # rule; the Touch guard `heal == 0` keeps classic summed heal
        # lines bit-exact (Touch sums heal rows, live maxes them).
        if damage <= 0.0 and heal <= 0.0 and routed_heal is not None:
            heal = routed_heal[0]
        has_mechanic = (any(columns[k] for k in ("kill", "push", "ap_delta", "mp_delta",
                                                  "duration_cut", "dispel_spell",
                                                  "dispel_all", "roll_clamp",
                                                  "immunity_spell", "cooldown_mod_spell",
                                                  "triggered_start_of_turn_heal",
                                                  "triggered_end_of_turn_heal",
                                                  # A priced steal component
                                                  # retains the slot (pure-82
                                                  # also prices damage above,
                                                  # so this is the belt: the
                                                  # steal half alone is a cast).
                                                  "steal_damage",
                                                  # Best-element 1200 /
                                                  # percent-heal halves:
                                                  # a pure 1200 or pure
                                                  # 1109 row retains the
                                                  # slot labelled, like
                                                  # the steal half (a
                                                  # pure routed flat heal
                                                  # retains via its
                                                  # repriced `heal` above).
                                                  "best_damage", "heal_pct",
                                                  "range_delta", "range_spell_delta",
                                                  "range_steal", "range_lock",
                                                  "teleport_kind", "swap", "carry",
                                                  "throw", "zone_kind", "aura"))
                        # Range retention is also by effect id, like the
                        # live `_CONDITION_IDS` retention: a caster-delta
                        # row gated to 0 by this level's rangeCanBeBoosted
                        # (shipped 136 rows all carry it False) still
                        # occupies its kit slot labelled unpriced instead
                        # of vanishing with its delta. The telezone family
                        # retains the same way (`TELEZONE_EFFECT_IDS`):
                        # a pure throw (51), bomb activate (1009), trigger
                        # (1025/1026), dissipate (2018/2019) or aura row
                        # has no damage/heal line and no Touch mechanic
                        # label above beyond the rows just added, and its
                        # `zone_damage` prices 0 on this NdS path (no
                        # resolver -- kind/radius/ref/`bomb_count` still
                        # ride `**columns`), so id retention is what keeps
                        # it labelled-unpriced instead of dropped.
                        or bool({int(e.get("effectId") or e.get("effect_id") or -1)
                                 for e in (level.get("effects") or [])
                                 if isinstance(e, dict)}
                                & (RANGE_EFFECT_IDS | TELEZONE_EFFECT_IDS))
                        or bool(summoned)
                        or bool(mechanics & {"glyph", "teleport", "swap", "carry",
                                             "throw", "bomb", "trigger_trap",
                                             "trigger_glyph", "dissipate", "aura"})
                        or bool(columns.get("triggered_start_of_turn")
                                or columns.get("triggered_end_of_turn"))
                        or bool(columns.get("state_add") or columns.get("state_remove"))
                        or bool(mechanics & {"state_add", "state_remove"})
                        # A priced 776 row retains the slot the same
                        # way (pure erosion rows carry no damage/heal
                        # line; timed rows skip the instant loop).
                        # Eroded-HP (1092-1096) and shield-splash
                        # (2850/2851) rows retain the same way.
                        or columns.get("erosion_pct", 0.0) > 0
                        or columns.get("eroded_pct", 0.0) > 0
                        or columns.get("splash_pct", 0.0) > 0
                        # A priced parry row (160-163) retains the same
                        # way: spell 2965 is pure 162 with a duration,
                        # so without this clause it would vanish from
                        # the kit the moment 162 stopped pricing as an
                        # ap_delta mechanic.
                        or columns.get("parry_ap", 0.0) != 0
                        or columns.get("parry_mp", 0.0) != 0
                        or columns.get("shield_points", 0.0) > 0
                        # A priced 2800-family multiplier row retains
                        # the slot the same way (pure-mult rows carry
                        # no damage/heal line): any nonzero channel
                        # delta on either side is a cast. Sentinel/zero
                        # rows price nothing in
                        # `multiplier_columns_for_effects` and drop, like
                        # a zero erosion/shield row. The vectors ride
                        # the `**columns` spread below.
                        or any(columns.get("mult_dealt") or [])
                        or any(columns.get("mult_received") or []))
        if damage <= 0.0 and heal <= 0.0 and not has_mechanic:
            return None
        if triggered_element is not None:
            element = triggered_element
        else:
            dominant = max(counts, key=counts.get) if counts else "NEUTRAL"
            element = 0 if dominant == "HEAL" else ELEMENT_INDEX.get(dominant.lower(), 0)
        if damage <= 0.0 and (any(tick_elem["TB"]) or any(tick_elem["TE"])):
            tick_vec = tick_elem["TB"] if any(tick_elem["TB"]) else tick_elem["TE"]
            element = max(range(5), key=lambda i: tick_vec[i])
        return {"ap": float(level.get("apCost") or 0),
                "mechanics": sorted(mechanics),
                "unmodelled": sorted(mechanics & UNMODELLED),
                "saturates_feature": damage > FEATURE_DAMAGE_CEILING,
                "rmin": float(level.get("minRange") or 0),
                "rmax": float(level.get("range") or 0),
                # `damage` was already the sum over every damage row (all
                # elements); `damage_elem` exposes that same sum split by
                # element (env order) so a corpus builder can price each
                # element against its own resistance. Kit ordering reads
                # `damage`, so it is unchanged by the split. Which rows
                # sum here is the Touch NdS convention `_expected` prices
                # (each duration-0 row is a component) -- unlike the live
                # graph's strongest-per-element tier rule.
                "damage": damage, "damage_elem": damage_elem,
                "heal": heal, "element": element,
                # target, and the mask's only two options are "some enemy in range" and "a friendly
                # actor". Reading it as friendly is the one that is true -- the cast ignores range
                # and lands on the caster's own side, which is what `env.step` then spends as
                # bodies. Left hostile instead, a 0-0 range summon would be uncastable, and the
                # mechanic would be typed, priced and never applied.
                # A pure shield row is caster-side (shipped masks 'a'/'C'):
                # ally-True makes it castable on self/allies in the env,
                # where the shield lands on the chosen target. Mixed
                # damage+shield rows stay hostile; env grants that shield
                # half to the caster.
                "ally": (heal > damage) or bool(summoned)
                        or (columns.get("shield_points", 0.0) > 0
                            and damage == 0.0 and heal == 0.0)
                        or (damage == 0.0
                            and (columns["triggered_start_of_turn_heal"] > 0
                                 or columns["triggered_end_of_turn_heal"] > 0))
                        # Pure caster-side range rows (positive caster delta,
                        # per-spell delta, lock toggle -- shipped masks
                        # `a`/`C`/`a,A`), mirroring live
                        # `_apply_range_columns`. A steal or a negative
                        # delta alone never flips (masks `A`).
                        or (damage == 0.0 and heal == 0.0
                            and (columns.get("range_delta", 0.0) > 0
                                 or columns.get("range_spell_delta", 0.0) != 0
                                 or columns.get("range_lock", 0.0) != 0))
                        # Pure positive dealt-multiplier rows (2800s,
                        # Exaltation shape), mirroring live
                        # `_apply_mult_columns`: a self-buff grant is
                        # cast on self/allies. Received-only and
                        # negative-dealt rows never flip -- victim-side
                        # debuffs keep their hostile flag.
                        or (damage == 0.0 and heal == 0.0
                            and any(v > 0
                                    for v in (columns.get("mult_dealt")
                                              or [])))
                        # Pure percent-heal (1109, no flat line): an
                        # ally cast, mirroring live's family-columns
                        # flip. A pure routed flat heal flips via its
                        # repriced `heal` above (`heal > damage`).
                        or (damage == 0.0 and heal == 0.0 and heal_pct > 0),
                # Boostability carriage, verbatim off the Touch level
                # (`rangeCanBeBoosted`): 1.0 unless the level explicitly
                # carries False (absent prices ungated, the mechanics
                # default). The range amounts themselves (`range_delta`
                # gated on this flag, `range_spell_delta`/`range_spell`,
                # `range_steal`, `range_lock`/`range_lock_spell`) ride the
                # `**columns` spread below.
                "range_can_boost": 0.0 if range_can_boost_of(level) is False
                else 1.0,
                # Shipped cast limits, carried verbatim off the Touch level
                # (`spelllevels_fr` camelCase, the same fields the graph
                # snake_cases); pricing/selection above is untouched. 0 --
                # and negative `globalCooldown` -- is unlimited to the env.
                # `minCastInterval` rides the same counter (see
                # `env.LIMIT_TABLES` for the client arithmetic).
                "max_cast_turn": float(level.get("maxCastPerTurn") or 0),
                "max_cast_target": float(level.get("maxCastPerTarget") or 0),
                "max_cast_fight": float(level.get("maxCastPerFight") or 0),
                "initial_cooldown": float(level.get("initialCooldown") or 0),
                "global_cooldown": float(level.get("globalCooldown") or 0),
                "min_cast_interval": float(level.get("minCastInterval") or 0),
                # The heal-over-time ally clause rides the `ally` entry above:
                # a pure HoT spell has no instant heal line (timed rows are
                # skipped above) but is still an ally cast -- it lands on the
                # ally it then ticks on.
                **columns}

    def spec(self, monster_id: int, grade_index: int = 0) -> Optional[Dict[str, Any]]:
        monster = self.monster(monster_id)
        if not monster or not self.grades(monster):
            return None
        grade = self.grades(monster)[min(grade_index, len(self.grades(monster)) - 1)]
        res = [int(grade.get(key) or 0) for key in
               ("neutralResistance", "earthResistance", "fireResistance",
                "waterResistance", "airResistance")]
        return {"level": int(grade.get("level") or 1),
                "hp": float(grade.get("lifePoints") or 1),
                "ap": float(grade.get("actionPoints") or 0),
                "mp": float(grade.get("movementPoints") or 0),
                "res": res, "pa_dodge": grade.get("paDodge"), "pm_dodge": grade.get("pmDodge"),
                "wisdom": grade.get("wisdom"), "boss": bool(monster.get("isBoss")),
                "name": monster.get("nameId"), "race": monster.get("race")}

    def levels_available(self, monster_id: int) -> int:
        monster = self.monster(monster_id) or {}
        return len(self.grades(monster))

    def monster_rows(self) -> List[Dict[str, Any]]:
        """The Touch table in the shape `build_dataset` already reads from the cache.

        The cache is the other game's community database, so the row keys differ; this is
        the one place that translates, and it keeps the generator's existing loop -- which
        indexes grades by level and clips raid-sized HP -- working on real data.
        """
        rows = []
        for monster in self.monsters.values():
            grades = []
            for grade in self.grades(monster):
                grades.append({
                    "grade": grade.get("grade"), "level": grade.get("level"),
                    "life_points": grade.get("lifePoints"),
                    "action_points": grade.get("actionPoints"),
                    "movement_points": grade.get("movementPoints"),
                    "neutral_res": grade.get("neutralResistance"),
                    "earth_res": grade.get("earthResistance"),
                    "fire_res": grade.get("fireResistance"),
                    "water_res": grade.get("waterResistance"),
                    "air_res": grade.get("airResistance"),
                    "fixed_res": 0, "pa_dodge": grade.get("paDodge"),
                    "pm_dodge": grade.get("pmDodge"), "wisdom": grade.get("wisdom"),
                    "grade_xp": grade.get("gradeXp")})
            if grades:
                rows.append({"id": int(monster["id"]), "name_en": monster.get("nameId"),
                             "name_fr": monster.get("nameId"), "is_boss": bool(monster.get("isBoss")),
                             "spells": monster.get("spells") or [], "grades": grades})
        return rows

    def _mechanics(self, level: Dict[str, Any]) -> set:
        out = set()
        for effect in (self._expanded_level(level).get("effects") or []):
            kind = MECHANIC_BY_EFFECT.get(int(effect.get("effectId") or -1))
            if kind:
                out.add(kind)
        return out

    def mechanics_of(self, monster_id: int) -> set:
        """Every mechanic kind this species' kit can put on the board.

        Reported even for spells the planner cannot execute yet (a summon is not a hit), so
        the corpus says what it does not model instead of quietly dropping it.
        """
        out = set()
        for spell_id in (self.monster(monster_id) or {}).get("spells") or []:
            level = self._level_for(spell_id)
            if level:
                out |= self._mechanics(level)
        return out

    def boss_levels(self) -> Dict[int, List[int]]:
        """Recommended dungeon level -> the boss species actually found in that dungeon.

        Dungeons and subareas are joined through the map ids both list. Without it a corpus
        of "bosses" means putting a 98,000 HP species in front of a level-12 team, which is
        not a hard fight but an arithmetic error.
        """
        subareas_by_map: Dict[int, List[Dict[str, Any]]] = {}
        for sub in self.subareas.values():
            for map_id in (sub.get("mapIds") or []):
                subareas_by_map.setdefault(int(map_id), []).append(sub)
        out: Dict[int, List[int]] = {}
        for dungeon in self.dungeons.values():
            species = set()
            for map_id in (dungeon.get("mapIds") or []):
                for sub in subareas_by_map.get(int(map_id), []):
                    species.update(int(s) for s in (sub.get("monsters") or []))
            level = int(dungeon.get("optimalPlayerLevel") or 0)
            bosses = sorted(s for s in species
                            if (self.monsters.get(str(s)) or {}).get("isBoss"))
            if level and bosses:
                out.setdefault(level, []).extend(b for b in bosses if b not in out[level])
        return out

    def summary(self) -> Dict[str, Any]:
        kits = [len(m.get("spells") or []) for m in self.monsters.values()]
        priced = sum(1 for m in self.monsters.values()
                     for sid in (m.get("spells") or [])
                     if self._level_for(sid, 1) and self.slot(self._level_for(sid, 1)))
        saturated = sum(1 for m in self.monsters.values()
                        for sid in (m.get("spells") or [])
                        for row in [self.slot(self._level_for(sid, 1) or {})]
                        if row and row.get("saturates_feature"))
        boss_ids = [int(m["id"]) for m in self.monsters.values() if m.get("isBoss")]
        mechanics: Dict[str, int] = {}
        for mid in boss_ids:
            for kind in self.mechanics_of(mid):
                mechanics[kind] = mechanics.get(kind, 0) + 1
        return {"monsters": len(self.monsters),
                "with_kit": sum(1 for k in kits if k),
                "bosses": sum(1 for m in self.monsters.values() if m.get("isBoss")),
                "grades": sum(len(m.get("grades") or []) for m in self.monsters.values()),
                "kit_slots_median": sorted(kits)[len(kits) // 2] if kits else 0,
                "kit_widest": max(kits) if kits else 0,
                "monster_spells_with_damage_or_heal": priced,
                "monster_spells_total": sum(kits),
                "effect_vocabulary": len(self.effects),
                "spells_beyond_the_damage_feature_ceiling": saturated,
                "boss_kits_over_4_spells": sum(1 for mid in boss_ids
                                               if len((self.monster(mid) or {}).get("spells") or []) > 4),
                "boss_mechanics": dict(sorted(mechanics.items(), key=lambda kv: -kv[1])),
                "dungeons_with_a_resolved_boss": len(self.boss_levels())}
