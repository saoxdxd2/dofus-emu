"""Effect-vocabulary pins for `combat.encounter.mechanics.classify_effect`.

Steal ids 82 and 91-95 were typed `stat_up` (category=2, characteristic=0,
bonusType=0, no minus in the template) while the live adapter already priced
the element steals as damage. They now classify as `"damage"` -- the damage
component only; heal-back-to-caster is not modelled, and `KINDS` gains no
entry (feature width / checkpoint compatibility). Descriptions below are the
shipped `class_Effects` templates, copied verbatim.
"""

from __future__ import annotations

import unittest

from combat.encounter.mechanics import (EXECUTE_SPELL_EFFECTS, KINDS, KIND_INDEX,
                                        MechanicVocabulary, classify_effect,
                                        crit_probability, encode_level,
                                        encode_official, lumped_damage,
                                        partition_damage, resolve_executed_effects,
                                        resolve_executed_effects_framed,
                                        EXECUTE_DEFERRED_EFFECTS)


def _defn(eid, description):
    return {"id": eid, "descriptionId": description, "category": 2,
            "characteristic": 0, "bonusType": 0}


STEAL_DEFNS = {
    82: _defn(82, "#1{~1~2 to }#2 HP (fixed Neutral steal)"),
    91: _defn(91, "#1{~1~2 to }#2 (Water steal)"),
    92: _defn(92, "#1{~1~2 to }#2 (Earth steal)"),
    93: _defn(93, "#1{~1~2 to }#2 (Air steal)"),
    94: _defn(94, "#1{~1~2 to }#2 (Fire steal)"),
    95: _defn(95, "#1{~1~2 to }#2 (Neutral steal)"),
}
# element index in encode_level's default ("neutral","earth","fire","water","air")
STEAL_ELEMENT_INDEX = {82: 0, 91: 3, 92: 1, 93: 4, 94: 2, 95: 0}


class StealClassifyTests(unittest.TestCase):
    def test_each_steal_id_classifies_as_damage(self):
        for eid, defn in STEAL_DEFNS.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("damage", classify_effect(defn))

    def test_kinds_width_and_order_unchanged(self):
        # No appended "steal" kind: the feature layout is a checkpoint contract.
        self.assertEqual(18, len(KINDS))
        self.assertNotIn("steal", KINDS)
        self.assertEqual(0, KIND_INDEX["damage"])
        self.assertEqual(15, KIND_INDEX["stat_up"])

    def test_best_element_1200_stays_excluded_not_damage(self):
        # Pinned exclusion: "(best element)" resolves from the caster's stats,
        # which row-building does not carry -- see live_adapter's note. Typing
        # it damage here would let encode_level invent a neutral dominant.
        defn = _defn(1200, "#1{~1~2 to }#2 (best element)")
        self.assertNotEqual("damage", classify_effect(defn))

    def test_heal_wordings_classify_as_heal(self):
        self.assertEqual("heal", classify_effect(_defn(81, "#1{~1~2 to }#2 (HP restored)")))
        self.assertEqual("heal", classify_effect(_defn(143, "#1{~1~2 to }#2 (HP restored)")))


class StateClassifyTests(unittest.TestCase):
    """950 adds, 951 removes, 952 only *reports* a removal.

    Descriptions and characteristic/category are the shipped `class_Effects`
    rows. 952 ("#3 state deactivated", 98 shipped rows, 85 on state 56) was
    typed `state_add` by the generic `_STATE` regex; it is a notification the
    client prints when a state ends, so it is settled as `other` in
    `NAMED_KIND` (and on the official-text path, by the `deactivated`
    wording). The other regex-path state ids keep their typing: 806
    ("State - #1") and 2898/2900/2902/2904 ("#3 state") are adds, checked
    before touching anything -- only 952 is a notification.
    """

    @staticmethod
    def _state_defn(eid, description):
        return {"id": eid, "descriptionId": description, "category": 0,
                "characteristic": 71, "bonusType": 0}

    def test_950_adds_951_cleanses_952_is_other(self):
        self.assertEqual("state_add", classify_effect(
            self._state_defn(950, "#3 state")))
        self.assertEqual("cleanse", classify_effect(
            self._state_defn(951, "Removes the #3 state")))
        self.assertEqual("other", classify_effect(
            self._state_defn(952, "#3 state deactivated")))

    def test_other_regex_path_state_ids_stay_state_add(self):
        cases = {806: "State - #1", 2898: "#3 state", 2900: "#3 state",
                 2902: "#3 state", 2904: "#3 state"}
        for eid, text in cases.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("state_add", classify_effect(
                    self._state_defn(eid, text)))

    def test_kinds_layout_unchanged_by_952(self):
        self.assertEqual(18, len(KINDS))
        self.assertEqual(5, KIND_INDEX["state_add"])
        self.assertEqual(17, KIND_INDEX["other"])

    def test_official_deactivated_wording_is_other_not_state_add(self):
        spell = {"levels": [{
            "ap_cost": 3, "max_range": 4,
            "normal_effects": [{"text": "Invulnerable state deactivated"},
                               {"text": "Applies the Weird state"}]}]}
        rec = encode_official(spell)
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["state_add"]])


class StealEncodeLevelTests(unittest.TestCase):
    def _vocab(self):
        return MechanicVocabulary({str(eid): d for eid, d in STEAL_DEFNS.items()})

    def test_steal_level_counts_damage_not_stat_up(self):
        level = {"apCost": 3, "minRange": 1, "range": 4, "effects": [
            {"effectId": 91, "diceNum": 2, "diceSide": 6, "value": 0,
             "duration": 0, "delay": 0, "targetMask": "A"}]}
        rec = encode_level(level, self._vocab())
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["damage"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["stat_up"]])
        self.assertGreater(rec["damage"], 0.0)
        # Water steal: per-element amount lands on water, dominant is water.
        self.assertGreater(rec["per_element"][3], 0.0)
        self.assertEqual(3, rec["element"])

    def test_fixed_neutral_steal_82_counts_damage(self):
        level = {"apCost": 2, "minRange": 1, "range": 2, "effects": [
            {"effectId": 82, "diceNum": 1, "diceSide": 20, "value": 0,
             "duration": 4, "delay": 0, "targetMask": "A"}]}
        rec = encode_level(level, self._vocab())
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["damage"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["stat_up"]])
        self.assertGreater(rec["per_element"][0], 0.0)
        self.assertEqual(0, rec["element"])


class Summon1008ClassifyTests(unittest.TestCase):
    """Effect 1008's shipped `class_Effects` text is "Summons #1" -- identical
    to 181 and 1011 -- so it classifies as `summon` via `NAMED_KIND`, at the
    existing `summon` slot (`KINDS` width/order unchanged). Its shipped rows
    carry a species id in `diceNum` (e.g. spell 2796 level 18253: 1008,
    diceNum 3113), which `encode_level` collects into `summon_ids` exactly as
    it does for 181/1011. 180 ("Creates a double of the caster") and 405
    ("Kills and replaces with a summon") are different texts and stay out.
    """

    @staticmethod
    def _summon_defn(eid):
        return {"id": eid, "descriptionId": "Summons #1", "category": 0,
                "characteristic": 0, "bonusType": 0}

    def test_1008_classifies_as_summon_like_181_and_1011(self):
        for eid in (181, 1011, 1008):
            with self.subTest(effect_id=eid):
                self.assertEqual("summon", classify_effect(self._summon_defn(eid)))

    def test_kinds_layout_unchanged_by_1008(self):
        self.assertEqual(18, len(KINDS))
        self.assertEqual(3, KIND_INDEX["summon"])

    def test_encode_level_collects_1008_species_into_summon_ids(self):
        vocab = MechanicVocabulary(
            {str(eid): self._summon_defn(eid) for eid in (181, 1011, 1008)})
        level = {"apCost": 3, "minRange": 1, "range": 1, "effects": [
            {"effectId": 1008, "diceNum": 3113, "diceSide": 1, "value": 0,
             "duration": 0, "delay": 0, "targetMask": "a,A"}]}
        rec = encode_level(level, vocab)
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["summon"]])
        self.assertEqual([3113], rec["summon_ids"])


class CritProbabilitySeamTests(unittest.TestCase):
    """Mechanics-side crit seam (synthetic labelled levels): scout formula
    `p = 0 if cp == 0 else clamp(cp + critical_hit_bonus, 1, 100)/100`.
    This mirrors `live_adapter._crit_probability`; a stat term enters only
    through `caster_ctx`, and wisdom/damage_critical never move `p`."""

    def test_cp_read_from_either_key_spelling(self):
        self.assertEqual(0.05, crit_probability({"crit_probability": 5}))
        self.assertEqual(0.05, crit_probability({"criticalHitProbability": 5}))

    def test_bonus_adds_and_clamps(self):
        self.assertEqual(0.15, crit_probability(
            {"crit_probability": 5}, {"critical_hit": 10}))
        self.assertEqual(1.0, crit_probability(
            {"crit_probability": 95}, {"critical_hit": 10}))
        self.assertEqual(0.01, crit_probability(
            {"crit_probability": 5}, {"critical_hit": -10}))

    def test_cp0_stays_zero_with_bonus(self):
        self.assertEqual(0.0, crit_probability(
            {"crit_probability": 0}, {"critical_hit": 10}))

    def test_damage_critical_and_wisdom_do_not_move_p(self):
        self.assertEqual(0.05, crit_probability(
            {"crit_probability": 5},
            {"damage_critical": 4, "wisdom": 180}))

    def test_partition_port_blends_crit_mixed_level(self):
        # Synthetic labelled I+TB with crit lists: instant blends cp50
        # (20 -> 30 crit = 25), TB tick blends (10 -> 20 crit = 15).
        lv = {"crit_probability": 50,
              "effects": [
                  {"effect_id": 99, "dice_num": 20, "dice_side": 20,
                   "value": 0, "duration": 0, "triggers": "I"},
                  {"effect_id": 99, "dice_num": 10, "dice_side": 10,
                   "value": 0, "duration": 2, "triggers": "TB"}],
              "critical_effects": [
                  {"effect_id": 99, "dice_num": 30, "dice_side": 30,
                   "value": 0, "duration": 0, "triggers": "I"},
                  {"effect_id": 99, "dice_num": 20, "dice_side": 20,
                   "value": 0, "duration": 2, "triggers": "TB"}]}
        self.assertEqual(((25.0, 2, 25.0, 25.0), (15.0, 2, 2), None),
                         partition_damage(lv))
        # Lumped dominant blends per element across tiers: fire normal
        # tier 20, crit tier 30 -> 25.
        self.assertEqual((25.0, 2, 25.0, 25.0), lumped_damage(lv))


def _jsonl_eff(eid, lo, hi, duration=0, triggers="I", value=0):
    return {"effect_id": eid, "dice_num": lo, "dice_side": hi, "value": value,
            "duration": duration, "triggers": triggers}


def _raw_eff(eid, num, side, duration=0, triggers="I", value=0):
    return {"effectId": eid, "diceNum": num, "diceSide": side, "value": value,
            "duration": duration, "triggers": triggers}


class ExecuteSpellResolutionTests(unittest.TestCase):
    """Synthetic (labelled) 792/1160 expansion: `resolve_executed_effects`.

    Resolver levels are plain dicts in client rank order (the stored order
    both adapters supply; ordering proof against the shipped tables is in
    `test_live_adapter_mech.ExecuteSpellTests`). Parent spell 7001 executes
    spell 7002; 7002's ranks differ so rank selection is observable.
    """

    def setUp(self):
        self.levels = {
            7001: [{"level_id": 9001, "spell_id": 7001, "effects": [
                _jsonl_eff(1160, 7002, 2, value=999)]}],
            7002: [
                {"level_id": 9011, "spell_id": 7002, "effects": [
                    _jsonl_eff(99, 10, 10)]},
                {"level_id": 9012, "spell_id": 7002, "effects": [
                    _jsonl_eff(99, 20, 20), _jsonl_eff(97, 4, 6, duration=2,
                                                       triggers="TB")]}],
        }
        self.resolver = lambda sid: self.levels.get(int(sid)) or []

    def test_exec_ids_are_792_and_1160(self):
        # w36 siblings: 793/2160/2953/1017 expandable, 2873 deferred (symmetry).
        self.assertTrue({792, 1160, 793, 2160, 2953, 1017, 2873} <= set(EXECUTE_SPELL_EFFECTS))
        self.assertIn(2873, EXECUTE_DEFERRED_EFFECTS)

    def test_rank2_picks_second_level_and_value_is_ignored(self):
        parent = self.levels[7001][0]["effects"]
        expanded, skipped = resolve_executed_effects(
            parent, self.resolver, parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual(parent + self.levels[7002][1]["effects"], expanded)

    def test_rank1_picks_first_level_raw_key_convention(self):
        parent = [_raw_eff(792, 7002, 1)]
        raw_levels = {7002: [
            {"id": 9011, "spellId": 7002, "effects": [_raw_eff(99, 2, 6)]},
            {"id": 9012, "spellId": 7002, "effects": [_raw_eff(99, 4, 6)]}]}
        expanded, skipped = resolve_executed_effects(
            parent, lambda sid: raw_levels.get(int(sid)) or [])
        self.assertEqual(0, skipped)
        self.assertEqual(parent + raw_levels[7002][0]["effects"], expanded)

    def test_recursion_appends_depth_two_in_encounter_order(self):
        levels = {
            7001: [{"level_id": 9001, "effects": [_jsonl_eff(1160, 7002, 1)]}],
            7002: [{"level_id": 9011, "effects": [
                _jsonl_eff(99, 5, 5), _jsonl_eff(792, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 7, 7)]}],
        }
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], lambda s: levels.get(int(s)) or [],
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual([1160, 99, 792, 97],
                         [e["effect_id"] for e in expanded])

    def test_sibling_branches_expand_independently(self):
        # Path chain, not a global visited set: two identical execs both land.
        parent = [_jsonl_eff(792, 7002, 1), _jsonl_eff(792, 7002, 1)]
        expanded, skipped = resolve_executed_effects(
            parent, self.resolver, parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual(4, len(expanded))

    def test_cycle_same_level_stops_and_counts(self):
        # A(rank1) -> B(rank1) -> A(rank1): B lands, the A re-entry stops.
        levels = {
            7001: [{"level_id": 9001, "effects": [_jsonl_eff(1160, 7002, 1)]}],
            7002: [{"level_id": 9011, "effects": [
                _jsonl_eff(99, 5, 5), _jsonl_eff(1160, 7001, 1)]}],
        }
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], lambda s: levels.get(int(s)) or [],
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(1, skipped)
        self.assertEqual([1160, 99, 1160], [e["effect_id"] for e in expanded])

    def test_self_exec_distinct_rank_expands_same_rank_stops(self):
        # Level-node identity, not spell identity (spell 630 shipped shape):
        # rank1 -> rank2 expands; rank1 -> rank1 contributes nothing twice.
        levels = {7001: [
            {"level_id": 9001, "effects": [_jsonl_eff(792, 7001, 2)]},
            {"level_id": 9002, "effects": [_jsonl_eff(93, 25, 25)]}]}
        resolver = lambda s: levels.get(int(s)) or []
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], resolver,
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual((0, 2), (skipped, len(expanded)))
        levels[7001][0]["effects"] = [_jsonl_eff(792, 7001, 1)]
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], resolver,
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual((1, 1), (skipped, len(expanded)))

    def test_spell_id_only_root_blocks_any_self_exec(self):
        expanded, skipped = resolve_executed_effects(
            [_jsonl_eff(792, 7001, 2)], self.resolver, parent_spell_id=7001)
        self.assertEqual((1, 1), (skipped, len(expanded)))

    def test_anomalies_skip_and_count(self):
        cases = [
            _jsonl_eff(792, 7002, 0),    # rank 0
            _jsonl_eff(1160, 7002, 3),   # rank past the 2-level list
            _jsonl_eff(1160, 7999, 1),   # unknown executed spell
            _jsonl_eff(1160, 0, 1),      # no executed spell id
        ]
        for eff in cases:
            with self.subTest(eff=eff):
                expanded, skipped = resolve_executed_effects(
                    [eff], self.resolver, parent_spell_id=7001,
                    parent_level_id=9001)
                self.assertEqual(([eff], 1), (expanded, skipped))

    def test_partition_and_lumped_expand_only_with_resolver(self):
        lv = {"spell_id": 7001, "level_id": 9001, "crit_probability": 0,
              "effects": [_jsonl_eff(99, 10, 10), _jsonl_eff(1160, 7002, 2)]}
        # No resolver: parent alone (instant 10, no tick) -- and the exec
        # rows in rank test above prove the same levels with a resolver.
        self.assertEqual(((10.0, 2, 10.0, 10.0), None, None),
                         partition_damage(lv))
        # Rank2: fire 20 instant tier wins; exec earth TB 4-6 dur2 arms.
        self.assertEqual(((20.0, 2, 20.0, 20.0), (5.0, 1, 2), None),
                         partition_damage(lv, level_resolver=self.resolver))
        self.assertEqual((20.0, 2, 20.0, 20.0),
                         lumped_damage(lv, level_resolver=self.resolver))

    def test_crit_tier_selects_crit_lists_and_propagates(self):
        # Crit-in-crit (synthetic, labelled): A crit exec -> B; B crit
        # exec -> C. At flag True both levels contribute CRIT lists; the
        # same parent crit list at flag False contributes normal lists.
        levels = {
            7002: [{"level_id": 9011, "effects": [
                        _jsonl_eff(99, 5, 5), _jsonl_eff(1160, 7003, 1)],
                      "critical_effects": [
                        _jsonl_eff(99, 9, 9), _jsonl_eff(1160, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 3, 3)],
                    "critical_effects": [_jsonl_eff(97, 7, 7)]}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        parent_crit = [_jsonl_eff(1160, 7002, 1)]
        crit_exp, sk = resolve_executed_effects(
            parent_crit, resolver, critical=True)
        self.assertEqual(0, sk)
        self.assertEqual([1160, 99, 1160, 97],
                         [e["effect_id"] for e in crit_exp])
        self.assertEqual([(99, 9), (97, 7)],
                         [(e["effect_id"], e["dice_num"])
                          for e in crit_exp if e["effect_id"] in (97, 99)])
        norm_exp, sk = resolve_executed_effects(
            parent_crit, resolver, critical=False)
        self.assertEqual(0, sk)
        self.assertEqual([(99, 5), (97, 3)],
                         [(e["effect_id"], e["dice_num"])
                          for e in norm_exp if e["effect_id"] in (97, 99)])

    def test_crit_flag_drops_when_crit_list_empty(self):
        # B has no crit list: crit-tier expansion falls back to B normal
        # and the flag drops, so nested C contributes NORMAL, not crit.
        levels = {
            7002: [{"level_id": 9011, "critical_effects": [],
                    "effects": [_jsonl_eff(1160, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 3, 3)],
                    "critical_effects": [_jsonl_eff(97, 7, 7)]}],
        }
        expanded, sk = resolve_executed_effects(
            [_jsonl_eff(1160, 7002, 1)], lambda s: levels.get(int(s)) or [],
            critical=True)
        self.assertEqual(0, sk)
        self.assertEqual([(97, 3)],
                         [(e["effect_id"], e["dice_num"])
                          for e in expanded if e["effect_id"] == 97])

    def test_empty_normal_fallback_both_tiers(self):
        # Target normal empty, crit present: BOTH flags select crit list
        # (client 86215 empty-normal clause) -- spell 6061/6063 shape.
        levels = {7002: [{"level_id": 9011, "effects": [],
                           "critical_effects": [_jsonl_eff(98, 17, 19)]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for critical in (False, True):
            with self.subTest(critical=critical):
                expanded, sk = resolve_executed_effects(
                    [_jsonl_eff(1160, 7002, 1)], resolver, critical=critical)
                self.assertEqual(0, sk)
                self.assertEqual([1160, 98],
                                 [e["effect_id"] for e in expanded])

    def test_partition_crit_tier_prices_exec_crit_list(self):
        # Parent normal instant 10 (no exec row); parent crit list carries
        # 20 plus exec -> B whose crit list is 40 (normal 30). Crit tier
        # selection blends 0.5*10 + 0.5*max(20,40) = 25; normal-list or
        # unexpanded crit blends would give 20 / 15 respectively.
        levels = {7002: [{"level_id": 9011, "spell_id": 7002,
                           "effects": [_jsonl_eff(99, 30, 30)],
                           "critical_effects": [_jsonl_eff(99, 40, 40)]}]}
        lv = {"spell_id": 7001, "level_id": 9001, "crit_probability": 50,
              "effects": [_jsonl_eff(99, 10, 10)],
              "critical_effects": [_jsonl_eff(99, 20, 20),
                                   _jsonl_eff(1160, 7002, 1)]}
        resolver = lambda s: levels.get(int(s)) or []
        self.assertEqual(((15.0, 2, 15.0, 15.0), None, None),
                         partition_damage(lv))
        self.assertEqual(((25.0, 2, 25.0, 25.0), None, None),
                         partition_damage(lv, level_resolver=resolver))
        self.assertEqual((25.0, 2, 25.0, 25.0),
                         lumped_damage(lv, level_resolver=resolver))

    def test_encode_level_counts_exec_kinds_with_resolver(self):
        vocab = MechanicVocabulary({"181": {
            "id": 181, "descriptionId": "Summons #1", "category": 0,
            "characteristic": 0, "bonusType": 0}})
        lv = {"spellId": 7001, "id": 9001, "effects": [_raw_eff(1160, 7002, 1)]}
        raw_resolver = lambda sid: {
            7002: [{"id": 9011, "spellId": 7002,
                    "effects": [_raw_eff(181, 3613, 1)]}]}.get(int(sid)) or []
        rec = encode_level(lv, vocab, level_resolver=raw_resolver)
        self.assertEqual([3613], rec["summon_ids"])
        rec_plain = encode_level(lv, vocab)
        self.assertEqual([], rec_plain["summon_ids"])



    def test_sibling_exec_frames_793_2160_2953_normal(self):
        # 793 WITH_ANIMATION = 792 frame (target-as-caster) but row lands on
        # normal list (not inverted); 2160/2953 collapse to 1160 normal frame.
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            expanded, inv, skipped = resolve_executed_effects_framed(
                parent, resolver, parent_spell_id=1, parent_level_id=1)
            self.assertEqual(0, skipped, eid)
            self.assertEqual([], inv, eid)
            self.assertEqual([eid, 99], [e["effect_id"] for e in expanded], eid)
            exp2, sk2 = resolve_executed_effects(parent, resolver)
            self.assertEqual([eid, 99], [e["effect_id"] for e in exp2], eid)
            self.assertEqual(0, sk2, eid)

    def test_1017_inverted_self_damage_excluded_from_normal(self):
        # 1017 exec target = parent caster: subtree goes to inverted list,
        # NOT into normal expanded (so no double-count as target damage).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 12, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        expanded, inv, skipped = resolve_executed_effects_framed(
            parent, resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, skipped)
        self.assertEqual([1017], [e["effect_id"] for e in expanded])
        self.assertEqual([99], [e["effect_id"] for e in inv])
        # legacy helper must also exclude inverted rows
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual([1017], [e["effect_id"] for e in exp2])
        self.assertEqual(0, sk2)

    def test_1017_nested_frame_composition(self):
        # 1017->1160: normal inside inverted stays inverted (victim still caster).
        # 1017->1017: double invert returns to normal list.
        levels = {
            10: [{"level_id": 100, "spell_id": 10,
                  "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            30: [{"level_id": 300, "spell_id": 30,
                  "effects": [{"effect_id": 1160, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            31: [{"level_id": 310, "spell_id": 31,
                  "effects": [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        exp, inv, sk = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 30, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk)
        self.assertEqual([1017], [e["effect_id"] for e in exp])  # only the exec row itself
        self.assertEqual([1160, 99], [e["effect_id"] for e in inv])  # nested stays inverted

        exp2, inv2, sk2 = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 31, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk2)
        # double-invert: damage returns to normal list; inner exec marker was
        # encountered while walking the inverted subtree so it sits in inv.
        self.assertEqual([1017, 99], [e["effect_id"] for e in exp2])
        self.assertEqual([1017], [e["effect_id"] for e in inv2])

    def test_2873_deferred_counted_not_expanded(self):
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 2873, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        exp, inv, sk = resolve_executed_effects_framed(parent, resolver)
        self.assertEqual(1, sk)
        self.assertEqual([2873], [e["effect_id"] for e in exp])
        self.assertEqual([], inv)
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual(1, sk2)
        self.assertEqual([2873], [e["effect_id"] for e in exp2])

    def test_sibling_crit_propagation(self):
        # Crit flag propagates into exec target (same as 792/1160).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": [{"effect_id": 99, "dice_num": 50, "dice_side": 0,
                                              "value": 0, "duration": 0, "raw_zone": ""}]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953, 1017):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            exp, inv, sk = resolve_executed_effects_framed(
                parent, resolver, critical=True)
            # find the damage row
            rows = inv if eid == 1017 else exp
            dmg = [e for e in rows if e.get("effect_id") == 99]
            self.assertEqual(1, len(dmg), eid)
            self.assertEqual(50, dmg[0]["dice_num"], eid)



    def test_sibling_exec_frames_793_2160_2953_normal(self):
        # 793 WITH_ANIMATION = 792 frame (target-as-caster) but row lands on
        # normal list (not inverted); 2160/2953 collapse to 1160 normal frame.
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            expanded, inv, skipped = resolve_executed_effects_framed(
                parent, resolver, parent_spell_id=1, parent_level_id=1)
            self.assertEqual(0, skipped, eid)
            self.assertEqual([], inv, eid)
            self.assertEqual([eid, 99], [e["effect_id"] for e in expanded], eid)
            exp2, sk2 = resolve_executed_effects(parent, resolver)
            self.assertEqual([eid, 99], [e["effect_id"] for e in exp2], eid)
            self.assertEqual(0, sk2, eid)

    def test_1017_inverted_self_damage_excluded_from_normal(self):
        # 1017 exec target = parent caster: subtree goes to inverted list,
        # NOT into normal expanded (so no double-count as target damage).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 12, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        expanded, inv, skipped = resolve_executed_effects_framed(
            parent, resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, skipped)
        self.assertEqual([1017], [e["effect_id"] for e in expanded])
        self.assertEqual([99], [e["effect_id"] for e in inv])
        # legacy helper must also exclude inverted rows
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual([1017], [e["effect_id"] for e in exp2])
        self.assertEqual(0, sk2)

    def test_1017_nested_frame_composition(self):
        # 1017->1160: normal inside inverted stays inverted (victim still caster).
        # 1017->1017: double invert returns to normal list.
        levels = {
            10: [{"level_id": 100, "spell_id": 10,
                  "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            30: [{"level_id": 300, "spell_id": 30,
                  "effects": [{"effect_id": 1160, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            31: [{"level_id": 310, "spell_id": 31,
                  "effects": [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        exp, inv, sk = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 30, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk)
        self.assertEqual([1017], [e["effect_id"] for e in exp])  # only the exec row itself
        self.assertEqual([1160, 99], [e["effect_id"] for e in inv])  # nested stays inverted

        exp2, inv2, sk2 = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 31, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk2)
        # double-invert: damage returns to normal list; inner exec marker was
        # encountered while walking the inverted subtree so it sits in inv.
        self.assertEqual([1017, 99], [e["effect_id"] for e in exp2])
        self.assertEqual([1017], [e["effect_id"] for e in inv2])

    def test_2873_deferred_counted_not_expanded(self):
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 2873, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        exp, inv, sk = resolve_executed_effects_framed(parent, resolver)
        self.assertEqual(1, sk)
        self.assertEqual([2873], [e["effect_id"] for e in exp])
        self.assertEqual([], inv)
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual(1, sk2)
        self.assertEqual([2873], [e["effect_id"] for e in exp2])

    def test_sibling_crit_propagation(self):
        # Crit flag propagates into exec target (same as 792/1160).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": [{"effect_id": 99, "dice_num": 50, "dice_side": 0,
                                              "value": 0, "duration": 0, "raw_zone": ""}]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953, 1017):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            exp, inv, sk = resolve_executed_effects_framed(
                parent, resolver, critical=True)
            # find the damage row
            rows = inv if eid == 1017 else exp
            dmg = [e for e in rows if e.get("effect_id") == 99]
            self.assertEqual(1, len(dmg), eid)
            self.assertEqual(50, dmg[0]["dice_num"], eid)


if __name__ == "__main__":
    unittest.main()
