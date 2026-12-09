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

from combat.encounter.mechanics import (KINDS, KIND_INDEX, MechanicVocabulary,
                                        classify_effect, crit_probability,
                                        encode_level, encode_official,
                                        lumped_damage, lumped_damage_by_elem,
                                        partition_damage,
                                        partition_damage_by_elem)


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


class MultiElementPortTests(unittest.TestCase):
    """By-element twins (w27): same maps/guards, every element kept. The
    synthetic levels mirror shipped spell 7669 (fire+air 8-10, critp 5,
    crit dice identical) and spell 1786's TB shape."""

    def test_steamy_shape_fire_plus_air(self):
        lv = {"crit_probability": 5, "effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}],
            "critical_effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}]}
        vec, elem, dmin, dmax = lumped_damage_by_elem(lv)
        self.assertAlmostEqual(9.0, vec[2])
        self.assertAlmostEqual(9.0, vec[4])
        self.assertAlmostEqual(18.0, sum(vec))
        self.assertEqual((8.0, 10.0), (dmin[2], dmax[2]))
        self.assertEqual(2, elem)
        # Dominant legacy port unchanged: 9.0.
        self.assertAlmostEqual(9.0, lumped_damage(lv)[0])
        # Partition twins agree on the instant vector.
        self.assertEqual((vec, elem, dmin, dmax),
                         partition_damage_by_elem(lv)[0])

    def test_crit_bonus_per_crit_element(self):
        # Bonus 10 at cp5: each element .95*9 + .05*(9+10) = 9.5 (client
        # adds criticalDamageBonus per elementary damage, script.js:87096).
        lv = {"crit_probability": 5, "effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}],
            "critical_effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}]}
        vec = lumped_damage_by_elem(lv, {"damage_critical": 10})[0]
        self.assertAlmostEqual(9.5, vec[2])
        self.assertAlmostEqual(9.5, vec[4])
        self.assertAlmostEqual(19.0, sum(vec))

    def test_multi_element_tb_partition_and_fallback_parity(self):
        lv = {"crit_probability": 0, "effects": [
            {"effect_id": 97, "dice_num": 10, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 99, "dice_num": 6, "dice_side": 6, "value": 0,
             "duration": 2, "triggers": "TB"},
            {"effect_id": 96, "dice_num": 4, "dice_side": 4, "value": 0,
             "duration": 2, "triggers": "TB"}]}
        instant, tb, te = partition_damage_by_elem(lv)
        self.assertEqual((0.0, 10.0, 0.0, 0.0, 0.0), instant[0])
        self.assertEqual(((0.0, 0.0, 6.0, 4.0, 0.0), 2, 2), tb)
        self.assertIsNone(te)
        # Fallback (trigger outside I/TB/TE): both ports refuse together.
        bad = dict(lv, effects=lv["effects"] + [
            {"effect_id": 97, "dice_num": 7, "dice_side": 7, "value": 0,
             "duration": 0, "triggers": "DP"}])
        self.assertIsNone(partition_damage(bad))
        self.assertIsNone(partition_damage_by_elem(bad))


if __name__ == "__main__":
    unittest.main()
