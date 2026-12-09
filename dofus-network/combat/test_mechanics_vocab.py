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
                                        classify_effect, encode_level)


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


if __name__ == "__main__":
    unittest.main()
