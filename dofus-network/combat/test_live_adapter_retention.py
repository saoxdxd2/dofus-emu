"""Kit retention: condition spells must not be evicted by plain top-4 damage."""

from __future__ import annotations

import unittest

from combat.encounter.live_adapter import FightAdapter, _spell_conditions
from combat.encounter.env import Config


class ConditionDetectionTests(unittest.TestCase):
    def test_kill_push_pull_summon_carry_conditions(self):
        for eid in (141, 5, 1041, 6, 1042, 181, 1011):
            with self.subTest(eid=eid):
                self.assertTrue(_spell_conditions({"effects": [{"effect_id": eid}]}))

    def test_damage_only_does_not(self):
        self.assertFalse(_spell_conditions({"effects": [{"effect_id": 98}, {"effect_id": 1}]}))
        self.assertFalse(_spell_conditions({"effects": []}))


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def test_a_condition_spell_fills_a_slot_behind_four_stronger_damage(self):
        """A kit with four stronger damage spells + one push: the push still reaches slot 4."""
        levels = cls_levels = list(self.adapter.levels.values())
        by_spell = {}
        for lv in levels:
            by_spell.setdefault(lv["spell_id"], []).append(lv)
        # pick a real condition-carrying spell from the shipped table
        cond_spell = next(sid for sid, lvs in by_spell.items() if any(_spell_conditions(lv) for lv in lvs))
        dmg_spells = []
        for sid, lvs in by_spell.items():
            if sid == cond_spell:
                continue
            rows = [lv for lv in lvs if (lv.get("min_player_level") or 0) <= 1]
            if not rows:
                continue
            dmg_spells.append(sid)
            if len(dmg_spells) == 4:
                break
        rows = self.adapter._rows_for_spell_ids(dmg_spells + [cond_spell], 1)
        kept = {r["spell_id"] for r in rows[:4]}
        self.assertIn(cond_spell, kept)


if __name__ == "__main__":
    unittest.main()
