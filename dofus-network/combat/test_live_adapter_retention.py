"""Kit retention: condition spells must not be evicted by plain top-4 damage."""

from __future__ import annotations

import unittest

from combat.encounter.live_adapter import FightAdapter, _pick_level, _spell_conditions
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
        """A kit with four stronger damage spells + one condition spell: the
        condition spell still reaches the kit through the retention path.

        Retention does not live in `_rows_for_spell_ids`: that helper only
        sorts by (-damage, -heal, -condition) and returns every row, and
        `build`'s `apply_pins` truncation re-ranks the unpinned rest by
        damage alone -- so a condition spell's only tiebreak edge there
        never guarantees a slot (the pre-fix version of this test asserted
        exactly that top-4 and failed deterministically: spell 4 behind
        {3, 0, 19, 6}). The slot guarantee is `player_kit_pins` (here the
        utility pin: spell 4's expanded row grants `buff_mp`, one of the
        `_is_utility_effects` legs)
        fed as caller pins into `build`, whose player branch truncates
        via `apply_pins`. Asserted end-to-end: the pin list contains the
        condition spell, and the built kit keeps it plus the three
        strongest damage spells, displacing the weakest damage fill.
        """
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
        # The correct retention path: `player_kit_pins` over the same
        # level-1 picks `_rows_for_spell_ids` would price, passed as the
        # slot-0 caller pins `build` truncates with `apply_pins`.
        spells = [{"id": sid,
                   "spell_level_id": _pick_level(self.adapter.levels, sid, 1)["level_id"]}
                  for sid in dmg_spells + [cond_spell]]
        pins = self.adapter.player_kit_pins(spells)
        self.assertIn(cond_spell, pins)
        fighter = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                   "ap": 6, "mp": 3, "cell": 0}
        _spec, _tables, slot_spells, _grades = self.adapter.build(
            [fighter], spells, pins={0: pins})
        kept = slot_spells[0]
        self.assertEqual(self.adapter.cfg.spells, len(kept))
        self.assertIn(cond_spell, kept)
        ranked_dmg = [r["spell_id"] for r in
                      self.adapter._rows_for_spell_ids(dmg_spells, 1)]
        self.assertEqual({cond_spell, *ranked_dmg[:3]}, set(kept))
        self.assertNotIn(ranked_dmg[3], kept)


if __name__ == "__main__":
    unittest.main()
