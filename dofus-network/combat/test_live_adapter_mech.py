"""Spell-condition extraction from `spells.jsonl` format + repo effects vocabulary.

Pinned against real shipped spells, not synthetic effects, because the mismatch
this guards against is precisely a *format* drift: raw D2O `diceNum/diceSide`
NdS vs repo `dice_num/dice_side` roll-min/max, camelCase vs snake_case keys,
vocabulary present in `class_Effects.json`. Numbers below were read off the
shipped tables and cross-checked by hand.
"""

from __future__ import annotations

import unittest

from combat.encounter.live_adapter import (FightAdapter, _mechanic_vocab,
                                           mechanic_columns_jsonl,
                                           triggered_start_of_turn)
from combat.encounter.env import Config

KILL_SPELL = 186      # kill id 141
PUSH_SPELL = 63       # push id 5
PULL_SPELL = 288
AP_LOSS_SPELL = 203   # ap_loss id 101
MP_LOSS_SPELL = 244   # mp_loss id 127
AP_GAIN_SPELL = 577   # ap_gain id 84 (+ ap_gain; avoid other conditions)
MP_GAIN_SPELL = 194   # mp_gain id 77 (+ others; check individual keys)
POISON_SPELL = 66     # Sram "Poison insidieux" / "Insidious Poison"
POISON_LEVEL = 326    # effect 98, triggers TB, duration 2, dice 3-4
POISONING_SPELL = 219  # second shipped TB vector
POISONING_LEVEL = 1091  # effect 97, triggers TB, duration 3, dice 5-5
IMMEDIATE_SPELL = 202  # "Gobball Bite", effect 100, duration 0
IMMEDIATE_LEVEL = 1006

MECH_TABLES = ("spell_kill", "spell_push", "spell_ap_delta", "spell_mp_delta",
               "spell_duration")


def level_for(adapter, spell_id, ref_level=1):
    cands = [lv for lv in adapter.levels.values() if lv["spell_id"] == spell_id]
    if not cands:
        return None
    elig = [lv for lv in cands if (lv.get("min_player_level") or 0) <= ref_level]
    return (max(elig, key=lambda x: x.get("min_player_level") or 0) if elig else cands[0])


class MechanicColumnsJsonlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def cols(self, spell_id):
        lv = level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return mechanic_columns_jsonl(lv)

    def test_kill_spell_sets_kill(self):
        self.assertEqual(1.0, self.cols(KILL_SPELL)["kill"])

    def test_push_spell_positive_amount(self):
        self.assertEqual(2.0, self.cols(PUSH_SPELL)["push"])

    def test_ap_loss_is_negative_and_duration_kept(self):
        got = self.cols(AP_LOSS_SPELL)
        self.assertLess(got["ap_delta"], 0)
        self.assertGreater(got["duration"], 0)

    def test_mp_loss_is_negative(self):
        got = self.cols(MP_LOSS_SPELL)
        self.assertLess(got["mp_delta"], 0)

    def test_roll_mean_min_max(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 101, "dice_num": 1, "dice_side": 2, "value": 0, "duration": 1}]},
            self.adapter_levels_vocab())
        self.assertEqual(-1.5, got["ap_delta"])

    def adapter_levels_vocab(self):
        from combat.encounter.live_adapter import _mechanic_vocab
        return _mechanic_vocab()

    def test_dice_side_zero_means_max_equals_min(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 5, "dice_num": 2, "dice_side": 0, "value": 0, "duration": 0}]},
            self.adapter_levels_vocab())
        self.assertEqual(2.0, got["push"])

    def test_unknown_effect_id_is_inert(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 999999, "dice_num": 5, "dice_side": 5, "value": 5}]},
            self.adapter_levels_vocab())
        self.assertEqual({"kill": 0.0, "push": 0.0, "ap_delta": 0.0,
                          "mp_delta": 0.0, "duration": 0.0}, got)


class FightAdapterMechEmissionTests(unittest.TestCase):
    def single_player_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def mech_values(self, spell_id, table_key, column):
        tables, lv = self.single_player_tables(spell_id)
        expected = mechanic_columns_jsonl(lv, _mechanic_vocab())[column]
        got = float(tables[table_key][0, 0, 0])
        self.assertEqual(expected, got)
        return got

    def test_pushed_spell_63_emits_player_push(self):
        self.assertGreater(self.mech_values(PUSH_SPELL, "spell_push", "push"), 0.0)
        self.assertEqual(2.0, self.mech_values(PUSH_SPELL, "spell_push", "push"))

    def test_pulled_spell_288_emits_player_pull(self):
        tables, lv = self.single_player_tables(PULL_SPELL)
        self.assertEqual(-2.0, mechanic_columns_jsonl(lv, _mechanic_vocab())["push"])
        self.assertEqual(-2.0, float(tables["spell_push"][0, 0, 0]))

    def test_kill_spell_186_emits_player_kill(self):
        self.assertEqual(1.0, self.mech_values(KILL_SPELL, "spell_kill", "kill"))

    def test_ap_spell_203_emits_player_ap_delta(self):
        self.assertLess(self.mech_values(AP_LOSS_SPELL, "spell_ap_delta", "ap_delta"), 0.0)

    def test_mp_spell_244_emits_player_mp_delta(self):
        self.assertLess(self.mech_values(MP_LOSS_SPELL, "spell_mp_delta", "mp_delta"), 0.0)

    def test_ap_gain_spell_577_emits_player_ap_gain(self):
        self.assertGreater(self.mech_values(AP_GAIN_SPELL, "spell_ap_delta", "ap_delta"), 0.0)

    def test_mp_gain_spell_194_emits_player_mp_gain(self):
        self.assertGreater(self.mech_values(MP_GAIN_SPELL, "spell_mp_delta", "mp_delta"), 0.0)

    def test_duration_is_emitted_for_player_spells(self):
        self.assertGreater(self.mech_values(AP_LOSS_SPELL, "spell_duration", "duration"), 0.0)

    def test_mech_tables_false_omits_mechanic_tables_and_keeps_base_output(self):
        off, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=False)
        on, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=True)
        for key in MECH_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_player_and_monster_mechanic_tables(self):
        adapter = FightAdapter(Config(spells=1, enemies=1), mech_tables=True)
        lv = level_for(adapter, PUSH_SPELL)
        self.assertIsNotNone(lv)
        player_spells = [{"id": PUSH_SPELL, "spell_level_id": lv["level_id"],
                          "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
                          "range": lv.get("range")}]
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6, "mp": 3, "cell": 0},
            {"id": 2, "is_me": False, "name": "Bwork Magus", "hp": 50, "ap": 7, "mp": 5, "cell": 1},
        ]
        _spec, tables, slots, _grades = adapter.build(
            fighters, player_spells, pins={0: [PUSH_SPELL], 1: [208]})
        self.assertEqual([PUSH_SPELL], slots[0])
        self.assertEqual([208], slots[1])
        for key in MECH_TABLES:
            self.assertEqual((1, 2, 1), tables[key].shape)
        self.assertGreater(float(tables["spell_push"][0, 0, 0]), 0.0)
        self.assertGreater(float(tables["spell_push"][0, 1, 0]), 0.0)

    def test_missing_level_keeps_fallback_and_zero_mechanic_defaults(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        sp = {"id": 999999, "ap_cost": 2, "min_range": 1, "range": 4,
              "spell_level_id": None}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [999999]})
        self.assertEqual([999999], slots[0])
        self.assertEqual(999999, int(tables["spell_ids"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_ap"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_rmin"][0, 0, 0]))
        self.assertEqual(4.0, float(tables["spell_rmax"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_heal"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertEqual(0, int(tables["spell_element"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))
        for key in MECH_TABLES:
            self.assertEqual(0.0, float(tables[key][0, 0, 0]), key)

    def test_mechanic_columns_do_not_add_missing_pushed_spell(self):
        adapter = FightAdapter(Config(spells=4, enemies=0), mech_tables=True)
        lv = level_for(adapter, KILL_SPELL)
        self.assertIsNotNone(lv)
        sp = {"id": KILL_SPELL, "spell_level_id": lv["level_id"]}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, _tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [PUSH_SPELL]})
        self.assertNotIn(PUSH_SPELL, slots[0])


class StartOfTurnDamageEmissionTests(unittest.TestCase):
    """A `triggers="TB"` pure-damage effect is a poison, not an instant hit.

    `Poison insidieux` (spell 66, level 326, effect 98, Air) states dice 3-4 for
    duration 2 with a start-of-turn trigger. Before this channel the adapter
    averaged those dice into `spell_damage` (3.5) and applied them once, so the
    recorded duration never ticked. The row now carries the per-tick average in
    `spell_triggered_start_of_turn` and leaves the instant column at zero.
    """

    def build_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_level_326_carries_the_shipped_tb_trigger(self):
        _tables, lv = self.build_tables(POISON_SPELL)
        self.assertEqual(POISON_LEVEL, lv["level_id"])
        eff = lv["effects"][0]
        self.assertEqual(98, eff["effect_id"])
        self.assertEqual("TB", eff["triggers"])
        self.assertEqual(2, eff["duration"])
        self.assertEqual((3, 4), (eff["dice_num"], eff["dice_side"]))
        # (expected dice, Air element index, duration)
        self.assertEqual((3.5, 4, 2), triggered_start_of_turn(lv))

    def test_poison_splits_dice_into_the_tick_column_and_zeroes_the_instant_hit(self):
        tables, _lv = self.build_tables(POISON_SPELL)
        self.assertIn("spell_triggered_start_of_turn", tables)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]),
                         "the delayed hit was also paid on cast")
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertEqual(3.5, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(4, int(tables["spell_element"][0, 0, 0]))   # Air
        self.assertEqual(2.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))

    def test_second_shipped_vector_poisoning_1091(self):
        tables, lv = self.build_tables(POISONING_SPELL)
        self.assertEqual(POISONING_LEVEL, lv["level_id"])
        self.assertEqual((5.0, 1, 3), triggered_start_of_turn(lv))     # Earth, 3 turns
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(5.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))

    def test_rows_for_spell_ids_carries_the_tick(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        rows = adapter._rows_for_spell_ids([POISON_SPELL], 1)
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual(POISON_SPELL, row["spell_id"])
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(3.5, row["triggered_start_of_turn"])
        self.assertEqual(2.0, row["duration"])

    def test_mech_tables_false_keeps_the_pre_patch_instant_damage(self):
        tables, _lv = self.build_tables(POISON_SPELL, mech_tables=False)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        self.assertEqual(3.5, float(tables["spell_damage"][0, 0, 0]),
                         "mech_tables=false must stay bit-identical to the old fight")
        self.assertNotIn("spell_duration", tables)

    def test_immediate_effect_100_is_not_turned_into_a_poison(self):
        tables, lv = self.build_tables(IMMEDIATE_SPELL)
        self.assertEqual(IMMEDIATE_LEVEL, lv["level_id"])
        self.assertIsNone(triggered_start_of_turn(lv))
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(20.5, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_duration"][0, 0, 0]))

    def test_state_add_and_cleanse_effect_rows_are_not_poisons(self):
        # Effect 950 adds a state, 951 removes one: neither is damage, neither is
        # `TB`, and the channel must leave both exactly where they were.
        for eid in (950, 951):
            with self.subTest(effect_id=eid):
                level = {"spell_id": 1, "effects": [
                    {"effect_id": eid, "dice_num": 0, "dice_side": 0,
                     "value": 0, "duration": 3, "triggers": "TB"}]}
                self.assertIsNone(triggered_start_of_turn(level))


if __name__ == "__main__":
    unittest.main()
