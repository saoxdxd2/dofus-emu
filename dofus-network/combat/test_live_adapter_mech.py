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
                                           _spell_conditions,
                                           mechanic_columns_jsonl,
                                           spell_row_from_level,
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
MIXED_SPELL = 469        # immediate + TB damage on one shipped level
MIXED_LEVEL = 2343       # effect 99 'I' dice 11-25 dur 0 + effect 99 'TB' dice 10 dur 1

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

    def _main_style_enemy_rows(self, adapter, spell_ids, ref_level):
        """`main`'s `_rows_for_spell_ids`: instant-damage rank, no tick key."""
        vocab = _mechanic_vocab()
        picked = []
        for sid in spell_ids:
            lv = level_for(adapter, sid, ref_level)
            if lv is None:
                continue
            row = spell_row_from_level(lv)
            mech = mechanic_columns_jsonl(lv, vocab)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "duration": mech["duration"]})
            picked.append((row, _spell_conditions(lv, vocab)))
        picked.sort(key=lambda rc: (-rc[0]["damage"], -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def test_mech_tables_false_enemy_kit_is_identical_to_main(self):
        # Setting/ranking `triggered_start_of_turn` with mech_tables=false
        # ranked a poison at instant+tick (spell 5186: 11+11 beats spell
        # 5184's 15.5) and reordered kits vs main. Off means off: no tick
        # key, instant damage intact, main's order and numeric fields.
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for spell_ids in ([5186, 5184], [POISON_SPELL], [POISONING_SPELL],
                          [5186, 5184, POISON_SPELL, POISONING_SPELL]):
            with self.subTest(spell_ids=spell_ids):
                got = adapter._rows_for_spell_ids(spell_ids, 1)
                want = self._main_style_enemy_rows(adapter, spell_ids, 1)
                self.assertEqual(want, got)
                for row in got:
                    self.assertNotIn("triggered_start_of_turn", row)
        kit = adapter._rows_for_spell_ids([5186, 5184], 1)
        self.assertEqual([5184, 5186], [r["spell_id"] for r in kit])
        self.assertEqual(15.5, kit[0]["damage"])
        self.assertEqual(11.0, kit[1]["damage"])
        poison = adapter._rows_for_spell_ids([POISON_SPELL], 1)[0]
        self.assertEqual((POISON_SPELL, POISON_LEVEL, 3.5, 4, 2.0),
                         (poison["spell_id"],
                          level_for(adapter, POISON_SPELL)["level_id"],
                          poison["damage"], poison["element"], poison["duration"]))
        poisoning = adapter._rows_for_spell_ids([POISONING_SPELL], 1)[0]
        self.assertEqual((POISONING_SPELL, POISONING_LEVEL, 5.0, 1, 3.0),
                         (poisoning["spell_id"],
                          level_for(adapter, POISONING_SPELL)["level_id"],
                          poisoning["damage"], poisoning["element"],
                          poisoning["duration"]))

    def test_armed_duration_is_the_tb_duration_not_the_mechanic_max(self):
        # The 12 shipped pure-TB levels where the mechanic max duration
        # across *all* effects disagrees with the TB effect's own duration:
        # spell 339 (TB 1 vs max 2), spell 812 (1 vs 2), spell 831 (3 vs 4),
        # spell 3396 (2 vs 4). Arming from the max ticked once too many.
        mismatching = {
            1691: (339, 1, 12.0, 2.0), 1692: (339, 1, 12.0, 2.0),
            1693: (339, 1, 12.0, 2.0), 1694: (339, 1, 12.0, 2.0),
            1695: (339, 1, 12.0, 2.0),
            4520: (812, 1, 73.0, 2.0),
            4615: (831, 3, 13.0, 4.0), 4616: (831, 3, 13.0, 4.0),
            4617: (831, 3, 13.0, 4.0), 4618: (831, 3, 13.0, 4.0),
            4619: (831, 3, 13.0, 4.0),
            20484: (3396, 2, 8.0, 4.0),
        }
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        vocab = _mechanic_vocab()
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        for level_id, (spell_id, tb_duration, tick, mech_duration) in mismatching.items():
            with self.subTest(level_id=level_id):
                lv = adapter.levels[level_id]
                self.assertEqual(spell_id, lv["spell_id"])
                tb = triggered_start_of_turn(lv)
                self.assertIsNotNone(tb)
                self.assertEqual((tick, tb_duration), (tb[0], tb[2]))
                self.assertEqual(mech_duration,
                                 mechanic_columns_jsonl(lv, vocab)["duration"])
                sp = {"id": spell_id, "spell_level_id": level_id,
                      "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
                      "range": lv.get("range")}
                _spec, tables, slots, _grades = adapter.build(
                    fighters, [sp], pins={0: [spell_id]})
                self.assertEqual([spell_id], slots[0])
                self.assertEqual(float(tb_duration),
                                 float(tables["spell_duration"][0, 0, 0]))
                self.assertEqual(tick, float(
                    tables["spell_triggered_start_of_turn"][0, 0, 0]))
        # The enemy row path arms the same duration (spell 339, level 1691).
        row = adapter._rows_for_spell_ids([339], 1)[0]
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(12.0, row["triggered_start_of_turn"])
        self.assertEqual(1.0, row["duration"])
        # ...while a mech_tables enemy poison still splits and ranks by tick.
        kit = adapter._rows_for_spell_ids([5186, 5184], 1)
        self.assertEqual([5184, 5186], [r["spell_id"] for r in kit])
        self.assertEqual(0.0, kit[1]["damage"])
        self.assertEqual(11.0, kit[1]["triggered_start_of_turn"])
        self.assertEqual(2.0, kit[1]["duration"])

    def test_mixed_immediate_and_tb_level_keeps_immediate_damage(self):
        # Real shipped mixed level 2343 (spell 469): fire 11-25 immediate on
        # effect 99 'I', plus fire 10 'TB' duration 1 on a second effect 99.
        # Not pure-TB, so no tick is armed and the instant hit stands once.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[MIXED_LEVEL]
        self.assertEqual(MIXED_SPELL, lv["spell_id"])
        self.assertEqual([("I", 0), ("TB", 1)],
                         [(e.get("triggers"), e.get("duration"))
                          for e in (lv.get("effects") or [])
                          if e.get("effect_id") == 99])
        self.assertIsNone(triggered_start_of_turn(lv))
        sp = {"id": MIXED_SPELL, "spell_level_id": MIXED_LEVEL}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp],
                                                      pins={0: [MIXED_SPELL]})
        self.assertEqual([MIXED_SPELL], slots[0])
        self.assertEqual(18.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        row = adapter._rows_for_spell_ids([MIXED_SPELL], 1)[0]
        self.assertEqual(18.0, row["damage"])
        self.assertEqual(0.0, row["triggered_start_of_turn"])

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
