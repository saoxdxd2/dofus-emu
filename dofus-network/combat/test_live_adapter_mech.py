"""Spell-condition extraction from `spells.jsonl` format + repo effects vocabulary.

Pinned against real shipped spells, not synthetic effects, because the mismatch
this guards against is precisely a *format* drift: raw D2O `diceNum/diceSide`
NdS vs repo `dice_num/dice_side` roll-min/max, camelCase vs snake_case keys,
vocabulary present in `class_Effects.json`. Numbers below were read off the
shipped tables and cross-checked by hand.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from combat.encounter.live_adapter import (EFFECT_ELEMENT, HEAL_EFFECTS,
                                           FightAdapter, _mechanic_vocab,
                                           _spell_conditions, expected_damage,
                                           mechanic_columns_jsonl,
                                           spell_row_from_level,
                                           triggered_end_of_turn,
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
TE_SPELL = 282           # "Flechette Empoisonnee" / "Poisoned Dart"
TE_LEVEL = 1406          # effect 100, triggers TE, duration 3, dice 1-5
TE_KLIME_SPELL = 3490    # Klime / Replique de Klime kit spell
TE_KLIME_LEVEL = 20653   # effect 99, triggers TE, duration 3, dice 21-30
KLIME_KIT = [3489, 3490, 3491]
MIXED_TE_SPELL = 1014    # immediate + TE damage on one shipped level
MIXED_TE_LEVEL = 5536    # effect 97 'I' 26-35 dur 0 + effect 97 'TE' 11-35 dur 2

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


class EndOfTurnDamageEmissionTests(unittest.TestCase):
    """A `triggers="TE"` pure-damage effect is end-of-turn damage, not a hit.

    `Flechette Empoisonnee` (spell 282, level 1406, effect 100) states dice
    1-5 for duration 3 with an end-of-turn trigger. Before this channel the
    adapter averaged those dice into `spell_damage` (3.0) and applied them
    once on cast, so the recorded duration never ticked. The row now carries
    the per-tick average in `spell_triggered_end_of_turn` and leaves the
    instant column at zero -- the TB split, at the opposite boundary.
    """

    def build_tables(self, spell_id, level_id=None, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = adapter.levels[level_id] if level_id is not None else level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_level_1406_carries_the_shipped_te_trigger(self):
        _tables, lv = self.build_tables(TE_SPELL, TE_LEVEL)
        self.assertEqual(TE_SPELL, lv["spell_id"])
        eff = lv["effects"][0]
        self.assertEqual(100, eff["effect_id"])
        self.assertEqual("TE", eff["triggers"])
        self.assertEqual(3, eff["duration"])
        self.assertEqual((1, 5), (eff["dice_num"], eff["dice_side"]))
        # (expected dice, Neutral element index, duration)
        self.assertEqual((3.0, 0, 3), triggered_end_of_turn(lv))
        self.assertIsNone(triggered_start_of_turn(lv))

    def test_pure_te_splits_dice_into_the_tick_column_and_zeroes_the_instant_hit(self):
        tables, _lv = self.build_tables(TE_SPELL, TE_LEVEL)
        self.assertIn("spell_triggered_end_of_turn", tables)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]),
                         "the delayed hit was also paid on cast")
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(0, int(tables["spell_element"][0, 0, 0]))     # Neutral
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))

    def test_second_shipped_vector_klime_spell_3490(self):
        tables, lv = self.build_tables(TE_KLIME_SPELL, TE_KLIME_LEVEL)
        self.assertEqual(TE_KLIME_LEVEL, lv["level_id"])
        self.assertEqual((25.5, 2, 3), triggered_end_of_turn(lv))     # Fire, 3 turns
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(25.5, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(2, int(tables["spell_element"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))

    def test_rows_for_spell_ids_carries_the_tick(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        row = adapter._rows_for_spell_ids([TE_SPELL], 1)[0]
        self.assertEqual(TE_SPELL, row["spell_id"])
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(3.0, row["triggered_end_of_turn"])
        self.assertEqual(0.0, row["triggered_start_of_turn"])
        self.assertEqual(3.0, row["duration"])

    def _main_style_enemy_rows(self, adapter, spell_ids, ref_level):
        """Pre-TE enemy rows: instant-damage rank, no tick keys."""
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
        # mech_tables=false means off for TE too: no tick keys, instant damage
        # intact, main's order and numeric fields -- for the 282 host kit
        # (Kanniball Sarbak / Kannemik spell_ids) and for Klime's kit, whose
        # 3490 is pure TE. The [3490, 76] pair is the blocker-1 probe: counting
        # the tick while mech_tables=false would rank 3490 at 25.5+25.5=51 and
        # beat spell 76's instant 37; correctly ranked off, 25.5 loses.
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for spell_ids in (KLIME_KIT, [282, 283, 213], [TE_KLIME_SPELL, 76],
                          [TE_SPELL, 76]):
            with self.subTest(spell_ids=spell_ids):
                got = adapter._rows_for_spell_ids(spell_ids, 1)
                want = self._main_style_enemy_rows(adapter, spell_ids, 1)
                self.assertEqual(want, got)
                for row in got:
                    self.assertNotIn("triggered_end_of_turn", row)
                    self.assertNotIn("triggered_start_of_turn", row)
        kit = adapter._rows_for_spell_ids([TE_KLIME_SPELL, 76], 1)
        self.assertEqual([76, TE_KLIME_SPELL], [r["spell_id"] for r in kit])
        klime = adapter._rows_for_spell_ids(KLIME_KIT, 1)
        self.assertEqual([3490, 3491, 3489], [r["spell_id"] for r in klime])
        self.assertEqual(25.5, klime[0]["damage"])
        dart = adapter._rows_for_spell_ids([TE_SPELL], 1)[0]
        self.assertEqual(3.0, dart["damage"])

    def test_mech_tables_true_kit_order_matches_the_off_order(self):
        # With mech tables on, instant+tick reproduces the averaged damage, so
        # slot ranking (Klime kit, 282 host kit) is the pre-TE order.
        on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for spell_ids in (KLIME_KIT, [282, 283, 213]):
            with self.subTest(spell_ids=spell_ids):
                self.assertEqual(
                    [r["spell_id"] for r in off._rows_for_spell_ids(spell_ids, 1)],
                    [r["spell_id"] for r in on._rows_for_spell_ids(spell_ids, 1)])

    def test_mech_tables_false_keeps_the_pre_patch_instant_damage(self):
        tables, _lv = self.build_tables(TE_SPELL, TE_LEVEL, mech_tables=False)
        self.assertNotIn("spell_triggered_end_of_turn", tables)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        self.assertEqual(3.0, float(tables["spell_damage"][0, 0, 0]),
                         "mech_tables=false must stay bit-identical to the old fight")
        self.assertEqual(1.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(5.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertNotIn("spell_duration", tables)

    def test_pure_tb_output_is_unchanged_by_the_te_channel(self):
        # Spell 66 stays a TB row: same instant zero, same TB tick, same
        # duration/element, and the new TE column reads zero for it.
        tables, _lv = self.build_tables(POISON_SPELL, POISON_LEVEL)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(3.5, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(4, int(tables["spell_element"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_duration"][0, 0, 0]))

    def test_mixed_immediate_and_te_level_keeps_immediate_damage(self):
        # Real shipped mixed level 5536 (spell 1014): Earth 26-35 immediate on
        # effect 97 'I', plus Earth 11-35 'TE' duration 2. Not pure TE, so no
        # tick is armed and the instant hit stands once, lumped as before.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[MIXED_TE_LEVEL]
        self.assertEqual(MIXED_TE_SPELL, lv["spell_id"])
        self.assertEqual([("I", 0), ("TE", 2)],
                         [(e.get("triggers"), e.get("duration"))
                          for e in (lv.get("effects") or [])
                          if e.get("effect_id") == 97])
        self.assertIsNone(triggered_end_of_turn(lv))
        self.assertIsNone(triggered_start_of_turn(lv))
        tables, _lv = self.build_tables(MIXED_TE_SPELL, MIXED_TE_LEVEL)
        self.assertEqual(30.5, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        row = adapter._rows_for_spell_ids([MIXED_TE_SPELL], 1)[0]
        self.assertEqual(30.5, row["damage"])
        self.assertEqual(0.0, row["triggered_end_of_turn"])

    def test_mixed_tb_and_te_damage_is_pure_neither(self):
        # Synthetic level (labelled as such): TB + TE damage on one level is
        # neither pure channel, so both detectors refuse it and it stays on
        # the lumped immediate path.
        level = {"spell_id": 1, "effects": [
            {"effect_id": 100, "dice_num": 3, "dice_side": 4, "value": 0,
             "duration": 2, "triggers": "TB"},
            {"effect_id": 100, "dice_num": 1, "dice_side": 5, "value": 0,
             "duration": 3, "triggers": "TE"}]}
        self.assertIsNone(triggered_start_of_turn(level))
        self.assertIsNone(triggered_end_of_turn(level))

    def test_armed_duration_is_the_te_duration_not_the_mechanic_max(self):
        # Synthetic (labelled): no shipped pure-TE level has a mechanic-max
        # duration above its TE duration (checked over the whole table), so
        # splice a duration-5 non-damage effect into level 1406's effects and
        # confirm the armed duration is still the TE effect's own 3.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = {**adapter.levels[TE_LEVEL]}
        lv["effects"] = list(lv["effects"]) + [
            {"effect_id": 950, "dice_num": 0, "dice_side": 0, "value": 0,
             "duration": 5, "triggers": "TE"}]
        self.assertEqual(5.0, mechanic_columns_jsonl(lv, _mechanic_vocab())["duration"])
        self.assertEqual((3.0, 0, 3), triggered_end_of_turn(lv))
        adapter.levels[TE_LEVEL] = lv
        sp = {"id": TE_SPELL, "spell_level_id": TE_LEVEL}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp],
                                                      pins={0: [TE_SPELL]})
        self.assertEqual([TE_SPELL], slots[0])
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))

    def test_state_effect_rows_are_not_end_of_turn_damage(self):
        for eid in (950, 951):
            with self.subTest(effect_id=eid):
                level = {"spell_id": 1, "effects": [
                    {"effect_id": eid, "dice_num": 0, "dice_side": 0,
                     "value": 0, "duration": 3, "triggers": "TE"}]}
                self.assertIsNone(triggered_end_of_turn(level))

    def test_immediate_effect_100_is_not_turned_into_end_of_turn_damage(self):
        tables, lv = self.build_tables(IMMEDIATE_SPELL, IMMEDIATE_LEVEL)
        self.assertIsNone(triggered_end_of_turn(lv))
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(20.5, float(tables["spell_damage"][0, 0, 0]))


class StealVocabTests(unittest.TestCase):
    """Steal ids 82/91-95 are damage in the adapter's element map too.

    82 (`class_Effects` "(fixed Neutral steal)") was absent, so its shipped
    levels priced at zero damage; the base `EFFECT_ELEMENT` literal rotated
    91/93/94/95 to wrong elements and was saved only by the `monster_mech`
    import override. Heal ids align to `battle_solver`'s {81, 108, 143} --
    81 and 143 are both worded "(HP restored)" in `class_Effects`. Effect
    1200 "(best element)" stays excluded: no shipped handler prices it
    without caster stats (see the note at `EFFECT_ELEMENT`).
    """

    # spell 7239 "Bloodthirsty Madness", level 31584: single effect 82, dice 300-300.
    FIXED_STEAL_LEVEL = 31584
    # spell 886 "Snack", level 4896: effect 82 dice 1-20, triggers TB, duration 4
    # (plus non-damage 101/127 TB rows).
    TB_STEAL_LEVEL = 4896
    # spell 470 "Seismic Punch", level 2348: single effect 143, dice 50-50.
    HEAL143_LEVEL = 2348
    EXPECTED_ELEMENT = {100: 0, 97: 1, 99: 2, 96: 3, 98: 4,
                        82: 0, 91: 3, 92: 1, 93: 4, 94: 2, 95: 0}

    def test_runtime_element_map_is_element_correct(self):
        for eid, elem in self.EXPECTED_ELEMENT.items():
            with self.subTest(effect_id=eid):
                self.assertEqual(elem, EFFECT_ELEMENT[eid])

    def test_base_element_map_survives_monster_mech_import_failure(self):
        # Fresh subprocess with `combat.monster_mech` stubbed empty (its
        # DAMAGE_EFFECTS import then fails and the try-block passes): the
        # literal base dict alone must still be element-correct, 82 included.
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, types\n"
            "sys.path.insert(0, %r)\n"
            "sys.modules['combat.monster_mech'] = types.ModuleType('combat.monster_mech')\n"
            "from combat.encounter.live_adapter import EFFECT_ELEMENT\n"
            "print(sorted(EFFECT_ELEMENT.items()))\n" % str(root))
        out = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(0, out.returncode, out.stderr)
        got = dict(eval(out.stdout.strip(), {"__builtins__": {}}, {}))
        self.assertEqual({int(k): v for k, v in self.EXPECTED_ELEMENT.items()}, got)

    def test_expected_damage_real_fixed_neutral_steal_level(self):
        adapter = FightAdapter(Config())
        lv = adapter.levels[self.FIXED_STEAL_LEVEL]
        self.assertEqual(7239, lv["spell_id"])
        self.assertEqual(82, lv["effects"][0]["effect_id"])
        self.assertEqual((300.0, 0, 0.0, 300.0, 300.0), expected_damage(lv))

    def test_pure_tb_steal_level_ticks_damage_component_only(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[self.TB_STEAL_LEVEL]
        self.assertEqual(886, lv["spell_id"])
        self.assertEqual((10.5, 0, 4), triggered_start_of_turn(lv))
        self.assertIsNone(triggered_end_of_turn(lv))
        row = adapter._rows_for_spell_ids([886], 1)[0]
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(10.5, row["triggered_start_of_turn"])
        self.assertEqual(4.0, row["duration"])

    def test_element_steal_te_level_still_ticks(self):
        # Pre-existing shipped witness: spell 1079 level 5861, effect 91 TE.
        adapter = FightAdapter(Config())
        lv = adapter.levels[5861]
        self.assertEqual((15.5, 3, 5), triggered_end_of_turn(lv))

    def test_heal_effects_aligned_to_solver_set(self):
        self.assertEqual({81, 108, 143}, HEAL_EFFECTS)
        # Shipped 143 level prices as a plain heal on the ally row.
        adapter = FightAdapter(Config())
        lv = adapter.levels[self.HEAL143_LEVEL]
        self.assertEqual((0.0, 0, 50.0, 0.0, 0.0), expected_damage(lv))
        row = spell_row_from_level(lv)
        self.assertEqual(50.0, row["heal"])
        self.assertTrue(row["ally"])

    def test_best_element_1200_contributes_zero_damage(self):
        # Pinned exclusion (synthetic, labelled): 1200 is in no element map and
        # expected_damage ignores it -- no element is invented for it.
        self.assertNotIn(1200, EFFECT_ELEMENT)
        level = {"spell_id": 1, "effects": [
            {"effect_id": 1200, "dice_num": 15, "dice_side": 15, "value": 0,
             "duration": 0, "triggers": "I"}]}
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(level))

    def test_non_steal_non_heal_row_unchanged(self):
        # Spot-check the legacy change is scoped: spell 202 level 1006
        # (Gobball Bite, effect 100 dice 18-23) has no 82/81/143 effect and
        # its row is bit-identical to the pre-patch row.
        adapter = FightAdapter(Config())
        lv = adapter.levels[IMMEDIATE_LEVEL]
        self.assertEqual({"spell_id": 202, "ap": 4.0, "rmin": 1.0, "rmax": 1.0,
                          "damage": 20.5, "dmg_min": 18.0, "dmg_max": 23.0,
                          "heal": 0.0, "element": 0, "ally": False},
                         spell_row_from_level(lv))


if __name__ == "__main__":
    unittest.main()
