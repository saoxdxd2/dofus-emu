"""Effect-150 invisibility duration reaches the packs (w49-invisbuilder).

The env (w49-invisimpl) arms its invisibility pool from a
`spell_invis_duration` table verbatim (-1 permanent) or, absent that
column, from the state_add==150 route -- but no builder emitted the
column, so regen packs carried only the interim route. Pins: the
shared pricer (`mechanics.invis_columns_for_effects`, both key
conventions, presence-priced -- shipped 150 rows are dice 0/0 -- last
priced row wins verbatim incl. -1, sentinel rows skipped), the raw
record paths (`mechanic_columns` / `encode_level` /
`columns_from_record`, official prose honest 0 like `buff_duration`),
the live graph path (`mechanic_columns_jsonl` -> row -> mech-gated
table emission, absent under `mech_tables=False`), both
`build_dataset` write loops (Touch enemy rows via WAVE2_PHYSICS_KEYS,
official player rows), and `generate_encounters` --mech-tables
registration. Env arming/gates are pinned by test_invisibility.py
(w49-invisimpl); this file asserts builder emission only.

Shipped witnesses (census over spells.jsonl == class_SpellLevels:
144 normal 150 rows / 137 levels / 58 spells, durations {1:63, 2:50,
3:20, -1:11}): spell 6145 level 27149 (150 duration 2, twice),
spell 6637 level 29683 (150 duration -1 permanent, spell_duration
fallback reads 0), spell 5298 level 24565 (150 rows duration 1 then
2 -- last wins), spell 0 level 10461 (no 150 -- all zero).
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter import build_dataset, mechanics  # noqa: E402
from combat.encounter.live_adapter import (MECH_TABLE_ROW_KEYS,  # noqa: E402
                                           FightAdapter,
                                           _apply_invis_columns,
                                           mechanic_columns_jsonl)
from combat.encounter.env import Config  # noqa: E402

GG = DN / "data" / "game_graph"


def _raw150(duration=2, value=0):
    return {"effectId": 150, "diceNum": 0, "diceSide": 0,
            "value": value, "duration": duration}


def _json150(duration=2, value=0):
    return {"effect_id": 150, "dice_num": 0, "dice_side": 0,
            "value": value, "duration": duration, "triggers": "I"}


class InvisPricingTests(unittest.TestCase):
    """`mechanics.invis_columns_for_effects`, both conventions."""

    def test_presence_priced_both_conventions(self):
        # Shipped 150 rows are dice 0/0 (`useDice` False): presence is
        # the pricing, an amount gate would read the census as 0.
        self.assertEqual({"invis_duration": 2.0},
                         mechanics.invis_columns_for_effects([_raw150()]))
        self.assertEqual(3.0, mechanics.invis_columns_for_effects(
            [_json150(3)])["invis_duration"])
        # The six shipped aura rows carry value 1 -- still presence.
        self.assertEqual(-1.0, mechanics.invis_columns_for_effects(
            [_json150(-1, value=1)])["invis_duration"])

    def test_last_priced_row_wins_verbatim(self):
        out = mechanics.invis_columns_for_effects(
            [_raw150(1), _raw150(3)])
        self.assertEqual(3.0, out["invis_duration"])
        out = mechanics.invis_columns_for_effects(
            [_json150(2), _json150(1)])
        self.assertEqual(1.0, out["invis_duration"])

    def test_permanent_minus_one_verbatim(self):
        self.assertEqual(-1.0, mechanics.invis_columns_for_effects(
            [_raw150(-1)])["invis_duration"])

    def test_sentinel_rows_do_not_win(self):
        sentinel = {"effect_id": 150, "dice_num": 10000, "dice_side": 0,
                    "value": 0, "duration": 7}
        self.assertEqual(0.0, mechanics.invis_columns_for_effects(
            [sentinel])["invis_duration"])
        # A priced row after the sentinel still wins the slot.
        self.assertEqual(2.0, mechanics.invis_columns_for_effects(
            [sentinel, _json150(2)])["invis_duration"])

    def test_non_150_and_empty_price_zero(self):
        self.assertEqual({"invis_duration": 0.0},
                         mechanics.invis_columns_for_effects([]))
        self.assertEqual(0.0, mechanics.invis_columns_for_effects(
            [{"effectId": 100, "diceNum": 5, "diceSide": 6,
              "value": 0, "duration": 4}])["invis_duration"])
        # A 950 row adding *state* 150 is not effect 150 (the env's
        # interim state_add route is not this column's business).
        self.assertEqual(0.0, mechanics.invis_columns_for_effects(
            [{"effectId": 950, "diceNum": 0, "diceSide": 0,
              "value": 150, "duration": 1}])["invis_duration"])


class MechanicsColumnsTests(unittest.TestCase):
    """Raw-level pricers carry the key (`mechanic_columns`, `encode_level`)."""

    def test_mechanic_columns_prices_150(self):
        cols = mechanics.mechanic_columns({"effects": [_raw150(2)]})
        self.assertEqual(2.0, cols["invis_duration"])
        cols = mechanics.mechanic_columns(
            {"effects": [{"effectId": 100, "diceNum": 5, "diceSide": 6,
                          "value": 0, "duration": 0}]})
        self.assertEqual(0.0, cols["invis_duration"])

    def test_encode_level_record_carries_150(self):
        level = {"apCost": 3, "minRange": 1, "range": 5,
                 "effects": [_raw150(2, value=0)]}
        rec = mechanics.encode_level(level, mechanics.MechanicVocabulary({}))
        self.assertEqual(2.0, rec["invis_duration"])
        self.assertEqual(2.0, mechanics.columns_from_record(rec)["invis_duration"])

    def test_columns_from_record_fallback_and_explicit(self):
        # Effects-bearing record without the key prices it off the rows.
        fb = mechanics.columns_from_record({"effects": [_raw150(-1)]})
        self.assertEqual(-1.0, fb["invis_duration"])
        # Explicit key wins over the fallback (prose records carry 0.0).
        rec = {"effects": [_raw150(3)], "invis_duration": 0.0}
        self.assertEqual(0.0, mechanics.columns_from_record(rec)["invis_duration"])
        self.assertEqual(0.0, mechanics.columns_from_record(
            {"duration": 4.0})["invis_duration"])


class OfficialProseTests(unittest.TestCase):
    """`encode_official` prose prices no invisibility (buff rule)."""

    def test_prose_reads_honest_zero(self):
        spell = {"levels": [{"ap_cost": 3, "min_range": 1, "max_range": 5,
                             "normal_effects": [{"text": "10 to 12 damage"}]}]}
        rec = mechanics.encode_official(spell)
        self.assertEqual(0.0, rec["invis_duration"])
        self.assertEqual(0.0,
                         mechanics.columns_from_record(rec)["invis_duration"])


class LiveAdapterInvisTests(unittest.TestCase):
    """Graph path: `mechanic_columns_jsonl` -> row -> build tables."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=1, enemies=0),
                                   mech_tables=True)

    def _cols(self, level_id):
        vocab = SimpleNamespace(kind={})
        return mechanic_columns_jsonl(self.adapter.levels[level_id], vocab)

    def test_jsonl_columns_price_shipped_invis_levels(self):
        # Spell 6145 level 27149: two 150 rows, duration 2.
        self.assertEqual(2.0, self._cols(27149)["invis_duration"])
        # Spell 6637 level 29683: permanent -1 (mechanic-max duration
        # reads 0 there -- the exact case the column exists for).
        cols = self._cols(29683)
        self.assertEqual(-1.0, cols["invis_duration"])
        self.assertEqual(0.0, cols["duration"])
        # Spell 5298 level 24565: 150 rows duration 1 then 2; last wins.
        self.assertEqual(2.0, self._cols(24565)["invis_duration"])
        # Spell 0 level 10461: damage only, no 150.
        self.assertEqual(0.0, self._cols(10461)["invis_duration"])
        # Synthetic empty level reads honest zero.
        cols = mechanic_columns_jsonl({"effects": []}, SimpleNamespace(kind={}))
        self.assertEqual(0.0, cols["invis_duration"])

    def test_apply_copies_without_ally_flip(self):
        row = {"ally": False}
        _apply_invis_columns(row, {"invis_duration": -1.0})
        self.assertEqual(-1.0, row["invis_duration"])
        self.assertFalse(row["ally"])  # never flipped (hostile 150s exist)
        row = {"ally": True}
        _apply_invis_columns(row, {})
        self.assertEqual(0.0, row["invis_duration"])
        self.assertTrue(row["ally"])

    def test_mech_row_keys_carry_invis_duration(self):
        self.assertIn(("spell_invis_duration", "invis_duration"),
                      MECH_TABLE_ROW_KEYS)

    def _player_tables(self, spell_id, level_id, mech_tables=True):
        if not (GG / "spells.jsonl").is_file():
            raise unittest.SkipTest("game-graph data not present")
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = adapter.levels[level_id]
        self.assertEqual(spell_id, lv["spell_id"])
        sp = {"id": spell_id, "spell_level_id": level_id,
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, _slots, _g = adapter.build(fighters, [sp],
                                                  pins={0: [spell_id]})
        return adapter, tables

    def test_build_emits_priced_table_under_mech(self):
        _adapter, tables = self._player_tables(6145, 27149)
        self.assertIn("spell_invis_duration", tables)
        self.assertEqual((1, 1, 1), tables["spell_invis_duration"].shape)
        self.assertEqual(2.0, float(tables["spell_invis_duration"][0, 0, 0]))
        self.assertEqual(np.float32, tables["spell_invis_duration"].dtype)
        # Permanent case reaches the table verbatim.
        _adapter, tables = self._player_tables(6637, 29683)
        self.assertEqual(-1.0, float(tables["spell_invis_duration"][0, 0, 0]))
        # Non-invis spell: table carried under mech, reads honest zero.
        _adapter, tables = self._player_tables(0, 10461)
        self.assertEqual(0.0, float(tables["spell_invis_duration"][0, 0, 0]))

    def test_build_without_mech_carries_no_invis_keys(self):
        adapter, tables = self._player_tables(6145, 27149, mech_tables=False)
        self.assertNotIn("spell_invis_duration", tables)
        row = adapter._rows_for_spell_ids([6145], 1)[0]
        self.assertNotIn("invis_duration", row)


class _InvisTouch:
    """Stub Touch source (the emission40 pattern): one priced 150 row."""

    def monster_rows(self):
        return [{"id": 7, "name_en": "Stub", "is_boss": False,
                 "spells": [1], "grades": [
                     {"grade": 1, "level": 10, "life_points": 100,
                      "action_points": 6, "movement_points": 3,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 0, "air_res": 0, "fixed_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        return [{"ap": 3.0, "rmin": 1.0, "rmax": 3.0, "damage": 12.0,
                 "heal": 0.0, "element": 0, "ally": False,
                 "invis_duration": 2.0}]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class BuildDatasetInvisTests(unittest.TestCase):
    """`build_dataset.build` registers the table; both loops write it."""

    def test_wave2_keys_carry_invis_duration(self):
        self.assertIn("invis_duration", build_dataset.WAVE2_PHYSICS_KEYS)

    def test_enemy_touch_row_prices_into_table(self):
        data = build_dataset.build(4, 11, touch=_InvisTouch(), stats={})
        self.assertIn("spell_invis_duration", data)
        self.assertEqual((4, 5, 4), data["spell_invis_duration"].shape)
        self.assertEqual(np.float32, data["spell_invis_duration"].dtype)
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        np.testing.assert_array_equal(
            data["spell_invis_duration"][:, 1:, 0][alive],
            np.full(int(alive.sum()), 2.0, dtype=np.float32))
        # Unwritten slots stay honest zero; legacy keys keep shape/dtype.
        self.assertEqual(0, int(np.count_nonzero(
            data["spell_invis_duration"][:, 1:, 1:])))
        self.assertEqual((4, 5, 4), data["spell_ap"].shape)
        self.assertEqual(np.float32, data["spell_ap"].dtype)

    def test_player_row_flows_through_fill_ally(self):
        data = build_dataset.build(4, 5)
        self.assertIn("spell_invis_duration", data)
        tables = {k: v.copy() for k, v in data.items() if k.startswith("spell_")}
        spec = {
            "hp": np.zeros((4, 5), dtype=np.float32),
            "max_hp": np.zeros((4, 5), dtype=np.float32),
            "ap_max": np.zeros((4, 5), dtype=np.float32),
            "mp_max": np.zeros((4, 5), dtype=np.float32),
            "power": np.zeros((4, 5), dtype=np.float32),
            "res": np.zeros((4, 5, 5), dtype=np.float32),
            "dist": np.zeros((4, 5), dtype=np.float32),
            "initiative": np.zeros((4, 5), dtype=np.float32),
            "alive": np.zeros((4, 5), dtype=bool),
            "level": np.zeros((4, 5), dtype=np.float32),
        }
        row = {"ap": 3.0, "rmin": 1.0, "rmax": 3.0, "damage": 12.0,
               "heal": 0.0, "element": 0, "ally": False,
               "invis_duration": -1.0}
        build_dataset._fill_ally(
            0, 0, 10, {10: [("Fake", [row])]}, 4,
            np.random.default_rng(0), tables, spec, {},
            [], np.zeros((4, 1), dtype="<U24"))
        self.assertEqual(-1.0, float(tables["spell_invis_duration"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_invis_duration"][0, 0, 1]))


def _load_generate_encounters():
    path = DN / "tools" / "generate_encounters.py"
    spec = importlib.util.spec_from_file_location("generate_encounters", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GenerateEncountersInvisTests(unittest.TestCase):
    """GE registration: mech-gated column, priced values flow to packs."""

    def test_invis_columns_registered(self):
        ge = _load_generate_encounters()
        self.assertIn("spell_invis_duration", ge.INVIS_COLUMNS)

    def test_pack_row_source_flows_priced_table(self):
        ge = _load_generate_encounters()
        cfg = Config(spells=1, enemies=0)
        tables = {"spell_invis_duration":
                  np.asarray([[[-1.0]]], dtype=np.float32)}
        out = ge._pack_row_source("spell_invis_duration", {}, tables, cfg)
        self.assertEqual((1, 1), out.shape)
        self.assertEqual(-1.0, float(out[0, 0]))
        # Absent adapter table (legacy build): zero default fill.
        out = ge._pack_row_source("spell_invis_duration", {}, {}, cfg)
        self.assertEqual(0.0, float(out.sum()))


if __name__ == "__main__":
    unittest.main()
