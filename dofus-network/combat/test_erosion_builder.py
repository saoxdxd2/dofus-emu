"""Effect-776 erosion bonus reaches the packs (w49-erosion776builder).

The env arms the 776 bonus only from pack tables `spell_erosion_pct`
(percent points) / `spell_erosion_duration` (target turns, falling
back to `spell_duration` when absent), but no builder emitted them,
so shipped packs got base-10% erosion only. Pins: the shared pricer
(`mechanics.erosion_columns_for_effects`, both key conventions,
forceMinMax EV, sentinel rows 0, permanent -1 verbatim), the prose
path (`encode_official` "N% Erosion (M turns)" -> `columns_from_record`),
the live graph path (`mechanic_columns_jsonl` -> row -> mech-tables
emission, absent under `mech_tables=False`), and both
`build_dataset` write loops (Touch enemy rows, official player rows).
Presence-gating is the env's: packs without the keys keep base
erosion only (test_erosion.py), unchanged here.
"""
from __future__ import annotations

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
                                           _apply_erosion_columns,
                                           mechanic_columns_jsonl)
from combat.encounter.env import Config  # noqa: E402

GG = DN / "data" / "game_graph"


def _raw776(dice=15, side=0, value=0, duration=3):
    return {"effectId": 776, "diceNum": dice, "diceSide": side,
            "value": value, "duration": duration}


def _json776(dice=15, side=0, value=0, duration=3):
    return {"effect_id": 776, "dice_num": dice, "dice_side": side,
            "value": value, "duration": duration, "triggers": "I"}


class ErosionPricingTests(unittest.TestCase):
    """`mechanics.erosion_columns_for_effects`, both conventions."""

    def test_raw_fixed_row(self):
        out = mechanics.erosion_columns_for_effects([_raw776()])
        self.assertEqual({"erosion_pct": 15.0, "erosion_duration": 3.0}, out)

    def test_jsonl_fixed_row_and_ranged_ev(self):
        out = mechanics.erosion_columns_for_effects([_json776(20, 0, 0, 2)])
        self.assertEqual(20.0, out["erosion_pct"])
        self.assertEqual(2.0, out["erosion_duration"])
        # Hypothetical ranged row: forceMinMax mean of the roll range.
        out = mechanics.erosion_columns_for_effects([_json776(10, 20, 0, 1)])
        self.assertEqual(15.0, out["erosion_pct"])

    def test_sentinel_and_non_776_price_zero(self):
        out = mechanics.erosion_columns_for_effects(
            [_raw776(10000, 0, 0, 2), _json776(15, 0, 0, 2),
             {"effect_id": 97, "dice_num": 10, "dice_side": 0}])
        # Sentinel excluded, the plain 776 row still prices.
        self.assertEqual(15.0, out["erosion_pct"])
        out = mechanics.erosion_columns_for_effects(
            [{"effectId": 99, "diceNum": 12, "diceSide": 0, "value": 0,
              "duration": 0}])
        self.assertEqual({"erosion_pct": 0.0, "erosion_duration": 0.0}, out)
        self.assertEqual({"erosion_pct": 0.0, "erosion_duration": 0.0},
                         mechanics.erosion_columns_for_effects([]))

    def test_multiple_rows_sum_last_duration_wins(self):
        out = mechanics.erosion_columns_for_effects(
            [_raw776(5, 0, 0, 4), _raw776(10, 0, 0, 2)])
        self.assertEqual(15.0, out["erosion_pct"])
        self.assertEqual(2.0, out["erosion_duration"])

    def test_permanent_duration_verbatim(self):
        out = mechanics.erosion_columns_for_effects([_raw776(25, 0, 0, -1)])
        self.assertEqual(25.0, out["erosion_pct"])
        self.assertEqual(-1.0, out["erosion_duration"])

    def test_kind_settled_other_not_stat_up(self):
        kind = mechanics.classify_effect(
            {"id": 776, "descriptionId": "#1% Erosion", "category": 0,
             "characteristic": 75, "bonusType": 0})
        self.assertEqual("other", kind)
        self.assertEqual(frozenset({776}), mechanics.EROSION_EFFECTS)


class MechanicsColumnsTests(unittest.TestCase):
    """Raw-level pricers carry the keys (`mechanic_columns`, `encode_level`)."""

    def test_mechanic_columns_prices_776(self):
        level = {"effects": [_raw776()]}
        cols = mechanics.mechanic_columns(level)
        self.assertEqual(15.0, cols["erosion_pct"])
        self.assertEqual(3.0, cols["erosion_duration"])

    def test_mechanic_columns_zero_without_776(self):
        level = {"effects": [{"effectId": 99, "diceNum": 12, "diceSide": 0,
                              "value": 0, "duration": 0}]}
        cols = mechanics.mechanic_columns(level)
        self.assertEqual(0.0, cols["erosion_pct"])
        self.assertEqual(0.0, cols["erosion_duration"])

    def test_encode_level_record_carries_776(self):
        level = {"apCost": 3, "minRange": 1, "range": 5,
                 "effects": [_raw776(10, 0, 0, 2)]}
        rec = mechanics.encode_level(level, mechanics.MechanicVocabulary({}))
        self.assertEqual(10.0, rec["erosion_pct"])
        self.assertEqual(2.0, rec["erosion_duration"])
        cols = mechanics.columns_from_record(rec)
        self.assertEqual(10.0, cols["erosion_pct"])
        self.assertEqual(2.0, cols["erosion_duration"])


class OfficialProseTests(unittest.TestCase):
    """`encode_official` prose -> record -> `columns_from_record`."""

    def _spell(self, *texts):
        return {"levels": [{"ap_cost": 3, "min_range": 1, "max_range": 5,
                            "normal_effects": [{"text": t} for t in texts]}]}

    def test_percent_and_turns_priced(self):
        rec = mechanics.encode_official(self._spell("15% Erosion (2 turns)"))
        self.assertEqual(15.0, rec["erosion_pct"])
        self.assertEqual(2.0, rec["erosion_duration"])
        cols = mechanics.columns_from_record(rec)
        self.assertEqual(15.0, cols["erosion_pct"])
        self.assertEqual(2.0, cols["erosion_duration"])

    def test_no_erosion_line_reads_zero(self):
        rec = mechanics.encode_official(self._spell("10 to 12 damage"))
        self.assertEqual(0.0, rec["erosion_pct"])
        self.assertEqual(0.0, rec["erosion_duration"])

    def test_recovery_wording_is_not_776(self):
        rec = mechanics.encode_official(
            self._spell("Recover 10% eroded health (2 turns)"))
        self.assertEqual(0.0, rec["erosion_pct"])

    def test_effects_bearing_record_fallback_prices(self):
        rec = {"effects": [_raw776()]}
        cols = mechanics.columns_from_record(rec)
        self.assertEqual(15.0, cols["erosion_pct"])
        self.assertEqual(3.0, cols["erosion_duration"])


class LiveAdapterErosionTests(unittest.TestCase):
    """Graph path: `mechanic_columns_jsonl` -> row -> build tables."""

    def test_jsonl_columns_price_776(self):
        level = {"effects": [_json776()]}
        cols = mechanic_columns_jsonl(level, SimpleNamespace(kind={}))
        self.assertEqual(15.0, cols["erosion_pct"])
        self.assertEqual(3.0, cols["erosion_duration"])
        cols = mechanic_columns_jsonl({"effects": []}, SimpleNamespace(kind={}))
        self.assertEqual(0.0, cols["erosion_pct"])
        self.assertEqual(0.0, cols["erosion_duration"])

    def test_apply_copies_without_ally_flip(self):
        mech = {"erosion_pct": 15.0, "erosion_duration": 3.0}
        row = {"ally": False}
        _apply_erosion_columns(row, mech)
        self.assertEqual(15.0, row["erosion_pct"])
        self.assertEqual(3.0, row["erosion_duration"])
        self.assertFalse(row["ally"])  # never flipped (mask residual)
        row = {"ally": True}
        _apply_erosion_columns(row, {})
        self.assertEqual(0.0, row["erosion_pct"])
        self.assertTrue(row["ally"])

    def test_mech_row_keys_carry_the_pair(self):
        self.assertIn(("spell_erosion_pct", "erosion_pct"), MECH_TABLE_ROW_KEYS)
        self.assertIn(("spell_erosion_duration", "erosion_duration"),
                      MECH_TABLE_ROW_KEYS)

    def _player_tables(self, mech_tables):
        # Shipped spell 68 level 336: effect 776 dice 15 duration 3.
        if not (GG / "spells.jsonl").is_file():
            raise unittest.SkipTest("game-graph data not present")
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = adapter.levels[336]
        self.assertEqual(68, lv["spell_id"])
        sp = {"id": 68, "spell_level_id": 336, "ap_cost": lv.get("ap_cost"),
              "min_range": lv.get("min_range"), "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, _slots, _g = adapter.build(fighters, [sp], pins={0: [68]})
        return adapter, tables

    def test_build_emits_priced_tables_under_mech(self):
        _adapter, tables = self._player_tables(mech_tables=True)
        self.assertIn("spell_erosion_pct", tables)
        self.assertEqual(15.0, float(tables["spell_erosion_pct"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_erosion_duration"][0, 0, 0]))
        self.assertEqual(np.float32, tables["spell_erosion_pct"].dtype)

    def test_build_without_mech_carries_no_erosion_keys(self):
        adapter, tables = self._player_tables(mech_tables=False)
        self.assertNotIn("spell_erosion_pct", tables)
        self.assertNotIn("spell_erosion_duration", tables)
        row = adapter._rows_for_spell_ids([68], 1)[0]
        self.assertNotIn("erosion_pct", row)


class _ErosionTouch:
    """Stub Touch source (the emission40 pattern): one priced 776 kit row."""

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
                 "erosion_pct": 25.0, "erosion_duration": 2.0}]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class BuildDatasetErosionTests(unittest.TestCase):
    """`build_dataset.build` registers both tables; both loops write them."""

    def test_enemy_touch_row_prices_into_tables(self):
        data = build_dataset.build(4, 11, touch=_ErosionTouch(), stats={})
        for col in ("spell_erosion_pct", "spell_erosion_duration"):
            self.assertIn(col, data, col)
            self.assertEqual((4, 5, 4), data[col].shape, col)
            self.assertEqual(np.float32, data[col].dtype, col)
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        np.testing.assert_array_equal(
            data["spell_erosion_pct"][:, 1:, 0][alive],
            np.full(int(alive.sum()), 25.0, dtype=np.float32))
        np.testing.assert_array_equal(
            data["spell_erosion_duration"][:, 1:, 0][alive],
            np.full(int(alive.sum()), 2.0, dtype=np.float32))
        # Unwritten slots stay honest zero; legacy keys keep shape/dtype.
        self.assertEqual(0, int(np.count_nonzero(
            data["spell_erosion_pct"][:, 1:, 1:])))
        self.assertEqual((4, 5, 4), data["spell_ap"].shape)
        self.assertEqual(np.float32, data["spell_ap"].dtype)
        self.assertEqual((4, 5, 4), data["spell_shield"].shape)

    def test_player_row_flows_through_fill_ally(self):
        data = build_dataset.build(4, 5)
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
               "erosion_pct": 15.0, "erosion_duration": 2.0}
        build_dataset._fill_ally(
            0, 0, 10, {10: [("Fake", [row])]}, 4,
            np.random.default_rng(0), tables, spec, {},
            [], np.zeros((4, 1), dtype="<U24"))
        self.assertEqual(15.0, float(tables["spell_erosion_pct"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_erosion_duration"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_erosion_pct"][0, 0, 1]))


if __name__ == "__main__":
    unittest.main()
