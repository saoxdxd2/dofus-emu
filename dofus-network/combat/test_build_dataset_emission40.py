"""w40: `build_dataset.build` registers + emits the w35/w36 physics contract.

The env/live_adapter columns existed but corpus packs silently zeroed
them (presence-gated env = no such physics in training). Pins: every
contract key present with contract shape, env defaults on untyped rows
(`cooldown_set` -1.0, rest 0.0), and priced row values reaching the
tables in both write loops (enemy Touch kit, player `_fill_ally`).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter import build_dataset

CONTRACT = ("spell_duration_cut", "spell_dispel_spell", "spell_dispel_all",
            "spell_roll_clamp", "spell_roll_clamp_duration",
            "spell_steal_damage", "spell_steal_element",
            "spell_immunity_spell", "spell_immunity_duration",
            "spell_cooldown_mod_spell", "spell_cooldown_mod",
            "spell_cooldown_set", "spell_self_damage",
            "spell_self_damage_elem", "spell_self_heal")

# Row-source pricing (Touch kit row shape): every scalar the mechanics
# pricer types, plus the self trio no corpus source prices yet.
PRICED_ROW = {
    "ap": 3.0, "rmin": 1.0, "rmax": 3.0, "damage": 12.0, "heal": 0.0,
    "element": 0, "ally": False,
    "duration_cut": 2.0, "dispel_spell": 0.0, "dispel_all": 1.0,
    "roll_clamp": -1.0, "roll_clamp_duration": 3.0,
    "steal_damage": 5.0, "steal_element": 2.0,
    "immunity_spell": 123.0, "immunity_duration": 2.0,
    "cooldown_mod_spell": 456.0, "cooldown_mod": 1.0, "cooldown_set": 4.0,
    "self_damage": 7.0, "self_damage_elem": [1.0, 2.0, 3.0, 4.0, 5.0],
    "self_heal": 9.0,
    # w49 wave2 priced keys (CONTRACT_WAVE2 below): the Touch-row shape
    # the enemy write loop must flow into the wave2 tables.
    "buff_ap": 1.0, "buff_power": 4.0, "buff_resist": [0.0, 1.0, 0.0, 0.0, 2.0],
    "buff_duration": 7.0,
    "range_delta": 3.0, "range_can_boost": 0.0,
    "teleport_kind": 2.0, "zone_kind": 1.0,
    "test_los": 1.0, "cast_in_diagonal": 1.0,
    # w51-emitcomplete trigger-rule keys (CONTRACT_TRIGGER below): the
    # Touch-row shape the enemy write loop must flow into the trigger
    # tables, and the player-loop row shape `_fill_ally` writes.
    "punishment_cap": 100.0, "punishment_duration": 4.0,
    "charge_basic": 30.0, "charge_spell": 12507.0, "charge_duration": 1.0,
}

# w49 wave2 contract (build_dataset.WAVE2_PHYSICS_KEYS + the buff vector
# and active siblings): registered like CONTRACT above, written per row
# in both loops; `range_can_boost` defaults 1.0 (boostable -- only an
# explicit False on a level gates, the live-adapter carriage rule).
CONTRACT_WAVE2 = ("spell_buff_ap", "spell_buff_mp", "spell_buff_power",
                  "spell_buff_range", "spell_buff_resist",
                  "spell_buff_shield", "spell_buff_active",
                  "spell_buff_duration",
                  "spell_range_delta", "spell_range_spell_delta",
                  "spell_range_spell", "spell_range_steal",
                  "spell_range_lock", "spell_range_lock_spell",
                  "spell_range_can_boost", "spell_teleport_kind",
                  "spell_teleport_ref", "spell_swap", "spell_carry",
                  "spell_throw", "spell_zone_kind", "spell_zone_radius",
                  "spell_zone_damage", "spell_zone_spell",
                  "spell_test_los", "spell_cast_in_line",
                  "spell_cast_in_diagonal")


class _PricedTouch:
    """One-species fake Touch source (the `test_touch_source` stub
    pattern): kit is a single priced row, so enemy slot 0 carries the
    pricing and slots 1..3 must read env defaults."""

    def monster_rows(self):
        return [{"id": 7, "name_en": "Stub", "is_boss": False,
                 "spells": [1], "grades": [
                     {"grade": 1, "level": 10, "life_points": 100,
                      "action_points": 6, "movement_points": 3,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 0, "air_res": 0, "fixed_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        return [dict(PRICED_ROW)]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


_BUILD_CACHE = {}


def _cached_build(key, *args, **kwargs):
    if key not in _BUILD_CACHE:
        _BUILD_CACHE[key] = build_dataset.build(*args, **kwargs)
    return _BUILD_CACHE[key]


class ContractEmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _cached_build("legacy_8_5", 8, 5)

    def test_every_contract_column_present_with_contract_shape(self):
        for col in CONTRACT:
            self.assertIn(col, self.data, col)
            want = ((8, 5, 4, 5) if col == "spell_self_damage_elem"
                    else (8, 5, 4))
            self.assertEqual(want, self.data[col].shape, col)
            self.assertEqual(np.float32, self.data[col].dtype, col)

    def test_untyped_rows_read_env_defaults(self):
        # Official player rows type zeros / cooldown_set -1 via
        # `columns_from_record`; invented enemy lines type nothing.
        for col in CONTRACT:
            arr = self.data[col]
            if col == "spell_cooldown_set":
                self.assertTrue(np.all(arr == -1.0), col)
            else:
                self.assertEqual(0, int(np.count_nonzero(arr)), col)

    def test_priced_player_row_flows_through_fill_ally(self):
        data = self.data
        tables = {k: v.copy() for k, v in data.items()
                  if k.startswith("spell_")}
        spec = {
            "hp": np.zeros((8, 5), dtype=np.float32),
            "max_hp": np.zeros((8, 5), dtype=np.float32),
            "ap_max": np.zeros((8, 5), dtype=np.float32),
            "mp_max": np.zeros((8, 5), dtype=np.float32),
            "power": np.zeros((8, 5), dtype=np.float32),
            "res": np.zeros((8, 5, 5), dtype=np.float32),
            "dist": np.zeros((8, 5), dtype=np.float32),
            "initiative": np.zeros((8, 5), dtype=np.float32),
            "alive": np.zeros((8, 5), dtype=bool),
            "level": np.zeros((8, 5), dtype=np.float32),
        }
        # Scalar self_damage_elem rides the live-adapter convention:
        # element index 2 carries the row's self_damage amount (7.0)
        # in the [5] vector, so the amounts sum to spell_self_damage.
        row = dict(PRICED_ROW, self_damage_elem=2)
        build_dataset._fill_ally(
            0, 0, 10, {10: [("Fake", [row])]}, 4,
            np.random.default_rng(0), tables, spec, {},
            [], np.zeros((8, 1), dtype="<U24"))
        for key, want in PRICED_ROW.items():
            col = "spell_" + key
            if col not in CONTRACT or key == "self_damage_elem":
                continue
            self.assertEqual(want, float(tables[col][0, 0, 0]), col)
        # Wave2 player-loop spot checks (the generic WAVE2 write):
        # exact buff armed rounds + a telezone value off the priced row.
        self.assertEqual(7.0, float(tables["spell_buff_duration"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_teleport_kind"][0, 0, 0]))
        np.testing.assert_array_equal(
            tables["spell_self_damage_elem"][0, 0, 0],
            np.array([0, 0, 7, 0, 0], dtype=np.float32))
        self.assertEqual(
            float(tables["spell_self_damage"][0, 0, 0]),
            float(tables["spell_self_damage_elem"][0, 0, 0].sum()))
        # Untouched padding slots keep env defaults.
        self.assertEqual(-1.0, float(tables["spell_cooldown_set"][0, 0, 1]))
        self.assertEqual(0.0, float(tables["spell_self_damage"][0, 0, 1]))

    def test_self_damage_elem_vec_amounts(self):
        # Scalar idx: the row's self_damage amount lands at the idx,
        # so sum(amounts) == spell_self_damage (generate_encounters
        # staging semantics; the env worker consumes amounts).
        vec = build_dataset._self_damage_elem_vec(
            {"self_damage_elem": 2, "self_damage": 7.0})
        np.testing.assert_array_equal(
            vec, np.array([0, 0, 7, 0, 0], dtype=np.float32))
        self.assertEqual(7.0, float(vec.sum()))
        # Idx-only row (no self_damage typed): amount 0.0.
        vec = build_dataset._self_damage_elem_vec({"self_damage_elem": 3})
        np.testing.assert_array_equal(
            vec, np.zeros((5,), dtype=np.float32))
        self.assertEqual(0.0, float(vec.sum()))
        # Length-5 row: verbatim, amounts summing to self_damage.
        vec = build_dataset._self_damage_elem_vec(
            {"self_damage_elem": [1.0, 2.0, 0.0, 4.0, 0.0],
             "self_damage": 7.0})
        np.testing.assert_array_equal(
            vec, np.array([1, 2, 0, 4, 0], dtype=np.float32))
        self.assertEqual(7.0, float(vec.sum()))
        # Absent: None (caller leaves the registered zeros).
        self.assertIsNone(build_dataset._self_damage_elem_vec({}))


class PricedEnemyRowTests(unittest.TestCase):
    def test_priced_touch_rows_reach_the_enemy_tables(self):
        data = _cached_build("priced_8_11", 8, 11, touch=_PricedTouch(), stats={})
        for col in CONTRACT:
            self.assertIn(col, data, col)
        # Every drawn (alive) enemy's slot 0 is the priced kit row;
        # undrawn padding actors keep the registered defaults.
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        for key, want in PRICED_ROW.items():
            col = "spell_" + key
            if col not in CONTRACT or key == "self_damage_elem":
                continue
            np.testing.assert_array_equal(
                data[col][:, 1:, 0][alive],
                np.full(int(alive.sum()), want, dtype=np.float32), col)
        np.testing.assert_array_equal(
            data["spell_self_damage_elem"][:, 1:, 0][alive],
            np.broadcast_to(
                np.array([1, 2, 3, 4, 5], dtype=np.float32),
                (int(alive.sum()), 5)))
        # Unwritten enemy slots and the official player slot: defaults.
        self.assertTrue(np.all(data["spell_cooldown_set"][:, :, 1:] == -1.0))
        self.assertTrue(np.all(data["spell_cooldown_set"][:, 0, :] == -1.0))
        for col in CONTRACT:
            if col in ("spell_cooldown_set", "spell_self_damage_elem"):
                continue
            self.assertEqual(0, int(np.count_nonzero(data[col][:, 0, :])),
                             col)
        self.assertEqual(0, int(np.count_nonzero(
            data["spell_self_damage_elem"][:, 0])))


class Wave2ContractTests(unittest.TestCase):
    """w49-s2a: `build_dataset.build` registers + emits the wave2 rows."""

    @classmethod
    def setUpClass(cls):
        cls.data = _cached_build("legacy_8_5", 8, 5)

    def test_every_wave2_column_present_with_contract_shape(self):
        for col in CONTRACT_WAVE2:
            self.assertIn(col, self.data, col)
            want = ((8, 5, 4, 5) if col in ("spell_buff_resist",
                                             "spell_buff_active")
                    else (8, 5, 4))
            self.assertEqual(want, self.data[col].shape, col)
            self.assertEqual(np.float32, self.data[col].dtype, col)

    def test_untyped_rows_read_wave2_defaults(self):
        data = self.data
        # Boostable by default: only an explicit False gates.
        self.assertTrue(bool((data["spell_range_can_boost"] == 1.0).all()))
        # All-zero by adapter contract (no per-target buffed state).
        self.assertEqual(0.0, float(data["spell_buff_active"].max()))
        # Buff/range/telezone families type honest zeros on both row
        # sources here (official rows via `columns_from_record`,
        # invented enemy lines); grid-align player values come from the
        # encyclopedia characteristics and are not pinned zero.
        for col in CONTRACT_WAVE2:
            if col in ("spell_range_can_boost", "spell_buff_resist",
                       "spell_buff_active", "spell_test_los",
                       "spell_cast_in_line", "spell_cast_in_diagonal"):
                continue
            self.assertEqual(0, int(np.count_nonzero(data[col])), col)

    def test_priced_touch_rows_reach_wave2_enemy_tables(self):
        data = _cached_build("priced_8_11", 8, 11, touch=_PricedTouch(), stats={})
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        for key, want in PRICED_ROW.items():
            col = "spell_" + key
            if col not in CONTRACT_WAVE2 or key == "buff_resist":
                continue
            np.testing.assert_array_equal(
                data[col][:, 1:, 0][alive],
                np.full(int(alive.sum()), want, dtype=np.float32), col)
        np.testing.assert_array_equal(
            data["spell_buff_resist"][:, 1:, 0][alive],
            np.broadcast_to(
                np.array(PRICED_ROW["buff_resist"], dtype=np.float32),
                (int(alive.sum()), 5)))
        # Player slot stays on the boostable default (official rows
        # carry no range_can_boost carriage).
        self.assertTrue(bool((data["spell_range_can_boost"][:, 0, :] == 1.0).all()))


class TriggerContractTests(unittest.TestCase):
    """w51-emitcomplete: `build_dataset.build` registers + emits the
    788/293 trigger-rule contract (env.TRIGGER_TABLES), mech-gated
    exactly like live_adapter staging: absent on legacy builds,
    present under `mech_tables=True`, priced row values flowing
    through both write loops."""

    COLUMNS = ("spell_punishment_cap", "spell_punishment_duration",
               "spell_charge_basic", "spell_charge_spell",
               "spell_charge_duration")
    ROW_KEYS = ("punishment_cap", "punishment_duration", "charge_basic",
                "charge_spell", "charge_duration")

    def test_trigger_tables_mech_gated_present_with_shape(self):
        legacy = _cached_build("legacy_8_5", 8, 5)
        for col in self.COLUMNS:
            self.assertNotIn(col, legacy, col)
        mech = _cached_build("mech_8_5", 8, 5, mech_tables=True)
        for col in self.COLUMNS:
            self.assertIn(col, mech, col)
            self.assertEqual((8, 5, 4), mech[col].shape, col)
            self.assertEqual(np.float32, mech[col].dtype, col)

    def test_priced_touch_rows_reach_the_trigger_enemy_tables(self):
        data = _cached_build("priced_mech_8_11", 8, 11, touch=_PricedTouch(), stats={},
                             mech_tables=True)
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        for key in self.ROW_KEYS:
            np.testing.assert_array_equal(
                data["spell_" + key][:, 1:, 0][alive],
                np.full(int(alive.sum()), PRICED_ROW[key], dtype=np.float32),
                err_msg=key)

    def test_priced_player_row_flows_through_fill_ally(self):
        mech = _cached_build("mech_8_5", 8, 5, mech_tables=True)
        tables = {k: v.copy() for k, v in mech.items()
                  if k.startswith("spell_")}
        spec = {
            "hp": np.zeros((8, 5), dtype=np.float32),
            "max_hp": np.zeros((8, 5), dtype=np.float32),
            "ap_max": np.zeros((8, 5), dtype=np.float32),
            "mp_max": np.zeros((8, 5), dtype=np.float32),
            "power": np.zeros((8, 5), dtype=np.float32),
            "res": np.zeros((8, 5, 5), dtype=np.float32),
            "dist": np.zeros((8, 5), dtype=np.float32),
            "initiative": np.zeros((8, 5), dtype=np.float32),
            "alive": np.zeros((8, 5), dtype=bool),
            "level": np.zeros((8, 5), dtype=np.float32),
        }
        build_dataset._fill_ally(
            0, 0, 10, {10: [("Fake", [dict(PRICED_ROW)])]}, 4,
            np.random.default_rng(0), tables, spec, {},
            [], np.zeros((8, 1), dtype="<U24"), mech_tables=True)
        for key in self.ROW_KEYS:
            self.assertEqual(PRICED_ROW[key],
                             float(tables["spell_" + key][0, 0, 0]), key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
