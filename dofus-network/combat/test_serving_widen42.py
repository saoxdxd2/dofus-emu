"""Widened live serving: mech/boss checkpoints (69/9, 87/13, ...) are servable.

Mech/boss checkpoints were trainable but not servable: `plan_value` emitted
only the 7 legacy tables (49/9 observation) whatever checkpoint scored the
plan, and `class_registry`'s gate compared every specialist against the
generalist's 49/9 binding. These tests pin the widened contract:

(a) the legacy 49/9 allocation is unchanged (same keys/order/shapes/spec);
(b) a 69-wide allocation emits the mech/physics table families with the
    shapes `env` consumes, and `observe` really emits 69/9 (likewise
    87/13, 67/13, 61/13 for the other canonical widths);
(c) the registry admits a checkpoint exactly when the emitted table set
    matches its declared width, and refuses (with a log) otherwise;
(d) a missing `combat.encounter.monster_match` module degrades boss
    identity to unresolved instead of crashing allocation or adapter build.

Hermetic like `test_class_routing`: no checkpoint file is read; synthetic
params carry the widths the gate inspects.
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import numpy as np

from combat import plan_value
from combat.battle_solver import LiveEffect, TurnPlan
from combat.encounter import class_registry
from combat.encounter.env import Config, initial_state, observe
from combat.test_battle_solver import board_with, cell, fighter, live_spell


def _synthetic_params(feat: int, glob: int, hidden: int = 8) -> dict:
    return {
        "enc1": [np.zeros((feat, hidden), dtype=np.float32),
                 np.zeros(hidden, dtype=np.float32)],
        "glob": [np.zeros((glob, hidden), dtype=np.float32),
                 np.zeros(hidden, dtype=np.float32)],
    }


def _observed_dims(tables, spec, cfg) -> tuple:
    state = initial_state(spec, tables, cfg)
    acting = np.ones((spec["hp"].shape[0],), dtype=np.int32)
    obs, glob, _mask = observe(state, tables, cfg, acting_team=acting)
    return obs.shape[-1], glob.shape[-1]


def _plan(board) -> TurnPlan:
    return TurnPlan(
        actions=[], final_cell=board.my_cell, remaining_ap=int(board.my_ap),
        remaining_mp=float(board.my_mp), expected_damage=0.0,
        expected_healing=0.0, kills=[], score=0.0,
        final_hp={f.id: int(f.hp) for f in board.fighters})


class Legacy49UnchangedTests(unittest.TestCase):
    def test_default_allocation_is_the_legacy_set(self):
        cfg = Config()
        tables, spec = plan_value._allocate_encounter(cfg, 3)
        self.assertEqual(list(plan_value.TABLE_KEYS), list(tables))
        for key in plan_value.TABLE_KEYS:
            self.assertEqual((3, cfg.n_actors, cfg.spells), tables[key].shape, key)
        self.assertEqual(np.int32, tables["spell_element"].dtype)
        self.assertEqual(bool, tables["spell_ally"].dtype)
        self.assertEqual(np.float32, tables["spell_ap"].dtype)
        self.assertEqual(
            ["hp", "max_hp", "ap_max", "mp_max", "power", "res", "dist",
             "initiative", "alive", "first_team"], list(spec))
        self.assertEqual((3, cfg.n_actors), spec["power"].shape)
        self.assertEqual((3, cfg.n_actors, 5), spec["res"].shape)
        self.assertTrue(np.all(spec["dist"] == 12.0))

    def test_explicit_49_spellings_match_default(self):
        cfg = Config()
        base_tables, base_spec = plan_value._allocate_encounter(cfg, 2)
        for width in (49, (49, 9), "49/9", "legacy"):
            tables, spec = plan_value._allocate_encounter(cfg, 2, obs_width=width)
            self.assertEqual(list(base_tables), list(tables), width)
            self.assertEqual(list(base_spec), list(spec), width)
            for key in base_tables:
                self.assertEqual(base_tables[key].dtype, tables[key].dtype, key)

    def test_legacy_observation_is_49_9(self):
        cfg = Config()
        tables, spec = plan_value._allocate_encounter(cfg, 2)
        self.assertEqual((49, 9), _observed_dims(tables, spec, cfg))


class Mech69AllocationTests(unittest.TestCase):
    def test_69_emits_mech_families_with_serving_shapes(self):
        cfg = Config()
        tables, spec = plan_value._allocate_encounter(cfg, 2, obs_width=69)
        # Legacy seven first, in legacy order; wide families after.
        self.assertEqual(list(plan_value.TABLE_KEYS),
                         [k for k in tables if k in plan_value.TABLE_KEYS])
        for key in ("spell_kill", "spell_push", "spell_ap_delta",
                    "spell_mp_delta", "spell_duration",
                    "spell_triggered_start_of_turn",
                    "spell_triggered_end_of_turn",
                    "spell_state_add", "spell_state_remove",
                    "spell_state_duration", "spell_shield",
                    "spell_buff_ap", "spell_buff_mp", "spell_buff_power",
                    "spell_buff_range", "spell_buff_shield",
                    "spell_max_cast_turn", "spell_max_cast_target",
                    "spell_max_cast_fight", "spell_initial_cooldown",
                    "spell_global_cooldown", "spell_min_cast_interval",
                    "spell_duration_cut", "spell_dispel_spell",
                    "spell_dispel_all", "spell_roll_clamp",
                    "spell_steal_damage", "spell_triggered_start_of_turn_heal",
                    "spell_immunity_spell", "spell_cooldown_mod",
                    "spell_self_damage", "spell_self_heal",
                    "spell_dmg_min", "spell_dmg_max"):
            self.assertIn(key, tables, key)
            self.assertEqual((2, cfg.n_actors, cfg.spells), tables[key].shape, key)
            self.assertEqual(np.float32, tables[key].dtype, key)
        for key in ("spell_buff_resist", "spell_damage_elem",
                    "spell_triggered_start_of_turn_elem",
                    "spell_triggered_end_of_turn_elem"):
            self.assertEqual((2, cfg.n_actors, cfg.spells, 5),
                             tables[key].shape, key)
        self.assertEqual((2, cfg.n_actors, cfg.spells, cfg.n_actors),
                         tables["spell_buff_active"].shape)
        self.assertEqual((2, cfg.n_actors, cfg.spells),
                         tables["spell_ids"].shape)
        self.assertEqual(np.int32, tables["spell_ids"].dtype)
        self.assertTrue(np.all(tables["spell_ids"] == -1))
        # 69 is mech-only: no summon block (that would be 81) and no rules.
        self.assertNotIn("spell_summon_bodies", tables)
        self.assertNotIn("rule_kind", spec)
        self.assertIn("monster_id", spec)
        self.assertIn("boss", spec)

    def test_69_observation_is_69_9(self):
        cfg = Config()
        tables, spec = plan_value._allocate_encounter(cfg, 1, obs_width=69)
        self.assertEqual((69, 9), _observed_dims(tables, spec, cfg))

    def test_other_canonical_widths_observe_at_their_widths(self):
        cfg = Config()
        cases = {87: (87, 13), 67: (67, 13), 61: (61, 13), 49: (49, 9)}
        for width, dims in cases.items():
            with self.subTest(width=width):
                tables, spec = plan_value._allocate_encounter(
                    cfg, 1, obs_width=width)
                self.assertEqual(dims, _observed_dims(tables, spec, cfg))
        boss_tables, boss_spec = plan_value._allocate_encounter(
            cfg, 1, obs_width=67)
        self.assertIn("rule_kind", boss_spec)
        self.assertNotIn("spell_kill", boss_tables)
        summon_tables, summon_spec = plan_value._allocate_encounter(
            cfg, 1, obs_width=61)
        self.assertIn("spell_summon_bodies", summon_tables)
        self.assertNotIn("spell_kill", summon_tables)
        self.assertNotIn("rule_kind", summon_spec)
        mech_boss_tables, mech_boss_spec = plan_value._allocate_encounter(
            cfg, 1, obs_width=87)
        self.assertIn("spell_kill", mech_boss_tables)
        self.assertIn("rule_kind", mech_boss_spec)
        self.assertEqual(np.int32, mech_boss_spec["rule_kind"].dtype)

    def test_internal_rows_price_mech_columns_off_live_spells(self):
        cfg = Config()
        push_spell = live_spell(
            id=2001, effects=(LiveEffect(97, 10, 12), LiveEffect(5, 2, 2),
                              LiveEffect(101, 1, 1)))
        board = board_with(cell(20, 20), cell(22, 20), spells=[push_spell])
        tables, spec = plan_value.board_encounter(
            board, _plan(board), cfg, as_jax=False, obs_width=69)
        # Player slot 0, spell slot 0: push 5 -> +2 cells, AP loss 101 -> -1.
        self.assertEqual(2.0, float(tables["spell_push"][0, 0, 0]))
        self.assertEqual(-1.0, float(tables["spell_ap_delta"][0, 0, 0]))
        self.assertEqual(2001, int(tables["spell_ids"][0, 0, 0]))
        self.assertGreater(float(tables["spell_damage"][0, 0, 0]), 0.0)

    def test_adapter_rows_copy_through_the_staging_mapping(self):
        cfg = Config()
        board = board_with(cell(20, 20), cell(22, 20))
        row = {"spell_id": 66, "ap": 3.0, "rmin": 1.0, "rmax": 4.0,
               "damage": 0.0, "heal": 0.0, "element": 1, "ally": False,
               "kill": 1.0, "triggered_start_of_turn": 7.0,
               "state_add_id": 950.0, "state_add_duration": 2.0,
               "buff_ap": 2.0, "shield_points": 40.0,
               "duration_cut": 1.0, "self_damage": 5.0,
               "cooldown_set": 3.0, "damage_elem": (0, 9, 0, 0, 0)}
        tables, spec = plan_value.board_encounter(
            board, _plan(board), cfg, as_jax=False, obs_width=87,
            player_rows=[row])
        self.assertEqual(1.0, float(tables["spell_kill"][0, 0, 0]))
        self.assertEqual(7.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(950.0, float(tables["spell_state_add"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_state_duration"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_buff_ap"][0, 0, 0]))
        self.assertEqual(40.0, float(tables["spell_shield"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_duration_cut"][0, 0, 0]))
        self.assertEqual(5.0, float(tables["spell_self_damage"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_cooldown_set"][0, 0, 0]))
        self.assertEqual(66, int(tables["spell_ids"][0, 0, 0]))
        np.testing.assert_allclose([0, 9, 0, 0, 0],
                                   tables["spell_damage_elem"][0, 0, 0])
        # A missing cooldown_set key is the -1 "no set" default, not 0.
        self.assertEqual(-1.0, float(tables["spell_cooldown_set"][0, 0, 1]))


class RegistryAdmissionTests(unittest.TestCase):
    def _emitted(self, width):
        cfg = Config()
        return plan_value._allocate_encounter(cfg, 1, obs_width=width)

    def test_matching_widths_are_admitted(self):
        for feat, glob in ((49, 9), (69, 9), (87, 13), (67, 13), (61, 13)):
            with self.subTest(width=(feat, glob)):
                tables, spec = self._emitted(feat)
                admitted, detail = class_registry.admit_checkpoint(
                    _synthetic_params(feat, glob), tables, spec)
                self.assertTrue(admitted, detail)
                self.assertEqual((feat, glob), detail["width"])

    def test_mismatched_width_is_refused_and_logged(self):
        tables69, spec69 = self._emitted(69)
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(49, 9), tables69, spec69)
        self.assertFalse(admitted)
        self.assertEqual("width_mismatch", detail["reason"])
        # A mech checkpoint over the legacy binding is refused the same way.
        tables49, spec49 = self._emitted(49)
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(69, 9), tables49, spec49)
        self.assertFalse(admitted)
        self.assertEqual("width_mismatch", detail["reason"])
        # 67/9 (the old synthetic "wide" shape) matches no layout at all.
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_for_width(
                (67, 9), tables49, spec49)
        self.assertFalse(admitted)
        self.assertIn(detail["reason"], ("width_mismatch", "unknown_width"))


class MissingMonsterMatchTests(unittest.TestCase):
    """(d) No identity module -> unresolved, never a crash."""

    def _boss_board(self, **fighter_kw):
        fields = {"is_boss": True, "creature_generic_id": None}
        fields.update(fighter_kw)
        foe = fighter(2, "Some Boss", cell(22, 20), "enemy", **fields)
        board = board_with(cell(20, 20), cell(22, 20))
        board.fighters = [board.fighters[0], foe]
        return board

    def test_boss_allocation_survives_missing_module(self):
        cfg = Config()
        board = self._boss_board()
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": None}):
            tables, spec = plan_value.board_encounter(
                board, _plan(board), cfg, as_jax=False, obs_width=87)
        self.assertEqual((1, cfg.n_actors), spec["rule_kind"].shape)
        self.assertEqual(np.int32, spec["monster_id"].dtype)
        # Unresolved under the block: no id, but the fighter's own boss
        # flag still reads, and rule columns stay the zero block.
        self.assertEqual(0, int(spec["monster_id"][0, 1]))
        self.assertTrue(bool(spec["boss"][0, 1]))
        self.assertEqual(0, int(spec["rule_kind"][0, 1]))

    def test_explicit_generic_id_still_feeds_boss_rules(self):
        # 2864 is a supported invuln_trigger boss in the shipped rule table.
        cfg = Config()
        board = self._boss_board(creature_generic_id=2864)
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": None}):
            _tables, spec = plan_value.board_encounter(
                board, _plan(board), cfg, as_jax=False, obs_width=87)
        self.assertEqual(2864, int(spec["monster_id"][0, 1]))
        self.assertEqual(1, int(spec["rule_kind"][0, 1]))  # invuln_trigger

    def test_adapter_helper_and_build_survive_missing_module(self):
        from combat.encounter.live_adapter import FightAdapter, boss_spec_columns
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": None}):
            self.assertEqual({}, boss_spec_columns(
                {1: [{"spell_id": 1}]}, {1: {"max_hp": 100.0}}, 5))
            adapter = FightAdapter(Config())
            fighters = [
                {"name": "me", "hp": 100, "cell": cell(20, 20), "is_me": True},
                {"name": "Purple Piwi", "hp": 50, "cell": cell(22, 20),
                 "is_me": False},
            ]
            spec, _tables, _slots, _grades = adapter.build(fighters, [])
        self.assertNotIn("rule_kind", spec)
        self.assertNotIn("monster_id", spec)

    def test_fake_module_resolution_wires_boss_rules(self):
        from combat.encounter.live_adapter import boss_spec_columns
        fake = types.ModuleType("combat.encounter.monster_match")
        fake.resolve = lambda casts, profile: {   # noqa: E731 - stub
            "monster_id": 2864, "candidates": [2864], "margin": 1.0}
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": fake}):
            frag = boss_spec_columns(
                {1: [{"spell_id": 1}]}, {1: {"max_hp": 100.0}}, 5, None)
        self.assertEqual(2864, int(frag["monster_id"][0, 1]))
        self.assertTrue(bool(frag["boss"][0, 1]))
        self.assertEqual(1, int(frag["rule_kind"][0, 1]))


if __name__ == "__main__":
    unittest.main()
