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


class SentinelOmissionTests(unittest.TestCase):
    """w43: absent matcher profile fields are omitted, never sentinelled.

    `monster_match` treats every present field as an exact grade
    constraint, so `max_hp=0`, unpublished all-zero resists and current
    ap/mp used to zero the candidate set. Pins: (a) a fighter with
    `max_hp=0` + unpublished resists still resolves by casts + level +
    ap/mp maxima; (b) current ap is never sent as `ap_max`, and
    `max_ap=0` sends no `ap_max` key at all; (c) the live-adapter
    grade-missing path omits the same way. Blue Larva (31, grade 1:
    level 29, AP 8, MP 3, spells 5160/5162/5164) is the real-table
    fixture throughout.
    """

    def _foe_board(self, **overrides):
        fields = {"hp": 240, "max_hp": 0, "ap": 2, "mp": 1, "level": 29,
                  "max_ap": 8, "max_mp": 3, "spells": (),
                  "spell_ids": (5160, 5162, 5164), "resist_percent": ()}
        fields.update(overrides)
        foe = fighter(2, "Blue Larva", cell(22, 20), "enemy", **fields)
        board = board_with(cell(20, 20), cell(22, 20))
        board.fighters = [board.fighters[0], foe]
        return board

    def _captured_profile(self, **overrides):
        from combat.encounter import live_adapter
        captured = {}

        def fake(casts, profiles, _n, _monsters=None):
            captured["casts"] = casts
            captured["profiles"] = profiles
            return {}

        cfg = Config()
        board = self._foe_board(**overrides)
        with mock.patch.object(live_adapter, "boss_spec_columns", fake):
            plan_value.board_encounter(
                board, _plan(board), cfg, as_jax=False, obs_width=87)
        return captured["casts"][1], captured["profiles"][1]

    def test_a_unpublished_max_hp_and_resists_still_resolve(self):
        cfg = Config()
        board = self._foe_board()
        _tables, spec = plan_value.board_encounter(
            board, _plan(board), cfg, as_jax=False, obs_width=87)
        self.assertEqual(31, int(spec["monster_id"][0, 1]))
        self.assertFalse(bool(spec["boss"][0, 1]))

    def test_b_current_ap_mp_never_sent_and_absent_maxima_omitted(self):
        casts, profile = self._captured_profile(ap_dodge=2)
        self.assertEqual([{"spell_id": sid}
                          for sid in (5160, 5162, 5164)], casts)
        self.assertEqual(8.0, profile["ap_max"])  # max_ap, never ap=2
        self.assertEqual(3.0, profile["mp_max"])  # max_mp, never mp=1
        self.assertEqual(29.0, profile["level"])
        self.assertEqual(2, profile["ap_dodge"])
        self.assertNotIn("mp_dodge", profile)  # unpublished stays absent
        self.assertNotIn("max_hp", profile)  # max_hp=0 publishes nothing
        self.assertNotIn("res", profile)  # resist_percent=() unpublished

        _casts, profile = self._captured_profile(max_ap=0, max_mp=0)
        self.assertNotIn("ap_max", profile)
        self.assertNotIn("mp_max", profile)

    def test_published_all_zero_resists_send_by_presence_not_value(self):
        # All-zero grades are real (3009 in monsters.jsonl): a published
        # all-zero tuple must constrain, an unpublished element must not.
        all_zero = tuple((name, 0) for name in plan_value.ELEMENTS)
        _casts, profile = self._captured_profile(resist_percent=all_zero)
        self.assertEqual([0.0] * 5, profile["res"])
        _casts, profile = self._captured_profile(
            resist_percent=(("fire", 10),))
        self.assertEqual([None, None, 10.0, None, None], profile["res"])

    def test_c_live_adapter_grade_missing_omits_sentinels(self):
        from combat.encounter.live_adapter import FightAdapter
        seen = {}

        def resolve(casts, profile):
            seen["casts"] = casts
            seen["profile"] = profile
            return {"monster_id": 31, "candidates": [31], "margin": 1.0}

        fake = types.ModuleType("combat.encounter.monster_match")
        fake.resolve = resolve
        adapter = FightAdapter(Config(spells=4, enemies=1))
        player = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                  "ap": 6, "mp": 3, "cell": cell(20, 20)}
        enemy = {"id": 2, "is_me": False,
                 "name": "Monster That Does Not Exist", "hp": 100,
                 "ap": 2, "mp": 1, "cell": cell(22, 20), "level": 29,
                 "spell_ids": [5160, 5162]}
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": fake}):
            spec, _t, _s, _g = adapter.build([player, enemy], [])
        # Grade missing (name unresolved): raw presence only -- hp/ap/mp
        # currents and the spec-array defaults (hp-as-max_hp, 6/3, zero
        # resists) never reach the matcher.
        self.assertEqual([{"spell_id": 5160}, {"spell_id": 5162}],
                         seen["casts"])
        profile = seen["profile"]
        for key in ("max_hp", "res", "ap_max", "mp_max"):
            self.assertNotIn(key, profile, key)
        self.assertEqual(29.0, profile["level"])
        self.assertEqual(31, int(spec["monster_id"][0, 1]))

        # Raw maxima actually published on the actor do send, as maxima.
        seen.clear()
        enemy.update({"max_hp": 240, "max_ap": 8, "max_mp": 3,
                      "resist_percent": {"neutral": 1, "earth": 6,
                                         "fire": 6, "water": -9,
                                         "air": -9}})
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": fake}):
            adapter.build([player, enemy], [])
        profile = seen["profile"]
        self.assertEqual(240.0, profile["max_hp"])
        self.assertEqual(8.0, profile["ap_max"])
        self.assertEqual(3.0, profile["mp_max"])
        self.assertEqual([1.0, 6.0, 6.0, -9.0, -9.0], profile["res"])

    def test_c_live_adapter_grade_missing_resolves_end_to_end(self):
        from combat.encounter.live_adapter import FightAdapter
        adapter = FightAdapter(Config(spells=4, enemies=1))
        adapter.monsters = {}  # graph grade absent: raw-only profile
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6,
             "mp": 3, "cell": cell(20, 20)},
            {"id": 2, "is_me": False, "name": "Blue Larva", "hp": 240,
             "ap": 2, "mp": 1, "cell": cell(22, 20), "level": 29,
             "spell_ids": [5160, 5162, 5164]},
        ]
        spec, _t, _s, _g = adapter.build(fighters, [])
        self.assertEqual(31, int(spec["monster_id"][0, 1]))


class SpawnHpFeedTests(unittest.TestCase):
    """w44: first-seen hp feeds `spawn_hp` only when max_hp is absent.

    Pins: (a) first sight sends spawn_hp=current hp with max_hp
    unpublished; (b) later lower-hp sightings keep the ORIGINAL
    spawn_hp -- via an explicit dict surviving fresh Board objects
    (live reparse), via the board-stashed dict on one Board, via the
    FightAdapter instance dict across build polls, and via
    replay_segment's fresh per-segment dict resetting between fights;
    (c) a published max_hp suppresses the spawn_hp key entirely (the
    sighting still records, so a later max_hp-less poll sends it).
    `monster_match` on this base ignores the unknown key; the
    life_points>=spawn_hp filter lands with matcherv2.
    """

    def _foe_board(self, hp=240, max_hp=0):
        fields = {"hp": hp, "max_hp": max_hp, "ap": 2, "mp": 1, "level": 29,
                  "max_ap": 8, "max_mp": 3, "spells": (),
                  "spell_ids": (5160, 5162, 5164), "resist_percent": ()}
        foe = fighter(2, "Blue Larva", cell(22, 20), "enemy", **fields)
        board = board_with(cell(20, 20), cell(22, 20))
        board.fighters = [board.fighters[0], foe]
        return board

    def _plan_profile(self, board, tracker=None, *, pass_tracker=False):
        from combat.encounter import live_adapter
        captured = {}

        def fake(casts, profiles, _n, _monsters=None):
            captured["profiles"] = profiles
            return {}

        kwargs = {"spawn_hp_by_id": tracker} if pass_tracker else {}
        with mock.patch.object(live_adapter, "boss_spec_columns", fake):
            plan_value.board_encounter(board, _plan(board), Config(),
                                       as_jax=False, obs_width=87, **kwargs)
        return captured["profiles"][1]

    def test_plan_value_first_sight_sends_spawn_hp_without_max_hp(self):
        tracker: dict = {}
        profile = self._plan_profile(self._foe_board(hp=240, max_hp=0),
                                     tracker, pass_tracker=True)
        self.assertEqual(240.0, profile["spawn_hp"])
        self.assertNotIn("max_hp", profile)
        self.assertEqual({2: 240.0}, tracker)

    def test_plan_value_later_lower_sighting_keeps_original(self):
        tracker: dict = {}
        self._plan_profile(self._foe_board(hp=240), tracker,
                           pass_tracker=True)
        # Fresh Board per poll (live reparse): the explicit dict is the
        # durable home, so hp=100 still sends the original 240.
        profile = self._plan_profile(self._foe_board(hp=100), tracker,
                                     pass_tracker=True)
        self.assertEqual(240.0, profile["spawn_hp"])
        # Reset semantics: clearing the dict makes the next sighting the
        # new first-seen (a new fight reusing fighter ids).
        tracker.clear()
        profile = self._plan_profile(self._foe_board(hp=100), tracker,
                                     pass_tracker=True)
        self.assertEqual(100.0, profile["spawn_hp"])

    def test_plan_value_board_stashed_tracker_without_explicit_dict(self):
        board = self._foe_board(hp=240)
        profile = self._plan_profile(board)
        self.assertEqual(240.0, profile["spawn_hp"])
        board.fighters[1] = self._foe_board(hp=100).fighters[1]
        profile = self._plan_profile(board)
        self.assertEqual(240.0, profile["spawn_hp"])
        plan_value.reset_spawn_hp_tracking(board=board)
        profile = self._plan_profile(board)
        self.assertEqual(100.0, profile["spawn_hp"])

    def test_plan_value_published_max_hp_suppresses_spawn_hp_key(self):
        tracker: dict = {}
        profile = self._plan_profile(self._foe_board(hp=240, max_hp=240),
                                     tracker, pass_tracker=True)
        self.assertEqual(240.0, profile["max_hp"])
        self.assertNotIn("spawn_hp", profile)
        # The sighting still recorded while suppressed...
        self.assertEqual({2: 240.0}, tracker)
        # ...so a later poll that drops max_hp sends the original.
        profile = self._plan_profile(self._foe_board(hp=100, max_hp=0),
                                     tracker, pass_tracker=True)
        self.assertEqual(240.0, profile["spawn_hp"])
        self.assertNotIn("max_hp", profile)

    def test_live_adapter_identity_profile_first_seen(self):
        from combat.encounter.live_adapter import _identity_profile
        tracker: dict = {}
        profile = _identity_profile(
            {"id": 2, "name": "X", "hp": 180}, {}, tracker)
        self.assertEqual(180.0, profile["spawn_hp"])
        self.assertNotIn("max_hp", profile)
        profile = _identity_profile(
            {"id": 2, "name": "X", "hp": 90}, {}, tracker)
        self.assertEqual(180.0, profile["spawn_hp"])
        # Grade-published max_hp suppresses the key but still records.
        tracker2: dict = {}
        profile = _identity_profile(
            {"id": 2, "name": "X", "hp": 90}, {"life_points": 300}, tracker2)
        self.assertEqual(300.0, profile["max_hp"])
        self.assertNotIn("spawn_hp", profile)
        profile = _identity_profile(
            {"id": 2, "name": "X", "hp": 50}, {}, tracker2)
        self.assertEqual(90.0, profile["spawn_hp"])
        # No tracker: this sighting is the first sight by definition.
        profile = _identity_profile({"id": 2, "name": "X", "hp": 70}, {})
        self.assertEqual(70.0, profile["spawn_hp"])

    def _adapter_enemy(self, hp, **extra):
        enemy = {"id": 2, "is_me": False,
                 "name": "Monster That Does Not Exist", "hp": hp,
                 "ap": 2, "mp": 1, "cell": cell(22, 20), "level": 29,
                 "spell_ids": [5160, 5162]}
        enemy.update(extra)
        return enemy

    def _adapter_player(self):
        return {"id": 1, "is_me": True, "name": "me", "hp": 200,
                "ap": 6, "mp": 3, "cell": cell(20, 20)}

    def test_live_adapter_build_polls_keep_original_spawn_hp(self):
        from combat.encounter.live_adapter import FightAdapter
        seen = {}

        def resolve(casts, profile):
            seen["profile"] = profile
            return {"monster_id": None, "candidates": [], "margin": 0.0}

        fake = types.ModuleType("combat.encounter.monster_match")
        fake.resolve = resolve
        adapter = FightAdapter(Config(spells=4, enemies=1))
        player = self._adapter_player()
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": fake}):
            adapter.build([player, self._adapter_enemy(100)], [])
            self.assertEqual(100.0, seen["profile"]["spawn_hp"])
            self.assertNotIn("max_hp", seen["profile"])
            # Next poll on the same adapter: lower hp, original sends.
            adapter.build([player, self._adapter_enemy(60)], [])
            self.assertEqual(100.0, seen["profile"]["spawn_hp"])
            # Published max_hp suppresses the key byte-for-byte.
            adapter.build([player, self._adapter_enemy(60, max_hp=240)], [])
            self.assertEqual(240.0, seen["profile"]["max_hp"])
            self.assertNotIn("spawn_hp", seen["profile"])
            # Instance reset: next sighting is the new first-seen.
            adapter.reset_spawn_hp_tracking()
            adapter.build([player, self._adapter_enemy(60)], [])
            self.assertEqual(60.0, seen["profile"]["spawn_hp"])

    def test_replay_segment_fresh_dict_per_segment(self):
        from combat.encounter.live_adapter import FightAdapter, replay_segment
        captured = {}

        def fake(casts, profiles, _n, _monsters=None):
            captured["profiles"] = profiles
            return {}

        def segment(hp_start, hp_poll):
            def f(fid, name, hp, is_me, at):
                return {"id": fid, "name": name, "hp": hp, "ap": 6,
                        "mp": 3, "cell": at, "is_me": is_me}
            return [
                {"event": "fight_start", "fight_id": 1,
                 "fighters": [f(1, "me", 200, True, cell(20, 20)),
                              f(2, "Monster That Does Not Exist", hp_start,
                                False, cell(22, 20))],
                 "spells": [], "new_log": []},
                {"event": "fight_tick", "round": 1,
                 "fighters": [f(1, "me", 200, True, cell(20, 20)),
                              f(2, "Monster That Does Not Exist", hp_poll,
                                False, cell(22, 20))],
                 "new_log": []},
            ]

        adapter = FightAdapter(Config(spells=2, enemies=1,
                                      sequential_casts=True))
        with mock.patch("combat.encounter.live_adapter.boss_spec_columns",
                        fake):
            rep = replay_segment(segment(240, 100), adapter)
            self.assertEqual(0, rep["steps_replayed"])
            # Build sighting is the fight_start poll: spawn = 240, not
            # the later poll's 100.
            profile = captured["profiles"][1]
            self.assertEqual(240.0, profile["spawn_hp"])
            self.assertNotIn("max_hp", profile)
            # A second segment on the same adapter starts fresh: the
            # local dict resets, the adapter instance dict stays empty.
            replay_segment(segment(100, 40), adapter)
            profile = captured["profiles"][1]
            self.assertEqual(100.0, profile["spawn_hp"])
            self.assertEqual({}, adapter._spawn_hp_by_id)


class DamagePhaseTwoTests(unittest.TestCase):
    """w48 matcher-damage wiring: two-phase resolve in the serving paths.

    Phase 1 is the historical `resolve(casts, profile)`; phase 2 (inside
    `live_adapter.boss_spec_columns`, shared by `plan_value._boss_columns`
    and `FightAdapter.build`) prices each surviving candidate's damaging
    spells post-resist and re-resolves with `expected_damage`. The Piwi
    fixture is the equal-HP collision pair phase 1 cannot separate
    (`spawn_hp` 220 leaves [492, 2790]: Pink Piwi grade 5 vs Dusty Piwi
    grade 1, both empirical kits covering the Pink casts). Real shipped
    Pink spells are single-level, so per-candidate pricing cannot diverge
    on the real graph; the level rows here are synthetic (7653 water
    16-20 EV 18 at the grade-30 pick, 54-60 EV 57 at the grade-40 pick)
    while grades, kits, profile and the resolver are the real shipped
    ones. Observed `dealt` 19.8 is the truth's priced EV (18 x the
    serving enemy-power 1.1, zero target resists); the rival prices at
    62.7, outside the matcher's +/-40% band around 19.8.
    """

    def _levels(self):
        def row(level_id, min_level, lo, hi):
            return {"level_id": level_id, "spell_id": 7653,
                    "min_player_level": min_level, "ap_cost": 3,
                    "min_range": 1, "range": 4,
                    "effects": [{"effect_id": 96, "dice_num": lo,
                                 "dice_side": hi}],
                    "critical_effects": []}
        return {101: row(101, 0, 16, 20), 102: row(102, 35, 54, 60)}

    def _monsters(self):
        return {
            492: {"grades": [{"grade": 5, "level": 30, "life_points": 220,
                              "action_points": 6, "movement_points": 3,
                              "neutral_res": 6, "earth_res": 6,
                              "fire_res": 6, "water_res": 6, "air_res": 6}]},
            2790: {"grades": [{"grade": 1, "level": 40, "life_points": 400,
                               "action_points": 5, "movement_points": 5,
                               "neutral_res": 30, "earth_res": 15,
                               "fire_res": 0, "water_res": 0,
                               "air_res": 25}]},
        }

    _PLAIN = [{"spell_id": sid} for sid in (7653, 7655, 7669, 7671)]
    _DAMAGED = [{"spell_id": 7653, "dealt": 19.8}] + _PLAIN[1:]

    def test_equal_hp_piwi_pair_resolves_only_with_damage(self):
        from combat.encounter.live_adapter import boss_spec_columns
        from combat.encounter.monster_match import resolve
        # Phase 1 alone is the known ambiguous pair, no guessing.
        baseline = resolve(self._PLAIN, {"spawn_hp": 220.0})
        self.assertEqual([492, 2790], baseline["candidates"])
        self.assertIsNone(baseline["monster_id"])
        # Damage-free serving path: still unresolved (empty fragment).
        plain = boss_spec_columns(
            {1: self._PLAIN}, {1: {"spawn_hp": 220.0}}, 5,
            self._monsters(), levels=self._levels())
        self.assertEqual({}, plain)
        # With observed damage priced per candidate, phase 2 separates.
        frag = boss_spec_columns(
            {1: self._DAMAGED}, {1: {"spawn_hp": 220.0}}, 5,
            self._monsters(), levels=self._levels())
        self.assertEqual(492, int(frag["monster_id"][0, 1]))
        self.assertFalse(bool(frag["boss"][0, 1]))

    def test_pricing_exception_leaves_phase1_result(self):
        from combat.encounter import live_adapter
        from combat.encounter.live_adapter import boss_spec_columns
        # Multi-candidate phase 1 + exploding pricing seam: the
        # unresolved phase-1 result stands, never a crash or a guess.
        with mock.patch.object(live_adapter, "expected_damage_by_elem",
                               side_effect=RuntimeError("pricing boom")):
            frag = boss_spec_columns(
                {1: self._DAMAGED}, {1: {"spawn_hp": 220.0}}, 5,
                self._monsters(), levels=self._levels())
        self.assertEqual({}, frag)
        # A phase-1-unique resolution (Blue Larva by name+grade) is
        # likewise untouched by a pricing fault, damage casts or not.
        casts = [{"spell_id": 5160}, {"spell_id": 5162, "dealt": 25.0},
                 {"spell_id": 5164}]
        profile = {"name": "Blue Larva", "level": 29.0, "ap_max": 8.0,
                   "mp_max": 3.0, "spawn_hp": 240.0}
        with mock.patch.object(live_adapter, "expected_damage_by_elem",
                               side_effect=RuntimeError("pricing boom")):
            frag = boss_spec_columns(
                {1: casts}, {1: profile}, 5,
                self._monsters(), levels=self._levels())
        self.assertEqual(31, int(frag["monster_id"][0, 1]))

    def test_plan_value_casts_carry_live_data_dealt(self):
        from combat.encounter import live_adapter
        captured = {}

        def fake(casts, profiles, _n, _monsters=None):
            captured["casts"] = casts
            captured["profiles"] = profiles
            return {}

        foe = fighter(2, "Pink Piwi", cell(22, 20), "enemy", hp=220,
                      max_hp=0, ap=6, mp=3, level=30, spells=(),
                      spell_ids=(7653, 7655, 7669, 7671),
                      resist_percent=())
        board = board_with(cell(20, 20), cell(22, 20))
        board.fighters = [board.fighters[0], foe]
        # live_data attribution shape: a SpellCast + its attributed loss
        # on this board's payload ring (`_fight_actions` owns the join).
        board.source_payload = {"battle_log": [
            {"type": "GameActionFightSpellCastMessage", "source": 2,
             "target": 1, "spell": 7653},
            {"type": "GameActionFightLifePointsLostMessage", "source": 2,
             "target": 1, "loss": -19.8},
        ]}
        cfg = Config()
        with mock.patch.object(live_adapter, "boss_spec_columns", fake):
            plan_value.board_encounter(
                board, _plan(board), cfg, as_jax=False, obs_width=87)
        self.assertEqual(self._DAMAGED, captured["casts"][1])
        # No published player resists / enemy power: no context keys are
        # added -- the damage-free profile is byte-identical to before.
        self.assertEqual({"level", "name", "spawn_hp"},
                         set(captured["profiles"][1]))
        # Without the payload ring the casts are exactly damage-free.
        board.source_payload = None
        with mock.patch.object(live_adapter, "boss_spec_columns", fake):
            plan_value.board_encounter(
                board, _plan(board), cfg, as_jax=False, obs_width=87)
        self.assertEqual(self._PLAIN, captured["casts"][1])

    def test_live_adapter_build_casts_carry_observed_damage_mean(self):
        from combat.encounter.live_adapter import FightAdapter
        seen = {}

        def resolve(casts, profile):
            seen["casts"] = casts
            seen["profile"] = profile
            return {"monster_id": 31, "candidates": [31], "margin": 1.0}

        fake = types.ModuleType("combat.encounter.monster_match")
        fake.resolve = resolve
        adapter = FightAdapter(Config(spells=4, enemies=1))
        player = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                  "ap": 6, "mp": 3, "cell": cell(20, 20),
                  "resist_percent": {"water": 20}}
        enemy = {"id": 2, "is_me": False,
                 "name": "Monster That Does Not Exist", "hp": 100,
                 "ap": 2, "mp": 1, "cell": cell(22, 20), "level": 29,
                 "spell_ids": [7653, 7669],
                 "observed_damage": [{"spell_id": 7653, "mean": 19.8,
                                       "hits": 2, "total": 39.6}]}
        with mock.patch.dict(sys.modules,
                             {"combat.encounter.monster_match": fake}):
            spec, _t, _s, _g = adapter.build([player, enemy], [])
        # Aggregated live_data slot (mean) folds onto the cast as dealt;
        # the undamaged spell stays a bare spell_id cast.
        self.assertEqual([{"spell_id": 7653, "dealt": 19.8},
                          {"spell_id": 7669}], seen["casts"])
        # The player's published resists ride along as phase-2 target
        # context (matcher phase 1 ignores the key).
        self.assertEqual([None, None, None, 20.0, None],
                         seen["profile"]["target_res"])
        self.assertEqual(31, int(spec["monster_id"][0, 1]))


class KillGateServingTests(unittest.TestCase):
    """Serving-side kill-gate staging (w49-planvaluegate).

    Reviewer killgate caveat (6): `plan_value` allocated no gate
    tables, so a serving env fell back to the legacy unconditional
    kill -- legit `A,F<id>` kills over-fired on any boss species.
    Gate tables now ride every mech layout (beside `spell_kill`, as
    in `live_adapter`'s mech block / `build_dataset` emission:
    creatures `[B, N, S, 8]` float32 0-padded, enemy/summoner
    `[B, N, S]` float32), filled from adapter row keys; rows with no
    gate data read the legacy permit (`kill_enemy` = own `kill`),
    and the legacy layout allocates no gate keys at all.
    """

    CFG = Config(allies=1, enemies=1, spells=2, max_rounds=8,
                 max_dist=12, casts_per_turn=4)
    MECH = (False, True, False, False)

    def _board(self, species, spells=None):
        board = board_with(cell(20, 20), cell(22, 20), spells=spells)
        # `Fighter` is frozen: the explicit generic id is the
        # payload-declared identity `_boss_columns` prefers.
        object.__setattr__(board.enemies[0], "creature_generic_id", species)
        return board

    def _hp_after(self, tables, spec):
        from dataclasses import replace

        from combat.encounter.backend import XP
        from combat.encounter.env import step

        def cast_once(cfg):
            conv = {k: XP.asarray(v) for k, v in tables.items()}
            sconv = {k: XP.asarray(v) for k, v in spec.items()}
            act = {"move": XP.asarray([[1, 1]], dtype="int32"),
                   "spell": XP.asarray([[0, 0]], dtype="int32"),
                   "target": XP.asarray([[1, 1]], dtype="int32")}
            state = step(initial_state(sconv, conv, cfg), act, conv, cfg)
            return float(np.asarray(state["hp"])[0, 1])

        return [cast_once(replace(self.CFG, sequential_casts=seq))
                for seq in (False, True)]

    def _adapter_row(self, **overrides):
        row = {"id": 3796, "ap": 3.0, "rmin": 1.0, "rmax": 6.0,
               "damage": 0.0, "heal": 0.0, "element": 0, "ally": False,
               "kill": 1.0}
        row.update(overrides)
        return row

    def test_mech_serving_state_carries_gate_tables_from_adapter_rows(self):
        row = self._adapter_row(kill_creatures=[3459], kill_enemy=1.0,
                                kill_summoner=0.0)
        board = self._board(2967)
        tables, spec = plan_value.board_encounter(
            board, _plan(board), self.CFG,
            first_team=0, player_rows=[row], as_jax=False,
            obs_width=self.MECH)
        self.assertEqual((1, 2, 2, 8), tables["spell_kill_creatures"].shape)
        self.assertEqual(np.float32, tables["spell_kill_creatures"].dtype)
        self.assertEqual((1, 2, 2), tables["spell_kill_enemy"].shape)
        self.assertEqual((1, 2, 2), tables["spell_kill_summoner"].shape)
        self.assertEqual(np.float32, tables["spell_kill_enemy"].dtype)
        self.assertEqual(np.float32, tables["spell_kill_summoner"].dtype)
        np.testing.assert_array_equal(
            [3459.0] + [0.0] * 7, tables["spell_kill_creatures"][0, 0, 0])
        self.assertEqual(1.0, float(tables["spell_kill_enemy"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_kill_summoner"][0, 0, 0]))
        self.assertEqual(2967, int(spec["monster_id"][0, 1]))

    def test_a_f_adapter_kill_does_not_fire_on_boss_in_serving_step(self):
        row = self._adapter_row(kill_creatures=[3459], kill_enemy=1.0,
                                kill_summoner=0.0)
        for species, expected in ((2967, 200.0), (3459, 0.0)):
            board = self._board(species)
            tables, spec = plan_value.board_encounter(
                board, _plan(board), self.CFG, first_team=0,
                player_rows=[row], as_jax=False, obs_width=self.MECH)
            for hp in self._hp_after(tables, spec):
                self.assertEqual(expected, hp, species)

    def test_summoner_adapter_kill_never_fires_on_matching_actor(self):
        row = self._adapter_row(kill_creatures=[4230], kill_enemy=0.0,
                                kill_summoner=1.0)
        board = self._board(4230)
        tables, spec = plan_value.board_encounter(
            board, _plan(board), self.CFG, first_team=0,
            player_rows=[row], as_jax=False, obs_width=self.MECH)
        self.assertEqual(1.0, float(tables["spell_kill_summoner"][0, 0, 0]))
        for hp in self._hp_after(tables, spec):
            self.assertEqual(200.0, hp)

    def test_absent_adapter_data_keeps_legacy_kill_outcome(self):
        # Internal rows carry no mask (`LiveEffect` has none): the
        # mechanics decode keeps the legacy permit, so the kill fires
        # on the boss exactly as the pre-gate serving path did.
        kill_spell = live_spell(id=4242, effects=(LiveEffect(141, 1, 1),))
        board = self._board(2967, spells=[kill_spell])
        tables, spec = plan_value.board_encounter(
            board, _plan(board), self.CFG, first_team=0, as_jax=False,
            obs_width=self.MECH)
        self.assertEqual(1.0, float(tables["spell_kill"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_kill_enemy"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_kill_summoner"][0, 0, 0]))
        self.assertTrue(np.all(tables["spell_kill_creatures"] == 0))
        for hp in self._hp_after(tables, spec):
            self.assertEqual(0.0, hp)

    def test_gate_tables_allocate_only_with_mech_layouts(self):
        cfg = Config()
        legacy, _spec = plan_value._allocate_encounter(cfg, 1)
        self.assertEqual(list(plan_value.TABLE_KEYS), list(legacy))
        for key in ("spell_kill_creatures", "spell_kill_enemy",
                    "spell_kill_summoner"):
            self.assertNotIn(key, legacy)
        for width in (67, 61):  # boss-only / summon-only: no spell_kill
            tables, _spec = plan_value._allocate_encounter(
                cfg, 1, obs_width=width)
            self.assertNotIn("spell_kill", tables)
            self.assertNotIn("spell_kill_creatures", tables)
        mech, _spec = plan_value._allocate_encounter(cfg, 1, obs_width=69)
        self.assertEqual((1, cfg.n_actors, cfg.spells, 8),
                         mech["spell_kill_creatures"].shape)


if __name__ == "__main__":
    unittest.main()
