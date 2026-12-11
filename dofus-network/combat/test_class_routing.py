"""Per-instance class routing: the right checkpoint for the character asking.

The witnesses are about identity, not about strength. Whether a specialist beats
the generalist is a measurement (`tools/compare_policies.py`); what these tests
pin is that a request is scored by the checkpoint of the class that asked, that
two characters on one brain do not share a class, and that a checkpoint whose
observation width disagrees with the live binding is refused instead of scoring
a different observation.

Contract pinned here, read from `models/class_model_policy.json` and
`combat/live_policy.py`: classes the live table serves by `specialist` (iop,
cra, ...) route to their specialist; classes it vetoes to `generalist` (sram:
held_out_regression) are served by the generalist even when detected. The
RoutingTests are hermetic — `load_params_config` and `checkpoint_for` are
stubbed with synthetic params of the live 49/9 geometry — so they pass with no
specialist checkpoint on disk at all. The live table and the checkpoints are
gitignored runtime artifacts; the on-disk witness below skips explicitly in a
bare checkout that has neither.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import class_registry
from combat.encounter.class_registry import (breed_kits, checkpoint_for, detect_class,
                                             observation_width, serving_decision)
from combat.encounter.env import Config


def kit_payload(slug: str, character: int = 1, count: int = 8) -> dict:
    ids = sorted(breed_kits()[slug])[:count]
    return {"character_id": character,
            "spells": [{"id": int(i), "name": f"spell{i}"} for i in ids]}


def _synthetic_params(enc_width: int = 49, glob_width: int = 9, hidden: int = 8) -> dict:
    """Params of the live 49/9 observation geometry, shaped only as far as
    `observation_width` and the routing cache inspect them."""
    return {
        "enc1": [np.zeros((enc_width, hidden), dtype=np.float32),
                 np.zeros(hidden, dtype=np.float32)],
        "glob": [np.zeros((glob_width, hidden), dtype=np.float32),
                 np.zeros(hidden, dtype=np.float32)],
    }


def _synthetic_load(path):
    """`load_params_config` stand-in: 49/9 params, or 67/9 for the wide fixture."""
    width = 67 if "wide" in Path(path).name else 49
    return _synthetic_params(width), Config()


class DetectClassTests(unittest.TestCase):
    def test_a_class_kit_names_its_own_class(self):
        for slug in breed_kits():
            with self.subTest(slug=slug):
                name, detail = detect_class(kit_payload(slug))
                self.assertEqual(slug, name, detail)
                self.assertEqual("kit", detail["source"])

    def test_an_explicit_breed_wins_over_the_kit(self):
        payload = kit_payload("sram")
        payload["breed_id"] = 9
        name, detail = detect_class(payload)
        self.assertEqual("cra", name)
        self.assertEqual("explicit", detail["source"])

    def test_a_payload_without_spells_identifies_nothing(self):
        name, detail = detect_class({"character_id": 5, "spells": []})
        self.assertIsNone(name)
        self.assertEqual("no_spell_ids", detail["reason"])

    def test_a_foreign_kit_is_not_a_class(self):
        name, detail = detect_class({"spells": [{"id": 999999}, {"id": 999998}]})
        self.assertIsNone(name)
        self.assertEqual("weak_overlap", detail["reason"])

    def test_every_served_specialist_class_has_a_checkpoint_on_disk(self):
        # Only classes the live table serves as specialist need a checkpoint
        # file: vetoed classes (serve=generalist) are played by the generalist
        # through the measured_veto path in live_policy. The table itself is a
        # gitignored runtime artifact, so a bare checkout skips explicitly
        # instead of failing on files that were never tracked.
        if not class_registry.POLICY_PATH.is_file():
            self.skipTest("no class_model_policy.json in this checkout")
        missing = [slug for slug in breed_kits()
                   if serving_decision(slug)[0] == "specialist"
                   and checkpoint_for(slug) is None]
        self.assertEqual([], missing)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Hermetic checkpoint loading: synthetic 49/9 params for every path, so
        # no specialist (or generalist) .pkl needs to exist on disk. Identity
        # assertions below (distinct cached params per class) still exercise
        # the real cache/activation code in live_policy.
        patcher = mock.patch("combat.live_policy.load_params_config",
                             side_effect=_synthetic_load)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        from combat.live_policy import LivePolicy
        cls.policy = LivePolicy()

    def setUp(self):
        # Pin the veto table: these tests are about identity and geometry, and they
        # must not flip when a new measurement vetoes a class the fixtures happen to
        # use (iop/cra are the still-served specialists). The veto itself has its
        # own tests with their own tables, including the live sram row below.
        patcher = mock.patch.object(class_registry, "serving_policy", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        # Virtual specialist paths only; the stubbed loader above never reads
        # them, and no fake .pkl is created.
        path_patcher = mock.patch.object(
            class_registry, "checkpoint_for",
            side_effect=lambda slug, models_dir=None: (
                Path(models_dir or class_registry.MODELS_DIR)
                / f"encounter_policy_{slug}.pkl"))
        path_patcher.start()
        self.addCleanup(path_patcher.stop)
        self.policy._by_character.clear()
        self.policy._models.clear()
        self.policy._activate(None)

    def test_the_class_checkpoint_replaces_the_generalist_for_that_request(self):
        self.policy._route(kit_payload("iop", character=11))
        self.assertEqual("iop", self.policy.model_class)
        self.assertTrue(str(self.policy.checkpoint).endswith("encounter_policy_iop.pkl"))
        self.assertEqual("specialist", self.policy.model_source)

    def test_two_characters_on_one_brain_do_not_share_a_class(self):
        self.policy._route(kit_payload("iop", character=11))
        iop_params = self.policy.params
        self.policy._route(kit_payload("cra", character=22))
        self.assertEqual("cra", self.policy.model_class)
        self.assertIsNot(iop_params, self.policy.params)
        self.policy._route(kit_payload("iop", character=11))
        self.assertIs(iop_params, self.policy.params)

    def test_an_unidentifiable_turn_keeps_its_own_characters_class(self):
        self.policy._route(kit_payload("iop", character=11))
        self.policy._route({"character_id": 11, "spells": [{"id": 999999}]})
        self.assertEqual("iop", self.policy.model_class)
        self.assertEqual("sticky", self.policy.model_detail["source"])

    def test_an_unknown_character_falls_back_to_the_generalist(self):
        self.policy._route(kit_payload("iop", character=11))
        self.policy._route({"character_id": 77, "spells": [{"id": 999999}]})
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_class_switch_moves_the_same_character(self):
        self.policy._route(kit_payload("iop", character=11))
        self.policy._route(kit_payload("cra", character=11))
        self.assertEqual("cra", self.policy.model_class)

    def test_the_kill_switch_restores_the_generalist(self):
        with mock.patch.dict(os.environ, {"DOFUS_CLASS_MODELS": "off"}):
            self.policy._route(kit_payload("iop", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_measured_regression_is_vetoed(self):
        table = {"classes": {"cra": {"serve": "generalist",
                                     "reason": "held_out_regression",
                                     "evidence": {"greedy": {"gap": -0.21}}}}}
        with mock.patch.object(class_registry, "serving_policy", return_value=table):
            self.policy._route(kit_payload("cra", character=33))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("measured_veto", self.policy.model_detail["reason"])
        self.assertEqual("generalist", self.policy.model_source)

    def test_sram_is_vetoed_to_the_generalist_by_the_live_table(self):
        # The live contract for sram (models/class_model_policy.json):
        # serve=generalist, reason=held_out_regression. Detection still names
        # sram; live_policy's measured_veto serves it from the generalist.
        if class_registry.POLICY_PATH.is_file():
            live = json.loads(class_registry.POLICY_PATH.read_text(
                encoding="utf-8"))["classes"]["sram"]
            self.assertEqual("generalist", live["serve"])
            self.assertEqual("held_out_regression", live["reason"])
        table = {"classes": {"sram": {"serve": "generalist",
                                      "reason": "held_out_regression",
                                      "evidence": {"greedy": {"gap": -0.015625}}}}}
        with mock.patch.object(class_registry, "serving_policy", return_value=table):
            self.policy._route(kit_payload("sram", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("measured_veto", self.policy.model_detail["reason"])
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_wider_checkpoint_is_refused(self):
        # (67, 9) is no layout at all (boss is 67/13): the registry gate
        # refuses it and the generalist serves, with the width recorded.
        wide = _synthetic_params(67)
        self.assertEqual((67, 9), observation_width(wide))
        with mock.patch.object(class_registry, "checkpoint_for",
                               return_value=Path("synthetic_wide_checkpoint.pkl")):
            self.policy._route(kit_payload("iop", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("width_mismatch", self.policy.model_detail["reason"])
        self.assertEqual((67, 9), self.policy.model_detail["width"])
        self.assertEqual((49, 9), self.policy.model_detail["expected"])
        self.assertEqual((49, 9), self.policy.model_detail["emitted_width"])
        self.assertEqual("generalist", self.policy.model_detail["served_by"])
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_wide_checkpoint_whose_layout_the_binding_emits_is_admitted(self):
        # w42-serving: 69/9 (mech) and 87/13 (boss+mech) specialists are
        # admitted because plan_value can emit exactly those layouts;
        # the width is no longer required to equal the generalist's.
        for enc, glob in ((69, 9), (87, 13)):
            with self.subTest(width=(enc, glob)):
                self.policy._models.clear()
                self.policy._activate(None)
                params = _synthetic_params(enc, glob)
                with mock.patch(
                        "combat.live_policy.load_params_config",
                        return_value=(params, Config())):
                    self.policy._route(kit_payload("iop", character=11))
                self.assertEqual("iop", self.policy.model_class)
                self.assertEqual("specialist", self.policy.model_source)
                self.assertIs(params, self.policy.params)
                self.policy._activate(None)

    def test_an_unknown_width_checkpoint_is_refused(self):
        params = _synthetic_params(999, 9)
        with mock.patch("combat.live_policy.load_params_config",
                        return_value=(params, Config())):
            self.policy._route(kit_payload("iop", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("width_mismatch", self.policy.model_detail["reason"])
        self.assertEqual((999, 9), self.policy.model_detail["width"])
        self.assertEqual("generalist", self.policy.model_source)


class CellObsLayoutTests(unittest.TestCase):
    """S6: the 5th (cell_obs) layout flag. Legacy layouts keep their exact
    widths and 4-tuple canonical form; cell layouts are +5 feat with the
    same globals, collision-free against every legacy width at 4 spells,
    and a cell checkpoint is admitted only on a cell binding."""

    LEGACY64 = {49, 53, 61, 65, 67, 69, 71, 73, 79, 81, 83, 85, 87, 91, 99, 103}
    CELL64 = {54, 58, 66, 70, 72, 74, 76, 78, 84, 86, 88, 90, 92, 96, 104, 108}

    def test_width_enumeration_collision_free_at_4_spells(self):
        from combat import plan_value

        layouts = class_registry._all_layouts()
        self.assertEqual(32, len(layouts))
        dims = [class_registry.layout_dims(lay, 4) for lay in layouts]
        self.assertEqual(32, len(set(dims)))                    # (feat, glob)
        self.assertEqual(32, len({d[0] for d in dims}))         # feat alone
        legacy = {d[0] for lay, d in zip(layouts, dims) if len(lay) == 4}
        cell = {d[0] for lay, d in zip(layouts, dims) if len(lay) == 5}
        self.assertEqual(self.LEGACY64, legacy)
        self.assertEqual(self.CELL64, cell)
        self.assertEqual({w + 5 for w in legacy}, cell)
        self.assertFalse(legacy & cell)
        # The plan_value mirror resolves the same widths to the same tuples.
        for lay, (feat, glob) in zip(layouts, dims):
            self.assertEqual(lay, plan_value.layout_for_width((feat, glob)))
            self.assertEqual(lay, class_registry.layout_for_width((feat, glob)))

    def test_layout_dims_formula_sane_at_spells_1_to_6(self):
        from combat import plan_value

        for spells in range(1, 7):
            for lay in class_registry._all_layouts():
                rules, mech, summons, powervec, cell = \
                    tuple(lay) + (False,) * (5 - len(lay))
                want = (13 + (4 if powervec else 0) + (18 if rules else 0)
                        + (5 if cell else 0)
                        + spells * (9 + (5 if mech else 0)
                                    + (3 if summons else 0)),
                        9 + (4 if summons else 0) + (4 if rules else 0))
                self.assertEqual(want, class_registry.layout_dims(lay, spells))
                self.assertEqual(want, plan_value.layout_dims(lay, spells))

    def test_spellings_pad_the_cell_flag_false(self):
        from combat import plan_value

        self.assertEqual((True, False, False, False),
                         plan_value.normalize_layout((True, False, False)))
        self.assertEqual((True, False, False, False, True),
                         plan_value.normalize_layout((True, False, False, False, True)))
        self.assertEqual((True, False, False, False, True),
                         plan_value.normalize_layout("boss+cell"))
        self.assertEqual((False, False, False, False, True),
                         plan_value.normalize_layout({"cell_obs": True}))
        self.assertEqual((False, False, False, False),
                         class_registry.layout_for_width((49, 9)))
        self.assertEqual((False, False, False, False, True),
                         class_registry.layout_for_width((54, 9)))

    def test_cell_checkpoint_admitted_only_on_cell_layout(self):
        from combat import plan_value

        cfg = Config()
        cell_tables, cell_spec = plan_value._allocate_encounter(
            cfg, 1, obs_width=54)
        legacy_tables, legacy_spec = plan_value._allocate_encounter(cfg, 1)
        params54 = _synthetic_params(54, 9)
        admitted, detail = class_registry.admit_checkpoint(
            params54, cell_tables, cell_spec)
        self.assertTrue(admitted, detail)
        self.assertEqual("ok", detail["reason"])
        self.assertEqual((False, False, False, False, True),
                         detail["emitted_layout"])
        with self.assertLogs("combat.encounter.class_registry",
                             level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                params54, legacy_tables, legacy_spec)
        self.assertFalse(admitted)
        self.assertEqual("width_mismatch", detail["reason"])
        self.assertEqual((54, 9), detail["width"])
        self.assertEqual((49, 9), detail["emitted_width"])
        # And the legacy direction: 49 admitted on legacy, refused on cell.
        admitted, detail = class_registry.admit_checkpoint(
            _synthetic_params(49, 9), legacy_tables, legacy_spec)
        self.assertTrue(admitted, detail)
        with self.assertLogs("combat.encounter.class_registry",
                             level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(49, 9), cell_tables, cell_spec)
        self.assertFalse(admitted)
        self.assertEqual("width_mismatch", detail["reason"])


def _spawn_poll_payload(*, enemy_hp, fight_id=77, publish_fight=True,
                        round_=3, my_id=1, enemy_id=42) -> dict:
    """One live poll in the warmup payload's shape, foe max_hp unpublished."""
    payload = {
        "in_fight": True, "in_preparation": False, "is_my_turn": True,
        "my_id": my_id, "my_cell": 100, "map_id": 1, "round": round_,
        "cells": [3] * 560,
        "my_stats": {"strength": 100, "intelligence": 0, "chance": 0,
                     "agility": 0, "power": 0, "damage": 0,
                     "critical_hit": 0, "heals": 0},
        "spells": [{"id": 1, "name": "warmup", "ap_cost": 2,
                    "min_range": 1, "range": 4, "requires_los": True,
                    "castable": True, "casts_this_turn": 0,
                    "max_cast_per_turn": 2, "max_cast_per_target": 2,
                    "effects": [{"effect_id": 100, "dice_num": 5,
                                 "dice_side": 5}],
                    "critical_effects": []}],
        "fighters": [
            {"id": my_id, "name": "me", "cell": 100, "team": "player",
             "is_me": True, "alive": True, "hp": 500, "max_hp": 500,
             "ap": 6, "max_ap": 6, "mp": 3, "max_mp": 3, "level": 10,
             "spells": []},
            {"id": enemy_id, "name": "foe", "cell": 101, "team": "enemy",
             "is_me": False, "alive": True, "hp": enemy_hp, "level": 5,
             "spells": [{"id": 2, "name": "bite", "ap_cost": 2,
                         "min_range": 1, "range": 2, "requires_los": True,
                         "effects": [{"effect_id": 97, "dice_num": 3,
                                      "dice_side": 3}],
                         "critical_effects": []}]},
        ],
    }
    if publish_fight:
        payload["fight_id"] = fight_id
    return payload


class SpawnHpTrackingTests(unittest.TestCase):
    """Persistent spawn_hp through live_policy across fresh-Board polls.

    `decide` reparses a Board per poll, so plan_value's board-stash fallback
    would reset every poll and `spawn_hp` (sent only when max_hp is absent)
    would degrade to that poll's current hp. The policy now holds one dict
    per fight and threads it into every board_encounter/rank_plans call;
    these tests pin first-seen survival across polls (captured at the
    matcher profile and at both plan_value call sites) and reset on fight
    change. Hermetic like RoutingTests: synthetic 49/9 params, no checkpoint
    on disk read.
    """

    @classmethod
    def setUpClass(cls):
        patcher = mock.patch("combat.live_policy.load_params_config",
                             side_effect=_synthetic_load)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        from combat.live_policy import LivePolicy
        cls.policy = LivePolicy()

    def setUp(self):
        self.policy._by_character.clear()
        tracker = getattr(self.policy, "_spawn_hp_by_id", None)
        if isinstance(tracker, dict):
            tracker.clear()
        self.policy._spawn_hp_identity = None
        self.policy._value_ready = False
        self.policy._activate(None)

    def _board(self, **kwargs):
        from combat.battle_solver import Board
        return Board.from_fight_state(_spawn_poll_payload(**kwargs))

    def test_first_seen_hp_reaches_the_matcher_profile_on_both_polls(self):
        from combat.encounter import live_adapter
        from combat.plan_value import _boss_columns, normalize_layout

        seen_profiles = []
        trackers = []

        def fake_boss_spec_columns(casts, profiles, _n, _private):
            seen_profiles.append(
                {slot: dict(profile) for slot, profile in profiles.items()})
            return {}

        cfg = self.policy.cfg
        layout = normalize_layout((69, 9))  # mech: a non-legacy profile send
        with mock.patch.object(live_adapter, "boss_spec_columns",
                               fake_boss_spec_columns):
            for hp in (1000, 350):  # same actor id, hp drops between polls
                board = self._board(enemy_hp=hp)
                tracker = self.policy._spawn_hp_tracker(board)
                trackers.append(tracker)
                _boss_columns(board, cfg, layout, spawn_hp_by_id=tracker)
        self.assertIs(trackers[0], trackers[1])
        self.assertIs(trackers[0], self.policy._spawn_hp_by_id)
        self.assertEqual({42: 1000.0}, self.policy._spawn_hp_by_id)
        # The profile handed to the matcher keeps the FIRST hp on poll 2,
        # and still sends no max_hp (unpublished suppresses it byte-for-byte).
        self.assertEqual([1000.0, 1000.0],
                         [seen[1]["spawn_hp"] for seen in seen_profiles])
        for seen in seen_profiles:
            self.assertNotIn("max_hp", seen[1])

    def test_value_choice_threads_the_tracker_into_rank_plans(self):
        from combat import plan_value

        self.policy._value_ready = True
        seen = []

        def fake_rank_plans(_params, board, plans, cfg=None, **kwargs):
            seen.append(kwargs.get("spawn_hp_by_id"))
            # What the real rank_plans does first (even at legacy layout):
            # record this board's sightings into the threaded tracker.
            plan_value._record_board_spawn_hp(
                board, cfg, kwargs.get("spawn_hp_by_id"))
            return [(0.5, plans[0])]

        with mock.patch.object(plan_value, "rank_plans", fake_rank_plans):
            for hp in (1000, 350):
                board = self._board(enemy_hp=hp)
                plan = self.policy._current_plan(board)
                picked = self.policy._value_choice(board, [plan, plan])
                self.assertIs(plan, picked)
        self.assertEqual(2, len(seen))
        self.assertIs(seen[0], seen[1])
        self.assertIs(seen[0], self.policy._spawn_hp_by_id)
        self.assertEqual({42: 1000.0}, self.policy._spawn_hp_by_id)

    def test_decide_threads_the_tracker_into_board_encounter(self):
        from combat import plan_value
        from combat.live_policy import LivePolicy

        seen = []

        def fake_board_encounter(board, _plan, cfg, **kwargs):
            seen.append(kwargs.get("spawn_hp_by_id"))
            plan_value._record_board_spawn_hp(
                board, cfg, kwargs.get("spawn_hp_by_id"))
            return {}, {}

        policy = self.policy
        saved = {name: policy.__dict__.get(name)
                 for name in ("_bundle", "_choose", "_realize")}

        def restore():
            for name, value in saved.items():
                if value is None:
                    policy.__dict__.pop(name, None)
                else:
                    policy.__dict__[name] = value

        self.addCleanup(restore)
        policy._bundle = lambda *args, **kwargs: ({}, {})
        policy._choose = lambda _logits, _masks: (1, 0, 0, 0.5, 0.0)
        policy._realize = lambda *_args: ({"type": "pass"}, False, "stub")
        with mock.patch("combat.live_policy.board_encounter",
                        fake_board_encounter), \
                mock.patch.object(LivePolicy, "_solver_first",
                                  lambda *_args: False):
            for hp in (1000, 350):
                result = policy.decide(_spawn_poll_payload(enemy_hp=hp))
                self.assertTrue(result["ok"], result)
        self.assertEqual(2, len(seen))
        self.assertIs(seen[0], seen[1])
        self.assertIs(seen[0], policy._spawn_hp_by_id)
        self.assertEqual({42: 1000.0}, policy._spawn_hp_by_id)

    def test_tracker_resets_when_the_fight_id_changes(self):
        from combat.plan_value import _record_board_spawn_hp

        cfg = self.policy.cfg
        first = self._board(enemy_hp=1000, fight_id=77)
        tracker = self.policy._spawn_hp_tracker(first)
        _record_board_spawn_hp(first, cfg, tracker)
        self.assertEqual({42: 1000.0}, tracker)

        second = self._board(enemy_hp=640, fight_id=88)
        same = self.policy._spawn_hp_tracker(second)
        self.assertIs(tracker, same)  # one dict per session, cleared in place
        self.assertEqual({}, same)
        _record_board_spawn_hp(second, cfg, same)
        self.assertEqual({42: 640.0}, same)

    def test_tracker_resets_on_round_regression_without_a_fight_id(self):
        # fight_id 0 is the unpublished sentinel (see _spawn_hp_tracker):
        # the boundary falls back to the actor plus round regression.
        from combat.plan_value import _record_board_spawn_hp

        cfg = self.policy.cfg
        tracker = None
        for round_, hp, expected in ((3, 1000, 1000.0), (4, 700, 1000.0),
                                     (1, 500, 500.0)):
            board = self._board(enemy_hp=hp, fight_id=0, round_=round_)
            current = self.policy._spawn_hp_tracker(board)
            if tracker is not None:
                self.assertIs(tracker, current)
            tracker = current
            _record_board_spawn_hp(board, cfg, tracker)
            self.assertEqual({42: expected}, tracker)
        # A different acting character on the same brain resets too, even
        # with no fight signal: ids must not leak across characters.
        board = self._board(enemy_hp=300, fight_id=0, round_=1, my_id=9)
        current = self.policy._spawn_hp_tracker(board)
        self.assertIs(tracker, current)
        self.assertEqual({}, current)


if __name__ == "__main__":
    unittest.main()
