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


if __name__ == "__main__":
    unittest.main()
