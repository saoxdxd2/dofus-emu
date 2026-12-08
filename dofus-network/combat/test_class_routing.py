"""Per-instance class routing: the right checkpoint for the character asking.

The witnesses are about identity, not about strength. Whether a specialist beats
the generalist is a measurement (`tools/compare_policies.py`); what these tests
pin is that a request is scored by the checkpoint of the class that asked, that
two characters on one brain do not share a class, and that a checkpoint whose
observation width disagrees with the live binding is refused instead of scoring
a different observation.
"""

from __future__ import annotations

import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from combat.encounter import class_registry
from combat.encounter.class_registry import (breed_kits, checkpoint_for, detect_class,
                                             observation_width)


def kit_payload(slug: str, character: int = 1, count: int = 8) -> dict:
    ids = sorted(breed_kits()[slug])[:count]
    return {"character_id": character,
            "spells": [{"id": int(i), "name": f"spell{i}"} for i in ids]}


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

    def test_every_breed_has_a_checkpoint_on_disk(self):
        missing = [slug for slug in breed_kits() if checkpoint_for(slug) is None]
        self.assertEqual([], missing)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from combat.live_policy import LivePolicy
        cls.policy = LivePolicy()

    def setUp(self):
        # Pin the veto table: these tests are about identity and geometry, and they
        # must not flip when a new measurement vetoes a class the fixtures happen to
        # use. The veto itself has its own test with its own table.
        patcher = mock.patch.object(class_registry, "serving_policy", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.policy._by_character.clear()
        self.policy._activate(None)

    def test_the_class_checkpoint_replaces_the_generalist_for_that_request(self):
        self.policy._route(kit_payload("sram", character=11))
        self.assertEqual("sram", self.policy.model_class)
        self.assertTrue(str(self.policy.checkpoint).endswith("encounter_policy_sram.pkl"))
        self.assertEqual("specialist", self.policy.model_source)

    def test_two_characters_on_one_brain_do_not_share_a_class(self):
        self.policy._route(kit_payload("sram", character=11))
        sram_params = self.policy.params
        self.policy._route(kit_payload("iop", character=22))
        self.assertEqual("iop", self.policy.model_class)
        self.assertIsNot(sram_params, self.policy.params)
        self.policy._route(kit_payload("sram", character=11))
        self.assertIs(sram_params, self.policy.params)

    def test_an_unidentifiable_turn_keeps_its_own_characters_class(self):
        self.policy._route(kit_payload("sram", character=11))
        self.policy._route({"character_id": 11, "spells": [{"id": 999999}]})
        self.assertEqual("sram", self.policy.model_class)
        self.assertEqual("sticky", self.policy.model_detail["source"])

    def test_an_unknown_character_falls_back_to_the_generalist(self):
        self.policy._route(kit_payload("sram", character=11))
        self.policy._route({"character_id": 77, "spells": [{"id": 999999}]})
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_class_switch_moves_the_same_character(self):
        self.policy._route(kit_payload("sram", character=11))
        self.policy._route(kit_payload("iop", character=11))
        self.assertEqual("iop", self.policy.model_class)

    def test_the_kill_switch_restores_the_generalist(self):
        with mock.patch.dict(os.environ, {"DOFUS_CLASS_MODELS": "off"}):
            self.policy._route(kit_payload("sram", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_measured_regression_is_vetoed(self):
        self.policy._models.pop("cra", None)
        table = {"classes": {"cra": {"serve": "generalist",
                                     "reason": "held_out_regression",
                                     "evidence": {"greedy": {"gap": -0.21}}}}}
        with mock.patch.object(class_registry, "serving_policy", return_value=table):
            self.policy._route(kit_payload("cra", character=33))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("measured_veto", self.policy.model_detail["reason"])
        self.assertEqual("generalist", self.policy.model_source)

    def test_a_wider_checkpoint_is_refused(self):
        generalist = pickle.loads(Path(self.policy._generalist[2]).read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            wide = Path(tmp) / "wide.pkl"
            import numpy as np
            params = dict(generalist["params"])
            enc_w, enc_b = params["enc1"]
            params["enc1"] = [np.zeros((67, enc_w.shape[1]), dtype=enc_w.dtype), enc_b]
            payload = dict(generalist)
            payload["params"] = params
            wide.write_bytes(pickle.dumps(payload))
            self.assertEqual((67, 9), observation_width(params))
            with mock.patch.object(class_registry, "checkpoint_for", return_value=wide):
                self.policy._models.pop("sram", None)
                self.policy._route(kit_payload("sram", character=11))
        self.assertIsNone(self.policy.model_class)
        self.assertEqual("width_mismatch", self.policy.model_detail["reason"])
        self.assertEqual("generalist", self.policy.model_source)


if __name__ == "__main__":
    unittest.main()
