from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
BRAIN = ROOT / "dofus-network"
for path in (str(TOOLS), str(BRAIN)):
    if path not in sys.path:
        sys.path.insert(0, path)

import wsp_detector as det  # noqa: E402


class DetectorMathTests(unittest.TestCase):
    def test_separable_toy_auroc_is_one_and_control_is_near_half(self):
        rng = np.random.default_rng(0)
        n = 200
        marked = np.array([True] * n + [False] * n)
        x = rng.normal(0, 0.3, (2 * n, 4))
        x[:n, 0] += 3.0
        summary = det.summarize_detector(x, marked, control_seed=0)
        self.assertEqual(summary["real"]["auroc"], 1.0)
        self.assertEqual(summary["real"]["fire_rate_marked"], 1.0)
        self.assertEqual(summary["real"]["fire_rate_unmarked"], 0.0)
        self.assertLess(abs(summary["control"]["auroc"] - 0.5), 0.08)

    def test_auroc_ties_and_reversal(self):
        self.assertEqual(det.auroc([0.5, 0.5], [True, False]), 0.5)
        self.assertEqual(det.auroc([2.0, 1.0], [False, True]), 0.0)
        self.assertEqual(det.auroc([2.0, 1.0], [True, False]), 1.0)
        with self.assertRaises(ValueError):
            det.auroc([1.0, 2.0], [True, True])

    def test_direction_is_unit_and_aligned_with_mean_difference(self):
        x = np.array([[3.0, 1.0], [1.0, 1.0], [0.0, 0.0], [0.0, 2.0]])
        labels = np.array([True, True, False, False])
        direction, norm = det.detector_direction(x, labels)
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0)
        self.assertAlmostEqual(norm, float(np.linalg.norm([2.0, 0.0])))
        np.testing.assert_allclose(direction, [1.0, 0.0])

    def test_classify_gap_mirrors_wsp_program_outcome_rules(self):
        cases = [
            # teacher_spell, teacher_target, head_spell, head_target, has_cast, in_mask, n_spells
            ((-1, 0, 0, 0, True, True, 4), "teacher_spell_not_bound"),
            ((0, -1, 0, 0, True, True, 4), "teacher_target_not_bound"),
            ((1, 2, 1, 2, True, True, 4), "agree"),
            ((4, 0, 4, 0, False, False, 4), "agree"),
            ((1, 2, 4, 0, True, False, 4), "head_pass_teacher_cast_masked"),
            ((1, 2, 4, 0, True, True, 4), "head_pass_teacher_cast_legal"),
            ((1, 2, 0, 0, True, False, 4), "wrong_spell_teacher_masked"),
            ((1, 2, 0, 0, True, True, 4), "wrong_spell_teacher_legal"),
            ((4, 0, 1, 0, False, False, 4), "teacher_no_cast_head_cast"),
            ((1, 2, 1, 3, True, True, 4), "wrong_target"),
        ]
        for args, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(det.classify_gap(*args), expected)

    def test_default_mark_prefers_summon_then_first_non_ok_present(self):
        self.assertEqual(det.default_mark({"agree": 10, "summon_gap": 5}), "summon_gap")
        self.assertEqual(
            det.default_mark({"agree": 10, "wrong_target": 12,
                              "wrong_spell_teacher_legal": 9}),
            "wrong_spell_teacher_legal")
        self.assertIsNone(det.default_mark({"agree": 10}))

    def test_default_mark_never_picks_encounter_kind(self):
        # Encounter-pack boards carry no solver teacher: the kind is outside
        # the gap taxonomy, so a default run must fall through to exit 2
        # with counts rather than separating a class nobody labelled.
        self.assertIsNone(det.default_mark(
            {"agree": 10, det.ENCOUNTER_KIND: 12}))
        self.assertNotIn(det.ENCOUNTER_KIND, det.ALL_CLASSES)
        self.assertNotIn(det.ENCOUNTER_KIND, det.GAP_TAXONOMY)

    def test_layer_names(self):
        self.assertEqual(det.canonical_layer("final", 2), "trunk")
        self.assertEqual(det.canonical_layer("block1_mlp1", 2), "block1_mlp1")
        self.assertIsNone(det.canonical_layer("block2", 2))
        self.assertIsNone(det.canonical_layer("value1", 2))
        self.assertIn("block1_mlp1_in", det.valid_layers(2))


class RealCheckpointSmokeTests(unittest.TestCase):
    """Bounded run on the selfplay checkpoint when one is present in this checkout.

    Outcome is one of two stated branches: exit 0 with a direction of the reported
    activation dim, or exit 2 whose JSON error lists class counts (marked class too
    small on these boards). A missing checkpoint asserts the clean missing-file error.
    """

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = det.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_selfplay_checkpoint_smoke_or_clean_error(self):
        checkpoint = BRAIN / "models" / "encounter_selfplay.pkl"
        if not checkpoint.is_file():
            code, _out, err = self._run(["--checkpoint", str(checkpoint)])
            self.assertEqual(code, 2)
            self.assertIn("checkpoint not found", json.loads(err)["error"])
            return
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "detector.json"
            code, out, err = self._run(
                ["--checkpoint", str(checkpoint), "--boards", "48",
                 "--json", str(out_path)])
            if code == 2:
                document = json.loads(err)
                self.assertIn("class_counts", document)
                self.assertIn("wrong_target", document["class_counts"])
                return
            self.assertEqual(code, 0, err)
            self.assertIn("wsp_detector (diagnostic only", out)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(report["weight_edits"])
            self.assertGreaterEqual(report["n_marked"], det.MIN_BOARDS)
            self.assertEqual(len(report["direction"]), report["activation_dim"])
            self.assertIn("auroc", report["real"])
            self.assertIn("auroc", report["control"])


def _find_cra_warmstart():
    rel = "kaggle-out/backup-tmp/final-dataset-staging/warmstart_cra_default.pkl"
    for root in Path(__file__).resolve().parents:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


CRA_WARMSTART = _find_cra_warmstart()


@unittest.skipUnless(CRA_WARMSTART,
                     "cra warmstart not found under any ancestor checkout")
class EncounterCheckpointTests(unittest.TestCase):
    """Wide checkpoint: defined behaviour is clean exit 2 with counts.

    Boards are pack rows with no solver teacher, so no mark class applies;
    the run must collect them binding-free (binding_errors == 0) and exit 2
    listing encounter_no_teacher counts -- never a matmul traceback.
    """

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = det.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_observe_runtime_error_in_encounter_probe_exits_2_clean_json(self):
        # The encounter probe `observe` sits outside the per-board binding
        # try: a non-ValueError there must still be clean exit-2 JSON.
        from unittest.mock import patch
        with patch("combat.encounter.env.observe",
                   side_effect=RuntimeError("probe boom")):
            code, _out, err = self._run(
                ["--checkpoint", str(CRA_WARMSTART), "--boards", "16"])
        self.assertEqual(code, 2)
        self.assertNotIn("Traceback", err)
        document = json.loads(err)
        self.assertIn("RuntimeError", document["error"])
        self.assertIn("probe boom", document["error"])
        self.assertEqual(document["binding_errors"], 0)
        self.assertEqual(document["feat_dim"], 81)

    def test_cra_warmstart_exits_2_with_encounter_counts(self):
        code, _out, err = self._run(
            ["--checkpoint", str(CRA_WARMSTART), "--boards", "16"])
        self.assertEqual(code, 2)
        self.assertNotIn("matmul", err)
        self.assertNotIn("Traceback", err)
        document = json.loads(err)
        self.assertEqual(document["binding_errors"], 0)
        self.assertEqual(document["feat_dim"], 81)
        self.assertEqual(document["global_dim"], 13)
        self.assertEqual(document["board_source"]["source"], "encounter_pack")
        self.assertGreaterEqual(
            document["class_counts"][det.ENCOUNTER_KIND], det.MIN_BOARDS)
        self.assertEqual(document["class_counts"][det.ENCOUNTER_KIND],
                         document["boards_collected"])


if __name__ == "__main__":
    unittest.main()
