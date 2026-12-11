"""Encounter-native localisation for `tools/wsp_encounter.py`.

Laws pinned here:

  taxonomy  pure classification mirrors wsp_program outcome_rules: agree,
            head_pass/wrong_spell split by teacher-in-spell-mask,
            teacher_no_cast_head_cast, wrong_target;
  routing   a feat-49 selfplay checkpoint is refused with a clean exit-2
            JSON error naming `wsp_program.py` (that path stays untouched),
            before any LivePolicy is built;
  encounter a real foggernaut-low checkpoint (feat 81) localises pack rows:
            exit 0, decisions > 0, binding_errors == 0, and the primary
            class counts sum to the decisions taken;
  determinism the same seed reproduces identical class counts and margins.

Real assets are gitignored local files, found by walking this file's
ancestors (a linked worktree resolves through the main checkout / home),
the `test_wsp_read.py` pattern.
"""

from __future__ import annotations

import io
import json
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BRAIN = ROOT / "dofus-network"
for _p in (str(TOOLS), str(BRAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_encounter as we  # noqa: E402


def _find_asset(rel):
    for root in Path(__file__).resolve().parents:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


FOGG_LOW = _find_asset("kaggle-out/slot3/encounter_policy_foggernaut_low.pkl")


class ClassifyTaxonomyTests(unittest.TestCase):
    def test_cast_agree_needs_same_target(self):
        self.assertEqual(
            we.classify_encounter(1, 2, 1, 2, True, True, 4), "agree")
        self.assertEqual(
            we.classify_encounter(1, 2, 1, 3, True, True, 4), "wrong_target")

    def test_pass_agree_and_teacher_no_cast(self):
        self.assertEqual(
            we.classify_encounter(4, 0, 4, 0, False, True, 4), "agree")
        self.assertEqual(
            we.classify_encounter(4, 0, 1, 2, False, True, 4),
            "teacher_no_cast_head_cast")

    def test_head_pass_split_by_teacher_mask(self):
        self.assertEqual(
            we.classify_encounter(0, 1, 4, 0, True, True, 4),
            "head_pass_teacher_cast_legal")
        self.assertEqual(
            we.classify_encounter(0, 1, 4, 0, True, False, 4),
            "head_pass_teacher_cast_masked")

    def test_wrong_spell_split_by_teacher_mask(self):
        self.assertEqual(
            we.classify_encounter(0, 1, 2, 1, True, True, 4),
            "wrong_spell_teacher_legal")
        self.assertEqual(
            we.classify_encounter(0, 1, 2, 1, True, False, 4),
            "wrong_spell_teacher_masked")


class SelfplayRoutingTests(unittest.TestCase):
    def test_feat49_checkpoint_rejected_cleanly_for_wsp_program(self):
        payload = {"feat_dim": 49, "global_dim": 9,
                   "data": "/kaggle/input/x/enc_cra_default.npz", "params": {}}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "selfplay.pkl"
            ckpt.write_bytes(pickle.dumps(payload))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = we.main(["--checkpoint", str(ckpt), "--rows", "4"])
        self.assertEqual(code, 2)
        document = json.loads(err.getvalue())
        self.assertIn("wsp_program.py", json.dumps(document))
        self.assertEqual(document["board_source"]["source"], "selfplay")
        self.assertEqual(document["board_source"]["feat_dim"], 49)


@unittest.skipUnless(FOGG_LOW, "foggernaut-low checkpoint not found under any "
                               "ancestor checkout")
class FoggLowEncounterTests(unittest.TestCase):
    def _run(self, rows, out):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = we.main(["--checkpoint", str(FOGG_LOW),
                            "--rows", str(rows), "--seed", "7",
                            "--json", str(out)])
        self.assertEqual(code, 0)
        return json.loads(Path(out).read_text(encoding="utf-8"))

    def test_foggernaut_low_localises_without_binding_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            document = self._run(16, Path(tmp) / "encounter.json")
        summary = document["summary"]
        self.assertEqual(summary["board_source"]["source"], "encounter_pack")
        self.assertEqual(summary["feat_dim"], 81)
        self.assertEqual(summary["boards_attempted"], 16)
        self.assertGreater(summary["policy_decisions"], 0)
        self.assertEqual(summary["binding_errors"], 0)
        self.assertIsNone(summary["first_error"])
        self.assertEqual(summary["class_counts_sum"],
                         summary["policy_decisions"])
        # Stratified split: per-class counts by pack_first_team sum back
        # to the pooled totals, and ft0+ft1 accounts for every attempt.
        by_ft = summary["class_counts_by_pack_first_team"]
        self.assertIn("0", by_ft)
        self.assertIn("1", by_ft)
        for kind, total in summary["class_counts"].items():
            self.assertEqual(
                sum(stratum.get(kind, 0) for stratum in by_ft.values()),
                total)
        self.assertEqual(
            sum(sum(by_ft[ft].values()) for ft in ("0", "1")),
            summary["boards_attempted"])
        self.assertEqual(
            summary["pack_first_team_totals"]["0"]
            + summary["pack_first_team_totals"]["1"],
            summary["boards_attempted"])
        self.assertEqual(len(document["episodes"]),
                         summary["policy_decisions"])
        self.assertIn("_heuristic_actions", summary["teacher"]["entrypoint"])
        self.assertEqual(summary["conditioning"]["first_team_forced"], 0)
        self.assertIsNotNone(summary["spell_logit_gap_policy_minus_teacher"])
        self.assertLessEqual(len(summary["top_margin_examples"]), 6)

    def test_seed_repeat_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self._run(16, Path(tmp) / "a.json")["summary"]
            second = self._run(16, Path(tmp) / "b.json")["summary"]
        self.assertEqual(first["class_counts"], second["class_counts"])
        self.assertEqual(first["spell_logit_gap_policy_minus_teacher"],
                         second["spell_logit_gap_policy_minus_teacher"])
        self.assertEqual(first["move_disagreements"],
                         second["move_disagreements"])


if __name__ == "__main__":
    unittest.main()
