"""Paired-duel laws for `tools/wsp_duel.py`.

The laws under test:

  identity   arm == base gives exactly zero flips and identical win rates
             (synthetic records, then a real checkpoint on 32 real boards);
  pairing    both arms consume the same sampled rows and the same fixed
             key -- the identity law above is what proves it on hardware;
  flips      a perturbed arm reports integer discordant counts and real
             outcome changes (win->draw lands in the transition matrix,
             not in McNemar's win<->loss discordants);
  mcnemar    exact two-sided binomial p on (b, c), p = 1.0 at n = 0.

Perturbation choice (measured during development, fogg-low seed 7,
32 boards): `spell.bias[0] + 50` changed no outcome (0 flips; mean rounds
17.3 -> 13.3 -- actions moved, terminals did not, on an 27W/5D ceiling).
The real test therefore perturbs the pass slot (`spell.bias[cfg.spells]
+ 50`), measured at 27/32 outcome changes (1 win->loss, 26 win->draw).
The edit is built with `wsp_footprint`'s `--edits` loader
(`load_edits_spec` + `apply_edits`), the same representation footprint
screens with, and written as a wsp_program-style arm pickle.

The real-checkpoint tests follow `test_wsp_footprint.py`'s skip-if-absent
pattern: gitignored local assets found by walking ancestors of this file
(works from a linked worktree through the main checkout).
"""

from __future__ import annotations

import importlib.util
import io
import json
import pickle
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRAIN = ROOT / "dofus-network"
for _p in (ROOT, BRAIN, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location(
    "wsp_duel", Path(__file__).with_name("wsp_duel.py"))
duel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(duel)

import wsp_footprint as fp  # noqa: E402


def _find_asset(rel):
    for root in Path(__file__).resolve().parents:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


FOGG_LOW = _find_asset("kaggle-out/slot3/encounter_policy_foggernaut_low.pkl")
CRA_WARMSTART = _find_asset(
    "kaggle-out/backup-tmp/final-dataset-staging/warmstart_cra_default.pkl")
# Identity holds for any checkpoint (deterministic paired rollouts), so the
# cra warmstart is a safe fallback fixture; the perturbed expectation below
# was measured on fogg-low only.
IDENTITY_CHECKPOINT = FOGG_LOW or CRA_WARMSTART


def _record(base_winner, arm_winner, base_rounds=10, arm_rounds=10):
    return {"base_winner": base_winner, "arm_winner": arm_winner,
            "base_rounds": base_rounds, "arm_rounds": arm_rounds}


class OutcomeLawTests(unittest.TestCase):
    def test_outcome_labels(self):
        self.assertEqual(duel.outcome_label(0), "win")
        self.assertEqual(duel.outcome_label(1), "loss")
        self.assertEqual(duel.outcome_label(2), "draw")

    def test_mcnemar_exact_values(self):
        self.assertEqual(duel.mcnemar_exact(0, 0), (0, 1.0))
        n, p = duel.mcnemar_exact(9, 1)
        self.assertEqual(n, 10)
        self.assertAlmostEqual(p, 2 * (1 + 10) / 1024.0, places=12)
        self.assertEqual(duel.mcnemar_exact(1, 0), (1, 1.0))
        self.assertEqual(duel.mcnemar_exact(5, 5), (10, 1.0))

    def test_eval_length_mirrors_train(self):
        legacy = types.SimpleNamespace(max_rounds=24, sequential_casts=False,
                                       n_actors=5)
        sequential = types.SimpleNamespace(max_rounds=24,
                                           sequential_casts=True, n_actors=5)
        self.assertEqual(duel.eval_length(legacy), 48)
        self.assertEqual(duel.eval_length(sequential), 480)

    def test_identity_records_give_zero_flips(self):
        records = [_record(0, 0, 12, 12), _record(1, 1, 20, 20),
                   _record(2, 2, 24, 24)]
        summary = duel.summarize_pairs(records)
        self.assertEqual(summary["flips"],
                         {"baseW_to_armL": 0, "armW_to_baseL": 0})
        self.assertEqual(summary["outcome_changes"], 0)
        self.assertEqual(summary["mcnemar"],
                         {"b": 0, "c": 0, "n_discordant": 0, "p_two_sided": 1.0})
        self.assertEqual(summary["base_win_rate"], summary["arm_win_rate"])
        self.assertEqual(summary["mean_rounds_delta"], 0.0)
        self.assertEqual(sum(summary["transitions"].values()), 3)

    def test_flips_draws_and_rounds_accounted(self):
        records = [_record(0, 1, 10, 14),   # b: baseW -> armL
                   _record(1, 0, 18, 9),    # c: armW -> baseL
                   _record(0, 2, 11, 24),   # win -> draw: matrix, not b/c
                   _record(2, 2, 24, 24)]   # unchanged draw
        summary = duel.summarize_pairs(records)
        self.assertEqual(summary["flips"],
                         {"baseW_to_armL": 1, "armW_to_baseL": 1})
        self.assertEqual(summary["transitions"]["win->loss"], 1)
        self.assertEqual(summary["transitions"]["loss->win"], 1)
        self.assertEqual(summary["transitions"]["win->draw"], 1)
        self.assertEqual(summary["outcome_changes"], 3)
        self.assertEqual(summary["mcnemar"]["n_discordant"], 2)
        self.assertEqual(summary["base_wins"], 2)
        self.assertEqual(summary["arm_wins"], 1)
        self.assertAlmostEqual(summary["mean_rounds_delta"],
                               (14 + 9 + 24 + 24) / 4 - (10 + 18 + 11 + 24) / 4,
                               places=3)


def run_tool(tmp, name, checkpoint, arm_path, boards=32):
    out = Path(tmp) / ("%s.json" % name)
    argv = ["--checkpoint", str(checkpoint), "--arm", str(arm_path),
            "--boards", str(boards), "--seed", "7", "--json", str(out)]
    with redirect_stdout(io.StringIO()):
        code = duel.main(argv)
    assert code == 0, "tool exited %r" % code
    return json.loads(out.read_text(encoding="utf-8"))


@unittest.skipUnless(IDENTITY_CHECKPOINT,
                     "local checkpoint assets not found "
                     "(gitignored; present in a working checkout)")
class RealIdentityTests(unittest.TestCase):
    def test_identity_arm_is_exactly_zero_flips(self):
        with tempfile.TemporaryDirectory() as tmp:
            document = run_tool(tmp, "identity", IDENTITY_CHECKPOINT,
                                IDENTITY_CHECKPOINT)
        summary = document["summary"]
        self.assertEqual(summary["boards"], 32)
        self.assertEqual(summary["flips"],
                         {"baseW_to_armL": 0, "armW_to_baseL": 0})
        self.assertEqual(summary["outcome_changes"], 0)
        self.assertEqual(summary["mcnemar"]["n_discordant"], 0)
        self.assertEqual(summary["mcnemar"]["p_two_sided"], 1.0)
        self.assertEqual(summary["base_win_rate"], summary["arm_win_rate"])
        self.assertEqual(summary["base_wins"], summary["arm_wins"])
        self.assertEqual(summary["mean_rounds_delta"], 0.0)
        self.assertEqual(sum(summary["transitions"].values()), 32)
        for record in document["boards"]:
            self.assertEqual(record["base_winner"], record["arm_winner"])
            self.assertEqual(record["base_rounds"], record["arm_rounds"])


@unittest.skipUnless(FOGG_LOW,
                     "fogg-low checkpoint not found under any ancestor")
class RealPerturbedTests(unittest.TestCase):
    def test_pass_bias_perturbation_flips_outcomes(self):
        # See module docstring: spell.bias[0]+50 was measured outcome-inert
        # on these boards; the pass-slot edit is the stronger perturbation.
        from combat.encounter.checkpoint import config_from_payload

        payload = pickle.loads(FOGG_LOW.read_bytes())
        cfg = config_from_payload(payload)
        edits = fp.load_edits_spec([json.dumps(
            [{"leaf": "spell.bias", "index": [int(cfg.spells)],
              "delta": 50.0}])])
        payload["params"] = fp.apply_edits(payload["params"], edits)
        with tempfile.TemporaryDirectory() as tmp:
            arm_path = Path(tmp) / "arm.pkl"
            arm_path.write_bytes(pickle.dumps(payload))
            document = run_tool(tmp, "perturbed", FOGG_LOW, arm_path)
        summary = document["summary"]
        self.assertEqual(summary["boards"], 32)
        for value in summary["flips"].values():
            self.assertIsInstance(value, int)
            self.assertGreaterEqual(value, 0)
        self.assertGreater(summary["outcome_changes"], 0)
        self.assertLess(summary["arm_win_rate"], summary["base_win_rate"])
        self.assertEqual(sum(summary["transitions"].values()), 32)
        self.assertEqual(len(document["boards"]), 32)


if __name__ == "__main__":
    unittest.main()
