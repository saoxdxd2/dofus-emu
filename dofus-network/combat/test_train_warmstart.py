"""Warm-starting a narrow checkpoint on a wider boss corpus, and per-rule reporting.

`models/encounter_selfplay.pkl` is 49 features / 9 globals. A boss corpus carries the rule
columns (`notes/boss_rules_contract.md`), so `env.observe` emits 67 / 13 for it and the old
checkpoint would be refused by a hard width equality -- which would block every boss run from
warm-starting. The fix is net2net: the new input rows are zero, so they are identity on every
board the checkpoint ever trained on, while hidden width / trunk depth / head width are still
exact-match geometry.

Each test here pins the number that a wrong implementation moves:

  pad        49x8 -> 67x8 with the first 49 rows unchanged and rows 49..66 exactly zero
  narrower   a 67-wide checkpoint on a 49-wide corpus still refuses (there is no zero-row
             answer for rows the model already reads)
  geometry   hidden / layers / head width mismatches still refuse, in all three
  rules      enemy-slot `rule_kind` + final `winner` group into boards/wins/win_rate, and a
             corpus without the column reports nothing rather than an empty section

Runs under `DOFUS_FIGHT_BACKEND=numpy` on the interpreter that ships (no jax).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import env, train


def _params(hidden=8, layers=2, head=5, feat=49, glob=9):
    """A payload shaped like a checkpoint, small enough to assert on by hand."""
    return {
        "hidden": hidden,
        "layers": layers,
        "heads": 4,
        "feat_dim": feat,
        "global_dim": glob,
        "params": {
            "enc1": (np.arange(feat * hidden, dtype=np.float32).reshape(feat, hidden),
                     np.arange(hidden, dtype=np.float32)),
            "glob": (np.arange(glob * hidden, dtype=np.float32).reshape(glob, hidden) + 1000,
                     np.arange(hidden, dtype=np.float32) + 100),
            "blocks": [{"ln1": (np.ones(hidden), np.zeros(hidden))} for _ in range(layers)],
            "spell": (np.zeros((hidden, head), dtype=np.float32), np.zeros(head, dtype=np.float32)),
        },
    }


class PadObservationTest(unittest.TestCase):
    def test_pad_widens_observation_rows(self):
        payload = _params(feat=49, glob=9)
        old_enc1 = payload["params"]["enc1"][0].copy()
        old_glob = payload["params"]["glob"][0].copy()
        old_enc1_bias = payload["params"]["enc1"][1].copy()
        old_glob_bias = payload["params"]["glob"][1].copy()

        padded = train._pad_init_observation(payload, 67, 13)

        enc1_w, enc1_b = padded["params"]["enc1"]
        glob_w, glob_b = padded["params"]["glob"]
        self.assertEqual(enc1_w.shape, (67, 8))
        self.assertEqual(glob_w.shape, (13, 8))
        np.testing.assert_array_equal(enc1_w[:49], old_enc1)
        np.testing.assert_array_equal(glob_w[:9], old_glob)
        self.assertFalse(np.any(enc1_w[49:]))
        self.assertFalse(np.any(glob_w[9:]))
        # The bias is untouched: a zero row contributes nothing, so the pre-existing bias is
        # already the right one for the padded layer.
        np.testing.assert_array_equal(enc1_b, old_enc1_bias)
        np.testing.assert_array_equal(glob_b, old_glob_bias)
        self.assertEqual(padded["feat_dim"], 67)
        self.assertEqual(padded["global_dim"], 13)
        # The caller's payload is not mutated.
        self.assertEqual(payload["params"]["enc1"][0].shape, (49, 8))

    def test_pad_refuses_wider_checkpoint(self):
        payload = _params(feat=67, glob=13)
        with self.assertRaises(ValueError):
            train._pad_init_observation(payload, 49, 9)
        with self.assertRaises(ValueError):
            # glob alone being wider is still unrecoverable.
            train._pad_init_observation(_params(feat=49, glob=13), 49, 9)


class GeometryTest(unittest.TestCase):
    def test_geometry_mismatch_refused(self):
        payload = _params(hidden=8, layers=2, head=5)
        train._check_init_geometry(payload, 8, 2, 5)  # the match passes
        for hidden, layers, head in ((16, 2, 5), (8, 1, 5), (8, 2, 4)):
            with self.subTest(hidden=hidden, layers=layers, head=head):
                with self.assertRaises(ValueError):
                    train._check_init_geometry(payload, hidden, layers, head)


class PerRuleReportTest(unittest.TestCase):
    """`_per_rule_win_rates` over a 1-ally / 2-enemy board set.

    Player slot 0 carries kind 2 on every row so an implementation that forgets to slice off
    the allies reports `flat_reduction` on all four boards instead of the two that have it.
    """

    KINDS = ("none", "invuln_trigger", "flat_reduction")

    def setUp(self):
        if not hasattr(env, "RULE_KINDS"):
            # The env that ships the rule block owns this tuple; install it here so this test
            # runs on a base where env.py does not carry the block yet. Never overridden.
            self._injected = True
            env.RULE_KINDS = self.KINDS
        else:
            self._injected = False

    def tearDown(self):
        if self._injected:
            del env.RULE_KINDS

    def test_groups_by_enemy_rule_kind(self):
        rule_kind = np.array([
            [2, 1, 0],
            [2, 1, 2],
            [2, 0, 0],
            [2, 2, 0],
        ], dtype=np.int32)
        winner = np.array([0, 1, 0, 2], dtype=np.int32)

        rules = train._per_rule_win_rates(rule_kind, allies=1, winner=winner)

        # none: b0, b2 and b3 carry a kind-0 enemy slot; wins on b0 and b2; b3 draws.
        self.assertEqual(rules["none"],
                         {"boards": 3, "wins": 2, "losses": 0, "undecided": 1,
                          "win_rate": 2 / 3})
        # invuln_trigger: b0 (player win) and b1 (enemy win).
        self.assertEqual(rules["invuln_trigger"],
                         {"boards": 2, "wins": 1, "losses": 1, "undecided": 0,
                          "win_rate": 0.5})
        # flat_reduction: b1 and b3 only -- not b2, whose kind 2 sits on the player slot.
        self.assertEqual(rules["flat_reduction"],
                         {"boards": 2, "wins": 0, "losses": 1, "undecided": 1,
                          "win_rate": 0.0})
        self.assertEqual(set(rules), {"none", "invuln_trigger", "flat_reduction"})

    def test_absent_column_reports_nothing(self):
        winner = np.array([0, 1], dtype=np.int32)
        self.assertEqual(train._per_rule_win_rates(None, allies=1, winner=winner), {})
        self.assertEqual(
            train._per_rule_win_rates(np.zeros((0, 3), dtype=np.int32), allies=1,
                                      winner=winner), {})


class LoadEncountersTest(unittest.TestCase):
    """`SPEC_KEYS` gained the rule columns; a corpus without them must load exactly as before."""

    tables = {
        "spell_ap": np.ones((2, 3, 2), dtype=np.float32),
        "spell_rmin": np.ones((2, 3, 2), dtype=np.float32),
        "spell_rmax": np.ones((2, 3, 2), dtype=np.float32),
        "spell_damage": np.ones((2, 3, 2), dtype=np.float32),
        "spell_heal": np.zeros((2, 3, 2), dtype=np.float32),
        "spell_element": np.zeros((2, 3, 2), dtype=np.int32),
        "spell_ally": np.zeros((2, 3, 2), dtype=bool),
    }
    spec = {
        "hp": np.full((2, 3), 10.0, dtype=np.float32),
        "max_hp": np.full((2, 3), 10.0, dtype=np.float32),
        "monster_id": np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32),
        "first_team": np.zeros((2,), dtype=np.int32),
        "rule_kind": np.array([[0, 1, 0], [0, 2, 0]], dtype=np.int32),
        "rule_p1": np.full((2, 3), 0.5, dtype=np.float32),
        "rule_p2": np.zeros((2, 3), dtype=np.float32),
        "rule_p3": np.zeros((2, 3), dtype=np.float32),
    }

    def _write(self, arrays):
        tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        tmp.close()
        np.savez(tmp.name, **arrays)
        self.addCleanup(Path(tmp.name).unlink)
        return Path(tmp.name)

    def test_rule_columns_pass_through(self):
        path = self._write({**self.tables, **self.spec})
        _, spec = train.load_encounters(path)
        for key in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
            self.assertIn(key, spec)
        np.testing.assert_array_equal(np.asarray(spec["rule_kind"]),
                                      self.spec["rule_kind"])

    def test_absent_columns_stay_absent(self):
        arrays = {**self.tables, **{k: v for k, v in self.spec.items()
                                    if not k.startswith("rule_")}}
        path = self._write(arrays)
        _, spec = train.load_encounters(path)
        self.assertFalse([k for k in spec if k.startswith("rule_")])
        self.assertIn("monster_id", spec)


if __name__ == "__main__":
    unittest.main()
