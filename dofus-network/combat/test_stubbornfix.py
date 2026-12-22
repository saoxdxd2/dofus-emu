"""Stubborn-pack relaunch fixes (w49-stubbornfix2): greedy beaten gate,
cap-draw partial credit, stronger tier-protected oversampling.

(A) Full-corpus evals -- the sole authority for `mobs_beaten`/top-level
    counts/`best_iter` -- run the greedy (argmax) player on a fixed
    --seed-derived key (`--eval-greedy`, default on); subset mid-evals
    stay sampled and `--eval-greedy=False`/`--no-eval-greedy` restores
    the legacy sampled gate. Pinned by parser cases plus tiny real
    train() runs recording (opponent, player, boards) per eval rollout.
(B) Round-cap draws pay `clamp(player_hp_frac - enemy_hp_frac, -1, 0)`
    (acting-team-relative; team 0 is the spec formula) from summed
    fighter HP / summed max HP when `final_max_hp` is present, instead
    of the flat -1 that made ~90% of stubborn non-wins (cap draws)
    gradient-free. Wins/deaths/mutual-death/unfinished semantics are
    unchanged, and the no-max-HP legacy flat -1 is pinned for direct
    callers. Canonical numbers: player 80%/enemy 20% -> clamp(0.6)=0.0;
    player 20%/enemy 80% -> clamp(-0.6)=-0.6.
(C) Unbeaten oversample weight defaults to 12 (hard-capped [1, 12];
    `--oversample-unbeaten-weight` > legacy `--oversample-max-w` > env
    > 12) and the 30%-mass scaling sacrifices the fragile tier first,
    scaling unbeaten boards only when they alone bust the target.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import train
from combat.encounter.env import Config


def _parser(*argv):
    return train.build_parser().parse_args(["--data", "x.npz", *argv])


class EvalGreedyParserTest(unittest.TestCase):
    def test_default_on_and_both_off_spellings(self):
        self.assertIs(_parser().eval_greedy, True)
        self.assertIs(_parser("--eval-greedy").eval_greedy, True)
        self.assertIs(_parser("--eval-greedy=true").eval_greedy, True)
        self.assertIs(_parser("--eval-greedy=False").eval_greedy, False)
        self.assertIs(_parser("--eval-greedy=false").eval_greedy, False)
        self.assertIs(_parser("--eval-greedy", "false").eval_greedy, False)
        self.assertIs(_parser("--no-eval-greedy").eval_greedy, False)

    def test_resolver_for_hand_built_namespaces(self):
        self.assertIs(train._resolve_eval_greedy(argparse.Namespace()), True)
        self.assertIs(
            train._resolve_eval_greedy(argparse.Namespace(eval_greedy="False")),
            False)
        self.assertIs(
            train._resolve_eval_greedy(argparse.Namespace(eval_greedy=0)), False)


class PartialCreditTest(unittest.TestCase):
    CFG = Config(allies=1, enemies=4)
    MAX = [100.0, 25.0, 25.0, 25.0, 25.0]

    def _shaped(self, winner, acting, hp, max_hp=None):
        out = train.shaped_terminal_reward(
            np.array([[winner]]), np.array([[acting]]),
            np.array([hp], dtype=np.float32), self.CFG,
            final_max_hp=None if max_hp is None
            else np.array([max_hp], dtype=np.float32))
        return float(np.asarray(out).reshape(-1)[0])

    def test_cap_draw_formula_exact_values(self):
        # player 80% (80/100), enemy 20% (20/100): clamp(0.8-0.2, -1, 0) = 0
        self.assertAlmostEqual(
            0.0, self._shaped(2, 0, [80, 5, 5, 5, 5], self.MAX), places=6)
        # player 20%, enemy 80%: clamp(0.2-0.8, -1, 0) = -0.6
        self.assertAlmostEqual(
            -0.6, self._shaped(2, 0, [20, 20, 20, 20, 20], self.MAX), places=6)
        # player 30%, enemy 70% (70/100): -0.4
        self.assertAlmostEqual(
            -0.4, self._shaped(2, 0, [30, 17.5, 17.5, 17.5, 17.5], self.MAX),
            places=6)

    def test_cap_draw_mirrors_for_acting_team_1(self):
        # Enemy ahead (player 20% / enemy 80%): team 0 gets -0.6 (above),
        # team 1 gets clamp(0.8-0.2, -1, 0) = 0.
        self.assertAlmostEqual(
            0.0, self._shaped(2, 1, [20, 20, 20, 20, 20], self.MAX), places=6)
        self.assertAlmostEqual(
            -0.6, self._shaped(2, 1, [80, 5, 5, 5, 5], self.MAX), places=6)

    def test_win_death_mutual_unfinished_unchanged(self):
        self.assertEqual(1.0, self._shaped(0, 0, [80, 0, 0, 0, 0], self.MAX))
        self.assertEqual(-1.0, self._shaped(1, 0, [0, 20, 20, 20, 20], self.MAX))
        self.assertEqual(1.0, self._shaped(1, 1, [0, 20, 20, 20, 20], self.MAX))
        self.assertEqual(0.0, self._shaped(2, 0, [0, 0, 0, 0, 0], self.MAX))
        self.assertEqual(-1.0, self._shaped(-1, 0, [80, 5, 5, 5, 5], self.MAX))

    def test_no_max_hp_keeps_legacy_flat_minus_one(self):
        self.assertEqual(-1.0, self._shaped(2, 0, [80, 5, 5, 5, 5]))
        self.assertEqual(-1.0, self._shaped(2, 1, [80, 5, 5, 5, 5]))

    def test_prepare_batch_threads_final_max_hp(self):
        T, B, N = 3, 3, 5
        traj = {
            "obs": np.zeros((T, B, 4)), "glob": np.zeros((T, B, 2)),
            "amask": np.zeros((T, B, N)),
            "move": np.zeros((T, B), dtype=np.int32),
            "spell": np.zeros((T, B), dtype=np.int32),
            "target": np.zeros((T, B), dtype=np.int32),
            "logp": np.zeros((T, B)), "value": np.zeros((T, B)),
            "move_mask": np.zeros((T, B, 3), dtype=bool),
            "spell_mask": np.zeros((T, B, 5), dtype=bool),
            "target_mask": np.zeros((T, B, N), dtype=bool),
            "actor_mask": np.ones((T, B, N), dtype=bool),
            "team": np.zeros((T, B), dtype=np.int32),
            "learned": np.ones((T, B), dtype=bool),
            "done_before": np.zeros((T, B), dtype=bool),
            "winner": np.array([2, 0, 2], dtype=np.int32),
            "final_hp": np.array([
                [20.0, 20.0, 20.0, 20.0, 20.0],   # cap: 20% vs 80% -> -0.6
                [10.0, 0.0, 0.0, 0.0, 0.0],       # player win -> +1
                [0.0, 0.0, 0.0, 0.0, 0.0],        # mutual death -> 0
            ], dtype=np.float32),
            "final_max_hp": np.array([
                [100.0, 25.0, 25.0, 25.0, 25.0],
            ] * 3, dtype=np.float32),
        }
        batch = train.prepare_batch(traj, Config(allies=1, enemies=4))
        ret = np.asarray(batch["ret"]).reshape(T, B)
        np.testing.assert_allclose(ret, np.array([
            [-0.6, 1.0, 0.0],
            [-0.6, 1.0, 0.0],
            [-0.6, 1.0, 0.0],
        ]), atol=1e-6)


class OversampleStrengthTest(unittest.TestCase):
    PM = {"101": {"beaten": False, "win_rate": 0.0},
          "102": {"beaten": True, "win_rate": 0.3},
          "103": {"beaten": True, "win_rate": 0.9}}

    def test_default_unbeaten_weight_is_12_pre_scaling(self):
        mon = np.array([[0, 101], [0, 102]] + [[0, 103]] * 40, dtype=np.int32)
        w, stats = train._board_weights(mon, allies=1, per_mob=self.PM)
        self.assertEqual(w[0], 12.0)   # unbeaten, no scaling triggered
        self.assertEqual(w[1], 2.0)    # fragile
        self.assertTrue(np.all(w[2:] == 1.0))
        self.assertEqual(stats["weight_max"], 12.0)

    def test_hard_cap_12_and_explicit_legacy_values_honored(self):
        mon = np.array([[0, 101]] + [[0, 103]] * 40, dtype=np.int32)
        w, _ = train._board_weights(mon, 1, self.PM, max_w=20.0)
        self.assertEqual(w[0], 12.0)   # hard clip raised 5 -> 12
        w, _ = train._board_weights(mon, 1, self.PM, max_w=5.0)
        self.assertEqual(w[0], 5.0)    # explicit pass (entry/ladderbudget)

    def test_resolver_precedence(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("DOFUS_OVERSAMPLE_MAX_W", None)
            ns = argparse.Namespace(oversample_unbeaten_weight=None,
                                    oversample_max_w=0.0)
            self.assertEqual(train._resolve_oversample_unbeaten_weight(ns), 12.0)
            ns.oversample_max_w = 5.0
            self.assertEqual(train._resolve_oversample_unbeaten_weight(ns), 5.0)
            ns.oversample_unbeaten_weight = 8.0
            self.assertEqual(train._resolve_oversample_unbeaten_weight(ns), 8.0)
            os.environ["DOFUS_OVERSAMPLE_MAX_W"] = "9"
            ns2 = argparse.Namespace(oversample_unbeaten_weight=None,
                                     oversample_max_w=0.0)
            self.assertEqual(train._resolve_oversample_unbeaten_weight(ns2), 9.0)

    def test_fragile_scales_first_unbeaten_protected(self):
        # 2 unbeaten (12) + 40 fragile (2) + 200 floor: boosted share
        # 104/304 > 30%; target mass 85.71 fits unbeaten at cap plus the
        # fragile tier scaled to 1.543, so unbeaten never scales and the
        # unbeaten/fragile ratio rises above its pre-scaling 12/2 = 6.
        mon = np.array([[0, 101]] * 2 + [[0, 102]] * 40
                       + [[0, 103]] * 200, dtype=np.int32)
        w, stats = train._board_weights(mon, 1, self.PM)
        self.assertEqual(w[0], 12.0)
        self.assertAlmostEqual(w[2], 1.542857142857143, places=9)
        self.assertGreater(w[0] / w[2], 6.0)
        self.assertAlmostEqual(stats["boosted_mass_share"], 0.30, places=6)

    def test_over_307_boosted_boards_stay_positive_and_fit(self):
        # 320 unbeaten + 30 fragile + 1000 floor: fragile drops to the
        # floor and unbeaten scales excess-only to fit the 30% target;
        # every weight stays > 0 (floor is 1.0) and unbeaten > fragile.
        mon = np.array([[0, 101]] * 320 + [[0, 102]] * 30
                       + [[0, 103]] * 1000, dtype=np.int32)
        w, stats = train._board_weights(mon, 1, self.PM)
        self.assertTrue(np.all(w > 0))
        self.assertGreater(w[0], 1.0)
        self.assertGreater(w[0], w[320])
        self.assertEqual(w[320], 1.0)
        self.assertLessEqual(stats["boosted_mass_share"], 0.30)

    def test_impossible_mass_case_floors_at_one_never_zero(self):
        # Boosted boards alone bust 30% even at floor weight: honest
        # floor collapse to 1.0 (existing tolerance semantics), never 0.
        mon = np.array([[0, 101]] * 400 + [[0, 102]] * 100
                       + [[0, 103]] * 100, dtype=np.int32)
        w, _stats = train._board_weights(mon, 1, self.PM)
        self.assertTrue(np.all(w >= 1.0))

    def test_legacy_30pct_case_still_exact_at_cap_5(self):
        pm = {"101": {"beaten": False},
              "103": {"beaten": True, "win_rate": 0.9}}
        mon = np.array([[0, 101]] * 4 + [[0, 103]] * 16, dtype=np.int32)
        w, stats = train._board_weights(mon, 1, pm, max_w=5.0)
        self.assertAlmostEqual(stats["boosted_mass_share"], 0.30, places=9)
        self.assertTrue(np.all(w[:4] > 1.0))
        self.assertTrue(np.all(w[:4] < 5.0))

    def test_empty_per_mob_uniform_eval_weights_unchanged(self):
        mon = np.array([[0, 101], [0, 102]], dtype=np.int32)
        for pm in ({}, None):
            w, stats = train._board_weights(mon, 1, pm)
            np.testing.assert_array_equal(w, [1.0, 1.0])
            self.assertEqual(stats["n_boosted_boards"], 0)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class GreedyGateIntegrationTest(unittest.TestCase):
    """Tiny real train() runs (test_trainopt corpus pattern): the player
    mode each eval rollout actually ran with, by corpus size."""

    def setUp(self):
        train._clear_baseline_cache()

    def tearDown(self):
        train._clear_baseline_cache()

    def _corpus(self, tmp, B=16, n_first_mob=4):
        N, S = 2, 2
        data = {k: np.zeros((B, N, S), dtype=np.float32)
                for k in train.TABLE_KEYS}
        data["spell_ap"][:] = 1.0
        data["spell_damage"][:] = 10.0
        data["spell_rmax"][:] = 9.0
        data["spell_rmin"][:] = 1.0
        data["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
        data["spell_ally"] = np.zeros((B, N, S), dtype=bool)
        data.update({
            "hp": np.full((B, N), 20.0, dtype=np.float32),
            "max_hp": np.full((B, N), 20.0, dtype=np.float32),
            "ap_max": np.full((B, N), 3.0, dtype=np.float32),
            "mp_max": np.full((B, N), 3.0, dtype=np.float32),
            "power": np.zeros((B, N), dtype=np.float32),
            "res": np.zeros((B, N, 5), dtype=np.float32),
            "dist": np.ones((B, N), dtype=np.float32),
            "initiative": np.zeros((B, N), dtype=np.float32),
            "alive": np.ones((B, N), dtype=bool),
            "first_team": np.zeros((B,), dtype=np.int32),
            "monster_id": np.array(
                [[0, 777]] * n_first_mob + [[0, 888]] * (B - n_first_mob),
                dtype=np.int32),
        })
        corpus = Path(tmp) / "enc.npz"
        np.savez(corpus, **data)
        return corpus

    def _run(self, tmp, extra=()):
        corpus = self._corpus(tmp)
        calls = []
        real_make = train.make_eval_chunked_rollout

        def wrap(cfg, length, opponent=None, blind=(), player="learned",
                 token_model=False):
            fn = real_make(cfg, length, opponent=opponent, blind=blind,
                           player=player, token_model=token_model)

            def wrapped(params, state0, tables, key):
                calls.append((opponent, player, int(state0["hp"].shape[0])))
                return fn(params, state0, tables, key)

            return wrapped

        args = train.build_parser().parse_args([
            "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
            "--samples", "16", "--iters", "2",
            "--eval-every", "1", "--eval-boards-mid", "4",
            "--allies", "1", "--enemies", "1",
            "--spells", "2", "--max-rounds", "2",
            "--hidden", "8", "--layers", "1", "--seed", "3",
            "--report-json", str(Path(tmp) / "report.json"),
            *extra,
        ])
        with mock.patch.object(train, "make_eval_chunked_rollout", wrap), \
                contextlib.redirect_stdout(io.StringIO()):
            train.train(args)
        report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
        return calls, report

    def test_full_eval_greedy_subset_sampled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, report = self._run(tmp)
        # Iter-1 subset eval sampled; iter-2 full (authority) eval greedy.
        # The heuristic-opponent greedy rollout is the one whose winner
        # array feeds per_mob/mobs_beaten/best_iter.
        self.assertEqual(calls, [("random", "learned", 4),
                                 ("heuristic", "learned", 4),
                                 ("random", "greedy", 16),
                                 ("heuristic", "greedy", 16)])
        rows = {r["iter"]: r for r in report["rows"]}
        self.assertIs(rows[1]["eval_greedy"], False)
        self.assertIs(rows[2]["eval_greedy"], True)
        self.assertNotIn("eval_greedy", rows[2].get("baseline", {}))
        self.assertEqual(report["selection"], "best_eval")
        self.assertEqual(report["mobs_total"], 2)

    def test_legacy_no_eval_greedy_all_sampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, report = self._run(tmp, extra=["--no-eval-greedy"])
        self.assertEqual(calls, [("random", "learned", 4),
                                 ("heuristic", "learned", 4),
                                 ("random", "learned", 16),
                                 ("heuristic", "learned", 16)])
        rows = {r["iter"]: r for r in report["rows"]}
        self.assertIs(rows[1]["eval_greedy"], False)
        self.assertIs(rows[2]["eval_greedy"], False)


if __name__ == "__main__":
    unittest.main()
