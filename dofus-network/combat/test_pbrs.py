"""PBRS + mandatory-GAE training returns (w49-pbrspatch, user update).

Flag OFF (default) must reproduce the legacy terminal broadcast
bit-identically; flag ON (`--pbrs`) replaces returns with boundary-
discounted GAE over asymmetric-potential shaping rewards plus the
PBRS terminal ordering inside `shaped_terminal_reward` only
(`env.terminal_reward` untouched). Pins, by the audit/user numbers:

* telescoping at gamma=1: sum F = -Phi(s_0) (terminal potential 0);
* density: a 700-damage step (enemy pool 1000 -> 300) has delta > 0
  on a LOSING trajectory, and its GAE advantage beats a passive
  step's at identical terminal outcome; legacy inverts this
  (aggressive death -1 < passive stall draw -0.10) while the PBRS
  terminal bands invert it back (death at 70% progress 0.42 >
  zero-progress stall draw 0.10 -- all returns shifted +1 so every
  outcome is >= 0 and boundary discounting cannot pay a survival
  bonus on negatives);
* terminal ordering: win 2.0 > high-progress loss > zero-progress
  stall draw (0.10) > zero-progress death (0.0), strictly, on
  canonical numbers; mutual death sits at 1.0;
* GAE runs over active learned steps only: enemy micro-steps fold
  into the preceding learned transition (lambda decays per learned
  step, never across enemy turns or padding);
* discount is boundary-only: team mode 0.99/step, sequential mode
  0.99 only on acting-team flips read off the traj `team` sequence;
* done-cut GAE: no advantage mass crosses a `done_before` boundary;
* sign-flip: team-1 acting steps are credited in the team-1 frame
  (ally/enemy swapped components), not by negating team 0's Phi;
* collector stamps phi + phi_comp from pre-step hp/max_hp/
  erosion_total, zero on done rows, at both rollout shapes.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import train
from combat.encounter.env import Config, terminal_reward

CFG = Config(allies=1, enemies=4)
MAX = np.array([[100.0, 25.0, 25.0, 25.0, 25.0]], dtype=np.float32)


def _shaped(winner, acting, hp, max_hp=MAX, pbrs_terminal=False):
    out = train.shaped_terminal_reward(
        np.array([[winner]]), np.array([[acting]]),
        np.array([hp], dtype=np.float32), CFG,
        final_max_hp=None if max_hp is None else np.asarray(max_hp, dtype=np.float32),
        pbrs_terminal=pbrs_terminal)
    return float(np.asarray(out).reshape(-1)[0])


def _traj(T=3, B=2, pmap=False):
    N = 5
    base = {
        "obs": np.zeros((T, B, 4), dtype=np.float32),
        "glob": np.zeros((T, B, 2), dtype=np.float32),
        "amask": np.zeros((T, B, N), dtype=np.float32),
        "move": np.zeros((T, B), dtype=np.int32),
        "spell": np.zeros((T, B), dtype=np.int32),
        "target": np.zeros((T, B), dtype=np.int32),
        "logp": np.zeros((T, B), dtype=np.float32),
        "value": np.full((T, B), 0.1, dtype=np.float32),
        "move_mask": np.ones((T, B, 3), dtype=bool),
        "spell_mask": np.ones((T, B, 5), dtype=bool),
        "target_mask": np.ones((T, B, N), dtype=bool),
        "actor_mask": np.ones((T, B, N), dtype=bool),
        "team": np.zeros((T, B), dtype=np.int32),
        "learned": np.ones((T, B), dtype=bool),
        "done_before": np.zeros((T, B), dtype=bool),
        # phi_comp channels [frac0, frac1, eroded0, eroded1]; board 1
        # mirrors board 0.
        "phi_comp": np.array(
            [[[1.0, 1.0, 0.0, 0.0]] * B,
             [[1.0, 0.3, 0.0, 0.0]] * B,
             [[1.0, 0.3, 0.0, 0.0]] * B], dtype=np.float32)[:T],
        "phi": np.array([[0.0, 0.0], [0.28, 0.28], [0.28, 0.28]],
                        dtype=np.float32)[:T],
        "winner": np.array([1, 2], dtype=np.int32),
        "final_hp": np.array([
            [0.0, 7.5, 7.5, 7.5, 7.5],      # loss, enemy 30% left
            [100.0, 25.0, 25.0, 25.0, 25.0],  # cap draw, untouched
        ], dtype=np.float32),
        "final_max_hp": np.array([[100.0, 25.0, 25.0, 25.0, 25.0]] * B,
                                 dtype=np.float32),
    }
    if not pmap:
        return base
    D = 2
    out = {k: np.broadcast_to(v[None], (D,) + v.shape).copy()
           for k, v in base.items()}
    out["winner"] = np.array([[1, 2], [2, 1]], dtype=np.int32)
    out["final_hp"] = np.array([base["final_hp"], base["final_hp"][::-1]],
                               dtype=np.float32)
    out["final_max_hp"] = np.array([base["final_max_hp"]] * D, dtype=np.float32)
    return out


class TelescopingTest(unittest.TestCase):
    def test_gamma1_shaping_telescopes_to_minus_phi0(self):
        phi = np.array([[0.2], [0.5], [-0.1], [0.0]], dtype=np.float32)
        done = np.array([[False], [False], [False], [True]])
        rewards = train._pbrs_shaping_rewards(
            phi, np.zeros((4, 1), dtype=np.int32), done,
            np.ones((4, 1), dtype=bool), gamma=1.0)
        np.testing.assert_allclose(np.asarray(rewards).reshape(-1),
                                   [0.3, -0.6, 0.1, 0.0], atol=1e-6)
        self.assertAlmostEqual(-0.2, float(np.asarray(rewards)[:3].sum()),
                               places=6)  # -Phi(s_0), terminal Phi = 0

    def test_terminal_potential_zero_even_if_padding_stores_junk(self):
        # The done row's stored phi is ignored: Phi beyond the episode
        # end reads 0 by construction in the shaping helper itself.
        phi = np.array([[0.2], [0.5], [99.0]], dtype=np.float32)
        done = np.array([[False], [False], [True]])
        rewards = train._pbrs_shaping_rewards(
            phi, np.zeros((3, 1), dtype=np.int32), done,
            np.ones((3, 1), dtype=bool), gamma=1.0)
        self.assertAlmostEqual(-0.5, float(np.asarray(rewards)[1, 0]),
                               places=6)


class GammaBoundaryTest(unittest.TestCase):
    TEAM = np.array([[0], [0], [0], [1], [1], [0]], dtype=np.int32)
    DONE = np.zeros((6, 1), dtype=bool)

    def test_team_mode_discounts_every_step(self):
        gamma = np.asarray(train._pbrs_gamma(self.TEAM, self.DONE, False))
        np.testing.assert_allclose(gamma.reshape(-1), [0.99] * 6, atol=1e-7)

    def test_sequential_discounts_only_on_team_flips(self):
        gamma = np.asarray(train._pbrs_gamma(self.TEAM, self.DONE, True))
        # flips at t=2 (0->1) and t=4 (1->0); intra-turn steps stay 1.0
        np.testing.assert_allclose(
            gamma.reshape(-1), [1.0, 1.0, 0.99, 1.0, 0.99, 1.0], atol=1e-7)

    def test_modes_discount_terminal_by_same_max_factor(self):
        # team mode worst case: 120 steps; sequential: <=120 flips.
        self.assertAlmostEqual(0.99 ** 120, 0.30, places=2)
        self.assertLess(0.99 ** 1200, 1e-5)  # the naive sequential trap


class DensityDeltaTest(unittest.TestCase):
    """700 damage on a 1000-HP enemy pool in one team-0 step, on a
    trajectory that still loses (enemy 30% left at death)."""

    COMP_AGGRESSIVE = np.array(
        [[[1.0, 1.0, 0.0, 0.0]], [[1.0, 0.3, 0.0, 0.0]],
         [[1.0, 0.3, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    COMP_PASSIVE = np.array(
        [[[1.0, 1.0, 0.0, 0.0]]] * 3 + [[[0.0, 0.0, 0.0, 0.0]]],
        dtype=np.float32)
    DONE = np.array([[False], [False], [False], [True]])
    TEAM0 = np.zeros((4, 1), dtype=np.int32)
    LEARNED = np.ones((4, 1), dtype=bool)
    ZEROS = np.zeros((4, 1), dtype=np.float32)

    def _gae(self, comp, terminal=0.42):
        return np.asarray(train._pbrs_gae_returns(
            self.ZEROS, self.ZEROS, self.TEAM0, self.DONE, self.LEARNED,
            np.full((4, 1), terminal, dtype=np.float32),
            lam=0.95, sequential=False, phi_comp=comp)).reshape(-1)

    def test_big_damage_step_delta_positive_on_losing_traj(self):
        gamma = train._pbrs_gamma(self.TEAM0, self.DONE, False)
        shaping = train._pbrs_shaping_rewards(
            self.ZEROS, self.TEAM0, self.DONE, self.LEARNED, gamma=gamma,
            phi_comp=self.COMP_AGGRESSIVE)
        # delta_t = F_t + gamma*V' - V with V=0: +0.99*0.4*0.7 > 0 even
        # though the episode ends in a loss (shifted terminal 0.42
        # injected at the last learned step only).
        self.assertAlmostEqual(0.2772, float(np.asarray(shaping)[0, 0]),
                               places=4)
        self.assertGreater(float(np.asarray(shaping)[0, 0]), 0.0)

    def test_aggressive_advantage_beats_passive_at_same_terminal(self):
        aggr = self._gae(self.COMP_AGGRESSIVE)
        passive = self._gae(self.COMP_PASSIVE)
        # hand-derived (gamma .99, lambda .95, V=0, terminal 0.42):
        # aggr r=[.2772,-.0028,.14] -> A0=.3984; passive r=[0,0,.42]
        # -> A0=.9405^2*.42=.3715.
        self.assertAlmostEqual(0.3984, float(aggr[0]), places=3)
        self.assertAlmostEqual(0.3715, float(passive[0]), places=3)
        self.assertGreater(float(aggr[0]), float(passive[0]))

    def test_legacy_inverts_finding_a_pbrs_terminal_inverts_back(self):
        # Legacy: aggressive death (enemy 30% left) -1 < passive stall
        # cap draw (player 90%, enemy untouched) -0.10.
        self.assertEqual(-1.0, _shaped(1, 0, [0, 7.5, 7.5, 7.5, 7.5]))
        self.assertAlmostEqual(
            -0.10, _shaped(2, 0, [90, 25, 25, 25, 25]), places=6)
        # PBRS terminal bands (shifted +1): death at 70% progress
        # 0.42 > zero-progress stall draw 0.10.
        self.assertAlmostEqual(
            0.42, _shaped(1, 0, [0, 7.5, 7.5, 7.5, 7.5], pbrs_terminal=True),
            places=6)
        self.assertAlmostEqual(
            0.10, _shaped(2, 0, [90, 25, 25, 25, 25], pbrs_terminal=True),
            places=6)


class TerminalOrderingTest(unittest.TestCase):
    def test_strict_canonical_chain(self):
        win = _shaped(0, 0, [80, 0, 0, 0, 0], pbrs_terminal=True)
        loss_hi = _shaped(1, 0, [0, 1.25, 1.25, 1.25, 1.25],
                          pbrs_terminal=True)  # enemy 5% left
        stall = _shaped(2, 0, [90, 25, 25, 25, 25], pbrs_terminal=True)
        death_zero = _shaped(1, 0, [0, 25, 25, 25, 25], pbrs_terminal=True)
        self.assertAlmostEqual(2.0, win, places=6)
        self.assertAlmostEqual(0.57, loss_hi, places=6)
        self.assertAlmostEqual(0.10, stall, places=6)
        self.assertAlmostEqual(0.0, death_zero, places=6)
        self.assertGreater(win, loss_hi)
        self.assertGreater(loss_hi, stall)
        self.assertGreater(stall, death_zero)

    def test_seventeen_percent_progress_beats_stall_draw(self):
        # 0.6p > 0.10  iff  p > 1/6: at 83% enemy left, 0.102 > 0.10.
        loss17 = _shaped(1, 0, [0, 20.75, 20.75, 20.75, 20.75],
                         pbrs_terminal=True)
        self.assertAlmostEqual(0.102, loss17, places=6)
        self.assertGreater(loss17, 0.10)

    def test_discounted_stall_no_longer_dominates(self):
        # The sign-inversion the +1 shift fixes: unshifted negatives
        # discount toward 0 (stall -0.492 > loss -0.633); shifted,
        # 50% loss at round 10 (0.271) beats 0% stall at round 60
        # (0.055) strictly under gamma=0.99.
        self.assertLess(-0.70 * 0.99 ** 10, -0.90 * 0.99 ** 60)
        self.assertGreater(0.30 * 0.99 ** 10, 0.10 * 0.99 ** 60)
        self.assertAlmostEqual(0.271, 0.30 * 0.99 ** 10, places=3)
        self.assertAlmostEqual(0.055, 0.10 * 0.99 ** 60, places=3)

    def test_bands_stay_in_stated_ranges(self):
        # enemy fractions in (0, 1]: at exactly 0 the enemy is dead, so
        # neither ending is a cap draw / elimination loss (band edges
        # 0.60 / 0.70 are the frac->0 limits).
        for pct in range(10, 101, 10):
            frac = pct / 100.0
            per = 25.0 * frac
            loss = _shaped(1, 0, [0, per, per, per, per], pbrs_terminal=True)
            cap = _shaped(2, 0, [100, per, per, per, per], pbrs_terminal=True)
            self.assertTrue(0.0 - 1e-6 <= loss <= 0.60 + 1e-6, (pct, loss))
            self.assertTrue(0.10 - 1e-6 <= cap <= 0.70 + 1e-6, (pct, cap))

    def test_mutual_death_shifted_to_one_unfinished_to_zero(self):
        # mutual 1.0 sits between draw-max 0.70 and win 2.0 (documented
        # in shaped_terminal_reward); unfinished is the env -1 shifted.
        self.assertEqual(1.0, _shaped(2, 0, [0, 0, 0, 0, 0], pbrs_terminal=True))
        self.assertEqual(0.0, _shaped(-1, 0, [80, 5, 5, 5, 5],
                                      pbrs_terminal=True))

    def test_acting_team1_mirrors_enemy_fraction(self):
        # Team 1 loses with team 0 (its enemy) at 30%: 0.6*0.7 = 0.42.
        self.assertAlmostEqual(
            0.42, _shaped(0, 1, [30, 0, 0, 0, 0], pbrs_terminal=True),
            places=6)
        self.assertAlmostEqual(
            0.42, _shaped(1, 0, [0, 7.5, 7.5, 7.5, 7.5], pbrs_terminal=True),
            places=6)

    def test_flag_off_values_are_legacy_exact(self):
        self.assertAlmostEqual(
            -0.6, _shaped(2, 0, [20, 20, 20, 20, 20]), places=6)
        self.assertEqual(-1.0, _shaped(1, 0, [0, 7.5, 7.5, 7.5, 7.5]))
        self.assertEqual(1.0, _shaped(0, 0, [80, 0, 0, 0, 0]))

    def test_no_max_hp_keeps_legacy_even_under_flag(self):
        self.assertEqual(-1.0, _shaped(1, 0, [0, 7.5, 7.5, 7.5, 7.5],
                                       max_hp=None, pbrs_terminal=True))
        self.assertEqual(-1.0, _shaped(2, 0, [80, 5, 5, 5, 5],
                                       max_hp=None, pbrs_terminal=True))

    def test_env_terminal_reward_untouched(self):
        winner = np.array([0, 1, 2, 2, -1])
        acting = np.array([0, 0, 0, 1, 0])
        np.testing.assert_array_equal(
            np.asarray(terminal_reward(winner, acting)),
            np.array([1.0, -1.0, 0.0, 0.0, -1.0], dtype=np.float32))


class FlagOffIdentityTest(unittest.TestCase):
    def test_nonpmap_flag_off_bit_identical_and_phi_hidden(self):
        traj = _traj()
        batch = train.prepare_batch(traj, CFG)
        self.assertNotIn("phi", batch)
        self.assertNotIn("phi_comp", batch)
        ret = np.asarray(batch["ret"]).reshape(3, 2)
        # legacy: loss board flat -1, cap board clamp(1-1)=0
        np.testing.assert_array_equal(
            ret, np.array([[-1.0, 0.0]] * 3, dtype=np.float32))

    def test_pmap_flag_off_bit_identical(self):
        traj = _traj(pmap=True)
        batch = train.prepare_batch(traj, CFG)
        self.assertNotIn("phi", batch)
        self.assertNotIn("phi_comp", batch)
        ret = np.asarray(batch["ret"])
        np.testing.assert_array_equal(
            ret, np.array([[-1.0, 0.0] * 3, [0.0, -1.0] * 3],
                          dtype=np.float32))

    def test_flag_off_without_phi_keys_still_works(self):
        traj = _traj()
        del traj["phi"], traj["phi_comp"]
        batch = train.prepare_batch(traj, CFG)
        np.testing.assert_array_equal(
            np.asarray(batch["ret"]).reshape(3, 2),
            np.array([[-1.0, 0.0]] * 3, dtype=np.float32))


class PbrsPrepareTest(unittest.TestCase):
    def test_pbrs_on_nonpmap_and_pmap_shapes_and_values(self):
        for pmap in (False, True):
            batch = train.prepare_batch(_traj(pmap=pmap), CFG, pbrs=True)
            self.assertNotIn("phi", batch)
            self.assertNotIn("phi_comp", batch)
            self.assertTrue(np.all(np.isfinite(np.asarray(batch["ret"]))))
        # board 0 last step: F_last + R = -0.28 + 0.42 = 0.14 (terminal
        # potential pinned 0: F_last = -Phi(s_last) exactly)
        batch = train.prepare_batch(_traj(), CFG, pbrs=True)
        ret = np.asarray(batch["ret"]).reshape(3, 2)
        self.assertAlmostEqual(0.14, float(ret[2, 0]), places=4)

    def test_lambda_mandatory_gae_range(self):
        for bad in (1.0, 0.89, 0.5, 0.0):
            with self.assertRaises(ValueError):
                train.prepare_batch(_traj(), CFG, pbrs=True, gae_lambda=bad)
        for good in (0.90, 0.95):
            train.prepare_batch(_traj(), CFG, pbrs=True, gae_lambda=good)

    def test_sequential_cfg_changes_discount(self):
        traj = _traj()
        traj["team"] = np.array([[0, 0], [0, 0], [1, 1]], dtype=np.int32)
        legacy_cfg = Config(allies=1, enemies=4)
        seq_cfg = Config(allies=1, enemies=4, sequential_casts=True)
        ret_team = np.asarray(train.prepare_batch(
            traj, legacy_cfg, pbrs=True)["ret"])
        ret_seq = np.asarray(train.prepare_batch(
            traj, seq_cfg, pbrs=True)["ret"])
        self.assertFalse(np.allclose(ret_team, ret_seq))

    def test_parser_defaults_flag_off_lambda_095(self):
        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertFalse(args.pbrs)
        self.assertAlmostEqual(0.95, args.gae_lambda)
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--pbrs", "--gae-lambda", "0.90"])
        self.assertTrue(args.pbrs)
        self.assertAlmostEqual(0.90, args.gae_lambda)


class LearnedFoldingTest(unittest.TestCase):
    """GAE over active learned steps only: the enemy row (t=1) folds
    into learned row 0's transition. Hand-derived (V=0, lambda .95,
    terminal 0.42 at the last learned row t=3):
    team mode gamma_fold(0->2)=0.99^2, gamma(2->3)=0.99:
      A3 = -0.3+0.42 = 0.12
      A2 = (0.99*0.3-0.3) + 0.99*0.95*0.12 = 0.10986
      A0 = 0.9801*0.3 + 0.9801*0.95*A2 = 0.39632  (lambda applied ONCE
      across the enemy gap, not per original step)
    sequential mode: gamma(2->3)=1.0 intra-turn -> A2 = 0.114,
      A0 = 0.40017."""

    PHI = np.array([[0.0], [0.1], [0.3], [0.3], [0.0]], dtype=np.float32)
    TEAM = np.array([[0], [1], [0], [0], [0]], dtype=np.int32)
    DONE = np.array([[False], [False], [False], [False], [True]])
    LEARNED = np.array([[True], [False], [True], [True], [True]])

    def _run(self, sequential):
        return np.asarray(train._pbrs_gae_returns(
            self.PHI, np.zeros((5, 1), dtype=np.float32), self.TEAM,
            self.DONE, self.LEARNED,
            np.full((5, 1), 0.42, dtype=np.float32),
            lam=0.95, sequential=sequential)).reshape(-1)

    def test_team_mode_folds_enemy_step(self):
        ret = self._run(False)
        self.assertAlmostEqual(0.3963, float(ret[0]), places=3)
        self.assertEqual(0.0, float(ret[1]))  # enemy row emits nothing
        self.assertAlmostEqual(0.1099, float(ret[2]), places=3)
        self.assertAlmostEqual(0.12, float(ret[3]), places=4)
        self.assertEqual(0.0, float(ret[4]))  # padding row

    def test_sequential_mode_folds_with_intra_turn_gamma_one(self):
        ret = self._run(True)
        self.assertAlmostEqual(0.4002, float(ret[0]), places=3)
        self.assertAlmostEqual(0.114, float(ret[2]), places=4)

    def test_terminal_potential_zero_in_gae_last_learned_step(self):
        # Invariant: F_last = -Phi(s_last) exactly, even when the raw
        # potential at the terminal state is nonzero (junk phi 99 on
        # the done row / nonzero raw terminal components).
        phi = np.array([[0.3], [99.0]], dtype=np.float32)
        done = np.array([[False], [True]])
        ret = np.asarray(train._pbrs_gae_returns(
            phi, np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.int32), done,
            np.ones((2, 1), dtype=bool),
            np.full((2, 1), 0.42, dtype=np.float32),
            lam=0.95, sequential=False)).reshape(-1)
        self.assertAlmostEqual(0.12, float(ret[0]), places=4)  # -0.3+0.42
        comp = np.array([[[1.0, 0.25, 0.0, 0.0]],
                         [[0.0, 0.3, 0.0, 0.0]]], dtype=np.float32)
        # Phi_0(s_0) = 0.4*0.75 = 0.3; raw Phi_0(s_term)=0.4*0.7-0.15=0.13
        # must NOT enter: same -0.3 + 0.42.
        ret_c = np.asarray(train._pbrs_gae_returns(
            np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.int32), done,
            np.ones((2, 1), dtype=bool),
            np.full((2, 1), 0.42, dtype=np.float32),
            lam=0.95, sequential=False, phi_comp=comp)).reshape(-1)
        self.assertAlmostEqual(0.12, float(ret_c[0]), places=4)


class DoneCutTest(unittest.TestCase):
    def test_no_advantage_leaks_across_done_boundary(self):
        # terminal_ret=-1 is a placeholder constant here: only the cut
        # property (segment-local injection, no cross-boundary mass)
        # is pinned, independent of the terminal band values.
        phi = np.array([[0.0], [0.2], [0.0], [0.1], [0.5], [0.9]],
                       dtype=np.float32)
        done = np.array([[False], [False], [True], [False], [False],
                         [False]])
        ret = np.asarray(train._pbrs_gae_returns(
            phi, np.zeros((6, 1), dtype=np.float32),
            np.zeros((6, 1), dtype=np.int32), done,
            np.ones((6, 1), dtype=bool),
            np.full((6, 1), -1.0, dtype=np.float32),
            lam=0.95, sequential=False)).reshape(-1)
        # segment 1 (hand-derived, gamma .99): A1 = -0.2 - 1 = -1.2
        # exactly -- any leak from segment 2 would move it.
        self.assertAlmostEqual(-1.2, float(ret[1]), places=6)
        self.assertAlmostEqual(-0.9306, float(ret[0]), places=3)
        self.assertEqual(0.0, float(ret[2]))  # done row carries nothing
        # segment 2 starts clean: last step F + R = -0.9 - 1 = -1.9
        self.assertAlmostEqual(-1.9, float(ret[5]), places=6)
        self.assertAlmostEqual(-0.9178, float(ret[3]), places=3)


class SignFlipComponentsTest(unittest.TestCase):
    def test_team1_damage_credited_in_team1_frame(self):
        # Team 1 deals 70% of team 0's pool: Phi_1 rises by 0.4*0.7.
        comp = np.array([[[1.0, 1.0, 0.0, 0.0]], [[0.3, 1.0, 0.0, 0.0]],
                         [[0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        done = np.array([[False], [False], [True]])
        team1 = np.ones((3, 1), dtype=np.int32)
        rewards = train._pbrs_shaping_rewards(
            np.zeros((3, 1), dtype=np.float32), team1, done,
            np.ones((3, 1), dtype=bool), gamma=1.0, phi_comp=comp)
        self.assertAlmostEqual(0.28, float(np.asarray(rewards)[0, 0]),
                               places=4)

    def test_mirrored_boards_get_mirrored_credit(self):
        # Board A team 0 guts team 1; board B team 1 guts team 0 by the
        # same pooled amount. Same acting-frame credit.
        comp = np.zeros((3, 2, 4), dtype=np.float32)
        comp[0] = [[1.0, 1.0, 0, 0], [1.0, 1.0, 0, 0]]
        comp[1] = [[1.0, 0.3, 0, 0], [0.3, 1.0, 0, 0]]
        comp[2] = [[1.0, 0.3, 0, 0], [0.3, 1.0, 0, 0]]
        done = np.array([[False, False], [False, False], [True, True]])
        team = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int32)
        rewards = np.asarray(train._pbrs_shaping_rewards(
            np.zeros((3, 2), dtype=np.float32), team, done,
            np.ones((3, 2), dtype=bool), gamma=1.0, phi_comp=comp))
        self.assertAlmostEqual(float(rewards[0, 0]), float(rewards[0, 1]),
                               places=6)
        self.assertGreater(float(rewards[0, 0]), 0.0)

    def test_potential_mirror_is_swap_not_negation(self):
        comp = np.array([[[1.0, 0.4, 0.2, 0.5]]], dtype=np.float32)
        phi0, phi1 = train._potentials_from_components(comp)
        self.assertAlmostEqual(0.22, float(np.asarray(phi0).reshape(-1)[0]),
                               places=6)   # .4*.6 - .15*0 - .1*.2
        self.assertAlmostEqual(-0.14, float(np.asarray(phi1).reshape(-1)[0]),
                               places=6)   # .4*0 - .15*.6 - .1*.5


class CollectorPhiTest(unittest.TestCase):
    def test_max_shape_size_guard(self):
        # sequential max: T=1200, B=512. phi f32 2.5MB, comp f32 9.8MB.
        self.assertLessEqual(1200 * 512 * 4, 2_500_000)
        self.assertEqual(1200 * 512 * 4 * 4, 9_830_400)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class CollectorRolloutPhiTest(unittest.TestCase):
    def _setup(self, sequential=False, hp=None):
        import jax
        import jax.numpy as jnp
        from combat.encounter import env, model

        B, N, S = 2, 2, 2
        tables = {k: np.zeros((B, N, S), dtype=np.float32)
                  for k in train.TABLE_KEYS}
        tables["spell_ap"][:] = 1.0
        tables["spell_damage"][:] = 10.0
        tables["spell_rmax"][:] = 9.0
        tables["spell_ally"] = np.zeros((B, N, S), dtype=bool)
        tables["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
        spec = {
            "hp": np.full((B, N), 100.0, dtype=np.float32) if hp is None
                  else np.asarray(hp, dtype=np.float32),
            "max_hp": np.full((B, N), 100.0, dtype=np.float32),
            "ap_max": np.full((B, N), 3.0, dtype=np.float32),
            "mp_max": np.full((B, N), 3.0, dtype=np.float32),
            "power": np.zeros((B, N), dtype=np.float32),
            "res": np.zeros((B, N, 5), dtype=np.float32),
            "dist": np.ones((B, N), dtype=np.float32),
            "initiative": np.zeros((B, N), dtype=np.float32),
            "alive": np.ones((B, N), dtype=bool),
            "first_team": np.zeros((B,), dtype=np.int32),
        }
        cfg = env.Config(allies=1, enemies=1, spells=2, max_rounds=4,
                         sequential_casts=sequential)
        tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
        spec_j = {k: jnp.asarray(v) for k, v in spec.items()}
        state0 = env.initial_state(spec_j, tables_j, cfg)
        obs0, glob0, _ = env.observe(state0, tables_j, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                                   glob0.shape[-1], cfg, hidden=8, layers=0)
        return cfg, params, state0, tables_j

    def test_chunked_stamps_phi_and_components_done_rows_zero(self):
        cfg, params, state0, tables_j = self._setup(
            hp=[[100.0, 50.0], [100.0, 50.0]])
        _, chunked, _ = train.make_rollout(cfg, 6, opponent="heuristic")
        import jax
        traj = chunked(params, state0, tables_j, jax.random.PRNGKey(3))
        phi = np.asarray(traj["phi"])
        comp = np.asarray(traj["phi_comp"])
        self.assertEqual((6, 2), phi.shape)
        self.assertEqual((6, 2, 4), comp.shape)
        # step 0 pre-step state: frac0=1, frac1=0.5, no erosion yet:
        # Phi_0 = 0.4*(1-0.5) - 0.15*0 - 0 = 0.2
        self.assertAlmostEqual(0.2, float(phi[0, 0]), places=5)
        np.testing.assert_allclose(comp[0, 0], [1.0, 0.5, 0.0, 0.0],
                                   atol=1e-6)
        done_rows = np.asarray(traj["done_before"])
        self.assertTrue(np.all(phi[done_rows] == 0.0))
        self.assertTrue(np.all(comp[done_rows] == 0.0))

    def test_sequential_and_pmap_shapes(self):
        import jax
        cfg, params, state0, tables_j = self._setup(sequential=True)
        _, chunked, pmap_chunked = train.make_rollout(
            cfg, 8, opponent="heuristic")
        traj = chunked(params, state0, tables_j, jax.random.PRNGKey(5))
        self.assertEqual((8, 2), np.asarray(traj["phi"]).shape)
        self.assertEqual((8, 2, 4), np.asarray(traj["phi_comp"]).shape)
        dev_state = train._shard_inputs(state0, 1)
        dev_tables = train._shard_inputs(tables_j, 1)
        dev_keys = jax.random.split(jax.random.PRNGKey(7), 1)
        traj_p = pmap_chunked(params, dev_state, dev_tables, dev_keys,
                              chunk=4)
        self.assertEqual((1, 8, 2), np.asarray(traj_p["phi"]).shape)
        self.assertEqual((1, 8, 2, 4), np.asarray(traj_p["phi_comp"]).shape)
        # and the pmap traj feeds the PBRS prepare path end to end
        batch = train.prepare_batch(traj_p, cfg, pbrs=True)
        self.assertTrue(np.all(np.isfinite(np.asarray(batch["ret"]))))


class FlipsGammaPlumbingTest(unittest.TestCase):
    """S1: exact flip stamps feed gamma = 0.99**flips (sequential)."""

    def test_flips_gamma_pow_and_team_mode_ignored(self):
        team = np.array([[0], [1], [0]], dtype=np.int32)
        done = np.zeros((3, 1), dtype=bool)
        flips = np.array([[2], [0], [1]], dtype=np.int32)
        gamma = np.asarray(train._pbrs_gamma(team, done, True, flips=flips))
        np.testing.assert_allclose(gamma.reshape(-1), [0.9801, 1.0, 0.99],
                                   atol=1e-7)
        self.assertEqual(np.float32, gamma.dtype)
        # Chosen semantics: team mode ignores stamps, legacy inference
        # (0.99/step) returned byte-identical.
        gamma_team = np.asarray(
            train._pbrs_gamma(team, done, False, flips=flips))
        np.testing.assert_array_equal(
            gamma_team, np.full((3, 1), np.float32(0.99), dtype=np.float32))
        # flips=None stays the legacy inferred sequence.
        gamma_leg = np.asarray(train._pbrs_gamma(team, done, True))
        np.testing.assert_allclose(gamma_leg.reshape(-1),
                                   [0.99, 0.99, 1.0], atol=1e-7)

    def test_flips_gae_exactly_matches_legacy_folding(self):
        # Legacy folding fixture (LearnedFoldingTest): enemy row t=1
        # folds into learned row 0. The collected-only twin (rows
        # 0,2,3) spans flips=[2,0,0]: gamma_fold(0->next)=0.99**2 is
        # the f32 product 0.99*0.99 the legacy path accumulates, so
        # the returns must match EXACTLY (array_equal, no tolerance).
        phi = LearnedFoldingTest.PHI
        team = LearnedFoldingTest.TEAM
        done = LearnedFoldingTest.DONE
        learned = LearnedFoldingTest.LEARNED
        zeros5 = np.zeros((5, 1), dtype=np.float32)
        term5 = np.full((5, 1), 0.42, dtype=np.float32)
        legacy = np.asarray(train._pbrs_gae_returns(
            phi, zeros5, team, done, learned, term5,
            lam=0.95, sequential=True)).reshape(-1)
        inferred = np.asarray(train._pbrs_gae_returns(
            phi, zeros5, team, done, learned, term5, lam=0.95,
            sequential=True,
            flips=np.array([[1], [1], [0], [0], [0]], dtype=np.int32),
        )).reshape(-1)
        np.testing.assert_array_equal(legacy, inferred)
        collected = np.asarray(train._pbrs_gae_returns(
            phi[[0, 2, 3]], np.zeros((3, 1), dtype=np.float32),
            team[[0, 2, 3]], np.zeros((3, 1), dtype=bool),
            np.ones((3, 1), dtype=bool),
            np.full((3, 1), 0.42, dtype=np.float32), lam=0.95,
            sequential=True,
            flips=np.array([[2], [0], [0]], dtype=np.int32),
        )).reshape(-1)
        np.testing.assert_array_equal(legacy[[0, 2, 3]], collected)
        self.assertAlmostEqual(0.40017, float(collected[0]), places=4)


class SegEndBootstrapPlumbingTest(unittest.TestCase):
    """S1: seg_end cuts inbound carry at the stamped (segment-last)
    row; boot stamps seed the reverse-scan init on unfinished tails."""

    def _seg_run(self, phi, value, term):
        return np.asarray(train._pbrs_gae_returns(
            phi, value, np.zeros((4, 1), dtype=np.int32),
            np.zeros((4, 1), dtype=bool), np.ones((4, 1), dtype=bool), term,
            lam=0.95, sequential=True,
            flips=np.zeros((4, 1), dtype=np.int32),
            seg_end=np.array([[False], [True], [False], [False]]),
        )).reshape(-1)

    def test_seg_end_cut_two_segments_hand_computed(self):
        # Hand-derived (flips=0 -> gamma 1, lambda .95):
        # seg1 last t1: F=-0.2, R=F+0.42=0.22, A1=0.22 (V=0)
        # seg1 t0: F=0.2-0=0.2, A0=0.2+0.95*0.22=0.409
        # seg2 values are junk (5,7) and must not leak into seg1.
        ret = self._seg_run(
            np.array([[0.0], [0.2], [0.5], [0.9]], dtype=np.float32),
            np.array([[0.0], [0.0], [5.0], [7.0]], dtype=np.float32),
            np.array([[0.0], [0.42], [0.0], [0.10]], dtype=np.float32))
        self.assertAlmostEqual(0.409, float(ret[0]), places=5)
        self.assertAlmostEqual(0.22, float(ret[1]), places=5)
        # Invariance: arbitrary segment-2 phi/value/terminal junk
        # leaves segment-1 rows bit-identical.
        junk = self._seg_run(
            np.array([[0.0], [0.2], [9.0], [9.0]], dtype=np.float32),
            np.array([[0.0], [0.0], [99.0], [99.0]], dtype=np.float32),
            np.array([[0.0], [0.42], [0.0], [9.0]], dtype=np.float32))
        np.testing.assert_array_equal(ret[:2], junk[:2])

    def test_segment_internal_propagation_survives_cut(self):
        # The cut is inbound at t1; A1 must still fold into A0
        # (asserted 0.409 above, which includes 0.95*0.22). If the
        # outbound carry were zeroed at seg_end, A0 would be 0.2.
        ret = self._seg_run(
            np.array([[0.0], [0.2], [0.5], [0.9]], dtype=np.float32),
            np.zeros((4, 1), dtype=np.float32),
            np.array([[0.0], [0.42], [0.0], [0.10]], dtype=np.float32))
        self.assertGreater(float(ret[0]), 0.40)

    def _boot_run(self, seg_end, term_last, boot=True, team0=True):
        kw = {}
        if boot:
            kw = dict(boot_value=np.array([2.0], dtype=np.float32),
                      boot_team=np.array([0 if team0 else 1],
                                         dtype=np.int32),
                      boot_phi_comp=np.array([[1.0, 0.5, 0.0, 0.0]],
                                             dtype=np.float32))
        return np.asarray(train._pbrs_gae_returns(
            np.array([[0.1], [0.2], [0.3]], dtype=np.float32),
            np.array([[0.0], [0.0], [0.4]], dtype=np.float32),
            np.zeros((3, 1), dtype=np.int32), np.zeros((3, 1), dtype=bool),
            np.ones((3, 1), dtype=bool),
            np.array([[0.0], [0.0], [term_last]], dtype=np.float32),
            lam=0.95, sequential=True,
            flips=np.array([[0], [0], [1]], dtype=np.int32),
            seg_end=seg_end, **kw)).reshape(-1)

    def test_bootstrap_unfinished_last_row_hand_computed(self):
        # Phi0_boot = 0.4*(1-0.5)-0.15*0-0 = 0.2, gamma_fold=0.99.
        # delta_last = 0.99*(boot 2.0 + 0.2) - 0.3 - v=0.4 -> 1.478;
        # ret_last = delta + v = 0.99*2.2 - 0.3 = 1.878.
        ret = self._boot_run(np.zeros((3, 1), dtype=bool), 0.0)
        self.assertAlmostEqual(1.878, float(ret[2]), places=5)
        # No boot stamps: legacy zero init, terminal-form last row.
        plain = self._boot_run(np.zeros((3, 1), dtype=bool), 0.0,
                               boot=False)
        self.assertAlmostEqual(-0.3, float(plain[2]), places=5)

    def test_bootstrap_ignored_when_finished_exactly(self):
        seg = np.array([[False], [False], [True]])
        with_boot = self._boot_run(seg, 0.42, boot=True)
        no_boot = self._boot_run(seg, 0.42, boot=False)
        np.testing.assert_array_equal(with_boot, no_boot)
        # F_last + term = -0.3 + 0.42.
        self.assertAlmostEqual(0.12, float(with_boot[2]), places=5)

    def test_bootstrap_team1_frame_sign(self):
        # Single team-1 row: phi_act=-0.3 (negation fallback),
        # Phi1_boot = -0.15*0.5 = -0.075, boot_sign=-1 (team-0 frame
        # val_next=-2). Acting-frame ret = 0.99*(2.0-0.075)+0.3.
        ret = np.asarray(train._pbrs_gae_returns(
            np.array([[0.3]], dtype=np.float32),
            np.array([[0.4]], dtype=np.float32),
            np.array([[1]], dtype=np.int32), np.zeros((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool), np.zeros((1, 1), dtype=np.float32),
            lam=0.95, sequential=True,
            flips=np.array([[1]], dtype=np.int32),
            seg_end=np.zeros((1, 1), dtype=bool),
            boot_value=np.array([2.0], dtype=np.float32),
            boot_team=np.array([1], dtype=np.int32),
            boot_phi_comp=np.array([[1.0, 0.5, 0.0, 0.0]],
                                  dtype=np.float32))).reshape(-1)
        self.assertAlmostEqual(2.20575, float(ret[0]), places=5)


_STAMP_KEYS = ("flips", "seg_end", "seg_term", "seg_winner", "boot_value",
               "boot_phi_comp", "boot_team", "episodes_done")


def _stamped(traj, pmap=False):
    if not pmap:
        seg_end = np.zeros((3, 2), dtype=bool)
        seg_end[-1] = True  # finished: boot stamps must be ignored
        seg_term = np.array([[0, 0], [0, 0], [0.42, 0.10]],
                            dtype=np.float32)
        traj.update({
            "flips": np.zeros((3, 2), dtype=np.int32), "seg_end": seg_end,
            "seg_term": seg_term,
            "seg_winner": np.full((3, 2), -1, dtype=np.int32),
            "boot_value": np.zeros(2, dtype=np.float32),
            "boot_team": np.zeros(2, dtype=np.int32),
            "boot_phi_comp": np.zeros((2, 4), dtype=np.float32),
            "episodes_done": np.zeros(2, dtype=np.int32)})
        return traj
    seg_end = np.zeros((2, 3, 2), dtype=bool)
    seg_end[:, -1] = True
    traj.update({
        "flips": np.zeros((2, 3, 2), dtype=np.int32), "seg_end": seg_end,
        "seg_term": np.array(
            [[[0, 0], [0, 0], [0.42, 0.10]], [[0, 0], [0, 0], [0.10, 0.42]]],
            dtype=np.float32),
        "seg_winner": np.full((2, 3, 2), -1, dtype=np.int32),
        "boot_value": np.zeros((2, 2), dtype=np.float32),
        "boot_team": np.zeros((2, 2), dtype=np.int32),
        "boot_phi_comp": np.zeros((2, 2, 4), dtype=np.float32),
        "episodes_done": np.zeros((2, 2), dtype=np.int32)})
    return traj


class PrepareBatchStampsTest(unittest.TestCase):
    """S1: stamp keys never leak into the flat batch; seg_term is the
    terminal source; absent stamps pin the legacy dict byte-for-byte."""

    SEQ = Config(allies=1, enemies=4, sequential_casts=True)

    def test_without_stamps_keys_and_shapes_pin(self):
        single = train.prepare_batch(_traj(), CFG, pbrs=True)
        self.assertEqual(set(single), {
            "actor_mask", "amask", "done_before", "glob", "learned",
            "logp", "move", "move_mask", "obs", "ret", "spell",
            "spell_mask", "target", "target_mask", "team", "valid",
            "value"})
        self.assertEqual((6, 4), np.asarray(single["obs"]).shape)
        self.assertEqual((6,), np.asarray(single["ret"]).shape)
        pmap = train.prepare_batch(_traj(pmap=True), CFG, pbrs=True)
        self.assertEqual(set(pmap), {
            "actor_mask", "amask", "glob", "logp", "move", "move_mask",
            "obs", "ret", "spell", "spell_mask", "target", "target_mask",
            "valid", "value"})
        self.assertEqual((2, 6), np.asarray(pmap["ret"]).shape)
        for key in _STAMP_KEYS:
            self.assertNotIn(key, single)
            self.assertNotIn(key, pmap)

    def test_single_stamps_excluded_and_seg_term_source(self):
        traj = _stamped(_traj())
        # Win broadcast would inject 2.0; seg_term must win instead.
        traj["winner"] = np.array([0, 0], dtype=np.int32)
        batch = train.prepare_batch(traj, self.SEQ, pbrs=True)
        for key in _STAMP_KEYS:
            self.assertNotIn(key, batch)
        ret = np.asarray(batch["ret"]).reshape(3, 2)
        # Last row (seg_end, boot ignored): -Phi + seg_term with
        # Phi0(s_last)=0.28 -> [0.14, -0.18].
        self.assertAlmostEqual(0.14, float(ret[2, 0]), places=4)
        self.assertAlmostEqual(-0.18, float(ret[2, 1]), places=4)

    def test_pmap_stamps_excluded_and_transposed(self):
        traj = _stamped(_traj(pmap=True), pmap=True)
        batch = train.prepare_batch(traj, self.SEQ, pbrs=True)
        for key in _STAMP_KEYS:
            self.assertNotIn(key, batch)
        ret = np.asarray(batch["ret"]).reshape(2, 3, 2)
        np.testing.assert_allclose(ret[:, -1, :],
                                   [[0.14, -0.18], [-0.18, 0.14]],
                                   atol=1e-4)


if __name__ == "__main__":
    unittest.main()
