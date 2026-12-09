"""Train-side reward shaping and dice-flag persistence (w21).

Two divergences pinned here, each by the number a wrong implementation moves:

reward   `env.terminal_reward` pays a round-cap draw 0, the same as a
         genuine draw, so a policy that cannot kill the enemy banks 0 by
         stalling (pass-only measured ~14% draws on held-out real boards vs
         ~0.4% for the heuristic mirror at max_rounds=24). The training-only
         shaping in `train.shaped_terminal_reward` pays a cap draw -1 (the
         side that did not kill lost) while a mutual-death draw -- both
         teams eliminated on the same step, final_hp all zero -- keeps 0.
         Elimination wins/losses are unchanged, and `env.terminal_reward`
         itself is untouched.
flags    shipped checkpoints save `sequential_casts`/`stochastic_damage`
         in their config dict, but both loaders dropped the keys, so eval
         and live play silently reverted to legacy EV team-steps. Old
         checkpoints without the keys keep False (checkpoint loader) /
         the fallback cfg's flags (benchmark loader).
guard    requesting stochastic damage on a corpus without
         spell_dmg_min/spell_dmg_max raised nothing and trained EV damage
         behind a dice label; `train.require_stochastic_tables` refuses,
         naming the missing columns, before any rollout.
"""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import train
from combat.encounter.checkpoint import config_from_payload, load_params_config
from combat.encounter.env import Config

try:
    from combat.encounter.benchmark import config_from_saved
except Exception:  # benchmark hard-imports jax; the numpy-only ship interpreter cannot
    config_from_saved = None


def _shaped(winner, acting, final_hp=None, allies=1):
    cfg = Config(allies=allies, enemies=4)
    out = train.shaped_terminal_reward(
        np.asarray(winner), np.asarray(acting),
        None if final_hp is None else np.asarray(final_hp), cfg)
    return np.asarray(out)


class ShapedRewardTest(unittest.TestCase):
    def test_cap_draw_is_loss_for_both_acting_teams(self):
        # winner==2 with a living actor on each side: nobody was killed.
        final_hp = [[10.0, 5.0, 5.0, 5.0, 5.0]]
        self.assertEqual([-1.0], _shaped([[2]], [[0]], final_hp).reshape(-1).tolist())
        self.assertEqual([-1.0], _shaped([[2]], [[1]], final_hp).reshape(-1).tolist())

    def test_mutual_death_draw_keeps_zero(self):
        # Both teams eliminated on the same step: a trade, not a stall.
        final_hp = [[0.0, 0.0, 0.0, 0.0, 0.0]]
        self.assertEqual([0.0], _shaped([[2]], [[0]], final_hp).reshape(-1).tolist())
        self.assertEqual([0.0], _shaped([[2]], [[1]], final_hp).reshape(-1).tolist())

    def test_elimination_unchanged(self):
        final_hp = [[10.0, 0.0, 0.0, 0.0, 0.0]]  # only the player lives
        self.assertEqual([1.0], _shaped([[0]], [[0]], final_hp).reshape(-1).tolist())
        self.assertEqual([-1.0], _shaped([[0]], [[1]], final_hp).reshape(-1).tolist())
        self.assertEqual([-1.0], _shaped([[1]], [[0]], final_hp).reshape(-1).tolist())
        self.assertEqual([1.0], _shaped([[1]], [[1]], final_hp).reshape(-1).tolist())

    def test_unfinished_episode_is_loss(self):
        # Rollout horizon exhausted without a kill: winner stays -1.
        final_hp = [[10.0, 5.0, 5.0, 5.0, 5.0]]
        self.assertEqual([-1.0], _shaped([[-1]], [[0]], final_hp).reshape(-1).tolist())

    def test_no_final_hp_falls_back_to_env_return(self):
        self.assertEqual([0.0], _shaped([[2]], [[0]]).reshape(-1).tolist())
        self.assertEqual([1.0], _shaped([[0]], [[0]]).reshape(-1).tolist())

    def test_prepare_batch_cap_draw_pays_minus_one(self):
        # Three boards, three steps: cap draw / player win / mutual death.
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
                [10.0, 5.0, 5.0, 5.0, 5.0],   # cap: both sides alive
                [10.0, 0.0, 0.0, 0.0, 0.0],   # player win
                [0.0, 0.0, 0.0, 0.0, 0.0],    # mutual death
            ], dtype=np.float32),
        }
        batch = train.prepare_batch(traj, Config(allies=1, enemies=4))
        ret = np.asarray(batch["ret"]).reshape(T, B)
        np.testing.assert_array_equal(ret, np.array([
            [-1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ]))


class FlagPersistenceTest(unittest.TestCase):
    def test_checkpoint_payload_preserves_dice_flags(self):
        cfg = Config(sequential_casts=True, stochastic_damage=True)
        got = config_from_payload({"config": dict(cfg.__dict__)})
        self.assertTrue(got.sequential_casts)
        self.assertTrue(got.stochastic_damage)

    def test_checkpoint_without_keys_defaults_false(self):
        got = config_from_payload({"config": {"allies": 1, "enemies": 4}})
        self.assertFalse(got.sequential_casts)
        self.assertFalse(got.stochastic_damage)
        self.assertFalse(config_from_payload({}).sequential_casts)

    def test_checkpoint_file_round_trip(self):
        cfg = Config(sequential_casts=True, stochastic_damage=True)
        payload = {
            "params": {"w": np.zeros((2, 2), dtype=np.float32)},
            "config": dict(cfg.__dict__),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pkl"
            path.write_bytes(pickle.dumps(payload))
            _params, got = load_params_config(path)
        self.assertTrue(got.sequential_casts)
        self.assertTrue(got.stochastic_damage)

    @unittest.skipUnless(config_from_saved is not None, "benchmark needs jax")
    def test_benchmark_loader_preserves_dice_flags(self):
        saved = {"sequential_casts": True, "stochastic_damage": True}
        got = config_from_saved(saved, Config())
        self.assertTrue(got.sequential_casts)
        self.assertTrue(got.stochastic_damage)

    @unittest.skipUnless(config_from_saved is not None, "benchmark needs jax")
    def test_benchmark_loader_without_keys_uses_fallback(self):
        got = config_from_saved({}, Config(sequential_casts=True))
        self.assertTrue(got.sequential_casts)
        self.assertFalse(got.stochastic_damage)
        got = config_from_saved({}, Config())
        self.assertFalse(got.sequential_casts)
        self.assertFalse(got.stochastic_damage)


class StochasticGuardTest(unittest.TestCase):
    def test_missing_dice_tables_raise_naming_columns(self):
        cfg = Config(stochastic_damage=True)
        with self.assertRaises(ValueError) as ctx:
            train.require_stochastic_tables({}, cfg, source="corpus.npz")
        self.assertIn("spell_dmg_min", str(ctx.exception))
        self.assertIn("spell_dmg_max", str(ctx.exception))

    def test_partial_dice_tables_raise_naming_missing(self):
        cfg = Config(stochastic_damage=True)
        with self.assertRaises(ValueError) as ctx:
            train.require_stochastic_tables({"spell_dmg_min": np.zeros(1)}, cfg)
        self.assertIn("spell_dmg_max", str(ctx.exception))

    def test_complete_dice_tables_pass(self):
        cfg = Config(stochastic_damage=True)
        train.require_stochastic_tables(
            {"spell_dmg_min": np.zeros(1), "spell_dmg_max": np.ones(1)}, cfg)

    def test_flag_off_never_raises(self):
        train.require_stochastic_tables({}, Config(stochastic_damage=False))

    def test_train_entry_refuses_dice_on_ev_corpus(self):
        # Minimal corpus carrying only the seven base tables: the dice guard
        # sits right after load_encounters, before any rollout machinery.
        B, N, S = 4, 5, 4
        data = {k: np.zeros((B, N, S), dtype=np.float32) for k in train.TABLE_KEYS}
        data.update({
            "hp": np.ones((B, N), dtype=np.float32),
            "alive": np.ones((B, N), dtype=bool),
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encounters_ev.npz"
            np.savez(path, **data)
            args = train.build_parser().parse_args(
                ["--data", str(path), "--samples", "4", "--stochastic-damage"])
            with self.assertRaises(ValueError) as ctx:
                train.train(args)
        self.assertIn("spell_dmg_min", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
