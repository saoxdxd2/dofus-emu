"""49-wide vs wide paired comparison on one pack (tools/compare_policies.py).

Hermetic: hand-built params at the 49/9 (legacy), 81/13 (mech+summon) and
99/17 (boss-rules+mech+summon) layouts over a tiny synthetic pack carrying
every optional block. Pre-fix, `rollout` fed the full-width observation to
every checkpoint, so the 49-wide policy crashed the first matmul on a mech
pack and the wide policies crashed on a legacy one. These tests pin the
per-policy observe view, the registry admission refusal when the pack lacks
a required block, and the paired win/loss/McNemar + boss/per-monster report
fields the post-training eval reads.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["DOFUS_FIGHT_BACKEND"] = "numpy"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from combat.encounter.backend import XP  # noqa: E402
from combat.encounter.env import Config, initial_state, observe  # noqa: E402

import compare_policies as cp  # noqa: E402

CFG = Config(allies=1, enemies=1, spells=4, max_rounds=4, max_dist=12,
             casts_per_turn=4)
B, N, S = 4, 2, 4
HIDDEN = 8


def make_params(feat, glob_dim, seed=0):
    """Forward-shaped params at one layout width (no jax random stream)."""
    rng = np.random.default_rng(seed)

    def dense(fan_in, fan_out):
        w = rng.normal(0, 0.1, (fan_in, fan_out)).astype(np.float32)
        return (XP.asarray(w), XP.zeros((fan_out,), dtype=np.float32))

    return {
        "enc1": dense(feat, HIDDEN),
        "enc2": dense(HIDDEN, HIDDEN),
        "glob": dense(glob_dim, HIDDEN),
        "ln_in": (XP.ones((HIDDEN,), dtype=np.float32),
                  XP.zeros((HIDDEN,), dtype=np.float32)),
        "blocks": [],
        "move": dense(HIDDEN, CFG.n_moves),
        "spell": dense(HIDDEN, CFG.n_spells),
        "t_q": dense(HIDDEN, HIDDEN),
        "t_k": dense(HIDDEN, HIDDEN),
        "t_bias": XP.zeros((CFG.n_spells, CFG.n_actors), dtype=np.float32),
        "value1": dense(2 * HIDDEN, HIDDEN),
        "value2": dense(HIDDEN, 1),
    }


def make_pack(full=True):
    """One pack: base kit everywhere, mech+summon+rules when `full`."""
    enemy_hp = np.asarray([40.0, 400.0, 40.0, 400.0], dtype=np.float32)
    hp = np.stack([np.full(B, 300.0, dtype=np.float32), enemy_hp], axis=1)
    spec = {
        "hp": XP.asarray(hp),
        "max_hp": XP.asarray(hp.copy()),
        "ap_max": XP.asarray(np.tile([[12.0, 6.0]], (B, 1)).astype(np.float32)),
        "mp_max": XP.asarray(np.tile([[6.0, 3.0]], (B, 1)).astype(np.float32)),
        "power": XP.zeros((B, N), dtype=np.float32),
        "res": XP.zeros((B, N, 5), dtype=np.float32),
        "dist": XP.full((B, N), 3.0, dtype=np.float32),
        "initiative": XP.asarray(np.tile([[0.0, 1.0]], (B, 1)).astype(np.float32)),
        "alive": XP.ones((B, N), dtype=bool),
        "first_team": XP.zeros((B,), dtype=np.int32),
        "monster_id": XP.asarray(np.tile([[0, 101]], (B, 1))),
        "boss": XP.asarray([[False, b] for b in (False, True, False, True)]),
    }
    spec["monster_id"] = XP.asarray(
        np.array([[0, 101], [0, 102], [0, 101], [0, 103]], dtype=np.int32))

    def row(values, dtype=np.float32):
        arr = np.zeros((B, N, S), dtype)
        for actor, value in enumerate(values):
            arr[:, actor, 0] = value
        return XP.asarray(arr)

    damage = np.zeros((B, N, S), dtype=np.float32)
    damage[:, 0, 0] = 60.0
    damage[:, 1, 0] = 8.0
    tables = {
        "spell_ap": row([3.0, 3.0]),
        "spell_rmin": row([1.0, 1.0]),
        "spell_rmax": row([6.0, 6.0]),
        "spell_damage": XP.asarray(damage),
        "spell_heal": row([0.0, 0.0]),
        "spell_element": row([0, 0], np.int32),
        "spell_ally": row([False, False], bool),
    }
    if full:
        tables["spell_kill"] = row([False, False], bool)
        tables["spell_push"] = row([1.0, 1.0])
        tables["spell_ap_delta"] = row([0.0, 0.0])
        tables["spell_mp_delta"] = row([0.0, 0.0])
        tables["spell_duration"] = row([0.0, 0.0])
        tables["spell_summon_bodies"] = row([2.0, 2.0])
        tables["spell_summon_hp"] = row([100.0, 100.0])
        tables["spell_summon_damage"] = row([10.0, 10.0])
        spec["rule_kind"] = XP.zeros((B, N), dtype=np.int32)
        spec["rule_p1"] = XP.zeros((B, N), dtype=np.float32)
        spec["rule_p2"] = XP.zeros((B, N), dtype=np.float32)
        spec["rule_p3"] = XP.zeros((B, N), dtype=np.float32)
    return spec, tables


def obs_widths(params, spec, tables):
    view_tables, layout, _detail = cp.policy_view(params, spec, tables, CFG)
    state = initial_state(spec, tables, CFG)
    obs, glob, _attn = observe(cp._view_state(state, layout), view_tables, CFG)
    return (int(obs.shape[-1]), int(glob.shape[-1])), layout, state, view_tables


class WidthViewTests(unittest.TestCase):
    def test_each_policy_observes_its_own_width_on_the_same_pack(self):
        spec, tables = make_pack(full=True)
        cases = [
            (make_params(49, 9, seed=1), (49, 9), (False, False, False, False)),
            (make_params(81, 13, seed=2), (81, 13), (False, True, True, False)),
            (make_params(99, 17, seed=3), (99, 17), (True, True, True, False)),
        ]
        for params, want, want_layout in cases:
            with self.subTest(width=want):
                got, layout, state, _view = obs_widths(params, spec, tables)
                self.assertEqual(got, want)
                self.assertEqual(tuple(bool(v) for v in layout), want_layout)
                # The real state still carries the full physics blocks:
                # step/heuristic see the whole pack, only observe is viewed.
                self.assertIn("rule_kind", state)
                self.assertIn("pool_hp", state)

    def test_wide_policy_refused_on_legacy_pack(self):
        spec, tables = make_pack(full=False)
        params81 = make_params(81, 13, seed=2)
        with self.assertRaises(ValueError) as caught:
            cp.policy_view(params81, spec, tables, CFG)
        self.assertIn("refused", str(caught.exception))
        # The shipped-legacy width is admitted on the same pack, at 49/9.
        got, _layout, _state, _view = obs_widths(make_params(49, 9, seed=1),
                                                 spec, tables)
        self.assertEqual(got, (49, 9))


class TackleLoadBoardsTests(unittest.TestCase):
    """w49-tackleadmit2: compare_policies' duplicated SPEC_KEYS whitelist
    must carry the optional tackle columns into the spec `initial_state`
    presence-gates on, and a legacy pack must stay tackle-free."""

    BLOCK = np.array([[48.0, 0.0], [33.0, 0.0], [0.0, 24.0], [33.0, 0.0]],
                     dtype=np.float32)
    EVADE = np.array([[50.0, 12.0], [50.0, 0.0], [50.0, 0.0], [50.0, 7.0]],
                     dtype=np.float32)

    def _write_pack(self, *, tackle):
        import tempfile

        spec, tables = make_pack(full=False)
        arrays = {k: np.asarray(v) for k, v in {**spec, **tables}.items()}
        if tackle:
            arrays["tackle_block"] = self.BLOCK
            arrays["tackle_evade"] = self.EVADE
        fd, name = tempfile.mkstemp(suffix=".npz")
        os.close(fd)
        self.addCleanup(os.unlink, name)
        np.savez(name, **arrays)
        return Path(name)

    def test_tackle_columns_pass_through_load_boards(self):
        spec, _tables, _ids = cp.load_boards(self._write_pack(tackle=True), B)
        np.testing.assert_array_equal(np.asarray(spec["tackle_block"]),
                                      self.BLOCK)
        np.testing.assert_array_equal(np.asarray(spec["tackle_evade"]),
                                      self.EVADE)
        state = initial_state(spec, _tables, CFG)
        self.assertIn("tackle_block", state)
        self.assertIn("tackle_evade", state)

    def test_absent_tackle_columns_stay_absent(self):
        spec, _tables, _ids = cp.load_boards(self._write_pack(tackle=False), B)
        self.assertNotIn("tackle_block", spec)
        self.assertNotIn("tackle_evade", spec)
        self.assertNotIn("tackle_block", initial_state(spec, _tables, CFG))


class PairedCompareTests(unittest.TestCase):
    def test_49_vs_81_same_boards_produces_paired_fields(self):
        spec, tables = make_pack(full=True)
        params49 = make_params(49, 9, seed=1)
        params81 = make_params(81, 13, seed=2)
        result49 = cp.rollout(params49, spec, tables, CFG, "heuristic",
                              "greedy", seed=991, steps=20)
        result81 = cp.rollout(params81, spec, tables, CFG, "heuristic",
                              "greedy", seed=992, steps=20)
        self.assertEqual(result49["obs_width"], [49, 9])
        self.assertEqual(result81["obs_width"], [81, 13])
        self.assertEqual(result49["winner"].size, B)
        self.assertEqual(result81["winner"].size, B)

        monster_ids = np.asarray(spec["monster_id"])
        summary49 = cp.summarize(result49, monster_ids, boss=np.asarray(spec["boss"]))
        summary81 = cp.summarize(result81, monster_ids, boss=np.asarray(spec["boss"]))
        for summary in (summary49, summary81):
            for key in ("win", "loss", "undecided", "undecided_explicit",
                        "boss_boards", "nonboss_boards", "per_monster"):
                self.assertIn(key, summary)
            self.assertEqual(summary["boss_boards"]["boards"], 2)
            self.assertEqual(summary["nonboss_boards"]["boards"], 2)
            self.assertEqual(set(summary["per_monster"]), {"101", "102", "103"})
            self.assertEqual(summary["per_monster"]["101"]["boards"], 2)
        self.assertEqual(summary81["obs_width"], [81, 13])
        self.assertEqual(summary81["layout"], [False, True, True, False])

        paired = cp.paired(result81, result49)
        for key in ("win_rate_gap", "bootstrap95", "mcnemar_a_win_b_not",
                    "mcnemar_b_win_a_not", "undecided_gap"):
            self.assertIn(key, paired)
        self.assertEqual(len(paired["bootstrap95"]), 2)
        self.assertIsInstance(paired["mcnemar_a_win_b_not"], int)
        self.assertIsInstance(paired["mcnemar_b_win_a_not"], int)
        self.assertLessEqual(paired["bootstrap95"][0], paired["bootstrap95"][1])


if __name__ == "__main__":
    unittest.main()
