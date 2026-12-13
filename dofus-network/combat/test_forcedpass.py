"""Forced-pass absorption inside sequential `step` (w50-forcedpass).

Flag `cfg.absorb_forced_pass` (default OFF): one flag-on `step` applies
the caller's micro-step, then synthetic hold+pass micro-steps while
the next actor's `action_masks` spell mask is pass-only. The bar is
exact state equality with the flag-off manual loop feeding the same
hold+pass micros, on every state key -- turn flips, refills and round
ticks inside absorbed micros included. A second contract is pinned
too: one flag-on call spans at most one team flip (the caller's micro
included), so train.py's PBRS gamma -- inferred from the collected
acting-team sequence in `_pbrs_gamma` -- stays exact per collected
transition; these tests reach the round tick via two absorbed calls
and compare against the four-micro manual loop.
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step

CFG = Config(allies=3, enemies=1, spells=2, max_rounds=8, max_dist=12,
             casts_per_turn=2, sequential_casts=True)
N = 4  # allies 0,1,2 (team 0), enemy 3 (team 1)


def _board(batch=1, real_actor1=False):
    """Pass-only boards (every spell costs 99 AP) unless `real_actor1`
    gives board 1's actor 1 one affordable in-range enemy spell."""
    ap = np.full((batch, N, 2), 99.0, np.float32)
    dmg = np.zeros((batch, N, 2), np.float32)
    dmg[:, :, 0] = 10.0
    if real_actor1:
        ap[1, 1, 0] = 2.0
    dist = np.full((batch, N, N), 3.0, np.float32)
    for b in range(batch):
        for i in range(N):
            dist[b, i, i] = 0.0
    spec = {
        "hp": XP.full((batch, N), 100.0),
        "max_hp": XP.full((batch, N), 100.0),
        "ap_max": XP.full((batch, N), 6.0),
        "mp_max": XP.full((batch, N), 3.0),
        "power": XP.zeros((batch, N)),
        "res": XP.zeros((batch, N, 5)),
        "dist": XP.asarray(dist),
        "initiative": XP.asarray(np.tile([[4.0, 3.0, 2.0, 1.0]], (batch, 1))),
        "alive": XP.ones((batch, N), dtype=bool),
        "first_team": XP.zeros((batch,), dtype="int32"),
    }
    tables = {
        "spell_ap": XP.asarray(ap),
        "spell_rmin": XP.ones((batch, N, 2)),
        "spell_rmax": XP.full((batch, N, 2), 6.0),
        "spell_damage": XP.asarray(dmg),
        "spell_heal": XP.zeros((batch, N, 2)),
        "spell_element": XP.zeros((batch, N, 2), dtype=np.int32),
        "spell_ally": XP.zeros((batch, N, 2), dtype=bool),
    }
    return spec, tables


def _hold_pass(batch):
    return {"move": XP.ones((batch, N), dtype="int32"),
            "spell": XP.full((batch, N), CFG.spells, dtype="int32"),
            "target": XP.zeros((batch, N), dtype="int32")}


def _assert_state_equal(test, got, want, rows=None):
    for k in want:
        g, w = np.asarray(got[k]), np.asarray(want[k])
        if rows is not None:
            g, w = g[rows], w[rows]
        test.assertTrue(np.array_equal(g, w), f"state[{k!r}] differs")


class DefaultOffTests(unittest.TestCase):
    def test_flag_defaults_off(self):
        self.assertFalse(Config().absorb_forced_pass)


class AbsorbEquivalenceTests(unittest.TestCase):
    def test_three_manual_micros_equal_one_absorbed_call(self):
        spec, tables = _board()
        cfg_on = replace(CFG, absorb_forced_pass=True)
        s0 = initial_state(spec, tables, CFG)
        manual = s0
        for _ in range(3):  # actors 0, 1, 2 hold+pass; the third flips
            manual = step(manual, _hold_pass(1), tables, CFG)
        absorbed = step(s0, _hold_pass(1), tables, cfg_on)
        _assert_state_equal(self, absorbed, manual)
        # Enumerated fields, for the failure message that matters.
        self.assertEqual(3, int(np.asarray(absorbed["turn_pos"])[0]))
        self.assertEqual(1, int(np.asarray(absorbed["acting_team"])[0]))
        self.assertEqual(0, int(np.asarray(absorbed["round"])[0]))
        self.assertFalse(bool(np.asarray(absorbed["done"])[0]))

    def test_no_forced_pass_board_flag_on_equals_flag_off(self):
        spec, tables = _board()
        tables["spell_ap"] = XP.full((1, N, 2), 2.0)
        tables["spell_damage"] = XP.full((1, N, 2), 10.0)
        cfg_on = replace(CFG, absorb_forced_pass=True)
        s0 = initial_state(spec, tables, CFG)
        cast = {"move": XP.ones((1, N), dtype="int32"),
                "spell": XP.zeros((1, N), dtype="int32"),
                "target": XP.full((1, N), 3, dtype="int32")}
        off = step(s0, cast, tables, CFG)
        on = step(s0, cast, tables, cfg_on)
        _assert_state_equal(self, on, off)
        self.assertEqual(90.0, float(np.asarray(on["hp"])[0, 3]))

    def test_lagging_boards_freeze_at_their_own_decision(self):
        # Board 0 absorbs actors 1-2; board 1's actor 1 has a real
        # spell, so board 1 must freeze at actor 1 while board 0 runs
        # its extra internal micros (synthetic-done freeze).
        spec, tables = _board(batch=2, real_actor1=True)
        cfg_on = replace(CFG, absorb_forced_pass=True)
        s0 = initial_state(spec, tables, CFG)
        manual1 = step(s0, _hold_pass(2), tables, CFG)
        manual3 = manual1
        for _ in range(2):
            manual3 = step(manual3, _hold_pass(2), tables, CFG)
        absorbed = step(s0, _hold_pass(2), tables, cfg_on)
        _assert_state_equal(self, absorbed, manual3, rows=[0])
        _assert_state_equal(self, absorbed, manual1, rows=[1])
        self.assertEqual([3, 1], np.asarray(absorbed["turn_pos"]).tolist())

    def test_round_tick_via_two_calls_equals_four_manual_micros(self):
        # The one-flip cap stops the first absorbed call at the enemy
        # (flips counted incl. the caller's micro); the second call
        # spends the enemy's pass, flips back, and ticks the round.
        spec, tables = _board()
        cfg_on = replace(CFG, absorb_forced_pass=True)
        s0 = initial_state(spec, tables, CFG)
        manual = s0
        for _ in range(4):
            manual = step(manual, _hold_pass(1), tables, CFG)
        absorbed = step(s0, _hold_pass(1), tables, cfg_on)
        absorbed = step(absorbed, _hold_pass(1), tables, cfg_on)
        _assert_state_equal(self, absorbed, manual)
        self.assertEqual(1, int(np.asarray(absorbed["round"])[0]))
        self.assertEqual(0, int(np.asarray(absorbed["turn_pos"])[0]))
        self.assertEqual(0, int(np.asarray(absorbed["acting_team"])[0]))


if __name__ == "__main__":
    unittest.main()
