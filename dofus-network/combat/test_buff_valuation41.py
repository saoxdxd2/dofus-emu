"""Buff valuation41: resist/AP caps, marginal resist, EV-priced MP/range.

Mirrors the stub-tables harness in ``BuffHeuristicTests``
(test_env_mechanics.py): 1 player (actor 0, team 0) + 2 monsters
(actors 1-2, team 1), slot 0 = damage, slot 1 = buff. Values are read
from ``action_values`` at ``[caster, buff_slot, recipient]``.
"""
from __future__ import annotations

import unittest
from importlib.util import find_spec

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state


def _board(*, player_damage=18.0, monster_damage=18.0, player_ap_cost=3.0,
           monster_ap_cost=4.0, player_ap_max=6.0, monster_ap_max=6.0,
           dist=(3.0, 3.0, 3.0), hp=(200.0, 200.0, 200.0),
           res_earth=(0.0, 0.0, 0.0), buff_duration=2.0):
    n = 3
    cfg = Config(allies=1, enemies=2, spells=2, max_rounds=8,
                 max_dist=12, sequential_casts=True)
    res = np.zeros((1, n, 5), np.float32)
    for actor, value in enumerate(res_earth):
        res[0, actor, 1] = value          # earth slot
    spec = {
        "hp": XP.asarray([list(hp)], dtype=np.float32),
        "max_hp": XP.asarray([[200.0] * n], dtype=np.float32),
        "ap_max": XP.asarray([[player_ap_max, monster_ap_max,
                               monster_ap_max]], dtype=np.float32),
        "mp_max": XP.asarray([[6.0, 3.0, 3.0]], dtype=np.float32),
        "power": XP.asarray([[0.0] * n], dtype=np.float32),
        "res": XP.asarray(res),
        "dist": XP.asarray([list(dist)], dtype=np.float32),
        "initiative": XP.asarray([[0.0, 1.0, 1.0]], dtype=np.float32),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([1], dtype="int32"),
    }

    def rows(player_row, monster_row, dtype=np.float32):
        arr = np.zeros((1, n, 2), dtype)
        arr[0, 0] = player_row
        arr[0, 1:] = monster_row
        return XP.asarray(arr)

    tables = {
        "spell_ap": rows([player_ap_cost, 2.0], [monster_ap_cost, 2.0]),
        "spell_rmin": rows([1.0, 1.0], [1.0, 1.0]),
        "spell_rmax": rows([6.0, 1.0], [6.0, 1.0]),
        "spell_damage": rows([player_damage, 0.0], [monster_damage, 0.0]),
        "spell_heal": rows([0.0, 0.0], [0.0, 0.0]),
        "spell_element": rows([1, 0], [1, 0], np.int32),
        "spell_ally": rows([False, False], [False, False], bool),
        "spell_duration": rows([0.0, buff_duration], [0.0, buff_duration]),
    }
    return spec, tables, cfg


def _values(spec, tables, cfg):
    from combat.encounter.heuristic import action_values

    state = initial_state(spec, tables, cfg)
    value, legal, _acting = action_values(state, tables, cfg)
    return np.asarray(value), np.asarray(legal)


def _resist_tables(tables, pct):
    buff = np.zeros((1, 3, 2, 5), np.float32)
    buff[0, 1:, 1, 1] = pct
    tables["spell_buff_resist"] = XP.asarray(buff)
    return tables


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class ResistValuationTests(unittest.TestCase):
    def test_100pct_resist_capped_half_hp_and_below_equal_hp_kill(self):
        # Player pre-resist turn EV vs a monster: 100/AP3 x AP6 = 200.
        # Permanent (duration -1 -> 6) 100% resist: uncapped old value
        # was 1.0 x 200 x 6 = 1200 clipped only at full HP (200), tying
        # a 200-damage kill. New: min(dur,3) then cap 0.5*hp = 100.
        spec, tables, cfg = _board(player_damage=100.0,
                                   monster_damage=200.0, buff_duration=-1.0)
        _resist_tables(tables, 100.0)
        value, _legal = _values(spec, tables, cfg)
        buff = float(value[0, 1, 1, 2])
        kill_line = float(value[0, 1, 0, 0])  # monster slot0 vs player
        self.assertAlmostEqual(200.0, kill_line, delta=0.5)
        self.assertLessEqual(buff, 0.5 * 200.0 + 0.01)
        self.assertLess(buff, kill_line)
        self.assertGreater(buff, 90.0)

    def test_marginal_resist_base80_buff50_credits_only_20pts(self):
        # Recipient base earth res 80, buff +50: marginal fraction is
        # (clip(130)-clip(80))/100 = 0.20, applied to PRE-resist
        # incoming. Player pre = 100/AP3 x AP6 = 200, post = 40.
        # Duration 2: new = 0.20 x 200 x 2 = 80. Old post-resist
        # formula: 0.50 x 40 x 2 = 40. Full-50-on-pre would cap at 100.
        spec, tables, cfg = _board(player_damage=100.0,
                                   res_earth=(0.0, 0.0, 80.0),
                                   buff_duration=2.0)
        _resist_tables(tables, 50.0)
        value, _legal = _values(spec, tables, cfg)
        buff = float(value[0, 1, 1, 2])
        self.assertAlmostEqual(80.0, buff, delta=0.5)
        self.assertGreater(buff, 60.0)   # not the old 40 (post-resist base)

    def test_resist_duration_credit_capped_at_3(self):
        # Base 0, buff 10%, player pre = 50/AP3 x AP6 = 100, permanent
        # duration (-1 -> 6): new = 0.10 x 100 x min(6,3) = 30, not 60.
        spec, tables, cfg = _board(player_damage=50.0, buff_duration=-1.0)
        _resist_tables(tables, 10.0)
        value, _legal = _values(spec, tables, cfg)
        self.assertAlmostEqual(30.0, float(value[0, 1, 1, 2]), delta=0.5)


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class MpRangeValuationTests(unittest.TestCase):
    # Target actor 2 dist 3 -> dist_gap = 3-1 = 2, closed by gain 2.
    # Recipient best turn EV (monster_damage/AP4 x AP6, vs player):
    #   damage 18 -> 27, damage 9 -> 13.5, damage 36 -> 54.
    # Value = 0.35 x best_turn_ev x min(duration,2), capped 0.5*hp.
    # Old flat value was gain 2 x 0.5 x 2 = 2.0 regardless of damage.

    def test_mp_buff_proportional_to_enabled_turn_ev(self):
        for monster_damage, expected in ((18.0, 18.9), (9.0, 9.45)):
            with self.subTest(monster_damage=monster_damage):
                spec, tables, cfg = _board(monster_damage=monster_damage,
                                           buff_duration=2.0)
                gain = np.zeros((1, 3, 2), np.float32)
                gain[0, 1:, 1] = 2.0
                tables["spell_buff_mp"] = XP.asarray(gain)
                value, _legal = _values(spec, tables, cfg)
                buff = float(value[0, 1, 1, 2])
                self.assertAlmostEqual(expected, buff, delta=0.5)
                self.assertGreater(buff, 2.0 + 1.0)  # not flat 0.5/pt

    def test_range_buff_proportional_to_enabled_turn_ev(self):
        for monster_damage, expected in ((36.0, 37.8), (18.0, 18.9)):
            with self.subTest(monster_damage=monster_damage):
                spec, tables, cfg = _board(monster_damage=monster_damage,
                                           buff_duration=2.0)
                gain = np.zeros((1, 3, 2), np.float32)
                gain[0, 1:, 1] = 2.0
                tables["spell_buff_range"] = XP.asarray(gain)
                value, _legal = _values(spec, tables, cfg)
                buff = float(value[0, 1, 1, 2])
                self.assertAlmostEqual(expected, buff, delta=0.5)
                self.assertGreater(buff, 2.0 + 1.0)  # not flat 0.5/pt

    def test_range_buff_batch_gt_actors_no_broadcast_error(self):
        # Regression w44-heur360: alive is [B,A] and the pairwise team
        # mask is [B,A,A]; AND-ing them unindexed broadcasts [B,A] as
        # [1,B,A] against [B,A,A] and crashes when B != A (pilot
        # training: B=512, A=5). B=1 boards (the tests above) pass
        # spuriously because 1 broadcasts against A=3. Mirror the
        # :408 pattern: alive[:, None, :] is [B,1,A]. B=4 != A=3.
        spec, tables, cfg = _board(monster_damage=18.0, buff_duration=2.0)
        gain = np.zeros((1, 3, 2), np.float32)
        gain[0, 1:, 1] = 2.0
        tables["spell_buff_range"] = XP.asarray(gain)
        batch = 4
        spec_b = {k: XP.asarray(np.repeat(np.asarray(v), batch, axis=0))
                  for k, v in spec.items()}
        tables_b = {k: XP.asarray(np.repeat(np.asarray(v), batch, axis=0))
                    for k, v in tables.items()}
        value, _legal = _values(spec_b, tables_b, cfg)
        # [B, caster, spell+pass, target]: spells=2 -> 3 slots.
        self.assertEqual((batch, 3, 3, 3), value.shape)
        self.assertTrue(np.isfinite(value).all())
        for b in range(batch):
            self.assertAlmostEqual(18.9, float(value[b, 1, 1, 2]), delta=0.5)

    def test_mp_buff_ev_capped_half_hp(self):
        # damage 200 -> turn 300; 0.35 x 300 x 2 = 210, capped at 100.
        spec, tables, cfg = _board(monster_damage=200.0, buff_duration=2.0)
        gain = np.zeros((1, 3, 2), np.float32)
        gain[0, 1:, 1] = 2.0
        tables["spell_buff_mp"] = XP.asarray(gain)
        value, _legal = _values(spec, tables, cfg)
        buff = float(value[0, 1, 1, 2])
        self.assertLessEqual(buff, 0.5 * 200.0 + 0.01)
        self.assertGreater(buff, 90.0)


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class ApValuationTests(unittest.TestCase):
    def test_ap_buff_capped_half_hp(self):
        # Recipient turn EV 300 (200/AP4 x AP6), out_per_ap 50.
        # Gain 4, duration 3: base = 4 x 50 x 3 = 600 -> cap 0.5*hp.
        spec, tables, cfg = _board(monster_damage=200.0, buff_duration=3.0)
        gain = np.zeros((1, 3, 2), np.float32)
        gain[0, 1:, 1] = 4.0
        tables["spell_buff_ap"] = XP.asarray(gain)
        value, _legal = _values(spec, tables, cfg)
        buff = float(value[0, 1, 1, 2])
        kill_line = float(value[0, 1, 0, 0])
        self.assertLessEqual(buff, 0.5 * 200.0 + 0.01)
        self.assertLess(buff, kill_line)
        self.assertGreater(buff, 90.0)


if __name__ == "__main__":
    unittest.main()
