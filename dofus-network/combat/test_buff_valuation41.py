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


def _pairwise_board(batch, allies, enemies):
    """Pairwise-dist board (zero diagonal, off-diagonal 3), all buff
    branches populated, buff rows shipped ally=False like the adapter."""
    n = allies + enemies
    cfg = Config(allies=allies, enemies=enemies, spells=2, max_rounds=8,
                 max_dist=12, sequential_casts=True)

    def rep(arr):
        return XP.asarray(np.repeat(np.asarray(arr, dtype=np.float32), batch, axis=0))

    d = np.full((1, n, n), 3.0, np.float32)
    for i in range(n):
        d[0, i, i] = 0.0
    spec = {
        "hp": rep(np.full((1, n), 200.0)),
        "max_hp": rep(np.full((1, n), 200.0)),
        "ap_max": rep(np.array([[6.0] * n])),
        "mp_max": rep(np.array([[6.0] * n])),
        "power": rep(np.zeros((1, n))),
        "res": XP.asarray(np.zeros((batch, n, 5), np.float32)),
        "dist": XP.asarray(np.repeat(d, batch, axis=0)),
        "initiative": rep(np.arange(n, dtype=np.float32)[None, :]),
        "alive": XP.asarray(np.ones((batch, n), bool)),
        "first_team": XP.asarray(np.ones(batch, dtype="int32")),
    }

    def rows(player, monster, dtype=np.float32):
        arr = np.zeros((1, n, 2), dtype)
        arr[0, :allies] = player
        arr[0, allies:] = monster
        return XP.asarray(np.repeat(arr, batch, axis=0))

    tables = {
        "spell_ap": rows([3.0, 2.0], [4.0, 2.0]),
        "spell_rmin": rows([1.0, 1.0], [1.0, 1.0]),
        "spell_rmax": rows([6.0, 1.0], [6.0, 1.0]),
        "spell_damage": rows([18.0, 0.0], [18.0, 0.0]),
        "spell_heal": rows([0.0, 5.0], [0.0, 5.0]),
        "spell_element": rows([1, 0], [1, 0], np.int32),
        "spell_ally": rows([False, False], [False, False], bool),
        "spell_duration": rows([0.0, 2.0], [0.0, 2.0]),
        "spell_kill": rows([1.0, 0.0], [1.0, 0.0]),
    }
    resist = np.zeros((batch, n, 2, 5), np.float32)
    resist[:, :, 1, 1] = 20.0
    tables["spell_buff_resist"] = XP.asarray(resist)

    def buff_slot(value):
        arr = np.zeros((batch, n, 2), np.float32)
        arr[:, :, 1] = value
        return XP.asarray(arr)

    tables["spell_buff_ap"] = buff_slot(2.0)
    tables["spell_buff_mp"] = buff_slot(2.0)
    tables["spell_buff_power"] = buff_slot(50.0)
    tables["spell_buff_range"] = buff_slot(2.0)
    tables["spell_shield"] = buff_slot(10.0)
    return spec, tables, cfg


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


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class PairwiseMoveBlockTests(unittest.TestCase):
    def test_heuristic_actions_pairwise_batch_ne_actors(self):
        # Regression w44-heur550: `legacy` is [B] (_dist_legacy) while
        # ally_chosen/pair_gap/delta are [B,A]; bare `~legacy` trailing-
        # aligns as (1,B) and crashes when B != A (pilot: B=512, A=5).
        # :540 indexes legacy[:, None, None] for its [B,N,S] gap; the
        # [B,A] move block needs legacy[:, None]. Both orientations pin.
        from combat.encounter.heuristic import action_values, heuristic_actions

        for batch, allies, enemies in ((4, 2, 3), (5, 1, 3)):
            with self.subTest(batch=batch, actors=allies + enemies):
                n = allies + enemies
                spec, tables, cfg = _pairwise_board(batch, allies, enemies)
                state = initial_state(spec, tables, cfg)
                value, _legal, _acting = action_values(state, tables, cfg)
                acts = heuristic_actions(state, tables, cfg)
                value = np.asarray(value)
                self.assertEqual((batch, n, cfg.spells + 1, n), value.shape)
                self.assertTrue(np.isfinite(value).all())
                for key in ("move", "spell", "target"):
                    self.assertEqual((batch, n), np.asarray(acts[key]).shape)
                spell = np.asarray(acts["spell"])
                self.assertGreaterEqual(int(spell.min()), 0)
                self.assertLessEqual(int(spell.max()), cfg.spells)
                self.assertTrue(set(np.unique(np.asarray(acts["move"])).tolist())
                                <= {0, 1, 2, 4})


if __name__ == "__main__":
    unittest.main()
