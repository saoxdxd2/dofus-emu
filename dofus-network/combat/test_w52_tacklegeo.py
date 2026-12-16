"""w52 tackle geometry + cast legality pins (live-proven rules).

Sources: w52 serverprobe rounds 3-4 (RESULTS4.md, SERVERCHECKLIST rows
1-2, trials3/trials4) + client preview script.js:157114-18 (tackle
p_keep), :157131-32 (per-tackler rounding), :65889-92 + :65763-86
(spell rings: Manhattan plain/line, |dx| diagonal), :157261-74 (LoS
last-point exemption). Tackle: once-at-origin deterministic loss
floor(pool*(1-p)+0.5) per adjacent tackler on CURRENT pools, MP debit
= MP_loss + achieved steps, silent zero-debit rejection when
MP_loss >= MP (blk4 x13). Casts: Manhattan/diag-|dx| rings, need_los
static+dynamic. MCPT: per-(spell, occupant) per-turn, resets per turn
(R4-7). Boards are scripted corridor/open arenas (unique landings).
"""
from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import (Config, _grid_ctx, _grid_dyn_los_ok,
                                  _grid_legality, initial_state, step,
                                  tackle_dodge_probability,
                                  tackle_expected_loss)


class TackleGeoBoard:
    BASE = 272  # lattice centre (16,16)

    @classmethod
    def _pt(cls, dx, dy):
        ox, oy = ga.cell_point(cls.BASE)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _install(self, mid, walk_offsets, wall_offsets=()):
        flags = np.zeros(ga.NB_CELLS, dtype=np.int32)
        for dx, dy in walk_offsets:
            flags[self._pt(dx, dy)] = 3          # walkable + sees
        for dx, dy in wall_offsets:
            flags[self._pt(dx, dy)] = 1          # walkable, blocks sight
        arena = ga.build_arena(mid, flags=flags, with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena

    def _board(self, mid, cells, walk_offsets, wall_offsets=(), *,
               sequential=False, block=None, evade=None, mp0=3.0, ap0=12.0,
               spell_ap0=0.0, spell_damage0=0.0, spell_rmin0=1.0,
               spell_rmax0=10.0, teleport_kind0=0.0, push0=0.0,
               mcpt0=0.0, test_los0=0.0, line0=0.0, diag0=0.0,
               casts_per_turn=1):
        arena = self._install(mid, walk_offsets, wall_offsets)
        n = len(cells)
        cfg = Config(allies=1, enemies=n - 1, spells=3, max_rounds=8,
                     max_dist=12, casts_per_turn=casts_per_turn,
                     sequential_casts=sequential)

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for a, s, v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        def slot0(v, default=0.0):
            return col([(0, 0, v)], default=default)

        rmax_vals = [(a, 0, 1.0) for a in range(n)]
        rmax_vals[0] = (0, 0, spell_rmax0)
        tables = {
            "spell_ap": col([(0, 0, spell_ap0)]),
            "spell_rmin": col([(a, 0, 1.0) for a in range(n)]),
            "spell_rmax": col(rmax_vals),
            "spell_damage": slot0(spell_damage0),
            "spell_heal": col(()), "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_teleport_kind": slot0(teleport_kind0),
            "spell_push": slot0(push0),
            "spell_cast_in_line": slot0(line0),
            "spell_cast_in_diagonal": slot0(diag0),
            "spell_test_los": slot0(test_los0),
            "spell_max_cast_turn": col(()),
            "spell_max_cast_target": slot0(mcpt0),
            "spell_max_cast_fight": col(()),
            "spell_initial_cooldown": col(()),
            "spell_global_cooldown": col(()),
            "spell_min_cast_interval": col(()),
        }
        # slot0 rmin override (col above set every actor to 1)
        rmin_arr = np.asarray(tables["spell_rmin"]).copy()
        rmin_arr[0, 0, 0] = spell_rmin0
        tables["spell_rmin"] = XP.asarray(rmin_arr)
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[ap0] + [12.0] * (n - 1)],
                                 dtype=np.float32),
            "mp_max": XP.asarray([[mp0] + [3.0] * (n - 1)],
                                 dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.zeros((1, n)),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([0], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([mid], dtype=np.int32),
        }
        if block is not None:
            spec["tackle_block"] = XP.asarray([block], dtype=np.float32)
        if evade is not None:
            spec["tackle_evade"] = XP.asarray([evade], dtype=np.float32)
        return arena, spec, tables, cfg

    @staticmethod
    def _acts(moves, spells, targets):
        return {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    @staticmethod
    def _cell(state, a):
        return int(np.asarray(state["cell"])[0, a])

    @staticmethod
    def _hp(state, a):
        return float(np.asarray(state["hp"])[0, a])

    @staticmethod
    def _ap(state, a):
        return float(np.asarray(state["ap"])[0, a])

    @staticmethod
    def _mp(state, a):
        return float(np.asarray(state["mp"])[0, a])

    ROW = [(dx, 0) for dx in range(-6, 3)]


class TackleLiveRuleTests(TackleGeoBoard, unittest.TestCase):
    def _pair(self, mid, **kw):
        cells = [self._pt(0, 0), self._pt(1, 0)]
        return (*self._board(mid, cells, self.ROW, **kw), cells)

    def test_formula_blk3_ev0_losses(self):
        # p_keep = (0+2)/(3+2)/2 = 0.2 (script.js:157114-18).
        self.assertAlmostEqual(0.2, float(tackle_dodge_probability(0.0, 3.0)))
        self.assertEqual(2.0, float(tackle_expected_loss(3.0, 0.0, 3.0)))
        self.assertEqual(5.0, float(tackle_expected_loss(6.0, 0.0, 3.0)))
        self.assertEqual(2.0, float(tackle_expected_loss(3.0, 0.0, 3.0)))

    def test_blk3_departure_truncates_and_charges_loss_plus_achieved(self):
        # LIVE cell (trials3 8/8 + trials4 R4-3): MP3/AP6 blk3 ev0 ->
        # MP_loss 2, AP_loss 5, achieved 1 of requested 3, total MP
        # debit 2+1 = 3 (rows 127+129), AP left 1.
        _, spec, tables, cfg, cells = self._pair(
            992101, block=[0.0, 3.0], evade=[0.0, 0.0], ap0=6.0, sequential=True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-1, 0), self._cell(state, 0))
        self.assertEqual(1.0, self._ap(state, 0))
        self.assertEqual(0.0, self._mp(state, 0))

    def test_blk3_ap3_remainder(self):
        # R4-3d (N=1 live): AP3 departure vs blk3 -> AP_loss
        # floor(3*0.8+0.5) = 2, AP left 1, achieved 1.
        _, spec, tables, cfg, cells = self._pair(
            992102, block=[0.0, 3.0], evade=[0.0, 0.0], ap0=3.0, sequential=True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-1, 0), self._cell(state, 0))
        self.assertEqual(1.0, self._ap(state, 0))

    def test_blk4_silent_rejection_zero_debit(self):
        # R4-3a x13 live: blk4 MP3 -> MP_loss floor(3*5/6+0.5)=3 >= MP:
        # whole move silently rejected, no movement, zero debit.
        _, spec, tables, cfg, cells = self._pair(
            992103, block=[0.0, 4.0], evade=[0.0, 0.0], ap0=6.0, sequential=True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))
        self.assertEqual(6.0, self._ap(state, 0))
        self.assertEqual(3.0, self._mp(state, 0))

    def test_tackled_short_walk_preserves_remainder(self):
        # MP6 vs blk1 (p=1/3): MP_loss floor(6*2/3+0.5)=4, AP_loss 4.
        # Snap-to-cast lands 1 step east (manh to target 3->2 == rmax):
        # debit = 4 + achieved 1 = 5, remainder MP 1 preserved.
        walk = [(dx, 0) for dx in range(-2, 5)] + [(0, 1)]
        cells = [self._pt(0, 0), self._pt(0, 1), self._pt(3, 0)]
        _, spec, tables, cfg = self._board(
            992104, cells, walk, block=[0.0, 1.0, 0.0],
            evade=[0.0, 0.0, 0.0], mp0=6.0, ap0=6.0, spell_damage0=10.0,
            spell_rmax0=2.0, spell_rmin0=1.0, sequential=True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([0, 1, 1], [0, 3, 3], [2, 0, 0]),
                     tables, cfg)
        self.assertEqual(self._pt(1, 0), self._cell(state, 0))
        self.assertEqual(190.0, self._hp(state, 2))
        self.assertEqual(1.0, self._mp(state, 0),
                         "unspent remainder after tackled walk vanished")
        self.assertEqual(2.0, self._ap(state, 0))  # 6 - AP_loss 4, cast free

    def test_no_tackle_stats_full_retreat(self):
        # Presence gate: no tackle keys -> legacy full MP3 retreat.
        _, spec, tables, cfg, cells = self._pair(992105)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-3, 0), self._cell(state, 0))

    def test_teleport_exempt(self):
        # Kind-2 mirror past the adjacent tackler: a walk charge
        # (AP_loss 6 at 0/0 AP12) would leave 6 < AP10 cost and fizzle;
        # teleport is exempt and the cast lands.
        _, spec, tables, cfg, cells = self._pair(
            992106, block=[0.0, 0.0], evade=[0.0, 0.0], ap0=12.0,
            spell_ap0=10.0, spell_damage0=10.0, teleport_kind0=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(2, 0), self._cell(state, 0))
        self.assertEqual(190.0, self._hp(state, 1))

    def test_push_exempt(self):
        # Forced displacement never reaches the walk tackle channel:
        # victim adjacent to a blk50 tackler is pushed 2 east with its
        # own AP/MP untouched.
        walk = [(dx, 0) for dx in range(-3, 6)] + [(0, 1)]
        cells = [self._pt(-2, 0), self._pt(0, 0), self._pt(0, 1)]
        _, spec, tables, cfg = self._board(
            992107, cells, walk, block=[0.0, 0.0, 50.0],
            evade=[0.0, 0.0, 0.0], spell_damage0=0.0, push0=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1, 1], [0, 3, 3], [1, 0, 0]),
                     tables, cfg)
        self.assertEqual(self._pt(2, 0), self._cell(state, 1))
        self.assertEqual(12.0, self._ap(state, 1))
        self.assertEqual(3.0, self._mp(state, 1))

    def test_invisible_mover_exempt(self):
        # Invisibility-break walks are exempt (mover-side gate): an
        # invisible mover retreats the full MP3 past a blk3 tackler.
        _, spec, tables, cfg, cells = self._pair(
            992108, block=[0.0, 3.0], evade=[0.0, 0.0], ap0=6.0, sequential=True)
        state0 = initial_state(spec, tables, cfg)
        state0["invis_rounds"] = XP.asarray([[2.0, 0.0]], dtype=np.float32)
        state = step(state0, self._acts([2, 1], [3, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(self._pt(-3, 0), self._cell(state, 0))
        self.assertEqual(6.0, self._ap(state, 0))

    def test_state_gates(self):
        # state_id channel (effect 950): tackler 95/6 cannot tackle,
        # mover 96/6 cannot be tackled (script.js:157103-12).
        cases = [
            ("tackler_cannot_tackle_95", [0.0, 95.0]),
            ("tackler_rooted_6", [0.0, 6.0]),
            ("mover_cannot_be_tackled_96", [96.0, 0.0]),
            ("mover_rooted_6", [6.0, 0.0]),
        ]
        for k, (name, st) in enumerate(cases):
            with self.subTest(name=name):
                _, spec, tables, cfg, cells = self._pair(
                    992110 + k, block=[0.0, 3.0], evade=[0.0, 0.0], ap0=6.0, sequential=True)
                state0 = initial_state(spec, tables, cfg)
                state0["state_id"] = XP.asarray([st], dtype=np.float32)
                state = step(state0, self._acts([2, 1], [3, 3], [1, 0]),
                             tables, cfg)
                self.assertEqual(self._pt(-3, 0), self._cell(state, 0))
                self.assertEqual(6.0, self._ap(state, 0))


class CastRangeTests(TackleGeoBoard, unittest.TestCase):
    def test_diagonal_rmax1_targets_match_client_count(self):
        walk = [(dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)]
        cells = [self._pt(0, 0), self._pt(1, 1)]
        arena, spec, tables, cfg = self._board(
            992120, cells, walk, spell_damage0=10.0, spell_rmin0=1.0,
            spell_rmax0=1.0, diag0=1.0)
        state0 = initial_state(spec, tables, cfg)
        # Independent client enumeration (script.js:65781-86 fn `a`):
        # |dx| == |dy| == ring, ring in [rmin, rmax], walkable cells.
        ox, oy = ga.cell_point(self.BASE)
        want = [c for c in range(ga.NB_CELLS)
                if arena.walkable[c]
                and abs(int(ga.POINTS[c][0]) - ox) == 1
                and abs(int(ga.POINTS[c][1]) - oy) == 1]
        self.assertEqual(4, len(want))
        ctx = _grid_ctx(state0)
        f = {"cast_in_line": XP.zeros((1,)), "cast_in_diagonal": XP.ones((1,)),
             "test_los": XP.zeros((1,))}
        legal = _grid_legality(
            ctx, ctx["arena"], XP.full((1, 560), self.BASE, dtype=np.int32),
            XP.asarray([np.arange(560)]), 1.0, 1.0, f)
        got = [int(c) for c in np.flatnonzero(np.asarray(legal)[0])
               if arena.walkable[c]]
        self.assertEqual(sorted(want), got)

        # Integration: diagonal enemy hit, orth enemy (manh1) fizzles.
        state = step(state0, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(190.0, self._hp(state, 1))
        cells_o = [self._pt(0, 0), self._pt(1, 0)]
        _, spec_o, tables_o, cfg_o = self._board(
            992121, cells_o, walk, spell_damage0=10.0, spell_rmin0=1.0,
            spell_rmax0=1.0, diag0=1.0)
        state_o = step(initial_state(spec_o, tables_o, cfg_o),
                       self._acts([1, 1], [0, 3], [1, 0]), tables_o, cfg_o)
        self.assertEqual(200.0, self._hp(state_o, 1))

    def _detour(self, mid, **kw):
        # Target (2,0): Manhattan 2, walkable BFS 4 via the y=1 detour
        # ((1,0) is a wall gap). Client allows manh<=2; BFS denies it.
        walk = ([(dx, 0) for dx in (-1, 0, 2, 3)]
                + [(dx, 1) for dx in range(-1, 4)])
        cells = [self._pt(0, 0), self._pt(2, 0)]
        return (*self._board(mid, cells, walk, spell_damage0=10.0, **kw),
                cells)

    def test_manhattan_legal_bfs_illegal_cast_lands(self):
        _, spec, tables, cfg, cells = self._detour(
            992122, spell_rmin0=1.0, spell_rmax0=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(190.0, self._hp(state, 1),
                         "Manhattan-2 cast denied by BFS metric")

    def test_manhattan_min_band_rejects_bfs_in_band(self):
        # Reverse direction: rmin3 -- Manhattan 2 < rmin (client
        # rejects) although BFS 4 sits inside the old band.
        _, spec, tables, cfg, cells = self._detour(
            992123, spell_rmin0=3.0, spell_rmax0=6.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(200.0, self._hp(state, 1))

    def test_los_through_wall_rejected(self):
        walk = [(dx, 0) for dx in range(-1, 6)]
        cells = [self._pt(0, 0), self._pt(4, 0)]
        _, spec, tables, cfg = self._board(
            992124, cells, walk, wall_offsets=[(2, 0)],
            spell_damage0=10.0, spell_rmax0=6.0, test_los0=1.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(200.0, self._hp(state, 1),
                         "cast landed through a sees-blocker")
        # Control: same geometry, need_los off -> lands.
        _, spec_c, tables_c, cfg_c = self._board(
            992125, cells, walk, wall_offsets=[(2, 0)],
            spell_damage0=10.0, spell_rmax0=6.0, test_los0=0.0)
        state_c = step(initial_state(spec_c, tables_c, cfg_c),
                       self._acts([1, 1], [0, 3], [1, 0]), tables_c, cfg_c)
        self.assertEqual(190.0, self._hp(state_c, 1))

    def test_dyn_los_last_point_actor_exempt(self):
        # Client :157261-74: any actor on the LAST segment point (= the
        # target cell) never blocks; an intermediate actor does.
        ca, cb = self._pt(0, 0), self._pt(4, 0)
        mid_cell = self._pt(2, 0)
        far = self._pt(0, 3)

        def ok(cells):
            return bool(np.asarray(_grid_dyn_los_ok(
                XP.asarray([ca], dtype=np.int32),
                XP.asarray([cb], dtype=np.int32),
                XP.asarray([cells], dtype=np.int32),
                XP.asarray([[True] * len(cells)]), 0, 2))[0])

        self.assertTrue(ok([ca, cb, cb, far]),
                        "stacked actor on the last point blocked")
        self.assertFalse(ok([ca, mid_cell, cb, far]),
                         "intermediate actor did not block")


class McptTests(TackleGeoBoard, unittest.TestCase):
    def _seq(self, state, tables, cfg, actor=0, spell=0, target=1):
        per = [(1, cfg.spells, 0)] * cfg.n_actors
        per[actor] = (1, spell, target)
        a = self._acts([p[0] for p in per], [p[1] for p in per],
                       [p[2] for p in per])
        return step(state, a, tables, cfg)

    def _seq_pass(self, state, tables, cfg):
        return self._seq(state, tables, cfg, spell=cfg.spells, target=0)

    def test_mcpt_cross_target_free_same_target_reject_reset(self):
        # R4-7 live: per-(spell,target) per-turn key. In env action
        # space a cell-form cast names the occupant slot of the cell
        # (tgt_cell = cell[tgt]), so the occupant keying is pinned by
        # target-slot casts below.
        walk = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        cells = [self._pt(0, 0), self._pt(1, 0), self._pt(0, 1)]
        _, spec, tables, cfg = self._board(
            992130, cells, walk, sequential=True, spell_ap0=2.0,
            spell_damage0=10.0, spell_rmax0=6.0, mcpt0=1.0)
        state = initial_state(spec, tables, cfg)
        state = self._seq(state, tables, cfg, target=1)   # A lands
        self.assertEqual((190.0, 10.0), (self._hp(state, 1), self._ap(state, 0)))
        state = self._seq(state, tables, cfg, target=1)   # A again: rejected
        self.assertEqual((190.0, 10.0), (self._hp(state, 1), self._ap(state, 0)))
        state = self._seq(state, tables, cfg, target=2)   # B free same turn
        self.assertEqual((190.0, 8.0), (self._hp(state, 2), self._ap(state, 0)))
        state = self._seq(state, tables, cfg, target=1)   # A still spent
        self.assertEqual(190.0, self._hp(state, 1))
        # Per-turn reset: pass out the turn and both enemy turns.
        for _ in range(3):
            state = self._seq_pass(state, tables, cfg)
        state = self._seq(state, tables, cfg, target=1)   # A lands again
        self.assertEqual(180.0, self._hp(state, 1))


if __name__ == "__main__":
    unittest.main()
