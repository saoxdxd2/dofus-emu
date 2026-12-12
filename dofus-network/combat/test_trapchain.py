"""Trap-chain mechanics (w49-trapchain): in-slide first-mark stop,
bomb chain detonation + combo, multi-mark coexistence per cell,
swap-onto no-trigger / throw-onto trigger (both twins).

Client evidence: /home/sao/kaggle-out/trapchain/REPORT.md
(script.js lines cited inline). Boards are synthetic grid specs on
open-field arenas (test_env_mechanics ZoneEnvTests pattern);
flags=3 cells are combat-walkable ((3&5)==1)."""
from __future__ import annotations

import unittest

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step


class TrapChainEnvTests(unittest.TestCase):

    def _install(self, mid, flags=None):
        from combat.encounter import grid_arenas as ga
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                               with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        from combat.encounter import grid_arenas as ga
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, allies=1, sequential=False,
               first_team=0, dest_cell=False):
        n = len(cells)
        cfg = Config(allies=allies, enemies=n - allies, spells=3,
                     max_rounds=8, max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential, dest_cell=dest_cell)

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for (a, s), v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        all_slots = [(a, s) for a in range(n) for s in (0, 1, 2)]
        tables = {
            "spell_ap": col([(k, 12.0) for k in all_slots]),
            "spell_rmin": col([(k, 1.0) for k in all_slots]),
            "spell_rmax": col([(k, 10.0) for k in all_slots]),
            "spell_damage": col(()), "spell_heal": col(()),
            "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_push": col(()), "spell_swap": col(()),
            "spell_carry": col(()), "spell_throw": col(()),
            "spell_zone_kind": col(()), "spell_zone_radius": col(()),
            "spell_zone_damage": col(()), "spell_zone_spell": col(()),
            "spell_zone_endturn": col(()), "spell_zone_duration": col(()),
            "spell_zone_elem": col(()),
        }
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
            "mp_max": XP.asarray([[3.0] * n], dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.zeros((1, n)),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([first_team], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([aid], dtype=np.int32),
        }
        return spec, tables, cfg

    @staticmethod
    def _set(tables, key, actor, slot, value):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    def _zone_spell(self, tables, actor=0, slot=0, *, kind, radius=0.0,
                    dmg=0.0, spell=0.0, endturn=0.0, dur=0.0, elem=0.0):
        for key, val in (("spell_zone_kind", kind),
                         ("spell_zone_radius", radius),
                         ("spell_zone_damage", dmg),
                         ("spell_zone_spell", spell),
                         ("spell_zone_endturn", endturn),
                         ("spell_zone_duration", dur),
                         ("spell_zone_elem", elem)):
            self._set(tables, key, actor, slot, val)

    @staticmethod
    def _acts(moves, spells, targets):
        return {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    @staticmethod
    def _seed_zone(state, cell, *, kind, owner, slot=0, dmg=0.0, elem=0,
                   spell=0, endturn=0, rounds=-1, combo=0):
        """Write one mark into placement `slot` of `cell` (slot 0 =
        legacy primary arrays, 1..3 = zone_stack_*)."""
        st = dict(state)
        if slot == 0:
            keys = (("zone_kind_cell", kind), ("zone_owner", owner),
                    ("zone_dmg", dmg), ("zone_elem", elem),
                    ("zone_spell", spell), ("zone_endturn_cell", endturn),
                    ("zone_rounds", rounds), ("zone_combo", combo))
            idx = (0, cell)
        else:
            keys = (("zone_stack_kind", kind), ("zone_stack_owner", owner),
                    ("zone_stack_dmg", dmg), ("zone_stack_elem", elem),
                    ("zone_stack_spell", spell),
                    ("zone_stack_endturn", endturn),
                    ("zone_stack_rounds", rounds),
                    ("zone_stack_combo", combo))
            idx = (0, cell, slot - 1)
        for key, val in keys:
            arr = np.asarray(st[key]).copy()
            arr[idx] = val
            st[key] = XP.asarray(arr)
        return st

    @staticmethod
    def _kind_at(state, cell, slot=0):
        if slot == 0:
            return int(np.asarray(state["zone_kind_cell"])[0, cell])
        return int(np.asarray(state["zone_stack_kind"])[0, cell, slot - 1])

    @staticmethod
    def _zone_at(state, key, cell, slot=0):
        if slot == 0:
            return np.asarray(state[key])[0, cell]
        skey = key.replace("zone_", "zone_stack_").replace(
            "_cell", "").replace("zone_stack_endturn_cell",
                                  "zone_stack_endturn")
        return np.asarray(state[skey])[0, cell, slot - 1]

    @staticmethod
    def _hp(state, a):
        return float(np.asarray(state["hp"])[0, a])

    @staticmethod
    def _cell(state, a):
        return int(np.asarray(state["cell"])[0, a])

    # -- (1) in-slide first-mark stop ------------------------------------

    def test_slide_stops_at_first_mark_midpath_and_zeroes_force(self):
        # Push 5 east: trap at (2,0) is the first mark; a second
        # trap further along must not fire. Force is consumed at
        # the mark (no 50 collision even though (4,0) is blocked).
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 4, 0)] = 0
        arena, aid = self._install(999930, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        first = self._pt(base, 2, 0)
        second = self._pt(base, 3, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, first, kind=1, owner=0, dmg=30.0)
        state = self._seed_zone(state, second, kind=1, owner=0, dmg=99.0)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(first, self._cell(state, 1),
                         "slide stops ON the first mark cell")
        self.assertAlmostEqual(170.0, self._hp(state, 1),
                               "trap 30 only; no collision at mark")
        self.assertEqual(0, self._kind_at(state, first))
        self.assertEqual(1, self._kind_at(state, second),
                         "marks past the stop do not fire")

    def test_pull_breaks_on_mark_cell(self):
        # Pull (push<0) shares _grid_slide reversed: victim pulled
        # west toward the caster stops on the trap at (1,0).
        base = 210
        arena, aid = self._install(999931)
        cells = [self._pt(base, 0, 0), self._pt(base, 3, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, -5.0)
        mark = self._pt(base, 1, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, mark, kind=1, owner=0, dmg=25.0)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(mark, self._cell(state, 1))
        self.assertAlmostEqual(175.0, self._hp(state, 1),
                               "pull trap pays, no caster collision")

    def test_slide_passes_through_glyph_without_stopping(self):
        # Glyphs never entry-trigger/stop (getMarksCell TRAP/BOMB
        # only, :88495): slide crosses (2,0) glyph, stops at the
        # unwalkable (4,0) with legacy collision 50, glyph intact.
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 4, 0)] = 0
        arena, aid = self._install(999932, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        glyph = self._pt(base, 2, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, glyph, kind=2, owner=0, dmg=20.0,
                                 endturn=1, rounds=5)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(self._pt(base, 3, 0), self._cell(state, 1))
        self.assertAlmostEqual(150.0, self._hp(state, 1),
                               "collision 50 only; glyph never fires on entry")
        self.assertEqual(2, self._kind_at(state, glyph))
        self.assertEqual(5, int(self._zone_at(state, "zone_rounds", glyph)))

    # -- (3) multi-mark coexistence, FIFO ---------------------------------

    def test_spawn_fifo_slots_by_casts(self):
        # Trap, then bomb, then glyph spawned onto the same cell
        # (ally dummy holds the cell; casts land hostile on the
        # enemy slot2 with the S5 dest naming the dummy's cell):
        # slots record placement order [1,3,2]; nothing fires on
        # the ally dummy.
        from combat.encounter.env import _dest_raw_from_abs
        base = 210
        arena, aid = self._install(999933)
        # Slot order = team order (allies=2): slot0 caster,
        # slot1 ally dummy holding the spot cell, slot2 enemy.
        cells = [self._pt(base, 0, 0), self._pt(base, 3, 0),
                 self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid, allies=2,
                                        dest_cell=True)
        spot = cells[1]
        state = initial_state(spec, tables, cfg)
        spawns = [
            dict(kind=1.0, dmg=30.0, spell=555.0),
            dict(kind=3.0, dmg=10.0, spell=2825.0),
            dict(kind=2.0, dmg=20.0, spell=444.0, endturn=1.0, dur=5.0),
        ]

        def acts(moves, spells, targets, dests):
            a = self._acts(moves, spells, targets)
            a["dest"] = XP.asarray([dests], dtype=np.int32)
            return a

        for kw in spawns:
            self._zone_spell(tables, kind=kw["kind"], dmg=kw["dmg"],
                             spell=kw["spell"],
                             endturn=kw.get("endturn", 0.0),
                             dur=kw.get("dur", 0.0))
            raw = int(np.asarray(_dest_raw_from_abs(
                XP.asarray([self._cell(state, 0)], dtype=np.int32),
                XP.asarray([spot], dtype=np.int32)))[0])
            self.assertGreaterEqual(raw, 0, "spot not dest-representable")
            state = step(state, acts([1, 1, 1], [0, 3, 3], [2, 0, 0],
                                     [raw, 0, 0]), tables, cfg)
            state = step(state, acts([1, 1, 1], [3, 3, 3], [0, 0, 0],
                                     [0, 0, 0]), tables, cfg)
        self.assertEqual([1, 3, 2],
                         [self._kind_at(state, spot, s) for s in range(3)],
                         "placement order (FIFO) = slot order")
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        self.assertEqual(5, int(self._zone_at(state, "zone_rounds", spot,
                                              slot=2)))

    def test_multi_mark_cell_entry_fires_trap_and_bomb_glyph_waits(self):
        # Seeded pile [trap, bomb, glyph(402)] on (3,0): slide
        # entry fires trap (30) + bomb chain (X10 + west5 + east5
        # = 20, combo 0); glyph stays armed (402 tick semantics).
        base = 210
        arena, aid = self._install(999934)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        spot = self._pt(base, 3, 0)
        west = self._pt(base, 1, 0)
        east = self._pt(base, 5, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, west, kind=3, owner=0, spell=2825,
                                 dmg=5.0)
        state = self._seed_zone(state, east, kind=3, owner=0, spell=2825,
                                 dmg=5.0)
        state = self._seed_zone(state, spot, kind=1, owner=0, dmg=30.0,
                                 slot=0)
        state = self._seed_zone(state, spot, kind=3, owner=0, spell=2825,
                                 dmg=10.0, slot=1)
        state = self._seed_zone(state, spot, kind=2, owner=0, dmg=20.0,
                                 endturn=1, rounds=5, slot=2)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(spot, self._cell(state, 1))
        self.assertAlmostEqual(150.0, self._hp(state, 1),
                               "trap 30 + bomb chain 20; glyph no entry fire")
        self.assertEqual(0, self._kind_at(state, spot, 0))
        self.assertEqual(0, self._kind_at(state, spot, 1))
        self.assertEqual(2, self._kind_at(state, spot, 2),
                         "glyph coexists and survives entry")
        self.assertEqual(5, int(self._zone_at(state, "zone_rounds", spot,
                                              slot=2)))

    # -- amendment: spawn first-free (hole fill), never overwrite ---------

    def _dest_acts(self, moves, spells, targets, dests):
        a = self._acts(moves, spells, targets)
        a["dest"] = XP.asarray([dests], dtype=np.int32)
        return a

    def _spawn_via_dest(self, state, tables, cfg, spot):
        # Hostile zone cast on the enemy (slot1) with the S5 dest
        # naming the empty spot (FIFO-test pattern), then a pass
        # step back to team 0.
        from combat.encounter.env import _dest_raw_from_abs
        raw = int(np.asarray(_dest_raw_from_abs(
            XP.asarray([self._cell(state, 0)], dtype=np.int32),
            XP.asarray([spot], dtype=np.int32)))[0])
        self.assertGreaterEqual(raw, 0, "spot not dest-representable")
        state = step(state, self._dest_acts([1, 1], [0, 3], [1, 0],
                                            [raw, 0]), tables, cfg)
        state = step(state, self._dest_acts([1, 1], [3, 3], [0, 0],
                                            [0, 0]), tables, cfg)
        return state

    def _hole_scenario(self, mid, sequential, seed_kw):
        # Empty spot (3,0) carries only the slot-1 seed (slot 0 is a
        # consumed-empty hole); a trap spawns onto it, then the
        # caster pushes the enemy east onto the spot.
        base = 210
        arena, aid = self._install(mid)
        spot = self._pt(base, 3, 0)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid, sequential=sequential,
                                        dest_cell=True)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, spot, slot=1, **seed_kw)
        self._zone_spell(tables, kind=1.0, dmg=30.0, spell=555.0)
        state = self._spawn_via_dest(state, tables, cfg, spot)
        snap = {"kinds": [self._kind_at(state, spot, s) for s in range(4)],
                "hp1": self._hp(state, 1),
                "slot1_dmg": float(self._zone_at(state, "zone_dmg", spot,
                                                 slot=1)),
                "slot1_spell": int(self._zone_at(state, "zone_spell", spot,
                                                 slot=1)),
                "slot1_rounds": int(self._zone_at(state, "zone_rounds",
                                                  spot, slot=1))}
        self._set(tables, "spell_push", 0, 1, 5.0)
        state = step(state, self._dest_acts([1, 1], [1, 3], [1, 0],
                                            [0, 0]), tables, cfg)
        return state, spot, snap

    def test_spawn_fills_consumed_hole_glyph_intact_both_fire_on_entry(self):
        # Reviewer probe: glyph in slot1 + slot0 consumed-empty,
        # spawned trap must land slot0 (kinds [1,2,0,0]), not
        # overwrite the glyph at the occupancy count. Push entry
        # then fires the trap (30) and the 401 glyph tick (20) at
        # the turn flip, glyph rounds 5->4. Both twins.
        seed = dict(kind=2, owner=0, dmg=20.0, spell=444, endturn=0,
                    rounds=5)
        for sequential, mid in ((False, 999948), (True, 999949)):
            with self.subTest(sequential=sequential):
                state, spot, snap = self._hole_scenario(mid, sequential,
                                                        seed)
                self.assertEqual([1, 2, 0, 0], snap["kinds"],
                                 "trap fills the slot-0 hole")
                self.assertAlmostEqual(200.0, snap["hp1"])
                self.assertAlmostEqual(20.0, snap["slot1_dmg"])
                self.assertEqual(444, snap["slot1_spell"],
                                 "glyph fields intact")
                self.assertEqual(5, snap["slot1_rounds"])
                self.assertEqual(spot, self._cell(state, 1))
                self.assertAlmostEqual(150.0, self._hp(state, 1),
                                       "trap 30 on entry + glyph 20 tick")
                self.assertEqual([0, 2, 0, 0],
                                 [self._kind_at(state, spot, s)
                                  for s in range(4)])
                self.assertEqual(4, int(self._zone_at(
                    state, "zone_rounds", spot, slot=1)))

    def test_spawn_fills_consumed_hole_trap_pair_both_fire_on_entry(self):
        # Same hole with a trap in slot1: spawn -> kinds [1,1,0,0];
        # entry fires both traps in slot order (30 + 40), both
        # consumed. Both twins.
        seed = dict(kind=1, owner=0, dmg=40.0, spell=999)
        for sequential, mid in ((False, 999950), (True, 999951)):
            with self.subTest(sequential=sequential):
                state, spot, snap = self._hole_scenario(mid, sequential,
                                                        seed)
                self.assertEqual([1, 1, 0, 0], snap["kinds"])
                self.assertAlmostEqual(200.0, snap["hp1"])
                self.assertAlmostEqual(40.0, snap["slot1_dmg"])
                self.assertEqual(999, snap["slot1_spell"],
                                 "older trap not overwritten")
                self.assertEqual(spot, self._cell(state, 1))
                self.assertAlmostEqual(130.0, self._hp(state, 1),
                                       "both traps fire on entry")
                self.assertEqual([0, 0, 0, 0],
                                 [self._kind_at(state, spot, s)
                                  for s in range(4)])

    def test_spawn_cover_hole_fires_only_newly_spawned_slot(self):
        # Enemy standing on the holed cell (older trap dmg99 in
        # slot1, slot0 empty): the spawned trap (25) fills slot0
        # and spawn-cover fires ONLY that slot; the older trap
        # stays armed untouched. Both twins.
        for sequential, mid in ((False, 999952), (True, 999953)):
            with self.subTest(sequential=sequential):
                base = 210
                arena, aid = self._install(mid)
                spot = self._pt(base, 2, 0)
                cells = [self._pt(base, 0, 0), spot]
                spec, tables, cfg = self._board(
                    cells, aid, sequential=sequential)
                state = initial_state(spec, tables, cfg)
                state = self._seed_zone(state, spot, kind=1, owner=0,
                                        dmg=99.0, spell=999, slot=1)
                self._zone_spell(tables, kind=1.0, dmg=25.0, spell=555.0)
                state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                             tables, cfg)
                self.assertAlmostEqual(175.0, self._hp(state, 1),
                                       "only the new slot-0 trap fires")
                self.assertEqual([0, 1, 0, 0],
                                 [self._kind_at(state, spot, s)
                                  for s in range(4)])
                self.assertAlmostEqual(99.0, float(self._zone_at(
                    state, "zone_dmg", spot, slot=1)),
                    "older trap survives spawn-cover")

    def test_spawn_full_cell_dropped_newest_no_spawn_cover_fire(self):
        # All 4 slots occupied under a standing enemy: the 5th
        # spawn is dropped (newest) and spawn-cover fires nothing
        # (sentinel only_slot), every seeded field unchanged.
        # Both twins. (Glyph is 402 so no boundary tick lands in
        # the spawn step.)
        seeds = [dict(kind=1, owner=0, dmg=30.0, spell=111, slot=0),
                 dict(kind=2, owner=0, dmg=20.0, spell=444, endturn=1,
                      rounds=5, slot=1),
                 dict(kind=3, owner=0, dmg=10.0, spell=2825, slot=2),
                 dict(kind=1, owner=0, dmg=40.0, spell=222, slot=3)]
        for sequential, mid in ((False, 999954), (True, 999955)):
            with self.subTest(sequential=sequential):
                base = 210
                arena, aid = self._install(mid)
                spot = self._pt(base, 2, 0)
                cells = [self._pt(base, 0, 0), spot]
                spec, tables, cfg = self._board(
                    cells, aid, sequential=sequential)
                state = initial_state(spec, tables, cfg)
                for kw in seeds:
                    state = self._seed_zone(state, spot, **kw)
                self._zone_spell(tables, kind=1.0, dmg=99.0, spell=777.0)
                state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                             tables, cfg)
                self.assertAlmostEqual(200.0, self._hp(state, 1),
                                       "dropped spawn fires nothing")
                self.assertEqual([1, 2, 3, 1],
                                 [self._kind_at(state, spot, s)
                                  for s in range(4)])
                self.assertEqual([30.0, 20.0, 10.0, 40.0],
                                 [float(self._zone_at(
                                     state, "zone_dmg", spot, slot=s))
                                  for s in range(4)],
                                 "newest dropped; survivors unchanged")
                self.assertEqual([111, 444, 2825, 222],
                                 [int(self._zone_at(
                                     state, "zone_spell", spot, slot=s))
                                  for s in range(4)])

    # -- (2) bombs ---------------------------------------------------------

    def test_activate_bomb_chain_proximity_transitive_other_summoner_out(self):
        # A(2,0)-B(4,0)-C(6,0) Manhattan-2 links (C only via B);
        # D owned by slot2 at Manhattan 2 from A stays out.
        # Combo sum = 10+20+5 = 35 -> x1.35 post-truncation.
        base = 210
        arena, aid = self._install(999935)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0),
                 self._pt(base, 8, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._zone_spell(tables, kind=3.0, dmg=0.0, spell=0.0)
        a, b, c = (self._pt(base, 2, 0), self._pt(base, 4, 0),
                   self._pt(base, 6, 0))
        d = self._pt(base, 2, 2)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, a, kind=3, owner=0, spell=2825,
                                 dmg=10.0, combo=10)
        state = self._seed_zone(state, b, kind=3, owner=0, spell=2825,
                                 dmg=20.0, combo=20)
        state = self._seed_zone(state, c, kind=3, owner=0, spell=2829,
                                 dmg=40.0, combo=5)
        state = self._seed_zone(state, d, kind=3, owner=2, spell=2825,
                                 dmg=999.0, combo=999)
        state = step(state, self._acts([1, 1, 1], [0, 3, 3], [1, 0, 0]),
                     tables, cfg)
        self.assertAlmostEqual(200.0 - 70.0 * 1.35, self._hp(state, 1),
                               "(10+20+40) * (1+35/100) post-truncation")
        for cell in (a, b, c):
            self.assertEqual(0, self._kind_at(state, cell),
                             "chain marks consumed")
        self.assertEqual(3, self._kind_at(state, d),
                         "different-summoner bomb not linked")

    def test_bomb_wall_walk_diagonal_ray_and_blocker(self):
        # A(2,2) -ray(row)-> M(4,2) [unwalkable cell, matching mark
        # keeps the ray alive] -ray-> B(6,2) -ray(col)-> C(6,5);
        # D(9,2) is cut off by the unwalkable, markless (7,2).
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 4, 2)] = 0
        flags[self._pt(base, 7, 2)] = 0
        arena, aid = self._install(999936, flags)
        cells = [self._pt(base, 0, 2), self._pt(base, 2, 2)]
        spec, tables, cfg = self._board(cells, aid)
        self._zone_spell(tables, kind=3.0)
        a = self._pt(base, 2, 2)
        m = self._pt(base, 4, 2)
        b = self._pt(base, 6, 2)
        c = self._pt(base, 6, 5)
        d = self._pt(base, 9, 2)
        state = initial_state(spec, tables, cfg)
        for cell, dmg in ((a, 10.0), (m, 7.0), (b, 20.0), (c, 30.0),
                          (d, 500.0)):
            state = self._seed_zone(state, cell, kind=3, owner=0,
                                     spell=2825, dmg=dmg)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertAlmostEqual(200.0 - 67.0, self._hp(state, 1),
                               "A+M+B+C payloads via wall-walk rays")
        for cell in (a, m, b, c):
            self.assertEqual(0, self._kind_at(state, cell))
        self.assertEqual(3, self._kind_at(state, d),
                         "ray stops at the blocked cell")

    def test_stepped_wall_bomb_detonates_chain_on_slide_entry(self):
        # Stepped mark (2,0): SE ray finds (4,0), NW ray finds
        # (0,0) -> wall bomb = SE bomb; chain proximity pulls all
        # three; combo filtered to the mark generic (3112): 30.
        base = 210
        arena, aid = self._install(999937)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        w0, w1, w2 = (self._pt(base, 0, 0), self._pt(base, 2, 0),
                      self._pt(base, 4, 0))
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, w0, kind=3, owner=0, spell=2825,
                                 dmg=1.0, combo=0)
        state = self._seed_zone(state, w1, kind=3, owner=0, spell=2825,
                                 dmg=10.0, combo=10)
        state = self._seed_zone(state, w2, kind=3, owner=0, spell=2825,
                                 dmg=20.0, combo=20)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(w1, self._cell(state, 1),
                         "slide stops on the stepped bomb mark")
        self.assertAlmostEqual(200.0 - 31.0 * 1.30, self._hp(state, 1),
                               places=4,
                               msg="(1+10+20) * (1+30/100); no collision")
        for cell in (w0, w1, w2):
            self.assertEqual(0, self._kind_at(state, cell))

    def test_bomb_without_wall_pair_neither_stops_nor_fires(self):
        # Lone bomb mark: wall does not exist (no pair), so the
        # slide crosses it and only the unwalkable stop collides.
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 4, 0)] = 0
        arena, aid = self._install(999938, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        bomb = self._pt(base, 2, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, bomb, kind=3, owner=0, spell=2825,
                                 dmg=50.0)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(self._pt(base, 3, 0), self._cell(state, 1))
        self.assertAlmostEqual(150.0, self._hp(state, 1),
                               "collision 50 only")
        self.assertEqual(3, self._kind_at(state, bomb))

    def test_bomb_statics_persist_no_fuse(self):
        base = 210
        arena, aid = self._install(999939)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid)
        bomb = self._pt(base, 5, 5)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, bomb, kind=3, owner=0, spell=2829,
                                 dmg=15.0)
        for _ in range(3):
            state = step(state, self._acts([1, 1], [3, 3], [0, 0]),
                         tables, cfg)
        self.assertEqual(3, self._kind_at(state, bomb))
        self.assertEqual(-1, int(self._zone_at(state, "zone_rounds", bomb)),
                         "bomb rounds sentinel: no tick spends it")

    def test_walk_landing_on_bomb_does_not_detonate_u2(self):
        # Voluntary walk semantics unchanged (U2): landing on a
        # wall-valid bomb mark by walking does not detonate it
        # (bombs are displacement-triggered); traps still fire
        # on walk landing (legacy pinned behaviour).
        base = 210
        arena, aid = self._install(999940)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid)
        land = self._pt(base, 1, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, land, kind=3, owner=0, spell=2825,
                                 dmg=50.0, slot=0)
        state = self._seed_zone(state, self._pt(base, 3, 0), kind=3,
                                 owner=0, spell=2825, dmg=5.0)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]),
                     tables, cfg)
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]),
                     tables, cfg)
        self.assertEqual(land, self._cell(state, 1))
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        self.assertEqual(3, self._kind_at(state, land))

    # -- amendment: swap no-trigger, throw trigger ------------------------

    def _swap_board(self, mid, sequential=False):
        base = 210
        arena, aid = self._install(mid)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid,
                                        sequential=sequential)
        self._set(tables, "spell_swap", 0, 0, 1.0)
        state = initial_state(spec, tables, cfg)
        # Trap owned by the TARGET's team on the target's cell: a
        # swap puts the caster (enemy of owner) onto it.
        state = self._seed_zone(state, cells[1], kind=1, owner=1,
                                 dmg=30.0)
        return base, cells, spec, tables, cfg, state

    def test_swap_onto_trap_does_not_fire_team_twin(self):
        base, cells, spec, tables, cfg, state = self._swap_board(999941)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 0), "swap happened")
        self.assertEqual(cells[0], self._cell(state, 1))
        self.assertAlmostEqual(200.0, self._hp(state, 0),
                               "swap landing never triggers marks")
        self.assertEqual(1, self._kind_at(state, cells[1]),
                         "trap survives the swap")

    def test_swap_onto_trap_does_not_fire_seq_twin(self):
        base, cells, spec, tables, cfg, state = self._swap_board(
            999942, sequential=True)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 0))
        self.assertAlmostEqual(200.0, self._hp(state, 0))
        self.assertEqual(1, self._kind_at(state, cells[1]))

    def _throw_board(self, mid, sequential=False):
        base = 210
        arena, aid = self._install(mid)
        cells = [self._pt(base, 0, 0), self._pt(base, 0, 0)]
        spec, tables, cfg = self._board(cells, aid,
                                        sequential=sequential)
        self._set(tables, "spell_throw", 0, 0, 1.0)
        self._set(tables, "spell_rmin", 0, 0, 0.0)
        state = initial_state(spec, tables, cfg)
        cb = np.asarray(state["carried_by"]).copy()
        cb[0, 1] = 0
        state = dict(state)
        state["carried_by"] = XP.asarray(cb)
        state = self._seed_zone(state, cells[0], kind=1, owner=0,
                                 dmg=30.0)
        return cells, tables, cfg, state

    def test_throw_onto_trap_fires_team_twin(self):
        cells, tables, cfg, state = self._throw_board(999943)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertAlmostEqual(170.0, self._hp(state, 1),
                               "throw landing triggers the trap")
        self.assertEqual(0, self._kind_at(state, cells[0]))
        self.assertEqual(-1, int(np.asarray(state["carried_by"])[0, 1]))

    def test_throw_onto_trap_fires_seq_twin(self):
        cells, tables, cfg, state = self._throw_board(
            999944, sequential=True)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        self.assertAlmostEqual(170.0, self._hp(state, 1))
        self.assertEqual(0, self._kind_at(state, cells[0]))

    # -- legacy + twin parity ----------------------------------------------

    def test_legacy_no_bomb_kinds_scenario_unchanged(self):
        # Trap walk-in (30 once, consumed) + 401 glyph tick (20,
        # rounds 5->4): hand-computed pre-trapchain values.
        base = 210
        arena, aid = self._install(999945)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid)
        land = self._pt(base, 1, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, land, kind=1, owner=0, dmg=30.0)
        state = self._seed_zone(state, cells[1], kind=2, owner=0,
                                 dmg=20.0, rounds=5)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]),
                     tables, cfg)
        # Flip into enemy turn: glyph ticks once (trap untouched).
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]),
                     tables, cfg)
        self.assertEqual(land, self._cell(state, 1))
        self.assertAlmostEqual(150.0, self._hp(state, 1),
                               "walk-in trap 30 on top of glyph 20")
        self.assertEqual(0, self._kind_at(state, land))
        self.assertEqual(4, int(self._zone_at(state, "zone_rounds",
                                              cells[1])))

    def _wall_slide_scenario(self, mid, sequential):
        base = 210
        arena, aid = self._install(mid)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid,
                                        sequential=sequential)
        self._set(tables, "spell_push", 0, 0, 5.0)
        w0, w1, w2 = (self._pt(base, 0, 0), self._pt(base, 2, 0),
                      self._pt(base, 4, 0))
        state = initial_state(spec, tables, cfg)
        for cell, dmg, combo in ((w0, 1.0, 0), (w1, 10.0, 10),
                                 (w2, 20.0, 20)):
            state = self._seed_zone(state, cell, kind=3, owner=0,
                                     spell=2825, dmg=dmg, combo=combo)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]),
                     tables, cfg)
        return (self._hp(state, 1), self._cell(state, 1),
                tuple(self._kind_at(state, c) for c in (w0, w1, w2)))

    def test_twin_parity_slide_mark_chain(self):
        team = self._wall_slide_scenario(999946, sequential=False)
        seq = self._wall_slide_scenario(999947, sequential=True)
        self.assertEqual(team, seq,
                         "slide->bomb-mark->chain identical across twins")
        self.assertAlmostEqual(200.0 - 31.0 * 1.30, team[0], places=4)


if __name__ == "__main__":
    unittest.main()
