"""Living Aura marks (Bellaphone) in the encounter env.

Traced semantics (see the AURA_* block in env.py; client
script.js): a LIVING_AURA mark anchored to its source
(87856-91), same-team overlap subtraction (149341-74), payload
ring s[1+zoneSize+stride*b] (87699-702), once per victim per
source-turn (85986-99). Builder emission of spell_aura_* tables
(w49-auraemission: live_adapter/game-graph pricing) is pinned in
test_live_adapter_mech.AuraEmissionTests; these boards hand-build
equivalent columns. Legacy boards without them create no aura
state and play bit-identical.

Main board: slot0 team0 = aura source (0,0), slot1 team0 = ally
(0,3), slot2 team1 = enemy (5,0) -> (3,0), slot3 team1 far.
Spawn spell (slot0): kind1, radius 4, stride 5, blocks 2. Ring
vectors (builder-faithful: damage positions in the damage vector,
the shield position in the heal vector): block0 p=1+4+5*0=5 ->
50 damage; block1 p=1+4+5*1=10 -> 70 shield/heal. Adjacent cells
carry decoy values (51 at p6, 71 at p11) so an off-by-one ring
index fails loudly. Power/resist are 0 unless a test says so, so
the enemy pays exactly 50 and the ally gains exactly 70 per fire.
"""

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import (Config, _dest_raw_from_abs,
                                  initial_state, step)

CFG = Config(allies=2, enemies=2, spells=3, max_rounds=16, max_dist=12,
             casts_per_turn=4, dest_cell=True)
PASS = CFG.spells
RING_R = 13


def _install(mid):
    arena = ga.build_arena(mid, flags=np.full(ga.NB_CELLS, 3, np.int32),
                           with_los=True)
    ga._CACHE[(arena.map_id, True)] = arena
    ga._CACHE[(arena.map_id, False)] = arena
    return arena, mid


def _pt(base, dx, dy):
    ox, oy = ga.cell_point(base)
    return ga.POINT_OF[(ox + dx, oy + dy)]


def _raw(actor_cell, abs_cell):
    return int(np.asarray(_dest_raw_from_abs(
        XP.asarray(actor_cell, dtype=np.int32),
        XP.asarray(abs_cell, dtype=np.int32))))


def board(cells, aid, *, hp=(1000.0, 50.0, 1000.0, 1000.0), res2=0.0,
          with_aura=True, grid=True, radius0=4.0, radius1=4.0,
          duration0=-1.0, blocks0=2.0, blocks1=2.0):
    n = len(cells)
    cfg = CFG

    def col(values=(), dtype=np.float32, default=0.0):
        arr = np.full((1, n, 3), default, dtype)
        for (a, s), v in values:
            arr[0, a, s] = v
        return XP.asarray(arr)

    all_slots = [(a, s) for a in range(n) for s in (0, 1, 2)]
    tables = {
        "spell_ap": col([(k, 12.0) for k in all_slots]),
        "spell_rmin": col([(k, 0.0) for k in all_slots]),
        "spell_rmax": col([(k, 10.0) for k in all_slots]),
        "spell_damage": col(()), "spell_heal": col(()),
        "spell_element": col((), np.int32),
        "spell_ally": col((), bool),
    }
    # Spawn rows are ally-gated (self/ally cast); push-out slot1 of
    # actor0 is hostile.
    ally = np.zeros((1, n, 3), dtype=bool)
    ally[0, 0, 0] = True
    ally[0, 1, 0] = True
    tables["spell_ally"] = XP.asarray(ally)
    if with_aura:
        for key in ("spell_aura_kind", "spell_aura_radius",
                    "spell_aura_delta", "spell_aura_elem",
                    "spell_aura_spell", "spell_aura_duration",
                    "spell_aura_stride", "spell_aura_blocks"):
            tables[key] = col(())
        tables["spell_aura_ring_dmg"] = XP.zeros((1, n, 3, RING_R))
        tables["spell_aura_ring_heal"] = XP.zeros((1, n, 3, RING_R))

        def setc(key, a, s, v):
            arr = np.asarray(tables[key]).copy()
            arr[0, a, s] = v
            tables[key] = XP.asarray(arr)

        def setring(vec, a, s, idx, v):
            arr = np.asarray(tables[vec]).copy()
            arr[0, a, s, idx] = v
            tables[vec] = XP.asarray(arr)

        # Actor0 slot0: spawn. Actor1 slot0: spawn (overlap board).
        setc("spell_aura_kind", 0, 0, 1.0)
        setc("spell_aura_radius", 0, 0, radius0)
        setc("spell_aura_duration", 0, 0, duration0)
        setc("spell_aura_stride", 0, 0, 5.0)
        setc("spell_aura_blocks", 0, 0, blocks0)
        setc("spell_aura_kind", 1, 0, 1.0)
        setc("spell_aura_radius", 1, 0, radius1)
        setc("spell_aura_duration", 1, 0, -1.0)
        setc("spell_aura_stride", 1, 0, 5.0)
        setc("spell_aura_blocks", 1, 0, blocks1)
        # Actor0 slot1: push-out (kind 7).
        setc("spell_aura_kind", 0, 1, 7.0)
        # Ring payloads: actor0 p5=50 (p6 decoy 51), heal p10=70
        # (p11 decoy 71). Actor1 (overlap board, radius 3, blocks 1)
        # p=1+3=4 -> 99, so an overlap leak is visible.
        setring("spell_aura_ring_dmg", 0, 0, 4, 50.0)
        setring("spell_aura_ring_dmg", 0, 0, 5, 50.0)
        setring("spell_aura_ring_dmg", 0, 0, 6, 51.0)
        setring("spell_aura_ring_heal", 0, 0, 10, 70.0)
        setring("spell_aura_ring_heal", 0, 0, 11, 71.0)
        setring("spell_aura_ring_dmg", 1, 0, 4, 99.0)
        setring("spell_aura_ring_dmg", 1, 0, 5, 50.0)
    res = np.zeros((1, n, 5), dtype=np.float32)
    res[0, 2, :] = res2
    spec = {
        "hp": XP.asarray([[float(h) for h in hp]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0] * n], dtype="float32"),
        "ap_max": XP.asarray([[12.0] * n], dtype="float32"),
        "mp_max": XP.asarray([[12.0] * n], dtype="float32"),
        "power": XP.zeros((1, n)),
        "res": XP.asarray(res),
        "dist": XP.asarray([[3.0] * n]),
        "initiative": XP.zeros((1, n)),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([0], dtype=np.int32),
    }
    if grid:
        spec["cell"] = XP.asarray([list(cells)], dtype=np.int32)
        spec["arena_id"] = XP.asarray([aid], dtype=np.int32)
    return spec, tables, cfg


def acts(spells, targets, st=None, dests=None):
    moves = [1] * len(spells)
    if dests is None:
        dests = [272] * len(spells)
    return {"move": XP.asarray([moves], dtype=np.int32),
            "spell": XP.asarray([list(spells)], dtype=np.int32),
            "target": XP.asarray([list(targets)], dtype=np.int32),
            "dest": XP.asarray([list(dests)], dtype=np.int32)}


def passes(st, n=4, dest_map=None):
    dests = [272] * n
    moves = [1] * n
    if dest_map:
        cells = np.asarray(st["cell"])[0]
        for a, abs_cell in dest_map.items():
            dests[a] = _raw(int(cells[a]), abs_cell)
            moves[a] = 0
    return {"move": XP.asarray([moves], dtype=np.int32),
            "spell": XP.asarray([[PASS] * n], dtype=np.int32),
            "target": XP.asarray([[0] * n], dtype=np.int32),
            "dest": XP.asarray([dests], dtype=np.int32)}


def row(st, key):
    return np.asarray(st[key])[0].tolist()


def main_board(mid, **kw):
    base = 210
    cells = [_pt(base, 0, 0), _pt(base, 0, 3), _pt(base, 5, 0),
             _pt(base, 6, 4)]
    _, aid = _install(mid)
    spec, tables, cfg = board(cells, aid, **kw)
    return base, cells, spec, tables, cfg


class SpawnAndTriggerTests(unittest.TestCase):
    def test_cast_places_mark_and_entry_pays_ring_payload(self):
        base, cells, spec, tables, cfg = main_board(999951)
        st = initial_state(spec, tables, cfg)
        self.assertIn("aura_active", st)
        # s1: actor0 spawns (target ally1); the ally standing inside
        # is paid the block-1 heal payload at spawn, enemies are out.
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        self.assertEqual(row(st, "aura_active"),
                         [True, False, False, False])
        self.assertEqual(row(st, "aura_radius"), [4.0, 0.0, 0.0, 0.0])
        self.assertEqual(row(st, "aura_anchor")[0], cells[0])
        self.assertEqual(row(st, "hp"), [1000.0, 120.0, 1000.0, 1000.0])

    def test_entry_turnstart_and_once_per_source_turn_cadence(self):
        base, cells, spec, tables, cfg = main_board(999952)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        # s2: enemy dest-enters at (3,0) inside radius 4: block0
        # p=5 pays exactly 50. Flip into team0 clears the source row
        # and the ally turn-start sweep pays another 70.
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg)
        self.assertEqual(_pt(base, 3, 0), int(np.asarray(st["cell"])[0, 2]))
        self.assertEqual(row(st, "hp"), [1000.0, 190.0, 950.0, 1000.0])
        self.assertFalse(bool(np.asarray(st["aura_triggered"])[0, 0, 2]))
        self.assertTrue(bool(np.asarray(st["aura_triggered"])[0, 0, 1]))
        # s3: team0 pass -- the cleared row lets the inside enemy be
        # paid once more (new source-turn window), ally already set.
        st = step(st, passes(st), tables, cfg)
        self.assertEqual(row(st, "hp"), [1000.0, 190.0, 900.0, 1000.0])
        # s4: enemy re-lands inside the aura at (2,0) -- same
        # source-turn window, no double trigger.
        st = step(st, passes(st, dest_map={2: _pt(base, 2, 0)}),
                  tables, cfg)
        self.assertEqual(row(st, "hp")[2], 900.0)
        self.assertEqual(row(st, "hp")[1], 260.0)  # ally turn-start heal
        # s5: next source-turn window pays the enemy once again.
        st = step(st, passes(st), tables, cfg)
        self.assertEqual(row(st, "hp")[2], 850.0)

    def test_resist_prices_the_ring_payload(self):
        base, cells, spec, tables, cfg = main_board(999953, res2=50.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg)
        # floor(50 * (100-50)/100) = 25.
        self.assertEqual(row(st, "hp")[2], 975.0)


class OverlapSubtractionTests(unittest.TestCase):
    def test_same_team_overlap_cells_are_in_neither_aura(self):
        base = 210
        cells = [_pt(base, 0, 0), _pt(base, 4, 0), _pt(base, 6, 4),
                 _pt(base, 6, 6)]
        _, aid = _install(999954)
        spec, tables, cfg = board(cells, aid, hp=(1000.0,) * 4,
                                  radius0=3.0, radius1=3.0, blocks0=1.0,
                                  blocks1=1.0)
        st = initial_state(spec, tables, cfg)
        # Both allies spawn radius-3 auras in one team step.
        st = step(st, acts([0, 0, PASS, PASS], [1, 0, 0, 0]), tables, cfg)
        self.assertEqual(row(st, "aura_active")[:2], [True, True])
        # Enemy enters the overlap cell (2,0): inside both raw
        # diamonds, subtracted from both (149341-74) -- pays 0.
        st = step(st, passes(st, dest_map={2: _pt(base, 2, 0)}),
                  tables, cfg)
        self.assertEqual(row(st, "hp")[2], 1000.0)
        st = step(st, passes(st), tables, cfg)
        self.assertEqual(row(st, "hp")[2], 1000.0)
        # (0,3) is inside actor0's aura only: its p=1+3+5*0=4 entry
        # pays exactly 50 (actor1's distinct 99 never leaks).
        st = step(st, passes(st, dest_map={2: _pt(base, 0, 3)}),
                  tables, cfg)
        self.assertEqual(row(st, "hp")[2], 950.0)


class ExpiryAndPushOutTests(unittest.TestCase):
    def test_finite_duration_expires_on_source_boundary(self):
        base, cells, spec, tables, cfg = main_board(999955,
                                                    duration0=2.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        # One source-acted boundary spent at the spawn step's close.
        self.assertEqual(row(st, "aura_rounds")[0], 1.0)
        self.assertTrue(row(st, "aura_active")[0])
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg)
        self.assertEqual(row(st, "hp")[2], 950.0)
        # The last round is spent at the next source close (ending
        # boundary, before the incoming turn-start sweep), so no
        # further pay lands and the mark is gone for good.
        st = step(st, passes(st), tables, cfg)
        self.assertEqual(row(st, "hp")[2], 950.0)
        self.assertFalse(row(st, "aura_active")[0])
        st = step(st, passes(st), tables, cfg)
        st = step(st, passes(st), tables, cfg)
        self.assertEqual(row(st, "hp")[2], 950.0)

    def test_push_out_slides_victim_past_the_edge(self):
        base = 210
        cells = [_pt(base, 0, 0), _pt(base, 0, 3), _pt(base, 3, 0),
                 _pt(base, 6, 4)]
        _, aid = _install(999956)
        spec, tables, cfg = board(cells, aid, hp=(1000.0,) * 4)
        st = initial_state(spec, tables, cfg)
        # Spawn sweep pays the inside enemy once (50).
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        self.assertEqual(row(st, "hp")[2], 950.0)
        st = step(st, passes(st), tables, cfg)  # enemy turn, passes
        # Wrath-like push-out (slot1): slide = radius-dist+1 =
        # 4-3+1 = 2 cells to (5,0), no extra aura pay (client
        # 3073 doesDamage=false).
        st = step(st, acts([1, PASS, PASS, PASS], [2, 0, 0, 0]),
                  tables, cfg)
        self.assertEqual(_pt(base, 5, 0), int(np.asarray(st["cell"])[0, 2]))
        self.assertEqual(row(st, "hp")[2], 950.0)


class LegacyGateTests(unittest.TestCase):
    def test_no_aura_tables_no_state_bit_identical_entry(self):
        base, cells, spec, tables, cfg = main_board(999957,
                                                    with_aura=False)
        st = initial_state(spec, tables, cfg)
        self.assertNotIn("aura_active", st)
        st = step(st, passes(st), tables, cfg)  # team-0 step passes
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg)  # team-1 enemy dest-enters
        self.assertNotIn("aura_active", st)
        self.assertEqual(_pt(base, 3, 0), int(np.asarray(st["cell"])[0, 2]))
        self.assertEqual(row(st, "hp"), [1000.0, 50.0, 1000.0, 1000.0])

    def test_cfg_gate_off_creates_no_state(self):
        base, cells, spec, tables, cfg = main_board(999958)
        cfg_off = replace(cfg, aura=False)
        st = initial_state(spec, tables, cfg_off)
        self.assertNotIn("aura_active", st)
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg_off)
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg_off)
        self.assertNotIn("aura_active", st)
        self.assertEqual(row(st, "hp"), [1000.0, 50.0, 1000.0, 1000.0])

    def test_pairwise_board_creates_no_state(self):
        spec, tables, cfg = board([0] * 4, -1, grid=False)
        st = initial_state(spec, tables, cfg)
        self.assertNotIn("aura_active", st)


class TwinParityTests(unittest.TestCase):
    def test_sequential_and_team_agree_through_entry(self):
        base, cells, spec, tables, cfg = main_board(999959)
        # Team twin: spawn / entry / pass steps.
        team_states = []
        st = initial_state(spec, tables, cfg)
        st = step(st, acts([0, PASS, PASS, PASS], [1, 0, 0, 0]),
                  tables, cfg)
        team_states.append(st)
        st = step(st, passes(st, dest_map={2: _pt(base, 3, 0)}),
                  tables, cfg)
        team_states.append(st)
        st = step(st, passes(st), tables, cfg)
        team_states.append(st)
        # Sequential twin: one micro-step per actor turn segment.
        cfg_s = replace(cfg, sequential_casts=True)
        ss = initial_state(spec, tables, cfg_s)
        script = [
            (acts([0, PASS, PASS, PASS], [1, 0, 0, 0]), 1),   # spawn
            (acts([PASS] * 4, [0] * 4), 1),                   # ally pass -> flip
            (passes(ss, dest_map={2: _pt(base, 3, 0)}), 0),   # enemy entry
            (acts([PASS] * 4, [0] * 4), 0),                   # enemy pass
            (acts([PASS] * 4, [0] * 4), 2),                   # far enemy -> flip
            (acts([PASS] * 4, [0] * 4), 0),                   # source pass
            (acts([PASS] * 4, [0] * 4), 3),                   # ally pass -> flip
        ]
        check_at = {1: 0, 4: 1, 6: 2}
        for k, (act, _dest) in enumerate(script):
            ss = step(ss, act, tables, cfg_s)
            if k in check_at:
                ref = team_states[check_at[k]]
                for key in ("hp", "cell", "alive", "aura_active",
                            "aura_radius", "aura_rounds",
                            "aura_triggered"):
                    np.testing.assert_array_equal(
                        np.asarray(ref[key]), np.asarray(ss[key]),
                        err_msg=f"step {k} key {key}")
        # Non-vacuity: the shared numbers are the aura numbers.
        self.assertEqual(row(ss, "hp"), [1000.0, 190.0, 900.0, 1000.0])


if __name__ == "__main__":
    unittest.main()
