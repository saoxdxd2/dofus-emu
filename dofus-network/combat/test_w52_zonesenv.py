"""Env-side zone rasterisation for codes 8-16 + zone_min_size (w52).

Expected cell sets below are computed by small point-space
transcriptions of the client's `getSpellEffectZone` shape fns
(script.js:65763-65858, table :65897-65991, withoutCenter min
adjustment :66001) written directly in this file -- never by
calling env helpers. Boards are open-field synthetic arenas
(test_zoneshape pattern): slot0 caster, slot1 enemy target =
spawn centre, glyph kind 2 marks land in `zone_kind_cell`.
"""
from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step


# -- client shape fns, transcribed (point sets, centre cx/cy) -----------

def _cells_of(points):
    return {ga.POINT_OF[p] for p in points if p in ga.POINT_OF}


def _n(cx, cy, i, n):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for a in range(i or 1, n + 1):
        for r in range(a):
            s = a - r
            out.update({(cx + r, cy - s), (cx + s, cy + r),
                        (cx - r, cy + s), (cx - s, cy - r)})
    return out


def _o(cx, cy, i, n):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for a in range(i or 1, n + 1):
        out.update({(cx - a, cy), (cx + a, cy), (cx, cy - a), (cx, cy + a)})
    return out


def _a(cx, cy, i, n):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for a in range(i or 1, n + 1):
        out.update({(cx - a, cy - a), (cx - a, cy + a),
                    (cx + a, cy - a), (cx + a, cy + a)})
    return out


def _r(cx, cy, i, n):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for a in range(i or 1, n + 1):
        out.update({(cx - a, cy), (cx + a, cy), (cx, cy - a), (cx, cy + a),
                    (cx - a, cy - a), (cx - a, cy + a),
                    (cx + a, cy - a), (cx + a, cy + a)})
    return out


def _s(cx, cy, i, n):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for a in range(i or 1, n + 1):
        out.update({(cx - a, cy), (cx + a, cy), (cx, cy - a), (cx, cy + a),
                    (cx - a, cy - a), (cx - a, cy + a),
                    (cx + a, cy - a), (cx + a, cy + a)})
        for r in range(1, a):
            out.update({(cx + a, cy + r), (cx + a, cy - r),
                        (cx - a, cy + r), (cx - a, cy - r),
                        (cx + r, cy + a), (cx - r, cy + a),
                        (cx + r, cy - a), (cx - r, cy - a)})
    return out


def _d(cx, cy, i, n):
    # `W` fn `d`: orth + side points per ring, no corners, no centre.
    out = set()
    for a in range(i or 1, n + 1):
        out.update({(cx - a, cy), (cx + a, cy), (cx, cy - a), (cx, cy + a)})
        for r in range(1, a):
            out.update({(cx + a, cy + r), (cx + a, cy - r),
                        (cx - a, cy + r), (cx - a, cy - r),
                        (cx + r, cy + a), (cx - r, cy + a),
                        (cx + r, cy - a), (cx - r, cy - a)})
    return out


def _c(cx, cy, i, n, dx, dy):
    out = set()
    for s in range(i, n + 1):
        bx, by = cx + s * dx, cy + s * dy
        out.add((bx, by))
        for d in range(1, s + 1):
            out.add((bx + d * dy, by - d * dx))
            out.add((bx - d * dy, by + d * dx))
    return out


def _l(cx, cy, i, n, dx, dy):
    out = set()
    if i == 0:
        out.add((cx, cy))
    for s in range(i or 1, n + 1):
        bx, by = cx - s * dx, cy - s * dy
        out.add((bx + s * dy, by - s * dx))
        out.add((bx - s * dy, by + s * dx))
    return out


def _m(cx, cy, i, n, dx, dy, mw, w):
    out = set()
    for l in range(mw, w + 1):
        for d in range(i, n + 1):
            out.add((cx + dy * l + dx * d, cy - dx * l + dy * d))
            out.add((cx - dy * l + dx * d, cy + dx * l + dy * d))
    return out


def _sign(v):
    return (v > 0) - (v < 0)


class ZonesEnvTests(unittest.TestCase):
    """Glyph spawns on shaped cells; expected sets from the client
    transcriptions above (dir = per-axis sign of centre - caster)."""

    def _install(self, mid, flags=None):
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=flags, with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, shape_table=True, new_tables=True,
               sequential=False):
        n = len(cells)
        cfg = Config(allies=1, enemies=n - 1, spells=3, max_rounds=8,
                     max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential)

        def col():
            return XP.asarray(np.zeros((1, n, 3), dtype=np.float32))

        def colv(v):
            return XP.asarray(np.full((1, n, 3), v, dtype=np.float32))

        tables = {
            "spell_ap": colv(12.0), "spell_rmin": colv(1.0),
            "spell_rmax": colv(10.0),
            "spell_damage": col(), "spell_heal": col(),
            "spell_element": XP.asarray(np.zeros((1, n, 3), np.int32)),
            "spell_ally": XP.asarray(np.zeros((1, n, 3), bool)),
            "spell_push": col(), "spell_swap": col(),
            "spell_zone_kind": col(), "spell_zone_radius": col(),
            "spell_zone_damage": col(), "spell_zone_spell": col(),
            "spell_zone_endturn": col(), "spell_zone_duration": col(),
            "spell_zone_elem": col(),
        }
        if shape_table:
            tables["spell_zone_shape"] = col()
        if new_tables:
            for key in ("spell_zone_min_size", "spell_zone_width",
                        "spell_zone_min_width", "spell_zone_los"):
                tables[key] = col()
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
            "mp_max": XP.asarray([[3.0] * n], dtype=np.float32),
            "power": XP.zeros((1, n)), "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.zeros((1, n)),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([0], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([aid], dtype=np.int32),
        }
        return spec, tables, cfg

    @staticmethod
    def _set(tables, key, actor, slot, value):
        if key not in tables:
            return
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    def _zone_spell(self, tables, *, kind, radius=0.0, shape=None,
                    min_size=0.0, width=0.0, min_width=0.0, los=0.0,
                    dmg=20.0, spell=444.0, endturn=1.0, dur=2.0, elem=0.0):
        for key, val in (("spell_zone_kind", kind),
                         ("spell_zone_radius", radius),
                         ("spell_zone_damage", dmg),
                         ("spell_zone_spell", spell),
                         ("spell_zone_endturn", endturn),
                         ("spell_zone_duration", dur),
                         ("spell_zone_elem", elem),
                         ("spell_zone_min_size", min_size),
                         ("spell_zone_width", width),
                         ("spell_zone_min_width", min_width),
                         ("spell_zone_los", los)):
            self._set(tables, key, 0, 0, val)
        if shape is not None:
            self._set(tables, "spell_zone_shape", 0, 0, shape)

    @staticmethod
    def _acts(n, spells, targets):
        return {"move": XP.asarray([[1] * n], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    def _spawned(self, state):
        kinds = np.asarray(state["zone_kind_cell"])[0]
        return {int(c) for c in np.flatnonzero(kinds == 2)}

    def _glyph(self, mid, enemy_off, *, shape, radius, base=210,
               min_size=0.0, width=0.0, min_width=0.0, los=0.0,
               shape_table=True, new_tables=True, flags=None):
        _, aid = self._install(mid, flags=flags)
        cells = [self._pt(base, 0, 0), self._pt(base, *enemy_off)]
        spec, tables, cfg = self._board(cells, aid,
                                        shape_table=shape_table,
                                        new_tables=new_tables)
        self._zone_spell(tables, kind=2.0, radius=radius, shape=shape,
                         min_size=min_size, width=width,
                         min_width=min_width, los=los)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(2, [0, 3], [1, 0]), tables, cfg)
        return state, base, enemy_off

    def _expect_pts(self, state, caster_off_point, centre_xy, points):
        want = _cells_of(points)
        got = self._spawned(state)
        self.assertEqual(want, got)
        return got

    def _centre_dir(self, base, cen_off):
        ox, oy = ga.cell_point(base)
        cx, cy = ox + cen_off[0], oy + cen_off[1]
        return (cx, cy), (_sign(cx - ox), _sign(cy - oy))

    # -- codes 8-16 -------------------------------------------------------

    def test_o_ring_only_no_centre_size2(self):
        state, base, cen = self._glyph(999981, (2, 0), shape=8.0,
                                       radius=2.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _n(cx, cy, 2, 2))
        self.assertEqual(8, len(got))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_q_orth_no_centre_min0(self):
        state, base, cen = self._glyph(999982, (2, 0), shape=9.0,
                                       radius=2.0, min_size=0.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _o(cx, cy, 1, 2))
        self.assertEqual(8, len(got))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_q_orth_band_min2_size3(self):
        state, base, cen = self._glyph(999983, (2, 0), shape=9.0,
                                       radius=3.0, min_size=2.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        self._expect_pts(state, None, (cx, cy), _o(cx, cy, 2, 3))

    def test_hash_diag_no_centre(self):
        state, base, cen = self._glyph(999984, (2, 0), shape=10.0,
                                       radius=2.0, min_size=0.0, base=272)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _a(cx, cy, 1, 2))
        self.assertEqual(8, len(got))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_star_centre_and_rings(self):
        state, base, cen = self._glyph(999985, (2, 0), shape=11.0,
                                       radius=2.0, min_size=0.0, base=272)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _r(cx, cy, 0, 2))
        self.assertEqual(17, len(got))
        self.assertIn(self._pt(base, *cen), got)

    def test_star_min1_no_centre(self):
        state, base, cen = self._glyph(999986, (2, 0), shape=11.0,
                                       radius=2.0, min_size=1.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _r(cx, cy, 1, 2))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_v_cone_east(self):
        state, base, cen = self._glyph(999987, (2, 0), shape=12.0,
                                       radius=2.0, min_size=0.0, base=272)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _c(cx, cy, 0, 2, dx, dy))
        self.assertEqual(9, len(got))  # steps 0..2 carry 1+3+5 points
        for cell in got:
            x, y = ga.cell_point(cell)
            self.assertGreaterEqual(x - cx, 0)

    def test_v_cone_diagonal(self):
        state, base, cen = self._glyph(999988, (2, 2), shape=12.0,
                                       radius=2.0, min_size=0.0)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        self._expect_pts(state, None, (cx, cy), _c(cx, cy, 0, 2, dx, dy))

    def test_w_chebyshev_no_centre(self):
        state, base, cen = self._glyph(999989, (2, 0), shape=13.0,
                                       radius=1.0, min_size=0.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _d(cx, cy, 0, 1))
        self.assertEqual(4, len(got))  # orth points only, no corners
        self.assertNotIn(self._pt(base, *cen), got)

    def test_w_chebyshev_band_min2(self):
        state, base, cen = self._glyph(999990, (2, 0), shape=13.0,
                                       radius=2.0, min_size=2.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        self._expect_pts(state, None, (cx, cy), _d(cx, cy, 2, 2))

    def test_u_behind_pair_east(self):
        state, base, cen = self._glyph(999991, (2, 0), shape=14.0,
                                       radius=2.0, min_size=0.0, base=272)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _l(cx, cy, 0, 2, dx, dy))
        self.assertEqual(5, len(got))
        for cell in got:
            x, y = ga.cell_point(cell)
            self.assertLessEqual(x - cx, 0)

    def test_u_behind_pair_diagonal(self):
        state, base, cen = self._glyph(999992, (2, 2), shape=14.0,
                                       radius=1.0, min_size=0.0)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _l(cx, cy, 0, 1, dx, dy))
        self.assertEqual(3, len(got))

    def test_i_rings_size_to_39_capped_by_arena(self):
        # Centre (2,22) (cell 548): lattice points exist at Manhattan
        # 39 from it, none beyond the 39 cap inside the arena.
        base = ga.POINT_OF[(0, 20)]
        state, base, cen = self._glyph(999993, (2, 2), shape=15.0,
                                       radius=2.0, base=base)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _n(cx, cy, 2, 39))
        manh = [abs(ga.cell_point(c)[0] - cx) + abs(ga.cell_point(c)[1] - cy)
                for c in got]
        self.assertEqual(39, max(manh))
        self.assertGreaterEqual(min(manh), 2)
        self.assertNotIn(self._pt(base, *cen), got)

    def test_r_rect_east_width1(self):
        state, base, cen = self._glyph(999994, (2, 0), shape=16.0,
                                       radius=2.0, width=1.0,
                                       min_size=0.0, min_width=0.0)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _m(cx, cy, 0, 2, dx, dy, 0, 1))
        self.assertEqual(9, len(got))

    def test_r_rect_band_min_size_min_width(self):
        state, base, cen = self._glyph(999995, (2, 0), shape=16.0,
                                       radius=2.0, width=1.0,
                                       min_size=1.0, min_width=1.0)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _m(cx, cy, 1, 2, dx, dy, 1, 1))
        self.assertEqual(4, len(got))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_r_rect_diagonal_parity(self):
        # Diagonal dir: (1,0) relative is off the (dir, perp) lattice.
        state, base, cen = self._glyph(999996, (2, 2), shape=16.0,
                                       radius=1.0, width=1.0,
                                       min_size=0.0, min_width=0.0)
        (cx, cy), (dx, dy) = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy),
                               _m(cx, cy, 0, 1, dx, dy, 0, 1))
        self.assertEqual(6, len(got))
        self.assertNotIn(ga.POINT_OF[(cx + 1, cy)], got)

    def test_r_los_static_wall_blocks_beyond(self):
        base = 210
        cen = (2, 0)
        blocked = self._pt(base, cen[0] + 2, cen[1])
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[blocked] = 1  # walkable, does not see through
        state, base, cen = self._glyph(999997, cen, shape=16.0, radius=3.0,
                                       width=0.0, min_size=0.0, los=1.0,
                                       flags=flags)
        got = self._spawned(state)
        want = {self._pt(base, cen[0], cen[1]),
                self._pt(base, cen[0] + 1, cen[1])}
        self.assertEqual(want, got)

    def test_r_los_actor_on_segment_blocks_beyond(self):
        _, aid = self._install(999998)
        base = 210
        cen = (2, 0)
        cells = [self._pt(base, 0, 0), self._pt(base, *cen),
                 self._pt(base, cen[0] + 2, cen[1])]
        spec, tables, cfg = self._board(cells, aid)
        self._zone_spell(tables, kind=2.0, radius=3.0, shape=16.0,
                         width=0.0, min_size=0.0, los=1.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(3, [0, 3, 3], [1, 0, 0]), tables, cfg)
        got = self._spawned(state)
        want = {self._pt(base, cen[0], cen[1]),
                self._pt(base, cen[0] + 1, cen[1]),
                self._pt(base, cen[0] + 2, cen[1])}
        self.assertEqual(want, got)

    # -- zone_min_size on codes 1-7 ----------------------------------------

    def test_c_ring_band_min2_size3(self):
        state, base, cen = self._glyph(999999, (2, 0), shape=1.0,
                                       radius=3.0, min_size=2.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _n(cx, cy, 2, 3))
        self.assertEqual(20, len(got))
        self.assertNotIn(self._pt(base, *cen), got)

    def test_x_band_min1_no_centre(self):
        state, base, cen = self._glyph(999980, (2, 0), shape=2.0,
                                       radius=2.0, min_size=1.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        self._expect_pts(state, None, (cx, cy), _o(cx, cy, 1, 2))

    def test_g_band_min1_no_centre(self):
        state, base, cen = self._glyph(999979, (2, 0), shape=4.0,
                                       radius=1.0, min_size=1.0)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _s(cx, cy, 1, 1))
        self.assertNotIn(self._pt(base, *cen), got)

    # -- legacy boards: no new columns, raster unchanged -------------------

    def test_legacy_no_new_tables_circle_disc(self):
        state, base, cen = self._glyph(999978, (2, 0), shape=1.0,
                                       radius=2.0, new_tables=False)
        (cx, cy), _ = self._centre_dir(base, cen)
        got = self._expect_pts(state, None, (cx, cy), _n(cx, cy, 0, 2))
        self.assertEqual(13, len(got))

    def test_legacy_no_shape_table_diamond(self):
        state, base, cen = self._glyph(999977, (2, 0), shape=None,
                                       radius=2.0, shape_table=False,
                                       new_tables=False)
        got = self._spawned(state)
        want = {self._pt(base, cen[0] + dx, cen[1] + dy)
                for dx in range(-2, 3) for dy in range(-2, 3)
                if abs(dx) + abs(dy) <= 2}
        self.assertEqual(want, got)

    def test_legacy_code7_no_new_tables(self):
        state, base, cen = self._glyph(999976, (2, 0), shape=7.0,
                                       radius=1.0, new_tables=False)
        got = self._spawned(state)
        want = {self._pt(base, cen[0] + dx, cen[1] + dy)
                for dx, dy in ((0, 0), (0, 1), (0, -1))}
        self.assertEqual(want, got)


if __name__ == "__main__":
    unittest.main()
