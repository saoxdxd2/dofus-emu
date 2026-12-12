"""Zone shape decode beyond the diamond (w49-zoneshape).

Shape source trace: `spell_zone_kind` carries only trap-vs-glyph
(1/2, mechanics.ZONE_KIND_BY_EFFECT) and `spell_zone_radius` only the
first zone-string integer -- the zone LETTER was dropped at build
time, so the env rasterized every spawn as an arena-BFS diamond.
The letter rides effects' `zone` field (`X`, `C2`, `P`, `G`, ... in
data/game_graph/spells.jsonl; e.g. Tricky Trap spell 65 zone `X`,
Paralysing Trap 69 zone `C2`, Lethal Trap 80 zone `P`), and the
client's EFFECT_SHAPES fns (beautified script.js `getSpellEffectZone`)
give each letter's geometry. `mechanics.zone_shape_of` now decodes
letter -> code (`spell_zone_shape`, mech-gated like the zone triple);
the env rasterizes codes 1..7 geometrically and keeps code 0/absent
on the legacy BFS diamond bit for bit. Both step twins share the
single `_zone_cast_apply`/`_zone_shape_mask` implementation.
"""
from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step
from combat.encounter.mechanics import (telezone_columns_for_effects,
                                        zone_shape_of)


class ZoneShapeDecodeTests(unittest.TestCase):
    def test_zone_shape_of_letters(self):
        for zone, want in (("C3,0,0", 1.0), ("C2", 1.0), ("O1", 1.0),
                           ("X", 2.0), ("X1,1", 2.0), ("+63", 3.0),
                           ("G2", 4.0), ("G", 4.0), ("P", 5.0),
                           ("L2", 6.0), ("/2", 6.0), ("T1", 7.0),
                           ("-1", 7.0), ("", 0.0), (";345", 0.0),
                           ("D60", 0.0), ("Q1", 0.0), ("l0,63", 0.0)):
            self.assertEqual(want, zone_shape_of({"zone": zone}), zone)
        self.assertEqual(2.0, zone_shape_of({"rawZone": "X1"}))

    def test_telezone_columns_carry_shape_last_row_wins(self):
        got = telezone_columns_for_effects(
            [{"effectId": 400, "diceNum": 4156, "dice_side": 1,
              "duration": 0, "zone": "X"}])
        self.assertEqual((1.0, 1.0, 2.0),
                         (got["zone_kind"], got["zone_radius"],
                          got["zone_shape"]))
        got = telezone_columns_for_effects(
            [{"effect_id": 401, "dice_num": 294, "dice_side": 1,
              "duration": 3, "zone": "C3,0,0"}])
        self.assertEqual((2.0, 3.0, 1.0),
                         (got["zone_kind"], got["zone_radius"],
                          got["zone_shape"]))
        got = telezone_columns_for_effects(
            [{"effect_id": 402, "dice_num": 349, "dice_side": 1,
              "duration": -1, "zone": "P"}])
        self.assertEqual(5.0, got["zone_shape"])
        # No zone row: shape stays the legacy 0.
        got = telezone_columns_for_effects(
            [{"effectId": 92, "diceNum": 10, "dice_side": 10}])
        self.assertEqual(0.0, got["zone_shape"])


class ZoneShapeRasterTests(unittest.TestCase):
    """Glyph/trap spawns on shaped cells (open-field synthetic arenas,
    ZoneEnvTests pattern): slot0 caster at base, slot1 enemy target =
    spawn centre. Shape codes mirror mechanics.ZONE_SHAPE_BY_LETTER."""

    def _install(self, mid):
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=flags, with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, shape_table=True, sequential=False):
        n = len(cells)
        cfg = Config(allies=1, enemies=n - 1, spells=3, max_rounds=8,
                     max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential)

        def col():
            return XP.asarray(np.zeros((1, n, 3), dtype=np.float32))

        def colv(v):
            arr = np.full((1, n, 3), v, dtype=np.float32)
            return XP.asarray(arr)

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
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    def _zone_spell(self, tables, *, kind, radius=0.0, shape=None,
                    dmg=0.0, spell=0.0, endturn=0.0, dur=0.0, elem=0.0):
        for key, val in (("spell_zone_kind", kind),
                         ("spell_zone_radius", radius),
                         ("spell_zone_damage", dmg),
                         ("spell_zone_spell", spell),
                         ("spell_zone_endturn", endturn),
                         ("spell_zone_duration", dur),
                         ("spell_zone_elem", elem)):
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

    def _glyph(self, mid, enemy_off, *, shape, radius, shape_table=True,
               sequential=False):
        _, aid = self._install(mid)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, *enemy_off)]
        spec, tables, cfg = self._board(cells, aid,
                                        shape_table=shape_table,
                                        sequential=sequential)
        self._zone_spell(tables, kind=2.0, radius=radius, shape=shape,
                         dmg=20.0, spell=444.0, endturn=1.0, dur=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(2, [0, 3], [1, 0]), tables, cfg)
        return state, base, enemy_off

    def _expect(self, state, base, centre_off, rel_cells):
        want = {self._pt(base, centre_off[0] + dx, centre_off[1] + dy)
                for dx, dy in rel_cells}
        self.assertEqual(want, self._spawned(state))

    # -- raster sets per shape ------------------------------------------------

    def test_cross1_is_centre_plus_four_orth_neighbours(self):
        state, base, cen = self._glyph(999961, (2, 0), shape=2.0,
                                       radius=1.0)
        self._expect(state, base, cen,
                     [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])

    def test_circle2_is_manhattan_disc(self):
        state, base, cen = self._glyph(999962, (2, 0), shape=1.0,
                                       radius=2.0)
        self._expect(state, base, cen,
                     [(dx, dy) for dx in range(-2, 3)
                      for dy in range(-2, 3) if abs(dx) + abs(dy) <= 2])

    def test_square1_is_chebyshev_block(self):
        state, base, cen = self._glyph(999963, (2, 0), shape=4.0,
                                       radius=1.0)
        self._expect(state, base, cen,
                     [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])

    def test_diag_cross1_is_four_diagonal_neighbours(self):
        state, base, cen = self._glyph(999964, (2, 0), shape=3.0,
                                       radius=1.0)
        self._expect(state, base, cen,
                     [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])

    def test_point_is_centre_only(self):
        state, base, cen = self._glyph(999965, (2, 0), shape=5.0,
                                       radius=0.0)
        self._expect(state, base, cen, [(0, 0)])

    def test_line_forward_east_r2(self):
        state, base, cen = self._glyph(999966, (2, 0), shape=6.0,
                                       radius=2.0)
        self._expect(state, base, cen, [(0, 0), (1, 0), (2, 0)])

    def test_line_forward_north_r2(self):
        state, base, cen = self._glyph(999967, (0, 2), shape=6.0,
                                       radius=2.0)
        self._expect(state, base, cen, [(0, 0), (0, 1), (0, 2)])

    def test_line_forward_diagonal_r2(self):
        state, base, cen = self._glyph(999968, (2, 2), shape=6.0,
                                       radius=2.0)
        self._expect(state, base, cen, [(0, 0), (1, 1), (2, 2)])

    def test_diag_line_both_ways_along_rotated_dir(self):
        # Caster west of centre: dir (1,0), `T` runs along (0,-1):
        # the vertical line through the centre, both ways.
        state, base, cen = self._glyph(999969, (2, 0), shape=7.0,
                                       radius=1.0)
        self._expect(state, base, cen, [(0, 0), (0, 1), (0, -1)])

    # -- legacy diamond regression ---------------------------------------------

    def test_legacy_no_shape_table_is_diamond(self):
        state, base, cen = self._glyph(999970, (2, 0), shape=None,
                                       radius=1.0, shape_table=False)
        self._expect(state, base, cen,
                     [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])

    def test_explicit_shape0_is_diamond_bit_identical(self):
        state, base, cen = self._glyph(999971, (2, 0), shape=0.0,
                                       radius=2.0)
        self._expect(state, base, cen,
                     [(dx, dy) for dx in range(-2, 3)
                      for dy in range(-2, 3) if abs(dx) + abs(dy) <= 2])

    # -- trigger on shaped cells, both twins -------------------------------------

    def test_trap_cross_fires_on_arm_not_on_diagonal(self):
        _, aid = self._install(999972)
        base = 210
        # slot1 = centre target, slot2 = north arm, slot3 = diagonal.
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0),
                 self._pt(base, 2, 1), self._pt(base, 3, 1)]
        spec, tables, cfg = self._board(cells, aid)
        self._zone_spell(tables, kind=1.0, radius=1.0, shape=2.0,
                         dmg=25.0, spell=555.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(4, [0, 3, 3, 3], [1, 0, 0, 0]),
                     tables, cfg)
        hp = np.asarray(state["hp"])[0]
        self.assertAlmostEqual(175.0, float(hp[1]))   # centre occupant
        self.assertAlmostEqual(175.0, float(hp[2]))   # cross arm occupant
        self.assertAlmostEqual(200.0, float(hp[3]))   # diagonal: untouched
        kinds = np.asarray(state["zone_kind_cell"])[0]
        self.assertEqual(0, int(kinds[cells[1]]))     # fired cells consumed
        self.assertEqual(0, int(kinds[cells[2]]))

    def test_sequential_twin_cross_raster(self):
        state, base, cen = self._glyph(999973, (2, 0), shape=2.0,
                                       radius=1.0, sequential=True)
        self._expect(state, base, cen,
                     [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])


if __name__ == "__main__":
    unittest.main()
