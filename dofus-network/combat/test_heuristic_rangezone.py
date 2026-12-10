"""Heuristic range/zone valuation (w49-heur-rangezone).

Hermetic synthetic boards only (no pack loads): 1 ally (actor 0,
team 0) + 2 monsters (actors 1-2, team 1), following the stub-tables
harness in test_buff_valuation41.py. Pins:

- effective rmax = pack rmax + resolved per-spell delta, floored at
  rmin (cross-row via spell_ids/ref, same-row fallback without ids),
  consumed by the buff legality mirror;
- per-spell carrier credited at the caster itself for the enabled
  referenced spell; caster delta credited as the range buff (emitted
  amounts are already gated at pricing; no double-count with
  spell_buff_range, zero emitted delta credits nothing);
- glyph/trap placement credited zone_damage discounted by radius
  (trap one-shot factor), kinds 3-7 / 0 credit nothing;
- legacy bit-identity: with the range/zone/teleport tables stripped
  (or present-but-zero) scores, legality and actions are identical
  to a board that never carried them.
"""
from __future__ import annotations

import unittest
from importlib.util import find_spec

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state

NEW_TABLES = ("spell_range_delta", "spell_range_spell_delta",
              "spell_range_spell", "spell_range_steal",
              "spell_range_lock", "spell_range_lock_spell",
              "spell_zone_kind", "spell_zone_radius", "spell_zone_damage",
              "spell_zone_spell", "spell_teleport_kind",
              "spell_teleport_ref", "spell_swap", "spell_carry",
              "spell_throw")


def _board(*, dist=(3.0, 3.0, 3.0), mp_max=6.0):
    """Legacy scalar-dist board, 3 slots: 0 damage, 1-2 empty slots."""
    n = 3
    cfg = Config(allies=1, enemies=2, spells=3, max_rounds=8,
                 max_dist=12, sequential_casts=True)
    spec = {
        "hp": XP.asarray([[200.0] * n], dtype=np.float32),
        "max_hp": XP.asarray([[200.0] * n], dtype=np.float32),
        "ap_max": XP.asarray([[6.0] * n], dtype=np.float32),
        "mp_max": XP.asarray([[mp_max] * n], dtype=np.float32),
        "power": XP.asarray([[0.0] * n], dtype=np.float32),
        "res": XP.asarray(np.zeros((1, n, 5), np.float32)),
        "dist": XP.asarray([list(dist)], dtype=np.float32),
        "initiative": XP.asarray([[0.0, 1.0, 1.0]], dtype=np.float32),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([1], dtype="int32"),
    }

    def rows(vals, dtype=np.float32):
        arr = np.zeros((1, n, 3), dtype)
        arr[0, :, :] = vals
        return XP.asarray(arr)

    tables = {
        "spell_ap": rows([3.0, 2.0, 2.0]),
        "spell_rmin": rows([1.0, 1.0, 1.0]),
        "spell_rmax": rows([6.0, 6.0, 6.0]),
        "spell_damage": rows([18.0, 0.0, 0.0]),
        "spell_heal": rows([0.0, 0.0, 0.0]),
        "spell_element": rows([1, 0, 0], np.int32),
        "spell_ally": rows([False, False, False], bool),
        "spell_duration": rows([2.0, 2.0, 2.0]),
    }
    return spec, tables, cfg


def _pairwise_board(*, off=4.0, mp_max=0.0):
    """Pairwise-dist board (zero diagonal, off-diagonal `off`), MP 0,
    so the buff-mirror reach interval collapses to the pair distance
    and range legality is decided by rmax alone."""
    n = 3
    cfg = Config(allies=1, enemies=2, spells=3, max_rounds=8,
                 max_dist=12, sequential_casts=True)
    d = np.full((1, n, n), off, np.float32)
    for i in range(n):
        d[0, i, i] = 0.0
    spec = {
        "hp": XP.asarray([[200.0] * n], dtype=np.float32),
        "max_hp": XP.asarray([[200.0] * n], dtype=np.float32),
        "ap_max": XP.asarray([[6.0] * n], dtype=np.float32),
        "mp_max": XP.asarray([[mp_max] * n], dtype=np.float32),
        "power": XP.asarray([[0.0] * n], dtype=np.float32),
        "res": XP.asarray(np.zeros((1, n, 5), np.float32)),
        "dist": XP.asarray(d),
        "initiative": XP.asarray([[0.0, 1.0, 1.0]], dtype=np.float32),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([1], dtype="int32"),
    }
    _, tables, _ = _board()
    return spec, tables, cfg


def _put(tables, key, actor, slot, val):
    arr = np.array(np.asarray(tables[key]))
    arr[0, actor, slot] = val
    tables[key] = XP.asarray(arr)


def _put_all(tables, key, slot, val, actors=(0, 1, 2)):
    for actor in actors:
        _put(tables, key, actor, slot, val)


def _col(tables, key, slot, row, dtype=np.float32, actors=(0, 1, 2)):
    # Start from the existing column when present so setting one slot
    # never zeroes the others (new keys start from zeros).
    if key in tables:
        arr = np.array(np.asarray(tables[key]), dtype=dtype)
    else:
        arr = np.zeros((1, 3, 3), dtype)
    for actor in actors:
        arr[0, actor, slot] = row if np.isscalar(row) else row[actor]
    tables[key] = XP.asarray(arr)
    return tables


def _values(spec, tables, cfg):
    from combat.encounter.heuristic import action_values

    state = initial_state(spec, tables, cfg)
    value, legal, _acting = action_values(state, tables, cfg)
    return np.asarray(value), np.asarray(legal)


def _actions(spec, tables, cfg):
    from combat.encounter.heuristic import heuristic_actions

    state = initial_state(spec, tables, cfg)
    acts = heuristic_actions(state, tables, cfg)
    return {k: np.asarray(v) for k, v in acts.items()}


def _strip(tables):
    return {k: v for k, v in tables.items() if k not in NEW_TABLES}


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class EffectiveRmaxTests(unittest.TestCase):
    def test_helper_cross_row_floor_and_fallback(self):
        from combat.encounter.heuristic import _effective_rmax

        base = {
            "spell_rmax": XP.asarray(np.array([[[2.0, 6.0]]], np.float32)),
            "spell_rmin": XP.asarray(np.array([[[1.0, 1.0]]], np.float32)),
            "spell_ids": XP.asarray(np.array([[[200, 300]]], np.int32)),
            "spell_range_spell": XP.asarray(np.array([[[0.0, 200.0]]], np.float32)),
        }
        # Absent per-spell table => None (legacy raw-rmax consumers).
        self.assertIsNone(_effective_rmax(dict(base)))
        pos = dict(base)
        pos["spell_range_spell_delta"] = XP.asarray(
            np.array([[[0.0, 4.0]]], np.float32))
        eff = np.asarray(_effective_rmax(pos))
        self.assertEqual(6.0, float(eff[0, 0, 0]))   # 2 + carrier(+4 -> 200)
        self.assertEqual(6.0, float(eff[0, 0, 1]))   # carrier itself unchanged
        neg = dict(base)
        neg["spell_range_spell_delta"] = XP.asarray(
            np.array([[[0.0, -10.0]]], np.float32))
        eff = np.asarray(_effective_rmax(neg))
        self.assertEqual(1.0, float(eff[0, 0, 0]))   # floored at rmin, not -8
        # No spell_ids/ref carriage: documented same-row fallback.
        fb = {
            "spell_rmax": XP.asarray(np.array([[[2.0, 6.0]]], np.float32)),
            "spell_rmin": XP.asarray(np.array([[[1.0, 1.0]]], np.float32)),
            "spell_range_spell_delta": XP.asarray(
                np.array([[[4.0, 0.0]]], np.float32)),
        }
        self.assertEqual(6.0, float(np.asarray(_effective_rmax(fb))[0, 0, 0]))

    def _buff_board(self, *, with_ids):
        spec, tables, cfg = _pairwise_board(off=4.0, mp_max=0.0)
        resist = np.zeros((1, 3, 3, 5), np.float32)
        resist[:, :, 0, 1] = 20.0
        tables["spell_buff_resist"] = XP.asarray(resist)
        _col(tables, "spell_damage", 0, 0.0)  # pure buff row (not dmg-like)
        _col(tables, "spell_rmax", 0, 2.0)
        _col(tables, "spell_damage", 2, 10.0)
        _col(tables, "spell_element", 2, 1, dtype=np.int32)  # earth, matches resist slot
        _col(tables, "spell_range_spell_delta", 1, 4.0)
        if with_ids:
            ids = np.tile(np.array([200, 300, 400], np.int32), (1, 3, 1))
            tables["spell_ids"] = XP.asarray(ids)
            _col(tables, "spell_range_spell", 1, 200.0)
            _put_all(tables, "spell_ally", 1, True)
        else:
            # Same-row fallback: delta rides the buff slot itself.
            _col(tables, "spell_range_spell_delta", 0, 4.0)
            _col(tables, "spell_range_spell_delta", 1, 0.0)
        return spec, tables, cfg

    def test_per_spell_delta_extends_buff_legality_cross_row(self):
        # Buff slot0 rmax 2, pair dist 4, MP 0: raw mirror rejects.
        # Carrier slot1 (+4 -> spell 200) extends slot0 to rmax 6.
        spec, tables, cfg = self._buff_board(with_ids=True)
        value, legal = _values(spec, tables, cfg)
        self.assertTrue(bool(legal[0, 1, 0, 2]))
        self.assertGreater(float(value[0, 1, 0, 2]), 0.0)
        value0, legal0 = _values(spec, _strip(tables), cfg)
        self.assertFalse(bool(legal0[0, 1, 0, 2]))
        self.assertLess(float(value0[0, 1, 0, 2]), -1.0e8)

    def test_per_spell_delta_extends_buff_legality_same_row_fallback(self):
        spec, tables, cfg = self._buff_board(with_ids=False)
        _value, legal = _values(spec, tables, cfg)
        self.assertTrue(bool(legal[0, 1, 0, 2]))
        _value0, legal0 = _values(spec, _strip(tables), cfg)
        self.assertFalse(bool(legal0[0, 1, 0, 2]))


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class RangeCarrierValuationTests(unittest.TestCase):
    def test_per_spell_carrier_credited_at_self_only(self):
        # Legacy dist 3: caster gap 2, carrier grants +2 to the
        # 18-damage referenced spell -> 0.35 * 18 * min(dur 2, 2).
        spec, tables, cfg = _board(dist=(3.0, 3.0, 3.0))
        ids = np.tile(np.array([200, 300, 400], np.int32), (1, 3, 1))
        tables["spell_ids"] = XP.asarray(ids)
        _col(tables, "spell_range_spell", 1, 200.0)
        _col(tables, "spell_range_spell_delta", 1, 2.0)
        _put_all(tables, "spell_ally", 1, True)
        value, _legal = _values(spec, tables, cfg)
        self.assertAlmostEqual(12.6, float(value[0, 1, 1, 1]), delta=0.5)
        self.assertLess(float(value[0, 1, 1, 2]), 1.0)  # self-target only
        value0, _legal0 = _values(spec, _strip(tables), cfg)
        self.assertEqual(0.0, float(value0[0, 1, 1, 1]))

    def test_caster_delta_valued_no_double_count_zero_gated(self):
        # Monster damage 36/AP3 x AP6 = 72 best turn; dist gap 2,
        # duration 2 -> 0.35 * 72 * 2 = 50.4 (range-buff formula).
        spec, tables, cfg = _board(dist=(3.0, 3.0, 3.0))
        _put_all(tables, "spell_damage", 0, 36.0, actors=(1, 2))
        _col(tables, "spell_range_delta", 1, 2.0)
        value, _legal = _values(spec, tables, cfg)
        self.assertAlmostEqual(50.4, float(value[0, 1, 1, 2]), delta=0.5)
        # Both twins present (live packs): no double-count.
        _col(tables, "spell_buff_range", 1, 2.0)
        value2, _legal2 = _values(spec, tables, cfg)
        self.assertAlmostEqual(50.4, float(value2[0, 1, 1, 2]), delta=0.5)
        # Emitted zero = gated at pricing (range_can_boost False):
        # no buff signal, no credit -- the row is not even offered on
        # the ally (shipped ally=False here), so the slot is illegal.
        _col(tables, "spell_range_delta", 1, 0.0)
        del tables["spell_buff_range"]
        value3, _legal3 = _values(spec, tables, cfg)
        self.assertLess(float(value3[0, 1, 1, 2]), -1.0e8)


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class ZoneCreditTests(unittest.TestCase):
    def _zone_board(self, *, kind1=2.0, radius1=0.0, dmg1=40.0,
                    kind2=1.0, radius2=0.0, dmg2=40.0):
        spec, tables, cfg = _board()
        _col(tables, "spell_zone_kind", 1, kind1)
        _col(tables, "spell_zone_radius", 1, radius1)
        _col(tables, "spell_zone_damage", 1, dmg1)
        _col(tables, "spell_zone_kind", 2, kind2)
        _col(tables, "spell_zone_radius", 2, radius2)
        _col(tables, "spell_zone_damage", 2, dmg2)
        return spec, tables, cfg

    def test_glyph_point_full_radius_discounted_trap_halved(self):
        spec, tables, cfg = self._zone_board()
        value, _legal = _values(spec, tables, cfg)
        # Glyph point on the enemy: full payload EV.
        self.assertAlmostEqual(40.0, float(value[0, 1, 1, 0]), delta=0.5)
        # Trap point: one-shot entry factor 0.5.
        self.assertAlmostEqual(20.0, float(value[0, 1, 2, 0]), delta=0.5)
        # No credit on an ally target.
        self.assertLess(float(value[0, 1, 1, 2]), 0.01)
        spec, tables, cfg = self._zone_board(radius1=1.0)
        value, _legal = _values(spec, tables, cfg)
        self.assertAlmostEqual(20.0, float(value[0, 1, 1, 0]), delta=0.5)

    def test_non_spawn_kinds_credit_nothing(self):
        for kind in (0.0, 3.0, 4.0, 5.0, 6.0, 7.0):
            with self.subTest(kind=kind):
                spec, tables, cfg = self._zone_board(kind1=kind)
                value, _legal = _values(spec, tables, cfg)
                self.assertEqual(0.0, float(value[0, 1, 1, 0]))

    def test_zone_credit_wins_action_choice(self):
        spec, tables, cfg = self._zone_board()
        acts = _actions(spec, tables, cfg)
        # Glyph credit 40 beats the 18-damage slot for acting monster 1.
        self.assertEqual(1, int(acts["spell"][0, 1]))
        self.assertEqual(0, int(acts["target"][0, 1]))


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class LegacyBitIdentityTests(unittest.TestCase):
    def test_stripped_and_zero_present_match_never_laden(self):
        spec, base_tables, cfg = _board()
        base_value, base_legal = _values(spec, base_tables, cfg)
        base_acts = _actions(spec, base_tables, cfg)

        # Laden: every new family nonzero (range, zone, teleport).
        laden = dict(base_tables)
        ids = np.tile(np.array([200, 300, 400], np.int32), (1, 3, 1))
        laden["spell_ids"] = XP.asarray(ids)
        _col(laden, "spell_range_delta", 1, 2.0)
        _col(laden, "spell_range_spell_delta", 1, 2.0)
        _col(laden, "spell_range_spell", 1, 200.0)
        _col(laden, "spell_range_steal", 2, 3.0)
        _col(laden, "spell_range_lock_spell", 2, 200.0)
        _col(laden, "spell_zone_kind", 1, 2.0)
        _col(laden, "spell_zone_radius", 1, 1.0)
        _col(laden, "spell_zone_damage", 1, 40.0)
        _col(laden, "spell_zone_spell", 1, 999.0)
        _col(laden, "spell_teleport_kind", 2, 1.0)
        _col(laden, "spell_teleport_ref", 2, 4.0)
        _col(laden, "spell_swap", 2, 1.0)
        _col(laden, "spell_carry", 2, 1.0)
        _col(laden, "spell_throw", 2, 1.0)
        laden_value, _laden_legal = _values(spec, laden, cfg)
        # Sanity: the laden board genuinely prices differently.
        self.assertFalse(np.array_equal(np.asarray(base_value),
                                        np.asarray(laden_value)))
        # Stripped laden == never laden, scores and actions exact.
        stripped_value, stripped_legal = _values(spec, _strip(laden), cfg)
        stripped_acts = _actions(spec, _strip(laden), cfg)
        self.assertTrue(np.array_equal(np.asarray(base_value),
                                       np.asarray(stripped_value)))
        self.assertTrue(np.array_equal(np.asarray(base_legal),
                                       np.asarray(stripped_legal)))
        for key in ("move", "spell", "target"):
            self.assertTrue(np.array_equal(base_acts[key],
                                           stripped_acts[key]), key)

    def test_present_but_zero_and_teleport_only_match(self):
        spec, base_tables, cfg = _board()
        base_value, base_legal = _values(spec, base_tables, cfg)
        zero = dict(base_tables)
        for key in NEW_TABLES:
            if key in ("spell_zone_kind", "spell_zone_radius",
                       "spell_zone_damage", "spell_zone_spell",
                       "spell_range_spell", "spell_range_lock_spell",
                       "spell_teleport_ref"):
                _col(zero, key, 1, 0.0)
            else:
                arr = np.zeros((1, 3, 3), np.float32)
                zero[key] = XP.asarray(arr)
        _col(zero, "spell_teleport_kind", 2, 1.0)  # out-of-scope: ignored
        _col(zero, "spell_swap", 2, 1.0)
        value, legal = _values(spec, zero, cfg)
        self.assertTrue(np.array_equal(np.asarray(base_value),
                                       np.asarray(value)))
        self.assertTrue(np.array_equal(np.asarray(base_legal),
                                       np.asarray(legal)))


if __name__ == "__main__":
    unittest.main()
