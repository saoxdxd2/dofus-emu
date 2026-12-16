"""Compiled-float32 erosion-floor regression (w52-fix-erosionulp).

The per-hit erosion booking is `floor(loss * (10+bonus)/100)`
(w52-fix-pricing, SERVERCHECKLIST row 10). Eager evaluation books a
10-damage hit at bonus 0 as 1, but the compiled booking
`floor(erosion_rate(bonus) * loss)` booked ZERO in jit/lax.scan
training rollouts: XLA float32 computes 10 * 0.1 as 0.99999994 (and
50 * 0.8 as 39.999996), so the floor dropped the boundary unit.
Eager witnesses passed while the golden unified rollout (a
`jax.jit(lax.scan(...))` over `step`) read phi_comp without the
erosion component.

The guard lives in `_erode_amount` (env.py): percent points are
multiplied BEFORE the /100 -- `loss * (10+bonus) / 100`, exact for
integer-valued products in float32 (100/100 = 1, 4000/100 = 40) --
plus a 1e-4 guard inside the floor for any remaining sub-1e-4
float32 deficit at a true boundary. Non-boundary products sit
>= 0.1 below their next integer in every witness below, so neither
half of the guard moves them.

Compiled cases here thread state/tables/actions (and, for the twin
helpers, the arrays) as jit/scan ARGUMENTS -- the way
`train.make_rollout` threads them through its jitted scan -- never
as closure-captured constants. The whole-step scan case is the
rollout shape that failed: a 10-damage hit must book 1 compiled
exactly as it does eager, in both the team and sequential steps.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter.backend import XP
from combat.encounter.env import (
    Config, _erode_at, _erode_vec, initial_state, step,
)

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
             casts_per_turn=1)
SEQ = replace(CFG, sequential_casts=True)

# (loss, bonus, booked): boundary products (10/50) that float32
# reassociation dropped pre-fix, row-10 witnesses (47/19/56/49 at
# bonus 0), bonus>0 products (47 at +15 -> floor(47*0.25) = 11;
# 50/100 at +70 -> 80% uncapped), and non-boundary neighbours that
# must not move (9 -> 0, 19.9 -> 1).
CASES = [
    (10.0, 0.0, 1.0),
    (47.0, 0.0, 4.0),
    (19.0, 0.0, 1.0),
    (56.0, 0.0, 5.0),
    (49.0, 0.0, 4.0),
    (50.0, 70.0, 40.0),
    (47.0, 15.0, 11.0),
    (100.0, 70.0, 80.0),
    (9.0, 0.0, 0.0),
    (19.9, 0.0, 1.0),
    (20.0, 0.0, 2.0),
    (0.0, 0.0, 0.0),
    (10.0, -20.0, 0.0),
]


def _at(eroded, bonus, loss):
    return _erode_at(eroded, bonus, XP.asarray([0], dtype="int32"), 1,
                     XP.asarray([loss], dtype="float32"))[0, 1]


def _vec(eroded, bonus, loss):
    return _erode_vec(eroded, bonus,
                      XP.full((1, 2), loss, dtype="float32"))[0, 1]


class EagerTwinTests(unittest.TestCase):
    def test_eager_witnesses_both_twins(self):
        eroded = XP.zeros((1, 2), dtype="float32")
        for loss, bonus, want in CASES:
            with self.subTest(loss=loss, bonus=bonus):
                b = XP.full((1, 2), bonus, dtype="float32")
                self.assertEqual(float(np.asarray(_at(eroded, b, loss))),
                                 want)
                self.assertEqual(float(np.asarray(_vec(eroded, b, loss))),
                                 want)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class CompiledTwinTests(unittest.TestCase):
    def test_jit_witnesses_both_twins(self):
        import jax
        import jax.numpy as jnp

        jit_at = jax.jit(lambda e, b, l: _erode_at(
            e, b, jnp.asarray([0], dtype=jnp.int32), 1, l))
        jit_vec = jax.jit(lambda e, b, l: _erode_vec(e, b, l))
        eroded = jnp.zeros((1, 2), dtype=jnp.float32)
        for loss, bonus, want in CASES:
            with self.subTest(loss=loss, bonus=bonus):
                b = jnp.full((1, 2), bonus, dtype=jnp.float32)
                got_at = jit_at(eroded, b,
                                jnp.asarray([loss], dtype=jnp.float32))
                got_vec = jit_vec(eroded, b, jnp.full(
                    (1, 2), loss, dtype=jnp.float32))
                self.assertEqual(float(np.asarray(got_at)[0, 1]), want)
                self.assertEqual(float(np.asarray(got_vec)[0, 1]), want)

    def test_scan_compiled_ten_hit_books_one_per_hit(self):
        # The rollout shape: lax.scan under jit, four 10-damage hits
        # at bonus 0 accrue 4 (1 per hit), never 0.
        import jax
        import jax.numpy as jnp

        rows = jnp.asarray([0], dtype=jnp.int32)
        bonus = jnp.zeros((1, 2), dtype=jnp.float32)

        def scan_at(eroded):
            def body(carry, loss):
                nxt = _erode_at(carry, bonus, rows, 1, loss)
                return nxt, nxt
            return jax.lax.scan(body, eroded,
                                jnp.full((4,), 10.0, dtype=jnp.float32))

        def scan_vec(eroded):
            def body(carry, loss):
                nxt = _erode_vec(carry, bonus, loss)
                return nxt, nxt
            return jax.lax.scan(body, eroded,
                                jnp.full((4, 1, 2), 10.0,
                                         dtype=jnp.float32))

        eroded = jnp.zeros((1, 2), dtype=jnp.float32)
        final_at, _ = jax.jit(scan_at)(eroded)
        final_vec, _ = jax.jit(scan_vec)(eroded)
        self.assertEqual(float(np.asarray(final_at)[0, 1]), 4.0)
        self.assertEqual(float(np.asarray(final_vec)[0, 1]), 4.0)


def board(cfg=CFG, dmg=10.0):
    """1v1 legacy-scalar board (test_erosion shape): slot 0 hostile
    damage, slot 1 ally heal (unused here)."""
    spec = {
        "hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, 2)),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(slot0, slot1, dtype="float32"):
        return XP.asarray([[[slot0, slot1], [slot0, slot1]]], dtype=dtype)

    tables = {
        "spell_ap": both(3.0, 3.0),
        "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0),
        "spell_damage": both(dmg, 0.0),
        "spell_heal": both(0.0, 500.0),
        "spell_element": both(0, 0, "int32"),
        "spell_ally": both(False, True, "bool"),
    }
    return spec, tables


def acts():
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[0, 0]], dtype="int32"),
            "target": XP.asarray([[1, 1]], dtype="int32")}


def _row(state, key):
    return np.asarray(state[key])[0].tolist()


class StepEagerTests(unittest.TestCase):
    def test_ten_hit_books_one_eager_both_steps(self):
        for cfg in (CFG, SEQ):
            with self.subTest(sequential=cfg.sequential_casts):
                spec, tables = board(cfg=cfg, dmg=10.0)
                state = initial_state(spec, tables, cfg)
                state = step(state, acts(), tables, cfg)
                self.assertEqual(_row(state, "erosion_total"), [0.0, 1.0])
                self.assertEqual(_row(state, "hp"), [1000.0, 990.0])


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class StepCompiledTests(unittest.TestCase):
    """Whole-step compiled bookings: state/tables/actions are jit
    and scan arguments, mirroring train.make_rollout's threading."""

    def _compiled_scan_step(self, cfg, dmg):
        import jax
        import jax.numpy as jnp

        spec, tables = board(cfg=cfg, dmg=dmg)
        state0 = initial_state(spec, tables, cfg)
        actions = acts()

        def scan_step(state, tbls, acts_):
            def body(carry, _):
                return step(carry, acts_, tbls, cfg), carry["erosion_total"]
            final, _ = jax.lax.scan(body, state,
                                    jnp.zeros((1,), dtype=jnp.int32))
            return final

        return jax.jit(scan_step)(state0, tables, actions)

    def test_scan_compiled_ten_hit_books_one(self):
        # Regression: pre-fix this booked erosion [0, 0] while
        # eager booked [0, 1] for the same 10-damage hit.
        for cfg in (CFG, SEQ):
            with self.subTest(sequential=cfg.sequential_casts):
                state = self._compiled_scan_step(cfg, dmg=10.0)
                self.assertEqual(_row(state, "erosion_total"), [0.0, 1.0])
                self.assertEqual(_row(state, "hp"), [1000.0, 990.0])

    def test_jit_step_witness_keeps_floor(self):
        import jax

        for cfg in (CFG, SEQ):
            with self.subTest(sequential=cfg.sequential_casts):
                spec, tables = board(cfg=cfg, dmg=47.0)
                state0 = initial_state(spec, tables, cfg)
                state = jax.jit(
                    lambda s, t, a: step(s, a, t, cfg))(state0, tables,
                                                       acts())
                self.assertEqual(_row(state, "erosion_total"), [0.0, 4.0])
                self.assertEqual(_row(state, "hp"), [1000.0, 953.0])


if __name__ == "__main__":
    unittest.main()
