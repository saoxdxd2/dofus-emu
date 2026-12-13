"""Tackle (grid movement point loss) -- deterministic expected-loss v1.

Formula (client preview, REPORT invisspec 2.3/2.4): per step whose ORIGIN
cell neighbours a tackler, lose round(avail*(1-p)) MP and AP per tackler
(summed), p = (evade+2)/(block+2)/2. Server roll model is UNVERIFIED
(U-T2) -- v1 charges the deterministic expectation; see the
TACKLE_STATE_KEYS block in env.py. Boards without both tackle stats in
the spec play bit-for-bit legacy.
"""
from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import (Config, initial_state, step,
                                  tackle_agility_bonus,
                                  tackle_dodge_probability,
                                  tackle_expected_loss)


class TackleFormulaTests(unittest.TestCase):
    def test_probability_values(self):
        cases = [
            # (evade, block, p)
            (0.0, 0.0, 0.5),
            (-5.0, -5.0, 0.5),          # client max(0, stat) clamps
            (2.0, 0.0, 1.0),
            (6.0, 2.0, 1.0),
            (0.0, 98.0, 0.01),
            (0.0, 8.0, 0.1),
            (48.0, 0.0, 12.5),          # p>1: free movement
        ]
        for evade, block, want in cases:
            with self.subTest(evade=evade, block=block):
                self.assertAlmostEqual(
                    want, float(tackle_dodge_probability(evade, block)),
                    places=5)

    def test_expected_loss_values(self):
        cases = [
            # (avail, evade, block, round-half-up(avail*(1-p)) or 0 at p>=1)
            (6.0, 0.0, 0.0, 3.0),       # p=0.5: half of 6
            (3.0, 0.0, 0.0, 2.0),       # 1.5 rounds half-up to 2 (~~(x+.5))
            (1.0, 0.0, 0.0, 1.0),       # 0.5 rounds half-up to 1
            (10.0, 2.0, 0.0, 0.0),      # p=1 gate: no loss at all
            (10.0, 48.0, 0.0, 0.0),     # p>1 gate
            (6.0, 0.0, 98.0, 6.0),      # p=0.01: round(5.94) = 6
            (6.0, 0.0, 8.0, 5.0),       # p=0.1: round(5.4) = 5
            (12.0, 0.0, 0.0, 6.0),      # the AP channel at 12 AP
            (0.0, 0.0, 0.0, 0.0),
        ]
        for avail, evade, block, want in cases:
            with self.subTest(avail=avail, evade=evade, block=block):
                self.assertAlmostEqual(
                    want, float(tackle_expected_loss(avail, evade, block)),
                    places=5)

    def test_agility_bonus_truncates_toward_zero(self):
        for delta, want in [(25.0, 2.0), (-25.0, -2.0), (9.0, 0.0),
                            (100.0, 10.0)]:
            with self.subTest(delta=delta):
                self.assertAlmostEqual(
                    want, float(tackle_agility_bonus(delta)), places=5)


class TackleGridTests(unittest.TestCase):
    """Scripted grid boards, corridor geometry (unique landings, no
    score ties): slot0 = mover (team 0), slot1 = tackler east of it,
    slot2 (stacking) = second tackler north of the mover. Walls are
    unwalkable cells, so the only walk is the row."""

    BASE = 272  # lattice centre (16,16): long clean rows both ways

    def _pt(self, dx, dy):
        ox, oy = ga.cell_point(self.BASE)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _install(self, mid, walk_offsets):
        flags = np.zeros(ga.NB_CELLS, dtype=np.int32)
        for dx, dy in walk_offsets:
            flags[self._pt(dx, dy)] = 3
        arena = ga.build_arena(mid, flags=flags, with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena

    def _board(self, mid, cells, walk_offsets, *, sequential=False,
               block=None, evade=None, mp0=3.0, ap0=12.0, spell_ap0=0.0,
               spell_damage0=0.0, spell_rmax0=10.0, teleport_kind0=0.0):
        arena = self._install(mid, walk_offsets)
        n = len(cells)
        cfg = Config(allies=1, enemies=n - 1, spells=3, max_rounds=8,
                     max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential)

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for a, s, v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        rmax_vals = [(a, 0, 1.0) for a in range(n)]
        rmax_vals[0] = (0, 0, spell_rmax0)
        tables = {
            "spell_ap": col([(a, 0, spell_ap0 if a == 0 else 0.0)
                             for a in range(n)]),
            "spell_rmin": col([(a, 0, 1.0) for a in range(n)]),
            "spell_rmax": col(rmax_vals),
            "spell_damage": col([(0, 0, spell_damage0)]),
            "spell_heal": col(()), "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_teleport_kind": col([(0, 0, teleport_kind0)]),
        }
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[ap0] + [12.0] * (n - 1)],
                                 dtype=np.float32),
            "mp_max": XP.asarray([[mp0] + [3.0] * (n - 1)], dtype=np.float32),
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

    ROW = [(dx, 0) for dx in range(-6, 3)]

    def _pair(self, mid, *, block=None, evade=None, mover_off=(0, 0),
              **kw):
        cells = [self._pt(*mover_off), self._pt(1, 0)]
        return (*self._board(mid, cells, self.ROW, block=block,
                             evade=evade, **kw), cells)

    # -- MP loss on leaving melee -------------------------------------------

    def test_retreat_pays_expected_mp_loss(self):
        # 0/0 stats, MP3: step out of the tackler's ring costs
        # round(3*0.5)=2 MP + 1 step, leaving 0: land one cell west, not
        # the legacy three. Team twin, pass spell.
        _, spec, tables, cfg, cells = self._pair(
            999910, block=[0.0, 0.0], evade=[0.0, 0.0])
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-1, 0), self._cell(state, 0))

    def test_emitted_regime_values_charge_monster_mover(self):
        # Rows a regime pack emits (w49-tackleemit, pinned in
        # test_stats_defaults42): player row block50/evade50, monster row
        # 0/0. Slot0 carries the monster row (evade 0) leaving slot1's
        # player block50: p = 2/52/2, expected MP loss at MP3 is
        # round(3*(1-p)) = 3 -- charge > 0, no departure affordable.
        # The legacy twin (same board, keys absent) charges 0 and makes
        # the full three-cell retreat.
        self.assertEqual(3.0, float(tackle_expected_loss(3.0, 0.0, 50.0)))
        _, spec, tables, cfg, cells = self._pair(
            999930, block=[0.0, 50.0], evade=[0.0, 50.0])
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))

        _, spec_l, tables_l, cfg_l, _ = self._pair(999931)
        state_l = step(initial_state(spec_l, tables_l, cfg_l),
                       self._acts([2, 1], [3, 3], [1, 0]), tables_l, cfg_l)
        self.assertEqual(self._pt(-3, 0), self._cell(state_l, 0))

    def _loaded_pair(self, mid, *, block=None, evade=None):
        # Round-trip a scripted board through a pack file and the train
        # loader, so the spec that reaches env is exactly what training
        # consumption sees (w49-tackleadmit admission path).
        import tempfile
        from pathlib import Path

        from combat.encounter import train as _train
        _, spec, tables, cfg, cells = self._pair(
            mid, block=block, evade=evade)
        arrays = {k: np.asarray(v) for k, v in {**tables, **spec}.items()}
        tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink)
        np.savez(tmp.name, **arrays)
        ltables, lspec = _train.load_encounters(Path(tmp.name))
        return lspec, ltables, cfg, cells

    def test_train_loaded_tackle_spec_charges_retreat(self):
        # The emitted-regime rows above, stepped from a spec loaded via
        # train.load_encounters: monster evade0 vs player block50 charges
        # round(3*(1-2/52/2)) = 3 MP -- no departure affordable, mover
        # stays. Values/shapes arrive [B, N] intact through the loader.
        spec, tables, cfg, cells = self._loaded_pair(
            999933, block=[0.0, 50.0], evade=[0.0, 50.0])
        np.testing.assert_array_equal(np.asarray(spec["tackle_block"]),
                                      [[0.0, 50.0]])
        np.testing.assert_array_equal(np.asarray(spec["tackle_evade"]),
                                      [[0.0, 50.0]])
        state0 = initial_state(spec, tables, cfg)
        self.assertIn("tackle_block", state0)
        state = step(state0, self._acts([2, 1], [3, 3], [1, 0]),
                     tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))

        # Legacy twin pack (no tackle keys): loader invents none, the
        # env presence gate stays OFF, the full MP3 retreat lands.
        spec_l, tables_l, cfg_l, _ = self._loaded_pair(999934)
        self.assertNotIn("tackle_block", spec_l)
        self.assertNotIn("tackle_evade", spec_l)
        state_l0 = initial_state(spec_l, tables_l, cfg_l)
        self.assertNotIn("tackle_block", state_l0)
        self.assertNotIn("tackle_evade", state_l0)
        state_l = step(state_l0, self._acts([2, 1], [3, 3], [1, 0]),
                       tables_l, cfg_l)
        self.assertEqual(self._pt(-3, 0), self._cell(state_l, 0))

    def test_charges_retreat_mixed_backend_jax_spec(self):
        # Regression (w49-gridtakefix): suite-order pollution where
        # test_compare_wide48 sets DOFUS_FIGHT_BACKEND=numpy at import,
        # so the backend shim loads XP=numpy and env.jnp is the numpy
        # module, while train.load_encounters (which imports jax
        # directly, bypassing the shim) hands step() real jax arrays.
        # np.take's default mode="raise" is rejected by jax Array.take
        # at the _grid_exact_move loss take (pre-fix). The faithful
        # minimal repro is a fresh interpreter with the env var set
        # BEFORE any combat import (patching env.jnp mid-process is not
        # equivalent: module constants were captured under the real
        # backend). Landing must match the charged-retreat outcome.
        import importlib.util
        import os
        import subprocess
        import sys
        from pathlib import Path

        if importlib.util.find_spec("jax") is None:
            self.skipTest("needs real jax for the loader spec arrays")
        root = Path(__file__).resolve().parent.parent
        script = (
            "import sys\n"
            "import numpy as np\n"
            "from combat.test_tackle import TackleGridTests\n"
            "from combat.encounter.env import initial_state, step\n"
            "t = TackleGridTests("
            "'test_train_loaded_tackle_spec_charges_retreat')\n"
            "spec, tables, cfg, cells = t._loaded_pair("
            "999933, block=[0.0, 50.0], evade=[0.0, 50.0])\n"
            "state = step(initial_state(spec, tables, cfg),\n"
            "             t._acts([2, 1], [3, 3], [1, 0]), tables, cfg)\n"
            "cell = int(np.asarray(state['cell'])[0, 0])\n"
            "ok = (cell == cells[0])\n"
            "spec_l, tables_l, cfg_l, _ = t._loaded_pair(999934)\n"
            "state_l = step(initial_state(spec_l, tables_l, cfg_l),\n"
            "               t._acts([2, 1], [3, 3], [1, 0]), tables_l, cfg_l)\n"
            "cell_l = int(np.asarray(state_l['cell'])[0, 0])\n"
            "ok = ok and (cell_l == t._pt(-3, 0))\n"
            "print('CELL', cell, 'EXPECT', cells[0], 'LEGACY', cell_l)\n"
            "sys.exit(0 if ok else 3)\n"
        )
        env = {**os.environ, "DOFUS_FIGHT_BACKEND": "numpy",
               "PYTHONPATH": str(root) + os.pathsep
               + os.environ.get("PYTHONPATH", "")}
        proc = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                              env=env, capture_output=True, text=True,
                              timeout=600)
        self.assertEqual(proc.returncode, 0,
                         "mixed-backend subprocess failed:\n"
                         + proc.stdout[-2000:] + proc.stderr[-4000:])

    def test_emitted_player_row_evades_monster_block(self):
        # Reverse emitted rows: player mover evade50 vs monster block0
        # hits the p>=1 gate -- expected loss 0, full MP3 retreat despite
        # both keys being present.
        self.assertEqual(0.0, float(tackle_expected_loss(3.0, 50.0, 0.0)))
        _, spec, tables, cfg, cells = self._pair(
            999932, block=[50.0, 0.0], evade=[50.0, 0.0])
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-3, 0), self._cell(state, 0))

    def test_retreat_free_without_tackle_stats(self):
        _, spec, tables, cfg, cells = self._pair(999911)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-3, 0), self._cell(state, 0))

    def test_high_block_can_pin_mover(self):
        # block 98 / evade 0: loss round(3*0.99)=3 on the first step --
        # no departure is affordable, the mover stays put.
        _, spec, tables, cfg, cells = self._pair(
            999912, block=[0.0, 98.0], evade=[0.0, 0.0])
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))

    def test_high_evade_is_free(self):
        # p = (102/2)/2 >> 1: the p<1 gate zeroes every loss, so the
        # tackle board retreats exactly like the legacy board.
        _, spec, tables, cfg, cells = self._pair(
            999913, block=[0.0, 0.0], evade=[100.0, 0.0])
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-3, 0), self._cell(state, 0))

    def test_stepping_into_melee_is_free(self):
        # Origin three cells away is not adjacent to the tackler, so the
        # approach walk (all origins unadjacent) is uncharged and lands
        # next to the tackler, exactly like the legacy walk.
        _, spec, tables, cfg, cells = self._pair(
            999914, block=[0.0, 0.0], evade=[0.0, 0.0], mover_off=(-3, 0))
        state = step(initial_state(spec, tables, cfg),
                     self._acts([0, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(0, 0), self._cell(state, 0))

    def test_two_tacklers_sum(self):
        # MP6, 0/0 both: one tackler charges round(6*.5)=3 (lands three
        # west over the next free steps); two adjacent tacklers charge
        # 3+3=6 on the first step -- no departure affordable, stays put.
        walk = self.ROW + [(0, 1)]
        cells = [self._pt(0, 0), self._pt(1, 0), self._pt(0, 1)]
        _, spec, tables, cfg = self._board(
            999915, cells, walk, block=[0.0, 0.0, 0.0],
            evade=[0.0, 0.0, 0.0], mp0=6.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1, 1], [3, 3, 3], [1, 0, 0]),
                     tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))

        _, spec1, tables1, cfg1 = self._board(
            999916, cells[:2], self.ROW, block=[0.0, 0.0],
            evade=[0.0, 0.0], mp0=6.0)
        state1 = step(initial_state(spec1, tables1, cfg1),
                      self._acts([2, 1], [3, 3], [1, 0]), tables1, cfg1)
        self.assertEqual(self._pt(-3, 0), self._cell(state1, 0))

    # -- AP loss -------------------------------------------------------------

    def test_ap_loss_blocks_cast_after_walk(self):
        # Retreat out of the ring (1 step landed), then cast AP-7 at
        # rmax 10: tackle AP loss round(12*.5)=6 leaves 6 AP -- fizzle.
        # The legacy board lands in range with 12 AP and hits for 10.
        _, spec, tables, cfg, cells = self._pair(
            999917, block=[0.0, 0.0], evade=[0.0, 0.0], spell_ap0=7.0,
            spell_damage0=10.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-1, 0), self._cell(state, 0))
        self.assertAlmostEqual(200.0, float(np.asarray(state["hp"])[0, 1]))

        _, spec_l, tables_l, cfg_l, _ = self._pair(
            999918, spell_ap0=7.0, spell_damage0=10.0)
        state_l = step(initial_state(spec_l, tables_l, cfg_l),
                       self._acts([2, 1], [0, 3], [1, 0]), tables_l, cfg_l)
        self.assertAlmostEqual(190.0,
                               float(np.asarray(state_l["hp"])[0, 1]))

    def test_seq_twin_ap_and_mp_loss(self):
        # Sequential micro-step: the pass-retreat leaves the mover at
        # (-1,0) with 12 - round(12*.5) = 6 AP still on its bar.
        _, spec, tables, cfg, cells = self._pair(
            999919, block=[0.0, 0.0], evade=[0.0, 0.0], sequential=True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(-1, 0), self._cell(state, 0))
        self.assertAlmostEqual(6.0, float(np.asarray(state["ap"])[0, 0]))

        _, spec_l, tables_l, cfg_l, _ = self._pair(
            999920, sequential=True)
        state_l = step(initial_state(spec_l, tables_l, cfg_l),
                       self._acts([2, 1], [3, 3], [1, 0]), tables_l, cfg_l)
        self.assertEqual(self._pt(-3, 0), self._cell(state_l, 0))
        self.assertAlmostEqual(12.0, float(np.asarray(state_l["ap"])[0, 0]))

    # -- exemptions ----------------------------------------------------------

    def test_teleport_exempt(self):
        # Kind2 mirror across the adjacent tackler: a walk charge would
        # leave 6 AP < the AP-10 cost and fizzle; teleport is exempt.
        _, spec, tables, cfg, cells = self._pair(
            999921, block=[0.0, 0.0], evade=[0.0, 0.0], spell_ap0=10.0,
            teleport_kind0=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(2, 0), self._cell(state, 0))
        self.assertEqual(cells[1], self._cell(state, 1))

    # -- presence gate ---------------------------------------------------------

    def test_initial_state_presence_gate(self):
        _, spec, tables, cfg, _ = self._pair(999922)
        self.assertNotIn("tackle_block", initial_state(spec, tables, cfg))
        self.assertNotIn("tackle_evade", initial_state(spec, tables, cfg))

        # One key only (or agility alone): gate stays off, no state keys.
        _, spec_b, tables_b, cfg_b, _ = self._pair(
            999923, block=[1.0, 2.0])
        state_b = initial_state(spec_b, tables_b, cfg_b)
        self.assertNotIn("tackle_block", state_b)
        self.assertNotIn("tackle_evade", state_b)

        _, spec_a, tables_a, cfg_a, _ = self._pair(999924)
        spec_a["agility"] = XP.asarray([[50.0, 50.0]], dtype=np.float32)
        self.assertNotIn("tackle_block",
                         initial_state(spec_a, tables_a, cfg_a))

        _, spec_t, tables_t, cfg_t, _ = self._pair(
            999925, block=[3.0, 4.0], evade=[5.0, 6.0])
        state_t = initial_state(spec_t, tables_t, cfg_t)
        np.testing.assert_allclose(np.asarray(state_t["tackle_block"]),
                                   [[3.0, 4.0]])
        np.testing.assert_allclose(np.asarray(state_t["tackle_evade"]),
                                   [[5.0, 6.0]])

    def test_free_tackle_board_is_bit_identical_to_legacy(self):
        # Present stats with p>=1 everywhere (zero losses) must reproduce
        # the legacy board exactly -- cells, hp, ap, mp, dist -- over a
        # retreat+cast step and the enemy's following pass step.
        kw = dict(spell_ap0=2.0, spell_damage0=10.0)
        _, spec_l, tables_l, cfg_l, _ = self._pair(999926, **kw)
        _, spec_t, tables_t, cfg_t, _ = self._pair(
            999927, block=[0.0, 0.0], evade=[100.0, 100.0], **kw)
        legacy = initial_state(spec_l, tables_l, cfg_l)
        tackled = initial_state(spec_t, tables_t, cfg_t)
        steps = [self._acts([2, 1], [0, 3], [1, 0]),
                 self._acts([1, 2], [3, 0], [0, 1])]
        for k, acts in enumerate(steps):
            legacy = step(legacy, acts, tables_l, cfg_l)
            tackled = step(tackled, acts, tables_t, cfg_t)
            for key in ("cell", "hp", "ap", "mp", "dist"):
                np.testing.assert_array_equal(
                    np.asarray(legacy[key]), np.asarray(tackled[key]),
                    err_msg="%s diverged at step %d" % (key, k))


if __name__ == "__main__":
    unittest.main()
