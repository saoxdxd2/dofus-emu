"""S6 own-cell observation block: presence-gated +5 end-appended features.

Pins the contract from the S6 design (Option P):
  * the block is `[own_x, own_y, dx/dy-to-nearest-enemy, cell_valid]`,
    emitted after the spell block iff the state carries the `cell_obs`
    spec marker -- never on `"cell" in state` alone, so grid-physics
    packs keep their legacy width;
  * block-absent observations are bit-identical to legacy (same width,
    same values, every legacy feature at its old index);
  * block-present values are the lattice geometry: own xy against the
    point canvas, signed displacement to the nearest living enemy;
  * serving plumbing (`plan_value` allocate/fill) carries the marker
    and the fighter cells; salvaged pre-S6 checkpoints still load;
  * the grid spec builders (live_adapter, build_dataset,
    generate_encounters) stamp the marker on grid packs only.

Layout enumeration and admission pins live with the other registry
tests in `test_class_routing.CellObsLayoutTests`.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, observe, step

DN = Path(__file__).resolve().parent.parent

CFG = Config(allies=1, enemies=2, spells=2, max_rounds=8, max_dist=12,
             casts_per_turn=4)
N, S = CFG.n_actors, CFG.spells
LEGACY_FEAT = 13 + S * 9  # 31 at 2 spells, no rules/mech/summon/powervec
# Lattice points (17, 2), (21, 2), (19, 8): actor 0's nearest enemy is
# actor 1 at (+4, 0); actor 2 sits (2, 6) from actor 0 and (-2, -6) from
# actor 1's cell by Manhattan tie.
CELLS = [56, 2, 116]


def _tables():
    def row(value, dtype=np.float32):
        arr = np.full((1, N, S), value, dtype)
        arr[0, :, 1] = 0
        return XP.asarray(arr)

    return {
        "spell_ap": row(2.0), "spell_rmin": row(1.0), "spell_rmax": row(6.0),
        "spell_damage": row(10.0), "spell_heal": row(0.0),
        "spell_element": row(0, np.int32), "spell_ally": row(False, bool),
    }


def _spec(cells=None, marker=False, alive=(True, True, True), arena=-1):
    spec = {
        "hp": XP.asarray([[200.0, 200.0, 200.0]]),
        "max_hp": XP.asarray([[200.0, 200.0, 200.0]]),
        "ap_max": XP.asarray([[6.0, 6.0, 6.0]]),
        "mp_max": XP.asarray([[3.0, 3.0, 3.0]]),
        "power": XP.asarray([[0.0, 0.0, 0.0]]),
        "res": XP.zeros((1, N, 5)),
        "dist": XP.asarray([[3.0, 3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0, 2.0]]),
        "alive": XP.asarray([alive]),
        "first_team": XP.asarray([1], dtype="int32"),
    }
    if cells is not None:
        spec["cell"] = XP.asarray([cells], dtype="int32")
        spec["arena_id"] = XP.asarray([arena], dtype="int32")
    if marker:
        spec["cell_obs"] = XP.asarray([1], dtype="int32")
    return spec


def _expected_xy(cell):
    x, y = ga.POINTS[int(cell)]
    return ((float(x) - ga.POINT_MIN[0]) / (ga.POINT_W - 1),
            (float(y) - ga.POINT_MIN[1]) / (ga.POINT_H - 1))


def _block(obs):
    return np.asarray(obs)[..., -5:]


class CellBlockValueTests(unittest.TestCase):
    def _observed(self, cells=CELLS, marker=True, alive=(True, True, True)):
        tables = _tables()
        state = initial_state(_spec(cells, marker, alive), tables, CFG)
        obs, glob, _mask = observe(state, tables, CFG)
        return obs, glob

    def test_own_xy_valid_and_finite_match_lattice(self):
        obs, glob = self._observed()
        self.assertEqual((1, N, LEGACY_FEAT + 5), np.asarray(obs).shape)
        self.assertEqual((1, 9), np.asarray(glob).shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(obs))))
        blk = _block(obs)[0]
        for i, c in enumerate(CELLS):
            ex, ey = _expected_xy(c)
            self.assertAlmostEqual(ex, float(blk[i, 0]), places=5)
            self.assertAlmostEqual(ey, float(blk[i, 1]), places=5)
            self.assertEqual(1.0, float(blk[i, 4]))

    def test_dx_dy_sign_and_magnitude_to_nearest_enemy(self):
        blk = _block(self._observed()[0])[0]
        # Actor 0 -> nearest enemy actor 1 at (+4, 0) point cells.
        self.assertAlmostEqual(4.0 / CFG.max_dist, float(blk[0, 2]), places=5)
        self.assertAlmostEqual(0.0, float(blk[0, 3]), places=5)
        # Actor 1 -> actor 0 at (-4, 0): the sign flips with direction.
        self.assertAlmostEqual(-4.0 / CFG.max_dist, float(blk[1, 2]), places=5)
        self.assertAlmostEqual(0.0, float(blk[1, 3]), places=5)
        # Actor 2 -> actor 0 at (-2, -6) (Manhattan tie with actor 1
        # broken to the first index, both backends agree).
        self.assertAlmostEqual(-2.0 / CFG.max_dist, float(blk[2, 2]), places=5)
        self.assertAlmostEqual(-6.0 / CFG.max_dist, float(blk[2, 3]), places=5)

    def test_no_living_enemy_zeroes_displacement_only(self):
        blk = _block(self._observed(alive=(True, False, False))[0])[0]
        self.assertEqual([0.0, 0.0], [float(blk[0, 2]), float(blk[0, 3])])
        ex, _ey = _expected_xy(CELLS[0])
        self.assertAlmostEqual(ex, float(blk[0, 0]), places=5)
        self.assertEqual(1.0, float(blk[0, 4]))

    def test_invalid_own_cell_zeroes_the_whole_row(self):
        blk = _block(self._observed(cells=[CELLS[0], CELLS[1], -1],
                                     alive=(True, True, False))[0])[0]
        np.testing.assert_array_equal(np.zeros(5), blk[2])
        self.assertEqual(1.0, float(blk[0, 4]))


class CellBlockGatingTests(unittest.TestCase):
    def test_grid_physics_without_marker_is_bit_identical_legacy(self):
        tables = _tables()
        legacy_state = initial_state(_spec(cells=None), tables, CFG)
        grid_state = initial_state(_spec(cells=CELLS), tables, CFG)
        self.assertIn("cell", grid_state)
        self.assertNotIn("cell_obs", grid_state)
        legacy_obs, legacy_glob, _ = observe(legacy_state, tables, CFG)
        grid_obs, grid_glob, _ = observe(grid_state, tables, CFG)
        self.assertEqual((1, N, LEGACY_FEAT), np.asarray(grid_obs).shape)
        np.testing.assert_array_equal(np.asarray(legacy_obs),
                                      np.asarray(grid_obs))
        np.testing.assert_array_equal(np.asarray(legacy_glob),
                                      np.asarray(grid_glob))

    def test_marker_end_appends_after_every_legacy_feature(self):
        tables = _tables()
        plain = initial_state(_spec(cells=CELLS), tables, CFG)
        marked = initial_state(_spec(cells=CELLS, marker=True), tables, CFG)
        self.assertIn("cell_obs", marked)
        plain_obs, plain_glob, _ = observe(plain, tables, CFG)
        marked_obs, marked_glob, _ = observe(marked, tables, CFG)
        np.testing.assert_array_equal(np.asarray(plain_obs),
                                      np.asarray(marked_obs)[..., :-5])
        np.testing.assert_array_equal(np.asarray(plain_glob),
                                      np.asarray(marked_glob))

    def test_marker_without_cells_emits_zero_block_at_same_width(self):
        tables = _tables()
        state = initial_state(_spec(cells=None, marker=True), tables, CFG)
        self.assertNotIn("cell", state)
        self.assertIn("cell_obs", state)
        obs, _glob, _mask = observe(state, tables, CFG)
        self.assertEqual((1, N, LEGACY_FEAT + 5), np.asarray(obs).shape)
        np.testing.assert_array_equal(np.zeros((1, N, 5)), _block(obs))

    def test_blind_cell_zeroes_block_keeps_width(self):
        tables = _tables()
        state = initial_state(_spec(cells=CELLS, marker=True), tables, CFG)
        obs, _glob, _mask = observe(state, tables, CFG, blind=("cell",))
        self.assertEqual((1, N, LEGACY_FEAT + 5), np.asarray(obs).shape)
        np.testing.assert_array_equal(np.zeros((1, N, 5)), _block(obs))

    def _pass_actions(self):
        return {"move": np.ones((1, N), np.int32),
                "spell": np.full((1, N), S, np.int32),
                "target": np.zeros((1, N), np.int32)}

    def test_team_step_preserves_marker_and_width(self):
        tables = _tables()
        state = initial_state(_spec(cells=CELLS, marker=True), tables, CFG)
        nxt = step(state, self._pass_actions(), tables, CFG)
        self.assertIn("cell_obs", nxt)
        obs, _glob, _mask = observe(nxt, tables, CFG)
        self.assertEqual((1, N, LEGACY_FEAT + 5), np.asarray(obs).shape)

    def test_sequential_step_preserves_marker_and_width(self):
        tables = _tables()
        cfg = replace(CFG, sequential_casts=True)
        state = initial_state(_spec(cells=CELLS, marker=True), tables, cfg)
        nxt = step(state, self._pass_actions(), tables, cfg)
        self.assertIn("cell_obs", nxt)
        obs, _glob, _mask = observe(nxt, tables, cfg)
        self.assertEqual((1, N, LEGACY_FEAT + 5), np.asarray(obs).shape)


class ServingPlumbingTests(unittest.TestCase):
    def test_legacy_allocation_carries_no_cell_keys(self):
        from combat import plan_value

        _tables_out, spec = plan_value._allocate_encounter(Config(), 2)
        self.assertEqual(["hp", "max_hp", "ap_max", "mp_max", "power", "res",
                          "dist", "initiative", "alive", "first_team"],
                         list(spec))

    def test_cell_allocation_carries_marker_and_unfilled_cells(self):
        from combat import plan_value

        cfg = Config()
        _t, spec = plan_value._allocate_encounter(cfg, 2, obs_width=54)
        self.assertEqual(np.int32, spec["cell"].dtype)
        self.assertEqual((2, cfg.n_actors), spec["cell"].shape)
        self.assertTrue(np.all(spec["cell"] == -1))
        self.assertEqual(np.int32, spec["cell_obs"].dtype)
        np.testing.assert_array_equal(np.ones(2, dtype=np.int32),
                                      spec["cell_obs"])

    def _board_and_plan(self):
        from combat.battle_solver import TurnPlan
        from combat.test_battle_solver import board_with, cell

        board = board_with(cell(20, 20), cell(22, 20))
        plan = TurnPlan(
            actions=[], final_cell=cell(21, 19),
            remaining_ap=int(board.my_ap), remaining_mp=float(board.my_mp),
            expected_damage=0.0, expected_healing=0.0, kills=[], score=0.0,
            final_hp={f.id: int(f.hp) for f in board.fighters})
        return board, plan

    def test_fill_carries_final_cell_and_fighter_cells(self):
        from combat import plan_value
        from combat.test_battle_solver import cell

        board, plan = self._board_and_plan()
        cfg = Config()
        _t, spec = plan_value.board_encounter(board, plan, cfg, as_jax=False,
                                              obs_width=54)
        self.assertEqual(int(plan.final_cell), int(spec["cell"][0, 0]))
        self.assertEqual(int(board.enemies[0].cell), int(spec["cell"][0, 1]))
        # Padding slots past the one live enemy keep the -1 sentinel.
        self.assertTrue(np.all(spec["cell"][0, 2:] == -1))
        np.testing.assert_array_equal(np.ones(1, dtype=np.int32),
                                      spec["cell_obs"])
        self.assertEqual(cell(21, 19), int(spec["cell"][0, 0]))

    def test_serving_observe_width_and_block_values(self):
        from combat import plan_value

        board, plan = self._board_and_plan()
        cfg = Config()
        tables, spec = plan_value.board_encounter(board, plan, cfg,
                                                  as_jax=False, obs_width=54)
        state = initial_state(spec, tables, cfg)
        obs, glob, _mask = observe(
            state, tables, cfg,
            acting_team=np.ones((1,), dtype=np.int32))
        self.assertEqual((1, cfg.n_actors, 54), np.asarray(obs).shape)
        self.assertEqual((1, 9), np.asarray(glob).shape)
        blk = _block(obs)[0]
        ex, ey = _expected_xy(int(plan.final_cell))
        self.assertAlmostEqual(ex, float(blk[0, 0]), places=5)
        self.assertAlmostEqual(ey, float(blk[0, 1]), places=5)
        ex, ey = _expected_xy(int(board.enemies[0].cell))
        self.assertAlmostEqual(ex, float(blk[1, 0]), places=5)
        self.assertAlmostEqual(ey, float(blk[1, 1]), places=5)
        # Slot 0's displacement points at the enemy cell (+1, +1) points.
        self.assertGreater(float(blk[0, 2]), 0.0)
        self.assertGreater(float(blk[0, 3]), 0.0)
        self.assertLess(float(blk[1, 2]), 0.0)
        self.assertLess(float(blk[1, 3]), 0.0)


class SalvagedCheckpointTests(unittest.TestCase):
    def test_layers2_feat81_checkpoint_still_loads(self):
        import jax

        from combat.encounter import model
        from combat.encounter.checkpoint import (load_params_config,
                                                 save_params_config)

        cfg = Config()
        params = model.init_params(jax.random.PRNGKey(0), 81, 13, cfg,
                                   hidden=8, layers=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "salvaged81.pkl"
            save_params_config(path, params, cfg)
            loaded, loaded_cfg = load_params_config(path)
        self.assertEqual((81, 8), tuple(np.asarray(loaded["enc1"][0]).shape))
        self.assertEqual(2, len(loaded["blocks"]))
        self.assertNotIn("dest", loaded)
        self.assertEqual(cfg.spells, loaded_cfg.spells)
        self.assertEqual(cfg.n_actors, loaded_cfg.n_actors)
        np.testing.assert_array_equal(
            np.asarray(params["enc1"][0]),
            np.asarray(loaded["enc1"][0]))


def _install_open_arena(map_id):
    arena = ga.build_arena(map_id,
                           flags=np.full(ga.NB_CELLS, 3, dtype=np.int32),
                           with_los=True)
    ga._CACHE[(map_id, True)] = arena
    ga._CACHE[(map_id, False)] = arena
    return arena


class MarkerEmissionSiteTests(unittest.TestCase):
    def test_build_dataset_grid_pack_carries_marker_pairwise_does_not(self):
        from combat.encounter import build_dataset

        _install_open_arena(999101)
        with mock.patch.object(ga, "arena_pool", return_value=[999101]):
            grid = build_dataset.build(4, 7, level_min=10, level_max=12,
                                       grid=True)
        self.assertEqual((4,), np.asarray(grid["cell_obs"]).shape)
        np.testing.assert_array_equal(np.ones(4, dtype=np.int32),
                                      np.asarray(grid["cell_obs"]))
        self.assertEqual((4, 5), np.asarray(grid["cell"]).shape)
        pairwise = build_dataset.build(4, 7, level_min=10, level_max=12,
                                       grid=False)
        self.assertNotIn("cell_obs", pairwise)
        self.assertNotIn("cell", pairwise)

    def test_live_adapter_grid_spec_carries_marker_pairwise_does_not(self):
        from combat.encounter.live_adapter import FightAdapter

        _install_open_arena(999102)
        adapter = FightAdapter(Config(spells=1, enemies=1))
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6,
             "mp": 3, "cell": CELLS[0]},
            {"id": 2, "is_me": False, "name": "Bwork Magus", "hp": 50,
             "ap": 7, "mp": 5, "cell": CELLS[1]},
        ]
        spells = [{"id": 999999, "ap_cost": 2, "min_range": 1, "range": 4,
                   "spell_level_id": None}]
        spec, _t, _s, _g = adapter.build(fighters, spells,
                                         pins={0: [999999]}, map_id=999102)
        np.testing.assert_array_equal(np.ones(1, dtype=np.int32),
                                      np.asarray(spec["cell_obs"]))
        np.testing.assert_array_equal(np.asarray([CELLS[:2]], dtype=np.int32),
                                      np.asarray(spec["cell"]))
        pairwise, _t2, _s2, _g2 = adapter.build(fighters, spells,
                                                pins={0: [999999]})
        self.assertNotIn("cell_obs", pairwise)
        self.assertNotIn("cell", pairwise)

    def test_generate_encounters_grid_pack_carries_marker(self):
        generator = DN / "tools" / "generate_encounters.py"
        with tempfile.TemporaryDirectory() as tmp:
            grid_out = Path(tmp) / "grid.npz"
            proc = subprocess.run(
                [sys.executable, str(generator), "--samples", "2",
                 "--seed", "11", "--class-name", "Sadida", "--grid",
                 "--out", str(grid_out)],
                cwd=str(DN), capture_output=True, text=True)
            self.assertEqual(0, proc.returncode, proc.stderr)
            grid = np.load(grid_out)
            self.assertIn("cell", grid.files)
            self.assertIn("arena_id", grid.files)
            np.testing.assert_array_equal(
                np.ones(2, dtype=np.int32),
                np.asarray(grid["cell_obs"]).astype(np.int32))
            pairwise_out = Path(tmp) / "pairwise.npz"
            proc = subprocess.run(
                [sys.executable, str(generator), "--samples", "2",
                 "--seed", "11", "--class-name", "Sadida",
                 "--out", str(pairwise_out)],
                cwd=str(DN), capture_output=True, text=True)
            self.assertEqual(0, proc.returncode, proc.stderr)
            pairwise = np.load(pairwise_out)
            self.assertNotIn("cell_obs", pairwise.files)
            self.assertNotIn("cell", pairwise.files)


if __name__ == "__main__":
    unittest.main()
