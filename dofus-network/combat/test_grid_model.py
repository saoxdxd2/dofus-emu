"""Tests for the 30M 560-cell combat encoder and its data gate."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp

from combat import grid_dataset, grid_model


class GridModelTests(unittest.TestCase):
    def test_default_parameter_count_is_about_30m(self):
        params = grid_model.init_params(jax.random.PRNGKey(0))
        count = grid_model.param_count(params)
        self.assertGreaterEqual(count, 28_000_000)
        self.assertLessEqual(count, 34_000_000)
        # 30,766,081 was the count with CELL_FEATS=12. The encoder gained two
        # spatial channels on 2026-11-11 -- enemy coverage and reachable-this-turn
        # -- which is exactly 2 * hidden = 2 * 768 = 1,536 more inputs to
        # `cell_in`. Any other movement here means the architecture changed and
        # the shipped checkpoint no longer matches it.
        self.assertEqual(count, 30_767_617)

    def test_forward_shapes_are_finite(self):
        params = grid_model.init_params(
            jax.random.PRNGKey(1), hidden=64, cell_layers=1,
            fighter_layers=1, plan_layers=1)
        cells = jnp.zeros((2, 560, grid_model.CELL_FEATS), dtype=jnp.float32)
        cell_mask = jnp.ones((2, 560), dtype=bool)
        fighters = jnp.zeros(
            (2, grid_model.MAX_FIGHTERS, grid_model.FIGHTER_FEATS),
            dtype=jnp.float32)
        fighter_mask = jnp.ones((2, grid_model.MAX_FIGHTERS), dtype=bool)
        plans = jnp.zeros((2, grid_model.MAX_PLANS, grid_model.PLAN_FEATS),
                          dtype=jnp.float32)
        plan_mask = jnp.ones((2, grid_model.MAX_PLANS), dtype=bool)
        out = grid_model.forward(params, cells, cell_mask, fighters,
                                 fighter_mask, plans, plan_mask)
        self.assertEqual(out["scores"].shape, (2, grid_model.MAX_PLANS))
        self.assertEqual(out["value"].shape, (2,))
        self.assertTrue(bool(jnp.isfinite(out["scores"]).all()))
        self.assertTrue(bool(jnp.isfinite(out["value"]).all()))

    def test_empty_corpus_is_refused_not_trained(self):
        arrays, manifest = grid_dataset.build([])
        self.assertEqual(arrays, {})
        self.assertEqual(manifest["rows"], 0)
        self.assertIn("not trained", manifest["verdict"])


    def test_value_head_is_not_born_saturated(self):
        """The tanh-bounded value head must start mid-range, not pinned at -1.

        With the He init scale (2.0) the pre-activation measured -3.4, so
        value = tanh(-3.4) = -0.997 and tanh'(x) = 1 - tanh(x)^2 = 7e-3: the head
        could not move, which is why `vloss` never improved in the recorded run.
        """
        params = grid_model.init_params(
            jax.random.PRNGKey(3), hidden=64, cell_layers=1,
            fighter_layers=1, plan_layers=1)
        cells = jnp.zeros((4, 560, grid_model.CELL_FEATS), dtype=jnp.float32)
        cell_mask = jnp.ones((4, 560), dtype=bool)
        fighters = jnp.zeros(
            (4, grid_model.MAX_FIGHTERS, grid_model.FIGHTER_FEATS),
            dtype=jnp.float32)
        fighter_mask = jnp.ones((4, grid_model.MAX_FIGHTERS), dtype=bool)
        plans = jnp.zeros((4, grid_model.MAX_PLANS, grid_model.PLAN_FEATS),
                          dtype=jnp.float32)
        plan_mask = jnp.ones((4, grid_model.MAX_PLANS), dtype=bool)
        value = grid_model.forward(params, cells, cell_mask, fighters,
                                   fighter_mask, plans, plan_mask)["value"]
        gradient = 1.0 - value ** 2
        self.assertTrue(bool((jnp.abs(value) < 0.9).all()),
                        f"value head starts saturated: {value}")
        self.assertTrue(bool((gradient > 0.1).all()),
                        f"tanh gradient too small to learn: {gradient}")

    def test_forward_returns_the_pruning_map(self):
        """`prune_board` promises a cell index; `forward` must not drop it."""
        params = grid_model.init_params(
            jax.random.PRNGKey(4), hidden=32, cell_layers=1,
            fighter_layers=1, plan_layers=1)
        cells = jnp.zeros((2, 560, grid_model.CELL_FEATS), dtype=jnp.float32)
        cell_mask = jnp.ones((2, 560), dtype=bool)
        fighters = jnp.zeros(
            (2, grid_model.MAX_FIGHTERS, grid_model.FIGHTER_FEATS),
            dtype=jnp.float32)
        fighter_mask = jnp.ones((2, grid_model.MAX_FIGHTERS), dtype=bool)
        plans = jnp.zeros((2, grid_model.MAX_PLANS, grid_model.PLAN_FEATS),
                          dtype=jnp.float32)
        plan_mask = jnp.ones((2, grid_model.MAX_PLANS), dtype=bool)
        pruned = grid_model.forward(params, cells, cell_mask, fighters,
                                    fighter_mask, plans, plan_mask,
                                    active_cells=64)
        self.assertEqual(pruned["cell_index"].shape, (2, 64))
        unpruned = grid_model.forward(params, cells, cell_mask, fighters,
                                      fighter_mask, plans, plan_mask,
                                      active_cells=0)
        self.assertIsNone(unpruned["cell_index"])


if __name__ == "__main__":
    unittest.main()
