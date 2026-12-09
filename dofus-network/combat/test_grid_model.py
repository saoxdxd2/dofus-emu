"""Tests for the 560-cell combat encoder and its data gate."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp

from combat import grid_dataset, grid_model


def _batch(boards: int = 2):
    return {
        "cells": jnp.zeros((boards, 560, grid_model.CELL_FEATS), dtype=jnp.float32),
        "cell_mask": jnp.ones((boards, 560), dtype=bool),
        "fighters": jnp.zeros((boards, grid_model.MAX_FIGHTERS,
                               grid_model.FIGHTER_FEATS), dtype=jnp.float32),
        "fighter_mask": jnp.ones((boards, grid_model.MAX_FIGHTERS), dtype=bool),
        "plans": jnp.zeros((boards, grid_model.MAX_PLANS,
                            grid_model.PLAN_FEATS), dtype=jnp.float32),
        "plan_mask": jnp.ones((boards, grid_model.MAX_PLANS), dtype=bool),
    }


def _small(hidden: int = 32):
    return grid_model.init_params(jax.random.PRNGKey(0), hidden=hidden,
                                  cell_layers=1, fighter_layers=1,
                                  plan_layers=1)


class GridModelTests(unittest.TestCase):
    def test_default_parameter_count_is_deliberately_small(self):
        """Capacity is a data decision, not a prestige number.

        30,767,617 parameters against a corpus of ~1500 boards is ~20k parameters
        per example. The recorded run plateaued at CE 2.26 against a 2.77 uniform
        baseline and a 1.93 tied-set floor -- it had memorised nothing and learned
        almost nothing. The default is now 487,811, and this test pins it so a
        future "make it bigger" change has to argue with a number.
        """
        params = grid_model.init_params(jax.random.PRNGKey(0))
        count = grid_model.param_count(params)
        self.assertEqual(count, 487_811)
        self.assertLessEqual(count, 600_000,
                             "default capacity crept back up; re-check the "
                             "parameter-per-example ratio against the corpus")

    def test_forward_shapes_are_finite(self):
        params = _small(64)
        batch = _batch()
        out = grid_model.forward(params, batch["cells"], batch["cell_mask"],
                                 batch["fighters"], batch["fighter_mask"],
                                 batch["plans"], batch["plan_mask"])
        self.assertEqual(out["scores"].shape, (2, grid_model.MAX_PLANS))
        self.assertEqual(out["value"].shape, (2,))
        self.assertTrue(bool(jnp.isfinite(out["scores"]).all()))
        self.assertTrue(bool(jnp.isfinite(out["value"]).all()))

    def test_scores_are_not_pre_saturated_at_init(self):
        """The readout must not start confident.

        The old bilinear score had no temperature, so the initial softmax had
        entropy 1.5 against a maximum of log 16 = 2.77: the cross-entropy gradient
        was weak from the first step. A learned temperature and a normalised
        per-token head should start close to uniform.
        """
        params = _small(64)
        batch = _batch(4)
        out = grid_model.forward(params, batch["cells"], batch["cell_mask"],
                                 batch["fighters"], batch["fighter_mask"],
                                 batch["plans"], batch["plan_mask"])
        probabilities = jax.nn.softmax(out["scores"], axis=-1)
        entropy = -jnp.sum(probabilities * jnp.log(probabilities + 1e-12), axis=-1)
        maximum = float(jnp.log(jnp.float32(grid_model.MAX_PLANS)))
        self.assertTrue(bool((entropy > 0.8 * maximum).all()),
                        f"softmax starts over-confident: entropy {entropy} vs max {maximum}")

    def test_value_head_responds_to_the_board(self):
        """A dead value head is the failure this replaced.

        The shipped checkpoint emitted exactly -1.0 for every board with a tanh
        gradient of 0.0. A linear head must at least vary with its input.
        """
        params = _small(64)
        quiet = _batch(1)
        loud = _batch(1)
        loud["cells"] = loud["cells"].at[0, 300, 4].set(-1.0)
        loud["cells"] = loud["cells"].at[0, 300, 2].set(1.0)
        loud["fighters"] = loud["fighters"].at[0, 0, 2].set(1.0)
        a = grid_model.forward(params, quiet["cells"], quiet["cell_mask"],
                               quiet["fighters"], quiet["fighter_mask"],
                               quiet["plans"], quiet["plan_mask"])["value"]
        b = grid_model.forward(params, loud["cells"], loud["cell_mask"],
                               loud["fighters"], loud["fighter_mask"],
                               loud["plans"], loud["plan_mask"])["value"]
        self.assertGreater(abs(float(a[0] - b[0])), 1e-6,
                           "value output is identical for different boards")

    def test_forward_returns_the_pruning_map(self):
        """`prune_board` promises a cell index; `forward` must not drop it."""
        params = _small(32)
        batch = _batch()
        pruned = grid_model.forward(params, batch["cells"], batch["cell_mask"],
                                    batch["fighters"], batch["fighter_mask"],
                                    batch["plans"], batch["plan_mask"],
                                    active_cells=64)
        self.assertEqual(pruned["cell_index"].shape, (2, 64))
        unpruned = grid_model.forward(params, batch["cells"], batch["cell_mask"],
                                      batch["fighters"], batch["fighter_mask"],
                                      batch["plans"], batch["plan_mask"],
                                      active_cells=0)
        self.assertIsNone(unpruned["cell_index"])

    def test_a_cell_a_plan_names_is_never_pruned(self):
        """The salience prior must not hide a plan's own target from the ranker.

        The prior is a fixed heuristic. On a map where it scores the plan's target
        cell below 128 other cells, the ranker would be asked to score a plan
        against a board that no longer contains that plan's destination.
        """
        params = _small(32)
        batch = _batch(1)
        # Nothing interesting anywhere: every cell scores 0, so pruning is decided
        # purely by the id tie-break -- and cell 500 would normally be dropped.
        far_cell = 500
        batch["plans"] = batch["plans"].at[0, 0, grid_model.PLAN_TARGET_CELL_FEAT].set(
            far_cell / 560.0)
        cells, _mask, index = grid_model.prune_board(
            batch["cells"], batch["cell_mask"], 64, batch["plans"])
        self.assertIn(far_cell, set(int(v) for v in index[0]))

    def test_empty_corpus_is_refused_not_trained(self):
        arrays, manifest = grid_dataset.build([])
        self.assertEqual(arrays, {})
        self.assertEqual(manifest["rows"], 0)
        self.assertIn("not trained", manifest["verdict"])

    def test_a_stale_corpus_width_is_named_not_crashed(self):
        """A width mismatch must say which file to regenerate."""
        import numpy as np

        with self.assertRaises(ValueError) as caught:
            grid_dataset.check_widths({
                "cells": np.zeros((1, 560, grid_model.CELL_FEATS - 2), np.float32),
                "fighters": np.zeros((1, 16, grid_model.FIGHTER_FEATS), np.float32),
                "plans": np.zeros((1, 16, grid_model.PLAN_FEATS), np.float32),
            })
        message = str(caught.exception)
        self.assertIn("cells", message)
        self.assertIn("grid_synth", message)


if __name__ == "__main__":
    unittest.main()
