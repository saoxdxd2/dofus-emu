"""Gather-active single-device minibatch tail padding (w50-gatherbucket).

Under `--gather-active` on one device the batch rows are `N_valid`,
which varies per iteration, so the legacy final partial minibatch
slice changed width every iteration and the jitted grad retraced
~once per iteration. The fix zero-pads that tail slice to the full
`args.minibatch` width (`valid=False` pad rows, every per-row field
padded, no real row dropped) inside `_slice_single_minibatch`, which
is the slicing call site in the training loop
(`pad_tail=gather_active`): these tests drive that production helper
with the loop's own range/permute pattern rather than reimplementing
the padding. Flag-off (`pad_tail=False`) slices stay legacy-short and
the pmap path is untouched (it drops its tail instead).

Pins:

* two+ iterations with different `N_valid`: every grad-step slice has
  leading shape `== args.minibatch` on every key, and the valid rows
  across slices still sum to `N_valid` (padded, not dropped);
* padded-tail loss/grads == dense valid-only slice through the same
  `make_loss`, atol=2e-5 / rtol=1e-4 (float32 reassociation only; the
  `adv` aux is excluded because its mean is over all rows, so its
  denominator is the padded width by construction -- `pg/vf/entropy`
  are count/actor-masked and must match), legacy and token models;
* `N_valid < minibatch`: a single padded slice (the
  `minibatch >= N_valid` case, covered at this same
  slicing site), pad rows zero/`valid=False` with zero contribution;
* flag-off legacy slice widths/rows unchanged; scalars and non-row
  leaves pass through untouched; an exact-multiple tail is not padded.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import model, model2, train
from combat.encounter.backend import HAS_JAX
from combat.test_gatheractive import B, CFG, FEAT, GLOB, T, _traj

ATOL, RTOL = 2e-5, 1e-4


def _gathered(n_valid):
    """Dense gathered batch with exactly `n_valid` valid rows."""
    traj = _traj()
    pattern = np.zeros(T * B, dtype=bool)
    pattern[:n_valid] = True
    traj["learned"] = pattern.reshape(T, B)
    traj["done_before"] = np.zeros((T, B), dtype=bool)
    batch = train.prepare_batch(traj, CFG, gather_active=True)
    assert int(np.asarray(batch["obs"]).shape[0]) == n_valid
    assert bool(np.all(np.asarray(batch["valid"])))
    return batch


def _loop_slices(batch, minibatch, pad_tail):
    """The single-device loop's slices: reverse permute, then `_mb_start`
    steps over `range(0, n0, minibatch)` through the production helper."""
    n0 = int(np.asarray(batch["obs"]).shape[0])
    perm = np.arange(n0 - 1, -1, -1)
    shuffled = {k: np.asarray(v)[perm] for k, v in batch.items()}
    return [train._slice_single_minibatch(shuffled, start, minibatch,
                                          pad_tail=pad_tail)
            for start in range(0, n0, minibatch)]


def _assert_pad_rows_zero(testcase, padded, n_real):
    for k, v in padded.items():
        arr = np.asarray(v)
        if arr.ndim == 0:
            continue
        testcase.assertTrue(np.all(arr[n_real:] == 0), k)


class ShapeStabilityTest(unittest.TestCase):
    def test_different_n_valid_every_slice_full_minibatch_width(self):
        minibatch = 4
        for n_valid in (5, 7, 8, 6):
            batch = _gathered(n_valid)
            slices = _loop_slices(batch, minibatch, pad_tail=True)
            self.assertEqual(len(slices), -(-n_valid // minibatch))
            seen_valid = 0
            for mb in slices:
                for k, v in mb.items():
                    self.assertEqual(np.asarray(v).shape[0], minibatch,
                                     (n_valid, k))
                seen_valid += int(np.asarray(mb["valid"]).sum())
            # Padded, never dropped: every real row is still stepped on.
            self.assertEqual(seen_valid, n_valid)

    def test_flag_off_slice_widths_and_rows_legacy(self):
        # Flag-off batch (full T*B rows) through the loop helper with
        # pad_tail=False (what the loop passes when gather_active is
        # False): widths stay [5, 5, 2] and the short tail's rows are
        # the untouched legacy slice, invalid real rows included.
        batch = train.prepare_batch(_traj(), CFG)
        widths = [train._slice_single_minibatch(batch, s, 5)["obs"].shape[0]
                  for s in range(0, T * B, 5)]
        self.assertEqual(widths, [5, 5, 2])
        tail = train._slice_single_minibatch(batch, 10, 5, pad_tail=False)
        for k, v in batch.items():
            np.testing.assert_array_equal(np.asarray(tail[k]),
                                          np.asarray(v)[10:12], err_msg=k)
        # Gathered batch unpadded keeps its short tail too (contrast).
        gath = _gathered(6)
        self.assertEqual(
            train._slice_single_minibatch(gath, 4, 4)["obs"].shape[0], 2)

    def test_scalars_and_non_row_leaves_untouched(self):
        batch = {k: np.asarray(v) for k, v in _gathered(5).items()}
        batch["sim_steps"] = np.asarray(123, dtype=np.int32)
        batch["meta"] = np.arange(99, dtype=np.int32)
        mb = train._slice_single_minibatch(batch, 4, 4, pad_tail=True)
        self.assertEqual(np.asarray(mb["obs"]).shape[0], 4)
        np.testing.assert_array_equal(np.asarray(mb["valid"]),
                                      [True, False, False, False])
        self.assertEqual(np.asarray(mb["sim_steps"]).shape, ())
        self.assertEqual(int(np.asarray(mb["sim_steps"])), 123)
        np.testing.assert_array_equal(np.asarray(mb["meta"]),
                                      np.arange(99, dtype=np.int32))
        _assert_pad_rows_zero(self,
                              {k: v for k, v in mb.items()
                               if k not in ("sim_steps", "meta")}, 1)

    def test_exact_multiple_tail_unpadded_and_rows_exact(self):
        batch = _gathered(8)
        mb = train._slice_single_minibatch(batch, 4, 4, pad_tail=True)
        for k, v in batch.items():
            np.testing.assert_array_equal(np.asarray(mb[k]),
                                          np.asarray(v)[4:8], err_msg=k)


@unittest.skipUnless(HAS_JAX, "jax backend required for loss/grad pins")
class PaddedTailLossGradTest(unittest.TestCase):
    def _check(self, params, token_model, dense, padded):
        import jax
        loss_fn = train.make_loss(CFG, ent_coef=0.02,
                                  token_model=token_model)

        def lg(batch):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                params, batch)
            return float(loss), {k: float(v) for k, v in aux.items()}, grads

        loss_d, aux_d, grads_d = lg(dense)
        loss_p, aux_p, grads_p = lg(padded)
        self.assertAlmostEqual(loss_d, loss_p,
                               delta=ATOL + RTOL * abs(loss_d))
        for k in ("pg", "vf", "entropy"):
            self.assertAlmostEqual(aux_d[k], aux_p[k],
                                   delta=ATOL + RTOL * abs(aux_d[k]), msg=k)
        for path, (a, b) in enumerate(zip(
                jax.tree_util.tree_leaves(grads_d),
                jax.tree_util.tree_leaves(grads_p))):
            np.testing.assert_allclose(
                np.asarray(b), np.asarray(a), atol=ATOL, rtol=RTOL,
                err_msg=f"grad leaf {path}")

    def test_padded_tail_loss_and_grads_equal_dense_slice(self):
        import jax
        params = model.init_params(jax.random.PRNGKey(0), FEAT, GLOB, CFG,
                                   hidden=8, layers=1)
        batch = _gathered(6)  # minibatch 4: tail carries 2 real rows
        dense = train._slice_single_minibatch(batch, 4, 4, pad_tail=False)
        padded = train._slice_single_minibatch(batch, 4, 4, pad_tail=True)
        self.assertEqual(np.asarray(dense["obs"]).shape[0], 2)
        self.assertEqual(np.asarray(padded["obs"]).shape[0], 4)
        np.testing.assert_array_equal(np.asarray(padded["valid"]),
                                      [True, True, False, False])
        _assert_pad_rows_zero(self, padded, 2)
        self._check(params, False, dense, padded)

    def test_n_valid_below_minibatch_single_padded_slice(self):
        import jax
        params = model.init_params(jax.random.PRNGKey(0), FEAT, GLOB, CFG,
                                   hidden=8, layers=1)
        batch = _gathered(3)
        slices = _loop_slices(batch, 8, pad_tail=True)
        self.assertEqual(len(slices), 1)
        padded = slices[0]
        # _loop_slices permuted the rows; the dense reference is the
        # same permuted rows unpadded (valid-only by construction).
        perm = np.arange(2, -1, -1)
        shuffled = {k: np.asarray(v)[perm] for k, v in batch.items()}
        dense = train._slice_single_minibatch(shuffled, 0, 8, pad_tail=False)
        self.assertEqual(np.asarray(padded["obs"]).shape[0], 8)
        self.assertEqual(np.asarray(dense["obs"]).shape[0], 3)
        np.testing.assert_array_equal(
            np.asarray(padded["valid"]),
            [True, True, True, False, False, False, False, False])
        _assert_pad_rows_zero(self, padded, 3)
        self._check(params, False, dense, padded)

    def test_token_single_padded_slice_loss_and_grads_equal_dense(self):
        import jax
        params = model2.init_params(jax.random.PRNGKey(0), CFG,
                                    d_model=32, layers=1)
        batch = _gathered(3)
        dense = train._slice_single_minibatch(batch, 0, 8, pad_tail=False)
        padded = train._slice_single_minibatch(batch, 0, 8, pad_tail=True)
        for k, v in padded.items():
            self.assertEqual(np.asarray(v).shape[0], 8, k)
        _assert_pad_rows_zero(self, padded, 3)
        self._check(params, True, dense, padded)


if __name__ == "__main__":
    unittest.main()
