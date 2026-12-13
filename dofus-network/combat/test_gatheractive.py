"""Gather-active PPO batches (`--gather-active`, w50-gatheractive).

Flag OFF (default) must reproduce the legacy flattened `[T*B, ...]`
batch exactly (existing pin suites cover the byte-identical claim;
here the key set and leading shapes are pinned). Flag ON compacts the
batch in `prepare_batch` AFTER returns are computed on the pre-gather
trajectory (legacy terminal broadcast, or PBRS GAE over `[T,B]`
adjacency), gathering every per-row leaf by `valid = ~done_before &
learned`:

* single device: exact dense `[N_valid, ...]`, `valid` all-True;
* pmap: zero-padded to the uniform width `max_d N_valid_d` on axis 1,
  pad rows `valid=False` and zero in every other field.

Pins, each against the number a wrong implementation moves:

* gathered loss AND gradients equal the padded-masked reference
  (flag-off batch through the same `make_loss`) within
  atol=2e-5 / rtol=1e-4 -- float32 reassociation over the reduced
  row set only (batched-matmul row noise at this scale is ~1e-6, see
  test_tokens.Model2Test), for both the legacy and token models.
  The `adv` aux is excluded: it is a mean over ALL rows
  (`jnp.mean(where(valid, adv, 0))`), so its denominator changes
  `T*B -> N_valid` by construction; `pg/vf/entropy` are count-masked
  and must match;
* `ret` gathered == `ret` reference indexed by the same mask, exact,
  on both the legacy and PBRS paths (GAE ran pre-gather);
* every flat key gathered == reference rows at the valid indices,
  exact, key set unchanged (the per-field classification pin);
* `N_valid` == active-mask sum; pmap shard width == max per-shard
  count, pad rows contribute zero loss/gradients (pinned by
  appending zero pad rows to the gathered batch: loss/grads move
  by < tol).
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import model, model2, train
from combat.encounter.backend import HAS_JAX
from combat.encounter.env import Config

CFG = Config(allies=1, enemies=4, spells=4, max_rounds=60)
N = CFG.n_actors          # 5
FEAT, GLOB = 6, 3         # legacy obs/glob widths for the fixture
T, B = 4, 3
ATOL, RTOL = 2e-5, 1e-4

# Every key the flag-off flatten emits for this fixture (single-device
# path): obs/glob/amask + tok_* + actions/masks/logp/value + the
# ndim-2 team/done_before/learned rows + dest/dest_mask + ret/valid.
EXPECTED_KEYS = {
    "obs", "glob", "amask", "move", "spell", "target", "logp", "value",
    "team", "done_before", "learned",
    "move_mask", "spell_mask", "target_mask", "actor_mask",
    "dest", "dest_mask",
    "tok_actor", "tok_spell", "tok_summon", "tok_zone", "tok_global",
    "tok_actor_mask", "tok_spell_mask", "tok_zone_mask", "tok_class_ids",
    "ret", "valid",
}

LEARNED = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]], dtype=bool)
DONE_BEFORE = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]],
                       dtype=bool)


def _traj():
    rng = np.random.default_rng(7)
    actor_mask = rng.random((T, B, N)) < 0.8
    actor_mask[..., 0] = True
    traj = {
        "obs": (rng.normal(size=(T, B, N, FEAT)) * 0.3).astype(np.float32),
        "glob": (rng.normal(size=(T, B, GLOB)) * 0.3).astype(np.float32),
        "amask": np.ones((T, B, N), dtype=bool),
        "move": rng.integers(0, 3, size=(T, B, N)).astype(np.int32),
        "spell": rng.integers(0, 5, size=(T, B, N)).astype(np.int32),
        "target": rng.integers(0, N, size=(T, B, N)).astype(np.int32),
        "dest": rng.integers(0, 560, size=(T, B, N)).astype(np.int32),
        "logp": (rng.normal(size=(T, B, N)) * 0.2).astype(np.float32),
        "value": (rng.normal(size=(T, B)) * 0.3).astype(np.float32),
        "team": np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]],
                         dtype=np.int32),
        "learned": LEARNED.copy(),
        "done_before": DONE_BEFORE.copy(),
        "move_mask": np.ones((T, B, N, 3), dtype=bool),
        "spell_mask": np.ones((T, B, N, 5), dtype=bool),
        "target_mask": np.ones((T, B, N, 5, N), dtype=bool),
        "dest_mask": np.ones((T, B, N, 560), dtype=bool),
        "actor_mask": actor_mask,
        "phi": rng.random((T, B)).astype(np.float32),
        "phi_comp": rng.random((T, B, 4)).astype(np.float32),
        "winner": np.array([0, 1, 2], dtype=np.int32),
        "final_hp": np.array([[20.0, 0, 0, 0, 0],
                              [0, 20.0, 10.0, 10.0, 10.0],
                              [10.0, 10.0, 10.0, 10.0, 10.0]],
                             dtype=np.float32),
        "final_max_hp": np.full((B, N), 20.0, dtype=np.float32),
        "tok_actor": (rng.normal(size=(T, B, N, 42)) * 0.1).astype(np.float32),
        "tok_spell": (rng.normal(size=(T, B, N, 5, 59)) * 0.1).astype(np.float32),
        "tok_summon": (rng.normal(size=(T, B, N, 8)) * 0.1).astype(np.float32),
        "tok_zone": (rng.normal(size=(T, B, 8, 12)) * 0.1).astype(np.float32),
        "tok_global": (rng.normal(size=(T, B, 10)) * 0.1).astype(np.float32),
        "tok_actor_mask": actor_mask.copy(),
        "tok_spell_mask": np.ones((T, B, N * 5), dtype=bool),
        "tok_zone_mask": np.zeros((T, B, 8), dtype=bool),
        "tok_class_ids": np.zeros((T, B), dtype=np.int32),
    }
    return traj


def _valid_flat(traj):
    return ((~traj["done_before"]) & traj["learned"]).reshape(-1)


def _pmap_traj():
    base = _traj()
    D = 2
    out = {k: np.broadcast_to(v[None], (D,) + v.shape).copy()
           for k, v in base.items()}
    # Device 1: far fewer active rows (ragged shards) + distinct obs,
    # so a cross-device mix or a wrong uniform width both move numbers.
    out["learned"][1] = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]],
                                 dtype=bool)
    out["obs"][1] += np.float32(1.0)
    return out


def _pad_rows(batch, n_pad=2):
    out = {}
    for k, v in batch.items():
        arr = np.asarray(v)
        pad = np.zeros((n_pad,) + arr.shape[1:], dtype=arr.dtype)
        out[k] = np.concatenate([arr, pad], axis=0)
    return out


class FlagOffShapesTest(unittest.TestCase):
    def test_parser_defaults_off(self):
        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertFalse(args.gather_active)
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--gather-active"])
        self.assertTrue(args.gather_active)

    def test_flag_off_shapes_and_key_set_unchanged(self):
        traj = _traj()
        batch = train.prepare_batch(traj, CFG)
        self.assertEqual(set(batch), EXPECTED_KEYS)
        for k, v in batch.items():
            self.assertEqual(np.asarray(v).shape[0], T * B, k)
        self.assertEqual(int(np.asarray(batch["valid"]).sum()),
                         int(_valid_flat(traj).sum()))


class GatherSingleTest(unittest.TestCase):
    def test_every_key_gathered_exactly_and_n_valid(self):
        traj = _traj()
        ref = train.prepare_batch(traj, CFG)
        gath = train.prepare_batch(traj, CFG, gather_active=True)
        valid = _valid_flat(traj)
        idx = np.flatnonzero(valid)
        self.assertEqual(set(gath), EXPECTED_KEYS)
        for k in EXPECTED_KEYS:
            self.assertEqual(np.asarray(gath[k]).shape[0], idx.size, k)
            np.testing.assert_array_equal(
                np.asarray(gath[k]), np.asarray(ref[k])[idx], err_msg=k)
        self.assertTrue(np.all(np.asarray(gath["valid"])))
        self.assertNotIn("phi", gath)
        self.assertNotIn("phi_comp", gath)

    def test_returns_identical_gathered_vs_padded_both_paths(self):
        traj = _traj()
        valid = _valid_flat(traj)
        for pbrs in (False, True):
            ref = train.prepare_batch(traj, CFG, pbrs=pbrs)
            gath = train.prepare_batch(traj, CFG, pbrs=pbrs,
                                       gather_active=True)
            np.testing.assert_array_equal(
                np.asarray(gath["ret"]),
                np.asarray(ref["ret"])[valid], err_msg=f"pbrs={pbrs}")

    def test_zero_valid_is_exact_dense_empty(self):
        traj = _traj()
        traj["learned"][:] = False
        gath = train.prepare_batch(traj, CFG, gather_active=True)
        self.assertEqual(np.asarray(gath["obs"]).shape, (0, N, FEAT))
        self.assertEqual(np.asarray(gath["valid"]).shape, (0,))

    def test_non_per_row_leaf_refused(self):
        with self.assertRaisesRegex(ValueError, "not per-row"):
            train._gather_active_batch({
                "valid": np.array([True, False]),
                "obs": np.zeros((2, 3), dtype=np.float32),
                "bogus": np.zeros((5,), dtype=np.float32),
            })


@unittest.skipUnless(HAS_JAX, "jax backend required for loss/grad pins")
class GatherLossGradTest(unittest.TestCase):
    def _check(self, params, token_model):
        import jax
        traj = _traj()
        ref = train.prepare_batch(traj, CFG)
        gath = train.prepare_batch(traj, CFG, gather_active=True)
        loss_fn = train.make_loss(CFG, ent_coef=0.02,
                                  token_model=token_model)

        def lg(batch):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                params, batch)
            return float(loss), {k: float(v) for k, v in aux.items()}, grads

        loss_r, aux_r, grads_r = lg(ref)
        loss_g, aux_g, grads_g = lg(gath)
        self.assertAlmostEqual(loss_r, loss_g, delta=ATOL + RTOL * abs(loss_r))
        for k in ("pg", "vf", "entropy"):
            self.assertAlmostEqual(aux_r[k], aux_g[k],
                                   delta=ATOL + RTOL * abs(aux_r[k]), msg=k)
        for path, (a, b) in enumerate(zip(
                jax.tree_util.tree_leaves(grads_r),
                jax.tree_util.tree_leaves(grads_g))):
            np.testing.assert_allclose(
                np.asarray(b), np.asarray(a), atol=ATOL, rtol=RTOL,
                err_msg=f"grad leaf {path}")
        # Shard-pad rows (zero fields, valid=False) contribute zero.
        loss_p, aux_p, grads_p = lg(_pad_rows(gath))
        self.assertAlmostEqual(loss_g, loss_p, delta=ATOL + RTOL * abs(loss_g))
        for k in ("pg", "vf", "entropy"):
            self.assertAlmostEqual(aux_g[k], aux_p[k],
                                   delta=ATOL + RTOL * abs(aux_g[k]), msg=k)
        for path, (a, b) in enumerate(zip(
                jax.tree_util.tree_leaves(grads_g),
                jax.tree_util.tree_leaves(grads_p))):
            np.testing.assert_allclose(
                np.asarray(b), np.asarray(a), atol=ATOL, rtol=RTOL,
                err_msg=f"padded grad leaf {path}")

    def test_legacy_loss_and_grads_equal_padded_reference(self):
        import jax
        params = model.init_params(jax.random.PRNGKey(0), FEAT, GLOB, CFG,
                                   hidden=8, layers=1)
        self._check(params, token_model=False)

    def test_token_loss_and_grads_equal_padded_reference(self):
        import jax
        params = model2.init_params(jax.random.PRNGKey(0), CFG,
                                    d_model=32, layers=1)
        self._check(params, token_model=True)

    def test_token_pbrs_loss_equal_padded_reference(self):
        # Combined threading: tok_* gathered rows + PBRS-GAE ret
        # (computed pre-gather) through the token loss, loss only.
        import jax
        params = model2.init_params(jax.random.PRNGKey(0), CFG,
                                    d_model=32, layers=1)
        traj = _traj()
        loss_fn = train.make_loss(CFG, ent_coef=0.02, token_model=True)
        ref = train.prepare_batch(traj, CFG, pbrs=True)
        gath = train.prepare_batch(traj, CFG, pbrs=True, gather_active=True)
        loss_r, _ = loss_fn(params, ref)
        loss_g, _ = loss_fn(params, gath)
        self.assertAlmostEqual(float(loss_r), float(loss_g),
                               delta=ATOL + RTOL * abs(float(loss_r)))


class GatherPmapTest(unittest.TestCase):
    def test_max_pad_width_counts_and_zero_pads(self):
        traj = _pmap_traj()
        ref = train.prepare_batch(traj, CFG)
        gath = train.prepare_batch(traj, CFG, gather_active=True)
        valid = ((~traj["done_before"]) & traj["learned"]).reshape(2, -1)
        counts = valid.sum(axis=1)
        self.assertNotEqual(int(counts[0]), int(counts[1]))  # ragged pin
        width = int(counts.max())
        self.assertEqual(set(gath), set(ref))
        for k in ref:
            self.assertEqual(np.asarray(gath[k]).shape[:2], (2, width), k)
        np.testing.assert_array_equal(
            np.asarray(gath["valid"]).sum(axis=1), counts)
        for d in range(2):
            idx = np.flatnonzero(valid[d])
            self.assertEqual(idx.size, int(counts[d]))
            for k in ref:
                got = np.asarray(gath[k])[d]
                np.testing.assert_array_equal(
                    got[:idx.size], np.asarray(ref[k])[d][idx],
                    err_msg=f"{k} device {d}")
                if idx.size < width:
                    # Pad rows: zero in every field (valid=False),
                    # hence exactly zero loss contribution (loss-level
                    # pin is GatherLossGradTest._check via _pad_rows).
                    self.assertTrue(np.all(got[idx.size:] == 0), (k, d))

    def test_pmap_returns_identical_both_paths(self):
        traj = _pmap_traj()
        valid = ((~traj["done_before"]) & traj["learned"]).reshape(2, -1)
        for pbrs in (False, True):
            ref = train.prepare_batch(traj, CFG, pbrs=pbrs)
            gath = train.prepare_batch(traj, CFG, pbrs=pbrs,
                                       gather_active=True)
            for d in range(2):
                idx = np.flatnonzero(valid[d])
                np.testing.assert_array_equal(
                    np.asarray(gath["ret"])[d, :idx.size],
                    np.asarray(ref["ret"])[d][idx],
                    err_msg=f"pbrs={pbrs} device={d}")


if __name__ == "__main__":
    unittest.main()
