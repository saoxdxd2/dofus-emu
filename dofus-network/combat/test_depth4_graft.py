"""Depth grafting: a layers-2 checkpoint warm-starts a layers-4 trunk exactly.

`pad_depth` appends identity blocks at the end of the residual trunk (before the
heads). A block is pre-LN residual in both sub-blocks (`trunk` in model.py), so an
identity block is pinned by construction, not by hope: zero the OUTPUT projection
of each sub-block (`out` for attention, `mlp2` for the MLP, weights and biases)
and each residual branch contributes exactly zero for every input. The upstream
projections stay live (deterministic tiled identity) so the zeroed projections
receive nonzero gradient on the first training step -- a fully-zero block would
feed its output projections zero activations and could never wake up.

Each test pins the number a wrong implementation moves:

  construction  appended blocks: `out`/`mlp2` all-zero, `qkv`/`mlp1` live, shapes
                identical to a trained block, LN ones/zeros
  equivalence   2->4 (and 2->3, 2->6) forward is BIT-identical to the 2-layer
                forward -- move/spell/target logits and value, max abs diff 0.0 --
                on a synthetic tree and on the salvaged layers-2 `cra_default`
                checkpoint (skipped when that file is absent, e.g. in CI)
  refusal       shallower targets and a `from_layers` that disagrees with the
                block list refuse; equal depth returns the same blocks and the
                input tree is never mutated
  legacy draws  `init_params(layers=2)` is byte-identical to a hand-rolled replica
                of the legacy draw order, and `init_params(layers=4)` shares its
                encoders/first blocks with the layers-2 init (extra blocks are
                drawn after them, before the heads -- the draws the legacy init
                never had, so only the heads shift)
  train path    `_pad_init_depth` grafts a payload to the requested depth so the
                strict `_check_init_geometry` accepts it; equal depth is
                unchanged, deeper refuses in both helpers, the depth graft
                composes with the observation padder, `--layers` defaults to 2,
                and a grafted checkpoint survives a pickle round-trip
  gradient      (jax only) the appended blocks' `out`/`mlp2` weights receive
                nonzero gradient -- the grafted depth can actually learn

Runs on either backend for the numpy-shaped tests; the fresh-init and gradient
tests need the jax random/grad stream and skip themselves without it.
"""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import env, model, train

SALVAGED_CRA = Path("/home/sao/kaggle-out/backup-tmp/kernel-v2-output/"
                    "encounter_policy_cra_default.pkl")


def _small_params(seed=7, hidden=8, layers=2, feat=49, glob=9, head=5, actors=3):
    """A complete forward-able param tree with hand-checkable shapes."""
    rng = np.random.default_rng(seed)

    def dense(fan_in, fan_out, scale=0.3):
        return (rng.normal(size=(fan_in, fan_out)).astype(np.float32) * scale,
                rng.normal(size=(fan_out,)).astype(np.float32) * 0.1)

    def ln():
        return (np.ones((hidden,), dtype=np.float32)
                + rng.normal(size=(hidden,)).astype(np.float32) * 0.1,
                rng.normal(size=(hidden,)).astype(np.float32) * 0.1)

    return {
        "enc1": dense(feat, hidden), "enc2": dense(hidden, hidden),
        "glob": dense(glob, hidden), "ln_in": ln(),
        "blocks": [{"ln1": ln(), "qkv": dense(hidden, 3 * hidden),
                    "out": dense(hidden, hidden), "ln2": ln(),
                    "mlp1": dense(hidden, 2 * hidden),
                    "mlp2": dense(2 * hidden, hidden)} for _ in range(layers)],
        "move": dense(hidden, 3), "spell": dense(hidden, head),
        "t_q": dense(hidden, hidden), "t_k": dense(hidden, hidden),
        "t_bias": rng.normal(size=(head, actors)).astype(np.float32) * 0.1,
        "value1": dense(2 * hidden, hidden), "value2": dense(hidden, 1),
    }


def _obs(seed=11, batch=8, actors=3, feat=49, glob=9):
    rng = np.random.default_rng(seed)
    obs = (rng.normal(size=(batch, actors, feat)).astype(np.float32) * 0.5)
    glob = (rng.normal(size=(batch, glob)).astype(np.float32) * 0.5)
    mask = np.ones((batch, actors), dtype=bool)
    mask[1, -1] = False
    mask[2, 0] = False
    return obs, glob, mask


def _forward(params, obs, glob, mask):
    xp = enc_backend.XP
    return model.forward(params, xp.asarray(obs), xp.asarray(glob),
                         xp.asarray(mask))


def _assert_tree_equal(case, got, want, path="params"):
    if isinstance(want, dict):
        case.assertEqual(set(got), set(want), path)
        for key in want:
            _assert_tree_equal(case, got[key], want[key], f"{path}.{key}")
    elif isinstance(want, (list, tuple)):
        case.assertEqual(len(got), len(want), path)
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_tree_equal(case, g, w, f"{path}[{i}]")
    else:
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want),
                                      err_msg=path)


def _to_numpy_tree(x):
    if isinstance(x, dict):
        return {k: _to_numpy_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_to_numpy_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_to_numpy_tree(v) for v in x)
    return np.asarray(x)


def _assert_forward_exact(case, want, got):
    case.assertEqual(set(got), set(want))
    for key in ("move", "spell", "target", "value"):
        w, g = np.asarray(want[key]), np.asarray(got[key])
        case.assertEqual(g.shape, w.shape, key)
        np.testing.assert_array_equal(g, w, err_msg=key)
        case.assertEqual(float(np.max(np.abs(g - w))), 0.0,
                         f"{key} max abs diff must be exactly 0")


class IdentityBlockTest(unittest.TestCase):
    def test_zero_output_projections_live_upstream_same_shapes(self):
        block = model.identity_block(8)
        trained = _small_params()["blocks"][0]
        self.assertEqual(set(block), set(trained))
        for key in trained:
            self.assertEqual(np.asarray(block[key][0]).shape,
                             np.asarray(trained[key][0]).shape, key)
            self.assertEqual(np.asarray(block[key][1]).shape,
                             np.asarray(trained[key][1]).shape, key)
        # The identity mechanism: each residual branch ends in an all-zero dense.
        for key in ("out", "mlp2"):
            self.assertFalse(np.any(np.asarray(block[key][0])), key)
            self.assertFalse(np.any(np.asarray(block[key][1])), key)
        # Upstream stays live, or the zeroed projections read zero activations
        # forever and the grafted depth is dead weight, not a warm start.
        for key in ("qkv", "mlp1"):
            self.assertTrue(np.any(np.asarray(block[key][0])), key)
        for key in ("ln1", "ln2"):
            np.testing.assert_array_equal(np.asarray(block[key][0]),
                                          np.ones(8, dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(block[key][1]),
                                          np.zeros(8, dtype=np.float32))
        # Each appended block owns fresh arrays (no shared mutable block).
        other = model.identity_block(8)
        self.assertIsNot(block["out"][0], other["out"][0])

    def test_pad_depth_forward_bit_identical(self):
        params = _small_params()
        obs, glob, mask = _obs()
        want = _forward(params, obs, glob, mask)
        for to_layers in (3, 4, 6):
            padded = model.pad_depth(params, 2, to_layers)
            self.assertEqual(len(padded["blocks"]), to_layers)
            _assert_forward_exact(self, want, _forward(padded, obs, glob, mask))

    def test_pad_depth_preserves_existing_and_never_mutates(self):
        params = _small_params()
        padded = model.pad_depth(params, 2, 4)
        self.assertEqual(len(params["blocks"]), 2)          # input untouched
        self.assertIsNot(padded["blocks"], params["blocks"])
        for old, kept in zip(params["blocks"], padded["blocks"][:2]):
            _assert_tree_equal(self, kept, old)
        for key in params:
            if key != "blocks":
                _assert_tree_equal(self, padded[key], params[key], key)

    def test_equal_depth_unchanged_and_refusals(self):
        params = _small_params()
        same = model.pad_depth(params, 2, 2)
        self.assertEqual(len(same["blocks"]), 2)
        _assert_tree_equal(self, same, params)
        with self.assertRaises(ValueError):                  # shallower target
            model.pad_depth(params, 2, 1)
        with self.assertRaises(ValueError):                  # from_layers lies
            model.pad_depth(params, 3, 4)
        with self.assertRaises(ValueError):                  # negative depth
            model.pad_depth(params, -1, 4)
        bad_block = dict(params["blocks"][0])
        bad_block["out"] = (np.zeros((4, 8), dtype=np.float32),
                            np.zeros(8, dtype=np.float32))
        bad = {**params, "blocks": [bad_block, params["blocks"][1]]}
        with self.assertRaises(ValueError):                  # width mismatch
            model.pad_depth(bad, 2, 4)


@unittest.skipUnless(SALVAGED_CRA.exists(),
                     "salvaged checkpoint absent (CI): synthetic proof above stands")
class SalvagedCheckpointTest(unittest.TestCase):
    def test_cra_default_2_to_4_forward_bit_identical(self):
        with SALVAGED_CRA.open("rb") as fh:
            payload = pickle.load(fh)
        self.assertEqual(int(payload["layers"]), 2)
        self.assertEqual(int(payload["hidden"]), 96)
        params = payload["params"]
        self.assertEqual(len(params["blocks"]), 2)
        actors = int(params["t_bias"].shape[1])
        obs, glob, mask = _obs(seed=49, actors=actors,
                               feat=int(payload["feat_dim"]),
                               glob=int(payload["global_dim"]))
        want = _forward(params, obs, glob, mask)
        padded = model.pad_depth(params, 2, 4)
        self.assertEqual(len(padded["blocks"]), 4)
        for block in padded["blocks"][2:]:
            self.assertFalse(np.any(np.asarray(block["out"][0])))
            self.assertFalse(np.any(np.asarray(block["mlp2"][0])))
        _assert_forward_exact(self, want, _forward(padded, obs, glob, mask))


def _legacy_expected(key, feat, glob_dim, cfg, hidden, layers):
    """`init_params` rebuilt draw-by-draw in the legacy order (encoders, ln_in,
    blocks, heads, value; dest last only when requested). Written from the
    pre-graft contract: any reordering/dropping of a draw in `init_params`
    moves a number here."""
    keys = iter(model.random.split(key, 64))
    p = {"enc1": model.dense(next(keys), feat, hidden),
         "enc2": model.dense(next(keys), hidden, hidden),
         "glob": model.dense(next(keys), glob_dim, hidden),
         "ln_in": model._ln_init(next(keys), hidden), "blocks": []}
    for _ in range(layers):
        p["blocks"].append({
            "ln1": model._ln_init(next(keys), hidden),
            "qkv": model.dense(next(keys), hidden, 3 * hidden),
            "out": model.dense(next(keys), hidden, hidden),
            "ln2": model._ln_init(next(keys), hidden),
            "mlp1": model.dense(next(keys), hidden, 2 * hidden),
            "mlp2": model.dense(next(keys), 2 * hidden, hidden)})
    p["move"] = model.dense(next(keys), hidden,
                            getattr(cfg, "n_moves", getattr(cfg, "moves", 3)))
    p["spell"] = model.dense(next(keys), hidden, cfg.n_spells)
    p["t_q"] = model.dense(next(keys), hidden, hidden)
    p["t_k"] = model.dense(next(keys), hidden, hidden)
    p["t_bias"] = enc_backend.XP.zeros((cfg.n_spells, cfg.n_actors),
                                       dtype=enc_backend.XP.float32)
    p["value1"] = model.dense(next(keys), 2 * hidden, hidden)
    p["value2"] = model.dense(next(keys), hidden, 1, scale=1.0)
    return p


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax random stream")
class FreshInitTest(unittest.TestCase):
    def test_layers2_draws_match_legacy_order_byte_identical(self):
        import jax
        cfg = env.Config(allies=1, enemies=1, spells=2)
        key = jax.random.PRNGKey(1234)
        got = model.init_params(key, 13, 4, cfg, hidden=8, layers=2)
        _assert_tree_equal(self, got, _legacy_expected(key, 13, 4, cfg, 8, 2))

    def test_layers4_shares_prefix_and_only_heads_shift(self):
        import jax
        cfg = env.Config(allies=1, enemies=1, spells=2)
        key = jax.random.PRNGKey(99)
        p2 = model.init_params(key, 13, 4, cfg, hidden=8, layers=2)
        p4 = model.init_params(key, 13, 4, cfg, hidden=8, layers=4)
        self.assertEqual(len(p4["blocks"]), 4)
        for name in ("enc1", "enc2", "glob", "ln_in"):
            _assert_tree_equal(self, p4[name], p2[name], name)
        for i in range(2):
            _assert_tree_equal(self, p4["blocks"][i], p2["blocks"][i],
                               f"blocks[{i}]")
        # The two extra blocks consume draws before the heads, so a fresh
        # depth-4 init is a different network from a depth-2 init -- unlike a
        # grafted one, it is not output-equivalent, and must not be expected to be.
        self.assertFalse(np.array_equal(np.asarray(p4["spell"][0]),
                                        np.asarray(p2["spell"][0])))


class TrainDepthGraftTest(unittest.TestCase):
    def _payload(self):
        return {"params": _small_params(), "hidden": 8, "layers": 2,
                "heads": 4, "feat_dim": 49, "global_dim": 9}

    def test_pad_init_depth_accepted_by_geometry_check(self):
        payload = self._payload()
        padded = train._pad_init_depth(payload, 4)
        self.assertEqual(padded["layers"], 4)
        self.assertEqual(len(padded["params"]["blocks"]), 4)
        self.assertEqual(
            train._check_init_geometry(padded, 8, 4, 5), (8, 4, 5))
        # The strict check still refuses the ungrafted payload at depth 4:
        # acceptance comes from the graft, not from a loosened gate.
        with self.assertRaises(ValueError):
            train._check_init_geometry(payload, 8, 4, 5)
        # Input payload not mutated.
        self.assertEqual(payload["layers"], 2)
        self.assertEqual(len(payload["params"]["blocks"]), 2)

    def test_equal_unchanged_and_deeper_refused(self):
        payload = self._payload()
        same = train._pad_init_depth(payload, 2)
        self.assertEqual(same["layers"], 2)
        _assert_tree_equal(self, same["params"], payload["params"])
        train._check_init_geometry(same, 8, 2, 5)
        with self.assertRaises(ValueError):
            train._pad_init_depth(payload, 1)
        with self.assertRaises(ValueError):
            train._check_init_geometry(payload, 8, 1, 5)

    def test_depth_graft_composes_with_observation_pad(self):
        payload = self._payload()
        grafted = train._pad_init_depth(payload, 4)
        widened = train._pad_init_observation(grafted, 67, 13)
        self.assertEqual(tuple(widened["params"]["enc1"][0].shape), (67, 8))
        self.assertEqual(len(widened["params"]["blocks"]), 4)
        train._check_init_geometry(widened, 8, 4, 5)

    def test_layers_flag_defaults_2_and_overrides(self):
        parser = train.build_parser()
        self.assertEqual(parser.parse_args(["--data", "x.npz"]).layers, 2)
        self.assertEqual(
            parser.parse_args(["--data", "x.npz", "--layers", "4"]).layers, 4)

    def test_grafted_checkpoint_pickle_round_trip(self):
        payload = self._payload()
        grafted = train._pad_init_depth(payload, 4)
        # Mirror train's checkpoint(): params leave as numpy arrays.
        saved = {**grafted, "params": _to_numpy_tree(grafted["params"])}
        obs, glob, mask = _obs()
        want = _forward(payload["params"], obs, glob, mask)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "grafted.pkl"
            with path.open("wb") as fh:
                pickle.dump(saved, fh)
            with path.open("rb") as fh:
                loaded = pickle.load(fh)
        self.assertEqual(loaded["layers"], 4)
        self.assertEqual(len(loaded["params"]["blocks"]), 4)
        _assert_tree_equal(self, loaded["params"], saved["params"])
        train._check_init_geometry(loaded, 8, 4, 5)
        _assert_forward_exact(self, want,
                              _forward(loaded["params"], obs, glob, mask))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs jax gradients")
class IdentityGradientTest(unittest.TestCase):
    def test_appended_output_projections_receive_gradient(self):
        import jax
        import jax.numpy as jnp
        obs, glob, mask = _obs()
        padded = model.pad_depth(_small_params(), 2, 4)
        params = jax.tree_util.tree_map(jnp.asarray, padded)
        o, g, m = jnp.asarray(obs), jnp.asarray(glob), jnp.asarray(mask)

        def loss(p):
            out = model.forward(p, o, g, m)
            return jnp.sum(out["move"]) + jnp.sum(out["spell"]) \
                + jnp.sum(out["target"]) + jnp.sum(out["value"])

        grads = jax.grad(loss)(params)
        for i in (2, 3):
            self.assertTrue(np.any(np.asarray(grads["blocks"][i]["out"][0])),
                            f"blocks[{i}] out grad must be nonzero")
            self.assertTrue(np.any(np.asarray(grads["blocks"][i]["mlp2"][0])),
                            f"blocks[{i}] mlp2 grad must be nonzero")


if __name__ == "__main__":
    unittest.main()
