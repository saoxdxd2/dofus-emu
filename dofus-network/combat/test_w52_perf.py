"""w52-perf pins: semantics-preserving waste cuts in the train hot path.

Each test pins one applied fix against the exact pre-fix behaviour on
the same fixture (bit-identical arrays / row values), so a future
change that silently moves actions, gradients or metrics fails here:

* token-mode rollouts never call `observe` (the token loss reads only
  `tok_*`); the stamped zero twin keeps the live shapes, and legacy
  rollouts still observe (patched-to-raise control: legacy must fail,
  token must not). The legacy-body enemy/done-row observe is NOT
  skipped -- it is load-bearing there (batched scan: the policy
  forward/sample runs for every board every micro-step and its RNG
  draw is stored as the row's logp; per-board skipping is impossible
  without restructuring the legacy body into the unified collector,
  audit finding 2). Unified token mode gets the same skip.
* `_phi_and_components` (one pooled compute) == the old
  `_phi_from_state` + `_phi_components_from_state` pair, exactly.
* an empirical opponent with zero usable-kit coverage downgrades to
  heuristic in `train()` (the blend would pick heuristic on every
  actor anyway -- pinned at the `_opponent_actions` level too), so
  the empirical leg is computed zero times; overlapping coverage
  stays empirical (control).
* per-step minibatch gathers == whole-batch permute + slice, exact,
  on both the single-device (pad_tail on/off) and pmap paths.
* metrics reductions: `_cast_rate` == the old full-trajectory numpy
  formula; `_segment_win_rates_np` == `_segment_win_rates`; and a
  flag-off `train()` row's counts/rates/cast_rate match the old
  numpy derivations from the captured trajectory exactly.

Skipped with evidence (no pin, by design): chunk-loop early-exit
syncs (removing them forfeits the early exit or moves the reported
`sim_steps` -- audit finding 11, <2%), phi stamps flag-off (the
trajectory carries the keys unconditionally; `test_padback` pins
their presence), acting-row opponent slicing and the empirical
leg's internal `action_masks` recompute (both live in
`heuristic.py`/`opponent_empirical.py`, outside this wave's
write-set).
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import env, model, model2, train

NEEDS_JAX = unittest.skipUnless(
    enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
    "needs the jax backend (CPU jax is enough)")

PACK = Path("/home/sao/kaggle-out/regenwave3/packs2/enc_iop_default.npz")
PACKS_OK = PACK.is_file()
PACK_SKIP = unittest.skipUnless(PACKS_OK, "packs2 iop fixture absent")


def _old_cast_rate(traj, spells):
    spell = np.asarray(traj["spell"]).reshape(-1)
    actor = np.asarray(traj["actor_mask"]).reshape(-1)
    if actor.sum() == 0:
        return 0.0
    return float(((spell < spells) & actor).sum() / actor.sum())


def _raising_observe(*_a, **_k):
    raise AssertionError("observe called where the perf fix must skip it")


@PACK_SKIP
@NEEDS_JAX
class TokenObserveSkipTest(unittest.TestCase):
    """Token rollouts stamp a zero observe twin; legacy still observes."""

    def _setup(self):
        tables, spec = train.load_encounters(PACK, 4)
        train._inject_token_static_tables(tables, spec, PACK)
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2)
        state0 = env.initial_state(spec, tables, cfg)
        return cfg, tables, state0

    def test_token_rollout_never_observes_and_matches(self):
        import jax

        cfg, tables, state0 = self._setup()
        params = model2.init_params(jax.random.PRNGKey(0), cfg,
                                    d_model=32, layers=2)
        roll, _c, _p = train.make_rollout(cfg, 3, opponent="self",
                                          token_model=True)
        want = roll(params, state0, tables, jax.random.PRNGKey(0))
        with mock.patch.object(train, "observe", _raising_observe):
            got = roll(params, state0, tables, jax.random.PRNGKey(0))
        for key in ("move", "spell", "target", "logp", "value", "phi",
                    "phi_comp", "winner"):
            np.testing.assert_array_equal(np.asarray(got[key]),
                                          np.asarray(want[key]),
                                          err_msg=key)
        # The dead legacy twin is all-zero at the live shapes.
        self.assertEqual(np.asarray(got["obs"]).shape,
                         np.asarray(want["obs"]).shape)
        self.assertTrue(np.all(np.asarray(got["obs"]) == 0))
        self.assertTrue(np.all(np.asarray(got["glob"]) == 0))
        self.assertTrue(np.all(~np.asarray(got["amask"])))
        self.assertEqual(tuple(got["tok_actor"].shape[2:]),
                         tuple(want["tok_actor"].shape[2:]))

    def test_legacy_rollout_still_observes(self):
        import jax

        cfg, tables, state0 = self._setup()
        obs0, glob0, _ = env.observe(state0, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                                   glob0.shape[-1], cfg, hidden=32,
                                   layers=2)
        roll, _c, _p = train.make_rollout(cfg, 3, opponent="self",
                                          token_model=False)
        with mock.patch.object(train, "observe", _raising_observe):
            with self.assertRaises(AssertionError):
                roll(params, state0, tables, jax.random.PRNGKey(0))

    def test_unified_token_rollout_never_observes(self):
        import jax

        tables, spec = train.load_encounters(PACK, 4)
        train._inject_token_static_tables(tables, spec, PACK)
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2,
                         sequential_casts=True)
        state0 = env.initial_state(spec, tables, cfg)
        params = model2.init_params(jax.random.PRNGKey(0), cfg,
                                    d_model=32, layers=2)
        _r, chunked, _p = train.make_rollout(
            cfg, 99, opponent="self", token_model=True, unified=True,
            horizon=4, pbrs=True)
        with mock.patch.object(train, "observe", _raising_observe):
            traj = chunked(params, state0, tables, jax.random.PRNGKey(0),
                           reset_state=state0)
        self.assertEqual(tuple(traj["tok_actor"].shape), (4, 4, 5, 42))
        self.assertTrue(np.all(np.asarray(traj["obs"]) == 0))

    def test_observe_shapes_match_live_observe_variants(self):
        _cfg, tables, state0 = self._setup()
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2)

        def check(state, tbls, label):
            obs, glob, amask = env.observe(state, tbls, cfg)
            want = (tuple(obs.shape), tuple(glob.shape),
                    tuple(amask.shape))
            self.assertEqual(train._observe_shapes(state, tbls, cfg),
                             want, label)

        check(state0, tables, "pack")
        # Mech block absent -> spell width drops by 5.
        no_mech = {k: v for k, v in tables.items()
                   if k != env.MECH_TABLES[0]}
        check(state0, no_mech, "no_mech")
        # Summon block absent -> spell width drops by 3.
        no_summon = {k: v for k, v in tables.items()
                     if k not in env.SUMMON_TABLES}
        check(state0, no_summon, "no_summon")
        # cell_obs marker -> +5 own-cell block.
        import jax.numpy as jnp
        state_cell = dict(state0)
        state_cell["cell_obs"] = jnp.ones((state0["team"].shape[0],),
                                          dtype=jnp.int32)
        check(state_cell, tables, "cell_obs")


@PACK_SKIP
@NEEDS_JAX
class PhiSingleComputeTest(unittest.TestCase):
    """`_phi_and_components` == old pair, incl. done + erosion rows."""

    def test_phi_pair_identical_with_done_and_erosion(self):
        import jax.numpy as jnp

        _tables, spec = train.load_encounters(PACK, 4)
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2)
        state = env.initial_state(spec, _tables, cfg)
        state = dict(state)
        state["done"] = jnp.asarray([True, False, True, False])
        for ero in (None, jnp.asarray(
                np.linspace(0.0, 3.0, 20, dtype=np.float32).reshape(4, 5))):
            st = dict(state)
            if ero is not None:
                st["erosion_total"] = ero
            phi_new, comp_new = train._phi_and_components(st, cfg)
            np.testing.assert_array_equal(
                np.asarray(phi_new),
                np.asarray(train._phi_from_state(st, cfg)))
            np.testing.assert_array_equal(
                np.asarray(comp_new),
                np.asarray(train._phi_components_from_state(st, cfg)))


class GatherEquivalenceTest(unittest.TestCase):
    """Per-step gathers == whole-batch permute + slice (exact)."""

    def _batch(self, rng):
        import jax.numpy as jnp

        return {
            "obs": jnp.asarray(rng.random((11, 2, 3), dtype=np.float32)),
            "valid": jnp.asarray(rng.random(11) < 0.7),
            "ret": jnp.asarray(rng.random(11, dtype=np.float32)),
            "actor_mask": jnp.asarray(rng.random((11, 2)) < 0.5),
        }

    @NEEDS_JAX
    def test_single_gather_matches_permute_slice(self):
        import jax
        import jax.numpy as jnp

        rng = np.random.default_rng(7)
        batch = self._batch(rng)
        perm = jnp.asarray(rng.permutation(11))
        shuffled = jax.tree_util.tree_map(lambda x: x[perm], batch)
        for pad in (False, True):
            for start in (0, 4, 8):
                old = train._slice_single_minibatch(
                    shuffled, start, 4, pad_tail=pad)
                new = train._slice_single_minibatch(
                    train._gather_batch_rows(batch, perm[start:start + 4]),
                    0, 4, pad_tail=pad)
                self.assertEqual(old.keys(), new.keys())
                for key in old:
                    np.testing.assert_array_equal(
                        np.asarray(old[key]), np.asarray(new[key]),
                        err_msg=f"{key} pad={pad} start={start}")

    @NEEDS_JAX
    def test_pmap_gather_matches_permute_slice(self):
        import jax.numpy as jnp

        rng = np.random.default_rng(11)
        batch = {
            "obs": jnp.asarray(rng.random((2, 11, 3), dtype=np.float32)),
            "ret": jnp.asarray(rng.random((2, 11), dtype=np.float32)),
        }
        perm = jnp.asarray(rng.permutation(11))
        for start in (0, 4, 8):
            old = train._slice_pmap_minibatch(
                train._permute_pmap_batch(batch, perm), start, 4)
            new = train._gather_pmap_minibatch(batch, perm[start:start + 4])
            for key in old:
                np.testing.assert_array_equal(np.asarray(old[key]),
                                              np.asarray(new[key]),
                                              err_msg=key)

    @NEEDS_JAX
    def test_scalar_leaf_passes_through(self):
        import jax.numpy as jnp

        batch = {"valid": jnp.ones((3,), dtype=bool),
                 "obs": jnp.zeros((3, 2)), "scalar": jnp.asarray(1.5)}
        out = train._gather_batch_rows(batch, jnp.asarray([2, 0]))
        self.assertEqual(float(np.asarray(out["scalar"])), 1.5)
        self.assertEqual(tuple(out["obs"].shape), (2, 2))


class MetricsEquivalenceTest(unittest.TestCase):
    """Device-side metrics reductions == the old numpy formulas."""

    @NEEDS_JAX
    def test_cast_rate_matches_old_formula(self):
        import jax.numpy as jnp

        rng = np.random.default_rng(3)
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2)
        traj = {"spell": jnp.asarray(rng.integers(0, 8, size=(7, 3, 5))),
                "actor_mask": jnp.asarray(rng.random((7, 3, 5)) < 0.4)}
        self.assertEqual(train._cast_rate(traj, cfg),
                         _old_cast_rate(traj, cfg.spells))
        empty = {"spell": traj["spell"],
                 "actor_mask": jnp.zeros((7, 3, 5), dtype=bool)}
        self.assertEqual(train._cast_rate(empty, cfg), 0.0)

    @NEEDS_JAX
    def test_segment_rates_np_matches_wrapper(self):
        import jax.numpy as jnp

        rng = np.random.default_rng(5)
        for shape in ((9, 4), (2, 9, 4)):
            sw = jnp.asarray(rng.integers(-1, 3, size=shape))
            se = jnp.asarray(rng.random(shape) < 0.3)
            boards = shape[-1] if len(shape) == 2 else shape[0] * shape[-1]
            for bm in (None, np.arange(boards) % 2 == 0):
                got = train._segment_win_rates_np(
                    np.asarray(sw), np.asarray(se), board_mask=bm)
                want = train._segment_win_rates(sw, se, board_mask=bm)
                self.assertEqual(got, want)


def _tiny_corpus(tmp):
    """S3-style tiny corpus plus spell_ids + monster 777 (empirical)."""
    B, N, S = 4, 2, 2
    data = {k: np.zeros((B, N, S), dtype=np.float32)
            for k in train.TABLE_KEYS}
    data["spell_ap"][:] = 1.0
    data["spell_damage"][:] = 10.0
    data["spell_rmax"][:] = 9.0
    data["spell_rmin"][:] = 1.0
    data["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
    data["spell_ally"] = np.zeros((B, N, S), dtype=bool)
    data["spell_ids"] = np.zeros((B, N, S), dtype=np.int32)
    data.update({
        "hp": np.full((B, N), 20.0, dtype=np.float32),
        "max_hp": np.full((B, N), 20.0, dtype=np.float32),
        "ap_max": np.full((B, N), 3.0, dtype=np.float32),
        "mp_max": np.full((B, N), 3.0, dtype=np.float32),
        "power": np.zeros((B, N), dtype=np.float32),
        "res": np.zeros((B, N, 5), dtype=np.float32),
        "dist": np.ones((B, N), dtype=np.float32),
        "initiative": np.zeros((B, N), dtype=np.float32),
        "alive": np.ones((B, N), dtype=bool),
        "first_team": np.zeros((B,), dtype=np.int32),
        "monster_id": np.array([[0, 777]] * B, dtype=np.int32),
    })
    corpus = Path(tmp) / "enc.npz"
    np.savez(corpus, **data)
    return corpus


def _run_train_capture(tmp, extra):
    captured = {}
    real_make = train.make_rollout

    def wrap(cfg, length, **kw):
        rollout_fn, chunked, pmap_chunked = real_make(cfg, length, **kw)
        captured["factory_kw"] = dict(kw)

        def wrapped_chunked(params, state0, tables, key, chunk=100,
                            reset_state=None):
            traj = chunked(params, state0, tables, key, chunk=chunk,
                           reset_state=reset_state)
            captured.setdefault("trajs", []).append({
                k: (np.asarray(traj[k]) if k != "team"
                    else np.asarray(traj[k]).shape)
                for k in ("winner", "final_round", "learned",
                          "done_before", "team", "spell", "actor_mask")
                if k in traj})
            return traj

        return rollout_fn, wrapped_chunked, pmap_chunked

    corpus = _tiny_corpus(tmp)
    args = train.build_parser().parse_args([
        "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
        "--samples", "4", "--iters", "1", "--epochs", "1",
        "--eval-every", "5", "--devices", "1",
        "--allies", "1", "--enemies", "1", "--spells", "2",
        "--max-rounds", "2", "--hidden", "8", "--layers", "1",
        "--seed", "3", "--report-json", str(Path(tmp) / "report.json"),
        *extra])
    with mock.patch.object(train, "make_rollout", wrap), \
            contextlib.redirect_stdout(io.StringIO()):
        train.train(args)
    report = json.loads((Path(tmp) / "report.json").read_text())
    return report["rows"], captured


@NEEDS_JAX
class EmpiricalDowngradeTest(unittest.TestCase):
    """Zero-coverage empirical downgrades to heuristic in train()."""

    def _kits_file(self, tmp, spells):
        path = Path(tmp) / "kits.json"
        path.write_text(json.dumps(
            {"777": {str(s): 1.0 for s in spells}}))
        return path

    def test_overlapping_kits_stay_empirical(self):
        with tempfile.TemporaryDirectory() as tmp:
            kits = self._kits_file(tmp, [0])  # offered spell_ids are 0
            _rows, captured = _run_train_capture(tmp, [
                "--opponent", "empirical", "--empirical-kits", str(kits)])
        self.assertEqual(captured["factory_kw"]["opponent"], "empirical")

    def test_disjoint_downgrade_and_flag_off_metrics(self):
        # The downgraded (disjoint-kits) run doubles as the
        # metrics-refactor pin: every flag-off row field must equal
        # the pre-refactor numpy derivation from the captured
        # trajectory, exactly.
        with tempfile.TemporaryDirectory() as tmp:
            kits = self._kits_file(tmp, [9999])  # offered spell_ids are 0
            rows, captured = _run_train_capture(tmp, [
                "--opponent", "empirical", "--empirical-kits", str(kits)])
        self.assertEqual(captured["factory_kw"]["opponent"], "heuristic")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(captured["trajs"]), 1)
        row, traj = rows[0], captured["trajs"][0]
        n_boards = traj["winner"].reshape(-1).size
        self.assertEqual(row["batch_steps"],
                         int(np.prod(traj["team"])))
        valid = (~traj["done_before"].reshape(-1)
                 & traj["learned"].reshape(-1))
        self.assertEqual(row["valid_steps"], int(valid.sum()))
        self.assertEqual(row["learned_steps"],
                         int(traj["learned"].sum()))
        self.assertEqual(row["done_steps"],
                         int(traj["done_before"].sum()))
        self.assertEqual(row["cast_rate"],
                         _old_cast_rate(traj, 2))
        self.assertEqual(row["rounds"],
                         float(traj["final_round"].reshape(-1).mean()))
        win = traj["winner"].reshape(-1)
        self.assertEqual(row["player_win"], float((win == 0).mean()))
        self.assertEqual(row["enemy_win"], float((win == 1).mean()))
        self.assertEqual(row["draw"], float((win == 2).mean()))
        self.assertEqual(n_boards, win.size)


if __name__ == "__main__":
    unittest.main()
