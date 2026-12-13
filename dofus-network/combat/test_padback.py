"""Pad-back truncation under `--gather-active` (w50-padback).

`make_rollout.chunked`/`pmap_chunked` pad the collected chunks back
to the full rollout `length` (seq T=1200 / team T=120) with
`done_before=1` rows. Flag OFF keeps that pad byte-identical. Flag ON
(the gate `make_rollout(..., gather_active=...)`, threaded by
`train()` from `--gather-active`, resolving from `cfg.gather_active`
when omitted) pads back only to the next chunk-multiple
(`_padback_length`), so the synthetic tail -- dropped by
`prepare_batch`'s gather anyway -- is never stacked, flattened or
GAE-scanned.

Equivalence bar pinned here, field-for-field exact (no tolerance):
the gathered (valid-row) batch from a truncated trajectory equals
(a) the gathered batch from the same trajectory at full pad, and
(b) the flag-off flat batch indexed by `valid`, across the legacy
terminal path, the PBRS GAE path (team and sequential gamma), the
pmap `[D,T,B]` path, and token trajectories (real token rollout when
the packs2 fixture is present; a synthetic `tok_*` trajectory
otherwise/always -- see SyntheticTokenTruncationTest). Exactness is
structural: trailing pad rows are done rows, and a done row resets
the reverse GAE carry to the scan's initial carry, so removing them
cannot move any collected row's delta, discount or terminal
injection; legacy ret is a per-row terminal broadcast.

The fixed-length `rollout` and the state-only eval chunked rollouts
have no pad-back (full scan / no trajectory) and are out of scope by
construction -- nothing here asserts on them.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from combat.encounter import env, train
from combat.encounter.backend import HAS_JAX

LENGTH, CHUNK, B = 12, 4, 2


def _setup(hp=6.0, sequential=False):
    """Tiny lethal boards (die inside the first chunk) -- the fixture
    shape used by test_pbrs/test_train_warmstart rollout tests."""
    import jax
    import jax.numpy as jnp
    from combat.encounter import model

    Nb, N, S = B, 2, 2
    tables = {k: np.zeros((Nb, N, S), dtype=np.float32)
              for k in train.TABLE_KEYS}
    tables["spell_ap"][:] = 1.0
    tables["spell_damage"][:] = 10.0
    tables["spell_rmax"][:] = 9.0
    tables["spell_ally"] = np.zeros((Nb, N, S), dtype=bool)
    tables["spell_element"] = np.zeros((Nb, N, S), dtype=np.int32)
    spec = {
        "hp": np.full((Nb, N), hp, dtype=np.float32),
        "max_hp": np.full((Nb, N), hp, dtype=np.float32),
        "ap_max": np.full((Nb, N), 3.0, dtype=np.float32),
        "mp_max": np.full((Nb, N), 3.0, dtype=np.float32),
        "power": np.zeros((Nb, N), dtype=np.float32),
        "res": np.zeros((Nb, N, 5), dtype=np.float32),
        "dist": np.ones((Nb, N), dtype=np.float32),
        "initiative": np.zeros((Nb, N), dtype=np.float32),
        "alive": np.ones((Nb, N), dtype=bool),
        "first_team": np.zeros((Nb,), dtype=np.int32),
    }
    cfg = env.Config(allies=1, enemies=1, spells=2, max_rounds=4,
                     sequential_casts=sequential)
    tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
    spec_j = {k: jnp.asarray(v) for k, v in spec.items()}
    state0 = env.initial_state(spec_j, tables_j, cfg)
    obs0, glob0, _ = env.observe(state0, tables_j, cfg)
    params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                               glob0.shape[-1], cfg, hidden=8, layers=0)
    return cfg, params, state0, tables_j


def _cfg_gather_on(cfg):
    # Config is frozen with no gather_active field: the cfg-attr gate
    # is exercised via object.__setattr__ (the production path threads
    # the explicit make_rollout kwarg from train() instead).
    object.__setattr__(cfg, "gather_active", True)
    return cfg


def _assert_batch_exact(case, got, want, msg=""):
    case.assertEqual(set(got), set(want), msg)
    for k in want:
        np.testing.assert_array_equal(
            np.asarray(got[k]), np.asarray(want[k]),
            err_msg=f"{msg} key={k}")


def _assert_gathered_eq_flagoff(case, gathered, flagoff_batch, msg=""):
    """gathered == flagoff rows at valid indices (single-device)."""
    idx = np.flatnonzero(np.asarray(flagoff_batch["valid"]).reshape(-1))
    _assert_batch_exact(
        case, gathered,
        {k: np.asarray(v)[idx] for k, v in flagoff_batch.items()},
        msg)


class PadbackLengthHelperTest(unittest.TestCase):
    def test_flag_off_always_full_length(self):
        for sim in (0, 4, 5, 8, 11, 12):
            self.assertEqual(
                train._padback_length(sim, LENGTH, CHUNK, False), LENGTH)

    def test_flag_on_next_chunk_multiple_capped_at_length(self):
        cases = {4: 4, 5: 8, 8: 8, 9: 12, 11: 12, 12: 12}
        for sim, want in cases.items():
            self.assertEqual(
                train._padback_length(sim, LENGTH, CHUNK, True), want,
                f"sim={sim}")
        self.assertEqual(train._padback_length(100, 1200, 100, True), 100)
        self.assertEqual(train._padback_length(101, 1200, 100, True), 200)
        self.assertLessEqual(train._padback_length(1199, 1200, 100, True),
                             1200)

    def test_flag_on_nonpositive_chunk_falls_back_to_full(self):
        self.assertEqual(train._padback_length(5, LENGTH, 0, True), LENGTH)


@unittest.skipUnless(HAS_JAX, "jax backend required for rollout pins")
class FlagOffUnchangedTest(unittest.TestCase):
    def test_flag_off_pads_to_full_length_with_done_rows(self):
        import jax
        cfg, params, state0, tables_j = _setup()
        _, chunked, _ = train.make_rollout(cfg, LENGTH, opponent="heuristic")
        traj = chunked(params, state0, tables_j, jax.random.PRNGKey(3),
                       chunk=CHUNK)
        sim = int(np.asarray(traj["sim_steps"]))
        self.assertLess(sim, LENGTH)  # fixture really exits early
        self.assertEqual(np.asarray(traj["team"]).shape, (LENGTH, B))
        self.assertEqual(np.asarray(traj["phi"]).shape, (LENGTH, B))
        self.assertEqual(np.asarray(traj["phi_comp"]).shape, (LENGTH, B, 4))
        # Synthetic tail: done_before=1, learned=False, phi zero --
        # the invariant the truncating path relies on.
        self.assertTrue(np.all(np.asarray(traj["done_before"])[sim:]))
        self.assertFalse(np.any(np.asarray(traj["learned"])[sim:]))
        self.assertTrue(np.all(np.asarray(traj["phi"])[sim:] == 0))
        self.assertTrue(np.all(np.asarray(traj["phi_comp"])[sim:] == 0))
        batch = train.prepare_batch(traj, cfg)
        self.assertEqual(np.asarray(batch["obs"]).shape[0], LENGTH * B)


@unittest.skipUnless(HAS_JAX, "jax backend required for rollout pins")
class TruncatedRolloutEquivalenceTest(unittest.TestCase):
    """Real chunked rollouts: trunc vs full-pad gathered vs flag-off."""

    def _both(self, sequential=False, via_kwarg=False):
        import jax
        cfg, params, state0, tables_j = _setup(sequential=sequential)
        key = jax.random.PRNGKey(3)
        _, chunked_off, _ = train.make_rollout(
            cfg, LENGTH, opponent="heuristic")
        traj_full = chunked_off(params, state0, tables_j, key, chunk=CHUNK)
        if via_kwarg:
            _, chunked_on, _ = train.make_rollout(
                cfg, LENGTH, opponent="heuristic", gather_active=True)
        else:
            _cfg_gather_on(cfg)
            _, chunked_on, _ = train.make_rollout(
                cfg, LENGTH, opponent="heuristic")
        traj_trunc = chunked_on(params, state0, tables_j, key, chunk=CHUNK)
        return cfg, traj_full, traj_trunc

    def _check_equivalence(self, sequential):
        cfg, traj_full, traj_trunc = self._both(sequential=sequential)
        sim = int(np.asarray(traj_full["sim_steps"]))
        self.assertLess(sim, LENGTH)
        # (1) truncated T: chunk-multiple, < full, == collected here
        # (collected is a chunk-multiple by loop construction).
        t_trunc = int(np.asarray(traj_trunc["team"]).shape[0])
        self.assertLess(t_trunc, LENGTH)
        self.assertEqual(t_trunc % CHUNK, 0)
        self.assertGreaterEqual(t_trunc, sim)
        self.assertLess(t_trunc, sim + CHUNK)
        self.assertEqual(int(np.asarray(traj_trunc["sim_steps"])), sim)
        for k in ("team", "obs", "glob", "amask", "logp", "value",
                  "phi", "phi_comp", "done_before", "learned",
                  "actor_mask"):
            self.assertEqual(int(np.asarray(traj_trunc[k]).shape[0]),
                             t_trunc, k)
        # Collected rows identical: phi/phi_comp stamped per collected
        # step, untouched by the shorter tail; absent pad rows cannot
        # resurrect (done rows carry phi=0 where present).
        for k in ("obs", "logp", "value", "phi", "phi_comp", "team",
                  "done_before", "learned"):
            np.testing.assert_array_equal(
                np.asarray(traj_trunc[k])[:sim],
                np.asarray(traj_full[k])[:sim], err_msg=k)
        done_trunc = np.asarray(traj_trunc["done_before"])
        self.assertTrue(np.all(np.asarray(traj_trunc["phi"])[done_trunc]
                               == 0))
        np.testing.assert_array_equal(np.asarray(traj_trunc["winner"]),
                                      np.asarray(traj_full["winner"]))
        np.testing.assert_array_equal(np.asarray(traj_trunc["final_hp"]),
                                      np.asarray(traj_full["final_hp"]))
        for pbrs in (False, True):
            ref_off = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                          gather_active=False)
            gath_full = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                            gather_active=True)
            gath_trunc = train.prepare_batch(traj_trunc, cfg, pbrs=pbrs,
                                             gather_active=True)
            tag = f"seq={sequential} pbrs={pbrs}"
            _assert_batch_exact(self, gath_trunc, gath_full, tag)
            _assert_gathered_eq_flagoff(self, gath_trunc, ref_off, tag)

    def test_legacy_and_pbrs_team_mode(self):
        self._check_equivalence(sequential=False)

    def test_legacy_and_pbrs_sequential_mode(self):
        self._check_equivalence(sequential=True)

    def test_chunk_boundary_exact_multiple_pads_nothing(self):
        # (4) collected == chunk multiple exactly -> T_trunc == sim.
        import jax
        cfg, params, state0, tables_j = _setup()
        _cfg_gather_on(cfg)
        _, chunked_on, _ = train.make_rollout(cfg, LENGTH,
                                              opponent="heuristic")
        traj = chunked_on(params, state0, tables_j, jax.random.PRNGKey(3),
                          chunk=CHUNK)
        sim = int(np.asarray(traj["sim_steps"]))
        self.assertEqual(sim % CHUNK, 0)
        self.assertEqual(int(np.asarray(traj["team"]).shape[0]), sim)

    def test_explicit_kwarg_gate_and_precedence(self):
        # train() threading leg: kwarg True truncates a cfg with no
        # attribute; kwarg False wins over a cfg attribute set True.
        import jax
        cfg, params, state0, tables_j = _setup()
        key = jax.random.PRNGKey(3)
        _, ch_kw, _ = train.make_rollout(cfg, LENGTH, opponent="heuristic",
                                         gather_active=True)
        traj_kw = ch_kw(params, state0, tables_j, key, chunk=CHUNK)
        self.assertLess(int(np.asarray(traj_kw["team"]).shape[0]), LENGTH)
        _cfg_gather_on(cfg)
        _, ch_off, _ = train.make_rollout(cfg, LENGTH, opponent="heuristic",
                                          gather_active=False)
        traj_off = ch_off(params, state0, tables_j, key, chunk=CHUNK)
        self.assertEqual(int(np.asarray(traj_off["team"]).shape[0]), LENGTH)

    def test_pmap_truncation_and_equivalence(self):
        import jax
        cfg, params, state0, tables_j = _setup()
        _, _, pmap_off = train.make_rollout(cfg, LENGTH, opponent="heuristic")
        dev_state = train._shard_inputs(state0, 1)
        dev_tables = train._shard_inputs(tables_j, 1)
        dev_keys = jax.random.split(jax.random.PRNGKey(7), 1)
        traj_full = pmap_off(params, dev_state, dev_tables, dev_keys,
                             chunk=CHUNK)
        self.assertEqual(np.asarray(traj_full["team"]).shape,
                         (1, LENGTH, B))
        _cfg_gather_on(cfg)
        _, _, pmap_on = train.make_rollout(cfg, LENGTH, opponent="heuristic")
        traj_trunc = pmap_on(params, dev_state, dev_tables, dev_keys,
                             chunk=CHUNK)
        sim = int(np.asarray(traj_trunc["sim_steps"]))
        t_trunc = int(np.asarray(traj_trunc["team"]).shape[1])
        self.assertLess(t_trunc, LENGTH)
        self.assertEqual(t_trunc % CHUNK, 0)
        self.assertGreaterEqual(t_trunc, sim)
        self.assertLess(t_trunc, sim + CHUNK)
        for pbrs in (False, True):
            ref_off = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                          gather_active=False)
            gath_full = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                            gather_active=True)
            gath_trunc = train.prepare_batch(traj_trunc, cfg, pbrs=pbrs,
                                             gather_active=True)
            tag = f"pmap pbrs={pbrs}"
            _assert_batch_exact(self, gath_trunc, gath_full, tag)
            valid = ((~np.asarray(traj_full["done_before"]))
                     & np.asarray(traj_full["learned"])).reshape(1, -1)
            for k in ref_off:
                idx = np.flatnonzero(valid[0])
                np.testing.assert_array_equal(
                    np.asarray(gath_trunc[k])[0, :idx.size],
                    np.asarray(ref_off[k])[0][idx],
                    err_msg=f"{tag} key={k}")


def _synthetic_token_traj(t_full=12, sim=4):
    """Full-pad trajectory with tok_* leaves (test_gatheractive shape):
    rows [sim:t_full] are the synthetic done tail pad-back writes."""
    rng = np.random.default_rng(11)
    Nb, N = B, 5
    T = t_full
    learned = np.zeros((T, Nb), dtype=bool)
    learned[:sim] = [[1, 1], [1, 0], [1, 1], [0, 1]]
    done_before = np.zeros((T, Nb), dtype=bool)
    done_before[3] = [True, False]
    done_before[sim:] = True
    obs = (rng.normal(size=(T, Nb, N, 6)) * 0.3).astype(np.float32)
    obs[sim:] = 0
    traj = {
        "obs": obs,
        "glob": (rng.normal(size=(T, Nb, 3)) * 0.3).astype(np.float32),
        "amask": np.ones((T, Nb, N), dtype=bool),
        "move": rng.integers(0, 3, size=(T, Nb, N)).astype(np.int32),
        "spell": rng.integers(0, 5, size=(T, Nb, N)).astype(np.int32),
        "target": rng.integers(0, N, size=(T, Nb, N)).astype(np.int32),
        "logp": (rng.normal(size=(T, Nb, N)) * 0.2).astype(np.float32),
        "value": (rng.normal(size=(T, Nb)) * 0.3).astype(np.float32),
        "team": np.array([[0, 0], [1, 0], [0, 1], [1, 1]]
                         + [[0, 0]] * (T - sim), dtype=np.int32),
        "learned": learned,
        "done_before": done_before,
        "move_mask": np.ones((T, Nb, N, 3), dtype=bool),
        "spell_mask": np.ones((T, Nb, N, 5), dtype=bool),
        "target_mask": np.ones((T, Nb, N, 5, N), dtype=bool),
        "actor_mask": np.ones((T, Nb, N), dtype=bool),
        "phi": rng.random((T, Nb)).astype(np.float32),
        "phi_comp": rng.random((T, Nb, 4)).astype(np.float32),
        "winner": np.array([0, 1], dtype=np.int32),
        "final_hp": np.array([[20.0, 0, 0, 0, 0],
                              [0, 20.0, 10.0, 10.0, 10.0]],
                             dtype=np.float32),
        "final_max_hp": np.full((Nb, N), 20.0, dtype=np.float32),
        "tok_actor": (rng.normal(size=(T, Nb, N, 42)) * 0.1).astype(np.float32),
        "tok_spell": (rng.normal(size=(T, Nb, N, 5, 59)) * 0.1).astype(np.float32),
        "tok_summon": (rng.normal(size=(T, Nb, N, 8)) * 0.1).astype(np.float32),
        "tok_zone": (rng.normal(size=(T, Nb, 8, 12)) * 0.1).astype(np.float32),
        "tok_global": (rng.normal(size=(T, Nb, 10)) * 0.1).astype(np.float32),
        "tok_actor_mask": np.ones((T, Nb, N), dtype=bool),
        "tok_spell_mask": np.ones((T, Nb, N * 5), dtype=bool),
        "tok_zone_mask": np.zeros((T, Nb, 8), dtype=bool),
        "tok_class_ids": np.zeros((T, Nb), dtype=np.int32),
        "sim_steps": np.asarray(sim, dtype=np.int32),
    }
    traj["glob"][sim:] = 0
    traj["phi"][sim:] = 0
    traj["phi_comp"][sim:] = 0
    traj["done_before"][sim:] = True
    return traj


def _truncate_synthetic(traj, t_trunc):
    out = {}
    for k, v in traj.items():
        arr = np.asarray(v)
        if k.startswith("final_") or k in ("winner", "sim_steps"):
            out[k] = arr
        else:
            out[k] = arr[:t_trunc]
    return out


class SyntheticTokenTruncationTest(unittest.TestCase):
    """Token-mode truncation invariance at the prepare_batch level:
    slicing the synthetic done tail off a full-pad tok_* trajectory
    must not move any gathered row or PBRS return. (The pad-back
    writer itself is axis-agnostic over leaves; the real-rollout
    token leg below covers it end to end when packs are present.)"""

    CFG = env.Config(allies=1, enemies=4, spells=4, max_rounds=60)

    def test_token_truncation_equivalence_single_and_pmap(self):
        full = _synthetic_token_traj()
        trunc = _truncate_synthetic(full, 4)
        for pbrs in (False, True):
            ref_off = train.prepare_batch(full, self.CFG, pbrs=pbrs,
                                          gather_active=False)
            gath_full = train.prepare_batch(full, self.CFG, pbrs=pbrs,
                                            gather_active=True)
            gath_trunc = train.prepare_batch(trunc, self.CFG, pbrs=pbrs,
                                             gather_active=True)
            tag = f"synthetic-token pbrs={pbrs}"
            _assert_batch_exact(self, gath_trunc, gath_full, tag)
            _assert_gathered_eq_flagoff(self, gath_trunc, ref_off, tag)
            for k in ("tok_actor", "tok_spell", "tok_summon", "tok_zone",
                      "tok_global", "tok_class_ids"):
                self.assertIn(k, gath_trunc)
        # pmap [D,T,B] reshape leg (D=2 synthetic shards).
        full_p = {k: np.broadcast_to(np.asarray(v)[None],
                                     (2,) + np.asarray(v).shape).copy()
                  for k, v in full.items()
                  if k not in ("final_hp", "final_max_hp")}
        full_p["final_hp"] = np.broadcast_to(
            full["final_hp"][None], (2,) + full["final_hp"].shape).copy()
        full_p["final_max_hp"] = np.broadcast_to(
            full["final_max_hp"][None],
            (2,) + full["final_max_hp"].shape).copy()
        trunc_p = _truncate_synthetic_pmap(full_p, 4)
        for pbrs in (False, True):
            gath_full = train.prepare_batch(full_p, self.CFG, pbrs=pbrs,
                                            gather_active=True)
            gath_trunc = train.prepare_batch(trunc_p, self.CFG, pbrs=pbrs,
                                             gather_active=True)
            _assert_batch_exact(self, gath_trunc, gath_full,
                                f"synthetic-token-pmap pbrs={pbrs}")


def _truncate_synthetic_pmap(traj, t_trunc):
    out = {}
    for k, v in traj.items():
        arr = np.asarray(v)
        if k.startswith("final_") or k in ("winner", "sim_steps"):
            out[k] = arr
        elif arr.ndim >= 3 and k in ("team",):
            out[k] = arr[:, :t_trunc]
        else:
            # per-step leaves are [D,T,B,...]; winner [D,B], finals
            # [D,B,N] handled above / by ndim check on team only.
            out[k] = arr[:, :t_trunc] if arr.ndim >= 3 else arr
    return out


_PACK = Path("/home/sao/kaggle-out/regenwave3/packs2/enc_iop_default.npz")


@unittest.skipUnless(HAS_JAX and _PACK.is_file(),
                     "jax + packs2 fixture required for the real token leg")
class RealTokenRolloutTruncationTest(unittest.TestCase):
    def test_token_rollout_truncation_equivalence(self):
        from combat.encounter import model2
        import jax

        tables, spec = train.load_encounters(_PACK, 4)
        train._inject_token_static_tables(tables, spec, _PACK)
        cfg = env.Config(allies=1, enemies=4, spells=4, max_rounds=2)
        state0 = env.initial_state(spec, tables, cfg)
        params = model2.init_params(jax.random.PRNGKey(0), cfg,
                                     d_model=32, layers=2)
        key = jax.random.PRNGKey(0)
        _, ch_off, _ = train.make_rollout(cfg, LENGTH, opponent="self",
                                          token_model=True)
        traj_full = ch_off(params, state0, tables, key, chunk=CHUNK)
        _cfg_gather_on(cfg)
        _, ch_on, _ = train.make_rollout(cfg, LENGTH, opponent="self",
                                         token_model=True)
        traj_trunc = ch_on(params, state0, tables, key, chunk=CHUNK)
        sim = int(np.asarray(traj_full["sim_steps"]))
        t_trunc = int(np.asarray(traj_trunc["team"]).shape[0])
        self.assertEqual(t_trunc % CHUNK, 0)
        self.assertGreaterEqual(t_trunc, sim)
        self.assertLess(t_trunc, sim + CHUNK)
        if sim < LENGTH:
            self.assertLess(t_trunc, LENGTH)
        for k in ("tok_actor", "tok_spell", "tok_summon", "tok_zone",
                  "tok_global", "tok_actor_mask", "tok_spell_mask",
                  "tok_zone_mask", "tok_class_ids", "phi", "phi_comp"):
            self.assertEqual(int(np.asarray(traj_trunc[k]).shape[0]),
                             t_trunc, k)
            np.testing.assert_array_equal(
                np.asarray(traj_trunc[k])[:sim],
                np.asarray(traj_full[k])[:sim], err_msg=k)
        for pbrs in (False, True):
            ref_off = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                          gather_active=False)
            gath_full = train.prepare_batch(traj_full, cfg, pbrs=pbrs,
                                            gather_active=True)
            gath_trunc = train.prepare_batch(traj_trunc, cfg, pbrs=pbrs,
                                             gather_active=True)
            _assert_batch_exact(self, gath_trunc, gath_full,
                                f"real-token pbrs={pbrs}")
            _assert_gathered_eq_flagoff(self, gath_trunc, ref_off,
                                        f"real-token pbrs={pbrs}")


if __name__ == "__main__":
    unittest.main()
