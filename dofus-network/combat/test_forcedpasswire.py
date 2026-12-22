"""Train-side wiring for env forced-pass absorption (w51-forcedpasswire).

`Config.absorb_forced_pass` (env.py, default False) was never set by
train.py. This file pins the `--absorb-forced-pass` flag added here:
resolved by `_resolve_absorb_forced_pass` (explicit args attr >
cfg attr > False, the gather-active tier pattern) and threaded into
the SINGLE `Config(...)` construction in `train()`. Every factory
`train()` builds from that cfg -- train rollout (single-dev and pmap,
returned by `make_rollout`), sampled + greedy eval
(`make_eval_chunked_rollout` / `_make_eval_chunked_rollout_with_player`)
and the heuristic baseline (`_compute_baseline_row`) -- receives the
same cfg OBJECT, so eval/baseline use the same absorb setting as the
train rollout by construction (asserted by identity below, not just
by value). There is no second construction site to thread.

Interaction verdicts pinned here (env caps each absorb-on `step` call
at <=1 team flip, caller's micro included):
* Unified collector + absorb ON: allowed. The unified body counts
  flips by before/after acting-team diffs around each `step` call
  (learned micro + `_absorb_enemy` micros), so each diff is exact and
  PBRS `gamma = 0.99**flips` stays exact -- see the forcedpass-board
  rollouts (flips 1/row self-play, 2/row vs heuristic).
* Legacy collector + absorb ON: allowed (stated in the resolver
  docstring). `_pbrs_gamma` infers flips from consecutive collected
  `team` stamps, exact iff <=1 flip/transition -- the env cap.

Fixture provenance (imported, not re-typed):
* Forced-pass boards: `combat/test_forcedpass.py` CFG/_board
  (allies=3, enemies=1, spells=2, every spell 99 AP = pass-only).
* Tiny train()-loadable corpus + factory-capture pattern:
  `_s3_tiny_corpus` / `_s3_run_train` shape from
  `combat/test_unified_collector.py` (S3 smoke tests), extended here
  to also capture the `Config` construction and the cfg handed to
  the eval/baseline factories.
* Flag-off: the parser default is False and the resolved value goes
  straight into `Config(absorb_forced_pass=...)`, so the Config
  default is untouched and flag-off runs are byte-identical (the S0
  golden + forcedpass pins in the sibling suites cover that).
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter.env import Config
from combat.test_forcedpass import CFG as FP_CFG
from combat.test_forcedpass import _board as _fp_board
from combat.test_unified_collector import _s3_tiny_corpus


class ParserResolverTests(unittest.TestCase):
    """--absorb-forced-pass parser default + resolver tiers."""

    def test_parser_default_off_and_flag_on(self):
        from combat.encounter import train

        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertFalse(args.absorb_forced_pass)
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--absorb-forced-pass"])
        self.assertTrue(args.absorb_forced_pass)

    def test_resolver_explicit_cfg_false_tiers(self):
        from combat.encounter import train

        resolve = train._resolve_absorb_forced_pass
        cfg_on = Config(absorb_forced_pass=True)
        cfg_off = Config(absorb_forced_pass=False)
        # Explicit args attr wins, in both directions.
        self.assertTrue(resolve(SimpleNamespace(absorb_forced_pass=True),
                                cfg_off))
        self.assertFalse(resolve(SimpleNamespace(absorb_forced_pass=False),
                                 cfg_on))
        # Hand-built namespace without the attr falls back to cfg.
        self.assertTrue(resolve(SimpleNamespace(), cfg_on))
        self.assertFalse(resolve(SimpleNamespace(), cfg_off))
        # No args at all: cfg tier, then False.
        self.assertTrue(resolve(None, cfg_on))
        self.assertFalse(resolve(None, cfg_off))
        self.assertFalse(resolve(SimpleNamespace(), None))
        self.assertFalse(resolve(None, None))
        self.assertFalse(resolve())
        # cfg without the attr (foreign namespace) reads False.
        self.assertFalse(resolve(SimpleNamespace(), SimpleNamespace()))

    def test_config_default_off_and_replace_preserves(self):
        # The env default the flag-off path must leave untouched, and
        # the dest_cell `replace(cfg, ...)` in train() must not clear
        # a threaded True (dataclasses.replace copies every field).
        self.assertFalse(Config().absorb_forced_pass)
        self.assertTrue(replace(Config(absorb_forced_pass=True),
                                dest_cell=True).absorb_forced_pass)


def _run_train_capturing(tmp, extra):
    """Run train() 1 iter on the S3 tiny corpus, capturing every
    `Config` construction and the cfg object handed to each factory
    (make_rollout / eval chunked / eval greedy wrapper / baseline),
    plus each training traj's team/flips/learned stamps. Follows the
    `_s3_run_train` wrap pattern from test_unified_collector.py."""
    import contextlib
    import io
    import json
    from pathlib import Path
    from unittest import mock

    from combat.encounter import train

    captured = {"config_kwargs": [], "configs": {}, "factory_cfgs": {},
                "trajs": []}

    def note_factory(name, cfg):
        captured["factory_cfgs"].setdefault(name, []).append(cfg)

    real_config = train.Config

    def capturing_config(*a, **kw):
        captured["config_kwargs"].append(dict(kw))
        inst = real_config(*a, **kw)
        captured["configs"].setdefault("all", []).append(inst)
        return inst

    real_make = train.make_rollout

    def wrap_make(cfg, length, **kw):
        note_factory("rollout", cfg)
        rollout_fn, chunked, pmap_chunked = real_make(cfg, length, **kw)

        def wrapped_chunked(params, state0, tables, key, chunk=100,
                            reset_state=None):
            traj = chunked(params, state0, tables, key, chunk=chunk,
                           reset_state=reset_state)
            captured["trajs"].append({
                k: np.asarray(traj[k])
                for k in ("team", "learned", "flips", "seg_end")
                if k in traj})
            return traj

        return rollout_fn, wrapped_chunked, pmap_chunked

    real_eval = train.make_eval_chunked_rollout

    def wrap_eval(cfg, length, **kw):
        note_factory("eval_chunked", cfg)
        return real_eval(cfg, length, **kw)

    real_greedy = train._make_eval_chunked_rollout_with_player

    def wrap_greedy(cfg, length, **kw):
        note_factory("eval_greedy", cfg)
        return real_greedy(cfg, length, **kw)

    real_baseline = train._compute_baseline_row

    def wrap_baseline(cfg, *a, **kw):
        note_factory("baseline", cfg)
        return real_baseline(cfg, *a, **kw)

    corpus = _s3_tiny_corpus(tmp)
    args = train.build_parser().parse_args([
        "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
        "--samples", "4", "--iters", "1", "--epochs", "1",
        "--eval-every", "5", "--devices", "1",
        "--allies", "1", "--enemies", "1", "--spells", "2",
        "--max-rounds", "2", "--hidden", "8", "--layers", "1",
        "--seed", "3", "--report-json", str(Path(tmp) / "report.json"),
        *extra])
    with mock.patch.object(train, "Config", capturing_config), \
            mock.patch.object(train, "make_rollout", wrap_make), \
            mock.patch.object(train, "make_eval_chunked_rollout",
                              wrap_eval), \
            mock.patch.object(train,
                              "_make_eval_chunked_rollout_with_player",
                              wrap_greedy), \
            mock.patch.object(train, "_compute_baseline_row",
                              wrap_baseline), \
            contextlib.redirect_stdout(io.StringIO()):
        train.train(args)
    rows = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))["rows"]
    return rows, captured


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class TrainThreadingTests(unittest.TestCase):
    """Captured Config in train(): absorb threaded to ALL sites."""

    def _assert_all_sites(self, captured, expected):
        # Exactly one Config construction governs the whole run.
        self.assertEqual(1, len(captured["config_kwargs"]))
        self.assertEqual(expected,
                         captured["config_kwargs"][0]["absorb_forced_pass"])
        built = captured["configs"]["all"]
        self.assertEqual(1, len(built))
        self.assertEqual(expected, built[0].absorb_forced_pass)
        # Every factory received that very object (identity), which is
        # what makes eval/baseline match the train rollout setting.
        for site in ("rollout", "eval_chunked", "eval_greedy",
                     "baseline"):
            cfgs = captured["factory_cfgs"].get(site, [])
            self.assertTrue(cfgs, f"no cfg captured at {site}")
            for cfg in cfgs:
                self.assertIs(cfg, built[0], site)
                self.assertEqual(expected, cfg.absorb_forced_pass, site)

    def test_flag_off_all_sites_false(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rows, captured = _run_train_capturing(
                tmp, ["--sequential"])
        self._assert_all_sites(captured, False)
        self.assertEqual(1, len(rows))
        # Legacy collector: no flips stamp (byte-identical off path).
        self.assertNotIn("flips", captured["trajs"][0])

    def test_flag_on_unified_all_sites_true_and_flips_sane(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rows, captured = _run_train_capturing(
                tmp, ["--sequential", "--absorb-forced-pass",
                      "--pbrs", "--unified-collector",
                      "--rollout-horizon", "8"])
        self._assert_all_sites(captured, True)
        self.assertEqual(1, len(rows))
        traj = captured["trajs"][0]
        # Unified stamps present; per-row flips are the exact count of
        # <=1-flip step calls (learned micro + enemy absorb), so the
        # sane band is 0..2, and learned rows are the ally team.
        self.assertIn("flips", traj)
        flips = np.asarray(traj["flips"])
        self.assertTrue(np.all((flips >= 0) & (flips <= 2)),
                        f"flips out of band: {np.unique(flips)}")
        learned = np.asarray(traj["learned"], dtype=bool)
        self.assertTrue(np.any(learned))
        self.assertTrue(
            np.all(np.asarray(traj["team"])[learned] == 0))


def _fp_rollout(opponent, unified):
    """One tiny make_rollout chunked rollout on a forcedpass board
    (all pass-only) with absorb ON. Returns the traj."""
    import jax
    from combat.encounter import env, model, train

    spec, tables = _fp_board()
    cfg = replace(FP_CFG, absorb_forced_pass=True)
    state0 = env.initial_state(spec, tables, cfg)
    obs0, glob0, _ = env.observe(state0, tables, cfg)
    params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                               glob0.shape[-1], cfg, hidden=8, layers=0)
    _roll, chunked, _pmap = train.make_rollout(
        cfg, 4, opponent=opponent, unified=unified,
        pbrs=True if unified else None)
    return chunked(params, state0, tables, jax.random.PRNGKey(7))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class AbsorbRolloutInteractionTests(unittest.TestCase):
    """Stepped equivalence at train level on forcedpass boards:
    absorb ON completes under both collectors and the flip accounting
    (acting-diff stamps / inferred team flips) stays exact because
    each env step spans <=1 flip."""

    def test_legacy_absorb_on_team_flips_and_gamma(self):
        from combat.encounter import train

        traj = _fp_rollout("self", unified=False)
        team = np.asarray(traj["team"])
        # All actors pass-only: one absorbed call returns at the flip,
        # so collected rows alternate teams exactly once per row.
        self.assertEqual([[0], [1], [0], [1]], team.tolist())
        self.assertTrue(np.all(np.asarray(traj["learned"])))
        self.assertNotIn("flips", traj)
        # Legacy PBRS gamma infers the flip from the next team stamp:
        # 0.99 on flipped rows, 1.0 on the last (no successor).
        gamma = np.asarray(train._pbrs_gamma(
            traj["team"], traj["done_before"], True))
        np.testing.assert_allclose(gamma.reshape(-1),
                                   [0.99, 0.99, 0.99, 1.0], atol=1e-6)

    def test_unified_self_absorb_on_flips_exact(self):
        from combat.encounter import train

        traj = _fp_rollout("self", unified=True)
        team = np.asarray(traj["team"])
        self.assertEqual([[0], [1], [0], [1]], team.tolist())
        self.assertTrue(np.all(np.asarray(traj["learned"])))
        self.assertFalse(np.any(np.asarray(traj["seg_end"])))
        # Self-play: flips_total is the learned micro's alone -- the
        # absorbed call flips exactly once, so every stamp is 1 and
        # the gamma off the stamps matches the inferred flips.
        self.assertEqual([[1], [1], [1], [1]],
                         np.asarray(traj["flips"]).tolist())
        gamma = np.asarray(train._pbrs_gamma(
            traj["team"], traj["done_before"], True,
            flips=traj["flips"]))
        np.testing.assert_allclose(gamma.reshape(-1), [0.99] * 4,
                                   atol=1e-6)

    def test_unified_heuristic_absorb_on_flips_exact(self):
        from combat.encounter import train

        traj = _fp_rollout("heuristic", unified=True)
        # Learned rows are always the ally (posts absorb the enemy
        # turn); the learned micro absorbs the pass-only allies and
        # flips to the enemy (1), the enemy absorb passes and flips
        # back (1): flips_total exactly 2 per row.
        self.assertEqual([[0], [0], [0], [0]],
                         np.asarray(traj["team"]).tolist())
        self.assertTrue(np.all(np.asarray(traj["learned"])))
        self.assertEqual([[2], [2], [2], [2]],
                         np.asarray(traj["flips"]).tolist())
        gamma = np.asarray(train._pbrs_gamma(
            traj["team"], traj["done_before"], True,
            flips=traj["flips"]))
        np.testing.assert_allclose(gamma.reshape(-1), [0.99 ** 2] * 4,
                                   atol=1e-6)


if __name__ == "__main__":
    unittest.main()
