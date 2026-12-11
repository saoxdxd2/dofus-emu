"""Per-attempt training overhead cuts (w49-opttrain): baseline cache + mid-eval subset.

(1) Baseline cache: the params-free heuristic-vs-heuristic baseline row at
    the top of every `train()` attempt is deterministic, so within one
    ladder process it is computed once per cache key and served from a
    bounded (4-entry, FIFO) in-process cache afterwards. Pins: hit/miss
    accounting against a counting compute, key sensitivity (seed,
    opponent, cfg, samples, data-file identity), mutation isolation in
    both directions (returned row and compute's own dict), FIFO eviction.

(2) Mid-eval subset: intermediate evals (`--eval-boards-mid`, default
    256) run on the first N boards of the eval corpus; the final-iter
    eval is full-corpus and is the sole authority for `best_iter` / the
    best checkpoint. Subset rows carry `eval_subset=true` + `eval_boards`
    and never set best tracking (including the patience and
    all-mobs-beaten stops, which read full evals only); an attempt
    stopped before any full eval falls back to the best mid-eval
    checkpoint for saving. Pins: the pure `_eval_plan` arithmetic, the
    parser default, and tiny real `train()` runs recording the board
    count each eval rollout actually received.

Choice, per the dispatch: the cache-hit proof is unit-level (counting
compute through `_cached_baseline_row`) plus one integration pass where
two `train()` calls on the same corpus share one `_compute_baseline_row`
call; the subset/best/fallback proofs are tiny real train runs
(B<=16, iters<=6, hidden 8) because the board counts only exist there.
The cache unit tests need no jax; the integration class skips itself on
the numpy fallback interpreter, like the ladderbudget suite.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import train


def _cfg(**over):
    base = {"allies": 1, "enemies": 1, "spells": 2, "max_rounds": 2}
    base.update(over)
    return train.Config(**base)


class BaselineCacheKeyTest(unittest.TestCase):
    """Pure cache-key / cache-store pins (no jax needed)."""

    def setUp(self):
        train._clear_baseline_cache()
        self._tmp = tempfile.TemporaryDirectory()
        self.data = Path(self._tmp.name) / "enc.npz"
        self.data.write_bytes(b"corpus-bytes-v1")

    def tearDown(self):
        train._clear_baseline_cache()
        self._tmp.cleanup()

    def _key(self, **over):
        kw = {
            "data": self.data,
            "samples": 64,
            "seed": 3,
            "opponent_arg": "heuristic",
            "opponent": "heuristic",
            "empirical_kits": None,
            "cfg": _cfg(),
            "length": 4,
            "n_boards": 64,
        }
        kw.update(over)
        return train._baseline_cache_key(**kw)

    def test_identical_inputs_same_key_and_hit_no_recompute(self):
        calls = []

        def compute():
            calls.append(1)
            return {"baseline_boards": 64, "baseline_rounds": 3.5}

        row1 = train._cached_baseline_row(self._key(), compute)
        row2 = train._cached_baseline_row(self._key(), compute)
        self.assertEqual(row1, row2)
        self.assertEqual(len(calls), 1)  # second call served from cache

    def test_key_sensitivity_seed_opponent_cfg_samples_boards(self):
        base = self._key()
        self.assertEqual(base, self._key())
        cases = {
            "seed": {"seed": 4},
            "opponent_arg": {"opponent_arg": "random"},
            "resolved_opponent": {"opponent": "random"},
            "samples": {"samples": 32},
            "samples_none": {"samples": None},
            "n_boards": {"n_boards": 32},
            "length": {"length": 8},
            "max_rounds": {"cfg": _cfg(max_rounds=3)},
            "stochastic": {"cfg": _cfg(stochastic_damage=True)},
            "sequential": {"cfg": _cfg(sequential_casts=True)},
            "spells": {"cfg": _cfg(spells=3)},
            "allies_enemies": {"cfg": _cfg(allies=2, enemies=2)},
            "empirical_kits": {"empirical_kits": str(self.data)},
        }
        for name, over in cases.items():
            with self.subTest(case=name):
                self.assertNotEqual(base, self._key(**over))

    def test_key_sensitivity_data_file_identity(self):
        base = self._key()
        # Same path, new size -> new identity.
        self.data.write_bytes(b"corpus-bytes-v1-longer")
        self.assertNotEqual(base, self._key())
        # Same size, bumped mtime_ns -> new identity.
        same_size = self._key()
        st = self.data.stat()
        os.utime(self.data, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self.assertNotEqual(same_size, self._key())
        # A different path with identical bytes is a different key.
        other = Path(self._tmp.name) / "other.npz"
        other.write_bytes(self.data.read_bytes())
        self.assertNotEqual(self._key(), self._key(data=other))

    def test_mutation_isolation_both_directions(self):
        source = {"baseline_boards": 64, "nested": {"win": 0.25}}
        key = self._key()

        def compute():
            return source

        row1 = train._cached_baseline_row(key, compute)
        # Mutating the compute-produced dict after the call...
        source["nested"]["win"] = 9.0
        source["baseline_boards"] = -1
        # ...and mutating the returned row (incl. nested) must not stick.
        row1["nested"]["win"] = 5.0
        row1["baseline_boards"] = 0
        row1["injected"] = True
        row2 = train._cached_baseline_row(key, compute)
        self.assertEqual(row2, {"baseline_boards": 64, "nested": {"win": 0.25}})

    def test_fifo_bound_four_and_hits_do_not_refresh(self):
        counts = {}

        def make_compute(tag):
            def compute():
                counts[tag] = counts.get(tag, 0) + 1
                return {"tag": tag}
            return compute

        keys = [self._key(seed=100 + i) for i in range(4)]
        for i, k in enumerate(keys):
            train._cached_baseline_row(k, make_compute(i))
        self.assertEqual(len(train._baseline_cache), 4)
        # A hit on the oldest entry must NOT move it (FIFO, not LRU).
        train._cached_baseline_row(keys[0], make_compute(0))
        self.assertEqual(counts[0], 1)
        # Fifth distinct key evicts the oldest (seed 100) despite the hit.
        train._cached_baseline_row(self._key(seed=104), make_compute(4))
        self.assertEqual(len(train._baseline_cache), 4)
        train._cached_baseline_row(keys[0], make_compute(0))
        self.assertEqual(counts[0], 2)  # evicted -> recomputed
        # keys[2] survived both evictions (only 100, then 101, evicted).
        train._cached_baseline_row(keys[2], make_compute(2))
        self.assertEqual(counts[2], 1)


class EvalPlanTest(unittest.TestCase):
    """Pure mid-eval plan arithmetic + parser default (no jax needed)."""

    def test_subset_final_full(self):
        plan = train._eval_plan
        self.assertEqual(plan(2, 6, 2, 4, 16), (True, False, 4))
        self.assertEqual(plan(4, 6, 2, 4, 16), (True, False, 4))
        # Final iter is full even though it also hits eval_every.
        self.assertEqual(plan(6, 6, 2, 4, 16), (True, True, 16))
        self.assertEqual(plan(3, 6, 2, 4, 16), (False, False, 0))

    def test_final_full_off_the_eval_cadence(self):
        plan = train._eval_plan
        self.assertEqual(plan(4, 5, 2, 4, 16), (True, False, 4))
        self.assertEqual(plan(5, 5, 2, 4, 16), (True, True, 16))

    def test_legacy_zero_mid_is_full_everywhere(self):
        plan = train._eval_plan
        for it in (2, 4, 6):
            self.assertEqual(plan(it, 6, 2, 0, 16), (True, True, 16))

    def test_mid_covering_corpus_is_a_full_eval(self):
        plan = train._eval_plan
        self.assertEqual(plan(2, 6, 2, 256, 16), (True, True, 16))
        self.assertEqual(plan(2, 6, 2, 16, 16), (True, True, 16))

    def test_resolver_defaults_and_validation(self):
        self.assertEqual(train._resolve_eval_boards_mid(argparse.Namespace()), 256)
        self.assertEqual(
            train._resolve_eval_boards_mid(argparse.Namespace(eval_boards_mid=0)), 0)
        with self.assertRaises(ValueError):
            train._resolve_eval_boards_mid(argparse.Namespace(eval_boards_mid=-1))

    def test_parser_default_256_and_explicit_zero(self):
        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertEqual(args.eval_boards_mid, 256)
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--eval-boards-mid", "0"])
        self.assertEqual(args.eval_boards_mid, 0)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class TrainOptIntegrationTest(unittest.TestCase):
    """Tiny real train() runs: eval board counts, best authority, fallback."""

    def setUp(self):
        train._clear_baseline_cache()

    def tearDown(self):
        train._clear_baseline_cache()

    def _corpus(self, tmp, B, n_first_mob):
        N, S = 2, 2
        data = {k: np.zeros((B, N, S), dtype=np.float32)
                for k in train.TABLE_KEYS}
        data["spell_ap"][:] = 1.0
        data["spell_damage"][:] = 10.0
        data["spell_rmax"][:] = 9.0
        data["spell_rmin"][:] = 1.0
        data["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
        data["spell_ally"] = np.zeros((B, N, S), dtype=bool)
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
            "monster_id": np.array(
                [[0, 777]] * n_first_mob + [[0, 888]] * (B - n_first_mob),
                dtype=np.int32),
        })
        corpus = Path(tmp) / "enc.npz"
        np.savez(corpus, **data)
        return corpus

    def _args(self, tmp, corpus, B, *, iters, eval_every, mid, seed=3,
              hidden=8, extra=()):
        argv = [
            "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
            "--samples", str(B), "--iters", str(iters),
            "--eval-every", str(eval_every),
            "--eval-boards-mid", str(mid),
            "--allies", "1", "--enemies", "1",
            "--spells", "2", "--max-rounds", "2",
            "--hidden", str(hidden), "--layers", "1", "--seed", str(seed),
            "--report-json", str(Path(tmp) / "report.json"),
        ]
        return train.build_parser().parse_args(argv + list(extra))

    def _run(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return train.train(args)

    def _eval_recorder(self):
        """Wrap make_eval_chunked_rollout recording (opponent, boards)."""
        calls = []
        real_make = train.make_eval_chunked_rollout

        def wrap(cfg, length, opponent=None, blind=()):
            fn = real_make(cfg, length, opponent=opponent, blind=blind)

            def wrapped(params, state0, tables, key):
                calls.append((opponent, int(state0["hp"].shape[0])))
                return fn(params, state0, tables, key)

            return wrapped

        return calls, wrap

    def test_mid_subset_final_full_best_only_from_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp, B=16, n_first_mob=4)
            calls, wrap = self._eval_recorder()
            args = self._args(tmp, corpus, 16, iters=6, eval_every=2, mid=4)
            with mock.patch.object(train, "make_eval_chunked_rollout", wrap):
                payload = self._run(args)
            report = json.loads((Path(tmp) / "report.json").read_text())
            # The eval rollouts really received the subset, then the corpus.
            self.assertEqual(calls, [("random", 4), ("heuristic", 4),
                                     ("random", 4), ("heuristic", 4),
                                     ("random", 16), ("heuristic", 16)])
            rows = {r["iter"]: r for r in report["rows"]}
            eval_rows = [rows[i] for i in (2, 4, 6)]
            self.assertEqual([r["eval_subset"] for r in eval_rows],
                             [True, True, False])
            self.assertEqual([r["eval_boards"] for r in eval_rows], [4, 4, 16])
            # Non-eval rows carry no eval markers (existing keys untouched).
            for i in (1, 3, 5):
                self.assertNotIn("eval_subset", rows[i])
                self.assertNotIn("eval_boards", rows[i])
            # best_iter is the final full eval's alone: subset rows still
            # show best_iter=0, i.e. no full eval had run yet.
            self.assertEqual([r["best_iter"] for r in eval_rows], [0, 0, 6])
            self.assertEqual(report["best_iter"], 6)
            self.assertEqual(report["selection"], "best_eval")
            self.assertEqual(report["eval_boards_mid"], 4)
            # Report denominators are the full corpus, not the subset.
            self.assertEqual(report["per_mob"]["777"]["boards"], 4)
            self.assertEqual(report["per_mob"]["888"]["boards"], 12)
            self.assertEqual(payload["baseline"]["baseline_boards"], 16)

    def test_legacy_mid_zero_full_evals_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp, B=8, n_first_mob=2)
            calls, wrap = self._eval_recorder()
            args = self._args(tmp, corpus, 8, iters=2, eval_every=1, mid=0)
            with mock.patch.object(train, "make_eval_chunked_rollout", wrap):
                self._run(args)
            self.assertEqual(calls, [("random", 8), ("heuristic", 8),
                                     ("random", 8), ("heuristic", 8)])
            report = json.loads((Path(tmp) / "report.json").read_text())
            rows = {r["iter"]: r for r in report["rows"]}
            self.assertEqual([rows[i]["eval_subset"] for i in (1, 2)],
                             [False, False])
            self.assertEqual([rows[i]["eval_boards"] for i in (1, 2)], [8, 8])
            self.assertEqual(report["selection"], "best_eval")
            self.assertIn(report["best_iter"], (1, 2))
            best_row = rows[report["best_iter"]]
            self.assertIsNotNone(best_row.get("eval_heuristic_player_win"))

    def test_mid_fallback_when_stopped_before_any_full_eval(self):
        class _Clock:
            """train.time stand-in: start, iter1 check ok, iter2 check blows
            the budget -- a deterministic --max-minutes stop right after
            the first (subset) eval and before any full eval."""

            def __init__(self):
                self.calls = 0

            def time(self):
                self.calls += 1
                return 0.0 if self.calls <= 2 else 1000.0

        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp, B=16, n_first_mob=4)
            calls, wrap = self._eval_recorder()
            args = self._args(tmp, corpus, 16, iters=6, eval_every=2, mid=4,
                              extra=["--max-minutes", "1"])
            with mock.patch.object(train, "make_eval_chunked_rollout", wrap), \
                    mock.patch.object(train, "time", _Clock()):
                payload = self._run(args)
            self.assertEqual(calls, [("random", 4), ("heuristic", 4)])
            report = json.loads((Path(tmp) / "report.json").read_text())
            self.assertEqual(report["selection"], "best_mid_eval")
            self.assertEqual(report["best_iter"], 0)  # full-only authority
            self.assertEqual(report["best_mid_iter"], 2)
            self.assertEqual([r["iter"] for r in report["rows"]], [1, 2])
            self.assertTrue(report["rows"][1]["eval_subset"])
            # Report per_mob is the saved (mid) checkpoint's subset gate.
            self.assertEqual(report["per_mob"]["777"]["boards"], 4)
            self.assertNotIn("888", report["per_mob"])
            # A valid checkpoint was saved: the returned payload is on disk.
            out = Path(tmp) / "out.pkl"
            self.assertTrue(out.is_file())
            with out.open("rb") as fh:
                saved = pickle.load(fh)
            self.assertIn("params", saved)
            self.assertEqual(payload["baseline"]["baseline_boards"], 16)

    def test_baseline_compute_once_across_train_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp, B=16, n_first_mob=4)
            compute_calls = []
            real_compute = train._compute_baseline_row

            def counting(*a, **k):
                compute_calls.append(1)
                return real_compute(*a, **k)

            with mock.patch.object(train, "_compute_baseline_row", counting):
                args1 = self._args(tmp, corpus, 16, iters=0, eval_every=2,
                                   mid=4)
                payload1 = self._run(args1)
                original_boards = payload1["baseline"]["baseline_boards"]
                original_win = payload1["baseline"][
                    "baseline_heuristic_player_win"]
                # Caller mutation of the first row must not poison the cache.
                payload1["baseline"]["baseline_boards"] = 999
                payload1["baseline"]["baseline_heuristic_player_win"] = -1.0
                # Different hidden (params-free knob, excluded from the
                # key), same corpus/seed/opponent/cfg: a hit, no recompute.
                args2 = self._args(tmp, corpus, 16, iters=0, eval_every=2,
                                   mid=4, hidden=16)
                payload2 = self._run(args2)
                self.assertEqual(len(compute_calls), 1)
                self.assertEqual(payload2["baseline"]["baseline_boards"],
                                 original_boards)
                self.assertEqual(
                    payload2["baseline"]["baseline_heuristic_player_win"],
                    original_win)
                # A different seed is a different key: recompute happens.
                args3 = self._args(tmp, corpus, 16, iters=0, eval_every=2,
                                   mid=4, seed=9)
                self._run(args3)
                self.assertEqual(len(compute_calls), 2)


if __name__ == "__main__":
    unittest.main()
