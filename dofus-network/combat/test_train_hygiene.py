"""Per-attempt host-memory hygiene in `train.py` (`_release_host_memory`).

Kernel v2 died on host RAM, not GPU memory: RSS climbed monotonically
2,086 -> 30,559MiB over 44 ladder attempts (~0.5-1.1GB/attempt never
reclaimed) while both GPUs stayed healthy at 11.9/15.4GB. Each ladder
attempt is one `train()` call in this module, so the reclaim rides the
attempt boundaries inside `train()` -- after the baseline rollout is
consumed, and after the final checkpoint/report are on disk, before
returning to the ladder loop. The helper also drops the JAX in-RAM
trace/executable caches (`jax.clear_caches`, once per invocation): every
`train()` call builds fresh jit/pmap closures, so each attempt's compiled
artifacts are dead weight once the attempt ends (DESIGN H1). The helper
must degrade per-step when a reclaim is unavailable (no jax, no
ctypes/glibc/`malloc_trim`), and it must never raise into training.

These pins are hermetic: CPU only, no jax needed, no real allocation --
`ctypes.CDLL` and `gc.collect` are monkeypatched where the guard
behaviour is under test, so absence of glibc behaviour is simulated, not
assumed. Runs on the numpy fallback interpreter like the warmstart suite.
"""

from __future__ import annotations

import ast
import ctypes
import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import train

try:
    from combat.encounter import backend as _enc_backend

    _HAS_JAX = bool(_enc_backend.HAS_JAX and not _enc_backend.FORCE_NUMPY)
except Exception:  # numpy-fallback interpreter: jax pins skip, hygiene pins run
    _HAS_JAX = False


class _FakeLibc:
    """Records `malloc_trim` calls instead of touching the real heap."""

    def __init__(self):
        self.trim_calls = []

    def malloc_trim(self, arg):
        self.trim_calls.append(arg)
        return 0


class _FakeJax:
    """Counts `clear_caches` calls; optionally raises like a broken cache."""

    def __init__(self, raises=False):
        self.clear_calls = 0
        self.raises = raises

    def clear_caches(self):
        self.clear_calls += 1
        if self.raises:
            raise RuntimeError("clear_caches boom")


class ReleaseHostMemoryTest(unittest.TestCase):
    def test_helper_exists_and_runs_clean(self):
        self.assertTrue(callable(train._release_host_memory))
        # Real call on this host: glibc present or not, it must not raise.
        self.assertIsNone(train._release_host_memory())

    def test_gc_still_runs_when_ctypes_unavailable(self):
        # Simulated absence: CDLL raises OSError. The gc step is guarded
        # independently, so it must still run -- and neither step raises.
        with mock.patch.object(gc, "collect", return_value=0) as collect, \
                mock.patch.object(ctypes, "CDLL",
                                  side_effect=OSError("no libc")):
            self.assertIsNone(train._release_host_memory())
        self.assertGreaterEqual(collect.call_count, 1)

    def test_missing_malloc_trim_symbol_is_noop(self):
        # A libc without the symbol raises AttributeError on access; the
        # failure stays inside the helper.
        with mock.patch.object(gc, "collect", return_value=0), \
                mock.patch.object(ctypes, "CDLL", return_value=object()):
            self.assertIsNone(train._release_host_memory())

    def test_gc_failure_does_not_skip_malloc_trim(self):
        # Each step independently guarded: a raising gc.collect must not
        # skip the trim, and must not propagate.
        libc = _FakeLibc()
        with mock.patch.object(gc, "collect",
                               side_effect=RuntimeError("gc boom")), \
                mock.patch.object(ctypes, "CDLL", return_value=libc) as cdll:
            self.assertIsNone(train._release_host_memory())
        cdll.assert_called_once_with("libc.so.6")
        self.assertEqual(libc.trim_calls, [0])

    def test_malloc_trim_called_with_zero(self):
        libc = _FakeLibc()
        with mock.patch.object(ctypes, "CDLL", return_value=libc) as cdll:
            train._release_host_memory()
        cdll.assert_called_once_with("libc.so.6")
        self.assertEqual(libc.trim_calls, [0])

    def test_clear_caches_called_once_per_invocation(self):
        # One clear per helper call: the helper rides only attempt
        # boundaries (post-baseline + pre-return), so a ladder attempt
        # clears exactly twice -- never per iteration.
        fake = _FakeJax()
        libc = _FakeLibc()
        with mock.patch.object(train, "jax", fake), \
                mock.patch.object(gc, "collect", return_value=0) as collect, \
                mock.patch.object(ctypes, "CDLL", return_value=libc):
            self.assertIsNone(train._release_host_memory())
        self.assertEqual(fake.clear_calls, 1)
        self.assertGreaterEqual(collect.call_count, 1)
        self.assertEqual(libc.trim_calls, [0])

    def test_clear_caches_failure_still_runs_gc_and_trim(self):
        # A raising clear_caches is swallowed like the other steps: gc and
        # malloc_trim still run, and nothing propagates into training.
        fake = _FakeJax(raises=True)
        libc = _FakeLibc()
        with mock.patch.object(train, "jax", fake), \
                mock.patch.object(gc, "collect", return_value=0) as collect, \
                mock.patch.object(ctypes, "CDLL", return_value=libc):
            self.assertIsNone(train._release_host_memory())
        self.assertEqual(fake.clear_calls, 1)
        self.assertGreaterEqual(collect.call_count, 1)
        self.assertEqual(libc.trim_calls, [0])


class CallSitePinTest(unittest.TestCase):
    """Source/AST pins in the warmstart suite's style: the helper is
    called from inside `train()` at attempt boundaries (post-baseline and
    pre-return), is not called per-iteration, and the JIT-cache clear lives
    only inside the helper (once per invocation).
    """

    def _tree_and_source(self):
        source = Path(train.__file__).read_text(encoding="utf-8")
        return ast.parse(source), source

    def test_helper_defined_and_called_from_train(self):
        tree, source = self._tree_and_source()
        # Robust name pin: definition plus at least one call site.
        self.assertGreaterEqual(source.count("_release_host_memory"), 2)

        helpers = [n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef)
                   and n.name == "_release_host_memory"]
        self.assertEqual(len(helpers), 1)

        train_fn = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == "train")
        calls_in_train = [
            n for n in ast.walk(train_fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "_release_host_memory"]
        # At attempt boundaries only: at least one, at most three call
        # sites (post-baseline + pre-return today), never per-iteration.
        self.assertGreaterEqual(len(calls_in_train), 1)
        self.assertLessEqual(len(calls_in_train), 3)

    def test_trim_step_guards_each_failure_mode(self):
        tree, source = self._tree_and_source()
        self.assertIn("malloc_trim", source)
        self.assertIn("libc.so.6", source)
        helper = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef)
                      and n.name == "_release_host_memory")
        # gc and malloc_trim are each their own try step, so one step's
        # failure cannot skip the other.
        tries = [n for n in ast.walk(helper) if isinstance(n, ast.Try)]
        self.assertGreaterEqual(len(tries), 2)
        caught = set()
        for node in ast.walk(helper):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                for sub in ast.walk(node.type):
                    if isinstance(sub, ast.Name):
                        caught.add(sub.id)
        self.assertTrue({"ImportError", "OSError", "AttributeError"} <= caught)

    def test_jit_caches_cleared_once_inside_helper_only(self):
        tree, _source = self._tree_and_source()
        helper = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef)
                      and n.name == "_release_host_memory")
        in_helper = [n for n in ast.walk(helper)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "clear_caches"]
        self.assertEqual(len(in_helper), 1)
        everywhere = [n for n in ast.walk(tree)
                      if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute)
                      and n.func.attr == "clear_caches"]
        self.assertEqual(len(everywhere), 1)


@unittest.skipUnless(_HAS_JAX, "needs the jax backend (CPU jax is enough)")
class KitsDeviceResidencyTest(unittest.TestCase):
    """DESIGN H3 pins: the dense kits matrix stays device-resident.

    `load_empirical` returns a jax array once per `train()`; `_emp_has_kit`
    gathers on device (only the small bool mask crosses to host) instead of
    `np.asarray`-copying the whole matrix; `make_rollout`'s chunked scans
    take the matrix as an explicit argument, not a closure constant. No
    full `train()` run: a tiny temp kits file and small fixtures only.
    """

    def test_load_empirical_kits_returns_device_array(self):
        import jax

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "kits.json"
            path.write_text(
                json.dumps({"2": {"21": 0.9, "22": 0.1}}), encoding="utf-8")
            kits = train._load_empirical_kits(path)
        self.assertIsInstance(kits, jax.Array)
        self.assertEqual(kits.dtype, np.dtype(np.float32))
        self.assertEqual(tuple(kits.shape), (3, 23))
        self.assertAlmostEqual(float(kits[2, 21]), 0.9, places=6)

    def test_emp_has_kit_device_matches_host_numerics(self):
        import jax.numpy as jnp

        kits_np = np.zeros((4, 64), dtype=np.float32)
        kits_np[2, 21] = 0.9
        kits_np[2, 22] = 0.1
        mids = np.array([[0, 2, 999]], dtype=np.int32)
        offered = np.array([[[11, 12], [21, 31], [31, 32]]], dtype=np.int32)
        want = train._emp_has_kit(mids, kits_np, offered)
        np.testing.assert_array_equal(want, np.array([[False, True, False]]))
        # Device kits + host tables, and device kits + device tables (the
        # `train()` call path): identical mask, still an ndarray result.
        for got in (
                train._emp_has_kit(mids, jnp.asarray(kits_np), offered),
                train._emp_has_kit(jnp.asarray(mids), jnp.asarray(kits_np),
                                     jnp.asarray(offered))):
            self.assertIsInstance(got, np.ndarray)
            np.testing.assert_array_equal(got, want)
        # Legacy row-mass mode agrees on device too.
        want_row = train._emp_has_kit(mids, kits_np)
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, jnp.asarray(kits_np)), want_row)

    def test_kits_threaded_as_scan_argument_not_closure_constant(self):
        source = Path(train.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        make_rollout = next(n for n in ast.walk(tree)
                            if isinstance(n, ast.FunctionDef)
                            and n.name == "make_rollout")
        scan_chunk = next(n for n in ast.walk(make_rollout)
                          if isinstance(n, ast.FunctionDef)
                          and n.name == "_scan_chunk")
        arg_names = [a.arg for a in scan_chunk.args.args]
        self.assertTrue(any("kit" in name for name in arg_names),
                        f"_scan_chunk args {arg_names} carry no kits argument")
        # The chunked driver passes the matrix positionally to scan_jit.
        chunked = next(n for n in ast.walk(make_rollout)
                       if isinstance(n, ast.FunctionDef) and n.name == "chunked")
        scan_calls = [n for n in ast.walk(chunked)
                      if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name)
                      and n.func.id == "scan_jit"]
        self.assertTrue(scan_calls)
        self.assertTrue(all(len(call.args) >= 6 for call in scan_calls))


if __name__ == "__main__":
    unittest.main()
