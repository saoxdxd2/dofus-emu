"""Per-attempt host-memory hygiene in `train.py` (`_release_host_memory`).

Kernel v2 died on host RAM, not GPU memory: RSS climbed monotonically
2,086 -> 30,559MiB over 44 ladder attempts (~0.5-1.1GB/attempt never
reclaimed) while both GPUs stayed healthy at 11.9/15.4GB. Each ladder
attempt is one `train()` call in this module, so the reclaim rides the
attempt boundaries inside `train()` -- after the baseline rollout is
consumed, and after the final checkpoint/report are on disk, before
returning to the ladder loop. The helper must be a pure no-op when the
platform cannot trim (no ctypes/glibc/`malloc_trim`), and it must never
raise into training.

These pins are hermetic: CPU only, no jax needed, no real allocation --
`ctypes.CDLL` and `gc.collect` are monkeypatched where the guard
behaviour is under test, so absence of glibc behaviour is simulated, not
assumed. Runs on the numpy fallback interpreter like the warmstart suite.
"""

from __future__ import annotations

import ast
import ctypes
import gc
import unittest
from pathlib import Path
from unittest import mock

from combat.encounter import train


class _FakeLibc:
    """Records `malloc_trim` calls instead of touching the real heap."""

    def __init__(self):
        self.trim_calls = []

    def malloc_trim(self, arg):
        self.trim_calls.append(arg)
        return 0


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


class CallSitePinTest(unittest.TestCase):
    """Source/AST pins in the warmstart suite's style: the helper is
    called from inside `train()` at attempt boundaries (post-baseline and
    pre-return), is not called per-iteration, and never clears JIT caches.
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

    def test_jit_caches_never_cleared(self):
        tree, _source = self._tree_and_source()
        cleared = [n for n in ast.walk(tree)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "clear_caches"]
        self.assertEqual(cleared, [])


if __name__ == "__main__":
    unittest.main()
