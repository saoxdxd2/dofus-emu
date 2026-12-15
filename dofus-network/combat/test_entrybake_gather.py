"""``--gather-active`` baked into the Kaggle entry argv (w50-entrybake).

The dense-valid learner path (`train.py --gather-active`, default OFF
in the parser) is now turned ON for shipped kernels by the entry: both
train invocation sites in the rendered entry -- the tier/ladder argv
and the boss argv -- carry the flag exactly once each. The retrace
blocker that gated this bake was discharged by w50-gatherbucket
(tail-pad: every grad-step shape == minibatch), so no per-iter
retraces follow from the bake.

Pins: rendered-truth via ``_render_entry`` (full + pair, GPU + TPU --
all modes share the one ``ENTRY_TEMPLATE``) and via
``render_entry_to_dir`` for a pair render; the two ``argv = [...]``
list literals in the rendered ``main()`` each contain
``"--gather-active"`` exactly once and every prior pinned argv token
(samples 1024 / epochs 2 / minibatch 16384 / cap 60 / sequential /
stochastic-damage) intact; stripping the full baked suffix
(``--gather-active`` plus the w51 pilot flags ``--pbrs`` /
``--unified-collector`` / ``--rollout-horizon 256`` /
``--absorb-forced-pass``, pinned in ``test_entrybake_pilot``) from
the rendered text leaves the pre-bake suffix, i.e. the diff vs the
baseline render is that suffix only. ``--token-model`` remains
absent (deferred: token+init refusal, see test_entrybake_pilot)
and the ``ONLY_CLASSES`` / ``STOP_AFTER_FIRST_CLASS`` bakes are
unchanged.
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path


def _builder():
    import importlib.util
    path = (Path(__file__).resolve().parent.parent
            / "tools" / "build_encounter_training.py")
    spec = importlib.util.spec_from_file_location(
        "build_encounter_training_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _argv_lists(text):
    """Source segments of every ``argv = [...]`` list literal in the
    rendered entry's ``main()``, in source order."""
    tree = ast.parse(text)
    main_fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "main")
    lists = []
    for node in ast.walk(main_fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "argv"
                and isinstance(node.value, ast.List)):
            lists.append((node.lineno, [
                ast.get_source_segment(text, elt) for elt in node.value.elts]))
    lists.sort()
    return [segs for _lineno, segs in lists]


# Prior pinned argv tokens that must survive the bake verbatim, once
# per site (samples1024/MB16384/epochs2/cap60/sequential unchanged).
PINNED = ('"--data"', '"--out"', '"--samples"', '"--epochs"', '"2"',
          '"--minibatch"', '"16384"', '"--max-rounds"', '"60"',
          '"--sequential"', '"--stochastic-damage"', '"--devices"')


class EntryBakeGatherTest(unittest.TestCase):
    def _check_render(self, text):
        compile(text, "kaggle_entry.py", "exec")
        # Exactly one flag per train invocation site (tier + boss).
        self.assertEqual(text.count('"--gather-active"'), 2)
        self.assertEqual(text.count(', "--gather-active"'), 2)
        lists = _argv_lists(text)
        self.assertEqual(len(lists), 2)
        for segs in lists:
            self.assertEqual(segs.count('"--gather-active"'), 1)
            for tok in PINNED:
                self.assertEqual(segs.count(tok), 1, tok)
            self.assertIn("1024", " ".join(segs))
        # Site identity: tier argv trains heuristic, boss empirical.
        self.assertEqual(lists[0].count('"--opponent"'), 1)
        self.assertIn('"heuristic"', lists[0])
        self.assertIn('"empirical"', lists[1])
        # Diff vs baseline render == the baked suffix only:
        # stripping --gather-active plus the w51 pilot flags (pinned
        # in test_entrybake_pilot) restores the pre-bake argv suffix
        # at both sites.
        stripped = text.replace(
            ', "--gather-active", "--pbrs", "--unified-collector", '
            '"--rollout-horizon", "256", "--absorb-forced-pass"', "")
        for baked in ('"--gather-active"', '"--pbrs"',
                      '"--unified-collector"', '"--rollout-horizon"',
                      '"--absorb-forced-pass"'):
            self.assertNotIn(baked, stripped)
        self.assertEqual(
            stripped.count('"--sequential", "--stochastic-damage"]'), 2)
        # --token-model stays deferred (token+init refusal; see
        # test_entrybake_pilot for the pinned rationale).
        self.assertNotIn('"--token-model"', text)

    def test_full_and_pair_renders_gpu_and_tpu(self):
        b = _builder()
        for only_classes in (None, ("bellaphone", "cra")):
            for tpu in (False, True):
                with self.subTest(only_classes=only_classes, tpu=tpu):
                    text = b._render_entry(
                        {"x": "e30="}, tpu=tpu, only_classes=only_classes)
                    self._check_render(text)

    def test_pair_render_to_dir_carries_flag_and_bakes_unchanged(self):
        b = _builder()
        with tempfile.TemporaryDirectory() as td:
            out = b.render_entry_to_dir(
                Path(td) / "pair", only_classes=("bellaphone", "cra"),
                blobs={"x": "e30="})
            text = out.read_text(encoding="utf-8")
        self._check_render(text)
        self.assertIn("ONLY_CLASSES = ('bellaphone', 'cra')", text)
        self.assertIn("STOP_AFTER_FIRST_CLASS = False", text)


if __name__ == "__main__":
    unittest.main()
