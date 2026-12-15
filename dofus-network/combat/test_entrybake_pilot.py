"""Pilot learner flags baked into the Kaggle entry argv (w51-entrybake2).

Baked at both train invocation sites (tier/ladder argv and boss argv):
``--pbrs``, ``--unified-collector``, ``--rollout-horizon 256`` and
``--absorb-forced-pass`` (on top of the w50 ``--gather-active`` bake).
Parser sites in ``combat/encounter/train.py`` (base main@ddd09a2):
``--absorb-forced-pass`` :4434, ``--pbrs`` :4448, ``--gather-active``
:4459, ``--unified-collector`` :4467, ``--rollout-horizon`` :4475.
Interplay: unified requires sequential+pbrs and a positive horizon
(``_resolve_unified_collector`` train.py:1617-1642, called :3620-3621);
the entry already carries ``--sequential`` at both sites and this bake
adds ``--pbrs``, so the validation is satisfied by construction.
``--pbrs`` validates the default ``--gae-lambda`` 0.95 against
[0.90, 0.95] (train.py:1582-1591, parser default :4454) with no extra
argv token needed. Absorb is explicitly allowed with the unified
collector (``_resolve_absorb_forced_pass`` docstring, train.py:1660-1668).

``--token-model`` is deliberately NOT baked (decision (b)): it is
incompatible with the entry's warm-start seeding, which this template
always performs. Evidence at base:

* ``train()`` refuses token+init before any data load --
  ``if token_model and getattr(args, "init", None): raise ValueError``
  (train.py:3604-3609); token params are always freshly drawn
  (``model2.init_params``, train.py:3701-3706) and the legacy
  ``--init`` load (train.py:3718+) is unreachable with the flag on.
  The live refusal is pinned below (mirroring
  ``combat/test_tokens.py`` ``test_token_init_from_legacy_checkpoint_refused``).
* The tier site seeds ``current_init`` from the staged warmstart /
  generic ``_init`` (build_encounter_training.py ENTRY_TEMPLATE
  ``current_init = warm.get(...) or _init``) and appends
  ``--init`` whenever it is not None; after any improving attempt
  ``current_init = tier_best_path``, so ladder retries pass
  ``--init`` even for a token checkpoint written by attempt 1 --
  a blind bake would refuse attempt 2 onward too.
* The boss site seeds ``boss_init = warm.get((cls, "boss")) or
  last_ckpt or _init`` and likewise appends ``--init``.
* The builder stages the legacy ``init_params.pkl`` from
  ``models/encounter_selfplay.pkl`` when present (builder main()),
  and ``_find_init`` / ``_find_warmstarts`` resolve those legacy
  (81/13 default, 99/17 boss) checkpoints in the dataset.

So a token pilot needs an entry/render variant with init seeding
suppressed (or a token-aware init admission in ``train()``) -- out of
scope here. The pack-table question is secondary and also carries a
fallback risk: ``tokens.build_tokens_from_state`` reads ``spell_ids``
from the tables with a zeros fallback (tokens.py:753-756), so a pack
without the table yields zero kill-gate coverage rather than a
refusal; a future token bake must audit the packs, not just the argv.

Pins: rendered-truth via ``_render_entry`` (full + pair, GPU + TPU)
and via ``render_entry_to_dir`` for a pair render; each baked flag
exactly once per argv site, ``"256"`` immediately after
``"--rollout-horizon"``, every prior pinned token intact, stripping
the full baked suffix leaves the pre-bake (w50) suffix, and
``--token-model`` absent.
"""

from __future__ import annotations

import ast
import sys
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


def _train_mod():
    """``combat.encounter.train``, importable under direct-file runs."""
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from combat.encounter import train
    return train


# Prior pinned argv tokens that must survive the bake verbatim, once
# per site (samples1024/MB16384/epochs2/cap60/sequential unchanged,
# plus the w50 gather-active bake).
PINNED = ('"--data"', '"--out"', '"--samples"', '"--epochs"', '"2"',
          '"--minibatch"', '"16384"', '"--max-rounds"', '"60"',
          '"--sequential"', '"--stochastic-damage"', '"--gather-active"',
          '"--devices"')

# Flags baked by this slice (w51 pilot): exactly once per site.
BAKED = ('"--pbrs"', '"--unified-collector"', '"--rollout-horizon"',
         '"--absorb-forced-pass"')

BAKED_SUFFIX = (', "--gather-active", "--pbrs", "--unified-collector", '
                '"--rollout-horizon", "256", "--absorb-forced-pass"')


class EntryBakePilotTest(unittest.TestCase):
    def _check_render(self, text):
        compile(text, "kaggle_entry.py", "exec")
        # Exactly one flag per train invocation site (tier + boss).
        for flag in BAKED:
            self.assertEqual(text.count(flag), 2, flag)
            self.assertEqual(text.count(", " + flag), 2, flag)
        self.assertEqual(text.count('"--rollout-horizon", "256"'), 2)
        lists = _argv_lists(text)
        self.assertEqual(len(lists), 2)
        for segs in lists:
            for tok in PINNED + BAKED:
                self.assertEqual(segs.count(tok), 1, tok)
            # Horizon value pinned adjacent to its flag, once per site.
            self.assertEqual(segs.count('"256"'), 1)
            idx = segs.index('"--rollout-horizon"')
            self.assertEqual(segs[idx + 1], '"256"')
            self.assertIn("1024", " ".join(segs))
        # Site identity: tier argv trains heuristic, boss empirical.
        self.assertEqual(lists[0].count('"--opponent"'), 1)
        self.assertIn('"heuristic"', lists[0])
        self.assertIn('"empirical"', lists[1])
        # Diff vs the w50-baseline render == the pilot suffix only:
        # stripping the full baked suffix restores the pre-bake
        # (pre-gather-active) argv suffix at both sites.
        stripped = text.replace(BAKED_SUFFIX, "")
        for baked in ('"--gather-active"',) + BAKED + ('"256"',):
            self.assertNotIn(baked, stripped)
        self.assertEqual(
            stripped.count('"--sequential", "--stochastic-damage"]'), 2)
        # --token-model deliberately deferred (see module docstring:
        # train.py:3604-3609 token+init refusal vs the entry's
        # unconditional --init seeding).
        self.assertNotIn('"--token-model"', text)

    def test_full_and_pair_renders_gpu_and_tpu(self):
        b = _builder()
        for only_classes in (None, ("bellaphone", "cra")):
            for tpu in (False, True):
                with self.subTest(only_classes=only_classes, tpu=tpu):
                    text = b._render_entry(
                        {"x": "e30="}, tpu=tpu, only_classes=only_classes)
                    self._check_render(text)

    def test_pair_render_to_dir_carries_flags_and_bakes_unchanged(self):
        b = _builder()
        with tempfile.TemporaryDirectory() as td:
            out = b.render_entry_to_dir(
                Path(td) / "pair", only_classes=("bellaphone", "cra"),
                blobs={"x": "e30="})
            text = out.read_text(encoding="utf-8")
        self._check_render(text)
        self.assertIn("ONLY_CLASSES = ('bellaphone', 'cra')", text)
        self.assertIn("STOP_AFTER_FIRST_CLASS = False", text)


class TokenDeferralEvidenceTest(unittest.TestCase):
    """The code-level reason ``--token-model`` is not baked: any
    ``--init`` (which both entry sites append, see module docstring)
    makes ``train()`` raise before loading data."""

    def test_token_model_with_init_refused_before_load(self):
        import argparse

        train = _train_mod()
        args = argparse.Namespace(
            hidden=96, layers=2, allies=1, enemies=4, max_rounds=60,
            spells=4, sequential=False, stochastic_damage=False,
            dest_cell=False, token_model=True, init="legacy.pkl",
            data="unused.npz")
        with self.assertRaisesRegex(ValueError, "token-model cannot "
                                                  "warm-start"):
            train.train(args)

    def test_baked_flag_names_parse_and_unified_resolves(self):
        train = _train_mod()
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--sequential", "--gather-active",
             "--pbrs", "--unified-collector", "--rollout-horizon", "256",
             "--absorb-forced-pass"])
        self.assertTrue(args.sequential)
        self.assertTrue(args.gather_active)
        self.assertTrue(args.pbrs)
        self.assertTrue(args.unified_collector)
        self.assertEqual(args.rollout_horizon, 256)
        self.assertTrue(args.absorb_forced_pass)
        # Entry interplay: sequential (already baked) + pbrs (baked
        # here) admit the unified collector at the pilot horizon.
        self.assertEqual(
            train._resolve_unified_collector(args, True, True),
            (True, 256))


if __name__ == "__main__":
    unittest.main()
