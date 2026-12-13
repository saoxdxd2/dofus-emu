"""Duplicate SPEC_KEYS admission (w49-tackleadmit2), labels/eval/autopsy/kaggle.

train.SPEC_KEYS gained tackle_block/tackle_evade in w49-tackleadmit, but
four more copies of the whitelist (labels, eval_encounter_policy,
fight_autopsy, kaggle_fight_calibration; compare_policies is pinned in
test_compare_wide48) still dropped the columns, so those paths ran the
tackle presence gate OFF on tackle packs. Each pin below drives the real
loader path -- labels._load, the eval/autopsy mains (rollout/checkpoint
stubbed, spec captured), kaggle _run_shard (rollout stubbed, initial
state captured) -- on a pack fixture carrying both keys, plus a legacy
twin carrying neither, which must stay absent (no invented zeros, no
KeyError from the formerly unconditional mains).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["DOFUS_FIGHT_BACKEND"] = "numpy"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from combat.encounter.env import Config  # noqa: E402

import eval_encounter_policy as ev  # noqa: E402
import fight_autopsy as fa  # noqa: E402
import kaggle_fight_calibration as kf  # noqa: E402
from combat.encounter.labels import _load as labels_load  # noqa: E402

B, N, S = 2, 2, 2
CFG = Config(allies=1, enemies=1, spells=S, max_rounds=4, max_dist=12,
             casts_per_turn=4)
BLOCK = np.array([[48.0, 0.0], [33.0, 0.0]], dtype=np.float32)
EVADE = np.array([[50.0, 12.0], [50.0, 0.0]], dtype=np.float32)


def make_arrays(*, tackle):
    hp = np.array([[300.0, 200.0], [300.0, 200.0]], dtype=np.float32)
    arrays = {
        "hp": hp,
        "max_hp": hp.copy(),
        "ap_max": np.full((B, N), 6.0, dtype=np.float32),
        "mp_max": np.full((B, N), 3.0, dtype=np.float32),
        "power": np.zeros((B, N), dtype=np.float32),
        "res": np.zeros((B, N, 5), dtype=np.float32),
        "dist": np.full((B, N), 3.0, dtype=np.float32),
        "initiative": np.zeros((B, N), dtype=np.float32),
        "alive": np.ones((B, N), dtype=bool),
        "first_team": np.zeros((B,), dtype=np.int32),
        "level": np.full((B, N), 10, dtype=np.int32),
        "monster_id": np.array([[0, 101], [0, 102]], dtype=np.int32),
        "boss": np.zeros((B, N), dtype=bool),
        "group": np.zeros((B,), dtype=np.int32),
        "spell_ap": np.zeros((B, N, S), dtype=np.float32),
        "spell_rmin": np.zeros((B, N, S), dtype=np.float32),
        "spell_rmax": np.zeros((B, N, S), dtype=np.float32),
        "spell_damage": np.zeros((B, N, S), dtype=np.float32),
        "spell_heal": np.zeros((B, N, S), dtype=np.float32),
        "spell_element": np.zeros((B, N, S), dtype=np.int32),
        "spell_ally": np.zeros((B, N, S), dtype=bool),
    }
    if tackle:
        arrays["tackle_block"] = BLOCK
        arrays["tackle_evade"] = EVADE
    return arrays


class TackleDuplicateSpecKeysTests(unittest.TestCase):
    def _write_pack(self, *, tackle):
        fd, name = tempfile.mkstemp(suffix=".npz")
        os.close(fd)
        self.addCleanup(os.unlink, name)
        np.savez(name, **make_arrays(tackle=tackle))
        return Path(name)

    def _assert_tackle(self, mapping, *, present):
        if present:
            np.testing.assert_array_equal(
                np.asarray(mapping["tackle_block"]), BLOCK)
            np.testing.assert_array_equal(
                np.asarray(mapping["tackle_evade"]), EVADE)
        else:
            self.assertNotIn("tackle_block", mapping)
            self.assertNotIn("tackle_evade", mapping)

    def test_labels_load_passes_tackle_through(self):
        for tackle in (True, False):
            with self.subTest(tackle=tackle):
                _raw, _tables, spec, _take = labels_load(
                    self._write_pack(tackle=tackle), B)
                self._assert_tackle(spec, present=tackle)

    def test_eval_main_passes_tackle_through(self):
        for tackle in (True, False):
            with self.subTest(tackle=tackle):
                captured = []

                def fake_rollout(params, tables, spec, cfg, arm):
                    captured.append(
                        {k: np.asarray(v) for k, v in spec.items()})
                    return np.zeros(B, dtype=np.int32)

                with tempfile.TemporaryDirectory() as tmp:
                    out_root = Path(tmp)
                    (out_root / "data" / "game_graph").mkdir(parents=True)
                    argv = ["prog", "--checkpoint", "x", "--data",
                            str(self._write_pack(tackle=tackle))]
                    with mock.patch.object(
                            ev, "load_params_config",
                            lambda p: (None, CFG)), \
                            mock.patch.object(ev, "rollout", fake_rollout), \
                            mock.patch.object(ev, "ROOT", out_root), \
                            mock.patch.object(sys, "argv", argv):
                        self.assertEqual(ev.main(), 0)
                self.assertTrue(captured)
                self._assert_tackle(captured[0], present=tackle)

    def test_autopsy_main_passes_tackle_through(self):
        for tackle in (True, False):
            with self.subTest(tackle=tackle):
                captured = []

                def fake_rollout(params, tables, spec, cfg, arm):
                    captured.append(
                        {k: np.asarray(v) for k, v in spec.items()})
                    return {"winner": np.zeros(B, dtype=np.int32),
                            "round": np.zeros(B, dtype=np.int32),
                            "hp": np.ones((B, N), dtype=np.float32),
                            "max_hp": np.ones((B, N), dtype=np.float32)}

                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "autopsy.json"
                    argv = ["prog", "--checkpoint", "x", "--data",
                            str(self._write_pack(tackle=tackle)),
                            "--out", str(out)]
                    with mock.patch.object(
                            fa, "load_params_config",
                            lambda p: (None, CFG)), \
                            mock.patch.object(fa, "rollout", fake_rollout), \
                            mock.patch.object(fa, "load_monsters", dict), \
                            mock.patch.object(
                                fa, "load_spell_mechanics", dict), \
                            mock.patch.object(sys, "argv", argv):
                        self.assertEqual(fa.main(), 0)
                self.assertTrue(captured)
                self._assert_tackle(captured[0], present=tackle)

    def test_kaggle_run_shard_initial_state_carries_tackle(self):
        for tackle in (True, False):
            with self.subTest(tackle=tackle):
                captured = {}

                def fake_rollout(params, state, tables, key):
                    captured["state"] = {
                        k: np.asarray(v) for k, v in state.items()}
                    return {"winner": np.zeros(B, dtype=np.int32)}

                rows = kf._run_shard(
                    self._write_pack(tackle=tackle), None, CFG, 4, B,
                    fake_rollout, False, 0, 0)
                self.assertEqual(len(rows), B)
                # _run_shard builds state via initial_state(spec, ...):
                # tackle keys in state <=> admitted into spec.
                self._assert_tackle(captured["state"], present=tackle)


if __name__ == "__main__":
    unittest.main()
