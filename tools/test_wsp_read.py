"""Board-source selection for `tools/wsp_read.py` (wide encounter checkpoints).

Laws pinned here:

  gate      feat_dim 49 -> selfplay board source even when ``data`` names an
            enc_* pack; feat 81 -> encounter_pack with the pack resolved
            from the checkpoint's data basename (explicit --pack-dir path
            wins over the dataset default);
  weights   a wide enc1/glob names every row instead of truncating at the
            legacy 49/9 labels;
  encounter a real cra warmstart (feat 81/13) reads pack boards: exit 0,
            decisions > 0, binding_errors == 0 (the 81-vs-49 matmul death);
  selfplay  a real feat-49 checkpoint keeps the plan_benchmark path --
            only where this checkout itself carries the checkpoint, data
            and map assets wsp_read defaults to (a linked worktree without
            them skips, the footprint-test pattern).

Real assets are gitignored local files, found by walking this file's
ancestors (a linked worktree resolves through the main checkout / home).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BRAIN = ROOT / "dofus-network"
for _p in (str(TOOLS), str(BRAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_read as wr  # noqa: E402


def _find_asset(rel):
    for root in Path(__file__).resolve().parents:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


CRA_WARMSTART = _find_asset(
    "kaggle-out/backup-tmp/final-dataset-staging/warmstart_cra_default.pkl")
SELFPLAY_CHECKPOINT = BRAIN / "models" / "encounter_selfplay.pkl"
SELFPLAY_ASSETS = (SELFPLAY_CHECKPOINT.is_file()
                   and (BRAIN / "data/game_graph/encounters_gen.npz").is_file()
                   and (BRAIN / "data/maps/100139008.json").is_file())


def fake_params(feat, glob):
    zeros = lambda shape: np.zeros(shape, dtype=np.float32)  # noqa: E731
    params = {
        "enc1": (zeros((feat, 4)), zeros(4)),
        "glob": (zeros((glob, 4)), zeros(4)),
        "t_bias": zeros((5, 5)),
        "blocks": [],
    }
    for name in ("move", "spell", "t_q", "t_k", "value1", "value2"):
        params[name] = (zeros((4, 5)), zeros(5))
    return params


class BoardSourceGateTests(unittest.TestCase):
    def test_feat49_is_selfplay_even_with_encounter_data_name(self):
        payload = {"feat_dim": 49, "global_dim": 9,
                   "data": "/kaggle/input/x/enc_cra_default.npz"}
        info = wr.board_source_info(payload, params=fake_params(49, 9))
        self.assertEqual(info["source"], "selfplay")
        self.assertEqual((info["feat_dim"], info["global_dim"]), (49, 9))
        self.assertIsNone(info["pack"])

    def test_feat81_is_encounter_and_resolves_pack_by_basename(self):
        payload = {"feat_dim": 81, "global_dim": 13,
                   "data": "/kaggle/input/x/enc_cra_default.npz"}
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "enc_cra_default.npz"
            pack.write_bytes(b"")
            info = wr.board_source_info(payload, params=fake_params(81, 13),
                                        pack_dir=tmp)
            self.assertEqual(info["source"], "encounter_pack")
            self.assertEqual(Path(info["pack"]), pack.resolve())

    def test_payload_stamps_alone_gate_without_params(self):
        info = wr.board_source_info({"feat_dim": 99, "global_dim": 17,
                                     "data": "enc_cra_boss.npz"})
        self.assertEqual(info["source"], "encounter_pack")
        self.assertEqual((info["feat_dim"], info["global_dim"]), (99, 17))

    def test_param_widths_win_over_payload_stamps_both_directions(self):
        # Widths are ground truth (the matmul check): disagreeing payload
        # stamps must not flip the board source either way.
        enc_named = "/kaggle/input/x/enc_cra_default.npz"
        info49 = wr.board_source_info(
            {"feat_dim": 81, "global_dim": 13, "data": enc_named},
            params=fake_params(49, 9))
        self.assertEqual(info49["source"], "selfplay")
        self.assertEqual((info49["feat_dim"], info49["global_dim"]), (49, 9))
        self.assertIsNone(info49["pack"])
        info81 = wr.board_source_info(
            {"feat_dim": 49, "global_dim": 9, "data": enc_named},
            params=fake_params(81, 13))
        self.assertEqual(info81["source"], "encounter_pack")
        self.assertEqual((info81["feat_dim"], info81["global_dim"]), (81, 13))

    def test_wide_weight_reading_names_every_row(self):
        reading = wr.weight_reading(fake_params(81, 13), n_spells=4, n_actors=5)
        self.assertEqual(len(reading["enc1_row_rms"]), 81)
        self.assertEqual(len(reading["glob_row_rms"]), 13)
        self.assertIn("spell3.log_heal_per_ap", reading["enc1_row_rms"])
        self.assertIn("feat49", reading["enc1_row_rms"])
        self.assertIn("global12", reading["glob_row_rms"])


@unittest.skipUnless(CRA_WARMSTART,
                     "cra warmstart not found under any ancestor checkout")
class EncounterCheckpointTests(unittest.TestCase):
    def test_cra_warmstart_reads_pack_boards_without_binding_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "read.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = wr.main(["--checkpoint", str(CRA_WARMSTART),
                                "--rows", "8", "--json", str(out)])
            self.assertEqual(code, 0)
            document = json.loads(out.read_text(encoding="utf-8"))
        summary = document["summary"]
        self.assertEqual(summary["board_source"]["source"], "encounter_pack")
        self.assertEqual(summary["feat_dim"], 81)
        self.assertEqual(summary["global_dim"], 13)
        self.assertEqual(summary["boards_attempted"], 8)
        self.assertGreater(summary["policy_decisions"], 0)
        self.assertEqual(summary["binding_errors"], 0)
        self.assertIsNone(summary["first_error"])


@unittest.skipUnless(SELFPLAY_ASSETS,
                     "this checkout lacks the selfplay checkpoint/data/map "
                     "assets wsp_read defaults to")
class SelfplayCheckpointTests(unittest.TestCase):
    def test_selfplay_keeps_plan_benchmark_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "read.json"
            with redirect_stdout(io.StringIO()):
                code = wr.main(["--checkpoint", str(SELFPLAY_CHECKPOINT),
                                "--rows", "8", "--json", str(out)])
            self.assertEqual(code, 0)
            document = json.loads(out.read_text(encoding="utf-8"))
        summary = document["summary"]
        self.assertEqual(summary["board_source"]["source"], "selfplay")
        self.assertEqual(summary["feat_dim"], 49)
        self.assertGreater(summary["policy_decisions"], 0)
        self.assertEqual(summary["binding_errors"], 0)


if __name__ == "__main__":
    unittest.main()
