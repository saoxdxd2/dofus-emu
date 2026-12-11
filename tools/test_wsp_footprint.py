"""Footprint screening laws for `tools/wsp_footprint.py`.

The laws under test, each pinned by the test that would move if it broke:

  zero        arm == base gives KL exactly 0.0 and no flips on every head
              (synthetic logits, then a real checkpoint on 8 real boards);
  masks       editing a masked-out logit moves nothing -- masked actions
              are excluded from the softmax support, not merely downweighted;
  affected    a perturbed leaf moves KL on its own head and flips its pick,
              while untouched heads stay at exactly 0;
  target      the target distribution is read on the *base* spell's row, so
              a spell flip alone does not manufacture target KL, and a pass
              pick has no target distribution at all;
  arms        `--edits` (leaf-diff JSON) and `--arm` (a full wsp_program
              payload pickle) describing the same edit give the same numbers.

The real-checkpoint test follows `test_wsp_surgery.py`'s pattern of driving
the tool's `main()` and reading its JSON back. The checkpoint and map are
gitignored local assets (present in a working checkout, absent in a fresh
clone), so that class skips itself when they cannot be found -- including
from a linked worktree, whose ancestors contain the main checkout.
"""

from __future__ import annotations

import importlib.util
import io
import json
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BRAIN = ROOT / "dofus-network"
for _p in (ROOT, BRAIN):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location(
    "wsp_footprint", Path(__file__).with_name("wsp_footprint.py"))
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def _find_asset(rel):
    for root in Path(__file__).resolve().parents:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


REAL_CHECKPOINT = _find_asset("dofus-network/models/encounter_selfplay.pkl")
REAL_MAP = _find_asset("dofus-network/data/maps/100139008.json")
REAL_DATA = _find_asset("dofus-network/data/game_graph/encounters_gen.npz")
# Wide (feat 81) encounter checkpoint: ancestor walk also reaches $HOME,
# where the salvaged warmstart staging lives.
CRA_WARMSTART = _find_asset(
    "kaggle-out/backup-tmp/final-dataset-staging/warmstart_cra_default.pkl")


def synthetic_board():
    """Actor-0 slices with base picks move=1, spell=1, target=2 (on row 1)."""
    base = {
        "move": np.array([0.0, 2.0, 1.0]),
        "spell": np.array([0.0, 5.0, 1.0, 0.0, -1.0]),
        "target": np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 4.0, 2.0, 0.0],
            [9.0, 9.0, 9.0, 9.0, 9.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    }
    masks = {
        "move": np.array([True, True, True]),
        "spell": np.ones(5, dtype=bool),
        "target": np.ones((5, 5), dtype=bool),
    }
    return base, masks


def copy_logits(base):
    return {k: np.array(v, dtype=np.float64, copy=True) for k, v in base.items()}


class FootprintLawTests(unittest.TestCase):
    def test_identity_arm_is_exactly_zero(self):
        base, masks = synthetic_board()
        record = fp.footprint_board(base, copy_logits(base), masks, spells=4)
        self.assertEqual(record["kl"],
                         {"move": 0.0, "spell": 0.0, "target": 0.0, "total": 0.0})
        self.assertEqual(record["flips"],
                         {"move": False, "spell": False, "target": False})
        self.assertFalse(record["any_flip"])
        self.assertEqual(record["picks"],
                         {"move": [1, 1], "spell": [1, 1], "target": [2, 2]})

    def test_masked_out_logits_move_nothing(self):
        base, masks = synthetic_board()
        masks["spell"] = np.array([True, True, True, True, False])
        edited = copy_logits(base)
        edited["spell"][4] += 999.0  # masked-out slot only
        edited["target"][1, 4] = 999.0
        masks["target"][1, 4] = False
        record = fp.footprint_board(base, edited, masks, spells=4)
        self.assertEqual(record["kl"]["spell"], 0.0)
        self.assertEqual(record["kl"]["target"], 0.0)
        self.assertFalse(record["any_flip"])

    def test_legal_logits_move_kl_and_flip(self):
        base, masks = synthetic_board()
        edited = copy_logits(base)
        edited["spell"][0] += 999.0  # legal slot overtakes the base pick
        record = fp.footprint_board(base, edited, masks, spells=4)
        self.assertGreater(record["kl"]["spell"], 0.0)
        self.assertTrue(record["flips"]["spell"])
        self.assertEqual(record["picks"]["spell"], [1, 0])
        # Untouched heads stay exactly zero; a spell flip alone does not
        # manufacture target KL (target is read on the base spell's row).
        self.assertEqual(record["kl"]["move"], 0.0)
        self.assertEqual(record["kl"]["target"], 0.0)
        self.assertFalse(record["flips"]["target"])

    def test_target_uses_base_spell_row(self):
        base, masks = synthetic_board()
        edited = copy_logits(base)
        edited["target"][2] = -999.0  # a different spell's row: not read
        record = fp.footprint_board(base, edited, masks, spells=4)
        self.assertEqual(record["kl"]["target"], 0.0)
        edited["target"][1, 1] += 999.0  # the base spell's row: pick moves
        record = fp.footprint_board(base, edited, masks, spells=4)
        self.assertGreater(record["kl"]["target"], 0.0)
        self.assertTrue(record["flips"]["target"])
        self.assertEqual(record["picks"]["target"], [2, 1])

    def test_pass_pick_has_no_target_distribution(self):
        base, masks = synthetic_board()
        base["spell"] = np.array([0.0, 1.0, 0.0, 0.0, 9.0])  # pass wins
        edited = copy_logits(base)
        edited["target"][:] = 999.0
        record = fp.footprint_board(base, edited, masks, spells=4)
        self.assertFalse(record["target_applicable"])
        self.assertIsNone(record["target_spell_base"])
        self.assertEqual(record["kl"]["target"], 0.0)
        self.assertIsNone(record["picks"]["target"][0])
        self.assertFalse(record["flips"]["target"])

    def test_single_legal_action_is_mask_forced(self):
        base, masks = synthetic_board()
        masks["spell"] = np.array([False, False, False, False, True])
        record = fp.footprint_board(base, copy_logits(base), masks, spells=4)
        self.assertTrue(record["mask_forced"]["spell"])
        self.assertEqual(record["legal"]["spell"], 1)
        self.assertEqual(record["picks"]["spell"], [4, 4])

    def test_no_legal_action_is_empty_not_a_crash(self):
        self.assertEqual(fp.masked_argmax([1.0, 2.0], [False, False]), -1)
        self.assertEqual(fp.kl_masked([1.0, 2.0], [9.0, 9.0], [False, False]), 0.0)
        self.assertTrue(np.all(fp.masked_softmax([1.0, 2.0], [False, False]) == 0.0))

    def test_summarize_ranks_only_flipped_by_total_kl(self):
        def record(board, total, flip_heads):
            return {"board": board, "row": board,
                    "kl": {"move": total, "spell": 0.0, "target": 0.0,
                           "total": total},
                    "flips": {h: h in flip_heads
                              for h in ("move", "spell", "target")},
                    "any_flip": bool(flip_heads),
                    "mask_forced": {"move": False, "spell": False,
                                     "target": False},
                    "target_applicable": True, "masks_identical": True,
                    "value_delta": 0.0}
        records = [record(0, 5.0, []), record(1, 1.0, ["move"]),
                   record(2, 9.0, ["spell"]), record(3, 2.0, ["target"])]
        summary, top = fp.summarize(records, topk=2)
        self.assertEqual([r["board"] for r in top], [2, 3])
        self.assertEqual(summary["flips"], {"move": 1, "spell": 1,
                                             "target": 1, "any": 3})
        self.assertEqual(summary["kl"]["move"]["mean"], 4.25)


def synthetic_params():
    return {
        "spell": (np.zeros((4, 5), dtype=np.float32),
                  np.zeros(5, dtype=np.float32)),
        "move": (np.zeros((4, 3), dtype=np.float32),
                 np.zeros(3, dtype=np.float32)),
        "t_bias": np.zeros((5, 5), dtype=np.float32),
        "blocks": [{"qkv": (np.zeros((4, 12), dtype=np.float32),
                            np.zeros(12, dtype=np.float32))}],
    }


class ApplyEditsTests(unittest.TestCase):
    def test_leaf_paths_aliases_and_original_untouched(self):
        params = synthetic_params()
        edited = fp.apply_edits(params, [
            {"leaf": "spell.bias", "index": [2], "delta": 8.0},
            {"leaf": "spell.weight", "index": [1, 3], "value": -2.0},
            {"leaf": "t_bias", "index": [1, 3], "delta": 1000.0},
            {"leaf": "blocks.0.qkv.bias", "index": [5], "delta": 3.0},
            {"leaf": "move.1", "index": [0], "delta": 1.5},
        ])
        self.assertEqual(float(edited["spell"][1][2]), 8.0)
        self.assertEqual(float(edited["spell"][0][1, 3]), -2.0)
        self.assertEqual(float(edited["t_bias"][1, 3]), 1000.0)
        self.assertEqual(float(edited["blocks"][0]["qkv"][1][5]), 3.0)
        self.assertEqual(float(edited["move"][1][0]), 1.5)
        self.assertIsInstance(edited["spell"], tuple)
        self.assertEqual(edited["spell"][0].dtype, np.float32)
        # Functional update: the base tree is untouched.
        self.assertEqual(float(params["spell"][1][2]), 0.0)
        self.assertEqual(float(params["t_bias"][1, 3]), 0.0)

    def test_bad_leaf_ambiguous_and_out_of_range_fail(self):
        params = synthetic_params()
        for edits in (
            [{"leaf": "nope.bias", "index": [0], "delta": 1.0}],
            [{"leaf": "spell.bias", "index": [0]}],
            [{"leaf": "spell.bias", "index": [0], "delta": 1.0, "value": 2.0}],
            [{"leaf": "spell.bias", "index": [9], "delta": 1.0}],
            [{"leaf": "spell.bias.deep", "index": [0], "delta": 1.0}],
        ):
            with self.assertRaises(ValueError):
                fp.apply_edits(params, edits)

    def test_load_edits_spec_file_inline_and_wrapper(self):
        body = [{"leaf": "move.bias", "index": [0], "delta": 5.0}]
        self.assertEqual(fp.load_edits_spec([json.dumps(body)]), body)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edits.json"
            path.write_text(json.dumps({"edits": body}), encoding="utf-8")
            self.assertEqual(fp.load_edits_spec([str(path)]), body)
        with self.assertRaises(ValueError):
            fp.load_edits_spec(["/nonexistent/edits.json"])
        with self.assertRaises(ValueError):
            fp.load_edits_spec(["move.bias[0]+=5"])


MOVE_EDITS = [{"leaf": "move.bias", "index": [0], "delta": 1000.0},
              {"leaf": "move.bias", "index": [1], "delta": -1000.0}]


def run_tool(tmp, name, extra):
    out = Path(tmp) / ("%s.json" % name)
    argv = ["--checkpoint", str(REAL_CHECKPOINT),
            "--map", str(REAL_MAP), "--data", str(REAL_DATA),
            "--boards", "8", "--json", str(out)] + extra
    with redirect_stdout(io.StringIO()):
        code = fp.main(argv)
    assert code == 0, "tool exited %r" % code
    return json.loads(out.read_text(encoding="utf-8"))


@unittest.skipUnless(REAL_CHECKPOINT and REAL_MAP and REAL_DATA,
                     "local checkpoint/map/data assets not found "
                     "(gitignored; present in a working checkout)")
class RealCheckpointTests(unittest.TestCase):
    def test_zero_law_and_perturbed_leaf_on_real_boards(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = run_tool(tmp, "identity", [])
            edits_path = Path(tmp) / "edits.json"
            edits_path.write_text(json.dumps(MOVE_EDITS), encoding="utf-8")
            perturbed = run_tool(tmp, "perturbed", ["--edits", str(edits_path)])
            arm_path = Path(tmp) / "arm.pkl"
            payload = pickle.loads(REAL_CHECKPOINT.read_bytes())
            payload["params"] = fp.apply_edits(payload["params"], MOVE_EDITS)
            payload["weight_space_program"] = {"head": "move"}
            arm_path.write_bytes(pickle.dumps(payload))
            armed = run_tool(tmp, "armed", ["--arm", str(arm_path)])

        zero = identity["summary"]
        self.assertEqual(zero["boards_attempted"], 8)
        self.assertGreater(zero["boards_used"], 0)
        self.assertEqual(zero["errors"], 0)
        for head in ("move", "spell", "target", "total"):
            self.assertEqual(zero["kl"][head]["mean"], 0.0, head)
            self.assertEqual(zero["kl"][head]["max"], 0.0, head)
        self.assertEqual(zero["flips"],
                         {"move": 0, "spell": 0, "target": 0, "any": 0})
        self.assertEqual(zero["masks_identical_boards"], zero["boards_used"])
        self.assertEqual(zero["value_delta_abs"]["max"], 0.0)

        moved = perturbed["summary"]
        self.assertEqual(moved["boards_used"], zero["boards_used"])
        # The move-bias leaf moves only the move head: real KL, real flips,
        # and spell/target bit-identical (that head's logits never changed).
        self.assertGreater(moved["kl"]["move"]["mean"], 0.0)
        self.assertGreater(moved["kl"]["move"]["max"], 0.0)
        self.assertGreater(moved["flips"]["move"], 0)
        self.assertEqual(moved["flips"]["spell"], 0)
        self.assertEqual(moved["flips"]["target"], 0)
        self.assertEqual(moved["kl"]["spell"]["mean"], 0.0)
        self.assertEqual(moved["kl"]["target"]["mean"], 0.0)
        self.assertEqual(moved["flips"]["any"], moved["flips"]["move"])
        self.assertGreaterEqual(len(perturbed["topk"]), 1)
        top = perturbed["topk"][0]
        self.assertTrue(top["flips"]["move"])
        self.assertIsNotNone(top["labels"]["move"][0])
        self.assertNotEqual(top["labels"]["move"][0], top["labels"]["move"][1])

        # The same edit as a wsp_program-style arm pickle numbers identically.
        self.assertAlmostEqual(armed["summary"]["kl"]["move"]["mean"],
                               moved["kl"]["move"]["mean"], places=6)
        self.assertEqual(armed["summary"]["flips"], moved["flips"])


class MissingAssetTests(unittest.TestCase):
    def test_missing_checkpoint_exits_2_without_traceback(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = fp.main(["--checkpoint", "/nonexistent/w49_missing.pkl"])
        self.assertEqual(code, 2)
        self.assertNotIn("Traceback", err.getvalue())
        self.assertIn("w49_missing.pkl", err.getvalue())


class BoardSourceGateTests(unittest.TestCase):
    """Footprint shares wsp_read's gate: width decides, data name does not."""

    def test_feat49_selfplay_feat81_encounter(self):
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        import wsp_read as wr

        def fake(feat, glob):
            z = lambda shape: np.zeros(shape, dtype=np.float32)  # noqa: E731
            return {"enc1": (z((feat, 4)), z(4)), "glob": (z((glob, 4)), z(4))}

        enc_data = "/kaggle/input/x/enc_cra_default.npz"
        self.assertEqual(
            wr.board_source_info({"feat_dim": 49, "global_dim": 9,
                                  "data": enc_data},
                                 params=fake(49, 9))["source"], "selfplay")
        self.assertEqual(
            wr.board_source_info({"feat_dim": 81, "global_dim": 13,
                                  "data": enc_data},
                                 params=fake(81, 13))["source"],
            "encounter_pack")


@unittest.skipUnless(CRA_WARMSTART,
                     "cra warmstart not found under any ancestor checkout")
class EncounterCheckpointTests(unittest.TestCase):
    def test_identity_on_wide_checkpoint_is_exactly_zero_kl(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "identity.json"
            with redirect_stdout(io.StringIO()):
                code = fp.main(["--checkpoint", str(CRA_WARMSTART),
                                "--boards", "8", "--json", str(out)])
            self.assertEqual(code, 0)
            document = json.loads(out.read_text(encoding="utf-8"))
        summary = document["summary"]
        self.assertEqual(summary["board_source"]["source"], "encounter_pack")
        self.assertEqual(summary["feat_dim"], 81)
        self.assertEqual(summary["global_dim"], 13)
        self.assertEqual(document["config"]["board_source"]["source"],
                         "encounter_pack")
        self.assertEqual(summary["boards_attempted"], 8)
        self.assertGreater(summary["boards_used"], 0)
        self.assertEqual(summary["errors"], 0)
        for head in ("move", "spell", "target", "total"):
            self.assertEqual(summary["kl"][head]["mean"], 0.0, head)
            self.assertEqual(summary["kl"][head]["max"], 0.0, head)
        self.assertEqual(summary["flips"],
                         {"move": 0, "spell": 0, "target": 0, "any": 0})
        self.assertEqual(summary["value_delta_abs"]["max"], 0.0)


if __name__ == "__main__":
    unittest.main()
