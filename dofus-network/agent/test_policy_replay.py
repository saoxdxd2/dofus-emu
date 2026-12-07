"""The offline auditor shares the trained graph with the preview and never drives the host."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from agent import features
from agent.local_policy import BUNDLED_MODEL, EXAMPLE, encode_snapshot, load_cpu_graph
from agent.planner import QuestPlanner
from agent.planner_nn import NNPlanner
from agent.policy_replay import PolicyReplay


class ReadOnlyReplayTests(unittest.TestCase):
    def test_fresh_snapshot_and_legacy_row_match_the_actual_graph(self):
        replay = PolicyReplay(BUNDLED_MODEL, stack_mode="off")
        vector = encode_snapshot(EXAMPLE)
        session, labels, digest = load_cpu_graph(BUNDLED_MODEL)
        logits = session.run(["logits"], {session.get_inputs()[0].name: np.asarray([vector], dtype=np.float32)})[0][0]
        probe_payload = json.loads(
            BUNDLED_MODEL.with_name("tool_policy_probe.json").read_text(encoding="utf-8"))
        for row, width in ((EXAMPLE, len(vector)), ({"x": vector[:features.FEATURE_COUNT]}, features.FEATURE_COUNT)):
            result = replay.score_snapshot(row)
            self.assertEqual(result["input_features"], width)
            self.assertEqual(result["model_sha256"], digest)
            scores = {r["tool"]: r["score"] for r in result["ranking"]}
            # The shipped probe is enabled for this checkpoint: when it fires
            # (score below tau) non-read tools take the penalty, exactly as
            # _apply_transition_probe applies it -- expected scores are the
            # raw graph logits minus that penalty, nothing else.
            expected = np.array(logits, dtype=np.float64)
            last = replay.last_probe or {}
            if last.get("enabled") and last.get("score", 1.0) < float(probe_payload["tau"]):
                exempt = set(probe_payload["read_only_tools"])
                expected = expected - np.asarray(
                    [0.0 if t in exempt else float(probe_payload["penalty"])
                     for t in labels["tools"]])
            np.testing.assert_allclose([scores[t] for t in labels["tools"]], expected, rtol=1e-6, atol=1e-6)
            self.assertTrue(result["probe"]["enabled"])

    def test_foreign_sidecars_cannot_override_the_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.onnx"
            shutil.copyfile(BUNDLED_MODEL, path)
            shutil.copyfile(BUNDLED_MODEL.with_suffix(".json"), path.with_suffix(".json"))
            baseline = PolicyReplay(path).score_snapshot(EXAMPLE)
            self.assertIsNone(baseline["probe"])
            for suffix in ("_probe.json", "_sae.json"):
                block = json.loads(BUNDLED_MODEL.with_name("tool_policy" + suffix).read_text(encoding="utf-8"))
                block["model_sha256"] = "0" * 64
                path.with_name("other" + suffix).write_text(json.dumps(block), encoding="utf-8")
            shutil.copyfile(BUNDLED_MODEL.with_name("tool_policy_hidden.onnx"), path.with_name("other_hidden.onnx"))
            result = PolicyReplay(path).score_snapshot(EXAMPLE)
            self.assertIsNone(result["probe"])
            self.assertEqual(result["ranking"], baseline["ranking"])
            gate = path.with_name("consult_gate.json")
            for digest, deferred in ((baseline["model_sha256"], True), ("0" * 64, False)):
                gate.write_text(json.dumps({"floor": 10000, "model_sha256": digest}), encoding="utf-8")
                result = PolicyReplay(path).score_snapshot(EXAMPLE)
                self.assertEqual(result["deferral_reason"], "calibrated_margin" if deferred else None)

    def test_host_uses_its_original_planning_entry(self):
        with mock.patch.object(PolicyReplay, "_ensure_replay_model", side_effect=AssertionError("unexpected replay")), \
                mock.patch.object(QuestPlanner, "plan_objective", return_value=None):
            host = NNPlanner(level_hint=60, stack_mode="shadow")
            host._ensure_model()
            self.assertIsNone(host.plan_objective({}, 0, {}, {}))
            self.assertIs(NNPlanner.choose, QuestPlanner.choose)
            self.assertFalse(host._model_loaded)


if __name__ == "__main__":
    unittest.main()
