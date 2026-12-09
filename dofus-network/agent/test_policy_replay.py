"""The offline auditor shares the trained graph with the preview and never drives the host.

The SAE/probe sidecars (``tool_policy_sae.json``, ``tool_policy_probe.json``,
``tool_policy_hidden.onnx``) were deleted with the legacy artifacts. Loading is
fail-open: with no sidecars the replay scores the raw base graph and reports no
probe; with foreign sidecars (wrong ``model_sha256``) it does the same. The
present case is exercised with labelled synthetic sidecars in a temp directory
whose digests match the copied graph, never against the deleted artifacts.
"""
import hashlib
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

SYNTHETIC_HIDDEN_OUTPUT = "synthetic_hidden"


def _copy_base(directory, stem="other"):
    """Copy the shipped base graph and its metadata into a sidecar-free directory."""
    path = Path(directory) / f"{stem}.onnx"
    shutil.copyfile(BUNDLED_MODEL, path)
    shutil.copyfile(BUNDLED_MODEL.with_suffix(".json"), path.with_suffix(".json"))
    return path


def _synthetic_hidden_graph(directory, model_path, width):
    """A copy of the base graph plus one extra Identity-tap output (labelled synthetic)."""
    import onnx
    from onnx import helper

    graph = onnx.load(str(model_path))
    graph.graph.node.append(helper.make_node(
        "Identity", ["logits"], [SYNTHETIC_HIDDEN_OUTPUT], name="synthetic_hidden_tap"))
    graph.graph.output.append(helper.make_tensor_value_info(
        SYNTHETIC_HIDDEN_OUTPUT, onnx.TensorProto.FLOAT, [None, width]))
    hidden_path = Path(directory) / (Path(model_path).stem + "_hidden.onnx")
    onnx.save(graph, str(hidden_path))
    return hidden_path


def _write_synthetic_sidecars(directory, model_path, tools):
    """Probe + SAE sidecars bound to the copied graph by its real digest (synthetic)."""
    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    hidden_path = _synthetic_hidden_graph(directory, model_path, len(tools))
    hidden_sha = hashlib.sha256(hidden_path.read_bytes()).hexdigest()
    stem = Path(model_path).stem
    probe = {
        "model_sha256": digest,
        "hidden_output": SYNTHETIC_HIDDEN_OUTPUT,
        "hidden_model_sha256": hidden_sha,
        "enabled": True,
        "tau": 0.2121,
        "penalty": 0.25,
        "b": -10.0,
        "w": [0.0] * len(tools),
        "mean": [0.0] * len(tools),
        "std": [1.0] * len(tools),
        "read_only_tools": ["state.snapshot"],
    }
    Path(directory, stem + "_probe.json").write_text(json.dumps(probe), encoding="utf-8")
    sae = {
        "model_sha256": digest,
        "hidden_output": SYNTHETIC_HIDDEN_OUTPUT,
        "hidden_model_sha256": hidden_sha,
        "tools": tools,
        "steering": {
            "latent": 901,
            "alpha": 1.0,
            "logit_scale": 1.0,
            "d_off_map": [1.0] + [0.0] * (len(tools) - 1),
            "w_out": [[0.0] * len(tools) for _ in tools],
            "mask": {"feature": 0, "name": "synthetic", "threshold": 0.5},
        },
    }
    Path(directory, stem + "_sae.json").write_text(json.dumps(sae), encoding="utf-8")
    return probe


def _raw_logits(model_path, vector):
    session, _metadata, _digest = load_cpu_graph(model_path)
    return session.run(
        ["logits"], {session.get_inputs()[0].name: np.asarray([vector], dtype=np.float32)})[0][0]


class ReadOnlyReplayTests(unittest.TestCase):
    def test_fresh_snapshot_and_legacy_row_match_the_actual_graph(self):
        # Fail-open contract: in a sidecar-free copy the replay must score the
        # raw graph logits exactly and report no probe, steering or hidden output.
        with tempfile.TemporaryDirectory() as directory:
            path = _copy_base(directory)
            replay = PolicyReplay(path, stack_mode="off")
            vector = encode_snapshot(EXAMPLE)
            _session, labels, digest = load_cpu_graph(path)
            logits = _raw_logits(path, vector)
            for row, width in ((EXAMPLE, len(vector)), ({"x": vector[:features.FEATURE_COUNT]}, features.FEATURE_COUNT)):
                result = replay.score_snapshot(row)
                self.assertEqual(result["input_features"], width)
                self.assertEqual(result["model_sha256"], digest)
                self.assertIsNone(result["probe"])
                self.assertIsNone(replay.probe)
                self.assertIsNone(replay.steering)
                self.assertIsNone(replay.hidden_output)
                self.assertIsNone(replay.hidden_index)
                scores = {r["tool"]: r["score"] for r in result["ranking"]}
                np.testing.assert_allclose(
                    [scores[t] for t in labels["tools"]],
                    np.array(logits, dtype=np.float64), rtol=1e-6, atol=1e-6)

    def test_synthetic_sidecars_bound_to_the_graph_apply_the_probe_penalty(self):
        # Present case (labelled synthetic): sidecars whose model_sha256 matches
        # the copied graph load the hidden graph; the enabled probe fires
        # (score below tau) and non-read tools take exactly its penalty.
        try:
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx package unavailable to build the synthetic hidden graph")
        with tempfile.TemporaryDirectory() as directory:
            path = _copy_base(directory)
            tools = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["tools"]
            probe_payload = _write_synthetic_sidecars(directory, path, tools)
            replay = PolicyReplay(path, stack_mode="off")
            vector = encode_snapshot(EXAMPLE)
            result = replay.score_snapshot(EXAMPLE)
            self.assertEqual(replay.hidden_output, SYNTHETIC_HIDDEN_OUTPUT)
            self.assertEqual(replay.hidden_index, 2)
            self.assertIsNotNone(replay.probe)
            self.assertIsNotNone(replay.steering)
            self.assertIsNotNone(result["probe"])
            self.assertTrue(result["probe"]["enabled"])
            self.assertLess(result["probe"]["score"], float(probe_payload["tau"]))
            expected = np.array(_raw_logits(path, vector), dtype=np.float64)
            exempt = set(probe_payload["read_only_tools"])
            expected = expected - np.asarray(
                [0.0 if t in exempt else float(probe_payload["penalty"]) for t in tools])
            scores = {r["tool"]: r["score"] for r in result["ranking"]}
            np.testing.assert_allclose(
                [scores[t] for t in tools], expected, rtol=1e-6, atol=1e-6)

    def test_foreign_sidecars_cannot_override_the_graph(self):
        # Absent sidecars and foreign sidecars (labelled synthetic, wrong
        # model_sha256, hidden digest matching its file) both fail open: the
        # graph ranking is unchanged and no probe fires.
        with tempfile.TemporaryDirectory() as directory:
            path = _copy_base(directory)
            tools = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["tools"]
            baseline = PolicyReplay(path).score_snapshot(EXAMPLE)
            self.assertIsNone(baseline["probe"])
            foreign_hidden = b"synthetic foreign hidden graph"
            foreign_sha = hashlib.sha256(foreign_hidden).hexdigest()
            path.with_name("other_hidden.onnx").write_bytes(foreign_hidden)
            for suffix in ("_probe.json", "_sae.json"):
                block = {
                    "model_sha256": "0" * 64,
                    "hidden_output": SYNTHETIC_HIDDEN_OUTPUT,
                    "hidden_model_sha256": foreign_sha,
                    "enabled": True,
                    "tau": 0.2121,
                    "penalty": 99.0,
                    "b": -10.0,
                    "w": [0.0] * len(tools),
                    "mean": [0.0] * len(tools),
                    "std": [1.0] * len(tools),
                    "read_only_tools": ["state.snapshot"],
                    "tools": tools,
                }
                path.with_name("other" + suffix).write_text(json.dumps(block), encoding="utf-8")
            replay = PolicyReplay(path)
            result = replay.score_snapshot(EXAMPLE)
            self.assertIsNone(result["probe"])
            self.assertIsNone(replay.probe)
            self.assertIsNone(replay.hidden_output)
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
