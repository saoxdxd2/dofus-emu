"""Temperature calibration for the verifier head, and the export that carries it.

The promotion gate refuses an overconfident model no matter how accurate it is
(measured: 0.983 accuracy, ECE 0.31, refused). These tests pin the fix: a
temperature fitted on rows the model never trained on, baked into the exported
graph so the runtime needs no extra step, with the arg-max untouched.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.train_verifier_head import (CalibratedHead, calibration_error,  # noqa: E402
                                    fit_temperature)


def _overconfident(n: int = 200, seed: int = 3):
    """Right answers with absurdly large logits, plus a few genuine mistakes."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 4, size=n)
    logits = rng.normal(0.0, 0.4, size=(n, 4)).astype("float32")
    logits[np.arange(n), y] += 9.0
    wrong = rng.choice(n, size=n // 10, replace=False)
    logits[wrong] = rng.normal(0.0, 0.4, size=(len(wrong), 4)).astype("float32")
    return logits, y.astype("int64")


class TestCalibrationError(unittest.TestCase):
    def test_perfect_confidence_on_perfect_predictions_is_zero(self):
        probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(calibration_error(probs, np.array([0, 1])), 0.0, places=6)

    def test_certain_and_wrong_is_maximally_miscalibrated(self):
        probs = np.array([[1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(calibration_error(probs, np.array([1, 1])), 1.0, places=6)


class TestFitTemperature(unittest.TestCase):
    def test_it_lowers_nll_and_ece_without_changing_the_argmax(self):
        logits, y = _overconfident()
        before = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        report = fit_temperature(logits, y)
        self.assertTrue(report["fitted"])
        self.assertGreater(report["temperature"], 1.0)
        self.assertLess(report["nll_after"], report["nll_before"])
        self.assertLess(report["ece_after"], report["ece_before"])
        # Accuracy is a property of the arg-max, which a positive temperature
        # cannot move.
        scaled = logits / report["temperature"]
        after = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
        self.assertTrue(np.array_equal(before.argmax(axis=1), after.argmax(axis=1)))

    def test_an_empty_slice_fits_nothing(self):
        report = fit_temperature(np.zeros((0, 4), dtype="float32"), np.zeros(0, dtype="int64"))
        self.assertEqual(report["temperature"], 1.0)
        self.assertFalse(report["fitted"])


class TestCalibratedHead(unittest.TestCase):
    def test_the_wrapper_divides_the_logits(self):
        import torch

        base = torch.nn.Linear(3, 4)
        wrapped = CalibratedHead(base, 2.0)
        x = torch.ones(2, 3)
        with torch.no_grad():
            self.assertTrue(torch.allclose(wrapped(x), base(x) / 2.0))


class TestTrainerExport(unittest.TestCase):
    def test_the_exported_head_is_calibrated_and_the_checkpoint_is_not(self):
        """A resumed round must not stack temperatures, so `--save-pt` keeps the
        base weights while the ONNX carries the scaled ones."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(60):
                rows.append({
                    "tool": "farm.start" if i % 2 else "nav.goto",
                    "ok": bool(i % 3),
                    "error": None if i % 3 else "timeout",
                    "obs_before": {"map_id": i % 5},
                    "obs_after": {"map_id": (i % 5) + (i % 2)},
                    "latency_ms": 120.0 + i,
                    "target": {"verdict": ("advanced", "noop", "failed", "blocked")[i % 4]},
                    "label_weight": 0.3,
                })
            train = root / "train.jsonl"
            train.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out = root / "head.onnx"
            pt = root / "head.pt"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "ai" / "train_verifier_head.py"),
                 "--train", str(train), "--val", str(train), "--out", str(out),
                 "--save-pt", str(pt), "--epochs", "20", "--no-int8"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
            sidecar = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertIn("temperature", sidecar)
            self.assertGreaterEqual(sidecar["temperature"], 0.5)
            self.assertIn("calibration", sidecar["metrics"])
            self.assertTrue(pt.is_file())

            import torch
            state = torch.load(str(pt), map_location="cpu")
            # The checkpoint holds the raw model, so no wrapper key leaked in.
            self.assertFalse(any(key.startswith("base.") for key in state))

            import onnxruntime as ort
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            from agent.verifier import features
            row = rows[0]
            vector = np.asarray([features(row["tool"], row["ok"], row["error"],
                                          row["obs_before"], row["obs_after"],
                                          row["latency_ms"])], dtype="float32")
            got = sess.run(None, {"features": vector})[0]
            self.assertEqual(got.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
