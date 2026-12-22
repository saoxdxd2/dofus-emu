"""The gate's adaptive surfaces: markers, config, changed-scope, node tier, history."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools import gate


class GateAdaptableTests(unittest.TestCase):
    def test_marker_comment_classifies_a_suite(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test_marker.py"
            path.write_text("# gate: advisory, heavy\nimport os\n", encoding="utf-8")
            self.assertEqual(gate.markers(path), {"advisory", "heavy"})

    def test_marker_inside_a_string_literal_is_not_a_classification(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test_marker.py"
            path.write_text('TEXT = "# gate: skip"\n', encoding="utf-8")
            self.assertEqual(gate.markers(path), set())

    def test_config_lists_are_additive_and_skip_wins(self):
        rel = "tools/test_gate_adaptable.py"
        path = gate.ROOT / rel
        self.assertIn("advisory", gate.suite_tags(path, {"advisory": [rel]}))
        self.assertIn("skip", gate.suite_tags(path, {"skip": [rel]}))

    def test_node_tier_discovers_every_test_script_and_audit(self):
        found = [path.relative_to(gate.REPO).as_posix() for path in gate.node_suites()]
        self.assertGreaterEqual(len(found), 47)
        self.assertIn("tools/test_linux_input.js", found)
        self.assertIn(gate.NODE_AUDIT, found)

    def test_changed_code_selects_regression_and_docs_only_does_not(self):
        _py, _node, docs, regression = gate.select_changed(
            ["dofus-network/agent/planner.py"], gate.suites(), {})
        self.assertTrue(regression)
        self.assertFalse(docs)
        _py, _node, docs, regression = gate.select_changed(
            ["dofus-network/docs/CURRENT.md"], gate.suites(), {})
        self.assertTrue(docs)
        self.assertFalse(regression)

    def test_changed_module_selects_a_suite_that_imports_it(self):
        selected, _node, _docs, _reg = gate.select_changed(
            ["dofus-network/tools/gate.py"], gate.suites(), {})
        self.assertIn("tools/test_gate_training_filter.py", selected)

    def test_history_adapts_timeout_from_last_duration(self):
        history = {"suites": {"slow.py": {"last_seconds": 100, "last_verdict": "pass"}}}
        step = gate.Step("slow.py", ["true"])
        args = type("Args", (), {"timeout": 120, "node_timeout": 60,
                                 "max_timeout": 600, "no_adaptive_timeout": False})()
        self.assertEqual(gate.effective_budget(step, args, history), 260.0)
        self.assertEqual(gate.effective_budget(step, args, {}), 120.0)

    def test_history_round_trip_keeps_flakiness(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "history.json"
            rows = [{"suite": "a.py", "verdict": "pass", "seconds": 1.5, "retried": True},
                    {"suite": "b.py", "verdict": "advisory", "seconds": 2.0}]
            history = {}
            gate.save_history(path, history, rows, 3.0, 4)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["suites"]["a.py"]["flaky"], 1)
            self.assertEqual(saved["suites"]["b.py"]["consecutive_bad"], 1)
            self.assertEqual(saved["runs"][-1]["advisory"], 1)

    def test_list_shows_node_docs_and_heavy_tags(self):
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            rc = gate.main(["--list", "--skip-regression", "--training", "--only", "test_env_mechanics"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("combat/test_env_mechanics.py  [training]  [heavy]", text)


if __name__ == "__main__":
    unittest.main()
