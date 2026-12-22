"""The live-fight hook into the mastery record, exercised for real.

The wiring is only worth anything if a resolved fight actually reaches
`combat/mastery.py` with the right members: the outcome row carries the verdict
but not the enemy group, so the hook has to read the pending estimate before
`resolve` clears it. These tests run the hook itself against a temporary
mastery directory rather than only checking that the call exists.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from agent.autopilot import Autopilot
from combat.mastery import MonsterCatalog

REPO = Path(__file__).resolve().parent.parent


def _pending(members, level=61):
    return {
        "at": 1000.0,
        "estimate": {
            "player": {"level": level},
            "enemies": {"members": members},
        },
    }


def _outcome(won, fight_id=42):
    return {"session": "run1", "fight_id": fight_id, "started_at": 1000.0,
            "won": won, "hp_loss": 12.0}


class TestMasteryHook(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._env = patch.dict(os.environ, {"DOFUS_MASTERY_DIR": str(self.root)})
        self._env.start()
        self.pilot = SimpleNamespace(_mastery=None, session="run1")

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _state(self):
        return json.loads((self.root / "state.json").read_text(encoding="utf-8"))

    def test_a_resolved_win_records_every_member_of_the_group(self):
        """The hook runs against the real catalogue, so ids are looked up by name."""
        catalog = MonsterCatalog()
        royal = catalog.resolve("Bouftou Royal")
        plain = catalog.resolve("Bouftou")
        self.assertIsNotNone(royal)
        self.assertIsNotNone(plain)
        Autopilot._note_mastery(self.pilot, _pending([
            {"monster_id": royal, "name": "Bouftou Royal"},
            {"monster_id": plain, "name": "Bouftou"},
        ]), _outcome(True))
        targets = self._state()["targets"]
        self.assertEqual(sorted(targets, key=int), sorted([str(royal), str(plain)], key=int))
        self.assertEqual(targets[str(royal)]["wins"], 1)
        self.assertEqual(targets[str(royal)]["is_boss"], True)
        self.assertEqual(self._state()["player_level"], 61.0)

    def test_an_unresolved_fight_is_neither_win_nor_loss(self):
        Autopilot._note_mastery(self.pilot, _pending([{"monster_id": 1}]),
                                _outcome(None))
        entry = self._state()["targets"]["1"]
        self.assertEqual((entry["wins"], entry["losses"], entry["unresolved"]), (0, 0, 1))

    def test_a_loss_is_recorded_as_a_loss(self):
        Autopilot._note_mastery(self.pilot, _pending([{"monster_id": 1}]),
                                _outcome(False, fight_id=43))
        entry = self._state()["targets"]["1"]
        self.assertEqual((entry["wins"], entry["losses"]), (0, 1))
        self.assertEqual(entry["tier"], "failing")

    def test_garbage_never_breaks_the_loop(self):
        for pending, outcome in (
            (None, None),
            ({}, {}),
            ({"estimate": None}, {"won": True}),
            ({"estimate": {"enemies": {"members": "not a list"}}}, {"won": True}),
            ({"estimate": {"enemies": {"members": [None, 3.5, {}]}}}, {"won": "yes"}),
        ):
            Autopilot._note_mastery(self.pilot, pending, outcome)

    def test_the_hook_reads_the_claim_before_resolve_clears_it(self):
        source = (REPO / "agent" / "autopilot.py").read_text(encoding="utf-8")
        self.assertIn("pending = self.fight_log.pending", source)
        self.assertIn("self._note_mastery(pending, outcome)", source)
        self.assertLess(source.index("pending = self.fight_log.pending"),
                        source.index("outcome = self.fight_log.resolve(after"))
        self.assertIn('"kind": "fight_outcome"', source)

    def test_session_end_reports_progress_and_never_raises(self):
        """The close line reports the catalogue denominator and cannot fail a run."""
        catalog = MonsterCatalog()
        royal = catalog.resolve("Bouftou Royal")
        Autopilot._note_mastery(
            self.pilot,
            _pending([{"monster_id": royal, "name": "Bouftou Royal"}]),
            _outcome(True))
        with self.assertLogs("agent.autopilot", level="INFO") as captured:
            Autopilot._log_mastery_summary(self.pilot)
        self.assertTrue(any("[autopilot] mastery:" in line for line in captured.output))
        # A hand-built shim without _mastery, or a broken coverage, is a no-op.
        Autopilot._log_mastery_summary(SimpleNamespace())
        broken = SimpleNamespace(_mastery=SimpleNamespace(coverage=lambda: 1 / 0))
        Autopilot._log_mastery_summary(broken)

    def test_in_process_learning_flushes_before_the_close_guard(self):
        """Runs whose close pipeline is off must not lose prompt learning."""
        source = (REPO / "agent" / "autopilot.py").read_text(encoding="utf-8")
        close = source[source.index("def _close_session"):source.index("def _run(")]
        guard = close.index("if not session_close_enabled(")
        self.assertLess(close.index("self._flush_self_improve()"), guard)
        self.assertLess(close.index("self._log_mastery_summary()"), guard)


if __name__ == "__main__":
    unittest.main()
