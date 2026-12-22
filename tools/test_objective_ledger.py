"""The objective ledger's own suite: belief, evidence and what survives a reload.

Run directly (`python tools/test_objective_ledger.py`) by the regression gate. It uses a
real ledger and a real file in a temporary directory, because the behaviour under test is
mostly what is still true after `save()`/`load()`.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "dofus-network"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.objective_ledger import (  # noqa: E402
    MAX_TRIES,
    ObjectiveLedger,
)


def observation(quest_id=10, objective_id=20, type_id=1, completed=0,
                map_id=100, level=50, text="bring the sheet", items=()):
    return {
        "current_objective": {"quest_id": quest_id, "objective_id": objective_id,
                              "text": text},
        "ready_objectives": [{"quest_id": quest_id, "objective_id": objective_id,
                              "type_id": type_id, "text": text}],
        "objectives_completed": completed,
        "map": {"map_id": map_id},
        "character": {"level": level},
        "inventory": {"items": list(items)},
    }


class ObjectiveLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="objective-ledger-")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "nested" / "ledger.json"

    def test_sync_uses_the_ready_objective_not_the_tracker_pointer(self):
        led = ObjectiveLedger(self.path)
        obs = observation()
        obs["ready_objectives"][0]["quest_id"] = 11
        obs["ready_objectives"][0]["objective_id"] = 21
        rec = led.sync(obs)
        self.assertEqual((rec.quest_id, rec.objective_id), (11, 21))
        self.assertEqual(rec.status, "ready")
        self.assertEqual(rec.text, "bring the sheet")

    def test_confirm_is_about_this_objective_only(self):
        led = ObjectiveLedger(self.path)
        before = observation()
        rec = led.sync(before)
        after = observation(completed=1)
        after["objectives_completed"] = 1
        self.assertTrue(led.confirm(rec, before, after))
        self.assertEqual(rec.status, "closed")
        other = observation()
        rec2 = led.sync(other)
        world_only = observation(map_id=999)
        self.assertFalse(led.confirm(rec2, other, world_only))

    def test_a_refusal_is_evidence_and_a_noop_gets_the_retry_budget(self):
        led = ObjectiveLedger(self.path)
        obs = observation()
        rec = led.sync(obs)
        hyp = led.next_hypothesis(rec, obs)
        self.assertEqual(hyp.tool, "quest.advance")
        self.assertFalse(led.record(rec, hyp, obs, obs, verdict="failed"))
        self.assertTrue(hyp.refuted)
        self.assertEqual(rec.status, "blocked")
        self.assertIn("quest.advance", rec.block_reason)

        fresh = ObjectiveLedger(Path(self.tmp.name) / "fresh.json")
        obs2 = observation()
        rec2 = fresh.sync(obs2)
        hyp2 = fresh.next_hypothesis(rec2, obs2)
        self.assertIsNotNone(hyp2)
        for _ in range(MAX_TRIES - 1):
            fresh.record(rec2, hyp2, obs2, obs2, verdict="noop")
        self.assertFalse(hyp2.refuted)
        fresh.record(rec2, hyp2, obs2, obs2, verdict="noop")
        self.assertTrue(hyp2.refuted)

    def test_a_server_counted_refusal_is_learned_and_survives_reload(self):
        led = ObjectiveLedger(self.path)
        obs = observation(type_id=0)
        rec = led.sync(obs)
        hyp = led.next_hypothesis(rec, obs)
        self.assertEqual(hyp.tool, "quest.advance")
        reason = ("objective 20 (QuestObjectiveFreeForm) is completed by the server; "
                  "perform the action instead of claiming it")
        self.assertFalse(led.record(rec, hyp, obs, obs, verdict="failed", reason=reason))
        self.assertEqual(led.server_counted_types, {0})

        reloaded = ObjectiveLedger(self.path)
        self.assertEqual(reloaded.server_counted_types, {0})
        obs2 = observation(type_id=0, text="open your bag",
                           items=[{"gid": 7, "uid": 99, "object_uid": 99}])
        rec2 = reloaded.sync(obs2)
        # The claim is suppressed; the bag hypothesis survives because it came from
        # the objective's own text, not from the refused type.
        self.assertEqual(reloaded.next_hypothesis(rec2, obs2).tool, "ui.tap")

    def test_a_blocked_objective_reopens_when_the_world_changes(self):
        led = ObjectiveLedger(self.path)
        obs = observation()
        rec = led.sync(obs)
        hyp = led.next_hypothesis(rec, obs)
        led.record(rec, hyp, obs, obs, verdict="failed")
        self.assertEqual(rec.status, "blocked")
        rec = led.sync(observation(map_id=101))
        self.assertEqual(rec.status, "ready")
        self.assertEqual(rec.block_reason, "")

    def test_the_record_round_trips_through_disk(self):
        led = ObjectiveLedger(self.path, instance="dofus-04")
        obs = observation()
        rec = led.sync(obs)
        led.next_hypothesis(rec, obs)
        led.save()
        reloaded = ObjectiveLedger(self.path)
        self.assertEqual(len(reloaded.records), 1)
        saved = reloaded.records[rec.key()]
        self.assertEqual(saved.hypotheses[0].tool, "quest.advance")
        self.assertEqual(saved.status, "ready")


if __name__ == "__main__":
    unittest.main(verbosity=1)
