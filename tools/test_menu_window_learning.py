"""The menu-to-window table is learned from observations and persisted.

`_UI_WINDOWS` used to be game knowledge written into Python. It is a seed now:
`ui.tap` reports the windows before and after a press, the pair goes into the
knowledge base, and the next planner adopts it. These checks drive the real
`QuestPlanner`, the real `KnowledgeStore` and the real Autopilot helper.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1] / "dofus-network"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.autopilot import Autopilot  # noqa: E402
from agent.knowledge_store import KnowledgeStore  # noqa: E402
from agent.planner import QuestPlanner  # noqa: E402


def harness(policy, store=None):
    """Just the attributes the two learning helpers read from an Autopilot."""
    executor = SimpleNamespace(store=store)
    fake = SimpleNamespace(runtime=SimpleNamespace(policy=policy, executor=executor))
    fake._remember_menu_window = lambda menu, window: Autopilot._remember_menu_window(
        fake, menu, window)
    return fake


def tap(menu, **args):
    return SimpleNamespace(tool="ui.tap", args=dict(args, menu=menu))


class MenuWindowLearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="menu-window-learning-")
        self.addCleanup(self.tmp.cleanup)
        self.store_path = Path(self.tmp.name) / "knowledge.jsonl"

    def test_the_seed_is_a_seed_not_the_final_answer(self):
        planner = QuestPlanner()
        self.assertEqual(planner.menu_window_for("Bag"), "equipment")
        self.assertIsNone(planner.menu_window_for("Carac"))
        self.assertTrue(planner.learn_menu_window("Carac", "characteristic"))
        self.assertEqual(planner.menu_window_for("Carac"), "characteristic")
        self.assertFalse(planner.learn_menu_window("Carac", "characteristic"))
        self.assertTrue(planner.learn_menu_window("Carac", "stats"))
        self.assertEqual(planner.menu_window_for("Carac"), "stats")

    def test_a_press_that_opens_exactly_one_window_is_learned(self):
        planner, store = QuestPlanner(), KnowledgeStore(self.store_path)
        autopilot = harness(planner, store)
        before = {"open_windows": []}
        after = {"open_windows": ["characteristic"]}
        Autopilot._learn_menu_window(autopilot, before, after, tap("Carac"))
        self.assertEqual(planner.menu_window_for("Carac"), "characteristic")
        facts = {str(f.key): f.value for f in store.find("menu_window")}
        self.assertEqual(facts.get("Carac"), "characteristic")

    def test_a_noop_or_an_ambiguous_press_teaches_nothing(self):
        planner, store = QuestPlanner(), KnowledgeStore(self.store_path)
        autopilot = harness(planner, store)
        Autopilot._learn_menu_window(
            autopilot, {"open_windows": ["world"]},
            {"open_windows": ["world"]}, tap("Map"))
        Autopilot._learn_menu_window(
            autopilot, {"open_windows": []},
            {"open_windows": ["world", "quest"]}, tap("Book"))
        Autopilot._learn_menu_window(
            autopilot, {}, {"open_windows": ["shop"]},
            SimpleNamespace(tool="ui.tap", args={}))
        self.assertIsNone(planner.menu_window_for("Map"))
        self.assertIsNone(planner.menu_window_for("Book"))
        self.assertEqual(list(store.find("menu_window")), [])

    def test_the_next_start_adopts_the_learned_pair(self):
        planner, store = QuestPlanner(), KnowledgeStore(self.store_path)
        autopilot = harness(planner, store)
        Autopilot._learn_menu_window(
            autopilot, {}, {"open_windows": ["characteristic"]}, tap("Carac"))

        reloaded = KnowledgeStore(self.store_path)
        fresh = QuestPlanner()
        self.assertEqual(Autopilot._seed_menu_windows(harness(fresh, reloaded)), 1)
        self.assertEqual(fresh.menu_window_for("Carac"), "characteristic")


if __name__ == "__main__":
    unittest.main(verbosity=1)
