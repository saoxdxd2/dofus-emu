"""Offline coverage of entrypoint learning setup and daemon store ownership."""
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.controller import Controller
from agent.learning_services import LearningServices, save_learning
from planning.experience import Event, ExperienceStore


class LearningServicesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="learning-services-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "DofusFarm"
        self.env = patch.dict("os.environ", {
            "LOCALAPPDATA": self.temp.name,
            "DOFUS_APP_DATA_ROOT": str(self.root),
            "DOFUS_BRAIN_AUTORELOAD": "0",
            "DOFUS_SCHEDULE_TAP": "1",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def pilot(self, instance="default"):
        return SimpleNamespace(
            runtime=SimpleNamespace(instance=instance),
            controller=Controller(state_dir=self.root / "controller", state_key=instance),
            ledger=None, experience=None, schedule_tap=None)

    def test_existing_cli_history_seeds_controller_and_keeps_paths(self):
        previous = ExperienceStore(log_path=self.root / "experience.jsonl",
                                   snapshot_path=self.root / "posteriors.json")
        for value in (1.0, 0.0):
            previous.record(Event(kind="beta", key="repair:incomplete:retry", value=value))
        previous.save()
        pilot = self.pilot()
        LearningServices().attach(pilot)

        stat = pilot.controller.stats()["strategies"]["incomplete:retry"]
        self.assertEqual((stat["n"], stat["ok"]), (2, 1))
        self.assertEqual(pilot.experience.snapshot_path, previous.snapshot_path)
        self.assertEqual(pilot.ledger.path, self.root / "objectives.default.json")
        self.assertIsNotNone(pilot.schedule_tap)
        self.assertEqual(pilot.schedule_tap.root, self.root)

    def test_daemon_pilots_share_experience_but_not_schedule_state(self):
        services = LearningServices(self.root, isolate_schedule=True)
        one, two = self.pilot("one"), self.pilot("two")
        services.attach(one)
        services.attach(two)
        self.assertIs(one.experience, two.experience)
        self.assertNotEqual(one.ledger.path, two.ledger.path)
        self.assertNotEqual(one.schedule_tap.root, two.schedule_tap.root)
        self.assertIsNot(one.schedule_tap.manager, two.schedule_tap.manager)
        for pilot in (one, two):
            manager = pilot.schedule_tap.manager
            self.assertIs(pilot.schedule_tap.experience, pilot.experience)
            self.assertIs(manager.economy.experience, pilot.experience)
            self.assertIs(manager.economy.cost.experience, pilot.experience)
            self.assertIs(manager.ranker.store, pilot.experience)

        one.experience.record(Event(kind="beta", key="repair:incomplete:retry", value=1))
        restarted = self.pilot("one")
        services.attach(restarted)
        self.assertIs(restarted.experience, two.experience)
        self.assertEqual(restarted.controller.stats()["strategies"]["incomplete:retry"]["ok"], 1)

    def test_concurrent_pilots_do_not_lose_updates_or_duplicate_log_rows(self):
        services = LearningServices(self.root, isolate_schedule=True)
        pilots = [self.pilot("one"), self.pilot("two")]
        for pilot in pilots:
            services.attach(pilot)
        start = threading.Barrier(2)

        def record(pilot, value):
            start.wait(timeout=5)
            for index in range(40):
                pilot.experience.record(Event(
                    kind="beta", key="repair:incomplete:retry", value=value,
                    meta={"instance": pilot.runtime.instance, "index": index}))
                if index % 7 == 0:
                    save_learning(pilot)
            save_learning(pilot)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(record, pilot, value)
                       for pilot, value in zip(pilots, (1.0, 0.0))]
            for future in futures:
                future.result(timeout=15)

        restored = ExperienceStore(log_path=self.root / "experience.jsonl",
                                   snapshot_path=self.root / "posteriors.json")
        self.assertEqual(restored.events_seen, 80)
        self.assertEqual(restored.get("repair:incomplete:retry").observed(), (40, 40))
        rows = [json.loads(line) for line in restored.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({(r["meta"]["instance"], r["meta"]["index"]) for r in rows}), 80)

    def test_instance_paths_are_contained_and_distinct(self):
        services = LearningServices(self.root, isolate_schedule=True)
        names = ("../outside", "..\\outside", "CON", "nul", "AUX", "COM1", "LPT9")
        pilots = [self.pilot(name) for name in names]
        for pilot in pilots:
            services.attach(pilot)
            self.assertEqual(pilot.ledger.path.parent, self.root)
            self.assertEqual(pilot.schedule_tap.root.parent, self.root / "planning")
            self.assertNotEqual(pilot.schedule_tap.root.name, pilot.runtime.instance)
        self.assertEqual(len({p.ledger.path for p in pilots}), len(pilots))
        self.assertEqual(len({p.schedule_tap.root for p in pilots}), len(pilots))

    def test_optional_services_remain_optional(self):
        services = LearningServices(self.root)
        pilot = self.pilot()
        with patch.object(services, "_store", side_effect=OSError("unavailable")):
            services.attach(pilot)
        self.assertIsNotNone(pilot.ledger)
        self.assertIsNone(pilot.experience)
        self.assertIsNone(pilot.schedule_tap)
        save_learning(pilot)

        pilot = self.pilot()
        with patch.dict("os.environ", {"DOFUS_SCHEDULE_TAP": "0"}):
            services.attach(pilot)
        self.assertIsNotNone(pilot.experience)
        self.assertIsNone(pilot.schedule_tap)

    def test_daemon_saves_a_failed_short_run_before_releasing_pilot(self):
        from agent.brain_daemon import BrainDaemon, BrainInstance

        daemon = BrainDaemon(log_dir=self.root, recorder_dir=self.root / "trajectories")
        daemon._ingest_live = lambda: False
        pilot = self.pilot("one")
        daemon._learning.attach(pilot)

        def fail_after_learning():
            pilot.experience.record(Event(kind="beta", key="repair:incomplete:retry", value=1))
            raise RuntimeError("test failure")

        pilot.run = fail_after_learning
        pilot.stop_client = lambda: None
        item = BrainInstance("one", ["test"], self.root / "one.jsonl", self.root / "stop", pilot)
        daemon._instances["one"] = item
        with patch("agent.brain_daemon.traceback.print_exc"):
            daemon._run_instance(item)
        self.assertEqual(item.state, "error")
        self.assertIsNone(item.pilot)
        saved = json.loads((self.root / "posteriors.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["events_seen"], 1)
        self.assertEqual(len((self.root / "experience.jsonl").read_text(encoding="utf-8").splitlines()), 1)

    def test_cli_entrypoint_attaches_and_saves_without_running_the_game(self):
        from agent import autopilot

        pilot = self.pilot("cli")
        runtime = SimpleNamespace(policy=object(), instance="cli")

        def fail_after_learning():
            self.assertIsNotNone(pilot.ledger)
            self.assertIsNotNone(pilot.schedule_tap)
            pilot.experience.record(Event(kind="beta", key="repair:incomplete:retry", value=1))
            raise RuntimeError("test failure")

        pilot.run = fail_after_learning
        pilot.stop_client = lambda: None
        with patch.object(autopilot, "AgentRuntime", return_value=runtime), \
                patch.object(autopilot, "_build_policy", return_value=object()), \
                patch.object(autopilot, "Autopilot", return_value=pilot), \
                patch("agent.jsonio.utf8_console"):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                autopilot.main(["--goal", "test", "--instance", "cli", "--dry-run", "--no-memory"])
        # CLI children isolate mutable learning per instance (autopilot.main:
        # isolate_experience=True), so the named child's snapshot lives under
        # experience/<instance>/ while the ledger stays at the root.
        saved = json.loads((self.root / "experience" / "cli" / "posteriors.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["events_seen"], 1)
        self.assertTrue((self.root / "objectives.cli.json").exists())


if __name__ == "__main__":
    unittest.main()
