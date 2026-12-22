"""The per-target mastery record: tiers, curriculum, and honest denominators.

Each test states the rule it pins, because the failure modes here are quiet:
an unresolved fight counted as a win, a re-ingested ledger double counting, or a
"mastered" label that a single lucky fight earned.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from combat.mastery import (MIN_WINS_MASTERED, Mastery, MonsterCatalog, main,
                            norm, tier_of)

CATALOGUE = [
    {"id": 1, "name_fr": "Bouftou", "name_en": "Bouftou", "name_es": "Bouftou",
     "is_boss": False, "grades": [{"grade": 1, "level": 10}]},
    {"id": 2, "name_fr": "Bouftou Royal", "name_en": "Royal Bouftou",
     "name_es": "Bouftou Real", "is_boss": True,
     "grades": [{"grade": 1, "level": 60}]},
    {"id": 3, "name_fr": "Minotoror", "name_en": "Minotoror",
     "name_es": "Minotoror", "is_boss": True,
     "grades": [{"grade": 1, "level": 120}]},
    {"id": 4, "name_fr": "Gelée Royale Bleuet", "name_en": "Royal Blueberry Jelly",
     "name_es": "Gelatina Real", "is_boss": True,
     "grades": [{"grade": 1, "level": 60}]},
]


def _catalogue() -> MonsterCatalog:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "monsters.json"
        path.write_text(json.dumps(CATALOGUE), encoding="utf-8")
        return MonsterCatalog(path)


class TestNorm(unittest.TestCase):
    def test_accents_and_case_do_not_split_a_name(self):
        self.assertEqual(norm("Gelée Royale"), norm("GELEE  royale"))


class TestCatalog(unittest.TestCase):
    def setUp(self):
        self.catalog = _catalogue()

    def test_resolves_ids_names_and_member_dicts(self):
        self.assertEqual(self.catalog.resolve(2), 2)
        self.assertEqual(self.catalog.resolve("Royal Bouftou"), 2)
        self.assertEqual(self.catalog.resolve({"monster_id": 3}), 3)
        self.assertEqual(self.catalog.resolve({"name": "bouftou real"}), 2)

    def test_an_unknown_id_is_still_an_identity(self):
        """A fight log recorded it, so dropping it would lose real evidence."""
        self.assertEqual(self.catalog.resolve({"monster_id": 9999}), 9999)
        self.assertIsNone(self.catalog.resolve("not a monster"))

    def test_level_is_the_lowest_grade(self):
        self.assertEqual(self.catalog.level(2), 60)


class TestTiers(unittest.TestCase):
    def test_one_win_is_beaten_not_mastered(self):
        entry = {"fights": 1, "wins": 1, "losses": 0}
        self.assertEqual(tier_of(entry), "beaten")

    def test_mastery_needs_repeated_and_reliable_wins(self):
        entry = {"fights": MIN_WINS_MASTERED, "wins": MIN_WINS_MASTERED, "losses": 0}
        self.assertEqual(tier_of(entry), "mastered")
        shaky = {"fights": 12, "wins": 4, "losses": 8}
        self.assertEqual(tier_of(shaky), "beaten")

    def test_losses_only_is_failing_and_unresolved_is_neither(self):
        self.assertEqual(tier_of({"fights": 2, "wins": 0, "losses": 2}), "failing")
        self.assertEqual(tier_of({"fights": 2, "wins": 0, "losses": 0}), "unresolved")
        self.assertEqual(tier_of({}), "untried")


class TestRecord(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mastery = Mastery(root=self.root, catalog=_catalogue())

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_win_counts_for_every_distinct_member_once(self):
        updated = self.mastery.record(
            [{"monster_id": 1}, {"monster_id": 1}, {"monster_id": 2}],
            True, session="s1", fight_id=7, started_at=100.0)
        self.assertEqual(sorted(updated), [1, 2])
        self.assertEqual(self.mastery.target(1)["wins"], 1)
        self.assertEqual(self.mastery.target(2)["wins"], 1)
        self.assertEqual(self.mastery.target(2)["is_boss"], True)

    def test_an_unresolved_fight_is_neither_win_nor_loss(self):
        self.mastery.record([1], None, session="s1", fight_id=8, started_at=101.0)
        row = self.mastery.target(1)
        self.assertEqual((row["wins"], row["losses"], row["unresolved"]), (0, 0, 1))
        self.assertEqual(row["tier"], "unresolved")
        self.assertIsNone(row["win_rate"])

    def test_the_same_event_is_never_counted_twice(self):
        first = self.mastery.record([1], True, session="s1", fight_id=9, started_at=102.0)
        again = self.mastery.record([1], True, session="s1", fight_id=9, started_at=102.0)
        self.assertEqual(first, [1])
        self.assertEqual(again, [])
        self.assertEqual(self.mastery.target(1)["fights"], 1)

    def test_a_second_session_sees_the_persisted_record(self):
        self.mastery.record([2], True, session="s1", fight_id=10, started_at=103.0)
        fresh = Mastery(root=self.root, catalog=_catalogue())
        self.assertEqual(fresh.target(2)["wins"], 1)
        self.assertEqual(fresh.target(2)["tier"], "beaten")

    def test_unknown_targets_are_ignored_rather_than_invented(self):
        self.assertEqual(self.mastery.record(["nonsense"], True, session="s"), [])

    def test_hp_loss_keeps_the_best_and_the_total(self):
        self.mastery.record([1], True, session="s", fight_id=1, started_at=1.0, hp_loss=25.0)
        self.mastery.record([1], True, session="s", fight_id=2, started_at=2.0, hp_loss=11.0)
        row = self.mastery.target(1)
        self.assertEqual(row["best_hp_loss"], 11.0)
        self.assertAlmostEqual(row["hp_loss_total"], 36.0)


class TestCoverageAndCurriculum(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mastery = Mastery(root=self.root, catalog=_catalogue())

    def tearDown(self):
        self._tmp.cleanup()

    def test_coverage_reports_against_the_whole_catalogue(self):
        self.mastery.record([2], True, session="s", fight_id=1, started_at=1.0)
        coverage = self.mastery.coverage()
        self.assertEqual(coverage["catalogue"], 4)
        self.assertEqual(coverage["bosses"], 3)
        self.assertEqual(coverage["tracked"], 1)
        self.assertEqual(coverage["untried"], 3)
        self.assertEqual(coverage["bosses_beaten"], 1)
        self.assertEqual(coverage["tiers"]["beaten"], 1)

    def test_curriculum_prefers_untried_easy_targets_and_skips_out_of_reach(self):
        rows = self.mastery.next_targets(level=60, margin=0, limit=10)
        names = [row["name"] for row in rows]
        self.assertIn("Bouftou", names)
        self.assertNotIn("Minotoror", names)          # level 120 is out of reach
        self.assertEqual(names[0], "Bouftou")           # easiest untried first
        self.assertTrue(all(row["tier"] == "untried" for row in rows))

    def test_a_mastered_target_leaves_the_curriculum(self):
        for fight in range(MIN_WINS_MASTERED):
            self.mastery.record([1], True, session="s", fight_id=fight, started_at=float(fight))
        self.assertEqual(self.mastery.target(1)["tier"], "mastered")
        self.assertNotIn(1, [row["monster_id"] for row in self.mastery.next_targets(level=200)])
        self.assertIn(1, [row["monster_id"] for row in self.mastery.next_targets(
            level=200, include_mastered=True)])

    def test_bosses_can_be_excluded(self):
        rows = self.mastery.next_targets(level=200, include_bosses=False)
        self.assertTrue(all(not row["is_boss"] for row in rows))


class TestIngest(unittest.TestCase):
    def _ledger(self, path: Path) -> None:
        start = {
            "kind": "fight_start", "session": "run1", "at": 1000.0, "fight_id": 42,
            "estimate": {
                "player": {"level": 61},
                "enemies": {"members": [{"monster_id": 2, "name": "Bouftou Royal"},
                                        {"monster_id": 1, "name": "Bouftou"}]},
            },
        }
        outcome = {
            "kind": "fight_outcome", "session": "run1", "at": 1100.0,
            "started_at": 1000.0, "fight_id": 42, "won": True, "hp_loss": 12.0,
        }
        orphan = {"kind": "fight_outcome", "session": "run1", "at": 1200.0,
                  "started_at": 900.0, "fight_id": 41, "won": False}
        path.write_text("\n".join(json.dumps(r) for r in (start, outcome, orphan)) + "\n",
                        encoding="utf-8")

    def test_ingest_pairs_starts_with_outcomes_and_is_idempotent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "fight_outcomes.jsonl"
            self._ledger(ledger)
            mastery = Mastery(root=root / "state", catalog=_catalogue())
            first = mastery.ingest([ledger])
            self.assertEqual(first["paired"], 1)
            self.assertEqual(first["skipped"], 1)      # the orphan has no start row
            self.assertEqual(first["recorded"], 1)
            self.assertEqual(mastery.target(2)["wins"], 1)
            self.assertEqual(mastery.target(1)["wins"], 1)
            self.assertEqual(mastery.coverage()["player_level"], 61)

            second = mastery.ingest([ledger])
            self.assertEqual(second["recorded"], 0)
            self.assertEqual(mastery.target(2)["wins"], 1)

    def test_a_missing_ledger_is_not_an_error(self):
        with TemporaryDirectory() as tmp:
            mastery = Mastery(root=Path(tmp), catalog=_catalogue())
            stats = mastery.ingest([Path(tmp) / "absent.jsonl"])
            self.assertEqual(stats["files"], 0)
            self.assertEqual(stats["recorded"], 0)


class TestCli(unittest.TestCase):
    def test_status_runs_against_an_empty_record(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(main(["--root", tmp, "status"]), 0)
            self.assertEqual(main(["--root", tmp, "next", "--limit", "3"]), 0)
            self.assertEqual(main(["--root", tmp, "ingest"]), 0)
            self.assertEqual(main(["--root", tmp, "record", "--target", "1",
                                   "--won", "yes"]), 0)


if __name__ == "__main__":
    unittest.main()
