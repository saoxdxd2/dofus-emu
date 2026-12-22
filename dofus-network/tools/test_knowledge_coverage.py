"""The knowledge-coverage audit: its measurements, and the invariants it guards.

The expensive full-catalogue sweep runs in the tool, not here; these tests cover
the audit functions against small fixtures plus the two cheap real-data
invariants (the catalogue and the knowledge database must agree).
"""

from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import knowledge_coverage as kc  # noqa: E402


class TestCatalogueAudit(unittest.TestCase):
    def test_missing_names_and_grades_are_counted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monsters.json"
            path.write_text(json.dumps([
                {"id": 1, "name_fr": "Bouftou", "is_boss": False,
                 "grades": [{"grade": 1, "level": 10}]},
                {"id": 2, "name_fr": "", "name_en": "", "is_boss": True, "grades": []},
                {"id": 3, "name_fr": "Tofu", "is_boss": False,
                 "grades": [{"grade": 1}]},
            ]), encoding="utf-8")
            report = kc.audit_catalogue(path)
        self.assertEqual(report["monsters"], 3)
        self.assertEqual(report["bosses"], 1)
        self.assertEqual(report["missing_names"], [2])
        self.assertEqual(report["missing_grades"], [2])
        self.assertEqual(report["missing_levels"], [3])
        self.assertEqual(report["ambiguous_names_count"], 0)

    def test_a_name_shared_by_two_monsters_is_reported(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "monsters.json"
            path.write_text(json.dumps([
                {"id": 1, "name_fr": "Bouftou", "is_boss": False,
                 "grades": [{"grade": 1, "level": 1}]},
                {"id": 2, "name_fr": "Bouftou", "is_boss": False,
                 "grades": [{"grade": 1, "level": 22}]},
            ]), encoding="utf-8")
            report = kc.audit_catalogue(path)
        self.assertEqual(report["ambiguous_names_count"], 1)
        self.assertEqual(report["ambiguous_names"][0]["monster_ids"], [1, 2])


class TestKnowledgeDbAudit(unittest.TestCase):
    def test_missing_and_extra_monsters_are_reported(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.sqlite"
            con = sqlite3.connect(path)
            con.execute("create table monsters (monster_id integer, is_boss integer)")
            con.executemany("insert into monsters values (?, ?)",
                            [(1, 0), (2, 1), (99, 0)])
            con.execute("create table entities (kind text)")
            con.executemany("insert into entities values (?)", [("item",), ("npc",)])
            con.commit()
            con.close()
            report = kc.audit_knowledge_db([1, 2, 3], path)
        self.assertTrue(report["present"])
        self.assertEqual(report["monsters"], 3)
        self.assertEqual(report["bosses"], 1)
        self.assertEqual(report["missing_in_db"], [3])
        self.assertEqual(report["extra_in_db"], [99])
        self.assertEqual(report["entities_by_kind"], {"item": 1, "npc": 1})

    def test_an_absent_database_is_reported_not_raised(self):
        with TemporaryDirectory() as tmp:
            report = kc.audit_knowledge_db([1], Path(tmp) / "nope.sqlite")
        self.assertFalse(report["present"])


class TestAliasIndexAudit(unittest.TestCase):
    def test_counts_come_from_the_index(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "alias.json"
            path.write_text(json.dumps({
                "built_at": "2026-12-06",
                "counts": {"entities_by_kind": {"item": 2, "monster": 1}, "quests": 5},
                "entities": {"item:1": {"en": "Wool"}, "monster:2": {"en": "Bouftou"}},
            }), encoding="utf-8")
            report = kc.audit_alias_index(path)
        self.assertTrue(report["present"])
        self.assertEqual(report["entities"], 2)
        self.assertEqual(report["by_kind"], {"item": 2, "monster": 1})
        self.assertEqual(report["quests"], 5)


class TestGroundingAudit(unittest.TestCase):
    def setUp(self):
        self.rows = kc._rows(kc._load_json(kc.MONSTERS_PATH))

    def _unique_row(self):
        """A row whose French name belongs to exactly one monster."""
        counts = {}
        for row in self.rows:
            name = row.get("name_fr")
            if name:
                counts[kc.fold(name)] = counts.get(kc.fold(name), 0) + 1
        for row in self.rows:
            name = row.get("name_fr")
            if name and counts.get(kc.fold(name)) == 1:
                return row
        self.fail("no uniquely named monster in the catalogue")

    def test_a_real_row_resolves_to_its_own_monster(self):
        """The audit compares identities, so it must be fed real catalogue rows:
        the grounding index is the shipped one, not a fixture."""
        row = self._unique_row()
        report = kc.audit_grounding([row])
        self.assertEqual(report["names_checked"], 2)
        self.assertEqual(report["resolved_to_another_monster_count"], 0)
        self.assertEqual(report["not_grounded_count"], 0)
        self.assertEqual(report["pipeline_misses_count"], 0)
        self.assertEqual(report["ambiguous_name_instances"], 0)

    def test_a_wrong_identity_is_reported(self):
        """A row whose id does not match what the index resolves must be caught."""
        row = dict(self._unique_row(), id=-1)
        report = kc.audit_grounding([row])
        # Both the French and the English name resolve to the real monster.
        self.assertEqual(report["resolved_to_another_monster_count"], 2)
        self.assertEqual(report["resolved_to_another_monster"][0]["asked"],
                         row.get("name_fr"))

    def test_a_shared_name_is_counted_as_ambiguous_not_as_a_bug(self):
        shared = [row for row in self.rows if row.get("name_fr") == "Bouftou"]
        self.assertGreater(len(shared), 1)
        report = kc.audit_grounding(shared)
        self.assertEqual(report["resolved_to_another_monster_count"], 0)
        self.assertEqual(report["ambiguous_name_instances"], 2 * len(shared))


class TestPhrasingAudit(unittest.TestCase):
    def test_every_boss_probe_parses_and_every_generic_probe_asks(self):
        report = kc.audit_phrasing()
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["generic_failures"], [])
        self.assertGreaterEqual(report["probes"], 6)


class TestRealDataInvariants(unittest.TestCase):
    def test_the_catalogue_and_the_knowledge_db_agree(self):
        catalogue = kc.audit_catalogue()
        self.assertGreater(catalogue["monsters"], 2000)
        self.assertGreaterEqual(catalogue["bosses"], 200)
        self.assertEqual(catalogue["missing_names_count"], 0)
        self.assertEqual(catalogue["missing_grades_count"], 0)
        rows = kc._rows(kc._load_json(kc.MONSTERS_PATH))
        db = kc.audit_knowledge_db([row.get("id") for row in rows])
        if db.get("present"):
            self.assertEqual(db.get("missing_in_db_count"), 0)
            self.assertEqual(db.get("monsters"), catalogue["monsters"])

    def test_the_summary_printer_survives_a_sparse_report(self):
        report = {
            "catalogue": {"monsters": 1, "bosses": 1, "missing_names_count": 0,
                          "missing_grades_count": 0},
            "knowledge_db": {"present": False},
            "prompt_grounding": {"names_checked": 1,
                                 "resolved_to_another_monster_count": 0,
                                 "not_grounded_count": 0,
                                 "pipeline_names_checked": 0,
                                 "pipeline_misses_count": 0},
            "prompt_phrasing": {"probes": 1, "failures": [],
                                "generic_probes": 1, "generic_failures": []},
            "mastery": {"error": "no state"},
        }
        kc.print_summary(report)


if __name__ == "__main__":
    unittest.main()
