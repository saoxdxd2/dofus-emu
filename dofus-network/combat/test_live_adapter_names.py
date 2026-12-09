"""Actor display-name resolution: English map first, fr/en/es fallback on miss.

The live client is French, but `load_graph` builds `name_to_id` solely from
the English `dataset_v2/entities_monsters.jsonl`, so a French display name
("Larve Bleue") missed, got an empty spell kit, and had its resistances
zeroed. The fallback is the `name_fr/name_en/name_es` multimap in
`data/cache/monsters_full.json`, filtered to monsters present in the graph.
Pinned against real shipped ids/names, not synthetic rows.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from combat.encounter import live_adapter
from combat.encounter.env import Config
from combat.encounter.live_adapter import FightAdapter, grade_for_hp, resolve_monster_id


def _fighters(enemy_name, hp):
    return [
        {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6, "mp": 3, "cell": 0},
        {"id": 2, "is_me": False, "name": enemy_name, "hp": hp, "ap": 8, "mp": 3, "cell": 1},
    ]


def _build(enemy_name, hp=240):
    adapter = FightAdapter(Config(spells=4, enemies=1))
    spec, tables, slots, grades = adapter.build(_fighters(enemy_name, hp), [])
    return adapter, spec, tables, slots, grades


class ActorNameResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=4, enemies=1))

    def test_french_name_misses_english_map_then_resolves_via_fallback(self):
        self.assertNotIn("Larve Bleue", self.adapter.name_to_id)
        self.assertEqual([31], self.adapter.names_to_ids["Larve Bleue"])
        self.assertEqual(31, self.adapter.resolve_actor("Larve Bleue", 240))
        self.assertEqual(31, self.adapter.resolve_actor("Blue Larva", 240))
        # Spanish fallback comes from the same cache column.
        self.assertEqual(31, self.adapter.resolve_actor("Larva azul", 240))

    def test_french_and_english_kits_match_for_blue_larva(self):
        fr_id = self.adapter.resolve_actor("Larve Bleue", 240)
        en_id = self.adapter.resolve_actor("Blue Larva", 240)
        self.assertEqual(31, fr_id)
        self.assertEqual(31, en_id)
        mon = self.adapter.monsters[31]
        ref_level = grade_for_hp(mon.get("grades") or [], 240)["level"]
        rows_fr = self.adapter._rows_for_spell_ids(mon.get("spell_ids") or [], ref_level)
        rows_en = self.adapter._rows_for_spell_ids(mon.get("spell_ids") or [], ref_level)
        self.assertTrue(rows_fr)
        self.assertEqual(rows_en, rows_fr)
        self.assertEqual([5160, 5162, 5164], [r["spell_id"] for r in rows_fr])

    def test_kanniboul_names_resolve_in_both_locales(self):
        # 2960's shipped English name is "Kanniball Andchain" in dataset_v2,
        # the graph and the cache alike (there is no "Kanniball Ebil" string
        # anywhere in data/); its French name is "Kanniboul Ebil".
        self.assertNotIn("Kanniboul Ebil", self.adapter.name_to_id)
        self.assertNotIn("Kanniboul Sarbak", self.adapter.name_to_id)
        self.assertEqual(2960, self.adapter.resolve_actor("Kanniboul Ebil", 1400))
        self.assertEqual(2960, self.adapter.resolve_actor("Kanniball Andchain", 1400))
        self.assertEqual(214, self.adapter.resolve_actor("Kanniboul Sarbak", 630))
        self.assertEqual(214, self.adapter.resolve_actor("Kanniball Sarbak", 630))

    def test_bouftou_ambiguity_disambiguated_by_hp(self):
        # Graph grade life_points: 36 -> 29.., 101 -> 540.., 3332 -> 160...
        self.assertEqual([36, 101, 3332], self.adapter.names_to_ids["Bouftou"])
        self.assertEqual(36, self.adapter.resolve_actor("Bouftou", 29))
        self.assertEqual(101, self.adapter.resolve_actor("Bouftou", 540))
        self.assertEqual(3332, self.adapter.resolve_actor("Bouftou", 160))
        # Equidistant from 36's 200 and 101's 540: tie goes to the lowest id.
        self.assertEqual(36, self.adapter.resolve_actor("Bouftou", 370))
        self.assertEqual(36, self.adapter.resolve_actor("Bouftou", None))

    def test_single_candidate_ignores_hp(self):
        for hp in (1, 240, 99999, None):
            with self.subTest(hp=hp):
                self.assertEqual(31, self.adapter.resolve_actor("Larve Bleue", hp))

    def test_english_map_unchanged_for_every_name(self):
        expected = {}
        path = live_adapter.DSV2 / "entities_monsters.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                expected[row["name"]] = row["id"]
        self.assertEqual(expected, self.adapter.name_to_id)
        sample = list(expected.items())[:60]
        self.assertGreaterEqual(len(sample), 50)
        for name, mid in sample:
            with self.subTest(name=name):
                self.assertEqual(mid, self.adapter.resolve_actor(name, 12345))
        # English-first even where the fallback multimap has other candidates:
        # "Gobball" keeps its last-row-wins id 4765 whatever the hp.
        self.assertEqual([36, 101, 3332, 4765], self.adapter.names_to_ids["Gobball"])
        self.assertEqual(4765, self.adapter.name_to_id["Gobball"])
        self.assertEqual(4765, self.adapter.resolve_actor("Gobball", 29))
        self.assertEqual(4765, self.adapter.resolve_actor("Gobball", 540))
        self.assertEqual(5171, self.adapter.resolve_actor("Toxoliath", 3300))
        self.assertEqual(827, self.adapter.resolve_actor("Minotot", 10000))

    def test_unresolved_name_still_none(self):
        self.assertIsNone(self.adapter.resolve_actor("Monster That Does Not Exist", 100))
        self.assertIsNone(self.adapter.resolve_actor(None, 100))

    def test_module_resolver_matches_resolve_actor_matrix(self):
        # `resolve_monster_id` is the shared logic `resolve_actor` delegates
        # to (the kit tools call it without a Config/adapter): same real
        # ids/grades, hp disambiguation and English-first rule throughout.
        cases = [
            ("Larve Bleue", 240, 31),
            ("Blue Larva", 240, 31),
            ("Larva azul", 240, 31),
            ("Kanniboul Sarbak", 630, 214),
            ("Kanniball Sarbak", 630, 214),
            ("Kanniboul Ebil", 1400, 2960),
            ("Kanniball Andchain", 1400, 2960),
            ("Bouftou", 29, 36),
            ("Bouftou", 540, 101),
            ("Bouftou", 160, 3332),
            ("Bouftou", 370, 36),   # equidistant tie -> lowest id
            ("Bouftou", None, 36),  # hp=None -> lowest candidate id
            ("Gobball", 29, 4765),  # English map first, whatever the hp
            ("Gobball", 540, 4765),
            ("Toxoliath", 3300, 5171),
            ("Minotot", 10000, 827),
            ("Monster That Does Not Exist", 100, None),
            (None, 100, None),
            ("", 100, None),
        ]
        for name, hp, expected in cases:
            with self.subTest(name=name, hp=hp):
                self.assertEqual(
                    expected,
                    resolve_monster_id(name, hp, self.adapter.name_to_id,
                                       self.adapter.names_to_ids,
                                       self.adapter.monsters))
                self.assertEqual(self.adapter.resolve_actor(name, hp), expected)

    def test_module_resolver_hp_zero_is_nearest_grade_not_lowest_id(self):
        # Documented hp=0 semantics (what the kit tools pass when no hp is
        # in scope): "Arakne" candidates are 52 (grades from 480) and 246
        # (from 29), so nearest-to-0 picks 246 where hp=None picks 52.
        self.assertEqual([52, 246], self.adapter.names_to_ids["Arakne"])
        self.assertEqual(246, resolve_monster_id(
            "Arakne", 0, self.adapter.name_to_id, self.adapter.names_to_ids,
            self.adapter.monsters))
        self.assertEqual(52, resolve_monster_id(
            "Arakne", None, self.adapter.name_to_id, self.adapter.names_to_ids,
            self.adapter.monsters))
        # The English name still wins through the primary map.
        self.assertEqual(246, resolve_monster_id(
            "Arachnee", 0, self.adapter.name_to_id, self.adapter.names_to_ids,
            self.adapter.monsters))

    def test_module_resolver_on_synthetic_maps_without_adapter(self):
        # No Config/instantiation: hand-built maps with the real Bouftou /
        # Gobball / Blue Larva ids and grade life_points suffice.
        monsters = {
            31: {"grades": [{"life_points": 240}]},
            36: {"grades": [{"life_points": 29}, {"life_points": 200}]},
            101: {"grades": [{"life_points": 540}]},
            3332: {"grades": [{"life_points": 160}]},
            4765: {"grades": [{"life_points": 60}]},
        }
        name_to_id = {"Blue Larva": 31, "Gobball": 4765}
        names_to_ids = {"Larve Bleue": [31], "Bouftou": [36, 101, 3332],
                        "Gobball": [36, 101, 3332, 4765]}
        self.assertEqual(31, resolve_monster_id(
            "Larve Bleue", 240, name_to_id, names_to_ids, monsters))
        self.assertEqual(101, resolve_monster_id(
            "Bouftou", 540, name_to_id, names_to_ids, monsters))
        self.assertEqual(4765, resolve_monster_id(
            "Gobball", 540, name_to_id, names_to_ids, monsters))
        self.assertIsNone(resolve_monster_id(
            "Monster That Does Not Exist", 100, name_to_id, names_to_ids,
            monsters))
        self.assertIsNone(resolve_monster_id(
            None, 100, name_to_id, names_to_ids, monsters))

    def test_load_graph_returns_names_to_ids(self):
        _levels, monsters, name_to_id, names_to_ids = live_adapter.load_graph()
        self.assertIn(31, monsters)
        self.assertEqual(31, name_to_id["Blue Larva"])
        self.assertEqual([36, 101, 3332], names_to_ids["Bouftou"])
        self.assertEqual([31], names_to_ids["Larve Bleue"])

    def test_build_french_enemy_end_to_end(self):
        adapter, spec, tables, slots, grades = _build("Larve Bleue", 240)
        self.assertTrue(slots[1])
        self.assertEqual([5160, 5162, 5164], slots[1])
        self.assertNotEqual(-1, int(tables["spell_ids"][0, 1, 0]))
        self.assertEqual({"monster_id": 31, "grade": 1, "level": 29},
                         grades["Larve Bleue"])
        self.assertEqual(240.0, float(spec["max_hp"][0, 1]))
        self.assertEqual([1.0, 6.0, 6.0, -9.0, -9.0],
                         [float(v) for v in spec["res"][0, 1]])
        self.assertTrue(any(float(v) != 0.0 for v in spec["res"][0, 1]))
        self.assertFalse(any("not resolved" in a for a in adapter.assumptions))

        _en_adapter, en_spec, _en_tables, en_slots, en_grades = _build("Blue Larva", 240)
        self.assertEqual(slots[1], en_slots[1])
        self.assertEqual(31, en_grades["Blue Larva"]["monster_id"])
        self.assertEqual(spec["res"][0, 1].tolist(), en_spec["res"][0, 1].tolist())

    def test_build_unresolved_enemy_keeps_assumption_and_zeroes(self):
        adapter, spec, _tables, slots, grades = _build("Monster That Does Not Exist", 100)
        self.assertEqual([], slots[1])
        self.assertIsNone(grades["Monster That Does Not Exist"]["monster_id"])
        self.assertEqual([0.0] * 5, [float(v) for v in spec["res"][0, 1]])
        self.assertEqual(100.0, float(spec["max_hp"][0, 1]))
        self.assertIn("enemy Monster That Does Not Exist not resolved in graph",
                      adapter.assumptions)

    def test_missing_cache_file_degrades_to_english_only(self):
        with tempfile.TemporaryDirectory() as td:
            adapter = FightAdapter(Config(spells=4, enemies=1),
                                   monsters_full_path=Path(td) / "missing.json")
        self.assertEqual({}, adapter.names_to_ids)
        self.assertEqual(31, adapter.resolve_actor("Blue Larva", 240))
        self.assertEqual(4765, adapter.resolve_actor("Gobball", 29))
        self.assertIsNone(adapter.resolve_actor("Larve Bleue", 240))

    def test_malformed_cache_degrades_without_raise(self):
        monsters = self.adapter.monsters
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            not_a_list = root / "dict.json"
            not_a_list.write_text('{"id": 31}', encoding="utf-8")
            rows_path = root / "rows.json"
            rows_path.write_text(json.dumps([
                {"id": 31, "name_fr": "Larve Bleue", "name_en": "Blue Larva",
                 "name_es": "Larva azul"},
                {"id": 999999, "name_fr": "Ghost Monster", "name_en": "Ghost Monster",
                 "name_es": "Ghost Monster"},
                {"id": "bad", "name_fr": "Bad Id"},
                {"name_fr": "No Id"},
                "junk",
            ]), encoding="utf-8")
            self.assertEqual({}, live_adapter._load_names_to_ids(monsters, root / "missing.json"))
            self.assertEqual({}, live_adapter._load_names_to_ids(monsters, bad))
            self.assertEqual({}, live_adapter._load_names_to_ids(monsters, not_a_list))
            # Ids absent from the graph (999999) and malformed rows are dropped.
            self.assertEqual(
                {"Larve Bleue": [31], "Blue Larva": [31], "Larva azul": [31]},
                live_adapter._load_names_to_ids(monsters, rows_path))

    def test_monkeypatched_cache_path_degrades(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            with mock.patch.object(live_adapter, "MONSTERS_FULL_PATH", missing):
                self.assertEqual({}, live_adapter._load_names_to_ids(self.adapter.monsters))


if __name__ == "__main__":
    unittest.main()
