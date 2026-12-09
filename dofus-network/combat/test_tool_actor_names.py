"""Kit tools resolve actor names locale-completely, like FightAdapter.

`tools/augment_enemy_kits.py` and `tools/build_empirical_kits.py` used to
resolve observed fighter names through their own English-only
`entities_monsters.jsonl` maps, so every French-named monster on a French
capture silently missed (augment skipped the row, empirical dropped the
casts). Both now load the maps from `live_adapter.load_graph` and look up
through the shared `resolve_monster_id` (English map first, fr/en/es
fallback, hp-disambiguated). The tools' lookup sites have only a name in
scope, so they pass the documented `hp=0` nearest-grade default.

Pinned at each tool's `lookup_monster_id` / `load_name_maps` helper level
with real shipped names/ids -- the tools themselves are not run, so no
capture data is read and no output files are written.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import augment_enemy_kits, build_empirical_kits  # noqa: E402

TOOLS = (augment_enemy_kits, build_empirical_kits)

# (name, expected id at the tools' hp=0 default)
CASES = [
    ("Larve Bleue", 31),        # French: missed the old English-only map
    ("Blue Larva", 31),         # English: hit before, hits identically now
    ("Larva azul", 31),         # Spanish fallback, same cache column
    ("Kanniboul Sarbak", 214),  # French
    ("Kanniball Sarbak", 214),  # English
    ("Gobball", 4765),          # English map first, not the multimap winner
    ("Bouftou", 36),            # hp=0: closest grade 29 is nearest 0
    ("Arakne", 246),            # hp=0 nearest-grade, not lowest id (52)
    ("Monster That Does Not Exist", None),
    (None, None),
    ("", None),
]


class ToolActorNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps = {tool.__name__: tool.load_name_maps() for tool in TOOLS}

    def test_maps_carry_french_fallback_and_english_map(self):
        for tool in TOOLS:
            with self.subTest(tool=tool.__name__):
                name_to_id, names_to_ids, monsters = self.maps[tool.__name__]
                # The English map is unchanged (the old loader built exactly
                # this), and French names are absent from it...
                self.assertEqual(31, name_to_id["Blue Larva"])
                self.assertNotIn("Larve Bleue", name_to_id)
                # ...but present in the multimap, with graph grades to
                # disambiguate against.
                self.assertEqual([31], names_to_ids["Larve Bleue"])
                self.assertIn(31, monsters)
                self.assertEqual([36, 101, 3332], names_to_ids["Bouftou"])

    def test_french_name_hits_and_unknown_misses_as_before(self):
        for tool in TOOLS:
            name_to_id, names_to_ids, monsters = self.maps[tool.__name__]
            for name, expected in CASES:
                with self.subTest(tool=tool.__name__, name=name):
                    self.assertEqual(
                        expected,
                        tool.lookup_monster_id(name, name_to_id, names_to_ids,
                                               monsters))

    def test_lookup_helper_on_synthetic_maps(self):
        # Real ids/grade life_points, hand-built maps: the helper delegates
        # to the shared resolver, including an explicit hp when one is given.
        monsters = {
            31: {"grades": [{"life_points": 240}]},
            36: {"grades": [{"life_points": 29}, {"life_points": 200}]},
            101: {"grades": [{"life_points": 540}]},
            3332: {"grades": [{"life_points": 160}]},
        }
        name_to_id = {"Blue Larva": 31}
        names_to_ids = {"Larve Bleue": [31], "Bouftou": [36, 101, 3332]}
        for tool in TOOLS:
            with self.subTest(tool=tool.__name__):
                lookup = tool.lookup_monster_id
                self.assertEqual(31, lookup("Larve Bleue", name_to_id,
                                            names_to_ids, monsters))
                self.assertEqual(31, lookup("Blue Larva", name_to_id,
                                            names_to_ids, monsters))
                self.assertEqual(101, lookup("Bouftou", name_to_id,
                                             names_to_ids, monsters, hp=540))
                self.assertEqual(36, lookup("Bouftou", name_to_id,
                                            names_to_ids, monsters))
                self.assertIsNone(lookup("Monster That Does Not Exist",
                                         name_to_id, names_to_ids, monsters))


if __name__ == "__main__":
    unittest.main()
