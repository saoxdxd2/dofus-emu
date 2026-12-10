"""w49 deployment-zone seam tests for ``build_dataset.build(spawn_mask=...)``.

No shipped placement-zone table exists yet (``spawn_pools.jsonl`` is
per-subarea monster pools; ``class_MapPositions.json`` has no placement
cells), so these tests pin the seam contract only: zoned spawns stay inside
their team zones, and every board without zone data is bit-identical to the
legacy uniform draw. Arena pool is patched to one real arena so the suite
loads a single LoS arena.
"""
import unittest
from unittest import mock

import numpy as np

from combat.encounter import build_dataset, grid_arenas


class SpawnZoneSeamTests(unittest.TestCase):
    SAMPLES = 12
    SEED = 7
    ALLIES = 2
    ENEMIES = 3
    ARENA_ID = 150735873  # scout-verified pool map, see grid_arenas.POOL_IDS

    @classmethod
    def setUpClass(cls):
        cls.arena = grid_arenas.get_arena(cls.ARENA_ID, with_los=True)
        main = np.flatnonzero(
            grid_arenas.main_component_mask(cls.arena.walkable))
        if main.size < 80:
            raise unittest.SkipTest("arena main component too small for zones")
        cls.main_cells = main
        cls.zone0_cells = [int(c) for c in main[:24]]
        cls.zone1_cells = [int(c) for c in main[24:48]]
        cls.mask0 = np.zeros(560, dtype=bool)
        cls.mask0[cls.zone0_cells] = True
        cls.mask1 = np.zeros(560, dtype=bool)
        cls.mask1[cls.zone1_cells] = True
        cls.legacy = cls._build()

    @classmethod
    def _build(cls, spawn_mask=None, grid=True, stats=None):
        with mock.patch.object(grid_arenas, "arena_pool",
                               return_value=[cls.ARENA_ID]):
            return build_dataset.build(
                cls.SAMPLES, cls.SEED, allies=cls.ALLIES,
                enemies=cls.ENEMIES, level_min=10, level_max=12,
                grid=grid, spawn_mask=spawn_mask, stats=stats)

    def _alive_cells(self, data, b, slots):
        return [int(data["cell"][b, i]) for i in slots
                if data["alive"][b, i]]

    def _team_slots(self, data, b):
        player = [i for i in range(self.ALLIES) if data["alive"][b, i]]
        enemy = [i for i in range(self.ALLIES,
                                  self.ALLIES + self.ENEMIES)
                 if data["alive"][b, i]]
        return player, enemy

    def test_default_and_explicit_none_are_identical(self):
        again = self._build(spawn_mask=None)
        np.testing.assert_array_equal(again["cell"], self.legacy["cell"])
        np.testing.assert_array_equal(again["arena_id"],
                                      self.legacy["arena_id"])
        for b in range(self.SAMPLES):
            cells = self._alive_cells(
                self.legacy, b,
                range(self.ALLIES + self.ENEMIES))
            self.assertTrue(all(c >= 0 for c in cells))
            self.assertEqual(len(cells), len(set(cells)))

    def test_arena_absent_from_spawn_mask_falls_back_bit_identical(self):
        other = self._build(
            spawn_mask={self.ARENA_ID + 999999: (self.mask0, self.mask1)})
        np.testing.assert_array_equal(other["cell"], self.legacy["cell"])

    def test_empty_zones_fall_back_bit_identical(self):
        empty = np.zeros(560, dtype=bool)
        zoned = self._build(spawn_mask={self.ARENA_ID: (empty, empty)})
        np.testing.assert_array_equal(zoned["cell"], self.legacy["cell"])

    def test_zoned_spawns_stay_in_team_zones_and_distinct(self):
        stats = {}
        # Team 1 given as a plain cell list: both zone spellings must work.
        data = self._build(
            spawn_mask={self.ARENA_ID: (self.mask0, self.zone1_cells)},
            stats=stats)
        self.assertGreater(int(stats.get("spawn_zone_boards", 0)), 0)
        for b in range(self.SAMPLES):
            player_slots, enemy_slots = self._team_slots(data, b)
            for c in self._alive_cells(data, b, player_slots):
                self.assertIn(c, set(self.zone0_cells))
            for c in self._alive_cells(data, b, enemy_slots):
                self.assertIn(c, set(self.zone1_cells))
            cells = self._alive_cells(
                data, b, range(self.ALLIES + self.ENEMIES))
            self.assertEqual(len(cells), len(set(cells)))

    def test_player_only_zone_enemy_fallback_stays_distinct(self):
        data = self._build(spawn_mask={self.ARENA_ID: (self.mask0, None)})
        for b in range(self.SAMPLES):
            player_slots, _enemy_slots = self._team_slots(data, b)
            for c in self._alive_cells(data, b, player_slots):
                self.assertIn(c, set(self.zone0_cells))
            cells = self._alive_cells(
                data, b, range(self.ALLIES + self.ENEMIES))
            self.assertEqual(len(cells), len(set(cells)))

    def test_too_small_zone_falls_back_and_stays_distinct(self):
        tiny = np.zeros(560, dtype=bool)
        tiny[self.zone0_cells[0]] = True  # 1 cell for 2 allied slots
        data = self._build(spawn_mask={self.ARENA_ID: (tiny, self.mask1)})
        for b in range(self.SAMPLES):
            _player_slots, enemy_slots = self._team_slots(data, b)
            for c in self._alive_cells(data, b, enemy_slots):
                self.assertIn(c, set(self.zone1_cells))
            cells = self._alive_cells(
                data, b, range(self.ALLIES + self.ENEMIES))
            self.assertEqual(len(cells), len(set(cells)))

    def test_non_grid_ignores_spawn_mask(self):
        data = self._build(spawn_mask={self.ARENA_ID: self.mask0},
                           grid=False)
        self.assertNotIn("cell", data)
        self.assertNotIn("arena_id", data)

    def test_resolve_accepts_global_and_mapping_forms(self):
        zone_p, zone_e = build_dataset._resolve_spawn_zones(
            self.mask0, self.ARENA_ID, self.arena)
        np.testing.assert_array_equal(zone_p, self.mask0)
        np.testing.assert_array_equal(zone_e, self.mask0)

        zone_p, zone_e = build_dataset._resolve_spawn_zones(
            {str(self.ARENA_ID): {"team2": self.zone1_cells}},
            self.ARENA_ID, self.arena)
        self.assertIsNone(zone_p)
        self.assertIsNotNone(zone_e)
        self.assertTrue(bool(zone_e[self.zone1_cells].all()))

        zone_p, zone_e = build_dataset._resolve_spawn_zones(
            None, self.ARENA_ID, self.arena)
        self.assertIsNone(zone_p)
        self.assertIsNone(zone_e)


if __name__ == "__main__":
    unittest.main()
