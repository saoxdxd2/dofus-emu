"""Generated-pack column registration (`tools/generate_encounters.py`).

The generator's rows dict used to register only the base tables plus the
five MECH columns, so `--mech-tables` packs silently lacked the TB/TE tick
columns, the state-id columns and the summon columns the adapter computes
under the same flag -- generated packs never exercised that physics.
Pinned here against real generated packs (seeded, game-graph data), plus
the legacy-mode guarantee: without `--mech-tables` the key set is exactly
the pre-fix 28 keys.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

DN = Path(__file__).resolve().parent.parent
GG = DN / "data" / "game_graph"
GENERATOR = DN / "tools" / "generate_encounters.py"

from combat.encounter.env import Config  # noqa: E402
from combat.encounter.build_dataset import build as build_dataset_build  # noqa: E402

# Every optional column the adapter emits under mech_tables=True
# (live_adapter.FightAdapter.build): the five MECH_TABLES, the TB/TE ticks,
# the state ids and the summon lines.
OPTIONAL_MECH_COLUMNS = (
    "spell_kill", "spell_push", "spell_ap_delta", "spell_mp_delta",
    "spell_duration", "spell_triggered_start_of_turn",
    "spell_triggered_end_of_turn", "spell_state_add", "spell_state_remove",
    "spell_state_duration", "spell_summon_bodies", "spell_summon_hp",
    "spell_summon_damage")

# The npz key set legacy mode (no --mech-tables) produced before the
# triggered/state/summon registration existed, read off a pre-fix pack.
LEGACY_KEYS = frozenset({
    "_classes", "alive", "ap_max", "boss", "boss_pack", "dist", "first_team",
    "group", "hp", "initiative", "level", "max_hp", "monster_id", "mp_max",
    "player_hp_per_level", "player_stats_source", "power", "res",
    "spell_ally", "spell_ap", "spell_damage", "spell_dmg_max",
    "spell_dmg_min", "spell_element", "spell_heal", "spell_ids",
    "spell_rmax", "spell_rmin"})


def _generate(out: Path, class_name: str, samples: int, mech: bool,
              seed: int = 11, player_level=None, stats_preset=None) -> dict:
    cmd = [sys.executable, str(GENERATOR), "--samples", str(samples),
           "--seed", str(seed), "--class-name", class_name, "--out", str(out)]
    if mech:
        cmd.append("--mech-tables")
    if player_level is not None:
        cmd += ["--player-level", str(player_level)]
    if stats_preset is not None:
        cmd += ["--stats-preset", stats_preset]
    subprocess.run(cmd, cwd=str(DN), check=True, capture_output=True, text=True)
    with np.load(out) as data:
        return {k: data[k] for k in data.files}


def _first_team_matches_initiative(pack: dict) -> bool:
    """first_team is the higher-initiative side (ties to the player)."""
    inits, groups, mids = pack["initiative"], pack["group"], pack["monster_id"]
    for row in range(len(pack["first_team"])):
        foes = [inits[row, j] for j in range(1, 1 + int(groups[row]))
                if mids[row, j] != 0]
        want = 0 if not foes or inits[row, 0] >= max(foes) else 1
        if want != int(pack["first_team"][row]):
            return False
    return True


class GeneratedPackMechColumnsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w12_gen_")
        tmp = Path(cls.tmp.name)
        # n=64 at seed 11 yields 62 encounters and, verified against the
        # adapter rows, nonzero TB (enemy poisons) and summon bodies
        # (enemy summoners) -- the player kits at level 20 carry neither
        # in their top-4 slots.
        cls.sram_mech = _generate(tmp / "sram_mech.npz", "Sram", 64, mech=True)
        cls.sadida_mech = _generate(tmp / "sadida_mech.npz", "Sadida", 64, mech=True)
        cls.sram_legacy = _generate(tmp / "sram_legacy.npz", "Sram", 16, mech=False)
        cls.sram_mech_a = _generate(tmp / "sram_mech_a.npz", "Sram", 16, mech=True)
        cls.sram_mech_b = _generate(tmp / "sram_mech_b.npz", "Sram", 16, mech=True)
        cls.sram_real = _generate(tmp / "sram_real.npz", "Sram", 16, mech=False,
                                  stats_preset="real")
        cls.tmp_path = tmp

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mech_tables_registers_all_optional_columns(self):
        cfg = Config()
        for pack in (self.sram_mech, self.sadida_mech):
            for col in OPTIONAL_MECH_COLUMNS:
                self.assertIn(col, pack, col)
                self.assertEqual((pack["hp"].shape[0], cfg.n_actors, cfg.spells),
                                 pack[col].shape, col)

    def test_mech_tables_carry_nonzero_triggered_state_and_summon(self):
        pack = self.sram_mech
        self.assertGreater(int(np.count_nonzero(pack["spell_triggered_start_of_turn"])), 0,
                           "TB ticks must reach generated packs")
        self.assertGreater(int(np.count_nonzero(pack["spell_state_add"])), 0)
        self.assertGreater(int(np.count_nonzero(pack["spell_state_duration"])), 0)
        self.assertGreater(int(np.count_nonzero(pack["spell_summon_bodies"])), 0,
                           "summon bodies must reach generated packs")
        sadida = self.sadida_mech
        self.assertGreater(int(np.count_nonzero(sadida["spell_state_add"])), 0)

    def test_legacy_mode_key_set_is_the_pre_fix_set(self):
        self.assertEqual(LEGACY_KEYS, frozenset(self.sram_legacy))
        for col in OPTIONAL_MECH_COLUMNS:
            self.assertNotIn(col, self.sram_legacy, col)

    def test_first_team_matches_the_higher_initiative_side(self):
        # Was hardcoded 0 (player always first). Empty packs are impossible
        # here (the generator only writes groups >= 1), so both sides of the
        # comparison are exercised across the seeded pack.
        for pack in (self.sram_mech, self.sram_legacy, self.sram_real):
            self.assertTrue(_first_team_matches_initiative(pack))
        self.assertTrue(bool((self.sram_mech["first_team"] == 1).any()),
                        "seeded lvl-20 pack must contain enemy-first boards")

    def test_real_preset_player_resist_is_the_harvested_zero(self):
        # Harvested player resist_percent is 0 in every element on every
        # live_fights2 poll; only the `real` preset pins it (the curriculum
        # tiers keep their resist knobs). Player power stays the real 20.
        pack = self.sram_real
        self.assertTrue(bool((pack["res"][:, 0, :] == 0.0).all()))
        self.assertTrue(bool((pack["power"][:, 0] == 20).all()))
        # Enemies carry the harvested permanent_damage_percent constant.
        occupied = pack["monster_id"][:, 1:] != 0
        self.assertGreater(int(occupied.sum()), 0)
        self.assertTrue(bool((pack["power"][:, 1:][occupied] == 10.0).all()))

    def test_player_level_200_pack_contains_over_1500hp_trash(self):
        # The old life_points <= 1500 filter passed 80/1291 in-band grades at
        # player level 200. Bounded deterministic seed search (first seed
        # already hits: 93% of in-band grades exceed 1500 HP).
        found = None
        for seed in range(6):
            pack = _generate(self.tmp_path / f"lvl200_{seed}.npz", "Sram", 32,
                             mech=False, seed=seed, player_level=200)
            trash = (pack["monster_id"][:, 1:] != 0) & ~pack["boss"][:, 1:]
            if trash.any() and float(pack["hp"][:, 1:][trash].max()) > 1500.0:
                found = pack
                break
        self.assertIsNotNone(found,
                             "no >1500 HP trash monster in 6 seeded lvl-200 packs")
        self.assertTrue(_first_team_matches_initiative(found))

    def test_same_seed_mech_packs_are_identical(self):
        self.assertEqual(sorted(self.sram_mech_a), sorted(self.sram_mech_b))
        for key in self.sram_mech_a:
            np.testing.assert_array_equal(self.sram_mech_a[key], self.sram_mech_b[key])


class BuildDatasetColumnRegistrationTests(unittest.TestCase):
    def test_triggered_and_state_columns_registered(self):
        # Registration parity with the generator: build_dataset previously
        # emitted the five MECH columns and the summon columns but no
        # TB/TE/state keys. Its current row sources type none of those, so
        # this pins keys+shape, not values.
        data = build_dataset_build(8, 5)
        cfg = Config()
        for col in OPTIONAL_MECH_COLUMNS:
            self.assertIn(col, data, col)
            self.assertEqual((8, cfg.n_actors, cfg.spells), data[col].shape, col)


if __name__ == "__main__":
    unittest.main(verbosity=2)
