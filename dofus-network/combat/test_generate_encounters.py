"""Generated-pack column registration (`tools/generate_encounters.py`).

The generator's rows dict used to register only the base tables plus the
five MECH columns, so `--mech-tables` packs silently lacked the TB/TE tick
columns, the state-id columns and the summon columns the adapter computes
under the same flag -- generated packs never exercised that physics. The
same registration now covers the w35/w36 physics columns, the heuristic
buff columns and the heal-over-time ticks the adapter emits under the
same flag. Pinned here against real generated packs (seeded, game-graph
data), plus the legacy-mode guarantee: without `--mech-tables` the key
set is exactly the pre-fix 28 keys.
"""

from __future__ import annotations

import json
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
    "spell_kill", "spell_kill_creatures", "spell_kill_enemy",
    "spell_kill_summoner", "spell_push", "spell_ap_delta", "spell_mp_delta",
    "spell_duration", "spell_triggered_start_of_turn",
    "spell_triggered_end_of_turn", "spell_state_add", "spell_state_remove",
    "spell_state_duration", "spell_summon_bodies", "spell_summon_hp",
    "spell_summon_damage", "spell_shield",
    "spell_erosion_pct", "spell_erosion_duration",
    "spell_damage_elem",
    "spell_triggered_start_of_turn_elem", "spell_triggered_end_of_turn_elem")

ELEM_COLUMNS = ("spell_damage_elem", "spell_triggered_start_of_turn_elem",
                "spell_triggered_end_of_turn_elem", "spell_summon_damage",
                "spell_max_cast_turn", "spell_max_cast_target",
                "spell_max_cast_fight", "spell_initial_cooldown",
                "spell_global_cooldown", "spell_min_cast_interval")

CAST_LIMIT_COLUMNS = ("spell_max_cast_turn", "spell_max_cast_target",
                      "spell_max_cast_fight", "spell_initial_cooldown",
                      "spell_global_cooldown", "spell_min_cast_interval")

# w35/w36 physics columns (tools/generate_encounters.PHYSICS_COLUMNS):
# emitted by the adapter under mech_tables=True, registered in generated
# packs only under --mech-tables.
PHYSICS_COLUMNS = (
    "spell_duration_cut", "spell_dispel_spell", "spell_dispel_all",
    "spell_roll_clamp", "spell_roll_clamp_duration",
    "spell_steal_damage", "spell_steal_element",
    "spell_immunity_spell", "spell_immunity_duration",
    "spell_cooldown_mod_spell", "spell_cooldown_mod", "spell_cooldown_set",
    "spell_self_damage", "spell_self_damage_elem", "spell_self_heal")

# Heuristic buff columns the adapter emits under mech_tables=True
# (live_adapter tables["spell_buff_*"]) plus the heal-over-time ticks
# (env.HOT_TABLES): generated packs must register them under the same flag.
BUFF_COLUMNS = ("spell_buff_ap", "spell_buff_mp", "spell_buff_power",
                "spell_buff_range", "spell_buff_resist", "spell_buff_shield",
                "spell_buff_active", "spell_buff_duration")
HOT_COLUMNS = ("spell_triggered_start_of_turn_heal",
               "spell_triggered_end_of_turn_heal")

# Grid-alignment carriage + range boostability gate the adapter emits
# under mech_tables=True (tools/generate_encounters.GRID_ALIGN_COLUMNS).
GRID_ALIGN_COLUMNS = ("spell_test_los", "spell_cast_in_line",
                      "spell_cast_in_diagonal", "spell_range_can_boost")

# Teleport/swap/carry/throw/zone family + range-modifier amounts the
# adapter emits under mech_tables=True
# (tools/generate_encounters.TELEZONE_COLUMNS / RANGE_COLUMNS, env
# ZONE_TABLES / BUFF_POOL_TABLES consumption): generated packs dropped
# these at savez until registered (regenprep blocker 1).
TELEZONE_COLUMNS = ("spell_teleport_kind", "spell_teleport_ref",
                    "spell_swap", "spell_carry", "spell_throw",
                    "spell_zone_kind", "spell_zone_radius",
                    "spell_zone_shape",
                    "spell_zone_damage", "spell_zone_spell",
                    "spell_zone_endturn", "spell_zone_duration",
                    "spell_zone_elem")
RANGE_COLUMNS = ("spell_range_delta", "spell_range_spell_delta",
                 "spell_range_spell", "spell_range_steal",
                 "spell_range_lock", "spell_range_lock_spell")

# Living Aura family the adapter emits under mech_tables=True
# (tools/generate_encounters.AURA_COLUMNS, env AURA_TABLES): eight
# scalars [B, N, S] plus ring vectors [B, N, S, R] (R = the adapter's
# widest shipped spawn payload list, constant within one run).
AURA_COLUMNS = ("spell_aura_kind", "spell_aura_radius",
                "spell_aura_delta", "spell_aura_elem",
                "spell_aura_spell", "spell_aura_duration",
                "spell_aura_stride", "spell_aura_blocks",
                "spell_aura_ring_dmg", "spell_aura_ring_heal")
RING_COLUMNS = ("spell_aura_ring_dmg", "spell_aura_ring_heal")

# Best-element 1200 amount + routed-heal triple the adapter emits under
# mech_tables=True (tools/generate_encounters.BESTELEM_HEAL_COLUMNS, env
# BEST_ELEM_TABLES / HEAL_ROUTE_TABLES): generated packs dropped these at
# savez until registered, so the env presence gates stayed closed.
# All four are scalar [B, N, S] tables (spell_heal_elem is a scalar
# element-index code, NOT a trailing-5 _elem vector).
BESTELEM_HEAL_COLUMNS = ("spell_best_damage", "spell_heal_elem",
                         "spell_heal_pct", "spell_heal_bonus")

# AP/MP parry (160-163), damage multipliers (2800s) and trigger rules
# (788 punishment / 293 charge) the adapter emits under mech_tables=True
# (tools/generate_encounters.PARRY_COLUMNS / MULT_COLUMNS /
# TRIGGER_COLUMNS, env PARRY_TABLES / MULT_TABLES / TRIGGER_TABLES):
# generated packs dropped all of them at savez until registered, so
# 2965's -10 parry and the mult/trigger pools never reached training.
# The mult pair are [B, N, S, 5] channel vectors; the rest are scalars.
PARRY_COLUMNS = ("spell_parry_ap", "spell_parry_mp",
                 "spell_parry_duration", "spell_parry_trigger_mask")
MULT_COLUMNS = ("spell_mult_dealt", "spell_mult_received",
                "spell_mult_dealt_duration", "spell_mult_received_duration")
TRIGGER_COLUMNS = ("spell_punishment_cap", "spell_punishment_duration",
                   "spell_charge_basic", "spell_charge_spell",
                   "spell_charge_duration")

# Every optional column a --mech-tables generated pack carries. Kept apart
# from OPTIONAL_MECH_COLUMNS above, which is shared with the build_dataset
# parity pin at the bottom of this file (build_dataset emits the physics
# columns but not the buff/HoT ones).
GENERATED_MECH_COLUMNS = OPTIONAL_MECH_COLUMNS + CAST_LIMIT_COLUMNS \
    + PHYSICS_COLUMNS + BUFF_COLUMNS + HOT_COLUMNS \
    + ("spell_invis_duration",) + GRID_ALIGN_COLUMNS \
    + TELEZONE_COLUMNS + RANGE_COLUMNS \
    + ("spell_eroded_pct", "spell_eroded_elem", "spell_splash_pct") \
    + AURA_COLUMNS + BESTELEM_HEAL_COLUMNS \
    + PARRY_COLUMNS + MULT_COLUMNS + TRIGGER_COLUMNS

# Columns whose pack shape carries a trailing element axis. Membership in
# ELEM_COLUMNS is NOT this set: it also holds the scalar summon-damage and
# cast-limit tables, whose shape is [B, N, S].
VECTOR_COLUMNS = frozenset({
    "spell_damage_elem", "spell_triggered_start_of_turn_elem",
    "spell_triggered_end_of_turn_elem", "spell_self_damage_elem",
    "spell_buff_resist", "spell_mult_dealt", "spell_mult_received"})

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


def _generate_boss(out: Path, samples: int = 16, seed: int = 11,
                   grid: bool = True) -> dict:
    """A Feca boss pack as staged: max tier, mech tables, grid arenas."""
    cmd = [sys.executable, str(GENERATOR), "--samples", str(samples),
           "--seed", str(seed), "--class-name", "Feca",
           "--stats-preset", "max", "--mech-tables",
           "--boss-pack", "--out", str(out)]
    if grid:
        cmd.append("--grid")
    subprocess.run(cmd, cwd=str(DN), check=True, capture_output=True, text=True)
    with np.load(out) as data:
        return {k: data[k] for k in data.files}


def _generate_boss_class(out: Path, class_name: str, samples: int = 8,
                         seed: int = 11) -> dict:
    """A small mech boss pack for one class (no grid: pins are kit logic)."""
    cmd = [sys.executable, str(GENERATOR), "--samples", str(samples),
           "--seed", str(seed), "--class-name", class_name,
           "--mech-tables", "--boss-pack", "--out", str(out)]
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
        # Feca is a 1040/2849 host class (spell 16 flat 5000 at min level 85;
        # enemy kits in the same pack carry mixed/pure shield rows) -- the
        # seed-11 pack carries nonzero spell_shield (verified: 9 cells).
        cls.feca_mech = _generate(tmp / "feca_mech.npz", "Feca", 64, mech=True)
        # Sacrier's kill-retained 5901 carries an effect-1200 component, so
        # this small pack is the spell_best_damage pricing witness (the
        # level-20 Sram/Sadida/Feca packs price it zero: no retained 1200).
        cls.sacrier_mech = _generate(tmp / "sacrier_mech.npz", "Sacrier", 8,
                                     mech=True)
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
            for col in GENERATED_MECH_COLUMNS:
                self.assertIn(col, pack, col)
                if col == "spell_buff_active":
                    want = (pack["hp"].shape[0], cfg.n_actors, cfg.spells,
                            cfg.n_actors)
                elif col == "spell_kill_creatures":
                    # w49-killgate F-id vector ([B, N, S, 8], 0-padded)
                    want = (pack["hp"].shape[0], cfg.n_actors, cfg.spells, 8)
                elif col in RING_COLUMNS:
                    want = (pack["hp"].shape[0], cfg.n_actors, cfg.spells,
                            pack[col].shape[-1])
                    self.assertGreater(pack[col].shape[-1], 0, col)
                elif col in VECTOR_COLUMNS:
                    want = (pack["hp"].shape[0], cfg.n_actors, cfg.spells, 5)
                else:
                    want = (pack["hp"].shape[0], cfg.n_actors, cfg.spells)
                self.assertEqual(want, pack[col].shape, col)
                self.assertTrue(np.all(np.isfinite(pack[col])), col)

    def test_generated_dist_is_pairwise_symmetric_zero_diagonal(self):
        cfg = Config()
        for pack in (self.sram_mech, self.sram_legacy):
            dist = pack["dist"]
            self.assertEqual((pack["hp"].shape[0], cfg.n_actors, cfg.n_actors), dist.shape)
            np.testing.assert_allclose(dist, np.swapaxes(dist, 1, 2))
            idx = np.arange(cfg.n_actors)
            np.testing.assert_allclose(dist[:, idx, idx], 0.0)
            self.assertTrue(np.all(np.isfinite(dist)))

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

    def test_shield_column_registered_under_mech_tables_only(self):
        # spell_shield is physics-only (env.SHIELD_TABLES, not MECH_TABLES):
        # registered under --mech-tables like TB/TE/state, absent in legacy
        # packs, and in OPTIONAL_MECH_COLUMNS (shared with the build_dataset
        # registration pin, which now emits it too).
        cfg = Config()
        for pack in (self.sram_mech, self.sadida_mech, self.feca_mech):
            self.assertIn("spell_shield", pack)
            self.assertEqual((pack["hp"].shape[0], cfg.n_actors, cfg.spells),
                             pack["spell_shield"].shape)
        self.assertNotIn("spell_shield", self.sram_legacy)
        self.assertGreater(
            int(np.count_nonzero(self.feca_mech["spell_shield"])), 0,
            "seed-11 Feca pack must carry priced shield rows")
    def test_mech_pack_carries_per_element_vectors_summed(self):
        # Sadida pack (seed 11, 62 encounters): enemy kits carry real
        # multi-element spells -- Muddy Pecking 7675 (earth+water 9+9=18)
        # appears verbatim -- and every slot's scalar damage is its
        # vector sum under mech gating.
        sadida = self.sadida_mech
        vec = sadida["spell_damage_elem"]
        self.assertGreater(int(np.count_nonzero(vec)), 0)
        multi = (vec != 0).sum(axis=-1) >= 2
        self.assertGreater(int(multi.sum()), 0,
                           "no multi-element slot reached the sadida pack")
        np.testing.assert_allclose(sadida["spell_damage"], vec.sum(axis=-1))
        pecking = np.argwhere(multi & (sadida["spell_ids"] == 7675))
        self.assertGreater(len(pecking), 0, "spell 7675 absent from pack")
        for b, a, s in pecking[:3]:
            self.assertAlmostEqual(18.0, float(sadida["spell_damage"][b, a, s]),
                                   places=3)
            row = vec[b, a, s]
            self.assertAlmostEqual(9.0, float(row[1]), places=3)   # earth
            self.assertAlmostEqual(9.0, float(row[3]), places=3)   # water
        # Tick vectors are registered and consistent with their scalars.
        tb = sadida["spell_triggered_start_of_turn_elem"]
        np.testing.assert_allclose(
            sadida["spell_triggered_start_of_turn"], tb.sum(axis=-1))
    def test_mech_tables_carry_nonzero_cast_limits(self):
        # Registration alone would pass with an all-zero column; the shipped
        # kits carry per-turn/per-target caps, so at least one limit column
        # is nonzero in a mech pack (legacy packs carry none of the keys).
        hits = sum(int(np.count_nonzero(self.sram_mech[k])) for k in (
            "spell_max_cast_turn", "spell_max_cast_target",
            "spell_max_cast_fight", "spell_initial_cooldown",
            "spell_global_cooldown", "spell_min_cast_interval"))
        self.assertGreater(hits, 0, "cast limits must reach generated packs")
        self.assertGreater(
            int(np.count_nonzero(self.sram_mech["spell_min_cast_interval"])), 0,
            "min-cast intervals must reach generated packs (not just register)")

    def test_mech_tables_carry_nonzero_buff_columns(self):
        # Registration alone would pass with all-zero buff columns; the
        # shipped kits carry priced AP/MP/power/resist/shield buffs.
        # spell_buff_active is all-zero by adapter contract (no
        # already-buffed state at row-build time).
        hits = sum(int(np.count_nonzero(pack[k]))
                   for pack in (self.sram_mech, self.sadida_mech, self.feca_mech)
                   for k in BUFF_COLUMNS if k != "spell_buff_active")
        self.assertGreater(hits, 0, "buff pricing must reach generated packs")
        for pack in (self.sram_mech, self.sadida_mech, self.feca_mech):
            self.assertEqual(0, int(np.count_nonzero(pack["spell_buff_active"])))

    def test_mech_tables_carry_nonzero_telezone_range_buff_duration(self):
        # Registration alone would pass with all-zero telezone/range
        # columns; shipped kits carry priced teleport/range/buff rows,
        # and the exact buff armed rounds reach the pack (w49-gereg).
        hits = sum(int(np.count_nonzero(pack[k]))
                   for pack in (self.sram_mech, self.sadida_mech,
                                self.feca_mech)
                   for k in TELEZONE_COLUMNS + RANGE_COLUMNS)
        self.assertGreater(hits, 0,
                           "telezone/range pricing must reach generated packs")
        hits = sum(int(np.count_nonzero(pack["spell_buff_duration"]))
                   for pack in (self.sram_mech, self.sadida_mech,
                                self.feca_mech))
        self.assertGreater(hits, 0,
                           "spell_buff_duration must reach generated packs")

    def test_mech_pack_carries_aura_ring_shapes(self):
        # Registration alone would pass with mis-shaped rings: both
        # vectors share one R per pack (the adapter's widest shipped
        # spawn list) and stack over encounters; legacy absence is
        # pinned by the GENERATED_MECH_COLUMNS loops above.
        cfg = Config()
        for pack in (self.sram_mech, self.sadida_mech, self.feca_mech):
            b = pack["hp"].shape[0]
            self.assertEqual(pack["spell_aura_ring_dmg"].shape[:3],
                             (b, cfg.n_actors, cfg.spells))
            self.assertEqual(pack["spell_aura_ring_dmg"].shape,
                             pack["spell_aura_ring_heal"].shape)
            for col in AURA_COLUMNS:
                self.assertTrue(np.all(np.isfinite(pack[col])), col)

    def test_mech_tables_carry_bestelem_heal_columns(self):
        # w49-bestelemheal emission gap (reviewer FAIL on dd12d0e): the
        # four BESTELEM_HEAL_COLUMNS were priced by the adapter under
        # --mech-tables but never registered in `rows`, so generated packs
        # dropped them at savez and the env presence gates stayed closed.
        # Shape/presence here (also via GENERATED_MECH_COLUMNS above);
        # pricing witnesses are the seeded fixtures themselves:
        # - spell_heal_elem: priced on every priced row (default fire
        #   code 2, routed codes where the level carries them) --
        #   nonzero on heal>0 slots in the 64-board packs.
        # - spell_heal_pct: enemy 1109 rows reach the seed-11 64-board
        #   packs (verified: 2 cells at 10.0).
        # - spell_best_damage: Sacrier's kill-retained 5901 carries a
        #   1200 component on the player slot of every board (verified:
        #   28.175); the level-20 Sram/Sadida packs retain no 1200 spell,
        #   so they price it zero.
        # - spell_heal_bonus: explicit zero witness -- no generated
        #   caster carries a `heals` ctx stat (the generator's fighter
        #   dicts and every shipped monster grade lack heals/heal_bonus/
        #   healBonus, live_adapter._HEAL_BONUS_KEYS), so the column is
        #   present-but-zero in every generated fixture by construction.
        #   Nonzero bonus pricing is pinned at the builder in
        #   combat/test_bestelemheal.py (`_heal_routing_component` with
        #   ctx {"heals": 7} -> bonus 7.0).
        cfg = Config()
        for pack in (self.sram_mech, self.sadida_mech, self.sacrier_mech):
            b = pack["hp"].shape[0]
            for col in BESTELEM_HEAL_COLUMNS:
                self.assertIn(col, pack, col)
                self.assertEqual((b, cfg.n_actors, cfg.spells),
                                 pack[col].shape, col)
                self.assertTrue(np.all(np.isfinite(pack[col])), col)
            self.assertTrue(bool((pack["spell_heal_bonus"] == 0.0).all()),
                            "generated fixtures carry no heals ctx stat")
            self.assertNotIn("spell_best_damage", self.sram_legacy)
            self.assertNotIn("spell_heal_bonus", self.sram_legacy)
        for pack in (self.sram_mech, self.sadida_mech):
            heal_slots = pack["spell_heal"] > 0
            self.assertGreater(int(heal_slots.sum()), 0)
            self.assertGreater(
                int(np.count_nonzero(pack["spell_heal_elem"][heal_slots])),
                0, "routed-heal element codes must reach generated packs")
            self.assertGreater(
                int(np.count_nonzero(pack["spell_heal_pct"])), 0,
                "1109 pct pricing must reach generated packs")
        sacrier = self.sacrier_mech
        ids = sacrier["spell_ids"][:, 0, :]
        self.assertTrue(bool((ids == 5901).any(axis=1).all()),
                        f"1200 spell 5901 crowded out: {ids.tolist()}")
        best_at_5901 = sacrier["spell_best_damage"][:, 0, :][ids == 5901]
        self.assertGreater(best_at_5901.size, 0)
        self.assertTrue(bool((best_at_5901 > 0).all()),
                        "5901 slots must carry priced spell_best_damage")

    def test_mech_tables_carry_parry_mult_trigger_columns(self):
        # w51-emitcomplete emission gap (v19 audit §3 items 1,2,4): the
        # parry/mult/trigger columns were priced by the adapter under
        # --mech-tables but never registered in `rows`, so generated
        # packs dropped them at savez. Shape/presence rides the
        # GENERATED_MECH_COLUMNS loops; pricing witnesses on the seeded
        # Sram pack (verified seed 11, 64 boards):
        # - spell 2965 (pure effect-162 enemy row): spell_parry_ap -10
        #   with spell_ap_delta 0 -- the 162 row prices the parry pool,
        #   never the AP-drain column (mechanics parry precedent).
        # - spell_charge_basic: enemy 4762 charge rows reach the pack.
        # Mult vectors and punishment caps price zero on these fixtures
        # (no retained 28xx/788 row at seed 11); their pricing is pinned
        # at the builder in test_live_adapter_mech.
        pack = self.sram_mech
        at_2965 = pack["spell_ids"] == 2965
        self.assertGreater(int(at_2965.sum()), 0,
                           "2965 absent from the seeded pack")
        self.assertTrue(bool((pack["spell_parry_ap"][at_2965] == -10.0).all()))
        self.assertTrue(bool((pack["spell_ap_delta"][at_2965] == 0.0).all()))
        self.assertGreater(
            int(np.count_nonzero(pack["spell_charge_basic"])), 0,
            "293 charge pricing must reach generated packs")
        for col in PARRY_COLUMNS + MULT_COLUMNS + TRIGGER_COLUMNS:
            self.assertNotIn(col, self.sram_legacy, col)

    def test_mech_registration_is_additive_over_the_legacy_pack(self):
        # Same seed/samples/class: --mech-tables adds exactly the
        # optional mech columns over the legacy key set (no RNG draws,
        # no board/kit divergence) -- the encounters and kits are the
        # legacy ones, key for key. The mech-priced legacy spell
        # columns (spell_damage / spell_dmg_min / spell_dmg_max /
        # spell_ally) reprice under mech pricing by pre-existing
        # design (TB/TE split, pure-buff ally flip) and are pinned
        # equal only on the identity/board keys here.
        mech, legacy = self.sram_mech_a, self.sram_legacy
        self.assertEqual(set(LEGACY_KEYS) | set(GENERATED_MECH_COLUMNS),
                         set(mech))
        self.assertLessEqual(set(legacy), set(mech))
        for key in legacy:
            self.assertEqual(legacy[key].shape, mech[key].shape, key)
        for key in ("spell_ids", "monster_id", "hp", "max_hp", "level",
                    "group", "first_team", "_classes", "initiative",
                    "alive", "spell_ap", "spell_rmin", "spell_rmax",
                    "spell_element", "spell_heal"):
            np.testing.assert_array_equal(mech[key], legacy[key], err_msg=key)

    def test_legacy_mode_key_set_is_the_pre_fix_set(self):
        self.assertEqual(LEGACY_KEYS, frozenset(self.sram_legacy))
        for col in GENERATED_MECH_COLUMNS:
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


class BossShufflePackTests(unittest.TestCase):
    """w44: the boss-pack path mirrors build_dataset.boss_shuffle (w43).

    The placed boss used to sit in the first enemy slot on every board
    (`boss == slot1`). The shuffle draws its slot uniformly over the
    enemy slots on the board; the boss flag, monster id and rule
    columns follow the drawn slot. Pinned on a seeded Feca boss pack
    (64 boards at seed 11 carry a rule slot in every enemy slot; the
    w46 fetched-grade selection -- grade nearest the dungeon level
    instead of a uniform draw over all grades -- shifts the RNG stream,
    and 16 boards no longer hit every slot).
    Non-boss generation is untouched (no draw on that path), pinned by
    the legacy key-set and same-seed tests above.
    """

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w44_boss_")
        cls.pack = _generate_boss(Path(cls.tmp.name) / "feca_boss.npz",
                                  samples=64)
        cls.pack_nongrid = _generate_boss(
            Path(cls.tmp.name) / "feca_boss_nongrid.npz", samples=8,
            grid=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_boss_rule_slots_are_distributed_over_enemy_slots(self):
        slots = set()
        for row in self.pack["rule_kind"]:
            hits = np.flatnonzero(row)
            if hits.size:
                slots.add(int(hits[0]))
        self.assertEqual({1, 2, 3, 4}, slots)

    def test_boss_flag_and_rule_follow_the_drawn_slot(self):
        pack = self.pack
        self.assertTrue(bool(pack["boss_pack"]))
        for b in range(pack["hp"].shape[0]):
            for slot in np.flatnonzero(pack["rule_kind"][b]):
                slot = int(slot)
                self.assertTrue(bool(pack["boss"][b, slot]),
                                f"row {b}: rule boss at slot {slot} lacks boss flag")
                self.assertNotEqual(0, int(pack["monster_id"][b, slot]))
                self.assertTrue(bool(pack["alive"][b, slot]))
                self.assertGreaterEqual(int(pack["group"][b]), slot)

    def test_boss_pack_carries_mech_physics_buff_and_rule_columns(self):
        pack = self.pack
        cfg = Config()
        b = pack["hp"].shape[0]
        for col in GENERATED_MECH_COLUMNS:
            self.assertIn(col, pack, col)
            if col == "spell_buff_active":
                want = (b, cfg.n_actors, cfg.spells, cfg.n_actors)
            elif col == "spell_kill_creatures":
                want = (b, cfg.n_actors, cfg.spells, 8)
            elif col in RING_COLUMNS:
                want = (b, cfg.n_actors, cfg.spells, pack[col].shape[-1])
                self.assertGreater(pack[col].shape[-1], 0, col)
            elif col in VECTOR_COLUMNS:
                want = (b, cfg.n_actors, cfg.spells, 5)
            else:
                want = (b, cfg.n_actors, cfg.spells)
            self.assertEqual(want, pack[col].shape, col)
        for col in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
            self.assertIn(col, pack, col)
            self.assertEqual((b, cfg.n_actors), pack[col].shape, col)
        # Staged boss CLI: the max tier sheet on the player slot
        # (slow-descent x0.90 of the default sheet: power 150 -> 135,
        # res 35 -> 32; stale 150/30 expectation predates that tier).
        # w49-foldfix regime fold: per-board sampled subset over Feca's
        # trio (earth/fire/water) -- scalar tier power 135 everywhere,
        # tier element folded additively (135+1350=1485) on sampled
        # slots only; air (outside the trio) never folds.
        self.assertEqual(3, pack["power"].ndim)
        rows = pack["power"][:, 0, :]
        np.testing.assert_array_equal(rows[:, 0], 135.0)
        np.testing.assert_array_equal(rows[:, 4], 135.0)
        self.assertTrue(bool(np.isin(rows[:, 1:4], [135.0, 1485.0]).all()))
        self.assertTrue(bool((rows[:, 1:4] == 1485.0).any(axis=1).all()))
        self.assertNotIn("power_fold_element", pack)
        np.testing.assert_array_equal(
            pack["res"][:, 0, :], np.full((b, 5), 32.0, dtype=np.float32))

    def test_boss_grid_pack_carries_cell_and_arena_id(self):
        # w49-gridfix: --grid boss packs must CONTAIN the adapter's grid
        # keys (they were sampled and used for pairwise dist, then dropped
        # at pack assembly -- 0 shipped boss packs carried them).
        from combat.encounter.grid_arenas import arena_pool
        pack = self.pack
        cfg = Config()
        b = pack["hp"].shape[0]
        self.assertGreater(b, 0)
        self.assertIn("cell", pack)
        self.assertIn("arena_id", pack)
        self.assertEqual((b, cfg.n_actors), pack["cell"].shape)
        self.assertEqual((b,), pack["arena_id"].shape)
        self.assertTrue(np.issubdtype(pack["cell"].dtype, np.integer))
        self.assertTrue(np.issubdtype(pack["arena_id"].dtype, np.integer))
        # Alive slots sit on real arena cells; dead/padding slots are -1.
        self.assertTrue(bool((pack["cell"][pack["alive"]] >= 0).all()))
        self.assertTrue(bool((pack["cell"][~pack["alive"]] == -1).all()))
        self.assertTrue(bool((pack["arena_id"] >= 0).all()))
        self.assertLessEqual({int(x) for x in pack["arena_id"]},
                             set(arena_pool()))

    def test_boss_nongrid_pack_omits_cell_and_arena_id(self):
        # Grid keys are written only under --grid: a non-grid boss pack
        # keeps its exact pre-fix key set (no cell/arena_id).
        self.assertGreater(self.pack_nongrid["hp"].shape[0], 0)
        self.assertNotIn("cell", self.pack_nongrid)
        self.assertNotIn("arena_id", self.pack_nongrid)


class KitPinTests(unittest.TestCase):
    """w49 kit retention pins: kill/heal/summon survive the top-4 cut.

    Census (spells.jsonl breed books; expanded-row pricing as in
    `FightAdapter.player_kit_pins`): row-kill (effect 141, incl.
    792/1160 riders) in 11/16 books -- Osamodas, Enutrof, Sram (74 via
    rider), Xelor, Eniripsa, Cra (5737/5543 via riders), Sadida,
    Sacrier, Pandawa (6997 via rider), Masqueraider, Foggernaut;
    direct-141 only in 8 of those (all but Sram/Cra/Pandawa). Heal
    (raw, incl. mixed heal+damage) in 6/16: Osamodas, Xelor, Ecaflip
    (7467, mixed only), Eniripsa, Sadida, Foggernaut. Priced summon in
    13/16 (all but Feca/Sram/Iop); Sram's double (74, effect 180) is
    summon-RETENTION-only since w49-summonretain (no species priced).
    The weapon (effect-100 line, spell 0) and power-buff (effect 138,
    priced `buff_power > 0`) categories join the same pin list
    (w49-iopfix): no breed book carries effect 100, so GE appends the
    harvested weapon row to every class kit; 12/16 books carry a
    power-buff spell (Feca 422-class rows, Iop 8137 `Power`, Sram 68,
    ...). Feca carries none of kill/heal/summon, so its
    pre-w49-iopfix pin list was empty and its kit was the legacy
    damage-top-4 [9747, 8, 19, 9]; it now pins weapon + power-buff
    ahead of the damage fill.
    """

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w49_kitpin_")
        tmp = Path(cls.tmp.name)
        cls.enu_boss = _generate_boss_class(tmp / "enu_boss.npz", "Enutrof")
        cls.eca = _generate(tmp / "eca.npz", "Ecaflip", 8, mech=True)
        cls.eni = _generate(tmp / "eni.npz", "Eniripsa", 8, mech=True)
        cls.feca = _generate(tmp / "feca.npz", "Feca", 8, mech=False)
        cls.iop = _generate(tmp / "iop.npz", "Iop", 8, mech=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _player_ids(self, pack):
        return pack["spell_ids"][:, 0, :]

    def test_boss_pack_kill_spell_survives_in_player_kit(self):
        pack = self.enu_boss
        ids = self._player_ids(pack)
        # INVERTED (w49-killgate Design Z): Enutrof's only 141 spell,
        # 6821 Living Chest (`a,F4181` + sibling summon 1011), no longer
        # pins AS A KILL. It still pins via the summon category when it
        # is the book's best-ranked summon carrier at the picked level;
        # at the boss-pack level another summon spell outranks it and
        # 6821 (zero damage rank) is crowded out -- the guaranteed
        # kill slot was the artifact. Wherever it appears it must price
        # spell_kill=0 with zeroed gate columns, and no player slot in
        # the pack may price an enemy kill (no A-mask 141 in the book).
        for b, s in np.argwhere(ids == 6821):
            self.assertEqual(0.0, float(pack["spell_kill"][b, 0, s]),
                             "6821 slot must carry spell_kill=0 (a,F4181)")
            self.assertEqual(0.0, float(pack["spell_kill_enemy"][b, 0, s]))
        self.assertTrue(bool((pack["spell_kill"][:, 0, :] == 0.0).all()),
                        "enu player kit must price no boss kill")

    def test_mixed_heal_and_summon_retained(self):
        # Ecaflip's only heal is 7467 (heal+damage): it counts as
        # heal-retained even though its priced row carries heal=0
        # (spell_row_from_level zeroes heal on damaging spells), and
        # 7459 is its only summon carrier.
        ids = self._player_ids(self.eca)
        self.assertTrue(bool((ids == 7467).any(axis=1).all()),
                        f"mixed-heal 7467 crowded out: {ids.tolist()}")
        self.assertTrue(bool((ids == 7459).any(axis=1).all()),
                        f"summon 7459 crowded out: {ids.tolist()}")

    def test_pure_heal_retained_and_priced(self):
        pack = self.eni
        ids = self._player_ids(pack)
        # 4951 is Eniripsa's pure heal; a kill spell must also survive.
        self.assertTrue(bool((ids == 4951).any(axis=1).all()),
                        f"pure heal 4951 crowded out: {ids.tolist()}")
        self.assertTrue(bool((pack["spell_heal"][:, 0, :].max(axis=1) > 0).all()))
        # INVERTED (w49-killgate Design Z): every eniripsa 141 is the
        # summon-replace type (`a,P,F4230` 5471 &c -- no enemy-permitting
        # mask in the book, killsus section 3), so the player kill
        # column is all-zero. INVERTED AGAIN (w49-foldfix pin gate): a
        # creature/summoner-restricted kill (`kill_enemy=0`) pins neither
        # as kill nor as summon, so 5471 no longer occupies a slot --
        # the kit keeps the heal + weapon pins and both top damage
        # spells (5797 + next-ranked 5465/5663 by board level).
        self.assertFalse(bool((ids == 5471).any()),
                         f"restricted-kill 5471 still kitted: {ids.tolist()}")
        self.assertTrue(bool((ids == 5797).any(axis=1).all()),
                        f"top damage 5797 crowded out: {ids.tolist()}")
        self.assertTrue(bool((pack["spell_damage"][:, 0, :] > 0).sum(axis=1).min() >= 3),
                        f"expected weapon + two damage spells: {ids.tolist()}")
        self.assertTrue(bool((pack["spell_kill"][:, 0, :].max(axis=1) == 0.0).all()))

    def test_weapon_and_power_buff_retained_iop_default(self):
        # w49-iopfix, Iop at the GE default player level 20 (fixture:
        # seed 11, samples=8, mech tables). Before this wave the
        # damage-ranked top-4 was [8293, 8093, 8139, 8295] on every
        # row: the weapon spell (id 0, effect-100 line, harvested
        # `is_weapon` row) was dropped at kit construction (breed
        # books carry class spells only) and the power-buff spell
        # 8137 `Power` (effect 138) ranked 0 damage and was crowded
        # out, so actor-0 `spell_buff_power` was all-zero. Now the
        # weapon pin replaces the lowest-ranked damage spell and the
        # power-buff pin the next: [0, 8137, 8293, 8093], with the
        # 8137 slot carrying its priced buff_power (> 0).
        ids = self._player_ids(self.iop)
        want = np.tile(np.array([0, 8137, 8293, 8093]),
                       (ids.shape[0], 1))
        np.testing.assert_array_equal(ids, want)
        for b, s in np.argwhere(ids == 8137):
            self.assertGreater(
                float(self.iop["spell_buff_power"][b, 0, s]), 0.0,
                "8137 slot must carry nonzero spell_buff_power")
        for b, s in np.argwhere(ids == 0):
            self.assertGreater(float(self.iop["spell_damage"][b, 0, s]),
                               0.0, "weapon slot must price damage > 0")
            self.assertEqual(0.0, float(self.iop["spell_element"][b, 0, s]),
                             "weapon-hit line is neutral (element 0)")

    def test_unpinned_mechanics_class_kit_weapon_buff_diff_only(self):
        # Feca: no kill/heal/summon in book. Pre-w49-iopfix fixture
        # (every row): base f3924d6, seed 11, samples=8 -> legacy
        # damage-top-4 [9747, 8, 19, 9]. The only diff now is the
        # enumerated retention: weapon 0 replaces 9 (lowest-ranked
        # damage spell), power-buff 20 replaces 19 (next) -- shared
        # keys/shapes otherwise unchanged (retention-only diff).
        ids = self._player_ids(self.feca)
        want = np.tile(np.array([0, 20, 9747, 8]), (ids.shape[0], 1))
        np.testing.assert_array_equal(ids, want)



class DefaultSummonRetentionTests(unittest.TestCase):
    """w49-summonretain: DEFAULT-tier (non-boss) player kits retain a
    summon cast. Root cause for the shipped zero: the 112-pack regen
    branch predated kitpins (`pins={}` on both GE paths at generation);
    the pinned boss-only regen never regenerated the default tiers.
    The GE code path itself pins both paths at HEAD -- these fixtures
    pin that behaviour per class so a default path can never silently
    lose it again, at the shipped default preset (`--stats-preset
    default`, player level 20), classifier-verified:

    * Rogue: a priced summon row survives in every board
      (`spell_summon_hp > 0` on the player slot -- the adapter's own
      `_SUMMON_IDS` pricing, not a hand-picked spell id). Osamodas /
      Foggernaut summon carriers are all creature/summoner-restricted
      kills at this level, so the w49-foldfix pin gate refuses their
      summon pins (see the test body);
    * Sram: spell 74 (effect 180, "Creates a double of the caster") is
      in every kit -- retention-only (no species priced, so
      `spell_summon_hp` stays 0 by design; see
      `live_adapter._SUMMON_RETENTION_IDS`);
    * slot budget invariant: exactly 4 player spell slots per board.
    Feca (no kill/heal/summon in book) is already pinned byte-exact by
    `KitPinTests.test_unpinned_mechanics_class_kit_weapon_buff_diff_only`.
    """

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w49_summonretain_")
        tmp = Path(cls.tmp.name)
        cls.packs = {}
        for class_name in ("Osamodas", "Sram", "Foggernaut", "Rogue"):
            cls.packs[class_name] = _generate(
                tmp / f"{class_name.lower()}_default.npz", class_name, 8,
                mech=True, stats_preset="default")
        # Builder-classifier check for Sram's double, from the shipped
        # graph the adapter prices from (not a guessed id -> effect map).
        cls.sram74_effects = set()
        for line in (GG / "spells.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sp = json.loads(line)
            if int(sp["spell_id"]) == 74:
                for lv in sp.get("levels") or []:
                    for eff in lv.get("effects") or []:
                        cls.sram74_effects.add(
                            int(eff.get("effect_id") or eff.get("effectId") or -1))
                break

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _player_ids(self, pack):
        return pack["spell_ids"][:, 0, :]

    def test_priced_summon_retained_in_default_kits(self):
        for class_name in ("Osamodas", "Foggernaut", "Rogue"):
            pack = self.packs[class_name]
            ids = self._player_ids(pack)
            self.assertEqual(4, ids.shape[1], class_name)
            if class_name == "Rogue":
                # Rogue's summon carriers are unrestricted (no 141), so
                # the summon pin stands.
                self.assertTrue(
                    bool((pack["spell_summon_hp"][:, 0, :] > 0).any(axis=1).all()),
                    f"{class_name} default kit lost its priced summon: {ids.tolist()}")
            else:
                # w49-foldfix pin gate: at level 20 EVERY Osamodas /
                # Foggernaut summon carrier also carries a direct
                # creature/summoner-restricted 141 (`a,P,F<own>` /
                # `a,F<own>`, priced `kill_enemy=0`), so none of them
                # pins as a summon and none ranks into the kit -- the
                # slot goes to the next damage spell instead. (This
                # reverses the summonretain expectation for these two
                # classes; the restricted carriers are asserted absent
                # and no priced summon body survives.)
                restricted = {9643} if class_name == "Osamodas" else {3212}
                self.assertFalse(
                    bool((ids == sorted(restricted)[0]).any()),
                    f"{class_name} restricted summon still kitted: {ids.tolist()}")
                self.assertTrue(
                    bool((pack["spell_summon_hp"][:, 0, :] == 0.0).all()),
                    f"{class_name} kit prices a gated summon body: {ids.tolist()}")

    def test_sram_double_retained_in_default_kit(self):
        # 180 is in the retention classifier; 74 must survive the
        # damage-top-4 cut on every default board (it is also Sram's
        # kill-rider pin, but retention must not depend on that).
        self.assertIn(180, self.sram74_effects)
        ids = self._player_ids(self.packs["Sram"])
        self.assertEqual(4, ids.shape[1])
        self.assertTrue(bool((ids == 74).any(axis=1).all()),
                        f"Sram double 74 crowded out: {ids.tolist()}")
        # w49-iopfix dedupe: spell 0 is the retained weapon row GE
        # appends to every class kit (not padding), so the pre-iopfix
        # "(ids != 0).all()" fill assertion is replaced by the weapon
        # pin's presence alongside the summon pin.
        self.assertTrue(bool((ids == 0).any(axis=1).all()),
                        f"weapon spell 0 crowded out: {ids.tolist()}")

    def test_double_only_spell_is_summon_pinned(self):
        # Synthetic pins unit: a pure-180 spell (no kill rider) is
        # summon-pinned by `player_kit_pins` alongside a kill pin, in
        # kitpins priority order (kill, summon). Before
        # w49-summonretain the double-only spell pinned nothing.
        from combat.encounter.live_adapter import FightAdapter
        adapter = FightAdapter(Config(), mech_tables=True)
        base = next(lv for lv in adapter.levels.values()
                    if lv.get("spell_id") == 74)
        kill_lv = dict(base, spell_id=9902, level_id=990002,
                       effects=[{"effect_id": 141, "dice_num": 10,
                                 "dice_side": 10, "value": 0, "duration": 0,
                                 "delay": 0, "target_mask": "", "zone": "",
                                 "triggers": "I"}])
        dbl_lv = dict(base, spell_id=9901, level_id=990001,
                      effects=[{"effect_id": 180, "dice_num": 0,
                                "dice_side": 0, "value": 0, "duration": 0,
                                "delay": 0, "target_mask": "", "zone": "",
                                "triggers": "I"}])
        adapter.levels = {990001: dbl_lv, 990002: kill_lv}
        spells = [{"id": 9901, "spell_level_id": 990001},
                  {"id": 9902, "spell_level_id": 990002}]
        self.assertEqual([9902, 9901], adapter.player_kit_pins(spells))
        self.assertEqual([], adapter.player_kit_pins([]))


class UtilityRetentionTests(unittest.TestCase):
    """w49-utilityretain: invis/teleport/swap/AP-MP-buff casts survive the
    top-`cfg.spells` damage cut.

    Rule as built (`FightAdapter.player_kit_pins`): a sixth pin category
    after kill>heal>summon>weapon>power-buff -- utility = expanded level
    carrying effect 150 (invisibility), a teleport/swap line (priced
    `teleport_kind != 0` / `swap > 0`), or `buff_ap`/`buff_mp`/
    `buff_power > 0`. Representative: highest `_rank_damage`, ties to the
    lowest spell id (the existing category rule); a spell already pinned
    by an earlier category (e.g. the power-buff representative) satisfies
    utility and frees the slot. Enemy kits ride the same `apply_pins`
    truncation in `build`: with no caller pins for the slot, the utility
    representative is derived from the kit (`_utility_pin_for_spell_ids`)
    -- the mobmechanics evidence (monster 462's invisibility 6323 ranked
    below top-4 damage) is enemy-side.
    """

    def _adapter_with(self, specs):
        """Synthetic-level adapter: specs = {sid: [effect dicts]} cloned
        from a shipped level row (the summon-pin fixture pattern)."""
        from combat.encounter.live_adapter import FightAdapter
        adapter = FightAdapter(Config(), mech_tables=True)
        base = next(lv for lv in adapter.levels.values()
                    if lv.get("spell_id") == 74)
        levels = {}
        for sid, effects in specs.items():
            lid = 990000 + sid
            levels[lid] = dict(base, spell_id=sid, level_id=lid,
                               effects=effects)
        adapter.levels = levels
        return adapter

    @staticmethod
    def _eff(eid, dice=0, value=0, duration=0):
        return {"effect_id": eid, "dice_num": dice, "dice_side": dice,
                "value": value, "duration": duration, "delay": 0,
                "target_mask": "", "zone": "", "triggers": "I"}

    def test_player_utility_pin_after_power_buff(self):
        # Kill (9905) > power-buff (9910) > utility (9903, invis with a
        # damage rider -- highest-ranked utility candidate, ahead of the
        # pure teleport 9904). Damage fill 9906 pins nothing.
        adapter = self._adapter_with({
            9903: [self._eff(97, dice=30), self._eff(150, duration=2)],
            9904: [self._eff(4)],
            9905: [self._eff(141, dice=10)],
            9906: [self._eff(97, dice=50)],
            9910: [self._eff(138, dice=20), self._eff(97, dice=4)],
        })
        spells = [{"id": sid, "spell_level_id": 990000 + sid}
                  for sid in (9903, 9904, 9905, 9906, 9910)]
        self.assertEqual([9905, 9910, 9903], adapter.player_kit_pins(spells))

    def test_exempt_overcap_trim_forces_repeatable_filler(self):
        # w51-utilityfix2 regression (reviewer probe): cap 4, six
        # distinct pins -- kill 9905, heal 9907, summon 9908, weapon
        # 9909, buff-damage 9910, utility-damage 9904 -- all
        # non-repeatable, plus repeatable damage filler 9911 in the
        # book. Fixture pattern: UtilityRetentionTests._adapter_with
        # synthetic spell-74-cloned levels (as
        # test_player_utility_pin_after_power_buff); the kit below
        # simulates player_kit_pins' _kit_of / apply_pins truncation
        # (pins, then damage-ranked rest, cut to cfg.spells == 4).
        # Hand derivation: >= 2 pins carry non-weapon damage, so the
        # exemption stands; removing the weapon pin leaves 5 pins,
        # trimmed to cap [9905, 9907, 9908, 9910]; the forced loop
        # then drops the last pin (9910) and appends the repeatable
        # candidate 9911, and the next kit carries a repeatable.
        # Pre-fix this returned [9905, 9907, 9908, 9910] (drop-last
        # then break at len >= cap, filler never appended).
        adapter = self._adapter_with({
            9904: [self._eff(97, dice=30), self._eff(150, duration=2)],
            9905: [self._eff(141, dice=10), self._eff(97, dice=10)],
            9907: [self._eff(81, dice=20), self._eff(97, dice=5)],
            9908: [self._eff(180), self._eff(97, dice=15)],
            9909: [self._eff(100, dice=8)],
            9910: [self._eff(138, dice=20), self._eff(97, dice=4)],
            9911: [self._eff(97, dice=6)],
        })
        for lv in adapter.levels.values():
            lv["min_cast_interval"] = 0 if lv["spell_id"] == 9911 else 1
            lv["max_cast_per_turn"] = 1
        spells = [{"id": sid, "spell_level_id": 990000 + sid}
                  for sid in (9905, 9907, 9908, 9909, 9910, 9904, 9911)]
        pins = adapter.player_kit_pins(spells)
        self.assertEqual([9905, 9907, 9908, 9911], pins)
        self.assertNotIn(9909, pins)  # weapon displaced by exemption
        self.assertNotIn(9904, pins)  # utility fits only if floor allows
        ranked_rest = [9904, 9908, 9905, 9909, 9911, 9907, 9910]
        kit = (list(pins)
               + [s for s in ranked_rest if s not in pins])[:4]
        dmg_ids = {9904, 9905, 9907, 9908, 9910, 9911}  # 97-carriers, not weapon 9909
        kit_dmg = [s for s in kit if s in dmg_ids]
        self.assertGreaterEqual(len(kit_dmg), 2)
        self.assertIn(9911, kit_dmg)  # >= 1 repeatable (the filler)

    def test_player_utility_dedupes_onto_power_pin(self):
        # The power-buff representative (9920, damage rider) is also the
        # highest-ranked utility candidate: pinned once, the pure
        # invisibility 9921 adds no second displacement.
        adapter = self._adapter_with({
            9920: [self._eff(138, dice=20), self._eff(97, dice=40)],
            9921: [self._eff(150, duration=2)],
            9922: [self._eff(97, dice=50)],
        })
        spells = [{"id": sid, "spell_level_id": 990000 + sid}
                  for sid in (9920, 9921, 9922)]
        self.assertEqual([9920], adapter.player_kit_pins(spells))

    def test_enemy_invis_retained_in_build_below_top4_damage(self):
        # 462-like synthetic monster: five damage spells + an invisibility
        # spell ranked below the top-4 damage lines. Unpinned enemy slot
        # (pins={} -- the GE shape passes pins only for slot 0) retains
        # the invisibility spell, displacing only 9604's damage fill.
        from combat.encounter.live_adapter import FightAdapter
        adapter = self._adapter_with({
            9601: [self._eff(97, dice=50)],
            9602: [self._eff(97, dice=40)],
            9603: [self._eff(97, dice=30)],
            9604: [self._eff(97, dice=20)],
            9605: [self._eff(97, dice=10)],
            9606: [self._eff(97, dice=5), self._eff(150, duration=2)],
        })
        adapter.monsters = dict(adapter.monsters)
        adapter.monsters[236] = dict(adapter.monsters[236],
                                     spell_ids=[9601, 9602, 9603, 9604,
                                                9605, 9606])
        adapter.learned_kits = {}
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200,
             "ap": 6, "mp": 3, "cell": 0},
            {"id": 2, "is_me": False, "name": "Purple Piwi", "hp": 180,
             "ap": 6, "mp": 3, "cell": 1},
        ]
        _spec, _tables, slots, _grades = adapter.build(fighters, [], pins={})
        self.assertEqual([9606, 9601, 9602, 9603], slots[1])
        # An explicit caller pin list for the slot always wins: no
        # derived utility pin is prepended.
        _spec, _tables, slots, _grades = adapter.build(
            fighters, [], pins={1: [9601]})
        self.assertEqual([9601, 9602, 9603, 9604], slots[1])


class BossFetchedGradeTests(unittest.TestCase):
    """w46 fetched-grade pin: boss rows carry the grade FETCHED at the
    species' dungeon level (papycha_boss_map nearest grade), not a
    uniform draw over all grades.

    The shuffle tests above pass under either grade selection; this one
    re-derives the fetched grade independently -- parsed here from
    papycha_boss_map.json + monsters.jsonl, nearest grade by abs(level
    diff), first-minimal tie-break in shipped grade order, reimplemented
    rather than imported from the generator -- and requires every row to
    carry a boss-flagged slot whose (level, hp) equals it EXACTLY. A
    revert to the uniform grade draw mismatches on some row with
    overwhelming probability (every matched species in the seed-11 pack
    is multi-grade). Minimal fixture: the helper-default 16 boards at
    seed 11 (verified: all 16 match, and one row's fetched grade sits
    above 200 -- shipped fetched grades reach level 440 -- so a
    <=200 clamp on the fetched grade fails here too). Mate bosses added
    beside the placed boss are exempt: only the at-least-one match per
    row is asserted.
    """

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w49_bossfetch_")
        cls.pack = _generate_boss(Path(cls.tmp.name) / "feca_boss_fetched.npz",
                                  samples=16)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _fetched_grades(self):
        """{monster_id: (level, life_points)} fetched at dungeon level."""
        dungeon_level = {}
        for entry in json.loads(
                (GG / "papycha_boss_map.json").read_text(encoding="utf-8")):
            for mid in entry.get("monster_ids") or []:
                dungeon_level[int(mid)] = int(entry.get("level") or 0)
        fetched = {}
        for line in (GG / "monsters.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            mon = json.loads(line)
            mid = int(mon["monster_id"])
            if mid not in dungeon_level:
                continue
            grades = [g for g in (mon.get("grades") or [])
                      if (g.get("life_points") or 0) > 0
                      and 1 <= int(g.get("level") or 0)]
            if not grades:
                continue
            best, best_dist = None, None
            for g in grades:  # shipped order; strict < keeps first-minimal
                dist = abs(int(g.get("level") or 0) - dungeon_level[mid])
                if best_dist is None or dist < best_dist:
                    best, best_dist = g, dist
            fetched[mid] = (int(best.get("level") or 0),
                            int(best.get("life_points") or 0))
        return fetched

    def test_boss_rows_carry_fetched_grade_at_dungeon_level(self):
        pack = self.pack
        fetched = self._fetched_grades()
        n_rows, n_actors = pack["hp"].shape
        self.assertGreater(n_rows, 0)
        no_match = []
        over_200 = 0
        for b in range(n_rows):
            matches = []
            for slot in range(1, n_actors):
                if not pack["boss"][b, slot]:
                    continue
                want = fetched.get(int(pack["monster_id"][b, slot]))
                if want is None:
                    continue
                got = (int(pack["level"][b, slot]), float(pack["hp"][b, slot]))
                if got == (want[0], float(want[1])):
                    matches.append(want)
            if not matches:
                no_match.append(b)
            elif any(level > 200 for level, _hp in matches):
                over_200 += 1
        self.assertEqual([], no_match,
                         "boss rows without a fetched-grade (level, hp) match")
        self.assertGreater(over_200, 0,
                           "no row carries a fetched grade above level 200; "
                           "a <=200 clamp would pass silently")


def _generate_build(out: Path, build: str, element: str = "", samples: int = 8) -> dict:
    """A Sadida pack at the fixed `max` tier (budget B=135) with a --build archetype.

    B=135 is the slow-descent max tier: DEFAULT_REGIME power 150 x0.90
    (round-half-up), per tools/generate_encounters.py SLOW_DESCENT_FACTORS
    and its per-tier vector comment (max: power135/res32/HP4050/AP11/MP5).
    """
    cmd = [sys.executable, str(GENERATOR), "--samples", str(samples), "--seed", "11",
           "--class-name", "Sadida", "--stats-preset", "max", "--build", build,
           "--out", str(out)]
    if element:
        cmd += ["--build-element", element]
    subprocess.run(cmd, cwd=str(DN), check=True, capture_output=True, text=True)
    with np.load(out) as data:
        return {k: data[k] for k in data.files}


class GeneratedPackBuildArchetypeTests(unittest.TestCase):
    """`--build` splits the tier budget across the class's elements (Sadida:
    earth/fire/water). Budget B is the TOTAL across the chosen elements;
    at the fixed `max` tier used here B=135 (slow-descent x0.90 of the
    default power 150; tools/generate_encounters.py:121-124,131).
    Enemy power stays the broadcast scalar enemy power (10 on occupied
    slots, w29) in the [B,N,5] pack, zero on padding slots."""

    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not GG.joinpath("live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w20_gen_")
        tmp = Path(cls.tmp.name)
        cls.mono = _generate_build(tmp / "mono.npz", "mono")
        cls.mono_fire = _generate_build(tmp / "mono_fire.npz", "mono", "fire")
        cls.hybrid = _generate_build(tmp / "hybrid.npz", "hybrid")
        cls.hybrid_pair = _generate_build(tmp / "hybrid_pair.npz", "hybrid", "fire,water")
        cls.omni = _generate_build(tmp / "omni.npz", "omni")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _check(self, pack, want_row, elements):
        self.assertEqual(3, pack["power"].ndim)
        self.assertEqual(5, pack["power"].shape[2])
        np.testing.assert_allclose(
            pack["power"][:, 0, :], np.broadcast_to(want_row, pack["power"][:, 0, :].shape))
        # max tier budget: 150 (default power) x0.90 = 135 total across elements.
        np.testing.assert_allclose(pack["power"][:, 0, :].sum(axis=1), 135.0)
        # Monsters carry no per-element stats: their scalar enemy power
        # (10, unified in w29; live_adapter sets power[0, idx] = 10.0 for
        # foes) broadcasts across all five slots on occupied rows, and
        # padding slots stay zero.
        occupied = pack["monster_id"][:, 1:] != 0
        self.assertTrue(bool(occupied.any()))
        np.testing.assert_allclose(pack["power"][:, 1:, :][occupied], 10.0)
        np.testing.assert_allclose(pack["power"][:, 1:, :][~occupied], 0.0)
        self.assertEqual(elements, str(pack["power_build_elements"]))

    def test_mono_defaults_to_first_class_element_in_env_order(self):
        # Sadida set {earth, fire, water}; env order earth < fire < water.
        # Whole max-tier budget B=135 in one element.
        self._check(self.mono, [0, 135, 0, 0, 0], "earth")

    def test_mono_named_element_gets_the_whole_budget(self):
        self._check(self.mono_fire, [0, 0, 135, 0, 0], "fire")

    def test_hybrid_defaults_to_first_two_class_elements(self):
        # 135/2 = 67.5 per element.
        self._check(self.hybrid, [0, 67.5, 67.5, 0, 0], "earth,fire")

    def test_hybrid_named_pair_splits_half_half(self):
        self._check(self.hybrid_pair, [0, 0, 67.5, 67.5, 0], "fire,water")

    def test_omni_splits_the_budget_three_ways(self):
        # 135/3 = 45 per element.
        self._check(self.omni, [0, 45, 45, 45, 0], "earth,fire,water")

    def test_mono_outside_the_class_set_refuses(self):
        out = Path(self.tmp.name) / "bad.npz"
        proc = subprocess.run(
            [sys.executable, str(GENERATOR), "--samples", "4", "--seed", "11",
             "--class-name", "Sadida", "--build", "mono", "--build-element", "air",
             "--out", str(out)],
            cwd=str(DN), capture_output=True, text=True)
        self.assertNotEqual(0, proc.returncode)
        self.assertIn("air", proc.stderr)
        self.assertFalse(out.exists())

    def test_build_without_class_refuses(self):
        proc = subprocess.run(
            [sys.executable, str(GENERATOR), "--samples", "4", "--seed", "11",
             "--build", "omni", "--out", str(Path(self.tmp.name) / "noclass.npz")],
            cwd=str(DN), capture_output=True, text=True)
        self.assertNotEqual(0, proc.returncode)
        self.assertIn("--class-name", proc.stderr)

    def test_legacy_scalar_pack_loads_and_plays(self):
        # The no-flag corpus shape (scalar [B,N] power) still loads through
        # train.load_encounters and steps in the env at the legacy width.
        from combat.encounter import train as enc_train
        from combat.encounter.env import initial_state, observe, step
        path = Path(self.tmp.name) / "legacy.npz"
        subprocess.run(
            [sys.executable, str(GENERATOR), "--samples", "4", "--seed", "11",
             "--class-name", "Sadida", "--out", str(path)],
            cwd=str(DN), check=True, capture_output=True, text=True)
        tables, spec = enc_train.load_encounters(path)
        self.assertEqual(2, np.asarray(spec["power"]).ndim)
        # Generated packs now carry pairwise dist even in the legacy-power mode.
        self.assertEqual(3, np.asarray(spec["dist"]).ndim)
        cfg = Config()
        state = initial_state(spec, tables, cfg)
        obs, _glob, _mask = observe(state, tables, cfg)
        self.assertEqual(49, np.asarray(obs).shape[-1])  # legacy 13 + 4*9
        acts = {"move": np.ones((np.asarray(spec["hp"]).shape[0], cfg.n_actors), np.int32),
                "spell": np.full((np.asarray(spec["hp"]).shape[0], cfg.n_actors),
                                 cfg.spells, np.int32),
                "target": np.zeros((np.asarray(spec["hp"]).shape[0], cfg.n_actors), np.int32)}
        state = step(state, acts, tables, cfg)
        self.assertIn("hp", state)


class BuildSharesHelperTests(unittest.TestCase):
    """The budget-split table itself, without a subprocess pack."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "w20_generate_encounters", DN / "tools" / "generate_encounters.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def test_class_elements_env_order_and_substring_trap(self):
        self.assertEqual(("earth", "fire", "water"),
                         self.mod._class_elements("Sadida"))
        # "cra" is a substring of "sacrier": longest token must win.
        self.assertEqual(("earth", "water", "air"),
                         self.mod._class_elements("Sacrier"))
        self.assertEqual(("earth", "fire", "air"),
                         self.mod._class_elements("Sram's Shadow"))

    def test_shares_sum_and_neutral_slot_is_zero(self):
        for build, picked in (("mono", ("earth",)), ("hybrid", ("earth", "fire")),
                              ("omni", ("earth", "fire", "water"))):
            chosen, shares = self.mod.build_shares(build, "Sadida")
            self.assertEqual(picked, chosen)
            self.assertAlmostEqual(1.0, float(shares.sum()))
            self.assertEqual(0.0, float(shares[0]))

    def test_outside_set_and_misuse_refuse(self):
        with self.assertRaises(ValueError):
            self.mod.build_shares("mono", "Sadida", "air")
        with self.assertRaises(ValueError):
            self.mod.build_shares("hybrid", "Sadida", "earth,air")
        with self.assertRaises(ValueError):
            self.mod.build_shares("omni", "Sadida", "earth")
        with self.assertRaises(ValueError):
            self.mod.build_shares("mono", "Sadida", "neutral")


class BuildDatasetColumnRegistrationTests(unittest.TestCase):
    def test_triggered_and_state_columns_registered(self):
        # Registration parity with the generator: build_dataset previously
        # emitted the five MECH columns and the summon columns but no
        # TB/TE/state keys. Its current row sources type none of those, so
        # this pins keys+shape, not values.
        # The per-element vectors are NOT here: emitting spell_damage_elem
        # from build_dataset (reading touch `damage_elem` / class rows)
        # is outside this change's write-set -- pinned absent so the gap
        # is explicit, not silent (see handoff Needs-from-others).
        data = build_dataset_build(8, 5)
        cfg = Config()
        for col in OPTIONAL_MECH_COLUMNS:
            if col.endswith("_elem"):
                self.assertNotIn(col, data, col)
                continue
            self.assertIn(col, data, col)
            if col == "spell_kill_creatures":
                # w49-killgate F-id vector [8, N, S, 8]
                self.assertEqual((8, cfg.n_actors, cfg.spells, 8),
                                 data[col].shape, col)
                continue
            self.assertEqual((8, cfg.n_actors, cfg.spells), data[col].shape, col)
        # `dist` is emitted pairwise [B, N, N], symmetric with a zero diagonal.
        dist = data["dist"]
        self.assertEqual((8, cfg.n_actors, cfg.n_actors), dist.shape)
        np.testing.assert_allclose(dist, np.swapaxes(dist, 1, 2))
        idx = np.arange(cfg.n_actors)
        np.testing.assert_allclose(dist[:, idx, idx], 0.0)
        self.assertTrue(np.all((dist[:, idx, idx] == 0)))
        off = ~np.eye(cfg.n_actors, dtype=bool)[None]
        self.assertTrue(np.all((dist >= 1.0) & (dist <= 12.0) | ~off))
        # Every ELEM_COLUMNS entry accounted for: the three *_elem
        # vectors stay absent (pinned above), the rest are scalar
        # tables build_dataset emits with shape [B, N, S].
        for col in ELEM_COLUMNS:
            if col.endswith("_elem"):
                self.assertNotIn(col, data, col)
            else:
                self.assertIn(col, data, col)
                self.assertEqual((8, cfg.n_actors, cfg.spells), data[col].shape, col)


if __name__ == "__main__":
    unittest.main(verbosity=2)
