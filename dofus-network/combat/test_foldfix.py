"""Per-element regime power fold + restricted-kill pin gate (w49-foldfix).

The declared sheet (build_dataset.DEFAULT_REGIME: element1500 + power150)
folds exactly once on the generated-pack path: `folded_power_row` puts
power+element on the primary element's slot of a [B, N, 5] player power
row (1650 default = x17.5 env pricing), scalar power elsewhere (x2.5),
neutral reading the earth slot through the shipped env pickers. Spell
damage columns stay raw adapter dice EV -- no second fold in the damage
channel. Legacy scalar packs are untouched.

Heal verdict pinned here: BD folds heals nowhere (`_boosted` scales
damage only; `heals50` is carried-only with no consumer), so the only
heal movement is env's shipped rule -- heals read the fire slot, which
a fire-primary row folds. No heal fold is invented.

Pin gate: a direct creature/summoner-restricted 141 (`kill_enemy=0`
priced equivalent) pins neither as kill (already mask-gated) nor as
summon (w49-foldfix), so eniripsa 5471 no longer evicts the second
damage spell from the 4-slot boss kit.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from combat.encounter import build_dataset
from combat.encounter.backend import XP
from combat.encounter.env import Config

DN = Path(__file__).resolve().parent.parent
GG = DN / "data" / "game_graph"
GENERATOR = DN / "tools" / "generate_encounters.py"

CFG = Config(allies=1, enemies=1, spells=4, max_rounds=8, max_dist=12,
             casts_per_turn=4)


def board(power, spells, player_hp=100000.0, enemy_hp=100000.0,
          player_ap=12.0):
    """1v1 board; both rows carry `spells` [(dmg, heal, elem, ally, ap)]."""
    cfg = CFG

    def column(index, dtype=np.float32):
        arr = np.zeros((1, 2, len(spells)), dtype)
        for s, spell in enumerate(spells):
            arr[0, :, s] = spell[index]
        return XP.asarray(arr)

    if np.ndim(power) == 0:
        power_arr = XP.asarray([[float(power), 0.0]])
    else:
        power_arr = XP.asarray([[list(power), [0.0] * 5]], dtype=np.float32)
    spec = {
        "hp": XP.asarray([[player_hp, enemy_hp]]),
        "max_hp": XP.asarray([[player_hp, enemy_hp]]),
        "ap_max": XP.asarray([[player_ap, 6.0]]),
        "mp_max": XP.asarray([[6.0, 3.0]]),
        "power": power_arr,
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    tables = {
        "spell_ap": column(4),
        "spell_rmin": XP.full((1, 2, len(spells)), 1.0),
        "spell_rmax": XP.full((1, 2, len(spells)), 6.0),
        "spell_damage": column(0),
        "spell_heal": column(1),
        "spell_element": column(2, np.int32),
        "spell_ally": column(3, bool),
    }
    return spec, tables, cfg


def act(spell, target=1):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def cast_damage(power, spell):
    """Enemy hp lost when actor 0 casts `spell` slot once (fresh board).

    Player AP is exactly the 3-AP spell cost, so the step pays one cast.
    """
    from combat.encounter.env import initial_state, step
    spells = [(100.0, 0.0, 2, False, 3.0), (100.0, 0.0, 3, False, 3.0),
              (100.0, 0.0, 0, False, 3.0), (0.0, 100.0, 0, True, 3.0)]
    spec, tables, cfg = board(power, spells, player_ap=3.0)
    state = step(initial_state(spec, tables, cfg), act(spell),
                 tables, cfg)
    return 100000.0 - float(np.asarray(state["hp"])[0, 1])


class FoldedPowerRowTests(unittest.TestCase):
    def test_default_fire_primary_values(self):
        row = build_dataset.folded_power_row("default", 2)
        np.testing.assert_array_equal(
            row, [150.0, 150.0, 1650.0, 150.0, 150.0])

    def test_default_earth_primary_values(self):
        row = build_dataset.folded_power_row("default", 1)
        np.testing.assert_array_equal(
            row, [150.0, 1650.0, 150.0, 150.0, 150.0])

    def test_neutral_primary_folds_earth_slot(self):
        # Slot 0 is never read by env pricing (neutral -> earth), so a
        # neutral primary folds the earth slot, the STR channel.
        row = build_dataset.folded_power_row("default", 0)
        np.testing.assert_array_equal(
            row, [150.0, 1650.0, 150.0, 150.0, 150.0])

    def test_hybrid_subset_values(self):
        row = build_dataset.folded_power_row("default", {1, 3})
        np.testing.assert_array_equal(
            row, [150.0, 1650.0, 150.0, 1650.0, 150.0])

    def test_scaled_tier_values(self):
        regime = build_dataset._resolve_regime(
            {"power": 135.0, "element": 1350.0})
        row = build_dataset.folded_power_row(regime, 4)
        np.testing.assert_array_equal(
            row, [135.0, 135.0, 135.0, 135.0, 1485.0])

    def test_legacy_regime_refuses(self):
        with self.assertRaises(ValueError):
            build_dataset.folded_power_row(None, 2)

    def test_bad_primary_refuses(self):
        with self.assertRaises(ValueError):
            build_dataset.folded_power_row("default", 5)


@unittest.skipUnless(find_spec("jax"), "env stepping requires JAX")
class FoldEnvPricingTests(unittest.TestCase):
    def test_fire_primary_pricing_per_element(self):
        row = build_dataset.folded_power_row("default", 2)
        self.assertAlmostEqual(1750.0, cast_damage(row, 0))   # fire x17.5
        self.assertAlmostEqual(250.0, cast_damage(row, 1))    # water x2.5
        self.assertAlmostEqual(250.0, cast_damage(row, 2))    # neutral -> earth 150

    def test_earth_primary_neutral_shares_str_fold(self):
        row = build_dataset.folded_power_row("default", 1)
        self.assertAlmostEqual(1750.0, cast_damage(row, 2))   # neutral via earth
        self.assertAlmostEqual(250.0, cast_damage(row, 0))    # fire scalar

    def test_heal_reads_fire_slot(self):
        # Heal scales on the element stat, not %power (client heal rule):
        # folded fire row -> stat 1650-150=1500 (x16); earth row -> 0.
        from combat.encounter.env import (_heal_power,
                                          _power_row_elems, _power_row_pick)
        fire_row = XP.asarray([[list(build_dataset.folded_power_row("default", 2))]])
        self.assertEqual(1500.0, float(_heal_power(fire_row, 0)[0]))
        earth_row = XP.asarray([[list(build_dataset.folded_power_row("default", 1))]])
        self.assertEqual(0.0, float(_heal_power(earth_row, 0)[0]))
        # Effective neutral power through the shipped pickers.
        erow = XP.asarray([list(build_dataset.folded_power_row("default", 1))])
        self.assertEqual(
            1650.0,
            float(_power_row_pick(erow, XP.asarray([0], dtype=XP.int32))[0]))
        self.assertEqual(
            1650.0, float(_power_row_elems(erow)[0, 0]))
        frow = XP.asarray([list(build_dataset.folded_power_row("default", 2))])
        self.assertEqual(
            150.0,
            float(_power_row_pick(frow, XP.asarray([0], dtype=XP.int32))[0]))

    def test_scalar_board_unchanged_and_vec_all_scalar_identical(self):
        # Legacy scalar pin: scalar 150 prices every element x2.5.
        self.assertAlmostEqual(250.0, cast_damage(150.0, 0))
        self.assertAlmostEqual(250.0, cast_damage(150.0, 1))
        self.assertAlmostEqual(250.0, cast_damage(150.0, 2))
        # A [5] row of all-150 must play bit-identical to scalar 150 over
        # a scripted sequence (the vec pickers broadcast the scalar).
        from combat.encounter.env import initial_state, step
        spells = [(100.0, 0.0, 2, False, 3.0), (100.0, 0.0, 3, False, 3.0),
                  (100.0, 0.0, 0, False, 3.0), (0.0, 50.0, 0, True, 3.0)]

        def trajectory(power):
            spec, tables, cfg = board(power, spells, player_hp=500.0,
                                      enemy_hp=500.0)
            state = initial_state(spec, tables, cfg)
            for i, (spell, tgt) in enumerate(((0, 1), (4, 0), (2, 1),
                                              (3, 0), (1, 1))):
                state = step(state, act(spell, tgt), tables, cfg)
            return np.asarray(state["hp"]).copy()

        np.testing.assert_array_equal(trajectory(150.0),
                                      trajectory([150.0] * 5))

    def test_observe_power_feats_anchor_slot0(self):
        from combat.encounter.env import initial_state, observe
        row = build_dataset.folded_power_row("default", 2)
        spells = [(100.0, 0.0, 2, False, 3.0), (100.0, 0.0, 3, False, 3.0),
                  (100.0, 0.0, 0, False, 3.0), (0.0, 50.0, 0, True, 3.0)]
        spec, tables, cfg = board(row, spells)
        obs, _glob, _mask = observe(initial_state(spec, tables, cfg),
                                    tables, cfg)
        obs = np.asarray(obs)
        # Scalar board: 13 + 4*9 = 49-wide actor+spell tokens (no mech).
        self.assertEqual(53, obs.shape[-1])
        # Power feats sit at offset 7, clipped /200: slot0 anchors the
        # legacy scalar (150 -> 0.75), primary saturates, off = 0.75.
        np.testing.assert_allclose(obs[0, 0, 7:12],
                                   [0.75, 0.75, 1.0, 0.75, 0.75])


def _flat_board(power, spell, heals=50.0, fixed=150.0):
    """1v1 board carrying regime flat keys; player AP3 = one cast."""
    spec, tables, cfg = board(power, [spell] + [(0.0, 0.0, 0, False, 0.0)] * 3,
                              player_hp=100000.0, enemy_hp=100000.0,
                              player_ap=3.0)
    spec["heals"] = XP.asarray([[heals, 0.0]], dtype=XP.float32)
    spec["fixed_damage"] = XP.asarray([[fixed, 0.0]], dtype=XP.float32)
    return spec, tables, cfg


@unittest.skipUnless(find_spec("jax"), "env stepping requires JAX")
class FlatAndHealWiringTests(unittest.TestCase):
    def test_fixed_flat_scalar_pre_resist(self):
        from combat.encounter.env import initial_state, step
        # Scalar 150: floor((100*2.5 + 150) * (100-0)/100) = 400.
        spec, tables, cfg = _flat_board(150.0, (100.0, 0.0, 2, False, 3.0))
        state = step(initial_state(spec, tables, cfg), act(0), tables, cfg)
        self.assertAlmostEqual(
            400.0, 100000.0 - float(np.asarray(state["hp"])[0, 1]))

    def test_fixed_flat_vec_mono(self):
        from combat.encounter.env import initial_state, step
        # Folded fire: floor((100*17.5 + 150)) = 1900 (res 0).
        row = build_dataset.folded_power_row("default", {2})
        spec, tables, cfg = _flat_board(row, (100.0, 0.0, 2, False, 3.0))
        state = step(initial_state(spec, tables, cfg), act(0), tables, cfg)
        self.assertAlmostEqual(
            1900.0, 100000.0 - float(np.asarray(state["hp"])[0, 1]))

    def test_heal_4951_case(self):
        from combat.encounter.env import initial_state, step
        # Eniripsa 4951 dice 12, fire sampled: floor(12*16)+50 = 242.
        row = build_dataset.folded_power_row("default", {2})
        spec, tables, cfg = _flat_board(row, (0.0, 12.0, 0, True, 3.0))
        spec["hp"] = XP.asarray([[500.0, 100000.0]])
        state = step(initial_state(spec, tables, cfg), act(0, target=0),
                     tables, cfg)
        self.assertAlmostEqual(
            242.0, float(np.asarray(state["hp"])[0, 0]) - 500.0)

    def test_heal_no_fire_sample_flat_only(self):
        from combat.encounter.env import initial_state, step
        # Water sampled: fire stat 0 -> floor(12*1)+50 = 62.
        row = build_dataset.folded_power_row("default", {3})
        spec, tables, cfg = _flat_board(row, (0.0, 12.0, 0, True, 3.0))
        spec["hp"] = XP.asarray([[500.0, 100000.0]])
        state = step(initial_state(spec, tables, cfg), act(0, target=0),
                     tables, cfg)
        self.assertAlmostEqual(
            62.0, float(np.asarray(state["hp"])[0, 0]) - 500.0)


class PinGateUnitTests(unittest.TestCase):
    """Synthetic level rows: restricted-kill summons pin neither as kill
    nor as summon; enemy-permit and pure summons still pin."""

    @classmethod
    def setUpClass(cls):
        from combat.encounter.live_adapter import FightAdapter
        cls.adapter = FightAdapter(Config(), mech_tables=True)
        taken = {lv.get("spell_id") for lv in cls.adapter.levels.values()}
        cls._next_level = 991000001
        while cls._next_level in cls.adapter.levels:
            cls._next_level += 1
        cls._next_spell = 424300
        while cls._next_spell in taken:
            cls._next_spell += 1

    def _insert(self, effects):
        lid = self._next_level
        self._next_level += 1
        sid = self._next_spell
        self._next_spell += 1
        self.adapter.levels[lid] = {
            "level_id": lid, "spell_id": sid, "min_player_level": 0,
            "ap_cost": 3, "min_range": 1, "range": 3, "effects": effects}
        return {"spell_level_id": lid, "id": sid}

    def _summon(self, mask, extra=()):
        effs = [{"effect_id": 181, "dice_num": 999, "dice_side": 1,
                 "value": 0, "duration": -1, "delay": 0,
                 "target_mask": "a,A", "zone": "P"}]
        if mask is not None:
            effs.append({"effect_id": 141, "dice_num": 0, "dice_side": 0,
                         "value": 0, "duration": 0, "delay": 0,
                         "target_mask": mask, "zone": "P"})
        effs.extend(extra)
        return self._insert(effs)

    def test_restricted_kill_summon_pins_nothing(self):
        row = self._summon("a,P,F4230")
        self.assertEqual([], self.adapter.player_kit_pins([row]))

    def test_enemy_permit_kill_summon_still_pins(self):
        row = self._summon("A")
        self.assertIn(row["id"], self.adapter.player_kit_pins([row]))

    def test_pure_summon_still_pins(self):
        row = self._summon(None)
        self.assertIn(row["id"], self.adapter.player_kit_pins([row]))


class ShippedEniKitPinTests(unittest.TestCase):
    """Exact eniripsa boss-level kit before/after the gate (GE kit shape:
    breed book at level + harvested weapon row appended)."""

    @classmethod
    def setUpClass(cls):
        if not (GG / "spells.jsonl").is_file():
            raise unittest.SkipTest("game graph not present")
        from combat.encounter.live_adapter import FightAdapter
        cls.adapter = FightAdapter(Config(), mech_tables=True)
        breeds = [json.loads(l) for l in
                  (GG / "breeds.jsonl").read_text().splitlines() if l.strip()]
        cls.breed = next(b for b in breeds
                         if "eniripsa" in str(b.get("name") or "").lower())
        cls.breeds = breeds
        cls.by_spell = {}
        for line in (GG / "spells.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            sp = json.loads(line)
            cls.by_spell[sp["spell_id"]] = sp
        first = json.loads(sorted((GG / "live_fights").glob("fight_*.json"))[0].read_text())
        cls.weapon = next((dict(s) for s in first.get("spells") or []
                           if s.get("is_weapon") or s.get("id") == 0), None)

    def _kit_rows(self, level, breed=None):
        breed = breed or self.breed
        rows = []
        for sid in breed.get("spells") or []:
            sp = self.by_spell.get(sid)
            if not sp or not sp.get("levels"):
                continue
            elig = [lv for lv in sp["levels"]
                    if (lv.get("min_player_level") or 0) <= level]
            lv = (max(elig, key=lambda x: x.get("min_player_level") or 0)
                  if elig else sp["levels"][0])
            rows.append({"id": sid, "level": 1,
                         "spell_level_id": lv["level_id"],
                         "ap_cost": lv.get("ap_cost"),
                         "min_range": lv.get("min_range"),
                         "range": lv.get("range")})
        if self.weapon is not None and all(r["id"] != 0 for r in rows):
            rows.append(dict(self.weapon))
        return rows

    def test_eni_boss_pins_gate_5471_out(self):
        from combat.encounter.live_adapter import (_expanded_level_row,
                                                   _level_resolver_for,
                                                   _rank_damage,
                                                   spell_row_from_level)
        rows = self._kit_rows(150)
        pins = self.adapter.player_kit_pins(rows)
        # Before the gate: [4951 heal, 5471 summon, 0 weapon].
        self.assertEqual([4951, 0], pins)
        self.assertNotIn(5471, pins)
        # Final 4-slot kit under apply_pins semantics.
        resolver = _level_resolver_for(self.adapter.levels)
        ranked = []
        for sp in rows:
            lv = self.adapter.levels.get(sp.get("spell_level_id"))
            if lv:
                r = spell_row_from_level(_expanded_level_row(lv, resolver), None)
                ranked.append((r["spell_id"], _rank_damage(r)))
        by_id = dict(ranked)
        rest = sorted((s for s in by_id if s not in pins),
                      key=lambda s: -by_id[s])
        self.assertEqual([4951, 0, 5797, 5465], (pins + rest)[:4])

    def test_fog_damage_floor_retains_book_damage(self):
        # Foggernaut pre-floor kit was heal+weapon+summon-gated+buff with
        # the weapon as its only damage column; the floor keeps 3218
        # (the 123-EV multi-element line) plus a second damage spell.
        from combat.encounter.live_adapter import (_expanded_level_row,
                                                   _level_resolver_for,
                                                   _rank_damage,
                                                   spell_row_from_level)
        breed = next(b for b in self.breeds
                     if "foggernaut" in str(b.get("name") or "").lower())
        rows = self._kit_rows(150, breed)
        pins = self.adapter.player_kit_pins(rows)
        self.assertNotIn(3212, pins)
        resolver = _level_resolver_for(self.adapter.levels)
        ranked = []
        for sp in rows:
            lv = self.adapter.levels.get(sp.get("spell_level_id"))
            if lv:
                r = spell_row_from_level(_expanded_level_row(lv, resolver), None)
                ranked.append((r["spell_id"], _rank_damage(r)))
        by_id = dict(ranked)
        rest = sorted((s for s in by_id if s not in pins),
                      key=lambda s: -by_id[s])
        kit = (pins + rest)[:4]
        self.assertIn(3218, kit)
        non_weapon_dmg = [s for s in kit if s != 0 and by_id.get(s, 0) > 0]
        self.assertGreaterEqual(len(non_weapon_dmg), 2)

    def test_fog_3212_and_sram_double74(self):
        # Foggernaut 3212 (a,F3287) is gated the same way; Sram's Double
        # (180 + delayed rider 141) keeps its summon pin.
        from combat.encounter.live_adapter import _expanded_level_row
        resolver = None
        for sid, want in ((3212, False), (74, True)):
            cands = [lv for lv in self.adapter.levels.values()
                     if lv.get("spell_id") == sid]
            self.assertTrue(cands, f"spell {sid} not in graph")
            lv = max(cands, key=lambda x: x.get("min_player_level") or 0)
            pins = self.adapter.player_kit_pins(
                [{"spell_level_id": lv["level_id"], "id": sid}])
            self.assertEqual(want, sid in pins, f"spell {sid} pins={pins}")


def _load_generator():
    spec = importlib.util.spec_from_file_location("w49_foldfix_gen", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GeneratorFoldPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (GG / "spawn_pools.jsonl").is_file() or not (GG / "live_fights").is_dir():
            raise unittest.SkipTest("game-graph data not present")
        cls.tmp = tempfile.TemporaryDirectory(prefix="w49_foldfix_")
        tmp = Path(cls.tmp.name)

        def gen(name, *extra):
            out = tmp / name
            subprocess.run([sys.executable, str(GENERATOR), "--samples", "4",
                            "--seed", "11", "--class-name", "Sadida",
                            "--out", str(out), *extra],
                           cwd=str(DN), check=True, capture_output=True, text=True)
            with np.load(out) as data:
                return {k: data[k] for k in data.files}

        cls.folded = gen("folded.npz", "--stats-preset", "default")
        cls.legacy = gen("legacy.npz")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_regime_pack_carries_folded_vec_power(self):
        pack = self.folded
        # Sadida trio = earth/fire/water: per-board sampled subset folds
        # 1650 on sampled slots, 150 elsewhere; air (outside the trio)
        # never folds. No provenance key on sampled packs.
        self.assertEqual(3, pack["power"].ndim)
        rows = pack["power"][:, 0, :]
        self.assertTrue(bool(np.isin(rows, [150.0, 1650.0]).all()))
        self.assertTrue(bool((rows[:, 4] == 150.0).all()))
        self.assertTrue(bool((rows[:, 1:4] == 1650.0).any(axis=1).all()))
        # Neutral slot0 anchors the scalar (pricing reads earth slot).
        self.assertTrue(bool((rows[:, 0] == 150.0).all()))
        self.assertNotIn("power_fold_element", pack)
        # Carried sheet evidence unchanged alongside the fold.
        np.testing.assert_array_equal(pack["element"][:, 0], 1500.0)
        # Enemies broadcast their scalar (10 occupied / 0 padding).
        occupied = pack["monster_id"][:, 1:] != 0
        np.testing.assert_allclose(pack["power"][:, 1:, :][occupied], 10.0)
        np.testing.assert_allclose(pack["power"][:, 1:, :][~occupied], 0.0)
        # Damage columns stay raw (no second fold in the damage channel):
        # a folded pack's spell_damage equals the legacy pack's player
        # rows spell-for-spell where kits coincide is NOT asserted (RNG
        # streams differ by preset writes); instead pin bounds: no
        # player damage value reaches the x16-boosted BD scale.
        self.assertLess(float(pack["spell_damage"][:, 0, :].max()), 1000.0)

    def test_legacy_pack_stays_scalar_without_provenance(self):
        pack = self.legacy
        self.assertEqual(2, pack["power"].ndim)
        self.assertNotIn("power_fold_element", pack)
        self.assertNotIn("element", pack)

    def test_fold_helper_via_generator_module(self):
        gen = _load_generator()
        spec = {"power": np.array([[150.0, 10.0]], dtype=np.float32)}
        gen._apply_regime_fold(spec, gen.DEFAULT_REGIME, 2)
        self.assertEqual(3, spec["power"].ndim)
        np.testing.assert_array_equal(
            spec["power"][0, 0], [150.0, 150.0, 1650.0, 150.0, 150.0])
        np.testing.assert_array_equal(spec["power"][0, 1], [10.0] * 5)


if __name__ == "__main__":
    unittest.main()
