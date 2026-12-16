"""w42 default-stat regime: legacy bit-identity + the declared sheet.

Pins, in order:
* legacy `build(8, 5)` is bit-identical to the pre-w42 capture (SHA256
  over every array's key/dtype/shape/bytes, captured before any w42
  edit; the legacy key set carries no regime fields);
* `DEFAULT_REGIME` is the user-declared sheet verbatim and
  `player_stats(level)` legacy output is unchanged, while
  `player_stats(level, regime="default")` returns it exactly;
* the regime primary fold is the fixed element1500 (no level draw);
* a regime build writes the player sheet (hp4500/AP12/MP6/power150/
  res35 fixed) and every carried field, and enemy slots keep their
  grade's real wisdom/pa_dodge/pm_dodge (never regime values);
* tools/generate_encounters: ladder order default->max->high->mid->
  low->real, slow-descent tiers are DEFAULT_REGIME x factor (max
  x0.90 / high x0.75 / mid x0.60 / low x0.45, round-half-up) with only
  `real` keeping its harvested tuple, `default` resolves through
  the (power, res, hp_mult) tier channel to (150, 35, 4500/base_hp)
  and writes the declared sheet + carried keys onto a spec.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter import build_dataset  # noqa: E402

GENERATOR = DN / "tools" / "generate_encounters.py"

# Canonical probe: same construction as the pre-edit capture snippet.
# w49-hashfix (hashtriage-verified): 57/57 keys unchanged -- all pre-existing
# golden keys bit-identical w42->main (incl. _classes, stats, monster_ids,
# pricing); only diff is 29 purely additive spell_* emission keys (buff_*,
# carry, cast_in_*, range_*, swap, teleport_*, test_los, throw, zone_*)
# introduced pre-e663 by waves 7722f2f/a05a88e/54f35e8/0ff26f8/0d814a2/
# b5b3f76. e663==main hash verified by hashtriage (80d930b0... bit-for-bit);
# kitpins/slow-descent causation refuted (legacy build has no spell_ids key).
# w49-summonretain re-baseline: 119bf92 (effect-776 erosion tables in pack
# builders) is the only post-hashfix commit touching build_dataset.py and
# registered the additive spell_erosion_pct/spell_erosion_duration keys;
# A/B verified by stash this wave -- base main and this diff hash
# bit-identical (93a11332...), i.e. the summon-retention diff leaves the
# legacy (regime=None) build byte-identical while the pin was stale.
# w49-gereg re-baseline (integration w49sumfix1, main@d9a95dc): gereg
# registered the additive spell_buff_duration key (WAVE2_PHYSICS_KEYS
# buff_duration) in build_dataset.build; main alone hashes 3192cb69...
# and the summonfix diff leaves that legacy build byte-identical
# (combined staging hashes the same 3192cb69...), i.e. the pin was stale.
# w49-indirect re-baseline (main@d5f1ac2): registered the additive
# spell_eroded_pct/spell_eroded_elem/spell_splash_pct keys in
# build_dataset.build (1092-1096 eroded-HP damage + 2850/2851 shield
# splash, written like the erosion keys). A/B verified this wave:
# dropping the three new keys from the legacy build hashes
# 3192cb69... bit-for-bit (the previous pin), and all three keys are
# all-zero float32 [8,5,4] in the legacy build, i.e. the diff leaves
# every pre-existing array byte-identical while the pin was stale.
# w49-killgate re-baseline (stacked w49-indirect): registered the additive
# spell_kill_creatures/spell_kill_enemy/spell_kill_summoner keys in
# build_dataset.build (effect-141 target-mask gate columns, written from
# each row's kill_creatures/kill_enemy/kill_summoner in both loops).
# A/B verified this wave: dropping the three new keys from the legacy
# build hashes 034c6811... bit-for-bit (the previous pin), and all three
# keys are all-zero in the legacy build (creatures [8,5,4,8] f32, scalars
# [8,5,4] f32; the legacy fixture carries no priced enemy kill row), i.e.
# the diff leaves every pre-existing array byte-identical while the pin
# was stale. (Touch-priced enemy kits DO change under the same wave --
# mechanic_columns now prices summon-replace 141s at kill=0 -- but the
# legacy regime=None/no-touch build prices none of them.)
# w49-killgate integration re-baseline (main moved 2829628->87dc50e
# during flock queue: invisimpl+zoneshape landed): zoneshape registered
# the additive all-zero spell_zone_shape key in the legacy build, so
# current main alone hashes 77136afc... (main's 3192cb69 pin is stale
# there; minus spell_zone_shape it hashes 3192cb69... bit-for-bit).
# A/B on the merged tree: dropping spell_kill_* hashes 8121c180...,
# dropping also spell_eroded_*/spell_splash_pct hashes 77136afc...
# (current main actual), and dropping also spell_zone_shape hashes
# 3192cb69... (the previous pin) -- every pre-existing array stays
# byte-identical, all added keys are all-zero in the legacy build.
# w49-killgate integration final re-baseline (main moved on again
# during the flock queue: parryfix + w49indirect + w49confix landed,
# main@06c79af): parry registered additive all-zero spell_parry_ap/
# mp/duration/trigger_mask keys, so current main alone hashes
# c83f6cdc... (its 034c6811 pin is stale there). A/B on the final
# merged tree: dropping spell_kill_* hashes c83f6cdc... (current main
# actual, bit-for-bit), dropping also spell_eroded_*/spell_splash_pct
# hashes 41543974..., and dropping also spell_parry_*/spell_zone_shape
# hashes 3192cb69... (the pre-parry/zoneshape pin) -- every
# pre-existing array byte-identical, all added keys all-zero legacy.
# w51-multbd integration re-baseline (merging backup/w50
# agent_w49-multbd@9003a9a onto main@aa84602): registered the additive
# spell_mult_dealt/spell_mult_received [8,5,4,5] vectors +
# spell_mult_dealt_duration/spell_mult_received_duration [8,5,4]
# scalars in build_dataset.build (2800-family damage multipliers,
# written like the buff_resist vectors / wave2 scalars). A/B on the
# merged tree: dropping the four spell_mult_* keys from the legacy
# build hashes e01bb0ac... bit-for-bit (the current main pin/actual),
# and all four keys are all-zero float32 in the legacy build, i.e.
# every pre-existing array stays byte-identical.
# w51-invisbuilder integration re-baseline (merging backup/w50
# agent_w49-invisbuilder@90afbd2 onto main@32043c49fb29edcbfa12816b4a4890db46e65b2c):
# registered the additive spell_invis_duration [8,5,4] key in
# build_dataset.build (WAVE2_PHYSICS_KEYS invis_duration, effect 150).
# A/B on the merged tree: dropping spell_invis_duration from the legacy
# build hashes 109e0fe5588cbeefaa445526ca18d8638a45889870a7cb45f657cafef8f5a196
# bit-for-bit (the current main pin/actual), and the new key is all-zero
# float32 in the legacy build, i.e. every pre-existing array stays
# byte-identical.
# w51-bestelem integration (merging backup/w50 agent_w49-bestelembd
# @5398f4d onto main@6f5832a25a648c99f7fa91691ab95cf77e4506da): the four
# spell_best_damage/spell_heal_* keys register in build_dataset.build
# ONLY under mech_tables=True, so the legacy build carries none and
# this pin is UNCHANGED. A/B on the merged tree: mech pack minus the
# four keys hashes 63d53a2c... bit-for-bit (file _legacy_hash method).
# w51-emitcomplete: the five spell_punishment_*/spell_charge_* trigger
# keys register in build_dataset.build ONLY under mech_tables=True
# (same gate), so the legacy build carries none and this pin is again
# UNCHANGED. A/B: mech pack minus the nine mech-gated keys hashes
# 63d53a2c... bit-for-bit (file _legacy_hash method).
# w52 integration re-baseline (w52-fix-bd client level pick): the
# stored-order `_client_level_pick` (last-of-tie, replacing the old
# first-tie `max`) reprices legacy spell rows, so `build(8, 5)` no
# longer hashes 63d53a2c.... Derived on the merged tree: legacy
# build hashes bb722cc5... and mech pack minus the nine mech-gated
# keys hashes bb722cc5... bit-for-bit (file _legacy_hash method).
LEGACY_SHA256 = "bb722cc5551dd4264fa095c7319a41ae65b22952d5080923afd7c81e3165da72"

EXPECTED_REGIME = {
    "ap_max": 12.0,
    "mp_max": 6.0,
    "range_bonus": 6.0,
    "max_summons": 6.0,
    "res": 35.0,
    "element": 1500.0,
    "power": 150.0,
    "ap_parry": 30.0,
    "mp_parry": 30.0,
    "ap_reduction": 30.0,
    "mp_reduction": 30.0,
    "wisdom": 150.0,
    "crit_chance": 50.0,
    "crit_damage": 100.0,
    "hp": 4500.0,
    "fixed_damage": 150.0,
    "collision": 50.0,
    "heals": 50.0,
    "lock": 50.0,
    "dodge": 50.0,
    "pa_dodge": 50.0,
    "pm_dodge": 50.0,
}


def _legacy_hash(data) -> str:
    h = hashlib.sha256()
    for k in sorted(data):
        a = data[k]
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class _StubTouch:
    """One-species fake Touch source (the emission40 stub pattern) whose
    single grade ships real wisdom/pa_dodge/pm_dodge, so the enemy-side
    carry can be pinned without the fetched client tables."""

    def monster_rows(self):
        return [{"id": 7, "name_en": "Stub", "is_boss": False,
                 "spells": [1], "grades": [
                     {"grade": 1, "level": 10, "life_points": 100,
                      "action_points": 6, "movement_points": 3,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 0, "air_res": 0, "fixed_res": 0,
                      "wisdom": 33, "pa_dodge": 7, "pm_dodge": 9}]}]

    def kit(self, monster_id, slots, grade=1):
        return [{"ap": 3.0, "rmin": 1.0, "rmax": 1.0, "damage": 10.0,
                 "heal": 0.0, "element": 0, "ally": False}
                for _ in range(slots)]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class LegacyBitIdenticalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_dataset.build(8, 5)

    def test_legacy_hash_unchanged(self):
        self.assertEqual(_legacy_hash(self.data), LEGACY_SHA256)

    def test_explicit_boss_shuffle_off_matches_legacy_hash(self):
        self.assertEqual(
            _legacy_hash(build_dataset.build(8, 5, boss_shuffle=False)),
            LEGACY_SHA256)

    def test_legacy_carries_no_regime_fields(self):
        for key in build_dataset.CARRIED_SPEC_KEYS:
            self.assertNotIn(key, self.data)
        self.assertNotIn("element", self.data)
        # w49-tackleemit: legacy packs stamp no lock/dodge, so no tackle
        # pair either -- env's tackle presence gate stays OFF there.
        self.assertNotIn("tackle_block", self.data)
        self.assertNotIn("tackle_evade", self.data)

    def test_legacy_carries_no_bestelem_heal_tables(self):
        # w49-bestelembd: the four best/routed-heal tables register
        # only under `build(..., mech_tables=True)`; the legacy build
        # carries none of them (absence pin -- additive-only A/B proof
        # lives in test_bestelemheal.BdEmissionTests).
        for key in ("spell_best_damage", "spell_heal_elem",
                    "spell_heal_pct", "spell_heal_bonus"):
            self.assertNotIn(key, self.data)


class RegimeUnitTests(unittest.TestCase):
    def test_default_regime_exact(self):
        self.assertEqual(build_dataset.DEFAULT_REGIME, EXPECTED_REGIME)
        # No push-damage stat exists to remove; collision is carried.
        self.assertNotIn("push_damage", build_dataset.DEFAULT_REGIME)
        self.assertEqual(build_dataset.DEFAULT_REGIME["collision"], 50.0)

    def test_player_stats_legacy_unchanged(self):
        self.assertEqual(build_dataset.player_stats(20), {
            "hp": 300.0, "ap_max": 8.0, "mp_max": 4.0,
            "power": 30.0, "level": 20.0,
        })

    def test_player_stats_regime_exact(self):
        got = build_dataset.player_stats(20, regime="default")
        self.assertEqual(got["hp"], 4500.0)
        self.assertEqual(got["ap_max"], 12.0)
        self.assertEqual(got["mp_max"], 6.0)
        self.assertEqual(got["power"], 150.0)
        self.assertEqual(got["res"], 35.0)
        self.assertEqual(got["element"], 1500.0)
        self.assertEqual(got["level"], 20.0)
        for key in build_dataset.CARRIED_SPEC_KEYS:
            self.assertEqual(got[key], EXPECTED_REGIME[key], key)

    def test_pick_loadout_regime_primary_fold_fixed(self):
        rows = [
            {"id": 1, "ap": 3.0, "rmin": 0.0, "rmax": 3.0, "damage": 100.0,
             "heal": 0.0, "element": 1, "ally": False},
            {"id": 2, "ap": 3.0, "rmin": 0.0, "rmax": 3.0, "damage": 50.0,
             "heal": 0.0, "element": 1, "ally": False},
        ]
        picked = build_dataset.pick_loadout(
            rows, slots=2, rng=np.random.default_rng(0), level=10,
            regime="default")
        # w49-foldfix contract unification: regime damage stays RAW dice
        # and the element1500 fold rides the per-element power channel
        # (tagged `_elem_stat` here; `_fill_ally` folds it via
        # `folded_power_row`) -- the pre-unification x16 scalar bake
        # composed a second x2.5 in env (x40 double-composition).
        self.assertEqual([r["damage"] for r in picked], [100.0, 50.0])
        self.assertEqual([r["_elem_stat"] for r in picked], [1500.0, 1500.0])


class RegimeBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_dataset.build(2, 5, touch=_StubTouch(),
                                       regime="default")

    def test_player_sheet_exact(self):
        d = self.data
        np.testing.assert_array_equal(d["hp"][:, 0], [4500.0, 4500.0])
        np.testing.assert_array_equal(d["max_hp"][:, 0], [4500.0, 4500.0])
        np.testing.assert_array_equal(d["ap_max"][:, 0], [12.0, 12.0])
        np.testing.assert_array_equal(d["mp_max"][:, 0], [6.0, 6.0])
        # w49-foldfix: regime power is the per-element folded row [B,N,5]
        # (scalar 150 anchor at slot 0, 1650 on sampled slots, 150 else);
        # enemy slots broadcast their scalar 10 (0 on padding).
        self.assertEqual((2, 5, 5), d["power"].shape)
        rows = d["power"][:, 0, :]
        self.assertTrue(bool(np.isin(rows, [150.0, 1650.0]).all()))
        self.assertTrue(bool((rows[:, 0] == 150.0).all()))
        self.assertTrue(bool((rows[:, 1:] == 1650.0).any(axis=1).all()))
        alive = d["alive"][:, 1:]
        np.testing.assert_allclose(d["power"][:, 1:, :][alive], 10.0)
        np.testing.assert_allclose(d["power"][:, 1:, :][~alive], 0.0)
        np.testing.assert_array_equal(
            d["res"][:, 0], np.full((2, 5), 35.0, dtype=np.float32))

    def test_carried_fields_present_on_player(self):
        for key in build_dataset.CARRIED_SPEC_KEYS:
            self.assertIn(key, self.data)
            np.testing.assert_array_equal(
                self.data[key][:, 0],
                np.full(2, EXPECTED_REGIME[key], dtype=np.float32),
                err_msg=key)

    def test_enemy_grade_fields_survive_not_regime(self):
        d = self.data
        # Slot 1 is an enemy on every board (group >= 1): it keeps the
        # stub grade's real fields, never the player regime values.
        np.testing.assert_array_equal(d["wisdom"][:, 1], [33.0, 33.0])
        np.testing.assert_array_equal(d["pa_dodge"][:, 1], [7.0, 7.0])
        np.testing.assert_array_equal(d["pm_dodge"][:, 1], [9.0, 9.0])
        # Player-only carried fields stay 0.0 on the enemy side.
        np.testing.assert_array_equal(d["ap_parry"][:, 1], [0.0, 0.0])
        np.testing.assert_array_equal(d["max_summons"][:, 1], [0.0, 0.0])
        np.testing.assert_array_equal(d["crit_chance"][:, 1], [0.0, 0.0])

    def test_tackle_keys_derive_from_spec_lock_dodge(self):
        # w49-tackleemit: env presence-gates tackle on both [B, N] float32
        # spec keys; a regime pack derives them verbatim from the carried
        # lock/dodge -- player declared 50/50, enemy slots keep their
        # unwritten carried 0.0 (no grade derivation invented here).
        d = self.data
        for key, src in (("tackle_block", "lock"), ("tackle_evade", "dodge")):
            self.assertIn(key, d)
            self.assertEqual(np.float32, d[key].dtype)
            self.assertEqual((2, 5), d[key].shape)
            np.testing.assert_array_equal(d[key], d[src])
        np.testing.assert_array_equal(d["tackle_block"][:, 0], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 0], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [0.0, 0.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [0.0, 0.0])


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "w42_generate_encounters", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GeneratePresetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = _load_generator()

    def test_ladder_order(self):
        self.assertEqual(self.gen.STATS_PRESET_LADDER,
                         ("default", "max", "high", "mid", "low", "real"))

    def test_slow_descent_tiers(self):
        # Slow-descent (tools/generate_encounters.py SLOW_DESCENT_FACTORS
        # + _scaled_regime / stats_preset_tier): each reduced tier is
        # DEFAULT_REGIME x factor, round-half-up -- max x0.90 of
        # power150/res35 -> (135, 32), high x0.75 -> (113, 26),
        # mid x0.60 -> (90, 21), low x0.45 -> (68, 16); with no base_hp
        # the tier channel's hp_mult is 1.0. Only `real` keeps its
        # harvested tuple (20, 0.0, 1.0).
        self.assertEqual(self.gen.stats_preset_tier("max"), (135.0, 32.0, 1.0))
        self.assertEqual(self.gen.stats_preset_tier("high"), (113.0, 26.0, 1.0))
        self.assertEqual(self.gen.stats_preset_tier("mid"), (90.0, 21.0, 1.0))
        self.assertEqual(self.gen.stats_preset_tier("low"), (68.0, 16.0, 1.0))
        self.assertEqual(self.gen.stats_preset_tier("real"), (20, 0.0, 1.0))

    def test_default_tier_resolves_to_spec(self):
        self.assertEqual(self.gen.stats_preset_tier("default", 300.0),
                         (150.0, 35.0, 15.0))
        self.assertEqual(self.gen.DEFAULT_REGIME,
                         build_dataset.DEFAULT_REGIME)
        self.assertEqual(self.gen.DEFAULT_REGIME_SPEC_KEYS,
                         build_dataset.CARRIED_SPEC_KEYS + ("element",))

    def test_write_default_regime_on_spec(self):
        spec = {
            "hp": np.zeros((1, 3), dtype=np.float32),
            "max_hp": np.zeros((1, 3), dtype=np.float32),
            "ap_max": np.full((1, 3), 6.0, dtype=np.float32),
            "mp_max": np.full((1, 3), 3.0, dtype=np.float32),
            "power": np.zeros((1, 3), dtype=np.float32),
            "res": np.zeros((1, 3, 5), dtype=np.float32),
        }
        self.gen._write_default_regime(spec)
        self.assertEqual(float(spec["hp"][0, 0]), 4500.0)
        self.assertEqual(float(spec["max_hp"][0, 0]), 4500.0)
        self.assertEqual(float(spec["ap_max"][0, 0]), 12.0)
        self.assertEqual(float(spec["mp_max"][0, 0]), 6.0)
        np.testing.assert_array_equal(
            spec["res"][0, 0], np.full(5, 35.0, dtype=np.float32))
        for key in self.gen.DEFAULT_REGIME_SPEC_KEYS:
            self.assertEqual(float(spec[key][0, 0]),
                             EXPECTED_REGIME[key], key)
            self.assertEqual(float(spec[key][0, 1]), 0.0, key)

    def test_write_default_regime_stamps_tackle_from_lock_dodge(self):
        # w49-tackleemit: the tackle pair copies the stamped spec
        # lock/dodge -- player regime row verbatim, slow-descent scaling
        # included (max x0.90 of 50 = 45); other slots keep the adapter's
        # lock/dodge (absent on a bare spec, so 0.0).
        for preset, want in (("default", 50.0), ("max", 45.0)):
            spec = {
                "hp": np.zeros((1, 3), dtype=np.float32),
                "max_hp": np.zeros((1, 3), dtype=np.float32),
                "ap_max": np.full((1, 3), 6.0, dtype=np.float32),
                "mp_max": np.full((1, 3), 3.0, dtype=np.float32),
                "power": np.zeros((1, 3), dtype=np.float32),
                "res": np.zeros((1, 3, 5), dtype=np.float32),
            }
            self.gen._write_default_regime(
                spec, self.gen.regime_for_stats_preset(preset))
            self.assertEqual(spec["tackle_block"].dtype, np.float32)
            self.assertEqual(spec["tackle_block"].shape, (1, 3))
            np.testing.assert_array_equal(
                spec["tackle_block"][0], [want, 0.0, 0.0], err_msg=preset)
            np.testing.assert_array_equal(
                spec["tackle_evade"][0], [want, 0.0, 0.0], err_msg=preset)
            np.testing.assert_array_equal(spec["tackle_block"], spec["lock"])
            np.testing.assert_array_equal(spec["tackle_evade"], spec["dodge"])


class _BossStubTouch(_StubTouch):
    """Two-species stub: id 7 trash, id 9 boss, both at grade level 10."""

    def monster_rows(self):
        grade = {"grade": 1, "level": 10, "life_points": 100,
                 "action_points": 6, "movement_points": 3,
                 "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                 "water_res": 0, "air_res": 0, "fixed_res": 0,
                 "wisdom": 33, "pa_dodge": 7, "pm_dodge": 9}
        return [{"id": 7, "name_en": "Stub", "is_boss": False,
                 "spells": [1], "grades": [dict(grade)]},
                {"id": 9, "name_en": "StubBoss", "is_boss": True,
                 "spells": [1], "grades": [dict(grade)]}]


def _boss_slots(data):
    slots = []
    for row in data["boss"]:
        hits = np.flatnonzero(row)
        slots.append(int(hits[0]) if hits.size else -1)
    return slots


class BossShuffleTests(unittest.TestCase):
    def _build(self, seed, boss_shuffle):
        return build_dataset.build(
            32, seed, level_min=10, level_max=10, boss_prob=1.0,
            touch=_BossStubTouch(), boss_shuffle=boss_shuffle)

    def test_build_default_is_shuffle_off(self):
        import inspect
        param = inspect.signature(build_dataset.build).parameters[
            "boss_shuffle"]
        self.assertIs(param.default, False)

    def test_shuffle_off_boss_always_first_enemy_slot(self):
        data = self._build(3, boss_shuffle=False)
        self.assertEqual(_boss_slots(data), [1] * 32)
        np.testing.assert_array_equal(
            data["monster_id"][np.arange(32), 1], np.full(32, 9))

    def test_shuffle_on_every_enemy_slot_occurs_and_flag_follows(self):
        seen = set()
        for seed in range(24):
            data = self._build(seed, boss_shuffle=True)
            for b, slot in enumerate(_boss_slots(data)):
                seen.add(slot)
                # Exactly one boss flag, on the boss species, in a slot
                # the board actually holds.
                self.assertEqual(int(data["boss"][b].sum()), 1)
                self.assertEqual(int(data["monster_id"][b, slot]), 9)
                self.assertTrue(bool(data["alive"][b, slot]))
                self.assertGreaterEqual(int(data["group"][b]),
                                        slot)  # allies=1: group >= offset+1
        self.assertEqual(seen, {1, 2, 3, 4})


class BdSummonRetentionTests(unittest.TestCase):
    """w49-summonretain (BD archetype path): regime/default player kits
    retain one summon spell; legacy kits are untouched (hash above).

    Rule as built (`build_dataset.pick_loadout`): regime only, the
    representative is the highest-damage summon/double row (ties to the
    lowest spell id, `_summon_representative`); it replaces the single
    lowest-damage picked slot that is neither kill nor heal (kitpins
    priority kill>heal>summon), in place -- slot count and archetype
    focus survive. A summon row already picked by element frees the
    slot (multi-category, pinned once). Summon bodies are priced in
    `_fill_ally` from the graph join (`_bd_summon_line`), the BD mirror
    of `live_adapter._summon_line`.
    """

    def _rows(self):
        def row(sid, damage, heal=0.0, ally=False, **kw):
            r = {"id": sid, "ap": 3.0, "rmin": 0.0, "rmax": 3.0,
                 "damage": float(damage), "heal": float(heal),
                 "element": 1, "ally": ally}
            r.update(kw)
            return r
        return [
            row(1, 100.0, kill=1.0),          # kill slot: never the victim
            row(2, 80.0),
            row(3, 60.0),                     # lowest non-kill damage: victim
            row(4, 0.0, heal=50.0, ally=True),
            row(5, 0.0, summon_ids=[999]),    # pure summon row
        ]

    def _picked_ids(self, rows, regime):
        picked = build_dataset.pick_loadout(
            rows, slots=4, rng=np.random.default_rng(0), level=10,
            regime=regime)
        self.assertEqual(4, len(picked))
        return [r.get("id") for r in picked]

    def test_regime_loadout_retains_summon_replacing_lowest_damage(self):
        ids = self._picked_ids(self._rows(), regime="default")
        self.assertEqual({1, 2, 4, 5}, set(ids))
        # Kill (1) and heal (4) survive; the victim was 3 (lowest
        # non-kill, non-heal damage), replaced in place by summon 5.
        self.assertEqual(5, ids[2])

    def test_legacy_loadout_unchanged_no_summon_pick(self):
        ids = self._picked_ids(self._rows(), regime=None)
        self.assertEqual({1, 2, 3, 4}, set(ids))

    def test_summon_already_picked_by_damage_frees_slot(self):
        rows = self._rows()
        rows[4] = dict(rows[4], id=6, damage=90.0)
        ids = self._picked_ids(rows, regime="default")
        # 6 (damage 90) is already a damage pick, so retention frees its
        # slot: the damage top-3 (1, 6, 2) plus the heal slot stand.
        self.assertEqual({1, 2, 4, 6}, set(ids))

    def test_real_loadouts_carry_summon_join(self):
        by_name = {n: r for n, r in build_dataset.load_class_loadouts(60)}
        for cls in ("Osamodas", "Foggernaut", "Rogue"):
            self.assertTrue(
                any(r.get("summon_ids") for r in by_name[cls]), cls)
        self.assertTrue(
            any(r.get("creates_double") and r["id"] == 74
                for r in by_name["Sram"]),
            "Sram double must join as retention-only creates_double")
        for cls in ("Feca", "Iop"):
            self.assertFalse(
                any(r.get("summon_ids") or r.get("creates_double")
                    for r in by_name[cls]), cls)

    def test_bd_summon_line_prices_bodies(self):
        bodies, hp_each, dmg_each = build_dataset._bd_summon_line(
            [4763], 20)  # Osamodas 9643's joined species
        self.assertEqual(1, bodies)
        self.assertGreater(hp_each, 0.0)
        self.assertGreaterEqual(dmg_each, 0.0)
        self.assertEqual((0, 0.0, 0.0), build_dataset._bd_summon_line([], 20))

    def test_regime_build_writes_player_summon_columns(self):
        stats: dict = {}
        data = build_dataset.build(
            16, 3, level_min=60, level_max=60, regime="default",
            stats=stats)
        self.assertGreater(
            int((data["spell_summon_bodies"][:, 0, :] > 0).sum()), 0)
        self.assertGreater(stats.get("player_slots_with_a_summon", 0), 0)


class BdUtilityRetentionTests(unittest.TestCase):
    """w49-utilityretain (BD archetype path): regime/default player kits
    retain one utility spell (invis/teleport/swap/AP-MP-power buff);
    legacy kits are untouched (hash above).

    Rule as built (`build_dataset.pick_loadout`): regime only, after the
    summon retention, the representative is the highest-damage utility
    row (graph `utility` join or a priced teleport/swap/buff column;
    ties to the lowest spell id, `_utility_representative`); it replaces
    the single lowest-damage picked slot that is neither kill, heal nor
    a retained summon (kitpins order kill>heal>summon>weapon>
    powerbuff>utility -- BD carries no weapon/power pins, so those
    slots are the protected set). A representative already picked frees
    the slot (pinned once, no double displacement).
    """

    def _row(self, sid, damage, heal=0.0, ally=False, **kw):
        r = {"id": sid, "ap": 3.0, "rmin": 0.0, "rmax": 3.0,
             "damage": float(damage), "heal": float(heal),
             "element": 1, "ally": ally}
        r.update(kw)
        return r

    def _rows(self):
        return [
            self._row(1, 100.0, kill=1.0),       # kill slot: never victim
            self._row(2, 80.0),
            self._row(3, 60.0),
            self._row(4, 0.0, heal=50.0, ally=True),
            self._row(5, 0.0, summon_ids=[999]),  # retained summon
            self._row(6, 0.0, utility=True),      # pure utility (invis-like)
            self._row(7, 5.0, teleport_kind=1.0),  # utility rep (damage 5 > 0)
        ]

    def _ids(self, rows, regime):
        picked = build_dataset.pick_loadout(
            rows, slots=4, rng=np.random.default_rng(0), level=10,
            regime=regime)
        self.assertEqual(4, len(picked))
        return [r.get("id") for r in picked]

    def test_regime_loadout_retains_utility_after_summon(self):
        # Damage picks [1, 2, 3] + heal 4; summon 5 replaces 3, then
        # utility 7 (highest-damage utility candidate) replaces 2 --
        # kill, heal and the retained summon are never victims.
        self.assertEqual([1, 7, 5, 4], self._ids(self._rows(), "default"))

    def test_legacy_loadout_unchanged_no_utility_pick(self):
        self.assertEqual([1, 2, 3, 4], self._ids(self._rows(), None))

    def test_utility_already_picked_frees_slot_iop_like(self):
        # Iop-like: the buff-power row is already a damage pick, so it
        # satisfies utility itself -- the loadout is exactly the stripped
        # baseline (no double-displacement surprise).
        rows = [
            self._row(1, 100.0, kill=1.0),
            self._row(2, 90.0, buff_power=20.0),
            self._row(3, 80.0),
            self._row(4, 70.0),
            self._row(5, 0.0, heal=50.0, ally=True),
        ]
        stripped = [{k: v for k, v in r.items() if k != "buff_power"}
                    for r in rows]
        self.assertEqual([1, 2, 3, 5], self._ids(rows, "default"))
        self.assertEqual(self._ids(stripped, "default"),
                         self._ids(rows, "default"))

    def test_real_loadouts_carry_utility_join(self):
        by_name = {n: r for n, r in build_dataset.load_class_loadouts(60)}
        self.assertTrue(
            any(r.get("utility") and r["id"] == 6145
                for r in by_name["Sram"]),
            "Sram invisibility 6145 must join as a utility row")
        self.assertTrue(
            any(r.get("utility") and r["id"] == 8113
                for r in by_name["Iop"]),
            "Iop teleport 8113 must join as a utility row")


class BdSummonParityTests(unittest.TestCase):
    """w49-summonfix1: the BD summon damage leg is an exact mirror of live.

    `_bd_summon_line` replicates `live_adapter._summon_line` ->
    `expected_damage` without importing it (BD must not import
    live_adapter): strongest tier per element, sentinel rows skipped,
    dominant element only, crit tier blended element-wise at the spell
    level's crit probability with the summoned grade's crit bonuses.
    Both paths are priced over the shipped graph here and asserted
    exactly equal (bodies, HP, damage) -- expected values are read from
    the live path, never hardcoded. Named witnesses: Foggernaut spell
    3212's species 3287 (live damage 22.3) and species 40 (4.875).
    """

    @classmethod
    def setUpClass(cls):
        from combat.encounter import live_adapter
        cls.live_adapter = live_adapter
        cls.levels, cls.monsters, _names, _names_to_ids = (
            live_adapter.load_graph())
        # Graph levels grouped by spell in shipped order, for the scoped
        # census below.
        cls.levels_by_spell = {}
        for lv in cls.levels.values():
            cls.levels_by_spell.setdefault(
                int(lv["spell_id"]), []).append(lv)

    def _live_line(self, ids, summoner_level, *, scoped=False):
        row = {"effects": [{"effect_id": 181, "dice_num": int(i),
                             "dice_side": 0, "value": 0} for i in ids]}
        levels = self.levels
        if scoped:
            # `_pick_level` filters the levels dict by spell_id only, so
            # restricting it to the summoned species' kit spells keeps
            # the same candidates in the same per-spell order and the
            # live line is identical -- at census scale, where the
            # unscoped scan prices every kit spell against all 21,656
            # shipped levels. The named cases below run unscoped.
            scoped_levels = {}
            for mid in ids:
                mon = self.monsters.get(int(mid)) or {}
                for sid in mon.get("spell_ids") or []:
                    try:
                        spell_id = int(sid)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    for lv in self.levels_by_spell.get(spell_id) or []:
                        scoped_levels[lv["level_id"]] = lv
            levels = scoped_levels
        return self.live_adapter._summon_line(
            row, summoner_level, self.monsters, levels)

    def test_named_species_bd_matches_live(self):
        # Foggernaut 3212's BD graph join is species 3287; species 40 is
        # the second catalogue witness (no shipped summon spell joins it,
        # so it is priced through the synthetic live row above).
        fog_ids, creates_double = build_dataset._graph_summon_at(3212, 60)
        self.assertEqual([3287], fog_ids)
        self.assertFalse(creates_double)
        for ids in (fog_ids, [40]):
            with self.subTest(ids=ids):
                self.assertEqual(
                    build_dataset._bd_summon_line(list(ids), 60),
                    self._live_line(list(ids), 60))
        # The authentic Foggernaut 3212 graph level through live directly
        # (not the synthetic row): same line BD prices for its species.
        fog_level = self.live_adapter._pick_level(self.levels, 3212, 60)
        self.assertIsNotNone(fog_level)
        self.assertEqual(
            build_dataset._bd_summon_line(fog_ids, 60),
            self.live_adapter._summon_line(
                fog_level, 60, self.monsters, self.levels))

    def test_every_species_bd_matches_live(self):
        _by_spell, bd_monsters = build_dataset._graph_summon_index()
        species_ids = sorted(set(self.monsters) | set(bd_monsters))
        self.assertGreater(len(species_ids), 0)
        mismatch_count = 0
        examples = []
        for summoner_level in (20, 60):
            for sid in species_ids:
                bd_line = build_dataset._bd_summon_line([sid],
                                                         summoner_level)
                live_line = self._live_line([sid], summoner_level,
                                             scoped=True)
                if bd_line != live_line:
                    mismatch_count += 1
                    if len(examples) < 10:
                        examples.append(
                            (summoner_level, sid, bd_line, live_line))
        self.assertEqual(
            0, mismatch_count,
            f"BD/live summon line mismatches over {len(species_ids)} "
            f"species x2 levels; first examples: {examples!r}")
