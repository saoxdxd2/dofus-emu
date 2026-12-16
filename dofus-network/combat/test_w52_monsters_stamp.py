"""w52 monster-grade stamping: enemy stats are the fetched grade row.

Audit (`/home/sao/kaggle-out/audit52/monsters/REPORT.md`, base 825fcd0)
proved GE pack enemies carried wisdom/pa_dodge/pm_dodge = 0 in
722/722 sampled enemies, fetched MP 0 rewritten to 3 by falsy
fallbacks, 29 boss actors with wrong-grade resists (25 first-exact-
life re-resolutions + 4 same-name variant re-resolutions), and
tackle_block disagreeing with raw `tackleBlock` in 161 instances.

Pins (real shipped ids, like test_live_adapter_names):
- wisdom/pa_dodge/pm_dodge stamped verbatim from the resolved grade
  (legacy name+hp path and claimed-identity path alike);
- fetched MP 0 stays 0 (adapter None-check + claimed-grade verbatim;
  GE's fighter construction is pinned by the regenerated-pack probe);
- boss-grade resist identity: claimed (monster_id, grade) row wins
  over grade_for_hp first-exact-life (603 g5 == g4 hp) and over
  same-name variant resolution (3988 vs 4603);
- tackle pair stamped from the grade (build_dataset 97a88fd mirror):
  raw tackleBlock base + trunc(agility/10) to BOTH stats, evade base
  0 (no shipped grade field carries tackleEvade);
- GE `_write_default_regime` preserves pre-stamped enemy tackle
  values while the player slot still reads the regime lock/dodge;
- `_pick_level` follows the client stored-order rule
  (Spell#setLevelByPlayerLevel, script.js:65359-66): first exceeding
  level -> previous stored level, none exceeding -> last stored;
  BD/live summon parity witnesses close (3287: 30.3, 40: 17.3).
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import live_adapter
from combat.encounter.env import Config
from combat.encounter.live_adapter import FightAdapter, grade_for_hp

GENERATOR = Path(__file__).resolve().parent.parent / "tools" / "generate_encounters.py"


def _build(enemy):
    adapter = FightAdapter(Config(spells=4, enemies=1))
    fighters = [
        {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6, "mp": 3,
         "cell": 0},
        enemy,
    ]
    spec, _tables, _slots, grades = adapter.build(fighters, [])
    return adapter, spec, grades


def _claimed(mid, grade_no, name, hp, ap, mp):
    return {"id": 2, "is_me": False, "name": name, "hp": hp, "ap": ap,
            "mp": mp, "cell": 1,
            "claimed_monster_id": mid, "claimed_grade": grade_no}


class WisdomStampTests(unittest.TestCase):
    def test_wisdom_stamped_on_legacy_name_path(self):
        # Blue Larva (31) grade 1 at hp 240: wisdom 50, pa/pm dodge 0.
        _adapter, spec, grades = _build(
            {"id": 2, "is_me": False, "name": "Blue Larva", "hp": 240,
             "ap": 8, "mp": 3, "cell": 1})
        self.assertEqual({"monster_id": 31, "grade": 1, "level": 29},
                         grades["Blue Larva"])
        self.assertEqual(50.0, float(spec["wisdom"][0, 1]))
        self.assertEqual(0.0, float(spec["pa_dodge"][0, 1]))
        self.assertEqual(0.0, float(spec["pm_dodge"][0, 1]))
        # Player slot untouched by the adapter stamp.
        self.assertEqual(0.0, float(spec["wisdom"][0, 0]))

    def test_dodges_stamped_verbatim_incl_negative(self):
        # Gobball (101) grade 1 at hp 540: wisdom 67, pa_dodge 5,
        # pm_dodge 5 -- nonzero fetched dodges, not the audited zeros.
        _adapter, spec, _grades = _build(
            {"id": 2, "is_me": False, "name": "Gobball", "hp": 540,
             "ap": 8, "mp": 4, "cell": 1})
        self.assertEqual(67.0, float(spec["wisdom"][0, 1]))
        self.assertEqual(5.0, float(spec["pa_dodge"][0, 1]))
        self.assertEqual(5.0, float(spec["pm_dodge"][0, 1]))

    def test_claimed_grade_wisdom_and_negative_pm_dodge(self):
        # Nagate (3944) grade 1: wisdom 500, pa_dodge 10, pm_dodge -10.
        _adapter, spec, grades = _build(
            _claimed(3944, 1, "Nagate", 8800, 14, 0))
        self.assertEqual({"monster_id": 3944, "grade": 1, "level": 170},
                         grades["Nagate"])
        self.assertEqual(500.0, float(spec["wisdom"][0, 1]))
        self.assertEqual(10.0, float(spec["pa_dodge"][0, 1]))
        self.assertEqual(-10.0, float(spec["pm_dodge"][0, 1]))


class FetchedMpZeroTests(unittest.TestCase):
    def test_fetched_mp_zero_stays_zero_claimed(self):
        # Nagate's fetched movement_points is 0; the falsy `or 3`
        # rewrote it to 3 in audited packs.
        _adapter, spec, _grades = _build(
            _claimed(3944, 1, "Nagate", 8800, 14, 0))
        self.assertEqual(0.0, float(spec["mp_max"][0, 1]))

    def test_fetched_mp_zero_stays_zero_unclaimed(self):
        _adapter, spec, _grades = _build(
            {"id": 2, "is_me": False, "name": "Nagate", "hp": 8800,
             "ap": 14, "mp": 0, "cell": 1})
        self.assertEqual(0.0, float(spec["mp_max"][0, 1]))

    def test_absent_mp_keeps_legacy_fallback_3(self):
        _adapter, spec, _grades = _build(
            {"id": 2, "is_me": False, "name": "Blue Larva", "hp": 240,
             "ap": 8, "cell": 1})
        self.assertEqual(3.0, float(spec["mp_max"][0, 1]))


class BossGradeIdentityTests(unittest.TestCase):
    def test_claimed_grade_beats_first_exact_life(self):
        # Farle's Pig (603): grades 4 (lvl96) and 5 (lvl98) both sit
        # at 1700 life. grade_for_hp picks grade 4 (first exact), so
        # hp-only re-resolution stamped grade-4 resists on grade-5
        # boards (audit cra/boss b223). Claimed grade 5 must win:
        # resists [58, 58, -12, -12, -12] (neutral, earth, fire,
        # water, air), wisdom 240 -- not grade 4's [56, 56, -14...].
        adapter = FightAdapter(Config(spells=4, enemies=1))
        legacy = grade_for_hp(adapter.monsters[603]["grades"], 1700)
        self.assertEqual(4, legacy["grade"])
        _adapter, spec, grades = _build(
            _claimed(603, 5, "Farle's Pig", 1700, 6, 1))
        self.assertEqual({"monster_id": 603, "grade": 5, "level": 98},
                         grades["Farle's Pig"])
        np.testing.assert_array_equal(
            spec["res"][0, 1], np.array([58, 58, -12, -12, -12],
                                         dtype=np.float32))
        self.assertEqual(240.0, float(spec["wisdom"][0, 1]))

    def test_claimed_species_beats_same_name_variant(self):
        # Shinobuubusu: name re-resolution lands on variant 4603
        # (audit: 4 actors). Claimed 3988 grade 2 (hp 4800) must stamp
        # 3988's row: resists [16, 8, 4, 38, -16], wisdom 450.
        _adapter, spec, grades = _build(
            _claimed(3988, 2, "Shinobuubusu", 4800, 12, 4))
        self.assertEqual({"monster_id": 3988, "grade": 2, "level": 174},
                         grades["Shinobuubusu"])
        np.testing.assert_array_equal(
            spec["res"][0, 1], np.array([16, 8, 4, 38, -16],
                                         dtype=np.float32))
        self.assertEqual(450.0, float(spec["wisdom"][0, 1]))


class TackleStampTests(unittest.TestCase):
    def test_tackle_pair_raw_base_plus_agility_fold(self):
        # Raw class_Monsters (603, grade 5): tackleBlock 9, agility
        # 50 -> fold trunc(50/10) = 5 to BOTH: block 14, evade 0+5.
        # (Grade 4 is tackleBlock 8 / agility 45 -- the claim also
        # pins which grade's raw row joins.)
        _adapter, spec, _grades = _build(
            _claimed(603, 5, "Farle's Pig", 1700, 6, 1))
        self.assertEqual(14.0, float(spec["tackle_block"][0, 1]))
        self.assertEqual(5.0, float(spec["tackle_evade"][0, 1]))

    def test_tackle_pair_legacy_name_path(self):
        # Gobball (101) grade 1: raw tackleBlock 5, agility 125 ->
        # fold 12: block 17, evade 12.
        _adapter, spec, _grades = _build(
            {"id": 2, "is_me": False, "name": "Gobball", "hp": 540,
             "ap": 8, "mp": 4, "cell": 1})
        self.assertEqual(17.0, float(spec["tackle_block"][0, 1]))
        self.assertEqual(12.0, float(spec["tackle_evade"][0, 1]))

    def test_tackle_fold_truncates_toward_zero_and_grade_bases_win(self):
        # Synthetic grade (BD trunc pin shape): agility -25 -> fold
        # -2 (trunc toward zero, not floor -3); grade-dict bases win
        # over the raw seam: block = 0 + (-2), evade = 7 + (-2).
        adapter = FightAdapter(Config(spells=4, enemies=1))
        adapter.monsters[999001] = {
            "monster_id": 999001, "name_id": "Stub", "spell_ids": [],
            "grades": [{"grade": 1, "level": 10, "life_points": 100,
                        "action_points": 6, "movement_points": 3,
                        "wisdom": 1, "neutral_res": 0, "earth_res": 0,
                        "fire_res": 0, "water_res": 0, "air_res": 0,
                        "pa_dodge": 0, "pm_dodge": 0,
                        "agility": -25, "tackleBlock": 0,
                        "tackleEvade": 7}]}
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6,
             "mp": 3, "cell": 0, "tackle_block": 33.0, "tackle_evade": 44.0},
            _claimed(999001, 1, "Stub", 100, 6, 3),
        ]
        spec, _tables, _slots, _grades = adapter.build(fighters, [])
        self.assertEqual(-2.0, float(spec["tackle_block"][0, 1]))
        self.assertEqual(5.0, float(spec["tackle_evade"][0, 1]))
        # Player slots: fighter-carried pair verbatim, no fold.
        self.assertEqual(33.0, float(spec["tackle_block"][0, 0]))
        self.assertEqual(44.0, float(spec["tackle_evade"][0, 0]))


class LevelPickTests(unittest.TestCase):
    """Client stored-order pick (script.js:65359-66), BD mirror."""

    @staticmethod
    def _levels(reqs, spell_id=4242):
        # Insertion order is stored order (load_graph builds the dict
        # in spells.jsonl levels-list order).
        return {1000 + i: {"spell_id": spell_id, "min_player_level": req,
                           "idx": i}
                for i, req in enumerate(reqs)}

    def test_breed_pattern_last_of_tie(self):
        levels = self._levels((1, 1, 1, 1, 51, 101))
        for ref, want in ((1, 3), (50, 3), (51, 4), (100, 4),
                          (101, 5), (999, 5)):
            with self.subTest(ref=ref):
                self.assertEqual(
                    want, live_adapter._pick_level(levels, 4242, ref)["idx"])

    def test_stored_order_walk_not_sorted_max(self):
        # Non-monotonic stored order (2429/2519/2532 shape): ref 60
        # walks to the row before the first exceeding level (idx 2),
        # not the highest eligible level a sorted max reads (idx 0).
        levels = self._levels((1, 51, 1, 101))
        self.assertEqual(2, live_adapter._pick_level(levels, 4242, 60)["idx"])
        self.assertEqual(0, live_adapter._pick_level(levels, 4242, 30)["idx"])
        # First-exceeding at index 0: no previous row -- BD's kept
        # fallback is the first stored row.
        self.assertEqual(0, live_adapter._pick_level(levels, 4242, 0)["idx"])

    def test_unknown_spell_is_none(self):
        self.assertIsNone(live_adapter._pick_level(
            self._levels((1, 51)), 7777, 10))

    def test_summon_parity_witnesses_match_bd_landed_values(self):
        # BdSummonParityTests closes: BD (97a88fd) prices species
        # 3287 at 30.3 and species 40 at 17.3 for a level-60 summoner;
        # the live pick must price the same stored rows. Expected
        # values are BD's landed numbers (addendum), not read back
        # from the live path.
        levels, monsters, _n, _m = live_adapter.load_graph()

        def live_line(sid):
            row = {"effects": [{"effect_id": 181, "dice_num": sid,
                                "dice_side": 0, "value": 0}]}
            return live_adapter._summon_line(row, 60, monsters, levels)

        self.assertAlmostEqual(30.3, live_line(3287)[2])
        self.assertAlmostEqual(17.3, live_line(40)[2])


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "w52_generate_encounters", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RegimeTacklePreservationTests(unittest.TestCase):
    def test_write_default_regime_preserves_enemy_tackle_block(self):
        # Pre-stamped enemy tackle_block (adapter raw value) survives
        # the regime write; the player slot reads the regime lock
        # (50 default / 45 at max x0.90). tackle_evade keeps the
        # legacy dodge copy (no sourced evade).
        gen = _load_generator()
        for preset, want in (("default", 50.0), ("max", 45.0)):
            spec = {
                "hp": np.zeros((1, 3), dtype=np.float32),
                "max_hp": np.zeros((1, 3), dtype=np.float32),
                "ap_max": np.full((1, 3), 6.0, dtype=np.float32),
                "mp_max": np.full((1, 3), 3.0, dtype=np.float32),
                "power": np.zeros((1, 3), dtype=np.float32),
                "res": np.zeros((1, 3, 5), dtype=np.float32),
                "tackle_block": np.array([[0.0, 9.0, -40.0]],
                                          dtype=np.float32),
                "tackle_evade": np.array([[0.0, 7.0, -3.0]],
                                          dtype=np.float32),
            }
            gen._write_default_regime(
                spec, gen.regime_for_stats_preset(preset))
            np.testing.assert_array_equal(
                spec["tackle_block"][0], [want, 9.0, -40.0],
                err_msg=preset)
            # Pre-stamped enemy evade (adapter grade fold) survives;
            # only the player slot reads the regime dodge.
            np.testing.assert_array_equal(
                spec["tackle_evade"][0], [want, 7.0, -3.0], err_msg=preset)


if __name__ == "__main__":
    unittest.main()
