"""w52 monster-grade stamping: enemy stats are the fetched grade row.

Restored by the w53 focused stats re-land (the full 432a3c8 test was
deleted by the 544b041 sweep; the tackle-pair and client-level-pick
classes are NOT restored -- those slices were deliberately left out of
the re-land, so their pins would be red on this tree).

Audit (`/home/sao/kaggle-out/audit52/monsters/REPORT.md`, base 825fcd0)
proved GE pack enemies carried wisdom/pa_dodge/pm_dodge = 0 in
722/722 sampled enemies, fetched MP 0 rewritten to 3 by falsy
fallbacks, and 29 boss actors with wrong-grade resists (25
first-exact-life re-resolutions + 4 same-name variant re-resolutions).

Pins (real shipped ids, like test_live_adapter_names):
- wisdom/pa_dodge/pm_dodge stamped verbatim from the resolved grade
  (legacy name+hp path and claimed-identity path alike);
- fetched MP 0 stays 0 (adapter None-check + claimed-grade verbatim;
  GE's fighter construction is pinned by the regenerated-pack probe);
- boss-grade resist identity: claimed (monster_id, grade) row wins
  over grade_for_hp first-exact-life (603 g5 == g4 hp) and over
  same-name variant resolution (3988 vs 4603).

The pack-level acceptance for the same three fixes is
combat/test_pack_fidelity.py (every enemy value vs its claimed
monsters.jsonl grade row, real generator packs).
"""

import unittest

import numpy as np

from combat.encounter.env import Config
from combat.encounter.live_adapter import FightAdapter, grade_for_hp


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


if __name__ == "__main__":
    unittest.main()