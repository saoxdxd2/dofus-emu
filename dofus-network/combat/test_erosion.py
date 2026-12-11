"""Faithful per-hit erosion in the encounter env (w49-erosionimpl).

Real Dofus erosion (scout REPORT.md §1, client script.js:87161): from
the first hit, each hit's HP-bound damage permanently lowers the
victim's effective max HP by clamp((10 + bonus776)/100, 0, 0.50) of
that loss, for the rest of the fight. `erosion_total` accumulates per
fighter; the ceiling every heal/revive/observe reads is derived as
`max_hp - erosion_total` (base max is never mutated). Effect 776
(`spell_erosion_pct` table, or a hand-carried bonus state) raises the
rate while active on the victim. `Config.erosion=False` is the legacy
fight, bit for bit, with no erosion state at all.

Pinned decisions (each named in the test that witnesses it):
  * pool/shield-absorbed damage erodes nothing (only HP-bound loss);
  * a killing blow erodes by its full nominal presented loss;
  * death clears the 776 bonus but never `erosion_total`;
  * the cast that arms 776 erodes its own hit at the pre-arm rate.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, erosion_rate, initial_state, observe, step

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
             casts_per_turn=1)


def board(cfg=CFG, hp=(1000.0, 1000.0), max_hp=(1000.0, 1000.0),
          ap=(12.0, 12.0), ap_cost=3.0, dmg=100.0, heal=500.0, extra=None):
    """1v1 legacy-scalar board. Slot 0: hostile damage. Slot 1: ally heal."""
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([list(max_hp)], dtype="float32"),
        "ap_max": XP.asarray([list(ap)], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, 2)),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(slot0, slot1, dtype="float32"):
        return XP.asarray([[[slot0, slot1], [slot0, slot1]]], dtype=dtype)

    tables = {
        "spell_ap": both(ap_cost, ap_cost),
        "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0),
        "spell_damage": both(dmg, 0.0),
        "spell_heal": both(0.0, heal),
        "spell_element": both(0, 0, "int32"),
        "spell_ally": both(False, True, "bool"),
    }
    for key, value in (extra or {}).items():
        tables[key] = XP.asarray(value, dtype="float32")
    return spec, tables


def acts(spell, target, move=1):
    return {"move": XP.asarray([[move, move]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


def eff_row(state):
    return (np.asarray(state["max_hp"])[0]
            - np.asarray(state["erosion_total"])[0]).tolist()


def with_bonus(state, bonus, rounds, actor=1):
    """Carry a 776 bonus on one actor the way a resumed state would."""
    b = np.zeros((1, 2), dtype=np.float32)
    r = np.zeros((1, 2), dtype=np.float32)
    b[0, actor] = bonus
    r[0, actor] = rounds
    return {**state,
            "erosion_bonus": XP.asarray(b),
            "erosion_rounds": XP.asarray(r)}


class RateTests(unittest.TestCase):
    def test_rate_function_pins(self):
        cases = {-20.0: 0.0, 0.0: 0.10, 15.0: 0.25, 40.0: 0.50, 70.0: 0.50}
        for bonus, want in cases.items():
            got = float(np.asarray(erosion_rate(XP.asarray(bonus))))
            self.assertAlmostEqual(got, want, places=6, msg=f"bonus={bonus}")


class BaseErosionTests(unittest.TestCase):
    def test_hit_erodes_ten_percent_and_heal_clips_at_eff(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 0.0])
        # Player hits for 100: 10% permanent, base max untouched.
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "hp"), [1000.0, 900.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])
        self.assertEqual(row(state, "max_hp"), [1000.0, 1000.0])
        self.assertEqual(eff_row(state), [1000.0, 990.0])
        # Enemy heals 500 into itself: capped at the eroded 990, not 1000.
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual(row(state, "hp"), [1000.0, 990.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])

    def test_no_spurious_death_and_killing_blow_nominal_loss(self):
        spec, tables = board(hp=(1000.0, 150.0))
        state = step(initial_state(spec, tables, CFG), acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "hp"), [1000.0, 50.0])
        self.assertTrue(bool(np.asarray(state["alive"])[0][1]))
        self.assertEqual(eff_row(state), [1000.0, 990.0])
        hp, eff = row(state, "hp")[1], eff_row(state)[1]
        self.assertLessEqual(hp, eff)
        self.assertGreater(eff, 0.0)
        # Killing blow: 90 HP takes a nominal 100 hit. Death is by the
        # damage (hp <= 0), erosion books the full presented loss.
        spec, tables = board(hp=(1000.0, 90.0))
        state = step(initial_state(spec, tables, CFG), acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "hp"), [1000.0, 0.0])
        self.assertFalse(bool(np.asarray(state["alive"])[0][1]))
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])

    def test_death_clears_bonus_but_total_persists(self):
        spec, tables = board(hp=(1000.0, 50.0))
        state = with_bonus(initial_state(spec, tables, CFG), 15.0, 5.0)
        state = step(state, acts(0, 1), tables, CFG)
        self.assertFalse(bool(np.asarray(state["alive"])[0][1]))
        # 25% of the nominal 100 killing blow, kept for any revive;
        # the bonus itself is dead with the fighter.
        self.assertEqual(row(state, "erosion_total"), [0.0, 25.0])
        self.assertEqual(row(state, "erosion_bonus"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_rounds"), [0.0, 0.0])


class Bonus776Tests(unittest.TestCase):
    def test_active_bonus_raises_rate_then_expires(self):
        spec, tables = board()
        state = with_bonus(initial_state(spec, tables, CFG), 15.0, 1.0)
        # Player hits for 100 under +15: 25 eroded.
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 25.0])
        self.assertEqual(row(state, "hp"), [1000.0, 900.0])
        # Enemy passes: its acted boundary spends the last bonus round.
        state = step(state, acts(CFG.spells, 0), tables, CFG)
        self.assertEqual(row(state, "erosion_bonus"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 25.0],
                         "erosion already booked must not decay on expiry")
        # Back at base rate: +10 more, ceiling stays permanently lowered.
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 35.0])
        self.assertEqual(eff_row(state), [1000.0, 965.0])

    def test_huge_bonus_caps_at_fifty_percent(self):
        spec, tables = board()
        state = with_bonus(initial_state(spec, tables, CFG), 70.0, 5.0)
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 50.0])

    def test_table_arms_on_target_after_own_hit(self):
        extra = {
            "spell_erosion_pct": [[[15.0, 0.0], [15.0, 0.0]]],
            "spell_duration": [[[2.0, 0.0], [2.0, 0.0]]],
        }
        spec, tables = board(extra=extra)
        state = initial_state(spec, tables, CFG)
        # First hit: own cast erodes at the pre-arm base rate, arms +15.
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])
        self.assertEqual(row(state, "erosion_bonus"), [0.0, 15.0])
        self.assertEqual(row(state, "erosion_rounds"), [0.0, 2.0])
        # Enemy pass spends one holder round; second hit runs at 25%.
        state = step(state, acts(CFG.spells, 0), tables, CFG)
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 35.0])


class AbsorbTests(unittest.TestCase):
    def test_shield_absorbed_portion_erodes_nothing(self):
        extra = {"spell_shield": [[[0.0, 0.0], [0.0, 0.0]]]}
        spec, tables = board(extra=extra)
        state = initial_state(spec, tables, CFG)
        state = {**state,
                 "shield": XP.asarray([[0.0, 40.0]], dtype="float32")}
        state = step(state, acts(0, 1), tables, CFG)
        # 100 hit, 40 shielded: 60 reaches HP, 6 erodes.
        self.assertEqual(row(state, "hp"), [1000.0, 940.0])
        self.assertEqual(row(state, "shield"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 6.0])

    def test_pool_absorbed_portion_erodes_nothing(self):
        extra = {
            "spell_summon_bodies": [[[0.0, 0.0], [0.0, 0.0]]],
            "spell_summon_hp": [[[0.0, 0.0], [0.0, 0.0]]],
            "spell_summon_damage": [[[0.0, 0.0], [0.0, 0.0]]],
        }
        spec, tables = board(extra=extra)
        state = initial_state(spec, tables, CFG)
        state = {**state,
                 "pool_hp": XP.asarray([[0.0, 50.0]], dtype="float32"),
                 "pool_dmg": XP.zeros((1, 2))}
        state = step(state, acts(0, 1), tables, CFG)
        # 100 hit, 50 swallowed by the swarm: 50 reaches HP, 5 erodes.
        # The pool ceiling itself stays summed base max (documented
        # deviation -- pools are not eroded in this wave).
        self.assertEqual(row(state, "hp"), [1000.0, 950.0])
        self.assertEqual(row(state, "pool_hp"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 5.0])


class DotTests(unittest.TestCase):
    def test_start_of_turn_tick_erodes(self):
        extra = {
            "spell_triggered_start_of_turn": [[[10.0, 0.0], [10.0, 0.0]]],
            "spell_duration": [[[2.0, 0.0], [2.0, 0.0]]],
        }
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                if sequential:
                    cfg = replace(CFG, sequential_casts=True)
                    spec, tables = board(cfg=cfg, ap=(1.0, 1.0), ap_cost=1.0,
                                         dmg=0.0, extra=extra)
                else:
                    cfg = CFG
                    spec, tables = board(cfg=cfg, dmg=0.0, extra=extra)
                state = initial_state(spec, tables, cfg)
                # Pure dot cast arms on the enemy; the flip into the
                # enemy turn pays the first 10 tick at its turn start.
                state = step(state, acts(0, 1), tables, cfg)
                self.assertEqual(row(state, "hp"), [1000.0, 990.0])
                self.assertEqual(row(state, "erosion_total"), [0.0, 1.0])


class TwinParityTests(unittest.TestCase):
    def test_team_and_sequential_steps_agree_hit_for_hit(self):
        cfg_t = CFG
        cfg_s = replace(CFG, sequential_casts=True)
        spec_t, tables = board(cfg=cfg_t, ap=(1.0, 1.0), ap_cost=1.0)
        spec_s, _ = board(cfg=cfg_s, ap=(1.0, 1.0), ap_cost=1.0)
        st = initial_state(spec_t, tables, cfg_t)
        ss = initial_state(spec_s, tables, cfg_s)
        script = [(0, 1), (1, 1), (0, 1), (0, 0)]  # hit, self-heal, hit, hit back
        for turn, (spell, target) in enumerate(script):
            st = step(st, acts(spell, target), tables, cfg_t)
            ss = step(ss, acts(spell, target), tables, cfg_s)
            for key in ("hp", "erosion_total", "erosion_bonus",
                        "erosion_rounds", "max_hp", "acting_team"):
                np.testing.assert_array_equal(
                    np.asarray(st[key]), np.asarray(ss[key]),
                    err_msg=f"turn {turn} key {key}")
        # Non-vacuity: the shared numbers are the erosion numbers.
        self.assertEqual(row(st, "hp"), [900.0, 890.0])
        self.assertEqual(row(st, "erosion_total"), [10.0, 20.0])
        self.assertEqual(row(ss, "hp"), [900.0, 890.0])
        self.assertEqual(row(ss, "erosion_total"), [10.0, 20.0])


class GateOffTests(unittest.TestCase):
    def test_erosion_false_is_the_legacy_fight(self):
        cfg = replace(CFG, erosion=False)
        spec, tables = board(cfg=cfg)
        state = initial_state(spec, tables, cfg)
        self.assertNotIn("erosion_total", state)
        state = step(state, acts(0, 1), tables, cfg)
        self.assertEqual(row(state, "hp"), [1000.0, 900.0])
        state = step(state, acts(1, 1), tables, cfg)
        self.assertEqual(row(state, "hp"), [1000.0, 1000.0],
                         "gate off must heal to the full base max")
        self.assertNotIn("erosion_total", state)
        self.assertNotIn("erosion_bonus", state)

    def test_gate_off_ignores_erosion_tables(self):
        cfg = replace(CFG, erosion=False)
        extra = {"spell_erosion_pct": [[[15.0, 0.0], [15.0, 0.0]]]}
        spec, tables = board(cfg=cfg, extra=extra)
        state = step(initial_state(spec, tables, cfg), acts(0, 1), tables, cfg)
        self.assertEqual(row(state, "hp"), [1000.0, 900.0])
        self.assertNotIn("erosion_bonus", state)


class ObserveTests(unittest.TestCase):
    def test_hp_ratio_reads_effective_ceiling_at_same_width(self):
        spec, tables = board()
        state = step(initial_state(spec, tables, CFG), acts(0, 1), tables, CFG)
        obs, glob, _ = observe(state, tables, CFG)
        # Actor 1 sits at 900 of an eroded 990 ceiling; acting team is
        # now the enemy side, so glob[3] is their mean ratio.
        self.assertAlmostEqual(float(np.asarray(obs)[0, 1, 2]),
                               900.0 / 990.0, places=5)
        self.assertAlmostEqual(float(np.asarray(glob)[0, 3]),
                               900.0 / 990.0, places=5)
        # Width discipline: gate-off board observes at the same width.
        cfg_off = replace(CFG, erosion=False)
        spec_off, tables_off = board(cfg=cfg_off)
        obs_off, glob_off, _ = observe(
            initial_state(spec_off, tables_off, cfg_off), tables_off, cfg_off)
        self.assertEqual(np.asarray(obs).shape, np.asarray(obs_off).shape)
        self.assertEqual(np.asarray(glob).shape, np.asarray(glob_off).shape)


if __name__ == "__main__":
    unittest.main()
