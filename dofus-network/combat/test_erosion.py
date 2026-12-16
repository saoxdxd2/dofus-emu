"""Faithful per-hit erosion in the encounter env (w49-erosionimpl).

Real Dofus erosion (scout REPORT.md §1, client script.js:87161): from
the first hit, each hit's HP-bound damage permanently lowers the
victim's effective max HP by floor(loss * (10 + bonus776)/100) of
that loss (w52-fix-pricing: serverprobe row 10 fit over trials2/3 --
permanent_damages = floor(loss*0.1) at bonus 0, e.g. 47 -> 4; the
preview at :87161 never clips the rate, and the old [0, 50]% clip is
gone -- rate >50% at bonus >40 is unverified-live, row 11), for the
rest of the fight. `erosion_total` accumulates per
fighter; the ceiling every heal/revive/observe reads is derived as
`max_hp - erosion_total` (base max is never mutated). Effect 776
(`spell_erosion_pct` table, or a hand-carried bonus state) raises the
rate while active on the victim. `Config.erosion=False` is the legacy
fight, bit for bit, with no erosion state at all.

Pinned decisions (each named in the test that witnesses it):
  * pool-absorbed damage erodes nothing (pool mass never reaches the
    fighter); shield-absorbed damage DOES erode -- booking is the
    client's post-resist pre-shield nominal (w49-fidelity1; the old
    post-shield HP-bound pin flipped deliberately);
  * Booking source (w52-fix-pricing, supersedes w49-erosiontouch):
    the cast-site booking is floor(loss * (10+bonus)/100) on the
    loss ACTUALLY booked -- the effective-resist pre-shield nominal
    (client Q, script.js:87163; serverprobe row 10) -- not the old
    BASE-resist repricing. Spell-granted `resist_mod` therefore DOES
    shrink the eroded loss, exactly as it shrinks the payout;
  * Touch floor (w49-erosiontouch): erosion NEVER kills -- eff-max
    floors at 1 and a living fighter's cur HP never drops below 1
    from erosion (even under a 100%-absorbing shield); only a lethal
    damage hit finishes the target;
  * a killing blow erodes by its full nominal presented loss;
  * death clears the 776 bonus but never `erosion_total`;
  * the cast that arms 776 erodes its own hit at the pre-arm rate.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter import train
from combat.encounter.backend import XP
from combat.encounter.env import (Config, _eff_max, erosion_rate,
                                  initial_state, observe, step)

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


def with_resist_mod(state, actor=1, elem=0, val=30.0):
    """Carry a spell-granted resist buff (`resist_mod`, permanent) the
    way a resumed state would; `res` (base/equipment) stays untouched."""
    rm = np.zeros((1, 2, 5), dtype=np.float32)
    rr = np.full((1, 2), -1.0, dtype=np.float32)
    rm[0, actor, elem] = val
    return {**state,
            "resist_mod": XP.asarray(rm),
            "resist_rounds": XP.asarray(rr)}


def with_base_res(state, actor=1, elem=0, val=20.0):
    res = np.asarray(state["res"]).copy()
    res[0, actor, elem] = val
    return {**state, "res": XP.asarray(res)}


class RateTests(unittest.TestCase):
    def test_rate_function_pins(self):
        # (10+bonus)/100, floored at 0, NO upper clip (w52-fix-pricing:
        # the preview at :87161 never clamps; the old 50% cap case
        # 70 -> 0.50 is superseded by the uncapped 0.80 below).
        cases = {-20.0: 0.0, 0.0: 0.10, 15.0: 0.25, 40.0: 0.50, 70.0: 0.80}
        for bonus, want in cases.items():
            got = float(np.asarray(erosion_rate(XP.asarray(bonus))))
            self.assertAlmostEqual(got, want, places=6, msg=f"bonus={bonus}")

    def test_rate_above_fifty_percent_uncapped_unverified_live(self):
        # Bonus >40 (rate above 50%) follows the uncapped preview.
        # unverified: server clip behaviour at bonus >40 -- needs a
        # live carrier with erosionPercentBonus >= 50 (SERVERCHECKLIST
        # row 11, NEEDS-LIVE); env books floor(loss * rate) uncapped
        # until then.
        for bonus, want in ((50.0, 0.60), (70.0, 0.80), (100.0, 1.10)):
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

    def test_huge_bonus_uncapped_eighty_percent(self):
        # Bonus 70 -> rate 80% uncapped: floor(100 * 0.80) = 80.
        # unverified: server behaviour above 50% rate (bonus >40)
        # needs live (SERVERCHECKLIST row 11, NEEDS-LIVE).
        spec, tables = board()
        state = with_bonus(initial_state(spec, tables, CFG), 70.0, 5.0)
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "erosion_total"), [0.0, 80.0])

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


class EffectiveBookingTests(unittest.TestCase):
    """Effective-resist booking (w52-fix-pricing, supersedes the
    w49-erosiontouch Touch rule): cast-site erosion books
    floor(loss * (10+bonus)/100) on the loss ACTUALLY booked -- the
    effective-resist (base + spell-granted buffs) pre-shield nominal,
    exactly the payout's own nominal less pool absorb. Both twins
    (team step / sequential step)."""

    def _one_hit(self, cfg=CFG, base_res=0.0, buff=0.0, shield=0.0,
                 bonus=0.0, dmg=100.0, extra=None, seed_erosion=0.0):
        extra = dict(extra or {})
        if shield:
            extra.setdefault("spell_shield", [[[0.0, 0.0], [0.0, 0.0]]])
        spec, tables = board(cfg=cfg, dmg=dmg, extra=extra)
        state = initial_state(spec, tables, cfg)
        if base_res:
            state = with_base_res(state, val=base_res)
        if buff:
            state = with_resist_mod(state, val=buff)
        if shield:
            state = {**state,
                     "shield": XP.asarray([[0.0, shield]], dtype="float32")}
        if bonus:
            state = with_bonus(state, bonus, 5.0)
        if seed_erosion:
            er = np.asarray(state["erosion_total"]).copy()
            er[0, 1] = seed_erosion
            state = {**state, "erosion_total": XP.asarray(er)}
        return step(state, acts(0, 1), tables, cfg)

    def test_shield_absorbing_all_still_erodes_full_nominal_amount(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                state = self._one_hit(cfg=cfg, shield=200.0)
                # 100 hit wholly soaked by the shield: no HP damage,
                # pool spent by 100, full nominal erodes
                # floor(100*0.1)=10 (cur then clamps to 990).
                self.assertEqual(row(state, "hp"), [1000.0, 990.0])
                self.assertEqual(row(state, "shield"), [0.0, 100.0])
                self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])

    def test_resist_buff_reduces_erosion_with_payout(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                # Base (equipment) resist 20 alone: payout 80, erosion
                # floor(80*0.1) = 8.
                plain = self._one_hit(cfg=cfg, base_res=20.0)
                self.assertEqual(row(plain, "hp"), [1000.0, 920.0])
                self.assertEqual(row(plain, "erosion_total"), [0.0, 8.0])
                # +30 spell-granted resist buff (effective 50): payout
                # drops to 50 and the booking follows the effective
                # loss: floor(50*0.1) = 5 (w52-fix-pricing; the old
                # base-resist pin read 8).
                buffed = self._one_hit(cfg=cfg, base_res=20.0, buff=30.0)
                self.assertEqual(row(buffed, "hp"), [1000.0, 950.0])
                self.assertEqual(row(buffed, "erosion_total"), [0.0, 5.0])
                # Unbuffed/unshielded baseline unchanged: 100 -> 10.
                base = self._one_hit(cfg=cfg)
                self.assertEqual(row(base, "hp"), [1000.0, 900.0])
                self.assertEqual(row(base, "erosion_total"), [0.0, 10.0])

    def test_buffed_and_shielded_erodes_effective_amount(self):
        # Effective loss 50 (base 20 + buff 30) soaked by a 200
        # shield: HP untouched by the hit, erosion floor(50*0.1)=5
        # lowers the ceiling to 995 and cur clamps there; shield
        # spent by the effective 50.
        state = self._one_hit(base_res=20.0, buff=30.0, shield=200.0)
        self.assertEqual(row(state, "hp"), [1000.0, 995.0])
        self.assertEqual(row(state, "shield"), [0.0, 150.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 5.0])

    def test_uncapped_bonus_books_effective_amount(self):
        # Bonus 70 -> rate 80% uncapped (unverified-live above 50%
        # rate, SERVERCHECKLIST row 11 NEEDS-LIVE); a +50 resist buff
        # cuts the effective loss to 50, booking floor(50*0.8) = 40.
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                state = self._one_hit(cfg=cfg, buff=50.0, bonus=70.0)
                self.assertEqual(row(state, "hp"), [1000.0, 950.0])
                self.assertEqual(row(state, "erosion_total"), [0.0, 40.0])

    def test_eroded_payout_booking_uses_effective_resist_payout_unchanged(self):
        # 1092-style payout: 50% of the seeded 200 eroded pool. Payout
        # keeps effective resist (buff 50 -> pays 50); its own erosion
        # booking follows the effective loss: floor(50*0.1) = +5 (the
        # old base-resist pin read +10 on the base-priced 100).
        extra = {
            "spell_eroded_pct": [[[50.0, 0.0], [50.0, 0.0]]],
            "spell_eroded_elem": [[[0.0, 0.0], [0.0, 0.0]]],
        }
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                state = self._one_hit(cfg=cfg, buff=50.0, dmg=0.0,
                                      extra=extra, seed_erosion=200.0)
                self.assertEqual(row(state, "erosion_total"), [0.0, 205.0])
                # HP: seeded eff-ceiling 800 caps cur at the direct
                # booking, then the 50 payout lands -> 750.
                self.assertEqual(row(state, "hp"), [1000.0, 750.0])

    def test_rule_cast_books_effective_pre_shield(self):
        # _rule_cast twin of the direct pins: a kind-0 rule board still
        # routes through the rule helper. Buff +50 cuts the effective
        # loss to 50; a 200 shield absorbs it whole; erosion books the
        # effective pre-shield nominal: floor(50*0.1) = 5, ceiling 995.
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                extra = {"spell_shield": [[[0.0, 0.0], [0.0, 0.0]]]}
                spec, tables = board(cfg=cfg, extra=extra)
                spec = {**spec,
                        "rule_kind": XP.zeros((1, 2), dtype=np.int32)}
                state = initial_state(spec, tables, cfg)
                state = {**state,
                         "shield": XP.asarray([[0.0, 200.0]],
                                              dtype="float32")}
                state = with_resist_mod(state, val=50.0)
                state = step(state, acts(0, 1), tables, cfg)
                self.assertEqual(row(state, "hp"), [1000.0, 995.0])
                self.assertEqual(row(state, "shield"), [0.0, 150.0])
                self.assertEqual(row(state, "erosion_total"), [0.0, 5.0])


class ErosionFloorTests(unittest.TestCase):
    """Touch floor (w49-erosiontouch): erosion NEVER kills. It can cut
    the effective max (and clamp current HP) even when a shield
    absorbs 100% of the hit, but eff-max floors at 1 and a living
    fighter's cur HP never drops below 1 from erosion -- a lethal
    damage hit is required to finish the target."""

    def _seeded(self, cfg, seed_erosion=990.0, hp1=5.0):
        extra = {"spell_shield": [[[0.0, 0.0], [0.0, 0.0]]]}
        # ap == cost so the sequential actor is done after one cast
        # (seq steps are per-cast while AP affords another).
        spec, tables = board(cfg=cfg, hp=(1000.0, hp1), ap=(3.0, 3.0),
                             ap_cost=3.0, dmg=100.0, extra=extra)
        state = initial_state(spec, tables, cfg)
        erosion = np.asarray(state["erosion_total"]).copy()
        erosion[0, 1] = seed_erosion
        state = {**state,
                 "erosion_total": XP.asarray(erosion),
                 "shield": XP.asarray([[0.0, 100.0]], dtype="float32")}
        return state, tables

    def test_full_shield_absorb_erodes_max_to_floor_one_alive(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                state, tables = self._seeded(cfg)
                # 100 hit wholly shield-absorbed (0 displayed damage):
                # erosion still books floor(100*0.1)=10 (+10 -> 1000
                # total), cutting eff-max 10 -> 1 and clamping cur
                # 5 -> 1. Target stands alive at 1/1, not dead.
                state = step(state, acts(0, 1), tables, cfg)
                self.assertEqual(row(state, "hp"), [1000.0, 1.0])
                self.assertEqual(row(state, "shield"), [0.0, 0.0])
                self.assertEqual(row(state, "erosion_total"),
                                 [0.0, 1000.0])
                self.assertTrue(bool(np.asarray(state["alive"])[0][1]))
                eff = float(np.asarray(_eff_max(
                    XP.asarray([[1000.0, 1000.0]], dtype="float32"),
                    XP.asarray(state["erosion_total"])))[0, 1])
                self.assertEqual(eff, 1.0)

    def test_one_damage_hit_after_floor_kills(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(CFG, sequential_casts=sequential)
                state, tables = self._seeded(cfg)
                state = step(state, acts(0, 1), tables, cfg)
                self.assertEqual(row(state, "hp"), [1000.0, 1.0])
                # Enemy passes; player lands a 1-damage hit (dmg=1
                # tables on the same state). That lethal hit -- not
                # erosion -- finishes the target at 1/1.
                state = step(state, acts(CFG.spells, 0), tables, cfg)
                kill_tables = dict(tables)
                dmg_arr = np.asarray(tables["spell_damage"]).copy()
                dmg_arr[0, :, 0] = 1.0
                kill_tables["spell_damage"] = XP.asarray(dmg_arr)
                state = step(state, acts(0, 1), kill_tables, cfg)
                self.assertEqual(row(state, "hp"), [1000.0, 0.0])
                self.assertFalse(bool(np.asarray(state["alive"])[0][1]))
                # Killing blow books floor(1 * 0.1) = 0 erosion
                # (w52-fix-pricing per-hit floor; was a fractional 0.1).
                self.assertAlmostEqual(row(state, "erosion_total")[1],
                                       1000.0, places=3)

    def test_erosion_total_past_base_still_floors_at_one(self):
        # Seeded already past the base max: eff-max stays floored at
        # 1 (never 0), a shield-absorbed hit books on top without
        # killing, and cur stays clamped at the floored 1.
        cfg = CFG
        state, tables = self._seeded(cfg, seed_erosion=1500.0, hp1=3.0)
        state = step(state, acts(0, 1), tables, cfg)
        self.assertEqual(row(state, "hp"), [1000.0, 1.0])
        self.assertTrue(bool(np.asarray(state["alive"])[0][1]))
        self.assertEqual(row(state, "erosion_total"), [0.0, 1510.0])


class AbsorbTests(unittest.TestCase):
    def test_shield_absorbed_portion_erodes_in_full(self):
        # w49-fidelity1 booking change: erosion books the post-resist
        # PRE-shield nominal (client script.js:87163), so the shield-
        # absorbed share erodes too (pre-change pin booked only the
        # 60 HP-bound loss -> 6.0).
        extra = {"spell_shield": [[[0.0, 0.0], [0.0, 0.0]]]}
        spec, tables = board(extra=extra)
        state = initial_state(spec, tables, CFG)
        state = {**state,
                 "shield": XP.asarray([[0.0, 40.0]], dtype="float32")}
        state = step(state, acts(0, 1), tables, CFG)
        # 100 hit, 40 shielded: 60 reaches HP, but 10% of the full
        # pre-shield 100 erodes.
        self.assertEqual(row(state, "hp"), [1000.0, 940.0])
        self.assertEqual(row(state, "shield"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])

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

    def test_start_of_turn_tick_erodes_pre_shield_nominal(self):
        # Fidelity1 booking point at the TB site: a 100 tick against a
        # 40 shield books erosion on the full pre-shield 100 (HP loss
        # is only 60 after absorption).
        extra = {
            "spell_triggered_start_of_turn": [[[100.0, 0.0], [100.0, 0.0]]],
            "spell_duration": [[[2.0, 0.0], [2.0, 0.0]]],
            "spell_shield": [[[0.0, 0.0], [0.0, 0.0]]],
        }
        spec, tables = board(dmg=0.0, extra=extra)
        state = initial_state(spec, tables, CFG)
        state = {**state,
                 "shield": XP.asarray([[0.0, 40.0]], dtype="float32")}
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(row(state, "hp"), [1000.0, 940.0])
        self.assertEqual(row(state, "shield"), [0.0, 0.0])
        self.assertEqual(row(state, "erosion_total"), [0.0, 10.0])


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


class EffectiveRewardTests(unittest.TestCase):
    """Cap-draw partial credit reads EFFECTIVE denominators
    (`w49-erosionvalue`): per fighter `max(base_max - erosion_total,
    1)`, pooled per team summed-HP / summed-effective-max exactly as
    the base-max fractions pooled before. Gate-off/absent erosion is
    the legacy fraction bit for bit; wins, deaths, mutual death and
    unfinished endings keep env semantics."""

    BASE = [460.0, 460.0]

    def _shaped(self, winner, acting, hp, erosion=None, cfg=CFG,
                max_hp=None):
        out = train.shaped_terminal_reward(
            np.array([[winner]]), np.array([[acting]]),
            np.array([hp], dtype=np.float32), cfg,
            final_max_hp=(None if max_hp is None else
                          np.array([max_hp], dtype=np.float32)),
            final_erosion_total=(None if erosion is None else
                                 np.array([erosion], dtype=np.float32)))
        return float(np.asarray(out).reshape(-1)[0])

    def test_cap_draw_fractions_use_effective_denominators(self):
        # Task numbers: enemy base 460, erosion 230 -> eff 230, enemy
        # HP clamped at that ceiling (230). Player 115/460 = 0.25.
        # Eroded: clamp(0.25 - 230/230) = -0.75. No erosion:
        # clamp(0.25 - 230/460) = -0.25 (the old base-max pin).
        eroded = self._shaped(2, 0, [115, 230], [0, 230], max_hp=self.BASE)
        plain = self._shaped(2, 0, [115, 230], [0, 0], max_hp=self.BASE)
        self.assertAlmostEqual(eroded, -0.75, places=6)
        self.assertAlmostEqual(plain, -0.25, places=6)
        self.assertNotEqual(eroded, plain)
        # Player-side erosion moves the acting fraction the same way:
        # clamp(115/230 - 230/460) = 0 eroded vs -0.25 base.
        self.assertAlmostEqual(
            0.0, self._shaped(2, 0, [115, 230], [230, 0],
                              max_hp=self.BASE), places=6)
        # Acting team 1 mirrors on effective fractions: enemy
        # 115/230 = 0.5 vs player 345/460 = 0.75 -> -0.25 eroded,
        # vs clamp(115/460 - 0.75) = -0.5 on base denominators.
        self.assertAlmostEqual(
            -0.25, self._shaped(2, 1, [345, 115], [0, 230],
                                max_hp=self.BASE), places=6)
        self.assertAlmostEqual(
            -0.5, self._shaped(2, 1, [345, 115], [0, 0],
                               max_hp=self.BASE), places=6)

    def test_effective_denominator_floors_at_one(self):
        # Over-erosion past base: eff = max(460 - 530, 1) = 1, and a
        # fighter clamped at that ceiling (hp 1) reads frac 1.0.
        self.assertAlmostEqual(
            -0.75, self._shaped(2, 0, [115, 1], [0, 530],
                                max_hp=self.BASE), places=6)
        np.testing.assert_allclose(
            np.asarray(train._effective_max_hp(
                np.array(self.BASE, dtype=np.float32),
                np.array([0.0, 230.0], dtype=np.float32), CFG)),
            [460.0, 230.0])

    def test_erosion_false_and_absent_keep_legacy_pins(self):
        cfg_off = replace(CFG, erosion=False)
        # Gate off ignores a carried erosion array entirely...
        self.assertAlmostEqual(
            -0.25, self._shaped(2, 0, [115, 230], [0, 230], cfg=cfg_off,
                                max_hp=self.BASE), places=6)
        # ...absent erosion (legacy state/traj) is base verbatim...
        self.assertAlmostEqual(
            -0.25, self._shaped(2, 0, [115, 230], None,
                                max_hp=self.BASE), places=6)
        # ...and no max HP at all keeps the flat legacy -1 even when
        # erosion is supplied.
        self.assertEqual(
            -1.0, self._shaped(2, 0, [115, 230], [0, 230], max_hp=None))

    def test_win_death_mutual_unfinished_unchanged_by_erosion(self):
        ero = [0, 230]
        self.assertEqual(1.0, self._shaped(0, 0, [80, 0], ero,
                                           max_hp=self.BASE))
        self.assertEqual(-1.0, self._shaped(1, 0, [0, 20], ero,
                                            max_hp=self.BASE))
        self.assertEqual(1.0, self._shaped(1, 1, [0, 20], ero,
                                           max_hp=self.BASE))
        self.assertEqual(0.0, self._shaped(2, 0, [0, 0], ero,
                                           max_hp=self.BASE))
        self.assertEqual(-1.0, self._shaped(-1, 0, [80, 230], ero,
                                            max_hp=self.BASE))

    def test_stamp_final_producer_fields(self):
        state = {
            "winner": np.array([2], dtype=np.int32),
            "hp": np.array([[115.0, 230.0]], dtype=np.float32),
            "max_hp": np.array([self.BASE], dtype=np.float32),
            "round": np.array([16], dtype=np.int32),
            "erosion_total": np.array([[0.0, 230.0]], dtype=np.float32),
        }
        out = train._stamp_final({}, state, CFG)
        # Base max stays the snapshot field; erosion rides alongside
        # and consumers derive the effective denominator from it.
        np.testing.assert_array_equal(np.asarray(out["final_max_hp"]),
                                      np.asarray(state["max_hp"]))
        np.testing.assert_array_equal(
            np.asarray(out["final_erosion_total"]),
            np.asarray(state["erosion_total"]))
        # Gate off stamps no erosion key (mirroring env), and a
        # legacy state without erosion_total stamps none either.
        self.assertNotIn("final_erosion_total",
                         train._stamp_final({}, state,
                                            replace(CFG, erosion=False)))
        legacy = {k: v for k, v in state.items() if k != "erosion_total"}
        self.assertNotIn("final_erosion_total",
                         train._stamp_final({}, legacy, CFG))

    def _traj_fields(self, shape_tail):
        T, B, N = shape_tail
        return {
            "obs": np.zeros((T, B, 4)), "glob": np.zeros((T, B, 2)),
            "amask": np.zeros((T, B, N)),
            "move": np.zeros((T, B), dtype=np.int32),
            "spell": np.zeros((T, B), dtype=np.int32),
            "target": np.zeros((T, B), dtype=np.int32),
            "logp": np.zeros((T, B)), "value": np.zeros((T, B)),
            "move_mask": np.zeros((T, B, 3), dtype=bool),
            "spell_mask": np.zeros((T, B, 3), dtype=bool),
            "target_mask": np.zeros((T, B, N), dtype=bool),
            "actor_mask": np.ones((T, B, N), dtype=bool),
            "team": np.zeros((T, B), dtype=np.int32),
            "learned": np.ones((T, B), dtype=bool),
            "done_before": np.zeros((T, B), dtype=bool),
        }

    def test_prepare_batch_single_device_branch_threads_erosion(self):
        T, B, N = 2, 3, 2
        traj = self._traj_fields((T, B, N))
        traj.update({
            "winner": np.array([2, 2, 0], dtype=np.int32),
            "final_hp": np.array([
                [115.0, 230.0],   # cap, erosion below -> -0.75
                [115.0, 230.0],   # cap, no erosion -> -0.25
                [10.0, 0.0],      # player win -> +1
            ], dtype=np.float32),
            "final_max_hp": np.array([self.BASE] * B, dtype=np.float32),
            "final_erosion_total": np.array([
                [0.0, 230.0], [0.0, 0.0], [0.0, 230.0],
            ], dtype=np.float32),
        })
        batch = train.prepare_batch(traj, CFG)
        self.assertNotIn("final_erosion_total", batch)
        self.assertNotIn("final_max_hp", batch)
        ret = np.asarray(batch["ret"]).reshape(T, B)
        np.testing.assert_allclose(
            ret, np.array([[-0.75, -0.25, 1.0]] * T), atol=1e-6)

    def test_prepare_batch_pmap_branch_threads_erosion(self):
        D, T, B, N = 2, 2, 2, 2
        traj = {k: np.broadcast_to(v[None], (D,) + v.shape).copy()
                for k, v in self._traj_fields((T, B, N)).items()}
        traj.update({
            "winner": np.array([[2, 2], [0, 2]], dtype=np.int32),
            "final_hp": np.array([
                [[115.0, 230.0], [115.0, 230.0]],   # cap+ero, cap plain
                [[10.0, 0.0], [0.0, 0.0]],          # win, mutual death
            ], dtype=np.float32),
            "final_max_hp": np.array([[self.BASE, self.BASE]] * D,
                                     dtype=np.float32),
            "final_erosion_total": np.array([
                [[0.0, 230.0], [0.0, 0.0]],
                [[0.0, 230.0], [0.0, 230.0]],
            ], dtype=np.float32),
        })
        batch = train.prepare_batch(traj, CFG)
        self.assertNotIn("final_erosion_total", batch)
        ret = np.asarray(batch["ret"]).reshape(D, T * B)
        np.testing.assert_allclose(ret, np.array([
            [-0.75, -0.25, -0.75, -0.25],
            [1.0, 0.0, 1.0, 0.0],
        ]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
