"""w52-fix-pricing: proven damage-pricing divergences (damage audit
(b)(d)(i)(j) + extras, heal audit (b)(g), SERVERCHECKLIST rows 8/10/11).

Client sources (beautified/script.js):
  * `d` helper :86720-29 (stat/statBonus/combo zeroed under
    ignoreStats; baseDamageBonus pre-add has no env channel -- audit
    (b) residual), `_computeDamage` :87044-65 (NO_BOOST ->
    ignoreCasterStats :87072, zeroing :87088; MP_BASED R applied
    after resist :87160; erosion accrual :87163), steal
    extraMultiplier .5 :86825-27, healBonus after floor :86856,
    dispatch 90 :86592/:86857.
  * Id sets extracted from the bundle :66863 this session:
    MP_BASED_DAMAGE = 1012-1016, NO_BOOST = {144, 82, 407} (3 ids;
    damage-side {144, 82}); verified in MechanicsSetTests below.

Pins: MP_BASED ratio 1 vs 1/2 (helper staging + seq/team steps),
NO_BOOST ignores power+fixed, steal 82 halved+truncated while
91-style steals keep power, erosion floor-per-hit (bonus 0 and >0,
upper clip removed, base-resist repricing gone), heals_flat
single-pay, effect-90 dispatch heal = pct * caster current HP.
Crit runtime is untouched (owner-deferred).
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (
    Config, _erode_at, _erode_vec, _price_mp_damage, erosion_rate,
    initial_state, step,
)
from combat.encounter.mechanics import (
    MP_BASED_ELEMENTS, NO_BOOST_EFFECTS, dispatch_heal_columns_for_effects,
    mp_based_columns_for_effects, no_boost_columns_for_effects,
)

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
             casts_per_turn=1)
SEQ = replace(CFG, sequential_casts=True)


def board(cfg=CFG, dmg=100.0, heal=0.0, power=0.0, res=None,
          hp=(1000.0, 1000.0), ally=False, extra_tables=None,
          extra_spec=None, elem=0):
    """1v1 board in the test_damageorder shape; extra_tables values are
    scalars stamped on spell slot 0 of BOTH actors (or full arrays)."""
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": (XP.asarray(power, dtype="float32")
                  if isinstance(power, (list, tuple)) or hasattr(power, "shape")
                  else XP.asarray([[power, power]], dtype="float32")),
        "res": XP.zeros((1, 2, 5)) if res is None else XP.asarray(res, dtype="float32"),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    spec.update(extra_spec or {})

    def both(v0, v1, dtype="float32"):
        return XP.asarray([[[v0, v1], [v0, v1]]], dtype=dtype)

    def tab0(v, dtype="float32"):
        arr = np.zeros((1, 2, 2), dtype=np.dtype(dtype))
        arr[:, :, 0] = v
        return XP.asarray(arr)

    tables = {
        "spell_ap": both(3.0, 3.0),
        "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0),
        "spell_damage": both(dmg, dmg),
        "spell_heal": both(heal, heal),
        "spell_element": both(elem, elem, "int32"),
        "spell_ally": both(ally, ally, "bool"),
    }
    for key, value in (extra_tables or {}).items():
        tables[key] = value if hasattr(value, "shape") else tab0(value)
    return spec, tables


def acts(spell, target):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def hp_row(state):
    return np.asarray(state["hp"])[0].tolist()


def set_mp(state, actor0_mp):
    mp = np.asarray(state["mp"]).copy()
    mp[0, 0] = actor0_mp
    return {**state, "mp": XP.asarray(mp)}


class MechanicsSetTests(unittest.TestCase):
    """Id sets extracted from script.js:66863 (this session), not
    transcribed from the audit: NO_BOOST holds exactly 3 ids."""

    def test_extracted_sets(self):
        self.assertEqual(NO_BOOST_EFFECTS, frozenset({144, 82, 407}))
        self.assertEqual(set(MP_BASED_ELEMENTS), {1012, 1013, 1014, 1015, 1016})
        # env order neutral0 earth1 fire2 water3 air4
        self.assertEqual(MP_BASED_ELEMENTS[1016], 1)   # earth
        self.assertEqual(MP_BASED_ELEMENTS[1013], 4)   # air

    def test_mp_based_columns(self):
        out = mp_based_columns_for_effects(
            [{"effectId": 1016, "diceNum": 191, "diceSide": 210, "value": 0}])
        self.assertEqual(out, {"mp_damage": 200.5, "mp_damage_elem": 1.0})
        out = mp_based_columns_for_effects(
            [{"effect_id": 1012, "dice_num": 61, "dice_side": 70, "value": 0}])
        self.assertEqual(out["mp_damage"], 65.5)
        self.assertEqual(out["mp_damage_elem"], 0.0)

    def test_no_boost_columns(self):
        nb = lambda eid: no_boost_columns_for_effects([{"effectId": eid}])
        self.assertEqual(nb(144), {"no_boost": 1.0, "steal_no_boost": 0.0})
        self.assertEqual(nb(82), {"no_boost": 1.0, "steal_no_boost": 1.0})
        # 407 is heal-side: the client heal path scales it (audit (b)#4).
        self.assertEqual(nb(407), {"no_boost": 0.0, "steal_no_boost": 0.0})
        # 1201 is NOT in the extracted NO_BOOST table despite its name.
        self.assertEqual(nb(1201), {"no_boost": 0.0, "steal_no_boost": 0.0})
        self.assertEqual(nb(95), {"no_boost": 0.0, "steal_no_boost": 0.0})

    def test_dispatch_columns_sum_dice_num(self):
        out = dispatch_heal_columns_for_effects([
            {"effectId": 90, "diceNum": 200, "diceSide": 0, "value": 0},
            {"effectId": 90, "diceNum": 50, "diceSide": 0, "value": 0}])
        self.assertEqual(out, {"heal_dispatch_pct": 250.0})


class MpBasedHelperTests(unittest.TestCase):
    def test_staging_ratio_1_vs_half(self):
        # base 100, power +10: S1 floor(110)=110; flat 10 pre-resist;
        # res 20: 100*0.8=80 at R=1, 40 at R=1/2 (client :87160-63).
        full = float(np.asarray(_price_mp_damage(
            XP.asarray(100.0), XP.asarray(10.0), XP.asarray(20.0),
            flat=XP.asarray(10.0), mp_ratio=XP.asarray(1.0))))
        half = float(np.asarray(_price_mp_damage(
            XP.asarray(100.0), XP.asarray(10.0), XP.asarray(20.0),
            flat=XP.asarray(10.0), mp_ratio=XP.asarray(0.5))))
        self.assertEqual((full, half), (80.0, 40.0))

    def test_audit_hand_check_1169(self):
        # Damage audit (j): EV 200.5 @1650% -> S1 3508; R=2/6 -> 1169.
        got = float(np.asarray(_price_mp_damage(
            XP.asarray(200.5), XP.asarray(1650.0), XP.asarray(0.0),
            mp_ratio=XP.asarray(2.0 / 6.0))))
        self.assertEqual(got, 1169.0)


class MpBasedStepTests(unittest.TestCase):
    def _board(self, cfg):
        return board(cfg=cfg, dmg=0.0, extra_tables={
            "spell_mp_damage": 100.0, "spell_mp_damage_elem": 1.0})

    def test_seq_full_mp_ratio_1(self):
        spec, tables = self._board(SEQ)
        state = step(initial_state(spec, tables, SEQ), acts(0, 1),
                     tables, SEQ)
        self.assertEqual(hp_row(state), [1000.0, 900.0])

    def test_seq_half_mp_ratio_half(self):
        # Current-vs-turn-start server source is NEEDS-LIVE (row 8);
        # env reads the pre-spend MP at pricing (see MP_BASED_TABLES).
        spec, tables = self._board(SEQ)
        state = set_mp(initial_state(spec, tables, SEQ), 3.0)
        state = step(state, acts(0, 1), tables, SEQ)
        self.assertEqual(hp_row(state), [1000.0, 950.0])

    def test_team_full_mp_ratio_1(self):
        spec, tables = self._board(CFG)
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        self.assertEqual(hp_row(state), [1000.0, 900.0])


class NoBoostTests(unittest.TestCase):
    def test_row_ignores_power_and_fixed_flat(self):
        # NO_BOOST table present, flag 1: main line at power 0, the
        # regime fixed flat (50) zeroed too -> exactly the base 100.
        spec, tables = board(
            dmg=100.0, power=[[100.0, 0.0]],
            extra_tables={"spell_no_boost": 1.0},
            extra_spec={"fixed_damage": XP.asarray([[50.0, 0.0]],
                                                   dtype="float32")})
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        self.assertEqual(hp_row(state), [1000.0, 900.0])

    def test_control_without_table_pays_power_and_fixed(self):
        # Same board, no spell_no_boost table: floor(100*2)+50 = 250.
        spec, tables = board(
            dmg=100.0, power=[[100.0, 0.0]],
            extra_spec={"fixed_damage": XP.asarray([[50.0, 0.0]],
                                                   dtype="float32")})
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        self.assertEqual(hp_row(state), [1000.0, 750.0])


class StealTests(unittest.TestCase):
    def _run(self, steal_no_boost):
        spec, tables = board(
            dmg=0.0, power=[[100.0, 0.0]], hp=(500.0, 1000.0),
            extra_tables={"spell_steal_damage": 21.0,
                          "spell_steal_element": 0.0,
                          "spell_steal_no_boost": steal_no_boost})
        return step(initial_state(spec, tables, CFG), acts(0, 1),
                    tables, CFG)

    def test_steal82_halved_truncated_ignore_stats(self):
        # 82: power ignored -> S1 21, efficiency 50% trunc -> 10
        # (client :86825-27 halving at S2/S3, NO_BOOST :87072).
        state = self._run(1.0)
        self.assertEqual(hp_row(state), [510.0, 1000.0])

    def test_steal91style_keeps_power(self):
        # 91-95 shape: S1 floor(21*2)=42, halved trunc 21.
        state = self._run(0.0)
        self.assertEqual(hp_row(state), [521.0, 1000.0])


class ErosionTests(unittest.TestCase):
    def test_rate_uncapped_above_floored_at_zero(self):
        cases = {-20.0: 0.0, 0.0: 0.10, 15.0: 0.25, 40.0: 0.50, 70.0: 0.80}
        for bonus, want in cases.items():
            got = float(np.asarray(erosion_rate(XP.asarray(bonus))))
            self.assertAlmostEqual(got, want, places=6, msg=f"bonus={bonus}")

    def test_floor_per_hit_bonus0_47_to_4(self):
        # SERVERCHECKLIST row 10 fit: floor(47*0.1) = 4 (not 4.7).
        eroded = XP.zeros((1, 2))
        out = _erode_at(eroded, XP.zeros((1, 2)), XP.asarray([0]),
                        XP.asarray([1]), XP.asarray(47.0))
        self.assertEqual(float(np.asarray(out)[0, 1]), 4.0)

    def test_floor_per_hit_bonus_positive(self):
        eroded = XP.zeros((1, 2))
        bonus = XP.asarray([[0.0, 15.0]])
        out = _erode_at(eroded, bonus, XP.asarray([0]),
                        XP.asarray([1]), XP.asarray(47.0))
        self.assertEqual(float(np.asarray(out)[0, 1]), 11.0)  # floor(47*.25)
        # Bonus 70: rate 80% uncapped (row 11 clip question NEEDS-LIVE).
        out = _erode_vec(XP.zeros((1, 2)), XP.asarray([[70.0, 0.0]]),
                         XP.asarray([[100.0, 47.0]]))
        self.assertEqual(np.asarray(out)[0].tolist(), [80.0, 4.0])

    def test_step_books_effective_loss_not_base_resist(self):
        # Base res 20 + resist buff 30 (effective 50): payout 50,
        # erosion floor(50*0.1)=5 -- the w49 base-resist twin booked 8.
        res = np.zeros((1, 2, 5), dtype=np.float32)
        res[0, 1, 0] = 20.0
        spec, tables = board(dmg=100.0, res=res)
        state = initial_state(spec, tables, CFG)
        rm = np.zeros((1, 2, 5), dtype=np.float32)
        rm[0, 1, 0] = 30.0
        state = {**state,
                 "resist_mod": XP.asarray(rm),
                 "resist_rounds": XP.asarray([[0.0, -1.0]], dtype="float32")}
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual(hp_row(state), [1000.0, 950.0])
        self.assertEqual(np.asarray(state["erosion_total"])[0].tolist(),
                         [0.0, 5.0])


class HealsFlatTests(unittest.TestCase):
    def _run(self, with_bonus_table):
        power = np.zeros((1, 2, 5), dtype=np.float32)
        power[0, 0, 2] = 100.0  # fire slot: routed stat 100 - slot0 0
        extra = {"spell_heal_elem": 2.0, "spell_heal_pct": 0.0}
        if with_bonus_table:
            extra["spell_heal_bonus"] = 50.0
        spec, tables = board(
            heal=100.0, power=power, hp=(500.0, 1000.0), ally=True,
            extra_tables=extra,
            extra_spec={"heals": XP.asarray([[50.0, 0.0]], dtype="float32")})
        return step(initial_state(spec, tables, CFG), acts(0, 0),
                    tables, CFG)

    def test_bonus_table_and_regime_flat_pay_once(self):
        # Routed: floor(100*2) + healBonus 50 = 250; the regime `heals`
        # 50 (same client healBonus, :86856) must NOT add a second 50.
        state = self._run(with_bonus_table=True)
        self.assertEqual(hp_row(state), [750.0, 1000.0])

    def test_regime_flat_still_pays_without_bonus_table(self):
        # No spell_heal_bonus table: routed 200 + regime 50 = 250.
        state = self._run(with_bonus_table=False)
        self.assertEqual(hp_row(state), [750.0, 1000.0])


class DispatchHealTests(unittest.TestCase):
    def test_effect90_heals_pct_of_caster_current_hp(self):
        # 20% of caster current 500 = 100 (client :86592/:86857).
        spec, tables = board(heal=0.0, hp=(500.0, 1000.0), ally=True,
                             extra_tables={"spell_heal_dispatch_pct": 20.0})
        state = step(initial_state(spec, tables, CFG), acts(0, 0),
                     tables, CFG)
        self.assertEqual(hp_row(state), [600.0, 1000.0])

    def test_no_table_no_dispatch_heal(self):
        spec, tables = board(heal=0.0, hp=(500.0, 1000.0), ally=True)
        state = step(initial_state(spec, tables, CFG), acts(0, 0),
                     tables, CFG)
        self.assertEqual(hp_row(state), [500.0, 1000.0])


if __name__ == "__main__":
    unittest.main()
