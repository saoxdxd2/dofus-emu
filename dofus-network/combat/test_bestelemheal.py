"""Best-element 1200 damage + damage-type heal routing (w49 bestelemheal).

Census families #3/#1 (effectfamilies REPORT.md): effect 1200 priced
zero in every legacy path; heals all scaled on the fire/intelligence
slot. Client truth (beautified/script.js): best element = argmax over
(str, int, chance, agi) stat+bonus iterated earth->fire->water->air
with strict `>` and the element damage bonus as tie-break
(:66529-33; env carries no separate damage-bonus channel, so equal
power slots keep the incumbent -- earth on a full tie). Heals route by
the heal effect's element stat with `max(0, stat+bonus)`
(:86832-55), plus flat healBonus when the base is positive and the
1109 term `floor(pct * target_effective_max / 100)` (:86592, :86857).

Presence-gated: no `spell_best_damage` / heal-route tables, no routing
-- legacy boards play bit-identical (1200 zero, fire-slot heals).
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, _best_element, _heal_routed_power,
                                  initial_state, observe, step)
from combat.encounter.live_adapter import (BEST_DAMAGE_EFFECT_ID,
                                           EFFECT_ELEMENT, HEAL_EFFECTS,
                                           _apply_family_columns,
                                           _best_component,
                                           _heal_routing_component,
                                           expected_damage)

CFG = Config(allies=1, enemies=1, spells=3, max_rounds=16, max_dist=12,
             casts_per_turn=1)

# Slot defaults: 0 = best-element damage, 1 = heal, 2 = pct heal.
def _slot(**kw):
    base = {"damage": 0.0, "heal": 0.0, "element": 0, "ally": False,
            "ap": 3.0}
    base.update(kw)
    return base


def board(power=None, res=None, hp=(1000.0, 1000.0),
          max_hp=(1000.0, 1000.0), spells=None, extra=None, cfg=CFG):
    """1v1 board. `power`: scalar (both actors) or [2,5] list. `res`:
    [2,5] list. `spells`: 3 slot dicts (see `_slot`). `extra`: raw
    table arrays keyed by table name (each [1,2,3] nested)."""
    spells = spells or [_slot(), _slot(ally=True), _slot(ally=True)]
    if power is None:
        power_arr = XP.zeros((1, 2))
    elif np.asarray(power).ndim == 0:
        power_arr = XP.full((1, 2), float(power), dtype="float32")
    elif np.asarray(power).ndim == 1:
        power_arr = XP.asarray([list(power)], dtype="float32")
    else:
        power_arr = XP.asarray([list(map(list, power))], dtype="float32")
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([list(max_hp)], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": power_arr,
        "res": XP.asarray([list(map(list, res))], dtype="float32")
        if res is not None else XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(key, dtype="float32"):
        vals = [s[key] for s in spells]
        return XP.asarray([[vals, vals]], dtype=dtype)

    tables = {
        "spell_ap": both("ap"),
        "spell_rmin": XP.asarray([[[1.0] * 3, [1.0] * 3]], dtype="float32"),
        "spell_rmax": XP.asarray([[[6.0] * 3, [6.0] * 3]], dtype="float32"),
        "spell_damage": both("damage"),
        "spell_heal": both("heal"),
        "spell_element": both("element", "int32"),
        "spell_ally": both("ally", "bool"),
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


def route_tables(heal_elem=(2, 2, 2), heal_pct=(0.0, 0.0, 0.0),
                 heal_bonus=(0.0, 0.0, 0.0), best_damage=(0.0, 0.0, 0.0)):
    def mk(vals):
        return [[[float(v) for v in vals]] * 2]
    return {
        "spell_heal_elem": mk(heal_elem),
        "spell_heal_pct": mk(heal_pct),
        "spell_heal_bonus": mk(heal_bonus),
        "spell_best_damage": mk(best_damage),
    }


# power vectors in env order (neutral, earth, fire, water, air)
STR_MAX = [0.0, 800.0, 100.0, 100.0, 100.0]
INT_MAX = [0.0, 100.0, 800.0, 100.0, 100.0]
ZERO5 = [0.0] * 5
HEAL_POW = [0.0, 0.0, 100.0, 300.0, 50.0]  # fire100 water300 air50


class BestElementUnitTests(unittest.TestCase):
    def test_argmax_profiles_and_ties(self):
        cases = [
            (STR_MAX, 1), (INT_MAX, 2),
            ([0.0, 100.0, 100.0, 900.0, 100.0], 3),
            ([0.0, 100.0, 100.0, 100.0, 900.0], 4),
            ([0.0, 500.0, 500.0, 500.0, 500.0], 1),   # full tie -> earth
            ([0.0, 500.0, 500.0, 0.0, 0.0], 1),       # earth/fire tie -> earth
            ([0.0, 0.0, 500.0, 500.0, 0.0], 2),       # fire/water tie -> fire
        ]
        for vec, want in cases:
            got = int(np.asarray(_best_element(XP.asarray([vec], dtype="float32")))[0])
            self.assertEqual(want, got, msg=f"vec={vec}")

    def test_scalar_omni_picks_earth(self):
        got = _best_element(XP.asarray([150.0]))
        self.assertEqual([1], np.asarray(got).tolist())

    def test_heal_routed_power_codes(self):
        vec = XP.asarray([HEAL_POW], dtype="float32")
        cases = {0: 100.0, 1: 0.0, 2: 100.0, 3: 300.0, 4: 50.0, 6: 0.0}
        for code, want in cases.items():
            got = _heal_routed_power(vec, XP.asarray([code], dtype="int32"))
            self.assertAlmostEqual(want, float(np.asarray(got)[0]),
                                   msg=f"code={code}")
        # best (5) under HEAL_POW -> water slot (300 is the max)
        got = _heal_routed_power(vec, XP.asarray([5], dtype="int32"))
        self.assertAlmostEqual(300.0, float(np.asarray(got)[0]))


class BestDamageEnvTests(unittest.TestCase):
    def _cast_best(self, power, res_tgt):
        spells = [_slot(), _slot(ally=True), _slot(ally=True)]
        extra = route_tables(best_damage=(100.0, 0.0, 0.0))
        spec, tables = board(power=[power, ZERO5],
                             res=[ZERO5, res_tgt], spells=spells,
                             extra=extra)
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        return row(state, "hp")

    def test_str_max_pays_earth_resist(self):
        # floor(100 * 9.0 * (100-50)/100) = 450 earth damage.
        res = [0.0, 50.0, 0.0, 0.0, 0.0]
        self.assertEqual([1000.0, 550.0], self._cast_best(STR_MAX, res))

    def test_int_max_pays_fire_resist(self):
        res = [0.0, 0.0, 50.0, 0.0, 0.0]
        self.assertEqual([1000.0, 550.0], self._cast_best(INT_MAX, res))

    def test_tie_pays_earth(self):
        res = [0.0, 50.0, 0.0, 0.0, 0.0]
        tie = [0.0, 500.0, 500.0, 500.0, 500.0]
        # floor(100 * 6.0 * 0.5) = 300
        self.assertEqual([1000.0, 700.0], self._cast_best(tie, res))

    def test_scalar_omni_pays_earth(self):
        spells = [_slot(), _slot(ally=True), _slot(ally=True)]
        extra = route_tables(best_damage=(100.0, 0.0, 0.0))
        res = [ZERO5, [0.0, 50.0, 0.0, 0.0, 0.0]]
        spec, tables = board(power=100.0, res=res, spells=spells, extra=extra)
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        self.assertEqual([1000.0, 900.0], row(state, "hp"))

    def test_best_stacks_on_own_element_damage(self):
        spells = [_slot(damage=50.0, element=2), _slot(ally=True),
                  _slot(ally=True)]
        extra = route_tables(best_damage=(100.0, 0.0, 0.0))
        spec, tables = board(power=[INT_MAX, ZERO5],
                             res=[ZERO5, ZERO5], hp=(3000.0, 3000.0),
                             max_hp=(3000.0, 3000.0), spells=spells,
                             extra=extra)
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        # fire scalar floor(50*9)=450 + best floor(100*9)=900
        self.assertEqual([3000.0, 1650.0], row(state, "hp"))

    def test_legacy_no_table_zero_damage(self):
        # No best table: a 1200-shaped slot (damage 0) deals nothing.
        spec, tables = board(power=[STR_MAX, ZERO5])
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        self.assertEqual([1000.0, 1000.0], row(state, "hp"))

    def test_table_present_zero_is_legacy(self):
        self.assertEqual([1000.0, 1000.0], self._cast_best_zero())

    def _cast_best_zero(self):
        spells = [_slot(), _slot(ally=True), _slot(ally=True)]
        extra = route_tables(best_damage=(0.0, 0.0, 0.0))
        spec, tables = board(power=[STR_MAX, ZERO5], spells=spells,
                             extra=extra)
        state = step(initial_state(spec, tables, CFG), acts(0, 1),
                     tables, CFG)
        return row(state, "hp")


class HealRoutingEnvTests(unittest.TestCase):
    def _board(self, heal_elem, heal_pct=(0.0, 0.0, 0.0),
               heal_bonus=(0.0, 0.0, 0.0), power=None,
               hp=(500.0, 1000.0), max_hp=(5000.0, 1000.0), base=100.0):
        spells = [_slot(), _slot(heal=base, ally=True),
                  _slot(heal=0.0, ally=True)]
        extra = route_tables(heal_elem=heal_elem, heal_pct=heal_pct,
                             heal_bonus=heal_bonus)
        return board(power=[power or HEAL_POW, ZERO5], hp=hp,
                     max_hp=max_hp, spells=spells, extra=extra)

    def _heal_self(self, spec_tables):
        spec, tables = spec_tables
        state = step(initial_state(spec, tables, CFG), acts(1, 0),
                     tables, CFG)
        return row(state, "hp")[0]

    def test_water_heal_scales_on_chance_slot(self):
        # floor(100 * 4.0) + 10 bonus = 410
        got = self._heal_self(self._board((2, 3, 2),
                                          heal_bonus=(0.0, 10.0, 0.0)))
        self.assertEqual(910.0, got)

    def test_fire_heal_scales_on_int_slot(self):
        got = self._heal_self(self._board((2, 2, 2),
                                          heal_bonus=(0.0, 10.0, 0.0)))
        self.assertEqual(710.0, got)  # 200 + 10

    def test_neutral_heal_defaults_to_int(self):
        got = self._heal_self(self._board((2, 0, 2),
                                          heal_bonus=(0.0, 10.0, 0.0)))
        self.assertEqual(710.0, got)

    def test_without_boost_heal_is_flat_plus_bonus(self):
        got = self._heal_self(self._board((2, 6, 2),
                                          heal_bonus=(0.0, 10.0, 0.0)))
        self.assertEqual(610.0, got)  # 100 + 10

    def test_best_heal_uses_argmax_slot(self):
        # HEAL_POW max is water (300): floor(100*4)=400, no bonus table.
        got = self._heal_self(self._board((2, 5, 2)))
        self.assertEqual(900.0, got)

    def test_pct_term_is_percent_of_target_max(self):
        # 1109 slot (base 0): 10% of target effective max 5000 = 500,
        # and the flat bonus does NOT apply to a zero base.
        got = self._heal_self(self._board(
            (2, 2, 2), heal_pct=(0.0, 10.0, 0.0),
            heal_bonus=(0.0, 500.0, 0.0), base=0.0))
        self.assertEqual(1000.0, got)  # 500 + 500

    def test_pct_stacks_with_flat_base(self):
        # water flat 410 (incl. bonus) + 10% of 5000 = 910 -> 500+910.
        got = self._heal_self(self._board(
            (2, 3, 2), heal_pct=(0.0, 10.0, 0.0),
            heal_bonus=(0.0, 10.0, 0.0)))
        self.assertEqual(1410.0, got)

    def test_partial_family_elem_only_coerces_missing_pct_bonus(self):
        # Only spell_heal_elem carried: the gather leaves heal_pct /
        # heal_bonus as None (partial family); _routed_heal must coerce
        # them to 0 and still route by element, not crash on None
        # arithmetic. Water code 3 on HEAL_POW: floor(100*4.0)=400.
        spells = [_slot(), _slot(heal=100.0, ally=True), _slot(ally=True)]
        extra = {"spell_heal_elem": [[[2.0, 3.0, 2.0], [2.0, 3.0, 2.0]]]}
        spec, tables = board(power=[HEAL_POW, ZERO5], hp=(500.0, 1000.0),
                             max_hp=(5000.0, 1000.0), spells=spells,
                             extra=extra)
        state = step(initial_state(spec, tables, CFG), acts(1, 0),
                     tables, CFG)
        self.assertEqual(900.0, row(state, "hp")[0])

    def test_legacy_no_tables_uses_fire_slot(self):
        spells = [_slot(), _slot(heal=100.0, element=3, ally=True),
                  _slot(ally=True)]
        spec, tables = board(power=[HEAL_POW, ZERO5], hp=(500.0, 1000.0),
                             max_hp=(5000.0, 1000.0), spells=spells)
        state = step(initial_state(spec, tables, CFG), acts(1, 0),
                     tables, CFG)
        # spell_element says water, but no route tables: fire slot 100.
        self.assertEqual(700.0, row(state, "hp")[0])


class TwinParityTests(unittest.TestCase):
    def test_team_and_sequential_agree(self):
        cfg_s = replace(CFG, sequential_casts=True)
        # ap=12 (all of it): the sequential twin advances actors on AP
        # exhaustion, so a full-AP cast is one actor-turn in both modes.
        spells = [_slot(ap=12.0), _slot(heal=100.0, ally=True, ap=12.0),
                  _slot(ally=True, ap=12.0)]
        extra = route_tables(heal_elem=(2, 3, 2),
                             heal_bonus=(0.0, 10.0, 0.0),
                             best_damage=(100.0, 0.0, 0.0))

        def mk(cfg):
            spec, tables = board(power=[STR_MAX, ZERO5],
                                 res=[ZERO5, [0.0, 50.0, 0.0, 0.0, 0.0]],
                                 spells=spells, extra=extra, cfg=cfg)
            return initial_state(spec, tables, cfg), tables

        st, tables_t = mk(CFG)
        ss, _ = mk(cfg_s)
        # best hit (earth: 450), enemy self-heal (zero power vec:
        # floor(100*1)+10=110), best hit again, enemy best back
        # (zero vec -> earth tie, 100 unscaled).
        script = [(0, 1), (1, 1), (0, 1), (0, 0)]
        for turn, (spell, target) in enumerate(script):
            st = step(st, acts(spell, target), tables_t, CFG)
            ss = step(ss, acts(spell, target), tables_t, cfg_s)
            for key in ("hp", "acting_team"):
                if key == "hp":
                    np.testing.assert_array_equal(
                        np.asarray(st[key]), np.asarray(ss[key]),
                        err_msg=f"turn {turn} key {key}")
        self.assertEqual(row(st, "hp"), row(ss, "hp"))
        # Non-vacuity: earth best hits landed (1000-450=550 before heal).
        self.assertLess(row(st, "hp")[1], 1000.0)


class ObserveWidthTests(unittest.TestCase):
    def test_new_tables_do_not_widen_observe(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        obs0, glob0, _ = observe(state, tables, CFG)
        spec2, tables2 = board(extra={
            "spell_best_damage": [[[0.0] * 3] * 2],
            "spell_heal_elem": [[[2.0] * 3] * 2],
            "spell_heal_pct": [[[0.0] * 3] * 2],
            "spell_heal_bonus": [[[0.0] * 3] * 2],
        })
        state2 = initial_state(spec2, tables2, CFG)
        obs1, glob1, _ = observe(state2, tables2, CFG)
        self.assertEqual(np.asarray(obs0).shape, np.asarray(obs1).shape)
        self.assertEqual(np.asarray(glob0).shape, np.asarray(glob1).shape)


class BuilderTests(unittest.TestCase):
    def test_legacy_pins_unchanged(self):
        self.assertEqual({81, 108, 143}, HEAL_EFFECTS)
        self.assertNotIn(1200, EFFECT_ELEMENT)
        level = {"spell_id": 1, "effects": [
            {"effect_id": 1200, "dice_num": 15, "dice_side": 15,
             "value": 0, "duration": 0, "triggers": "I"}]}
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(level))

    def test_best_component_prices_amount_not_element(self):
        level = {"spell_id": 1, "effects": [
            {"effect_id": 1200, "dice_num": 15, "dice_side": 15,
             "value": 0, "duration": 0, "triggers": "I"}]}
        self.assertEqual(15.0, _best_component(level))
        crit = dict(level, crit_probability=10, critical_effects=[
            {"effect_id": 1200, "dice_num": 25, "dice_side": 25,
             "value": 0, "duration": 0, "triggers": "I"}])
        self.assertAlmostEqual(0.9 * 15 + 0.1 * 25, _best_component(crit))
        self.assertEqual(BEST_DAMAGE_EFFECT_ID, 1200)

    def test_heal_routing_component(self):
        water = {"effects": [
            {"effect_id": 3007, "dice_num": 10, "dice_side": 20,
             "value": 0, "duration": 0, "triggers": "I"}]}
        self.assertEqual((3, 15.0, 0.0, 7.0),
                         _heal_routing_component(water, {"heals": 7}))
        noboost = {"effects": [
            {"effect_id": 143, "dice_num": 50, "dice_side": 50,
             "value": 0, "duration": 0, "triggers": "I"}]}
        self.assertEqual((6, 50.0, 0.0, 0.0),
                         _heal_routing_component(noboost))
        pct = {"effects": [
            {"effect_id": 1109, "dice_num": 10, "dice_side": 0,
             "value": 0, "duration": 0, "triggers": "I"}]}
        self.assertEqual((2, None, 10.0, 0.0),
                         _heal_routing_component(pct))

    def test_family_columns_flip_pure_routed_heal_to_ally(self):
        row = {"damage": 0.0, "heal": 0.0, "ally": False}
        lv = {"effects": [
            {"effect_id": 3007, "dice_num": 10, "dice_side": 20,
             "value": 0, "duration": 0, "triggers": "I"},
            {"effect_id": 1200, "dice_num": 15, "dice_side": 15,
             "value": 0, "duration": 0, "triggers": "I"}]}
        _apply_family_columns(row, lv, {}, {"heals": 3})
        self.assertEqual(15.0, row["heal"])
        self.assertTrue(row["ally"])
        self.assertEqual(3.0, row["heal_elem"])
        self.assertEqual(3.0, row["heal_bonus"])
        self.assertEqual(15.0, row["best_damage"])


if __name__ == "__main__":
    unittest.main()
