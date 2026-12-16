"""Indirect-damage routes for the math-blocked classes (w49-indirect).

Census verdicts pinned here (spells.jsonl at boss/max rank, breeds
1/6/8/13/21): erosion 776 exists in iop (8139/8125), ecaflip (7441)
and rogue (2813) and was already env-live; poison TB has zero
boss-rank consumers in the five books; reflect 107/220 has zero
consumers in every breed book -- so the two routes this wave wires
are the ones with live consumers that priced at zero:

* Eroded-HP damage 1092-1096 (Iop Sword of Fate 8293 carries 1094,
  22% Fire): builder `eroded_pct`/`eroded_elem` (mechanics) ->
  physics-only `spell_eroded_*` tables -> env pays pct% of the
  target's post-direct-hit `erosion_total` through the row
  element's resistance, no caster power (client script.js:87163),
  pool/shield absorbed like a direct hit, itself eroding at the
  pre-shield booking point. Both env twins, rule and no-rule paths
  (the payment sits beside the 776 arm, outside the branch split).
* Shield Splash 2850/2851 (Rogue Strategy 8577 ships 50, Bellaphone
  Nogdra/Chillgust/Lagoon ship 200/40): builder `splash_pct` ->
  `spell_splash_pct` -> env grants the caster pct% of the
  fighter-bound damage the cast inflicted (target HP loss + shield
  spent; pool-absorbed damage excluded), once per landed cast,
  beside the steal heal-back. Requires the shield pool table
  (`spell_shield`, emitted beside it by every mech-gated builder).

Presence gates: no `spell_eroded_pct` (or erosion off) / no
`spell_splash_pct` (or no shield pool) -> bit-for-bit legacy fight.
`observe` width unchanged (physics-only tables, not MECH_TABLES).
Best-element twins 1204 (eroded) / 1200 (damage) stay unpriced:
the caster-stat channel belongs to the best-element wave.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step
from combat.encounter.live_adapter import mechanic_columns_jsonl
from combat.encounter.mechanics import (ERODED_ELEMENT, SPLASH_EFFECTS,
                                        classify_effect,
                                        eroded_columns_for_effects,
                                        splash_columns_for_effects)


def cfg(seq=False):
    return Config(allies=1, enemies=1, spells=2, max_rounds=16,
                  max_dist=12, casts_per_turn=1, sequential_casts=seq)


def board(extra=None, hp=(1000.0, 1000.0), res=None, dmg=100.0):
    """1v1 legacy board (test_erosion shape): slot 0 hostile damage,
    slot 1 ally heal; spell_shield zeros carried like shipped packs."""
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, 2)),
        "res": XP.asarray(res if res is not None else np.zeros((1, 2, 5)),
                           dtype="float32"),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(a, b, dtype="float32"):
        return XP.asarray([[[a, b], [a, b]]], dtype=dtype)

    tables = {
        "spell_ap": both(3.0, 3.0), "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0), "spell_damage": both(dmg, 0.0),
        "spell_heal": both(0.0, 500.0),
        "spell_element": both(0, 0, "int32"),
        "spell_ally": both(False, True, "bool"),
        "spell_shield": both(0.0, 0.0),
    }
    for key, val in (extra or {}).items():
        tables[key] = XP.asarray(val, dtype="float32")
    acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[0, 0]], dtype="int32"),
            "target": XP.asarray([[1, 1]], dtype="int32")}
    return spec, tables, acts


ERODED = {"spell_eroded_pct": [[[22.0, 0.0], [22.0, 0.0]]],
          "spell_eroded_elem": [[[2.0, 0.0], [2.0, 0.0]]]}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


def assert_row(tc, state, key, want):
    got = row(state, key)
    tc.assertEqual(len(got), len(want))
    for g, w in zip(got, want):
        tc.assertAlmostEqual(g, w, places=4, msg=f"{key}: {got} != {want}")


def hand_eroded(state, actor, amount):
    ero = np.asarray(state["erosion_total"]).copy()
    ero[0, actor] = amount
    return {**state, "erosion_total": XP.asarray(ero)}


def hand_shield(state, actor, amount):
    sh = np.asarray(state["shield"]).copy()
    sh[0, actor] = amount
    return {**state, "shield": XP.asarray(sh)}


class BuilderPinTests(unittest.TestCase):
    def test_eroded_columns_pricing_both_key_conventions(self):
        # 8293's shipped row: 1094 dice 22/0 (jsonl convention).
        got = eroded_columns_for_effects(
            [{"effect_id": 1094, "dice_num": 22, "dice_side": 0,
              "value": 0, "duration": 1}])
        self.assertEqual(got, {"eroded_pct": 22.0, "eroded_elem": 2.0})
        # Raw D2O convention + ranged row: forceMinMax EV (10+20)/2.
        got = eroded_columns_for_effects(
            [{"effectId": 1093, "diceNum": 10, "diceSide": 20, "value": 0}])
        self.assertEqual(got, {"eroded_pct": 15.0, "eroded_elem": 4.0})
        # Full element map (env order neutral, earth, fire, water, air).
        self.assertEqual(ERODED_ELEMENT,
                         {1092: 0, 1093: 4, 1094: 2, 1095: 3, 1096: 1})
        for eid, elem in ERODED_ELEMENT.items():
            got = eroded_columns_for_effects(
                [{"effect_id": eid, "dice_num": 7, "dice_side": 0,
                  "value": 0}])
            self.assertEqual(got["eroded_elem"], float(elem), eid)
        # Best-element 1204 and sentinels price nothing.
        self.assertEqual(eroded_columns_for_effects(
            [{"effect_id": 1204, "dice_num": 22, "dice_side": 0,
              "value": 0}]), {"eroded_pct": 0.0, "eroded_elem": 0.0})
        self.assertEqual(eroded_columns_for_effects(
            [{"effect_id": 1094, "dice_num": 20000, "dice_side": 0,
              "value": 0}])["eroded_pct"], 0.0)

    def test_splash_columns_pricing(self):
        self.assertEqual(splash_columns_for_effects(
            [{"effect_id": 2850, "dice_num": 50, "dice_side": 0,
              "value": 0}]), {"splash_pct": 50.0})
        self.assertEqual(splash_columns_for_effects(
            [{"effectId": 2851, "diceNum": 40, "diceSide": 0,
              "value": 0}]), {"splash_pct": 40.0})
        self.assertEqual(SPLASH_EFFECTS, frozenset({2850, 2851}))

    def test_kind_settlements_keep_rows_out_of_damage(self):
        # 1094's template carries the word "damage": without the
        # settlement the fallthrough types the row `damage` and the
        # percent reads as a flat hit in the kind totals.
        kind = classify_effect(
            {"id": 1094,
             "descriptionId": "#1% of the target's eroded HP inflicted as Fire damage",
             "category": 2, "bonusType": 0, "characteristic": 0})
        self.assertEqual(kind, "other")
        kind = classify_effect(
            {"id": 2851, "descriptionId": "Shield Splash (#1% of damage inflicted)",
             "category": 2, "bonusType": 0, "characteristic": 96})
        self.assertEqual(kind, "other")

    def test_columns_jsonl_carries_both_families(self):
        level = {"effects": [
            {"effect_id": 99, "dice_num": 41, "dice_side": 45, "value": 0,
             "duration": 0},
            {"effect_id": 1094, "dice_num": 22, "dice_side": 0, "value": 0,
             "duration": 1},
            {"effect_id": 2851, "dice_num": 40, "dice_side": 0, "value": 0,
             "duration": 1}]}
        out = mechanic_columns_jsonl(level)
        self.assertEqual(out["eroded_pct"], 22.0)
        self.assertEqual(out["eroded_elem"], 2.0)
        self.assertEqual(out["splash_pct"], 40.0)


class ErodedDamageEnvTests(unittest.TestCase):
    def test_pays_pct_of_post_hit_eroded_pool_both_twins(self):
        # Target pre-eroded 200 (hp at its effective ceiling 800).
        # Direct 100: hp 700, pool 210 (booking floor(100*.1)=10).
        # 1094 pays floor(210*.22)=46 (fire res 0): hp 654; the
        # payment itself erodes floor(46*.1)=4 (per-hit floor,
        # w52-fix-pricing) -> pool 214.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(ERODED, hp=(1000.0, 800.0))
                state = hand_eroded(initial_state(spec, tables, cfg(seq)), 1, 200.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 654.0])
                assert_row(self, out, "erosion_total", [0.0, 214.0])

    def test_fire_resistance_scales_payment_no_power(self):
        # Fire res 50 on the target halves the payment: 23.1 -> 23.
        res = np.zeros((1, 2, 5), dtype=np.float32)
        res[0, 1, 2] = 50.0
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(ERODED, hp=(1000.0, 800.0), res=res)
                state = hand_eroded(initial_state(spec, tables, cfg(seq)), 1, 200.0)
                out = step(state, acts, tables, cfg(seq))
                # Direct hit is neutral-element (res slot 0), unscaled
                # (booking floor(100*.1)=10 -> pool 210); 1094 pays 23
                # and erodes floor(23*.1)=2: pool 212, hp 677.
                self.assertEqual(row(out, "hp"), [1000.0, 677.0])
                assert_row(self, out, "erosion_total", [0.0, 212.0])

    def test_shield_absorbs_after_pool_like_direct_hit(self):
        # Target shield 20: payment 46 spends shield first, HP loses
        # 26; erosion still books the full pre-shield nominal 46:
        # direct floor(100*.1)=10 + payout floor(46*.1)=4 -> 214.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(ERODED, hp=(1000.0, 800.0))
                state = hand_eroded(initial_state(spec, tables, cfg(seq)), 1, 200.0)
                state = hand_shield(state, 1, 20.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 674.0])
                self.assertEqual(row(out, "shield"), [0.0, 0.0])
                assert_row(self, out, "erosion_total", [0.0, 214.0])

    def test_pure_eroded_row_pays_on_preexisting_pool(self):
        # No direct damage line: the cast still pays 22% of the pool
        # standing before it (200 -> 44), then erodes floor(44*.1)=4.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(ERODED, hp=(1000.0, 800.0), dmg=0.0)
                state = hand_eroded(initial_state(spec, tables, cfg(seq)), 1, 200.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 756.0])
                assert_row(self, out, "erosion_total", [0.0, 204.0])

    def test_zero_pool_pays_zero(self):
        # Fresh target: 22% of the post-hit pool (10) floors to 2,
        # so only the direct line matters (+2, eroding floor(2*.1)=0;
        # pool stays the direct booking floor(100*.1)=10).
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(ERODED)
                out = step(initial_state(spec, tables, cfg(seq)), acts,
                           tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 898.0])
                assert_row(self, out, "erosion_total", [0.0, 10.0])

    def test_absent_table_is_legacy_bit_for_bit(self):
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(extra=None, hp=(1000.0, 800.0))
                state = hand_eroded(initial_state(spec, tables, cfg(seq)), 1, 200.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 700.0])
                assert_row(self, out, "erosion_total", [0.0, 210.0])


class ShieldSplashEnvTests(unittest.TestCase):
    SPLASH = {"spell_splash_pct": [[[50.0, 0.0], [50.0, 0.0]]]}

    def test_grants_pct_of_fighter_bound_damage_both_twins(self):
        # Direct 100 vs target shield 30: fighter-bound fall is
        # 70 HP + 30 shield spent = 100; splash 50% grants the
        # caster 50 shield points, uncapped.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(self.SPLASH)
                state = hand_shield(initial_state(spec, tables, cfg(seq)), 1, 30.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 930.0])
                self.assertEqual(row(out, "shield"), [50.0, 0.0])

    def test_no_splash_table_no_grant(self):
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(extra=None)
                state = hand_shield(initial_state(spec, tables, cfg(seq)), 1, 30.0)
                out = step(state, acts, tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 930.0])
                self.assertEqual(row(out, "shield"), [0.0, 0.0])

    def test_splash_requires_shield_pool_table(self):
        # Splash table without spell_shield: no pool exists to pay
        # into, the gate stays closed and the fight is legacy.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                spec, tables, acts = board(self.SPLASH)
                del tables["spell_shield"]
                out = step(initial_state(spec, tables, cfg(seq)), acts,
                           tables, cfg(seq))
                self.assertEqual(row(out, "hp"), [1000.0, 900.0])
                self.assertNotIn("shield", out)


if __name__ == "__main__":
    unittest.main()
