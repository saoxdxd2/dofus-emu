"""w52-fix-healshield: heal-element routing, per-grant shield expiry,
instant/base parry carriage (heal audit (a)(d)(e), apmp audit (b)).

Client sources (beautified/script.js):
  * `_getComputedHealDamages` :86831-58 -- per-effect element stat,
    `Math.max(0, stat+bonus)`, AIR->agi/WATER->cha/EARTH->str, else INT.
  * Shield buff delta/expiry: `StatBuff.getDelta` :61343,
    `disable()` -> `decrementStats(getDelta())` :61361-64, clamped
    `Math.max(o+e, 0)` :61383-85; ticks at the SOURCE's turn start
    (:60086, :60753-64 SOURCE mode, holder fallback :60764).
  * Parry: 160/161 are ordinary buffs onto dodgePA/dodgePM
    (:49410, :61383-85); grade display folds
    `paDodge + floor((wisdom + wisdom*level/100)/10)` (:48391).

Pins: legacy (no `spell_heal_elem`) water heal on CHA 200 pays the
client 31, not the old INT-only 10; INT-row and scalar boards stay
bit-identical; aura heals route on the aura element; ally-cast shield
grants expire by their own delta at the source's turn while another
source's grant survives, self-cast expiry subtracts the whole grant;
instant-I parry folds into standing carriage, triggered rows keep the
reactive pool (and an instant arm no longer overwrites its mask);
spec `pa_dodge` + wisdom fold seeds the base carriage. Consumption is
unchanged: `ap_delta` still lands in full (the 308/309 roll is
NEEDS-LIVE, SERVERCHECKLIST #3 -- no roll invented).
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
             casts_per_turn=1)
SEQ = replace(CFG, sequential_casts=True)
PASS = CFG.spells


def acts(spell, target):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


# ---------------------------------------------------------------------------
# (1) Legacy + aura heal scaling
# ---------------------------------------------------------------------------

def heal_board(*, elem=3, power=None, heal=10.5, cfg=CFG):
    """1v1 legacy board: NO heal-route tables. Actor0 slot0 is an ally
    heal of `heal` EV on a spell whose `spell_element` is `elem`."""
    if power is None:
        power = np.zeros((1, 2, 5), dtype=np.float32)
        power[0, 0, 3] = 200.0    # CHA 200, INT (slot2) 0, anchor 0
    spec = {
        "hp": XP.asarray([[500.0, 1000.0]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.asarray(power, dtype="float32"),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(v0, v1=None, dtype="float32"):
        if v1 is None:
            v1 = v0
        return XP.asarray([[[v0, v1], [v0, v1]]], dtype=dtype)

    tables = {
        "spell_ap": both(3.0),
        "spell_rmin": both(1.0),
        "spell_rmax": both(6.0),
        "spell_damage": both(0.0),
        "spell_heal": both(heal),
        "spell_element": both(elem, dtype="int32"),
        # slot0 ally, slot1 hostile (unused here)
        "spell_ally": XP.asarray(
            [[[True, False], [True, False]]], dtype="bool"),
    }
    return spec, tables


class LegacyHealElementTests(unittest.TestCase):
    def test_spell6871_style_water_heal_scales_on_cha_not_int(self):
        # Audit (a)#2: 3007 dice EV 10.5, CHA 200 INT 0 -> client
        # floor(10.5 * 300/100) = 31; the old INT-only legacy read
        # paid floor(10.5 * 100/100) = 10.
        for cfg in (CFG, SEQ):
            spec, tables = heal_board(elem=3, cfg=cfg)
            state = step(initial_state(spec, tables, cfg),
                         acts(0, 0), tables, cfg)
            self.assertEqual(row(state, "hp"), [531.0, 1000.0],
                             msg=f"cfg sequential={cfg.sequential_casts}")

    def test_int_element_row_bit_identical(self):
        # Fire-element heal row, INT 200: same 31 the legacy fire-slot
        # read always paid.
        power = np.zeros((1, 2, 5), dtype=np.float32)
        power[0, 0, 2] = 200.0
        spec, tables = heal_board(elem=2, power=power)
        state = step(initial_state(spec, tables, CFG),
                     acts(0, 0), tables, CFG)
        self.assertEqual(row(state, "hp"), [531.0, 1000.0])

    def test_neutral_row_defaults_to_int_and_clamps(self):
        # Neutral (0) -> INT default (client switch default branch);
        # CHA 200 must NOT scale it: floor(10.5*100/100) = 10.
        spec, tables = heal_board(elem=0)
        state = step(initial_state(spec, tables, CFG),
                     acts(0, 0), tables, CFG)
        self.assertEqual(row(state, "hp"), [510.0, 1000.0])

    def test_scalar_power_board_unchanged(self):
        # Scalar power rows read themselves for every element (legacy
        # scalar arithmetic, bit-identical): 100% -> floor(10.5*2)=21.
        spec, tables = heal_board(
            elem=3, power=np.asarray([[100.0, 0.0]], dtype=np.float32))
        state = step(initial_state(spec, tables, CFG),
                     acts(0, 0), tables, CFG)
        self.assertEqual(row(state, "hp"), [521.0, 1000.0])

    def test_negative_element_stat_clamps_to_zero(self):
        # Water slot below the slot-0 anchor: max(slot3-slot0, 0) = 0
        # (client `Math.max(0, stat+bonus)`), heal pays the base.
        power = np.zeros((1, 2, 5), dtype=np.float32)
        power[0, 0, 0] = 200.0
        power[0, 0, 3] = 150.0
        spec, tables = heal_board(elem=3, power=power)
        state = step(initial_state(spec, tables, CFG),
                     acts(0, 0), tables, CFG)
        self.assertEqual(row(state, "hp"), [510.0, 1000.0])


class AuraHealElementTests(unittest.TestCase):
    def test_aura_heal_scales_on_aura_element_stat(self):
        # test_aura main board: actor0 spawns a radius-4 aura; the ally
        # inside gains the block-1 heal payload (70) at spawn. With a
        # WATER aura (elem 3) and CHA 200 on the source it pays
        # floor(70 * 300/100) = 210 (hp 50 -> 260); the old INT-only
        # aura read paid 70 (-> 120) regardless of element.
        from combat.test_aura import PASS as APASS
        from combat.test_aura import acts as aura_acts
        from combat.test_aura import main_board, row as aura_row

        _base, _cells, spec, tables, cfg = main_board(999951)
        power = np.zeros((1, 4, 5), dtype=np.float32)
        power[0, 0, 3] = 200.0    # source CHA 200, INT 0
        spec = {**spec, "power": XP.asarray(power)}
        elem = np.asarray(tables["spell_aura_elem"]).copy()
        elem[0, 0, 0] = 3.0
        tables = {**tables, "spell_aura_elem": XP.asarray(elem)}
        st = initial_state(spec, tables, cfg)
        st = step(st, aura_acts([0, APASS, APASS, APASS], [1, 0, 0, 0]),
                  tables, cfg)
        self.assertEqual(aura_row(st, "hp"), [1000.0, 260.0, 1000.0, 1000.0])


# ---------------------------------------------------------------------------
# (2) Per-grant shield expiry at the source's turn start
# ---------------------------------------------------------------------------

SCFG = Config(allies=2, enemies=1, spells=3, max_rounds=16, max_dist=12,
              casts_per_turn=1)
SPASS = SCFG.spells


def shield_board(*, dur_a=1.0, dur_b=3.0, clear_a=False, clear_b=False):
    """2 allies (0,1) + 1 enemy (2). Actor0 slot0: ally shield 500 on
    the target for `dur_a`. Actor1 slot1: ally shield 500 for `dur_b`.
    Durations ride `spell_buff_duration`."""
    n = 3
    spec = {
        "hp": XP.asarray([[1000.0, 1000.0, 1000.0]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, n)),
        "res": XP.zeros((1, n, 5)),
        "dist": XP.asarray([[3.0, 3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1, 2]], dtype="int32"),
        "alive": XP.asarray([[True, True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    shield = np.zeros((1, n, 3), dtype=np.float32)
    shield[0, 0, 0] = 0.0 if clear_a else 500.0
    shield[0, 1, 1] = 0.0 if clear_b else 500.0
    dur = np.zeros((1, n, 3), dtype=np.float32)
    dur[0, 0, 0] = dur_a
    dur[0, 1, 1] = dur_b
    ally = np.zeros((1, n, 3), dtype=bool)
    ally[:, :, 0] = True
    ally[:, :, 1] = True
    tables = {
        "spell_ap": XP.full((1, n, 3), 3.0),
        "spell_rmin": XP.ones((1, n, 3)),
        "spell_rmax": XP.full((1, n, 3), 6.0),
        "spell_damage": XP.zeros((1, n, 3)),
        "spell_heal": XP.zeros((1, n, 3)),
        "spell_element": XP.zeros((1, n, 3), dtype="int32"),
        "spell_ally": XP.asarray(ally),
        "spell_shield": XP.asarray(shield),
        "spell_buff_duration": XP.asarray(dur),
    }
    return spec, tables


def s_acts(spells, targets):
    return {"move": XP.asarray([[1, 1, 1]], dtype="int32"),
            "spell": XP.asarray([[list(spells)]], dtype="int32").reshape(1, 3),
            "target": XP.asarray([[list(targets)]], dtype="int32").reshape(1, 3)}


class ShieldGrantExpiryTests(unittest.TestCase):
    def test_grant_state_exists_only_with_duration_source(self):
        spec, tables = shield_board()
        state = initial_state(spec, tables, SCFG)
        self.assertIn("shield_grants", state)
        # G is bounded by the table scan: the spell_shield slot count.
        self.assertEqual(np.asarray(state["shield_grants"]).shape, (1, 3, 3))
        # No duration source: no timer, no grants (legacy bit-identical).
        legacy = {k: v for k, v in tables.items()
                  if k != "spell_buff_duration"}
        state = initial_state(spec, legacy, SCFG)
        self.assertNotIn("shield_rounds", state)
        self.assertNotIn("shield_grants", state)

    def test_ally_grant_expires_by_own_delta_other_source_survives(self):
        # Holder actor1: grant A (500, dur1, source actor0) + grant B
        # (500, dur3, source actor1). At actor0's next turn start
        # (the flip closing the enemy step) grant A subtracts its own
        # 500; grant B survives until its own third source tick.
        # The old whole-pool timer kept 1000 through that boundary and
        # later zeroed everything together.
        spec, tables = shield_board()
        state = initial_state(spec, tables, SCFG)
        state = step(state, s_acts([0, 1, SPASS], [1, 1, 0]), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 1000.0, 0.0])
        grants = np.asarray(state["shield_grants"])[0, 1]
        self.assertEqual(sorted(grants.tolist()), [0.0, 500.0, 500.0])
        srcs = np.asarray(state["shield_grant_src"])[0, 1]
        self.assertEqual(sorted(srcs[grants > 0].tolist()), [0.0, 1.0])
        # Enemy step: its close is team0's turn start -> grant A spends.
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0],
                         "expired grant A subtracts its own 500 only")
        # Holder's own step close flips to the enemy: no source tick.
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])
        # Next enemy close: grant B spends its second round (3->1 via
        # the two team0 turn starts so far: rounds now 1), still up.
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])
        # Third team0 turn start: grant B expires by its own delta.
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 0.0, 0.0])

    def test_self_cast_expiry_unchanged(self):
        # Only the holder's own grant (500, dur1): it expires whole at
        # the holder/source next turn start, exactly the old amount.
        spec, tables = shield_board(dur_b=1.0, clear_a=True)
        state = initial_state(spec, tables, SCFG)
        state = step(state, s_acts([SPASS, 1, SPASS], [0, 1, 0]),
                     tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])
        state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 0.0, 0.0])

    def test_permanent_grant_never_expires(self):
        spec, tables = shield_board(dur_a=-1.0, clear_b=True)
        state = initial_state(spec, tables, SCFG)
        state = step(state, s_acts([0, SPASS, SPASS], [1, 0, 0]),
                     tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])
        for _ in range(3):
            state = step(state, s_acts([SPASS] * 3, [0] * 3), tables, SCFG)
        self.assertEqual(row(state, "shield"), [0.0, 500.0, 0.0])

    def test_no_shield_table_no_grant_state(self):
        spec, tables = shield_board()
        del tables["spell_shield"]
        state = initial_state(spec, tables, SCFG)
        self.assertNotIn("shield", state)
        self.assertNotIn("shield_grants", state)


# ---------------------------------------------------------------------------
# (3) Instant-I parry standing carriage + spec base fold
# ---------------------------------------------------------------------------

PCFG = Config(allies=1, enemies=1, spells=4, max_rounds=16, max_dist=12,
              casts_per_turn=1)
PPASS = PCFG.spells


def parry_board(*, extra_spec=None, with_ap_delta=False):
    """1v1. Slot0: instant (+25 AP parry, mask 0) ally. Slot1: fire
    damage 10 hostile. Slot3: triggered (-10 AP parry, mask 23)
    hostile debuff (the 2965 readiness)."""
    spec = {
        "hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, 2)),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    spec.update(extra_spec or {})
    tables = {
        "spell_ap": XP.ones((1, 2, 4)),
        "spell_rmin": XP.ones((1, 2, 4)),
        "spell_rmax": XP.full((1, 2, 4), 6.0),
        "spell_damage": XP.asarray(
            [[[0.0, 10.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]]],
            dtype="float32"),
        "spell_heal": XP.zeros((1, 2, 4)),
        "spell_ally": XP.asarray(
            [[[True, False, False, False], [True, False, False, False]]],
            dtype="bool"),
        "spell_element": XP.asarray(
            [[[0, 2, 0, 0], [0, 2, 0, 0]]], dtype="int32"),
        "spell_parry_ap": XP.asarray(
            [[[25.0, 0.0, 0.0, -10.0], [25.0, 0.0, 0.0, -10.0]]],
            dtype="float32"),
        "spell_parry_mp": XP.zeros((1, 2, 4)),
        "spell_parry_duration": XP.asarray(
            [[[2.0, 0.0, 0.0, 2.0], [2.0, 0.0, 0.0, 2.0]]], dtype="float32"),
        "spell_parry_trigger_mask": XP.asarray(
            [[[0.0, 0.0, 0.0, 23.0], [0.0, 0.0, 0.0, 23.0]]],
            dtype="float32"),
    }
    if with_ap_delta:
        drain = np.zeros((1, 2, 4), dtype=np.float32)
        drain[0, :, 1] = -2.0
        tables["spell_ap_delta"] = XP.asarray(drain)
        tables["spell_duration"] = XP.asarray(
            [[[2.0, 2.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]]], dtype="float32")
    return spec, tables


def p_acts(s0, s1, t0, t1):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[s0, s1]], dtype="int32"),
            "target": XP.asarray([[t0, t1]], dtype="int32")}


class ParryCarriageTests(unittest.TestCase):
    def test_instant_row_folds_into_standing_stat_not_pool(self):
        # Audit52/apmp #2: an `I` (+25) row raises the standing dodge
        # stat; it must not arm the mask-0 pool that never fires.
        spec, tables = parry_board()
        state = initial_state(spec, tables, PCFG)
        state = step(state, p_acts(0, PPASS, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "parry_stand_ap"), [25.0, 0.0])
        self.assertEqual(row(state, "parry_ap"), [0.0, 0.0])
        self.assertEqual(row(state, "parry_trigger_mask"), [0.0, 0.0])

    def test_triggered_row_still_pool_fires(self):
        spec, tables = parry_board()
        state = initial_state(spec, tables, PCFG)
        state = step(state, p_acts(PPASS, PPASS, 0, 0), tables, PCFG)  # flip
        # Enemy arms the triggered debuff on actor0.
        state = step(state, p_acts(PPASS, 3, 0, 0), tables, PCFG)
        state = step(state, p_acts(PPASS, PPASS, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "parry_ap"), [-10.0, 0.0])
        self.assertEqual(row(state, "parry_trigger_mask"), [23.0, 0.0])
        self.assertEqual(row(state, "parry_stand_ap"), [0.0, 0.0])
        # Fire hit from the enemy: pool punishes the attacker.
        state = step(state, p_acts(PPASS, 1, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "hp"), [990.0, 1000.0])
        self.assertEqual(row(state, "ap_mod"), [0.0, -10.0])

    def test_instant_arm_no_longer_overwrites_triggered_mask(self):
        spec, tables = parry_board()
        state = initial_state(spec, tables, PCFG)
        state = step(state, p_acts(PPASS, PPASS, 0, 0), tables, PCFG)  # flip
        state = step(state, p_acts(PPASS, 3, 0, 0), tables, PCFG)
        # Holder casts the instant +25 on itself: standing gains, the
        # triggered pool and its mask-23 readiness survive intact.
        state = step(state, p_acts(0, PPASS, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "parry_stand_ap"), [25.0, 0.0])
        self.assertEqual(row(state, "parry_ap"), [-10.0, 0.0])
        self.assertEqual(row(state, "parry_trigger_mask"), [23.0, 0.0])
        # And the pool still fires on the next fire hit.
        state = step(state, p_acts(PPASS, 1, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "ap_mod"), [0.0, -10.0])

    def test_ap_delta_still_lands_in_full_with_standing_parry(self):
        # Consumption unchanged: no 308/309 roll is invented
        # (NEEDS-LIVE #3); a -2 AP drain lands in full on a holder
        # carrying +25 standing parry.
        spec, tables = parry_board(with_ap_delta=True)
        state = initial_state(spec, tables, PCFG)
        state = step(state, p_acts(0, PPASS, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "parry_stand_ap"), [25.0, 0.0])
        state = step(state, p_acts(PPASS, 1, 0, 0), tables, PCFG)
        self.assertEqual(row(state, "ap_mod"), [-2.0, 0.0])

    def test_spec_base_fold_pa_dodge_plus_wisdom(self):
        # Client :48391: paDodge + floor((wisdom + wisdom*level/100)/10).
        # pa 50 + floor((100 + 100*100/100)/10)=20 -> 70; pm 40+20 -> 60.
        spec, tables = parry_board(extra_spec={
            "pa_dodge": XP.asarray([[50.0, 0.0]], dtype="float32"),
            "pm_dodge": XP.asarray([[40.0, 0.0]], dtype="float32"),
            "wisdom": XP.asarray([[100.0, 0.0]], dtype="float32"),
            "level": XP.asarray([[100.0, 0.0]], dtype="float32"),
        })
        state = initial_state(spec, tables, PCFG)
        self.assertEqual(row(state, "parry_base_ap"), [70.0, 0.0])
        self.assertEqual(row(state, "parry_base_mp"), [60.0, 0.0])
        # Effective standing stat = base + stand buff carriage.
        state = step(state, p_acts(0, PPASS, 0, 0), tables, PCFG)
        eff = (np.asarray(state["parry_base_ap"])
               + np.asarray(state["parry_stand_ap"]))[0].tolist()
        self.assertEqual(eff, [95.0, 0.0])

    def test_spec_base_fold_without_level(self):
        # No level in spec: fold is floor(wisdom/10) (the :48391
        # expression at level 0).
        spec, tables = parry_board(extra_spec={
            "pa_dodge": XP.asarray([[50.0, 0.0]], dtype="float32"),
            "wisdom": XP.asarray([[100.0, 0.0]], dtype="float32"),
        })
        state = initial_state(spec, tables, PCFG)
        self.assertEqual(row(state, "parry_base_ap"), [60.0, 0.0])
        self.assertEqual(row(state, "parry_base_mp"), [10.0, 0.0])

    def test_no_spec_stats_no_base_keys(self):
        spec, tables = parry_board()
        state = initial_state(spec, tables, PCFG)
        self.assertNotIn("parry_base_ap", state)
        self.assertNotIn("parry_base_mp", state)

    def test_no_parry_tables_no_parry_state(self):
        spec, tables = parry_board()
        for col in ("spell_parry_ap", "spell_parry_mp",
                    "spell_parry_duration", "spell_parry_trigger_mask"):
            del tables[col]
        state = initial_state(spec, tables, PCFG)
        for key in ("parry_ap", "parry_stand_ap", "parry_stand_rounds"):
            self.assertNotIn(key, state)


if __name__ == "__main__":
    unittest.main()
