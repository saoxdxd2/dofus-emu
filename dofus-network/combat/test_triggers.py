"""On-hit / on-damage-taken trigger rules (w49-triggerwork).

Census (spells.jsonl + class_Effects, this wave): the Sacrier
power-when-hurt spell is Martyr Punishment 5937 -- effect 788
(ACTION_CHARACTER_PUNISHMENT) with diceNum 138 (the Power boost),
diceSide = cap 100-300 by level, duration 4, beside the flat 138 row
(25-150 Power). Official text: "increases it again each time damage
is received". The client stacks the server-sent amount into the
punishment buff (+1 per HP taken, script.js :61187-88). Hot-Blooded
5931 itself carries no such effect (plain steal/damage spell) --
the punishment row is the sourced rule. Charge is effect 293
("Increases #1's basic damage by #3"): Enutrof Prime of Life 12507
carries two rows (+30 each, ref 12507, dur 1).

Pins: a hurt martyr's power pool rises by exactly the nominal hits
taken (capped), an undamaged one does not move, expiry clears it;
charge stacks +60 per carrier cast, boosts the referenced spell's
next casts by the accumulated basic points, and expires on the pool
tick (duration 2 fixture). Both step twins (team + sequential) and
mech/live emission; legacy boards without trigger tables carry no
trigger state and play outcomes identical to zeroed trigger tables.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter import mechanics  # noqa: E402
from combat.encounter.backend import XP  # noqa: E402
from combat.encounter.env import (Config, _trigger_gain, initial_state,  # noqa: E402
                                  step)
from combat.encounter.live_adapter import (MECH_TABLE_ROW_KEYS,  # noqa: E402
                                           mechanic_columns_jsonl)

TRIGGER_TABLES = ("spell_punishment_cap", "spell_punishment_duration",
                  "spell_charge_basic", "spell_charge_spell",
                  "spell_charge_duration")


def _board(*, sequential=False, triggers=True, duration=4.0):
    cfg = Config(allies=1, enemies=1, spells=4, max_rounds=8, max_dist=12,
                 casts_per_turn=4, sequential_casts=sequential)
    spec = {
        "hp": XP.asarray([[5000.0, 5000.0]]),
        "max_hp": XP.asarray([[5000.0, 5000.0]]),
        "ap_max": XP.asarray([[12.0, 12.0]]),
        "mp_max": XP.asarray([[0.0, 0.0]]),
        "power": XP.asarray([[0.0, 0.0]]),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[[0.0, 3.0], [3.0, 0.0]]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def col(vals, dtype=np.float32, default=0.0):
        arr = np.full((1, 2, cfg.spells), default, dtype)
        for (a, sl), v in vals.items():
            arr[0, a, sl] = v
        return XP.asarray(arr)

    both = {(a, sl): 1 for a in (0, 1) for sl in range(4)}
    tables = {
        "spell_ap": col({k: 12.0 for k in both}),
        "spell_rmin": col({(a, 0): 1.0 for a in (0, 1)}),
        "spell_rmax": col({k: 6.0 for k in both}),
        "spell_damage": col({(0, 0): 100.0, (1, 0): 100.0}),
        "spell_heal": col({}),
        "spell_element": col({(0, 0): 1, (1, 0): 1}, np.int32),
        "spell_ally": col({(0, 1): True, (1, 1): True}, bool),
        "spell_duration": col({(a, 1): duration for a in (0, 1)}),
        "spell_buff_resist": XP.zeros((1, 2, cfg.spells, 5)),
        "spell_buff_power": col({}),
        "spell_buff_ap": col({}),
        "spell_buff_mp": col({}),
        "spell_buff_duration": col({}),
        "spell_range_delta": col({}),
        "spell_range_spell_delta": col({}),
        "spell_range_spell": col({}),
        "spell_range_steal": col({}),
        "spell_range_lock": col({}),
        "spell_range_lock_spell": col({}),
        "spell_range_can_boost": col({}, default=1.0),
        "spell_ids": col({(a, sl): 500 + sl for a in (0, 1) for sl in range(4)}),
    }
    if triggers:
        for key in TRIGGER_TABLES:
            tables[key] = XP.zeros((1, 2, cfg.spells), np.float32)
    return spec, tables, cfg


def _set(tables, key, actor, slot, value):
    arr = np.asarray(tables[key]).copy()
    arr[0, actor, slot] = value
    tables[key] = XP.asarray(arr)


def _acts(cfg, p_spell, p_tgt, e_spell, e_tgt):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[p_spell, e_spell]], dtype="int32"),
            "target": XP.asarray([[p_tgt, e_tgt]], dtype="int32")}


def _st(state, key, actor=0):
    return float(np.asarray(state[key])[0, actor])


def _hp(state, actor):
    return float(np.asarray(state["hp"])[0, actor])


PASS = None  # spell index sentinel replaced by cfg.spells in _acts calls


class PunishmentPowerTests(unittest.TestCase):
    """788/138: victim power pool += nominal damage taken, capped."""

    def _arm_board(self, sequential, *, cap=300.0, flat=10.0, duration=4.0,
                   triggers=True):
        spec, tables, cfg = _board(sequential=sequential, triggers=triggers,
                                   duration=duration)
        _set(tables, "spell_buff_power", 0, 1, flat)
        if triggers:
            _set(tables, "spell_punishment_cap", 0, 1, cap)
            _set(tables, "spell_punishment_duration", 0, 1, duration)
        return spec, tables, cfg

    def test_gain_exact_formula_and_undamaged_control(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                spec, tables, cfg = self._arm_board(sequential)
                state = initial_state(spec, tables, cfg)
                state = step(state, _acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)  # martyr arms beside flat 10
                self.assertEqual(300.0, _st(state, "punishment_cap"))
                self.assertEqual(0.0, _st(state, "punishment_accum"))
                self.assertEqual(10.0, _st(state, "power_mod"))
                state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                             tables, cfg)  # enemy hits for 100 nominal
                self.assertEqual(4900.0, _hp(state, 0))
                self.assertEqual(100.0, _st(state, "punishment_accum"),
                                 "+1 power per HP of nominal damage taken")
                self.assertEqual(110.0, _st(state, "power_mod"))
                state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)  # player pass: turn back to enemy
                state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                             tables, cfg)  # second 100 hit
                self.assertEqual(200.0, _st(state, "punishment_accum"))
                self.assertEqual(210.0, _st(state, "power_mod"))
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)  # martyr hits back at +210%
                self.assertEqual(5000.0 - 310.0, _hp(state, 1),
                                 "100 base at flat10+200 gained pays 310")
                # Undamaged control: same arm, nobody hits the martyr.
                spec, tables, cfg = self._arm_board(sequential)
                state = initial_state(spec, tables, cfg)
                state = step(state, _acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(0.0, _st(state, "punishment_accum"))
                self.assertEqual(5000.0 - 110.0, _hp(state, 1),
                                 "undamaged martyr pays flat 10 only")

    def test_cap_from_data_row(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                spec, tables, cfg = self._arm_board(sequential, cap=150.0)
                state = initial_state(spec, tables, cfg)
                state = step(state, _acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                for i, want in enumerate((100.0, 150.0, 150.0)):
                    # enemy hit; a player pass between hits so the next
                    # step is the enemy's turn again (charge-test pattern)
                    state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                                 tables, cfg)
                    self.assertEqual(want, _st(state, "punishment_accum"))
                    if i < 2:
                        state = step(
                            state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                            tables, cfg)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(5000.0 - 260.0, _hp(state, 1),
                                 "flat10 + capped150 at +160% pays 260")

    def test_expiry_clears_pool_cap_and_accum(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                spec, tables, cfg = self._arm_board(sequential, duration=2.0)
                state = initial_state(spec, tables, cfg)
                state = step(state, _acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                             tables, cfg)  # hit while rounds==1 live
                self.assertEqual(100.0, _st(state, "punishment_accum"))
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)  # boosted hit
                self.assertEqual(5000.0 - 210.0, _hp(state, 1))
                # w49-damageorder source-anchored power tick: the pool
                # spends a round at its SOURCE (player) team turn start,
                # so the duration-2 pool armed on step 1 (tick at step
                # 2's boundary: 2->1) is still live after this cast and
                # expires at the next player turn start (step 4's
                # boundary: 1->0), clearing power+punishment together.
                self.assertEqual(110.0, _st(state, "power_mod"))
                state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                             tables, cfg)  # enemy hit; expiry tick at boundary
                self.assertEqual(0.0, _st(state, "power_mod"))
                self.assertEqual(0.0, _st(state, "punishment_accum"))
                self.assertEqual(0.0, _st(state, "punishment_cap"))
                # (Step count preserved vs the pre-damageorder version:
                # the hit above lands while rounds==1 and the boundary
                # tick clears it, subsuming the former separate
                # post-expiry hit -- an extra step would flip parity.)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(5000.0 - 310.0, _hp(state, 1),
                                 "expired punishment pays the raw 100")

    def test_legacy_board_no_trigger_state_bit_identical(self):
        outcomes = []
        for triggers in (False, True):
            spec, tables, cfg = self._arm_board(False, triggers=triggers)
            state = initial_state(spec, tables, cfg)
            if not triggers:
                self.assertNotIn("punishment_accum", state)
                self.assertNotIn("charge_mod", state)
            seq = []
            for acts in ((1, 0, 4, 0), (4, 0, 0, 0), (0, 1, 4, 0)):
                state = step(state, _acts(cfg, *acts), tables, cfg)
                seq.append((_hp(state, 0), _hp(state, 1),
                            _st(state, "power_mod") if "power_mod" in state
                            else -1.0))
            outcomes.append(seq)
        # With zeroed trigger tables the legacy run differs only by the
        # punishment gain itself (row 2->3 checked in the gain test);
        # the pre-hit rows must match exactly.
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        self.assertEqual(outcomes[0][1][:2], outcomes[1][1][:2])
        self.assertEqual(10.0, outcomes[0][1][2])
        self.assertEqual(110.0, outcomes[1][1][2])


class ChargeStackTests(unittest.TestCase):
    """293: carrier casts stack basic points on the referenced spell."""

    def _charge_board(self, sequential, *, basic=60.0, ref=500.0, dur=2.0):
        spec, tables, cfg = _board(sequential=sequential, duration=dur)
        for a in (0, 1):
            _set(tables, "spell_charge_basic", a, 0, basic)
            _set(tables, "spell_charge_spell", a, 0, ref)
            _set(tables, "spell_charge_duration", a, 0, dur)
        return spec, tables, cfg

    def test_stacks_boosts_and_expires(self):
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                spec, tables, cfg = self._charge_board(sequential)
                state = initial_state(spec, tables, cfg)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)  # cast 1: raw 100, then +60
                self.assertEqual(4900.0, _hp(state, 1))
                self.assertEqual(60.0, _st(state, "charge_mod"))
                self.assertEqual(500.0, _st(state, "charge_ref"))
                self.assertEqual(1.0, _st(state, "charge_rounds"))
                state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)  # cast 2: (100+60) priced, stacks
                self.assertEqual(4900.0 - 160.0, _hp(state, 1))
                self.assertEqual(120.0, _st(state, "charge_mod"))
                state = step(state, _acts(cfg, cfg.spells, 0, 0, 0),
                             tables, cfg)  # enemy's own first cast: raw
                self.assertEqual(4900.0, _hp(state, 0))
                self.assertEqual(120.0, _st(state, "charge_mod", 0),
                                 "enemy cast stacks its own slot only")
                self.assertEqual(60.0, _st(state, "charge_mod", 1))
                state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)  # holder pass: slot expires
                self.assertEqual(0.0, _st(state, "charge_mod"))
                self.assertEqual(0.0, _st(state, "charge_ref"))
                state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, _acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)  # raw again after expiry
                self.assertEqual(4900.0 - 160.0 - 100.0, _hp(state, 1))

    def test_ref_mismatch_and_noncarrier_never_stack(self):
        spec, tables, cfg = self._charge_board(False, ref=999.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, _acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(60.0, _st(state, "charge_mod"))
        state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        state = step(state, _acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(4900.0 - 100.0, _hp(state, 1),
                         "slot naming another spell gives no boost")
        # A pass and a charge-less spell cast stack nothing.
        spec, tables, cfg = self._charge_board(False)
        state = initial_state(spec, tables, cfg)
        state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        state = step(state, _acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        self.assertEqual(0.0, _st(state, "charge_mod"))


class TriggerGainUnitTests(unittest.TestCase):
    def test_trigger_gain_formula(self):
        acc, d = _trigger_gain(np.array([10.0]), np.array([300.0]),
                               np.array([100.0]), np.array([True]))
        self.assertEqual(110.0, float(acc[0]))
        self.assertEqual(100.0, float(d[0]))
        acc, d = _trigger_gain(np.array([290.0]), np.array([300.0]),
                               np.array([100.0]), np.array([True]))
        self.assertEqual(300.0, float(acc[0]))
        self.assertEqual(10.0, float(d[0]))
        acc, d = _trigger_gain(np.array([10.0]), np.array([300.0]),
                               np.array([100.0]), np.array([False]))
        self.assertEqual(10.0, float(acc[0]))
        self.assertEqual(0.0, float(d[0]))


def _eff(eid, dice_num=0, dice_side=0, value=0, duration=0, raw=False):
    if raw:
        return {"effectId": eid, "diceNum": dice_num, "diceSide": dice_side,
                "value": value, "duration": duration}
    return {"effect_id": eid, "dice_num": dice_num, "dice_side": dice_side,
            "value": value, "duration": duration, "target_mask": "C"}


class EmissionTests(unittest.TestCase):
    """Census rows -> mechanics columns -> live_adapter tables."""

    def test_punishment_column_from_martyr_row(self):
        # Martyr Punishment 5937 lvl6 (26455): 788[138,300,v1,d4] + 138 flat.
        cols = mechanics.punishment_columns_for_effects(
            [_eff(788, 138, 300, 1, 4), _eff(138, 150, 0, 0, 4)])
        self.assertEqual({"punishment_cap": 300.0, "punishment_duration": 4.0},
                         cols)
        # Raw D2O convention + lvl1 cap.
        cols = mechanics.punishment_columns_for_effects(
            [_eff(788, 138, 100, 1, 4, raw=True)])
        self.assertEqual(100.0, cols["punishment_cap"])
        # The 407 heal flavour (Vital Punishment 6313) prices zero here.
        cols = mechanics.punishment_columns_for_effects(
            [_eff(788, 407, 200, 0, 2)])
        self.assertEqual({"punishment_cap": 0.0, "punishment_duration": 0.0},
                         cols)

    def test_charge_column_from_prime_of_life_rows(self):
        # Prime of Life 12507 lvl6: two 293 rows, ref 12507, +30, dur 1.
        cols = mechanics.charge_columns_for_effects(
            [_eff(293, 12507, 0, 30, 1), _eff(293, 12507, 0, 30, 1)])
        self.assertEqual({"charge_basic": 60.0, "charge_spell": 12507.0,
                          "charge_duration": 1.0}, cols)
        # A different referenced spell overwrites the one slot.
        cols = mechanics.charge_columns_for_effects(
            [_eff(293, 12507, 0, 30, 1), _eff(293, 8293, 0, 9, 1)])
        self.assertEqual(8293.0, cols["charge_spell"])
        self.assertEqual(9.0, cols["charge_basic"])

    def test_trigger_columns_merge_and_live_row(self):
        cols = mechanics.trigger_columns_for_effects(
            [_eff(788, 138, 300, 1, 4), _eff(293, 12507, 0, 30, 1),
             _eff(293, 12507, 0, 30, 1)])
        self.assertEqual({"punishment_cap", "punishment_duration",
                          "charge_basic", "charge_spell", "charge_duration"},
                         set(cols))
        row = mechanic_columns_jsonl(
            {"effects": [_eff(788, 138, 300, 1, 4)]},
            SimpleNamespace(kind={}))
        self.assertEqual(300.0, row["punishment_cap"])
        self.assertEqual(4.0, row["punishment_duration"])
        for pair in (("spell_punishment_cap", "punishment_cap"),
                     ("spell_punishment_duration", "punishment_duration"),
                     ("spell_charge_basic", "charge_basic"),
                     ("spell_charge_spell", "charge_spell"),
                     ("spell_charge_duration", "charge_duration")):
            self.assertIn(pair, MECH_TABLE_ROW_KEYS)

    def test_fight_adapter_emits_martyr_tables_mech_gated(self):
        from combat.encounter.live_adapter import FightAdapter
        gg = DN / "data" / "game_graph" / "spells.jsonl"
        if not gg.is_file():
            raise unittest.SkipTest("game-graph data not present")
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 500,
                     "ap": 6, "mp": 3, "cell": 0}]
        for mech, present in ((True, True), (False, False)):
            with self.subTest(mech_tables=mech):
                adapter = FightAdapter(Config(spells=1, enemies=0),
                                       mech_tables=mech)
                lv = adapter.levels[26455]  # Martyr Punishment lvl6
                self.assertEqual(5937, lv["spell_id"])
                sp = {"id": 5937, "spell_level_id": 26455,
                      "ap_cost": lv.get("ap_cost"),
                      "min_range": lv.get("min_range"),
                      "range": lv.get("range")}
                _spec, tables, _slots, _g = adapter.build(
                    fighters, [sp], pins={0: [5937]})
                if present:
                    self.assertEqual(
                        300.0, float(tables["spell_punishment_cap"][0, 0, 0]))
                    self.assertEqual(
                        4.0,
                        float(tables["spell_punishment_duration"][0, 0, 0]))
                    self.assertEqual(
                        0.0, float(tables["spell_charge_basic"][0, 0, 0]))
                else:
                    self.assertNotIn("spell_punishment_cap", tables)
                    self.assertNotIn("spell_charge_basic", tables)


if __name__ == "__main__":
    unittest.main()
