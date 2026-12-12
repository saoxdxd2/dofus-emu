"""Contrat/Contractueur (Sram spell 8731) in the encounter env.

Traced numbers (see the CONTRAT_* block in env.py): spell 8731 (all
ranks, spells.jsonl) arms state 887 on the target and 891 on the
caster via sub-spell 8729, duration -1 permanent, plus sub-spell
8763's effect 2814 dice_num=5 ("-5% Spell Resistance" = the client's
receivedDamageMultiplierSpells -5, a post-resist x1.05 on spell
damage, script.js _computeDamage). Kill by caster/ally executes
8735: effect 111 dice 2 for 2 turns (+2 AP temporary, here through
the ap_mod pool). Recast on the same target or moving to a new one
executes 8733: effect 1048 dice 20 for 2 turns (-20% max HP
temporary on the caster).

Board: slots 0=caster, 1=ally (team 0), 2=boss, 3=boss2 (team 1).
Spell slot 0 is per-actor: the caster's row is Contrat (spell_ids
8731, 2 AP, no damage), everyone else's is a 100-damage cast. Spell
slot 1 is a plain 100-damage cast for every actor. Erosion runs at
its default (it only caps heals here, never the asserted losses).
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, _contrat_mult, initial_state,
                                  step)

CFG = Config(allies=2, enemies=2, spells=3, max_rounds=16, max_dist=12,
             casts_per_turn=1)
PASS = CFG.spells


def board(hp=(1000.0, 1000.0, 1000.0, 1000.0), res2=0.0,
          with_ids=True):
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([[1000.0] * 4], dtype="float32"),
        "ap_max": XP.asarray([[12.0] * 4], dtype="float32"),
        "mp_max": XP.asarray([[6.0] * 4], dtype="float32"),
        "power": XP.zeros((1, 4)),
        "res": XP.asarray([[[res2] * 5 if j == 2 else [0.0] * 5
                            for j in range(4)]], dtype="float32"),
        "dist": XP.asarray([[3.0] * 4], dtype="float32"),
        "initiative": XP.asarray([[0, 1, 2, 3]], dtype="int32"),
        "alive": XP.asarray([[True] * 4]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    # [actor][slot]: slot0 ap/id/dmg, slot1 plain damage, slot2 spare.
    ap = [[2.0, 1.0, 1.0], [3.0, 1.0, 1.0], [1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0]]
    dmg = [[0.0, 100.0, 0.0], [100.0, 100.0, 0.0],
           [100.0, 100.0, 0.0], [100.0, 100.0, 0.0]]
    ally = [[False, False, False]] * 4
    tables = {
        "spell_ap": XP.asarray([ap], dtype="float32"),
        "spell_rmin": XP.ones((1, 4, 3)),
        "spell_rmax": XP.full((1, 4, 3), 6.0),
        "spell_damage": XP.asarray([dmg], dtype="float32"),
        "spell_heal": XP.zeros((1, 4, 3)),
        "spell_element": XP.zeros((1, 4, 3), dtype="int32"),
        "spell_ally": XP.asarray([ally], dtype="bool"),
    }
    if with_ids:
        ids = [[8731.0, 999.0, 0.0], [999.0, 999.0, 0.0],
               [999.0, 999.0, 0.0], [999.0, 999.0, 0.0]]
        tables["spell_ids"] = XP.asarray([ids], dtype="float32")
    return spec, tables


def acts(spells, targets):
    return {"move": XP.asarray([[1, 1, 1, 1]], dtype="int32"),
            "spell": XP.asarray([list(spells)], dtype="int32"),
            "target": XP.asarray([list(targets)], dtype="int32")}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


def carry_contrat(state, source=0, rounds=-1.0, target=2):
    src = np.full((1, 4), -1, dtype=np.int32)
    rnd = np.zeros((1, 4), dtype=np.float32)
    held = np.full((1, 4), -1, dtype=np.int32)
    src[0, target] = source
    rnd[0, target] = rounds
    held[0, source] = target
    return {**state,
            "contrat_source": XP.asarray(src),
            "contrat_rounds": XP.asarray(rnd),
            "contractueur_target": XP.asarray(held)}


def passes(cfg=CFG):
    return acts([PASS] * 4, [0, 0, 0, 0])


class ArmAndAmplifyTests(unittest.TestCase):
    def test_cast_8731_arms_states_and_ally_hit_is_amplified(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        self.assertEqual(row(state, "contrat_source"), [-1, -1, -1, -1])
        state = step(state, acts([0, 0, PASS, PASS], [2, 2, 2, 2]),
                     tables, CFG)
        # 8731 armed Contrat on slot2 (permanent -1) + Contractueur on
        # the caster; the ally's same-step 100 hit then paid x1.05.
        self.assertEqual(row(state, "contrat_source"), [-1, -1, 0, -1])
        self.assertEqual(row(state, "contrat_rounds"),
                         [0.0, 0.0, -1.0, 0.0])
        self.assertEqual(row(state, "contractueur_target"),
                         [2, -1, -1, -1])
        self.assertEqual(row(state, "hp")[2], 895.0)

    def test_caster_and_ally_spell_damage_amplified_exact(self):
        spec, tables = board()
        state = carry_contrat(initial_state(spec, tables, CFG))
        # Caster slot1 (100) + ally slot0 (100), both post-resist x1.05.
        state = step(state, acts([1, 0, PASS, PASS], [2, 2, 2, 2]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[2], 1000.0 - 105.0 - 105.0)

    def test_spell_resist_is_post_resist_multiplier_not_points(self):
        # 50% resist + Contrat x1.05: floor(100*0.5)=50, *1.05 -> 52.
        # (A -5 resist-points reading would pay 55; the client formula
        # S=100-receivedMultiplierSpells pays 52.)
        spec, tables = board(res2=50.0)
        state = carry_contrat(initial_state(spec, tables, CFG))
        state = step(state, acts([PASS, 0, PASS, PASS], [0, 2, 2, 2]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[2], 1000.0 - 52.0)

    def test_enemy_team_cast_on_contracted_target_not_amplified(self):
        # Slot3 (boss's team) aims a hostile spell at the contracted
        # slot2: team_ok refuses it outright (no damage at all), and
        # the multiplier helper itself gates team mismatches to 1.0.
        spec, tables = board()
        state = carry_contrat(initial_state(spec, tables, CFG))
        state = step(state, acts([PASS, PASS, PASS, 0], [0, 0, 0, 2]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[2], 1000.0)
        team = XP.asarray([[0, 0, 1, 1]], dtype="int32")
        src = XP.asarray([[0, -1, 0, -1]], dtype="int32")
        rnd = XP.asarray([[0.0, 0.0, -1.0, 0.0]])
        tgt = XP.asarray([2], dtype="int32")
        rows = XP.arange(1)
        self.assertEqual(
            float(np.asarray(_contrat_mult(src, rnd, team, rows, tgt, 1))[0]),
            105.0)
        self.assertEqual(
            float(np.asarray(_contrat_mult(src, rnd, team, rows, tgt, 3))[0]),
            100.0)


class KillCreditTests(unittest.TestCase):
    def test_kill_by_ally_grants_caster_temporary_ap(self):
        spec, tables = board(hp=(1000.0, 1000.0, 200.0, 1000.0))
        state = initial_state(spec, tables, CFG)
        # Turn 1: contrat + ally 105 -> boss at 95.
        state = step(state, acts([0, 0, PASS, PASS], [2, 2, 2, 2]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[2], 95.0)
        state = step(state, passes(), tables, CFG)  # enemy turn
        # Turn 2: caster passes, ally lands the kill.
        state = step(state, acts([PASS, 0, PASS, PASS], [0, 2, 2, 2]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[2], 0.0)
        self.assertFalse(bool(np.asarray(state["alive"])[0][2]))
        # Contract fulfilled: links cleared, +2 AP temporary on the
        # caster (one acted-boundary tick spent: rounds 2 -> 1).
        self.assertEqual(row(state, "contrat_source"), [-1, -1, -1, -1])
        self.assertEqual(row(state, "contractueur_target"),
                         [-1, -1, -1, -1])
        self.assertEqual(row(state, "ap_mod"), [2.0, 0.0, 0.0, 0.0])
        self.assertEqual(row(state, "mod_rounds")[0], 1.0)
        # Enemy pass flips back: the refill carries ap_max + 2.
        state = step(state, passes(), tables, CFG)
        self.assertEqual(row(state, "ap")[0], 14.0)


class RecastPenaltyTests(unittest.TestCase):
    def _armed(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        state = step(state, acts([0, PASS, PASS, PASS], [2, 0, 0, 0]),
                     tables, CFG)
        state = step(state, passes(), tables, CFG)
        return state, tables

    def test_recast_same_target_removes_and_penalises(self):
        state, tables = self._armed()
        self.assertEqual(row(state, "hp")[0], 1000.0)
        state = step(state, acts([0, PASS, PASS, PASS], [2, 0, 0, 0]),
                     tables, CFG)
        # -20% of 1000 = 200 temporary HP, Contract removed.
        self.assertEqual(row(state, "hp")[0], 800.0)
        self.assertEqual(row(state, "contrat_hp_cut")[0], 200.0)
        self.assertEqual(row(state, "contrat_source")[2], -1)
        self.assertEqual(row(state, "contractueur_target")[0], -1)
        state = step(state, passes(), tables, CFG)  # enemy turn
        self.assertEqual(row(state, "hp")[0], 800.0)
        state = step(state, passes(), tables, CFG)  # caster turn ends
        self.assertEqual(row(state, "hp")[0], 1000.0)
        self.assertEqual(row(state, "contrat_hp_cut")[0], 0.0)

    def test_move_to_new_target_penalises_and_relinks(self):
        state, tables = self._armed()
        state = step(state, acts([0, PASS, PASS, PASS], [3, 0, 0, 0]),
                     tables, CFG)
        self.assertEqual(row(state, "hp")[0], 800.0)
        self.assertEqual(row(state, "contrat_source"), [-1, -1, -1, 0])
        self.assertEqual(row(state, "contractueur_target")[0], 3)


class DurationTickTests(unittest.TestCase):
    def test_timed_rounds_tick_on_holder_boundary_permanent_holds(self):
        spec, tables = board()
        state = carry_contrat(initial_state(spec, tables, CFG),
                              rounds=1.0)
        # Team-0 turn passes: the holder (boss team) has not acted.
        state = step(state, passes(), tables, CFG)
        self.assertEqual(row(state, "contrat_source")[2], 0)
        # Boss team turn passes: the last round is spent, links clear.
        state = step(state, passes(), tables, CFG)
        self.assertEqual(row(state, "contrat_source")[2], -1)
        self.assertEqual(row(state, "contractueur_target")[0], -1)

    def test_permanent_rounds_never_expire(self):
        spec, tables = board()
        state = carry_contrat(initial_state(spec, tables, CFG),
                              rounds=-1.0)
        for _ in range(4):
            state = step(state, passes(), tables, CFG)
        self.assertEqual(row(state, "contrat_source")[2], 0)
        self.assertEqual(row(state, "contractueur_target")[0], 2)


class GateTests(unittest.TestCase):
    def test_gate_off_creates_no_state_and_no_amplification(self):
        cfg = replace(CFG, contrat=False)
        spec, tables = board()
        state = initial_state(spec, tables, cfg)
        self.assertNotIn("contrat_source", state)
        state = step(state, acts([0, 0, PASS, PASS], [2, 2, 2, 2]),
                     tables, cfg)
        self.assertNotIn("contrat_source", state)
        self.assertEqual(row(state, "hp")[2], 900.0)  # plain 100

    def test_no_spell_ids_board_is_legacy(self):
        spec, tables = board(with_ids=False)
        state = initial_state(spec, tables, CFG)
        self.assertNotIn("contrat_source", state)
        state = step(state, acts([0, 0, PASS, PASS], [2, 2, 2, 2]),
                     tables, CFG)
        self.assertNotIn("contrat_source", state)
        self.assertEqual(row(state, "hp")[2], 900.0)


class TwinParityTests(unittest.TestCase):
    def test_sequential_and_team_agree_through_kill(self):
        hp = (1000.0, 1000.0, 200.0, 1000.0)
        spec, tables = board(hp=hp)
        # Team twin: contrat+ally, enemy pass, ally kill.
        st = initial_state(spec, tables, CFG)
        st = step(st, acts([0, 0, PASS, PASS], [2, 2, 2, 2]), tables, CFG)
        st = step(st, passes(), tables, CFG)
        st = step(st, acts([PASS, 0, PASS, PASS], [0, 2, 2, 2]),
                  tables, CFG)
        # Sequential twin: one micro-step per acting slot.
        cfg_s = replace(CFG, sequential_casts=True)
        ss = initial_state(spec, tables, cfg_s)
        # Micro-steps: a casting actor stays current until it passes
        # (AP is ample), so each cast is followed by its own pass.
        script = [([0, PASS, PASS, PASS], [2, 0, 0, 0]),   # caster casts
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0]),  # caster done
                  ([PASS, 0, PASS, PASS], [0, 2, 0, 0]),   # ally hit
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0]),  # ally done
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0]),  # boss pass
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0]),  # boss2 pass
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0]),  # caster pass
                  ([PASS, 0, PASS, PASS], [0, 2, 0, 0]),   # ally kill
                  ([PASS, PASS, PASS, PASS], [0, 0, 0, 0])]  # ally done
        for spells, targets in script:
            ss = step(ss, acts(spells, targets), tables, cfg_s)
        for key in ("hp", "ap_mod", "mod_rounds", "contrat_source",
                    "contrat_rounds", "contractueur_target", "alive"):
            np.testing.assert_array_equal(
                np.asarray(st[key]), np.asarray(ss[key]), err_msg=key)
        # Non-vacuity: the shared numbers are the contrat numbers.
        self.assertEqual(row(ss, "hp")[2], 0.0)
        self.assertEqual(row(ss, "ap_mod")[0], 2.0)


if __name__ == "__main__":
    unittest.main()
