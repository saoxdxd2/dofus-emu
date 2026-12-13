"""Client damage order + source-anchored buff ticks (w49-damageorder).

(F) Damage order, from beautified/script.js `_computeDamage` (L87044-65)
and helper `d` (L86719-29):
  S1  o = floor(base * (100 + stat%) / 100) + flatBonus        (L86723)
  S2  a = (o + spellModif) * efficiency% / 100                 (L86724)
  S3  r = trunc(a) * (1 + combo%)  -- trunc BEFORE combo       (L86725)
  S4  s = r * (1 + dealtMult%)                                 (L86726)
  S5  Q = max(0, s - flatReduction) * (100 - resist%) / 100
            * (100 - receivedMult%) / 100, unsigned            (L87160)
  S6  Q.truncate()                                             (L87163)
Env carries no efficiency/combo/dealt/received columns and crit lives in
the builder EV base, so S2-S4 are identities except lifesteal (S2
efficiency 50%, truncated at S3 before S5). The flat reduction is the
target's element characteristic (`flat_reduction` spec state, [B,N,5],
default absent = 0), subtracted at S5 BEFORE the resist %. The resist
cap for Touch PLAYER actors is 35% (`l = max(35, 100 - res)`,
user-verified live rule; the PC script reads MAX_RESISTANCE=50 at
L87093/L66885, superseded for Touch). It applies only to player
characters: env team 0 is the player side (slots < allies) and team 1
the monsters/summons, so the cap keys on the victim's team == 0 and
monsters/summons stay uncapped.

(B) Duration anchor (script.js:60086, L60753-64, L61124-25): at a
fighter's turn start, buffs whose `aliveSource` is that fighter
decrement; dead/missing sources fall back to ticking at the TARGET's
turn start; duration -1 (permanent) never moves. Env pools (resist/
power/range/range-spell) and the 776 erosion bonus now store the
source ACTOR slot (`*_actor_src`, -1 = none recorded) and tick at the
source's turn start in both step twins: team-step flip into the
source's team, sequential-step transition of `turn_pos` onto the
source. The 776 bonus is sourced from the attacker who armed it on the
victim, so it ticks at the attacker's turns, not the victim's.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (
    Config, _elem_total, _price_damage, _price_steal, initial_state, step,
)

CFG1 = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
              casts_per_turn=1)


def board1(dmg=100.0, power=(0.0, 0.0), res=None, flat=None, elem=0,
           hp=(1000.0, 1000.0)):
    """1v1: slot 0 (player) and slot 1 (monster) both cast spell 0
    hostile at the other with `dmg` of `elem`."""
    spec = {
        "hp": XP.asarray([list(hp)], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.asarray([list(power)], dtype="float32"),
        "res": XP.zeros((1, 2, 5)) if res is None else XP.asarray(res, dtype="float32"),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    if flat is not None:
        spec["flat_reduction"] = XP.asarray(flat, dtype="float32")

    def both(v0, v1, dtype="float32"):
        return XP.asarray([[[v0, v1], [v0, v1]]], dtype=dtype)

    tables = {
        "spell_ap": both(3.0, 3.0),
        "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0),
        "spell_damage": both(dmg, dmg),
        "spell_heal": both(0.0, 0.0),
        "spell_element": both(elem, elem, "int32"),
        "spell_ally": both(False, False, "bool"),
    }
    return spec, tables


def acts1(spell, target):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def hp_row(state):
    return np.asarray(state["hp"])[0].tolist()


class StageFormulaTests(unittest.TestCase):
    """Hand-computed client stages on the pricing helpers."""

    def test_s1_floor_before_resist_truncation(self):
        # base 33, power +10%: S1 floor(36.3) = 36; S6 floor(36*.8) = 28.
        # Old single-floor: floor(36.3*.8) = floor(29.04) = 29.
        got = float(np.asarray(_price_damage(
            XP.asarray(33.0), XP.asarray(10.0), XP.asarray(20.0))))
        self.assertEqual(got, 28.0)
        # base 10, power +15%: S1 floor(11.5) = 11; floor(11*.85) = 9.
        got = float(np.asarray(_price_damage(
            XP.asarray(10.0), XP.asarray(15.0), XP.asarray(15.0))))
        self.assertEqual(got, 9.0)

    def test_flat_reduction_pre_resist_order_matters(self):
        # S5 order: (100 - 30) * (100-50)/100 = 35. Subtracting the flat
        # AFTER resist would give 50 - 30 = 20.
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(50.0),
            flat=XP.asarray(30.0))))
        self.assertEqual(got, 35.0)
        # Flat floors at 0 (unsigned Q, L87160): 50 - 80 -> 0, never negative.
        got = float(np.asarray(_price_damage(
            XP.asarray(50.0), XP.asarray(0.0), XP.asarray(0.0),
            flat=XP.asarray(80.0))))
        self.assertEqual(got, 0.0)

    def test_player_resist_cap_vs_monster_uncapped(self):
        # Touch cap 35: player resist 80 -> effective 35 -> 100*.65 = 65.
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(80.0),
            player=XP.asarray(True))))
        self.assertEqual(got, 65.0)
        # Monster victim (uncapped): resist 80 -> 100*.2 = 20.
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(80.0),
            player=XP.asarray(False))))
        self.assertEqual(got, 20.0)
        # Negative resist is untouched by the cap (min(res, 35)).
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(-20.0),
            player=XP.asarray(True))))
        self.assertEqual(got, 120.0)
        # Boundary 35/36/50: at the Touch cap and above it the player
        # victim still takes 65 (effective resist clamped to 35); the
        # monster victim at resist 50 is uncapped and takes 50.
        for res in (35.0, 36.0, 50.0):
            got = float(np.asarray(_price_damage(
                XP.asarray(100.0), XP.asarray(0.0), XP.asarray(res),
                player=XP.asarray(True))))
            self.assertEqual(got, 65.0)
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(50.0),
            player=XP.asarray(False))))
        self.assertEqual(got, 50.0)
        # Below the cap the player resist stands: 30 -> 70.
        got = float(np.asarray(_price_damage(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(30.0),
            player=XP.asarray(True))))
        self.assertEqual(got, 70.0)

    def test_steal_truncates_halving_before_flat_and_resist(self):
        # Lifesteal (L86825-27, extraMultiplier 0.5 as efficiency 50):
        # S1 floor(100) = 100; S3 trunc(100*.5) = 50; S5 (50-30)*.5 = 10.
        got = float(np.asarray(_price_steal(
            XP.asarray(100.0), XP.asarray(0.0), XP.asarray(50.0),
            flat=XP.asarray(30.0))))
        self.assertEqual(got, 10.0)
        # S1 floor(33*1.1)=36; halved trunc 18; res 20% -> floor(14.4)=14.
        got = float(np.asarray(_price_steal(
            XP.asarray(33.0), XP.asarray(10.0), XP.asarray(20.0))))
        self.assertEqual(got, 14.0)

    def test_per_element_stages_and_flat_slot(self):
        # Earth 33 at +10 power, resist 80, flat 6, player victim:
        # S1 floor(36.3)=36; (36-6)*.65 (Touch-capped resist 35) = 19.5 -> 19.
        dmg = XP.asarray([[0.0, 33.0, 0.0, 0.0, 0.0]], dtype="float32")
        pwr = XP.asarray([[0.0, 10.0, 0.0, 0.0, 0.0]], dtype="float32")
        res = XP.asarray([[0.0, 80.0, 0.0, 0.0, 0.0]], dtype="float32")
        flat = XP.asarray([[0.0, 6.0, 0.0, 0.0, 0.0]], dtype="float32")
        got = float(np.asarray(_elem_total(
            dmg, pwr, res, flat, XP.asarray([True])))[0])
        self.assertEqual(got, 19.0)
        # Monster victim: (36-6)*.2 = 6.
        got = float(np.asarray(_elem_total(
            dmg, pwr, res, flat, XP.asarray([False])))[0])
        self.assertEqual(got, 6.0)


class StepDamageOrderTests(unittest.TestCase):
    """The staged formula through a real step, both cap scopes."""

    def test_monster_victim_resist_uncapped(self):
        # Player (power 0) hits monster with 80% resist: uncapped 20.
        res = [[[0.0] * 5, [80.0] * 5]]
        spec, tables = board1(res=res)
        state = step(initial_state(spec, tables, CFG1), acts1(0, 1),
                     tables, CFG1)
        self.assertEqual(hp_row(state), [1000.0, 980.0])

    def test_player_victim_resist_capped_at_35(self):
        # Monster hits player with 80% resist: Touch-capped to 35 ->
        # takes 65.
        res = [[[80.0] * 5, [0.0] * 5]]
        spec, tables = board1(res=res)
        state = initial_state(spec, tables, CFG1)
        state = step(state, acts1(CFG1.spells, 0), tables, CFG1)  # pass
        state = step(state, acts1(0, 0), tables, CFG1)  # monster hits
        self.assertEqual(hp_row(state), [935.0, 1000.0])

    def test_flat_pre_resist_through_step(self):
        # Player hits monster: dmg 100, monster neutral flat 30, resist
        # 50 (monster uncapped): (100-30)*.5 = 35.
        res = [[[0.0] * 5, [50.0] * 5]]
        flat = [[[0.0] * 5, [30.0, 0.0, 0.0, 0.0, 0.0]]]
        spec, tables = board1(res=res, flat=flat)
        state = step(initial_state(spec, tables, CFG1), acts1(0, 1),
                     tables, CFG1)
        self.assertEqual(hp_row(state), [1000.0, 965.0])

    def test_s1_truncation_through_step(self):
        # dmg 33 at +10 power vs 20% resist monster: staged 28 (see
        # StageFormulaTests); player power is slot-0 spec power.
        res = [[[0.0] * 5, [20.0] * 5]]
        spec, tables = board1(dmg=33.0, power=(10.0, 0.0), res=res)
        state = step(initial_state(spec, tables, CFG1), acts1(0, 1),
                     tables, CFG1)
        self.assertEqual(hp_row(state), [1000.0, 972.0])


# --- 2v2 anchor boards -------------------------------------------------

CFG22 = Config(allies=2, enemies=2, spells=3, max_rounds=16, max_dist=12,
               casts_per_turn=1)


def board22(buff_dur=1.0, buff_power=100.0, dmg=100.0, with_erosion=False):
    """Slots 0,1 = player team; 2,3 = monsters. Spell 0: hostile damage
    `dmg`. Spell 1: ally +power% buff (`buff_power`, duration
    `buff_dur`). Optionally spell 2: ally 776 (+15, duration `buff_dur`)."""
    spec = {
        "hp": XP.asarray([[1000.0] * 4], dtype="float32"),
        "max_hp": XP.asarray([[1000.0] * 4], dtype="float32"),
        "ap_max": XP.asarray([[12.0] * 4], dtype="float32"),
        "mp_max": XP.asarray([[6.0] * 4], dtype="float32"),
        "power": XP.zeros((1, 4)),
        "res": XP.zeros((1, 4, 5)),
        "dist": XP.full((1, 4, 4), 3.0, dtype="float32"),
        "initiative": XP.asarray([[0, 1, 2, 3]], dtype="int32"),
        "alive": XP.asarray([[True] * 4]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    eye = np.eye(4, dtype=np.float32)
    spec["dist"] = XP.asarray(np.where(eye > 0, 0.0, 3.0)[None], dtype="float32")

    def tab(vals):
        arr = np.zeros((1, 4, 3), dtype=np.float32)
        for a in range(4):
            for sl, v in vals.items():
                arr[0, a, sl] = v
        return XP.asarray(arr)

    tables = {
        "spell_ap": tab({0: 3.0, 1: 3.0, 2: 3.0}),
        "spell_rmin": tab({0: 1.0, 1: 1.0, 2: 1.0}),
        "spell_rmax": tab({0: 6.0, 1: 6.0, 2: 6.0}),
        "spell_damage": tab({0: dmg}),
        "spell_heal": tab({}),
        "spell_element": XP.zeros((1, 4, 3), dtype="int32"),
        "spell_ally": XP.asarray(np.broadcast_to(
            np.array([False, True, True], dtype=bool), (1, 4, 3)).copy()),
        "spell_duration": tab({1: buff_dur, 2: buff_dur}),
        "spell_buff_power": tab({1: buff_power}),
        "spell_buff_resist": XP.zeros((1, 4, 3, 5)),
        "spell_buff_ap": tab({}),
        "spell_buff_mp": tab({}),
        "spell_buff_duration": tab({}),
        "spell_range_delta": tab({}),
        "spell_range_spell_delta": tab({}),
        "spell_range_spell": tab({}),
        "spell_range_steal": tab({}),
        "spell_range_lock": tab({}),
        "spell_range_lock_spell": tab({}),
        "spell_range_can_boost": tab({0: 1.0, 1: 1.0, 2: 1.0}),
        "spell_ids": tab({0: 500.0, 1: 501.0, 2: 502.0}),
    }
    if with_erosion:
        tables["spell_erosion_pct"] = tab({2: 15.0})
        tables["spell_erosion_duration"] = tab({2: buff_dur})
    return spec, tables


def acts22(spells, targets, cfg=CFG22):
    return {"move": XP.ones((1, 4), dtype="int32"),
            "spell": XP.asarray([list(spells)], dtype="int32"),
            "target": XP.asarray([list(targets)], dtype="int32")}


PASS = CFG22.spells


class TeamAnchorTests(unittest.TestCase):
    """Team twin: source-order expiry at the flip into the source team."""

    def test_same_team_buff_survives_arming_step_expires_at_source_flip(self):
        # Slot 0 buffs slot 1 (same team) +100 power, duration 1.
        # Old holder anchor ticked it out at the arming step's end.
        # Client: it ticks at slot 0's NEXT turn start -- the flip back
        # into team 0 at the end of team 1's step -- so after step 1 it
        # still stands (rounds 1), and it is gone before team 0 acts
        # again in step 3.
        spec, tables = board22(buff_dur=1.0)
        state = initial_state(spec, tables, CFG22)
        # Step 1 (team 0): slot0 buffs slot1; slot1 hits slot2 raw
        # (pools fold at step entry, so the just-armed buff cannot bite
        # inside its own step -- pre-existing snapshot rule).
        state = step(state, acts22([1, 0, PASS, PASS], [1, 2, 0, 0]),
                     tables, CFG22)
        self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 100.0)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 1.0,
                         "duration-1 same-team buff must survive its arming step")
        self.assertEqual(float(np.asarray(state["power_actor_src"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["hp"])[0, 2]), 900.0)
        # Step 2 (team 1 passes): the flip into team 0 is slot 0's turn
        # start -> the buff spends its round and expires.
        state = step(state, acts22([PASS] * 4, [0] * 4), tables, CFG22)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["power_actor_src"])[0, 1]), -1.0)
        # Step 3 (team 0): slot1's hit pays the raw 100, not 200.
        state = step(state, acts22([PASS, 0, PASS, PASS], [0, 2, 0, 0]),
                     tables, CFG22)
        self.assertEqual(float(np.asarray(state["hp"])[0, 2]), 800.0)

    def test_permanent_minus_one_never_ticks_team(self):
        spec, tables = board22(buff_dur=-1.0)
        state = initial_state(spec, tables, CFG22)
        state = step(state, acts22([1, PASS, PASS, PASS], [1, 0, 0, 0]),
                     tables, CFG22)
        for _ in range(3):
            state = step(state, acts22([PASS] * 4, [0] * 4), tables, CFG22)
            self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), -1.0)
            self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 100.0)

    def test_erosion776_same_team_anchor_team_twin(self):
        # Slot 0 arms 776 (+15) on ally slot 1, duration 1. Under the
        # old holder tick it would spend its round at the end of the
        # arming step; source-anchored it stands through step 1 and
        # expires at the flip into team 0 ending step 2.
        spec, tables = board22(buff_dur=1.0, with_erosion=True)
        state = initial_state(spec, tables, CFG22)
        state = step(state, acts22([2, PASS, PASS, PASS], [1, 0, 0, 0]),
                     tables, CFG22)
        self.assertEqual(float(np.asarray(state["erosion_bonus"])[0, 1]), 15.0)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 1.0)
        self.assertEqual(float(np.asarray(state["erosion_actor_src"])[0, 1]), 0.0)
        state = step(state, acts22([PASS] * 4, [0] * 4), tables, CFG22)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["erosion_bonus"])[0, 1]), 0.0)


class SeqAnchorTests(unittest.TestCase):
    """Sequential twin: ticks land on turn_pos transitions onto the
    source (or, for a dead source, onto the holder)."""

    def _seq(self, buff_dur=1.0, **kw):
        cfg = replace(CFG22, sequential_casts=True)
        spec, tables = board22(buff_dur=buff_dur, **kw)
        return initial_state(spec, tables, cfg), tables, cfg

    def test_same_team_buff_expires_at_source_turn_start_not_holder_flip(self):
        # Distinguishing scenario: slot0 (source) acts before slot1
        # (holder) in round 1. The buff must expire at slot0's round-2
        # turn start -- AFTER slot1's round-1 turn and the whole enemy
        # round -- not at the team flip closing round 1 (old holder
        # tick) and not at slot1's own round-1 turn start.
        state, tables, cfg = self._seq(buff_dur=1.0)
        # slot0 casts buff on slot1.
        state = step(state, acts22([1, PASS, PASS, PASS], [1, 0, 0, 0], cfg),
                     tables, cfg)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 1.0)
        # slot0 passes -> turn_pos advances to slot1 (holder start; the
        # source is alive, so NO tick here).
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 1)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 1.0,
                         "holder's own turn start must not tick a live-source buff")
        # slot1 hits slot2 buffed: 100 at +100% power = 200 (S1 200, res 0).
        state = step(state, acts22([PASS, 0, PASS, PASS], [0, 2, 0, 0], cfg),
                     tables, cfg)
        self.assertEqual(float(np.asarray(state["hp"])[0, 2]), 800.0)
        # slot1 passes -> flip to team 1 (dest slot2). Old holder tick
        # expired the buff HERE; source anchor keeps it standing.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 2)
        self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 100.0,
                         "buff must survive the round-1 team flip until source start")
        # slot2, slot3 pass -> flip dest slot0 = SOURCE turn start: tick.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 0)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 0.0)
        # slot0 passes -> slot1 acts in round 2: hit pays raw 100.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        state = step(state, acts22([PASS, 0, PASS, PASS], [0, 2, 0, 0], cfg),
                     tables, cfg)
        self.assertEqual(float(np.asarray(state["hp"])[0, 2]), 700.0)

    def test_dead_source_falls_back_to_holder_turn_start(self):
        # Slot0 arms slot1 (duration 1), then dies before anything
        # ticks. Client L60764: with the source dead, the buff ticks at
        # the TARGET's turn start. The next advance lands on slot1
        # (slot0 is skipped dead) -- that transition must spend the round.
        state, tables, cfg = self._seq(buff_dur=1.0)
        state = step(state, acts22([1, PASS, PASS, PASS], [1, 0, 0, 0], cfg),
                     tables, cfg)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 1.0)
        # Kill the source outright (state surgery, as a resumed fight).
        hp = np.asarray(state["hp"]).copy(); hp[0, 0] = 0.0
        alive = np.asarray(state["alive"]).copy(); alive[0, 0] = False
        state = {**state, "hp": XP.asarray(hp), "alive": XP.asarray(alive)}
        # turn_pos still sits on the dead slot0: this step advances to
        # slot1 -- the holder's turn start -- and the fallback tick fires.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 1)
        self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), 0.0,
                         "dead source must tick at the holder's turn start")
        self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 0.0)

    def test_permanent_minus_one_never_ticks_seq(self):
        state, tables, cfg = self._seq(buff_dur=-1.0)
        state = step(state, acts22([1, PASS, PASS, PASS], [1, 0, 0, 0], cfg),
                     tables, cfg)
        for _ in range(4):
            state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
            self.assertEqual(float(np.asarray(state["power_rounds"])[0, 1]), -1.0)
            self.assertEqual(float(np.asarray(state["power_mod"])[0, 1]), 100.0)


class ErosionSeqAnchorTests(unittest.TestCase):
    def test_776_ticks_at_attacker_turn_start_seq(self):
        # Slot0 arms 776 on ally slot1 (duration 1): must survive slot1's
        # round-1 turn and the enemy round, expiring exactly at slot0's
        # round-2 turn start (the flip dest). The old flip tick expired
        # it at the round-1 team flip (transition onto slot2).
        cfg = replace(CFG22, sequential_casts=True)
        spec, tables = board22(buff_dur=1.0, with_erosion=True)
        state = initial_state(spec, tables, cfg)
        state = step(state, acts22([2, PASS, PASS, PASS], [1, 0, 0, 0], cfg),
                     tables, cfg)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 1.0)
        self.assertEqual(float(np.asarray(state["erosion_actor_src"])[0, 1]), 0.0)
        # slot0 pass -> dest slot1 (holder start, source alive): no tick.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 1.0)
        # slot1 pass -> flip dest slot2: still no tick (source anchor).
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 2)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 1.0)
        self.assertEqual(float(np.asarray(state["erosion_bonus"])[0, 1]), 15.0)
        # slot2, slot3 pass -> flip dest slot0 (source start): expires.
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        state = step(state, acts22([PASS] * 4, [0] * 4, cfg), tables, cfg)
        self.assertEqual(int(np.asarray(state["turn_pos"])[0]), 0)
        self.assertEqual(float(np.asarray(state["erosion_rounds"])[0, 1]), 0.0)
        self.assertEqual(float(np.asarray(state["erosion_bonus"])[0, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
