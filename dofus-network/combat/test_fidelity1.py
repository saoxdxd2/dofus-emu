"""Client-fidelity batch 1 (w49-fidelity1) against REPORT.md formulas.

(A) Slide collision pays the client formula
    trunc(max(0,(level/2 + pushBonus - pushReduction + 32) * force
    / 2^(2+chainIndex))) (script.js:86688), force = blocked residual
    distance, halving per chain victim, no element resist, shield
    bypassed. Boards carrying spec `level` get the formula + chain
    train-pushes; boards without it keep the legacy flat-50 slide bit
    for bit (pinned at the end of the collision class).
(C) Timed shields expire per grant (w52-healshield): duration from
    `spell_buff_duration` (else `spell_duration`); each grant ticks
    at its SOURCE's turn start (script.js:60086, :60753-64) and
    expiry subtracts the grant's own delta (:61361-64). The scalar
    `shield_rounds` mirror keeps its old holder-acted tick for
    resumed-state compatibility but drives no pool when grant state
    is carried; -1 permanent persists; no duration source (or a
    0/no-duration row) keeps the never-expire legacy pool.
(D) AP/MP buffs move CURRENT ap/mp immediately at cast (client
    script.js:61395-99), clamped >= 0, while `ap_mod`/`mp_mod` still
    track the max delta for the turn-start refill (no double count):
    an ally gain is spendable by a not-yet-acted teammate the same
    team turn.
(E) Erosion booking is post-resist PRE-shield everywhere (client
    script.js:87163): main casts, _rule_cast, TB/TE ticks and zone
    segments (HP loss + shield spent). Pool-absorbed damage still
    erodes nothing (see test_erosion.py).
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, _collision_pay, initial_state,
                                  step)


def row(state, key):
    return np.asarray(state[key])[0].tolist()


# ---------------------------------------------------------------------------
# (A) collision formula unit pins
# ---------------------------------------------------------------------------

class CollisionPayFormulaTests(unittest.TestCase):
    def pay(self, level, bonus, reduction, force, chain):
        return float(np.asarray(_collision_pay(
            XP.asarray(float(level)), XP.asarray(float(bonus)),
            XP.asarray(float(reduction)), XP.asarray(float(force)),
            chain)))

    def test_client_values_and_chain_halving(self):
        # Level 200, no bonuses: base 132; force 3.
        self.assertEqual(99.0, self.pay(200, 0, 0, 3, 0))    # 132*3/4
        self.assertEqual(49.0, self.pay(200, 0, 0, 3, 1))    # trunc(49.5)
        self.assertEqual(24.0, self.pay(200, 0, 0, 3, 2))    # trunc(24.75)
        # force 1, chain 0: 132/4 = 33.
        self.assertEqual(33.0, self.pay(200, 0, 0, 1, 0))

    def test_bonus_reduction_and_negative_base(self):
        # base = 100 + 10 - 5 + 32 = 137; force 2 chain 0: trunc(68.5).
        self.assertEqual(68.0, self.pay(200, 10, 5, 2, 0))
        # Reduction past the base floors at zero, never negative.
        self.assertEqual(0.0, self.pay(0, 0, 100, 3, 0))
        self.assertEqual(0.0, self.pay(200, 0, 0, 0, 0))


# ---------------------------------------------------------------------------
# (A)+(E) grid collision integration (synthetic arenas, mechanics pattern)
# ---------------------------------------------------------------------------

def _install(flags, mid):
    from combat.encounter import grid_arenas as ga
    arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                           with_los=True)
    ga._CACHE[(arena.map_id, True)] = arena
    ga._CACHE[(arena.map_id, False)] = arena
    return arena, mid


def _pt(base, dx, dy):
    from combat.encounter import grid_arenas as ga
    ox, oy = ga.cell_point(base)
    return ga.POINT_OF[(ox + dx, oy + dy)]


def _grid_board(cells, aid, *, level=None, push=3.0, hp=1000.0, res=None,
                sequential=False, push_bonus=None, push_reduction=None):
    n = len(cells)

    def rowv(value, dtype=np.float32):
        arr = np.full((1, n, 2), value, dtype)
        arr[0, :, 1] = 0
        return XP.asarray(arr)

    tables = {
        # Cost 12 = ap_max: exactly one push cast per turn (a second
        # repetition would pay collision again and blur the pin).
        "spell_ap": rowv(12.0), "spell_rmin": rowv(1.0),
        "spell_rmax": rowv(10.0), "spell_damage": rowv(0.0),
        "spell_heal": rowv(0.0), "spell_element": rowv(0, np.int32),
        "spell_ally": rowv(False, bool),
        "spell_push": rowv(push),
        "spell_shield": XP.zeros((1, n, 2), dtype=np.float32),
    }
    spec = {
        "hp": XP.asarray([[hp] * n], dtype=np.float32),
        "max_hp": XP.asarray([[hp] * n], dtype=np.float32),
        "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
        "mp_max": XP.asarray([[3.0] * n], dtype=np.float32),
        "power": XP.zeros((1, n)),
        "res": XP.asarray(np.zeros((1, n, 5), dtype=np.float32)
                          if res is None else res),
        "dist": XP.asarray([[3.0] * n], dtype=np.float32),
        "initiative": XP.zeros((1, n)),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([0], dtype=np.int32),
        "cell": XP.asarray([cells], dtype=np.int32),
        "arena_id": XP.asarray([aid], dtype=np.int32),
    }
    if level is not None:
        spec["level"] = XP.asarray([list(level)], dtype=np.float32)
    if push_bonus is not None:
        spec["push_bonus"] = XP.asarray([list(push_bonus)], dtype=np.float32)
    if push_reduction is not None:
        spec["push_reduction"] = XP.asarray(
            [list(push_reduction)], dtype=np.float32)
    allies = 1
    cfg = Config(allies=allies, enemies=n - allies, spells=2, max_rounds=8,
                 max_dist=12, casts_per_turn=4,
                 sequential_casts=sequential)
    return spec, tables, cfg


def _gacts(moves, spells, targets):
    return {"move": XP.asarray([moves], dtype=np.int32),
            "spell": XP.asarray([spells], dtype=np.int32),
            "target": XP.asarray([targets], dtype=np.int32)}


class GridCollisionFormulaTests(unittest.TestCase):
    def test_wall_collision_formula_bypasses_resist_and_shield(self):
        # Push 3 toward a wall at +3: victim slides 1 cell, residual
        # force 2. Level 200: trunc(132*2/4) = 66 -- ignoring the
        # victim's 20% neutral resist and its 50 shield (both bypassed).
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[_pt(base, 3, 0)] = 0
        _arena, aid = _install(flags, 999841)
        res = np.zeros((1, 2, 5), dtype=np.float32)
        res[0, 1, 0] = 20.0
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 0)], aid,
            level=[200.0, 200.0], res=res)
        state = initial_state(spec, tables, cfg)
        shield = np.array(state["shield"], copy=True)
        shield[0, 1] = 50.0
        state["shield"] = XP.asarray(shield)
        state = step(state, _gacts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(_pt(base, 2, 0), int(state["cell"][0, 1]))
        self.assertEqual(934.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(50.0, float(np.asarray(state["shield"])[0, 1]),
                         "formula collision must bypass the shield pool")
        # Erosion books the full formula amount (pre-shield nominal),
        # floored per hit (w52-fix-pricing booking at base 2591573):
        # floor(66 * 10/100) = 6, not the float 6.6.
        self.assertAlmostEqual(6.0, float(np.asarray(
            state["erosion_total"])[0, 1]), places=5)

    def test_chain_push_halves_secondary_victim(self):
        # Caster +0, victim +1, second enemy +2, free +3, wall +4.
        # Push 3: second is train-shifted to +3, victim to +2, then the
        # wall blocks both. Residuals: primary travelled 1 -> force 2
        # pays 66 (chain 0); secondary travelled 1 -> force 2 pays
        # trunc(132*2/8) = 33 (chain 1).
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[_pt(base, 4, 0)] = 0
        _arena, aid = _install(flags, 999842)
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 0), _pt(base, 2, 0)], aid,
            level=[200.0, 200.0, 200.0])
        state = initial_state(spec, tables, cfg)
        state = step(state, _gacts([1, 1, 1], [0, 2, 2], [1, 0, 0]),
                     tables, cfg)
        self.assertEqual(_pt(base, 2, 0), int(state["cell"][0, 1]))
        self.assertEqual(_pt(base, 3, 0), int(state["cell"][0, 2]),
                         "secondary actor must be chain-pushed")
        hp = np.asarray(state["hp"])[0]
        self.assertEqual(934.0, float(hp[1]))
        self.assertEqual(967.0, float(hp[2]))

    def test_push_spending_its_distance_pays_no_formula_damage(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        _arena, aid = _install(np.full(ga.NB_CELLS, 3, np.int32), 999843)
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 0)], aid,
            level=[200.0, 200.0], push=2.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, _gacts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(_pt(base, 3, 0), int(state["cell"][0, 1]))
        self.assertEqual(1000.0, float(np.asarray(state["hp"])[0, 1]))

    def test_diagonal_residual_weights_two_per_step(self):
        # Diagonal push 3: victim travels one diagonal (weight 2),
        # then a wall at the next diagonal cell blocks. Residual
        # force = 3 - 2 = 1 -> trunc(132*1/4) = 33.
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[_pt(base, 3, 3)] = 0
        _arena, aid = _install(flags, 999844)
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 1)], aid,
            level=[200.0, 200.0])
        state = initial_state(spec, tables, cfg)
        state = step(state, _gacts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(_pt(base, 2, 2), int(state["cell"][0, 1]))
        self.assertEqual(967.0, float(np.asarray(state["hp"])[0, 1]))

    def test_sequential_twin_pays_formula(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[_pt(base, 3, 0)] = 0
        _arena, aid = _install(flags, 999845)
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 0)], aid,
            level=[200.0, 200.0], sequential=True)
        state = initial_state(spec, tables, cfg)
        # Actor 0 casts the push (micro-step 1), then passes (step 2
        # flips the turn); the formula damage landed on step 1.
        state = step(state, _gacts([1, 1], [0, 2], [1, 0]), tables, cfg)
        state = step(state, _gacts([1, 1], [2, 2], [0, 0]), tables, cfg)
        self.assertEqual(_pt(base, 2, 0), int(state["cell"][0, 1]))
        self.assertEqual(934.0, float(np.asarray(state["hp"])[0, 1]))

    def test_legacy_board_without_level_keeps_flat50(self):
        # No spec `level`: the pre-fidelity behaviour bit for bit --
        # flat 50 through neutral resist (20% -> 40), shield absorbs
        # 10 of it, slide stops at the wall cell +2 as before.
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[_pt(base, 3, 0)] = 0
        _arena, aid = _install(flags, 999846)
        res = np.zeros((1, 2, 5), dtype=np.float32)
        res[0, 1, 0] = 20.0
        spec, tables, cfg = _grid_board(
            [_pt(base, 0, 0), _pt(base, 1, 0)], aid, res=res)
        state = initial_state(spec, tables, cfg)
        self.assertNotIn("level", state)
        shield = np.array(state["shield"], copy=True)
        shield[0, 1] = 10.0
        state["shield"] = XP.asarray(shield)
        state = step(state, _gacts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(_pt(base, 2, 0), int(state["cell"][0, 1]))
        self.assertEqual(970.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["shield"])[0, 1]))


# ---------------------------------------------------------------------------
# (C) shield expiry
# ---------------------------------------------------------------------------

SH_CFG = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
                casts_per_turn=1)


def shield_board(extra=None, cfg=SH_CFG):
    """1v1: slot0 hostile hit (100), slot1 ally self-shield (30)."""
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

    def both(slot0, slot1, dtype="float32"):
        return XP.asarray([[[slot0, slot1], [slot0, slot1]]], dtype=dtype)

    tables = {
        "spell_ap": both(3.0, 12.0),
        "spell_rmin": both(1.0, 1.0),
        "spell_rmax": both(6.0, 6.0),
        "spell_damage": both(100.0, 0.0),
        "spell_heal": both(0.0, 500.0),
        "spell_element": both(0, 0, "int32"),
        "spell_ally": both(False, True, "bool"),
        "spell_shield": both(0.0, 30.0),
    }
    for key, value in (extra or {}).items():
        tables[key] = XP.asarray(value, dtype="float32")
    return spec, tables


def s_acts(spell, target, move=1):
    return {"move": XP.asarray([[move, move]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


PASS = SH_CFG.spells


class ShieldExpiryTests(unittest.TestCase):
    def test_timed_shield_expires_at_source_turn_start(self):
        # Duration 2 via spell_buff_duration, self-shield (source =
        # holder). w52-healshield per-grant expiry: the grant ticks at
        # the SOURCE's turn start (script.js:60086, :60753-64) -- in
        # team steps the flips INTO the holder's team (enemy-step
        # closes) -- spending 2->1 at the first, 1->0 (its own 30
        # subtracted) at the second. The legacy `shield_rounds`
        # mirror still ticks holder-acted (2->1 at the cast turn's
        # close, ->0 at the holder's next close) but drives no pool.
        extra = {"spell_buff_duration": [[[0.0, 2.0], [0.0, 2.0]]]}
        spec, tables = shield_board(extra=extra)
        state = initial_state(spec, tables, SH_CFG)
        self.assertIn("shield_rounds", state)
        state = step(state, s_acts(1, 0), tables, SH_CFG)  # self-shield
        self.assertEqual([30.0, 0.0], row(state, "shield"))
        self.assertEqual([1.0, 0.0], row(state, "shield_rounds"))
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)  # enemy pass
        self.assertEqual([30.0, 0.0], row(state, "shield"),
                         "first source turn start spends grant round 1")
        self.assertEqual([1.0, 0.0], row(state, "shield_rounds"))
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)  # holder pass
        self.assertEqual([30.0, 0.0], row(state, "shield"),
                         "holder close flips to the enemy: no source tick")
        self.assertEqual([0.0, 0.0], row(state, "shield_rounds"))
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)  # enemy pass
        self.assertEqual([0.0, 0.0], row(state, "shield"),
                         "second source turn start expires the grant")
        self.assertEqual([0.0, 0.0], row(state, "shield_rounds"))

    def test_spell_duration_fallback_arms_timer(self):
        # No buff-duration table: spell_duration on the shield row (2)
        # arms the same grant (w52-healshield: expires at the second
        # source turn start, the flip closing the second enemy step
        # in this script -- see test_timed_shield_expires_at_source_turn_start).
        extra = {"spell_duration": [[[0.0, 2.0], [0.0, 2.0]]]}
        spec, tables = shield_board(extra=extra)
        state = initial_state(spec, tables, SH_CFG)
        self.assertIn("shield_rounds", state)
        state = step(state, s_acts(1, 0), tables, SH_CFG)
        self.assertEqual([1.0, 0.0], row(state, "shield_rounds"))
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        self.assertEqual([30.0, 0.0], row(state, "shield"),
                         "one source tick spent; grant still live")
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        self.assertEqual([0.0, 0.0], row(state, "shield"))

    def test_permanent_shield_never_expires(self):
        extra = {"spell_buff_duration": [[[0.0, -1.0], [0.0, -1.0]]]}
        spec, tables = shield_board(extra=extra)
        state = initial_state(spec, tables, SH_CFG)
        state = step(state, s_acts(1, 0), tables, SH_CFG)
        self.assertEqual([-1.0, 0.0], row(state, "shield_rounds"))
        for _ in range(3):
            state = step(state, s_acts(PASS, 0), tables, SH_CFG)
            self.assertEqual([30.0, 0.0], row(state, "shield"))
            self.assertEqual([-1.0, 0.0], row(state, "shield_rounds"))

    def test_legacy_board_without_duration_source_never_expires(self):
        spec, tables = shield_board()
        state = initial_state(spec, tables, SH_CFG)
        self.assertNotIn("shield_rounds", state)
        state = step(state, s_acts(1, 0), tables, SH_CFG)
        self.assertEqual([30.0, 0.0], row(state, "shield"))
        self.assertNotIn("shield_rounds", state)
        for _ in range(2):
            state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        self.assertEqual([30.0, 0.0], row(state, "shield"))

    def test_zero_duration_row_pins_permanent(self):
        # spell_duration table carried but the shield row records 0
        # (no duration recorded for that row): grant keeps the legacy
        # never-expire pool via the -1 pin.
        extra = {"spell_duration": [[[0.0, 0.0], [0.0, 0.0]]]}
        spec, tables = shield_board(extra=extra)
        state = initial_state(spec, tables, SH_CFG)
        state = step(state, s_acts(1, 0), tables, SH_CFG)
        self.assertEqual([-1.0, 0.0], row(state, "shield_rounds"))
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        state = step(state, s_acts(PASS, 0), tables, SH_CFG)
        self.assertEqual([30.0, 0.0], row(state, "shield"))

    def test_sequential_twin_expires_at_source_turn_start(self):
        cfg = replace(SH_CFG, sequential_casts=True)
        extra = {"spell_buff_duration": [[[0.0, 2.0], [0.0, 2.0]]]}
        spec, tables = shield_board(extra=extra, cfg=cfg)
        state = initial_state(spec, tables, cfg)
        # Player shields: the cost-12 cast empties AP, auto-done flips
        # the turn in the same micro-step to the enemy (mirror rounds
        # 2 -> 1 on the holder-close flip; the grant itself ticks only
        # at the SOURCE's turn starts, script.js:60753-64).
        state = step(state, s_acts(1, 0), tables, cfg)
        self.assertEqual([30.0, 0.0], row(state, "shield"))
        self.assertEqual([1.0, 0.0], row(state, "shield_rounds"))
        # Enemy pass flips back to the player: source turn start #1,
        # grant rounds 2 -> 1, shield stands (mirror unmoved).
        state = step(state, s_acts(PASS, 0), tables, cfg)
        self.assertEqual([30.0, 0.0], row(state, "shield"))
        self.assertEqual([1.0, 0.0], row(state, "shield_rounds"))
        # Player pass flips to the enemy: mirror spends out, but no
        # source turn start -- the grant still stands.
        state = step(state, s_acts(PASS, 0), tables, cfg)
        self.assertEqual([30.0, 0.0], row(state, "shield"))
        self.assertEqual([0.0, 0.0], row(state, "shield_rounds"))
        # Enemy pass flips back: source turn start #2 expires the
        # grant by its own delta.
        state = step(state, s_acts(PASS, 0), tables, cfg)
        self.assertEqual([0.0, 0.0], row(state, "shield"))
        self.assertEqual([0.0, 0.0], row(state, "shield_rounds"))


# ---------------------------------------------------------------------------
# (D) AP/MP immediate application
# ---------------------------------------------------------------------------

def ap_board(*, sequential=False, first_team=0):
    """2 allies + 1 enemy. Actor0 slot0: ally buff (+4 AP/+2 MP,
    cost1). Actor1 slot1: hostile hit 100 cost 9 (sheet AP 6).
    Actor1 slot0 unused. Enemy slot2: hostile drain slot (cost1)."""
    cfg = Config(allies=2, enemies=1, spells=2, max_rounds=16, max_dist=12,
                 casts_per_turn=4, sequential_casts=sequential)
    n, s = 3, 2

    def col(entries, dtype=np.float32):
        arr = np.zeros((1, n, s), dtype)
        for (a, sl), v in entries.items():
            arr[0, a, sl] = v
        return XP.asarray(arr)

    tables = {
        # Buff slot costs the whole 6 AP: in the team body the chosen
        # spell repeats while AP allows, so a cheaper buff would land
        # casts_per_turn times and blur the +4/+2 pins below.
        "spell_ap": col({(0, 0): 6.0, (0, 1): 1.0, (1, 0): 1.0,
                         (1, 1): 9.0, (2, 0): 1.0, (2, 1): 1.0}),
        "spell_rmin": col({k: 1.0 for k in
                           [(a, sl) for a in range(n) for sl in range(s)]}),
        "spell_rmax": col({k: 12.0 for k in
                           [(a, sl) for a in range(n) for sl in range(s)]}),
        "spell_damage": col({(1, 1): 100.0}),
        "spell_heal": col({}),
        "spell_element": col({}, np.int32),
        "spell_ally": col({(0, 0): True, (1, 0): True}, bool),
        "spell_buff_ap": col({(0, 0): 4.0}),
        "spell_buff_mp": col({(0, 0): 2.0}),
        "spell_buff_duration": col({(0, 0): 2.0}),
        "spell_ap_delta": col({(2, 0): -4.0}),
        "spell_mp_delta": col({(2, 0): -4.0}),
        "spell_duration": col({(0, 0): 2.0, (2, 0): 2.0}),
    }
    spec = {
        "hp": XP.asarray([[1000.0, 1000.0, 1000.0]], dtype="float32"),
        "max_hp": XP.asarray([[1000.0, 1000.0, 1000.0]], dtype="float32"),
        "ap_max": XP.asarray([[6.0, 6.0, 6.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, n)),
        "res": XP.zeros((1, n, 5)),
        "dist": XP.asarray([[3.0] * n], dtype="float32"),
        "initiative": XP.zeros((1, n), dtype=np.int32),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([first_team], dtype=np.int32),
    }
    return spec, tables, cfg


def ap_acts(spells, targets, moves=None):
    moves = moves or [1, 1, 1]
    return {"move": XP.asarray([moves], dtype=np.int32),
            "spell": XP.asarray([spells], dtype=np.int32),
            "target": XP.asarray([targets], dtype=np.int32)}


class ApMpImmediateTests(unittest.TestCase):
    def test_ally_ap_gain_spendable_same_team_turn(self):
        # Team step: actor0 buffs actor1 (+4 AP immediate: 6 -> 10),
        # actor1 then casts its cost-9 hit THIS turn (impossible on
        # the sheet 6 without the immediate current move).
        spec, tables, cfg = ap_board()
        state = initial_state(spec, tables, cfg)
        state = step(state, ap_acts([0, 1, 2], [1, 2, 0]), tables, cfg)
        self.assertEqual(900.0, float(np.asarray(state["hp"])[0, 2]),
                         "ally +AP must be usable the same team turn")
        self.assertEqual(4.0, float(np.asarray(state["ap_mod"])[0, 1]))

    def test_sequential_ally_ap_gain_same_turn(self):
        spec, tables, cfg = ap_board(sequential=True)
        state = initial_state(spec, tables, cfg)
        # Actor0 buffs actor1.
        state = step(state, ap_acts([0, 2, 2], [1, 0, 0]), tables, cfg)
        self.assertEqual(10.0, float(np.asarray(state["ap"])[0, 1]),
                         "+4 AP must land on current immediately")
        self.assertEqual(8.0, float(np.asarray(state["mp"])[0, 1]),
                         "+2 MP must land on current immediately")
        # Actor0 spent all AP on the buff (auto-done at the buff step),
        # so the next micro-step is actor1's: the cost-9 hit lands.
        state = step(state, ap_acts([2, 1, 2], [0, 2, 0]), tables, cfg)
        self.assertEqual(900.0, float(np.asarray(state["hp"])[0, 2]))

    def test_self_ap_buff_lands_on_current_without_double_refill(self):
        spec, tables, cfg = ap_board(sequential=True)
        # Actor0 buffs ITSELF via slot0 targeted at 0: current
        # 6 + 4 - cost6 = 4 now; the next refill reads ap_max+ap_mod
        # = 10 once (not 6+4+4).
        state = initial_state(spec, tables, cfg)
        state = step(state, ap_acts([0, 2, 2], [0, 0, 0]), tables, cfg)
        self.assertEqual(4.0, float(np.asarray(state["ap"])[0, 0]))
        state = step(state, ap_acts([2, 2, 2], [0, 0, 0]), tables, cfg)
        state = step(state, ap_acts([2, 2, 2], [0, 0, 0]), tables, cfg)
        state = step(state, ap_acts([2, 2, 2], [0, 0, 0]), tables, cfg)
        # After the enemy flip back, actor0 refills to 6+4 = 10.
        self.assertEqual(10.0, float(np.asarray(state["ap"])[0, 0]),
                         "refill must count the buff once, not twice")

    def test_enemy_drain_clamps_current_at_zero(self):
        spec, tables, cfg = ap_board(sequential=True, first_team=1)
        state = initial_state(spec, tables, cfg)
        # Hand the player a partial current (resumed-state shape):
        # a -4 drain lands mid-enemy-turn and bites immediately.
        ap = np.array(state["ap"], copy=True)
        ap[0, 0] = 2.0
        state = {**state, "ap": XP.asarray(ap)}
        # Enemy (slot2) drains actor0 with slot0.
        state = step(state, ap_acts([2, 2, 0], [0, 0, 0]), tables, cfg)
        self.assertEqual(0.0, float(np.asarray(state["ap"])[0, 0]),
                         "drain must bite current now, floored at 0")
        self.assertEqual(-4.0, float(np.asarray(state["ap_mod"])[0, 0]))

    def test_mp_gain_extends_same_turn_walk(self):
        # Team step: actor1's sheet MP 6 cannot close a 9-gap to
        # range-1; actor0's +2 MP buff (immediate) makes budget 8,
        # landing at distance 1 where its hit is legal.
        spec, tables, cfg = ap_board()
        rmax = np.asarray(tables["spell_rmax"]).copy()
        rmax[0, 1, 1] = 1.0
        tables["spell_rmax"] = XP.asarray(rmax)
        # Legacy scalar distances: actor1 sits 9 from its target row.
        spec["dist"] = XP.asarray([[9.0, 9.0, 3.0]], dtype=np.float32)
        state = initial_state(spec, tables, cfg)
        state = step(state, ap_acts([0, 1, 2], [1, 2, 0],
                                    moves=[1, 0, 1]), tables, cfg)
        self.assertEqual(900.0, float(np.asarray(state["hp"])[0, 2]),
                         "+2 MP immediate must fund the approach walk")


# ---------------------------------------------------------------------------
# (E) zone-segment + rules-path pre-shield erosion pins
# ---------------------------------------------------------------------------

class TrapSegmentErosionTests(unittest.TestCase):
    def test_trap_hit_erodes_pre_shield_nominal(self):
        # Enemy approach-walks onto a seeded 100-damage trap holding a
        # 40 shield: HP loss 60, erosion books the pre-shield 100.
        from combat.encounter import grid_arenas as ga
        base = 210
        _arena, aid = _install(np.full(ga.NB_CELLS, 3, np.int32), 999847)
        cells = [_pt(base, 0, 0), _pt(base, 2, 0)]
        spec, tables, cfg = _grid_board(cells, aid, hp=200.0)
        # Zone tables + a shield table for the pool state.
        for key in ("spell_zone_kind", "spell_zone_radius",
                    "spell_zone_damage", "spell_zone_spell",
                    "spell_zone_endturn", "spell_zone_duration",
                    "spell_zone_elem"):
            tables[key] = XP.zeros((1, 2, 2), dtype=np.float32)
        state = initial_state(spec, tables, cfg)
        land = _pt(base, 1, 0)
        st = dict(state)
        for key, val in (("zone_kind_cell", 1), ("zone_owner", 0),
                         ("zone_dmg", 100.0), ("zone_elem", 0),
                         ("zone_spell", 0), ("zone_endturn_cell", 0),
                         ("zone_rounds", -1)):
            arr = np.asarray(st[key]).copy()
            arr[0, land] = val
            st[key] = XP.asarray(arr)
        shield = np.array(st["shield"], copy=True)
        shield[0, 1] = 40.0
        st["shield"] = XP.asarray(shield)
        state = step(st, _gacts([1, 1], [2, 2], [0, 0]), tables, cfg)
        state = step(state, _gacts([1, 0], [2, 2], [0, 0]), tables, cfg)
        self.assertEqual(land, int(state["cell"][0, 1]))
        self.assertEqual(140.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["shield"])[0, 1]))
        self.assertEqual(10.0, float(np.asarray(
            state["erosion_total"])[0, 1]),
            "trap erosion must book HP loss + shield spent (100)")


class RuleCastErosionTests(unittest.TestCase):
    def test_rule_cast_erodes_pre_shield(self):
        # _rule_cast site: a kind-0 (none) rule board still routes the
        # cast through the rule helper; erosion there must book the
        # pre-shield nominal like every other site.
        extra = {"spell_shield": [[[0.0, 0.0], [0.0, 0.0]]]}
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
            "rule_kind": XP.zeros((1, 2), dtype=np.int32),
        }

        def both(slot0, slot1, dtype="float32"):
            return XP.asarray([[[slot0, slot1], [slot0, slot1]]], dtype=dtype)

        tables = {
            "spell_ap": both(3.0, 3.0),
            "spell_rmin": both(1.0, 1.0),
            "spell_rmax": both(6.0, 6.0),
            "spell_damage": both(100.0, 0.0),
            "spell_heal": both(0.0, 500.0),
            "spell_element": both(0, 0, "int32"),
            "spell_ally": both(False, True, "bool"),
        }
        for key, value in extra.items():
            tables[key] = XP.asarray(value, dtype="float32")
        cfg = Config(allies=1, enemies=1, spells=2, max_rounds=16,
                     max_dist=12, casts_per_turn=1)
        state = initial_state(spec, tables, cfg)
        state = {**state,
                 "shield": XP.asarray([[0.0, 40.0]], dtype="float32")}
        state = step(state, s_acts(0, 1), tables, cfg)
        self.assertEqual([1000.0, 940.0], row(state, "hp"))
        self.assertEqual([0.0, 10.0], row(state, "erosion_total"))


if __name__ == "__main__":
    unittest.main()
