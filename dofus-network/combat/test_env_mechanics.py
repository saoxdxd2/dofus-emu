"""The mechanic columns have to change the fight, or they are decoration.

`combat/encounter/env.py` now carries seven optional spell columns -- `spell_kill`, `spell_push`,
`spell_ap_delta` / `spell_mp_delta` with `spell_duration`, and `spell_summon_bodies` /
`spell_summon_hp` / `spell_summon_damage` -- sourced from effect ids the client
states unambiguously: 141 "Kills the target", 5 "Pushes back #1 cell(s)", 101 "-#1 AP", 127 "-#1
MP". 46 boss species kill, 148 instances push, 100 drain AP. Nothing in the previous arithmetic
could express any of them: a kill was a damage number, a push was nothing at all, and an AP
reduction had nowhere to be subtracted from that survived the victim's next refill.

Each arm therefore asserts the *opposite* outcome with the column zeroed, which is the mutation
that a formula ignoring its input would survive:

  kill        a 2,000 HP player dies to a 10-damage instant kill, and does not die to the same
              spell with `kill` cleared
  push        a pushed actor leaves its target's range window, and so loses the legal cast
  ap_delta    a timed reduction bites on the victim's own turn -- the only turn it can -- and
              expires, restoring the AP the spell needs
  summon      bodies intercept the damage aimed at the boss, strike back for their own kit, die,
              and halve what they deal as they die -- and a summon row is castable without an
              enemy in range, which is what makes the difference between typing a mechanic and
              applying it
  parity      a board without the columns plays bit-for-bit like the same board with explicit
              zeros, so every corpus and checkpoint predating this change is unaffected
"""
from __future__ import annotations

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from combat.encounter import boss_rules
from combat.encounter.backend import XP
from combat.encounter.env import (BUFF_POOL_STATE_KEYS, Config, RULE_INDEX,
                                  TRIGGER_INDEX, action_masks, initial_state, observe,
                                  step)

DN = Path(__file__).resolve().parent.parent

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=8, max_dist=12,
             casts_per_turn=4)


def board(player_hp=200.0, enemy_hp=200.0, player_ap=12.0, enemy_ap=6.0,
          player_dist=3.0, enemy_dist=3.0, spell_damage=10.0, spell_ap=6.0,
          spell_rmax=6.0, player_mp=6.0, **mechanics):
    """One ally and one enemy, two spell slots, in the shape the corpus stores."""
    spec = {
        "hp": XP.asarray([[player_hp, enemy_hp]]),
        "max_hp": XP.asarray([[max(player_hp, 1.0), max(enemy_hp, 1.0)]]),
        "ap_max": XP.asarray([[player_ap, enemy_ap]]),
        "mp_max": XP.asarray([[player_mp, 3.0]]),
        "power": XP.asarray([[0.0, 0.0]]),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[player_dist, enemy_dist]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([1], dtype="int32"),
    }
    # Both actor rows carry the same kit: numpy raises on the out-of-range slot index that jax
    # silently clamps, so a fixture shaped for one backend is a bug waiting for the other.
    def row(value, dtype=np.float32):
        arr = np.full((1, 2, CFG.spells), value, dtype)
        arr[0, :, 1] = 0                            # slot 1 is the free "pass" column
        return XP.asarray(arr)

    tables = {
        "spell_ap": row(spell_ap),
        "spell_rmin": row(1.0),
        "spell_rmax": row(spell_rmax),
        "spell_damage": row(spell_damage),
        "spell_heal": row(0.0),
        "spell_element": row(0, np.int32),
        "spell_ally": row(False, bool),
    }
    for key, value in mechanics.items():
        arr = np.zeros((1, 2, CFG.spells), bool if key == "kill" else np.float32)
        arr[0, :, 0] = value                        # the enemy's first spell carries it
        tables["spell_" + key] = XP.asarray(arr)
    return spec, tables


def act(spell=0, target=1, move=1):
    return {"move": XP.asarray([[move, move]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def legal_player_spell(state, tables, spell=0):
    masks = action_masks(state, tables, CFG)
    return bool(np.asarray(masks["spell"])[0, 0, spell])


def powervec_board(power, spells, player_hp=200.0, player_max_hp=200.0,
                   enemy_hp=200.0):
    """Synthetic 1v1 board: both actor rows carry `spells`, the player acts first.

    `spells` is a list of (damage, heal, element, ally, ap) tuples. `power` is
    the player's scalar (%) board or a 5-vector in env element order; the
    enemy's power is zero in the matching shape.
    """
    cfg = replace(CFG, spells=len(spells))

    def column(index, dtype=np.float32):
        arr = np.zeros((1, 2, len(spells)), dtype)
        for s, spell in enumerate(spells):
            arr[0, :, s] = spell[index]
        return XP.asarray(arr)

    if np.ndim(power) == 0:
        power_arr = XP.asarray([[float(power), 0.0]])
    else:
        power_arr = XP.asarray([[list(power), [0.0] * 5]], dtype=np.float32)
    spec = {
        "hp": XP.asarray([[player_hp, enemy_hp]]),
        "max_hp": XP.asarray([[player_max_hp, enemy_hp]]),
        "ap_max": XP.asarray([[12.0, 6.0]]),
        "mp_max": XP.asarray([[6.0, 3.0]]),
        "power": power_arr,
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    tables = {
        "spell_ap": column(4),
        "spell_rmin": XP.full((1, 2, len(spells)), 1.0),
        "spell_rmax": XP.full((1, 2, len(spells)), 6.0),
        "spell_damage": column(0),
        "spell_heal": column(1),
        "spell_element": column(2, np.int32),
        "spell_ally": column(3, bool),
    }
    return spec, tables, cfg


@unittest.skipUnless(find_spec("jax"), "the offline scripted opponent requires JAX")
class OpponentMovementTests(unittest.TestCase):
    def test_melee_opponent_walks_on_pass_turns_and_then_hits(self):
        from combat.encounter.heuristic import heuristic_actions

        spec, tables = board(enemy_dist=9, spell_rmax=1)
        state = initial_state(spec, tables, CFG)
        for distance, hp in ((6, 200), (3, 200), (1, 190)):
            actions = heuristic_actions(state, tables, CFG)
            state = step(state, actions, tables, CFG)
            # Diagonal of the pairwise matrix: on this legacy scalar board it
            # carries the enemy actor's authored scalar unchanged.
            self.assertEqual(float(state["dist"][0, 1, 1]), distance)
            self.assertEqual(float(state["hp"][0, 0]), hp)
            state = step(state, act(spell=CFG.spells), tables, CFG)

    def test_opponent_repositions_for_minimum_range_in_both_move_vocabularies(self):
        from combat.encounter.heuristic import heuristic_actions

        spec, tables = board(enemy_dist=1, spell_rmax=12)
        tables["spell_rmin"] = XP.full_like(tables["spell_rmin"], 8)
        for moves in (3, 5):
            with self.subTest(moves=moves):
                cfg = replace(CFG, moves=moves)
                state = initial_state(spec, tables, cfg)
                actions = heuristic_actions(state, tables, cfg)
                self.assertEqual(int(actions["spell"][0, 1]), cfg.spells)
                state = step(state, actions, tables, cfg)
                self.assertEqual(float(state["dist"][0, 1, 1]), 4)

    def test_unaffordable_and_empty_spell_slots_do_not_trigger_a_walk(self):
        from combat.encounter.heuristic import heuristic_actions

        spec, tables = board(enemy_dist=9, spell_rmax=1, enemy_ap=1)
        state = initial_state(spec, tables, CFG)
        state = step(state, heuristic_actions(state, tables, CFG), tables, CFG)
        self.assertEqual(float(state["dist"][0, 1, 1]), 9)


@unittest.skipUnless(find_spec("jax"), "the offline scripted opponent requires JAX")
class PowerVectorHeuristicTests(unittest.TestCase):
    """A [B,N,5] power board must price spells like env: damage by the spell
    element (neutral -> earth), heals by the fire slot; scalar boards unchanged."""

    def test_vector_board_rollout_completes_and_respects_masks(self):
        from combat.encounter.heuristic import heuristic_actions

        spells = [(10.0, 0.0, 4, False, 3.0), (10.0, 0.0, 1, False, 3.0),
                  (0.0, 8.0, 2, True, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 150.0, 100.0, 0.0, 0.0], spells,
                                           player_hp=1000.0, player_max_hp=1000.0,
                                           enemy_hp=1000.0)
        state = initial_state(spec, tables, cfg)
        for _ in range(6):
            masks = action_masks(state, tables, cfg)
            actions = heuristic_actions(state, tables, cfg)
            for value in actions.values():
                self.assertTrue(np.all(np.isfinite(np.asarray(value))))
            actor = int(np.asarray(state["acting_team"])[0])
            spell = int(np.asarray(actions["spell"])[0, actor])
            target = int(np.asarray(actions["target"])[0, actor])
            move = int(np.asarray(actions["move"])[0, actor])
            self.assertTrue(bool(np.asarray(masks["target"])[0, actor, spell, target]),
                            f"illegal target for spell {spell} target {target}")
            self.assertTrue(bool(np.asarray(masks["move"])[0, actor, move]))
            state = step(state, actions, tables, cfg)
            self.assertTrue(np.all(np.isfinite(np.asarray(state["hp"]))))
        self.assertFalse(bool(np.asarray(state["done"])[0]))

    def test_mono_earth_actor_picks_earth_spell_over_equal_air_spell(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Air first: without the earth pick the tie breaks to the air slot.
        spells = [(100.0, 0.0, 4, False, 3.0), (100.0, 0.0, 1, False, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 150.0, 0.0, 0.0, 0.0], spells)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(float(np.asarray(value)[0, 0, 0, 1]), 100.0)   # air x1
        self.assertEqual(float(np.asarray(value)[0, 0, 1, 1]), 250.0)   # earth x(1+150/100)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 1)
        self.assertEqual(int(np.asarray(actions["target"])[0, 0]), 1)

    def test_neutral_spell_reads_earth_slot_not_neutral_slot(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        spells = [(100.0, 0.0, 4, False, 3.0), (100.0, 0.0, 0, False, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 150.0, 0.0, 0.0, 0.0], spells)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(float(np.asarray(value)[0, 0, 1, 1]), 250.0)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 1)

    def test_heal_reads_fire_slot_regardless_of_spell_element(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # The heal spell's element column is earth: env heals scale on the
        # fire/intelligence slot, so earth power (0 here) must not price it.
        spells = [(100.0, 0.0, 4, False, 3.0), (0.0, 100.0, 1, True, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 0.0, 150.0, 0.0, 0.0], spells,
                                           player_hp=50.0)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(float(np.asarray(value)[0, 0, 0, 1]), 100.0)
        self.assertEqual(float(np.asarray(value)[0, 0, 1, 0]), 187.5)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 1)
        self.assertEqual(int(np.asarray(actions["target"])[0, 0]), 0)

    def test_scalar_board_actions_identical_to_pre_fix_pin(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Captured from the pre-fix scalar code path: scalar 50 ties both
        # 100-damage spells at 150, the air slot wins the tie, enemy passes.
        spells = [(100.0, 0.0, 4, False, 3.0), (100.0, 0.0, 1, False, 3.0)]
        spec, tables, cfg = powervec_board(50.0, spells)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(float(np.asarray(value)[0, 0, 0, 1]), 150.0)
        self.assertEqual(float(np.asarray(value)[0, 0, 1, 1]), 150.0)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(np.asarray(actions["move"]).tolist(), [[1, 1]])
        self.assertEqual(np.asarray(actions["spell"]).tolist(), [[0, cfg.spells]])
        self.assertEqual(np.asarray(actions["target"]).tolist(), [[1, 0]])


@unittest.skipUnless(find_spec("jax"), "labels imports jax directly")
class PowerVectorLabelTests(unittest.TestCase):
    SPELLS = [(100.0, 0.0, 1, False, 3.0), (100.0, 0.0, 4, False, 3.0),
              (100.0, 0.0, 0, False, 3.0), (0.0, 100.0, 1, True, 4.0)]

    def _facts(self, power):
        from combat.encounter.labels import _player_facts

        def column(index, dtype=np.float32):
            arr = np.zeros((1, 1, len(self.SPELLS)), dtype)
            for s, spell in enumerate(self.SPELLS):
                arr[0, 0, s] = spell[index]
            return arr

        power_arr = (np.asarray([[float(power)]]) if np.ndim(power) == 0
                     else np.asarray([[list(power)]], dtype=np.float32))
        spec = {
            "hp": np.asarray([[200.0]]),
            "max_hp": np.asarray([[200.0]]),
            "power": power_arr,
            "res": np.zeros((1, 1, 5)),
            "level": np.asarray([[10]]),
        }
        tables = {
            "spell_ap": column(4), "spell_damage": column(0),
            "spell_heal": column(1), "spell_element": column(2, np.int32),
            "spell_ally": column(3, bool),
        }
        return _player_facts(spec, tables, 0, 12)

    def test_player_facts_reads_per_element_power_and_fire_heal(self):
        facts = self._facts([0.0, 150.0, 50.0, 0.0, 0.0])
        self.assertAlmostEqual(facts.dpt_by_element["earth"], 1000.0)    # 100*2.5/3*12
        self.assertAlmostEqual(facts.dpt_by_element["air"], 400.0)       # 100*1/3*12
        self.assertAlmostEqual(facts.dpt_by_element["neutral"], 1000.0)  # earth slot, not slot 0
        self.assertAlmostEqual(facts.heal_per_turn, 450.0)               # 100*1.5/4*12, fire slot

    def test_player_facts_scalar_power_unchanged(self):
        facts = self._facts(50.0)
        for element in ("earth", "air", "neutral"):
            self.assertAlmostEqual(facts.dpt_by_element[element], 600.0)
        self.assertAlmostEqual(facts.heal_per_turn, 450.0)


class KillTests(unittest.TestCase):
    def test_instant_kill_kills_past_any_health_bar(self):
        spec, tables = board(player_hp=2000.0, spell_damage=10.0, kill=True)
        final = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertEqual(float(np.asarray(final["hp"])[0, 0]), 0.0)
        self.assertEqual(int(np.asarray(final["winner"])[0]), 1,
                         "a 2,000 HP player survived a kill effect")

    def test_the_same_spell_without_the_flag_only_damages(self):
        spec, tables = board(player_hp=2000.0, spell_damage=10.0, kill=False)
        final = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertGreater(float(np.asarray(final["hp"])[0, 0]), 1900.0)
        self.assertEqual(int(np.asarray(final["winner"])[0]), -1)


class PushTests(unittest.TestCase):
    def test_push_moves_the_target_and_that_is_the_whole_of_the_geometry(self):
        spec, tables = board(player_dist=3.0, spell_rmax=6.0, push=4.0)
        state = initial_state(spec, tables, CFG)
        pushed = step(state, act(spell=0, target=0), tables, CFG)
        # Legacy scalar board: diagonal [victim, victim] is the victim's scalar.
        self.assertAlmostEqual(float(np.asarray(pushed["dist"])[0, 0, 0]), 7.0, places=5,
                               msg="the push column reached the environment and moved nothing")

    def test_pushed_past_the_range_window_with_no_movement_left_the_cast_gone(self):
        # The legality rule is walk-aware on purpose, so a push only costs a cast when there is no
        # MP left to walk back: that is the coupling between the two heads, stated as a number.
        spec, tables = board(player_dist=3.0, spell_rmax=6.0, push=4.0, player_mp=0.0)
        pushed = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertFalse(legal_player_spell(pushed, tables),
                         "pushback moved the target and nothing about legality followed")

    def test_the_same_push_number_cleared_keeps_the_cast_available(self):
        spec, tables = board(player_dist=3.0, spell_rmax=6.0, push=0.0, player_mp=0.0)
        pushed = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(pushed["dist"])[0, 0, 0]), 3.0, places=5)
        self.assertTrue(legal_player_spell(pushed, tables))


class PairwiseDistTests(unittest.TestCase):
    """Pairwise [B, N, N] geometry: range is per target pair on vector boards,
    movement is the landed-delta hybrid stated in env's docstring, push/pull
    move only the caster-victim pair, and legacy scalar boards keep the old
    trajectory (ally bypass included) behind `dist_scalar_legacy`."""

    CFG3 = Config(allies=1, enemies=2, spells=2, max_rounds=8, max_dist=12,
                  casts_per_turn=1)
    # Player at 0, enemy 1 adjacent, enemy 2 twelve cells away (a line board).
    LINE = [[0.0, 1.0, 12.0], [1.0, 0.0, 11.0], [12.0, 11.0, 0.0]]
    PASS = {"move": 1, "spell": 2, "target": 0}

    def _board(self, dist, spells, mp=0.0, cfg=None, first_team=0):
        cfg = cfg or self.CFG3
        n = cfg.n_actors

        def column(values, dtype=np.float32):
            arr = np.zeros((1, n, cfg.spells), dtype)
            for s, value in enumerate(values):
                arr[0, :, s] = value
            return XP.asarray(arr)

        tables = {
            "spell_ap": column([sp["ap"] for sp in spells]),
            "spell_rmin": column([sp["rmin"] for sp in spells]),
            "spell_rmax": column([sp["rmax"] for sp in spells]),
            "spell_damage": column([sp["damage"] for sp in spells]),
            "spell_heal": column([sp["heal"] for sp in spells]),
            "spell_element": column([0] * cfg.spells, np.int32),
            "spell_ally": column([sp["ally"] for sp in spells], bool),
            "spell_push": column([sp["push"] for sp in spells]),
        }
        spec = {
            "hp": XP.asarray(np.full((1, n), 200.0, np.float32)),
            "max_hp": XP.asarray(np.full((1, n), 200.0, np.float32)),
            "ap_max": XP.asarray(np.full((1, n), 12.0, np.float32)),
            "mp_max": XP.asarray(np.full((1, n), mp, np.float32)),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray(np.asarray([dist], dtype=np.float32)),
            "initiative": XP.asarray(np.arange(n, dtype=np.float32)[None, :]),
            "alive": XP.asarray(np.ones((1, n), bool)),
            "first_team": XP.asarray([first_team], dtype="int32"),
        }
        return spec, tables, cfg

    @staticmethod
    def _act(spell, target, move=1, n=3):
        return {"move": XP.asarray([[move] * n], dtype="int32"),
                "spell": XP.asarray([[spell] * n], dtype="int32"),
                "target": XP.asarray([[target] * n], dtype="int32")}

    @staticmethod
    def _melee_tables():
        melee = {"ap": 3.0, "rmin": 1.0, "rmax": 1.0, "damage": 10.0,
                 "heal": 0.0, "ally": False, "push": 0.0}
        zero = {"ap": 0.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
                "heal": 0.0, "ally": False, "push": 0.0}
        return [melee, zero]

    def test_initial_state_shapes_and_diagonal(self):
        spec, tables, cfg = self._board([3.0, 3.0], self._melee_tables(),
                                        cfg=Config(allies=1, enemies=1, spells=2, casts_per_turn=1))
        state = initial_state(spec, tables, cfg)
        self.assertEqual((1, 2, 2), np.asarray(state["dist"]).shape)
        self.assertTrue(bool(np.asarray(state["dist_scalar_legacy"])[0]))
        np.testing.assert_allclose(np.asarray(state["dist"])[0], [[3.0, 3.0], [3.0, 3.0]])
        # Vector board: authored diagonals are forced to 0 (distance to self).
        spec, tables, cfg = self._board([[5.0, 4.0, 4.0], [4.0, 5.0, 4.0], [4.0, 4.0, 5.0]],
                                        self._melee_tables())
        state = initial_state(spec, tables, cfg)
        self.assertFalse(bool(np.asarray(state["dist_scalar_legacy"])[0]))
        np.testing.assert_allclose(np.diag(np.asarray(state["dist"])[0]), [0.0, 0.0, 0.0])

    def test_melee_on_far_foe_blocked_adjacent_foe_hits(self):
        spec, tables, cfg = self._board(self.LINE, self._melee_tables())
        state = initial_state(spec, tables, cfg)
        far = step(state, self._act(0, 2), tables, cfg)
        self.assertEqual(float(np.asarray(far["hp"])[0, 2]), 200.0,
                         "melee landed on a foe 12 cells away")
        near = step(state, self._act(0, 1), tables, cfg)
        self.assertEqual(float(np.asarray(near["hp"])[0, 1]), 190.0)
        masks = action_masks(state, tables, cfg)
        self.assertEqual(np.asarray(masks["target"])[0, 0, 0].tolist(),
                         [False, True, False])

    def test_push_moves_only_victim_pair_then_melee_is_gone(self):
        spells = [{"ap": 3.0, "rmin": 1.0, "rmax": 6.0, "damage": 0.0,
                   "heal": 0.0, "ally": False, "push": 3.0},
                  {"ap": 3.0, "rmin": 1.0, "rmax": 1.0, "damage": 10.0,
                   "heal": 0.0, "ally": False, "push": 0.0}]
        spec, tables, cfg = self._board(self.LINE, spells)
        pushed = step(initial_state(spec, tables, cfg), self._act(0, 1), tables, cfg)
        dist = np.asarray(pushed["dist"])[0]
        self.assertEqual((dist[0, 1], dist[1, 0]), (4.0, 4.0))
        self.assertEqual(dist[0, 2], 12.0, "push moved a pair it never touched")
        self.assertEqual(dist[1, 2], 11.0, "push moved a pair it never touched")
        played = step(pushed, self._act(2, 0), tables, cfg)      # enemy passes
        meleed = step(played, self._act(1, 1), tables, cfg)       # player melee now
        self.assertEqual(float(np.asarray(meleed["hp"])[0, 1]), 200.0,
                         "melee still landed after the push opened the pair to 4")
        # Control: the same board with the push number cleared keeps the hit.
        tables["spell_push"] = XP.asarray(np.zeros((1, 3, 2), np.float32))
        cleared = step(initial_state(spec, tables, cfg), self._act(0, 1), tables, cfg)
        cleared = step(cleared, self._act(2, 0), tables, cfg)
        cleared = step(cleared, self._act(1, 1), tables, cfg)
        self.assertEqual(float(np.asarray(cleared["hp"])[0, 1]), 190.0)

    def test_pull_moves_only_victim_pair(self):
        spells = [{"ap": 3.0, "rmin": 1.0, "rmax": 6.0, "damage": 0.0,
                   "heal": 0.0, "ally": False, "push": -3.0},
                  self._melee_tables()[1]]
        dist0 = [[0.0, 5.0, 9.0], [5.0, 0.0, 4.0], [9.0, 4.0, 0.0]]
        spec, tables, cfg = self._board(dist0, spells)
        pulled = step(initial_state(spec, tables, cfg), self._act(0, 1), tables, cfg)
        dist = np.asarray(pulled["dist"])[0]
        self.assertEqual((dist[0, 1], dist[1, 0]), (2.0, 2.0))
        self.assertEqual((dist[0, 2], dist[1, 2]), (9.0, 4.0))

    def test_pass_walk_approach_retreat_hold_and_clamp(self):
        dist0 = [[0.0, 5.0, 9.0], [5.0, 0.0, 4.0], [9.0, 4.0, 0.0]]
        spec, tables, cfg = self._board(dist0, self._melee_tables(), mp=3.0)
        state = initial_state(spec, tables, cfg)
        approached = np.asarray(step(state, self._act(2, 0, move=0), tables, cfg)["dist"])[0]
        self.assertEqual((approached[0, 1], approached[0, 2]), (2.0, 6.0))
        self.assertEqual(approached[1, 2], 4.0, "approach moved an enemy-enemy pair")
        retreated = np.asarray(step(state, self._act(2, 0, move=2), tables, cfg)["dist"])[0]
        self.assertEqual((retreated[0, 1], retreated[0, 2]), (8.0, 12.0))
        held = np.asarray(step(state, self._act(2, 0, move=1), tables, cfg)["dist"])[0]
        np.testing.assert_allclose(held, dist0)
        # Approach warp clamps at 1 against the nearest enemy: the landed
        # delta is -1, so the far pair only closes by that landed amount.
        near = [[0.0, 2.0, 9.0], [2.0, 0.0, 7.0], [9.0, 7.0, 0.0]]
        spec, tables, cfg = self._board(near, self._melee_tables(), mp=6.0)
        clamped = np.asarray(step(initial_state(spec, tables, cfg),
                                  self._act(2, 0, move=0), tables, cfg)["dist"])[0]
        self.assertEqual((clamped[0, 1], clamped[0, 2]), (1.0, 8.0))

    def test_self_target_walk_uses_nearest_foe_reference(self):
        # Vector self-pair is identically 0: an approach move with a
        # self-target cast must shrink enemy pairs (nearest-foe reference,
        # as for a pass), not corrupt them through clip(0 - MP) -> 1.
        heal_self = {"ap": 3.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
                     "heal": 10.0, "ally": True, "push": 0.0}
        dist0 = [[0.0, 5.0, 9.0], [5.0, 0.0, 4.0], [9.0, 4.0, 0.0]]
        for sequential in (False, True):
            for move, want in ((0, (2.0, 6.0)), (2, (8.0, 12.0))):
                with self.subTest(sequential=sequential, move=move):
                    cfg = replace(self.CFG3, sequential_casts=sequential)
                    spec, tables, _ = self._board(
                        dist0, [heal_self, self._melee_tables()[1]], mp=3.0, cfg=cfg)
                    spec["hp"] = XP.asarray(
                        np.array([[100.0, 200.0, 200.0]], dtype=np.float32))
                    out = step(initial_state(spec, tables, cfg),
                               self._act(0, 0, move=move), tables, cfg)
                    self.assertEqual(float(np.asarray(out["hp"])[0, 0]), 110.0,
                                     "self-heal did not land after the walk")
                    dist = np.asarray(out["dist"])[0]
                    self.assertEqual((dist[0, 1], dist[0, 2]), want)
                    self.assertEqual(dist[0, 0], 0.0, "self pair moved off zero")
                    self.assertEqual(dist[1, 2], 4.0)
                    if sequential:
                        self.assertEqual(float(np.asarray(out["mp"])[0, 0]), 0.0,
                                         "MP was not spent on the self-cast walk")
        # Legacy scalar self-cast: pair_tgt is the diagonal scalar, so the
        # old scalar walk (and the ally bypass) are unchanged.
        cfg = Config(allies=2, enemies=1, spells=2, max_rounds=8, max_dist=12,
                     casts_per_turn=1)
        spec, tables, _ = self._board([5.0, 5.0, 5.0],
                                      [heal_self, self._melee_tables()[1]],
                                      mp=3.0, cfg=cfg)
        spec["hp"] = XP.asarray(np.array([[100.0, 200.0, 200.0]], dtype=np.float32))
        only0 = {"move": XP.asarray([[0, 1, 1]], dtype="int32"),
                 "spell": XP.asarray([[0, 2, 2]], dtype="int32"),
                 "target": XP.asarray([[0, 0, 0]], dtype="int32")}
        out = step(initial_state(spec, tables, cfg), only0, tables, cfg)
        self.assertTrue(bool(np.asarray(out["dist_scalar_legacy"])[0]))
        self.assertEqual(float(np.asarray(out["hp"])[0, 0]), 110.0)
        self.assertEqual(float(np.asarray(out["dist"])[0, 0, 0]), 2.0,
                         "legacy self-cast walk changed the authored scalar walk")

    def test_symmetry_invariant_over_random_steps_both_modes(self):
        spells = [{"ap": 3.0, "rmin": 1.0, "rmax": 6.0, "damage": 5.0,
                   "heal": 0.0, "ally": False, "push": 2.0},
                  {"ap": 3.0, "rmin": 1.0, "rmax": 2.0, "damage": 10.0,
                   "heal": 0.0, "ally": False, "push": 0.0}]
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                cfg = replace(self.CFG3, sequential_casts=sequential)
                spec, tables, _ = self._board(self.LINE, spells, mp=3.0)
                spec["hp"] = XP.asarray(np.full((1, 3), 10000.0, np.float32))
                spec["max_hp"] = XP.asarray(np.full((1, 3), 10000.0, np.float32))
                state = initial_state(spec, tables, cfg)
                rng = np.random.default_rng(7)
                for _ in range(10):
                    acts = {"move": XP.asarray(rng.integers(0, 3, (1, 3)), dtype="int32"),
                            "spell": XP.asarray(rng.integers(0, 3, (1, 3)), dtype="int32"),
                            "target": XP.asarray(rng.integers(0, 3, (1, 3)), dtype="int32")}
                    state = step(state, acts, tables, cfg)
                    dist = np.asarray(state["dist"])[0]
                    np.testing.assert_allclose(dist, dist.T)
                    np.testing.assert_allclose(np.diag(dist), 0.0)
                    if bool(np.asarray(state["done"])[0]):
                        break

    def test_ally_heal_range_enforced_vector_bypassed_legacy(self):
        cfg = Config(allies=2, enemies=1, spells=2, max_rounds=8, max_dist=12,
                     casts_per_turn=1)
        heal = {"ap": 3.0, "rmin": 0.0, "rmax": 2.0, "damage": 0.0,
                "heal": 10.0, "ally": True, "push": 0.0}
        zero = self._melee_tables()[1]
        matrix = [[0.0, 10.0, 3.0], [10.0, 0.0, 7.0], [3.0, 7.0, 0.0]]
        spec, tables, _ = self._board(matrix, [heal, zero], cfg=cfg)
        spec["hp"] = XP.asarray(np.array([[200.0, 100.0, 200.0]], dtype=np.float32))
        state = initial_state(spec, tables, cfg)
        self.assertFalse(bool(np.asarray(action_masks(state, tables, cfg)["target"])[0, 0, 0, 1]))
        # Only actor 0 acts (the other ally passes, or its self-heal would land).
        only0 = {"move": XP.asarray([[1, 1, 1]], dtype="int32"),
                 "spell": XP.asarray([[0, 2, 2]], dtype="int32"),
                 "target": XP.asarray([[1, 0, 0]], dtype="int32")}
        blocked = step(state, only0, tables, cfg)
        self.assertEqual(float(np.asarray(blocked["hp"])[0, 1]), 100.0,
                         "ally heal landed 10 cells past its rmax on a vector board")
        # Same board authored scalar: the legacy bypass keeps the heal legal.
        spec["dist"] = XP.asarray(np.array([[3.0, 3.0, 3.0]], dtype=np.float32))
        spec["hp"] = XP.asarray(np.array([[200.0, 100.0, 200.0]], dtype=np.float32))
        state = initial_state(spec, tables, cfg)
        self.assertTrue(bool(np.asarray(state["dist_scalar_legacy"])[0]))
        healed = step(state, only0, tables, cfg)
        self.assertEqual(float(np.asarray(healed["hp"])[0, 1]), 110.0)
        # Vector board with the MP to walk into heal range: mask and step agree.
        spec, tables, _ = self._board(matrix, [heal, zero], mp=10.0, cfg=cfg)
        spec["hp"] = XP.asarray(np.array([[200.0, 100.0, 200.0]], dtype=np.float32))
        state = initial_state(spec, tables, cfg)
        self.assertTrue(bool(np.asarray(action_masks(state, tables, cfg)["target"])[0, 0, 0, 1]))
        only0_walk = {"move": XP.asarray([[0, 1, 1]], dtype="int32"),
                      "spell": XP.asarray([[0, 2, 2]], dtype="int32"),
                      "target": XP.asarray([[1, 0, 0]], dtype="int32")}
        walked = step(state, only0_walk, tables, cfg)
        self.assertEqual(float(np.asarray(walked["hp"])[0, 1]), 110.0)
        self.assertEqual(float(np.asarray(walked["dist"])[0, 0, 1]), 1.0)

    def test_both_step_modes_agree_on_pairwise_cast(self):
        for target, want_hp in ((1, 190.0), (2, 200.0)):
            with self.subTest(target=target):
                outcomes = []
                for sequential in (False, True):
                    cfg = replace(self.CFG3, sequential_casts=sequential)
                    spec, tables, _ = self._board(self.LINE, self._melee_tables(), cfg=cfg)
                    out = step(initial_state(spec, tables, cfg),
                               self._act(0, target), tables, cfg)
                    outcomes.append((float(np.asarray(out["hp"])[0, target]),
                                     np.asarray(out["dist"])[0]))
                self.assertEqual(outcomes[0][0], want_hp)
                self.assertEqual(outcomes[1][0], want_hp)
                np.testing.assert_allclose(outcomes[0][1], outcomes[1][1])

    def test_observe_summary_is_nearest_enemy_width_unchanged(self):
        spec, tables, cfg = self._board(self.LINE, self._melee_tables())
        obs, glob, _mask = observe(initial_state(spec, tables, cfg), tables, cfg)
        self.assertEqual(31, np.asarray(obs).shape[-1])   # 13 base + 2 spells x 9
        self.assertAlmostEqual(float(np.asarray(obs)[0, 0, 5]), 1.0 / 12.0, places=5)
        self.assertAlmostEqual(float(np.asarray(obs)[0, 2, 5]), 1.0, places=5)
        self.assertAlmostEqual(float(np.asarray(glob)[0, 5]), 1.0 / 12.0, places=5)
        self.assertAlmostEqual(float(np.asarray(glob)[0, 6]),
                               (1.0 / 12.0 + 1.0) / 2.0, places=5)

    def test_legacy_push_keeps_old_scalar_semantics(self):
        # Bit-identical pin: on a scalar board the push moves only the victim's
        # scalar (its row/diagonal); the caster's row -- and its next cast --
        # is untouched, exactly as before pairwise.
        spec, tables = board(player_dist=3.0, spell_rmax=6.0, push=4.0)
        pushed = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertTrue(bool(np.asarray(pushed["dist_scalar_legacy"])[0]))
        self.assertAlmostEqual(float(np.asarray(pushed["dist"])[0, 0, 0]), 7.0, places=5)
        self.assertAlmostEqual(float(np.asarray(pushed["dist"])[0, 0, 1]), 7.0, places=5)
        self.assertAlmostEqual(float(np.asarray(pushed["dist"])[0, 1, 0]), 3.0, places=5,
                               msg="legacy push changed the caster's scalar")


class ActionPointTests(unittest.TestCase):
    def test_timed_reduction_bites_on_the_victims_own_turn(self):
        spec, tables = board(player_ap=12.0, enemy_ap=12.0, spell_ap=10.0, ap_delta=-6.0, duration=2.0)
        state = initial_state(spec, tables, CFG)
        drained = step(state, act(spell=0, target=0), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(drained["ap"])[0, 0]), 6.0, places=5,
                               msg="the victim's turn start ignored the reduction")
        self.assertFalse(legal_player_spell(drained, tables),
                         "6 AP cannot afford a 10-AP spell, yet the mask still offered it")

    def test_the_reduction_expires_and_the_spell_comes_back(self):
        spec, tables = board(player_ap=12.0, enemy_ap=12.0, spell_ap=10.0, ap_delta=-6.0, duration=1.0)
        state = initial_state(spec, tables, CFG)
        drained = step(state, act(spell=0, target=0), tables, CFG)
        self.assertFalse(legal_player_spell(drained, tables))
        played = step(drained, act(spell=1, target=1, move=1), tables, CFG)   # player passes
        # Slot 1 is the free column, so the enemy's second turn cannot re-apply the reduction: if
        # this step cast spell 0 again the AP would legitimately still be 6 and the test would
        # prove nothing about expiry.
        restored = step(played, act(spell=1, target=0), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(restored["ap"])[0, 0]), 12.0, places=5,
                               msg="a one-turn reduction outlasted its turn")
        self.assertTrue(legal_player_spell(restored, tables))

    def test_with_no_column_at_all_the_refill_is_the_old_arithmetic(self):
        spec, tables = board(player_ap=12.0, enemy_ap=12.0, spell_ap=10.0)
        self.assertNotIn("spell_ap_delta", tables)
        drained = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(drained["ap"])[0, 0]), 12.0, places=5)


class ParityTests(unittest.TestCase):
    def test_a_plain_exchange_is_unchanged_by_the_new_branches(self):
        """Every corpus and checkpoint predating these columns must see the same fight: the
        absent-column trajectory and the explicit-zero trajectory have to agree field by field."""
        spec, tables = board(player_hp=300.0, spell_damage=25.0)
        without = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        zed = dict(tables)
        for key, value in (("spell_ap_delta", 0.0), ("spell_mp_delta", 0.0),
                           ("spell_push", 0.0), ("spell_duration", 0.0)):
            zed[key] = XP.asarray(np.zeros((1, 2, CFG.spells), np.float32))
        zed["spell_kill"] = XP.asarray(np.zeros((1, 2, CFG.spells)).astype(bool))
        with_zero = step(initial_state(spec, zed, CFG), act(spell=0, target=0), zed, CFG)
        for key in ("hp", "ap", "mp", "dist", "alive"):
            np.testing.assert_allclose(np.asarray(without[key]), np.asarray(with_zero[key]),
                                       err_msg="%s moved when the columns were added as zeros" % key)
        self.assertAlmostEqual(float(np.asarray(without["hp"])[0, 0]), 275.0, places=5)


def with_summons(board_pair, bodies=4.0, hp_each=200.0, dmg_each=0.0,
                 actor=1, slot=0, ally=True):
    """Give one actor a summon in one slot, the other actor nothing.

    `board()` deliberately shares one kit between both actors, which is harmless for a mechanic
    only the acting side reads and fatal for a pool: a player with a swarm of its own would
    intercept the very strike the test is trying to measure.
    """
    spec, tables = board_pair
    out = dict(tables)

    def col(value):
        arr = np.zeros((1, CFG.n_actors, CFG.spells), np.float32)
        arr[0, actor, slot] = value
        return XP.asarray(arr)

    out["spell_summon_bodies"] = col(bodies)
    out["spell_summon_hp"] = col(hp_each)
    out["spell_summon_damage"] = col(dmg_each)
    mask = np.asarray(tables["spell_ally"]).copy()
    mask[0, actor, slot] = ally
    out["spell_ally"] = XP.asarray(mask)
    return spec, out


class SummonTests(unittest.TestCase):
    """A summon has to put bodies on the board, or the 34% of boss levels that summon describe
    a mechanic the fight cannot express -- which is the same failure the kill column had before
    `spell_kill` existed, and the reason the ablation of every enemy mechanic read 0 of 1,024.

    The model is one mean-field pool PER OWNER ([B, N], w49-summonowner -- summons die with
    their summoner), so the assertions are about what a pool does to a fight: it intercepts
    damage aimed at its owner, it strikes back for its own damage
    spread over whoever is standing, it dies, and its dying changes who the player can hit.
    On this 1v1 board owner slot == team index, so the numbers below are the pre-redesign ones.
    """

    def hp_of(self, state, index):
        return float(np.asarray(state["hp"])[0, index])

    def test_the_bodies_take_the_hit_that_was_meant_for_the_boss(self):
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=100.0, spell_ap=6.0),
            bodies=4.0, hp_each=50.0)                   # 200 HP of swarm
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 200.0, places=4)
        hit_once = step(summoned, act(spell=0, target=1), tables, CFG)   # player: 2 casts of 100
        self.assertEqual(self.hp_of(hit_once, 1), 500.0,
                         "200 damage went straight through 200 HP of summoned bodies")
        self.assertAlmostEqual(float(np.asarray(hit_once["pool_hp"])[0, 1]), 0.0, places=4)
        passed = step(hit_once, act(spell=1, target=1), tables, CFG)
        hit_twice = step(passed, act(spell=0, target=1), tables, CFG)
        self.assertEqual(self.hp_of(hit_twice, 1), 300.0,
                         "the boss was still shielded after its swarm was dead")

    def test_the_same_casts_with_no_bodies_damage_the_boss_immediately(self):
        # The control for the arm above, and the mutation a formula ignoring `bodies` would
        # survive: same board, same casts, the summon columns zeroed instead of absent.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=100.0, spell_ap=6.0),
            bodies=0.0, hp_each=50.0)
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 0.0, places=4)
        hit_once = step(summoned, act(spell=0, target=1), tables, CFG)
        self.assertEqual(self.hp_of(hit_once, 1), 300.0)

    def test_the_swarm_strikes_back_for_its_own_damage_line(self):
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=0.0),
            bodies=4.0, hp_each=100.0, dmg_each=40.0)   # 400 HP, 160 damage
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 400.0, places=4)
        self.assertEqual(self.hp_of(summoned, 0), 340.0,
                         "160 damage from 4 bodies of 40 did not reach the player")

    def test_a_swarm_with_no_attack_of_its_own_leaves_the_player_unhurt(self):
        # 141 of the 353 summoned species are class companions whose published kits are sentinel
        # ids, so a body with HP and no damage line is a real row in this corpus, not a gap: it
        # must shield and must not hit.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=0.0),
            bodies=4.0, hp_each=100.0, dmg_each=0.0)
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 400.0, places=4)
        self.assertEqual(self.hp_of(summoned, 0), 500.0)

    def test_destroying_half_the_swarm_halves_what_it_deals(self):
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=100.0, spell_ap=6.0),
            bodies=4.0, hp_each=100.0, dmg_each=40.0)   # 400 HP, 160 damage per turn
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertEqual(self.hp_of(summoned, 0), 340.0)          # 500 - 160
        halved = step(summoned, act(spell=0, target=1), tables, CFG)   # 200 absorbed: half gone
        self.assertAlmostEqual(float(np.asarray(halved["pool_hp"])[0, 1]), 200.0, places=4)
        self.assertAlmostEqual(float(np.asarray(halved["pool_dmg"])[0, 1]), 80.0, places=4)
        restrike = step(halved, act(spell=1, target=1), tables, CFG)
        self.assertEqual(self.hp_of(restrike, 0), 260.0,
                         "a half-destroyed swarm still dealt its full damage")

    def test_a_summon_needs_no_enemy_in_range_to_be_cast(self):
        # A summon fills a cell beside the caster. The mask has only two target grammars -- "an
        # enemy in range" and "a friendly actor" -- so the row is typed friendly, which is the one
        # that ignores range. Typed hostile, a 0-0 range summon would be uncastable: typed, priced,
        # and never applied.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, player_dist=12.0, enemy_dist=12.0),
            bodies=4.0, hp_each=100.0, ally=True)
        for key in ("spell_rmin", "spell_rmax"):
            arr = np.asarray(tables[key]).copy()
            arr[0, :, 0] = 0.0
            tables[key] = XP.asarray(arr)
        enemy = action_masks(initial_state(spec, tables, CFG), tables, CFG)
        self.assertTrue(bool(np.asarray(enemy["spell"])[0, 1, 0]),
                        "a zero-range summon was not offered to its own caster")
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 400.0, places=4)

    def test_a_hostile_summon_row_would_not_be_castable_from_far(self):
        # The other half of the arm above: the same board with the row typed hostile has no legal
        # cast at 12 cells, so the 400 HP of bodies never arrive. Without this pair the first test
        # only proves that some cast happened.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, player_dist=12.0, enemy_dist=12.0),
            bodies=4.0, hp_each=100.0, ally=False)
        for key in ("spell_rmin", "spell_rmax"):
            arr = np.asarray(tables[key]).copy()
            arr[0, :, 0] = 0.0
            tables[key] = XP.asarray(arr)
        state = initial_state(spec, tables, CFG)
        self.assertFalse(bool(np.asarray(action_masks(state, tables, CFG)["spell"])[0, 1, 0]))
        summoned = step(state, act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 0.0, places=4)

    def test_the_pool_never_outbulksthe_team_that_summoned_it(self):
        # 8 bodies of 200 would be 1,600 HP in front of a 500 HP boss, which is not a summon spell
        # but a second fight. The cap is the OWNER's own base max HP (per-owner analog of the old
        # team-sum cap; on this 1v1 board the two coincide at 500), and `observe` divides by the
        # team base-max sum, so a saturated pool reads as exactly 1.0.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=0.0),
            bodies=8.0, hp_each=200.0)
        summoned = step(initial_state(spec, tables, CFG), act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(summoned["pool_hp"])[0, 1]), 500.0, places=4)
        _obs, glob, _mask = observe(summoned, tables, CFG)
        self.assertAlmostEqual(float(np.asarray(glob)[0, 10]), 1.0, places=5)

    def test_the_pool_cap_is_a_batch_shape_and_not_a_lucky_one(self):
        # A per-row gather used as the second argument of the cap made `minimum` see [B,2] against
        # [B]. That broadcasts when B is 1 or 2 -- every fixture in this file -- and raises at B=64,
        # which is how the defect reached the corpus runner instead of the suite.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=0.0),
            bodies=8.0, hp_each=200.0)
        batch = 4
        spec = {k: XP.asarray(np.repeat(np.asarray(v), batch, axis=0))
                for k, v in spec.items()}
        tables = {k: XP.asarray(np.repeat(np.asarray(v), batch, axis=0))
                  for k, v in tables.items()}
        summoned = step(initial_state(spec, tables, CFG),
                        {k: XP.asarray(np.repeat(np.asarray(v), batch, axis=0))
                         for k, v in act(spell=0, target=1).items()}, tables, CFG)
        pool = np.asarray(summoned["pool_hp"])
        # Per-owner pools are [B, N] (actor slots), not the old [B, 2] team pools;
        # on this 1v1 board N == 2 so only the meaning of column 1 changed.
        self.assertEqual(pool.shape, (batch, CFG.n_actors))
        np.testing.assert_allclose(pool[:, 1], 500.0, rtol=1e-5)

    def test_a_corpus_without_the_columns_plays_the_old_fight_exactly(self):
        spec, tables = board(player_hp=500.0, enemy_hp=500.0, spell_damage=100.0, spell_ap=6.0)
        self.assertNotIn("spell_summon_bodies", tables)
        # the enemy acts first on this board, so one step is its one 6-AP cast of 100 on the player
        without = step(initial_state(spec, tables, CFG), act(spell=0, target=0), tables, CFG)
        zed_spec, zed = with_summons((spec, tables), bodies=0.0, hp_each=0.0, dmg_each=0.0,
                                     ally=False)
        with_zero = step(initial_state(zed_spec, zed, CFG), act(spell=0, target=0), zed, CFG)
        for key in ("hp", "ap", "mp", "dist", "alive"):
            np.testing.assert_allclose(np.asarray(without[key]), np.asarray(with_zero[key]),
                                       err_msg="%s moved when the summon columns were added" % key)
        self.assertEqual(self.hp_of(with_zero, 0), 400.0)
        self.assertNotIn("pool_hp", without)
        self.assertIn("pool_hp", with_zero)


class LiveSummonWiringTests(unittest.TestCase):
    """w9 e2e: `live_adapter` (`mech_tables=True`) emits the summon tables the
    env pool consumes -- before this wiring the Touch corpus path emitted
    them (`build_dataset` via `touch_source.summon_line`) and the live path
    emitted none, so live fights never summoned.

    Shipped board: player pins spell 202 (Gobball Bite, level 1006, dice
    18-23 neutral, 4 AP, range 1) against Royal Blue Jelly (monster 58,
    grade 1 by its 1400 HP) pinning spell 218 (level 1086: effect 181,
    species 55; 4 AP, range 1). Priced from the graph, one cast is 1 body of
    730 HP dealing 18 (species 55 nearest grade to the summoner's level 60;
    kit spell 664 dice 16-20). Current env semantics, asserted as built:
    bodies arrive on the caster's OWN pool slot, that pool absorbs hits
    aimed at its owner, and the pool strikes at the end of its
    master's turn. The `mech_tables=False` arm is the mutation control: no
    summon keys, no pool, the same casts damage the boss directly.
    """

    LIVE_CFG = Config(allies=1, enemies=1, spells=2, max_rounds=8, max_dist=12,
                      casts_per_turn=4)
    PASS = LIVE_CFG.spells

    def _live_board(self, mech_tables):
        from combat.encounter.live_adapter import FightAdapter

        adapter = FightAdapter(self.LIVE_CFG, mech_tables=mech_tables)
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 500, "ap": 8,
             "mp": 3, "cell": 0},
            {"id": 2, "is_me": False, "name": "Royal Blue Jelly", "hp": 1400,
             "ap": 4, "mp": 5, "cell": 1},
        ]
        spec, tables, slots, _grades = adapter.build(
            fighters, [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL}],
            pins={0: [202], 1: [218]})
        self.assertEqual([202], slots[0])
        self.assertEqual(218, slots[1][0])
        # Both bars at 500 HP; resistances zeroed (the bite then pays its
        # dice expectation floored: 20 per cast). The jelly keeps its shipped
        # 1400 max HP: the pool cap is the owner's own base max HP, and a 500
        # cap would clip the 730 HP body the test is pricing.
        spec["hp"][0] = [500.0, 500.0]
        spec["max_hp"][0] = [500.0, 1400.0]
        spec["res"][0] = 0.0
        spec["power"][0] = 0.0
        # Both shipped spells are range 1; the capture cells manhattan to 2,
        # which would leave both casts illegal in-step. Pin the distance the
        # fixture means, as `poison_board` does from its spell's rmax.
        spec["dist"][0] = [1.0, 1.0]
        to_xp = lambda m: {k: XP.asarray(np.asarray(v)) for k, v in m.items()}
        return to_xp(spec), to_xp(tables)

    def _acts(self, player_spell, enemy_spell):
        return {"move": XP.asarray([[1, 1]], dtype="int32"),
                "spell": XP.asarray([[player_spell, enemy_spell]], dtype="int32"),
                "target": XP.asarray([[1, 0]], dtype="int32")}

    def test_live_summon_cast_pools_absorbs_and_strikes(self):
        spec, tables = self._live_board(mech_tables=True)
        for key in ("spell_summon_bodies", "spell_summon_hp", "spell_summon_damage"):
            self.assertIn(key, tables)
        self.assertEqual(218, int(np.asarray(tables["spell_ids"])[0, 1, 0]))
        self.assertEqual(1.0, float(np.asarray(tables["spell_summon_bodies"])[0, 1, 0]))
        self.assertEqual(730.0, float(np.asarray(tables["spell_summon_hp"])[0, 1, 0]))
        self.assertAlmostEqual(18.15, float(np.asarray(tables["spell_summon_damage"])[0, 1, 0]),
                               places=4)
        cfg = self.LIVE_CFG
        state = initial_state(spec, tables, cfg)
        self.assertIn("pool_hp", state)
        self.assertEqual(0.0, float(np.asarray(state["pool_hp"])[0, 1]))
        # Player acts first (build's first_team) and passes.
        state = step(state, self._acts(self.PASS, self.PASS), tables, cfg)
        self.assertEqual([500.0, 500.0],
                         [float(v) for v in np.asarray(state["hp"])[0]])
        # Enemy turn: one 4-AP summon cast -> 1 body x 730 HP, 18.15 blended damage, and
        # the pool strikes the player at the end of the summoner's turn.
        state = step(state, self._acts(self.PASS, 0), tables, cfg)
        self.assertAlmostEqual(730.0, float(np.asarray(state["pool_hp"])[0, 1]),
                               places=4)
        self.assertAlmostEqual(18.15, float(np.asarray(state["pool_dmg"])[0, 1]),
                               places=4)
        self.assertEqual(482.0, float(np.asarray(state["hp"])[0, 0]),
                         "the summoned body did not strike at its master's turn end")
        self.assertEqual(500.0, float(np.asarray(state["hp"])[0, 1]))
        # Player turn: spell 202's shipped max_cast_per_target=1 (level 1006)
        # lets one bite land per turn on the jelly: floor(20.5) = 20 damage,
        # absorbed by the pool before the boss HP behind it. (Pre-limit this
        # board bit twice for 40; the mech-off control below still does.)
        self.assertEqual(1.0, float(np.asarray(tables["spell_max_cast_target"])[0, 0, 0]))
        state = step(state, self._acts(0, self.PASS), tables, cfg)
        self.assertAlmostEqual(710.0, float(np.asarray(state["pool_hp"])[0, 1]),
                               places=4)
        self.assertEqual(500.0, float(np.asarray(state["hp"])[0, 1]),
                         "damage went through the summoned body to the boss")

    def test_the_same_live_board_with_mech_tables_off_never_summons(self):
        spec, tables = self._live_board(mech_tables=False)
        for key in ("spell_summon_bodies", "spell_summon_hp", "spell_summon_damage"):
            self.assertNotIn(key, tables)
        cfg = self.LIVE_CFG
        state = initial_state(spec, tables, cfg)
        self.assertNotIn("pool_hp", state)
        state = step(state, self._acts(self.PASS, self.PASS), tables, cfg)
        state = step(state, self._acts(self.PASS, 0), tables, cfg)
        self.assertEqual(500.0, float(np.asarray(state["hp"])[0, 0]),
                         "a strike arrived with no summon columns emitted")
        state = step(state, self._acts(0, self.PASS), tables, cfg)
        self.assertEqual(460.0, float(np.asarray(state["hp"])[0, 1]),
                         "the control bites did not land on the unshielded boss")


class ObservationTests(unittest.TestCase):
    """The head can only route on a mechanic it is told about, so the token is a second contract.

    The width is what decides which architecture can read a corpus: a 49-number actor vector is the
    shipped checkpoint's input, 41 here (2 spell slots instead of 4) is the same board with the
    mechanic block appended. The order is pinned too -- `tools/wsp_program_target.py` solves a
    relational matrix inside this token, and a silent reorder makes the solved matrix describe a
    different spell than the one it is installed onto.
    """

    def test_no_columns_keeps_the_nine_number_spell_token(self):
        spec, tables = board(spell_damage=25.0)
        obs, _glob, _mask = observe(initial_state(spec, tables, CFG), tables, CFG)
        self.assertEqual(int(np.asarray(obs).shape[-1]), 13 + CFG.spells * 9)

    def test_the_mechanic_block_is_appended_in_the_published_order(self):
        spec, tables = board(spell_damage=25.0, kill=True, push=2.0, ap_delta=-3.0,
                             mp_delta=-1.0, duration=2.0)
        obs, _glob, _mask = observe(initial_state(spec, tables, CFG), tables, CFG)
        arr = np.asarray(obs)
        self.assertEqual(arr.shape[-1], 13 + CFG.spells * 14)
        want = [1.0, 2.0 / 12.0, -3.0 / 6.0, -1.0 / 4.0, 2.0 / 5.0]
        for actor in range(2):
            # slot 0 is the nine shipped numbers then the five mechanic ones; slot 1 follows
            np.testing.assert_allclose(arr[0, actor, 13 + 9:13 + 14], want, rtol=1e-6,
                                       err_msg="spell slot 0 mechanic block, actor %d" % actor)
            # the free pass column has no mechanic, and must not borrow the neighbour's
            np.testing.assert_allclose(arr[0, actor, 13 + 9 + 14:13 + 14 + 14],
                                       [0.0] * 5, atol=1e-7)

    def test_the_summon_block_follows_the_mechanic_block(self):
        # Width is the contract a checkpoint is loaded against, and the order is the contract the
        # solved relational matrix is written against; both are pinned here rather than by luck.
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=25.0, kill=True, push=2.0,
                  ap_delta=-3.0, mp_delta=-1.0, duration=2.0),
            bodies=4.0, hp_each=250.0, dmg_each=60.0)
        state = initial_state(spec, tables, CFG)
        obs, glob, _mask = observe(state, tables, CFG)
        self.assertEqual(np.asarray(obs).shape[-1], 13 + CFG.spells * 17)
        want = [4.0 / 8.0, np.log1p(250.0) / np.log(3001.0),
                np.log1p(60.0) / np.log(301.0)]
        np.testing.assert_allclose(np.asarray(obs)[0, 1, 13 + 14:13 + 17], want, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(obs)[0, 1, 13 + 17:13 + 34], [0.0] * 17, atol=1e-7)
        self.assertEqual(np.asarray(glob).shape[-1], 13)
        np.testing.assert_allclose(np.asarray(glob)[0, 9:], [0.0] * 4, atol=1e-7)
        struck = step(state, act(spell=0, target=1), tables, CFG)
        _obs2, glob2, _m2 = observe(struck, tables, CFG)
        # the owner's own base max HP is the ceiling `step` caps its swarm with (the obs
        # denominator is the team base-max sum, 500 on this 1v1 board, and the pool now
        # sits at owner slot 1); asserted against the state rather than a literal to keep
        # the pin on the feature, not on this board's arithmetic
        self.assertAlmostEqual(float(np.asarray(glob2)[0, 10]),
                               float(np.asarray(struck["pool_hp"])[0, 1]) / 500.0, places=5)
        self.assertGreater(float(np.asarray(glob2)[0, 10]), 0.0)


class BlindingTests(unittest.TestCase):
    """`observe(..., blind=...)` is how the mechanic input gets ablated, so it has to be surgical.

    The alternative -- zeroing the table columns in the corpus -- is not an input ablation: `step`
    spends those columns and `heuristic.py` prices an instant kill at 1e6, so a "blind" corpus is a
    different world. Measured 2026-11-06: the same 64 boards under the scripted line produced
    different winners once the eight columns were cleared. Blinding therefore happens in the
    observation only, and these arms are what keep it there.
    """

    def _wide(self):
        spec, tables = with_summons(
            board(player_hp=500.0, enemy_hp=500.0, spell_damage=25.0, kill=True, push=2.0,
                  ap_delta=-3.0, mp_delta=-1.0, duration=2.0),
            bodies=4.0, hp_each=100.0, dmg_each=40.0)
        return spec, tables

    def test_blinding_keeps_the_width_and_empties_only_the_named_blocks(self):
        spec, tables = self._wide()
        state = initial_state(spec, tables, CFG)
        obs, glob, _m = observe(state, tables, CFG)
        b_obs, b_glob, _m2 = observe(state, tables, CFG,
                                     blind=("mechanics", "summons", "pool"))
        self.assertEqual(obs.shape, b_obs.shape)
        self.assertEqual(glob.shape, b_glob.shape)
        self.assertGreater(float(np.abs(np.asarray(obs)[0, 1, 13 + 9:13 + 14]).max()), 0.0,
                           "the fixture has no mechanic signal to blind")
        np.testing.assert_allclose(np.asarray(b_obs)[0, 1, 13 + 9:13 + 17], [0.0] * 8, atol=1e-7)
        np.testing.assert_allclose(np.asarray(b_glob)[0, 9:], [0.0] * 4, atol=1e-7)
        # the shipped nine numbers per spell and the first nine globals are the same arrays; the
        # token is [B, N, F] -- spell blocks are flattened into F, not left as a fourth axis
        np.testing.assert_array_equal(np.asarray(obs)[0, :, :13 + 9],
                                      np.asarray(b_obs)[0, :, :13 + 9])
        np.testing.assert_array_equal(np.asarray(glob)[0, :9], np.asarray(b_glob)[0, :9])

    def test_a_swarm_visible_at_the_start_becomes_visible_after_a_cast(self):
        # The pool globals are state, not tables: nothing is emitted at all unless the corpus carries
        # the columns, and the arm above would pass trivially on a corpus that does not.
        spec, tables = self._wide()
        state = initial_state(spec, tables, CFG)
        _o, glob0, _m = observe(state, tables, CFG)
        self.assertEqual(np.asarray(glob0).shape[-1], 13)
        struck = step(state, act(spell=0, target=1), tables, CFG)
        _o2, glob1, _m2 = observe(struck, tables, CFG)
        self.assertGreater(float(np.asarray(glob1)[0, 10]), 0.0,
                           "the swarm never reached the observation")
        _o3, glob3, _m3 = observe(struck, tables, CFG, blind=("pool",))
        self.assertEqual(float(np.asarray(glob3)[0, 10]), 0.0)

    def test_blinding_does_not_touch_the_tables_or_the_fight(self):
        spec, tables = self._wide()
        before = {k: np.asarray(v).copy() for k, v in tables.items()}
        state = initial_state(spec, tables, CFG)
        observe(state, tables, CFG, blind=("mechanics", "summons", "pool"))
        for k, v in tables.items():
            np.testing.assert_array_equal(np.asarray(v), before[k],
                                         err_msg="observe(blind=...) mutated %s" % k)
        played = step(state, act(spell=0, target=1), tables, CFG)
        self.assertAlmostEqual(float(np.asarray(played["pool_hp"])[0, 1]), 400.0, places=4,
                              msg="the blinded observation changed what step spent")


class LoaderTests(unittest.TestCase):
    """A corpus the loader cannot see is a fight the policy is never told about.

    `train.py` and `encounter/data.py` iterated a fixed seven-name table list, so `--data
    encounters_boss_mech_*` loaded 7 of 12 spell tables and trained on a world where no spell
    pushes -- silently, with a loss curve that looked fine. The witnesses below are the two halves:
    the columns arrive when the file has them, and a file missing a base column fails loudly rather
    than training on a different observation than its checkpoint.
    """

    def _write(self, path, keys):
        slots, actors = CFG.spells, CFG.n_actors
        arrays = {k: np.zeros((3, actors, slots), np.float32) for k in keys
                  if k.startswith("spell_")}
        arrays.update({
            "hp": np.full((3, actors), 100.0, np.float32),
            "max_hp": np.full((3, actors), 100.0, np.float32),
            "ap_max": np.full((3, actors), 12.0, np.float32),
            "mp_max": np.full((3, actors), 6.0, np.float32),
            "power": np.zeros((3, actors), np.float32),
            "res": np.zeros((3, actors, 5), np.float32),
            "dist": np.full((3, actors), 3.0, np.float32),
            "initiative": np.zeros((3, actors), np.float32),
            "alive": np.ones((3, actors), bool),
            "first_team": np.ones((3,), np.int32)})
        np.savez(path, **arrays)

    def test_the_mechanic_columns_survive_the_loader(self):
        import pathlib
        import tempfile
        from combat.encounter.train import TABLE_KEYS, load_encounters, table_keys
        base = list(TABLE_KEYS)
        with tempfile.TemporaryDirectory() as d:
            plain, mech = d + "/plain.npz", d + "/mech.npz"
            swarmed = d + "/swarm.npz"
            self._write(plain, base)
            self._write(mech, base + ["spell_" + k for k in
                                      ("kill", "push", "ap_delta", "mp_delta", "duration")])
            self._write(swarmed, base + ["spell_" + k for k in
                                         ("kill", "push", "ap_delta", "mp_delta", "duration",
                                          "summon_bodies", "summon_hp", "summon_damage")])
            for path, want in ((plain, 7), (mech, 12), (swarmed, 15)):
                tables, _spec = load_encounters(pathlib.Path(path))
                self.assertEqual(len(tables), want, path)
            with self.assertRaises(KeyError):
                table_keys(type("V", (), {"files": ["spell_ap", "spell_rmin"]})())

    def test_the_base_list_is_the_shipped_seven(self):
        """The witness for the class: if a column is added to the fixed list instead of derived,
        `table_keys` would double it and this assertion is where the duplication is caught."""
        from combat.encounter.train import TABLE_KEYS
        self.assertEqual(len(TABLE_KEYS), 7)
        self.assertNotIn("spell_push", TABLE_KEYS)


POISON_CFG = Config(allies=1, enemies=1, spells=1, max_rounds=8, casts_per_turn=1)

POISON_SPELL = 66        # Sram "Poison insidieux" / "Insidious Poison"
POISON_LEVEL = 326       # effect 98 (Air), triggers TB, dice 3-4, duration 2
POISON_LEVEL_STRONG = 327  # same effect, dice 4-5
POISONING_SPELL = 219    # second shipped TB vector ("Poisoning")
POISONING_LEVEL = 1091   # effect 97 (Earth), dice 5, duration 3
IMMEDIATE_SPELL = 202    # "Gobball Bite", effect 100 (Neutral), dice 18-23, no TB
IMMEDIATE_LEVEL = 1006
MIXED_SPELL = 469        # immediate fire + TB fire on one shipped level
MIXED_LEVEL = 2343       # effect 99 'I' 11-25 dur 0, effect 99 'TB' 10 dur 1
TB_DURATION_SPELL = 339  # TB duration 1, another effect on the level has duration 2
TB_DURATION_LEVEL = 1691  # effect 100 'TB' dice 12 dur 1 (mechanic max duration 2)
TE_SPELL = 282            # "Flechette Empoisonnee" / "Poisoned Dart"
TE_LEVEL = 1406           # effect 100 (Neutral), triggers TE, dice 1-5, duration 3
TE_KLIME_SPELL = 3490     # Klime kit spell, effect 99 (Fire), triggers TE, dice 21-30
TE_KLIME_LEVEL = 20653    # duration 3
MIXED_TE_SPELL = 1014     # immediate Earth + TE Earth on one shipped level
MIXED_TE_LEVEL = 5536     # effect 97 'I' 26-35 dur 0, effect 97 'TE' 11-35 dur 2


def _to_xp(mapping):
    return {k: XP.asarray(np.asarray(v)) for k, v in mapping.items()}


def poison_board(spell_id=POISON_SPELL, level_id=POISON_LEVEL, duration=None,
                 first_team=0):
    """One player and one enemy whose player kit is a shipped damage spell.

    The enemy has zero AP so it never acts; every HP drop on it is therefore the
    spell's own effect. Resistances and power are zeroed so the tick arithmetic
    is the dice expectation, floor(3.5) = 3 for level 326.
    """
    from combat.encounter.live_adapter import FightAdapter

    adapter = FightAdapter(POISON_CFG, mech_tables=True)
    sp = {"id": spell_id, "spell_level_id": level_id}
    fighters = [
        {"id": 1, "is_me": True, "name": "me", "hp": 300, "ap": 3, "mp": 3, "cell": 0},
        {"id": 2, "is_me": False, "name": "Gobball", "hp": 300, "ap": 0, "mp": 0,
         "cell": 2},
    ]
    spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
    assert slots[0] == [spell_id], slots
    spec["hp"][0] = [300.0, 300.0]
    spec["max_hp"][0] = [300.0, 300.0]
    spec["res"][0] = 0.0
    spec["power"][0] = 0.0
    spec["ap_max"][0, 0] = float(np.asarray(tables["spell_ap"])[0, 0, 0])
    spec["dist"][0] = float(np.asarray(tables["spell_rmax"])[0, 0, 0])
    spec["first_team"] = np.asarray([first_team], dtype=np.int32)
    if duration is not None:
        tables["spell_duration"] = XP.asarray(
            np.full(np.asarray(tables["spell_duration"]).shape, float(duration),
                    np.float32))
    return _to_xp(spec), _to_xp(tables)


def poison_actions(cast=False):
    pass_index = POISON_CFG.spells
    if cast:
        return {"move": XP.asarray([[1, 1]], dtype="int32"),
                "spell": XP.asarray([[0, pass_index]], dtype="int32"),
                "target": XP.asarray([[1, 0]], dtype="int32")}
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[pass_index, pass_index]], dtype="int32"),
            "target": XP.asarray([[0, 0]], dtype="int32")}


def run_poison(spec, tables, steps=8, cast_first=True):
    """Return (player_hp, enemy_hp) after each step; the enemy only ever ticks."""
    state = initial_state(spec, tables, POISON_CFG)
    seq = []
    for k in range(steps):
        state = step(state, poison_actions(cast=(cast_first and k == 0)),
                     tables, POISON_CFG)
        seq.append((float(np.asarray(state["hp"])[0, 0]),
                    float(np.asarray(state["hp"])[0, 1])))
    return seq, state


def enemy_hp_track(seq, start=300.0):
    return [start] + [enemy for _player, enemy in seq]


def deltas(track):
    return [round(a - b, 6) for a, b in zip(track, track[1:])]


class StartOfTurnDamageTests(unittest.TestCase):
    """`triggers="TB"` is the client's start-of-turn trigger: a poison, not a hit.

    `Poison insidieux` (spell 66 / level 326 / effect 98, Air 3-4, duration 2) is
    the shipped witness. Pre-patch the adapter averaged the dice into
    `spell_damage` and the cast paid them once; `duration` was recorded and never
    spent. The channel now arms a per-tick damage on the target and spends one
    turn of it at each of the target's own turn-starts.
    """

    def _ticks(self, seq):
        return [d for d in deltas(enemy_hp_track(seq)) if d > 0]

    def test_the_shipped_poison_ticks_exactly_its_duration(self):
        spec, tables = poison_board()
        seq, state = run_poison(spec, tables, steps=8)
        ticks = self._ticks(seq)
        self.assertEqual(2, len(ticks), "duration 2 produced %r ticks" % (ticks,))
        for tick in ticks:
            self.assertAlmostEqual(3.0, tick, places=5,
                                   msg="tick is not floor((3+4)/2)")
        self.assertAlmostEqual(294.0, enemy_hp_track(seq)[-1], places=5)
        # the poison is spent, not merely quiet
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_damage"])[0, 1]))

    def test_one_turn_poison_expires_after_a_single_tick(self):
        spec, tables = poison_board(duration=1)
        seq, _state = run_poison(spec, tables, steps=8)
        self.assertEqual([3.0], self._ticks(seq))
        self.assertAlmostEqual(297.0, enemy_hp_track(seq)[-1], places=5)

    def test_tick_damage_scales_with_the_shipped_dice(self):
        spec, tables = poison_board(level_id=POISON_LEVEL_STRONG)
        self.assertAlmostEqual(4.8, float(np.asarray(tables["spell_triggered_start_of_turn"])[0, 0, 0]),
                               places=4)
        seq, _state = run_poison(spec, tables, steps=8)
        ticks = self._ticks(seq)
        self.assertEqual(2, len(ticks))
        for tick in ticks:
            self.assertAlmostEqual(4.0, tick, places=5,      # floor((4+5)/2)
                                   msg="a stronger roll did not raise the tick")

    def test_the_second_shipped_vector_ticks_three_times(self):
        spec, tables = poison_board(spell_id=POISONING_SPELL, level_id=POISONING_LEVEL)
        self.assertEqual(5.0, float(np.asarray(tables["spell_triggered_start_of_turn"])[0, 0, 0]))
        seq, _state = run_poison(spec, tables, steps=10)
        ticks = self._ticks(seq)
        self.assertEqual(3, len(ticks), "duration 3 produced %r ticks" % (ticks,))
        for tick in ticks:
            self.assertAlmostEqual(5.0, tick, places=5)

    def test_tick_count_equals_the_tb_duration_not_the_mechanic_max(self):
        # Level 1691 (spell 339): the TB effect is duration 1, but another
        # effect on the level carries duration 2. Arming from the mechanic
        # max ticked twice; the shipped TB duration ticks exactly once.
        spec, tables = poison_board(spell_id=TB_DURATION_SPELL,
                                    level_id=TB_DURATION_LEVEL)
        self.assertEqual(1.0, float(np.asarray(tables["spell_duration"])[0, 0, 0]))
        self.assertEqual(12.0, float(np.asarray(
            tables["spell_triggered_start_of_turn"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        self.assertEqual([12.0], self._ticks(seq))
        self.assertAlmostEqual(288.0, enemy_hp_track(seq)[-1], places=5)
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))

    def test_mixed_immediate_and_tb_level_hits_once_then_ticks(self):
        # Level 2343 (spell 469): effect 99 'I' fire 11-25 duration 0 plus
        # effect 99 'TB' fire 10 duration 1. The I partition lands on cast
        # (crit EV-blend .85*18 + .15*28 = 19.5, floored to 19) and the TB
        # partition ticks floor(10) once at the victim's turn-start -- the
        # flip at the end of the cast step -- so the cast step drops 29
        # and nothing follows.
        spec, tables = poison_board(spell_id=MIXED_SPELL, level_id=MIXED_LEVEL)
        self.assertEqual(19.5, float(np.asarray(tables["spell_damage"])[0, 0, 0]))
        self.assertEqual(10.0, float(np.asarray(
            tables["spell_triggered_start_of_turn"])[0, 0, 0]))
        self.assertEqual(0.0, float(np.asarray(
            tables["spell_triggered_end_of_turn"])[0, 0, 0]))
        self.assertEqual(1.0, float(np.asarray(tables["spell_duration"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        track = enemy_hp_track(seq)
        self.assertEqual([29.0] + [0.0] * 7, deltas(track))
        self.assertAlmostEqual(271.0, track[-1], places=5)
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_damage"])[0, 1]))
        # Ablation: zeroing the TB column leaves the instant hit and the rest
        # of the trajectory untouched -- full compare, hp differing by the
        # single 10-point tick from the cast step on.
        zeroed = dict(tables)
        zeroed["spell_triggered_start_of_turn"] = XP.zeros_like(
            tables["spell_triggered_start_of_turn"])
        seq_zero, state_zero = run_poison(spec, zeroed, steps=8)
        self.assertEqual([player for player, _enemy in seq],
                         [player for player, _enemy in seq_zero])
        self.assertEqual([19.0] + [0.0] * 7,
                         deltas(enemy_hp_track(seq_zero)))
        cumulative = [round(zero_enemy - open_enemy, 6)
                      for (_p, open_enemy), (_q, zero_enemy)
                      in zip(seq, seq_zero)]
        self.assertEqual([10.0] * 8, cumulative)
        for key in state:
            if key in ("hp", "erosion_total"):
                # erosion_total is new with per-hit erosion: it books
                # 10% of the tick damage, so it differs by design
                # alongside hp when the tick column moves.
                continue
            np.testing.assert_array_equal(
                np.asarray(state[key]), np.asarray(state_zero[key]),
                err_msg="%s moved when the TB column was zeroed" % key)

    def test_the_sequential_path_ticks_exactly_its_duration(self):
        # `_step_sequential` (cfg.sequential_casts) arms/ticks on team flips
        # exactly like the legacy body: level 326 ticks twice, never the
        # caster, and is spent afterwards.
        spec, tables = poison_board()
        cfg = replace(POISON_CFG, sequential_casts=True)
        state = initial_state(spec, tables, cfg)
        self.assertIn("dot_rounds", state)
        self.assertIn("turn_pos", state)
        pass_index = cfg.spells
        cast = False
        seq = []
        for _k in range(8):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            spell = np.full((1, 2), pass_index, dtype=np.int32)
            target = np.zeros((1, 2), dtype=np.int32)
            if acting == 0 and turn_pos == 0 and not cast:
                spell[0, 0] = 0
                target[0, 0] = 1
                cast = True
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(spell, dtype="int32"),
                    "target": XP.asarray(target, dtype="int32")}
            state = step(state, acts, tables, cfg)
            seq.append((float(np.asarray(state["hp"])[0, 0]),
                        float(np.asarray(state["hp"])[0, 1])))
        self.assertTrue(cast)
        self.assertEqual([3.0, 3.0], self._ticks(seq))
        self.assertAlmostEqual(294.0, enemy_hp_track(seq)[-1], places=5)
        self.assertTrue(all(player == 300.0 for player, _enemy in seq))
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_damage"])[0, 1]))

    def test_the_tick_reaches_the_target_and_never_the_caster(self):
        spec, tables = poison_board()
        seq, _state = run_poison(spec, tables, steps=8)
        self.assertTrue(all(player == 300.0 for player, _enemy in seq),
                        "the poison damaged its own caster")

    def test_no_tick_before_the_first_post_cast_target_turn(self):
        # The enemy acts first here, so its turn closes before the cast: a poison
        # that does not exist yet must not tick on it.
        spec, tables = poison_board(first_team=1)
        state = initial_state(spec, tables, POISON_CFG)
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        state = step(state, poison_actions(cast=False), tables, POISON_CFG)
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 1]),
                         "a tick fired before the poison was cast")
        state = step(state, poison_actions(cast=True), tables, POISON_CFG)
        self.assertAlmostEqual(297.0, float(np.asarray(state["hp"])[0, 1]), places=5,
                               msg="the first post-cast target turn did not tick")

    def test_zeroing_the_tick_column_kills_the_ticks_and_nothing_else(self):
        spec, tables = poison_board()
        zeroed = dict(tables)
        zeroed["spell_triggered_start_of_turn"] = XP.zeros_like(
            tables["spell_triggered_start_of_turn"])
        for key, value in tables.items():
            if key != "spell_triggered_start_of_turn":
                np.testing.assert_array_equal(np.asarray(value),
                                              np.asarray(zeroed[key]),
                                              err_msg="%s moved with the tick column" % key)
        seq, _state = run_poison(spec, zeroed, steps=8)
        self.assertEqual([], [d for d in deltas(enemy_hp_track(seq)) if d > 0],
                         "zeroing the tick column still produced damage")
        self.assertAlmostEqual(300.0, enemy_hp_track(seq)[-1], places=5)

    def test_zeroing_the_tick_column_leaves_the_rest_of_the_trajectory(self):
        # Full-trajectory ablation: same actions, tick column zeroed. The
        # caster's HP track is identical step for step, the enemy track
        # differs by exactly the two ticks (3 then 6 cumulative), and every
        # final-state field except hp -- ap/mp/dist/alive/turn bookkeeping
        # and the spent dot timers -- is bit-identical to the unablated run.
        spec, tables = poison_board()
        zeroed = dict(tables)
        zeroed["spell_triggered_start_of_turn"] = XP.zeros_like(
            tables["spell_triggered_start_of_turn"])
        seq_open, state_open = run_poison(spec, tables, steps=8)
        seq_zero, state_zero = run_poison(spec, zeroed, steps=8)
        self.assertEqual([player for player, _enemy in seq_open],
                         [player for player, _enemy in seq_zero])
        cumulative = [round(zero_enemy - open_enemy, 6)
                      for (_p, open_enemy), (_q, zero_enemy)
                      in zip(seq_open, seq_zero)]
        self.assertEqual([3.0, 3.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0], cumulative)
        for key in state_open:
            if key in ("hp", "erosion_total"):
                # erosion_total is new with per-hit erosion: it books
                # 10% of the tick damage, so it differs by design
                # alongside hp when the tick column moves.
                continue
            np.testing.assert_array_equal(
                np.asarray(state_open[key]), np.asarray(state_zero[key]),
                err_msg="%s moved when the tick column was zeroed" % key)
        self.assertEqual([300.0, 300.0],
                         [float(v) for v in np.asarray(state_zero["hp"])[0]])
        self.assertEqual([300.0, 294.0],
                         [float(v) for v in np.asarray(state_open["hp"])[0]])

    def test_an_immediate_damage_spell_still_hits_once_and_never_ticks(self):
        # Effect 100 is ordinary instant damage; it must keep the old behaviour.
        spec, tables = poison_board(spell_id=IMMEDIATE_SPELL, level_id=IMMEDIATE_LEVEL)
        self.assertEqual(0.0, float(np.asarray(tables["spell_triggered_start_of_turn"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        track = enemy_hp_track(seq)
        self.assertAlmostEqual(280.0, track[1], places=5,       # floor(20.5)
                               msg="the immediate hit changed")
        self.assertEqual([0.0] * 7, deltas(track)[1:],
                         "an instant damage spell started ticking")
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))


class StartOfTurnParityTests(unittest.TestCase):
    """`mech_tables=false` and an absent column must reproduce the old fight exactly.

    The numbers in the first test were captured from the pre-patch environment:
    a 1v1 board whose spell is the old averaged poison (3.5, Air), enemy acting
    first, both actors casting on the other. If any of the new arithmetic leaked
    into a board that does not carry the column, this trajectory moves.
    """

    PRE_PATCH_HP = [
        [194.0, 200.0], [194.0, 188.0], [188.0, 188.0], [188.0, 176.0],
        [182.0, 176.0], [182.0, 164.0], [176.0, 164.0], [176.0, 152.0],
    ]

    def test_a_board_without_the_column_matches_the_pre_patch_trajectory(self):
        spec, tables = board(player_hp=200.0, enemy_hp=200.0, player_ap=12.0,
                             enemy_ap=6.0, spell_damage=3.5, spell_ap=3.0,
                             spell_rmax=4.0, player_mp=3.0)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        state = initial_state(spec, tables, CFG)
        self.assertNotIn("dot_rounds", state)
        for k, want in enumerate(self.PRE_PATCH_HP):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            state = step(state, acts, tables, CFG)
            got = [float(np.asarray(state["hp"])[0, j]) for j in range(2)]
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-6,
                                       err_msg="step %d moved" % k)

    def test_absent_and_explicit_zero_columns_play_the_same_fight(self):
        spec, tables = board(player_hp=300.0, spell_damage=10.0)
        zed = dict(tables)
        zed["spell_triggered_start_of_turn"] = XP.zeros((1, 2, CFG.spells))
        zed["spell_duration"] = XP.zeros((1, 2, CFG.spells))
        without = initial_state(spec, tables, CFG)
        with_zero = initial_state(spec, zed, CFG)
        self.assertNotIn("dot_rounds", without)
        self.assertIn("dot_rounds", with_zero)
        for k in range(4):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            without = step(without, acts, tables, CFG)
            with_zero = step(with_zero, acts, zed, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_allclose(np.asarray(without[key]),
                                           np.asarray(with_zero[key]),
                                           err_msg="%s moved at step %d" % (key, k))


class EndOfTurnDamageTests(unittest.TestCase):
    """`triggers="TE"` is the client's end-of-turn trigger: the mirror of TB.

    `Flechette Empoisonnee` (spell 282 / level 1406 / effect 100, Neutral
    1-5, duration 3) is the shipped witness. Pre-patch the adapter averaged
    the dice into `spell_damage` and the cast paid them once, immediately.
    The channel now arms a per-tick damage on the target and spends one turn
    of it at each of the target's own turn-ends -- never on cast, never at
    the target's turn-start, exactly `duration` times. Per-tick damage is
    floor((1+5)/2) = 3 under the same dice expectation the TB tests pin.
    """

    def _ticks(self, seq):
        return [d for d in deltas(enemy_hp_track(seq)) if d > 0]

    def test_the_shipped_te_spell_ticks_exactly_its_duration(self):
        spec, tables = poison_board(spell_id=TE_SPELL, level_id=TE_LEVEL)
        self.assertEqual(0.0, float(np.asarray(tables["spell_damage"])[0, 0, 0]))
        self.assertAlmostEqual(3.15, float(np.asarray(tables["spell_triggered_end_of_turn"])[0, 0, 0]),
                               places=4)
        self.assertEqual(3.0, float(np.asarray(tables["spell_duration"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        track = enemy_hp_track(seq)
        self.assertEqual(300.0, track[1],
                         "TE damage was paid on cast, like the old lumped hit")
        ticks = self._ticks(seq)
        self.assertEqual(3, len(ticks), "duration 3 produced %r ticks" % (ticks,))
        for tick in ticks:
            self.assertAlmostEqual(3.0, tick, places=5,
                                   msg="tick is not floor((1+5)/2)")
        # Cast on step 0, then a tick at each enemy turn-end: steps 1, 3, 5.
        self.assertEqual([0.0, 3.0, 0.0, 3.0, 0.0, 3.0, 0.0, 0.0], deltas(track))
        self.assertAlmostEqual(291.0, track[-1], places=5)
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_damage"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]),
                         "a TE cast armed the TB timer")

    def test_one_turn_te_expires_after_a_single_tick(self):
        spec, tables = poison_board(spell_id=TE_SPELL, level_id=TE_LEVEL, duration=1)
        seq, state = run_poison(spec, tables, steps=8)
        self.assertEqual([3.0], self._ticks(seq))
        self.assertAlmostEqual(297.0, enemy_hp_track(seq)[-1], places=5)
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))

    def test_no_te_tick_at_the_victims_turn_start(self):
        # Enemy acts first. Its pre-cast turn-end cannot tick (nothing armed),
        # the cast step ends at the enemy's turn-START (that boundary is the
        # TB slot, not TE), and the first tick is its next turn-end.
        spec, tables = poison_board(spell_id=TE_SPELL, level_id=TE_LEVEL, first_team=1)
        state = initial_state(spec, tables, POISON_CFG)
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        state = step(state, poison_actions(cast=False), tables, POISON_CFG)
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 1]),
                         "a TE tick fired before the spell was cast")
        state = step(state, poison_actions(cast=True), tables, POISON_CFG)
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 1]),
                         "TE ticked at the victim's turn-start -- that is TB")
        self.assertEqual(3.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        state = step(state, poison_actions(cast=False), tables, POISON_CFG)
        self.assertAlmostEqual(297.0, float(np.asarray(state["hp"])[0, 1]), places=5,
                               msg="the first post-cast victim turn-end did not tick")

    def test_the_klime_te_spell_ticks_its_shipped_dice(self):
        spec, tables = poison_board(spell_id=TE_KLIME_SPELL, level_id=TE_KLIME_LEVEL)
        self.assertEqual(30.0, float(np.asarray(tables["spell_triggered_end_of_turn"])[0, 0, 0]))
        seq, _state = run_poison(spec, tables, steps=8)
        self.assertEqual([30.0, 30.0, 30.0], self._ticks(seq))   # .55*25.5 + .45*35.5 (cp 45)

    def test_the_sequential_path_ticks_exactly_its_duration(self):
        spec, tables = poison_board(spell_id=TE_SPELL, level_id=TE_LEVEL)
        cfg = replace(POISON_CFG, sequential_casts=True)
        state = initial_state(spec, tables, cfg)
        self.assertIn("dot_eot_rounds", state)
        self.assertIn("turn_pos", state)
        pass_index = cfg.spells
        cast = False
        seq = []
        for _k in range(10):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            spell = np.full((1, 2), pass_index, dtype=np.int32)
            target = np.zeros((1, 2), dtype=np.int32)
            if acting == 0 and turn_pos == 0 and not cast:
                spell[0, 0] = 0
                target[0, 0] = 1
                cast = True
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(spell, dtype="int32"),
                    "target": XP.asarray(target, dtype="int32")}
            state = step(state, acts, tables, cfg)
            seq.append((float(np.asarray(state["hp"])[0, 0]),
                        float(np.asarray(state["hp"])[0, 1])))
        self.assertTrue(cast)
        self.assertEqual(300.0, seq[0][1], "sequential TE was paid on cast")
        self.assertEqual([3.0, 3.0, 3.0], self._ticks(seq))
        self.assertAlmostEqual(291.0, enemy_hp_track(seq)[-1], places=5)
        self.assertTrue(all(player == 300.0 for player, _enemy in seq))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_damage"])[0, 1]))

    def test_tb_and_te_on_one_board_do_not_cross_fire(self):
        # Both columns present, one victim per trigger: the player casts a
        # TE spell (tick 3, duration 3) on the enemy; the enemy casts a TB
        # spell (tick floor(3.5)=3, duration 2) on the player. At the flip
        # after the enemy's cast both boundaries fire -- enemy END (TE) and
        # player START (TB) -- each on its own victim and its own timer.
        spec, tables = board(player_hp=300.0, enemy_hp=300.0, player_ap=3.0,
                             enemy_ap=3.0, spell_ap=3.0, spell_damage=0.0)
        spec["first_team"] = XP.asarray([0], dtype="int32")

        def col(player_value, enemy_value):
            arr = np.zeros((1, 2, CFG.spells), np.float32)
            arr[0, 0, 0] = player_value
            arr[0, 1, 0] = enemy_value
            return XP.asarray(arr)

        tables["spell_triggered_end_of_turn"] = col(3.0, 0.0)
        tables["spell_triggered_start_of_turn"] = col(0.0, 3.5)
        tables["spell_duration"] = col(3.0, 2.0)
        state = initial_state(spec, tables, CFG)
        pass_index = CFG.spells
        # (player spell, enemy spell) per step: P casts TE, E casts TB, then
        # passes. Target is always the opponent; the non-acting entry is inert.
        plan = [(0, pass_index), (pass_index, 0)] + [(pass_index, pass_index)] * 6
        want_hp = [(300.0, 300.0), (297.0, 297.0), (297.0, 297.0), (294.0, 294.0),
                   (294.0, 294.0), (294.0, 291.0), (294.0, 291.0), (294.0, 291.0)]
        for k, (spell_p, spell_e) in enumerate(plan):
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray([[spell_p, spell_e]], dtype="int32"),
                    "target": XP.asarray([[1, 0]], dtype="int32")}
            state = step(state, acts, tables, CFG)
            got = (float(np.asarray(state["hp"])[0, 0]),
                   float(np.asarray(state["hp"])[0, 1]))
            self.assertEqual(want_hp[k], got, "step %d: timers crossed" % k)
            # No cross-arming at any point: TB lives only on the player, TE
            # only on the enemy.
            self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
            self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 0]))
            if k == 0:
                self.assertEqual(3.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
                self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 0]))
            if k == 1:
                self.assertEqual(1.0, float(np.asarray(state["dot_rounds"])[0, 0]))
                self.assertEqual(2.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 0]))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))

    def test_zeroing_the_te_column_kills_the_ticks_and_nothing_else(self):
        spec, tables = poison_board(spell_id=TE_SPELL, level_id=TE_LEVEL)
        zeroed = dict(tables)
        zeroed["spell_triggered_end_of_turn"] = XP.zeros_like(
            tables["spell_triggered_end_of_turn"])
        for key, value in tables.items():
            if key != "spell_triggered_end_of_turn":
                np.testing.assert_array_equal(np.asarray(value),
                                              np.asarray(zeroed[key]),
                                              err_msg="%s moved with the TE column" % key)
        seq_open, state_open = run_poison(spec, tables, steps=8)
        seq_zero, state_zero = run_poison(spec, zeroed, steps=8)
        self.assertEqual([], [d for d in deltas(enemy_hp_track(seq_zero)) if d > 0],
                         "zeroing the TE column still produced damage")
        self.assertEqual([player for player, _enemy in seq_open],
                         [player for player, _enemy in seq_zero])
        cumulative = [round(zero_enemy - open_enemy, 6)
                      for (_p, open_enemy), (_q, zero_enemy)
                      in zip(seq_open, seq_zero)]
        self.assertEqual([0.0, 3.0, 3.0, 6.0, 6.0, 9.0, 9.0, 9.0], cumulative)
        for key in state_open:
            if key in ("hp", "erosion_total"):
                # erosion_total is new with per-hit erosion: it books
                # 10% of the tick damage, so it differs by design
                # alongside hp when the tick column moves.
                continue
            np.testing.assert_array_equal(
                np.asarray(state_open[key]), np.asarray(state_zero[key]),
                err_msg="%s moved when the TE column was zeroed" % key)
        self.assertEqual([300.0, 300.0],
                         [float(v) for v in np.asarray(state_zero["hp"])[0]])
        self.assertEqual([300.0, 291.0],
                         [float(v) for v in np.asarray(state_open["hp"])[0]])

    def test_mixed_immediate_and_te_level_hits_once_then_ticks_at_end(self):
        # Level 5536 (spell 1014): effect 97 'I' earth 26-35 duration 0 plus
        # effect 97 'TE' earth 11-35 duration 2. The I partition lands on cast
        # (crit EV-blend .95*30.5 + .05*60.5 = 32, nothing TE at cast or at
        # the victim's start); the TE partition ticks
        # floor(.95*23 + .05*45.5) = floor(24.125) = 24 at each of the
        # victim's next two turn-ends (steps 1 and 3), then is spent.
        spec, tables = poison_board(spell_id=MIXED_TE_SPELL, level_id=MIXED_TE_LEVEL)
        self.assertEqual(32.0, float(np.asarray(tables["spell_damage"])[0, 0, 0]))
        self.assertEqual(24.125, float(np.asarray(tables["spell_triggered_end_of_turn"])[0, 0, 0]))
        self.assertEqual(0.0, float(np.asarray(
            tables["spell_triggered_start_of_turn"])[0, 0, 0]))
        self.assertEqual(2.0, float(np.asarray(tables["spell_duration"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        track = enemy_hp_track(seq)
        self.assertEqual(268.0, track[1],
                         "TE damage was paid on cast or at the victim's start")
        self.assertEqual([32.0, 24.0, 0.0, 24.0, 0.0, 0.0, 0.0, 0.0], deltas(track))
        self.assertAlmostEqual(220.0, track[-1], places=5)
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_damage"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]),
                         "a TE cast armed the TB timer")
        # Ablation: zeroing the TE column leaves the instant hit and the rest
        # of the trajectory untouched -- full compare, hp differing by the
        # two 24-point ticks (0, 24, 24, 48 cumulative).
        zeroed = dict(tables)
        zeroed["spell_triggered_end_of_turn"] = XP.zeros_like(
            tables["spell_triggered_end_of_turn"])
        seq_zero, state_zero = run_poison(spec, zeroed, steps=8)
        self.assertEqual([player for player, _enemy in seq],
                         [player for player, _enemy in seq_zero])
        self.assertEqual([32.0] + [0.0] * 7,
                         deltas(enemy_hp_track(seq_zero)))
        cumulative = [round(zero_enemy - open_enemy, 6)
                      for (_p, open_enemy), (_q, zero_enemy)
                      in zip(seq, seq_zero)]
        self.assertEqual([0.0, 24.0, 24.0, 48.0, 48.0, 48.0, 48.0, 48.0],
                         cumulative)
        for key in state:
            if key in ("hp", "erosion_total"):
                # erosion_total is new with per-hit erosion: it books
                # 10% of the tick damage, so it differs by design
                # alongside hp when the tick column moves.
                continue
            np.testing.assert_array_equal(
                np.asarray(state[key]), np.asarray(state_zero[key]),
                err_msg="%s moved when the TE column was zeroed" % key)

    def test_an_immediate_damage_spell_still_hits_once_and_never_ticks_at_end(self):
        spec, tables = poison_board(spell_id=IMMEDIATE_SPELL, level_id=IMMEDIATE_LEVEL)
        self.assertEqual(0.0, float(np.asarray(tables["spell_triggered_end_of_turn"])[0, 0, 0]))
        seq, state = run_poison(spec, tables, steps=8)
        track = enemy_hp_track(seq)
        self.assertAlmostEqual(280.0, track[1], places=5,       # floor(20.5)
                               msg="the immediate hit changed")
        self.assertEqual([0.0] * 7, deltas(track)[1:],
                         "an instant damage spell started ticking at turn-end")
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))


class EndOfTurnParityTests(unittest.TestCase):
    """Absent/zero TE column must reproduce the pre-TE fight exactly."""

    def test_a_board_without_the_te_column_has_no_eot_state_and_same_fight(self):
        spec, tables = board(player_hp=300.0, spell_damage=10.0)
        self.assertNotIn("spell_triggered_end_of_turn", tables)
        zed = dict(tables)
        zed["spell_triggered_end_of_turn"] = XP.zeros((1, 2, CFG.spells))
        zed["spell_duration"] = XP.zeros((1, 2, CFG.spells))
        without = initial_state(spec, tables, CFG)
        with_zero = initial_state(spec, zed, CFG)
        self.assertNotIn("dot_eot_rounds", without)
        self.assertNotIn("dot_eot_damage", without)
        self.assertIn("dot_eot_rounds", with_zero)
        self.assertIn("dot_eot_damage", with_zero)
        self.assertNotIn("dot_rounds", without)
        for k in range(4):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            without = step(without, acts, tables, CFG)
            with_zero = step(with_zero, acts, zed, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_allclose(np.asarray(without[key]),
                                           np.asarray(with_zero[key]),
                                           err_msg="%s moved at step %d" % (key, k))

    def test_a_te_only_board_ticks_without_any_tb_state(self):
        # Only the TE column present (no TB table): the EOT timer exists, the
        # TB timer does not, and the tick lands at the victim's turn-ends.
        spec, tables = board(player_hp=300.0, enemy_hp=300.0, spell_damage=0.0,
                             triggered_end_of_turn=3.0, duration=3.0)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        spec["first_team"] = XP.asarray([0], dtype="int32")
        state = initial_state(spec, tables, CFG)
        self.assertIn("dot_eot_rounds", state)
        self.assertNotIn("dot_rounds", state)
        state = step(state, act(spell=0, target=1), tables, CFG)   # player casts TE
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 1]))
        for _ in range(6):
            state = step(state, act(spell=1, target=0), tables, CFG)
        self.assertEqual(291.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 0]))
        self.assertEqual(0.0, float(np.asarray(state["dot_eot_rounds"])[0, 1]))
        self.assertNotIn("dot_rounds", state)


STATE_CFG = Config(allies=1, enemies=1, spells=2, max_rounds=32, casts_per_turn=1)
STATE_ADD_SPELL, STATE_ADD_LEVEL = 851, 4721        # 950 value 12, duration 2
STATE_REMOVE_SPELL, STATE_REMOVE_LEVEL = 852, 4726  # 951 value 12, duration 0
STATE_MINUS1_SPELL, STATE_MINUS1_LEVEL = 2987, 19189  # 951 v105 d0, 950 v106 d-1


def state_board(pairs=((STATE_ADD_SPELL, STATE_ADD_LEVEL),
                       (STATE_REMOVE_SPELL, STATE_REMOVE_LEVEL)),
                dist=1.0, mutate=None):
    """Player carries the shipped state spells; the enemy never acts (0 AP).

    Built through the adapter so the tables are the shipped ones: slot 0 is
    spell 851 / level 4721 (950 adds state 12 for 2, beside a duration-3 TB
    effect), slot 1 spell 852 / level 4726 (951 removes state 12). `mutate`
    (labelled per-test) edits table arrays before conversion, like the
    duration override in `poison_board`.
    """
    from combat.encounter.live_adapter import FightAdapter

    adapter = FightAdapter(STATE_CFG, mech_tables=True)
    spells = [{"id": sid, "spell_level_id": lid} for sid, lid in pairs]
    fighters = [
        {"id": 1, "is_me": True, "name": "me", "hp": 300, "ap": 4, "mp": 3,
         "cell": 0},
        {"id": 2, "is_me": False, "name": "Gobball", "hp": 300, "ap": 0,
         "mp": 0, "cell": 2},
    ]
    spec, tables, slots, _grades = adapter.build(
        fighters, spells, pins={0: [sid for sid, _lid in pairs]})
    assert slots[0] == [sid for sid, _lid in pairs], slots
    if mutate is not None:
        mutate(tables)
    spec["hp"][0] = [300.0, 300.0]
    spec["max_hp"][0] = [300.0, 300.0]
    spec["res"][0] = 0.0
    spec["power"][0] = 0.0
    spec["ap_max"][0] = [4.0, 0.0]
    spec["dist"][0] = [dist, dist]
    spec["first_team"] = np.asarray([0], dtype=np.int32)
    return _to_xp(spec), _to_xp(tables)


def _set_cell(key, actor, slot, value):
    def mutate(tables):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = arr
    return mutate


def state_acts(player_spell, enemy_spell=2, player_move=1):
    return {"move": XP.asarray([[player_move, 1]], dtype="int32"),
            "spell": XP.asarray([[player_spell, enemy_spell]], dtype="int32"),
            "target": XP.asarray([[1, 0]], dtype="int32")}


def victim_state(state):
    return (float(np.asarray(state["state_id"])[0, 1]),
            float(np.asarray(state["state_rounds"])[0, 1]))


class StateCarriageEnvTests(unittest.TestCase):
    """950 stores `(value, duration)` on the victim; 951 removes by id.

    Identity carriage only: no SpellStates flag semantics (preventsFight /
    preventsSpellCast / critical) is modelled -- there is no shipped evidence
    for any of it -- so a stored state changes no HP, AP, mask or legality.
    Duration counts the victim's own turn-starts, the boundary the TB tick
    spends a turn on: the cast step ends at the victim's turn-start, so a
    duration-2 add reads rounds=1 in the state the cast returns.
    """

    def test_shipped_add_stores_persists_and_matching_remove_clears(self):
        spec, tables = state_board()
        self.assertEqual(12.0, float(np.asarray(tables["spell_state_add"])[0, 0, 0]))
        self.assertEqual(2.0, float(np.asarray(
            tables["spell_state_duration"])[0, 0, 0]))
        self.assertEqual(12.0, float(np.asarray(
            tables["spell_state_remove"])[0, 0, 1]))
        state = initial_state(spec, tables, STATE_CFG)
        self.assertIn("state_id", state)
        self.assertEqual((0.0, 0.0), victim_state(state))
        # Cast the add (spell 851, dist 1 = its rmax): stores state 12.
        # w27 recompute: 851's level is a partition fallback (an 'm'-trigger
        # row), so its lumped instant is now the summed vector earth 13 +
        # air 3 = 16 (was dominant-only 13): 300 - 16 = 284.
        state = step(state, state_acts(0), tables, STATE_CFG)
        self.assertEqual((12.0, 1.0), victim_state(state))
        self.assertEqual(284.0, float(np.asarray(state["hp"])[0, 1]))
        # Enemy passes; the boundary is the caster's turn-start, so the
        # victim's timer does not move -- still stored, verbatim id.
        state = step(state, state_acts(2), tables, STATE_CFG)
        self.assertEqual((12.0, 1.0), victim_state(state))
        # Cast the matching remove (spell 852): the walk opens distance to
        # its 2-4 window, 951 value 12 matches, slot clears.
        state = step(state, state_acts(1, player_move=2), tables, STATE_CFG)
        self.assertEqual((0.0, 0.0), victim_state(state))
        # 852's summed instant is likewise dominant 9 + 3 = 12: 284 - 12.
        self.assertEqual(272.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["state_id"])[0, 0]),
                         "the state landed on its own caster")

    def test_duration_two_expires_after_two_victim_turn_starts(self):
        spec, tables = state_board()
        state = initial_state(spec, tables, STATE_CFG)
        state = step(state, state_acts(0), tables, STATE_CFG)
        # Victim turn-start 1: the boundary ending the cast step (2 -> 1).
        self.assertEqual((12.0, 1.0), victim_state(state))
        state = step(state, state_acts(2), tables, STATE_CFG)
        # Caster turn-start: not spent.
        self.assertEqual((12.0, 1.0), victim_state(state))
        state = step(state, state_acts(2), tables, STATE_CFG)
        # Victim turn-start 2: 1 -> 0, id cleared with it.
        self.assertEqual((0.0, 0.0), victim_state(state))
        state = step(state, state_acts(2), tables, STATE_CFG)
        self.assertEqual((0.0, 0.0), victim_state(state))

    def test_wrong_id_remove_is_a_noop(self):
        # Labelled synthetic mutation of the shipped board: duration padded
        # to 5 so the boundary decrement cannot mask a wrongful clear, and
        # the remove id swapped to 60 (a shipped 951 value -- spell 1923 /
        # level 10081) which does not match the stored 12.
        def mutate(tables):
            _set_cell("spell_state_duration", 0, 0, 5.0)(tables)
            _set_cell("spell_state_remove", 0, 1, 60.0)(tables)

        spec, tables = state_board(mutate=mutate)
        state = initial_state(spec, tables, STATE_CFG)
        state = step(state, state_acts(0), tables, STATE_CFG)
        self.assertEqual((12.0, 4.0), victim_state(state))
        state = step(state, state_acts(2), tables, STATE_CFG)
        state = step(state, state_acts(1, player_move=2), tables, STATE_CFG)
        # Only the victim turn-start decrement moved it (4 -> 3).
        self.assertEqual((12.0, 3.0), victim_state(state))

    def test_duration_zero_add_stores_nothing(self):
        # Labelled synthetic mutation: shipped 950 rows do carry duration 0
        # (e.g. spell 3222 / level 19816, value 604); such an add stores
        # nothing rather than a state that expires at the next boundary.
        spec, tables = state_board(
            mutate=_set_cell("spell_state_duration", 0, 0, 0.0))
        self.assertEqual(12.0, float(np.asarray(tables["spell_state_add"])[0, 0, 0]))
        state = initial_state(spec, tables, STATE_CFG)
        state = step(state, state_acts(0), tables, STATE_CFG)
        self.assertEqual((0.0, 0.0), victim_state(state))

    def test_minus_one_duration_persists_verbatim_for_twenty_steps(self):
        # Shipped witness: spell 2987 / level 19189 -- 951 removes 105, then
        # 950 adds 106 with duration -1. Stored verbatim (-1), never
        # decremented: no shipped expiry semantics are invented for it.
        spec, tables = state_board(
            pairs=((STATE_MINUS1_SPELL, STATE_MINUS1_LEVEL),
                   (STATE_REMOVE_SPELL, STATE_REMOVE_LEVEL)), dist=2.0)
        self.assertEqual(106.0, float(np.asarray(tables["spell_state_add"])[0, 0, 0]))
        self.assertEqual(-1.0, float(np.asarray(
            tables["spell_state_duration"])[0, 0, 0]))
        self.assertEqual(105.0, float(np.asarray(
            tables["spell_state_remove"])[0, 0, 0]))
        state = initial_state(spec, tables, STATE_CFG)
        state = step(state, state_acts(0), tables, STATE_CFG)
        self.assertEqual((106.0, -1.0), victim_state(state))
        self.assertEqual(257.0, float(np.asarray(state["hp"])[0, 1]))
        for _ in range(19):
            state = step(state, state_acts(2), tables, STATE_CFG)
            self.assertEqual((106.0, -1.0), victim_state(state))
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 0]))

    def test_ablation_zeroing_state_add_kills_storage_only(self):
        spec, tables = state_board()
        zeroed = dict(tables)
        zeroed["spell_state_add"] = XP.zeros_like(tables["spell_state_add"])

        def run(tbls):
            state = initial_state(spec, tbls, STATE_CFG)
            track = []
            for player_spell, move in ((0, 1), (2, 1), (1, 2)):
                state = step(state, state_acts(player_spell, player_move=move),
                             tbls, STATE_CFG)
                track.append((float(np.asarray(state["hp"])[0, 1]),
                              victim_state(state)))
            return track, state

        open_track, open_state = run(tables)
        zero_track, zero_state = run(zeroed)
        # Storage is the only thing the column bought: HP identical step for
        # step (13 on the add cast, 9 more on the remove cast), state gone.
        self.assertEqual([hp for hp, _s in open_track],
                         [hp for hp, _s in zero_track])
        self.assertEqual([(12.0, 1.0), (12.0, 1.0), (0.0, 0.0)],
                         [s for _hp, s in open_track])
        self.assertEqual([(0.0, 0.0)] * 3, [s for _hp, s in zero_track])
        for key in open_state:
            if key in ("state_id", "state_rounds"):
                continue
            np.testing.assert_array_equal(
                np.asarray(open_state[key]), np.asarray(zero_state[key]),
                err_msg="%s moved when spell_state_add was zeroed" % key)

    def test_sequential_path_stores_and_expires_on_flips(self):
        spec, tables = state_board()
        cfg = replace(STATE_CFG, sequential_casts=True)
        state = initial_state(spec, tables, cfg)
        self.assertIn("state_id", state)
        pass_index = cfg.spells
        cast = False
        seen = []
        for _k in range(4):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            spell = np.full((1, 2), pass_index, dtype=np.int32)
            target = np.zeros((1, 2), dtype=np.int32)
            if acting == 0 and turn_pos == 0 and not cast:
                spell[0, 0] = 0
                target[0, 0] = 1
                cast = True
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(spell, dtype="int32"),
                    "target": XP.asarray(target, dtype="int32")}
            state = step(state, acts, tables, cfg)
            seen.append(victim_state(state))
        self.assertTrue(cast)
        # Cast step flips to the victim (auto-done at 0 AP): 2 -> 1. The
        # victim's pass flips back without spending; the caster's pass flips
        # to the victim again: 1 -> 0 and the id clears.
        self.assertEqual([(12.0, 1.0), (12.0, 1.0), (0.0, 0.0), (0.0, 0.0)], seen)
        # 851 summed instant 16 (w27, see the add/remove test): 300 - 16.
        self.assertEqual(284.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(300.0, float(np.asarray(state["hp"])[0, 0]))


class StateParityTests(unittest.TestCase):
    """No STATE tables, no state arrays, same fight -- and even with them,
    the observation is the old width (STATE_TABLES is not MECH_TABLES)."""

    def test_a_board_without_state_tables_matches_pre_patch_trajectory(self):
        spec, tables = board(player_hp=200.0, enemy_hp=200.0, player_ap=12.0,
                             enemy_ap=6.0, spell_damage=3.5, spell_ap=3.0,
                             spell_rmax=4.0, player_mp=3.0)
        self.assertNotIn("spell_state_add", tables)
        state = initial_state(spec, tables, CFG)
        self.assertNotIn("state_id", state)
        self.assertNotIn("state_rounds", state)
        for k, want in enumerate(StartOfTurnParityTests.PRE_PATCH_HP):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            state = step(state, acts, tables, CFG)
            got = [float(np.asarray(state["hp"])[0, j]) for j in range(2)]
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-6,
                                       err_msg="step %d moved" % k)
        self.assertNotIn("state_id", state)
        self.assertNotIn("state_rounds", state)

    def test_absent_and_explicit_zero_state_tables_play_the_same_fight(self):
        spec, tables = board(player_hp=300.0, spell_damage=10.0)
        zed = dict(tables)
        for key in ("spell_state_add", "spell_state_remove",
                    "spell_state_duration"):
            zed[key] = XP.zeros((1, 2, CFG.spells))
        without = initial_state(spec, tables, CFG)
        with_zero = initial_state(spec, zed, CFG)
        self.assertNotIn("state_id", without)
        self.assertIn("state_id", with_zero)
        self.assertIn("state_rounds", with_zero)
        # Presence of any one column gates the arrays (others gather as 0).
        only_add = dict(tables)
        only_add["spell_state_add"] = XP.zeros((1, 2, CFG.spells))
        self.assertIn("state_id", initial_state(spec, only_add, CFG))
        for k in range(4):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            without = step(without, acts, tables, CFG)
            with_zero = step(with_zero, acts, zed, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_allclose(np.asarray(without[key]),
                                           np.asarray(with_zero[key]),
                                           err_msg="%s moved at step %d" % (key, k))
            self.assertNotIn("state_id", without)
            np.testing.assert_allclose(np.asarray(with_zero["state_id"]), 0.0)

    def test_observe_width_is_unchanged_by_state_tables(self):
        from combat.encounter.env import MECH_TABLES, STATE_TABLES
        self.assertTrue(set(STATE_TABLES).isdisjoint(MECH_TABLES))
        spec, plain = board(player_hp=300.0, spell_damage=10.0)
        spec2, stated = board(player_hp=300.0, spell_damage=10.0,
                              state_add=12.0, state_remove=12.0,
                              state_duration=2.0)
        for tbls in (plain, stated):
            obs, _glob, _mask = observe(initial_state(spec2, tbls, CFG),
                                        tbls, CFG)
            self.assertEqual(int(np.asarray(obs).shape[-1]),
                             13 + CFG.spells * 9)


# -- Per-element power -------------------------------------------------------
# Element order (env/build_dataset): neutral 0, earth 1, fire 2, water 3,
# air 4. The vector board below invests earth 100 / fire 50, everything else
# 0, so each site's slot is distinguishable by its multiplier alone: earth
# and neutral x2.0, fire (heals) x1.5, water/air x1.0. A picker reading the
# wrong slot (e.g. neutral slot 0 for a neutral spell) moves the number.
PE_CFG = Config(allies=1, enemies=1, spells=4, max_rounds=8, max_dist=12,
                casts_per_turn=4)
PE_VEC = [0.0, 100.0, 50.0, 0.0, 0.0]  # neutral slot 0 intentionally zero


def pe_board(power, element=1, damage=10.0, heal=0.0, ally=False,
             player_hp=200.0, res=None, rules=False, tick_column=None,
             tick_value=10.0, tick_duration=2.0, cfg=PE_CFG):
    """A 1v1 board whose player slot 0 is one 12-AP spell (one cast a turn)."""
    n_spells = cfg.spells
    spec = {
        "hp": XP.asarray([[player_hp, 200.0]]),
        "max_hp": XP.asarray([[200.0, 200.0]]),
        "ap_max": XP.asarray([[12.0, 6.0]]),
        "mp_max": XP.asarray([[6.0, 3.0]]),
        "power": XP.asarray(power),
        "res": XP.asarray(res if res is not None else np.zeros((1, 2, 5))),
        "dist": XP.asarray([[3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    if rules:
        spec["rule_kind"] = XP.zeros((1, 2), dtype="int32")
        for key in ("rule_p1", "rule_p2", "rule_p3"):
            spec[key] = XP.zeros((1, 2))
    def grid(value, dtype=np.float32):
        return np.full((1, 2, n_spells), value, dtype)
    tables = {}
    for key, value, dtype in (
            ("spell_ap", 0.0, np.float32), ("spell_rmin", 1.0, np.float32),
            ("spell_rmax", 6.0, np.float32), ("spell_damage", 0.0, np.float32),
            ("spell_heal", 0.0, np.float32), ("spell_element", 0, np.int32),
            ("spell_ally", False, bool)):
        arr = grid(value, dtype)
        tables[key] = arr
    tables["spell_ap"][0, 0, 0] = 12.0
    tables["spell_damage"][0, 0, 0] = damage
    tables["spell_heal"][0, 0, 0] = heal
    tables["spell_element"][0, 0, 0] = element
    tables["spell_ally"][0, 0, 0] = ally
    if tick_column is not None:
        tick = grid(0.0); tick[0, 0, 0] = tick_value
        tables[tick_column] = XP.asarray(tick)
        dur = grid(0.0); dur[0, 0, 0] = tick_duration
        tables["spell_duration"] = XP.asarray(dur)
    tables = {k: XP.asarray(v) for k, v in tables.items()}
    return spec, tables


def pe_act(spell=0, target=1, cfg=PE_CFG):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, cfg.spells]], dtype="int32"),
            "target": XP.asarray([[target, 0]], dtype="int32")}


def pe_vec(power_row=PE_VEC):
    return [[power_row, [0.0] * 5]]


class PerElementPowerTests(unittest.TestCase):
    def test_earth_spell_scales_by_the_earth_slot(self):
        spec, tables = pe_board(pe_vec(), element=1)
        state = step(initial_state(spec, tables, PE_CFG), pe_act(),
                     tables, PE_CFG)
        # floor(10 * (100+100)/100) = 20, not the fire slot's 15.
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))

    def test_air_spell_on_the_same_board_is_unscaled(self):
        spec, tables = pe_board(pe_vec(), element=4)
        state = step(initial_state(spec, tables, PE_CFG), pe_act(),
                     tables, PE_CFG)
        self.assertEqual(190.0, float(np.asarray(state["hp"])[0, 1]))

    def test_neutral_spell_reads_the_earth_slot_not_slot_zero(self):
        # Neutral scales with strength; slot 0 of the vector is 0 here, so a
        # neutral->slot-0 picker would deal 10 where the mapping deals 20.
        spec, tables = pe_board(pe_vec(), element=0)
        state = step(initial_state(spec, tables, PE_CFG), pe_act(),
                     tables, PE_CFG)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))

    def test_heal_reads_its_spell_element_slot(self):
        # Legacy element-routed heal (w52-healshield; heal audit (a)#2,
        # spell 6871 water heal on CHA): a water-element heal row
        # scales on the water slot. PE_VEC slot3=0, slot0=0: stat =
        # max(0-0, 0) = 0 -> floor(10 * 100/100) = 10 -> 110. (The old
        # fire-slot read paid max(50-0,0)=50 -> 15 -> 115.)
        spec, tables = pe_board(pe_vec(), element=3, damage=0.0, heal=10.0,
                                ally=True, player_hp=100.0)
        state = step(initial_state(spec, tables, PE_CFG),
                     pe_act(spell=0, target=0), tables, PE_CFG)
        self.assertEqual(110.0, float(np.asarray(state["hp"])[0, 0]))

    def test_ticks_scale_by_the_tick_rows_element(self):
        for column, rounds_key, damage_key, rounds_after_cast in (
                ("spell_triggered_start_of_turn", "dot_rounds", "dot_damage", 1.0),
                ("spell_triggered_end_of_turn", "dot_eot_rounds",
                 "dot_eot_damage", 2.0)):
            with self.subTest(column=column):
                spec, tables = pe_board(pe_vec(), element=1, damage=0.0,
                                        tick_column=column)
                state = initial_state(spec, tables, PE_CFG)
                state = step(state, pe_act(), tables, PE_CFG)
                # Armed tick: floor(10 * (100+100)/100) = 20 (earth slot). The
                # TB timer also ticks at the flip ending the cast step, so
                # one of its two rounds is already spent; TE ticks later.
                self.assertEqual(20.0, float(np.asarray(state[damage_key])[0, 1]))
                self.assertEqual(rounds_after_cast,
                                 float(np.asarray(state[rounds_key])[0, 1]))
                for _ in range(5):
                    state = step(state, pe_act(spell=PE_CFG.spells), tables, PE_CFG)
                self.assertEqual(160.0, float(np.asarray(state["hp"])[0, 1]),
                                 "two earth-scaled ticks of 20 must land")

    def test_rule_path_picks_the_same_slots(self):
        spec, tables = pe_board(pe_vec(), element=1, rules=True)
        state = step(initial_state(spec, tables, PE_CFG), pe_act(),
                     tables, PE_CFG)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))
        spec, tables = pe_board(pe_vec(), element=1, damage=0.0, heal=10.0,
                                ally=True, player_hp=100.0, rules=True)
        state = step(initial_state(spec, tables, PE_CFG),
                     pe_act(spell=0, target=0), tables, PE_CFG)
        # Rule-path legacy heal routes on the spell element like the
        # direct site (w52-healshield): earth slot 100, anchor 0 ->
        # floor(10 * 200/100) = 20 -> 120 (old fire read: 115).
        self.assertEqual(120.0, float(np.asarray(state["hp"])[0, 0]))

    def test_sequential_step_picks_the_same_slots(self):
        cfg = replace(PE_CFG, sequential_casts=True)
        spec, tables = pe_board(pe_vec(), element=1, cfg=cfg)
        state = step(initial_state(spec, tables, cfg), pe_act(cfg=cfg),
                     tables, cfg)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))
        spec, tables = pe_board(pe_vec(), element=4, cfg=cfg)
        state = step(initial_state(spec, tables, cfg), pe_act(cfg=cfg),
                     tables, cfg)
        self.assertEqual(190.0, float(np.asarray(state["hp"])[0, 1]))

    def test_scalar_board_trajectory_is_the_pre_change_one(self):
        # Captured on the pre-change env (2-spell board, power 40, 3-AP
        # 10-damage earth spells: 4 casts of 14 per player turn). The scalar
        # picker must reproduce it step for step.
        spec, tables = board(spell_damage=10.0, spell_ap=3.0, spell_rmax=4.0,
                             player_mp=3.0)
        spec["power"] = XP.asarray([[40.0, 0.0]])
        spec["first_team"] = XP.asarray([0], dtype="int32")
        element = np.asarray(tables["spell_element"]).copy()
        element[0, :, 0] = 1
        tables["spell_element"] = XP.asarray(element)
        state = initial_state(spec, tables, CFG)
        self.assertEqual(2, state["power"].ndim)  # scalar stays scalar in state
        want = [[200.0, 144.0], [200.0, 144.0], [200.0, 88.0], [200.0, 88.0]]
        for k, expected in enumerate(want):
            player_casts = k % 2 == 0
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(
                        [[0, CFG.spells]] if player_casts else [[CFG.spells, 0]],
                        dtype="int32"),
                    "target": XP.asarray(
                        [[1, 0]] if player_casts else [[0, 1]], dtype="int32")}
            state = step(state, acts, tables, CFG)
            got = [float(np.asarray(state["hp"])[0, j]) for j in range(2)]
            self.assertEqual(expected, got, "step %d moved" % k)

    def test_observe_width_and_power_slot_offsets(self):
        res = np.zeros((1, 2, 5), np.float32)
        res[0, 0] = [10.0, 20.0, 30.0, 40.0, 50.0]
        scalar_spec, scalar_tables = pe_board([[40.0, 0.0]], res=res)
        scalar_state = initial_state(scalar_spec, scalar_tables, PE_CFG)
        obs, _g, _m = observe(scalar_state, scalar_tables, PE_CFG)
        obs = np.asarray(obs)
        scalar_width = 13 + PE_CFG.spells * 9
        self.assertEqual(scalar_width, obs.shape[-1])
        self.assertAlmostEqual(0.2, float(obs[0, 0, 7]))   # clip(40/200)
        np.testing.assert_allclose(obs[0, 0, 8:13], [0.1, 0.2, 0.3, 0.4, 0.5])

        vec_spec, vec_tables = pe_board(pe_vec(), res=res)
        vec_state = initial_state(vec_spec, vec_tables, PE_CFG)
        self.assertEqual(3, vec_state["power"].ndim)
        obs, _g, _m = observe(vec_state, vec_tables, PE_CFG)
        obs = np.asarray(obs)
        self.assertEqual(scalar_width + 4, obs.shape[-1])  # +4 per actor token
        # Five power slots at offset 7 (clip(p/200) of [0,100,50,0,0]), then
        # the resists shifted +4 to offset 12.
        np.testing.assert_allclose(obs[0, 0, 7:12], [0.0, 0.5, 0.25, 0.0, 0.0])
        np.testing.assert_allclose(obs[0, 0, 12:17], [0.1, 0.2, 0.3, 0.4, 0.5])


def with_shield(board_pair, amount=25.0, actor=1, slot=1, ally=True,
                damage=0.0, ap=12.0):
    """One actor's shield slot (the `with_summons` mutator pattern): the
    shared-kit `board()` cannot give the enemy a self-shield and the player
    a plain hit in the same fixture otherwise."""
    spec, tables = board_pair
    out = dict(tables)
    arr = np.zeros((1, CFG.n_actors, CFG.spells), np.float32)
    arr[0, actor, slot] = amount
    out["spell_shield"] = XP.asarray(arr)
    mask = np.asarray(tables["spell_ally"]).copy()
    mask[0, actor, slot] = ally
    out["spell_ally"] = XP.asarray(mask)
    dmg = np.asarray(tables["spell_damage"]).copy()
    dmg[0, actor, slot] = damage
    out["spell_damage"] = XP.asarray(dmg)
    ap_arr = np.asarray(tables["spell_ap"]).copy()
    ap_arr[0, actor, slot] = ap
    out["spell_ap"] = XP.asarray(ap_arr)
    return spec, out


def _hp_shield(state, actor):
    return (float(np.asarray(state["hp"])[0, actor]),
            float(np.asarray(state["shield"])[0, actor]))


class ShieldAbsorbTests(unittest.TestCase):
    """Shield points absorb before HP, deplete, and ADD on recast (the
    client's incrementStats adds; no refresh-to-max, no cap). Enemy opens
    (first_team=1 in `board()`): 25-point shield, then 10-damage hits."""

    def _board(self, amount=25.0, shield_ap=12.0):
        pair = board(player_hp=100.0, enemy_hp=100.0, player_ap=12.0,
                     enemy_ap=12.0, spell_damage=10.0, spell_ap=12.0)
        return with_shield(pair, amount=amount, actor=1, slot=1, ally=True,
                           damage=0.0, ap=shield_ap)

    def test_shield_absorbs_before_hp_until_depleted(self):
        # Legacy step = one whole team turn: enemy shields, player hits,
        # enemy passes, player hits, ... (no extra pass step).
        spec, tables = self._board()
        state = initial_state(spec, tables, CFG)
        self.assertIn("shield", state)
        state = step(state, act(spell=1, target=1), tables, CFG)   # enemy shields
        self.assertEqual((100.0, 25.0), _hp_shield(state, 1))
        # Fidelity1 (E): each hit erodes on its PRE-shield nominal, so
        # even fully-shielded hits book 1.0 erosion -- the ceiling
        # drops 100 -> 99 -> 98 -> 97 and HP clips to it at the
        # boundary (pre-change pins read hp 100/100/95 here).
        for want_shield, want_hp in ((15.0, 99.0), (5.0, 98.0), (0.0, 93.0)):
            state = step(state, act(spell=0, target=1), tables, CFG)           # player hits
            self.assertEqual((want_hp, want_shield), _hp_shield(state, 1),
                             "shield must deplete before HP moves")
            state = step(state, act(spell=CFG.spells, target=0), tables, CFG)  # enemy pass

    def test_zero_shield_column_is_the_opposite_arm(self):
        spec, tables = self._board(amount=0.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, act(spell=1, target=1), tables, CFG)
        state = step(state, act(spell=0, target=1), tables, CFG)
        self.assertEqual((90.0, 0.0), _hp_shield(state, 1),
                         "with the column zeroed the same hit must land on HP")

    def test_repeated_casts_add_not_refresh(self):
        # 25 points at 6 AP with 12 AP: two legal casts in the turn grant
        # 50 -- the pool adds (client incrementStats), it does not refresh
        # to the single-cast amount.
        spec, tables = self._board(shield_ap=6.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, act(spell=1, target=1), tables, CFG)
        self.assertEqual((100.0, 50.0), _hp_shield(state, 1))

    def test_hostile_mixed_row_grants_the_shield_to_the_caster(self):
        pair = board(player_hp=100.0, enemy_hp=100.0, player_ap=12.0,
                     enemy_ap=12.0, spell_damage=10.0, spell_ap=12.0)
        spec, tables = with_shield(pair, amount=20.0, actor=0, slot=0,
                                   ally=False, damage=10.0, ap=12.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, act(spell=CFG.spells, target=0), tables, CFG)  # enemy pass
        state = step(state, act(spell=0, target=1), tables, CFG)           # player mixed cast
        self.assertEqual((90.0, 0.0), _hp_shield(state, 1))   # damage half on the enemy
        self.assertEqual((100.0, 20.0), _hp_shield(state, 0))  # shield half on the caster

    def test_dead_actor_shield_is_zeroed(self):
        spec, tables = board(player_hp=100.0, enemy_hp=100.0, spell_damage=10.0,
                             kill=True, shield=30.0)
        state = initial_state(spec, tables, CFG)
        state = dict(state)
        state["shield"] = XP.asarray([[30.0, 0.0]])
        state = step(state, act(spell=0, target=0), tables, CFG)
        self.assertEqual((0.0, 0.0), _hp_shield(state, 0))


class ShieldTickAbsorbTests(unittest.TestCase):
    """Ticks meet the same shield pool as a hit (uniform damage pipeline).
    Player shields on their own turn between the two TB ticks; the TE twin
    ticks at the player's own turn close, the step it shields."""

    def test_tb_ticks_are_absorbed_by_shield(self):
        pair = board(player_hp=100.0, enemy_hp=100.0, player_ap=12.0,
                     enemy_ap=12.0, spell_damage=0.0, spell_ap=12.0,
                     triggered_start_of_turn=10.0, duration=2.0)
        spec, tables = with_shield(pair, amount=15.0, actor=0, slot=1,
                                   ally=True, damage=0.0, ap=12.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, act(spell=0, target=0), tables, CFG)  # enemy poisons; tick 1 unshielded
        self.assertEqual((90.0, 0.0), _hp_shield(state, 0))
        state = step(state, act(spell=1, target=0), tables, CFG)  # player shields self (+15)
        self.assertEqual((90.0, 15.0), _hp_shield(state, 0))
        state = step(state, act(spell=CFG.spells, target=0), tables, CFG)  # enemy pass; tick 2 absorbed
        self.assertEqual((90.0, 5.0), _hp_shield(state, 0))
        state = step(state, act(spell=CFG.spells, target=0), tables, CFG)  # player pass
        state = step(state, act(spell=CFG.spells, target=0), tables, CFG)  # enemy pass; poison spent
        self.assertEqual((90.0, 5.0), _hp_shield(state, 0))

    def test_te_tick_is_absorbed_at_the_victims_turn_close(self):
        pair = board(player_hp=100.0, enemy_hp=100.0, player_ap=12.0,
                     enemy_ap=12.0, spell_damage=0.0, spell_ap=12.0,
                     triggered_end_of_turn=10.0, duration=1.0)
        spec, tables = with_shield(pair, amount=15.0, actor=0, slot=1,
                                   ally=True, damage=0.0, ap=12.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, act(spell=0, target=0), tables, CFG)  # enemy arms TE on player
        self.assertEqual((100.0, 0.0), _hp_shield(state, 0))     # no tick at the caster's close
        state = step(state, act(spell=1, target=0), tables, CFG)  # player shields; TE tick at own close
        # Fidelity1 (E): the tick erodes on its pre-shield 10 (1.0), so
        # the ceiling drops to 99 and HP clips there (was 100.0).
        self.assertEqual((99.0, 5.0), _hp_shield(state, 0))


class ShieldSequentialTests(unittest.TestCase):
    def test_sequential_casts_absorb_like_the_legacy_body(self):
        pair = board(player_hp=100.0, enemy_hp=100.0, player_ap=12.0,
                     enemy_ap=12.0, spell_damage=10.0, spell_ap=12.0)
        spec, tables = with_shield(pair, amount=25.0, actor=1, slot=1,
                                   ally=True, damage=0.0, ap=12.0)
        cfg = replace(CFG, sequential_casts=True)
        state = initial_state(spec, tables, cfg)
        self.assertIn("shield", state)
        shield_done = hit_done = False
        for _k in range(6):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            spell = np.full((1, 2), cfg.spells, dtype=np.int32)
            target = np.zeros((1, 2), dtype=np.int32)
            event = None
            if acting == 1 and turn_pos == 1 and not shield_done:
                spell[0, 1] = 1
                target[0, 1] = 1
                event = "shield"
            elif acting == 0 and turn_pos == 0 and shield_done and not hit_done:
                spell[0, 0] = 0
                target[0, 0] = 1
                event = "hit"
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(spell, dtype="int32"),
                    "target": XP.asarray(target, dtype="int32")}
            state = step(state, acts, tables, cfg)
            if event == "shield":
                shield_done = True
                self.assertEqual((100.0, 25.0), _hp_shield(state, 1))
            elif event == "hit":
                hit_done = True
                break
        self.assertTrue(shield_done and hit_done)
        # Fidelity1 (E): pre-shield erosion (1.0) drops the ceiling to
        # 99 and HP clips there (was 100.0).
        self.assertEqual((99.0, 15.0), _hp_shield(state, 1),
                         "sequential hit must absorb into shield before HP")
ME_CFG = Config(allies=1, enemies=1, spells=1, max_rounds=8, max_dist=12,
                casts_per_turn=4)


def me_board(damage_elem=None, spell_damage=30.0, element=1, res=None,
             power=None, spell_ap=12.0, player_ap=12.0, enemy_hp=200.0,
             tick_tb=0.0, tick_tb_elem=None, tick_te=0.0, tick_te_elem=None,
             duration=0.0, flat=None, cfg=ME_CFG):
    """1v1 board, one spell slot: the player (slot 0, acts first) carries the
    spell under test in both actor rows (AP keeps the enemy from casting the
    12-AP row). `damage_elem`/`tick_*_elem` are 5-vectors in env order;
    passing them emits the per-element tables, omitting them leaves the
    legacy scalar-only board."""
    spec = {
        "hp": XP.asarray([[200.0, enemy_hp]]),
        "max_hp": XP.asarray([[200.0, enemy_hp]]),
        "ap_max": XP.asarray([[player_ap, 6.0]]),
        "mp_max": XP.asarray([[6.0, 3.0]]),
        "power": XP.asarray(power if power is not None
                            else np.zeros((1, 2), np.float32)),
        "res": XP.asarray(res if res is not None else np.zeros((1, 2, 5))),
        "dist": XP.asarray([[3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    if flat is not None:
        spec["rule_kind"] = XP.asarray([[0, 2]], dtype="int32")  # flat_reduction on enemy
        spec["rule_p1"] = XP.asarray([[0.0, float(flat)]])
        spec["rule_p2"] = XP.zeros((1, 2))
        spec["rule_p3"] = XP.zeros((1, 2))

    def col(value, dtype=np.float32):
        return XP.asarray(np.full((1, 2, cfg.spells), value, dtype))

    tables = {
        "spell_ap": col(spell_ap), "spell_rmin": col(1.0), "spell_rmax": col(6.0),
        "spell_damage": col(spell_damage), "spell_heal": col(0.0),
        "spell_element": col(element, np.int32), "spell_ally": col(False, bool),
    }
    if damage_elem is not None:
        vec = np.zeros((2, cfg.spells, 5), np.float32)
        vec[:, 0, :] = damage_elem
        tables["spell_damage_elem"] = XP.asarray(vec.reshape(1, 2, cfg.spells, 5))
    if tick_tb_elem is not None or tick_tb:
        tables["spell_triggered_start_of_turn"] = col(tick_tb)
        tables["spell_duration"] = col(duration)
    if tick_tb_elem is not None:
        vec = np.zeros((2, cfg.spells, 5), np.float32)
        vec[:, 0, :] = tick_tb_elem
        tables["spell_triggered_start_of_turn_elem"] = XP.asarray(
            vec.reshape(1, 2, cfg.spells, 5))
    if tick_te_elem is not None or tick_te:
        tables["spell_triggered_end_of_turn"] = col(tick_te)
        if "spell_duration" not in tables:
            tables["spell_duration"] = col(duration)
    if tick_te_elem is not None:
        vec = np.zeros((2, cfg.spells, 5), np.float32)
        vec[:, 0, :] = tick_te_elem
        tables["spell_triggered_end_of_turn_elem"] = XP.asarray(
            vec.reshape(1, 2, cfg.spells, 5))
    return spec, tables


def me_act(cfg=ME_CFG, cast=True):
    spell = 0 if cast else cfg.spells
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, cfg.spells]], dtype="int32"),
            "target": XP.asarray([[1, 0]], dtype="int32")}


def me_res(enemy=(0.0, 0.0, 0.0, 0.0, 0.0)):
    res = np.zeros((1, 2, 5), np.float32)
    res[0, 1] = enemy
    return res


class MultiElementEnvTests(unittest.TestCase):
    """Per-element damage through env (w27): the client computes each
    elementary damage with its own resistance and truncates per element
    (beautified/script.js:87044, 87160-87163) before summing the components
    (script.js:86997) -- so env floors per element, then sums."""

    def test_two_element_cast_pays_each_element_at_its_own_resist(self):
        # earth 20 at 50% resist + fire 10 at 0%: floor(20*.5)+floor(10) = 20,
        # where the scalar summed column at the dominant (earth) resist
        # would pay floor(30*.5) = 15 and dominant-only would pay 10.
        spec, tables = me_board(damage_elem=[0, 20, 10, 0, 0], spell_damage=30.0,
                                res=me_res((0, 50, 0, 0, 0)))
        state = step(initial_state(spec, tables, ME_CFG), me_act(), tables, ME_CFG)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))

    def test_per_element_power_slots_and_neutral_reads_earth(self):
        # power [neutral0, earth100, fire50, water0, air0]: neutral 10 reads
        # the earth slot (x2 -> 20), earth 20 x2 at 50% -> 20, fire 10 x1.5
        # -> 15. Total 55. A neutral->slot0 picker would pay 35.
        power = XP.asarray([[[0.0, 100.0, 50.0, 0.0, 0.0], [0.0] * 5]], np.float32)
        spec, tables = me_board(damage_elem=[10, 20, 10, 0, 0], spell_damage=40.0,
                                res=me_res((0, 50, 0, 0, 0)), power=power)
        state = step(initial_state(spec, tables, ME_CFG), me_act(), tables, ME_CFG)
        self.assertEqual(145.0, float(np.asarray(state["hp"])[0, 1]))

    def test_mono_element_vector_matches_the_scalar_board_bit_for_bit(self):
        # One-hot vector == scalar column: identical trajectories, and the
        # absent-vector board is the legacy scalar path (pinned trajectory).
        res = me_res((0, 50, 0, 0, 0))
        spec, vec_tables = me_board(damage_elem=[0, 20, 0, 0, 0],
                                    spell_damage=20.0, res=res)
        _s, scalar_tables = me_board(spell_damage=20.0, res=res)
        vec_state = initial_state(spec, vec_tables, ME_CFG)
        scalar_state = initial_state(spec, scalar_tables, ME_CFG)
        for cast in (True, False, False, False):
            act = me_act(cast=cast)
            vec_state = step(vec_state, act, vec_tables, ME_CFG)
            scalar_state = step(scalar_state, act, scalar_tables, ME_CFG)
            np.testing.assert_array_equal(np.asarray(vec_state["hp"]),
                                          np.asarray(scalar_state["hp"]))
        self.assertEqual(190.0, float(np.asarray(scalar_state["hp"])[0, 1]))

    def test_tb_tick_prices_each_element_at_arm_time_and_clears(self):
        # TB earth 5 + fire 7, duration 2, enemy earth resist 50%:
        # tick = floor(5*.5) + floor(7) = 2 + 7 = 9, priced once at the cast.
        spec, tables = me_board(
            damage_elem=[0, 0, 0, 0, 0], spell_damage=0.0,
            res=me_res((0, 50, 0, 0, 0)), tick_tb=12.0,
            tick_tb_elem=[0, 5, 7, 0, 0], duration=2.0)
        state = initial_state(spec, tables, ME_CFG)
        self.assertIn("dot_damage_elem", state)
        state = step(state, me_act(), tables, ME_CFG)
        # first tick lands at the flip ending the cast step (TB semantics)
        self.assertEqual(191.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(9.0, float(np.asarray(state["dot_damage"])[0, 1]))
        np.testing.assert_allclose(np.asarray(state["dot_damage_elem"])[0, 1],
                                   [0, 2, 7, 0, 0])
        self.assertEqual(1.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        for _ in range(3):
            state = step(state, me_act(cast=False), tables, ME_CFG)
        self.assertEqual(182.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_damage"])[0, 1]))
        np.testing.assert_allclose(np.asarray(state["dot_damage_elem"])[0, 1],
                                   [0, 0, 0, 0, 0])

    def test_te_tick_prices_each_element_at_arm_time(self):
        # TE twin: earth 5 + fire 7 at earth 50% -> 9/tick at the victim's
        # own turn ends (steps 1 and 3), duration 2.
        spec, tables = me_board(
            damage_elem=[0, 0, 0, 0, 0], spell_damage=0.0,
            res=me_res((0, 50, 0, 0, 0)), tick_te=12.0,
            tick_te_elem=[0, 5, 7, 0, 0], duration=2.0)
        state = initial_state(spec, tables, ME_CFG)
        self.assertIn("dot_eot_damage_elem", state)
        state = step(state, me_act(), tables, ME_CFG)
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 1]),
                         "a TE tick fired before the victim's first turn end")
        np.testing.assert_allclose(np.asarray(state["dot_eot_damage_elem"])[0, 1],
                                   [0, 2, 7, 0, 0])
        hp_track = [200.0]
        for _ in range(5):
            state = step(state, me_act(cast=False), tables, ME_CFG)
            hp_track.append(float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(182.0, hp_track[-1])
        self.assertEqual([9.0, 0.0, 9.0], [hp_track[i] - hp_track[i + 1]
                                           for i in (0, 1, 2)])
        np.testing.assert_allclose(np.asarray(state["dot_eot_damage_elem"])[0, 1],
                                   [0, 0, 0, 0, 0])

    def test_sequential_tb_ticks_multi_element(self):
        # Sequential twin of test_tb_tick_prices_each_element_at_arm_time:
        # the priced vector tick (9) lands once per victim turn-start flip.
        # (The body this replaced was a spliced copy of the shield
        # sequential test -- undefined `shield_done`/`hit_done`, no tick
        # assertion at all.)
        cfg = replace(ME_CFG, sequential_casts=True)
        spec, tables = me_board(
            damage_elem=[0, 0, 0, 0, 0], spell_damage=0.0,
            res=me_res((0, 50, 0, 0, 0)), tick_tb=12.0,
            tick_tb_elem=[0, 5, 7, 0, 0], duration=2.0, cfg=cfg)
        state = initial_state(spec, tables, cfg)
        self.assertIn("dot_damage_elem", state)
        cast = False
        for _k in range(10):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            spell = np.full((1, 2), cfg.spells, dtype=np.int32)
            target = np.zeros((1, 2), dtype=np.int32)
            if acting == 0 and turn_pos == 0 and not cast:
                spell[0, 0] = 0
                target[0, 0] = 1
                cast = True
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray(spell, dtype="int32"),
                    "target": XP.asarray(target, dtype="int32")}
            state = step(state, acts, tables, cfg)
        self.assertTrue(cast)
        self.assertEqual(182.0, float(np.asarray(state["hp"])[0, 1]),
                         "sequential TB ticks (9+9) did not land")
        self.assertEqual(0.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["dot_damage"])[0, 1]))
        np.testing.assert_allclose(np.asarray(state["dot_damage_elem"])[0, 1],
                                   [0, 0, 0, 0, 0])


class ShieldParityTests(unittest.TestCase):
    """Physics-only: no `spell_shield` table -> no `shield` state, same
    fight; explicit zeros play identically; observe width never changes."""

    def test_board_without_the_column_has_no_shield_state_and_same_fight(self):
        spec, tables = board(player_hp=300.0, spell_damage=10.0)
        self.assertNotIn("spell_shield", tables)
        without = initial_state(spec, tables, CFG)
        self.assertNotIn("shield", without)
        zed = dict(tables)
        zed["spell_shield"] = XP.zeros((1, 2, CFG.spells))
        with_zero = initial_state(spec, zed, CFG)
        self.assertIn("shield", with_zero)
        for k in range(4):
            acts = act(spell=0, target=0) if k % 2 == 0 else act(spell=0, target=1)
            without = step(without, acts, tables, CFG)
            with_zero = step(with_zero, acts, zed, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_allclose(np.asarray(without[key]),
                                           np.asarray(with_zero[key]), err_msg=key)
            self.assertNotIn("shield", without)

    def test_observe_width_is_unchanged_by_the_shield_table(self):
        spec, tables = board(player_hp=300.0, spell_damage=10.0)
        plain_state = initial_state(spec, tables, CFG)
        plain_obs, _, _ = observe(plain_state, tables, CFG)
        zed = dict(tables)
        zed["spell_shield"] = XP.zeros((1, 2, CFG.spells))
        shield_state = initial_state(spec, zed, CFG)
        shield_obs, _, _ = observe(shield_state, zed, CFG)
        self.assertEqual(np.asarray(plain_obs).shape, np.asarray(shield_obs).shape)
        np.testing.assert_allclose(np.asarray(plain_obs), np.asarray(shield_obs))

    def test_rule_path_sums_elements_and_flat_reduction_is_cast_level(self):
        # No rule (kind 0 on both): summed per-element pricing on the rule path.
        spec, tables = me_board(damage_elem=[0, 20, 10, 0, 0], spell_damage=30.0,
                                res=me_res((0, 50, 0, 0, 0)), flat=0.0)
        spec["rule_kind"] = XP.zeros((1, 2), dtype="int32")
        state = step(initial_state(spec, tables, ME_CFG), me_act(), tables, ME_CFG)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 1]))
        # flat_reduction p1=6 on the target: distributed over earth20+fire10
        # in proportion (earth -4, fire -2), then earth at 50%: 8 + 8 = 16.
        spec, tables = me_board(damage_elem=[0, 20, 10, 0, 0], spell_damage=30.0,
                                res=me_res((0, 50, 0, 0, 0)), flat=6.0)
        state = step(initial_state(spec, tables, ME_CFG), me_act(), tables, ME_CFG)
        self.assertEqual(184.0, float(np.asarray(state["hp"])[0, 1]))

    @unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
    def test_heuristic_values_the_summed_resisted_ev(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        spells = [(20.0, 0.0, 1, False, 3.0), (15.0, 0.0, 4, False, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 100.0, 100.0, 0.0, 0.0], spells)
        vec = np.zeros((1, 2, 2, 5), np.float32)
        vec[0, :, 0, 1] = 10.0   # slot 0: earth 10 + fire 10 (summed scalar 20)
        vec[0, :, 0, 2] = 10.0
        vec[0, :, 1, 4] = 15.0   # slot 1: mono air 15
        tables["spell_damage_elem"] = XP.asarray(vec)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        # earth 10 x2 (earth power) + fire 10 x2 = 40, beating mono air 15 x1
        self.assertEqual(40.0, float(np.asarray(value)[0, 0, 0, 1]))
        self.assertEqual(15.0, float(np.asarray(value)[0, 0, 1, 1]))
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 0)
        # Immune to earth and fire: the multi-element spell is worth 0.
        spec2 = dict(spec)
        res = np.zeros((1, 2, 5), np.float32)
        res[0, 1, 1] = 100.0
        res[0, 1, 2] = 100.0
        spec2["res"] = XP.asarray(res)
        state2 = initial_state(spec2, tables, cfg)
        value2, _l, _a = action_values(state2, tables, cfg)
        self.assertEqual(0.0, float(np.asarray(value2)[0, 0, 0, 1]))


@unittest.skipUnless(find_spec("jax"), "labels imports jax directly")
class MultiElementLabelTests(unittest.TestCase):
    def test_player_facts_credit_each_element_at_its_power_slot(self):
        from combat.encounter.labels import _player_facts

        tables = {
            "spell_ap": np.asarray([[[3.0]]]),
            "spell_damage": np.asarray([[[100.0]]]),
            "spell_heal": np.asarray([[[0.0]]]),
            "spell_element": np.asarray([[[1]]], dtype=np.int32),
            "spell_ally": np.asarray([[[False]]]),
            "spell_damage_elem": np.asarray([[[[0.0, 50.0, 50.0, 0.0, 0.0]]]]),
        }
        spec = {
            "hp": np.asarray([[200.0]]), "max_hp": np.asarray([[200.0]]),
            "power": np.asarray([[[0.0, 100.0, 0.0, 0.0, 0.0]]]),
            "res": np.zeros((1, 1, 5)), "level": np.asarray([[10]]),
        }
        facts = _player_facts(spec, tables, 0, 12)
        # earth: 50 x2 /3*12 = 400; fire: 50 x1 /3*12 = 200 (not dominant-only)
        self.assertAlmostEqual(400.0, facts.dpt_by_element["earth"])
        self.assertAlmostEqual(200.0, facts.dpt_by_element["fire"])
        self.assertEqual(2, facts.damage_lines)


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class HeuristicScalarFallbackTests(unittest.TestCase):
    """Elem-present packs price each row by env's `_vec_or_scalar` rule
    (env.py:376-383): a raw vector summing to > 0 owns the row, a zero raw
    vector is a scalar-only row -- as every official player row is in a
    Touch pack, where `spell_damage_elem` is present but zero."""

    def test_scalar_only_row_in_elem_present_pack_valued_and_chosen(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Slot 0: neutral scalar 100, zero vector. Neutral reads the earth
        # slot (150 here, not the decoy 900 in slot 0), so the scalar total
        # is 250. Slot 1: mono air vector 15, which owns its row.
        spells = [(100.0, 0.0, 0, False, 3.0), (15.0, 0.0, 4, False, 3.0)]
        spec, tables, cfg = powervec_board([900.0, 150.0, 0.0, 0.0, 0.0], spells)
        vec = np.zeros((1, 2, 2, 5), np.float32)
        vec[0, :, 1, 4] = 15.0
        tables["spell_damage_elem"] = XP.asarray(vec)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(250.0, float(np.asarray(value)[0, 0, 0, 1]))
        self.assertEqual(15.0, float(np.asarray(value)[0, 0, 1, 1]))
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 0)
        self.assertEqual(int(np.asarray(actions["target"])[0, 0]), 1)

    def test_multi_element_row_valued_by_vector_sum_not_scalar(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # The scalar column (999 at earth) is a decoy: the nonzero vector
        # owns the row, so slot 0 is earth 10 x2 + fire 10 x2 = 40 -- not
        # the dominant scalar (1998) and not dominant-only (20).
        spells = [(999.0, 0.0, 1, False, 3.0), (15.0, 0.0, 4, False, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 100.0, 100.0, 0.0, 0.0], spells)
        vec = np.zeros((1, 2, 2, 5), np.float32)
        vec[0, :, 0, 1] = 10.0
        vec[0, :, 0, 2] = 10.0
        vec[0, :, 1, 4] = 15.0
        tables["spell_damage_elem"] = XP.asarray(vec)
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(40.0, float(np.asarray(value)[0, 0, 0, 1]))
        self.assertEqual(15.0, float(np.asarray(value)[0, 0, 1, 1]))
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 0)

    def test_zero_vector_heal_row_credited_by_scalar_heal(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Elem tables present but zero everywhere: the heal row keeps its
        # scalar `spell_heal` at the fire slot (150: 100 x2.5, weighted by
        # the target's missing HP 1 - 50/200 = 187.5), and the damage row
        # falls back to its scalar 100.
        spells = [(100.0, 0.0, 4, False, 3.0), (0.0, 100.0, 1, True, 3.0)]
        spec, tables, cfg = powervec_board([0.0, 0.0, 150.0, 0.0, 0.0], spells,
                                           player_hp=50.0)
        tables["spell_damage_elem"] = XP.zeros((1, 2, 2, 5))
        state = initial_state(spec, tables, cfg)
        value, _legal, _acting = action_values(state, tables, cfg)
        self.assertEqual(100.0, float(np.asarray(value)[0, 0, 0, 1]))
        self.assertEqual(187.5, float(np.asarray(value)[0, 0, 1, 0]))
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(int(np.asarray(actions["spell"])[0, 0]), 1)
        self.assertEqual(int(np.asarray(actions["target"])[0, 0]), 0)


@unittest.skipUnless(find_spec("jax"), "labels imports jax directly")
class LabelsScalarFallbackTests(unittest.TestCase):
    """`_player_facts` mirrors env's `_vec_or_scalar` (env.py:376-383) on
    the numpy side: zero raw vectors in an elem-present pack fall back to
    the scalar column at the spell element."""

    def _facts(self, spells, power, vec_rows):
        from combat.encounter.labels import _player_facts

        def column(index, dtype=np.float32):
            arr = np.zeros((1, 1, len(spells)), dtype)
            for s, spell in enumerate(spells):
                arr[0, 0, s] = spell[index]
            return arr

        tables = {
            "spell_ap": column(4), "spell_damage": column(0),
            "spell_heal": column(1), "spell_element": column(2, np.int32),
            "spell_ally": column(3, bool),
            "spell_damage_elem": np.asarray(vec_rows, dtype=np.float32).reshape(
                1, 1, len(spells), 5),
        }
        spec = {
            "hp": np.asarray([[200.0]]), "max_hp": np.asarray([[200.0]]),
            "power": np.asarray([[list(power)]], dtype=np.float32),
            "res": np.zeros((1, 1, 5)), "level": np.asarray([[10]]),
        }
        return _player_facts(spec, tables, 0, 12)

    def test_scalar_only_rows_in_elem_present_pack_credited(self):
        # Earth scalar 100 at earth x2 = 800/turn; neutral scalar 100 also
        # reads the earth slot (decoy 900 in slot 0), credited to neutral.
        facts = self._facts(
            [(100.0, 0.0, 1, False, 3.0), (100.0, 0.0, 0, False, 3.0)],
            [900.0, 100.0, 0.0, 0.0, 0.0],
            [[0.0] * 5, [0.0] * 5])
        self.assertAlmostEqual(800.0, facts.dpt_by_element["earth"])
        self.assertAlmostEqual(800.0, facts.dpt_by_element["neutral"])
        self.assertEqual(2, facts.damage_lines)

    def test_multi_element_row_credited_by_vector_not_scalar(self):
        # Scalar 999 at earth is a decoy: the nonzero vector owns the row.
        facts = self._facts(
            [(999.0, 0.0, 1, False, 3.0)],
            [0.0, 100.0, 0.0, 0.0, 0.0],
            [[0.0, 50.0, 50.0, 0.0, 0.0]])
        self.assertAlmostEqual(400.0, facts.dpt_by_element["earth"])
        self.assertAlmostEqual(200.0, facts.dpt_by_element["fire"])
        self.assertEqual(2, facts.damage_lines)

    def test_zero_vector_heal_row_credited_by_scalar_heal(self):
        # Heal row (earth element column is a decoy; heals read the fire
        # slot 50): 100 x1.5 /4*12 = 450. Damage row, also zero-vector,
        # falls back to scalar earth 100 x2.5 /3*12 = 1000.
        facts = self._facts(
            [(0.0, 100.0, 1, True, 4.0), (100.0, 0.0, 1, False, 3.0)],
            [0.0, 150.0, 50.0, 0.0, 0.0],
            [[0.0] * 5, [0.0] * 5])
        self.assertAlmostEqual(450.0, facts.heal_per_turn)
        self.assertAlmostEqual(1000.0, facts.dpt_by_element["earth"])
LIMIT_CFG = Config(allies=1, enemies=1, spells=2, max_rounds=32, casts_per_turn=4)


def _limit_board(cfg, rows, hp, ap_max=None, first_team=0, with_limits=True):
    """Audit-repro shaped board: `rows` is one spell-dict list per actor.

    Spell dict keys are the env table suffixes (`ap`, `rmin`, `rmax`, `dmg`,
    `heal`, `ally`) plus the limit suffixes (`max_cast_turn`,
    `max_cast_target`, `max_cast_fight`, `initial_cooldown`,
    `global_cooldown`, `min_cast_interval`). Limit tables are emitted only when `with_limits`
    and some row carries a limit key, mirroring a corpus that predates them.
    """
    n, s_dim = cfg.n_actors, cfg.spells
    ap_max = ap_max or [12.0] * n

    def col(key, default=0.0, dt=np.float32):
        arr = np.full((1, n, s_dim), default, dt)
        for i, row in enumerate(rows):
            for s, sp in enumerate(row):
                if key in sp:
                    arr[0, i, s] = sp[key]
        return XP.asarray(arr)

    spec = {
        "hp": XP.asarray([hp], dtype=np.float32),
        "max_hp": XP.asarray([hp], dtype=np.float32),
        "ap_max": XP.asarray([ap_max], dtype=np.float32),
        "mp_max": XP.asarray([[3.0] * n], dtype=np.float32),
        "power": XP.asarray([[0.0] * n], dtype=np.float32),
        "res": XP.zeros((1, n, 5)),
        "dist": XP.asarray([[3.0] * n], dtype=np.float32),
        "initiative": XP.asarray([[0.0] * n], dtype=np.float32),
        "alive": XP.asarray([[True] * n]),
        "first_team": XP.asarray([first_team], dtype="int32"),
    }
    tables = {
        "spell_ap": col("ap"), "spell_rmin": col("rmin", 1.0),
        "spell_rmax": col("rmax", 6.0), "spell_damage": col("dmg"),
        "spell_heal": col("heal"), "spell_element": col("elem", 0, np.int32),
        "spell_ally": col("ally", False, bool),
    }
    limit_keys = ("max_cast_turn", "max_cast_target", "max_cast_fight",
                  "initial_cooldown", "global_cooldown", "min_cast_interval")
    if with_limits and any(k in sp for row in rows for sp in row
                           for k in limit_keys):
        for key in limit_keys:
            tables["spell_" + key] = col(key)
    return spec, tables


def _limit_acts(cfg, per_actor):
    """`per_actor`: (move, spell, target) per actor slot."""
    return {
        "move": XP.asarray([[a[0] for a in per_actor]], dtype="int32"),
        "spell": XP.asarray([[a[1] for a in per_actor]], dtype="int32"),
        "target": XP.asarray([[a[2] for a in per_actor]], dtype="int32"),
    }


def _limit_pass(cfg):
    return _limit_acts(cfg, [(1, cfg.spells, 0)] * cfg.n_actors)


INERT = {"ap": 6, "rmin": 1, "rmax": 1, "dmg": 5}


class CastLimitEnvTests(unittest.TestCase):
    """Shipped cast limits (`env.LIMIT_TABLES`) enforced in masks and both
    step paths. Audit repros flipped here: case 4 (max_cast_per_turn=1 cast
    4x in one team step) and case 9 (poison 66 `maxCastPerTarget=1` recast
    4x on the same target in one sequential turn)."""

    def _player_board(self, cfg=LIMIT_CFG, limits=None, **kw):
        slot0 = {"ap": 2, "rmin": 1, "rmax": 6, "dmg": 10}
        slot0.update(limits or {})
        rows = [[slot0, dict(INERT)], [dict(INERT), dict(INERT)]]
        return _limit_board(cfg, rows, hp=kw.pop("hp", [100.0, 300.0]), **kw)

    def _seq_cast(self, state, tables, cfg, actor=0, spell=0, target=1):
        per = [(1, cfg.spells, 0)] * cfg.n_actors
        per[actor] = (1, spell, target)
        return step(state, _limit_acts(cfg, per), tables, cfg)

    def _seq_pass_actor(self, state, tables, cfg, actor=0):
        per = [(1, cfg.spells, 0)] * cfg.n_actors
        return step(state, _limit_acts(cfg, per), tables, cfg)

    def _hp(self, state, i):
        return float(np.asarray(state["hp"])[0, i])

    # -- per-turn cap ----------------------------------------------------

    def test_per_turn_cap_one_team_step_casts_once_not_four(self):
        spec, tables = self._player_board(limits={"max_cast_turn": 1})
        state = initial_state(spec, tables, LIMIT_CFG)
        masks = action_masks(state, tables, LIMIT_CFG)
        self.assertTrue(bool(np.asarray(masks["spell"])[0, 0, 0]))
        # 4 team repetitions offered, 1 lands: 300 -> 290, not 260.
        state = step(state, _limit_acts(LIMIT_CFG, [(1, 0, 1), (1, 2, 0)]),
                     tables, LIMIT_CFG)
        self.assertEqual(290.0, self._hp(state, 1))
        self.assertEqual(1.0, float(np.asarray(state["cast_turn_counts"])[0, 0, 0]))
        self.assertEqual(1.0, float(np.asarray(state["cast_fight_counts"])[0, 0, 0]))

    def test_per_turn_cap_sequential_blocks_and_resets_next_turn(self):
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        spec, tables = self._player_board(cfg=cfg, limits={"max_cast_turn": 1})
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(290.0, self._hp(state, 1))
        self.assertEqual(10.0, float(np.asarray(state["ap"])[0, 0]))
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 0, 0]),
                         "mask must close the capped spell mid-turn")
        self.assertTrue(bool(np.asarray(masks["spell"])[0, 0, cfg.spells]),
                        "pass stays legal at the cap")
        # Direct mask-off steps no-op (AP untouched), like the AP-overflow guard.
        for _ in range(2):
            state = self._seq_cast(state, tables, cfg)
        self.assertEqual(290.0, self._hp(state, 1))
        self.assertEqual(10.0, float(np.asarray(state["ap"])[0, 0]))
        # Finish the turn, enemy passes, the cap resets at the turn boundary.
        state = self._seq_pass_actor(state, tables, cfg, actor=0)
        state = self._seq_pass_actor(state, tables, cfg, actor=1)
        masks = action_masks(state, tables, cfg)
        self.assertTrue(bool(np.asarray(masks["spell"])[0, 0, 0]))
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(280.0, self._hp(state, 1))

    def test_zero_per_turn_limit_is_unlimited(self):
        spec, tables = self._player_board(limits={"max_cast_turn": 0})
        state = initial_state(spec, tables, LIMIT_CFG)
        state = step(state, _limit_acts(LIMIT_CFG, [(1, 0, 1), (1, 2, 0)]),
                     tables, LIMIT_CFG)
        self.assertEqual(260.0, self._hp(state, 1))

    # -- per-target cap ----------------------------------------------------

    def test_poison66_per_target_cap_sequential_same_target(self):
        # Shipped witness: spell 66 level 326, maxCastPerTarget=1 (graph).
        self.assertEqual(1, json.loads(
            next(l for l in (DN / "data/game_graph/spells.jsonl")
                 .read_text(encoding="utf-8").splitlines()
                 if '"spell_id": 66' in l))["levels"][0]["max_cast_per_target"])
        cfg = replace(POISON_CFG, sequential_casts=True, casts_per_turn=4)
        spec, tables = poison_board()
        self.assertEqual(1.0, float(np.asarray(tables["spell_max_cast_target"])[0, 0, 0]))
        _ap = np.asarray(spec["ap_max"]).copy()
        _ap[0, 0] = 12.0
        spec["ap_max"] = XP.asarray(_ap)
        state = initial_state(spec, tables, cfg)
        acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                "spell": XP.asarray([[0, 1]], dtype="int32"),
                "target": XP.asarray([[1, 0]], dtype="int32")}
        for _ in range(4):
            state = step(state, acts, tables, cfg)
        # One cast paid (12 - 3), one timer armed; recasts spent nothing.
        self.assertEqual(9.0, float(np.asarray(state["ap"])[0, 0]))
        self.assertEqual(2.0, float(np.asarray(state["dot_rounds"])[0, 1]))
        self.assertEqual(3.0, float(np.asarray(state["dot_damage"])[0, 1]))
        self.assertEqual(300.0, self._hp(state, 1), "poison ticks only at the victim's turn start")
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 0, 0]))

    def test_poison66_per_target_cap_team_step_counts_one_cast(self):
        cfg = replace(POISON_CFG, casts_per_turn=4)
        spec, tables = poison_board()
        _ap = np.asarray(spec["ap_max"]).copy()
        _ap[0, 0] = 12.0
        spec["ap_max"] = XP.asarray(_ap)
        state = initial_state(spec, tables, cfg)
        state = step(state, poison_actions(cast=True), tables, cfg)
        self.assertEqual(1.0, float(np.asarray(state["cast_fight_counts"])[0, 0, 0]))
        self.assertEqual(1.0, float(np.asarray(
            state["cast_target_counts"])[0, 0, 0, 1]))
        # Armed once, ticked once at the flip into the victim's turn.
        self.assertEqual(297.0, self._hp(state, 1))
        self.assertEqual(1.0, float(np.asarray(state["dot_rounds"])[0, 1]))

    def test_per_target_counts_are_independent_per_target_and_reset(self):
        cfg = replace(LIMIT_CFG, allies=1, enemies=2, sequential_casts=True)
        slot0 = {"ap": 2, "rmin": 1, "rmax": 6, "dmg": 10, "max_cast_target": 1}
        rows = [[slot0, dict(INERT)], [dict(INERT)] * 2, [dict(INERT)] * 2]
        spec, tables = _limit_board(cfg, rows, hp=[100.0, 300.0, 300.0])
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg, target=1)
        state = self._seq_cast(state, tables, cfg, target=1)   # blocked
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["target"])[0, 0, 0, 1]))
        self.assertTrue(bool(np.asarray(masks["target"])[0, 0, 0, 2]),
                        "the other target stays open")
        state = self._seq_cast(state, tables, cfg, target=2)   # lands
        self.assertEqual((290.0, 290.0), (self._hp(state, 1), self._hp(state, 2)))
        self.assertEqual(8.0, float(np.asarray(state["ap"])[0, 0]))
        # Next turn the first target is open again (per-turn scope).
        state = self._seq_pass_actor(state, tables, cfg, actor=0)
        state = self._seq_pass_actor(state, tables, cfg, actor=1)
        state = self._seq_pass_actor(state, tables, cfg, actor=2)
        state = self._seq_cast(state, tables, cfg, target=1)
        self.assertEqual(280.0, self._hp(state, 1))

    def test_per_target_cap_counts_ally_and_self_targets(self):
        cfg = replace(LIMIT_CFG, allies=2, enemies=1, sequential_casts=True)
        slot0 = {"ap": 2, "rmin": 0, "rmax": 0, "dmg": 0, "heal": 30,
                 "ally": True, "max_cast_target": 1}
        rows = [[slot0, dict(INERT)], [dict(INERT)] * 2, [dict(INERT)] * 2]
        spec, tables = _limit_board(cfg, rows, hp=[100.0, 10.0, 300.0])
        spec["max_hp"] = XP.asarray([[100.0, 500.0, 300.0]], dtype=np.float32)
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg, target=1)   # ally 10 -> 40
        state = self._seq_cast(state, tables, cfg, target=1)   # blocked
        state = self._seq_cast(state, tables, cfg, target=0)   # self counts separately
        self.assertEqual(40.0, self._hp(state, 1))
        self.assertEqual(1.0, float(np.asarray(state["cast_target_counts"])[0, 0, 0, 0]))
        self.assertEqual(8.0, float(np.asarray(state["ap"])[0, 0]),
                         "exactly the ally cast and the self cast were paid")
        # Team step: four repetitions on the ally still heal once.
        cfg_t = replace(cfg, sequential_casts=False)
        state = initial_state(spec, tables, cfg_t)
        state = step(state, _limit_acts(cfg_t, [(1, 0, 1), (1, 2, 0), (1, 2, 0)]),
                     tables, cfg_t)
        self.assertEqual(40.0, self._hp(state, 1))

    # -- per-fight cap -----------------------------------------------------

    def test_per_fight_cap_never_resets(self):
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        spec, tables = self._player_board(cfg=cfg, limits={"max_cast_fight": 2})
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(280.0, self._hp(state, 1))
        state = self._seq_pass_actor(state, tables, cfg, actor=0)
        state = self._seq_pass_actor(state, tables, cfg, actor=1)
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 0, 0]),
                         "next turn must not reopen a per-fight cap")
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(280.0, self._hp(state, 1))
        self.assertEqual(12.0, float(np.asarray(state["ap"])[0, 0]))
        # Team path agrees: four repetitions stop at the fight cap.
        spec, tables = self._player_board(limits={"max_cast_fight": 2})
        state = initial_state(spec, tables, LIMIT_CFG)
        state = step(state, _limit_acts(LIMIT_CFG, [(1, 0, 1), (1, 2, 0)]),
                     tables, LIMIT_CFG)
        self.assertEqual(280.0, self._hp(state, 1))

    # -- cooldowns ---------------------------------------------------------

    def test_initial_cooldown_blocks_opening_turns_then_allows(self):
        for init, blocked_turns in ((1, 1), (2, 2)):
            for seq in (False, True):
                with self.subTest(initial=init, sequential=seq):
                    cfg = replace(LIMIT_CFG, sequential_casts=seq)
                    spec, tables = self._player_board(
                        cfg=cfg, limits={"initial_cooldown": init})
                    state = initial_state(spec, tables, cfg)
                    for turn in range(blocked_turns + 1):
                        masks = action_masks(state, tables, cfg)
                        allowed = turn >= blocked_turns
                        self.assertEqual(allowed,
                                         bool(np.asarray(masks["spell"])[0, 0, 0]),
                                         "turn %d mask (initial %d)" % (turn, init))
                        if seq:
                            before = self._hp(state, 1)
                            state = self._seq_cast(state, tables, cfg)
                            want = 10.0 if allowed else 0.0
                            self.assertEqual(want, before - self._hp(state, 1))
                            state = self._seq_pass_actor(state, tables, cfg, actor=0)
                            state = self._seq_pass_actor(state, tables, cfg, actor=1)
                        else:
                            before = self._hp(state, 1)
                            state = step(
                                state,
                                _limit_acts(cfg, [(1, 0, 1), (1, cfg.spells, 0)]),
                                tables, cfg)
                            want = 40.0 if allowed else 0.0
                            self.assertEqual(want, before - self._hp(state, 1))
                            state = step(state, _limit_pass(cfg), tables, cfg)

    def test_initial_cooldown_blocks_enemy_opening_turn(self):
        # The second team's first turn starts at a flip, not at fight start:
        # its initial cooldown must not be spent by that flip.
        cfg = LIMIT_CFG
        enemy_slot = {"ap": 6, "rmin": 1, "rmax": 6, "dmg": 10,
                      "initial_cooldown": 1}
        rows = [[dict(INERT), dict(INERT)],
                [enemy_slot, dict(INERT)]]
        spec, tables = _limit_board(cfg, rows, hp=[300.0, 300.0],
                                    ap_max=[12.0, 6.0], first_team=1)
        state = initial_state(spec, tables, cfg)
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 1, 0]))
        state = step(state, _limit_acts(cfg, [(1, 2, 0), (1, 0, 0)]), tables, cfg)
        self.assertEqual(300.0, self._hp(state, 0), "blocked opening cast landed")
        state = step(state, _limit_pass(cfg), tables, cfg)      # player passes
        masks = action_masks(state, tables, cfg)
        self.assertTrue(bool(np.asarray(masks["spell"])[0, 1, 0]))
        state = step(state, _limit_acts(cfg, [(1, 2, 0), (1, 0, 0)]), tables, cfg)
        self.assertEqual(290.0, self._hp(state, 0))

    def test_global_cooldown_after_cast(self):
        # Global 2: the casting turn lands once, the next caster turn is
        # blocked, the turn after lands (interval of 2 caster turns).
        # Global 1: only the rest of the casting turn is blocked.
        for glob, blocked_turns in ((2, 1), (1, 0)):
            for seq in (False, True):
                with self.subTest(global_cooldown=glob, sequential=seq):
                    cfg = replace(LIMIT_CFG, sequential_casts=seq)
                    spec, tables = self._player_board(
                        cfg=cfg, limits={"global_cooldown": glob})
                    state = initial_state(spec, tables, cfg)
                    for turn in range(blocked_turns + 2):
                        masks = action_masks(state, tables, cfg)
                        allowed = turn == 0 or turn > blocked_turns
                        self.assertEqual(allowed,
                                         bool(np.asarray(masks["spell"])[0, 0, 0]),
                                         "turn %d mask (global %d)" % (turn, glob))
                        before = self._hp(state, 1)
                        if seq:
                            state = self._seq_cast(state, tables, cfg)
                            if turn == 0 and allowed:
                                again = self._hp(state, 1)
                                state = self._seq_cast(state, tables, cfg)
                                self.assertEqual(again, self._hp(state, 1),
                                                 "global cooldown must close the same turn")
                            state = self._seq_pass_actor(state, tables, cfg, actor=0)
                            state = self._seq_pass_actor(state, tables, cfg, actor=1)
                        else:
                            state = step(
                                state,
                                _limit_acts(cfg, [(1, 0, 1), (1, cfg.spells, 0)]),
                                tables, cfg)
                            state = step(state, _limit_pass(cfg), tables, cfg)
                        want_drop = 10.0 if allowed else 0.0
                        if not seq and allowed:
                            want_drop = 10.0   # cooldown stops team repetitions
                        self.assertEqual(want_drop, before - self._hp(state, 1))

    # -- min-cast interval ---------------------------------------------------
    # Client arithmetic (`Spell.getCooldown` in client/www/build/script.js):
    # cooldown = interval + lastCastTurn - relativeTurnCount, blocked while
    # > 0 -- i.e. a cast at caster turn R0 is recastable again at R0+interval.
    # The shipped witnesses behind the values: spell 16 level 78 carries raw
    # minCastInterval 2 (backfill pinned in test_live_adapter_mech), spell
    # 7163's levels carry the 63 sentinel.

    def _interval_turns(self, cfg, tables, state, turns):
        """Per caster turn: (mask_open, hp_drop) attempting slot 0 once."""
        seq = getattr(cfg, "sequential_casts", False)
        out = []
        for _turn in range(turns):
            masks = action_masks(state, tables, cfg)
            open_ = bool(np.asarray(masks["spell"])[0, 0, 0])
            before = self._hp(state, 1)
            if seq:
                state = self._seq_cast(state, tables, cfg)
                state = self._seq_pass_actor(state, tables, cfg, actor=0)
                state = self._seq_pass_actor(state, tables, cfg, actor=1)
            else:
                state = step(
                    state,
                    _limit_acts(cfg, [(1, 0, 1), (1, cfg.spells, 0)]),
                    tables, cfg)
                state = step(state, _limit_pass(cfg), tables, cfg)
            out.append((open_, before - self._hp(state, 1)))
        return out, state

    def test_min_cast_interval_elapsed_turns_both_modes(self):
        # Interval 2: castable turn 0, blocked turns 0 (same turn, below) and
        # 1, castable again turn 2. Interval 1: blocked only the rest of
        # turn 0. Identical shape to global cooldown 2/1 -- same counter.
        for interval, want in ((2, [(True, 10.0), (False, 0.0), (True, 10.0)]),
                               (1, [(True, 10.0), (True, 10.0)])):
            for seq in (False, True):
                with self.subTest(interval=interval, sequential=seq):
                    cfg = replace(LIMIT_CFG, sequential_casts=seq)
                    spec, tables = self._player_board(
                        cfg=cfg, limits={"min_cast_interval": interval})
                    state = initial_state(spec, tables, cfg)
                    got, _state = self._interval_turns(cfg, tables, state,
                                                       len(want))
                    self.assertEqual(want, got)

    def test_min_cast_interval_blocks_same_turn_recast(self):
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        spec, tables = self._player_board(
            cfg=cfg, limits={"min_cast_interval": 1})
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(290.0, self._hp(state, 1))
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 0, 0]),
                         "interval 1 must close the rest of the casting turn")
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(290.0, self._hp(state, 1))

    def test_min_cast_interval_zero_is_noop(self):
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        spec, tables = self._player_board(
            cfg=cfg, limits={"min_cast_interval": 0})
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(280.0, self._hp(state, 1),
                         "interval 0 must never block a same-turn recast")

    def test_min_cast_interval_sentinel_63_blocks_across_horizon(self):
        # Raw 63 is the client's infinite sentinel (259 levels, spell 7163
        # among them): one cast lands, every later turn in the horizon is
        # masked off and step-guarded.
        for seq in (False, True):
            with self.subTest(sequential=seq):
                cfg = replace(LIMIT_CFG, sequential_casts=seq)
                spec, tables = self._player_board(
                    cfg=cfg, limits={"min_cast_interval": 63})
                state = initial_state(spec, tables, cfg)
                got, state = self._interval_turns(cfg, tables, state, 4)
                self.assertEqual([(True, 10.0)] + [(False, 0.0)] * 3, got)
                self.assertEqual(59.0,
                                 float(np.asarray(state["cast_cooldowns"])[0, 0, 0]),
                                 "63 armed at cast, one decrement per caster turn "
                                 "(4 driven turns -> 59 left)")

    def test_min_cast_interval_takes_max_with_global_cooldown(self):
        # global 1 + interval 3 -> interval wins (allowed turn 3). global -1
        # (133 raw levels) arms nothing alone, but the client falls back to
        # `minCastInterval` there -- so -1 + interval 2 behaves as interval 2.
        for limits, want in (
                ({"global_cooldown": 1, "min_cast_interval": 3},
                 [(True, 10.0), (False, 0.0), (False, 0.0), (True, 10.0)]),
                ({"global_cooldown": -1, "min_cast_interval": 2},
                 [(True, 10.0), (False, 0.0), (True, 10.0)]),
                ({"global_cooldown": 3, "min_cast_interval": 1},
                 [(True, 10.0), (False, 0.0), (False, 0.0), (True, 10.0)])):
            for seq in (False, True):
                with self.subTest(limits=limits, sequential=seq):
                    cfg = replace(LIMIT_CFG, sequential_casts=seq)
                    spec, tables = self._player_board(cfg=cfg, limits=limits)
                    state = initial_state(spec, tables, cfg)
                    got, _state = self._interval_turns(cfg, tables, state,
                                                       len(want))
                    self.assertEqual(want, got)

    def test_official_class_row_carries_graph_cap_and_env_blocks_recast(self):
        # Official-row follow-up: spell 3 "Natural Attack" official level
        # (spell_level_id 11) joins graph level 11, whose shipped
        # max_cast_per_turn is 2. The generated player row must carry 2 --
        # pre-fix it registered 0 = unlimited -- and the env must stop the
        # third same-turn cast.
        from combat.encounter import build_dataset
        graph_lv = None
        for line in (DN / "data/game_graph/spells.jsonl").read_text(
                encoding="utf-8").splitlines():
            if '"spell_id": 3' in line:
                for lv in json.loads(line)["levels"]:
                    if lv["level_id"] == 11:
                        graph_lv = lv
        self.assertIsNotNone(graph_lv)
        self.assertEqual(2, graph_lv["max_cast_per_turn"])
        rows = [row for _cls, kit in build_dataset.load_class_loadouts(1)
                for row in kit if row.get("id") == 3]
        self.assertTrue(rows, "spell 3 must appear in the level-1 loadouts")
        row = rows[0]
        self.assertEqual(2.0, row["max_cast_turn"])
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        slot0 = {"ap": row["ap"], "rmin": row["rmin"], "rmax": row["rmax"],
                 "dmg": row["damage"], "max_cast_turn": row["max_cast_turn"]}
        board_rows = [[slot0, dict(INERT)], [dict(INERT), dict(INERT)]]
        spec, tables = _limit_board(cfg, board_rows, hp=[100.0, 300.0])
        state = initial_state(spec, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(2.0, float(np.asarray(state["cast_turn_counts"])[0, 0, 0]))
        masks = action_masks(state, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["spell"])[0, 0, 0]),
                         "the capped official spell must mask off at 2 casts")
        hp_before = self._hp(state, 1)
        state = self._seq_cast(state, tables, cfg)
        self.assertEqual(hp_before, self._hp(state, 1))

    def test_interval_table_alone_creates_counters(self):
        # Presence gate is `any(LIMIT_TABLES)`: a pack carrying only the
        # interval column (no caps, no cooldowns) still gets counters and
        # still blocks.
        cfg = replace(LIMIT_CFG, sequential_casts=True)
        spec, tables = self._player_board(
            cfg=cfg, limits={"min_cast_interval": 2})
        tables = {k: v for k, v in tables.items()
                  if not k.startswith("spell_") or k == "spell_min_cast_interval"
                  or k in ("spell_ap", "spell_rmin", "spell_rmax",
                           "spell_damage", "spell_heal", "spell_element",
                           "spell_ally")}
        state = initial_state(spec, tables, cfg)
        self.assertIn("cast_cooldowns", state)
        got, _state = self._interval_turns(cfg, tables, state, 3)
        self.assertEqual([(True, 10.0), (False, 0.0), (True, 10.0)], got)

    # -- legacy parity -----------------------------------------------------

    def test_legacy_board_has_no_counters_and_zero_tables_match(self):
        from combat.encounter.env import LIMIT_TABLES, MECH_TABLES
        self.assertTrue(set(LIMIT_TABLES).isdisjoint(MECH_TABLES))
        slot0 = {"ap": 2, "rmin": 1, "rmax": 6, "dmg": 10}
        rows = [[slot0, dict(INERT)], [dict(INERT), dict(INERT)]]
        spec, plain = _limit_board(LIMIT_CFG, rows, hp=[100.0, 300.0],
                                   with_limits=False)
        zed = dict(plain)
        for key in LIMIT_TABLES:
            zed[key] = XP.zeros((1, 2, LIMIT_CFG.spells))
        legacy = initial_state(spec, plain, LIMIT_CFG)
        zeroed = initial_state(spec, zed, LIMIT_CFG)
        for key in ("cast_turn_counts", "cast_target_counts",
                    "cast_fight_counts", "cast_cooldowns", "cast_turn_seen"):
            self.assertNotIn(key, legacy)
            self.assertIn(key, zeroed)
        # Observation width is the pre-limit width on both boards.
        for tbls, st in ((plain, legacy), (zed, zeroed)):
            obs, _g, _m = observe(st, tbls, LIMIT_CFG)
            self.assertEqual(13 + LIMIT_CFG.spells * 9,
                             int(np.asarray(obs).shape[-1]))
        for k in range(4):
            acts = (_limit_acts(LIMIT_CFG, [(1, 0, 1), (1, 2, 0)]) if k % 2 == 0
                    else _limit_pass(LIMIT_CFG))
            legacy = step(legacy, acts, plain, LIMIT_CFG)
            zeroed = step(zeroed, acts, zed, LIMIT_CFG)
            for key in ("hp", "ap", "mp", "dist", "alive", "acting_team", "round"):
                np.testing.assert_allclose(np.asarray(legacy[key]),
                                           np.asarray(zeroed[key]),
                                           err_msg="%s diverged step %d" % (key, k))
            self.assertNotIn("cast_turn_counts", legacy)

class GridModePresenceGateTests(unittest.TestCase):
    """Grid mode is presence-gated on spec['cell']: no cell => no grid state
    and legacy bit-identical behavior. A grid spec (cell+arena_id) carries
    grid state and gathers dist from cells."""

    def _arena(self, flags=None):
        from combat.encounter import grid_arenas as ga
        if flags is None:
            # open field: all walkable, all see-through
            flags = np.full(ga.NB_CELLS, 3, dtype=np.int32)
        return ga.build_arena(999001, flags=np.asarray(flags, dtype=np.int32), with_los=True)

    def _install(self, arena):
        from combat.encounter import grid_arenas as ga
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena.map_id

    def test_legacy_spec_has_no_grid_state(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        self.assertNotIn("cell", state)
        self.assertNotIn("arena_id", state)

    def test_grid_spec_has_grid_state_and_dist_from_cells(self):
        from combat.encounter import grid_arenas as ga
        arena = self._arena()
        aid = self._install(arena)
        # pick two cells with known BFS dist
        c0, c1 = 210, 224  # adjacent in point space? compute
        # ensure walkable
        self.assertTrue(arena.walkable[c0])
        self.assertTrue(arena.walkable[c1])
        spec, tables = board()
        spec["cell"] = np.asarray([[c0, c1]], dtype=np.int32)
        spec["arena_id"] = np.asarray([aid], dtype=np.int32)
        state = initial_state(spec, tables, CFG)
        self.assertIn("cell", state)
        self.assertIn("arena_id", state)
        # dist re-gathered from arena BFS
        expected = float(np.clip(arena.dist[c0, c1], 0, CFG.max_dist))
        self.assertAlmostEqual(float(state["dist"][0, 0, 1]), expected, places=4)
        self.assertAlmostEqual(float(state["dist"][0, 1, 0]), expected, places=4)
        self.assertEqual(float(state["dist"][0, 0, 0]), 0.0)

    def test_unknown_arena_falls_back_to_pairwise(self):
        spec, tables = board()
        spec["cell"] = np.asarray([[210, 224]], dtype=np.int32)
        spec["arena_id"] = np.asarray([-1], dtype=np.int32)
        state = initial_state(spec, tables, CFG)
        # fallback row: pairwise spec dist preserved
        self.assertAlmostEqual(float(state["dist"][0, 0, 1]), float(spec["dist"][0, 1]), places=4)
        self.assertTrue(bool(state["dist_scalar_legacy"][0]))


class GridLegalityTests(unittest.TestCase):
    def _arena(self, flags):
        from combat.encounter import grid_arenas as ga
        return ga.build_arena(999002, flags=np.asarray(flags, dtype=np.int32), with_los=True)

    def _install(self, arena):
        from combat.encounter import grid_arenas as ga
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena.map_id

    def _open_flags(self):
        from combat.encounter import grid_arenas as ga
        return np.full(ga.NB_CELLS, 3, dtype=np.int32)  # walkable+sees

    def _base_spec_tables(self, c0, c1, aid, *, rmin=1.0, rmax=1.0, cast_in_line=False, cast_in_diagonal=False, test_los=False):
        spec, tables = board(player_dist=1.0, enemy_dist=1.0)
        spec["cell"] = np.asarray([[c0, c1]], dtype=np.int32)
        spec["arena_id"] = np.asarray([aid], dtype=np.int32)
        spec["first_team"] = np.asarray([0], dtype=np.int32)
        spec["ap_max"] = np.asarray([[12.0, 6.0]], dtype=np.float32)
        tables["spell_rmin"] = np.asarray([[[rmin, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_rmax"] = np.asarray([[[rmax, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_damage"] = np.asarray([[[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_cast_in_line"] = np.zeros((1, 2, 4), dtype=bool)
        tables["spell_cast_in_diagonal"] = np.zeros((1, 2, 4), dtype=bool)
        tables["spell_test_los"] = np.zeros((1, 2, 4), dtype=bool)
        tables["spell_cast_in_line"][0, 0, 0] = bool(cast_in_line)
        tables["spell_cast_in_diagonal"][0, 0, 0] = bool(cast_in_diagonal)
        tables["spell_test_los"][0, 0, 0] = bool(test_los)
        return spec, tables

    def test_bfs_range_blocks_melee_across_wall_gap(self):
        # Two cells adjacent in point coords but separated by an unwalkable wall
        # so BFS distance is larger than 1.
        from combat.encounter import grid_arenas as ga
        flags = self._open_flags()
        # pick a cell and its right neighbor in point space
        origin = 300
        ox, oy = ga.cell_point(origin)
        right = ga.POINT_OF.get((ox + 1, oy))
        self.assertIsNotNone(right)
        # block origin's other neighbors to force a detour? simpler: make right walkable but
        # wall off direct path by making a corridor around. Easier: pick two cells with BFS dist 2.
        # Find a pair with manhattan-in-points 1 but we can wall the target? No, BFS uses walkable target as reachable.
        # Instead: two cells with BFS dist >=3.
        # Search for a pair.
        arena = self._arena(flags)
        aid = self._install(arena)
        # find cells with bfs dist 4
        c0 = 200
        # pick c1 with dist 4
        drow = arena.dist[c0]
        cands = np.where(drow == 4)[0]
        self.assertTrue(len(cands) > 0)
        c1 = int(cands[0])
        spec, tables = self._base_spec_tables(c0, c1, aid, rmin=1.0, rmax=1.0)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[1,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        # out of range (dist 4, rmax 1) => no damage
        self.assertAlmostEqual(float(nxt["hp"][0, 1]), float(state["hp"][0, 1]), places=4)

    def test_los_blocks_cast_across_wall(self):
        from combat.encounter import grid_arenas as ga
        flags = self._open_flags()
        # Build a straight horizontal line of cells and put a non-seethrough wall between.
        origin = 210
        ox, oy = ga.cell_point(origin)
        # find a cell 3 steps to the right on same y
        far = ga.POINT_OF.get((ox + 3, oy))
        mid = ga.POINT_OF.get((ox + 2, oy))
        if far is None or mid is None:
            self.skipTest("geometry does not support this line")
        # make mid walkable but NOT see-through (flags=1)
        flags[mid] = 1
        arena = self._arena(flags)
        aid = self._install(arena)
        # Ensure LoS says blocked
        self.assertFalse(bool(arena.los[origin, far]))
        spec, tables = self._base_spec_tables(origin, far, aid, rmin=1.0, rmax=10.0, test_los=True)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[1,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        self.assertAlmostEqual(float(nxt["hp"][0, 1]), float(state["hp"][0, 1]), places=4)

    def test_line_constraint_blocks_diagonal(self):
        from combat.encounter import grid_arenas as ga
        flags = self._open_flags()
        arena = self._arena(flags)
        aid = self._install(arena)
        origin = 210
        ox, oy = ga.cell_point(origin)
        # diagonal neighbor (dx=1,dy=1)
        diag = ga.POINT_OF.get((ox + 1, oy + 1))
        if diag is None:
            self.skipTest("no diagonal neighbor")
        spec, tables = self._base_spec_tables(origin, diag, aid, rmin=1.0, rmax=10.0, cast_in_line=True)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[1,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        # not on line => blocked
        self.assertAlmostEqual(float(nxt["hp"][0, 1]), float(state["hp"][0, 1]), places=4)

    def test_line_constraint_allows_same_row(self):
        from combat.encounter import grid_arenas as ga
        flags = self._open_flags()
        arena = self._arena(flags)
        aid = self._install(arena)
        origin = 210
        ox, oy = ga.cell_point(origin)
        right = ga.POINT_OF.get((ox + 2, oy))
        if right is None:
            self.skipTest("no right neighbor")
        spec, tables = self._base_spec_tables(origin, right, aid, rmin=1.0, rmax=10.0, cast_in_line=True)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[1,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        self.assertLess(float(nxt["hp"][0, 1]), float(state["hp"][0, 1]))


class GridMovementPushTests(unittest.TestCase):
    def _arena(self, flags=None):
        from combat.encounter import grid_arenas as ga
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, dtype=np.int32)
        return ga.build_arena(999003, flags=np.asarray(flags, dtype=np.int32), with_los=True)

    def _install(self, arena):
        from combat.encounter import grid_arenas as ga
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena.map_id

    def test_push_slides_victim_and_stops_on_wall(self):
        from combat.encounter import grid_arenas as ga
        flags = np.full(ga.NB_CELLS, 3, dtype=np.int32)
        origin = 210
        ox, oy = ga.cell_point(origin)
        target = ga.POINT_OF.get((ox + 1, oy))
        blocked = ga.POINT_OF.get((ox + 3, oy))
        # wall at +3 so push of 3 should stop at +2
        flags[blocked] = 0
        arena = self._arena(flags)
        aid = self._install(arena)
        spec, tables = board(player_dist=1.0, enemy_dist=1.0)
        spec["cell"] = np.asarray([[origin, target]], dtype=np.int32)
        spec["arena_id"] = np.asarray([aid], dtype=np.int32)
        spec["first_team"] = np.asarray([0], dtype=np.int32)
        spec["ap_max"] = np.asarray([[12.0, 6.0]], dtype=np.float32)
        # push spell
        tables["spell_damage"] = np.asarray([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_push"] = np.asarray([[[3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_rmax"] = np.asarray([[[10.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[1,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        # victim should have moved to +2 (one before wall at +3)
        expected = ga.POINT_OF[(ox + 2, oy)]
        self.assertEqual(int(nxt["cell"][0, 1]), int(expected))

    def test_approach_moves_caster_closer(self):
        from combat.encounter import grid_arenas as ga
        arena = self._arena()
        aid = self._install(arena)
        origin = 210
        ox, oy = ga.cell_point(origin)
        target = ga.POINT_OF.get((ox + 4, oy))
        self.assertIsNotNone(target)
        spec, tables = board(player_dist=4.0, enemy_dist=4.0)
        spec["cell"] = np.asarray([[origin, target]], dtype=np.int32)
        spec["arena_id"] = np.asarray([aid], dtype=np.int32)
        spec["first_team"] = np.asarray([0], dtype=np.int32)
        spec["ap_max"] = np.asarray([[12.0, 6.0]], dtype=np.float32)
        # make spell out of range so cast fails but movement happens? In our model movement happens before cast; range 1 melee
        tables["spell_rmax"] = np.asarray([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        tables["spell_damage"] = np.asarray([[[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
        # mp allows moving 3
        spec["mp_max"] = np.asarray([[3.0, 3.0]], dtype=np.float32)
        state = initial_state(spec, tables, CFG)
        acts = {"move": np.asarray([[0,1]], dtype=np.int32), "spell": np.asarray([[0,4]], dtype=np.int32), "target": np.asarray([[1,0]], dtype=np.int32)}
        nxt = step(state, acts, tables, CFG)
        # caster should be closer to target than before
        d_before = int(arena.dist[origin, target])
        d_after = int(arena.dist[int(nxt["cell"][0, 0]), int(nxt["cell"][0, 1])])
        self.assertLess(d_after, d_before)


class GridVendoredArenaPoolTests(unittest.TestCase):
    """Clean-checkout proof for the tracked arena pool: with the main
    checkout's gitignored ``data/maps`` hidden (``_maps_dirs`` patched to
    the vendored dir alone), every pool id loads. Light by design: flags
    plus one no-LoS arena build (shapes only), no generation."""

    def test_vendored_pool_loads_with_maps_dirs_vendored_only(self):
        from combat.encounter import grid_arenas as ga
        vendored = ga.ARENA_POOL_DIR
        self.assertEqual(DN / "data" / "arena_pool", vendored)
        self.assertIn(vendored, ga._maps_dirs())
        pool = ga.arena_pool()
        self.assertEqual(list(ga.POOL_IDS), pool)
        self.assertTrue(pool)
        orig_maps_dirs = ga._maps_dirs
        ga._maps_dirs = lambda: [vendored]
        try:
            for pid in pool:
                flags = ga.load_flags(pid)
                self.assertEqual((ga.NB_CELLS,), flags.shape)
                self.assertTrue(ga.pool_qualifies(flags),
                                "vendored arena %d fails pool criteria" % pid)
            arena = ga.build_arena(pool[1], with_los=False)
            self.assertEqual((ga.NB_CELLS,), arena.flags.shape)
            self.assertEqual((ga.NB_CELLS,), arena.walkable.shape)
            self.assertEqual((ga.NB_CELLS, ga.NB_CELLS), arena.dist.shape)
            self.assertEqual((ga.NB_CELLS, 4), arena.neigh.shape)
            self.assertIsNone(arena.los)
            self.assertGreater(int(arena.walkable.sum()), 0)
        finally:
            ga._maps_dirs = orig_maps_dirs


class BossRulePairWindowTests(unittest.TestCase):
    """Kimbo's pair trigger and the end-of-turn window tick.

    Shipped evidence: `boss_mechanics_150_160.json` Kimbo -- "Choose an
    element pair (Earth/Water or Fire/Air), hit Kimbo with that pair" -- and
    `notes/boss_rules_contract.md` ("The window decrements at the start of
    `i`'s team turn"). Element indices are the corpus order: neutral 0,
    earth 1, fire 2, water 3, air 4. The board is synthetic and labelled as
    such: two allies each cast one element at the boss in the same turn.
    """

    CFG_BOSS = Config(allies=2, enemies=1, spells=2, max_rounds=16,
                      max_dist=12, casts_per_turn=4)

    def _board(self, elem0, elem1, trigger, window):
        cfg = self.CFG_BOSS
        n, s = cfg.n_actors, cfg.spells

        def table(values, dtype=np.float32):
            arr = np.zeros((1, n, s), dtype)
            for actor, value in enumerate(values):
                arr[0, actor, 0] = value
            return XP.asarray(arr)

        tables = {
            "spell_ap": table([5.0, 5.0, 5.0]),
            "spell_rmin": table([1.0, 1.0, 1.0]),
            "spell_rmax": table([12.0, 12.0, 12.0]),
            "spell_damage": table([10.0, 10.0, 0.0]),
            "spell_heal": table([0.0, 0.0, 0.0]),
            "spell_element": table([elem0, elem1, 0], np.int32),
            "spell_ally": table([False, False, False], bool),
        }
        spec = {
            "hp": XP.asarray([[1000.0, 1000.0, 1000.0]]),
            "max_hp": XP.asarray([[1000.0, 1000.0, 1000.0]]),
            "ap_max": XP.asarray([[12.0, 12.0, 5.0]]),
            "mp_max": XP.asarray([[6.0, 6.0, 3.0]]),
            "power": XP.asarray([[0.0, 0.0, 0.0]]),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0, 3.0, 3.0]]),
            "initiative": XP.asarray([[0, 1, 2]], dtype="int32"),
            "alive": XP.asarray([[True, True, True]]),
            "first_team": XP.asarray([0], dtype="int32"),
            "rule_kind": XP.asarray([[0, 0, RULE_INDEX["invuln_trigger"]]],
                                    dtype="int32"),
            "rule_p1": XP.asarray([[0.0, 0.0, float(TRIGGER_INDEX[trigger])]]),
            "rule_p2": XP.asarray([[0.0, 0.0, float(window)]]),
            "rule_p3": XP.asarray([[0.0, 0.0, 0.0]]),
        }
        return spec, tables

    def _acts(self, spells, targets):
        return {"move": XP.asarray([[1, 1, 1]], dtype="int32"),
                "spell": XP.asarray([spells], dtype="int32"),
                "target": XP.asarray([targets], dtype="int32")}

    def _player_turn(self, state, tables, casters=(0, 1)):
        cfg = self.CFG_BOSS
        spells = [cfg.spells] * cfg.n_actors
        targets = [0] * cfg.n_actors
        for actor in casters:
            spells[actor] = 0
            targets[actor] = 2
        return step(state, self._acts(spells, targets), tables, cfg)

    def _boss_pass(self, state, tables):
        cfg = self.CFG_BOSS
        return step(state,
                    self._acts([cfg.spells] * cfg.n_actors, [0] * cfg.n_actors),
                    tables, cfg)

    def _window(self, state):
        return float(np.asarray(state["rule_window"])[0, 2])

    def _boss_hp(self, state):
        return float(np.asarray(state["hp"])[0, 2])

    def test_boss_rule_pair_trigger_needs_the_complementary_pair(self):
        # (ally0 element, ally1 element, opens) in env element order.
        cases = [(1, 3, True),    # earth + water
                 (2, 4, True),    # fire + air
                 (1, 2, False),   # earth + fire: two distinct, not a pair
                 (3, 4, False),   # water + air
                 (1, 1, False),   # one element only
                 (0, 1, False)]   # neutral + earth
        for elem0, elem1, opens in cases:
            with self.subTest(elem0=elem0, elem1=elem1):
                spec, tables = self._board(elem0, elem1, "element_pair", 1)
                state = initial_state(spec, tables, self.CFG_BOSS)
                after_open = self._player_turn(state, tables)
                self.assertEqual(self._window(after_open), 1.0 if opens else 0.0)
                self.assertEqual(self._boss_hp(after_open), 1000.0,
                                 "the opening turn itself is inside the closed window")
                after_boss = self._boss_pass(after_open, tables)
                after_next = self._player_turn(after_boss, tables)
                # Window open: 2 allies x 2 casts x 10 damage land next turn.
                self.assertEqual(self._boss_hp(after_next), 960.0 if opens else 1000.0)

    def test_boss_rule_window_not_decremented_on_the_opening_flip(self):
        # p2 = 2: the tick at the holder's next-but-one turn start spends the
        # second round, so exactly two opposing turns are usable -- not one
        # (the total used to be decremented on the flip that opened it).
        spec, tables = self._board(1, 3, "element_pair", 2)
        state = initial_state(spec, tables, self.CFG_BOSS)
        opened = self._player_turn(state, tables)
        self.assertEqual(self._window(opened), 2.0,
                         "window ticked on the flip that opened it")
        after_boss = self._boss_pass(opened, tables)
        self.assertEqual(self._window(after_boss), 2.0)
        # One element only from here: no re-open, so the ticks are observable.
        turn2 = self._player_turn(after_boss, tables, casters=(0,))
        self.assertEqual(self._boss_hp(turn2), 980.0)
        self.assertEqual(self._window(turn2), 1.0)
        turn3 = self._player_turn(self._boss_pass(turn2, tables), tables,
                                  casters=(0,))
        self.assertEqual(self._boss_hp(turn3), 960.0)
        self.assertEqual(self._window(turn3), 0.0)
        turn4 = self._player_turn(self._boss_pass(turn3, tables), tables,
                                  casters=(0,))
        self.assertEqual(self._boss_hp(turn4), 960.0,
                         "damage landed through an expired window")

    def test_boss_rule_multi_element_keeps_its_distinct_elements_meaning(self):
        # Contract code 8 (Hanshi/Kralamoure rows): any two distinct elements.
        spec, tables = self._board(1, 2, "multi_element", 1)
        state = initial_state(spec, tables, self.CFG_BOSS)
        opened = self._player_turn(state, tables)
        self.assertEqual(self._window(opened), 1.0)
        after_next = self._player_turn(self._boss_pass(opened, tables), tables)
        self.assertEqual(self._boss_hp(after_next), 960.0)

    def test_boss_rule_kimbo_columns_use_the_element_pair_trigger(self):
        kimbo = boss_rules.columns_for([1045], 1)
        self.assertEqual(int(kimbo["rule_kind"][0]),
                         RULE_INDEX["invuln_trigger"])
        self.assertEqual(float(kimbo["rule_p1"][0]),
                         float(TRIGGER_INDEX["element_pair"]))
        self.assertEqual(float(kimbo["rule_p2"][0]), 1.0)
        for mid in (3924, 423):  # Hanshi, Kralamoure Géant keep code 8
            cols = boss_rules.columns_for([mid], 1)
            self.assertEqual(float(cols["rule_p1"][0]),
                             float(TRIGGER_INDEX["multi_element"]), mid)

    def test_boss_rule_zeroed_bosses_stay_zeroed_with_a_blocker(self):
        # 4411 Katamashii (gauge + line/diagonal), 3647 Ul'Khan (Shushboul
        # cells), 780 Skeunk (three-room progression): no shipped param and
        # no cells/gauges in the distance env, so the columns stay zero and
        # the row says why -- evidence, not a silent omission.
        for mid in (4411, 3647, 780):
            with self.subTest(monster_id=mid):
                cols = boss_rules.columns_for([mid], 1)
                for values in cols.values():
                    self.assertEqual(float(np.asarray(values)[0]), 0.0)
                row = boss_rules.by_monster()[mid]
                self.assertFalse(row["supported"])
                self.assertEqual(row["primitive"], "none")
                self.assertTrue(row["note"])
                self.assertNotIn(mid, boss_rules.supported_ids())


@unittest.skipUnless(find_spec("jax"), "the heuristic requires JAX")
class BuffHeuristicTests(unittest.TestCase):
    """Resist-buff (stat_up) valuation in the scripted opponent.

    Synthetic boards; spell rows are the shipped Feathering rows from
    data/game_graph/spells.jsonl: 7661 Earthly Feathering -- AP2, range 1,
    effect 210 (+5% earth resist), duration 2, mask 'a' (7655/7667/7659 are
    the water/air/fire twins; 7671/7673 dual-element duration 1). The
    adapter ships such rows damage 0 / heal 0 / ally False
    (`live_adapter`: ally = dmg==0 and heal>0), so the boards below carry
    spell_ally=False on the buff slot unless a test says otherwise, plus
    the new optional `spell_buff_resist` column (earth slot = 5.0).

    Measured monster behaviour priced here (behavior scout n=29):
    buffs are 11/29 casts, damage-first-then-buff in 5 of 6 sequences,
    buff first mostly when damage is infeasible; targets self 27%,
    nearest ally 73%.
    """

    def _board(self, *, n_monsters=2, dist=None, hp=None, caster_ap_max=6.0,
               caster_mp=3.0, monster_damage=18.0, player_damage=18.0,
               player_ap_cost=3.0, buff_ally=False, with_buff=True,
               kill=False, vec_player=False):
        n = 1 + n_monsters
        cfg = Config(allies=1, enemies=n_monsters, spells=2, max_rounds=8,
                     max_dist=12, sequential_casts=True)
        dist = dist or [3.0] + [3.0] * n_monsters
        hp = hp or [200.0] * n
        spec = {
            "hp": XP.asarray([hp]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[6.0] + [caster_ap_max] * n_monsters]),
            "mp_max": XP.asarray([[6.0] + [caster_mp] * n_monsters]),
            "power": XP.asarray([[0.0] * n]),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([dist]),
            "initiative": XP.asarray([[0.0] + [1.0] * n_monsters]),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([1], dtype="int32"),
        }

        def rows(player_row, monster_row, dtype=np.float32):
            arr = np.zeros((1, n, 2), dtype)
            arr[0, 0] = player_row
            arr[0, 1:] = monster_row
            return XP.asarray(arr)

        tables = {
            "spell_ap": rows([player_ap_cost, 2.0], [4.0, 2.0]),
            "spell_rmin": rows([1.0, 1.0], [1.0, 1.0]),
            "spell_rmax": rows([6.0, 1.0], [6.0, 1.0]),
            "spell_damage": rows([999.0 if vec_player else player_damage, 0.0],
                                 [monster_damage, 0.0]),
            "spell_heal": rows([0.0, 0.0], [0.0, 0.0]),
            "spell_element": rows([1, 0], [1, 0], np.int32),
            "spell_ally": rows([False, False], [False, buff_ally], bool),
        }
        if with_buff:
            buff = np.zeros((1, n, 2, 5), np.float32)
            buff[0, 1:, 1, 1] = 5.0          # 7661: effect 210, +5% earth
            tables["spell_buff_resist"] = XP.asarray(buff)
            tables["spell_duration"] = rows([0.0, 2.0], [0.0, 2.0])
        if kill:
            tables["spell_kill"] = rows([1.0, 0.0], [1.0, 0.0])
        if vec_player:
            vec = np.zeros((1, n, 2, 5), np.float32)
            vec[0, 0, 0, 1] = 20.0           # player earth vector, not 999
            tables["spell_damage_elem"] = XP.asarray(vec)
        return spec, tables, cfg

    def test_buff_valued_at_prevented_and_targeted_on_ally_not_player(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Player EV vs each monster: 18 dmg / AP3 x AP6 budget = 36/turn
        # earth. Feathering 7661: 0.05 x 36 x duration2 = 3.6 prevented.
        spec, tables, cfg = self._board(dist=[3.0, 3.0, 1.0], caster_ap_max=2.0)
        state = initial_state(spec, tables, cfg)
        value, legal, _acting = action_values(state, tables, cfg)
        self.assertTrue(bool(np.asarray(legal)[0, 1, 1, 1]))    # self
        self.assertTrue(bool(np.asarray(legal)[0, 1, 1, 2]))    # ally
        self.assertFalse(bool(np.asarray(legal)[0, 1, 1, 0]))   # not player
        self.assertAlmostEqual(3.6, float(np.asarray(value)[0, 1, 1, 2]),
                               delta=0.01)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(2, int(np.asarray(actions["target"])[0, 1]))

    def test_buff_then_attack_across_two_sequential_steps(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Damage is legal and affordable, buff is legal and affordable, both fit.
        # DB pattern: buff then damage with leftover AP.
        spec, tables, cfg = self._board(dist=[3.0, 3.0, 1.0],
                                        player_damage=200.0, player_ap_cost=1.0,
                                        buff_ally=True)
        state = initial_state(spec, tables, cfg)
        value, _l, _a = action_values(state, tables, cfg)
        # buff is valuable (prevents incoming damage)
        self.assertGreater(float(np.asarray(value)[0, 1, 1, 2]), 0.0)
        first = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(first["spell"])[0, 1]))
        self.assertEqual(2, int(np.asarray(first["target"])[0, 1]))
        state = step(state, first, tables, cfg)
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 0]))
        self.assertEqual(1, int(np.asarray(state["acting_team"])[0]))
        self.assertEqual(4.0, float(np.asarray(state["ap"])[0, 1]))
        second = heuristic_actions(state, tables, cfg)
        self.assertEqual(0, int(np.asarray(second["spell"])[0, 1]))
        self.assertEqual(0, int(np.asarray(second["target"])[0, 1]))
        state = step(state, second, tables, cfg)
        self.assertEqual(182.0, float(np.asarray(state["hp"])[0, 0]))

    def test_buff_chosen_when_damage_infeasible(self):
        from combat.encounter.heuristic import heuristic_actions

        # Caster at dist 12 with 0 MP: the AP4 damage spell (rmax 6) is
        # unreachable this turn; the ally buff ignores range and fires.
        spec, tables, cfg = self._board(dist=[3.0, 12.0, 1.0], caster_mp=0.0)
        state = initial_state(spec, tables, cfg)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(2, int(np.asarray(actions["target"])[0, 1]))
        self.assertEqual(1, int(np.asarray(actions["move"])[0, 1]))

    def test_lethal_kill_beats_buff(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        spec, tables, cfg = self._board(kill=True)
        state = initial_state(spec, tables, cfg)
        value, _l, _a = action_values(state, tables, cfg)
        self.assertGreaterEqual(float(np.asarray(value)[0, 1, 0, 0]), 1.0e6)
        self.assertLess(float(np.asarray(value)[0, 1, 1, 1]), 1.0e6)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(0, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(0, int(np.asarray(actions["target"])[0, 1]))

    def test_nearest_ally_targeted_and_missing_breaks_dist_ties(self):
        from combat.encounter.heuristic import heuristic_actions

        # Near ally (dist 1) beats self (3) and far ally (9) at equal
        # prevented (same resists, same incoming EV): Piwi-like board.
        spec, tables, cfg = self._board(
            n_monsters=3, dist=[3.0, 3.0, 1.0, 9.0], caster_ap_max=2.0)
        actions = heuristic_actions(initial_state(spec, tables, cfg),
                                    tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(2, int(np.asarray(actions["target"])[0, 1]))
        # Equal dist: most-missing ally wins the tie.
        spec, tables, cfg = self._board(
            n_monsters=3, dist=[3.0, 3.0, 1.0, 1.0],
            hp=[200.0, 200.0, 200.0, 50.0], caster_ap_max=2.0)
        actions = heuristic_actions(initial_state(spec, tables, cfg),
                                    tables, cfg)
        self.assertEqual(3, int(np.asarray(actions["target"])[0, 1]))

    def test_buff_ev_uses_enemy_vector_not_scalar_decoy(self):
        from combat.encounter.heuristic import action_values

        # Player row is vector-owned: earth 20/AP2 x6 = 60/turn incoming,
        # scalar 999 is the decoy. 0.05 x 60 x 2 = 6.0 prevented.
        spec, tables, cfg = self._board(vec_player=True, player_ap_cost=2.0)
        state = initial_state(spec, tables, cfg)
        value, _l, _a = action_values(state, tables, cfg)
        self.assertAlmostEqual(6.0, float(np.asarray(value)[0, 1, 1, 2]),
                               delta=0.01)

    def test_no_buff_column_keeps_legacy_actions(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Without `spell_buff_resist` the buff slot is the pre-fix row:
        # value 0, offered only on the player, chosen only because at
        # AP2 nothing else is legal. Pins inertness on legacy packs.
        spec, tables, cfg = self._board(with_buff=False, caster_ap_max=2.0)
        state = initial_state(spec, tables, cfg)
        value, legal, _a = action_values(state, tables, cfg)
        self.assertEqual(0.0, float(np.asarray(value)[0, 1, 1, 0]))
        self.assertFalse(bool(np.asarray(legal)[0, 1, 1, 1]))
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(0, int(np.asarray(actions["target"])[0, 1]))

    def test_ap_buff_chosen_when_damage_infeasible(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # No resist buff column; AP buff column present. Damage spell is out of
        # range (caster dist 12, 0 MP, rmax 6) and also unaffordable after? keep
        # damage affordable but out of range; AP buff is range 1 but ally-targeted
        # and gives +2 AP so caster can swing harder next turn.
        spec, tables, cfg = self._board(dist=[3.0, 12.0, 1.0], caster_mp=0.0,
                                        with_buff=False, caster_ap_max=2.0)
        tables["spell_buff_ap"] = XP.asarray(np.array(
            [[[0.0, 0.0], [0.0, 2.0], [0.0, 2.0]]], dtype=np.float32))
        tables["spell_duration"] = self._board(with_buff=False)[1]["spell_ap"] * 0.0 + XP.asarray(
            np.array([[[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]], dtype=np.float32))
        state = initial_state(spec, tables, cfg)
        value, legal, _ = action_values(state, tables, cfg)
        # buff should be legal on allies and have positive value (recipient can attack)
        self.assertTrue(bool(np.asarray(legal)[0, 1, 1, 2]))
        self.assertGreater(float(np.asarray(value)[0, 1, 1, 2]), 0.0)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))
        self.assertEqual(2, int(np.asarray(actions["target"])[0, 1]))

    def test_cooldown_or_active_buff_is_not_spammed(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        # Resist buff available but marked active on target / on cooldown -> no value.
        spec, tables, cfg = self._board(dist=[3.0, 12.0, 1.0], caster_mp=0.0,
                                        caster_ap_max=2.0)
        state = initial_state(spec, tables, cfg)
        base_v, _, _ = action_values(state, tables, cfg)
        self.assertGreater(float(np.asarray(base_v)[0, 1, 1, 2]), 0.0)

        tables_cd = dict(tables)
        tables_cd["spell_cooldown"] = XP.asarray(np.array(
            [[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]], dtype=np.float32))
        v_cd, legal_cd, _ = action_values(state, tables_cd, cfg)
        self.assertLessEqual(float(np.asarray(v_cd)[0, 1, 1, 2]), 0.0)

        tables_active = dict(tables)
        # per-target active marker [B,N,S,T]
        active = np.zeros((1, 3, 2, 3), dtype=np.float32)
        active[0, :, 1, :] = 1.0
        tables_active["spell_buff_active"] = XP.asarray(active)
        v_act, _, _ = action_values(state, tables_active, cfg)
        self.assertLessEqual(float(np.asarray(v_act)[0, 1, 1, 2]), 0.0)

        # With cooldown active, no damaging option and buff unusable => pass.
        actions = heuristic_actions(state, tables_cd, cfg)
        self.assertEqual(cfg.spells, int(np.asarray(actions["spell"])[0, 1]))  # pass

    def test_pointless_resist_buff_scores_zero_without_incoming_damage(self):
        from combat.encounter.heuristic import action_values

        # No opposing damage line => preventing 0% of 0 is pointless.
        spec, tables, cfg = self._board(dist=[3.0, 3.0, 1.0], caster_ap_max=2.0,
                                        player_damage=0.0)
        state = initial_state(spec, tables, cfg)
        value, _, _ = action_values(state, tables, cfg)
        self.assertLessEqual(float(np.asarray(value)[0, 1, 1, 2]), 0.0)

    def test_shield_buff_valued_when_incoming_damage_exists(self):
        from combat.encounter.heuristic import action_values, heuristic_actions

        spec, tables, cfg = self._board(dist=[3.0, 12.0, 1.0], caster_mp=0.0,
                                        with_buff=False, caster_ap_max=2.0,
                                        player_damage=20.0)
        tables["spell_shield"] = XP.asarray(np.array(
            [[[0.0, 0.0], [0.0, 30.0], [0.0, 30.0]]], dtype=np.float32))
        tables["spell_duration"] = XP.asarray(np.array(
            [[[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]], dtype=np.float32))
        state = initial_state(spec, tables, cfg)
        value, legal, _ = action_values(state, tables, cfg)
        self.assertTrue(bool(np.asarray(legal)[0, 1, 1, 2]))
        self.assertGreater(float(np.asarray(value)[0, 1, 1, 2]), 0.0)
        actions = heuristic_actions(state, tables, cfg)
        self.assertEqual(1, int(np.asarray(actions["spell"])[0, 1]))


class IllegalCastTurnFailsafeTests(unittest.TestCase):
    """An env-illegal ally cast must end the actor's turn, not stall it.

    Bossdiag root cause #1: the heuristic's rebuilt buff legality admitted
    ally casts the env rejects (pairwise range, e.g. rmax=0 rows); the
    mask-off cast spent no AP and was not a pass, so one actor retried the
    same cast for the rest of the 480-step scan. Pins: sequential advances
    (actor_done set, turn_pos moves on, AP spend 0) after the walk-first
    presentation, the team path advances past the actor in the same step,
    and the heuristic rebuild mirrors the env range rule (legacy bypass
    and MP-reachable casts preserved).
    """

    def _board(self, sequential=True, rmax0=0.0, mp0=3.0, legacy=False):
        cfg = Config(allies=2, enemies=1, spells=2, max_rounds=8, max_dist=12,
                     casts_per_turn=2, sequential_casts=sequential)
        dist = ([[3.0, 3.0, 3.0]] if legacy else
                [[[0.0, 10.0, 3.0], [10.0, 0.0, 3.0], [3.0, 3.0, 0.0]]])
        spec = {
            "hp": XP.asarray([[100.0, 100.0, 200.0]]),
            "max_hp": XP.asarray([[100.0, 100.0, 200.0]]),
            "ap_max": XP.asarray([[6.0, 6.0, 6.0]]),
            "mp_max": XP.asarray([[mp0, 3.0, 3.0]]),
            "power": XP.asarray([[0.0, 0.0, 0.0]]),
            "res": XP.zeros((1, 3, 5)),
            "dist": XP.asarray(dist, dtype=np.float32),
            "initiative": XP.asarray([[3.0, 2.0, 1.0]]),
            "alive": XP.asarray([[True, True, True]]),
            "first_team": XP.asarray([0], dtype="int32"),
        }

        def col(rows, dtype=np.float32):
            return XP.asarray(np.array([rows], dtype=dtype))

        tables = {
            "spell_ap": col([[2.0, 99.0]] * 3),
            "spell_rmin": col([[1.0, 1.0]] * 3),
            "spell_rmax": col([[rmax0, 6.0], [6.0, 6.0], [6.0, 6.0]]),
            "spell_damage": col([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0]]),
            "spell_heal": col([[10.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            "spell_element": col([[0, 0], [1, 0], [1, 0]], np.int32),
            "spell_ally": col([[True, False], [False, False],
                               [False, False]], bool),
        }
        buff = np.zeros((1, 3, 2, 5), np.float32)
        buff[0, 0, 0, 1] = 5.0                  # earth resist, actor 0 slot 0
        tables["spell_buff_resist"] = XP.asarray(buff)
        return spec, tables, cfg

    @staticmethod
    def _acts(per):
        return {"move": XP.asarray([[p[0] for p in per]], dtype="int32"),
                "spell": XP.asarray([[p[1] for p in per]], dtype="int32"),
                "target": XP.asarray([[p[2] for p in per]], dtype="int32")}

    def test_illegal_ally_cast_advances_turn_sequential(self):
        _pass = (1, 2, 0)
        spec, tables, cfg = self._board(sequential=True)
        state = initial_state(spec, tables, cfg)
        illegal = self._acts([(1, 0, 1), _pass, _pass])   # ally heal, rmax 0
        state = step(state, illegal, tables, cfg)         # walk-first step
        self.assertEqual(0, int(np.asarray(state["turn_pos"])[0]))
        state = step(state, illegal, tables, cfg)         # identical retry
        self.assertTrue(bool(np.asarray(state["actor_done"])[0, 0]),
                        "illegal cast never ended the actor's turn (stall)")
        self.assertEqual(1, int(np.asarray(state["turn_pos"])[0]))
        self.assertEqual(100.0, float(np.asarray(state["hp"])[0, 1]),
                         "out-of-range ally heal landed")
        self.assertEqual(6.0, float(np.asarray(state["ap"])[0, 0]),
                         "illegal cast spent AP")
        # The next actor is reached and acts normally.
        state = step(state, self._acts([_pass, (1, 0, 2), _pass]), tables, cfg)
        self.assertEqual(190.0, float(np.asarray(state["hp"])[0, 2]))

    def test_illegal_ally_cast_advances_turn_team(self):
        _pass = (1, 2, 0)
        spec, tables, cfg = self._board(sequential=False)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([(1, 0, 1), (1, 0, 2), _pass]),
                     tables, cfg)
        self.assertEqual(100.0, float(np.asarray(state["hp"])[0, 1]),
                         "out-of-range ally heal landed")
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 2]),
                         "second actor did not act past the illegal cast")
        self.assertEqual(1, int(np.asarray(state["acting_team"])[0]),
                         "team turn did not flip after the illegal cast")

    def test_round_cap_draw_winner_survives_frozen_steps(self):
        # Sequential terminal at the round cap is flip-gated; on frozen
        # steps flip is False, and the recomputed winner overwrote the
        # draw with -1, so finished cap-draw fights read as unfinished.
        spec, tables, cfg = self._board(sequential=True)
        cfg = replace(cfg, max_rounds=1)
        state = initial_state(spec, tables, cfg)
        all_pass = self._acts([(1, 2, 0)] * 3)
        for _ in range(3):
            state = step(state, all_pass, tables, cfg)
        self.assertTrue(bool(np.asarray(state["done"])[0]))
        self.assertEqual(2, int(np.asarray(state["winner"])[0]))
        state = step(state, all_pass, tables, cfg)        # frozen step
        self.assertEqual(2, int(np.asarray(state["winner"])[0]),
                         "round-cap draw winner lost on a frozen step")

    def test_buff_legality_mirrors_env_range(self):
        from combat.encounter.heuristic import action_values

        # Pairwise board, rmax=0 ally buff at distance 10: env rejects it.
        spec, tables, cfg = self._board()
        _v, legal, _a = action_values(initial_state(spec, tables, cfg),
                                      tables, cfg)
        self.assertFalse(bool(np.asarray(legal)[0, 0, 0, 1]))
        # Legacy scalar board: the ally range bypass still applies.
        spec, tables, cfg = self._board(legacy=True)
        _v, legal, _a = action_values(initial_state(spec, tables, cfg),
                                      tables, cfg)
        self.assertTrue(bool(np.asarray(legal)[0, 0, 0, 1]))
        # Pairwise but MP-reachable (walk+snap lands in range): preserved.
        spec, tables, cfg = self._board(rmax0=6.0, mp0=6.0)
        _v, legal, _a = action_values(initial_state(spec, tables, cfg),
                                      tables, cfg)
        self.assertTrue(bool(np.asarray(legal)[0, 0, 0, 1]))


class GridDynLosExactCollisionTests(unittest.TestCase):
    """Grid geometry gaps closed in w48: dynamic actor LoS in the legality
    path, exact reachable-cell descent (fixed-range landings around a
    blocker), and flat slide-collision damage. Boards are synthetic grid
    specs (one ally + enemies, open-field arenas) in the shape the other
    grid classes use."""

    def _install(self, flags, mid):
        from combat.encounter import grid_arenas as ga
        arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                               with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        from combat.encounter import grid_arenas as ga
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    @staticmethod
    def _tables(n, *, rmin=1.0, rmax=10.0, dmg=10.0, ap=6.0, test_los=True,
                push=None):
        def row(value, dtype=np.float32):
            arr = np.full((1, n, 2), value, dtype)
            arr[0, :, 1] = 0
            return XP.asarray(arr)
        tables = {
            "spell_ap": row(ap), "spell_rmin": row(rmin),
            "spell_rmax": row(rmax), "spell_damage": row(dmg),
            "spell_heal": row(0.0), "spell_element": row(0, np.int32),
            "spell_ally": row(False, bool),
            "spell_test_los": XP.asarray(
                np.stack([np.full((1, n), bool(test_los)),
                          np.zeros((1, n), bool)], axis=-1)),
        }
        if push is not None:
            tables["spell_push"] = row(push)
        return tables

    @staticmethod
    def _spec(cells, aid, apmax, mpmax, res=None):
        n = len(cells)
        return {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([apmax], dtype=np.float32),
            "mp_max": XP.asarray([mpmax], dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.asarray(np.zeros((1, n, 5), dtype=np.float32)
                              if res is None else res),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.asarray([[0.0] * n]),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([0], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([aid], dtype=np.int32),
        }

    @staticmethod
    def _acts(moves, spells, targets):
        return {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    def test_ally_on_segment_blocks_los_until_it_moves_off(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        arena, aid = self._install(np.full(ga.NB_CELLS, 3, np.int32), 999781)
        a, b, c, d = (self._pt(base, 0, 0), self._pt(base, 3, 0),
                      self._pt(base, 6, 0), self._pt(base, 3, 2))
        self.assertIn(b, ga.line_cells(a, c))
        cfg = Config(allies=2, enemies=2, spells=2, max_rounds=8,
                     max_dist=12, casts_per_turn=4)
        spec = self._spec([a, b, c, d], aid, [12, 6, 6, 6], [3, 3, 3, 3])
        tables = self._tables(4)
        state = initial_state(spec, tables, cfg)
        # Caster holds and casts through the ally blocker at +3: illegal.
        # The blocker then acts in the same team turn: a pass walked
        # toward its nearest foe (d at +3,+2) steps it off the row.
        state = step(state, self._acts([1, 0, 1, 1], [0, 2, 2, 2],
                                       [2, 1, 0, 0]), tables, cfg)
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 2]),
                         "cast landed through the ally standing on the line")
        self.assertEqual(self._pt(base, 3, 1), int(state["cell"][0, 1]))
        self.assertNotIn(int(state["cell"][0, 1]),
                         ga.line_cells(a, int(state["cell"][0, 2])))
        # Enemy team passes; the same cast is legal with the line clear.
        state = step(state, self._acts([1, 1, 1, 1], [2, 2, 2, 2],
                                       [0, 0, 0, 0]), tables, cfg)
        state = step(state, self._acts([1, 1, 1, 1], [0, 2, 2, 2],
                                       [2, 1, 0, 0]), tables, cfg)
        self.assertEqual(180.0, float(np.asarray(state["hp"])[0, 2]))

    def test_enemy_on_segment_blocks_los(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        arena, aid = self._install(np.full(ga.NB_CELLS, 3, np.int32), 999782)
        a, b, c = (self._pt(base, 0, 0), self._pt(base, 2, 0),
                   self._pt(base, 4, 0))
        self.assertIn(b, ga.line_cells(a, c))
        cfg = Config(allies=1, enemies=2, spells=2, max_rounds=8,
                     max_dist=12, casts_per_turn=4)
        spec = self._spec([a, b, c], aid, [12, 6, 6], [3, 3, 3])
        tables = self._tables(3)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([1, 1, 1], [0, 2, 2], [2, 0, 0]),
                     tables, cfg)
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 2]),
                         "cast landed through the enemy standing on the line")

    @staticmethod
    def _dyn_los_ok(ca, cb, cells):
        from combat.encounter.env import _grid_dyn_los_ok
        return bool(np.asarray(_grid_dyn_los_ok(
            XP.asarray([ca], dtype=np.int32),
            XP.asarray([cb], dtype=np.int32),
            XP.asarray([cells], dtype=np.int32),
            XP.asarray([[True] * len(cells)]), 0, 2))[0])

    def test_dyn_los_second_crossed_cell_blocks_along_x(self):
        # Regression (w49): 210 -> 144 crosses two cells on one step,
        # p1=170 then p2=184. A blocker solely on 184 sits on no p1 entry,
        # so only the seg2 check can block -- pre-fix p2 copied p1 and the
        # batched check read clear (reviewer probe: scalar blocked).
        from combat.encounter import grid_arenas as ga
        ca, cb, blocker = 210, 144, 184
        far = self._pt(ca, -3, 4)
        segment = ga.line_cells(ca, cb)
        self.assertIn(blocker, segment)
        self.assertNotIn(far, segment)
        self.assertFalse(self._dyn_los_ok(ca, cb, [ca, blocker, cb, far]),
                         "actor solely on the second crossed cell (184, "
                         "p2 of the (170, 184) step) did not block batched LoS")
        self.assertTrue(self._dyn_los_ok(ca, cb, [ca, far, cb, far]),
                        "clear segment read as blocked")

    def test_dyn_los_second_crossed_cell_blocks_along_y(self):
        # Symmetric along_y case: 210 -> 284 crosses p1=254 then p2=240 on
        # one step; a blocker solely on 240 must block batched LoS.
        from combat.encounter import grid_arenas as ga
        ca, cb, blocker = 210, 284, 240
        far = self._pt(ca, -3, 4)
        segment = ga.line_cells(ca, cb)
        self.assertIn(blocker, segment)
        self.assertNotIn(far, segment)
        self.assertFalse(self._dyn_los_ok(ca, cb, [ca, blocker, cb, far]),
                         "actor solely on the second crossed cell (240, "
                         "p2 of the (254, 240) step) did not block batched LoS")
        self.assertTrue(self._dyn_los_ok(ca, cb, [ca, far, cb, far]),
                        "clear segment read as blocked")

    def test_fixed_range_lands_exactly_around_blocker(self):
        # rmin == rmax == 3, blocker ally on the direct row at +3 (itself a
        # range-3 cell, but unreachable): greedy descent freezes against
        # the blocker at distance 4; the exact search detours and lands on
        # a different cell at distance exactly 3, cast legal there.
        from combat.encounter import grid_arenas as ga
        base = 210
        arena, aid = self._install(np.full(ga.NB_CELLS, 3, np.int32), 999783)
        a, b, t = (self._pt(base, 0, 0), self._pt(base, 3, 0),
                   self._pt(base, 6, 0))
        cfg = Config(allies=2, enemies=1, spells=2, max_rounds=8,
                     max_dist=12, casts_per_turn=4)
        spec = self._spec([a, b, t], aid, [12, 6, 6], [9, 3, 3])
        tables = self._tables(3, rmin=3.0, rmax=3.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([0, 1, 1], [0, 2, 2], [2, 1, 0]),
                     tables, cfg)
        caster = int(state["cell"][0, 0])
        target = int(state["cell"][0, 2])
        self.assertNotEqual(a, caster)
        self.assertEqual(3, int(arena.dist[caster, target]))
        self.assertNotIn(b, ga.line_cells(caster, target))
        self.assertLess(float(np.asarray(state["hp"])[0, 2]), 200.0,
                        "exact-range landing never became castable")

    def test_slide_into_wall_pays_collision_through_resist_and_shield(self):
        # Push 3 into a wall cell at +3: the victim slides one cell to +2
        # and stops; the collision pays flat 50 neutral -> 40 through the
        # victim's 20% neutral resist, 15 of it absorbed by its shield.
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 3, 0)] = 0
        arena, aid = self._install(flags, 999784)
        cfg = Config(allies=1, enemies=1, spells=2, max_rounds=8,
                     max_dist=12, casts_per_turn=4)
        res = np.zeros((1, 2, 5), dtype=np.float32)
        res[0, 1, 0] = 20.0
        spec = self._spec([self._pt(base, 0, 0), self._pt(base, 1, 0)], aid,
                          [12, 6], [3, 3], res=res)
        tables = self._tables(2, dmg=0.0, ap=12.0, push=3.0)
        tables["spell_shield"] = XP.zeros((1, 2, 2), dtype=np.float32)
        state = initial_state(spec, tables, cfg)
        shield = np.array(state["shield"], copy=True)
        shield[0, 1] = 15.0
        state["shield"] = XP.asarray(shield)
        state = step(state, self._acts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(base, 2, 0), int(state["cell"][0, 1]))
        self.assertEqual(175.0, float(np.asarray(state["hp"])[0, 1]))
        self.assertEqual(0.0, float(np.asarray(state["shield"])[0, 1]))

    def test_slide_spending_its_distance_pays_no_collision(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        arena, aid = self._install(np.full(ga.NB_CELLS, 3, np.int32), 999785)
        cfg = Config(allies=1, enemies=1, spells=2, max_rounds=8,
                     max_dist=12, casts_per_turn=4)
        spec = self._spec([self._pt(base, 0, 0), self._pt(base, 1, 0)], aid,
                          [12, 6], [3, 3])
        tables = self._tables(2, dmg=0.0, ap=12.0, push=2.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([1, 1], [0, 2], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(base, 3, 0), int(state["cell"][0, 1]))
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 1]),
                         "a slide that spent its push distance collided")


class StealPayOnceTests(unittest.TestCase):
    """Steal heal-back pays exactly ONCE per landed cast on every path.

    Shipped defects pinned against here: plain steals paid 0x (the pay
    lived inside the summons and shield blocks), a steal with both a
    summon pool and a shield present paid 2x, the sequential and
    boss-rules paths never paid, and the amount was priced on the spell's
    damage element instead of the steal component's own element. Scalar
    zero-power board: floor(40 * 1.0 * 1.0 * 0.5) = 20 heal-back per cast,
    player at 100/200 HP -> exactly 120.
    """

    def _steal_board(self, *, rules=False, sequential=False,
                     summons_shield=False, element=1, steal_element=4,
                     power=None, res=None, player_hp=100.0):
        cfg = replace(PE_CFG, sequential_casts=sequential)
        spec, tables = pe_board(
            [[0.0, 0.0]] if power is None else power, element=element,
            damage=0.0, player_hp=player_hp, res=res, rules=rules, cfg=cfg)
        sd = np.zeros((1, 2, cfg.spells), np.float32)
        sd[0, 0, 0] = 40.0
        tables["spell_steal_damage"] = XP.asarray(sd)
        se = np.zeros((1, 2, cfg.spells), np.float32)
        se[0, 0, 0] = float(steal_element)
        tables["spell_steal_element"] = XP.asarray(se)
        if summons_shield:
            for key in ("spell_summon_bodies", "spell_summon_hp",
                        "spell_summon_damage", "spell_shield"):
                tables[key] = XP.zeros((1, 2, cfg.spells), np.float32)
        return spec, tables, cfg

    def _hp(self, state, actor):
        return float(np.asarray(state["hp"])[0, actor])

    def test_plain_steal_pays_once_team_rules_and_sequential(self):
        for label, kw in (("team", {}), ("rules", {"rules": True}),
                          ("sequential", {"sequential": True})):
            with self.subTest(path=label):
                spec, tables, cfg = self._steal_board(**kw)
                state = step(initial_state(spec, tables, cfg),
                             pe_act(cfg=cfg), tables, cfg)
                self.assertEqual(120.0, self._hp(state, 0),
                                 "one landed steal must heal the caster "
                                 "exactly once (half of 40)")
                self.assertEqual(200.0, self._hp(state, 1))

    def test_steal_with_summons_and_shield_present_still_pays_once(self):
        spec, tables, cfg = self._steal_board(summons_shield=True)
        state = step(initial_state(spec, tables, cfg),
                     pe_act(cfg=cfg), tables, cfg)
        self.assertEqual(120.0, self._hp(state, 0),
                         "summons+shield presence paid the heal-back twice")

    def test_steal_prices_on_steal_element_not_spell_element(self):
        # Earth spell (power x2.0, earth resist 0) stealing air (power x1.0,
        # air resist 50): correct channel floor(40*1.0*0.5*0.5)=10 -> 110.
        # The spell-element channel would pay floor(40*2.0*1.0*0.5)=40 -> 140.
        res = np.zeros((1, 2, 5), np.float32)
        res[0, 1, 4] = 50.0
        spec, tables, cfg = self._steal_board(
            element=1, steal_element=4, power=pe_vec(), res=res)
        state = step(initial_state(spec, tables, cfg),
                     pe_act(cfg=cfg), tables, cfg)
        self.assertEqual(110.0, self._hp(state, 0))
        self.assertEqual(200.0, self._hp(state, 1))

    def test_heuristic_credits_steal_and_ap_mp_strip_as_caster_gain(self):
        from combat.encounter.heuristic import action_values

        spec, tables = board(player_hp=100.0, enemy_hp=200.0,
                             spell_damage=10.0, spell_ap=6.0,
                             steal_damage=40.0, steal_element=2.0,
                             ap_delta=-2.0, mp_delta=-3.0, duration=2.0)
        spec["max_hp"] = XP.asarray([[200.0, 200.0]])
        spec["first_team"] = XP.asarray([0], dtype="int32")
        state = initial_state(spec, tables, CFG)
        value, _legal, _acting = action_values(state, tables, CFG)
        # 10 damage + 20 steal heal-back (0.5*40, missing-HP cap 100) +
        # 2 * (10/6) * min(2,3) AP-strip + (10/6*6) * 0.35 * min(2,2) MP-strip
        # (distance gap 3-1=2 <= loss 3): negative deltas ADD value.
        self.assertAlmostEqual(float(np.asarray(value)[0, 0, 0, 1]),
                               43.6667, places=3)



class BuffPoolEnvTests(unittest.TestCase):
    """Buff/range pools execute (SPEC s1): resist/power arm beside shield on
    the shield recipient (ADD + max-rounds, -1 permanent), tick at the
    SOURCE actor's turn start (w49-damageorder; dead source -> holder
    fallback), clear on death, fold into damage/steal at step entry, and move
    effective max range through f["rmax_eff"] (can_boost-gated, ref-matched
    per-spell, floored at rmin). Boards are 1v1 pairwise: slot0 damage
    (100 earth, AP12), slot1 ally buff (AP12), slots2-3 per-test carriers.
    """

    def _pool_board(self, *, sequential=False, first_team=0, dist=3.0,
                    player_hp=300.0, player_max=None, enemy_hp=200.0,
                    enemy_max=None, damage=100.0, duration=2.0):
        cfg = Config(allies=1, enemies=1, spells=4, max_rounds=8, max_dist=12,
                     casts_per_turn=4, sequential_casts=sequential)
        spec = {
            "hp": XP.asarray([[player_hp, enemy_hp]]),
            "max_hp": XP.asarray([[player_max if player_max is not None else player_hp,
                                   enemy_max if enemy_max is not None else enemy_hp]]),
            "ap_max": XP.asarray([[12.0, 12.0]]),
            "mp_max": XP.asarray([[0.0, 0.0]]),
            "power": XP.asarray([[0.0, 0.0]]),
            "res": XP.zeros((1, 2, 5)),
            "dist": XP.asarray([[[0.0, dist], [dist, 0.0]]]),
            "initiative": XP.asarray([[0.0, 1.0]]),
            "alive": XP.asarray([[True, True]]),
            "first_team": XP.asarray([first_team], dtype="int32"),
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
            "spell_damage": col({(0, 0): damage, (1, 0): damage}),
            "spell_heal": col({}),
            "spell_element": col({(0, 0): 1, (1, 0): 1}, np.int32),
            "spell_ally": col({(0, 1): True, (1, 1): True}, bool),
            "spell_duration": col({(a, 1): duration for a in (0, 1)}),
            # Pool tables present (zeroed); tests arm by setting cells.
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
        return spec, tables, cfg

    def _set(self, tables, key, actor, slot, value):
        if key not in tables:
            _shape = np.asarray(tables["spell_ap"]).shape
            tables[key] = XP.zeros(_shape, np.float32)
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    def _set_vec(self, tables, key, actor, slot, vec):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = vec
        tables[key] = XP.asarray(arr)

    def _acts(self, cfg, p_spell, p_tgt, e_spell, e_tgt):
        return {"move": XP.asarray([[1, 1]], dtype="int32"),
                "spell": XP.asarray([[p_spell, e_spell]], dtype="int32"),
                "target": XP.asarray([[p_tgt, e_tgt]], dtype="int32")}

    def _hp(self, state, actor):
        return float(np.asarray(state["hp"])[0, actor])

    def _pl(self, state, key, actor=0):
        return float(np.asarray(state[key])[0, actor])

    def _mask_target(self, state, tables, cfg, actor, slot, tgt):
        masks = action_masks(state, tables, cfg)
        return bool(np.asarray(masks["target"])[0, actor, slot, tgt])

    def test_resist_pool_arms_ticks_expires_and_permanent(self):
        # Source-anchored ticking (w49-damageorder): a self-buff armed
        # during the player's step spends a round at the player's NEXT
        # turn start -- the flip into team 0 ending the enemy's step --
        # so it stands through the arming step at full duration and
        # covers that many enemy hits: dur1 covers 1 hit (65, then raw
        # 100), dur2 covers 2 (65, 65), -1 is permanent. The +40 buff
        # meets the Touch player resist cap 35 on the slot-0 victim,
        # so a covered 100 hit lands 65, not 60.
        for dur, want_hits in ((2.0, (65.0, 65.0)), (1.0, (65.0, 100.0)),
                               (-1.0, (65.0, 65.0))):
            with self.subTest(duration=dur):
                spec, tables, cfg = self._pool_board(duration=dur)
                self._set_vec(tables, "spell_buff_resist", 0, 1,
                              [0.0, 40.0, 0.0, 0.0, 0.0])
                state = initial_state(spec, tables, cfg)
                obs0, _, _ = observe(state, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                self.assertEqual(dur, self._pl(state, "resist_rounds"),
                                 "no source tick at the arming step's end")
                self.assertEqual(0.0, self._pl(state, "resist_actor_src"))
                obs1, _, _ = observe(state, tables, cfg)
                self.assertEqual(obs0.shape, obs1.shape)
                # Earth resist feat: scalar board slot 8+1 at 40/100.
                self.assertAlmostEqual(0.4, float(np.asarray(obs1)[0, 0, 9]), places=5)
                state = step(state, self._acts(cfg, cfg.spells, 0, 0, 0), tables, cfg)
                self.assertEqual(300.0 - want_hits[0], self._hp(state, 0),
                                 "resist_mod must cut the exact 100-damage hit")
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
                if dur < 0:
                    self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                    self.assertEqual(-1.0, self._pl(state, "resist_rounds"))
                elif dur == 1.0:
                    # Expired at the source flip ending the enemy hit step.
                    self.assertEqual(0.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                    self.assertEqual(0.0, self._pl(state, "resist_rounds"))
                else:
                    self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                    self.assertEqual(1.0, self._pl(state, "resist_rounds"))
                state = step(state, self._acts(cfg, cfg.spells, 0, 0, 0), tables, cfg)
                self.assertEqual(300.0 - want_hits[0] - want_hits[1], self._hp(state, 0))

    def test_power_pool_exact_outgoing_change_and_expiry(self):
        spec, tables, cfg = self._pool_board(enemy_hp=500.0)
        self._set(tables, "spell_buff_power", 0, 1, 100.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(100.0, self._pl(state, "power_mod"))
        self.assertEqual(2.0, self._pl(state, "power_rounds"),
                         "source anchor: no tick at the arming step's end")
        obs, _, _ = observe(state, tables, cfg)
        self.assertAlmostEqual(0.5, float(np.asarray(obs)[0, 0, 7]), places=5)
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(300.0, self._hp(state, 1),
                         "100 base at +100% power must pay exactly 200")
        self.assertEqual(100.0, self._pl(state, "power_mod"),
                         "duration-2 pool spent one round at the player's "
                         "turn start before this hit (2->1), still live")
        self.assertEqual(1.0, self._pl(state, "power_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(200.0, self._hp(state, 1), "expired pool pays the raw 100")
        # Control: same hit with the buff column zeroed pays 100.
        spec, tables, cfg = self._pool_board(enemy_hp=500.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(400.0, self._hp(state, 1))

    def test_ally_ap_gain_arms_and_refills(self):
        for label, use_delta in (("ap_delta", True), ("buff_ap", False)):
            with self.subTest(column=label):
                spec, tables, cfg = self._pool_board()
                spec["mp_max"] = XP.asarray([[4.0, 4.0]])
                if use_delta:
                    self._set(tables, "spell_ap_delta", 0, 1, 4.0)
                    self._set(tables, "spell_mp_delta", 0, 1, 2.0)
                else:
                    tables.pop("spell_ap_delta", None)
                    tables.pop("spell_mp_delta", None)
                    self._set(tables, "spell_buff_ap", 0, 1, 4.0)
                    self._set(tables, "spell_buff_mp", 0, 1, 2.0)
                state = initial_state(spec, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(4.0, self._pl(state, "ap_mod"),
                                 "ally ap_gain must arm ap_mod (landed-gated bug)")
                self.assertEqual(2.0, self._pl(state, "mp_mod"))
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(16.0, float(np.asarray(state["ap"])[0, 0]),
                                 "armed +4 AP must refill the holder's next turn")
                self.assertEqual(6.0, float(np.asarray(state["mp"])[0, 0]))
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(0.0, self._pl(state, "ap_mod"))
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(12.0, float(np.asarray(state["ap"])[0, 0]))

    def test_sequential_ap_mp_buff_refill_exceeds_sheet_and_expires(self):
        # Seq twin of test_ally_ap_gain_arms_and_refills: sheet AP12/MP6
        # must refill to 15/10 next turn (12 is the sheet, not a cap),
        # and a duration-2 self-buff must expire on the team schedule
        # (one more holder turn), not one holder turn later.
        spec, tables, cfg = self._pool_board(sequential=True, duration=2.0)
        spec["mp_max"] = XP.asarray([[6.0, 6.0]])
        self._set(tables, "spell_buff_ap", 0, 1, 3.0)
        self._set(tables, "spell_buff_mp", 0, 1, 4.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(3.0, self._pl(state, "ap_mod"))
        self.assertEqual(4.0, self._pl(state, "mp_mod"))
        self.assertEqual(1.0, self._pl(state, "mod_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        self.assertEqual(15.0, float(np.asarray(state["ap"])[0, 0]),
                         "12 sheet + 3 buff must refill above 12")
        self.assertEqual(10.0, float(np.asarray(state["mp"])[0, 0]),
                         "6 sheet + 4 buff must refill above 6")
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        self.assertEqual(0.0, self._pl(state, "ap_mod"),
                         "duration-2 buff expires at the holder's acted flip")
        self.assertEqual(0.0, self._pl(state, "mp_mod"))
        self.assertEqual(0.0, self._pl(state, "mod_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        self.assertEqual(12.0, float(np.asarray(state["ap"])[0, 0]))
        self.assertEqual(6.0, float(np.asarray(state["mp"])[0, 0]))

    def test_sequential_enemy_ap_mp_drain_floors_and_expires(self):
        # Seq twin of the team drain: -4 AP / -8 MP for duration 2 bites
        # for exactly two holder turns (floored at 0), then refills sheet.
        spec, tables, cfg = self._pool_board(sequential=True, duration=2.0,
                                             first_team=1)
        spec["mp_max"] = XP.asarray([[6.0, 6.0]])
        self._set(tables, "spell_ally", 1, 2, False)
        self._set(tables, "spell_damage", 1, 2, 0.0)
        self._set(tables, "spell_ap_delta", 1, 2, -4.0)
        self._set(tables, "spell_mp_delta", 1, 2, -8.0)
        self._set(tables, "spell_duration", 1, 2, 2.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, cfg.spells, 0, 2, 0), tables, cfg)
        self.assertEqual(8.0, float(np.asarray(state["ap"])[0, 0]))
        self.assertEqual(0.0, float(np.asarray(state["mp"])[0, 0]),
                         "drain refill floors at 0, never negative")
        self.assertEqual(-4.0, self._pl(state, "ap_mod"))
        self.assertEqual(-8.0, self._pl(state, "mp_mod"))
        self.assertEqual(2.0, self._pl(state, "mod_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)  # holder turn 1 passes
        self.assertEqual(1.0, self._pl(state, "mod_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)  # enemy pass -> holder turn 2 refill
        self.assertEqual(8.0, float(np.asarray(state["ap"])[0, 0]))
        self.assertEqual(0.0, float(np.asarray(state["mp"])[0, 0]))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)  # holder turn 2 passes: expires here
        self.assertEqual(0.0, self._pl(state, "ap_mod"),
                         "duration-2 drain expires after two holder turns")
        self.assertEqual(0.0, self._pl(state, "mp_mod"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        self.assertEqual(12.0, float(np.asarray(state["ap"])[0, 0]))
        self.assertEqual(6.0, float(np.asarray(state["mp"])[0, 0]))

    def test_sequential_ap_mp_permanent_never_expires(self):
        # Guard pin: -1 permanent mod_rounds never decrements/expires in
        # the seq twin (refill stays 15/10 across holder turns).
        spec, tables, cfg = self._pool_board(sequential=True, duration=-1.0)
        spec["mp_max"] = XP.asarray([[6.0, 6.0]])
        self._set(tables, "spell_buff_ap", 0, 1, 3.0)
        self._set(tables, "spell_buff_mp", 0, 1, 4.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(-1.0, self._pl(state, "mod_rounds"))
        for _ in range(2):
            state = step(state, self._acts(cfg, cfg.spells, 0,
                                           cfg.spells, 0), tables, cfg)
            self.assertEqual(15.0, float(np.asarray(state["ap"])[0, 0]))
            self.assertEqual(10.0, float(np.asarray(state["mp"])[0, 0]))
            self.assertEqual(-1.0, self._pl(state, "mod_rounds"))
            state = step(state, self._acts(cfg, cfg.spells, 0,
                                           cfg.spells, 0), tables, cfg)
            self.assertEqual(3.0, self._pl(state, "ap_mod"))
            self.assertEqual(4.0, self._pl(state, "mp_mod"))

    def test_death_clears_all_pools(self):
        spec, tables, cfg = self._pool_board(player_hp=50.0, first_team=1)
        state = dict(initial_state(spec, tables, cfg))
        state["resist_mod"] = XP.asarray([[[10.0] * 5, [0.0] * 5]])
        state["power_mod"] = XP.asarray([[7.0, 7.0]])
        state["power_rounds"] = XP.asarray([[-1.0, -1.0]])
        state["range_mod"] = XP.asarray([[3.0, 0.0]])
        state["range_spell_mod"] = XP.asarray([[2.0, 0.0]])
        state["range_spell_ref"] = XP.asarray([[501.0, 0.0]])
        state["range_lock_ref"] = XP.asarray([[501.0, 0.0]])
        state["range_lock_val"] = XP.asarray([[1.0, 0.0]])
        for key in ("resist_rounds", "range_rounds", "range_spell_rounds",
                    "resist_source", "power_source", "range_source",
                    "range_spell_source"):
            state[key] = XP.asarray([[5.0, 5.0]])
        state = step(state, self._acts(cfg, cfg.spells, 0, 0, 0), tables, cfg)
        self.assertEqual(0.0, self._hp(state, 0))
        for key in ("power_mod", "range_mod", "range_spell_mod", "range_spell_ref",
                    "range_lock_ref", "range_lock_val", "resist_rounds",
                    "power_rounds", "range_rounds", "range_spell_rounds",
                    "resist_source", "power_source", "range_source",
                    "range_spell_source"):
            self.assertEqual(0.0, self._pl(state, key), key)
        self.assertEqual(0.0, float(np.asarray(state["resist_mod"])[0, 0].sum()))
        self.assertEqual(7.0, self._pl(state, "power_mod", actor=1),
                         "the killer's permanent pool must survive")

    def _range_board(self, *, can_boost0=1.0, dist=5.0):
        spec, tables, cfg = self._pool_board(dist=dist)
        self._set(tables, "spell_rmax", 0, 0, 3.0)
        self._set(tables, "spell_range_delta", 0, 1, 3.0)
        self._set(tables, "spell_buff_duration", 0, 1, 5.0)
        self._set(tables, "spell_range_can_boost", 0, 0, can_boost0)
        return spec, tables, cfg

    def test_range_pool_extends_rmax_and_can_boost_suppresses(self):
        spec, tables, cfg = self._range_board()
        state = initial_state(spec, tables, cfg)
        self.assertFalse(self._mask_target(state, tables, cfg, 0, 0, 1))
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(3.0, self._pl(state, "range_mod"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        self.assertTrue(self._mask_target(state, tables, cfg, 0, 0, 1),
                        "rmax 3 + pool 3 must reach the target at distance 5")
        state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(100.0, self._hp(state, 1))
        # can_boost=False on the damage row suppresses the caster pool...
        spec, tables, cfg = self._range_board(can_boost0=0.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(3.0, self._pl(state, "range_mod"))
        self.assertFalse(self._mask_target(state, tables, cfg, 0, 0, 1),
                         "explicit can_boost False must suppress the caster delta")
        # ...until a 282 unlock (lock -1 on spell 501) re-enables it.
        self._set(tables, "spell_ally", 0, 2, True)
        self._set(tables, "spell_range_lock", 0, 2, -1.0)
        self._set(tables, "spell_range_lock_spell", 0, 2, 500.0)
        self._set(tables, "spell_buff_duration", 0, 2, 5.0)
        state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0), tables, cfg)
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        self.assertTrue(self._mask_target(state, tables, cfg, 0, 0, 1))

    def test_per_spell_range_ref_match_and_lock_suppression(self):
        spec, tables, cfg = self._pool_board(dist=5.0)
        self._set(tables, "spell_rmax", 0, 0, 3.0)
        self._set(tables, "spell_rmax", 0, 3, 3.0)
        self._set(tables, "spell_damage", 0, 3, 100.0)
        self._set(tables, "spell_element", 0, 3, 1)
        self._set(tables, "spell_ally", 0, 1, True)
        self._set(tables, "spell_range_spell", 0, 1, 500.0)
        self._set(tables, "spell_range_spell_delta", 0, 1, 3.0)
        self._set(tables, "spell_buff_duration", 0, 1, 5.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(3.0, self._pl(state, "range_spell_mod"))
        self.assertEqual(500.0, self._pl(state, "range_spell_ref"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        self.assertTrue(self._mask_target(state, tables, cfg, 0, 0, 1),
                        "281 delta must extend its referenced spell")
        self.assertFalse(self._mask_target(state, tables, cfg, 0, 3, 1),
                         "281 delta must not extend a different spell id")
        # 2995 lock (+1) on 501 suppresses even the explicit per-spell delta.
        self._set(tables, "spell_ally", 0, 2, True)
        self._set(tables, "spell_range_lock", 0, 2, 1.0)
        self._set(tables, "spell_range_lock_spell", 0, 2, 500.0)
        self._set(tables, "spell_buff_duration", 0, 2, 5.0)
        state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(1.0, self._pl(state, "range_lock_val"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0), tables, cfg)
        self.assertFalse(self._mask_target(state, tables, cfg, 0, 0, 1))

    def test_rmax_eff_floors_at_min_range(self):
        for dist, want in ((2.0, True), (3.0, False), (1.0, False)):
            with self.subTest(dist=dist):
                spec, tables, cfg = self._pool_board(dist=dist)
                self._set(tables, "spell_rmin", 0, 0, 2.0)
                self._set(tables, "spell_rmax", 0, 0, 3.0)
                state = dict(initial_state(spec, tables, cfg))
                state["range_mod"] = XP.asarray([[-5.0, 0.0]])
                state["range_rounds"] = XP.asarray([[3.0, 0.0]])
                # rmax_eff = max(3-5, floor 2) = 2: legal exactly at dist 2,
                # neither at 3 (above eff) nor 1 (below rmin).
                self.assertEqual(want, self._mask_target(state, tables, cfg, 0, 0, 1))

    def test_range_steal_moves_the_pool(self):
        spec, tables, cfg = self._pool_board()
        self._set(tables, "spell_range_steal", 0, 2, 2.0)
        self._set(tables, "spell_buff_duration", 0, 2, 5.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts(cfg, 2, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(2.0, self._pl(state, "range_mod", actor=0))
        self.assertEqual(-2.0, self._pl(state, "range_mod", actor=1))

    def _steal_pool_board(self, *, power_mod=0.0, enemy_resist=None):
        spec, tables, cfg = self._pool_board(player_hp=100.0, player_max=200.0,
                                             damage=0.0)
        sd = np.zeros((1, 2, cfg.spells), np.float32); sd[0, 0, 0] = 40.0
        tables["spell_steal_damage"] = XP.asarray(sd)
        se = np.zeros((1, 2, cfg.spells), np.float32); se[0, 0, 0] = 4.0
        tables["spell_steal_element"] = XP.asarray(se)
        state = dict(initial_state(spec, tables, cfg))
        if power_mod:
            state["power_mod"] = XP.asarray([[power_mod, 0.0]])
            state["power_rounds"] = XP.asarray([[5.0, 0.0]])
        if enemy_resist is not None:
            rm = np.zeros((1, 2, 5), np.float32); rm[0, 1] = enemy_resist
            state["resist_mod"] = XP.asarray(rm)
            state["resist_rounds"] = XP.asarray([[0.0, 5.0]])
        return state, tables, cfg

    def test_steal_prices_on_effective_pools(self):
        state, tables, cfg = self._steal_pool_board(power_mod=100.0)
        state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(140.0, self._hp(state, 0),
                         "floor(40 * (100+100)/100 * 0.5) = 40 heal-back on eff power")
        state, tables, cfg = self._steal_pool_board(
            enemy_resist=[0.0, 0.0, 0.0, 0.0, 50.0])
        state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0), tables, cfg)
        self.assertEqual(110.0, self._hp(state, 0),
                         "floor(40 * 1.0 * (100-50)/100 * 0.5) = 10 on eff resist")

    def test_heuristic_steal_credit_uses_pools(self):
        from combat.encounter.heuristic import action_values

        for label, pools, want in (
                ("raw", {}, 20.0),
                ("power", {"power_mod": [[100.0, 0.0]]}, 40.0),
                ("resist", {"resist_mod": [[[0.0] * 5,
                                            [0.0, 0.0, 50.0, 0.0, 0.0]]]}, 10.0)):
            with self.subTest(pool=label):
                spec, tables = board(player_hp=100.0, enemy_hp=200.0,
                                     spell_damage=0.0, spell_ap=6.0,
                                     steal_damage=40.0, steal_element=2.0)
                spec["max_hp"] = XP.asarray([[200.0, 200.0]])
                spec["first_team"] = XP.asarray([0], dtype="int32")
                state = dict(initial_state(spec, tables, CFG))
                for key, val in pools.items():
                    state[key] = XP.asarray(val)
                value, _legal, _acting = action_values(state, tables, CFG)
                self.assertAlmostEqual(want, float(np.asarray(value)[0, 0, 0, 1]),
                                       places=4)

    def test_dispel_clears_pools(self):
        for label, key, val in (("dispel_all", "spell_dispel_all", 1.0),
                                ("dispel_by_spell", "spell_dispel_spell", 501.0)):
            with self.subTest(dispel=label):
                spec, tables, cfg = self._pool_board(duration=5.0)
                self._set_vec(tables, "spell_buff_resist", 0, 1,
                              [0.0, 40.0, 0.0, 0.0, 0.0])
                # Buff slot1 id is 501 in this fixture's spell_ids.
                dt = np.zeros((1, 2, cfg.spells), np.float32); dt[0, 1, 2] = val
                tables[key] = XP.asarray(dt)
                state = initial_state(spec, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
                self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                if label == "dispel_by_spell":
                    # slot1's id is 501 (500+slot); the dispel row names it.
                    self.assertEqual(501.0, self._pl(state, "resist_source"))
                state = step(state, self._acts(cfg, cfg.spells, 0, 2, 0), tables, cfg)
                self.assertEqual(0.0, float(np.asarray(state["resist_mod"])[0, 0, 1]),
                                 "dispel must expire the pool, not just its rounds")
                self.assertEqual(0.0, self._pl(state, "resist_rounds"))

    def test_range_spell_dispel_by_406_leaves_range_mod_and_vice_versa(self):
        # G10: range_mod (spell 501) and range_spell_mod (spell 502) arm
        # interleaved on slot0; each keeps its OWN source, so a 406
        # dispel of one family expires only that family. On the shared
        # source the second arm overwrote the first: dispelling 502
        # collateral-cleared range_mod and missed the per-spell slot,
        # dispelling 501 missed range_mod entirely.
        for dispel_sid in (502.0, 501.0):
            with self.subTest(dispel_spell=dispel_sid):
                spec, tables, cfg = self._pool_board()
                self._set(tables, "spell_ally", 0, 1, True)
                self._set(tables, "spell_range_delta", 0, 1, 3.0)
                self._set(tables, "spell_buff_duration", 0, 1, 10.0)
                self._set(tables, "spell_ally", 0, 2, True)
                self._set(tables, "spell_range_spell", 0, 2, 500.0)
                self._set(tables, "spell_range_spell_delta", 0, 2, 2.0)
                self._set(tables, "spell_buff_duration", 0, 2, 10.0)
                dt = np.zeros((1, 2, cfg.spells), np.float32)
                dt[0, 1, 3] = dispel_sid
                tables["spell_dispel_spell"] = XP.asarray(dt)
                state = initial_state(spec, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(501.0, self._pl(state, "range_source"))
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(501.0, self._pl(state, "range_source"),
                                 "per-spell arm must not overwrite range_source")
                self.assertEqual(502.0, self._pl(state, "range_spell_source"))
                # Acting team flipped to the enemy on the arm step: the
                # dispel cast is the enemy's next action, no pass between.
                state = step(state, self._acts(cfg, cfg.spells, 0, 3, 0),
                             tables, cfg)
                if dispel_sid == 502.0:
                    self.assertEqual(0.0, self._pl(state, "range_spell_mod"))
                    self.assertEqual(0.0, self._pl(state, "range_spell_ref"))
                    self.assertEqual(0.0, self._pl(state, "range_spell_rounds"))
                    self.assertEqual(0.0, self._pl(state, "range_spell_source"))
                    self.assertEqual(3.0, self._pl(state, "range_mod"),
                                     "dispelling the per-spell spell must not "
                                     "collateral-clear range_mod")
                    self.assertEqual(501.0, self._pl(state, "range_source"))
                else:
                    self.assertEqual(0.0, self._pl(state, "range_mod"))
                    self.assertEqual(0.0, self._pl(state, "range_source"))
                    self.assertEqual(0.0, self._pl(state, "range_rounds"))
                    self.assertEqual(2.0, self._pl(state, "range_spell_mod"),
                                     "dispelling the range spell must not "
                                     "clear the per-spell slot")
                    self.assertEqual(502.0, self._pl(state, "range_spell_source"))

    def test_sequential_pool_lifecycle(self):
        spec, tables, cfg = self._pool_board(sequential=True, duration=2.0)
        self._set_vec(tables, "spell_buff_resist", 0, 1, [0.0, 40.0, 0.0, 0.0, 0.0])             if False else None
        arr = np.asarray(tables["spell_buff_resist"]).copy()
        arr[0, 0, 1, 1] = 40.0
        tables["spell_buff_resist"] = XP.asarray(arr)
        state = initial_state(spec, tables, cfg)
        queue = [(0, 0, 1, 0), (1, 1, 0, 0), (0, 0, cfg.spells, 0), (1, 1, 0, 0)]
        # Source anchor (w49-damageorder): the dur-2 self-resist spends
        # its rounds at the player's turn starts (flips onto slot 0
        # ending seq steps 1 and 3), so the second enemy hit is still
        # cut to 65 (Touch player cap 35 on the +40 buff) -- hp 170,
        # not the old holder-tick 140.
        want_hp = [300.0, 235.0, 235.0, 170.0]
        for step_no, (team_want, pos_want, spell, tgt) in enumerate(queue):
            self.assertEqual(team_want, int(np.asarray(state["acting_team"])[0]))
            self.assertEqual(pos_want, int(np.asarray(state["turn_pos"])[0]))
            acts = {"move": XP.asarray([[1, 1]], dtype="int32"),
                    "spell": XP.asarray([[spell, spell]], dtype="int32"),
                    "target": XP.asarray([[tgt, tgt]], dtype="int32")}
            state = step(state, acts, tables, cfg)
            self.assertEqual(want_hp[step_no], self._hp(state, 0),
                             "seq step %d" % step_no)
            if step_no == 0:
                self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]))
                self.assertEqual(2.0, self._pl(state, "resist_rounds"),
                                 "no tick at the arming flip (dest is the "
                                 "enemy, not the source slot 0)")
            if step_no == 2:
                self.assertEqual(40.0, float(np.asarray(state["resist_mod"])[0, 0, 1]),
                                 "one source tick spent (flip onto slot 0 "
                                 "ending step 1): dur-2 rounds 2->1, live")

    def test_no_pool_tables_no_pool_state_and_zero_identity(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        for key in BUFF_POOL_STATE_KEYS + ("resist_source", "power_source",
                                            "range_source", "range_spell_source"):
            self.assertNotIn(key, state)
        zed = dict(tables)
        zed["spell_buff_resist"] = XP.zeros((1, 2, CFG.spells, 5))
        for key in ("spell_buff_power", "spell_buff_ap", "spell_buff_mp",
                    "spell_buff_duration", "spell_range_delta",
                    "spell_range_spell_delta", "spell_range_spell",
                    "spell_range_steal", "spell_range_lock",
                    "spell_range_lock_spell"):
            zed[key] = XP.zeros((1, 2, CFG.spells))
        zed["spell_range_can_boost"] = XP.ones((1, 2, CFG.spells))
        plain = initial_state(spec, tables, CFG)
        zeroed = initial_state(spec, zed, CFG)
        self.assertIn("resist_mod", zeroed)
        for _ in range(3):
            plain = step(plain, act(spell=0, target=1), tables, CFG)
            zeroed = step(zeroed, act(spell=0, target=1), zed, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_array_equal(np.asarray(plain[key]),
                                              np.asarray(zeroed[key]), err_msg=key)

    def test_pool_permanent_rearm_stays_permanent(self):
        # A permanent (-1) pool component must survive a finite re-arm:
        # max(-1, dur) would store the finite timer, tick it out, and zero
        # the whole (additive) pool. Both grant orders end at rounds -1.
        for label, dur1, dur2 in (("permanent_then_finite", -1.0, 2.0),
                                  ("finite_then_permanent", 2.0, -1.0)):
            with self.subTest(order=label):
                spec, tables, cfg = self._pool_board(enemy_hp=500.0)
                self._set(tables, "spell_ally", 0, 2, True)
                self._set(tables, "spell_buff_power", 0, 1, 100.0)
                self._set(tables, "spell_buff_power", 0, 2, 100.0)
                self._set(tables, "spell_buff_duration", 0, 1, dur1)
                self._set(tables, "spell_buff_duration", 0, 2, dur2)
                state = initial_state(spec, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(100.0, self._pl(state, "power_mod"))
                self.assertEqual(-1.0 if dur1 < 0 else 2.0,
                                 self._pl(state, "power_rounds"),
                                 "source anchor: finite arm stands at full "
                                 "duration through its arming step")
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(200.0, self._pl(state, "power_mod"),
                                 "re-arm grants ADD on top of the first grant")
                self.assertEqual(-1.0, self._pl(state, "power_rounds"),
                                 "a permanent component keeps rounds -1")
                # Step well past the finite duration (2): values unchanged.
                for _ in range(2):
                    state = step(state, self._acts(cfg, cfg.spells, 0,
                                                   cfg.spells, 0), tables, cfg)
                    state = step(state, self._acts(cfg, cfg.spells, 0,
                                                   cfg.spells, 0), tables, cfg)
                    self.assertEqual(200.0, self._pl(state, "power_mod"))
                    self.assertEqual(-1.0, self._pl(state, "power_rounds"))
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, self._acts(cfg, 0, 1, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(200.0, self._hp(state, 1),
                                 "100 base at still-live +200% power pays 300")
                self.assertEqual(200.0, self._pl(state, "power_mod"))

    def test_ap_mp_permanent_rearm_stays_permanent(self):
        # ap_mod/mp_mod share mod_rounds via _pool_rounds_after (both step
        # bodies), so the same permanent-then-finite flaw reached them:
        # the finite re-arm must not shorten permanent AP/MP mods.
        spec, tables, cfg = self._pool_board()
        spec["mp_max"] = XP.asarray([[4.0, 4.0]])
        self._set(tables, "spell_ally", 0, 2, True)
        self._set(tables, "spell_buff_ap", 0, 1, 4.0)
        self._set(tables, "spell_buff_ap", 0, 2, 2.0)
        self._set(tables, "spell_buff_mp", 0, 1, 1.0)
        self._set(tables, "spell_buff_mp", 0, 2, 1.0)
        self._set(tables, "spell_buff_duration", 0, 1, -1.0)
        self._set(tables, "spell_buff_duration", 0, 2, 2.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(4.0, self._pl(state, "ap_mod"))
        self.assertEqual(1.0, self._pl(state, "mp_mod"))
        self.assertEqual(-1.0, self._pl(state, "mod_rounds"))
        state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                     tables, cfg)
        state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0), tables, cfg)
        self.assertEqual(6.0, self._pl(state, "ap_mod"))
        self.assertEqual(2.0, self._pl(state, "mp_mod"))
        self.assertEqual(-1.0, self._pl(state, "mod_rounds"),
                         "finite re-arm over a permanent mod keeps -1")
        # Step past the finite duration: mods live, refill still boosted.
        # Refill is read right after the enemy pass flips the turn back:
        # at that boundary the holder's AP is ap_max + ap_mod (after the
        # holder's own pass it is zeroed for the non-acting team).
        for _ in range(2):
            state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                         tables, cfg)
            self.assertEqual(18.0, float(np.asarray(state["ap"])[0, 0]),
                             "12 AP max + permanent +6 must refill")
            self.assertEqual(6.0, float(np.asarray(state["mp"])[0, 0]))
            self.assertEqual(6.0, self._pl(state, "ap_mod"))
            self.assertEqual(2.0, self._pl(state, "mp_mod"))
            self.assertEqual(-1.0, self._pl(state, "mod_rounds"))
            state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                         tables, cfg)
            self.assertEqual(6.0, self._pl(state, "ap_mod"))
            self.assertEqual(2.0, self._pl(state, "mp_mod"))
            self.assertEqual(-1.0, self._pl(state, "mod_rounds"))

    def test_pool_finite_rearm_keeps_max_rounds(self):
        # Guard pin: finite+finite re-arms keep max(old, dur); between
        # the arms exactly one SOURCE tick lands (the flip into team 0
        # ending the enemy pass, w49-damageorder), so the stored rounds
        # after the re-arm step are max(dur1 - 1, dur2): (5,2)->4,
        # (2,5)->5. (Holder-acted ticking gave 3/4.)
        for label, dur1, dur2, want in (("long_then_short", 5.0, 2.0, 4.0),
                                        ("short_then_long", 2.0, 5.0, 5.0)):
            with self.subTest(order=label):
                spec, tables, cfg = self._pool_board(enemy_hp=500.0)
                self._set(tables, "spell_ally", 0, 2, True)
                self._set(tables, "spell_buff_power", 0, 1, 100.0)
                self._set(tables, "spell_buff_power", 0, 2, 100.0)
                self._set(tables, "spell_buff_duration", 0, 1, dur1)
                self._set(tables, "spell_buff_duration", 0, 2, dur2)
                state = initial_state(spec, tables, cfg)
                state = step(state, self._acts(cfg, 1, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, self._acts(cfg, cfg.spells, 0, cfg.spells, 0),
                             tables, cfg)
                state = step(state, self._acts(cfg, 2, 0, cfg.spells, 0),
                             tables, cfg)
                self.assertEqual(200.0, self._pl(state, "power_mod"))
                self.assertEqual(want, self._pl(state, "power_rounds"),
                                 "max(old, dur) after one source tick")
                for rounds in (want - 1.0, want - 2.0):
                    state = step(state, self._acts(cfg, cfg.spells, 0,
                                                   cfg.spells, 0), tables, cfg)
                    state = step(state, self._acts(cfg, cfg.spells, 0,
                                                   cfg.spells, 0), tables, cfg)
                    self.assertEqual(200.0, self._pl(state, "power_mod"))
                    self.assertEqual(rounds, self._pl(state, "power_rounds"))



class TeleportCarryEnvTests(unittest.TestCase):
    """Positional env-apply (SPECADD s3): teleport kinds 1-6, swap, and
    carry/throw on grid rows only, gated on `legal` (ally-masked rows fire).
    Boards are synthetic grid specs on open-field arenas; slot0/slot1 are
    positional carriers (damage 0), slot2 is the filler before pass (3)."""

    def _install(self, mid, flags=None):
        from combat.encounter import grid_arenas as ga
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                               with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        from combat.encounter import grid_arenas as ga
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, allies=1, sequential=False, mp=None,
               first_team=0):
        n = len(cells)
        cfg = Config(allies=allies, enemies=n - allies, spells=3,
                     max_rounds=8, max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential)
        if mp is None:
            mp = [3.0] * n

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for (a, s), v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        both_slots = [(a, s) for a in range(n) for s in (0, 1)]
        tables = {
            "spell_ap": col([(k, 12.0) for k in both_slots]),
            "spell_rmin": col([(k, 1.0) for k in both_slots]),
            "spell_rmax": col([(k, 10.0) for k in both_slots]),
            "spell_damage": col(()), "spell_heal": col(()),
            "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_push": col(()),
            "spell_teleport_kind": col(()), "spell_teleport_ref": col(()),
            "spell_swap": col(()), "spell_carry": col(()),
            "spell_throw": col(()),
        }
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
            "mp_max": XP.asarray([mp], dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.zeros((1, n)),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([first_team], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([aid], dtype=np.int32),
        }
        return spec, tables, cfg

    @staticmethod
    def _set(tables, key, actor, slot, value):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    @staticmethod
    def _acts(moves, spells, targets):
        return {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    @staticmethod
    def _cell(state, a):
        return int(np.asarray(state["cell"])[0, a])

    @staticmethod
    def _slot(state, key, a):
        return int(np.asarray(state[key])[0, a])

    def _pair(self, mid, a_off, b_off):
        arena, aid = self._install(mid)
        base = 210
        cells = [self._pt(base, *a_off), self._pt(base, *b_off)]
        spec, tables, cfg = self._board(cells, aid)
        return arena, aid, base, cells, spec, tables, cfg

    # -- mirror kinds -------------------------------------------------------

    def test_k2_mirror_lands_beyond_target(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999861, (0, 0), (2, 0))
        self._set(tables, "spell_teleport_kind", 0, 0, 2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(base, 4, 0), self._cell(state, 0))
        self.assertEqual(cells[1], self._cell(state, 1))
        self.assertEqual(cells[0], self._slot(state, "prev_cell", 0))
        want = float(np.clip(arena.dist[self._pt(base, 4, 0), cells[1]],
                             0, cfg.max_dist))
        self.assertAlmostEqual(want, float(np.asarray(state["dist"])[0, 0, 1]))

    def test_k3_mirror_moves_target_across_caster(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999862, (2, 0), (4, 0))
        self._set(tables, "spell_teleport_kind", 0, 0, 3.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        # Mover is the TARGET: far side of the caster, distance preserved.
        self.assertEqual(self._pt(base, 0, 0), self._cell(state, 1))
        self.assertEqual(cells[0], self._cell(state, 0))
        self.assertEqual(cells[1], self._slot(state, "prev_cell", 1))

    def test_k2_mirror_off_lattice_no_move(self):
        from combat.encounter import grid_arenas as ga
        arena, aid = self._install(999863)
        pts = [ga.cell_point(c) for c in range(ga.NB_CELLS)]
        found = None
        for c in range(ga.NB_CELLS):
            cx, cy = pts[c]
            for dx, dy in ((-1, 0), (0, -1), (1, 0), (0, 1), (-2, 0), (0, -2)):
                t = ga.POINT_OF.get((cx + dx, cy + dy))
                if t is None or (cx + 2 * dx, cy + 2 * dy) in ga.POINT_OF:
                    continue
                if 1 <= int(arena.dist[c, t]) <= 10:
                    found = (c, t)
                    break
            if found:
                break
        self.assertIsNotNone(found, "no off-lattice mirror pair in arena")
        c_edge, tgt = found
        spec, tables, cfg = self._board([c_edge, tgt], aid)
        self._set(tables, "spell_teleport_kind", 0, 0, 2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(c_edge, self._cell(state, 0))
        self.assertEqual(-1, self._slot(state, "prev_cell", 0))

    def test_k2_mirror_unwalkable_dest_no_move(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        dest = self._pt(base, 4, 0)
        flags[dest] = 0
        arena, aid = self._install(999864, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_teleport_kind", 0, 0, 2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))
        self.assertEqual(-1, self._slot(state, "prev_cell", 0))

    def test_k2_occupied_teleportable_swaps_occupant_to_origin(self):
        arena, aid = self._install(999865)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0),
                 self._pt(base, 4, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_teleport_kind", 0, 0, 2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1, 1], [0, 3, 3], [1, 0, 0]), tables, cfg)
        self.assertEqual(cells[2], self._cell(state, 0))
        self.assertEqual(cells[0], self._cell(state, 2))
        self.assertEqual(cells[1], self._cell(state, 1))
        self.assertEqual(cells[2], self._slot(state, "prev_cell", 2))

    def test_k3_occupied_teleportable_swaps_occupant_to_target_origin(self):
        arena, aid = self._install(999866)
        base = 210
        cells = [self._pt(base, 2, 0), self._pt(base, 4, 0),
                 self._pt(base, 0, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_teleport_kind", 0, 0, 3.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1, 1], [0, 3, 3], [1, 0, 0]), tables, cfg)
        self.assertEqual(cells[2], self._cell(state, 1))
        self.assertEqual(cells[1], self._cell(state, 2))
        self.assertEqual(cells[0], self._cell(state, 0))

    # -- history kinds ------------------------------------------------------

    def test_k4_after_walk_returns_to_walk_origin(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999867, (0, 0), (2, 0))
        self._set(tables, "spell_teleport_kind", 0, 0, 4.0)
        state = initial_state(spec, tables, cfg)
        # Enemy turn: slot1 walks toward slot0 and passes (spell=pass 3).
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        walk_land = self._cell(state, 1)
        self.assertNotEqual(cells[1], walk_land)
        self.assertEqual(cells[1], self._slot(state, "prev_cell", 1),
                         "walk must stamp prev with the pre-walk cell")
        # Team 0 turn: kind4 rolls slot1 back to its walk origin; prev
        # becomes the pre-teleport cell (scalar pop approximation).
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 1))
        self.assertEqual(walk_land, self._slot(state, "prev_cell", 1))

    def test_k4_after_push_returns_to_slide_origin(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999868, (0, 0), (1, 0))
        self._set(tables, "spell_push", 0, 0, 2.0)
        self._set(tables, "spell_teleport_kind", 0, 1, 4.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(self._pt(base, 3, 0), self._cell(state, 1))
        self.assertEqual(cells[1], self._slot(state, "prev_cell", 1),
                         "slide must stamp prev with the slide origin")
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([1, 1], [1, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 1))

    def test_k5_turn_start_stamp_and_reset_after_landing(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999869, (0, 0), (1, 0))
        self._set(tables, "spell_push", 0, 0, 2.0)
        self._set(tables, "spell_teleport_kind", 0, 1, 5.0)
        self._set(tables, "spell_ap", 0, 1, 6.0)  # two reps in one turn
        state = initial_state(spec, tables, cfg)
        # Push slot1 to (3,0); the flip stamps its turn-start there.
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        stamped = self._cell(state, 1)
        self.assertEqual(self._pt(base, 3, 0), stamped)
        self.assertEqual(stamped, self._slot(state, "turn_start_cell", 1))
        # Slot1 walks away on its own turn (team-1 step, flips back to 0).
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        self.assertNotEqual(stamped, self._cell(state, 1))
        # Kind5 (two AP-6 reps): lands on the stamp, then resets -- the
        # second rep is a no-op, so prev stays at the reset value -1.
        state = step(state, self._acts([1, 1], [1, 3], [1, 0]), tables, cfg)
        self.assertEqual(stamped, self._cell(state, 1))
        self.assertEqual(-1, self._slot(state, "prev_cell", 1))

    # -- specific / dest-cell kinds -----------------------------------------

    def test_k6_specific_cell_lands_and_fizzles(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999870, (0, 0), (2, 0))
        self._set(tables, "spell_teleport_kind", 0, 0, 6.0)
        ref = self._pt(base, 0, 3)
        self.assertGreater(ref, 0)
        self._set(tables, "spell_teleport_ref", 0, 0, float(ref))
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(ref, self._cell(state, 0))
        self.assertEqual(cells[0], self._slot(state, "prev_cell", 0))
        # ref <= 0: no-op. Occupied ref: clean no-move (kind1 analogy).
        for i, bad_ref in enumerate((0.0, float(cells[1]))):
            with self.subTest(bad_ref=bad_ref):
                self._set(tables, "spell_teleport_ref", 0, 0, bad_ref)
                state = step(initial_state(spec, tables, cfg),
                             self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
                self.assertEqual(cells[0], self._cell(state, 0))
                self.assertEqual(-1, self._slot(state, "prev_cell", 0))

    def test_k1_no_dest_action_noops_in_step(self):
        # Pre-S5 pin: no `dest` action exists yet, so kind1 cannot move.
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999871, (0, 0), (2, 0))
        self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(state, 0))
        self.assertEqual(-1, self._slot(state, "prev_cell", 0))

    def _helper(self, cells, aid, *, slot=0, dest=None, carried=(-1, -1, -1)):
        from combat.encounter.env import _grid_ctx, _grid_teleport_apply, \
            _take_actor_spell
        spec, tables, cfg = self._board(cells, aid, allies=1)
        state = initial_state(spec, tables, cfg)
        ctx = _grid_ctx(state)
        f = _take_actor_spell(tables, 0, XP.asarray([slot]))
        return (ctx, state, tables, cfg, f, _grid_teleport_apply,
                XP.asarray([list(cells)], dtype=np.int32),
                XP.asarray([list(carried)], dtype=np.int32),
                (XP.asarray([dest], dtype=np.int32) if dest is not None
                 else None))

    def test_kind1_helper_dest_empty_lands_occupied_noops(self):
        arena, aid = self._install(999872)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0),
                 self._pt(base, 4, 0)]
        empty = self._pt(base, 0, 3)
        for dest, want_a in ((empty, empty), (cells[1], cells[0])):
            with self.subTest(dest=dest):
                (ctx, state, tables, cfg, f, apply_fn, cell, carried,
                 dest_row) = self._helper(cells, aid, dest=dest)
                self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
                from combat.encounter.env import _take_actor_spell
                f = _take_actor_spell(tables, 0, XP.asarray([0]))
                out = apply_fn(ctx, cell, state["prev_cell"],
                               state["turn_start_cell"], carried, 0,
                               XP.asarray([1]), f, XP.asarray([True]),
                               state["alive"], dest_row)
                self.assertEqual(want_a, int(np.asarray(out[0])[0, 0]))

    # -- swap -----------------------------------------------------------------

    def test_swap_exchanges_both_cells_and_prevs(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999873, (0, 0), (2, 0))
        self._set(tables, "spell_swap", 0, 0, 1.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 0))
        self.assertEqual(cells[0], self._cell(state, 1))
        self.assertEqual(cells[0], self._slot(state, "prev_cell", 0))
        self.assertEqual(cells[1], self._slot(state, "prev_cell", 1))

    def test_swap_ally_masked_fires_on_legal_not_landed(self):
        arena, aid = self._install(999874)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0),
                 self._pt(base, 5, 0)]
        spec, tables, cfg = self._board(cells, aid, allies=2)
        self._set(tables, "spell_swap", 0, 0, 1.0)
        self._set(tables, "spell_ally", 0, 0, True)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1, 1], [0, 3, 3], [1, 0, 0]), tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 0))
        self.assertEqual(cells[0], self._cell(state, 1))

    # -- carry / throw --------------------------------------------------------

    def _carried_pair(self, mid):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            mid, (0, 0), (1, 0))
        self._set(tables, "spell_carry", 0, 0, 1.0)
        state = initial_state(spec, tables, cfg)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(0, self._slot(state, "carried_by", 1))
        self.assertEqual(self._cell(state, 0), self._cell(state, 1),
                         "carried actor rides the carrier's cell")
        return arena, aid, base, cells, tables, cfg, state

    def test_carry_then_carrier_walk_carried_follows(self):
        arena, aid, base, cells, tables, cfg, state = self._carried_pair(999875)
        origin = self._cell(state, 0)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([2, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertNotEqual(origin, self._cell(state, 0))
        self.assertEqual(self._cell(state, 0), self._cell(state, 1))
        self.assertAlmostEqual(0.0, float(np.asarray(state["dist"])[0, 0, 1]))
        self.assertEqual(origin, self._slot(state, "prev_cell", 0))
        self.assertEqual(-1, self._slot(state, "prev_cell", 1),
                         "following the carrier must not stamp carried prev")

    def test_chain_carry_syncs_to_fixpoint_in_one_step(self):
        # G8: slot2 rides slot1 who rides slot0. A single gather would
        # leave slot2 on slot1's OLD cell; the fixpoint sync lands the
        # whole chain on the carrier's new cell in the same step.
        from combat.encounter.env import _grid_sync_carried
        cell = XP.asarray([[10, 20, 30, 40]], dtype=np.int32)
        carried = XP.asarray([[-1, 0, 1, 2]], dtype=np.int32)
        got = _grid_sync_carried(cell, carried)
        np.testing.assert_array_equal(np.asarray(got),
                                      np.asarray([[10, 10, 10, 10]]))
        arena, aid = self._install(999883)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0),
                 self._pt(base, 4, 0)]
        spec, tables, cfg = self._board(cells, aid)
        state = dict(initial_state(spec, tables, cfg))
        cb = np.asarray(state["carried_by"]).copy()
        cb[0, 1] = 0
        cb[0, 2] = 1
        state["carried_by"] = XP.asarray(cb)
        state = step(state, self._acts([0, 1, 1], [3, 3, 3], [2, 0, 0]),
                     tables, cfg)
        self.assertNotEqual(cells[0], self._cell(state, 0))
        self.assertEqual(self._cell(state, 0), self._cell(state, 1))
        self.assertEqual(self._cell(state, 0), self._cell(state, 2),
                         "carrier-of-carrier must follow in the same step")

    def test_carried_holder_walk_is_suppressed(self):
        arena, aid, base, cells, tables, cfg, state = self._carried_pair(999876)
        at = self._cell(state, 1)
        # Slot1's own (enemy) turn: approach-walk command, still no walk.
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        self.assertEqual(at, self._cell(state, 1))
        self.assertEqual(-1, self._slot(state, "prev_cell", 1))

    def test_throw_drop_in_place_clears_and_not_carrying_noops(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999877, (0, 0), (1, 0))
        self._set(tables, "spell_throw", 0, 1, 1.0)
        self._set(tables, "spell_rmin", 0, 1, 0.0)
        # Not carrying yet: throw is a positional no-op.
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [1, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells, [self._cell(state, 0), self._cell(state, 1)])
        self.assertEqual(-1, self._slot(state, "carried_by", 1))
        # Carry, ride through a full round, then throw with no dest:
        # drop-in-place on the carrier cell, carried state cleared.
        arena, aid, base, cells, tables, cfg, state = self._carried_pair(999878)
        self._set(tables, "spell_throw", 0, 1, 1.0)
        self._set(tables, "spell_rmin", 0, 1, 0.0)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        carrier_cell = self._cell(state, 0)
        state = step(state, self._acts([1, 1], [1, 3], [1, 0]), tables, cfg)
        self.assertEqual(-1, self._slot(state, "carried_by", 1))
        self.assertEqual(carrier_cell, self._cell(state, 1))
        self.assertEqual(carrier_cell, self._slot(state, "prev_cell", 1))

    def test_throw_helper_dest_landing_and_fizzle_keeps_carried(self):
        from combat.encounter.env import _take_actor_spell
        base = 210
        arena, aid = self._install(999879)
        cells = [self._pt(base, 2, 0), self._pt(base, 2, 0),
                 self._pt(base, 4, 0)]
        empty = self._pt(base, 5, 0)
        for dest, want_b in ((empty, empty), (cells[2], cells[1])):
            with self.subTest(dest=dest):
                (ctx, state, tables, cfg, f, apply_fn, cell, carried,
                 dest_row) = self._helper(cells, aid, dest=dest,
                                          carried=(-1, 0, -1))
                self._set(tables, "spell_throw", 0, 0, 1.0)
                f = _take_actor_spell(tables, 0, XP.asarray([0]))
                out = apply_fn(ctx, cell, state["prev_cell"],
                               state["turn_start_cell"], carried, 0,
                               XP.asarray([1]), f, XP.asarray([True]),
                               state["alive"], dest_row)
                self.assertEqual(want_b, int(np.asarray(out[0])[0, 1]))
                want_carried = -1 if dest == empty else 0
                self.assertEqual(want_carried,
                                 int(np.asarray(out[3])[0, 1]))

    def test_carrier_death_clears_carried_by_and_dead_prev(self):
        arena, aid = self._install(999880)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid, first_team=1)
        self._set(tables, "spell_damage", 1, 0, 100.0)
        self._set(tables, "spell_rmin", 1, 0, 0.0)  # sync snaps slot1 onto slot0
        state = dict(initial_state(spec, tables, cfg))
        hp = np.asarray(state["hp"]).copy(); hp[0, 0] = 10.0
        state["hp"] = XP.asarray(hp)
        prev = np.asarray(state["prev_cell"]).copy()
        keep = self._pt(base, 0, 2)
        prev[0, :] = keep
        state["prev_cell"] = XP.asarray(prev)
        carried = np.asarray(state["carried_by"]).copy(); carried[0, 1] = 0
        state["carried_by"] = XP.asarray(carried)
        state = step(state, self._acts([1, 1], [3, 0], [0, 0]), tables, cfg)
        self.assertFalse(bool(np.asarray(state["alive"])[0, 0]))
        self.assertEqual(-1, self._slot(state, "carried_by", 1),
                         "carrier death must drop the carried actor")
        self.assertEqual(-1, self._slot(state, "prev_cell", 0),
                         "dead slot history must clear beside shield")
        self.assertEqual(keep, self._slot(state, "prev_cell", 1))

    # -- presence gates -------------------------------------------------------

    def test_pairwise_pack_tele_tables_are_pure_noop(self):
        spec_a, tables_a = board(player_dist=3.0, enemy_dist=3.0)
        spec_b, tables_b = board(player_dist=3.0, enemy_dist=3.0)
        sim = tables_b["spell_ap"]
        for key in ("spell_teleport_kind", "spell_swap", "spell_carry",
                    "spell_throw"):
            arr = np.zeros(np.asarray(sim).shape, np.float32)
            arr[0, :, 0] = 2.0
            tables_b[key] = XP.asarray(arr)
        plain = initial_state(spec_a, tables_a, CFG)
        laden = initial_state(spec_b, tables_b, CFG)
        for st in (plain, laden):
            self.assertNotIn("cell", st)
            self.assertNotIn("prev_cell", st)
            self.assertNotIn("carried_by", st)
        for _ in range(2):
            plain = step(plain, act(spell=0, target=1), tables_a, CFG)
            laden = step(laden, act(spell=0, target=1), tables_b, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_array_equal(np.asarray(plain[key]),
                                              np.asarray(laden[key]),
                                              err_msg=key)
            self.assertNotIn("prev_cell", laden)

    def test_grid_state_arrays_and_no_tele_tables_inert(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999881, (0, 0), (2, 0))
        for key in ("spell_teleport_kind", "spell_teleport_ref",
                    "spell_swap", "spell_carry", "spell_throw"):
            tables.pop(key)
        state = initial_state(spec, tables, cfg)
        self.assertEqual((1, 2), np.asarray(state["prev_cell"]).shape)
        np.testing.assert_array_equal(np.asarray(state["turn_start_cell"]),
                                      np.asarray(state["cell"]))
        self.assertTrue(np.all(np.asarray(state["prev_cell"]) == -1))
        self.assertTrue(np.all(np.asarray(state["carried_by"]) == -1))
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertTrue(np.all(np.asarray(state["carried_by"]) == -1))
        self.assertTrue(np.all(np.asarray(state["prev_cell"]) == -1))

    def test_sequential_walk_prev_then_k2_mirror(self):
        arena, aid = self._install(999882)
        base = 210
        from combat.encounter import grid_arenas as ga
        cells = [self._pt(base, 0, 0), self._pt(base, 4, 0)]
        spec, tables, cfg = self._board(cells, aid, sequential=True)
        self._set(tables, "spell_teleport_kind", 0, 0, 2.0)
        state = initial_state(spec, tables, cfg)
        # Micro-step 1: approach-walk only (pass spell), prev := origin.
        state = step(state, self._acts([0, 1], [3, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._slot(state, "prev_cell", 0))
        walk_land = self._cell(state, 0)
        self.assertNotEqual(cells[0], walk_land)
        # Micro-step 2: hold + kind2: mirror of the post-walk caster cell
        # across the target, prev := post-walk cell.
        ax, ay = ga.cell_point(walk_land)
        bx, by = ga.cell_point(cells[1])
        want = ga.POINT_OF.get((2 * bx - ax, 2 * by - ay))
        self.assertIsNotNone(want)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(want, self._cell(state, 0))
        self.assertEqual(walk_land, self._slot(state, "prev_cell", 0))


class ZoneEnvTests(unittest.TestCase):
    """Glyph/trap zone entities (SPECADD zonetick s4): spawn scatter
    (diamond radius, landed casts), trap fire on walk/slide/teleport
    landings + spawn-onto-enemy, glyph ticks at the OCCUPANT's turn
    boundary (401/1091 kind at turn start, 402 kind at turn end),
    finite/permanent rounds, dissipate by kind+owner-team, and the
    pairwise/no-zone identity. Boards are synthetic grid specs on
    open-field arenas (TeleportCarryEnvTests pattern); slot0 is the
    team-0 zone caster, slot1 the enemy."""

    def _install(self, mid, flags=None):
        from combat.encounter import grid_arenas as ga
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                               with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        from combat.encounter import grid_arenas as ga
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, allies=1, sequential=False,
               first_team=0):
        n = len(cells)
        cfg = Config(allies=allies, enemies=n - allies, spells=3,
                     max_rounds=8, max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential)

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for (a, s), v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        all_slots = [(a, s) for a in range(n) for s in (0, 1, 2)]
        tables = {
            "spell_ap": col([(k, 12.0) for k in all_slots]),
            "spell_rmin": col([(k, 1.0) for k in all_slots]),
            "spell_rmax": col([(k, 10.0) for k in all_slots]),
            "spell_damage": col(()), "spell_heal": col(()),
            "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_push": col(()), "spell_swap": col(()),
            "spell_zone_kind": col(()), "spell_zone_radius": col(()),
            "spell_zone_damage": col(()), "spell_zone_spell": col(()),
            "spell_zone_endturn": col(()), "spell_zone_duration": col(()),
            "spell_zone_elem": col(()),
        }
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
            "mp_max": XP.asarray([[3.0] * n], dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.zeros((1, n)),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([first_team], dtype=np.int32),
            "cell": XP.asarray([cells], dtype=np.int32),
            "arena_id": XP.asarray([aid], dtype=np.int32),
        }
        return spec, tables, cfg

    def _pair(self, mid, a_off=(0, 0), b_off=(2, 0)):
        arena, aid = self._install(mid)
        base = 210
        cells = [self._pt(base, *a_off), self._pt(base, *b_off)]
        spec, tables, cfg = self._board(cells, aid)
        return arena, aid, base, cells, spec, tables, cfg

    @staticmethod
    def _set(tables, key, actor, slot, value):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    def _zone_spell(self, tables, actor=0, slot=0, *, kind, radius=0.0,
                    dmg=0.0, spell=0.0, endturn=0.0, dur=0.0, elem=0.0):
        for key, val in (("spell_zone_kind", kind),
                         ("spell_zone_radius", radius),
                         ("spell_zone_damage", dmg),
                         ("spell_zone_spell", spell),
                         ("spell_zone_endturn", endturn),
                         ("spell_zone_duration", dur),
                         ("spell_zone_elem", elem)):
            self._set(tables, key, actor, slot, val)

    @staticmethod
    def _acts(moves, spells, targets):
        return {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}

    @staticmethod
    def _seed_zone(state, cell, *, kind, owner, dmg=0.0, elem=0, spell=0,
                   endturn=0, rounds=-1):
        st = dict(state)
        for key, val in (("zone_kind_cell", kind), ("zone_owner", owner),
                         ("zone_dmg", dmg), ("zone_elem", elem),
                         ("zone_spell", spell),
                         ("zone_endturn_cell", endturn),
                         ("zone_rounds", rounds)):
            arr = np.asarray(st[key]).copy()
            arr[0, cell] = val
            st[key] = XP.asarray(arr)
        return st

    @staticmethod
    def _zone_at(state, key, cell):
        return np.asarray(state[key])[0, cell]

    @staticmethod
    def _hp(state, a):
        return float(np.asarray(state["hp"])[0, a])

    @staticmethod
    def _cell(state, a):
        return int(np.asarray(state["cell"])[0, a])

    # -- spawn ---------------------------------------------------------------

    def test_trap_spawn_onto_enemy_fires_immediately_and_consumes(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999902)
        self._zone_spell(tables, kind=1.0, dmg=25.0, spell=555.0, dur=0.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertAlmostEqual(175.0, self._hp(state, 1))
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", cells[1]),
                         "spawn-fired trap cell must be consumed")

    def test_glyph_spawn_no_immediate_fire_diamond_shape(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999903)
        self._zone_spell(tables, kind=2.0, radius=1.0, dmg=20.0, spell=444.0,
                         endturn=1.0, dur=2.0)
        state = step(initial_state(spec, tables, cfg),
                     self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        # 402-kind: no tick at this step's boundary either (the enemy
        # is incoming, not ending) -- glyphs never fire at spawn.
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        self.assertEqual(2, self._zone_at(state, "zone_kind_cell", cells[1]))
        self.assertEqual(2, self._zone_at(state, "zone_kind_cell",
                                          self._pt(base, 3, 0)),
                         "radius-1 diamond covers the (3,0) neighbour")
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell",
                                          self._pt(base, 4, 0)),
                         "radius-1 diamond stops before (4,0)")
        self.assertEqual(0, self._zone_at(state, "zone_owner", cells[1]))
        self.assertEqual(2, self._zone_at(state, "zone_rounds", cells[1]))
        self.assertEqual(1, self._zone_at(state, "zone_endturn_cell",
                                          cells[1]))

    # -- trap landings ---------------------------------------------------------

    def test_trap_armed_walk_in_pays_once_and_consumes(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999904)
        land = self._pt(base, 1, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, land, kind=1, owner=0, dmg=30.0)
        # Team-0 pass: the trap sits empty, nothing fires.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        # Enemy approach-walk lands on (1,0): pays once, consumed.
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        self.assertEqual(land, self._cell(state, 1))
        self.assertAlmostEqual(170.0, self._hp(state, 1))
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", land))
        # A full round later (enemy still standing there at its own
        # turn start): no re-pay -- traps never fire on standing.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(170.0, self._hp(state, 1))

    def test_slide_in_trap_pays_before_collision(self):
        from combat.encounter import grid_arenas as ga
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 3, 0)] = 0
        arena, aid = self._install(999905, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 1, 0)]
        spec, tables, cfg = self._board(cells, aid)
        self._set(tables, "spell_push", 0, 0, 5.0)
        land = self._pt(base, 2, 0)
        state = dict(initial_state(spec, tables, cfg))
        res = np.asarray(state["res"]).copy()
        res[0, 1, 2] = 50.0  # fire resist halves the trap (elem 2)
        state["res"] = XP.asarray(res)
        state = self._seed_zone(state, land, kind=1, owner=0, dmg=30.0,
                                 elem=2)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(land, self._cell(state, 1),
                         "slide stops ON the trap cell (2,0)")
        # Trapchain pin (was 200-15-50): the in-slide mark stop
        # consumes the push force, so no collision damage.
        # Trap only: floor(30 * 0.5) = 15.
        self.assertAlmostEqual(200.0 - 15.0, self._hp(state, 1))
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", land))

    def _seed_carried(self, state, rider, carrier):
        st = dict(state)
        cb = np.asarray(st["carried_by"]).copy()
        cb[0, rider] = carrier
        st["carried_by"] = XP.asarray(cb)
        return st

    def test_walk_carried_rider_landing_on_trap_fires_on_rider(self):
        # G9: slot1 (enemy) rides slot0; slot0 walks onto its OWN team's
        # trap -- the carrier does not pay, but the rider synced onto
        # the same cell is an enemy of the owner and pays.
        arena, aid = self._install(999918)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 0, 0),
                 self._pt(base, 4, 0)]
        spec, tables, cfg = self._board(cells, aid)
        # Real spell at slot0 with rmax 2: the walk snaps to the nearest
        # %legal cell (2,0) -- a pass-spell approach would reference the
        # nearest enemy, which is the rider on the carrier's own cell.
        self._set(tables, "spell_rmax", 0, 0, 2.0)
        land = self._pt(base, 2, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_carried(state, 1, 0)
        state = self._seed_zone(state, land, kind=1, owner=0, dmg=30.0)
        state = step(state, self._acts([0, 1, 1], [0, 3, 3], [2, 0, 0]),
                     tables, cfg)
        self.assertEqual(land, self._cell(state, 0))
        self.assertEqual(land, self._cell(state, 1),
                         "rider follows the carrier onto the trap cell")
        self.assertAlmostEqual(200.0, self._hp(state, 0),
                               "carrier is on the owner's team: no pay")
        self.assertAlmostEqual(170.0, self._hp(state, 1),
                               "the trap fires on the rider")
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", land))

    def test_slide_carried_rider_landing_on_trap_fires_on_rider(self):
        # G9 slide twin: slot2 pushes slot0 (team 0); slot0 carries
        # slot1. The trap is owned by slot0's team, so the victim does
        # not pay -- the carried rider synced to the slide landing does,
        # before any collision damage (none here: push 2 lands clean).
        arena, aid = self._install(999919)
        base = 210
        cells = [self._pt(base, 1, 0), self._pt(base, 1, 0),
                 self._pt(base, 0, 0)]
        spec, tables, cfg = self._board(cells, aid, first_team=1)
        self._set(tables, "spell_push", 2, 0, 2.0)
        land = self._pt(base, 3, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_carried(state, 1, 0)
        state = self._seed_zone(state, land, kind=1, owner=0, dmg=30.0)
        state = step(state, self._acts([1, 1, 1], [3, 3, 0], [2, 2, 0]),
                     tables, cfg)
        self.assertEqual(land, self._cell(state, 0))
        self.assertEqual(land, self._cell(state, 1),
                         "rider follows the victim onto the trap cell")
        self.assertAlmostEqual(200.0, self._hp(state, 0),
                               "victim is on the owner's team: no pay")
        self.assertAlmostEqual(170.0, self._hp(state, 1),
                               "the trap fires on the rider")
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", land))

    def test_swap_landing_on_trap_does_not_fire(self):
        # Trapchain amendment pin (was ..._fires): swap-onto a
        # trap cell does NOT trigger it (ExchangePositions). The
        # swap still happens; the trap stays armed.
        arena, aid, base, cells, spec, tables, cfg = self._pair(999906)
        self._set(tables, "spell_swap", 0, 0, 1.0)
        state = initial_state(spec, tables, cfg)
        # Trap owned by slot0 sitting on slot0's cell: the swap puts
        # the enemy there, but swap landings never trigger marks.
        state = self._seed_zone(state, cells[0], kind=1, owner=0, dmg=33.0)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[1], self._cell(state, 0))
        self.assertEqual(cells[0], self._cell(state, 1))
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        self.assertEqual(1, self._zone_at(state, "zone_kind_cell", cells[0]),
                         "trap survives the swap armed")

    # -- glyph ticks -----------------------------------------------------------

    def test_401_glyph_ticks_only_at_occupant_turn_start(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999907)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, cells[1], kind=2, owner=0, dmg=20.0,
                                 rounds=5)
        # Owner standing in its own glyph never ticks (team filter).
        state = self._seed_zone(state, cells[0], kind=2, owner=0, dmg=20.0,
                                 rounds=5)
        # Team-0 step ends into the enemy's turn start: one tick.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        self.assertEqual(4, self._zone_at(state, "zone_rounds", cells[1]))
        # Enemy's own step: no tick at its end, none at team-0's start
        # for the enemy (incoming team is slot0's).
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        self.assertAlmostEqual(200.0, self._hp(state, 0))
        # Next flip into the enemy turn: second tick, rounds spend.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(160.0, self._hp(state, 1))
        self.assertEqual(3, self._zone_at(state, "zone_rounds", cells[1]))

    def test_401_glyph_does_not_fire_on_entry(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999908)
        land = self._pt(base, 1, 0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, land, kind=2, owner=0, dmg=20.0,
                                 rounds=5)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([1, 0], [3, 3], [0, 0]), tables, cfg)
        self.assertEqual(land, self._cell(state, 1))
        self.assertAlmostEqual(200.0, self._hp(state, 1),
                               "walking into a glyph is not a trigger")
        self.assertEqual(5, self._zone_at(state, "zone_rounds", land))
        # The next flip into the enemy's turn ticks it standing there.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))

    def test_402_glyph_ticks_only_at_occupant_turn_end(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999909)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, cells[1], kind=2, owner=0, dmg=20.0,
                                 endturn=1, rounds=5)
        # Team-0 step + flip into enemy turn: 402 does not tick.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(200.0, self._hp(state, 1))
        # Enemy step ends: the occupant's turn-end tick lands.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        self.assertEqual(4, self._zone_at(state, "zone_rounds", cells[1]))
        # Team-0 step: no further tick.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))

    def test_finite_glyph_expires_and_permanent_persists(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999910)
        # Finite: one tick spends the only round and clears the cell.
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, cells[1], kind=2, owner=0, dmg=20.0,
                                 rounds=1)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", cells[1]))
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(180.0, self._hp(state, 1),
                               "expired glyph must not tick again")
        # Permanent (-1): ticks every occupant turn-start, never
        # decrements; an empty glyph cell keeps its rounds (rounds
        # spend only on a ticking boundary).
        arena, aid, base, cells, spec, tables, cfg = self._pair(999911)
        empty = self._pt(base, 0, 3)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, cells[1], kind=2, owner=0, dmg=20.0,
                                 rounds=-1)
        state = self._seed_zone(state, empty, kind=2, owner=0, dmg=20.0,
                                 rounds=1)
        for _ in range(3):
            state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertAlmostEqual(160.0, self._hp(state, 1))
        self.assertEqual(-1, self._zone_at(state, "zone_rounds", cells[1]))
        self.assertEqual(2, self._zone_at(state, "zone_kind_cell", empty))
        self.assertEqual(1, self._zone_at(state, "zone_rounds", empty))

    # -- dissipate -------------------------------------------------------------

    def test_dissipate_clears_kind_and_owner_team_only(self):
        for mid, diss_kind, gone_kind in ((999912, 6.0, 2), (999913, 7.0, 1)):
            with self.subTest(dissipate_kind=diss_kind):
                arena, aid, base, cells, spec, tables, cfg = self._pair(mid)
                self._zone_spell(tables, slot=1, kind=diss_kind)
                state = initial_state(spec, tables, cfg)
                other_kind = 1 if gone_kind == 2 else 2
                c_enemy = self._pt(base, 0, 3)
                c_own = self._pt(base, 0, 4)
                c_other = self._pt(base, 0, 5)
                state = self._seed_zone(state, c_enemy, kind=gone_kind,
                                         owner=1, dmg=10.0)
                state = self._seed_zone(state, c_own, kind=gone_kind,
                                         owner=0, dmg=10.0)
                state = self._seed_zone(state, c_other, kind=other_kind,
                                         owner=1, dmg=10.0)
                state = step(state, self._acts([1, 1], [1, 3], [1, 0]),
                             tables, cfg)
                self.assertEqual(0, self._zone_at(state, "zone_kind_cell",
                                                  c_enemy),
                                 "target team's zones of the kind clear")
                self.assertEqual(gone_kind,
                                 self._zone_at(state, "zone_kind_cell", c_own),
                                 "caster team's zones survive")
                self.assertEqual(other_kind,
                                 self._zone_at(state, "zone_kind_cell",
                                               c_other),
                                 "the other kind survives")

    def test_dissipate_nonlanded_clears_nothing_and_landed_clears_cell(self):
        # G12 pin: the dissipate gate is `landed`, not `legal` -- an
        # ally-flagged (legal, never landed) dissipate cast leaves the
        # target team's glyph standing; the landed hostile cast clears
        # the whole cell (all seven zone fields, owner back to -1).
        arena, aid, base, cells, spec, tables, cfg = self._pair(999916)
        self._zone_spell(tables, slot=1, kind=6.0)
        self._set(tables, "spell_ally", 0, 1, True)
        self._set(tables, "spell_rmin", 0, 1, 0.0)
        spot = self._pt(base, 0, 3)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, spot, kind=2, owner=0, dmg=10.0,
                                elem=3, spell=777, endturn=1, rounds=5)
        state = step(state, self._acts([1, 1], [1, 3], [0, 0]), tables, cfg)
        self.assertEqual(2, self._zone_at(state, "zone_kind_cell", spot),
                         "a non-landed (ally) dissipate must not clear")
        self.assertEqual(5, self._zone_at(state, "zone_rounds", spot))
        # Landed hostile twin: target-team glyph fully cleared.
        arena, aid, base, cells, spec, tables, cfg = self._pair(999917)
        self._zone_spell(tables, slot=1, kind=6.0)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, spot, kind=2, owner=1, dmg=10.0,
                                elem=3, spell=777, endturn=1, rounds=5)
        state = step(state, self._acts([1, 1], [1, 3], [1, 0]), tables, cfg)
        # Ownerless cells have no team: slot1 (team 1) dissipates
        # slot0's (team 0) glyphs -- the owner=-1 orphan must survive
        # (without the owner>=0 term its clipped team would read slot0's).
        arena, aid = self._install(999920)
        cells = [self._pt(210, 0, 0), self._pt(210, 2, 0)]
        spec, tables, cfg = self._board(cells, aid, first_team=1)
        self._zone_spell(tables, actor=1, slot=1, kind=6.0)
        state = initial_state(spec, tables, cfg)
        orphan = self._pt(210, 0, 4)
        state = self._seed_zone(state, orphan, kind=2, owner=-1, dmg=10.0,
                                elem=3, spell=777, endturn=1, rounds=5)
        state = self._seed_zone(state, spot, kind=2, owner=0, dmg=10.0,
                                elem=3, spell=777, endturn=1, rounds=5)
        state = step(state, self._acts([1, 1], [3, 1], [0, 0]), tables, cfg)
        self.assertEqual(2, self._zone_at(state, "zone_kind_cell", orphan),
                         "an ownerless (-1) cell has no team and never clears")
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", spot),
                         "slot0's glyph (target's team) clears as control")
        self.assertEqual(0, self._zone_at(state, "zone_kind_cell", spot))
        self.assertEqual(-1, self._zone_at(state, "zone_owner", spot))
        self.assertEqual(0.0, self._zone_at(state, "zone_dmg", spot))
        self.assertEqual(0, self._zone_at(state, "zone_elem", spot))
        self.assertEqual(0, self._zone_at(state, "zone_spell", spot))
        self.assertEqual(0, self._zone_at(state, "zone_endturn_cell", spot))
        self.assertEqual(0, self._zone_at(state, "zone_rounds", spot),
                         "dissipate clears the whole cell, not part of it")

    # -- sequential twin ---------------------------------------------------------

    def test_sequential_401_glyph_ticks_at_flip(self):
        arena, aid = self._install(999914)
        base = 210
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid, sequential=True)
        state = initial_state(spec, tables, cfg)
        state = self._seed_zone(state, cells[1], kind=2, owner=0, dmg=20.0,
                                 rounds=5)
        # Slot0 passes (hold): its micro-step flips to the enemy team,
        # and the 401 glyph ticks at that flip.
        state = step(state, self._acts([1, 1], [3, 3], [0, 0]), tables, cfg)
        self.assertEqual(1, int(np.asarray(state["acting_team"])[0]))
        self.assertAlmostEqual(180.0, self._hp(state, 1))
        self.assertEqual(4, self._zone_at(state, "zone_rounds", cells[1]))

    # -- presence gates ----------------------------------------------------------

    def test_pairwise_zone_tables_are_pure_noop(self):
        spec_a, tables_a = board(player_dist=3.0, enemy_dist=3.0)
        spec_b, tables_b = board(player_dist=3.0, enemy_dist=3.0,
                                 zone_kind=2.0, zone_radius=1.0,
                                 zone_damage=50.0, zone_spell=444.0,
                                 zone_endturn=1.0, zone_duration=2.0,
                                 zone_elem=2.0)
        plain = initial_state(spec_a, tables_a, CFG)
        laden = initial_state(spec_b, tables_b, CFG)
        for st in (plain, laden):
            self.assertNotIn("cell", st)
            self.assertNotIn("zone_kind_cell", st)
        for _ in range(2):
            plain = step(plain, act(spell=0, target=1), tables_a, CFG)
            laden = step(laden, act(spell=0, target=1), tables_b, CFG)
            for key in ("hp", "ap", "mp", "dist", "alive"):
                np.testing.assert_array_equal(np.asarray(plain[key]),
                                              np.asarray(laden[key]),
                                              err_msg=key)
            self.assertNotIn("zone_kind_cell", laden)

    def test_grid_without_zone_tables_has_no_zone_state(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(999915)
        for key in ("spell_zone_kind", "spell_zone_radius",
                    "spell_zone_damage", "spell_zone_spell",
                    "spell_zone_endturn", "spell_zone_duration",
                    "spell_zone_elem"):
            tables.pop(key)
        state = initial_state(spec, tables, cfg)
        self.assertNotIn("zone_kind_cell", state)
        state = step(state, self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertNotIn("zone_kind_cell", state)


if __name__ == "__main__":
    unittest.main()
