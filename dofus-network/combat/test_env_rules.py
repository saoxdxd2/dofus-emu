"""The boss-rule layer of the encounter env, witnessed by stepping it.

`notes/boss_rules_contract.md` fixes the codes and the per-kind physics. Every case here
pins a concrete number that a plausible bug moves: a rule that is declared but never read,
a window that never opens or never closes, a strip that is applied but not stacked, a
punish that lands on the wrong body, a boundary effect that fires one team too early.

The no-rule board also carries a captured trajectory from the environment before this
layer existed. That test is the parity gate: a corpus without `rule_kind` must reproduce
the old fight bit for bit, including the observation width.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, RULE_INDEX, RULE_KINDS, TRIGGER_INDEX,
                                  TRIGGERS, initial_state, observe, step)
from combat.test_env_math import CFG as LEGACY_CFG
from combat.test_env_math import actions as legacy_actions
from combat.test_env_math import fixture as legacy_fixture

# One ally, one boss: the smallest board on which a rule aimed at the boss and a rule
# that punishes the player team are both visible.
CFG2 = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
              casts_per_turn=4)
# Two allies, one boss: bodyguard redirect and heal_punish need a second body on the
# player team.
CFG_2V1 = Config(allies=2, enemies=1, spells=2, max_rounds=16, max_dist=12,
                 casts_per_turn=4)
# One ally, two bosses: revive needs a dead body on the boss team.
CFG_1V2 = Config(allies=1, enemies=2, spells=2, max_rounds=16, max_dist=12,
                 casts_per_turn=4)

BASE_FIELDS = {"ap": "spell_ap", "rmin": "spell_rmin", "rmax": "spell_rmax",
               "damage": "spell_damage", "heal": "spell_heal",
               "element": "spell_element", "ally": "spell_ally"}
OPT_FIELDS = {"kill": "spell_kill", "push": "spell_push",
              "ap_delta": "spell_ap_delta", "mp_delta": "spell_mp_delta",
              "duration": "spell_duration", "bodies": "spell_summon_bodies",
              "summon_hp": "spell_summon_hp", "summon_damage": "spell_summon_damage"}


def _row(values, dtype="float32"):
    return XP.asarray([values], dtype=dtype)


def make(cfg, hp, *, max_hp=None, ap_max=None, mp_max=None, res=None, dist=None,
         initiative=None, alive=None, first_team=0, kits=None, rule=None,
         power=None, force_summons=False):
    """Build a one-sample spec and tables.

    ``kits`` maps actor index to a per-spell list of dicts; a dict key is either a base
    field (``ap``, ``damage``, ``ally`` ...) or an optional mechanic column
    (``push``, ``mp_delta``, ``bodies`` ...). ``rule`` maps actor index to
    ``(kind, p1, p2, p3)`` where kind/p1 may be names from the contract.
    """
    n = cfg.n_actors
    s = cfg.spells + 1
    hp = list(hp)
    max_hp = list(max_hp if max_hp is not None else hp)
    ap_max = list(ap_max if ap_max is not None else [12.0] * n)
    mp_max = list(mp_max if mp_max is not None else [6.0] * n)
    res = res if res is not None else [[0.0] * 5 for _ in range(n)]
    dist = list(dist if dist is not None else [5.0] * n)
    initiative = list(initiative if initiative is not None else range(n))
    alive = list(alive if alive is not None else [1.0] * n)
    power = list(power if power is not None else [0.0] * n)
    kits = kits or {}

    used = set()
    for slots in kits.values():
        for kit in slots:
            used.update(k for k in kit if k in OPT_FIELDS)
    if force_summons:
        used.update({"bodies", "summon_hp", "summon_damage"})

    tables = {name: [[0.0] * s for _ in range(n)] for name in BASE_FIELDS.values()}
    for name in used:
        tables[OPT_FIELDS[name]] = [[0.0] * s for _ in range(n)]

    for actor, slots in kits.items():
        for slot, kit in enumerate(slots):
            for key, value in kit.items():
                tables[BASE_FIELDS.get(key) or OPT_FIELDS[key]][actor][slot] = value

    spec = {
        "hp": _row(hp), "max_hp": _row(max_hp), "ap_max": _row(ap_max),
        "mp_max": _row(mp_max), "power": _row(power), "res": XP.asarray([res], dtype="float32"),
        "dist": _row(dist), "initiative": _row(initiative, "int32"),
        "alive": _row(alive), "first_team": XP.asarray([first_team], dtype="int32"),
    }
    if rule is not None:
        kinds = [0] * n
        p1 = [0.0] * n
        p2 = [0.0] * n
        p3 = [0.0] * n
        for actor, values in rule.items():
            kind, a, b, c = values
            if isinstance(kind, str):
                kind = RULE_INDEX[kind]
            if isinstance(a, str):
                a = TRIGGER_INDEX[a]
            kinds[actor], p1[actor], p2[actor], p3[actor] = kind, a, b, c
        spec["rule_kind"] = _row(kinds, "int32")
        spec["rule_p1"] = _row(p1)
        spec["rule_p2"] = _row(p2)
        spec["rule_p3"] = _row(p3)

    typed = {}
    for name, table in tables.items():
        dtype = "bool" if name in ("spell_ally", "spell_kill") else (
            "int32" if name == "spell_element" else "float32")
        typed[name] = XP.asarray([table], dtype=dtype)
    return spec, typed


def acts(cfg, spells, targets=None, moves=None):
    n = cfg.n_actors
    targets = list(targets if targets is not None else [0] * n)
    moves = list(moves if moves is not None else [1] * n)
    return {"move": XP.asarray([moves], dtype="int32"),
            "spell": XP.asarray([spells], dtype="int32"),
            "target": XP.asarray([targets], dtype="int32")}


def player_turn(state, tables, cfg, spell, target=1, move=1):
    spells = [cfg.spells] * cfg.n_actors
    spells[0] = spell
    return step(state, acts(cfg, spells, targets=[target] + [0] * (cfg.n_actors - 1),
                            moves=[move] + [1] * (cfg.n_actors - 1)), tables, cfg)


def pass_turn(state, tables, cfg):
    return step(state, acts(cfg, [cfg.spells] * cfg.n_actors), tables, cfg)


def boss_turn(state, tables, cfg, spell, target=0):
    spells = [cfg.spells] * cfg.n_actors
    spells[1] = spell
    return step(state, acts(cfg, spells, targets=[target] + [0] * (cfg.n_actors - 1),
                            moves=[1] * cfg.n_actors), tables, cfg)


def hp_of(state, actor):
    return float(np.asarray(state["hp"])[0, actor])


class ParityTests(unittest.TestCase):
    """No-rule boards are the old fight, bit for bit.

    The numbers below were captured by running this exact board through the environment
    before the rule layer existed (two steps on the `test_env_math.fixture` board with a
    five-column resistance row so `observe` is defined).
    """

    def test_two_steps_and_observation_match_the_pre_rule_trajectory(self):
        spec, tables = legacy_fixture()
        spec["res"] = XP.asarray([[[0.0] * 5, [0.0] * 5, [0.0] * 5]], dtype="float32")
        state = initial_state(spec, tables, LEGACY_CFG)
        s1 = step(state, legacy_actions(0, 1), tables, LEGACY_CFG)
        spells = [LEGACY_CFG.spells] * LEGACY_CFG.n_actors
        s2 = step(s1, acts(LEGACY_CFG, spells), tables, LEGACY_CFG)

        self.assertEqual(np.asarray(s2["hp"]).tolist(), [[100.0, 40.0, 60.0]])
        self.assertEqual(np.asarray(s2["ap"]).tolist(), [[12.0, 0.0, 0.0]])
        self.assertEqual(np.asarray(s2["mp"]).tolist(), [[6.0, 0.0, 0.0]])
        # State dist is the pairwise [B, N, N] matrix; on this legacy scalar
        # board every row is constant at its actor's scalar (all 5.0 here).
        self.assertEqual(np.asarray(s2["dist"]).tolist(),
                         [[[5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]])
        self.assertEqual(np.asarray(s2["acting_team"]).tolist(), [0])
        self.assertEqual(np.asarray(s2["round"]).tolist(), [1])
        self.assertEqual(np.asarray(s2["winner"]).tolist(), [-1])

        obs, glob, _ = observe(s2, tables, LEGACY_CFG)
        self.assertEqual(tuple(obs.shape), (1, 3, 40))
        self.assertEqual(tuple(glob.shape), (1, 9))
        # The literals below were captured under a float64-promoting backend:
        # the four spell log features are float32(log1p) / float64(log 301|61)
        # there, while the gate's JAX (x64 off) keeps the division float32.
        # The two differ by at most one float32 ulp (max 1.97e-08 here, and
        # float32(pin) == actual for every differing entry), so obs/glob are
        # compared to 1e-6 -- still ~1000x tighter than any semantic move
        # (one damage point moves a log feature by ~3e-3). The state
        # trajectory above stays exact assertEqual.
        np.testing.assert_allclose(
            np.asarray(obs)[0, 0],
            np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 0.4166666567325592, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.4166666567325592,
                        0.0833333358168602, 1.0, 0.4201592793750999, 0.0, 0.0,
                        0.0, 0.267245443378041, 0.0, 1.6666666269302368,
                        0.0833333358168602, 1.0, 0.6889345843032159, 0.0, 0.0,
                        0.0, 0.30474372950996303, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0]),
            rtol=1e-6, atol=1e-6)
        # Their mean hp_ratio reads effective ceilings under erosion:
        # actor 1 took 20 damage (eroded 2, eff 98) -> 40/98, actor 2
        # untouched at 60/100; (0.40816328 + 0.6) / 2.
        np.testing.assert_allclose(
            np.asarray(glob)[0],
            np.asarray([1.0, 1.0, 0.0625, 1.0, 0.504081666469574,
                        0.4166666567325592,
                        0.4166666567325592, 1.0, 0.0]),
            rtol=1e-6, atol=1e-6)

    def test_a_zero_rule_column_plays_out_the_same_fight(self):
        # The contract states absent == all zeros == old fight. A board that carries the
        # columns but declares `none` everywhere must still land on the same numbers,
        # including the observation body before the appended rule block.
        spec, tables = legacy_fixture()
        spec["res"] = XP.asarray([[[0.0] * 5, [0.0] * 5, [0.0] * 5]], dtype="float32")
        plain = initial_state(spec, tables, LEGACY_CFG)
        plain = step(plain, legacy_actions(0, 1), tables, LEGACY_CFG)
        plain = step(plain, acts(LEGACY_CFG, [LEGACY_CFG.spells] * LEGACY_CFG.n_actors),
                     tables, LEGACY_CFG)

        zeroed = dict(spec)
        n = LEGACY_CFG.n_actors
        zeroed["rule_kind"] = XP.asarray([[0] * n], dtype="int32")
        zeroed["rule_p1"] = XP.asarray([[0.0] * n], dtype="float32")
        zeroed["rule_p2"] = XP.asarray([[0.0] * n], dtype="float32")
        zeroed["rule_p3"] = XP.asarray([[0.0] * n], dtype="float32")
        ruled = initial_state(zeroed, tables, LEGACY_CFG)
        ruled = step(ruled, legacy_actions(0, 1), tables, LEGACY_CFG)
        ruled = step(ruled, acts(LEGACY_CFG, [LEGACY_CFG.spells] * LEGACY_CFG.n_actors),
                     tables, LEGACY_CFG)

        for key in ("hp", "ap", "mp", "dist", "alive", "round", "winner", "done"):
            np.testing.assert_array_equal(np.asarray(ruled[key]), np.asarray(plain[key]),
                                          err_msg=key)
        # The rule bookkeeping exists and is inert.
        for key in ("rule_window", "rule_progress", "strip_rounds", "ap_spent"):
            np.testing.assert_array_equal(np.asarray(ruled[key]), 0.0, err_msg=key)
        np.testing.assert_array_equal(np.asarray(ruled["res_strip"]), 0.0)

    def test_codes_are_the_contract_order(self):
        self.assertEqual(RULE_KINDS[0], "none")
        self.assertEqual(RULE_KINDS[1], "invuln_trigger")
        self.assertEqual(RULE_KINDS[15], "damage_aura")
        self.assertEqual(TRIGGERS[0], "none")
        self.assertEqual(TRIGGERS[10], "weapon_hit")


class ObservationTests(unittest.TestCase):
    def test_rule_block_is_appended_only_when_the_state_carries_it(self):
        cfg = CFG2
        plain_spec, plain_tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]})
        plain = initial_state(plain_spec, plain_tables, cfg)
        plain_obs, plain_glob, _ = observe(plain, plain_tables, cfg)
        self.assertEqual(tuple(plain_obs.shape), (1, 2, 13 + 3 * 9))
        self.assertEqual(tuple(plain_glob.shape), (1, 9))

        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("bodyguard", 0.5, 0, 0)})
        state = initial_state(spec, tables, cfg)
        obs, glob, _ = observe(state, tables, cfg)
        # 16 one-hot + window/8 + progress/8 = 18 per actor, 4 globals.
        self.assertEqual(tuple(obs.shape), (1, 2, 13 + 18 + 3 * 9))
        self.assertEqual(tuple(glob.shape), (1, 13))
        self.assertEqual(float(np.asarray(obs)[0, 1, 13 + RULE_INDEX["bodyguard"]]), 1.0)
        self.assertEqual(float(np.asarray(obs)[0, 0, 13 + RULE_INDEX["bodyguard"]]), 0.0)
        np.testing.assert_array_equal(np.asarray(glob)[0, -4:].astype(np.float32),
                                      np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32))


class InvulnTriggerTests(unittest.TestCase):
    def test_window_closed_blocks_damage_trigger_opens_it_and_it_expires(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 5, "element": 0,
                       "mp_delta": -1},
                      {"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("invuln_trigger", "mp_drain", 2, 0)})
        state = initial_state(spec, tables, cfg)

        # Turn 1, mp-drain spell: the first cast is inside the closed window (0 damage) and
        # opens it; the second cast lands because the window is now open.
        s1 = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(s1, 1), 95.0, "the window did not open inside the turn")
        self.assertEqual(float(np.asarray(s1["rule_window"])[0, 1]), 1.0,
                         "the window did not tick down at the boss turn start")

        s2 = pass_turn(s1, tables, cfg)          # boss turn
        s3 = player_turn(s2, tables, cfg, 1)     # damage spell, window still open
        self.assertEqual(hp_of(s3, 1), 75.0)
        self.assertEqual(float(np.asarray(s3["rule_window"])[0, 1]), 0.0)

        s4 = pass_turn(s3, tables, cfg)
        s5 = player_turn(s4, tables, cfg, 1)     # window expired, no trigger on this spell
        self.assertEqual(hp_of(s5, 1), 75.0,
                         "damage landed through an expired window")


class FlatReductionTests(unittest.TestCase):
    def test_flat_reduction_is_subtracted_before_resistance(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            res=[[0.0] * 5, [20.0] * 5],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("flat_reduction", 6, 0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # (10 - 6) = 4 raw, then the 20% resistance -> floor(4 * 0.80) = 3 per cast.
        self.assertEqual(hp_of(after, 1), 94.0)


class ReflectTests(unittest.TestCase):
    def test_reflect_returns_the_damage_taken_to_the_caster(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("reflect", 3, 1.0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(after, 1), 80.0)
        self.assertEqual(hp_of(after, 0), 80.0)


class HealOnHitTests(unittest.TestCase):
    def test_heal_on_hit_converts_damage_into_its_own_heal(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 500.0], max_hp=[100.0, 1000.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("heal_on_hit", 1, 40, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # Both casts are converted: 500 + 2*40 = 580, and no damage was taken.
        self.assertEqual(hp_of(after, 1), 580.0)


class ApSpendDeathTests(unittest.TestCase):
    def test_spending_ap_on_the_first_round_kills_the_actor(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("ap_spend_death", 1, 0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(after, 0), 0.0)
        self.assertFalse(bool(np.asarray(after["alive"])[0, 0]))

        # Non-vacuity: a pass spends nothing, so the same rule leaves the actor alive.
        spec2, tables2 = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("ap_spend_death", 1, 0, 0)})
        state2 = initial_state(spec2, tables2, cfg)
        after2 = pass_turn(state2, tables2, cfg)
        self.assertEqual(hp_of(after2, 0), 100.0)


class ResStripPushTests(unittest.TestCase):
    def test_each_push_strips_all_resistances_and_stacks(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0,
                       "push": 2}]},
            rule={1: ("res_strip_push", 0.5, 2, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # Cast 1: 10 at 0% res, strip -50. Cast 2: 10 at -50% res -> 15.
        self.assertEqual(hp_of(after, 1), 75.0)
        self.assertEqual(float(np.asarray(after["res_strip"])[0, 1, 0]), 100.0)


class ResStripElementTests(unittest.TestCase):
    def test_positive_strip_lowers_the_hit_element_only(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("res_strip_element", 0.35, 2, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # 10 at 0%, then 10 at -35% -> 13. The other elements are untouched.
        self.assertEqual(hp_of(after, 1), 77.0)
        self.assertEqual(float(np.asarray(after["res_strip"])[0, 1, 0]), 70.0)
        self.assertEqual(float(np.asarray(after["res_strip"])[0, 1, 1]), 0.0)

    def test_negative_strip_raises_resistance(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("res_strip_element", -0.5, 2, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # 10 at 0%, then 10 at +50% -> 5.
        self.assertEqual(hp_of(after, 1), 85.0)
        self.assertEqual(float(np.asarray(after["res_strip"])[0, 1, 0]), -100.0)


class PhaseDamageTests(unittest.TestCase):
    def test_low_hp_boss_hits_harder(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 30, "element": 0}],
                  1: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("phase_damage", 0.5, 1.5, 0)})
        state = initial_state(spec, tables, cfg)
        after_player = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(after_player, 1), 40.0)   # 2 * 30
        after_boss = boss_turn(after_player, tables, cfg, 0)
        # hp ratio 0.4 < 0.5: 10 * 1.5 = 15 (a missing phase leaves 10).
        self.assertEqual(hp_of(after_boss, 0), 85.0)


class BodyguardTests(unittest.TestCase):
    def test_damage_is_redirected_to_the_highest_hp_enemy(self):
        cfg = CFG_2V1
        spec, tables = make(
            cfg, hp=[100.0, 200.0, 100.0], ap_max=[12.0, 6.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={2: ("bodyguard", 1.0, 0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0, target=2)
        self.assertEqual(hp_of(after, 2), 100.0, "the guarded actor took the damage")
        self.assertEqual(hp_of(after, 1), 180.0, "the redirect missed the highest-HP enemy")


class ReviveTests(unittest.TestCase):
    def test_a_dead_boss_comes_back_at_the_configured_fraction(self):
        cfg = CFG_1V2
        spec, tables = make(
            cfg, hp=[100.0, 40.0, 100.0], max_hp=[100.0, 100.0, 100.0],
            ap_max=[12.0, 5.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 30, "element": 0}]},
            rule={1: ("revive", 1, 0.2, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0, target=1)
        # 40 HP, two casts of 30: dead, then the boss turn start revives at 20%.
        # Per-hit erosion books 10% of each 30 (6 total), so the revive
        # fraction reads the effective ceiling 94: 20% of 94 = 18.8.
        self.assertAlmostEqual(hp_of(after, 1), 18.8, places=5)
        self.assertTrue(bool(np.asarray(after["alive"])[0, 1]))


class HealPunishTests(unittest.TestCase):
    def test_healing_next_to_the_boss_damages_the_healee(self):
        cfg = CFG_2V1
        spec, tables = make(
            cfg, hp=[100.0, 50.0, 100.0], max_hp=[100.0, 100.0, 100.0],
            ap_max=[12.0, 6.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "heal": 10, "ally": True}]},
            rule={2: ("heal_punish", 0.1, 0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0, target=1)
        # Each cast heals 10 and punishes 0.1 * 100 = 10: the healee stays at 50.
        self.assertEqual(hp_of(after, 1), 50.0)


class SummonVulnTests(unittest.TestCase):
    def test_bodies_on_the_board_open_the_window(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "bodies": 2, "summon_hp": 50,
                       "summon_damage": 0},
                      {"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("summon_vuln", 4, 2, 0)}, force_summons=True)
        state = initial_state(spec, tables, cfg)

        # Without bodies the same attack is inside the closed window.
        spec0, tables0 = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "bodies": 2, "summon_hp": 50,
                       "summon_damage": 0},
                      {"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("summon_vuln", 4, 2, 0)}, force_summons=True)
        state0 = initial_state(spec0, tables0, cfg)
        closed = player_turn(state0, tables0, cfg, 1)
        self.assertEqual(hp_of(closed, 1), 100.0)

        summoned = player_turn(state, tables, cfg, 0)
        self.assertEqual(float(np.asarray(summoned["rule_window"])[0, 1]), 4.0)
        boss = pass_turn(summoned, tables, cfg)
        opened = player_turn(boss, tables, cfg, 1)
        self.assertEqual(hp_of(opened, 1), 80.0)


class MpInversionTests(unittest.TestCase):
    def test_mp_drain_feeds_the_boss_swarm_and_heals_it(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], max_hp=[100.0, 200.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0,
                       "mp_delta": -1}]},
            rule={1: ("mp_inversion", 2, 15, 0)}, force_summons=True)
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        # Each cast: -10 damage, +15 heal -> +5, twice.
        self.assertEqual(hp_of(after, 1), 110.0)
        # pool_bodies is per-owner [B, N] (w49-summonowner): column 1 is the
        # boss's own slot (on this 1v1 board it coincides with the old team
        # column), and mp_inversion feeds the TARGET's pool.
        self.assertEqual(np.asarray(after["pool_bodies"]).shape, (1, cfg.n_actors))
        self.assertEqual(float(np.asarray(after["pool_bodies"])[0, 1]), 4.0)


class MeleeDeathTests(unittest.TestCase):
    def test_a_melee_attacker_dies_at_the_end_of_its_turn(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0], dist=[1.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("melee_death", 99, 0, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(after, 0), 0.0)

        # Non-vacuity: the same rule does not reach across the board.
        spec2, tables2 = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0], dist=[2.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("melee_death", 99, 0, 0)})
        state2 = initial_state(spec2, tables2, cfg)
        after2 = player_turn(state2, tables2, cfg, 0)
        self.assertEqual(hp_of(after2, 0), 100.0)


class DamageAuraTests(unittest.TestCase):
    def test_actors_within_the_aura_radius_take_its_damage(self):
        cfg = CFG2
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0], dist=[5.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("damage_aura", 30, 2, 0)})
        state = initial_state(spec, tables, cfg)
        after = player_turn(state, tables, cfg, 0)
        self.assertEqual(hp_of(after, 0), 70.0)

        # Non-vacuity: 4 cells away is outside a radius-2 aura.
        spec2, tables2 = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0], dist=[9.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("damage_aura", 30, 2, 0)})
        state2 = initial_state(spec2, tables2, cfg)
        after2 = player_turn(state2, tables2, cfg, 0)
        self.assertEqual(hp_of(after2, 0), 100.0)


class SequentialRuleTests(unittest.TestCase):
    def test_the_sequential_path_applies_rules_and_keeps_their_state(self):
        cfg = Config(allies=1, enemies=1, spells=2, max_rounds=16, max_dist=12,
                     casts_per_turn=4, sequential_casts=True)
        spec, tables = make(
            cfg, hp=[100.0, 100.0], ap_max=[12.0, 5.0],
            kits={0: [{"ap": 5, "rmin": 1, "rmax": 12, "damage": 10, "element": 0}]},
            rule={1: ("flat_reduction", 4, 0, 0)})
        state = initial_state(spec, tables, cfg)
        self.assertIn("rule_kind", state)
        after = step(state, acts(cfg, [0, cfg.spells], targets=[1, 0]), tables, cfg)
        self.assertIn("rule_window", after)
        self.assertEqual(hp_of(after, 1), 94.0)


if __name__ == "__main__":
    unittest.main()
