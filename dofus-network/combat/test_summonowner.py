"""Per-owner summon pools (w49-summonowner): summons die with the summoner.

`pool_hp`/`pool_dmg`/`pool_bodies` are [B, N] per-owner pools (slot i =
owner i), replacing the old per-team [B, 2] mean-field pools. Game-true
semantics pinned here (summonrule-scout REPORT.md: creature summons die
with their summoner in Dofus Touch):

  * creation scatters to the CASTER slot, capped by the caster's own BASE
    max HP (the per-owner analog of the old team-sum cap; erosion still
    lowers only the fighter's ceiling, pool-absorbed damage erodes nothing)
  * absorb is OWNER-ONLY: a hit aimed at fighter F soaks F's own pool;
    hits aimed at F's teammate never touch F's pool (there is no AoE spell
    path in this env -- casts are single-target -- so the split is per
    cast target, and the turn-end strike's intercept is the multi-owner
    case, drawn in slot order)
  * on caster death the owner's three pools are zeroed at the death-clear
    BEFORE the same-step strike (pre-strike clear) and again at the final
    death-clear (boundary-phase deaths); a dead owner neither strikes nor
    intercepts that turn
  * obs globals and boss-rule body counters aggregate ALIVE owners per
    team; obs layout/width unchanged

Builder below follows `test_env_rules.make`'s shape so the fixtures read
the same way. Boards are 2v2 (allies slots 0-1, enemies slots 2-3) unless
noted -- on a 1v1 board owner slot == team index, which is why the older
pins in test_env_mechanics/test_env_rules keep their numbers.
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, RULE_INDEX, TRIGGER_INDEX,
                                  initial_state, observe, step)

CFG = Config(allies=2, enemies=2, spells=3, max_rounds=16, max_dist=12,
             casts_per_turn=1)
PASS = CFG.spells

BASE_FIELDS = {"ap": "spell_ap", "rmin": "spell_rmin", "rmax": "spell_rmax",
               "damage": "spell_damage", "heal": "spell_heal",
               "element": "spell_element", "ally": "spell_ally"}
OPT_FIELDS = {"kill": "spell_kill", "push": "spell_push",
              "ap_delta": "spell_ap_delta", "mp_delta": "spell_mp_delta",
              "duration": "spell_duration", "bodies": "spell_summon_bodies",
              "summon_hp": "spell_summon_hp", "summon_damage": "spell_summon_damage"}


def _row(values, dtype="float32"):
    return XP.asarray([values], dtype=dtype)


def make(hp, *, max_hp=None, first_team=1, kits=None, rule=None):
    """One-sample 2v2 spec/tables. Unspecified spell slots are 0-cost, 0-damage."""
    n, s = CFG.n_actors, CFG.spells + 1
    hp = list(hp)
    max_hp = list(max_hp if max_hp is not None else hp)
    used = {"bodies", "summon_hp", "summon_damage", "kill"}
    for slots in (kits or {}).values():
        for kit in slots:
            used.update(k for k in kit if k in OPT_FIELDS)
    tables = {name: [[0.0] * s for _ in range(n)] for name in BASE_FIELDS.values()}
    for name in used:
        tables[OPT_FIELDS[name]] = [[0.0] * s for _ in range(n)]
    for actor, slots in (kits or {}).items():
        for slot, kit in enumerate(slots):
            for key, value in kit.items():
                tables[BASE_FIELDS.get(key) or OPT_FIELDS[key]][actor][slot] = value
    spec = {
        "hp": _row(hp), "max_hp": _row(max_hp),
        "ap_max": _row([12.0] * n), "mp_max": _row([6.0] * n),
        "power": _row([0.0] * n),
        "res": XP.zeros((1, n, 5), dtype="float32"),
        "dist": _row([5.0] * n),
        "initiative": _row(list(range(n)), "int32"),
        "alive": _row([1.0] * n),
        "first_team": XP.asarray([first_team], dtype="int32"),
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


SUMMON2 = {"ap": 3, "rmin": 1, "rmax": 12, "ally": True,
           "bodies": 2, "summon_hp": 100, "summon_damage": 30}   # 200 HP / 60 dmg
HIT50 = {"ap": 3, "rmin": 1, "rmax": 12, "damage": 50, "element": 0}
KILL = {"ap": 3, "rmin": 1, "rmax": 12, "damage": 0, "kill": 1}


def acts(spells, targets):
    n = CFG.n_actors
    return {"move": XP.asarray([[1] * n], dtype="int32"),
            "spell": XP.asarray([spells], dtype="int32"),
            "target": XP.asarray([targets], dtype="int32")}


def team_turn(state, tables, cfg, intents):
    """One legacy team step; `intents` maps actor -> (spell, target)."""
    spells = [PASS] * cfg.n_actors
    targets = [0] * cfg.n_actors
    for actor, (spell, target) in intents.items():
        spells[actor] = spell
        targets[actor] = target
    return step(state, acts(spells, targets), tables, cfg)


def seq_turn(state, tables, cfg, intents):
    """Drive sequential micro-steps until the acting team flips.

    Each actor casts its intent once (first micro-step it holds), then
    passes; the flip step carries the strike, exactly like the team twin.
    """
    start = int(np.asarray(state["acting_team"])[0])
    remaining = dict(intents)
    for _ in range(60):
        if int(np.asarray(state["acting_team"])[0]) != start:
            return state
        pos = int(np.asarray(state["turn_pos"])[0])
        spell, target = remaining.pop(pos, (PASS, 0))
        spells = [PASS] * cfg.n_actors
        targets = [0] * cfg.n_actors
        spells[pos] = spell
        targets[pos] = target
        state = step(state, acts(spells, targets), tables, cfg)
    raise AssertionError("sequential turn never flipped")


def row(state, key):
    return [float(v) for v in np.asarray(state[key])[0]]


class OwnerPoolTests(unittest.TestCase):
    def board(self, **kw):
        kits = kw.pop("kits", {
            0: [SUMMON2, KILL, HIT50],
            1: [HIT50],
            2: [SUMMON2, HIT50],
            3: [{"ap": 3, "rmin": 1, "rmax": 12, "ally": True,
                 "bodies": 1, "summon_hp": 100, "summon_damage": 10}, HIT50],
        })
        return make([500.0] * 4, kits=kits, **kw)

    def test_creation_scatters_to_caster_slot_and_caps_per_owner(self):
        spec, tables = self.board()
        state = initial_state(spec, tables, CFG)
        self.assertEqual(np.asarray(state["pool_hp"]).shape, (1, 4))
        # Enemy turn first: summoner slot 2 summons, slot 3 passes.
        state = team_turn(state, tables, CFG, {2: (0, 2)})
        self.assertEqual(row(state, "pool_hp"), [0.0, 0.0, 200.0, 0.0])
        self.assertEqual(row(state, "pool_dmg"), [0.0, 0.0, 60.0, 0.0])
        # Strike: 60 spread over the two standing allies, nobody intercepted.
        self.assertEqual(row(state, "hp"), [470.0, 470.0, 500.0, 500.0])

    def test_cap_is_the_owners_own_base_max_not_the_team_sum(self):
        kits = {3: [{"ap": 3, "rmin": 1, "rmax": 12, "ally": True,
                     "bodies": 8, "summon_hp": 200, "summon_damage": 0}]}
        spec, tables = make([500.0, 500.0, 500.0, 400.0],
                            max_hp=[500.0, 500.0, 500.0, 400.0], kits=kits)
        state = initial_state(spec, tables, CFG)
        state = team_turn(state, tables, CFG, {3: (0, 3)})
        # 8*200 = 1600 capped at slot 3's own base max (400), not the
        # team-1 sum (900) the old [B, 2] pool was capped by.
        self.assertEqual(row(state, "pool_hp"), [0.0, 0.0, 0.0, 400.0])

    def test_owner_only_absorb_teammate_hit_leaves_summoner_pool_untouched(self):
        spec, tables = self.board()
        state = initial_state(spec, tables, CFG)
        # Both enemies summon: slot2 pool 200/60, slot3 pool 100/10.
        state = team_turn(state, tables, CFG, {2: (0, 2), 3: (0, 3)})
        self.assertEqual(row(state, "pool_hp"), [0.0, 0.0, 200.0, 100.0])
        # Allies hit slot 3 (teammate of summoner 2) and slot 2: each hit
        # soaks ONLY the target's own pool -- the split is per-target, and
        # slot 2's hit must not touch slot 3's pool or vice versa.
        state = team_turn(state, tables, CFG, {0: (2, 3), 1: (0, 2)})
        self.assertEqual(row(state, "pool_hp"), [0.0, 0.0, 150.0, 50.0])
        self.assertEqual(row(state, "hp")[2:], [500.0, 500.0],
                         "absorbed hits reached the fighters behind the pools")
        # Halving travels per owner: 60 * 150/200 = 45 and 10 * 50/100 = 5.
        self.assertEqual(row(state, "pool_dmg"), [0.0, 0.0, 45.0, 5.0])

    def test_caster_death_zeroes_pool_strikes_stop_no_same_step_intercept(self):
        spec, tables = self.board()
        state = initial_state(spec, tables, CFG)
        # T1 (enemies): slot2 summons (200/60); strike puts both allies at 470.
        state = team_turn(state, tables, CFG, {2: (0, 2)})
        self.assertEqual(row(state, "hp")[:2], [470.0, 470.0])
        # T2 (allies): slot0 summons its own pool (200/60); slot1 passes.
        # End-of-turn strike: 60 intercepted slot-order by slot2's pool
        # (200 -> 140, dmg 60 -> 42); dealt to fighters is 0.
        state = team_turn(state, tables, CFG, {0: (0, 0)})
        self.assertEqual(row(state, "pool_hp"), [200.0, 0.0, 140.0, 0.0])
        self.assertEqual(row(state, "pool_dmg"), [60.0, 0.0, 42.0, 0.0])
        self.assertEqual(row(state, "hp"), [470.0, 470.0, 500.0, 500.0])
        # T3 (enemies): slot2 hits slot0 for 50 -- absorbed by slot0's OWN
        # pool (200 -> 150, dmg 60 -> 45). Enemy strike: swing 42, each 21,
        # intercepted slot-order by slot0 (150 -> 108, dmg 45 -> 32.4);
        # dealt 0.
        state = team_turn(state, tables, CFG, {2: (1, 0)})
        self.assertEqual(row(state, "pool_hp"), [108.0, 0.0, 140.0, 0.0])
        self.assertAlmostEqual(row(state, "pool_dmg")[0], 32.4, places=4)
        self.assertEqual(row(state, "hp"), [470.0, 470.0, 500.0, 500.0])
        # T4 (allies): slot0 casts KILL on summoner slot2 -- pool-bypass
        # death with 140 pool HP standing. The pre-strike death-clear must
        # zero slot2's pool BEFORE the team-0 strike reads the intercept:
        # slot3 (pool 0) is the only foe, so the full swing lands on it.
        state = team_turn(state, tables, CFG, {0: (1, 2)})
        self.assertEqual(row(state, "hp")[2], 0.0)
        self.assertEqual(row(state, "pool_hp")[2], 0.0)
        self.assertEqual(row(state, "pool_dmg")[2], 0.0)
        self.assertAlmostEqual(row(state, "hp")[3], 500.0 - 32.0, places=4,
                               msg="dead summoner's pool intercepted the same-step strike")
        # T5 (enemies): slot2 dead, slot3 passes. Its pool is gone, so the
        # enemy strike is 0 -- allies' HP frozen from T4's end.
        hp_before = row(state, "hp")
        state = team_turn(state, tables, CFG, {})
        self.assertEqual(row(state, "hp"), hp_before,
                         "a dead summoner's pool struck after death")

    def test_obs_aggregates_alive_owners_only_width_unchanged(self):
        spec, tables = self.board()
        state = initial_state(spec, tables, CFG)
        # Injected post-death state (death-clear bypassed): dead slot2
        # carries a nonzero pool that observe must exclude.
        state = {**state,
                 "pool_hp": XP.asarray([[0.0, 0.0, 200.0, 100.0]], dtype="float32"),
                 "pool_dmg": XP.asarray([[0.0, 0.0, 60.0, 30.0]], dtype="float32"),
                 "hp": XP.asarray([[500.0, 500.0, 0.0, 500.0]], dtype="float32"),
                 "alive": XP.asarray([[True, True, False, True]])}
        _obs, glob, _mask = observe(state, tables, CFG)
        self.assertEqual(np.asarray(glob).shape, (1, CFG.allies + CFG.enemies + 9))
        # Team-1 cap is the summed base max (500+500); only slot3's live
        # pool counts: 100/1000 hp-share, 30/1000 dmg-share.
        self.assertAlmostEqual(float(np.asarray(glob)[0, 10]), 0.1, places=5)
        self.assertAlmostEqual(float(np.asarray(glob)[0, 12]), 0.03, places=5)


class RulesOwnerTests(unittest.TestCase):
    def test_pool_bodies_die_with_the_owner(self):
        kits = {0: [KILL, HIT50], 2: [SUMMON2, HIT50]}
        spec, tables = make([500.0] * 4, kits=kits,
                            rule={3: ("summon_vuln", 4, 0, 0)})
        state = initial_state(spec, tables, CFG)
        self.assertEqual(np.asarray(state["pool_bodies"]).shape, (1, 4))
        state = team_turn(state, tables, CFG, {2: (0, 2)})
        self.assertEqual(row(state, "pool_bodies"), [0.0, 0.0, 2.0, 0.0])
        state = team_turn(state, tables, CFG, {0: (0, 2)})   # KILL slot2
        self.assertEqual(row(state, "hp")[2], 0.0)
        self.assertEqual(row(state, "pool_bodies"), [0.0, 0.0, 0.0, 0.0])


class ReviveBodiesTests(unittest.TestCase):
    """Strike-kill + same-flip revive (w49-smallfix): summons do not resurrect.

    The turn-end strike's intercept wipes the defending owner's pool_hp
    while leaving pool_bodies untouched; the dealt remainder kills that
    owner, and the incoming team's revive holder brings it back at the
    same flip. Dead-before-strike deaths are already zeroed by the
    pre-strike clear, but this death lands after it, and the final
    death-clear keys on alive-after-revive -- so bodies-over-zero-pool
    survived unless revive itself clears the revived row.
    """

    HUGE = {"ap": 3, "rmin": 1, "rmax": 12, "ally": True,
            "bodies": 2, "summon_hp": 100, "summon_damage": 200}  # pool 200/400

    def _strike_kill_revive(self, cfg, turnfn):
        kits = {0: [self.HUGE], 2: [SUMMON2], 3: [SUMMON2]}
        spec, tables = make([500.0, 500.0, 50.0, 500.0],
                            max_hp=[500.0] * 4, kits=kits,
                            rule={3: ("revive", 1, 0.5, 0)})
        state = initial_state(spec, tables, cfg)
        # T1 (enemies): slot2 summons (200 HP / 60 dmg / 2 bodies).
        state = turnfn(state, tables, cfg, {2: (0, 2)})
        self.assertEqual(row(state, "pool_bodies")[2], 2.0)
        self.assertEqual(row(state, "pool_hp")[2], 200.0)
        # T2 (allies): slot0 summons a 400-dmg swarm. Its strike (swing
        # 400, each 200) is intercepted slot-order by slot2's pool
        # (intercept 200 wipes pool_hp, bodies untouched) and the dealt
        # 100 kills slot2 (50 HP); slot3's revive brings slot2 back at
        # the same flip.
        state = turnfn(state, tables, cfg, {0: (0, 0)})
        self.assertTrue(bool(np.asarray(state["alive"])[0, 2]),
                        "slot2 was not revived same-flip (pin vacuous)")
        self.assertGreater(row(state, "hp")[2], 0.0)
        self.assertEqual(row(state, "pool_hp")[2], 0.0,
                         "intercept did not wipe slot2's pool (pin vacuous)")
        self.assertEqual(row(state, "pool_bodies")[2], 0.0,
                         "revived owner kept bodies over a zero pool")
        # Only the revived row clears: slot0's standing swarm survives.
        self.assertEqual(row(state, "pool_bodies"), [2.0, 0.0, 0.0, 0.0])

    def test_team_twin_strike_kill_revive_clears_bodies(self):
        self._strike_kill_revive(CFG, team_turn)

    def test_sequential_twin_strike_kill_revive_clears_bodies(self):
        self._strike_kill_revive(replace(CFG, sequential_casts=True), seq_turn)


class TwinParityTests(unittest.TestCase):
    """Scripted summon fight, identical in both step twins: summon ->
    absorb -> caster killed by KILL -> pool gone -> strikes stop."""

    SCRIPT = [
        {2: (0, 2)},    # enemies: slot2 summons (200/60); strike for 60
        {0: (0, 2)},    # allies: slot0 hits slot2, own pool absorbs 50
        {},             # enemies pass (slot2's pool strikes for 45)
        {0: (1, 2)},    # allies: slot0 KILLs slot2 (pool-bypass death)
        {},             # enemies pass; dead pool must not strike
    ]

    def _kits(self):
        return {0: [HIT50, KILL], 1: [HIT50],
                2: [SUMMON2, HIT50], 3: [HIT50]}

    def test_team_and_sequential_agree_hp_and_pools(self):
        cfg_t = CFG
        cfg_s = replace(CFG, sequential_casts=True)
        spec_t, tables = make([500.0] * 4, kits=self._kits())
        spec_s, _ = make([500.0] * 4, kits=self._kits())
        st = initial_state(spec_t, tables, cfg_t)
        ss = initial_state(spec_s, tables, cfg_s)
        hp_after_kill = None
        for turn, intents in enumerate(self.SCRIPT):
            st = team_turn(st, tables, cfg_t, intents)
            ss = seq_turn(ss, tables, cfg_s, intents)
            for key in ("hp", "pool_hp", "pool_dmg", "alive"):
                np.testing.assert_allclose(
                    np.asarray(st[key]), np.asarray(ss[key]),
                    rtol=0, atol=1e-4, err_msg=f"turn {turn} key {key}")
            if turn == 3:
                hp_after_kill = row(st, "hp")
                # Non-vacuity: caster dead, pool zeroed in BOTH twins.
                self.assertEqual(row(st, "hp")[2], 0.0)
                self.assertEqual(row(st, "pool_hp")[2], 0.0)
                self.assertEqual(row(st, "pool_dmg")[2], 0.0)
        # Strikes stopped: the silent enemy turn after the kill moved no HP.
        self.assertEqual(row(st, "hp"), hp_after_kill)
        self.assertEqual(row(ss, "hp"), hp_after_kill)


if __name__ == "__main__":
    unittest.main()
