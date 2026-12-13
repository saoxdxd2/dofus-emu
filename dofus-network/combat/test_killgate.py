"""Effect-141 kills are mask-gated, not unconditional (w49-killgate).

Client semantics (`verifySpellEffectMask`, script.js:66354-66478): the
cast's `target_mask` must admit the target by category (opposing actor:
`A`/`M` tokens, :66382-88), then every detailed token must hold --
`F<creatureId>` (:66435-36), `P` summoner relation (:66448-49). The
pinned boss-kit kills (foggernaut 3212 `a,F3287`, eniripsa 5471
`a,P,F4230`, ...) are summon-replace kills of the caster's OWN previous
summon; the pre-gate env zeroed any legal non-ally target with hp and
the builder priced every 141 as an unconditional enemy kill and
kill-pinned it into slot 0 (killsus REPORT.md).

Gate semantics as built (env `_kill_fires`, both step twins) --
category FIRST, as the client evaluates it (:66382-88 rejects opposing
targets before `F`/`P` tokens are read):
  * no `A`/`M` permit (`kill_enemy=0`) -> never fires on an opposing
    actor, even one whose species matches an `F` id (the pinned
    `a,P,F<own-summon>` shapes: fog3212/eni5471/masq9759/osa9633/9643);
  * `P` token present -> never fires on an opposing actor (no actor
    carries a summoner relation; 0 shipped spells mix `A`/`M` with `P`);
  * `F<id>` present (with the enemy permit) -> target actor
    `monster_id` must match (the legit shipped form `A,F3459`);
  * species-less state (no `monster_id` in spec): F kills never fire,
    A kills fire (legacy pin);
  * legacy packs without gate tables: unconditional legacy kill
    (documented fallback, bit-for-bit -- presence-gated like every
    physics wave; regenerated packs carry the columns);
  * a boss-rule invuln window blocks the kill like it blocks damage.

Builder side (w49-killgate addendum, Design Z): summon-replace kills
price `spell_kill=0` -- kill pricing AND kill-pin/retention eligibility
both ride `effect_prices_kill(..., require_enemy=True)`. Enemy-kit
condition retention (`_spell_conditions`) may still retain via a sibling
summon effect; the player-kit pin additionally refuses the SUMMON pin
for a spell carrying a direct restricted 141 (w49-foldfix gate: every
shipped eni/fog/osa summon carrier is restricted, and pinning one would
evict a damage spell from the 4-slot kit). The heuristic kill credit is
gated on the same columns when present.

Acceptance anchor (w49-killablation, 256b seed7 cap60 regen packs2):
zero-`spell_kill` boss standings are fogg 0% / eni 0% / osa 0% / masq
1.17% (3 residual wins) vs orig inflated 54-67% (masq 42%). After this
gate, gated boss-pack duels must collapse to those numbers (masq
residual <= 3/256, traced to non-kill damage); the fog delta0.6
arm-vs-base edge is kill-path-only and is NOT boss evidence.
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import (Config, RULE_INDEX, initial_state, step)
from combat.encounter.live_adapter import (_spell_conditions,
                                           mechanic_columns_jsonl)
from combat.encounter.mechanics import (MechanicVocabulary, effect_prices_kill,
                                        kill_mask_creature_ids,
                                        kill_mask_has_summoner,
                                        kill_mask_permits_enemy)

CFG = Config(allies=1, enemies=1, spells=2, max_rounds=8, max_dist=12,
             casts_per_turn=4)


def board(*, species=2967, creatures=(), enemy=0.0, summoner=0.0,
          gate=True):
    """1v1 zero-damage board: actor 0 casts slot 0 (kill=1) at actor 1.

    `species` is actor 1's `monster_id` (None omits the spec key --
    the species-less legacy state); the gate tables carry the decoded
    mask of actor 0's slot 0 unless `gate` is False (legacy pack)."""
    spec = {
        "hp": XP.asarray([[200.0, 200.0]]),
        "max_hp": XP.asarray([[200.0, 200.0]]),
        "ap_max": XP.asarray([[12.0, 6.0]]),
        "mp_max": XP.asarray([[6.0, 3.0]]),
        "power": XP.asarray([[0.0, 0.0]]),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]]),
        "initiative": XP.asarray([[0.0, 1.0]]),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    if species is not None:
        spec["monster_id"] = XP.asarray([[0, species]], dtype="int32")

    def col(value, slot0_only=True):
        arr = np.zeros((1, 2, CFG.spells), np.float32)
        arr[0, :, 0] = value
        return XP.asarray(arr)

    tables = {
        "spell_ap": col(6.0),
        "spell_rmin": col(1.0),
        "spell_rmax": col(6.0),
        "spell_damage": col(0.0),
        "spell_heal": col(0.0),
        "spell_element": XP.zeros((1, 2, CFG.spells), dtype="int32"),
        "spell_ally": XP.zeros((1, 2, CFG.spells), dtype=bool),
    }
    kill = np.zeros((1, 2, CFG.spells), np.float32)
    kill[0, 0, 0] = 1.0
    tables["spell_kill"] = XP.asarray(kill)
    if gate:
        kc = np.zeros((1, 2, CFG.spells, 8), np.float32)
        for ci, cid in enumerate(creatures):
            kc[0, 0, 0, ci] = float(cid)
        tables["spell_kill_creatures"] = XP.asarray(kc)
        tables["spell_kill_enemy"] = col(float(enemy))
        tables["spell_kill_summoner"] = col(float(summoner))
    return spec, tables


def act(spell=0, target=1):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def cast_once(spec, tables, cfg):
    state = step(initial_state(spec, tables, cfg), act(), tables, cfg)
    return float(np.asarray(state["hp"])[0, 1])


class EnvKillGateTests(unittest.TestCase):
    """Both twins (team step + sequential step) run the same gate."""

    def hp_after(self, spec, tables):
        return [cast_once(spec, tables, replace(CFG, sequential_casts=seq))
                for seq in (False, True)]

    def test_f_creature_kill_does_not_fire_on_boss_species(self):
        # Harpooners shape (`a,P,F3287`) against a boss (species 2967):
        # the reported unwinnable-kill bug. Zero damage on the row, so
        # any hp loss here is the kill itself.
        spec, tables = board(creatures=(3287,), summoner=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)

    def test_f_creature_kill_never_fires_on_enemy_actor(self):
        # INVERTED (killablation addendum): same mask `a,P,F3287`, target
        # actor IS creature 3287 but on the opposing team -- the client
        # category gate (`a` admits allies only) rejects it before `F`
        # is evaluated, and `P` cannot hold either. No kill.
        spec, tables = board(species=3287, creatures=(3287,), summoner=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)

    def test_multi_f_summon_kill_never_fires_on_enemy_actor(self):
        # Substitution shape (`a,P,F4755,F4757,F4763`, osa): listed OR
        # unlisted, an opposing actor never dies to it.
        for species in (4763, 4755, 9999):
            spec, tables = board(species=species,
                                 creatures=(4755, 4757, 4763), summoner=1.0)
            for hp in self.hp_after(spec, tables):
                self.assertEqual(200.0, hp, species)

    def test_pinned_summon_kills_never_fire_on_boss(self):
        # The five ablation shapes (killsus REPORT.md section 3) against
        # a boss actor (species 2967), gate columns as decoded from
        # their masks: every one leaves the boss at full HP.
        shapes = [
            # fog3212 `a,F3287`
            ((3287,), 0.0, 0.0),
            # eni5471 `a,P,F4230`
            ((4230,), 0.0, 1.0),
            # masq9759 `a,F4771,P`
            ((4771,), 0.0, 1.0),
            # osa9633 `#a,F4755,F4757,F4765,F4759,F4763,F4761,P,E707,*e1066`
            ((4755, 4757, 4765, 4759, 4763, 4761), 0.0, 1.0),
            # osa9643 `a,P,F4763`
            ((4763,), 0.0, 1.0),
        ]
        for creatures, enemy, summoner in shapes:
            spec, tables = board(creatures=creatures, enemy=enemy,
                                 summoner=summoner)
            for hp in self.hp_after(spec, tables):
                self.assertEqual(200.0, hp, creatures)

    def test_a_f_kill_fires_only_on_matching_creature(self):
        # The legit shipped form (`A,F3459`, spell 3796 census): enemy
        # permit + F restriction -- fires on the designated creature,
        # not on a boss of another species.
        spec, tables = board(species=3459, creatures=(3459,), enemy=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(0.0, hp)
        spec, tables = board(species=2967, creatures=(3459,), enemy=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)

    def test_a_mask_direct_kill_fires_on_boss(self):
        spec, tables = board(enemy=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(0.0, hp)

    def test_p_only_kill_never_fires_on_actor(self):
        # `a,P` (no F, no A): relation-gated summon semantics; no actor
        # in the env abstraction satisfies it, even a matching-creature
        # one (there is no F token to match).
        spec, tables = board(species=3287, summoner=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)

    def test_ally_only_kill_never_fires_on_enemy_actor(self):
        # Bare `a` mask: category gate rejects opposing targets.
        spec, tables = board()
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)

    def test_legacy_pack_without_gate_tables_kills_unconditionally(self):
        # Documented fallback pin: no gate tables -> pre-gate behaviour,
        # bit for bit, whatever the species.
        spec, tables = board(gate=False)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(0.0, hp)

    def test_species_less_state_f_kill_blocked_a_kill_fires(self):
        # Legacy no-species state pinned behaviour (gate tables present,
        # spec carries no monster_id): F -> no kill; A -> kill.
        spec, tables = board(species=None, creatures=(3287,), summoner=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(200.0, hp)
        spec, tables = board(species=None, enemy=1.0)
        for hp in self.hp_after(spec, tables):
            self.assertEqual(0.0, hp)

    def test_kill_blocked_inside_boss_invuln_window(self):
        from combat.test_env_rules import CFG2, make, player_turn
        spec, tables = make(
            CFG2, [200.0, 200.0],
            kits={0: [{"ap": 6, "rmin": 1, "rmax": 6, "damage": 10,
                       "kill": 1}],
                  1: [{"ap": 6, "damage": 0}]},
            rule={1: (RULE_INDEX["invuln_trigger"], 0, 0, 0)})
        spec = dict(spec)
        spec["monster_id"] = XP.asarray([[0, 2967]], dtype="int32")
        tables = dict(tables)
        kc = np.zeros((1, 2, CFG2.spells + 1, 8), np.float32)
        tables["spell_kill_creatures"] = XP.asarray(kc)
        enemy = np.zeros((1, 2, CFG2.spells + 1), np.float32)
        enemy[0, 0, 0] = 1.0
        tables["spell_kill_enemy"] = XP.asarray(enemy)
        tables["spell_kill_summoner"] = XP.zeros(
            (1, 2, CFG2.spells + 1), np.float32)
        # Window starts closed (rule_window 0): damage AND kill blocked.
        state = player_turn(initial_state(spec, tables, CFG2), tables,
                            CFG2, spell=0)
        self.assertEqual(200.0, float(np.asarray(state["hp"])[0, 1]))
        # Control: same board, no rule -> the A kill fires.
        spec2 = dict(spec)
        for key in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
            spec2.pop(key)
        state = player_turn(initial_state(spec2, tables, CFG2), tables,
                            CFG2, spell=0)
        self.assertEqual(0.0, float(np.asarray(state["hp"])[0, 1]))

    def test_heuristic_kill_credit_follows_the_gate(self):
        # The scripted opponent prices an instant kill at 1e6 over any
        # damage -- gated on the same columns env._kill_fires reads, so
        # a summon-replace kill (fog3212 shape) earns no credit, an
        # `A,F<species>` kill credits only the designated creature.
        from combat.encounter.heuristic import action_values

        def credit(**kw):
            spec, tables = board(**kw)
            values, _legal, _acting = action_values(
                initial_state(spec, tables, CFG), tables, CFG)
            return float(np.asarray(values)[0, 0, 0, 1])

        self.assertGreaterEqual(credit(enemy=1.0), 1.0e6)
        self.assertLess(credit(creatures=(3287,), summoner=1.0), 1.0)
        self.assertGreaterEqual(
            credit(species=3459, creatures=(3459,), enemy=1.0), 1.0e6)
        self.assertLess(
            credit(species=2967, creatures=(3459,), enemy=1.0), 1.0)


def _level(effects):
    return {"effects": effects}


def _eff(eid, mask, **kw):
    row = {"effect_id": eid, "target_mask": mask, "dice_num": 0,
           "dice_side": 0, "value": 0, "duration": 0, "delay": 0,
           "zone": "A", "triggers": "I"}
    row.update(kw)
    return row


class BuilderKillGateTests(unittest.TestCase):
    """Pricing enemy-gated (Design Z), pin eligibility likewise
    (mechanics.effect_prices_kill)."""

    def test_fog3212_shape_prices_no_kill(self):
        # Harpooners 3212 (`a,F3287` + sibling summon 181): INVERTED
        # from the retained-1.0 draft (killablation addendum) --
        # spell_kill prices 0, and the unpriced row contributes no gate
        # columns. The mask decode itself is pinned directly below.
        level = _level([_eff(181, "a,A", dice_num=3287, dice_side=1),
                        _eff(141, "a,F3287", dice_num=1)])
        out = mechanic_columns_jsonl(level, MechanicVocabulary({}))
        self.assertEqual(0.0, out["kill"])
        self.assertEqual([], out["kill_creatures"])
        self.assertEqual(0.0, out["kill_enemy"])
        self.assertEqual(0.0, out["kill_summoner"])
        self.assertEqual((3287,), kill_mask_creature_ids("a,F3287"))
        self.assertFalse(kill_mask_permits_enemy("a,F3287"))

    def test_p_mask_decode_and_no_pricing(self):
        # eni5471 shape (`a,P,F4230`): unpriced, gate columns stay zero;
        # the decode helpers read the mask itself.
        level = _level([_eff(141, "a,P,F4230")])
        out = mechanic_columns_jsonl(level, MechanicVocabulary({}))
        self.assertEqual(0.0, out["kill"])
        self.assertEqual([], out["kill_creatures"])
        self.assertEqual(0.0, out["kill_summoner"])
        self.assertEqual((4230,), kill_mask_creature_ids("a,P,F4230"))
        self.assertTrue(kill_mask_has_summoner("a,P,F4230"))
        self.assertFalse(kill_mask_permits_enemy("a,P,F4230"))

    def test_direct_enemy_kill_prices_and_permits(self):
        level = _level([_eff(141, "A")])
        out = mechanic_columns_jsonl(level, MechanicVocabulary({}))
        self.assertEqual(1.0, out["kill"])
        self.assertEqual(1.0, out["kill_enemy"])
        self.assertEqual([], out["kill_creatures"])

    def test_a_f_enemy_kill_prices_with_creatures(self):
        # `A,F3459` (spell 3796 census): priced, gate columns carry the
        # F restriction the env gate enforces per target.
        level = _level([_eff(141, "A,F3459")])
        out = mechanic_columns_jsonl(level, MechanicVocabulary({}))
        self.assertEqual(1.0, out["kill"])
        self.assertEqual([3459], out["kill_creatures"])
        self.assertEqual(1.0, out["kill_enemy"])
        self.assertEqual(0.0, out["kill_summoner"])

    def test_predicate_pin_eligibility(self):
        fog = _eff(141, "a,F3287")
        direct = _eff(141, "A")
        unknown = _eff(141, "")
        # Bare classification still reads classified (require_enemy off);
        # the pricing/pin mode every caller uses is require_enemy=True.
        self.assertTrue(effect_prices_kill(fog, True))
        self.assertFalse(effect_prices_kill(fog, True, require_enemy=True))
        self.assertTrue(effect_prices_kill(direct, True, require_enemy=True))
        # Unknown mask keeps the legacy direct permit (synthetic rows).
        self.assertTrue(effect_prices_kill(unknown, True, require_enemy=True))
        self.assertFalse(effect_prices_kill(fog, False))

    def test_rider_kill_needs_enemy_mask_and_zero_delay(self):
        # w49-killpricefix leg of the shared predicate, ported verbatim.
        rider = {"effectId": 141, "targetMask": "A", "delay": 0,
                 "_exec_rider": True}
        self.assertTrue(effect_prices_kill(rider, True))
        self.assertTrue(effect_prices_kill(rider, True, require_enemy=True))
        delayed = dict(rider, delay=3)
        self.assertFalse(effect_prices_kill(delayed, True))
        own = dict(rider, targetMask="a")
        self.assertFalse(effect_prices_kill(own, True))

    def test_spell_conditions_summon_only_kill_no_longer_retains_as_kill(self):
        vocab = MechanicVocabulary({})
        self.assertFalse(_spell_conditions(_level([_eff(141, "a,F3287")]),
                                           vocab))
        # Retains via the sibling summon effect, as before.
        self.assertTrue(_spell_conditions(
            _level([_eff(141, "a,F3287"), _eff(181, "a,A")]), vocab))
        self.assertTrue(_spell_conditions(_level([_eff(141, "A")]), vocab))

    def test_player_kit_pins_summon_only_kill_does_not_pin_as_kill(self):
        from combat.encounter.live_adapter import FightAdapter
        adapter = FightAdapter(Config(), mech_tables=True)
        base = next(lv for lv in adapter.levels.values()
                    if lv.get("spell_id") == 74)

        def pins(effects, sid):
            lv = dict(base, spell_id=sid, level_id=990000 + sid,
                      effects=effects)
            adapter.levels = {lv["level_id"]: lv}
            return adapter.player_kit_pins(
                [{"id": sid, "spell_level_id": lv["level_id"]}])

        # fog3212-type: kill pricing 0 (Design Z), kill pin gone.
        self.assertEqual([], pins([_eff(141, "a,F3287", dice_num=1)], 9903))
        # Direct enemy kill still pins.
        self.assertEqual([9904], pins([_eff(141, "A", dice_num=1)], 9904))
        # Summon-replace WITH its summon row (9906 = shipped foggernaut
        # 3212's exact shape, `181 a,A` + `141 a,F3287`; 9905/9906 are
        # synthetic ids, absent from spells.jsonl): pins NEITHER as kill
        # (mask permits no enemy) NOR as summon -- w49-foldfix gates the
        # summon pin of a direct restricted-141 carrier
        # (live_adapter.player_kit_pins; test_foldfix PinGateUnitTests /
        # fog3212 likewise). The pre-foldfix expectation [9905, 9906]
        # here was stale, not the code leaking the kill pin: 9906 never
        # entered kill_c, and the foldfix gate refuses its summon pin.
        self.assertEqual([], pins([_eff(141, "a,F3287", dice_num=1),
                                   _eff(181, "a,A", dice_num=3287)], 9906))
        # Controls: a pure summon still pins via summon, and an
        # enemy-permit kill+summon pins once (deduped across categories).
        self.assertEqual([9907], pins([_eff(181, "a,A", dice_num=3287)],
                                      9907))
        self.assertEqual([9908], pins([_eff(141, "A", dice_num=1),
                                       _eff(181, "a,A", dice_num=3287)],
                                      9908))
        # Next to a direct enemy kill, only the legit kill pins.
        lv_kill = dict(base, spell_id=9905, level_id=995005,
                       effects=[_eff(141, "A", dice_num=1)])
        lv_sum = dict(base, spell_id=9906, level_id=995006,
                       effects=[_eff(141, "a,F3287", dice_num=1),
                                _eff(181, "a,A", dice_num=3287)])
        adapter.levels = {995005: lv_kill, 995006: lv_sum}
        self.assertEqual([9905], adapter.player_kit_pins(
            [{"id": 9906, "spell_level_id": 995006},
             {"id": 9905, "spell_level_id": 995005}]))

    def test_build_dataset_emits_gate_tables(self):
        # Legacy builder registers the three gate columns (the
        # LEGACY_SHA256 pin in test_stats_defaults42 re-baselines for
        # the additive keys; every pre-existing array stays identical).
        from combat.encounter import build_dataset
        data = build_dataset.build(2, 5)
        self.assertEqual((2, 5, 4, 8), data["spell_kill_creatures"].shape)
        self.assertEqual((2, 5, 4), data["spell_kill_enemy"].shape)
        self.assertEqual((2, 5, 4), data["spell_kill_summoner"].shape)


if __name__ == "__main__":
    unittest.main()
