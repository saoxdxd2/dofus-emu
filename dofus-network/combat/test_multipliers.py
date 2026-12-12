"""2800-family damage multipliers (w49-multipliers).

Client formula (beautified/script.js): stat map :49410 routes 2800-2815 /
3031-3037 / 1171-1172 to dealt/receivedDamageMultiplier{Melee,Distance,
Weapon,Spells,Indirect}; accumulation :87072 sums E/S as (dist<=1 ? Melee
: Distance) + (isWeapon ? Weapon : Spells) [+ Indirect]; dealt applies at
:86726 pre-resist (`trunc(...) * (1+E/100)`), received at :87160
post-resist (`Q * (100-S)/100` after the :87093 flip). Census
(w49-effectfamilies row 2): 24 shipped class spells, all 16 breeds -- 17
Exaltations on 2812 (3 casts of +3/+3/+4% spell damage, duration -1, plus
111's +1 AP through the existing buff_ap pool) -- were absent in env and
typed `damage` in mechanics (priced as outgoing rolls in `encode_level`).

Pinned here: builder repricing (0 damage, signed per-channel stat deltas +
per-side durations off mechanics/live_adapter), env accumulation both
twins (stacking, permanent -1, timed expiry on the holder boundary,
melee/distance selection, received post-resist), the 8731 ownership
carve-out (its shipped 2814 row is CONTRAT_*-owned; the generic received
arm suppresses there so x1.05 never double-pays), and legacy bit-identity
(no mult tables => no state, identical trajectory).
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, observe, step
from combat.encounter.mechanics import (KIND_INDEX, MechanicVocabulary,
                                        columns_from_record, encode_level,
                                        multiplier_columns_for_effects)

CFG = Config(allies=1, enemies=1, spells=3, max_rounds=16, max_dist=12,
             casts_per_turn=1)
PASS = CFG.spells


def board(dur=-1.0, dist=None, mult=True, ids=False, elem=False,
          contrat=False):
    """1v1. Slot 0: dealt-mult buff (ally; on the contrat variant a
    hostile 8731-style cast carrying mult_received -5). Slot 1: plain
    100 expected damage. Slot 2: received-mult debuff (mult_received
    spells -5, 2 rounds) -- or the 8731 carrier on the contrat variant.
    dist: [B,N] scalar legacy (default 3) or [1,2,2] pairwise."""
    spec = {
        "hp": XP.asarray([[1000.0, 1000.0]]),
        "max_hp": XP.asarray([[1000.0, 1000.0]]),
        "ap_max": XP.asarray([[12.0, 12.0]]),
        "mp_max": XP.asarray([[6.0, 6.0]]),
        "power": XP.zeros((1, 2)),
        "res": XP.zeros((1, 2, 5)),
        "dist": (XP.asarray(dist, dtype="float32") if dist is not None
                 else XP.asarray([[3.0, 3.0]])),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def both(a, b, c=0.0, dtype="float32"):
        return XP.asarray([[[a, b, c], [a, b, c]]], dtype=dtype)

    ally0 = (not contrat)
    tables = {
        "spell_ap": both(2.0 if contrat else 3.0, 3.0, 2.0),
        "spell_rmin": both(1.0, 1.0, 1.0),
        "spell_rmax": both(6.0, 6.0, 6.0),
        "spell_damage": both(0.0, 100.0, 0.0),
        "spell_heal": XP.zeros((1, 2, 3)),
        "spell_element": both(0, 0, 0, "int32"),
        "spell_ally": XP.asarray(
            [[[ally0, False, False], [ally0, False, False]]], dtype="bool"),
    }
    if mult:
        md = np.zeros((1, 2, 3, 5), dtype=np.float32)
        md[:, :, 0, 3] = 10.0
        mr = np.zeros((1, 2, 3, 5), dtype=np.float32)
        mr[:, :, 2, 3] = -5.0
        if contrat:
            md[:, :, 0, 3] = 0.0
            mr[:, :, 0, 3] = -5.0
        tables["spell_mult_dealt"] = XP.asarray(md)
        tables["spell_mult_received"] = XP.asarray(mr)
        dd = np.zeros((1, 2, 3), dtype=np.float32)
        dd[:, :, 0] = dur
        tables["spell_mult_dealt_duration"] = XP.asarray(dd)
        rd = np.zeros((1, 2, 3), dtype=np.float32)
        rd[:, :, 2] = 2.0
        if contrat:
            rd[:, :, 0] = 0.0
        tables["spell_mult_received_duration"] = XP.asarray(rd)
    if ids or contrat:
        tables["spell_ids"] = XP.asarray(
            [[[8731.0, 999.0, 999.0], [8731.0, 999.0, 999.0]]])
    if elem:
        de = np.zeros((1, 2, 3, 5), dtype=np.float32)
        de[:, :, 1, 0] = 100.0
        tables["spell_damage_elem"] = XP.asarray(de)
    return spec, tables


def acts(spell, target, move=1):  # move 1 = hold position (0 approaches)
    return {"move": XP.asarray([[move, move]], dtype="int32"),
            "spell": XP.asarray([[spell, spell]], dtype="int32"),
            "target": XP.asarray([[target, target]], dtype="int32")}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


def carry(state, actor, dealt=None, received=None, rounds=-1.0):
    """Hand-carry multiplier pools the way a resumed state would."""
    out = dict(state)
    if dealt is not None:
        d = np.zeros((1, 2, 5), dtype=np.float32)
        d[0, actor] = dealt
        out["dealt_mult"] = XP.asarray(d)
        r = np.zeros((1, 2), dtype=np.float32)
        r[0, actor] = rounds
        out["dealt_mult_rounds"] = XP.asarray(r)
    if received is not None:
        d = np.zeros((1, 2, 5), dtype=np.float32)
        d[0, actor] = received
        out["received_mult"] = XP.asarray(d)
        r = np.zeros((1, 2), dtype=np.float32)
        r[0, actor] = rounds
        out["received_mult_rounds"] = XP.asarray(r)
    return out


class BuilderPricingTests(unittest.TestCase):
    """Mechanics/live_adapter: 28xx rows price 0 damage + signed deltas."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent.parent
        cls.spells = {}
        with open(root / "data/game_graph/spells.jsonl") as fh:
            for line in fh:
                sp = json.loads(line)
                cls.spells[sp["spell_id"]] = sp
        cls.vocab = MechanicVocabulary({})

    def _mech(self, spell_id):
        from combat.encounter.live_adapter import mechanic_columns_jsonl
        lv = self.spells[spell_id]["levels"][-1]
        return mechanic_columns_jsonl(lv, self.vocab), lv

    def test_cra_exaltation_hand_values(self):
        # 7117 last rank: 2812 rows 3/3/4 (delays 0/1/2, duration -1)
        # sum to one +10 permanent spells-dealt grant; 111's +1 AP rides
        # the pre-existing buff_ap column. Damage is exactly 0.
        from combat.encounter.live_adapter import expected_damage
        mech, lv = self._mech(7117)
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0], mech["mult_dealt"])
        self.assertEqual(-1.0, mech["mult_dealt_duration"])
        self.assertEqual([0.0] * 5, mech["mult_received"])
        self.assertEqual(1.0, mech["buff_ap"])
        self.assertEqual(0.0, expected_damage(lv)[0])

    def test_roulette_hand_values(self):
        # 7449 last rank carries one +10 row per dealt channel (2812
        # spells, 2808 weapon, 2800 melee, 2804 distance), duration 2.
        mech, _lv = self._mech(7449)
        self.assertEqual([10.0, 10.0, 10.0, 10.0, 0.0], mech["mult_dealt"])
        self.assertEqual(2.0, mech["mult_dealt_duration"])

    def test_contract_subspell_received_hand_value(self):
        # 8763 (executed from 8729r1): 2814 dice 5 duration -1 ->
        # received-spells STAT delta -5 (S flip pays x1.05 post-resist).
        mech, _lv = self._mech(8763)
        self.assertEqual([0.0, 0.0, 0.0, -5.0, 0.0], mech["mult_received"])
        self.assertEqual(-1.0, mech["mult_received_duration"])

    def test_encode_level_ranged_row_prices_no_damage(self):
        # The repricing witness: a ranged 2812 row (diceNum 5 / diceSide
        # 10, raw convention) used to price NdS damage 27.5 through the
        # generic `damage` wording kind. Now kind `other`, damage 0, and
        # the forceMinMax EV (5+10)/2 = 7.5 rides mult_dealt[spells].
        vocab = MechanicVocabulary({"2812": {
            "id": 2812, "descriptionId": "#1{~1~2 to }#2% spell damage inflicted",
            "category": 0, "characteristic": 0, "bonusType": 0}})
        lv = {"apCost": 3, "minRange": 0, "range": 0, "effects": [
            {"effectId": 2812, "diceNum": 5, "diceSide": 10, "value": 0,
             "duration": 2, "delay": 0, "targetMask": "C"}]}
        rec = encode_level(lv, vocab)
        self.assertEqual(0.0, rec["damage"])
        self.assertEqual([0.0, 0.0, 0.0, 7.5, 0.0], rec["mult_dealt"])
        self.assertEqual(2.0, rec["mult_dealt_duration"])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["damage"]])
        cols = columns_from_record(rec)
        self.assertEqual([0.0, 0.0, 0.0, 7.5, 0.0], cols["mult_dealt"])

    def test_columns_from_record_effects_fallback_and_explicit_wins(self):
        effs = [{"effect_id": 2812, "dice_num": 10, "dice_side": 0,
                 "value": 0, "duration": -1}]
        cols = columns_from_record({"effects": effs})
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0], cols["mult_dealt"])
        self.assertEqual(-1.0, cols["mult_dealt_duration"])
        cols = columns_from_record(
            {"effects": effs, "mult_dealt": [1.0] * 5,
             "mult_dealt_duration": 3.0})
        self.assertEqual([1.0] * 5, cols["mult_dealt"])
        self.assertEqual(3.0, cols["mult_dealt_duration"])
        self.assertEqual([0.0] * 5,
                         columns_from_record({})["mult_dealt"])

    def test_sentinel_and_zero_rows_price_nothing(self):
        cols = multiplier_columns_for_effects([
            {"effect_id": 2812, "dice_num": 10000, "dice_side": 0,
             "value": 0, "duration": 5},
            {"effect_id": 2814, "dice_num": 0, "dice_side": 0,
             "value": 0, "duration": 5}])
        self.assertEqual([0.0] * 5, cols["mult_dealt"])
        self.assertEqual(0.0, cols["mult_dealt_duration"])
        self.assertEqual(0.0, cols["mult_received_duration"])

    def test_live_tables_carry_mult_columns_mech_gated(self):
        from combat.encounter.live_adapter import FightAdapter
        for mech_tables, want in ((True, True), (False, False)):
            with self.subTest(mech_tables=mech_tables):
                adapter = FightAdapter(CFG, mech_tables=mech_tables)
                lv = [r for r in adapter.levels.values()
                      if r.get("spell_id") == 7117][-1]
                sp = {"id": 7117, "spell_level_id": lv["level_id"],
                      "ap_cost": lv.get("ap_cost"),
                      "min_range": lv.get("min_range"),
                      "range": lv.get("range")}
                fighters = [{"id": 1, "is_me": True, "name": "me",
                             "hp": 200, "ap": 6, "mp": 3, "cell": 0}]
                _spec, tables, _slots, _g = adapter.build(
                    fighters, [sp], pins={0: [7117]})
                if want:
                    self.assertEqual(
                        10.0, float(tables["spell_mult_dealt"][0, 0, 0, 3]))
                    self.assertEqual(
                        -1.0, float(tables["spell_mult_dealt_duration"][0, 0, 0]))
                    self.assertEqual(0.0, float(tables["spell_damage"].sum()))
                    self.assertEqual((1, 2, 3, 5),
                                     tables["spell_mult_received"].shape)
                else:
                    for key in ("spell_mult_dealt", "spell_mult_received",
                                "spell_mult_dealt_duration",
                                "spell_mult_received_duration"):
                        self.assertNotIn(key, tables)


class EnvMultiplierTests(unittest.TestCase):
    """Both twins: accumulation, exact scaling, ticking, selection."""

    def test_cast_buff_scales_next_damage_exact_and_stacks(self):
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        self.assertEqual([[0.0] * 5, [0.0] * 5], row(state, "dealt_mult"))
        # Turn 1: Exaltation-style self buff arms +10 permanent.
        state = step(state, acts(0, 0), tables, CFG)
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0],
                         row(state, "dealt_mult")[0])
        self.assertEqual(-1.0, row(state, "dealt_mult_rounds")[0])
        self.assertEqual([1000.0, 1000.0], row(state, "hp"))
        # Turn 3 (after the enemy pass): damage pays pre-resist x1.10.
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 890.0], row(state, "hp"))
        # Stacking: a second permanent cast piles to +20 -> x1.20.
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(0, 0), tables, CFG)
        self.assertEqual([0.0, 0.0, 0.0, 20.0, 0.0],
                         row(state, "dealt_mult")[0])
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 770.0], row(state, "hp"))
        # Permanent -1 never ticks away.
        self.assertEqual(-1.0, row(state, "dealt_mult_rounds")[0])

    def test_timed_pool_expires_on_holder_boundary(self):
        # Duration-2 grant (Roulette shape): armed this step, the holder
        # tick at the step's acted boundary spends one round; the pool
        # bites the next holder turn and is spent at that turn's end.
        spec, tables = board(dur=2.0)
        state = initial_state(spec, tables, CFG)
        state = step(state, acts(0, 0), tables, CFG)
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0],
                         row(state, "dealt_mult")[0])
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 890.0], row(state, "hp"))
        self.assertEqual([[0.0] * 5, [0.0] * 5], row(state, "dealt_mult"))
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 790.0], row(state, "hp"))

    def test_received_pool_post_resist_and_expiry(self):
        # Slot 2 arms received-spells -5 (2 rounds) on the victim; the
        # S flip pays floor(100 * 105/100) = 105 while active.
        spec, tables = board()
        state = initial_state(spec, tables, CFG)
        state = step(state, acts(2, 1), tables, CFG)
        self.assertEqual([0.0, 0.0, 0.0, -5.0, 0.0],
                         row(state, "received_mult")[1])
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 895.0], row(state, "hp"))
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 795.0], row(state, "hp"),
                         "expired received pool must pay plain 100")

    def test_melee_distance_selection_by_dist(self):
        # Adjacent (dist 1): melee channel. Far (dist 3): distance.
        near = [[[0.0, 1.0], [1.0, 0.0]]]
        far = [[[0.0, 3.0], [3.0, 0.0]]]
        for dist, pool, want in ((near, [10.0, 0, 0, 0, 0], 890.0),
                                 (far, [10.0, 0, 0, 0, 0], 900.0),
                                 (far, [0, 10.0, 0, 0, 0], 890.0)):
            with self.subTest(dist=dist, pool=pool):
                spec, tables = board(dist=dist)
                state = carry(initial_state(spec, tables, CFG), 0,
                              dealt=pool)
                state = step(state, acts(1, 1), tables, CFG)
                self.assertEqual([1000.0, want], row(state, "hp"))

    def test_negative_dealt_deboost(self):
        spec, tables = board()
        state = carry(initial_state(spec, tables, CFG), 0,
                      dealt=[0, 0, 0, -20.0, 0])
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 920.0], row(state, "hp"))

    def test_elem_vector_path_scales_pre_resist(self):
        spec, tables = board(elem=True)
        state = carry(initial_state(spec, tables, CFG), 0,
                      dealt=[0, 0, 0, 10.0, 0])
        state = step(state, acts(1, 1), tables, CFG)
        self.assertEqual([1000.0, 890.0], row(state, "hp"))

    def test_sequential_twin_arms_and_scales(self):
        cfg = replace(CFG, sequential_casts=True)
        spec, tables = board()
        state = initial_state(spec, tables, cfg)
        # Micro-step 1: actor0 (turn_pos 0, acting team 0) casts slot 0.
        state = step(state, acts(0, 0), tables, cfg)
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0],
                         row(state, "dealt_mult")[0])
        self.assertEqual(-1.0, row(state, "dealt_mult_rounds")[0])
        # Drive micro-steps until actor0's next turn, then damage.
        hit_done = False
        for _ in range(12):
            turn_pos = int(np.asarray(state["turn_pos"])[0])
            acting = int(np.asarray(state["acting_team"])[0])
            if acting == 0 and turn_pos == 0 and hit_done is False \
                    and float(np.asarray(state["hp"])[0, 1]) == 1000.0 \
                    and int(np.asarray(state["round"])[0]) >= 1:
                state = step(state, acts(1, 1), tables, cfg)
                hit_done = True
                break
            state = step(state, acts(PASS, 0), tables, cfg)
        self.assertTrue(hit_done)
        self.assertEqual([1000.0, 890.0], row(state, "hp"))


class OwnershipAndLegacyTests(unittest.TestCase):
    def test_8731_cast_arms_contrat_not_generic_received(self):
        # The shipped 2814 row on 8731 is owned by the CONTRAT_* state:
        # the cast arms Contrat (x1.05) and must NOT also arm the generic
        # received pool (which would pay x1.05 twice).
        spec, tables = board(contrat=True)
        state = initial_state(spec, tables, CFG)
        state = step(state, acts(0, 1), tables, CFG)
        self.assertEqual([-1, 0], row(state, "contrat_source"))
        self.assertEqual([[0.0] * 5, [0.0] * 5], row(state, "received_mult"))
        state = step(state, acts(PASS, 0), tables, CFG)
        state = step(state, acts(1, 1), tables, CFG)
        # Exactly one x1.05 (105), never 110 (double-count would be 110).
        self.assertEqual([1000.0, 895.0], row(state, "hp"))

    def test_legacy_board_no_mult_state_and_zero_tables_identical(self):
        # No mult tables: no pool state exists, plain trajectory.
        spec, tables = board(mult=False)
        state = initial_state(spec, tables, CFG)
        self.assertNotIn("dealt_mult", state)
        self.assertNotIn("received_mult", state)
        seq_legacy = []
        for spell, tgt in ((0, 0), (PASS, 0), (1, 1), (PASS, 0), (1, 1)):
            state = step(state, acts(spell, tgt), tables, CFG)
            seq_legacy.append(row(state, "hp"))
        self.assertEqual([[1000.0, 1000.0], [1000.0, 1000.0],
                          [1000.0, 900.0], [1000.0, 900.0],
                          [1000.0, 800.0]], seq_legacy)
        # All-zero mult tables: identical trajectory and observe width.
        spec2, tables2 = board()
        for key in ("spell_mult_dealt", "spell_mult_received"):
            tables2[key] = XP.zeros_like(tables2[key])
        state2 = initial_state(spec2, tables2, CFG)
        seq_zero = []
        for spell, tgt in ((0, 0), (PASS, 0), (1, 1), (PASS, 0), (1, 1)):
            state2 = step(state2, acts(spell, tgt), tables2, CFG)
            seq_zero.append(row(state2, "hp"))
        self.assertEqual(seq_legacy, seq_zero)
        obs_l, glob_l, _ = observe(state, tables, CFG)
        obs_z, glob_z, _ = observe(state2, tables2, CFG)
        self.assertEqual(np.asarray(obs_l).shape, np.asarray(obs_z).shape)
        self.assertEqual(np.asarray(glob_l).shape, np.asarray(glob_z).shape)


if __name__ == "__main__":
    unittest.main()
