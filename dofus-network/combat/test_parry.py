"""AP/MP parry settlement (effects 160-163, w49-parryfix).

Effects 160/161 (+AP/MP parry) and 162/163 (-AP/MP parry) are dodge
modifiers (characteristics 27/28), not AP/MP losses: they used to
classify `ap_loss`/`mp_loss` off the generic wording rule, so spell
2965's 162:10 priced `spell_ap_delta=-10` and armed in env as a timed
drain (the fake AP-lock on 3153/3148; mobmechanics REPORT.md sA).
Settled here: kind `other` + explicit PARRY id sets (the shield/
erosion precedent, no KINDS widening), signed `parry_ap`/`parry_mp`
+ duration + damage-readiness element mask off each row's own client
`triggers` field (2965 ships `DN|DE|DF|DA` -- every element but
Water; 1064 ships bare `D`; instant `I` rows ship mask 0), emitted
as physics-only `spell_parry_*` tables, and a triggered parry pool
in both env twins: a readiness hit on the holder punishes the
ATTACKER through ap_mod/mp_mod for the pool's armed duration.

Pinned decisions (each named in the test that witnesses it):
  * the cast that arms a pool cannot fire on it (pre-arm snapshot);
  * firing is once per cast repetition, on the dominant element --
    a multi-element spell fires once, two repetitions fire twice;
  * the attacker duration is the arming row's own duration, not the
    holder pool's remaining rounds (see env._parry_on_hit);
  * legacy packs (no `spell_parry_*` tables) keep their mispriced
    ap_delta drain bit-for-bit and gain no parry state at all.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter import build_dataset, mechanics  # noqa: E402
from combat.encounter.backend import XP  # noqa: E402
from combat.encounter.env import Config, initial_state, step  # noqa: E402
from combat.encounter.live_adapter import (MECH_TABLE_ROW_KEYS,  # noqa: E402
                                           FightAdapter,
                                           _apply_parry_columns,
                                           mechanic_columns_jsonl)

GG = DN / "data" / "game_graph"
PASS = 4


def _raw162(dice=10, side=0, value=0, duration=2, triggers="DN|DE|DF|DA"):
    return {"effectId": 162, "diceNum": dice, "diceSide": side,
            "value": value, "duration": duration, "triggers": triggers}


def _json163(dice=20, side=0, value=0, duration=2, triggers="I"):
    return {"effect_id": 163, "dice_num": dice, "dice_side": side,
            "value": value, "duration": duration, "triggers": triggers}


class ClassificationTests(unittest.TestCase):
    """160-163 settle out of ap_loss/mp_loss, into the parry sets."""

    def test_kinds_are_other_not_ap_mp_loss(self):
        for eid, char in ((160, 27), (161, 28), (162, 27), (163, 28)):
            kind = mechanics.classify_effect(
                {"id": eid, "descriptionId": "#1 AP Parry", "category": 0,
                 "characteristic": char, "bonusType": 1})
            self.assertEqual("other", kind, eid)
            self.assertNotIn(kind, ("ap_loss", "mp_loss", "ap_gain",
                                    "mp_gain"))

    def test_parry_id_sets(self):
        self.assertEqual(frozenset({160}), mechanics.PARRY_AP_UP_EFFECTS)
        self.assertEqual(frozenset({161}), mechanics.PARRY_MP_UP_EFFECTS)
        self.assertEqual(frozenset({162}), mechanics.PARRY_AP_DOWN_EFFECTS)
        self.assertEqual(frozenset({163}), mechanics.PARRY_MP_DOWN_EFFECTS)
        self.assertEqual(frozenset({160, 161, 162, 163}),
                         mechanics.PARRY_EFFECTS)

    def test_trigger_mask_readiness_tokens(self):
        # 2965's shipped readiness: every element but Water (bit 3).
        self.assertEqual(23.0, mechanics.parry_trigger_mask("DN|DE|DF|DA"))
        self.assertEqual(31.0, mechanics.parry_trigger_mask("D"))
        self.assertEqual(8.0, mechanics.parry_trigger_mask("DW"))
        self.assertEqual(0.0, mechanics.parry_trigger_mask("I"))
        self.assertEqual(0.0, mechanics.parry_trigger_mask("m"))
        self.assertEqual(0.0, mechanics.parry_trigger_mask(""))
        self.assertEqual(0.0, mechanics.parry_trigger_mask(None))
        # Turn-boundary timings are not on-hit readiness.
        self.assertEqual(0.0, mechanics.parry_trigger_mask("TB"))
        self.assertEqual(0.0, mechanics.parry_trigger_mask("DTB"))


class PricingTests(unittest.TestCase):
    """`mechanics.parry_columns_for_effects`, both key conventions."""

    def test_raw_2965_row(self):
        out = mechanics.parry_columns_for_effects([_raw162()])
        self.assertEqual({"parry_ap": -10.0, "parry_mp": 0.0,
                          "parry_duration": 2.0, "parry_trigger_mask": 23.0},
                         out)

    def test_jsonl_935_row_instant_mask_zero(self):
        out = mechanics.parry_columns_for_effects([_json163()])
        self.assertEqual(-20.0, out["parry_mp"])
        self.assertEqual(2.0, out["parry_duration"])
        self.assertEqual(0.0, out["parry_trigger_mask"])

    def test_positive_twins_and_ranged_ev(self):
        up = {"effectId": 161, "diceNum": 5, "diceSide": 15, "value": 0,
              "duration": 3, "triggers": "I"}
        out = mechanics.parry_columns_for_effects([up])
        self.assertEqual(10.0, out["parry_mp"])  # forceMinMax (5+15)/2

    def test_sentinel_and_non_parry_price_zero(self):
        out = mechanics.parry_columns_for_effects(
            [_raw162(10000, 0, 0, 2),
             {"effectId": 99, "diceNum": 12, "diceSide": 0, "duration": 0}])
        self.assertEqual({"parry_ap": 0.0, "parry_mp": 0.0,
                          "parry_duration": 0.0, "parry_trigger_mask": 0.0},
                         out)
        self.assertEqual(out, mechanics.parry_columns_for_effects([]))

    def test_multiple_rows_sum_last_duration_mask_unions(self):
        out = mechanics.parry_columns_for_effects(
            [_raw162(10, 0, 0, 2, "DW"),
             {"effectId": 162, "diceNum": 5, "diceSide": 0, "value": 0,
              "duration": 4, "triggers": "DN"}])
        self.assertEqual(-15.0, out["parry_ap"])
        self.assertEqual(4.0, out["parry_duration"])
        # DW|DN -> bits 3 and 0.
        self.assertEqual(9.0, out["parry_trigger_mask"])

    def test_permanent_duration_verbatim(self):
        out = mechanics.parry_columns_for_effects([_raw162(10, 0, 0, -1)])
        self.assertEqual(-1.0, out["parry_duration"])


class MechanicsColumnsTests(unittest.TestCase):
    """Raw-level pricers: parry prices, ap/mp_delta stay zero."""

    def test_2965_fixture_prices_parry_not_ap_loss(self):
        level = {"effects": [_raw162()]}
        cols = mechanics.mechanic_columns(level)
        self.assertEqual(0.0, cols["ap_delta"])
        self.assertEqual(0.0, cols["mp_delta"])
        self.assertEqual(-10.0, cols["parry_ap"])
        self.assertEqual(0.0, cols["parry_mp"])
        self.assertEqual(2.0, cols["parry_duration"])
        self.assertEqual(23.0, cols["parry_trigger_mask"])
        # 2965 carries no damage line: nothing prices as a hit.
        rec = mechanics.encode_level(
            {"apCost": 4, "minRange": 1, "range": 8, **level},
            mechanics.MechanicVocabulary({}))
        self.assertEqual(0.0, rec["damage"])
        self.assertEqual(-10.0, rec["parry_ap"])
        self.assertEqual(23.0, rec["parry_trigger_mask"])
        out = mechanics.columns_from_record(rec)
        self.assertEqual(0.0, out["ap_delta"])
        self.assertEqual(-10.0, out["parry_ap"])

    def test_935_fixture_prices_mp_parry_not_mp_loss(self):
        level = {"effects": [
            {"effectId": 154, "diceNum": 100, "diceSide": 0, "value": 0,
             "duration": 2},
            {"effectId": 163, "diceNum": 20, "diceSide": 0, "value": 0,
             "duration": 2, "triggers": "I"}]}
        cols = mechanics.mechanic_columns(level)
        self.assertEqual(0.0, cols["mp_delta"])
        self.assertEqual(-20.0, cols["parry_mp"])
        self.assertEqual(0.0, cols["parry_trigger_mask"])

    def test_columns_from_record_effects_fallback(self):
        rec = {"effects": [_raw162()]}
        cols = mechanics.columns_from_record(rec)
        self.assertEqual(-10.0, cols["parry_ap"])
        self.assertEqual(23.0, cols["parry_trigger_mask"])


class LiveAdapterParryTests(unittest.TestCase):
    """Graph path: jsonl columns -> row -> mech-tables emission."""

    def test_jsonl_columns_price_parry(self):
        level = {"effects": [{"effect_id": 162, "dice_num": 10,
                              "dice_side": 0, "value": 0, "duration": 2,
                              "triggers": "DN|DE|DF|DA"}]}
        cols = mechanic_columns_jsonl(level, SimpleNamespace(kind={}))
        self.assertEqual(0.0, cols["ap_delta"])
        self.assertEqual(-10.0, cols["parry_ap"])
        self.assertEqual(2.0, cols["parry_duration"])
        self.assertEqual(23.0, cols["parry_trigger_mask"])

    def test_apply_copies_without_ally_flip(self):
        mech = {"parry_ap": -10.0, "parry_mp": 0.0, "parry_duration": 2.0,
                "parry_trigger_mask": 23.0}
        row = {"ally": False}
        _apply_parry_columns(row, mech)
        self.assertEqual(-10.0, row["parry_ap"])
        self.assertEqual(23.0, row["parry_trigger_mask"])
        self.assertFalse(row["ally"])  # never flipped (mask residual)
        row = {"ally": True}
        _apply_parry_columns(row, {})
        self.assertEqual(0.0, row["parry_ap"])
        self.assertTrue(row["ally"])

    def test_mech_row_keys_carry_the_quadruple(self):
        for pair in (("spell_parry_ap", "parry_ap"),
                     ("spell_parry_mp", "parry_mp"),
                     ("spell_parry_duration", "parry_duration"),
                     ("spell_parry_trigger_mask", "parry_trigger_mask")):
            self.assertIn(pair, MECH_TABLE_ROW_KEYS)

    def _player_tables(self, mech_tables):
        # Shipped spell 2965 level 19160: effect 162 dice 10 duration 2,
        # triggers DN|DE|DF|DA (backfilled from the raw level).
        if not (GG / "spells.jsonl").is_file():
            raise unittest.SkipTest("game-graph data not present")
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = adapter.levels[19160]
        self.assertEqual(2965, lv["spell_id"])
        sp = {"id": 2965, "spell_level_id": 19160, "ap_cost": lv.get("ap_cost"),
              "min_range": lv.get("min_range"), "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 580,
                     "ap": 9, "mp": 4, "cell": 0}]
        _spec, tables, _slots, _g = adapter.build(fighters, [sp], pins={0: [2965]})
        return adapter, tables

    def test_build_emits_priced_tables_under_mech(self):
        _adapter, tables = self._player_tables(mech_tables=True)
        self.assertEqual(-10.0, float(tables["spell_parry_ap"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_parry_mp"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_parry_duration"][0, 0, 0]))
        self.assertEqual(23.0, float(tables["spell_parry_trigger_mask"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_ap_delta"][0, 0, 0]))
        self.assertEqual(np.float32, tables["spell_parry_ap"].dtype)

    def test_build_without_mech_carries_no_parry_keys(self):
        adapter, tables = self._player_tables(mech_tables=False)
        for col in ("spell_parry_ap", "spell_parry_mp",
                    "spell_parry_duration", "spell_parry_trigger_mask"):
            self.assertNotIn(col, tables)
        row = adapter._rows_for_spell_ids([2965], 1)[0]
        self.assertNotIn("parry_ap", row)


class _ParryTouch:
    """Stub Touch source (the erosion pattern): one priced 2965 row."""

    def monster_rows(self):
        return [{"id": 3153, "name_en": "Stub", "is_boss": False,
                 "spells": [2965], "grades": [
                     {"grade": 1, "level": 50, "life_points": 580,
                      "action_points": 9, "movement_points": 4,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 70, "air_res": 0, "fixed_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        return [{"ap": 4.0, "rmin": 1.0, "rmax": 8.0, "damage": 12.0,
                 "heal": 0.0, "element": 0, "ally": False,
                 "parry_ap": -10.0, "parry_mp": 0.0,
                 "parry_duration": 2.0, "parry_trigger_mask": 23.0}]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class BuildDatasetParryTests(unittest.TestCase):
    """`build_dataset.build` registers all four tables; Touch loop writes."""

    def test_enemy_touch_row_prices_into_tables(self):
        data = build_dataset.build(4, 11, touch=_ParryTouch(), stats={})
        for col in ("spell_parry_ap", "spell_parry_mp",
                    "spell_parry_duration", "spell_parry_trigger_mask"):
            self.assertIn(col, data, col)
            self.assertEqual((4, 5, 4), data[col].shape, col)
            self.assertEqual(np.float32, data[col].dtype, col)
        alive = data["alive"][:, 1:]
        self.assertTrue(bool(alive.any()))
        np.testing.assert_array_equal(
            data["spell_parry_ap"][:, 1:, 0][alive],
            np.full(int(alive.sum()), -10.0, dtype=np.float32))
        np.testing.assert_array_equal(
            data["spell_parry_trigger_mask"][:, 1:, 0][alive],
            np.full(int(alive.sum()), 23.0, dtype=np.float32))
        # The fake drain is gone: ap_delta stays honest zero.
        self.assertEqual(0, int(np.count_nonzero(
            data["spell_ap_delta"][:, 1:, 0][alive])))


class TouchRetentionTests(unittest.TestCase):
    """A pure 2965 Touch level retains its kit slot (no ap_delta path)."""

    def test_pure_parry_level_retains_slot(self):
        from combat.encounter.touch_source import TouchData
        touch = object.__new__(TouchData)
        level = {"apCost": 4, "minRange": 1, "range": 8, "spellId": 2965,
                 "effects": [{"effectId": 162, "diceNum": 10, "diceSide": 0,
                              "value": 0, "duration": 2,
                              "triggers": "DN|DE|DF|DA",
                              "targetMask": "a,A"}]}
        row = touch.slot(level)
        self.assertIsNotNone(row)
        self.assertEqual(0.0, row["ap_delta"])
        self.assertEqual(-10.0, row["parry_ap"])
        self.assertEqual(23.0, row["parry_trigger_mask"])


# ---------------------------------------------------------------- env

def board(cfg=None, parry_ap=-10.0, parry_mp=0.0, extra=None):
    """1v1 board. Slot 0: ally parry arm (the parry_* columns).
    Slot 1: fire damage (element 2). Slot 2: water damage (element 3).
    Slot 3: spare. Both actors carry the same table rows (per-slot,
    not per-actor) -- actions pick the slot per actor."""
    cfg = cfg or Config(allies=1, enemies=1, spells=4, max_rounds=16,
                        max_dist=12, casts_per_turn=1)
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
    tables = {
        "spell_ap": XP.ones((1, 2, 4)),
        "spell_rmin": XP.ones((1, 2, 4)),
        "spell_rmax": XP.full((1, 2, 4), 6.0),
        "spell_damage": XP.asarray(
            [[[0.0, 10.0, 10.0, 0.0], [0.0, 10.0, 10.0, 0.0]]],
            dtype="float32"),
        "spell_heal": XP.zeros((1, 2, 4)),
        "spell_ally": XP.asarray(
            [[[True, False, False, False], [True, False, False, False]]],
            dtype="bool"),
        "spell_element": XP.asarray(
            [[[0, 2, 3, 0], [0, 2, 3, 0]]], dtype="int32"),
        "spell_parry_ap": XP.asarray(
            [[[parry_ap, 0.0, 0.0, 0.0], [parry_ap, 0.0, 0.0, 0.0]]],
            dtype="float32"),
        "spell_parry_mp": XP.asarray(
            [[[parry_mp, 0.0, 0.0, 0.0], [parry_mp, 0.0, 0.0, 0.0]]],
            dtype="float32"),
        "spell_parry_duration": XP.asarray(
            [[[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]], dtype="float32"),
        # Every element but Water (mask 23), the 2965 readiness.
        "spell_parry_trigger_mask": XP.asarray(
            [[[23.0, 0.0, 0.0, 0.0], [23.0, 0.0, 0.0, 0.0]]], dtype="float32"),
    }
    for key, value in (extra or {}).items():
        tables[key] = XP.asarray(value, dtype="float32")
    return cfg, spec, tables


def acts(s0, s1, t0, t1, move=1):
    return {"move": XP.asarray([[move, move]], dtype="int32"),
            "spell": XP.asarray([[s0, s1]], dtype="int32"),
            "target": XP.asarray([[t0, t1]], dtype="int32")}


def row(state, key):
    return np.asarray(state[key])[0].tolist()


def with_parry(state, ap=0.0, mp=0.0, rounds=2.0, dur=2.0, mask=23.0,
               actor=0):
    """Carry a parry pool on one actor the way a resumed state would."""
    out = dict(state)
    for key, val in (("parry_ap", ap), ("parry_mp", mp),
                     ("parry_rounds", rounds), ("parry_duration", dur),
                     ("parry_trigger_mask", mask)):
        arr = np.zeros((1, 2), dtype=np.float32)
        arr[0, actor] = val
        out[key] = XP.asarray(arr)
    return out


class TeamTwinTests(unittest.TestCase):
    def test_fire_hit_punishes_attacker_next_refill(self):
        cfg, spec, tables = board()
        st = initial_state(spec, tables, cfg)
        self.assertEqual(row(st, "parry_ap"), [0.0, 0.0])
        # Holder (actor 0) arms Hydrophilia on itself.
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "parry_ap"), [-10.0, 0.0])
        self.assertEqual(row(st, "parry_trigger_mask"), [23.0, 0.0])
        # Enemy (actor 1) lands a fire hit: attacker takes -10 ap_mod.
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, -10.0])
        # Next enemy refill reads ap_max + ap_mod = 12 - 10 = 2.
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "ap"), [0.0, 2.0])

    def test_water_hit_does_not_trigger(self):
        cfg, spec, tables = board()
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        # Water is the one element outside the 2965 readiness mask:
        # the hit lands, the attacker is untouched, the pool stands.
        st = step(st, acts(PASS, 2, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, 0.0])
        self.assertEqual(row(st, "parry_ap"), [-10.0, 0.0])

    def test_mp_parry_punishes_mp_mod_and_refill(self):
        cfg, spec, tables = board(parry_ap=0.0, parry_mp=-20.0)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "parry_mp"), [-20.0, 0.0])
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "mp_mod"), [0.0, -20.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, 0.0])
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        # mp_max 6 - 20 clamps to 0 at the refill.
        self.assertEqual(row(st, "mp"), [0.0, 0.0])

    def test_pool_expires_on_holder_boundary(self):
        cfg, spec, tables = board()
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        # Enemy passes; holder passes (its acted boundary spends the
        # pool's last round); a later fire hit finds no parry.
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "parry_ap"), [0.0, 0.0])
        self.assertEqual(row(st, "parry_trigger_mask"), [0.0, 0.0])
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, 0.0])

    def test_own_cast_does_not_self_trigger(self):
        # A damage+parry cast arms on its target but cannot fire on
        # the pool it just armed (pre-arm snapshot, erosion order).
        cfg, spec, tables = board()
        # Slot 0 becomes a hostile damage+parry cast on both actors.
        tables["spell_ally"] = XP.zeros((1, 2, 4), dtype="bool")
        dmg = np.zeros((1, 2, 4), dtype=np.float32)
        dmg[0, :, 0] = 10.0
        dmg[0, :, 1] = 10.0
        dmg[0, :, 2] = 10.0
        tables["spell_damage"] = XP.asarray(dmg)
        elem = np.zeros((1, 2, 4), dtype=np.int32)
        elem[0, :, 0] = 2
        elem[0, :, 1] = 2
        elem[0, :, 2] = 3
        tables["spell_element"] = XP.asarray(elem)
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(PASS, 0, 0, 0), tables, cfg)
        # Actor 0 passes (flip), actor 1 casts slot 0 on actor 0.
        st = step(st, acts(PASS, 0, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, 0.0])
        self.assertEqual(row(st, "parry_ap"), [-10.0, 0.0])

    def test_once_per_cast_repetition_not_per_damage_line(self):
        # Hand-carried pool (duration 2 is the row's own); the enemy
        # casts the fire spell twice this turn (casts_per_turn=4, the
        # immediate AP clamp stops the third): two triggers, -20.
        cfg = Config(allies=1, enemies=1, spells=4, max_rounds=16,
                     max_dist=12, casts_per_turn=4)
        _cfg, spec, tables = board(cfg=cfg)
        st = with_parry(initial_state(spec, tables, cfg), ap=-10.0)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)  # flip
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [980.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, -20.0])

    def test_multi_element_spell_fires_once_per_cast(self):
        # One cast carrying earth+fire damage lines fires once (on
        # its dominant element), never per damage line/tick.
        vec = np.zeros((1, 2, 4, 5), dtype=np.float32)
        vec[0, :, 1, 1] = 5.0   # earth 5 on slot 1, both actors
        vec[0, :, 1, 2] = 10.0  # fire 10 (dominant, element column 2)
        cfg, spec, tables = board(extra={"spell_damage_elem": vec})
        st = with_parry(initial_state(spec, tables, cfg), ap=-10.0)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)  # flip
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [985.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, -10.0])


class SequentialTwinTests(unittest.TestCase):
    def _seq(self):
        cfg = Config(allies=1, enemies=1, spells=4, max_rounds=16,
                     max_dist=12, casts_per_turn=1, sequential_casts=True)
        _c, spec, tables = board(cfg=cfg)
        return cfg, spec, tables

    def test_fire_hit_punishes_attacker_next_refill(self):
        cfg, spec, tables = self._seq()
        st = initial_state(spec, tables, cfg)
        # Holder arms on itself, passes (flip spends one pool round).
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "parry_ap"), [-10.0, 0.0])
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "parry_rounds"), [1.0, 0.0])
        # Enemy lands fire: attacker ap_mod -10 for the armed duration.
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, -10.0])
        self.assertEqual(row(st, "mod_rounds"), [0.0, 2.0])
        # Enemy passes (flip), holder passes (flip): the enemy refill
        # now reads ap_max + ap_mod = 2.
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        self.assertEqual(row(st, "ap"), [12.0, 2.0])

    def test_water_hit_does_not_trigger(self):
        cfg, spec, tables = self._seq()
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(0, PASS, 0, 0), tables, cfg)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)
        st = step(st, acts(PASS, 2, 0, 0), tables, cfg)
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertEqual(row(st, "ap_mod"), [0.0, 0.0])
        self.assertEqual(row(st, "parry_ap"), [-10.0, 0.0])


class LegacyPackTests(unittest.TestCase):
    """No `spell_parry_*` tables: no parry state, legacy drain intact."""

    def _legacy(self):
        cfg = Config(allies=1, enemies=1, spells=4, max_rounds=16,
                     max_dist=12, casts_per_turn=1)
        _c, spec, tables = board(cfg=cfg)
        for col in ("spell_parry_ap", "spell_parry_mp",
                    "spell_parry_duration", "spell_parry_trigger_mask"):
            del tables[col]
        # The misclassified 2965 row as shipped packs carry it: a
        # timed ap_delta drain riding the damage slot.
        tables["spell_ap_delta"] = XP.asarray(
            [[[0.0, -10.0, 0.0, 0.0], [0.0, -10.0, 0.0, 0.0]]],
            dtype="float32")
        tables["spell_duration"] = XP.asarray(
            [[[0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]], dtype="float32")
        return cfg, spec, tables

    def test_no_parry_state_without_tables(self):
        cfg, spec, tables = self._legacy()
        st = initial_state(spec, tables, cfg)
        for key in ("parry_ap", "parry_mp", "parry_rounds",
                    "parry_duration", "parry_trigger_mask"):
            self.assertNotIn(key, st)

    def test_legacy_ap_delta_drain_preserved_bit_for_bit(self):
        cfg, spec, tables = self._legacy()
        st = initial_state(spec, tables, cfg)
        st = step(st, acts(PASS, PASS, 0, 0), tables, cfg)  # flip
        st = step(st, acts(PASS, 1, 0, 0), tables, cfg)
        # Old behaviour, documented: the fake -10 drain arms on the
        # victim (nowhere near a parry trigger on the attacker).
        self.assertEqual(row(st, "ap_mod"), [-10.0, 0.0])
        self.assertEqual(row(st, "hp"), [990.0, 1000.0])
        self.assertNotIn("parry_ap", st)


if __name__ == "__main__":
    unittest.main()
