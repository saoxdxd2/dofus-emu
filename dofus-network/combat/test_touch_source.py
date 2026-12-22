"""Witnesses for the real Touch data source: id-payload dice, live-kit parity, non-vacuity."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
EVIDENCE = pathlib.Path(os.environ.get(
    "DOFUS_EVIDENCE", pathlib.Path.home() / "Documents" / "dofus-evidence"))
TOUCH = EVIDENCE / "touch-data"
BOARDS = pathlib.Path(os.environ.get(
    "DOFUS_BOARDS", pathlib.Path.home() / "AppData" / "Local" / "DofusFarm"
    / "fight_boards.jsonl"))

from combat.encounter import build_dataset
from combat.encounter.touch_source import MECHANIC_BY_EFFECT, TouchData, _expected

GARBAGE_LEVEL = {"spellId": 4610, "apCost": 6, "minRange": 0, "range": 0, "effects": [
    {"effectId": 99, "diceNum": 10001, "diceSide": 15000, "duration": 0, "triggers": "I"}]}
REAL_LEVEL = {"spellId": 7129, "apCost": 3, "minRange": 1, "range": 2, "effects": [
    {"effectId": 91, "diceNum": 5, "diceSide": 6, "duration": 0, "triggers": "I", "value": 0},
    {"effectId": 111, "diceNum": 1, "diceSide": 0, "duration": 1, "triggers": "I"}]}


class ExpectedTests(unittest.TestCase):
    def test_id_payload_dice_is_not_damage(self):
        self.assertEqual(_expected(GARBAGE_LEVEL["effects"][0]), 0.0)

    def test_real_die_is_expected_value(self):
        self.assertEqual(_expected(REAL_LEVEL["effects"][0]), 5 * 7 / 2.0)

    def test_over_time_effect_is_not_this_casts_damage(self):
        data = {"spellId": 1, "apCost": 2, "minRange": 0, "range": 0, "effects": [
            {"effectId": 108, "diceNum": 5, "diceSide": 6, "duration": 3, "triggers": "I"}]}
        self.assertTrue(TouchData.__dict__["slot"](TouchData.__new__(TouchData), data) is None)


class ShieldSlotTests(unittest.TestCase):
    """Shield rows price through mechanics' explicit SHIELD_EFFECTS set:
    flat 1040 needs no caster ctx, %level (2849) reads caster_level (bare
    slot() falls back to the level's minPlayerLevel), %HP (1039) reads
    caster_max_hp. A pure shield row is retained and ally-targeted; a
    damage+shield row stays hostile. Synthetic labelled levels."""

    @staticmethod
    def _data():
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data

    @staticmethod
    def _level(effect_id, dice_num, duration=1, min_player_level=None):
        lvl = {"spellId": 1, "apCost": 3, "minRange": 0, "range": 3, "effects": [
            {"effectId": effect_id, "diceNum": dice_num, "diceSide": 0,
             "duration": duration, "triggers": "I", "value": 0}]}
        if min_player_level is not None:
            lvl["minPlayerLevel"] = min_player_level
        return lvl

    def test_flat_shield_retained_ally_and_priced(self):
        row = self._data().slot(self._level(1040, 150))
        self.assertIsNotNone(row)
        self.assertEqual(150.0, row["shield_points"])
        self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
        self.assertTrue(row["ally"])

    def test_pct_level_shield_uses_caster_level_then_min_player_level(self):
        lvl = self._level(2849, 100)
        self.assertEqual(54.0, self._data().slot(lvl, caster_level=54)["shield_points"])
        self.assertIsNone(self._data().slot(lvl),
                          "%level without a caster level prices 0 and drops")
        lvl2 = self._level(2849, 100, min_player_level=54)
        self.assertEqual(54.0, self._data().slot(lvl2)["shield_points"])

    def test_pct_hp_shield_uses_caster_max_hp(self):
        lvl = self._level(1039, 10)
        row = self._data().slot(lvl, caster_max_hp=1000)
        self.assertEqual(100.0, row["shield_points"])
        self.assertIsNone(self._data().slot(lvl),
                          "%HP without a caster max HP prices 0 and drops")

    def test_damage_reduction_only_level_still_drops(self):
        # 105 was never in DAMAGE_KINDS: Touch slot damage never priced it
        # (the mispricing was encode_level's kind sum). A reduction-only
        # level stays dropped -- honest unmodelled, not a hit.
        self.assertIsNone(self._data().slot(self._level(105, 4, duration=2)))

    def test_push_pull_labels(self):
        self.assertEqual("push", MECHANIC_BY_EFFECT[1103])
        self.assertEqual("pull", MECHANIC_BY_EFFECT[3029])
        data = self._data()
        self.assertEqual({"push"}, data._mechanics(self._level(1103, 1, duration=0)))
        self.assertEqual({"pull"}, data._mechanics(self._level(3029, 3, duration=0)))

    def test_kit_resolves_shield_ctx_from_the_grade_row(self):
        data = TouchData.__new__(TouchData)
        data.monsters = {"7": {"id": 7, "spells": [2908], "grades": [
            {"grade": 1, "level": 54, "lifePoints": 1000,
             "actionPoints": 6, "movementPoints": 3}]}}
        data.levels = {}
        data.by_spell = {2908: [self._level(1039, 10, duration=3)]}
        data.vocab = None
        kit = data.kit(7, 4, 1)
        shield_rows = [r for r in kit if r.get("shield_points")]
        self.assertEqual(1, len(shield_rows))
        self.assertEqual(100.0, shield_rows[0]["shield_points"])  # 10% of grade HP


class BestelemSlotTests(unittest.TestCase):
    """w49-bestelembd: `slot()` carries best_damage / heal_elem /
    heal_pct / heal_bonus (the live `_best_component` /
    `_heal_routing_component` rules in this builder's NdS `_expected`
    convention, strongest instant tier). Pure 1200 / routed-heal /
    percent-heal rows retain their kit slot; a pure routed heal prices
    its EV into `heal` (live repricing, Touch heal==0 guard); classic
    summed heal lines are untouched. Synthetic labelled levels."""

    @staticmethod
    def _data():
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data

    @staticmethod
    def _level(effect_id, dice_num, dice_side=0, duration=0):
        return {"spellId": 1, "apCost": 3, "minRange": 0, "range": 3,
                "effects": [{"effectId": effect_id, "diceNum": dice_num,
                             "diceSide": dice_side, "duration": duration,
                             "triggers": "I", "value": 0}]}

    def test_pure_best_element_retained_and_priced(self):
        row = self._data().slot(self._level(1200, 2, 30))
        self.assertIsNotNone(row)
        self.assertEqual(31.0, row["best_damage"])  # 2 * (30 + 1) / 2
        self.assertEqual(2.0, row["heal_elem"])     # live default code
        self.assertEqual((0.0, 0.0), (row["heal_pct"], row["heal_bonus"]))
        self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
        self.assertFalse(row["ally"])  # hostile best-element cast

    def test_pure_routed_heal_repriced_and_ally(self):
        row = self._data().slot(self._level(3007, 2, 10))
        self.assertIsNotNone(row)
        self.assertEqual(11.0, row["heal"])       # 2 * (10 + 1) / 2
        self.assertEqual(3.0, row["heal_elem"])   # water code
        self.assertTrue(row["ally"])
        row = self._data().slot(self._level(3013, 3, 10))
        self.assertEqual(5.0, row["heal_elem"])   # best-element sentinel
        self.assertEqual(16.5, row["heal"])       # 3 * (10 + 1) / 2

    def test_pure_pct_heal_retained_ally(self):
        row = self._data().slot(self._level(1109, 10, 0))
        self.assertIsNotNone(row)
        self.assertEqual(10.0, row["heal_pct"])   # percent points off diceNum
        self.assertEqual(0.0, row["heal"])
        self.assertTrue(row["ally"])

    def test_classic_heal_line_untouched(self):
        row = self._data().slot(self._level(108, 2, 10))
        self.assertIsNotNone(row)
        self.assertEqual(11.0, row["heal"])       # classic sum, not repriced
        self.assertEqual(2.0, row["heal_elem"])   # 108 fire-worded code

    def test_sentinel_best_dice_prices_zero_and_drops(self):
        self.assertIsNone(self._data().slot(self._level(1200, 10001, 15000)))

    def test_kit_padding_rows_carry_components(self):
        data = TouchData.__new__(TouchData)
        data.monsters = {"7": {"id": 7, "spells": [1], "grades": [
            {"grade": 1, "level": 10, "lifePoints": 100,
             "actionPoints": 6, "movementPoints": 3}]}}
        data.levels = {}
        data.by_spell = {1: [self._level(1200, 2, 30)]}
        data.vocab = None
        kit = data.kit(7, 4, 1)
        self.assertEqual(31.0, kit[0]["best_damage"])
        for row in kit[1:]:
            self.assertEqual((0.0, 2.0, 0.0, 0.0),
                             (row["best_damage"], row["heal_elem"],
                              row["heal_pct"], row["heal_bonus"]))


class _StubTouch:
    """One-species fake Touch source for `build_dataset.build(touch=...)`:
    a damage row plus a shield row whose `shield_points` the corpus write
    loop must carry into `spell_shield` at the same slot."""

    def __init__(self, shield_points):
        self._rows = [
            {"ap": 3.0, "rmin": 1.0, "rmax": 3.0, "damage": 12.0, "heal": 0.0,
             "element": 0, "ally": False, "shield_points": 0.0, "summon_ids": []},
            {"ap": 3.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0, "heal": 0.0,
             "element": 0, "ally": True, "shield_points": shield_points,
             "summon_ids": []}]

    def monster_rows(self):
        return [{"id": 7, "name_en": "Stub", "name_fr": "Stub", "is_boss": False,
                 "spells": [1, 2], "grades": [
                     {"grade": 1, "level": 10, "life_points": 100,
                      "action_points": 6, "movement_points": 3,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 0, "air_res": 0, "fixed_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        return [dict(r) for r in self._rows]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class ShieldCorpusRegistrationTests(unittest.TestCase):
    """build_dataset registers `spell_shield` and writes each Touch row's
    `shield_points` into it (enemy loop); official ally rows default 0."""

    def test_shield_points_reach_the_corpus_at_their_slot(self):
        data = build_dataset.build(8, 11, touch=_StubTouch(150.0), stats={})
        self.assertIn("spell_shield", data)
        self.assertEqual((8, 5, 4), data["spell_shield"].shape)
        hits = [(int(b), int(a), int(s))
                for b, a, s in zip(*np.where(data["spell_shield"] == 150.0))]
        self.assertTrue(hits, "shield_points>0 never reached the corpus tables")
        for b, a, s in hits:
            self.assertEqual(1, s)          # the stub's shield row is slot 1
            self.assertGreaterEqual(a, 1)   # enemy side, not the player slot

    def test_zero_shield_corpus_is_all_zero_same_shape(self):
        data = build_dataset.build(8, 11, touch=_StubTouch(0.0), stats={})
        self.assertEqual((8, 5, 4), data["spell_shield"].shape)
        self.assertEqual(0, int(np.count_nonzero(data["spell_shield"])))
class MultSlotTests(unittest.TestCase):
    """2800-family multiplier rows in `TouchData.slot` (w49-multbd).

    `mechanic_columns` already priced the vectors and the `**columns`
    spread already carried them; what dropped a pure-mult cast was the
    retention predicate and the ally flip. Mirror of the erosion/shield
    retention (priced amount > 0) and of live `_apply_mult_columns`
    (pure + positive dealt -> ally; received-only / negative-dealt stay
    hostile). Synthetic labelled levels, constructor-less pattern.
    """

    @staticmethod
    def _data():
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data

    @staticmethod
    def _level(effect_id, dice_num, duration=-1):
        return {"spellId": 1, "apCost": 3, "minRange": 0, "range": 3,
                "effects": [{"effectId": effect_id, "diceNum": dice_num,
                             "diceSide": 0, "duration": duration,
                             "triggers": "I", "value": 0}]}

    def test_pure_positive_dealt_retained_ally_and_priced(self):
        # 2812 +10 spells, duration -1 (the 7117 Exaltation shape).
        row = self._data().slot(self._level(2812, 10))
        self.assertIsNotNone(row)
        self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0], row["mult_dealt"])
        self.assertEqual(-1.0, row["mult_dealt_duration"])
        self.assertTrue(row["ally"])

    def test_pure_received_retained_hostile(self):
        row = self._data().slot(self._level(2814, 5))
        self.assertIsNotNone(row)
        self.assertEqual([0.0, 0.0, 0.0, -5.0, 0.0], row["mult_received"])
        self.assertEqual(-1.0, row["mult_received_duration"])
        self.assertFalse(row["ally"], "victim-side debuff keeps hostile flag")

    def test_pure_negative_dealt_retained_hostile(self):
        row = self._data().slot(self._level(2813, 5, duration=2))
        self.assertIsNotNone(row)
        self.assertEqual([0.0, 0.0, 0.0, -5.0, 0.0], row["mult_dealt"])
        self.assertEqual(2.0, row["mult_dealt_duration"])
        self.assertFalse(row["ally"])

    def test_sentinel_and_zero_mult_rows_still_drop(self):
        self.assertIsNone(self._data().slot(self._level(2812, 10000, duration=5)))
        self.assertIsNone(self._data().slot(self._level(2812, 0, duration=2)))

    def test_mixed_damage_and_mult_stays_hostile(self):
        level = {"spellId": 1, "apCost": 3, "minRange": 0, "range": 3,
                 "effects": [
                     {"effectId": 99, "diceNum": 2, "diceSide": 6,
                      "duration": 0, "triggers": "I", "value": 0},
                     {"effectId": 2812, "diceNum": 10, "diceSide": 0,
                      "duration": -1, "triggers": "I", "value": 0}]}
        row = self._data().slot(level)
        self.assertIsNotNone(row)
        self.assertEqual(7.0, row["damage"])   # touch NdS: 2 * (6+1)/2
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0], row["mult_dealt"])
        self.assertFalse(row["ally"])


class _MultStubTouch:
    """One-species fake Touch source for `build_dataset.build(touch=...)`:
    a damage row plus a pure-mult row whose `mult_*` keys the corpus
    write loop must carry into the `spell_mult_*` tables at its slot."""

    def monster_rows(self):
        return [{"id": 7, "name_en": "Stub", "name_fr": "Stub",
                 "is_boss": False, "spells": [1, 2], "grades": [
                     {"grade": 1, "level": 10, "life_points": 100,
                      "action_points": 6, "movement_points": 3,
                      "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                      "water_res": 0, "air_res": 0, "fixed_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        return [
            {"ap": 3.0, "rmin": 1.0, "rmax": 3.0, "damage": 12.0,
             "heal": 0.0, "element": 0, "ally": False, "summon_ids": []},
            {"ap": 3.0, "rmin": 0.0, "rmax": 0.0, "damage": 0.0,
             "heal": 0.0, "element": 0, "ally": True, "summon_ids": [],
             "mult_dealt": [0.0, 0.0, 0.0, 10.0, 0.0],
             "mult_received": [0.0, 0.0, 0.0, -5.0, 0.0],
             "mult_dealt_duration": -1.0, "mult_received_duration": 2.0}]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class MultCorpusRegistrationTests(unittest.TestCase):
    """BD registers the `spell_mult_*` tables (live shapes) and both
    write loops carry row values into them; official-prose rows price
    honest zeros (presence pin -- the 7117 +10 witness is builder-level
    in `test_multipliers`, since `load_class_loadouts` drops pure-mult
    prose rows and `encode_official` types no mult amounts)."""

    def test_mult_tables_carry_touch_row_values_at_their_slot(self):
        data = build_dataset.build(8, 11, touch=_MultStubTouch(), stats={})
        self.assertEqual((8, 5, 4, 5), data["spell_mult_dealt"].shape)
        self.assertEqual((8, 5, 4, 5), data["spell_mult_received"].shape)
        self.assertEqual((8, 5, 4), data["spell_mult_dealt_duration"].shape)
        self.assertEqual((8, 5, 4), data["spell_mult_received_duration"].shape)
        hits = [(int(b), int(a), int(s))
                for b, a, s in zip(*np.where(data["spell_mult_dealt"][:, :, :, 3] == 10.0))]
        self.assertTrue(hits, "mult_dealt>0 never reached the corpus tables")
        for b, a, s in hits:
            self.assertEqual(1, s)          # the stub's mult row is slot 1
            self.assertGreaterEqual(a, 1)   # enemy side, not the player slot
            self.assertEqual(-5.0, float(data["spell_mult_received"][b, a, s, 3]))
            self.assertEqual(-1.0, float(data["spell_mult_dealt_duration"][b, a, s]))
            self.assertEqual(2.0, float(data["spell_mult_received_duration"][b, a, s]))

    def test_legacy_pack_carries_mult_tables_all_zero(self):
        data = build_dataset.build(4, 3)
        self.assertEqual((4, 5, 4, 5), data["spell_mult_dealt"].shape)
        self.assertEqual((4, 5, 4), data["spell_mult_dealt_duration"].shape)
        for key in ("spell_mult_dealt", "spell_mult_received",
                    "spell_mult_dealt_duration", "spell_mult_received_duration"):
            self.assertEqual(0, int(np.count_nonzero(data[key])), key)

    def test_fill_ally_writes_mult_columns_from_the_row(self):
        src = build_dataset.build(2, 1)
        tables = {k: v.copy() for k, v in src.items() if k.startswith("spell_")}
        spec = {k: v.copy() for k, v in src.items()
                if k in ("hp", "max_hp", "ap_max", "mp_max", "power", "res",
                         "dist", "initiative", "alive", "level")}
        row = {"id": 9999, "ap": 3.0, "rmin": 1.0, "rmax": 4.0,
               "damage": 20.0, "heal": 0.0, "element": 0, "ally": False,
               "mult_dealt": [0.0, 0.0, 0.0, 10.0, 0.0],
               "mult_received": [0.0, 0.0, 0.0, -5.0, 0.0],
               "mult_dealt_duration": -1.0, "mult_received_duration": 2.0}
        build_dataset._fill_ally(
            0, 0, 10, {10: [("FakeCls", [row])]}, 4,
            np.random.default_rng(0), tables, spec, {}, [],
            np.zeros((2, 1), dtype="<U24"), regime=None)
        self.assertEqual([0.0, 0.0, 0.0, 10.0, 0.0],
                         tables["spell_mult_dealt"][0, 0, 0].tolist())
        self.assertEqual([0.0, 0.0, 0.0, -5.0, 0.0],
                         tables["spell_mult_received"][0, 0, 0].tolist())
        self.assertEqual(-1.0, float(tables["spell_mult_dealt_duration"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_mult_received_duration"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_mult_dealt"][0, 0, 1].sum()))


class MultiElementSlotTests(unittest.TestCase):
    """w27: the Touch slot's `damage` already summed every damage row;
    `damage_elem` splits that same sum by element (env order) so a corpus
    builder can price each element at its own resistance. Kit ordering
    reads `damage` and is unchanged."""

    def _slot(self, level):
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data.slot(level)

    def test_two_element_level_splits_the_summed_damage(self):
        # NdS convention: fire 2d6 (EV 7) + water 1d4 (EV 2.5), duration 0.
        level = {"spellId": 1, "apCost": 4, "minRange": 1, "range": 3, "effects": [
            {"effectId": 99, "diceNum": 2, "diceSide": 6, "duration": 0, "value": 0},
            {"effectId": 96, "diceNum": 1, "diceSide": 4, "duration": 0, "value": 0}]}
        row = self._slot(level)
        self.assertEqual(9.5, row["damage"])
        self.assertEqual([0.0, 0.0, 7.0, 2.5, 0.0], row["damage_elem"])
        self.assertEqual(sum(row["damage_elem"]), row["damage"])
        self.assertEqual(2, row["element"])   # dominant fire, unchanged

    def test_padding_rows_carry_a_zero_vector(self):
        data = TouchData.__new__(TouchData)
        data.monsters = {999: {"spells": []}}
        data.by_spell = {}
        kit = data.kit(999, 2)
        for row in kit:
            self.assertEqual([0.0] * 5, row["damage_elem"])
            self.assertEqual(0.0, row["damage"])


class PositionalRetentionSyntheticTests(unittest.TestCase):
    """Synthetic (labelled) slot rows: the retention predicate is data-independent.

    One single-effect level per positional id, run through `slot()` on a
    constructor-less `TouchData` (the `ExpectedTests` pattern) with an empty
    monster table, so no fetched Touch corpus is needed or faked. The raw-table
    witnesses are in `PositionalRetentionRawTableTests` below.
    """

    CASES = ((400, "glyph"), (401, "glyph"), (1091, "glyph"), (402, "glyph"),
             (4, "teleport"), (8, "swap"), (50, "carry"),
             (1106, "teleport"), (1105, "teleport"), (1100, "teleport"),
             (1099, "teleport"), (2949, "teleport"))

    @staticmethod
    def _slot(effect_id):
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        level = {"spellId": 1, "apCost": 2, "minRange": 0, "range": 3, "effects": [
            {"effectId": effect_id, "diceNum": 0, "diceSide": 0,
             "duration": 0, "triggers": "I", "value": 0}]}
        return data.slot(level)

    def test_positional_only_levels_are_retained_and_labelled_unmodelled(self):
        for effect_id, kind in self.CASES:
            with self.subTest(effect_id=effect_id):
                self.assertEqual(kind, MECHANIC_BY_EFFECT[effect_id])
                row = self._slot(effect_id)
                self.assertIsNotNone(row)
                self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
                self.assertEqual([kind], row["mechanics"])
                self.assertEqual([kind], row["unmodelled"])

    def test_effect_with_no_mechanic_and_no_dice_still_drops(self):
        self.assertIsNone(self._slot(999999))


def _touch_eff(eid, lo, hi, value=0, duration=0, triggers="I"):
    """One synthetic (labelled) spelllevels_fr-shaped effect row."""
    return {"effectId": eid, "diceNum": lo, "diceSide": hi, "value": value,
            "duration": duration, "triggers": triggers}


def _touch_level(effects, spell_id=1):
    return {"spellId": spell_id, "apCost": 3, "minRange": 1, "range": 4,
            "effects": list(effects)}


class TriggeredStateSlotTests(unittest.TestCase):
    """Slot retention/pricing for TB/TE/state rows, no corpus needed.

    Synthetic (labelled) rows shaped like the shipped spelllevels rows:
    66/326 poison (98 TB dur2 dice 3-4), 282/1406 (100 TE dur3 dice 1-5),
    851/4721 (950 value12 dur2), 852/4726 (951 value12), 469/2343 mixed
    (99 I 11-25 + 99 TB 10 dur1). Before this channel `slot()` skipped
    every duration!=0 effect, so the pure rows returned `None` and the
    mixed row priced its I line with no tick at all.
    """

    @staticmethod
    def _slot(level):
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data.slot(level)

    def test_pure_tb_poison_retained_instant_zero_tick_priced(self):
        row = self._slot(_touch_level(
            [_touch_eff(98, 3, 4, duration=2, triggers="TB")], 66))
        self.assertIsNotNone(row)
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(3.5, row["triggered_start_of_turn"])
        self.assertEqual(0.0, row["triggered_end_of_turn"])
        self.assertEqual(4, row["element"])          # Air, the tick's element
        self.assertEqual(2.0, row["duration"])

    def test_pure_te_retained_instant_zero_tick_priced(self):
        row = self._slot(_touch_level(
            [_touch_eff(100, 1, 5, duration=3, triggers="TE")], 282))
        self.assertIsNotNone(row)
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(3.0, row["triggered_end_of_turn"])
        self.assertEqual(0.0, row["triggered_start_of_turn"])
        self.assertEqual(3.0, row["duration"])

    def test_state_only_retained_with_state_keys(self):
        row = self._slot(_touch_level(
            [_touch_eff(950, 0, 0, value=12, duration=2)], 851))
        self.assertIsNotNone(row)
        self.assertEqual(0.0, row["damage"])
        self.assertEqual((12.0, 2.0, 0.0), (row["state_add"],
                                            row["state_duration"],
                                            row["state_remove"]))
        self.assertEqual(["state_add"], row["mechanics"])
        self.assertEqual(["state_add"], row["unmodelled"])

    def test_state_remove_only_retained_with_state_keys(self):
        row = self._slot(_touch_level(
            [_touch_eff(951, 0, 0, value=12)], 852))
        self.assertIsNotNone(row)
        self.assertEqual((0.0, 12.0), (row["state_add"], row["state_remove"]))
        self.assertEqual(["state_remove"], row["mechanics"])

    def test_mixed_instant_is_the_i_partition_only(self):
        row = self._slot(_touch_level([
            _touch_eff(99, 11, 25), _touch_eff(99, 10, 0, duration=1, triggers="TB")], 469))
        self.assertIsNotNone(row)
        # I partition priced alone (tier-max/dominant, live scale): the TB
        # dice are the tick, never also the instant hit.
        self.assertEqual(18.0, row["damage"])
        self.assertEqual(10.0, row["triggered_start_of_turn"])
        self.assertEqual(2, row["element"])          # Fire
        self.assertEqual(1.0, row["duration"])

    def test_fallback_tb_lumps_into_the_instant_with_zero_ticks(self):
        # Synthetic (labelled): non-uniform TB durations refuse the split;
        # the live fallback lumps every damage effect into the instant.
        row = self._slot(_touch_level([
            _touch_eff(99, 10, 10),
            _touch_eff(99, 5, 5, duration=1, triggers="TB"),
            _touch_eff(99, 6, 6, duration=2, triggers="TB")]))
        self.assertIsNotNone(row)
        self.assertEqual(10.0, row["damage"])
        self.assertEqual((0.0, 0.0), (row["triggered_start_of_turn"],
                                      row["triggered_end_of_turn"]))
        self.assertEqual(2.0, row["duration"])

    def test_non_triggered_pricing_is_unchanged(self):
        # Pinned legacy `_expected` (NdS) pricing for a spell with no TB/TE
        # partition: 11d25 -> 143.0, tick/state columns present and zero.
        row = self._slot(_touch_level([_touch_eff(99, 11, 25)], 469))
        self.assertIsNotNone(row)
        self.assertEqual(143.0, row["damage"])
        self.assertEqual((0.0, 0.0, 0.0, 0.0, 0.0),
                         (row["triggered_start_of_turn"],
                          row["triggered_end_of_turn"], row["state_add"],
                          row["state_remove"], row["state_duration"]))

    def test_deactivated_952_retains_nothing(self):
        self.assertIsNone(self._slot(_touch_level(
            [_touch_eff(952, 0, 0, value=56, duration=2)])))
class LimitCarryTests(unittest.TestCase):
    """`slot()` carries the shipped cast limits off the Touch level row,
    verbatim, without touching pricing or retention."""

    @staticmethod
    def _data():
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        return data

    def test_slot_carries_limits_and_prices_as_before(self):
        level = {"spellId": 66, "apCost": 3, "minRange": 1, "range": 4,
                 "maxCastPerTurn": 0, "maxCastPerTarget": 1,
                 "maxCastPerFight": 0, "initialCooldown": 2,
                 "globalCooldown": -1,
                 "minCastInterval": 5,
                 "effects": [{"effectId": 98, "diceNum": 3, "diceSide": 4,
                              "duration": 0, "triggers": "I", "value": 0}]}
        row = self._data().slot(level)
        self.assertIsNotNone(row)
        self.assertEqual(7.5, row["damage"])   # touch NdS expectation: 3 * (4+1)/2
        self.assertEqual((0.0, 1.0, 0.0, 2.0, -1.0),
                         (row["max_cast_turn"], row["max_cast_target"],
                          row["max_cast_fight"], row["initial_cooldown"],
                          row["global_cooldown"]))
        self.assertEqual(5.0, row["min_cast_interval"],
                         "minCastInterval rides the env cooldown counter "
                         "(env.LIMIT_TABLES client arithmetic)")

    def test_slot_without_limit_fields_defaults_zero(self):
        level = {"spellId": 1, "apCost": 2, "minRange": 0, "range": 2,
                 "effects": [{"effectId": 100, "diceNum": 5, "diceSide": 5,
                              "duration": 0, "triggers": "I", "value": 0}]}
        row = self._data().slot(level)
        self.assertEqual((0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                         (row["max_cast_turn"], row["max_cast_target"],
                          row["max_cast_fight"], row["initial_cooldown"],
                          row["global_cooldown"], row["min_cast_interval"]))

    def test_shipped_poison66_level_carries_per_target_one(self):
        raw = ROOT / "recon" / "static" / "raw" / "class_SpellLevels.json"
        if not raw.is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        level = json.loads(raw.read_text(encoding="utf-8"))["326"]
        self.assertEqual(66, level["spellId"])
        row = self._data().slot(level)
        if row is None:
            # Effect 98 carries duration 2, so the immediate-damage slot()
            # drops it as over-time; the limit fields are still on the level
            # row the corpus builders read. Pin the raw witness itself.
            self.assertEqual(1, level["maxCastPerTarget"])
        else:
            self.assertEqual(1.0, row["max_cast_target"])

    def test_build_dataset_emits_touch_row_limits(self):
        # A fake Touch source whose kit row carries limits: build_dataset's
        # enemy loop must land them in the spell_* tables (invented rows
        # register zero -- covered by the registration tests).
        kit_row = {"ap": 3.0, "rmin": 1.0, "rmax": 4.0, "damage": 10.0,
                   "heal": 0.0, "element": 0, "ally": False,
                   "max_cast_turn": 1.0, "max_cast_target": 2.0,
                   "max_cast_fight": 7.0, "initial_cooldown": 3.0,
                   "global_cooldown": 4.0, "min_cast_interval": 6.0}

        class FakeTouch:
            def monster_rows(self):
                return [{"id": 424242, "is_boss": False, "spells": [66],
                         "grades": [{"grade": 1, "level": 10,
                                     "life_points": 100, "action_points": 6,
                                     "movement_points": 3,
                                     "neutral_res": 0, "earth_res": 0,
                                     "fire_res": 0, "water_res": 0,
                                     "air_res": 0}]}]

            def kit(self, monster_id, slots, grade=1):
                return [dict(kit_row)] + [dict(kit_row)] * (slots - 1)

            def summon_line(self, ids, level):
                return 0, 0.0, 0.0

            def boss_levels(self):
                return {}

        data = build_dataset.build(4, 3, touch=FakeTouch())
        for key, want in (("spell_max_cast_turn", 1.0),
                          ("spell_max_cast_target", 2.0),
                          ("spell_max_cast_fight", 7.0),
                          ("spell_initial_cooldown", 3.0),
                          ("spell_global_cooldown", 4.0),
                          ("spell_min_cast_interval", 6.0)):
            self.assertIn(key, data)
            self.assertTrue((data[key][:, 1:, 0] == want).any(), key)

    def test_official_limit_join_has_no_unmatched_spells(self):
        # The official-row join (`build_dataset._official_level_limits`):
        # every official spell resolves to a graph level (exact level id
        # where the encyclopedia carries one, nearest level otherwise), so
        # a corpus build reports zero unmatched joins.
        stats = {}
        build_dataset.build(2, 1, stats=stats)
        join = stats["official_limit_join"]
        self.assertEqual(0, join["unmatched"])
        self.assertGreater(join["exact"], 0)
        self.assertGreater(join["nearest"], 0)


class PositionalRetentionRawTableTests(unittest.TestCase):
    """Real boss/mini witnesses joined in-test from `recon/static/raw`.

    Each witness spell's first shipped level carries exactly one positional
    effect and nothing else, so pre-wave `slot()` returned `None` (zero
    damage/heal, no kill/push/AP/MP/summon column) and the spell vanished from
    its 4-slot kit; post-wave it is retained, zero-priced, labelled unmodelled.
    """

    # (monster id, FR name from class_Monsters_fr, spell id, kind, level id, effects)
    WITNESSES = (
        (2408, "Boombata le Garde", 303, "glyph", 1511, [400]),
        (3179, "Krokillage la Marine", 2968, "glyph", 19163, [401]),
        (943, "Sphincter Cell", 1016, "teleport", 5546, [4]),
        (1072, "Tynril Consterné", 1060, "swap", 5766, [8]),
    )
    # 3179: 3 since the parry settlement (w49-parryfix): spell 2965
    # (162 parry) now retains its slot via the parry columns instead
    # of dropping unpriced -- it previously priced ap_delta 0 on the
    # vocab-less path and vanished from the kit.
    REAL_ROWS = {2408: 2, 3179: 3, 943: 3, 1072: 2}   # non-padding rows in kit(., 4)

    @classmethod
    def setUpClass(cls):
        raw = ROOT / "recon" / "static" / "raw"
        if not (raw / "class_SpellLevels.json").is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        cls.monsters_fr = json.loads((raw / "class_Monsters_fr.json").read_text("utf-8", encoding="utf-8"))
        levels = json.loads((raw / "class_SpellLevels.json").read_text("utf-8", encoding="utf-8"))
        cls.touch = TouchData.__new__(TouchData)
        cls.touch.monsters = json.loads((raw / "class_Monsters.json").read_text("utf-8", encoding="utf-8"))
        cls.touch.levels = levels
        cls.touch.by_spell = {}
        for row in levels.values():
            cls.touch.by_spell.setdefault(int(row["spellId"]), []).append(row)
        for rows in cls.touch.by_spell.values():
            rows.sort(key=lambda r: int(r.get("id") or 0))

    def test_reproduced_boss_species_retain_their_positional_spell(self):
        for mid, fr_name, spell_id, kind, level_id, effect_ids in self.WITNESSES:
            with self.subTest(monster_id=mid, spell_id=spell_id):
                monster = self.monsters_fr[str(mid)]
                self.assertEqual(fr_name, monster["nameId"])
                self.assertTrue(monster["isBoss"] or monster["isMiniBoss"])
                self.assertIn(spell_id, monster["spells"])
                level = self.touch._level_for(spell_id)
                self.assertEqual(level_id, level["id"])
                self.assertEqual(effect_ids,
                                 [int(e["effectId"]) for e in level["effects"]])
                for eid in effect_ids:
                    self.assertEqual(kind, MECHANIC_BY_EFFECT[eid])
                row = self.touch.slot(level)
                self.assertIsNotNone(row)
                self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
                self.assertEqual([kind], row["mechanics"])
                self.assertEqual([kind], row["unmodelled"])
                kit = self.touch.kit(mid, 4, 1)
                self.assertEqual(4, len(kit))
                self.assertIn(kind, {k for r in kit for k in (r.get("mechanics") or [])})
                real = [r for r in kit if r.get("mechanics") is not None]
                self.assertEqual(self.REAL_ROWS[mid], len(real))

    def test_boss_kits_without_positional_spells_are_unchanged(self):
        # Precondition, joined from the raw tables: no first level of either
        # boss kit carries a positional effect id, so the widened predicate
        # cannot reach them; the pinned kit damages are the pre-wave rows.
        positional = {400, 401, 1091, 4, 8, 50}
        expected = {230: [208.0, 88.0, 0.0, 0.0],     # Le Chouque (boss)
                    252: [325.5, 0.0, 0.0, 0.0]}     # Coffre des Forgerons (boss)
        for mid, damages in expected.items():
            with self.subTest(monster_id=mid):
                monster = self.monsters_fr[str(mid)]
                self.assertTrue(monster["isBoss"])
                for spell_id in monster["spells"]:
                    level = self.touch._level_for(spell_id)
                    self.assertFalse(
                        positional & {int(e["effectId"]) for e in level["effects"]})
                kit = self.touch.kit(mid, 4, 1)
                self.assertEqual(damages, [r["damage"] for r in kit])


def _exec_touch_eff(effect_id, dice_num, dice_side, duration=0, value=0):
    return {"effectId": effect_id, "diceNum": dice_num, "diceSide": dice_side,
            "duration": duration, "triggers": "I", "value": value}


class ExecuteSpellTouchSyntheticTests(unittest.TestCase):
    """Synthetic (labelled) 792/1160 slot pricing on a constructor-less
    `TouchData` (the w8 pattern): `by_spell` levels shaped like
    `spelllevels_fr` rows, sorted by level id as `__init__` sorts them.
    Touch sums damage lines (NdS `_expected`), unlike the live tier rule:
    parent 1d6 = 3.5 plus exec rank2 4d6 = 14.0 totals 17.5.
    """

    def _data(self, by_spell, monsters=None):
        data = TouchData.__new__(TouchData)
        data.monsters = monsters or {}
        data.by_spell = by_spell
        return data

    def _exec_levels(self):
        return {7002: [
            {"id": 9011, "spellId": 7002, "apCost": 3, "minRange": 1, "range": 4,
             "effects": [_exec_touch_eff(99, 2, 6)]},
            {"id": 9012, "spellId": 7002, "apCost": 3, "minRange": 1, "range": 4,
             "effects": [_exec_touch_eff(99, 4, 6)]}]}

    def test_1160_rank2_damage_inlines_and_value_is_ignored(self):
        data = self._data(self._exec_levels())
        parent = {"id": 9001, "spellId": 7001, "apCost": 4, "minRange": 1,
                  "range": 5, "effects": [
                      _exec_touch_eff(1160, 7002, 2, value=999),
                      _exec_touch_eff(99, 1, 6)]}
        row = data.slot(parent)
        self.assertIsNotNone(row)
        self.assertEqual(17.5, row["damage"])       # 3.5 parent + 14.0 rank2
        self.assertEqual((4.0, 5.0), (row["ap"], row["rmax"]))  # parent's own

    def test_792_rank1_damage_inlines(self):
        data = self._data(self._exec_levels())
        parent = {"id": 9002, "spellId": 7001, "apCost": 4, "minRange": 1,
                  "range": 5, "effects": [_exec_touch_eff(792, 7002, 1)]}
        row = data.slot(parent)
        self.assertEqual(7.0, row["damage"])        # 2 * (6+1)/2 rank1 only

    def test_exec_summon_ids_and_mechanics_inline(self):
        by_spell = {7002: [
            {"id": 9011, "spellId": 7002, "apCost": 3, "minRange": 1, "range": 4,
             "effects": [_exec_touch_eff(181, 77, 1)]}]}
        data = self._data(by_spell, monsters={"77": {"id": 77}})
        parent = {"id": 9003, "spellId": 7001, "apCost": 4, "minRange": 0,
                  "range": 0, "effects": [_exec_touch_eff(1160, 7002, 1)]}
        row = data.slot(parent)
        self.assertIsNotNone(row)
        self.assertEqual([77], row["summon_ids"])
        self.assertIn("invoke", row["mechanics"])
        self.assertTrue(row["ally"])                # summoned -> friendly pool

    def test_cycle_stops_at_reentry(self):
        # A(8001) -> B(8002) -> A(8001 same level): B's damage lands once.
        by_spell = {
            8001: [{"id": 9101, "spellId": 8001, "apCost": 2, "minRange": 1,
                    "range": 3, "effects": [_exec_touch_eff(1160, 8002, 1)]}],
            8002: [{"id": 9111, "spellId": 8002, "apCost": 2, "minRange": 1,
                    "range": 3, "effects": [
                        _exec_touch_eff(99, 2, 6), _exec_touch_eff(1160, 8001, 1)]}]}
        data = self._data(by_spell)
        row = data.slot(by_spell[8001][0])
        self.assertIsNotNone(row)
        self.assertEqual(7.0, row["damage"])

    def test_anomaly_ranks_contribute_parent_only(self):
        data = self._data(self._exec_levels())
        for rank in (0, 9):
            with self.subTest(rank=rank):
                parent = {"id": 9004, "spellId": 7001, "apCost": 4,
                          "minRange": 1, "range": 5, "effects": [
                              _exec_touch_eff(1160, 7002, rank),
                              _exec_touch_eff(99, 1, 6)]}
                self.assertEqual(3.5, data.slot(parent)["damage"])

    def test_empty_normal_target_contributes_crit_list(self):
        # Client empty-normal fallback (script.js:86215): exec target
        # level 9011 normal=[] crit=[99 2d6] prices 7.0 in touch slot
        # (normal tier expansion, flag False) -- spell 6061/6063 shape.
        by_spell = {7002: [
            {"id": 9011, "spellId": 7002, "apCost": 3, "minRange": 1, "range": 4,
             "effects": [], "criticalEffect": [_exec_touch_eff(99, 2, 6)]}]}
        data = self._data(by_spell)
        parent = {"id": 9006, "spellId": 7001, "apCost": 4, "minRange": 1,
                  "range": 5, "effects": [_exec_touch_eff(1160, 7002, 1)]}
        row = data.slot(parent)
        self.assertIsNotNone(row)
        self.assertEqual(7.0, row["damage"])

    def test_constructor_less_without_by_spell_skips_not_crashes(self):
        data = TouchData.__new__(TouchData)
        data.monsters = {}
        parent = {"id": 9005, "spellId": 7001, "apCost": 4, "minRange": 1,
                  "range": 5, "effects": [_exec_touch_eff(1160, 7002, 1)]}
        self.assertIsNone(data.slot(parent))


class ExecuteSpellTouchRawTableTests(unittest.TestCase):
    """Shipped witness joined from `recon/static/raw` (no fetched corpus):
    spell 1741 level 9171's only effect is 792 -> 1742 rank 1; level 9176
    carries four steals at diceNum 13 / diceSide 18. Touch `_expected`
    reads NdS (13 * 19/2 = 123.5 each, summed = 494.0) -- the pre-existing
    touch convention for every such row, exec or not."""

    @classmethod
    def setUpClass(cls):
        raw = ROOT / "recon" / "static" / "raw"
        if not (raw / "class_SpellLevels.json").is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        levels = json.loads((raw / "class_SpellLevels.json").read_text("utf-8", encoding="utf-8"))
        cls.touch = TouchData.__new__(TouchData)
        cls.touch.monsters = json.loads((raw / "class_Monsters.json").read_text("utf-8", encoding="utf-8"))
        cls.touch.levels = levels
        cls.touch.by_spell = {}
        for row in levels.values():
            cls.touch.by_spell.setdefault(int(row["spellId"]), []).append(row)
        for rows in cls.touch.by_spell.values():
            rows.sort(key=lambda r: int(r.get("id") or 0))  # TouchData.__init__ order

    def test_shipped_1741_slot_prices_exec_damage(self):
        level = self.touch._level_for(1741)
        self.assertEqual(9171, level["id"])
        self.assertEqual([(792, 1742, 1)],
                         [(e["effectId"], e["diceNum"], e["diceSide"])
                          for e in level["effects"]])
        exec_level = self.touch.by_spell[1742][0]
        self.assertEqual(9176, exec_level["id"])
        row = self.touch.slot(level)
        self.assertIsNotNone(row)
        self.assertEqual(4 * 13 * 19 / 2.0, row["damage"])
        self.assertTrue(row["saturates_feature"])

    def test_id_order_equals_client_rank_order_for_every_exec_target(self):
        # Touch `by_spell` is sorted by level id; rank indexing is correct
        # shipped iff id order == `class_Spells.spellLevels` (client order)
        # for every executed-spell target. Only 2322/2323 differ, neither
        # a target (see ordering proof in test_live_adapter_mech).
        raw = ROOT / "recon" / "static" / "raw"
        spells_raw = json.loads((raw / "class_Spells.json").read_text("utf-8", encoding="utf-8"))
        targets = {int(e["diceNum"])
                   for rows in self.touch.by_spell.values() for row in rows
                   for e in (row.get("effects") or [])
                   if int(e.get("effectId") or -1) in (792, 1160)}
        self.assertTrue(targets)
        for tid in targets:
            self.assertEqual(spells_raw[str(tid)]["spellLevels"],
                             [r["id"] for r in self.touch.by_spell[tid]],
                             "exec target %d id order != client order" % tid)
        self.assertFalse({2322, 2323} & targets)


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (TOUCH / "monsters_fr.json").is_file():
            raise unittest.SkipTest("touch tables not fetched")
        cls.touch = TouchData(TOUCH)

    def test_kit_is_padded_to_slots_and_ordered_by_damage(self):
        kit = self.touch.kit(31, 4, 1)
        self.assertEqual(len(kit), 4)
        damage = [row["damage"] for row in kit]
        self.assertEqual(damage, sorted(damage, reverse=True))
        self.assertGreater(damage[0], 0.0)

    def test_monster_rows_keep_the_cache_key_names(self):
        rows = self.touch.monster_rows()
        self.assertTrue(rows)
        keys = set(rows[0]["grades"][0])
        for needed in ("level", "life_points", "action_points", "movement_points",
                       "neutral_res", "earth_res", "fire_res", "water_res", "air_res"):
            self.assertIn(needed, keys)

    def test_bosses_survive_the_translation(self):
        rows = self.touch.monster_rows()
        self.assertGreater(sum(1 for r in rows if r["is_boss"]), 100)

    def test_live_kits_match_the_fetched_tables_exactly(self):
        """The monster side's own spells must reproduce, row for row.

        Monster spell ids carry one level row each; player spells on the same boards carry
        six, and the client casts them at a level of its own choosing. Only the monster side
        can pin the row the corpus should use, so that is what this checks.
        """
        if not BOARDS.is_file():
            self.skipTest("no live fight boards on this machine")
        kits = {}
        for line in BOARDS.read_text(encoding="utf-8").splitlines():
            for f in (json.loads(line).get("board") or {}).get("fighters", []):
                if not f.get("is_monster"):
                    continue
                for s in (f.get("spells") or []):
                    if isinstance(s, dict):
                        kits.setdefault(s["id"], s)
        checked = 0
        for spell_id, live in kits.items():
            rows = self.touch.by_spell.get(spell_id) or []
            if not rows:
                continue
            chosen = self.touch._level_for(spell_id)
            self.assertIsNotNone(chosen, "no level row for live spell %s" % spell_id)
            self.assertEqual((chosen.get("apCost"), chosen.get("minRange"),
                              chosen.get("range")),
                             (live.get("ap_cost"), live.get("min_range"), live.get("range")),
                             "the chosen spell level is not what the client casts for"
                             " %s (%s)" % (spell_id, live.get("name")))
            checked += 1
        self.assertGreaterEqual(checked, 12, "expected at least the 12 captured kits")

    def test_slot_uses_only_the_immediate_damage_effects(self):
        slot = self.touch.slot(dict(REAL_LEVEL))
        self.assertEqual(slot["damage"], 5 * 7 / 2.0)
        self.assertEqual([0.0, 0.0, 0.0, 5 * 7 / 2.0, 0.0], slot["damage_elem"])
        self.assertEqual(slot["heal"], 0.0)
        self.assertEqual(slot["rmax"], 2.0)
        self.assertFalse(slot["ally"])


class GeneratorTests(unittest.TestCase):
    def test_real_source_produces_nonzero_enemy_damage(self):
        if not (TOUCH / "monsters_fr.json").is_file():
            self.skipTest("touch tables not fetched")
        stats = {}
        data = build_dataset.build(64, 11, touch=TouchData(TOUCH), stats=stats)
        damage = data["spell_damage"]
        self.assertEqual(damage.ndim, 3, "tables are [samples, actors, slots]; a max over "
                                          "the wrong axis silently counts padding as enemies")
        occupied = data["hp"][:, 1:] > 0
        damaging = (damage[:, 1:].max(axis=2) > 0) & occupied
        self.assertGreater(int(occupied.sum()), 0)
        self.assertTrue(damaging.any(axis=1).all(), "a sample whose enemies cannot hurt you")
        self.assertEqual(int(damaging.sum()), int(occupied.sum()),
                         "every real enemy must carry a damaging line, not just the sample")
        self.assertGreater(float(damage[damage > 0].mean()), 0.0)
        self.assertGreater(stats["real_kit_slots"], 0)
        self.assertEqual(stats["source"], "dofus touch client data tables")

    def test_invented_path_still_works_and_says_so(self):
        stats = {}
        data = build_dataset.build(32, 5, stats=stats)
        self.assertEqual(stats["source"],
                         "data/cache (community database + invented enemy loadouts)")
        self.assertGreater(float(data["spell_damage"][:, 1:].max()), 0.0)

    def test_enemy_power_is_the_harvested_constant_for_boss_and_trash(self):
        # permanent_damage_percent is 10 for every harvested fighter; the
        # old split (boss 10+1.5*level, trash 0) invented two powers.
        data = build_dataset.build(64, 5)
        occupied = data["hp"][:, 1:] > 0
        self.assertGreater(int(occupied.sum()), 0)
        self.assertTrue((data["power"][:, 1:][occupied] == 10.0).all())
        boss = occupied & data["boss"][:, 1:]
        self.assertGreater(int(boss.sum()), 0,
                           "seeded corpus must exercise the boss slot")
        self.assertTrue((data["power"][:, 1:][boss] == 10.0).all())

    def test_cache_path_initiative_is_the_documented_level_fallback(self):
        # monsters_full.json grades carry no agility (verified key set), so
        # the cache path cannot read 4x agility: documented fallback 4x level
        # for enemies and player alike, replacing level+rng.
        data = build_dataset.build(64, 5)
        occupied = data["hp"][:, 1:] > 0
        self.assertTrue(
            (data["initiative"][:, 1:][occupied]
             == 4.0 * data["level"][:, 1:][occupied]).all())
        self.assertTrue(
            (data["initiative"][:, 0] == 4.0 * data["level"][:, 0]).all())

    def test_touch_enemy_initiative_is_four_times_raw_grade_agility(self):
        if not (TOUCH / "monsters_fr.json").is_file():
            self.skipTest("touch tables not fetched")
        touch = TouchData(TOUCH)
        data = build_dataset.build(64, 11, touch=touch)
        checked = 0
        for b in range(data["hp"].shape[0]):
            for slot in range(1, data["hp"].shape[1]):
                if data["hp"][b, slot] <= 0:
                    continue
                mid = int(data["monster_id"][b, slot])
                raw = touch.monster(mid)
                self.assertIsNotNone(raw)
                matches = [g for g in touch.grades(raw)
                           if int(g.get("level") or 0) == int(data["level"][b, slot])
                           and float(g.get("lifePoints") or 0) == float(data["hp"][b, slot])]
                self.assertEqual(1, len(matches),
                                 f"raw grade for monster {mid} at test slot")
                self.assertEqual(4.0 * float(matches[0]["agility"]),
                                 float(data["initiative"][b, slot]))
                checked += 1
        self.assertGreater(checked, 0)

    def test_a_missing_table_refuses_rather_than_inventing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                TouchData(pathlib.Path(tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
