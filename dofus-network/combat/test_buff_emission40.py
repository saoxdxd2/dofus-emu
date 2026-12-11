"""Buff pricing + emission (w40): shipped buff effects price non-zero into
heuristic.py's `spell_buff_*` columns instead of valuing at 0.

Effect ids are pinned against `recon/static/raw/class_Effects.json`
templates/characteristics and shipped `data/game_graph/spells.jsonl`
witness rows (spell 261 level 1301, spell 48 level 236, spell 42 level
206, spell 9 level 41, spell 967 level 5302, spell 16 level 76, spell 0
level 10461), not invented dice.
"""

import unittest

from combat.encounter.env import Config
from combat.encounter.live_adapter import (MECH_TABLE_ROW_KEYS,
                                           FightAdapter,
                                           _apply_triggered_split,
                                           _mechanic_vocab,
                                           expected_damage,
                                           expected_damage_by_elem,
                                           mechanic_columns_jsonl,
                                           spell_row_from_level,
                                           triggered_start_of_turn)
from combat.encounter.mechanics import buff_columns_for_effects


def _jsonl(eid, lo, hi=0, value=0, duration=1):
    return {"effect_id": eid, "dice_num": lo, "dice_side": hi,
            "value": value, "duration": duration}


def _raw(eid, lo, hi=0, value=0, duration=1):
    return {"effectId": eid, "diceNum": lo, "diceSide": hi,
            "value": value, "duration": duration}


def _assert_all_zero(test, buff):
    test.assertEqual(0.0, buff["buff_ap"])
    test.assertEqual(0.0, buff["buff_mp"])
    test.assertEqual(0.0, buff["buff_power"])
    test.assertEqual(0.0, buff["buff_range"])
    test.assertEqual([0.0] * 5, list(buff["buff_resist"]))
    test.assertEqual(0.0, buff["buff_shield"])
    test.assertEqual(0.0, buff["buff_duration"])


class BuffPricingTests(unittest.TestCase):
    """`mechanics.buff_columns_for_effects`, both key conventions."""

    def test_ap_mp_families(self):
        # 111 "#1{~1~2 to }#2 AP" char1; 120 "+#1 to #2 AP" char0.
        self.assertEqual(3.0, buff_columns_for_effects([_jsonl(111, 2, 4)])["buff_ap"])
        self.assertEqual(8.0, buff_columns_for_effects([_jsonl(120, 7, 9)])["buff_ap"])
        # 128 "#1{~1~2 to }#2 MP" char23; 78 "+#1 to #2 MP" char0.
        self.assertEqual(2.0, buff_columns_for_effects([_jsonl(128, 1, 3)])["buff_mp"])
        self.assertEqual(2.0, buff_columns_for_effects([_jsonl(78, 2)])["buff_mp"])

    def test_power_and_range_families(self):
        # 138 "#1{~1~2 to }#2 Power" char17 (the %power characteristic).
        self.assertEqual(150.0,
                         buff_columns_for_effects([_jsonl(138, 100, 200)])["buff_power"])
        # 117 "#1{~1~2 to }#2 Range" char19; 136 "Increases caster's range by...".
        self.assertEqual(2.0, buff_columns_for_effects([_jsonl(117, 2)])["buff_range"])
        self.assertEqual(4.0, buff_columns_for_effects([_jsonl(136, 4)])["buff_range"])

    def test_resist_percent_families_per_element(self):
        # 210 Earth char33, 211 Water char35, 212 Air char36, 213 Fire
        # char34, 214 Neutral char37; slots are ELEMENTS order
        # (neutral, earth, fire, water, air).
        cases = [(210, 1), (211, 3), (212, 4), (213, 2), (214, 0)]
        for eid, slot in cases:
            with self.subTest(effect=eid):
                resist = buff_columns_for_effects([_jsonl(eid, 20, 30)])["buff_resist"]
                self.assertEqual(25.0, resist[slot])
                self.assertEqual(25.0, sum(resist))
        # 1076 "#1{~1~2 to }#2% Resistance" char101 names no element: all slots.
        self.assertEqual([50.0] * 5,
                         list(buff_columns_for_effects([_jsonl(1076, 50)])["buff_resist"]))

    def test_raw_d2o_convention_force_min_max(self):
        # Raw rows carry the same min/max numerals for forceMinMax buffs:
        # 111 diceNum 1/diceSide 3 is +2 AP EV, not NdS.
        self.assertEqual(2.0, buff_columns_for_effects([_raw(111, 1, 3)])["buff_ap"])
        resist = buff_columns_for_effects([_raw(210, 21, 30)])["buff_resist"]
        self.assertEqual(25.5, resist[1])   # spell 728-class row, earth slot

    def test_shield_reuses_shield_points_pricing(self):
        # 1040 flat "#1 to #2 Shield"; 1039 %HP; 2849 %level (no ctx -> 0).
        self.assertEqual(150.0,
                         buff_columns_for_effects([_jsonl(1040, 150)])["buff_shield"])
        self.assertEqual(100.0, buff_columns_for_effects(
            [_jsonl(1039, 10)], caster_max_hp=1000)["buff_shield"])
        self.assertEqual(54.0, buff_columns_for_effects(
            [_jsonl(2849, 100)], caster_level=54)["buff_shield"])
        self.assertEqual(0.0, buff_columns_for_effects([_jsonl(1039, 10)])["buff_shield"])

    def test_buff_duration_is_last_priced_buff_row_verbatim(self):
        # w49-gereg: the exact buff armed rounds ride the buff dict --
        # the last *priced* buff row's own duration (-1 permanent
        # verbatim, mirroring state/erosion durations); a non-buff row
        # with a longer duration never wins this slot.
        self.assertEqual(2.0, buff_columns_for_effects(
            [_jsonl(100, 5, 6, duration=5),
             _jsonl(111, 1, duration=2)])["buff_duration"])
        # Identical-to-fallback still emits (uniform under mech-tables).
        self.assertEqual(3.0, buff_columns_for_effects(
            [_jsonl(138, 10, duration=3)])["buff_duration"])
        # Permanent buff: -1 verbatim, never the mechanic-max 0.
        self.assertEqual(-1.0, buff_columns_for_effects(
            [_jsonl(111, 1, duration=-1)])["buff_duration"])
        # Multiple priced buff rows: last wins (one scalar slot).
        self.assertEqual(9.0, buff_columns_for_effects(
            [_jsonl(111, 1, duration=3),
             _jsonl(128, 1, duration=9)])["buff_duration"])
        # Raw convention prices identically.
        self.assertEqual(4.0, buff_columns_for_effects(
            [_raw(210, 10, duration=4)])["buff_duration"])

    def test_buff_duration_unpriced_rows_do_not_win(self):
        # Sentinel rows (amount 0) and range-gated rows price no pool,
        # so their durations never win the armed-rounds slot.
        self.assertEqual(0.0, buff_columns_for_effects(
            [_jsonl(111, 10000, duration=7)])["buff_duration"])
        self.assertEqual(0.0, buff_columns_for_effects(
            [_jsonl(117, 2, duration=4)], range_can_boost=False)["buff_duration"])
        self.assertEqual(4.0, buff_columns_for_effects(
            [_jsonl(117, 2, duration=4)])["buff_duration"])

    def test_record_paths_carry_buff_duration(self):
        # build_dataset rows: encode_level's record carries the exact
        # value through columns_from_record; an effects-bearing record
        # without the key prices it off the buff rows (the erosion
        # fallback shape); prose records read honest 0 (fallback).
        from combat.encounter.mechanics import (MechanicVocabulary,
                                                columns_from_record,
                                                encode_level,
                                                mechanic_columns)
        raw = [_raw(100, 5, 6, duration=5), _raw(111, 1, duration=2)]
        cols = mechanic_columns({"effects": raw})
        self.assertEqual(5.0, cols["duration"])
        self.assertEqual(2.0, cols["buff_duration"])
        rec = encode_level({"apCost": 3, "minRange": 1, "range": 5,
                            "effects": raw}, MechanicVocabulary({}))
        self.assertEqual(2.0, rec["buff_duration"])
        self.assertEqual(2.0, columns_from_record(rec)["buff_duration"])
        fb = columns_from_record({"effects": [_jsonl(111, 1, duration=-1)]})
        self.assertEqual(-1.0, fb["buff_duration"])
        none = columns_from_record({"duration": 4.0})
        self.assertEqual(0.0, none["buff_duration"])

    def test_plain_damage_spell_prices_all_buff_zero(self):
        # Effect 100 (neutral damage, dice 5-6: spell 0 level 10461).
        _assert_all_zero(self, buff_columns_for_effects([_jsonl(100, 5, 6)]))

    def test_unpriced_families_price_zero_never_guessed(self):
        # Negative twins, flat/PvP resist, char16 Damage, parry, steal,
        # sentinels: every one stays 0 in the buff columns.
        cases = [_jsonl(168, 3), _jsonl(169, 1), _jsonl(116, 2),
                 _jsonl(186, 200), _jsonl(215, 2, 4), _jsonl(240, 21, 25),
                 _jsonl(250, 21, 30), _jsonl(112, 30), _jsonl(160, 2),
                 _jsonl(84, 2), _jsonl(111, 10000)]
        for eff in cases:
            with self.subTest(effect=eff["effect_id"]):
                _assert_all_zero(self, buff_columns_for_effects([eff]))


class BuffLiveColumnsTests(unittest.TestCase):
    """Shipped levels through `mechanic_columns_jsonl` + adapter tables."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        cls.vocab = _mechanic_vocab()

    def _cols(self, level_id, **kw):
        return mechanic_columns_jsonl(self.adapter.levels[level_id], self.vocab, **kw)

    def test_shipped_buff_levels_price_non_zero(self):
        # Spell 261 level 1301: 111 dice 1/0 (+1 AP); 112 is char16 Damage,
        # deliberately not %power.
        cols = self._cols(1301)
        self.assertEqual(1.0, cols["buff_ap"])
        self.assertEqual(0.0, cols["buff_power"])
        # Spell 48 level 236: 128 dice 1/0 (+1 MP) beside a damage line.
        self.assertEqual(1.0, self._cols(236)["buff_mp"])
        # Spell 42 level 206: 138 dice 200/0 (+200 Power).
        self.assertEqual(200.0, self._cols(206)["buff_power"])
        # Spell 9 level 41: 117 dice 2/0 (+2 Range); 116 is the -Range twin.
        self.assertEqual(2.0, self._cols(41)["buff_range"])
        # Spell 967 level 5302: 211 dice 21/30 (+25.5% Water, slot 3).
        resist = self._cols(5302)["buff_resist"]
        self.assertEqual(25.5, resist[3])
        self.assertEqual(25.5, sum(resist))

    def test_shipped_damage_level_all_buff_zero(self):
        cols = self._cols(10461)   # spell 0: effect 100 only
        for key in ("buff_ap", "buff_mp", "buff_power", "buff_range",
                    "buff_shield", "buff_duration"):
            self.assertEqual(0.0, cols[key], key)
        self.assertEqual([0.0] * 5, list(cols["buff_resist"]))

    def test_shipped_buff_duration_differs_from_spell_duration(self):
        # Shipped witnesses where the env's spell_duration fallback is
        # wrong (w49-gereg): spell 884 level 4886 grants +MP (128) for
        # 1 turn beside a 3-turn row (161) -- mechanic-max duration 3,
        # exact buff rounds 1. Spell 872 level 4826 is a permanent
        # +AP (111 duration -1): fallback reads 0, exact reads -1.
        cols = self._cols(4886)
        self.assertEqual(3.0, cols["duration"])
        self.assertEqual(1.0, cols["buff_duration"])
        self.assertGreater(cols["buff_mp"], 0.0)
        cols = self._cols(4826)
        self.assertEqual(0.0, cols["duration"])
        self.assertEqual(-1.0, cols["buff_duration"])
        self.assertEqual(1.0, cols["buff_ap"])
        # Identical case still emits the exact value (spell 261 level
        # 1301: +1 AP for 6 turns, mechanic-max also 6).
        cols = self._cols(1301)
        self.assertEqual(6.0, cols["duration"])
        self.assertEqual(6.0, cols["buff_duration"])

    def test_tables_carry_exact_buff_duration(self):
        tables = self._player_tables(884, 4886)
        self.assertEqual((1, 1, 1), tables["spell_buff_duration"].shape)
        self.assertEqual(1.0, float(tables["spell_buff_duration"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))
        tables = self._player_tables(872, 4826)
        self.assertEqual(-1.0, float(tables["spell_buff_duration"][0, 0, 0]))

    def _player_tables(self, spell_id, level_id, mech_tables=True, adapter=None):
        adapter = adapter or self.adapter
        lv = adapter.levels[level_id]
        sp = {"id": spell_id, "spell_level_id": level_id,
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _g = adapter.build(
            fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables

    def test_tables_carry_buff_columns_and_pure_buff_is_ally(self):
        tables = self._player_tables(261, 1301)
        self.assertEqual(1.0, float(tables["spell_buff_ap"][0, 0, 0]))
        self.assertTrue(bool(tables["spell_ally"][0, 0, 0]),
                        "a pure AP-buff row must be castable on self/allies")
        self.assertEqual((1, 1, 1, 5), tables["spell_buff_resist"].shape)
        self.assertEqual((1, 1, 1, 1), tables["spell_buff_active"].shape)
        self.assertEqual(0.0, float(tables["spell_buff_active"].sum()))

        tables = self._player_tables(967, 5302)
        self.assertEqual(25.5, float(tables["spell_buff_resist"][0, 0, 0, 3]))

    def test_shield_buff_lands_in_spell_buff_shield(self):
        # Spell 16 level 76: 1040 flat 5000 shield points, pct-free.
        self.assertEqual(5000.0, self._cols(76)["buff_shield"])
        self.assertEqual(5000.0, self._cols(76)["shield_points"])
        tables = self._player_tables(16, 76)
        self.assertEqual(5000.0, float(tables["spell_buff_shield"][0, 0, 0]))
        self.assertEqual(5000.0, float(tables["spell_shield"][0, 0, 0]))
        self.assertTrue(bool(tables["spell_ally"][0, 0, 0]))

    def test_plain_damage_tables_all_buff_zero(self):
        tables = self._player_tables(0, 10461)
        for key in ("spell_buff_ap", "spell_buff_mp", "spell_buff_power",
                    "spell_buff_range", "spell_buff_shield"):
            self.assertEqual(0.0, float(tables[key].sum()), key)
        self.assertEqual(0.0, float(tables["spell_buff_resist"].sum()))

    def test_mech_row_keys_carry_buff_duration(self):
        self.assertIn(("spell_buff_duration", "buff_duration"),
                      MECH_TABLE_ROW_KEYS)

    def test_mech_tables_off_carries_no_buff_columns(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=False)
        tables = self._player_tables(261, 1301, adapter=adapter)
        for key in ("spell_buff_ap", "spell_buff_mp", "spell_buff_power",
                    "spell_buff_range", "spell_buff_resist",
                    "spell_buff_shield", "spell_buff_active",
                    "spell_buff_duration"):
            self.assertNotIn(key, tables)
        row = adapter._rows_for_spell_ids([261], 9)[0]
        self.assertNotIn("buff_ap", row)
        self.assertNotIn("buff_shield", row)
        self.assertNotIn("buff_duration", row)


class ResolverSignatureSmokeTests(unittest.TestCase):
    """`level_resolver` threading: spell_row_from_level/expected_damage*
    accept and honour a resolver (base main raised TypeError here)."""

    def _parent_and_resolver(self):
        parent = {"spell_id": 1, "level_id": 1, "ap_cost": 2, "min_range": 1,
                  "range": 1, "crit_probability": 0,
                  "effects": [{"effect_id": 1160, "dice_num": 999,
                               "dice_side": 1, "value": 0, "duration": 0}],
                  "critical_effects": []}
        exec_lv = {"spell_id": 999, "level_id": 2,
                   "effects": [{"effect_id": 100, "dice_num": 10,
                                "dice_side": 20, "value": 0, "duration": 0}],
                   "critical_effects": []}
        resolver = lambda sid: [exec_lv] if sid == 999 else []
        return parent, resolver

    def test_spell_row_from_level_with_resolver(self):
        parent, resolver = self._parent_and_resolver()
        # With the resolver the executed 10-20 neutral line prices at 15;
        # without one (legacy default) the parent exec row alone is 0.
        self.assertEqual(15.0, spell_row_from_level(parent, None, resolver)["damage"])
        self.assertEqual(0.0, spell_row_from_level(parent)["damage"])
        self.assertEqual(15.0, expected_damage(parent, level_resolver=resolver)[0])
        vec, _heal, _dmin, _dmax = expected_damage_by_elem(parent, None, resolver)
        self.assertEqual(15.0, sum(vec))

    def test_triggered_split_path_runs_with_and_without_resolver(self):
        parent, resolver = self._parent_and_resolver()
        self.assertIsNone(triggered_start_of_turn(parent, level_resolver=resolver))
        row = spell_row_from_level(parent)
        _apply_triggered_split(row, parent)   # exercises _triggered_heal too
        self.assertIn("triggered_start_of_turn_heal", row)


if __name__ == "__main__":
    unittest.main()
