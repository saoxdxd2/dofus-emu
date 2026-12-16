"""w52 mechdice pins: literal damage dice + client zone grammar.

Damage: `roll_expectation` / `encode_level` price a damage row as the
client's `getMinMaxDamageFromRawEffect` does (beautified script.js:
66221-66234) -- `diceNum`/`diceSide` are the literal roll MIN/MAX
(`max = diceSide or diceNum`), never an NdS roll. Spell 8 level 10530's
earth row 27-29 therefore EVs 28.0 (the pre-fix NdS reading priced
405.0). Sentinel rows (`lo >= 10000 or hi >= 100000`) price 0, buff
pricing (`_shield_base_roll`, value-inclusive) is unchanged, and
execute-spell payload fields (`diceNum` = executed spell id,
`diceSide` = level rank, effects 792/793/1160/2160/2953/1017) are not
rolls -- their expansions read them directly and are pinned by
`test_mechanics_vocab`, untouched here.

Zones: `parse_zone` ports the client `parseZone` grammar
(script.js:48510-48552, defaults :2024-2032, `hasMinSize` table
:49427-49554) and `zone_radius_of` / `zone_shape_of` /
`zone_min_size_of` decode every glyph shipped in `spells.jsonl` per
the `getSpellEffectZone` fn table (:65897-65991): `O` is the size ring
(code 8, was disc code 1), `Q`/`#` are centreless rays (9/10), `*` the
star (11), `V` the cone (12), `W` the centreless Chebyshev disc (13),
`U` the behind-the-aim pair (14), `I` rings size..39 (15), `R` the
rotated rectangle (16), and the null/missing centre shapes
`P A a D Z ; l B` share the point code 5. Codes 1-7 keep their env
raster contracts; 8-16 are decoded here for the env zone wave.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from combat.encounter.live_adapter import expected_damage
from combat.encounter.mechanics import (ZONE_SHAPE_BY_LETTER,
                                        MechanicVocabulary,
                                        _damage_rows, _price_damage_rows,
                                        buff_columns_for_effects,
                                        columns_from_record, encode_level,
                                        parse_zone, roll_expectation,
                                        telezone_columns_for_effects,
                                        zone_min_size_of, zone_radius_of,
                                        zone_shape_of)

_REPO = Path(__file__).resolve().parents[2]
_EFFECTS_JSON = _REPO / "recon/static/raw/class_Effects.json"
_SPELLS_JSONL = Path(__file__).resolve().parents[1] / "data/game_graph/spells.jsonl"


class RollExpectationLiteralTests(unittest.TestCase):
    def test_spell8_row_is_literal_in_both_conventions(self):
        self.assertEqual((28.0, True), roll_expectation(
            {"diceNum": 27, "diceSide": 29, "value": 0}))
        self.assertEqual((28.0, True), roll_expectation(
            {"dice_num": 27, "dice_side": 29, "value": 0}))

    def test_side_zero_is_fixed_roll(self):
        self.assertEqual((1.0, True), roll_expectation(
            {"diceNum": 1, "diceSide": 0, "value": 0}))
        self.assertEqual((20.0, True), roll_expectation(
            {"dice_num": 20, "dice_side": 0, "value": 0}))

    def test_value_ignored_when_dice_present_damage_reading(self):
        # Client damage branch returns {diceNum, diceSide or diceNum}
        # and never adds `value` (script.js:66222-66224); the buff
        # variant that adds it is `_shield_base_roll`, pinned below.
        self.assertEqual((3.0, True), roll_expectation(
            {"diceNum": 2, "diceSide": 4, "value": 50}))

    def test_value_fallback_without_dice(self):
        self.assertEqual((70.0, False), roll_expectation(
            {"diceNum": 0, "diceSide": 3, "value": 70}))
        self.assertEqual((0.0, False), roll_expectation(
            {"diceNum": 0, "diceSide": 0, "value": 0}))
        self.assertEqual((0.0, False), roll_expectation(
            {"diceNum": 0, "diceSide": 0, "value": -5}))

    def test_sentinel_rows_price_zero(self):
        self.assertEqual((0.0, False), roll_expectation(
            {"diceNum": 10000, "diceSide": 0, "value": 5}))
        self.assertEqual((0.0, False), roll_expectation(
            {"dice_num": 5, "dice_side": 100000, "value": 0}))
        self.assertEqual((0.0, False), roll_expectation(
            {"diceNum": 10001, "diceSide": 15000, "value": 0}))

    def test_buff_pricing_still_adds_value(self):
        # 111 (+AP, forceMinMax): fixed 1/0 plus a hypothetical value
        # add stays value-inclusive -- buff semantics unchanged.
        got = buff_columns_for_effects(
            [{"effectId": 111, "diceNum": 1, "diceSide": 0, "value": 2,
              "duration": 1}])
        self.assertEqual(3.0, got["buff_ap"])
        got = buff_columns_for_effects(
            [{"effect_id": 111, "dice_num": 1, "dice_side": 0,
              "value": 0, "duration": 1}])
        self.assertEqual(1.0, got["buff_ap"])


class ShippedDamageProbeTests(unittest.TestCase):
    # (spell_id, level_id) single-damage-row, crit_probability 0 levels
    # sampled off spells.jsonl (dice read back from the row itself).
    SAMPLES = [(207, 1031), (220, 1096), (237, 1181), (245, 1221),
               (247, 1231), (249, 1241), (250, 1246), (258, 1286),
               (262, 1306), (290, 1446), (294, 1466), (304, 1516),
               (315, 1571), (321, 1601), (323, 1611)]

    @classmethod
    def setUpClass(cls):
        if not _EFFECTS_JSON.is_file() or not _SPELLS_JSONL.is_file():
            raise unittest.SkipTest("shipped tables not present")
        cls.vocab = MechanicVocabulary(
            json.loads(_EFFECTS_JSON.read_text(encoding="utf-8")))
        want = {10530: 8}
        want.update({lv: sp for sp, lv in cls.SAMPLES})
        cls.levels = {}
        with open(_SPELLS_JSONL, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                for lv in row.get("levels") or []:
                    lid = lv.get("level_id")
                    if lid in want and want[lid] == row.get("spell_id"):
                        cls.levels[lid] = lv
        missing = [lid for lid in want if lid not in cls.levels]
        if missing:
            raise unittest.SkipTest("sample levels absent: %r" % missing)

    def test_spell8_encode_level_is_literal_28(self):
        lv = self.levels[10530]
        rec = encode_level(lv, self.vocab)
        self.assertEqual(28.0, rec["damage"])  # pre-fix NdS: 405.0
        self.assertEqual(28.0, _price_damage_rows(
            _damage_rows({"effects": lv["effects"]}))[0])
        # expected_damage blends the 15% crit tier (33-35): raw is
        # 0.85*28 + 0.15*34 = 28.9; the normal-line price matches.
        self.assertEqual(28.9, expected_damage(lv)[0])
        self.assertEqual(28.0, expected_damage(
            {**lv, "crit_probability": 0})[0])

    def test_sampled_rows_encode_matches_expected_damage(self):
        for spell_id, level_id in self.SAMPLES:
            with self.subTest(spell_id=spell_id, level_id=level_id):
                lv = self.levels[level_id]
                rows = _damage_rows({"effects": lv["effects"]})
                self.assertEqual(1, len(rows))
                _eid, lo, hi, _value, _dur, _trig = rows[0]
                want = (lo + hi) / 2.0
                rec = encode_level(lv, self.vocab)
                self.assertEqual(want, rec["damage"])
                self.assertEqual(want, _price_damage_rows(rows)[0])
                self.assertEqual(want, expected_damage(lv)[0])
                # CamelCase twins price identically.
                camel = {"effects": [
                    {"effectId": e["effect_id"], "diceNum": e["dice_num"],
                     "diceSide": e["dice_side"], "value": e["value"],
                     "duration": e["duration"], "delay": e["delay"],
                     "targetMask": e["target_mask"], "zone": e["zone"]}
                    for e in lv["effects"]]}
                self.assertEqual(want, encode_level(camel, self.vocab)["damage"])


class ZoneGrammarTests(unittest.TestCase):
    # (zone, radius, shape_code, min_size) -- client table per glyph.
    TABLE = [
        ("C3,0,0", 3.0, 1.0, 0.0), ("C2,1", 2.0, 1.0, 1.0),
        ("C", 1.0, 1.0, 0.0), ("C0,63", 0.0, 1.0, 63.0),
        ("C10,7", 10.0, 1.0, 7.0),
        ("X", 1.0, 2.0, 0.0), ("X1,1", 1.0, 2.0, 1.0),
        ("X2", 2.0, 2.0, 0.0), ("X1,1,0,0", 1.0, 2.0, 1.0),
        ("+", 1.0, 3.0, 0.0), ("+3,3", 3.0, 3.0, 3.0),
        ("G", 1.0, 4.0, 0.0), ("G2,0", 2.0, 4.0, 0.0),
        ("G4,0,0", 4.0, 4.0, 0.0),
        ("P", 0.0, 5.0, 0.0), ("A", 1.0, 5.0, 0.0),
        ("a", 1.0, 5.0, 0.0), ("D60", 60.0, 5.0, 0.0),
        ("D63,0", 63.0, 5.0, 0.0), ("Z4", 4.0, 5.0, 0.0),
        ("B3", 3.0, 5.0, 0.0), ("B", 1.0, 5.0, 0.0),
        (";345", 0.0, 5.0, 0.0), ("l1,5,10,4,1", 0.0, 5.0, 0.0),
        ("l0,63,10,4,1", 0.0, 5.0, 0.0),
        ("L2", 2.0, 6.0, 0.0), ("/2", 2.0, 6.0, 0.0),
        ("L4,15", 4.0, 6.0, 0.0),
        ("T1", 1.0, 7.0, 0.0), ("-2", 2.0, 7.0, 0.0),
        ("T1,0,0", 1.0, 7.0, 0.0),
        ("O1", 1.0, 8.0, 0.0), ("O2,0,0", 2.0, 8.0, 0.0),
        ("O14", 14.0, 8.0, 0.0),
        ("Q", 1.0, 9.0, 0.0), ("Q1", 1.0, 9.0, 0.0),
        ("Q2,2", 2.0, 9.0, 2.0), ("Q6,6", 6.0, 9.0, 6.0),
        ("#", 1.0, 10.0, 0.0), ("#2", 2.0, 10.0, 0.0),
        ("#3,3", 3.0, 10.0, 3.0),
        ("*2", 2.0, 11.0, 0.0), ("*7,0,0", 7.0, 11.0, 0.0),
        ("V", 1.0, 12.0, 0.0), ("V2", 2.0, 12.0, 0.0),
        ("V2,0", 2.0, 12.0, 0.0),
        ("W2", 2.0, 13.0, 0.0), ("W5", 5.0, 13.0, 0.0),
        ("U", 1.0, 14.0, 0.0), ("U2", 2.0, 14.0, 0.0),
        ("I", 1.0, 15.0, 0.0), ("I6", 6.0, 15.0, 0.0),
        ("I6,0,0", 6.0, 15.0, 0.0),
        ("R", 1.0, 16.0, 0.0), ("R5,0", 5.0, 16.0, 0.0),
        ("R1,1,0,1", 1.0, 16.0, 0.0),
        ("R2,0,0,0,10,4,1", 2.0, 16.0, 0.0),
        ("", 0.0, 0.0, 0.0),
    ]

    def test_zone_table(self):
        for zone, radius, shape, min_size in self.TABLE:
            with self.subTest(zone=zone):
                eff = {"zone": zone}
                self.assertEqual(radius, zone_radius_of(eff))
                self.assertEqual(shape, zone_shape_of(eff))
                self.assertEqual(min_size, zone_min_size_of(eff))

    def test_unknown_glyph_stays_legacy(self):
        self.assertEqual(0.0, zone_shape_of({"zone": "?9"}))
        self.assertEqual(2.0, zone_shape_of({"rawZone": "X1"}))

    def test_parse_zone_grammar_pins(self):
        p = parse_zone("C2,1,10")
        self.assertEqual((2, 1, 10, 4), (p["size"], p["min_size"],
                                         p["efficiency"], p["max_efficiency"]))
        p = parse_zone("L1,10,3")  # L has no min: token2/3 are efficiency
        self.assertEqual((1, 0, 10, 3), (p["size"], p["min_size"],
                                         p["efficiency"], p["max_efficiency"]))
        self.assertTrue(parse_zone("C63,0,10,4,1")["los"])
        # JS Boolean("0") is true (script.js:48523/:48550 quirk).
        self.assertTrue(parse_zone("C2,0,0,0,0")["los"])
        self.assertTrue(parse_zone("R2,0,0,0,10,4,0")["los"])
        for bare in ("X", "U", "T", "C", "G", "Q", "+", "V"):
            self.assertEqual(1, parse_zone(bare)["size"], bare)
        p = parse_zone("R1,1,0,1")
        self.assertEqual((1, 1, 0, 1), (p["size"], p["width"],
                                        p["min_size"], p["min_width"]))
        p = parse_zone("l1,5,10,4,1")
        self.assertEqual((0, 0, 0, 0, False), (p["size"], p["min_size"],
                                                p["efficiency"],
                                                p["max_efficiency"], p["los"]))

    def test_telezone_carries_min_and_widths(self):
        got = telezone_columns_for_effects(
            [{"effect_id": 402, "dice_num": 349, "dice_side": 4,
              "duration": -1, "zone": "Q2,2"}])
        self.assertEqual((2.0, 9.0, 2.0), (got["zone_radius"],
                                            got["zone_shape"],
                                            got["zone_min_size"]))
        got = telezone_columns_for_effects(
            [{"effectId": 401, "diceNum": 294, "diceSide": 1,
              "duration": 3, "zone": "R2,0,0,0,10,4,1"}])
        self.assertEqual((16.0, 2.0, 0.0, 0.0, 1.0),
                         (got["zone_shape"], got["zone_radius"],
                          got["zone_width"], got["zone_min_width"],
                          got["zone_los"]))

    def test_columns_from_record_carries_zone_grammar(self):
        out = columns_from_record(
            {"zone_min_size": 2.0, "zone_width": 3.0,
             "zone_min_width": 1.0, "zone_los": 1.0})
        self.assertEqual((2.0, 3.0, 1.0, 1.0),
                         (out["zone_min_size"], out["zone_width"],
                          out["zone_min_width"], out["zone_los"]))


class ShippedZoneSweepTests(unittest.TestCase):
    SHIPPED_GLYPHS = set("PCXLQGaAT;VOU*+#lRWDIBZ-") | {"/"}

    @classmethod
    def setUpClass(cls):
        if not _SPELLS_JSONL.is_file():
            raise unittest.SkipTest("spells.jsonl not present")
        zones = set()
        with open(_SPELLS_JSONL, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                for lv in row.get("levels") or []:
                    for eff in (lv.get("effects") or []) + \
                            (lv.get("critical_effects") or []):
                        zones.add(eff.get("zone") or "")
        cls.zones = zones

    def test_every_shipped_glyph_has_a_client_code(self):
        glyphs = {z[:1] for z in self.zones if z}
        self.assertEqual(self.SHIPPED_GLYPHS, glyphs)
        for glyph in glyphs:
            self.assertIn(glyph, ZONE_SHAPE_BY_LETTER)

    def test_every_shipped_zone_string_decodes(self):
        self.assertGreater(len(self.zones), 500)
        for zone in self.zones:
            with self.subTest(zone=zone[:24]):
                eff = {"zone": zone}
                self.assertGreaterEqual(zone_radius_of(eff), 0.0)
                self.assertGreaterEqual(zone_min_size_of(eff), 0.0)
                self.assertIn(zone_shape_of(eff),
                              set(ZONE_SHAPE_BY_LETTER.values()) | {0.0})


if __name__ == "__main__":
    unittest.main()
