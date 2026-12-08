"""Spell-condition extraction from `spells.jsonl` format + repo effects vocabulary.

Pinned against real shipped spells, not synthetic effects, because the mismatch
this guards against is precisely a *format* drift: raw D2O `diceNum/diceSide`
NdS vs repo `dice_num/dice_side` roll-min/max, camelCase vs snake_case keys,
vocabulary present in `class_Effects.json`. Numbers below were read off the
shipped tables and cross-checked by hand.
"""

from __future__ import annotations

import unittest

from combat.encounter.live_adapter import FightAdapter, mechanic_columns_jsonl
from combat.encounter.env import Config

KILL_SPELL = 186      # kill id 141
PUSH_SPELL = 63       # push id 5
PULL_SPELL_IDS = (6, 1042)
AP_LOSS_SPELL = 203   # ap_loss id 101
MP_LOSS_SPELL = 244   # mp_loss id 127
AP_GAIN_SPELL = 577   # ap_gain id 84 (+ ap_gain; avoid other conditions)
MP_GAIN_SPELL = 194   # mp_gain id 77 (+ others; check individual keys)


def level_for(adapter, spell_id, ref_level=1):
    cands = [lv for lv in adapter.levels.values() if lv["spell_id"] == spell_id]
    if not cands:
        return None
    elig = [lv for lv in cands if (lv.get("min_player_level") or 0) <= ref_level]
    return (max(elig, key=lambda x: x.get("min_player_level") or 0) if elig else cands[0])


class MechanicColumnsJsonlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def cols(self, spell_id):
        lv = level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return mechanic_columns_jsonl(lv)

    def test_kill_spell_sets_kill(self):
        self.assertEqual(1.0, self.cols(KILL_SPELL)["kill"])

    def test_push_spell_positive_amount(self):
        self.assertEqual(2.0, self.cols(PUSH_SPELL)["push"])

    def test_ap_loss_is_negative_and_duration_kept(self):
        got = self.cols(AP_LOSS_SPELL)
        self.assertLess(got["ap_delta"], 0)
        self.assertGreater(got["duration"], 0)

    def test_mp_loss_is_negative(self):
        got = self.cols(MP_LOSS_SPELL)
        self.assertLess(got["mp_delta"], 0)

    def test_roll_mean_min_max(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 101, "dice_num": 1, "dice_side": 2, "value": 0, "duration": 1}]},
            self.adapter_levels_vocab())
        self.assertEqual(-1.5, got["ap_delta"])

    def adapter_levels_vocab(self):
        from combat.encounter.live_adapter import _mechanic_vocab
        return _mechanic_vocab()

    def test_dice_side_zero_means_max_equals_min(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 5, "dice_num": 2, "dice_side": 0, "value": 0, "duration": 0}]},
            self.adapter_levels_vocab())
        self.assertEqual(2.0, got["push"])

    def test_unknown_effect_id_is_inert(self):
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 999999, "dice_num": 5, "dice_side": 5, "value": 5}]},
            self.adapter_levels_vocab())
        self.assertEqual({"kill": 0.0, "push": 0.0, "ap_delta": 0.0,
                          "mp_delta": 0.0, "duration": 0.0}, got)


if __name__ == "__main__":
    unittest.main()
