"""opponent_lofo monster-id resolution must go through resolve_actor.

`tools/opponent_lofo.py` used to resolve cast sources and the per-actor
`monster_id` table through the English-only `name_to_id` map directly, so
on French captures (the live client) every French-named enemy silently
resolved to 0: its observed spell counts vanished and its kit row was the
player row. `FightAdapter.resolve_actor` is the locale-complete resolver
(fr/en/es fallback, hp disambiguation). Pinned against real shipped
ids/names/hp values, mirroring `test_live_adapter_names.py`.
"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from combat.encounter.env import Config  # noqa: E402
from combat.encounter.live_adapter import FightAdapter  # noqa: E402
from tools.opponent_lofo import monster_id_row, observed_counts  # noqa: E402

PLAYER = {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6, "mp": 3, "cell": 0}


def _record(enemy_name, hp=240, spell=5160, polls=None, include_hp=True):
    fighter = {"id": 2, "is_me": False, "name": enemy_name,
               "ap": 8, "mp": 3, "cell": 1}
    if include_hp:
        fighter["hp"] = hp
    if polls is None:
        polls = [{"round": 1, "fighters": [dict(PLAYER), fighter]}]
    return {
        "polls": polls,
        "battle_log": [
            {"type": "GameActionFightSpellCastMessage", "source": 2,
             "target": 1, "spell": spell},
        ],
        "spells": [],
    }


class OpponentLofoNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=4, enemies=1))
        cls.resolve = staticmethod(
            lambda name, hp=0: cls.adapter.resolve_actor(name, hp))

    def test_french_name_missed_by_english_map_now_counts_31(self):
        # Reproduce the old bug: the English-only map has no French entry,
        # so the old `name_to_id.get(name) or 0` path produced 0.
        self.assertNotIn("Larve Bleue", self.adapter.name_to_id)
        self.assertEqual(0, self.adapter.name_to_id.get("Larve Bleue", 0) or 0)
        obs = observed_counts([_record("Larve Bleue", hp=240, spell=5160)],
                              self.resolve)
        self.assertEqual({31: Counter({5160: 1})}, dict(obs))

    def test_french_and_english_names_both_count_31(self):
        obs = observed_counts([
            _record("Larve Bleue", hp=240, spell=5160),
            _record("Blue Larva", hp=240, spell=5162),
        ], self.resolve)
        self.assertEqual({31: Counter({5160: 1, 5162: 1})}, dict(obs))
        # English names resolving before the fix resolve to the same id.
        self.assertEqual(self.adapter.name_to_id["Blue Larva"], 31)

    def test_english_map_first_unless_exact_hp_candidate(self):
        # "Gobball"'s last-row-wins English id is 4765 (monsters.jsonl: all
        # grades 60lp), but a positive hp with an exact-grade multimap
        # candidate overrides it: 36 grade 1 is 29lp, 101 grade 1 is 540lp.
        # At 60 the incumbent itself is exact and stays.
        for hp, expected_mid in ((29, 36), (540, 101), (60, 4765)):
            with self.subTest(hp=hp):
                obs = observed_counts([_record("Gobball", hp=hp, spell=100)],
                                      self.resolve)
                self.assertEqual({expected_mid: Counter({100: 1})}, dict(obs))

    def test_unknown_name_and_unknown_source_count_nothing_no_crash(self):
        rec = _record("Monster That Does Not Exist", hp=100, spell=100)
        rec["battle_log"].append(
            {"type": "GameActionFightSpellCastMessage", "source": 999,
             "target": 1, "spell": 101})
        obs = observed_counts([rec], self.resolve)
        self.assertEqual({}, dict(obs))
        self.assertNotIn(0, obs)

    def test_bouftou_ambiguous_picked_by_actor_hp(self):
        # Real grade life_points: 36 -> 29.., 101 -> 540.., 3332 -> 160..
        for hp, expected_mid in ((29, 36), (540, 101), (160, 3332)):
            with self.subTest(hp=hp):
                obs = observed_counts([_record("Bouftou", hp=hp, spell=100)],
                                      self.resolve)
                self.assertEqual({expected_mid: Counter({100: 1})}, dict(obs))

    def test_bouftou_no_poll_hp_falls_back_to_hp0_lowest_id(self):
        obs = observed_counts([_record("Bouftou", spell=100, include_hp=False)],
                              self.resolve)
        self.assertEqual({36: Counter({100: 1})}, dict(obs))

    def test_bouftou_uses_first_poll_hp_not_later_damaged_hp(self):
        fighter_start = {"id": 2, "is_me": False, "name": "Bouftou", "hp": 540,
                         "ap": 8, "mp": 3, "cell": 1}
        fighter_damaged = {**fighter_start, "hp": 29}
        polls = [{"round": 1, "fighters": [dict(PLAYER), fighter_start]},
                 {"round": 2, "fighters": [dict(PLAYER), fighter_damaged]}]
        obs = observed_counts([_record("Bouftou", spell=100, polls=polls)],
                              self.resolve)
        self.assertEqual({101: Counter({100: 1})}, dict(obs))

    def test_resolver_may_be_adapter_or_one_arg_callable(self):
        rec = _record("Larve Bleue", hp=240, spell=5160)
        expected = {31: Counter({5160: 1})}
        self.assertEqual(expected, dict(observed_counts([rec], self.adapter)))
        self.assertEqual(expected, dict(observed_counts(
            [rec], lambda name: self.adapter.resolve_actor(name, 240))))

    def test_monster_id_row_player_slot_zero_enemies_resolved(self):
        slot_actors = [
            # Player name would resolve via resolve_actor; slot 0 stays 0.
            {"id": 1, "is_me": True, "name": "Larve Bleue", "hp": 240},
            {"id": 2, "is_me": False, "name": "Larve Bleue", "hp": 240},
            {"id": 3, "is_me": False, "name": "Blue Larva", "hp": 240},
            {"id": 4, "is_me": False, "name": "Bouftou", "hp": 540},
            {"id": 5, "is_me": False, "name": "Monster That Does Not Exist",
             "hp": 100},
        ]
        row = monster_id_row(self.adapter, slot_actors, 6)
        self.assertEqual([[0, 31, 31, 101, 0, 0]], row.tolist())


if __name__ == "__main__":
    unittest.main()
