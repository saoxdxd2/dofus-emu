"""w52 build_dataset divergences: level pick + tackle emission.

Level pick (audit52 gating, REPORT.md `min_player_level` row): the
client's `Spell#setLevelByPlayerLevel` (client/beautified/script.js:
65359-65366) walks `spellLevels` in stored order and, at the first
level whose `minPlayerLevel` exceeds the player level, calls
`setLevel(i)` -- resolving to stored index `i - 1`
(`_getSpellLevelByLevel`, script.js:65376); no level exceeding picks
the last stored level. Stored order is client order (mechanics.py:
547-551: spells.jsonl stored order matches `class_Spells.spellLevels`
for every shipped spell), so BD walks stored order and never sorts.
On the monotonic breed patterns (`[b, b, b, b, b+50, b+100]`) this is
last-of-tie, where the old Python `max` picked the first tie.

Tackle emission (audit52 apmp claim 11): env presence-gates tackle on
the `tackle_block`/`tackle_evade` spec pair. Regime packs derive the
pair from spec lock/dodge; w52 sources the enemy slots from the
grade -- tackleBlock base (raw Touch backfill, the initiative-agility
seam) plus `trunc(agility/10)` to BOTH stats (client agility coupling
script.js:61388 `~~(e / 10)`; monster display block script.js:48390;
no grade tackleEvade field exists, base 0). Player slots keep the
declared regime lock/dodge (BD sources no player agility -- no fold
invented). Legacy packs stamp neither key: no sourced lock/dodge/
agility exists on that path, gate stays OFF.
"""
from __future__ import annotations

import json
import unittest

import numpy as np

from combat.encounter import build_dataset as bd


def _client_pick(levels, player_level):
    """script.js:65362-66 over stored order, adapted to BD row keys."""
    for i, row in enumerate(levels):
        req = row.get("required_level", row.get("min_player_level")) or 0
        if int(player_level) < int(req):
            return levels[i - 1] if i else levels[0]
    return levels[-1]


class LevelPickTests(unittest.TestCase):
    def test_breed_spells_match_client_pick_all_352(self):
        breeds = [json.loads(line)
                  for line in (bd.GG_PATH / "breeds.jsonl")
                  .read_text(encoding="utf-8").splitlines() if line.strip()]
        breed_ids = [sid for breed in breeds for sid in breed["spells"]]
        self.assertEqual(352, len(breed_ids))
        spells = {}
        for line in (bd.GG_PATH / "spells.jsonl") \
                .read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                spells[int(row["spell_id"])] = row
        for sid in breed_ids:
            with self.subTest(spell_id=sid):
                levels = [{"required_level": int(lv.get("min_player_level") or 0)}
                          for lv in spells[int(sid)]["levels"]]
                base = levels[0]["required_level"]
                for player in (0, base, base + 1, base + 49, base + 50,
                               base + 99, base + 100, 999):
                    self.assertIs(_client_pick(levels, player),
                                  bd._spell_at_level({"levels": levels}, player))

    def test_last_of_tie_on_breed_pattern(self):
        levels = [{"required_level": req, "idx": i}
                  for i, req in enumerate((1, 1, 1, 1, 51, 101))]
        spell = {"levels": levels}
        for player, want in ((1, 3), (50, 3), (51, 4), (100, 4),
                             (101, 5), (999, 5)):
            with self.subTest(player=player):
                self.assertEqual(want, bd._spell_at_level(spell, player)["idx"])

    def test_stored_order_walk_not_sorted_max(self):
        # Non-monotonic stored order (the 2429/2519/2532 shape): the
        # client walk picks the row before the first exceeding level,
        # NOT the highest eligible level a sort/max-last-tie reads.
        levels = [{"required_level": req, "idx": i}
                  for i, req in enumerate((1, 51, 1, 101))]
        spell = {"levels": levels}
        self.assertEqual(2, bd._spell_at_level(spell, 60)["idx"])
        self.assertEqual(0, bd._spell_at_level(spell, 30)["idx"])
        self.assertEqual(0, bd._spell_at_level(spell, 0)["idx"])  # fallback
        self.assertIs(_client_pick(levels, 60),
                      bd._spell_at_level(spell, 60))

    def test_official_payload_matches_client_pick(self):
        payload = json.loads(bd.SPELLS_PATH.read_text(encoding="utf-8"))
        for cls in payload.get("classes") or []:
            for spell in cls.get("spells") or []:
                for player in range(0, 201, 13):
                    self.assertIs(_client_pick(spell["levels"], player),
                                  bd._spell_at_level(spell, player))

    def test_graph_joins_use_client_pick_at_required_level(self):
        # 5901 graph tiers [100, 100, 100, 100, 150, 200]: at required
        # 100 the client row is stored index 3, not the first tie --
        # best-element witness 34.175 (index 3), not 28.175 (index 0).
        self.assertEqual(34.175,
                         bd._bd_bestelem_heal_components(5901, 100)[0])
        # Limits join: the official row _spell_at_level picks at player
        # 100 for spell 5901 carries no spell_level_id, so the nearest
        # join must price the same stored index 3 the client picks.
        payload = json.loads(bd.SPELLS_PATH.read_text(encoding="utf-8"))
        spell = next(sp for cls in payload["classes"]
                     for sp in cls.get("spells") or [] if sp.get("id") == 5901)
        picked = bd._spell_at_level(spell, 100)
        _by_id, by_spell = bd._graph_limit_index()
        self.assertEqual(dict(by_spell[5901][3][1]),
                         bd._official_level_limits(5901, picked))


class _StubTouch:
    """One-species fake Touch source. The grade dict carries sourced
    agility/tackleBlock directly; the raw-backfill test below moves
    both behind monster()/grades() the way real TouchData does."""

    def __init__(self, grade_extra):
        self._grade_extra = grade_extra

    def monster_rows(self):
        grade = {"grade": 1, "level": 10, "life_points": 100,
                 "action_points": 6, "movement_points": 3,
                 "neutral_res": 0, "earth_res": 0, "fire_res": 0,
                 "water_res": 0, "air_res": 0, "fixed_res": 0,
                 "wisdom": 33, "pa_dodge": 7, "pm_dodge": 9}
        grade.update(self._grade_extra.get("row") or {})
        return [{"id": 7, "name_en": "Stub", "is_boss": False,
                 "spells": [1], "grades": [grade]}]

    def monster(self, monster_id):
        return {"id": monster_id} if monster_id == 7 else None

    def grades(self, monster):
        raw = {"grade": 1}
        raw.update(self._grade_extra.get("raw") or {})
        return [raw]

    def kit(self, monster_id, slots, grade=1):
        return [{"ap": 3.0, "rmin": 1.0, "rmax": 1.0, "damage": 10.0,
                 "heal": 0.0, "element": 0, "ally": False}
                for _ in range(slots)]

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)

    def boss_levels(self):
        return {}


class TackleEmissionTests(unittest.TestCase):
    def test_regime_enemy_slots_carry_grade_tackle_plus_fold(self):
        # Grade agility 100 / tackleBlock 40 (sourced on the grade dict):
        # block = 40 + trunc(100/10) = 50, evade = 0 + 10 (no grade
        # tackleEvade field exists). Before w52 both enemy slots read
        # the unwritten carried 0.0.
        d = bd.build(2, 5, touch=_StubTouch(
            {"row": {"agility": 100, "tackleBlock": 40}}), regime="default")
        for key in ("tackle_block", "tackle_evade"):
            self.assertIn(key, d)
            self.assertEqual(np.float32, d[key].dtype)
            self.assertEqual((2, 5), d[key].shape)
        np.testing.assert_array_equal(d["tackle_block"], d["lock"])
        np.testing.assert_array_equal(d["tackle_evade"], d["dodge"])
        # Player slot 0: declared regime sheet verbatim, no fold.
        np.testing.assert_array_equal(d["tackle_block"][:, 0], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 0], [50.0, 50.0])
        # Slot 1 is an enemy on every board (group >= 1).
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [10.0, 10.0])

    def test_regime_enemy_tackle_raw_touch_backfill(self):
        # Real TouchData shape: monster_rows drops agility/tackleBlock,
        # the raw grades carry them -- same seam initiative uses.
        d = bd.build(2, 5, touch=_StubTouch(
            {"raw": {"agility": 100, "tackleBlock": 40}}), regime="default")
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [10.0, 10.0])

    def test_agility_fold_truncates_toward_zero(self):
        # Client `~~(e / 10)` truncates toward zero (script.js:61388):
        # agility 25 -> +2; tackleBlock -20 -> block -18, evade 2.
        d = bd.build(2, 5, touch=_StubTouch(
            {"row": {"agility": 25, "tackleBlock": -20}}), regime="default")
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [-18.0, -18.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [2.0, 2.0])
        # Negative agility: trunc(-25/10) = -2, not floor's -3.
        d = bd.build(2, 5, touch=_StubTouch(
            {"row": {"agility": -25, "tackleBlock": 0}}), regime="default")
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [-2.0, -2.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [-2.0, -2.0])

    def test_regime_cache_path_enemy_slots_honest_zero(self):
        # Community-cache grades ship no agility/tackle fields (the
        # verified key set): keys present (regime), enemy slots 0.0 --
        # sourced-or-zero, never invented.
        d = bd.build(2, 5, regime="default")
        self.assertIn("tackle_block", d)
        self.assertIn("tackle_evade", d)
        np.testing.assert_array_equal(d["tackle_block"][:, 0], [50.0, 50.0])
        np.testing.assert_array_equal(d["tackle_block"][:, 1], [0.0, 0.0])
        np.testing.assert_array_equal(d["tackle_evade"][:, 1], [0.0, 0.0])

    def test_legacy_pack_stamps_no_tackle_keys(self):
        # No sourced lock/dodge/agility exists on the legacy path, so
        # BD stamps neither key and env's presence gate stays OFF
        # (instead of activating on invented 0/0 stats).
        d = bd.build(2, 5)
        self.assertNotIn("tackle_block", d)
        self.assertNotIn("tackle_evade", d)


if __name__ == "__main__":
    unittest.main()
