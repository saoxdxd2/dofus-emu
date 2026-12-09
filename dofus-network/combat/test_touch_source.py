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
    REAL_ROWS = {2408: 2, 3179: 2, 943: 3, 1072: 2}   # non-padding rows in kit(., 4)

    @classmethod
    def setUpClass(cls):
        raw = ROOT / "recon" / "static" / "raw"
        if not (raw / "class_SpellLevels.json").is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        cls.monsters_fr = json.loads((raw / "class_Monsters_fr.json").read_text("utf-8"))
        levels = json.loads((raw / "class_SpellLevels.json").read_text("utf-8"))
        cls.touch = TouchData.__new__(TouchData)
        cls.touch.monsters = json.loads((raw / "class_Monsters.json").read_text("utf-8"))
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

    def test_a_missing_table_refuses_rather_than_inventing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                TouchData(pathlib.Path(tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
