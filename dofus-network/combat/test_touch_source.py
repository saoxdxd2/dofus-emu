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
            self.assertEqual([0.0] * 5, row["triggered_start_of_turn_elem"])
            self.assertEqual([0.0] * 5, row["triggered_end_of_turn_elem"])
            self.assertEqual(0.0, row["damage"])

    def test_mixed_instant_tb_te_level_partitions_ticks_by_element(self):
        # NdS convention, Touch-native: instant fire 2d6 (EV 7); TB water
        # 1d4 (EV 2.5, duration 2); TE air 1d6 (EV 3.5, duration 2). The
        # instant stays duration-0 only; tick scalars are their vec sums.
        level = {"spellId": 1, "apCost": 4, "minRange": 1, "range": 3, "effects": [
            {"effectId": 99, "diceNum": 2, "diceSide": 6, "duration": 0,
             "triggers": "I", "value": 0},
            {"effectId": 96, "diceNum": 1, "diceSide": 4, "duration": 2,
             "triggers": "TB", "value": 0},
            {"effectId": 98, "diceNum": 1, "diceSide": 6, "duration": 2,
             "triggers": "TE", "value": 0}]}
        row = self._slot(level)
        self.assertEqual(7.0, row["damage"])
        self.assertEqual([0.0, 0.0, 7.0, 0.0, 0.0], row["damage_elem"])
        self.assertEqual([0.0, 0.0, 0.0, 2.5, 0.0],
                         row["triggered_start_of_turn_elem"])
        self.assertEqual(2.5, row["triggered_start_of_turn"])
        self.assertEqual([0.0, 0.0, 0.0, 0.0, 3.5],
                         row["triggered_end_of_turn_elem"])
        self.assertEqual(3.5, row["triggered_end_of_turn"])
        self.assertEqual(2.0, row["duration"])
        self.assertEqual(2, row["element"])   # instant dominant still wins

    def test_pure_tb_level_is_retained_and_priced_as_a_tick_only(self):
        level = {"spellId": 1, "apCost": 4, "minRange": 1, "range": 3, "effects": [
            {"effectId": 99, "diceNum": 2, "diceSide": 6, "duration": 3,
             "triggers": "TB", "value": 0}]}
        row = self._slot(level)
        self.assertIsNotNone(row)
        self.assertEqual(0.0, row["damage"])
        self.assertEqual([0.0] * 5, row["damage_elem"])
        self.assertEqual([0.0, 0.0, 7.0, 0.0, 0.0],
                         row["triggered_start_of_turn_elem"])
        self.assertEqual(7.0, row["triggered_start_of_turn"])
        self.assertEqual(3.0, row["duration"])
        self.assertEqual(2, row["element"])   # tick dominant, no instant

    def test_irregular_tick_durations_read_zero_not_a_misarm(self):
        # TB rows at durations 2 and 3 cannot arm one timer: the partition
        # reads zero (as it already did as instant damage) instead of
        # inventing a duration.
        level = {"spellId": 1, "apCost": 4, "minRange": 1, "range": 3, "effects": [
            {"effectId": 100, "diceNum": 1, "diceSide": 4, "duration": 0,
             "triggers": "I", "value": 0},
            {"effectId": 99, "diceNum": 1, "diceSide": 4, "duration": 2,
             "triggers": "TB", "value": 0},
            {"effectId": 99, "diceNum": 1, "diceSide": 4, "duration": 3,
             "triggers": "TB", "value": 0}]}
        row = self._slot(level)
        self.assertEqual(2.5, row["damage"])
        self.assertEqual([0.0] * 5, row["triggered_start_of_turn_elem"])
        self.assertEqual(0.0, row["triggered_start_of_turn"])


class PositionalRetentionSyntheticTests(unittest.TestCase):
    """Synthetic (labelled) slot rows: the retention predicate is data-independent.

    One single-effect level per positional id, run through `slot()` on a
    constructor-less `TouchData` (the `ExpectedTests` pattern) with an empty
    monster table, so no fetched Touch corpus is needed or faked. The raw-table
    witnesses are in `PositionalRetentionRawTableTests` below.
    """

    CASES = ((400, "glyph"), (401, "glyph"), (1091, "glyph"),
             (4, "teleport"), (8, "swap"), (50, "carry"))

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
        self.assertEqual([0.0, 0.0, 0.0, 5 * 7 / 2.0, 0.0], slot["damage_elem"])
        self.assertEqual(slot["heal"], 0.0)
        self.assertEqual(slot["rmax"], 2.0)
        self.assertFalse(slot["ally"])


class _FakeTouch:
    """One-species Touch stand-in for `build_dataset.build(touch=...)`.

    `kit` returns fresh row copies per call (the builder reads rows across
    samples); the grade sits at level 5 so every picked enemy is this
    species at every sample.
    """

    def __init__(self, rows):
        self._rows = rows

    def monster_rows(self):
        return [{"id": 101, "is_boss": False, "spells": [1], "grades": [{
            "grade": 1, "level": 5, "life_points": 100, "action_points": 6,
            "movement_points": 3, "neutral_res": 0, "earth_res": 0,
            "fire_res": 0, "water_res": 0, "air_res": 0}]}]

    def kit(self, monster_id, slots, grade=1):
        out = []
        for row in self._rows:
            copied = dict(row)
            for key, value in copied.items():
                if isinstance(value, list):
                    copied[key] = list(value)
            out.append(copied)
        while len(out) < slots:
            out.append(dict(out[-1], ap=6.0, rmin=0.0, rmax=0.0, damage=0.0,
                            heal=0.0, element=0, ally=False))
        return out[:slots]

    def boss_levels(self):
        return {}

    def summon_line(self, ids, level):
        return (0, 0.0, 0.0)


ELEM_TABLES = ("spell_damage_elem", "spell_triggered_start_of_turn_elem",
               "spell_triggered_end_of_turn_elem")


class BuildDatasetElemTests(unittest.TestCase):
    """w30: `build_dataset` registers and writes the three per-element
    tables; Touch rows fill them, rows without elem keys read zero vectors,
    and the env's per-row fallback keeps those rows' scalar damage alive."""

    @staticmethod
    def _rows():
        multi = {"ap": 4.0, "rmin": 1.0, "rmax": 3.0, "damage": 9.5,
                 "damage_elem": [0.0, 0.0, 7.0, 2.5, 0.0], "heal": 0.0,
                 "element": 2, "ally": False,
                 "triggered_start_of_turn": 2.5,
                 "triggered_start_of_turn_elem": [0.0, 0.0, 0.0, 2.5, 0.0],
                 "triggered_end_of_turn": 0.0,
                 "triggered_end_of_turn_elem": [0.0] * 5}
        mono = {"ap": 4.0, "rmin": 1.0, "rmax": 3.0, "damage": 20.0,
                "heal": 0.0, "element": 1, "ally": False}
        return [multi, mono]

    def test_fake_touch_build_writes_elem_vectors_at_the_enemy_slot(self):
        data = build_dataset.build(4, 11, touch=_FakeTouch(self._rows()),
                                   level_min=5, level_max=5)
        for col in ELEM_TABLES:
            self.assertEqual((4, 5, 4, 5), data[col].shape, col)
        occupied = [(b, a) for b in range(4) for a in range(1, 5)
                    if data["hp"][b, a] > 0]
        self.assertTrue(occupied)
        for b, a in occupied:
            # Slot 0: the multi-element row, verbatim, TB tick included.
            np.testing.assert_allclose(data["spell_damage_elem"][b, a, 0],
                                       [0.0, 0.0, 7.0, 2.5, 0.0])
            np.testing.assert_allclose(
                data["spell_triggered_start_of_turn_elem"][b, a, 0],
                [0.0, 0.0, 0.0, 2.5, 0.0])
            np.testing.assert_allclose(
                data["spell_triggered_end_of_turn_elem"][b, a, 0], 0.0)
            self.assertEqual(9.5, float(data["spell_damage"][b, a, 0]))
            self.assertEqual(2.5, float(
                data["spell_triggered_start_of_turn"][b, a, 0]))
            # Slot 1: scalar-only row -> zero vectors, scalar intact.
            self.assertEqual(20.0, float(data["spell_damage"][b, a, 1]))
            for col in ELEM_TABLES:
                np.testing.assert_allclose(data[col][b, a, 1], 0.0)

    def test_invented_build_registers_all_zero_elem_tables(self):
        data = build_dataset.build(4, 5)
        for col in ELEM_TABLES:
            self.assertEqual((4, 5, 4, 5), data[col].shape, col)
            np.testing.assert_array_equal(data[col], np.zeros_like(data[col]))
        self.assertGreater(float(data["spell_damage"].max()), 0.0)

    def test_mixed_pack_zero_vector_rows_still_deal_scalar_damage_in_env(self):
        # The critical presence check: elem tables present pack-wide, one
        # multi-element row and scalar-only rows (zero vectors) side by
        # side. The mono row must pay its scalar column at the dominant
        # element's resistance, and a scalar-only TB row must arm and pay
        # its scalar tick -- a pack-level vector switch would zero both.
        from combat.encounter import env as enc_env

        cfg = enc_env.Config(allies=1, enemies=1, spells=2)
        jnp = enc_env.jnp
        spec = {
            "hp": jnp.asarray(np.full((3, 2), 200.0, np.float32)),
            "max_hp": jnp.asarray(np.full((3, 2), 200.0, np.float32)),
            "ap_max": jnp.asarray(np.tile([[12.0, 6.0]], (3, 1)).astype(np.float32)),
            "mp_max": jnp.asarray(np.tile([[6.0, 3.0]], (3, 1)).astype(np.float32)),
            "power": jnp.zeros((3, 2), np.float32),
            "res": jnp.asarray(np.zeros((3, 2, 5), np.float32)),
            "dist": jnp.asarray(np.full((3, 2), 3.0, np.float32)),
            "initiative": jnp.asarray(np.tile([[0.0, 1.0]], (3, 1)).astype(np.float32)),
            "alive": jnp.asarray(np.ones((3, 2), bool)),
            "first_team": jnp.zeros((3,), np.int32),
        }
        res = np.zeros((3, 2, 5), np.float32)
        res[0, 1, 1] = 50.0   # earth resist on the instant boards
        res[1, 1, 1] = 50.0
        spec["res"] = jnp.asarray(res)

        def col(values, dtype=np.float32):
            return jnp.asarray(np.asarray(values, dtype).reshape(3, 2, 2),
                               dtype)

        damage = np.zeros((3, 2, 2), np.float32)
        damage[:, 0, 0] = [30.0, 20.0, 0.0]   # multi / mono-scalar / pure-TB
        elem = np.zeros((3, 2, 2, 5), np.float32)
        elem[0, 0, 0] = [0.0, 20.0, 10.0, 0.0, 0.0]
        tick = np.zeros((3, 2, 2), np.float32)
        tick[:, 0, 0] = [0.0, 0.0, 12.0]
        duration = np.zeros((3, 2, 2), np.float32)
        duration[2, 0, 0] = 2.0
        tables = {
            "spell_ap": col(np.full((3, 2, 2), 12.0)),
            "spell_rmin": col(np.full((3, 2, 2), 1.0)),
            "spell_rmax": col(np.full((3, 2, 2), 6.0)),
            "spell_damage": jnp.asarray(damage),
            "spell_heal": col(np.zeros((3, 2, 2))),
            "spell_element": col(np.ones((3, 2, 2)), np.int32),
            "spell_ally": col(np.zeros((3, 2, 2), bool), bool),
            "spell_damage_elem": jnp.asarray(elem),
            "spell_triggered_start_of_turn": jnp.asarray(tick),
            "spell_triggered_start_of_turn_elem": jnp.zeros((3, 2, 2, 5), np.float32),
            "spell_triggered_end_of_turn_elem": jnp.zeros((3, 2, 2, 5), np.float32),
            "spell_duration": jnp.asarray(duration),
        }
        # Premise: the mono and tick rows carry present-but-zero vectors.
        self.assertEqual(20.0, float(np.asarray(tables["spell_damage"])[1, 0, 0]))
        np.testing.assert_allclose(np.asarray(tables["spell_damage_elem"])[1, 0, 0], 0.0)
        acts = {"move": jnp.ones((3, 2), np.int32),
                "spell": jnp.asarray([[0, cfg.spells]] * 3, np.int32),
                "target": jnp.asarray([[1, 0]] * 3, np.int32)}
        state = enc_env.step(enc_env.initial_state(spec, tables, cfg), acts,
                             tables, cfg)
        hp = np.asarray(state["hp"])[:, 1]
        # Multi: earth 20 at 50% (10) + fire 10 (10) = 20. Mono scalar-only:
        # floor(20 * 0.5) = 10 -- not zeroed by its zero vector.
        np.testing.assert_allclose(hp, [180.0, 190.0, 188.0])
        # Scalar TB armed at 12 and already ticked once at the flip.
        self.assertEqual(12.0, float(np.asarray(state["dot_damage"])[2, 1]))
        np.testing.assert_allclose(np.asarray(state["dot_damage_elem"])[2, 1], 0.0)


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
