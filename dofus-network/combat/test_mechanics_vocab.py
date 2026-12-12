"""Effect-vocabulary pins for `combat.encounter.mechanics.classify_effect`.

Steal ids 82 and 91-95 were typed `stat_up` (category=2, characteristic=0,
bonusType=0, no minus in the template) while the live adapter already priced
the element steals as damage. They now classify as `"damage"` -- the damage
component only; heal-back-to-caster is not modelled, and `KINDS` gains no
entry (feature width / checkpoint compatibility). Descriptions below are the
shipped `class_Effects` templates, copied verbatim.
"""

from __future__ import annotations

import unittest

from combat.encounter.mechanics import (DAMAGE_REDUCTION_EFFECTS, EXECUTE_DEFERRED_EFFECTS,
                                        EXECUTE_SPELL_EFFECTS, KINDS, KIND_INDEX,
                                        SHIELD_EFFECTS, MechanicVocabulary,
                                        classify_effect, columns_from_record,
                                        crit_probability, effect_prices_kill,
                                        encode_level, encode_official,
                                        lumped_damage, lumped_damage_by_elem,
                                        mechanic_columns, partition_damage,
                                        partition_damage_by_elem,
                                        resolve_executed_effects,
                                        resolve_executed_effects_framed,
                                        shield_points_for_effects)
def _defn(eid, description):
    return {"id": eid, "descriptionId": description, "category": 2,
            "characteristic": 0, "bonusType": 0}


STEAL_DEFNS = {
    82: _defn(82, "#1{~1~2 to }#2 HP (fixed Neutral steal)"),
    91: _defn(91, "#1{~1~2 to }#2 (Water steal)"),
    92: _defn(92, "#1{~1~2 to }#2 (Earth steal)"),
    93: _defn(93, "#1{~1~2 to }#2 (Air steal)"),
    94: _defn(94, "#1{~1~2 to }#2 (Fire steal)"),
    95: _defn(95, "#1{~1~2 to }#2 (Neutral steal)"),
}
# element index in encode_level's default ("neutral","earth","fire","water","air")
STEAL_ELEMENT_INDEX = {82: 0, 91: 3, 92: 1, 93: 4, 94: 2, 95: 0}


class StealClassifyTests(unittest.TestCase):
    def test_each_steal_id_classifies_as_damage(self):
        for eid, defn in STEAL_DEFNS.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("damage", classify_effect(defn))

    def test_kinds_width_and_order_unchanged(self):
        # No appended "steal" kind: the feature layout is a checkpoint contract.
        self.assertEqual(18, len(KINDS))
        self.assertNotIn("steal", KINDS)
        self.assertEqual(0, KIND_INDEX["damage"])
        self.assertEqual(15, KIND_INDEX["stat_up"])

    def test_best_element_1200_stays_excluded_not_damage(self):
        # Pinned exclusion: "(best element)" resolves from the caster's stats,
        # which row-building does not carry -- see live_adapter's note. Typing
        # it damage here would let encode_level invent a neutral dominant.
        defn = _defn(1200, "#1{~1~2 to }#2 (best element)")
        self.assertNotEqual("damage", classify_effect(defn))

    def test_heal_wordings_classify_as_heal(self):
        self.assertEqual("heal", classify_effect(_defn(81, "#1{~1~2 to }#2 (HP restored)")))
        self.assertEqual("heal", classify_effect(_defn(143, "#1{~1~2 to }#2 (HP restored)")))


class StateClassifyTests(unittest.TestCase):
    """950 adds, 951 removes, 952 only *reports* a removal.

    Descriptions and characteristic/category are the shipped `class_Effects`
    rows. 952 ("#3 state deactivated", 98 shipped rows, 85 on state 56) was
    typed `state_add` by the generic `_STATE` regex; it is a notification the
    client prints when a state ends, so it is settled as `other` in
    `NAMED_KIND` (and on the official-text path, by the `deactivated`
    wording). The other regex-path state ids keep their typing: 806
    ("State - #1") and 2898/2900/2902/2904 ("#3 state") are adds, checked
    before touching anything -- only 952 is a notification.
    """

    @staticmethod
    def _state_defn(eid, description):
        return {"id": eid, "descriptionId": description, "category": 0,
                "characteristic": 71, "bonusType": 0}

    def test_950_adds_951_cleanses_952_is_other(self):
        self.assertEqual("state_add", classify_effect(
            self._state_defn(950, "#3 state")))
        self.assertEqual("cleanse", classify_effect(
            self._state_defn(951, "Removes the #3 state")))
        self.assertEqual("other", classify_effect(
            self._state_defn(952, "#3 state deactivated")))

    def test_other_regex_path_state_ids_stay_state_add(self):
        cases = {806: "State - #1", 2898: "#3 state", 2900: "#3 state",
                 2902: "#3 state", 2904: "#3 state"}
        for eid, text in cases.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("state_add", classify_effect(
                    self._state_defn(eid, text)))

    def test_kinds_layout_unchanged_by_952(self):
        self.assertEqual(18, len(KINDS))
        self.assertEqual(5, KIND_INDEX["state_add"])
        self.assertEqual(17, KIND_INDEX["other"])

    def test_official_deactivated_wording_is_other_not_state_add(self):
        spell = {"levels": [{
            "ap_cost": 3, "max_range": 4,
            "normal_effects": [{"text": "Invulnerable state deactivated"},
                               {"text": "Applies the Weird state"}]}]}
        rec = encode_official(spell)
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["state_add"]])


class StealEncodeLevelTests(unittest.TestCase):
    def _vocab(self):
        return MechanicVocabulary({str(eid): d for eid, d in STEAL_DEFNS.items()})

    def test_steal_level_counts_damage_not_stat_up(self):
        level = {"apCost": 3, "minRange": 1, "range": 4, "effects": [
            {"effectId": 91, "diceNum": 2, "diceSide": 6, "value": 0,
             "duration": 0, "delay": 0, "targetMask": "A"}]}
        rec = encode_level(level, self._vocab())
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["damage"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["stat_up"]])
        self.assertGreater(rec["damage"], 0.0)
        # Water steal: per-element amount lands on water, dominant is water.
        self.assertGreater(rec["per_element"][3], 0.0)
        self.assertEqual(3, rec["element"])

    def test_fixed_neutral_steal_82_counts_damage(self):
        level = {"apCost": 2, "minRange": 1, "range": 2, "effects": [
            {"effectId": 82, "diceNum": 1, "diceSide": 20, "value": 0,
             "duration": 4, "delay": 0, "targetMask": "A"}]}
        rec = encode_level(level, self._vocab())
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["damage"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["stat_up"]])
        self.assertGreater(rec["per_element"][0], 0.0)
        self.assertEqual(0, rec["element"])


class Summon1008ClassifyTests(unittest.TestCase):
    """Effect 1008's shipped `class_Effects` text is "Summons #1" -- identical
    to 181 and 1011 -- so it classifies as `summon` via `NAMED_KIND`, at the
    existing `summon` slot (`KINDS` width/order unchanged). Its shipped rows
    carry a species id in `diceNum` (e.g. spell 2796 level 18253: 1008,
    diceNum 3113), which `encode_level` collects into `summon_ids` exactly as
    it does for 181/1011. 180 ("Creates a double of the caster") and 405
    ("Kills and replaces with a summon") are different texts and stay out.
    """

    @staticmethod
    def _summon_defn(eid):
        return {"id": eid, "descriptionId": "Summons #1", "category": 0,
                "characteristic": 0, "bonusType": 0}

    def test_1008_classifies_as_summon_like_181_and_1011(self):
        for eid in (181, 1011, 1008):
            with self.subTest(effect_id=eid):
                self.assertEqual("summon", classify_effect(self._summon_defn(eid)))

    def test_kinds_layout_unchanged_by_1008(self):
        self.assertEqual(18, len(KINDS))
        self.assertEqual(3, KIND_INDEX["summon"])

    def test_encode_level_collects_1008_species_into_summon_ids(self):
        vocab = MechanicVocabulary(
            {str(eid): self._summon_defn(eid) for eid in (181, 1011, 1008)})
        level = {"apCost": 3, "minRange": 1, "range": 1, "effects": [
            {"effectId": 1008, "diceNum": 3113, "diceSide": 1, "value": 0,
             "duration": 0, "delay": 0, "targetMask": "a,A"}]}
        rec = encode_level(level, vocab)
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["summon"]])
        self.assertEqual([3113], rec["summon_ids"])


def _touch_eff(eid, lo, hi, value=0, duration=0, triggers="I"):
    """One synthetic (labelled) spelllevels_fr-shaped effect row."""
    return {"effectId": eid, "diceNum": lo, "diceSide": hi, "value": value,
            "duration": duration, "triggers": triggers}


def _touch_level(effects, spell_id=1, level_id=1):
    return {"id": level_id, "spellId": spell_id, "apCost": 3, "minRange": 1,
            "range": 4, "effects": list(effects)}


def _vocab_for(level):
    defns = {}
    for eff in level["effects"]:
        eid = int(eff["effectId"])
        defns[str(eid)] = {"id": eid, "descriptionId": "", "category": 0,
                           "characteristic": 0, "bonusType": 0}
    return MechanicVocabulary(defns)


# Shipped vectors, synthetic single-purpose rows shaped like the shipped
# spelllevels rows they pin (effect/dice/duration/triggers read off
# class_SpellLevels; only the named effects are carried):
#   66/326   98 TB dur2 dice 3-4        -> tick 3.5, armed 2
#   282/1406 100 TE dur3 dice 1-5       -> tick 3.0, armed 3
#   851/4721 950 value12 dur2           -> state_add 12, state_duration 2
#   852/4726 951 value12 dur0           -> state_remove 12
#   469/2343 99 I 11-25 + 99 TB 10 dur1 -> tick 10.0, armed 1
POISON_LEVEL = _touch_level([_touch_eff(98, 3, 4, duration=2, triggers="TB")], 66, 326)
TE_LEVEL = _touch_level([_touch_eff(100, 1, 5, duration=3, triggers="TE")], 282, 1406)
STATE_ADD_LEVEL = _touch_level([_touch_eff(950, 0, 0, value=12, duration=2)], 851, 4721)
STATE_REMOVE_LEVEL = _touch_level([_touch_eff(951, 0, 0, value=12, duration=0)], 852, 4726)
MIXED_LEVEL = _touch_level([_touch_eff(99, 11, 25), _touch_eff(99, 10, 0, duration=1, triggers="TB")], 469, 2343)
NOTIF_LEVEL = _touch_level([_touch_eff(952, 0, 0, value=56, duration=2)], 1, 1)
MINUS1_LEVEL = _touch_level([_touch_eff(951, 0, 0, value=105),
                             _touch_eff(950, 0, 0, value=106, duration=-1)], 2987, 19189)


class TriggeredStateColumnsTests(unittest.TestCase):
    """TB/TE/state row keys on `columns_from_record`, live_adapter semantics.

    Before this channel `columns_from_record` emitted only the five
    kill/push/ap/mp/duration columns, so every Touch-corpus pack registered
    by `build_dataset` read zero in the triggered/state tables even though
    the poison/state effects were in the client's own tables.
    """

    def _cols(self, level):
        return columns_from_record(encode_level(level, _vocab_for(level)))

    def test_pure_tb_poison_66_326(self):
        self.assertEqual(
            {"triggered_start_of_turn": 3.5, "triggered_end_of_turn": 0.0,
             "state_add": 0.0, "state_remove": 0.0, "state_duration": 0.0,
             "duration": 2.0},
            {k: self._cols(POISON_LEVEL)[k] for k in
             ("triggered_start_of_turn", "triggered_end_of_turn", "state_add",
              "state_remove", "state_duration", "duration")})

    def test_pure_te_282_1406(self):
        cols = self._cols(TE_LEVEL)
        self.assertEqual((0.0, 3.0, 3.0), (cols["triggered_start_of_turn"],
                                           cols["triggered_end_of_turn"],
                                           cols["duration"]))

    def test_mixed_immediate_and_tb_469_2343(self):
        cols = self._cols(MIXED_LEVEL)
        self.assertEqual((10.0, 0.0, 1.0), (cols["triggered_start_of_turn"],
                                            cols["triggered_end_of_turn"],
                                            cols["duration"]))

    def test_state_851_adds_852_removes(self):
        add = self._cols(STATE_ADD_LEVEL)
        self.assertEqual((12.0, 2.0, 0.0), (add["state_add"],
                                            add["state_duration"],
                                            add["state_remove"]))
        self.assertEqual(2.0, add["duration"])
        remove = self._cols(STATE_REMOVE_LEVEL)
        self.assertEqual((0.0, 12.0, 0.0), (remove["state_add"],
                                            remove["state_remove"],
                                            remove["state_duration"]))

    def test_minus_one_state_duration_is_verbatim(self):
        cols = self._cols(MINUS1_LEVEL)
        self.assertEqual((106.0, -1.0, 105.0), (cols["state_add"],
                                                cols["state_duration"],
                                                cols["state_remove"]))

    def test_multiple_state_rows_last_in_effect_order_wins(self):
        level = _touch_level([
            _touch_eff(950, 0, 0, value=42, duration=1),
            _touch_eff(950, 0, 0, value=1081, duration=2),
            _touch_eff(951, 0, 0, value=60),
            _touch_eff(951, 0, 0, value=61)])
        cols = self._cols(level)
        self.assertEqual((1081.0, 2.0, 61.0), (cols["state_add"],
                                               cols["state_duration"],
                                               cols["state_remove"]))

    def test_deactivated_952_carries_nothing(self):
        cols = self._cols(NOTIF_LEVEL)
        self.assertEqual((0.0, 0.0, 0.0, 0.0, 0.0),
                         (cols["triggered_start_of_turn"],
                          cols["triggered_end_of_turn"], cols["state_add"],
                          cols["state_remove"], cols["state_duration"]))

    def test_fallbacks_lump_with_zero_ticks(self):
        # Synthetic (labelled): each refused partition keeps zero ticks and
        # the mechanic-max duration -- the live fallback row.
        cases = {
            "tb_duration_zero": (_touch_level([
                _touch_eff(99, 10, 10), _touch_eff(99, 5, 5, triggers="TB")]), 0.0),
            "tb_duration_negative": (_touch_level([
                _touch_eff(99, 10, 10),
                _touch_eff(99, 5, 5, duration=-1, triggers="TB")]), 0.0),
            "tb_durations_nonuniform": (_touch_level([
                _touch_eff(99, 10, 10),
                _touch_eff(99, 5, 5, duration=1, triggers="TB"),
                _touch_eff(99, 6, 6, duration=2, triggers="TB")]), 2.0),
            "tb_te_distinct_durations": (_touch_level([
                _touch_eff(100, 10, 10),
                _touch_eff(97, 5, 5, duration=2, triggers="TB"),
                _touch_eff(99, 6, 6, duration=3, triggers="TE")]), 3.0),
            "trigger_outside_i_tb_te": (_touch_level([
                _touch_eff(97, 10, 10),
                _touch_eff(97, 5, 5, duration=1, triggers="TB"),
                _touch_eff(97, 7, 7, triggers="DP")]), 1.0),
        }
        for name, (level, want_duration) in cases.items():
            with self.subTest(case=name):
                cols = self._cols(level)
                self.assertEqual((0.0, 0.0), (cols["triggered_start_of_turn"],
                                              cols["triggered_end_of_turn"]))
                self.assertEqual(want_duration, cols["duration"])

    def test_level_shaped_record_with_effects_computes_directly(self):
        # A record that *is* a spelllevels row (effects, no kinds) gets the
        # same ticks, armed at the tick's own duration over any stale one.
        cols = columns_from_record({**POISON_LEVEL, "duration": 99.0})
        self.assertEqual((3.5, 2.0), (cols["triggered_start_of_turn"],
                                      cols["duration"]))

    def test_official_prose_record_reads_honest_zeros(self):
        spell = {"levels": [{"ap_cost": 3, "max_range": 4, "normal_effects": [
            {"text": "Applies the Weird state (2 turns)"}]}]}
        cols = columns_from_record(encode_official(spell))
        self.assertEqual((0.0, 0.0, 0.0, 0.0, 0.0, 2.0),
                         (cols["triggered_start_of_turn"],
                          cols["triggered_end_of_turn"], cols["state_add"],
                          cols["state_remove"], cols["state_duration"],
                          cols["duration"]))

    def test_cross_path_agreement_with_live_adapter(self):
        # The mechanics port is a deliberate duplicate of live_adapter's
        # partition/state logic (live_adapter is outside this change's
        # write-set and reads graph snake_case rows); this pins the two to
        # the same values on the same shipped-shaped vectors, converted
        # key-for-key. Live expected values are recomputed from the shipped
        # dice here, never copied from the helper under test.
        from combat.encounter.live_adapter import (_mechanic_vocab,
                                                   _partition_damage,
                                                   mechanic_columns_jsonl,
                                                   triggered_end_of_turn,
                                                   triggered_start_of_turn)
        mixed_te = _touch_level([_touch_eff(97, 26, 35),
                                 _touch_eff(97, 11, 35, duration=2, triggers="TE")],
                                1014, 5536)
        fallback = _touch_level([_touch_eff(99, 10, 10),
                                 _touch_eff(99, 5, 5, duration=1, triggers="TB"),
                                 _touch_eff(99, 6, 6, duration=2, triggers="TB")])
        cases = (POISON_LEVEL, TE_LEVEL, STATE_ADD_LEVEL, STATE_REMOVE_LEVEL,
                 MIXED_LEVEL, mixed_te, NOTIF_LEVEL, MINUS1_LEVEL, fallback)
        vocab = _mechanic_vocab()
        for touch in cases:
            with self.subTest(spell_id=touch["spellId"]):
                graph = {"effects": [
                    {"effect_id": e["effectId"], "dice_num": e["diceNum"],
                     "dice_side": e["diceSide"], "value": e["value"],
                     "duration": e["duration"], "triggers": e["triggers"]}
                    for e in touch["effects"]]}
                ours = self._cols(touch)
                tb = triggered_start_of_turn(graph)
                te = triggered_end_of_turn(graph)
                self.assertEqual(tb[0] if tb else 0.0,
                                 ours["triggered_start_of_turn"])
                self.assertEqual(te[0] if te else 0.0,
                                 ours["triggered_end_of_turn"])
                mech = mechanic_columns_jsonl(graph, vocab)
                self.assertEqual(mech["state_add_id"], ours["state_add"])
                self.assertEqual(mech["state_add_duration"],
                                 ours["state_duration"])
                self.assertEqual(mech["state_remove_id"], ours["state_remove"])
                tick = tb or te
                self.assertEqual(float(tick[2]) if tick else mech["duration"],
                                 ours["duration"])
                split = _partition_damage(graph)
                if split is not None and (split[1] or split[2]):
                    self.assertEqual(split[1][0] if split[1] else 0.0,
                                     ours["triggered_start_of_turn"])


class CritProbabilitySeamTests(unittest.TestCase):
    """Mechanics-side crit seam (synthetic labelled levels): scout formula
    `p = 0 if cp == 0 else clamp(cp + critical_hit_bonus, 1, 100)/100`.
    This mirrors `live_adapter._crit_probability`; a stat term enters only
    through `caster_ctx`, and wisdom/damage_critical never move `p`."""

    def test_cp_read_from_either_key_spelling(self):
        self.assertEqual(0.05, crit_probability({"crit_probability": 5}))
        self.assertEqual(0.05, crit_probability({"criticalHitProbability": 5}))

    def test_bonus_adds_and_clamps(self):
        self.assertEqual(0.15, crit_probability(
            {"crit_probability": 5}, {"critical_hit": 10}))
        self.assertEqual(1.0, crit_probability(
            {"crit_probability": 95}, {"critical_hit": 10}))
        self.assertEqual(0.01, crit_probability(
            {"crit_probability": 5}, {"critical_hit": -10}))

    def test_cp0_stays_zero_with_bonus(self):
        self.assertEqual(0.0, crit_probability(
            {"crit_probability": 0}, {"critical_hit": 10}))

    def test_damage_critical_and_wisdom_do_not_move_p(self):
        self.assertEqual(0.05, crit_probability(
            {"crit_probability": 5},
            {"damage_critical": 4, "wisdom": 180}))

    def test_partition_port_blends_crit_mixed_level(self):
        # Synthetic labelled I+TB with crit lists: instant blends cp50
        # (20 -> 30 crit = 25), TB tick blends (10 -> 20 crit = 15).
        lv = {"crit_probability": 50,
              "effects": [
                  {"effect_id": 99, "dice_num": 20, "dice_side": 20,
                   "value": 0, "duration": 0, "triggers": "I"},
                  {"effect_id": 99, "dice_num": 10, "dice_side": 10,
                   "value": 0, "duration": 2, "triggers": "TB"}],
              "critical_effects": [
                  {"effect_id": 99, "dice_num": 30, "dice_side": 30,
                   "value": 0, "duration": 0, "triggers": "I"},
                  {"effect_id": 99, "dice_num": 20, "dice_side": 20,
                   "value": 0, "duration": 2, "triggers": "TB"}]}
        self.assertEqual(((25.0, 2, 25.0, 25.0), (15.0, 2, 2), None),
                         partition_damage(lv))
        # Lumped dominant blends per element across tiers: fire normal
        # tier 20, crit tier 30 -> 25.
        self.assertEqual((25.0, 2, 25.0, 25.0), lumped_damage(lv))


def _jsonl_eff(eid, lo, hi, duration=0, triggers="I", value=0):
    return {"effect_id": eid, "dice_num": lo, "dice_side": hi, "value": value,
            "duration": duration, "triggers": triggers}


def _raw_eff(eid, num, side, duration=0, triggers="I", value=0):
    return {"effectId": eid, "diceNum": num, "diceSide": side, "value": value,
            "duration": duration, "triggers": triggers}


class ExecuteSpellResolutionTests(unittest.TestCase):
    """Synthetic (labelled) 792/1160 expansion: `resolve_executed_effects`.

    Resolver levels are plain dicts in client rank order (the stored order
    both adapters supply; ordering proof against the shipped tables is in
    `test_live_adapter_mech.ExecuteSpellTests`). Parent spell 7001 executes
    spell 7002; 7002's ranks differ so rank selection is observable.
    """

    def setUp(self):
        self.levels = {
            7001: [{"level_id": 9001, "spell_id": 7001, "effects": [
                _jsonl_eff(1160, 7002, 2, value=999)]}],
            7002: [
                {"level_id": 9011, "spell_id": 7002, "effects": [
                    _jsonl_eff(99, 10, 10)]},
                {"level_id": 9012, "spell_id": 7002, "effects": [
                    _jsonl_eff(99, 20, 20), _jsonl_eff(97, 4, 6, duration=2,
                                                       triggers="TB")]}],
        }
        self.resolver = lambda sid: self.levels.get(int(sid)) or []

    def test_exec_ids_are_792_and_1160(self):
        # w36 siblings: 793/2160/2953/1017 expandable, 2873 deferred (symmetry).
        self.assertTrue({792, 1160, 793, 2160, 2953, 1017, 2873} <= set(EXECUTE_SPELL_EFFECTS))
        self.assertIn(2873, EXECUTE_DEFERRED_EFFECTS)

    def test_rank2_picks_second_level_and_value_is_ignored(self):
        parent = self.levels[7001][0]["effects"]
        expanded, skipped = resolve_executed_effects(
            parent, self.resolver, parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual(parent + self.levels[7002][1]["effects"], expanded)

    def test_rank1_picks_first_level_raw_key_convention(self):
        parent = [_raw_eff(792, 7002, 1)]
        raw_levels = {7002: [
            {"id": 9011, "spellId": 7002, "effects": [_raw_eff(99, 2, 6)]},
            {"id": 9012, "spellId": 7002, "effects": [_raw_eff(99, 4, 6)]}]}
        expanded, skipped = resolve_executed_effects(
            parent, lambda sid: raw_levels.get(int(sid)) or [])
        self.assertEqual(0, skipped)
        self.assertEqual(parent + raw_levels[7002][0]["effects"], expanded)

    def test_recursion_appends_depth_two_in_encounter_order(self):
        levels = {
            7001: [{"level_id": 9001, "effects": [_jsonl_eff(1160, 7002, 1)]}],
            7002: [{"level_id": 9011, "effects": [
                _jsonl_eff(99, 5, 5), _jsonl_eff(792, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 7, 7)]}],
        }
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], lambda s: levels.get(int(s)) or [],
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual([1160, 99, 792, 97],
                         [e["effect_id"] for e in expanded])

    def test_sibling_branches_expand_independently(self):
        # Path chain, not a global visited set: two identical execs both land.
        parent = [_jsonl_eff(792, 7002, 1), _jsonl_eff(792, 7002, 1)]
        expanded, skipped = resolve_executed_effects(
            parent, self.resolver, parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(0, skipped)
        self.assertEqual(4, len(expanded))

    def test_cycle_same_level_stops_and_counts(self):
        # A(rank1) -> B(rank1) -> A(rank1): B lands, the A re-entry stops.
        levels = {
            7001: [{"level_id": 9001, "effects": [_jsonl_eff(1160, 7002, 1)]}],
            7002: [{"level_id": 9011, "effects": [
                _jsonl_eff(99, 5, 5), _jsonl_eff(1160, 7001, 1)]}],
        }
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], lambda s: levels.get(int(s)) or [],
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual(1, skipped)
        self.assertEqual([1160, 99, 1160], [e["effect_id"] for e in expanded])

    def test_self_exec_distinct_rank_expands_same_rank_stops(self):
        # Level-node identity, not spell identity (spell 630 shipped shape):
        # rank1 -> rank2 expands; rank1 -> rank1 contributes nothing twice.
        levels = {7001: [
            {"level_id": 9001, "effects": [_jsonl_eff(792, 7001, 2)]},
            {"level_id": 9002, "effects": [_jsonl_eff(93, 25, 25)]}]}
        resolver = lambda s: levels.get(int(s)) or []
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], resolver,
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual((0, 2), (skipped, len(expanded)))
        levels[7001][0]["effects"] = [_jsonl_eff(792, 7001, 1)]
        expanded, skipped = resolve_executed_effects(
            levels[7001][0]["effects"], resolver,
            parent_spell_id=7001, parent_level_id=9001)
        self.assertEqual((1, 1), (skipped, len(expanded)))

    def test_spell_id_only_root_blocks_any_self_exec(self):
        expanded, skipped = resolve_executed_effects(
            [_jsonl_eff(792, 7001, 2)], self.resolver, parent_spell_id=7001)
        self.assertEqual((1, 1), (skipped, len(expanded)))

    def test_anomalies_skip_and_count(self):
        cases = [
            _jsonl_eff(792, 7002, 0),    # rank 0
            _jsonl_eff(1160, 7002, 3),   # rank past the 2-level list
            _jsonl_eff(1160, 7999, 1),   # unknown executed spell
            _jsonl_eff(1160, 0, 1),      # no executed spell id
        ]
        for eff in cases:
            with self.subTest(eff=eff):
                expanded, skipped = resolve_executed_effects(
                    [eff], self.resolver, parent_spell_id=7001,
                    parent_level_id=9001)
                self.assertEqual(([eff], 1), (expanded, skipped))

    def test_partition_and_lumped_expand_only_with_resolver(self):
        lv = {"spell_id": 7001, "level_id": 9001, "crit_probability": 0,
              "effects": [_jsonl_eff(99, 10, 10), _jsonl_eff(1160, 7002, 2)]}
        # No resolver: parent alone (instant 10, no tick) -- and the exec
        # rows in rank test above prove the same levels with a resolver.
        self.assertEqual(((10.0, 2, 10.0, 10.0), None, None),
                         partition_damage(lv))
        # Rank2: fire 20 instant tier wins; exec earth TB 4-6 dur2 arms.
        self.assertEqual(((20.0, 2, 20.0, 20.0), (5.0, 1, 2), None),
                         partition_damage(lv, level_resolver=self.resolver))
        self.assertEqual((20.0, 2, 20.0, 20.0),
                         lumped_damage(lv, level_resolver=self.resolver))

    def test_crit_tier_selects_crit_lists_and_propagates(self):
        # Crit-in-crit (synthetic, labelled): A crit exec -> B; B crit
        # exec -> C. At flag True both levels contribute CRIT lists; the
        # same parent crit list at flag False contributes normal lists.
        levels = {
            7002: [{"level_id": 9011, "effects": [
                        _jsonl_eff(99, 5, 5), _jsonl_eff(1160, 7003, 1)],
                      "critical_effects": [
                        _jsonl_eff(99, 9, 9), _jsonl_eff(1160, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 3, 3)],
                    "critical_effects": [_jsonl_eff(97, 7, 7)]}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        parent_crit = [_jsonl_eff(1160, 7002, 1)]
        crit_exp, sk = resolve_executed_effects(
            parent_crit, resolver, critical=True)
        self.assertEqual(0, sk)
        self.assertEqual([1160, 99, 1160, 97],
                         [e["effect_id"] for e in crit_exp])
        self.assertEqual([(99, 9), (97, 7)],
                         [(e["effect_id"], e["dice_num"])
                          for e in crit_exp if e["effect_id"] in (97, 99)])
        norm_exp, sk = resolve_executed_effects(
            parent_crit, resolver, critical=False)
        self.assertEqual(0, sk)
        self.assertEqual([(99, 5), (97, 3)],
                         [(e["effect_id"], e["dice_num"])
                          for e in norm_exp if e["effect_id"] in (97, 99)])

    def test_crit_flag_drops_when_crit_list_empty(self):
        # B has no crit list: crit-tier expansion falls back to B normal
        # and the flag drops, so nested C contributes NORMAL, not crit.
        levels = {
            7002: [{"level_id": 9011, "critical_effects": [],
                    "effects": [_jsonl_eff(1160, 7003, 1)]}],
            7003: [{"level_id": 9021, "effects": [_jsonl_eff(97, 3, 3)],
                    "critical_effects": [_jsonl_eff(97, 7, 7)]}],
        }
        expanded, sk = resolve_executed_effects(
            [_jsonl_eff(1160, 7002, 1)], lambda s: levels.get(int(s)) or [],
            critical=True)
        self.assertEqual(0, sk)
        self.assertEqual([(97, 3)],
                         [(e["effect_id"], e["dice_num"])
                          for e in expanded if e["effect_id"] == 97])

    def test_empty_normal_fallback_both_tiers(self):
        # Target normal empty, crit present: BOTH flags select crit list
        # (client 86215 empty-normal clause) -- spell 6061/6063 shape.
        levels = {7002: [{"level_id": 9011, "effects": [],
                           "critical_effects": [_jsonl_eff(98, 17, 19)]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for critical in (False, True):
            with self.subTest(critical=critical):
                expanded, sk = resolve_executed_effects(
                    [_jsonl_eff(1160, 7002, 1)], resolver, critical=critical)
                self.assertEqual(0, sk)
                self.assertEqual([1160, 98],
                                 [e["effect_id"] for e in expanded])

    def test_partition_crit_tier_prices_exec_crit_list(self):
        # Parent normal instant 10 (no exec row); parent crit list carries
        # 20 plus exec -> B whose crit list is 40 (normal 30). Crit tier
        # selection blends 0.5*10 + 0.5*max(20,40) = 25; normal-list or
        # unexpanded crit blends would give 20 / 15 respectively.
        levels = {7002: [{"level_id": 9011, "spell_id": 7002,
                           "effects": [_jsonl_eff(99, 30, 30)],
                           "critical_effects": [_jsonl_eff(99, 40, 40)]}]}
        lv = {"spell_id": 7001, "level_id": 9001, "crit_probability": 50,
              "effects": [_jsonl_eff(99, 10, 10)],
              "critical_effects": [_jsonl_eff(99, 20, 20),
                                   _jsonl_eff(1160, 7002, 1)]}
        resolver = lambda s: levels.get(int(s)) or []
        self.assertEqual(((15.0, 2, 15.0, 15.0), None, None),
                         partition_damage(lv))
        self.assertEqual(((25.0, 2, 25.0, 25.0), None, None),
                         partition_damage(lv, level_resolver=resolver))
        self.assertEqual((25.0, 2, 25.0, 25.0),
                         lumped_damage(lv, level_resolver=resolver))

    def test_encode_level_counts_exec_kinds_with_resolver(self):
        vocab = MechanicVocabulary({"181": {
            "id": 181, "descriptionId": "Summons #1", "category": 0,
            "characteristic": 0, "bonusType": 0}})
        lv = {"spellId": 7001, "id": 9001, "effects": [_raw_eff(1160, 7002, 1)]}
        raw_resolver = lambda sid: {
            7002: [{"id": 9011, "spellId": 7002,
                    "effects": [_raw_eff(181, 3613, 1)]}]}.get(int(sid)) or []
        rec = encode_level(lv, vocab, level_resolver=raw_resolver)
        self.assertEqual([3613], rec["summon_ids"])
        rec_plain = encode_level(lv, vocab)
        self.assertEqual([], rec_plain["summon_ids"])

class DamageReductionReclassTests(unittest.TestCase):
    """105/265/164/1163 reduce damage the RECIPIENT takes; 2850 is a
    damage-scaled shield splash. All five fell through `"damage" in body`
    and priced as outgoing damage in `encode_level`: shipped spell 7
    level 31 (1163, dice 95/63) read 3,040 damage EV pre-fix. No KINDS
    entry exists for recipient-side reduction, so they are `other`
    (honest unmodelled) -- width/order unchanged.
    """

    # Shipped class_Effects rows (descriptionId/category/characteristic).
    DEFNS = {
        105: {"id": 105, "descriptionId": "Reduces damage by #1{~1~2 to }#2",
              "category": 0, "characteristic": 16, "bonusType": 0},
        265: {"id": 265, "descriptionId": "Reduces damage by #1{~1~2 to }#2",
              "category": 0, "characteristic": 16, "bonusType": 0},
        164: {"id": 164, "descriptionId": "Reduces damage by #1%",
              "category": 0, "characteristic": 0, "bonusType": 0},
        1163: {"id": 1163, "descriptionId": "x#1% damage sustained",
               "category": 0, "characteristic": 0, "bonusType": 0},
        2850: {"id": 2850, "descriptionId": "Shield Splash (#1% of damage inflicted)",
               "category": 0, "characteristic": 0, "bonusType": 0},
    }

    def test_reduction_ids_are_other_not_damage(self):
        self.assertEqual(frozenset(self.DEFNS), DAMAGE_REDUCTION_EFFECTS)
        for eid, defn in self.DEFNS.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("other", classify_effect(defn))

    def test_kinds_width_and_order_unchanged_by_reclass(self):
        self.assertEqual(18, len(KINDS))
        self.assertEqual(("damage", "heal", "kill", "summon", "glyph",
                          "state_add", "cleanse", "push", "pull", "swap",
                          "teleport", "ap_gain", "ap_loss", "mp_gain",
                          "mp_loss", "stat_up", "stat_down", "other"), KINDS)


class PushPullTeleportGlyphReclassTests(unittest.TestCase):
    """1103 (byte-identical template to 5), 3029 pull-with-damage, the five
    teleport variants, and 402 (byte-identical to 401's glyph) were `other`
    despite unambiguous shipped templates."""

    @staticmethod
    def _defn(eid, description):
        return {"id": eid, "descriptionId": description, "category": 0,
                "characteristic": 0, "bonusType": 0}

    def test_named_variants(self):
        cases = {
            1103: ("Pushes back #1 cell(s)", "push"),
            3029: ("Attracts by #1 cell(s)", "pull"),
            1106: ("Symmetric teleportation relative to the target", "teleport"),
            1105: ("Teleports the target to the other side of the caster", "teleport"),
            1100: ("Teleports to previous position", "teleport"),
            1099: ("Teleports the target to the cell where they started their turn",
                    "teleport"),
            2949: ("Teleports to a specific cell", "teleport"),
            402: ("Sets a grade #2 glyph", "glyph"),
        }
        for eid, (text, kind) in cases.items():
            with self.subTest(effect_id=eid):
                self.assertEqual(kind, classify_effect(self._defn(eid, text)))

    def test_kinds_indices_for_reclassified_kinds(self):
        self.assertEqual(7, KIND_INDEX["push"])
        self.assertEqual(8, KIND_INDEX["pull"])
        self.assertEqual(10, KIND_INDEX["teleport"])
        self.assertEqual(4, KIND_INDEX["glyph"])


class ShieldKindAndAmountTests(unittest.TestCase):
    """Shield grants: kind `other` (no KINDS entry fits: stat_up would apply
    a % modifier, heal would land on HP), amount via the explicit
    SHIELD_EFFECTS id set -- the STEAL_EFFECTS precedent in mirror image."""

    DEFNS = {
        1040: {"id": 1040, "descriptionId": "#1{~1~2 to }#2 Shield",
               "category": 0, "characteristic": 0, "bonusType": 0},
        1039: {"id": 1039, "descriptionId": "#1{~1~2 to }#2% of HP to shield",
               "category": 0, "characteristic": 0, "bonusType": 0},
        2849: {"id": 2849, "descriptionId": "#1{~1~2 to }#2% of level to shield",
               "category": 0, "characteristic": 0, "bonusType": 0},
    }

    def test_shield_ids_are_other_not_stat_up_or_heal(self):
        self.assertEqual(frozenset(self.DEFNS), SHIELD_EFFECTS)
        for eid, defn in self.DEFNS.items():
            with self.subTest(effect_id=eid):
                self.assertEqual("other", classify_effect(defn))

    def test_amounts_per_family(self):
        flat = [{"effectId": 1040, "diceNum": 150, "diceSide": 0, "value": 0}]
        self.assertEqual(150.0, shield_points_for_effects(flat))
        pct_level = [{"effectId": 2849, "diceNum": 100, "diceSide": 0, "value": 0}]
        self.assertEqual(54.0, shield_points_for_effects(pct_level, caster_level=54))
        self.assertEqual(0.0, shield_points_for_effects(pct_level),
                         "%level without a caster level must not guess a unit")
        pct_hp = [{"effectId": 1039, "diceNum": 10, "diceSide": 0, "value": 0}]
        self.assertEqual(100.0, shield_points_for_effects(pct_hp, caster_max_hp=1000))
        self.assertEqual(0.0, shield_points_for_effects(pct_hp))

    def test_amount_accepts_jsonl_keys_and_rejects_sentinels(self):
        row = [{"effect_id": 1040, "dice_num": 150, "dice_side": 0, "value": 0}]
        self.assertEqual(150.0, shield_points_for_effects(row))
        sentinel = [{"effect_id": 1040, "dice_num": 10000, "dice_side": 0, "value": 0}]
        self.assertEqual(0.0, shield_points_for_effects(sentinel))

    def test_encode_level_record_carries_shield_points_not_damage(self):
        vocab = MechanicVocabulary({str(eid): d for eid, d in self.DEFNS.items()})
        level = {"apCost": 3, "minRange": 4, "range": 5, "effects": [
            {"effectId": 1039, "diceNum": 10, "diceSide": 0, "value": 0,
             "duration": 3, "delay": 0, "targetMask": "a"}]}
        rec = encode_level(level, vocab, caster_max_hp=1000)
        self.assertEqual(100.0, rec["shield_points"])
        self.assertEqual(0.0, rec["damage"])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["stat_up"]])
        cols = mechanic_columns(level, vocab, caster_max_hp=1000)
        self.assertEqual(100.0, cols["shield_points"])


class DamageReductionShippedWitnessTests(unittest.TestCase):
    """Pre/post pricing on shipped raw levels (recon class_SpellLevels):
    spell 7 level 31 carries 1163 dice 95/63 -- pre-fix encode_level priced
    it 3,040.0 damage (95 NdS 63); post-fix the reduction is `other` and
    the damage EV drops by the full reduction amount. Spell 216 level 1076
    carries 105 dice 4/0 (kind count was `damage`, amount 0 under NdS)."""

    @classmethod
    def setUpClass(cls):
        import json as _json
        from pathlib import Path as _Path
        root = _Path(__file__).resolve().parent.parent.parent / "recon" / "static" / "raw"
        if not (root / "class_SpellLevels.json").is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        cls.levels = _json.loads((root / "class_SpellLevels.json").read_text(encoding="utf-8"))
        cls.vocab = MechanicVocabulary(
            _json.loads((root / "class_Effects.json").read_text(encoding="utf-8")))

    def test_spell7_level31_damage_ev_excludes_reduction(self):
        lv = self.levels["31"]
        self.assertEqual(7, lv["spellId"])
        self.assertIn(1163, [int(e["effectId"]) for e in lv["effects"]])
        rec = encode_level(lv, self.vocab)
        self.assertEqual(0.0, rec["damage"])          # pre-fix: 3040.0
        # 1163 (reduction) is `other`; 406 is `cleanse`:
        # mechanics.NAMED_KIND maps 406: "cleanse" (mechanics.py:64) and
        # classify_effect returns it (:183-184) ahead of any wording rule --
        # 406's shipped template "Removes the effects of #3" is the
        # spell-scoped dispel (mechanics.py:101-104, DISPEL_SPELL_EFFECT).
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["cleanse"]])
        self.assertEqual(0.0, rec["kinds"][KIND_INDEX["damage"]])

    def test_spell216_level1076_reduction_is_other(self):
        lv = self.levels["1076"]
        self.assertEqual([105], [int(e["effectId"]) for e in lv["effects"]])
        rec = encode_level(lv, self.vocab)
        self.assertEqual(0.0, rec["damage"])
        self.assertEqual(1.0, rec["kinds"][KIND_INDEX["other"]])

    def test_shield_witness_spell2048_level11297(self):
        lv = self.levels["11297"]
        self.assertEqual(2048, lv["spellId"])
        # 2849 dice 100/0 = 100% of caster level; no ctx -> 0, level 54 -> 54.
        self.assertEqual(0.0, encode_level(lv, self.vocab)["shield_points"])
        self.assertEqual(54.0, encode_level(lv, self.vocab, caster_level=54)["shield_points"])

class MultiElementPortTests(unittest.TestCase):
    """By-element twins (w27): same maps/guards, every element kept. The
    synthetic levels mirror shipped spell 7669 (fire+air 8-10, critp 5,
    crit dice identical) and spell 1786's TB shape."""

    def test_steamy_shape_fire_plus_air(self):
        lv = {"crit_probability": 5, "effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}],
            "critical_effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}]}
        vec, elem, dmin, dmax = lumped_damage_by_elem(lv)
        self.assertAlmostEqual(9.0, vec[2])
        self.assertAlmostEqual(9.0, vec[4])
        self.assertAlmostEqual(18.0, sum(vec))
        self.assertEqual((8.0, 10.0), (dmin[2], dmax[2]))
        self.assertEqual(2, elem)
        # Dominant legacy port unchanged: 9.0.
        self.assertAlmostEqual(9.0, lumped_damage(lv)[0])
        # Partition twins agree on the instant vector.
        self.assertEqual((vec, elem, dmin, dmax),
                         partition_damage_by_elem(lv)[0])

    def test_crit_bonus_per_crit_element(self):
        # Bonus 10 at cp5: each element .95*9 + .05*(9+10) = 9.5 (client
        # adds criticalDamageBonus per elementary damage, script.js:87096).
        lv = {"crit_probability": 5, "effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}],
            "critical_effects": [
            {"effect_id": 99, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 98, "dice_num": 8, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"}]}
        vec = lumped_damage_by_elem(lv, {"damage_critical": 10})[0]
        self.assertAlmostEqual(9.5, vec[2])
        self.assertAlmostEqual(9.5, vec[4])
        self.assertAlmostEqual(19.0, sum(vec))

    def test_multi_element_tb_partition_and_fallback_parity(self):
        lv = {"crit_probability": 0, "effects": [
            {"effect_id": 97, "dice_num": 10, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 99, "dice_num": 6, "dice_side": 6, "value": 0,
             "duration": 2, "triggers": "TB"},
            {"effect_id": 96, "dice_num": 4, "dice_side": 4, "value": 0,
             "duration": 2, "triggers": "TB"}]}
        instant, tb, te = partition_damage_by_elem(lv)
        self.assertEqual((0.0, 10.0, 0.0, 0.0, 0.0), instant[0])
        self.assertEqual(((0.0, 0.0, 6.0, 4.0, 0.0), 2, 2), tb)
        self.assertIsNone(te)
        # Fallback (trigger outside I/TB/TE): both ports refuse together.
        bad = dict(lv, effects=lv["effects"] + [
            {"effect_id": 97, "dice_num": 7, "dice_side": 7, "value": 0,
             "duration": 0, "triggers": "DP"}])
        self.assertIsNone(partition_damage(bad))
        self.assertIsNone(partition_damage_by_elem(bad))



    def test_sibling_exec_frames_793_2160_2953_normal(self):
        # 793 WITH_ANIMATION = 792 frame (target-as-caster) but row lands on
        # normal list (not inverted); 2160/2953 collapse to 1160 normal frame.
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            expanded, inv, skipped = resolve_executed_effects_framed(
                parent, resolver, parent_spell_id=1, parent_level_id=1)
            self.assertEqual(0, skipped, eid)
            self.assertEqual([], inv, eid)
            self.assertEqual([eid, 99], [e["effect_id"] for e in expanded], eid)
            exp2, sk2 = resolve_executed_effects(parent, resolver)
            self.assertEqual([eid, 99], [e["effect_id"] for e in exp2], eid)
            self.assertEqual(0, sk2, eid)

    def test_1017_inverted_self_damage_excluded_from_normal(self):
        # 1017 exec target = parent caster: subtree goes to inverted list,
        # NOT into normal expanded (so no double-count as target damage).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 12, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        expanded, inv, skipped = resolve_executed_effects_framed(
            parent, resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, skipped)
        self.assertEqual([1017], [e["effect_id"] for e in expanded])
        self.assertEqual([99], [e["effect_id"] for e in inv])
        # legacy helper must also exclude inverted rows
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual([1017], [e["effect_id"] for e in exp2])
        self.assertEqual(0, sk2)

    def test_1017_nested_frame_composition(self):
        # 1017->1160: normal inside inverted stays inverted (victim still caster).
        # 1017->1017: double invert returns to normal list.
        levels = {
            10: [{"level_id": 100, "spell_id": 10,
                  "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            30: [{"level_id": 300, "spell_id": 30,
                  "effects": [{"effect_id": 1160, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            31: [{"level_id": 310, "spell_id": 31,
                  "effects": [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        exp, inv, sk = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 30, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk)
        self.assertEqual([1017], [e["effect_id"] for e in exp])  # only the exec row itself
        self.assertEqual([1160, 99], [e["effect_id"] for e in inv])  # nested stays inverted

        exp2, inv2, sk2 = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 31, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk2)
        # double-invert: damage returns to normal list; inner exec marker was
        # encountered while walking the inverted subtree so it sits in inv.
        self.assertEqual([1017, 99], [e["effect_id"] for e in exp2])
        self.assertEqual([1017], [e["effect_id"] for e in inv2])

    def test_2873_deferred_counted_not_expanded(self):
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 2873, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        exp, inv, sk = resolve_executed_effects_framed(parent, resolver)
        self.assertEqual(1, sk)
        self.assertEqual([2873], [e["effect_id"] for e in exp])
        self.assertEqual([], inv)
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual(1, sk2)
        self.assertEqual([2873], [e["effect_id"] for e in exp2])

    def test_sibling_crit_propagation(self):
        # Crit flag propagates into exec target (same as 792/1160).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": [{"effect_id": 99, "dice_num": 50, "dice_side": 0,
                                              "value": 0, "duration": 0, "raw_zone": ""}]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953, 1017):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            exp, inv, sk = resolve_executed_effects_framed(
                parent, resolver, critical=True)
            # find the damage row
            rows = inv if eid == 1017 else exp
            dmg = [e for e in rows if e.get("effect_id") == 99]
            self.assertEqual(1, len(dmg), eid)
            self.assertEqual(50, dmg[0]["dice_num"], eid)



    def test_sibling_exec_frames_793_2160_2953_normal(self):
        # 793 WITH_ANIMATION = 792 frame (target-as-caster) but row lands on
        # normal list (not inverted); 2160/2953 collapse to 1160 normal frame.
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            expanded, inv, skipped = resolve_executed_effects_framed(
                parent, resolver, parent_spell_id=1, parent_level_id=1)
            self.assertEqual(0, skipped, eid)
            self.assertEqual([], inv, eid)
            self.assertEqual([eid, 99], [e["effect_id"] for e in expanded], eid)
            exp2, sk2 = resolve_executed_effects(parent, resolver)
            self.assertEqual([eid, 99], [e["effect_id"] for e in exp2], eid)
            self.assertEqual(0, sk2, eid)

    def test_1017_inverted_self_damage_excluded_from_normal(self):
        # 1017 exec target = parent caster: subtree goes to inverted list,
        # NOT into normal expanded (so no double-count as target damage).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 12, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        expanded, inv, skipped = resolve_executed_effects_framed(
            parent, resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, skipped)
        self.assertEqual([1017], [e["effect_id"] for e in expanded])
        self.assertEqual([99], [e["effect_id"] for e in inv])
        # legacy helper must also exclude inverted rows
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual([1017], [e["effect_id"] for e in exp2])
        self.assertEqual(0, sk2)

    def test_1017_nested_frame_composition(self):
        # 1017->1160: normal inside inverted stays inverted (victim still caster).
        # 1017->1017: double invert returns to normal list.
        levels = {
            10: [{"level_id": 100, "spell_id": 10,
                  "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            30: [{"level_id": 300, "spell_id": 30,
                  "effects": [{"effect_id": 1160, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
            31: [{"level_id": 310, "spell_id": 31,
                  "effects": [{"effect_id": 1017, "dice_num": 10, "dice_side": 1,
                               "value": 0, "duration": 0, "raw_zone": ""}],
                  "critical_effects": []}],
        }
        resolver = lambda s: levels.get(int(s)) or []
        exp, inv, sk = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 30, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk)
        self.assertEqual([1017], [e["effect_id"] for e in exp])  # only the exec row itself
        self.assertEqual([1160, 99], [e["effect_id"] for e in inv])  # nested stays inverted

        exp2, inv2, sk2 = resolve_executed_effects_framed(
            [{"effect_id": 1017, "dice_num": 31, "dice_side": 1, "value": 0, "duration": 0, "raw_zone": ""}],
            resolver, parent_spell_id=1, parent_level_id=1)
        self.assertEqual(0, sk2)
        # double-invert: damage returns to normal list; inner exec marker was
        # encountered while walking the inverted subtree so it sits in inv.
        self.assertEqual([1017, 99], [e["effect_id"] for e in exp2])
        self.assertEqual([1017], [e["effect_id"] for e in inv2])

    def test_2873_deferred_counted_not_expanded(self):
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 7, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": []}]}
        resolver = lambda s: levels.get(int(s)) or []
        parent = [{"effect_id": 2873, "dice_num": 10, "dice_side": 1,
                   "value": 0, "duration": 0, "raw_zone": ""}]
        exp, inv, sk = resolve_executed_effects_framed(parent, resolver)
        self.assertEqual(1, sk)
        self.assertEqual([2873], [e["effect_id"] for e in exp])
        self.assertEqual([], inv)
        exp2, sk2 = resolve_executed_effects(parent, resolver)
        self.assertEqual(1, sk2)
        self.assertEqual([2873], [e["effect_id"] for e in exp2])

    def test_sibling_crit_propagation(self):
        # Crit flag propagates into exec target (same as 792/1160).
        levels = {10: [{"level_id": 100, "spell_id": 10,
                        "effects": [{"effect_id": 99, "dice_num": 5, "dice_side": 0,
                                     "value": 0, "duration": 0, "raw_zone": ""}],
                        "critical_effects": [{"effect_id": 99, "dice_num": 50, "dice_side": 0,
                                              "value": 0, "duration": 0, "raw_zone": ""}]}]}
        resolver = lambda s: levels.get(int(s)) or []
        for eid in (793, 2160, 2953, 1017):
            parent = [{"effect_id": eid, "dice_num": 10, "dice_side": 1,
                       "value": 0, "duration": 0, "raw_zone": ""}]
            exp, inv, sk = resolve_executed_effects_framed(
                parent, resolver, critical=True)
            # find the damage row
            rows = inv if eid == 1017 else exp
            dmg = [e for e in rows if e.get("effect_id") == 99]
            self.assertEqual(1, len(dmg), eid)
            self.assertEqual(50, dmg[0]["dice_num"], eid)


if __name__ == "__main__":
    unittest.main()

class TimerDispelClampVocabularyTests(unittest.TestCase):
    def test_1075_duration_cut_reads_signed_dice_num(self):
        # Witness: 1075 rows ship diceNum delta, diceSide 0 (client increments duration).
        level = {"effects": [{"effectId": 1075, "diceNum": -2, "diceSide": 0, "value": 0, "duration": 0}]}
        cols = mechanic_columns(level, MechanicVocabulary({}))
        self.assertEqual(cols["duration_cut"], -2.0)

    def test_406_dispel_spell_reads_value_as_origin_spell_id(self):
        level = {"effects": [{"effectId": 406, "diceNum": 0, "diceSide": 0, "value": 1234, "duration": 0}]}
        cols = mechanic_columns(level, MechanicVocabulary({}))
        self.assertEqual(cols["dispel_spell"], 1234.0)

    def test_781_782_roll_clamp_sets_direction_and_duration(self):
        unlucky = mechanic_columns({"effects": [{"effectId": 781, "diceNum": 1, "diceSide": 0, "value": 0, "duration": 2}]}, MechanicVocabulary({}))
        maxi = mechanic_columns({"effects": [{"effectId": 782, "diceNum": 1, "diceSide": 0, "value": 0, "duration": 3}]}, MechanicVocabulary({}))
        self.assertEqual((unlucky["roll_clamp"], unlucky["roll_clamp_duration"]), (-1.0, 2.0))
        self.assertEqual((maxi["roll_clamp"], maxi["roll_clamp_duration"]), (1.0, 3.0))

    def test_1044_immunity_and_1035_1036_1045_cooldown_mods(self):
        imm = mechanic_columns({"effects": [{"effectId": 1044, "diceNum": 432, "diceSide": 0, "value": 0, "duration": 2}]}, MechanicVocabulary({}))
        add = mechanic_columns({"effects": [{"effectId": 1035, "diceNum": 50, "diceSide": 0, "value": 2, "duration": 0}]}, MechanicVocabulary({}))
        sub = mechanic_columns({"effects": [{"effectId": 1036, "diceNum": 50, "diceSide": 0, "value": 1, "duration": 0}]}, MechanicVocabulary({}))
        setv = mechanic_columns({"effects": [{"effectId": 1045, "diceNum": 50, "diceSide": 0, "value": 3, "duration": 0}]}, MechanicVocabulary({}))
        self.assertEqual((imm["immunity_spell"], imm["immunity_duration"]), (432.0, 2.0))
        self.assertEqual((add["cooldown_mod_spell"], add["cooldown_mod"]), (50.0, 2.0))
        self.assertEqual((sub["cooldown_mod_spell"], sub["cooldown_mod"]), (50.0, -1.0))
        self.assertEqual((setv["cooldown_mod_spell"], setv["cooldown_set"]), (50.0, 3.0))


class KillPricingPredicateTests(unittest.TestCase):
    """w49-killpricefix: `effect_prices_kill` / `mechanic_columns` mask+delay gate.

    Synthetic (labelled) raw-convention rows (the Touch pricer reads
    `effectId`/`targetMask`; the jsonl twin reads `effect_id`/
    `target_mask` through the same helper -- pinned against shipped
    rows in `test_live_adapter_mech.KillPricingMaskDelayTests`). Parent
    spell 7001 executes 7002 rank 1 via 1160 (the Double 74 -> 7629
    frame): the executed 141 is a rider row, stamped at expansion.
    """

    @staticmethod
    def _kill_row(mask, delay):
        return {"effectId": 141, "diceNum": 0, "diceSide": 0, "value": 0,
                "duration": 0, "delay": delay, "targetMask": mask}

    def _columns(self, parent_effects, rider_effects=None):
        levels = {}
        resolver = None
        if rider_effects is not None:
            levels = {7002: [{"level_id": 9011, "spell_id": 7002,
                              "effects": rider_effects}]}
            resolver = lambda sid: levels.get(int(sid)) or []
        level = {"spell_id": 7001, "level_id": 9001, "effects": parent_effects}
        return mechanic_columns(level, MechanicVocabulary({}),
                                level_resolver=resolver)

    def _rider_columns(self, mask, delay):
        parent = [{"effectId": 1160, "diceNum": 7002, "diceSide": 1,
                   "value": 0, "duration": -1, "delay": 0,
                   "targetMask": "a,U"}]
        return self._columns(parent, [self._kill_row(mask, delay)])

    def test_direct_rows_price_regardless_of_mask_and_delay(self):
        # INVERTED by the w49-killgate superset: `mechanic_columns`
        # calls the predicate with require_enemy=True, so a direct 141
        # prices 1 only with an enemy-permitting mask (Glutination
        # `a,A`/0 shape); a delayed direct row on a self-side mask
        # (`a`, delay 3) prices 0. The helper's legacy direct permit
        # survives only at require_enemy=False (pinned in
        # test_unexpanded_exec_and_unclassified_rows_price_zero's
        # direct `A` check and test_killgate's predicate pins).
        self.assertEqual(1.0, self._columns(
            [self._kill_row("a,A", 0)])["kill"])
        self.assertEqual(0.0, self._columns(
            [self._kill_row("a", 3)])["kill"])

    def test_double_shaped_rider_prices_zero(self):
        # 7629 shape: mask `a` (self-frame), delay 3 (fires on the
        # double's death/explosion, not at cast) -> no kill price.
        self.assertEqual(0.0, self._rider_columns("a", 3)["kill"])

    def test_rider_requires_enemy_mask_and_zero_delay(self):
        cases = [
            (("A", 0), 1.0),          # victim-side mask, immediate
            (("a,A", 0), 1.0),        # both-sides mask, immediate
            (("a", 0), 0.0),          # self-mask
            (("C", 0), 0.0),          # caster mask
            (("a,P,F282", 0), 0.0),   # caster + state filters, no `A`
            (("A", 1), 0.0),          # enemy mask but delayed
            (("a,A", 10), 0.0),       # both-sides mask but delayed
        ]
        for (mask, delay), want in cases:
            with self.subTest(mask=mask, delay=delay):
                self.assertEqual(want, self._rider_columns(mask, delay)["kill"])

    def test_unexpanded_exec_and_unclassified_rows_price_zero(self):
        # No resolver: the 1160 row alone carries no 141 at all.
        parent = [{"effectId": 1160, "diceNum": 7002, "diceSide": 1,
                   "value": 0, "duration": -1, "delay": 0,
                   "targetMask": "a,U"}]
        self.assertEqual(0.0, self._columns(parent)["kill"])
        # The helper itself: classification gates first, either key
        # convention reads, non-dict rows never price.
        rider = self._kill_row("a", 3)
        rider["_exec_rider"] = True
        self.assertFalse(effect_prices_kill(rider, True))
        self.assertFalse(effect_prices_kill(self._kill_row("A", 0), False))
        self.assertFalse(effect_prices_kill(None, True))
        self.assertTrue(effect_prices_kill(
            {"effect_id": 141, "delay": 0, "target_mask": "A"}, True))
