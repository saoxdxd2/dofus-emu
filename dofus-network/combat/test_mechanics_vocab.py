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

from combat.encounter.mechanics import (KINDS, KIND_INDEX, MechanicVocabulary,
                                        classify_effect, columns_from_record,
                                        crit_probability, encode_level,
                                        encode_official, lumped_damage,
                                        partition_damage)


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


if __name__ == "__main__":
    unittest.main()
