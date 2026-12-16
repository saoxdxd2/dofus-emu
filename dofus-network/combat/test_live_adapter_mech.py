"""Spell-condition extraction from `spells.jsonl` format + repo effects vocabulary.

Pinned against real shipped spells, not synthetic effects, because the mismatch
this guards against is precisely a *format* drift: raw D2O `diceNum/diceSide`
NdS vs repo `dice_num/dice_side` roll-min/max, camelCase vs snake_case keys,
vocabulary present in `class_Effects.json`. Numbers below were read off the
shipped tables and cross-checked by hand.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
import numpy as np
from pathlib import Path

import numpy as np

from combat.encounter.live_adapter import (EFFECT_ELEMENT, HEAL_EFFECTS,
                                           HEAL_ROUTED_ELEMENT, FightAdapter,
                                           _CONDITION_IDS, _CONDITION_KINDS,
                                           _PULL_IDS, _PUSH_IDS,
                                           _apply_family_columns,
                                           _apply_limit_columns,
                                           _apply_state_columns,
                                           _apply_triggered_split,
                                           _crit_ctx_from_actor,
                                           _crit_ctx_from_grade,
                                           _crit_probability,
                                           _expanded_level_row,
                                           _level_resolver_for, _levels_by_spell,
                                           _mechanic_vocab, _partition_damage,
                                           _partition_damage_by_elem,
                                           _spell_conditions, _steal_component,
                                           expected_damage,
                                           expected_damage_by_elem,
                                           manhattan, mechanic_columns_jsonl, replay_segment,
                                           spell_row_from_level,
                                           triggered_end_of_turn,
                                           triggered_start_of_turn)
from combat.encounter.env import Config, action_masks, initial_state, step
from combat.encounter.mechanics import (KINDS, MechanicVocabulary,
                                        lumped_damage, lumped_damage_by_elem,
                                        mechanic_columns, partition_damage,
                                        partition_damage_by_elem,
                                        resolve_executed_effects,
                                        EXECUTE_SPELL_EFFECTS)
from combat.encounter.env import Config
from combat.encounter.live_adapter import triggered_start_of_turn, _self_damage_pricing

KILL_SPELL = 186      # kill id 141, mask `a,P,F282` (own-summon type:
                      # prices kill=0 since w49-killgate Design Z)
PUSH_SPELL = 63       # push id 5
PULL_SPELL = 288
AP_LOSS_SPELL = 203   # ap_loss id 101
MP_LOSS_SPELL = 244   # mp_loss id 127
AP_STEAL_SPELL = 577  # AP steal id 84, level 3654 dice 2-4 -> ap_delta -3
MP_STEAL_SPELL = 194  # MP steal id 77, level 966 dice 1-1 -> mp_delta -1
POISON_SPELL = 66     # Sram "Poison insidieux" / "Insidious Poison"
POISON_LEVEL = 326    # effect 98, triggers TB, duration 2, dice 3-4
POISONING_SPELL = 219  # second shipped TB vector
POISONING_LEVEL = 1091  # effect 97, triggers TB, duration 3, dice 5-5
IMMEDIATE_SPELL = 202  # "Gobball Bite", effect 100, duration 0
IMMEDIATE_LEVEL = 1006
MIXED_SPELL = 469        # immediate + TB damage on one shipped level
MIXED_LEVEL = 2343       # effect 99 'I' dice 11-25 dur 0 + effect 99 'TB' dice 10 dur 1
TE_SPELL = 282           # "Flechette Empoisonnee" / "Poisoned Dart"
TE_LEVEL = 1406          # effect 100, triggers TE, duration 3, dice 1-5
TE_KLIME_SPELL = 3490    # Klime / Replique de Klime kit spell
TE_KLIME_LEVEL = 20653   # effect 99, triggers TE, duration 3, dice 21-30
KLIME_KIT = [3489, 3490, 3491]
MIXED_TE_SPELL = 1014    # immediate + TE damage on one shipped level
MIXED_TE_LEVEL = 5536    # effect 97 'I' 26-35 dur 0 + effect 97 'TE' 11-35 dur 2

MECH_TABLES = ("spell_kill", "spell_push", "spell_ap_delta", "spell_mp_delta",
               "spell_duration")


def level_for(adapter, spell_id, ref_level=1):
    cands = [lv for lv in adapter.levels.values() if lv["spell_id"] == spell_id]
    if not cands:
        return None
    elig = [lv for lv in cands if (lv.get("min_player_level") or 0) <= ref_level]
    return (max(elig, key=lambda x: x.get("min_player_level") or 0) if elig else cands[0])


def client_level_for(adapter, spell_id, ref_level=1):
    """w52 client stored-order pick, re-derived here (script.js:65359-66).

    `_pick_level` in live_adapter now follows the client rule (first
    stored level exceeding ref -> previous stored level; none
    exceeding -> last stored; first-exceeding at index 0 -> first
    row). Enemy-row baselines below re-derive expectations with this
    walk instead of `level_for`'s pre-w52 first-tie max, so the
    identity tests compare against the client-rule behaviour rather
    than main's repriced-away picks. `level_for` itself is untouched:
    player-path tests fetch explicit rows through it.
    """
    cands = [lv for lv in adapter.levels.values() if lv["spell_id"] == spell_id]
    if not cands:
        return None
    ref_level = int(ref_level or 0)
    for i, lv in enumerate(cands):
        if int(lv.get("min_player_level") or 0) > ref_level:
            return cands[i - 1] if i else cands[0]
    return cands[-1]


class MechanicColumnsJsonlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def cols(self, spell_id):
        lv = level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return mechanic_columns_jsonl(lv)

    def test_kill_spell_sets_kill(self):
        # INVERTED (w49-killgate): spell 186's 141 mask is `a,P,F282` --
        # a summon-replace kill of the caster's own creature, never an
        # opposing actor, so it prices 0 (Design Z).
        self.assertEqual(0.0, self.cols(KILL_SPELL)["kill"])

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
        # w42-testdicts: the inert dict also carries the family-default keys
        # seeded in mechanic_columns_jsonl (live_adapter.py:1343-1346; the
        # cooldown_set -1.0 is the "unset" sentinel _apply_family_columns
        # defaults to at :1465) and the buff family merged at :1353-1358
        # (mechanics.buff_columns_for_effects). Every value stays inert.
        got = mechanic_columns_jsonl({"effects": [
            {"effect_id": 999999, "dice_num": 5, "dice_side": 5, "value": 5}]},
            self.adapter_levels_vocab())
        self.assertEqual({"kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0, "ap_delta": 0.0,
                          "mp_delta": 0.0, "duration": 0.0, "state_add_id": 0.0,
                          "state_add_duration": 0.0, "state_remove_id": 0.0,
                          "shield_points": 0.0,
                          "erosion_pct": 0.0, "erosion_duration": 0.0,
                          "invis_duration": 0.0,
                          "eroded_pct": 0.0, "eroded_elem": 0.0,
                          "splash_pct": 0.0,
                          "parry_ap": 0.0, "parry_mp": 0.0,
                          "parry_duration": 0.0, "parry_trigger_mask": 0.0,
                          "duration_cut": 0.0, "dispel_spell": 0.0,
                          "dispel_all": 0.0, "roll_clamp": 0.0,
                          "roll_clamp_duration": 0.0,
                          "immunity_spell": 0.0, "immunity_duration": 0.0,
                          "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
                          "cooldown_set": -1.0,
                          "range_delta": 0.0, "range_spell_delta": 0.0,
                          "range_spell": 0.0, "range_steal": 0.0,
                          "range_lock": 0.0, "range_lock_spell": 0.0,
                          "teleport_kind": 0.0, "teleport_ref": 0.0,
                          "swap": 0.0, "carry": 0.0, "throw": 0.0,
                          "zone_kind": 0.0, "zone_radius": 0.0, "zone_shape": 0.0,
                          "zone_min_size": 0.0, "zone_width": 0.0,
                          "zone_min_width": 0.0, "zone_los": 0.0,
                          "zone_damage": 0.0, "zone_spell": 0.0,
                          "zone_endturn": 0.0, "zone_duration": 0.0,
                          "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
                          "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
                          "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
                          "aura_stride": 0.0, "aura_blocks": 0.0,
                          "aura_ring_dmg": [0.0] * 1, "aura_ring_heal": [0.0] * 1,
                          "test_los": 0.0, "cast_in_line": 0.0,
                          "cast_in_diagonal": 0.0,
                          "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
                          "buff_range": 0.0, "buff_resist": [0.0] * 5,
                          "buff_shield": 0.0, "buff_duration": 0.0,
                          "mult_dealt": [0.0] * 5,
                          "mult_received": [0.0] * 5,
                          "mult_dealt_duration": 0.0,
                          "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0,
              "charge_duration": 0.0}, got)


class FightAdapterMechEmissionTests(unittest.TestCase):
    def single_player_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def mech_values(self, spell_id, table_key, column):
        tables, lv = self.single_player_tables(spell_id)
        expected = mechanic_columns_jsonl(lv, _mechanic_vocab())[column]
        got = float(tables[table_key][0, 0, 0])
        self.assertEqual(expected, got)
        return got

    def test_pushed_spell_63_emits_player_push(self):
        self.assertGreater(self.mech_values(PUSH_SPELL, "spell_push", "push"), 0.0)
        self.assertEqual(2.0, self.mech_values(PUSH_SPELL, "spell_push", "push"))

    def test_pulled_spell_288_emits_player_pull(self):
        tables, lv = self.single_player_tables(PULL_SPELL)
        self.assertEqual(-2.0, mechanic_columns_jsonl(lv, _mechanic_vocab())["push"])
        self.assertEqual(-2.0, float(tables["spell_push"][0, 0, 0]))

    def test_kill_spell_186_emits_player_kill(self):
        # INVERTED (w49-killgate, see test_kill_spell_sets_kill): the
        # `a,P,F282` summon-type kill prices spell_kill=0.
        self.assertEqual(0.0, self.mech_values(KILL_SPELL, "spell_kill", "kill"))

    def test_ap_spell_203_emits_player_ap_delta(self):
        self.assertLess(self.mech_values(AP_LOSS_SPELL, "spell_ap_delta", "ap_delta"), 0.0)

    def test_mp_spell_244_emits_player_mp_delta(self):
        self.assertLess(self.mech_values(MP_LOSS_SPELL, "spell_mp_delta", "mp_delta"), 0.0)

    def test_ap_steal_spell_577_emits_player_ap_loss(self):
        # Id 84 "Steals .. AP" was misclassified ap_gain (+3 pinned here
        # before the NAMED_KIND fix); a steal drains the victim: -3.
        self.assertEqual(-3.0, self.mech_values(AP_STEAL_SPELL, "spell_ap_delta", "ap_delta"))

    def test_mp_steal_spell_194_emits_player_mp_loss(self):
        self.assertEqual(-1.0, self.mech_values(MP_STEAL_SPELL, "spell_mp_delta", "mp_delta"))

    def test_duration_is_emitted_for_player_spells(self):
        self.assertGreater(self.mech_values(AP_LOSS_SPELL, "spell_duration", "duration"), 0.0)

    def test_mech_tables_false_omits_mechanic_tables_and_keeps_base_output(self):
        off, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=False)
        on, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=True)
        for key in MECH_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_player_and_monster_mechanic_tables(self):
        adapter = FightAdapter(Config(spells=1, enemies=1), mech_tables=True)
        lv = level_for(adapter, PUSH_SPELL)
        self.assertIsNotNone(lv)
        player_spells = [{"id": PUSH_SPELL, "spell_level_id": lv["level_id"],
                          "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
                          "range": lv.get("range")}]
        fighters = [
            {"id": 1, "is_me": True, "name": "me", "hp": 200, "ap": 6, "mp": 3, "cell": 0},
            {"id": 2, "is_me": False, "name": "Bwork Magus", "hp": 50, "ap": 7, "mp": 5, "cell": 1},
        ]
        _spec, tables, slots, _grades = adapter.build(
            fighters, player_spells, pins={0: [PUSH_SPELL], 1: [208]})
        self.assertEqual([PUSH_SPELL], slots[0])
        self.assertEqual([208], slots[1])
        for key in MECH_TABLES:
            self.assertEqual((1, 2, 1), tables[key].shape)
        self.assertGreater(float(tables["spell_push"][0, 0, 0]), 0.0)
        self.assertGreater(float(tables["spell_push"][0, 1, 0]), 0.0)

    def test_missing_level_keeps_fallback_and_zero_mechanic_defaults(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        sp = {"id": 999999, "ap_cost": 2, "min_range": 1, "range": 4,
              "spell_level_id": None}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [999999]})
        self.assertEqual([999999], slots[0])
        self.assertEqual(999999, int(tables["spell_ids"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_ap"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_rmin"][0, 0, 0]))
        self.assertEqual(4.0, float(tables["spell_rmax"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_heal"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertEqual(0, int(tables["spell_element"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))
        for key in MECH_TABLES:
            self.assertEqual(0.0, float(tables[key][0, 0, 0]), key)

    def test_adapter_spec_carries_sourced_tackle_pair(self):
        # w52 supersedes the w49 presence0 pin: FightAdapter stamps
        # the tackle pair from the resolved grade (raw tackle bases +
        # trunc(agility/10) fold, the build_dataset 97a88fd mirror --
        # enemy pins live in test_w52_monsters_stamp), so env's gate
        # reads sourced values on live boards. This player-only board
        # resolves no enemy grade and carries no player tackle pair,
        # so both keys read the honest 0.0; lock/dodge still ship no
        # key (no grade field carries them).
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        sp = {"id": 999999, "ap_cost": 2, "min_range": 1, "range": 4,
              "spell_level_id": None}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        spec, _tables, slots, _grades = adapter.build(fighters, [sp])
        self.assertEqual([999999], slots[0])
        for key in ("lock", "dodge"):
            self.assertNotIn(key, spec)
        for key in ("tackle_block", "tackle_evade"):
            self.assertIn(key, spec)
            self.assertEqual(0.0, float(spec[key][0, 0]))

    def test_mechanic_columns_do_not_add_missing_pushed_spell(self):
        adapter = FightAdapter(Config(spells=4, enemies=0), mech_tables=True)
        lv = level_for(adapter, KILL_SPELL)
        self.assertIsNotNone(lv)
        sp = {"id": KILL_SPELL, "spell_level_id": lv["level_id"]}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, _tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [PUSH_SPELL]})
        self.assertNotIn(PUSH_SPELL, slots[0])


class StartOfTurnDamageEmissionTests(unittest.TestCase):
    """A `triggers="TB"` pure-damage effect is a poison, not an instant hit.

    `Poison insidieux` (spell 66, level 326, effect 98, Air) states dice 3-4 for
    duration 2 with a start-of-turn trigger. Before this channel the adapter
    averaged those dice into `spell_damage` (3.5) and applied them once, so the
    recorded duration never ticked. The row now carries the per-tick average in
    `spell_triggered_start_of_turn` and leaves the instant column at zero.
    """

    def build_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_level_326_carries_the_shipped_tb_trigger(self):
        _tables, lv = self.build_tables(POISON_SPELL)
        self.assertEqual(POISON_LEVEL, lv["level_id"])
        eff = lv["effects"][0]
        self.assertEqual(98, eff["effect_id"])
        self.assertEqual("TB", eff["triggers"])
        self.assertEqual(2, eff["duration"])
        self.assertEqual((3, 4), (eff["dice_num"], eff["dice_side"]))
        # (expected dice, Air element index, duration), crit-blended at cp15:
        # 0.85*3.5 (normal 3-4) + 0.15*5.5 (crit 5-6) = 3.8.
        _tb = triggered_start_of_turn(lv)
        self.assertAlmostEqual(3.8, _tb[0])
        self.assertEqual((4, 2), _tb[1:])

    def test_poison_splits_dice_into_the_tick_column_and_zeroes_the_instant_hit(self):
        tables, _lv = self.build_tables(POISON_SPELL)
        self.assertIn("spell_triggered_start_of_turn", tables)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]),
                         "the delayed hit was also paid on cast")
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertAlmostEqual(3.8, float(tables["spell_triggered_start_of_turn"][0, 0, 0]), places=4)
        self.assertEqual(4, int(tables["spell_element"][0, 0, 0]))   # Air
        self.assertEqual(2.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))

    def test_second_shipped_vector_poisoning_1091(self):
        tables, lv = self.build_tables(POISONING_SPELL)
        self.assertEqual(POISONING_LEVEL, lv["level_id"])
        self.assertEqual((5.0, 1, 3), triggered_start_of_turn(lv))     # Earth, 3 turns
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(5.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))

    def test_rows_for_spell_ids_carries_the_tick(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        rows = adapter._rows_for_spell_ids([POISON_SPELL], 1)
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual(POISON_SPELL, row["spell_id"])
        self.assertEqual(0.0, row["damage"])
        self.assertAlmostEqual(3.8, row["triggered_start_of_turn"])  # crit-blended tick
        self.assertEqual(2.0, row["duration"])

    def _client_pick_enemy_rows(self, adapter, spell_ids, ref_level):
        """Client-pick `_rows_for_spell_ids` baseline: instant-damage
        rank, no tick key (w52: `main`'s first-tie pick repriced away;
        the pick is now the client stored-order walk, re-derived via
        `client_level_for` above -- rank/no-tick semantics unchanged)."""
        vocab = _mechanic_vocab()
        picked = []
        for sid in spell_ids:
            lv = client_level_for(adapter, sid, ref_level)
            if lv is None:
                continue
            row = spell_row_from_level(lv)
            mech = mechanic_columns_jsonl(lv, vocab)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "kill_creatures": mech["kill_creatures"],
                        "kill_enemy": mech["kill_enemy"],
                        "kill_summoner": mech["kill_summoner"],
                        "duration": mech["duration"]})
            picked.append((row, _spell_conditions(lv, vocab)))
        picked.sort(key=lambda rc: (-rc[0]["damage"], -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def test_mech_tables_false_enemy_kit_matches_client_pick_baseline(self):
        # Setting/ranking `triggered_start_of_turn` with mech_tables=false
        # ranked a poison at instant+tick (spell 5186: 11+11 beats spell
        # 5184's 15.875 crit-blended) and reordered kits vs main. Off means off: no tick
        # key, instant damage intact, client-pick order and numeric fields.
        # w52 re-baseline: the baseline pick is the client stored-order
        # walk (spell 219: stored idx0 level 1091 dice5 -> idx4 level
        # 1095 dice9; spell 66 unchanged -- all mins 7 > ref 1, both
        # rules fall back to stored idx0 level 326).
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for spell_ids in ([5186, 5184], [POISON_SPELL], [POISONING_SPELL],
                          [5186, 5184, POISON_SPELL, POISONING_SPELL]):
            with self.subTest(spell_ids=spell_ids):
                got = adapter._rows_for_spell_ids(spell_ids, 1)
                want = self._client_pick_enemy_rows(adapter, spell_ids, 1)
                self.assertEqual(want, got)
                for row in got:
                    self.assertNotIn("triggered_start_of_turn", row)
        kit = adapter._rows_for_spell_ids([5186, 5184], 1)
        self.assertEqual([5184, 5186], [r["spell_id"] for r in kit])
        self.assertAlmostEqual(15.875, kit[0]["damage"])  # cp-blended (was 15.5)
        self.assertEqual(11.0, kit[1]["damage"])
        poison = adapter._rows_for_spell_ids([POISON_SPELL], 1)[0]
        self.assertEqual((POISON_SPELL, POISON_LEVEL, 4, 2.0),
                         (poison["spell_id"],
                          level_for(adapter, POISON_SPELL)["level_id"],
                          poison["element"], poison["duration"]))
        self.assertAlmostEqual(3.8, poison["damage"])  # crit-blended lumped (was 3.5)
        poisoning = adapter._rows_for_spell_ids([POISONING_SPELL], 1)[0]
        # w52 client pick at ref 1: stored idx4 level 1095 (dice 9 flat
        # TB), not idx0 level 1091 (dice 5) -- damage 9.0, element/dur same.
        self.assertEqual((POISONING_SPELL, 1095, 9.0, 1, 3.0),
                         (poisoning["spell_id"],
                          client_level_for(adapter, POISONING_SPELL)["level_id"],
                          poisoning["damage"], poisoning["element"],
                          poisoning["duration"]))

    def test_armed_duration_is_the_tb_duration_not_the_mechanic_max(self):
        # The 12 shipped pure-TB levels where the mechanic max duration
        # across *all* effects disagrees with the TB effect's own duration:
        # spell 339 (TB 1 vs max 2), spell 812 (1 vs 2), spell 831 (3 vs 4),
        # spell 3396 (2 vs 4). Arming from the max ticked once too many.
        mismatching = {
            1691: (339, 1, 12.0, 2.0), 1692: (339, 1, 12.0, 2.0),
            1693: (339, 1, 12.0, 2.0), 1694: (339, 1, 12.0, 2.0),
            1695: (339, 1, 12.0, 2.0),
            4520: (812, 1, 73.0, 2.0),
            # 831/3396 ticks crit-blended (cp5): 13.625 / 8.375; 339/812 cp0 unchanged.
            4615: (831, 3, 13.625, 4.0), 4616: (831, 3, 13.625, 4.0),
            4617: (831, 3, 13.625, 4.0), 4618: (831, 3, 13.625, 4.0),
            4619: (831, 3, 13.625, 4.0),
            20484: (3396, 2, 8.375, 4.0),
        }
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        vocab = _mechanic_vocab()
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        for level_id, (spell_id, tb_duration, tick, mech_duration) in mismatching.items():
            with self.subTest(level_id=level_id):
                lv = adapter.levels[level_id]
                self.assertEqual(spell_id, lv["spell_id"])
                tb = triggered_start_of_turn(lv)
                self.assertIsNotNone(tb)
                self.assertEqual((tick, tb_duration), (tb[0], tb[2]))
                self.assertEqual(mech_duration,
                                 mechanic_columns_jsonl(lv, vocab)["duration"])
                sp = {"id": spell_id, "spell_level_id": level_id,
                      "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
                      "range": lv.get("range")}
                _spec, tables, slots, _grades = adapter.build(
                    fighters, [sp], pins={0: [spell_id]})
                self.assertEqual([spell_id], slots[0])
                self.assertEqual(float(tb_duration),
                                 float(tables["spell_duration"][0, 0, 0]))
                self.assertEqual(tick, float(
                    tables["spell_triggered_start_of_turn"][0, 0, 0]))
        # The enemy row path arms the same duration (spell 339, level 1691).
        row = adapter._rows_for_spell_ids([339], 1)[0]
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(12.0, row["triggered_start_of_turn"])
        self.assertEqual(1.0, row["duration"])
        # ...while a mech_tables enemy poison still splits and ranks by tick.
        kit = adapter._rows_for_spell_ids([5186, 5184], 1)
        self.assertEqual([5184, 5186], [r["spell_id"] for r in kit])
        self.assertEqual(0.0, kit[1]["damage"])
        self.assertEqual(11.0, kit[1]["triggered_start_of_turn"])
        self.assertEqual(2.0, kit[1]["duration"])

    def test_mixed_immediate_and_tb_level_splits_instant_and_tick(self):
        # Real shipped mixed level 2343 (spell 469): fire 11-25 immediate on
        # effect 99 'I' duration 0, plus fire 10 'TB' duration 1 on a second
        # effect 99 (checked against the raw class table: diceNum 11/diceSide
        # 25 and diceNum 10/diceSide 0). The I partition prices the instant
        # hit -- (11+25)/2 = 18, which is also the old lumped per-element max,
        # so the instant number coincides -- and the TB partition ticks 10
        # once instead of being folded into that max or dropped.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[MIXED_LEVEL]
        self.assertEqual(MIXED_SPELL, lv["spell_id"])
        self.assertEqual([(99, "I", 11, 25, 0), (99, "TB", 10, 0, 1)],
                         [(e.get("effect_id"), e.get("triggers"),
                           e.get("dice_num"), e.get("dice_side"),
                           e.get("duration"))
                          for e in (lv.get("effects") or [])
                          if e.get("effect_id") == 99])
        self.assertEqual((10.0, 2, 1), triggered_start_of_turn(lv))   # Fire
        self.assertIsNone(triggered_end_of_turn(lv))
        sp = {"id": MIXED_SPELL, "spell_level_id": MIXED_LEVEL}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp],
                                                      pins={0: [MIXED_SPELL]})
        self.assertEqual([MIXED_SPELL], slots[0])
        self.assertAlmostEqual(19.5, float(tables["spell_damage"][0, 0, 0]), places=4)  # 0.85*18+0.15*28
        self.assertAlmostEqual(13.25, float(tables["spell_dmg_min"][0, 0, 0]), places=4)
        self.assertAlmostEqual(25.75, float(tables["spell_dmg_max"][0, 0, 0]), places=4)
        self.assertEqual(2, int(tables["spell_element"][0, 0, 0]))     # Fire
        self.assertEqual(10.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_duration"][0, 0, 0]))
        row = adapter._rows_for_spell_ids([MIXED_SPELL], 1)[0]
        # w52 client pick at ref 1: stored idx4 level 2347 (I dice
        # 26-45, crit 46-50, cp15: 0.85*35.5+0.15*48 = 37.375), not
        # idx0 level 2343 priced in the player tables above. TB dice
        # 10/dur 1 identical on both levels.
        self.assertAlmostEqual(37.375, row["damage"])  # crit-blended
        self.assertAlmostEqual(29.0, row["dmg_min"], places=4)   # 0.85*26+0.15*46
        self.assertAlmostEqual(45.75, row["dmg_max"], places=4)  # 0.85*45+0.15*50
        self.assertEqual(10.0, row["triggered_start_of_turn"])
        self.assertEqual(1.0, row["duration"])

    def test_mech_tables_false_keeps_the_pre_patch_instant_damage(self):
        tables, _lv = self.build_tables(POISON_SPELL, mech_tables=False)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        self.assertAlmostEqual(3.8, float(tables["spell_damage"][0, 0, 0]), places=4,
                         msg="mech_tables=false keeps lumped row (crit-blended EV)")
        self.assertNotIn("spell_duration", tables)

    def test_immediate_effect_100_is_not_turned_into_a_poison(self):
        tables, lv = self.build_tables(IMMEDIATE_SPELL)
        self.assertEqual(IMMEDIATE_LEVEL, lv["level_id"])
        self.assertIsNone(triggered_start_of_turn(lv))
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertAlmostEqual(20.85, float(tables["spell_damage"][0, 0, 0]), places=4)  # cp-blended
        self.assertEqual(0.0, float(tables["spell_duration"][0, 0, 0]))

    def test_state_add_and_cleanse_effect_rows_are_not_poisons(self):
        # Effect 950 adds a state, 951 removes one: neither is damage, neither is
        # `TB`, and the channel must leave both exactly where they were.
        for eid in (950, 951):
            with self.subTest(effect_id=eid):
                level = {"spell_id": 1, "effects": [
                    {"effect_id": eid, "dice_num": 0, "dice_side": 0,
                     "value": 0, "duration": 3, "triggers": "TB"}]}
                self.assertIsNone(triggered_start_of_turn(level))


class EndOfTurnDamageEmissionTests(unittest.TestCase):
    """A `triggers="TE"` pure-damage effect is end-of-turn damage, not a hit.

    `Flechette Empoisonnee` (spell 282, level 1406, effect 100) states dice
    1-5 for duration 3 with an end-of-turn trigger. Before this channel the
    adapter averaged those dice into `spell_damage` (3.0) and applied them
    once on cast, so the recorded duration never ticked. The row now carries
    the per-tick average in `spell_triggered_end_of_turn` and leaves the
    instant column at zero -- the TB split, at the opposite boundary.
    """

    def build_tables(self, spell_id, level_id=None, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = adapter.levels[level_id] if level_id is not None else level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_level_1406_carries_the_shipped_te_trigger(self):
        _tables, lv = self.build_tables(TE_SPELL, TE_LEVEL)
        self.assertEqual(TE_SPELL, lv["spell_id"])
        eff = lv["effects"][0]
        self.assertEqual(100, eff["effect_id"])
        self.assertEqual("TE", eff["triggers"])
        self.assertEqual(3, eff["duration"])
        self.assertEqual((1, 5), (eff["dice_num"], eff["dice_side"]))
        # (expected dice, Neutral element index, duration), cp5-blended: 3.15.
        _te = triggered_end_of_turn(lv)
        self.assertAlmostEqual(3.15, _te[0])
        self.assertEqual((0, 3), _te[1:])
        self.assertIsNone(triggered_start_of_turn(lv))

    def test_pure_te_splits_dice_into_the_tick_column_and_zeroes_the_instant_hit(self):
        tables, _lv = self.build_tables(TE_SPELL, TE_LEVEL)
        self.assertIn("spell_triggered_end_of_turn", tables)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]),
                         "the delayed hit was also paid on cast")
        self.assertEqual(0.0, float(tables["spell_dmg_min"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_dmg_max"][0, 0, 0]))
        self.assertAlmostEqual(3.15, float(tables["spell_triggered_end_of_turn"][0, 0, 0]), places=4)
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(0, int(tables["spell_element"][0, 0, 0]))     # Neutral
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertFalse(bool(tables["spell_ally"][0, 0, 0]))

    def test_second_shipped_vector_klime_spell_3490(self):
        tables, lv = self.build_tables(TE_KLIME_SPELL, TE_KLIME_LEVEL)
        self.assertEqual(TE_KLIME_LEVEL, lv["level_id"])
        self.assertEqual((30.0, 2, 3), triggered_end_of_turn(lv))     # Fire, cp45-blended, 3 turns
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertEqual(30.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(2, int(tables["spell_element"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))

    def test_rows_for_spell_ids_carries_the_tick(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        row = adapter._rows_for_spell_ids([TE_SPELL], 1)[0]
        self.assertEqual(TE_SPELL, row["spell_id"])
        self.assertEqual(0.0, row["damage"])
        self.assertAlmostEqual(3.15, row["triggered_end_of_turn"])  # crit-blended
        self.assertEqual(0.0, row["triggered_start_of_turn"])
        self.assertEqual(3.0, row["duration"])

    def _client_pick_enemy_rows(self, adapter, spell_ids, ref_level):
        """Client-pick pre-TE enemy rows: instant-damage rank, no tick
        keys (w52 stored-order pick via `client_level_for`)."""
        vocab = _mechanic_vocab()
        picked = []
        for sid in spell_ids:
            lv = client_level_for(adapter, sid, ref_level)
            if lv is None:
                continue
            row = spell_row_from_level(lv)
            mech = mechanic_columns_jsonl(lv, vocab)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "kill_creatures": mech["kill_creatures"],
                        "kill_enemy": mech["kill_enemy"],
                        "kill_summoner": mech["kill_summoner"],
                        "duration": mech["duration"]})
            picked.append((row, _spell_conditions(lv, vocab)))
        picked.sort(key=lambda rc: (-rc[0]["damage"], -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def test_mech_tables_false_enemy_kit_matches_client_pick_baseline(self):
        # mech_tables=false means off for TE too: no tick keys, instant damage
        # intact, client-pick order and numeric fields -- for the 282 host kit
        # (Kanniball Sarbak / Kannemik spell_ids) and for Klime's kit, whose
        # 3490 is pure TE. The [3490, 76] pair is the blocker-1 probe: counting
        # the tick while mech_tables=false would rank 3490 at 30+30=60 and
        # beat spell 76's instant; correctly ranked off, 30.0 loses.
        # w52 re-baseline: spell 213 client pick at ref 1 is stored
        # idx5 level 10762 (dice 13-15, crit 16, cp5: 14.1), not idx0
        # level 1061 (9.1); spells 282/283 levels are dice-flat across
        # ranks, so their rows are unchanged (3.15 tick/damage kept).
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for spell_ids in (KLIME_KIT, [282, 283, 213], [TE_KLIME_SPELL, 76],
                          [TE_SPELL, 76]):
            with self.subTest(spell_ids=spell_ids):
                got = adapter._rows_for_spell_ids(spell_ids, 1)
                want = self._client_pick_enemy_rows(adapter, spell_ids, 1)
                self.assertEqual(want, got)
                for row in got:
                    self.assertNotIn("triggered_end_of_turn", row)
                    self.assertNotIn("triggered_start_of_turn", row)
        kit = adapter._rows_for_spell_ids([TE_KLIME_SPELL, 76], 1)
        self.assertEqual([76, TE_KLIME_SPELL], [r["spell_id"] for r in kit])
        klime = adapter._rows_for_spell_ids(KLIME_KIT, 1)
        self.assertEqual([3490, 3491, 3489], [r["spell_id"] for r in klime])
        self.assertEqual(30.0, klime[0]["damage"])  # crit-blended (was 25.5)
        dart = adapter._rows_for_spell_ids([TE_SPELL], 1)[0]
        self.assertAlmostEqual(3.15, dart["damage"])  # crit-blended (was 3.0)

    def test_mech_tables_true_kit_order_matches_the_off_order(self):
        # With mech tables on, instant+tick reproduces the averaged damage, so
        # slot ranking (Klime kit, 282 host kit) is the pre-TE order.
        # w27 exception, quantified: exactly one swap in the Klime kit.
        # Spell 3491's instant partition is fire+air (21-30 each, blended
        # 27.75 per element): summed rank 55.5 passes 3490's TE-tick rank
        # 30.0, where dominant-only ranked it below (27.75 < 30.0).
        on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        self.assertEqual([3490, 3491, 3489],
                         [r["spell_id"] for r in off._rows_for_spell_ids(KLIME_KIT, 1)])
        self.assertEqual([3491, 3490, 3489],
                         [r["spell_id"] for r in on._rows_for_spell_ids(KLIME_KIT, 1)])
        # w42-testdicts (was: on order == off order for the 282 kit): spell
        # 283 is a TE heal (effect 108 dice 11-40, duration 3, level 1411).
        # _apply_triggered_split moves its heal off the instant `heal`
        # column into `triggered_end_of_turn_heal` (live_adapter.py:1136-
        # 1144) and `_rank_damage` adds heal ticks at the FIRST ranking
        # tier (:1199-1200, commit 19dc410), so on-mode ranks 283 (25.5)
        # above 213's 9.1 instant earth. Off-mode keeps heal as the second
        # sort key (-damage, -heal), so 283 stays last there. The Klime
        # parity above is unchanged: damage ticks already reproduced
        # instant+tick (and 3491 summed beats 3490's tick, w27 pin kept).
        self.assertEqual([213, 282, 283],
                         [r["spell_id"] for r in off._rows_for_spell_ids([282, 283, 213], 1)])
        self.assertEqual([283, 213, 282],
                         [r["spell_id"] for r in on._rows_for_spell_ids([282, 283, 213], 1)])

    def test_mech_tables_false_keeps_the_pre_patch_instant_damage(self):
        tables, _lv = self.build_tables(TE_SPELL, TE_LEVEL, mech_tables=False)
        self.assertNotIn("spell_triggered_end_of_turn", tables)
        self.assertNotIn("spell_triggered_start_of_turn", tables)
        self.assertAlmostEqual(3.15, float(tables["spell_damage"][0, 0, 0]), places=4,
                         msg="mech_tables=false keeps lumped row (crit-blended EV)")
        self.assertAlmostEqual(1.25, float(tables["spell_dmg_min"][0, 0, 0]), places=4)
        self.assertAlmostEqual(5.05, float(tables["spell_dmg_max"][0, 0, 0]), places=4)
        self.assertNotIn("spell_duration", tables)

    def test_pure_tb_output_is_unchanged_by_the_te_channel(self):
        # Spell 66 stays a TB row: same instant zero, same TB tick, same
        # duration/element, and the new TE column reads zero for it.
        tables, _lv = self.build_tables(POISON_SPELL, POISON_LEVEL)
        self.assertEqual(0.0, float(tables["spell_damage"][0, 0, 0]))
        self.assertAlmostEqual(3.8, float(tables["spell_triggered_start_of_turn"][0, 0, 0]), places=4)
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertEqual(4, int(tables["spell_element"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_duration"][0, 0, 0]))

    def test_mixed_immediate_and_te_level_splits_instant_and_tick(self):
        # Real shipped mixed level 5536 (spell 1014): Earth 26-35 immediate on
        # effect 97 'I' duration 0, plus Earth 11-35 'TE' duration 2. The I
        # partition prices the instant hit ((26+35)/2 = 30.5, again the old
        # lumped per-element max) and the TE partition ticks (11+35)/2 = 23
        # twice at the victim's turn-ends.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[MIXED_TE_LEVEL]
        self.assertEqual(MIXED_TE_SPELL, lv["spell_id"])
        self.assertEqual([(97, "I", 26, 35, 0), (97, "TE", 11, 35, 2)],
                         [(e.get("effect_id"), e.get("triggers"),
                           e.get("dice_num"), e.get("dice_side"),
                           e.get("duration"))
                          for e in (lv.get("effects") or [])
                          if e.get("effect_id") == 97])
        self.assertAlmostEqual(24.125, triggered_end_of_turn(lv)[0])  # cp5-blended tick
        self.assertEqual((1, 2), triggered_end_of_turn(lv)[1:])     # Earth
        self.assertIsNone(triggered_start_of_turn(lv))
        tables, _lv = self.build_tables(MIXED_TE_SPELL, MIXED_TE_LEVEL)
        self.assertAlmostEqual(32.0, float(tables["spell_damage"][0, 0, 0]), places=4)  # cp5-blended
        self.assertAlmostEqual(27.25, float(tables["spell_dmg_min"][0, 0, 0]), places=4)
        self.assertAlmostEqual(36.75, float(tables["spell_dmg_max"][0, 0, 0]), places=4)
        self.assertEqual(1, int(tables["spell_element"][0, 0, 0]))     # Earth
        self.assertAlmostEqual(24.125, float(tables["spell_triggered_end_of_turn"][0, 0, 0]), places=4)
        self.assertEqual(0.0, float(tables["spell_triggered_start_of_turn"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_duration"][0, 0, 0]))
        row = adapter._rows_for_spell_ids([MIXED_TE_SPELL], 1)[0]
        self.assertAlmostEqual(32.0, row["damage"])
        self.assertAlmostEqual(24.125, row["triggered_end_of_turn"])

    def test_mixed_tb_and_te_at_distinct_durations_falls_back_lumped(self):
        # Synthetic level (labelled as such): TB duration 2 + TE duration 3 on
        # one level. The single `spell_duration` column cannot arm both timers
        # at distinct durations, so both partitions fall back and the level
        # stays on the lumped immediate path (no shipped level does this).
        level = {"spell_id": 1, "effects": [
            {"effect_id": 100, "dice_num": 3, "dice_side": 4, "value": 0,
             "duration": 2, "triggers": "TB"},
            {"effect_id": 100, "dice_num": 1, "dice_side": 5, "value": 0,
             "duration": 3, "triggers": "TE"}]}
        self.assertIsNone(triggered_start_of_turn(level))
        self.assertIsNone(triggered_end_of_turn(level))

    def test_armed_duration_is_the_te_duration_not_the_mechanic_max(self):
        # Synthetic (labelled): no shipped pure-TE level has a mechanic-max
        # duration above its TE duration (checked over the whole table), so
        # splice a duration-5 non-damage effect into level 1406's effects and
        # confirm the armed duration is still the TE effect's own 3.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = {**adapter.levels[TE_LEVEL]}
        lv["effects"] = list(lv["effects"]) + [
            {"effect_id": 950, "dice_num": 0, "dice_side": 0, "value": 0,
             "duration": 5, "triggers": "TE"}]
        self.assertEqual(5.0, mechanic_columns_jsonl(lv, _mechanic_vocab())["duration"])
        _te = triggered_end_of_turn(lv)  # cp5-blended tick 3.15, TE duration 3
        self.assertAlmostEqual(3.15, _te[0])
        self.assertEqual((0, 3), _te[1:])
        adapter.levels[TE_LEVEL] = lv
        sp = {"id": TE_SPELL, "spell_level_id": TE_LEVEL}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp],
                                                      pins={0: [TE_SPELL]})
        self.assertEqual([TE_SPELL], slots[0])
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))
        self.assertAlmostEqual(3.15, float(tables["spell_triggered_end_of_turn"][0, 0, 0]), places=4)

    def test_state_effect_rows_are_not_end_of_turn_damage(self):
        for eid in (950, 951):
            with self.subTest(effect_id=eid):
                level = {"spell_id": 1, "effects": [
                    {"effect_id": eid, "dice_num": 0, "dice_side": 0,
                     "value": 0, "duration": 3, "triggers": "TE"}]}
                self.assertIsNone(triggered_end_of_turn(level))

    def test_immediate_effect_100_is_not_turned_into_end_of_turn_damage(self):
        tables, lv = self.build_tables(IMMEDIATE_SPELL, IMMEDIATE_LEVEL)
        self.assertIsNone(triggered_end_of_turn(lv))
        self.assertEqual(0.0, float(tables["spell_triggered_end_of_turn"][0, 0, 0]))
        self.assertAlmostEqual(20.85, float(tables["spell_damage"][0, 0, 0]), places=4)  # cp-blended


class MixedTriggeredSplitTests(unittest.TestCase):
    """I+TB / I+TE levels partition by trigger instead of lumping into instant.

    Shipped witnesses: level 2343 (spell 469, I fire 11-25 + TB fire 10 dur 1)
    and level 5536 (spell 1014, I earth 26-35 + TE earth 11-35 dur 2). Pure
    levels keep their pre-split rows byte for byte; `mech_tables=False` keeps
    the lumped row for every level, mixed included.
    """

    @staticmethod
    def _damage_effects(lv):
        """(index, effect) pairs classified as damage, re-derived in the test."""
        out = []
        for idx, eff in enumerate(lv.get("effects") or []):
            lo = eff.get("dice_num") or 0
            hi = eff.get("dice_side") or lo
            if lo >= 10000 or hi >= 100000:
                continue
            if eff.get("effect_id") in EFFECT_ELEMENT and (lo or hi):
                out.append((idx, eff))
        return out

    @staticmethod
    def _old_pure_tick(lv, trigger):
        picked, blocked = [], False
        for _idx, eff in MixedTriggeredSplitTests._damage_effects(lv):
            lo = float(eff.get("dice_num") or 0)
            hi = float(eff.get("dice_side") or (eff.get("dice_num") or 0))
            if (str(eff.get("triggers") or "") == trigger
                    and int(eff.get("duration") or 0) > 0):
                picked.append(((lo + hi) / 2.0, EFFECT_ELEMENT[eff["effect_id"]],
                               int(eff.get("duration") or 0)))
            else:
                blocked = True
        if not picked or blocked:
            return None
        # Crit-blended tick (independent recomputation, bonus 0 in these
        # rows): per-element tiers blended element-wise at cp/100, dominant
        # picked after blending, duration stays the normal partition's.
        p = float(lv.get("crit_probability") or 0) / 100.0
        if p > 0:
            crit_by = {}
            crit_lv = {"effects": lv.get("critical_effects") or []}
            for _idx, eff in MixedTriggeredSplitTests._damage_effects(crit_lv):
                if str(eff.get("triggers") or "") != trigger:
                    continue
                lo = float(eff.get("dice_num") or 0)
                hi = float(eff.get("dice_side") or (eff.get("dice_num") or 0))
                elem = EFFECT_ELEMENT[eff["effect_id"]]
                crit_by[elem] = max(crit_by.get(elem, 0.0), (lo + hi) / 2.0)
            if crit_by:
                normal_by = {}
                for avg, elem, _dur in picked:
                    normal_by[elem] = max(normal_by.get(elem, 0.0), avg)
                blended = {e: (1.0 - p) * normal_by.get(e, 0.0)
                           + p * crit_by.get(e, 0.0)
                           for e in list(normal_by) + [x for x in crit_by
                                                       if x not in normal_by]}
                elem = max(blended, key=lambda e: blended[e])
                return (blended[elem], elem, picked[0][2])
        return max(picked, key=lambda t: t[0])

    def _pre_split_mech_row(self, lv, vocab):
        """Pre-split mech-tables row: lumped instant, pure-only tick zeroing.

        Updated for w27 summed semantics: under mech gating the scalar
        columns carry vector sums and the row gains the elem keys. The
        sums here are rebuilt from the by-element pricing API, not from
        `_apply_triggered_split`, so the sweep still checks the wiring
        (partition instant vs lumped, tick zeroing, duration) rather
        than comparing the function to itself."""
        row = spell_row_from_level(lv)
        mech = mechanic_columns_jsonl(lv, vocab)
        row.update({"kill": mech["kill"], "push": mech["push"],
                    "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                    "kill_creatures": mech["kill_creatures"],
                    "kill_enemy": mech["kill_enemy"],
                    "kill_summoner": mech["kill_summoner"],
                    "duration": mech["duration"]})
        _apply_state_columns(row, mech)
        tb = self._old_pure_tick(lv, "TB")
        te = self._old_pure_tick(lv, "TE")
        row["triggered_start_of_turn"] = tb[0] if tb else 0.0
        row["triggered_end_of_turn"] = te[0] if te else 0.0
        # w42-testdicts: _apply_triggered_split always emits both heal-tick
        # keys (live_adapter.py:1136-1137), zero when no heal partition
        # survives the _triggered_heal guard (:1035-1039). Levels where a
        # heal partition DOES survive are transformed (heal/duration) and
        # asserted separately in the sweep loop, so the zeros here are the
        # correct pre-split expectation everywhere else.
        row["triggered_start_of_turn_heal"] = 0.0
        row["triggered_end_of_turn_heal"] = 0.0
        tick = tb or te
        if tick:
            row["damage"] = 0.0
            row["dmg_min"] = 0.0
            row["dmg_max"] = 0.0
            row["element"] = tick[1]
            row["duration"] = float(tick[2])
        vec_split = _partition_damage_by_elem(lv)
        if vec_split is None:
            vec, _heal, dmin_vec, dmax_vec = expected_damage_by_elem(lv)
            row["damage_elem"] = vec
            row["triggered_start_of_turn_elem"] = (0.0,) * 5
            row["triggered_end_of_turn_elem"] = (0.0,) * 5
            row["damage"] = sum(vec)
            row["dmg_min"] = sum(dmin_vec)
            row["dmg_max"] = sum(dmax_vec)
        else:
            (ivec, _elem, dmin_vec, dmax_vec), itb, ite = vec_split
            row["damage_elem"] = ivec
            row["triggered_start_of_turn_elem"] = itb[0] if itb else (0.0,) * 5
            row["triggered_end_of_turn_elem"] = ite[0] if ite else (0.0,) * 5
            row["triggered_start_of_turn"] = sum(row["triggered_start_of_turn_elem"])
            row["triggered_end_of_turn"] = sum(row["triggered_end_of_turn_elem"])
            row["damage"] = sum(ivec)
            row["dmg_min"] = sum(dmin_vec)
            row["dmg_max"] = sum(dmax_vec)
        return row

    def _new_mech_row(self, lv, vocab):
        row = spell_row_from_level(lv)
        mech = mechanic_columns_jsonl(lv, vocab)
        row.update({"kill": mech["kill"], "push": mech["push"],
                    "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                    "kill_creatures": mech["kill_creatures"],
                    "kill_enemy": mech["kill_enemy"],
                    "kill_summoner": mech["kill_summoner"],
                    "duration": mech["duration"]})
        _apply_state_columns(row, mech)
        return _apply_triggered_split(row, lv)

    def _pre_split_rows(self, adapter, spell_ids, ref_level):
        """Pre-split `mech_tables=False` enemy rows (no tick keys, damage
        rank) at the w52 client stored-order pick (`client_level_for`):
        the split wiring is what this baseline isolates, not the pick."""
        vocab = _mechanic_vocab()
        picked = []
        for sid in spell_ids:
            lv = client_level_for(adapter, sid, ref_level)
            if lv is None:
                continue
            row = spell_row_from_level(lv)
            mech = mechanic_columns_jsonl(lv, vocab)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "kill_creatures": mech["kill_creatures"],
                        "kill_enemy": mech["kill_enemy"],
                        "kill_summoner": mech["kill_summoner"],
                        "duration": mech["duration"]})
            picked.append((row, _spell_conditions(lv, vocab)))
        picked.sort(key=lambda rc: (-rc[0]["damage"], -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def _mixed_spell_ids(self, adapter):
        ids = set()
        for lv in adapter.levels.values():
            if lv["spell_id"] in ids:
                continue
            trigs = {str(e.get("triggers") or "")
                     for _i, e in self._damage_effects(lv)}
            if "I" in trigs and ("TB" in trigs or "TE" in trigs):
                ids.add(lv["spell_id"])
        return sorted(ids)

    def test_pure_rows_match_client_pick_expectations(self):
        # w42-testdicts: rows also gain the always-present mech-gated keys
        # emitted on every on-mode row -- triggered_*_heal
        # (_apply_triggered_split live_adapter.py:1136-1137), buff_*
        # (_apply_buff_columns :1514-1520), duration_cut/dispel/roll_clamp/
        # immunity/cooldown_*/steal_* (_apply_family_columns :1453-1465),
        # self_* + state_*_self (_apply_self_columns :747-750). All zero
        # for these witnesses (cooldown_set -1.0 sentinel); every
        # pre-existing VALUE below was verified unchanged at staging
        # 74f4925 by direct probe -- pure rows 66/282/202 and mixed
        # 469/1014 carry no TB/TE heal and no buff/family/self effect.
        # w48-rangeprice adds the range_* keys (_apply_range_columns):
        # all zero on these witnesses, and range_can_boost 0.0 because
        # every picked level (326/1406/1006/2343/5536) ships
        # rangeCanBeBoosted False in class_SpellLevels.
        # w49-multipliers adds mult_* keys (_apply_mult_columns) and the
        # gereg buff_duration key: all zero on these witnesses (no 28xx
        # or buff row in levels 326/1406/1006/2343/5536).
        # w49-s2a adds the grid-align keys (_apply_grid_align): the
        # picked levels' own need_los/cast_in_line values (326: line
        # only; 1406/2343: los only; 1006/5536: neither; diagonal
        # nowhere in these five).
        # Named witnesses: spell 66 / level 326 / effect 98 (pure TB),
        # spell 282 / level 1406 (pure TE), spell 202 / level 1006 (pure I).
        # w52 client pick (ref_level 1): spell 469 reprices to stored
        # idx4 level 2347 (I dice 26-45 / crit 46-50) -- its dict below
        # is re-derived from that level; spells 66 (mins 7 > ref 1:
        # both rules idx0), 282 (dice flat across ranks 1406-1410),
        # 202 and 1014 (single stored level) are pick-invariant.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv326 = adapter.levels[326]
        self.assertEqual((98, "TB", 3, 4, 2),
                         (lv326["effects"][0]["effect_id"],
                          lv326["effects"][0]["triggers"],
                          lv326["effects"][0]["dice_num"],
                          lv326["effects"][0]["dice_side"],
                          lv326["effects"][0]["duration"]))
        self.assertEqual(
            {"spell_id": 66, "ap": 3.0, "rmin": 1.0, "rmax": 4.0,
             "damage": 0.0, "dmg_min": 0.0, "dmg_max": 0.0, "heal": 0.0,
             "element": 4, "ally": False, "kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0,
             "ap_delta": 0.0, "mp_delta": 0.0, "duration": 2.0,
             "triggered_start_of_turn": 0.85 * 3.5 + 0.15 * 5.5, "triggered_end_of_turn": 0.0,  # cp15 tick
             "damage_elem": (0.0,) * 5,
             "triggered_start_of_turn_elem": (0.0, 0.0, 0.0, 0.0, 0.85 * 3.5 + 0.15 * 5.5),
             "triggered_end_of_turn_elem": (0.0,) * 5,
             "state_add_id": 0.0, "state_add_duration": 0.0,
             "state_remove_id": 0.0, "shield_points": 0.0, "erosion_pct": 0.0, "erosion_duration": 0.0, "invis_duration": 0.0,
             "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
             "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
             "parry_trigger_mask": 0.0, "summon_bodies": 0.0,
             "summon_hp": 0.0, "summon_damage": 0.0,
             "max_cast_turn": 0.0, "max_cast_target": 1.0,
             "max_cast_fight": 0.0, "initial_cooldown": 0.0,
             "global_cooldown": 0.0, "min_cast_interval": 0.0,
              "triggered_start_of_turn_heal": 0.0,
              "triggered_end_of_turn_heal": 0.0,
              "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
              "buff_range": 0.0, "buff_resist": [0.0] * 5,
              "buff_shield": 0.0, "buff_duration": 0.0,
              "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
              "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0,
              "duration_cut": 0.0, "dispel_spell": 0.0,
              "dispel_all": 0.0, "roll_clamp": 0.0,
              "roll_clamp_duration": 0.0,
              "immunity_spell": 0.0, "immunity_duration": 0.0,
              "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
              "cooldown_set": -1.0,
              "steal_damage": 0.0, "steal_element": 0.0,
              "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
              "heal_bonus": 0.0,
              "range_delta": 0.0, "range_spell_delta": 0.0,
              "range_spell": 0.0, "range_steal": 0.0,
              "range_lock": 0.0, "range_lock_spell": 0.0,
              "range_can_boost": 0.0,
              "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
              "carry": 0.0, "throw": 0.0, "zone_kind": 0.0,
              "zone_radius": 0.0, "zone_shape": 0.0, "zone_damage": 0.0, "zone_spell": 0.0,
              "zone_endturn": 0.0, "zone_duration": 0.0,
              "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
              "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
              "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
              "aura_stride": 0.0, "aura_blocks": 0.0,
              "aura_ring_dmg": [0.0] * 1, "aura_ring_heal": [0.0] * 1,
              "test_los": 0.0, "cast_in_line": 1.0,
              "cast_in_diagonal": 0.0,
              "self_damage": 0.0, "self_damage_elem": 0,
              "self_heal": 0.0,
              "state_add_self_id": 0.0, "state_add_self_duration": 0.0,
              "state_remove_self_id": 0.0},
            adapter._rows_for_spell_ids([66], 1)[0])
        self.assertEqual(
            {"spell_id": 282, "ap": 6.0, "rmin": 1.0, "rmax": 7.0,
             "damage": 0.0, "dmg_min": 0.0, "dmg_max": 0.0, "heal": 0.0,
             "element": 0, "ally": False, "kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0,
             "ap_delta": 0.0, "mp_delta": 0.0, "duration": 3.0,
             "triggered_start_of_turn": 0.0, "triggered_end_of_turn": 0.95 * 3.0 + 0.05 * 6.0,  # cp5 tick
             "damage_elem": (0.0,) * 5,
             "triggered_start_of_turn_elem": (0.0,) * 5,
             "triggered_end_of_turn_elem": (0.95 * 3.0 + 0.05 * 6.0, 0.0, 0.0, 0.0, 0.0),
             "state_add_id": 0.0, "state_add_duration": 0.0,
             "state_remove_id": 0.0, "shield_points": 0.0, "erosion_pct": 0.0, "erosion_duration": 0.0, "invis_duration": 0.0,
             "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
             "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
             "parry_trigger_mask": 0.0, "summon_bodies": 0.0,
             "summon_hp": 0.0, "summon_damage": 0.0,
             "max_cast_turn": 0.0, "max_cast_target": 0.0,
             "max_cast_fight": 0.0, "initial_cooldown": 0.0,
             "global_cooldown": 0.0, "min_cast_interval": 0.0,
              "triggered_start_of_turn_heal": 0.0,
              "triggered_end_of_turn_heal": 0.0,
              "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
              "buff_range": 0.0, "buff_resist": [0.0] * 5,
              "buff_shield": 0.0, "buff_duration": 0.0,
              "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
              "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0,
              "duration_cut": 0.0, "dispel_spell": 0.0,
              "dispel_all": 0.0, "roll_clamp": 0.0,
              "roll_clamp_duration": 0.0,
              "immunity_spell": 0.0, "immunity_duration": 0.0,
              "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
              "cooldown_set": -1.0,
              "steal_damage": 0.0, "steal_element": 0.0,
              "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
              "heal_bonus": 0.0,
              "range_delta": 0.0, "range_spell_delta": 0.0,
              "range_spell": 0.0, "range_steal": 0.0,
              "range_lock": 0.0, "range_lock_spell": 0.0,
              "range_can_boost": 0.0,
              "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
              "carry": 0.0, "throw": 0.0, "zone_kind": 0.0,
              "zone_radius": 0.0, "zone_shape": 0.0, "zone_damage": 0.0, "zone_spell": 0.0,
              "zone_endturn": 0.0, "zone_duration": 0.0,
              "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
              "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
              "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
              "aura_stride": 0.0, "aura_blocks": 0.0,
              "aura_ring_dmg": [0.0] * 3, "aura_ring_heal": [0.0] * 3,
              "test_los": 1.0, "cast_in_line": 0.0,
              "cast_in_diagonal": 0.0,
              "self_damage": 0.0, "self_damage_elem": 0,
              "self_heal": 0.0,
              "state_add_self_id": 0.0, "state_add_self_duration": 0.0,
              "state_remove_self_id": 0.0},
            adapter._rows_for_spell_ids([282], 1)[0])
        self.assertEqual(
            {"spell_id": 202, "ap": 4.0, "rmin": 1.0, "rmax": 1.0,
             "damage": 0.95 * 20.5 + 0.05 * 27.5, "dmg_min": 0.95 * 18.0 + 0.05 * 25.0,
             "dmg_max": 0.95 * 23.0 + 0.05 * 30.0, "heal": 0.0,  # cp5-blended
             "element": 0, "ally": False, "kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0,
             "ap_delta": 0.0, "mp_delta": 0.0, "duration": 0.0,
             "triggered_start_of_turn": 0.0, "triggered_end_of_turn": 0.0,
             "damage_elem": (0.95 * 20.5 + 0.05 * 27.5, 0.0, 0.0, 0.0, 0.0),
             "triggered_start_of_turn_elem": (0.0,) * 5,
             "triggered_end_of_turn_elem": (0.0,) * 5,
             "state_add_id": 0.0, "state_add_duration": 0.0,
             "state_remove_id": 0.0, "shield_points": 0.0, "erosion_pct": 0.0, "erosion_duration": 0.0, "invis_duration": 0.0,
             "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
             "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
             "parry_trigger_mask": 0.0, "summon_bodies": 0.0,
             "summon_hp": 0.0, "summon_damage": 0.0,
             "max_cast_turn": 0.0, "max_cast_target": 1.0,
             "max_cast_fight": 0.0, "initial_cooldown": 0.0,
             "global_cooldown": 0.0, "min_cast_interval": 0.0,
              "triggered_start_of_turn_heal": 0.0,
              "triggered_end_of_turn_heal": 0.0,
              "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
              "buff_range": 0.0, "buff_resist": [0.0] * 5,
              "buff_shield": 0.0, "buff_duration": 0.0,
              "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
              "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0,
              "duration_cut": 0.0, "dispel_spell": 0.0,
              "dispel_all": 0.0, "roll_clamp": 0.0,
              "roll_clamp_duration": 0.0,
              "immunity_spell": 0.0, "immunity_duration": 0.0,
              "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
              "cooldown_set": -1.0,
              "steal_damage": 0.0, "steal_element": 0.0,
              "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
              "heal_bonus": 0.0,
              "range_delta": 0.0, "range_spell_delta": 0.0,
              "range_spell": 0.0, "range_steal": 0.0,
              "range_lock": 0.0, "range_lock_spell": 0.0,
              "range_can_boost": 0.0,
              "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
              "carry": 0.0, "throw": 0.0, "zone_kind": 0.0,
              "zone_radius": 0.0, "zone_shape": 0.0, "zone_damage": 0.0, "zone_spell": 0.0,
              "zone_endturn": 0.0, "zone_duration": 0.0,
              "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
              "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
              "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
              "aura_stride": 0.0, "aura_blocks": 0.0,
              "aura_ring_dmg": [0.0] * 1, "aura_ring_heal": [0.0] * 1,
              "test_los": 0.0, "cast_in_line": 0.0,
              "cast_in_diagonal": 0.0,
              "self_damage": 0.0, "self_damage_elem": 0,
              "self_heal": 0.0,
              "state_add_self_id": 0.0, "state_add_self_duration": 0.0,
              "state_remove_self_id": 0.0},
            adapter._rows_for_spell_ids([202], 1)[0])
        # Mixed picked rows (ref_level 1 client-picks levels 2347 / 5536).
        self.assertEqual(
            {"spell_id": 469, "ap": 4.0, "rmin": 1.0, "rmax": 10.0,
             "damage": 0.85 * 35.5 + 0.15 * 48.0, "dmg_min": 0.85 * 26.0 + 0.15 * 46.0,
             "dmg_max": 0.85 * 45.0 + 0.15 * 50.0, "heal": 0.0,  # cp15-blended, level 2347 dice
             "element": 2, "ally": False, "kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0,
             "ap_delta": 0.0, "mp_delta": 0.0, "duration": 1.0,
             "triggered_start_of_turn": 10.0, "triggered_end_of_turn": 0.0,
             "damage_elem": (0.0, 0.0, 0.85 * 35.5 + 0.15 * 48.0, 0.0, 0.0),
             "triggered_start_of_turn_elem": (0.0, 0.0, 10.0, 0.0, 0.0),
             "triggered_end_of_turn_elem": (0.0,) * 5,
             "state_add_id": 0.0, "state_add_duration": 0.0,
             "state_remove_id": 0.0, "shield_points": 0.0, "erosion_pct": 0.0, "erosion_duration": 0.0, "invis_duration": 0.0,
             "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
             "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
             "parry_trigger_mask": 0.0, "summon_bodies": 0.0,
             "summon_hp": 0.0, "summon_damage": 0.0,
             "max_cast_turn": 0.0, "max_cast_target": 1.0,
             "max_cast_fight": 0.0, "initial_cooldown": 0.0,
             "global_cooldown": 0.0, "min_cast_interval": 0.0,
              "triggered_start_of_turn_heal": 0.0,
              "triggered_end_of_turn_heal": 0.0,
              "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
              "buff_range": 0.0, "buff_resist": [0.0] * 5,
              "buff_shield": 0.0, "buff_duration": 0.0,
              "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
              "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0,
              "duration_cut": 0.0, "dispel_spell": 0.0,
              "dispel_all": 0.0, "roll_clamp": 0.0,
              "roll_clamp_duration": 0.0,
              "immunity_spell": 0.0, "immunity_duration": 0.0,
              "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
              "cooldown_set": -1.0,
              "steal_damage": 0.0, "steal_element": 0.0,
              "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
              "heal_bonus": 0.0,
              "range_delta": 0.0, "range_spell_delta": 0.0,
              "range_spell": 0.0, "range_steal": 0.0,
              "range_lock": 0.0, "range_lock_spell": 0.0,
              "range_can_boost": 0.0,
              "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
              "carry": 0.0, "throw": 0.0, "zone_kind": 0.0,
              "zone_radius": 0.0, "zone_shape": 0.0, "zone_damage": 0.0, "zone_spell": 0.0,
              "zone_endturn": 0.0, "zone_duration": 0.0,
              "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
              "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
              "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
              "aura_stride": 0.0, "aura_blocks": 0.0,
              "aura_ring_dmg": [0.0] * 2, "aura_ring_heal": [0.0] * 2,
              "test_los": 1.0, "cast_in_line": 0.0,
              "cast_in_diagonal": 0.0,
              "self_damage": 0.0, "self_damage_elem": 0,
              "self_heal": 0.0,
              "state_add_self_id": 0.0, "state_add_self_duration": 0.0,
              "state_remove_self_id": 0.0},
            adapter._rows_for_spell_ids([469], 1)[0])
        self.assertEqual(
            {"spell_id": 1014, "ap": 5.0, "rmin": 1.0, "rmax": 1.0,
             "damage": 0.95 * 30.5 + 0.05 * 60.5, "dmg_min": 0.95 * 26.0 + 0.05 * 51.0,
             "dmg_max": 0.95 * 35.0 + 0.05 * 70.0, "heal": 0.0,  # cp5-blended
             "element": 1, "ally": False, "kill": 0.0, "kill_creatures": [], "kill_enemy": 0.0,
             "kill_summoner": 0.0, "push": 0.0,
             "ap_delta": 0.0, "mp_delta": 0.0, "duration": 2.0,
             "triggered_start_of_turn": 0.0, "triggered_end_of_turn": 0.95 * 23.0 + 0.05 * 45.5,  # cp5 tick
             "damage_elem": (0.0, 0.95 * 30.5 + 0.05 * 60.5, 0.0, 0.0, 0.0),
             "triggered_start_of_turn_elem": (0.0,) * 5,
             "triggered_end_of_turn_elem": (0.0, 0.95 * 23.0 + 0.05 * 45.5, 0.0, 0.0, 0.0),
             "state_add_id": 0.0, "state_add_duration": 0.0,
             "state_remove_id": 0.0, "shield_points": 0.0, "erosion_pct": 0.0, "erosion_duration": 0.0, "invis_duration": 0.0,
             "eroded_pct": 0.0, "eroded_elem": 0.0, "splash_pct": 0.0,
             "parry_ap": 0.0, "parry_mp": 0.0, "parry_duration": 0.0,
             "parry_trigger_mask": 0.0, "summon_bodies": 0.0,
             "summon_hp": 0.0, "summon_damage": 0.0,
             "max_cast_turn": 0.0, "max_cast_target": 0.0,
             "max_cast_fight": 0.0, "initial_cooldown": 0.0,
             "global_cooldown": 0.0, "min_cast_interval": 0.0,
              "triggered_start_of_turn_heal": 0.0,
              "triggered_end_of_turn_heal": 0.0,
              "buff_ap": 0.0, "buff_mp": 0.0, "buff_power": 0.0, "buff_duration": 0.0,
              "buff_range": 0.0, "buff_resist": [0.0] * 5,
              "buff_shield": 0.0, "buff_duration": 0.0,
              "mult_dealt": [0.0] * 5, "mult_received": [0.0] * 5,
              "mult_dealt_duration": 0.0, "mult_received_duration": 0.0,
              "punishment_cap": 0.0, "punishment_duration": 0.0,
              "charge_basic": 0.0, "charge_spell": 0.0, "charge_duration": 0.0,
              "duration_cut": 0.0, "dispel_spell": 0.0,
              "dispel_all": 0.0, "roll_clamp": 0.0,
              "roll_clamp_duration": 0.0,
              "immunity_spell": 0.0, "immunity_duration": 0.0,
              "cooldown_mod_spell": 0.0, "cooldown_mod": 0.0,
              "cooldown_set": -1.0,
              "steal_damage": 0.0, "steal_element": 0.0,
              "best_damage": 0.0, "heal_elem": 2.0, "heal_pct": 0.0,
              "heal_bonus": 0.0,
              "range_delta": 0.0, "range_spell_delta": 0.0,
              "range_spell": 0.0, "range_steal": 0.0,
              "range_lock": 0.0, "range_lock_spell": 0.0,
              "range_can_boost": 0.0,
              "teleport_kind": 0.0, "teleport_ref": 0.0, "swap": 0.0,
              "carry": 0.0, "throw": 0.0, "zone_kind": 0.0,
              "zone_radius": 0.0, "zone_shape": 0.0, "zone_damage": 0.0, "zone_spell": 0.0,
              "zone_endturn": 0.0, "zone_duration": 0.0,
              "zone_elem": 0.0, "bomb_count": 0.0, "aura": 0.0,
              "aura_kind": 0.0, "aura_radius": 0.0, "aura_delta": 0.0,
              "aura_elem": 0.0, "aura_spell": 0.0, "aura_duration": 0.0,
              "aura_stride": 0.0, "aura_blocks": 0.0,
              "aura_ring_dmg": [0.0] * 2, "aura_ring_heal": [0.0] * 2,
              "test_los": 0.0, "cast_in_line": 0.0,
              "cast_in_diagonal": 0.0,
              "self_damage": 0.0, "self_damage_elem": 0,
              "self_heal": 0.0,
              "state_add_self_id": 0.0, "state_add_self_duration": 0.0,
              "state_remove_self_id": 0.0},
            adapter._rows_for_spell_ids([1014], 1)[0])

    def test_mech_tables_false_mixed_rows_match_client_pick_baseline(self):
        # Quantified legacy diff: zero, by construction -- the split only runs
        # under mech_tables=True, so off keeps the lumped instant (tick damage
        # included, never ticking) and pre-split ranking for every mixed spell.
        # w52: the baseline pick is the client stored-order walk (e.g.
        # spell 469 idx4 level 2347 lumped 37.375, not idx0 19.5).
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        mixed_ids = self._mixed_spell_ids(off)
        self.assertIn(469, mixed_ids)
        self.assertIn(1014, mixed_ids)
        for ref_level in (1, 200):
            with self.subTest(ref_level=ref_level):
                got = off._rows_for_spell_ids(mixed_ids, ref_level)
                want = self._pre_split_rows(off, mixed_ids, ref_level)
                self.assertEqual(want, got)
                got_by_id = {r["spell_id"]: r for r in got}
                want_by_id = {r["spell_id"]: r for r in want}
                changed = [sid for sid in want_by_id
                           if got_by_id.get(sid) != want_by_id[sid]]
                self.assertEqual([], changed)
                for row in got:
                    self.assertNotIn("triggered_start_of_turn", row)
                    self.assertNotIn("triggered_end_of_turn", row)
        # Spell 832 is a level where split instant (water) differs from the
        # lumped dominant (tick fire) -- off must still price the lumped row.
        # w52 client pick: stored idx4 level 4624 (I water 3-10 avg 6.5,
        # TB fire 10) -- lumped 10.0, split instant 6.5.
        lv832 = client_level_for(off, 832, 1)
        lumped = expected_damage(lv832)
        self.assertEqual(lumped[0], off._rows_for_spell_ids([832], 1)[0]["damage"])
        on = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        self.assertEqual(_partition_damage(lv832)[0][0],
                         on._rows_for_spell_ids([832], 1)[0]["damage"])
        self.assertNotEqual(lumped[0], _partition_damage(lv832)[0][0])

    def test_split_instant_diff_set_over_shipped_mixed_levels(self):
        # Recomputed from the shipped tables: 134 mixed I+tick levels (119
        # I+TB + 15 I+TE), 131 split (3 TB-partition levels carry duration -1
        # and fall back lumped). Among the split levels the I-only instant
        # differs from the lumped dominant on exactly 9 levels (crit blend
        # moved 4621 back into coincidence) -- where the tick tier beat the
        # I tier under the lumped per-element max. On the other 122 the
        # instant number coincides; the tick column is the diff.
        adapter = FightAdapter(Config())
        mixed, eligible, changed, fallback = [], [], [], []
        for level_id, lv in sorted(adapter.levels.items()):
            trigs = {str(e.get("triggers") or "")
                     for _i, e in self._damage_effects(lv)}
            if not ("I" in trigs and ("TB" in trigs or "TE" in trigs)):
                continue
            mixed.append(level_id)
            split = _partition_damage(lv)
            if split is None:
                fallback.append(level_id)
                continue
            eligible.append(level_id)
            lumped = expected_damage(lv)
            if split[0] != (lumped[0], lumped[1], lumped[3], lumped[4]):
                changed.append(level_id)
        self.assertEqual(134, len(mixed))
        self.assertEqual(131, len(eligible))
        self.assertEqual([21720, 32851, 32853], fallback)
        self.assertEqual([4620, 4622, 4623, 4624,
                          19960, 19961, 19962, 19963, 19964], changed)

    def test_cross_partition_element_residual_count(self):
        # Residual: the row carries one element (the instant's when an I
        # partition exists) and env ticks are scalar, so a tick partition of a
        # different element is resisted as the instant element. 22 of the 131
        # split mixed levels have differing partition dominant elements.
        adapter = FightAdapter(Config())
        cross = []
        for level_id, lv in sorted(adapter.levels.items()):
            split = _partition_damage(lv)
            if split is None:
                continue
            instant, tb, te = split
            tick = tb or te
            trigs = {str(e.get("triggers") or "")
                     for _i, e in self._damage_effects(lv)}
            if tick and "I" in trigs and instant[0] > 0 and tick[1] != instant[1]:
                cross.append((level_id, lv["spell_id"]))
        self.assertEqual(22, len(cross))
        self.assertEqual({637, 832, 1163, 1377, 3672, 4248},
                         {sid for _lid, sid in cross})

    def _synthetic_row(self, adapter, effects):
        level_id = 990000001
        while level_id in adapter.levels:
            level_id += 1
        spell_id = 424242
        taken = {lv.get("spell_id") for lv in adapter.levels.values()}
        while spell_id in taken:
            spell_id += 1
        lv = {"level_id": level_id, "spell_id": spell_id,
              "min_player_level": 0, "ap_cost": 3, "min_range": 1, "range": 4,
              "effects": effects}
        adapter.levels[level_id] = lv
        return adapter._rows_for_spell_ids([spell_id], 1)[0], lv

    @staticmethod
    def _eff(eid, lo, hi, duration, triggers):
        return {"effect_id": eid, "dice_num": lo, "dice_side": hi, "value": 0,
                "duration": duration, "triggers": triggers}

    def test_fallbacks_stay_lumped_synthetically(self):
        # Synthetic levels (labelled): each fallback keeps lumped instant,
        # zero ticks and the mechanic-max duration, exactly as pre-split.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        vocab = _mechanic_vocab()
        cases = {
            "trigger_outside_I_TB_TE": [
                self._eff(97, 10, 10, 0, "I"), self._eff(97, 5, 5, 1, "TB"),
                self._eff(97, 7, 7, 0, "DP")],
            "tb_duration_zero": [
                self._eff(97, 10, 10, 0, "I"), self._eff(97, 5, 5, 0, "TB")],
            "tb_duration_negative": [
                self._eff(97, 10, 10, 0, "I"), self._eff(97, 5, 5, -1, "TB")],
            "tb_durations_nonuniform": [
                self._eff(97, 10, 10, 0, "I"), self._eff(97, 5, 5, 1, "TB"),
                self._eff(97, 6, 6, 2, "TB")],
            "te_durations_nonuniform": [
                self._eff(97, 10, 10, 0, "I"), self._eff(97, 5, 5, 1, "TE"),
                self._eff(97, 6, 6, 3, "TE")],
            "tb_te_distinct_durations": [
                self._eff(100, 10, 10, 0, "I"), self._eff(97, 5, 5, 1, "TB"),
                self._eff(99, 6, 6, 3, "TE")],
        }
        for name, effects in cases.items():
            with self.subTest(case=name):
                row, lv = self._synthetic_row(adapter, effects)
                self.assertIsNone(_partition_damage(lv))
                self.assertIsNone(triggered_start_of_turn(lv))
                self.assertIsNone(triggered_end_of_turn(lv))
                lumped = spell_row_from_level(lv)
                # w27: under mech gating the fallback lumped instant is the
                # summed per-element EV (mono cases below coincide with the
                # dominant lumped row; the tb_te_distinct_durations case is
                # neutral10+earth5+fire6 = 21 summed vs 10 dominant).
                vec, _h, dmin_vec, dmax_vec = expected_damage_by_elem(lv)
                self.assertEqual(sum(vec), row["damage"])
                self.assertEqual(sum(dmin_vec), row["dmg_min"])
                self.assertEqual(sum(dmax_vec), row["dmg_max"])
                self.assertEqual(lumped["element"], row["element"])
                self.assertEqual(vec, row["damage_elem"])
                self.assertEqual(0.0, row["triggered_start_of_turn"])
                self.assertEqual(0.0, row["triggered_end_of_turn"])
                self.assertEqual(mechanic_columns_jsonl(lv, vocab)["duration"],
                                 row["duration"])

    def test_tb_and_te_at_one_duration_split_synthetically(self):
        # Synthetic (labelled): TB and TE partitions sharing one duration can
        # both arm from the single spell_duration column, so they split.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        row, lv = self._synthetic_row(adapter, [
            self._eff(100, 10, 12, 0, "I"), self._eff(97, 4, 6, 2, "TB"),
            self._eff(99, 20, 22, 2, "TE")])
        self.assertEqual(((11.0, 0, 10.0, 12.0), (5.0, 1, 2), (21.0, 2, 2)),
                         _partition_damage(lv))
        self.assertEqual(11.0, row["damage"])
        self.assertEqual(0, row["element"])          # instant partition's element
        self.assertEqual(5.0, row["triggered_start_of_turn"])
        self.assertEqual(21.0, row["triggered_end_of_turn"])
        self.assertEqual(2.0, row["duration"])

    def test_sweep_every_shipped_level_partitions_and_pure_stability(self):
        # Pure-python sweep over every shipped normal level (no env stepping):
        # eligible partitions are disjoint, union to the damage set, and price
        # by the within-partition tier rule; fallback and pure levels keep the
        # pre-split mech row byte for byte -- except levels carrying a
        # guard-surviving TB/TE heal partition (93 shipped), whose heal moves
        # to the tick columns and duration re-arms at the heal partition
        # (w42-testdicts, asserted inline below). Shipped TB/TE damage
        # partitions are duration-uniform and never co-occur, counted here.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        vocab = _mechanic_vocab()
        nonuniform = 0
        tb_te_together = 0
        for level_id, lv in sorted(adapter.levels.items()):
            de = self._damage_effects(lv)
            trigs = [str(e.get("triggers") or "") for _i, e in de]
            for trigger in ("TB", "TE"):
                ds = {int(e.get("duration") or 0)
                      for _i, e in de if str(e.get("triggers") or "") == trigger}
                if len(ds) > 1:
                    nonuniform += 1
            if "TB" in trigs and "TE" in trigs:
                tb_te_together += 1
            split = _partition_damage(lv)
            new_row = self._new_mech_row(lv, vocab)
            is_pure = len(set(trigs)) == 1 and bool(trigs)
            # Documented crit residual: a pure level whose crit damage
            # carries a trigger with no normal partition (e.g. 16691: normal
            # I, crit TB) prices its instant partition without that unmatched
            # crit component, so it differs from the lumped pre-split row by
            # design (see `_partition_damage`). Everything else is byte-equal.
            _crit_de = self._damage_effects({"effects": lv.get("critical_effects") or []})
            _crit_unmatched = bool(_crit_de) and float(lv.get("crit_probability") or 0) > 0 \
                and not {str(e.get("triggers") or "") for _i, e in _crit_de} <= set(trigs)
            # Heal-over-time partitions surviving the _triggered_heal guard
            # (live_adapter.py:1035-1039: uniform duration, 0 refused, -1 =
            # permanent kept). _apply_triggered_split (:1134-1144) reprices
            # the instant `heal` from the non-TB/TE heal lines only and puts
            # the partition EV on triggered_*_heal; duration re-arms at the
            # heal partition when no damage tick exists (:1151-1152,
            # :1173-1178), else stays the damage tick's. Tick/instant heals
            # recomputed here from the raw partition dice via
            # spell_row_from_level on partition-only rows (heal-only rows
            # price dmg 0, so their `heal` is the partition EV).
            _hot = {}
            for _trig in ("TB", "TE"):
                # w49 bestelemheal: routed heal ids (3005/3007/3009/3011/
                # 3013/407) split TB/TE partitions exactly like the legacy
                # ids -- `_triggered_heal` prices them by direct max-avg
                # (legacy `_price_effects` heal counts HEAL_EFFECTS only),
                # mirrored here tick-for-tick.
                _part = [e for e in (lv.get("effects") or [])
                         if (e["effect_id"] in HEAL_EFFECTS
                             or e["effect_id"] in HEAL_ROUTED_ELEMENT)
                         and str(e.get("triggers") or "") == _trig]
                if _part:
                    _ds = {int(e.get("duration") or 0) for e in _part}
                    if len(_ds) == 1 and next(iter(_ds)) != 0:
                        _avg = 0.0
                        for _e in _part:
                            _lo = _e.get("dice_num") or 0
                            _hi = _e.get("dice_side") or _lo
                            if _lo >= 10000 or _hi >= 100000:
                                continue
                            _avg = max(_avg, (_lo + _hi) / 2.0
                                       if (_lo or _hi)
                                       else float(_e.get("value") or 0))
                        _hot[_trig] = (_avg, next(iter(_ds)))
            if (split is None or is_pure) and not _crit_unmatched:
                pre_row = self._pre_split_mech_row(lv, vocab)
                if _hot:
                    # `ally` joins the diff set: a pure HoT split flips it
                    # (pre-existing `_apply_triggered_split` behavior, now
                    # also reached by routed TB/TE heal levels).
                    _diff_keys = {"heal", "duration", "ally",
                                  "triggered_start_of_turn_heal",
                                  "triggered_end_of_turn_heal"}
                    self.assertEqual(
                        {k: v for k, v in pre_row.items()
                         if k not in _diff_keys},
                        {k: v for k, v in new_row.items()
                         if k not in _diff_keys},
                        "level %d moved outside heal/duration" % level_id)
                    self.assertEqual(_hot.get("TB", (0.0,))[0],
                                     new_row["triggered_start_of_turn_heal"],
                                     "level %d TB heal tick" % level_id)
                    self.assertEqual(_hot.get("TE", (0.0,))[0],
                                     new_row["triggered_end_of_turn_heal"],
                                     "level %d TE heal tick" % level_id)
                    _inst_heal = [e for e in (lv.get("effects") or [])
                                  if e["effect_id"] in HEAL_EFFECTS
                                  and str(e.get("triggers") or "")
                                  not in ("TB", "TE")]
                    self.assertEqual(
                        spell_row_from_level(
                            {"spell_id": 1, "effects": _inst_heal})["heal"],
                        new_row["heal"],
                        "level %d instant heal" % level_id)
                    _tick = (split[1] or split[2]) if split else None
                    if _tick:
                        self.assertEqual(float(_tick[2]),
                                         new_row["duration"],
                                         "level %d duration" % level_id)
                    else:
                        self.assertEqual(
                            float((_hot.get("TB") or _hot.get("TE"))[1]),
                            new_row["duration"],
                            "level %d duration" % level_id)
                else:
                    self.assertEqual(pre_row, new_row,
                                     "level %d moved" % level_id)
            if split is None:
                continue
            groups = {}
            for idx, eff in de:
                groups.setdefault(str(eff.get("triggers") or ""), []).append(idx)
            idx_sets = [set(v) for v in groups.values()]
            union = set().union(*idx_sets) if idx_sets else set()
            self.assertEqual({i for i, _e in de}, union, "level %d" % level_id)
            for a in range(len(idx_sets)):
                for b in range(a + 1, len(idx_sets)):
                    self.assertFalse(idx_sets[a] & idx_sets[b],
                                     "level %d partitions overlap" % level_id)
            instant, tb, te = split
            def price(trigger):
                part = [e for _i, e in de
                        if str(e.get("triggers") or "") == trigger]
                # Per-partition crit blend: crit effects of this trigger
                # blend inside the partition (bonus 0 in sweep rows).
                crit_part = [e for e in (lv.get("critical_effects") or [])
                             if str(e.get("triggers") or "") == trigger]
                dmg, elem, _h, dmin, dmax = expected_damage({
                    "effects": part, "critical_effects": crit_part,
                    "crit_probability": lv.get("crit_probability") or 0})
                return dmg, elem, dmin, dmax
            self.assertEqual(price("I"), instant, "level %d" % level_id)
            if tb is None:
                self.assertNotIn("TB", groups)
            else:
                self.assertEqual(price("TB")[:2] + (tb[2],), tb,
                                 "level %d" % level_id)
            if te is None:
                self.assertNotIn("TE", groups)
            else:
                self.assertEqual(price("TE")[:2] + (te[2],), te,
                                 "level %d" % level_id)
        self.assertEqual(0, nonuniform)
        self.assertEqual(0, tb_te_together)


STATE_TABLES = ("spell_state_add", "spell_state_remove", "spell_state_duration")
STATE_ADD_SPELL, STATE_ADD_LEVEL = 851, 4721      # 950 value 12, duration 2
STATE_REMOVE_SPELL, STATE_REMOVE_LEVEL = 852, 4726  # 951 value 12, duration 0
STATE_MINUS1_SPELL, STATE_MINUS1_LEVEL = 2987, 19189  # 951 v105 d0, 950 v106 d-1


class StateCarriageTests(unittest.TestCase):
    """Effect 950's `value` (the state id) and its own duration, effect 951's
    `value`: before this channel both were dropped -- a level carrying a 950
    row produced a row with no trace of which state it applied. Spell 851 /
    level 4721 is the shipped witness (950 value 12 duration 2, beside a
    duration-3 TB effect, so the mechanic-max `duration` is 3 while the
    state's own is 2); spell 852 / level 4726 removes that same state 12.
    """

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=2, enemies=0), mech_tables=True)
        cls.vocab = _mechanic_vocab()

    def cols(self, level_id):
        return mechanic_columns_jsonl(self.adapter.levels[level_id], self.vocab)

    def test_shipped_950_and_951_values_survive_extract(self):
        # Spell 4 / level 16: 950 value 192 duration 1 (the pre-patch loss).
        eff950 = [e for e in self.adapter.levels[16]["effects"]
                  if e["effect_id"] == 950]
        self.assertEqual([(192, 1)], [(e["value"], e["duration"]) for e in eff950])
        got = self.cols(16)
        self.assertEqual(192.0, got["state_add_id"])
        self.assertEqual(1.0, got["state_add_duration"])
        self.assertEqual(0.0, got["state_remove_id"])

    def test_state_duration_is_the_950_rows_own_not_the_mechanic_max(self):
        got = self.cols(STATE_ADD_LEVEL)
        self.assertEqual(12.0, got["state_add_id"])
        self.assertEqual(2.0, got["state_add_duration"])
        self.assertEqual(3.0, got["duration"])   # TB effect 101 carries 3
        got_rm = self.cols(STATE_REMOVE_LEVEL)
        self.assertEqual(12.0, got_rm["state_remove_id"])
        self.assertEqual(0.0, got_rm["state_add_id"])

    def test_minus_one_duration_is_carried_verbatim(self):
        # Spell 2987 / level 19189: 951 removes 105, then 950 adds 106 for -1.
        got = self.cols(STATE_MINUS1_LEVEL)
        self.assertEqual(106.0, got["state_add_id"])
        self.assertEqual(-1.0, got["state_add_duration"])
        self.assertEqual(105.0, got["state_remove_id"])

    def test_deactivated_952_carries_no_state_identity(self):
        # Synthetic (labelled): the 952 notification row, value 56/duration 2
        # as shipped on state 56, must not read as an add or a remove.
        level = {"effects": [{"effect_id": 952, "dice_num": 0, "dice_side": 0,
                              "value": 56, "duration": 2, "triggers": "I"}]}
        got = mechanic_columns_jsonl(level, self.vocab)
        self.assertEqual((0.0, 0.0, 0.0), (got["state_add_id"],
                                           got["state_add_duration"],
                                           got["state_remove_id"]))

    def test_multiple_state_rows_last_in_effect_order_wins_synthetic(self):
        # Synthetic (labelled): one scalar slot per level. Shipped levels
        # carry several 950/951 rows (624 / 259 levels), so the adapter keeps
        # the last in effect order -- the same overwrite env applies per cast.
        level = {"effects": [
            {"effect_id": 950, "dice_num": 0, "dice_side": 0, "value": 42,
             "duration": 1},
            {"effect_id": 950, "dice_num": 0, "dice_side": 0, "value": 1081,
             "duration": 2},
            {"effect_id": 951, "dice_num": 0, "dice_side": 0, "value": 60,
             "duration": 0},
            {"effect_id": 951, "dice_num": 0, "dice_side": 0, "value": 61,
             "duration": 0}]}
        got = mechanic_columns_jsonl(level, self.vocab)
        self.assertEqual((1081.0, 2.0, 61.0), (got["state_add_id"],
                                               got["state_add_duration"],
                                               got["state_remove_id"]))

    def _build_pair(self, mech_tables):
        adapter = FightAdapter(Config(spells=2, enemies=0), mech_tables=mech_tables)
        spells = [{"id": STATE_ADD_SPELL, "spell_level_id": STATE_ADD_LEVEL},
                  {"id": STATE_REMOVE_SPELL, "spell_level_id": STATE_REMOVE_LEVEL}]
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        return adapter.build(fighters, spells,
                             pins={0: [STATE_ADD_SPELL, STATE_REMOVE_SPELL]})

    def test_build_emits_state_tables_under_mech_tables(self):
        _spec, tables, slots, _g = self._build_pair(mech_tables=True)
        self.assertEqual([STATE_ADD_SPELL, STATE_REMOVE_SPELL], slots[0])
        for key in STATE_TABLES:
            self.assertEqual((1, 1, 2), tables[key].shape, key)
        self.assertEqual(12.0, float(tables["spell_state_add"][0, 0, 0]))
        self.assertEqual(2.0, float(tables["spell_state_duration"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_state_remove"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_state_add"][0, 0, 1]))
        self.assertEqual(12.0, float(tables["spell_state_remove"][0, 0, 1]))
        self.assertEqual(3.0, float(tables["spell_duration"][0, 0, 0]))

    def test_build_mech_tables_false_has_no_state_tables_or_row_keys(self):
        _spec, off, _slots, _g = self._build_pair(mech_tables=False)
        _spec2, on, _slots2, _g2 = self._build_pair(mech_tables=True)
        for key in STATE_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        # w27: the summed scalar columns legitimately differ on/off for
        # multi-element rows in this pair (13->16 and 9->12: a +3 second
        # element in each picked level) -- on carries their vector sum.
        self.assertNotIn("spell_damage_elem", off)
        self.assertIn("spell_damage_elem", on)
        self.assertEqual([13.0, 9.0], off["spell_damage"][0, 0].tolist())
        import numpy as _np
        _np.testing.assert_allclose(
            on["spell_damage"], on["spell_damage_elem"].sum(axis=-1))
        for key, value in off.items():
            if key in ("spell_damage", "spell_dmg_min", "spell_dmg_max"):
                continue
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_enemy_rows_carry_state_only_under_mech_tables(self):
        on = FightAdapter(Config(spells=2, enemies=1), mech_tables=True)
        row = on._rows_for_spell_ids([STATE_ADD_SPELL], 1)[0]
        self.assertEqual((12.0, 2.0, 0.0), (row["state_add_id"],
                                            row["state_add_duration"],
                                            row["state_remove_id"]))
        off = FightAdapter(Config(spells=2, enemies=1), mech_tables=False)
        off_row = off._rows_for_spell_ids([STATE_ADD_SPELL], 1)[0]
        for key in ("state_add_id", "state_add_duration", "state_remove_id"):
            self.assertNotIn(key, off_row)
        # Pre-state enemy row, rebuilt by hand: identical fields, damage rank.
        lv = on.levels[STATE_ADD_LEVEL]
        want = spell_row_from_level(lv)
        mech = mechanic_columns_jsonl(lv, self.vocab)
        want.update({"kill": mech["kill"], "push": mech["push"],
                     "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                     "kill_creatures": mech["kill_creatures"],
                     "kill_enemy": mech["kill_enemy"],
                     "kill_summoner": mech["kill_summoner"],
                     "duration": mech["duration"]})
        self.assertEqual(want, off_row)

    def test_state_carries_no_damage_rank(self):
        # A state id is not damage: ranking carries neither state_add_id
        # nor state_remove_id on either mode. w52 client picks at ref 1
        # (851: idx4 level 4725, dice/state flat vs idx0 -- row
        # unchanged; 852: idx4 level 4730, earth 3-7 + air 7-16) make
        # the modes legitimately disagree on ORDER for the pair: off
        # ranks dominant-only (851: 13.0 earth > 852: 11.5 air), on
        # ranks the summed elements (852: 5.0 + 11.5 = 16.5 > 851:
        # 13.0 + 3.0 = 16.0). The state columns (852 adds 13/dur2 at
        # 4730, removes 12) ride along unranked in both orders.
        on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        self.assertEqual(
            [STATE_ADD_SPELL, STATE_REMOVE_SPELL],
            [r["spell_id"] for r in off._rows_for_spell_ids(
                [STATE_ADD_SPELL, STATE_REMOVE_SPELL], 1)])
        self.assertEqual(
            [STATE_REMOVE_SPELL, STATE_ADD_SPELL],
            [r["spell_id"] for r in on._rows_for_spell_ids(
                [STATE_ADD_SPELL, STATE_REMOVE_SPELL], 1)])
        self.assertEqual(
            [202, STATE_ADD_SPELL],
            [r["spell_id"] for r in off._rows_for_spell_ids(
                [STATE_ADD_SPELL, 202], 1)])
        self.assertEqual(
            [202, STATE_ADD_SPELL],
            [r["spell_id"] for r in on._rows_for_spell_ids(
                [STATE_ADD_SPELL, 202], 1)])


class StealVocabTests(unittest.TestCase):
    """Steal ids 82/91-95 are damage in the adapter's element map too.

    82 (`class_Effects` "(fixed Neutral steal)") was absent, so its shipped
    levels priced at zero damage; the base `EFFECT_ELEMENT` literal rotated
    91/93/94/95 to wrong elements and was saved only by the `monster_mech`
    import override. Heal ids align to `battle_solver`'s {81, 108, 143} --
    81 and 143 are both worded "(HP restored)" in `class_Effects`. Effect
    1200 "(best element)" stays excluded: no shipped handler prices it
    without caster stats (see the note at `EFFECT_ELEMENT`).
    """

    # spell 7239 "Bloodthirsty Madness", level 31584: single effect 82, dice 300-300.
    FIXED_STEAL_LEVEL = 31584
    # spell 886 "Snack", level 4896: effect 82 dice 1-20, triggers TB, duration 4
    # (plus non-damage 101/127 TB rows).
    TB_STEAL_LEVEL = 4896
    # spell 470 "Seismic Punch", level 2348: single effect 143, dice 50-50.
    HEAL143_LEVEL = 2348
    EXPECTED_ELEMENT = {100: 0, 97: 1, 99: 2, 96: 3, 98: 4,
                        82: 0, 91: 3, 92: 1, 93: 4, 94: 2, 95: 0}

    def test_runtime_element_map_is_element_correct(self):
        for eid, elem in self.EXPECTED_ELEMENT.items():
            with self.subTest(effect_id=eid):
                self.assertEqual(elem, EFFECT_ELEMENT[eid])

    def test_base_element_map_survives_monster_mech_import_failure(self):
        # Fresh subprocess with `combat.monster_mech` stubbed empty (its
        # DAMAGE_EFFECTS import then fails and the try-block passes): the
        # literal base dict alone must still be element-correct, 82 included.
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, types\n"
            "sys.path.insert(0, %r)\n"
            "sys.modules['combat.monster_mech'] = types.ModuleType('combat.monster_mech')\n"
            "from combat.encounter.live_adapter import EFFECT_ELEMENT\n"
            "print(sorted(EFFECT_ELEMENT.items()))\n" % str(root))
        out = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(0, out.returncode, out.stderr)
        got = dict(eval(out.stdout.strip(), {"__builtins__": {}}, {}))
        self.assertEqual({int(k): v for k, v in self.EXPECTED_ELEMENT.items()}, got)

    def test_expected_damage_real_fixed_neutral_steal_level(self):
        adapter = FightAdapter(Config())
        lv = adapter.levels[self.FIXED_STEAL_LEVEL]
        self.assertEqual(7239, lv["spell_id"])
        self.assertEqual(82, lv["effects"][0]["effect_id"])
        self.assertEqual((300.0, 0, 0.0, 300.0, 300.0), expected_damage(lv))

    def test_pure_tb_steal_level_ticks_damage_component_only(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[self.TB_STEAL_LEVEL]
        self.assertEqual(886, lv["spell_id"])
        self.assertEqual((10.5, 0, 4), triggered_start_of_turn(lv))
        self.assertIsNone(triggered_end_of_turn(lv))
        row = adapter._rows_for_spell_ids([886], 1)[0]
        self.assertEqual(0.0, row["damage"])
        self.assertEqual(10.5, row["triggered_start_of_turn"])
        self.assertEqual(4.0, row["duration"])

    def test_element_steal_te_level_still_ticks(self):
        # Pre-existing shipped witness: spell 1079 level 5861, effect 91 TE.
        # Tick crit-blends at cp5: 0.95*15.5 + 0.05*30.5 = 16.25.
        adapter = FightAdapter(Config())
        lv = adapter.levels[5861]
        _te = triggered_end_of_turn(lv)
        self.assertAlmostEqual(16.25, _te[0])
        self.assertEqual((3, 5), _te[1:])

    def test_heal_effects_aligned_to_solver_set(self):
        self.assertEqual({81, 108, 143}, HEAL_EFFECTS)
        # Shipped 143 level 2348: normal heal 50-50; its crit list carries a
        # heal 75 AND an earth TB damage line 11-20. The blend prices damage
        # only (heal stays the normal 50), so EV damage is 0.05*15.5=0.775
        # earth and the row's heal-if-no-damage rule zeroes the heal column.
        adapter = FightAdapter(Config())
        lv = adapter.levels[self.HEAL143_LEVEL]
        _exp = expected_damage(lv)
        self.assertAlmostEqual(0.775, _exp[0])
        self.assertEqual((1, 50.0), (_exp[1], _exp[2]))
        self.assertAlmostEqual(0.55, _exp[3])
        self.assertAlmostEqual(1.0, _exp[4])
        row = spell_row_from_level(lv)
        self.assertEqual(0.0, row["heal"])
        self.assertFalse(row["ally"])

    def test_best_element_1200_contributes_zero_damage(self):
        # Pinned exclusion (synthetic, labelled): 1200 is in no element map and
        # expected_damage ignores it -- no element is invented for it.
        self.assertNotIn(1200, EFFECT_ELEMENT)
        level = {"spell_id": 1, "effects": [
            {"effect_id": 1200, "dice_num": 15, "dice_side": 15, "value": 0,
             "duration": 0, "triggers": "I"}]}
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(level))

    def test_non_steal_non_heal_row_unchanged(self):
        # Spot-check scope: spell 202 level 1006 (Gobball Bite, effect 100
        # dice 18-23) has no 82/81/143 effect; the only move since the
        # pre-steal row is the crit EV-blend (cp5), nothing else.
        adapter = FightAdapter(Config())
        lv = adapter.levels[IMMEDIATE_LEVEL]
        self.assertEqual({"spell_id": 202, "ap": 4.0, "rmin": 1.0, "rmax": 1.0,
                          "damage": 0.95 * 20.5 + 0.05 * 27.5,
                          "dmg_min": 0.95 * 18.0 + 0.05 * 25.0,
                          "dmg_max": 0.95 * 23.0 + 0.05 * 30.0,
                          "heal": 0.0, "element": 0, "ally": False},
                         spell_row_from_level(lv))


class StealPricingTests(unittest.TestCase):
    """w48 steal pricing: AP/MP steal sign, 1207 best-element, touch pure-82.

    77/441 (MP) and 84/440 (AP) carry unsigned "Steals .." templates with
    bonusType 0, so the sign rule typed gains and both mechanic_columns
    paths priced the victim GAINS; NAMED_KIND settles them as losses (the
    prose path already did). 1207 "(best-element steal)" priced 0
    everywhere; `_steal_component` now prices it under the level row's
    dominant damage element (neutral 0 when the row carries none).
    Touch `slot` dropped pure-82 (in neither DAMAGE_KINDS nor
    ELEMENT_BY_EFFECT); it now prices like 91-95: hostile damage plus the
    steal (heal-back) component, never ally.
    """

    @staticmethod
    def _jl(eid, lo=2, hi=2, dur=0, trig="I"):
        return {"effect_id": eid, "dice_num": lo, "dice_side": hi,
                "value": 0, "duration": dur, "triggers": trig}

    @staticmethod
    def _raw(eid, lo=1, hi=1, dur=0):
        return {"effectId": eid, "diceNum": lo, "diceSide": hi,
                "value": 0, "duration": dur, "triggers": "I"}

    def test_ap_mp_steals_price_negative_in_both_paths(self):
        vocab = _mechanic_vocab()
        for eid, key in ((84, "ap_delta"), (440, "ap_delta"),
                         (77, "mp_delta"), (441, "mp_delta")):
            with self.subTest(effect_id=eid):
                got = mechanic_columns_jsonl({"effects": [self._jl(eid)]}, vocab)
                self.assertEqual(-2.0, got[key])
                # Vocabulary-miss path: explicit steal ids still drain.
                miss = mechanic_columns_jsonl(
                    {"effects": [self._jl(eid)]}, MechanicVocabulary({}))
                self.assertEqual(-2.0, miss[key])
                raw = mechanic_columns({"effects": [self._raw(eid)]}, vocab)
                self.assertEqual(-1.0, raw[key])          # NdS 1d1 EV 1
                raw_miss = mechanic_columns({"effects": [self._raw(eid)]})
                self.assertEqual(-1.0, raw_miss[key])

    def test_negative_ap_mp_twins_unchanged(self):
        vocab = _mechanic_vocab()
        for eid, key in ((101, "ap_delta"), (168, "ap_delta"),
                         (127, "mp_delta"), (169, "mp_delta")):
            with self.subTest(effect_id=eid):
                self.assertEqual(-2.0, mechanic_columns_jsonl(
                    {"effects": [self._jl(eid)]}, vocab)[key])
                self.assertEqual(-1.0, mechanic_columns(
                    {"effects": [self._raw(eid)]}, vocab)[key])

    def test_1207_prices_steal_on_dominant_sibling_element(self):
        # Fire sibling (99, 10-20) -> 1207 element is fire (2); strongest
        # 1207 tier 20-30 EV 25. No crit field -> no blend.
        level = {"effects": [self._jl(99, 10, 20), self._jl(1207, 20, 30)]}
        self.assertEqual((25.0, 2), _steal_component(level))
        row = _apply_family_columns({}, level, {})
        self.assertEqual(25.0, row["steal_damage"])
        self.assertEqual(2.0, row["steal_element"])

    def test_1207_pure_row_prices_at_neutral_fallback(self):
        # Spell 9591 shape: 1207 alone, no sibling element row -> amount
        # prices (strongest tier 26-30 EV 28 over the 13-17 row), elem 0.
        level = {"effects": [self._jl(1207, 26, 30), self._jl(1207, 13, 17)]}
        self.assertEqual((28.0, 0), _steal_component(level))

    def test_1207_shipped_pure_level_prices_steal(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        row = adapter._rows_for_spell_ids([9591], 1)[0]
        self.assertGreater(row["steal_damage"], 0.0)
        # Mech-off legacy gate: no steal keys at all.
        off = FightAdapter(Config(spells=1, enemies=0), mech_tables=False)
        self.assertNotIn("steal_damage", off._rows_for_spell_ids([9591], 1)[0])

    def test_pure_82_touch_slot_retained_hostile(self):
        from combat.encounter.touch_source import TouchData
        data = TouchData.__new__(TouchData)   # slot() is pure without vocab
        row = data.slot({"apCost": 3, "effects": [
            {"effectId": 82, "diceNum": 20, "diceSide": 20,
             "value": 0, "duration": 0, "triggers": "I"}]})
        self.assertIsNotNone(row)
        # NdS 20d20 EV 210: damage component like 91-95, heal-back priced
        # apart, and a pure steal is HOSTILE (never the ally/heal side).
        self.assertEqual(210.0, row["damage"])
        self.assertEqual(210.0, row["steal_damage"])
        self.assertEqual(0, row["steal_element"])
        self.assertEqual(0, row["element"])
        self.assertEqual(0.0, row["heal"])
        self.assertFalse(row["ally"])


GLYPH_TRAP_SPELL, GLYPH_TRAP_LEVEL = 303, 1511      # effect 400 only ("Bombombe")
GLYPH401_SPELL, GLYPH401_LEVEL = 2968, 19163        # effect 401 only ("Flaque")
GLYPH1091_SPELL, GLYPH1091_LEVEL = 13, 61           # effect 1091 x3 only
TELEPORT_SPELL, TELEPORT_LEVEL = 1016, 5546         # effect 4 only ("Raccourci")
SWAP_SPELL, SWAP_LEVEL = 1060, 5766                 # effect 8 only ("Forque")
PLAIN_ZERO_SPELL = 67   # picked level 331: effect 783 dice 0/0 only, 0 dmg/heal
# (was spell 42 / level 206, effects 752/138: 138 is a BUFF_EFFECT_IDS power
# grant -- buff_power 200.0 via mechanics.buff_columns_for_effects, condition
# retention via _CONDITION_IDS incl. BUFF_EFFECT_IDS (live_adapter.py:1245-
# 1247; commit 15c092b "buff ids compete for retention"), and the pure-buff
# ally flip in _apply_buff_columns (:1521-1525). Spell 42 is a priced buff
# spell now, not a plain zero -- before: cond False, buff_power 0 (absent),
# ally False; after: cond True, buff_power 200.0, ally True on-mode.)


class PositionalConditionRetentionTests(unittest.TestCase):
    """Glyph/teleport/swap-only shipped levels are condition-retained.

    Every witness level's only mechanic kind is the positional one in question
    (vocabulary kinds from `class_Effects`), so pre-wave `_spell_conditions`
    was False and a zero-damage positional spell lost every kit tiebreak to a
    plain zero-damage spell. Retention here is ranking only: the row keeps
    zero damage/heal and no new table (scalar-dist env cannot express a
    position or a zone), exactly the pre-physics summon pattern.
    """

    # (spell, level, effect ids, kind, shipped duration)
    WITNESSES = (
        (GLYPH_TRAP_SPELL, GLYPH_TRAP_LEVEL, [400], "glyph", 0.0),
        (GLYPH401_SPELL, GLYPH401_LEVEL, [401], "glyph", 3.0),
        (GLYPH1091_SPELL, GLYPH1091_LEVEL, [1091, 1091, 1091], "glyph", 1.0),
        (TELEPORT_SPELL, TELEPORT_LEVEL, [4], "teleport", 0.0),
        (SWAP_SPELL, SWAP_LEVEL, [8], "swap", 0.0),
    )
    # Pre-wave condition rule, re-derived here so the no-positional regression
    # below compares against the old behaviour rather than the code under test.
    OLD_CONDITION_KINDS = {"kill", "push", "pull", "summon", "ap_gain",
                           "ap_loss", "mp_gain", "mp_loss"}
    OLD_CONDITION_IDS = {141, 5, 1041, 6, 1042, 181, 1011}

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())
        cls.vocab = _mechanic_vocab()

    def _old_conditions(self, lv):
        ids = {int(e.get("effect_id") or -1) for e in (lv.get("effects") or [])}
        if ids & self.OLD_CONDITION_IDS:
            return True
        return any(self.vocab.kind.get(eid) in self.OLD_CONDITION_KINDS
                   for eid in ids)

    def _old_rows(self, spell_ids, ref_level=1):
        # Pre-wave CONDITION rule (below), w52 client stored-order pick:
        # this baseline isolates the condition change, not the pick.
        picked = []
        for sid in spell_ids:
            lv = client_level_for(self.adapter, sid, ref_level)
            if lv is None:
                continue
            row = spell_row_from_level(lv)
            mech = mechanic_columns_jsonl(lv, self.vocab)
            row.update({"kill": mech["kill"], "push": mech["push"],
                        "ap_delta": mech["ap_delta"], "mp_delta": mech["mp_delta"],
                        "kill_creatures": mech["kill_creatures"],
                        "kill_enemy": mech["kill_enemy"],
                        "kill_summoner": mech["kill_summoner"],
                        "duration": mech["duration"]})
            picked.append((row, self._old_conditions(lv)))
        picked.sort(key=lambda rc: (-rc[0]["damage"], -rc[0]["heal"], -rc[1]))
        return [r for r, _cond in picked]

    def test_real_positional_only_levels_are_condition_retained(self):
        for sid, level_id, effect_ids, kind, duration in self.WITNESSES:
            with self.subTest(spell_id=sid, kind=kind):
                lv = self.adapter.levels[level_id]
                self.assertEqual(sid, lv["spell_id"])
                self.assertEqual(effect_ids,
                                 [e["effect_id"] for e in lv["effects"]])
                self.assertEqual({kind},
                                 {self.vocab.kind.get(e) for e in effect_ids})
                self.assertTrue(_spell_conditions(lv, self.vocab))
                self.assertTrue(_spell_conditions(lv))
                self.assertFalse(self._old_conditions(lv))
                rows = self.adapter._rows_for_spell_ids([sid], 1)
                self.assertEqual(1, len(rows))
                row = rows[0]
                self.assertEqual(sid, row["spell_id"])
                self.assertEqual((0.0, 0.0), (row["damage"], row["heal"]))
                self.assertEqual((0.0, 0.0, 0.0, 0.0),
                                 (row["kill"], row["push"],
                                  row["ap_delta"], row["mp_delta"]))
                self.assertEqual(duration, row["duration"])

    def test_positional_spell_wins_the_zero_damage_tiebreak(self):
        # Plain opponent: shipped spell 67 (level 331, effect 783 dice 0/0)
        # -- zero damage/heal and no condition under either rule. (Spell 42
        # retired as this witness when 138 became a priced buff grant; see
        # PLAIN_ZERO_SPELL note above.)
        plain_lv = level_for(self.adapter, PLAIN_ZERO_SPELL, 1)
        self.assertEqual([783], [e["effect_id"] for e in plain_lv["effects"]])
        self.assertFalse(_spell_conditions(plain_lv, self.vocab))
        plain_row = self.adapter._rows_for_spell_ids([PLAIN_ZERO_SPELL], 1)[0]
        self.assertEqual((0.0, 0.0), (plain_row["damage"], plain_row["heal"]))
        for sid, _level, _effects, kind, _dur in self.WITNESSES:
            with self.subTest(spell_id=sid, kind=kind):
                rows = self.adapter._rows_for_spell_ids(
                    [PLAIN_ZERO_SPELL, sid], 1)
                self.assertEqual([sid, PLAIN_ZERO_SPELL],
                                 [r["spell_id"] for r in rows])

    def test_carry_is_not_a_live_condition_kind(self):
        # Carry (50) types as "other" in the shipped vocabulary and has no
        # mechanics.KINDS entry by design (a new kind would widen features),
        # so it is never a condition KIND -- but since w49-telezones its
        # live retention is by effect id (`TELEZONE_EFFECT_IDS` in
        # `_CONDITION_IDS`, the shield/range shape), exactly like
        # touch_source's own id map. The label stays honest: kind `other`,
        # pricing in the physics-only `carry` column.
        self.assertEqual("other", self.vocab.kind.get(50))
        self.assertNotIn("carry", KINDS)
        self.assertNotIn("carry", _CONDITION_KINDS)
        # Synthetic (labelled): a carry-only level IS a live condition
        # now, retained by id with no damage/heal line.
        level = {"effects": [{"effect_id": 50, "dice_num": 0, "dice_side": 0,
                              "value": 0, "duration": 0}]}
        self.assertTrue(_spell_conditions(level, self.vocab))

    def test_mech_tables_rows_unchanged_apart_from_tick_and_state_keys(self):
        # Documented ordering effect, nothing else: per-spell row values are
        # identical on/off (minus the mech-only tick/state keys), and on/off
        # order the positional kit identically -- condition ranking is not
        # gated on mech_tables, so both modes retain the same way.
        on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        spell_ids = [w[0] for w in self.WITNESSES] + [PLAIN_ZERO_SPELL]
        on_rows = on._rows_for_spell_ids(spell_ids, 1)
        off_rows = off._rows_for_spell_ids(spell_ids, 1)
        self.assertEqual([r["spell_id"] for r in off_rows],
                         [r["spell_id"] for r in on_rows])
        # w42-testdicts: extra also lists the always-present mech-gated keys
        # added since -- triggered_*_heal (_apply_triggered_split
        # live_adapter.py:1136-1137), buff_* (_apply_buff_columns
        # :1514-1520), family/steal (_apply_family_columns :1453-1465) and
        # self_* (_apply_self_columns :747-750). All zero for every witness
        # here and for plain spell 67 (probed at staging 74f4925: on/off
        # shared-key values identical, ally included).
        # w49-indirect adds eroded_*/splash_pct the same way (mech-gated
        # _apply_eroded/_splash_columns; zero on every witness here).
        # buff_duration joined the same sets/dicts here: verified
        # failing on untouched base d5f1ac2 without it (pre-existing
        # pin debt from the buff_duration wave, fixed in passing).
        extra = {"triggered_start_of_turn", "triggered_end_of_turn",
                 "triggered_start_of_turn_heal", "triggered_end_of_turn_heal",
                 "state_add_id", "state_add_duration", "state_remove_id",
                 "shield_points", "erosion_pct", "erosion_duration", "invis_duration",
                 "eroded_pct", "eroded_elem", "splash_pct",
                 "parry_ap", "parry_mp", "parry_duration",
                 "parry_trigger_mask",
                 "buff_ap", "buff_mp", "buff_power", "buff_range",
                 "buff_resist", "buff_shield", "buff_duration",
                 "punishment_cap", "punishment_duration", "charge_basic",
                 "charge_spell", "charge_duration",
                 "duration_cut", "dispel_spell", "dispel_all",
                 "roll_clamp", "roll_clamp_duration",
                 "immunity_spell", "immunity_duration",
                 "cooldown_mod_spell", "cooldown_mod", "cooldown_set",
                 "steal_damage", "steal_element",
                 "best_damage", "heal_elem", "heal_pct", "heal_bonus",
                 "range_delta", "range_spell_delta", "range_spell",
                 "range_steal", "range_lock", "range_lock_spell",
                 "range_can_boost",
                 "teleport_kind", "teleport_ref", "swap", "carry",
                 "throw", "zone_kind", "zone_radius", "zone_shape",
                 "zone_damage",
                 "zone_spell", "zone_endturn", "zone_duration",
                 "zone_elem", "bomb_count", "aura",
                 "aura_kind", "aura_radius", "aura_delta",
                 "aura_elem", "aura_spell", "aura_duration",
                 "aura_stride", "aura_blocks", "aura_ring_dmg",
                 "aura_ring_heal",
                 "test_los", "cast_in_line", "cast_in_diagonal",
                 "self_damage", "self_damage_elem", "self_heal",
                 "state_add_self_id", "state_add_self_duration",
                 "state_remove_self_id",
                 "summon_bodies", "summon_hp", "summon_damage",
                 "damage_elem", "triggered_start_of_turn_elem",
                 "triggered_end_of_turn_elem",
                 "max_cast_turn", "max_cast_target", "max_cast_fight",
                 "initial_cooldown", "global_cooldown", "min_cast_interval",
                 "buff_duration",
                 "mult_dealt", "mult_received", "mult_dealt_duration",
                 "mult_received_duration"}
        for on_row, off_row in zip(on_rows, off_rows):
            self.assertEqual(off_row,
                             {k: v for k, v in on_row.items() if k not in extra})

    def test_boss_kits_without_positional_spells_match_old_conditions_client_pick(self):
        # Spot-check two boss kits with no positional effect in any picked
        # level (graph spell lists): monster 230 "LeChouque" and monster 252
        # "Smiths' Chest". Their off-rows must equal the pre-wave-condition
        # rebuild at the w52 client pick (230 reprices: 323 idx4 level
        # 1615 dmg 23, 222 idx4 level 1110 dmg 41.625, 241 idx4 level
        # 1205 heal 200.5 -- all stored idx0->idx4, mins all 0).
        positional = {400, 401, 1091, 4, 8, 50}
        for monster_id in (230, 252):
            with self.subTest(monster_id=monster_id):
                kit = self.adapter.monsters[monster_id]["spell_ids"]
                self.assertTrue(self.adapter.monsters[monster_id]["is_boss"])
                for sid in kit:
                    lv = client_level_for(self.adapter, sid, 1)
                    self.assertFalse(
                        positional & {e["effect_id"] for e in lv["effects"]})
                off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
                self.assertEqual(self._old_rows(kit, 1),
                                 off._rows_for_spell_ids(kit, 1))
                on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
                self.assertEqual([r["spell_id"] for r in off._rows_for_spell_ids(kit, 1)],
                                 [r["spell_id"] for r in on._rows_for_spell_ids(kit, 1)])


SUMMON_TABLES = ("spell_summon_bodies", "spell_summon_hp", "spell_summon_damage")


class SummonEmissionTests(unittest.TestCase):
    """Live summon pricing under `mech_tables=True` (w9): the graph mirror of
    `touch_source.summon_line`, which `build_dataset` already emitted for the
    Touch corpus while `live_adapter` emitted nothing -- so live fights never
    summoned. Expected values below are recomputed in-test from the graph
    grades/spell levels (nearest grade by absolute level distance, first-min
    tie-break; kit damage via the pre-existing `expected_damage`), never by
    calling the pricing helper under test.

    Shipped witnesses: Royal Blue Jelly (monster 58) spell 218 "Summoning of
    Blue Jelly" level 1086 summons species 55; Summoning Branch (monster 258)
    spell 318 "Call of the Forest" level 1586 carries five species rows;
    spell 41 "Living Bag" level 201 summons species 237, whose kit is the
    sentinel id 4294967297 (HP, no attack); spell 2796 level 18253 carries
    effect 1008 (shipped text "Summons #1", as 181/1011).
    """

    def _expected_summon(self, adapter, level_row, summoner_level):
        ids = [int(e["dice_num"]) for e in (level_row["effects"] or [])
               if e["effect_id"] in (181, 1011, 1008)
               and int(e["dice_num"] or 0) > 0 and int(e["dice_num"]) in adapter.monsters]
        if not ids:
            return (0.0, 0.0, 0.0)
        grades = adapter.monsters[ids[0]]["grades"]
        nearest = min(grades, key=lambda g: abs(g["level"] - summoner_level))
        damage = 0.0
        for sid in adapter.monsters[ids[0]]["spell_ids"]:
            # w52: kit damage prices at the client stored-order pick,
            # the same walk `_summon_line` prices through.
            lv = client_level_for(adapter, sid, nearest["level"])
            if lv is not None:
                damage = max(damage, expected_damage(lv)[0])
        return (float(len(ids)), float(nearest["life_points"]), float(damage))

    def _jelly_build(self, mech_tables):
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=mech_tables)
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0},
                    {"id": 2, "is_me": False, "name": "Royal Blue Jelly",
                     "hp": 1400, "ap": 10, "mp": 5, "cell": 1}]
        _spec, tables, slots, grades = adapter.build(
            fighters, [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL}],
            pins={0: [202], 1: [218]})
        self.assertEqual([218], slots[1][:1])
        return adapter, tables, grades

    def test_shipped_jelly_spell_218_prices_from_graph_grades(self):
        adapter, tables, grades = self._jelly_build(True)
        # Summoner grade: hp 1400 is monster 58 grade 1 (level 60).
        self.assertEqual(60, grades["Royal Blue Jelly"]["level"])
        # w52 client pick at grade level 60: stored idx4 level 1090
        # (mins all 0), not idx0 level 1086 -- same summon species 55.
        lv = client_level_for(adapter, 218, 60)
        self.assertEqual(1090, lv["level_id"])
        self.assertEqual([(181, 55, 5)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in lv["effects"]])
        # Species 55 grades are levels 46/50/54/58/62: nearest to 60 ties
        # 58 and 62, first-minimum wins (grade 4, 730 HP). Kit spells at
        # the client pick for ref 58: 321 idx4 level 1605 (dice 16-24 ->
        # 20) and 664 idx4 level 2872 (dice 20-24 -> 22, crit 25 cp5 ->
        # 0.95*22+0.05*25 = 22.15): max plain damage 22.15.
        want = self._expected_summon(adapter, lv, 60)
        self.assertEqual((1.0, 730.0), want[:2])
        self.assertAlmostEqual(22.15, want[2])
        got = tuple(float(tables[k][0, 1, 0]) for k in SUMMON_TABLES)
        self.assertEqual(want[:2], got[:2])
        self.assertAlmostEqual(want[2], got[2], places=4)  # float32 table
        # The player's plain damage spell summons nothing but the columns exist.
        for key in SUMMON_TABLES:
            self.assertEqual((1, 2, 4), tables[key].shape)
            self.assertEqual(0.0, float(tables[key][0, 0, 0]), key)

    def test_multi_species_spell_318_counts_five_bodies_priced_as_first_species(self):
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        # w52 client pick at ref 136: stored idx5 level 22104 (mins all
        # 0), not idx0 level 1586 -- same five summon species rows.
        lv = client_level_for(adapter, 318, 136)
        self.assertEqual(22104, lv["level_id"])
        self.assertEqual([992, 991, 254, 917, 259],
                         [e["dice_num"] for e in lv["effects"]
                          if e["effect_id"] == 181])
        # Homogenisation residual (inherited from touch_source): all five
        # bodies price as species[0]=992 -- nearest grade to summoner level
        # 136 is level 137 (3600 HP); its kit at the client pick for ref
        # 137: spell 5098 idx1 level 24410 dice 37-43 -> 40, crit 43-49
        # cp5 -> 0.95*40+0.05*46 = 40.3 (584 idx4: 20; 206 idx4: 17.675).
        want = self._expected_summon(adapter, lv, 136)
        self.assertEqual((5.0, 3600.0), want[:2])
        self.assertAlmostEqual(40.3, want[2])
        row = adapter._rows_for_spell_ids([318], 136)[0]
        self.assertEqual((want[0], want[1], want[2]),
                         (row["summon_bodies"], row["summon_hp"],
                          row["summon_damage"]))

    def test_species_with_no_kit_damage_keeps_its_hp(self):
        # Spell 41 level 201 summons species 237 "Living Bag": grades levels
        # 1..6, and its only spell id is the sentinel 4294967297, which has
        # no level in the graph -- damage 0, HP still priced.
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        self.assertEqual([4294967297], adapter.monsters[237]["spell_ids"])
        lv = level_for(adapter, 41, 1)
        self.assertEqual(201, lv["level_id"])
        want = self._expected_summon(adapter, lv, 1)
        self.assertEqual((1.0, 79.0, 0.0), want)
        row = adapter._rows_for_spell_ids([41], 1)[0]
        self.assertEqual(want, (row["summon_bodies"], row["summon_hp"],
                                row["summon_damage"]))

    def _player_tables(self, spell_id, level_id, actor_level=None):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[level_id]
        self.assertEqual(spell_id, lv["spell_id"])
        fighter = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                   "ap": 6, "mp": 3, "cell": 0}
        if actor_level is not None:
            fighter["level"] = actor_level
        sp = {"id": spell_id, "spell_level_id": level_id,
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        _spec, tables, slots, _g = adapter.build(
            [fighter], [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return adapter, tables, lv

    def test_player_path_real_summon_spell_41_uses_actor_level(self):
        # Real player spell (spell 41, levels 201-205). NO real caller
        # supplies a fighter `level` (capture/live fighters lack it), so the
        # picked level's `min_player_level` is the source: level 205 has
        # min 51. Independently recomputed from the graph grades: species
        # 237's nearest grade to 51 is level 6 (220 HP).
        adapter, tables, lv = self._player_tables(41, 205)
        self.assertEqual(51, lv["min_player_level"])
        nearest = min(adapter.monsters[237]["grades"],
                      key=lambda g: abs(g["level"] - 51))
        self.assertEqual((6, 220), (nearest["level"], nearest["life_points"]))
        self.assertEqual(self._expected_summon(adapter, lv, 51),
                         tuple(float(tables[k][0, 0, 0]) for k in SUMMON_TABLES))
        self.assertEqual((1.0, 220.0, 0.0),
                         tuple(float(tables[k][0, 0, 0]) for k in SUMMON_TABLES))
        # An explicit actor level still wins over min_player_level: level 1
        # on the same picked row prices at species 237's grade level 1.
        _ad, tables, _lv = self._player_tables(41, 205, actor_level=1)
        self.assertEqual((79.0,), (float(tables["spell_summon_hp"][0, 0, 0]),))
        # Level 201 (min 1) with no actor level prices at grade level 1.
        adapter, tables, lv = self._player_tables(41, 201)
        self.assertEqual((79.0,), (float(tables["spell_summon_hp"][0, 0, 0]),))
        self.assertEqual(self._expected_summon(adapter, lv, 1)[1],
                         float(tables["spell_summon_hp"][0, 0, 0]))

    def test_effect_1008_emits_as_summon(self):
        # Spell 2796 level 18253: effect 1008 diceNum 3113 (species in graph).
        _ad, tables, lv = self._player_tables(2796, 18253, actor_level=1)
        self.assertIn((1008, 3113), [(e["effect_id"], e["dice_num"])
                                     for e in lv["effects"]])
        self.assertTrue(_spell_conditions(lv))
        want = self._expected_summon(_ad, lv, 1)
        self.assertEqual((1.0, 1.0), want[:2])   # species 3113 grade 1: 1 HP
        self.assertEqual(want, tuple(float(tables[k][0, 0, 0])
                                     for k in SUMMON_TABLES))

    def test_mech_tables_false_has_no_summon_keys_and_unchanged_ranking(self):
        _ad_on, on, _g = self._jelly_build(True)
        _ad_off, off, _g = self._jelly_build(False)
        for key in SUMMON_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)
        on_adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        off_adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        for kit, ref in (([218, 217, 664], 60), ([318, 261], 136), ([41], 1)):
            with self.subTest(kit=kit):
                on_rows = on_adapter._rows_for_spell_ids(kit, ref)
                off_rows = off_adapter._rows_for_spell_ids(kit, ref)
                # Summon value never enters _rank_damage: order identical,
                # and off rows are the on rows minus the mech-only keys.
                self.assertEqual([r["spell_id"] for r in off_rows],
                                 [r["spell_id"] for r in on_rows])
                # w42-testdicts: extra also lists the always-present
                # mech-gated keys added since -- triggered_*_heal
                # (_apply_triggered_split live_adapter.py:1136-1137),
                # buff_* (_apply_buff_columns :1514-1520), family/steal
                # (_apply_family_columns :1453-1465), self_*
                # (_apply_self_columns :747-750). Kit orders above are
                # unchanged (probed: on == off for all three kits).
                extra = {"triggered_start_of_turn", "triggered_end_of_turn",
                         "triggered_start_of_turn_heal",
                         "triggered_end_of_turn_heal",
                         "state_add_id", "state_add_duration", "state_remove_id",
                         "shield_points", "erosion_pct", "erosion_duration", "invis_duration",
                 "eroded_pct", "eroded_elem", "splash_pct",
                 "parry_ap", "parry_mp", "parry_duration",
                 "parry_trigger_mask",
                         "buff_ap", "buff_mp", "buff_power", "buff_range",
                         "buff_resist", "buff_shield", "buff_duration",
                         "punishment_cap", "punishment_duration",
                         "charge_basic", "charge_spell", "charge_duration",
                         "duration_cut", "dispel_spell", "dispel_all",
                         "roll_clamp", "roll_clamp_duration",
                         "immunity_spell", "immunity_duration",
                         "cooldown_mod_spell", "cooldown_mod", "cooldown_set",
                         "steal_damage", "steal_element",
                         "best_damage", "heal_elem", "heal_pct", "heal_bonus",
                 "range_delta", "range_spell_delta", "range_spell",
                 "range_steal", "range_lock", "range_lock_spell",
                 "range_can_boost",
                 "teleport_kind", "teleport_ref", "swap", "carry",
                 "throw", "zone_kind", "zone_radius", "zone_shape",
                 "zone_damage",
                 "zone_spell", "zone_endturn", "zone_duration",
                 "zone_elem", "bomb_count", "aura",
                 "aura_kind", "aura_radius", "aura_delta",
                 "aura_elem", "aura_spell", "aura_duration",
                 "aura_stride", "aura_blocks", "aura_ring_dmg",
                 "aura_ring_heal",
                 "test_los", "cast_in_line", "cast_in_diagonal",
                         "self_damage", "self_damage_elem", "self_heal",
                         "state_add_self_id", "state_add_self_duration",
                         "state_remove_self_id",
                         "summon_bodies", "summon_hp", "summon_damage",
                         "damage_elem", "triggered_start_of_turn_elem",
                         "triggered_end_of_turn_elem",
                         "max_cast_turn", "max_cast_target", "max_cast_fight",
                         "initial_cooldown", "global_cooldown",
                         "min_cast_interval",
                         "buff_duration",
                         "mult_dealt", "mult_received",
                         "mult_dealt_duration", "mult_received_duration"}
                for on_row, off_row in zip(on_rows, off_rows):
                    stripped = {k: v for k, v in on_row.items()
                                if k not in extra}
                    if stripped.get("ally") != off_row.get("ally"):
                        # Spell 261 is a pure buff row (buff_ap 1.0):
                        # _apply_buff_columns (live_adapter.py:1521-1525,
                        # commit 15c092b) flips ally False->True on-mode for
                        # a buff row with damage == heal == 0. Assert the
                        # flip is exactly that case, then compare the rest.
                        self.assertTrue(
                            any(float(on_row.get(k, 0.0) or 0.0) > 0 for k in
                                ("buff_ap", "buff_mp", "buff_power",
                                 "buff_range", "buff_shield"))
                            or any(v > 0 for v in
                                   on_row.get("buff_resist") or []),
                            on_row["spell_id"])
                        self.assertEqual((0.0, 0.0),
                                         (on_row["damage"], on_row["heal"]))
                        stripped["ally"] = off_row["ally"]
                    self.assertEqual(off_row, stripped)
                    self.assertNotIn("summon_bodies", off_row)

    def test_summon_pricing_does_not_recurse_into_the_species_kit(self):
        # Synthetic (labelled): species A summons-capable kit summons B,
        # whose kit summons A. Pricing A's summons via plain rows only must
        # terminate (a recursive implementation loops on this cycle) and
        # price B's body from B's plain kit damage (5), not B's summons.
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)

        def eff(eid, lo, hi):
            return {"effect_id": eid, "dice_num": lo, "dice_side": hi,
                    "value": 0, "duration": 0, "triggers": "I"}

        def level(level_id, spell_id, effects):
            adapter.levels[level_id] = {
                "level_id": level_id, "spell_id": spell_id,
                "min_player_level": 0, "ap_cost": 3, "min_range": 1,
                "range": 4, "effects": effects}

        A, B = 990001, 990002
        adapter.monsters[A] = {"grades": [{"grade": 1, "level": 10,
                                           "life_points": 111}],
                               "spell_ids": [990101, 990102]}
        adapter.monsters[B] = {"grades": [{"grade": 1, "level": 12,
                                           "life_points": 222}],
                               "spell_ids": [990103, 990104]}
        level(990201, 990100, [eff(181, A, 1)])          # caller: summons A
        level(990202, 990101, [eff(100, 8, 12)])         # A damage: 10
        level(990203, 990102, [eff(181, B, 1)])          # A summons B
        level(990204, 990103, [eff(181, A, 1)])          # B summons A
        level(990205, 990104, [eff(100, 4, 6)])          # B damage: 5
        row = adapter._rows_for_spell_ids([990100], 10)[0]
        self.assertEqual((1.0, 111.0, 10.0),
                         (row["summon_bodies"], row["summon_hp"],
                          row["summon_damage"]))
        row_b = adapter._rows_for_spell_ids([990102], 10)[0]
        self.assertEqual((1.0, 222.0, 5.0),
                         (row_b["summon_bodies"], row_b["summon_hp"],
                          row_b["summon_damage"]))


class CritBlendTests(unittest.TestCase):
    """Crit EV-blend at row-build (scout formula, script.js:4371):
    `p = 0 if cp == 0 else clamp(cp + critical_hit_bonus, 1, 100)/100`,
    crit component = crit dice EV + damage_critical bonus, blended
    element-wise BEFORE the dominant pick. Monsters ship no crit grade
    fields (bonus 0); the player bonus rides the fighter dict when present.
    """

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def _normal_only(self, lv):
        return expected_damage({**lv, "crit_probability": 0,
                                "critical_effects": []})

    def test_shipped_witness_1006_independent_recomputation(self):
        # Spell 202 level 1006: normal 18-23, crit 25-30, cp5 (read off the
        # shipped row, recomputed here from raw dice -- not via the blend).
        lv = self.adapter.levels[IMMEDIATE_LEVEL]
        self.assertEqual((100, 18, 23), (lv["effects"][0]["effect_id"],
                                         lv["effects"][0]["dice_num"],
                                         lv["effects"][0]["dice_side"]))
        self.assertEqual((100, 25, 30), (lv["critical_effects"][0]["effect_id"],
                                         lv["critical_effects"][0]["dice_num"],
                                         lv["critical_effects"][0]["dice_side"]))
        self.assertEqual(5, lv["crit_probability"])
        p = 5 / 100.0
        want_dmg = (1 - p) * ((18 + 23) / 2.0) + p * ((25 + 30) / 2.0)
        want_min = (1 - p) * 18.0 + p * 25.0
        want_max = (1 - p) * 23.0 + p * 30.0
        got = expected_damage(lv)
        self.assertAlmostEqual(want_dmg, got[0])
        self.assertEqual(0, got[1])
        self.assertAlmostEqual(want_min, got[3])
        self.assertAlmostEqual(want_max, got[4])

    def test_cp0_pure_i_is_bit_identical(self):
        # Spell 207 level 1031: pure-I cp0 single effect 100 dice 2-10.
        lv = self.adapter.levels[1031]
        self.assertEqual(207, lv["spell_id"])
        self.assertEqual(0, lv.get("crit_probability") or 0)
        self.assertEqual((6.0, 0, 0.0, 2.0, 10.0), expected_damage(lv))
        self.assertEqual(expected_damage(lv), self._normal_only(lv))

    def test_crit_equals_normal_is_bit_identical(self):
        # Spell 230 level 1146: cp35 but crit dice identical to normal.
        lv = self.adapter.levels[1146]
        self.assertEqual(230, lv["spell_id"])
        self.assertEqual((6.0, 2, 0.0, 3.0, 9.0), expected_damage(lv))
        self.assertEqual(expected_damage(lv), self._normal_only(lv))

    def test_cp_positive_empty_crit_list_treated_as_normal(self):
        # Level 42055 (spell 12145, cp50, empty crit list): missing list
        # means no blend, exactly the normal price.
        lv = self.adapter.levels[42055]
        self.assertEqual(50, lv["crit_probability"])
        self.assertFalse(lv.get("critical_effects"))
        self.assertEqual(self._normal_only(lv), expected_damage(lv))
        self.assertGreater(expected_damage(lv)[0], 0.0)

    def test_cp0_with_crit_present_no_blend(self):
        # Level 40717 (spell 11061, cp0, crit present 31-40 vs normal
        # 21-30): p == 0 by the client rule, crit list ignored.
        lv = self.adapter.levels[40717]
        self.assertEqual(0, lv.get("crit_probability") or 0)
        self.assertTrue(lv.get("critical_effects"))
        self.assertEqual((25.5, 1, 0.0, 21.0, 30.0), expected_damage(lv))

    def test_cp100_prices_crit_only(self):
        # Level 21546 (spell 4004, cp100, no normal damage effects):
        # p == 1, so the price is the crit line alone (water 101-120).
        lv = self.adapter.levels[21546]
        self.assertEqual(100, lv["crit_probability"])
        self.assertEqual(1.0, _crit_probability(lv))
        self.assertEqual((110.5, 3, 0.0, 101.0, 120.0), expected_damage(lv))

    def test_crit_failure_probability_is_zero_everywhere(self):
        self.assertEqual(0, max((lv.get("crit_failure_probability") or 0)
                                 for lv in self.adapter.levels.values()))

    def test_actor_bonus_formula_synthetic_labelled(self):
        # Synthetic levels (labelled): no shipped monster carries these
        # bonuses; the seam is exercised directly through caster_ctx.
        def lvl(cp):
            return {"effects": [{"effect_id": 100, "dice_num": 20,
                                 "dice_side": 20, "value": 0}],
                    "critical_effects": [{"effect_id": 100, "dice_num": 30,
                                          "dice_side": 30, "value": 0}],
                    "crit_probability": cp}
        # cp5 + critical_hit 10 -> p = 0.15: 0.85*20 + 0.15*30 = 21.5.
        self.assertEqual(0.15, _crit_probability(lvl(5), {"critical_hit": 10}))
        self.assertAlmostEqual(21.5, expected_damage(lvl(5), {"critical_hit": 10})[0])
        # damage_critical +4 shifts only the crit component: 0.95*20+0.05*34.
        self.assertAlmostEqual(20.7, expected_damage(lvl(5), {"damage_critical": 4})[0])
        # cp0 stays 0 even with a bonus (client `e == 0 ? 0 : ...`).
        self.assertEqual(0.0, _crit_probability(lvl(0), {"critical_hit": 10}))
        self.assertEqual(20.0, expected_damage(lvl(0), {"critical_hit": 10})[0])
        # Clamp at 100: cp95 + 10 -> p = 1.0, never 1.05.
        self.assertEqual(1.0, _crit_probability(lvl(95), {"critical_hit": 10}))
        self.assertEqual(30.0, expected_damage(lvl(95), {"critical_hit": 10})[0])
        # Clamp at 1 from below for cp>0.
        self.assertEqual(0.01, _crit_probability(lvl(5), {"critical_hit": -10}))

    def test_regime_crit_aliases_price_crit(self):
        # w49-livefixes: DEFAULT_REGIME (build_dataset) spells the crit
        # stats crit_chance/crit_damage; crit_damage was already a
        # _CRIT_DMG_KEYS alias, crit_chance joins _CRIT_HIT_KEYS (last,
        # so existing spellings keep precedence -- additive only).
        def lvl(cp):
            return {"effects": [{"effect_id": 100, "dice_num": 20,
                                 "dice_side": 20, "value": 0}],
                    "critical_effects": [{"effect_id": 100, "dice_num": 30,
                                          "dice_side": 30, "value": 0}],
                    "crit_probability": cp}
        actor = {"crit_chance": 50, "crit_damage": 100}
        # w51-bestelem: _crit_ctx_from_actor also carries the flat
        # healBonus (`heals` key, 0.0 when the actor has none) for
        # _heal_routing_component under mech gating.
        self.assertEqual({"critical_hit": 50.0, "damage_critical": 100.0,
                          "heals": 0.0},
                         _crit_ctx_from_actor(actor))
        self.assertEqual(0.55, _crit_probability(lvl(5), actor))
        self.assertGreater(_crit_probability(lvl(5), actor), 0.0)
        # 0.45*20 + 0.55*(30+100) = 80.5.
        self.assertAlmostEqual(80.5, expected_damage(lvl(5), actor)[0])
        # Existing spellings unchanged and keep precedence over the alias.
        self.assertEqual(0.15, _crit_probability(
            lvl(5), {"critical_hit": 10, "crit_chance": 50}))
        self.assertAlmostEqual(20.7, expected_damage(
            lvl(5), {"damage_critical": 4})[0])

    def test_player_fighter_bonus_threads_through_build(self):
        # Synthetic labelled fighter stats (captures sample 0 / absent):
        # critical_hit 10 + damage_critical 4 on 202/1006 (cp5) prices
        # p=0.15 over crit component 27.5+4=31.5: 0.85*20.5+0.15*31.5=22.15.
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=False)
        fighter = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                   "ap": 6, "mp": 3, "cell": 0,
                   "critical_hit": 10, "damage_critical": 4}
        sp = {"id": 202, "spell_level_id": IMMEDIATE_LEVEL}
        _spec, tables, _slots, _g = adapter.build([fighter], [sp],
                                                  pins={0: [202]})
        self.assertAlmostEqual(22.15, float(tables["spell_damage"][0, 0, 0]),
                               places=4)
        # Nested my_stats spelling reads the same seam.
        fighter2 = {k: v for k, v in fighter.items()
                    if k not in ("critical_hit", "damage_critical")}
        fighter2["my_stats"] = {"critical_hit": 10, "damage_critical": 4}
        _s2, tables2, _s, _g2 = adapter.build([fighter2], [sp], pins={0: [202]})
        self.assertAlmostEqual(22.15, float(tables2["spell_damage"][0, 0, 0]),
                               places=4)

    def test_enemy_grades_carry_no_crit_bonus(self):
        # No shipped monster grade has critical_hit/damage_critical fields,
        # so enemy crit ctx is exactly zero (cp-only pricing for enemies).
        for mon in self.adapter.monsters.values():
            for grade in mon.get("grades") or []:
                self.assertNotIn("critical_hit", grade)
                self.assertNotIn("damage_critical", grade)
        grade = self.adapter.monsters[58]["grades"][0]
        self.assertEqual({"critical_hit": 0.0, "damage_critical": 0.0,
                          "heals": 0.0},
                         _crit_ctx_from_grade(grade))

    def test_elementwise_blend_before_dominant_pick(self):
        # Synthetic (labelled): normal earth 20 / fire 19, crit earth 10 /
        # fire 30 at cp50. Element-wise: earth 15, fire 24.5 -> fire wins.
        # (Dominant-first would blend earth's 20 with crit earth's 10 only.)
        lv = {"effects": [{"effect_id": 97, "dice_num": 20, "dice_side": 20,
                           "value": 0},
                          {"effect_id": 99, "dice_num": 19, "dice_side": 19,
                           "value": 0}],
              "critical_effects": [{"effect_id": 97, "dice_num": 10,
                                    "dice_side": 10, "value": 0},
                                   {"effect_id": 99, "dice_num": 30,
                                    "dice_side": 30, "value": 0}],
              "crit_probability": 50}
        self.assertEqual((24.5, 2), expected_damage(lv)[:2])

    def test_partition_and_lumped_parity_live_vs_mechanics(self):
        # Cross-path parity on shipped crit witnesses, mixed I+TB (2343)
        # and I+TE (5536) included: mechanics port == live pricing exactly.
        for level_id in (1006, 326, 1406, 20653, 2343, 5536):
            with self.subTest(level_id=level_id):
                lv = self.adapter.levels[level_id]
                self.assertEqual(_partition_damage(lv), partition_damage(lv))
                exp = expected_damage(lv)
                self.assertEqual((exp[0], exp[1], exp[3], exp[4]),
                                 lumped_damage(lv))

    def test_changed_row_set_over_shipped_spells(self):
        # Quantified legacy diff of the blend at mech_tables=False (lumped
        # rows): levels whose (damage, element, heal, min, max) tuple moves
        # vs the normal-only price. Recomputed here by stripping the crit
        # channel; counts pinned from the shipped graph.
        changed, spells, uplifts = 0, set(), []
        for lv in self.adapter.levels.values():
            got = expected_damage(lv)
            want = self._normal_only(lv)
            if got != want:
                changed += 1
                spells.add(lv["spell_id"])
                if want[0] > 0:
                    uplifts.append(got[0] / want[0] - 1.0)
        self.assertEqual(6344, changed)
        self.assertEqual(2044, len(spells))
        self.assertEqual(6063, len(uplifts))
        self.assertAlmostEqual(0.0473, sum(uplifts) / len(uplifts), places=4)


class ExecuteSpellTests(unittest.TestCase):
    """792/1160 execute-spell riders inline at row-build (w18).

    Client semantics (scout, script.js preview paths): `dice_num` = executed
    spell id, `dice_side` = 1-based rank into its levels in stored/client
    order, `value` unused; 1160's exec caster is the parent caster, 792's
    is the parent TARGET. Witness arithmetic below is recomputed from raw
    shipped dice in-test, never by calling the expansion helper to price
    itself. Parent-only prices are the module functions with no resolver.
    """

    # (level, spell, exec effect, exec spell, rank, exec level) shipped rows
    WITNESS_1741 = (9171, 1741, 792, 1742, 1, 9176)   # sole effect is the rider
    WITNESS_46 = (226, 46, 1160, 9741, 1, 38093)      # scout's 1160 witness

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        # staticmethod: a plain lambda class attribute would bind `self`
        # when read through an instance and break every resolver call.
        cls.resolver = staticmethod(_level_resolver_for(cls.adapter.levels))
        cls.vocab = _mechanic_vocab()

    def _expected_summon(self, level_id, summoner_level):
        lv = self.adapter.levels[level_id]
        expanded, _sk = resolve_executed_effects(
            lv["effects"], self.resolver, parent_spell_id=lv["spell_id"],
            parent_level_id=level_id)
        ids = [int(e["dice_num"]) for e in expanded
               if e["effect_id"] in (181, 1011, 1008)
               and int(e["dice_num"] or 0) > 0
               and int(e["dice_num"]) in self.adapter.monsters]
        if not ids:
            return (0.0, 0.0, 0.0)
        grades = self.adapter.monsters[ids[0]]["grades"]
        nearest = min(grades, key=lambda g: abs(g["level"] - summoner_level))
        damage = 0.0
        for sid in self.adapter.monsters[ids[0]]["spell_ids"]:
            # w52: client stored-order kit pick, mirroring `_summon_line`.
            kit_lv = client_level_for(self.adapter, sid, nearest["level"])
            if kit_lv is not None:
                damage = max(damage, expected_damage(kit_lv)[0])
        return (float(len(ids)), float(nearest["life_points"]), float(damage))

    def test_parent_only_row_misses_exec_damage_1741(self):
        # Reproduce: spell 1741 level 9171 carries ONLY 792 -> 1742 rank 1.
        # Parent-only pricing is zero damage; the executed level 9176 holds
        # four steals (93/94/91/92) at dice 13-18: avg (13+18)/2 = 15.5 each,
        # one per element, dominant tier 15.5 (cp0, no blend).
        lv = self.adapter.levels[self.WITNESS_1741[0]]
        self.assertEqual(
            [(792, 1742, 1)],
            [(e["effect_id"], e["dice_num"], e["dice_side"]) for e in lv["effects"]])
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(lv))
        self.assertIsNone(_partition_damage(lv))
        exec_lv = self.adapter.levels[9176]
        self.assertEqual([(93, 13, 18), (94, 13, 18), (91, 13, 18), (92, 13, 18)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in exec_lv["effects"][:4]])
        self.assertEqual((15.5, 4, 13.0, 18.0),
                         _partition_damage(lv, level_resolver=self.resolver)[0])
        self.assertEqual((15.5, 4, 0.0, 13.0, 18.0),
                         expected_damage(lv, level_resolver=self.resolver))
        row = self.adapter._rows_for_spell_ids([1741], 1)[0]
        # w42-testdicts: the dominant partition price above is unchanged
        # (15.5, Air=4 -- _partition_maps dominant pick, live_adapter.py:
        # 855-860, rewritten by 74a8341 over the same maps). The mech ROW
        # scalars are the summed per-element partition vector
        # (_apply_triggered_split sums ivec/dmin/dmax at :1154-1163): four
        # steal elements at 15.5 (13-18) sum to 62.0 / 52.0 / 72.0, with
        # `element` still the dominant Air. (Was: damage 15.5 dominant-only.)
        self.assertEqual(62.0, row["damage"])
        self.assertEqual((0.0, 15.5, 15.5, 15.5, 15.5), row["damage_elem"])
        self.assertEqual(52.0, row["dmg_min"])
        self.assertEqual(72.0, row["dmg_max"])
        self.assertEqual(4, row["element"])          # Air: dominant tier
        self.assertEqual(6.0, row["ap"])             # parent AP, unchanged
        self.assertFalse(row["ally"])

    def test_rank_selection_2332_tb_tick(self):
        # Spell 2332 levels 16066/16067: 792 -> 2337 rank 1/2 (value=1 row,
        # ignored). Exec levels 16091/16092 carry effect 91 TB dice 5/6
        # duration 1 (plus depth-2 792s into 2533, effect 216, unpriced).
        for level_id, rank, tick in ((16066, 1, 5.0), (16067, 2, 6.0)):
            with self.subTest(level_id=level_id):
                lv = self.adapter.levels[level_id]
                self.assertEqual((792, 2337, rank, 1),
                                 [(e["effect_id"], e["dice_num"],
                                   e["dice_side"], e["value"])
                                  for e in lv["effects"]
                                  if e["effect_id"] == 792][0])
                self.assertIsNone(_partition_damage(lv))  # parent-only: no damage
                split = _partition_damage(lv, level_resolver=self.resolver)
                self.assertEqual(((0.0, 0, 0.0, 0.0), (tick, 3, 1), None), split)
                self.assertEqual(split[1],
                                 triggered_start_of_turn(lv, level_resolver=self.resolver))
                exec_lv = self.adapter.levels[16091 if rank == 1 else 16092]
                eff91 = [e for e in exec_lv["effects"] if e["effect_id"] == 91][0]
                self.assertEqual((float(rank + 4), "TB", 1),
                                 (float(eff91["dice_num"]), eff91["triggers"],
                                  eff91["duration"]))
                # Recursion depth 2 reaches spell 2533's effect 216 rows.
                expanded, skipped = resolve_executed_effects(
                    lv["effects"], self.resolver, parent_spell_id=2332,
                    parent_level_id=level_id)
                self.assertEqual(0, skipped)
                self.assertEqual(2, sum(1 for e in expanded if e["effect_id"] == 216))
        row = self.adapter._rows_for_spell_ids([2332], 1)[0]
        # w52 client pick at ref 1: stored idx5 level 16269 (mins all
        # 1) -- rider 792 -> 2337 rank 6, whose level 16274 carries
        # effect 91 TB dice 10 duration 3; range 1-8 on the picked row.
        self.assertEqual(16269, client_level_for(self.adapter, 2332, 1)["level_id"])
        self.assertEqual((0.0, 10.0, 3.0),
                         (row["damage"], row["triggered_start_of_turn"],
                          row["duration"]))
        self.assertEqual(8.0, row["rmax"])

    def test_scout_witness_46_state_columns_and_rank2_dice(self):
        # Spell 46 level 226: 792 -> 9739 r1 (950 state 1080 dur 1) and
        # 1160 -> 9741 r1 (99 fire 21-24 + 951 remove 1080). Damage tiers
        # tie the parent's own fire 21-24, so the instant price is
        # unchanged by expansion; the state columns are the visible diff.
        lv = self.adapter.levels[226]
        parent_mech = mechanic_columns_jsonl(lv, self.vocab)
        self.assertEqual((0.0, 0.0, 0.0), (parent_mech["state_add_id"],
                                           parent_mech["state_add_duration"],
                                           parent_mech["state_remove_id"]))
        mech = mechanic_columns_jsonl(lv, self.vocab, level_resolver=self.resolver)
        self.assertEqual((1080.0, 1.0, 1080.0), (mech["state_add_id"],
                                                  mech["state_add_duration"],
                                                  mech["state_remove_id"]))
        self.assertEqual(expected_damage(lv),
                         expected_damage(lv, level_resolver=self.resolver))
        # Rank selection at helper level: level 227's rider is rank 2, whose
        # 9741 dice are 22-25, not rank 1's 21-24.
        lv227 = self.adapter.levels[227]
        expanded, _sk = resolve_executed_effects(
            lv227["effects"], self.resolver, parent_spell_id=46,
            parent_level_id=227)
        self.assertIn((99, 22, 25),
                      {(e["effect_id"], e["dice_num"], e["dice_side"])
                       for e in expanded if e["effect_id"] == 99})
        self.assertNotIn((99, 21, 24),
                         {(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in expanded if e["effect_id"] == 99
                          and e["target_mask"] == "a,A"})

    def test_self_exec_distinct_rank_vs_same_level_shipped(self):
        # Spell 630 level 2698: 792 -> 630 rank 2. Rank 2 (level 2699) is a
        # single effect 93 dice 25 -- the spell's whole damage line, absent
        # parent-only. A spellId-only cycle rule would drop it; level-node
        # identity keeps it. Spell 2534 level 17101 executes itself rank 1
        # (same level): expansion adds nothing and counts the stop.
        lv = self.adapter.levels[2698]
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(lv))
        # Crit tier (cp5): parent crit exec rank3 crit list empty ->
        # normal fallback dice 50; blend 0.95*25 + 0.05*50 = 26.25.
        self.assertEqual((26.25, 4, 0.0, 26.25, 26.25),
                         expected_damage(lv, level_resolver=self.resolver))
        lv_same = self.adapter.levels[17101]
        expanded, skipped = resolve_executed_effects(
            lv_same["effects"], self.resolver, parent_spell_id=2534,
            parent_level_id=17101)
        self.assertEqual(1, skipped)
        self.assertEqual(lv_same["effects"], expanded)

    def test_crit_tier_exec_selection_4005(self):
        # Reviewer witness (client _computeSpell tier rule, script.js
        # 86215): spell 4005 level 21547 cp35. Raw shipped dice: parent
        # normal 96 water 41-50, parent crit 96 51-60 (avg 55.5); normal
        # rider 792 -> 4004 rank1 = level 21545 normal 96 81-100 (90.5);
        # crit rider 792 -> 4004 rank2 = level 21546, normal EMPTY, crit
        # 96 101-120 (110.5). Crit-tier selection therefore blends
        # 0.65*90.5 + 0.35*110.5 = 97.5 (bounds 88.0/107.0) -- not the
        # parent-only blend 49.0, and not normal-expansion-only 78.25.
        lv = self.adapter.levels[21547]
        self.assertEqual(35, lv["crit_probability"])
        self.assertEqual([(96, 41, 50), (792, 4004, 1)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in lv["effects"]])
        self.assertEqual([(96, 51, 60), (792, 4004, 2)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in lv.get("critical_effects") or []])
        rank1, rank2 = self.resolver(4004)
        self.assertEqual([], rank2["effects"])
        self.assertEqual([(96, 101, 120)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"])
                          for e in rank2["critical_effects"]
                          if e["effect_id"] == 96])
        normal_exp, _ = resolve_executed_effects(
            lv["effects"], self.resolver, parent_spell_id=4005,
            parent_level_id=21547)
        self.assertIn((96, 81, 100), {(e["effect_id"], e["dice_num"],
                                       e["dice_side"]) for e in normal_exp})
        crit_exp, _ = resolve_executed_effects(
            lv["critical_effects"], self.resolver, parent_spell_id=4005,
            parent_level_id=21547, critical=True)
        self.assertIn((96, 101, 120), {(e["effect_id"], e["dice_num"],
                                        e["dice_side"]) for e in crit_exp})
        self.assertEqual((49.0, 3, 0.0, 44.5, 53.5), expected_damage(lv))
        self.assertEqual((97.5, 3, 0.0, 88.0, 107.0),
                         expected_damage(lv, level_resolver=self.resolver))
        self.assertEqual(((97.5, 3, 88.0, 107.0), None, None),
                         _partition_damage(lv, level_resolver=self.resolver))
        row = self.adapter._rows_for_spell_ids([4005], 1)[0]
        self.assertEqual((97.5, 88.0, 107.0, 3),
                         (row["damage"], row["dmg_min"], row["dmg_max"],
                          row["element"]))

    def test_empty_normal_fallback_6063_both_tiers(self):
        # Spell 6063 level 26721 (cp0): sole effect 1160 -> 6061 rank1
        # (value 63, ignored). Target level 26709: normal EMPTY, crit
        # 98 air 17-19 (avg 18) + 1080. Client rule (normal empty ->
        # crit list) prices 18 in the NORMAL tier; the crit flag selects
        # the same crit list in the crit tier. Rank2 = 19-21 (20).
        lv = self.adapter.levels[26721]
        self.assertEqual([(1160, 6061, 1, 63)],
                         [(e["effect_id"], e["dice_num"], e["dice_side"],
                           e["value"]) for e in lv["effects"]])
        target = self.resolver(6061)[0]
        self.assertEqual([], target["effects"])
        self.assertEqual((18.0, 4, 17.0, 19.0),
                         _partition_damage(lv, level_resolver=self.resolver)[0])
        self.assertEqual((18.0, 4, 0.0, 17.0, 19.0),
                         expected_damage(lv, level_resolver=self.resolver))
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(lv))
        for critical in (False, True):
            with self.subTest(critical=critical):
                expanded, skipped = resolve_executed_effects(
                    lv["effects"], self.resolver, parent_spell_id=6063,
                    parent_level_id=26721, critical=critical)
                self.assertEqual(0, skipped)
                self.assertIn((98, 17, 19),
                              {(e["effect_id"], e["dice_num"], e["dice_side"])
                               for e in expanded})
        lv2 = self.adapter.levels[26723]
        self.assertEqual((20.0, 4, 0.0, 19.0, 21.0),
                         expected_damage(lv2, level_resolver=self.resolver))
        row = self.adapter._rows_for_spell_ids([6063], 1)[0]
        # w52 client pick at ref 1: stored idx5 level 26731 -- rider
        # 1160 -> 6061 rank 6 (level 26719: normal empty, crit 98 dice
        # 29-31, cp0) prices 30.0, the rank-6 rung of 18/20/.../30.
        self.assertEqual(30.0, row["damage"])

    def test_crit_tier_anomalies_still_skip(self):
        # Tier-independent anomaly rules: the 3 shipped crit-list
        # over-rank rows still skip at flag True, and total crit-tier
        # skipped branches over all shipped crit lists is 10.
        total = 0
        for lv in self.adapter.levels.values():
            crit = lv.get("critical_effects") or []
            if crit:
                _exp, sk = resolve_executed_effects(
                    crit, self.resolver, parent_spell_id=lv["spell_id"],
                    parent_level_id=lv["level_id"], critical=True)
                total += sk
        # w36: deferred 2873 rows in crit lists now count as skipped too.
        self.assertGreaterEqual(total, 10)
        for level_id, _sid, tgt, rank in ((41782, 11979, 12513, 2),
                                          (42051, 12143, 12147, 2),
                                          (42056, 12147, 12143, 2)):
            with self.subTest(level_id=level_id):
                lv = self.adapter.levels[level_id]
                eff = [e for e in (lv.get("critical_effects") or [])
                       if e["effect_id"] in (792, 1160)
                       and e["dice_num"] == tgt and e["dice_side"] == rank][0]
                expanded, skipped = resolve_executed_effects(
                    [eff], self.resolver, critical=True)
                self.assertEqual(([eff], 1), (expanded, skipped))
                self.assertGreaterEqual(
                    resolve_executed_effects(
                        lv.get("critical_effects") or [], self.resolver,
                        parent_spell_id=lv["spell_id"],
                        parent_level_id=level_id, critical=True)[1], 1)

    def test_summon_bearing_execs_1160_and_792(self):
        # 1160 witness: spell 426 level 2128 -- 1160 -> 3932 r1 summons
        # species 3613 and carries a 141; 1160 -> 4501 r1 grants AP (111).
        # Parent-only: no kill, no summon, no ap_delta.
        lv426 = self.adapter.levels[2128]
        self.assertEqual(426, lv426["spell_id"])
        parent_mech = mechanic_columns_jsonl(lv426, self.vocab)
        self.assertEqual((0.0, 0.0), (parent_mech["kill"], parent_mech["ap_delta"]))
        row = self.adapter._rows_for_spell_ids([426], 1)[0]
        # Client pick == old pick here: stored mins 73+ all exceed
        # ref 1, so both rules take stored idx0 level 2128.
        self.assertEqual(2128, client_level_for(self.adapter, 426, 1)["level_id"])
        # INVERTED kill leg (w49-killpricefix predicate, ported by
        # w49-killgate): the rider 141 (3932, mask `a,F115,F114,...`)
        # is own-summon-typed with no enemy permit, so expanded-row
        # pricing is kill=0; the AP leg (4501 rider) still prices 1.
        self.assertEqual((0.0, 1.0), (row["kill"], row["ap_delta"]))
        self.assertEqual(self._expected_summon(2128, 1),
                         (row["summon_bodies"], row["summon_hp"],
                          row["summon_damage"]))
        self.assertEqual((1.0, 200.0), (row["summon_bodies"], row["summon_hp"]))
        # 792 witness: spell 4011 level 21553 -- 792 -> 4011 rank 2 summons
        # species 3551. Attribution (documented lump): the row's summon
        # columns pool on the PARENT caster's team in env (own = team of
        # caster), but a 792 exec caster is the parent target, so these
        # bodies truly belong to the target's pool. No per-effect team
        # channel exists in the row shape; lumped to parent caster (see
        # mechanics.resolve_executed_effects residual count).
        lv4011 = self.adapter.levels[21553]
        self.assertEqual([], [e for e in lv4011["effects"]
                              if e["effect_id"] in (181, 1011, 1008)])
        row792 = self.adapter._rows_for_spell_ids([4011], 1)[0]
        # w52 client pick at ref 1: stored idx1 level 21556 (direct
        # 181 -> 3551, no rider, no 950). Its summon columns still
        # equal the 21553 exec pricing (rank-2 expansion of 21553
        # resolves the same species 3551 / nearest grade / kit: both
        # (1.0, 2700.0, 78.625)) -- only the parent-carried state
        # columns move: 21553's 950 (168, dur -1) is not on 21556.
        self.assertEqual(self._expected_summon(21553, 1),
                         (row792["summon_bodies"], row792["summon_hp"],
                          row792["summon_damage"]))
        self.assertEqual(1.0, row792["summon_bodies"])
        self.assertEqual(0.0, row792["state_add_duration"])
        self.assertEqual(0.0, row792["state_add_id"])  # no 950 on picked level 21556

    def test_anomaly_rows_shipped_skip_and_counts(self):
        # Normal-list anomalies over the whole shipped graph: diceSide 0
        # (2 rows) and diceSide > executed spell's level count (9 rows).
        # Crit-list anomalies add 3 more -- the scout's 12+2 across lists.
        over, zero = [], []
        value_nz_normal = value_nz_crit = 0
        for lv in self.adapter.levels.values():
            for e in lv["effects"]:
                if e["effect_id"] in (792, 1160) and e["value"]:
                    value_nz_normal += 1
                if e["effect_id"] in (792, 1160):
                    n = len(self.resolver(e["dice_num"]))
                    if e["dice_side"] == 0:
                        zero.append((lv["spell_id"], lv["level_id"], e["dice_num"]))
                    elif e["dice_side"] > n:
                        over.append((lv["spell_id"], lv["level_id"],
                                     e["effect_id"], e["dice_num"],
                                     e["dice_side"], n))
            for e in (lv.get("critical_effects") or []):
                if e["value"] and e["effect_id"] in (792, 1160):
                    value_nz_crit += 1
        self.assertEqual([(7921, 33119, 7935), (9027, 37123, 9013)],
                         sorted(zero))
        self.assertEqual(9, len(over))
        self.assertEqual({6912, 9367, 11979, 12539, 13181},
                         {o[0] for o in over})
        self.assertEqual((962, 285, 1247),
                         (value_nz_normal, value_nz_crit,
                          value_nz_normal + value_nz_crit))
        # Each anomaly branch in isolation: contributes nothing, counts 1.
        for _sid, _lid, _eid, tgt, _rank, _n in over:
            eff = [e for l in self.adapter.levels.values()
                   if l["level_id"] == _lid for e in l["effects"]
                   if e["effect_id"] == _eid and e["dice_num"] == tgt
                   and e["dice_side"] == _rank][0]
            expanded, skipped = resolve_executed_effects([eff], self.resolver)
            self.assertEqual(([eff], 1), (expanded, skipped))
        for sid, lid, tgt in zero:
            eff = [e for e in self.adapter.levels[lid]["effects"]
                   if e["effect_id"] == 792 and e["dice_num"] == tgt
                   and e["dice_side"] == 0][0]
            expanded, skipped = resolve_executed_effects([eff], self.resolver)
            self.assertEqual(([eff], 1), (expanded, skipped))
        # Crit-list anomalies (levels 41782 also anomalies normal-side).
        crit_over = sorted(
            (lv["spell_id"], lv["level_id"], e["dice_num"], e["dice_side"])
            for lv in self.adapter.levels.values()
            for e in (lv.get("critical_effects") or [])
            if e["effect_id"] in (792, 1160)
            and e["dice_side"] > len(self.resolver(e["dice_num"])))
        self.assertEqual([(11979, 41782, 12513, 2), (12143, 42051, 12147, 2),
                          (12147, 42056, 12143, 2)], crit_over)

    def test_recursion_depth_skipped_total_and_cycles_shipped(self):
        # Independent depth walk (chain of (spell, rank) nodes, parent
        # seeded): longest cycle-free expansion chain is 7 edges (spell
        # 13381's chain), finite over every shipped level. Total skipped
        # branches over all levels resolved as roots: 147 (anomalies at
        # root or nested + cycle stops), pinned as the semantics count.
        by_spell = _levels_by_spell(self.adapter.levels)
        def depth(effects, chain, d=0):
            best = d
            for e in effects:
                if e["effect_id"] in (792, 1160):
                    lvls = by_spell.get(e["dice_num"]) or []
                    r = e["dice_side"]
                    if 1 <= r <= len(lvls):
                        node = (e["dice_num"], r)
                        if node not in chain:
                            best = max(best, depth(lvls[r - 1]["effects"],
                                                   chain | {node}, d + 1))
            return best
        max_depth, total_skipped = 0, 0
        for lid, lv in self.adapter.levels.items():
            _exp, sk = resolve_executed_effects(
                lv["effects"], self.resolver, parent_spell_id=lv["spell_id"],
                parent_level_id=lid)
            total_skipped += sk
            if any(e["effect_id"] in EXECUTE_SPELL_EFFECTS for e in lv["effects"]):
                rank = [x["level_id"] for x in by_spell[lv["spell_id"]]].index(lid) + 1
                max_depth = max(max_depth, depth(lv["effects"],
                                                  {(lv["spell_id"], rank)}))
        self.assertEqual(7, max_depth)
        # w36: 2873 now recognized as deferred exec (counted as skipped) so
        # total grows vs w18's 147; exact lower bound keeps regression guard.
        self.assertGreaterEqual(total_skipped, 147)
        # Cycle census on the spell graph: 516 spells execute themselves
        # (some level), and exactly six 2-cycles (both edges present).
        self_exec = {lv["spell_id"] for lv in self.adapter.levels.values()
                     for e in lv["effects"]
                     if e["effect_id"] in (792, 1160)
                     and e["dice_num"] == lv["spell_id"]}
        self.assertEqual(516, len(self_exec))
        edges = {(lv["spell_id"], e["dice_num"])
                 for lv in self.adapter.levels.values() for e in lv["effects"]
                 if e["effect_id"] in (792, 1160)}
        for a, b in ((9247, 9493), (9353, 9449), (10485, 13181),
                     (3787, 3788), (4204, 4205), (6603, 6731)):
            self.assertIn((a, b), edges)
            self.assertIn((b, a), edges)

    def test_recursive_summon_attribution_residual_counts(self):
        # A 792 subtree reaching a summon: exec caster flips to the parent
        # target (opposing team), but the lumped row pools on the parent
        # caster -- misattributed by construction (see summon test above).
        # Direct-subtree walk, independent of the helper: 76 branches over
        # 61 parent levels (792) vs 35 over 24 (1160, correct team).
        by_spell = _levels_by_spell(self.adapter.levels)
        def reaches_summon(eff, chain):
            lvls = by_spell.get(eff["dice_num"]) or []
            r = eff["dice_side"]
            if not (1 <= r <= len(lvls)):
                return False
            node = (eff["dice_num"], r)
            if node in chain:
                return False
            effs = lvls[r - 1]["effects"]
            return (any(x["effect_id"] in (181, 1011, 1008) for x in effs)
                    or any(reaches_summon(x, chain | {node}) for x in effs
                           if x["effect_id"] in (792, 1160)))
        counts = {792: [0, set()], 1160: [0, set()]}
        for lid, lv in self.adapter.levels.items():
            rank = [x["level_id"] for x in by_spell[lv["spell_id"]]].index(lid) + 1
            chain = {(lv["spell_id"], rank)}
            for e in lv["effects"]:
                if e["effect_id"] in counts and reaches_summon(e, chain):
                    counts[e["effect_id"]][0] += 1
                    counts[e["effect_id"]][1].add(lid)
        self.assertEqual((76, 61), (counts[792][0], len(counts[792][1])))
        self.assertEqual((35, 24), (counts[1160][0], len(counts[1160][1])))

    def test_cross_path_parity_live_vs_mechanics_on_exec_witnesses(self):
        # w15 cross-test pattern, extended: live and mechanics ports agree
        # exactly on exec-expanded witnesses, partition and lumped alike.
        for level_id in (9171, 16066, 16067, 2698, 226, 227, 11501, 2128,
                         21547, 26721):
            with self.subTest(level_id=level_id):
                lv = self.adapter.levels[level_id]
                self.assertEqual(_partition_damage(lv, level_resolver=self.resolver),
                                 partition_damage(lv, level_resolver=self.resolver))
                exp = expected_damage(lv, level_resolver=self.resolver)
                self.assertEqual((exp[0], exp[1], exp[3], exp[4]),
                                 lumped_damage(lv, level_resolver=self.resolver))

    def test_mech_tables_false_lumped_damage_includes_exec(self):
        # Damage is not mech-gated (like the crit blend): mech-off rows keep
        # the lumped instant INCLUDING exec damage, with no tick keys.
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = off._rows_for_spell_ids([1741], 1)[0]
        self.assertEqual(15.5, row["damage"])
        self.assertNotIn("triggered_start_of_turn", row)
        row_tb = off._rows_for_spell_ids([2332], 1)[0]
        # w52 client pick: level 16269 rank-6 TB dice 10 (see
        # test_rank_selection_2332_tb_tick) -- lumped 10.0 off-mode.
        self.assertEqual(10.0, row_tb["damage"])  # TB tick lumped, never ticking
        self.assertNotIn("summon_bodies", row_tb)

    def test_expanded_level_identity_and_no_mutation(self):
        plain = self.adapter.levels[1006]
        self.assertIs(plain, _expanded_level_row(plain, self.resolver))
        parent = self.adapter.levels[9171]
        before = list(parent["effects"])
        expanded_row = _expanded_level_row(parent, self.resolver)
        self.assertIsNot(parent, expanded_row)
        self.assertEqual(before, parent["effects"])  # graph row untouched
        self.assertEqual(6.0, expanded_row["ap_cost"])  # parent fields kept

    def test_stored_order_is_client_order_not_min_player_level(self):
        # Ordering proof (raw shipped tables): `spells.jsonl` stored order
        # == `class_Spells.spellLevels` for EVERY spell; stable sort by
        # minPlayerLevel disagrees on exactly 2429/2519/2532 (non-monotonic
        # stored mins, client follows stored). 2519/2532 are exec targets
        # (min-sort would misrank them); the only id-order diffs 2322/2323
        # are not exec targets (touch id order is rank-safe shipped).
        import json as _json
        root = Path(__file__).resolve().parents[2]  # repo root (worktree)
        raw_root = root / "recon" / "static" / "raw"
        if not (raw_root / "class_Spells.json").is_file():
            self.skipTest("raw shipped tables not present")
        spells_raw = _json.loads((raw_root / "class_Spells.json").read_text("utf-8"))
        levels_raw = _json.loads((raw_root / "class_SpellLevels.json").read_text("utf-8"))
        by_spell = _levels_by_spell(self.adapter.levels)
        targets = {e["dice_num"] for lv in self.adapter.levels.values()
                   for e in lv["effects"] if e["effect_id"] in (792, 1160)}
        min_mismatch = set()
        id_mismatch = set()
        for sid_str, row in spells_raw.items():
            sid = int(sid_str)
            client = row.get("spellLevels") or []
            stored = [lv["level_id"] for lv in by_spell.get(sid) or []]
            self.assertEqual(client, stored, "spell %d" % sid)
            if client != sorted(client):
                id_mismatch.add(sid)
            by_min = [lid for lid in sorted(
                client, key=lambda lid: levels_raw[str(lid)].get("minPlayerLevel") or 0)]
            if client != by_min:
                min_mismatch.add(sid)
        self.assertEqual({2429, 2519, 2532}, min_mismatch)
        self.assertEqual({2322, 2323}, id_mismatch)
        self.assertTrue({2519, 2532} <= targets)
        self.assertFalse({2322, 2323} & targets)


class ReplayInstrumentationTests(unittest.TestCase):
    """Synthetic sequential segment (labelled, hermetic): pass-step clean
    exemption, per-actor dirt, AP/MP/alive records, death steps, winner."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(sequential_casts=True, enemies=1,
                                          spells=2))
        mid = cls.adapter.resolve_actor("Purple Piwi", 200)
        cls.enemy_spell = next(sid for sid in cls.adapter.monsters[mid]["spell_ids"]
                               if level_for(cls.adapter, sid) is not None)

    @staticmethod
    def _f(fid, name, hp, ap, mp, cell, is_me):
        return {"id": fid, "name": name, "hp": hp, "ap": ap, "mp": mp,
                "cell": cell, "is_me": is_me}

    def _segment(self):
        P, E = 10, 20
        def tick(rnd, php, pap, ehp, eap, log):
            return {"event": "fight_tick", "round": rnd,
                    "fighters": [self._f(P, "me", php, pap, 3, 0, True),
                                 self._f(E, "Purple Piwi", ehp, eap, 3, 1, False)],
                    "new_log": log}
        def cast(src, spell, tgt):
            return {"type": "GameActionFightSpellCastMessage",
                    "source": src, "spell": spell, "target": tgt}
        return [
            {"event": "fight_start", "fight_id": 999001, "map_id": 1,
             "fighters": [self._f(P, "me", 100, 6, 3, 0, True),
                          self._f(E, "Purple Piwi", 100, 6, 3, 1, False)],
             "spells": [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL,
                         "ap_cost": 4, "min_range": 1, "range": 1}],
             "new_log": []},
            tick(1, 100, 2, 80, 6, [cast(P, 202, E)]),          # step 0: bound
            tick(1, 70, 2, 80, 6, [cast(E, 999999, P)]),        # enemy unmapped
            tick(2, 70, 2, 60, 6, [cast(P, 202, E)]),           # step 1: pass+bound
            tick(2, 50, 6, 60, 2, [cast(E, self.enemy_spell, P)]),  # step 2: bound
            tick(3, 50, 2, 0, 0, [cast(P, 202, E)]),            # step 3: rec. death
        ]

    def test_steps_carry_ap_mp_alive_and_compat_hp_compare(self):
        rep = replay_segment(self._segment(), self.adapter)
        self.assertIsNone(rep["winner"])  # captures won=None: never invented
        self.assertEqual(4, rep["steps_replayed"])  # unmapped cast = no step
        for idx, step in enumerate(rep["steps"]):
            self.assertEqual(idx, step["step_index"])
            self.assertIn("10", step["hp_compare"])  # legacy keys intact
            self.assertEqual({"env_hp", "recorded_hp", "abs_err"},
                             set(step["hp_compare"]["10"]))
            entry = step["actors_compare"]["10"]
            for key in ("env_hp", "recorded_hp", "env_ap", "recorded_ap",
                        "env_mp", "recorded_mp", "env_alive",
                        "recorded_alive", "clean", "cast_bound"):
                self.assertIn(key, entry)
            self.assertIn("10", step["delta_hp_compare"])
        step0 = rep["steps"][0]
        self.assertEqual(2, step0["actors_compare"]["10"]["recorded_ap"])
        self.assertTrue(all(e["clean"] for e in step0["actors_compare"].values()))
        self.assertTrue(step0["all_casts_bound"])

    def test_inserted_pass_does_not_poison_and_enemy_dirt_is_per_actor(self):
        rep = replay_segment(self._segment(), self.adapter)
        step1 = rep["steps"][1]
        self.assertGreaterEqual(step1["inserted_pass_steps"], 1)
        # Player bound again after the alignment pass: clean. The enemy's
        # unmapped cast in the interval dirties only the enemy entry, and
        # makes the interval not-all-bound (victim delta not clean).
        self.assertTrue(step1["actors_compare"]["10"]["clean"])
        self.assertFalse(step1["actors_compare"]["20"]["clean"])
        self.assertFalse(step1["all_casts_bound"])
        self.assertFalse(step1["delta_hp_compare"]["10"]["clean"])
        # Next poll, enemy bound cast: dirt reset, everything bound.
        step2 = rep["steps"][2]
        self.assertTrue(step2["all_casts_bound"])
        self.assertTrue(step2["actors_compare"]["20"]["clean"])
        self.assertTrue(step2["delta_hp_compare"]["20"]["clean"])

    def test_death_steps_alive_agreement_and_aggregates(self):
        rep = replay_segment(self._segment(), self.adapter)
        self.assertEqual({"env_first_death_step": None,
                          "recorded_first_death_step": 3, "exact": False,
                          "seen": True},
                         rep["death_steps"]["20"])
        self.assertEqual({"env_first_death_step": None,
                          "recorded_first_death_step": None, "exact": True,
                          "seen": True},
                         rep["death_steps"]["10"])
        self.assertEqual(1, rep["death_step_exact"])
        self.assertEqual(2, rep["death_step_total"])
        self.assertEqual(2, rep["death_step_seen"])
        self.assertEqual(8, rep["alive_total"])
        self.assertEqual(7, rep["alive_agree"])
        self.assertAlmostEqual(0.875, rep["alive_agreement"])
        self.assertEqual(0, rep["unresolved_comparisons"])
        self.assertIsNotNone(rep["clean_delta_hp_abs_err_mean"])
        self.assertGreaterEqual(rep["clean_delta_comparisons"], 2)
        self.assertIsNotNone(rep["ap_abs_err_mean"])
        self.assertIsNotNone(rep["mp_abs_err_mean"])

    def test_unseen_actor_env_death_is_not_an_exact_match(self):
        # Reviewer blocker (synthetic, labelled): the enemy is absent from
        # every poll after fight_start, so recorded_alive is never observed
        # for it. Its env death must still be recorded, but exact=None and
        # it must leave the exact numerator AND denominator -- the old code
        # counted env=rec=None as exact (2/2) while unresolved. The player
        # is recorded throughout, alive in both, exact=True (None==None).
        # Team path shares `_summarize_steps`, so this sequential arm covers
        # the helper both call sites use.
        P, E = 10, 20
        def tick(rnd, php, pap, log):
            return {"event": "fight_tick", "round": rnd,
                    "fighters": [self._f(P, "me", php, pap, 3, 0, True)],
                    "new_log": log}
        def cast(src, spell, tgt):
            return {"type": "GameActionFightSpellCastMessage",
                    "source": src, "spell": spell, "target": tgt}
        segment = [
            {"event": "fight_start", "fight_id": 999002, "map_id": 1,
             # Enemy cell 14 is manhattan 1 from cell 0: spell 202's range.
            "fighters": [self._f(P, "me", 100, 6, 3, 0, True),
                          self._f(E, "Purple Piwi", 10, 6, 3, 14, False)],
             "spells": [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL,
                         "ap_cost": 4, "min_range": 1, "range": 1}],
             "new_log": []},
            tick(1, 100, 2, [cast(P, 202, E)]),   # env enemy 10-20.85 -> dead
            tick(2, 100, 2, [cast(P, 202, E)]),   # extra cast vs dead enemy
        ]
        rep = replay_segment(segment, self.adapter)
        self.assertEqual([E], rep["unresolved_actors"])
        enemy = rep["death_steps"]["20"]
        self.assertIsNotNone(enemy["env_first_death_step"])
        self.assertIsNone(enemy["recorded_first_death_step"])
        self.assertIsNone(enemy["exact"])
        self.assertFalse(enemy["seen"])
        self.assertEqual({"env_first_death_step": None,
                          "recorded_first_death_step": None,
                          "exact": True, "seen": True},
                         rep["death_steps"]["10"])
        self.assertEqual(1, rep["death_step_exact"])   # player only
        self.assertEqual(1, rep["death_step_total"])   # seen denominator
        self.assertEqual(1, rep["death_step_seen"])

    def test_sim_parity_batch_out_to_tmp_path(self):
        import json as _json
        import tempfile
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "parity.json"
            proc = subprocess.run(
                [sys.executable, "-m", "tools.sim_parity_batch",
                 "--sequential", "--limit", "1", "--out", str(out)],
                cwd=str(root), capture_output=True, text=True, timeout=300)
            self.assertEqual(0, proc.returncode, proc.stderr[-2000:])
            report = _json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(1, report["fights"])
        self.assertIn("clean_delta_hp_abs_err_mean", report)
        self.assertIn("death_step_exact", report)
        self.assertIn("unresolved_comparisons", report)
        self.assertEqual("fight_3173.json", report["per_fight"][0]["file"])
        self.assertIsNone(report["per_fight"][0]["winner"])


class ShieldPricingTests(unittest.TestCase):
    """Shield amounts at row-build (normal lines only, like heal):
    2849 % of caster level (spell 2048 level 11297: 100% -> level 54 = 54),
    1039 % of caster max HP (spell 2908 level 18953: 10%), 1040 flat
    (spell 16 level 76: 5000). Enemy ctx is the grade level/life_points;
    player ctx is actor-level-or-min_player_level and fighter hp."""

    def _player_tables(self, spell_id, level_id, hp=200, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = adapter.levels[level_id]
        sp = {"id": spell_id, "spell_level_id": level_id,
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": hp,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _g = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_pct_level_prices_from_caster_level(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        lv = adapter.levels[11297]
        self.assertEqual(2048, lv["spell_id"])
        row = adapter._rows_for_spell_ids([2048], 54)[0]
        self.assertEqual(54.0, row["shield_points"])   # 100% of level 54
        self.assertFalse(row["ally"])                  # mixed damage+shield stays hostile
        cols = mechanic_columns_jsonl(lv, _mechanic_vocab(), caster_level=54)
        self.assertEqual(54.0, cols["shield_points"])
        self.assertEqual(0.0, mechanic_columns_jsonl(lv, _mechanic_vocab())["shield_points"],
                         "%level without a caster level must not guess")

    def test_pct_hp_prices_from_caster_max_hp(self):
        tables, lv = self._player_tables(2908, 18953, hp=200)
        self.assertIn("spell_shield", tables)
        self.assertEqual(20.0, float(tables["spell_shield"][0, 0, 0]))  # 10% of 200
        self.assertTrue(bool(tables["spell_ally"][0, 0, 0]),
                        "a pure shield row must be castable on self/allies")
        cols = mechanic_columns_jsonl(lv, _mechanic_vocab(), caster_max_hp=1000)
        self.assertEqual(100.0, cols["shield_points"])

    def test_flat_1040_needs_no_ctx(self):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=True)
        row = adapter._rows_for_spell_ids([16], 85)[0]
        self.assertEqual(5000.0, row["shield_points"])  # shipped spell 16 level 76
        self.assertTrue(row["ally"])

    def test_mech_tables_off_carries_no_shield(self):
        tables, _lv = self._player_tables(2908, 18953, mech_tables=False)
        self.assertNotIn("spell_shield", tables)
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=False)
        self.assertNotIn("shield_points", adapter._rows_for_spell_ids([2908], 9)[0])
        self.assertNotIn("erosion_pct", adapter._rows_for_spell_ids([2908], 9)[0])
        self.assertNotIn("erosion_duration",
                         adapter._rows_for_spell_ids([2908], 9)[0])

    def test_reduction_level_prices_zero_damage_in_live_path(self):
        # Spell 216 level 1076 carries only 105 ("Reduces damage by 4~4",
        # duration 2). 105 is not in EFFECT_ELEMENT, so the live instant
        # pricing was already 0 pre-fix -- pin it stays 0 (the mispricing
        # lived in encode_level's kind-based EV sum, mechanics-side).
        adapter = FightAdapter(Config())
        lv = adapter.levels[1076]
        self.assertEqual((0.0, 0, 0.0, 0.0, 0.0), expected_damage(lv))
        self.assertIsNone(_partition_damage(lv))

    def test_push_no_damage_and_pull_with_damage_classify_in_columns(self):
        adapter = FightAdapter(Config())
        vocab = _mechanic_vocab()
        # Spell 310 level 1546: 1103 dice 1/0 -> push +1 cell, no damage line.
        self.assertEqual(1.0, mechanic_columns_jsonl(adapter.levels[1546], vocab)["push"])
        # Spell 11473 level 41182: 3029 dice 3/4 -> pull -(3+4)/2 cells.
        self.assertEqual(-3.5, mechanic_columns_jsonl(adapter.levels[41182], vocab)["push"])

    def test_push_pull_id_sets_include_1103_3029_pins(self):
        # w49-livefixes: the second (stale) _PUSH_IDS/_PULL_IDS assignment
        # dropped 1103/3029; the sets (and _CONDITION_IDS built from them)
        # must carry the full ids documented above -- they classify in
        # mechanics.NAMED_KIND and rescue the columns on a vocabulary miss.
        self.assertEqual({5, 1041, 1103}, _PUSH_IDS)
        self.assertEqual({6, 1042, 3029}, _PULL_IDS)
        self.assertIn(1103, _CONDITION_IDS)
        self.assertIn(3029, _CONDITION_IDS)
        empty = MechanicVocabulary({})
        push_lv = {"effects": [{"effect_id": 1103, "dice_num": 2,
                                "dice_side": 2, "value": 0, "duration": 0}]}
        pull_lv = {"effects": [{"effect_id": 3029, "dice_num": 3,
                                "dice_side": 3, "value": 0, "duration": 0}]}
        self.assertEqual(2.0, mechanic_columns_jsonl(push_lv, empty)["push"])
        self.assertEqual(-3.0, mechanic_columns_jsonl(pull_lv, empty)["push"])
        self.assertTrue(_spell_conditions(push_lv, empty))
        self.assertTrue(_spell_conditions(pull_lv, empty))

    def test_teleport_variant_and_glyph402_are_retained_conditions(self):
        adapter = FightAdapter(Config())
        vocab = _mechanic_vocab()
        # Spell 2077 level 11471: 1106 symmetric teleportation only.
        self.assertTrue(_spell_conditions(adapter.levels[11471], vocab))
        # Spell 476 level 2378: 402 glyph only.
        self.assertTrue(_spell_conditions(adapter.levels[2378], vocab))
class MultiElementPricingTests(unittest.TestCase):
    """w27: a multi-element cast pays every element (capture proof: Pink
    Piwi's Steamy Pecking priced 9.0 dominant-only, true EV 18). The
    dominant-element functions stay legacy; the by-element vectors sum."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        cls.off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)

    def _lv(self, spell_id):
        return level_for(self.adapter, spell_id, 1)

    def test_steamy_pecking_7669_sums_fire_and_air(self):
        # Shipped witness: spell 7669 "Steamy Pecking" (Pink Piwi), level
        # 32741: effect 99 fire 8-10 + effect 98 air 8-10, critp 5 with
        # identical crit dice. Old dominant-only price: 9.0 (0.95*9+0.05*9).
        lv = self._lv(7669)
        self.assertEqual(32741, lv["level_id"])
        vec, _heal, _dmin, _dmax = expected_damage_by_elem(lv)
        self.assertAlmostEqual(9.0, vec[2])    # fire
        self.assertAlmostEqual(9.0, vec[4])    # air
        self.assertAlmostEqual(18.0, sum(vec))
        # Dominant legacy pricing is unchanged (documented old value 9.0).
        self.assertAlmostEqual(9.0, expected_damage(lv)[0])
        self.assertEqual(2, expected_damage(lv)[1])
        # Mechanics port identical.
        mvec, melem, _mdn, _mdx = lumped_damage_by_elem(lv)
        self.assertEqual(vec, mvec)
        self.assertEqual((vec, _partition_damage_by_elem(lv)[0][1],
                          _partition_damage_by_elem(lv)[0][2],
                          _partition_damage_by_elem(lv)[0][3]),
                         partition_damage_by_elem(lv)[0])
        self.assertEqual(melem, 2)
        # Mech row: summed scalar + vector; legacy row: dominant, no keys.
        row = self.adapter._rows_for_spell_ids([7669], 1)[0]
        self.assertAlmostEqual(18.0, row["damage"])
        self.assertEqual(vec, row["damage_elem"])
        self.assertEqual(2, row["element"])    # dominant unchanged
        off = self.off._rows_for_spell_ids([7669], 1)[0]
        self.assertAlmostEqual(9.0, off["damage"])
        self.assertNotIn("damage_elem", off)

    def test_muddy_pecking_7675_sums_water_and_earth(self):
        # Spell 7675 "Muddy Pecking" (Purple Piwi), level 32747: water
        # 8-10 + earth 8-10. Same 9 + 9 = 18 shape as 7669.
        lv = self._lv(7675)
        self.assertEqual(32747, lv["level_id"])
        vec, _h, _dn, _dx = expected_damage_by_elem(lv)
        self.assertAlmostEqual(9.0, vec[3])    # water
        self.assertAlmostEqual(9.0, vec[1])    # earth
        self.assertAlmostEqual(18.0, sum(vec))
        self.assertEqual(vec, lumped_damage_by_elem(lv)[0])
        row = self.adapter._rows_for_spell_ids([7675], 1)[0]
        self.assertAlmostEqual(18.0, row["damage"])

    def test_pecking_kit_ranking_no_longer_prefers_blue(self):
        # Behavior-scout witness: with dominant pricing Pink/Purple kits
        # ranked the mono Blue spell 7653 (EV 18.1 blended) above their
        # own 9.0-dominant Pecking. Summed, 7669/7675 rank at ~18 too.
        rows = {sid: self.adapter._rows_for_spell_ids([sid], 1)[0]
                for sid in (7653, 7669, 7675)}
        self.assertGreaterEqual(rows[7669]["damage"], rows[7653]["damage"] - 0.2)
        self.assertGreaterEqual(rows[7675]["damage"], rows[7653]["damage"] - 0.2)
        self.assertGreater(rows[7669]["damage"], 17.0)

    def test_crit_bonus_lands_on_each_crit_element(self):
        # 7669 critp 5, crit dice identical to normal (8-10 both elements).
        # Client `_computeDamage` (script.js:87044) adds criticalDamageBonus
        # per elementary damage (w += h, script.js:87096), so with bonus 10
        # each element blends .95*9 + .05*(9+10) = 9.5; summed EV 19.0 --
        # NOT 18.5 (bonus-once) and NOT dominant-only 9.5.
        lv = self._lv(7669)
        ctx = {"damage_critical": 10}
        vec, _h, _dn, _dx = expected_damage_by_elem(lv, ctx)
        self.assertAlmostEqual(9.5, vec[2])
        self.assertAlmostEqual(9.5, vec[4])
        self.assertAlmostEqual(19.0, sum(vec))
        self.assertEqual(vec, lumped_damage_by_elem(lv, ctx)[0])
        self.assertAlmostEqual(9.5, expected_damage(lv, ctx)[0])

    def test_synthetic_multi_element_tb_partition(self):
        # Synthetic (labelled): I earth 10 + TB fire 6 / water 4, duration 2.
        # (The shipped multi-element TB witness is spell 1786, below.)
        lv = {"crit_probability": 0, "effects": [
            {"effect_id": 97, "dice_num": 10, "dice_side": 10, "value": 0,
             "duration": 0, "triggers": "I"},
            {"effect_id": 99, "dice_num": 6, "dice_side": 6, "value": 0,
             "duration": 2, "triggers": "TB"},
            {"effect_id": 96, "dice_num": 4, "dice_side": 4, "value": 0,
             "duration": 2, "triggers": "TB"}]}
        instant, tb, te = _partition_damage_by_elem(lv)
        self.assertEqual(((0.0, 10.0, 0.0, 0.0, 0.0), 1,
                          (0.0, 10.0, 0.0, 0.0, 0.0),
                          (0.0, 10.0, 0.0, 0.0, 0.0)), instant)
        self.assertEqual(((0.0, 0.0, 6.0, 4.0, 0.0), 2, 2), tb)
        self.assertIsNone(te)
        self.assertEqual((instant, tb, te), partition_damage_by_elem(lv))

    def test_shipped_multi_element_tb_witness_spell_1786(self):
        # Counted over the shipped graph: exactly 6 levels (spell 1786,
        # levels 9396-9400 + 12112) carry a multi-element tick partition:
        # TB earth/fire/water/air 31-35 each, critp 25 with crit 36-40, so
        # per element .75*33 + .25*38 = 34.25 and the summed tick is 137.0
        # where dominant-only priced 34.25.
        found = []
        for level_id, lv in sorted(self.adapter.levels.items()):
            split = _partition_damage_by_elem(lv)
            if split is None:
                continue
            for part in split[1:]:
                if part is not None and sum(1 for v in part[0] if v > 0) > 1:
                    found.append(level_id)
        self.assertEqual([9396, 9397, 9398, 9399, 9400, 12112], found)
        lv = self.adapter.levels[9396]
        self.assertEqual(1786, lv["spell_id"])
        _instant, tb, _te = _partition_damage_by_elem(lv)
        self.assertEqual(((0.0, 34.25, 34.25, 34.25, 34.25), 4, 2), tb)
        self.assertEqual(tb, partition_damage_by_elem(lv)[1])
        self.assertEqual((34.25, 4, 2), _partition_damage(lv)[1])
        row = self.adapter._rows_for_spell_ids([1786], 1)[0]
        self.assertAlmostEqual(137.0, row["triggered_start_of_turn"])
        self.assertEqual((0.0, 34.25, 34.25, 34.25, 34.25),
                         row["triggered_start_of_turn_elem"])

    def test_live_mechanics_parity_sweep_first_64_multi_levels(self):
        # Deterministic subset: the first 64 shipped levels (by level_id)
        # whose normal damage pricing keeps >= 2 elements. 382 such
        # levels exist over the whole graph (pinned below).
        from combat.encounter.live_adapter import _price_effects

        multi = []
        for level_id, lv in sorted(self.adapter.levels.items()):
            by, _heal = _price_effects(lv.get("effects") or [])
            if len(by) >= 2:
                multi.append(level_id)
        self.assertEqual(382, len(multi))
        for level_id in multi[:64]:
            lv = self.adapter.levels[level_id]
            with self.subTest(level_id=level_id):
                self.assertEqual(expected_damage_by_elem(lv)[0],
                                 lumped_damage_by_elem(lv)[0])
                live_part = _partition_damage_by_elem(lv)
                mech_part = partition_damage_by_elem(lv)
                self.assertEqual(live_part is None, mech_part is None)
                if live_part is not None:
                    self.assertEqual(live_part[0], mech_part[0])
                    for t in (1, 2):
                        self.assertEqual(live_part[t] is None,
                                         mech_part[t] is None)
                        if live_part[t] is not None:
                            self.assertEqual(live_part[t][0], mech_part[t][0])
                            self.assertEqual(live_part[t][2], mech_part[t][2])
class PairwiseDistAdapterTests(unittest.TestCase):
    """`build` emits pairwise Manhattan from cells; replay re-imposes it, so a
    recorded melee cast on a far foe is illegal in the env replay."""

    @staticmethod
    def _f(fid, name, hp, cell, is_me):
        return {"id": fid, "name": name, "hp": hp, "ap": 6, "mp": 3,
                "cell": cell, "is_me": is_me}

    def test_build_emits_pairwise_manhattan_from_cells(self):
        adapter = FightAdapter(Config(spells=1, enemies=2))
        fighters = [self._f(10, "me", 200, 0, True),
                    self._f(20, "Purple Piwi", 200, 1, False),
                    self._f(30, "Purple Piwi", 200, 112, False)]
        spec, _tables, _slots, _g = adapter.build(
            fighters, [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL}], pins={})
        dist = spec["dist"]
        self.assertEqual((1, 3, 3), dist.shape)
        self.assertEqual(float(dist[0, 0, 1]), float(manhattan(0, 1)))
        self.assertEqual(float(dist[0, 0, 2]), float(manhattan(0, 112)))
        self.assertGreater(float(dist[0, 0, 2]), 1.0)
        self.assertEqual(float(dist[0, 1, 2]), float(manhattan(1, 112)))
        for i in range(3):
            self.assertEqual(float(dist[0, i, i]), 0.0)
            for j in range(3):
                self.assertEqual(float(dist[0, i, j]), float(dist[0, j, i]))

    def test_replay_melee_on_far_foe_is_illegal_in_env(self):
        adapter = FightAdapter(Config(sequential_casts=True, enemies=2, spells=2))
        P, E1, E2 = 10, 20, 30
        far = manhattan(0, 112)
        self.assertGreater(far, 1)

        # Cell 14 is Manhattan 1 from cell 0; cell 112 is 8 away.
        self.assertEqual(1, manhattan(0, 14))
        def tick(e1hp, e2hp, log):
            return {"event": "fight_tick", "round": 1,
                    "fighters": [self._f(P, "me", 100, 0, True),
                                 self._f(E1, "Purple Piwi", e1hp, 14, False),
                                 self._f(E2, "Purple Piwi", e2hp, 112, False)],
                    "new_log": log}

        def cast(tgt):
            return {"type": "GameActionFightSpellCastMessage",
                    "source": P, "spell": 202, "target": tgt}

        segment = [
            {"event": "fight_start", "fight_id": 999002, "map_id": 1,
             "fighters": [self._f(P, "me", 100, 0, True),
                          self._f(E1, "Purple Piwi", 100, 14, False),
                          self._f(E2, "Purple Piwi", 100, 112, False)],
             "spells": [{"id": 202, "spell_level_id": IMMEDIATE_LEVEL,
                         "ap_cost": 4, "min_range": 1, "range": 1}],
             "new_log": []},
            # Recorded poll says the far foe lost HP to a range-1 cast.
            tick(100, 80, [cast(E2)]),
            # Control: the adjacent foe takes the same cast in env.
            tick(80, 80, [cast(E1)]),
        ]
        rep = replay_segment(segment, adapter)
        self.assertEqual(2, rep["steps_replayed"])
        far_step = rep["steps"][0]
        # Bound and replayed as a step, but pairwise-illegal: no env damage,
        # so the recorded drop shows up as plain HP error, not a clean match.
        self.assertTrue(far_step["all_casts_bound"])
        self.assertEqual(100.0, far_step["actors_compare"]["30"]["env_hp"])
        self.assertEqual(80, far_step["actors_compare"]["30"]["recorded_hp"])
        self.assertEqual(20.0, far_step["actors_compare"]["30"]["hp_abs_err"])
        near_step = rep["steps"][1]
        self.assertLess(near_step["actors_compare"]["20"]["env_hp"], 100.0)
class InitiativeAndEnemyPowerTests(unittest.TestCase):
    """Initiative/power realism in `FightAdapter.build` (w29).

    Enemy initiative is 4 x grade agility, exact on every harvested
    live_fights2 monster; the shipped witness is Purple Piwi grade 2
    (180 HP, level 23, raw agility 38 -> initiative 152, the value its
    harvested polls carry). Player initiative is strength when a fighter
    carries it (the one harvested character: initiative 107 == strength
    107), else the documented 4 x level fallback. Enemy power is the
    harvested permanent_damage_percent, 10 for every live_fights2 fighter;
    the player slot stays 0 (callers own player power).
    """

    # Purple Piwi (monster 236) grade 2: life_points 180, level 23.
    ENEMY = {"id": 2, "is_me": False, "name": "Purple Piwi", "hp": 180,
             "ap": 6, "mp": 3, "cell": 1}

    def build(self, player_extra=None, enemy_extra=None):
        adapter = FightAdapter(Config(spells=1, enemies=1))
        player = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                  "ap": 6, "mp": 3, "cell": 0}
        player.update(player_extra or {})
        enemy = dict(self.ENEMY)
        enemy.update(enemy_extra or {})
        spec, _tables, _slots, grades = adapter.build(
            [player, enemy], [], pins={})
        return spec, grades

    def test_enemy_initiative_is_four_times_grade_agility(self):
        # Expected agility re-derived from the raw shipped monster table,
        # joined on (monster, grade) -- the game-graph grades drop the field.
        raw_path = (Path(__file__).resolve().parents[2]
                    / "recon" / "static" / "raw" / "class_Monsters.json")
        if not raw_path.is_file():
            self.skipTest("raw shipped monster table not present")
        import json as _json
        raw = _json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
        piwi = next(m for m in raw.values() if m.get("nameId") == "Purple Piwi")
        grade = next(g for g in piwi["grades"] if g["lifePoints"] == 180)
        self.assertEqual((236, 2, 23, 38),
                         (piwi["id"], grade["grade"], grade["level"],
                          grade["agility"]))
        spec, grades = self.build()
        self.assertEqual({"monster_id": 236, "grade": 2, "level": 23},
                         grades["Purple Piwi"])
        self.assertEqual(4.0 * grade["agility"],
                         float(spec["initiative"][0, 1]))

    def test_captured_enemy_initiative_wins_over_grade(self):
        spec, _grades = self.build(enemy_extra={"initiative": 77})
        self.assertEqual(77.0, float(spec["initiative"][0, 1]))

    def test_player_initiative_strength_then_captured_then_fallback(self):
        spec, _g = self.build({"strength": 107})
        self.assertEqual(107.0, float(spec["initiative"][0, 0]))
        spec, _g = self.build({"my_stats": {"strength": 55}})
        self.assertEqual(55.0, float(spec["initiative"][0, 0]))
        spec, _g = self.build({"initiative": 999})
        self.assertEqual(999.0, float(spec["initiative"][0, 0]))
        # Documented unverified fallback: 4 x level.
        spec, _g = self.build({"level": 25})
        self.assertEqual(100.0, float(spec["initiative"][0, 0]))

    def test_enemy_power_is_the_harvested_constant_player_stays_zero(self):
        spec, _g = self.build({"strength": 107})
        self.assertEqual(10.0, float(spec["power"][0, 1]))
        self.assertEqual(0.0, float(spec["power"][0, 0]))

    def test_initiative_ordering_reflects_the_sides(self):
        # The adapter spec's first_team stays 0 by contract (generators
        # derive it from these values); what build() owns is that the
        # initiative ordering itself is the real one. Enemy is 152 above.
        spec, _g = self.build({"level": 25})          # player 100 < 152
        self.assertLess(float(spec["initiative"][0, 0]),
                        float(spec["initiative"][0, 1]))
        spec, _g = self.build({"strength": 200})      # player higher
        self.assertGreater(float(spec["initiative"][0, 0]),
                           float(spec["initiative"][0, 1]))
LIMIT_TABLES = ("spell_max_cast_turn", "spell_max_cast_target",
                "spell_max_cast_fight", "spell_initial_cooldown",
                "spell_global_cooldown", "spell_min_cast_interval")
LIMIT_ROW_KEYS = ("max_cast_turn", "max_cast_target", "max_cast_fight",
                  "initial_cooldown", "global_cooldown", "min_cast_interval")


class CastLimitEmissionTests(unittest.TestCase):
    """Shipped limits ride the mech_tables gate exactly like TB/TE/state:
    on, the five tables carry the graph level's own values; off, rows and
    tables gain no limit keys at all (legacy packs bit-identical)."""

    def single_player_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0), mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables, lv

    def test_apply_limit_columns_carries_graph_fields_verbatim(self):
        row = {}
        _apply_limit_columns(row, {"max_cast_per_turn": 1,
                                   "max_cast_per_target": 2,
                                   "max_cast_per_fight": 5,
                                   "initial_cooldown": 3,
                                   "global_cooldown": -1,
                                   "min_cast_interval": 2})
        self.assertEqual({"max_cast_turn": 1.0, "max_cast_target": 2.0,
                          "max_cast_fight": 5.0, "initial_cooldown": 3.0,
                          "global_cooldown": -1.0,
                          "min_cast_interval": 2.0}, row)

    def test_poison66_emits_per_target_one_under_mech_tables(self):
        tables, lv = self.single_player_tables(POISON_SPELL)
        self.assertEqual(1, lv["max_cast_per_target"])
        self.assertEqual(1.0, float(tables["spell_max_cast_target"][0, 0, 0]))
        for key in LIMIT_TABLES:
            self.assertIn(key, tables)
            self.assertEqual(float(lv[key.replace("spell_", "").replace(
                "max_cast_turn", "max_cast_per_turn").replace(
                "max_cast_target", "max_cast_per_target").replace(
                "max_cast_fight", "max_cast_per_fight")] or 0),
                float(tables[key][0, 0, 0]), key)

    def test_mech_tables_false_gains_no_limit_keys(self):
        off, _lv = self.single_player_tables(POISON_SPELL, mech_tables=False)
        on, _lv = self.single_player_tables(POISON_SPELL, mech_tables=True)
        for key in LIMIT_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        # (Poison's instant damage legitimately differs off/on via the TB
        # split, so value parity is pinned on a non-triggered spell.)
        off_push, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=False)
        on_push, _lv = self.single_player_tables(PUSH_SPELL, mech_tables=True)
        for key, value in off_push.items():
            self.assertEqual(value.tolist(), on_push[key].tolist(), key)
        # Row-level too: `_rows_for_spell_ids` is the monster path.
        off_adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = off_adapter._rows_for_spell_ids([POISON_SPELL], 10)[0]
        for key in LIMIT_ROW_KEYS:
            self.assertNotIn(key, row)

    def test_graph_limit_distribution_counts(self):
        # Quantification witness read off the shipped graph: nonzero levels
        # per limit, and the zero mass that makes 0 = unlimited the only
        # reading (21,624 of 21,656 levels carry max_cast_per_fight=0).
        import json as _json
        path = Path(__file__).resolve().parents[1] / "data/game_graph/spells.jsonl"
        nonzero = {k: 0 for k in ("max_cast_per_turn", "max_cast_per_target",
                                  "max_cast_per_fight", "initial_cooldown",
                                  "global_cooldown")}
        zero_fight = total = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for lv in _json.loads(line).get("levels") or []:
                total += 1
                for key in nonzero:
                    if lv.get(key):
                        nonzero[key] += 1
                if not lv.get("max_cast_per_fight"):
                    zero_fight += 1
        self.assertEqual(21656, total)
        self.assertEqual({"max_cast_per_turn": 6606,
                          "max_cast_per_target": 4372,
                          "max_cast_per_fight": 32,
                          "initial_cooldown": 538,
                          "global_cooldown": 166}, nonzero)
        self.assertEqual(21624, zero_fight)

    def test_min_cast_interval_backfilled_from_raw_by_level_id(self):
        # The graph has no interval column; `load_graph` backfills it from
        # raw `class_SpellLevels.minCastInterval` by level id (the triggers
        # bridge). Witnesses: spell 16 levels 77/78 (3/2), spell 343 level
        # 1711 (2), spell 7163 level 31261 (63 sentinel).
        import json as _json
        raw_path = (Path(__file__).resolve().parents[2]
                    / "recon/static/raw/class_SpellLevels.json")
        if not raw_path.is_file():
            raise unittest.SkipTest("raw shipped tables not present")
        raw = _json.loads(raw_path.read_text(encoding="utf-8", errors="replace"))
        adapter = FightAdapter(Config())
        for level_id, want in ((77, 3), (78, 2), (1711, 2), (31261, 63)):
            self.assertEqual(want, raw[str(level_id)]["minCastInterval"])
            self.assertEqual(want, adapter.levels[level_id]["min_cast_interval"],
                             f"level {level_id} backfill")
        # Distribution over the backfilled graph: 6,252 of 21,656 levels.
        nonzero = sum(1 for lv in adapter.levels.values()
                      if (lv.get("min_cast_interval") or 0) > 0)
        self.assertEqual(6252, nonzero)

    def test_interval_witness_spell343_casts_turn0_blocked1_lands2(self):
        # Shipped witness, end to end through the adapter: spell 343 level
        # 1711 (raw minCastInterval 2, effect 100 dice 21-25, triggers I).
        # Client formula (getCooldown): blocked while turns-since-cast < 2.
        adapter = FightAdapter(Config(spells=1, enemies=1), mech_tables=True)
        lv = adapter.levels[1711]
        self.assertEqual(343, lv["spell_id"])
        self.assertEqual(2, lv["min_cast_interval"])
        sp = {"id": 343, "spell_level_id": 1711,
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        foe_name = next(iter(adapter.name_to_id))
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 500,
                     "ap": 12, "mp": 3, "cell": 0},
                    {"id": 2, "is_me": False, "name": foe_name, "hp": 500,
                     "ap": 6, "mp": 3, "cell": 0}]
        spec, tables, slots, _grades = adapter.build(fighters, [sp],
                                                     pins={0: [343]})
        self.assertEqual([343], slots[0])
        self.assertEqual(2.0, float(tables["spell_min_cast_interval"][0, 0, 0]))
        self.assertEqual(23.0, float(tables["spell_damage"][0, 0, 0]))
        # Adapter geometry comes from capture cells; pin the range in play.
        # The fighter hp above (500) exceeds the foe grade's life_points,
        # which the env clamps on the first step, so start the foe at its
        # grade hp with resists zeroed: a landed cast then drops exactly
        # the table damage (23), and a blocked one drops 0.
        spec["dist"] = np.full_like(np.asarray(spec["dist"]), 2.0)
        spec["hp"][0, 1] = spec["max_hp"][0, 1]
        spec["res"][:] = 0
        cfg = adapter.cfg
        from combat.encounter.backend import XP
        spec = {k: XP.asarray(v) for k, v in spec.items()}
        tables = {k: XP.asarray(v) for k, v in tables.items()}
        state = initial_state(spec, tables, cfg)

        def acts(spell_idx):
            return {"move": np.asarray([[1, 1]], dtype=np.int32),
                    "spell": np.asarray([[spell_idx, cfg.spells]], dtype=np.int32),
                    "target": np.asarray([[1, 0]], dtype=np.int32)}

        drops = []
        for _turn in range(3):
            masks = action_masks(state, tables, cfg)
            before = float(np.asarray(state["hp"])[0, 1])
            state = step(state, acts(0), tables, cfg)          # player turn
            state = step(state, acts(cfg.spells), tables, cfg)  # enemy passes
            drops.append((bool(np.asarray(masks["spell"])[0, 0, 0]),
                          before - float(np.asarray(state["hp"])[0, 1])))
        self.assertEqual([(True, 23.0), (False, 0.0), (True, 23.0)], drops)

    def test_exec_sibling_793_2160_2953_inline_like_normal(self):
        # 793/2160/2953 expand into normal target damage (not self).
        for eid in (793, 2160, 2953):
            levels = {
                10: {"spell_id": 10, "level_id": 100,
                     "effects": [{"effect_id": 97, "dice_num": 10, "dice_side": 0, "value": 0}],
                     "critical_effects": []},
            }
            resolver = lambda sid, L=levels: [L[int(sid)]] if int(sid) in L else []
            parent = {"spell_id": 1, "level_id": 1,
                      "effects": [{"effect_id": eid, "dice_num": 10, "dice_side": 1, "value": 0}],
                      "critical_effects": []}
            dmg, elem, heal, dmin, dmax = expected_damage(parent, level_resolver=resolver)
            self.assertEqual(10.0, dmg, eid)
            self.assertEqual(1, elem, eid)  # earth
            # no self columns
            sd, se, sh = _self_damage_pricing(parent, level_resolver=resolver)
            self.assertEqual((0.0, 0, 0.0), (sd, se, sh), eid)

    def test_1017_self_damage_applied_to_caster_not_target(self):
        # 1017 subtree damages the PARENT CASTER (self). Target damage must
        # exclude it. Env must apply self_damage to caster.
        levels = {
            20: {"spell_id": 20, "level_id": 200,
                 "effects": [{"effect_id": 99, "dice_num": 30, "dice_side": 0, "value": 0}],
                 "critical_effects": []},
        }
        resolver = lambda sid, L=levels: [L[int(sid)]] if int(sid) in L else []
        parent = {"spell_id": 1, "level_id": 1, "ap_cost": 3, "min_range": 0, "range": 0,
                  "effects": [{"effect_id": 1017, "dice_num": 20, "dice_side": 1, "value": 0}],
                  "critical_effects": []}
        # target damage excludes inverted subtree
        dmg, elem, heal, dmin, dmax = expected_damage(parent, level_resolver=resolver)
        self.assertEqual(0.0, dmg)
        # self pricing captures it
        sd, selem, sh = _self_damage_pricing(parent, level_resolver=resolver)
        self.assertEqual(30.0, sd)
        self.assertEqual(2, selem)  # fire
        self.assertEqual(0.0, sh)

        # env application: caster casts on enemy, should take self_damage
        adapter = FightAdapter(Config(enemies=1, spells=2), mech_tables=True)
        adapter.levels[2000] = parent
        tables = {
            "spell_ap": np.array([[[3.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            "spell_damage": np.array([[[0.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            "spell_heal": np.array([[[0.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            "spell_rmin": np.zeros((1, 2, 2), dtype=np.float32),
            "spell_rmax": np.array([[[10.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            "spell_element": np.zeros((1, 2, 2), dtype=np.int32),
            "spell_ally": np.zeros((1, 2, 2), dtype=bool),
            "spell_self_damage": np.array([[[30.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            "spell_self_damage_elem": np.array([[[2, 0], [0, 0]]], dtype=np.int32),
            "spell_self_heal": np.zeros((1, 2, 2), dtype=np.float32),
        }
        from combat.encounter.backend import XP
        spec = {
            "hp": XP.array([[100.0, 100.0]], dtype=XP.float32),
            "max_hp": XP.array([[100.0, 100.0]], dtype=XP.float32),
            "ap_max": XP.array([[3.0, 0.0]], dtype=XP.float32),  # 1 cast
            "mp_max": XP.array([[3.0, 0.0]], dtype=XP.float32),
            "power": XP.array([[0.0, 0.0]], dtype=XP.float32),
            "res": XP.zeros((1, 2, 5), dtype=XP.float32),
            "dist": XP.array([[1.0, 1.0]], dtype=XP.float32),
            "initiative": XP.array([[10.0, 0.0]], dtype=XP.float32),
            "alive": XP.array([[True, True]]),
            "first_team": XP.array([0], dtype=XP.int32),
        }
        tables = {k: XP.asarray(v) for k, v in tables.items()}
        from combat.encounter import env as enc_env
        cfg = Config(enemies=1, spells=1, casts_per_turn=1)
        state = enc_env.initial_state(spec, tables, cfg)
        # actor 0 casts spell 0 on target 1 (enemy)
        actions = {"move": XP.array([[1, 1]], dtype=XP.int32),
                   "spell": XP.array([[0, 2]], dtype=XP.int32),
                   "target": XP.array([[1, 0]], dtype=XP.int32)}
        st2 = enc_env.step(state, actions, tables, cfg)
        # caster took 30 self damage (1 cast, 3 AP), enemy took 0 target damage
        self.assertEqual(70.0, float(st2["hp"][0, 0]))
        self.assertEqual(100.0, float(st2["hp"][0, 1]))

    def test_1017_self_heal_capped_and_uses_target_power(self):
        # self heal uses target(exec caster) power; capped by max_hp by clip.
        levels = {
            20: {"spell_id": 20, "level_id": 200,
                 "effects": [{"effect_id": 108, "dice_num": 50, "dice_side": 0, "value": 0}],
                 "critical_effects": []},
        }
        resolver = lambda sid, L=levels: [L[int(sid)]] if int(sid) in L else []
        parent = {"spell_id": 1, "level_id": 1, "ap_cost": 3, "min_range": 0, "range": 0,
                  "effects": [{"effect_id": 1017, "dice_num": 20, "dice_side": 1, "value": 0}],
                  "critical_effects": []}
        sd, selem, sh = _self_damage_pricing(parent, level_resolver=resolver)
        self.assertEqual(0.0, sd)
        self.assertEqual(50.0, sh)

        from combat.encounter.backend import XP
        tables = {
            "spell_ap": XP.array([[[3.0, 0.0], [0.0, 0.0]]], dtype=XP.float32),
            "spell_damage": XP.zeros((1, 2, 2), dtype=XP.float32),
            "spell_heal": XP.zeros((1, 2, 2), dtype=XP.float32),
            "spell_rmin": XP.zeros((1, 2, 2), dtype=XP.float32),
            "spell_rmax": XP.array([[[10.0, 0.0], [0.0, 0.0]]], dtype=XP.float32),
            "spell_element": XP.zeros((1, 2, 2), dtype=XP.int32),
            "spell_ally": XP.zeros((1, 2, 2), dtype=bool),
            "spell_self_damage": XP.zeros((1, 2, 2), dtype=XP.float32),
            "spell_self_damage_elem": XP.zeros((1, 2, 2), dtype=XP.int32),
            "spell_self_heal": XP.array([[[50.0, 0.0], [0.0, 0.0]]], dtype=XP.float32),
        }
        spec = {
            "hp": XP.array([[80.0, 100.0]], dtype=XP.float32),
            "max_hp": XP.array([[100.0, 100.0]], dtype=XP.float32),
            "ap_max": XP.array([[3.0, 0.0]], dtype=XP.float32),  # 1 cast
            "mp_max": XP.array([[3.0, 0.0]], dtype=XP.float32),
            "power": XP.array([[0.0, 100.0]], dtype=XP.float32),  # target(exec caster) has 100 power => heal doubled
            "res": XP.zeros((1, 2, 5), dtype=XP.float32),
            "dist": XP.array([[1.0, 1.0]], dtype=XP.float32),
            "initiative": XP.array([[10.0, 0.0]], dtype=XP.float32),
            "alive": XP.array([[True, True]]),
            "first_team": XP.array([0], dtype=XP.int32),
        }
        from combat.encounter import env as enc_env
        cfg = Config(enemies=1, spells=1, casts_per_turn=1)
        state = enc_env.initial_state(spec, tables, cfg)
        actions = {"move": XP.array([[1, 1]], dtype=XP.int32),
                   "spell": XP.array([[0, 2]], dtype=XP.int32),
                   "target": XP.array([[1, 0]], dtype=XP.int32)}
        st2 = enc_env.step(state, actions, tables, cfg)
        # 50 * (100+100)/100 = 100 heal, capped to max 100 (1 cast)
        self.assertEqual(100.0, float(st2["hp"][0, 0]))

    def test_2873_deferred_no_target_damage_no_self_damage(self):
        levels = {
            10: {"spell_id": 10, "level_id": 100,
                 "effects": [{"effect_id": 97, "dice_num": 99, "dice_side": 0, "value": 0}],
                 "critical_effects": []},
        }
        resolver = lambda sid, L=levels: [L[int(sid)]] if int(sid) in L else []
        parent = {"spell_id": 1, "level_id": 1,
                  "effects": [{"effect_id": 2873, "dice_num": 10, "dice_side": 1, "value": 0}],
                  "critical_effects": []}
        dmg, *_ = expected_damage(parent, level_resolver=resolver)
        sd, se, sh = _self_damage_pricing(parent, level_resolver=resolver)
        self.assertEqual(0.0, dmg)
        self.assertEqual((0.0, 0, 0.0), (sd, se, sh))
        expanded, skipped = resolve_executed_effects(parent["effects"], resolver)
        self.assertEqual(1, skipped)
        self.assertEqual([2873], [e["effect_id"] for e in expanded])


RANGE_TABLES = ("spell_range_delta", "spell_range_spell_delta",
                "spell_range_spell", "spell_range_steal",
                "spell_range_lock", "spell_range_lock_spell")


class RangeModifierTests(unittest.TestCase):
    """w48-rangeprice: range-modifier family pricing + gated emission.

    Shipped witnesses (raw `class_SpellLevels` / `spells.jsonl`):
    281 spell 2736 "Long distance" level 17933 (dice_num 2734 = Polymorphkick,
    value 10; the same level also carries 117 dice 5, gated to 0 because
    the level ships rangeCanBeBoosted False); 294 spell 2737 level 17934
    (-4 on 2734); 136 spell 505 level 3294 (dice 4, level False); 320 spell
    2078 level 11477 (dice 1/0, level True); 282 spell 9649 level 38005
    (-> 9657, lock -1); 2995 spell 10551 level 39828 (-> 51, lock +1);
    116+117 spell 9 level 41 (-2/+2 net 0, level True). Synthetic rows are
    labelled where used.
    """

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())
        cls.vocab = _mechanic_vocab()

    def cols(self, spell_id, level_id=None):
        lv = self.adapter.levels[level_id] if level_id else \
            level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return lv, mechanic_columns_jsonl(lv, self.vocab)

    def single_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return adapter, tables, lv

    def synthetic(self, boost, eid, dice_num, dice_side, value=0):
        # Labelled synthetic: one effect row, gate carried iff given.
        lv = {"effects": [{"effect_id": eid, "dice_num": dice_num,
                           "dice_side": dice_side, "value": value,
                           "duration": 1, "triggers": "I"}]}
        if boost is not None:
            lv["range_can_boost"] = boost
        return mechanic_columns_jsonl(lv, self.vocab)

    # -- classification ----------------------------------------------------
    def test_range_family_kinds_are_settled(self):
        for eid in (281, 294, 320, 282, 2995, 135):
            self.assertEqual("other", self.vocab.kind[eid], eid)
        # 116/117/136 keep their correct signed-characteristic kinds.
        self.assertEqual("stat_down", self.vocab.kind[116])
        self.assertEqual("stat_up", self.vocab.kind[117])
        self.assertEqual("stat_up", self.vocab.kind[136])

    # -- 281/294 per-spell delta --------------------------------------------
    def test_281_long_distance_prices_referenced_spell_only(self):
        _lv, got = self.cols(2736, 17933)
        self.assertEqual(10.0, got["range_spell_delta"])
        self.assertEqual(2734.0, got["range_spell"])
        # Referenced spell only: nothing lands on the caster delta. The
        # level's own 117 (dice 5) is gated to 0 -- the level ships
        # rangeCanBeBoosted False -- while the explicit per-spell delta
        # prices regardless (2734 itself is also False-shipped).
        self.assertEqual(0.0, got["range_delta"])
        self.assertEqual(0.0, got["buff_range"])

    def test_294_prices_negative_on_referenced_spell(self):
        _lv, got = self.cols(2737, 17934)
        self.assertEqual(-4.0, got["range_spell_delta"])
        self.assertEqual(2734.0, got["range_spell"])
        self.assertEqual(0.0, got["range_delta"])

    def test_281_mechanics_never_add_the_spell_id(self):
        # Labelled synthetic: dice_num is a spell ref, not a roll -- the
        # delta is `value` alone (7), never value + spell id.
        got = self.synthetic(True, 281, 9999, 0, value=7)
        self.assertEqual(7.0, got["range_spell_delta"])
        self.assertEqual(9999.0, got["range_spell"])
        got = self.synthetic(True, 294, 9999, 0, value=7)
        self.assertEqual(-7.0, got["range_spell_delta"])

    def test_281_emission_tables(self):
        _adapter, tables, _lv = self.single_tables(2736)
        self.assertEqual(10.0, float(tables["spell_range_spell_delta"][0, 0, 0]))
        self.assertEqual(2734.0, float(tables["spell_range_spell"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_range_delta"][0, 0, 0]))

    # -- caster delta + rangeCanBeBoosted gate ----------------------------
    def test_136_on_nonboostable_level_prices_zero_delta(self):
        lv, got = self.cols(505, 3294)
        self.assertFalse(lv["range_can_boost"])
        self.assertEqual(0.0, got["range_delta"])
        self.assertEqual(0.0, got["buff_range"])
        _adapter, tables, _lv = self.single_tables(505)
        self.assertEqual(0.0, float(tables["spell_range_delta"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_buff_range"][0, 0, 0]))

    def test_gate_is_explicit_false_only(self):
        # Labelled synthetic 136 dice 4/0: False gates, True and absent
        # (pre-carriage rows) price the pre-existing delta.
        self.assertEqual(0.0, self.synthetic(False, 136, 4, 0)["range_delta"])
        self.assertEqual(0.0, self.synthetic(False, 136, 4, 0)["buff_range"])
        self.assertEqual(4.0, self.synthetic(True, 136, 4, 0)["range_delta"])
        self.assertEqual(4.0, self.synthetic(None, 136, 4, 0)["range_delta"])
        self.assertEqual(4.0, self.synthetic(None, 136, 4, 0)["buff_range"])

    def test_negative_caster_family_prices_signed(self):
        # Labelled synthetic: 135 dice 2-3 EV 2.5 negative; 116 dice 2.
        self.assertEqual(-2.5, self.synthetic(True, 135, 2, 3)["range_delta"])
        self.assertEqual(-2.0, self.synthetic(True, 116, 2, 0)["range_delta"])
        # Gated negatives price 0 too (same caster-delta table).
        self.assertEqual(0.0, self.synthetic(False, 116, 2, 0)["range_delta"])

    def test_spell9_net_zero_and_buff_range_kept(self):
        # Shipped spell 9 level 41 (True): 117 +2 and 116 -2 net to a
        # zero caster delta while the positive half still signs buff_range.
        _lv, got = self.cols(9, 41)
        self.assertEqual(0.0, got["range_delta"])
        self.assertEqual(2.0, got["buff_range"])

    # -- 320 steal ----------------------------------------------------------
    def test_320_steal_prices_steal_table(self):
        _lv, got = self.cols(2078, 11477)
        self.assertEqual(1.0, got["range_steal"])
        _adapter, tables, _lv2 = self.single_tables(2078)
        self.assertEqual(1.0, float(tables["spell_range_steal"][0, 0, 0]))
        # Labelled synthetic forceMinMax EV; a False level still steals
        # (the steal is exempt from the caster-delta gate).
        self.assertEqual(1.5, self.synthetic(True, 320, 1, 2)["range_steal"])
        self.assertEqual(1.0, self.synthetic(False, 320, 1, 0)["range_steal"])

    # -- 282/2995 lock toggles ----------------------------------------------
    def test_lock_flags_round_trip(self):
        _lv, got = self.cols(9649, 38005)
        self.assertEqual(-1.0, got["range_lock"])        # 282: modifiable
        self.assertEqual(9657.0, got["range_lock_spell"])
        _adapter, tables, _lv2 = self.single_tables(9649)
        self.assertEqual(-1.0, float(tables["spell_range_lock"][0, 0, 0]))
        self.assertEqual(9657.0, float(tables["spell_range_lock_spell"][0, 0, 0]))

        _lv, got = self.cols(10551, 39828)
        self.assertEqual(1.0, got["range_lock"])         # 2995: locked
        self.assertEqual(51.0, got["range_lock_spell"])
        _adapter, tables, _lv2 = self.single_tables(10551)
        self.assertEqual(1.0, float(tables["spell_range_lock"][0, 0, 0]))
        self.assertEqual(51.0, float(tables["spell_range_lock_spell"][0, 0, 0]))

    # -- carriage: load_graph backfill + spell rows --------------------------
    def test_load_graph_backfills_range_can_boost(self):
        self.assertFalse(self.adapter.levels[17933]["range_can_boost"])
        self.assertTrue(self.adapter.levels[11477]["range_can_boost"])
        self.assertTrue(self.adapter.levels[41]["range_can_boost"])

    def test_spell_rows_carry_range_can_boost(self):
        # Mech-gated carriage: pricing runs on a mech_tables=True adapter
        # (the shared setUpClass adapter is legacy-mode and its rows carry
        # no range keys at all -- see the off-mode test below).
        adapter = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        rows = {r["spell_id"]: r for r in
                adapter._rows_for_spell_ids([2736, 2078], 1)}
        self.assertEqual(0.0, rows[2736]["range_can_boost"])
        self.assertEqual(1.0, rows[2078]["range_can_boost"])
        self.assertEqual(10.0, rows[2736]["range_spell_delta"])

    def test_touch_slot_carries_gate_and_amounts(self):
        # Labelled synthetic Touch rows (raw camelCase convention) on a
        # constructor-less instance, the suite's slot() purity pattern.
        from combat.encounter.touch_source import TouchData
        data = TouchData.__new__(TouchData)
        data.monsters = {}

        def lvl(spell_id, boost_key, boost, eid, dice_num, value):
            return {"spellId": spell_id, "apCost": 3, "minRange": 0,
                    "range": 0, boost_key: boost, "minPlayerLevel": 1,
                    "effects": [{"effectId": eid, "diceNum": dice_num,
                                 "diceSide": 0, "value": value,
                                 "duration": 1, "targetMask": "C",
                                 "triggers": "I"}]}

        row = data.slot(lvl(2736, "rangeCanBeBoosted", True, 281, 2734, 10))
        self.assertIsNotNone(row)
        self.assertEqual(1.0, row["range_can_boost"])
        self.assertEqual(10.0, row["range_spell_delta"])
        self.assertEqual(2734.0, row["range_spell"])
        self.assertTrue(row["ally"])

        gated = data.slot(lvl(505, "rangeCanBeBoosted", False, 136, 4, 0))
        self.assertIsNotNone(gated)   # retained by id, delta gated to 0
        self.assertEqual(0.0, gated["range_can_boost"])
        self.assertEqual(0.0, gated["range_delta"])
        self.assertEqual(0.0, gated["buff_range"])

    # -- legacy: mech_tables=False bit-identical ----------------------------
    def test_mech_tables_false_omits_range_tables(self):
        _adapter, off, _lv = self.single_tables(2736, mech_tables=False)
        _adapter, on, _lv = self.single_tables(2736, mech_tables=True)
        for key in RANGE_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        for key, value in off.items():
            if key == "spell_ally":
                continue    # the documented on-mode flip, asserted below
            self.assertEqual(value.tolist(), on[key].tolist(), key)
        # Pure range row (damage/heal 0, mask C): on-mode flips ally via
        # `_apply_range_columns`, exactly the buff/shield flip class. Off
        # keeps the legacy False, so legacy output is bit-identical.
        self.assertEqual([[[False]]], off["spell_ally"].tolist())
        self.assertEqual([[[True]]], on["spell_ally"].tolist())

    def test_mech_tables_false_rows_carry_no_range_keys(self):
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = {r["spell_id"]: r
               for r in off._rows_for_spell_ids([2736, 2078], 1)}[2736]
        for key in ("range_delta", "range_spell_delta", "range_spell",
                    "range_steal", "range_lock", "range_lock_spell",
                    "range_can_boost"):
            self.assertNotIn(key, row)


TELEZONE_TABLES = ("spell_teleport_kind", "spell_teleport_ref",
                   "spell_swap", "spell_carry", "spell_throw",
                   "spell_zone_kind", "spell_zone_radius",
                   "spell_zone_damage", "spell_zone_spell",
                   "spell_zone_endturn", "spell_zone_duration",
                   "spell_zone_elem")


class TelezoneTests(unittest.TestCase):
    """w49-telezones: teleport/swap/carry/throw/zone pricing + gated emission.

    Shipped witnesses (spells.jsonl / class_Effects): teleport 4 spell 11
    lv51 (dice 3); 1106 spell 2077 lv11471; 1105 spell 2082 lv11501;
    1100 spell 3161 lv19696; 1099 spell 3160 lv19690 (pure); 2949 spell
    7526 lv37537 (zone `;345`); swap 8 spell 319 lv1591; carry 50 +
    throw 51 spell 6991 lv30826; throw-only spell 3149 lv19640; trap 400
    spell 65 lv321 (-> payload 4156 grade 1, zone `X`); glyph 401 spell
    298 lv1486 (-> 294 grade 1, zone `C3,0,0`); glyph 402 spell 476
    lv2378 (-> 349 grade 4); glyph 1091 spell 13 lv61 (three spawns,
    payloads 8255/8257/8259 grade 1); bomb 1009 spell 2778 lv18159;
    bomb-count 1190 spell 4348 lv22431 (dice 17), 1191 spell 4403
    lv22505 (pure, dice 1); trigger-traps 1025 spell 2816 lv18438
    (pure); dissipate-glyphs 2018 spell 422 lv2108; aura spell 13579
    lv44383 (3057+3059 over its own damage/shield lines). Synthetic
    rows are labelled where used.
    """

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())
        cls.vocab = _mechanic_vocab()
        # staticmethod: a bare function class attribute would bind `self`
        # on access and arrive at resolvers as a spurious first argument.
        cls.resolver = staticmethod(_level_resolver_for(cls.adapter.levels))

    def cols(self, spell_id, level_id=None, resolver=False):
        lv = self.adapter.levels[level_id] if level_id else \
            level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        res = self.resolver if resolver else None
        return lv, mechanic_columns_jsonl(lv, self.vocab, level_resolver=res)

    def single_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return adapter, tables, lv

    def synthetic(self, effects):
        # Labelled synthetic: bare effect rows through the jsonl pricer.
        return mechanic_columns_jsonl({"effects": effects}, self.vocab)

    # -- classification ----------------------------------------------------
    def test_telezone_family_kinds_are_settled(self):
        for eid in (50, 51, 1009, 1025, 1026, 1190, 1191, 2018, 2019,
                    3055, 3057, 3059, 3061, 3063, 3065, 3067, 3069,
                    3073, 3075, 3079):
            self.assertEqual("other", self.vocab.kind[eid], eid)
        # Existing labels kept: 400 stays in the KINDS glyph lump (the
        # zone_kind code separates trap from glyph), teleport/swap keep
        # theirs.
        for eid in (400, 401, 402, 1091):
            self.assertEqual("glyph", self.vocab.kind[eid], eid)
        for eid in (4, 1106, 1105, 1100, 1099, 2949):
            self.assertEqual("teleport", self.vocab.kind[eid], eid)
        self.assertEqual("swap", self.vocab.kind[8])
        # No KINDS widening: the new distinctions ride physics codes.
        for name in ("carry", "throw", "trap", "bomb", "aura", "dissipate"):
            self.assertNotIn(name, KINDS)

    # -- teleport variants --------------------------------------------------
    def test_teleport_variant_kinds_and_refs(self):
        for sid, lid, kind, ref in ((11, 51, 1.0, 3.0),
                                    (2077, 11471, 2.0, 0.0),
                                    (2082, 11501, 3.0, 0.0),
                                    (3161, 19696, 4.0, 0.0),
                                    (3160, 19690, 5.0, 0.0),
                                    (7526, 37537, 6.0, 345.0)):
            with self.subTest(spell_id=sid):
                _lv, got = self.cols(sid, lid)
                self.assertEqual(kind, got["teleport_kind"])
                self.assertEqual(ref, got["teleport_ref"])
                self.assertEqual(0.0, got["swap"])

    def test_teleport_synthetic_refs(self):
        # Labelled synthetic: 4's dice payload verbatim (incl. the
        # shipped 63 sentinel), 2949's `;NNN` cell over its dice follies.
        got = self.synthetic([{"effect_id": 4, "dice_num": 63, "dice_side": 0,
                               "value": 0, "duration": 0, "zone": "P"}])
        self.assertEqual((1.0, 63.0), (got["teleport_kind"], got["teleport_ref"]))
        got = self.synthetic([{"effect_id": 2949, "dice_num": 0, "dice_side": 0,
                               "value": 0, "duration": 0, "zone": ";345"}])
        self.assertEqual((6.0, 345.0), (got["teleport_kind"], got["teleport_ref"]))

    def test_teleport_emission_tables(self):
        _adapter, tables, _lv = self.single_tables(3160)
        self.assertEqual(5.0, float(tables["spell_teleport_kind"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_teleport_ref"][0, 0, 0]))
        _adapter, tables, _lv = self.single_tables(11)
        self.assertEqual(1.0, float(tables["spell_teleport_kind"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_teleport_ref"][0, 0, 0]))
        # Spell 11 lv51 also carries 1026 (trigger glyphs): the zone
        # slot prices it independently of the teleport slot.
        self.assertEqual(5.0, float(tables["spell_zone_kind"][0, 0, 0]))

    # -- swap / carry / throw ----------------------------------------------
    def test_swap_carry_throw_flags(self):
        _lv, got = self.cols(319, 1591)
        self.assertEqual(1.0, got["swap"])
        _lv, got = self.cols(6991, 30826)
        self.assertEqual(1.0, got["carry"])
        self.assertEqual(1.0, got["throw"])
        _lv, got = self.cols(3149, 19640)
        self.assertEqual(1.0, got["throw"])
        self.assertEqual(0.0, got["carry"])

    def test_throw_emission_and_retention(self):
        _adapter, tables, _lv = self.single_tables(3149)
        self.assertEqual(1.0, float(tables["spell_throw"][0, 0, 0]))
        self.assertEqual(0.0, float(tables["spell_carry"][0, 0, 0]))
        # Labelled synthetic: pure throw/carry levels retain by id.
        for eid in (51, 50):
            level = {"effects": [{"effect_id": eid, "dice_num": 0,
                                  "dice_side": 0, "value": 0, "duration": 0}]}
            self.assertTrue(_spell_conditions(level, self.vocab), eid)

    def test_swap_emission(self):
        _adapter, tables, _lv = self.single_tables(319)
        self.assertEqual(1.0, float(tables["spell_swap"][0, 0, 0]))

    # -- trap / glyph spawn pricing -----------------------------------------
    def test_trap_400_payload_damage(self):
        # Payload spell 4156 grade 1 (lv21834): fire dice 13-15 and
        # 15-17, dominant tier 16 -- the 1160 exec rider inlines no
        # further damage line; zone `X` is the bare-shape size 1.
        _lv, got = self.cols(65, 321, resolver=True)
        self.assertEqual(1.0, got["zone_kind"])
        self.assertEqual(1.0, got["zone_radius"])
        self.assertEqual(4156.0, got["zone_spell"])
        self.assertEqual(16.0, got["zone_damage"])
        # Trap timing columns: not an ENDTURN row, placement duration
        # 0 verbatim, payload 4156 dominant element fire (2).
        self.assertEqual((0.0, 0.0, 2.0),
                         (got["zone_endturn"], got["zone_duration"],
                          got["zone_elem"]))
        # Without a resolver the spawn still prices kind/radius/ref,
        # damage 0 (the no-guessed-die rule).
        _lv, got = self.cols(65, 321)
        self.assertEqual(0.0, got["zone_damage"])
        self.assertEqual(4156.0, got["zone_spell"])

    def test_glyph_payloads_price_through_grade_rank(self):
        # 401 spell 298 -> 294 grade 1 lv1466: neutral 26-50, EV 38.
        _lv, got = self.cols(298, 1486, resolver=True)
        self.assertEqual((2.0, 3.0, 294.0, 38.0),
                         (got["zone_kind"], got["zone_radius"],
                          got["zone_spell"], got["zone_damage"]))
        # 401: not ENDTURN, placement duration 3 verbatim, payload
        # 294 dominant element neutral (0).
        self.assertEqual((0.0, 3.0, 0.0),
                         (got["zone_endturn"], got["zone_duration"],
                          got["zone_elem"]))
        # 402 spell 476 lv2378 -> 349 grade 4 (dice_side 4): rank-4
        # payload level prices 15.5 dominant EV.
        _lv, got = self.cols(476, 2378, resolver=True)
        self.assertEqual((2.0, 349.0, 15.5),
                         (got["zone_kind"], got["zone_spell"],
                          got["zone_damage"]))
        # 402 is the ENDTURN family: placement duration 2 verbatim,
        # payload 349 grade-4 dominant element air (4: effect 98).
        self.assertEqual((1.0, 2.0, 4.0),
                         (got["zone_endturn"], got["zone_duration"],
                          got["zone_elem"]))
        # 1091 spell 13 lv61 places three glyphs: kind/ref/radius are
        # the last row's slot (8259, zone `P`), damage sums the three
        # payloads (non-damage 1172/753 lines price 0).
        _lv, got = self.cols(13, 61, resolver=True)
        self.assertEqual((2.0, 0.0, 8259.0, 0.0),
                         (got["zone_kind"], got["zone_radius"],
                          got["zone_spell"], got["zone_damage"]))
        # 1091 is not in the 402 ENDTURN family; the winning (last)
        # row's duration is 1 and its payload prices no damage.
        self.assertEqual((0.0, 1.0, 0.0),
                         (got["zone_endturn"], got["zone_duration"],
                          got["zone_elem"]))
        # Permanent placement rows keep -1 verbatim (the lossy
        # mechanic-max `duration` would floor it to 0): shipped 402
        # spell 947 lv5201 carries duration -1.
        _lv, got = self.cols(947, 5201)
        self.assertEqual((2.0, 1.0, -1.0),
                         (got["zone_kind"], got["zone_endturn"],
                          got["zone_duration"]))

    def test_zone_emission_tables(self):
        _adapter, tables, _lv = self.single_tables(65)
        self.assertEqual(1.0, float(tables["spell_zone_kind"][0, 0, 0]))
        self.assertEqual(1.0, float(tables["spell_zone_radius"][0, 0, 0]))
        self.assertEqual(16.0, float(tables["spell_zone_damage"][0, 0, 0]))
        self.assertEqual(4156.0, float(tables["spell_zone_spell"][0, 0, 0]))
        self.assertEqual((0.0, 0.0, 2.0),
                         (float(tables["spell_zone_endturn"][0, 0, 0]),
                          float(tables["spell_zone_duration"][0, 0, 0]),
                          float(tables["spell_zone_elem"][0, 0, 0])))
        _adapter, tables, _lv = self.single_tables(298)
        self.assertEqual(2.0, float(tables["spell_zone_kind"][0, 0, 0]))
        self.assertEqual(3.0, float(tables["spell_zone_radius"][0, 0, 0]))
        self.assertEqual(38.0, float(tables["spell_zone_damage"][0, 0, 0]))
        self.assertEqual(294.0, float(tables["spell_zone_spell"][0, 0, 0]))
        self.assertEqual((0.0, 3.0, 0.0),
                         (float(tables["spell_zone_endturn"][0, 0, 0]),
                          float(tables["spell_zone_duration"][0, 0, 0]),
                          float(tables["spell_zone_elem"][0, 0, 0])))
        # 402 emission: ENDTURN flag set, duration 2, payload air (4).
        _adapter, tables, _lv = self.single_tables(476)
        self.assertEqual((1.0, 2.0, 4.0),
                         (float(tables["spell_zone_endturn"][0, 0, 0]),
                          float(tables["spell_zone_duration"][0, 0, 0]),
                          float(tables["spell_zone_elem"][0, 0, 0])))

    def test_zone_radius_first_token_rule(self):
        # Labelled synthetic zone strings (mechanics.zone_radius_of):
        # sized shapes carry their first integer verbatim, bare shapes
        # 1, point/specific-cell/empty 0. No decode is invented.
        from combat.encounter.mechanics import zone_radius_of
        for zone, want in (("C3,0,0", 3.0), ("X1,1", 1.0), ("P", 0.0),
                           (";345", 0.0), ("X", 1.0), ("C", 1.0),
                           ("C63", 63.0), ("", 0.0), ("C2,2", 2.0)):
            self.assertEqual(want, zone_radius_of({"zone": zone}), zone)
        # Raw D2O spelling rides `rawZone`.
        self.assertEqual(3.0, zone_radius_of({"rawZone": "C3,0,0"}))

    # -- bomb ops / triggers / dissipate -------------------------------------
    def test_bomb_ops_pricing(self):
        _lv, got = self.cols(2778, 18159)
        self.assertEqual(3.0, got["zone_kind"])     # 1009 activate
        self.assertEqual(0.0, got["zone_spell"])
        self.assertEqual(0.0, got["zone_damage"])
        _lv, got = self.cols(4348, 22431)
        self.assertEqual(3.0, got["zone_kind"])     # 1190
        self.assertEqual(17.0, got["bomb_count"])
        _lv, got = self.cols(4403, 22505)
        self.assertEqual(3.0, got["zone_kind"])     # 1191
        self.assertEqual(-1.0, got["bomb_count"])
        # Labelled synthetic forceMinMax count EV: dice 3-5 signed.
        got = self.synthetic([{"effect_id": 1191, "dice_num": 3,
                               "dice_side": 5, "value": 0, "duration": -1}])
        self.assertEqual(-4.0, got["bomb_count"])

    def test_trigger_and_dissipate_kinds(self):
        _lv, got = self.cols(2816, 18438)
        self.assertEqual((4.0, 2.0), (got["zone_kind"], got["zone_radius"]))
        _adapter, tables, _lv = self.single_tables(2816)
        self.assertEqual(4.0, float(tables["spell_zone_kind"][0, 0, 0]))
        _lv, got = self.cols(422, 2108)
        self.assertEqual(6.0, got["zone_kind"])     # 2018 dissipate glyphs
        # Labelled synthetic: shipped 2019 (spell 12615 lv43064) rides
        # beside a 1091 spawn, whose last-wins slot prices glyph -- the
        # dissipate code prices on the 2019 row alone.
        got = self.synthetic([{"effect_id": 2019, "dice_num": 0,
                               "dice_side": 0, "value": 0, "duration": 0,
                               "zone": "P"}])
        self.assertEqual(7.0, got["zone_kind"])
        got = self.synthetic([{"effect_id": 1026, "dice_num": 0,
                               "dice_side": 0, "value": 0, "duration": 0,
                               "zone": "P"}])
        self.assertEqual(5.0, got["zone_kind"])

    # -- aura: settled + retained, tables emit under mech_tables ----------
    def test_aura_flag_row_only_no_table(self):
        _lv, got = self.cols(13579, 44383)
        self.assertEqual(1.0, got["aura"])
        self.assertEqual(0.0, got["zone_kind"])
        _adapter, tables, _lv = self.single_tables(13579)
        # w49-auraemission: the aura family now emits tables (see
        # AuraEmissionTests below); the telezone flag stays carriage.
        self.assertIn("spell_aura_kind", tables)
        self.assertIn("spell_aura_ring_dmg", tables)
        self.assertNotIn("spell_bomb_count", tables)
        for key in TELEZONE_TABLES:
            self.assertIn(key, tables)
            self.assertEqual(0.0, float(tables[key][0, 0, 0]), key)
        # Row carriage survives on the priced row beside the tables.
        on = FightAdapter(Config(spells=4, enemies=1), mech_tables=True)
        rows = {r["spell_id"]: r for r in
                on._rows_for_spell_ids([13579, 4403], 1)}
        self.assertEqual(1.0, rows[13579]["aura"])
        self.assertEqual(-1.0, rows[4403]["bomb_count"])
        self.assertEqual(3.0, rows[4403]["zone_kind"])

    # -- touch retention ------------------------------------------------------
    def test_touch_slot_retains_telezone_only_rows(self):
        # Labelled synthetic Touch rows (raw camelCase, constructor-less
        # instance -- the suite's slot() purity pattern). Pure
        # throw/bomb/dissipate/aura casts carry no damage/heal line:
        # retained labelled unpriced instead of dropped.
        from combat.encounter.touch_source import TouchData
        data = TouchData.__new__(TouchData)
        data.monsters = {}

        def lvl(eid, dice_num=0, dice_side=0, value=0):
            return {"spellId": 999, "apCost": 3, "minRange": 0, "range": 0,
                    "minPlayerLevel": 1,
                    "effects": [{"effectId": eid, "diceNum": dice_num,
                                 "diceSide": dice_side, "value": value,
                                 "duration": 0, "targetMask": "a,A",
                                 "triggers": "I"}]}

        row = data.slot(lvl(51))
        self.assertIsNotNone(row)
        self.assertEqual(1.0, row["throw"])
        self.assertIn("throw", row["mechanics"])
        self.assertIn("throw", row["unmodelled"])

        row = data.slot(lvl(1009))
        self.assertIsNotNone(row)
        self.assertEqual(3.0, row["zone_kind"])
        self.assertIn("bomb", row["unmodelled"])

        row = data.slot(lvl(2019))
        self.assertIsNotNone(row)
        self.assertEqual(7.0, row["zone_kind"])

        row = data.slot(lvl(3057, dice_num=4, dice_side=5, value=6682469))
        self.assertIsNotNone(row)
        self.assertEqual(1.0, row["aura"])

        row = data.slot(lvl(1191, dice_num=1))
        self.assertIsNotNone(row)
        self.assertEqual(-1.0, row["bomb_count"])

        # Glyph spawn on the Touch NdS path: kind/ref ride, payload
        # damage prices 0 (no resolver -- NdS must not feed the port).
        row = data.slot(lvl(401, dice_num=294, dice_side=1, value=16777215))
        self.assertIsNotNone(row)
        self.assertEqual(2.0, row["zone_kind"])
        self.assertEqual(294.0, row["zone_spell"])
        self.assertEqual(0.0, row["zone_damage"])

    # -- legacy: mech_tables=False bit-identical -----------------------------
    def test_mech_tables_false_omits_telezone_tables(self):
        _adapter, off, _lv = self.single_tables(65, mech_tables=False)
        _adapter, on, _lv = self.single_tables(65, mech_tables=True)
        for key in TELEZONE_TABLES:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
        # No ally flip in this family (masks land both sides), so every
        # legacy key -- ally included -- is identical on/off.
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_mech_tables_false_rows_carry_no_telezone_keys(self):
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = {r["spell_id"]: r
               for r in off._rows_for_spell_ids([65, 3160, 3149], 1)}[65]
        for key in ("teleport_kind", "teleport_ref", "swap", "carry",
                    "throw", "zone_kind", "zone_radius", "zone_damage",
                    "zone_spell", "zone_endturn", "zone_duration",
                 "zone_elem", "bomb_count", "aura",
                    "aura_kind", "aura_radius", "aura_delta", "aura_elem",
                    "aura_spell", "aura_duration", "aura_stride",
                    "aura_blocks", "aura_ring_dmg", "aura_ring_heal"):
            self.assertNotIn(key, row)


AURA_TABLES_EMIT = ("spell_aura_kind", "spell_aura_radius",
                    "spell_aura_delta", "spell_aura_elem",
                    "spell_aura_spell", "spell_aura_duration",
                    "spell_aura_stride", "spell_aura_blocks",
                    "spell_aura_ring_dmg", "spell_aura_ring_heal")


class AuraEmissionTests(unittest.TestCase):
    """w49-auraemission: Living Aura emission from shipped spell rows.

    Witnesses read off spells.jsonl (3057 spawn 13579 level 44383:
    3059 zone C4 / dice 5 / value 2, so p = 1+4+5*b -- s[5] is effect
    98 dice 8, s[10] is effect 1040 dice 55; 13583 carries effect 96
    dice 8 and heal 3013 dice 8 at the same positions). The
    Bellaphone breed book (breeds.jsonl id 21) carries no 3055/3057
    spawn at any level -- verified below against the loaded graph --
    only resize/element/detach/reset/trigger/push/pull ops, so the
    nonzero ring witness is a shipped spawn (13579, the env AURA
    block's own example) and the breed rows pin their op scalars.
    """

    # breeds.jsonl id 21 "Bellaphone Aura" spell book.
    BELLA_SPELLS = [13871, 13873, 13877, 13875, 13553, 13561, 13379,
                    13575, 13551, 13559, 13371, 13555, 13563, 13547,
                    13573, 13841, 13769, 13571, 13771, 13767, 13569,
                    13335]

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config(spells=4, enemies=1),
                                   mech_tables=True)
        cls.vocab = _mechanic_vocab()

    def cols(self, spell_id, level_id=None, **kw):
        lv = self.adapter.levels[level_id] if level_id else \
            level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return lv, mechanic_columns_jsonl(lv, self.vocab, **kw)

    def single_player_tables(self, spell_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = level_for(adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        sp = {"id": spell_id, "spell_level_id": lv["level_id"],
              "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
              "range": lv.get("range")}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [spell_id]})
        self.assertEqual([spell_id], slots[0])
        return tables

    def test_spawn_13579_scalars_and_ring_witness(self):
        _lv, got = self.cols(13579, 44383)
        self.assertEqual(1.0, got["aura"])
        self.assertEqual((1.0, 4.0, 5.0, 2.0, 0.0, 4.0, 0.0, 0.0),
                         (got["aura_kind"], got["aura_radius"],
                          got["aura_stride"], got["aura_blocks"],
                          got["aura_delta"], got["aura_elem"],
                          got["aura_spell"], got["aura_duration"]))
        # p=5 damage EV 8 (98 fixed 8), p=10 shield EV 55 -- nonzero
        # witnesses, every other position zero.
        self.assertEqual([0.0] * 5 + [8.0] + [0.0] * 7,
                         got["aura_ring_dmg"])
        self.assertEqual([0.0] * 10 + [55.0] + [0.0] * 2,
                         got["aura_ring_heal"])

    def test_spawn_13583_heal_payload_witness(self):
        _lv, got = self.cols(13583)
        self.assertEqual(3.0, got["aura_elem"])  # water badge 1335
        self.assertEqual(8.0, got["aura_ring_dmg"][5])
        # Heal payload 3013 (best element) at p=10 prices its dice EV.
        self.assertEqual(8.0, got["aura_ring_heal"][10])
        self.assertEqual(13, len(got["aura_ring_dmg"]))

    def test_spawn_3055_fire_elem_from_payload_blocks_zero(self):
        # 13683 carries no element badge; its damage lines are 99
        # (fire, idx 2). blocks (3059 value) is 0, so the ring stays
        # zero even though a p for b=0 would exist.
        _lv, got = self.cols(13683)
        self.assertEqual((1.0, 5.0, 5.0, 0.0, 2.0),
                         (got["aura_kind"], got["aura_radius"],
                          got["aura_stride"], got["aura_blocks"],
                          got["aura_elem"]))
        self.assertTrue(all(v == 0.0 for v in got["aura_ring_dmg"]
                            + got["aura_ring_heal"]))

    def test_bellaphone_breed_ops_and_no_spawn_in_book(self):
        bella = set(self.BELLA_SPELLS)
        for lv in self.adapter.levels.values():
            if lv.get("spell_id") in bella:
                ids = {int(e.get("effect_id") or -1)
                       for e in (lv.get("effects") or [])}
                self.assertFalse(ids & {3055, 3057, 3059}, lv["spell_id"])
        _lv, got = self.cols(13877)   # Aura Expansion: 3061 resize +1
        self.assertEqual((2.0, 1.0), (got["aura_kind"], got["aura_delta"]))
        _lv, got = self.cols(13841)   # Vocal Exercises: 3067 reset
        self.assertEqual(5.0, got["aura_kind"])
        _lv, got = self.cols(13767)   # Wrath: 3073 push-out
        self.assertEqual(7.0, got["aura_kind"])
        # 13573 carries 3069 then 3065: last kind-op wins (4 detach),
        # duration rides the winning row verbatim (2).
        _lv, got = self.cols(13573)
        self.assertEqual((4.0, 2.0),
                         (got["aura_kind"], got["aura_duration"]))

    def test_element_change_3063(self):
        _lv, got = self.cols(13643)   # 3063 dice 1 -> earth (idx 1)
        self.assertEqual((3.0, 1.0),
                         (got["aura_kind"], got["aura_elem"]))

    def test_shield_pct_ring_needs_caster_ctx(self):
        # 13861: p=10 is 2849 (% of caster level shield, dice 12).
        _lv, got = self.cols(13861)
        self.assertEqual(0.0, got["aura_ring_heal"][10])
        _lv, got = self.cols(13861, caster_level=200)
        self.assertEqual(24.0, got["aura_ring_heal"][10])

    def test_mech_tables_carry_aura_and_legacy_absence(self):
        on = self.single_player_tables(13579, mech_tables=True)
        off = self.single_player_tables(13579, mech_tables=False)
        for key in AURA_TABLES_EMIT:
            self.assertIn(key, on, key)
            self.assertNotIn(key, off, key)
        for key in AURA_TABLES_EMIT[:8]:
            self.assertEqual((1, 1, 1), on[key].shape, key)
            self.assertEqual(np.float32, on[key].dtype, key)
        self.assertEqual((1, 1, 1, 13), on["spell_aura_ring_dmg"].shape)
        self.assertEqual((1, 1, 1, 13), on["spell_aura_ring_heal"].shape)
        self.assertEqual(1.0, float(on["spell_aura_kind"][0, 0, 0]))
        self.assertEqual(4.0, float(on["spell_aura_radius"][0, 0, 0]))
        self.assertEqual(4.0, float(on["spell_aura_elem"][0, 0, 0]))
        self.assertEqual(8.0, float(on["spell_aura_ring_dmg"][0, 0, 0, 5]))
        self.assertEqual(55.0,
                         float(on["spell_aura_ring_heal"][0, 0, 0, 10]))
        # Legacy bit-identical: every mech-off key is unchanged on.
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_rows_carry_no_aura_keys_when_mech_off(self):
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = off._rows_for_spell_ids([13579], 1)[0]
        for key in ("aura_kind", "aura_radius", "aura_delta", "aura_elem",
                    "aura_spell", "aura_duration", "aura_stride",
                    "aura_blocks", "aura_ring_dmg", "aura_ring_heal"):
            self.assertNotIn(key, row)
        on_row = self.adapter._rows_for_spell_ids([13579], 1)[0]
        self.assertEqual(13, len(on_row["aura_ring_dmg"]))
        self.assertEqual(8.0, on_row["aura_ring_dmg"][5])
        self.assertEqual(55.0, on_row["aura_ring_heal"][10])


GRID_ALIGN_TABLES_NEW = ("spell_test_los", "spell_cast_in_line",
                         "spell_cast_in_diagonal", "spell_range_can_boost")


class GridAlignEmissionTests(unittest.TestCase):
    """w49-s2a: grid-alignment + range-boost-gate emission.

    Grid-align values are the level row's own cast-geometry facts
    (graph `need_los`/`cast_in_line`/`cast_in_diagonal`, raw
    `castTestLos`/`castInLine`/`castInDiagonal` -- the same fields
    `encode_level` types into los/line/diagonal). Shipped witnesses:
    spell 684 level 2968 (need_los True, cast_in_line False,
    cast_in_diagonal True -- the diagonal rarity, 194 of 21656 shipped
    levels); spell 66 level 326 (line only); spell 282 level 1406
    (los only). `spell_range_can_boost` mirrors the row carriage in
    `_apply_range_columns`: 0.0 only on an explicit False.
    """

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())

    def level_tables(self, level_id, mech_tables=True):
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=mech_tables)
        lv = adapter.levels[level_id]
        sp = {"id": lv["spell_id"], "spell_level_id": level_id}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _grades = adapter.build(
            fighters, [sp], pins={0: [lv["spell_id"]]})
        self.assertEqual([lv["spell_id"]], slots[0])
        return adapter, lv, tables

    def grid_of(self, tables):
        return (float(tables["spell_test_los"][0, 0, 0]),
                float(tables["spell_cast_in_line"][0, 0, 0]),
                float(tables["spell_cast_in_diagonal"][0, 0, 0]))

    # -- shipped witnesses --------------------------------------------------
    def test_diagonal_witness_684_level_2968(self):
        _adapter, lv, tables = self.level_tables(2968)
        self.assertEqual(684, lv["spell_id"])
        self.assertEqual((True, False, True),
                         (lv["need_los"], lv["cast_in_line"],
                          lv["cast_in_diagonal"]))
        self.assertEqual((1.0, 0.0, 1.0), self.grid_of(tables))

    def test_line_and_los_witnesses(self):
        _adapter, _lv, tables = self.level_tables(326)
        self.assertEqual((0.0, 1.0, 0.0), self.grid_of(tables))
        _adapter, _lv, tables = self.level_tables(1406)
        self.assertEqual((1.0, 0.0, 0.0), self.grid_of(tables))

    def test_grid_values_match_priced_columns(self):
        # The tables carry exactly what the producers price off the row.
        for level_id in (2968, 326, 1406, 1006):
            with self.subTest(level_id=level_id):
                _adapter, lv, tables = self.level_tables(level_id)
                cols = mechanic_columns_jsonl(lv, _mechanic_vocab())
                self.assertEqual(
                    (cols["test_los"], cols["cast_in_line"],
                     cols["cast_in_diagonal"]),
                    self.grid_of(tables))

    # -- producers: raw camel / graph snake / typed record ------------------
    def test_mechanic_columns_reads_raw_camel_fields(self):
        level = {"effects": [], "castTestLos": True, "castInLine": False,
                 "castInDiagonal": True}
        cols = mechanic_columns(level, MechanicVocabulary({}))
        self.assertEqual((1.0, 0.0, 1.0),
                         (cols["test_los"], cols["cast_in_line"],
                          cols["cast_in_diagonal"]))

    def test_columns_from_record_reads_typed_record(self):
        from combat.encounter.mechanics import columns_from_record
        rec = {"kinds": [], "amounts": [], "los": True, "line": True,
               "diagonal": False}
        cols = columns_from_record(rec)
        self.assertEqual((1.0, 1.0, 0.0),
                         (cols["test_los"], cols["cast_in_line"],
                          cols["cast_in_diagonal"]))
        # Level-shaped record: raw spellings win when present.
        rec = {"kinds": [], "amounts": [], "castTestLos": True,
               "castInDiagonal": True}
        cols = columns_from_record(rec)
        self.assertEqual((1.0, 0.0, 1.0),
                         (cols["test_los"], cols["cast_in_line"],
                          cols["cast_in_diagonal"]))

    def test_fixture_row_camel_fields_flow_through_build(self):
        # Labelled synthetic fixture row carrying the raw spellings:
        # build tables must match the fixture exactly.
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=True)
        lv = {"level_id": 990000001, "spell_id": 424242,
              "min_player_level": 0, "ap_cost": 3, "min_range": 1,
              "range": 4, "castTestLos": True, "castInLine": True,
              "castInDiagonal": True,
              "effects": [{"effect_id": 100, "dice_num": 5, "dice_side": 5,
                           "value": 0, "duration": 0}]}
        adapter.levels[990000001] = lv
        sp = {"id": 424242, "spell_level_id": 990000001}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _g = adapter.build(fighters, [sp],
                                                 pins={0: [424242]})
        self.assertEqual([424242], slots[0])
        self.assertEqual((1.0, 1.0, 1.0), self.grid_of(tables))
        # The fixture carries no range_can_boost: absent gates nothing.
        self.assertEqual(1.0, float(tables["spell_range_can_boost"][0, 0, 0]))

    # -- can_boost gate: explicit False / absent / True ---------------------
    def test_can_boost_explicit_false_and_true_shipped(self):
        _adapter, lv, tables = self.level_tables(17933)
        self.assertFalse(lv["range_can_boost"])
        self.assertEqual(0.0, float(tables["spell_range_can_boost"][0, 0, 0]))
        _adapter, lv, tables = self.level_tables(11477)
        self.assertTrue(lv["range_can_boost"])
        self.assertEqual(1.0, float(tables["spell_range_can_boost"][0, 0, 0]))

    def test_can_boost_absent_row_defaults_boostable(self):
        # A fallback row (no level resolved, no carriage at all) reads
        # boostable through the table default, never gated.
        adapter = FightAdapter(Config(spells=1, enemies=0),
                               mech_tables=True)
        sp = {"id": 999999, "ap_cost": 2, "min_range": 1, "range": 4,
              "spell_level_id": None}
        fighters = [{"id": 1, "is_me": True, "name": "me", "hp": 200,
                     "ap": 6, "mp": 3, "cell": 0}]
        _spec, tables, slots, _g = adapter.build(fighters, [sp],
                                                 pins={0: [999999]})
        self.assertEqual([999999], slots[0])
        self.assertEqual(1.0, float(tables["spell_range_can_boost"][0, 0, 0]))
        self.assertEqual((0.0, 0.0, 0.0), self.grid_of(tables))

    # -- legacy: mech_tables=False key set + values unchanged ---------------
    def test_mech_tables_false_omits_grid_and_can_boost(self):
        # Spell 202 (level 1006): no tick split and no ally flip, so
        # every legacy key must be value-identical on/off.
        _adapter, _lv, off = self.level_tables(1006, mech_tables=False)
        _adapter, _lv, on = self.level_tables(1006, mech_tables=True)
        for key in GRID_ALIGN_TABLES_NEW:
            self.assertNotIn(key, off)
            self.assertIn(key, on)
            self.assertEqual((1, 1, 1), on[key].shape)
        for key, value in off.items():
            self.assertEqual(value.tolist(), on[key].tolist(), key)

    def test_mech_tables_false_rows_carry_no_grid_keys(self):
        off = FightAdapter(Config(spells=4, enemies=1), mech_tables=False)
        row = {r["spell_id"]: r
               for r in off._rows_for_spell_ids([66, 684], 1)}[66]
        for key in ("test_los", "cast_in_line", "cast_in_diagonal"):
            self.assertNotIn(key, row)

    # -- registrations: plan_value serving + build_dataset corpus ----------
    def test_plan_value_registers_wave2_keys_wide_only(self):
        from combat.plan_value import LEGACY_LAYOUT, table_keys_for_layout
        wide = table_keys_for_layout("mech")
        for key in GRID_ALIGN_TABLES_NEW + (
                "spell_range_delta", "spell_range_spell_delta",
                "spell_range_spell", "spell_range_steal",
                "spell_range_lock", "spell_range_lock_spell",
                "spell_teleport_kind", "spell_teleport_ref", "spell_swap",
                "spell_carry", "spell_throw", "spell_zone_kind",
                "spell_zone_radius", "spell_zone_damage",
                "spell_zone_spell", "spell_zone_endturn",
                "spell_zone_duration", "spell_zone_elem",
                "spell_buff_ap"):
            self.assertIn(key, wide, key)
        legacy = table_keys_for_layout(LEGACY_LAYOUT)
        for key in GRID_ALIGN_TABLES_NEW + (
                "spell_zone_endturn", "spell_zone_duration",
                "spell_zone_elem"):
            self.assertNotIn(key, legacy, key)

    def test_build_dataset_registers_wave2_keys(self):
        from combat.encounter import build_dataset
        data = build_dataset.build(2, 5)
        for key in GRID_ALIGN_TABLES_NEW + (
                "spell_range_delta", "spell_teleport_kind",
                "spell_zone_kind", "spell_zone_endturn",
                "spell_zone_duration", "spell_zone_elem",
                "spell_buff_ap", "spell_buff_shield"):
            self.assertIn(key, data, key)
            self.assertEqual((2, 5, 4), data[key].shape, key)
        self.assertEqual((2, 5, 4, 5), data["spell_buff_resist"].shape)
        self.assertEqual((2, 5, 4, 5), data["spell_buff_active"].shape)
        self.assertEqual(0.0, float(data["spell_buff_active"].max()))
        # Untyped rows (official player / invented enemy) read the
        # carriage default: boostable, never gated.
        self.assertTrue(bool((data["spell_range_can_boost"] == 1.0).all()))


class KillPricingMaskDelayTests(unittest.TestCase):
    """w49-killpricefix: mask/delay-aware rider kill pricing.

    One shared predicate (`mechanics.effect_prices_kill`) gates the pack
    `spell_kill` column, the enemy-kit kill retention and the player-kit
    kill pin: at the pricers (`require_enemy=True`, w49-killgate superset)
    a 141 prices only with an enemy-permitting mask (`A`/`M` category
    token); rider 141 rows (792/1160-inlined) additionally need delay 0.
    Witnesses are the shipped rows behind the
    mobmechanics REPORT.md §B artifact (Sram Double 74 -> rider 7629,
    141 mask `a` delay 3: the double's own death/explosion frame, not a
    cast-time kill on the parent target; spells 391/462 carried the fake
    kill pin) and its contrast (Greedoblop 1181's spell 1164
    Glutination, direct 141 mask `a,A` delay 0: a real hostile kill).
    """

    DOUBLE_SPELL = 74        # 180 double + 1160 -> 7629 rider 141 a/delay3
    GLUTINATION_SPELL = 1164  # direct 141 a,A delay0 (mob 1181's only spell)
    RIDER_A_SPELL = 2261     # rider-only 141, mask `A`, delay 0 (no direct 141)
    DIRECT_A_SPELL = 6821    # direct 141 mask `a,F4181` delay0 (Enutrof; summon-only, prices 0 under superset)

    @classmethod
    def setUpClass(cls):
        cls.adapter = FightAdapter(Config())
        cls.vocab = _mechanic_vocab()
        # staticmethod: a bare function stored on the class binds `self`
        # as its first argument (the ExecuteSpellTests pattern).
        cls.resolver = staticmethod(_level_resolver_for(cls.adapter.levels))

    def _expanded(self, spell_id):
        lv = level_for(self.adapter, spell_id)
        self.assertIsNotNone(lv, f"spell {spell_id} not in shipped table")
        return _expanded_level_row(lv, self.resolver)

    def _kill(self, spell_id):
        lvx = self._expanded(spell_id)
        mech = mechanic_columns_jsonl(lvx, self.vocab,
                                      zone_level_resolver=self.resolver)
        row = self.adapter._rows_for_spell_ids([spell_id], 1)[0]
        return mech["kill"], row["kill"]

    def test_double_delayed_self_rider_prices_no_kill(self):
        # Shipped shape (verify the fixture, then the price): 7629's 141
        # is mask `a`, delay 3 on every rank.
        lv7629 = level_for(self.adapter, 7629)
        rows141 = [e for e in (lv7629.get("effects") or [])
                   if e["effect_id"] == 141]
        self.assertTrue(rows141)
        self.assertTrue(all(e["target_mask"] == "a" and e["delay"] == 3
                            for e in rows141))
        self.assertEqual((0.0, 0.0), self._kill(self.DOUBLE_SPELL))
        # Retention follows pricing: no kill condition on the parent.
        self.assertFalse(_spell_conditions(self._expanded(self.DOUBLE_SPELL),
                                           self.vocab))

    def test_glutination_direct_a_a_kill_still_prices(self):
        lv1164 = level_for(self.adapter, self.GLUTINATION_SPELL)
        rows141 = [e for e in (lv1164.get("effects") or [])
                   if e["effect_id"] == 141]
        self.assertTrue(rows141)
        self.assertTrue(all(e["target_mask"] == "a,A" and e["delay"] == 0
                            for e in rows141))
        self.assertEqual((1.0, 1.0), self._kill(self.GLUTINATION_SPELL))
        self.assertTrue(_spell_conditions(
            self._expanded(self.GLUTINATION_SPELL), self.vocab))

    def test_direct_kill_rows_still_price(self):
        # INVERTED by the w49-killgate superset (require_enemy=True at
        # both pricers): Enutrof 6821's direct 141 (mask `a,F4181`) and
        # spell 186's direct 141 (mask `a,P,F282`) are summon-only rows
        # with no enemy permit, so they price kill 0 -- the killgate
        # inversions (186 pin 1->0 in
        # MechanicColumnsJsonlTests.test_kill_spell_sets_kill, the 6821
        # pack kill pin crowded out in generate) supersede the
        # killpricefix direct-leg permit. Enemy-permitting direct rows
        # still price (Glutination above; test_killgate direct pins).
        self.assertEqual((0.0, 0.0), self._kill(self.DIRECT_A_SPELL))
        self.assertEqual((0.0, 0.0), self._kill(KILL_SPELL))

    def test_rider_kill_enemy_mask_delay0_still_prices(self):
        # 2261 carries no direct 141 (shipped census) and reaches its
        # 141 only as a rider with mask `A`, delay 0: the rider leg of
        # the predicate keeps it priced -- mask-aware, not rider-blind.
        lv2261 = level_for(self.adapter, self.RIDER_A_SPELL)
        self.assertNotIn(141, [e["effect_id"]
                               for e in (lv2261.get("effects") or [])])
        rows141 = [e for e in (self._expanded(self.RIDER_A_SPELL)
                               .get("effects") or [])
                   if e["effect_id"] == 141]
        self.assertTrue(rows141)
        self.assertTrue(any("A" in {t.strip() for t in
                                    e["target_mask"].split(",")}
                            and e["delay"] == 0 for e in rows141))
        self.assertEqual((1.0, 1.0), self._kill(self.RIDER_A_SPELL))

    def test_player_kit_pins_double_not_kill_eligible(self):
        # Synthetic parent (labelled) whose ONLY kill-shaped row is the
        # shipped Double rider (1160 -> 7629 rank 1, no 180): with the
        # predicate the book pins nothing -- the delayed self-frame
        # rider is not a kill pin. Pre-fix this pinned spell 74 as kill.
        adapter = FightAdapter(Config())
        level_id = 990000001
        while level_id in adapter.levels:
            level_id += 1
        spell_id = 424243
        taken = {lv.get("spell_id") for lv in adapter.levels.values()}
        while spell_id in taken:
            spell_id += 1
        adapter.levels[level_id] = {
            "level_id": level_id, "spell_id": spell_id,
            "min_player_level": 0, "ap_cost": 3, "min_range": 1, "range": 2,
            "effects": [{"effect_id": 1160, "dice_num": 7629, "dice_side": 1,
                         "value": 0, "duration": -1, "delay": 0,
                         "target_mask": "a,U", "zone": "P"}]}
        pins = adapter.player_kit_pins(
            [{"spell_level_id": level_id, "id": spell_id}])
        self.assertEqual([], pins)
        # Shipped book: Glutination takes the kill pin (first); Double
        # still pins, but on its summon leg (180 retention) -- unchanged.
        lv74 = level_for(self.adapter, self.DOUBLE_SPELL)
        lv1164 = level_for(self.adapter, self.GLUTINATION_SPELL)
        pins = self.adapter.player_kit_pins([
            {"spell_level_id": lv74["level_id"], "id": self.DOUBLE_SPELL},
            {"spell_level_id": lv1164["level_id"],
             "id": self.GLUTINATION_SPELL}])
        self.assertEqual(self.GLUTINATION_SPELL, pins[0])
        self.assertIn(self.DOUBLE_SPELL, pins)


if __name__ == "__main__":
    unittest.main()
