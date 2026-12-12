"""Live spec level + push-stat emission (w49-levelemit).

`FightAdapter.build` now emits spec `level`/`push_bonus`/`push_reduction`
`[1, N]` unconditionally (build_dataset parity: its spec carries `level`
on every board, filled per slot), so level-carrying envs apply the client
collision formula on live boards instead of the legacy flat slide pay.

Sources, traced in live_adapter.build: player level from the fighter's
own `level` (generator/battle_solver fighter rows carry it; captures do
not), else `my_stats.level`, else the documented last-resort 1; enemy
level from a fighter-carried `level`, else the resolved grade's level
(Purple Piwi grade 2 = 23), else 1. Push bonus/reduction read the
payload seam (`pushDamageBonus`/`pushDamageReduction` under the fighter
or nested stats dicts) and are 0.0 when absent -- no shipped live payload
or monster grade carries them. Env-side carry/no-carry is pinned by
test_fidelity1's legacy pins; the initial_state carry here is asserted
when the running env carries level at all.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter.env import Config, initial_state
from combat.encounter.live_adapter import FightAdapter


class LiveLevelEmitTests(unittest.TestCase):
    # Purple Piwi (monster 236) grade 2: 180 HP, level 23 (same witness
    # as InitiativeAndEnemyPowerTests in test_live_adapter_mech).
    ENEMY = {"id": 2, "is_me": False, "name": "Purple Piwi", "hp": 180,
             "ap": 6, "mp": 3, "cell": 1}

    def build(self, player_extra=None, enemy_extra=None, mech_tables=False):
        cfg = Config(spells=1, enemies=1)
        adapter = FightAdapter(cfg, mech_tables=mech_tables)
        player = {"id": 1, "is_me": True, "name": "me", "hp": 200,
                  "ap": 6, "mp": 3, "cell": 0}
        player.update(player_extra or {})
        enemy = dict(self.ENEMY)
        enemy.update(enemy_extra or {})
        spec, tables, _slots, grades = adapter.build(
            [player, enemy], [], pins={})
        return cfg, spec, tables, grades

    def test_player_level_from_fighter(self):
        _cfg, spec, _t, _g = self.build({"level": 25})
        self.assertEqual(25.0, float(spec["level"][0, 0]))

    def test_player_level_from_my_stats(self):
        _cfg, spec, _t, _g = self.build({"my_stats": {"level": 31}})
        self.assertEqual(31.0, float(spec["level"][0, 0]))

    def test_player_level_last_resort_one(self):
        # Captures' player fighters carry no level anywhere (verified in
        # live_adapter.row_for); the documented fallback this build
        # already uses for initiative is 1.
        _cfg, spec, _t, _g = self.build()
        self.assertEqual(1.0, float(spec["level"][0, 0]))

    def test_enemy_level_from_grade(self):
        _cfg, spec, _t, grades = self.build()
        self.assertEqual({"monster_id": 236, "grade": 2, "level": 23},
                         grades["Purple Piwi"])
        self.assertEqual(23.0, float(spec["level"][0, 1]))

    def test_enemy_fighter_level_wins_over_grade(self):
        # `_identity_profile` precedence: actor level before grade level.
        _cfg, spec, _t, _g = self.build(enemy_extra={"level": 40})
        self.assertEqual(40.0, float(spec["level"][0, 1]))

    def test_level_and_push_shapes_and_padding(self):
        cfg, spec, _t, _g = self.build({"level": 25})
        for key in ("level", "push_bonus", "push_reduction"):
            self.assertIn(key, spec, key)
            self.assertEqual((1, cfg.n_actors), np.asarray(spec[key]).shape, key)
        # Padding slots (no actor) keep the build_dataset zero fill.
        self.assertTrue(np.all(np.asarray(spec["level"])[0, 2:] == 0.0))

    def test_push_stats_zero_when_payload_carries_none(self):
        _cfg, spec, _t, _g = self.build({"level": 25})
        self.assertTrue(np.all(np.asarray(spec["push_bonus"]) == 0.0))
        self.assertTrue(np.all(np.asarray(spec["push_reduction"]) == 0.0))

    def test_push_stats_sourced_from_payload_when_carried(self):
        _cfg, spec, _t, _g = self.build(
            {"my_stats": {"pushDamageBonus": 7, "push_damage_reduction": 3}},
            enemy_extra={"push_damage_bonus": 5,
                         "stats": {"pushDamageReduction": 2}})
        self.assertEqual(7.0, float(spec["push_bonus"][0, 0]))
        self.assertEqual(3.0, float(spec["push_reduction"][0, 0]))
        self.assertEqual(5.0, float(spec["push_bonus"][0, 1]))
        self.assertEqual(2.0, float(spec["push_reduction"][0, 1]))

    def test_emission_unconditional_on_mech_tables(self):
        # build_dataset carries `level` unconditionally, so live emission
        # is not mech-scoped: both modes carry all three keys.
        for mech in (False, True):
            _cfg, spec, _t, _g = self.build({"level": 25}, mech_tables=mech)
            for key in ("level", "push_bonus", "push_reduction"):
                self.assertIn(key, spec, (key, mech))
            self.assertEqual(25.0, float(spec["level"][0, 0]))

    def test_env_initial_state_carries_level_push(self):
        cfg, spec, tables, _g = self.build({"level": 25})
        state = initial_state(spec, tables, cfg)
        if "level" not in state:
            self.skipTest("running env does not carry spec level "
                          "(fidelity1 env not on this base)")
        self.assertEqual((1, cfg.n_actors), np.asarray(state["level"]).shape)
        self.assertEqual((1, cfg.n_actors),
                         np.asarray(state["push_bonus"]).shape)
        self.assertEqual((1, cfg.n_actors),
                         np.asarray(state["push_reduction"]).shape)
        self.assertEqual(25.0, float(np.asarray(state["level"])[0, 0]))
        self.assertEqual(23.0, float(np.asarray(state["level"])[0, 1]))

    def test_env_initial_state_legacy_spec_no_carry(self):
        # A spec without `level` keeps the legacy env path: no level/push
        # state keys (on both the legacy and fidelity1 envs).
        cfg, spec, tables, _g = self.build({"level": 25})
        legacy = {k: v for k, v in spec.items()
                  if k not in ("level", "push_bonus", "push_reduction")}
        state = initial_state(legacy, tables, cfg)
        self.assertNotIn("level", state)
        self.assertNotIn("push_bonus", state)
        self.assertNotIn("push_reduction", state)


if __name__ == "__main__":
    unittest.main()
