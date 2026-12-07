"""Model-first proposal in NNPlanner.plan_objective.

The head may offer its top tool when the rules did not candidate it, but only
when the shared arg plumbing (agent.planner_utils.args_for_tool) can build
real args for this objective. Empty args mean "not applicable here" -- a hunt
on a text-only objective must stay impossible no matter what the model wants.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.planner_nn import NNPlanner

REPO_ROOT = Path(__file__).resolve().parent.parent

FREEFORM = {"id": 14070, "type_id": 0, "type": "QuestObjectiveFreeForm",
            "params": {"parameter0": 715354}, "text": "Go to Albuera with Ayin Spyr"}
OBS = {"map_id": 147064834, "cell": 300, "inventory": {},
       "npcs": [{"npc_id": 3976, "cell": 10}],
       "map": {"exits": [{"direction": "left", "map_id": 145489923,
                          "blocked": False, "cells": [1]}],
               "groups": [{"monster_ids": [4194]}]}}
QUEST = {"id": 3841}

DELIVER = {"id": 14072, "type_id": 3, "type": "QuestObjectiveBringItemToNpc",
           "params": {"parameter0": 3888, "parameter1": 1001},
           "text": "Take 1 item to an NPC"}
DELIVER_OBS = {"map_id": 147064834, "cell": 300, "inventory": {},
               "inventory_capacity": 40,
               "npcs": [{"npc_id": 3976, "cell": 10}],
               "map": {"exits": [{"direction": "left", "map_id": 145489923,
                                  "blocked": False, "cells": [1]}],
                       "groups": [{"monster_ids": [4194]}]}}


class _TopModel:
    """A model scoring the given tools by logit, everything else 0."""

    def __init__(self, scores, names):
        self.scores = dict(scores)
        self.names = list(names)

    def run(self, _inputs, feeds):  # noqa: ARG002 - one output, as ONNX gives
        import numpy as np
        return [np.asarray([[self.scores.get(name, 0.0) for name in self.names]])]


def _head(scores):
    class _Head(NNPlanner):
        def _ensure_model(self):
            self._model = _TopModel(scores, list(self._tools))
            self._note = "test model"

    head = _Head()
    head._ensure_model()  # external callers (autopilot) trigger the load; plan_objective does not
    return head


class TestNNProposal(unittest.TestCase):
    def test_proposes_buildable_top_tool_rules_did_not_offer(self):
        planned = _head({"nav.goto": 10.0}).plan_objective(QUEST, 0, FREEFORM, OBS)
        tools = [c["tool"] for c in planned]
        self.assertEqual(tools[0], "nav.goto")
        self.assertEqual(planned[0]["args"], {"direction": "left"})
        # Rule candidates are kept, ranked below by their own scores.
        self.assertIn("quest.advance", tools)

    def test_proposes_top_buildable_tools_in_score_order(self):
        # On a declared hunt, nav.goto (10, via the map exit) and farm.start
        # (5, plumbing builds {"monster": 4194} for a declared target) are
        # buildable but not rule-offered; ui.tap (3) is outside the head's
        # 21-tool vocabulary and has no plumbing here either.
        hunt = {"id": 14071, "type_id": 6, "type": "QuestObjectiveFightMonster",
                "params": {"parameter0": 4194, "object_uid": 777}, "text": "Defeat 1 Popet"}
        planned = _head({"nav.goto": 10.0, "farm.start": 5.0,
                         "ui.tap": 3.0}).plan_objective(QUEST, 0, hunt, OBS)
        tools = [c["tool"] for c in planned]
        self.assertEqual(tools[:2], ["nav.goto", "farm.start"])
        self.assertNotIn("ui.tap", tools)
        self.assertEqual(planned[1]["args"], {"monster": 4194})
        # fight.join scores 0 here: its plumbing-identical rule call is
        # filtered (kill retirement) and the cap fills with the higher-scored
        # buildable proposals (nav.goto, farm.start, quest.advance) first.
        self.assertNotIn("fight.join", tools)

    def test_never_proposes_unbuildable_top_tools(self):
        planned = _head({"fight.join": 10.0, "farm.start": 9.0}).plan_objective(QUEST, 0, FREEFORM, OBS)
        tools = [c["tool"] for c in planned]
        self.assertNotIn("fight.join", tools)
        self.assertNotIn("farm.start", tools)

    def test_no_duplicate_when_rules_already_offer_top_tool(self):
        planned = _head({"quest.advance": 10.0}).plan_objective(QUEST, 0, FREEFORM, OBS)
        tools = [c["tool"] for c in planned]
        self.assertEqual(tools.count("quest.advance"), 1)
        self.assertEqual(tools[0], "quest.advance")

    def test_no_proposal_below_best_rule_option(self):
        # nav.goto is buildable but scored below the rule-offered quest.advance:
        # the model prefers the rule call, so nothing is invented.
        planned = _head({"quest.advance": 5.0, "nav.goto": 1.0}).plan_objective(QUEST, 0, FREEFORM, OBS)
        self.assertEqual([c["tool"] for c in planned], ["quest.advance"])
        # A tie with the best rule option does propose; the stable sort keeps
        # the rule candidate first on equal scores.
        planned = _head({"quest.advance": 5.0, "nav.goto": 5.0}).plan_objective(QUEST, 0, FREEFORM, OBS)
        self.assertEqual([c["tool"] for c in planned], ["quest.advance", "nav.goto"])

    def test_proposals_are_capped(self):
        from unittest import mock

        import agent.planner_utils as planner_utils

        from agent.features import LEARNED_TOOLS

        unoffered = [n for n in LEARNED_TOOLS if n != "quest.advance"][:5]
        scores = {name: 10.0 - i for i, name in enumerate(unoffered)}
        with mock.patch.object(planner_utils, "args_for_tool", return_value={"x": 1}):
            planned = _head(scores).plan_objective(QUEST, 0, FREEFORM, OBS)
        tools = [c["tool"] for c in planned]
        # Rules offered quest.advance; exactly PROPOSAL_LIMIT more were added.
        self.assertEqual(len(planned), 4)
        self.assertEqual(tools[0], unoffered[0])

    def test_deliver_farm_start_is_redecided_by_the_model(self):
        # QuestPlanner (the simulator's teacher + rule-only fallback) still
        # plans the farm fallback; the learned path drops that rule call and
        # re-offers farm.start only when the head itself rates it.
        from agent.planner import QuestPlanner

        rule_calls = QuestPlanner().plan_objective(QUEST, 0, DELIVER, DELIVER_OBS)
        self.assertIn("farm.start", [c["tool"] for c in rule_calls])

        planned = _head({"farm.start": 10.0}).plan_objective(QUEST, 0, DELIVER, DELIVER_OBS)
        self.assertEqual(planned[0]["tool"], "farm.start")
        self.assertEqual(planned[0]["args"], {"resource": 1001})
        # Missing-item anchor retired (type-3 slice): the rule quest.advance
        # is filtered like the held-item one; quest.advance appears only when
        # the head itself rates it into the proposals (asserted below).

        # A head that prefers delivering over farming: quest.advance leads
        # (re-offered by the proposal layer, the rule call being filtered);
        # farm.start may follow as a lower proposal but never leads.
        planned = _head({"quest.advance": 10.0, "farm.start": 1.0}).plan_objective(
            QUEST, 0, DELIVER, DELIVER_OBS)
        self.assertEqual(planned[0]["tool"], "quest.advance")
        # A head that rates both below the surviving rule candidates: both are
        # demoted below travel -- redecided by the model (as low proposals),
        # never rule-forced to the front.
        planned = _head({"quest.advance": -5.0, "farm.start": -10.0}).plan_objective(
            QUEST, 0, DELIVER, DELIVER_OBS)
        tools = [c["tool"] for c in planned]
        self.assertEqual(tools[0], "nav.goto")
        self.assertLess(tools.index("nav.goto"), tools.index("quest.advance"))
        self.assertLess(tools.index("quest.advance"), tools.index("farm.start"))

    def test_deliver_advance_stays_rule_provided_when_item_held(self):
        from copy import deepcopy

        from agent.planner import QuestPlanner

        held = deepcopy(DELIVER_OBS)
        held["inventory"] = {1001: 1}
        planned = QuestPlanner().plan_objective(QUEST, 0, DELIVER, held)
        self.assertEqual(planned[0]["tool"], "quest.advance")
        self.assertEqual(planned[0]["args"], {"quest_id": 3841, "npc_id": 3888})

    def test_talk_advance_is_redecided_by_the_model(self):
        # Same layering as the deliver farm.start retirement: QuestPlanner
        # (teacher) still appends quest.advance for talk objectives; the
        # learned path drops the plumbing-identical rule call and re-offers
        # it only when the head rates it at/above the surviving travel call.
        from agent.planner import QuestPlanner

        talk = {"id": 14080, "type_id": 1, "type": "QuestObjectiveGoToNpc",
                "params": {"parameter0": 3892}, "map_id": 145489923,
                "text": "Talk to the Great Jarl"}
        rule_calls = QuestPlanner().plan_objective(QUEST, 0, talk, OBS)
        advance = [c for c in rule_calls if c["tool"] == "quest.advance"]
        self.assertEqual(len(advance), 1)
        self.assertEqual(advance[0]["args"], {"quest_id": 3841, "npc_id": 3892})

        planned = _head({"quest.advance": 10.0}).plan_objective(QUEST, 0, talk, OBS)
        self.assertEqual(planned[0]["tool"], "quest.advance")
        self.assertEqual(planned[0]["args"], {"quest_id": 3841, "npc_id": 3892})

        planned = _head({"nav.goto": 10.0, "quest.advance": 1.0}).plan_objective(
            QUEST, 0, talk, OBS)
        tools = [c["tool"] for c in planned]
        # Travel (adjacent form) is filtered with advance: no anchor survives,
        # so the head's travel preference shows as ordering, not absence.
        self.assertEqual(tools[:2], ["nav.goto", "quest.advance"])

    def test_deliver_advance_redecided_when_item_held(self):
        # Held-item deliver: the rule advance is filtered at this layer and
        # re-offered only when the head rates it at/above the surviving
        # travel call. (Missing-item states keep it as the farm anchor --
        # covered by test_deliver_farm_start_is_redecided_by_the_model.)
        from copy import deepcopy

        deliver = dict(DELIVER, map_id=145489923)
        held = deepcopy(DELIVER_OBS)
        held["inventory"] = {1001: 1}

        planned = _head({"quest.advance": 10.0}).plan_objective(QUEST, 0, deliver, held)
        self.assertEqual(planned[0]["tool"], "quest.advance")
        self.assertEqual(planned[0]["args"], {"quest_id": 3841, "npc_id": 3888})

        planned = _head({"nav.goto": 10.0, "quest.advance": 1.0}).plan_objective(
            QUEST, 0, deliver, held)
        tools = [c["tool"] for c in planned]
        # Travel is filtered too (adjacent form), so no anchor survives and
        # re-decision is ordering: the head's travel preference ranks first.
        self.assertEqual(tools[:2], ["nav.goto", "quest.advance"])

    def test_kill_fight_join_is_redecided_by_the_model(self):
        # Declared hunt, target visible: the rule append is plumbing-identical
        # ({"monster": 4194}), so the learned path drops it and re-offers it
        # only when the head rates it at/above the surviving travel call.
        from agent.planner import QuestPlanner

        hunt = {"id": 14071, "type_id": 6, "type": "QuestObjectiveFightMonster",
                "params": {"parameter0": 4194}, "map_id": 145489923,
                "text": "Defeat 1 Popet"}
        rule_calls = QuestPlanner().plan_objective(QUEST, 0, hunt, OBS)
        self.assertIn("fight.join", [c["tool"] for c in rule_calls])

        planned = _head({"fight.join": 10.0}).plan_objective(QUEST, 0, hunt, OBS)
        self.assertEqual(planned[0]["tool"], "fight.join")
        self.assertEqual(planned[0]["args"], {"monster": 4194})

        planned = _head({"nav.goto": 10.0, "fight.join": 1.0}).plan_objective(
            QUEST, 0, hunt, OBS)
        tools = [c["tool"] for c in planned]
        # Travel filtered alongside fight.join: no anchor survives, so the
        # head's preference shows as ordering (travel first), not absence.
        self.assertEqual(tools[:2], ["nav.goto", "fight.join"])

    def test_interior_room_join_is_never_filtered(self):
        # Visible-False on an interior floor: the planner joins the group that
        # is standing there with group_id args the plumbing cannot build.
        # Args-equality keeps this planner-owned call out of the retirement.
        from copy import deepcopy

        hunt = {"id": 14071, "type_id": 6, "type": "QuestObjectiveFightMonster",
                "params": {"parameter0": 4194}, "text": "Defeat 1 Popet"}
        interior = deepcopy(OBS)
        interior["map"] = {"exits": [], "groups": [
            {"monster_ids": [999], "group_id": 7},
            {"monster_ids": [888], "group_id": 8}]}
        planned = _head({"nav.goto": 10.0, "fight.join": 1.0}).plan_objective(
            QUEST, 0, hunt, interior)
        joins = [c for c in planned if c["tool"] == "fight.join"]
        self.assertEqual(len(joins), 1)
        self.assertEqual(joins[0]["args"], {"group_id": 7})

    def test_map_explore_is_redecided_by_the_model(self):
        # Discover-map objective naming no place: the rule explore pick and
        # the plumbing pick coincide on the single unblocked exit, so the
        # learned path drops the rule call and re-proposes the identical ask.
        # (When the memory pick differs from plumbing, args-equality keeps the
        # rule call -- that state is planner-owned and stays.)
        from agent.planner import QuestPlanner

        discover = {"id": 14090, "type_id": 4, "type": "QuestObjectiveDiscoverMap",
                    "params": {}, "text": "Découvrir une carte"}
        rule_calls = QuestPlanner().plan_objective(QUEST, 0, discover, OBS)
        self.assertEqual(rule_calls[0]["tool"], "nav.goto")
        self.assertEqual(rule_calls[0]["args"], {"direction": "left"})

        planned = _head({"nav.goto": 10.0}).plan_objective(QUEST, 0, discover, OBS)
        self.assertEqual(planned[0]["tool"], "nav.goto")
        self.assertEqual(planned[0]["args"], {"direction": "left"})
        self.assertNotIn("why", planned[0])  # proposal origin, not the rule call

    def test_travel_is_redecided_by_the_model(self):
        # Adjacent-form travel ({"map_id": need}) is plumbing-identical, so
        # the learned path drops the rule crossing and re-offers it by score:
        # the head, not the cascade, decides travel-vs-act order. Teacher
        # (QuestPlanner) still travels first.
        from agent.planner import QuestPlanner

        talk = {"id": 14080, "type_id": 1, "type": "QuestObjectiveGoToNpc",
                "params": {"parameter0": 3892}, "map_id": 145489923,
                "text": "Talk to the Great Jarl"}
        rule_calls = QuestPlanner().plan_objective(QUEST, 0, talk, OBS)
        self.assertEqual(rule_calls[0]["tool"], "nav.goto")
        self.assertEqual(rule_calls[0]["args"], {"map_id": 145489923})

        planned = _head({"nav.goto": 10.0, "quest.advance": 1.0}).plan_objective(
            QUEST, 0, talk, OBS)
        self.assertEqual(planned[0]["tool"], "nav.goto")
        self.assertEqual(planned[0]["args"], {"map_id": 145489923})
        self.assertNotIn("why", planned[0])  # proposal origin

        planned = _head({"quest.advance": 10.0, "nav.goto": 1.0}).plan_objective(
            QUEST, 0, talk, OBS)
        self.assertEqual([c["tool"] for c in planned[:2]],
                         ["quest.advance", "nav.goto"])

    def test_spawnwait_snapshot_redecided_by_the_model(self):
        # Kill objective on its map, target absent, exits published: the
        # teacher waits (spawn-wait snapshot). The learned path filters that
        # rule snapshot and re-offers state.snapshot (args {}) only when the
        # head rates it -- wait-vs-fight is the head's call now.
        from agent.planner import QuestPlanner

        hunt = {"id": 14071, "type_id": 6, "type": "QuestObjectiveFightMonster",
                "params": {"parameter0": 4194}, "map_id": 147064834,
                "text": "Defeat 1 Popet"}
        obs = {"map_id": 147064834, "cell": 300, "inventory": {},
               "inventory_capacity": 40, "npcs": [],
               "map": {"exits": [{"direction": "left", "map_id": 145489923,
                                  "blocked": False, "cells": [1]}],
                       "groups": [{"monster_ids": [999]}]}}
        rule_calls = QuestPlanner().plan_objective(QUEST, 0, hunt, obs)
        self.assertEqual([c["tool"] for c in rule_calls], ["state.snapshot"])
        self.assertIn("waiting for a group", rule_calls[0]["why"])

        planned = _head({"state.snapshot": 10.0}).plan_objective(QUEST, 0, hunt, obs)
        self.assertEqual(planned[0]["tool"], "state.snapshot")
        self.assertEqual(planned[0]["args"], {})

        planned = _head({"fight.join": 10.0, "state.snapshot": 1.0}).plan_objective(
            QUEST, 0, hunt, obs)
        tools = [c["tool"] for c in planned]
        self.assertEqual(tools[0], "fight.join")
        self.assertIn("state.snapshot", tools)

    def test_revive_snapshot_never_filtered(self):
        # 0 HP with the target visible: the teacher answers with the revive
        # snapshot (why names 0 HP). That call is planner-owned safety, not
        # spawn-waiting -- it must survive filtering at any head score.
        hunt = {"id": 14071, "type_id": 6, "type": "QuestObjectiveFightMonster",
                "params": {"parameter0": 4194}, "map_id": 147064834,
                "text": "Defeat 1 Popet"}
        obs = {"map_id": 147064834, "cell": 300, "inventory": {},
               "inventory_capacity": 40, "npcs": [],
               "lifePoints": 0, "effectiveMaxLifePoints": 100,
               "map": {"exits": [{"direction": "left", "map_id": 145489923,
                                  "blocked": False, "cells": [1]}],
                       "groups": [{"monster_ids": [4194]}]}}
        planned = _head({"fight.join": 10.0}).plan_objective(QUEST, 0, hunt, obs)
        self.assertIn("state.snapshot", [c["tool"] for c in planned])

    def test_no_model_keeps_rule_order(self):
        class _Headless(NNPlanner):
            def _ensure_model(self):
                self._model = None

        headless = _Headless()
        headless._ensure_model()
        planned = headless.plan_objective(QUEST, 0, FREEFORM, OBS)
        self.assertEqual([c["tool"] for c in planned], ["quest.advance"])


if __name__ == "__main__":
    unittest.main()
