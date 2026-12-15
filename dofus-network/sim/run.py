"""Run a policy in the symbolic world and print what it achieved.

This is the scoring harness for agent 2: seconds instead of a live session, and a
number that can be compared across policies.

    python sim/run.py --policy planner --level 60 --steps 500
    python sim/run.py --policy random  --level 60 --steps 500
    python sim/run.py --policy rule    --level 60 --steps 500
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.world import World, planner_quest_table  # noqa: E402

GOALS = ["do all the quests"]


class RandomPolicy:
    """Lower bound: pick a plausible tool at random."""

    TOOLS = ["nav.goto", "quest.advance", "farm.start", "state.snapshot", "inv.list"]

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def choose(self, goal, observation, tools=None):
        from agent.runtime import ToolCall

        tool = self.rng.choice(self.TOOLS)
        args: Dict[str, Any] = {}
        if tool == "nav.goto":
            args = {"map_id": self.rng.choice([1, 2, 3, 4, 5]) * 1000}
        elif tool == "quest.advance":
            args = {"quest_id": self.rng.choice(list(range(1, 50)))}
        elif tool == "farm.start":
            args = {"monster": self.rng.choice(list(range(1, 50)))}
        return ToolCall(tool, args, goal)


class RulePolicy:
    """The policy the app runs today: one call per goal, no plan."""

    def choose(self, goal, observation, tools=None):
        from agent.runtime import ToolCall

        g = (goal or "").lower()
        if "quest" in g:
            return ToolCall("quest.list", {}, goal)
        if "inventory" in g or "inventaire" in g:
            return ToolCall("inv.list", {}, goal)
        if "farm" in g:
            return ToolCall("farm.start", {}, goal)
        return None


def run(policy: Any, level: int = 60, steps: int = 500, seed: int = 7,
        verbose: bool = False, noise: bool = False,
        travel_cost: bool = False, ordering: str = "step",
        start_kamas: int = 5000, random_start_map: bool = False,
        spawn_delay: int = 0) -> Dict[str, Any]:
    world = World(level=level, seed=seed, max_steps=steps, noise=noise,
                  travel_cost=travel_cost, start_kamas=start_kamas,
                  random_start_map=random_start_map, spawn_delay=spawn_delay)
    goal = GOALS[0]
    while world.steps < steps:
        obs = world.observe()
        call = policy.choose(goal, obs, None)
        if call is None:
            break
        ok, note = world.step(call.tool, call.args)
        # Report the outcome back to the policy with the post-action state, as the
        # live loop does. A policy that cannot see whether its last call worked cannot
        # learn a repair, and one that guesses from an observation delta is being
        # trained on a different signal than it is served.
        reporter = getattr(policy, "note_result", None)
        if reporter is not None:
            reporter(call.tool, ok, note, world.state())
        if verbose and world.steps % 50 == 0:
            print("  step %4d  %-14s %-5s %s" % (world.steps, call.tool,
                                                 "ok" if ok else "no", note[:50]))
    score = world.score()
    score["policy"] = type(policy).__name__
    score["level"] = level
    score["noise"] = noise
    score["travel_cost"] = travel_cost
    score["ordering"] = ordering
    return score


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=("planner", "nn", "random", "rule"),
                    default="planner")
    ap.add_argument("--level", type=int, default=60)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--noise", action="store_true",
                    help="stochastic actions, stale and partial observations")
    ap.add_argument("--ordering", choices=("step", "nearest"), default="step",
                    help="which objective in the open step to pursue: the KB's order "
                         "or the closest one")
    ap.add_argument("--travel-cost", action="store_true",
                    help="travel costs hops instead of one free step; without it the "
                         "teacher is optimal by construction and nothing can beat it")
    ap.add_argument("--kamas", type=int, default=5000,
                    help="starting kamas; 0 covers the poor-start live states")
    ap.add_argument("--random-start-map", action="store_true",
                    help="start on a random quest-start map instead of the lowest id")
    ap.add_argument("--spawn-delay", type=int, default=0,
                    help="withhold each kill target group for this many observations "
                         "(exercises the planner's spawn-wait branch in sim)")
    args = ap.parse_args(argv)

    if args.policy == "planner":
        from agent.planner import QuestPlanner
        policy: Any = QuestPlanner(level_hint=args.level, ordering=args.ordering)
    elif args.policy == "nn":
        from agent.planner_nn import NNPlanner
        policy = NNPlanner(level_hint=args.level, ordering=args.ordering)
        policy._ensure_model()
        print("# %s" % policy.note)
    elif args.policy == "random":
        policy = RandomPolicy(args.seed)
    else:
        policy = RulePolicy()

    if args.policy in ("planner", "nn"):
        # The symbolic world *is* the client here, and it offers these quests. The
        # live G31 guard refuses any id the client never reported; without this seed
        # every sim run ends at step 0, which reads as a broken planner.
        if not policy.quests:
            # Clean checkout: the planner's own cache table is empty (see
            # sim.world.planner_quest_table), so the seed below would be
            # built from an empty curriculum and choose() would return None.
            policy.quests = planner_quest_table()
        policy._client_quests |= set(policy._curriculum(args.level))

    score = run(policy, args.level, args.steps, args.seed, args.verbose, args.noise,
                args.travel_cost, args.ordering, args.kamas, args.random_start_map,
                spawn_delay=args.spawn_delay)
    print(json.dumps(score, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
