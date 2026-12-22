# Planner — QuestPlanner and the rule/NN policy stack

Documented against HEAD `104a2aa`. All line numbers are from that tree.

## Purpose

`QuestPlanner` is the policy that turns a quest objective plus the current world
observation into the ordered list of tool calls that completes it: travel, talk,
deliver, equip. It owns travel budgeting, route discovery, objective retirement,
and the sub-goal stack that keeps multi-step preconditions (buy → deliver,
equip → talk) alive across steps. `RulePolicy` is the trilingual baseline that
sits underneath; `NNPlanner` extends `QuestPlanner` with learned proposals.

## Key symbols

| Symbol | Location | Role |
|---|---|---|
| `QuestPlanner` | `dofus-network/agent/planner.py:106` | Quest-graph policy; lazy quest table, `plan_stack`, skip/retire state |
| `plan_objective` | `dofus-network/agent/planner.py:3122` | Public wrapper; remembers which border the answer used |
| `_plan_objective_impl` | `dofus-network/agent/planner.py:3135` | The real planner: objective type → child goal or travel/talk calls |
| `_travel_call` | `dofus-network/agent/planner.py:1239` | Requests a crossing and counts it as *sent* until it lands |
| `_travel_ask` | `dofus-network/agent/planner.py:1410` | How to reach the objective's map: indexed route, named edge, or direction |
| `ROUTE_STEP_LIMIT` | `dofus-network/agent/planner_utils.py:247` | `12` — a route that never gets nearer is dropped after this many attempts |
| `child_for_objective` | `dofus-network/agent/plan_stack.py:199` | Decomposes an objective into a child goal (equip, buy, …) |
| `PlanStack` | `dofus-network/agent/plan_stack.py` | Persisted child goals; a child must not pop because a read answered |
| `RulePolicy` | `dofus-network/agent/runtime.py:155` | Trilingual baseline: `DofusNLPEngine` first, compiled regexes second, `None` + `last_no_call` otherwise |
| `NNPlanner` | `dofus-network/agent/planner_nn.py:31` | Extends `QuestPlanner` (and `PolicyReplay`) with neural proposals |
| `_retire` / `retirement_report` | `dofus-network/agent/planner.py:3024` / `:3014` | Skip-reason accounting per session (`reason xN` lines) |
| `score_quest` | `dofus-network/agent/quest_manager.py:91` | Explainable quest ranking: ready (+100), level fit (−15 off-band), locality |

## Call flow

```
autopilot.run (autopilot.py:2433)
  → policy.choose(obs)                      # RulePolicy or NNPlanner
  → QuestPlanner.plan_objective             # planner.py:3122
    → _plan_objective_impl                  # planner.py:3135
      → child_for_objective                 # plan_stack.py:199 — unmet precondition?
        → plan_stack.push/pop               # child survives across steps
      → _travel_call                        # planner.py:1239 — bounded crossing
        → _travel_ask                       # planner.py:1410 — route/edge/direction
  → List[{tool, args}] returned to the executor
```

`_plan_objective_impl` normalises `objective_id` → `id`, reads `type_id` and
params, and branches: if a child goal exists and differs from the stack top it
pushes it (`parent="objective"`); stale non-objective stack frames are popped
first. Travel branches call `_travel_call`, which wraps `_travel_ask` and counts
the border it decides to ask for.

## State shapes

- **Goal calls**: `{"tool": str, "args": {...}}` — empty list when the objective
  is unsupported (`plan_objective` docstring).
- **Observation** (`obs`): carries `map_id` (via `map_id_of`), player coords,
  quest/dialog state pushed by the page's `state.snapshot`.
- **Plan stack entries**: `{kind, args, parent}`; the planner only pops frames
  above an `objective` frame when a new child displaces them.
- **Travel budget keys**: per-border `(from, to)` keys; `_returns` counts return
  legs per travel key and stops planning a return once its budget is spent
  (`planner.py:3249-3258`).

## Invariants

- **A border is counted when sent, not when it lands.** `_travel_call` counts
  whatever the step asks for — by map id or by direction — because a route asks
  for a *sequence* of borders; a budget keyed on distance to the final target
  cannot see a broken border (live bounce of 2026-11-04: first hop of a
  four-crossing route refused eight times). **Twice is the bound.**
- **A destination the routing graph does not know is not a `ChangeMapMessage`
  into the void.** `_travel_ask` falls back to the edge the objective's own text
  names ("click the right edge"); no quest id is involved. The client can only
  cross an exit of the map it is on — handing it a far map id earns
  "not adjacent" (live: `nav.goto {map_id: 698953}` re-sent nine times).
- **Failing routes die.** A route that keeps failing to come nearer is dropped
  after `ROUTE_STEP_LIMIT` (12) attempts, otherwise a two-map bounce repeats
  until the run ends.
- **The quest table is lazy.** ~19 MiB load on first quest access only;
  farm/order goals never plan a quest, so they never pay it
  (`QuestPlanner.__init__`, `planner.py:109`).
- **Safety decisions stay boolean.** `continuous_routing.py` replaces
  if/else branches with learned gating *only* for decision/routing code;
  `schema.validate_call`, `_should_stop`, `_farm_allowed`, kick-signature
  guards, and `BattleSolver` castability stay hard masks (module docstring).

## Tests

```sh
# from repo root
python -m pytest dofus-network/agent/test_planner_steering.py
python -m pytest dofus-network/agent/test_stack_mode.py
python -m pytest dofus-network/agent/test_policy_replay.py
python -m pytest dofus-network/agent/test_nn_proposal.py
python -m pytest dofus-network/agent/test_e2e_pipeline.py
```

Travel/quest suites live in `dofus-network/agent/regression_suites/nav.py` and
`quest.py` and run inside the full gate (`dofus-network/agent/regression.py`).

## Known gaps

- `_travel_ask`'s direction fallback reads the exits the page reports; at this
  HEAD the page-side exits builder discards edges whose picked map object
  carries no neighbour id (the reverted bridgenav fix). The planner's route
  search therefore sees fewer borders than the offline map graph holds. See
  `docs/agent/quests-nav.md` § Known gaps.