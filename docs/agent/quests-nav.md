# Quests & navigation — the page-side quest/nav surface

Documented against HEAD `104a2aa`. All line numbers are from that tree. "Page"
means `scripts/mobile-disguise.js`, the script the host injects into every
client window; "executor" means `dofus-network/agent/executor.py`.

## Purpose

This is the quest and movement surface as it exists on the client page today:
`quest.advance` (talk/accept/claim), `nav.goto` / `nav.follow` (crossing and
walking), the map-details builder that feeds them (`_agentMapDetails`), and the
Python-side helpers that resolve zaaps and score quests. The quest *claim*
gate — the invariant that keeps the agent from getting the account dropped —
lives here.

## Key symbols

| Symbol | Location | Role |
|---|---|---|
| `quest.advance` handler | `scripts/mobile-disguise.js:12306` | Answer/talk/accept/claim one quest step |
| `_questClaimCheck` | `scripts/mobile-disguise.js:4224` | The claim gate (see Invariants) |
| `nav.goto` handler | `scripts/mobile-disguise.js:9758` | Cross a border or walk to cell/npc/map |
| `nav.follow` handler | `scripts/mobile-disguise.js:9731` | Follow target |
| `_agentMapDetails` | `scripts/mobile-disguise.js:7502` | Map facts: exits, neighbours, terrain, npcs, interactives, groups |
| exits construction | `scripts/mobile-disguise.js:7563-7606` | Per-direction exit list incl. tutorial `blocked` and border-geometry `inferred` fallback |
| `_loginCooldown` | `scripts/mobile-disguise.js:3788` | Login press cooldown / ban state feeding `session.login` |
| `_agentSnapshot` | `scripts/mobile-disguise.js:4737` | The post-action state snapshot |
| `Executor._nav_goto` | `dofus-network/agent/executor.py:2001` | Python side: x/y or zaap name → nav.goto args |
| `Executor._resolve_zaap` | `dofus-network/agent/executor.py:1980` | Zaap name → coords via the Sentinel zaap table |
| `score_quest` | `dofus-network/agent/quest_manager.py:91` | Explainable ranking: ready +100, level band −15, locality |
| `QuestAdvanceProbe` | `dofus-network/agent/quest_probe.py:40` | Classifies whether an advance landed (`is_complete`, `classify`, `persist_unresolved`) |
| nav/quest regression suites | `dofus-network/agent/regression_suites/nav.py`, `quest.py` | Bounded travel, doorless maps, advance shapes, accept planner |

## Call flow

```
executor (directive backend)
  → POST /directive {tool: "quest.advance" | "nav.goto", ...}
  → page __agentDirective → _agentHandlers[key]        (see docs/farm/bridge.md)

quest.advance:
  dialog already open?
    args.close && !isInDialog → success {stage: "dialog_closed"}   # :12316
    args.accept === true → dialog must be offering exactly this quest id
      → QuestStartRequestMessage (5 s in-flight window, :12358)
    else → NpcDialogReplyMessage{replyId} via gui.npcDialogUi._uiReplyHandler
  claim step → _questClaimCheck(qid, oid) → QuestObjectiveValidationMessage

nav.goto:
  _agentMapDetails() → exits[]
  exactly one target: cell | npc_id | direction | map_id     (:9752 comment)
  adjacent map → walk onto its border cell, client transition fires
  direction → exitFor(direction); door step-off handled by _agentWalkOntoDoor
  far map → reported with this map's exits, not crossed
```

Python side: `Executor._nav_goto` (`executor.py:2001`) accepts `{x, y}` or
`{zaap}`; a zaap name is resolved against the Sentinel table
(`_resolve_zaap`, `:1980`) and an unresolvable name fails with a message that
names the Sentinel URL.

## State shapes

- **Map details** (`_agentMapDetails` result, `:7666-7687`):
  `{map_id, cell, x, y, terrain, neighbours, exits, doors, npcs, interactives,
  groups, group_count, groups_scan, transition}`.
- **Exit entry** (`:7602-7605`):
  `{direction, map_id, blocked, inferred, cells[≤6]}` — `blocked` carries the
  tutorial gate (`can_change_map`) so the planner routes around it before
  spending the walk; `inferred` marks border-geometry fallback cells.
- **NPC entry** (`:7609-7616`): `{npc_id, actor_id, cell, name, has_quest,
  has_exclamation, has_question, quests_to_start, quests_to_valid}` (≤20).
- **Interactive entry** (`:7626-7631`): `{elem_id, cell, skill_uid,
  enabled_skills[≤4], element_type_id, is_door, name}` (≤12).
- **Terrain** (`:7634-7663`): one hex digit per 4 cells, bit 0 of `l` =
  walkable; cached per map object (`window.__agentTerrainCache`).
- **Quest claim verdict** (`_questClaimCheck`): `{ok, reason?, error?}` with
  reasons like `objective_not_in_client_model`.

## Invariants

- **The claim gate.** `QuestObjectiveValidationMessage` is a *claim*; the
  server checks it against its own quest state and an unexpected claim ends
  the connection (recorded as `serverDisconnecting`/`SERVER_GONE` within a
  second of the packet, `:4210-4223`). The client quest model lags, so a claim
  is sent only when all of these hold *at this instant*: the model says this
  is the current objective; it is `CAN_BE_FINISHED`; any counter it carries is
  complete; its type is one the client may report; no earlier claim of this
  pair ended the connection; nothing refreshed state or changed map moments
  ago.
- **Quest accept reaches the wire only for the offered id.** `quest.advance
  {accept: true}` runs *before* the reply path (which always sends something);
  a stale or invented quest id is refused with `quest_not_offered` and the
  offered id reported (`:12334-12356`). A second accept inside the 5 s
  in-flight window is blocked — the shape of the 287-refusal loop.
- **Closing a dialog that is already gone is success**, not a failure
  (`:12316-12323`); retrying it lost three steps per close (live 2026-10-29).
- **nav.goto takes exactly one target.** `cell` walks on this map; `npc_id`
  stops adjacent (`_movePlayerOnMap(cell, true, …)` — `false` would path onto
  the occupied cell); `direction` leaves by that edge; `map_id` crosses only if
  adjacent, and a far map is *reported* with this map's exits. Hand-sent
  `ChangeMapMessage` is never used: the server refuses an edge hop from
  anywhere but the edge cell (`:9740-9752`).
- **Standing on a door is not stepping onto it** — a second "leave" from the
  door cell is a no-op unless the character steps off first (measured
  2026-10-29); `_agentWalkOntoDoor` handles the off-then-on route and reports
  it via `via`.
- **Tutorial gates ride on the exits themselves** (`:7563-7569`): a caller
  seeing only `left: 1234` cannot know the crossing will be refused.

## Tests

```sh
# from repo root — page-side node checks (all under tools/, ls-verified)
node tools/test_quest_accept.js
node tools/test_quest_catalog.js
node tools/test_quest_progress.js
node tools/test_nav_walk_beside.js
node tools/test_nav_doorless_exit.js
node tools/test_nav_edge_step_off.js
node tools/test_door_arrival.js

# Python side
python -m pytest dofus-network/agent/test_e2e_pipeline.py
```

Gate suites: `regression_suites/nav.py` (`test_doorless_map_asks_for_the_neighbour`,
`test_objective_travel_is_bounded`, `test_return_bound`, …) and
`regression_suites/quest.py` (`test_quest_advance_shapes`,
`test_quest_area_rejects_the_prompt_echo`, `test_stuck_objective_retired`,
`test_quest_accept_planner`, …), wired into `regression.py`'s `run()` at
`:16653-16661`.

## Known gaps

- **bridgenav exits-discards is PRESENT (the fix was reverted).** At this HEAD
  `_agentMapDetails` reads neighbour ids only from the one picked map object
  (`map[keys[d]]`, `:7577`) and `if (nid == null) continue;` (`:7580`) discards
  every edge whose picked object names no neighbour. The fix landed in
  `1288933` (w52-fix-bridgenav: neighbour ids from all live holders —
  `isoEngine.mapData`, `mapRenderer.map`, fight-manager map — `exits_source`,
  flagged-only exits with `map_id: null`, direction crossings via
  `isoEngine.gotoNeighbourMap`) was reverted by `544b041`, which also deleted
  its test `tools/test_map_details.js`. Consequence today: on a map whose
  picked object carries no neighbour ids, `exits` comes back empty even though
  the offline graph knows the edges, and `nav.goto` stalls where a manual edge
  walk would cross. What survived the revert: the border-geometry `inferred`
  fallback for edges that *do* have a neighbour id but no flagged cells
  (`:7583-7599`, the 2026-12-07 fix), and nav.goto's door/step-off machinery.
- `tools/test_map_details.js` does not exist at this HEAD — there is no node
  test pinning exits/neighbours behaviour.