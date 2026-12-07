# Failures and exact errors

Recorded once per approach. No approach is retried unchanged.

## 2026-12-03 — git state and LFS

Command: `git status --short --branch` in `/home/sao/Documents/dofus-emu`

Impact: git-lfs filter-process may fail if git-lfs is not installed. The repository had a history rewrite on 2026-11-07 that reduced `.git` size and moved documents to `docs/archive/`. If LFS is needed, install git-lfs or use `--no-lfs`.

## 2026-12-03 — proto extractor module resolution

Command: `DOFUS_CLIENT_VERSION=e2725d96ce82 node proto/extract_protocol.js`

Cause: `@babel/parser` was installed in `capture/node_modules`, not repo root. Fixed by running with `NODE_PATH=/home/sao/Documents/dofus-emu/capture/node_modules`. The `proto/` directory contains schema extraction tools that require Node.js dependencies from the capture directory.

## 2026-12-03 — guest OAuth authorize blocked by WAF (measured)

Command:

```bash
python3 -c "import requests,..."  # POST /token/create-guest then GET /login/ankama-guest
```

Observed result: `POST /token/create-guest` returned `200` with a guest token. `GET /login/ankama-guest?...` returned `HTTP 202` with an AWS WAF JS challenge page (`window.awsWafCookieDomainList`, challenge script) instead of a code redirect. Headless deeplink watcher (`auth/deeplink.js`, 45s) captured no `dofustouch://authorized` navigation; last URL remained the guest authorize URL.

Impact: fully unattended guest-account provisioning/login is blocked in this environment without a WAF-capable browser solve. Token exchange/refresh code is implemented (`auth/exchange.py`, `auth/refresh.py`, `auth/auth.py`); first-login code capture requires human/browser handoff.

## 2026-12-03 — headless client smoke: no live game WS frames

Command: `DOFUS_INSTANCE=selftest2 ... timeout 30 node capture/driver.js` against `http://127.0.0.1:8765/standalone.html?capture=1&appVersion=3.14.3&buildVersion=1.74.8&versionCode=3014003`

Observed log tail:

```
[driver ...] console.log: [capture] hook installed {"instance":"selftest2","generation":"web-boot","pageSeq":0,"dropped":0,...}
[driver ...] console.log: [CordovaShim] Standalone Cordova environment shim initializing...
[driver ...] console.log: [CordovaShim] Dispatching deviceready event...
[driver ...] log.error: Failed to load resource: the server responded with a status of 404 (Not Found)
[driver ...] duration elapsed, stopping
```

Impact: capture hook installed, but no live Dofus game-server WebSocket frames were captured in the 20s smoke (no authenticated session/live server connectivity). Capture pipeline verified instead with synthetic wire smoke tests (`wire/smoke`, `play_smoke.jsonl`, `playtime.jsonl`, `unknown.jsonl`) and collector kill -9 resume test.

## 2026-12-03 — reconciliation with coverage.md and server scaffold

- **Emulator status**: `coverage.md` now documents that `server/` provides a loopback Primus scaffold (M0 `/__identity`, M3 policy core, verified SMOKE-OK). The original "no emulator in this repository" verdict is outdated; a local scaffold exists.
- **T1–T6 remain UNSUPPORTED** for production client → local session, but the server scaffold is a working foundation for M0/M3 verification.
- **Harness validation**: bridge-based directive POST to `127.0.0.1:8893` is functional; `node harness.js selftest` → `BRIDGE-OK`. Raw-Primus + crypto blockers removed; `login` NOT encrypted; order/names corrected from `client/beautified`; `HelloGame`, `ProtocolRequired`, `CharactersList`, `CharacterSelectedSuccess` all present in current code.
- **Known gaps**: `KNOWN_GAPS.md` G5 (forecaster dark), G6 (verifier head circular), G8 (test gate removed) still apply. M1a-1 (unmodified client + real login, synthetic=false) still not verifiable without production capture.
## 2026-12-06 — live bridge bug hunt (mobile-disguise.js handlers)

Drove the logged-in instance (Myai) through the directive bridge: read tools,
error paths, walks, edge crossings, quest claim, UI windows, fight/farm loop.

Bugs found and fixed in `scripts/mobile-disguise.js` (all verified live after):

- `nav.goto` accepted out-of-range cells: cell 99999 sent a
  `GameMapMovementRequestMessage` and answered ok; session disconnected
  moments later. Now refuses outside the map grid (0..559).
- Two outstanding movements: manual `_movePlayerOnMap` calls (step-off, door
  walk, same-map walk, fight.join, quest talk walk) raced the previous walk's
  confirmation; server answered the second request with
  `GameMapNoMovementMessage` and both walks died. All manual walks now go
  through `_agentWalkCell` (the client's own `cancelMoveAndDo` gate).
- Step-off crossing used `gotoNeighbourMap` for the walk back; that call
  cancels actor movement to retry itself, dropping the step-off callback, so
  the crossing never fired. Replaced with manual walk-back + `_requestMapChange`
  on arrived==cell.
- Fabricated exits: border-geometry inference invented exits where the client
  flags none (map 145490435 bottom). Every inferred cell was refused by the
  server. Inference now only runs when `getChangeMapFlags` is unavailable;
  direction/map fallbacks only fire on doorless-exit interiors.
- Door fallback reported the neighbour id as `to_map` while walking a door to
  a different map. Now reports the door's actual destination.
- `fight.pass` answered ok outside any fight; `nav.follow` answered ok when
  the commander was unavailable. Both now refuse/propagate.
- `ui.close_window` failed on display paths ("grimoire > spells") that
  `getOpenWindows` itself reports; manager keys are plain ids. Suffix stripped.
- FarmBot scope bug: `openFight`/`closeFight` and the `GameFightEndMessage`
  record called `_agentSnapshot`/`_challenges`/`_battleLog` by bare name from
  a scope where they are undefined (`ReferenceError` at every fight end;
  session counters frozen at fights=1/wins=0/xp=0, `last_fight_end` null).
  Now via `window.__agentSnapshot/__agentChallengeList/__agentBattleLog` with
  per-field guards; xp/kamas fall back to the end message's own results;
  monster count recounts after the board loads and falls back to dead
  non-self results. Verified: wins=1, kills=2, xp counted.
- `farm.start` with no monster/resource only arms the bot (character idled
  beside three groups answering ok). Result now carries `armed_only: true`.
- Snapshot `transition.incoming` logged every message twice ('data' envelope
  + named emit), halving the 20-row window. Adjacent twins deduped.

Findings not fixed:

- Edge crossings occasionally fail on first attempt (~1 in 4 hops in the
  southern pocket: walk stops short or server ignores the change); the
  planner's retry/edge-rotation covers this, single-shot callers see ok with
  no map change. Handler now records `walk_stopped_short` evidence.
- Zaap element 513208 never carries a skill in the renderer list we read
  (even adjacent), so `tap.interactive` refuses it with `skill_uid_required`.
  The planner passes recorded skill_uids in some contexts; the walk-to-zaap
  flow needs the contextual-menu path the client uses for skill-less objects.
- `quest.advance {quest_id}` for an unknown id still sends
  `QuestStartRequestMessage` once and answers ok (now flagged
  `unverified: true`); the Python side retires a quest after three
  unactivated attempts. A bogus id therefore costs one junk packet.
- Astrub City (subarea 95, quest 4278 objective 14068) is not reachable
  overland from the southern pocket (12 maps fully explored live); entry is
  via zaap fast-travel, blocked by the skill-less interactive above.
- Host process exited twice during the session with no crash file
  (watchdog/user relaunch recovered it); cause unestablished. Note the host
  also accepts a second `--launch` process instead of forwarding on Linux,
  binding the bridge fallback port (8895) — launch one host only.

Evidence: node harnesses `tools/test_nav_edge_step_off.js`,
`tools/test_nav_doorless_exit.js`, `tools/test_nav_walk_beside.js` pass
(46 assertions); live retests after each fix on the reloaded build.

Addendum (same day, later): the skill-less element 513208 is not a zaap — the
planner already knew it as map 145490432's only element, targeted by a
QuestObjectiveFreeForm (planner.py `_free_form_calls`). Probed live with
`debug.inspect`: the client's InteractiveElement for 513208 has
`enabledSkills: []`, `disabledSkills: []`, `elementTypeId: -1` in both
renderer lists, at any distance. `tap.interactive` now falls back to the
client's own skill-less path — `gui.openContextualMenu("interactive", el, pos)`
— returning `via: contextualMenu, unverified: true`; the menu that opens
offers only Cancel, so the element remains unusable on this build's data
(the healthy corpus shape, elementTypeId 155 with a skill instance, is not
what this build's map data assigns). `tools/test_interactive_use.js` still
passes (its stub has no menu API, so the refusal path is preserved).

Addendum 2 (same day): Astrub City (subarea 95, quest 4278 objective 14068)
is unreachable from the spawn component on this build. Evidence chain:

- Live graph exploration (trek2/trek3/trek4): spawn pocket = 12 maps
  (y -62..-59); Kanojedo = 2 maps (146014208 port, 146014720 zaap);
  Belladonna = 4 maps (145752064 zaap, 145752576, 145752833 keeper 3908,
  145752835 dead end subarea 875). No exits between components except boats.
- Boat network (Jarl's Mariner 3890 at 947/Kanojedo/Belladonna) is a closed
  triangle: 947 -> Kanojedo; Kanojedo -> Belladonna + Albuera; Belladonna ->
  Kanojedo + Albuera (= 947 dock). No Astrub service. Master Jedo (3914,
  Kanojedo) is an intro NPC, not transport.
- Map 145490435's relay-served JSON has zero bottom-flagged cells under the
  client's own getChangeMapFlags logic (computed offline); the server also
  refused ChangeMap to its bottom neighbour 145490436 from six candidate
  cells. The enclosure is build data (assets 3.4.6_Mmz), not a shim bug:
  pristine mode is the JS facade compat table (compat-shim.js), unrelated
  to map flags, and skills are server-assigned (513208's empty skill list
  is server data; the healthy corpus shape with type 155 + skill is from an
  older build).
- Zaap travel works mechanically (generic tap on type-16 terminals ->
  ZaapOpenDialog flow -> teleporterList window; verified on Belladonna and
  Kanojedo) but the server list contains only VISITED zaaps
  ([145752064, 146014720] inspected live). Astrub's zaap (map 191102976)
  stays locked until visited, and no route visits it.
- `tap.interactive` gained a teleporter branch: when the server list has an
  entry for the current map's coords, `teleport_map_id` sends
  TeleportRequestMessage with the server entry's type/mapId (the buttonOk
  wire action; rows are a virtualized table with no DOM nodes to tap).
  Verified refusal for the unvisited Astrub map listing available entries.
  Skill 184 is generic object use (513196 is the inn door, measured: using
  it transported the character into the inn), NOT a zaap marker.

Addendum 3 (same day): Keeper of Belladonna's Dungeon lead tested to
exhaustion. Zaap teleport positive path verified (Kanojedo -> Belladonna,
50 kamas charged). NPC 3908 on 145752833 is not the keeper; the keeper is
4737 on 145752835 ("Larizia" on second talk). Talking gave key item 18986
and completed quest 4280 (removed from active; finished count 7). No door
exists to use it on: 833 and 835 both report zero interactives after
settle, 835 exits only back to 833, far-cell walk probes (28/84/140/210)
produce no transition and the key stays in inventory. Second talk text:
"Belladonna seems to have left his domain for now" — the dungeon is
flavor-closed in this build's data. Objective 14068 (Astrub City) still
unreached; no new area opened. Also observed: snapshot dialog state lags
one talk behind (read after talk shows the previous NPC's dialog); poll
until dialog.npc_id matches the intended NPC before replying.

Addendum 4 (same day): quest chain 4284 completed (Jedo tour: Kanojedo
208 -> training hall ground 146800640 via tap 513201 -> first floor
146801664 via stairs 513197 -> last floor 146800642 via stairs 513200 ->
talks at each floor). 4282 advanced to 14018 "Take the zeppelin to Astrub
once quest4284 is complete" (dock map 146014465 = top neighbour of
146014208 in its JSON). Zaap travel verified both directions between
Belladonna 145752064 and Kanojedo 146014720 (50 kamas). Keeper 4737 gave
key item 18986; quest 4280 completed by talking to 3908 on 145752833.

Unresolved: no exit from training-hall ground floor back to 146014208 was
found. Entry was tap-use on 513201 (208 side). Ground-side renderer lists
(identifiedElements and interactiveElements, probed repeatedly) contain
only the stairs object 513197; map JSON midground has no door graphic
either (only 513197 carries an id). Walk-onto probes (316/317/328/329/
330/340/343/344/406/437), direction-door fallback, NPC dialogs (Jedo,
Bellaphone master 5001 incl. transformation, class master 3868) offer no
exit. Character is currently inside the hall (level 16, Bellaphone
transformed, stats 300). Suspected same class of build-data gap as
513208's missing skills: the ground-side door object is absent from this
build's data. Zeppelin boarding object candidate 513205 (146014208 cell
142) still untested because it needs being back on 208.

Addendum 5 (same day): training-hall exit (146800640 -> 146014208) not
found after exhaustive probes: walk-onto on cells 315/316/317/323/328/
329/330/340/343/344/406/437/438, step-off-and-back on 329/437, DOM
leave/exit/quit scan (none visible), Jedo dialogs on all three floors
(tour/fight/class-info replies only), Bellaphone master incl. transformation
removal, class masters 3868/3854/3882 (transformers only), renderer lists
contain only stairs 513197, map JSON midground has no door graphic/element
with id besides stairs. Entry was tap-use on 513201 from 146014208;
ground-side counterpart object is absent from this build's data (same
class of gap as 513208's missing skills). Character remains inside the
hall (free to move between its three floors). Zeppelin dock 146014465 is
146014208's top neighbour in JSON; boarding candidate 513205 (cell 142 on
146014208) still untested pending an exit.

<<<<<<< Updated upstream
<<<<<<< Updated upstream
Addendum 8 (same day): input-data fixes. (1) Snapshot NPC names were
always null: _listNpcActors read si.name/d.name/a.name, but the resolved
name lives at actor.data.npcData.nameId (already a UI string on this
build). Producer now reads it first; live snapshot shows "Master Jedo",
"Class-Changing Sorcerer", "Procrastinator" on 146801664. (2) Dialog
staleness is now measurable: _agentDialogState stamps seq (increments on
content change) + age_ms; world_state parses dialog_seq/dialog_age_ms
into WorldState and to_dict context. Verified live: seq 1->2 on talk
open (age 590ms), ->4 after close; age grows between polls otherwise.
An additive `actions` field on NPC rows was reverted to keep
test_npc_actor exact-shape green. Snapshot payload audit: 71KB total,
prices already capped (20 rows), no bloat fix needed there.

Addendum 9 (same day): snapshot UI/DOM input gaps closed.
- Structured windows now ride the snapshot (snap.windows from
  _agentUIState, previously dropped after deriving ui_open/top_window):
  per window {type,title,close_button,buttons,inputs,focused}, bounded
  by the producer (24 windows).
- _agentUIWindows lookup used the display path ("grimoire > spells") as
  the manager key, so every tabbed window vanished; now splits the tab
  suffix like _agentCloseWindow. _agentWindowDom also learned the
  rootElement key (equipment window previously reported no DOM at all).
- Button scan: wui buttons are divs; the <button> tag query found none.
  Now scans visible [class*=Button] with own-text then descendant-text
  fallback and class preserved. Live: grimoire shows selector/sort/+-
  controls; equipment shows category filters, Bank, quantity input.
- world_state.py: "windows" registered in ENCODED_TOP (typed, not
  encoded), parsed into WorldState.windows and to_dict context.
  dialog_seq/dialog_age_ms from Addendum 8 ride the same path.

Addendum 10 (same day): snapshot input completeness continued.
_agentWindowFocused now uses mgr.getLastFocusedWindowId() (measured on
this build's managers; field guesses read undefined). snap.controls
added: bounded digest of visible [class*=Button] DOM nodes outside
window-manager windows (fight HUD leaveButton/tacticalMode/fightLock,
popup OK buttons), menu-bar icons excluded (already in menu_icons).
world_state.py: "controls" typed like "windows" (ENCODED_TOP, parsed
into WorldState.controls, carried in to_dict context). Verified live:
grimoire focused resolves, fight controls captured mid-fight, surrender
via leaveButton + ConfirmPopup yesButton still works.
=======
=======
>>>>>>> Stashed changes
Addendum 6 (same day): canvas-tap avenue tested. ui.tap gained a
client_target 'cell:<id>' branch (isoEngine._tapInteractive at the cell's
screen position, mirroring close:<window>); test_ui_tap_client_target
still passes. On ground floor 146800640 the arch graphics at cells
284/323 (401550) refuse the tap (return false): scenery only, not in
_getAllInteractives. identifiedElements/interactiveElements re-probed
settled near the arch: still only 513197. No door object exists
ground-side in this build's client data; entry from 146014208 was
tap-use on 513201, whose counterpart is absent here. Walk-onto, dialog,
DOM and renderer avenues all exhausted.

Ingball fight (Jedo reply 1, 0% resistance): soft-locked — Bellaphone
spellbook (melee hammer only) cannot damage the ~49,987 HP dummy beyond
glyph self-ticks; bot plan reports no_mp/no reachable cast. Escaped via
fight UI .leaveButton -> ConfirmPopup .yesButton (ui.accept_window does
not cover this popup: no getValidateBtn/getConfirmBtn/getOkBtn/
getApplyBtn). Fight persisted across relogin until surrendered.

Addendum 7 (same day): remaining training-hall exit avenues exhausted.
All 13 ground-floor class masters are Bellaphone transformers (level
50/100/200 + remove; no leave reply). First-floor Jedo replies 1-4 start
Poutch Ingball fights (resistance choice); with the real spellbook the
auto-fighter still deals ~26 dmg/round to the ~49,987 HP dummy (bot
spell choice ineffective here; surrender via .leaveButton ->
ConfirmPopup .yesButton verified twice). Class-Changing Sorcerer 3920
peeked only (no class change chosen). Canvas tap on arch graphics
(401550 at cells 284/323) via new ui.tap client_target cell:<id>
(isoEngine._tapInteractive) correctly refused: scenery, not clickable.
Renderer lists on 146800640 contain only stairs object 513197 in every
probe. No exit from the hall exists in this build's client data; the
entry door counterpart object is absent ground-side. Zeppelin route
(513205 on 146014208 -> dock 146014465 -> Astrub) remains untested
pending an exit.
<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes

Addendum 11 (same day): rules->model shrink slice 1. dialog_policy:
deleted dead discrete rules _needs_travel/_travel_bias (zero callers;
the scorer's fact block now also carries the DiscoverMap case the old
rule had: verified travel_probability==1.0 for a DiscoverMap objective
with no map_id); elemental-build choice deduplicated into one
_elemental_matching helper used by both rank_dialog sites (primary +
tie-break). planner: start-refusal retirement consolidated into
_retire_start (both sites; plan-loop site now also records
_start_refused, aligning code with its own comment). Net LOC:
dialog_policy 565->546, planner 4851->4859 (helper ahead of site
dedupe), combined -11 with two duplicated rule expressions removed.
Offline smoke: elemental primary picks earth for a strength build;
DiscoverMap/other-map travel facts = 1.0. Full regression gate result
PENDING (background run sh_24d0c7d56001i6CKHkChR5Q6pJ at time of writing;
do not cite as passed until it completes). Next candidates: NNPlanner
deterministic fallback paths (planner_nn.py) duplicating QuestPlanner
rules, consult_gate floor coverage (model-first where margin allows).

Addendum 12 (same day): rules->model shrink slice 2 -- total orphan removal.
Repo-wide single-pass AST/token scan (agent+tools+ai) found 16 zero-reference
top-level defs; all deleted totally (no stubs left): commands.command_row,
features.objective_features_world, latent_mind.symlog_inv,
map_relations.feature_row_for, persistent_memory.parse_key,
plan_stack.next_goal, ranker_loader.load_ranker (+55 lines and its now-dead
REQUIRED dict + 6 imports), schema.add_capability, tool_dataset._example_id,
weight_space._set/load_sidecar/onnx_tensor_shapes, regression_utils.
_builder_host_sources. objective_utils.py (22-line shim, zero consumers;
quest-suite count check contributed 0) deleted as a file; its two references
removed (regression_suites/quest.py, tools/mutate_cause_gate.py OBJ_UTILS
constant, itself orphaned). Stale comments naming dead functions fixed in
ai/lexical_policy.py and tools/check_case.py. Fallout imports removed
(map_relations.Sequence, regression_utils.re, tool_dataset argparse/hashlib/
Counter/Iterable/Sequence/Tuple, weight_space argparse/shutil/time/datetime);
schema.py latent undefined-Tuple fixed. Two re-export mistakes caught by the
gate and restored with noqa rationale: planner_nn ToolBiasTracker/
apply_tool_bias (test_calibration, tools/test_fit_tool_bias import from
planner_nn) and planner.map_walk (regression patches planner.map_walk).
Kept after verification (real ai/ callers): ensemble.fit_listwise/soft_targets,
schema.capability_descriptions. Verification: 79 unit tests OK
(test_weight_space/history_block/tool_registry_vs_head/layers/policy_replay/
problem_nn/planner_steering); targeted regression sections RAN clean
(dialog x7, quest objective x2, starts, fork, npc rotation, page_s_word);
full gate 2469 checks / 6 failed -- all pre-existing or concurrent-session
(build counts, encoding in their regression.py:3073 + kaggle tools, corpus
labeller x3, combat timing 37ms under load avg 13.8). Zero references to any
deleted name remain tree-wide. Net: ~255 deletions tree-wide vs HEAD.
Next: planner_nn deterministic fallback + consult_gate floor (model-first
coverage), then the two-featurizer retrain unification.

Addendum 13 (same day): rules->model shrink slice 3 -- model-first proposal.
NNPlanner.plan_objective now offers the model's top tool even when the rules
did not candidate it, provided planner_utils.args_for_tool can build real
args for this objective (empty dict = not applicable, so fight.join on a
text-only objective stays impossible -- existing quest check). Rule
candidates are never removed; the augmented candidate ranks by its own
score. Both source-checked strings in the quest suite preserved verbatim.
New coverage: agent/test_nn_proposal.py (4 tests: buildable proposal ranks
first with plumbing args; unbuildable top tool never proposed; no duplicate
when rules already offer it; no-model keeps rule order) + a quest-suite case
(model top nav.goto proposed with {"direction": "left"} on a freeform
objective whose only rule call is quest.advance). Bug found en route: the
quest suite's _Head fake never actually loaded its model (_ensure_model is
an external trigger, called by autopilot/tests, not by plan_objective) --
its checks had been passing on rule order alone; now explicitly triggered,
and all pass with the model genuinely active. Consult-gate widening
evaluated and REJECTED with evidence: models/consult_gate.dedicated.json
records the fitted floor (1.05) as not installed -- deferring low-margin
rows to rules trades +0.40pp label agreement for a significant -0.46pp task
optimality on val.jsonl; the dedicated head already runs ungated by design.
Verification: 128 unit tests OK (test_nn_proposal/consult_gate/policy_replay/
problem_nn/planner_steering/stack_mode/calibration); quest objective sections
clean. Full gate 2470 checks / 7 failed, none from this slice: Kaggle entry
stale (concurrent session edited tools/build_kaggle_entry.py CUDA template
without regenerating kaggle_entry.py -- diff verified unrelated), build
counts (pre-existing), encoding (their regression.py:3073 + kaggle tools),
corpus labeller x3 (stale manifests), combat timing 26ms under load.
Remaining rule mass (untouched, next slices): QuestPlanner candidate
cascade in planner.py (~4.9k lines, generation stays rule-side; proposal
extends it by one buildable tool), autopilot.py loop rules (~6.1k lines),
and the two-featurizer unification (retrain tool_policy on the
features.py layout first -- trainer-domain work).

Addendum 14 (same day): rules->model shrink slice 4 -- top-k model proposal.
The slice-3 top-1 proposal extended to top-k: NNPlanner.plan_objective now
appends up to PROPOSAL_LIMIT=3 unoffered tools, in descending model score,
that (a) the shared plumbing can build non-empty args for and (b) score at
least the best rule-offered candidate. Condition (b) was added after the
first top-k gate run failed the quest hunt check: zero-score tie-order tools
(nav.goto/quest.advance/farm.start at logit 0 under the fake head) were
being proposed merely for sitting early in _tools order; the hunt must plan
exactly [fight.join]. With (b): below-best never proposes, tie proposes and
the stable sort keeps the rule call first. 7 unit tests now pin: buildable
proposal, score-ordered multi-proposal (nav.goto + inv.equip on a hunt with
object_uid), unbuildable never proposed, no duplicates, below-best
suppressed, tie behavior, cap of 3 (patched plumbing). Noted en route:
quest.join is buildable in args_for_tool but absent from the model vocab
(only quest.list/quest.advance), so it can never be model-proposed.
Verification: 131 unit tests OK; quest sections clean; full gate 2470
checks / 7 failed -- none from this slice (build counts pre-existing,
encoding + single-instance addressee shape = concurrent session's files,
corpus labeller x3 stale manifests, combat timing 21.5ms vs 20ms gate
under load). LOC: planner_nn.py 174 -> 212 across slices 2-4 (proposal
machinery ~35 lines, dead-import removal offsets), planner.py 4859 -> 4852,
test_nn_proposal.py new (~110 lines). Remaining rule mass unchanged:
QuestPlanner candidate cascade (planner.py 4852 lines; generation rule-side,
model now extends + re-ranks), autopilot.py loop rules (6087 lines),
two-featurizer unification pending retrain on the features.py layout.

Addendum 15 (same day): rules->model shrink slice 5 -- float32 feed bug +
deliver farm.start retired at the NNPlanner layer. FOUND: NNPlanner fed
float64 to a float32 artifact (tool_policy_31.onnx, input 'features');
every live forward pass raised InvalidArgument, was swallowed, and the
rule order returned -- slices 3-4 proposals never fired in production.
Fixed (float32 + session's own input name); the head now genuinely ranks
and proposes (verified end-to-end with the real artifact). DELIVER branch
farm.start append: first retired in QuestPlanner directly -- WRONG LAYER:
the sim teacher IS QuestPlanner (sim --policy planner), and the gate's
teacher floor collapsed 119 quests -> 0 (stall at first deliver quest),
plus the regression.py:623 farming-fallback check. Reverted there;
retired at the NNPlanner layer instead: when a model is loaded, the
plumbing-identical rule farm.start call (args == args_for_tool output,
DELIVER_TYPES only) is filtered and re-offered only if the head rates it
at/above the best remaining candidate. Measured on val.jsonl (566 deliver
rows, tool_policy_31): farm.start label in top-3 100%, and top-3 with
score >= quest.advance on 91.6% of farm-labelled rows. Real-model probe:
deliver fixture now yields farm.start {"resource": 1001} via proposal
(no 'why' -- plumbing origin). QuestPlanner keeps the branch as teacher
(sim back to exactly 119 quests / 148 objectives, max_repeat 1) and
rule-only fallback; buy-branch farming checks moved to NNPlanner+head.
Verification: 103 unit tests OK (incl. re-decision tests: farm-high head
proposes, farm-low head suppresses the rule call entirely); sim teacher
test and buy-branch clean directly; full gate 2470 checks / 9 failed --
none from this slice (build counts, encoding in concurrent files,
labeller x3, addressee shape, empty catches in agentbridge.cs, combat
timing under load). LOC: planner.py 4852 -> 4857 (teacher branch kept,
+5 comment), planner_nn.py 212 -> 247 (+float32 fix, filter, helpers).

Addendum 16 (same day): rules->model shrink slice 6 -- TALK quest.advance
retired at the NNPlanner layer. Same filter pattern as slice 5, generalized
to (tool, type-set) pairs: (farm.start, DELIVER_TYPES) + (quest.advance,
TALK_TYPES={1,9}). Equivalence: rule appends {"quest_id": int(id),
"npc_id": int(parameter0)}; args_for_tool quest.advance takes parameter0
for t in (1,9,3) -- identical on {1,9}. Anchor analysis: filtering happens
after NNPlanner's non-empty check, so an emptied candidate list still
reaches featurize/score/propose (best_offered = -inf when empty). Measured
on val.jsonl (tool_policy_31, 793 talk advance-labelled rows): advance in
top-3 at/above nav.goto on 98.4%. DELIVER quest.advance measured 93.7%
(303 rows, rivals incl. farm.start) -- deliberately NOT retired this slice
(one branch per slice; its farm.start interplay needs its own probe).
Real-model synthetic-fixture probe suppressed advance (fixture obs lacks
current_objective, which _obs_to_features keys on -- not a recorded talk
state); mechanism pinned by fake-model unit tests (advance-high proposes
plumbing-identical args; nav-high suppresses the rule call entirely) and
teacher intact (QuestPlanner still appends). Verification: 104 unit tests
OK; sim/buy/dialog/quest/npc-rotation sections clean directly; full gate
2470 checks / 9 failed, none from this slice (same pre-existing/concurrent
set as Addendum 15). LOC: planner_nn.py 247 -> 254, planner.py unchanged
4857 (teacher branch kept by design). Next candidate: DELIVER
quest.advance (93.7% measured) with a held-item probe, or the KILL_TYPES
fight.join append (args {"monster": parameter0} is plumbing-identical when
declared; visibility/spawn-wait state around it is not).

Addendum 27 (2026-12-06): map_attention live head trained the frozen trunk
too, and the trunk collapsed. `train_live` built its optimiser over
`model.parameters()`, so 200 epochs on 1,915 live rows jointly reshaped a
256-wide 4-layer attention stack. Measured on the exported ONNX: `h` had
std 2.5e-06 across rows and effective rank 1.000, both heads read a constant,
graph top-1 was 0.4659 = the base rate of slot 0 being positive, and
`leave_map_out_auc` 0.6557 lost to its own 0.6931 baseline while
`random_split_auc` read 0.2516 against a 0.9603 baseline. The tell was
`live_loss_final` 0.6094 sitting on the constant-predictor loss (0.6089) for a
29.8% base rate. The 5-fold arms still scored 0.834 because they train 8 live
epochs, not 200 -- short enough not to collapse, which is why the defect hid.
Fix: freeze everything outside `live_head` in `train_live` (the documented
design is a frozen trunk with a linear readout, and `head_payload` ships only
the head), and restore the flags in a `finally`. Verified locally: trunk drift
exactly 0.0, AUC 0.9826, h std unchanged. Also fixed there: the per-batch
counter was incremented after the batch loop and `history.append` had been
left outside the epoch loop, so `live_loss_final` was not the last epoch's
mean. Not a cause: the ONNX export is faithful (torch vs onnx max diff 6e-07
on a fresh model). Second, independent defect found while installing: every
Kaggle run trained on the *stale* dataset -- Kaggle held feature order
a2e4001a while the runtime expects bd85b0fdac88c48b, and `_default_data_dir`
gladly globbed the old copy under /kaggle/input, so no run had ever seen the
corrected directed routes. `kaggle datasets version` had not been run since
the dataset was rebuilt. The install gate caught it (feature-order refusal),
not the training report.


Addendum 17 (same day): rules->model shrink slice 7 -- DELIVER
quest.advance retired at the NNPlanner layer, held-item gated. Filter
extended: deliver advance is dropped only when the item is actually in the
bag (same int/str-key inventory check the planner branch uses); in
missing-item states it stays as the anchor the farm.start proposal is
measured against (slice 5). Equivalence: rule npc = parameter0 iff t==3
else parameter1; plumbing npc = parameter0 iff t in (1,9,3) else
parameter1 -- identical on DELIVER_TYPES={2,3,12}. Measured on val.jsonl:
advance-labelled deliver rows (held-item states) 303, head ranks advance
top-3 and at/above nav.goto/hdv.buy/inv.sell/farm.start on 93.7%. Residual
risk recorded: on the other ~6% the head outranks advance with a rival
(often farm.start, whose plumbing ignores inventory) -- bounded by
re-plan; autopilot stuck handling owns the tail. Real-model synthetic
held-item probe suppressed advance again (fixture obs lacks live
current_objective context; same caveat as slice 6) -- mechanism pinned by
fake-model tests: advance-high head proposes plumbing-identical args,
nav-high head suppresses the rule call against the travel anchor; QuestPlanner
teacher unchanged. Verification: 105 unit tests OK; sim/buy/quest sections
clean directly; full gate 2470 checks / 9 failed, none from this slice
(same pre-existing/concurrent set; Kaggle entry stale again from the
concurrent session's builder churn). LOC: planner_nn.py 254 -> 274,
planner.py unchanged 4857. Retired at the learned layer so far: deliver
farm.start, talk quest.advance, deliver quest.advance (held-item).
Next candidate: KILL_TYPES fight.join append -- args plumbing-identical
when a monster is declared, but visibility/spawn-wait/exhaustion state
around it is planner-owned and needs its own measurement split.

Addendum 18 (same day): rules->model shrink slice 8 -- KILL_TYPES
fight.join retired at the NNPlanner layer. Only the visible-target append
(planner.py "objective %d: fight") is plumbing-identical: args
{"monster": parameter0} vs args_for_tool {"monster": int(parameter0)}
when declared -- identical for int params, and the args-equality filter
cannot touch str-param or empty-args variants. Planner-owned neighbours
stay by construction: interior-room group_id join (visible-False path),
spawn-wait snapshots, dead-for-fight snapshot, explore fallback --
visibility/spawn/exhaustion state remains QuestPlanner-side (teacher runs
it during super()); only the final call choice is re-decided. Measured on
val.jsonl: fight.join-labelled kill rows (types 6/14, n=67) rank the tool
first on 100% -- small-n caveat recorded. Real-model probe: hunt fixture
yields fight.join {"monster": 4194} proposed first (no 'why'), travel
second -- the head genuinely handles the declared hunt now. One gate
check updated: quest suite's hunt assertion encoded singleton-list
equality from the pre-proposal era; now asserts first-call hunt with the
real id (zero-score buildable proposals may follow under the cap).
Verification: 107 unit tests OK (fight re-decision both directions;
interior-room group_id join pinned unfiltered); sim/buy/fork/quest
sections clean directly; full gate 2470 checks / 10 failed, none from
this slice (callback-atomicity + mutation-anchor = concurrent session's
bridge/live_data edits; rest pre-existing/concurrent set). LOC:
planner_nn.py 274 -> 278, planner.py unchanged 4857. Retired at the
learned layer so far: deliver farm.start, talk quest.advance, deliver
quest.advance (held-item), kill fight.join (declared). Remaining
plumbing-identical appends to audit: freeform _npc_talk_calls quest.advance
(npc choice is planner state, plumbing gives no npc_id -- not identical),
equip child inv.equip (preset/slot state -- not plumbing), MAP_TYPES
explore nav.goto (memory/avoid state -- not identical).

Addendum 19 (same day): rules->model shrink slice 9 -- branch audit +
MAP_TYPES explore retired at the NNPlanner layer. Audit of the remaining
planner appends (all read, verdicts recorded): _free_form_calls
tap.interactive -- args_for_tool has no such branch, never identical, NOT
retireable. _npc_talk_calls quest.advance -- npc chosen by priority/asked
state, plumbing gives {quest_id} only for t=0/KILL -- not identical. Equip
child inv.equip -- preset/slot from planner state, plumbing only from
params -- not identical. _travel_call/_travel_ask -- first-hop direction
forms; plumbing nav.goto returns the full destination map_id; identical
only in the adjacent map_id form, and travel is prepended across branches
-- needs its own cross-type measurement, deferred. MAP_TYPES explore
nav.goto -- plumbing exit-fallback {"direction": hint-or-first-unknown}
coincides with the memory pick whenever memory agrees; args-equality
filter therefore only ever drops calls the proposal re-adds byte-identical.
Measured: 639 type-4 val rows, ALL nav.goto-labelled, head ranks nav.goto
first on 100%. Retired as ("nav.goto", MAP_TYPES) pair; memory-picked
directions differing from plumbing stay rule-provided by construction.
Verification: 108 unit tests OK (MAP re-proposal pinned: identical args,
no 'why' = proposal origin; teacher unchanged); sim teacher + quest
sections clean directly; full gate result in the run log (failures all
pre-existing/concurrent if unchanged). LOC: planner_nn.py 278 -> ~285,
planner.py unchanged 4857. Next candidates: travel-call retirement
(adjacent map_id form only, cross-type nav.goto measurement), then the
autopilot.py settle/guard/retry audit.

Addendum 20 (same day): travel-call retirement REJECTED on measurement;
autopilot.py audit (6087 lines) classified. TRAVEL: _travel_ask returns
first-hop direction forms (multi-hop, blocked-target hint, spent-border
explore fallback); plumbing nav.goto returns the full destination map_id
whenever the objective names one -- identical only in the adjacent
unblocked map_id form. Cross-type val coverage for nav.goto-labelled rows
(tool_policy_31): talk rank1 82.1% / top3 100% (279 rows), deliver rank1
63.9% / top3 80.6% (36), kill 100%/100% (19, small-n), freeform rank1
73.6% / top3 100% (265). Retiring travel would suppress or re-order the
crossing in a fifth of deliver travel states (advance/farm executed from
the wrong map, refused, re-planned) -- below the bar every accepted
retirement met (>=91.6% with the label at/above the surviving anchor).
NOT retired; revisit only with adjacency-split measurement (val rows carry
no params/map distance) or a travel-specific head. AUTOPILOT audit:
guard() = contract plumbing (FORBIDDEN_TOOLS policy list, price floor,
validate_call shared with the encoder path) -- not learned decisions.
_fight_guard -> combat/fight_estimate.assess_call: explicit-target rule +
estimator allowed/blocked threshold (HP-loss limit, boss opt-in). This is
the first measurable autopilot candidate -- calibration rows exist
(fight_log estimate+outcome pairs) -- but replacement = train a threshold
head on them first (trainer-domain) and it is safety-critical (unattended
fights); NOT deletable behind existing coverage. _settle = completion
predicates + quiet windows (temporal plumbing, no corpus). _memory_veto =
bounds around an already data-driven failure store. _play_fallback =
already the AI-proposal path when the policy is silent. No autopilot
branch is deletable today; the fight-estimate threshold is the named
first candidate, gated on a training slice. No code changed this turn
(measurement + audit only); planner_nn.py stays 281 lines, planner.py
4857, gate state unchanged from Addendum 19.

Addendum 21 (same day): rules->model shrink slice 10 -- featurizers UNIFIED.
NNPlanner's host path now runs the 266-wide dedicated head
(models/tool_policy.onnx, 21 learned tools) on the shared
features.objective_features_history featurizer -- the same layout the
corpus generator, local_policy preview and PolicyReplay stack use. The
hand-built 42-wide _obs_to_features (pinned to tool_policy_31.onnx) is
DELETED (~48 lines); history comes from the planner's own ObsTracker
(records() feeds history_tokens exactly as in training). Also fixed en
route: sim --policy nn was pre-broken (NNPlanner rejected the ordering
kwarg sim passes) -- constructor now forwards it. A/B in the simulator
(400 steps, seed 7): 42-head NN = 0 objectives, stalled, max_repeat 399;
266-head NN = 148 objectives, 119 quests, max_repeat 1, not stalled --
exact parity with the rule teacher's pinned floor. That A/B, not fixture
probes, is the adoption evidence (synthetic-fixture probes with the 266
head suppress talk/hunt advance/fight choices -- fixture obs lack live
current_objective/tracker context; deliver-missing correctly ranks
farm.start first). Proposal/filter machinery is vocab-generic over
LEARNED_TOOLS (21); rule candidates outside it score -1e9 and sink, which
matches the dedicated head's measured optimality edge. Fake-model tests
re-aligned to head._tools() (inv.equip dropped from one ordering test --
outside the 21-tool vocab; farm.start took its role). tool_policy_31.onnx
is now unreferenced by the host loader (artifact left in place; evals may
still cite it -- flagged, not deleted). Verification: 172 unit tests OK;
sim/quest/dialog/fork/starts sections clean directly; full gate 2454
checks / 14 failed, none from this slice (brain_readiness NameError,
page-asset stamps, callback handling = concurrent session churn; rest
pre-existing set). LOC: planner_nn.py 281 -> 252. Remaining mass: planner
cascade as teacher (4857 lines, incl. travel/explore state logic rejected
for retirement in Addendum 20), autopilot loop rules (fight-estimate
threshold = trainer-domain candidate), dialog word-list scorer.

Addendum 22 (same day): rules->model shrink slice 11 -- travel nav.goto
retired at the NNPlanner layer (adjacent map_id form). The Addendum 20
rejection was measured on the 42-wide head; re-measured under the unified
266 head over a live teacher trajectory (sim seed 7, 400 steps, wrapper
observes without disturbing the trajectory): 84 travel states, ALL in
map_id form (direction-form travels carry different why text and never
match plumbing args -- untouched by construction), nav.goto ranked first
and at/above every rival teacher candidate on 100% (84/84; types 6/3/0/1).
Retired as ("nav.goto", TALK|DELIVER|KILL|MAP) -- MAP explore pair merged
into the same entry. Semantics note: when every candidate is filterable
the best_offered anchor is -inf, so re-decision shows as ORDERING not
suppression (three unit tests updated to pin ordering; suppression still
pins where a non-filterable anchor survives, e.g. deliver farm-low).
Post-retirement sim A/B: planner 119 quests, nn 119 quests (exact parity,
max_repeat 1 both). Verification: 155 unit tests OK; sim/fork/starts/
rotation/quest/dialog sections clean directly; full gate failures all
pre-existing/concurrent-session (see run log). LOC: planner_nn.py 252 ->
~265, planner.py unchanged 4857 (teacher keeps _travel_ask routing,
budgets and wall memory; only the adjacent-form call choice is the
head's). Retired at the learned layer: deliver farm.start, talk advance,
deliver advance (held), kill fight.join, MAP explore, travel (adjacent).
Remaining planner-owned state logic (not plumbing-identical, needs its
own transfer design): route budgets/walls, spawn waits, exhaustion sets,
equip/inventory scans, freeform interactive/NPC rotation.

Addendum 23 (same day): no retirement this turn -- both named candidates
are DATA-blocked, measured. (1) Spawn-wait state.snapshot: sim produces
ZERO spawn-wait states in 400 and 2000 steps (groups always present when
sought), transitions corpus is 42-wide (unusable for the 266 head, no raw
obs). Synthetic grid (4 obs shapes that correctly trigger teacher wait):
head ranks state.snapshot #3 but fight.join #1 in 4/4 -- retiring the
wait would execute refused fight.joins against absent targets until the
teacher window expires anyway. REJECTED on evidence, synthetic caveat
(empty tracker history) noted. (2) Fight-estimate threshold head:
trajectories/fight_outcomes.jsonl has 18 outcomes (13 won, 5 unknown) and
ZERO with p_win (all pre-calibrator bootstrap rows); the live session log
has 44 calibrated decision lines but unpaired with outcomes in usable
form. Fitting a threshold head on 18 rows with no p_win feature is not
credible; the rectangle (MIN_P_WIN=0.90, MAX_HP_LOSS=0.50) stays until
the corpus exists. What unblocks each: (1) live/simulated spawn-wait
states at volume (sim World needs a spawn-delay mode, or live sessions on
spawn maps logged with tracker history), (2) live fight volume under the
calibrator -- FightOutcomeLog already writes estimate+outcome per fight,
so accumulated live sessions produce the corpus; then fit on
(p_win, expected_hp_loss) vs (won, hp lost) with held-out utility vs the
rectangle. No code changed this turn. Gate state unchanged.

Addendum 24 (same day): spawn-wait snapshot retirement REJECTED on
real-shape measurement (supersedes the synthetic grid in Addendum 23).
Method: captured 118 real kill states from a teacher sim run (trajectory
undisturbed, 119 quests), transformed each offline into wait shape (groups
hidden, exit published, objective map injected, fresh teacher confirms it
answers with the spawn-wait snapshot in 118/118), featurized with the real
266 path (tracker empty -- caveat). Result: head ranks state.snapshot
first on 0.000, covers (top-3 and >= best rival) on 62.7% -- far below the
91.6% bar every accepted retirement met. Top-3s are consistently
[fight.join, nav.goto, state.snapshot...]: the head wants to fight or move,
not wait. Retiring the wait would execute refused fight.joins against
absent targets (or wander off the spawn map) until the teacher window
expires. What would change this: wait states in the 266 training corpus
(transitions has 3703 state.snapshot rows but 42-wide featurization -- a
retrain including spawn-wait snapshots with history could learn waiting;
that is a training-slice decision, not a deletion). No code changed.
Both named candidates from the slice-10 menu are now measured-blocked:
spawn-wait (this addendum) and the fight-estimate threshold (Addendum 23:
18 outcome rows, 0 with p_win). Remaining untransferred rule mass is
planner-owned state logic (spawn waits, exhaustion sets, route budgets/
walls, equip/inventory scans, freeform rotation) and autopilot's
fight-threshold constants -- each needs its corpus or training decision
before any retirement.

Addendum 25 (same day): sim spawn-delay instrumentation + spawn-wait
rejection CONFIRMED with real tracker history. World gains spawn_delay
(default 0 = byte-identical behavior; sim --spawn-delay N CLI): on the
current kill objective's required map the target group is withheld for
the first N decision observations (a decoy wrong-monster group is shown,
which is the live shape routing into spawn-wait). Measurement over a
teacher trajectory (delay=5, 400 steps seed 7): 155 natural spawn-wait
states entered, full 8-deep tracker history present, head ranks
state.snapshot first on 0.000 and covers (top-3 and >= rival) on 61.9% --
confirming Addendum 24's offline 62.7% with history present. The empty-
history caveat is dead; the head simply prefers fight.join/nav.goto over
waiting. Spawn-wait retirement REJECTED (bar was >=91.6%). Default-off
parity verified: sim planner 148 objectives / 119 quests unchanged;
delay mode progresses slower by design (83 quests, waits consume steps).
The instrumentation stays as a sim capability (same pattern as --noise/
--travel-cost): it can now GENERATE wait-state trajectories with history
for a future 266 retrain that includes snapshot waits -- that retrain is
the remaining path to transferring this branch, and it is a training
decision, not a deletion. No planner/autopilot code changed.
Correction to Addendum 25: the first gate after the spawn-delay change
failed 3 checks from one root cause -- World.clone() forks via
object.__new__ and did not copy spawn_delay/_spawn_seen, so cloned worlds
(counterfactual harness) raised AttributeError in _apply_spawn_delay ->
"counterfactual rows", "corpus at live feature width", "focused type".
clone() now carries both fields (dict copy, per its own contract);
test_counterfactual_factory_alive + test_sim_planner_runs clean directly,
full gate back to the 13-failure pre-existing/concurrent set, none from
this change.

Addendum 26 (same day): spawn-wait fine-tune experiment -- waits are
learnable, sim-only candidate is NOT deployable. Generated labeled
266-wide trajectories with the spawn-delay sim (teacher labels, real
tracker history; train seeds 7-10 delay 5/5/3/0 = 2562 rows incl. 731
spawn-wait; held-out seeds 11-12 delay 5 = 1310 rows incl. 536 waits;
dataset at /tmp/opencode/spawnwait_data.npz, generator pattern in
/tmp/opencode/spawnwait_train.py). Torch MLP (266->128->21) trained on it:
held-out wait cover (rank<=3 and >= best rival) 536/536 = 100%, snapshot
top1 recall 100% -- waiting is trivially separable in these states.
Production head on the same held-out wait rows: cover 71.3%, snapshot
top1 recall 0.000, overall teacher agreement 59.1% vs candidate 40.9%
(mild snapshot weights 3x/8x do not move agreement: 41.1%/40.9%). Root
cause of the production gap is corpus composition, not capacity:
state.snapshot is 0.5% of data/tool_sft_v3 (stats.json) -- the head never
saw waits in training. Verdict: do NOT swap in the sim-only candidate
(agreement collapse = sim-to-real gap), do NOT retire spawn-wait behind
it. The deployable path is augmenting the REAL corpus with spawn-delay
trajectories (snapshot class balance) and retraining through the
production pipeline (ai/train_tool_policy.py flow, concurrent session's
domain), then re-measuring wait cover on the retrained artifact: retire
only if >=91.6% with overall agreement >= current head. No production
artifact or planner code changed this turn.

Addendum 27 (same day): spawn-wait corpus augmentation + retrain attempt
-- deploy bars NOT met, production artifact untouched. Built
data/tool_sft_spawnwait_v1 (builder: tools/build_spawnwait_corpus.py):
existing tool_sft_v3 train/val expanded to 266-wide with episode history
reconstructed (prev-8 tool/ok/err per episode), plus 2562 spawn-delay sim
rows (731 waits; snapshot share of train 0.5% -> ~4.4%). Held-out spawn
seeds 11/12 (536 waits) never trained on. Trained via the in-tree
ai/train_tool_policy.py --head mlp (80 epochs defaults; artifact contract
compatible: dynamic feed name, logits-only OK for PolicyReplay/LocalPolicy):
existing-val teacher agreement 0.9056 vs production head 0.9140 on the
same reconstructed val; spawn-heldout wait cover 100% (536/536) vs
production 71.3%. Two variants worse on agreement (sqrt class weights
0.8820, 200 epochs/accuracy-select 0.897 script-reported) -- all retain
100% wait cover. Deploy bar was BOTH: wait cover >=91.6% AND agreement >=
production. Bar 2 fails by 0.84pp at best variant -- NOT deployed, spawn-
wait NOT retired. The gap is recipe/data scale (production dedicated-v1
trained on more than tool_sft: traj corpora + kaggle folds under the
concurrent session's newer pipeline, which also exports the value head
the stack consumes). Remaining path, now fully staged: run THAT pipeline
on tool_sft_spawnwait_v1 (corpus ready in-tree, builder reproducible),
deploy only if both bars pass there, then retire spawn-wait behind the
retrained artifact with the fake-model tests already written in pattern.
Gate: sys.path convention failure from the copied builder fixed
(test_tools_scripts_find_the_repo_root clean); full gate 2454 checks /
13 failed, none from this slice.

Addendum 28 (2026-12-06): the same three defect classes were audited across
every other AI lane -- stale training data, a frozen/learned split violated
in silence, and an artifact whose evidence names files that moved. Six
defects, four fixed in place, two measured and deliberately NOT changed.

1. STALE CORPORA, three vintages of one dataset (fixed). The gate's
   "every transition corpus names the labeller that is in the tree today"
   was red for all four directories. Root cause was not a label change:
   d7fc57f moved _objective_of() into agent.observe.recorded_objective()
   byte for byte, which flips labeler_sha() because it hashes
   inspect.getsource(label_steps) and the call site's identifier changed.
   Proof of neutrality: rebuilt via tools/refresh_live_dataset.py (the
   daemon's own ingest path, NOT build_live_transitions' default glob) and
   train/val/test came back byte-identical for transitions_temporal and
   transitions_v2 -- only the manifest sha moved. data/transitions was a
   genuine 62-segment-behind snapshot (628 vs 690 segments) despite sharing
   the hash split with transitions_v2, so the move head trained on older
   rows than the tool policy; rebuilt, now equal to v2. The builder's
   default --log glob (trajectories/*.jsonl) disagrees with the ingest
   path's instance_logs() filter (dofus-*/default*, no play_*), which is how
   a hand-run build produced 11,494 rows where the daemon produces 11,245:
   same defect class as the stale Kaggle dataset, one layer up. Janitor
   re-run: 1,514 kept rows (was 1,405), clean sha now 1508d34ae9a4.
2. agent/serve.py rejected --port 0 (fixed). The validator required 1..65535,
   but every suite in the tree binds port 0 so concurrent jobs cannot
   collide; agent/test_local_observations.py died on "the service exited
   before binding a loopback port". 0 is a legal request -- the kernel picks
   the port and the caller reads it back from the listening line. Suite green.
3. tools/brain_readiness.py used os.environ with no `import os` (fixed).
   Module-level, so the whole test_brain_readiness section raised NameError
   and its 9 checks never ran -- the "ran to completion" wrapper is the only
   reason the gate said so instead of passing.
4. Encoding/sys.path hygiene in the two Kaggle tools (fixed):
   build_kaggle_entry.py and kaggle_gpu_watchdog.py read/wrote without
   encoding="utf-8" (the bundle carries non-ASCII docs text), plus one
   read_text in agent/regression.py.
5. Tool vocabulary drifted 28 -> 31 in prose while the code stayed correct
   (fixed). ui.close_window/ui.accept_window/ui.press_escape were added and
   POLICY_UNEMITTABLE + regression.py:311 already listed them, but
   AI_ARCHITECTURE (line 28 + the vocabulary paragraph), LEARNING.md:80,
   docs/README.md (two places) and CURRENT.md:859 still said 28/seven. Only
   CURRENT.md:146 carries <!--f:tools--> so only it was fact-checked. All
   five now read 31/ten; G123 got a dated addendum instead of a rewrite.
6. tool_policy_31.onnx measured against the shipped head -- DO NOT PROMOTE.
   Same 3,719 val rows, same featurisation (build(), obs=False -> 266 wide):
   incumbent 0.9140, candidate 0.9115 (delta -0.0024). The candidate's ten
   extra logits are unmeasured -- val contains zero rows for them, and their
   only supervision is the 2,000 synthetic rows/tool the trainer injects into
   train (correctly kept out of val). G123's structural gap therefore stays
   open; the path is real data for the ten tools, not a swap.
7. The consult-gate lane is inert for the installed model (documented, not
   changed). models/consult_gate.json pins model_sha256 8070231... (the
   42-wide head) and val_sha256 f1f76b0d; the installed 266-wide artifact
   hashes c456f76e and today's val file hashes 3db1ce3f, so applies_to()
   refuses it and the live pair runs ungated -- by design. The doc's
   "0.9043 -> 0.9099" is a measurement about a replaced head on a replaced
   split, so it is not comparable to the 0.9140 measured today; recorded
   as such rather than as an improvement.

Contract audit of every models/*.json sidecar against the runtime's own
constants (FEATURE_COUNT 42, 31 TOOLS) found no drift beyond the known
G123 width gap: map_attention (21 map features), cause_head (2,118 text),
verifier (33) and tool_policy (266 = 42 + 8x28 history) differ on purpose.
fight_calibration's checkpoint_sha256 matches models/encounter_selfplay.pkl
exactly. No training run was launched and no artifact was promoted this
turn.


Addendum 28 (same day): production-pipeline retrain attempted -- deploy
bars NOT met, spawn-wait NOT retired, production artifact untouched.
Corpora (builder tools/build_spawnwait_corpus.py, reproducible):
v2 = tool_sft_v3 verbatim + executed spawn-delay rows in the dedicated
trainer's native 42-wide episode format (ok/note/advanced from real sim
feedback); v3 = v2 train + traj_train learned-tools rows (8457 kept,
episodes remapped). Trained via ai/dedicated_policy.py (the shipped
dedicated-v1 recipe: GRU history, soft gain targets, value head; CPU,
~475-590s/run). Held-out bars, identical featurisation for both heads:
production -- existing-val agreement 0.9140, spawn-heldout wait cover
71.3% (382/536); v2 candidate -- agreement 0.8973, wait cover 100%
(536/536); v3 candidate (+traj) -- agreement 0.8976, wait cover 100%.
Earlier in-tree-mlp variants measured in Addendum 27 (0.9056 best) also
fail the agreement bar. Deploy rule was BOTH bars: wait >=91.6% AND
agreement >= production. Bar 2 fails by ~1.6pp on every variant tried --
the production artifact's edge is recipe/data scale beyond the in-tree
defaults (their pipeline, traj+kaggle folds, likely seed/hparam
selection), not reproducible by a single default run. Candidates kept at
/tmp/opencode/candidate2/{tool_policy,tool_policy_v3}.onnx (+reports);
models/tool_policy.onnx verified untouched (git status clean). The
concrete remaining step is a retrain through the owner's full pipeline
on tool_sft_spawnwait_v3 (corpus ready in-tree), deploy iff both bars
pass there, then retire spawn-wait behind it. Until then the wait branch
stays rule-provided (measured: head ranks waiting first on 0% of real
wait states, Addendum 25).

Addendum 29 (same day): seed/hyperparameter selection on
tool_sft_spawnwait_v4 -- deploy bars NOT met on any variant, spawn-wait
NOT retired, production artifact untouched. Sweep (all on v4 = v2 +
traj + traj_mapped-train learned rows, 42-wide native format;
existing-val agreement vs production 0.9140 measured same-set):
base recipe seed7 (Addendum 27 corpus v2) 0.9056; dedicated v2 0.8973;
dedicated v3 (+traj) 0.8976; dedicated v4 seed8 0.8967; dedicated v4
hidden256 seed7 0.8938. Spawn-heldout wait cover 100% on every candidate
(536/536) vs production 71.3%. The agreement gap (~1.6pp) is systematic
across seeds/capacities -- production's edge is recipe/data scale beyond
the in-tree corpus (additional folds under the owner's pipeline), not
seed luck. Deploying any candidate would trade away measured overall
agreement for wait coverage; rejected per the pre-registered bars.
Corpus v4 staged in-tree (data/tool_sft_spawnwait_v4, builder
tools/build_spawnwait_corpus.py) for the owner's production-pipeline
retrain: deploy iff agreement >=0.9140 AND wait cover >=91.6% there,
then retire spawn-wait in planner_nn (filter gated not-dead-for-fight +
why-waiting predicate + state.snapshot proposal allowlist -- designed,
not landed, pending the artifact). Gate pin note: models/consult_gate
check skips (pinned sha 807023... resolves to no file in tree) so an
artifact swap does not disturb it; planner_nn.py must keep the literal
string out of its source (gate asserts it). Candidates kept at
/tmp/opencode/candidate2/.

Addendum 30 (same day): production-recipe temperature variant tried --
agreement bar still not met, no deploy, no retirement. Shipped sidecar
(models/tool_policy.json) records the actual recipe: dedicated-v1,
soft targets, temperature 0.25, seed 7, best_epoch 30, PLUS a sweet_layer
(router_hidden=32, expert_hidden=32) fused into the graph -- a second
training stage the in-tree dedicated_policy.py does not perform.
Replicated the temperature on tool_sft_spawnwait_v4 (all else default):
val exact 0.9005 (was 0.8976 at T=0.5) -- still 1.35pp below production
0.9140 measured same-set. Variant table now: mlp base .9056, dedicated
v2 .8973, v3 .8976, v4 seed8 .8967, v4 hidden256 .8938, v4 T=0.25 .9005;
wait cover 100% on every spawn-trained candidate. The residual gap is
the sweet-layer stage + owner folds, not seed/temperature luck.
Fight-outcome corpus recount: unchanged (18 outcomes, 0 with p_win;
trajectories/fight_outcomes.jsonl untouched since Dec 1) -- no live
calibrated fights have accumulated, so the threshold head remains
data-blocked exactly as Addendum 23 recorded. Production artifact
verified untouched (git status clean on models/tool_policy.*).
Remaining path is owner's pipeline end-to-end: retrain on
tool_sft_spawnwait_v4 including the sweet-layer stage, deploy iff
agreement >=0.9140 and wait cover >=91.6% there, then retire spawn-wait
behind it (filter design ready in Addendum 29 notes).

Addendum 31 (same day): sweet-layer reproduction attempted -- joint
training is WORSE, deploy rejected, spawn-wait stays. Decoded the shipped
graph: logits = scale*tool(trunk) + c*sigmoid(router(x42)) * expert(trunk),
router/expert SiLU MLPs (32-wide), experts shared over the 192 trunk.
Implemented as --sweet-layer in ai/dedicated_policy.py (default off;
existing behaviour byte-identical when off -- proposal/consult/replay/stack
suites green). Trained on tool_sft_spawnwait_v4 at the recorded recipe
points (seed 7, T=0.25): val exact 0.8777, below even the plain dedicated
run (0.9005) and far below production 0.9140. Joint-from-scratch sweet
training does not reproduce the shipped edge; the production stage is
most plausibly a staged fine-tune (router/expert trained over a frozen
trunk) from the owner's pipeline, which the in-tree code does not
contain. Full variant table across Addenda 27-31: agreement max 0.9056
(mlp base) vs production 0.9140; wait cover 100% on every spawn-trained
candidate. Deploy rule (both bars) therefore fails on agreement alone in
all cases. No artifact copied, spawn-wait not retired (head still ranks
waiting first on 0% of real wait states, Addendum 25). Remaining path is
unchanged and owned outside this tree of code: owner's full pipeline
(dedicated + staged sweet layer, their folds) retrained on
tool_sft_spawnwait_v4, deploy iff both bars pass there.

Addendum 32 (same day): staged sweet-layer fine-tune attempted -- bars
NOT met, no deploy, no retirement. Stage 1 plain dedicated base on
tool_sft_spawnwait_v4 (T=0.25): val exact 0.9005. Stage 2 (freeze all but
router/expert/sweet_scale, 8,939 params, same fit/select split, 60 epochs
cosine): select accuracy rose 0.849 -> 0.866 but pinned-val exact FELL to
0.8903; spawn-heldout wait cover 100% (536/536) as with every
spawn-trained candidate. Production head same-set: agreement 0.9140,
wait cover 74.6%. Deploy rule (both bars) fails on agreement again.
Recipe space now exhausted in-tree: mlp .9056 max, dedicated plain
.8973-.9005, sweet joint .8777, sweet staged .8903 -- production's edge
is its full pipeline (folds + staged sweet tuning under the owner), not
reproducible from the in-tree trainer defaults. Artifacts kept at
/tmp/opencode/candidate2/tool_policy_sweet2.onnx; models/ verified
untouched. Spawn-wait retirement remains blocked on the owner's
full-pipeline retrain on tool_sft_spawnwait_v4 passing both bars there.

Addendum 33 (same day): owner's full production pipeline is NOT in this
tree -- searched ai/, tools/, agent/, kaggle/ and git history (-S sweet):
ai/train_tool_policy_31.py and train_combined_policy.py are the separate
42-wide/31-tool sweet lineage; kaggle/{fight_calibration,tpu_selfplay}
are empty placeholder dirs; no committed dedicated_policy.py version
contains the router/expert sweet layer that the shipped 266 graph has
(graph-decoded in Addendum 31). The staged fine-tune that produced the
shipped artifact therefore cannot be re-run from repo code alone -- it
lives in the owner's working copy/external kit. What IS staged for that
retrain: data/tool_sft_spawnwait_v4 (in-tree, builder
tools/build_spawnwait_corpus.py) with held-out spawn seeds untouched.
Deploy+retire remain gated on the owner's pipeline producing an artifact
with existing-val agreement >=0.9140 AND spawn-heldout wait cover
>=91.6% on this corpus; spawn-wait stays rule-provided until then
(head ranks waiting first on 0% of real wait states, Addendum 25).
Fight outcomes recount unchanged: 18 outcomes, 0 with p_win.

Addendum 34 (same day): dialog closing-head experiment -- trained head
inverts tie-break semantics, wiring REVERTED; stable-hash fix kept.
dialog_labels.jsonl (260 executed rows): multi-reply outcomes are
'same page' 148 / 'closed' 1; objective_moved true once -- no travel
labels exist, so the lexical travel blend stays (it dominates whenever
travel_probability is certain, precision_blend rho=1). For closing:
phrase list never fires on executed closers (0/100 tp -- executed closers
are forced single-reply quest actions, not farewells); untrained scorer
acc 0.954; logistic trained on stable-hash embeddings 5-fold CV acc
0.996 (tp100 fp1). BUT the trained direction rates the live-incident
courtesy line "Wish him good luck." at 0.077 (OPEN) -- it learned
P(dialog closed | executed reply), whose positives are quest-action
texts, the inverse of the tie-break's need (avoid courtesy closers among
tied replies). Wiring it in would reintroduce the 2026-10-29 good-luck
incident the phrase fallback exists to prevent. Reverted: phrase-list
fallback and _is_closing restored byte-for-byte, dialog_keywords.json
restored from HEAD, train tool removed (measurement scripts preserved
under /tmp/opencode/dialog_closing_eval*.py). KEPT: _embed stable
hashing (hashlib blake2b) replacing salted builtin hash() -- scorer
behavior previously varied per process restart; dialog suites green
before/after. Travel/closing head transfer remains blocked on
counterfactual dialog labels (what WOULD have happened per reply), which
the executed-choice corpus does not contain.

Addendum 35 (same day): dialog fork-labeling and autopilot branches
measured -- all blocked on absent label sources, no retirement.
DIALOG: sim has no dialog model (World._tool_quest_advance completes talk
objectives atomically; observe() always reports dialog closed), KB talk
objectives carry no dialog scripts (text/params/map only), and the live
corpus (dialog_labels.jsonl) is executed-choice only with objective_moved
true exactly once -- fork-labeled trajectories in sim would require
inventing dialog content, i.e. circular validation. Unblock: dialog
content data (message/reply scripts) or live fork experiments (the live
client cannot be forked). SETTLE windows: transitions latencies p50 ~20ms,
p99 <300ms for all common tools vs 3-6s caps -- but caps are early-exited
deadlines (completion predicates + quiet windows do the real work), and
sim has no latency to validate a refit against; quantile-fitting timing
constants on offline data alone repeats the unverified-deletion pattern.
MEMORY VETO: transitions rows carry no objective_id/map keys and
'refused' holds downstream page errors (kick signatures, npc_id_required
variants), not veto decisions -- the veto's (objective,type,step,map)
store state is not reconstructable from this corpus. Net: every named
candidate across planner/autopilot/dialog is now either transferred
(slices 5-11), measured-rejected (travel@42-head, spawn-wait@266-head),
or blocked on a named external input (owner retrain artifact, live fight
outcomes, dialog content/fork labels). No code changed this turn.

Addendum 36 (same day): live-log dialog mining -- executed multi-reply
choices do not exist in the logs (n=1), dialog transfer stays blocked.
Mined trajectories/default.jsonl (62MB stream): 1524 rows carry dialog
replies, but only 110 are executed quest.advance dialog actions and
exactly 1 has >=2 replies (98 closed / 12 newpage outcomes, traveled
once). trajectories/autopilot.jsonl adds 12 dialog decisions (single-
reply example shape). So executed-choice accuracy is unmeasurable
(baseline and trained variants both 1/1 on the sole multi-reply row) and
travel labels are a single positive. The recorded agent almost never
answers multi-reply dialogs through quest.advance -- it snapshots/waits
or closes -- so no log-derived corpus can train or evaluate a dialog
chooser at usable scale. Trained-closing courtesy check on this stream
scored 0.519 for "Wish him good luck." (vs 0.077 on dialog_labels in
Addendum 34): sign flips with training subset, confirming the head's
courtesy semantics are not identifiable from executed-only data. No
wiring change (stable-hash fix from Addendum 34 stands). Unblocking
input for dialog remains counterfactual labels: dialog content data for
a faithful sim dialog model, or live fork experiments (impossible on the
live client). Miner/eval scripts preserved under /tmp/opencode/
(mine_dialog_eval.py, dialog_eval.py).

Addendum 37 (same day): explore-direction retirement REJECTED on
measurement (form mismatch + no volume). Over teacher trajectories
(400 steps delay0: 1 explore state; 2000 steps delay5: 7 states, types
3/1), _explore_with_memory direction calls NEVER equal plumbing
args_for_tool output (0/8 equal): with an objective map_id present the
plumbing returns the full destination {"map_id": need} while memory
returns a first-hop {"direction": ...} -- the form the client refuses
when non-adjacent (the 698953 incident). Filtering explore calls would
replace memory-chosen first hops with destination ids; the head ranks
nav.goto first in these states but the ARGS would be wrong-form.
Sim also barely explores (8 states / 2400 steps combined) so no
coverage claim is measurable at volume anyway. Explore stays
planner-owned. With this, every audited planner/autopilot/dialog branch
is transferred (slices 5-11), deletion-cleaned (slice 1-2), or
measured-blocked with its unblocking input named (spawn-wait: owner
retrain artifact; fight threshold: live p_win outcome volume; dialog:
counterfactual labels; explore: live explore-heavy trajectories +
direction-form plumbing). No code changed this turn.

Addendum 38 (same day): production pipeline search exhausted -- it is not
in this repository in any form. Checked: all 25+ local/remote branches'
ai/dedicated_policy.py (only main has router code, and that is the
graph-decoded --sweet-layer	flag from Addendum 31, swept into HEAD);
every historical version at sweet-touching commits (be6d7ad 2026-11-13,
901126d, 1e9bcbf, 15f9358, 7fc907c, 828f3aa -- none contains router/expert
code; -S self.router hits were train_tool_policy_31.py, the separate
42-wide/31-tool lineage); kaggle/ subdirs (map_attention TTT only,
fight_calibration and tpu_selfplay are empty out/dataset placeholders);
generated kaggle_entry.py. The shipped 266 sweet-layer artifact was
trained by code that lives only in the owner's working copy / external
kernels. Retraining "through the production pipeline" from this tree is
therefore impossible; the in-tree approximations measured in Addenda
27-32 (agreement 0.878-0.906 vs production 0.9140, wait cover 100%) are
the ceiling here. Unblocking input is unchanged and external: the
owner's pipeline (or its artifact retrained on
data/tool_sft_spawnwait_v4, corpus staged in-tree). No code changed
this turn.

Addendum 39 (same day): equip-child inv.equip measured -- NOT retireable
(vocabulary absence is decisive). Sim census (2000 steps, teacher):
zero equip-child firings -- the sim curriculum never reaches an equip
decomposition, so no volume exists to measure equality on. Code analysis
of the subsets: preset variant args {preset_id} never equal plumbing
(plumbing has no preset form); uid+slot variant never equal (plumbing
never adds slot); uid-only variant equal iff the inventory scan's pick
(_next_equip_uid: unworn-first, gid-aware worn matching, each uid twice
then retired) coincides with params object_uid/uid -- a coincidence
subset, state-dependent by construction. But the decisive blocker is
vocabulary: inv.equip is NOT in LEARNED_TOOLS (the shipped head's 21
outputs), so NNPlanner tool_scores has no inv.equip logit -- the filter
would drop the rule call and the proposal loop (which iterates
tool_scores) could never re-add it, silently breaking every equip
objective whenever a model is loaded. Today inv.equip survives only
because score() defaults missing tools to -1e9 and a sole candidate
still executes. Retirement would require a head whose vocabulary
includes inv.equip (the 31-tool _31 lineage has it, at 42-wide with its
own agreement ceiling) -- a production-pipeline decision, not an
NN-layer filter. No code changed.

Addendum 40 (same day): head-based ready-objective re-ranking prototyped
and REJECTED (no measurable effect). Extracted _ready_rank into an
overridable _rank_ready_rows (behavior-preserving: sim planner/nn both
119 quests, suites clean), then A/B'd two NNPlanner arms in sim (400
steps, seeds 7 and 11): within-tier head-max-logit re-rank and pure head
order both scored objectives=148 quests=119 max_repeat=1 -- identical to
baseline on every arm. Ready-set contention (multiple rows where order
changes the outcome) barely occurs in sim trajectories, and where it
does the tier order already picks the actionable row. Wiring head
re-ranking would add per-step featurization cost for zero measured gain,
so the extraction was reverted (planner.py byte-clean vs HEAD); prototype
preserved at /tmp/opencode/proto_choose.py for if live contention data
ever shows otherwise.

Addendum 41 (same day): final-fit (train+val) hypothesis tested --
agreement bar still fails, no deploy, no retirement. Production sidecar
records best_epoch=30/T=0.25/seed7; every in-tree variant (now eight:
mlp base .9056, dedicated v2 .8973, v3 .8976, v4 seed8 .8967, v4
hidden256 .8938, v4 T=0.25 .9005, sweet joint .8777, sweet staged
.8903) lands 0.878-0.906 vs production 0.9140 same-set. Last untested
recipe dimension: final-fit on train+val (tool_sft_spawnwait_v5,
39,141 rows; spawn held-out seeds still excluded). Result: agreement
0.9078 even with val rows in the training file -- the production edge
is NOT val memorization; it is data scale/recipe beyond this tree
(their folds + sweet stage under the owner pipeline). Wait cover 100%
(536/536) as on every spawn-trained candidate. Deploy rule (both bars)
fails on agreement alone. Production artifact untouched (git-clean);
candidates at /tmp/opencode/candidate2/tool_policy_v5.onnx (+ earlier
variants). Spawn-wait retirement remains gated on the owner's
full-pipeline artifact over tool_sft_spawnwait_v4/v5 passing both bars.
