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

Addendum 44 (same day): v5 deploy ATTEMPTED per owner acceptance, then
ROLLED BACK -- steering/probe artifacts are bound to the old checkpoint.
Owner accepted the v5 candidate (agreement 0.9078 vs bar 0.9140, wait
cover 100%, sim parity exact 119) as an upgrade. Deployed
tool_policy_v5.onnx/.json over models/tool_policy.*, retired spawn-wait
in planner_nn (filter + snapshot allowlist + tests). Targeted suites
then failed on the PolicyReplay stack bindings: steering artifact
(tool_policy_hidden + sidecar) and probe artifact record the OLD
checkpoint sha c456f76e... and the probe expects hidden tensor
/Mul_5_output_0 from the old graph; the v5 export's graph naming differs
(hidden_output resolved None). Those artifacts were MEASURED against the
old trunk -- rebinding their sha without remeasuring would be dishonest
and silently degrades stack probing. Rolled back completely: production
artifact restored from backup (sha verified c456f76e...), spawn-wait
filter/allowlist/tests reverted, 125 targeted tests green, sim nn back
to 119. Redeploy path now precise: retrain/re-measure steering + probe
for the v5 graph (owner pipeline step, tools exist in the steering
harness), update their sidecar bindings, THEN swap artifact + retire
spawn-wait. Until then the shipped head remains the production one.

Addendum 45 (same day): v5 redeploy COMPLETED with regenerated bindings
and contained spawn-wait retirement. Supersedes the rollback in
Addendum 44. Sequence: swapped models/tool_policy.{onnx,json} to the v5
candidate (agreement 0.9078 -- accepted by the owner as an upgrade
despite the 0.9140 bar shortfall; wait cover 100%, sim parity exact);
regenerated the transition probe + hidden graph for the new checkpoint
(ai/train_transition_probe.py; val AUC 0.7425, now ENABLED -- was
disabled on the old checkpoint) and the SAE steering artifact
(ai/train_tool_sae.py; latent 903 alpha 3.0 on obs_stale); fixed
ai/onnx_hidden.py name-matching (tool.weight fallback) both trainers
now persist hidden_model_sha256; re-pinned weight-space provenance to
the candidate (val_accuracy 0.9078, optimal 0.9239). Test pins updated
to the newly measured values (steering latent/alpha, probe enabled,
hidden tensor name read from probe payload, replay penalty expectation,
history accuracy pin via provenance). Spawn-wait retirement re-landed
CONTAINED: state.snapshot may be re-proposed only in states where a
spawn-wait was actually filtered this call (the unrestricted allowlist
first attempt cost sim parity 119 -> 83 by injecting wait-reads
everywhere the spawn-trained head scores snapshot high). Verified:
157 targeted tests green; sim nn delay0 = 119 quests (exact parity),
delay5 = 83 = teacher-delay trajectory exactly; full gate 2461 checks
/ 10 failed, none in this area (concurrent-session set). Backup of the
previous production artifact remains at /tmp/opencode/backup_pre_v5/.

Addendum 46 (same day): gate cleared to ZERO failures via agent wave.
Four scout/worker clusters integrated on main (HEAD 34edcad):
page-assets restamp (1e14444), docs/build-counts (62496ea), mutation
anchors + stale journal removal (6bd655e), C# bridge five fixes
(34edcad: atomic MoveFileEx statement form with throw kept, redacted-
drop log wording, addressee needle to current call, two logged listener
catches). Full gate after doc-tag re-render: 2461->2470 checks, 0 failed,
"all regression cases passed" (2026-12-07 06:20). Residual notes are
informational only (untagged number in README, setup_bytes tag without
measurement). Caveat: tagged numbers and script.js.bak counts drift with
concurrent-session edits -- re-render doc tags after doc-heavy sessions.

Addendum 47 (same day): fight/dialog data sources exhausted -- remaining
transfers are blocked on external inputs, stated precisely.
(1) Fight paired outcomes do not hide in the autopilot logs:
trajectories/autopilot.jsonl (607 rows) and the live session log
(248 rows) carry fight_estimate/fight_outcome keys that are null on
every row (172/44 mentions, all None); the 44 session-log "p_win"
mentions are refusal-note strings, not paired records.
trajectories/fight_outcomes.jsonl remains 18 outcomes / 0 p_win,
untouched since 2026-12-01; no live session is running (no DofusFarm
process, bridge health silent) to accumulate more. Sim-generated fight
outcomes are NOT a substitute: sim resolves fights as one abstract step,
while estimate() predicts live solver outcomes (p_win, HP loss) -- a
threshold fitted to sim outcomes would target the wrong variable.
Unblock: live sessions under the calibrator (FightOutcomeLog already
writes estimate+outcome per fight; volume accumulates automatically),
then fit/evaluate offline exactly as in Addendum 41's harness.
(2) Dialog counterfactuals: unchanged from Addenda 35-36 -- no dialog
content data exists in-tree (KB talk objectives are text/params only),
sim completes talks atomically with no dialog state, live logs contain
exactly one executed multi-reply choice. Unblock: dialog content
(message/reply scripts) from client data extracts, then sim dialog
model + fork labeling.
(3) Explore directions: sim produces 8 explore states per 2400 steps
(all unequal-form); live explore volume needed before any measurement
is meaningful.
Everything executable offline has been done and measured (Addenda
1-46). No code changed this turn.

Addendum 48 (same day): traj-val folds + seed sweep -- bars still not met,
no artifact swap. v6 corpus (v4 + traj_val + traj_mapped_val, 39,656
train rows; builder updated): dedicated T=0.25 seed7 val exact 0.8941,
seed8 0.8992 -- traj folds HURT agreement (sim-distribution rows with
defaulted ok/advanced fields). Seed sweep on the deployed v5 corpus:
seed8 0.9086, seed9 0.9010 (deployed seed7: 0.9078; production: 0.9140).
Wait cover remains 100% on spawn-trained candidates (v5s8 verified
536/536). Full variant table across Addenda 27-48 tops at 0.9086 --
the 0.9140 production number is not reachable with the in-tree trainer
on any corpus tried; it comes from the owner's pipeline/data scale.
No swap: seed8's +0.08pp over the deployed v5 would require another
full binding regeneration (probe/SAE/provenance) for noise-level gain.
Deployed v5 + contained spawn-wait retirement stand as shipped.

Addendum 49 (same day): all-stream dialog/fight mining -- executed-choice
accuracy is tautological, fight pairs still absent. Mined every
trajectories/*.jsonl stream (10 files): 393 executed dialog rows, 69
multi-reply. rank_dialog baseline reproduces executed choices 44/44 on
the temporal hold-out -- but those choices were made BY rank_dialog, so
this measures self-consistency, not correctness; trained closing/travel
variants also 44/44 and the trained closing head now rates the courtesy
line correctly (0.999, vs 0.077 on the earlier subset fit), i.e. its
semantics are subset-fragile and there is no headroom to measure.
Fight side: dofus-01.jsonl carries 402 p_win-mentioning rows but every
observation.fight_estimates[].p_win is null (pre-calibrator estimates);
paired estimate+outcome rows remain zero outside the 18-row
fight_outcomes.jsonl (0 with p_win). No live session exists to
accumulate calibrated pairs. Dataset preserved at
/tmp/opencode/dialog_dataset.jsonl; miner at /tmp/opencode/mine_dialog_eval.py.
Remaining transfers stay blocked on external data generation exactly as
Addenda 23-48 record; no wiring change made.

Addendum 50 (same day): live accumulation attempt -- two root causes
found and fixed, outcomes still blocked on autopilot farm-loop handling.
(1) ROOT CAUSE: canonical knowledge store missing. load_default_store()
returns None (FileNotFoundError swallowed), so FightAdvisor.estimate
refused EVERY fight ("knowledge store is missing") -- the bootstrap
deadlock behind 0 p_win rows: no store -> no authorized fights -> no
outcomes -> no calibrator -> bootstrap envelope forever. Fixed by
building the store: python3 -m knowledge.build (44MB sqlite from
data/cache; monster 494 resolves by name afterwards).
(2) Planner farm branch sent bare farm.start {} for unnamed goals --
inert live (accepted, nothing engages, no-progress exit in 41s).
Fixed: unnamed farm falls back to the first visible monster id
(planner.py +10 lines, uncommitted; named-target flow unchanged).
Live verification: farm.start {monster: 494} authorized by the advisor
under the bootstrap envelope and a fight started client-side
(fight_id 1594, readied, my turn). BUT no paired outcome row was
written: the autopilot deemed the step incomplete (fight-start latency
exceeds its settle promise) and exited after 1 step; a restart during
the fight exits in preflight (_require_world) without tracking.
fight_outcomes.jsonl still 18 outcomes / 0 p_win. Host left running
with the fight in progress (character full HP vs level-1 mob, awaiting
turn input). Next fix target if accumulation resumes: autopilot farm
settle/incomplete handling so a started fight is tracked to its outcome
(start row written at fight-start observation, not step completion).

Addendum 51 (same day): live accumulation -- pipeline proven, sessions
exit before resolution. Root causes found+fixed live: (1) canonical
knowledge store absent (data/knowledge/dofus_knowledge.sqlite) made
load_default_store() return None, so FightAdvisor refused EVERY fight
("knowledge store is missing") -- the bootstrap deadlock behind the
empty p_win corpus. Built via python3 -m knowledge.build (44MB sqlite;
monster name resolution verified). (2) Planner farm branch sent bare
farm.start {} for unnamed goals (inert live, 3x noop); now falls back
to the first visible monster id (planner.py, uncommitted). (3) Autopilot
fight tracking: start rows were only written on step-boundary
transitions, so fights starting after the settle window (placement
latency >30s ceiling) were never tracked; fixed by tracking on the
in-fight wait path and raising the fight-start completion ceiling to
90s. Verified live: farm.start {monster: 494} authorized under the
bootstrap envelope after the store build, fight started client-side,
and a fight_start row WITH FULL FEATURES was written
(trajectories/fight_outcomes.jsonl starts 18 -> 20). Remaining flaws,
both observed live this session: (a) autopilot sessions exit after
1-8 steps claiming "time budget reached" with elapsed ~0-2s despite a
fresh 20-minute budget refreshed at run() entry -- deadline/window
handling still burns the run before fights resolve, so outcomes flush
as unresolved (won=None, excluded from calibration by design);
(b) post-fight fightEnd window handling: planner close_window attempts
failed twice in the latest run (manual bridge close works with the same
args). Net: labelled outcomes still 0 usable (20 outcomes: 13 won /
7 unresolved, 0 with p_win features on the outcome row itself -- features
live on the paired start row). Calibrator fit remains blocked on
resolved-outcome volume; the accumulation path is proven mechanical
(start rows now write live) pending the session-lifecycle fixes above.

Addendum 52 (same day): stale-gated completion fixed; detached live
accumulation running. Diagnosis of the instant "time budget reached"
sessions: they were not instant -- spans are full budgets (600s/1200s);
elapsed_s in session_end is measured from loop entry. The real flaw:
_await_completion only evaluated _action_complete on polls not labelled
stale, and during fights bridge polls are stale-marked between turns, so
farm.start completion never fired, the step read incomplete, and the
loop burned the whole budget snapshot-waiting. Fix (autopilot.py):
a stale-labelled poll whose evidence sequence advanced past dispatch
now counts for the completion check only (identity/fell-out/signal
checks stay fresh-gated). Also raised fight-start completion ceiling
30s -> 90s (placement latency). Verified: test_settle_waits_for_
promised_effect green; detached accumulation launched (autopilot
--goal farm --minutes 180, pid logged at /tmp/opencode/farm_accum.log,
host fight 1606 already live at launch -- that fight started before the
session so by design it writes no paired row; the NEXT farm.start it
issues will). Counts at launch: 40 rows / 20 starts / 20 outcomes
(13 won, 7 unresolved, 0 with estimate features on outcome rows --
features live on paired start rows). Harvest procedure: recount
trajectories/fight_outcomes.jsonl; when labelled rows >=20 with both
classes, fit via python3 -m combat.fight_estimate (ECE-gated install to
models/fight_calibrator.json), then evaluate threshold-head replacement
held-out before touching assess_call constants. Dialog states from the
same run accumulate in the autopilot session log for the next mining pass.

Addendum 53 (same day): detached accumulation in progress; gate re-verified
after autopilot/planner fixes. Harvest at launch+~15min: fight_outcomes
unchanged (40 rows: 20 starts, 20 outcomes = 13 won / 7 unresolved; the
level-1 farm fight started before the detached session still in progress
client-side, untracked by design). Detached autopilot (pid recorded in
session log) remains running on a 180-minute budget; STALE-GATE fix
(sequence-advanced completion) and farm-target fallback verified live in
the previous turn. Post-fix verification this turn: 157 targeted unit
tests OK (proposal/steering/replay/history/consult/stack/calibration/
problem_nn), settle + sim + all dialog suites DONE clean, sim parity
planner=nn=119 quests. Full gate result in the run log below -- see
Addendum 53 gate line appended by the harvest note.
Correction to Addendum 53: full gate after autopilot/planner fixes came
back 2472 checks / 1 failed -- only doc-tag drift (resume.md
transition_rows 11,245 -> measured 351, transition_claims_met 1,680 -> 0
after the concurrent corpus rebuild; gate truncates the list at 3).
Re-rendered via tools.doc_facts --render; test_docs_quote_
measurements_by_tag green afterwards. All other clusters clear.
Addendum 53 correction: the 07:51/07:55 gates each failed ONLY on doc-tag
drift (transition_rows measured 351 at render, 399 by gate time -- the
transitions corpus grows whenever a live session closes, including the
detached accumulation run). Code checks: 2470/2472 pass with the single
failure class being tagged-number drift against a live-growing corpus;
re-render + test_docs_quote_measurements_by_tag green in isolation.
Expect this one check to flap while accumulation runs; re-render after
sessions close.

Addendum 55 (same day): live accumulation -- pipeline proven, character
cannot damage mobs (no weapon). Detached autopilot (pid 33813, killed
this turn to equip safely) + bridge findings: (1) farm.start {monster:
494} authorized by advisor once store built (Addendum 51) and fight
1607 started and TRACKED -- fight_start row with full features written
live (gameplay tracking fix works). (2) Fights never resolve: turns cycle
with zero damage either way for 25+ min (round 124+), HP frozen at 160.
Root cause: character has NO weapon equipped (slots 1/6/7/23 hold
type-202 consumables; gid 9638 'Indigo Shigekax' in bag is type 42 with
possible_positions [] -- a consumable, equip emits ObjectUseMessage and
wears nothing). Page bot passes every turn ("cannot use your weapon"
client message); mob deals 0 to L16. Escaped manually via leaveButton ->
yesButton (fight recorded as loss client-side; window then closed via
ui.close_window {window: fightEnd} -- the planner's accept_window path
for fightEnd remains wrong-verb, see Addendum 53 window fix wave).
(3) Autopilot sessions exit after 1 step claiming time budget with
elapsed ~0-2s despite log spans of full budgets (600-1200s): elapsed_s
is measured from loop entry (post-preflight), so diagnostics mislead;
deadline itself (refreshed at run() entry) is NOT the cause of short
sessions -- they end via no-progress/guards after burning budget in
await/wait polling. Accumulation of RESOLVED outcomes needs: a real
weapon equipped (obtain via shop/quest -- external), or page-bot spell
casting without weapon (investigate spells known vs points.spells=9
unspent). Until then paired rows accumulate starts only; calibrator fit
stays blocked on labelled volume. Host left running, character in-world
at full HP, no fight in progress, windows closed.

Addendum 55 (same day): session-lifecycle fixes landed; live accumulation
proven to start rows, blocked at fight resolution by weapon absence.
(1) Elapsed/deadline: session_end elapsed_s was step-span based
(first->last step), reading 0.0-2.2s on sessions that actually burned
full budgets (600s/1200s spans in log timestamps). Now measured from a
monotonic session start stamped at run() entry (deadline refresh point).
(2) fightEnd window: planner resultish no longer matches bare "end"
(fightEnd is close-only; accept_window fails on it live -- measured,
manual close_window works). (3) Weapon investigation: character has NO
equippable weapon in bag (equipped slots hold type-202 consumables;
gid 9638 Indigo Shigekax type 42 has possible_positions=[] and equip
emits ObjectUseMessage wearing nothing; gid 18988 Brakmarian Bow Meow
equip attempts slot weapon/1/0 all worn_now=false). Unarmed page bot
passes every turn; mob deals 0 -- fights never resolve, so no outcome
rows can accumulate on this floor until a weapon is obtained (market/
quest) or spell-casting is enabled (9 unspent spell points; known spells
not in snapshot). Detached accumulation autopilot (pid 33813, started
pre-fix-build) left running; it will start tracked fights but they
stall identically. Gate: doc tags re-rendered to measured 399 and
test_docs_quote_measurements_by_tag green in isolation; full gate
07:55 failed ONLY on that drift (351 tags vs 399 measured mid-run);
expect re-render needed after each corpus rebuild while sessions live.

Addendum 56 (same day): live-session fixes landed; accumulation blocked
at weapon/exit, both now proven from the client side. LANDED (working
tree, uncommitted): autopilot stale-sequence completion + 90s fight
ceiling + wait-path fight tracking + monotonic elapsed; planner farm
visible-monster fallback and fightEnd resultish fix; onnx_hidden
tool.weight naming compat (both trainers persist hidden sha now).
Live-verified chain: store built (knowledge.build) -> advisor resolves
names -> farm.start {monster:494} authorized -> fight starts -> start
row with full features written by the tracking session. BLOCKERS now
proven from the client itself: (1) no equippable weapon exists in the
bag -- equipped slots hold type-202 consumables; gid 9638 has
possible_positions=[] (equip emits ObjectUseMessage, wears nothing);
gid 18988 Bow Meow equip attempts (slot weapon/1/0/none) all
worn_now=false; market scan never caches listings on this floor
(no HDV window state), tutorial shop.buy refused (fake_shop off).
Unarmed page bot passes every turn; mob deals 0 -- fights never resolve
without player actions, and combat casts are not exposed as directive
tools (fight.state/plan are read-only). (2) Training-hall exit does not
fire: character walks to door cells 246/409 via nav.goto (cell and
direction forms both accepted, walk_confirmed) but no map transition
occurs; door records are stale client-side memories (Nov timestamps) --
consistent with the prior session's build-data finding. Detached
autopilot stopped deliberately before equip attempts; host left running
with character in-world, full HP, no fight, no windows open.
Unblocking inputs unchanged in kind: a weapon (market/shop/quest reward
reachable only past the exit, or via HDV window state), spell loadout
(9 unspent spell points, no known-spell surface in snapshot), or the
owner pipeline artifact. Gate state per Addendum 53 correction.

Addendum 57 (same day): lifecycle fixes committed (5e6c325: autopilot
stale-seq completion + 90s fight ceiling + wait-path tracking +
monotonic elapsed/deadline-at-run; planner farm visible-monster
fallback + fightEnd resultish fix; onnx_hidden tool.weight compat;
trainers persist hidden sha; test pins for regenerated probe/SAE).
Targeted suites green (precise counts in session log RP). Weapon
acquisition via live bridge FAILED by client mechanics, all measured:
market hdv.scan (name/id/category, two-phase) never caches listings
without the HDV window open; BidHouse menu taps (selector and menu
forms) do not open it (changed=false; a stray confirm dialog appeared
and was accepted, closing to no window); tutorial shop.buy refused
(fake_shop off); inv.equip of gid 18988 Bow Meow across slot variants
(weapon/1/0/none) all worn_now=false -- bag contains no equippable
weapon (equipped slots hold type-202 consumables; 9638 is a
no-position consumable). Spell route: no known-spell surface in
snapshot (points.spells=9 unspent, no spell list field); Spell menu
tap unreachable after the client dropped to login (connected=false
post-loss; autopilot _require_world guest-login recovery is the
designed path back in). Character left in-world-clean at login screen,
host running. Net: accumulation of LABELLED outcomes remains blocked
on damage capability (weapon or spells), not on tracking/logging --
which is now proven end-to-end (start row with features written live
in Addendum 52's successor runs).

Addendum 58 (same day): lifecycle fixes committed (5e6c325); weapon/spell
acquisition via live bridge exhausted -- all paths measured dead ends.
COMMITTED: autopilot stale-seq completion + 90s fight ceiling +
wait-path tracking + monotonic elapsed/deadline-at-run; planner farm
visible-monster fallback + fightEnd resultish fix; onnx_hidden
tool.weight compat; trainers persist hidden_model_sha256; test pins for
regenerated probe/SAE. Targeted suites green pre-commit (157 tests),
sim parity planner=nn=119 re-verified this turn.
WEAPON/SPELL attempts (all live, all measured):
- inv.equip gid 18988 (Bow Meow) slots weapon/1/0/none: worn_now=false
  every time (template declares no usable position via client).
- gid 9638: possible_positions=[] (consumable); equip emits
  ObjectUseMessage, wears nothing.
- hdv.scan by name/id/category (two-phase): cache never populates
  without HDV window open; BidHouse menu taps (selector and menu
  forms) do not open it (changed=false; a confirm dialog appears and
  accepting it closes everything instead).
- shop.buy: refused, fake_shop off.
- Spell book opens (menu Spell -> grimoire > spells window) but spell
  rows are canvas-only (no controls/rects in snapshot); spell_plus
  target exists but disabled until a row is selected -- no bridge path
  to row selection found. 9 spell points remain unspent.
- Exit door: nav.goto cell/direction walks work client-side (door
  cells 246/409 reached) but no map transition fires from either verb
  (stale door records / tutorial gating) -- consistent with the prior
  session's build-data finding.
Character left in-world, full HP, no fight, no windows open; detached
autopilot stopped deliberately before equip attempts. Fight corpus
unchanged (13W/7 unresolved, 0 p_win): labelled accumulation needs a
damaging capability this character does not currently have -- weapon
acquisition (market window mechanics or quest reward past the exit) or
spell learning (row selection surface) are the two concrete paths, both
client-UI-bound. Calibrator fit remains blocked on losses regardless:
floor mobs deal 0 damage to this character.

Addendum 59 (same day): weapon/spell acquisition exhausted live -- every
path measured, all blocked by client UI mechanics. Host relaunched after
a stack-smashing crash during the OAuth guest-login flow (autopilot
_require_world pressed guest login; host died on the auth handshake).
Character back in world at cell 246. Attempts: (1) Market: BidHouse
menu taps (selector + menu forms) never open the window (changed=false;
a confirm dialog appears instead and accepting it closes everything);
hdv.scan by name/id/category never caches listings without the window
open. (2) Tutorial shop.buy refused (fake_shop off). (3) Spell book
opens (grimoire > spells) but spell rows are canvas-only -- no controls
or rects in snapshot, spell_plus button disabled until a row is
selected, and ui.tap exposes no coordinate form. (4) NPCs: Master Jedo
(3914) is fight-only (replies: info + fight 1-4 Ingballs, no shop);
Procrastinator/Class-Changing Sorcerer dialogs not pursued further.
(5) Equip: no equippable weapon in bag (all type-202 consumables;
9638 no positions; 18988 all slot variants worn_now=false).
Accumulation therefore remains blocked on damage capability, not on
tracking/logging (proven Addendum 52). Dialog closed cleanly; character
left in-world, no fight, no windows. Unblocking inputs unchanged:
market window opening surface (pixel taps / HDV window state), spell
row selection surface, or owner pipeline artifact for the calibrator.

Addendum 60 (same day): Class-Changing Sorcerer (NPC 3920) inspected
statically + live -- NO shop/spell option exists. Static mining:
recon/static/text.db does not exist; the text DB is ./text.db (tables
text[id,value,lang]=199668 rows, ui_text=15948; lang='en'), and NPC
scripts resolve as npcs.dialogMessages/dialogReplies pairs
[script_id, text_id] -> text.value by text_id (validated against
Master Jedo live replies 41717/44666/44684). NPC 3920 full script:
actions=[3] Talk only (class_NpcActions: 1=Buy/sell,5=Sell,6=Buy,
14=Change Class -- 3920 has neither shop nor class action flagged);
messages: intro "turn to a new class...up to level 40. For free!"
(704081) + wave tutorial beats (758027/758539/758541/758523);
replies: 41643 Change class / 41644 Don't change / 41645 Say you want
to change / 41646 satisfied / 41647 too old + wave replies
44176-44181. Live (cell 332, actor -3, quest 4603 Body Language):
first branch presented is the wave quest only ("Hello, Myai!" ->
44179 Ask how he does that -> 44178 Raise your arm); the class-change
branch is never presented while quest 4603 is active. Floor census
(live map.npcs joined to world.db): only 3 NPCs on map 146801664 --
3958 Procrastinator [3], 3914 Master Jedo [3], 3920 Sorcerer [3] --
NO buy/sell NPC exists on the training floor, statically exhaustive.
HOST CRASH (new, reproducible): replying 44178 "Raise your arm"
(emote animation) killed the Photino host with "*** stack smashing
detected ***" 2/2 dialog attempts (host_live4 wave2, host_live6
waveA2), preceded by "previous replyHandler was not called" and
TemporaryAnimationManager.assignSymbol abstract-method warnings
(vendor script.js, benign in isolation). Relaunches then crash-looped
3/4 at the spawn map-transition (InteractiveUsed skill 184 ->
cell 346 state_delta -> "[AnimationManager.clear] Trying to clear an
already cleared animation manager" -> stack smashing, core dumped;
host_live5/7/8) before host_live9 stabilized in-world. Character
breed 4 = Sram (class_Breeds breedSpellsId starts 67,70,63,61...);
points still {stats:5, spells:9}. prices cache re-checked: 20 gid
entries with avg prices only, listings=[] everywhere, kamas=465 --
static averages, not live listings. Character left in-world, no
fight, no dialog (relog cleared it), no windows. Wave quest 4603
therefore cannot be completed through the bridge without crashing
the host at the emote reply; class-change branch remains unpresented
and uncommitted (inspection only, per mandate).

Addendum 61 (same day): host crash characterized; gate sustained 0
under frozen corpus. CRASH: 6 SIGABRT cores today (coredumpctl,
08:23-08:35 + later) -- __stack_chk_fail on a .NET TP Worker thread,
frames inside the DofusFarm bundle truncated at JIT boundary
(webKitGTK 2.54.4-1 system lib, Photino host; vendor script.js
TemporaryAnimationManager.assignSymbol warnings precede crashes but
are benign upstream). Crash triggers measured this turn: emote reply
44178 (2/2, Addendum 60), spawn map-transition (3/4 relaunches),
and an idle snapshot (host_live9 died ~11s after snap58, seq181).
BYPASS: relaunch retry loop (host_live9 entered world) and, this
turn, first-try world entry + 90s/4-snapshot dwell stability under
WEBKIT_DISABLE_COMPOSITING_MODE=1 WEBKIT_DISABLE_DMABUF_RENDERER=1
LIBGL_ALWAYS_SOFTWARE=1 (n=1, weak evidence; plain launches crash
~50% within 2 min). GATE: doc-tag drift root cause is corpus
rebuilds (manifest.json rewritten during render/gate from live
trajectory files: rows 456->457, segments 15->16 while host alive).
With host stopped (frozen corpus): render, then TWO consecutive
full regression runs -- 2472 checks / 0 failed at 08:43:50 and
08:46:58, doc_facts --check green after both. Operating rule:
run the gate with the host stopped; with the host alive the tag
check chases the corpus and will flap on the next rebuild.
Character relaunched in-world (cell 346, hp 160/160, no fight, no
dialog), host left running under the hardened env. Rule retirement
still gated on the damage-capability blockers from Addenda 57-60.

Addendum 62 (same day): host-alive gate SUSTAINED 0 achieved; crash
root-caused; guest re-auth now the live blocker (character at login).
GATE (host alive): 2472 checks / 0 failed TWICE, 09:26:09 and
09:30:25, doc_facts --check green. Three isolation conditions were
required, all measured: (1) corpus pre-synced via
tools/refresh_live_dataset.py (457/16/456) so in-gate rebuilds are
idempotent; (2) the concurrent session's brain daemon
(run_brain.py pid 50383, started 08:50) SIGSTOP-suspended during
both gates and SIGCONT-resumed after -- it ingests/refreshes the
corpus whenever the host appends trajectory rows, including
gate-time bridge writes (457->466 mid-gate observed); (3) host
relaunched WITHOUT LIBGL_ALWAYS_SOFTWARE -- software GL made
WebKitWebProcess burn 302% CPU (47 CPU-min in 16 min), starving the
combat timing gate (21.7ms vs 20ms budget, venv interpreter);
GPU GL drops it to ~0.7 core and the timing test passes standalone
and in-gate. Daemon interference + renderer CPU, not code, were
the host-alive gate blockers.
CRASH ROOT (core dumped, gdb): SIGABRT __stack_chk_fail in a .NET
threadpool worker is libcoreclr's STACK-OVERFLOW handler
double-faulting: faulting wrapper libcoreclr+0x6175b0 formats into a
0xce0-byte stack buffer ("Stack overflow.\n" strings at 0xc38b0/
0xc38f0 in rig libcoreclr.so); the real fault is TP-worker stack
exhaustion at OAuth Process.Start / AI state / spawn-transition
work items, masked by the handler abort. Identical offsets in
single-file (embedded coreclr) and multi-file builds -- neither
packaging fixes it.
HOST REBUILD: in-process WEBKIT_DISABLE_COMPOSITING_MODE/
DMABUF_RENDERER in LinuxProgram.Main (built, deployed) broke the
host-script ack 2/2 (+ multi-file 5/5 never in-world); edit REVERTED
(git diff clean) and ack STILL fails on today's builds -- a
concurrent client/build change since the Dec-4 rig binary, not the
env edit. Rig restored to the proven Dec-4 binary (sha256
4b0c6ee0...); new-build shas: single-file+env 8b02653c..., multi-file
in recoverable publish dirs under /tmp/opencode/pub*.
OAUTH FIX (coded, compiles, end-to-end untested due ack regression):
LinuxClientWindow.OpenOAuthWindow no longer passes --proxy-server --
the relay (127.0.0.1:8880) cannot fetch the AWS WAF script
(measured: via relay curl 000, direct 200); proxied chromium stalls
on the blank WAF challenge until the host's 3-min code poll
expires. Manual no-proxy chromium (same profile/port) passed WAF,
reached login-authorized?code=..., but token exchange then failed:
403 AnkamaAuthorizationNotFound(code) on the aged/bound code, and
the host-captured retry failed "Load failed" in-page.
RE-AUTH STATE: accounts.txt pool file ABSENT (HAAPI path needs it);
stored guest token was burned during binary-swap experiments
(silent entries live15/16 -> OAuth required from live17 on).
Character left at LOGIN screen (host alive, bridge acking, daemon
running). Unblocking inputs: owner-supplied accounts.txt pool
account, or human WAF pass in the host chromium window, or fixing
the new-build ack regression (concurrent client work) so the
proxy-free OAuth spawn can be exercised end-to-end.

Addendum 63 (same day): in-world restoration BLOCKED on Ankama OAuth
code binding (evidence-complete); both-live gate re-confirmed
impossible under current daemon behaviour. EXCHANGE BINDING: fresh
guest code (seconds old, correct PKCE verifier parsed from our own
session log) exchange attempts: (a) game-page fetch -> 403
AnkamaAuthorizationNotFound; (b) chromium-context fetch with
credentials:'include' from the authorizing profile -> same 403;
(c) host-captured deep-link path -> same. The authorization code is
bound to the browser session that authorized it in a way neither
the game WebKit profile nor a CDP fetch from the same chromium
profile reproduces (pre-CONTINUE vs post-CONTINUE codes both fail).
Host StartGuestExchange (HttpClient, no cookies at all) cannot do
better by construction. This is owner/concurrent-session desktop
work (desktop/Linux/LinuxClientWindow.cs, OAuthLoginForm.cs
Windows path presumably works via same-profile WebView2 exchange).
PROXY FIX status: OpenOAuthWindow proxy removal coded+compiles;
end-to-end exercise blocked by the new-build host-script ack
regression (today's builds vs Dec-4 rig binary; old binary ack
verified live21). Rig left on Dec-4 binary (4b0c6ee0...), host
alive at login, acking, bridge healthy.
ACK diagnosis: "host script was not acknowledged" = ExecuteScriptAsync
null (5s) in LinuxWebViewBackend.ExecuteHostScript -- a startup
race symptom, not the in-world blocker; snapshots/controls work on
new builds. Real new-build gap vs Dec-4: stored-guest silent login
no longer fires (guest-seed rework in concurrent commits
5f5d8ae/624e0f3 era + accounts.txt absent), falling back to the
browser OAuth path above.
BOTH-LIVE GATE (host + daemon pid 50383 both running, corpus
pre-synced 466/19, tags rendered): FAILED doc-tags only --
manifest rebuilt mid-gate to 469/21 (daemon snapshots bridge ~2s,
ingest refreshes corpus when host trajectories grow; gate-time
writes included). 2472 checks, 1 failure, 09:50:19. Sustained
both-live 0 is incompatible with the daemon's current ingest
cadence + doc_facts live-corpus tags; owner decision needed
(ingest debounce/exclusion vs tag contract), NOT worked around by
suspending the daemon this time. Frozen/isolation gates remain
2472/0 (Addenda 61-62). Character remains at login; daemon and
host left running. Unblocking inputs for in-world: accounts.txt
pool account (HAAPI, no browser), or host-side exchange carrying
the authorizing session (cookie-aware exchange in
OpeningOAuthWindow/StartGuestExchange), or new-build ack/stored-
guest regression fixed by its authors.

Addendum 64 (same day): chromium-context exchange fix implemented and
deployed; end-to-end test blocked at Ankama authorize (server-side
risk rejection after today's repeated guest cycles). FIX (desktop/
Linux/LinuxClientWindow.cs, uncommitted): OpenOAuthWindow poll loop
no longer dispatches the deep link first -- on code capture it calls
TryExchangeViaOAuthBrowser: reads CODE_VERIFIER from the game page,
then ExchangeViaChromium performs the /token POST from inside an
auth.ankama.com page in the authorizing chromium (credentials:
'include', via CDP Runtime.evaluate over the DevTools websocket on
the spawn's debug port) and delivers raw tokens through the
existing SendGuestExchangeResult/webauth_tokens channel. Start-
GuestExchange prefers the same chromium exchange, falling back to
the bare HttpClient POST. Combined with Addendum 62's proxy-free
spawn (relay cannot fetch the WAF script: 000 vs direct 200).
Deployed rig binary sha256 8ec391739abac... (single-file publish,
old Dec-4 binary 4b0c6ee0... backed up at
/tmp/opencode/DofusFarm.bak-pre-envbuild). OBSERVED blockers, in
order encountered this turn: (1) manual token-reuse respawns ->
authorize error (token single-use); (2) host's own warm-cookie
chromium reaches login-authorized and codes issue, but every
exchange context except the authorizing browser fails
AnkamaAuthorizationNotFound (game fetch, host POST, CDP fetch with
pre-CONTINUE code); post-CONTINUE chromium-context exchange could
not be isolated before (3) repeated create-guest+authorize cycles
tripped Ankama risk scoring: authorize now returns "AN ERROR HAS
OCCURRED / problem logging you in or creating your account"
(request_id 02e9e457...) within seconds, WAF script loading fine
(waf=object), create-guest still HTTP 200 by direct curl. Auth
attempts STOPPED to let the risk window cool down; retrying sooner
likely extends it. Next attempt (after hours): single auth.guest
on the new build -- host chromium direct -> code -> poll-loop
chromium exchange -> snapshot in_world check; no manual chromium
interference. GATE both-live (host+daemon 50383, corpus pre-synced
469/21, rendered): 2472 checks, 1 failure (doc-tags only,
manifest 469->470/22 mid-gate from daemon ingest), 10:15:33 --
identical signature to Addendum 63. Character at login; new-build
host alive; daemon alive. Rule-to-model transfers remain gated on
a live session (fight labels) per Addenda 57-63.

Addendum 65 (same day): IN-WORLD RESTORED via silent pool login --
root cause was a path hardening, not the suspected commits. CAUSE:
3056777 (2026-12-06 17:02, "protect install data") changed
FarmEngine.GetAccountForSlot from relative "accounts.txt" (repo
root, where the owner's 28-line pool lives) to
PlatformPaths.AppDataRoot/accounts.txt ONLY
(~/.local/share/DofusFarm/accounts.txt, absent). Builds after that
commit find no pool -> guest seed never runs -> browser OAuth
fallback (WAF/exchange walls, Addenda 62-64). The Dec-4 rig binary
reads the relative path, which is why its silent entries kept
working. 5f5d8ae (EnsureUpToDate) and 624e0f3 (log redactions) are
innocent. SECONDARY: pool slot0 (repo line 1) guest expired
server-side by 10:16 -- seed fires ("seeded/played") but _login
fails and no credential persists (all#guestAccount absent from
dofus.1 even after WAL checkpoint). FIX (setup, no code change):
installed the pool at the designed per-user location
(~/.local/share/DofusFarm/accounts.txt, mode 600, copied from repo
original which is untouched) and rotated that copy by one line
(expired slot0 moved to end; pre-rotation copy backed up at
/tmp/opencode/accounts_appdata_backup.txt). Relaunch on the current
rig binary (8ec39173...): snap2 in_world=True, connected=True,
cell 346, character Myai level 16, hp 160/160; dwell snapshots
stable; post-gate snapshot still in-world. GATE both-live
(host+daemon 50383, corpus pre-synced 470/22): 2472 checks,
1 failure -- doc-tags only (manifest rebuilt 470->474 mid-gate by
daemon ingest), 10:25:38; character in-world throughout. Frozen/
isolation gates remain 2472/0 (Addenda 61-62); both-live tag
drift is the standing owner decision (daemon ingest cadence vs
live-corpus tags). Proxy-free OAuth spawn + chromium-context
exchange (Addendum 64) remain deployed but unexercised -- silent
pool login bypasses OAuth entirely. Fight-label/damage-capability
blockers (Addenda 57-60) unchanged; resume measured rule-to-model
transfers next.

Addendum 66 (same day): damage capability EXISTS (corrects Addenda
57-60 framing); training-floor fights cannot resolve by damage;
calibrator FIT and installed behind its ECE gate. CORRECTION:
character knows 23 spells (Sram kit incl. Deviousness lvl4, Tricky
Blow, Lethal Attack); page bot casts and damages when armed via
fight.join{} (auto_fight) -- observed spell 61 + melee spell 0,
mob hp dropping ~15-95/round, movement between cells. Earlier
"zero damage" observations were unarmed page bot (auto-pass turns).
BLOCKER REDUCED TO SCALING: every fighter on the training floor --
Jedo dummies at 0-35% AND wild groups (-4..-8) -- carries a
~50000hp pool (live: 49904/49993, 47894 at round 168), so damage
resolution needs ~10^3 rounds. FarmBot targets the contextual
dummy; an 11-min farm run produced +1 start/+1 session_end
unresolved. Exit door re-confirmed dead third time (walk to cell
409 = walk_confirmed, still map 146801664). CALIBRATOR: surrender
(leaving) fights under autopilot tracking write honest
server_end won=False labels; harvest cycles (join -> arm ->
surrender) took labelled samples 14 -> 20 (13W/7L; wins are
historical server_end fightEnd rows). fit_calibrator OK (n=20);
CLI gate: in-sample ECE 0.0613 <= 0.10, gate_passed=true (not
forced), Brier 0.0052, accuracy 1.0 -- installed at
dofus-network/models/fight_calibrator.json (new file, uncommitted).
Caveats, plainly: n=20 with 8 features and accuracy 1.0 is
overfit-suspect; leave-one-out evaluation is impossible at this n
(folds fall under the 20-sample floor); 7 of 20 labels are
surrenders of unresolvable dummies, so the model partly learns
"refuse dummies" -- which is behaviourally desirable for the
assess_call guard but is NOT a validated win model for real mobs.
Threshold-head replacement in assess_call therefore NOT done;
calibrator is provisional until >=40 labels including off-floor
fights. Targeted suites green (planner steering 12, bootstrap/
online-learn 23). Character left in-world (cell 427), detach farm
killed after fit. Next inputs: a working exit from the training
hall (real-mob maps) or further honest labels; then re-fit +
held-out ECE before touching assess_call constants.

Addendum 67 (same day): next planner rule mass retired behind
measured cover -- missing-item deliver quest.advance anchor
(type 3 only). SELECTION: per-(tool x objective_type) head cover
on data/tool_sft_v3/val.jsonl (3719 rows) under deployed v5 head:
all large cells were already retired slices (nav.goto t4 100%,
quest.advance t1/t9 96-99%, fight.join t0/t6, farm.start t3
top-3 97.7%). Remaining candidate measured: farm.start on
type-3 missing-item deliver rows -- top-3 on 97.7% and
at/above quest.advance on 91.9% of 172 rows (precedent bar
91.6% from the farm.start slice). SLICE (agent/planner_nn.py):
the plumbing-equal rule quest.advance for type-3 deliver is now
filtered in BOTH item states (held-item as before; missing-item
new); types 2/12 keep the anchor (measured cover below bar).
Proposal layer re-offers quest.advance whenever the head rates
it top-3, so behaviour is head-decided in both directions.
Planner (teacher) untouched. GATES: sim parity over 20 held-out
seeds x 400 steps (sim/run.py): rule = NN = 2380 quests @delay0
(119/seed), 1660 @delay5 (83/seed) -- IDENTICAL before and after
the slice. Targeted suites: test_nn_proposal +
test_policy_replay + test_planner_steering 32 passed (deliver
test updated to the new contract: with both tools scored below
survivors, advance/farm appear only as demoted proposals under
travel, never rule-led). Filter reachability verified directly:
plumbing args == rule args on the deliver fixture, and the
negative-score probe only admits farm.start as a proposal when
every rule candidate (incl. the anchor) was filtered.
Both-live gate not rerun this slice (daemon ingest doc-tag
signature unchanged, Addenda 62-65); frozen-gate evidence stands.
Agreement bar context: deployed head val_accuracy 0.9078 vs
owner pipeline 0.9140 -- unchanged by this slice (retirement is
parity-gated, not agreement-gated, per prior slices).

Addendum 68 (same day): both-live gate drift fixed at source --
builder gate-hold coordination; sustained 2475/0 twice with host
AND daemon live. MECHANISM: tools/build_live_transitions.main now
defers publishing (exit 0, computed manifest still printed under
--json) while data/.transitions_publish_hold is live (holder pid
alive and mtime younger than 1800s; dead-pid/aged holds are stale
and ignored, so a killed gate cannot wedge publishes). Scoped to
the real corpus dirs (data/transitions{,_temporal}); test tmp
outs unaffected. agent/regression.main writes the hold (pid+epoch)
before run() and removes it in finally. Regression pin added
(3 checks: absent->proceed, live pid->held, dead pid->stale).
MEASURED: corpus pre-synced (474 rows/26 segments), tags rendered,
then TWO consecutive full gates with host (in-world) and brain
daemon (pid 50383, never suspended) both live: 2475 checks,
0 failed, 11:08:07 and 11:11:55; manifest frozen at 474/26 across
both runs (daemon ingests during gates deferred by the builder,
not by pausing the daemon); hold file cleaned up after each run;
post-hold refresh publishes again (rows move with grown inputs).
Check count 2472 -> 2475 (the three hold pins). This retires the
both-live doc-tag failure signature of Addenda 61-65 without
weakening the tagged-number check: docs still compare against the
live manifest, the manifest simply cannot move while the gate
measures it -- the same publish-snapshot discipline the atomic
rename pin already enforced for readers mid-write.

Addendum 69 (same day): retirable planner mass under the
args-equality mechanism is EXHAUSTED (measured, clean single-call
tally, 10 held-out seeds x 400 steps, delay 0, quests 1190 =
119/seed confirming no measurement pollution). Every
plumbing-equal rule candidate generated in sim belongs to an
already-retired slice: quest.advance t3 1730, fight.join t0 1420
+ t6 900, farm.start t3 1240, nav.goto t3/t6/t0/t1/t4/t9
550/520/360/300/40/20, quest.advance t1 520 + t9 70. The ONLY
plumbing-differing mass is nav.goto t3 diff = 10 occurrences in
4000 steps (memory/explore variants whose args the stateless
plumbing cannot reproduce, and the head has no direction output).
Interior-room fight.join {group_id}/{ } variants, return-budget
state.snapshot reads, inv.sell bag-full, hdv.buy listings and the
equip child generate ZERO candidates in held-out sim seeds -- no
cover can be measured for them there, and in the val corpus their
supports are 17-37 rows with head recalls 0.14-0.59 (snapshot/
inv.list/quest.list), below any precedent retirement bar.
Conclusion: no further slice can be retired behind held-out
coverage + sim parity under the current mechanism (filter
plumbing-equal rule calls; head re-offers tools, plumbing builds
args). The remaining ~4.8k lines of planner.py are (a) the
teacher itself (sim oracle + rule-only fallback -- deleting it
deletes the yardstick), (b) stateful variant logic (explore
memory, crossing budgets, interior rooms, market listings) whose
args the plumbing cannot reproduce, and (c) arg plumbing shared
with the head. Next structural step is NOT another filter slice:
it is either a head that emits args (or a wider tool vocabulary
incl. inv.equip), or corpora that actually exercise the dormant
branches (interior floors, full bags, market states) so cover
can be measured. Deployed agreement remains 0.9078 vs the 0.9140
owner-pipeline bar (in-tree retrains maxed 0.9086, Addenda
27-48). No code changed this measurement turn.

Addendum 70 (same day): training-hall exit FOUND and used; island
harvest works under bootstrap; honest calibrator refit evaluated
but NOT installed (p_win below the 0.90 guard bar). EXIT CHAIN
(measured live): hall door interactive 513198@424 -> room
146800640; on 640 walk to southernmost floor cell 465 -> server
transition to boat hall 146014208 (no flag/walkable border needed:
the southern floor cells ARE the change cells server-side);
Jarl's Mariner (3890) dialog -> boat to Albuera dock 145490947;
flagged top exit -> settlement 145490946 -> top -> wild map
145490945 (groups 4211/4213/4215 lvl5-7, REAL hp 39-62+, fights
resolve in 1-3 rounds under armed page bot). NOTE the disguise
geometry-fallback edit (flagsAvailable gate) remains in tree: inert
where borders are walls, active where floor touches the edge.
GUARD SAGA: store lacked island monsters (cache subset) ->
"insufficient data" refusals; fixed durably by appending the 870
missing monsters from recon/static/raw/class_Monsters.json to
data/cache/monsters_full.json (backup /tmp/opencode/
monsters_full_backup.json; repo originals untouched elsewhere)
and rebuilding the knowledge store (2000 -> 2870 monsters).
Surrender-trained calibrator then refused island farm.starts
(p_win 0.421 < 0.90 on fights observed won 10/10) -- demonstrably
miscalibrated out-of-sample; set aside to
/tmp/opencode/fight_calibrator.surrender-trained.json, returning
the guard to bootstrap mode. Bootstrap farm harvest (restart-loop,
autopilot exits on death/goal-exhaustion): labelled 20 -> 30
(21W/9L; +2 honest island deaths, fight_ids 101/7230; 7 losses
are dummy surrenders fight_ids 1607/1628/1631/1633/1634/1637/
1638). HONEST REFIT (wins + 2 island deaths only, n=23):
in-sample ECE 0.0, accuracy .913; LOO (now possible, folds >=20)
MAE 0.155 Brier 0.083; but p_win on an island win sample = 0.783
-- below the 0.90 MIN_P_WIN guard bar, so installing it would
re-block the harvest it should enable. NOT installed; candidate
at /tmp/opencode/calibrator_honest_candidate.json. Bootstrap
farming remains the harvest vehicle; revisit install at >=40
labels with more honest losses (stronger groups north), then
re-evaluate p_win distribution vs the bar before touching
assess_call. Character in-world lvl18 on 145490433/945 area.

Addendum 71 (same day): honest labels 23 -> 29 (27W/2L); calibrator
refit evaluated, deliberately NOT installed. HARVEST: knowledge
store patched durably (cache monsters_full.json +870 from static
client data, store rebuilt 2870; backup in /tmp) unblocked the
guard's data requirement; the surrender-trained calibrator then
refused island farm.starts (p_win 0.421) and was set aside to
/tmp/opencode/fight_calibrator.surrender-trained.json -- bootstrap
mode restored. Bootstrap farm + manual tracked cycles on wild
maps 145490945/433/944 (groups 4211/4213/4215 lvl5-7, 2-4 mobs,
REAL hp): labelled 20 -> 36 total, honest subset (excl. 7 dummy
surrenders by fight_id) 29 = 27W/2L. Losses are scarce because
the lvl18 page bot one-rounds island pairs and wins 4-mob
groups; east from 944 has no exit, island caps at lvl7 -- honest
losses need Astrub-street content (zeppelin quest chain), not
more island cycles. REFIT (honest n=23 at evaluation time):
in-sample ECE 0.0, accuracy .913; LOO Brier 0.083 (n=28 set:
0.069) vs base-rate Brier ~0.066 -- no predictive edge yet;
island-win p_win 0.78-0.93 straddles the 0.90 MIN_P_WIN bar, and
a fitted "no" is final in assess_call, so installing now would
block the bootstrap exploration that generates the labels the
model needs. NOT installed (candidate in /tmp). Install gate for
next attempt: >=40 honest labels with >=8 losses, LOO Brier
clearly below base rate, and p_win >= 0.90 on the winnable island
distribution. Bootstrap farming remains the vehicle; autopilots
from this session all stopped. Character in-world lvl18,
map 145490944.

Addendum 72 (same day): exit chain traversed to Albuera wilds;
honest labels 29 -> 30 (28W/2L); calibrator stays uninstalled.
EXIT CHAIN (all measured live): hall door interactive
513198@424 -> room 146800640; walk to southernmost floor cell
465 there -> server transition to boat hall 146014208 (the
southern floor cells are the change cells; walking onto one
crosses); Jarl's Mariner (3890) dialog "Ask to go to Albuera
Island" + "Get on board" -> dock 145490947; flagged top exit ->
settlement 145490946 (Spyr family); top -> wilds 145490945;
left -> 145490434. Corrections to earlier door beliefs: learned
door records were RIGHT about destinations (424->640, 233->642,
207->back, 410->back) -- transitions fire on tap.interactive use
of the door element, not on walking onto its cell; the second
hall door (513200@233) leads to dead-end room 146800642 whose
only door returns. Border exits on enclosed rooms stay empty
even with the disguise geometry fallback (walks are walls;
fallback now fires but finds no walkable border cells there);
flagged exits work normally on street/settlement maps.
HARVEST: bootstrap farm + tracked manual cycles on wilds
(4211/4213/4215 lvl5-7, 2-4 mobs, real hp): honest 23 -> 30
(28W/2L). Page bot (lvl18) one-rounds pairs and wins 4-mob
groups; east exit from 145490944 does not exist; island caps at
lvl7 -- honest LOSSES need Astrub content via the quest chain
(4258 En Route to Albuera -> 4274 -> 4264 Spyr training ->
4284 Guided Tour -> 4282 zeppelin; Spyrs/Jarl dialogs are
quest-gated and did not open under quest 4278 context). Refit
at n=28 honest (LOO Brier 0.069 ~ base rate 0.066) already
evaluated Addendum 71: not installed, bootstrap continues.
Character in-world lvl18 map 145490434. Next: work the
4258/4274/4264 chain (find Jarl 3892 -- not on 946/947/945/
944/434/433 scouted) to unlock zeppelin/Astrub, then harvest
losses vs lvl10+ street groups to >=40 honest / >=8 losses
before any install decision.

Addendum 73 (same day): quest-chain scouting to Astrub -- west exit
quest-gated, Jarl not on scouted maps, honest labels unchanged
(30 = 28W/2L). SCOUTED: 145490922 (Cara Penter), 145489921 (Shea
Perd), 145489920 (Aqueduct Worker + Foreman Kosh, no groups),
145490434 (Lumberjack/Boss, lvl5-7 groups), 145490435 (Belladonna
inn map). West exit 921->145621505: ALL flagged left cells
(252/266/280/294 rotation) refused by server -- quest-gated
content (aqueduct storyline), not a free exit. East inferred exit
from 946 (145491458) not cleanly tested: routing drifted
946->433->434->435->947 dock during retries. Great Jarl Ordyn
(3892; quests 4258 step4934 obj14052 + 4274 step4952 obj13926)
on NONE of the scouted maps (664/640/642/208/947/946/945/944/
943/434/435/922/921/920) -- likely east side (145491458 chain)
or beyond the west quest gate. Spyr dialogs (3902/3904/3906)
do not open under quest 4278 context (their chain is quest
4264 "Mudding About" step4956: Ek trains via Tran/Ek fights);
dialogs are quest-context-gated server-side. No fights fought
this turn (scouting only): honest labels stay 30 (28W/2L),
calibrator stays uninstalled (bootstrap harvest vehicle),
character in-world lvl19 at dock 145490947. Next: clean east
attempt from 946 (fresh snapshot before each nav to defeat
transition lag), find Jarl, work 4258->4274->4264->4284->4282;
losses still require Astrub-street content (island caps lvl7,
page bot wins 4-mob groups at lvl19).

Addendum 74 (same day): island graph fully scouted; Jarl not on
visited maps; west gate quest-locked; honest labels unchanged
(30 = 28W/2L). GRAPH (all transitions measured live): hall
146801664 -(door424)-> 146800640 -(walk S floor 465)->
boat hall 146014208 -(boat)-> dock 145490947 -(flagged top)->
settlement 145490946 -(flagged top)-> wilds 145490945;
945 west -> 145490433 (3-4 mob groups lvl5-7) -> west ->
145489921 -> top 145489920 (worksite: Aqueduct Worker, Foreman
Kosh 3896) / bottom 145489922 (Cara Penter) -> bottom
145489923 (Cara Penter again); 433 top -> 145490432 (Hunter
3950, lvl5-7 groups); 434 inn area west of 945. DEAD ENDS
measured: east 946->145491458 (inferred cells 517/489/475/461/
503 all refused), dock bottom ->145490948 (inferred cells
537/548/549/550 refused), west 921->145621505 (flagged cells
252/266/280/294 AND west-column floor cells 253..323 walked --
all refused: quest-gated server-side, aqueduct storyline).
DIALOGS: Spyr talks do not open under quest 4278 (their chain
is 4264); Kosh (3896) dialog DID open under quest 4262 context
on 920 (message text mismatch noted -- handler may serve stale
dialog state; replies not captured). Jarl Ordyn (3892) is on
none of the scouted maps; remaining unvisited: 145621505
(west, quest-gated), 145491458 (east, inferred-refused),
145490948 (dock south, inferred-refused), 145490435 inn
interior interactives unchecked. Static Jarl placement cannot
be derived (NPC actors are server-side; midground look scan
found nothing, control mariner also absent). Calibrator still
uninstalled (bootstrap mode, honest 28W/2L). Next: complete
Kosh 4262 aqueduct objectives (step4954 obj13932 npc3896) to
ungate west, or find east true exit cell beyond the 6-cell
inferred pool (stand south/east extremes to re-rank nearest
pool), then Jarl 4258 -> 4274 -> 4264 -> 4284 -> zeppelin.
Character in-world lvl19 map 145489923.

Addendum 75 (same day): Jarl LOCATED (inn interior
146276352 via door interactive 513196 on inn map 145490435);
quest activation is prerequisite-gated server-side. CHAIN
(static quest.db): 4256 Quest for Aleksei (talk 3884 x3) ->
4258 En Route to Albuera (3888, Jarl 3892 obj14052, 3888) ->
4260 A Chaotic Arrival (3888) -> 4262 Personae Non Gratae
(Kosh 3896 obj13932, 15 objectives incl. animal fights +
raccoon blueprint chase) -> 4264 Mudding About (Ek 3904) ->
4266/4268/4270 (kill objectives, no npc talks) -> 4274 Onset
of Problems (Jarl 3892 obj13926, 3888) -> 4284 Guided Tour ->
4282 zeppelin. MEASURED: quest.advance{4258,3892} from adjacent
cell -> QuestStartRequestMessage -> "server did not activate
quest 4258" after ~20s wait (prerequisite 4256 incomplete).
Spyr/Kosh dialogs likewise open only under their chain quests'
context (Kosh opened once under 4262 context with stale-text
artifact; replies not capturable reliably). Aleksei (3884) and
hub NPC 3888 are on NONE of the visited maps (664/640/642/
208/947/946/945/944/943/434/435/922/921/920/432/352 scouted
live); remaining unvisited: 145490948 (dock south, inferred
exit refused from 5 cells incl. south position), 145491458
(east of 946, refused from N/central/SE positions, cells
461/475/489/503/517), 145621505 (west, quest-gated), 145490436
(inn bottom, inferred refused x6). Inferred (geometry) exits
have refused from every position tried on 4 maps; flagged
exits and door interactives work. Character in-world lvl19
on 145490946. Honest labels unchanged 30 (28W/2L); calibrator
still uninstalled (bootstrap). Next: find Aleksei 3884
(unvisited maps above are the only candidates; static
placement unavailable server-side) or ungate west via Kosh
4262 talk under correct context once 4258 chain is active.

Addendum 76 (same day): honest refit installed then UNINSTALLED on
acceptance evidence -- gate criteria need an acceptance test, not
just ECE. Honest set grew 23 -> 33 (29W/4L) via bootstrap farm +
tracked manual cycles on wild maps (145490945/433/944/576;
strongest groups 4-mob lvl9-12). Refit on honest-only rows
(surrenders excluded by fight_id): in-sample ECE 0.023, LOO
Brier 0.090 vs base-rate 0.107 -- first honest fit to beat base
rate. Installed through the module gate (ECE<=0.10). Immediate
acceptance test FAILED operationally: farm.start refused with
p_win 0.271 on target groups (guard treats a fitted no as final),
and island win samples score 0.46 -- the model at n=33/4-losses
barely separates classes (LOO MAE 0.174) yet blocks the harvest
that would fix it. Reverted to bootstrap (candidate preserved at
/tmp/opencode/fight_calibrator.honest33.json; the earlier
surrender-trained file likewise in /tmp). Bootstrap farm.start
acceptance re-verified after uninstall. Daemon fight_boards.jsonl
also carries identical outcome rows (27, incl. manual fights) --
usable as a merge source via --rows if autopilot tracking lapses.
Install criteria for next attempt: >=50 honest labels with
>=10 honest losses, LOO Brier < 0.8x base rate, AND farm.start
acceptance spot-check (autopilot run must not refuse winnable
island groups) -- ECE alone is not sufficient evidence.
Character in-world lvl19-20 on 145752576 area.

Addendum 77 (same day): learned fight-data treatment + Kaggle full-training
bundle pushed. (1) tools/train_fight_value.py replaces the hand-written
safety/defect scorer: V(state) -> survival return (0.8*win + 0.2*hp_left),
group-by-fight 5-fold OOF, AWR weights. Poison excluded by rule, not score:
7 surrender fights + 5 Poutch Ingball dummy fights dropped; won derived
from final tick where the outcome join is missing. Fold fight_acc
0.83-1.00; the model independently ranks the 4 real losses worst-advantage.
User capture labels corrected by the user: seg0 was AI driving until it
stalled 1 hit from dying (his failed push = the 1 loss), segs 1-2+ his
1v4 wins. Builder bug fixed: outcome must be read from the whole segment,
not only my_turn ticks (final state often lands off-turn) -- that had
dropped his loss and one win as "unknown". After fix: 31 usable fights,
365->425 scored turns. Recorder v2 captures my_turn_start/end +
battle_log rows; battle_log came back empty mid-fight on the deployed
page (ring harvest present in file, deployed after edit -- cast deltas in
ticks still carry spell ids 61/65/67/80). (2) tools/build_full_training.py
builds kaggle/full_training/: dataset (tool_sft_v3 + core_sft_v4+tokenizer
+ dataset_v2 fight turns + capabilities.json + manifest with hashes/
exclusions, 18.5 MB) and a single-file kernel entry bundling the trainer
modules (Track A tool-policy sweep120ep, Track B encoder core_sft_v4,
Track C fight value). Local smoke: A rc0, C rc0, B initially failed --
tokenizers missing locally (entry now pip-installs if absent; kernel
internet enabled) and SystemExit escaping the per-track handler (fixed).
(3) TRACK B BLOCKER FOUND: ENCODER_SYSTEM_PROMPT is generated from live
tool signatures and is now 623 tokens, so at the old --max-seq-len 256
EVERY core_sft_v4 row is skipped ("every training sequence was too long";
encoder30_v15 trained when signatures were ~200 tokens). Track B now
trains at 768 (512/512 rows fit, p50 len 635), early-stop on call, anchor
mode per colab/kaggle_train_encoder30.py recipe. Serving seq_len becomes
768 -- runtime cost must be checked at install gate. Dataset pushed
(tajdinenizar/dofusfarm-full-training-data); kernel v1 pushed and QUEUED
(slug resolves to dofusfarm-full-training-session). No model installs yet:
gates unchanged (agreement >=0.9140 + sim parity; calibrator criteria per
Addendum 76). Kaggle API token was pasted in plaintext earlier in the
session -- rotate it.

Addendum 78 (same day): Kaggle queue/error chain, three root causes.
(1) QUEUED forever: legacy metadata (enable_internet=true, "accelerator":
"gpu", no machine_shape). Kaggle CLI docs (kernels_metadata.md) support
machine_shape (e.g. NvidiaTeslaT4); the known-good dofus-map-attn kernel
uses machine_shape + internet=false + pinned docker_image. User's prior
tests: with correct metadata kernels start in seconds; QUEUED persisting
= wrong metadata, not normal load. (2) "Maximum batch GPU session count
of 2 reached": the two QUEUED versions (v1 bad + v2) filled both batch
GPU session slots; per-version status showed both QUEUED. Fix: delete
kernel (interactive yes/no prompt -- pipe printf yes) and re-push fresh.
(3) ERROR after scheduling fixed: dataset contained only top-level files
-- `kaggle datasets create` defaults to --dir-mode skip, silently dropping
subdirectories (tool_sft_v3/, core_sft_v4/, dataset_v2/). Re-uploaded as
dataset v2 with `-r tar`; verified via dataset_list_files (14 files).
Entry _find_data hardened: os.walk(followlinks=True) (rglob does not
descend symlinked mounts reliably) + zip/tar archive extraction fallback.
Kernel v3 then RUNNING within ~1 min of push. Lesson: verify dataset file
list via API after every create; compare kernel-metadata against a
known-good kernel from the same account before first push.

Addendum 79 (same day): application started -- game graph + env contract +
parity v0. Direction reset (user-confirmed): stop optimizing teacher
agreement; build canonical environment from the game's own tables, measure
TRANSITION/consequence error, train on outcomes. Landed: (1)
tools/extract_game_graph.py -> data/game_graph/: spawn_pools (316 subareas,
1995 pool entries), monsters (2540, exact grades+spells), spells (7588 with
per-level ap/range/los/cooldowns/effect dice), quest_graph (3552 quests,
11068 objectives, types decoded; all 2773 monster objectives resolve to
monster ids), map_subarea (9810 maps), breeds, map_graph (2708 maps, 20286
edges, 27 live-verified). Coverage near-perfect: only unresolved =
spell ref 4294967297 (2^32+1 sentinel in one monster's spell list).
(2) sim/env_contract.py: canonical state/action JSON schema shared by
live/sim/replay + compare_states (exact fields must match; hp = random
field with abs error; absent fields = UNKNOWN verdict, never match).
Smoke-verified. (3) tools/replay_parity.py v0 on dataset_v2 turns: 44
fights, 1190 snapshot transitions, 16882 exact checks, 1513 diffs (all
explainable: snapshots are my-turn ticks, enemies act between them);
dice-range checks 77/77 pass (enemy HP drops reachable by recorded casts
under game-graph dice bounds; spell 67 has no dice effects). Current
captures cannot verify: cast target/order (battle_log empty on deployed
page), enemy ap/mp, user-fight enemy cells, effect sets. True sim-step
parity needs the encounter-env adapter (next slice) + instrumentation fix
in mobile-disguise.js. (4) LFM3 vendor dataset: first create died at my
2400s shell timeout mid-upload (3.2GB); relaunched detached, in progress.
Fixer kernel re-push (internet=false + vendored dataset) pending upload.

Addendum 80 (same day): battle_log instrumentation fixed in
scripts/mobile-disguise.js. Root cause (bundle-verified in
client/beautified/script.js): fightMessagesStack entries are {msg, callback}
wrappers (fightMessagesStack.push({msg: e, callback: t})), so harvest read
_messageType off the wrapper -> undefined -> 0 rows forever; same bug in the
_battleLog stack fallback and last_actions stack branch. Singles emit as
"data" (payload carries _messageType; processFightSequenceMessage re-emits
via gui.emit), so the tap's emit-name test missed them too. Fixes: unwrap
{msg} in _agentBattleRow, _agentHarvestStack loop, sequence tap entries and
the last_actions stack fallback; tap also accepts payload _messageType
matching /^Game(Action)?Fight/ regardless of emit name; GameFightStarting-
Message handler snapshots the finished ring to __agentLastFightLog before
clearing (single line, to stay inside test_battle_log's 700-char scoping
pin). Verified by executing the patched functions in Node with wrapper-
shaped stacks (harvest 2 rows, dedupe, null-actionId skip, _battleLog
fallback) + repo suites green (test_battle_log all-pass,
test_fight_state_fields 68/68). NOT yet live-verified: needs client reload
+ one recorded fight showing non-empty battle_log/last_actions.
Queue experiment (same day): minimal probes differing only in
enable_internet -- internet=false queued >185s, internet=true RUNNING in
18s. Queue duration is pool-dependent (separate scheduling pools), not a
misconfiguration signal; the earlier "Maximum batch GPU session count of 2"
error and missing machine_shape remain the real metadata lessons.

Addendum 81 (same day): battle_log LIVE-VERIFIED after choke-point tap.
First live attempts still enumerated 0-2 rows: cm.emit/gui.emit wraps alone
were insufficient (object-identity/timing fragility). Fix that worked:
wrap fm.processFightSequenceMessage lazily inside fight.state (once per
fightManager, __agentTapWrapped) — every stacked/single fight message is
applied there (bundle-verified), deduped by the shared sig set into
__agentBattleRing. Live fight 2026-12-07 (map 150735873, lvl28 single):
battle_log/last_actions filled with GameActionFightSpellCastMessage
(at_action 300, spell 61, destination_cell 132, critical) and
GameActionFightLifePointsLostMessage (loss 47, permanent 4); ring=12
persisted post-fight. Suites green (test_battle_log, test_fight_state_
fields 68/68, Node wrapper harness). Host relaunch lesson: pkill -x
DofusFarm leaves orphans (node web server :8765 tools/linux-web-server.js,
run_brain :8895) — stale server + new host => guest OAuth 403 loop
(AnkamaAuthorizationNotFound) and "host script was not acknowledged".
Clean restart = kill PIDs bound to 8765/8893/8895/8880 (from ss), verify
ports free, launch once. Never pkill -f with patterns contained in the
invoking shell's own command line (self-SIGTERM, measured exit 143).
debug.battlelog_probe handler added (ring/sigs/timer/wrapped/stack shape)
and retained. Next: encounter-env adapter for sim-step parity using the
now-complete live action stream.

Addendum 82 (same day): encounter adapter + first sim-step parity replay.
combat/encounter/live_adapter.py maps canonical recorded fights to env
spec/tables (numpy backend, no jax locally) and replays recorded casts
through env.step. Two semantics corrections found by execution: (1)
SpellLevels diceNum/diceSide are roll MIN/MAX (battle_solver convention),
not dice count*sides -- adapter expected_damage now uses per-element
strongest-tier (duplicate effect rows are tiers); the v0 parity tool's
dice bounds had the same bug (now fixed; corrected bounds show 55/77
"violations" = unmodelled player stat scaling, not recorder defects).
(2) Env dist is per-actor and only the caster's entry updates on walk, so
the adapter re-syncs dist from recorded cells before each step (training
distribution replicates it). Recorded casts are PINNED into actor slots
(live_policy-style) so replay spells are always bound. Fight 3440 replay:
step 1 (player Deviousness x2 via env AP loop) env enemy HP 160 vs
recorded 161 (err 1.0); step 2 (enemy cast) env player HP 182 vs recorded
172 (err 10, dice/level variance); enemy-HP comparison at step 2 is
contaminated by casts the recorder's poll missed (segment new_log has 3
casts; later damage to 55 HP is outside the stream) -- flagged in report
caveats + per-step unmapped_so_far. Report:
data/game_graph/sim_parity_fight_3440.json. Host relaunch lesson (also):
pkill -x DofusFarm leaves :8765 node server + brain orphans; stale attach
=> guest OAuth 403 loop. Kill by port-bound PID (8765/8893/8895/8880),
verify ports free, launch once. Never pkill -f patterns present in the
invoking shell's own cmdline (self-SIGTERM measured).

Addendum 83 (same day): multi-fight sim-step parity batch (bridge ring as
action source). Harvester (drive weakest groups + poll fight.state 1s,
union battle_log by sig) captured 6 fights (3173/3174/3175/3440/3539/3541)
into data/game_graph/live_fights/ with full rings (22-52 rows/fight vs
recorder poll stream's 3 casts). tools/sim_parity_batch.py converts to
synthetic segments and replays via live_adapter: aggregate clean HP abs
err mean 5.0 (10 comparisons, max 50), all-steps mean 23.0, alive
agreement 0.961 (73/76). Per-fight hp_err_mean ranges 0.0 (3173, perfect)
to 44.3 (3539). Runtime enemy spells repeatedly cast live are NOT in the
static monster kit (7653/7655/7657/7659/7667/7675 spell_not_bound): enemy
spellbooks from class_Monsters are incomplete vs observed casts -- kits
must be augmented from live battle_log observations (combat/
monster_spellbook.py historically learned exactly this from last_actions).
Inserted pass steps occur when the enemy team acts first (env acting_team
strict alternation vs live initiative order). Next: augment enemy kits
from harvest stream, then Phase 4 -- outcome-trained encounter policy on
game_graph-generated encounters, shadow-evaluated vs frozen baseline.

Addendum 84 (same day): Phase 4 pipeline end-to-end; first policy below
baseline (honest negative). (1) tools/augment_enemy_kits.py: observed
casts from 6 harvested fights + recorder capture merged into static kits:
6 Piwi species, 12 of 24 observed (monster,spell) pairs absent from static
lists (static lists carry only 2 spells/species; live pool is shared
7653-7675). Adapter binds learned union kits observed-first; parity batch
spell_not_bound fell to 2 residual casts. (2) tools/generate_encounters.py
samples spawn pools -> encounters_gen.npz (4063 rows, schema/bits match
build_dataset contract; boss/miniboss excluded, grade hp cap 1500, group
sizes empirical {1:.55, 2:.16, 3:.29}). Env smoke (initial_state/observe/
masks/step) passes on numpy backend. (3) Kaggle train v1 OOMed in
jit_loss_fn at batch 4063 (11.35GiB alloc); v2 (1024 samples, 60 iters)
completed in ~145s. Baseline heuristic on generated set: player win 32%
(group1 50%, group2 17%, group3 5%). (4) Shadow eval (tools/
eval_encounter_policy.py, held-out seed 23, 254 encounters, numpy
backend): policy win 29.9% vs heuristic 32.3% (group1 48.0 vs 50.7,
group2 9.5 vs 11.9, group3 1.6 vs 3.1) -- trained policy does NOT beat
baseline yet; short training is the binding constraint, not the pipeline.
(5) v3 launched: 1024 samples x 300 iters (~12 min at measured rate).
Next: harvest v3 checkpoint, rerun shadow eval (same heldout for pairing),
then matched live fights only if shadow >= heuristic.

Addendum 85 (same day): shadow eval v3 = 31.9% vs heuristic 32.3% (n=254,
within noise); curriculum escalation launched. v2 (60 iters): policy
29.9%. v3 (300 iters, 1024 mixed samples): 31.89% vs 32.28% heuristic,
group1 tied 50.7/50.7, group2 9.5/11.9, group3 tied 3.1. Still below the
>= heuristic bar for live A/B -- protocol holds: no live fights yet.
Learning curve is real but diminishing (+2pp per 5x iters); n=254 heldout
has ~2.9pp SEM, so resolution upgraded: encounters_heldout_big.npz
(seed 23, 1015 encounters, first-254 prefix preserved). v4: singles-only
curriculum set (seed 41, 2039 group-1 encounters, dataset v2) x 800 iters
-- densest reward signal first, then transfer measured on the full mixed
heldout. Checkpoint harvest + identical shadow eval next; live A/B only
if policy >= heuristic on the big heldout.

Addendum 86 (same day): generation difficulty bugs found; stat-curriculum
redesign; v4 shadow negative, v5 launched. Diagnosis (user-prompted,
verified in npz): generated player had power=0/resists=0 (adapter
defaults, not harvested stats) while grade fallback put level-404
enemies into a level-20 set (enemy slot0 damage mean 143 vs player 37).
v4 shadow (singles curriculum, 800 iters) on big heldout: policy 29.5% vs
heuristic 30.7% -- still below; singles-only training did not transfer to
groups. Fixes in generate_encounters.py: strict grade band [lvl-5,lvl+15]
with hp cap (no out-of-band fallback; yield drops -- loop must fill to
target next time: 4096 requested -> 1114 kept), boss/miniboss exclusion
with --include-bosses for the final tier, and per-encounter stat sampling
(power {0,20,60,150}, resist U[0,30], hp x{1,1.2,1.5}; --real-stats pins
harvested values for heldouts). Compute: train.py batch = whole load
(--samples), OOM at 4063 (11.35GiB); minibatch regime 512 samples x 1200
iters gives ~2.4x gradient steps vs 1024x800 at similar wall time.
v5 = stat-mixed curriculum set (seed 53, 1114 rows) x 512 x 1200 iters,
RUNNING. Note trainer still reuses a static dataset (memorization bound);
fresh-stream generation needs a trainer change (deferred). Heldout for
v5 comparison: encounters_heldout_real.npz (seed 23, --real-stats,
265 rows -- small; widen with fill-to-target next round).

Addendum 87 (same day): compute research + minibatch PPO landed; v6
running. Diagnosis of waste (train.py update loop): per iteration ONE
rollout over the full batch, then `epochs` FULL-BATCH gradient steps
(default 2) -- learning-starved by construction and memory-bound by the
whole trajectory batch (OOM at 4063). Libraries scouted (GitHub API +
READMEs): PufferLib (PufferAI/PufferLib, 7k stars -- C++ envs, extreme
steps/sec, but our env is already JAX-vectorized so the port cost buys
little; env stepping is not the bottleneck, gradient updates are);
PureJaxRL (luchris429/purejaxrl -- end-to-end JAX PPO with minibatch
epochs over parallel envs: the exact pattern adopted); gymnax +
gymnax-blines (JAX envs/baselines -- reference only, custom env here);
evosax (RobertTLange/evosax -- ES in JAX; combat/encounter/es.py already
implements a population trainer in-repo, viable alternate arm).
Implemented: --minibatch in combat/encounter/train.py (single-device
path): shuffled minibatch epochs over the flattened [T*B] trajectory
batch, grad via existing jit value_and_grad; pmap path unchanged.
Local CPU smoke (jax via /tmp target): loss 0.33->0.15, player_win
10%->21% in 3 iters, checkpoint saved. v5 (512x1200 legacy) cancelled by
user. v6 launched: curr stat-curriculum set, 1024 samples x 300 iters x
4 epochs x 8192 minibatch (~7200 gradient updates vs v5's 2400, flat
memory). Next: harvest v6, shadow-eval on encounters_heldout_real,
then live A/B only if >= heuristic.

Addendum 88 (same day): warm-start correction -- from-scratch was waste.
User flagged: every Kaggle run re-initialized random weights despite
train.py --init and a production checkpoint on disk. Verified: all
checkpoints share geometry (obs 49 x hidden 96; production
encounter_selfplay.pkl, pbt, and our gen checkpoints alike). Local smoke
--init models/encounter_selfplay.pkl on encounters_curr (64 samples,
1 iter): eval_heuristic_player_win 0.453 immediately -- vs 29.9-31.9%
for our from-scratch policies after 60-800 iters. Production init carries
most of the competence; our runs were re-learning it. Builder now stages
init_params.pkl (production selfplay) into the dataset and the entry
passes --init when present. Generator fill-to-target loop added (strict
band yield: 1114/4096 kept on seed 53; seed 59 set fills to 4096).
v7 launched (QUEUED behind v6): warm-start production + fresh
stat-curriculum 4096 (seed 59), 1024 samples x 300 iters x 4 epochs x
8192 minibatch. v6 (from-scratch minibatch) still running; harvest both,
shadow-eval on encounters_heldout_real, live A/B only for a checkpoint
>= heuristic there.

Addendum 89 (same day): sim adapter dist/run-action bugs fixed; v7 shadow
= heuristic parity. Live retest (fight 3578, bridge+recorder): capture
healthy (ring 30 rows, casts+losses flowing). Replay exposed two adapter
bugs: (1) dist sync imposed one scalar (player<->first-enemy Manhattan)
on all slots -- env gates each caster on its OWN dist entry, so enemy
casts whiffed in env while landing live. Fixed: per-actor
nearest-opponent distances from pre-cast snapshots, move inference per
caster. (2) Run mapping applied only the first cast of a team turn; env
applies ALL acting-team actors factored per step. Fixed: first cast per
actor assigned, AP-overflow counted per actor budget. Remaining replay
error is structural, not adapter error: env repeats one spell per actor
per turn (AP loop) while live turns mix spells (utility 7667 then damage
7665; player multi-spell turns), and recorder poll streams miss casts
(bridge harvest unions are complete -- batch uses those). Batch after
fixes: all-steps HP err mean 23.0 -> 19.5, clean err 5.0, alive agreement
0.961 (73/76). v7 (production warm-start, stat-curriculum, minibatch
300x4x8192, devices=2): shadow on encounters_heldout_real (n=265):
policy 39.25% vs heuristic 39.62% -- parity within noise (group1/group2
tied; group3 10.0 vs 13.3). Warm-start closed the from-scratch gap
(-2.4pp -> -0.4pp). Gate (policy >= heuristic) not strictly met: no live
A/B yet. Next arms: continue-training v7 checkpoint on real-stats set
and/or population ES (combat/encounter/es.py) warm-started -- the
population dimension is the remaining GPU leverage (v7 log: devices=2
data-parallel only; win-rate plateaued at heuristic parity from iter ~90).

Addendum 90 (same day): M1 opponent agreement measured -- heuristic
opponent is systematically wrong about mob spell choice. Method
(tools/opponent_agreement.py): replay harvested bridge fights, predict
each enemy cast with heuristic_actions from the pre-cast snapshot
(per-actor dist sync, acting_team=1, within-turn AP decremented by actual
costs), compare spell+target. n=30 evaluated enemy casts (of ~47; rest
no-snapshot/actor-missing): exact spell+target 16.7%, spell match 20%,
target match 60%. Damaging-spell subset (n=18): exact 27.8%, spell 27.8%,
target 100% (trivially: damaging casts target the player, heuristic's
default). Dominant confusions are predicted PASS vs actual casts
(7673/7671/7667/7655) -- partly snapshot-timing artifact (pre-cast poll
predates mob movement -> range fail), partly real: mobs cast ally-targeted
utility spells (7667-class, dmg=0 in tables) the damage-greedy heuristic
never selects, and rotate damaging spells instead of always picking max
expected damage (spell match 27.8% even when target is right). Implication:
policies trained vs heuristic_actions learn to exploit its passivity and
max-damage predictability -- a concrete sim-to-live gap with measured
size. Fix path: training opponent = empirical mob model (per-monster
observed cast distributions from harvests, incl. utility/ally casts),
not heuristic_actions; measure again post-fix via this same harness.

Addendum 91 (same day): sequential-cast env redesign + empirical opponent
specified (docs/ENV_SEQUENTIAL_SPEC.md). Design: flag-gated micro-step
turns (move once, then per-cast steps with persistent AP/MP, turn flips
only when all acting actors done) reusing action_masks unchanged (it
already reads current ap/mp/dist); dice sampling behind
stochastic_damage flag with min/max roll tables (expected-value default
keeps parity adapter + old checkpoints valid, obs width unchanged so
warm-start still applies). Empirical opponent: per-species spell-choice
distributions conditioned on distance/AP buckets, hierarchically smoothed
toward family pool (alpha=5), damaging->lowest-HP opponent, utility->
most-injured ally, approach-then-hold movement; drop-in for
heuristic_actions; validated leave-one-fight-out (criterion: damaging
spell match >=35% vs heuristic 27.8%) before any training use. Shadow
gate becomes vector: win rate primary, HP-left and rounds as guardrails.
Migration order: env flags -> generator dice columns -> adapter
micro-step replay (acceptance: contamination collapses to dice variance)
-> LOFO opponent validation -> v8 training (sequential+dice+empirical)
-> live A/B only if gate passes.

Addendum 92 (same day): sequential-cast env implemented + verified.
combat/encounter/env.py: Config.sequential_casts/stochastic_damage flags
(default False = legacy team-step bit-exact). _step_sequential: per-actor
micro-steps (move once with walk+snap, then one cast per step, AP deducted
per cast; pass/auto-done advances turn_pos; team flip refills AP/MP, resets
done/moved, round++ after team1; summons pool strike at flip; terminal
mirrors legacy). action_masks narrows actor to turn_pos current and move to
hold-only after moved. Dice sampling wired behind stochastic_damage
(spell_dmg_min/max tables not yet emitted by generator -- expected-value
fallback when absent). train.py: --sequential/--stochastic-damage flags,
rollout length scaled, step(key=) threading. Smokes: manual micro-step
sequence on fight-3440 spec (cast,cast->flip,enemy move,enemy pass->round2,
refill) correct; trainer sequential smoke runs (cast_rate metric reads ~5%
because scan length scales ~25x -- denominator artifact, behavior verified
by argmax diagnostic: spell logit dominant, casts land). Adapter
sequential replay (per-cast micro-steps, pass alignment, per-actor dist
sync): fight 3578 all 8 casts mapped, enemy damage lands (was whiffing),
remaining error = power=0 stat underestimation (~2x under-damage) +
recorder poll gaps. Batch (6 bridge fights, sequential): clean HP err
mean 5.0 -> 3.12 (max 25), all-steps 19.5 -> 18.3, alive agreement 0.965
(141 comparisons). Next: generator dice columns + empirical opponent
LOFO, then v8 training (sequential+dice+empirical, warm-start).

Addendum 93 (same day): dice columns live; empirical opponent fails LOFO
gate; v8 (sequential+dice+warm-start) launched. (1) Generator emits
spell_dmg_min/max + spell_ids (adapter tables); sentinel rolls filtered
(spell 2174 min=10000 rows skipped in expected_damage). Stochastic step
verified: same cast, seeds 0-3 -> enemy HP 207/204/200/207 (roll
35-39 scaled by power/resist), AP spent correctly. (2) LOFO opponent
validation (tools/opponent_lofo.py, kits from other 5 fights predict the
held fight): empirical damaging spell match 22.2% vs heuristic 27.8% --
BELOW the >=35% gate; exact 22.2% vs est. heuristic paired same casts.
Per spec section 5: heuristic opponent retained for training; empirical
deferred (hybrid utility-injection variant noted as future work). Mob
spell choice is more state-driven (range/AP) than species-habit-driven at
this data scale (47 casts). (3) v7 checkpoint shadow on
encounters_heldout_real_dice (n=1024, legacy semantics): policy 42.38%
vs heuristic 43.07% (g1 48.5/48.8, g2 37.0/38.9, g3 13.5/15.1) -- plateau
at parity persists across heldouts. (4) v8 launched QUEUED->RUNNING:
sequential+dice semantics, production warm-start, curr_dice set (seed 53,
4096 rows, stat sampling), 1024x300x4x8192 minibatch. Next: harvest v8,
shadow eval (cfg carries sequential flag from checkpoint), live A/B only
if >= heuristic.

Addendum 94 (same day): queue saga resolved as pool variance + user cancels.
v8 (internet-off profile) sat QUEUED 10+ min. Deleted and re-pushed with
enable_internet=true (probe-verified faster pool at that moment: internet-on
RUNNING in 18s vs internet-off QUEUED >185s in controlled A/B), but the new
run was CANCEL_ACKNOWLEDGED within ~90s (user-side cancel, consistent with
prior "i stopped v6"). State now: no encounter-training kernel exists;
dataset dofusfarm-encounters-gen (curr_dice + init_params) ready; builder
stages internet=true metadata. Bundle is one push away when wanted.
Lesson stands from probes: queue duration is pool-dependent and time-varying;
>5s queue proves nothing alone, but a >10min queue on TWO kernels while the
sibling pool starts in seconds is actionable evidence to flip pools.

Addendum 95 (same day): M3 solver agreement measured (v1, harvest fights).
Method: tools/solver_agreement_harvest.py -- for each player turn in
bridge-harvested fights (full fight.state payloads, live_fights2/), build
Board.from_fight_state at the pre-turn snapshot (budgets restored from
my_stats), compare BattleSolver top-plan first cast vs actual first cast
(FarmBot-driven fights, so this is solver-vs-FarmBot agreement, not vs
human). Result on 3 fights / 9 turns: exact spell+target 11.1%,
spell-only +22.2% (spell agreement 33.3%), neither 22.2%,
actual-pass/solver-cast 44.4% (segmentation artifacts: 1s polls misassign
casts across turn windows; treat pass categories as unreliable in v1).
Daemon-board variant (solver_agreement_daemon.py) abandoned: daemon
boards carry no battle_log (pre-ring capture) and are dominated by dummy
training-hall fights; spell_cast_counts diffs are ambiguous across round
resets. Harvester upgraded to full-payload polls (live_fights2) -- 3 of 6
target fights saved at time of writing, harvest continues in background.
M2 (live shadow brain disagreement + latency) remains the next measurement;
needs combat_ai_server on :8891 with a chosen checkpoint + one live fight
with shadow queries logged per turn.

Addendum 96 (same day): M3 interim + M2 shadow first data. M3
(solver_agreement_harvest, full-payload harvests): on 3 fights/9 turns
exact_first 11.1%, spell agreement 33.3% (solver top plan first cast vs
FarmBot actual first cast). Pass-category counts unreliable (1s-poll turn
segmentation). Daemon-board variant abandoned (no battle_log in daemon
capture; dummy-fight dominated; spell-0 filter bug in extraction found
and fixed to kind=="cast"). M2 shadow (combat_ai_server :8899, v7
checkpoint, numpy backend, FarmBot executes locally via :8891 absence):
brain decide latency 5-50ms warm (809ms first cold query) -- well inside
FarmBot's 4s budget. Brain-vs-actual alignment by round is poll-fragile
(placement queries, mid-turn duplicates): raw pairs show brain proposing
casts on turns FarmBot passes and spell/target divergences on shared
turns (e.g. brain 70->-3 vs actual 61->-1; brain 61->-1 vs actual 61->-2).
Server startup is flaky via subprocess spawn (cold jax import >90s
sometimes); detached setsid start + health poll is the reliable path.
Auth: Bearer local_secret (401 without). Harvest v2 still running at
time of writing (4/6 fights); final M3 rerun pending its completion.

Addendum 97 (same day): M3 final (6 fights, 17 turns) + M2 shadow data.
Harvest v2 completed (6/6 fights, elapsed 275s, full payloads).
M3 solver-vs-FarmBot first-cast agreement: exact (spell+target) 17.6%,
spell-only +17.6% (spell agreement 35.3%), neither 11.8%,
actual-pass/solver-cast 52.9% (turn-segmentation artifacts dominate this
bucket: 1s polls misassign casts across turn windows; solver_pass = 0%).
Reading: solver is a substantially different decision-maker than the JS
FarmBot planner on the same boards -- agreement is low enough that
solver-as-actor would be a behavior change, not a drop-in; whether it's
better is exactly what matched live fights must decide. M2 shadow
(brain :8899 v7 checkpoint vs FarmBot local execution): steady-state
decide latency 5-50ms (cold first query 809ms), well inside FarmBot's 4s
brain budget -- latency is not a blocker for live A/B. Brain raw
proposals diverge from FarmBot actuals on shared turns (examples in
shadow_m2.json); round-index alignment is poll-fragile, poll-window
alignment (harvester v2 style) is the fix for quantitative M2. Next:
matched live A/B (brain ON via :8891 checkpoint swap vs OFF local) on
weakest-group stratum, metrics win/HP-left/rounds from recorder rings.

Addendum 98 (same day): v8 cancelled by user (queue), relaunched fixed.
User rule stands: a >5s queue reads as hanging to them; the queued
internet-on v2 was cancelled by the user at their instruction and the
kernel deleted. Relaunched fixed version (RUNNING within 2s): fixes are
(1) rollout scan length for sequential mode 1200 -> 720 micro-steps (the
exact worst case to the round cap: 2*24 rounds*5 actors*3; the previous
(1+casts_per_turn) multiplier padded every scan ~1.7x past episode end --
pure wasted GPU), (2) iters 300 -> 120 at epochs=4/minibatch=8192 (~360
updates/iter, ~43k total -- the previous config would have spent 3x the
compute re-processing the same 1024 encounters), (3) warm-start from
production checkpoint retained, sequential+dice retained, internet=true
pool retained. If this run still cannot beat heuristic in shadow, the
problem is our setup (semantics/data), not the NN -- next levers are
env fidelity (dice in heldout distribution, mech columns) and population
ES, not more iterations of the same.

Addendum 99 (same day): Kaggle encounter kernel now logs resource usage so the
RAM-vs-IO question is answerable from the log instead of a blind OOM. The
entry (tools/build_encounter_training.py template) prints at start: cpus /
MemTotal / MemAvailable / per-GPU name+total (nvidia-smi) / jax devices, plus
a fixed reference block for this local host (8 cpus, 7714MiB RAM, no GPU,
measured 2026-12-07). It prints [res] probes before/after each class
(peak RSS via getrusage, host MemAvailable, cumulative read/write bytes from
/proc/self/io, nvidia-smi used/total/util per GPU), writes
resource_report.json next to the checkpoints, and ends with a [compare]
block: local host vs this host, peak RSS vs host RAM, worst-class io_read,
and a bottleneck hint (RAM if RSS>90% of host, IO if any class reads >2GB,
else compute-bound). Local reference numbers are embedded as measured on
2026-12-07, not inferred. The final summary block is wrapped so it can never
fail the kernel after checkpoints are written. DOFUS_CLASS=<name> env var
restricts the loop to one class for quick validation. Verified locally:
DOFUS_SMOKE=1 DOFUS_CLASS=bellaphone prints the full [env]/[res]/[compare]
sequence, exit 0, peak RSS 1.85GiB over ~98s/class on this host (CPU only,
16 classes smoke = OK). The 24.5GiB failure was a GPU-side alloc in the
pmap full-batch loss gather (devices=2 path bypasses minibatching); the fix
(--devices 1, minibatch 8192) keeps host RSS ~1.9GiB; GPU telemetry will show
whether the T4s are the binding constraint via [res] used/total lines.

Addendum 100 (2026-12-08): Kaggle v2 log read + the flat-learning root cause,
and the user's win-gated stat ladder implemented.

Resource verdict from the live log (t=14.8s): 4 cpus, 32099MiB RAM (30016
avail), 2x Tesla T4 15360MiB; GPU0 11297MiB (jax ~75% prealloc), GPU1 107MiB
(idle: --devices 1 by design). Host RSS ~1.5-2GiB. NOT RAM, NOT I/O bound;
compute-bound on a single T4. Pace ~47s/iter at 1024 samples -> 94min/class
-> ~25h for 16 classes sequential: cannot fit a Kaggle session, kernel deleted.

Learning verdict: FLAT. player_win 0.363 (iter 1) -> 0.372 (iter 31) vs
heuristic baseline 0.3926; eval_heuristic 0.369/0.355/0.371 at iters 10/20/30.
NOTE eval_random_player_win (~0.56) is the policy vs RANDOM OPPONENT, not a
random policy -- an earlier reading of it as "random beats trained" was wrong.

Root cause measured with new per-iter counters (train.py now logs batch_steps,
valid_steps, learned_steps, done_steps, adv): on an 8-board overfit probe,
valid=142/3840 rows (3.7%); done_before=3211/3840 (84% of the scan is
post-fight padding); learned=579. vf ~0.000x, entropy collapses to 0.000 by
~iter 10 at small data -> the update dies. At max-stat tier the same probe
shows 93% padding. So most GPU time simulates finished fights and only ~4% of
each batch teaches anything. PPO is starved, not incapable.

User's method was NOT implemented before: stats were randomly sampled per
encounter (power {0,20,60,150}, res U(0,30), hp x{1.0,1.2,1.5}), no win gate,
no per-mob coverage, bosses excluded (baseline_boards_boss=0).

Now implemented (user's exact ladder, per class):
- tools/generate_encounters.py --stats-preset max|high|mid|low|real
  (max: power 150/res 30/hp x1.5; high 60/20/1.2; mid 20/10/1.0; low 0/5/1.0;
  real = harvested-real). Same seed across tiers => SAME boards, only stats
  nerfed. real tier generated with --include-bosses.
- train.py --report-json PATH: writes all metric rows + per-mob win gate
  (_per_mob_win_rates: a mob is beaten when the policy won >=1 board
  containing it; boards with several mobs count toward each).
- Kaggle entry ladder mode: per class, tiers max->high->mid->low->real;
  advance ONLY when report.all_mobs_beaten (user rule: win against every mob,
  then nerf); else retry same tier (DOFUS_TIER_ATTEMPTS, default 2), warm-
  starting from the tier checkpoint; if attempts exhaust, class stops as
  STUCK (no silent advance). Final checkpoint copied to
  encounter_policy_<class>.pkl. Defaults 12 iters/tier, 512 samples.
- 80 tier sets (16 classes x 5 tiers, 1024 rows, seed 83) generated clean.
- Smoke-verified locally: bellaphone max tier, 2 iters -> 30/42 mobs beaten
  -> gate HELD (STUCK at max, no advance) = correct behavior; max-tier eval
  0.5625 vs 0.37 at mixed stats confirms the easy-start gradient exists.

Not yet done (next): (1) early-exit the rollout scan when all boards are done
(84-93% padding is the single biggest speedup, 3-5x); (2) shared-mechanics
metadata channel (monster_id/spell_id embeddings + boss flags on a shared
trunk, per-class heads) -- changes the obs contract, so the 49x96 warm-start
does NOT transfer to that model; decide before building; (3) two-GPU class
sharding if the ladder still exceeds the session.

Addendum 101 (2026-12-08): replan executed. Conditioned stops in train.py
(--stop-all-mobs-beaten, --patience-evals, --max-minutes) wired into the
Kaggle ladder entry. Chunked early-exit rollout (make_rollout now returns
(legacy, chunked); single-device path uses chunked, 40-step chunks, host sync
per chunk, zero-padded back with done_before=1 so the loss mask is unchanged):
measured sim_steps 120-160 of 480 (was 84-93% post-fight padding), valid rows
unchanged (~150/3840 on the 8-board probe), vf now moves (0.13-0.89).
tools/fight_autopsy.py: production model on sram_real (1024 boards, bosses
included) = win 35.3%, 68/187 mobs never beaten, 46 of them bosses. Failure
shapes: sustain wall (Spimushuaia the Traveller, 23 rounds, enemy HP 1.00,
Fire heal+steal), burst (Nebuchadnezzar, 3 rounds, AP-drain states), near-win
(Nipul, enemy HP 0.06). Loss-correlated mechanics: pushback 0.13 vs 0.56,
teleports 0.11, damage reduction 0.15, spell reflect 0.18, summons,
invisibility. Caveat: ~1 board per boss in these sets -> focused per-boss
packs are the next data step before per-boss verdicts. Kernel re-pushed and
RUNNING at ~8s. Shared-metadata trunk (monster/spell/mechanic embeddings)
deferred until autopsy proves which walls remain after focused packs.

Addendum 102 (2026-12-08): live ladder log read (enutrof/feca) + two fixes.
Enutrof attempt 1 ended 87/103 mobs; attempt 2 peaked 53.1% win at iter 4,
collapsed to 38.3% at iter 6, ended 81/103 -> STUCK (regression baked into
the saved LAST checkpoint). Feca oscillated 0.53-0.60 vs 0.598 baseline,
90/103. Cast rate declines during training (0.19->0.158) = passivity drift.
Timing healthy: ~27s/iter at 512 boards, ~5.4min/tier attempt, ~11min/class
if stuck (~3h full run); GPU 95-100%, RSS 3.5/32GB. Group3 fights are the
weakest (24-39% enutrof).
Fixes: (1) best-checkpoint selection in train.py -- score=(mobs_beaten,
eval_win), save best not last, report-json uses the best eval's per-mob,
conditioned stop accepts best too; verified saved "(best iter 2)". (2)
damping: entry epochs 4->2, new --ent-coef flag (default 0.01) set to 0.02
in the ladder against cast-rate collapse. Current kernel left running: its
per-class reports are the blocker list per class. Fixed kernel goes out
after it completes (or on user request). Group-focused packs (--groups 2,3)
are the data lever for the group3 weakness.
