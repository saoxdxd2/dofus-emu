# Goal (verbatim request)
Apply OOP rules to this project (chaotic / non-OOP) and remove trash code without mercy.

Start SHA: 9b67aab398a61d836dcdf138bb27b0851c27c61b
Dirty worktree: yes (only .agents/scratchpad.md pre-existing) — do not revert.

## Build baseline (green)
- dotnet build net10.0 Release: 0 errors, 25 pre-existing warnings (SYSLIB0014 WebRequest obsolete, CA1416, CS0162 unreachable in MainForm)
- py_compile: n/a (root tools are not pytest-collected; dofus-network is)
- node smoke: fails on missing libsimdjson.so.37 (env, not code)

## Scout findings (accepted as fact)

### C# desktop (god classes / dups / trash)
- FarmEngine.cs 217KB — god class: business + networking + IO + process mgmt
- MainForm.cs 159KB — UI + business entangled, 381 commented lines, CS0162 unreachable x2
- WebView2ClientForm.cs 160KB — UI + WebView2 + CDN repair, 318 commented lines
- AiPanel.cs 130KB — 433 commented lines
- 3 IClientBackend impls (WebView2Backend.cs, Linux/LinuxWebViewBackend.cs, EmulatorBackend.cs) — near-identical surface
- IClientBackend.cs holds ClientLaunchOptions + ClientInstanceState (shared contract, hot file)
- Exact duplicate: client/www/build/script.js.bak = script.js (5.5MB)
- Commented blocks: AiPanel 433, MainForm 381, WebView2ClientForm 318, proxysupervisor 223, clientbundle 188, OAuthLoginForm 152, LinuxClientWindow 113, FarmEngine 89, BootState 89, WebView2Backend 81, agentbridge 78, program 72, prioritygovernor 67, LinuxProgram 62, PlatformPaths 61, netsettings 59, InstallerEngine 58
- #if conditionals heavy: MainForm 43, uithread 27, prioritygovernor 20, uidispatcher 19
- Build artifacts in tree: desktop/obj/, desktop/bin/, tests/LinuxHostTests/bin/ (~25MB DLLs)
- Linked outside file: ..\builder\Program.JsonQuoteUtil.cs linked as JsonText.cs
- Obsolete wrapper: netsettings.cs BrainPort [Obsolete]

### Python/Node (god scripts / dups / trash)
- kaggle/map_attention/ttt_head.py + ttt_variants.py = byte-identical copies of dofus-network/agent/ versions (dead mirror)
- dofus-network/run_autopilot.py vs tools/run_autopilot.py — redundant entry points
- 16 build_* scripts under dofus-network/tools/ + 4 under root tools/ — overlapping, no single owner
- dofus-network/colab/ notebooks — not imported
- dofus-network/data/cache/ — 43MB scraped JSON/npz detritus
- root tools/test_*.py (9 files) — orphaned, not under pytest testpaths=dofus-network
- 47 tools/test_*.js — unrun by npm (test script = js-error-finder.js)
- recon/ 341M, asset_cache/ 125M, .venv 219M, trajectories/ 64M — candidate trash dirs

## Waves
- Wave 0 (DONE): extract ClientLaunchOptions + ClientInstanceState from IClientBackend.cs into new shared file; add Compile Include to csproj; dotnet build green; merged 59a2dcf into main; worktree removed.
- Wave 1 (parallel, disjoint write-sets):
  - w1-backend-unify: WebView2Backend.cs + Linux/LinuxWebViewBackend.cs → common abstract BackendBase : IClientBackend + platform subclasses
  - w2-farmengine-split: FarmEngine.cs → domain classes (accounts, proxies, processes, etc.)
  - w3-mainform-split: MainForm.cs → UI + business separated; remove 381 commented lines
  - w4-webview2clientform-split: WebView2ClientForm.cs → UI + CDN repair separated; remove 318 commented lines
  - w5-trash-scriptjsbak: delete client/www/build/script.js.bak
- Wave 2: platform seam consolidation (#if WINDOWS/LINUX in Platform.cs, uithread.cs, prioritygovernor.cs, uidispatcher.cs)
- Wave 3: Python trash (kaggle ttt dups, colab, data/cache, redundant entry points)
- Wave 4: Node trash + test project conversion

## Open items
- dispatch wave 1 workers in parallel
- integrate wave 1; dotnet build + dotnet test green
- waves 2-4
### w11 model retest verdicts (ses_da4154db4ffeeMit3ydlUDZAi3)
LEGACY-IDENTICAL: yes (load+play; selfplay heldout254 policy 73W/169L/12D 28.74% vs heur 82W 32.28%;
jax=numpy winners 254/254; no historical winner-by-winner record exists, gating is structural evidence).
MECH-ON playable by shipped models: NO — all 17 checkpoints enc1=49/glob=9 (legacy width);
mech observe 69/9 (+20 = 5 cols x 4 spells), mech+summon 81/13, mech+rules 87/13. State/TB/TE physics-only no widening.
kout4 mech-width (69/9) checkpoints play mech-on: sadida 65W=heur 65W (tie), sram 57W vs 65W (-6.25pp). No edge.
GENERATOR GAP: generate_encounters.py rows ~L168-171 never registers TB/TE/state/summon → packs lack keys.
→ w12-generator-columns dispatched off e677efd. Warm-start/retrain required before shipped models use mech-on.

### User directive: remove legacies, ready next training round (max→reduce curriculum, all bosses/mobs/classes)
Plan: (1) legacy audit scout (DELETE-SAFE / DELETE-AFTER-RETRAIN / KEEP with loaders),
(2) w12 generator columns (running), (3) training-readiness: warm-start 49→69 exists
(train.py:216 _pad_init_observation — boss-rules widening; verify mech widening),
(4) retrain curriculum max→high→mid→low on TPU (pmap, fixed shapes) with GPU verify runs.
Production 49-wide checkpoints NOT deleted until mech-width replacements pass paired eval.
TPU vs GPU: train.py pmap over jax.local_devices is device-agnostic (train.py:8-9,575-595);
kaggle/tpu_selfplay kernel exists. TPU = throughput for fixed-shape rollouts; GPU = float32-parity-safe debug.

### Legacy audit (ses_da409bdaaffeyBDyY78KlKDfxC) — key verdicts
DELETE-SAFE-NOW: wsp_*.pkl, pbt, duel_value_v4, vetoed specialists x7, command_encoder/, cause_head.*,
verifier_head.*, veto_shadow/, weight_edits/, foresight_live_v1/, consult_gate.dedicated.json,
tool_policy variants (not onnx/json), models/combat_grid/, 7 legacy game_graph packs, tpu_selfplay dataset.
DELETE-AFTER-RETRAIN: encounter_selfplay.pkl + served specialists x9 (49/9), init_params copies,
encounters_gen/heldout, mech_tables=False default paths, team-step env branch, legacy full-batch fork, touch_source.
CRITICAL: warm-start padder SEMANTICS-NO — appends at end, observe interleaves mech per-spell (offset 13+s*14+9)
and boss block at 13 → scrambled init. Curriculum EXISTS entry/PARTIAL gen; packs complete 16x{max,high,mid,low,real,boss}
in kaggle dataset + v4_dataset. Ladder build_encounter_training.py:236ff chains tiers gated on all_mobs_beaten.
Devices: kernels all GPU T4; tpu_selfplay stale (no kernel). train pmap device-agnostic; float32 everywhere, bf16=0.
→ w13-padder-scatter (train.py) + w14-delete-safe-legacy dispatched parallel off e677efd.

### w14 delete-safe done @ 1ee0bde (11 tracked files, 13.45MB)
Deviation: most models/* are gitignored (.gitignore:149 except 5 tool_policy files) — branch deleted only
tracked: tool_policy_hidden.onnx, tool_policy_sae.json, tool_policy_probe.json, 7 game_graph packs,
kaggle/tpu_selfplay (whole dir, dataset-only verified).
Integrator TODO on root disk (ignored legacy, rm after list-check): encounter_wsp_*.pkl x3, encounter_pbt.pkl,
duel_value_v4_0.pkl, vetoed specialists x7, models/command_encoder/ (NOT command_encoder30), cause_head.*,
verifier_head.*, veto_shadow/, weight_edits/, foresight_live_v1/ (NOT foresight_v1/), consult_gate.dedicated.json,
tool_policy_31/new/manifest/provenance/report variants, empty models/combat_grid/.
Known breakage accepted: test_policy_replay x2 + test_planner_steering x1 (sidecar tests), test_class_routing
sram fixture (expects served sram), dangling CLI defaults duel_benchmark/head_to_head/pbt/duel/plan_benchmark.
Fixture-update wave owed. w14 integrate queued AFTER w10 integrate lands (main sequencing).

### w12 done @ 485373e; reviewer + w15 dispatched
Generator+build_dataset register TB/TE/state/summon; legacy key-identical (28). Nonzero: sram TB6/state128/summon6,
sadida TB6/state66/summon6, xelor TB35/state_remove64, boss-pack sram TE7 (Klime 3490) state257 summon54.
build_dataset TB/TE/state values still 0 — producers missing (columns_from_record, touch.slot duration≠0 drop).
→ w15-touch-row-keys off 485373e: wire producers mirroring live semantics. w12 reviewer parallel.

### w13 padder scatter done @ 36752c2, reviewer ses_da3fec937ffelm5s6Mg5Y1RPUM
Offsets derived from observe: boss 13-30, spell stride 9+5mech+3summon, prefix 31 w/ rules else 13;
glob pool(9-12) before rules. Layouts (S=4): 49/9, 69/9, 67/13, 61/13, 87/13, 79/17, 81/13, 99/17.
Ambiguous 85/13 @6spells refused without explicit source_layout. Identity tests float64 per layout.
Suite 165p new set; test_class_routing failures = fresh-worktree missing ignored pkls (unrelated).
Pending integrates: w10 (running long), then w12, w13, w14, w15 in stack order.

### w13 PASS (ses_da3fec937ffelm5s6Mg5Y1RPUM)
Offsets independently verified vs env.observe; identity tests honest (embed from observe offsets);
refusals correct incl boss-drop; call-site gates identical to observe. Integrate queued after w12.
Pending integrates in order: w12 (running), w13, w14 (+root disk ignored-file rm), w15.
