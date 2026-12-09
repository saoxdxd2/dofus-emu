# Goal (verbatim request)
Apply OOP rules to this project (chaotic / non-OOP) and remove trash code without mercy.

Start SHA: 9b67aab398a61d836dcdf138bb27b0851c27c61b
Current HEAD: 8af8c6067b23ecdb8cd43c244f385188bad78a03 (main)

## Completed (merged to main, build green: 0 errors net10.0 + net10.0-windows)
- w0: SharedTypes.cs — ClientLaunchOptions + ClientInstanceState extracted from IClientBackend.cs
- w1: BackendBase.cs — WebView2Backend + LinuxWebViewBackend unified behind abstract BackendBase
- w2-step1: AccountPool.cs — account pool extracted from FarmEngine.cs (3310→3272 lines)
- w2-step2: ProcessManager.cs — process lifecycle extracted from FarmEngine.cs (3272→3080 lines)
- w4: CdnRepairService.cs — WebView2ClientForm split (2981→2255 lines, 318 commented lines removed)
- w5: client/www/build/script.js.bak deleted (5.5MB exact duplicate of script.js)
- py-trash: kaggle ttt dups, colab/, data/cache/, 9 orphaned tools/test_*.py (~42MB freed)
- node-trash: server/test/, server/tls/, decoded/ (~6.9MB freed); proxy_cache/ didn't exist

## Remaining (blocked — workers fail with output truncation on complex C# extractions)
- w2-step3: ProxyManager.cs — proxy/relay logic from FarmEngine.cs (nested RelaySpec, UpstreamChoice, InProcessProxyServer, ~lines 545-1340)
- w2-step4: ClientLauncher.cs + InProcessProxyServer.cs — remaining FarmEngine extractions
- w3: MainForm.cs split — 4950 lines → thin view + presenters, remove 381 commented lines

## Build verification
- dotnet build net10.0 Release: 0 errors (25 pre-existing warnings)
- dotnet build net10.0-windows Release: 0 errors (1911 pre-existing warnings)

## Open items
- w2-step3 ProxyManager extraction (workers truncate; needs manual shell edits)
- w2-step4 ClientLauncher + InProcessProxyServer extraction
- w3 MainForm split
- Full build + suite green on base after all waves
- reviewer over diff range returns VERDICT: PASS
- Scratchpad zero open items
### Mob fidelity audit (ses_da397d866ffexoECrWUTaSx7XX)
Grades: 2592sp/14203g verbatim resists both paths; HP touch verbatim, generated trash HP≤1500 cap brutal (@200: 80/1291 pass).
AP/MP: A clips 3-12/1-6 (3554 grades affected); B `or 6/or 3` rewrites zeros, -1/20/100 verbatim.
Kits: trunc4 drops 874 instances (boss 157); A first-level-only; B grade-matched pick_level; 22 boss/mini condition spells still dropped @grade1.
Dropped fields: paDodge 4862g, pmDodge 5515g, wisdom 10179g, agility 10999g, tackleBlock 2375g, pushDmgReduction 1115g — none reach env spec.
Boss: 248 boss/1338g, 280 mini; 3 rules zeroed (4411 Katamashii, 3647 Ul'Khan, 780 Skeunk); boss grades>6 = 2 tiers, NO phase/wave fields.
INITIATIVE SOLVED for monsters: init = 4*agility EXACT (RMSE0, 11 combos lf2). Player init107=str107 (n=1, formula unconfirmed).
Ours: A level+rng, B 100-idx + first_team≡0. Fix wave: monster init=4*agi from grade; player init from stats when available.
Groups: spawn_pools 319 subareas real; A invented size weights; B empirical from lf1 6 fights only.

### Server-code hunt REFUTED (ses_da393b037ffeHkdqEhQSUlhi0C)
No Ankama server/fight-AI code in repo or official web (GitHub org = 17 infra repos, zero Dofus).
server/ is ours (loopback stub, fights:[]). scriptId = animation GFX only. Protocol has no decision fields.
Closest evidence: client preview semantics + captures. Fan emulators guess (Arakne AI = Math.random).
ALREADY in repo: opponent_empirical.py learned from harvested casts (heuristic spell agreement only 20%).
→ training opponent upgrade path = empirical monster policy fit (behavior scout running), not heuristic.

### w18 re-review PASS (ses_da3980b4effe3h2hbWO5aLT5Je)
Crit-exec selection matches client ternary exactly incl flag-drop on fallback; witnesses arithmetic exact;
crit skipped total 10 recount exact; death-fix ecb3153 intact. Minor: SCC comment tier basis unstated (521 normal-graph).
Stack ready to integrate after w15: w17(43d4d52)→w18(ecb3153+3028c36+dc954e5).

### Monster behavior scout (ses_da393b02affeJoVu0VGGykuZFg) — Piwi-degenerate captures
Reliable subset: 29 monster casts (18 dmg/11 buff), all 1-3 Piwis solo player, 2-spell kits.
Target selection UNTESTABLE for monsters (n=0 multi-enemy). Buffs: 38% casts (self27%/nearest-ally73%);
heuristic prices buffs 0 + mis-sided (Feathering ally=False live_adapter:257) → buff subset agreement 0%.
Movement matches heuristic (approach/hold, no retreat). Pass-with-legal-damage 2/23.
Multi-element pricing: Pink/Purple Pecking priced 9 vs true 18 (max-element only).
Opponent upgrade spec: buff value after damage/infeasible, sum elements, keep hold-in-band, no target-rule invention.
→ w27-multielement-pricing dispatched off w23@887fce5. Buff-valuation heuristic wave after.

### w24 PASS (ses_da38df610ffek8zmuQ755N13Ve); w14 retry#3 dispatched
CVaR loss fix verified: units/scale/temperature correct, metric byte-untouched, mean guard retained.
Minor: tail/mean temperature comparability comment overclaims (tail gradient stronger); own-return proxy biases CVaR to mean (acknowledged in docstring).
Retry: merge w24 into wave-w14 staging (duel_value both-change care) + main, suite in staging worktree, FF.

### w25 PASS (ses_da38adf49ffeLnY6OG7lJHFhAT)
Interval timing exact vs client; 63 first-cast deviation accepted (initial>0 branch permits one cast; recast-lock intent);
max(global,interval) indistinguishable on caster (both>0 only 26 levels); official join verified 0 rank mismatches/960 rows.
Integrate queue: w14-retry → w15 → w17/w18 → w20/w23 → w21 → w22/w25 → w26 → w27 → w28/w29.

### w14 stack INTEGRATED → main 498047d (retry#3)
Merges: w24 a0b4edc + main 498047d into wave-w14, FF. Suite 855 passed/11 skipped/1 allowed float32.
Keeper hashes 16/16 OK throughout. Cleanup: w14/w16/w19/w24 branches+worktrees deleted.
Disk removals (38 ignored legacy entries) remain done. Next integrates: w15 (dispatched) → w17/w18 → w20/w23 → w21 → w22/w25 → w26 → w27 → w28/w29.

### PYTEST BUDGET RULE (user: stop spamming pytest, OOM)
- Workers: ONE targeted invocation of directly-affected test file(s) only. No full suites, no chunked loops, no reruns, no xdist.
- Integrator: ONE chunked per-file pass total; resume-from-next-file on restart/OOM; max 1 single-file rerun if ambiguous.
- Reviewers: targeted files only, no full-suite reruns.
- All running sessions (w26,w27,w28,w29,integrate-w15) notified 2026-12-09.

### w26 re-review PASS (ses_da3732d52ffeaW6SSjLdmO626F)
spell_shield registered both loops, key name exact, zero-default safe, stub-traced test honest.
Double-register harmless. Stack w23→w20→w26 ready for integrate sequence.

### w27 PASS (ses_da372ec53ffeav4WX1wOsRIzJG)
Aggregation correct in env-EV terms (per-element floor-then-sum matches client order; client inner floor/flat-p_e omitted as scalar precedent).
Tick lock-in at arm = pre-existing scalar contract. Boss flat proportional = invented but contract-preserving (mono exact).
Crit bonus per element CORRECT (client loops per entry). Owed: build_dataset elem registration → w30 dispatched off w27@1d4a898.
CRITICAL CHECK in w30: env per-row fallback when damage_elem present-but-zero for mono rows.

### w29 PASS (ses_da371c3f6ffebxnWC0WNmdgitf)
Agility join exact (14203 grades 0 mismatches), lazy+cached, silent {} -> 4xlevel fallback.
Non-blocking: plan_value player power still invented 10+level (not my_stats 20) — live-binding follow-up;
boss path ignores --real-stats flag (resist10 asymmetry pre-existing); adapter first_team=0 (replay aligns via pass insertion).
Integrate queue: w14retry(done) → w15(running) → w17/w18 → w20/w23 → w26 → w21 → w22/w25 → w27/w30 → w28 → w29.

### w15 INTEGRATED → main f4d0040
Suite 873 passed/12 skipped, only allowed float32 failure. Cleanup done (w15 branch/worktree gone).
Next integrate dispatched: w17+w18 stack (ses_da37cc9e... new) with pin-update authority for 7 named stale env pins if arithmetic matches handoff.

### w28 re-review PASS (ses_da36dcc22ffeLJZhzfskKbwd18)
use_ref both modes correct; legacy excluded via stamp; obs pin failure = pre-existing ulp signature (16/20/25/29, 1.97e-08) now reachable — tolerance conversion owed at integrate.
Stack for integrate: w20→w23→w28 (w28 base w23 tip 887fce5 + fix 6d74d21).

### w30 PASS (ses_da36af985ffenzzyRgYVg4U2vj)
Guard complete all sites (stochastic scalar-roll residual documented w27); tick fallback no leak/no double-pay verified.
Touch NdS native pricing correct (mechanics port would misprice). w31 heuristic/labels fallback running.
Integrate queue: w17/w18(running) → w20/w23 → w26 → w21 → w22/w25 → w27/w30/w31 → w28 → w29.

### w31 PASS (ses_da3681674ffeckI0yNMa50e2aF)
Transpose row-major verified (B=2 case traced), guard identical env, heal exclusion correct, scalar parity by gate.
Stack w20→w23→w26→w27→w30→w31 review-clean; integrates queued behind w17/w18.

### User directive: finish ALL bosses no matter how complex to simulate
Boss completeness gaps: 3 zeroed rules (4411 Katamashii, 3647 Ul'Khan, 780 Skeunk), pair-trigger bug,
glyph bosses (need geometry), AoE zones (26% boss dmg zoned), phases=rules-driven (no phase fields shipped).
→ w32-boss-rules-complete (pair+glyph semantics, decrement order, zeroed rules) off w28@6d74d21;
grid-v2 design scout (full grid reusing solver CellMap) dispatched.
AoE circle zones on pairwise dist queued after boss rules (env region sequencing).

### Grid-v2 design scout (ses_da3643338ffeIjH3U3NfERcUmt)
Recommendation: presence-gated grid on REAL data/maps arenas (~128 subset, 2697 maps x560 flags exist),
spell->cell factorization (sample spell, then [B,N,560] cell logits; naive [512,5,5,560]=28.7MB, minibatch8192=459MB),
precomputed dist/LoS gathers per arena (A128≈121MB) + runtime chosen-pair line/slide (numba line_points not transplanted wholesale).
Observe gated: actor +3 pos +2 derived, spell +8 (los/line/diag/free/taken/zone), glob +4 → boss+mech 87/13→124/17.
Marks wave-1: per-actor in_glyph/in_trap/nearest_mark_dist only (no M8x9 slots).
Step: move=MP-reachable cell, target=cell→actor-on-cell or free-cell effect; dist[i]=min-Manhattan-to-foe keeps boss rules intact.
Generator: arena/cell draws AFTER legacy draws (parity), separate RNG; trash stays pairwise, boss packs grid first.
Padder: layout bool grid + segments; heads surgery (zero-init move-cell [H,560], reuse t_q/t_k pointer).
Captures: 4 real maps only (150341634×5 etc), 0 marks observed. Risks: 560-way entropy collapse (mask-critical), padding waste 132/560 walkable.
→ w33 grid-core queued after w32 boss rules (env.py sequencing).

### Full-mechanics completion launched (user: however complex, however many agents)
Dispatched: exec-siblings/unknown scout (ses_da360707bffe...), client-formulas scout (duration-cut/dispel/clamp/immunity/heal-back/HoT),
w34-buff-valuation (heuristic.py, off w31), w35-timers-dispel-clamp (env hooks, off w28@6d74d21).
Already running: w32 boss rules, integrate w17/w18, w26/w27/w30/w31 integrate queue behind.
Grid-v2 implementation queued after w32 (env sequencing).
