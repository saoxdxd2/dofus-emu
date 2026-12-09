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
