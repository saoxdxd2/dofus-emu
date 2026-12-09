# Goal
.NET Linux/Windows duplication cleanup and continue remaining safe non-game cleanup, with verification evidence.

Start SHA: 9486075e3544c62759cafe4cf8470b6e432bfdce
Dirty worktree: yes (pre-existing uncommitted cleanup from this session) — do not revert.

## Success criteria
- .NET Linux/Windows duplicate clusters identified and consolidated or explicitly dispositioned with dotnet build evidence.
- Remaining safe non-game clones addressed where possible with verification.
- No regressions (py_compile/pytest/dotnet build evidence).

## Waves
- Wave 0: scout map (in progress)

## Open items
- map remaining .NET Linux/Windows dups
- map remaining jscpd clones and safe fixes

## 2026-12-07 (late) — per-class Bellaphone + resource instrumentation
- Static recon was 1.74.14; live 1.75.0-live snapshot fetched from login proxy `/data/map|/data/dictionary`
  (POST {"class": name} / {"lang": xx}). Old snapshot backed up at recon/static/raw_1.74.14_bak/,
  manifest -> manifest_1.74.14.jsonl; new manifest.jsonl (buildVersion 1.75.0-live).
- Breeds now 16 (added live id 21 Bellaphone Aura); all 22 Bellaphone spells resolve (6 levels each).
  dataset_v2/entities_breeds.jsonl rebuilt from live breeds; extract_game_graph.py re-run (monsters 2592,
  spells 7811, maps 9810). All 16 per-class sets regenerated (seed 83) into kaggle dataset
  tajdinenizar/dofusfarm-encounters-gen @ 2026-12-07 22:43 (includes 16 enc_*.npz + init_params.pkl +
  legacy encounters_gen.npz re-uploaded by the builder).
- Kaggle entry now logs [env]/[res]/[compare]: host cpus/mem, nvidia-smi per-GPU used/total/util per class,
  peak RSS (getrusage), /proc/self/io read/write MB, local-host reference (8 cpu/7714MiB/no-gpu),
  bottleneck hint; writes resource_report.json next to checkpoints; wrapper can never fail the run;
  DOFUS_CLASS=<name> env restricts to one class. Smoke-verified locally on CPU (bellaphone, exit 0).
- Kernel pushed: tajdinenizar/dofusfarm-encounter-training version 2, RUNNING within ~3s of push
  (user rule: >5s queue = hung; do not sit on a queued kernel).
- Next: harvest checkpoints when kernel completes -> eval on heldout -> live A/B only if >= heuristic.
- Watch item: kernel log will show whether GPU (T4) or host RSS binds; compare vs local 1.85GiB/class peak.

## 2026-12-08 — replan + ladder running
- Replan at notes/next.md. Locked: per-class, warm-start production, conditioned stops,
  per-fight autopsy (tools/fight_autopsy.py), boss mechanics = counters not iterations.
- Chunked early-exit rollout landed (sim 120-160/480 steps). Conditioned stops wired.
- Autopsy (prod, sram_real): 68/187 mobs never beaten, 46 bosses; sustain/burst/near-win
  shapes; pushback/teleport/reflect/summons correlate with losses.
- Kernel RUNNING (pushed ~01:45Z, started ~8s). Dataset = 80 tier sets + init, ready.
- Next: harvest per-class reports/checkpoints; autopsy per tier; focused per-boss packs
  for the blockers; metadata trunk only if walls persist after focused training.

## 2026-12-08 — papycha ingestion prep
- /data/map accepts {"class": X, "lang": "fr"} -> full FR tables saved:
  recon/static/raw/class_Monsters_fr.json (2592) and class_Spells_fr.json (7811).
- FR names of blockers: 2426 Chamdblé le Cultivé, 2539 Nelvin le Boulet,
  2348 Pissdane l'Insipide, 2282 Scarouarze l'Epopée, 2433 Codenlgaz le Problème.
- User will drop a zip of papycha boss guides at data/papycha/. On arrival:
  unpack, index guides, map to monster ids via EN+FR tables, extract per-boss
  mechanics (vulnerability conditions, kill order, phases) -> env rules +
  focused packs + later metadata channel.

## 2026-12-08 — boss mechanics library
- data/papycha/level_200_mechanics.json: all 12 lvl-200 bosses structured (user-supplied).
  Mapped 11/12 to game ids -> dofus-network/data/game_graph/boss_mechanics_200.json.
  Âme en fusion unmatched (hearts = 4072-4078; Molten Souls 4062-4116; boss id TBD live).
- papycha_boss_map.json: 88/91 directory bosses mapped via FR table.
- boss_mechanics.jsonl: 8 low-level dungeon guides scraped (tools/scrape_papycha_mechanics.py).
- notes/mechanics_playbook.md: blockers=archimonsters (burst/kite/kill-order, no conditions);
  condition-boss taxonomy (12 forms of invuln removal); env support matrix
  (missing: invuln windows, glyphs, shields, reflect, teleport, invisibility, erosion,
  chain-push, turn-parity, per-player gauges, pushback-lethal).
- Key design: one vulnerability-window flag + per-boss condition functions covers the taxonomy.
- User is supplying the remaining level brackets next (same JSON schema).

## 2026-12-08 — level 170-190 bracket ingested
- data/papycha/level_170_190_mechanics.json (14 bosses, user-supplied) ->
  dofus-network/data/game_graph/boss_mechanics_170_190.json, 14/14 id-mapped.
  Notables: Kolosso 2986, Tengu 2967 (+Fuji 3234), Grasmera 3143/3628,
  Founoroshi 3954, Grolloum 2942, Kralamoure 423, Tanukouï San 3990,
  Bworker 478, Ougah 1159, Père Fwetar 1194/4185, Roi Skaille 3671/4343, Nagate 3944.
- Playbook updated with the new condition forms (summon-debuff, paired same-turn,
  dual-kill-same-turn, lantern chains, interceptor bodyguards, heal-on-hit toggle,
  phase+wipe timers). Library now: lvl 200 (12) + lvl 170-190 (14) + low-level scrapes.

## 2026-12-08 — level 150-160 bracket ingested
- data/papycha/level_150_160_mechanics.json (6 bosses) ->
  dofus-network/data/game_graph/boss_mechanics_150_160.json, 6/6 id-mapped:
  Kimbo 1045, Obsidiantre 2924, Zombrute 3772, Minotot 827,
  Ben le Ripate 2877/3632, Sphincter Cell 943.
- New condition forms: element-pair+checkerboard glyphs, push-player-against-boss,
  offensive glyph amplifier, MP-removal inversion on summon, turtle-adjacency
  resistance-strip, tofu transformation. Playbook updated.

## 2026-12-08 — level 100-140 bracket ingested
- data/papycha/level_100_140_mechanics.json (13 bosses) ->
  dofus-network/data/game_graph/boss_mechanics_100_140.json, 13/13 id-mapped:
  Mansot Royal 2848, Tynrils 1072/1085/1086/1087, Kanigroula 3774,
  Hell Mina 4318/4649, Crakillian 3794, Royalmouth 2854, Skeunk 780,
  Maître Corbac 289, Papa Nowel 872/4189, Silf 1071, Rat Blanc 940,
  Rat Noir 939, Dragon Cochon 113.
- Skipped no-mechanic bosses recorded in playbook; NOT-yet-fetched level-100
  bosses: Meulou, Koulosse, Moon, Halouine (browser policy limit).
- New condition forms: heal-an-ally-in-melee, single-element quartet,
  summon-counter state machine, reflection window, AP-spend=death toggle,
  AP-threshold res gate, push-without-collision, melee-invuln+pushback-strip,
  heal-punishment pair, feed-the-summon inversion. Playbook updated.

## 2026-12-08 — boss mechanics -> training wiring (active)
Goal (user): "update the training based on the new boss data". Contract:
notes/boss_rules_contract.md. Rule data: data/game_graph/boss_env_rules.json
(55 monster ids across 4 brackets, 50 supported / 5 unsupported with reasons).
Start SHA: ccf582b (boss library 100-200 committed; ladder kernel COMPLETE, outputs stale).
Waves:
  w1-env-rules   env.py: RULE_KINDS/TRIGGERS, rule tables in spec/state, physics, obs block, tests
  w3-train-warm  train.py: SPEC_KEYS rule cols, zero-pad --init warm start, per-rule report
  w0-boss-rules  boss_rules.py loader + tools/compile_boss_rules.py + coverage CLI + tests (after w1)
  w2-boss-packs  generate_encounters --boss-pack + rule cols; kaggle tier "boss"; autopsy by rule
Open: live path stays 49-wide (observe gated on rule_kind presence); boss-tier model is 67-wide.

## 2026-12-08 — ladder kernel harvest (COMPLETE, old bundle)
32 jobs, all classes reached max tier, none cleared: 75-97/103 mobs beaten
(best: masqueraider 97, ecaflip 92, bellaphone 89; worst: cra 75, enutrof 81).
~320-346s/attempt, peak RSS 3.4-3.6 GiB, GPU0 ~11.3 GiB. No tier advance.
5 mobs never beaten by ANY class (structural draws): 296 Militiaman,
372 Warrior, 388 Kirevam, 655 Brown Spimush, 2637 Pebble Pusher -- all have
2 damage-less-ish kits (heals/summons), so the env cannot end the fight and
`winner=2` is never a win -> `all_mobs_beaten` can never be true. Follow-up:
generation must guarantee >=1 damaging spell on the enemy side, or the gate
needs a draw-with-no-damage rule. Not fixed yet.

## 2026-12-08 — why 5 mobs are never beaten (root cause, measured)
Not draws. On `enc_sram_max.npz` with the trained sram specialist (greedy, 24 rounds):
winner counts = {-1: 578, 0: 446} -- 0 losses, 578 *undecided at the round cap*.
296 Militiaman: 167 boards, 0 wins, mean enemy HP fraction left 0.09 (it dies to a sliver,
just not within 24 rounds). 372: 164 boards, 0.086. 655: 2 boards, 0.67.
Board economics: max tier = level-20 player (hp 205*1.5=307.5, power 150, res 30) vs enemy
grades up to level 35 / 1100 HP, `Config.max_rounds=24`. The wall is the cap + the reach
tax (rmax<=5 vs spawn distance 2..10, 3 moves/turn), not the kit.
Fixes to pick from (w2 territory, not applied):
  (a) `--max-rounds` in the corpus/spec so a wall board gets the turns it needs (cheapest,
      honest: same physics, longer horizon);
  (b) level-match the player to the enemy band (a level-20 char vs a level-35 mob is a
      different fight, and the ladder calls it "max stats" anyway);
  (c) keep the cap and report `undecided` separately from `beaten` in `--report-json` so the
      gate stops reading a stall as a loss and the blocker map stops lying.
(c) is required regardless: the gate must distinguish "policy cannot win" from "fight did not end".

## 2026-12-08 — class routing + measured verdicts; boss packs staged
Merged: w1 env rules (caf2987) + w3 warm start (a113e91) -> main 8961737, 126 tests OK.
Live: combat/encounter/class_registry.py + LivePolicy._route (per character_id, kit-based
class detection, sticky per instance, width guard, DOFUS_CLASS_MODELS=off kill switch).
16 specialist pkls copied to models/ (gitignored artifacts).
MEASUREMENT (corrected harness tools/compare_policies.py: fresh seed 991 boards, paired,
both policies as player vs same heuristic, win/loss/undecided split, bootstrap+McNemar):
10 specialists serve, 6 vetoed (cra -21.3pp, enutrof -15.4, sram -13.9, eniripsa -12.7,
rogue -4.9, pandawa -2.0). Real gains only xelor +5.1, bellaphone +2.3, osamodas +2.1.
Mean gap over 16 classes = -3.9pp: the specialist run as trained was net-negative.
Serve table: models/class_model_policy.json (builder tools/build_class_model_policy.py).
Earlier /tmp/opencode/specialist_vs_generalist.py numbers were INVALID (training boards,
seat-confounded h2h, undecided folded into losses); superseded.
Boss side: boss_rules.py loader + compile_boss_rules.py (55 rows, 0 problems);
generate_encounters --boss-pack (boss at real grade, own subarea adds, rule columns,
12AP/5MP + hp-per-level 0.08 PLACEHOLDER, levels 100-200 only); 16x512 boss packs in
kaggle/encounter_training/dataset/enc_<class>_boss.npz; ladder boss stage warm-starts
from the class's furthest tier checkpoint via zero-pad 49->67 (probe-verified argv chain).
Open: push dataset+kernel; 24-round cap leaves 2-12% boards undecided (now reported per mob
as losses vs undecided); no real level-200 player stats (placeholder curve).

## 2026-12-08 — Phase 1 kit retention LANDED; mech emission analysis
Kaggle v2 still RUNNING (pushed before retention; not in this run).
Committed 7a6e9f9: FightAdapter._rows_for_spell_ids retention key (-damage,-heal,-cond)
cond ids kill=141 push=5,1041 pull=6,1042 summon=181,1011 (from mechanic.NAMED_KIND;
AP/MP can't be typed on spells.jsonl because mechanic_columns needs raw-D2O keys AND
vocab; but vocab EXISTS at recon/static/raw/class_Effects.json, 703 entries!).
MEASURED (all 280 condition-carrying boss species, cond check any-level, paired):
  baseline top4-damage loses cond spell on 48 (17%);  retention loses on 24 (9%);
  remainder = bosses with >4 condition spells.
CORRECTION to my earlier claim: effects vocabulary is NOT missing; it's class_Effects.json.
What's actually blocked for MECH_TABLES emission:
  spells.jsonl snake_case keys vs mechanic_columns camelCase D2O keys (adapter trivial);
  vocab ok; kill/duration/ap_delta/mp_delta/summon extractable;
  spell_push MAGNITUDE convention conflict: spells.jsonl pushes dice_num=N,dice_side=0;
  mechanic_columns uses roll_expectation NdS; battle_solver uses client min_roll/max_roll;
  need recorded client payload with min_roll/max_roll to pin.
  summon_line needs Touch monster table shape; body-count convention unverified.
Do NOT re-derive; start from above. Also mechanic.py header claims touch_source.slot drops
spells with no damage/heal, but actual slot() has has_mechanic incl kill/push/ap/mp/summon.

## 2026-12-08 — Phase 1 mech emission + retention EXPANDED (committed a7a7c2a + follow-ups)
Corrections to my earlier claims:
  effects vocabulary EXISTS: recon/static/raw/class_Effects.json (703, FR), works with
    MechanicVocabulary. mechanic_columns needs raw-D2O keys; spells.jsonl uses snake_case
    and roll MIN/MAX; my mechanic_columns_jsonl adapter handles it.
  push magnitude RESOLVED (repo convention): amount = value + (dice_num + (dice_side or
    dice_num))/2; verified push spell 63 -> push=2. pull negative.
  NOT what I said earlier: retention measured accurately - paired, cond ids incl
    kill/push/pull/summon + ap_gain/ap_loss/mp_gain/mp_loss + summon:
      condition-carrying bosses 394; baseline lost 60 (15%); retention lost 38 (10%)
Emitted (FightAdapter._rows_for_spell_ids -> generated corpora):
  spell_kill verified 1.0 (kill 141 / spell 186); spell_push +-4 sampled; spell_ap_delta
  incl -x; spell_mp_delta; spell_duration. Env physics already accepts all 5 MECH_TABLES.
  Verified generated boss pack contains all columns, nonzero.
STILL blocked: summon emission (sentinel kit ids; dice_side body count unverified; summon
  HP/damage resolution needs TouchData shape + summoned kit); ap/mp amounts rest on
  dice_num/dice_side min/max convention; pull included in push. Summon in retention ok.
Full combat discover: 585 tests, only 5 pre-existing jax-less-host errors
  (test_duel_value x2, test_grid_model, test_grid_train, test_mech_net); stashed baseline
  reproduces. Encounter + routing + retention subset: 129 OK.
Kaggle v2 STILL RUNNING (started before all Phase-1 changes; does NOT include retention,
  mech emission, or regenerated packs). v3 re-push needs v2 to return + dataset re-version
  + re-gen packs.

## 2026-12-08 — grade cap corrected (user: character cap is 200)
My added `<=200` on *monster grade* `level` was wrong; real bosses carry grades at
monster level 220 (e.g. Nileza/Missiz/Sylargh/Klime/Comte Harebourg/Staff Deleghoul,
Katamashii, Glour...; Grasmera 400-800; Silf 440; Tynril 245; trash 1000+). Removed.
Correctly clamping only the *character* side: `boss_level = max(1,min(200, grade.level))`
for kit + player level + hp curve; boss's own grade HP/AP/MP/res unaffected. `mate_ref`
= actual grade level for adds matching. Verified sram 512 pack: all 55 bosses sampled incl
3397 Nileza, `res_strip_push` kind present, player levels clamped [..,200]; player
minor cap `1 <= grade.level`. Player level `args.player_level` cap 200 confirmed by user.
V3 packs re-verified generated in /tmp/opencode/regen_v3 (sram); full re-gen + push
still waits on Kaggle v2 RUNNING.

## 2026-12-08 — mech emission reverted to OPT-IN (caught regression!) + replay-and-vary
Regression found & fixed: my unconditional FightAdapter mech emission widened observe()
49->69 for every consumer; a 49-wide checkpoint hits ValueError matmul mismatch. 
FightAdapter(mech_tables=False) default; generate_encounters --mech-tables; verified
both modes (mech keys present iff flag; rule_* boss packs always; parity restored).
Verified claim correction: mech emission verified in OPT-IN mode, not unconditional.
Repo recorded fights inventory (12 repo + 29 session captured; repo protocol frames
GameActionFightSpellCast/LifePointsLost/PointsVariation/DispellableEffect/Death;
NO movement frames; won=None in repo, session only HP-ticks; `record_fights.py`
session not repo). Outcome inference recovered: repo losses fight_3642, fight_3646
(+1 win? fight_3644); session 22W/7L trivial Piwi fights. Session can't rebuild
opening board (no fighters/spells in fight_start). Repo `opening_board` restored
recorded hp (was max() bug). 
TOOL tools/replay_losses.py: replay lost + K variations + learned-vs-scripted + per-
variation result + honest scope prints. Variations incl start_adjacent, start_close,
hp +/- /full, ap/mp +/-, enemy hp -/+, weakest_enemy_only, fewer_enemies. 
VERIFIED RESULT (2 inferred repo losses, 15 variations, learned checkpoint arm):
  fight_3642 (recorded loss; 3 Piwi; recorded start hp 194/205): original replay
     LOSE; scripted LOSE; variants won: weakest_enemy_only, fewer_enemies.
  fight_3646 (recorded loss; 3 Piwi; recorded start hp 40/210!): original replay
     LOSE; nothing wins.
  NOT a claim about real in-game winnability; scalar env can't reproduce grid/
     enemy kit/order/dice; `my_hp_+10%` etc are OPENING-BOARD perturbations only.
Real requirement "make battles I lost winnable / retain losses and retry with small
differences; fight head-on when it's better" -> implemented scalar version; faithful
version needs Phase-2 grid sim + recorded fight replay + movement frames + real
enemy kit + outcome. NOT fed back to training yet; Kaggle v2 RUNNING; re-update
pipeline after harvest as user said.

## 2026-12-08 — live progress harvest from Kaggle v2 logs + GATE BUG + LFS incident
`kaggle kernels logs -f` streams! v2 progress at ~1h39m: classes processed alphabetically
through pandawa; max tier results (attempt-1): bellaphone 89 cra 96(!) ecaflip 92 eniripsa 91
enutrof 91 feca 95 foggernaut 88 iop 90 masqueraider 97(!) osamodas 93 pandawa 93 (of 103);
  v1 said cra 75; v2 (fixed trainer) cra improved. But v2 pushed BEFORE Phase-1 changes.
BOSS stage live results (first 10 classes, 12 iters): mobs_beaten ~0-4 but mobs_total=201!
  BUG in MY boss stage wiring: `--stop-all-mobs-beaten` requires EVERY monster in pack
  (boss + generated adds) in a winning board; can never fire; `all_mobs_beaten` misleading.
  Per-rule win rates (mean over classes present): phase_damage ~0.25, melee_death ~0.03
  (best class 0.30), reflect cra 0.72 (n=1 class; mean across classes dilutes),
  none ~0.03; all other kinds ~0 at 12 iters. 
FIX committed: boss stage drops `--stop-all-mobs-beaten`, adds `boss_total`/`boss_beaten`
  (rule-bearing monster ids from `rule_kind` slots in corpus ∩ per_mob beaten),
  `undecided`,`losses`, `rules`; rebuild kaggle_entry. (This fix is for v3; v2 already
  pushed; v2 boss checkpoint outputs still produced.)
LFS INCIDENT: repo uses git-lfs. `git add -A` sweeps had committed probe stubs over a
  tracked `kaggle/encounter_training/out/encounter_policy_sram.pkl` LFS pointer; restored
  original pointer+object from ccf582b (oid 2126fdf9..., size 815119), reverted my stub
  commit. Scanned HEAD: no remaining small LFS objects. SCRATCHPAD `git add -A` sweeps
  dangerous; stage explicitly.

## 2026-12-08 — KAGGLE V2 COMPLETE; per-class policy rebuilt from v2 paired results
V2 ladder full outputs harvested + `tools/harvest_ladder.py`. 
max tier best: masqueraider 98 cra 97 sadida 93 feca 92 ecaflip 92 rogue 92 sram 92
sacrier 91 xelor 91 iop 91 pandawa 91 eniripsa 92 osamodas 87 bellaphone 87
foggernaut 89 enutrof 84 (/103; NO class cleared any tier; v1-vs-v2 not valid paired compare;
note `max` printed was attempt-1 line; ladder saved best_eval checkpoint).
Persistent trash blockers incl 296,372,2637,388,655,654,653 + others. 
CORRECTION: my v1 "5 unbeatable mobs" inference was premature; v2 per-mob losses/undecided
shows real splits; can't conclude stalls vs losses without per-mob breakdown (available!).
BOSS stage v2 per-kind = win_rate only; per-rule conditions NOT learned at 12 iters except
  phase_damage 0.26; reflect cra 0.72; melee_death partial; revive partial. 
CONDITION ABLATION (sram v2 boss checkpoint, real sram boss pack, per kind, filtered):
  baseline 0.0234; removing phase_damage on phase_damage boards 0.279->0.186 (-9.3pp,
  i.e. condition helps, not a learned counter); every other kind no change at current win=0.
   => per-kind win rate alone can't separate condition-learned vs boss-easy; ablation can.
CLASS POLICY rebuilt from v2 paired held-out (`tools/compare_policies.py`, fresh-seed
eval, 512/class, both policies as player vs heuristic, greedy, sequential det-damage;
`tools/build_class_model_policy.py`, veto rule ci_hi<0 or gap<-0.05):
  9 serve / 7 vetoed; mean gap -1.35pp.   [was v1: 10/6, -3.9pp; verdicts FLIP per run!]
  SIGNIFICANTLY BETTER v2: feca +3.5, iop +2.1, masqueraider +1.6
  CI-positive-borderline: xelor +1.2 sadida +1.2 ; parity: bellaphone cra ecaflip sacrier
  VETOED v2: enutrof -12.9 eniripsa -2.7 foggernaut -2.9 osamodas -3.5 pandawa -3.3
             rogue -2.5 sram -1.6
  CORRECTED v1->v2: cra veto->parity; bellaphone +2.3->parity; osamodas +2.1->regression;
     enutrof still vetoed; sram vetoed; masqueraider parity->+1.6.
LIVE ACCEPTANCE spot-check (real recorded payload + synthetic per-class payloads):
  sram recorded fight -> class sram, measured_veto -> generalist, legal action emitted,
    contract actionable, emitted spell in kit.
  feca kit -> class feca, served_by specialist, checkpoint encounter_policy_feca.pkl,
    kit-overlap 10/10. 
Conservative alt policy rule (not applied): serve only when ci95_lower>0 => sram... only
   feca iop masqueraider +borderline. Whether serve=no_measured_regression vs proven-
   positive is a user call.
Automation `kaggle-v2-complete-harvest` harvested v2 at COMPLETE.

## 2026-12-09 — Kaggle v3 COMPLETE; per-class policy to rebuild from v3 paired
V3 max per class (final checkpoint, v3 generated packs incl retention + mech + corrected;
note v2->v3 not paired-fair across runs):
  bellaphone 87 cra 95 ecaflip 91 eniripsa 88 enutrof 88 feca 89 foggernaut 87 iop 87
  masqueraider 95 osamodas 89 pandawa 91 rogue 88 sacrier 81 sadida 93 sram 90 xelor 92 (/103)
  no tier cleared; vs v2 per class deltas small +-; sacrier -10; cra v3 -2 though v2 was 97;
  mean direction not proven.
V3 BOSS (48 rule-bearing per class, 12 iters; boss packs v3 + mech + retention; boss_total
  extracted =48!; my disk harvest recomputed boss_* from corpus + per_mob; kaggle `row`
  printed boss_* + rules_detail + per-kind losses/undecided but trainer `report_json`
  itself only has per_mob + rules; harvest now fills gaps):
  boss_beaten: bellaphone 0 cra 1 ecaflip 0 eniripsa 1 enutrof 1 feca 0 foggernaut 0 iop 0
    masqueraider 0 osamodas 0 pandawa 0 rogue 0 sacrier 0 sram 1 xelor 1   (of 48)
  per-kind ~0; nonzero classes: melee_death ~.02 best .10; reflect cra .33; none low.
  losses + undecided per kind present (rules_detail printed + rules on disk!); per-mob
  losses+undecided on disk.
HARVEST `tools/harvest_ladder.py` extended + tested.
PAIRED v3 re-measure launched (fresh seed 991 eval + mech; v3 checkpoints; 512; then
  `tools/build_class_model_policy.py v3compare_*`; `class_model_policy` currently
  holds v2!). 

## 2026-12-09 — DofusFarm prompt routing investigation (user `kamas`/`level up`)
Goal mode `_goal_mode` (agent/planner_utils.py) returns `order` on user prompt!
 matchers: _RE_GOAL_FARM(kill/farm/grind/mob/monster/gather... NOT kamas),
 _RE_GOAL_FARM_LEGACY(+kamas/resources; only _goal_router=='rules'),
 _RE_GOAL_QUEST, _RE_GOAL_AUTO_PLAY(play/do everything/take over...),
 _AUTO_GOALS(auto/autopilot/fullauto...). No `kamas`,`level_up`,`kamas_level_up`.
Tools (agent.schema + ai policy schema + actual): no kamas/level-up; `farm.start`
 args monster/resource/zone/map_id/kill_count/duration_min/loot_filter/auto_sell;
 no kamas/XP scoring in farm targeting; no objective-type `kamas`+`level_up`;
 order/farm/auto/quest paths. 
**Planner verified weak spot!** BattleSolver `_templates` includes condition spells
 (PLANNED_MECHANIC_KINDS push/pull/ap/mp/summon/glyph/trap/shield/teleport/swap...),
 BUT `_stratify` per bucket reservation can't recover pruned plans; inside
 `plan_turn`, `frontier=candidates[:beam_width]` + score truncation; at default
 beam_width=8 fight_3642 all casts=spell61; DOFUS_BEAM_WIDTH=128 recovers pushes/
 mechanic spells. But chosen output unchanged where a strong hit already wins; recall
 != win. `_select_by_bucket` can re-rank not invent. `_hp_first` on default preempts
 `_value_choice`. `_solver_first` on default means checkpoint inert on tested payloads!
 DOFUS_BEAM_WIDTH / DOFUS_PLAN_K env added (opt-in).
**Candidate local models tested** (can't verify external benchmarks; can test):
 ~300M local Q4 candidate? Actually tested ~300M (transformers) FAILED prompt + tools;
 tested ~230M instruct (native tool calls + French + JSON; correct on simple tool
 `safe.stop`; FAILED kamas prompt honestly; French ok) - no kamas/XP.
 **Decision model `laya` tested!** non-autoregressive calibrated classifier; on exact
 prompt picks `kamas_and_level_up`, probs kamas_and_level_up .794 kamas .053
 level_up .120; wants_kamas .93 wants_level_up .83; choice/order/score/noul;
 CAN route + fine-tune but cannot create tools/scoring; calibration warning printed;
 observed answer keys no abstain/route/prediction_set in this version prints.
 **Recommendation:** replace `_goal_mode` ambiguity with decision model + regex
 fallback + implement `kamas`/`level_up`/`kamas_and_level_up` + scoring + tool
 args + model registry; controller-of-models orchestration pattern; test measured.
