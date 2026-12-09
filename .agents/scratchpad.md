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

## 2026-12-09 — v3 paired re-measure COMPLETE (matching v3 checkpoint + mech packs)
Runs: 16 classes, 512 fresh-seed seed=991 boards `eval_v3` `--mech-tables`, paired vs
generalist padded 49->69 from `models/encounter_selfplay.pkl`, specialist Kaggle v3
`encounter_policy_<class>.pkl` (69/9); both player vs heuristic; greedy+sequential;
max_rounds=24; deterministic numpy. Outputs `/tmp/opencode/v3compare_<class>.json`.
GREEDY RESULTS vs generalist:
  class       gap     CI95             McNemar S/G   p_exact   verdict
  bellaphone +6.25 +3.91 +8.98        39/7     .000002  proven+
  cra        +9.18 +6.64 +11.91       49/2     .000000  proven+
  ecaflip    +3.71 +1.76 +5.66        22/3     .000157  proven+
  eniripsa   +9.18 +6.25 +12.11       56/9     .000000  proven+
  enutrof    +4.69 +2.34 +7.04        32/8     .000182  proven+
  feca       +2.54 +0.98 +4.10        15/2     .002350  proven+
  foggernaut +1.76 +0.00 +3.71        17/8     .107752  not proven
  iop        +3.32 +1.37 +5.47        24/7     .003327  proven+
  masqueraider +10.16 +7.62 +12.89    52/0     .000000  proven+
  osamodas   +2.54 +0.39 +4.69        23/10    .035082  proven+
  pandawa    +1.17 -0.98 +3.32        19/13    .377086  not proven
  rogue      +0.98 -0.78 +2.93        14/9     .404873  not proven
  sacrier    -0.98 -3.12 +1.17        14/19    .486850  negative-not-significant
  sadida     +2.34 +0.39 +4.49        21/9     .042774  proven+
  sram        +0.00 -1.17 +1.17       4/4      1.000000  parity
  xelor      +9.77 +7.23 +12.50       51/1     .000000  proven+
mean gap +4.16pp; 14 point-positive; 11 CI+; 11 CI+&McNemar+; no vetoed regressions.
CAUTION vs Kaggle `max`: v3 `max` per class ~no clearing; paired v3 vs padded
generalist on *v3 `max`-trained checkpoint evaluated on per-class trash packs* vs
earlier `max` which checkpoint/pack seed not paired. "no meaningful improvement"
cannot override this measured paired v3 result; but no boss/live/in-game improvement.
CANDIDATE `build_class_model_policy`: slug currently removes inner `compare_`, so
  v3compare_cra.json becomes class key `v3cra`; only v2compare_/compare_ are handled.
  `v3compare_` needs explicit replacement. Build policy only against matching checkpoint.
  Shipped rule serves unless measured regression; strict proven-positive alternative
  serves 11 proven + generalist for 5; user call. Candidate greedy-only at
  `/tmp/opencode/v3_class_model_policy_greedy.json`.
SERVING BLOCKER: `class_registry.checkpoint_for` serves `models/encounter_policy_<class>.pkl`;
  on disk these are 49/9; evaluated checkpoints are Kaggle v3 69/9 in
  /tmp/opencode/kout3_v3_manual; live `board_encounter` outputs 49/9; width guard
  refuses; can't `build_class_model_policy` output alone serve v3. Sampled +
  stochastic arms launched + running.
PER-KIND v3 BOSS saved `rules`, `per_mob`, `losses`,`undecided`, not just printed;
  `rules_detail` only Kaggle printed. Full conditions ~not learned. `mp_inversion`
  `RULE_KINDS` but not emitted. supported=false Katamashii Ul'Khan Skeunk `none`
  scaffold, actual condition not simulated. `invuln_trigger` triggers emitted:
  heal_ally push_hit summon_bodies kill_body ap_at_least mp_drain multi_element
  element_hit weapon_hit; not emitted none no_damage_round. `no_damage_round`
  `TRIGGERS` available but no current pack row.

## 2026-12-09 — arms expansion + verification failures (not verdicts)
CPU verified nproc=8; prior load ~2.3; sampled ~1 core; `DofusFarm` + desktop using
other cores. Launched concurrently. Sampled shipped arm currently running; separate
stochastic launched. Sampled `4/16` at check; `feca osamodas enutrof sram`; then `xelor`.
Preliminary sampled vs greedy: feca proven+->not; osamodas enutrof proven+->proven+;
sram non->non. Flip not evidence.
CONCRETE `compare_policies` SAMPLED BUG: comments promise per-board/arm CRN shared across
policies, but call uses seed=args.seed + i (policy index); sampled policies don't share
output-sampling random streams. Board pairing + individual CIs/McNemar still valid, but
not full CRN. Corrected `feca` test `sampled_crn`, reset same seed per policy. No source
patch applied.
CONDITION ABLATION `cra` `_boss` matching checkpoint + fresh `cra_boss_eval` `_boss` +
`_mech`; `_boss` checkpoint 87/13; `_eval` output verified 87. Initial failed because
raw NumPy passed to `rollout`; `initial_state` passes `dist` unchanged; `compare_policies`
normally `XP.asarray`. Restarted `as_xp(sc_on/sc_off/tables)`; not a condition result.
Initial backend diagnosis corrected: failed `at` means JAX chosen but NumPy arrays, not
`DOFUS_FIGHT_BACKEND=numpy`.
STOCHASTIC test `cra` 8 board passed; smoke took 128s under contention; output backed up;
removed smoke `_stochastic`; full 512 `_stochastic` outputs separate; don't count
boards!=512 or smoke in verdicts.

CORRECTED `feca` sampled_crn COMPLETE 512 matching checkpoint + eval + seed=991:
  shipped sampled +1.17 CI[-.59,+2.93] Mc13/7 p=.263 not proven
  corrected CRN +2.15 +.58 +3.91 Mc15/4 p=.0192 proven+
  greedy +2.54 +.98 +4.10 Mc15/2 p=.0023 proven+
  shipped sampled generalist/specialist loss=.46094/.45117 undecided=.05469/.05273
  corrected CRN generalist/specialist loss=.46094/.44922 undecided=.05469/.04492
  shipped + corrected sampled outputs saved separately; no merged policy rebuild.

## 2026-12-09 — server restart recovery + verified player-mech root cause
Recovered outputs, did not repeat completed: greedy 16, stochastic 16, sampled 15/16;
sampled restarted ONLY bellaphone. Stochastic already complete.
Per-kind `cra` PARTIAL 8 kinds saved (invuln_trigger flat_reduction reflect heal_on_hit
ap_spend_death res_strip_push res_strip_element phase_damage); per-trigger output ABSENT;
cancelled server restart not condition failure. `phase_damage` `n=26` no output changes,
HP `without-with=-.0076`. `invuln_trigger` FULL `n=177` removing kind +5.08pp creates9
no regression loss + CI+ .0226,.0847 McNemar created9 lost0; don't infer which trigger.
Root `ai_settings.ini` at REPO ROOT external/user modification goals `do all the quests`
-> `level up and get as much kamas possible`; not mine not revert. Actual + variants all
`_goal_mode=order`; only tested `farm kamas`->farm. No kamas/XP + level objective.
**VERIFIED FIXABLE ROOT CAUSE `FightAdapter` player mechanic emission:**
 `mech_tables=true` `tables` includes `spell_kill`,`spell_push`,`spell_ap_delta`,
 `spell_mp_delta`,`spell_duration`, BUT `row_for(is_player)` returns
 `spell_row_from_level` only; `_rows_for_spell_ids` fills mech only for enemies.
 Source comment says player kit carries no mechanic columns. `table` uses `.get(...,0)`.
 Player `spell_*` mechanic columns all zero in generated `cra_boss_eval`, all 16 scans.
 Correction to Klime inference: no generated player pushed hit does NOT prove kit lacks
 pushed spells. Cra class kit includes `spell_id=5755`, raw `mechanic_columns_jsonl`
 `push=2`, plus `5799`,`5827`, etc. Generated player `spell_push` zero because emission
 drops it. Synthetic Klime `_templates` recall WAS possible once `spell_push` inserted.
 `apply_pins` does not use `_condition-only` retention for player, separate finding; don't
 expand scope.
**Dispatched `w1-player-mech-emission` worker:** only `live_adapter.py` + test; gated
 `mechanic_columns_jsonl` for player `lv` when `mech_tables`; `kill`,`push`,`ap_delta`,
 `mp_delta`,`duration`; preserve mech_tables=false + old packs + checkpoints; tests;
 no `_stratify` scoring changes. Existing v3 cannot prove fix; re-gen + retrain + paired
 + per-kind/per-boss + live required.

## all shipped arms complete 16 classes (v3 greedy + sampled + custom stochastic)
greedy proven+ 11; shipped sampled proven+ 10; custom stochastic proven+ 11;
mean gaps +4.163/+3.198/+4.175pp; no-regression 16/16 all arms.
ALL3 shipped: bellaphone cra ecaflip eniripsa enutrof masqueraider osamodas sadida xelor
GREEDY+STOCHASTIC 11 adds feca iop
sampled proven classes: bellaphone cra ecaflip eniripsa enutrof foggernaut
  masqueraider osamodas sadida xelor
  output `proven+ all three` + lists `/tmp/opencode/v3_all_arms_summary.json`.
flip greedy->sampled feca foggernaut iop; no flip greedy->stochastic.
Sampled CRN bug applies shipped sampled; corrected `feca` sampled_crn separate +.
Shipped `build_class_model_policy.decision` on shipped sampled+greedy+stochastic would
 serve all because no regression; NOT written production.

## 2026-12-09 — w1-player-mech-emission PASS + corrected v4 Kaggle packs + remote launch prep
Source `agent/w1-player-mech-emission @ c8dbd92`; base `2f121f...`.
Reviewer re-review VERDICT PASS. Only `live_adapter.py` + test. Player kill/pushed/
pulled/AP/MP/duration `spell_*` emitted iff `mech_tables`. Pushed `63` +2, pulled `288`
-2. mech_tables=false bit-identical; monster/fallback/kit unchanged. Tests `19`,
`52+9`,`20`, excluded known base test_env_rules float32 parity + separately honestly
full combat base one pre-existing / branch many sparse-worktree non-apples.
No `apply_pins`, `_stratify`, scoring, `_boss`, checkpoint, policy, live changes.
PACKS `/tmp/opencode/v4_dataset` 96 `.npz` + `init_params.pkl`: 16 classes * max high
mid low real boss, `_mech`, `_boss` rule; `_max=69/9`, `_boss=87/13`; `_boss`
48 rule-bearing + generated adds, kinds14 emitted incl none + `mp_inversion` absent;
no FAIL. `_max` exact A/B corrected v4 vs v3 + re-emitted `spell_*` true.
22 already corrected +74 cloned+patched `_mech`; `_max` shortcut verified. `_boss`
output verified `rule_*`,`_mech`, no match to v3 required.
Player `spell_*` per class not all kinds; verified printed. No `apply_pins` retention.
KAGGLE separate `tajdinenizar/dofusfarm-encounters-v4`, kernel
`tajdinenizar/dofusfarm-encounter-v4`; `/tmp`. v3 untouched. dataset upload in progress.
kernel runs corrected `_mech` + `_boss`, per-class 12 + per-boss 12, stops, warm start
`models/encounter_selfplay.pkl`. Next `/tmp/opencode/kout4`, matching paired `v4compare`
fresh `eval_v4`, build policy only matching, per kind per mob per trigger, in-game.

## 2026-12-09 — Kaggle v4 COMPLETE + verified per-kind + per-boss + matching paired launched
Remote `tajdinenizar/dofusfarm-encounter-v4` version1 `COMPLETE`. outputs `/tmp/opencode/kout4`.
Kaggle actual **32 reports =16 `_max` +16 `_boss`, 48 checkpoint files incl tiered;
NO `_high`,`_mid`,`_low`,`_real`,`_boss` extras**. But remote dataset contains all 96 + init +
metadata. `_find_ladder` source correct. Separate read-only `_v4-recall-debug` actual
source shows `CLASS_TOTAL=96`, `LADDER` + `_high`,`_mid`,`_low`,`_real`,`_max`;
but actual v4 outputs only `_max`,`_boss`. Concrete cause not found; no re-push.
**`harvest_ladder`** fails v4 Kaggle `_boss` `_data` because remap only
`dofusfarm-encounters-gen`; temp remap `dofusfarm-encounters-v4` +
`/tmp/opencode/v4_dataset` produces `harvest_v4`. Known output shape must not read
harvest scope `0/0` as no improvement.
Checkpoint `_max=69/9`, `_boss=87/13`. Real v4 verdicts not cross-run improvement.
CLASS `_max`,`_boss`, per kind + per mob corrected table `/tmp/opencode/v4_boss_analysis.txt`.
max per class printed. `boss_total=48` per class. **Total `boss_beaten` across classes=16/768**.
Classes `boss_beaten>0`: bellaphone cra enutrof masqueraider pandawa sadida sram xelor.
`sadida` **9/48**, kinds `invuln_trigger`,`reflect`,`ap_spend_death`,`res_strip_element`,
`heal_punish`,`melee_death`, `none`, won mobs:
  Dragon Pig 4/10 ap_spend_death
  Lord Crow 5/5 reflect
  Father Kwismas 7/7 + Father Kwismas 14/14 melee_death
  Black Rat 10/19 heal_punish
  White Rat 9/21 res_strip_element
  Royal Mastogob 8/8 push_hit
  Buck Anear 2/11 +1/6 mp_drain
  `Father Kwismas` id872 + id4189; no invented names.
Others `melee_death` Minotot etc. **Correct earlier accidental `masqueraider=9`,`masqueraider`;
actual `masqueraider=1`, `sadida=9`.**
Aggregate `melee_death` win ~6.9, `heal_punish` ~3.1, `invuln_trigger` ~.4,
`reflect`,`ap_spend_death`,`res_strip_element`, etc output; `flat_reduction`,`res_strip_push`,
`phase_damage`,`bodyguard`,`revive`,`summon_vuln`,`damage_aura`,`heal_on_hit`,
`mp_inversion`, etc no win. `loss`,`undecided`,`boards` per kind + per mob saved.
Per-trigger `sadida` re-run launched matching `_boss` + `_mech`; `invuln_trigger`
condition removing matching `rule_p1`; shipped per-kind + per-mob can't recover per-trigger.
Paired matching `eval_v4`, checkpoint `_max`, `_mech`, `_boss`, padded 49->69, seed991:
`v4compare_greedy`, `_sampled_crn`, `_stochastic`, per class launched.
Shipped sampled bug not used; corrected sampled `sampled_crn`. **No rebuild production**
class_model_policy; no checkpoint replacement; no in-game; `fight_calibrator.json` absent;
sim not live; source `FightAdapter` reviewer PASS `c8dbd92`.
**Automation `aut_259dc4cfc001cLigOPzopYKEMN` paused.**
Root `git diff --check`.

## 2026-12-09 — full shipped effects/state inventory + verified triggered-damage scan
Goal verbatim: `only by doing this job it possibility can be better as it lilick game mecaniques even more
use agents and work for it plz`
Start SHA `8e48b49e6a83dc45d7ed84b1b00ef745487730de`; root dirty state preserved; no production edits.
Raw schema + complete inventory `/tmp/opencode/shipped_mechanics_inventory.json`;
summary `/tmp/opencode/shipped_mechanics_inventory_summary.json`; reproducible scanner `/tmp/opencode/dump_shipped_mechanics.py`.
Verified shipped counts: class_SpellEffects 69,753 = normal 48,351 + critical 21,402; class_SpellLevels 21,656;
class_Spells + class_Spells_fr 7,811; class_Monsters + class_Monsters_fr 2,592; class_Effects 703;
class_SpellStates 970; every effect_id + state_id enumerated; no unknown effect IDs; all spell/level references resolve;
3,708 monster-referenced spell ids; 11,237 monster-referenced spell levels; 672 levels without effects.
Current `KINDS`: damage,heal,kill,summon,glyph,state_add,cleanse,push,pull,swap,teleport,ap_gain,ap_loss,mp_gain,mp_loss,stat_up,stat_down,other.
Current `MODELLED`: damage,heal,kill,push,pull,ap_gain,ap_loss,mp_gain,mp_loss,stat_up,stat_down only.
Unmodelled kinds include state_add,cleanse,summon,glyph,swap,teleport,other; many `partial` triggered/duration effects;
`classify_effect` id952 `#3 state deactivated` misclassified as `state_add` (unmodelled anyway); triggered `TB`,`TE`,`D`,`DR`,`H`,`X`,... aren't exact;
mixed durations + per-instance state details + stacking + cleanup not fully modelled; no claim full poison/status/duration.
`tools/extract_game_graph.effect_row` currently drops shipped `triggers`,`triggerLimit`,`hidden`,`isPreview`,`order`,`group`,`targetId`,`random`,`modificator`, etc.
Verified pure `TB` start-of-turn damage count 869; total triggered damage 2,293; source shipped `Insidious Poison` id66/326/98 Sram,
`Poisoning` id219/1091/97 (not Sadida; `spellBreed=57`, not in Sadida kit), `Scurvion Poison`, `Sram Poisoning`, etc.
Sram id66 verified kit membership; Sadida id219 verified NOT kit membership; don't misattribute.
Verified existing `Poisoned Fog` id789 `TB` AP/MP + `spell_duration` scheduling + expiry + ablation path in scalar env; range test used scalar range adjustment only;
mixed `Poisoned Seed` id1134 currently misclassified `ap_gain`; poison-named doesn't imply poison physics; `Poisoned Wind` id4766 `triggers=I` + separate state not pure `TB`.
State `state_add` id950 uses `value` state id + `duration`,`delay`,`triggers`,`triggerLimit`,`order`,`group`, source/target, phase;
`cleanse` id951 `value` names removable state id + fields; `132` dispels magic not targeted-state proof; `952` notification not `state_add`;
`statesRequired`,`statesForbidden`, `maxStack`, `maxCastPerTurn`,`maxCastPerTarget`,`maxCastPerFight`,`minCastInterval`,`initialCooldown`,`globalCooldown`, `minPlayerLevel`, `spellBreed` recorded;
8 poison-named shipped states; actual `Poisoning` poison is triggered damage, not proof of `state_add` poison status.
Scouts dispatched `w1-shipped-spells-scan`, `w1-shipped-monsters-scan`, `w1-combat-mechanic-map`; worker `w1-poison-triggered-damage`;
worker scope env + live_adapter + extract_game_graph + tests; verified `Poisoning` mislabeled Sadida corrected to Sram `Insidious Poison`.
Open items: worker results + independent reviewer; generated `triggers` repo patch; matching Sram per-class + per-boss `_max`,`_boss`,`_mech`,`_real`,`_unsupported` recall,
`_templates`,`_stratify`,`_mask`,`_margin`,`_score`,`_value`,`_hp`,`_solver`,`_value_choice`,`_hp`, candidate + scoring + checkpoint + physics,
matching paired `greedy`,`sampled_crn`,`stochastic`, `mcnemar`,CI95,`proven+`,`no_measured_regression`,`flip`, per kind per mob per trigger per class per boss;
WSP `87 vs49` remains; in-game acceptance remains; no full mechanic implementation claimed.

## 2026-12-09 — locale correction (FR game, EN recon dump)
User correction: `the game is fr so every thing are in fr`. Verified against `recon/static/raw`:
`class_Spells.json` = English (name `Insidious Poison`), `class_Spells_fr.json` = French (`Poison insidieux`);
7811 rows each; names differ on 7122/7811; description sentences differ on 2344 of the 2382 EN-nonempty;
only 38 identical, all stub fragments (`Prespic`, `(air)`).
`class_Effects.json` `descriptionId` is an English **template**, not prose: 98 `#1{~1~2 to }#2 (Air damage)`,
101 `-#1{~1~2 to }#2 AP`, 950 `#3 state`, 951 `Removes the #3 state`, 952 `#3 state deactivated`, 132 `Dispels magic effects`;
950/951/952 all `characteristic=71`, `category=0`; 132 `characteristic=0`. 590/703 nonempty.
`class_SpellStates.json` has no `_fr` twin; its `nameId` is English (`Drunk`, `Coward`); French state names are absent in-repo.
`recon/static/raw/text_en.json`, `text_es.json`, `text_fr.json`, `text_pt.json` are all **0 bytes** — those tables are unreachable.
`dictionary_fr.json` is UI strings only (3989 keys, `ui.*`), not spell/state text.
`touch.db` / `effects_fr.json` / `spelllevels_fr.json` (the client's French effect sentences) are **not in this checkout**;
`combat/encounter/touch_source.py:71-109` reads them from `dofus-evidence/touch-data`, which is absent.
Completeness fact that constrains every prose-based classifier: only **2382/7811** spells have a nonempty EN description
and **2319/7811** nonempty FR (`descriptionId` absent entirely for 1104, empty for the rest). 63 spells are EN-nonempty
but FR-empty. So ~70% of spells have no sentence in any locale: `effect_id` + numeric fields are the only complete channel.
`effect_id`, `state_id`, `spell_id` are locale-independent; names and sentences are not.
`tools/extract_game_graph.py:71` reads `class_Spells.json` (English) and drops `triggers`; effect 950 `value`=state id,
`characteristic=71` confirmed against `class_Effects.json`.
Agents re-dispatched after provider cap reset: worker `w1-poison-triggered-damage` (ses_da4a230f2ffepgQd46G9lNSLo3),
scout `w1-locale-source-audit` (ses_da4a230f1ffe0K2L0WcDqk2wqk), scout `w1-fr-poison-enumeration` (ses_da4a230f1ffdtTQJ06JB5r9NTv).
Earlier four agents (`w1-poison-triggered-damage` old, `w1-shipped-spells-scan`, `w1-shipped-monsters-scan`,
`w1-combat-mechanic-map`) all died with `state=error` / `Free usage limit reached`; no output was produced by them.

### Verified mechanic surface (independent recount, `class_SpellLevels.json` + `class_Monsters.json`)
Only `criticalEffect` (singular) exists on levels (21,656/21,656); `criticalEffects` never appears.
Monster spell kits are a top-level `spells` list of ints on `class_Monsters.json` rows, **not** inside `grades`.
Element-damage effect ids are 96 water, 97 earth, 98 air, 99 fire, 100 neutral (`mechanics.ELEMENT_DAMAGE`).
With `duration>0`, by shipped `triggers`:
| triggers | spells | effect rows |
|---|---|---|
| `TB` | **140** | 846 |
| `TE` | 17 | 85 |
| `I` | 21 | 60 |
| `MD` | 5 | 28 |
| `H` | 3 | 22 |
| `D` | 3 | 14 |
| `A` | 2 | 7 |
| `X` 2/3, `DA`,`DW`,`DF`,`DN`,`DE`,`DG`,`DM`,`M`,`R`,`tF` 1 each, `m` 1, `Y` 1 | — | ≤6 each |
Union across all trigger strings: 198 spells, 1,089 rows.
TB monsters: **132 monsters**, **11 bosses** (`Minotot`, `Kanniboul Ebil`, `Belladone Exaltée`, `Péki Péki`×4,
`Réplique du Minotot`, `Trancharnier`, `Toxoliath`, `Kabahal`), **24 mini-bosses**.
TE monsters: 21, bosses `Klime`, `Réplique de Klime`, `Toxoliath`, 2 mini-bosses.
This is the decisive recall number: the FR/EN name sweep found 60 `TB` spells, the mechanic scan finds **140** —
**80 of 140 TB damage spells carry no poison/burn/DoT word in either locale**, so name-based enumeration
under-counts the mechanic by 57%. Implement from `triggers` + `effect_id` + `duration`, then use names only as labels.
Context facts: `mechanics.py` `_MP` regex already carries `\bPO\b|\bPM\b`, `_STATE` carries `\betat\b`,
`_STOLEN` carries `volant` (French keys exist); but `grep -n triggers mechanics.py` matches only the module
docstring line 19, so `triggers`/`TB`/`TE` timing is parsed **nowhere** in that module.
Steal effects 82/91-95 are classified `stat_up` by fallthrough (`category==2`, bonus>0), not `damage` — separate defect, not fixed here.
65 of the 287 name-matched poison spells carry zero effect rows (no published levels) — text-only, unimplementable.
Name-sweep artifacts: `/tmp/opencode/poison_enumeration.tsv`, `/tmp/opencode/monster_coverage.tsv`, `/tmp/opencode/final.json`.

### Locale audit verdict (verified independently)
`locale_affects_ids = false` — only `nameId`/`descriptionId` differ between EN and FR tables; `id`, `spellLevels`,
`effectId`, `diceNum`, `diceSide`, `targetMask`, `duration`, `value` are byte-identical. 7,122/7,811 spell names
and 2,254/2,592 monster names change with locale; 2,344 descriptions change.
`text_{en,es,fr,pt}.json` are 0 bytes and marked `empty_expected: true` — `/data/text` needs explicit `ids`.
`class_SpellStates` and `class_Effects` have no `_fr` twin; `class/fr` fetch returns `HTTP 400`.
Repo actually consumes: `class_Spells.json`, `class_Monsters.json`, `class_Effects.json`, `class_SpellLevels.json`.
**Unread by any code:** `class_Spells_fr.json`, `class_Monsters_fr.json`, `class_SpellStates.json`, `dictionary_fr.json`.

### Live defect: French actor names do not resolve, so the enemy slot is empty
`combat/encounter/live_adapter.py:77-81` builds `name_to_id` **only** from
`data/dataset_v2/entities_monsters.jsonl` (`r["name"]`, English). Verified at runtime:
`load_graph()` → 2,248 names; `'Blue Larva'→31`, `'Larve Bleue'→None`, `'Bouftou'→None`, `'Kanniboul Sarbak'→None`,
`'Toxoliath'→5171`, `'Minotot'→827`.
Miss path: `live_adapter.py:319` / `:391` → `self.assumptions.append(f"enemy {name} not resolved in graph")`,
`return []` (no spell kit) and grade lookup `{}` (max_hp falls back to wire hp, all resists 0).
So on a French client every enemy is statless and spell-less, silently.
`data/cache/monsters_full.json` already carries `name_fr`/`name_en`/`name_es` for 2,870 rows and is **read by nothing**.
Union map from it: 6,189 distinct names; covers **2,540 of 2,592** graph monsters (52 graph ids absent from the cache).
Second, English-side gap: **363 of 2,592** graph monsters have an `entities_monsters.jsonl` name that does not match
`monsters_full.name_en` (e.g. id 2960 `Kanniball Ebil` vs `Kanniboul Ebil`; id 55 dataset name vs `Blueberry Jelly`),
so even the English path loses 363 monsters.
Third, grade tables disagree: `entities_monsters` id 31 grade 1 = level 29 / hp 240; `monsters_full` id 31 grade 1 = level 16 / hp 90.
Fix is a name-map change in `live_adapter.load_graph` only — **deferred until `w1-poison-triggered-damage` lands**,
because `live_adapter.py` is in that worker's write-set and the two must not share a checkout.

### Blast radius of the TB patch (independent, raw-table count)
Pure-TB damage level = every element-damage effect on that level (96-100) has `triggers=="TB"` and `duration>0`,
normal and `criticalEffect` lists evaluated separately.
- **108** spells carry at least one pure-TB damage level; **350** normal + **247** critical such levels.
- **105** spells have *no* immediate damage anywhere — today they dump their entire damage on cast and then never tick;
  under the patch they move to the tick channel. This is the behaviour-change set.
- Those 105 spells reach **100 monsters**, including **8 boss species**: `Minotot`, `Belladone Exaltée`,
  `Péki Péki` (×4 grades), `Réplique du Minotot`, `Toxoliath`.
- 3 spells of the 108 have both pure-TB levels and instant-damage levels; the patch excludes those from the pure-TB path.
Worker `w1-poison-triggered-damage` landed `ba65c96`; suite 179 passed + 10 subtests, 1 pre-existing
`test_env_rules` float32 parity failure. Reviewer `ses_da488459affeGRK3yEpa4z4WKm` over `main..ba65c96`;
locale fix `w2-actor-name-resolution` `ses_da4884598ffeEutooZuZ2VHbMb` based on `ba65c96`.

### Next-wave queue (verified counts, not yet dispatched)
- Pure-`TE` damage: 10 spells, 66 levels ([282,994,1295,1719,2776,3490,5348,7462,7890,8030]); 17 spells/21 monsters overall `TE`.
  `Flechette Empoisonnee` id282 L1406 effect100 `TE` dur3 dice1/5 is the shipped vector.
- Mixed-trigger damage levels (`TB` + another trigger same level): **217** — patch excludes them, they lump immediate (known residual).
- Steal ids 82,91-95: 2,645 rows / 404 spells (`I` 2549, `TB` 65, `TE` 13, `H` 10, `DP` 6, `D` 2).
  `classify_effect` (mechanics.py) labels 91-95 `stat_up` (category==2, bonusType 0 → sign +1); `expected_damage` treats
  91-95 as damage via EFFECT_ELEMENT but **82 and 1200 are absent from EFFECT_ELEMENT entirely** → fixed-neutral-steal
  and best-element damage contribute 0 in live_adapter. Two vocabularies disagree.
  `live_adapter.EFFECT_ELEMENT` base map rotates 91-95 wrong (91→earth...) and is only corrected by the monster_mech
  DAMAGE_EFFECTS import override — fragile, verified currently correct at runtime.
  Heal disagreement too: live_adapter HEAL_EFFECTS={108} vs battle_solver HEAL_EFFECT_IDS={81,108,143}.
- `state_add` 950: durations {1:1571, -1:1526, 2:1081, 3:222, 0:222, 4:158...}, 786 distinct state ids.
  `state_remove` 951: 388 distinct state ids. No state physics in env — blocks poison-status claims.
Agents `ses_da487033dffeLtxJPj13GK86r5` (reviewer) + `ses_da4870338ffenAzHSButpAbfe3` (w2 names) re-dispatched
after both predecessors died `Free usage limit reached` with no output.

### Reviewer FAIL on ba65c96 (ses_da487033dffeLtxJPj13GK86r5) — routed to w2 worker
BLOCKER 1: `live_adapter.py:363-373,399,437-438` sets `triggered_start_of_turn` unconditionally and ranks by
`damage+triggered` (`:224`) while zeroing instant damage only under `mech_tables` → `mech_tables=False` enemy
poison ranks 2x (3.5→7.0), **29 monster kits reorder** vs main (5186 11+11 beats 5184 15.5). Breaks bit-identical claim.
Fix: gate set+rank on `mech_tables` on enemy path (player path `:411-422` already correct).
BLOCKER 2: `live_adapter.py:214,362,415` + `:289-303` + `env.py:671-675,1004-1008` discard `tb[2]`; armed duration
= mechanic max over all effects. **12/372 pure-TB levels mismatch** durations (1691: TB1 vs 2; 4615: TB3 vs 4).
Fix: pure-TB row duration = TB effect duration. Non-blocking: no mixed-row test, sequential path untested (manual 2 ticks ok),
ablation assert by-construction only. Backfill join verified sound (0 order dups over 21656, positional, missing→[] safe).
Fix folded into running `w2-actor-name-resolution` worker (same file, sequential) — write-set expanded to the two mech test files.

### w2 landed: agent/w2-actor-name-resolution @ 4ccb5d6 (on ba65c96)
Suite 109 passed + 91 subtests, 1 pre-existing test_env_rules float32 failure. env.py untouched.
Diff vs ba65c96: live_adapter.py +110/-18ish, test_env_mechanics +96, test_live_adapter_mech +125,
test_live_adapter_names +192. Worktree clean.
Blocker1 closed: triggered gated on mech_tables both paths; 5184(15.5) precedes 5186(11.0);
dict-identical to main algorithm asserted over [5186,5184],[66],[219],combined.
Blocker2 closed: pure-TB duration = tb[2] when mech on (off keeps main max); all 12 mismatch levels asserted;
env tick-count via 1691 = exactly one 12-dmg tick.
Deviation (verified by worker, supersedes my earlier note): id2960 EN name is 'Kanniball Andchain' in
dataset_v2/graph/cache — 'Kanniball Ebil' exists nowhere; alias deliberately not invented. FR 'Kanniboul Ebil'→2960 tested.
load_graph() now 4-tuple; sole in-repo caller claimed updated — reviewer checking repo-wide callers.
Reviewer ses (new dispatch) over ba65c96..4ccb5d6 + blocker re-verification.

### Reviewer PASS on 4ccb5d6 (ses_da47a00cfffeXVA3Q7FGxI37gG)
Merge-base = ba65c96 (main 84ef07c already merged w1). B1+B2 closed verified. English map untouched,
load_graph 4-tuple sole caller updated, degradation scoped. Non-blocking residuals:
- `tools/opponent_lofo.py:92,122` still reads `adapter.name_to_id` directly → French names give monster_id 0 there.
  Dispatched `w3-lofo-names` (ses_da476faa0ffe5WXyolxl1b4NEK) off 4ccb5d6, write-set tools/opponent_lofo.py + new test.
- test_live_adapter_names.py:57-60 rows_fr==rows_en tautology (real coverage in build/resolve tests).
Integrate dispatched (ses_da476faa2fferscwQbWyX7cnJr): merge 4ccb5d6 → main, preserve dirty scratchpad + combat_grid.stale deletions.
Next wave after integrate: w4 TE channel (env+live_adapter), then w5 steal vocab (mechanics+live_adapter) — sequential, overlapping files.

### w3 PASS + w4 TE dispatched
Reviewer PASS on e78b22b (ses_da474e79bffeTHbFQzVrZ9F8Ad): zero name_to_id in opponent_lofo (docstring only),
resolver normalization sound, hp0 nearest-0 verified (Arakne 52/246→246). Non-blocking: Bouftou "lowest id"
phrasing is example-specific.
w2 integrate (ses_da476faa2fferscwQbWyX7cnJr) still pending at last report.
w4-te-triggered-damage dispatched off e78b22b: pure-TE (10 spells/66 levels, vector 282/1406/100 TE dur3 1d5),
mirror TB contract. Next after w4: w5 steal vocab.

### Integration state
main now `206e3f1` = merge of agent/w2-actor-name-resolution (4ccb5d6) on top of 84ef07c (w1 merge).
w3-lofo (e78b22b) and w4-te (0c333e1) not yet merged; stack order w3 then w4.
### w4 TE done @ 0c333e1, reviewer ses_da468d460ffe6Ne48d6N2T0joS
Design: parallel timers dot_eot_rounds/dot_eot_damage (TB cast cannot overwrite live TE timer).
142 passed, 1 pre-existing float32 failure. Deviation: 0 shipped TE duration mismatches (sweep),
armed-duration test synthetic; extract untouched.

### w4 PASS; integrate w3+w4 dispatched; w5 steal dispatched
Reviewer PASS on 0c333e1 (ses_da468d460ffe6Ne48d6N2T0joS): placement parity, cross-fire separate timers,
43 pure-TE levels/0 duration mismatches verified, scope clean.
Integrate (ses_da465b210ffeK5EO5rcHvbBLKu): merge e78b22b then 0c333e1 → main; preserve user dirty files
(scratchpad, grid_*.py, live_policy.py, test_grid_train.py, combat_grid.stale deletions).
w5-steal-vocab (ses_da465b20dffeobC397jFGWMvze) off 0c333e1: classify 82/91-95 as damage (no KINDS width change),
fix base EFFECT_ELEMENT rotation, 1200 investigate-or-document, heal-set alignment {108} vs {81,108,143}.

### w5 steal done @ 7ce0a41, reviewer ses_da45eee06ffezwZJsi3LM3JFYm
Classify 82/91-95→damage (KINDS unchanged, heal-back residual). Base EFFECT_ELEMENT rotation fixed.
HEAL_EFFECTS={81,108,143}. 1200 excluded+pinned (210 spells/380 levels/97 monsters, caster-dependent).
Legacy quantified: 82→11 levels/2 spells (886,7239); heal 97 levels/86 rows; pure-TB 372→377.
Integrate w3+w4: staging integration/wave-w3w4 83f5ff3+7d0ce3f, suite relaunched after restart kill at 34%.

### w5 PASS (ses_da45eee06ffezwZJsi3LM3JFYm)
No blockers. KINDS byte-identical; base map + heal verified raw; 1200 exclusion verified (210/380/97).
Residual: exhaustive old-vs-new row-diff test would pin legacy harder (only 202/1006 spot-check).
### w6 mixed split grounded + dispatched
Normal mixed: I+TB 119 levels/38 spells/42 monsters (bosses Ougah, Kanniboul Ebil, Réplique du Ougah,
Trancharnier, Kabahal); I+TE 15 levels; TB+TE same level 0. TB partitions uniform-duration in shipped data.
w6 off 7ce0a41: partition by trigger under mech_tables only; legacy lumped path unchanged by construction.

### w3+w4 integrated → main 7d0ce3f
Merges 83f5ff3 (w3) + 7d0ce3f (w4) via staging integration/wave-w3w4, FF main, staging deleted,
w3/w4 worktrees pruned. Full combat suite: 751 passed, 8 skipped, 141 subtests, 1 pre-existing float32 failure.
Root dirty entries byte-identical before/after (scratchpad, grid_*, live_policy, test_grid_train, stale deletions).
Integrate w5 dispatched (ses_da45bd08affehVuk4I0ji8neXx) off 7ce0a41; w6 running parallel in own worktree.

### w5 integrated → main ea8c21e
FF 7d0ce3f→ea8c21e via integration/wave-w5 (deleted). Full suite 765 passed, 8 skipped, 158 subtests,
1 pre-existing float32 failure. User-dirty diff sha256 unchanged 70312f73…; w6 worktree untouched.

### w6 done @ c51957b, reviewer ses_da455d289ffeKjMyqeJxujc4T6
Partition by trigger under mech_tables only; env untouched. 134 mixed normal levels, 131 split,
3 fallback (TB dur=-1: 21720/4107, 32851+32853/7705). Legacy diff zero (46 mixed spells ref1/200).
Cross-partition element residual 22/131 pinned. Suite 163 passed + pre-existing float32 failure.

### w6 PASS (ses_da455d289ffeKjMyqeJxujc4T6); integrate + state scout dispatched
Reviewer PASS, no blockers: pure/legacy proofs independent, counts raw-verified (134=119+15, 131 split,
3 fallback), env both-arm code-verified. Non-blocking: no sequential mixed e2e, no env cross-element-resist e2e.
Integrate w6 (ses_da4528a7cffe3chbdCxOcSWM5y); state-semantics scout (ses_da4528a7affeGOhfwee0A2cNcJ):
950 applied states × flags, semantics evidence table before any state worker spec.

### State scout verdict (ses_da4528a7affeGOhfwee0A2cNcJ) — strict evidence table
950: 4823 rows/786 states; 951: 2229/388; 952: 98/7 (mislabelled state_add in mechanics.py:84,119-120,327).
class_SpellStates = id+name+3 booleans only (PSC 7 true, PF 9, CRIT 36); 751/786 applied states all-false.
SUPPORTED: flag-only marker; 951 removes by id. UNSUPPORTED: PF turn-skip, PSC cast-block, crit-only-from-crit
(contradicted: 580 normal vs 184 crit rows for CRIT states), duration expiry tick, -1 permanent, stacking rule.
Duration text corroboration only 38/749 FR descriptions. No per-state payload table exists in recon.
Monster reach 950: 468 monsters/84 boss rows; 951: 110/30.
→ w7-state-carriage dispatched off c51957b at evidence scope: fix 952→other, carry state id+duration
physics-only (STATE_TABLES distinct from MECH_TABLES, observe unchanged), store/remove-by-id, NO gating.
Modelling choices flagged: single scalar slot overwrite, -1 verbatim, turn-start decrement mirroring dot.

### w6 integrated → main ae595c1
FF ea8c21e→ae595c1 via integration/wave-w6 (deleted). Full suite 772 passed, 8 skipped, 166 subtests,
1 pre-existing float32 failure. Dirty sha drift explained: orchestrator scratchpad appends only.

### w7 done @ 6a6f763, reviewer ses_da448b757ffeF5coXEtr7Lq8N5
952→other both paths; state id/duration carriage, scalar slot overwrite, remove-then-add within cast,
-1 verbatim, turn-start decrement. Vectors: 851/4721 (950 st12 d2), 852/4726 (951 rm12), 2987/19189 (951 rm105→950 add106 d-1).
Suite 186 passed + pre-existing float32 failure.

### w7 PASS (ses_da448b757ffeF5coXEtr7Lq8N5); integrate dispatched
No blockers. Non-blocking: (a) env.py:726 comment overclaims shipped remove-first order — raw: 28/387 both-row
levels add-before-remove same-id, ~3 effective inversions (22113, 44091, 33101) — fix comment next env wave.
(b) ally-targeted 950 dropped by landed gate (spell-level ally only 70/2662 levels; per-effect 'a' mask 1331 rows unmodelled env-wide).
Integrate w7 (ses_da4472824ffe4NDg4J5G79DUcp) → main ae595c1 base.
Deferred queue: env comment fix rides next env wave; glyph/summon/teleport/swap scoping; pack regeneration with mech tables.

### w7 integrated → main 6d7fc14
FF ae595c1→6d7fc14 via integration/wave-w7 (deleted). Suite 795 passed, 8 skipped, 173 subtests,
1 pre-existing float32 failure. Dirty sha identical before/after (d7f38ca2…).
Stack in main: w1 TB ba65c96, w2 names 4ccb5d6, w3 lofo e78b22b, w4 TE 0c333e1, w5 steal 7ce0a41,
w6 mixed c51957b, w7 state 6a6f763.
Final full-range reviewer (ses_da44213afffe3Q9zx9xmmCQISr) + glyph/summon/swap/teleport scout
(ses_da44213adffepltS8jgvAe41DB) dispatched.
Open after stack: glyph/summon/teleport/swap/carry physics; state gating (unsupported evidence);
env.py:726 comment wording; stealth heal-back; 1200 caster-dependent; pack regen + retraining + paired eval NOT done.

### Glyph/summon/swap/teleport scout (ses_da44213adffepltS8jgvAe41DB)
Rank: summon completion > teleport > glyph/trap > swap > carry.
Summon: env pool physics EXISTS (SUMMON_TABLES) but live_adapter emits none → live path never summons.
181:2080 rows/393 spells, 1011:149; diceNum=species (542 distinct, 100% in Monsters), diceSide=grade 1-6.
Bodies-vs-choice UNSUPPORTED; cap/turn-order UNSUPPORTED (env cap=team HP invented).
Glyph 401/1091/400: diceNum=ref spellId 100%; zone decode UNSUPPORTED → env physics blocked.
Teleport 4: caster→target cell SUPPORTED (diceNum=range 319/319); env dist semantics unsupported.
Swap 8: text only, no magnitude. Carry 50: 9 rows, 0 boss reach.
Retention slice (zero invention): slot has_mechanic + _CONDITION_KINDS drop glyph/teleport/swap spells
(6+13+20 boss/mini species). → w8-kind-retention dispatched off 6d7fc14.

### FINAL full-range review PASS (ses_da44213afffe3Q9zx9xmmCQISr) over 8e48b49..6d7fc14
No blockers. Cross-slice simultaneous cast verified (instant+TB+TE+state disjoint). Stack files=10.
Non-blocking residuals: own-loader EN-only readers tools/augment_enemy_kits.py:101,
tools/build_empirical_kits.py:57,83; spell339 tick AP/MP duration yields to TB duration;
91 text-fallthrough damage ids unpriced by detector (pre-existing).
Completion gate for w1-w7 stack: PASS (integrate @6d7fc14 suite 795p/1 pre-existing float32; reviewer PASS).
Open queue: w8 retention (running), w9 summon-live emission, lofo-style fixes for augment/empirical tools,
glyph/teleport/swap env physics blocked (no geometry), pack regen + retraining + paired eval NOT done.

### w8 PASS (ses_da43a8484ffegtgk9R91qFIGgT); integrate dispatched
No blockers, no phantom pricing (positional ids in neither damage nor heal sets).
Counts reconciled: glyph 7, teleport 17, swap 32 species newly retained (boss∪mini first-levels).
Integrate w8 (ses_da4384d80ffex4nWRBbqswTGF1) 36024c3→main 6d7fc14. w9 summon-live stacked above, running.
