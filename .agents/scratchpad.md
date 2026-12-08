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
