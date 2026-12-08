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
