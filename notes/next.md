# Replan — 2026-12-08 (supersedes the flat-PPO encounter plan)

User constraints, locked: per-class training is fine; ALWAYS warm-start from the
current production model (`models/encounter_selfplay.pkl` → `init_params.pkl`);
conditioned stops, not fixed iteration counts; per-fight autopsies to find where
the policy never wins; boss mechanics need counters, not more iterations.

## Measured basis (why the old plan was replaced)

- Flat PPO: 36.3% → 37.2% over 31 iters vs 39.3% heuristic baseline; ~47 s/iter,
  ~94 min/class → ~25 h for 16 classes (unrunnable in one Kaggle session).
- Batch diagnostics: only ~4% of collected steps are valid learning rows;
  84–93% of every rollout is post-fight padding; entropy collapses on small data.
- First autopsy (production model, sram_real, 1024 boards incl. bosses):
  win 35.3%, draw 5.3%; **68/187 mobs never beaten, 46 of them bosses**.
  Failure shapes: (a) timeout with enemy HP ~1.0 = sustain wall
  (e.g. Spimushuaia the Traveller, 23 rounds, Fire heal+steal);
  (b) dead in 3–5 rounds = burst (Nebuchadnezzar, AP-drain states);
  (c) enemy HP ~0.06–0.3 = nearly winning (Nipul 0.06) = play-quality, not mechanics.
  Loss-correlated mechanics: pushback (0.13 vs 0.56), teleports (0.11),
  damage reduction (0.15), spell reflect (0.18), summons, invisibility.
  Caveat: most bosses appear on ~1 board in these sets → per-boss verdicts
  need focused packs, not single boards.

## The plan

Phase 0 — done: live 1.75.0-live static snapshot (Bellaphone id 21, 7,811 spells);
80 tier sets (16 classes × 5 tiers, same boards across tiers, bosses at real);
ladder entry (advance only when every mob on the tier is beaten, 2 attempts,
then STUCK); per-mob win gates via `--report-json`; conditioned stops
(`--stop-all-mobs-beaten`, `--patience-evals 3`, `--max-minutes 25`);
resource instrumentation ([env]/[res]/[compare]); `tools/fight_autopsy.py`.

Phase 1 — run the ladder, autopsy-driven:
1. DONE: chunked early-exit rollout (single-device): sim 120–160 steps of 480
   (was 84–93% padding), same valid-row counts, semantics unchanged.
2. RUNNING: kernel pushed 2026-12-08 ~01:45Z, RUNNING at ~8s; per-class ladder
   from production warm-start; conditioned stops end tiers early on gate pass.
3. After every class/tier: `fight_autopsy.py` on the tier set → the exact mobs
   blocking advancement and their failure shape (sustain / burst / near-win).
4. Focused boss packs for the blockers: K boards per never-beaten boss
   (varied group compositions) instead of ~1 board per boss, so the per-mob
   gate is meaningful and the mechanic is seen repeatedly.

Phase 2 — mechanics, only where autopsy proves a wall:
1. Env fidelity for the top wall mechanics (sustain already modelled via
   `spell_heal`; states/invulnerability/reflect/summons/pushback need the
   mechanic columns verified against live fights before trusting sim wins).
   A boss whose invulnerability condition is not modelled cannot be beaten
   in sim no matter the training — and sim wins would not transfer live.
2. Counter-mechanic behaviour emerges from focused packs + correct env;
   if a boss needs a literal condition (vulnerability window, kill-order,
   positioning), add the mechanic flag to observations so the condition is
   representable. That is the shared-metadata trunk: monster/spell/mechanic
   embeddings + per-class heads. It changes the obs contract, so production
   warm-start transfers only where shapes allow — decided at that point,
   not before.
3. Live validation stays the final gate: shadow eval ≥ heuristic, then
   matched live A/B; user fights remain reference data for mechanics.

## Push state

Dataset `tajdinenizar/dofusfarm-encounters-gen` = 80 tier sets + init (ready).
Kernel deleted after >5 s queue (user rule). Relaunch:
`cd dofus-network && kaggle kernels push -p kaggle/encounter_training`
(current version RUNNING as of 2026-12-08 ~01:45Z).
Local reference host: 8 cpu / 7,714 MiB / no GPU → training stays on Kaggle.
