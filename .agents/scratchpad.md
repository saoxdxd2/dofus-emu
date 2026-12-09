# Goal (verbatim requests)
- "Improve Dofus Touch combat fidelity to match in-game mechanics" / "train policies to beat every boss and every mob on every class (no cheating)" via max-stats curriculum reduced slowly to low stats.
- "lets continue and finish all the bosses no mather how complexe they are to simulate"
- "use agents and fix all Mechanics still missing physics and geometry no mather how complexe it is or ho many agents to use"
- Next training runs land on Kaggle GPU/TPU; local prep must be complete first.

Start SHA (wave-w37): f8cf818467559887a8bb6af0ac4b1de0eda49290 (local main, NOT pushed)

## Waves
- w37-integrate-mech-stack (ses_da353f933ffe5IYyNnLIbNzhSu, RUNNING): merge 12 PASS branches
  w20→w23→w26→w28→w27→w30→w31→w21→w22→w25→w29→w32 onto main@f8cf818 in staging worktree
  (.worktrees/integration-mech-stack, integration/wave-mech-stack @a91d009), one chunked per-file pytest, then FF main.
- Post-w37 queue: integrate w33/w34/w35/w36 (expect env/mechanics/live_adapter overlap; w34 heuristic;
  w33 touches build_dataset/generate_encounters) then re-review fused env diffs.
- Reviewers dispatched (read-only, 1 targeted pytest each): w33@221ce93, w35@19dc410, w36@cafb544.
- Scouts dispatched (read-only inventory, feeds wave plan):
  - sc-f2-summons (invocation effects)
  - sc-f2-zones (glyph/trap/bomb/aura/marks)
  - sc-f2-states (state engine depth: shields/stack/drain/retaliate/death cleanup)
  - sc-f2-travel (teleport/swap/carry/directional/wall/push-pull damage)
  - sc-f2-monster-ai (monster/boss AI fit + boss_mechanics coverage)
  - sc-f2-weapons (weapon attacks + turn-boundary triggers/passives/relais)

## Landed, awaiting integration (one targeted pytest each, all green)
- w35-timers-dispel-clamp@19dc410: 1075 cut / 406 /132 dispel / 781-782 clamp / 1044 immunity /
  1035-1045 cooldown via spell_ids / steal heal-back 50% post-resist (82/91-95; 1207 unpriced) / HoT ticks;
  9+parry deferred. env presence-gated timer family.
- w36-exec-siblings@cafb544: 793/2160/2953 inline; 1017 inverted → spell_self_damage(_elem)/self_heal
  applied to caster in env; 2873 skipped+counted (needs grid symmetry).
- w34-buff-valuation@92190aa: heuristic buff EV (ap/mp/power/range/shield/resist), ally-target fix,
  buff-first sequencing, anti-spam. NEEDS adapter column emission (spell_buff_*) to fire live.
- w33-grid-core@221ce93: grid_arenas.py NEW (32-map pool), presence-gated grid cast legality
  (BFS dist/static LoS/line/diag), BFS-step movement + grid push slide, cell/arena_id emit, --grid off default.
  Deferred: destination-cell action head, dynamic actor LoS, AoE zones, teleport/swap/carry, 2873 symmetry.

## Decisions
- Geometry v2 = presence-gated real-map grid (reuse battle_solver grid/LoS/BFS); legacy pairwise bit-identical until cutover.
- mech_tables=false legacy outputs stay bit-identical; new mechanics are physics-only gated (SELF_TABLES etc.).
- Production 49-wide checkpoints = DELETE-AFTER-RETRAIN; live plan_value binding still legacy width.
- PYTEST BUDGET (user rule): workers=1 targeted invocation; integrator=1 chunked per-file pass; no reruns/spam/xdist.
- Only orchestrator spawns subagents; zero-lock worktrees; never force-push; no merge/push without paired eval gates.

## Game-changing gaps (to resolve before Kaggle training) — scout-fed, ordered
1. Dynamic actors: summons/invocations (fixed slots today; fights grow 3v2→3v5; needs spawn/death machinery + grid cells + summoner team logic).
2. Destination-cell action heads (policy must emit cells; model/train/plan_value surgery — Wave 0 hot contract).
3. Cell-space zone objects: glyphs/traps/bombs/auras trigger physics (26% boss dmg zoned; env hits one target).
4. Monster/boss AI fit (heuristic is Piwi-shaped; per-monster spell weights/targeting threshold data expected).
5. Dynamic actor LoS blocking; teleport/swap/carry; 2873 symmetry (grid wave 2).
6. States depth: shields, stacking caps, death cleanup, source-side removal (w35 partial).
7. Emission wave: register w34 buff columns / w35 physics columns / w36 self-damage / grid cells into build_dataset+generate_encounters; mech-width checkpoint retrain via padder; replay re-baseline.

## Open items
- w37 result; then w33-w36 integration; then scouts→wave plan (env.py split into modules as Wave 0 to enable parallel mechanics workers).
- Paired eval gates before any production claim (per-class/per-boss arms, win/loss/undecided, mcnemar, CI95).
- Replay re-baseline (tools/sim_parity_batch.py → /tmp/opencode/) after integrations; regenerate mech packs (--mech-tables, --grid for boss).
- Phase-1 pilot (one class max-stat, 49→69 padder) before Kaggle GPU/TPU curriculum runs.
## PYTEST OPTIMIZATION (current task, verbatim: "help me optimize pytest" x2)
Start SHA: 2424faaea79f854d98f60a48386040656586ac9a

### Measured baselines (local .venv, Python 3.14.10, pytest 9.2.0)
- gate --skip-regression: 292.7s wall / 111 suites / 834.4s subprocess sum / jobs=4 (baseline json /tmp/opencode/gate-baseline.json)
- bare pytest: 1847 tests, collection alone 10.6s; import profile: ai/test_capability_head.py 4.25s (top-level torch 3.0s), combat/test_board_pca_stream.py 2.89s (numba via battle_solver/grid_dataset), rest 3.25s
- one trivial suite = 2.35s wall of which 0.22s is the test => ~2.1s per-subprocess startup x 111 = ~230s of the 834s
- 77/111 suites <5s (112s sum); 34 suites >=5s (722s sum); top 3 = 338s (generate_encounters 120s timeout, live_adapter_mech 120s timeout, env_rules 98s float32-parity fail)
- gate.py:335 sets PYTHONDONTWRITEBYTECODE=1 => every subprocess recompiles every module; disabling saves ~17% on an import benchmark; __pycache__ is already gitignored (.gitignore:83)
- pytest-xdist 3.8.0 installed locally for benchmarking only; full-suite -n 4 runs died under memory pressure (torch+jax workers). Respect existing PYTEST BUDGET RULE: workers do ONE targeted file invocation, no full suites, no xdist.

### Wave P0 (disjoint write-sets)
- w-p0-gate-startup: dofus-network/tools/gate.py only
- w-p0-lazy-torch: dofus-network/ai/test_capability_head.py only
- w-p0-config: pytest.ini + requirements-gate.txt only

### Constraints
- No global xdist enable (OOM). xdist may be installed as opt-in only.
- Preserve gate semantics: per-suite timeout, parallel-failure retry, --json shape, --only/--training/--strict.
- CI Python 3.11 has no torch/jax (requirements-gate.txt); local 3.14 has both. Verify both paths.
