# PPO trainer (`combat/encounter/train.py`)

Self-play PPO over the vectorised encounter env: cheap episodes, short
fights, and a calibrated win probability as the target quantity. The value
head trains on the same rollouts that produce the policy, so it is
evaluated on the distribution the policy actually creates. This script is
also the Kaggle entry point; it shards across every local JAX device with
`pmap` (two T4s or eight TPU chips) and falls back to one device for CPU
smokes.

## Key symbols

| Symbol | Location (`dofus-network/combat/encounter/`) |
|---|---|
| `train(args)` — the training loop | `train.py:3588` |
| `main(argv)` — CLI | `train.py:4548` |
| `make_rollout(cfg, length, opponent, ...)` | `train.py:2061` |
| `prepare_batch(traj, cfg, pbrs, gae_lambda, gather_active)` | `train.py:3317` |
| `make_loss(cfg, ent_coef, token_model)` | `train.py:3516` |
| `_resolve_unified_collector(args, sequential, pbrs)` | `train.py:1599` |
| `UNIFIED_DEFAULT_HORIZON = 256` | `train.py:1596` |
| `load_encounters(path, samples)` | `train.py:559` |
| `_pbrs_gae_returns(...)` — PBRS GAE recursion | `train.py:3101` |
| `adam_init` / `adam_update` (lr default 3e-4) | `train.py:493` / `:497` |
| `_policy_logits` / `_token_policy_logits` | `train.py:303` / `:368` |
| A/B twin: `head_to_head.make_rollout` | `head_to_head.py:46` |

## Call flow

1. `load_encounters` reads the `.npz` (tables + spec; `--samples` takes the
   tail of the corpus).
2. `train()` builds `Config` from parser args (`max_rounds=args.max_rounds`,
   default 60), warms or resumes params (`--init`), then per iteration:
   `make_rollout` (scan of `observe → action_masks → logits →
   sample_actions → step`) → `prepare_batch` (flatten, returns) →
   `make_loss` (PPO step) → `adam_update`.
3. `--opponent` picks the rival side: `heuristic` (scripted), `random`,
   `self` (self-play), `empirical` (per-monster harvested kits,
   `opponent_empirical.py`, lazily imported because it needs jax).
4. Eval every `--eval-every` iters against the scripted line on
   `--eval-boards-mid` boards; `--stop-all-mobs-beaten` /
   `--patience-evals` / `--max-minutes` bound the run.

## The loss (`make_loss`, `train.py:3516`)

- Logits from `model.forward` (legacy MLP) or `model2.forward` +
  `model2.tokens_from_batch` (`--token-model`); both emit the same head
  contract, and `model.factor_logp` turns them into `logp`/`entropy`.
- Advantage: `adv = ret - value`, mean/var normalized over `valid` rows
  (`var + 1e-6`).
- Policy gradient: ratio clipped to `[0.8, 1.2]`, min-form PPO, masked to
  `actor_mask & valid`.
- Total: `pg + 0.5 * vf - ent_coef * entropy` (`--ent-coef` default 0.01).
- Dest factor joins only when `cfg.dest_cell` AND the batch carries
  `dest`/`dest_mask` AND params carry the head — a legacy batch scores the
  byte-identical legacy loss.

## Returns: legacy vs PBRS vs unified collector

- **Flag OFF (default)** — returns are the legacy terminal broadcast from
  `shaped_terminal_reward`, bit-identical for every trajectory.
- **`--pbrs`** — returns are `_pbrs_gae_returns` computed pre-flatten:
  GAE lambda is mandatory in [0.90, 0.95] (`--gae-lambda` default 0.95;
  lambda=1 Monte-Carlo would telescope the shaping away into a constant
  `-Phi(s_0)` offset), boundary-only discount keyed on `sequential_casts`.
  The recursion runs over ACTIVE LEARNED steps only — intervening enemy
  micro-steps fold into the preceding learned transition.
- **`--unified-collector`** (with `--rollout-horizon`, default 256) —
  requires `--sequential` AND `--pbrs` (team mode is refused in v1: a team
  step is a whole team turn, so the per-micro flip/absorb accounting does
  not apply, and the legacy MC broadcast has no per-segment slot).
  `seg_term` stamps replace the shaped winner broadcast as `terminal_ret`;
  stamp keys are excluded from the flat batch.
- **`--gather-active`** — after `ret` is computed, every per-row leaf is
  gathered by `valid = ~done_before & learned` into dense rows.
  Semantics-identical, NOT bit-identical (masked reductions sum over
  `N_valid` rows: float32 reassociation only).

## CLI surface (verified flags)

`--data` (required npz), `--allies`/`--enemies`/`--spells`, `--samples`,
`--iters` (100), `--epochs` (2), `--lr` (3e-4), `--seed` (1), `--out`
(default `models/encounter_selfplay.pkl`), `--ent-coef` (0.01),
`--minibatch`, `--sequential`, `--absorb-forced-pass`, `--dest-cell`,
`--token-model`, `--pbrs`, `--gae-lambda` (0.95), `--gather-active`,
`--unified-collector`, `--rollout-horizon`, `--stochastic-damage`,
`--max-rounds` (60), `--opponent` (heuristic/random/self/empirical),
`--empirical-kits`, `--blind`, `--init`, `--eval-every` (5),
`--eval-boards-mid` (256), `--eval-greedy`/`--no-eval-greedy`,
`--save-every` (100), `--report-json`, `--mob-weights-json`,
`--oversample-*`, `--devices`, `--stop-all-mobs-beaten`, `--patience-evals`,
`--max-minutes`.

Smoke run (from `dofus-network/`):

```bash
python -m combat.encounter.train --data <encounters.npz> --samples 64 \
    --iters 20 --out models/encounter_selfplay.pkl
```

`--samples` is the only knob that should change between a laptop smoke and
a full run (`train.py` module docstring).

## Invariants

- Every feature flag defaults OFF and its OFF path is byte-identical to the
  legacy code path (flag gates resolve explicit-arg > cfg attr > False).
- `Config` is frozen — rollout knobs (`gather_active`, `pbrs`, `unified`)
  are threaded explicitly through `make_rollout`/`prepare_batch`, never via
  cfg fields alone.
- Round cap 60 at the parser default; explicit overrides still win
  (see `AGENTS.md` invariant 3).
- Baseline cache (`_baseline_cache_key`) includes the requested AND
  resolved opponent choices + empirical-kits identity, so cross-config rows
  cannot be served silently.
- Host memory: `_release_host_memory` (gc + malloc_trim) between phases,
  pinned by `test_train_hygiene.py`.

## Test suites

`test_unified_collector.py` (S0 red-first pins: tray-vs-step key-set
equality, static-key invariance, golden rollout sha256/1e-6 slices, reset
trays), `test_pbrs.py` (telescope proof, discount modes),
`test_padback.py`, `test_gatherbucket.py`, `test_gatheractive.py`,
`test_train_hygiene.py`, `test_destcell_wiring.py`,
`test_forcedpasswire.py`, `test_train_warmstart.py` (heavy — run via
`tools/run_pytest_heavy.sh`), `test_tokens.py` (token loss path).

## Known gaps (code-verified)

- Unified collector v1 is sequential+PBRS only; team-mode runs refuse the
  flag with a `ValueError` naming both required flags
  (`_resolve_unified_collector`).
- `--gather-active` changes reduction order (float32 reassociation), so pin
  suites compare semantics, not bytes, under that flag.
- Stochastic damage needs `spell_dmg_min`/`spell_dmg_max` tables in the
  corpus (`require_stochastic_tables`, `train.py:635`) — legacy packs
  without them cannot enable `--stochastic-damage`.
