# AGENTS.md — `dofus-network/combat/`

Operating instructions for agents working in the combat package. The learned
fight core lives in `combat/encounter/` (vectorised Markov env, damage
pricing, PPO trainer, two policy networks); module docs live in
`../../docs/combat/` (env, mechanics, pricing, train, model). Read those
before editing anything here.

## Setup

- Python: the repo runtime. `gate.sh` (repo root) resolves, in order:
  `runtimes/python/bin/python3`, `.venv/bin/python`, `venv/bin/python`,
  `python/bin/python3`, then PATH (`python3`/`python`).
- The encounter package runs on either backend: `combat/encounter/backend.py`
  exports `XP`/`Array` — jax when importable, numpy otherwise. The installed
  3.11 interpreter ships no jax; do not add module-scope `import jax` to
  modules that must stay importable there (see `train.py`'s guarded import).
- `data/maps` is gitignored (2,697 files, main checkout only). A fresh linked
  worktree has none; `tools/run_pytest_heavy.sh` and `tools/gate.py` symlink
  it in from `$DOFUS_MAPS_DIR` or the main checkout automatically.

## Test commands (verified)

From `dofus-network/`:

```bash
tools/run_pytest_heavy.sh combat/test_env_mechanics.py -q      # heavy, flock-serialized
tools/run_pytest_heavy.sh combat/test_mech_net.py combat/test_grid_train.py -q
tools/run_pytest_heavy.sh combat/test_tackle.py combat/test_cap60.py -q   # light, no lock
```

`run_pytest_heavy.sh` takes an exclusive `flock` on
`/tmp/opencode/pytest-heavy.lock` when any argument substring-names a heavy
suite (`test_env_mechanics`, `test_live_adapter_mech`,
`test_generate_encounters`, `test_train_warmstart`, `test_mech_net`,
`test_grid_train`) and holds it for the whole run. Never parallelize heavy
suites yourself (no xdist, no background `&`). It setdefaults
`JAX_PLATFORMS=cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
`OMP_NUM_THREADS=2`, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`.

From the repo root, the green light:

```bash
./gate.sh                 # local gate; JAX/Kaggle training suites skipped
./gate.sh --only combat   # suites whose path matches "combat"
./gate.sh --training      # include the training suites
```

Every argument passes through to `dofus-network/tools/gate.py`.
`ADVISORY_SUITES` (`test_combat_integrity.py`,
`test_effect_id_hardcodes.py`) run but do not set the exit status;
`TRAINING_SUITES` (`test_duel_value`, `test_env_mechanics`,
`test_grid_model`, `test_grid_train`, `test_mech_net`,
`test_strike_economy`, `tools/test_distill_beam.py`) are local witnesses
restored by `--training`.

Smoke-train the PPO path after touching `train.py`/`model*.py`/`env.py`:

```bash
cd dofus-network
python -m combat.encounter.train --data <encounters.npz> --samples 64 \
    --iters 20 --out models/encounter_selfplay.pkl
```

Corpora come from `python -m combat.encounter.build_dataset --out <path>
.npz ...` (see `docs/combat/pricing.md` and `docs/combat/env.md`).

## Hard invariants

1. **Enemy stats are fetched, never scaled.** Monster HP, AP, MP, level and
   the five resistances come from `data/cache/monsters_full.json` grades
   (`build_dataset.py` module docstring). In regime mode enemy slots keep
   their grade's real `wisdom`/`pa_dodge`/`pm_dodge` and 0.0 on player-only
   fields — never regime-inflated values (`CARRIED_SPEC_KEYS` comment,
   `build_dataset.py:99-109`; pinned by `test_stats_defaults42.py`). The
   monster→spell-id mapping is deliberately absent; enemy attack *shape* is
   modelled (melee/ranged/heavy/long lines scaled by grade level) and live
   fights remain the authority.
2. **Declared default stats.** `DEFAULT_REGIME` (`build_dataset.py:73`) is
   the user-declared sheet verbatim: hp 4500, AP 12 / MP 6, power 150,
   res 35, primary fold `element` 1500 (x17.5 on the sampled element via
   `folded_power_row`, x2.5 scalar power elsewhere), plus carried fields.
   `regime=None` (legacy) must stay bit-identical — `_resolve_regime`
   refuses unknown names; only `"default"` or a partial mapping merged over
   `DEFAULT_REGIME` is legal.
3. **Round cap 60.** `Config.max_rounds = 60` (`env.py:179`), the
   `--max-rounds` parser default (`train.py:4481`) and both explicit entry
   argv sites (`tools/build_encounter_training.py:624,793`) pin the same
   value. Beyond 60 rounds a fight is hanging/stalling; erosion + damage
   must conclude. An explicit `--max-rounds 24` override still wins.
   Pinned by `test_cap60.py`.
4. **LEGACY_SHA256 pin discipline.** `test_stats_defaults42.py:127` hashes
   every array's key/dtype/shape/bytes of the legacy `build(8, 5)` pack
   (`LEGACY_SHA256 = 63d53a2c...`); `test_bestelemheal.py:429` carries
   `BD_BASE_LEGACY_SHA256` for the build_dataset baseline. Re-baselining a
   pin is only allowed when the diff is purely additive emission keys AND
   A/B-verified (stash the diff, hash base and head, show bit-identity).
   Never edit a pin to make a behaviour change pass.
5. **Presence-gated tables.** New `spell_*` table columns register as zeros
   and gate by presence in `step`/`observe`; a corpus predating them must
   play bit-for-bit as before (`MECH_TABLES`/kill-gate comments, `env.py`).
   An absent column and a zero column mean the same thing to the env, so
   register zeros rather than omitting keys the builders cannot emit yet.
6. **Touch player resist cap 35%.** `MAX_PLAYER_RESIST = 35.0`
   (`env.py:4718`), applied by `_cap_player_resist` to team-0 actors only.
   The PC script's 50 at L87093 is superseded by the live Touch rule.
7. **Kind order is append-only.** `mechanics.KINDS` (`mechanics.py:41`):
   "never renumber, append" — it is the feature layout.

## Where things live

| Path | Role |
|---|---|
| `combat/encounter/env.py` | Vectorised fight Markov chain: `Config`, `initial_state`, `step`, `observe`, `action_masks`, damage pricing (`_price_damage` family), tackle/zone/summon/kill-gate physics |
| `combat/encounter/mechanics.py` | Spell-effect vocabulary: `classify_effect`, kind/stat/when/where feature records, effect-id tables |
| `combat/encounter/build_dataset.py` | Encounter pack generator → `.npz` (tables + spec), regime sheets, `LEGACY_SHA256` baselines |
| `combat/encounter/train.py` | Self-play PPO trainer + Kaggle entry: `make_rollout`, `prepare_batch`, `make_loss`, PBRS GAE, unified collector |
| `combat/encounter/model.py` | Legacy MLP policy/value net (`init_params`, `forward`, `factor_logp`, `greedy_actions`, `dest_head`) |
| `combat/encounter/model2.py` | Token transformer policy (`--token-model`): `trunk`, `forward`, `tokens_from_batch` |
| `combat/encounter/tokens.py` | Typed token schema + both builders (`build_tokens`, `build_tokens_from_state`), kill-gate derivation |
| `combat/encounter/backend.py` | jax/numpy `XP` abstraction |
| `combat/encounter/head_to_head.py` | Two-policy A/B rollout driver |
| `combat/observation.py` | Live-board observation contract (fetched stats only, never level-200 defaults) |
| `combat/battle_solver.py`, `combat/damage_calculator.py` | Deterministic solver side of live inference |
| `combat/test_*.py` | ~100 suites; names map in each `docs/combat/*.md` |

## Deviations / gotchas

- `step` with `cfg.sequential_casts` dispatches to `_step_sequential`
  (`env.py:8018`); `absorb_forced_pass` adds a third body. Team mode (the
  default) is one whole team turn per `step` call.
- The pass slot always exists: `Config.n_spells == spells + 1` and always
  costs nothing.
- Dead slots must carry finite values — gathers never touch a sentinel
  (`initial_state` docstring).
- `observe`'s `blind` argument ablates *observation* blocks only
  (`"mechanics"`, `"summons"`, `"pool"`, `"cell"`); zeroing table columns
  changes the world being played, not just what the net is told.
