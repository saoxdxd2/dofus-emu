# Combat environment (`combat/encounter/env.py`)

A fully batched Markov model of a Dofus fight: `[B, N]` state dicts stepped
by `jax`/numpy ops, so thousands of boards roll out in parallel on one
device. `step` applies one team's turn (or one sequential cast); `observe`
renders what the policy may see.

## Key symbols

| Symbol | Location |
|---|---|
| `Config` (allies/enemies/spells/max_rounds/max_dist/moves + regime flags) | `dofus-network/combat/encounter/env.py:170` |
| `initial_state(spec, tables, cfg)` | `env.py:3254` |
| `step(state, actions, tables, cfg, key)` | `env.py:5348` |
| `_step_sequential` / `_step_sequential_absorb_forced_pass` | `env.py:8018` / `env.py:10329` |
| `observe(state, tables, cfg, acting_team, blind)` | `env.py:10406` |
| `action_masks(state, tables, cfg)` | `env.py:10651` |
| `terminal_reward(winner, acting_team)` | `env.py:10803` |
| `sample_actions` / `sample_random_actions` | `env.py:10809` / `env.py:10854` |
| `team_of(cfg)` / `dist_summary(state, cfg)` | `env.py:909` / `env.py:946` |
| `MECH_TABLES` (the five physics columns `step` spends and `observe` emits) | `env.py:246` |
| Tackle helpers: `tackle_dodge_probability`, `tackle_expected_loss`, `tackle_agility_bonus` | `env.py:795-813` |
| `_grid_exact_move` | `env.py:1282` |
| Damage pricing family | see [pricing.md](pricing.md) |

## Call flow

Corpus → fight → training, traced through the code graph:

1. `build_dataset.py` writes one `.npz` (tables `[B,N,S]` + initial spec).
2. `train.load_encounters` (`train.py:559`) loads it; `initial_state` turns
   the spec into the first state dict.
3. `train.make_rollout` (`train.py:2061`) loops `observe → action_masks →
   model.forward / model2.forward → sample_actions → step`, stamping
   `logp`/`value`/`phi` per row.
4. `train.prepare_batch` (`train.py:3317`) flattens the trajectory;
   `train.make_loss` (`train.py:3516`) trains against it.
   Full chain: [train.md](train.md).
5. `head_to_head.make_rollout` (`head_to_head.py:46`) is the two-policy A/B
   twin of the same loop (team mode, no PPO stamps).

`step` branches on config first: `sequential_casts` + `absorb_forced_pass`
→ `_step_sequential_absorb_forced_pass`; `sequential_casts` →
`_step_sequential`; otherwise one whole team turn in the team-mode body.

## Data shapes

State dict (post-`initial_state`, per `step`'s unpack at `env.py:5352+`):
`hp`, `max_hp`, `ap`, `mp` `[B,N]`; `dist` pairwise `[B,N,N]` (legacy scalar
`[B,N]` specs are broadcast and flagged `dist_scalar_legacy`); `alive`,
`team` `[B,N]`; `acting_team` `[B]`; `power` scalar `[B,N]` or per-element
`[B,N,5]` (env element order; neutral slot 0 ignored — neutral reads the
earth slot, heals read the fire slot); `res` `[B,N,5]`; `initiative` `[B,N]`;
optional presence-gated: `ap_mod`/`mp_mod`/`mod_rounds`, `erosion_total`,
`shield`, `dot_*`, `pool_hp`/`pool_dmg`, `fixed_damage`, `heals`,
`monster_id`.

Spec keys required by `initial_state`: `hp, max_hp, ap_max, mp_max, power,
res, dist, initiative, alive, first_team` (+ `level`, `monster_id`, `boss`,
`group` in packs; regime packs add `CARRIED_SPEC_KEYS`). Dead slots carry
finite values — gathers never touch a sentinel.

Tables: `spell_*` columns `[B,N,S]` (`spell_element` int32, `spell_ally`
bool); the kill-gate trio `spell_kill_creatures` `[B,N,S,8]`,
`spell_kill_enemy`, `spell_kill_summoner` is physics-only and never emitted
by `observe`.

Observation: `observe` returns per-actor tokens `[B,N,F]`, a global vector
`[B,G]` and an attention mask; everything is relative to the acting team so
the same weights play both sides. Power sits at actor-block offset 7:
scalar width 13, per-element `[B,N,5]` expands it to width 17 (resist five
shift +4). `blind` zeroes `"mechanics"`/`"summons"`/`"pool"`/`"cell"`
observation blocks without changing widths or the world.

## Invariants

- **Round cap 60** — `Config.max_rounds = 60` (`env.py:179`); parser
  default and both `build_encounter_training.py` argv sites pin the same
  value. Pinned by `test_cap60.py`. See `AGENTS.md` invariant 3.
- **Presence gating** — every regime table (summons, kill gate, erosion,
  dest cell, timed AP/MP mods) gates on key presence or a config flag; a
  board without the column plays the legacy arithmetic bit-for-bit.
- **Pass slot always exists** — `n_spells == spells + 1`, always free.
- **Player resist cap** — Touch players cap at 35% (`MAX_PLAYER_RESIST`,
  `env.py:4718`); monsters are uncapped. See [pricing.md](pricing.md).
- **Self-play symmetry** — observation is acting-team-relative; enemy
  micro-steps in sequential mode fold into the preceding learned transition
  (PBRS GAE, `train.py:3101`).

## Test suites

`test_env_mechanics.py` (heavy — run via `tools/run_pytest_heavy.sh`),
`test_env_math.py`, `test_env_rules.py`, `test_cap60.py`, `test_tackle.py`,
`test_tackleadmit2.py`, `test_forcedpass.py`, `test_forcedpasswire.py`,
`test_zoneshape.py`, `test_side_swap.py`, `test_summonowner.py`,
`test_erosion.py`, `test_erosion_builder.py`, `test_invisibility.py`,
`test_parry.py`, `test_killgate.py`, `test_trapchain.py`, `test_cellobs.py`,
`test_unified_collector.py` (tray-vs-step key-set equality),
`test_grid_dataset.py`, `test_map_field.py`.

## Known gaps (code-verified)

- Pack corpora carry no player mechanics columns: the class-spell database
  describes effects in prose and no encoder is wired into the generator, so
  a player spell that dispels is invisible in packs (`build_dataset.py`
  table-registration comments). Enemy rows carry them from
  `touch_source.slot`/`columns_from_record`.
- Triggered (`spell_triggered_*`) and state (`spell_state_*`) columns read
  zero because neither source row builder emits them yet — registered as
  zeros, not absent, per the presence-gating rule.
- Enemy attack *shape* is modelled from grade level; the monster→spell-id
  mapping does not exist in the cache, so `--touch-dir` (fetched Touch
  tables) is what makes enemy lines real instead of invented
  (`build_dataset.py` docstring).
