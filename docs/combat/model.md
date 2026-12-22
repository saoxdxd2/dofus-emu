# Policy networks (`combat/encounter/model.py`, `model2.py`, `tokens.py`)

Two policy/value nets with byte-compatible head shapes: the legacy MLP
(`model.py`, default) and the token transformer (`model2.py`, behind
`train.py --token-model`). Both read the same env surfaces
(`observe`/`action_masks`) and emit the same heads, so
`sample_actions`, `greedy_actions` and `factor_logp` apply unchanged.

## Key symbols

`dofus-network/combat/encounter/model.py` (legacy MLP):

| Symbol | Location |
|---|---|
| `init_params(key, feat_dim, global_dim, ...)` | `model.py:57` |
| `dest_head(params)` — optional S5 head | `model.py:39` |
| `DEST_CELLS = 560` (= `grid_arenas.NB_CELLS`) | `model.py:35` |
| `value_readout(params, actors, global_token, actor_mask, count)` | `model.py:278` |
| `greedy_actions(logits, masks, cfg, ...)` | `model.py:304` |
| `factor_logp(logits, masks, actions, cfg, dest_cell=...)` | `model.py:327` |

`dofus-network/combat/encounter/model2.py` (token transformer):

| Symbol | Location |
|---|---|
| `D_MODEL = 128`, `LAYERS = 4`, `HEADS = 4` | `model2.py:45-47` |
| `TOK_BATCH_KEYS` — stored-trajectory token keys | `model2.py:52` |
| `init_params(key, cfg, *, d_model, ...)` / `param_count` | `model2.py:67` / `:112` |
| `trunk(params, toks, heads)` — sequence assembly + pre-LN blocks | `model2.py:164` |
| `forward(params, toks, *, heads, dest_cell, mover_idx)` | `model2.py:212` |
| `tokens_from_batch(batch)` — flattened PPO batch → token dict | `model2.py:271` |

`dofus-network/combat/encounter/tokens.py` (schema + builders):

| Symbol | Location |
|---|---|
| `TOKEN_CLASSES` (16 classes) / `CLASS_VOCAB` | `tokens.py:71-76` |
| `ACTOR_FEATURES` / `SPELL_FEATURES` / `SUMMON_FEATURES` / `ZONE_FEATURES` / `GLOBAL_FEATURES` — every feature carries a source tag | `tokens.py:78-224` |
| `FEATURE_WIDTHS` | `tokens.py:226` |
| `MAX_ZONES = 8` | `tokens.py:65` |
| `load_spells_index` / `killgate_arrays` | `tokens.py:274` / `:288` |
| `build_tokens(pack, rows, ...)` — numpy, pack rows at t0 | `tokens.py:346` |
| `build_tokens_from_state(state, tables, cfg, ...)` — live jax/numpy twin | `tokens.py:651` |

`dofus-network/combat/encounter/backend.py` — `XP`/`Array`: jax when
importable, numpy otherwise (the installed 3.11 interpreter ships no jax;
the trained policy must stay usable there).

## The 44-token sequence (`trunk`, `model2.py:164`)

Per board: `[class/global(1), actors(N), spells(N*(S+1) = 25 for N=5/
S=4), summon pools(N), zones(cap 8)]` = 44 tokens at the shipped board
shape. Each type gets a learned per-type projection + one of 5 type
embeddings; the global token also adds a learned class-embedding row
(16 classes). Four pre-LN transformer blocks (LN → masked multi-head
attention → residual → LN → FF(relu, 2d) → residual), then actors /
global / spells are sliced back out of the sequence.

## Heads (`forward`, `model2.py:212`)

| Head | Shape | Mechanism |
|---|---|---|
| `move` | `[B, N, 3]` | dense read of each actor token |
| `spell` | `[B, N, S+1]` | pointer: dot(actor@spell_q, own spells@spell_k) |
| `target` | `[B, N, S+1, N]` | pointer: dot(spell@target_q, actor@target_k) |
| `value` | `[B]` | `model.value_readout` pattern (masked-mean actors + global token) |
| `dest` | `[B, N, 560]` | only when the param tree carries the head and `dest_cell=True` |

`mover_idx` [B] (sequential mode) computes only the acting actor's head
rows, zero-padded back to `[B, N, ...]` — the sliced twin of
`train._policy_logits`; trunk and value stay full-batch because the acting
token attends over the whole cast. The pointer spell head is the
generalization mechanism: an unseen kit is new tokens with known semantics
and zero new parameters; slot permutation is an architecture symmetry.

## Token schema rules (`tokens.py` module docstring)

- Every feature carries a source tag in the `*_FEATURES` lists; missing
  emissions are 0 **plus a `*_src_present`=0 bit** so zero is never read as
  evidence.
- Absent tables (zone_shape / eroded / parry / kill-gate / cell / aura)
  never crash either builder: spell lookups default to zeros and the
  presence bits stay 0. Parry has no slot in the 59-wide spell schema.
- Two builders, one schema: `build_tokens` (pack rows at t0, numpy) and
  `build_tokens_from_state` (live env state, the trainer's rollout path).
  At t0 they are identical; live reads the current `acting_team`, live
  ap/mp ratios, erosion-effective hp ceiling, live `resist_mod`/`power_mod`
  pools — the documented deviations of the live twin.
- Kill-gate derivation: per spell_id, effect-141 rows unioned over levels
  from `spells.jsonl`, priced by `mechanics.effect_prices_kill` — the
  identical method to the pack builder. Derived arrays never carry a
  monster id: `monster_present` is a `>0` bit only.
- `monster_id` values are never fed to the network as features
  (`test_tokens.py::test_monster_id_value_never_fed`).

## Call flow

1. Pack path: `build_tokens(pack, rows, ...)` at t0 → `model2.init_params`
   params; trainer stores `tok_*` keys in the trajectory
   (`TOK_BATCH_KEYS`).
2. Live path: `build_tokens_from_state(state, tables, cfg)` each step.
3. `train.make_loss` (`--token-model`) recomputes logits from the stored
   trajectory via `model2.tokens_from_batch` + `model2.forward`
   (`train.py:3529-3530`); legacy path uses `model.forward` on
   `obs`/`glob`/`amask`.
4. Checkpoints round-trip through `checkpoint.py`
   (`dest_cell_from_payload`); `--init` resumes params.

## Invariants

- `--token-model` defaults OFF; the legacy MLP path stays bit-identical.
- Heads are byte-shape-compatible between the two nets — masks, sampling
  and loss code are shared, never forked.
- No checkpoint compatibility between `model.py` and `model2.py` trees
  exists or is bridged (`model2.py` docstring).
- Value normalizes hp by the erosion-effective ceiling exactly like
  `observe`, so the policy sees the eroded bar it has to kill through.

## Test suites

`test_tokens.py` (widths spike-exact, class order mirrors registry, source
tags, kill-gate derivation, monster-id non-feed),
`test_unified_collector.py`, `test_padback.py`, `test_gatherbucket.py`,
`test_gatheractive.py`, `test_destcell_wiring.py`,
`test_entrybake_pilot.py` (all import `model2`),
`test_train_warmstart.py` (heavy — warm-start geometry pins),
`test_mech_net.py` (heavy — the spell-conditioned target policy that
extends `model.py`'s head structure).

## Known gaps (code-verified)

- No `model.py` ↔ `model2.py` checkpoint bridge (deliberate; REPORT §6.8).
- Parry has no slot in the token spell schema — it is simply not read by
  the token path (`tokens.py` docstring).
- Player-spell mechanics columns are zero in pack corpora (see
  [env.md](env.md) Known gaps), so token spell features for player slots
  carry sourced zeros with presence bits 0.
