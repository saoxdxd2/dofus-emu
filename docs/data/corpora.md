# corpora — SFT / decision / command training datasets

All under `dofus-network/data/` (gitignored). Counts are `wc -l` on disk;
`du -sh` per directory. Producers are the tools that write each artifact;
consumers listed only where a code path names them.

## core_sft_v3 — 7.7 MB

- `train.jsonl` 27,907 rows; `val.jsonl` 569 rows; `tokenizer.json`.
- Purpose: predecessor encoder SFT corpus. Per
  `ai/prepare_encoder_sft.py`, core_sft / core_sft_v2 / core_sft_v3 were split
  by hashing the row id, which puts the same sentence frame on both sides of
  the split — training on them and reporting the val number is not a
  measurement (evidence in `ai/data_splits.py`).
- Producer: not in this tree (legacy input to core_sft_v4).
- Consumer: `ai/prepare_encoder_sft.py --input data/core_sft_v3/train.jsonl data/core_sft_v3/val.jsonl`.

## core_sft_v4 — 3.9 MB

- Files and counts: `train.jsonl` 22,034; `val.jsonl` 3,073;
  `val_indist.jsonl` 800; `gold.jsonl` 71; `tokenizer.json`; `stats.json`.
- Row format (first record of train.jsonl): keys `id`, `goal`, `tool`, `args`,
  `lang` — e.g. goal `"hilf in diesem Kampf"`, tool `"fight.join"`, args `"{}"`, lang `"auto"`.
- Purpose: leakage-free SFT corpus for the 30M encoder policy —
  frame-disjoint train, frame-held-out val (the honest generalisation test),
  a small in-distribution sample for the memorisation ceiling only (never for
  early stopping), and decontaminated gold cases in the flat format the
  encoder trainer consumes.
- Producer: `ai/prepare_encoder_sft.py`:
  `python -m ai.prepare_encoder_sft --input data/core_sft_v3/train.jsonl data/core_sft_v3/val.jsonl --out data/core_sft_v4`.
- `stats.json` on disk: inputs core_sft_v3 train/val +
  `trajectories/synthetic_quests.jsonl`; vocab_size 4096; dropped_invalid_rows
  165; dropped_duplicates 93; gold decontamination kept 25,107 /
  dropped_same_frame 4,238 / dropped_identical_goal 33; split stratified by
  lang over 5,530 frames (4,835 train / 695 val).
- Consumers: `ai/encoder_policy.py train --sft-dir data/core_sft_v4`
  (documented in the producer docstring); `tools/build_full_training.py`
  stages it as Track B of the full-training bundle
  (`kaggle/full_training/dataset/core_sft_v4/...`).

## decision_sft — 200 KB

- Files: `train.jsonl` 1,275; `val.jsonl` 225; `stats.json`.
- Row format: keys `decision`, `gains`, `took_effect`, `x`, `y`.
- Purpose: counterfactual repair corpus — what *would* have worked after a
  failure (`sim/decisions.py` docstring). Four decisions in the simulator:
  `continue` (planner takes its next step), `retry` (replay the same call with
  the same arguments), `recover` (refresh the observation via `state.snapshot`),
  `replan` (drop the active quest and take the next). The simulator forks the
  world four ways and runs each decision to the same depth; the label is a
  fact about the world, DEPTH = 3.
- Producer: `sim/decisions.py`, `--out` default `data/decision_sft`
  (docstring example: `python sim/decisions.py --states 3000 --travel-cost --out data/decision_tc`).
- `stats.json` on disk: rows 1,500 (1,275 train / 225 val); decisions
  continue 1,412 / retry 46 / recover 18 / replan 24; effective_rate 0.355;
  features 11; depth 3. (The on-disk stats predate the current feature set —
  `sim/decisions.py` states the 11-number feature vector was replaced because
  it omitted why the last call failed, which call it was, and how far the
  objective is.)

## commands — 284 KB (`data/commands/`)

- Files: `train.jsonl` 1,619; `val.jsonl` 20; `test.jsonl` 23; `manifest.json`.
- Row format: keys `text`, `intent`, `slots`, `lang`, `confidence`, `origin`,
  `source` — one row per (text, intent, slots) with the command schema.
- Purpose: command/intent classification corpus.
- Producer: `tools/build_command_dataset.py` — `DEFAULT_OUT = ROOT / "data" /
  "commands"`; `build(out, variants=8, seed=7)`; CLI `--out` (default
  `data/commands`); writes `manifest.json` alongside the splits.

## dataset_v2 — 11 MB (`data/dataset_v2/`)

Live-verified overlay: client static corpus plus this session's play
(`tools/build_dataset_v2.py` docstring — sources are all already on disk,
nothing fetched: recon static class JSONs, world/quest/items.db, text.db,
`data/maps/*.json`, asset_cache visited maps, daemon `fight_boards.jsonl`,
`trajectories/fight_outcomes.jsonl`, `/tmp/opencode/fight_capture.jsonl`).

- Counts and first-record keys:
  - `edges.jsonl` 20,286 — `cell`, `direction`, `frm`, `kind`, `to`, `verified`.
    Provenance classes: flagged_exit (decoded `c` bits), door_interactive,
    neighbour_only, live_verified (walked/tapped, each with its observation).
  - `entities_monsters.jsonl` 2,540; `entities_npcs.jsonl` 3,200;
    `entities_breeds.jsonl` 16; `entities_items.jsonl` 13,688;
    `entities_spells.jsonl` 7,588.
  - `maps.jsonl` 2,708 — `cell_count`, `door_interactives`, `flagged_exits`,
    `has_flags`, `map_id`, `neighbours`, `source`, `walkable_cells`.
  - `quests.jsonl` 3,552 — `category`, `id`, `name`, `steps`.
  - `fight_turns.jsonl` 1,234; `fight_turns_scored.jsonl` 1,046 — per-my-turn
    samples from board ticks with reward columns (`dmg_dealt_prev`,
    `dmg_taken_prev`, `fight_efficiency`, `fight_safety`, `fight_defect`,
    `sample_weight`, `won`, ...).
  - `fight_value_scores.jsonl` 425 — adds `advantage`, `quality_tag`,
    `v_hat`, `return` over the fight-turn features.
- Consumers: `tools/extract_game_graph.py` (breeds + maps passthrough),
  `tools/build_full_training.py` (Track C stages `fight_turns` +
  `fight_value_scores`), `tools/train_fight_value.py`, `tools/replay_parity.py`.

## world_state_dataset — `data/world_state_dataset/`

- Counts: `train.jsonl` 3,022; `val.jsonl` 431; `test.jsonl` 203; `manifest.json`.
- Purpose: typed world-state dataset from trajectory logs, grounded in the
  closed-schema typed representation (`agent.world_state.encode`): global
  features (34 floats), typed entity/environment blocks, flattened 482-dim
  substrate layout, action metadata, supervised outcome labels (`claim_met`),
  self-supervised transition targets (`world_delta`, 10 watched keys). Split
  strictly by segment using temporal ordering to prevent future leakage.
- Producer: `tools/build_world_state_dataset.py --out data/world_state_dataset`.

## trajectories — 998 MB (`dofus-network/trajectories/`)

Recorded production transcripts (`play_*.jsonl`) plus derived files
(`fight_outcomes.jsonl`, `synthetic_quests.jsonl` as core_sft_v4 input).
Consumers named in code: `proto/contract.md` (recorded production transcripts),
`combat/live_data.py` (`play_dofus-*.jsonl` carry the client's received fight
messages — observed-action corpus), `tools/build_dataset_v2.py`.

## build_mission_corpora.py (root-level corpora)

`tools/build_mission_corpora.py` — Phase 2c/2d/2e transition corpus with
per-candidate labeled rows: multiple rows share decision_id/state, asserting
per-tool moved/legal rate in [0.45, 0.85] and multi_legal share >= 0.40.
Reads `data/capabilities.json` + `client/www/client_version.json`; writes
under repo root `harvest/`, `corpus/generated`, `corpus/`, `pairs/` (not
under `dofus-network/data/`).