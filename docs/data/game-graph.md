# game-graph — extracted game knowledge graph

Location: `dofus-network/data/game_graph/` (gitignored; on-disk total **37M**).
Producer: `dofus-network/tools/extract_game_graph.py` (`python3 tools/extract_game_graph.py`, run from `dofus-network/`).

Source of truth is the game's own tables, per the tool docstring: recon static
class JSONs (`recon/static/raw/class_{Monsters,Spells,SpellLevels,SubAreas,QuestObjectiveTypes,QuestSteps}.json`)
plus `recon/static/world.db` and `recon/static/quest.db`, joined with the
live-verified `data/dataset_v2` overlay. Nothing is invented: unresolved joins
land in `coverage_report.json`, not in the graph.

## Files

Counts below are `wc -l` / `du` on the on-disk directory; field lists are the
keys of each file's first record.

### spawn_pools.jsonl — 319 rows (the fight-generation truth)

- Purpose: subarea -> monster pool (`SubArea.monsters`), sampled by encounter generation.
- Fields: `subarea_id`, `name_id`, `area_id`, `level`, `monster_ids`, `entrance_map_ids`, `exit_map_ids`.
- Producer: `extract_game_graph.py` main() from `class_SubAreas.json`.
- Consumers: `tools/generate_encounters.py` (pool sampling, `GG / "spawn_pools.jsonl"`).
- Coverage counts: 319 subareas with pools, 1,999 spawn-pool entries
  (`coverage_report.json`), `pool_monster_refs_missing` empty.

### map_subarea.jsonl — 9,810 rows

- Purpose: map -> subarea, coords, outdoor flag (world.db `map_positions`).
- Fields: `map_id`, `pos` ([x, y]), `subarea_id`, `outdoor`.
- Producer: `extract_game_graph.py` from `recon/static/world.db` (read-only sqlite).
- Consumers: `extract_game_graph.py` itself joins it to build `map_graph.jsonl`
  (`sub_by_map`); `map_positions_subarea_missing` empty.

### monsters.jsonl — 2,592 rows

- Purpose: per-grade stats + spell ids for every monster.
- Fields: `monster_id`, `name_id`, `race`, `is_boss`, `is_mini_boss`,
  `is_quest_monster`, `favorite_subarea`, `subareas`, `spell_ids`,
  `grades[]` with `grade`, `level`, `life_points`, `action_points`,
  `movement_points`, `wisdom`, `earth_res`, `fire_res`, `water_res`, `air_res`,
  `neutral_res`, `pa_dodge`, `pm_dodge`.
- Producer: `extract_game_graph.py` from `class_Monsters.json` (grades from the
  same table; spell ids cross-checked against `spells.jsonl`).
- Consumers: `tools/augment_enemy_kits.py`, `tools/build_empirical_kits.py`
  (static kits + races), `tools/generate_encounters.py` (exact grades via the
  fight adapter), `combat/test_monster_match42.py`.
- Unresolved: one monster spell ref missing, id `4294967297`
  (`monster_spell_refs_missing` in the coverage report).

### spells.jsonl — 7,811 rows (largest file, 17.6 MB)

- Purpose: per-level spell mechanics — ap/range/los/cooldowns + effect dice.
- Fields: `spell_id`, `name_id`, `type_id`, `can_hero_use`, `levels[]`; each
  level carries `level_id`, `ap_cost`, `min_range`, `range`, `cast_in_line`,
  `cast_in_diagonal`, `need_los`, `crit_probability`,
  `crit_failure_probability`, `initial_cooldown`, `global_cooldown`,
  `max_cast_per_turn`, `max_cast_per_fight`, `max_cast_per_target`,
  `min_player_level`, `effects[]`, `critical_effects[]`. Effect rows
  (`effect_row()`): `effect_id`, `dice_num`, `dice_side`, `value`, `duration`,
  `delay`, `target_mask`, `zone`, `triggers` (`TB` = start-of-turn trigger —
  a pure-TB damage effect is a damage-over-time, not an instant hit).
- Producer: `extract_game_graph.py` joining `class_Spells.json` +
  `class_SpellLevels.json`.
- Consumers: `combat/encounter/build_dataset.py` (limit fields, species joins),
  `combat/encounter/live_adapter.py` (trigger/interval bridges),
  `combat/encounter/mechanics.py`, `tools/generate_encounters.py`,
  `combat/test_env_mechanics.py`, `combat/test_multipliers.py`,
  `combat/test_buff_emission40.py`, `combat/test_live_adapter_mech.py`.
- Coverage: `spell_level_refs_missing_count` = 0.

### quest_graph.jsonl — 3,552 rows

- Purpose: quest -> steps -> objectives with decoded types and targets.
- Fields: `quest_id`, `name_id`, `category`, `steps[]` with `step_id`,
  `optimal_level`, `objectives[]`; each objective: `objective_id`, `type_id`,
  `type_name`, `npc_id`, `map_id`, `params`, `expected_reply_ids`, and
  `monster_ids_resolved` on defeat/souls types (6/12/14) when the params carry
  monster ids that resolve.
- Producer: `extract_game_graph.py` from `quest.db` (`quests`,
  `quest_objectives`) + `class_QuestSteps.json` + `class_QuestObjectiveTypes.json`.
- Consumers: `sim/world.py` (docstring: 3,552 quests / 11,068 objectives).
- Coverage: 11,068 objectives; 2,773 monster objectives, 2,773 resolved;
  `objective_type_ids_missing_names` empty.

### breeds.jsonl — 16 rows

- Purpose: breed -> spell list (passthrough from `dataset_v2` entities).
- Fields: `id`, `name`, `spells`.
- Producer: `extract_game_graph.py` copying `dataset_v2/entities_breeds.jsonl`.
- Consumers: `combat/encounter/class_registry.py` (the 22 class spells of each
  of the 16 breeds), `tools/generate_encounters.py --class-name` kits.

### map_graph.jsonl — 2,708 rows

- Purpose: `dataset_v2` maps/edges reorganized (exits, doors).
- Fields: `map_id`, `subarea_id`, `neighbours`, `flagged_exits`,
  `door_interactives`, `walkable_cells`, `source`.
- Producer: `extract_game_graph.py` reorganizing `dataset_v2/maps.jsonl`,
  subarea joined from `map_subarea.jsonl`.
- Coverage: 2,708 maps in dataset_v2, 20,286 edges (27 live-verified), all
  2,708 map_positions also present in dataset_v2.

### boss_mechanics.jsonl — 8 rows

- Purpose: per-dungeon papycha guide mechanics for boss packs.
- Fields: `dungeon`, `en_names`, `guide_url`, `level`, `mechanics`,
  `monster_ids`, `papycha_boss`.
- Producer: `tools/scrape_papycha_mechanics.py` (`OUT = ROOT / "data/game_graph/boss_mechanics.jsonl"`).
- Consumers: `tools/generate_encounters.py --boss-pack` (every board carries a
  boss from the papycha rule table at its dungeon-fetched grade, with its
  mechanic in the rule columns); `--boss-supported-only` restricts to bosses
  the env simulates. Related artifacts in the same dir: `boss_mechanics_100_140.json`,
  `boss_mechanics_150_160.json`, `boss_mechanics_170_190.json`,
  `boss_mechanics_200.json`, `boss_env_rules.json` (checked row-by-row by
  `tools/compile_boss_rules.py`; no writer found in tree), `papycha_boss_map.json`.

### enemy_kits_learned.jsonl — 6 rows

- Purpose: learned spell kits augmenting static monster kits.
- Fields: `monster_id`, `name`, `observed_spells`, `static_spell_ids`, `union_spell_ids`.
- Producer: `tools/augment_enemy_kits.py` (`OUT = ROOT / "data/game_graph/enemy_kits_learned.jsonl"`).

### enemy_kits_empirical.json — 141 KB

- Purpose: smoothed per-monster spell-choice distributions (runtime probs for
  `combat.encounter.opponent_empirical.load_empirical`).
- Producer: `tools/build_empirical_kits.py` — observed casts from
  `data/game_graph/live_fights*/fight_*.json` (bridge rings) and
  `/tmp/opencode/fight_capture.jsonl` segments; static kits + races from
  `monsters.jsonl`.
- Consumers: `tools/build_encounter_training.py` stages it into the Kaggle
  dataset; the entry's `_find_kits()` feeds the boss stage's
  `--opponent empirical`.

### encounters_gen.npz — 3.3 MB

- Purpose: generated encounter tensors in the exact schema
  `combat/encounter/train.py` consumes (same keys/dtypes as
  `kaggle/tpu_selfplay/dataset/encounters.npz`).
- Producer: `tools/generate_encounters.py` (`OUT = GG / "encounters_gen.npz"`).
- Consumers: `combat/encounter/benchmark.py` (`--data data/game_graph/encounters_gen.npz`),
  `tools/build_encounter_training.py` (staged into `kaggle/encounter_training/dataset/`,
  overridable via `ENCOUNTERS_NPZ` env), the rendered Kaggle entry
  (`kaggle/encounter_training/kaggle_entry.py`).

### encounters_heldout.npz — 212 KB

- Consumer: `tools/eval_encounter_policy.py` (`--data` default).
- unverified: writer — no `encounters_heldout` producer found in the Python
  tree; check with `grep -rn "encounters_heldout" --include="*.py" .` after any
  capture-side change. `generate_encounters.py --real-stats` is documented for
  "held-out sets" but does not name this file.

### live_fights/ (344 KB) + live_fights2/ (7.4 MB)

- Purpose: per-fight JSON captures (`fight_*.json`) — the harvested live
  character data and empirical fight distribution.
- Format (per `tools/validate_capture.py`): top-level `fight_id`, `map_id`,
  `spells`, `polls` (`fight.state` snapshots with `fighters[]`), `battle_log`
  (cumulative ring of game-action rows), `won` (may be `None`).
- Writer: the live bridge ("the JSON the bridge writes per fight" —
  `validate_capture.py` docstring). No writer script found in this tree.
- Consumers: `tools/generate_encounters.py` (empirical group-size distribution
  from `live_fights/fight_*.json`; player loadout from the first harvested
  fight), `tools/build_empirical_kits.py`, `tools/augment_enemy_kits.py`,
  `tools/opponent_agreement.py`, `tools/opponent_lofo.py`,
  `tools/replay_losses.py`, `tools/sim_parity_batch.py`,
  `tools/solver_agreement.py`, `combat/encounter/live_adapter.py`,
  `combat/encounter/build_dataset.py`.

### coverage_report.json

- Purpose: counts + unresolved joins — "the honesty artifact" (tool docstring).
- On-disk counts: spells 7,811; monsters 2,592; subareas_with_pools 319;
  spawn_pool_entries 1,999; maps_positioned 9,810; quests 3,552; objectives
  11,068; monster_objectives 2,773 (2,773 resolved); breeds 16;
  maps_in_dataset_v2 2,708; edges_dataset_v2 20,286; edges_live_verified 27;
  map_positions_also_in_dataset_v2 2,708.
- Unresolved lists: everything empty except `monster_spell_refs_missing`
  = [4294967297].

### Other JSON artifacts in the same directory

Derived reports, not graph inputs: `autopsy_sram_real_prod.json`,
`encounter_shadow_eval.json`, `opponent_agreement.json`, `opponent_lofo.json`,
`parity_report.json`, `shadow_m2.json`, `sim_parity_batch.json`,
`sim_parity_fight_3440.json`, `solver_agreement.json`,
`solver_agreement_daemon.json`, `solver_agreement_harvest.json` — produced by
the respective `tools/*` analysis scripts (fight_autopsy, opponent_agreement,
sim_parity_batch, solver_agreement*), consumed by humans/reports.

## Upstream sources (inputs, not outputs)

- `recon/static/raw/class_*.json` — the client's own tables.
- `recon/static/world.db`, `recon/static/quest.db` — read-only sqlite.
- `text.db` (repo root, 38 MB) — text strings.
- `dofus-network/data/dataset_v2/` — live-verified overlay (11 MB), built by
  `tools/build_dataset_v2.py`; feeds breeds + map_graph passthroughs.