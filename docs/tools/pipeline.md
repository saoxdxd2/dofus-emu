# encounter pipeline — generate -> bundle -> launch -> harvest -> relaunch

End-to-end flow for the encounter PPO training ladder. All CLIs run from
`dofus-network/` unless stated otherwise. Every flag below is the real
argparse surface of the named tool.

## Stage 1 — generate encounter tensors

`tools/generate_encounters.py` — samples subareas/monsters from the extracted
game graph (spawn pools + exact grades + learned enemy kits), places them on
real map cells, and emits an `encounters.npz` in the exact schema
`combat/encounter/train.py` consumes (same keys/dtypes as
`kaggle/tpu_selfplay/dataset/encounters.npz`). Player = the harvested live
character (spells/hp from a `live_fights` capture); enemy group sizes follow
the empirical distribution of the harvested fights. Labels come from env
outcomes during training, not from a teacher.

```
python3 tools/generate_encounters.py [--samples 4096] [--seed 11]
```

Full argparse surface:

| flag | default | meaning |
|---|---|---|
| `--samples N` | 4096 | encounter count |
| `--out PATH` | `data/game_graph/encounters_gen.npz` | output npz |
| `--seed N` | 11 | RNG seed |
| `--player-level N` | 20 | player level |
| `--groups CSV` | "" | comma list of enemy-group sizes (curriculum filter) |
| `--include-bosses` | off | allow boss/miniboss monsters into the pool (final curriculum tier) |
| `--real-stats` | off | fix player power/resist/hp at harvested-real values (held-out sets) |
| `--class-name NAME` | "" | breed name: build the player kit from that class's spells at `--player-level` |
| `--build {omni,mono,hybrid}` | "" | power archetype: split the tier budget across the class's elements and emit per-element power `[B,N,5]` |
| `--build-element S` | "" | mono: the one element; hybrid: a pair like `earth,fire` |
| `--grid` | off | emit grid-mode encounters (arena_id + per-actor cell, real-map arenas from `grid_arenas.pool`) |
| `--stats-preset TIER` | "" | fixed player-stat tier `default->max->high->mid->low->real` (default = w42 declared sheet hp4500/AP12/MP6/power150/res35/element1500; scales x0.90/x0.75/x0.60/x0.45; `real` = harvested floor power20/res0) |
| `--mech-tables` | off | emit spell_kill/push/ap_delta/mp_delta/duration + physics/triggered/summon/element columns (wider observation; matching checkpoints must have the wider obs) |
| `--boss-pack` | off | every board carries a boss from the papycha rule table at its dungeon-fetched grade, mechanic in the rule columns |
| `--boss-supported-only` | off | restrict `--boss-pack` to bosses whose condition the env simulates |
| `--boss-player-ap N` | 12 | PLACEHOLDER AP for boss-pack characters |
| `--boss-player-mp N` | 5 | PLACEHOLDER MP for boss-pack characters |
| `--hp-per-level F` | 0.08 | PLACEHOLDER player HP curve above the harvested level-20 sheet |

## Stage 2 — build the Kaggle bundle

`tools/build_encounter_training.py` — bundles the `combat.encounter` trainer
modules (the `MODULES` list: array_backend, encounter backend/grid_arenas/
env/model/mechanics/tokens/model2/heuristic/opponent_empirical/checkpoint/
train) into a single-file kernel entry (zlib+base64 exec under real module
names) and stages the generated encounters npz as a Kaggle dataset.

```
python3 tools/build_encounter_training.py [--tpu]
  [--only-classes bellaphone,cra] [--render-entry-to DIR]
  [--quota-hours H] [--no-ladder-budget-v2] [--stop-after-first-class]
```

- `--tpu` writes the TPU kernel-metadata variant (`enable_tpu`, shape
  `TpuV5E8`); without it the shipped GPU variant (`NvidiaTeslaT4`). Both train
  on every visible JAX device at runtime (`DOFUS_TRAIN_DEVICES` kill-switch).
- `--only-classes` bakes a class subset into the entry (tiers default->real +
  boss per class); default = every discovered class.
- `--quota-hours H` (default 30.0) bakes the ladder-budget v2 per-tier
  attempt cap at render time:
  `clamp(floor((H-2h)/(n_classes*6*600s)), 8, 16)` — 14 at the default
  30h/2-class. `--no-ladder-budget-v2` renders v1 constants (cap 30, no
  promote/plateau exits).
- `--stop-after-first-class` bakes `STOP_AFTER_FIRST_CLASS=True`: the entry
  exits cleanly right after the FIRST class finishes its boss stage.
- `--render-entry-to DIR` is render-only (no dataset/metadata staging) — this
  is what per-account pair kernels use.
- Staging (non-render mode) copies: `encounters_gen.npz` (env
  `ENCOUNTERS_NPZ` override), `init_params.pkl` from `models/encounter_selfplay.pkl`
  (env `ENCOUNTER_INIT_PKL`), `enemy_kits_empirical.json`, and writes
  `dataset-metadata.json` (slug `tajdinenizar/dofusfarm-encounters-gen`,
  CC0-1.0), `kaggle_entry.py`, `kernel-metadata.json` under
  `kaggle/encounter_training/`.
- Push:
  ```
  kaggle datasets create -p kaggle/encounter_training/dataset
  kaggle kernels push -p kaggle/encounter_training
  ```

Runtime env knobs read by the rendered entry: `DOFUS_SMOKE`, `DOFUS_ENCOUNTERS`,
`DOFUS_ONLY_CLASSES`, `DOFUS_TIER_ATTEMPTS`, `DOFUS_PROMOTE_DEFICIT`,
`DOFUS_PLATEAU_PATIENCE`, `DOFUS_PLATEAU_MIN_ATTEMPTS`, `DOFUS_OVERSAMPLE_MAX_W`,
`DOFUS_ATTEMPT_ITERS`, `DOFUS_TRAIN_DEVICES`, `DOFUS_TIER_ITERS`,
`DOFUS_BOSS_ITERS`. The entry is GPU-only by design: `_require_gpu_devices()`
aborts a CPU-only session instead of training for hours on CpuDevice. It
writes `report_<class>_<tier>.json` per completed stage plus tier checkpoints.

## Stage 3 — launch per-account pair kernels

`tools/launch_pairs.py` — renders + verifies the 8 per-account
encounter-training pair bundles (one Kaggle account per class pair; 16
classes, builder discovery order). Each slot renders a GPU kernel bundle
(`kaggle_entry.py` + `kernel-metadata.json`) with its pair baked in via
`build_encounter_training.render_entry_to_dir(only_classes=pair)` under
`/tmp/opencode/pairbundles/slot<N>/` — bundles never land in the repo. The
public dataset `tajdinenizar/dofusfarm-encounters-gen` is referenced by every
slot's metadata; no dataset is staged or uploaded here.

```
python3 dofus-network/tools/launch_pairs.py           # dry-run (default)
python3 dofus-network/tools/launch_pairs.py --slots 3 # one slot, dry-run
python3 dofus-network/tools/launch_pairs.py --push    # render+verify, then push
```

Flags: `--push` / `--dry-run` (mutually exclusive mode group), `--slots LIST`,
`--out-root` (default `/tmp/opencode/pairbundles`; must resolve under
`ALLOWED_OUT_BASE = /tmp/opencode`), `--no-discover`, `--quota-hours HOURS`
(default 30.0, threaded into every slot's `render_entry_to_dir(quota_hours=H)`),
`--quota-hours-slot0 HOURS` (overrides slot 0 only), `--stop-after-first-class`.

Dry-run is the default: render and verify only, then print the exact per-slot
push commands. Pushing happens only with explicit `--push` and only via
`tools/kaggle_fallback.sh`'s `kaggle_as <slot>` (slot 0 = primary
`~/.kaggle/access_token`, slot 1 = `access_token_fallback`, slots 2-7 =
`access_token_fallback<N>`). No token is ever printed: optional username
discovery runs `kaggle config view` with `KAGGLE_API_TOKEN` set from the
slot's token file and extracts only the `username:` line, scrubbing the token
from anything it captures.

## Stage 4 — harvest finished kernels

`tools/harvest_kernels.py` — post-launch pipeline for the pushed bundles:
poll every slot's kernel status, snapshot live logs, pull outputs to real
disk, inventory what landed, optionally run the paired policy-vs-heuristic
eval per checkpoint. Outputs land under `/home/sao/kaggle-out/slot<N>/` by
default (`/tmp` on this host is a nearly-full tmpfs, so out-roots under /tmp
are not used). Auth mirrors `kaggle_fallback.sh`'s `kaggle_as` exactly: slot 0
runs plain `kaggle`; slots 1-7 run through the helper. No token is ever read
or printed here.

```
python3 dofus-network/tools/harvest_kernels.py status
python3 dofus-network/tools/harvest_kernels.py status 0 3
python3 dofus-network/tools/harvest_kernels.py --dry-run status
python3 dofus-network/tools/harvest_kernels.py logs 0 --seconds 30
python3 dofus-network/tools/harvest_kernels.py pull 3
python3 dofus-network/tools/harvest_kernels.py eval 0 --boards 32
```

## Stage 5 — summarize a finished output directory

`tools/harvest_ladder.py` — reads every `report_<class>_<tier>.json` in a
pulled output directory, prints per-class tier results, per-rule boss
breakdown with losses/undecided, per-mob blockers and max-tier gaps, and
writes one `harvest.json`. Run on the directory `kaggle kernels output`
produced. Tiers: `max, high, mid, low, real, boss`.

```
python3 tools/harvest_ladder.py /tmp/opencode/kout3 --out /tmp/opencode/harvest.json
```

CLI: positional `indir`, `--out` (default "").

## Stage 6 — relaunch with warmstarts

`tools/harvest_relaunch.py` — second half of the harvest cycle. Once a slot's
kernels finish and their outputs are pulled to `/home/sao/kaggle-out/slot<N>/`:

- `inventory <slot_outdir>` — list per-class checkpoints (size + md5) and
  report fields (`mobs_beaten` / `best_iter` / eval win when present), parsing
  the pull's `inventory.json` when present and scanning `*.pkl` / `*.json`
  otherwise. The bare alias `encounter_policy_<cls>.pkl` (byte-alias of the
  `_default` checkpoint) is flagged and excluded from selection.
- `stage <slot_outdir> <staging_dir> [--force]` — copy the selected
  checkpoints into a warmstart staging dir as
  `warmstart_<cls>_default.pkl` / `warmstart_<cls>_boss.pkl` and write
  `manifest.json` there. A class with no boss checkpoint is skipped and
  listed, never fabricated. A non-empty staging dir is refused without
  `--force`; manifest entries merge by dest name, so slots accumulate into one
  warmstart dir across calls. The source dir is never modified.
- `plan <slot> [--quota-hours-slot0 H] [--staging-dir D] [--source-dataset S]
  [--bundle-root B] [--publish-final P]` — print (print only) the exact
  relaunch commands for one slot: the `publish_final.py` invocation that
  uploads the staged warmstarts as a new dataset version, the
  `launch_pairs.py` render into the v9 bundle root
  (`/tmp/opencode/pairbundles-v9`, under launch_pairs' `ALLOWED_OUT_BASE`;
  the only place the slot-0 quota override applies), and the
  `kaggle kernels push` for the rendered bundle.

`PUBLISH_FINAL` default: `/home/sao/kaggle-out/final-publish/publish_final.py`
(outside the repo; present on disk). Slot parsing accepts `0-7` or `slot<N>`.

The rendered entry consumes the staged warmstarts via `_find_warmstarts()`
(first-seen wins, Kaggle dataset before local `dataset/`), resolving only
`warmstart_<class>_{default,boss}.pkl` names.

## Adjacent bundles (same pattern, different trainer)

- `tools/build_full_training.py` — the full-training Kaggle bundle under
  `kaggle/full_training/`: Track A tool policy sweep + Track B encoder on
  `core_sft_v4` + Track C fight value. Trainer modules bundled as zlib+base64
  blobs (a Kaggle script kernel uploads only code_file). Regenerate whenever
  any source changes. Push:
  ```
  kaggle datasets create -p kaggle/full_training/dataset
  kaggle kernels push -p kaggle/full_training
  kaggle kernels output tajdinenizar/dofusfarm-full-training -p out/
  ```
- `tools/build_kaggle_entry.py` — the single-file `map_attention` entry
  (`kaggle/map_attention/kaggle_entry.py`): Kaggle script kernels upload only
  `code_file`, so sibling `ttt_head.py` / `ttt_variants.py` are never available
  at /kaggle/src; the tool bundles the byte-identical mirrors and the trainer
  into one file and registers each module under the name train.py imports.
  Re-run whenever a source changes; the regression gate verifies the generated
  file is current.
- `tools/eval_encounter_policy.py` — local eval of a checkpoint against
  `data/game_graph/encounters_heldout.npz` (`--checkpoint` required, `--data`
  overridable).