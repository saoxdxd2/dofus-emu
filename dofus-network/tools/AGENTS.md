# tools/AGENTS.md — operating rules for agents working in this tree

Everything here is sourced from the code named in each section. Paths are
ls-verified against this worktree (HEAD 104a2aa) unless marked as runtime
paths created on demand.

## Heavy-test flock discipline

Host budget: 7.7 GB RAM, no GPU. Several agents running heavy JAX suites at
once OOM the host (each XLA compile spikes GBs). The serialization mechanism
is `flock(1)` — do NOT parallelize heavy suites yourself (no xdist, no
background `&`).

Heavy suites (substring-matched against ANY argument — paths, `::node` ids and
`-k` expressions all count):

- `combat/test_env_mechanics.py`
- `combat/test_live_adapter_mech.py`
- `combat/test_generate_encounters.py`
- `combat/test_train_warmstart.py`
- `combat/test_mech_net.py`
- `combat/test_grid_train.py`

Run them through the wrapper (from `dofus-network/`):

```
tools/run_pytest_heavy.sh combat/test_env_mechanics.py -q
tools/run_pytest_heavy.sh combat/test_mech_net.py combat/test_grid_train.py -q
```

What `tools/run_pytest_heavy.sh` does, per its source:

- If ANY argument names a heavy suite, takes an exclusive flock on
  `/tmp/opencode/pytest-heavy.lock` (runtime path, created on demand) via
  `flock -x 9` and holds it for the whole pytest run, waiting indefinitely
  for a previous heavy run. Light suites run unlocked. Missing `flock` in PATH
  is a hard error (exit 127), never a silent unlocked run.
- Memory/thread caps are `setdefault` (caller env wins):
  `JAX_PLATFORMS=cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
  `OMP_NUM_THREADS=2`, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`,
  `PYTHONUNBUFFERED=1`. (The XLA flag was probed valid on jax 0.9.0; an
  unknown XLA_FLAGS entry aborts the run.)
- `PYTHON` env var overrides the interpreter (default `python3`, invoked as
  `python3 -m pytest` so cwd-based `combat.*` imports resolve).
- Appends `-p no:cacheprovider` unless the caller already passes `-p`.
- Exit status is pytest's exit status.
- `ensure_maps`: `data/maps` is gitignored (2,697 files, main checkout only),
  so a fresh linked worktree has none and suites fail with FileNotFoundError
  on `data/maps/100139008.json`. The wrapper symlinks the dir in from
  `$DOFUS_MAPS_DIR` or the main checkout (git-common-dir parent; `.worktrees/<id>`
  layout fallback). Read-only share; existing real dirs and working symlinks
  are untouched; a broken symlink is removed and re-provisioned. Absent
  everywhere, suites fail as before.

## gate.sh — the green decision

`gate.sh` (repo root; twin `gate.bat` runs on the embedded interpreter) is one
command that decides whether the tree is green; exits nonzero on failure.
Every argument passes through to `dofus-network/tools/gate.py` unchanged.

```
./gate.sh                 # local gate; JAX/Kaggle training suites are skipped
./gate.sh --training      # include those training suites (Kaggle/CI runs)
./gate.sh --list          # what would run
./gate.sh --only combat   # suites whose path matches
./gate.sh --strict        # warnings are failures
```

Interpreter preference order (Linux has no embedded interpreter):
`runtimes/python/bin/python3` -> `.venv/bin/python` -> `venv/bin/python` ->
`python/bin/python3` -> `python3` -> `python`. Hard error if
`dofus-network/tools/gate.py` is missing or no interpreter is found.

## sync / publish commands

Toolkit sync (`tools/sync_kaggle_toolkit.py`, G10 copy/pin matrix).
`kaggle/toolkit/` is a hand-assembled copy backing a published Kaggle dataset;
this tool writes down which file is a copy and which is dataset-specific:

```
python3 tools/sync_kaggle_toolkit.py --check   # report drift, write nothing (exit 1 on drift)
python3 tools/sync_kaggle_toolkit.py --write   # copy + write kaggle/toolkit/TOOLKIT_MANIFEST.json
```

- Runtime/training Python modules are mirrored, including new modules; a
  toolkit-only module is pinned, not deleted; `data/capabilities.json` copied;
  downloaded quest/subarea caches not refreshed; `data/maps/_index.json` and
  `dataset-metadata.json` pinned. Never deletes a file.
- The mirror has been absent from the tree since be6d7ad deleted
  `kaggle/toolkit/`; absent is the checked-in state, not drift: `--check`
  reports it as skipped and exits 0. `--write` still recreates sync files on
  purpose but cannot recreate the pinned files deleted with the mirror.
- Re-upload the dataset after a write if a kernel should consume it.

Encounter bundle (`tools/build_encounter_training.py`; full pipeline in
`docs/tools/pipeline.md`):

```
python3 tools/build_encounter_training.py [--tpu] [--only-classes a,b]
kaggle datasets create -p kaggle/encounter_training/dataset
kaggle kernels push -p kaggle/encounter_training
```

Full-training bundle (`tools/build_full_training.py`):

```
python3 tools/build_full_training.py
kaggle datasets create -p kaggle/full_training/dataset
kaggle kernels push -p kaggle/full_training
kaggle kernels output tajdinenizar/dofusfarm-full-training -p out/
```

Single-file map-attention entry (`tools/build_kaggle_entry.py`): re-run
whenever `kaggle/map_attention/` sources change; the regression gate verifies
the generated `kaggle/map_attention/kaggle_entry.py` is current.

Harvest/relaunch (`tools/harvest_kernels.py`, `tools/harvest_ladder.py`,
`tools/harvest_relaunch.py`):

```
python3 dofus-network/tools/harvest_kernels.py status [slot ...]
python3 dofus-network/tools/harvest_kernels.py pull <slot>
python3 dofus-network/tools/harvest_ladder.py <indir> --out <harvest.json>
python3 dofus-network/tools/harvest_relaunch.py inventory <slot_outdir>
python3 dofus-network/tools/harvest_relaunch.py stage <slot_outdir> <staging_dir> [--force]
python3 dofus-network/tools/harvest_relaunch.py plan <slot>
```

`harvest_relaunch.py plan` prints commands only — it never pushes. The
publish step it prints invokes `/home/sao/kaggle-out/final-publish/publish_final.py`
(outside the repo, present on disk at time of writing).

## Kaggle slot rules

Auth model (`tools/kaggle_fallback.sh`, mirrored exactly by
`tools/launch_pairs.py` and `tools/harvest_kernels.py`):

- 8 account slots, one Kaggle account per class pair (16 classes, builder
  discovery order): slot 0 = primary `~/.kaggle/access_token` (classes 1-2);
  slot 1 = `~/.kaggle/access_token_fallback` (classes 3-4); slots 2-7 =
  `~/.kaggle/access_token_fallback<N>` (classes 5-16).
- Run a command as a slot: `kaggle_as <slot> <args...>` (helper function in
  `tools/kaggle_fallback.sh`; slot 0 runs plain `kaggle`). Standalone exec
  mode: `tools/kaggle_fallback.sh run kernels status <slug>`.
- `kaggle_fb <args...>`: primary first, fallback only on failure;
  `use_fallback_if_needed` exports `KAGGLE_API_TOKEN` from the fallback token
  when primary quota TPU remaining == 0 or auth fails. Fallback path override:
  `KAGGLE_FALLBACK_TOKEN_FILE`.
- Token files live OUTSIDE the repo, chmod 600, never committed. No token is
  ever printed: `launch_pairs.py` username discovery runs `kaggle config view`
  with `KAGGLE_API_TOKEN` set from the slot's token file and extracts only the
  `username:` line, scrubbing the token from anything it captures.

Bundle placement:

- Per-account pair bundles render under `/tmp/opencode/pairbundles/slot<N>/`
  (`launch_pairs.py` `DEFAULT_OUT_ROOT`); `--out-root` must resolve under
  `ALLOWED_OUT_BASE = /tmp/opencode`. Bundles never land in the repo. The
  relaunch v9 root is `/tmp/opencode/pairbundles-v9` (the only place the
  slot-0 quota override applies).
- Harvest outputs land under `/home/sao/kaggle-out/slot<N>/` — `/tmp` on this
  host is a nearly-full tmpfs, so out-roots under /tmp are not used for pulls.

Quota / ladder budget:

- `launch_pairs.py --quota-hours H` (default 30.0) threads into every slot's
  `render_entry_to_dir(quota_hours=H)`; baked attempt cap =
  `clamp(floor((H-2h)/(n_classes*6*600s)), 8, 16)` (30h/2-class -> 14;
  10.67h -> 8 clamp floor). `--quota-hours-slot0 H` overrides slot 0 only.
  Per-slot dry-run output prints the baked `ladder_attempts_cap`.
- `harvest_relaunch.py plan <slot> --quota-hours-slot0 H` applies the same
  override on relaunch.
- The public dataset `tajdinenizar/dofusfarm-encounters-gen` is referenced by
  every slot's metadata; `launch_pairs.py` never stages or uploads a dataset.

## Related helper scripts (same directory)

- `tools/kaggle_gpu_watchdog.py`, `tools/kaggle_fight_calibration.py`,
  `tools/kaggle_mcp.py` — Kaggle-side monitoring/calibration/MCP helpers.
- `tools/eval_encounter_policy.py` — local checkpoint eval against
  `data/game_graph/encounters_heldout.npz`.
- `tools/build_empirical_kits.py`, `tools/augment_enemy_kits.py` — enemy kit
  corpora feeding the boss stage (`docs/data/game-graph.md`).