# Session snapshot — 2026-12-22

## Index

| § | what it covers |
|---|---|
| **1** | Current state |
| **2** | Verification commands |
| **3** | Live evidence baseline |
| **4** | Tree measurements |
| **5** | Known gaps and next moves |

## 1. Current state

This is the fresh snapshot after remaking the documentation set and upgrading the
gate. The previous restored docs were stale copies from before the docs wipe; they
were replaced with docs written from the current tree.

What works today:

- Desktop host builds for both targets (`net10.0` and `net10.0-windows`), with
  per-instance AI prompts, F9 edit-prompt shortcut, per-instance on/off and start/stop
  wiring.
- Prompt engine and self-improvement are implemented and tested (`agent/prompt_engine.py`,
  `agent/self_improve.py`, `ai/self_improve.py`, `ai/idle_trainer.py`).
- Combat mastery ledger and curriculum are wired (`combat/mastery.py`), with a real
  ledger read of 9 targets, 4 mastered, 0/215 bosses beaten.
- Knowledge coverage audit reports catalogue/database sync and 0 wrong resolutions
  (`tools/knowledge_coverage.py`, `data/knowledge/coverage_report.json`).
- Gate runs discovered suites, node tests, docs integrity and regression, with
  adaptive jobs/timeouts, heavy-suite flock, history and `--changed`.

## 2. Verification commands

Run from the repository root:

```bash
./gate.sh --list
./gate.sh
./gate.sh --changed
./gate.sh --training
```

Run the offline contract harness and doc checks from `dofus-network/`:

```bash
cd dofus-network
python -m agent.regression
python -m tools.doc_facts --check
python -m tools.docs_navigable --check
```

Root-side checks:

```bash
python tools/shipped_deps.py
node tools/test_session_login.js
dotnet build desktop/DofusFarm.Desktop.csproj
```

Note on tools directories: this repo has two `tools/` directories — the root `tools/`
holds build/audit scripts and node tests, while `dofus-network/tools/` holds the
Python agent tooling and gate. The live read-out commands below use the right one:

```bash
cd dofus-network
python -m tools.quest_witness --help
python -m tools.session_report --help
cd ..
python tools/damage_calibration.py --help
```

## 3. Live evidence baseline

The committed capture in `data/evidence/live_sessions.jsonl` is historical:

| measure | value |
|---|---|
| logs | 5<!--f:live_logs--> |
| sessions | 105<!--f:live_sessions--> |
| steps | 3,823<!--f:live_steps--> |
| ok / failed | 3,317<!--f:live_ok--> / 506<!--f:live_failed--> |
| wall minutes | 554.6<!--f:live_wall_minutes--> |
| manual interventions | 1,869<!--f:live_interventions--> |
| recovery rows | 2,229<!--f:live_recovery_rows--> |
| top slot interventions | 1,079<!--f:live_top_slot_interventions--> |
| recovery/replan share of steps | 51.8<!--f:live_budget_share-->% |

The capture is quoted by tag so it cannot drift from the JSONL file. A fresh live
session is the next evidence step; see `dofus-network/docs/BASELINE.md`.

## 4. Tree measurements

- Tools: 31<!--f:tools--> capabilities.
- Python: 604<!--f:py_files--> files / 287,114<!--f:py_lines--> lines in `dofus-network/`.
- C#: 79<!--f:cs_files--> files / 41,887<!--f:cs_lines--> lines.
- Go/JS: 5,288<!--f:go_lines--> / 25,468<!--f:js_lines--> lines.
- Mutation targets: 795<!--f:mutations-->; dispatched snippet tests: 136<!--f:snippet_tests-->.
- Transition manifest: 890<!--f:transition_rows--> rows, 108<!--f:transition_segments--> segments,
  885<!--f:transition_actions--> actions.

## 5. Known gaps and next moves

1. Re-run a live session to replace the 2026-11-12 capture (G7).
2. Restore the bridgenav fix and `tools/test_map_details.js` (G3).
3. Build a live/human validation contract before promoting the verifier head (G4).
4. Derive the advisory hardcodes in `combat/grid_train.py` and effect-id constants (G5).
5. Run `./gate.sh --training` on the Kaggle/CI tier before trusting training suites (G6).

See `dofus-network/docs/KNOWN_GAPS.md`, `dofus-network/docs/HANDOFF.md` and
`llms.txt` for the full map.
