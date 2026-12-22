# Live baseline — measured evidence and corrected arithmetic

This document records the live baseline captured from real sessions and the
corrections that followed. It is a baseline, not a claim about the current runtime;
re-run the capture commands before relying on it.

## 1. Evidence capture

The derived totals are committed in `dofus-network/data/evidence/live_sessions.jsonl`
by `tools/session_close.py`. The latest capture covers 5<!--f:live_logs--> logs,
105<!--f:live_sessions--> sessions, 3,823<!--f:live_steps--> steps (3,317<!--f:live_ok--> ok, 506<!--f:live_failed-->
failed), 554.6<!--f:live_wall_minutes--> wall minutes and 1,869<!--f:live_interventions--> manual
interventions. Recovery rows total 2,229<!--f:live_recovery_rows-->; recovery/replan accounts
for 51.8<!--f:live_budget_share-->% of steps.

| source | what it is |
|---|---|
| `dofus-network/trajectories/default.jsonl` | recorder view (observation + step rows) |
| `%LOCALAPPDATA%/DofusFarm/autopilot.jsonl` | loop view (step + decision rows) |
| `dofus-network/data/evidence/live_sessions.jsonl` | derived per-instance totals copied into the repo |

Re-derive the totals with:

```bash
cd dofus-network
python -m tools.session_close --help
python -m tools.session_report --help
python tools/damage_calibration.py --help
```

## 2. What the numbers said

1. **Quest objectives were the bottleneck.** The early live baseline showed zero
   objective completions across sessions; most recorded steps were reads or waits.
   `tools/recovery_report.py` now prints productive-action success separately from
   total step success.
2. **AFK/inactivity disconnects dominated.** Keep-alive behaviour and recovery
   routing were changed after this baseline; re-measure before claiming improvement.
3. **Quest-claim failures were a repair loop, not a new bug.** The retry bound was
   reset by scene resets; the loop re-sent refused claims hundreds of times.
4. **Dialog-close null dereferences** were fixed and covered by
   `tools/test_dialog_close.js`.
5. **Repair classification was incomplete.** Decision rows originally logged transport
   success instead of game-level outcome; the classifier and cause taxonomy were fixed.

## 3. Quest-start requests: corrected arithmetic

The original witness claimed that most accepted claims were quest starts. The
corrected measurement, kept here because the error is instructive:

- **366** such requests out of **11,395 recorded rows** — **3.21 % of the 11,395 recorded rows**.
- Start-shaped means the arguments are a quest id and nothing else.
- The retired claim and its earlier percentage arithmetic are not repeated here; the
  corrected split is talk 519 + reply 112 + close 148 + start 366.

## 4. Re-running the baseline

1. Run a live session with a fresh profile and close it cleanly so
   `tools/session_close.py` appends a capture row.
2. Re-run `python -m tools.doc_facts --render` if tagged totals in the docs should
   follow the new capture.
3. Compare against this baseline in `resume.md` and `KNOWN_GAPS.md`; do not overwrite
   dated results with new ones.
