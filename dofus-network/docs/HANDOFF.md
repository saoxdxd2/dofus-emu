# HANDOFF — read this first

**Updated:** 2026-12-22. This document routes a new session to the current docs and
the commands that turn claims into facts. The restored pre-wipe documents were stale;
these files were remade from the current tree.

## 1. What this project is

DofusFarm runs the real Dofus Touch Cordova bundle in a desktop WebView (Edge
WebView2 on Windows, Photino/GTK on Linux), served from disk under
`https://dofus.local/` with an injected page script that presents a phone-like
surface. Every packet goes through a local Go relay. A Python agent drives the game
through 31<!--f:tools--> tools over a loopback directive bridge.

The harness supplies data and tools; the planner and policies make decisions.

## 2. Verify before trusting

Run from `dofus-network/`:

```bash
cd dofus-network
python -m agent.regression
python -m tools.doc_facts --check
python -m tools.docs_navigable --check
```

From the repository root:

```bash
./gate.sh --list
./gate.sh
./gate.sh --changed
python tools/shipped_deps.py
```

`agent.regression` is the offline contract harness (about 2,499<!--f:gate_checks--> checks when
last recorded). `./gate.sh` runs every discovered `test_*.py` suite, the node test
tier, the docs integrity suite and `agent.regression`; see `dofus-network/tools/AGENTS.md`
for the current flags and scheduling rules.

## 3. Current state

- Agent surface: 31<!--f:tools--> tools, `_agentHandlers` in `scripts/mobile-disguise.js`.
- Prompt understanding: `agent/prompt_engine.py` handles multilingual cues, negation,
  entity grounding and slot extraction; `agent/self_improve.py` updates a JSON phrase
  table and gates candidate promotion on held-out score and calibration.
- Combat: `combat/battle_solver.py` is the deterministic incumbent; the learned ranker
  and value heads are evaluated against it. `combat/mastery.py` tracks per-target
  records and curriculum tiers.
- Knowledge coverage: `tools/knowledge_coverage.py` reports catalogue/database
  consistency and name grounding; the latest report is
  `data/knowledge/coverage_report.json`.
- Desktop AI UI: per-instance prompts (`prompt.<instance>`), F9 edit-prompt shortcut,
  per-instance AI on/off and start/stop wiring are in `desktop/AiPanel.cs` and
  `desktop/AiSettings.cs`.

Live evidence capture (`data/evidence/live_sessions.jsonl`) is historical: the last
capture covers 105<!--f:live_sessions--> sessions, 3,823<!--f:live_steps--> steps,
554.6<!--f:live_wall_minutes--> wall minutes and 1,869<!--f:live_interventions--> manual interventions.
Treat it as a baseline, not as proof of current live behaviour.

## 4. Where to read next

| question | file |
|---|---|
| What runs, on what port, wired how | [CURRENT.md](CURRENT.md) |
| What the AI stack is and what is shipped | [AI_ARCHITECTURE.md](AI_ARCHITECTURE.md) |
| What is broken or unproven | [KNOWN_GAPS.md](KNOWN_GAPS.md) |
| Live baseline and corrected arithmetic | [BASELINE.md](BASELINE.md) |
| Architecture decisions and status | [ARCH_REASSESSMENT.md](ARCH_REASSESSMENT.md) |
| Session snapshot and next steps | [../../resume.md](../../resume.md) |
| Module docs | [../docs/](../../docs/) and [../../llms.txt](../../llms.txt) |
| Operating rules | [../../AGENTS.md](../../AGENTS.md), [../../rules.md](../../rules.md) |

## 5. Private vocabulary

| term | means |
|---|---|
| **solver** | `combat/battle_solver.py`, deterministic beam search over one turn |
| **residual** | `live_policy._hp_choice`: pick the plan with the largest projected HP differential |
| **the gate** | `gate.sh` / `dofus-network/tools/gate.py` (all suites) or `agent/regression.py` (contract harness); `agent/gate.py` is a separate shadow veto |
| **fact tag** | `value<!--f:name-->`, checked by `tools/doc_facts.py` |
| **G-numbers** | entries in [KNOWN_GAPS.md](KNOWN_GAPS.md) |
| **bridge** | loopback `POST /directive` / `GET /agent/health` served by `desktop/agentbridge.cs` |
| **toolkit mirror** | `kaggle/toolkit/`, absent from the tree; `tools/sync_kaggle_toolkit.py --check` skips while absent |

## 6. Next steps

1. Re-run a live session and replace the historical baseline with fresh evidence.
2. Finish the bridgenav fix and its node test (see KNOWN_GAPS G3).
3. Promote a verifier head only after live or human labels satisfy the contract.
4. Re-derive the advisory hardcodes tracked by the advisory suites.
