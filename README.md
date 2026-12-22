# DofusFarm

A local research testbed that runs **Dofus Touch** as a real Cordova client inside a
desktop WebView host, routes its traffic through a local relay, and drives it with a
Python planner/agent stack. It is not an Android emulator: the game client is the
shipped web bundle served under `https://dofus.local/`, with a page script that
provides a phone-like browser surface and an in-page directive handler map.

## Components

| component | where | role |
|---|---|---|
| Desktop host | `desktop/` (C#, WinForms on Windows, Photino/GTK on Linux) | window manager, client bundle upkeep, per-instance profiles, proxy supervisor, loopback directive bridge |
| Client bundle | `desktop/client/`, `scripts/mobile-disguise.js` | served game client + injected page shim and `_agentHandlers` |
| Relay | `scripts/cmd/dofus-net-proxy/` (Go) | per-instance local proxy on port `8880+n`, egress selection, asset cache |
| Agent / brain | `dofus-network/agent/`, `dofus-network/planning/` | planner, prompt understanding, autopilot loop, learning services, HTTP service |
| Combat stack | `dofus-network/combat/` | vectorised fight env, deterministic solver, live policy, PPO trainer, mastery ledger |
| Sentinel | `dofus-network/networkhealth/` | local health/telemetry service on `127.0.0.1:8890` |
| Tooling | `tools/`, `dofus-network/tools/` | build/audit scripts, doc checks, gate, encounter pipeline |

The agent surface is 31<!--f:tools--> tools declared in `dofus-network/data/capabilities.json`
and implemented by `_agentHandlers` in `scripts/mobile-disguise.js`.

## Quick start

Build and test from the repository root:

```bash
./gate.sh --list
./gate.sh
./gate.sh --changed
```

Run the offline regression harness directly (from `dofus-network/`):

```bash
cd dofus-network
python -m agent.regression
python -m tools.doc_facts --check
python -m tools.docs_navigable --check
```

Root-side build/audit checks:

```bash
python tools/shipped_deps.py
node tools/test_session_login.js
dotnet build desktop/DofusFarm.Desktop.csproj
```

Windows release packaging is driven by `compile.bat`; Linux setup uses
`scripts/setup-linux.sh` and `start-linux.sh`.

## Runtime map

| service | entry point | default port |
|---|---|---|
| Directive bridge | `desktop/agentbridge.cs` (host-owned), `dofus-network/agent/bridge.py` (client) | `8893` fallback; real port in `bridge_port.txt` |
| Agent HTTP / brain | `dofus-network/agent/serve.py` via `run_brain.py` | `8895` |
| Combat AI | `dofus-network/combat/combat_ai_server.py` | `8891` |
| Sentinel | `dofus-network/networkhealth/sentinel.py` | `8890` |
| Relay | `scripts/cmd/dofus-net-proxy/` | `8880 + instance` |

The bridge serves only `POST /directive` and `GET /agent/health`; the agent cannot reset
a window or session through it. `run_brain.py` starts the agent daemon; the desktop AI
panel starts one child loop per selected instance and keeps prompts per instance.

## Repository map

- `desktop/` — C# host, installer/uninstaller, WebView2 and Linux backends, tests.
- `scripts/` — Go relay, `mobile-disguise.js`, client patch engine, setup scripts.
- `dofus-network/` — Python agent (`agent/`), AI (`ai/`), combat (`combat/`),
  planning (`planning/`), knowledge/network health, tools and tests.
- `docs/` — current module docs: `docs/agent/`, `docs/farm/`, `docs/combat/`,
  `docs/data/`, `docs/protocol/`, `docs/tools/`, plus this report
  [docs/AI_CLEANUP_AND_SELF_IMPROVEMENT.md](docs/AI_CLEANUP_AND_SELF_IMPROVEMENT.md).
- `dofus-network/docs/` — operating docs remade 2026-12-22: `CURRENT.md`,
  `HANDOFF.md`, `AI_ARCHITECTURE.md`, `KNOWN_GAPS.md`, `ARCH_REASSESSMENT.md`,
  `BASELINE.md`.
- `AGENTS.md` and `llms.txt` — agent-facing operating rules and documentation index.

## Documentation and checks

- [AGENTS.md](AGENTS.md) — commands, invariants, nested operating docs.
- [llms.txt](llms.txt) — one-line index of every active doc.
- [dofus-network/docs/HANDOFF.md](dofus-network/docs/HANDOFF.md) — orientation and
  verification commands for a new session.
- [dofus-network/docs/CURRENT.md](dofus-network/docs/CURRENT.md) — current wiring and
  ports verified from code.
- [dofus-network/docs/AI_ARCHITECTURE.md](dofus-network/docs/AI_ARCHITECTURE.md) — the
  prompt engine, planner, self-improvement and combat stack.
- [dofus-network/docs/KNOWN_GAPS.md](dofus-network/docs/KNOWN_GAPS.md) — open gaps and
  evidence.
- [dofus-network/docs/BASELINE.md](dofus-network/docs/BASELINE.md) — live evidence
  baseline and corrected arithmetic.
- [dofus-network/docs/ARCH_REASSESSMENT.md](dofus-network/docs/ARCH_REASSESSMENT.md) —
  architecture decisions and reassessment.

Current tree measurements: `{{py_files}}` Python files / `{{py_lines}}` lines in
`dofus-network/`, `{{cs_files}}` C# files / `{{cs_lines}}` lines, `{{go_lines}}` Go lines,
`{{js_lines}}` JavaScript lines, and `{{mutations}}` mutation targets.
