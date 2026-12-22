# CURRENT — current wiring snapshot

Verified against the tree on 2026-12-22 from the entry points and constants named
below. Line numbers move; symbols and environment variables are the contract.

## Services and ports

| service | entry point | default port | notes |
|---|---|---|---|
| Directive bridge | `desktop/agentbridge.cs` (`AgentDirectiveBridge`), client `dofus-network/agent/bridge.py` | `8893` fallback | host writes the chosen port to `bridge_port.txt`; `DOFUS_BRIDGE_PORTS` / `DOFUS_BRIDGE_BASE_PORT` override |
| Agent HTTP / brain daemon | `dofus-network/agent/serve.py` via `run_brain.py` | `8895` | `POST /brain/start`, `/brain/stop`; `GET /brain/status`, `/brain/health`; agent endpoints |
| Combat AI | `dofus-network/combat/combat_ai_server.py` | `8891` | loopback solver + learned ranker; `POST /v1/combat/decide` |
| Sentinel | `dofus-network/networkhealth/sentinel.py` | `8890` | health/telemetry and `nav.goto` name resolution |
| Relay | `scripts/cmd/dofus-net-proxy/` | `8880 + instance` | per-instance Go proxy, pinned egress and asset cache |

`run_brain.py` starts the agent service. `run_autopilot.py` restores the per-instance
launcher path the desktop host expects. The desktop AI panel launches one child loop
per selected instance with its own prompt file, stop file and log.

## Directive bridge

`desktop/agentbridge.cs` owns a loopback HTTP listener and dispatches one directive
to one client window. `scripts/mobile-disguise.js` implements `_agentHandlers` with
31<!--f:tools--> tool entries backed by the game client messages. The bridge serves only:

- `POST /directive` — execute one page handler with arguments and return a JSON
  envelope;
- `GET /agent/health` — liveness and instance summary.

There is no reset channel on the bridge. The combat brain's `/v1/combat/reset`
belongs to `combat/combat_ai_server.py` and is not reachable from agent directives.

## Data and runtime paths

- Per-user application data is resolved by `agent/paths.py::app_data_root`; the gate
  gives every suite a disposable profile so tests never touch a live profile.
- `dofus-network/data/` holds caches, capabilities, knowledge reports, mastery state
  and transition manifests. `data/maps/` is gitignored and symlinked by the gate in
  linked worktrees.
- Local trajectories live under `trajectories/` (gitignored runtime data where
  applicable); `data/evidence/live_sessions.jsonl` holds derived live totals.

## Desktop host

- `desktop/MainForm.cs` builds the instance grid, proxy supervisor and AI panel.
- `AgentDirectiveBridge` is implemented by `WebView2Backend` (Windows) and
  `Linux/LinuxWebViewBackend.cs` (Linux).
- `desktop/DeviceProfile.cs` and the page script provide the phone-like browser
  surface; `desktop/proxysupervisor.cs` ranks and fails over proxy candidates.
- `desktop/AiPanel.cs` / `desktop/AiSettings.cs` own per-instance prompts, AI on/off
  and shortcut actions (including F9 edit prompt).

## Agent loop

`agent/autopilot.py` observes, plans, guards, executes, settles, verifies and records
outcomes. `agent/executor.py` calls the bridge; `agent/schema.py` validates every
call; `agent/planner.py` and `planning/` produce quest/farm plans;
`agent/learning_services.py` wires experience, calibration and live taps.

## Measured tree facts

- Python: 604<!--f:py_files--> files, 287,114<!--f:py_lines--> lines in `dofus-network/` (excluding the
  kaggle mirror).
- C#: 79<!--f:cs_files--> files, 41,887<!--f:cs_lines--> lines across `desktop/` and `builder/`.
- Transition manifest: 890<!--f:transition_rows--> rows, 108<!--f:transition_segments--> segments,
  885<!--f:transition_actions--> actions.
- Tools: 31<!--f:tools--> capabilities in `data/capabilities.json`.
