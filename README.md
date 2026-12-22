# DofusFarm

## 1. What it is
- Five components: Host (WinForms), Client (WebView2/Cordova under dofus.local), Relay (Go proxy :8880+n), Brain (Python agent), Sentinel (telemetry on 127.0.0.1:8890)
- Client not an emulator: Cordova bundle served over local origin, Edge renders it, shim makes it look like Android phone

## 2. Quick start

### Windows x64

Download `setup.exe` from the maintainer’s [GitHub Releases](https://github.com/saoxdxd2/dofus-emu/releases) when a Windows release is available. A source checkout contains the build tools. If there is no published installer, build from a Windows PowerShell with Git LFS, the .NET 10 SDK, the Windows .NET Framework C# compiler and Go available.

```powershell
git lfs install
git clone https://github.com/saoxdxd2/dofus-emu.git
cd dofus-emu
git lfs pull
.\compile.bat
if ($LASTEXITCODE -ne 0) { throw "The build failed. See the compiler output above." }
.\setup.exe
```

Setup may download WebView2 or Python dependencies on first install. For a new install, use the suggested per-user folder. When upgrading an older installation without an ownership record, setup uses a separate managed folder. The uninstaller retains user data and deletes installed files whose contents still match its records.

### Local AI and upgrades

In the desktop app, open the AI tab and select **Try example** to see the model's three highest-scoring actions. **Open snapshot** accepts your own JSON file, including a single saved game observation or a planner replay row with an `obs` field. A recording needs a current or ready quest objective. Both previews work with the game closed. To try the example from a source checkout, use your Python virtual environment and run

```powershell
python -m pip install -r requirements.txt
python dofus-network/run_brain.py --preview-example
```

The preview reads the original model and its label list locally, scores the snapshot, and exits. The standard requirements include NumPy and CPU ONNX Runtime. The desktop brain service supports local observation and preview and reports that live controls are unavailable.

To check a model against your own examples, save a JSON file such as `examples.json`. Give each snapshot an `expected_tool` when you know which action should come next.

```json
{
  "snapshots": [
    {
      "objective": {"type_id": 4, "map_id": 120},
      "state": {"map_id": 120, "level": 20, "inventory": {}},
      "expected_tool": "nav.goto"
    }
  ]
}
```

Run `python dofus-network/run_brain.py --replay examples.json` from the repository root. The summary gives the model hash, the number of labelled examples and how often its first choice matched the label. Unlabelled examples count towards the total number of snapshots. The replay writes an aggregate report in the user's DofusFarm data folder. Use saved sessions the model has never trained on when comparing two versions.

For a single saved snapshot or feature row, `python dofus-network/run_brain.py --audit FILE` also shows how the optional decision adjustments affect the ranking and when they defer a choice. On the original 3,719 held-out decisions with their episode history, the raw model matched 91.40% of labels. The adjusted ranking matched 90.21%. The desktop preview uses the raw model.

If you trained a version 1 diagnostic model, refit it from your labelled cases. Version 2 learns which remedy succeeded in each case. The older format used the preceding attempt as its target.

Local trajectories and learned state are stored in the user's DofusFarm data folder. **Before updating an older source installation, back up your own `dofus-network/data/learned_memory.json` and any local configuration or account files outside the checkout.** After updating, you can import your own memory once from the `dofus-network` folder.

```powershell
cd dofus-network
python -m agent.persistent_memory --import-legacy "C:\path\to\my-backed-up-memory.json"
```

The import refuses to overwrite an existing private memory file. An operator who uses an account list can put their own list in the per-user DofusFarm folder. Keep account and service credentials outside the source tree.

### Run from source
- Run: `DofusFarm.exe`, Settings → Network → Auto, Test for healthy candidate
- Instances: slot n → relay port base_port(8880)+n, profile dir `<app-data-root>/webview2_profiles/<instance>` (default root: `%LOCALAPPDATA%\DofusFarm` on Windows)
- Grid: 9 columns (Status, INSTANCE NAME, SLOT, HOST MEMORY, HOST CPU, DEVICE PROFILE, NETWORK, ACTION, AI); port not displayed as column but stored in InstanceModel.Port
- Shortcuts: F5 start, F6 stop, F7 order, F12 emergency, F8 dry run (virtual keys in ai_settings.ini); editor refuses duplicates
- AI indicator: nav-strip pill, 4 shapes: running/step N/hdv.list advanced (model), idle, stopped/last step N, waiting for first step; aggregates N running across slots

## 3. Architecture
- Host ↔ WebView2 client, one relay per instance on 8880+n
- ProxySupervisor (C#): auto probe exit IP + latency, reject own-IP, rank local tunnel first then lowest latency, re-test every 45s, fail-over on switch (rebuilds relays on same ports)
- Modes: auto (default), wireproxy (bin\warp\wireproxy.exe → SOCKS5, no Windows routing), warp (system WARP via warp-cli, takes over all routing), custom (upstream= or proxies.txt round-robin), direct (IP exposed)
- Measured: TCP proxy works; WARP blocked on this host; supervisor re-probes and switches same day

### Runtime path

1. `MainForm` initializes the WebView2 backend, starts the C# proxy supervisor, and binds the loopback agent bridge. Each client instance gets an isolated WebView2 profile and a Go relay on its instance port.
2. The agent bridge receives Python tool directives at `/directive`, checks the shared local bearer secret, selects the requested client instance, and invokes `window.__agentDirective(...)` in that page. It publishes its actual port in `bridge_port.txt` under the shared app-data root (`DOFUS_APP_DATA_ROOT`, or the platform's per-user `DofusFarm` directory); consumers must read that file because the default port can be occupied.
3. When AI starts, `AiPanel` launches `dofus-network/run_brain.py` as a loopback observation-only service for health, observation, and preview requests. `run_brain.py` adds `--brain`; `agent.serve` maps that flag to observation-only mode, so `/agent/observe` and `/agent/preview` are available but live control and `/brain/start` are rejected. The AI panel's offline preview buttons run separate one-shot `run_brain.py --preview...` commands. Although `agent.brain_daemon.BrainDaemon` implements multi-instance control, this service entrypoint does not construct or attach one.
4. Therefore, the current live autopilot path is one `run_autopilot.py` child per selected instance. Each child sends directives through the C# bridge and records its own trajectory. The observation/preview service is not the process running those live loops. Controller, objective, experience, and schedule files are scoped by instance; a shared key helper preserves ordinary slot filenames and hashes unusual names before using them as path components. This keeps separate child processes from racing over instance state and contains arbitrary CLI instance names.

### Local service ports

| Service | Default | Override | Role |
| --- | ---: | --- | --- |
| Per-instance Go relay | 8880 + slot | `network.ini` / `DOFUS_BASE_PORT` | WebView2 network traffic |
| Sentinel | 8890 | `DOFUS_SENTINEL_PORT` | Sentinel health and command endpoints |
| Combat AI | 8891 | `DOFUS_BRAIN_PORT` | Live combat decision requests |
| C# agent bridge | 8893 | `DOFUS_BRIDGE_BASE_PORT` or `DOFUS_BRIDGE_PORTS` | Python-to-WebView2 directives; actual port is published in `bridge_port.txt` |
| Python agent observation/preview service | 8895 | `DOFUS_NET_DAEMON_PORT` | Health, observation, and preview requests; live autopilot runs in per-instance child processes |

The desktop agent and bridge processes use the per-user `DofusFarm` data directory for their shared secret and runtime state. The Node service under `server/` is a separate loopback testbed; its documented gate status says it is not yet wire-compatible with the Dofus Touch 1.75 login and map flow.

## 4. Relay
- Go binary: HTTP CONNECT proxy with CONNECT support, asset cache in asset_cache/ (hard-linked mirror at files/<host>/<path>, negative cache for 403/404, neighbour-map prefetch, graph crawler, mods rules.json)
- Fail-closed: dials refused with error when upstream dead, not retried direct; -allow-direct is opt-out and logs every fire
- Modes table: auto/wireproxy/warp/custom/direct — Windows routing? auto=no, wireproxy=no, warp=yes, custom=no, direct=no

## 5. AI stack
- Budgets: ~150 MB RAM, decision within game-tick latency
- The offline preview loads `models/tool_policy.onnx`. The input combines 42 state features with eight 28-feature history entries. The policy produces scores for 21 actions. The separate encoder and legacy live planner have different runtime requirements.
- Planner: AND/OR search over game DB, kamas/min pivot = best (dropped×rate×kills/min) × farming vs buying; level-1→level-200 item: buy in 369 min farming Boufton Pâlichon at 113/min
- Knowledge base: 32.6 MB on disk (data/kb/dofus_kb.npz 250KB + dofus_names.bin 2.7M = 2.95M); 5.3 MB in RAM via compact typed arrays + 1 name blob (23× less than json.load); verified via data/kb/dofus_kb.npz and data/kb/dofus_names.bin
- 31 tools (capabilities.json): knowledge.search/local, nav.goto/directive, nav.follow/directive, quest.list/local, quest.advance/directive, farm.start/directive, farm.stop/directive, fight.join/directive, fight.pass/directive, inv.list/directive, inv.sell/directive, inv.equip/directive, hdv.scan/directive, hdv.list/directive, hdv.buy/directive, hdv.prices/directive, chat.say/directive, state.snapshot/directive, safe.stop/directive, knowledge.remember/local, knowledge.forget/local, fight.state/directive, fight.plan/local, fight.estimate/local, tap.interactive/directive, ui.tap/directive, ui.icons/directive, shop.buy/directive, ui.close_window/directive, ui.accept_window/directive, ui.press_escape/directive
- Agent loop: observe→choose→guard→execute→settle→verify→decide; settle re-observes after world-changing tool; no wall-clock budget (steps=0=unlimited); stops when goals met, progress stalls, or stopped; every step logged to autopilot.jsonl with observation/call/latency/label

## 6. Network layer
- Three layers: relay (Go, CONNECT+CONTROL), supervisor (C#, probe+rank+failover), modes (auto/wireproxy/warp/custom/direct)
- Relay rewrites dofus.local:443 → dt-proxy-production-login.ankama-games.com:443
- Egress: socks5:// (local resolution, Cloudflare SOCKS cannot resolve Ankama by name), http:// CONNECT (optional creds), fail-closed
- Fail-closed: no retry direct; -allow-direct opt-out logs every fire
- Cache: asset_cache/ with .meta sidecar, hard-linked mirror at files/<host>/<path>, negative cache for 403/404, neighbour-map prefetch, graph crawler, mods rules.json for CDN rewrite
- Supervisor candidates: userspace tunnel, configured upstream, proxies.txt entries; probe real exit IP + latency; reject candidate whose exit IP equals this machine's own; rank: local tunnel first, then lowest latency; re-test every 45s; fail-over rebuilds relays on same ports
- Directives: POST http://127.0.0.1:8893/directive (live port from bridge_port.txt, defaults to 8893); envelope: {id, ts, directive, tool, args, source, target_instance}; response: {ok, id, target, result:{ok,data,error,at}, snapshot}

## 7. Client bundle updates

The desktop and Linux web updaters read the release's `manifest.json`. Each asset has its own version token. A changed stylesheet, a newly listed image, or a missing file can trigger an update even when the JavaScript version stays the same. The Linux web updater checks each installed copy of `www`.

The updater downloads and validates changed files before replacing installed files. It writes `client_version.json` after installing the assets. If a download fails, retry the update. If a process stops during installation, restart the same updater so it can recover its transaction. The desktop's `no-client-update.flag` allows checks while pausing installation. Its `build/script.js.bak` stores the original script used for local recovery.

On Linux, the launcher's Python sync step archives the build script, stylesheet and release metadata. It updates the receipts for the two files it manages and preserves other installed assets. A stylesheet-only release gets its own archive. `python3 tools/sync_client_build.py --check-only` reports a pending sync with exit code 2. The build stamp records the source build and the per-file receipt records the installed asset versions.

## 8. Configuration reference
- network.ini: mode(=auto), socks_port(40000), upstream(empty=proxies.txt), base_port(8880), fail_closed(1), extra_args(empty), wireproxy_conf(empty), log_path(empty), exit_proxy(empty)
- Key mapping: base_port→-port, log_path→-log, fail_closed→absence of -allow-direct
- ai_settings.ini: mode, target_slot, policy(=planner), dry, steps(0=unlimited), goals, order, shortcut.<action> as virtual-key ints
- client-version.ini (optional): pins version without rebuild (app=3.15.0, code=3015000, build=1.75.2)
- Environment: DOFUS_APP_DATA_ROOT(shared per-user data root for host, bridge and Python), DOFUS_FARM_HOME(alternate install root), DOFUS_EVIDENCE(root of out-of-repo evidence, default ~/dofus-evidence), DOFUS_BOARDS(fight_board file, default %LOCALAPPDATA%\DofusFarm\fight_boards.jsonl), ANDROID_SDK_ROOT/ANDROID_HOME (legacy only); `LOCALAPPDATA` supplies the Windows default when `DOFUS_APP_DATA_ROOT` is unset; `DOFUS_LOCAL_SECRET_FILENAME` optionally selects the shared bearer-token filename

`DOFUS_APP_DATA_ROOT` may be relative; the desktop resolves it from its working directory and passes the absolute path to child processes.

## 9. Troubleshooting
- No healthy egress: Settings → Network → Test; read per-candidate reasons
- Instance won't start: fail-closed with no candidate; switch to custom + proxies.txt
- Tunnel listening but not passing traffic: ISP drops WARP UDP → use custom + live proxy, or system WARP (uses 443)
- WiFi died after enabling WARP: Settings → Repair my network (warp-cli disconnect, sc stop CloudflareWARP, flush DNS, probe ankama.com + 1.1.1.1:443), then stay on auto/wireproxy
- Black screen, no error: [UPDATER] lines; DofusFarm.exe --bundle-selftest
- Login fails right after client update: updater re-applies patches; verify [UPDATER] patched staged bundle
- Guest login 403: guest quota for your IP exhausted; use real account or wait
- SOCKET_LOST: malformed appVersion param; version param must be emitted last
- Relay port already in use: stale dofus-net-proxy.exe killed on launch
- Two hosts fighting: Windows uses a global mutex keyed to the shared app-data root; Linux holds `host.lock` under that root
- AI loop exits immediately: check `ai_goals.txt` and `AUTOPILOT_STOP[.<instance>]` under the shared app-data root, plus `REPO_ROOT\AUTOPILOT_STOP` (CLI default)
- Every directive fails though UI looks normal: read `bridge_port.txt` under `DOFUS_APP_DATA_ROOT`, or the platform's per-user `DofusFarm` data directory (Windows default: `%LOCALAPPDATA%\DofusFarm`); default port is 8893, but the bridge may choose another port, so hardcoded 8893 anywhere is a bug
- Pill says running but nothing moves: check for "AI running - waiting for the first step" and the observation-service message followed by per-instance child startup in AI console

## 10. Tests and self-checks

To reproduce the default Linux package checks, run these commands from the repository root with Python 3.11. The fixture step retrieves the pinned public test inputs. Once those inputs are available locally, the package suites can run offline.

```sh
python -m pip install -r requirements-gate.txt
python tools/prepare_gate_fixtures.py --artifacts --fetch
python dofus-network/tools/gate.py --strict --skip-regression
```

- Bundle selftest: `DofusFarm.exe --bundle-selftest`, read bundle-selftest.txt
- AI status selftest: `DofusFarm.exe --ai-status-selftest`; outputs: idle form "AI stopped - last step 42", running form "AI running - step 42 - hdv.list advanced (model)", no log "AI idle", first step "AI running - waiting for the first step"
- Relay tests: `cd scripts && go test ./...`
- Agent offline (no game, no network, no torch): `cd dofus-network && python -m agent.regression && python -m advisor selftest`
- Old gate removed 2026-10-25: `agent.smoke_verifier`, `agent.selftest`, `networkhealth.selftest` no longer exist; replaced by `agent.regression` (loop/verifier contract + 31-tool vocabulary + combat/data suites + C# host compile + Kaggle mirror drift) and `advisor selftest` (91 checks)

## 11. Known limits
- One account per slot; host claims accounts so two instances cannot use same login
- Guest accounts die on update (server-side); update wipes them
- Pool is public proxies: slow, shared, die often; Scan proxies.txt prunes them; nothing makes a free proxy reliable
- Verifier head not yet a learned improvement: GUI auto-loads verifier_head.onnx but 1.0 accuracy is circular (rule labels on rule features); read-only tools never model-labelled; see KNOWN_GAPS G6
- Drift prints REPLAN; one line of wiring needs a live plan to mean anything
- Two models measured at 95.3 MB; 137 MB design budget holds only on this machine with these artifacts
- Legacy Android path unmaintained and excluded from default build; --include-legacy-emulator puts it back; engine selector removed from UI

## 12. Documentation index
- Current product and runtime map: this README
- [Brain daemon design and historical verification](dofus-network/docs/BRAIN_DAEMON.md) — the daemon implementation exists, but the current desktop does not attach it to `agent.serve`
- [AI architecture and evidence](dofus-network/docs/AI_ARCHITECTURE.md) — model, policy and measurement details; runtime caveat at the top
- [Historical runtime wiring snapshot](dofus-network/docs/CURRENT.md) — 2026-10-26 snapshot, not current operational guidance
