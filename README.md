# DofusFarm

A Windows host that runs **Dofus Touch** as a real browser client, relays every
packet through a local proxy that never leaks your address, and drives the game
with a small language model plus a deterministic planner — including an
autonomous loop that chooses its own actions and labels the outcome.

---

## Table of contents

1. [What it is, precisely](#1-what-it-is-precisely)
2. [Quick start](#2-quick-start)
3. [Architecture at a glance](#3-architecture-at-a-glance)
4. [Repository map](#4-repository-map)
5. [The host application](#5-the-host-application)
6. [The client, and how it is disguised](#6-the-client-and-how-it-is-disguised)
7. [The updater (and why updates used to break everything)](#7-the-updater-and-why-updates-used-to-break-everything)
8. [The network layer](#8-the-network-layer)
9. [The AI stack](#9-the-ai-stack)
10. [The agent loop and the second agent](#10-the-agent-loop-and-the-second-agent)
11. [Data: what is recorded and where](#11-data-what-is-recorded-and-where)
12. [Build and release](#12-build-and-release)
13. [Configuration reference](#13-configuration-reference)
14. [Troubleshooting](#14-troubleshooting)
15. [Tests and self-checks](#15-tests-and-self-checks)
16. [Known limits](#16-known-limits)
17. [Documentation index](#17-documentation-index)
18. [Third-party components](#18-third-party-components)

---

## 1. What it is, precisely

Five things, in one process tree:

| # | thing | runs as | what it does |
|---|---|---|---|
| 1 | **Host** (`DofusFarm.exe`) | WinForms, one process | instance grid, AI panel, settings, shortcuts, logs |
| 2 | **Client** (WebView2) | one child window per instance | the real Dofus Touch bundle, served from disk, running in Edge's engine |
| 3 | **Relay** (`dofus-net-proxy.exe`) | one child process per instance | HTTP/CONNECT proxy on `127.0.0.1:8880+n`, asset cache, egress |
| 4 | **Brain** (`dofus-network/`) | Python, spawned on demand | encoder policy, planner, knowledge base, agent loop |
| 5 | **Sentinel** (`networkhealth/sentinel.py`) | Python, port 8890 | long-lived health/telemetry service |

The client is not an emulator. There is no Android, no APK, no QEMU in the
default build: the Cordova bundle is served over a local origin (`dofus.local`),
Edge renders it, and a shim makes the browser look like an Android phone.

---

## 2. Quick start

### Install (end user)

1. Run `setup.exe` (65,911,808<!--f:setup_bytes--> B, measured 2026-11-18). It unpacks the
   runtime, the client bundle, the relay, the proxy binaries, a standalone Edge
   WebView2 payload and the Python agent into the install folder.
   The pip step installs `requirements.txt` only -- numpy and requests, ~32 MB installed. It does
   not install torch: measured, every core entry point (brain daemon, autopilot, agent HTTP, combat
   brain, Sentinel) imports with `sys.modules['torch'] = None`. Training, export and the optional
   torch policy implementations use `requirements-ai.txt` (sizes and reasons per package are
   written in that file), applied by `install-python-ai.bat`. `start-sentinel.bat` no longer
   preflights that tier because the Sentinel does not need it.
2. Launch `DofusFarm.exe`.
3. **Settings → Network**: leave the mode on **Auto**. Press **Test**; you want
   `active: …` and at least one healthy candidate.
4. **Instances → Add slot**, then **Launch**.
5. First launch takes a while: the client bundle is verified, the relay starts,
   the profile is created under `%LOCALAPPDATA%\DofusFarm\webview2_profiles\`.

### Build from source (developer)

```bat
compile.bat            :: Build.exe + DofusFarm.exe + uninstall.exe + setup.exe
compile.bat --include-legacy-emulator   :: adds the stripped Android path (~1.2 GB)
```

Requirements: .NET Framework 4.x (or any .NET SDK for Roslyn), Go 1.21+ for the
relay, Node (only for the build-time patch engine), Python 3.11 for the brain.
The builder picks Roslyn automatically when a .NET SDK is installed and falls
back to the legacy C# 5 compiler otherwise.

---

## 3. Architecture at a glance

```
                        ┌──────────────────────────────────────────┐
                        │ DofusFarm.exe (WinForms)                 │
                        │  Instances | AI | Settings | Shortcuts   │
                        └───────┬───────────────┬──────────────────┘
                                │               │
             one per instance   │               │  spawns on demand
                    ┌───────────▼──────┐   ┌────▼───────────────────┐
                    │ WebView2ClientForm│   │ run_autopilot.py       │
                    │  CoreWebView2     │   │  agent.autopilot       │
                    │  + mobile-disguise│   │  agent.verifier        │
                    └───────────┬──────┘   └────┬───────────────────┘
                                │ HTTP proxy    │ HTTP directives
                    ┌───────────▼───────────────▼───────────────────┐
                    │ dofus-net-proxy.exe  :8880+n                  │
                    │  routing, asset cache, egress, fail-closed     │
                    └───────────┬───────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │ ProxySupervisor (C#)  │  picks + keeps egress
                    └───────────┬───────────┘
                                │
              ┌─────────────────┼──────────────────┐
              │                 │                  │
      userspace WireGuard   HTTP/SOCKS proxy   (never) direct
      bin\warp\wireproxy    proxies.txt
```

### Ports

| port | owner | purpose |
|---|---|---|
| 8880 + slot | relay | HTTP/CONNECT proxy the client is pointed at |
| 8890 | Sentinel | health/telemetry HTTP service |
| 8891 | Combat AI | `POST /v1/combat/decide` (solver → ranker → live policy) |
| 8893…8899 | directive bridge | `POST /directive` → client tool calls. `desktop/agentbridge.cs:39` walks `CANDIDATE_PORTS {8893…8899}` and publishes the winner to `bridge_port.txt` — **read that file, never hardcode a port**; measured `8896` on this machine 2026-10-30 |
| 8895 | agent HTTP | `python -m agent.serve` — stdlib front for the agent layer |
| 40000 | tunnel | local SOCKS5 (userspace WireGuard or system WARP) |
| 5554 + 2·(slot−1) | legacy Android | emulator console ports, derived in `farmengine.cs:1571` (only with `--include-legacy-emulator`) |

(8892 was the old ModernBERT stance server — retired; combat moved to 8891. Full
topology and entry points: `dofus-network/docs/CURRENT.md` §1.)

---

## 4. Repository map

```
/
├─ DofusFarm.exe              host (built)
├─ dofus-net-proxy.exe        relay (built from scripts/dofus-net-proxy.go)
├─ setup.exe                  installer (65,911,808<!--f:setup_bytes--> B, measured 2026-11-18)
├─ uninstall.exe
├─ compile.bat                one-click build
├─ network.ini                egress configuration (see §13)
├─ ai_settings.ini            AI panel state + shortcuts
├─ proxies.txt                upstream proxy pool, one per line
├─ accounts.txt               optional login:password pairs per slot
├─ manual-login.flag          optional; disables auto-login / guest seeding
├─ no-client-update.flag      disables the bundle updater
├─ asset_cache/               relay cache (assets, .meta, proxy.log)
├─ builder/                   Build.cs → Build.exe (the whole pipeline)
├─ desktop/                   C# host sources (23,919 lines, measured 2026-11-07)
│  ├─ mainform.cs             shell, grid, nav, launch paths
│  ├─ pages.cs                Settings / Shortcuts / Logs pages
│  ├─ aipanel.cs              AI page + AiSettings
│  ├─ farmengine.cs           engine: instances, relays, tunnels, proxies
│  ├─ proxysupervisor.cs      egress selection + failover
│  ├─ netsettings.cs          network.ini model
│  ├─ clientbundle.cs         transactional updater + runtime patcher
│  ├─ WebView2ClientForm.cs   the client window (3,437 lines)
│  ├─ WebView2Backend.cs      instance lifecycle + the disguise injection
│  ├─ agentbridge.cs          directive HTTP bridge
│  ├─ prioritygovernor.cs     CPU/RAM arbitration across instances
│  ├─ watchdog.cs             hang detection
│  ├─ hardware.cs             device profiles (Samsung/Xiaomi/…)
│  ├─ installer.cs            setup.exe logic
│  └─ client/www/             the served client bundle
├─ scripts/
│  ├─ dofus-net-proxy.go      the relay (3,500 lines, measured 2026-11-07)
│  ├─ mobile-disguise.js      injected into the client page
│  └─ *.go, *.py              protocol probes, proxy tools, data extraction
├─ tools/
│  ├─ patch-engine.js         build-time bundle patches
│  ├─ make-patch-rules.py     extracts them → patch-rules.json/.txt
│  └─ apply-patch-rules.py    reference implementation of the runtime patcher
├─ bin/warp/                  wireproxy, wgcf, warp-plus + configs
├─ bin/webview2/              Edge WebView2 bootstrapper
├─ runtimes/                  embedded Python (3.11) + win-x64/x86 helpers
├─ data/                      live evidence exports (data/live_evidence)
└─ dofus-network/             the brain (Python; see §9)
   ├─ agent/                  loop, planner, executor, scheduler, daemon, gate
   ├─ ai/                     encoders, ONNX policies, guard policy, training tools
   ├─ advisor/                gear/economy advisor + its own selftest
   ├─ combat/                 combat data, damage math, fight policy, boss bench
   ├─ planning/               bandit, economy, experience, graph memory, schedule
   ├─ navigation/             world/quest/resource graphs + intent engine
   ├─ net/                    relay orchestrator
   ├─ sim/                    decision/rollout simulation
   ├─ knowledge/              knowledge store, schema and build
   ├─ networkhealth/          RTT/loss forecaster + sentinel (port 8890)
   ├─ networkhealth_artifacts/  **absent on this machine (checked 2026-10-30)** — §9.5 describes the run that produced it, and G5 is that the forecaster is dark
   ├─ models/                 encoder, ONNX exports, verifier baseline
   ├─ data/                   runtime state: capabilities, gate record, knowledge index
   ├─ benchmarks/             stored duel/encounter benchmark JSON
   ├─ colab/                  GPU training notebooks + scripts (encoder30, networkhealth)
   ├─ kaggle/                 Kaggle dataset/kernel payloads + the synced toolkit
   ├─ tools/                  research and operations scripts (§10.1)
   ├─ trajectories/           play + synthetic + agent step logs — 39 files, 256,733 rows (measured 2026-11-07)
   └─ docs/                   all design docs (see §17)
```

Two tracked trees sit outside the shipped runtime: `NLP/` holds the Polyglot-0
weight-space-programming experiments, and `.workbuddy-ai/` holds the WorkBuddy
assistant's session memory. Neither is imported by the agent.

---

## 5. The host application

### Window shell

A single window with a top nav strip and five pages. Pages are built once and
toggled, not recreated: the grid keeps its selection and the AI panel keeps its
process handle.

| page | what it holds |
|---|---|
| **Instances** | toolbar + instance grid. Nothing else competes for rows. |
| **AI** | mode, targets, dry-run, goals, quick actions, output. There is **no policy dropdown and no step-budget field** — `aipanel.cs:66-70` pins `Policy = "planner"` and `Steps = 0`, so the GUI always runs Full Auto on the planner; `--policy` / `--steps` are CLI-only |
| **Settings** | login flags, network card, folders, AI reset |
| **Shortcuts** | one row per action; press a key to rebind |
| **Logs** | live tail of `DofusFarm.log` and `autopilot.jsonl` |

Pages that show live state refresh when opened (`ShowPage` → `ReloadState`), not
on a hidden timer — a hidden page polling the disk is pure waste.

### Instance model

The grid is 12 columns and **none of them is a port** (`mainform.cs:776-798`): STATUS,
INSTANCE NAME, SLOT, HOST MEMORY, HOST CPU, DEVICE PROFILE, NETWORK, then Edit / Clone /
Reset / Delete. Each instance carries a name, a slot, memory/CPU, an optional
per-instance proxy, and a phone profile. Slot index *i* (1-based) maps to:

```
relay port  = base_port (default 8880) + slot
sdk port    = 5554 + 2*(i-1)   (legacy Android only; the slot is derived back as (port-5554)/2)
profile dir = %LOCALAPPDATA%\DofusFarm\webview2_profiles\<instance>
```

### Shortcuts

Virtual-key integers in `ai_settings.ini`, applied through `ProcessCmdKey` so
they work anywhere in the window. Defaults: `F5` start, `F6` stop, `F7` send
order, `F12` emergency stop, `F8` toggle dry run. A key can only mean one thing:
the editor refuses duplicates instead of silently shadowing.

### The live AI indicator

The AI state is visible from **every page**, not only from the AI page:

* a pill in the nav strip, right-aligned, updated once a second. It has **four**
  shapes: `AI running - step 42 - hdv.list advanced (model)`, `AI idle`,
  `AI stopped - last step 42`, and `AI running - waiting for the first step`
  (`aipanel.cs:1859-1883`). With several slots live it aggregates:
  `N running: dofus-01: … | dofus-02: …`;
* the nav button **AI** turns green while a loop is alive.

Green is no longer the child process alone: `IsRunning` is the **brain daemon's**
per-instance state (`BrainAnyRunning()`) or the child fallback
(`mainform.cs:1315-1327`), and each window's badge comes from that instance's own
loop and log (`IsRunningFor` / `LiveStatusFor` / `StepLogFor`). The text still comes
from the last line of the instance's `autopilot.<instance>.jsonl`, because a live
process with a stalled loop and a dead process look identical from the outside.

The AI page additionally streams the loop's stdout line by line
(`OutputDataReceived`, `PYTHONUNBUFFERED=1`), so the reason for each step is
visible as it happens rather than at the end of the run.

### Logging

* `DofusFarm.log` — one line per event, `[HH:mm:ss] message`. Rotated at **64 MB**
  (`LogMaxBytes = 64L*1024*1024`, `mainform.cs:269`, enforced at `:2104`); a second
  rotation pass runs at startup (guarded by the single-instance mutex).
* `asset_cache/proxy.log` — relay log (`-quiet` sends it here instead of stdout).
* `%LOCALAPPDATA%\DofusFarm\autopilot.jsonl` — one JSON object per agent step.
* `%LOCALAPPDATA%\DofusFarm\autopilot.<instance>.jsonl` — per-instance loop logs;
  the brain daemon runs one thread per instance, so two loops share a process but not
  a file.

Startup always logs one line that answers "why is nothing loading":

```
[NET] egress: auto: supervisor picks (see Settings > Test)  |  relay 8880+slot  |  fail closed
```

### Process hygiene

* Single instance via `Global\DofusFarmManager_SingleInstance_Mutex_2026`; a
  second launch focuses the first window instead of starting a second host.
* `--bundle-selftest` runs headless, writes `bundle-selftest.txt`, and exits
  **0 (identical), 1 (mismatch), 2 (SKIP) or 3 (ERROR)** (`Program.cs:128-156`) —
  reading only 0/1 hides a skip.

---

## 6. The client, and how it is disguised

### What is served

`desktop/client/www` is the Cordova bundle: `index.html`, `cordova.js`,
`js/*` shims, `build/script.js` (5.4 MB, the whole game), `build/styles-native.css`.
It is served under the virtual origin `https://dofus.local/`, which the relay
remaps to the real login host for sockets (§8).

### The shim layer

The bundle expects a phone. The shim provides just enough of one:

* **Cordova** — `cordova.js` plus `CordovaFileSystem`, `CordovaFileCache`,
  `AppLoader`, `AppLoadingProgress`, `autoupdate`.
* **Adjust SDK** — `Proxy`-based no-op stubs. The client calls methods we do not
  ship (`setLogLevel`, `Adjust.create`), so a hand-written method list goes stale
  immediately; a Proxy answers anything.
* **`scripts/mobile-disguise.js`** — injected before the game boots. It
  overrides the device fingerprint (UA, WebGL vendor/renderer, screen metrics,
  serial, Android ID), installs the recorder, the FarmBot and the tool handlers,
  and adds the HUD.

### The HUD

A small pill in the game window:

* label `DofusFarm AI: ON/OFF` — click toggles the fight AI (same as `F2`);
* **drag it anywhere**; the position is saved per instance in
  `localStorage["__dofusfarm_hud_pos"]` and clamped into view on resize;
* **▶ Auto** posts `{"type":"AI_REQUEST","action":"start_auto"}` to the host,
  which opens the AI page and starts the loop. The page cannot spawn processes;
  the host does.

### Messages from the page to the host

| type | meaning |
|---|---|
| `CONSOLE_LOG` | console line, forwarded to the host log |
| `PLAY_LOG` | one human action, written verbatim to the play log |
| `FARMBOT_STATE` | fight AI on/off |
| `AI_REQUEST` | start the autonomous loop |
| `TOGGLE_FULLSCREEN` | window command |
| `diagnostics_report` | capability probe (WebGL, storage, UA) |
| `open_oauth` / `close_oauth` | Google login window |
| `webauth_exchange` | guest token exchange |
| `ping` | liveness |

### Login paths

1. **Guest** — `POST https://auth.ankama.com/token/create-guest`, exchanged for
   a session. Guests are wiped by client updates and rate-limited per IP; a 403
   from CloudFront means the guest quota for that address is exhausted, not that
   the code is broken.
2. **Real account** — manual login (`manual-login.flag`) or Google OAuth through
   the popup window. In manual mode the host injects nothing and clears any
   stored guest, because a persisted guest identity otherwise overwrites the real
   session on the next reload.

### Known black-screen causes (all fixed, kept here as history)

| cause | symptom | fix in place |
|---|---|---|
| `styles-native.css` missing | blank page, no JS error | bundle validation (§7) |
| updater deleted `script.js` | blank page, no bundle at all | download to staging, commit after validation |
| `AdjustConfig` returning `{}` | boot exception | Proxy stubs |
| `appVersion` in the wrong query position | `SOCKET_LOST` | version param emitted last |
| patches lost after an update | login error / black screen | runtime re-patch (§7) |

---

## 7. The updater (and why updates used to break everything)

The bundle is **not** shipped inside the APK: Ankama serves `manifest.json` and
the client downloads `script.js` at runtime. That is also why a cached copy goes
stale silently, and why "the update broke it again" was a recurring failure.

### The actual root cause

`script.js` is **patched at build time** by `tools/patch-engine.js`, which today
carries **23 patch rules** (touch input, map-transition watchdog, Adjust removal, WebGL
fingerprint, logger silencing, the recorder, the tool API, keep-alive capture, the
interactive-use route…). The old runtime updater replaced `script.js` with the server's
**raw** copy — so the first time the server published a new build, every patch vanished.
Login failed or the page came up black, and nothing in the logs pointed at the
cause.

### The updater is now a transaction

```
manifest.json
   ↓
download changed files → client/www/staging-<ticks>/
   ↓
apply tools\patch-rules.txt to the staged script.js
   ↓
validate the staged tree (size, not HTML, css non-empty, index.html)
   ↓
commit each file with a .prev copy, then drop .prev
   ↓
write client_version.json
```

Any failure at any step discards the staging tree and **keeps the working
bundle**. Nothing is deleted before its replacement exists.

* `build/script.js.bak` always holds the **unpatched** original, so a rebuild
  starts from a clean file.
* **Self-heal** on launch: if the live bundle is unusable (missing, < 1 MB, or
  starts with `<`), it is restored from `.bak`; if there is no backup the log
  says so instead of showing a black screen.
* `no-client-update.flag` disables all of it (Settings → "Do not update…").

### One description of a patch

`tools/make-patch-rules.py` extracts the rules from `patch-engine.js` into:

* `tools/patch-rules.json` — readable, used by the Python reference applier;
* `tools/patch-rules.txt` — base64 lines, parsed in ~20 lines of C#.

The build-time JS engine and the runtime C# patcher read the **same** rules.
Proof, not trust:

```bat
DofusFarm.exe --bundle-selftest
:: rules: 23
:: matched: 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 20 … 31
:: patched 5,365,614 chars, live 5,362,362<!--f:bundle_chars--> chars
:: RESULT: DIFFERENT
```

That is the current file (`bundle-selftest.txt`, re-run 2026-11-11): **all 23 rules
match and nothing is skipped**. The `rules: 13 / skipped: 4…` sample this section used to
show was the 1.74.9 bundle; a "16 matched, 7 skipped" figure also circulated and is
equally out of date.

`DIFFERENT` is the quarantined state, not a drift. `client-patches.quarantine` keeps the
**vendor's** bundle on the wire because on 2026-11-04 the 23 rules matched build 3.3.11
byte-for-byte and still black-screened it (a double-fired series callback). So the two
counts are meant to disagree until the rules are re-derived and proven in-game.

`IDENTICAL` would mean: applying the shipped rules to the unpatched backup reproduces
the live patched bundle character for character. If a future client build moves
the code a rule targets, that rule is skipped, the count is logged, and the
bundle is still adopted (with a warning) — a degraded patch set still runs the
game, which is better than refusing an update the server requires.

---

## 8. The network layer

Three layers, each with one job.

### 8.1 The relay — `dofus-net-proxy.exe`

A single Go binary. It is an HTTP proxy with `CONNECT` support that also caches
the game's static assets.

**Routing.** The client resolves its socket against the page origin, so it asks
for `dofus.local:443` — a name that exists only inside the WebView2 mapping.
The relay rewrites it:

```
dofus.local:443  →  dt-proxy-production-login.ankama-games.com:443
```

**Egress.** Two upstream shapes:

* `socks5://host:port` — the destination is resolved **locally** before the
  handshake. Cloudflare's SOCKS cannot resolve Ankama's game domains (measured:
  CONNECT by name → code 0x04, by IP → 0x00).
* `http://host:port` (optionally with credentials) — plain `CONNECT`.

**Fail-closed.** If the upstream dies, dials are refused with an explicit error.
They are **not** retried direct. `-allow-direct` is the only opt-out and it logs
every time it fires.

**Cache.** `asset_cache/` holds every static asset plus a `.meta` sidecar, a
hard-linked mirror at `files/<host>/<path>`, a negative cache for deterministic
403/404s, neighbour-map prefetch, and an optional graph crawler.

**Mods.** `<cache>/mods/rules.json` rewrites/blocks/patches CDN responses on the
fly; the unpatched originals stay in the cache.

### 8.2 The supervisor — `ProxySupervisor` (C#)

One owner for "how does traffic leave". In `auto` mode it:

1. builds candidates — userspace tunnel, configured upstream, every entry in
   `proxies.txt`;
2. probes each **for real** (fetch `https://api.ipify.org`, record the exit IP
   and latency);
3. **rejects any candidate whose exit IP equals this machine's own address** —
   a transparent proxy is not a proxy;
4. ranks: local tunnel first, then lowest latency;
5. re-tests every 45 s and fails over;
6. on a switch, rebuilds the running relays **on the same ports**, so a live
   instance reconnects instead of showing "Server busy" until you relaunch.

A bound SOCKS port proves nothing: `wireproxy` binds **before** the WireGuard
handshake completes, so an ISP that drops WARP's UDP looks healthy to a port
check. The tunnel is therefore probed with a real SOCKS5 `CONNECT`.

### 8.3 Modes

| mode | what runs | touches Windows routing? |
|---|---|---|
| `auto` (default) | supervisor picks | no |
| `wireproxy` | `bin\warp\wireproxy.exe` → SOCKS5 | no |
| `warp` | installed Cloudflare WARP via `warp-cli` | **yes, all of it** |
| `custom` | `upstream=` or `proxies.txt` round-robin | no |
| `direct` | nothing | no, and your IP is exposed |

System WARP installs an adapter and rewrites DNS for the whole PC. When its
tunnel drops, the machine loses its normal internet too — that is the "cloudflared
ripped my WiFi" failure. **Settings → Repair my network** runs
`warp-cli disconnect`, `sc stop CloudflareWARP` (it keeps leak-protection filters
active while "disconnected"), flushes DNS, then probes `auth.ankama.com` and
`1.1.1.1:443` and reports.

### 8.4 Measured on the reference machine

Maroc Telecom, 2026-10-22 — and the result **changed within the same day**, which
is the whole argument for `auto`:

| time | UDP to Cloudflare | what worked |
|---|---|---|
| 13:35 | dropped outright — WireGuard handshake never answered, MASQUE/QUIC timed out, even DNS to `1.1.1.1` over UDP failed | only a TCP proxy (`proxies.txt`) |
| 14:41 | normal — handshake completes, exit `104.28.220.131` | the userspace tunnel |

`wireproxy`, `warp-plus` (WireGuard *and* Psiphon modes) and `usque` (MASQUE)
were all tested while it was blocked; none of them could carry a byte. Nothing in
the code changed between the two rows — the supervisor simply re-probed and
switched. A hard-coded "use WARP" or "use the pool" would have been wrong in one
of those two states.

---

## 9. The AI stack

Two budgets govern everything: **RAM** (≈150 MB for the whole AI side) and
**latency** (a decision has to fit between two game ticks).

### 9.1 The encoder (tool policy)

A 24.9 M-parameter encoder that maps `(goal text, observation)` to
`{tool, args}`. No decoder: 55–62 ms instead of 17.7 s for the same task.

| property | value |
|---|---|
| vocab / seq | 4096 / 256 tokens |
| width / layers / heads | 512 / 7 / 8 (FFN 2048) |
| params | 24,874,131 |
| artifacts | `model.pt` (95 MB), `encoder.onnx` (95 MB), `encoder_int8.onnx` (25.4 MB) |
| train / val | 21,984 / 3,065 examples |
| best tool accuracy | **0.9391** |
| best call accuracy | **0.6980** (exact match of tool + every argument) |
| early stop | on **call**, not tool — tool saturates at 0.94 while call still moves |
| training cost | 3,000 steps, 987 s on the reference GPU |

INT8 is what ships: 25.4 MB, ~62 ms per decision, bit-identical to fp32 on the
release gate.

> **What actually runs (`--policy`).** The shipped default is **`rule`** — the
> deterministic `QuestPlanner`, no model loaded. `--policy encoder` loads the 24.9M
> encoder above. `--policy planner` loads a *different, much smaller* head:
> `models/tool_policy.onnx` (42 features → 21 tool logits, 49,365 params, val
> accuracy **0.8599**), where the ONNX does the `argmax` but the planner still owns
> argument filling and safety gates. `models/verifier_head.onnx` is **not** loaded
> by a hand-typed CLI (`--verifier-model` defaults to `None`), but the **GUI
> auto-passes it** (`aipanel.cs:705-708`), so a normal launch *does* load it — and
> its action-label accuracy is unmeasured (read-only queries are never model-labelled).
> See `dofus-network/docs/CURRENT.md` §5
> and `KNOWN_GAPS.md` G6. "Tool policy" and "encoder" are not one model.

### 9.2 The planner (tier 2)

An AND/OR search over the game database, costing every branch in **minutes**:

```
acquire(item, qty)
    OR buy    → kamas            (children: the farm that earns them)
    OR farm   → monsters dropping it   (gate: level ≤ player + 20)
    OR craft  → AND over ingredients   (recursive, cycle-guarded, depth 3)
    OR quest  → quest-locked fallback
```

`kamas_per_minute(player_level)` is the pivot: the best
`sum(dropped value × drop rate) × kills/min` over every monster you can beat.
Once that exists, buying and farming are comparable and `min()` does the rest —
nobody writes "if it is expensive, farm first".

A level-1 character asking for a level-200 item gets a real answer: *buy it in
369 minutes by farming Boufton Pâlichon at 113 kamas/min*, and the rejection line
(*crafting would take 3,318 minutes*) is the part a human actually wants.

### 9.3 The knowledge base

A JSON extract (historically **40.5 MB**; re-measured 2026-10-30 the cache is
`data/cache/*.json` totalling **32,626,819 B**, largest `items_full.json` at 24.6 MB)
becomes **3.0 MB on disk / 5.3 MB in RAM** as compact typed
arrays plus one UTF-8 name blob — 23× less memory than `json.load`, because the
JSON route materialises a dict per record and a string object per field. The disk figure
is verified (`data/kb/dofus_kb.npz` 250,560 B + `data/kb/dofus_names.bin` 2,700,874 B =
2,951,434 B); the RAM figure is a runtime measurement and has not been re-taken.

### 9.4 Everything else

* `planning/economy.py` — cost model, player state, kamas/min.
* `planning/bandit.py` — Thompson sampling over strategies.
* `planning/schedule.py` — runs a plan, watches the clock, replans on
  `level_changed`, `cheaper_branch`, `drop_rate_drift`, `overrun`, `stale`.
* `planning/trace.py` — residual percentiles, verified vs unverified.
* `combat/` — damage calculator, tactical engine, recursive reasoner (tier 1,
  untrained).
* `navigation/` — walkability and map graphs.

### 9.5 NetworkHealth — the network forecaster, and its artifacts

A second, much smaller model that answers a different question: **is the path to
the server degrading?** Not "is the game slow" — the client cannot tell you that
reliably — but "is this slot's route getting worse, and should the host fail
over". It is a causal TCN (`networkhealth/model.py::NetworkHealthTCN`, default
`ModelConfig` hidden 96 / levels 5 / kernel 3 → **144,016 parameters, 0.576 MB**;
the 52,816 figure was the earlier mask-free build) with per-horizon heads for log-RTT,
RTT variance, jitter, loss and a degradation logit, plus one anomaly score shared across
horizons. `ModelConfig.architecture` now also accepts `"trm_moe"`
(`networkhealth/trm_moe.py`, 4 experts / top-k 2) — untested, because there is no
checkpoint to load.

Runtime pieces:

| file | role |
|---|---|
| `networkhealth/collectors/` | pull public ping measurements from the RIPE Atlas API |
| `networkhealth/clean.py` | schema/timestamp/plausibility checks, dedup, failure preservation |
| `networkhealth/features.py` | windowing (`seq_len`), `TARGET_BLOCK` layout |
| `networkhealth/splits.py` | time + series split with purge/gap, so no probe is on both sides |
| `networkhealth/baselines.py` | persistence / moving average / EWMA / seasonal naive |
| `networkhealth/training.py`, `evaluation.py` | train, evaluate, write the report |
| `networkhealth/inference/` (a package) | `MultiInstanceNetworkHealth` — one model, many slots |
| `networkhealth/bridge.py` | polls relays on 8880…8883, emits forecasts and failover alerts |
| `networkhealth/sentinel.py` | the singleton service on `127.0.0.1:8890` |
| `networkhealth/provenance.py` | sha256 of every input and output, environment fingerprint |

#### `dofus-network/networkhealth_artifacts/`

**This directory does not exist on the current machine** (checked 2026-10-30:
`ls dofus-network/networkhealth_artifacts` → not found). That is the whole of G5:
the forecaster has no `model.pt` to load, so nothing is served and the Sentinel still
imports torch. The table below documents what the one full run (2026-10-17) produced when
it existed — 27 files, ~100 MB, deliberately excluded from the installer by
`builder/build.cs`. Read it as the shape of a research run, not as files you will find.

| file | what it is |
|---|---|
| `REPORT.md` | the human summary: split, model vs baselines, cost, caveats |
| `raw.jsonl` (27.6 MB) | 156,748 observations as fetched, one JSON object per line |
| `raw_provenance.json` | RIPE Atlas source, 10 measurement IDs, exact 7-day window, per-measurement row counts, quality counters |
| `clean.jsonl` (33.5 MB) | the same rows after cleaning |
| `clean_report.json` | what cleaning did: 156,748 in / 156,748 out, 0 dropped, **171 failures preserved**, 51 groups with an interval change |
| `features.npz` (13.1 MB) | tensors: 143,049 examples, 103 series, 66 distinct probes, `seq_len` 128, horizons 1/3/6 |
| `baselines.json` | the four naive baselines on the same rows, in the same `log1p(RTT)` space |
| `baseline_split_indices.json` | exactly which rows went to which side, so the baseline split is reproducible |
| `model.pt` (2.1 MB) | trained checkpoint |
| `evaluation.json` | split summary, training history, model vs baselines, cost, checkpoint sha256 |
| `evaluation (1).json` | an earlier run kept for comparison (the parenthesised name is a Windows copy artifact, not a convention) |
| `live_telemetry.json` | the sentinel's live snapshot: per slot `port / online / rtt_ms / degradation_probability / loss_probability / residual_z_score / route_anomaly` |
| `manifest_collect.json` | stage manifest: parameters (7 days, 10 measurements, 6 workers, 10 QPS), environment (Python 3.15, torch 2.14.1+cpu, 8 cores), input/output sha256 |
| `manifest_clean.json`, `manifest_prepare.json`, `manifest_baselines.json`, `manifest_train.json` | one per stage, same shape, each pointing at the previous stage's sha256 |
| `cache/measurement_<id>_<start>_<stop>.jsonl` | raw per-measurement downloads, so a rerun does not re-query RIPE |

#### What the numbers say

| horizon (samples ahead) | model log-MAE | persistence | moving avg | EWMA | seasonal naive |
|---|---|---|---|---|---|
| 1 | **0.4654** | n/a | n/a | n/a | n/a |
| 3 | **0.2296** | n/a | n/a | n/a | n/a |
| 6 | **0.2684** | n/a | n/a | n/a | n/a |

The baselines show `n/a` because they were computed on an earlier split
(`baselines.json`: mode `time`, 3,397 train / 872 valid, 7 shared series), while
the model run used `time_and_series` (1,585 / 146, **0 shared series**, 2,625
purged). Comparing them directly would be dishonest, so the report leaves the
cells empty rather than mixing two splits. Cost: **2.163 ms median** (p95 2.718
ms) on CPU, 0.20 MB of weights.

#### Caveats, as written in the report

* Public RIPE Atlas ping data **cannot characterise the game client** — different
  paths, different traffic. Local authorised telemetry is required for that
  (Phase 5 in the historical `docs/archive/dofus-network/PLAN.md`).
* The anomaly head is a **suspicion score**, not an attack classification.
* 171 failures are preserved in `clean.jsonl` rather than dropped: a timeout is
  data, and removing it teaches the model that outages do not happen.

### 9.6 Training pipeline

`prepare_encoder_sft.py` → `build_core_sft.py` → `train_command_encoder.py` →
`export_encoder.py` (ONNX + INT8) → `release_gate.py`.
The gate refuses an export whose INT8 output differs from fp32. The retired
THX-01 fine-tuning lane (`pipeline/`) was removed on 2026-11-07; the docs had
already marked it killed as a deployment path.

Training runs offline on Kaggle; `--resume` continues from a checkpoint, and
`planned_steps` is corrected on resume so the schedule does not restart.

---

## 10. The agent loop and the second agent

### 10.1 Tools (28, research vocabulary)

Runtime order is `data/capabilities.json` — **28 entries**, and
`agent/regression.py:208` asserts that number. The 2026-10-27 research unlock added
`hdv.buy`, `inv.equip`, `hdv.prices` and `tap.interactive`; the tutorial work then added
`ui.tap`, `ui.icons` and `shop.buy`; the old `FORBIDDEN_TOOLS` set is empty. The shipped
49K policy still has 21 trained logits, so the seven newest tools are rule-only until the
head is retrained.

| tool | backend | tool | backend |
|---|---|---|---|
| `knowledge.search` | local | `inv.equip` | directive |
| `quest.list` | local | `hdv.scan` | directive |
| `knowledge.remember` | local | `hdv.list` | directive |
| `knowledge.forget` | local | `hdv.buy` | directive |
| `fight.plan` | local | `hdv.prices` | directive |
| `fight.estimate` | local | `tap.interactive` | directive |
| `nav.goto` † | directive | `chat.say` | directive |
| `nav.follow` | directive | `state.snapshot` | directive |
| `farm.start` | directive | `safe.stop` | directive |
| `farm.stop` | directive | `fight.state` | directive |
| `fight.join` | directive | `quest.advance` | directive |
| `fight.pass` | directive | `ui.tap` | directive |
| `inv.list` | directive | `ui.icons` | directive |
| `inv.sell` | directive | `shop.buy` | directive |

† `nav.goto` is a directive, but its name→map resolution is answered by the
Sentinel on `127.0.0.1:8890`.

`directive` means: the host posts JSON to `127.0.0.1:8893/directive` (fallback —
the live port comes from `bridge_port.txt`), the page's handler performs it and
reports back.

### 10.2 The loop

`agent/autopilot.py`: **observe → choose → guard → execute → settle → verify →
decide**. The `settle` stage (see `CURRENT.md` §3) re-observes after a
world-changing tool so a walk in flight is not scored `noop`.

* No wall-clock budget and no interval by default (`steps=0` = unlimited). It
  stops when the goals are met, when it stops making progress, or when you stop it.
* Stop paths: `Ctrl-C`, the `--stop-file`, or the `AUTOPILOT_STOP` file.
* On exit it calls `safe.stop` so the character is not left mid-loop.
* Every step is appended to `autopilot.jsonl` with the observation before and
  after, the call, the latency, and the label.

### 10.3 The second agent (verifier)

`agent/verifier.py` labels what the first agent did, from three sources in
priority order:

| source | when | what it is |
|---|---|---|
| **human** | a reviewer wrote a verdict | `verdicts_human.jsonl`, wins over both |
### Knowledge is data, not weights

The model is not a database. Facts live in `agent/knowledge_store.py` — an
append-only log with provenance, confidence and a delete path — and the model
learns *when to write to it*, not what to memorise:

| tool | what it does |
|---|---|
| `knowledge.search` | look something up in the DofusDB cache |
| `knowledge.remember` | record a discovery (`npc_map`, `monster_drop`, `price`, `route`, …) |
| `knowledge.forget` | delete a fact that turned out to be wrong |

Rules that keep it small and honest: only discoveries go in (never a copy of the
cache), every fact carries its source (human > observed > derived > guess), a
weaker source can only *dispute* a stronger one, three disputes drop the fact, and
unused facts expire after 45 days. The planner reads the store, so a learned
`npc_map` changes the next plan with no retraining:

```
before: [quest.advance]
after : [nav.goto, quest.advance]      # after remembering where NPC 6404 is
```

| **model** | `--verifier-model` points at an artifact | the head is `verifier_head.onnx` (+ a `verifier_head.json` report); the GUI passes it automatically (`aipanel.cs:705-708`) |
| **rule** | always | the baseline the model has to beat — and the fallback for read-only tools, which the model is never allowed to label |

The loop loads a model only when the GUI passes `--verifier-model` and `onnxruntime`
is present; otherwise it labels with rules. The shipped head is `verifier_head.onnx`
(its `verifier_head.json` reports the training metrics). Its shipped validation score
is 1.0, which proves the wiring and nothing else: those labels were produced by the
rules from the same features, so the model is learning the rule function, not the
game. A real number needs live or human labels — see `KNOWN_GAPS.md` G6.

Each label is `verdict` (advanced / noop / failed / blocked) + `residual_s` +
`drift` + `source`. Drift is three explainable contradictions: kamas dropped
without a purchase, the map changed on a non-movement tool, the observation lost
fields it had before.

**The label changes what happens next.** `agent/controller.py` is the second agent
proper: it owns the objective, the progress, a per-cause strategy table and the
failure memory, and it returns a decision the loop must obey —

| decision | when | effect on the actor |
|---|---|---|
| `continue` | step advanced | ask the policy as usual |
| `retry` | first failure of a tool | same call once more |
| `recover` | second failure | a concrete different call (`state.snapshot`) |
| `replan` | `not_mapped`, 3 failures of one tool, or two **fresh** drifts | host/scheduler asked to replan |
| `abort` | no recovery left | the goal stops |

Failure **causes** are separated (`wrong_target`, `stale_state`, `incomplete`,
`invalid_assumption`, `plan_wrong`) because each needs a different response, and
drift on a stale or identical observation is not counted as evidence.

The rule baseline is deliberate: waiting for a dataset inverts the dependency.
The loop has to run and fail first, and the labels fall out of it — every
rule/model/human disagreement is a training sample.

```bash
cd dofus-network
python -m agent.regression                         # 2,507<!--f:gate_checks--> checks / 0 failed, offline (loop + verifier + tools + dialog + prompt/mob + recovery + waits + dialog labels + label reader + brain autostart + readiness + board replay + calibration/worker gates incl. the enforced promotion bar + the gate-shadow wiring + the priced alternative; delegates node JS suites, `go test` for the relay, the C# host compile and the Kaggle-mirror drift check)
python -m advisor selftest                         # 91 check sites, offline (knowledge repo only)
python -m agent.verifier --stats
python -m agent.verifier --label 98106503 4 failed "the listing never appeared"
python run_autopilot.py --goals-file goals.txt --steps 0
```

> The old `python -m agent.smoke_verifier` gate (the loop/verifier contract checks)
> was removed 2026-10-25. It is partly rebuilt as `agent.regression`; `advisor
> selftest` covers the item/set/spell repository. Neither replaces a live session.
> See `dofus-network/docs/KNOWN_GAPS.md` G8.

---

## 11. Data: what is recorded and where

| path | content | volume |
|---|---|---|
| `dofus-network/trajectories/*.jsonl` | human play + agent steps + synthetic | **29 files / 236,961 rows**, measured 2026-10-30: 13 `play_*` wire captures (216,975 rows — the same event count `tools/quest_witness.py` reports), 6 `dofus-*` loop logs (10,798), 10 others (9,188) |
| `%LOCALAPPDATA%\DofusFarm\autopilot.jsonl` | agent steps with labels | grows per run |
| `%LOCALAPPDATA%\DofusFarm\verdicts_human.jsonl` | human corrections | one line per review. Written by `agent/verifier.py:46`, **not** by the host |
| `<install>/dofus-network/trajectories/play_<instance>.jsonl` | every human action in the client | per session, rotates at 64 MB |
| `asset_cache/` | every static asset + `.meta` + `proxy.log` | **7,428 files / 103.6 MiB**, measured 2026-10-30 |
| `dofus-network/data/cache/*.json` | DofusDB extract (items, monsters, quests) | **32,626,819 B** (largest `items_full.json` 24.6 MB). Downloaded under a licence that forbids AI use — the live authority is the client-captured index, not this cache |
| `dofus-network/models/` | checkpoints, ONNX exports, `verifier_head.{onnx,json,pt}` | 4 KB – 95 MB |
| `dofus-network/data/verifier_sft/` | built verifier corpus (train/val + stats) | a few hundred KB |

The recorder logs **everything a human does** — including how a new account is
created — because the policy has to learn from play, not from descriptions of play.

---

## 12. Build and release

`compile.bat` compiles `builder/Build.cs` into `Build.exe`, then runs it:

| step | what happens |
|---|---|
| 0 | compile the Go relay (skipped if `go` is absent; the shipped exe is reused) |
| 0b | apply `patch-engine.js` to the client bundle (23 rules) |
| 0c | sync client shims into both distribution trees |
| 1 | `DofusFarm.exe` (Roslyn if available, else legacy csc) |
| 2 | `uninstall.exe` |
| 3 | `setup.exe`: stage the payload, compile with the embedded zip as a resource |

**Payload** — read out of the built artifact with `python tools/payload_audit.py setup.exe`, which
parses the central directory of the zip embedded in the binary rather than trusting the staging
source: `setup.exe` = 65,911,808<!--f:setup_bytes--> B, all but the self-extractor stub being
archive payload: 698<!--f:payload_files--> files and 193,357,653<!--f:payload_unpacked--> B unpacked, measured
2026-11-18 -- all three tags are re-read from the binary, because the previous sentence carried a
hand-typed file count that had drifted by 110. Largest contributors: `dofus-network/models` 47.5 MB
(two INT8 graphs + the lexical policy), `dofus-network/data` 21.2 MB (knowledge sqlite 10.9 +
`data/cache` 8.8), `runtimes/python` 12.2 MB (the bare interpreter: site-packages never crosses the installer,
`pip install -r requirements.txt` supplies them), `bin/warp` 9.7 MB (`wireproxy` + `wgcf`, the
enrolment tool the shipped `start-network.bat` tells the operator to run), relay 3.3 MB, `client/www` 1.9 MB.
`bin/webview2` is **1.7 MB — a bootstrapper, not a runtime**; the earlier claim of a "213.8 MB
standalone WebView2 runtime" was wrong, and the bytes it was blaming on WebView2 were mostly
`models/combat_grid/model.pkl`, 108.8 MB of JAX weights the embedded interpreter cannot load at
all (it has no jax wheel). `runtimes/python_embed.zip` (10.7 MB) is likewise gone: it held the same
interpreter the payload ships unpacked, so `desktop/installer.cs` now verifies
`runtimes\python\python.exe` and reports a clear error instead of repairing from a zip it no longer
carries (a zip left beside `setup.exe` still works). `tools/payload_audit.py --gate` now enforces a
115 MiB budget, forbids
the excluded trees, requires the runtime-critical entries, **scans the entry contents for
credential shapes, and refuses an installer that ships this machine's tunnel keys or account
passwords** — all four of those were true of the 2026-10-30 build.

The legacy Android path (SDK + system image, ≈950 MB) is **excluded** by default;
`--include-legacy-emulator` puts it back. Nothing in the UI can select it — the
engine selector was removed.

---

## 13. Configuration reference

### `network.ini`

| key | default | meaning |
|---|---|---|
| `mode` | `auto` | `auto` / `wireproxy` / `warp` / `custom` / `direct` |
| `socks_port` | `40000` | local SOCKS5 port the tunnel binds |
| `upstream` | *(empty)* | custom mode: `socks5://…` or `http://…`; empty = `proxies.txt` |
| `base_port` | `8880` | relay port for slot *n* is `base + n` |
| `fail_closed` | `1` | `0` allows direct when nothing is healthy — **exposes your IP** |
| `extra_args` | *(empty)* | raw flags appended to the relay command line |
| `wireproxy_conf` | *(empty)* | blank = `bin\warp\wireproxy.conf` |
| `log_path` | *(empty)* | blank = `<install>\asset_cache\proxy.log` |
| `exit_proxy` | *(empty)* | a sticky exit you own (`socks5://…`) instead of the disposable pool; a candidate whose exit IP equals this machine's own is rejected |

**How the relay actually gets its settings.** The host does **not** pass `-config`
(`grep - '\-config' desktop/*.cs` is empty), so `dofus-net-proxy.exe` never reads
`network.ini` itself: the C# parses the ini and emits explicit per-instance flags, and the
key names differ between layers (`base_port` → `-port`, `log_path` → `-log`,
`fail_closed` → the absence of `-allow-direct`). Editing `network.ini` still works because
the C# re-reads it; `-config` only applies to a **manual** run.

There is also no max-instance constant in the code — instance ceilings come from the
governor's ≤4-core share (`prioritygovernor.cs:163`) and the watchdog's 3 restarts/hour
(`watchdog.cs:16`). The "12/6/6" figure elsewhere is combat AP/MP/range caps
(`combat/normal_build_duel.py:45`), not a fleet limit.

### `ai_settings.ini`

`mode`, `target_slot`, `policy`, `dry`, `steps` (0 = unlimited), `goals`,
`order`, and `shortcut.<action>` as virtual-key integers.

### Relay flags

```
-port 8880            listen port
-host 127.0.0.1       bind address
-upstream <url>       socks5:// or http:// upstream
-config <file>        ini defaults for every flag below
-dns <ip>             custom resolver
-cache <dir>          asset cache directory
-quiet                no console output (log goes to <cache>/proxy.log)
-log <file>           explicit log path
-allow-direct         fall back to direct when the upstream dies (dangerous)
-token <token>        require a bearer token from clients
-serial / -uuid / -model / -manufacturer / -ua / -gl-vendor / -gl-renderer
                      values interpolated into the disguise script
-texture-size <n>     GL max texture size
-referer <url>        Referer/Origin for CDN fetches
-assets-url <url>     base URL for precaching/crawling
-precache-maps <spec> map IDs to warm ("1-20000" or "7442,10354")
-precache-workers <n>
-prefetch-neighbours / -prefetch-radius / -prefetch-tiles-depth / -prefetch-workers
-crawl <seeds> / -crawl-max / -crawl-rate / -crawl-tiles
-mods-dir <dir>       rules.json location
-login-host <host>    target of the dofus.local remap
```

### `client-version.ini` (optional)

Pins the version the page announces, without a rebuild:

```ini
app=3.15.0
code=3015000
build=1.75.2
```

Without it the version is resolved from the installed bundle
(`DynamicVersionResolver`), and if that fails the field is left alone rather than
filled with a stale constant. `mobile-disguise.js` never invents a version.

### Environment

| variable | effect |
|---|---|
| `DOFUS_FARM_HOME` | alternate install root for SDK/proxy lookup |
| `DOFUS_EVIDENCE` | root of the out-of-repo evidence tree (default `~/Documents/dofus-evidence`) |
| `DOFUS_BOARDS` | recorded fight-board file (default `%LOCALAPPDATA%/DofusFarm/fight_boards.jsonl`) |
| `ANDROID_SDK_ROOT` / `ANDROID_HOME` | legacy Android only |
| `LOCALAPPDATA` | profiles, logs, autopilot/human labels |

---

## 14. Troubleshooting

| symptom | most likely cause | what to do |
|---|---|---|
| "Server busy" / nothing loads | no healthy egress | Settings → Network → **Test**; read the per-candidate reasons |
| Instance does not start at all | fail-closed with no candidate | same as above; or switch to **custom** and press **Use proxies.txt** |
| Tunnel "listening but not passing traffic" | ISP drops WARP's UDP | use `custom` + a live proxy, or system WARP (which uses 443) |
| WiFi died after enabling WARP | system WARP took over routing/DNS | Settings → **Repair my network**, then stay on `auto`/`wireproxy` |
| Black screen, no error | bundle broken or unpatched | check `[UPDATER]` lines; `DofusFarm.exe --bundle-selftest` |
| Login fails right after a client update | patches not applied | the updater now re-applies them; verify the `[UPDATER] patched staged bundle` line |
| Guest login 403 | guest quota for your IP | real account, or wait |
| `SOCKET_LOST` | malformed `appVersion` param | version param must be emitted last |
| Relay port already in use | stale `dofus-net-proxy.exe` | the engine kills the one bound to that port on launch |
| Two hosts fighting | single-instance mutex | the second launch focuses the first |
| AI loop exits immediately | no goals, or a stop file is present | goals live in `%LOCALAPPDATA%\DofusFarm\ai_goals.txt`; **check both stop locations** — `%LOCALAPPDATA%\DofusFarm\AUTOPILOT_STOP[.<instance>]` (what the panel writes) and `REPO_ROOT\AUTOPILOT_STOP` (the CLI default). Both LOCALAPPDATA files exist right now |
| Every directive fails though the UI looks normal | the bridge landed on a port other than 8893 | read `%LOCALAPPDATA%\DofusFarm\bridge_port.txt` (**8896** measured); `agent/bridge.py` still *defaults* to 8893, so a hardcoded 8893 anywhere is a bug |
| The pill says running but nothing moves | the brain daemon reports a loop that has not taken a step, or the child fallback is in use | look for `AI running - waiting for the first step`, and for `[ai] attached to the brain daemon` vs `fell back to per-instance children` in the AI console |

---

## 15. Tests and self-checks

**Client bundle patcher** (C#, headless — proves the runtime rules equal the build):

```bat
DofusFarm.exe --bundle-selftest
type bundle-selftest.txt
```

**Live AI pill** (C#, headless — formats the last step the loop wrote):

```bat
DofusFarm.exe --ai-status-selftest
type ai-status-selftest.txt
::   idle form   : AI stopped - last step 42
::   running form: AI running - step 42 - hdv.list advanced (model)
::   no log      : AI idle
::   first step  : AI running - waiting for the first step
```

**Relay** (`scripts/` holds several tools, each with its own `main`, so the test
files have to be named explicitly):

```bat
cd scripts
go test dofus-net-proxy.go dofus_net_proxy_bench_test.go dofus_net_proxy_equiv_test.go dofus_net_proxy_relay_test.go
```

**Agent** (offline: no game, no network, no torch):

```bat
cd dofus-network
python -m agent.regression
python -m advisor selftest
```

> The previous three-command gate — `agent.smoke_verifier`, `agent.selftest`,
> `networkhealth.selftest` — no longer exists; all three were removed 2026-10-25.
> `agent.regression` rebuilds the loop/verifier contract (verdicts,
> nested-alias changes, the claim-proof, the **31<!--f:tools-->**-tool vocabulary equality, dialog
> question tie-break, prompt/named-mob fidelity, the verifier-model
> guard, the recovery layer's no-repeat/terminate invariant, the failure-cause
> labels, absent-client rescue, repair credit, idle waits, dialog outcome labels, the settle
> window, the baseline report itself, the claim-calibration and worker-headroom gates) and
> delegates the JS
> page suites to `node`, **the Go relay tests to `go`, the combat and data suites, the C#
> host compile and the checked-in Kaggle mirror drift**; `advisor selftest` (91 checks)
> covers the knowledge repository. What is still outside it: the C#
> `--bundle-selftest` and a full release build, and any live session — see
> `dofus-network/docs/KNOWN_GAPS.md` G8.

---

## 16. Known limits

* **One account per slot.** No multi-account on one identity; the host claims
  accounts so two instances cannot use the same login.
* **Guest accounts die on update.** They are server-side; the update wipes them.
* **The pool is public proxies.** They are slow, shared, and die often. `Scan
  proxies.txt` prunes them; nothing here makes a free proxy reliable.
* **The verifier head is not a learned improvement yet.** The GUI auto-loads
  `verifier_head.onnx`, but its 1.0 accuracy is circular (rule labels on rule
  features), so it clones the rules rather than adding signal; read-only tools are
  never model-labelled regardless. See `KNOWN_GAPS.md` G6.
* **Drift prints `REPLAN`; it does not yet call the scheduler.** One line of
  wiring, needs a live plan to mean anything.
* **Two models in one process measured at 95.3 MB** (the throwaway probe
  `ai/measure_rss.py` left the tree on 2026-10-25; the table it produced is in
  `dofus-network/docs/SECOND_AGENT.md` §7), so the 137 MB design budget holds — but
  only on this machine, with these artifacts.
* **Legacy Android path is unmaintained** and excluded from the default build.

---

## 17. Documentation index

| file | what is in it |
|---|---|
| `dofus-network/docs/CURRENT.md` | **the running-system map** — services/ports, the 7-stage loop, think-token pacing, model inventory, combat pipeline, the 31<!--f:tools--> tools |
| `dofus-network/docs/KNOWN_GAPS.md` | **honest limits, G1–G69** — keep-alive fixed live (G1), equip shipped and its tutorial wall explained (G2/G62), refusal text now read (G64), no vision (G4), forecaster dark (G5), live fight proven (G7), tests restored (G8) |
| `dofus-network/docs/AI_ARCHITECTURE.md` | the map of the learned agent: what a default run loads, the opt-in lanes, and the frozen research |
| `dofus-network/docs/BASELINE.md` | the recorded live baseline (criterion 5 of Full Auto), measured before changes |
| `dofus-network/docs/BRAIN_DAEMON.md` | one Python process for all instances: `/brain/*` API, threads, locks, host integration |
| `dofus-network/docs/LEARNING.md` | **what the system learns from** — outcomes → posteriors, failures → labels, facts vs constants, latent reasoning and online updates (four documents merged 2026-11-07) |
| `dofus-network/docs/OBJECTIVE_LEDGER.md` | confirmation at the level of the objective: hypotheses, sweeps, stale premises |
| `dofus-network/docs/TRAINING_PLAN.md` | one shared learned brain (≤30M total / ≤10M active), harness as gym — design direction |
| `dofus-network/docs/WIRING_AUDIT.md` | what the running loop actually uses, checked at construction sites (2026-11-06) |
| `docs/archive/dofus-network/PLAN.md` | the older living plan — status superseded by `CURRENT.md` / `AI_ARCHITECTURE.md` / `resume.md`; moved to the archive 2026-11-07 |
| `dofus-network/docs/PROJECT_LOG.md` | every decision (D1–D24) with the falsifier |
| `dofus-network/docs/PLANNING.md` | **how the agent is meant to think** — planner tiers and RAM budget, then the strategist plan (two brains, many heads) (two documents merged 2026-11-07) |
| `dofus-network/docs/SECOND_AGENT.md` | the verifier: design and how it was meant to be tested (test gate removed — see KNOWN_GAPS G8) |
| `docs/archive/dofus-network/AGENT2_DESIGN.md` | earlier second-agent design (superseded by `PLANNING.md`); moved to the archive 2026-11-07 |
| `dofus-network/docs/PROTOCOL_NOTES.md` | captured Dofus messages and field layouts |
| `dofus-network/docs/PIPELINE.md` | data pipeline end to end |
| `dofus-network/docs/CAPABILITY_REGISTRY.md` | the tools and their contracts as data (live count is 28) |
| `dofus-network/docs/ARCH_REASSESSMENT.md` | the architectural argument (reasoning; status column superseded) |
| `dofus-network/docs/README.md` | the docs map with reading order by question |
| `research/README.md` | 5-year Self-Auditing Execution-Grounding Stack scaffolding (semantic lifter, residual miner, verification compiler, conformal planner, cross-domain benchmark) |

*Deleted 2026-10-26 as obsolete:* `AI_ANALYSIS.md`, `BENCH_30M.md`,
`PRETRAIN_GAPS.md`, `KAGGLE_RUNS.md`, `MORNING.md`. The one live item from
`PRETRAIN_GAPS.md` (the Sentinel still importing torch) is now `KNOWN_GAPS.md` G5;
the Sentinel became torch-free on 2026-11-07, so only the absent forecaster
checkpoint remains open.

Root-level documents:

| file | what is in it |
|---|---|
| `resume.md` | session handoff: current state, last verified commands, open items |
| `TASKS.md` | the dated task ledger and handoffs |
| `docs/archive/CLEANUP.md` | what was removed or quarantined, and the evidence for each pass |
| `rules.md` | project conventions and the rules the gate enforces |
| `MAINTENANCE.md` | repository hygiene record: the 2026-11-07 history rewrite, size reclaim and docs move, with the exact undo commands |

Historical documents live in `docs/archive/` (moved there 2026-11-07, content unchanged):
`now.md`, `STATUS.md`, `PLAN.md`, `COMBAT_STATUS_AND_PLAN.md`, `CLEANUP.md`. Each one
declared itself superseded by `CURRENT.md` and `resume.md`; the index and the reading order
are in [`docs/archive/README.md`](docs/archive/README.md).

The full map — every design document, with reading order by question — is
[`dofus-network/docs/README.md`](dofus-network/docs/README.md).

---

## 18. Third-party components

| component | licence | where |
|---|---|---|
| `wireproxy` | GPL-3.0 | `bin/warp/wireproxy.exe` |
| `wgcf` | MIT | `bin/warp/wgcf.exe` |
| `warp-plus` | MIT | `bin/warp/warp-plus.exe` |
| Edge WebView2 runtime | Microsoft EULA | installed by `bin/webview2` |
| Python runtime | PSF | `runtimes/python` |
| Dofus Touch client bundle | Ankama, all rights reserved | downloaded at runtime, not redistributed |

The Dofus Touch bundle is fetched from Ankama's own servers at run time and
patched locally; it is not shipped in this repository or in the installer.
