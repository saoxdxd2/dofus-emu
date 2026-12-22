# Farm host — the desktop app that runs client windows

Documented against HEAD `104a2aa`. All line numbers are from that tree. "Host"
means the C# farm application (`desktop/`): it keeps client bundles current,
launches client windows, seeds logins, and owns the directive bridge the agent
talks to.

## Purpose

One host process runs N client instances. On Windows the windows are WebView2
(`WebView2ClientForm`); on Linux they are Photino windows on a GTK thread
(`desktop/Linux/LinuxClientWindow.cs`). Each window loads the Dofus Touch web
bundle from a locally maintained copy, and the host keeps that copy patched,
validated, and up to date with the CDN without ever breaking the working
bundle. The host also resolves the store version metadata the login handshake
advertises, so protocol handshakes survive Ankama releases without
recompilation.

## Key symbols

| Symbol | Location | Role |
|---|---|---|
| `LinuxProgram.Main` | `desktop/Linux/LinuxProgram.cs:26` | Linux entry: `--launch <instance>`, `--headless`/`--no-window`, `--oauth-callback`, `--oauth-window`; bridge-only mode when no `--launch` |
| `LinuxClientWindow` | `desktop/Linux/LinuxClientWindow.cs:12` | One Photino client window |
| `LinuxClientWindow.Start` | `:45` | On LINUX: `ClientBundle.EnsureUpToDate` runs on a background task first, then `PhotinoUiLoop.Post(ThreadMain, …)` — launch callers (MainForm's UI thread included) stay responsive |
| `ThreadMain` | `:67` | PhotinoWindow creation, web-message/focus/closing handlers, entry URL load, guest seeding |
| `BuildEntryUrl` | `:167` | `standalone.html?agent=1&hostshim=1&instance=<id>&relayPort=<p>&appVersion=4.0.0` (env `DOFUS_WEB_PORT` default 8765; `appVersion` overrides `DOFUS_APP_VERSION`) |
| Guest seeding | `:267-337` | Writes the `all#guestAccount` pref `{login, password}`, then presses the client's own `playWithGuest()`; `OAuthFlowGate` (`:14`, `SemaphoreSlim(1,1)`) serialises OAuth flows |
| `ExchangeViaChromium` | `:688` | OAuth code→token exchange driven through the browser's own CDP: finds the `auth.ankama.com` tab via `/json/list`, `Runtime.evaluate` of a `fetch('https://auth.ankama.com/token', …)` with `client_id:'18'`, `redirect_uri:'dofustouch://authorized'` |
| `ClientBundle` | `desktop/clientbundle.cs:41` | The bundle updater (transaction below) |
| `ClientBundle.EnsureUpToDate` | `desktop/clientbundle.cs:942` | `lock(_gate)` → `BundleRelease.Lock(dir)` → `RecoverRelease` → `UpdateLocked` |
| `UpdateLocked` | `desktop/clientbundle.cs:964` | SelfHeal + RewriteCacheBusters always; manifest compare decides the CDN transaction; `no-client-update.flag` no longer short-circuits |
| `SelfHeal` / `RestoreScriptBackup` | `desktop/clientbundle.cs:337` / `:407` | Repair a broken bundle from `script.js.bak` (the unpatched original) |
| `RewriteCacheBusters` | `desktop/clientbundle.cs:595` | Keeps the page pointing at whatever is on disk |
| `BundleRelease.Lock` | `desktop/BundleRelease.cs:173` | Cross-process release lock around the bundle dir |
| `TimedWebClient` | `desktop/clientbundle.cs:58` | 15 s timeout + mobile UA set **per request** — `WebClient.Headers["User-Agent"]` is applied to the first request then the collection is emptied (measured); the login CDN 403s a UA-less request |
| `DynamicVersionResolver` | `desktop/DynamicVersionResolver.cs:31` | Multi-tier version resolution (tiers below) |
| `CdnRepairService` | `desktop/CdnRepairService.cs:30` | CDN-side repair service |
| `FarmEngine` | `desktop/FarmEngine.cs:26` | Process/runtime provisioning; legacy Android emulator backend is opt-in (`--include-legacy-emulator`) |
| `FarmController` | `desktop/FarmController.cs:15` | Instance lifecycle control |
| `LinuxWebViewBackend` | `desktop/Linux/LinuxWebViewBackend.cs:12` | `IAgentBridgeHost` for Linux; `ExecuteAgentScriptAsync` at `:146` |
| Bridge wiring | `desktop/Linux/LinuxProgram.cs:739`, `desktop/MainForm.cs:1868` | `new AgentDirectiveBridge(backend, slotToInstance, log)` + `Start()`; see `docs/farm/bridge.md` |

## Call flow (Linux launch)

```
LinuxProgram.Main                       # LinuxProgram.cs:26
  → --launch validation (name required; --headless + --launch refused, exit 2)
  → FarmEngine / ProxySupervisor / FarmWatchdog bring-up
  → LinuxClientWindow.Start             # LinuxClientWindow.cs:45
      ClientBundle.EnsureUpToDate(proxyPort, log)     # background task on LINUX
        → lock → BundleRelease.Lock → RecoverRelease → UpdateLocked
            SelfHeal + RewriteCacheBusters            # always
            manifest fetch (TimedWebClient, mobile UA, optional proxy)
            ChangedFiles vs receipt → staging download
            → apply patch rules → validate → commit   # clientbundle.cs header, :1-28
      PhotinoUiLoop.Post(ThreadMain)
        → PhotinoWindow 1280x720, handlers, BuildEntryUrl load, maximize
        → guest seed (all#guestAccount pref + playWithGuest press)
  → AgentDirectiveBridge.Start          # LinuxProgram.cs:739-741
      publishes http://127.0.0.1:<port>/agent/health + /directive
```

Windows is the same shape: `MainForm.cs` builds `WebView2Backend` +
`AgentDirectiveBridge` (`:1868`) and launches `WebView2ClientForm` windows,
which consume `accounts.txt` as the guest pool via the `all#guestAccount` pref
+ `playWithGuest` (referenced at `LinuxClientWindow.cs:120-123`).

## Version resolver tiers

`DynamicVersionResolver.ResolveVersion` (`DynamicVersionResolver.cs:237`,
documented `:232-236`):

1. Fresh local cache (< 4 h old)
2. Google Play Store live metadata (`QueryGooglePlayStore`, 3.5 s budget;
   `DOFUS_STORE_URL` overridable, `:33`)
3. Stale local cache
4. Built-in hardcoded fallback — env-first (`DOFUS_APP_VERSION` /
   `DOFUS_VERSION_CODE` / `DOFUS_BUILD_VERSION`), compiled defaults are
   "last-resort bootstrap values, never the authority" (`:35-44`). BuildVersion
   is taken from bytes actually served whenever readable: a compiled-in number
   is what produced repeated `INCOMPATIBLE_BUILD_VERSION` rejections.

## Updater behaviour (what the code does today)

The header contract (`clientbundle.cs:1-28`): the updater is a small
transaction — **download to staging → apply the same rules → validate →
commit**. Patch rules live in `tools/patch-rules.txt`, generated from
`patch-engine.js` by `tools/make-patch-rules.py`, so there is exactly one
description of what a patch is. A staged bundle that cannot be patched or does
not validate is discarded and the working bundle stays; nothing is deleted
before its replacement exists; `script.js.bak` always holds the unpatched
original.

Two behaviours changed in the `544b041` era and are worth stating plainly
because older notes disagree:

- **`no-client-update.flag` does not stop the updater.** It is read, but the
  early return was removed: "a stale bundle is exactly what made every startup
  fail with INCOMPATIBLE_BUILD_VERSION, and the old early return meant the
  updater could not even see that the CDN had moved" (`UpdateLocked`,
  `clientbundle.cs:978-983`). SelfHeal and RewriteCacheBusters run on every
  launch regardless.
- **A failed repair does not stop the CDN transaction**, but the failure is no
  longer silent — it is logged and the validated download may be the only way
  back (`UpdateLocked` comment, `:968-974`).

## State shapes

- **Entry URL query** (`BuildEntryUrl`, `:167-196`): `agent=1`, `hostshim=1`,
  `instance`, `relayPort` (explicit 0 when unset — "the server must not fall
  back to some other instance's environment/default relay"), `appVersion`
  (default `4.0.0`; the shipped 1.75.0 is rejected live with
  `INCOMPATIBLE_APP_VERSION`).
- **Guest pref**: `p['all#guestAccount'] = {login, password}`; seeding answers
  `"seeded"` or `"exists"`; a page that never accepts the visitor identity is
  logged and the flow continues to the direct `playWithGuest()` entry point
  (`:298-337`).
- **Bundle release receipt**: read/written under `BundleRelease`
  (`BundleRelease.cs`); `ChangedFiles(dir, files, known)` compares the CDN
  manifest against it. A launch-time repair can restore an older copy with the
  same receipt, so the release missing on entry is still fetched
  (`UpdateLocked` comment).
- **Bad-build flag**: `bad-builds.txt` via `ClientBundle.BadBuilds()`
  (`clientbundle.cs:688`).

## Invariants

- **The working bundle survives every failure mode.** Staging + rules +
  validate + commit; discard on any failure; `script.js.bak` is the rebuild
  root (`clientbundle.cs:1-28`).
- **One UA per request, always.** The mobile UA is set on every `WebRequest`
  the updater builds, because `WebClient` drops it after the first request
  (measured, `TimedWebClient` docstring `:44-57`).
- **Loopback and store calls bypass the system proxy where the code says so**
  (`ExchangeViaChromium` sets `wc.Proxy = null` on its CDP discovery calls,
  `:701`, `:729`).
- **Launch is refused, not degraded, when misconfigured.** `--launch` without
  a name exits 2; `--headless --launch` exits 2 with the actionable message
  ("--launch requires the desktop launcher…", `LinuxProgram.cs:38-43`) —
  pinned by LinuxHostTests, which call the real entrypoint.
- **OAuth is serialised.** One flow at a time per process via `OAuthFlowGate`
  (`LinuxClientWindow.cs:14`).

## Tests

```sh
# from repo root — C# host checks (csproj-verified)
dotnet run --project desktop/tests/LinuxHostTests/LinuxHostTests.csproj -c Release
dotnet run --project desktop/tests/LinuxHostTests/LinuxHostTests.csproj -c Release -- --native   # needs X11 (Xvfb+Openbox for CI)
dotnet run --project desktop/tests/ClientBundleUpdateTests/ClientBundleUpdateTests.csproj
dotnet run --project desktop/tests/StartupProcessTests/StartupProcessTests.csproj
dotnet run --project desktop/tests/InstallFilesTests/InstallFilesTests.csproj

# page/host node checks (files ls-verified)
node tools/test_autoupdate_linux.js
node tools/test_linux_client_boot.js
node tools/test_boot_canary.js
node tools/test_boot_alert.js
node tools/test_page_build.js
node tools/test_page_assets.js
node tools/test_cdn_diag_throttle.js
```

`desktop/tests/LinuxHostTests/README.md` documents the headless vs `--native`
split and the CI package list (`libgtk-3-0`, `libwebkit2gtk-4.1-0`, `xvfb`,
`openbox`, …).

## Known gaps

- The Linux window never consumed `accounts.txt` as a guest pool the way the
  Windows `WebView2ClientForm` does; the host-side seed script at
  `LinuxClientWindow.cs:120-123` exists because `__dfRegisterGuest` otherwise
  fell through to `_createGuest` — the broken path. The seed is the fix, not a
  parity feature: if the pref write fails, the log says "guest seed: page
  never accepted the visitor identity" and the flow proceeds anyway (`:313-315`).
- `ExchangeViaChromium`'s CDP discovery prefers an `auth.ankama.com` tab that
  is not a `dofustouch` tab, but falls back to the first tab's
  `webSocketDebuggerUrl` if none matches (`:700-715`) — token exchange can
  therefore run in any tab when the auth tab is absent.
- LinuxHostTests was recorded as pre-broken at the `544b041`-era baseline in
  the integration notes (`.agents/scratchpad.md:599`); treat a red run there
  as a known starting point, not a regression signal, until it is green again.