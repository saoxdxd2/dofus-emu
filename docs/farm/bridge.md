# Farm bridge — directives from the Python agent to the client page

Documented against HEAD `104a2aa`. All line numbers are from that tree.

## Purpose

The bridge is the only path by which the Python agent acts inside a live client
window. A directive is an HTTP POST to a loopback port the desktop app owns;
the app executes a JS function inside the target window's page; the page's
handler map performs the action against the game client and returns a JSON
envelope. Three processes are involved:

1. **Python agent** (`dofus-network/agent/`) — resolves the port, signs the
   request, POSTs `/directive`, reads the envelope.
2. **Desktop host C#** (`desktop/agentbridge.cs`) — `AgentDirectiveBridge`, a
   raw `TcpListener` speaking minimal HTTP on loopback, one window per
   directive.
3. **Client page JS** (`scripts/mobile-disguise.js`) — `_agentHandlers`, the
   handler map every directive lands in.

## Key symbols

| Symbol | Location | Role |
|---|---|---|
| `AgentDirectiveBridge` | `desktop/agentbridge.cs:38` | The listener, port fallback, request slots, per-directive dispatch |
| `IAgentBridgeHost` | `desktop/agentbridge.cs:32` | `GetActiveInstanceIds` + `ExecuteAgentScriptAsync`; implemented by `WebView2Backend` (`desktop/WebView2Backend.cs:19`) and `LinuxWebViewBackend` (`desktop/Linux/LinuxWebViewBackend.cs:12`) |
| `RunOneAsync` | `desktop/agentbridge.cs:467` | One directive on one instance; snapshot-in-one-round-trip, legacy two-call fallback |
| `GetCandidatePorts` | `desktop/agentbridge.cs:59` | `DOFUS_BRIDGE_PORTS` list, else `DOFUS_BRIDGE_BASE_PORT`/8893 + offsets 0..6, else OS-assigned port 0 (`:167-193`) |
| `PublishPort` | `desktop/agentbridge.cs:213` | Atomic write of the chosen port to `bridge_port.txt` |
| `bridge_port` / `directive_url` | `dofus-network/agent/bridge.py:171` / `:180` | Python side reads `bridge_port.txt`; falls back to the env-resolved default only when there is no answer |
| `ensure_local_secret` / `local_headers` | `dofus-network/agent/bridge.py:88` / `:165` | Loopback auth secret + headers |
| `_NO_PROXY` / `local_opener` | `dofus-network/agent/bridge.py` (module docstring, `:66-77`) | Loopback must never be proxied — `urlopen` honours `HTTP_PROXY` and a VPN-set proxy turns 127.0.0.1 into a 502 |
| `Executor._client_payload` | `dofus-network/agent/executor.py:1528` | Reads the *game* flag `response.result.ok`, distinct from transport `ToolResult.ok` |
| `Executor._note_bridge_answer` | `dofus-network/agent/executor.py:1069` | Fast-fail circuit: two consecutive *transport* failures open the bridge for 15 s |
| `_agentHandlers` | `scripts/mobile-disguise.js:8838` | The handler map (inventory below) |
| `__agentDirective` | `scripts/mobile-disguise.js:14097` | Contract validation, alias resolution, dispatch, `__action_id` injection |
| `__agentDirectiveWithSnapshot` | `scripts/mobile-disguise.js:14140` | Directive + post-action snapshot in one script turn |
| `_agentDirectiveAliases` | `scripts/mobile-disguise.js:14081` | 29 uppercase directive names → tool keys (`AUTO_JOIN_COMBAT` → `fight.join`, …) |
| Wiring | `desktop/Linux/LinuxProgram.cs:739`, `desktop/MainForm.cs:1868` | `new AgentDirectiveBridge(backend, slotToInstance, log)` + `Start()` |

## Call flow

```
autopilot/executor (python)
  → bridge.directive_url()                    # bridge.py:180 — http://127.0.0.1:<port>/directive
  → POST {"id","ts","directive","tool","args","source","target_instance"}   # envelope per agentbridge.cs:20
  → AgentDirectiveBridge listener (TcpListener, loopback only)
      GET  /agent/health                      # agentbridge.cs:338
      POST /directive                         # agentbridge.cs:343 — everything else is 404
  → RunOneAsync(id, body, label, target, allowFallback)     # :467
      target must be an active instance; only an UNADDRESSED call falls back
      → ExecuteAgentScriptAsync(target,
          "window.__agentDirectiveWithSnapshot({payload,id,target})")   # 10 s
      → if that symbol is missing: legacy path —
          __agentDirective(body) (8 s) + __agentSnapshot() (2 s), envelope assembled in C#
  → page: __agentDirectiveWithSnapshot → __agentDirective
      DofusContracts.validateBridgeDirective (when the host injected it)
      tool key = payload.tool (lowercased) or _agentDirectiveAliases[payload.directive]
      _agentHandlers[key](args + __action_id)
  → envelope {ok, id, target, result, snapshot} back through the same socket
```

## Inventory (counted from source AND grep — both agree)

**`_agentHandlers` keys: 65.** Source: the object literal at
`scripts/mobile-disguise.js:8838-14080`; grep
`grep -cE "^\s+'[a-z][a-z0-9_.]*':\s*function" scripts/mobile-disguise.js`
returns 65. Breakdown:

- **25** of the 31 registry tools (`dofus-network/data/capabilities.json`,
  31 entries; `agent/schema.py:612` loads registry, `_BUILTIN_TOOLS` at `:74`
  is the fallback): `safe.stop, farm.start, farm.stop, fight.join, fight.pass,
  fight.state, nav.follow, nav.goto, inv.list, inv.sell, hdv.scan, hdv.list,
  hdv.buy, hdv.prices, inv.equip, tap.interactive, ui.tap, ui.icons, shop.buy,
  ui.close_window, ui.accept_window, ui.press_escape, chat.say, state.snapshot,
  quest.advance`.
- **40 handler-only keys** outside the agent action space: 36 `debug.*`
  (`debug.scenario … debug.probe`, incl. `debug.raw_send`,
  `debug.allow_raw_send`, `debug.version`, `debug.dbtables`, `debug.questdb`),
  plus `session.login`, `auth.guest`, `char.build`, `market.capture`.

The 6 registry tools with **no** client handler are local-backend:
`knowledge.search, knowledge.remember, knowledge.forget, quest.list,
fight.plan, fight.estimate`.

**Bridge HTTP routes: 2.** `POST /directive` and `GET /agent/health`
(`desktop/agentbridge.cs:20-21` header comment; dispatch at `:338` and
`:343`). The bridge serves **no `/v1` routes**.

**`/v1` routes that exist anywhere in the repo at this HEAD: 3**, all on the
combat brain server (`dofus-network/combat/combat_ai_server.py`; the page
fetches `127.0.0.1:8891/v1/combat/decide` per fight turn —
`scripts/mobile-disguise.js:2838`):

- `GET /v1/combat/profile` (alias `GET /profile`) — `:753`
- `POST /v1/combat/reset` (alias `POST /profile/reset`) — `:770`
- `POST /v1/combat/decide` — `:781`

plus non-`/v1` `GET /health` (`:750`) and `GET /health/stream` (`:759`).
Grep `grep -rn '"/v1[^"]*"' --include=*.py dofus-network` matches exactly the
server's three route sites plus its docstring (`:5`) and the two client
call-sites. Source count = grep count = 3.

## State shapes

- **Directive envelope in**: `{"id", "ts", "directive", "tool", "args",
  "source", "target_instance"}` (`agentbridge.cs:20`); `__agentDirective`
  validates via `window.DofusContracts.validateBridgeDirective` when present
  and refuses malformed envelopes before dispatch.
- **Envelope out**: `{ok, id, target, result, snapshot}` — assembled by
  `__agentDirectiveWithSnapshot` (page) or by C# on the legacy path.
- **Two `ok` flags**: `ToolResult.ok` is transport; the game's own rejection
  lives at `response.result.ok` inside `result.data` — "Read both or a refused
  directive looks like an empty success" (`executor.py:1528-1535`).
- **`__action_id`**: every handler receives `args.__action_id` (defined
  non-writable, `mobile-disguise.js:14126-14128`), stamped from the directive
  `id` so results can be correlated.

## Invariants

- **Seeded login.** The host seeds the guest identity before the page's own
  login flow: it writes the `all#guestAccount` pref
  (`{login, password}`) and presses the client's own `playWithGuest()`
  (`desktop/Linux/LinuxClientWindow.cs:267-337`; Windows does the same in
  `WebView2ClientForm`). The page side honours that contract: `session.login`
  refuses to press inside a login cooldown unless `force` — pressing re-arms
  the lockout (`mobile-disguise.js:11931-11940`) — and a permanent ban is
  answered *without* a press, because another press is another auth attempt,
  not a retry (`:11944-11954`). The lockout-recovery code gives the host
  seeder its five-attempt budget back so a future launch seeds normally
  (`:3815-3816`).
- **raw_send policy.** `debug.raw_send` sends a named client message only when
  `window.__agentAllowRawSend === true`, a `name` is given, and
  `args.confirm` exactly equals `name` (`mobile-disguise.js:11835-11851`).
  `debug.allow_raw_send` (`:11852`) is the only way that flag is set. No other
  handler path exposes `_cmSend` with a free message name.
- **Claim gates.** Quest-claim safety is enforced page-side before any
  validation message leaves the client — see `docs/agent/quests-nav.md`
  § Invariants.
- **Port truth is the port file.** The bridge publishes its actual bound port
  to `bridge_port.txt`; Python asks for it instead of hardcoding 8893 —
  "three copies of a default port is three chances to disagree"
  (`bridge.py` docstring). A leaked socket on the primary port falls through to
  the next candidate, then to an OS-assigned port (`agentbridge.cs:52-79`,
  `:167-193`); if no port can be published the bridge dies loudly
  (`:208-210`).
- **Addressed instances are never redirected.** `RunOneAsync` falls back to
  another active window only for unaddressed calls; a named instance or slot
  that is not active fails with the active list (`agentbridge.cs:462-489`).
- **Loopback is never proxied.** Both sides build direct openers/clients for
  127.0.0.1 (`bridge.py:60-77`; `test_bridge.py` pins this behaviourally and
  structurally).
- **Stall circuit.** Two consecutive "no page answered" failures open the
  bridge for 15 s; routing mistakes (a stale instance name) do not count
  (`executor.py:1069-1089`).

## Tests

```sh
# from repo root
python -m pytest dofus-network/agent/test_bridge.py          # loopback vs HTTP_PROXY
python -m pytest dofus-network/agent/test_e2e_pipeline.py    # routing + bridge fast-fail
node tools/test_session_login.js                             # login press policy
node tools/test_login_ban.js
node tools/test_login_cooldown.js
node tools/test_quest_accept.js                              # accept/claim shapes
node tools/test_char_build.js
```

All `tools/test_*.js` files exist at this HEAD (47 of them; `ls tools/test_*.js`).

## Known gaps

- The fast-fail circuit and the two-`ok`-flag contract are Python-side only;
  the C# bridge itself does not rate-limit or queue beyond
  `MaxConcurrentRequests = 512` (`agentbridge.cs:48-50`).
- `serve.py`'s docstring still says "The C# bridge (added next) will long-poll
  a directive queue here" (`dofus-network/agent/serve.py:25`). Stale prose:
  the bridge is the standalone listener on 8893+; `serve.py` (default
  `127.0.0.1:8895`) serves `/agent/*`, `/brain/*`, `/net/status` and does not
  long-poll directives.