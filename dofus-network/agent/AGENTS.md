# AGENTS — working inside `dofus-network/agent/`

Instructions for agents modifying this package. Documented against HEAD
`104a2aa`. Companion docs: `docs/agent/planner.md`, `docs/agent/commands.md`,
`docs/agent/quests-nav.md`, `docs/farm/bridge.md`, `docs/farm/host.md`.

## What this package is

The agent layer: it reads the game state the client page reports, decides the
next tool call, executes it against one of three backends, and records every
step as trajectory data.

- `planner.py` / `planner_nn.py` / `plan_stack.py` — quest/objective planning
  (see `docs/agent/planner.md`).
- `runtime.py` (`RulePolicy`), `commands.py`, `../ai/lexical_policy.py`,
  `../planning/goal_compiler.py`, `../ai/encoder_policy.py` — text → intent →
  tool (see `docs/agent/commands.md`).
- `executor.py` — dispatches validated calls to `local` / `sentinel` /
  `directive` backends; every execution becomes a trajectory `step`.
- `autopilot.py` — the autonomous loop: observe, choose, act, label, continue.
- `bridge.py` — the Python side of the client bridge (port file, secret,
  loopback opener); see `docs/farm/bridge.md`.
- `serve.py` — stdlib HTTP service, default `127.0.0.1:8895`:
  `GET /agent/health|tools|prompt|stats|trajectory`,
  `POST /agent/preview|execute|goal|observe`, `POST /brain/start|stop`,
  `GET /brain/health|status`, `GET /net/status`.
- `regression.py` + `regression_suites/` — the offline gate (below).
- `schema.py` — the tool action space. 31 tools loaded from
  `dofus-network/data/capabilities.json` (`schema.py:612`); `_BUILTIN_TOOLS`
  (`:74`) is the fallback. `validate_call` is the legality gate.

## Ports

| Service | Default | Resolution |
|---|---|---|
| Client directive bridge | 8893 (+6 fallback ports) | `bridge_port.txt` via `bridge.bridge_port()` — never hardcode |
| Agent HTTP service (`serve.py`) | 8895 | `--port`; port 0 supported |
| Combat brain (`../combat/combat_ai_server.py`) | 8891 | `combat_brain_port()`; page fetches `/v1/combat/decide` per fight turn |
| Sentinel | 8890 | `agent.config.sentinel_url()` |

## Running the tests

### `agent/regression.py` — the offline gate

Entry point: `main(argv)` at `regression.py:18521`, invoked as
`python dofus-network/agent/regression.py` (the file inserts `dofus-network/`
on `sys.path` itself, `:45-46`). **`main` accepts `argv` and parses nothing** —
there is no argparse, no `--help`, no suite selector; every invocation runs
the full sweep. Do not document or invent flags for it.

What one run does:

1. Publishes a transitions hold (`tools/build_live_transitions.py` `HOLD_PATH`,
   pid+epoch) so a concurrent corpus rebuild cannot move the manifest
   mid-run; removes it in `finally` (`:18522-18544`).
2. Runs `run()` (`:16641`) — roughly a thousand `check()` assertions across
   inline suites and `regression_suites/{combat,nav,quest,dialog,proxy,memory,common}.py`,
   under the `agent.witness` instrument.
3. Writes `data/last_gate_run.json` — `{checks, failed, failures, skipped,
   at, per_test}` — the countable claim `tools/doc_facts.py` checks docs
   against (`:18545-18558`).
4. Prints `N checks, M failed`; exits 1 on any failure, 0 otherwise.

### The repo gate

```sh
./gate.sh                    # local gate; JAX/Kaggle training suites skipped
./gate.sh --training         # include the training suites (Kaggle/CI)
./gate.sh --list             # what would run
./gate.sh --only combat      # suites whose path matches
./gate.sh --strict           # warnings are failures
```

`gate.sh` forwards every argument to `dofus-network/tools/gate.py`, which runs
each `test_*.py` under `dofus-network` in its own process (concurrency capped
at 4 workers by measurement; failing suites retried once in isolation), then
runs `agent.regression` alone with a 900 s budget (`--regression-timeout`).
It starts suites through a bootstrap that puts `dofus-network` on `sys.path`
because the embedded interpreter's `python311._pth` ignores `PYTHONPATH` —
`-m agent.regression` fails there without it (`gate.py:54-58`).

### Focused runs

```sh
python -m pytest dofus-network/agent/test_bridge.py        # any single test file
python -m pytest dofus-network/planning/test_live_tap.py
node tools/test_quest_accept.js                            # page-side JS checks (47 files under tools/)
```

`pytest.ini` sets `testpaths = dofus-network` and excludes the kaggle mirror;
bare `pytest` means "the suites the gate runs".

## Routing rules

1. **Text entry**: `parse_command(text, model=...)` (`commands.py:174`). A
   model answers only when `confidence >= 0.55` and `model_enabled()`; a
   broken model falls back to `rule_parse` silently. Model slots are grounded
   by `ai/lexical_policy.ground_call` — fill/repair only, never invented
   values.
2. **Intent legality**: `INTENT_SLOTS` (`commands.py:22`) drops slots an
   intent cannot carry before the planner sees them; `ACTION_TOOL`
   (`:34`) maps intent+action to the canonical tool; `None` = goal mode
   (QuestPlanner / GoalCompiler).
3. **Rule baseline**: `RulePolicy` (`runtime.py:155`) decides
   `DofusNLPEngine` → compiled regexes → `None`, and records *why* nothing
   was returned in `last_no_call` — a decline must be distinguishable from a
   crash.
4. **Tool legality is never learned**: `schema.validate_call`, `_should_stop`,
   `_farm_allowed`, kick-signature guards, and `BattleSolver` castability stay
   hard boolean masks. The continuous mechanisms in `continuous_routing.py`
   (soft routing, cross-attention, precision blend, learned termination)
   replace if/else *decisions* only; read the module docstring before touching
   either side.
5. **Directive dispatch**: page-side, `payload.tool` (lowercased) or
   `_agentDirectiveAliases[payload.directive]` (29 uppercase names,
   `scripts/mobile-disguise.js:14081`) selects one of 65 `_agentHandlers`
   (`:8838`). Unknown keys fail with `no client handler for tool`.

## CPU-only runtime constraint

The shipped agent runtime is CPU-only. There is no GPU/CUDA code path in this
package and none may be introduced casually:

- `../ai/encoder_policy.py:6` — the encoder policy "is the cheap CPU runtime
  that replaces the 100M decoder"; deliberately non-autoregressive, one
  forward pass feeds tool/argument heads.
- `model_cache.py:41` — ONNX sessions default to `("CPUExecutionProvider",)`;
  providers are only overridden when a caller passes them explicitly.
- `run_brain.py` — "the desktop's loopback observation service and local CPU
  model"; `serve.py`'s epilogue points at `run_brain.py --preview FILE` for
  "one CPU prediction".
- JAX/Kaggle training suites exist as local witnesses for GPU work elsewhere;
  the gate skips them by default and `--training` is opt-in. A missing
  training wheel must never surface as a pass or failure of this runtime.

## Invariants to preserve when editing

- **Loopback is never proxied.** Anything calling 127.0.0.1 uses the direct
  opener (`bridge.py:60-77`); `urlopen` honours `HTTP_PROXY` and a VPN-set
  proxy turns bridge calls into 502s. `test_bridge.py` pins this
  behaviourally and structurally — keep both properties.
- **Port truth is the port file.** Never hardcode 8893; read
  `bridge.bridge_port()`.
- **Two `ok` flags.** Transport `ToolResult.ok` and the game's
  `response.result.ok` are different; read both (`executor.py:1528`).
- **Quest claims are gated page-side** (`_questClaimCheck`,
  `scripts/mobile-disguise.js:4224`): an unexpected
  `QuestObjectiveValidationMessage` ends the server connection. Do not add a
  path that sends validation messages without the gate.
- **raw_send stays gated**: `debug.raw_send` requires
  `__agentAllowRawSend === true` + `confirm == name`; there is no other free
  `_cmSend` surface.
- **Travel budgets live in the planner**: a border is counted when sent, twice
  is the bound, failing routes die at `ROUTE_STEP_LIMIT` (12). Moving the
  count into a branch that "only sometimes" asks breaks multi-hop routes.
- **Every execution is recorded.** New tools must produce a trajectory step;
  the log is the SFT/RL dataset (`executor.py` docstring).