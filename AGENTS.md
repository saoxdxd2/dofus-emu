# AGENTS.md — repo root (dofus-touch-farm)

Dofus Touch farm/agent/combat stack: the C# desktop host (`desktop/`) runs N
Dofus Touch client windows (WebView2 on Windows, Photino/GTK on Linux); the
Python agent (`dofus-network/agent/`) plans and drives them over a loopback
directive bridge; the combat core (`dofus-network/combat/`) is a vectorised
Markov fight environment with a self-play PPO trainer; `tools/` and
`dofus-network/tools/` hold the build, test, and publish pipeline.

## Nested AGENTS.md map

Read the scoped doc before editing anything in that tree.

| Scope | Doc | Covers |
|---|---|---|
| `dofus-network/combat/` | `dofus-network/combat/AGENTS.md` | env invariants, LEGACY_SHA256 pins, round cap, combat test commands |
| `dofus-network/agent/` | `dofus-network/agent/AGENTS.md` | agent layer, ports, `regression.py` offline gate, routing rules, CPU-only constraint |
| `dofus-network/tools/` | `dofus-network/tools/AGENTS.md` | heavy-test flock discipline, gate.sh, sync/publish, Kaggle slot rules |

Module docs live in `docs/` (agent, farm, combat, data, protocol, tools);
every one of them is indexed with a one-line description in `llms.txt`.

## Setup

- Python: `gate.sh` resolves the interpreter in order
  `runtimes/python/bin/python3` -> `.venv/bin/python` -> `venv/bin/python` ->
  `python/bin/python3` -> PATH (`python3`/`python`). `gate.bat` runs on the
  embedded `runtimes\python` interpreter on Windows.
- `dofus-network/data/maps` is gitignored (2,697 files, main checkout only).
  A fresh linked worktree has none; `tools/run_pytest_heavy.sh` and
  `dofus-network/tools/gate.py` symlink it in from `$DOFUS_MAPS_DIR` or the
  main checkout automatically.
- .NET desktop host: `dotnet build desktop/DofusFarm.Desktop.csproj`
  (also `DofusFarm.Installer.csproj`, `DofusFarm.Uninstaller.csproj`).

## Commands (ls-verified)

```bash
./gate.sh                          # green decision; JAX/Kaggle training suites skipped
./gate.sh --training               # include training suites (Kaggle/CI runs)
./gate.sh --list                   # what would run
./gate.sh --only combat            # suites whose path matches (also --only node, --only docs)
./gate.sh --changed                # diff-scoped inner loop vs HEAD (or --changed REF)
./gate.sh --history                # recent runs, flaky and slow suites
./gate.sh --strict                 # warnings are failures

cd dofus-network
tools/run_pytest_heavy.sh combat/test_env_mechanics.py -q   # heavy: flock-serialized
tools/run_pytest_heavy.sh combat/test_tackle.py -q          # light: no lock
python agent/regression.py                                  # offline agent gate: full sweep, no flags

cd ..
npm test                           # = node tools/js-error-finder.js
node tools/test_quest_accept.js    # page-side JS checks; 47 test_*.js under tools/
node tools/test_session_login.js   # login press policy (also test_login_ban.js, test_login_cooldown.js)

dotnet build desktop/DofusFarm.Desktop.csproj
```

`dofus-network/tools/gate.py` runs the Python suites, the root Node tier
(`tools/test_*.js`, tutorial audit, page syntax), the docs integrity tier
(`doc_facts`, `docs_navigable`, `check_docs`), and `agent.regression`. It is
configurable via `dofus-network/gate.json` / `$DOFUS_GATE_CONFIG` and per-file
`# gate: training|advisory|heavy|skip` markers; heavy suites take the same
`/tmp/opencode/pytest-heavy.lock` flock and run serially. `--changed` scopes
the inner loop by imports/stems; `data/gate_history.json` drives adaptive
timeouts and flakiness reporting. Full rules: `dofus-network/tools/AGENTS.md`.

`run_pytest_heavy.sh` flock discipline: if ANY argument substring-names a heavy
suite (`test_env_mechanics`, `test_live_adapter_mech`,
`test_generate_encounters`, `test_train_warmstart`, `test_mech_net`,
`test_grid_train` — paths, `::node` ids and `-k` expressions all count), it
takes an exclusive `flock` on `/tmp/opencode/pytest-heavy.lock` and holds it
for the whole run. Never parallelize heavy suites yourself (no xdist, no
background `&`) — the flock is the serialization mechanism (host budget
7.7 GB RAM, no GPU). Full rules: `dofus-network/tools/AGENTS.md`.

`agent/regression.py` parses no arguments and has no suite selector — every
invocation runs the full sweep (~1000 `check()` assertions) and writes
`dofus-network/data/last_gate_run.json`. Do not invent flags for it.

## Hard invariants

Anchored detail lives in the nested docs; these are the ones that cross tree
boundaries.

1. **Enemy stats are fetched, never scaled.** Monster HP, AP, MP, level and
   the five resistances come from the fetched monster grades
   (`dofus-network/data/cache/monsters_full.json`, gitignored, main checkout;
   `combat/encounter/build_dataset.py:35`); nothing inflates, scales or
   defaults them (`dofus-network/combat/AGENTS.md` #1, pinned by
   `test_stats_defaults42.py`).
2. **LEGACY_SHA256 pin discipline.** Re-baseline a pin only when the diff is
   purely additive emission keys AND A/B-verified; never edit a pin to make a
   behaviour change pass (`combat/AGENTS.md` #4).
3. **Presence-gated tables.** New `spell_*` table columns register as zeros
   and gate by presence in `step`/`observe`; a corpus predating them must play
   bit-for-bit as before (`combat/AGENTS.md` #5).
4. **Round cap 60.** `Config.max_rounds = 60`, pinned at `env.py:179`,
   `train.py:4481` and both entry argv sites
   (`tools/build_encounter_training.py:624,793`); beyond 60 rounds a fight is
   hanging/stalling. Pinned by `test_cap60.py` (`combat/AGENTS.md` #3).
5. **Seeded login only.** The host seeds the guest identity (writes the
   `all#guestAccount` pref, presses the client's own `playWithGuest()`) before
   the page's login flow; `session.login` refuses to press inside a login
   cooldown unless `force`, and a permanent ban is answered without a press
   (`docs/farm/bridge.md` § Invariants).
6. **No reset channel on the agent surface.** The directive bridge serves
   exactly `POST /directive` and `GET /agent/health`; neither the 31 registry
   tools nor the 65 page handlers resets a window or session. The repo's only
   `/v1/combat/reset` belongs to the combat brain server
   (`dofus-network/combat/combat_ai_server.py:770`), loopback and page-facing
   — unreachable from agent directives (`docs/farm/bridge.md` § Inventory).
7. **Safety is not learned.** Tool legality stays in
   `dofus-network/agent/schema.py` `validate_call`; learned routing and the
   continuous-routing mechanisms never touch it (`dofus-network/agent/AGENTS.md`
   § Routing rules, `docs/agent/commands.md` § Invariants).

## Where things live

| Path | Role |
|---|---|
| `desktop/` | C# farm host: client windows, client-bundle upkeep, directive bridge (`agentbridge.cs`) |
| `dofus-network/agent/` | Python agent: planner, executor, autopilot, learning services, `serve.py` |
| `dofus-network/combat/` | Fight env + PPO trainer (see `dofus-network/combat/AGENTS.md`) |
| `dofus-network/tools/` | gate, heavy-test wrapper, encounter pipeline (see `dofus-network/tools/AGENTS.md`) |
| `scripts/mobile-disguise.js` | The page script injected into every client window (65 `_agentHandlers`) |
| `tools/` | Root-side build/audit/test scripts (js-error-finder, db builders, 47 `test_*.js`) |
| `docs/` | Module docs, indexed by `llms.txt` |

Machine-readable index of every doc: [`llms.txt`](llms.txt).
