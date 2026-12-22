# Architecture reassessment

A current reassessment of the system boundaries, decisions and risks. Sections are
numbered so `tools/docs_navigable.py` can generate and check the index.

## Index of sections

| § | what it settles |
|---|---|
| **1** | System shape |
| **2** | Decision: no wholesale Rust rewrite |
| **3** | Decision: safety is not learned |
| **4** | Decision: no gradients online |
| **5** | Decision: documentation is generated/checked, not restored |
| **6** | Decision: gate is data-driven and history-aware |
| **7** | Open risks |

## 1. System shape

The system is split at stable interfaces:

- **Desktop host (C#)** — windows, profiles, bundle upkeep, proxy supervision and
  the loopback directive bridge. Windows uses WebView2; Linux uses Photino/GTK.
- **Client page script (JS)** — `scripts/mobile-disguise.js` supplies the phone-like
  browser surface and the `_agentHandlers` tool implementations.
- **Relay (Go)** — per-instance local proxy with pinned egress and asset cache.
- **Agent and combat (Python)** — planner, prompt engine, learning services, combat
  env/solver/policy and training pipelines.

The boundaries are JSON/HTTP/CLI. Keeping them stable lets each side be tested
offline.

## 2. Decision: no wholesale Rust rewrite

The intelligence layer is Python and the training/inference ecosystem is still
changing; the host is already C# and the stealth layer spans JS and C#. The loop is
network/client-bound, so a Rust rewrite would not speed up the hot path and would put
the existing verification surface at risk. Narrow Rust sidecars (relay/proxy
multiplexer, wire parser) remain an option only if profiling proves a bottleneck.

## 3. Decision: safety is not learned

`agent/schema.py::validate_call` remains the single legality boundary. Learned
routing, phrase tables, planner heads and verifier heads never bypass it. A learned
component that would veto actions must pass a calibration/validation gate and stay
reversible.

## 4. Decision: no gradients online

Online experience updates memory (phrase table, ledgers, posteriors). Offline rounds
write candidates and promote only on held-out evidence (D29/D32–D34). Promotion is
backed up and recorded in a ledger.

## 5. Decision: documentation is generated/checked, not restored

The pre-wipe docs restored in the repository history had drifted (for example
`resume.md` quoted transition rows as 474 while the manifest held 890). Docs are now
remade from the current tree and checked mechanically:

- `tools/doc_facts.py` checks tagged measurements.
- `tools/docs_navigable.py` checks generated indexes.
- the docs integrity suite checks links, command blocks and fact tags.
- `llms.txt` indexes every active document.

## 6. Decision: gate is data-driven and history-aware

`dofus-network/tools/gate.py` discovers suites, reads optional markers/config, adapts
jobs/timeouts to the host and history, runs a node tier and docs integrity suite,
serializes heavy suites with a flock, and records history for flakiness and advisory
rot. `--changed` provides a diff-scoped inner loop without weakening the default
green decision.

## 7. Open risks

1. Live evidence is stale (G7); offline green cannot prove live progress.
2. Combat mastery has 0/215 bosses beaten (G2); fight volume is the constraint.
3. Advisory hardcodes remain red (G5); derive them from live data.
4. The bridgenav regression is still present (G3).
