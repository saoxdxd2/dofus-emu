# KNOWN GAPS — open register

This register was remade on 2026-12-22 from the current tree. Entries state what is
not true yet and how it was observed. Closed historical entries live in
`archive/KNOWN_GAPS_closed.md`.

## Index

| # | claim | verdict as recorded |
|---|---|---|
| **G1** | Unattended quest completion is not proven | — |
| **G2** | Combat mastery is far from the goal | — |
| **G3** | Bridgenav fix was reverted | — |
| **G4** | Verifier head promotion is pending | — |
| **G5** | Advisory suites are red | — |
| **G6** | Training suites are deferred | — |
| **G7** | Live evidence is historical | — |
| **G31** | Quest-start arithmetic correction | — |
| **G32** | Accept route: first half | — |
| **G33** | Accept route: second half | — |
| **G34** | Gate history is new | — |

## G1. Unattended quest completion is not proven

The agent can log in, move, talk, fight and use the market, but no end-to-end
unattended quest completion has been recorded in a live capture. `session_report.py`
quest deltas remain a hint, not proof.

## G2. Combat mastery is far from the goal

`combat/mastery.py` tracks a real ledger: 9 targets tracked, 4 beaten, 4 mastered,
1 failing, and 0 of 215 bosses beaten. Most targets are untried; the curriculum is in
place but live fight volume is the constraint.

## G3. Bridgenav fix was reverted

The bridge-nav fix from commit `1288933` was reverted by `544b041`:
`scripts/mobile-disguise.js` again discards an empty exits list with
`if(nid==null) continue`, and `tools/test_map_details.js` is missing. The node tier
and page suites do not currently catch this regression.

## G4. Verifier head promotion is pending

The verifier candidate is calibrated and passes the offline score gate, but promotion
is intentionally off until a validation contract built from live or human labels
exists (≥60 samples, above-baseline score).

## G5. Advisory suites are red

`combat/test_combat_integrity.py` reports the hardcoded `VALUE_WEIGHT = 0.2` in
`combat/grid_train.py:52`, and `combat/test_effect_id_hardcodes.py` tracks client
constants that still need deriving from live data. These suites are advisory in the
gate so they do not block unrelated fixes; the gate history now records their red
streak so they cannot rot silently.

## G6. Training suites are deferred

Seven JAX/Kaggle training suites are skipped by the local gate and run with
`--training` on the Kaggle/CI tier. A local green gate does not prove those suites.

## G7. Live evidence is historical

`data/evidence/live_sessions.jsonl` was last captured on 2026-11-12. No fresh live
session has validated the prompt engine, self-improvement, mastery and desktop UI
changes end to end.

## G31. Quest-start arithmetic correction

**The correction, because it is the more instructive finding.** The accepted-claim
breakdown is talk 519 + reply 112 + close 148 + start 366, so quest starts were 366
of 11,395 recorded rows (3.21%), not the earlier claim. The witness is in
[BASELINE.md](BASELINE.md).

## G32. Accept route: first half

Quest acceptance needs the objective-list refresh before the claim is re-read; the
page handler currently reconciles the dialog state but the accept route still relies
on a settle delay. See `docs/agent/quests-nav.md` for the claim gate contract.

## G33. Accept route: second half

The second half is the post-accept confirmation path: a claim response must be
matched against a later observation before the step is scored `advanced`. Until then
the verifier reports `noop` for late-landing claims.

## G34. Gate history is new

Gate history (`dofus-network/data/gate_history.json`) starts with this change, so
flakiness and advisory streaks have no long baseline yet.
