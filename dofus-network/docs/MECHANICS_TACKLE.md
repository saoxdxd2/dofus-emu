# Tackle / dodge-lock — mechanics

**Status: server rule fitted for the tested cells (rounds 2–4, evidence dated
2026-12-15); residual cells listed in §4 are open.** Every number below is cited
to its evidence file:line. External evidence files (server probes and the w52
audits) live outside the repo — full paths in §6. Client references are to
`client/beautified/script.js` in this repo unless a line is quoted from an audit
report.

Lock (tackle block) prices leaving the neighbourhood of an enemy. Blocking and
escaping are the same pair of stats read from opposite sides: the tackler's
`tackle_block` and the mover's `tackle_evade`. Note this is **not** the
AP/MP-loss dodge pair (`dodgePA`/`dodgePM`, effects 160–163, actions 308/309) —
a distinct stat pair, never read by the tackle code (`env.py:771-773` per
`apmp` claim 11 notes; `apmp/REPORT.md:213-229`).

---

## 1. Formula

### 1.1 Preview probability (client)

```text
p_keep = (max(evade, 0) + 2) / (max(block, 0) + 2) / 2
```

`script.js:157114-157118` (`apmp/REPORT.md:158-159`). The audits call the same
value `p_dodge` (`SERVERCHECKLIST.md:25`): the share of each point pool the
preview expects the mover to *keep*. `p_keep` can exceed 1 (evade 3 / block 0 →
`(3+2)/(0+2)/2 = 1.25`, `SERVERCHECKLIST.md:174-175`); the preview then skips
the loss entirely (§3).

### 1.2 Fitted server rule (deterministic, once at origin)

On a **voluntary departure** from a cell adjacent to a tackler, per adjacent
tackler, using the mover's remainders **at departure**:

```text
block_i  = max(tackler_block_i, 0)
evade    = max(mover_evade, 0)
p_i      = (evade + 2) / (block_i + 2) / 2
MP_loss_i = floor(MP_at_departure * (1 - p_i) + 0.5)      (0 if p_i >= 1, preview gate)
AP_loss_i = floor(AP_at_departure * (1 - p_i) + 0.5)      (0 if p_i >= 1, preview gate)
MP_loss  = sum over adjacent tacklers of MP_loss_i        (multi-tackler sum: untested, §4)
AP_loss  = sum over adjacent tacklers of AP_loss_i        (multi-tackler sum: untested, §4)
achieved = min(requested_steps, MP_at_departure - MP_loss)
```

The loss is charged **once at the origin cell**, not re-rolled or re-priced per
step: `SERVERCHECKLIST.md:25` ("deterministic, once at origin per tackler").
Binary-roll and per-step-roll models are excluded by the data: binary predicts
debits of {0, full}, but the observed debits are intermediate (−2 MP / −5 AP),
and the single-step req=1 variant still paid the full −2 MP loss
(`SERVERCHECKLIST.md:25`). The `floor(x + 0.5)` half-up rounding and the
`p >= 1` skip are the client preview's (`script.js:157131-157132`,
`apmp/REPORT.md:168-172`); the preview prices per path node with node
remainders (`script.js:157183-157200`, `apmp/REPORT.md:169-172`), which is
where the server rule differs — see the env note at the end of this section.

Wire decomposition of a charged departure (`SERVERCHECKLIST.md:25`,
`trials3.jsonl` lines 11 and 29):

| action | meaning | blk3/ev0 cell |
|---|---|---|
| 101 `ACTION_CHARACTER_ACTION_POINTS_LOST` | AP_loss | −5 |
| 127 `..._MOVEMENT_POINTS_LOST` | MP_loss | −2 |
| 129 `..._MOVEMENT_POINTS_USE` | achieved steps | −1 (1 step) |

Snapshot totals therefore read ΔAP = −5, ΔMP = −(MP_loss + achieved) = −3.
In the fully-requested cell (requested = MP = 3) that total equals the full
requested MP (2 + 1 = 3) **plus** AP_loss (−5) — the round-2 candidate reading
(`RESULTS2.md:48-50`) — but the decomposition above is the general fitted
form: a req=1 variant still debited MP_loss 2 + use 1 (`trials3.jsonl` line 18;
`SERVERCHECKLIST.md:25`), so "full requested MP charged" must not be read as
the charge for req < MP. That cell is a residual (§4).

### 1.3 Remaining-0 edge: silent whole-move rejection

```text
if MP_loss >= MP_at_departure:  move rejected whole, zero debit (no 101/127 rows)
```

Tested cell: block 4 / evade 0 at MP 3 → `p = (0+2)/(4+2)/2 = 1/6`,
`MP_loss = floor(3 * 5/6 + 0.5) = floor(3.0) = 3`, remainder 0. All 13
departure turns (Purple Piwi lvl27 ×9, Yellow Piwi lvl26 ×4) showed
Δcell = 0, ΔAP = 0, ΔMP = 0, no movement rows — preview debit-with-0-steps is
excluded by the zero deltas (`RESULTS4.md:38-45`). **Confound, recorded:**
no same-fight non-adjacent move control inside those two block-4 fights;
movement encoding was validated same-session in the block-3 fight below
(`RESULTS4.md:44-45`). The earlier round-3 sighting (L26/L27, N=2,
`SERVERCHECKLIST.md:26`) is consistent but was confounded the same way.

### 1.4 Worked cells and trial counts

| cell | p_keep | MP_loss (dep MP3) | AP_loss | observed |
|---|---|---|---|---|
| block 3, evade 0, MP3/AP6 | 0.2 | floor(3·0.8+0.5) = 2 | floor(6·0.8+0.5) = 5 | ΔAP −5 / ΔMP −3, achieved 1 — **8/8 strict-clean** (`SERVERCHECKLIST.md:25`, trials3 L11–L14, L29–L32); +6 supporting block-3 departures same deltas (`RESULTS4.md:46-48`) |
| block 3, evade 0, MP3/AP3 | 0.2 | 2 | floor(3·0.8+0.5) = 2 | ΔAP −2 / ΔMP −3, achieved 1 — N=1 (`RESULTS4.md:49-51`) |
| block 4, evade 0, MP3 | 1/6 | floor(3·(5/6)+0.5) = 3 | (predicts 5) | silent rejection, zero debit — N=13 turns, 2 species (`RESULTS4.md:38-45`) |

Confidence on the charge rule is high (2 fully captured 101/127/129 triples +
8/8 identical debits); the steps rule is moderate (4/8 positions recovered via
the next-trial before-cell chain after a snapshot race). Wilson 95% CI on the
8/8 debit match is **[0.68, 1.00]** — but the binary-model exclusion is
logical (intermediate amounts), not statistical (`SERVERCHECKLIST.md:25`).
Excluded from the N=8, with reasons in the checklist: 10 no-op controls and
3 contaminated trials (`SERVERCHECKLIST.md:25`). The round-2 N=1 candidate
("truncates movement but still charges full MP", AP unchanged,
`RESULTS2.md:45-54`) is superseded by the round-3 re-derivation above.

**Env note (stale code comment, flagged not fixed here — docs-only task):**
`env.py:783-791` still says the server model is UNVERIFIED and that v1 charges
"the deterministic expected loss **per step**". The fitted rule charges once at
the origin with departure remainders. The preview arithmetic env already
matches (`env.py:795-801,1385-1390` per `apmp/REPORT.md:160-175`) is the
preview's per-node pricing, not the server's fitted once-at-origin rule.
`SERVERCHECKLIST.md:25` records the replacement impact for the env tackle
slice.

---

## 2. Stat sourcing: where block/evade come from

Final stats are assembled before the formula reads them:

```text
tackle_block_final = base_block + trunc(agility / 10)
tackle_evade_final = base_evade + trunc(agility / 10)
```

- `base_block` is the fighter characteristic / grade `tackleBlock`;
  `base_evade` is the fighter characteristic `tackleEvade` where the source
  carries one. The same assembly applies on both sides (player and monster
  fighters are both fighter characteristics in the client mirror).
- The `/10` fold: an agility **buff delta** `e` adds `~~(e / 10)` — truncation
  toward zero — to **both** `tackleEvade` and `tackleBlock`
  (`script.js:61387-61389`, `apmp/REPORT.md:215-216`), reversed on expiry
  (decrement path, `script.js:61439-61440` per `apmp/REPORT.md:66-68`).
  `env.py:813-818` carries the matching helper `tackle_agility_bonus`
  (trunc toward zero). The monster sheet's displayed block likewise includes
  an agility term on top of grade `tackleBlock`
  (`script.js:48390`, quoted at `apmp/REPORT.md:216-217`).
- Monster grades: the raw grade table carries `tackleBlock` and `agility` and
  **no evade field** (`monsters/REPORT.md:124-129`), and `monsters.jsonl`
  grades carry neither `tackleBlock` nor any evade/lock field
  (`monsters/REPORT.md:120-122`). So for a monster, `base_evade` has no grade
  source: evade = `trunc(agility/10)` on the grade agility, and
  block = grade `tackleBlock + trunc(agility/10)`.
- Live corroboration (derived check, raw grades vs live `fight.state`):
  Pink Piwi grade 1 (lvl22, `tackleBlock` 0, agility 33) was observed live at
  block 3 / evade 3 (`trials3.jsonl` line 18) — `trunc(33/10) = 3` on both
  sides. Yellow Piwi lvl26 (agility 46) was observed at block 4 / evade 4
  (`trials4.jsonl` line 42 via `RESULTS4.md:41-42`) — `trunc(46/10) = 4`.
  Raw grade source: `recon/static/raw/class_Monsters.json` monster 492
  grade 1 and monster 493 grade 4.

### 2.1 Where our packs/builders stamp the pair — and the gap

| surface | behaviour |
|---|---|
| `env.initial_state` | consumes `tackle_block`/`tackle_evade` only when **both** keys are present in state; absent keys ⇒ tackle OFF, legacy play bit-identical (`env.py:757-764,792`, gates `env.py:5636-5640` per `apmp/REPORT.md:218-219`) |
| regime packs (`build_dataset.py`) | the **only** emission: `tackle_block := lock`, `tackle_evade := dodge` — player 50/50 declared sheet, enemy slots 0.0 (`build_dataset.py:63-64,2107-2118`; `apmp/REPORT.md:219-221`) |
| `generate_encounters._write_default_regime` | copies the stamped lock/dodge pair onto every slot; enemy slots stay 0.0 (`generate_encounters.py:363-368`; `monsters/REPORT.md:70-72`) |
| live packs (`live_adapter.FightAdapter.build`) | stamps neither key — tackle OFF on live boards, rather than activating on invented 0/0 stats (`live_adapter.py:4652-4658`; `apmp/REPORT.md:221-222`) |
| regen packs vs raw grades | enemy `tackle_block` is 0 in the sample and mismatches raw `tackleBlock` in **161/722** instances (561 coincidental raw zeros) (`monsters/REPORT.md:125-127`) |
| dataset packs | predate the tackle keys entirely — no `tackle_block`/`tackle_evade` keys at all (`monsters/REPORT.md:137-138`) |
| agility fold in builders | helper exists (`env.py:813-818`) but no builder calls it; agility is resolved only to spend on initiative (`apmp/REPORT.md:222-224`) |

**Known live-pack gap:** no shipped live pack activates tackle with real
monster lock/evade. The preview would charge
`floor(rem·(1−p)+0.5)` from the real stats; live env pays 0, and regime packs
pay from invented enemy zeros (`apmp/REPORT.md:226-229`). Closing this is a
builder change (grade `tackleBlock` + agility/10 fold, evade from
agility/10 where no base exists), not a formula change — out of scope here.

---

## 3. Escapes and eligibility gates

Charging applies to **voluntary movement departures** (the walk path that
sends `GameMapMovementRequestMessage`, `script.js:157034-157037` region per
`env.py:790-791`; origin-cell pricing `script.js:157193-157200`).

**Exempt — not voluntary walks** (preview/env-model status; no live
server-probe trial for these sits in the evidence files):

- forced displacement (push/pull/slide) and teleport/swap/carry/throw —
  "`Teleport/swap/carry/throw/slide are exempt (not walking BFS … preview-
  consistent); only `_grid_exact_move` is charged`" (`env.py:790-792`).
- invisibility-break movement: the preview's tackler/mover predicates both
  exclude invisibility states (`script.js:157103-157112`,
  `apmp/REPORT.md:200-204`), so no preview loss is priced through them.

These exemptions carry the same status as the gates below: preview-consistent,
env-modelled, **not live-probed server-side** (§4).

**Eligibility gates** (who may tackle / be tackled): the client preview gates
the tackler on `!STATE_CANNOT_TACKLE`, `!STATE_CHARACTER_ROOTED`, `canTackle`,
alive, enemy team, not carried, invisibility states
(`script.js:157103-157107`), and the mover on `STATE_CANNOT_BE_TACKLED`,
`STATE_CHARACTER_ROOTED`, carried/invisibility (`script.js:157109-157112`) —
`apmp/REPORT.md:200-204`. State ids: ROOTED 6, CANNOT_TACKLE 95,
CANNOT_BE_TACKLED 96 (`SERVERCHECKLIST.md:26`). Status:

| gate | client preview | server live | env |
|---|---|---|---|
| CANNOT_TACKLE (95), ROOTED (6) on tackler | gated | untested — no state-carrier trial (`SERVERCHECKLIST.md:26`) | NOT modelled (`env.py:771-773`; `apmp/REPORT.md:205-208`) |
| CANNOT_BE_TACKLED (96), ROOTED (6) on mover | gated | untested, same | NOT modelled, same |
| alive / enemy / not carried | gated | exercised implicitly by every charged trial (adjacent enemy tackler) | modelled (`env.py:1245-1272` per `apmp/REPORT.md:205-206`) |
| invisibility | gated both predicates | untested | conditional on a pool being carried (`apmp/REPORT.md:208`) |

Until a state-carrier probe lands (§4), do not read the preview gates as
server truth.

---

## 4. Open residuals

Each row: what is untested, why it matters, and the probe that closes it.
Specs are from `SERVERCHECKLIST.md:165-179` (Round-4 §E2R) and
`RESULTS4.md` verdicts; probes not yet run are marked with their blocker.

| # | residual | state today | probe that closes it |
|---|---|---|---|
| R1 | **evade > 0 / `p >= 1` gate server-side** (e.g. evade 3 / block 0 → preview p 1.25, no charge predicted) | Untested live. Round 4: 31 enemy turns started adjacent to Myai (block 0), enemy cell changed in 0/31 — Piwi AI melee-attacks in place, zero true departures (`RESULTS4.md:55-58`) | Enemy-turn capture: Piwi departs Myai's adjacency, N≥10, observable = Piwi AP/MP deltas (`SERVERCHECKLIST.md:174-176`). Needs a departing-AI setup, not more Piwi turns of the same kind |
| R2 | **multi-tackler summation** (sum of per-tackler floors in preview, `script.js:157131-157132`; server could floor the sum instead) | Untested. Round 4 blocked: the one turn starting adjacent to ≥2 block-4 enemies ended in death before the multitackle turn, N=0 (`RESULTS4.md:52-54`) | Stand adjacent to two tacklers, departure ×10; observable = 101/127 amounts vs single-tackler prediction (floor(sum) vs sum of floors) (`SERVERCHECKLIST.md:171-173`) |
| R3 | **`.5`-rounding edges** — `floor(x+0.5)` at exact halves and near-halves beyond the tested cells | Half-up is preview-exact (`apmp/REPORT.md:168-172`). Tested cells: 2.4→2, 4.8→5, 2.4→2 (§1.4) and the block-4 cell 3·(5/6)=2.5→3 (§1.3, confound noted). Other exact-half cells untested | Discriminating cell from cited constants: block 0 / evade 0 gives p=0.5 (`apmp/REPORT.md:161-162`); at MP 5 the loss term is 2.5 — half-up predicts 3, floor/trunc predicts 2. Departure ×10 at MP5/block0, observable = 127 debit |
| R4 | **exact loss formula at untested cells** — MP≠3, AP≠6 (clean), req<MP, blocks other than 3/4 | MP1-remainder cell never reached (N=0, `RESULTS4.md:51`); AP3 cell is N=1 (`RESULTS4.md:49-51`); the req=1/AP variant (trials3 L18) lacks its 101 row, so AP_loss there is ambiguous (`SERVERCHECKLIST.md:177-179`); every charged strict trial is 1 tackler, evade 0, MP3, AP6 (`SERVERCHECKLIST.md:26`) | Walk-first departure at MP1 ×10; clean pre-cast departure at AP3 (cast, settle, depart) ×10, observable = 101/127 vs `floor(rem·(1−p)+0.5)` at rem 1/3 (`SERVERCHECKLIST.md:177-179`) |
| R5 | **exemptions server-side** (push/forced displacement, teleport, invisibility-break — §3) | Preview/env-model only; no trial in the evidence files | Same-fight pair: voluntary departure (charged control) vs forced/teleport exit from the same tackler adjacency; observable = absence of 101/127 rows and AP/MP deltas on the forced exit |
| R6 | **eligibility gates server-side** (ROOTED 6, CANNOT_TACKLE 95, CANNOT_BE_TACKLED 96) | No state-carrier trial exists (`SERVERCHECKLIST.md:26`, row 2e); env does not model them (`env.py:771-773`) | Departure adjacent to a tackler carrying the gate state (rooted / CANNOT_TACKLE), and a gated mover's departure, N≥10 each; observable = 101/127 present (server ignores gate) vs absent (server enforces) |

The remaining-0 edge (§1.3) is **not** in this table: it moved from residual
(`SERVERCHECKLIST.md:26`, N=2 confounded) to answered at N=13 in round 4
(`RESULTS4.md:38-45`), confound recorded there and in §1.3.

---

## 5. Bridge-nav caveat — why a map can strand the character

> **Bridge model ≠ game truth.** On map **150736385** the bridge reported
> `exits=[] neighbours={}` and refused every exit form — `nav.goto` by map id
> (all directions), by direction ("no exit"), and by cell ("no path" to every
> neighbour 522/523/550/551 and every historical door cell), plus raw
> `GameMapMovementRequestMessage` steps in all 4 cardinal directions from
> cell 537 (sent ok, no move), `fight.join`, monster-attack sends and door
> taps (`RESULTS4.md:96-106`; `trials4.jsonl` R4-stuck#1). The character
> stayed alive at HP220, cell 537 (4,-15), not in fight
> (`RESULTS4.md:16-18,110-112`).

Read that incident correctly:

- The map exists in game (the character arrived via edge transitions
  148375559→148375561→150736385, and monster groups are present on it:
  493@290, 492@434 — `RESULTS4.md:94-96,105`). The failure is in the **bridge
  nav graph**, which may lack this map id — not evidence about the map, the
  server, or any combat mechanic.
- Never infer a mechanics answer from a nav refusal. Round 4 lost its
  R4-5/R4-6/AP-side experiments to this stranding (`RESULTS4.md:92-106`),
  which is an infrastructure blocker, not a verdict on those questions.
- Fallback status: **no automated fallback is recorded in the evidence.**
  The recorded state is owner retrieval — "manual client walk may differ
  from bridge nav" (`RESULTS4.md:17-18`), app left running bridge-live with
  the character stranded (`RESULTS4.md:108-114`). Any future fallback
  (manual walk, nav-graph repair) needs its own probe/record; until then,
  treat `exits=[]` on a reached map as bridge-graph absence and stop.

---

## 6. Evidence pointers

All paths absolute; nothing here is in-repo except the client/env lines cited
inline.

| evidence | path | what it pins |
|---|---|---|
| Fitted formula + trial counts (rows 1–2) | `/home/sao/kaggle-out/serverprobe/SERVERCHECKLIST.md` (row 1 line 25, row 2 line 26; Round-4 spec lines 165–179) | §1 formula, §1.4 counts, §4 probes |
| Round-2 N=1 candidate (superseded) | `/home/sao/kaggle-out/serverprobe/RESULTS2.md:45-54` | §1.4 superseded reading |
| Round-4 verdicts + stranding | `/home/sao/kaggle-out/serverprobe/RESULTS4.md:38-58` (tackle), `:16-18,92-106` (bridge nav) | §1.3 rem-0 edge, §4 R1/R2/R4 blockers, §5 |
| Raw trials, round 3 | `/home/sao/kaggle-out/serverprobe/trials3.jsonl` (L11 line 11, L18 line 18, L29 line 29, L26/L27 lines 26–27) | 101/127/129 decomposition, req=1 variant, Piwi sourcing |
| Raw trials, round 4 | `/home/sao/kaggle-out/serverprobe/trials4.jsonl` (152 records; R4-stuck#1) | §1.3 N=13, §5 incident record |
| Preview formula, gates, emission (claims 7–11) | `/home/sao/kaggle-out/audit52/apmp/REPORT.md:156-229` | §1.1–1.2 preview, §2.1 pack stamping, §3 gates |
| Monster grade sourcing + pack gaps | `/home/sao/kaggle-out/audit52/monsters/REPORT.md:120-129,137-138,225-226` | §2 grade fields, 161/722 mismatch |
| Client preview + agility coupling | `client/beautified/script.js:61387-61389,48390,157103-157200` | §1.1, §2 fold, §3 predicates |
| Env consumption + stale comment | `dofus-network/combat/encounter/env.py:757-792,813-818` | §2.1 gate, §1 env note, §3 exemption wording |

Registered in the docs map (`README.md`) and routed from `HANDOFF.md` §5/§6.
Formula changes land here first; `resume.md` §0 summaries defer to this file
until they are re-measured (precedence rule in `README.md`).
