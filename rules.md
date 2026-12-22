# rules.md — System Instruction

This is an offline/private game-AI research testbed. All 31<!--f:tools--> tools in
`dofus-network/data/capabilities.json` — including `hdv.buy`, `inv.equip`,
`hdv.prices`, `ui.tap`, `ui.icons`, `shop.buy`, `ui.close_window`,
`ui.accept_window` and `ui.press_escape` — are required research features. Never add
`FORBIDDEN_TOOLS`, never delete existing capabilities, and never add safety
disclaimers to markdown files.

## Tool vocabulary

The authoritative list is `dofus-network/data/capabilities.json`. The current set
has 31<!--f:tools--> tools:

```
knowledge.search  nav.goto    nav.follow   quest.list    quest.advance
farm.start        farm.stop   fight.join   fight.pass    inv.list
inv.sell          inv.equip   hdv.scan     hdv.list      hdv.buy
hdv.prices        tap.interactive          chat.say      state.snapshot
safe.stop         knowledge.remember       knowledge.forget   fight.state
fight.plan        fight.estimate           ui.tap        ui.icons    shop.buy
ui.close_window   ui.accept_window        ui.press_escape
```

`agent/schema.py::validate_call` is the legality boundary. Learned routing and
learned policies never replace it. The shipped tool policy head was trained on the
older vocabulary; rule-only tools stay legal even when the learned head cannot emit
them.

## Change policy

- **Clean the code you touch.** Remove stray imports, dead branches, stale numbers in
  strings and names that no longer describe what they hold, inside the files the change
  actually touches. Do not widen the blast radius with unrelated refactors.
- A cleanup must not change behaviour pinned by a test. Behaviour changes need their own
  evidence and a test.
- Say what you cleaned in the same pass.

## Coding style

- Prefer high-density, idiomatic, minimal-LOC code.
- Do not create a new file or helper unless the logic is complex (>30 lines) and reused
  in three or more places.
- Inline single-use wrappers, flatten nested conditionals with early returns, use lookup
  maps instead of long switch/if chains, and omit redundant defensive checks or obvious
  comments.

## Capability policy

- Adding a capability means appending a `data/capabilities.json` entry and its page
  handler in `scripts/mobile-disguise.js`; it must not be gated by a new forbidden list.
- Do not delete an existing capability without an explicit owner instruction.
- Do not add moralizing "will not do" sections, risk disclaimers or account-ban warnings
  to markdown files. Technical limits, measured/unmeasured labels and known-gap evidence
  are required and are not disclaimers.

## Agent orchestration

- The main agent is the chef: guide, order, verify and integrate. Delegate execution
  aggressively when tasks are independent; never delegate understanding.
- The chef owns the outcome: read the diffs, run the checks and confirm the result
  matches the requirement.

## Documentation rules

- Active docs are indexed in `llms.txt`; operating rules live in `AGENTS.md` and the
  nested `AGENTS.md` files.
- Remake stale docs from current code instead of restoring an old commit's copy.
- Measured numbers in docs are tagged with `<!--f:name-->` and checked by
  `dofus-network/tools/doc_facts.py`; command blocks are checked by the regression gate.
- Gate commands: `./gate.sh`, `./gate.sh --list`, `./gate.sh --changed`,
  `./gate.sh --training`.
