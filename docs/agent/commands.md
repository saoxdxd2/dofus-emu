# Commands — text-to-intent, goal compilation, and the encoder

Documented against HEAD `104a2aa`. All line numbers are from that tree.

## Purpose

Three layers turn player text into something the planner can execute:

1. **`parse_command`** (`dofus-network/agent/commands.py`) — the user-command
   contract: one intent plus a slot dict. Rule baseline always available; a
   learned model may answer first when it is sure.
2. **`GoalCompiler`** (`dofus-network/planning/goal_compiler.py`) — compiles
   quest prose into planner `Goal`s and *structurally falsifies* them against
   the quest graph / recipe DAG before anything is planned.
3. **`EncoderPolicy`** (`dofus-network/ai/encoder_policy.py`) — the learned
   text-to-action model: one bidirectional encoder forward pass feeding tool,
   argument-presence, enum, boolean, and span heads. Explicitly the cheap CPU
   runtime that replaces a 100M decoder.

## Key symbols

| Symbol | Location | Role |
|---|---|---|
| `parse_command` | `dofus-network/agent/commands.py:174` | Model answer when sure, else rule baseline |
| `rule_parse` | `dofus-network/agent/commands.py:118` | The regex rule baseline |
| `learned_model` / `model_enabled` | `dofus-network/agent/commands.py:154` / `:169` | Ambient model loading and its on/off gate |
| `intent_tool` | `dofus-network/agent/commands.py:44` | Intent+action → canonical tool (`ACTION_TOOL` map at `:34`) |
| `INTENTS` / `SLOT_KEYS` / `INTENT_SLOTS` | `dofus-network/agent/commands.py:19-33` | Vocabulary and the per-intent legality mask |
| `ground_call` | `dofus-network/ai/lexical_policy.py:477` | Grounds slots against the sentence after a model answer |
| `LexicalCommandPolicy` | `dofus-network/ai/lexical_policy.py:177` | Trained lexical policy (field heads over the corpus) |
| `recount` / `read_stated` / `extract_value` | `dofus-network/ai/lexical_policy.py:75` / `:117` / `:155` | Slot repairs: relocate a stated count, fill stated digits, longest verbatim value |
| `GoalCompiler` | `dofus-network/planning/goal_compiler.py:132` | Prose → verified `GoalResolution` |
| `ActiveGoalFalsifier` | `dofus-network/planning/goal_compiler.py` | Runtime falsification of an active goal (used by `planning/live_tap.py:95`) |
| `EncoderPolicy` | `dofus-network/ai/encoder_policy.py:116` | Multi-task encoder: tool + argument heads in one pass |
| `Encoder` / `WorldStateEncoder` | `dofus-network/tools/state_encoder_probe.py:252` | Probe harness for the encoder stack |

## Call flow

```
player text
  → parse_command(text, model=...)            # commands.py:174
      model is None → learned_model()         # ambient
      prediction = model.predict(text)
        confidence ≥ threshold (0.55) and model_enabled()
          → intent_tool → ground_call(tool, slots, text)   # ai/lexical_policy.py:477
          → {intent, slots, source: "model", confidence}
        else / broken model / disabled
          → rule_parse(text)                  # commands.py:118
  → executor runs the tool call, or goal mode hands text to QuestPlanner

quest prose (goal mode)
  → GoalCompiler.resolve(prose, observation)  # goal_compiler.py:140
      quest graph guide lookup → structural requirements
      recipe DAG for item requirements
      → GoalResolution (verified or rejected)
```

## State shapes

- **Parsed command**: `{"text", "lang", "intent", "slots", "source", "confidence"}`
  — `source` is `"model"` or `"rule"`; this schema is the one contract shared by
  rules, dataset, shadow log, and learned model (module docstring).
- **Intents** (13): `stop, follow, travel, quest, farm, fight, inventory,
  market, chat, knowledge, state, auto, unknown` (`commands.py:20`).
- **`INTENT_SLOTS` legality mask** (`commands.py:22-33`): e.g. `travel` may
  carry `{x, y, zaap, map_id, npc, area, direction, cell}`; `farm` may carry
  `{action, mob, resource, zone, map_id, quantity}`. Slots an intent cannot
  carry are dropped before the planner sees them.
- **`ACTION_TOOL`** (`commands.py:34`): canonical tool per intent/action —
  `quest.run/advance → quest.advance`, `farm.start → farm.start`,
  `inventory.sell → inv.sell`, `market.list → hdv.list`, etc. `None` = goal mode.
- **Model contract**: a model only needs `predict(text) ->
  {"intent","slots","confidence"}` (module docstring).
- **Encoder fields**: `FIELDS`, `ENUM_FIELDS`, `TOOL_NAMES`, `ARG_KINDS`,
  `SLOTS`, `SCHEMA_VERSION` — heads predict tool, argument presence, enums,
  booleans, and token spans for names/numbers; deliberately not autoregressive
  (`encoder_policy.py:1-9`).

## Invariants

- **A model only wins when it is sure.** Confidence must be ≥ `threshold`
  (default 0.55) *and* `model_enabled()`; a broken model falls back to the rule
  baseline silently (`parse_command`, `commands.py:180-186`).
- **Grounding is fill/repair, never invention.** `read_stated` fills numeric
  fields whose digits the sentence states but no span contains
  (`farm bouftou 100x`, `geh zu 4,-19`, `met 5 laine ah 2k`); "proposing a
  number the player never said is the failure mode this artifact is explicitly
  built to avoid" (docstring, `lexical_policy.py:117-126`). `recount` only
  relocates a digit already sitting inside a span.
- **Quest acceptance ids are checked against what the dialog offers.** The
  compiler's structural verification is condition (a): requirements must exist
  in the quest graph or recipe DAG before a Goal is emitted — `resolve`
  builds `V = Requirements + Recipe DAG Closure` (step 3, `:187-195`) and the
  two-way falsifier (step 5, `:211`) rejects candidates outside `allowed_set`.
- **Safety is not learned.** Tool legality stays in `agent/schema.py:
  validate_call`; the continuous-routing mechanisms never touch it
  (`continuous_routing.py` docstring).

## Tests

```sh
# from repo root
python -m pytest dofus-network/agent/test_e2e_pipeline.py     # parse → route → execute
python -m pytest dofus-network/planning/test_live_tap.py      # GoalCompiler structural + runtime falsifier
python dofus-network/ai/encoder_parity_check.py               # encoder parity
python dofus-network/ai/bench_encoder.py                      # encoder benchmark
```

Inside the gate: `test_lexical_seam_fills_only_what_the_sentence_states`
(`regression.py`, run list at `:16694`) pins the fill-only property.

## Known gaps

- None found at this HEAD beyond what the invariants above already exclude.
  The shadow path (`dofus-network/agent/command_shadow.py`) exists for logging
  model-vs-rule divergence; it is not wired into this doc's flow because it
  observes rather than decides.