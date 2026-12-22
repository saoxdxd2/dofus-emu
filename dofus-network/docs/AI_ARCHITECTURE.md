# AI architecture

The AI stack is deliberately layered so the legal tool boundary stays deterministic
while learned components remain optional and measurable.

## 1. Prompt understanding and command contract

- `agent/prompt_engine.py` is the hybrid closed-vocabulary understanding layer:
  NFKC/accent folding, multilingual cue scoring (EN/FR/ES/DE), fuzzy typo matching,
  negation detection, entity grounding against the local knowledge bases, slot
  extraction, case restoration, compound-goal splitting and "until ..." conditions.
  An optional OpenAI-compatible backend is validated against the same closed
  intent/slot vocabulary.
- `agent/commands.py` exposes `parse_command`: a learned model may answer when it is
  confident, otherwise the rule baseline runs. `agent/self_improve.py` keeps a
  JSON phrase table and a character n-gram classifier consulted only below the
  rule-confidence threshold and never over a negated sentence.
- `planning/goal_compiler.py` compiles quest prose into planner goals and
  structurally falsifies them against the quest graph / recipe DAG.
- `ai/lexical_policy.py`, `ai/encoder_policy.py` and `ai/onnx_policy.py` are the
  learned text-to-action heads. The shipped runtime loads the small ONNX tool policy
  on CPU; heavier training artifacts stay opt-in.

## 2. Planner and agent loop

- `agent/planner.py` is the quest planner; `agent/plan_stack.py` holds bounded plan
  stacks; `planning/` contains travel budgeting, route retirement and goal
  compilation. `agent/planner_utils.py` and `agent/state_features.py` provide shared
  state views.
- `agent/autopilot.py` drives observe → choose → guard → execute → settle → verify.
  `agent/executor.py` executes calls through the directive bridge;
  `agent/schema.py::validate_call` is the only legality gate.
- `agent/gate.py` is a shadow-only repeat-streak veto; it is not the test gate.
- `agent/controller.py`, `agent/awareness.py` and `agent/hunting.py` handle recovery,
  awareness and the engagement ladder.

## 3. Self-improvement (gated, reversible)

Design rules D29/D32–D35 are implemented in `agent/self_improve.py`,
`ai/self_improve.py` and `ai/idle_trainer.py`:

- **D29** — no gradient updates online. Online experience updates a JSON phrase table
  with file-locked atomic merge and demotion after repeated failures.
- **D32** — `ai/idle_trainer.py` refuses to train while an autopilot lock exists or
  the client bridge answers; it writes candidates only.
- **D34** — offline rounds score a held-out split, pass a gate (score margin, ECE
  ceiling, non-inert candidate), then promote with backup, ledger and rollback.
- **D35** — recursive self-modification is rejected.

The desktop AI panel starts `ai/idle_trainer.py --once --max-seconds 90` after the
last loop exits. A verifier candidate is promoted only when a validation contract
from live or human labels exists.

## 4. Knowledge and grounding

- `tools/knowledge_coverage.py` checks the monster catalogue, knowledge database,
  name grounding and ambiguity against the local caches. The latest report is
  `data/knowledge/coverage_report.json`.
- `agent/knowledge_context.py` and `agent/knowledge_store.py` serve grounded game
  facts to the planner and prompt engine.

## 5. Combat stack

- `combat/encounter/env.py` is the vectorised Markov fight environment: batched
  `[B, N]` state dicts, `step`, `observe`, `action_masks`, presence-gated spell
  tables and the round cap of 60 (`Config.max_rounds`).
- `combat/battle_solver.py` is the deterministic beam-search incumbent. The learned
  ranker and value heads (`combat/live_policy.py`, `combat/duel_value.py`,
  `combat/plan_value.py`) are judged against it; the current production head is below
  the solver ceiling (win rate 0.4062<!--f:fight_head_win_rate-->, CI
  0.3787<!--f:fight_head_ci_low-->–0.4325<!--f:fight_head_ci_high-->, ceiling 0.4938<!--f:fight_ceiling_win_rate-->).
- `combat/mastery.py` tracks per-target records with Wilson tiers, idempotent event
  ids and a curriculum (`next_targets`). The last ledger read recorded 9 targets,
  4 beaten, 4 mastered and 0/215 bosses beaten.
- Training suites (`combat/test_env_mechanics.py`, `test_grid_train.py`,
  `test_mech_net.py`, etc.) are deferred to the Kaggle/GPU tier and skipped by the
  local gate unless `--training` is passed.

## 6. Verification instruments

- `agent/regression.py` — offline contract harness (~2,499<!--f:gate_checks--> checks when last
  recorded), including node page suites and mutation witnesses.
- `dofus-network/tools/gate.py` — discovered suite gate, node tier, docs integrity,
  regression and history; see `dofus-network/tools/AGENTS.md`.
- `tools/doc_facts.py` — machine-checks tagged measurements in the docs.
- `tools/ai_cleanup_audit.py` — static cleanup audit (unused imports, duplicate
  bodies, stale paths, long functions).
