# Env sequential-cast redesign + empirical opponent — specification

Status: spec (2026-12-07). Grounding: `combat/encounter/env.py` (Config,
`initial_state`, `step`, `action_masks` as of Addendum 89), M1 opponent
agreement measurement (`tools/opponent_agreement.py`, Addendum 90),
`combat/encounter/live_adapter.py` replay semantics.

## 0. Why (measured, not conjectured)

- Policy plateaus at heuristic parity in current env (shadow: 29.5–31.9%
  vs heuristic 30.7–32.3% across v2–v7). The env action per actor-turn is
  one spell repeated while AP allows (`step` cast loop); live turns mix
  spells/targets. The policy cannot express the lines that win live turns.
- Opponent gap measured (M1, n=30 enemy casts): heuristic spell agreement
  20% overall, 27.8% on damaging subset; mobs cast ally-targeted utility
  spells (7667-class) the damage-greedy heuristic never selects, and rotate
  damaging spells instead of argmax. Policies trained vs this opponent
  learn to exploit its passivity/predictability — a concrete sim-to-live gap.

## 1. Sequential-cast env semantics (flag-gated, backward compatible)

New Config flags (defaults preserve current behavior bit-exactly):

```python
sequential_casts: bool = False   # micro-step turns instead of team steps
stochastic_damage: bool = False  # sample dice instead of expected value
```

### 1.1 State additions (only meaningful when sequential_casts)

- `turn_pos`: [B] index into acting team's alive-actor order (slot order =
  initiative order, as today).
- `actor_done`: [B,N] bool — actor passed or cannot act (AP < cheapest
  spell and no move benefit); reset for incoming team at flip.
- `moved`: [B,N] bool — actor already used its move micro-step this turn.
- Existing fields unchanged: hp/ap/mp/dist/alive/acting_team/round/done.
  AP/MP persist within a turn across micro-steps; refill logic at team
  flip stays as-is (lines: `next_team_acts` refill in current `step`).

### 1.2 Micro-step action contract

Rollout unit changes from team-step to micro-step. Per micro-step the
policy emits the same factored heads (move[3], spell[S+1], target[N]) but
only the **current actor's** action is applied; others are forced pass by
mask construction in the rollout (not by env).

Micro-step kinds for current actor, in order:

1. **MOVE** (optional, once per actor-turn, before first cast):
   direction sign ∈ {toward, hold, away} applied exactly as today's walk
   (full MP budget walk + snap-to-range segment logic), MP set to 0,
   `moved=True`. A cast as the first micro-action implies move=hold.
2. **CAST** (repeatable): single spell resolution using today's cast body
   (team/range/AP legality via `action_masks` recomputed on current state,
   damage/heal applied once, AP deducted once). No internal repetition loop.
3. **PASS** (spell slot == pass): `actor_done=True` for this actor.

Turn advancement: when current actor passes OR (AP < min affordable spell
cost AND moved) → advance `turn_pos` to next alive, not-done actor of the
acting team; when none remain → flip `acting_team` (existing refill),
reset `actor_done/moved` for incoming team, `round += (acting==1)`.

Terminal conditions unchanged (team wipe or round cap), checked per
micro-step.

### 1.3 Masks

`action_masks` reused unchanged per micro-step: it already reads current
`state["ap"]`, `state["mp"]`, `state["dist"]` and computes walk-reach
intervals. Two adjustments:

- `actor` mask = only current actor (`turn_pos`) when sequential, else
  today's whole acting team.
- Move mask for an actor who already moved: only hold (index 1) legal.

### 1.4 Rollout / training loop changes

- `make_rollout`: scan length becomes
  `max_rounds * 2 * n_actors * (1 + casts_per_turn)` micro-steps (upper
  bound; `done_before` masking already in `prepare_batch` handles early
  termination). Per micro-step: compute masks → sample/argmax actions for
  current actor → `step_cast`.
- Trajectory `actor_mask` = current-actor one-hot per micro-step (loss
  already masks by it). `logp` recorded per micro-step for the applied actor.
- Minibatch PPO (`--minibatch`, Addendum 87) unchanged: flattened
  `[T*B]` slicing works identical; micro-step trajectories just have
  larger T. Memory: minibatch-bounded, dataset-size independent.
- Checkpoints: observation width unchanged (49) → warm-start from
  production/v7 checkpoints remains valid (`--init` geometry check passes).

### 1.5 Dice (stochastic_damage)

- Tables gain `spell_dmg_min`, `spell_dmg_max` (per actor/slot) from
  generator roll tiers (game-graph effects: min_roll/max_roll per dominant
  element; crit rows separate `spell_crit_min/max` optional phase 2).
- When `stochastic_damage`: per cast, damage = uniform integer in
  [min, max] (backend RNG carried in rollout scan), then power/resist
  scaling as today. Heal likewise from its roll bounds if present.
- When False: expected value exactly as today (parity adapter relies on
  this mode; replay comparisons stay deterministic-mean).

### 1.6 Adapter impact

`live_adapter.replay_segment`: runs become micro-step sequences — each
recorded cast maps 1:1 to a CAST micro-step (move inferred from cell delta
only for the actor's first action of its turn). Multi-spell turns and
multi-enemy turns replay faithfully; contamination flags simplify.
Parity batch rerun is the acceptance test: step-3/4-style divergence
should collapse to dice variance only.

## 2. Empirical opponent model (replaces heuristic_actions for training)

Spec: `combat/encounter/opponent_empirical.py`,
`empirical_actions(state, tables, cfg, rng, kits)` drop-in for
`heuristic_actions` signature (train `--opponent empirical`, eval arms).

### 2.1 Learned from harvested rings (live_fights + recorder captures)

Per monster species (hierarchically smoothed toward family pool):

- **Spell choice**: categorical over observed spells, conditioned on
  distance bucket (melee ≤2, mid 3–5, far 6+) and remaining AP bucket.
  Smoothing: P = (count_species + α·P_family) / (n_species + α), α=5.
  Family = shared pool across species (Piwi evidence: shared 7653–7675).
- **Target choice**: damaging spells → opponent with lowest current HP
  (observed: player in all damaging harvest casts); utility/ally spells
  (damage==0 in tables) → most-injured ally.
- **Movement**: toward nearest opponent until within chosen spell's rmax
  (median range of chosen spell), then hold. (Matches observed approach
  then cast pattern in harvest cell progressions.)

### 2.2 Validation (before any training use)

Leave-one-fight-out opponent agreement: kits built from 5 fights predict
the 6th. Success criterion: damaging-subset spell match ≥ 35% (vs
heuristic's 27.8%) and exact ≥ 25% (vs 16.7%) out-of-sample. If LOFO
fails, add conditioning features (ally HP, cooldowns unavailable → skip)
or accept heuristic opponent with documented gap.

### 2.3 Expected effect on the shadow gate

Training vs empirical opponent removes the exploitable passivity/rotation
predictability. Expected: shadow win rates drop for BOTH arms initially
(harder, realistic opponent), policy−heuristic gap on the *empirical*
opponent is the honest gate. Live transfer should improve even if sim
numbers look worse — the gate measures the right opponent.

## 3. Reward/gate quantification (decided before next runs)

Shadow gate becomes a vector, computed from trainer/eval logs already
emitted (`player_hp_left`, `rounds`):

- Primary: win rate (policy − heuristic ≥ 0 on heldout_real).
- Guardrails: HP-left ≥ heuristic − 0.05; rounds ≤ heuristic + 1.0.
- Live A/B (when gate passes): ≥10 fights/arm, weakest-group stratum,
  metrics win/HP-left/rounds from recorder; abort if policy arm death
  rate > baseline +20pp after ≥5 fights/arm.

## 4. Migration order

1. Env flags + micro-step `step_cast` behind `sequential_casts` (default
   off; existing checkpoints/corpora unaffected).
2. Generator: emit dice min/max columns; empirical-opponent tables unchanged.
3. Adapter: micro-step replay (per-cast mapping) + parity batch rerun
   (acceptance: step-3/4 contaminations collapse to dice variance).
4. Empirical opponent + LOFO validation (M1 harness reused).
5. Train v8: warm-start best checkpoint, sequential+dice env, empirical
   opponent, minibatch PPO. Shadow gate per §3 → live A/B.
6. Boss tier last (`--include-bosses` + mech/summon tables from
   build_dataset corpus merge).

## 5. Falsification criteria

- If sequential+dice parity replay does NOT reduce contamination-flagged
  steps, the redesign is wrong — revert to team-step semantics.
- If LOFO empirical opponent does not beat heuristic agreement, keep
  heuristic opponent and document the gap as irreducible from harvests.
- If policy still ≤ heuristic under upgraded semantics with population/
  longer training, the ceiling theory is wrong in the other direction:
  investigate observation completeness (effects/shields summons) before
  more compute.
