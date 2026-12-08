# Boss-rule contract v1 — how papycha mechanics reach the fight

Scope: the encounter env is a **team-vs-team distance model** (`dist` per actor, no grid, no
cells). A boss mechanic can only be taught if it is expressible in that abstraction. This
contract fixes the vocabulary, the table names and the per-kind semantics so the rule compiler,
the environment, the corpus generator and the trainer cannot disagree.

Data flow:

```
data/papycha/level_*_mechanics.json     (prose, user-supplied)
        +  explicit map in tools/compile_boss_rules.py
        -> data/game_graph/boss_env_rules.json      (one row per monster id)
        -> combat.encounter.boss_rules              (loader, generation side)
        -> tools/generate_encounters.py --boss-pack (boards + rule columns)
        -> env step()/observe()                      (physics + observation)
        -> train.py --report-json                    (per-rule win rates)
```

`boss_rules` is **generation-side only**. `env.py` owns the codes so the Kaggle bundle never
imports a data-loading module.

## Codes (append-only; never renumber)

`RULE_KINDS` (index = `rule_kind` column):

| idx | kind | p1 | p2 | p3 |
|---|---|---|---|---|
| 0 | none | – | – | – |
| 1 | invuln_trigger | trigger code | window rounds | trigger param |
| 2 | flat_reduction | flat damage | – | – |
| 3 | reflect | rounds | fraction | parity (0 any, else round%2) |
| 4 | heal_on_hit | cycle rounds | heal per hit | – |
| 5 | ap_spend_death | rounds | – | – |
| 6 | res_strip_push | res/100 per push | rounds | – |
| 7 | res_strip_element | res/100 per hit (negative = res gain) | rounds | 1 = only while enemy summon bodies > 0 |
| 8 | phase_damage | hp fraction | damage multiplier | – |
| 9 | bodyguard | redirected fraction | – | – |
| 10 | revive | round interval | hp fraction | – |
| 11 | heal_punish | damage as fraction of healee max hp | rounds | – |
| 12 | summon_vuln | window rounds | min bodies | – |
| 13 | mp_inversion | bodies per MP-drain hit | heal per hit | – |
| 14 | melee_death | rounds | – | – |
| 15 | damage_aura | damage | max distance | – |

`TRIGGERS` (used as `p1` when `rule_kind == 1`):

| code | trigger |
|---|---|
| 0 | none |
| 1 | heal_ally — a heal lands on the boss's opposing team |
| 2 | push_hit — a push moves the boss |
| 3 | summon_bodies — a summon lands on the opposing team |
| 4 | kill_body — an ally of the boss dies while the opposing team acts |
| 5 | ap_at_least — boss AP ≥ p3 at the start of its team's turn |
| 6 | mp_drain — an MP-negative spell lands on the boss |
| 7 | no_damage_round — the boss took 0 damage during one full opposing turn |
| 8 | multi_element — the boss was hit with ≥2 distinct elements in one opposing turn |
| 9 | element_hit — the boss is hit with element == int(p3) |
| 10 | weapon_hit — the boss is hit at distance ≤ 1 |

## Physics (exact)

- **Vulnerable window.** For kinds `invuln_trigger` and `summon_vuln`, `rule_window[b,i]` is the
  number of rounds the vulnerability lasts. While `rule_window <= 0`, damage aimed at `i` is
  zero. While `> 0`, resistances are ignored (this is what "vulnerable" means in the guides).
  The window decrements at the start of `i`'s team turn.
- **flat_reduction** applies before resistance: `dmg = max(dmg - p1, 0)`.
- **reflect**: while active, damage dealt to the actor is dealt back to the caster × `p2`.
- **heal_on_hit**: damage instead heals the actor by `p2` per landed hit, on rounds where
  `round % max(p1,1) == 0`.
- **ap_spend_death**: during the first `p1` rounds, any opposing actor that spends >0 AP in its
  turn dies at the end of that turn.
- **res_strip_push / res_strip_element** subtract `p1 * 100` percent resistance from the actor's
  res row (all elements for push, the hit's element for element) for `p2` rounds; the strip
  stacks per hit. Negative `p1` raises resistance.
- **phase_damage**: the actor's outgoing damage is multiplied by `p2` while `hp/max_hp < p1`.
- **bodyguard**: `p1` of the damage aimed at the actor is redirected to the alive enemy with the
  highest HP.
- **revive**: at the start of the actor's team turn, every `p1` rounds, the highest-HP dead enemy
  is revived at `p2 * max_hp`.
- **heal_punish**: a heal landing on an ally at distance ≤ 1 of the actor deals `p1 * max_hp` to
  the healee.
- **mp_inversion**: an MP-negative spell landing on the actor adds `p1` summon bodies (capped by
  the existing pool cap) and heals `p2`.
- **melee_death**: an opposing actor at distance ≤ 1 at the end of its own turn dies.
- **damage_aura**: at the end of the opposing team's turn, actors at distance ≤ `p2` take `p1`.

## Corpus columns

`rule_kind` int32 `[B,N]`, `rule_p1/p2/p3` float32 `[B,N]`. Absent columns = all zeros = old
fight, bit for bit. The environment must keep that parity: a corpus without the columns produces
the same trajectory as before this change.

## Observation

Per-actor block appended after the base 13 **only when the state carries `rule_kind`** (same
presence-gated style as the mech/summon blocks): one-hot over `RULE_KINDS` (16),
`rule_window/8`, `rule_progress/8`. Globals appended under the same condition: mean boss window,
boss-invuln ratio, reflect-active ratio, boss-team summon ratio. A corpus without the rule
columns keeps the exact observation width it had, so every existing checkpoint still reads its
own observation and the live path is untouched. A boss corpus is wider, so `train.py --init` must
zero-pad `enc1`/`glob` rows when the checkpoint is narrower (net2net warm start) instead of
refusing, and refuse only when the checkpoint is wider than the corpus.

## Non-goals (v1)

Grid mechanics that the distance model cannot carry: per-cell glyphs, line-of-sight, diagonals,
per-player gauges (Résonance/Phasique/Wukin), turn-parity swaps, same-turn paired placements.
Those bosses carry `supported: false` and a reason in the rule table; they still get boss boards
so their stats/kits are trained, but the condition itself is not simulated.
