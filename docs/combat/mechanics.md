# Spell mechanics vocabulary (`combat/encounter/mechanics.py`)

Turns a `SpellLevel` row into a typed feature record — `kind` / `stat` /
`when` / `where` — classified from the client's own fields, so a policy can
be told a summon, a state or a pushback exists before the fight starts.

## Key symbols

| Symbol | Location (`dofus-network/combat/encounter/mechanics.py`) |
|---|---|
| `KINDS` / `KIND_INDEX` / `NAMED_KIND` — the feature layout | `:41` / `:46` / `:62` |
| `MODELLED` — kinds whose physics `env` actually simulates | `:50` |
| `classify_effect(defn)` / `classify_state(defn)` | `:451` / `:502` |
| `MechanicVocabulary` | `:511` |
| `roll_expectation(effect)` | `:530` |
| `ELEMENT_DAMAGE` (effect 96-100 → element) | `:237` |
| `STEAL_ELEMENTS` / `STEAL_EFFECTS` (lifesteal ids 82/91-94) | `:249-251` |
| `DAMAGE_REDUCTION_EFFECTS`, `SHIELD_*_EFFECTS` (1039/1040/2849) | `:256-269` |
| `EROSION_EFFECT = 776` | `:279` |
| `INVIS_EFFECT = 150` | `:297` |
| `ERODED_ELEMENT` (1092-1096), `SPLASH_EFFECTS` (2850/2851) | `:314` / `:326` |
| `PARRY_*_EFFECTS` + `parry_trigger_mask` / `parry_columns_for_effects` | `:346-386` |
| `KILL_EFFECT_ID = 141` (kill-mask gate) | `:597` |
| `columns_from_record`, `encode_official`, `trigger_columns_for_effects`, `crit_probability` | imported by `build_dataset.py:27-30` |
| Coverage CLI | `python -m combat.encounter.mechanics [--json]` |

## Call flow

1. `build_dataset.py` imports the encoder surface above and types every
   spell row of a pack through it (official class spells via
   `columns_from_record`/`encode_official`; Touch rows via `touch_source`).
2. Emitted columns land in the pack's `spell_*` tables; `env.step` spends
   them as physics and `env.observe` emits them as input, both keyed off
   `MECH_TABLES` (`env.py:246`) — one list, so a corpus cannot half-upgrade:
   the columns the network is told about are the columns the fight
   enforces.
3. Kill masks: effect-141 rows are unioned per spell over levels from
   `spells.jsonl` (`tokens.killgate_arrays`,
   `dofus-network/combat/encounter/tokens.py:288`), priced by
   `effect_prices_kill` (`mechanics.py:1914`) and typed by
   `kill_mask_columns` (`mechanics.py:1962`) — the identical method the
   trainer's `killgate_arrays` injection uses. The client gates 141 by this
   mask (`verifySpellEffectMask`, script.js:66354-66478).

## Data shapes

- A feature record per spell level: `kind` (from `category`/`bonusType`/
  `characteristic` and, where unnamed, the effect description template —
  the vocabulary is computed over all 700 published effect definitions, not
  a hand-picked id list), `stat` (client characteristic id), `when`
  (duration, delay, triggers, stack limit, casts per turn/target/fight,
  cooldowns), `where` (range, LoS, line/diagonal, free/taken cells, and the
  raw target-mask string as an opaque categorical code).
- Pack columns the encoders write: `spell_ap/rmin/rmax/damage/heal/
  element/ally`, the five `MECH_TABLES` columns, summon trio, triggered and
  state columns, shield, erosion/eroded/splash, parry quartet, cast caps and
  cooldowns (`build_dataset.py:1605-1624` `table_keys`).

## Invariants

- **Kind order is append-only** — `KINDS` is the feature layout: "never
  renumber, append" (`mechanics.py:40` comment).
- **`where`/`when` are deliberately not interpreted here.** The mask
  alphabet (`a,A`, `h,m,i,s`, `E869,A`, ...) is the client's private
  notation with no published decode; it ships as an input the network
  learns from. Only kinds in `MODELLED` are simulated by `env`.
- **Steal ids classify as `damage`** (priced as outgoing rolls), pinned by
  `test_mechanics_vocab.py::StealClassifyTests`.
- **Kill gate is physics-only** — the kill-gate trio is deliberately not in
  `MECH_TABLES`, so `observe` never emits it and observation width is
  unchanged (`env.py:250-264` comment).
- Player-side mechanics rows stay zero in packs until an encoder for the
  class-spell prose exists — recorded rather than silently assumed, because
  an absent column and a zero column mean the same thing to the env.

## Test suites

`test_mechanics_vocab.py` (effect-vocabulary pins, incl. steal-as-damage),
`test_triggers.py`, `test_parry.py` (parry columns off `mechanics` + env
physics), `test_touch_source.py` (Touch row encoder),
`test_effect_id_hardcodes.py` (advisory gate suite — scans combat/ for
ported client constants). Env-physics consumers of these columns are pinned
in [env.md](env.md)'s suites (`test_killgate.py`, `test_erosion.py`,
`test_invisibility.py`).

## Known gaps (code-verified)

- Target-mask strings are opaque categorical codes; no decode exists in
  this repo (module docstring: inventing one is how a "summon" became a
  "hit").
- Kinds outside `MODELLED` are visible, countable and labelled
  not-yet-simulated — they reach the network but not `step`'s physics.
- `touch.kit` drops duration!=0 effects, so Touch-sourced triggered/state
  columns read zero; `columns_from_record` types no TB/TE/state at all
  (`build_dataset.py` comments).
