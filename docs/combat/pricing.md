# Damage pricing (`combat/encounter/env.py` + `build_dataset.py`)

The client's six-stage damage pipeline, reproduced in the env so pack rows
and live fights price a hit identically. Stages S1-S6 are anchored to the
beautified client bundle (`script.js` line refs below); S2/S3/S4 are
identities on env boards, so the live path is S1 → S5 → S6.

## Key symbols

| Symbol | Location (`dofus-network/combat/encounter/`) |
|---|---|
| `_dmg_powered(base, power)` — S1 | `env.py:4733` |
| `_dmg_final(powered, flat, res)` — S5 + S6 | `env.py:4738` |
| `_cap_player_resist(res, player)` — Touch 35% cap | `env.py:4721` |
| `MAX_PLAYER_RESIST = 35.0` | `env.py:4718` |
| `_price_damage(base, power, res, flat, player, mult_pct, fixed)` | `env.py:4746` |
| `_price_steal(...)` — lifesteal heal-back | `env.py:4769` |
| `_elem_priced(dmg_vec, power_vec, res_vec, flat_vec, ...)` — `[B,5]` twin | `env.py:4779` |
| Stage-order documentation (client anchors) | `test_damageorder.py:1-30` docstring |
| Builder-side crit EV | `build_dataset.py` `crit_probability` (imported from `mechanics.py`) |

## The stage table

From the client (`_computeDamage`, L87044-65; helper `d`, L86719-29), as
documented in `test_damageorder.py`:

```
S1  o = floor(base * (100 + stat%) / 100) + flatBonus        (L86723)
S2  a = (o + spellModif) * efficiency% / 100                 (L86724)
S3  r = trunc(a) * (1 + combo%)  -- trunc BEFORE combo       (L86725)
S4  s = r * (1 + dealtMult%)                                 (L86726)
S5  Q = max(0, s - flatReduction) * (100 - resist%) / 100
          * (100 - receivedMult%) / 100, unsigned            (L87160)
S6  Q.truncate()                                             (L87163)
```

What the env carries and what it collapses:

- **S1** — `floor(base * (100 + power%)/100)`. Power is the owner's stat;
  per-element boards fold power per element (`_elem_priced`).
- **S2/S3/S4** — identities on env boards: no efficiency, combo, dealt or
  received columns exist. Exceptions:
  - `mult_pct` ([B] percent factor, 100 = identity) applies at S4 — the
    dealt multiplier, pre-flat-reduction and pre-resist (`_price_damage`).
  - `fixed` (regime flat damage) is added after the S1 floor and the dealt
    multiplier, before flat reduction/resist — the `_rule_cast` order.
  - Lifesteal enters at S2 as `efficiencyPercent = 50` (L86825-27), so the
    halved amount is truncated at S3 *before* S5: `_price_steal` does
    `floor(powered * 0.5)` then `_dmg_final`.
- **S5** — flat reduction (the target's element `flat_reduction` spec
  state, `[B,N,5]`, default absent = 0) is subtracted BEFORE the resist %,
  floored at 0; then `(100 - res)/100`. Player actors get the Touch cap
  first: `_cap_player_resist` clamps team-0 resist to `MAX_PLAYER_RESIST`
  (35; `l = max(35, 100 - res)` — the PC script's 50 at L87093 is
  superseded by the live Touch rule). Monsters are uncapped.
- **S6** — the single final truncation (`_dmg_final`'s floor; values are
  >= 0 on this path, so floor is the client's truncate).

Every damage site in `step` routes through these helpers — spell hits,
zone traps, grid collision damage, reflect ticks (the "twin" comments at
`env.py:2526-2531`, `:2596-2600`, `:3009-3010` mark each re-derivation of
the same S1/cap/S6 order).

## Call flow

1. `build_dataset.py` writes raw dice + `spell_damage`/`spell_heal` EV
   columns; crit lives in the builder's EV base (`crit_probability`), so
   the env's S1 base already includes it.
2. `env.step` prices each cast's hits through `_price_damage` /
   `_elem_priced` (per-element vectors, env element order) /
   `_price_steal` (lifesteal), applying the victim's flat reduction and
   resist.
3. Erosion (effect 776) permanently lowers the victim's effective max HP by
   `clamp((10 + bonus776)/100, 0, 0.50)` of each hit's HP-bound loss; the
   touch rule prices that loss against BASE (equipment) resist only,
   ignoring spell-granted `resist_mod` buffs and shield absorption
   (`env.py` Config comment, `erosion` flag default True).
4. `observe` emits hp ratios against the erosion-effective ceiling; the
   bonus itself stays physics-only.

## Invariants

- **One truncation per hit, at the end** — the S6 trunc in `_dmg_final` is
  the only final truncation; `mult_pct` and `fixed` add no truncation of
  their own.
- **Legacy bit-identity** — `mult_pct=None`/`fixed=None` (every legacy
  board) leaves the staged expression verbatim; a mono-element
  `_elem_priced` vector takes exactly the scalar line's arithmetic.
- **Resist cap is player-only** — team 0 (slots < allies) is capped at 35%;
  team 1 passes through.
- **2800-family multipliers** — dealt/received damage multipliers
  (effects 2800-2815/3031-3037/1171-1172) accumulate per channel
  (Melee/Distance at `dist<=1`, Weapon vs Spells, +Indirect); dealt applies
  pre-resist (S4), received post-resist (S5). Pinned in
  `test_multipliers.py`.

## Test suites

`test_damageorder.py` (stage order + source-anchored buff ticks),
`test_multipliers.py` (2800-family dealt/received),
`test_bestelemheal.py` (builder repricing + `BD_BASE_LEGACY_SHA256`
pack-hash baseline), `test_foldfix.py` (regime fixed damage),
`test_env_math.py` (pricing arithmetic on fixtures).

## Known gaps (code-verified)

- No efficiency/combo/dealt/received columns exist on env boards, so S2-S4
  are identities except lifesteal (S2 50% + S3 trunc) and the explicit
  `mult_pct`/`fixed` injection points (`_price_damage` docstring).
- Player-spell mechanics that would reprice damage (e.g. player-side
  buff/debuff columns) are not emitted by the pack generator — see
  [env.md](env.md) Known gaps.
