"""A batched, JAX-traceable encounter environment.

State is a dict of arrays with a leading batch dimension. Tables (spells) are
also batched: a sample can be a level-30 Iop with a fire spell in slot 0 and a
level-44 Eniripsa with a heal there, and the same environment code serves both.
Nothing branches on Python values inside the step; every conditional is a
``jnp.where`` so the whole rollout compiles to one device program.

Turn structure
--------------
One player side (``allies`` actors, matching the live solo character) and one
monster side (up to ``enemies`` actors). A turn is one whole team acting.
Actors act in slot order; an actor killed earlier in the same turn does not
act. A cast is legal only when AP, target team, target life and range all hold.
An actor repeats its chosen spell and target while AP remains, up to
``casts_per_turn``; that is the AP economy the live client has, and modelling
it as one cast per turn made the player's 10-12 AP mostly wasted. Movement is a
pairwise distance change (`dist` is [B, N, N], ``dist[i, j]`` the Manhattan
distance from actor i to actor j): each actor pays MP once to close or open
the gap to its chosen target, then casts. A legacy scalar [B, N] spec is
broadcast row-wise (row i constant, diagonal carrying the scalar) and flagged
``dist_scalar_legacy``: those boards reproduce the pre-pairwise fight bit for
bit, ally-range bypass included. Vector boards are symmetric with a zero
diagonal and enforce range per target pair for every team. There is still no
bearing: a walk shifts every pair involving the mover by the one signed delta
it lands on against its target (against its nearest living enemy when passing),
clamped per pair to [1, max_dist] off the diagonal, and a push/pull shifts
only the caster-victim pair. Pairwise distances are therefore exact at spawn
and under push/pull, and a documented hybrid under movement.

The reward is the only thing outside this module: +1 for the acting team's win,
-1 for its loss, 0 for a draw. The value head therefore learns P(win | state,
acting team), which is exactly ``fight.estimate``'s missing number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# `jax` and `jnp` come from the backend shim, not from the packages: the interpreter that ships
# (3.11.9) has no jax, and `initial_state` / `observe` / `action_masks` -- the three functions the
# live policy calls -- are dense array math that numpy does exactly. Importing jax here directly is
# what kept the whole trained path unloadable on an installed copy, through `model.py` and
# `live_policy.py`, which is the one thing combat/encounter/backend.py exists to prevent. The
# annotations below still say `jax.Array`; with `from __future__ import annotations` they are never
# evaluated, so they cost nothing and keep the shapes readable on the training box.
from combat.encounter.backend import XP as jnp, at, jax, log_softmax, random as jrandom
from combat.encounter import grid_arenas as _grid_arenas

# Physics-only spell columns for grid geometry (cast alignment / LoS). Like
# STATE_TABLES they are enforced by `step` but never emitted by `observe`, so
# the observation width is unchanged this wave; absent columns gather False
# and a board without them plays bit-for-bit as before. Only consulted in
# grid mode (spec carries `cell` + a loadable `arena_id`).
GRID_ALIGN_TABLES = ("spell_cast_in_line", "spell_cast_in_diagonal",
                     "spell_test_los")

_GRID_MAX_STEPS = 16        # MP unroll cap for grid descent ONLY (mp_max <= 12 shipped):
                            # the AP/MP refill itself (max(ap/mp_max + mod, 0) at the
                            # turn boundary) is uncapped and may exceed sheet MP; a
                            # grid walk's BFS budget is clipped here, so refill MP
                            # above 16 is held in state but unrolled only 16 cells.
_GRID_MAX_PUSH = 24         # slide unroll cap for grid push/pull
# Flat slide-collision damage: user-declared default 50 (neutral element,
# resist/shielded like a normal hit, no caster-power scaling -- the wall does
# the hitting). LEGACY FALLBACK ONLY (w49-fidelity1): boards whose spec
# carries no actor `level` keep this base bit for bit. Boards carrying
# `level` pay the client formula in `_collision_pay` (script.js:86688:
# trunc(max(0, (caster.level/2 + pushBonus - pushReduction + 32) * force
# / 2^(2+chainIndex))), no element resist, shield bypassed -- the shield
# split of PUSH damage is server-side unverified (REPORT.md s3), so the
# formula damage books to HP in full like the client's pre-shield preview
# amount, and erodes by that full amount.
_GRID_COLLISION_DAMAGE = 50.0
_POINTS_XP = jnp.asarray(_grid_arenas.POINTS)                    # [560, 2]
_POINT_LOOKUP_XP = jnp.asarray(_grid_arenas.POINT_LOOKUP)        # [W, H]
_POINT_MIN_XY = _grid_arenas.POINT_MIN

# Dest-cell raw-index semantics (S5 STEP-0 decision, option (b)
# relative-offset decode): the 560 dest logits are NOT absolute cell
# ids. `observe` legacy carries no cell/coordinate/arena feature
# (actor head `observe` below: same/alive/hp/ap/mp ratios, the
# nearest-enemy distance scalar, initiative, power/resist; spell
# feats; side-mean globals), so an absolute-id head is provably
# blind -- two boards
# with identical obs but actors translated on different arenas share
# one distribution over ids meaning different cells (w49-nnmore
# SPEC SS2.1). Raw index k instead denotes the point-space
# displacement `_DEST_OFFSETS_XP[k] = POINTS[k] - POINTS[272]` from the
# ACTING actor's cell (272 is the lattice point (16,16), the centre of
# the 33x34 point bbox): the same logit always means the same (dx, dy),
# wherever the actor stands. Coverage measured on the full lattice:
# every actor can name 140-560 dest cells (median 306) and every cell
# within Manhattan 3 of the actor is representable; far-corner cells
# outside the displacement set are mask-excluded, never mis-decoded.
# Trajectories and `factor_logp` store the raw index (the logit axis);
# mask/`step`/heuristic decode it at the env boundary. The obs-block
# alternative (option (c), own-cell xy features) is the deferred S6
# follow-up: it needs layout-width machinery in plan_value/live_policy
# outside this slice. `_DEST_RAW_LUT` inverts displacement -> raw.
_DEST_CENTER_CELL = 272
_DEST_OFFSETS_XP = _POINTS_XP - _POINTS_XP[_DEST_CENTER_CELL]    # [560, 2]
_off_list = [(int(x) - int(_grid_arenas.POINTS[_DEST_CENTER_CELL][0]),
              int(y) - int(_grid_arenas.POINTS[_DEST_CENTER_CELL][1]))
             for x, y in _grid_arenas.POINTS.tolist()]
_DEST_DX_MIN = min(o[0] for o in _off_list)
_DEST_DY_MIN = min(o[1] for o in _off_list)
_DEST_OFF_W = max(o[0] for o in _off_list) - _DEST_DX_MIN + 1
_DEST_OFF_H = max(o[1] for o in _off_list) - _DEST_DY_MIN + 1
_lut_list = [[-1] * _DEST_OFF_H for _ in range(_DEST_OFF_W)]
for _k, (_dx, _dy) in enumerate(_off_list):
    _lut_list[_dx - _DEST_DX_MIN][_dy - _DEST_DY_MIN] = _k
_DEST_RAW_LUT_XP = jnp.asarray(_lut_list, dtype=jnp.int32)       # [W', H']
del _off_list, _lut_list, _k, _dx, _dy
_DEST_SAMPLE_FOLD = 7919   # fold_in salt for dest draws (legacy stream untouched)


def _dest_abs_table(cell):
    """Absolute cell per raw dest index for actor cell(s) `cell` [...].

    Returns int32 [..., 560]: actor point + displacement(raw), looked
    up on the lattice; -1 where the target point is off-lattice or the
    actor cell is invalid (< 0)."""
    cell_b = jnp.asarray(cell).astype(jnp.int32)
    clip = jnp.clip(cell_b, 0, 559)
    px = _POINTS_XP[clip, 0]
    py = _POINTS_XP[clip, 1]
    tx = px[..., None] + _DEST_OFFSETS_XP[:, 0]
    ty = py[..., None] + _DEST_OFFSETS_XP[:, 1]
    ix, iy = tx - _POINT_MIN_XY[0], ty - _POINT_MIN_XY[1]
    inb = ((ix >= 0) & (ix < _grid_arenas.POINT_W)
           & (iy >= 0) & (iy < _grid_arenas.POINT_H)
           & (cell_b[..., None] >= 0))
    look_flat = _POINT_LOOKUP_XP.reshape(-1)
    dest = jnp.take(look_flat, jnp.clip(ix * _grid_arenas.POINT_H + iy,
                                        0, look_flat.shape[0] - 1))
    return jnp.where(inb, dest, -1).astype(jnp.int32)


def _dest_abs_from_raw(cell_i, raw):
    """[B] actor cells + [B] raw dest indices -> absolute cells [B]
    (-1 for an out-of-range raw index)."""
    raw_i = jnp.asarray(raw).astype(jnp.int32)
    tab = _dest_abs_table(cell_i)
    got = jnp.take_along_axis(tab, jnp.clip(raw_i, 0, 559)[:, None],
                              axis=1)[:, 0]
    return jnp.where((raw_i >= 0) & (raw_i < 560), got, -1).astype(jnp.int32)


def _dest_raw_from_abs(actor_cell, abs_cell):
    """Broadcastable actor/abs cells -> raw dest index naming the
    displacement actor->abs, or -1 when that displacement is not in
    the 560-offset set (or either cell is invalid)."""
    a = jnp.asarray(actor_cell).astype(jnp.int32)
    b = jnp.asarray(abs_cell).astype(jnp.int32)
    ca, cb = jnp.clip(a, 0, 559), jnp.clip(b, 0, 559)
    dx = _POINTS_XP[cb, 0] - _POINTS_XP[ca, 0]
    dy = _POINTS_XP[cb, 1] - _POINTS_XP[ca, 1]
    ix, iy = dx - _DEST_DX_MIN, dy - _DEST_DY_MIN
    inb = ((ix >= 0) & (ix < _DEST_OFF_W) & (iy >= 0) & (iy < _DEST_OFF_H)
           & (a >= 0) & (b >= 0))
    look_flat = _DEST_RAW_LUT_XP.reshape(-1)
    raw = jnp.take(look_flat, jnp.clip(ix * _DEST_OFF_H + iy,
                                       0, look_flat.shape[0] - 1))
    return jnp.where(inb, raw, -1).astype(jnp.int32)


@dataclass(frozen=True)
class Config:
    allies: int = 1
    enemies: int = 4
    spells: int = 4
    # Round cap (w49-cap60): 60 everywhere -- train.py's --max-rounds
    # parser default and both entry argv sites in
    # tools/build_encounter_training.py pin the same value, so a
    # rendered kernel cannot drift back to 24/16. Beyond 60 rounds a
    # fight is hanging/stalling: erosion + damage must conclude.
    max_rounds: int = 60
    max_dist: int = 12
    casts_per_turn: int = 4
    moves: int = 3
    sequential_casts: bool = False
    stochastic_damage: bool = False
    # Dest-cell decode (S5): when True, `action_masks` carries a
    # `"dest"` mask, `step` consumes actions["dest"] (raw relative
    # offsets, see `_DEST_CENTER_CELL`) for grid move landings,
    # teleport-kind1/throw landings and zone centers, and samplers
    # emit it. Default False keeps every legacy dict and draw
    # bit-identical; a dest action handed in under this flag off is
    # ignored by `step`.
    dest_cell: bool = False
    # Faithful per-hit erosion (w49-erosionimpl; scout REPORT.md §1):
    # every hit's HP-bound loss permanently lowers the victim's effective
    # max HP by clamp((10 + bonus776)/100, 0, 0.50) of that loss, for the
    # fight. Touch rule (w49-erosiontouch): cast-site bookings price that
    # loss against BASE (equipment) resist only (`res` state), ignoring
    # spell-granted `resist_mod` buffs and shield absorption.
    # Default True: the real game always erodes and no shipped pack
    # carries a marker that could gate it (builders emit no 776 table), so
    # legacy boards get base erosion too. `erosion=False` reproduces the
    # pre-erosion fight bit for bit (no erosion state is created).
    erosion: bool = True
    # Contrat/Contractueur (Sram spell 8731, Touch-specific; see the
    # CONTRAT_* block below). Default True like erosion, but the state
    # arrays only exist on boards carrying a `spell_ids` table (or a
    # hand-carried contrat state): `contrat=False` reproduces the
    # pre-Contrat fight bit for bit, creating no arrays at all.
    contrat: bool = True
    # Living Aura marks (Bellaphone breed 21; see the AURA_* block
    # below). Default True like contrat, but the state arrays only
    # exist on grid boards carrying the planned `spell_aura_*` tables
    # (or a hand-carried aura state): no shipped pack emits those
    # tables yet (mechanics carries the deferred row-only `aura=1.0`
    # flag), so `aura=False` and every shipped/legacy board create no
    # arrays and play bit for bit as before.
    aura: bool = True
    # Forced-pass absorption (w50-forcedpass; sequential only): when
    # True, `step` applies the caller's micro-step then internally
    # applies synthetic hold+pass micro-steps while the next actor's
    # `action_masks` spell mask is pass-only, returning at the next
    # real decision, a terminal, the one-flip cap, or the per-call
    # micro bound (see `_step_sequential_absorb_forced_pass`). Default
    # False: the sequential body runs exactly one micro-step per call,
    # bit-identical to before. Flag-on redefines the absorbed actors'
    # move head away (synthetic hold+pass, never sampled).
    absorb_forced_pass: bool = False

    @property
    def n_actors(self) -> int:
        return self.allies + self.enemies

    @property
    def n_spells(self) -> int:
        # The last index is "pass"; it always exists and always costs nothing.
        return self.spells + 1

    @property
    def n_moves(self) -> int:
        return getattr(self, "moves", 3)


# The five columns that say what a cast does beyond its damage line. `step` applies them as physics
# and `observe` emits them as input, keyed off this one list, so a corpus cannot half-upgrade: the
# columns the network is told about are the columns the fight enforces.
MECH_TABLES = ("spell_kill", "spell_push", "spell_ap_delta", "spell_mp_delta",
               "spell_duration")

# Kill-mask gate columns (w49-killgate): the decoded `target_mask` of a
# spell's priced 141 rows -- `spell_kill_creatures` [B, N, S, 8] the
# `F<creatureId>` union (0-padded), `spell_kill_enemy` the A/M category
# permit, `spell_kill_summoner` the `P` relation token. Physics-only like
# the shield/state tables: deliberately NOT part of `MECH_TABLES`, so
# `observe` never emits them and the observation width is unchanged.
# Presence-gated in `step` (all three or the legacy unconditional kill):
# a corpus predating them plays bit-for-bit as before. The client gates
# 141 by this mask (`verifySpellEffectMask`, script.js:66354-66478) --
# category token first (:66382-88), then `F` creature id (:66435-36) and
# `P` summoner relation (:66448-49); the pre-gate env read none of it, so
# summon-replace kills (`a,F3287` Harpooners: kill your OWN previous
# summon of that creature) zeroed any legal non-ally target, boss
# included (killsus REPORT.md). Spells tables never carried the mask
# string (only spell_ally, spell-level) and `action_masks` legality
# never decoded F/P tokens, so the gate lives at the kill site below.
KILL_GATE_TABLES = ("spell_kill_creatures", "spell_kill_enemy",
                    "spell_kill_summoner")

# The three columns that say what a summon puts on the board: how many bodies, the HP of each, and
# the strongest line of each body's own kit. They are physics *and* input off the same list, exactly
# like `MECH_TABLES`: a corpus that predates them gets the old fight, bit for bit.
SUMMON_TABLES = ("spell_summon_bodies", "spell_summon_hp", "spell_summon_damage")

# State identity carriage (effect 950 adds state `spell_state_add` for
# `spell_state_duration` of the victim's own turn-starts; effect 951 removes
# `spell_state_remove`). Physics-only like the TB/TE tables: deliberately NOT
# part of `MECH_TABLES`, so `observe` never emits them and the observation
# width is unchanged. No shipped evidence carries class_SpellStates flag
# semantics (preventsFight / preventsSpellCast / critical), so none is
# modelled -- this is id carriage + remove-by-id bookkeeping only. One scalar
# slot per actor (`state_id`/`state_rounds`): shipped data allows many
# simultaneous states, so a new add overwrites the stored one, dot-style.
STATE_TABLES = ("spell_state_add", "spell_state_remove", "spell_state_duration")

# Shield points a cast grants its recipient (mechanics.SHIELD_EFFECTS:
# 1040 flat, 1039 % of caster max HP, 2849 % of caster level -- amounts
# already resolved at row-build). Physics-only like the TB/TE/state tables:
# NOT in MECH_TABLES, so `observe` never emits them and the width is
# unchanged. Presence-gated: no `spell_shield` table, no `shield` state, and
# the fight plays bit-for-bit as before. The client's shieldPoints stat
# ADDS on grant (script.js:61382 `o[stat] = max(o + e, 0)`, server-set
# absolute thereafter at :62065) and absorbs damage before HP until
# depleted. Expiry (w52-healshield, superseding the w49-fidelity1
# single timer): when a duration source is carried
# (`spell_buff_duration`, else `spell_duration`), every grant is also
# recorded in padded per-fighter grant slots (`shield_grants` /
# `shield_grant_rounds` / `shield_grant_src`, [B, N, G]) and ticks at
# the SOURCE's turn start (client: buffs decrement at the source's
# turn start, script.js:60086 + :60753-64 SOURCE mode, holder only as
# the dead/missing-source fallback there; the `_pool_boundary` /
# `_pool_boundary_seq` anchors the buff pools already use). Expiry
# subtracts the expired grant's OWN original delta from the pool,
# clamped >= 0 (client `disable()` -> `decrementStats(getDelta())`
# script.js:61361-64 + :61439-40, `Math.max(o+e, 0)` :61383-85), so a
# later grant from another source survives an earlier grant's expiry;
# absorption does not amortise grant deltas (the client subtracts the
# original `diceNum` delta, :61343). The scalar `shield_rounds` timer
# is still armed/ticked beside the grants as a legacy mirror (holder
# acted boundary, max-refresh, -1 permanent) for resumed-state
# compatibility -- when grant state is carried it no longer drives
# expiry, and a resumed pre-grant state (rounds carried, no grant
# slots) keeps the old whole-pool tick bit for bit. Cap: G is bounded
# by a table scan at build -- G = the `spell_shield` table's spell-slot
# count S -- so at most S tracked grants per fighter; overflow evicts
# the earliest-expiring finite grant (its delta is then never
# subtracted). Splash/aura shield inflows add to the scalar pool with
# no grant record (no duration source exists for them here), so they
# never expire on their own and a grant expiry may eat into them via
# the >= 0 clamp. A grant whose resolved duration records 0
# (unrecorded) pins permanent (-1), and boards with no duration source
# get no `shield_rounds`/grant state at all: both keep the pre-expiry
# never-expire behaviour bit for bit.
SHIELD_TABLES = ("spell_shield",)
SHIELD_GRANT_STATE_KEYS = ("shield_grants", "shield_grant_rounds",
                           "shield_grant_src")
# Effect 776 (ACTION_CHARACTER_BOOST_PERMANENT_DAMAGE_PERCENT): a spell
# carrying `spell_erosion_pct` (percent points, e.g. 15.0) arms that bonus
# on its target for `spell_erosion_duration` of the target's own turns
# (falling back to `spell_duration` when no duration table is carried).
# Physics-only like SHIELD_TABLES: NOT in MECH_TABLES, `observe` never
# emits them and the width is unchanged. No shipped builder emits these
# yet (write-set); absent tables mean bonus 0 and base 10% erosion only.
# The bonus state itself (`erosion_bonus`/`erosion_rounds`) exists on
# every erosion board so a hand-built state can carry a bonus directly.
EROSION_TABLES = ("spell_erosion_pct", "spell_erosion_duration")
# Eroded-HP damage (1092-1096; mechanics.ERODED_ELEMENT): a landed
# hostile cast pays `spell_eroded_pct` percent of the target's
# ALREADY-eroded HP (`erosion_total` after this cast's own hit has
# been booked -- the client accumulates the same post-hit pool in
# script.js:87163, `lifeLost*(10+bonus)/100 + erosionLifePoints +
# spellErosionLifePoints`) as `spell_eroded_elem` damage through
# resistance with NO caster-power scaling (the client's
# `n(K, erosionPercent, resist, share)` takes the resist percent),
# pool- then shield-absorbed like a direct hit and itself eroding
# at the pre-shield booking point. Physics-only like erosion: NOT
# in MECH_TABLES, `observe` never emits them and the width is
# unchanged. Presence-gated on `spell_eroded_pct` AND the erosion
# state existing (`cfg.erosion`): no table, no payment, and the
# fight plays bit-for-bit as before. Best-element 1204 is not
# carried (no caster-stat channel at row-build).
ERODED_TABLES = ("spell_eroded_pct", "spell_eroded_elem")
# Shield Splash (2850/2851; mechanics.SPLASH_EFFECTS): a landed hostile
# cast grants its caster shield points equal to `spell_splash_pct`
# percent of the fighter-bound damage that cast inflicts (HP loss +
# shield spent on the target, post-resist; pool-absorbed damage does
# not count, mirroring the steal heal-back's fighter-only booking),
# paid once per landed cast beside the steal heal-back, after the
# damage branch merges. No cap (the client's shieldPoints stat adds
# uncapped, script.js:61382). Physics-only like shield: NOT in
# MECH_TABLES, `observe` never emits it. Presence-gated on
# `spell_splash_pct` AND a shield pool existing (`spell_shield`
# carried, as every mech-gated builder emits beside it): no table,
# no splash state, bit-for-bit as before.
SPLASH_TABLES = ("spell_splash_pct",)
# AP/MP parry pools (effects 160-163; mechanics.PARRY_EFFECTS): a cast
# carrying `spell_parry_ap`/`spell_parry_mp` (signed dodgePA/dodgePM
# deltas, char27/28) arms a per-target pool -- `parry_ap`/`parry_mp`
# summed deltas, `parry_rounds` holder turns (-1 permanent;
# `spell_parry_duration`, falling back to `spell_duration`), and
# `parry_trigger_mask`, the element bitmask (env order) priced from
# the row's own client `triggers` readiness field (mechanics.
# parry_trigger_mask: bare `D` = all elements, `DN|DE|DF|DA` on
# spell 2965 = every element but Water, `I` instant = mask 0).
# Physics-only like SHIELD_TABLES: NOT in MECH_TABLES, `observe`
# never emits them and the width is unchanged. Presence-gated: no
# parry table (and no parry state carried in), no pool arrays, and
# the fight plays bit-for-bit as before -- a legacy pack whose 2965
# row still prices `spell_ap_delta=-10` keeps that (mispriced) drain.
#
# TRIGGER SEMANTICS (the reactive half, instant-cast sites only):
# when a parry holder is hit by a landed hostile instant cast whose
# post-resist scalar damage is positive and whose dominant element
# bit is set in the holder's mask, the ATTACKER takes the pool's
# signed AP/MP deltas through the existing ap_mod/mp_mod machinery
# (additive pool, immediate current-AP clamp, shared mod_rounds
# refreshed to the pool's armed (original row) duration -- see
# `_parry_on_hit`). Shipped triggered rows are all debuffs
# (162/163), so the signed rule punishes; a hypothetical triggered
# boost row would grant instead -- one rule, no sign special-case.
# Fires once per cast repetition (the env's one scalar hit per cast;
# a multi-element spell still fires once, on its dominant element),
# evaluated BEFORE this cast's own parry arm (the erosion arm-after-
# own-hit precedent, so a damage+parry cast cannot self-trigger).
# Trap/glyph/zone payloads, TB/TE ticks, summon-pool strikes,
# collision damage and boss-rule reflect do NOT fire it: the client
# readiness field is a spell-damage trigger, and shipped triggered
# parry rows are instant-cast rows (2965, 1064). The pool ticks and
# expires on the holder's acted boundary like the buff pools; death
# clears it.
#
# INSTANT (`I`) ROWS (w52-healshield): mechanics prices `I` to mask 0
# (the overwhelmingly common 160/161 case -- audit52/apmp #2), and the
# client treats those rows as ordinary buffs onto the ONE global
# dodgePA/dodgePM characteristic (script.js:49410 stat map,
# :61383-85 clamped additions, :61439-40 per-buff expiry). They now
# fold into standing carriage beside the triggered pool: an armed
# mask-0 row adds its signed deltas to `parry_stand_ap` /
# `parry_stand_mp` with one `parry_stand_rounds` timer (buff-pool
# max-refresh semantics, holder-acted tick and death clear exactly
# like the triggered pool) and never touches the triggered pool or
# its mask -- an instant arm after a triggered arm no longer
# overwrites the readiness mask to 0 and disarms it (the old
# single-slot overwrite). Env cannot distinguish `I` from the other
# mask-0 readiness tokens (`m`, empty -- mechanics.py:358-383), so
# every mask-0 parry row takes the standing route. Base/global parry
# is folded at `initial_state` where the spec carries it:
# `parry_base_ap` = `pa_dodge` + floor((wisdom + wisdom*level/100)/10)
# (and the `pm_dodge` twin), the client grade-display fold
# (script.js:48391; wisdom/level default 0 where the spec omits them).
# The effective standing stat is base + stand.
#
# CONSUMPTION STAYS AS-IS (w52-healshield): neither the standing
# carriage nor the base fold is consumed anywhere -- `ap_delta` /
# `mp_delta` still apply in full on a landed cast (the 308/309
# dodge-point-loss roll formula is NEEDS-LIVE, SERVERCHECKLIST #3;
# the client carries no roll -- audit52/apmp #1 -- so no roll is
# invented here). Carried-only, exactly like the spec `ap_parry` /
# `ap_reduction` keys before it.
PARRY_TABLES = ("spell_parry_ap", "spell_parry_mp", "spell_parry_duration",
                "spell_parry_trigger_mask")
PARRY_STATE_KEYS = ("parry_ap", "parry_mp", "parry_rounds",
                    "parry_duration", "parry_trigger_mask",
                    "parry_stand_ap", "parry_stand_mp",
                    "parry_stand_rounds")
# Invisibility (effect 150, w49-invisimpl per invisspec REPORT.md §1.5):
# a dedicated rounds pool beside the erosion scalar pool, NOT the
# effect-950 `state_id` slot (single/id-overwriting, holder-ticked) and
# not a buff pool (invisibility is a boolean gate, not a stat delta).
# `invis_rounds` > 0 counts the holder's own acted boundaries (the
# `_pool_tick` anchor every shipped pool uses; the client's buff tick
# is source-anchored -- U-I6 divergence accepted for v1 consistency),
# -1 is permanent and never decrements, 0 is visible. `invis_level`
# records the client state (1 INVISIBLE, 2 DETECTED, 3/0 visible) for
# future detection rules: v1 arms level 1 only and every gate reads
# `rounds != 0`, because the client gates treat DETECTED(2) exactly
# like INVISIBLE(1) (isInvisibleInFight, script.js L151897-99).
# Server-only sub-rules taken as v1 decisions (invisspec §3, no client
# evidence either way): U-I1/U-I7 attacking or casting never reveals
# (no reveal-on-cast/attack in v1); U-I2 DETECTED is never emitted (no
# detection roll exists to model); U-I3 zones/glyphs/traps stay purely
# cell-based; U-I5 the invisible actor's own walk is unrestricted.
# Physics-only like SHIELD_TABLES: NOT in MECH_TABLES, `observe` never
# emits the pool (policy-blind v1, invisspec §1.5). Presence-gated:
# the pool exists iff a `spell_invis_duration` table is carried (or a
# hand-built state already carries it, or a `spell_state_add` table
# carries an effect-150 row -- the state_add route the arm site also
# accepts, since mechanics does not emit this column yet); no pool,
# no gates, legacy boards play bit for bit. 1075 duration-cut and
# 951 remove-by-id do not touch this pool in v1 (erosion precedent).
INVIS_TABLES = ("spell_invis_duration",)
# Contrat (Touch Sram spell 8731, 2 AP; traced in spells.jsonl all six
# ranks + sub-spells 8729/8733/8735/8763 + class_SpellStates 887/891 +
# class_Effects + client script.js damage calc):
# * 8731 applies state 887 (Contract) to the target and 891 (Contract
#   Killer) to the caster (950 rows, duration -1 permanent in 8729r1);
#   8763r1 (executed from 8729r1) carries effect 2814 dice_num=5,
#   duration -1: "-5% Spell Resistance" on every rank. Client name:
#   ACTION_CHARACTER_DEBOOST_RECEIVED_DAMAGE_PERCENT_MULTIPLIER_SPELLS
#   (script.js:49351) -- the target's receivedDamageMultiplierSpells
#   stat drops by 5, and _computeDamage (script.js:87072,87151) pays
#   spell (non-weapon) damage at *(100 - res)/100 then *(S/100) with
#   S = 100 - receivedMultiplier, i.e. a post-resist x1.05 on spell
#   damage vs the Contract target. That x1.05 IS the sourced core
#   amplification; no further caster/ally % exists in the sub-spell
#   chain (the encyclopedia displays none -- the per-spell amplified
#   dice lines on Sournoiserie/Mortel/Attaque Mortelle/Perfidie are
#   builder-priced rows gated on states 887/891, a separate wave).
# * Kill of the Contract target by the caster or an ally executes
#   8735 (Fulfilled Contract): effect 111 dice_num=2 duration=2 on the
#   caster -- "+2 AP" temporary for 2 turns, granted here through the
#   ap_mod/mod_rounds pool (fidelity1's immediate-AP semantics are not
#   in this base; the refill at the caster's next turns carries it).
# * Recast on the same target, or cast on a new target while holding
#   one, executes 8733 (Unfulfilled Contract): effect 1048 dice_num=20
#   duration=2 on the caster (ACTION_CHARACTER_LIFE_POINTS_MALUS_
#   PERCENT, script.js:49274) -- temporary HP loss of 20% of max HP
#   for 2 caster turns (current HP -= floor(20% of base max), floored
#   at 1 for a living caster, restored on the expiry tick; a stat
#   malus in the client, never damage), plus effect 1035's +2 recast
#   turns on spell 8731 (builder/cooldown-table territory, not here).
# State (physics-only like erosion/shield: NOT in MECH_TABLES, observe
# width unchanged): per target slot `contrat_source` (caster slot, -1
# none) + `contrat_rounds` (-1 permanent as shipped; a positive value
# ticks on the holder's acted boundary -- holder-acted anchoring, the
# erosion-bonus precedent, since no source-anchored duration wave is
# in this base), per caster slot `contractueur_target` (held target
# slot, -1 none; one Contract per caster), and the recast penalty's
# `contrat_hp_cut` amount + `contrat_hp_rounds` on the caster. The
# x1.05 gates to spell-cast damage (instant casts and trap/glyph
# zone payloads, whose owner is the caster) from the source's team;
# env carries no weapon flag on spell rows, so weapon-vs-spell
# exclusion stays builder follow-up (no table to gate on here).
CONTRAT_SPELL_ID = 8731.0
CONTRAT_SPELL_RESIST_PCT = 5.0
CONTRAT_KILL_AP = 2.0
CONTRAT_KILL_AP_ROUNDS = 2.0
CONTRAT_RECAST_HP_PCT = 20.0
CONTRAT_RECAST_HP_ROUNDS = 2.0
CONTRAT_STATE_KEYS = ("contrat_source", "contrat_rounds",
                      "contractueur_target", "contrat_hp_cut",
                      "contrat_hp_rounds")
# Per-element damage vectors, physics-only like the TB/TE/state tables:
# `spell_damage_elem` [B, N, S, 5] is the instant cast's expected value in
# each element (env order neutral/earth/fire/water/air), and the two
# triggered twins carry the per-tick vectors for TB/TE. Deliberately NOT
# part of `MECH_TABLES`, so `observe` never emits them and the observation
# width is unchanged; the observed `spell_damage` column itself carries
# the summed EV exactly when this table is present (see `live_adapter`:
# builders emit the sum only under the same mech gating that emits these
# vectors, so a legacy pack's `spell_damage` stays the dominant-element
# EV and the scalar path below stays bit-identical). When present, the
# vectors are authoritative for physics: total =
# sum_e floor(dmg_e * (100 + power_e) / 100 * (100 - res_e) / 100), with
# power_e read through the per-element picker (neutral -> earth slot).
# That mirrors the client, which computes each elementary damage
# separately (`_computeDamage`, beautified/script.js:87044), applies that
# element's resistance and truncates per element (script.js:87160-87163;
# `applyResistanceAndReduction` script.js:86777-86782), then sums the
# components (`getSpellDamage` script.js:86997, `updateFromEffectDamage`
# script.js:66731) -- per-element floor, then sum, never floor-of-sum.
DAMAGE_ELEM_TABLES = ("spell_damage_elem",
                      "spell_triggered_start_of_turn_elem",
                      "spell_triggered_end_of_turn_elem")
# Shipped cast limits, parsed on the level rows (`maxCastPerTurn` /
# `maxCastPerTarget` / `maxCastPerFight` / `initialCooldown` / `globalCooldown`
# in `class_SpellLevels`, snake_case in `spells.jsonl`). Physics-only like the
# TB/TE/STATE tables: deliberately NOT part of `MECH_TABLES`, so `observe`
# never emits them and the observation width is unchanged. A limit of 0 (or a
# negative cooldown) is unlimited -- the convention `battle_solver._limit`
# already applies (`parsed <= 0 -> None`) and the raw distribution demands:
# 21,624 of 21,656 levels carry `maxCastPerFight=0`, 15,050 carry
# `maxCastPerTurn=0`, and `globalCooldown=-1` on 133 levels cannot be a
# 1-turn block.
#
# `minCastInterval` IS here, sharing the `cast_cooldowns` counter with the
# global cooldown, because the client arithmetic coincides exactly
# (`client/www/build/script.js`, minified bundle):
#   * `Spell.cast(turn, ...)` records `castingData.lastCastTurn = turn`;
#   * `Spell.getCooldown()`: `i = getModifiedInterval()` (the level's
#     `minCastInterval` after CAST_INTERVAL modifications, else the value
#     captured at cast), `t = i + lastCastTurn - getRelativeTurnCount()`,
#     63 short-circuits to 63, result clamped at 0, 0 before the first cast;
#   * `FightManager.canCastThisSpell`: `if (O.getCooldown() > 0) return !1`.
# So a spell cast at caster turn R0 is blocked while
# `relativeTurnCount - R0 < interval` and allowed again at R0 + interval --
# interval 1 blocks only the rest of the casting turn, interval 0 never
# blocks, and the 63 sentinel (259 levels; spell 7163's official "Recast
# interval inf." is raw 63, the single 99 likewise) is a per-fight lock at
# any horizon this env plays. Arming the shared counter with
# `max(global_cooldown, min_cast_interval)` on cast and decrementing it once
# per caster turn start (`_limits_at_boundary`) reproduces that formula
# turn for turn, and the client's cooldown-variation handler reads the same
# way: `T = globalCooldown; T === -1 && (T = minCastInterval)`.
LIMIT_TABLES = ("spell_max_cast_turn", "spell_max_cast_target",
                "spell_max_cast_fight", "spell_initial_cooldown",
                "spell_global_cooldown", "spell_min_cast_interval")
# Timer/dispel/clamp/steal/HoT/immunity/cooldown families (client `script.js`
# handlers, read 2026-12-09; constants at :49081/:49199/:49200/:49282, 1044918
# is 1044). All physics-only like TB/TE and state: presence-gated on their
# tables, `observe` never emits them, thresholds unchanged for old corpora.
#
# * 1075 ACTION_CHARACTER_MODIFY_ACTIVE_EFFECTS_DURATION: the fight step calls
#   `incrementDuration(delta, force, INCREMENT_MODE_TARGET)` over the target's
#   buffs (:67083, :60764); a buff only moves when `canBeDispell()` (:61130 --
#   DISPELLABLE category only), `duration+e>0` adds else floors to 0, a
#   duration >= 63 is a no-op, and duration -1 (permanent) never moves. Env
#   mapping: the target's remaining rounds on its dispellable-style timers
#   (TB/TE dots, HoTs, the state slot, AP/MP mods, immunity) cut by the signed
#   `spell_duration_cut`, floored at 0 = expiry. Env timers carry no
#   dispelable category, so all of them are cut -- documented residual.
# * 406 ACTION_CHARACTER_DISPELL_SPELL: `dispelSpell(spellId, strong=True)`
#   (:62166-52182) removes buff-list entries whose casting spell id equals the
#   row's `value` when `canBeDispell(strong)` -- DISPELLABLE + BY_STRONG +
#   BY_DEATH, never REALLY_NOT_DISPELLABLE, never `fighter.states[]`, never
#   cooldowns. Env: dot/state/HoT timers whose origin spell id (tracked in
#   `*_source`, armed from the `spell_ids` table) equals `spell_dispel_spell`.
#   The env state slot conflates `states[]` entries with StateBuffs -- the
#   client removes only the latter; that split is NOT modelled (residual).
# * 132 ACTION_CHARACTER_REMOVE_ALL_EFFECTS: no dedicated client handler was
#   found; the broad `GameActionFightDispellMessage` path (:60278 ->
#   `dispel()` :62163) removes DISPELLABLE-category buffs only. Env reads 132
#   as that broad dispel over its (uniformly dispellable) timers -- UNKNOWN
#   note carried with the table.
# * 781 ACTION_CHARACTER_UNLUCKY / 782 ACTION_CHARACTER_MAXIMIZE_ROLL: the
#   preview detects 781 on the CASTER's buffs (`minimizeEffect`, :86617) and
#   782 on the TARGET's buffs (`[target buffs] ACTION_CHARACTER_MAXIMIZE_ROLL
#   -> maximizeEffect`, :86630), then clamps every base damage's bounds
#   (`damage.min = damage.max` / `damage.max = damage.min`, :86543) -- crit
#   bounds included in the clamp object, weapon crit bonus pre-collapse.
#   Maximize wins when both are set. Env: `clamp_min_rounds` on an actor
#   forces that actor's outgoing casts to their `spell_dmg_min` bound;
#   `clamp_max_rounds` on an actor forces casts AGAINST it to `spell_dmg_max`.
#   Heal bounds have no table, so heals are not clamped (residual).
# * 1044 FightTemporarySpellImmunityEffect (:60926): one immune spell id per
#   buff (`diceNum`), stack keyed by it; the server skips a cast of that spell
#   on the immune actor. Env keeps ONE immunity slot per actor (residual) and
#   gates both `action_masks` and cast legality on it. Whether the immunity
#   buff itself is dispellable is server-sent per buff and not in the shipped
#   tables -- env treats it as a dispellable timer (UNKNOWN).
# * 1035/1036/1045 cooldown mods: `diceNum` is the affected spell id, `value`
#   the turn count (add / remove / set -- descriptions only, preview fidelity
#   UNKNOWN). Env keeps per-slot `cast_cooldowns` (no initialCooldown modelling
#   -- residual) keyed through the `spell_ids` table.
DURATION_CUT_TABLES = ("spell_duration_cut",)
DISPEL_TABLES = ("spell_dispel_spell", "spell_dispel_all")
ROLL_CLAMP_TABLES = ("spell_roll_clamp", "spell_roll_clamp_duration")
STEAL_TABLES = ("spell_steal_damage", "spell_steal_element")
# Buff/range pools (SPEC s1): resist/power granted by a cast accumulate on
# the recipient until their rounds expire, and the signed caster range delta
# (`spell_range_delta` only -- `spell_buff_range` is its positive-half
# heuristic duplicate and is never armed here, or range double-counts) moves
# the caster's/target's effective max range. Physics-only like SHIELD_TABLES:
# not in MECH_TABLES, `observe` folds the same pools into the existing
# power/resist/rmax slots so widths are unchanged. Presence-gated: no pool
# table (and no pool state carried in), no pool arrays, and every fold below
# is the identity. Duration comes from `spell_buff_duration` when carried,
# else the row's `spell_duration` floored at 1; -1 is permanent, stored
# verbatim and never decremented. AP/MP buffs reuse ap_mod/mp_mod/mod_rounds.
BUFF_POOL_TABLES = ("spell_buff_resist", "spell_buff_power", "spell_buff_ap",
                    "spell_buff_mp", "spell_range_delta",
                    "spell_range_spell_delta", "spell_range_spell",
                    "spell_range_steal", "spell_range_lock",
                    "spell_range_lock_spell", "spell_buff_duration",
                    # Punishment-power (below) rides the power pool, so its
                    # tables join the pool gate: a punishment-only board
                    # still gets power_mod/power_rounds state.
                    "spell_punishment_cap", "spell_punishment_duration")
# Trigger rules (w49): buffs that accrue from fight events instead of
# granting at cast. Presence-gated like the pools: no trigger table (and
# no trigger state carried in), no trigger arrays, no fold -- legacy
# packs play bit for bit. Physics-only like SHIELD_TABLES: not in
# MECH_TABLES, observe widths unchanged (punishment gains ride the
# existing power_mod fold; charge boosts base damage at pricing).
#   Punishment-power (effect 788 with diceNum 138, see
#     mechanics.punishment_columns_for_effects): casting a carrier arms
#     `punishment_cap` (the 788 diceSide, e.g. Martyr Punishment 5937
#     100-300 by level) on the buff recipient beside the flat 138 power
#     the pool already arms, and resets `punishment_accum` to 0. Each
#     later hostile hit on the holder adds THIS cast's nominal damage
#     (post-resist, pre-shield -- the `hit` the damage branch computed;
#     the rules path measures the HP+shield delta instead) to both the
#     accumulator and `power_mod`, capped so the accumulator never
#     exceeds the armed cap (+1 per HP taken -- the client's server-sent
#     punishment stacks, script.js :61187-88). The dynamic gain rides
#     `power_rounds`: arming refreshes it, and expiry / 1075-cut / 406 /
#     132 / death clear accumulator+cap beside the pool (1075/406/132
#     match on the power origin this cast stamps). Gains bite from the
#     next step's entry fold, exactly like every pool arm.
#   Charge (effect 293, see mechanics.charge_columns_for_effects): one
#     spell-scoped slot per actor (`charge_ref`/`charge_mod`/
#     `charge_rounds`, the range_spell precedent). A legal carrier cast
#     stacks `charge_basic` points (same-ref rows sum at emission, e.g.
#     Enutrof Prime of Life 12507: +30 x2 = 60 per cast) for
#     `charge_duration` rounds; casting the referenced spell while the
#     slot is live adds the accumulated points to its base damage before
#     power/resist scaling (the basic-damage reading; on the per-element
#     path the boost is the floored dominant-element term -- residual).
#     No origin source is tracked: 1075/406/132 do not reach the charge
#     slot in v1 (residual, like the range-lock slot).
PUNISHMENT_TABLES = ("spell_punishment_cap", "spell_punishment_duration")
CHARGE_TABLES = ("spell_charge_basic", "spell_charge_spell",
                 "spell_charge_duration")
TRIGGER_TABLES = PUNISHMENT_TABLES + CHARGE_TABLES
TRIGGER_STATE_KEYS = ("punishment_accum", "punishment_cap", "charge_mod",
                      "charge_ref", "charge_rounds")
BUFF_POOL_STATE_KEYS = ("resist_mod", "power_mod", "range_mod",
                        "range_spell_mod", "range_spell_ref", "range_lock_ref",
                        "range_lock_val", "resist_rounds", "power_rounds",
                        "range_rounds", "range_spell_rounds",
                        "resist_actor_src", "power_actor_src",
                        "range_actor_src", "range_spell_actor_src")
# Damage dealt/received percent multipliers (effect ids 2800-2815,
# 3031/3033/3035/3037, generic 1171/1172; mechanics.MULT_*_SIGNS prices the
# signed stat deltas). Client (`beautified/script.js`): stat map :49410
# routes each id to dealt/receivedDamageMultiplier{Melee,Distance,Weapon,
# Spells,Indirect}; accumulation :87072 sums E (caster dealt stats) and S
# (target received stats) as (dist<=1 ? Melee : Distance) + (isWeapon ?
# Weapon : Spells) [+ Indirect]; application :86726 multiplies the
# power-scaled damage by (1+E/100) BEFORE resistance and :87160 multiplies
# the post-resist Q by ((100-S)/100) with S flipped at :87093 (S = 100-S,
# so a received-stat delta of -5 pays x1.05 -- the Contrat case above).
# Env state: one [B,N,5] pool per side in MULT_CHANNELS order (melee,
# distance, weapon, spells, indirect) storing accumulated STAT DELTAS in
# percent points, ADD-stacking like the buff pools (Exaltation re-casts
# pile +10 permanent per cast), one rounds timer per side ticking on the
# holder's acted boundary via `_pool_tick` -- duration -1 (every shipped
# Exaltation) is permanent and never decrements. Selection at the instant
# cast: melee-vs-distance by the pairwise dist<=1 test, plus the Spells
# channel (env casts are spells -- there is no weapon flag on spell rows,
# the CONTRAT_* residual, so the Weapon channel is carried in the pools
# but never selected here, and Indirect awaits tick/zone application).
# Duration per side comes from `spell_mult_{dealt,received}_duration` when
# carried (last priced row wins, mechanics side), else the row's
# `spell_duration` floored at 1 by `_pool_rounds_after`.
# One ownership carve-out: spell 8731 Contract carries its own shipped
# 2814 row, but that instance is owned by the CONTRAT_* state above (the
# x1.05 is armed from the spell id, permanent). The cast arm below
# suppresses the generic RECEIVED arm on a 8731 cast so the two never
# double-pay; every other 2814 carrier (8763 sub-spell rows never cast
# directly, Telefrag, ...) arms the generic pool normally.
# Physics-only like SHIELD/EROSION tables: NOT in MECH_TABLES, observe
# never emits them, widths unchanged. Presence-gated: no `spell_mult_*`
# table (and no pool state carried in), no pool arrays, no factor, and
# the fight plays bit-for-bit as before.
MULT_TABLES = ("spell_mult_dealt", "spell_mult_received",
               "spell_mult_dealt_duration", "spell_mult_received_duration")
MULT_STATE_KEYS = ("dealt_mult", "received_mult", "dealt_mult_rounds",
                   "received_mult_rounds")
_MULT_MELEE, _MULT_DISTANCE, _MULT_SPELLS = 0, 1, 3
HOT_TABLES = ("spell_triggered_start_of_turn_heal",
              "spell_triggered_end_of_turn_heal")
IMMUNITY_TABLES = ("spell_immunity_spell", "spell_immunity_duration")
COOLDOWN_MOD_TABLES = ("spell_cooldown_mod_spell", "spell_cooldown_mod",
                       "spell_cooldown_set")
# 1017-inverted exec subtree (exec target = parent caster): damage/heal
# lands on the caster. Physics-only, not observed.
SELF_TABLES = ("spell_self_damage", "spell_self_damage_elem", "spell_self_heal")

# Best-element damage (effect 1200) + damage-type heal routing (w49
# bestelemheal, census families #3/#1). Physics-only like the tables
# above: NOT in MECH_TABLES, `observe` never emits them, widths unchanged.
#
# Characteristic-availability verdict (traced, not assumed): NO spec key
# carries per-actor STR/AGI/INT/CHA characteristic values -- `spec` holds
# only `power` ([B,N] scalar %, or [B,N,5] per-element %), and shipped
# builders emit the scalar form (build_dataset folds the declared
# element1500 into spell damage at pick time and writes scalar power;
# live_adapter writes harvested scalar power). The per-element power
# vector is therefore the only per-element channel env state has, and it
# already conflates characteristic + element damage bonus into the one
# % the damage core scales by -- which is exactly how the client
# composes them (script.js:87093 `power% = stat + bonuses`). Best-element
# argmax thus runs over the power slots (earth/fire/water/air, client
# loop order), strict `>`; the client's second tie-break key
# (`<elem>DamageBonus`, script.js:66531-32) has NO separate channel in
# state, so equal slots keep the earliest element -- earth on a full tie,
# which is also the client result when stats and bonuses are all equal
# (the shipped omni-scalar board). Exact missing fields for full-fidelity
# tie-break: a per-actor `<elem>_damage_bonus` [B,N,5] vector beside a
# pure characteristic vector -- follow-up, not invented here.
#
# `spell_best_damage` is the 1200 component's EV (pre power/resist, the
# `spell_damage` scalar's units) priced by the builder under mech gating
# exactly like the 1207 steal component; 0 = no best component. Absent
# table = legacy fight bit for bit (1200 contributed zero damage).
BEST_ELEM_TABLES = ("spell_best_damage",)
# Heal routing (`_getComputedHealDamages`, script.js:86831-58):
# `heal = floor(base * (100+stat_elem)/100) + (base>0 ? healBonus : 0)
#        + floor(pct% * target_effective_max_hp)` -- the last term is
# effect 1109 (diceNum = percent points of the TARGET's effective max,
# script.js:86592 `e.diceNum * C / 100`; not %-of-damage-done). Three
# columns, one family, presence-gated together:
#   spell_heal_elem  -- env element index for the flat heal's stat slot
#     (0 neutral / 1 earth / 2 fire / 3 water / 4 air), 5 = best element
#     (effect 3013: argmax over the caster's power slots, same pick as
#     1200), 6 = without-boost (effect 143: multiplier 1, script.js
#     WITHOUT_BOOST). Neutral routes to the int/fire slot -- the client
#     heal switch's `default` branch (script.js:86853-55).
#   spell_heal_pct   -- 1109 percent points (0 = none).
#   spell_heal_bonus -- the caster's flat healBonus characteristic,
#     priced onto the row by the builder (`heals` ctx stat; build packs
#     carry no healBonus spec key -- see live_adapter), added only when
#     the flat base is positive, exactly as script.js:86856.
# Absent family = legacy heal (w52-healshield): the flat heal routes
# through `_heal_routed_power` on the spell's OWN `spell_element`
# column (the only per-spell element a legacy board carries; spell
# 6871's water heal sits on a water-damage row) instead of the old
# fire-slot-only `_heal_power` read. Boards whose heals ride
# INT-element rows (neutral/fire `spell_element`) and scalar-power
# boards read exactly the legacy slot/value, so they stay
# bit-identical; a mixed damage/heal spell whose heal element differs
# from its damage element still needs the routed table to price
# right (builder-side, later wave).
HEAL_ROUTE_TABLES = ("spell_heal_elem", "spell_heal_pct", "spell_heal_bonus")
# Sentinel heal_elem codes (outside the 0..4 element order).
_HEAL_ELEM_BEST = 5
_HEAL_ELEM_NO_BOOST = 6

# MP-based damage + no-boost + dispatch heal (w52-fix-pricing; damage
# audit (j), heal audit (g), SERVERCHECKLIST rows 8/10/11/17). Id sets
# extracted from client/beautified/script.js:66863 this session (see
# mechanics.MP_BASED_ELEMENTS / NO_BOOST_EFFECTS for the resolution):
#   spell_mp_damage / spell_mp_damage_elem -- effects 1012-1016 priced
#     as a separate component (like `spell_best_damage`): the EV cannot
#     ride `spell_damage_elem` today (builders price 1012-1016 other/0
#     and a mixed-element cast would conflate the ratio), and the
#     element is the effect row's own (mechanics.MP_BASED_ELEMENTS).
#     `_computeDamage` applies R = currentMP/maxMP AFTER the resist
#     multipliers, BEFORE the final trunc (:87065, :87160-63). Server
#     current-vs-turn-start MP is NEEDS-LIVE (row 8): env reads the
#     caster's MP at cast pricing (pre-spend snapshot -- the legacy
#     whole-bar MP booking would zero it before pricing; grid
#     tackle-keep rows read the post-walk remainder, the true current).
#   spell_no_boost -- 1 when the priced damage row(s) are NO_BOOST
#     damage (144, or 82 on the main steal-damage line): caster
#     stat/power and the regime fixed flat are zeroed for the row
#     (:87072 sets ignoreCasterStats -> :87088 zeroes u/a/s/w/O/h and
#     helper `d` :86720 zeroes stat/statBonus/combo). Env has no
#     baseDamageBonus/combo channels (damage audit (b)/(d) residual:
#     the client's pre-add baseDamageBonus would still apply -- no env
#     counterpart exists to keep), so zeroing power+fixed is the env
#     equivalent. Auxiliary components (1200 best, MP-based) price on
#     their own effect ids, which are NOT in NO_BOOST, and are not
#     zeroed by this flag.
#   spell_steal_no_boost -- 1 when the steal component is 82 (the only
#     STEALING id in NO_BOOST): `spell_steal_element` cannot tell 82
#     (neutral) from 95 (neutral), so the heal-back needs its own flag.
#   spell_heal_dispatch_pct -- effect 90 percent points of the CASTER's
#     current HP (script.js:86592 `diceNum * T/100`, floored :86857),
#     through the heal pipeline (`heal` at the ally sites). Client
#     preview flips a self-target to FIXED damage; server self-cast
#     behaviour is unverified (row 17) -- env heals, per task.
# All physics-only, NOT in MECH_TABLES, observe widths unchanged.
# Presence-gated: absent tables gather None and every cast site keeps
# the legacy arithmetic bit for bit. Builders emit none of these yet
# (a later regen wave wires mechanics.*_columns_for_effects in).
MP_BASED_TABLES = ("spell_mp_damage", "spell_mp_damage_elem")
NO_BOOST_TABLES = ("spell_no_boost", "spell_steal_no_boost")
HEAL_DISPATCH_TABLES = ("spell_heal_dispatch_pct",)

# Glyph/trap zone entities (grid path only): per-cell state
# (`zone_kind_cell`/`zone_owner`/`zone_dmg`/`zone_elem`/`zone_spell`/
# `zone_endturn_cell`/`zone_rounds`, all [B, 560]) created in
# `initial_state` iff the spec carries `cell` AND these tables are
# present -- absent tables (or a pairwise board) create no arrays
# and play bit-for-bit as before. Physics-only like the shield
# tables: NOT in MECH_TABLES, `observe` never emits them, widths
# unchanged. Spawn shape: `spell_zone_shape` (the zone string's first
# letter, `mechanics.ZONE_SHAPE_BY_LETTER` -- client EFFECT_SHAPES fns)
# selects the raster: 1 circle (Manhattan disc), 2 cross (`X` orth
# rays), 3 diagonal cross (`+`), 4 square (`G` Chebyshev),
# 5 point (`P`), 6 forward line (`L`/`/`, caster->centre direction),
# 7 both-ways line (`T`/`-`, along (dir_y, -dir_x)),
# 8 ring (`O`, Manhattan ring == size), 9 orth no-centre (`Q`),
# 10 diagonal no-centre (`#`), 11 star (`*`), 12 cone (`V`),
# 13 Chebyshev no-centre (`W`), 14 behind-pair (`U`), 15 rings-to-39
# (`I`), 16 rotated rect (`R`); 0/absent =
# legacy diamond (arena BFS distance from the center cell <=
# `spell_zone_radius`), bit-identical to the pre-shape packs. The
# `spell_zone_min_size`/`spell_zone_width`/`spell_zone_min_width`/
# `spell_zone_los` tables (presence-gated, absent reads 0/None) carry
# the rest of the `parseZone` grammar: min-size bands rings/rays for
# every code exactly as the client fns do (fallback 0 is the legacy
# min-0 raster bit for bit), widths size the `R` rectangle, and the
# LoS flag filters spawned cells to centre->cell LoS. Radius
# is the first zone-string integer verbatim (`mechanics.zone_radius_of`),
# sentinels included. Kind 3 (the mechanics lump 1009/1190/1191) is
# the bomb mark: placement by this spawn, detonation by stepping on
# a wall-valid mark or by an own-bomb-at-center cast (see the zone
# helpers). Kinds 4/5 (1025/1026 force verbs) stay a documented
# no-op (unwired); the
# dissipate kinds (6/7) clear stored cells on a landed cast.
ZONE_TABLES = ("spell_zone_kind", "spell_zone_radius", "spell_zone_damage",
               "spell_zone_spell", "spell_zone_endturn",
               "spell_zone_duration", "spell_zone_elem",
               "spell_zone_shape", "spell_zone_min_size", "spell_zone_width",
               "spell_zone_min_width", "spell_zone_los")

# Tackle (grid movement point loss; REPORT invisspec 2): per-actor fighter
# stats `tackle_block` (on the tackler) / `tackle_evade` (on the mover),
# [B, N] float, stamped by `initial_state` iff BOTH spec keys are carried
# and thereafter presence-gated like the shield/zone state: absent keys =>
# no state, no behaviour change, bit-for-bit legacy play. The spec values
# are the FINAL stats (base characteristic/grade tackleBlock/Evade with the
# builder fold of agility/10 already applied -- client agility *buffs* add
# trunc(delta/10) to both stats, script.js:61388, reversed on expiry
# :61439-40; see `tackle_agility_bonus`). BUILDER FOLLOW-UP (outside this
# write-set): build_dataset/live_adapter must emit both keys -- today
# agility is resolved only to spend it on initiative and discarded
# (bd:1195-1215, la:3423-58) and grades carry tackleBlock only
# (la:499-500), so no shipped pack activates tackle yet. Effects 752-755
# (BOOST/DEBOOST_DODGE/TACKLE) and agility-buff coupling are deferred (no
# agility pool exists); dodgePA/PM (the 308/309 steal channel) is a
# distinct stat pair and is never read here. STATE gates ARE modelled
# from the single-slot `state_id` channel (effect 950, `spell_state_add`,
# present only when that state is carried): tackler excluded on
# CANNOT_TACKLE(95) / CHARACTER_ROOTED(6), mover exempt on
# CANNOT_BE_TACKLED(96) / ROOTED(6) (script.js:66986,67000-01 state ids;
# canBeTackler/canBeTackled :157103-12). The client's `canTackle` flag
# has no env channel: unverified: canTackle fighter flag — resolve from a
# fighter-stats capture (no consumer site exists to wire it to).
#
# FORMULA (client movement preview, script.js:157114-36, found):
#   p_keep = (max(evade,0)+2) / (max(block,0)+2) / 2      (can exceed 1)
#   per adjacent tackler, lossMP += round(availMP*(1-p))   (~~(x+.5))
#                            lossAP += round(availAP*(1-p))   (only if p<1)
#
# SERVER RULE (LIVE-PROVEN, w52 serverprobe rounds 3-4: trials3 blk3/ev0
# 8/8 strict departures + AP3 variant, trials4 blk4 x13; SERVERCHECKLIST
# rows 1-2): the loss is charged DETERMINISTICALLY, ONCE, at the
# voluntary-departure ORIGIN per adjacent tackler -- never per step
# (the req=1 trial still paid the full origin-priced loss, excluding
# per-step rolls; intermediate -2 MP / -5 AP amounts on rows 127/101
# exclude binary rolls). With MP/AP the mover's CURRENT pools at
# departure: MP_loss = floor(MP*(1-p)+0.5), AP_loss likewise (blk3/ev0:
# MP3->2, AP6->5, AP3->2 exact). achieved_steps = min(requested,
# MP-MP_loss); the MP debit booked is MP_loss + achieved_steps (rows
# 127 loss + 129 use for the steps actually walked) and AP_loss is
# deducted in full -- when requested == MP (every proven cell) that
# debit is the whole bar ("charging all 3 MP", RESULTS2 E2). If
# MP_loss >= MP the whole move is silently rejected with ZERO debit
# (blk4 x13: no movement, no 101/127 rows). Tackle taxes VOLUNTARY
# walks only: pushback/forced displacement (`_grid_slide`), teleport/
# swap/carry/throw and invisibility-break paths never reach
# `_grid_exact_move` and stay exempt (preview :157034-37 agree).
#
# Residual cells still unverified: mover evade>0 departures (R4-3c
# BLOCKED-on-enemy-AI, N=0 true departures) and the round-half-up .5
# boundary at pools other than the proven MP3/AP6/AP3 cells -- the
# formula above is applied as written in those cells.
#
# MULTI-TACKLER (untested live -- R4-3b BLOCKED-on-geometry, N=0):
# per-tackler losses are each priced on the ORIGIN pools above (client
# preview sums ~~(avail*(1-p)) per tackler on the same avail,
# :157131-32), accumulated in slot order, and the move is rejected when
# the accumulated MP_loss reaches MP. unverified: multi-tackler
# stacking (parallel-origin-sum vs sequential-repricing on the
# remainder) — resolve with a 2-tackler adjacency departure capture,
# N>=10, decode summed 101/127 deltas (SERVERCHECKLIST row 2b).
#
# MP REMAINDER: after a TACKLED departure the unspent remainder
# (MP - MP_loss - achieved) is preserved in state -- the bookkeeping
# below overrides the legacy whole-bar spend only on a tackled
# departure or a tackle rejection, so untackled walks and tackle-free
# boards stay bit-for-bit legacy (incl. the p>=1 free board, whose
# whole-bar spend the legacy twin in test_tackle pins).
TACKLE_STATE_KEYS = ("tackle_block", "tackle_evade")


def tackle_dodge_probability(evade, block):
    """Client preview dodge probability p (REPORT 2.3, :157114-18):
    (max(evade,0)+2) / (max(block,0)+2) / 2. Broadcastable; p >= 1 means
    free movement past that tackler (the p<1 loss gate in the client)."""
    ev = jnp.maximum(jnp.asarray(evade, dtype=jnp.float32), 0.0)
    bl = jnp.maximum(jnp.asarray(block, dtype=jnp.float32), 0.0)
    return (ev + 2.0) / (bl + 2.0) / 2.0


def tackle_expected_loss(avail, evade, block):
    """One tackler's expected point loss at `avail` available points:
    round-half-up(avail * (1-p)) when p < 1, else 0 (client :157131-32,
    ~~(x+.5) rounding). `avail` is clamped at 0."""
    p = tackle_dodge_probability(evade, block)
    av = jnp.maximum(jnp.asarray(avail, dtype=jnp.float32), 0.0)
    return jnp.where(p < 1.0, jnp.floor(av * (1.0 - p) + 0.5), 0.0)


def tackle_agility_bonus(delta):
    """Agility->tackle coupling for builders (client :61388): an agility
    buff of `delta` adds trunc(delta/10) (toward zero) to BOTH tackleBlock
    and tackleEvade. Pure helper: env applies no agility pool in v1, so
    builders fold this into the emitted spec stats themselves."""
    return jnp.trunc(jnp.asarray(delta, dtype=jnp.float32) / 10.0)

# Living Aura (3055/3057 spawn, 3059 boundary, 3061 resize, 3063
# element, 3065 detach, 3067 reset, 3069 trigger, 3073 push-out,
# 3075 pull-in, 3079 dispel; client script.js:87856-91 mark intake,
# 149341-74 same-team overlap subtraction, 87679-704 ring payload,
# 85986-99 once-set, 88367-92 push-out displacement). A living aura
# is a server MarkCells mark of type LIVING_AURA anchored to its
# source actor (not cast-zone geometry): membership is the diamond
# of arena distance <= the mark's zoneSize from the anchor, which
# follows the source cell (refreshAuraFromMark, 149329-34) unless
# detached (3065 freezes the anchor). Same-team overlap: a cell in
# another same-team aura's parsedCells is subtracted from this
# aura's cells (149341-74), pairwise -- a cell covered by two allied
# auras is in NEITHER. Trigger payload is ring-indexed from the
# mark spell's effect list: for block b in 0..value(3059)-1 the
# effect s[1+zoneSize+stride*b] (stride=3059 diceNum, 87699-702),
# enemy blocks priced as damage and ally blocks as shield/heal
# (dragon 13579: s[5]=98 dmg, s[10]=1040 shield at zoneSize 4).
# Once per victim per source-turn: the (source, victim) triggered
# set clears at the source team's turn start (85986, 87683-84).
# This is NOT the boss rule `damage_aura` (rule_kind 15, flat
# proximity tick at turn close): separate system, untouched here.
#
# Builder follow-up (no shipped pack emits these yet -- mechanics
# carries only the deferred row-only `aura=1.0` flag, mech:1039-47,
# and live_adapter emits no spell_aura table, so shipped boards are
# presence-gated OFF bit-identical): spell_aura_kind (0 none,
# 1 spawn, 2 resize, 3 element, 4 detach, 5 reset, 6 trigger,
# 7 push-out, 8 pull-in, 9 dispel), spell_aura_radius (3059 zone
# size verbatim), spell_aura_delta (3061 signed diceNum),
# spell_aura_elem (env element index 0..4 for pricing; builder maps
# states 1334/1335/1336 and 3063), spell_aura_spell (payload spell
# id ref; 0 = the cast spell itself), spell_aura_duration (rounds
# on the source-acted boundary; -1 or 0 permanent as spawned,
# >0 finite), spell_aura_stride / spell_aura_blocks (3059
# diceNum/value), and the priced ring vectors
# spell_aura_ring_dmg / spell_aura_ring_heal [B, N, S, R] indexed by
# payload effect position p = 1+zoneSize+stride*b (builder prices
# s[p] into the damage vector for enemy-mask blocks and the heal
# vector for ally-mask shield/heal blocks, zero elsewhere, R =
# widest payload effect list). Physics-only like zones/shield:
# NOT in MECH_TABLES, observe width unchanged.
AURA_TABLES = ("spell_aura_kind", "spell_aura_radius", "spell_aura_delta",
               "spell_aura_elem", "spell_aura_spell",
               "spell_aura_duration", "spell_aura_stride",
               "spell_aura_blocks", "spell_aura_ring_dmg",
               "spell_aura_ring_heal")
AURA_STATE_KEYS = ("aura_active", "aura_radius", "aura_base_radius",
                   "aura_anchor", "aura_detached", "aura_elem",
                   "aura_spell_slot", "aura_spell_id", "aura_stride",
                   "aura_blocks", "aura_rounds", "aura_triggered")
(_AK_NONE, _AK_SPAWN, _AK_RESIZE, _AK_ELEM, _AK_DETACH, _AK_RESET,
 _AK_TRIGGER, _AK_PUSHOUT, _AK_PULLIN, _AK_DISPEL) = range(10)
# Static loop bound for the 3059 block count (shipped value is 2;
# blocks beyond the cap price 0 -- builder follow-up if wider).
_AURA_MAX_BLOCKS = 8

# Boss-rule vocabulary, append-only, index == the `rule_kind` column value. `notes/boss_rules_contract.md`
# is the source of truth; these tuples are the only copy of the codes in code so the corpus compiler
# and the environment cannot disagree about what rule 6 means.
RULE_KINDS = ("none", "invuln_trigger", "flat_reduction", "reflect", "heal_on_hit",
              "ap_spend_death", "res_strip_push", "res_strip_element", "phase_damage",
              "bodyguard", "revive", "heal_punish", "summon_vuln", "mp_inversion",
              "melee_death", "damage_aura")
RULE_INDEX = {name: index for index, name in enumerate(RULE_KINDS)}

# `rule_p1` when `rule_kind == invuln_trigger`: which event opens the vulnerable window.
# `element_pair` (11, appended) is Kimbo's shipped trigger, distinct from
# `multi_element` (8): a complementary earth/water or fire/air pair in one
# opposing turn (`boss_mechanics_150_160.json` Kimbo: "Choose an element pair
# (Earth/Water or Fire/Air), hit Kimbo with that pair"). Code 8 keeps its
# contract meaning (>= 2 distinct elements) for the rows that shipped it
# (Hanshi, Kralamoure). The glyph/checkerboard half of Kimbo's rule is a
# per-cell grid mechanic and stays deferred per the contract's non-goals;
# only the pair half is carried here.
TRIGGERS = ("none", "heal_ally", "push_hit", "summon_bodies", "kill_body",
            "ap_at_least", "mp_drain", "no_damage_round", "multi_element",
            "element_hit", "weapon_hit", "element_pair")
TRIGGER_INDEX = {name: index for index, name in enumerate(TRIGGERS)}

# Local short names; the numbers are what the traces carry.
(_R_NONE, _R_INVULN, _R_FLAT, _R_REFLECT, _R_HEAL_ON_HIT, _R_AP_SPEND,
 _R_STRIP_PUSH, _R_STRIP_ELEM, _R_PHASE, _R_BODYGUARD, _R_REVIVE,
 _R_HEAL_PUNISH, _R_SUMMON_VULN, _R_MP_INV, _R_MELEE_DEATH, _R_AURA) = range(16)

(_TR_NONE, _TR_HEAL_ALLY, _TR_PUSH, _TR_SUMMON, _TR_KILL_BODY, _TR_AP_AT_LEAST,
 _TR_MP_DRAIN, _TR_NO_DAMAGE, _TR_MULTI_ELEM, _TR_ELEMENT, _TR_WEAPON,
 _TR_ELEMENT_PAIR) = range(12)


def team_of(cfg: Config) -> jax.Array:
    return (jnp.arange(cfg.n_actors) >= cfg.allies).astype(jnp.int32)


def _dist_legacy(state: Dict[str, jax.Array], dist=None) -> jax.Array:
    """[B] bool: this board's ``dist`` was authored scalar [B, N].

    The flag is stamped by ``initial_state`` from the spec ndim, exactly like
    the scalar/per-element ``power`` gate. A hand-built state without it falls
    back to the pre-pairwise shape test (scalar array = legacy, matrix = vector).
    """
    d = state["dist"] if dist is None else dist
    batch = d.shape[0]
    if "dist_scalar_legacy" in state:
        flag = jnp.asarray(state["dist_scalar_legacy"]).reshape(-1)
        return jnp.broadcast_to(flag, (batch,))
    return jnp.full((batch,), d.ndim == 2, dtype=bool)


def _as_pairwise(dist: jax.Array) -> jax.Array:
    """Scalar [B, N] -> row-constant [B, N, N] (diagonal carries the scalar);
    a pairwise [B, N, N] passes through. The legacy broadcast is deliberately
    asymmetric (row i is actor i's scalar), which is what reproduces the old
    per-caster checks; symmetry is a vector-board invariant, not a legacy one.
    """
    if dist.ndim == 2:
        return jnp.repeat(dist[:, :, None], dist.shape[1], axis=2)
    if dist.ndim == 3:
        return dist
    raise ValueError(f"dist must be [B, N] or [B, N, N], got shape {dist.shape}")


def _dist_diag(pair: jax.Array) -> jax.Array:
    """[B, N] diagonal of a pairwise matrix (the legacy scalar, row-wise)."""
    return jnp.einsum("bii->bi", pair)


def dist_summary(state: Dict[str, jax.Array], cfg: Config) -> jax.Array:
    """[B, N] one-number-per-actor distance: the observation slot's content.

    Legacy boards read the diagonal, i.e. the authored scalar, bit for bit.
    Vector boards read the distance to the nearest living enemy (max_dist when
    none lives) -- the width is unchanged, so legacy checkpoints still load.
    """
    pair = _as_pairwise(state["dist"])
    legacy = _dist_legacy(state, state["dist"])
    team = state["team"]
    enemy = state["alive"][:, None, :] & (team[:, None, :] != team[:, :, None])
    nearest = jnp.min(jnp.where(enemy, pair, float(cfg.max_dist)), axis=2)
    return jnp.where(legacy[:, None], _dist_diag(pair), nearest)


def _apply_move_delta(pair, i, delta, active, legacy, cfg):
    """Shift every pair involving mover ``i`` by its landed ``delta`` [B].

    Vector mode touches row i and column i (diagonal excluded, stays 0), which
    preserves symmetry; legacy mode touches row i only, diagonal included, which
    preserves the row-constant broadcast and so the old scalar trajectory.
    """
    n = pair.shape[1]
    idx = jnp.arange(n)
    vec_touch = ((idx[:, None] == i) | (idx[None, :] == i)) & (idx[:, None] != idx[None, :])
    leg_touch = idx[:, None] == i
    touch = jnp.where(legacy[:, None, None], leg_touch[None, :, :],
                      vec_touch[None, :, :]) & active[:, None, None]
    shifted = jnp.clip(pair + delta[:, None, None], 1.0, float(cfg.max_dist))
    return jnp.where(touch, shifted, pair)


def _grid_ctx(state):
    """Grid-mode context or None. Presence gate is spec-level: `cell` in the
    state (stamped by initial_state iff the spec carried it). Rows whose
    arena_id is -1 (capture map unknown) keep pairwise semantics exactly."""
    if "cell" not in state or "arena_dist_stack" not in state:
        return None
    arena = state["arena_id"].astype(jnp.int32)
    return {"cell": state["cell"].astype(jnp.int32), "arena": arena,
            "dstack": state["arena_dist_stack"],
            "lstack": state["arena_los_stack"],
            "wstack": state["arena_walk_stack"],
            "nstack": state["arena_neigh_stack"],
            "row_valid": arena >= 0}


def _cell_block(state, cfg, blind=()):
    """[B, N, 5] own-cell block: [own_x, own_y, dx, dy, cell_valid].

    The S6 presence-gated block `observe` end-appends iff the state carries
    the `cell_obs` spec marker (stamped by `initial_state` from the spec,
    rules-style -- never on `"cell" in state` alone, so grid-physics packs
    keep their legacy width). `own_x/y` are the actor's lattice point
    normalised by the point canvas (`_POINT_MIN_XY`, `POINT_W`/`POINT_H`);
    `dx/dy` are the signed point-space displacement to the nearest living
    enemy (the `dist_summary` enemy mask: alive, opposing team, valid
    cell), Manhattan-selected on `_POINTS_XP` so training and serving
    share one definition with no arena-stack dependency, scaled by
    `cfg.max_dist` and clipped to [-1, 1]. Invalid own cell (-1 padding),
    a missing `cell` column, or no living enemy read exact zeros in the
    affected slots: (0, 0) displacement unambiguously means "none", since
    co-location is impossible. `"cell"` in `blind` zeroes the block (the
    ablation knob), widths unchanged.
    """
    team = state["team"]
    batch, n = team.shape
    if "cell" in state:
        cell = jnp.asarray(state["cell"]).astype(jnp.int32)
    else:
        cell = jnp.full((batch, n), -1, dtype=jnp.int32)
    valid = (cell >= 0) & (cell <= 559)
    clip = jnp.clip(cell, 0, 559)
    px = _POINTS_XP[clip, 0].astype(jnp.float32)
    py = _POINTS_XP[clip, 1].astype(jnp.float32)
    own_x = (px - float(_POINT_MIN_XY[0])) / float(max(_grid_arenas.POINT_W - 1, 1))
    own_y = (py - float(_POINT_MIN_XY[1])) / float(max(_grid_arenas.POINT_H - 1, 1))
    enemy = (state["alive"][:, None, :] & valid[:, None, :]
             & (team[:, None, :] != team[:, :, None]))
    dx_all = (_POINTS_XP[clip, 0][:, None, :] - _POINTS_XP[clip, 0][:, :, None]).astype(jnp.float32)
    dy_all = (_POINTS_XP[clip, 1][:, None, :] - _POINTS_XP[clip, 1][:, :, None]).astype(jnp.float32)
    manhattan = jnp.abs(dx_all) + jnp.abs(dy_all)
    has_enemy = jnp.any(enemy, axis=2)
    nearest = jnp.argmin(jnp.where(enemy, manhattan, 1e9), axis=2)
    dx = jnp.take_along_axis(dx_all, nearest[:, :, None], axis=2)[:, :, 0]
    dy = jnp.take_along_axis(dy_all, nearest[:, :, None], axis=2)[:, :, 0]
    scale = float(cfg.max_dist) if float(cfg.max_dist) else 1.0
    dx = jnp.clip(dx / scale, -1.0, 1.0) * has_enemy.astype(jnp.float32)
    dy = jnp.clip(dy / scale, -1.0, 1.0) * has_enemy.astype(jnp.float32)
    block = jnp.stack([own_x, own_y, dx, dy,
                       valid.astype(jnp.float32)], axis=-1)
    block = jnp.where(valid[:, :, None], block,
                      jnp.zeros_like(block)).astype(jnp.float32)
    if "cell" in blind:
        block = block * 0.0
    return block


def _grid_pair(ctx, arena, ca, cb, stack_key="dstack", default=999):
    """Gather stack[arena, ca, cb] for broadcastable index arrays; invalid
    arena/cells read `default`. Flat take keeps this backend-agnostic."""
    stack = ctx[stack_key]
    p = stack.shape[0]
    a = jnp.clip(arena, 0, p - 1)
    x = jnp.clip(ca, 0, 559)
    y = jnp.clip(cb, 0, 559)
    flat = ((a * 560) + x) * 560 + y
    vals = jnp.take(stack.reshape(-1), flat)
    valid = (arena >= 0) & (ca >= 0) & (cb >= 0)
    return jnp.where(valid, vals, default)


def _grid_pair_matrix(ctx, cell):
    """[B, N, N] raw BFS distances from cells, 999 where a pair is invalid."""
    arena = jnp.broadcast_to(ctx["arena"][:, None, None],
                             (cell.shape[0], cell.shape[1], cell.shape[1]))
    ca = jnp.broadcast_to(cell[:, :, None], arena.shape)
    cb = jnp.broadcast_to(cell[:, None, :], arena.shape)
    return _grid_pair(ctx, arena, ca, cb).astype(jnp.float32)


def _grid_recompute_dist(ctx, cell, dist, cfg):
    """Grid rows: dist = clipped gather from cells (valid pairs only).
    Non-grid rows and invalid pairs keep their pairwise entries."""
    raw = _grid_pair_matrix(ctx, cell)
    valid = (ctx["row_valid"][:, None, None]
             & (cell[:, :, None] >= 0) & (cell[:, None, :] >= 0))
    gathered = jnp.clip(raw, 0.0, float(cfg.max_dist))
    return jnp.where(valid, gathered, dist)


def _grid_fit_batch(v, shape):
    """Fit a per-row [B] (or scalar) field to a broadcast pair shape whose
    axis 0 is the batch axis: [B] -> [B, 1, ...] then broadcast. Pair shapes
    are [B] at cast sites and [B, 560] over the descent candidate axis."""
    arr = jnp.asarray(v)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, shape)
    return jnp.broadcast_to(
        arr.reshape((shape[0],) + (1,) * (len(shape) - 1)), shape)


def _invis_to(invis_rounds, team, viewer):
    """Actors invisible TO `viewer` (invisspec §1.5, client
    `isInvisibleInFight` L151897-99): rounds != 0 (positive finite or
    the -1 permanent sentinel) and on the other team than the viewer.
    `viewer` is a slot int or a per-row [B] slot array; returns a
    [B, N] bool mask, or None when no invisibility pool is carried
    (every caller then keeps its legacy occupancy bit for bit)."""
    if invis_rounds is None:
        return None
    v = jnp.asarray(viewer)
    if v.ndim == 0:
        vt = team[:, int(v)]
    else:
        vt = team[jnp.arange(team.shape[0]), v.astype(jnp.int32)]
    return (invis_rounds != 0.0) & (team != vt[:, None])


def _grid_dyn_los_ok(ca, cb, cell, alive, caster_idx, target_idx,
                     invis_to=None):
    """Dynamic actor LoS for broadcastable (caster cell, target cell) pairs:
    True unless a getLine segment cell (origin-exclusive, target-inclusive --
    grid_arenas.line_cells, mirrored step for step including the diagonal
    branch and the crossed-cell fixups) is occupied by an alive actor other than the
    caster and the target itself. `cell`/`alive` are [B, N] occupancy at the
    moment of the check (post-move cells at cast sites, pre-move cells of the
    other actors during descent, whose own slot never blocks).
    `invis_to` [B, N] (see `_invis_to`) drops actors invisible to the
    caster from the segment test; None keeps every actor blocking."""
    ca_b, cb_b = jnp.broadcast_arrays(jnp.asarray(ca), jnp.asarray(cb))
    shape = ca_b.shape
    batch = shape[0]
    n = cell.shape[1]
    xa = _POINTS_XP[jnp.clip(ca_b, 0, 559), 0].astype(jnp.float64)
    ya = _POINTS_XP[jnp.clip(ca_b, 0, 559), 1].astype(jnp.float64)
    xb = _POINTS_XP[jnp.clip(cb_b, 0, 559), 0].astype(jnp.float64)
    yb = _POINTS_XP[jnp.clip(cb_b, 0, 559), 1].astype(jnp.float64)
    sx, sy = xa + 0.5, ya + 0.5
    cx, cy = xb + 0.5, yb + 0.5
    dx_total, dy_total = cx - sx, cy - sy
    diag = jnp.abs(dx_total) == jnp.abs(dy_total)
    along_x = (~diag) & (jnp.abs(dx_total) > jnp.abs(dy_total))
    steps = jnp.where(diag | along_x, jnp.abs(dx_total),
                      jnp.abs(dy_total)).astype(jnp.int32)
    safe_steps = jnp.maximum(steps, 1).astype(jnp.float64)
    step_x = jnp.where(diag, jnp.where(cx > sx, 1.0, -1.0),
                       jnp.where(along_x, jnp.where(cx >= sx, 1.0, -1.0),
                                 jnp.where(cx > sx, jnp.abs(cx - sx) / safe_steps,
                                           -jnp.abs(cx - sx) / safe_steps)))
    step_y = jnp.where(diag, jnp.where(cy > sy, 1.0, -1.0),
                       jnp.where(along_x,
                                 jnp.where(cy > sy, jnp.abs(cy - sy) / safe_steps,
                                           -jnp.abs(cy - sy) / safe_steps),
                                 jnp.where(cy >= sy, 1.0, -1.0)))
    tail = (1,) * (len(shape) - 1)
    cell_a = cell.reshape((batch,) + tail + (n,))
    alive_a = alive.reshape((batch,) + tail + (n,))
    if invis_to is not None:
        alive_a = alive_a & ~invis_to.reshape((batch,) + tail + (n,))
    actor_idx = jnp.arange(n).reshape((1,) * len(shape) + (n,))

    def _fit_dyn(v):
        # Per-pair slot arrays (zone-LoS candidate axis) pass through;
        # scalar/[B] slots keep the legacy fit.
        a = jnp.asarray(v)
        return a if a.shape == shape else _grid_fit_batch(a, shape)

    caster_a = _fit_dyn(caster_idx)
    target_a = _fit_dyn(target_idx)
    look_flat = _POINT_LOOKUP_XP.reshape(-1)

    def _lookup(px, py):
        ix, iy = px - _POINT_MIN_XY[0], py - _POINT_MIN_XY[1]
        inb = ((ix >= 0) & (ix < _grid_arenas.POINT_W)
               & (iy >= 0) & (iy < _grid_arenas.POINT_H))
        got = jnp.take(look_flat, jnp.clip(ix * _grid_arenas.POINT_H + iy,
                                           0, look_flat.shape[0] - 1))
        return jnp.where(inb, got, -1)

    # Client cast-LoS rule (script.js:157261-74): a segment point blocks
    # iff `(actorOnCell && notLastPoint) || !seesThrough(point)` -- ANY
    # actor on the LAST point never blocks dynamically, not only the
    # target slot. The last point is geometrically always the target
    # cell (grid audit: 0/626080 pairs otherwise), so exempting the
    # target CELL here is the client rule and also covers a second
    # actor stacked/carried on the target cell, which the old
    # target-slot-only exemption wrongly blocked.
    target_cell_a = jnp.broadcast_to(cb_b, shape)

    def _occ(seg):
        return jnp.any(alive_a & (actor_idx != caster_a[..., None])
                       & (actor_idx != target_a[..., None])
                       & (cell_a == seg[..., None]) & (seg[..., None] >= 0)
                       & (cell_a >= 0)
                       & (seg[..., None] != target_cell_a[..., None]),
                       axis=-1)

    pos_x, pos_y = sx, sy
    blocked = jnp.zeros(shape, dtype=bool)
    for k in range(_grid_arenas.LINE_MAX_STEPS):
        active = k < steps
        pos_across = jnp.where(along_x, pos_y, pos_x)
        step_across = jnp.where(along_x, step_y, step_x)
        low = jnp.floor(1e4 * pos_across + 5e3 * step_across + 0.5) / 1e4
        high = jnp.floor(1e4 * pos_across + 1.5e4 * step_across + 0.5) / 1e4
        crossed = jnp.floor(pos_across + step_across)
        crossed_up = jnp.ceil(pos_across + step_across)
        same_floor = jnp.floor(low) == jnp.floor(high)
        same_ceil = (~same_floor) & (jnp.ceil(low) == jnp.ceil(high))
        cell2 = jnp.zeros_like(crossed)
        count2 = ~(same_floor | same_ceil)
        # Kernel fixups (battle_solver getLine): same-floor starts at crossed
        # and lifts to crossed_up on a boundary touch; same-ceil starts at
        # crossed_up and drops to crossed on a boundary touch.
        fix1 = same_floor & (low == crossed) & (high < crossed)
        fix2 = same_floor & (high == crossed) & (low < crossed)
        fix3 = same_ceil & (low == crossed_up) & (high < crossed_up)
        fix4 = same_ceil & (high == crossed_up) & (low < crossed_up)
        cell1 = jnp.where(same_floor & (fix1 | fix2), crossed_up,
                          jnp.where(same_ceil,
                                    jnp.where(fix3 | fix4, crossed, crossed_up),
                                    crossed))
        cell2 = jnp.where(count2, jnp.floor(high), cell2)
        cell1v = jnp.where(count2, jnp.floor(low), cell1)
        x_next = jnp.floor(pos_x + step_x)
        y_next = jnp.floor(pos_y + step_y)
        nd_x = jnp.where(along_x, x_next, cell1v)
        nd_y = jnp.where(along_x, cell1v, y_next)
        p1x = jnp.where(diag, x_next, nd_x).astype(jnp.int64)
        p1y = jnp.where(diag, y_next, nd_y).astype(jnp.int64)
        # Second crossed cell: along_x ? (x_next, cell2) : (cell2, y_next),
        # matching grid_arenas.line_cells -- never p1 repeated.
        p2x = jnp.where(along_x, x_next, cell2).astype(jnp.int64)
        p2y = jnp.where(along_x, cell2, y_next).astype(jnp.int64)
        seg1 = _lookup(p1x, p1y)
        seg2 = _lookup(p2x, p2y)
        blocked = (blocked | (active & _occ(seg1))
                   | (active & (~diag) & count2 & _occ(seg2)))
        pos_x = jnp.where(active, pos_x + step_x, pos_x)
        pos_y = jnp.where(active, pos_y + step_y, pos_y)
    return ~blocked


# Distance-metric audit (grid audit REPORT s1/s3, w52): the arena BFS
# matrix (`arena_dist_stack`, grid_arenas._distance_matrix) has two
# consumers that must not be conflated. CAST consumers take the client
# ring metric -- Manhattan, and for diagonal-gated spells ring index
# |dx| -- computed from point coordinates, NEVER the BFS entry:
#   * this fn `_grid_legality` (range band + alignment + LoS),
#   * the snap-landing legal search in `_grid_exact_move`, which calls
#     this fn, and the `range_ok` grid override at both step cast sites,
#   * `action_masks` grid range interval (cast offer; over-admits as
#     its comment states, step enforces).
# MOVE consumers keep BFS pathfinding untouched:
#   * the reachable-set BFS in `_grid_exact_move` (its unroll),
#   * its scoring reference distance (`dist_ref`) and nearest-foe ref,
#   * `_dest_mask` walk reachability (`dists <= mp`),
#   * tackle adjacency (cardinal neighbours, Manhattan-1 == BFS-1).
# The pairwise `dist` matrix (`_grid_recompute_dist`, spawn gather in
# `initial_state`) stays BFS: it is the observation / hybrid-pairwise
# quantity, and grid cast sites override it with this fn. Zone spawn
# diamonds (`_zone_cast_apply` legacy branch) and aura membership
# (`_aura_inside`) also still read BFS -- neither is cast-range
# legality (zone/aura shape scope is a separate audit slice).
def _grid_legality(ctx, arena, ca, cb, rmin, rmax, f, cell=None, alive=None,
                   caster_idx=None, target_idx=None, invis_to=None):
    """Full grid cast legality for one (caster cell, target cell) pair set.

    Range is the CLIENT ring metric, not arena BFS (script.js:65889-92
    `getSpellRange`, ring fns :65763-86): plain spells take Manhattan
    rings rmin..rmax (`n`); line spells take orth rays whose ring index
    is the Manhattan distance (`o`); diagonal spells take diagonal
    rays whose ring index is |dx| (`a`, so Manhattan reach is
    2*rmax and rmax=1 still has its four diagonal neighbours); both
    flags set = union. Obstacles never enter range generation; LoS
    (static matrix + dynamic actors, only when the spell tests it) is
    the separate gate. Occupancy is passed only at grid sites."""
    ca_b, cb_b = jnp.broadcast_arrays(jnp.asarray(ca), jnp.asarray(cb))
    xa = _POINTS_XP[jnp.clip(ca_b, 0, 559), 0]
    ya = _POINTS_XP[jnp.clip(ca_b, 0, 559), 1]
    xb = _POINTS_XP[jnp.clip(cb_b, 0, 559), 0]
    yb = _POINTS_XP[jnp.clip(cb_b, 0, 559), 1]
    adx = jnp.abs(xa - xb)
    ady = jnp.abs(ya - yb)
    manh = adx + ady
    shape = manh.shape
    lo = _grid_fit_batch(rmin, shape)
    hi = _grid_fit_batch(rmax, shape)
    in_plain = (manh >= lo) & (manh <= hi)
    in_diag_ring = (adx >= lo) & (adx <= hi)
    on_line = (xa == xb) | (ya == yb)
    on_diag = adx == ady
    req_line = _grid_fit_batch(f["cast_in_line"] > 0, shape)
    req_diag = _grid_fit_batch(f["cast_in_diagonal"] > 0, shape)
    in_range = jnp.where(req_line & req_diag,
                         (on_line & in_plain) | (on_diag & in_diag_ring),
                         jnp.where(req_line, on_line & in_plain,
                                   jnp.where(req_diag,
                                             on_diag & in_diag_ring,
                                             in_plain)))
    los = _grid_pair(ctx, arena, ca_b, cb_b, stack_key="lstack",
                     default=False)
    if cell is not None and alive is not None and caster_idx is not None \
            and target_idx is not None:
        dyn_ok = _grid_dyn_los_ok(ca_b, cb_b, cell, alive, caster_idx,
                                  target_idx, invis_to=invis_to)
    else:
        dyn_ok = jnp.ones(shape, dtype=bool)
    los_ok = jnp.where(_grid_fit_batch(f["test_los"] > 0, shape),
                       (los > 0) & dyn_ok, True)
    return in_range & los_ok


def _tackle_prep(ctx, cell, i, alive, team, carried_by, invis_rounds,
                 tackle_block, tackle_evade, ap_now, mp_now=None,
                 actor_state=None):
    """Once-at-origin-per-tackler tackle inputs for mover slot `i`
    (server rule, see the TACKLE_STATE_KEYS block): each adjacent
    eligible tackler prices MP/AP loss on the mover's CURRENT pools
    (`mp_now`/`ap_now` at departure), accumulated in slot order; the
    move is rejected when the accumulated MP loss reaches MP.

    Gates are the client canBeTackler/canBeTackled preview gates
    (:157103-12) as far as env models them: tackler alive, enemy team,
    not carried, on a valid cell, cardinally adjacent (Manhattan-1 --
    the client's neighbour cells; BFS-1 coincides on walkable
    occupancy), and -- only when the matching pool is carried in state
    -- neither side invisible (`invis_rounds`, mover-side and
    tackler-side alike, so an invisible mover's walk / invisibility
    break is exempt) and neither side carrying the state-slot gates
    (`actor_state` = the effect-950 `state_id` channel: tackler
    excluded on 95 CANNOT_TACKLE / 6 ROOTED, mover exempt on
    96 CANNOT_BE_TACKLED / 6 ROOTED). `mp_now=None` seeds the MP
    channel from a zero budget (no walk can depart); `ap_now=None`
    seeds the AP channel at 0."""
    batch, n = cell.shape
    block = jnp.asarray(tackle_block, dtype=jnp.float32)
    evade_i = jnp.asarray(tackle_evade, dtype=jnp.float32)[:, i]
    p = tackle_dodge_probability(evade_i[:, None], block)        # [B, N]
    idx = jnp.arange(n)[None, :]
    eligible = (alive & (idx != i) & (team != team[:, i][:, None])
                & (cell >= 0))
    if carried_by is not None:
        eligible = eligible & (carried_by < 0)
    if invis_rounds is not None:
        eligible = eligible & ~(jnp.asarray(invis_rounds) > 0.0)
    origin = cell[:, i]
    if actor_state is not None:
        st = jnp.asarray(actor_state)
        eligible = eligible & (st != 95.0) & (st != 6.0)
    mover_ok = jnp.ones((batch,), dtype=bool) & (origin >= 0)
    if carried_by is not None:
        mover_ok = mover_ok & (carried_by[:, i] < 0)
    if invis_rounds is not None:
        mover_ok = mover_ok & ~(jnp.asarray(invis_rounds)[:, i] > 0.0)
    if actor_state is not None:
        mover_ok = mover_ok & (st[:, i] != 96.0) & (st[:, i] != 6.0)
    oc = jnp.clip(origin, 0, 559)
    cc = jnp.clip(cell, 0, 559)
    adj = ((jnp.abs(_POINTS_XP[oc, 0][:, None] - _POINTS_XP[cc, 0])
            + jnp.abs(_POINTS_XP[oc, 1][:, None] - _POINTS_XP[cc, 1])) == 1)
    taxed = mover_ok[:, None] & eligible & adj & (p < 1.0)
    mp0 = (jnp.zeros((batch,), dtype=jnp.float32) if mp_now is None
           else jnp.maximum(jnp.asarray(mp_now, dtype=jnp.float32), 0.0))
    ap0 = (jnp.zeros((batch,), dtype=jnp.float32) if ap_now is None
           else jnp.maximum(jnp.asarray(ap_now, dtype=jnp.float32), 0.0))
    # Per-tackler origin-priced losses (round-half-up via floor(x+0.5),
    # client :157131-32), summed in slot order -- jnp.sum IS that
    # accumulation; the multi-tackler stacking choice is unverified
    # (see the TACKLE_STATE_KEYS block).
    loss_mp_j = jnp.where(taxed, jnp.floor(mp0[:, None] * (1.0 - p) + 0.5),
                          0.0)
    loss_ap_j = jnp.where(taxed, jnp.floor(ap0[:, None] * (1.0 - p) + 0.5),
                          0.0)
    mp_loss = jnp.sum(loss_mp_j, axis=1)
    ap_loss = jnp.sum(loss_ap_j, axis=1)
    rejected = jnp.any(taxed, axis=1) & (mp_loss >= mp0) & (mp0 > 0.0)
    eff_steps = jnp.where(
        rejected, 0,
        jnp.clip(jnp.floor(mp0 - mp_loss), 0, _GRID_MAX_STEPS)).astype(
            jnp.int32)
    return {"mp_loss": mp_loss.astype(jnp.float32),
            "ap_loss": ap_loss.astype(jnp.float32),
            "eff_steps": eff_steps, "rejected": rejected,
            "ap_now": ap0, "mp_now": mp0}


def _grid_exact_move(ctx, cell, i, ref_cell, ref_idx, alive, applies, approach,
                     budget_steps, snap, f, rmin, rmax, carried_by=None,
                     dest_cell=None, dest_on=None, invis_rounds=None,
                     team=None, tackle=None):
    """Exact reachable-cell search for actor slot i (replaces the greedy
    descent + freeze). BFS over walkable unoccupied cells (living actors
    other than the mover block cells, as in battle_solver.reachable) gives
    every cell reachable within the MP budget at its shortest path length;
    the chosen cell's movement spend is that path length (callers still
    spend the whole MP bar, as before -- only the landing cell changes).
    Scoring, minimised lexicographically:
      snap rows (approach-to-cast) with any legal reachable cell: legal
        cells only, then shortest path, then arena distance to the target
        (the old greedy preference toward the target). This is the exact
        fixed-range landing: a cell at r == band around a corner or past a
        blocker is found even when every improving greedy step crosses the
        exact distance at an illegal cell, and the start cell (path 0)
        wins when the caster is already legal.
      otherwise: the old greedy preference over the reachable set --
        approach minimises arena distance to the reference, retreat
        maximises it -- with shortest path as the tie-break, so a pass or
        retreat still walks the full improving distance and a detour whose
        first step does not improve the arena distance is no longer a
        freeze. Returns (cell matrix with slot i updated, AP loss [B],
        MP spend [B], MP-keep flag [B]).

    Tackle (`tackle` dict from `_tackle_prep`, grid boards carrying the
    tackle stats only; server rule LIVE-PROVEN, see the
    TACKLE_STATE_KEYS block): the origin-priced losses shrink the BFS
    budget to `eff_steps = MP - MP_loss` (0 on rejection, which also
    zeroes both losses) -- movement reachability is still this same
    unit-cost BFS, only the budget changes, so the legacy loop below
    serves both channels bit-for-bit (`tackle=None` untouched). On an
    actual departure the walk sites deduct AP_loss and book
    MP spend = MP_loss + steps actually walked (server rows 127+129;
    at requested == MP that is the whole bar), keeping any remainder;
    on a rejection or a start-cell landing nothing is debited and the
    MP-keep flag tells the caller to leave the bar alone. A dest-cell
    landing beyond `eff_steps` keeps the legacy scored fallback within
    the effective budget (the BFS retains no parent path to truncate
    along -- deviation, dest+tackle only)."""
    arena = ctx["arena"]
    batch, n = cell.shape
    rows = jnp.arange(batch)
    cand = jnp.broadcast_to(jnp.arange(560)[None, :], (batch, 560))
    batch_idx = jnp.broadcast_to(rows[:, None], cand.shape)
    start = cell[:, i]
    start_clip = jnp.clip(start, 0, 559)
    other = alive & (jnp.arange(n)[None, :] != i) & (cell >= 0)
    _inv_i = _invis_to(invis_rounds, team, i) if team is not None else None
    if _inv_i is not None:
        # Invisible enemies of the mover hold no occupation (client
        # removeActorOccupation): the BFS walks through their cells;
        # invisible teammates still block, as on the client.
        other = other & ~_inv_i
    if carried_by is not None:
        # Carried actors share the carrier's cell and are invisible to
        # occupancy (client getFighterByCellId skips carried fighters).
        other = other & (carried_by < 0)
    occ = jnp.any(other[:, None, :]
                  & (cand[:, :, None] == jnp.clip(cell, 0, 559)[:, None, :]),
                  axis=2)
    p = ctx["nstack"].shape[0]
    neigh = jnp.take(ctx["nstack"].reshape(-1, 4),
                     jnp.clip(arena, 0, p - 1)[:, None] * 560 + cand, axis=0)
    reach = jnp.full((batch, 560), 999, dtype=jnp.int32)
    reach = at(reach)[rows, start_clip].set(
        jnp.where(start >= 0, 0, reach[rows, start_clip]))
    frontier = (cand == start_clip[:, None]) & (start >= 0)[:, None]
    nb_clip = jnp.clip(neigh, 0, 559)
    flat_idx = batch_idx[:, :, None] * 560 + nb_clip
    # One unit-cost BFS serves both channels: tackle only replaces the
    # per-row budget with the post-loss effective steps (its loss is
    # origin-priced and constant per mover, so no node-valued remainder
    # tracking is needed -- every path to a cell pays the same loss).
    eff_budget = (budget_steps if tackle is None else tackle["eff_steps"])
    for step_no in range(1, _GRID_MAX_STEPS + 1):
        reach_nb = jnp.take(reach.reshape(-1), flat_idx, mode="clip")
        occ_nb = jnp.take(occ.reshape(-1), flat_idx, mode="clip")
        valid = (frontier[:, :, None] & (step_no <= eff_budget)[:, None, None]
                 & (neigh >= 0) & ~occ_nb & (reach_nb >= 999))
        hit = jnp.zeros((batch, 560), dtype=jnp.int32)
        for k in range(4):
            hit = at(hit)[batch_idx, nb_clip[:, :, k]].add(
                valid[:, :, k].astype(jnp.int32))
        new_frontier = hit > 0
        reach = jnp.where(new_frontier, step_no, reach)
        frontier = new_frontier
    reachable = reach < 999
    arena_b = jnp.broadcast_to(arena[:, None], cand.shape)
    dist_ref = _grid_pair(ctx, arena_b, cand, ref_cell[:, None]).astype(jnp.int32)
    legal = _grid_legality(ctx, arena_b, cand, ref_cell[:, None], rmin, rmax, f,
                           cell=cell, alive=alive, caster_idx=i,
                           target_idx=ref_idx, invis_to=_inv_i)
    safe_dist = jnp.clip(dist_ref, 0, 999)
    legal_reach = reachable & legal
    has_legal = jnp.any(legal_reach, axis=1)
    snap_score = reach.astype(jnp.int32) * 10000 + safe_dist
    greedy_score = jnp.where(approach[:, None],
                             safe_dist * 100 + reach,
                             -safe_dist * 100 + reach)
    big = 2000000000
    score = jnp.where((snap & has_legal)[:, None],
                      jnp.where(legal_reach, snap_score, big),
                      jnp.where(reachable, greedy_score, big))
    # Score ties imply equal BFS depth on both branches (reach carries
    # the dominant / tie-break term), and the tackle loss is constant
    # per mover, so the old (rem_mp, rem_ap) tie-break collapses to the
    # legacy argmin -- kept for both channels.
    best = jnp.argmin(score, axis=1)
    chosen = cand[rows, best]
    if dest_cell is not None:
        # S5 dest landing: the NN's chosen cell wins whenever the BFS
        # above reached it within budget through walkable unoccupied
        # cells (`reach < 999` is exactly that set, budget-bounded).
        # `dest_on` is the caller's gate (acting, not carried, on a
        # grid row, dest valid and != start). Rows whose dest is out
        # of reach keep the plain legacy gate below (`applies` is the
        # unmodified legacy direction gate): an unreachable dest on a
        # hold row must stay put, not take a scored walk.
        reach_dest = jnp.take_along_axis(
            reach, jnp.clip(dest_cell, 0, 559)[:, None], axis=1)[:, 0]
        ok = dest_on & (dest_cell >= 0) & (reach_dest < 999)
        chosen = jnp.where(ok, dest_cell, chosen)
        applies = applies | ok
    if tackle is None:
        ap_loss = jnp.zeros((batch,), dtype=jnp.float32)
        mp_spend = jnp.zeros((batch,), dtype=jnp.float32)
        mp_keep = jnp.zeros((batch,), dtype=bool)
    else:
        # Tackle books only on an actual voluntary departure from the
        # origin (landing != start, reached): AP_loss in full, MP spend
        # = MP_loss + steps actually walked (`reach` depth of the
        # landing -- server rows 127 loss + 129 use; the req=1 proven
        # variant debits 2+1=3, trials3). A rejection, a start-cell
        # (snap/hold) landing or an unreached dest books nothing. The
        # MP-keep flag (tackled departure OR rejection) tells the walk
        # sites to book `mp - mp_spend` instead of the legacy
        # whole-bar spend, preserving any remainder; untackled
        # departures keep the legacy spend bit-for-bit.
        final_cell = jnp.where(applies, chosen, start)
        steps_walked = jnp.take_along_axis(
            reach, jnp.clip(final_cell, 0, 559)[:, None], axis=1)[:, 0]
        departed = (applies & (final_cell >= 0) & (final_cell != start)
                    & (steps_walked < 999))
        tackled = departed & ((tackle["mp_loss"] + tackle["ap_loss"]) > 0.0)
        ap_loss = jnp.where(departed, tackle["ap_loss"], 0.0)
        mp_spend = jnp.where(departed,
                             tackle["mp_loss"]
                             + steps_walked.astype(jnp.float32), 0.0)
        mp_keep = tackled | (applies & tackle["rejected"])
    return (at(cell)[:, i].set(jnp.where(applies, chosen, start)),
            ap_loss, mp_spend, mp_keep)


def _grid_move(ctx, cell, dist, i, tgt, alive, team, direction, budget,
               act, real, use_ref, f, cfg, carried_by=None, dest_cell=None,
               tackle_block=None, tackle_evade=None, ap_now=None,
               invis_rounds=None, actor_state=None):
    """One grid walk (wave-1 movement rule): cells move on the arena graph,
    then every grid row's pairwise matrix is re-gathered from cells -- no
    delta maintenance in grid mode. Destination-cell move actions are
    wave 2; the move head (-1/0/+1) is unchanged.

    S5: `dest_cell` is the actor's ABSOLUTE destination cell decoded
    from the raw dest action against the pre-walk cell (callers own
    the relative->absolute translation). When it is valid, != the
    start cell and BFS-reachable within budget, the walk lands there
    exactly (move head direction ignored on those rows); every other
    row takes the legacy scored landing bit for bit. dest == start
    reads as "no destination instruction" so hold/heuristic rows keep
    the legacy direction walk."""
    rows = jnp.arange(cell.shape[0])
    enemy = alive & (team != team[:, i][:, None])
    masked = jnp.where(enemy, dist[:, i, :], 1.0e9)
    nearest_idx = jnp.argmin(masked, axis=1).astype(jnp.int32)
    ref_idx = jnp.where(use_ref, nearest_idx, tgt)
    ref_cell = cell[rows, ref_idx]
    applies = (ctx["row_valid"] & act & (cell[:, i] >= 0) & (ref_cell >= 0)
               & (direction != 0.0))
    dest_on = None
    if dest_cell is not None:
        # Gate only; the walk gate itself stays the legacy `applies`
        # plus (inside `_grid_exact_move`) dest rows whose dest the
        # BFS actually reached -- see there.
        dest_on = (ctx["row_valid"] & act & (cell[:, i] >= 0)
                   & (dest_cell >= 0) & (dest_cell != cell[:, i]))
    steps = jnp.clip(jnp.floor(budget), 0, _GRID_MAX_STEPS).astype(jnp.int32)
    approach = direction < 0.0
    # Exact snap: approach-to-cast rows search every reachable cell for a
    # fully legal landing (range band incl. fixed r == band, alignment,
    # dynamic LoS); the start cell is in the search at path length 0, so an
    # already-legal caster does not move. See _grid_exact_move.
    snap_legal = applies & real & ~use_ref & approach
    # Tackle is charged on walking only (forced displacement via slide /
    # teleport / swap / carry / throw never reaches this helper -- REPORT
    # 2.4/U-T4). Both stats must be carried for the channel to exist;
    # either one absent is the legacy unit-cost walk, bit for bit.
    tackle = None
    if tackle_block is not None and tackle_evade is not None:
        tackle = _tackle_prep(ctx, cell, i, alive, team, carried_by,
                              invis_rounds, tackle_block, tackle_evade,
                              ap_now, mp_now=budget,
                              actor_state=actor_state)
    moved, ap_loss, mp_spend, mp_keep = _grid_exact_move(
        ctx, cell, i, ref_cell, ref_idx, alive, applies, approach, steps,
        snap_legal, f, f["rmin"], f["rmax"], carried_by=carried_by,
        dest_cell=dest_cell, dest_on=dest_on, invis_rounds=invis_rounds,
        team=team, tackle=tackle)
    # `_grid_exact_move` already returned the start cell on rows where
    # neither the legacy gate nor a reached dest applied, so admitting
    # dest_on rows here cannot resurrect a scored walk.
    applies_out = applies if dest_on is None else (applies | dest_on)
    moved = jnp.where(applies_out[:, None], moved, cell)
    dist = _grid_recompute_dist(ctx, moved, dist, cfg)
    # AP loss / MP spend are already gated on the walk actually
    # applying inside `_grid_exact_move`; zero them on rows this
    # wrapper masked back out.
    ap_loss = jnp.where(applies_out, ap_loss, 0.0)
    mp_spend = jnp.where(applies_out, mp_spend, 0.0)
    mp_keep = applies_out & mp_keep
    return moved, dist, ap_loss, mp_spend, mp_keep


def _collision_pay(caster_level, push_bonus, push_reduction, force, chain_index):
    """Client slide-collision damage for one victim (script.js:86688,
    truncated at :86980): `trunc(max(0, (level/2 + pushBonus -
    pushReduction + 32) * force / 2^(2+chain_index)))`. `force` is the
    blocked residual push distance (weighted untravelled budget, see
    `_grid_slide`); `chain_index` is 0 for the primary victim, 1, 2, ...
    per secondary entity in encounter order. No element resistance and
    no shield absorption: PUSH damage rides no element in the preview,
    and the server shield split is unverified (REPORT.md s3), so the
    full formula amount books to HP (and erodes by that amount)."""
    base = caster_level / 2.0 + push_bonus - push_reduction + 32.0
    denom = jnp.power(2.0, 2.0 + chain_index)
    return jnp.trunc(jnp.maximum(base * force / denom, 0.0))


def _apply_grid_collision(hp, shield, res, rows, tgt, collided, team=None,
                          res_base=None):
    """Flat LEGACY slide-collision damage (boards with no actor `level`
    state) to the pushed/slid actor, once per slide:
    _GRID_COLLISION_DAMAGE neutral through the victim's neutral resistance
    (S1 floor at power 0, then the shield pool, exactly like a normal hit
    -- see the constant's declaration for its source; the magnitude stays
    the flat-50 placeholder, the client collision formula is a separate
    task). The player resist cap applies when `team` is given (team-0
    victims cap at 35%, w49-damageorder). Level-carrying boards pay
    `_collision_pay` instead. `shield` is None on boards
    without the shield table. Returns (hp, shield, pay_base): `pay_base`
    is the same flat pay priced against BASE resist (`res_base`) through
    the same staged factors (w49-erosiontouch), for erosion booking."""
    neutral_resist = _element_resist(
        res, tgt, jnp.zeros((hp.shape[0],), dtype=jnp.int32))
    if team is not None:
        neutral_resist = _cap_player_resist(
            neutral_resist, _gather_target(team, tgt) == 0)
    pay = jnp.where(collided,
                    jnp.maximum(_dmg_final(
                                    _dmg_powered(_GRID_COLLISION_DAMAGE, 0.0),
                                    0.0, neutral_resist),
                                0.0),
                    0.0)
    # Touch erosion booking (w49-erosiontouch): the same flat pay priced
    # against BASE resist (`res_base`, the raw `res` state) when handed
    # in, else the payout itself. Pre-shield by construction.
    if res_base is not None:
        base_neutral = _element_resist(
            res_base, tgt, jnp.zeros((hp.shape[0],), dtype=jnp.int32))
        if team is not None:
            base_neutral = _cap_player_resist(
                base_neutral, _gather_target(team, tgt) == 0)
        pay_base = jnp.where(collided,
                             jnp.maximum(_dmg_final(
                                             _dmg_powered(
                                                 _GRID_COLLISION_DAMAGE, 0.0),
                                             0.0, base_neutral),
                                         0.0),
                             0.0)
    else:
        pay_base = pay
    hp = at(hp)[rows, tgt].add(-pay)
    if shield is not None:
        s_abs = jnp.minimum(pay, shield[rows, tgt])
        hp = at(hp)[rows, tgt].add(s_abs)
        shield = at(shield)[rows, tgt].set(shield[rows, tgt] - s_abs)
    return hp, shield, pay_base


def _grid_slide(ctx, cell, i, tgt, push, landed, alive, team=None,
                invis_rounds=None, chain=False, zones=None):
    """Push/pull on the arena: slide the victim cell-by-cell along the sign
    of the caster->victim point line (reversed for pull), stopping at the
    first off-lattice, unwalkable, occupied-by-living, or caster cell.
    Returns (new cell, collided, force, chain_slots, chain_filled,
    chain_forces): `collided` is True exactly when the slide was stopped
    early by such a cell before its step budget ran out (a wall, a living
    actor, or the caster) -- the legacy collision stop.
    `force` [B] is the blocked residual push distance for the client
    collision formula: the step budget minus the weighted distance
    actually travelled (weight 2 per diagonal step, 1 orthogonal --
    script.js:88513 `w`), floored at 0, so a slide that spends its whole
    budget pays no formula damage. `chain_*` describe secondary victims
    in first-displacement encounter order ([B, N] slots / filled mask /
    per-victim residual forces; primary is chain_index 0, secondaries
    1, 2, ... -- script.js:88523,88542).

    `chain=True` (boards carrying actor `level` state) additionally
    train-pushes movable actors (script.js:88508,88532-42): when the
    next cell is occupied, the contiguous train ahead of the victim is
    shifted one cell if the cell beyond the train is free, recording
    each newly displaced actor as a chain victim. Documented v1
    limits: every living actor is movable (no isMovableEntity flag is
    carried); a chain victim's residual is its own untravelled budget
    (the client decrements every pushed entity by the primary's free
    displacement instead, :88554-56); chain landings stamp no prev_cell
    and fire no trap checks (callers fire traps for the primary victim
    and sync riders only).
    `chain=False` is the pre-fidelity slide (the collision damage
    caller falls back to the flat legacy base on those boards), with
    the trapchain mark stop below.

    In-slide mark stop (trapchain §5, client `hasPathAMark` :88558-70):
    when `zones` is carried, every ENTERED cell is checked for trap /
    wall-valid bomb marks (`_zone_entry_mark`); the slide stops ON the
    first mark cell in both paths, remaining force is consumed
    (`collided` stays False and the primary residual `force` is zeroed,
    so no collision damage -- client zeroes push force at the mark
    :88524), and the caller's landing entry-fire consumes the marks
    there. Chain residuals keep the v1 formula above (the mark stop
    zeroes the primary's residual only). Pull shares this helper
    (`push < 0` reverses the direction), so pull breaks on the mark
    cell too (client :88473-75). Glyph cells never stop a slide.
    Voluntary walks do NOT route here (env U2 unchanged). `zones=None`
    keeps the final-cell-only behaviour."""
    rows = jnp.arange(cell.shape[0])
    arena = ctx["arena"]
    caster_cell = cell[:, i]
    victim_cell = cell[rows, tgt]
    applies = (ctx["row_valid"] & landed & (caster_cell >= 0)
               & (victim_cell >= 0) & (jnp.abs(push) > 0.0))
    cx = _POINTS_XP[jnp.clip(caster_cell, 0, 559), 0]
    cy = _POINTS_XP[jnp.clip(caster_cell, 0, 559), 1]
    vx = _POINTS_XP[jnp.clip(victim_cell, 0, 559), 0]
    vy = _POINTS_XP[jnp.clip(victim_cell, 0, 559), 1]
    dirx = jnp.sign(vx - cx) * jnp.where(push < 0.0, -1, 1)
    diry = jnp.sign(vy - cy) * jnp.where(push < 0.0, -1, 1)
    steps = jnp.clip(jnp.floor(jnp.abs(push)), 0, _GRID_MAX_PUSH).astype(jnp.int32)
    look_flat = _POINT_LOOKUP_XP.reshape(-1)
    batch, n = cell.shape
    empty_chain = (jnp.zeros((batch, n), dtype=jnp.int32),
                   jnp.zeros((batch, n), dtype=bool),
                   jnp.zeros((batch, n), dtype=jnp.float32))
    _occ_alive = alive
    if team is not None and invis_rounds is not None:
        # Actors invisible to the caster hold no occupation: a slide
        # passes through their cells without colliding and they never
        # enter a chain train (an invisible teammate of the caster
        # still stops it -- `_invis_to` is viewer-relative).
        _occ_alive = _occ_alive & ~_invis_to(invis_rounds, team, i)
    if not chain:
        cur = victim_cell
        curx, cury = vx, vy
        collided = jnp.zeros((cell.shape[0],), dtype=bool)
        stopped = jnp.zeros((cell.shape[0],), dtype=bool)
        for step_no in range(_GRID_MAX_PUSH):
            nx, ny = curx + dirx, cury + diry
            ix, iy = nx - _POINT_MIN_XY[0], ny - _POINT_MIN_XY[1]
            inb = ((ix >= 0) & (ix < _grid_arenas.POINT_W)
                   & (iy >= 0) & (iy < _grid_arenas.POINT_H))
            nxt = jnp.take(look_flat, jnp.clip(ix * _grid_arenas.POINT_H
                                                + iy, 0, look_flat.shape[0] - 1))
            p = ctx["wstack"].shape[0]
            walk = jnp.take(ctx["wstack"].reshape(-1),
                            jnp.clip(arena, 0, p - 1) * 560 + jnp.clip(nxt, 0, 559))
            occ = jnp.any(_occ_alive & (jnp.arange(cell.shape[1])[None, :] != tgt[:, None])
                          & (cell == nxt[:, None]), axis=1)
            valid = (applies & (step_no < steps) & inb & (nxt >= 0) & walk
                     & (nxt != caster_cell) & ~occ & ~stopped)
            if zones is not None:
                mark_hit = valid & _zone_entry_mark(zones, nxt)
            else:
                mark_hit = jnp.zeros_like(valid)
            collided = collided | (applies & (step_no < steps) & ~valid
                                   & ~stopped)
            stopped = stopped | mark_hit
            cur = jnp.where(valid, nxt, cur)
            curx = jnp.where(valid, nx, curx)
            cury = jnp.where(valid, ny, cury)
        new_cell = at(cell)[rows, tgt].set(jnp.where(applies, cur, victim_cell))
        force = jnp.zeros((batch,), dtype=jnp.float32)
        return new_cell, collided, force, *empty_chain

    idxs = jnp.arange(n)
    p = ctx["wstack"].shape[0]

    def _cell_at(px, py):
        ix, iy = px - _POINT_MIN_XY[0], py - _POINT_MIN_XY[1]
        inb = ((ix >= 0) & (ix < _grid_arenas.POINT_W)
               & (iy >= 0) & (iy < _grid_arenas.POINT_H))
        cc = jnp.take(look_flat, jnp.clip(ix * _grid_arenas.POINT_H + iy,
                                          0, look_flat.shape[0] - 1))
        walk = jnp.take(ctx["wstack"].reshape(-1),
                        jnp.clip(arena, 0, p - 1) * 560 + jnp.clip(cc, 0, 559))
        return cc, inb, walk

    def _occupant(work, at_cell):
        mask = (_occ_alive & (work == at_cell[:, None])
                & (idxs[None, :] != tgt[:, None]) & (idxs[None, :] != i))
        return (jnp.argmax(mask.astype(jnp.int32), axis=1).astype(jnp.int32),
                jnp.any(mask, axis=1))

    w_step = jnp.where((dirx != 0) & (diry != 0), 2.0, 1.0)
    work = cell
    curx, cury = vx, vy
    collided = jnp.zeros((batch,), dtype=bool)
    stopped = jnp.zeros((batch,), dtype=bool)
    travelled = jnp.zeros((batch,), dtype=jnp.float32)
    victim_travel = jnp.zeros((batch, n), dtype=jnp.float32)
    ch_slots = jnp.zeros((batch, n), dtype=jnp.int32)
    ch_filled = jnp.zeros((batch, n), dtype=bool)
    ch_seen = jnp.zeros((batch, n), dtype=bool)
    ch_count = jnp.zeros((batch,), dtype=jnp.int32)
    for step_no in range(_GRID_MAX_PUSH):
        attain = applies & (step_no < steps) & ~stopped
        nx, ny = curx + dirx, cury + diry
        nxt, _inb_n, _walk_n = _cell_at(nx, ny)
        # Contiguous train ahead of the victim from the next point on:
        # slots/cells per depth, the depth count, and the first free
        # point beyond the train (the shift destination front run).
        train_slots = jnp.zeros((batch, n), dtype=jnp.int32)
        train_cells = jnp.full((batch, n), -1, dtype=jnp.int32)
        depth = jnp.zeros((batch,), dtype=jnp.int32)
        ray_active = jnp.ones((batch,), dtype=bool)
        rayx, rayy = nx, ny
        frontx, fronty = nx, ny
        for d in range(n):
            ray_cell, _inb_r, _walk_r = _cell_at(rayx, rayy)
            slot_d, occ_d = _occupant(work, ray_cell)
            filled_d = ray_active & occ_d
            train_slots = at(train_slots)[:, d].set(
                jnp.where(filled_d, slot_d, train_slots[:, d]))
            train_cells = at(train_cells)[:, d].set(
                jnp.where(filled_d, ray_cell, train_cells[:, d]))
            depth = depth + filled_d.astype(jnp.int32)
            frontx = jnp.where(filled_d, rayx + dirx, frontx)
            fronty = jnp.where(filled_d, rayy + diry, fronty)
            rayx = jnp.where(filled_d, rayx + dirx, rayx)
            rayy = jnp.where(filled_d, rayy + diry, rayy)
            ray_active = filled_d
        front_cell, front_inb, front_walk = _cell_at(frontx, fronty)
        front_valid = (front_inb & (front_cell >= 0) & front_walk
                       & (front_cell != caster_cell))
        can = attain & front_valid
        collided = collided | (attain & ~front_valid)
        # Record newly displaced train members nearest-first (encounter
        # order = chain_index order), then shift the train front-first.
        for d in range(n):
            m_d = can & (d < depth)
            slot_d = train_slots[:, d]
            is_new = m_d & ~ch_seen[rows, slot_d]
            ch_slots = at(ch_slots)[rows, ch_count].set(jnp.where(
                is_new, slot_d, ch_slots[rows, ch_count]))
            ch_filled = at(ch_filled)[rows, ch_count].set(jnp.where(
                is_new, True, ch_filled[rows, ch_count]))
            ch_seen = at(ch_seen)[rows, slot_d].set(jnp.where(
                m_d, True, ch_seen[rows, slot_d]))
            ch_count = ch_count + is_new.astype(jnp.int32)
        for d in reversed(range(n)):
            m_d = can & (d < depth)
            slot_d = train_slots[:, d]
            nxt_d = train_cells[:, d + 1] if d + 1 < n else train_cells[:, d]
            dest_d = jnp.where(d == depth - 1, front_cell, nxt_d)
            work = at(work)[rows, slot_d].set(jnp.where(
                m_d, dest_d, work[rows, slot_d]))
            victim_travel = at(victim_travel)[rows, slot_d].add(jnp.where(
                m_d, w_step, 0.0))
        work = at(work)[rows, tgt].set(jnp.where(can, nxt, work[rows, tgt]))
        curx = jnp.where(can, nx, curx)
        cury = jnp.where(can, ny, cury)
        travelled = travelled + jnp.where(can, w_step, 0.0)
        if zones is not None:
            stopped = stopped | (can & _zone_entry_mark(zones, nxt))
    steps_f = steps.astype(jnp.float32)
    force = jnp.where(applies & ~stopped,
                      jnp.maximum(steps_f - travelled, 0.0), 0.0)
    slot_travel = jnp.take_along_axis(victim_travel, ch_slots, axis=1)
    ch_forces = jnp.where(ch_filled,
                          jnp.maximum(steps_f[:, None] - slot_travel, 0.0), 0.0)
    return work, collided, force, ch_slots, ch_filled, ch_forces


def _grid_walkable_dest(ctx, dest):
    """Lattice+walkable validity for a [B] destination cell (the _grid_slide
    walk-gather pattern, plus the dest range guard history/ref cells need)."""
    p = ctx["wstack"].shape[0]
    walk = jnp.take(ctx["wstack"].reshape(-1),
                    jnp.clip(ctx["arena"], 0, p - 1) * 560
                    + jnp.clip(dest, 0, 559))
    return (ctx["row_valid"] & (dest >= 0) & (dest < 560)
            & walk.astype(bool))


def _grid_mirror_cell(ctx, mover_cell, center_cell):
    """Cell at 2*center_pt - mover_pt (client getCellBySymmetry) and its
    validity: in-bounds, on the 560-cell lattice, and walkable. Off-lattice
    reads -1 (the client's undefined lookup feeding a false walk gate)."""
    mx = _POINTS_XP[jnp.clip(mover_cell, 0, 559), 0]
    my = _POINTS_XP[jnp.clip(mover_cell, 0, 559), 1]
    cx = _POINTS_XP[jnp.clip(center_cell, 0, 559), 0]
    cy = _POINTS_XP[jnp.clip(center_cell, 0, 559), 1]
    ix, iy = (2 * cx - mx) - _POINT_MIN_XY[0], (2 * cy - my) - _POINT_MIN_XY[1]
    inb = ((ix >= 0) & (ix < _grid_arenas.POINT_W)
           & (iy >= 0) & (iy < _grid_arenas.POINT_H))
    look_flat = _POINT_LOOKUP_XP.reshape(-1)
    dest = jnp.take(look_flat, jnp.clip(ix * _grid_arenas.POINT_H + iy,
                                        0, look_flat.shape[0] - 1))
    valid = (inb & (dest >= 0) & (mover_cell >= 0) & (center_cell >= 0)
             & _grid_walkable_dest(ctx, dest))
    return dest, valid


def _grid_occupant(cell, alive, carried_by, dest, *exclude, invis_to=None):
    """First living, non-carried actor standing on `dest` [B], as (slot,
    found): argmax over the masked occupancy row (slide precedent), with
    per-row excluded slots (scalar int or [B] array). Carried actors are
    invisible -- the carrier is the occupant of the shared cell.
    `invis_to` [B, N] (see `_invis_to`) additionally drops actors
    invisible to the landing actor; None keeps the legacy read."""
    batch, n = cell.shape
    idx = jnp.arange(n)[None, :]
    mask = (alive & (carried_by < 0) & (cell == dest[:, None])
            & (cell >= 0) & (dest[:, None] >= 0))
    if invis_to is not None:
        mask = mask & ~invis_to
    for ex in exclude:
        ex_arr = jnp.asarray(ex)
        if ex_arr.ndim == 0:
            mask = mask & (idx != ex_arr)
        else:
            mask = mask & (idx != ex_arr[:, None])
    found = jnp.any(mask, axis=1)
    occ = jnp.argmax(mask.astype(jnp.int32), axis=1).astype(jnp.int32)
    return occ, found


def _grid_sync_carried(cell, carried_by):
    """Carried actors follow their carrier's cell (client setCellPosition
    propagation): every slot with carried_by >= 0 takes its carrier's cell.

    G8: iterate to a fixpoint (bounded by the actor count, rows freeze
    once their cells stop changing) -- a single gather leaves a
    carrier-of-carrier one level behind per step, because the inner
    carrier's own cell is only updated by this same sync."""
    rows = jnp.arange(cell.shape[0])
    carrier_idx = jnp.clip(carried_by, 0, cell.shape[1] - 1)
    carried = carried_by >= 0
    done = ~jnp.any(carried, axis=1)
    for _ in range(cell.shape[1]):
        carrier_cell = cell[rows, carrier_idx]
        nxt = jnp.where(carried, carrier_cell, cell)
        changed = jnp.any(nxt != cell, axis=1)
        cell = jnp.where(done[:, None], cell, nxt)
        done = done | ~changed
    return cell


def _grid_teleport_apply(ctx, cell, prev_cell, turn_start_cell, carried_by,
                         i, tgt, f, legal, alive, dest_row, team=None,
                         invis_rounds=None):
    """One cast's positional arms (swap -> teleport kind -> carry -> throw),
    threaded over the four grid arrays. Gate is `legal` (not `landed`):
    ally-masked teleport/swap rows must fire. `dest_row` is the S5 dest
    action for caster i ([B] cell or None pre-S5); `moved` [B] reports any
    cell write so callers re-gather dist. No dist writes here.

    Occupied rules (client preview, SPECADD s3): kind1/kind6 occupied dest
    is a clean no-move (no swap, no push); kinds 2/3/4/5 displace a
    teleportable occupant to the mover's origin, and env v1 treats every
    living actor as teleportable (no NOTELEPORT state priced yet).
    """
    rows = jnp.arange(cell.shape[0])
    base = (ctx["row_valid"] & legal & (cell[:, i] >= 0)
            & (cell[rows, tgt] >= 0))
    moved = jnp.zeros((cell.shape[0],), dtype=bool)

    # Swap (effect 8): exchange caster/target cells, both prevs stamped.
    swap_on = base & (f["swap"] > 0.0)
    oi0, ot0 = cell[:, i], cell[rows, tgt]
    cell = at(cell)[rows, i].set(jnp.where(swap_on, ot0, oi0))
    cell = at(cell)[rows, tgt].set(jnp.where(swap_on, oi0, ot0))
    prev_cell = at(prev_cell)[rows, i].set(
        jnp.where(swap_on, oi0, prev_cell[rows, i]))
    prev_cell = at(prev_cell)[rows, tgt].set(
        jnp.where(swap_on, ot0, prev_cell[rows, tgt]))
    moved = moved | swap_on

    # Teleport kinds 1-6 (mechanics TELEPORT_KIND_BY_EFFECT).
    kf = f["teleport_kind"]
    is_k1, is_k2, is_k3 = kf == 1.0, kf == 2.0, kf == 3.0
    is_k4, is_k5, is_k6 = kf == 4.0, kf == 5.0, kf == 6.0
    ci, ct = cell[:, i], cell[rows, tgt]
    dest_k2, valid_k2 = _grid_mirror_cell(ctx, ci, ct)
    dest_k3, valid_k3 = _grid_mirror_cell(ctx, ct, ci)
    dest_k4 = prev_cell[rows, tgt]
    valid_k4 = (dest_k4 >= 0) & (dest_k4 < 560)
    dest_k5 = turn_start_cell[rows, tgt]
    valid_k5 = (dest_k5 >= 0) & (dest_k5 < 560)
    ref_i = f["teleport_ref"].astype(jnp.int32)
    dest_k6 = ref_i
    # unverified: effect 2949 (kind6) has no client-bundle branch; the
    # kind1 analogy below (mover = caster, empty+walkable) is a guess --
    # resolve via a recorded 2949 cast decode (SPECADD s9.1).
    valid_k6 = ((ref_i > 0) & _grid_walkable_dest(ctx, ref_i))
    dest_k1 = (dest_row.astype(jnp.int32) if dest_row is not None
               else jnp.full_like(ci, -1))
    valid_k1 = _grid_walkable_dest(ctx, dest_k1)
    dest = dest_k6
    dest = jnp.where(is_k5, dest_k5, dest)
    dest = jnp.where(is_k4, dest_k4, dest)
    dest = jnp.where(is_k3, dest_k3, dest)
    dest = jnp.where(is_k2, dest_k2, dest)
    dest = jnp.where(is_k1, dest_k1, dest)
    valid = valid_k6
    valid = jnp.where(is_k5, valid_k5, valid)
    valid = jnp.where(is_k4, valid_k4, valid)
    valid = jnp.where(is_k3, valid_k3, valid)
    valid = jnp.where(is_k2, valid_k2, valid)
    valid = jnp.where(is_k1, valid_k1, valid)
    mover_is_tgt = is_k3 | is_k4 | is_k5
    mover = jnp.where(mover_is_tgt, tgt, jnp.full_like(tgt, i))
    origin = jnp.where(mover_is_tgt, ct, ci)
    swap_occ = is_k2 | is_k3 | is_k4 | is_k5
    any_kind = is_k1 | is_k2 | is_k3 | is_k4 | is_k5 | is_k6
    # Occupation is viewer-relative to the MOVER (the landing actor):
    # an occupant invisible to the mover does not block or displace.
    _inv_mover = (_invis_to(invis_rounds, team, mover)
                 if team is not None else None)
    occ, occ_found = _grid_occupant(cell, alive, carried_by, dest, mover,
                                    invis_to=_inv_mover)
    applied = base & any_kind & valid & (swap_occ | ~occ_found)
    cell = at(cell)[rows, mover].set(jnp.where(applied, dest, origin))
    # Read after the mover write: when no occupant was found the slot
    # defaults to 0, which may BE the mover -- its cell is then dest, and
    # the guarded displacement write below correctly leaves it there.
    occ_cell = cell[rows, occ]
    displace = applied & occ_found & swap_occ
    cell = at(cell)[rows, occ].set(jnp.where(displace, origin, occ_cell))
    prev_cell = at(prev_cell)[rows, mover].set(
        jnp.where(applied, origin, prev_cell[rows, mover]))
    prev_cell = at(prev_cell)[rows, occ].set(
        jnp.where(displace, occ_cell, prev_cell[rows, occ]))
    # Kind4 land keeps prev := origin (pop approximation); kind5 land resets
    # history exactly like the client's resetCellHistory quirk.
    k5_land = applied & is_k5
    prev_cell = at(prev_cell)[rows, tgt].set(
        jnp.where(k5_land, -1, prev_cell[rows, tgt]))
    turn_start_cell = at(turn_start_cell)[rows, tgt].set(
        jnp.where(k5_land, -1, turn_start_cell[rows, tgt]))
    moved = moved | applied

    # Carry (50): the target rides the caster from this cast on.
    carry_on = base & (f["carry"] > 0.0) & (tgt != i)
    carried_by = at(carried_by)[rows, tgt].set(
        jnp.where(carry_on, i, carried_by[rows, tgt]))
    moved = moved | carry_on

    # Throw (51): place the caster's carried actor at the dest action when
    # present, else drop it in place on the carrier's cell. An occupied or
    # unwalkable landing fizzles with carried state unchanged (v1;
    # server-side unverified, SPECADD s9.2). No slide, no collision damage.
    match = (carried_by == i) & alive & (cell >= 0)
    throw_found = jnp.any(match, axis=1)
    j0 = jnp.argmax(match.astype(jnp.int32), axis=1).astype(jnp.int32)
    j0_cell = cell[rows, j0]
    if dest_row is None:
        landing = j0_cell
    else:
        landing = jnp.where(dest_row >= 0, dest_row.astype(jnp.int32), j0_cell)
    _inv_thrower = (_invis_to(invis_rounds, team, i)
                    if team is not None else None)
    _occ_t, occ_found_t = _grid_occupant(cell, alive, carried_by, landing,
                                         j0, i, invis_to=_inv_thrower)
    throw_ok = (base & (f["throw"] > 0.0) & throw_found
                & (landing >= 0)
                & ((landing == j0_cell) | _grid_walkable_dest(ctx, landing))
                & ~occ_found_t)
    prev_cell = at(prev_cell)[rows, j0].set(
        jnp.where(throw_ok, j0_cell, prev_cell[rows, j0]))
    cell = at(cell)[rows, j0].set(jnp.where(throw_ok, landing, j0_cell))
    carried_by = at(carried_by)[rows, j0].set(
        jnp.where(throw_ok, -1, carried_by[rows, j0]))
    moved = moved | throw_ok

    cell = _grid_sync_carried(cell, carried_by)
    return cell, prev_cell, turn_start_cell, carried_by, moved


_ZONE_CELLS = 560

# Multi-mark cells (trapchain §4): the legacy seven `[B, 560]` arrays
# are slot 0 (earliest placement on the cell, names/shapes unchanged);
# `zone_stack_*` `[B, 560, 3]` carry slots 1-3. Slot rank IS the
# placement sequence on that cell (client marks keyed by markId
# :87864-76; FIFO pile order per Touch guide -- slot order below is
# the firing order). Static cap: 4 marks/cell; a spawn onto a full
# cell is dropped (documented bound, preserves FIFO of the survivors).
_ZONE_FIELDS = 8          # kind/owner/dmg/elem/spell/endturn/rounds/combo
_ZONE_STACK_SLOTS = 3
_ZONE_TOTAL_SLOTS = 1 + _ZONE_STACK_SLOTS

# Bomb vocabulary (trapchain §3, client script.js): MARK_TO_BOMB
# :66843-47, BOMB_ZONE_SIZE=2 :66883 (Manhattan proximity link),
# WALL_MAX_SIZE=7 :66884 (wall-pair ray reach).
_BOMB_MARK_TO_GENERIC = {2825: 3112, 2829: 3113, 2833: 3114}
_BOMB_GENERICS = (3112, 3113, 3114)
_BOMB_ZONE_SIZE = 2
_BOMB_WALL_MAX = 7
# Static unroll bound for chain closure generations. One generation
# is one full client wave (`a` proximity + `c` full-ray expansion
# from every visited bomb); the client recursion is unbounded but
# visited-guarded, so chains needing >16 hop-generations truncate
# (documented env bound; real chains are a handful of bombs).
_BOMB_CHAIN_GENERATIONS = 16
# Diagonal directions in point coords (client getNearestCellInDirection
# :66645-72): SE(+1,0) NW(-1,0) SW(0,-1) NE(0,+1). Index: 0 SE, 1 NW,
# 2 SW, 3 NE. Wall axes are (SE,NW) and (SW,NE).
_BOMB_RAY_DIRS = ((1, 0), (-1, 0), (0, -1), (0, 1))
_BOMB_RAY7_XP = jnp.asarray(
    [[[_grid_arenas.POINT_OF.get(
        (int(_grid_arenas.POINTS[c][0]) + _BOMB_RAY_DIRS[d][0] * (k + 1),
         int(_grid_arenas.POINTS[c][1]) + _BOMB_RAY_DIRS[d][1] * (k + 1)), -1)
       for d in range(4)] for k in range(_BOMB_WALL_MAX)]
     for c in range(_ZONE_CELLS)], dtype=jnp.int32)          # [560,7,4]
_BOMB_PROX_OFFSETS_XY = tuple(
    (dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)
    if abs(dx) + abs(dy) <= _BOMB_ZONE_SIZE)
_BOMB_PROX_XP = jnp.asarray(
    [[_grid_arenas.POINT_OF.get(
        (int(_grid_arenas.POINTS[c][0]) + dx,
         int(_grid_arenas.POINTS[c][1]) + dy), -1)
      for (dx, dy) in _BOMB_PROX_OFFSETS_XY]
     for c in range(_ZONE_CELLS)], dtype=jnp.int32)          # [560,13]


# Zone entity state `[B, 560]` per cell, slot 0 (see initial_state);
# slots 1-3 live in the `zone_stack_*` arrays (see _ZONE_FIELDS).
# The helpers below thread the sixteen arrays as one tuple:
#   slot0: kind/owner/dmg/elem/spell/endturn/rounds/combo ([B,560])
#   stack: kind/owner/dmg/elem/spell/endturn/rounds/combo ([B,560,3])
#   kind     0 none, 1 trap, 2 glyph, 3 bomb (kinds 4/5 unwired)
#   owner    caster actor slot (-1 on an empty cell); zones persist
#            after the owner's death -- pricing reads the owner's
#            (still-carried) power row, nothing clears a cell then.
#   dmg      raw payload EV (`spell_zone_damage`), priced AT TRIGGER
#   elem     payload dominant element (`spell_zone_elem`, 0..4)
#   spell    payload spell id (`spell_zone_spell`)
#   endturn  1 iff the spawn row was effect 402 (`spell_zone_endturn`)
#   rounds   glyphs: placement `spell_zone_duration` verbatim (-1 =
#            permanent, never decrements; 0 floors to 1), spent one
#            per boundary at which the cell actually ticks; traps and
#            bombs: -1 sentinel (armed until triggered/detonated,
#            never round-expires -- bombs are turn-less statics in
#            the client :60221-25, so no fuse/duration tick applies)
#   combo    stored effect-1027 bomb-combo value carried by the mark
#            (client `getComboCoeffBomb` sums diceNum over chain
#            bombs :66193-602); no producer in shipped packs yet
#            (1027 accrual unverified, REPORT §8) -- state-seeded
#            marks carry it, spawn writes 0, absent wiring reads 0.


def _zone_power(power, owner, elem):
    """Owner power (%) for `elem`, owner/elem broadcastable integer
    arrays ([B] or [B, N]); scalar power broadcasts, per-element
    reads the element slot with neutral (0) on the earth slot -- the
    `_power_for` rule for a variable owner slot."""
    owner = owner.astype(jnp.int32)
    b = jnp.arange(power.shape[0])
    bidx = b if owner.ndim == 1 else b[:, None]
    row = power[bidx, jnp.clip(owner, 0, power.shape[1] - 1)]
    if power.ndim == 2:
        return row
    idx = jnp.clip(elem.astype(jnp.int32), 0, row.shape[-1] - 1)
    idx = jnp.where(idx == 0, 1, idx)
    return jnp.take_along_axis(row, idx[..., None], axis=-1)[..., 0]


def _zone_resist(res, occ, elem):
    """Occupant resistance (%) for `elem` at actor slots `occ`
    (same broadcast contract as `_zone_power`)."""
    occ = occ.astype(jnp.int32)
    b = jnp.arange(res.shape[0])
    bidx = b if occ.ndim == 1 else b[:, None]
    row = res[bidx, jnp.clip(occ, 0, res.shape[1] - 1)]
    idx = jnp.clip(elem.astype(jnp.int32), 0, row.shape[-1] - 1)
    return jnp.take_along_axis(row, idx[..., None], axis=-1)[..., 0]


def _zone_rounds_store(kind_f, duration_f):
    """Stored rounds for one spawn: traps and bombs park on the -1
    sentinel (persistent-until-triggered/detonated; no tick path
    decrements them); glyphs keep the placement duration verbatim
    with any negative reading permanent (-1) and 0 floored to a
    single tick (the one shipped duration-0 401 row)."""
    dur = duration_f.astype(jnp.int32)
    glyph = jnp.where(dur < 0, -1, jnp.maximum(dur, 1))
    persist = jnp.full_like(dur, -1)
    return jnp.where((kind_f == 1.0) | (kind_f == 3.0), persist,
                     glyph).astype(jnp.int32)


def _zone_slot(zones, slot):
    """The 8 field arrays of placement slot `slot` (tuple order:
    kind/owner/dmg/elem/spell/endturn/rounds/combo). Slot 0 reads
    the legacy primary arrays; slots 1-3 slice the stack arrays."""
    if slot == 0:
        return zones[:_ZONE_FIELDS]
    return tuple(a[:, :, slot - 1] for a in zones[_ZONE_FIELDS:])


def _zone_put_slot(zones, slot, vals):
    """Zones tuple with slot `slot` replaced by its 8 field arrays."""
    if slot == 0:
        return tuple(vals) + zones[_ZONE_FIELDS:]
    out = list(zones)
    for k, v in enumerate(vals):
        out[_ZONE_FIELDS + k] = at(out[_ZONE_FIELDS + k])[:, :, slot - 1].set(v)
    return tuple(out)


def _zone_stacked(zones):
    """All-slot stacked views [B, 560, 4] of (kind, owner, spell,
    combo) -- the bomb-entity fields every chain/wall consumer reads."""
    kinds, owners, spells, combos = [], [], [], []
    for s in range(_ZONE_TOTAL_SLOTS):
        f = _zone_slot(zones, s)
        kinds.append(f[0]); owners.append(f[1]); spells.append(f[4])
        combos.append(f[7])
    return (jnp.stack(kinds, axis=2), jnp.stack(owners, axis=2),
            jnp.stack(spells, axis=2), jnp.stack(combos, axis=2))


def _zone_bomb_class(spell):
    """MARK_TO_BOMB generic class index of a bomb mark's spell id:
    2825->3112 (0), 2829->3113 (1), 2833->3114 (2), anything else
    (shipped kind-3 rows price spell 0) -> shared unknown class 3.
    Client equality is on the generic id; classes are equal iff the
    mapped generics are, unknown-spell marks grouping at generic 0."""
    sp = spell.astype(jnp.int32)
    cls = jnp.full(sp.shape, 3, dtype=jnp.int32)
    for idx, mark_spell in enumerate((2825, 2829, 2833)):
        cls = jnp.where(sp == mark_spell, idx, cls)
    return cls


def _zone_clear_mask(zones, slot, mask2d):
    """Zero slot `slot`'s eight fields at every cell where the
    [B, 560] `mask2d` holds (kind 0 / owner -1 / rest 0)."""
    vals = _zone_slot(zones, slot)
    empty = (jnp.zeros_like(vals[0]), jnp.full_like(vals[1], -1),
             jnp.zeros_like(vals[2]), jnp.zeros_like(vals[3]),
             jnp.zeros_like(vals[4]), jnp.zeros_like(vals[5]),
             jnp.zeros_like(vals[6]), jnp.zeros_like(vals[7]))
    zones = _zone_put_slot(
        zones, slot,
        tuple(jnp.where(mask2d, e, v) for v, e in zip(vals, empty)))
    return zones


def _zone_clear_cells(zones, rows, cells_idx, mask, slot=0):
    """Zero slot `slot`'s eight arrays at `cells_idx` [B] where `mask`.
    Slot 0 keeps the legacy field-by-field writes (bit-identical)."""
    vals = _zone_slot(zones, slot)
    cellsafe = jnp.clip(cells_idx, 0, _ZONE_CELLS - 1)
    cleared = []
    for fld, arr in enumerate(vals):
        empty = -1 if fld == 1 else 0
        cleared.append(at(arr)[rows, cellsafe].set(
            jnp.where(mask, empty, arr[rows, cellsafe])))
    return _zone_put_slot(zones, slot, cleared)


def _zone_bomb_wall(zones, slot, cell):
    """Wall resolution for the bomb mark in `slot` on `cell` [B]
    (client `getBombFromWall` :66125-44 / `doesBombMarkStillExist`
    :66144-63, adapted: env bomb marks are the bomb entities, so a
    ray "bomb actor" is a matching bomb mark -- same owner (the
    summoner) and same MARK_TO_BOMB generic class -- within
    _BOMB_WALL_MAX steps along the ray). Returns (exists,
    start_cell, start_slot, owner, cls) [B] each: the wall bomb is
    the first matching bomb on the SE ray when the SE+NW axis pair
    exists, else the first on the SW ray when SW+NE exists. Rays
    scan k=1..7 and return the FIRST match (client helper `a`)."""
    batch = cell.shape[0]
    rows = jnp.arange(batch)
    cellsafe = jnp.clip(cell, 0, _ZONE_CELLS - 1)
    f = _zone_slot(zones, slot)
    kind_at = f[0][rows, cellsafe]
    owner_at = f[1][rows, cellsafe]
    cls_at = _zone_bomb_class(f[4][rows, cellsafe])
    is_bomb = (kind_at == 3) & (cell >= 0) & (cell < _ZONE_CELLS)
    kind_all, owner_all, spell_all, _c = _zone_stacked(zones)
    cls_all = _zone_bomb_class(spell_all)
    neigh = _BOMB_RAY7_XP[jnp.clip(cell, 0, 559)]           # [B,7,4]
    # Entity-flat gathers: entity index = cell*4+slot.
    flat_kind = kind_all.reshape(batch, -1)
    flat_owner = owner_all.reshape(batch, -1)
    flat_cls = cls_all.reshape(batch, -1)
    slot_idx = jnp.arange(_ZONE_TOTAL_SLOTS)
    ent_idx = (jnp.clip(neigh, 0, 559)[..., None] * _ZONE_TOTAL_SLOTS
               + slot_idx[None, None, None, :])              # [B,7,4,4]
    offs = (rows[:, None, None, None] * flat_kind.shape[1]
            + ent_idx).reshape(-1)
    g_kind = jnp.take(flat_kind.reshape(-1), offs).reshape(
        batch, _BOMB_WALL_MAX, 4, _ZONE_TOTAL_SLOTS)
    g_owner = jnp.take(flat_owner.reshape(-1), offs).reshape(
        batch, _BOMB_WALL_MAX, 4, _ZONE_TOTAL_SLOTS)
    g_cls = jnp.take(flat_cls.reshape(-1), offs).reshape(
        batch, _BOMB_WALL_MAX, 4, _ZONE_TOTAL_SLOTS)
    match = ((g_kind == 3) & (neigh[..., None] >= 0)
             & (g_owner == owner_at[:, None, None, None])
             & (g_cls == cls_at[:, None, None, None]))       # [B,7,4,4]
    hit_any = jnp.any(match, axis=3)                          # [B,7,4]
    has_dir = jnp.any(hit_any, axis=1)                        # [B,4]
    exists = is_bomb & (((has_dir[:, 0] & has_dir[:, 1]))
                        | (has_dir[:, 2] & has_dir[:, 3]))
    # First matching step/slot per direction (argmax = first True).
    first_k = jnp.argmax(hit_any.astype(jnp.int32), axis=1)   # [B,4]
    first_slot = jnp.argmax(match.astype(jnp.int32), axis=3)  # [B,7,4]
    bidx = jnp.arange(batch)[:, None]
    didx = jnp.arange(4)[None, :]
    start_k = first_k[bidx, didx]
    start_slot_dir = jnp.take_along_axis(
        first_slot, start_k[:, :, None], axis=1)[:, :, 0]     # [B,4]
    start_cell_dir = jnp.take_along_axis(
        neigh, start_k[:, :, None], axis=1)[:, :, 0]          # [B,4]
    use_row = has_dir[:, 0] & has_dir[:, 1]
    start_dir = jnp.where(use_row, 0, 2)
    start_cell = jnp.take_along_axis(
        start_cell_dir, start_dir[:, None], axis=1)[:, 0]
    start_slot = jnp.take_along_axis(
        start_slot_dir, start_dir[:, None], axis=1)[:, 0]
    return exists, start_cell, start_slot, owner_at, cls_at


def _zone_entry_mark(zones, cell):
    """Client `getMarksCell` analogue for slide stops (:88488-99):
    True where `cell` [B] carries any trap mark, or any bomb mark
    whose wall still exists. Glyphs never enter (type filter). No
    team filter at stop time (client attaches marks regardless);
    payment/consumption gates live in `_zone_trap_fire`."""
    batch = cell.shape[0]
    rows = jnp.arange(batch)
    cellsafe = jnp.clip(cell, 0, _ZONE_CELLS - 1)
    valid = (cell >= 0) & (cell < _ZONE_CELLS)
    hit = jnp.zeros((batch,), dtype=bool)
    has_bomb = _maybe_any(_zone_stacked(zones)[0] == 3)
    for s in range(_ZONE_TOTAL_SLOTS):
        f = _zone_slot(zones, s)
        hit = hit | (valid & (f[0][rows, cellsafe] == 1))
        if has_bomb:
            exists, _sc, _ss, _o, _c = _zone_bomb_wall(zones, s, cell)
            hit = hit | exists
    return hit


def _zone_bomb_chain(grid, zones, start_cell, start_slot, summoner):
    """Transitive bomb chain closure (client
    `getChainReactionBomb` :66163-93, adapted to bomb marks as the
    bomb entities). `start_cell`/`start_slot`/`summoner` are [B];
    returns the visited entity mask [B, 560, 4].

    Wave fixed point (each generation = one `a`+`c` expansion):
    proximity -- same-summoner bomb within Manhattan <=2 of any
    visited bomb (`a`, BOMB_ZONE_SIZE); wall-walk -- bomb reachable
    along a point-axis diagonal ray (row = SE/NW, col = SW/NE) from
    any visited bomb where every strictly-intermediate cell is
    passable (arena walkable stack; env analogue of client
    `n(cell)` :66072-75, whose `!(5&flags)` reads the raw map flags
    instead of the combat-walkable bit -- documented divergence)
    or carries a matching bomb mark (same summoner+generic,
    helper `o` :66077-79), searched with the ORIGIN bomb's generic
    (`c` keeps its `l` down the ray; a found bomb re-originates
    rays with its own generic via its own `a` wave, and the
    client's 3-direction branch at a found bomb is subsumed by
    that bomb's all-4-directions `c(-1)` seeding).

    Ray reach per generation is a segmented prefix-min scan in
    point-grid space: with blocked = !(passable|matching) per
    generic class, cell v is ray-reachable from some origin o<v
    on its axis iff incl[o]==excl[v] (no blocked cell strictly
    between), where incl/excl are the inclusive/exclusive blocked
    prefix counts -- computed with running minima of incl over
    origins, both directions, both axes, all classes at once."""
    batch = start_cell.shape[0]
    rows = jnp.arange(batch)
    summoner = summoner.astype(jnp.int32)
    kind_all, owner_all, spell_all, _combo = _zone_stacked(zones)
    cls_all = _zone_bomb_class(spell_all)
    bomb = (kind_all == 3) & (owner_all == summoner[:, None, None])
    if grid is None:
        passable = jnp.ones((batch, _ZONE_CELLS), dtype=bool)
    else:
        p = grid["wstack"].shape[0]
        cand = jnp.arange(_ZONE_CELLS)[None, :]
        passable = jnp.take(
            grid["wstack"].reshape(-1),
            jnp.clip(grid["arena"], 0, p - 1)[:, None] * _ZONE_CELLS
            + cand)                                           # [B,560]
    # match_g[B,cell,class]: a same-summoner bomb mark of that class.
    match_g = jnp.stack(
        [jnp.any(bomb & (cls_all == g), axis=2) for g in range(4)],
        axis=2)
    blocked_g = ~(passable[:, :, None] | match_g)             # [B,560,4]
    # Point-grid blocked per class [B,4,W,H]; off-lattice = blocked.
    lookup_flat = _POINT_LOOKUP_XP.reshape(-1)
    on_lattice = lookup_flat >= 0
    blocked_gc = jnp.transpose(blocked_g, (0, 2, 1))          # [B,4,560]
    blocked_pt = jnp.take(
        blocked_gc, jnp.clip(lookup_flat, 0, _ZONE_CELLS - 1), axis=2)
    blocked_pt = jnp.where(on_lattice[None, None, :], blocked_pt, True)
    _w, _h = _grid_arenas.POINT_W, _grid_arenas.POINT_H
    blocked_pt = blocked_pt.reshape(batch, 4, _w, _h)
    flat_of_cell = ((_POINTS_XP[:, 0] - _POINT_MIN_XY[0]) * _h
                    + (_POINTS_XP[:, 1] - _POINT_MIN_XY[1])
                    ).astype(jnp.int32)
    visited = jnp.zeros((batch, _ZONE_CELLS, _ZONE_TOTAL_SLOTS),
                        dtype=bool)
    sc = jnp.clip(start_cell, 0, _ZONE_CELLS - 1)
    ss = jnp.clip(start_slot, 0, _ZONE_TOTAL_SLOTS - 1)
    start_ok = (jnp.take_along_axis(
        jnp.take_along_axis(bomb, sc[:, None, None], axis=1),
        ss[:, None, None], axis=2)[:, 0, 0]
        & (start_cell >= 0) & (start_cell < _ZONE_CELLS))
    visited = at(visited)[rows, sc, ss].set(
        jnp.where(start_ok, True, visited[rows, sc, ss]))
    prox_valid = _BOMB_PROX_XP >= 0
    prox_clip = jnp.clip(_BOMB_PROX_XP, 0, _ZONE_CELLS - 1)
    big = _w + _h + 5

    def _reach_dir(blocked, origins, axis):
        """Cells ray-reachable from a strict predecessor origin
        along `axis` (blocked/incl/excl as in the docstring)."""
        incl = jnp.cumsum(blocked.astype(jnp.int32), axis=axis)
        excl = incl - blocked.astype(jnp.int32)
        key = jnp.where(origins, incl, big)
        acc = jnp.minimum.accumulate(key, axis=axis)
        head = jnp.full_like(jnp.take(acc, jnp.zeros((1,), dtype=jnp.int32),
                                      axis=axis), big)
        shifted = jnp.concatenate([head, jnp.take(
            acc, jnp.arange(acc.shape[axis] - 1), axis=axis)], axis=axis)
        return (shifted == excl) & (shifted < big)

    for _gen in range(_BOMB_CHAIN_GENERATIONS):
        origins_g = jnp.stack(
            [jnp.any(visited & (cls_all == g), axis=2) for g in range(4)],
            axis=2)                                           # [B,560,4]
        origins_pt = jnp.take(
            jnp.transpose(origins_g, (0, 2, 1)),
            jnp.clip(lookup_flat, 0, _ZONE_CELLS - 1), axis=2)
        origins_pt = jnp.where(on_lattice[None, None, :], origins_pt,
                               False).reshape(batch, 4, _w, _h)
        reach_pt = (
            _reach_dir(blocked_pt, origins_pt, axis=2)
            | jnp.flip(_reach_dir(jnp.flip(blocked_pt, axis=2),
                                  jnp.flip(origins_pt, axis=2), axis=2),
                       axis=2)
            | _reach_dir(blocked_pt, origins_pt, axis=3)
            | jnp.flip(_reach_dir(jnp.flip(blocked_pt, axis=3),
                                  jnp.flip(origins_pt, axis=3), axis=3),
                       axis=3))
        reach_g = jnp.take(reach_pt.reshape(batch, 4, -1),
                           flat_of_cell, axis=2)             # [B,4,560]
        cand_g = jnp.transpose(reach_g, (0, 2, 1)) | origins_g
        ray_add = bomb & jnp.take_along_axis(cand_g, cls_all, axis=2)
        visited_cell = jnp.any(visited, axis=2)
        prox_g = jnp.take(visited_cell.reshape(-1),
                          (rows[:, None, None] * _ZONE_CELLS
                           + prox_clip[None, :, :]).reshape(-1)).reshape(
            batch, _ZONE_CELLS, prox_clip.shape[1])
        prox_cells = jnp.any(prox_g & prox_valid[None, :, :], axis=2)
        prox_add = bomb & prox_cells[:, :, None]
        visited = visited | ray_add | prox_add
    return visited


def _maybe_any(x):
    """Host-value any() shortcut: eager False skips dead work
    (identical results); under jit the tracer raises on bool()
    and we fall back to computing the full traced path."""
    try:
        return bool(jnp.any(x))
    except Exception:
        return True


def _zone_bomb_detonate(hp, shield, zones, grid, victim, gate,
                        start_cell, start_slot, summoner, filter_cls,
                        team, power_eff, res_eff):
    """Detonate the chain rooted at (start_cell, start_slot) for
    batch rows where `gate` holds: pay every chain bomb's stored EV
    to actor slot `victim` [B] (enemy-of-bomb-owner only), priced
    floor(dmg*(100+owner-power)/100*(100-victim-resist)/100) per
    bomb, then the combo multiplier POST-truncation per client
    `r = ~~a * (comboBonus/100 + 1)` (:86725): each bomb pays
    priced * (combo/100 + 1), combo = sum of stored 1027 values
    over the chain, restricted to `filter_cls` generics when
    `filter_cls >= 0` (stepped-on path :87550) else unfiltered
    (activate path :87585). Shield absorbs the detonation total
    once. All chain marks are consumed (detonated) on gated rows.
    Coordination: damageorder is not on this base -- the
    post-truncation multiply sits HERE, at the zone pricing
    truncation, to move into staged pricing if it lands."""
    batch = hp.shape[0]
    rows = jnp.arange(batch)
    victim = jnp.asarray(victim).astype(jnp.int32)
    if victim.ndim == 0:
        victim = jnp.full((batch,), int(victim), dtype=jnp.int32)
    kind_all, owner_all, spell_all, combo_all = _zone_stacked(zones)
    if not (_maybe_any(gate) and _maybe_any(kind_all == 3)):
        return hp, shield, zones
    cls_all = _zone_bomb_class(spell_all)
    visited = _zone_bomb_chain(grid, zones, start_cell, start_slot,
                               summoner)
    filt = ((filter_cls < 0)[:, None, None]
            | (cls_all == filter_cls[:, None, None]))
    combo_total = jnp.sum(
        jnp.where(visited & filt & (kind_all == 3), combo_all, 0),
        axis=(1, 2)).astype(jnp.float32)
    dmg_st = jnp.stack([_zone_slot(zones, s)[2]
                        for s in range(_ZONE_TOTAL_SLOTS)], axis=2)
    elem_st = jnp.stack([_zone_slot(zones, s)[3]
                         for s in range(_ZONE_TOTAL_SLOTS)], axis=2)
    pwr = _zone_power(power_eff, owner_all, elem_st)
    res_row = res_eff[rows, jnp.clip(victim, 0, res_eff.shape[1] - 1)]
    res_b = jnp.broadcast_to(res_row[:, None, None, :],
                             elem_st.shape[:1] + elem_st.shape[1:]
                             + (res_row.shape[1],))
    res = jnp.take_along_axis(
        res_b, jnp.clip(elem_st.astype(jnp.int32), 0,
                        res_row.shape[1] - 1)[..., None], axis=-1)[..., 0]
    owner_team = team[rows[:, None, None],
                      jnp.clip(owner_all, 0, team.shape[1] - 1)]
    pay_ent = jnp.where(
        visited & (kind_all == 3)
        & (team[rows, victim][:, None, None] != owner_team),
        jnp.maximum(jnp.floor(dmg_st * (100.0 + pwr) / 100.0
                              * (100.0 - res) / 100.0), 0.0),
        0.0)
    pay = jnp.sum(pay_ent, axis=(1, 2)) * (combo_total / 100.0 + 1.0)
    pay = jnp.where(gate, pay, 0.0)
    if shield is not None:
        s_stand = shield[rows, victim]
        s_abs = jnp.minimum(pay, s_stand)
        shield = at(shield)[rows, victim].set(s_stand - s_abs)
        pay = pay - s_abs
    hp = at(hp)[rows, victim].add(-pay)
    for s in range(_ZONE_TOTAL_SLOTS):
        zones = _zone_clear_mask(zones, s,
                                 visited[:, :, s] & gate[:, None])
    return hp, shield, zones


def _zone_trap_fire(hp, shield, zones, occ, occ_cell, extra, team,
                    power_eff, res_eff, grid=None, allow_bombs=False,
                    only_slot=None, contrat_source=None,
                    contrat_rounds=None):
    """Entry-fire for actor slot `occ` standing at `occ_cell` [B]:
    fires iff `extra` holds. Trap slots fire in placement (slot)
    order -- all marks coexisting on the cell fire (client preview
    loop :87484-99), each iff kind 1, occupant enemy-of-owner;
    pays stored EV priced owner-power vs occupant-resist (floor,
    shield-absorbed once per mark, Contrat x1.05 per mark when the
    occupant's Contract source sits on the trap owner's team) and
    consumes that slot only.
    `only_slot` [B] (spawn-cover calls) restricts trap fire to the
    slot freshly written by the spawn, so a glyph/bomb spawn over a
    pre-existing trap does not fire it. When `allow_bombs` holds
    (displacement landings only -- slide/teleport/throw/rider, NOT
    voluntary walk), bomb slots on the cell then detonate in slot
    order: wall-valid marks root their chain from the wall bomb
    (client :87543-63) with combo filtered to the mark's generic.
    Glyphs never entry-fire (401/402 tick only). `shield` None
    (no shield table) pays HP in full."""
    batch = hp.shape[0]
    rows = jnp.arange(batch)
    occ_arr = jnp.asarray(occ)
    occ_idx = (jnp.full((batch,), occ, dtype=jnp.int32) if occ_arr.ndim == 0
               else occ_arr.astype(jnp.int32))
    cellsafe = jnp.clip(occ_cell, 0, _ZONE_CELLS - 1)
    in_cell = extra & (occ_cell >= 0) & (occ_cell < _ZONE_CELLS)
    for s in range(_ZONE_TOTAL_SLOTS):
        kind_c, owner_c, dmg_c, elem_c = _zone_slot(zones, s)[:4]
        kind_at = kind_c[rows, cellsafe]
        owner_at = owner_c[rows, cellsafe]
        owner_team = team[rows, jnp.clip(owner_at, 0, team.shape[1] - 1)]
        elem = elem_c[rows, cellsafe].astype(jnp.int32)
        slot_gate = (jnp.ones((batch,), dtype=bool) if only_slot is None
                     else only_slot.astype(jnp.int32) == s)
        fire = (in_cell & slot_gate & (kind_at == 1)
                & (team[rows, occ_idx] != owner_team))
        dmg_raw = dmg_c[rows, cellsafe] * 1.0
        pwr = _zone_power(power_eff, owner_at, elem)
        res = _zone_resist(res_eff, occ_idx, elem)
        # Client stages (w49-damageorder): S1 floor after owner power, player
        # cap on the occupant's resist (team arg already in hand), S6 trunc.
        # No flat characteristic at zone sites (documented residual).
        res = _cap_player_resist(res, team[rows, occ_idx] == 0)
        pay = jnp.where(fire, jnp.maximum(
            _dmg_final(_dmg_powered(dmg_raw, pwr), 0.0, res),
            0.0), 0.0)
        if contrat_source is not None:
            # Contrat x1.05 (effect 2814): trap payloads are the owner's
            # spells (non-weapon, indirect included), so the post-resist
            # factor applies when the occupant's Contract source sits on
            # the trap owner's team.
            src = contrat_source[rows, occ_idx]
            src_c = jnp.clip(src, 0, team.shape[1] - 1)
            gated = ((src >= 0) & (contrat_rounds[rows, occ_idx] != 0.0)
                     & (team[rows, src_c] == owner_team))
            pay = jnp.where(fire, jnp.floor(pay * jnp.where(
                gated, 100.0 + CONTRAT_SPELL_RESIST_PCT, 100.0) / 100.0), pay)
        if shield is not None:
            s_stand = shield[rows, occ_idx]
            s_abs = jnp.minimum(pay, s_stand)
            shield = at(shield)[rows, occ_idx].set(s_stand - s_abs)
            pay = pay - s_abs
        hp = at(hp)[rows, occ_idx].add(-pay)
        zones = _zone_clear_cells(zones, rows, cellsafe, fire, slot=s)
    if allow_bombs and _maybe_any(_zone_stacked(zones)[0] == 3):
        for s in range(_ZONE_TOTAL_SLOTS):
            exists, start_cell, start_slot, m_owner, m_cls = \
                _zone_bomb_wall(zones, s, cellsafe)
            gate = in_cell & exists
            hp, shield, zones = _zone_bomb_detonate(
                hp, shield, zones, grid, occ_idx, gate, start_cell,
                start_slot, m_owner, m_cls, team, power_eff, res_eff)
    return hp, shield, zones


def _zone_glyph_tick(hp, shield, zones, cell, boundary, want_endturn,
                     team, power_eff, res_eff, contrat_source=None,
                     contrat_rounds=None):
    """One glyph boundary tick over every occupant: `boundary` [B, N]
    is the caller's occupant mask (team + liveness + running/flip);
    pays each occupant standing on a glyph of the wanted phase
    (`want_endturn` 0 = effect 401/1091 at the occupant's turn
    start, 1 = effect 402 at their turn end) whose team differs from
    the zone owner's, shield-absorbed once per occupant. Afterwards
    each TICKED cell (one with a paying occupant) spends one round --
    not one per occupant -- and clears at 0; -1 never decrements;
    an unticked cell keeps its rounds."""
    batch, n = cell.shape
    rows_b = jnp.arange(batch)
    rows_bn = rows_b[:, None]
    cellsafe = jnp.clip(cell, 0, _ZONE_CELLS - 1)
    occ_idx = jnp.broadcast_to(jnp.arange(n)[None, :], (batch, n))
    # Per placement slot, in slot order (401/402 semantics unchanged:
    # only the slot carrying the glyph ticks/rounds-spends/clears;
    # coexisting trap/bomb slots on the cell are untouched).
    for s in range(_ZONE_TOTAL_SLOTS):
        (kind_c, owner_c, dmg_c, elem_c, spell_c, endturn_c,
         rounds_c, combo_c) = _zone_slot(zones, s)
        kind_at = kind_c[rows_bn, cellsafe]
        owner_at = owner_c[rows_bn, cellsafe]
        owner_team = team[rows_bn, jnp.clip(owner_at, 0, n - 1)]
        elem_at = elem_c[rows_bn, cellsafe].astype(jnp.int32)
        tick = (boundary & (cell >= 0) & (cell < _ZONE_CELLS)
                & (kind_at == 2)
                & (endturn_c[rows_bn, cellsafe] == want_endturn)
                & (team != owner_team))
        dmg_raw = dmg_c[rows_bn, cellsafe] * 1.0
        pwr = _zone_power(power_eff, owner_at, elem_at)
        res = _zone_resist(res_eff, occ_idx, elem_at)
        # Client stages (w49-damageorder), twin of `_zone_trap_fire`: S1 floor
        # after owner power, player cap (occupant team == 0), S6 truncation.
        res = _cap_player_resist(res, team == 0)
        pay = jnp.where(tick, jnp.maximum(
            _dmg_final(_dmg_powered(dmg_raw, pwr), 0.0, res),
            0.0), 0.0)
        if contrat_source is not None:
            # Contrat x1.05, glyph twin of the trap-fire gate above
            # (occupant source gathered per actor, owner team per cell).
            _src = jnp.take_along_axis(
                contrat_source[:, :, None], occ_idx[:, :, None], axis=1)[:, :, 0]
            _src_c = jnp.clip(_src, 0, n - 1)
            _src_team = jnp.take_along_axis(
                team[:, :, None], _src_c[:, :, None], axis=1)[:, :, 0]
            _rounds = jnp.take_along_axis(
                contrat_rounds[:, :, None], occ_idx[:, :, None], axis=1)[:, :, 0]
            _gated = ((_src >= 0) & (_rounds != 0.0)
                        & (_src_team == owner_team))
            pay = jnp.where(tick, jnp.floor(pay * jnp.where(
                _gated, 100.0 + CONTRAT_SPELL_RESIST_PCT, 100.0) / 100.0), pay)
        if shield is not None:
            s_abs = jnp.minimum(pay, shield)
            shield = shield - s_abs
            pay = pay - s_abs
        hp = hp - pay
        ticked = jnp.zeros((batch, _ZONE_CELLS), dtype=bool)
        for j in range(n):
            ticked = at(ticked)[rows_b, cellsafe[:, j]].set(
                ticked[rows_b, cellsafe[:, j]] | tick[:, j])
        dec = ticked & (rounds_c > 0)
        rounds_new = jnp.where(dec, rounds_c - 1, rounds_c)
        clear = dec & (rounds_new == 0)
        kind_c = jnp.where(clear, 0, kind_c)
        owner_c = jnp.where(clear, -1, owner_c)
        dmg_c = jnp.where(clear, 0.0, dmg_c)
        elem_c = jnp.where(clear, 0, elem_c)
        spell_c = jnp.where(clear, 0, spell_c)
        endturn_c = jnp.where(clear, 0, endturn_c)
        combo_c = jnp.where(clear, 0, combo_c)
        zones = _zone_put_slot(
            zones, s,
            (kind_c, owner_c, dmg_c, elem_c, spell_c, endturn_c,
             rounds_new, combo_c))
    return hp, shield, zones


def _zone_trap_landings(hp, shield, zones, cell, landing_mask, team,
                        power_eff, res_eff, grid=None, allow_bombs=True,
                        contrat_source=None, contrat_rounds=None):
    """Entry-check every actor slot whose `landing_mask` [B, N] entry
    holds (a teleport/throw/carry-rider landing set; swap landings
    are excluded by the caller), in actor slot order; each landing
    onto a mark cell fires all its trap slots (Contrat x1.05 per
    trap slot as in `_zone_trap_fire`) and (when `allow_bombs`)
    detonates its bomb slots."""
    for j in range(cell.shape[1]):
        hp, shield, zones = _zone_trap_fire(
            hp, shield, zones, j, cell[:, j], landing_mask[:, j], team,
            power_eff, res_eff, grid=grid, allow_bombs=allow_bombs,
            contrat_source=contrat_source, contrat_rounds=contrat_rounds)
    return hp, shield, zones


def _zone_shape_mask(grid, center, caster_cell, radius, shape_rows,
                     min_size=None, width=None, min_width=None,
                     zone_los=None, los_cell=None, los_alive=None):
    """Geometric zone cells [B, 560] for one spawn, in lattice point
    space (the client's `getSpellEffectZone` shape fns, module 496;
    per-glyph loops script.js:65763-65858):
    `C` Manhattan rings min..size (centre iff min == 0), `X`/`Q`
    orth rays (`Q` never centres), `+`/`#` diagonal rays (`#` never
    centres), `G` Chebyshev rings min..size, `P` centre, `L`/`/`
    forward ray steps min..size along sign(centre - caster), `T`/`-`
    both-ways steps min..size along (dir_y, -dir_x), `O` Manhattan
    ring == size, `*` orth+diag star, `V` forward cone (step s
    carries perpendicular offsets -s..s), `W` Chebyshev ring
    points never centre and never corners, `U` two points per ring
    behind the aim, `I` Manhattan
    rings size..39, `R` rotated rectangle (forward steps
    minSize..size x perpendicular minWidth..width, both signs).
    `shape_rows` is the per-batch `spell_zone_shape` code;
    `min_size`/`width`/`min_width` are the presence-gated
    `parseZone` columns (None reads 0, the legacy min-0 raster bit
    for bit); `zone_los` (None = table absent) filters to cells
    with centre->cell LoS, the client's `g` (static sees segment
    plus a living actor on an intermediate segment cell blocks,
    target-cell occupancy never does). Code 0 is NOT decided here
    -- the caller keeps the arena-BFS diamond for it. Cells are
    gated to walkable lattice cells per arena (client walkable
    flag); unwalkable/off-lattice candidates never spawn. Shared
    by both step twins via `_zone_cast_apply` (single
    implementation)."""
    cand = jnp.arange(_ZONE_CELLS)
    cen = jnp.clip(center, 0, _ZONE_CELLS - 1)
    cas = jnp.clip(caster_cell, 0, _ZONE_CELLS - 1)

    def _row(v):
        if v is None:
            return jnp.zeros((cen.shape[0], 1), dtype=jnp.float32)
        a = jnp.asarray(v)
        return a[:, None] if a.ndim == 1 else a.reshape((cen.shape[0], 1))

    dx = _POINTS_XP[cand, 0][None, :] - _POINTS_XP[cen, 0][:, None]
    dy = _POINTS_XP[cand, 1][None, :] - _POINTS_XP[cen, 1][:, None]
    adx = jnp.abs(dx)
    ady = jnp.abs(dy)
    manh = adx + ady
    cheb = jnp.maximum(adx, ady)
    r = radius[:, None]
    m = jnp.maximum(_row(min_size), 0.0)
    lo1 = jnp.maximum(m, 1.0)
    centre_ok = (m == 0)
    wd = jnp.maximum(_row(width), 0.0)
    mwd = jnp.maximum(_row(min_width), 0.0)
    dirx = jnp.sign(_POINTS_XP[cen, 0] - _POINTS_XP[cas, 0])[:, None]
    diry = jnp.sign(_POINTS_XP[cen, 1] - _POINTS_XP[cas, 1])[:, None]
    fwd = (dx * dirx + dy * diry)
    perp = jnp.abs(dx * diry - dy * dirx)
    point = (dx == 0) & (dy == 0)
    orth = (dx == 0) | (dy == 0)
    has_dir = ((dirx != 0) | (diry != 0))
    # Forward/perpendicular step counts along the (dir, perp) basis:
    # a point at forward step s and perpendicular offset d has
    # fwd == s*nrm and perp == |d|*nrm (nrm = |dirx|+|diry|), so the
    # mod terms enforce the integer (s, d) lattice on diagonal dirs.
    nrm = jnp.abs(dirx) + jnp.abs(diry)
    nrm_safe = jnp.maximum(nrm, 1)
    on_step = (jnp.mod(fwd, nrm_safe) == 0) & (jnp.mod(perp, nrm_safe) == 0)
    manh_band = (manh >= lo1) & (manh <= r)
    circle = (centre_ok & point) | manh_band
    cross = orth & ((centre_ok & point) | manh_band)
    diag_cross = (adx == ady) & ((centre_ok & point)
                                 | ((adx >= lo1) & (adx <= r)))
    square = (centre_ok & point) | ((cheb >= lo1) & (cheb <= r))
    line = (((perp == 0) & has_dir & (fwd >= m * nrm) & (fwd <= r * nrm))
            | (point & ~has_dir & (m <= r)))
    # `T` both-ways along (dir_y, -dir_x): zero dir (centre == caster)
    # degenerates to the centre, matching the client's sign vector.
    tdx = diry
    tdy = -dirx
    tfwd = jnp.abs(dx * tdx + dy * tdy)
    tperp = jnp.abs(dx * tdy - dy * tdx)
    diag_line = (((tperp == 0) & has_dir & (tfwd >= m * nrm)
                  & (tfwd <= r * nrm))
                 | (point & ~has_dir & (m <= r)))
    ring = (manh == r)
    orth_nc = orth & manh_band
    diag_nc = (adx == ady) & (adx >= lo1) & (adx <= r)
    star = (centre_ok & point) | orth_nc | diag_nc
    cone = ((has_dir & (fwd >= m * nrm) & (fwd <= r * nrm)
             & (perp <= fwd) & on_step)
            | (point & ~has_dir & (m <= r)))
    # `W` fn `d` (:65826): Chebyshev rings WITHOUT the corners --
    # orth points plus side points only, never (|dx| == |dy| > 0).
    cheb_nc = (cheb >= lo1) & (cheb <= r) & (adx != ady)
    back = -fwd
    behind = (has_dir & (back >= lo1 * nrm) & (back <= r * nrm)
              & (perp == back) & on_step)
    behind_pair = (behind | (centre_ok & point)
                   | (point & ~has_dir & ((m == 0) | (lo1 <= r))))
    rings39 = ((r == 0) & point) | ((manh >= jnp.maximum(r, 1.0))
                                    & (manh <= 39))
    rect = ((has_dir & (fwd >= m * nrm) & (fwd <= r * nrm)
             & (perp >= mwd * nrm) & (perp <= wd * nrm) & on_step)
            | (point & ~has_dir & (m <= r) & (mwd <= wd)))
    shape = shape_rows[:, None]
    geom = jnp.where(shape == 1, circle,
                     jnp.where(shape == 2, cross,
                               jnp.where(shape == 3, diag_cross,
                                         jnp.where(shape == 4, square,
                                                   jnp.where(shape == 5, point,
                                                             jnp.where(shape == 6, line,
                                                                       jnp.where(shape == 7, diag_line,
                                                                                 jnp.where(shape == 8, ring,
                                                                                           jnp.where(shape == 9, orth_nc,
                                                                                                     jnp.where(shape == 10, diag_nc,
                                                                                                               jnp.where(shape == 11, star,
                                                                                                                         jnp.where(shape == 12, cone,
                                                                                                                                   jnp.where(shape == 13, cheb_nc,
                                                                                                                                             jnp.where(shape == 14, behind_pair,
                                                                                                                                                       jnp.where(shape == 15, rings39,
                                                                                                 jnp.where(shape == 16, rect,
                                                                                                           diag_line))))))))))))))))
    if zone_los is not None:
        los_on = _row(zone_los) > 0
        static_ok = _grid_pair(
            grid, grid["arena"][:, None], cen[:, None], cand[None, :],
            stack_key="lstack", default=False).astype(bool)
        los_ok = static_ok
        if los_cell is not None and los_alive is not None:
            _match = ((los_cell[:, None, :] == cand[None, :, None])
                      & jnp.asarray(los_alive)[:, None, :]
                      & (los_cell >= 0)[:, None, :])
            cand_occ = jnp.where(
                jnp.any(_match, axis=2),
                jnp.argmax(_match.astype(jnp.int32), axis=2), -1)
            _cmatch = ((los_cell == cen[:, None])
                       & jnp.asarray(los_alive) & (los_cell >= 0))
            cen_occ = jnp.where(
                jnp.any(_cmatch, axis=1),
                jnp.argmax(_cmatch.astype(jnp.int32), axis=1), -1)
            dyn_ok = _grid_dyn_los_ok(
                cen[:, None], cand[None, :], los_cell, los_alive,
                cen_occ, cand_occ)
            los_ok = static_ok & dyn_ok
        geom = geom & jnp.where(los_on, los_ok, True)
    p = grid["wstack"].shape[0]
    walk = jnp.take(grid["wstack"].reshape(-1),
                    jnp.clip(grid["arena"], 0, p - 1)[:, None] * _ZONE_CELLS
                    + cand[None, :]).astype(bool)
    return geom & walk


def _zone_cast_apply(grid, zones, cell, hp, shield, team, power_eff,
                     res_eff, rows, i, tgt, f, landed, dest_row=None,
                     contrat_source=None, contrat_rounds=None):
    """One landed cast's zone arms, after push/teleport positional
    application: spawn (kinds 1/2/3), bomb activate (kind 3 on an
    own bomb at the center), dissipate (kinds 6/7). Kinds 4/5
    (1025/1026 force verbs) are a documented no-op (unwired).

    Spawn: center is the target actor's cell as it stands now;
    shape code 0/absent-table keeps the legacy diamond of arena-BFS
    distance <= zone radius bit for bit, codes 1..16 rasterize
    geometrically via `_zone_shape_mask` (client EFFECT_SHAPES,
    min-size/width/LoS columns presence-gated with 0/None
    fallbacks, so a board without the new columns keeps the
    min-0 raster of codes 1..7 exactly).
    Multi-mark: the new mark takes the cell's first free placement
    slot (first slot with kind 0, so a hole left by a consumed mark
    is reused rather than overwriting a live mark; full cells drop
    the spawn) instead of overwriting -- traps, glyphs and bombs
    coexist per cell. A trap (kind 1) freshly spawned over a living
    enemy-of-owner occupant fires on that occupant immediately
    (that slot only); glyphs and bombs never fire at spawn. Bomb
    activate: a kind-3 cast whose center cell carries a bomb owned
    by the caster detonates that bomb's whole chain (client
    :87580-600; the mechanics kind-3 lump 1009/1190/1191 is
    indistinguishable in the tables, so env reads center-occupancy
    as the activate signal and places otherwise) paying the cast
    target, combo unfiltered. Dissipate: effect 2018 (kind 6)
    clears stored glyph slots, 2019 (kind 7) trap slots, whose
    owner sits on the TARGET's team (the `target's glyphs/traps`
    reading)."""
    kind_f = f["zone_kind"]
    center = cell[rows, tgt]
    if dest_row is not None:
        # S5: the dest action names the placement center when it is a
        # lattice walkable cell; anything else (absent carried as the
        # caller's -1, unwalkable) keeps the S4 target-cell center.
        _d = dest_row.astype(jnp.int32)
        center = jnp.where(_grid_walkable_dest(grid, _d), _d, center)
    # Bomb activate first: own bomb mark at the center detonates
    # its chain instead of placing a new mark on this cast.
    _batch = center.shape[0]
    _rows = jnp.arange(_batch)
    _csafe = jnp.clip(center, 0, _ZONE_CELLS - 1)
    _kind_c, _owner_c = _zone_stacked(zones)[0], _zone_stacked(zones)[1]
    _own_bomb = ((_kind_c[_rows, _csafe] == 3)
                 & (_owner_c[_rows, _csafe] == i))
    _act_slot = jnp.argmax(_own_bomb.astype(jnp.int32), axis=1)
    _has_own = jnp.any(_own_bomb, axis=1)
    activate = (landed & grid["row_valid"] & (center >= 0)
                & (kind_f == 3.0) & _has_own)
    hp, shield, zones = _zone_bomb_detonate(
        hp, shield, zones, grid, tgt, activate, _csafe, _act_slot,
        jnp.full((_batch,), i, dtype=jnp.int32),
        jnp.full((_batch,), -1, dtype=jnp.int32),
        team, power_eff, res_eff)
    spawn_on = (landed & grid["row_valid"] & (center >= 0) & ~activate
                & ((kind_f == 1.0) | (kind_f == 2.0) | (kind_f == 3.0)))
    cand = jnp.arange(_ZONE_CELLS)[None, :]
    _shape = (center.shape[0], _ZONE_CELLS)
    dists = _grid_pair(grid,
                       jnp.broadcast_to(grid["arena"][:, None], _shape),
                       jnp.broadcast_to(center[:, None], _shape),
                       jnp.broadcast_to(cand, _shape))
    radius = jnp.maximum(f["zone_radius"], 0.0)
    legacy = (spawn_on[:, None] & (dists <= radius[:, None])
              & (dists < 999))
    shape_rows = f["zone_shape"].astype(jnp.int32)
    shaped = (spawn_on[:, None]
              & _zone_shape_mask(
                  grid, center, cell[rows, i], radius, shape_rows,
                  min_size=f.get("zone_min_size"),
                  width=f.get("zone_width"),
                  min_width=f.get("zone_min_width"),
                  zone_los=f.get("zone_los"),
                  los_cell=cell, los_alive=(hp > 0.0))
              & (center[:, None] >= 0))
    in_shape = jnp.where((shape_rows != 0)[:, None], shaped, legacy)
    # Placement slots: the new mark takes the cell's first free
    # slot (kind == 0), so a consumption hole is reused instead of
    # overwriting the live mark at the occupancy count. The count
    # is only the cap check: a full cell gets the sentinel slot
    # _ZONE_TOTAL_SLOTS, which matches no placement loop below and
    # makes the spawn-cover only_slot fire nothing there.
    _kind_now = _zone_stacked(zones)[0]
    occ_count = jnp.sum(_kind_now != 0, axis=2).astype(jnp.int32)
    first_free = jnp.argmax((_kind_now == 0).astype(jnp.int32), axis=2)
    spawn_slot = jnp.where(occ_count >= _ZONE_TOTAL_SLOTS,
                           _ZONE_TOTAL_SLOTS, first_free)
    _new_vals = (
        kind_f.astype(jnp.int32)[:, None],
        jnp.full((_batch, 1), i, dtype=jnp.int32),
        f["zone_damage"][:, None],
        jnp.clip(f["zone_elem"].astype(jnp.int32), 0, 4)[:, None],
        f["zone_spell"].astype(jnp.int32)[:, None],
        (f["zone_endturn"] > 0.0).astype(jnp.int32)[:, None],
        _zone_rounds_store(kind_f, f["zone_duration"])[:, None],
        jnp.zeros((_batch, 1), dtype=jnp.int32))
    for s in range(_ZONE_TOTAL_SLOTS):
        _m = in_shape & (spawn_slot == s)
        _vals = _zone_slot(zones, s)
        zones = _zone_put_slot(
            zones, s,
            tuple(jnp.where(_m, _new_vals[k].astype(_vals[k].dtype),
                            _vals[k]) for k in range(_ZONE_FIELDS)))
    # Trap spawn fork (solver `2988-3008` parity): occupants already
    # standing in the fresh shape are living enemies only; only the
    # slot this spawn wrote at the occupant's cell may fire (a
    # coexisting older trap under a glyph/bomb spawn stays armed).
    for j in range(cell.shape[1]):
        occ_cell = cell[:, j]
        at_shape = jnp.take_along_axis(
            in_shape, jnp.clip(occ_cell, 0, _ZONE_CELLS - 1)[:, None],
            axis=1)[:, 0]
        only_slot = jnp.take_along_axis(
            spawn_slot, jnp.clip(occ_cell, 0, _ZONE_CELLS - 1)[:, None],
            axis=1)[:, 0]
        extra = at_shape & (hp[:, j] > 0.0)
        hp, shield, zones = _zone_trap_fire(
            hp, shield, zones, j, occ_cell, extra, team, power_eff,
            res_eff, grid=grid, allow_bombs=False, only_slot=only_slot,
            contrat_source=contrat_source, contrat_rounds=contrat_rounds)
    # Dissipate (kinds 6/7): clear stored slots of the dissipated
    # kind whose owner is on the target's team (per slot).
    tgt_team = team[rows, tgt]
    diss_glyph = landed & grid["row_valid"] & (kind_f == 6.0)
    diss_trap = landed & grid["row_valid"] & (kind_f == 7.0)
    for s in range(_ZONE_TOTAL_SLOTS):
        _k = _zone_slot(zones, s)[0]
        _o = _zone_slot(zones, s)[1]
        _ot = team[rows[:, None], jnp.clip(_o, 0, team.shape[1] - 1)]
        clear = (((diss_glyph[:, None] & (_k == 2))
                  | (diss_trap[:, None] & (_k == 1)))
                 & (_o >= 0) & (_ot == tgt_team[:, None]))
        zones = _zone_clear_mask(zones, s, clear)
    return hp, shield, zones


def _zones_from_state(state, batch):
    """The 16-array zones tuple from state (slot0 defaults exactly
    as the legacy inline fills; stack/combo default empty)."""
    _z = (batch, _ZONE_CELLS)
    _s = (batch, _ZONE_CELLS, _ZONE_STACK_SLOTS)
    g = state.get
    return (
        g("zone_kind_cell", jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_owner", jnp.full(_z, -1, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_dmg", jnp.zeros(_z, dtype=jnp.float32)).astype(jnp.float32),
        g("zone_elem", jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_spell", jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_endturn_cell",
          jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_rounds", jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_combo", jnp.zeros(_z, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_kind", jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_owner",
          jnp.full(_s, -1, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_dmg", jnp.zeros(_s, dtype=jnp.float32)).astype(jnp.float32),
        g("zone_stack_elem", jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_spell", jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_endturn",
          jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_rounds",
          jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32),
        g("zone_stack_combo",
          jnp.zeros(_s, dtype=jnp.int32)).astype(jnp.int32))


_ZONE_OUT_KEYS = ("zone_kind_cell", "zone_owner", "zone_dmg", "zone_elem",
                  "zone_spell", "zone_endturn_cell", "zone_rounds",
                  "zone_combo", "zone_stack_kind", "zone_stack_owner",
                  "zone_stack_dmg", "zone_stack_elem", "zone_stack_spell",
                  "zone_stack_endturn", "zone_stack_rounds",
                  "zone_stack_combo")


def _zones_to_out(out, zones):
    for k, v in zip(_ZONE_OUT_KEYS, zones):
        out[k] = v
    return out


# Living Aura state, threaded as one tuple in exactly this order
# (per source slot, [B, N] unless noted):
#   active      the source carries a LIVING_AURA mark
#   radius      current zoneSize (3059 verbatim at spawn, 3061 deltas
#               applied, clamped >= 0)
#   base_radius spawn radius (3067 reset target)
#   anchor      frozen anchor cell (3065 detach); the live anchor is
#               the source's current cell unless detached
#   detached    anchor frozen at the detach cell
#   elem        payload element index 0..4 (3063 mutates)
#   spell_slot  spell-table slot of the spawn cast (ring gather key)
#   spell_id    payload spell id ref (spell_aura_spell, else cast id)
#   stride      3059 diceNum (block stride in the payload list)
#   blocks      3059 value (payload block count)
#   rounds      finite rounds left on the source-acted boundary;
#               -1 or 0 permanent as spawned, >0 ticks down
#   triggered   [B, N, N] once-set: [source, victim] already paid
#               this source-turn (cleared at the source team's
#               turn start, script.js:85986/87683-84)
def _aura_inside(grid, cell, aura, team, hp):
    """Effective aura membership [B, source, victim] + anchor
    distances: raw diamond cover (arena BFS from the live/frozen
    anchor <= radius) minus, per same-team overlap subtraction
    (script.js:149341-74), every cell covered by another aura whose
    source shares this aura's team."""
    (active, radius, _base, anchor, detached, _elem, _slot, _sid,
     _stride, _blocks, _rounds, _trig) = aura
    batch, n = cell.shape
    alive_h = hp > 0.0
    anchor_s = jnp.where(detached, anchor, cell)
    arena3 = jnp.broadcast_to(grid["arena"][:, None, None],
                              (batch, n, n))
    dist = _grid_pair(grid, arena3,
                      jnp.broadcast_to(anchor_s[:, :, None], (batch, n, n)),
                      jnp.broadcast_to(cell[:, None, :], (batch, n, n))
                      ).astype(jnp.float32)
    idx = jnp.arange(n)
    raw = (active[:, :, None] & alive_h[:, :, None] & alive_h[:, None, :]
           & (idx[None, :, None] != idx[None, None, :])
           & (anchor_s[:, :, None] >= 0) & (cell[:, None, :] >= 0)
           & (dist <= radius[:, :, None]) & (dist < 999))
    same_other = ((team[:, :, None] == team[:, None, :])
                  & (idx[None, :, None] != idx[None, None, :]))
    covered = jnp.any(same_other[:, :, :, None] & raw[:, None, :, :],
                      axis=2)
    return raw & ~covered, dist, anchor_s


def _aura_fire(hp, shield, aura, grid, cell, team, candidates, power_eff,
               res_eff, eff_max, tables, eroded=None, erosion_bonus=None,
               contrat_source=None, contrat_rounds=None, heals_flat=None, res_base=None):
    """Pay every not-yet-triggered (source, victim) pair whose victim
    is a candidate and stands effectively inside the source's aura.

    Payload per pair (script.js:87699-702): block b pays the mark
    spell's effect s[1+zoneSize+stride*b], read here from the priced
    ring vectors the builder emits (damage vector for enemy blocks,
    heal/shield vector for ally blocks, summed over blocks).
    Enemy-of-source victims take the damage vector priced
    source-power vs victim-resist for the aura element (floor,
    shield-absorbed once, Contrat x1.05 where gated); allied victims
    take the heal vector priced on the source's heal-element stat
    (w52-healshield: the aura's own element slot minus slot 0 via the
    `_heal_routed_power` read -- neutral auras take the fire/int
    default of the client heal switch, script.js:86843-55; scalar
    rows read themselves) plus the regime flat heal bonus once per
    positive pair on vec boards (`heals_flat`, the direct-heal rule),
    as shield points when a shield pool exists (the 1040 shield
    block) else HP, capped at the effective max. Marks the once-set.
    `candidates` [B, N] is the caller's victim gate (landing sweep /
    turn-start sweep / explicit 3069 cast)."""
    (active, radius, base_radius, anchor, detached, elem, spell_slot,
     spell_id, stride, blocks, rounds, triggered) = aura
    batch, n = cell.shape
    inside, _dist, _anchor_s = _aura_inside(grid, cell, aura, team, hp)
    fire = inside & candidates[:, None, :] & ~triggered
    ring_dmg_t = tables["spell_aura_ring_dmg"]
    ring_r = ring_dmg_t.shape[-1]
    slot_c = jnp.clip(spell_slot, 0, ring_dmg_t.shape[2] - 1)
    slot_idx = jnp.broadcast_to(slot_c[:, :, None, None],
                                (batch, n, 1, ring_r))
    ring_dmg_s = jnp.take_along_axis(ring_dmg_t, slot_idx, axis=2)[:, :, 0]
    if "spell_aura_ring_heal" in tables:
        ring_heal_s = jnp.take_along_axis(
            tables["spell_aura_ring_heal"], slot_idx, axis=2)[:, :, 0]
    else:
        ring_heal_s = jnp.zeros((batch, n, ring_r), dtype=jnp.float32)
    h_int = radius.astype(jnp.int32)
    stride_int = stride.astype(jnp.int32)
    raw_dmg = jnp.zeros((batch, n, n), dtype=jnp.float32)
    raw_heal = jnp.zeros((batch, n, n), dtype=jnp.float32)
    for b in range(_AURA_MAX_BLOCKS):
        p_raw = 1 + h_int + stride_int * b
        valid = (b < blocks) & (p_raw >= 0) & (p_raw < ring_r)
        p_clip = jnp.clip(p_raw, 0, max(ring_r - 1, 0))[:, :, None]
        got_d = jnp.take_along_axis(ring_dmg_s, p_clip, axis=2)[:, :, 0]
        got_h = jnp.take_along_axis(ring_heal_s, p_clip, axis=2)[:, :, 0]
        raw_dmg = raw_dmg + jnp.where(valid[:, :, None],
                                      got_d[:, :, None], 0.0)
        raw_heal = raw_heal + jnp.where(valid[:, :, None],
                                        got_h[:, :, None], 0.0)
    src_idx = jnp.broadcast_to(jnp.arange(n)[None, :], (batch, n))
    elem_c = jnp.clip(elem, 0, 4)
    pwr_d = _zone_power(power_eff, src_idx, elem_c)
    if power_eff.ndim == 3:
        # Element-routed heal stat (w52-healshield; w49-foldfix2 anchor
        # rule kept): per-source slot at the aura's OWN element
        # (neutral -> fire/int default, client heal switch
        # script.js:86843-55), minus the slot-0 power anchor, clamped
        # -- the `_heal_routed_power` read over the source axis, never
        # the folded slot incl. %power. A best-element (3013) aura
        # heal block reaches here already collapsed to the aura's one
        # stored element (elem_c clips 0..4 at :3108); the argmax pick
        # itself is builder-side (later wave).
        _eh = jnp.where(elem_c == 0, _HEAL_POWER_INDEX, elem_c)
        pwr_h = jnp.maximum(
            jnp.take_along_axis(power_eff, _eh[:, :, None], axis=2)[:, :, 0]
            - power_eff[:, :, 0], 0.0)
    else:
        pwr_h = _zone_power(power_eff, src_idx,
                            jnp.full_like(elem_c, _HEAL_POWER_INDEX))
    if res_eff.ndim == 3:
        res_expand = jnp.broadcast_to(res_eff[:, None, :, :],
                                      (batch, n, n, 5))
        res_sv = jnp.take_along_axis(
            res_expand,
            jnp.broadcast_to(elem_c[:, :, None, None], (batch, n, n, 1)),
            axis=3)[..., 0]
    else:
        res_sv = jnp.broadcast_to(res_eff[:, None, :], (batch, n, n))
    is_enemy = team[:, :, None] != team[:, None, :]
    # Client stages (w49-damageorder), trap/glyph twin: S1 floor after
    # owner power, Touch player cap on the victim's resist, S6 trunc.
    # No flat characteristic at aura sites (documented zone residual).
    pay_sv = jnp.where(fire & is_enemy, jnp.maximum(
        _dmg_final(_dmg_powered(raw_dmg, pwr_d[:, :, None]), 0.0,
                   _cap_player_resist(res_sv, team[:, None, :] == 0)),
        0.0), 0.0)
    # Touch erosion booking (w49-erosiontouch): the same payload priced
    # against BASE resist, pre-shield, when `res_base` is handed in.
    # Staged mirror parity (w49-damageorder): S1 floor after power and
    # the S6 trunc wrap the base twin exactly once, with only the
    # resist source swapped (cap applied to the base resist as well).
    pay_sv_base = None
    if res_base is not None:
        if res_base.ndim == 3:
            _rb_expand = jnp.broadcast_to(res_base[:, None, :, :],
                                          (batch, n, n, 5))
            res_sv_base = jnp.take_along_axis(
                _rb_expand,
                jnp.broadcast_to(elem_c[:, :, None, None], (batch, n, n, 1)),
                axis=3)[..., 0]
        else:
            res_sv_base = jnp.broadcast_to(res_base[:, None, :],
                                           (batch, n, n))
        pay_sv_base = jnp.where(fire & is_enemy, jnp.maximum(
            _dmg_final(_dmg_powered(raw_dmg, pwr_d[:, :, None]), 0.0,
                       _cap_player_resist(res_sv_base,
                                          team[:, None, :] == 0)),
            0.0), 0.0)
    if contrat_source is not None:
        # Contrat x1.05, glyph/trap precedent: gated when the
        # victim's Contract source sits on the aura source's team.
        cs_v = contrat_source[:, None, :]
        cs_team = jnp.take_along_axis(
            team, jnp.clip(contrat_source, 0, n - 1), axis=1)[:, None, :]
        gated = ((cs_v >= 0) & (contrat_rounds[:, None, :] != 0.0)
                 & (cs_team == team[:, :, None]))
        pay_sv = jnp.where(fire & is_enemy & gated, jnp.floor(
            pay_sv * (100.0 + CONTRAT_SPELL_RESIST_PCT) / 100.0), pay_sv)
        if pay_sv_base is not None:
            pay_sv_base = jnp.where(fire & is_enemy & gated, jnp.floor(
                pay_sv_base * (100.0 + CONTRAT_SPELL_RESIST_PCT) / 100.0),
                pay_sv_base)
    pay_v = jnp.sum(pay_sv, axis=1)
    pay_v_base = (jnp.sum(pay_sv_base, axis=1)
                  if pay_sv_base is not None else pay_v)
    heal_sv = jnp.where(fire & ~is_enemy, jnp.maximum(
        jnp.floor(raw_heal * (100.0 + pwr_h[:, :, None]) / 100.0), 0.0),
        0.0)
    if heals_flat is not None:
        # Flat heal bonus once per positive (source, victim) pair,
        # mirroring the direct-heal `heals` rule on vec boards.
        heal_sv = heal_sv + jnp.where(
            fire & ~is_enemy & (raw_heal > 0.0),
            heals_flat[:, :, None], 0.0)
    gain_v = jnp.sum(heal_sv, axis=1)
    hp_pre = hp
    if shield is not None:
        s_abs = jnp.minimum(pay_v, shield)
        shield = shield - s_abs
        pay_v = pay_v - s_abs
        shield = shield + gain_v
        hp = hp - pay_v
    else:
        hp = hp - pay_v + gain_v
        hp = jnp.where(gain_v > 0.0, jnp.minimum(hp, eff_max), hp)
    if eroded is not None:
        # Touch booking: pre-shield base-resist pay (w49-erosiontouch).
        # The old hp_pre-hp delta booked the post-shield, heal-netted
        # fall, under-eroding shielded victims outright.
        eroded = _erode_vec(eroded, erosion_bonus, pay_v_base)
    triggered = triggered | fire
    aura = (active, radius, base_radius, anchor, detached, elem,
            spell_slot, spell_id, stride, blocks, rounds, triggered)
    return hp, shield, aura, eroded


def _aura_boundary(aura, hp, acted):
    """Source-acted boundary tick: finite rounds spent on the source's
    own acted boundary expire the mark (pool precedent); a dead
    source's mark clears (the aura is source-anchored, unlike
    cell-anchored zones which persist). Triggered rows/cols of
    expired or dead sources clear with them."""
    (active, radius, base_radius, anchor, detached, elem, spell_slot,
     spell_id, stride, blocks, rounds, triggered) = aura
    dec = acted & active & (rounds > 0.0)
    new_rounds = jnp.where(dec, rounds - 1.0, rounds)
    expired = dec & (new_rounds <= 0.0)
    dead = active & (hp <= 0.0)
    gone = expired | dead
    active = active & ~gone
    rounds = jnp.where(gone, 0.0, new_rounds)
    triggered = jnp.where(gone[:, :, None], False, triggered)
    triggered = jnp.where(gone[:, None, :], False, triggered)
    return (active, radius, base_radius, anchor, detached, elem,
            spell_slot, spell_id, stride, blocks, rounds, triggered)


def _aura_turn_start(aura, source_mask):
    """Clear the once-set rows of sources whose team turn is starting
    (script.js:85986 resetAura at the source-controller's turn
    start; both env twins clear at the team flip into the source's
    team -- the sequential per-actor refinement is a v1 residual)."""
    (active, radius, base_radius, anchor, detached, elem, spell_slot,
     spell_id, stride, blocks, rounds, triggered) = aura
    triggered = jnp.where(source_mask[:, :, None], False, triggered)
    return (active, radius, base_radius, anchor, detached, elem,
            spell_slot, spell_id, stride, blocks, rounds, triggered)


def _aura_cast_apply(grid, cell, hp, shield, aura, tables, team,
                     power_eff, res_eff, eff_max, rows, i, tgt, f, legal,
                     spell_idx, carried_by, eroded=None,
                     erosion_bonus=None, contrat_source=None,
                     contrat_rounds=None, heals_flat=None, res_base=None):
    """One landed (legal) cast's aura arms at caster slot `i`: spawn
    (kind 1, anchored at the caster's cell), resize (2), element
    (3), detach/recall toggle (4), reset (5), explicit 3069 trigger
    on the cast target (6), push-out (7) / pull-in (8) displacement
    of an inside target, dispel (9). Gated on `legal`, not the
    hostile-only `landed` zones use: the mark anchors to the caster
    and self/ally casts carry spawns (the ap-delta ally-arm
    precedent). Spawn never fires on occupants (glyph precedent):
    a victim already inside is paid at the next turn-start sweep.
    Push-out distance is the client formula (88382, 88389-91):
    slide = radius - dist(anchor, target cell) + 1, landing one
    cell past the edge, doesDamage=False (no collision/trap pay on
    the aura slide in v1); pull-in is the symmetric slide to
    adjacency (landing rule server-only, unverified in the report).
    Returns (hp, shield, aura, cell, eroded)."""
    (active, radius, base_radius, anchor, detached, elem, spell_slot,
     spell_id, stride, blocks, rounds, triggered) = aura
    kind = f["aura_kind"]
    row_valid = grid["row_valid"]
    i_cell = cell[rows, i]
    act_i = active[rows, i]

    def set_row(arr, mask, val):
        return at(arr)[rows, i].set(jnp.where(mask, val, arr[rows, i]))

    def kind_is(k):
        return legal & row_valid & (kind == float(k))

    spawn = kind_is(_AK_SPAWN)
    radius_val = jnp.maximum(f["aura_radius"], 0.0)
    active = set_row(active, spawn, jnp.full_like(active[rows, i], True))
    radius = set_row(radius, spawn, radius_val)
    base_radius = set_row(base_radius, spawn, radius_val)
    anchor = set_row(anchor, spawn, i_cell.astype(jnp.int32))
    detached = set_row(detached, spawn,
                       jnp.full_like(detached[rows, i], False))
    elem = set_row(elem, spawn,
                   jnp.clip(f["aura_elem"].astype(jnp.int32), 0, 4))
    spell_slot = set_row(spell_slot, spawn, spell_idx.astype(jnp.int32))
    spell_id = set_row(spell_id, spawn, jnp.where(
        f["aura_spell"] > 0.0, f["aura_spell"], f["spell_id"]))
    stride = set_row(stride, spawn, f["aura_stride"])
    blocks = set_row(blocks, spawn, f["aura_blocks"])
    rounds = set_row(rounds, spawn, f["aura_duration"])
    # Mutations on a pre-existing mark (a spawn row never doubles).
    resize = kind_is(_AK_RESIZE) & act_i
    radius = set_row(radius, resize, jnp.maximum(
        radius[rows, i] + f["aura_delta"], 0.0))
    elem = set_row(elem, kind_is(_AK_ELEM) & act_i,
                   jnp.clip(f["aura_elem"].astype(jnp.int32), 0, 4))
    detach = kind_is(_AK_DETACH) & act_i
    new_detached = ~detached[rows, i]
    anchor = set_row(anchor, detach & new_detached,
                     i_cell.astype(jnp.int32))
    detached = set_row(detached, detach, new_detached)
    reset = kind_is(_AK_RESET) & act_i
    radius = set_row(radius, reset, base_radius[rows, i])
    dispel = kind_is(_AK_DISPEL) & act_i
    active = set_row(active, dispel,
                     jnp.full_like(active[rows, i], False))
    # Once-set clears: spawn/dispel wipe the source row and column,
    # reset wipes the row (a fresh radius re-pay window).
    n = cell.shape[1]
    idx = jnp.arange(n)
    clear_rc = (spawn | dispel)[:, None]
    triggered = jnp.where(clear_rc & (idx[None, :, None] == i), False,
                          triggered)
    triggered = jnp.where(clear_rc & (idx[None, None, :] == i), False,
                          triggered)
    triggered = jnp.where(reset[:, None] & (idx[None, :, None] == i),
                          False, triggered)
    aura = (active, radius, base_radius, anchor, detached, elem,
            spell_slot, spell_id, stride, blocks, rounds, triggered)
    # Explicit 3069 trigger on the cast target (kind 6 only; other
    # kinds never pre-fire their target here).
    cand = ((idx[None, :] == tgt[:, None]) & legal[:, None]
            & (kind == float(_AK_TRIGGER))[:, None])
    hp, shield, aura, eroded = _aura_fire(
        hp, shield, aura, grid, cell, team, cand, power_eff, res_eff,
        eff_max, tables, eroded=eroded, erosion_bonus=erosion_bonus,
        contrat_source=contrat_source, contrat_rounds=contrat_rounds,
        heals_flat=heals_flat,
        res_base=res_base)
    # Push-out (7) / pull-in (8) of an inside target.
    (active, radius, base_radius, anchor, detached, elem, spell_slot,
     spell_id, stride, blocks, rounds, triggered) = aura
    inside, dist_m, _anchor_s = _aura_inside(grid, cell, aura, team, hp)
    in_it = inside[rows, i, tgt]
    dist_it = dist_m[rows, i, tgt]
    rad_i = radius[rows, i]
    steps_out = jnp.maximum(rad_i - dist_it + 1.0, 0.0)
    steps_in = jnp.maximum(dist_it - 1.0, 0.0)
    signed = jnp.where(kind == float(_AK_PUSHOUT), steps_out, -steps_in)
    do_slide = (legal & row_valid & in_it
                & ((kind == float(_AK_PUSHOUT))
                   | (kind == float(_AK_PULLIN)))
                & (jnp.abs(signed) > 0.0))
    cell2, _coll, _cforce, _cslots, _cfill, _cforces = _grid_slide(
        grid, cell, i, tgt, signed, do_slide, hp > 0.0)
    cell2 = _grid_sync_carried(cell2, carried_by)
    cell = jnp.where(row_valid[:, None], cell2, cell)
    # A displaced victim (or its rider) may land inside another aura:
    # sweep every candidate, the once-set still gates re-pays.
    hp, shield, aura, eroded = _aura_fire(
        hp, shield, aura, grid, cell, team,
        row_valid[:, None] & (hp > 0.0) & legal[:, None], power_eff,
        res_eff, eff_max,
        tables, eroded=eroded, erosion_bonus=erosion_bonus,
        contrat_source=contrat_source, contrat_rounds=contrat_rounds,
        heals_flat=heals_flat,
        res_base=res_base)
    return hp, shield, aura, cell, eroded


def _apply_push(pair, caster, tgt, push, landed, legacy, cfg):
    """Push/pull [B]: vector mode moves only the caster-victim pair (both
    entries, symmetrically); legacy mode moves the victim's whole row, which
    is the old scalar update and leaves the caster's next cast untouched."""
    batch, n = pair.shape[0], pair.shape[1]
    idx = jnp.arange(n)
    a = jnp.broadcast_to(idx[None, :, None], (batch, n, n))
    c = jnp.broadcast_to(idx[None, None, :], (batch, n, n))
    t = jnp.broadcast_to(tgt[:, None, None], (batch, n, n))
    vec_touch = (((a == caster) & (c == t)) | ((c == caster) & (a == t))) & (a != c)
    leg_touch = a == t
    touch = jnp.where(legacy[:, None, None], leg_touch, vec_touch) & landed[:, None, None]
    shifted = jnp.clip(pair + push[:, None, None], 1.0, float(cfg.max_dist))
    return jnp.where(touch, shifted, pair)


def initial_state(spec: Dict[str, jax.Array],
                  tables: Dict[str, jax.Array],
                  cfg: Config) -> Dict[str, jax.Array]:
    """Build the first state from an encounter specification.

    Required spec keys (all with a leading batch axis unless noted):
    ``hp, max_hp, ap_max, mp_max, power, res, dist, initiative, alive,
    first_team``. ``alive`` is a boolean/int mask; dead slots must still carry
    finite values so gathers never touch a sentinel. ``power`` is either
    [B, N] scalar (%) -- applied to every element, heals and ticks alike --
    or [B, N, 5] per-element (%) in env element order (neutral slot 0 is
    ignored: neutral reads the earth slot; heals read the fire slot).
    ``dist`` is either pairwise [B, N, N] (``dist[b, i, j]``, symmetric, zero
    diagonal -- the diagonal is forced to 0 here) or the legacy scalar
    [B, N], broadcast row-wise into a matrix and flagged
    ``dist_scalar_legacy`` so ally casts keep the old range bypass bit for bit.
    """
    team = team_of(cfg)
    alive = spec["alive"].astype(bool)
    hp = jnp.where(alive, spec["hp"], 0.0)
    acting = spec["first_team"].astype(jnp.int32)
    ours = team[None, :] == acting[:, None]
    ap = jnp.where(ours & alive, spec["ap_max"], 0.0)
    mp = jnp.where(ours & alive, spec["mp_max"], 0.0)
    batch = hp.shape[0]
    dist_spec = spec["dist"]
    if dist_spec.ndim == 2:
        dist_scalar_legacy = True
        dist_pair = _as_pairwise(dist_spec)
    elif dist_spec.ndim == 3:
        dist_scalar_legacy = False
        eye = jnp.eye(cfg.n_actors, dtype=bool)[None, :, :]
        dist_pair = jnp.where(eye, 0.0, dist_spec)
    else:
        raise ValueError(
            f"spec dist must be [B, N] (legacy scalar) or [B, N, N] "
            f"(pairwise), got shape {dist_spec.shape}")
    state = {
        "hp": hp,
        "max_hp": jnp.maximum(spec["max_hp"], 1.0),
        "ap_max": spec["ap_max"],
        "mp_max": spec["mp_max"],
        "ap": ap,
        "mp": mp,
        "ap_mod": jnp.zeros_like(ap),
        "mp_mod": jnp.zeros_like(ap),
        "mod_rounds": jnp.zeros_like(ap),
        "power": spec["power"],
        "res": spec["res"],
        "dist": dist_pair,
        "dist_scalar_legacy": jnp.full((batch,), dist_scalar_legacy, dtype=bool),
        "initiative": spec["initiative"],
        "alive": alive,
        "team": jnp.broadcast_to(team, (batch, cfg.n_actors)),
        "acting_team": acting,
        "round": jnp.zeros((batch,), dtype=jnp.int32),
        "done": jnp.zeros((batch,), dtype=bool),
        "winner": jnp.full((batch,), -1, dtype=jnp.int32),
    }
    if getattr(cfg, "sequential_casts", False):
        _cand = (state["team"] == state["acting_team"][:, None]) & alive
        state["turn_pos"] = jnp.argmax(_cand.astype(jnp.int32), axis=1).astype(jnp.int32)
        state["actor_done"] = jnp.zeros_like(alive)
        state["moved"] = jnp.zeros_like(alive)
    if all(key in tables for key in SUMMON_TABLES):
        # Per-owner summon pools [B, N] (w49-summonowner): slot i's pool is
        # i's own swarm -- creation scatters to the caster slot, absorb soaks
        # hits aimed at that fighter only, the strike sums alive owners on
        # the acting team, and a summoner's death zeroes its pool with it
        # (game-true: Touch creature summons die with the summoner). Still
        # mean-field bodies rather than actor slots: 8 bodies per cast at 4
        # casts per turn has no slot budget, and a swarm's board effect is
        # standing in front of its owner and adding damage at turn end.
        # LIMITATION (lumped verbatim): bombs/static/slaves/companions use
        # these same tables with no kind distinction, so they share the
        # creature-summon lifecycle here; whether each class dies with its
        # owner is unverified (summonrule-scout REPORT.md S6) -- do not
        # invent distinctions until that capture exists.
        state["pool_hp"] = jnp.zeros((batch, cfg.n_actors))
        state["pool_dmg"] = jnp.zeros((batch, cfg.n_actors))
    if "spell_triggered_start_of_turn" in tables:
        # A start-of-turn damage effect (the client's `triggers="TB"`) lives on the
        # victim: how many of its own turn-starts are left, and how much each one
        # takes. Presence-gated on the table so a corpus without the column has no
        # extra state and plays bit-for-bit like the pre-poison fight.
        state["dot_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["dot_damage"] = jnp.zeros((batch, cfg.n_actors))
        if "spell_triggered_start_of_turn_elem" in tables:
            # Per-element armed tick (already power/resist-priced at arm
            # time, like the scalar tick beside it): [B, N, 5]. The scalar
            # `dot_damage` above stays the stored sum, so existing readers
            # see the same total; the vector is what each element priced.
            state["dot_damage_elem"] = jnp.zeros((batch, cfg.n_actors, 5))
    if "spell_triggered_end_of_turn" in tables:
        # End-of-turn twin (`triggers="TE"`), kept as its own timer rather than a
        # flag on the TB slot: the two fire at opposite boundaries, and one
        # victim can carry both at once without either overwriting the other.
        # Presence-gated just like TB, so a corpus without the column plays
        # bit-for-bit like the pre-TE fight, TB column included.
        state["dot_eot_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["dot_eot_damage"] = jnp.zeros((batch, cfg.n_actors))
        if "spell_triggered_end_of_turn_elem" in tables:
            state["dot_eot_damage_elem"] = jnp.zeros((batch, cfg.n_actors, 5))
    if any(key in tables for key in STATE_TABLES):
        # Presence-gated like the dot timers: a corpus without the columns
        # has no state arrays and plays bit-for-bit like the pre-state fight.
        state["state_id"] = jnp.zeros((batch, cfg.n_actors))
        state["state_rounds"] = jnp.zeros((batch, cfg.n_actors))
    if "spell_shield" in tables:
        # Presence-gated like the timers above: one shield pool per actor,
        # absorbing damage before HP until depleted. The expiry timer
        # (see SHIELD_TABLES) exists only when a duration source is
        # carried; without one the pool never expires, bit for bit.
        state["shield"] = jnp.zeros((batch, cfg.n_actors))
        if "spell_buff_duration" in tables or "spell_duration" in tables:
            state["shield_rounds"] = jnp.zeros((batch, cfg.n_actors))
            # Per-grant expiry slots (see SHIELD_TABLES): G bounded by
            # the table scan -- the `spell_shield` table's spell-slot
            # count S -- so a board's grant state shape is fixed at
            # build from its own tables.
            _sg = (int(tables["spell_shield"].shape[2])
                   if tables["spell_shield"].ndim >= 3 else 1)
            _sg = max(_sg, 1)
            state["shield_grants"] = jnp.zeros((batch, cfg.n_actors, _sg))
            state["shield_grant_rounds"] = jnp.zeros(
                (batch, cfg.n_actors, _sg))
            state["shield_grant_src"] = jnp.full(
                (batch, cfg.n_actors, _sg), -1.0, dtype=jnp.float32)
    if "spell_invis_duration" in tables or (
            "spell_state_add" in tables
            and bool(jnp.any(tables["spell_state_add"] == 150.0))):
        # Presence-gated like shield (see INVIS_TABLES): the rounds pool
        # plus the recorded client level (1 INVISIBLE; 2 DETECTED is
        # never emitted in v1). The `spell_state_add == 150` scan keeps
        # the state_add arm route (effect 150 on the bookkeeping slot)
        # allocatable without creating state on packs carrying no 150
        # row anywhere -- those play bit for bit as before.
        state["invis_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["invis_level"] = jnp.zeros((batch, cfg.n_actors))
    if "level" in spec:
        # Actor level + push stats (w49-fidelity1): presence-gated like
        # the rule columns. Dataset packs carry spec `level` [B, N]
        # (build_dataset); boards without it get no keys and keep the
        # legacy flat collision + stop-at-actor slide bit for bit.
        # `push_damage_bonus`/`push_damage_reduction` (client effects
        # 414-417) have no shipped pack column yet: a spec carrying
        # `push_bonus`/`push_reduction` rows feeds them, absent rows
        # read 0 (the client base with no such buffs).
        state["level"] = jnp.asarray(spec["level"], dtype=jnp.float32)
        state["push_bonus"] = (jnp.asarray(spec["push_bonus"], dtype=jnp.float32)
                               if "push_bonus" in spec
                               else jnp.zeros((batch, cfg.n_actors),
                                              dtype=jnp.float32))
        state["push_reduction"] = (
            jnp.asarray(spec["push_reduction"], dtype=jnp.float32)
            if "push_reduction" in spec
            else jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32))
    # Regime flat stats (w49-foldfix): carried spec keys `heals` (flat
    # heal bonus, client healBonus) and `fixed_damage` (flat damage added
    # pre-resist after the power multiplier) ride into state only when the
    # pack carries them, so legacy boards create no keys and play
    # bit-identical. `crit_chance`/`crit_damage` are carried-only by the
    # same packs with NO consumer here (deferred v19 regime, traced
    # w49-foldfix): Touch crit is additive per spell -- p = 0 if the
    # spell's base cp is 0 else (cp + gear crit_chance), no 50% cap --
    # and the pricing seam already implements exactly that
    # (`live_adapter._crit_probability`: `0 if cp==0 else
    # clamp(cp+bonus,1,100)/100`, bonus = caster_ctx critical_hit),
    # but no generated-pack path ever injects the regime crit stats
    # into caster_ctx (GE fighters carry no crit fields -> bonus 0;
    # BD `_spell_row` prices normal effects only, no crit tier), so
    # shipped EVs are spell-cp-only (weapon 5.65 = .95*5.5+.05*8.5).
    # Env runtime has no crit roll (the sequential stochastic branch
    # rolls inside crit-blended bounds only). Wiring needs builder ctx
    # injection (with the weapon row excluded -- weapon crit damage =
    # its own flat bonus, generic-CD applicability Poutch-open (a), so
    # weapon pricing stays exactly at base) or seeded per-cast rolls
    # in EV mode through the PPO scan. Named dead fields until then;
    # distortion acknowledged, not silent.
    if "heals" in spec:
        state["heals"] = jnp.asarray(spec["heals"], dtype=jnp.float32)
    if "fixed_damage" in spec:
        state["fixed_damage"] = jnp.asarray(spec["fixed_damage"],
                                            dtype=jnp.float32)
    if getattr(cfg, "erosion", True):
        # Per-fighter permanent erosion for this fight (see EROSION_TABLES):
        # `erosion_total` only ever grows, the effective ceiling is derived
        # as max_hp - erosion_total at every consumer, and the 776 bonus
        # pool beside it ticks/expires like the buff pools. Created on
        # every erosion board (base 10% needs no table); a board built
        # with erosion=False carries none of the three keys.
        state["erosion_total"] = jnp.zeros((batch, cfg.n_actors))
        state["erosion_bonus"] = jnp.zeros((batch, cfg.n_actors))
        state["erosion_rounds"] = jnp.zeros((batch, cfg.n_actors))
        # 776 source actor slot per holder (-1 = none recorded; a resumed
        # state without the key default-fills -1 in step, i.e. the client
        # dead/missing-source fallback ticks at the holder's turn start).
        state["erosion_actor_src"] = jnp.full(
            (batch, cfg.n_actors), -1.0, dtype=jnp.float32)
    if any(key in tables for key in PARRY_TABLES):
        # Parry pools (see PARRY_TABLES): presence-gated like the buff
        # pools, so a corpus without the columns has no pool arrays
        # and plays bit-for-bit as before; a resumed hand-built state
        # carrying the keys re-arms the gate in `step`.
        state["parry_ap"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_mp"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_duration"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_trigger_mask"] = jnp.zeros((batch, cfg.n_actors))
        # Standing carriage for instant (`I`, mask-0) parry rows (see
        # PARRY_TABLES): summed signed deltas + one holder-ticked timer
        # beside the triggered pool, created under the same gate.
        state["parry_stand_ap"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_stand_mp"] = jnp.zeros((batch, cfg.n_actors))
        state["parry_stand_rounds"] = jnp.zeros((batch, cfg.n_actors))
    if "pa_dodge" in spec or "pm_dodge" in spec:
        # Base/global parry fold (see PARRY_TABLES): the client grade
        # display adds floor((wisdom + wisdom*level/100)/10) to both
        # paDodge and pmDodge (script.js:48391) -- folded here at build
        # where the spec carries the grade stats. Carried-only: no
        # consumer reads it (ap/mp deltas still land in full).
        _wis = (jnp.asarray(spec["wisdom"], dtype=jnp.float32)
                if "wisdom" in spec
                else jnp.zeros((batch, cfg.n_actors)))
        _lvl = (jnp.asarray(spec["level"], dtype=jnp.float32)
                if "level" in spec
                else jnp.zeros((batch, cfg.n_actors)))
        _fold = jnp.floor((_wis + _wis * _lvl / 100.0) / 10.0)
        _pa = (jnp.asarray(spec["pa_dodge"], dtype=jnp.float32)
               if "pa_dodge" in spec
               else jnp.zeros((batch, cfg.n_actors)))
        _pm = (jnp.asarray(spec["pm_dodge"], dtype=jnp.float32)
               if "pm_dodge" in spec
               else jnp.zeros((batch, cfg.n_actors)))
        state["parry_base_ap"] = _pa + _fold
        state["parry_base_mp"] = _pm + _fold
    if getattr(cfg, "contrat", True) and "spell_ids" in tables:
        # Contrat state (see the CONTRAT_* block): presence-gated on the
        # spell-id carriage a 8731 cast is recognised through, so a
        # board without `spell_ids` (and any legacied fixture) creates
        # no arrays and plays bit-for-bit as before; `contrat=False`
        # creates none either. A resumed hand-built state carrying the
        # keys re-arms the gate in `step` (CONTRAT_STATE_KEYS).
        state["contrat_source"] = jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)
        state["contrat_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["contractueur_target"] = jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)
        state["contrat_hp_cut"] = jnp.zeros((batch, cfg.n_actors))
        state["contrat_hp_rounds"] = jnp.zeros((batch, cfg.n_actors))
    if "flat_reduction" in spec:
        # Target element flat damage reduction characteristic [B, N, 5]
        # in env element order (client NAME_REDUCTION_ELEMENT stats,
        # subtracted pre-resist at S5; w49-damageorder). Spec-gated like
        # the pools: absent, every pricing site reads 0 and plays as
        # before. Physics-only, never observed.
        state["flat_reduction"] = spec["flat_reduction"].astype(jnp.float32)
    if any(key in tables for key in BUFF_POOL_TABLES):
        # Buff/range pools beside shield (see BUFF_POOL_TABLES): resist is a
        # per-element vector like `res`, power/range scalars, one per-spell
        # range slot and one lock slot (last-wins), per-family rounds, and an
        # origin spell id per family for 406 dispel matching.
        state["resist_mod"] = jnp.zeros((batch, cfg.n_actors, 5))
        state["power_mod"] = jnp.zeros((batch, cfg.n_actors))
        state["range_mod"] = jnp.zeros((batch, cfg.n_actors))
        state["range_spell_mod"] = jnp.zeros((batch, cfg.n_actors))
        state["range_spell_ref"] = jnp.zeros((batch, cfg.n_actors))
        state["range_lock_ref"] = jnp.zeros((batch, cfg.n_actors))
        state["range_lock_val"] = jnp.zeros((batch, cfg.n_actors))
        state["resist_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["power_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["range_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["range_spell_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["resist_source"] = jnp.zeros((batch, cfg.n_actors))
        state["power_source"] = jnp.zeros((batch, cfg.n_actors))
        state["range_source"] = jnp.zeros((batch, cfg.n_actors))
        state["range_spell_source"] = jnp.zeros((batch, cfg.n_actors))
        # Buff-pool source ACTOR slot per holder (-1 = none recorded ->
        # holder-turn fallback tick, the client dead/missing-source rule
        # at L60764; w49-damageorder). The `*_source` arrays above keep
        # the origin SPELL id for dispel matching.
        for _k in ("resist_actor_src", "power_actor_src", "range_actor_src",
                   "range_spell_actor_src"):
            state[_k] = jnp.full((batch, cfg.n_actors), -1.0,
                                 dtype=jnp.float32)
    if any(key in tables for key in MULT_TABLES):
        # Multiplier pools beside the buff pools (see MULT_TABLES): signed
        # stat deltas per channel [B, N, 5] per side, one rounds timer per
        # side. Presence-gated exactly like the buff pools.
        state["dealt_mult"] = jnp.zeros((batch, cfg.n_actors, 5))
        state["received_mult"] = jnp.zeros((batch, cfg.n_actors, 5))
        state["dealt_mult_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["received_mult_rounds"] = jnp.zeros((batch, cfg.n_actors))
    if any(key in tables for key in TRIGGER_TABLES):
        # Trigger-rule state (see PUNISHMENT_TABLES): punishment cap +
        # accumulator per actor, and the one spell-scoped charge slot.
        # Presence-gated like the pools: a corpus without the columns
        # carries none of the five keys and plays bit for bit.
        state["punishment_accum"] = jnp.zeros((batch, cfg.n_actors))
        state["punishment_cap"] = jnp.zeros((batch, cfg.n_actors))
        state["charge_mod"] = jnp.zeros((batch, cfg.n_actors))
        state["charge_ref"] = jnp.zeros((batch, cfg.n_actors))
        state["charge_rounds"] = jnp.zeros((batch, cfg.n_actors))
    if any(key in tables for key in LIMIT_TABLES):
        # Presence-gated like the dot/state timers: a corpus without the
        # columns has no counter arrays and plays bit-for-bit as before.
        # `spell_max_cast_turn` counts a spell slot's casts inside the
        # actor's current turn, `spell_max_cast_target` the same per chosen
        # target (per-turn scope: the official characteristic is "number of
        # casts per turn per target"), `spell_max_cast_fight` for the whole
        # fight. `cast_cooldowns` starts at the shipped initial cooldown.
        # `cast_turn_seen` tracks whether an actor's first turn has begun
        # (see `_limits_at_boundary`): the opening team's first turn starts
        # here at fight start, so their flag is preset; every other actor's
        # first turn starts at the first flip into their team. A cast arms
        # the same counter with `max(global_cooldown, min_cast_interval)`
        # (see `LIMIT_TABLES`), so the interval decrements once per caster
        # turn start exactly like a cooldown of the same length.
        s_dim = tables["spell_ap"].shape[2] if "spell_ap" in tables else cfg.spells
        state["cast_turn_counts"] = jnp.zeros((batch, cfg.n_actors, s_dim))
        state["cast_target_counts"] = jnp.zeros(
            (batch, cfg.n_actors, s_dim, cfg.n_actors))
        state["cast_fight_counts"] = jnp.zeros((batch, cfg.n_actors, s_dim))
        if "spell_initial_cooldown" in tables:
            state["cast_cooldowns"] = jnp.maximum(
                jnp.asarray(tables["spell_initial_cooldown"], dtype=jnp.float32), 0.0)
        else:
            state["cast_cooldowns"] = jnp.zeros((batch, cfg.n_actors, s_dim))
        state["cast_turn_seen"] = ours & alive
    if "cell" in spec:
        # Grid mode (presence-gated like SUMMON/STATE, but on the spec):
        # per-actor arena cells + one map id per row. Referenced arenas are
        # loaded lazily and stacked once; state["arena_id"] is remapped to
        # the local stack index (-1 = pairwise fallback row, e.g. a capture
        # with no recorded map). Grid rows derive `dist` from cells here and
        # the pairwise delta path never touches them again. A spec without
        # `cell` gets no grid state at all -- legacy boards bit-identical.
        import numpy as _np
        cell_np = _np.asarray(spec["cell"]).astype(_np.int32)
        if "arena_id" in spec:
            arena_np = _np.asarray(spec["arena_id"]).astype(_np.int32).reshape(-1)
        else:
            arena_np = _np.full((batch,), -1, dtype=_np.int32)
        uniq = sorted({int(x) for x in arena_np if int(x) >= 0})
        if uniq:
            arenas = [_grid_arenas.get_arena(m, with_los=True) for m in uniq]
            dstack = _np.stack([a.dist for a in arenas])
            lstack = _np.stack([a.los for a in arenas])
            wstack = _np.stack([a.walkable for a in arenas])
            nstack = _np.stack([a.neigh for a in arenas])
            local_of = {m: k for k, m in enumerate(uniq)}
            arena_local = _np.asarray([local_of.get(int(x), -1) for x in arena_np],
                                      dtype=_np.int32)
        else:
            dstack = _np.full((1, 560, 560), _grid_arenas.UNREACHABLE,
                              dtype=_np.int16)
            lstack = _np.zeros((1, 560, 560), dtype=bool)
            wstack = _np.zeros((1, 560), dtype=bool)
            nstack = _np.full((1, 560, 4), -1, dtype=_np.int32)
            arena_local = _np.full((batch,), -1, dtype=_np.int32)
            uniq = []
        state["cell"] = jnp.asarray(cell_np)
        # Teleport/swap/carry state, created iff the spec carries `cell`
        # (never table-gated): history-stack top scalarized to prev_cell
        # (-1 = empty), the turn-start snapshot seeded at the spawn cell,
        # and carried_by (-1 = not carried, else the carrier's slot).
        state["prev_cell"] = jnp.full(cell_np.shape, -1, dtype=jnp.int32)
        state["turn_start_cell"] = jnp.asarray(cell_np, dtype=jnp.int32)
        state["carried_by"] = jnp.full(cell_np.shape, -1, dtype=jnp.int32)
        if "spell_zone_kind" in tables:
            # Zone entities, created iff the spec carries `cell` AND
            # the zone tables are present (see ZONE_TABLES): per-cell
            # kind/owner/dmg/elem/spell/endturn/rounds, empty cells
            # reading kind 0 / owner -1.
            state["zone_kind_cell"] = jnp.zeros((batch, _ZONE_CELLS),
                                                dtype=jnp.int32)
            state["zone_owner"] = jnp.full((batch, _ZONE_CELLS), -1,
                                           dtype=jnp.int32)
            state["zone_dmg"] = jnp.zeros((batch, _ZONE_CELLS),
                                          dtype=jnp.float32)
            state["zone_elem"] = jnp.zeros((batch, _ZONE_CELLS),
                                           dtype=jnp.int32)
            state["zone_spell"] = jnp.zeros((batch, _ZONE_CELLS),
                                            dtype=jnp.int32)
            state["zone_endturn_cell"] = jnp.zeros((batch, _ZONE_CELLS),
                                                   dtype=jnp.int32)
            state["zone_rounds"] = jnp.zeros((batch, _ZONE_CELLS),
                                             dtype=jnp.int32)
            state["zone_combo"] = jnp.zeros((batch, _ZONE_CELLS),
                                            dtype=jnp.int32)
            _zstack = (batch, _ZONE_CELLS, _ZONE_STACK_SLOTS)
            state["zone_stack_kind"] = jnp.zeros(_zstack, dtype=jnp.int32)
            state["zone_stack_owner"] = jnp.full(_zstack, -1,
                                                 dtype=jnp.int32)
            state["zone_stack_dmg"] = jnp.zeros(_zstack, dtype=jnp.float32)
            state["zone_stack_elem"] = jnp.zeros(_zstack, dtype=jnp.int32)
            state["zone_stack_spell"] = jnp.zeros(_zstack, dtype=jnp.int32)
            state["zone_stack_endturn"] = jnp.zeros(_zstack,
                                                    dtype=jnp.int32)
            state["zone_stack_rounds"] = jnp.zeros(_zstack, dtype=jnp.int32)
            state["zone_stack_combo"] = jnp.zeros(_zstack, dtype=jnp.int32)
        if (getattr(cfg, "aura", True) and "spell_aura_kind" in tables
                and "spell_aura_ring_dmg" in tables):
            # Living Aura marks (see the AURA_* block): per-source
            # state beside the zone cells, created iff the spec
            # carries `cell` AND the planned aura tables are present
            # (no shipped pack emits them yet -- the builder carries
            # only the deferred row `aura` flag); `aura=False` or a
            # pairwise board creates no arrays and plays bit-for-bit
            # as before. A resumed hand-built state carrying the
            # keys re-arms the gate in step (AURA_STATE_KEYS).
            state["aura_active"] = jnp.zeros((batch, cfg.n_actors),
                                             dtype=bool)
            state["aura_radius"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_base_radius"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_anchor"] = jnp.full(
                (batch, cfg.n_actors), -1, dtype=jnp.int32)
            state["aura_detached"] = jnp.zeros((batch, cfg.n_actors),
                                               dtype=bool)
            state["aura_elem"] = jnp.zeros((batch, cfg.n_actors),
                                           dtype=jnp.int32)
            state["aura_spell_slot"] = jnp.full(
                (batch, cfg.n_actors), -1, dtype=jnp.int32)
            state["aura_spell_id"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_stride"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_blocks"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_rounds"] = jnp.zeros((batch, cfg.n_actors))
            state["aura_triggered"] = jnp.zeros(
                (batch, cfg.n_actors, cfg.n_actors), dtype=bool)
        state["arena_id"] = jnp.asarray(arena_local)
        state["arena_dist_stack"] = jnp.asarray(dstack)
        state["arena_los_stack"] = jnp.asarray(lstack)
        state["arena_walk_stack"] = jnp.asarray(wstack)
        state["arena_neigh_stack"] = jnp.asarray(nstack)
        state["arena_pool_ids"] = jnp.asarray(
            _np.asarray(uniq, dtype=_np.int32))
        pair_np = _np.array(dist_pair, copy=True)
        for b in range(batch):
            loc = int(arena_local[b])
            if loc < 0:
                continue
            cb = cell_np[b]
            valid = cb >= 0
            if not valid.any():
                continue
            sub = dstack[loc][_np.clip(cb, 0, 559)[:, None],
                              _np.clip(cb, 0, 559)[None, :]].astype(_np.float32)
            sub = _np.clip(sub, 0.0, float(cfg.max_dist))
            ok = valid[:, None] & valid[None, :]
            pair_np[b] = _np.where(ok, sub, pair_np[b])
            pair_np[b][_np.arange(cfg.n_actors), _np.arange(cfg.n_actors)] = 0.0
        state["dist"] = jnp.asarray(pair_np)
        state["dist_scalar_legacy"] = jnp.where(
            jnp.asarray(arena_local) >= 0, False,
            state["dist_scalar_legacy"])
        # Origin spell id of the current state-slot occupant, so a 406 can
        # dispel it by casting spell id (client removes by castingSpell.id).
        state["state_source"] = jnp.zeros((batch, cfg.n_actors))
    if "cell_obs" in spec:
        # S6 own-cell observation marker (presence-gated like rule_kind,
        # references never value): forwarded into the state so `observe`
        # end-appends the 5-dim cell block. Stamped by the allocation
        # sites that build cell_obs packs; a spec without the key keeps
        # its legacy width bit for bit, cell physics or not.
        state["cell_obs"] = jnp.asarray(spec["cell_obs"]).astype(jnp.int32)
    if any(key in tables for key in (*DURATION_CUT_TABLES, *DISPEL_TABLES, *ROLL_CLAMP_TABLES, *STEAL_TABLES, *HOT_TABLES, *IMMUNITY_TABLES, *COOLDOWN_MOD_TABLES)):
        # Timers for the 1075/406/781-782/1044/HoT families, all physics-only.
        # *_source holds the origin casting spell id (from `spell_ids`) so 406
        # can match; -1 means "unknown / no origin".
        n = cfg.n_actors
        state.setdefault("dot_rounds", jnp.zeros((batch, n)))
        state.setdefault("dot_damage", jnp.zeros((batch, n)))
        state.setdefault("dot_eot_rounds", jnp.zeros((batch, n)))
        state.setdefault("dot_eot_damage", jnp.zeros((batch, n)))
        state.setdefault("state_id", jnp.zeros((batch, n)))
        state.setdefault("state_rounds", jnp.zeros((batch, n)))
        state.setdefault("state_source", jnp.zeros((batch, n)))
        state["dot_source"] = jnp.zeros((batch, n))
        state["dot_eot_source"] = jnp.zeros((batch, n))
        state["hot_rounds"] = jnp.zeros((batch, n))
        state["hot_heal"] = jnp.zeros((batch, n))
        state["hot_source"] = jnp.zeros((batch, n))
        state["hot_eot_rounds"] = jnp.zeros((batch, n))
        state["hot_eot_heal"] = jnp.zeros((batch, n))
        state["hot_eot_source"] = jnp.zeros((batch, n))
        state["clamp_min_rounds"] = jnp.zeros((batch, n))
        state["clamp_max_rounds"] = jnp.zeros((batch, n))
        state["immunity_spell_id"] = jnp.zeros((batch, n))
        state["immunity_rounds"] = jnp.zeros((batch, n))
        # Slot dimension is the spell-table width (cfg.spells), NOT
        # cfg.n_spells (spells+pass): the limits block above already set
        # this counter at that width (seeded from spell_initial_cooldown),
        # and overwriting it here wiped the initial cooldowns and broke
        # every [B, S]-shaped consumer (cooldown-mod broadcast, masks).
        _cd_dim = tables["spell_ap"].shape[2] if "spell_ap" in tables else cfg.spells
        state.setdefault("cast_cooldowns", jnp.zeros((batch, n, _cd_dim)))
    if "rule_kind" in spec:
        # Rule columns are corpus-level, not per-spell: one boss rule per actor slot.
        state["rule_kind"] = spec["rule_kind"].astype(jnp.int32)
        for key in ("rule_p1", "rule_p2", "rule_p3"):
            if key in spec:
                state[key] = spec[key].astype(jnp.float32)
            else:
                state[key] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        state["rule_window"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        state["rule_progress"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        state["res_strip"] = jnp.zeros((batch, cfg.n_actors, 5), dtype=jnp.float32)
        state["strip_rounds"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        state["boss_dmg_taken"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        state["elem_mask"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.int32)
        state["ap_spent"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
        if "pool_hp" in state:
            state["pool_bodies"] = jnp.zeros((batch, cfg.n_actors), dtype=jnp.float32)
    if all(key in spec for key in TACKLE_STATE_KEYS):
        # Tackle stats (see TACKLE_STATE_KEYS): final block/evade per
        # actor, builder-folded agility/10 included. Both keys or neither:
        # a spec carrying only one (or only `agility`, whose base stats env
        # cannot know) stays on the legacy walk -- presence-gated off,
        # bit-identical. Static for the fight in v1 (no buff coupling);
        # step carries them through the {**state} out dict untouched.
        for key in TACKLE_STATE_KEYS:
            state[key] = jnp.asarray(spec[key], dtype=jnp.float32)
    if "monster_id" in spec:
        # Actor creature/species ids (`creatureGenericId`, 0 = player or
        # unresolved), carried for the kill gate's `F<id>` check
        # (KILL_GATE_TABLES). Pack specs have carried `monster_id`
        # [B, N] since packs2; a spec without it keeps the legacy
        # species-less state -- the gate then reads species 0, so an
        # F-token kill never fires and an A-token kill fires exactly as
        # before (documented in `_kill_fires`). Static identity: step
        # carries it through the {**state} out dict untouched.
        state["monster_id"] = jnp.asarray(spec["monster_id"], dtype=jnp.int32)
    return state


def _take_actor_spell(tables: Dict[str, jax.Array], i: int,
                      spell: jax.Array) -> Dict[str, jax.Array]:
    """Gather spell columns for actor slot ``i`` at the chosen spell index.

    All tables are [B, N, S]; ``spell`` is [B]. The result is [B] per field. The four mechanic
    columns are optional: a corpus that predates them gets zeros, and zeros are exactly what the
    old arithmetic assumed, so the same boards must still play out identically.
    """
    b = jnp.arange(spell.shape[0])
    last = tables["spell_ap"].shape[2] - 1
    idx = jnp.minimum(spell, last)      # pass has no column; gather is harmless
    out = {
        "ap": tables["spell_ap"][b, i, idx],
        "rmin": tables["spell_rmin"][b, i, idx],
        "rmax": tables["spell_rmax"][b, i, idx],
        "damage": tables["spell_damage"][b, i, idx],
        "heal": tables["spell_heal"][b, i, idx],
        "element": tables["spell_element"][b, i, idx],
        "ally": tables["spell_ally"][b, i, idx],
    }
    for out_key, table_key, default in (
            ("ap_delta", "spell_ap_delta", 0.0), ("mp_delta", "spell_mp_delta", 0.0),
            ("push", "spell_push", 0.0), ("duration", "spell_duration", 0.0),
            ("triggered_start_of_turn", "spell_triggered_start_of_turn", 0.0),
            ("triggered_end_of_turn", "spell_triggered_end_of_turn", 0.0),
            ("triggered_start_of_turn_heal", "spell_triggered_start_of_turn_heal", 0.0),
            ("triggered_end_of_turn_heal", "spell_triggered_end_of_turn_heal", 0.0),
            ("state_add", "spell_state_add", 0.0),
            ("state_remove", "spell_state_remove", 0.0),
            ("state_duration", "spell_state_duration", 0.0),
            ("self_damage", "spell_self_damage", 0.0),
            ("self_heal", "spell_self_heal", 0.0),
            ("bodies", "spell_summon_bodies", 0.0), ("summon_hp", "spell_summon_hp", 0.0),
            ("summon_damage", "spell_summon_damage", 0.0),
            ("shield", "spell_shield", 0.0),
            ("erosion_pct", "spell_erosion_pct", 0.0),
            ("erosion_duration", "spell_erosion_duration", 0.0),
            ("eroded_pct", "spell_eroded_pct", 0.0),
            ("eroded_elem", "spell_eroded_elem", 0.0),
            ("splash_pct", "spell_splash_pct", 0.0),
            ("parry_ap", "spell_parry_ap", 0.0),
            ("parry_mp", "spell_parry_mp", 0.0),
            ("parry_duration", "spell_parry_duration", 0.0),
            ("parry_trigger_mask", "spell_parry_trigger_mask", 0.0),
            ("max_cast_turn", "spell_max_cast_turn", 0.0),
            ("max_cast_target", "spell_max_cast_target", 0.0),
            ("max_cast_fight", "spell_max_cast_fight", 0.0),
            ("initial_cooldown", "spell_initial_cooldown", 0.0),
            ("global_cooldown", "spell_global_cooldown", 0.0),
            ("min_cast_interval", "spell_min_cast_interval", 0.0),
            ("cast_in_line", "spell_cast_in_line", False),
            ("cast_in_diagonal", "spell_cast_in_diagonal", False),
            ("test_los", "spell_test_los", False),
            ("kill", "spell_kill", False),
            ("kill_enemy", "spell_kill_enemy", 0.0),
            ("kill_summoner", "spell_kill_summoner", 0.0),
            ("duration_cut", "spell_duration_cut", 0.0),
            ("dispel_spell", "spell_dispel_spell", 0.0),
            ("dispel_all", "spell_dispel_all", 0.0),
            ("roll_clamp", "spell_roll_clamp", 0.0),
            ("roll_clamp_duration", "spell_roll_clamp_duration", 0.0),
            ("steal_damage", "spell_steal_damage", 0.0),
            ("steal_element", "spell_steal_element", 0.0),
            ("immunity_spell", "spell_immunity_spell", 0.0),
            ("immunity_duration", "spell_immunity_duration", 0.0),
            ("cooldown_mod_spell", "spell_cooldown_mod_spell", 0.0),
            ("cooldown_mod", "spell_cooldown_mod", 0.0),
            ("cooldown_set", "spell_cooldown_set", -1.0),
            ("spell_id", "spell_ids", -1.0),
            ("dmg_min", "spell_dmg_min", 0.0),
            ("dmg_max", "spell_dmg_max", 0.0),
            ("buff_ap", "spell_buff_ap", 0.0),
            ("buff_mp", "spell_buff_mp", 0.0),
            ("buff_power", "spell_buff_power", 0.0),
            ("range_delta", "spell_range_delta", 0.0),
            ("range_spell_delta", "spell_range_spell_delta", 0.0),
            ("range_spell", "spell_range_spell", 0.0),
            ("range_steal", "spell_range_steal", 0.0),
            ("range_lock", "spell_range_lock", 0.0),
            ("range_lock_spell", "spell_range_lock_spell", 0.0),
            ("punishment_cap", "spell_punishment_cap", 0.0),
            ("charge_basic", "spell_charge_basic", 0.0),
            ("charge_spell", "spell_charge_spell", 0.0),
            ("charge_duration", "spell_charge_duration", 0.0),
            # Absent table reads boostable (1.0): explicit-False rows were
            # already priced 0 at emission, so an absent gate applies the
            # emitted delta exactly as today.
            ("range_can_boost", "spell_range_can_boost", 1.0),
            ("teleport_kind", "spell_teleport_kind", 0.0),
            ("teleport_ref", "spell_teleport_ref", 0.0),
            ("swap", "spell_swap", 0.0),
            ("carry", "spell_carry", 0.0),
            ("throw", "spell_throw", 0.0),
            ("zone_kind", "spell_zone_kind", 0.0),
            ("zone_radius", "spell_zone_radius", 0.0),
            ("zone_shape", "spell_zone_shape", 0.0),
            # Zone grammar columns (w52 zonesenv): absent tables read
            # 0, which is the legacy min-0/width-0 raster bit for bit.
            ("zone_min_size", "spell_zone_min_size", 0.0),
            ("zone_width", "spell_zone_width", 0.0),
            ("zone_min_width", "spell_zone_min_width", 0.0),
            ("zone_damage", "spell_zone_damage", 0.0),
            ("zone_spell", "spell_zone_spell", 0.0),
            ("zone_endturn", "spell_zone_endturn", 0.0),
            ("zone_duration", "spell_zone_duration", 0.0),
            ("zone_elem", "spell_zone_elem", 0.0),
            ("aura_kind", "spell_aura_kind", 0.0),
            ("aura_radius", "spell_aura_radius", 0.0),
            ("aura_delta", "spell_aura_delta", 0.0),
            ("aura_elem", "spell_aura_elem", 0.0),
            ("aura_spell", "spell_aura_spell", 0.0),
            ("aura_duration", "spell_aura_duration", 0.0),
            ("aura_stride", "spell_aura_stride", 0.0),
            ("aura_blocks", "spell_aura_blocks", 0.0)):
        if table_key in tables:
            out[out_key] = tables[table_key][b, i, idx]
        else:
            out[out_key] = jnp.full((b.shape[0],), default)
    # Per-element vectors [B, 5]: gathered only when the corpus carries
    # them, else None -- the `is not None` checks at the cast sites are
    # Python branches on table presence (like every `has_*` gate), and
    # None selects the legacy scalar arithmetic bit for bit.
    for out_key, table_key in (
            ("damage_elem", "spell_damage_elem"),
            ("triggered_start_of_turn_elem", "spell_triggered_start_of_turn_elem"),
            ("triggered_end_of_turn_elem", "spell_triggered_end_of_turn_elem"),
            ("self_damage_elem", "spell_self_damage_elem"),
            ("mult_dealt", "spell_mult_dealt"),
            ("mult_received", "spell_mult_received"),
            ("buff_resist", "spell_buff_resist")):
        out[out_key] = tables[table_key][b, i, idx] if table_key in tables else None
    # Buff duration is None when the table is absent (arm sites fall back to
    # `duration`); a carried 0 there falls back the same way at the arm site.
    out["buff_duration"] = (tables["spell_buff_duration"][b, i, idx]
                            if "spell_buff_duration" in tables else None)
    # Zone LoS likewise None-when-absent: the raster site gates the
    # (static + dynamic) centre->cell LoS filter on it, so boards
    # without spell_zone_los pay nothing and rasterise as today.
    out["zone_los"] = (tables["spell_zone_los"][b, i, idx]
                       if "spell_zone_los" in tables else None)
    # Kill-gate creature vector [B, K] (KILL_GATE_TABLES): gathered only
    # when the corpus carries it, else None -- the `is not None` check at
    # the kill sites mirrors `has_killgate` (tables), the Python branch
    # that keeps the legacy trace bit-identical.
    out["kill_creatures"] = (tables["spell_kill_creatures"][b, i, idx]
                             if "spell_kill_creatures" in tables else None)
    # Same None-when-absent contract: the arm sites must tell a carried
    # 0 (spell carries no invisibility) from a pack with no invisibility
    # column at all (fall back to the effect-150 state_add route).
    out["invis_duration"] = (tables["spell_invis_duration"][b, i, idx]
                             if "spell_invis_duration" in tables else None)
    # Multiplier durations likewise None when absent (arm sites fall back
    # to `duration`, then to the buff-duration fallback chain).
    out["mult_dealt_duration"] = (
        tables["spell_mult_dealt_duration"][b, i, idx]
        if "spell_mult_dealt_duration" in tables else None)
    out["mult_received_duration"] = (
        tables["spell_mult_received_duration"][b, i, idx]
        if "spell_mult_received_duration" in tables else None)
    # Punishment duration is None when the table is absent (the arm site
    # falls back to the buff duration, like `buff_duration` above).
    out["punishment_duration"] = (
        tables["spell_punishment_duration"][b, i, idx]
        if "spell_punishment_duration" in tables else None)
    # Best-element / heal-routing scalars (BEST_ELEM_TABLES /
    # HEAL_ROUTE_TABLES): None when the family table is absent, selecting
    # the legacy arithmetic at every cast site bit for bit -- the same
    # presence pattern as the per-element vectors below.
    for out_key, table_key in (
            ("best_damage", "spell_best_damage"),
            ("heal_elem", "spell_heal_elem"),
            ("heal_pct", "spell_heal_pct"),
            ("heal_bonus", "spell_heal_bonus"),
            # MP-based / no-boost / dispatch-heal scalars (MP_BASED_TABLES /
            # NO_BOOST_TABLES / HEAL_DISPATCH_TABLES): same None-when-absent
            # contract, so legacy boards keep the pre-w52 pricing verbatim.
            ("mp_damage", "spell_mp_damage"),
            ("mp_damage_elem", "spell_mp_damage_elem"),
            ("no_boost", "spell_no_boost"),
            ("steal_no_boost", "spell_steal_no_boost"),
            ("heal_dispatch_pct", "spell_heal_dispatch_pct")):
        out[out_key] = (tables[table_key][b, i, idx]
                        if table_key in tables else None)
    if ("spell_self_damage_elem" in tables
            and tables["spell_self_damage_elem"].ndim == 3):
        # Legacy live_adapter emission: a scalar dominant-element index per
        # spell ([B, N, S]), not amounts. Expand at ingestion to the
        # canonical per-element amounts [B, 5] -- one-hot at the index,
        # weighted by the paired `spell_self_damage` amount (zero when that
        # table is absent) -- so the vector sums to the scalar column
        # exactly like `damage_elem` sums to `damage`.
        elem_idx = jnp.clip(
            tables["spell_self_damage_elem"][b, i, idx].astype(jnp.int32), 0, 4)
        if "spell_self_damage" in tables:
            amt = tables["spell_self_damage"][b, i, idx]
        else:
            amt = jnp.zeros((b.shape[0],), dtype=jnp.float32)
        out["self_damage_elem"] = (jnp.arange(5) == elem_idx[:, None]
                                   ).astype(amt.dtype) * amt[:, None]
    return out


def _pool_rounds_after(old, armed, dur):
    """Rounds after arming one pool slot: max(old, dur) on an arm, verbatim
    old otherwise -- except a permanent slot, which stores -1 outright: a
    negative dur (the permanent -1), or a permanent old (-1) re-armed with
    a finite dur, stays -1, so a finite grant never shortens a permanent
    component to its own timer (max(-1, dur) would expire it). `dur` <= 0
    non-negative arms floor at 1 (a 0-duration row still lasts the holder's
    current turn boundary, the ap_mod precedent)."""
    return jnp.where(armed,
                     jnp.where((dur < 0.0) | (old < 0.0), -1.0,
                               jnp.maximum(old, jnp.maximum(dur, 1.0))),
                     old)


def _pool_boundary(team, alive, src, event_team, running):
    """Source-anchored tick boundary [B, N] for the TEAM step
    (w49-damageorder; client script.js:60086 turn-start decrement,
    L60753-64 SOURCE mode, L61124-25 duration rules).

    One team step aggregates every actor of the acting team, so a
    fighter's turn start is the flip INTO that fighter's team
    (`event_team` = the incoming acting team, `running` = the fight was
    not already done at step entry). An entry ticks when its SOURCE
    actor's team turn starts; when the source is dead/missing/unrecorded
    (-1, the client `!aliveSource` clause at L60764) it falls back to
    ticking at the HOLDER's team turn start. Permanent -1 rounds never
    move under either anchor (`_pool_tick` skips non-positive rounds)."""
    bidx = jnp.arange(team.shape[0])
    sidx = jnp.clip(src.astype(jnp.int32), 0, team.shape[1] - 1)
    src_alive = alive[bidx[:, None], sidx]
    src_ok = (src >= 0.0) & (src < float(team.shape[1])) & src_alive
    src_team = team[bidx[:, None], sidx]
    src_start = running[:, None] & (src_team == event_team[:, None])
    holder_start = running[:, None] & (team == event_team[:, None])
    return jnp.where(src_ok, src_start, holder_start)


def _pool_boundary_seq(alive, src, dest, event):
    """Source-anchored tick boundary [B, N] for the SEQUENTIAL step: a
    micro-step's turn-start event is the transition of `turn_pos` to
    `dest` (per-actor advance within a team, or the flip's first actor
    of the incoming team), gated on `event` (advance|flip). An entry
    ticks at its SOURCE actor's turn start; dead/missing/unrecorded
    sources (-1) fall back to the HOLDER's turn start (L60764)."""
    sidx = jnp.clip(src.astype(jnp.int32), 0, alive.shape[1] - 1)
    src_alive = alive[jnp.arange(alive.shape[0])[:, None], sidx]
    src_ok = (src >= 0.0) & (src < float(alive.shape[1])) & src_alive
    src_start = event[:, None] & (dest[:, None] == sidx)
    holder = jnp.arange(alive.shape[1])[None, :]
    holder_start = event[:, None] & (holder == dest[:, None])
    return jnp.where(src_ok, src_start, holder_start)


def _pool_tick(rounds, pool, boundary):
    """One acted-boundary tick for a buff/range pool family: decrement
    positive rounds at `boundary`, zero the pool where the timer reaches 0
    (a rounds==0 pool is cleaned at the same boundary). Permanent -1 never
    decrements and never expires. Returns (new_rounds, new_pool); a [B,N,5]
    pool broadcasts the expiry mask over its element axis. The boundary is
    now source-anchored (`_pool_boundary`/`_pool_boundary_seq`), not the
    holder's acted mask; `_pool_tick` itself is anchor-agnostic."""
    new_rounds = jnp.where(boundary & (rounds > 0.0), rounds - 1.0, rounds)
    expired = boundary & (rounds >= 0.0) & (new_rounds <= 0.0)
    if pool.ndim == 3:
        expired = expired[:, :, None]
    return new_rounds, jnp.where(expired, 0.0, pool)


def _shield_grant_arm(amounts, rounds, srcs, rows, recip, src_actor,
                      amount, dur, gained):
    """Record one shield grant in the recipient's padded grant slots
    (see SHIELD_TABLES): `amounts`/`rounds`/`srcs` are [B, N, G], the
    grant lands in the first empty slot (rounds == 0 and amount == 0),
    or -- when all G slots are live -- evicts the earliest-expiring
    finite slot (permanent -1 slots key last; all-permanent evicts
    slot 0). `dur` resolves like the scalar mirror beside it: negative
    (permanent) or 0 (unrecorded) stores -1, positive floors at 1.
    `src_actor` is the caster's python slot. Returns the three
    mutated arrays."""
    g = amounts.shape[2]
    amt_r = jnp.take_along_axis(amounts, recip[:, None, None], axis=1)[:, 0]
    rnd_r = jnp.take_along_axis(rounds, recip[:, None, None], axis=1)[:, 0]
    src_r = jnp.take_along_axis(srcs, recip[:, None, None], axis=1)[:, 0]
    slot_ar = jnp.arange(g)[None, :]
    empty = (rnd_r == 0.0) & (amt_r == 0.0)
    free = jnp.min(jnp.where(empty, slot_ar, g), axis=1)
    evict = jnp.argmin(jnp.where(rnd_r < 0.0, 1e9, rnd_r), axis=1)
    slot = jnp.where(free < g, free, evict)
    write = (slot_ar == slot[:, None]) & gained[:, None]
    new_rnd = jnp.where(dur < 0.0, -1.0,
                        jnp.where(dur == 0.0, -1.0, jnp.maximum(dur, 1.0)))
    amt_r = jnp.where(write, amount[:, None], amt_r)
    rnd_r = jnp.where(write, new_rnd[:, None], rnd_r)
    src_r = jnp.where(write, jnp.full_like(src_r, float(src_actor)), src_r)
    return (at(amounts)[rows, recip].set(amt_r),
            at(rounds)[rows, recip].set(rnd_r),
            at(srcs)[rows, recip].set(src_r))


def _shield_grant_boundary_team(srcs, team, alive, event_team, running):
    """Per-grant source turn-start boundary [B, N, G] for the TEAM
    step (see `_pool_boundary`): a grant ticks when its SOURCE
    actor's team turn starts (the flip into that team); dead /
    missing / unrecorded sources (-1, script.js:60764) fall back to
    the HOLDER's team turn start."""
    b, n, _g = srcs.shape
    sidx = jnp.clip(srcs, 0, n - 1).astype(jnp.int32)
    src_alive = jnp.take_along_axis(
        jnp.broadcast_to(alive[:, None, :], (b, n, n)), sidx, axis=2)
    src_ok = (srcs >= 0.0) & (srcs < float(n)) & src_alive
    src_team = jnp.take_along_axis(
        jnp.broadcast_to(team[:, None, :], (b, n, n)), sidx, axis=2)
    src_start = running[:, None, None] & (src_team == event_team[:, None, None])
    holder_start = running[:, None, None] & (team == event_team[:, None])[:, :, None]
    return jnp.where(src_ok, src_start, holder_start)


def _shield_grant_tick(amounts, rounds, srcs, shield, boundary):
    """Spend one source turn-start tick on every grant slot and
    subtract each expired grant's own delta from the scalar pool,
    clamped >= 0 (script.js:61361-64, :61383-85). Permanent -1
    rounds never move. Returns (amounts, rounds, srcs, shield)."""
    new_rounds = jnp.where(boundary & (rounds > 0.0), rounds - 1.0, rounds)
    expired = boundary & (rounds >= 0.0) & (new_rounds <= 0.0)
    delta = jnp.sum(jnp.where(expired, amounts, 0.0), axis=2)
    shield = jnp.maximum(shield - delta, 0.0)
    amounts = jnp.where(expired, 0.0, amounts)
    rounds = jnp.where(expired, 0.0, new_rounds)
    srcs = jnp.where(expired, -1.0, srcs)
    return amounts, rounds, srcs, shield


def _shield_grant_tick_seq(amounts, rounds, srcs, shield, alive, dest,
                           event):
    """Seq twin of the team grant tick (see `_pool_boundary_seq`):
    a grant ticks at its SOURCE actor's turn-start transition
    (`event` = advance|flip onto `dest`); dead/missing/unrecorded
    sources fall back to the HOLDER's turn start (script.js:60764)."""
    b, n, _g = srcs.shape
    sidx = jnp.clip(srcs, 0, n - 1).astype(jnp.int32)
    src_alive = jnp.take_along_axis(
        jnp.broadcast_to(alive[:, None, :], (b, n, n)), sidx, axis=2)
    src_ok = (srcs >= 0.0) & (srcs < float(n)) & src_alive
    src_start = event[:, None, None] & (dest[:, None, None] == sidx)
    holder = jnp.arange(n)[None, :, None]
    holder_start = event[:, None, None] & (holder == dest[:, None, None])
    boundary = jnp.where(src_ok, src_start, holder_start)
    return _shield_grant_tick(amounts, rounds, srcs, shield, boundary)


def _parry_on_hit(ap, mp, ap_mod, mp_mod, mod_rounds,
                  parry_ap, parry_mp, parry_rounds, parry_duration,
                  parry_mask,
                  rows, i, tgt, landed, damage, element):
    """Triggered parry (see PARRY_TABLES): a readiness hit on the
    holder pool punishes the attacker `i` through the ap_mod/mp_mod
    pools. `landed`/`damage`/`element` are this cast repetition's
    hostile instant-cast facts (post-resist scalar damage, dominant
    spell element); `tgt` is the holder slot. Fires at most once per
    repetition: the mask bit is read on the dominant element only,
    so a multi-element vector spell still fires once. Returns the
    five mutated arrays (pools untouched -- firing does not spend
    the holder's parry; it expires on the holder's own boundary).
    The attacker duration is the pool's ARMED duration
    (`parry_duration`, the arming row's own), not its remaining
    rounds: a self-armed pool has already spent one round at the
    granting turn's boundary, and a remaining-rounds mod would
    expire at the attacker's own acted boundary before its refill
    ever read it."""
    ap_tgt = parry_ap[rows, tgt]
    mp_tgt = parry_mp[rows, tgt]
    rounds_tgt = parry_rounds[rows, tgt]
    dur_tgt = parry_duration[rows, tgt]
    elem = jnp.clip(element.astype(jnp.int32), 0, 4)
    bit = jnp.mod(jnp.floor(parry_mask[rows, tgt]
                            / jnp.power(2.0, elem.astype(jnp.float32))), 2.0)
    active = (rounds_tgt != 0.0) & ((ap_tgt != 0.0) | (mp_tgt != 0.0))
    fires = (landed & (damage > 0.0) & active & (bit > 0.5)
             & (tgt != i))
    ap_mod = at(ap_mod)[rows, i].add(jnp.where(fires, ap_tgt, 0.0))
    mp_mod = at(mp_mod)[rows, i].add(jnp.where(fires, mp_tgt, 0.0))
    # Immediate current application, the ap_delta arm's fidelity1
    # semantics: current ap/mp move by the same delta once, clamped
    # >= 0; the refill still reads ap_max+ap_mod, so no double count.
    ap = at(ap)[rows, i].set(jnp.maximum(
        ap[rows, i] + jnp.where(fires, ap_tgt, 0.0), 0.0))
    mp = at(mp)[rows, i].set(jnp.maximum(
        mp[rows, i] + jnp.where(fires, mp_tgt, 0.0), 0.0))
    # Shared mod timer refreshed to the pool's armed duration (a
    # permanent pool arms a permanent attacker mod).
    mod_rounds = at(mod_rounds)[rows, i].set(
        _pool_rounds_after(mod_rounds[rows, i], fires, dur_tgt))
    return ap, mp, ap_mod, mp_mod, mod_rounds


def _parry_arm(parry_ap, parry_mp, parry_rounds, parry_duration,
               parry_mask,
               stand_ap, stand_mp, stand_rounds,
               rows, tgt, legal, f_ap, f_mp, f_dur, f_mask):
    """Arm/refresh the target's parry carriage from one legal cast
    (see PARRY_TABLES): rows split on their priced readiness mask.
    Triggered rows (mask != 0) keep the reactive pool exactly as
    before: signed deltas ADD (the buff-pool rule), rounds refresh
    by max with -1 permanent sticky, and the readiness mask is
    overwritten by the arming triggered row's mask (one slot, the
    state precedent -- the newest triggered source defines
    readiness). Instant rows (mask == 0, the `I` case) fold into the
    standing carriage instead: signed deltas ADD to
    `stand_ap`/`stand_mp` under one max-refresh timer, and never
    touch the pool or its mask, so an instant arm cannot disarm a
    live triggered readiness by overwriting its mask to 0. Runs
    after the cast's own hit, so a damage+parry cast never fires on
    the pool it just armed. Returns the eight mutated arrays."""
    armed = legal & ((f_ap != 0.0) | (f_mp != 0.0))
    triggered = armed & (f_mask != 0.0)
    instant = armed & (f_mask == 0.0)
    parry_ap = at(parry_ap)[rows, tgt].add(jnp.where(triggered, f_ap, 0.0))
    parry_mp = at(parry_mp)[rows, tgt].add(jnp.where(triggered, f_mp, 0.0))
    parry_rounds = at(parry_rounds)[rows, tgt].set(
        _pool_rounds_after(parry_rounds[rows, tgt], triggered, f_dur))
    parry_duration = at(parry_duration)[rows, tgt].set(
        jnp.where(triggered, f_dur, parry_duration[rows, tgt]))
    parry_mask = at(parry_mask)[rows, tgt].set(
        jnp.where(triggered, f_mask, parry_mask[rows, tgt]))
    stand_ap = at(stand_ap)[rows, tgt].add(jnp.where(instant, f_ap, 0.0))
    stand_mp = at(stand_mp)[rows, tgt].add(jnp.where(instant, f_mp, 0.0))
    stand_rounds = at(stand_rounds)[rows, tgt].set(
        _pool_rounds_after(stand_rounds[rows, tgt], instant, f_dur))
    return (parry_ap, parry_mp, parry_rounds, parry_duration, parry_mask,
            stand_ap, stand_mp, stand_rounds)


def _contrat_mult(contrat_source, contrat_rounds, team, rows, tgt, i):
    """Spell-damage received multiplier [B] for actor `i` casting on
    `tgt`: 1.05 while `tgt` carries an active Contrat whose source sits
    on the attacker's team (the caster or an ally), else 1.0 -- the
    effect-2814 x(100 - (-5))/100 post-resist factor (see CONTRAT_*).
    `i` is a python slot int; `tgt`/`rows` are [B] index arrays."""
    src = contrat_source[rows, tgt]
    src_c = jnp.clip(src, 0, team.shape[1] - 1)
    active = (src >= 0) & (contrat_rounds[rows, tgt] != 0.0)
    gated = active & (team[rows, src_c] == team[rows, i])
    # Percent points (105.0 gated / 100.0 plain), applied as
    # floor(damage * pct / 100) at the sites: the float32 factor
    # 1.05 itself floors 100 -> 104.99999 -> 104, the integer-scaled
    # form is exact.
    return jnp.where(gated, 100.0 + CONTRAT_SPELL_RESIST_PCT, 100.0)


def _mult_factors(dealt_mult, received_mult, dist, rows, i, tgt):
    """(dealt_pct, received_pct) percent-point factors [B] for actor `i`
    casting on `tgt` (see MULT_TABLES): E = caster dealt[Melee|Distance]
    + dealt[Spells], S = target received[Melee|Distance] + received[Spells]
    (client :87072, melee iff pairwise dist<=1); dealt pays
    max(100+E, 0) pre-resist (:86726, floored at zero like the client's
    unsigned-number clamp), received pays max(100-S, 0) post-resist
    (:87160 with the :87093 flip). Percent-points form (not a 1.05 float)
    keeps integer percents exact under the sites' floors, the
    `_contrat_mult` precedent. `i` is a python slot int; `tgt`/`rows` are
    [B] index arrays."""
    chan = jnp.where(dist[rows, i, tgt] <= 1.0, _MULT_MELEE, _MULT_DISTANCE)
    e_dealt = (dealt_mult[rows, i, chan] + dealt_mult[rows, i, _MULT_SPELLS])
    e_recv = (received_mult[rows, tgt, chan]
              + received_mult[rows, tgt, _MULT_SPELLS])
    return (jnp.maximum(100.0 + e_dealt, 0.0),
            jnp.maximum(100.0 - e_recv, 0.0))


def _contrat_on_death(hp, ap_mod, mod_rounds, contrat_source,
                      contrat_rounds, contractueur_target, team, rows,
                      tgt, killer_team, alive_pre):
    """Contract bookkeeping for a target that died this cast/landing.

    Shared by the instant-cast sites (victim `tgt`, killer team = the
    acting caster's) and the walk-landing trap site (victim = the
    walking actor, killer team = the trap owner's). Any death of a
    contracted target clears the Contract and the caster's
    Contractueur link; a kill credited to the source's team grants
    the caster the sourced temporary AP bonus (ap_mod pool, rounds
    refreshed to CONTRAT_KILL_AP_ROUNDS via the pool rule). `tgt` is
    a [B] index array or a python slot int; `alive_pre`/`killer_team`
    are [B]. Returns the six mutated arrays (hp untouched)."""
    src = contrat_source[rows, tgt]
    src_c = jnp.clip(src, 0, hp.shape[1] - 1)
    killed = (alive_pre & (hp[rows, tgt] <= 0.0) & (src >= 0)
              & (contrat_rounds[rows, tgt] != 0.0))
    credit = killed & (killer_team == team[rows, src_c])
    ap_mod = at(ap_mod)[rows, src_c].add(
        jnp.where(credit, CONTRAT_KILL_AP, 0.0))
    mod_rounds = at(mod_rounds)[rows, src_c].set(
        _pool_rounds_after(mod_rounds[rows, src_c], credit,
                           CONTRAT_KILL_AP_ROUNDS))
    contrat_source = at(contrat_source)[rows, tgt].set(
        jnp.where(killed, -1, contrat_source[rows, tgt]))
    contrat_rounds = at(contrat_rounds)[rows, tgt].set(
        jnp.where(killed, 0.0, contrat_rounds[rows, tgt]))
    holder = contractueur_target[rows, src_c]
    contractueur_target = at(contractueur_target)[rows, src_c].set(
        jnp.where(killed & (holder == tgt), -1, holder))
    return (hp, ap_mod, mod_rounds, contrat_source, contrat_rounds,
            contractueur_target)


def _contrat_arm(hp, max_hp, contrat_source, contrat_rounds,
                 contractueur_target, contrat_hp_cut, contrat_hp_rounds,
                 rows, i, tgt, legal, cast_spell_id):
    """Spell 8731 arming / recast / move semantics for one landed cast
    by actor `i` on `tgt` (see the CONTRAT_* block for the traced
    sub-spell payloads). Fresh cast applies Contrat (-1 permanent)
    to the target and Contractueur to the caster, stealing the
    target from any previous caster (whose link clears). Recast on
    the held target removes the Contract and penalises the caster;
    cast on a new target moves it (old cleared) with the same
    penalty: current HP -= floor(20% of base max) (floored at 1 for
    a living caster), tracked in `contrat_hp_cut` for the sourced
    2-turn temporary, restored by `_contrat_boundary`."""
    held = contractueur_target[rows, i]
    is_c = legal & (cast_spell_id == CONTRAT_SPELL_ID)
    same = is_c & (held == tgt)
    apply = is_c & ~same
    pen = is_c & (held >= 0)
    old = jnp.clip(held, 0, hp.shape[1] - 1)
    clr_old = pen & (contrat_source[rows, old] == i)
    contrat_source = at(contrat_source)[rows, old].set(
        jnp.where(clr_old, -1, contrat_source[rows, old]))
    contrat_rounds = at(contrat_rounds)[rows, old].set(
        jnp.where(clr_old, 0.0, contrat_rounds[rows, old]))
    prev = contrat_source[rows, tgt]
    prev_c = jnp.clip(prev, 0, hp.shape[1] - 1)
    steal = apply & (prev >= 0) & (prev != i)
    contractueur_target = at(contractueur_target)[rows, prev_c].set(
        jnp.where(steal, -1, contractueur_target[rows, prev_c]))
    amt = jnp.floor(max_hp[rows, i] * CONTRAT_RECAST_HP_PCT / 100.0)
    hp_i = hp[rows, i]
    # The cut is a stat malus floored at 1 HP for a living caster, so it
    # cannot kill by construction; track the ACTUAL deducted amount only
    # (hp_i already at 1 -> deducted 0) -- tracking full `amt` would
    # restore HP never taken on expiry (100 HP, amt 200 -> restored 201).
    new_hp_i = jnp.maximum(hp_i - amt, 1.0)
    deducted = jnp.where(hp_i > 0.0, hp_i - new_hp_i, 0.0)
    hp = at(hp)[rows, i].set(jnp.where(
        pen, jnp.where(hp_i > 0.0, new_hp_i, hp_i),
        hp_i))
    contrat_hp_cut = at(contrat_hp_cut)[rows, i].add(
        jnp.where(pen, deducted, 0.0))
    contrat_hp_rounds = at(contrat_hp_rounds)[rows, i].set(
        _pool_rounds_after(contrat_hp_rounds[rows, i], pen,
                           CONTRAT_RECAST_HP_ROUNDS))
    contrat_source = at(contrat_source)[rows, tgt].set(
        jnp.where(apply, i, contrat_source[rows, tgt]))
    contrat_rounds = at(contrat_rounds)[rows, tgt].set(
        jnp.where(apply, -1.0, contrat_rounds[rows, tgt]))
    contractueur_target = at(contractueur_target)[rows, i].set(
        jnp.where(apply, tgt, jnp.where(same, -1, held)))
    return (hp, contrat_source, contrat_rounds, contractueur_target,
            contrat_hp_cut, contrat_hp_rounds)


def _contrat_boundary(contrat_source, contrat_rounds,
                      contractueur_target, contrat_hp_cut,
                      contrat_hp_rounds, hp, eff_max, alive, acted):
    """Acted-boundary tick for both contrat pools (team and sequential
    twins share it; `acted` is the holder-team-acted mask, `eff_max`
    the erosion-aware HP ceiling for the penalty restore).

    Timed Contrat rounds (only a hand-carried state carries a finite
    value -- 8731 arms permanent -1) decrement on the TARGET holder's
    acted boundary and clear source + Contractueur link at 0. The
    recast HP cut ticks on the CASTER's acted boundary (same mask:
    acted is per-actor team equality) and restores its amount,
    capped at `eff_max`, when its rounds expire. Death clears beside
    the other pools: a dead target's Contract and a dead caster's
    held link drop, and any holder link whose target is no longer
    sourced by the holder is invalidated; a dead caster's HP cut
    clears without restore.
    # BLOCKED-rider: glyph-tick kills and non-target rider-landing trap
    # kills clear Contrat via the dead-clear below, without AP credit --
    # killer-team attribution plumbing at those sites is still pending."""
    batch, n = contrat_source.shape
    dec = acted & (contrat_rounds > 0.0)
    new_rounds = jnp.where(dec, contrat_rounds - 1.0, contrat_rounds)
    expired = dec & (new_rounds <= 0.0)
    contrat_rounds = jnp.where(expired, 0.0, new_rounds)
    contrat_source = jnp.where(expired, -1, contrat_source)
    held_c = jnp.clip(contractueur_target, 0, n - 1)
    held_expired = (contractueur_target >= 0) & jnp.take_along_axis(
        expired[:, :, None], held_c[:, :, None], axis=1)[:, :, 0]
    contractueur_target = jnp.where(held_expired, -1,
                                    contractueur_target)
    dec_hp = acted & (contrat_hp_rounds > 0.0)
    new_hp_rounds = jnp.where(dec_hp, contrat_hp_rounds - 1.0,
                              contrat_hp_rounds)
    exp_hp = dec_hp & (new_hp_rounds <= 0.0)
    hp = jnp.where(exp_hp & alive,
                   jnp.minimum(hp + contrat_hp_cut, eff_max), hp)
    contrat_hp_cut = jnp.where(exp_hp, 0.0, contrat_hp_cut)
    contrat_hp_rounds = jnp.where(exp_hp, 0.0, new_hp_rounds)
    dead = ~alive
    src_c = jnp.clip(contrat_source, 0, n - 1)
    src_dead = (contrat_source >= 0) & jnp.take_along_axis(
        dead[:, :, None], src_c[:, :, None], axis=1)[:, :, 0]
    contrat_source = jnp.where(dead | src_dead, -1, contrat_source)
    contrat_rounds = jnp.where(dead | src_dead, 0.0, contrat_rounds)
    held_src = jnp.take_along_axis(
        contrat_source[:, :, None], held_c[:, :, None], axis=1)[:, :, 0]
    holders = jnp.broadcast_to(jnp.arange(n)[None, :], (batch, n))
    invalid = (contractueur_target >= 0) & ((held_src != holders)
                                            | dead)
    contractueur_target = jnp.where(invalid, -1, contractueur_target)
    contrat_hp_cut = jnp.where(dead, 0.0, contrat_hp_cut)
    contrat_hp_rounds = jnp.where(dead, 0.0, contrat_hp_rounds)
    return (contrat_source, contrat_rounds, contractueur_target,
            contrat_hp_cut, contrat_hp_rounds, hp)
def _trigger_gain(accum, cap, nominal, active):
    """Punishment-power accrual from one nominal hit (see TRIGGER_TABLES):
    +nominal per HP taken, floored so the accumulator never exceeds the
    armed cap, zero while the punishment is not live on the victim.
    Broadcastable; returns (new_accum, delta) with the delta ready to add
    into `power_mod`."""
    room = jnp.maximum(cap - accum, 0.0)
    delta = jnp.where(active, jnp.minimum(jnp.maximum(nominal, 0.0), room),
                      0.0)
    return accum + delta, delta


def erosion_rate(bonus):
    """Permanent fraction of one hit's HP-bound damage taken.

    Client `J = (10 + erosionPercentBonus)/100` (beautified/script.js
    :87161): base 10% from the first hit, `bonus` in percent points
    from effect 776 while active on the victim. w52-fix-pricing: the
    old [0, 50]% clip is REMOVED -- the preview never clamps and the
    <=50% cap was a server-cap assumption with no probe behind it
    (SERVERCHECKLIST row 11). The floor at 0 stays (a bonus below -10
    cannot un-erode). unverified: behaviour at bonus > 40 (rate above
    50%) -- the clip question needs a live carrier (row 11, NEEDS-LIVE);
    env follows the uncapped preview until then."""
    return jnp.maximum((10.0 + bonus) / 100.0, 0.0)


def _erode_amount(bonus, loss):
    """One hit's booked erosion: `floor(loss * (10+bonus)/100)`.

    ULP guard (w52-fix-erosionulp): compute `loss * (10+bonus) / 100`
    -- percent points BEFORE the division -- plus a 1e-4 guard inside
    the floor, never `floor(erosion_rate(bonus) * loss)`. In compiled
    float32 (jit/lax.scan training rollouts) XLA reassociates
    `rate * loss` to just below integer boundaries the eager path
    lands exactly on: 10 * 0.1 compiles to 0.99999994 (floor 0, not
    1) and 50 * 0.8 to 39.999996 (floor 39, not 40). The direct form
    is exact for integer-valued products (100/100 = 1, 4000/100 = 40
    in float32 under both eager and compiled evaluation), and the
    1e-4 guard absorbs any remaining sub-1e-4 float32 deficit at a
    boundary without moving non-boundary products (the row-10
    witnesses 47->4, 19->1, 56->5, 49->4 sit >= 0.1 below their next
    integer). The pct floor at 0 matches `erosion_rate`."""
    pct = jnp.maximum(10.0 + bonus, 0.0)
    return jnp.floor(jnp.maximum(loss, 0.0) * pct / 100.0 + 1e-4)


def _eff_max(max_hp, eroded):
    """Effective HP ceiling for a fighter: base max minus the permanent
    erosion accumulated this fight (`erosionLifePoints = baseMax -
    effectiveMax`, script.js:86649), floored at 1. Base `max_hp` is
    never mutated; every caller derives the ceiling from `eroded`.
    Touch floor (w49-erosiontouch): erosion NEVER kills -- the
    effective max can be cut to 1 but never to (or below) 0, so a
    lethal damage hit is always required to finish the target.
    (script.js has no such floor -- it is a damage preview, and
    `effectiveMaxLifePoints` there is server/state-derived.)"""
    return jnp.maximum(max_hp - eroded, 1.0)


def _erode_at(eroded, bonus, rows, tgt, loss):
    """Add one hit's erosion at slot `tgt` (`[B]` indices or one int).

    `loss` is the nominal damage of the hit at the client's booking
    point (script.js:87163): post-resist (post-resist Q), after
    summon-pool absorb (pool mass never reaches the fighter, so it
    erodes nothing -- the env abstraction of summons-as-actors), but
    BEFORE shield absorption (w49-fidelity1: the shield-absorbed part
    erodes too; the client preview Q never sees the shield). Not
    capped at the victim's remaining HP -- a killing blow erodes by
    its full presented loss, exactly as the nominal `dealt` the rest
    of the cast arithmetic already carries. w52-fix-pricing: the
    booking is `floor(loss * (10+bonus)/100)` PER HIT on the loss
    actually booked -- the server fit is ANSWERED at bonus 0
    (SERVERCHECKLIST row 10: permanent_damages = floor(loss*0.1),
    47 -> 4, 19 -> 1, 56 -> 5 over trials2/3 LifePointsLost rows;
    the preview accrual `spellErosionLifePoints += Q*J` at :87163 is
    the float twin the server truncates per hit). The w49
    base-resist repricing at the direct cast sites is removed with
    it: those sites now hand in the effective-resist nominal (the
    same `hit` the payout booked, less pool absorb). The amount
    comes from `_erode_amount` (w52-fix-erosionulp ULP guard:
    percent points before /100, +1e-4 inside the floor) so a
    true-boundary product books correctly in compiled code too."""
    return at(eroded)[rows, tgt].add(
        _erode_amount(bonus[rows, tgt], loss))


def _erode_vec(eroded, bonus, loss):
    """Vector twin of `_erode_at`: per-actor bonus and loss `[B, N]`
    (boundary ticks, pool strikes, glyphs, measured zone deltas).
    Same booking point: nominal post-resist, pre-shield damage --
    zone-segment callers pass HP loss PLUS shield spent in the
    segment to reconstruct it (w49-fidelity1). Per-hit floor like
    `_erode_at` (w52-fix-pricing; SERVERCHECKLIST row 10) via the
    shared `_erode_amount` ULP guard (w52-fix-erosionulp)."""
    return eroded + _erode_amount(bonus, loss)


def _cap_at_eff(hp, max_hp, eroded, rows, tgt):
    """Clamp slot `tgt`'s (`[B]` indices) current HP to its ceiling
    after this hit's erosion: heals and shield restores in the same
    cast cannot sit above the lowered bar. Touch floor
    (w49-erosiontouch): a still-living fighter (cur > 0 before the
    clamp) is never clamped below 1 -- erosion alone cannot kill;
    a cur already at/below 0 (damage kill) stays dead."""
    eff_t = _eff_max(max_hp[rows, tgt], _gather_target(eroded, tgt))
    cur = hp[rows, tgt]
    capped = jnp.minimum(cur, eff_t)
    capped = jnp.where(cur > 0.0, jnp.maximum(capped, 1.0), capped)
    return at(hp)[rows, tgt].set(capped)


def _rmax_eff(rmax, rmin, can_boost, spell_id, range_mod_c, spell_mod_c,
              spell_ref_c, lock_ref_c, lock_val_c):
    """Effective max range for one (caster, spell) under the range pools.

    Client formula (SPEC s1.5): a boostable spell -- static
    `spell_range_can_boost`, or unlocked by a 282 lock (-1) on this spell id,
    and not locked by 2995 (+1) -- applies caster pool + ref-matched
    per-spell pool, floored at max(rmin, min(rmax, 1)). A non-boostable
    spell still takes its explicit 281/294 per-spell delta (floored at
    rmin) unless locked. A zero total delta is the identity on rmax, so a
    zeroed pool board is bit-identical even where rmax < rmin rows exist.
    All inputs broadcast against each other."""
    sid = spell_id
    valid_sid = (sid >= 0.0) & (lock_ref_c != 0.0)
    spell_match = (spell_ref_c != 0.0) & (sid >= 0.0) & (spell_ref_c == sid)
    lock_match = valid_sid & (lock_ref_c == sid)
    spill = jnp.where(spell_match, spell_mod_c, 0.0)
    locked = lock_match & (lock_val_c > 0.0)
    boostable = ((can_boost > 0.0) | (lock_match & (lock_val_c < 0.0))) & ~locked
    delta = range_mod_c + spill
    eff_boost = jnp.maximum(rmax + delta, jnp.maximum(rmin, jnp.minimum(rmax, 1.0)))
    eff_static = jnp.maximum(rmax + spill, rmin)
    eff = jnp.where(locked, rmax, jnp.where(boostable, eff_boost, eff_static))
    eff = jnp.where(boostable & (delta == 0.0), rmax, eff)
    eff = jnp.where(~boostable & ~locked & (spill == 0.0), rmax, eff)
    return eff


def _rmax_eff_grid(state, tables, rmax_grid):
    """[B,N,S] effective rmax under the state's range pools, or `rmax_grid`
    unchanged when the state carries no pools (legacy identity)."""
    if "range_mod" not in state:
        return rmax_grid
    shape = rmax_grid.shape
    batch, n = shape[0], shape[1]
    sid = (tables["spell_ids"] if "spell_ids" in tables
           else jnp.full(shape, -1.0))
    can = (tables["spell_range_can_boost"] if "spell_range_can_boost" in tables
           else jnp.ones(shape))
    def _pool(key):
        v = state.get(key, jnp.zeros((batch, n)))
        return jnp.broadcast_to(v[:, :, None], shape)
    vals = jnp.broadcast_arrays(rmax_grid,
                                jnp.broadcast_to(tables["spell_rmin"], shape),
                                jnp.broadcast_to(can, shape),
                                jnp.broadcast_to(sid, shape),
                                _pool("range_mod"), _pool("range_spell_mod"),
                                _pool("range_spell_ref"), _pool("range_lock_ref"),
                                _pool("range_lock_val"))
    return _rmax_eff(*vals)


def _limit_ok(f, cast_turn, cast_target, cast_fight, cast_cd, rows, i, idx, tgt):
    """All shipped limits for one cast of actor `i` slot `idx` on `tgt`: [B] bool.

    A limit <= 0 is unlimited. The per-target count is keyed by the chosen
    target slot regardless of team, so ally/self/enemy casts all count.
    Per-target scope is LIVE-PROVEN (serverprobe R4-7, trials4): the key
    is per-(spell, target) within a turn (second cast on A rejected, same
    turn cast on B free), resets per turn, and a cell-form cast counts
    against the actor standing on that cell -- in env action space the
    target cell is the occupant slot's cell (`tgt_cell = cell[tgt]`), so
    keying on `tgt` is exactly the occupant keying. Per-turn / per-fight
    / cooldown semantics are unchanged (0 = unlimited).
    """
    turn_ok = (f["max_cast_turn"] <= 0.0) | (cast_turn[rows, i, idx] < f["max_cast_turn"])
    fight_ok = (f["max_cast_fight"] <= 0.0) | (cast_fight[rows, i, idx] < f["max_cast_fight"])
    tgt_ok = ((f["max_cast_target"] <= 0.0)
              | (cast_target[rows, i, idx, tgt] < f["max_cast_target"]))
    return turn_ok & fight_ok & tgt_ok & (cast_cd[rows, i, idx] <= 0.0)


def _limits_at_boundary(cast_turn, cast_target, cast_cd, cast_seen, mask):
    """Turn-start limit bookkeeping at a team flip, for actors under `mask`.

    A flip *is* the incoming actors' turn start -- the same boundary `step`
    already refills AP/MP and ticks start-of-turn effects on -- so doing the
    bookkeeping here (in the previous step) rather than inside the upcoming
    step keeps `action_masks` and `step` reading the same counters between
    steps. Per-turn and per-target counts reset to zero. Cooldowns decrement
    by one turn -- except on an actor's first turn start, which the initial
    cooldown is measured from fight start, not spent by it: an initial
    cooldown of 1 still blocks the actor's first turn (opening-team actors
    have `cast_turn_seen` preset by `initial_state`, everyone else's first
    boundary only sets it). A cast's global cooldown / min-cast interval is
    set during the turn, so it first decrements at the caster's next
    turn-start boundary (1 blocks only the rest of the casting turn).
    """
    cast_turn = jnp.where(mask[:, :, None], 0.0, cast_turn)
    cast_target = jnp.where(mask[:, :, None, None], 0.0, cast_target)
    dec = mask & cast_seen
    cast_cd = jnp.where(dec[:, :, None],
                        jnp.maximum(cast_cd - 1.0, 0.0), cast_cd)
    cast_seen = cast_seen | mask
    return cast_turn, cast_target, cast_cd, cast_seen


def _limits_apply_cast(f, legal, cast_turn, cast_target, cast_fight, cast_cd,
                       rows, i, idx, tgt):
    """Count one legal cast against every limit and arm its cooldown.

    The armed value is `max(global_cooldown, min_cast_interval)`: the
    client's `getCooldown` formula blocks until `interval` caster turns
    have elapsed since the cast, which is the same counter a global
    cooldown of that length arms (see `LIMIT_TABLES`). A negative global
    cooldown (`-1` on 133 levels) arms nothing on its own -- the client
    falls back to `minCastInterval` there, and so does the max.
    """
    one = jnp.where(legal, 1.0, 0.0)
    cast_turn = at(cast_turn)[rows, i, idx].add(one)
    cast_target = at(cast_target)[rows, i, idx, tgt].add(one)
    cast_fight = at(cast_fight)[rows, i, idx].add(one)
    trigger = jnp.maximum(
        jnp.where(f["global_cooldown"] > 0.0, f["global_cooldown"], 0.0),
        jnp.where(f["min_cast_interval"] > 0.0, f["min_cast_interval"], 0.0))
    cast_cd = at(cast_cd)[rows, i, idx].set(
        jnp.where(legal & (trigger > 0.0), trigger,
                  cast_cd[rows, i, idx]))
    return cast_turn, cast_target, cast_fight, cast_cd


def _gather_target(field: jax.Array, target: jax.Array) -> jax.Array:
    """field [B, N, ...] -> [B, ...] at a per-row target index."""
    b = jnp.arange(field.shape[0])
    return field[b, target]


def _kill_fires(landed, f, tgt, monster_id, has_killgate,
                rule_kind=None, rule_window=None):
    """Whether this cast's 141 kill actually fires on the target (both
    step twins share this one gate, w49-killgate).

    Base: `landed` (legal & non-ally) & `kill > 0`, exactly the pre-gate
    kill block. With the gate tables present (`has_killgate`), the
    spell's decoded mask (`KILL_GATE_TABLES`, mechanics.kill_mask_columns)
    decides per `verifySpellEffectMask` (script.js:66354-66478):

    * Category first (`:66382-88`: no token admitting the target's
      category -> false before any detailed token is evaluated): an
      opposing ACTOR target requires an `A`/`M` permit
      (`kill_enemy`), whatever `F`/`P` tokens ride along -- the
      summon-replace masks (`a,F3287`, `a,P,F4230`, `a,F4771,P`,
      `a,P,F4763` &c) therefore never fire on a boss/enemy actor, even
      one whose species happens to match an `F` id.
    * Then `F<creatureId>`: when present, the target actor's
      `monster_id` must be one of the spell's F ids (`:66435-36`;
      multiple F tokens OR) -- the legit enemy form is `A,F<id>`.
    * Then `P` (summoner relation, `:66448-49`): a `P` token blocks
      actor targets outright (no opposing actor is the caster, the
      caster's summon or a summon-of-summon; shipped census: 0 spells
      mix an `A`/`M` token with `P`, so this never blocks a legit
      shipped enemy kill). Self-`C` kills remain the documented loss
      (`landed` already excludes ally/self casts).
    Columns are unions over the spell's priced 141 rows, so the
    conjunction is per-spell, not per-row; the shipped census above
    (no spell mixes an enemy row with a `P`/`F`-own row) keeps that
    dormant.
    * Species-less state (`monster_id` absent, read as 0): an F-token
      kill never fires (no actor matches); an A-token kill fires as
      before. Legacy packs with NO gate tables (`has_killgate` False)
      keep the unconditional pre-gate behaviour bit for bit -- the
      documented fallback, so old packs do not change fights until
      regen emits the gate columns.

    Boss-rule invulnerability also blocks the kill (the pre-gate block
    sat after `_rule_cast` and zeroed HP through an invuln window the
    damage path respected; REPORT.md section 1): `rule_kind`/
    `rule_window` are the step-local arrays, passed only under
    `has_rules` so the no-rule trace stays identical."""
    fire = landed & (f["kill"] > 0)
    if has_killgate:
        creatures = f["kill_creatures"]                      # [B, K], 0-padded
        has_f = jnp.any(creatures > 0, axis=1)
        if monster_id is not None:
            species = _gather_target(monster_id, tgt)        # [B]
        else:
            species = jnp.zeros(creatures.shape[0], dtype=jnp.int32)
        f_match = jnp.any((creatures > 0)
                          & (creatures == species[:, None].astype(creatures.dtype)),
                          axis=1)
        enemy_ok = (f["kill_enemy"] > 0) & ~(f["kill_summoner"] > 0)
        fire = fire & enemy_ok & jnp.where(has_f, f_match,
                                           jnp.ones_like(f_match))
    if rule_kind is not None:
        invuln = (((_gather_target(rule_kind, tgt) == _R_INVULN)
                   | (_gather_target(rule_kind, tgt) == _R_SUMMON_VULN))
                  & (_gather_target(rule_window, tgt) <= 0.0))
        fire = fire & ~invuln
    return fire


def _element_resist(res: jax.Array, target: jax.Array,
                    element: jax.Array) -> jax.Array:
    """Per-row resistance for the target and element (percent, may be negative)."""
    row = _gather_target(res, target)                 # [B, E]
    safe = jnp.clip(element.astype(jnp.int32), 0, row.shape[1] - 1)
    picked = jnp.take_along_axis(row, safe[:, None], axis=1)
    return picked[:, 0]


# Element order is the corpus-wide one (`build_dataset.ELEMENTS`, the `res`
# columns, `spell_element`): neutral 0, earth 1, fire 2, water 3, air 4.
# Character stats map onto elements as strength -> earth (and neutral),
# intelligence -> fire (and heals), chance -> water, agility -> air, so a
# per-element power vector is read through exactly that mapping.
_HEAL_POWER_INDEX = 2  # fire/intelligence slot: heals scale on intelligence


def _power_row_pick(power_row: jax.Array, element: jax.Array) -> jax.Array:
    """One actor's power (%) for a spell element: ``power_row`` is [B] (scalar
    power, broadcast to every element) or [B, 5] (per-element power). Neutral
    (element 0) reads the earth slot (1), because neutral damage scales with
    strength; the neutral slot (0) of a vector is therefore never read."""
    if power_row.ndim == 1:
        return power_row
    idx = jnp.clip(element.astype(jnp.int32), 0, power_row.shape[1] - 1)
    idx = jnp.where(idx == 0, 1, idx)
    return jnp.take_along_axis(power_row, idx[:, None], axis=1)[:, 0]


def _power_for(power: jax.Array, i: int, element: jax.Array) -> jax.Array:
    """Actor ``i``'s power (%) for ``element`` ([B] per row). ``power`` is
    [B, N] scalar (the legacy shape: one number, applied to every element,
    bit-identical to the pre-vector arithmetic) or [B, N, 5] per-element in
    env element order. Scalar stays [B, N] in the state on purpose: the
    broadcast is logical (this picker), so the `power.ndim == 3` gates in
    `observe`/`train` still tell a legacy board from a vector board."""
    return _power_row_pick(power[:, i], element)


def _heal_stat_row(power_row: jax.Array) -> jax.Array:
    """One actor row's INT heal stat (%): scalar rows read themselves;
    per-element rows read the fire/intelligence slot minus slot 0.
    Retained for the heuristic mirror (heuristic.py) and INT-row
    bit-identity reference: the env cast sites now route legacy heals
    by element through `_heal_routed_power` (w52-healshield), of which
    this is the fire-slot special case. Slot 0 anchors the scalar power
    base on folded rows (150) and is 0 on budget-split rows, so the
    difference is the fire element stat alone -- heals scale on the
    element stat, not on %power (client `_getComputedHealDamages`:
    floor(heal*(100+stat)/100) + healBonus, stat = heal element's stat,
    int by default)."""
    if power_row.ndim == 1:
        return power_row
    return jnp.maximum(
        power_row[:, _HEAL_POWER_INDEX] - power_row[:, 0], 0.0)


def _heal_power(power: jax.Array, i: int) -> jax.Array:
    """Actor ``i``'s heal-scaling stat (see `_heal_stat_row`)."""
    return _heal_stat_row(power[:, i])


def _best_element(power_row: jax.Array) -> jax.Array:
    """Best-element pick ([B] env element index 1..4) for one actor row.

    Client `getElementEffect` (script.js:66529-33): candidates in
    earth/fire/water/air order, a challenger replaces the incumbent iff
    stat strictly greater, or stat equal and its element damage bonus
    strictly greater (`n[a] === n[s] && o[a] < o[s] ? a = s : n[a] < n[s]
    && (a = s)`). Env state carries no separate damage-bonus channel
    (see BEST_ELEM_TABLES), so the second key is absent and equal slots
    keep the incumbent -- `jnp.argmax`'s first-maximum rule over slots
    1..4 is the same sequential strict-`>` pick. A scalar row ties
    everywhere and picks earth (1), the client's omni-equal answer.

    w51-bestelem integration: the argmax reads the row `_power_row_elems`
    produces post-foldfix (scalar rows broadcast, neutral slot replaced
    by earth) -- on folded rows slot 0 is the common %power anchor
    (150), so slots 1..4 carry element-stat + anchor and the argmax is
    the element-stat argmax; on budget-split rows slot 0 is 0."""
    elems = _power_row_elems(power_row)
    return (jnp.argmax(elems[:, 1:5], axis=1) + 1).astype(jnp.int32)


def _heal_routed_power(power_row: jax.Array, heal_elem: jax.Array) -> jax.Array:
    """Caster power (%) a heal routes to, per routed element code.

    `power_row` is one actor's [B] scalar or [B, 5] vector. Codes 0..4
    read that element's slot with neutral (0) falling through to the
    fire/intelligence slot (the client heal switch's default), 5 reads
    the best-element slot, 6 (without-boost) reads 0 so the multiplier
    is exactly 1. A scalar row returns itself whatever the code (the
    shipped omni board, no differentiation invented).

    w51-bestelem integration (foldfix INT-only heal): on per-element
    rows the picked slot reads as an element STAT, `max(slot - slot0,
    0)` -- `_heal_stat_row` generalized from the fire slot to the routed
    slot. Slot 0 anchors the folded %power (150 on a folded row, 0 on
    budget-split rows), so a folded fire heal scales on INT 1500
    (1650-150), never on the folded 1650: the %power fold is applied
    exactly once, to damage, and heals keep the foldfix rule."""
    elem = heal_elem.astype(jnp.int32)
    if power_row.ndim == 1:
        return jnp.where(elem == _HEAL_ELEM_NO_BOOST, jnp.zeros_like(power_row), power_row)
    routed = jnp.where(elem == 0, _HEAL_POWER_INDEX, elem)
    routed = jnp.where(elem == _HEAL_ELEM_BEST, _best_element(power_row), routed)
    routed = jnp.clip(routed, 0, power_row.shape[1] - 1)
    picked = jnp.take_along_axis(power_row, routed[:, None], axis=1)[:, 0]
    picked = jnp.maximum(picked - power_row[:, 0], 0.0)
    return jnp.where(elem == _HEAL_ELEM_NO_BOOST, jnp.zeros_like(picked), picked)


def _routed_heal(base: jax.Array, power_row: jax.Array, heal_elem: jax.Array,
                 heal_bonus: jax.Array, heal_pct: jax.Array,
                 eff_max_tgt: jax.Array) -> jax.Array:
    """Client `_getComputedHealDamages` (script.js:86856-58) as one EV:
    `floor(base * (100+stat_elem)/100) + (base>0 ? healBonus : 0)
    + floor(pct * eff_max_tgt / 100)`. The pct term (1109) is percent
    points of the TARGET's effective max HP; efficiencyMultiplier is 1
    in this env everywhere (no zone-efficiency channel)."""
    scaled = jnp.floor(base * (100.0 + _heal_routed_power(power_row, heal_elem)) / 100.0)
    # Partial family (only spell_heal_elem carried): the gather leaves any
    # absent pct/bonus table as None; coerce to 0 so the elem routing still
    # applies instead of crashing on None arithmetic.
    bonus = (jnp.where(base > 0.0, heal_bonus, 0.0)
             if heal_bonus is not None else jnp.zeros_like(base))
    pct_term = (jnp.floor(heal_pct * jnp.maximum(eff_max_tgt, 0.0) / 100.0)
                if heal_pct is not None else jnp.zeros_like(base))
    return scaled + bonus + pct_term


def _best_damage(amt: jax.Array, power_row: jax.Array,
                 res_row: jax.Array, flat=0.0, player=None,
                 mult_pct=None) -> jax.Array:
    """1200 component priced at the caster-row's best element: the
    component's own power slot and the target row's same-element
    resistance. `res_row` is the target's [B, 5] resistance row.

    w51-bestelem integration (damageorder/foldfix composition): priced
    through `_price_damage` like every other auxiliary component on
    main -- S1 `_dmg_powered` floor on the FOLDED power slot
    (`_power_row_pick` at the argmax element, the fold applied exactly
    once), dealt multiplier at S4 when `mult_pct` is given, then the
    best element's flat reduction and (player Touch-capped) resist at
    S5/S6 via `_dmg_final`. `fixed` stays None at every call site: the
    regime fixed flat is cast-level and already paid exactly once on
    the spell's main damage line (a pure-1200 spell therefore pays no
    fixed flat -- named residual, no double-count invented). `flat`
    may be a scalar/[B] already-picked value or a [B, 5] row picked at
    the best element here."""
    elem = _best_element(power_row)
    pwr = _power_row_pick(power_row, elem)
    res = jnp.take_along_axis(res_row, elem[:, None], axis=1)[:, 0]
    if getattr(flat, "ndim", 0) == 2:
        flat = jnp.take_along_axis(flat, elem[:, None], axis=1)[:, 0]
    return _price_damage(amt, pwr, res, flat, player, mult_pct=mult_pct)


def _power_row_elems(power_row: jax.Array) -> jax.Array:
    """One actor's power (%) per element, [B, 5]. ``power_row`` is [B]
    (scalar, broadcast to every element) or [B, 5] (per-element, with the
    neutral slot 0 replaced by the earth slot 1 -- `_power_row_pick`'s
    rule applied to all five slots at once)."""
    if power_row.ndim == 1:
        return jnp.broadcast_to(power_row[:, None], (power_row.shape[0], 5))
    return jnp.concatenate([power_row[:, 1:2], power_row[:, 1:]], axis=1)


def _power_for_elems(power: jax.Array, i: int) -> jax.Array:
    """Actor ``i``'s per-element power vector [B, 5] (see `_power_row_elems`)."""
    return _power_row_elems(power[:, i])


# Client damage order (w49-damageorder; beautified/script.js `_computeDamage`
# L87044-65 + helper `d` L86719-29). The stages as executed by the client:
#   S1  o = floor(base * (100 + stat)/100) + flatDamageBonus   (L86723;
#       `stat` carries element stat + power % + instant buffs, L87088-92)
#   S2  a = (o + spellModifBonus) * efficiencyPercent/100      (L86724)
#   S3  r = trunc(a) * (1 + comboBonus/100)                    (L86725 --
#       trunc BEFORE combo; with combo absent in env this is the identity
#       on the already-integral S1 output, except lifesteal where
#       efficiency is 50%: `_price_steal` truncates the halving here)
#   S4  s = r * (1 + dealtMultiplierBonus/100)                 (L86726;
#       env carries no dealt/received multiplier tables -- identity)
#   S5  Q = max(0, s - flatReduction) * resistPercent/100
#             * (100 - receivedMult)/100, unsigned            (L87160;
#       flatReduction = element flat reduction + buff moderator values,
#       L87093/86754-71, applied BEFORE the resist %; crit folds
#       criticalDamageReduction into it, L87096 -- env crit lives inside
#       the builder EV base, so there is no runtime crit branch)
#   S6  Q.truncate()                                           (L87163;
#       no trunc between the S5 subtraction and its multipliers on this
#       path -- the `applyResistanceAndReduction` helper at L86781 does
#       truncate there, a distinct preview path env does not take)
# Resist cap: Touch caps PLAYER-actor resists at 35% (user-verified live
# rule; the PC script's `l = max(MAX_RESISTANCE=50, 100 - res)`, L87093 /
# L66885, is superseded for Touch actors). Monsters/summons are
# uncapped. Env team 0 is the player side (`team_of`: slots < allies, the
# live solo character side, module docstring), so the cap keys on the
# TARGET's team == 0. Divergence note: builder EV pricing
# (labels.py/heuristic.py) is unfloored float EV with no resist cap, no
# flat characteristic and no staged truncations; runtime now floors at
# S1 and again at S6 and caps player resists, so runtime <= builder EV
# (by <1 per element on fractional cases, more where a player resist
# exceeds 35). Builder pricing is deliberately unchanged here.
MAX_PLAYER_RESIST = 35.0


def _cap_player_resist(res: jax.Array, player=None) -> jax.Array:
    """Effective resistance (%) with the Touch 35% cap for player
    characters only (`l = max(35, 100 - res)` <=> `res := min(res, 35)`;
    PC script L87093 says 50, superseded by the Touch live rule).
    `player` is a [B] bool mask (broadcast over a trailing element axis
    when `res` is [B, 5]); None means uncapped."""
    if player is None:
        return res
    pl = player[:, None] if res.ndim == player.ndim + 1 else player
    return jnp.where(pl, jnp.minimum(res, MAX_PLAYER_RESIST), res)


def _dmg_powered(base: jax.Array, power: jax.Array) -> jax.Array:
    """Stage S1 (L86723): floor(base * (100 + power%)/100)."""
    return jnp.floor(base * (100.0 + power) / 100.0)


def _dmg_final(powered: jax.Array, flat, res: jax.Array) -> jax.Array:
    """Stages S5+S6 (L87160-63): subtract the flat reduction (floored at
    0, unsigned), apply the resist %, then the final truncation. Values
    are >= 0 on this path, so floor is the client's truncate."""
    return jnp.floor(jnp.maximum(powered - flat, 0.0)
                     * (100.0 - res) / 100.0)


def _price_damage(base: jax.Array, power: jax.Array, res: jax.Array,
                  flat=0.0, player=None, mult_pct=None, fixed=None) -> jax.Array:
    """One scalar-element hit through the client stages S1/S5/S6
    (S2/S3 are identities on env boards: no efficiency or combo columns;
    crit is inside the EV base). `mult_pct` [B] (percent factor,
    100 = identity) is the dealt multiplier at S4 (:86726): applied to
    the S1-floored amount BEFORE the flat reduction and resist %, with
    no truncation of its own (the S6 trunc in `_dmg_final` is the one
    final truncation). `flat` is the target's element flat reduction
    (0 on boards carrying none). `fixed` (w49-foldfix regime flat
    damage, [B] or scalar) is added after the S1 floor and the dealt
    multiplier, before the flat reduction/resist -- the `_rule_cast`
    order both twins already use; None (every legacy board) leaves the
    staged expression verbatim, so legacy boards stay bit-identical."""
    powered = _dmg_powered(base, power)
    if mult_pct is not None:
        powered = powered * mult_pct / 100.0
    if fixed is not None:
        powered = powered + fixed
    return _dmg_final(powered, flat,
                      _cap_player_resist(res, player))


def _price_steal(base: jax.Array, power: jax.Array, res: jax.Array,
                 flat=0.0, player=None) -> jax.Array:
    """Lifesteal heal-back through the client pipeline (L86825-27): the
    50% `extraMultiplier` enters as efficiencyPercent=50 at S2, so the
    client's trunc-before-combo (S3, L86725) truncates the halved amount
    BEFORE the flat reduction and resist % at S5."""
    halved = jnp.floor(_dmg_powered(base, power) * 0.5)
    return _dmg_final(halved, flat, _cap_player_resist(res, player))


def _mp_ratio(mp_cur: jax.Array, mp_max: jax.Array) -> jax.Array:
    """Client MP ratio `R = movementPoints / maxMovementPoints`
    (script.js:87065), read at cast pricing. `mp_max` is the effective
    maximum (base + mp_mod, the refill reading); a zero maximum reads
    ratio 0 (the client's divide is unguarded there, but no fighter
    casts with a zero bar). No upper clip -- the preview does not clip
    (`movementPoints` can exceed `maxMovementPoints` under buffs).
    unverified: server current-vs-turn-start MP source (SERVERCHECKLIST
    row 8, NEEDS-LIVE) -- env captures the pre-spend MP at the cast
    sites (see MP_BASED_TABLES), the closest env reading of "current"."""
    return jnp.where(mp_max > 0.0,
                     jnp.maximum(mp_cur, 0.0) / jnp.maximum(mp_max, 1.0),
                     jnp.zeros_like(mp_cur))


def _price_mp_damage(base: jax.Array, power: jax.Array, res: jax.Array,
                     flat=0.0, player=None, mp_ratio=1.0,
                     mult_pct=None) -> jax.Array:
    """MP-based damage (effects 1012-1016) through the client pipeline.

    S1 floor after power and the dealt multiplier at S4 (:86726) run
    exactly like `_price_damage`; then the S5/S6 line of :87160-63
    with R inserted AFTER the resist multiplier and the unsigned clip,
    BEFORE the final trunc (`Q.applyMultiplier(R)` :87160,
    `Q.truncate()` :87163): `floor(max(powered-flat,0)
    * (100-res)/100 * R)`. The client stages trunc only at the end,
    so env's S1 floor is the one staged trunc before R, matching
    `d` (:86723-25). Hand check (damage audit (j)): EV 200.5 at power
    1650%, res 0, R=2/6: S1
    floor(200.5*17.5)=3508, *(2/6) -> floor(1169.33)=1169, the client's
    `trunc(floor(...)/3)`. `fixed` (regime flat) is deliberately not a
    parameter: like the 1200 component it is paid once on the spell's
    main damage line (see `_best_damage`)."""
    powered = _dmg_powered(base, power)
    if mult_pct is not None:
        powered = powered * mult_pct / 100.0
    q = (jnp.maximum(powered - flat, 0.0)
         * (100.0 - _cap_player_resist(res, player)) / 100.0 * mp_ratio)
    return jnp.floor(q)


def _elem_priced(dmg_vec: jax.Array, power_vec: jax.Array,
                res_vec: jax.Array, flat_vec=None,
                player=None, mult_pct=None, fixed_vec=None) -> jax.Array:
    """Per-element priced damage [B, 5] through the client stages:
    S1 floor per element, dealt multiplier at S4 (pre-resist/pre-flat,
    client :86726) when `mult_pct` [B] (percent factor, 100 = identity)
    is given, then the regime fixed damage `fixed_vec` [B, 5]
    (w49-foldfix, added pre-resist after power/mult -- the scalar
    `_price_damage` order), then that element's flat reduction
    `flat_vec` (floor 0), the (player Touch-capped) resist %, and the
    S6 truncation. A mono-element vector takes exactly the scalar
    line's arithmetic. `flat_vec` keeps the damageorder meaning
    (flat REDUCTION, subtracted in `_dmg_final`); foldfix's fixed
    adder rides `fixed_vec`, composed exactly once after the single
    S1 `_dmg_powered` fold of `power_vec` (the env-side folded row)."""
    flat = 0.0 if flat_vec is None else flat_vec
    powered = _dmg_powered(dmg_vec, power_vec)
    if mult_pct is not None:
        powered = powered * mult_pct[:, None] / 100.0
    if fixed_vec is not None:
        powered = powered + fixed_vec
    return _dmg_final(powered, flat,
                      _cap_player_resist(res_vec, player))


def _elem_total(dmg_vec: jax.Array, power_vec: jax.Array,
                res_vec: jax.Array, flat_vec=None,
                player=None, mult_pct=None, flat=None) -> jax.Array:
    """Summed per-element damage [B] (staged pricing per element, then sum).
    `flat` [B] is the regime fixed damage (w49-foldfix): distributed
    over the elements in proportion to their S1-powered (and
    dealt-multiplier-scaled) raw damage, the `_rule_cast` share rule,
    then priced via `fixed_vec`; a mono-element cast pays exactly the
    scalar pre-resist flat. None leaves the damageorder sum verbatim."""
    if flat is None:
        return jnp.sum(_elem_priced(dmg_vec, power_vec, res_vec, flat_vec,
                                    player, mult_pct), axis=1)
    powered = _dmg_powered(dmg_vec, power_vec)
    if mult_pct is not None:
        powered = powered * mult_pct[:, None] / 100.0
    total = jnp.sum(powered, axis=1)
    share = powered / jnp.where(total > 0.0, total, 1.0)[:, None]
    return jnp.sum(_elem_priced(dmg_vec, power_vec, res_vec, flat_vec,
                                player, mult_pct,
                                fixed_vec=share * flat[:, None]), axis=1)


def _vec_or_scalar(vec_total: jax.Array, scalar_total: jax.Array,
                   raw_vec: jax.Array) -> jax.Array:
    """Per-row vector authority: `vec_total` where the raw vector is nonzero,
    else the scalar total. The condition reads the RAW vector, not the priced
    total: a nonzero vector whose per-element floors all land on zero still
    owns the row (the client's per-element truncation), while a zero vector
    is a legacy row carrying no split at all."""
    return jnp.where(jnp.sum(raw_vec, axis=1) > 0.0, vec_total, scalar_total)

def _rule_cast(hp, max_hp, team, alive, dist, legacy, power_i, res, round_b, acting,
               rule_kind, rule_p1, rule_p2, rule_p3, rule_window, res_strip,
               strip_rounds, boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
               pool_bodies, pool_cap, caster, tgt, f, legal, has_summons,
               shield=None, eroded=None, erosion_bonus=None,
               contrat_mult=None, flat_red=None,
               dealt_mult_pct=None,
               received_mult_pct=None, caster_heals_flat=None,
               caster_fixed_flat=None, res_base=None, mp_ratio=None):
    """One landed cast's boss-rule physics, applied at the point of the event.

    Only called when the state carries `rule_kind`; the no-rule path keeps the
    original arithmetic untouched. Every conditional here is array math so the
    whole thing traces. Returns the arrays this cast mutated, plus `landed` and
    the damage actually taken for the no-damage trigger.
    """
    rows = jnp.arange(hp.shape[0])
    kind_t = _gather_target(rule_kind, tgt)
    p1t = _gather_target(rule_p1, tgt)
    p2t = _gather_target(rule_p2, tgt)
    p3t = _gather_target(rule_p3, tgt)
    win_t = _gather_target(rule_window, tgt)
    tgt_team = _gather_target(team, tgt)
    landed = legal & ~f["ally"]

    is_window = (kind_t == _R_INVULN) | (kind_t == _R_SUMMON_VULN)
    invuln = is_window & (win_t <= 0.0)
    vulnerable = is_window & (win_t > 0.0)

    # Resistance is the base row minus the stacked strip on this element; a vulnerable
    # window ignores resistance entirely (the guides' "vulnerable", not just "not immune").
    resist = _element_resist(res, tgt, f["element"])
    strip_row = _gather_target(res_strip, tgt)
    safe_e = jnp.clip(f["element"].astype(jnp.int32), 0, strip_row.shape[1] - 1)
    strip_val = jnp.take_along_axis(strip_row, safe_e[:, None], axis=1)[:, 0]
    resist = resist - strip_val
    resist = jnp.where(vulnerable, 0.0, resist)
    # Touch erosion booking (w49-erosiontouch): parallel BASE-resist
    # pricing (equipment `res_base` only -- no strip, no spell-granted
    # resist_mod fold; a vulnerable window still zeroes it, that is a
    # rule window state, not a resist buff). None -> the bookings below
    # keep the effective-resist nominal verbatim (legacy callers).
    if res_base is not None:
        resist_base = _element_resist(res_base, tgt, f["element"])
        resist_base = jnp.where(vulnerable, 0.0, resist_base)
    else:
        resist_base = resist

    # Flat reduction applies to the power-scaled damage before resistance,
    # through the client stages (w49-damageorder): S1 floor after power,
    # then the boss-rule p1 flat AND the target's element flat-reduction
    # characteristic (`flat_red`, None = 0) subtract pre-resist, the
    # player resist cap, and the S6 final truncation. `power_i` is the
    # caster's [B] scalar row or [B, 5] per-element row: damage reads the
    # spell element's slot (neutral -> earth), heals the fire/intelligence
    # slot, exactly like the non-rule cast sites.
    tgt_player = tgt_team == 0
    char_flat_vec = (0.0 if flat_red is None
                     else _gather_target(flat_red, tgt))
    dmg_power = _power_row_pick(power_i, f["element"])
    # Legacy heal routes on the spell's own element (w52-healshield,
    # like the cast sites below); overwritten by the routed heal when
    # `spell_heal_elem` is carried. INT-element rows (neutral/fire)
    # read the same fire slot as the old `_heal_stat_row`.
    heal_power = _heal_routed_power(power_i, f["element"])
    # NO_BOOST (w52-fix-pricing): a flagged cast ignores caster stats on
    # its MAIN damage line -- power zeroed here (scalar + vec below)
    # and the regime fixed flat zeroed where it is added (client
    # :87072/:87088, helper `d` :86720; see NO_BOOST_TABLES). Aux
    # components (best/MP below) are not in the NO_BOOST set and keep
    # their own power. `f.get` is None on boards without the table.
    _nb_rule = (f.get("no_boost") is not None) & (f["no_boost"] > 0.0) \
        if f.get("no_boost") is not None else None
    if _nb_rule is not None:
        dmg_power = jnp.where(_nb_rule, 0.0, dmg_power)
    _fixed_rule = caster_fixed_flat
    if _fixed_rule is not None and _nb_rule is not None:
        _fixed_rule = jnp.where(_nb_rule, 0.0, _fixed_rule)
    if f.get("damage_elem") is not None:
        # Per-element twin of the scalar below: each element's raw damage
        # scales by its own power slot (S1-floored), takes its own
        # (stripped) resistance -- a vulnerable window zeroes every
        # element's resistance -- and truncates at S6; the cast pays the
        # sum. The boss flat reduction is a cast-level number, so it is
        # distributed over the elements in proportion to their raw damage
        # (`raw_e - p1 * raw_e / total`, clamped at 0): a mono-element
        # cast then reduces by exactly p1 before resistance, bit-identical
        # to the scalar line. The characteristic flat is per-element and
        # subtracts per element. Rule triggers below still key on the
        # dominant `spell_element` column, as before.
        res_vec = _gather_target(res, tgt) - strip_row
        res_vec = jnp.where(vulnerable[:, None], 0.0, res_vec)
        _p_elems_rule = _power_row_elems(power_i)
        if _nb_rule is not None:
            _p_elems_rule = jnp.where(_nb_rule[:, None], 0.0, _p_elems_rule)
        raw_vec = _dmg_powered(f["damage_elem"], _p_elems_rule)
        if dealt_mult_pct is not None:
            # Dealt multiplier at S4 (client :86726): after the S1
            # floor above, before flat/resist; no truncation here.
            raw_vec = raw_vec * dealt_mult_pct[:, None] / 100.0
        total_raw = jnp.sum(raw_vec, axis=1)
        share = raw_vec / jnp.where(total_raw > 0.0, total_raw, 1.0)[:, None]
        if _fixed_rule is not None:
            # Fixed damage (w49-foldfix): distributed by the same raw
            # shares, pre-resist, before the rule flat reduction below.
            # NO_BOOST rows arrive here already zeroed (`_fixed_rule`).
            raw_vec = raw_vec + share * _fixed_rule[:, None]
        raw_vec = jnp.where(
            (kind_t == _R_FLAT)[:, None],
            jnp.maximum(raw_vec - share * p1t[:, None], 0.0), raw_vec)
        raw_vec = jnp.maximum(raw_vec - char_flat_vec, 0.0)
        damage = jnp.sum(_dmg_final(raw_vec, 0.0,
                                    _cap_player_resist(res_vec, tgt_player)),
                         axis=1)
        if res_base is not None:
            res_vec_base = _gather_target(res_base, tgt)
            res_vec_base = jnp.where(vulnerable[:, None], 0.0, res_vec_base)
            damage_base = jnp.sum(
                _dmg_final(raw_vec, 0.0,
                           _cap_player_resist(res_vec_base, tgt_player)),
                axis=1)
        else:
            damage_base = damage
    else:
        char_flat = (0.0 if flat_red is None else _element_resist(
            flat_red, tgt, f["element"]))
        raw = _dmg_powered(f["damage"], dmg_power)
        if dealt_mult_pct is not None:
            raw = raw * dealt_mult_pct / 100.0
        if _fixed_rule is not None:
            raw = raw + _fixed_rule
        raw = jnp.where(kind_t == _R_FLAT, jnp.maximum(raw - p1t, 0.0), raw)
        damage = _dmg_final(raw, char_flat,
                            _cap_player_resist(resist, tgt_player))
        damage_base = _dmg_final(
            raw, char_flat, _cap_player_resist(resist_base, tgt_player))

    # Phase damage is the caster's own outgoing multiplier while its life is low.
    kind_c = rule_kind[:, caster]
    ratio_c = hp[rows, caster] / jnp.maximum(max_hp[rows, caster], 1.0)
    phase = (kind_c == _R_PHASE) & (ratio_c < rule_p1[:, caster])
    damage = jnp.where(phase, damage * rule_p2[:, caster], damage)
    damage_base = jnp.where(phase, damage_base * rule_p2[:, caster],
                            damage_base)
    if received_mult_pct is not None:
        # Received multiplier post-resist (client :87160), floored once
        # like the scalar path's generic factor below.
        damage = jnp.floor(damage * received_mult_pct / 100.0)
        damage_base = jnp.floor(damage_base * received_mult_pct / 100.0)
    if contrat_mult is not None:
        # Contrat x1.05 post-resist on the priced rule damage (floored
        # once at the hit below, like the scalar path).
        damage = jnp.floor(damage * contrat_mult / 100.0)
        damage_base = jnp.floor(damage_base * contrat_mult / 100.0)

    heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
    if f.get("heal_elem") is not None:
        # Routed heal (Bestelemheal): element-stat scaling + flat
        # healBonus + 1109 pct-of-target-effective-max term. The pct
        # ceiling follows the same stripped/vulnerable reading the
        # damage above took this cast (effective max, base when the
        # board carries no erosion state).
        _eff_t = max_hp[rows, tgt]
        if eroded is not None:
            _eff_t = _eff_max(_eff_t, _gather_target(eroded, tgt))
        heal = _routed_heal(f["heal"], power_i, f["heal_elem"],
                            f["heal_bonus"], f["heal_pct"], _eff_t)
    if f.get("heal_dispatch_pct") is not None:
        # Effect 90 (w52-fix-pricing): pct% of the CASTER's current HP
        # through the heal pipeline (client :86592 dispatch term,
        # floored per effect :86857; unconditional on the flat base,
        # like the 1109 pct term -- the row's own flat base is 0).
        heal = heal + jnp.floor(f["heal_dispatch_pct"]
                                * jnp.maximum(hp[rows, caster], 0.0) / 100.0)
    if caster_heals_flat is not None and not (
            f.get("heal_elem") is not None
            and f.get("heal_bonus") is not None):
        # Flat heal bonus (client healBonus, only on a positive base).
        # SINGLE-PAY (w52-fix-pricing; heal audit (b)#9): the per-row
        # `spell_heal_bonus` inside `_routed_heal` and this regime
        # `heals` flat are two representations of the ONE client
        # healBonus characteristic (:86856 pays it once per effect,
        # after the floor, unscaled). When the routed table carried
        # the bonus, the regime flat must not pay a second time;
        # boards without `spell_heal_bonus` keep the regime pay.
        heal = heal + jnp.where(f["heal"] > 0.0, caster_heals_flat, 0.0)
    if f.get("best_damage") is not None:
        # 1200 component at the caster's best element, against that
        # element's stripped resistance (vulnerable windows zero it,
        # like every element above), priced through `_price_damage`
        # (dealt mult + best-element flat + player cap; fixed already
        # paid once inside the branches above). Added at the source
        # anchor after the rule factors: phase/received/contrat do not
        # reprice the component (boss-rule residual, as authored).
        # `damage_base` twin mirrors it on the base resist row
        # (erosiontouch booking, no strip), like every branch above.
        _bres_row = _gather_target(res, tgt) - strip_row
        _bres_row = jnp.where(vulnerable[:, None], 0.0, _bres_row)
        damage = damage + _best_damage(
            f["best_damage"], power_i, _bres_row, char_flat_vec, tgt_player,
            mult_pct=dealt_mult_pct)
        if res_base is not None:
            _bres_base_row = jnp.where(
                vulnerable[:, None], 0.0, _gather_target(res_base, tgt))
        else:
            _bres_base_row = _bres_row
        damage_base = damage_base + _best_damage(
            f["best_damage"], power_i, _bres_base_row, char_flat_vec,
            tgt_player, mult_pct=dealt_mult_pct)
    if f.get("mp_damage") is not None and mp_ratio is not None:
        # MP-based component (1012-1016, w52-fix-pricing): priced beside
        # the 1200 component at its own effect element against the
        # stripped/vulnerable resistance row, through `_price_mp_damage`
        # (R after resist, before trunc -- client :87160-63). Added at
        # the source anchor like `best_damage` (phase/received/contrat
        # do not reprice it here -- boss-rule residual, as authored for
        # 1200). No base-resist twin: erosion books the actual loss
        # below since w52-fix-pricing.
        _mp_elem_r = f["mp_damage_elem"].astype(jnp.int32)
        _mp_res_r = jnp.take_along_axis(
            jnp.where(vulnerable[:, None], 0.0,
                      _gather_target(res, tgt) - strip_row),
            _mp_elem_r[:, None], axis=1)[:, 0]
        _mp_flat_r = (jnp.take_along_axis(char_flat_vec,
                                          _mp_elem_r[:, None], axis=1)[:, 0]
                      if getattr(char_flat_vec, "ndim", 0) == 2
                      else char_flat_vec)
        damage = damage + _price_mp_damage(
            f["mp_damage"], _power_row_pick(power_i, _mp_elem_r), _mp_res_r,
            _mp_flat_r, tgt_player, mp_ratio, mult_pct=dealt_mult_pct)
    hit = jnp.where(landed & ~invuln, jnp.maximum(damage, 0.0), 0.0)
    mend = jnp.where(legal & f["ally"], heal, 0.0)

    # Heal-on-hit: on its cycle round the actor takes no damage and gains p2 per hit.
    rf = round_b.astype(jnp.float32)
    on_cycle = jnp.mod(rf, jnp.maximum(p1t, 1.0)) == 0.0
    heal_hit = (kind_t == _R_HEAL_ON_HIT) & landed & ~invuln & (hit > 0.0) & on_cycle
    hit = jnp.where(heal_hit, 0.0, hit)
    mend = mend + jnp.where(heal_hit, p2t, 0.0)
    # Base-resist twin of the hit above (Touch booking only; the payout
    # `hit` is untouched). Heal-on-hit zeroes it on the same mask.
    hit_base = jnp.where(landed & ~invuln, jnp.maximum(damage_base, 0.0), 0.0)
    hit_base = jnp.where(heal_hit, 0.0, hit_base)

    # Bodyguard: a fraction of the damage reaching the actor is rerouted to the
    # alive enemy with the highest HP (reroute is computed before the pool absorbs).
    redir = jnp.where((kind_t == _R_BODYGUARD) & (hit > 0.0), hit * p1t, 0.0)
    redir_base = jnp.where((kind_t == _R_BODYGUARD) & (hit_base > 0.0),
                           hit_base * p1t, 0.0)
    hit = hit - redir
    hit_base = hit_base - redir_base
    enemy_of_t = (team != tgt_team[:, None]) & alive
    guard_idx = jnp.argmax(jnp.where(enemy_of_t, hp, -1.0), axis=1)
    redir = jnp.where(jnp.any(enemy_of_t, axis=1), redir, 0.0)
    redir_base = jnp.where(jnp.any(enemy_of_t, axis=1), redir_base, 0.0)

    hp_in = hp
    if has_summons:
        # Owner-only absorb (w49-summonowner): a hit aimed at fighter `tgt`
        # is soaked by tgt's OWN pool (slot tgt) -- real summons are
        # individual fighters and never soak teammate-targeted hits. The
        # gate reads pre-cast hp so a pool-bypass death earlier this step
        # (pool still nonzero until the death-clear) soaks nothing further;
        # a hit that kills through an exhausted pool still absorbed first.
        _owner_up = _gather_target(hp, tgt) > 0.0
        standing = jnp.where(_owner_up, _gather_target(pool_hp, tgt), 0.0)
        striking = _gather_target(pool_dmg, tgt)
        absorb = jnp.minimum(hit, standing)
        hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
        pool_hp = at(pool_hp)[rows, tgt].add(-absorb)
        ratio = (standing - absorb) / jnp.maximum(standing, 1.0)
        pool_dmg = at(pool_dmg)[rows, tgt].set(striking * ratio)
        if pool_bodies is not None:
            # Bodies are a count, not an HP reserve: they vanish only when an existing
            # swarm is wiped, so a body count granted by mp_inversion survives.
            bodies = _gather_target(pool_bodies, tgt)
            wiped = (standing > 0.0) & ((standing - absorb) <= 0.0)
            pool_bodies = at(pool_bodies)[rows, tgt].set(
                jnp.where(wiped, 0.0, bodies))
        dealt = hit - absorb
        _rpool_abs = absorb
    else:
        hp = at(hp)[rows, tgt].add(mend - hit)
        dealt = hit
        _rpool_abs = jnp.zeros_like(hit)
    dealt_pre_shield = dealt
    if shield is not None:
        # The target's own shield pool absorbs what the swarm let through,
        # before HP: restore the absorbed share and deplete the pool.
        # `dealt` below is therefore HP-bound damage only (reflect and the
        # no-damage bookkeeping read it, as they read pool-filtered damage).
        s_stand = _gather_target(shield, tgt)
        s_abs = jnp.minimum(jnp.maximum(dealt, 0.0), s_stand)
        hp = at(hp)[rows, tgt].add(s_abs)
        shield = at(shield)[rows, tgt].set(s_stand - s_abs)
        dealt = dealt - s_abs
    if eroded is not None:
        # Per-hit erosion at the client booking point (w49-fidelity1):
        # the target on its post-pool, PRE-shield `dealt_pre_shield`
        # (script.js:87163 books post-resist Q before any shield split),
        # the bodyguard reroute on the guard it was rerouted to (the
        # reroute bypasses the guard's shield in this code, so `redir`
        # is already its pre-shield nominal). The mend half of this
        # cast (ally heal / heal-on-hit) is then capped at the lowered
        # ceiling, exactly like the non-rule cast site.
        # w52-fix-pricing: book the loss ACTUALLY booked -- the
        # effective-resist pre-shield nominal `dealt_pre_shield`
        # (post-pool, pre-shield; the client Q at :87163), not the
        # w49 base-resist repricing (`hit_base`, still computed above
        # for the reroute bookkeeping but no longer the booking).
        # Floor-per-hit lives in `_erode_at` (SERVERCHECKLIST row 10).
        eroded = _erode_at(eroded, erosion_bonus, rows, tgt,
                           jnp.maximum(dealt_pre_shield, 0.0))
        eroded = _erode_at(eroded, erosion_bonus, rows, guard_idx, redir)
        hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
    hp = at(hp)[rows, guard_idx].add(-redir)

    # Reflect the damage actually taken back to the caster, while the window and parity hold.
    active = ((kind_t == _R_REFLECT) & (rf < p1t)
              & ((p3t == 0.0) | (jnp.mod(rf, 2.0) == jnp.mod(p3t, 2.0))))
    _refl = jnp.where(active, dealt * p2t, 0.0)
    # Reflect bypasses the caster's shield in this code (direct HP
    # subtraction), so `_refl` is already its pre-shield nominal. No
    # resist is priced on the caster for reflect, so the Touch
    # base-resist repricing does not apply to this booking (its
    # magnitude still stems from the target's post-shield `dealt`).
    hp = at(hp)[rows, caster].add(-_refl)
    if eroded is not None:
        eroded = _erode_at(eroded, erosion_bonus, rows, caster, _refl)

    # Element strip: p1*100 percent off the hit's element, p2 rounds, stacks per hit.
    gate = p3t != 1.0
    if pool_bodies is not None:
        # Boss-rule consumer: bodies aggregate ALIVE owners only (a dead
        # owner's pool is zeroed at the death-clear in any case).
        opp_bodies = jnp.sum(
            jnp.where((team != tgt_team[:, None]) & alive, pool_bodies, 0.0), axis=1)
        gate = gate | (opp_bodies > 0.0)
    strip_hit = (kind_t == _R_STRIP_ELEM) & landed & gate
    strip_row = _gather_target(res_strip, tgt)
    new_row = at(strip_row)[rows, safe_e].add(jnp.where(strip_hit, p1t * 100.0, 0.0))
    res_strip = at(res_strip)[rows, tgt].set(new_row)
    strip_rounds = at(strip_rounds)[rows, tgt].set(
        jnp.where(strip_hit, jnp.maximum(strip_rounds[rows, tgt], p2t),
                  strip_rounds[rows, tgt]))

    # MP inversion: an MP-negative spell landing on the actor feeds its own swarm and heals it.
    mp_neg = landed & (f["mp_delta"] < 0.0)
    invert = (kind_t == _R_MP_INV) & mp_neg
    hp = at(hp)[rows, tgt].add(jnp.where(invert, p2t, 0.0))
    if eroded is not None:
        # The inversion heal obeys the same eroded ceiling as mend.
        hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
    if pool_bodies is not None:
        bodies = _gather_target(pool_bodies, tgt)
        inc = jnp.where(invert, p1t, 0.0)
        cap = _gather_target(pool_cap, tgt)
        pool_bodies = at(pool_bodies)[rows, tgt].set(
            jnp.minimum(bodies + inc, jnp.maximum(cap, 0.0)))

    # Heal punish: a heal on an ally within 1 of the actor damages the healee.
    # Vector boards measure that literally (pairwise distance to the healee);
    # legacy boards keep the scalar-gap comparison they were authored under.
    heal_landed = legal & f["ally"] & (mend > 0.0)
    diag = _dist_diag(dist)
    pair_to_tgt = jnp.take_along_axis(
        dist, jnp.broadcast_to(tgt[:, None, None], (hp.shape[0], hp.shape[1], 1)),
        axis=2)[:, :, 0]
    near_tgt = jnp.where(legacy[:, None],
                         jnp.abs(diag - diag[rows, tgt][:, None]) <= 1.0,
                         pair_to_tgt <= 1.0)
    punishers = ((rule_kind == _R_HEAL_PUNISH) & (team != tgt_team[:, None]) & alive
                 & near_tgt)
    punish_frac = jnp.max(jnp.where(punishers, rule_p1, 0.0), axis=1)
    _punish = jnp.where(heal_landed, punish_frac * max_hp[rows, tgt], 0.0)
    # Punish likewise bypasses shield here: `_punish` is its own
    # pre-shield nominal for the erosion booking below.
    hp = at(hp)[rows, tgt].add(-_punish)
    if eroded is not None:
        eroded = _erode_at(eroded, erosion_bonus, rows, tgt, _punish)

    # Per-target trigger openings (mp drain, element hit, weapon hit).
    open_mp = (kind_t == _R_INVULN) & (p1t == _TR_MP_DRAIN) & mp_neg
    open_el = ((kind_t == _R_INVULN) & (p1t == _TR_ELEMENT) & landed
               & (f["element"].astype(jnp.int32) == p3t.astype(jnp.int32)))
    open_w = ((kind_t == _R_INVULN) & (p1t == _TR_WEAPON) & landed
              & (dist[rows, caster, tgt] <= 1.0))
    open_t = jnp.where(open_mp | open_el | open_w, p2t, 0.0)
    rule_window = at(rule_window)[rows, tgt].set(
        jnp.maximum(rule_window[rows, tgt], open_t))

    # Heal-ally opens every invuln actor on the team opposing the healee.
    heal_ally = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_HEAL_ALLY)
                 & (team != tgt_team[:, None]) & heal_landed[:, None] & alive)
    rule_window = jnp.where(heal_ally, jnp.maximum(rule_window, rule_p2), rule_window)

    # No-damage and multi-element bookkeeping.
    boss_dmg_taken = at(boss_dmg_taken)[rows, tgt].add(dealt)
    elem_bits = jnp.left_shift(1, safe_e)
    elem_mask = at(elem_mask)[rows, tgt].set(
        jnp.where(landed, elem_mask[rows, tgt] | elem_bits, elem_mask[rows, tgt]))

    # Kill-body: a teammate of the actor died while the opposing team was acting.
    died = (hp_in > 0.0) & (hp <= 0.0)
    died0 = jnp.any(died & (team == 0), axis=1)
    died1 = jnp.any(died & (team == 1), axis=1)
    ally_died = jnp.where(team == 0, died0[:, None], died1[:, None])
    kill_open = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_KILL_BODY)
                 & (team != acting[:, None]) & ally_died & (hp > 0.0))
    rule_window = jnp.where(kill_open, jnp.maximum(rule_window, rule_p2), rule_window)

    return {"hp": hp, "rule_window": rule_window, "res_strip": res_strip,
            "strip_rounds": strip_rounds, "boss_dmg_taken": boss_dmg_taken,
            "elem_mask": elem_mask, "pool_hp": pool_hp, "pool_dmg": pool_dmg,
            "pool_bodies": pool_bodies, "landed": landed, "dealt": dealt,
            "shield": shield, "eroded": eroded}


def _rule_end_of_turn(hp, alive, team, dist, legacy, ap_spent, round_b, ending,
                      rule_kind, rule_p1, rule_p2, rule_window, boss_dmg_taken,
                      elem_mask, eroded=None, erosion_bonus=None):
    """Death and aura effects that fire when the ending team's turn closes."""
    rf = round_b.astype(jnp.float32)
    impose_ap = ((rule_kind == _R_AP_SPEND) & (rf[:, None] < rule_p1)
                 & (team != ending[:, None]) & alive)
    kill_ap = (jnp.any(impose_ap, axis=1)[:, None] & (team == ending[:, None])
               & (ap_spent > 0.0) & alive)
    hp = jnp.where(kill_ap, 0.0, hp)

    # Melee death and the aura read proximity literally on vector boards (the
    # pairwise distance to the holder); legacy boards keep their scalar forms
    # (own scalar <= 1, scalar gap to the holder's scalar).
    diag = _dist_diag(dist)
    impose_melee = ((rule_kind == _R_MELEE_DEATH) & (rf[:, None] < rule_p1)
                    & (team != ending[:, None]) & alive)
    pair_to_holder = jnp.min(jnp.where(impose_melee[:, None, :], dist, 1.0e9), axis=2)
    near_holder = jnp.where(legacy[:, None], diag <= 1.0, pair_to_holder <= 1.0)
    kill_melee = (jnp.any(impose_melee, axis=1)[:, None] & (team == ending[:, None])
                  & near_holder & alive)
    hp = jnp.where(kill_melee, 0.0, hp)

    gap_scalar = jnp.abs(diag[:, :, None] - diag[:, None, :])
    gap = jnp.where(legacy[:, None, None], gap_scalar, dist)
    aura_holder = (rule_kind == _R_AURA) & alive & (team != ending[:, None])
    aura_hit = (gap <= rule_p2[:, None, :]) & aura_holder[:, None, :]
    aura_dmg = jnp.sum(jnp.where(aura_hit, rule_p1[:, None, :], 0.0), axis=2)
    takes_aura = (team == ending[:, None]) & alive
    hp = jnp.where(takes_aura, hp - aura_dmg, hp)
    boss_dmg_taken = boss_dmg_taken + jnp.where(takes_aura, aura_dmg, 0.0)
    if eroded is not None:
        # Aura damage is damage dealt to the fighter: it erodes like a
        # hit, at its pre-shield nominal (the aura subtraction above
        # bypasses shield, fidelity1 booking point). (The ap_spend/melee instant kills above write hp to 0
        # with no damage amount and erode nothing -- the victim is
        # dead either way, and its erosion_total survives for revive.)
        eroded = _erode_vec(eroded, erosion_bonus,
                            jnp.where(takes_aura, aura_dmg, 0.0))

    alive_after = hp > 0.0
    bits = elem_mask & 1
    for k in range(1, 5):
        bits = bits + (jnp.right_shift(elem_mask, k) & 1)
    no_dmg = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_NO_DAMAGE)
              & (team != ending[:, None]) & alive_after & (boss_dmg_taken <= 0.0))
    multi = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_MULTI_ELEM)
             & (team != ending[:, None]) & alive_after & (bits >= 2))
    # Complementary pair (element_pair): earth(1)+water(3) or fire(2)+air(4)
    # bits both present in this opposing turn's mask. Any other two distinct
    # elements (earth+fire included) do not open it. Element indices are the
    # corpus-wide order at `_HEAL_POWER_INDEX` above.
    def _bit(mask, k):
        return jnp.right_shift(mask, k) & 1
    pair = ((_bit(elem_mask, 1) & _bit(elem_mask, 3))
            | (_bit(elem_mask, 2) & _bit(elem_mask, 4)))
    pair_open = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_ELEMENT_PAIR)
                 & (team != ending[:, None]) & alive_after & (pair > 0))
    opened = no_dmg | multi | pair_open
    window_before = rule_window
    rule_window = jnp.where(opened, jnp.maximum(rule_window, rule_p2), rule_window)
    # Raised at this boundary: the caller must not tick it at the start-of-turn
    # phase of the same flip (see `_rule_start_of_turn`); it gets its first tick
    # at the holder's next turn start, so `p2` counts usable opposing turns.
    just_opened = opened & (rule_window > window_before)

    return {"hp": hp, "alive": alive_after,
            "boss_dmg_taken": jnp.zeros_like(boss_dmg_taken),
            "elem_mask": jnp.zeros_like(elem_mask),
            "ap_spent": jnp.zeros_like(ap_spent),
            "rule_window": rule_window, "just_opened": just_opened,
            "eroded": eroded}


def _rule_start_of_turn(hp, max_hp, alive, team, starting, rule_kind, rule_p1,
                        rule_p2, rule_window, rule_progress, res_strip,
                        strip_rounds, pool_bodies, just_opened=None,
                        eff_max=None):
    """Windows, strips, summon-vulnerability checks and revives at a team's turn start."""
    rows = jnp.arange(hp.shape[0])
    n = hp.shape[1]
    incoming = (team == starting[:, None])

    # A window raised by the end-of-turn phase of this same flip is not ticked
    # here: ticks land at the holder's turn starts, and an end-of-turn opening
    # coincides with the incoming holder's start, so ticking it now would
    # spend `p2` before any opposing turn could use it (a `p2 == 1` window
    # would never be usable). Windows opened mid-turn by a cast still tick at
    # the next holder start, exactly as before (`just_opened` is False there).
    if just_opened is None:
        just_opened = jnp.zeros_like(rule_window, dtype=bool)
    rule_window = jnp.where(incoming & (rule_window > 0.0) & ~just_opened,
                            rule_window - 1.0, rule_window)
    strip_rounds = jnp.where(incoming & (strip_rounds > 0.0), strip_rounds - 1.0,
                             strip_rounds)
    res_strip = jnp.where((incoming & (strip_rounds <= 0.0))[:, :, None], 0.0, res_strip)

    if pool_bodies is not None:
        # summon_vuln consumer: per-team bodies summed over ALIVE owners.
        _b0 = jnp.sum(jnp.where((team == 0) & alive, pool_bodies, 0.0), axis=1)
        _b1 = jnp.sum(jnp.where((team == 1) & alive, pool_bodies, 0.0), axis=1)
        opp_bodies = jnp.where(team == 0, _b1[:, None], _b0[:, None])
    else:
        opp_bodies = jnp.zeros_like(rule_window)
    summon_open = ((rule_kind == _R_SUMMON_VULN) & incoming & alive
                   & (rule_p2 > 0.0) & (opp_bodies >= rule_p2))
    rule_window = jnp.where(summon_open, jnp.maximum(rule_window, rule_p1), rule_window)

    # Revive is per-holder-turn progress, so `rule_progress` is the counter and p1 the period.
    rev_hold = (rule_kind == _R_REVIVE) & incoming & (rule_p1 > 0.0)
    rule_progress = jnp.where(rev_hold, rule_progress + 1.0, rule_progress)
    fire = rev_hold & (rule_progress >= jnp.maximum(rule_p1, 1.0))
    any_fire = jnp.any(fire, axis=1)
    rev_frac = jnp.max(jnp.where(fire, rule_p2, 0.0), axis=1)
    dead_ally = (team == starting[:, None]) & ~alive
    has_dead = jnp.any(dead_ally, axis=1)
    rev_idx = jnp.argmax(jnp.where(dead_ally, max_hp, -1.0), axis=1)
    revive = any_fire & has_dead
    # Revive fraction reads the EFFECTIVE ceiling on an erosion board
    # (base max is kept for the body pick above): erosion suffered
    # before death is permanent for the fight and a revive does not
    # restore it. `eff_max=None` is the pre-erosion board, verbatim.
    _rev_base = max_hp if eff_max is None else eff_max
    revive_hp = rev_frac * _rev_base[rows, rev_idx]
    slot = (jnp.arange(n)[None, :] == rev_idx[:, None])
    hp = jnp.where(revive[:, None] & slot, revive_hp[:, None], hp)
    alive = hp > 0.0
    rule_progress = jnp.where(fire, 0.0, rule_progress)
    if pool_bodies is not None:
        # Summons do not resurrect (w49-smallfix): the strike intercept can
        # wipe the revived owner's pool_hp while leaving pool_bodies
        # untouched, and the final death-clear keys on alive-after-revive,
        # so without this the revived row kept bodies over a zero pool.
        pool_bodies = jnp.where(revive[:, None] & slot, 0.0, pool_bodies)

    return {"hp": hp, "alive": alive, "rule_window": rule_window,
            "rule_progress": rule_progress, "res_strip": res_strip,
            "strip_rounds": strip_rounds, "pool_bodies": pool_bodies}


def _rule_ap_trigger(ap, alive, team, starting, rule_kind, rule_p1, rule_p2,
                     rule_p3, rule_window):
    """ap_at_least fires after the incoming team's AP has been refilled."""
    incoming = (team == starting[:, None])
    opened = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_AP_AT_LEAST)
              & incoming & alive & (ap >= rule_p3))
    return jnp.where(opened, jnp.maximum(rule_window, rule_p2), rule_window)


def step(state: Dict[str, jax.Array],
         actions: Dict[str, jax.Array],
         tables: Dict[str, jax.Array],
         cfg: Config, key=None) -> Dict[str, jax.Array]:
    """Apply one team's turn. ``actions`` has move [B,N], spell [B,N], target [B,N]."""
    if getattr(cfg, "sequential_casts", False):
        if getattr(cfg, "absorb_forced_pass", False):
            return _step_sequential_absorb_forced_pass(
                state, actions, tables, cfg, key=key)
        return _step_sequential(state, actions, tables, cfg, key=key)
    hp = state["hp"]
    max_hp = state["max_hp"]
    ap = state["ap"]
    mp = state["mp"]
    dist_legacy = _dist_legacy(state)
    dist = _as_pairwise(state["dist"])
    alive = state["alive"]
    team = state["team"]
    acting = state["acting_team"]
    power = state["power"]
    res = state["res"]
    batch = hp.shape[0]
    rows = jnp.arange(batch)
    pass_index = cfg.spells
    # Regime flat stats (w49-foldfix): fixed damage binds on any board
    # carrying the spec key; the flat heal bonus binds only on vec-power
    # boards (scalar boards keep the legacy heal expression verbatim).
    fixed_flat_state = state.get("fixed_damage")
    has_fixed_flat = fixed_flat_state is not None
    heals_flat_state = state.get("heals")
    has_heals_flat = heals_flat_state is not None and power.ndim == 3
    # Timed characteristic reductions. Absent from a state that predates them, and zero is exactly
    # the arithmetic the old refill assumed, so boards without the columns cannot drift.
    ap_mod = state.get("ap_mod", jnp.zeros_like(ap))
    mp_mod = state.get("mp_mod", jnp.zeros_like(mp))
    mod_rounds = state.get("mod_rounds", jnp.zeros_like(ap))

    has_summons = all(key in tables for key in SUMMON_TABLES)
    has_killgate = all(key in tables for key in KILL_GATE_TABLES)
    kill_species = state.get("monster_id")
    if has_summons:
        pool_hp = state.get("pool_hp", jnp.zeros((batch, cfg.n_actors)))
        pool_dmg = state.get("pool_dmg", jnp.zeros((batch, cfg.n_actors)))
        # Per-owner cap (w49-summonowner): a swarm cannot outbulk its OWN
        # summoner -- 4 casts per turn of an 8-body spell would otherwise
        # print an army with no ceiling. The per-owner analog of the old
        # team-sum cap is the owner's BASE max HP: erosion lowers the
        # fighter's effective ceiling only, the pool ceiling stays base max
        # (erosionimpl deviation, kept per-owner here), and pool-absorbed
        # damage erodes nothing.
        pool_cap = max_hp          # [B, N] per-owner ceiling
    # Start-of-turn damage ("TB") is presence-gated on its optional table, exactly like the
    # summon columns: no table, no state, no tick, and the pre-poison fight is bit-identical.
    has_dot = "spell_triggered_start_of_turn" in tables
    has_dot_elem = has_dot and "spell_triggered_start_of_turn_elem" in tables
    if has_dot:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, cfg.n_actors)))
        if has_dot_elem:
            dot_damage_elem = state.get(
                "dot_damage_elem", jnp.zeros((batch, cfg.n_actors, 5)))
    else:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, cfg.n_actors)))
    has_dot_eot = "spell_triggered_end_of_turn" in tables
    has_dot_eot_elem = has_dot_eot and "spell_triggered_end_of_turn_elem" in tables
    if has_dot_eot:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, cfg.n_actors)))
        if has_dot_eot_elem:
            dot_eot_damage_elem = state.get(
                "dot_eot_damage_elem", jnp.zeros((batch, cfg.n_actors, 5)))
    else:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, cfg.n_actors)))
    has_state = any(key in tables for key in STATE_TABLES)
    if has_state:
        state_id = state.get("state_id", jnp.zeros((batch, cfg.n_actors)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, cfg.n_actors)))
    has_shield = "spell_shield" in tables
    if has_shield:
        shield = state.get("shield", jnp.zeros((batch, cfg.n_actors)))
    has_invis = ("spell_invis_duration" in tables) or ("invis_rounds" in state)
    if has_invis:
        # Presence-gated like shield; a resumed state without the keys
        # default-fills zeros and gains them on the way out.
        invis_rounds = state.get("invis_rounds", jnp.zeros((batch, cfg.n_actors)))
        invis_level = state.get("invis_level", jnp.zeros((batch, cfg.n_actors)))
    else:
        invis_rounds = None
        invis_level = None
    # Shield expiry timer (fidelity1): active only with a duration
    # source carried; a resumed state without the key default-fills
    # permanent (-1) so a legacy pool in flight never expires early.
    has_shield_expiry = has_shield and (
        "shield_rounds" in state or "spell_buff_duration" in tables
        or "spell_duration" in tables)
    if has_shield_expiry:
        shield_rounds = state.get(
            "shield_rounds", jnp.full((batch, cfg.n_actors), -1.0))
    # Per-grant shield expiry (w52-healshield; see SHIELD_TABLES):
    # active only when grant state is actually carried (created by
    # `initial_state` under the same duration gate, or hand-carried).
    # A resumed pre-grant state keeps the whole-pool mirror tick bit
    # for bit.
    has_shield_grants = has_shield and "shield_grants" in state
    if has_shield_grants:
        shield_grants = state["shield_grants"]
        shield_grant_rounds = state.get(
            "shield_grant_rounds", jnp.zeros_like(shield_grants))
        shield_grant_src = state.get(
            "shield_grant_src", jnp.full(shield_grants.shape, -1.0))
        if not has_shield_expiry:
            has_shield_expiry = True
            shield_rounds = state.get(
                "shield_rounds", jnp.full((batch, cfg.n_actors), -1.0))
    # Client collision formula inputs (fidelity1): presence-gated on
    # the `level` state initial_state carried from the spec.
    has_level = "level" in state
    if has_level:
        level_arr = state["level"]
        push_bonus_arr = state.get(
            "push_bonus", jnp.zeros((batch, cfg.n_actors)))
        push_reduction_arr = state.get(
            "push_reduction", jnp.zeros((batch, cfg.n_actors)))
    has_erosion = bool(getattr(cfg, "erosion", True))
    has_erosion_tables = "spell_erosion_pct" in tables
    # Eroded-HP damage needs the erosion pool to exist; shield splash
    # needs a shield pool to pay into (see ERODED/SPLASH_TABLES).
    has_eroded = has_erosion and "spell_eroded_pct" in tables
    has_splash = has_shield and "spell_splash_pct" in tables
    if has_erosion:
        # A resumed pre-erosion state default-fills zeros here and gains
        # the keys on the way out; erosion=False creates none and every
        # erosion branch below is skipped, bit for bit.
        eroded = state.get("erosion_total", jnp.zeros((batch, cfg.n_actors)))
        erosion_bonus = state.get(
            "erosion_bonus", jnp.zeros((batch, cfg.n_actors)))
        erosion_rounds = state.get(
            "erosion_rounds", jnp.zeros((batch, cfg.n_actors)))
        erosion_actor_src = state.get(
            "erosion_actor_src",
            jnp.full((batch, cfg.n_actors), -1.0, dtype=jnp.float32))
    has_parry = (any(key in tables for key in PARRY_TABLES)
                 or any(key in state for key in PARRY_STATE_KEYS))
    if has_parry:
        # Parry pools (see PARRY_TABLES): default-filled on a resumed
        # pre-parry state, emitted on the way out below.
        parry_ap = state.get("parry_ap", jnp.zeros((batch, cfg.n_actors)))
        parry_mp = state.get("parry_mp", jnp.zeros((batch, cfg.n_actors)))
        parry_rounds = state.get(
            "parry_rounds", jnp.zeros((batch, cfg.n_actors)))
        parry_duration = state.get(
            "parry_duration", jnp.zeros((batch, cfg.n_actors)))
        parry_mask = state.get(
            "parry_trigger_mask", jnp.zeros((batch, cfg.n_actors)))
        # Standing instant-parry carriage (w52-healshield; see
        # PARRY_TABLES): default-filled beside the pools. The base
        # fold (`parry_base_ap/mp`, seeded from spec at build) is not
        # read here -- it rides the `{**state}` passthrough untouched.
        parry_stand_ap = state.get(
            "parry_stand_ap", jnp.zeros((batch, cfg.n_actors)))
        parry_stand_mp = state.get(
            "parry_stand_mp", jnp.zeros((batch, cfg.n_actors)))
        parry_stand_rounds = state.get(
            "parry_stand_rounds", jnp.zeros((batch, cfg.n_actors)))
    has_contrat = bool(getattr(cfg, "contrat", True)) and (
        "spell_ids" in tables
        or any(key in state for key in CONTRAT_STATE_KEYS))
    if has_contrat:
        # Contrat pools (see the CONTRAT_* block): default-filled on a
        # resumed pre-Contrat state, emitted on the way out below.
        contrat_source = state.get("contrat_source", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32))
        contrat_rounds = state.get(
            "contrat_rounds", jnp.zeros((batch, cfg.n_actors)))
        contractueur_target = state.get("contractueur_target", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32))
        contrat_hp_cut = state.get(
            "contrat_hp_cut", jnp.zeros((batch, cfg.n_actors)))
        contrat_hp_rounds = state.get(
            "contrat_hp_rounds", jnp.zeros((batch, cfg.n_actors)))
    # Element flat damage reduction characteristic (spec-gated; None
    # reads as 0 at every pricing site -- the client S5 subtraction).
    flat_red = state.get("flat_reduction")
    has_teleport = ("spell_teleport_kind" in tables or "spell_swap" in tables
                    or "spell_carry" in tables or "spell_throw" in tables)
    has_zone = "spell_zone_kind" in tables
    # Living Aura gate (see the AURA_* block): grid boards carrying
    # the planned aura tables (or a hand-carried aura state), and
    # `cfg.aura` on. Shipped packs emit no spell_aura table today,
    # so this is False there and no aura array is ever touched.
    has_aura = bool(getattr(cfg, "aura", True)) and (
        ("spell_aura_kind" in tables and "spell_aura_ring_dmg" in tables)
        or any(key in state for key in AURA_STATE_KEYS))
    has_pools = (any(key in tables for key in BUFF_POOL_TABLES)
                 or any(key in state for key in BUFF_POOL_STATE_KEYS)
                 or any(key in state for key in TRIGGER_STATE_KEYS))
    has_punishment = (any(key in tables for key in PUNISHMENT_TABLES)
                      or "punishment_accum" in state)
    has_charge = (any(key in tables for key in CHARGE_TABLES)
                  or "charge_mod" in state)
    has_triggers = has_punishment or has_charge
    if has_triggers:
        punishment_accum = state.get(
            "punishment_accum", jnp.zeros((batch, cfg.n_actors)))
        punishment_cap = state.get(
            "punishment_cap", jnp.zeros((batch, cfg.n_actors)))
        charge_mod = state.get("charge_mod", jnp.zeros((batch, cfg.n_actors)))
        charge_ref = state.get("charge_ref", jnp.zeros((batch, cfg.n_actors)))
        charge_rounds = state.get(
            "charge_rounds", jnp.zeros((batch, cfg.n_actors)))
    if has_pools:
        resist_mod = state.get("resist_mod", jnp.zeros((batch, cfg.n_actors, 5)))
        power_mod = state.get("power_mod", jnp.zeros((batch, cfg.n_actors)))
        range_mod = state.get("range_mod", jnp.zeros((batch, cfg.n_actors)))
        range_spell_mod = state.get("range_spell_mod", jnp.zeros((batch, cfg.n_actors)))
        range_spell_ref = state.get("range_spell_ref", jnp.zeros((batch, cfg.n_actors)))
        range_lock_ref = state.get("range_lock_ref", jnp.zeros((batch, cfg.n_actors)))
        range_lock_val = state.get("range_lock_val", jnp.zeros((batch, cfg.n_actors)))
        resist_rounds = state.get("resist_rounds", jnp.zeros((batch, cfg.n_actors)))
        power_rounds = state.get("power_rounds", jnp.zeros((batch, cfg.n_actors)))
        range_rounds = state.get("range_rounds", jnp.zeros((batch, cfg.n_actors)))
        range_spell_rounds = state.get("range_spell_rounds", jnp.zeros((batch, cfg.n_actors)))
        resist_source = state.get("resist_source", jnp.zeros((batch, cfg.n_actors)))
        power_source = state.get("power_source", jnp.zeros((batch, cfg.n_actors)))
        range_source = state.get("range_source", jnp.zeros((batch, cfg.n_actors)))
        range_spell_source = state.get(
            "range_spell_source", jnp.zeros((batch, cfg.n_actors)))
        _no_src = jnp.full((batch, cfg.n_actors), -1.0, dtype=jnp.float32)
        resist_actor_src = state.get("resist_actor_src", _no_src)
        power_actor_src = state.get("power_actor_src", _no_src)
        range_actor_src = state.get("range_actor_src", _no_src)
        range_spell_actor_src = state.get("range_spell_actor_src", _no_src)
    has_mult = (any(key in tables for key in MULT_TABLES)
                or any(key in state for key in MULT_STATE_KEYS))
    if has_mult:
        # Multiplier pools (see MULT_TABLES): default-filled on a resumed
        # pre-multiplier state, emitted on the way out below.
        dealt_mult = state.get(
            "dealt_mult", jnp.zeros((batch, cfg.n_actors, 5)))
        received_mult = state.get(
            "received_mult", jnp.zeros((batch, cfg.n_actors, 5)))
        dealt_mult_rounds = state.get(
            "dealt_mult_rounds", jnp.zeros((batch, cfg.n_actors)))
        received_mult_rounds = state.get(
            "received_mult_rounds", jnp.zeros((batch, cfg.n_actors)))
    # Step-entry fold (SPEC s1.4): effective power/resist are snapshotted once
    # per step from the pools as they stand at entry; pools armed during this
    # step bite from the next. No pools -> the raw arrays, bit-identical.
    if has_pools:
        power_eff = (power + power_mod[:, :, None] if power.ndim == 3
                     else power + power_mod)
        res_eff = res + resist_mod
    else:
        power_eff = power
        res_eff = res
    has_limits = any(key in tables for key in LIMIT_TABLES)
    if has_limits:
        _s_dim = tables["spell_ap"].shape[2]
        cast_turn_counts = state.get(
            "cast_turn_counts", jnp.zeros((batch, cfg.n_actors, _s_dim)))
        cast_target_counts = state.get(
            "cast_target_counts", jnp.zeros((batch, cfg.n_actors, _s_dim, cfg.n_actors)))
        cast_fight_counts = state.get(
            "cast_fight_counts", jnp.zeros((batch, cfg.n_actors, _s_dim)))
        if "cast_cooldowns" in state:
            cast_cooldowns = state["cast_cooldowns"]
        elif "spell_initial_cooldown" in tables:
            cast_cooldowns = jnp.maximum(
                jnp.asarray(tables["spell_initial_cooldown"], dtype=jnp.float32), 0.0)
        else:
            cast_cooldowns = jnp.zeros((batch, cfg.n_actors, _s_dim))
        cast_turn_seen = state.get(
            "cast_turn_seen", jnp.zeros((batch, cfg.n_actors), dtype=bool))
        state_source = state.get("state_source", jnp.zeros((batch, cfg.n_actors)))
        # Timer-family cast physics (duration cut / dispel) reads these even
        # on a limits board carrying no STATE tables.
        state_id = state.get("state_id", jnp.zeros((batch, cfg.n_actors)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, cfg.n_actors)))
    else:
        state_id = state.get("state_id", jnp.zeros((batch, cfg.n_actors)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, cfg.n_actors)))
        state_source = state.get("state_source", jnp.zeros((batch, cfg.n_actors)))
    has_timer_family = any(key in tables for key in (
        *DURATION_CUT_TABLES, *DISPEL_TABLES, *ROLL_CLAMP_TABLES, *STEAL_TABLES,
        *HOT_TABLES, *IMMUNITY_TABLES, *COOLDOWN_MOD_TABLES))
    if has_timer_family:
        dot_source = state.get("dot_source", jnp.zeros((batch, cfg.n_actors)))
        dot_eot_source = state.get("dot_eot_source", jnp.zeros((batch, cfg.n_actors)))
        hot_rounds = state.get("hot_rounds", jnp.zeros((batch, cfg.n_actors)))
        hot_heal = state.get("hot_heal", jnp.zeros((batch, cfg.n_actors)))
        hot_source = state.get("hot_source", jnp.zeros((batch, cfg.n_actors)))
        hot_eot_rounds = state.get("hot_eot_rounds", jnp.zeros((batch, cfg.n_actors)))
        hot_eot_heal = state.get("hot_eot_heal", jnp.zeros((batch, cfg.n_actors)))
        hot_eot_source = state.get("hot_eot_source", jnp.zeros((batch, cfg.n_actors)))
        clamp_min_rounds = state.get("clamp_min_rounds", jnp.zeros((batch, cfg.n_actors)))
        clamp_max_rounds = state.get("clamp_max_rounds", jnp.zeros((batch, cfg.n_actors)))
        immunity_spell_id = state.get("immunity_spell_id", jnp.zeros((batch, cfg.n_actors)))
        immunity_rounds = state.get("immunity_rounds", jnp.zeros((batch, cfg.n_actors)))
        if not has_limits:
            # With limit tables present the block above owns this counter
            # (state array or spell_initial_cooldown seed, spell-slot
            # width); re-reading `state` here would drop that seed.
            _cd_dim = (tables["spell_ap"].shape[2] if "spell_ap" in tables
                       else cfg.spells)
            cast_cooldowns = state.get(
                "cast_cooldowns", jnp.zeros((batch, cfg.n_actors, _cd_dim)))
    has_self = any(key in tables for key in SELF_TABLES)
    # Tackle presence gate (see TACKLE_STATE_KEYS): both stats carried in
    # state or the walk never sees them. `invis_rounds` is read only when
    # an invisibility pool carries it (REPORT 1.5 name) -- absent today.
    has_tackle = all(key in state for key in TACKLE_STATE_KEYS)
    if has_tackle:
        tackle_block = jnp.asarray(state["tackle_block"], dtype=jnp.float32)
        tackle_evade = jnp.asarray(state["tackle_evade"], dtype=jnp.float32)
        tackle_invis = state.get("invis_rounds")
    else:
        tackle_block = tackle_evade = tackle_invis = None
    has_best = "spell_best_damage" in tables
    has_heal_route = any(key in tables for key in HEAL_ROUTE_TABLES)
    # w52-fix-pricing presence gates (MP_BASED_TABLES / NO_BOOST_TABLES):
    # absent tables keep every cast-site branch on the legacy path.
    has_mp_based = "spell_mp_damage" in tables
    has_no_boost = "spell_no_boost" in tables
    # Boss-rule physics is presence-gated on the corpus column. With no `rule_kind` every
    # block below is skipped and the old fight is reproduced bit for bit.
    has_rules = "rule_kind" in state
    if has_rules:
        rule_kind = state["rule_kind"]
        rule_p1 = state["rule_p1"]
        rule_p2 = state["rule_p2"]
        rule_p3 = state["rule_p3"]
        rule_window = state["rule_window"]
        rule_progress = state["rule_progress"]
        res_strip = state["res_strip"]
        strip_rounds = state["strip_rounds"]
        boss_dmg_taken = state["boss_dmg_taken"]
        elem_mask = state["elem_mask"]
        ap_spent = state["ap_spent"]
        if has_summons:
            pool_bodies = state.get("pool_bodies", jnp.zeros((batch, cfg.n_actors)))
        else:
            pool_hp = None
            pool_dmg = None
            pool_bodies = None
            pool_cap = None

    grid = _grid_ctx(state)
    cell = grid["cell"] if grid is not None else None
    if grid is not None:
        # Positional state (created iff the spec carried `cell`, never
        # table-gated); a resumed pre-S3 grid state default-fills here.
        prev_cell = state.get("prev_cell", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)).astype(jnp.int32)
        turn_start_cell = state.get(
            "turn_start_cell", cell).astype(jnp.int32)
        carried_by = state.get("carried_by", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)).astype(jnp.int32)
        if has_zone:
            # Zone cells (created in initial_state iff spec carried
            # `cell` AND zone tables present); a resumed grid state
            # without them default-fills empty here.
            zones = _zones_from_state(state, batch)
        if has_aura:
            # Aura marks (see _aura_cast_apply for the tuple order);
            # a resumed state without them default-fills inactive.
            aura = (
                state.get("aura_active",
                          jnp.zeros((batch, cfg.n_actors), dtype=bool)),
                state.get("aura_radius", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_base_radius",
                          jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_anchor", jnp.full(
                    (batch, cfg.n_actors), -1, dtype=jnp.int32)),
                state.get("aura_detached",
                          jnp.zeros((batch, cfg.n_actors), dtype=bool)),
                state.get("aura_elem", jnp.zeros(
                    (batch, cfg.n_actors), dtype=jnp.int32)),
                state.get("aura_spell_slot", jnp.full(
                    (batch, cfg.n_actors), -1, dtype=jnp.int32)),
                state.get("aura_spell_id",
                          jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_stride", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_blocks", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_rounds", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_triggered", jnp.zeros(
                    (batch, cfg.n_actors, cfg.n_actors), dtype=bool)))

    move = actions["move"].astype(jnp.int32)
    spell = actions["spell"].astype(jnp.int32)
    target = actions["target"].astype(jnp.int32)
    # S5 dest head, raw relative offsets (see `_DEST_CENTER_CELL`).
    # Consumed only behind `cfg.dest_cell`: an absent dest (legacy /
    # empirical rows) keeps the S3 no-op kind1 and legacy walk, and a
    # dest handed in under the flag off is ignored bit for bit.
    dest_row_all = actions.get("dest")
    _dest_on_cfg = bool(getattr(cfg, "dest_cell", False)) \
        and dest_row_all is not None

    # Slot order is the initiative order after sorting in the dataset builder.
    # A simple sequential loop is enough: each actor reads the state left by
    # the previous one, which is what makes a kill cancel the victim's action.
    still_running = ~state["done"]
    for i in range(cfg.n_actors):
        act = alive[:, i] & (team[:, i] == acting) & still_running
        if not isinstance(act, jnp.ndarray):  # trace sanity on either backend
            # `jnp`, not `jax`: the numpy branch of the backend shim sets `jax = None`, so
            # naming the package here made `step()` unloadable on exactly the interpreter
            # the shim exists to serve. Measured 2026-11-05 by the env suite the gate runs
            # as a subprocess: AttributeError 'NoneType' object has no attribute 'Array'.
            act = jnp.asarray(act)

        s = spell[:, i]
        f = _take_actor_spell(tables, i, jnp.minimum(s, pass_index))
        real = act & (s < pass_index)
        tgt = jnp.clip(target[:, i], 0, cfg.n_actors - 1)
        # Per-caster spell-id for origin tagging (406 dispel) and cooldown mods.
        cast_spell_id = f.get("spell_id", jnp.full((batch,), -1.0))
        if has_pools:
            # Effective max range once per actor/spell, before any snap /
            # legality / grid-move consumer: mutate the gathered f dict
            # (rmax_eff threaded via f, _grid_legality/_grid_move untouched
            # -- they read f["rmax"], which now carries the eff value).
            f["rmax_eff"] = _rmax_eff(
                f["rmax"], f["rmin"], f["range_can_boost"], cast_spell_id,
                range_mod[rows, i], range_spell_mod[rows, i],
                range_spell_ref[rows, i], range_lock_ref[rows, i],
                range_lock_val[rows, i])
            f["rmax"] = f["rmax_eff"]

        # -- movement first ------------------------------------------------
        # The client's turn is walk-then-cast, and `action_masks` admits a spell on
        # any MP-reachable distance, so MP is spent here. If the walked distance is
        # not legal for the chosen spell while some reachable one is, the actor lands
        # on the nearest legal reachable distance instead -- the "move to a cell you
        # can cast from" that `LivePolicy._cast_cell` already does on the live path.
        # This is also what the module docstring has always claimed ("pays MP once to
        # close or open the gap, then casts"); the order below is what makes it true.
        budget = jnp.where(act, mp[:, i], 0.0)
        direction = jnp.where(move[:, i] == 0, -1.0,
                              jnp.where(move[:, i] == (4 if getattr(cfg, "n_moves", 3) == 5 else 2), 1.0, 0.0))
        # Pairwise walk: the segment/snap arithmetic runs on the caster-target
        # pair; a pass walks against the nearest living enemy (legacy: the
        # mover's own scalar, which is its diagonal). The landed delta against
        # that reference is then applied to every pair involving the mover
        # (`_apply_move_delta`): approach shrinks them all by the walked amount
        # (per-pair clamped >= 1), retreat grows them, hold leaves them -- the
        # no-bearing hybrid the module docstring states. On a legacy board the
        # reference pair is the mover's scalar for any target (row-constant,
        # diagonal included), so this is the old scalar walk unchanged.
        pair_tgt = dist[rows, i, tgt]
        nearest_foe = jnp.min(jnp.where(
            alive & (team != team[:, i][:, None]), dist[:, i, :],
            float(cfg.max_dist)), axis=1)
        # A vector self-target has pair_tgt == 0 identically: walking cannot
        # change it, and clipping 0 +/- MP into [1, max] would turn an approach
        # into a +1 retreat of every other pair. Self-targets therefore walk
        # against the nearest living enemy, exactly as a pass does -- moving
        # then casting a self spell keeps its meaning and spends the same MP.
        # Legacy boards are excluded: their diagonal carries the scalar, so
        # pair_tgt already is the old walk reference for a self-cast.
        use_ref = (~real) | ((tgt == i) & ~dist_legacy)
        ref_dist = jnp.where(use_ref,
                             jnp.where(dist_legacy, dist[:, i, i], nearest_foe),
                             pair_tgt)
        walked = jnp.clip(pair_tgt + direction * budget, 1.0, float(cfg.max_dist))
        walked_ref = jnp.clip(ref_dist + direction * budget, 1.0, float(cfg.max_dist))
        # The walk is one-directional and the whole bar is offered, so the distances the actor
        # can actually arrive at are the segment between where it stands and where the chosen
        # direction would take it. Stopping at the first legal distance *along that segment*
        # is what "walk in, then cast" means; it is also why a hold is not a free teleport --
        # holding collapses the segment to the current distance, so an out-of-range spell stays
        # out of range and the move head keeps its meaning. Snap is enemy-only on legacy
        # boards (their ally bypass made it moot); vector boards snap ally casts too, so
        # `action_masks`' per-pair reach interval and this landing cannot disagree.
        seg_lo = jnp.minimum(pair_tgt, walked)
        seg_hi = jnp.maximum(pair_tgt, walked)
        land_lo = jnp.maximum(seg_lo, f["rmin"])
        land_hi = jnp.minimum(seg_hi, f["rmax"])
        snap = (real & (~f["ally"] | ~dist_legacy)
                & ~((walked >= f["rmin"]) & (walked <= f["rmax"]))
                & (land_lo <= land_hi))
        landed_tgt = jnp.where(snap, jnp.clip(walked, land_lo, land_hi), walked)
        delta = jnp.where(act, jnp.where(use_ref, walked_ref - ref_dist,
                                         landed_tgt - pair_tgt), 0.0)
        # S5: decode this actor's dest against its PRE-WALK cell once;
        # walk landing, teleport-kind1/throw and zone center all read
        # the same absolute target this step.
        _dest_abs_i = (_dest_abs_from_raw(cell[:, i],
                                          dest_row_all[rows, i])
                       if (_dest_on_cfg and grid is not None) else None)
        _tackle_mp_spend = jnp.zeros((batch,), dtype=jnp.float32)
        _tackle_mp_keep = jnp.zeros((batch,), dtype=bool)
        if grid is not None:
            # Grid rows walk cells on the arena graph and re-gather dist;
            # fallback rows keep the pairwise delta path (delta above).
            # A carried holder's walk is suppressed (it rides its carrier);
            # a landed walk stamps prev_cell with the pre-walk cell and the
            # carried actor follows the carrier's new cell.
            _old_i_cell = cell[:, i]
            _walk_act = act & (carried_by[:, i] < 0)
            (new_cell, grid_dist, _tackle_ap_loss, _tackle_mp_spend,
             _tackle_mp_keep) = _grid_move(
                grid, cell, dist, i, tgt, alive, team, direction, budget,
                _walk_act, real, use_ref, f, cfg, carried_by=carried_by,
                dest_cell=_dest_abs_i, tackle_block=tackle_block,
                tackle_evade=tackle_evade, ap_now=ap[:, i],
                invis_rounds=invis_rounds, actor_state=state_id)
            cell = jnp.where(grid["row_valid"][:, None], new_cell, cell)
            if has_tackle:
                # Tackle AP loss of the walk just taken, deducted before
                # cast legality below. MP side: on a tackled departure
                # or a rejection `_tackle_mp_keep` books spend =
                # MP_loss + achieved steps (rejection: spend 0, bar
                # untouched) at the spend site below; every other row
                # keeps the legacy whole-bar spend bit-for-bit (see the
                # TACKLE_STATE_KEYS block).
                ap = at(ap)[:, i].set(jnp.where(
                    _walk_act, jnp.maximum(ap[:, i] - _tackle_ap_loss, 0.0),
                    ap[:, i]))
            _walked = (grid["row_valid"] & _walk_act
                       & (cell[rows, i] != _old_i_cell))
            prev_cell = at(prev_cell)[rows, i].set(
                jnp.where(_walked, _old_i_cell, prev_cell[rows, i]))
            _pre_sync = cell
            cell = _grid_sync_carried(cell, carried_by)
            if has_zone:
                # Trap on walk LANDING only (the mover's final cell;
                # pass-through cells are unrecoverable from
                # `_grid_move` -- solver parity, client-preview
                # divergence U2, KEPT unchanged). A hold /
                # no-cell-change walk and standing on a trap at
                # turn start never fire. Bomb marks do not detonate
                # on voluntary walk landings (displacement-only,
                # client :87543 pushed-entity marks).
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                if has_contrat:
                    _ct_pre_hp = hp[rows, i]
                    _ct_owner = zones[1][rows, jnp.clip(
                        cell[rows, i], 0, _ZONE_CELLS - 1)]
                hp, _zone_shield, zones = _zone_trap_fire(
                    hp, shield if has_shield else None, zones, i,
                    cell[:, i], _walked, team, power_eff, res_eff,
                    grid=grid, allow_bombs=False,
                    contrat_source=contrat_source if has_contrat else None,
                    contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
                if has_contrat:
                    # Walk-into-trap kill of a contracted mover: credit
                    # the trap owner's team (the network's core kill).
                    (hp, ap_mod, mod_rounds, contrat_source,
                     contrat_rounds,
                     contractueur_target) = _contrat_on_death(
                         hp, ap_mod, mod_rounds, contrat_source,
                         contrat_rounds, contractueur_target, team,
                         rows, i,
                         team[rows, jnp.clip(_ct_owner, 0,
                                             team.shape[1] - 1)],
                         _ct_pre_hp > 0.0)
                # G9: riders the sync carried onto a trap cell fire it
                # on the RIDER (sync-delta mask, enemy-of-owner gate
                # inside `_zone_trap_fire`, as the positional landings).
                _rider_land = ((cell != _pre_sync)
                               & grid["row_valid"][:, None]
                               & (carried_by >= 0)
                               & (jnp.arange(cell.shape[1])[None, :] != i))
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                hp, _zone_shield, zones = _zone_trap_landings(
                    hp, shield if has_shield else None, zones, cell,
                    _rider_land, team, power_eff, res_eff, grid=grid,
                    contrat_source=contrat_source if has_contrat else None,
                    contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
                alive = hp > 0.0
                act = act & (hp[:, i] > 0.0)
            if has_aura:
                # Aura landing sweep (walk landing, both twins): the
                # mover entering an aura, or a source carrying its
                # aura onto a victim, pays here; the once-set gates
                # re-pays within the source-turn. Candidates are the
                # actors this walk actually moved (the mover, riders
                # the sync carried) -- plus every victim when the
                # mover is an aura source that walked (its aura was
                # carried onto them). Hold/no-change walks sweep
                # nobody.
                _aura_cand = grid["row_valid"][:, None] & (hp > 0.0)
                _moved = jnp.zeros_like(_aura_cand)
                _moved = at(_moved)[rows, i].set(_walked)
                _moved = _moved | ((cell != _pre_sync)
                                   & grid["row_valid"][:, None])
                _aura_cand = _aura_cand & (_moved | (
                    aura[0][:, i][:, None] & _walked[:, None]))
                hp, _aura_shield, aura, _aer = _aura_fire(
                    hp, shield if has_shield else None, aura, grid, cell,
                    team, _aura_cand,
                    power_eff, res_eff,
                    _eff_max(max_hp, eroded) if has_erosion else max_hp,
                    tables, eroded=eroded if has_erosion else None,
                    erosion_bonus=(erosion_bonus if has_erosion else None),
                    contrat_source=(contrat_source if has_contrat else None),
                    contrat_rounds=(contrat_rounds if has_contrat else None),
                    heals_flat=(heals_flat_state if has_heals_flat else None),
                    res_base=res)
                if has_erosion:
                    eroded = _aer
                if has_shield:
                    shield = _aura_shield
                alive = hp > 0.0
                act = act & (hp[:, i] > 0.0)
            dist = jnp.where(grid["row_valid"][:, None, None],
                             _grid_recompute_dist(grid, cell, dist, cfg), dist)
            dist = _apply_move_delta(dist, i, jnp.where(grid["row_valid"], 0.0, delta),
                                     act, dist_legacy, cfg)
        else:
            dist = _apply_move_delta(dist, i, delta, act, dist_legacy, cfg)
        # MP spend: legacy whole-bar, except tackled departures /
        # tackle rejections (`_tackle_mp_keep`), which book
        # MP_loss + achieved steps and preserve any remainder (a
        # rejection books 0 -- whole move silently refused, bar and
        # AP untouched). CAST (pairwise rows): range reads the board
        # `dist` input (Manhattan on vector boards); line/diagonal/LoS
        # have no geometry off-grid and stay step-enforced grid-only
        # below -- see the metric audit above `_grid_legality`.
        # MP-based ratio source (w52-fix-pricing): capture the caster's
        # MP BEFORE this spend zeroes the bar -- the legacy whole-bar
        # booking would otherwise read ratio 0 at every cast pricing
        # below. Tackle-keep rows (a real partial walk) read the
        # post-walk remainder instead, the true current MP.
        _mp_cast_pre = mp[:, i]
        mp = at(mp)[:, i].set(jnp.where(
            act, jnp.where(_tackle_mp_keep,
                           jnp.maximum(mp[:, i] - _tackle_mp_spend, 0.0),
                           0.0), mp[:, i]))
        _mp_ratio_cast = (_mp_ratio(
            jnp.where(_tackle_mp_keep, mp[:, i], _mp_cast_pre),
            jnp.maximum(state["mp_max"][:, i] + mp_mod[rows, i], 0.0))
            if has_mp_based else None)

        # -- cast (repeat while AP allows), at the distance just landed on --
        tgt_team = _gather_target(team, tgt)
        same_side = tgt_team == team[:, i]
        team_ok = jnp.where(f["ally"], same_side, ~same_side)
        in_range = (dist[rows, i, tgt] >= f["rmin"]) & (dist[rows, i, tgt] <= f["rmax"])
        range_ok = jnp.where(f["ally"] & dist_legacy, jnp.ones_like(in_range), in_range)
        if grid is not None:
            # Grid rows judge range on client Manhattan rings +
            # alignment/LoS (`_grid_legality`), never the pairwise entry.
            tgt_cell = cell[rows, tgt]
            g_ok = _grid_legality(grid, grid["arena"], cell[:, i], tgt_cell,
                                  f["rmin"], f["rmax"], f, cell=cell,
                                  alive=alive, caster_idx=i, target_idx=tgt,
                                  invis_to=_invis_to(invis_rounds, team, i))
            g_applies = (grid["row_valid"] & (cell[:, i] >= 0)
                         & (tgt_cell >= 0))
            range_ok = jnp.where(g_applies, g_ok, range_ok)

        # Power and resistance do not change inside a turn, so the per-cast
        # amount is computed once; only legality and the target's life are
        # re-read on each repetition.
        resist = _element_resist(res_eff, tgt, f["element"])
        # Touch erosion booking (w49-erosiontouch): BASE (equipment)
        # resist twin of the payout resist -- raw `res` state only,
        # spell-granted `resist_mod` excluded. `damage_base` below
        # mirrors every payout factor (power, dealt/received mults,
        # Contrat) with only this resist source swapped.
        resist_base = _element_resist(res, tgt, f["element"])
        _cmult = (_contrat_mult(contrat_source, contrat_rounds, team,
                                rows, tgt, i)
                  if has_contrat else None)
        # Per-element power: damage/ticks read this spell element's slot
        # (neutral -> earth), heals the fire/intelligence slot. On a scalar
        # board both pickers return the legacy scalar, unchanged.
        spell_power = _power_for(power_eff, i, f["element"])
        if f.get("heal_elem") is not None:
            # Routed heals scale on the heal element's slot (best/no-boost
            # sentinels included); reassigning `heal_power` routes the
            # HoT arm ticks below through the same slot.
            heal_power = _heal_routed_power(power_eff[:, i], f["heal_elem"])
        else:
            # Legacy element-routed heal (w52-healshield): no
            # `spell_heal_elem` table -- route by the spell's own
            # element column through the same picker (spell 6871's
            # water heal scales on CHA; INT rows neutral/fire read the
            # legacy fire slot, scalar rows read themselves, both
            # bit-identical).
            heal_power = _heal_routed_power(power_eff[:, i], f["element"])
        # NO_BOOST (w52-fix-pricing): a flagged cast prices its MAIN
        # damage line at power 0 with the regime fixed flat zeroed
        # (client :87072/:87088 + `d` :86720; see NO_BOOST_TABLES).
        # `dmg_power`/`fixed_row` feed only the main scalar/vec lines
        # below -- DOT ticks keep `spell_power`, and the best/MP
        # components keep their own (non-NO_BOOST) effect power.
        dmg_power = spell_power
        fixed_row = fixed_flat_state[:, i] if has_fixed_flat else None
        dmg_power_elems = _power_for_elems(power_eff, i)
        if has_no_boost and f.get("no_boost") is not None:
            _nb = f["no_boost"] > 0.0
            dmg_power = jnp.where(_nb, 0.0, dmg_power)
            dmg_power_elems = jnp.where(_nb[:, None], 0.0, dmg_power_elems)
            if fixed_row is not None:
                fixed_row = jnp.where(_nb, 0.0, fixed_row)
        base_dmg = f["damage"]
        _charge_amt = jnp.zeros((batch,))
        if has_charge:
            # 293 charge (see TRIGGER_TABLES): a live slot referencing THIS
            # spell adds its accumulated basic points to the base before
            # power/resist scaling. Zero while no slot is live or the slot
            # names another spell, so the pricing below is unchanged.
            _charge_live = (((charge_rounds[rows, i] > 0.0)
                             | (charge_rounds[rows, i] < 0.0))
                            & (charge_ref[rows, i] == cast_spell_id)
                            & (cast_spell_id > 0.0)
                            & (charge_mod[rows, i] > 0.0))
            _charge_amt = jnp.where(_charge_live, charge_mod[rows, i], 0.0)
            base_dmg = base_dmg + _charge_amt
        if has_timer_family:
            # 781/782 roll clamp (client :86617 caster's 781 minimizes outgoing
            # damage, :86630 target's 782 maximizes incoming). Maximize wins.
            # Clamp bounds come from spell_dmg_min/max (present on mech_tables
            # rows); heal has no shipped bound table, so it is not clamped.
            dmin = f.get("dmg_min", base_dmg)
            dmax = f.get("dmg_max", base_dmg)
            caster_min = clamp_min_rounds[rows, i] > 0.0
            target_max = clamp_max_rounds[rows, tgt] > 0.0
            base_dmg = jnp.where(caster_min, dmin, base_dmg)
            base_dmg = jnp.where(target_max, dmax, base_dmg)
        # Client damage order (w49-damageorder): staged pricing -- S1
        # floor after power, flat reduction pre-resist, player resist
        # cap 35 (Touch) on the target, S6 final truncation (see `_price_damage`).
        tgt_player = _gather_target(team, tgt) == 0
        flat_vec = None if flat_red is None else _gather_target(flat_red, tgt)
        flat_scalar = (0.0 if flat_red is None else _element_resist(
            flat_red, tgt, f["element"]))
        _epct = _spct = None
        if has_mult:
            # Dealt/received factors snapped at step entry like the
            # power pools (SPEC s1.4): dealt pays pre-resist at S4
            # (:86726, inside `_price_damage`), received post-resist
            # (:87160, applied below) -- see MULT_TABLES.
            _epct, _spct = _mult_factors(dealt_mult, received_mult, dist,
                                         rows, i, tgt)
        scalar_damage = _price_damage(
            base_dmg, dmg_power, resist, flat_scalar, tgt_player,
            mult_pct=_epct, fixed=fixed_row)
        scalar_damage_base = _price_damage(base_dmg, dmg_power,
                                           resist_base, flat_scalar,
                                           tgt_player, mult_pct=_epct,
                                           fixed=fixed_row)
        if f["damage_elem"] is not None:
            # Per-element pricing (see DAMAGE_ELEM_TABLES): each nonzero
            # element prices through the same stages against its own
            # resistance, flat slot and power slot, then the cast pays the
            # sum. A mono-element vector takes exactly the scalar line's
            # arithmetic on its one element. A zero raw vector pays
            # `scalar_damage` instead (per-row fallback).
            # 293 charge enters at base exactly once on this path
            # too: its points join the dominant-element slot before
            # staged pricing; the zero-vector scalar fallback carries
            # them in `base_dmg` instead -- `_vec_or_scalar` picks one.
            _dmg_elem = f["damage_elem"]
            if has_charge:
                _ce = jnp.clip(f["element"].astype(jnp.int32), 0, 4)
                _dmg_elem = _dmg_elem + ((jnp.arange(5)[None, :] == _ce[:, None])
                                         .astype(_dmg_elem.dtype)
                                         * _charge_amt[:, None])
            damage = _vec_or_scalar(
                _elem_total(_dmg_elem, dmg_power_elems,
                            _gather_target(res_eff, tgt), flat_vec, tgt_player,
                            mult_pct=_epct,
                            flat=fixed_row),
                scalar_damage, f["damage_elem"])
            damage_base = _vec_or_scalar(
                _elem_total(_dmg_elem, dmg_power_elems,
                            _gather_target(res, tgt), flat_vec, tgt_player,
                            mult_pct=_epct,
                            flat=fixed_row),
                scalar_damage_base, f["damage_elem"])
        else:
            damage = scalar_damage
            damage_base = scalar_damage_base
        if has_best and f.get("best_damage") is not None:
            # 1200 component at the caster's argmax element (see
            # BEST_ELEM_TABLES): priced apart from the spell's own
            # element vector and added -- a best-element spell pays its
            # component in exactly one element, never summed over slots.
            # Priced through `_price_damage` at the folded best slot
            # (flat/player-cap/dealt-mult staged; fixed None -- the
            # regime flat already paid exactly once on the main damage
            # line above, scalar and vector paths alike) and added BEFORE
            # received-mult/contrat so those factors price the total
            # like the main component. Twin on the base resist row for erosion booking.
            _best_flat = flat_vec if flat_vec is not None else 0.0
            damage = damage + _best_damage(
                f["best_damage"], power_eff[:, i],
                _gather_target(res_eff, tgt), _best_flat, tgt_player,
                mult_pct=_epct)
            damage_base = damage_base + _best_damage(
                f["best_damage"], power_eff[:, i],
                _gather_target(res, tgt), _best_flat, tgt_player,
                mult_pct=_epct)
        if has_mp_based and f.get("mp_damage") is not None:
            # MP-based component (1012-1016, w52-fix-pricing): priced
            # apart at its own effect element through `_price_mp_damage`
            # (R after resist, before trunc -- client :87160-63) and
            # added BEFORE the received/contrat floors below, like the
            # 1200 component. The base-resist twin mirrors it for the
            # (now erosion-unused) `damage_base` bookkeeping path.
            _mp_elem = f["mp_damage_elem"].astype(jnp.int32)
            _mp_flat = (0.0 if flat_red is None else _element_resist(
                flat_red, tgt, _mp_elem))
            _mp_pwr = _power_for(power_eff, i, _mp_elem)
            damage = damage + _price_mp_damage(
                f["mp_damage"], _mp_pwr,
                _element_resist(res_eff, tgt, _mp_elem), _mp_flat,
                tgt_player, _mp_ratio_cast, mult_pct=_epct)
            damage_base = damage_base + _price_mp_damage(
                f["mp_damage"], _mp_pwr,
                _element_resist(res, tgt, _mp_elem), _mp_flat,
                tgt_player, _mp_ratio_cast, mult_pct=_epct)
        if _spct is not None:
            damage = jnp.floor(damage * _spct / 100.0)
            damage_base = jnp.floor(damage_base * _spct / 100.0)
        if _cmult is not None:
            # Contrat x1.05, post-resist (effect 2814; see CONTRAT_*):
            # floored once after the per-element floors, the client's
            # applyMultiplier-then-truncate order.
            damage = jnp.floor(damage * _cmult / 100.0)
            damage_base = jnp.floor(damage_base * _cmult / 100.0)
        heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
        if has_heal_route and f.get("heal_elem") is not None:
            _eff_tgt = (_eff_max(_gather_target(max_hp, tgt),
                                 _gather_target(eroded, tgt))
                        if has_erosion else _gather_target(max_hp, tgt))
            heal = _routed_heal(f["heal"], power_eff[:, i], f["heal_elem"],
                                f["heal_bonus"], f["heal_pct"], _eff_tgt)
        if f.get("heal_dispatch_pct") is not None:
            # Effect 90 (w52-fix-pricing): pct% of the CASTER's current
            # HP (client :86592, floored :86857), through the heal
            # pipeline; unconditional on the flat base, like 1109.
            heal = heal + jnp.floor(f["heal_dispatch_pct"]
                                    * jnp.maximum(hp[rows, i], 0.0) / 100.0)
        if has_heals_flat and not (
                has_heal_route and f.get("heal_elem") is not None
                and f.get("heal_bonus") is not None):
            # SINGLE-PAY (w52-fix-pricing; heal audit (b)#9): when the
            # routed heal already paid `spell_heal_bonus`, this regime
            # `heals` flat is the same ONE client healBonus (:86856)
            # in a second representation and must not pay again. See
            # `_rule_cast`.
            heal = heal + jnp.where(f["heal"] > 0.0,
                                    heals_flat_state[:, i], 0.0)
        # Steal heal-back (82/91-95/1207): 50% of the steal component's
        # post-resist damage, capped at missing HP, paid to the caster. The
        # steal component is priced apart (spell_steal_damage) so it does not
        # double-count as `spell_heal`. Priced on the steal channel's own
        # element (spell_steal_element, the component's dominant element),
        # NOT the spell's damage element: power and resist both pick
        # steal_element. Shield interaction unknown -- env has no shield
        # pool, so this is the full post-resist steal amount; the heal-back
        # is caster-side and is not shield-absorbed.
        steal_comp = f.get("steal_damage", jnp.zeros_like(damage)) if has_timer_family else jnp.zeros_like(damage)
        steal_power = _power_for(power_eff, i, f["steal_element"])
        steal_resist = _element_resist(res_eff, tgt, f["steal_element"])
        steal_flat = (0.0 if flat_red is None else _element_resist(
            flat_red, tgt, f["steal_element"]))
        if f.get("steal_no_boost") is not None:
            # Steal 82 (w52-fix-pricing): the only STEALING id in
            # NO_BOOST -- its heal-back ignores caster stats exactly
            # like its damage line (client :87072 fires in both
            # `_computeDamage` calls, :86817/:86825-27). 91-95/1207
            # keep full power through the same `_price_steal`.
            steal_power = jnp.where(f["steal_no_boost"] > 0.0, 0.0,
                                    steal_power)
        steal_heal = _price_steal(steal_comp, steal_power, steal_resist,
                                  steal_flat, tgt_player)
        if has_self:
            # 1017 inverted: exec caster = parent target, victim = parent caster.
            # Scale by target's power (exec caster), resist by caster's own.
            tgt_power = _gather_target(power_eff, tgt)
            self_player = team[:, i] == 0
            if f["self_damage_elem"] is not None:
                # Canonical amounts [B, 5] (sum == spell_self_damage): price
                # each element through the client stages against the exec
                # caster's own power slot, the caster's own per-element
                # resistance/flat and the player cap on the caster, then
                # sum -- the damage_elem path, power from the target row.
                # Touch erosion base twin mirrors the stages with BASE
                # resist swapped (res[:, i] in place of res_eff[:, i]).
                self_damage = _elem_total(
                    f["self_damage_elem"], _power_row_elems(tgt_power),
                    res_eff[:, i],
                    None if flat_red is None else flat_red[:, i], self_player)
                self_damage_base = _elem_total(
                    f["self_damage_elem"], _power_row_elems(tgt_power),
                    res[:, i],
                    None if flat_red is None else flat_red[:, i], self_player)
            else:
                self_resist = _element_resist(
                    res_eff, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32))
                self_flat = (0.0 if flat_red is None else _element_resist(
                    flat_red, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32)))
                self_resist_base = _element_resist(
                    res, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32))
                tgt_elem0_power = _power_row_pick(
                    tgt_power, jnp.zeros((batch,), dtype=jnp.int32))
                self_damage = _price_damage(f["self_damage"], tgt_elem0_power,
                                            self_resist, self_flat, self_player)
                self_damage_base = _price_damage(
                    f["self_damage"], tgt_elem0_power,
                    self_resist_base, self_flat, self_player)
            # Element-routed like the direct heal (w52-healshield):
            # the inverted self-heal scales on the exec caster's stat
            # for this spell's element column (INT rows unchanged).
            tgt_heal_power = _heal_routed_power(tgt_power, f["element"])
            self_heal = jnp.floor(f["self_heal"] * (100.0 + tgt_heal_power) / 100.0)
            if has_heals_flat:
                self_heal = self_heal + jnp.where(
                    f["self_heal"] > 0.0,
                    _gather_target(heals_flat_state, tgt), 0.0)

        # Failsafe latch (mirror of the sequential actor_done guard): an
        # illegal first repetition ends this actor's casting for the turn;
        # the per-actor loop then advances exactly as it does for a pass.
        # Bit-identical on every path it touches: range/team are fixed
        # before the loop and AP/limits only tighten between repetitions,
        # so a latched repetition was already a no-op.
        cast_blocked = jnp.zeros((batch,), dtype=bool)
        for _ in range(cfg.casts_per_turn):
            tgt_alive = _gather_target(alive, tgt)
            legal = (real & (ap[:, i] >= f["ap"]) & tgt_alive
                     & team_ok & range_ok)
            if has_limits:
                # Recomputed per repetition: a cast counted or cooled down
                # by the previous repetition closes the next one, exactly
                # like the AP check above it (a mask-off direct step cast
                # no-ops here instead of spending AP).
                _s_idx = jnp.minimum(s, tables["spell_ap"].shape[2] - 1)
                legal = legal & _limit_ok(f, cast_turn_counts, cast_target_counts,
                                          cast_fight_counts, cast_cooldowns,
                                          rows, i, _s_idx, tgt)
            if has_timer_family:
                # 1044 immunity: server skips a cast of that spell on the immune
                # actor (FightTemporarySpellImmunityEffect). Clean gate here (no
                # AP spent) rather than AP-spend-then-fizzle; AP-spend unknown.
                immune_match = (immunity_rounds[rows, tgt] > 0.0) & (immunity_spell_id[rows, tgt] == cast_spell_id) & (cast_spell_id >= 0.0)
                legal = legal & ~immune_match
            if has_invis:
                # Invisibility: an enemy-targeted cast on a target
                # invisible to this caster fizzles (mask/step parity
                # with `action_masks`); ally casts are untouched, so an
                # invisible teammate stays buffable/healable.
                _inv_tgt = ((invis_rounds[rows, tgt] != 0.0)
                            & (team[rows, tgt] != team[rows, i]))
                legal = legal & ~(~f["ally"] & _inv_tgt)
            legal = legal & ~cast_blocked
            cast_blocked = cast_blocked | (real & ~legal)
            landed = legal & ~f["ally"]
            if has_splash:
                # Shield-splash dealt capture (pre-branch fighter HP +
                # shield standing): the gain below reads the fall
                # across whichever damage branch (rules/no-rules)
                # this repetition took.
                _splash_hp_pre = hp[rows, tgt]
                _splash_sh_pre = shield[rows, tgt]
            # Nominal damage this repetition (post-resist, pre-shield) for
            # the punishment trigger below: the no-rules branch sets it to
            # its `hit`; the rules branch measures the victim's HP+shield
            # delta across the cast instead (its damage is internal).
            _nominal = jnp.zeros((batch,))
            _hp_pre_tgt = _gather_target(hp, tgt)
            _sh_pre_tgt = (_gather_target(shield, tgt) if has_shield
                           else _hp_pre_tgt)
            if has_rules:
                # The rule path recomputes the damage per repetition: a strip applied by the
                # previous hit, or a window the previous hit opened, must bite on this one.
                out = _rule_cast(hp, max_hp, team, alive, dist, dist_legacy, power_eff[:, i], res_eff,
                                 state["round"], acting, rule_kind, rule_p1, rule_p2,
                                 rule_p3, rule_window, res_strip, strip_rounds,
                                 boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
                                 pool_bodies, pool_cap, i, tgt, f, legal, has_summons,
                                 shield if has_shield else None,
                                 eroded=eroded if has_erosion else None,
                                 erosion_bonus=(erosion_bonus if has_erosion
                                                else None), contrat_mult=_cmult,
                                 flat_red=flat_red,
                                 dealt_mult_pct=_epct,
                                 received_mult_pct=_spct,
                                 caster_heals_flat=(heals_flat_state[:, i]
                                                    if has_heals_flat else None),
                                 caster_fixed_flat=(fixed_flat_state[:, i]
                                                    if has_fixed_flat else None),
                                 res_base=res,
                                 mp_ratio=_mp_ratio_cast)
                hp = out["hp"]
                if has_erosion:
                    eroded = out["eroded"]
                rule_window = out["rule_window"]
                res_strip = out["res_strip"]
                strip_rounds = out["strip_rounds"]
                boss_dmg_taken = out["boss_dmg_taken"]
                elem_mask = out["elem_mask"]
                pool_hp = out["pool_hp"]
                pool_dmg = out["pool_dmg"]
                if has_shield:
                    shield = out["shield"]
                if has_summons:
                    pool_bodies = out["pool_bodies"]
                _nominal = jnp.where(
                    landed,
                    jnp.maximum(_hp_pre_tgt - _gather_target(hp, tgt)
                                + (_sh_pre_tgt - _gather_target(shield, tgt)
                                   if has_shield else 0.0), 0.0),
                    0.0)
            else:
                hit = jnp.where(legal & ~f["ally"],
                                jnp.maximum(damage, 0.0), 0.0)
                _nominal = hit
                mend = jnp.where(legal & f["ally"], heal, 0.0)
                # A single scatter per cast: valid hits can overkill; healing caps
                # below. The next repetition sees the target's updated life.
                pool_absorb = jnp.zeros_like(hit)
                if has_summons:
                    # Owner-only absorb (twin of `_rule_cast`): the swarm stands in front of
                    # its own summoner only, so the hit lands on tgt's bodies before tgt.
                    # `absorb` is 0 wherever there is no pool, and `hit - 0.0` is exact, so a
                    # board with no summon columns plays out unchanged. Pre-hit hp gate:
                    # a pool-bypass death earlier this step soaks nothing further.
                    standing = jnp.where(hp[rows, tgt] > 0.0,
                                         _gather_target(pool_hp, tgt), 0.0)
                    striking = _gather_target(pool_dmg, tgt)
                    absorb = jnp.minimum(hit, standing)
                    pool_absorb = absorb
                    hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
                    pool_hp = at(pool_hp)[rows, tgt].add(-absorb)
                    # Half a swarm hits for half: output travels with surviving bodies instead of
                    # sitting on the board as a free attack after the bodies are gone.
                    pool_dmg = at(pool_dmg)[rows, tgt].set(
                        striking * ((standing - absorb) / jnp.maximum(standing, 1.0)))
                else:
                    hp = at(hp)[rows, tgt].add(mend - hit)
                shield_abs = jnp.zeros_like(hit)
                if has_shield:
                    # What the swarm let through meets the target's own shield
                    # pool before HP; `hit - pool_absorb` is 0 on an ally cast,
                    # so heals never deplete it here.
                    s_stand = _gather_target(shield, tgt)
                    s_abs = jnp.minimum(jnp.maximum(hit - pool_absorb, 0.0), s_stand)
                    shield_abs = s_abs
                    hp = at(hp)[rows, tgt].add(s_abs)
                    shield = at(shield)[rows, tgt].set(s_stand - s_abs)
                if has_erosion:
                    # Per-hit erosion at the client booking point
                    # (w49-fidelity1; script.js:87163): post-resist,
                    # post-pool, PRE-shield nominal `hit - pool_absorb`.
                    # What the swarm absorbed erodes nothing (pool mass
                    # never reaches the fighter here); the shield-
                    # absorbed share erodes in full. The pool's own
                    # ceiling stays the owner's BASE max (known
                    # deviation: pools are not eroded). The mend half
                    # is capped at the lowered ceiling.
                    # w52-fix-pricing: book the loss ACTUALLY booked --
                    # the effective-resist pre-shield nominal `hit`
                    # (summon-pool share excluded as before), NOT the
                    # w49 base-resist repricing. Floor-per-hit lives in
                    # `_erode_at` (SERVERCHECKLIST row 10); the
                    # `damage_base` twin above is now unused here.
                    eroded = _erode_at(eroded, erosion_bonus, rows, tgt,
                                       jnp.maximum(hit - pool_absorb, 0.0))
                    hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
            if has_splash:
                # Shield Splash (2850/2851): `splash_pct` percent of
                # the fighter-bound damage this landed cast inflicted
                # (target HP loss + shield spent across the branch
                # above; pool-absorbed damage never reached the
                # fighter and does not count) granted to the caster's
                # shield pool, uncapped like the shield-arm add.
                # Paid once per landed repetition, before the steal
                # mend can move the caster's HP (the gain reads the
                # target's fall only, so order vs steal is inert).
                _splash_dealt = (jnp.maximum(_splash_hp_pre - hp[rows, tgt], 0.0)
                                 + jnp.maximum(_splash_sh_pre - shield[rows, tgt], 0.0))
                _splash_gain = jnp.where(
                    landed & (f["splash_pct"] > 0.0),
                    jnp.floor(_splash_dealt * f["splash_pct"] / 100.0), 0.0)
                shield = at(shield)[rows, i].add(_splash_gain)
            if has_timer_family:
                # Steal heal-back, paid exactly ONCE per landed hostile cast,
                # here after the rules/no-rules damage branches merge (and
                # outside the summons/shield blocks, which used to pay it
                # 0x plain / 2x with both present). Capped at the caster's
                # missing HP; pool/shield absorb does not reduce it.
                steal_mend = jnp.where(landed, steal_heal, 0.0)
                hp = at(hp)[rows, i].set(
                    jnp.minimum(
                        (jnp.maximum(max_hp[rows, i] - eroded[rows, i], 1.0)
                         if has_erosion else max_hp[rows, i]),
                        hp[rows, i] + steal_mend))
            if has_self:
                # 1017 inverted subtree: hits/heals the caster (actor i).
                # Applied once per legal cast repetition, regardless of
                # rules/no-rules path. Heal capped by global clip (at the
                # effective ceiling on an erosion board).
                self_hit = jnp.where(legal, jnp.maximum(self_damage, 0.0), 0.0)
                self_mend = jnp.where(legal, jnp.maximum(self_heal, 0.0), 0.0)
                hp = at(hp)[:, i].add(self_mend - self_hit)
                if has_erosion:
                    # The inverted hit is damage dealt to the caster:
                    # it bypasses shield above, so `self_hit` is its
                    # pre-shield nominal; the net (mend - hit) is then
                    # capped at the lowered ceiling.
                    eroded = _erode_at(
                        eroded, erosion_bonus, rows, i,
                        jnp.where(legal, jnp.maximum(self_damage, 0.0),
                                  0.0))
                    hp = at(hp)[:, i].set(jnp.minimum(
                        hp[:, i],
                        jnp.maximum(max_hp[rows, i] - eroded[rows, i], 1.0)))
            if has_parry:
                # Triggered parry (see PARRY_TABLES): evaluated on the
                # pre-arm pool, so this cast's own parry arm below
                # cannot fire on itself. Once per cast repetition.
                (ap, mp, ap_mod, mp_mod,
                 mod_rounds) = _parry_on_hit(
                    ap, mp, ap_mod, mp_mod, mod_rounds,
                    parry_ap, parry_mp, parry_rounds, parry_duration,
                    parry_mask,
                    rows, i, tgt, landed, damage, f["element"])
            if has_punishment and has_pools:
                # 788-power accrual (see TRIGGER_TABLES): this repetition's
                # nominal damage on the victim joins the victim's power
                # pool, capped at the armed punishment cap. Runs before
                # the pool arm below, so a cast that both hits and arms
                # punishment never feeds its own hit (erosion precedent).
                # Self-hit (1017) damage is not fed -- residual.
                _p_rounds = power_rounds[rows, tgt]
                _p_active = (landed & (punishment_cap[rows, tgt] > 0.0)
                             & ((_p_rounds > 0.0) | (_p_rounds < 0.0)))
                _new_accum, _p_delta = _trigger_gain(
                    punishment_accum[rows, tgt], punishment_cap[rows, tgt],
                    _nominal, _p_active)
                punishment_accum = at(punishment_accum)[rows, tgt].set(
                    _new_accum)
                power_mod = at(power_mod)[rows, tgt].add(_p_delta)
            if has_dot:
                # A pure start-of-turn damage effect (poison) arms a timer on the
                # target instead of hitting now. A second cast refreshes it rather
                # than stacking. Each tick is the shipped dice expectation scaled
                # once by caster power and target resistance, like the instant hit.
                armed = landed & (f["triggered_start_of_turn"] > 0.0) & (f["duration"] > 0.0)
                dot_rounds = at(dot_rounds)[rows, tgt].set(
                    jnp.where(armed, f["duration"], dot_rounds[rows, tgt]))
                scalar_tick = _price_damage(f["triggered_start_of_turn"],
                                            spell_power, resist, flat_scalar,
                                            tgt_player)
                if has_dot_elem and f["triggered_start_of_turn_elem"] is not None:
                    # Armed per element, priced at cast time (power and
                    # resistance as they stand now), stored as a vector so
                    # each tick pays its own element against the resistance
                    # the cast saw -- exactly the scalar tick's contract,
                    # per element. `dot_damage` keeps the stored sum. A
                    # scalar-only row in an elem-present pack (zero raw
                    # vector) keeps its scalar tick via the per-row
                    # fallback, like the cast-damage path.
                    tick_vec = _elem_priced(f["triggered_start_of_turn_elem"],
                                            _power_for_elems(power_eff, i),
                                            _gather_target(res_eff, tgt),
                                            flat_vec, tgt_player)
                    tick = _vec_or_scalar(jnp.sum(tick_vec, axis=1), scalar_tick,
                                          f["triggered_start_of_turn_elem"])
                    dot_damage_elem = at(dot_damage_elem)[rows, tgt].set(
                        jnp.where(armed[:, None], tick_vec,
                                  dot_damage_elem[rows, tgt]))
                else:
                    tick = scalar_tick
                dot_damage = at(dot_damage)[rows, tgt].set(
                    jnp.where(armed, tick, dot_damage[rows, tgt]))
                if has_timer_family:
                    dot_source = at(dot_source)[rows, tgt].set(
                        jnp.where(armed, cast_spell_id, dot_source[rows, tgt]))
            if has_dot_eot:
                # A pure end-of-turn damage effect (`triggers="TE"`) arms its
                # own timer on the target, overwriting (never stacking) like
                # TB. It pays nothing now -- `spell_damage` is already zeroed
                # for pure-TE rows -- and ticks at the victim's turn end.
                armed_eot = landed & (f["triggered_end_of_turn"] > 0.0) & (f["duration"] > 0.0)
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(
                    jnp.where(armed_eot, f["duration"], dot_eot_rounds[rows, tgt]))
                scalar_tick_eot = _price_damage(f["triggered_end_of_turn"],
                                                spell_power, resist,
                                                flat_scalar, tgt_player)
                if has_dot_eot_elem and f["triggered_end_of_turn_elem"] is not None:
                    tick_vec_eot = _elem_priced(
                        f["triggered_end_of_turn_elem"],
                        _power_for_elems(power_eff, i), _gather_target(res_eff, tgt),
                        flat_vec, tgt_player)
                    tick_eot = _vec_or_scalar(
                        jnp.sum(tick_vec_eot, axis=1), scalar_tick_eot,
                        f["triggered_end_of_turn_elem"])
                    dot_eot_damage_elem = at(dot_eot_damage_elem)[rows, tgt].set(
                        jnp.where(armed_eot[:, None], tick_vec_eot,
                                  dot_eot_damage_elem[rows, tgt]))
                else:
                    tick_eot = scalar_tick_eot
                dot_eot_damage = at(dot_eot_damage)[rows, tgt].set(
                    jnp.where(armed_eot, tick_eot, dot_eot_damage[rows, tgt]))
                if has_timer_family:
                    dot_eot_source = at(dot_eot_source)[rows, tgt].set(
                        jnp.where(armed_eot, cast_spell_id, dot_eot_source[rows, tgt]))
            if has_state:
                # Remove-by-id first, then add: a declared modelling choice,
                # not a shipped universal. The shipped pattern is dominantly
                # remove-first (371/387 both-row levels carry 951 before 950),
                # but ~28 levels are add-before-remove same-id and ~3 are
                # effective inversions under the scalar-slot model (one stored
                # id, so an add-then-remove of the same id would clear the
                # just-added state where remove-then-add keeps it). A 951
                # whose id does not match the stored one is a no-op. An add
                # overwrites whatever sat in the one slot; duration 0 stores
                # nothing; -1 is stored verbatim (no shipped expiry semantics,
                # and the boundary below never decrements it). Like the dot
                # arming above, this fires on a landed (non-ally) cast only.
                rem = (landed & (f["state_remove"] > 0.0)
                       & (state_id[rows, tgt] == f["state_remove"]))
                state_id = at(state_id)[rows, tgt].set(
                    jnp.where(rem, 0.0, state_id[rows, tgt]))
                state_rounds = at(state_rounds)[rows, tgt].set(
                    jnp.where(rem, 0.0, state_rounds[rows, tgt]))
                if has_timer_family:
                    state_source = at(state_source)[rows, tgt].set(
                        jnp.where(rem, 0.0, state_source[rows, tgt]))
                add = (landed & (f["state_add"] > 0.0)
                       & (f["state_duration"] != 0.0))
                state_id = at(state_id)[rows, tgt].set(
                    jnp.where(add, f["state_add"], state_id[rows, tgt]))
                state_rounds = at(state_rounds)[rows, tgt].set(
                    jnp.where(add, f["state_duration"], state_rounds[rows, tgt]))
                if has_timer_family:
                    # Origin tracking for 406 dispel-by-spell, on the add
                    # itself (not gated on a shield table being present).
                    state_source = at(state_source)[rows, tgt].set(
                        jnp.where(add, cast_spell_id, state_source[rows, tgt]))
            if has_shield:
                # Shield points ADD to the recipient's pool on every legal
                # cast (the client's incrementStats adds; no refresh, no
                # cap -- a 5,000-point Barricade stays 5,000). Recipient:
                # the cast target on an ally spell, the caster on a hostile
                # one -- shipped shield masks are overwhelmingly caster-side
                # ('a'/'C'; measured over spells.jsonl shield rows), while
                # the damage half of a mixed cast aims at the enemy, and the
                # env has one target
                # per cast. Pure-shield rows are ally rows (the adapters set
                # `ally`), so their recipient is the chosen ally/self.
                recip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
                gained = legal & (f["shield"] > 0.0)
                shield = at(shield)[rows, recip].add(
                    jnp.where(gained, f["shield"], 0.0))
                if has_shield_expiry:
                    # Expiry timer beside the pool (fidelity1): buff-pool
                    # duration resolution (`spell_buff_duration`, else
                    # `spell_duration`). A resolved 0 records no duration
                    # for this row: the grant pins the timer permanent
                    # (-1), keeping pre-expiry behaviour for such rows.
                    _sdur = (f["buff_duration"] if f["buff_duration"] is not None
                             else f["duration"])
                    _sdur = jnp.where(_sdur == 0.0, f["duration"], _sdur)
                    shield_rounds = at(shield_rounds)[rows, recip].set(
                        jnp.where(gained & (_sdur == 0.0), -1.0,
                                  _pool_rounds_after(shield_rounds[rows, recip],
                                                     gained & (_sdur != 0.0),
                                                     _sdur)))
                    if has_shield_grants:
                        # Per-grant record (w52-healshield): source is
                        # the caster `i` whichever side receives.
                        (shield_grants, shield_grant_rounds,
                         shield_grant_src) = _shield_grant_arm(
                             shield_grants, shield_grant_rounds,
                             shield_grant_src,
                             rows, recip, i, f["shield"], _sdur, gained)
            if has_erosion and has_erosion_tables:
                # Effect 776 arms on the cast TARGET (the fighter whose
                # incoming-erosion rate rises; shipped rows are victim-
                # applied debuffs like Pressure, and a self-buff row
                # simply targets itself through the ally path). It adds
                # percent points and refreshes by max-rounds, buff-pool
                # semantics, after this cast's own hit has already been
                # eroded at the pre-arm rate (the shield-arm precedent).
                _edur = (f["erosion_duration"]
                         if "spell_erosion_duration" in tables
                         else f["duration"])
                _earm = legal & (f["erosion_pct"] > 0.0)
                erosion_bonus = at(erosion_bonus)[rows, tgt].add(
                    jnp.where(_earm, f["erosion_pct"], 0.0))
                erosion_rounds = at(erosion_rounds)[rows, tgt].set(
                    _pool_rounds_after(erosion_rounds[rows, tgt], _earm, _edur))
                erosion_actor_src = at(erosion_actor_src)[rows, tgt].set(
                    jnp.where(_earm, float(i), erosion_actor_src[rows, tgt]))
            if has_eroded:
                # Eroded-HP damage (1092-1096): `eroded_pct`% of the
                # target's erosion_total as it stands AFTER this
                # cast's direct hit (and any 776 arm above -- the arm
                # raises the rate, not the pool, so it cannot move
                # the base), through the row element's resistance,
                # no caster-power scaling (client :87163). Pool then
                # shield absorb exactly like the direct hit; the paid
                # nominal then erodes at the pre-shield booking point
                # like any hit. A pure-1094 row (no direct damage)
                # still pays on the pre-existing pool.
                _epay_res = _cap_player_resist(
                    _element_resist(res_eff, tgt, f["eroded_elem"]),
                    _gather_target(team, tgt) == 0)
                _epay_flat = (0.0 if flat_red is None else _element_resist(
                    flat_red, tgt, f["eroded_elem"]))
                # w49-damageorder staging on the eroded-HP amount (this
                # block postdates the agent base): S1 floor at power 0,
                # flat pre-resist, player cap, S6 trunc -- once, on this
                # distinct damage instance (not again on the direct hit).
                _epay_nom = _dmg_final(
                    _dmg_powered(_gather_target(eroded, tgt)
                                 * f["eroded_pct"] / 100.0, 0.0),
                    _epay_flat, _epay_res)
                _epay = jnp.where(landed & (f["eroded_pct"] > 0.0),
                                  jnp.maximum(_epay_nom, 0.0), 0.0)
                # w52-fix-pricing: the erosion booking below reads the
                # payout actually booked (`_epay` at effective resist),
                # not a base-resist repricing of it (w49 twin removed).
                _epool_abs = jnp.zeros_like(_epay)
                if has_summons:
                    _estand = jnp.where(hp[rows, tgt] > 0.0,
                                        _gather_target(pool_hp, tgt), 0.0)
                    _estrike = _gather_target(pool_dmg, tgt)
                    _epool_abs = jnp.minimum(_epay, _estand)
                    hp = at(hp)[rows, tgt].add(-(_epay - _epool_abs))
                    pool_hp = at(pool_hp)[rows, tgt].add(-_epool_abs)
                    pool_dmg = at(pool_dmg)[rows, tgt].set(
                        _estrike * ((_estand - _epool_abs)
                                    / jnp.maximum(_estand, 1.0)))
                else:
                    hp = at(hp)[rows, tgt].add(-_epay)
                if has_shield:
                    _es_stand = _gather_target(shield, tgt)
                    _es_abs = jnp.minimum(
                        jnp.maximum(_epay - _epool_abs, 0.0), _es_stand)
                    hp = at(hp)[rows, tgt].add(_es_abs)
                    shield = at(shield)[rows, tgt].set(_es_stand - _es_abs)
                eroded = _erode_at(eroded, erosion_bonus, rows, tgt,
                                   jnp.maximum(_epay - _epool_abs, 0.0))
                hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
            if has_parry:
                # Parry pool arm on the cast target (see PARRY_TABLES),
                # after this cast's own hit -- the erosion ordering.
                _pdur = (f["parry_duration"]
                         if "spell_parry_duration" in tables
                         else f["duration"])
                _pdur = jnp.where(_pdur == 0.0, f["duration"], _pdur)
                (parry_ap, parry_mp, parry_rounds, parry_duration,
                 parry_mask, parry_stand_ap, parry_stand_mp,
                 parry_stand_rounds) = _parry_arm(
                    parry_ap, parry_mp, parry_rounds, parry_duration,
                    parry_mask, parry_stand_ap, parry_stand_mp,
                    parry_stand_rounds,
                    rows, tgt, legal, f["parry_ap"], f["parry_mp"],
                    _pdur, f["parry_trigger_mask"])
            if has_invis:
                # Effect 150 arms on the cast TARGET (invisspec §1.5:
                # shipped invisibility spells are overwhelmingly
                # self/ally casts, so `tgt` is the intended carrier; a
                # hostile-imposed 150 makes its victim invisible to
                # everyone, the caster included). Two routes feed the
                # one pool: a carried `spell_invis_duration` column
                # verbatim (-1 permanent, 0 = no arm), else a 150 on
                # the state_add bookkeeping slot -- routed here instead
                # of the slot, which stays write-only -- with
                # `spell_state_duration`, falling back to
                # `spell_duration` when that reads 0. v1 decisions:
                # casting never reveals (U-I1/U-I7) and the recorded
                # level is always 1 INVISIBLE (U-I2: DETECTED is never
                # emitted; gates read rounds != 0 either way).
                if f["invis_duration"] is not None:
                    _idur = f["invis_duration"]
                    _iarm = legal & (_idur != 0.0)
                else:
                    _idur = jnp.where(f["state_duration"] != 0.0,
                                       f["state_duration"], f["duration"])
                    _iarm = legal & (f["state_add"] == 150.0) & (_idur != 0.0)
                invis_rounds = at(invis_rounds)[rows, tgt].set(
                    _pool_rounds_after(invis_rounds[rows, tgt], _iarm, _idur))
                invis_level = at(invis_level)[rows, tgt].set(
                    jnp.where(_iarm, 1.0, invis_level[rows, tgt]))
            if has_pools:
                # Buff/range pools arm beside shield on the shield recipient
                # (ally -> target, hostile -> caster): ADD + max-rounds, -1
                # permanent. Caster range delta is the pinned exception:
                # positive to the caster, negative to the target. Per-spell
                # 281/294 overwrites its one slot on the shield recipient;
                # steal 320 moves range victim -> caster; the 282/2995 lock
                # sets ref/val on the caster, last-wins, no rounds in v1.
                recip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
                _bdur = (f["buff_duration"] if f["buff_duration"] is not None
                         else f["duration"])
                _bdur = jnp.where(_bdur == 0.0, f["duration"], _bdur)
                if f["buff_resist"] is not None:
                    _rarm = legal & jnp.any(f["buff_resist"] > 0.0, axis=1)
                    resist_mod = at(resist_mod)[rows, recip].add(
                        jnp.where(_rarm[:, None], f["buff_resist"], 0.0))
                    resist_rounds = at(resist_rounds)[rows, recip].set(
                        _pool_rounds_after(resist_rounds[rows, recip], _rarm, _bdur))
                    resist_source = at(resist_source)[rows, recip].set(
                        jnp.where(_rarm, cast_spell_id, resist_source[rows, recip]))
                    resist_actor_src = at(resist_actor_src)[rows, recip].set(
                        jnp.where(_rarm, float(i), resist_actor_src[rows, recip]))
                _parm = legal & (f["buff_power"] > 0.0)
                power_mod = at(power_mod)[rows, recip].add(
                    jnp.where(_parm, f["buff_power"], 0.0))
                power_rounds = at(power_rounds)[rows, recip].set(
                    _pool_rounds_after(power_rounds[rows, recip], _parm, _bdur))
                power_source = at(power_source)[rows, recip].set(
                    jnp.where(_parm, cast_spell_id, power_source[rows, recip]))
                if has_punishment:
                    # 788-power arm (see TRIGGER_TABLES): cap + fresh
                    # accumulator on the recipient, rounds refreshed on
                    # the power pool it rides. The flat 138 above already
                    # armed for this same cast when the spell carries it.
                    _pdur = (f["punishment_duration"]
                             if f["punishment_duration"] is not None else _bdur)
                    _pdur = jnp.where(_pdur == 0.0, _bdur, _pdur)
                    _pan = legal & (f["punishment_cap"] > 0.0)
                    punishment_cap = at(punishment_cap)[rows, recip].set(
                        jnp.where(_pan, f["punishment_cap"],
                                  punishment_cap[rows, recip]))
                    punishment_accum = at(punishment_accum)[rows, recip].set(
                        jnp.where(_pan, 0.0, punishment_accum[rows, recip]))
                    power_rounds = at(power_rounds)[rows, recip].set(
                        _pool_rounds_after(power_rounds[rows, recip], _pan,
                                           _pdur))
                    power_source = at(power_source)[rows, recip].set(
                        jnp.where(_pan, cast_spell_id,
                                  power_source[rows, recip]))
                    power_actor_src = at(power_actor_src)[rows, recip].set(
                        jnp.where(_pan, float(i), power_actor_src[rows, recip]))
                power_actor_src = at(power_actor_src)[rows, recip].set(
                    jnp.where(_parm, float(i), power_actor_src[rows, recip]))
                _rup = legal & (f["range_delta"] > 0.0)
                range_mod = at(range_mod)[rows, i].add(
                    jnp.where(_rup, f["range_delta"], 0.0))
                range_rounds = at(range_rounds)[rows, i].set(
                    _pool_rounds_after(range_rounds[rows, i], _rup, _bdur))
                range_source = at(range_source)[rows, i].set(
                    jnp.where(_rup, cast_spell_id, range_source[rows, i]))
                range_actor_src = at(range_actor_src)[rows, i].set(
                    jnp.where(_rup, float(i), range_actor_src[rows, i]))
                _rdn = legal & (f["range_delta"] < 0.0)
                range_mod = at(range_mod)[rows, tgt].add(
                    jnp.where(_rdn, f["range_delta"], 0.0))
                range_rounds = at(range_rounds)[rows, tgt].set(
                    _pool_rounds_after(range_rounds[rows, tgt], _rdn, _bdur))
                range_source = at(range_source)[rows, tgt].set(
                    jnp.where(_rdn, cast_spell_id, range_source[rows, tgt]))
                range_actor_src = at(range_actor_src)[rows, tgt].set(
                    jnp.where(_rdn, float(i), range_actor_src[rows, tgt]))
                _sarm = legal & (f["range_spell"] != 0.0)
                range_spell_mod = at(range_spell_mod)[rows, recip].set(
                    jnp.where(_sarm, f["range_spell_delta"], range_spell_mod[rows, recip]))
                range_spell_ref = at(range_spell_ref)[rows, recip].set(
                    jnp.where(_sarm, f["range_spell"], range_spell_ref[rows, recip]))
                range_spell_rounds = at(range_spell_rounds)[rows, recip].set(
                    _pool_rounds_after(range_spell_rounds[rows, recip], _sarm, _bdur))
                range_spell_source = at(range_spell_source)[rows, recip].set(
                    jnp.where(_sarm, cast_spell_id, range_spell_source[rows, recip]))
                range_spell_actor_src = at(range_spell_actor_src)[rows, recip].set(
                    jnp.where(_sarm, float(i), range_spell_actor_src[rows, recip]))
                _tarm = landed & (f["range_steal"] > 0.0)
                range_mod = at(range_mod)[rows, tgt].add(
                    jnp.where(_tarm, -f["range_steal"], 0.0))
                range_mod = at(range_mod)[rows, i].add(
                    jnp.where(_tarm, f["range_steal"], 0.0))
                range_rounds = at(range_rounds)[rows, tgt].set(
                    _pool_rounds_after(range_rounds[rows, tgt], _tarm, _bdur))
                range_rounds = at(range_rounds)[rows, i].set(
                    _pool_rounds_after(range_rounds[rows, i], _tarm, _bdur))
                range_source = at(range_source)[rows, tgt].set(
                    jnp.where(_tarm, cast_spell_id, range_source[rows, tgt]))
                range_actor_src = at(range_actor_src)[rows, tgt].set(
                    jnp.where(_tarm, float(i), range_actor_src[rows, tgt]))
                range_source = at(range_source)[rows, i].set(
                    jnp.where(_tarm, cast_spell_id, range_source[rows, i]))
                range_actor_src = at(range_actor_src)[rows, i].set(
                    jnp.where(_tarm, float(i), range_actor_src[rows, i]))
                _larm = legal & (f["range_lock"] != 0.0)
                range_lock_ref = at(range_lock_ref)[rows, i].set(
                    jnp.where(_larm, f["range_lock_spell"], range_lock_ref[rows, i]))
                range_lock_val = at(range_lock_val)[rows, i].set(
                    jnp.where(_larm, f["range_lock"], range_lock_val[rows, i]))
            if has_mult:
                # Multiplier pools arm beside the buff pools, after this
                # cast's own hit (the damage above read the entry
                # snapshot): dealt grants land like the buff pools --
                # positive on the shield recipient (ally -> target,
                # hostile -> caster), negative on the cast target (the
                # range-delta sign split: a Bribery-style dealt cut is a
                # victim-side debuff); received grants arm the cast
                # target like 776 (victim-side stat). Durations ride
                # `spell_mult_*_duration`, falling back to the row's
                # `spell_duration` (0 included, the buff-duration chain).
                # The RECEIVED arm is suppressed on a 8731 cast: that
                # spell's shipped 2814 row is the CONTRAT_*-owned instance
                # (see MULT_TABLES) and must not double-pay x1.05.
                _mrecip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
                _mdur_d = (f["mult_dealt_duration"]
                           if f["mult_dealt_duration"] is not None
                           else f["duration"])
                _mdur_d = jnp.where(_mdur_d == 0.0, f["duration"], _mdur_d)
                _mdur_r = (f["mult_received_duration"]
                           if f["mult_received_duration"] is not None
                           else f["duration"])
                _mdur_r = jnp.where(_mdur_r == 0.0, f["duration"], _mdur_r)
                if f["mult_dealt"] is not None:
                    _dpos = legal & jnp.any(f["mult_dealt"] > 0.0, axis=1)
                    dealt_mult = at(dealt_mult)[rows, _mrecip].add(
                        jnp.where(_dpos[:, None],
                                  jnp.maximum(f["mult_dealt"], 0.0), 0.0))
                    dealt_mult_rounds = at(dealt_mult_rounds)[rows, _mrecip].set(
                        _pool_rounds_after(dealt_mult_rounds[rows, _mrecip],
                                           _dpos, _mdur_d))
                    _dneg = legal & jnp.any(f["mult_dealt"] < 0.0, axis=1)
                    dealt_mult = at(dealt_mult)[rows, tgt].add(
                        jnp.where(_dneg[:, None],
                                  jnp.minimum(f["mult_dealt"], 0.0), 0.0))
                    dealt_mult_rounds = at(dealt_mult_rounds)[rows, tgt].set(
                        _pool_rounds_after(dealt_mult_rounds[rows, tgt],
                                           _dneg, _mdur_d))
                if f["mult_received"] is not None:
                    _rarm_m = (legal
                               & jnp.any(f["mult_received"] != 0.0, axis=1)
                               & (cast_spell_id != CONTRAT_SPELL_ID))
                    received_mult = at(received_mult)[rows, tgt].add(
                        jnp.where(_rarm_m[:, None], f["mult_received"], 0.0))
                    received_mult_rounds = at(received_mult_rounds)[rows, tgt].set(
                        _pool_rounds_after(received_mult_rounds[rows, tgt],
                                           _rarm_m, _mdur_r))
            if has_charge:
                # 293 charge arm (see TRIGGER_TABLES): a legal carrier cast
                # stacks its points on the caster's one slot -- same-ref
                # adds, a different ref replaces (range-spell precedent).
                # Cast-armed like the pools beside it: the shipped carriers
                # are damaging hits (Prime of Life), so legal == landed
                # there; the boost bites from the next pricing of the
                # referenced spell.
                _charm = (legal & (f["charge_spell"] > 0.0)
                          & (f["charge_basic"] != 0.0))
                _same_ref = charge_ref[rows, i] == f["charge_spell"]
                _charge_new = jnp.where(
                    _same_ref, charge_mod[rows, i] + f["charge_basic"],
                    f["charge_basic"])
                charge_mod = at(charge_mod)[rows, i].set(
                    jnp.where(_charm, _charge_new, charge_mod[rows, i]))
                charge_ref = at(charge_ref)[rows, i].set(
                    jnp.where(_charm, f["charge_spell"], charge_ref[rows, i]))
                charge_rounds = at(charge_rounds)[rows, i].set(
                    _pool_rounds_after(charge_rounds[rows, i], _charm,
                                       f["charge_duration"]))


            if has_timer_family:
                # HoT (108/143 TB, 81 TE): arm timer on target, tick at holder
                # boundary (holder-start mirror of TB/TE dots; self-cast same).
                hot_tick = jnp.floor(f.get("triggered_start_of_turn_heal", jnp.zeros_like(heal))
                                     * (100.0 + heal_power) / 100.0)
                hot_armed = landed & (f.get("triggered_start_of_turn_heal", jnp.zeros_like(heal)) > 0.0) & (f["duration"] != 0.0)
                hot_rounds = at(hot_rounds)[rows, tgt].set(jnp.where(hot_armed, f["duration"], hot_rounds[rows, tgt]))
                hot_heal = at(hot_heal)[rows, tgt].set(jnp.where(hot_armed, hot_tick, hot_heal[rows, tgt]))
                hot_source = at(hot_source)[rows, tgt].set(jnp.where(hot_armed, cast_spell_id, hot_source[rows, tgt]))
                hot_tick_eot = jnp.floor(f.get("triggered_end_of_turn_heal", jnp.zeros_like(heal))
                                         * (100.0 + heal_power) / 100.0)
                hot_armed_eot = landed & (f.get("triggered_end_of_turn_heal", jnp.zeros_like(heal)) > 0.0) & (f["duration"] != 0.0)
                hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(jnp.where(hot_armed_eot, f["duration"], hot_eot_rounds[rows, tgt]))
                hot_eot_heal = at(hot_eot_heal)[rows, tgt].set(jnp.where(hot_armed_eot, hot_tick_eot, hot_eot_heal[rows, tgt]))
                hot_eot_source = at(hot_eot_source)[rows, tgt].set(jnp.where(hot_armed_eot, cast_spell_id, hot_eot_source[rows, tgt]))

                # 781/782 roll clamp buffs on the TARGET (781 unlucky on caster
                # side handled at read; 782 maximize on target). Both armed as
                # timed rounds on target; maximize wins at read time.
                clamp_min = landed & (f.get("roll_clamp", jnp.zeros_like(heal)) < 0.0)
                clamp_max = landed & (f.get("roll_clamp", jnp.zeros_like(heal)) > 0.0)
                clamp_dur = jnp.maximum(f.get("roll_clamp_duration", jnp.zeros_like(heal)), 1.0)
                clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(jnp.where(clamp_min, clamp_dur, clamp_min_rounds[rows, tgt]))
                clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(jnp.where(clamp_max, clamp_dur, clamp_max_rounds[rows, tgt]))

                # 1044 immunity: one spell id immune on target for duration.
                imm = landed & (f.get("immunity_spell", jnp.zeros_like(heal)) > 0.0)
                immunity_spell_id = at(immunity_spell_id)[rows, tgt].set(jnp.where(imm, f.get("immunity_spell", jnp.zeros_like(heal)), immunity_spell_id[rows, tgt]))
                immunity_rounds = at(immunity_rounds)[rows, tgt].set(jnp.where(imm, jnp.maximum(f.get("immunity_duration", jnp.zeros_like(heal)), 1.0), immunity_rounds[rows, tgt]))

                # 1075 duration cut on TARGET dispellable timers: delta signed.
                cut = jnp.where(landed, f.get("duration_cut", jnp.zeros_like(heal)), 0.0)
                def _cut(rnds):
                    # duration >=63 no-op (client guard); -1 permanent untouched
                    movable = (rnds > 0.0) & (rnds < 63.0)
                    nr = jnp.where(movable, jnp.maximum(0.0, rnds + cut), rnds)
                    return nr
                dot_rounds = at(dot_rounds)[rows, tgt].set(_cut(dot_rounds[rows, tgt]))
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(_cut(dot_eot_rounds[rows, tgt]))
                hot_rounds = at(hot_rounds)[rows, tgt].set(_cut(hot_rounds[rows, tgt]))
                hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(_cut(hot_eot_rounds[rows, tgt]))
                mod_rounds = at(mod_rounds)[rows, tgt].set(_cut(mod_rounds[rows, tgt]))
                clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(_cut(clamp_min_rounds[rows, tgt]))
                clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(_cut(clamp_max_rounds[rows, tgt]))
                immunity_rounds = at(immunity_rounds)[rows, tgt].set(_cut(immunity_rounds[rows, tgt]))
                state_rounds = at(state_rounds)[rows, tgt].set(_cut(state_rounds[rows, tgt]))
                if has_pools:
                    # 1075 cut reaches the buff/range pools too: a rounds value
                    # cut to 0 expires its pool (and source) at the same site.
                    _nr = _cut(resist_rounds[rows, tgt])
                    resist_rounds = at(resist_rounds)[rows, tgt].set(_nr)
                    resist_mod = at(resist_mod)[rows, tgt].set(
                        jnp.where((_nr == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                    resist_source = at(resist_source)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, resist_source[rows, tgt]))
                    resist_actor_src = at(resist_actor_src)[rows, tgt].set(
                        jnp.where(_nr == 0.0, -1.0, resist_actor_src[rows, tgt]))
                    _nr = _cut(power_rounds[rows, tgt])
                    power_rounds = at(power_rounds)[rows, tgt].set(_nr)
                    power_mod = at(power_mod)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, power_mod[rows, tgt]))
                    power_source = at(power_source)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, power_source[rows, tgt]))
                    if has_punishment:
                        punishment_accum = at(punishment_accum)[rows, tgt].set(
                            jnp.where(_nr == 0.0, 0.0, punishment_accum[rows, tgt]))
                        punishment_cap = at(punishment_cap)[rows, tgt].set(
                            jnp.where(_nr == 0.0, 0.0, punishment_cap[rows, tgt]))
                    power_actor_src = at(power_actor_src)[rows, tgt].set(
                        jnp.where(_nr == 0.0, -1.0, power_actor_src[rows, tgt]))
                    _nr = _cut(range_rounds[rows, tgt])
                    range_rounds = at(range_rounds)[rows, tgt].set(_nr)
                    range_mod = at(range_mod)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, range_mod[rows, tgt]))
                    range_source = at(range_source)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, range_source[rows, tgt]))
                    range_actor_src = at(range_actor_src)[rows, tgt].set(
                        jnp.where(_nr == 0.0, -1.0, range_actor_src[rows, tgt]))
                    _nr = _cut(range_spell_rounds[rows, tgt])
                    range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_nr)
                    range_spell_mod = at(range_spell_mod)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, range_spell_mod[rows, tgt]))
                    range_spell_ref = at(range_spell_ref)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, range_spell_ref[rows, tgt]))
                    range_spell_source = at(range_spell_source)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, range_spell_source[rows, tgt]))
                    range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(
                        jnp.where(_nr == 0.0, -1.0, range_spell_actor_src[rows, tgt]))

                # 406 dispel by origin spell id (STRONG, dispellable buffs only).
                dispel_sid = jnp.where(landed, f.get("dispel_spell", jnp.zeros_like(heal)), 0.0)
                def _dispel_by_sid(rnds, src):
                    match = (dispel_sid > 0.0) & (src == dispel_sid)
                    return jnp.where(match, 0.0, rnds), jnp.where(match, 0.0, src)
                dot_rounds_v, dot_source_v = _dispel_by_sid(dot_rounds[rows, tgt], dot_source[rows, tgt])
                dot_rounds = at(dot_rounds)[rows, tgt].set(dot_rounds_v); dot_source = at(dot_source)[rows, tgt].set(dot_source_v)
                dot_eot_rounds_v, dot_eot_source_v = _dispel_by_sid(dot_eot_rounds[rows, tgt], dot_eot_source[rows, tgt])
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(dot_eot_rounds_v); dot_eot_source = at(dot_eot_source)[rows, tgt].set(dot_eot_source_v)
                hot_rounds_v, hot_source_v = _dispel_by_sid(hot_rounds[rows, tgt], hot_source[rows, tgt])
                hot_rounds = at(hot_rounds)[rows, tgt].set(hot_rounds_v); hot_source = at(hot_source)[rows, tgt].set(hot_source_v)
                hot_eot_rounds_v, hot_eot_source_v = _dispel_by_sid(hot_eot_rounds[rows, tgt], hot_eot_source[rows, tgt])
                hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(hot_eot_rounds_v); hot_eot_source = at(hot_eot_source)[rows, tgt].set(hot_eot_source_v)
                st_match = (dispel_sid > 0.0) & (state_source[rows, tgt] == dispel_sid)
                state_rounds = at(state_rounds)[rows, tgt].set(jnp.where(st_match, 0.0, state_rounds[rows, tgt]))
                state_id = at(state_id)[rows, tgt].set(jnp.where(st_match, 0.0, state_id[rows, tgt]))
                state_source = at(state_source)[rows, tgt].set(jnp.where(st_match, 0.0, state_source[rows, tgt]))
                if has_pools:
                    # 406 by origin spell id reaches the buff/range pools; a
                    # matched rounds value expires its pool at the same site.
                    _rv, _sv = _dispel_by_sid(resist_rounds[rows, tgt], resist_source[rows, tgt])
                    resist_rounds = at(resist_rounds)[rows, tgt].set(_rv); resist_source = at(resist_source)[rows, tgt].set(_sv)
                    resist_actor_src = at(resist_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, resist_actor_src[rows, tgt]))
                    resist_mod = at(resist_mod)[rows, tgt].set(jnp.where((_rv == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                    _rv, _sv = _dispel_by_sid(power_rounds[rows, tgt], power_source[rows, tgt])
                    power_rounds = at(power_rounds)[rows, tgt].set(_rv); power_source = at(power_source)[rows, tgt].set(_sv)
                    power_actor_src = at(power_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, power_actor_src[rows, tgt]))
                    power_mod = at(power_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, power_mod[rows, tgt]))
                    if has_punishment:
                        punishment_accum = at(punishment_accum)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, punishment_accum[rows, tgt]))
                        punishment_cap = at(punishment_cap)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, punishment_cap[rows, tgt]))
                    _rv, _sv = _dispel_by_sid(range_rounds[rows, tgt], range_source[rows, tgt])
                    range_rounds = at(range_rounds)[rows, tgt].set(_rv); range_source = at(range_source)[rows, tgt].set(_sv)
                    range_actor_src = at(range_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, range_actor_src[rows, tgt]))
                    range_mod = at(range_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_mod[rows, tgt]))
                    _rv, _sv = _dispel_by_sid(range_spell_rounds[rows, tgt], range_spell_source[rows, tgt])
                    range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_rv); range_spell_source = at(range_spell_source)[rows, tgt].set(_sv)
                    range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, range_spell_actor_src[rows, tgt]))
                    range_spell_mod = at(range_spell_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_spell_mod[rows, tgt]))
                    range_spell_ref = at(range_spell_ref)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_spell_ref[rows, tgt]))

                # 132 broad dispel (dispellable only; all our timers treated as dispellable, residual documented).
                dispel_all = landed & (f.get("dispel_all", jnp.zeros_like(heal)) > 0.0)
                def _dall(rnds):
                    return jnp.where(dispel_all & (rnds > 0.0) & (rnds < 63.0), 0.0, rnds)
                dot_rounds = at(dot_rounds)[rows, tgt].set(_dall(dot_rounds[rows, tgt]))
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(_dall(dot_eot_rounds[rows, tgt]))
                hot_rounds = at(hot_rounds)[rows, tgt].set(_dall(hot_rounds[rows, tgt]))
                hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(_dall(hot_eot_rounds[rows, tgt]))
                mod_rounds = at(mod_rounds)[rows, tgt].set(_dall(mod_rounds[rows, tgt]))
                clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(_dall(clamp_min_rounds[rows, tgt]))
                clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(_dall(clamp_max_rounds[rows, tgt]))
                immunity_rounds = at(immunity_rounds)[rows, tgt].set(_dall(immunity_rounds[rows, tgt]))
                state_rounds = at(state_rounds)[rows, tgt].set(jnp.where(dispel_all & (state_rounds[rows, tgt] > 0.0) & (state_rounds[rows, tgt] < 63.0), 0.0, state_rounds[rows, tgt]))
                state_id = at(state_id)[rows, tgt].set(jnp.where(dispel_all & (state_rounds[rows, tgt] <= 0.0), 0.0, state_id[rows, tgt]))
                if has_pools:
                    # 132 broad dispel reaches the pools on the same terms as
                    # the timers above (permanent -1 rounds never dall).
                    _nr = _dall(resist_rounds[rows, tgt])
                    resist_rounds = at(resist_rounds)[rows, tgt].set(_nr)
                    resist_mod = at(resist_mod)[rows, tgt].set(jnp.where((_nr == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                    resist_source = at(resist_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, resist_source[rows, tgt]))
                    resist_actor_src = at(resist_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, resist_actor_src[rows, tgt]))
                    _nr = _dall(power_rounds[rows, tgt])
                    power_rounds = at(power_rounds)[rows, tgt].set(_nr)
                    power_mod = at(power_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, power_mod[rows, tgt]))
                    power_source = at(power_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, power_source[rows, tgt]))
                    if has_punishment:
                        punishment_accum = at(punishment_accum)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, punishment_accum[rows, tgt]))
                        punishment_cap = at(punishment_cap)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, punishment_cap[rows, tgt]))
                    power_actor_src = at(power_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, power_actor_src[rows, tgt]))
                    _nr = _dall(range_rounds[rows, tgt])
                    range_rounds = at(range_rounds)[rows, tgt].set(_nr)
                    range_mod = at(range_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_mod[rows, tgt]))
                    range_source = at(range_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_source[rows, tgt]))
                    range_actor_src = at(range_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, range_actor_src[rows, tgt]))
                    _nr = _dall(range_spell_rounds[rows, tgt])
                    range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_nr)
                    range_spell_mod = at(range_spell_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_mod[rows, tgt]))
                    range_spell_ref = at(range_spell_ref)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_ref[rows, tgt]))
                    range_spell_source = at(range_spell_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_source[rows, tgt]))
                    range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, range_spell_actor_src[rows, tgt]))

                # 1035/1036/1045 cooldown mods by spell id (diceNum), amount in value.
                mod_sid = f.get("cooldown_mod_spell", jnp.zeros_like(heal))
                mod_amt = f.get("cooldown_mod", jnp.zeros_like(heal))
                mod_set = f.get("cooldown_set", jnp.full_like(heal, -1.0))
                do_mod = landed & (mod_sid > 0.0) & ((mod_amt != 0.0) | (mod_set >= 0.0))
                # map spell id to slot index by scanning this actor's spell_ids table
                if "spell_ids" in tables:
                    sid_table = tables["spell_ids"][rows, i, :]  # [B,S]
                    slot_match = (sid_table == mod_sid[:, None]) & do_mod[:, None]
                    cur_cd = cast_cooldowns[rows, i, :]
                    new_cd = jnp.where(mod_set[:, None] >= 0.0, mod_set[:, None], cur_cd + mod_amt[:, None])
                    new_cd = jnp.maximum(0.0, new_cd)
                    cast_cooldowns = at(cast_cooldowns)[rows, i, :].set(
                        jnp.where(slot_match, new_cd, cur_cd))
            if has_summons:
                # The bodies arrive on every legal repetition of the cast, which is what the AP
                # economy already does for damage: a summoner that can afford the spell four times
                # this turn summons four times. Per-owner (w49-summonowner): scatter to the
                # CASTER slot i, capped by the caster's own base max (`pool_cap`); `own_team`
                # survives only for the summon-window trigger below.
                called = legal & (f["bodies"] > 0)
                own = team[:, i]
                pool_hp = jnp.minimum(
                    at(pool_hp)[rows, i].add(
                        jnp.where(called, f["bodies"] * f["summon_hp"], 0.0)),
                    pool_cap)
                pool_dmg = jnp.minimum(
                    at(pool_dmg)[rows, i].add(
                        jnp.where(called, f["bodies"] * f["summon_damage"], 0.0)),
                    pool_cap)
                if has_rules:
                    pool_bodies = at(pool_bodies)[rows, i].add(
                        jnp.where(called, f["bodies"], 0.0))
                    # A summon landing on the opposing team opens a summon_bodies window.
                    trig = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_SUMMON)
                            & (team != own[:, None]) & alive)
                    rule_window = jnp.where(trig, jnp.maximum(rule_window, rule_p2),
                                            rule_window)
            if "spell_kill" in tables:
                # "Tue la cible": the target dies whatever the health bar says. 46 boss species
                # carry it, and no amount of HP arithmetic on a damage column expresses it.
                # Mask-gated since w49-killgate (`_kill_fires`): an F-token
                # summon-replace kill fires only on its designated creature,
                # an A-token kill on any opposing actor, and neither fires
                # through a boss-rule invuln window.
                hp_after = _gather_target(hp, tgt)
                hp = at(hp)[rows, tgt].set(
                    jnp.where(_kill_fires(landed, f, tgt, kill_species,
                                          has_killgate,
                                          rule_kind if has_rules else None,
                                          rule_window if has_rules else None),
                              0.0, hp_after))
            if "spell_push" in tables:
                # Pushback and attraction move the target, which is what makes a spell's range
                # window and the walk that reaches it one coupled problem instead of two.
                if grid is not None:
                    _old_tgt_cell = cell[rows, tgt]
                    (cell, collided, _coll_force, _ch_slots, _ch_filled,
                     _ch_forces) = _grid_slide(grid, cell, i, tgt, f["push"],
                                               landed, alive, chain=has_level,
                                               zones=zones if has_zone else None,
                                               team=team, invis_rounds=invis_rounds)
                    _slid = (grid["row_valid"] & landed
                             & (cell[rows, tgt] != _old_tgt_cell))
                    prev_cell = at(prev_cell)[rows, tgt].set(
                        jnp.where(_slid, _old_tgt_cell, prev_cell[rows, tgt]))
                    _pre_sync = cell
                    cell = _grid_sync_carried(cell, carried_by)
                    dist = _grid_recompute_dist(grid, cell, dist, cfg)
                    if has_zone:
                        # Entry marks on the slide stop cell, paid
                        # BEFORE collision damage (pinned order):
                        # the slide stops at the first mark cell
                        # in-path (force consumed, no collision);
                        # clean landings keep legacy collision.
                        # The victim's final cell only fires --
                        # cells passed before the stop cell pass
                        # through untrapped.
                        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                        _sh_pre_e = shield if has_shield else None
                        hp, _zone_shield, zones = _zone_trap_fire(
                            hp, shield if has_shield else None, zones,
                            tgt, cell[rows, tgt], _slid, team,
                            power_eff, res_eff, grid=grid,
                            allow_bombs=True,
                            contrat_source=contrat_source if has_contrat else None,
                            contrat_rounds=contrat_rounds if has_contrat else None)
                        if has_erosion:
                            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                            if has_shield:
                                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                        if has_shield:
                            shield = _zone_shield
                        # G9: carried riders of the victim (or other
                        # carried slots the sync moved) fire the trap
                        # on the RIDER, still before collision damage.
                        _rider_land = ((cell != _pre_sync)
                                       & grid["row_valid"][:, None]
                                       & (carried_by >= 0)
                                       & (jnp.arange(cell.shape[1])[None, :]
                                          != tgt[:, None]))
                        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                        _sh_pre_e = shield if has_shield else None
                        hp, _zone_shield, zones = _zone_trap_landings(
                            hp, shield if has_shield else None, zones, cell,
                            _rider_land, team, power_eff, res_eff,
                            grid=grid,
                            contrat_source=contrat_source if has_contrat else None,
                            contrat_rounds=contrat_rounds if has_contrat else None)
                        if has_erosion:
                            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                            if has_shield:
                                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                        if has_shield:
                            shield = _zone_shield
                    if has_aura:
                        # Aura landing sweep (slide landing, before
                        # collision like the trap above): a victim
                        # slid into an aura pays its ring payload.
                        # Candidates are the slid victim + sync riders.
                        _aura_cand = grid["row_valid"][:, None] & (hp > 0.0)
                        _moved = jnp.zeros_like(_aura_cand)
                        _moved = at(_moved)[rows, tgt].set(_slid)
                        _moved = _moved | ((cell != _pre_sync)
                                           & grid["row_valid"][:, None]
                                           & (carried_by >= 0))
                        hp, _aura_shield, aura, _aer = _aura_fire(
                            hp, shield if has_shield else None, aura, grid,
                            cell, team, _aura_cand & _moved,
                            power_eff, res_eff,
                            _eff_max(max_hp, eroded) if has_erosion
                            else max_hp, tables,
                            eroded=eroded if has_erosion else None,
                            erosion_bonus=(erosion_bonus if has_erosion
                                           else None),
                            contrat_source=(contrat_source if has_contrat
                                            else None),
                            contrat_rounds=(contrat_rounds if has_contrat
                                            else None),
                            heals_flat=(heals_flat_state if has_heals_flat else None),
                            res_base=res)
                        if has_erosion:
                            eroded = _aer
                        if has_shield:
                            shield = _aura_shield
                    _hp_pre_e = hp  # collision erosion: HP loss + shield spent (pre-shield nominal)
                    _sh_pre_e = shield if has_shield else None
                    if has_level:
                        # Client formula (fidelity1): bypasses resist and
                        # shield; chain victims pay halved per index.
                        _lvl_c = level_arr[:, i]
                        _bon_c = push_bonus_arr[:, i]
                        hp = at(hp)[rows, tgt].add(-_collision_pay(
                            _lvl_c, _bon_c, push_reduction_arr[rows, tgt],
                            _coll_force, 0))
                        for _ck in range(_ch_slots.shape[1]):
                            _cslot = _ch_slots[:, _ck]
                            _cpay = _collision_pay(
                                _lvl_c, _bon_c,
                                push_reduction_arr[rows, _cslot],
                                _ch_forces[:, _ck], _ck + 1)
                            hp = at(hp)[rows, _cslot].add(-jnp.where(
                                _ch_filled[:, _ck], _cpay, 0.0))
                        _coll_shield = shield if has_shield else None
                    else:
                        hp, _coll_shield, _coll_base = _apply_grid_collision(
                            hp, shield if has_shield else None, res_eff, rows, tgt, collided,
                            team=team, res_base=res)
                    if has_erosion:
                        # Touch (w49-erosiontouch): legacy collision books
                        # its base-resist pay; the level-formula path
                        # bypasses resist, so hp+shield reconstruction
                        # is already its base nominal there.
                        if has_level:
                            _nom_c = jnp.maximum(_hp_pre_e - hp, 0.0)
                            if has_shield:
                                _nom_c = _nom_c + jnp.maximum(_sh_pre_e - _coll_shield, 0.0)
                        else:
                            _nom_c = jnp.zeros_like(hp)
                            _nom_c = at(_nom_c)[rows, tgt].set(_coll_base)
                        eroded = _erode_vec(eroded, erosion_bonus, _nom_c)
                    if has_shield:
                        shield = _coll_shield
                else:
                    dist = _apply_push(dist, i, tgt, f["push"], landed, dist_legacy, cfg)
                if has_rules:
                    pushed = landed & (f["push"] != 0.0)
                    pk = _gather_target(rule_kind, tgt)
                    pp1 = _gather_target(rule_p1, tgt)
                    pp2 = _gather_target(rule_p2, tgt)
                    push_strip = (pk == _R_STRIP_PUSH) & pushed
                    strip_row = _gather_target(res_strip, tgt)
                    res_strip = at(res_strip)[rows, tgt].set(
                        strip_row + jnp.where(push_strip, pp1 * 100.0, 0.0)[:, None])
                    strip_rounds = at(strip_rounds)[rows, tgt].set(
                        jnp.where(push_strip,
                                  jnp.maximum(strip_rounds[rows, tgt], pp2),
                                  strip_rounds[rows, tgt]))
                    push_open = (pk == _R_INVULN) & (pp1 == _TR_PUSH) & pushed
                    rule_window = at(rule_window)[rows, tgt].set(
                        jnp.maximum(rule_window[rows, tgt],
                                    jnp.where(push_open, pp2, 0.0)))
            if has_teleport and grid is not None:
                # Positional block (team): after push application, before
                # the ap-delta anchor; gate is `legal`, not `landed`.
                # S5: `_dest_abs_i` is already absolute (decoded pre-walk
                # above); absent dest keeps the S3 None no-op.
                _dest_row = _dest_abs_i
                _cell_pre_pos = cell
                _carried_pre = carried_by
                (cell, prev_cell, turn_start_cell,
                 carried_by, _pos_moved) = _grid_teleport_apply(
                    grid, cell, prev_cell, turn_start_cell, carried_by, i,
                    tgt, f, legal, alive, _dest_row, team=team,
                    invis_rounds=invis_rounds)
                dist = jnp.where(
                    _pos_moved[:, None, None],
                    _grid_recompute_dist(grid, cell, dist, cfg), dist)
                if has_zone:
                    # Marks fire on teleport/carry-rider/throw
                    # landings (every actor whose cell the positional
                    # block actually changed) -- EXCEPT swap
                    # landings: ExchangePositions onto a mark does
                    # not trigger it (Touch encyclopedia, trapchain
                    # amendment); throw landings do trigger.
                    _landed_pos = (cell != _cell_pre_pos) & grid["row_valid"][:, None]
                    _swap_row = legal & (f["swap"] > 0.0)
                    _sidx = jnp.arange(cell.shape[1])[None, :]
                    _landed_pos = _landed_pos & ~(
                        _swap_row[:, None]
                        & ((_sidx == i) | (_sidx == tgt[:, None])))
                    # Throw landing is an event even for a
                    # drop-in-place (no cell delta): the thrown
                    # actor's carried_by clears on success.
                    _thrown = (legal & (f["throw"] > 0.0))[:, None] \
                        & (_carried_pre == i) & (carried_by != i) & alive
                    _landed_pos = _landed_pos | _thrown
                    _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                    _sh_pre_e = shield if has_shield else None
                    hp, _zone_shield, zones = _zone_trap_landings(
                        hp, shield if has_shield else None, zones, cell,
                        _landed_pos, team, power_eff, res_eff, grid=grid,
                        contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
                    if has_erosion:
                        _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                        if has_shield:
                            _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                        eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                    if has_shield:
                        shield = _zone_shield
                if has_aura:
                    # Aura landing sweep (teleport/swap/carry/throw
                    # landings, like the traps above): candidates are
                    # the actors the positional block moved, plus
                    # every victim when the teleported mover carries
                    # an aura onto them.
                    _landed_pos_a = ((cell != _cell_pre_pos)
                                     & grid["row_valid"][:, None])
                    _aura_cand = (grid["row_valid"][:, None] & (hp > 0.0)
                                  & (_landed_pos_a | (
                                      aura[0][:, i][:, None]
                                      & _landed_pos_a[:, i][:, None])))
                    hp, _aura_shield, aura, _aer = _aura_fire(
                        hp, shield if has_shield else None, aura, grid,
                        cell, team, _aura_cand,
                        power_eff, res_eff,
                        _eff_max(max_hp, eroded) if has_erosion
                        else max_hp, tables,
                        eroded=eroded if has_erosion else None,
                        erosion_bonus=(erosion_bonus if has_erosion
                                       else None),
                        contrat_source=(contrat_source if has_contrat
                                        else None),
                        contrat_rounds=(contrat_rounds if has_contrat
                                        else None),
                        heals_flat=(heals_flat_state if has_heals_flat else None),
                        res_base=res)
                    if has_erosion:
                        eroded = _aer
                    if has_shield:
                        shield = _aura_shield
            if has_zone and grid is not None:
                # Zone spawn / dissipate on a landed cast (after the
                # positional blocks, so the center reads the target's
                # post-push/teleport cell).
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                hp, _zone_shield, zones = _zone_cast_apply(
                    grid, zones, cell, hp,
                    shield if has_shield else None, team, power_eff,
                    res_eff, rows, i, tgt, f, landed, dest_row=_dest_abs_i,
                contrat_source=contrat_source if has_contrat else None,
                contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
            if has_aura and grid is not None:
                # Aura arms on a legal cast (after the positional
                # blocks, so spawn anchors at the post-move cell and
                # push-out reads post-teleport cells).
                hp, _aura_shield, aura, cell, _aer = _aura_cast_apply(
                    grid, cell, hp, shield if has_shield else None, aura,
                    tables, team, power_eff, res_eff,
                    _eff_max(max_hp, eroded) if has_erosion else max_hp,
                    rows, i, tgt, f, legal,
                    jnp.minimum(s, tables["spell_ap"].shape[2] - 1),
                    carried_by, eroded=eroded if has_erosion else None,
                    erosion_bonus=(erosion_bonus if has_erosion else None),
                    contrat_source=(contrat_source if has_contrat else None),
                    contrat_rounds=(contrat_rounds if has_contrat else None),
                    heals_flat=(heals_flat_state if has_heals_flat else None),
                    res_base=res)
                if has_erosion:
                    eroded = _aer
                if has_shield:
                    shield = _aura_shield
                dist = _grid_recompute_dist(grid, cell, dist, cfg)
            if ("spell_ap_delta" in tables or "spell_mp_delta" in tables
                    or "spell_buff_ap" in tables or "spell_buff_mp" in tables):
                # A reduction in AP or MP is a timed modifier in these tables -- the client writes
                # "-#1 AP (2 turns)" -- so it bites on the victim's own turns, which is the only
                # place it can. A reduction with no stated duration lasts one turn. The old
                # immediate subtraction was not a simplification, it was a no-op: the victim's AP
                # is refilled at the start of its next turn, so a value subtracted during someone
                # else's turn never survived to be spent.
                # Ally gains arm on `legal`: the old arm keyed on `landed`
                # (hostile-only), so an ally ap_gain/mp_gain never armed.
                # The gain prefers a positive ap/mp_delta; a buff_ap/buff_mp
                # only row (the same ap_gain rows shipped packs also price
                # into the delta columns) arms from the buff column, never
                # both -- no double count where both columns carry the row.
                _ap_gain = jnp.where(f["ap_delta"] > 0.0, f["ap_delta"],
                                     jnp.maximum(f["buff_ap"], 0.0))
                _mp_gain = jnp.where(f["mp_delta"] > 0.0, f["mp_delta"],
                                     jnp.maximum(f["buff_mp"], 0.0))
                _ap_pos = legal & f["ally"] & (_ap_gain > 0.0)
                _mp_pos = legal & f["ally"] & (_mp_gain > 0.0)
                _ap_arm = (landed & (f["ap_delta"] != 0.0)) | _ap_pos
                _mp_arm = (landed & (f["mp_delta"] != 0.0)) | _mp_pos
                _ap_now = jnp.where(_ap_pos, _ap_gain, f["ap_delta"])
                _mp_now = jnp.where(_mp_pos, _mp_gain, f["mp_delta"])
                ap_mod = at(ap_mod)[rows, tgt].add(jnp.where(
                    _ap_arm, _ap_now, 0.0))
                mp_mod = at(mp_mod)[rows, tgt].add(jnp.where(
                    _mp_arm, _mp_now, 0.0))
                # Immediate current application (fidelity1; client
                # script.js:61395-99 moves current AND max on a timed
                # AP/MP buff): current ap/mp += the same delta once, at
                # cast, clamped >= 0. `ap_mod`/`mp_mod` still track the
                # max delta for the turn-start refill, so there is no
                # double count (the refill overwrites current). An ally
                # gain is therefore spendable by a not-yet-acted
                # teammate this same team turn; a drain on the inactive
                # team clamps against its zeroed current and still
                # bites through the refill mod.
                ap = at(ap)[rows, tgt].set(jnp.maximum(
                    ap[rows, tgt] + jnp.where(_ap_arm, _ap_now, 0.0), 0.0))
                mp = at(mp)[rows, tgt].set(jnp.maximum(
                    mp[rows, tgt] + jnp.where(_mp_arm, _mp_now, 0.0), 0.0))
                _mdur = (f["buff_duration"] if f["buff_duration"] is not None
                         else f["duration"])
                _mdur = jnp.where(_mdur == 0.0, f["duration"], _mdur)
                mod_rounds = at(mod_rounds)[rows, tgt].set(
                    _pool_rounds_after(mod_rounds[rows, tgt],
                                       _ap_arm | _mp_arm, _mdur))
            if has_contrat:
                # Contrat kill credit + 8731 arm/recast/move, after every
                # HP-moving block of this repetition (damage, kill-spell,
                # push/trap landings, ap-delta) has run; see CONTRAT_*.
                (hp, ap_mod, mod_rounds, contrat_source, contrat_rounds,
                 contractueur_target) = _contrat_on_death(
                     hp, ap_mod, mod_rounds, contrat_source,
                     contrat_rounds, contractueur_target, team, rows,
                     tgt, team[:, i], tgt_alive)
                (hp, contrat_source, contrat_rounds, contractueur_target,
                 contrat_hp_cut,
                 contrat_hp_rounds) = _contrat_arm(
                     hp, max_hp, contrat_source, contrat_rounds,
                     contractueur_target, contrat_hp_cut,
                     contrat_hp_rounds, rows, i, tgt, legal,
                     cast_spell_id)
            if has_rules:
                # AP spent this turn is what ap_spend_death reads at the turn boundary.
                ap_spent = at(ap_spent)[:, i].add(jnp.where(legal, f["ap"], 0.0))
            if has_limits:
                (cast_turn_counts, cast_target_counts, cast_fight_counts,
                 cast_cooldowns) = _limits_apply_cast(
                     f, legal, cast_turn_counts, cast_target_counts,
                     cast_fight_counts, cast_cooldowns, rows, i, _s_idx, tgt)
            ap = at(ap)[:, i].set(
                jnp.where(legal, ap[:, i] - f["ap"], ap[:, i]))
            ap = jnp.maximum(ap, 0.0)
            mp = jnp.maximum(mp, 0.0)
            alive = hp > 0.0

    if has_summons:
        # The swarm strikes at the end of its master's turn, spread evenly over whoever of the
        # opposing side is still standing -- no target head, no position, and therefore no new
        # decision for the policy to be blamed or credited for. The defending swarm intercepts
        # first, by the same rule as above, which is what keeps the two sides' arithmetic one rule
        # rather than two: the same weights play both, and an asymmetry here would be a bug that
        # reads as an advantage.
        #
        # Per-owner (w49-summonowner): ORDER PINNED -- the pre-strike
        # death-clear runs FIRST. A summoner who died at any point this
        # step (cast loop, kill spell, reflect, self-hit) has its whole
        # pool zeroed here, before the swing is read, so it neither strikes
        # nor intercepts this turn; the final death-clear below re-zeros
        # for deaths the boundary phases themselves cause. A caster later
        # revived at this boundary does not resurrect its summons. The
        # swing is the sum of ALIVE acting-team owners' own `pool_dmg`;
        # the intercept is drawn from alive defending owners in slot
        # order (each owner's `pool_dmg` scaled by its own surviving
        # fraction, exactly the old per-pool halving; `pool_bodies` is
        # untouched by an intercept, verbatim).
        pool_hp = jnp.where(alive, pool_hp, 0.0)
        pool_dmg = jnp.where(alive, pool_dmg, 0.0)
        if has_rules:
            pool_bodies = jnp.where(alive, pool_bodies, 0.0)
        foes = alive & (team != acting[:, None])
        n_foes = jnp.sum(foes, axis=1)
        _own_dmg = jnp.sum(jnp.where(alive & (team == acting[:, None]),
                                     pool_dmg, 0.0), axis=1)
        swing = jnp.where(still_running & (n_foes > 0), _own_dmg, 0.0)
        each = jnp.floor(swing / jnp.maximum(n_foes, 1.0))
        _guard_standing = jnp.where(foes, pool_hp, 0.0)
        intercept = jnp.minimum(swing, jnp.sum(_guard_standing, axis=1))
        dealt = jnp.maximum(each - jnp.floor(intercept / jnp.maximum(n_foes, 1.0)), 0.0)
        hp = hp - jnp.where(foes, dealt[:, None], 0.0)
        if has_erosion:
            # Swarm damage reaching fighters erodes them; the intercepted
            # share hit the pool, whose ceiling stays the owner's base max
            # (known deviation, see the cast-site comment). The strike
            # bypasses shield in this code, so `dealt` is already its
            # pre-shield nominal (fidelity1 booking point).
            eroded = _erode_vec(eroded, erosion_bonus,
                                jnp.where(foes, dealt[:, None], 0.0))
        _before = jnp.cumsum(_guard_standing, axis=1) - _guard_standing
        _share = jnp.clip(intercept[:, None] - _before, 0.0, _guard_standing)
        pool_hp = pool_hp - _share
        _ratio = (_guard_standing - _share) / jnp.maximum(_guard_standing, 1.0)
        pool_dmg = jnp.where(foes, pool_dmg * _ratio, pool_dmg)

    next_round = state["round"] + (acting == 1).astype(jnp.int32)
    if has_rules:
        # Both boundary phases are per-row; rows already finished are frozen.
        run = ~state["done"]
        end = _rule_end_of_turn(hp, alive, team, dist, dist_legacy, ap_spent, state["round"],
                                acting, rule_kind, rule_p1, rule_p2, rule_window,
                                boss_dmg_taken, elem_mask,
                                eroded=eroded if has_erosion else None,
                                erosion_bonus=(erosion_bonus if has_erosion
                                               else None))
        hp = jnp.where(run[:, None], end["hp"], hp)
        alive = jnp.where(run[:, None], end["alive"], alive)
        rule_window = jnp.where(run[:, None], end["rule_window"], rule_window)
        boss_dmg_taken = jnp.where(run[:, None], end["boss_dmg_taken"], boss_dmg_taken)
        elem_mask = jnp.where(run[:, None], end["elem_mask"], elem_mask)
        ap_spent = jnp.where(run[:, None], end["ap_spent"], ap_spent)
        if has_erosion:
            eroded = jnp.where(run[:, None], end["eroded"], eroded)
        start = _rule_start_of_turn(hp, max_hp, alive, team, 1 - acting,
                                    rule_kind, rule_p1, rule_p2, rule_window,
                                    rule_progress, res_strip, strip_rounds,
                                    pool_bodies, end["just_opened"],
                                    eff_max=(_eff_max(max_hp, eroded)
                                             if has_erosion else None))
        hp = jnp.where(run[:, None], start["hp"], hp)
        alive = jnp.where(run[:, None], start["alive"], alive)
        rule_window = jnp.where(run[:, None], start["rule_window"], rule_window)
        rule_progress = jnp.where(run[:, None], start["rule_progress"], rule_progress)
        res_strip = jnp.where(run[:, None, None], start["res_strip"], res_strip)
        strip_rounds = jnp.where(run[:, None], start["strip_rounds"], strip_rounds)
        if pool_bodies is not None:
            pool_bodies = jnp.where(run[:, None], start["pool_bodies"], pool_bodies)

    if has_dot_eot:
        # The ending team's turn close: a TE-poisoned actor takes its tick at
        # its OWN end-of-turn, exactly `duration` times, then the timer clears.
        # Disjoint from the incoming team's TB tick below, so a board carrying
        # both columns cannot cross-fire at one boundary.
        ending = (team == acting[:, None]) & alive & still_running[:, None]
        tick_eot_now = ending & (dot_eot_rounds > 0.0)
        # One payment per tick: the priced per-element sum where a vector
        # was armed, else the scalar tick -- masked to this boundary and
        # shield-absorbed exactly once. (This block previously subtracted
        # the scalar tick and then the vector/scalar amount again, paying
        # every TE tick twice and bypassing the shield on the second pay.)
        _vec_amt = (jnp.sum(dot_eot_damage_elem, axis=-1) if has_dot_eot_elem
                    else None)
        eot_amt = (jnp.where(_vec_amt > 0.0, _vec_amt, dot_eot_damage)
                    if has_dot_eot_elem else dot_eot_damage)
        eot_amt = jnp.where(tick_eot_now, eot_amt, 0.0)
        _eot_nom = eot_amt  # pre-shield nominal (fidelity1 booking point)
        if has_shield:
            s_abs = jnp.minimum(shield, eot_amt)
            eot_amt = eot_amt - s_abs
            shield = shield - s_abs
        hp = hp - eot_amt
        if has_erosion:
            eroded = _erode_vec(eroded, erosion_bonus, _eot_nom)
        dot_eot_rounds = jnp.where(tick_eot_now, dot_eot_rounds - 1.0, dot_eot_rounds)
        dot_eot_damage = jnp.where(dot_eot_rounds > 0.0, dot_eot_damage, 0.0)
        if has_dot_eot_elem:
            dot_eot_damage_elem = jnp.where((dot_eot_rounds > 0.0)[:, :, None],
                                            dot_eot_damage_elem, 0.0)
        if has_timer_family:
            dot_eot_source = jnp.where(dot_eot_rounds > 0.0, dot_eot_source, 0.0)
            hot_now = ending & (hot_eot_rounds != 0.0)
            hp = jnp.minimum((_eff_max(max_hp, eroded) if has_erosion else max_hp), hp + jnp.where(hot_now, hot_eot_heal, 0.0))
            hot_eot_rounds = jnp.where(hot_now & (hot_eot_rounds > 0.0), hot_eot_rounds - 1.0, hot_eot_rounds)
            hot_eot_heal = jnp.where(hot_eot_rounds != 0.0, hot_eot_heal, 0.0)
            hot_eot_source = jnp.where(hot_eot_rounds != 0.0, hot_eot_source, 0.0)
    if has_zone and grid is not None:
        # 402-kind glyphs (endturn flag) tick at the OCCUPANT's turn
        # end: the ending team's mask, inside the TE boundary (after
        # the TE poison block above, still pre-flip). Caster-end
        # anchoring stays the documented U1 alternative -- the
        # in-cell endturn flag makes it a one-mask swap.
        _ending_zone = (team == acting[:, None]) & alive & still_running[:, None]
        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
        _sh_pre_e = shield if has_shield else None
        hp, _zone_shield, zones = _zone_glyph_tick(
            hp, shield if has_shield else None, zones, cell, _ending_zone,
            1, team, power_eff, res_eff, contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
        if has_erosion:
            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
            if has_shield:
                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
        if has_shield:
            shield = _zone_shield
    if has_aura and grid is not None:
        # Aura duration/death tick on the ending (source-acted)
        # boundary, beside the glyph tick above.
        aura = _aura_boundary(aura, hp, (team == acting[:, None]))

    if has_dot:
        # The incoming team's turn start: a poisoned actor takes its tick exactly
        # here, and one turn is spent. `duration` counts the victim's own turn
        # starts -- never the caster's -- so the poison ticks `duration` times and
        # is gone, with no tick before the first one and none after expiry.
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        tick_now = incoming & (dot_rounds > 0.0)
        # One payment per tick, mirroring the TE block above: priced
        # per-element sum where a vector was armed, else the scalar tick,
        # masked to this boundary and shield-absorbed exactly once. (This
        # block previously paid the scalar tick and then the amount again,
        # double-charging every TB tick.)
        _vec_amt = (jnp.sum(dot_damage_elem, axis=-1) if has_dot_elem
                    else None)
        tick_amt = (jnp.where(_vec_amt > 0.0, _vec_amt, dot_damage)
                    if has_dot_elem else dot_damage)
        tick_amt = jnp.where(tick_now, tick_amt, 0.0)
        _tick_nom = tick_amt  # pre-shield nominal (fidelity1 booking point)
        if has_shield:
            s_abs = jnp.minimum(shield, tick_amt)
            tick_amt = tick_amt - s_abs
            shield = shield - s_abs
        hp = hp - tick_amt
        if has_erosion:
            eroded = _erode_vec(eroded, erosion_bonus, _tick_nom)
        dot_rounds = jnp.where(tick_now, dot_rounds - 1.0, dot_rounds)
        dot_damage = jnp.where(dot_rounds > 0.0, dot_damage, 0.0)
        if has_dot_elem:
            dot_damage_elem = jnp.where((dot_rounds > 0.0)[:, :, None],
                                        dot_damage_elem, 0.0)
        if has_timer_family:
            dot_source = jnp.where(dot_rounds > 0.0, dot_source, 0.0)
    if has_zone and grid is not None:
        # 401/1091-kind glyphs tick at the OCCUPANT's turn start:
        # after the TB poison block, before HoT/state countdowns and
        # the HP clip. Liveness is re-read from post-poison hp, so an
        # actor killed by this boundary's TB tick does not also take
        # the glyph tick (deaths prune later ticks).
        _incoming_zone = ((team == (1 - acting)[:, None]) & (hp > 0.0)
                          & still_running[:, None])
        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
        _sh_pre_e = shield if has_shield else None
        hp, _zone_shield, zones = _zone_glyph_tick(
            hp, shield if has_shield else None, zones, cell,
            _incoming_zone, 0, team, power_eff, res_eff, contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
        if has_erosion:
            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
            if has_shield:
                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
        if has_shield:
            shield = _zone_shield
    if has_aura and grid is not None:
        # Source turn-start: clear the incoming sources' once-set,
        # then pay incoming actors standing inside an aura (after
        # the glyph tick above, liveness re-read from hp).
        _incoming_aura = ((team == (1 - acting)[:, None]) & (hp > 0.0)
                          & still_running[:, None])
        aura = _aura_turn_start(aura, team == (1 - acting)[:, None])
        hp, _aura_shield, aura, _aer = _aura_fire(
            hp, shield if has_shield else None, aura, grid, cell, team,
            _incoming_aura, power_eff, res_eff,
            _eff_max(max_hp, eroded) if has_erosion else max_hp, tables,
            eroded=eroded if has_erosion else None,
            erosion_bonus=(erosion_bonus if has_erosion else None),
            contrat_source=(contrat_source if has_contrat else None),
            contrat_rounds=(contrat_rounds if has_contrat else None),
            heals_flat=(heals_flat_state if has_heals_flat else None),
            res_base=res)
        if has_erosion:
            eroded = _aer
        if has_shield:
            shield = _aura_shield
    if has_timer_family:
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        # HoT TB ticks at holder start (mirror of dot), capped at max_hp.
        hot_now = incoming & (hot_rounds != 0.0)
        hp = jnp.minimum((_eff_max(max_hp, eroded) if has_erosion else max_hp), hp + jnp.where(hot_now, hot_heal, 0.0))
        # -1 is permanent (no decrement); positive counts down.
        hot_rounds = jnp.where(hot_now & (hot_rounds > 0.0), hot_rounds - 1.0, hot_rounds)
        hot_heal = jnp.where(hot_rounds != 0.0, hot_heal, 0.0)
        hot_source = jnp.where(hot_rounds != 0.0, hot_source, 0.0)

    if has_state:
        # The victim's own turn-start, the same boundary the TB tick spends
        # its turn on: a positive duration counts down there and clears the
        # id at 0. Duration -1 never decrements (stored verbatim above), so
        # only `state_rounds > 0` rows move.
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        dec = incoming & (state_rounds > 0.0)
        state_rounds = jnp.where(dec, state_rounds - 1.0, state_rounds)
        state_id = jnp.where(dec & (state_rounds <= 0.0), 0.0, state_id)
        if has_timer_family:
            state_source = jnp.where(state_rounds > 0.0, state_source, 0.0)
    if has_timer_family:
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        # Clamp/immunity/cooldown timers tick on holder turn start.
        clamp_min_rounds = jnp.where(incoming & (clamp_min_rounds > 0.0), clamp_min_rounds - 1.0, clamp_min_rounds)
        clamp_max_rounds = jnp.where(incoming & (clamp_max_rounds > 0.0), clamp_max_rounds - 1.0, clamp_max_rounds)
        immunity_rounds = jnp.where(incoming & (immunity_rounds > 0.0), immunity_rounds - 1.0, immunity_rounds)
        immunity_spell_id = jnp.where(immunity_rounds > 0.0, immunity_spell_id, 0.0)
        # Cooldowns spend one turn per caster turn start exactly once: when
        # the limit tables are present `_limits_at_boundary` below owns that
        # decrement (with its cast_seen first-turn guard), so ticking again
        # here would spend two turns at one boundary (interval 2 expiring
        # after a single enemy turn). Timer-only boards keep this tick.
        if not has_limits:
            dec_cd = incoming[:, :, None] & (cast_cooldowns > 0.0)
            cast_cooldowns = jnp.where(dec_cd, cast_cooldowns - 1.0, cast_cooldowns)

    hp = jnp.clip(hp, 0.0, (_eff_max(max_hp, eroded) if has_erosion else max_hp))
    if has_erosion:
        # Touch floor (w49-erosiontouch): erosion never kills -- any
        # fighter still above 0 HP after this step's damage stands at
        # cur >= 1 (the eff-max ceiling above is already floored at 1,
        # so this only lifts fractional-alive HP the erosion clamp
        # left below 1; damage kills at <= 0 stay dead).
        hp = jnp.where((hp > 0.0) & (hp < 1.0), 1.0, hp)
    alive = hp > 0.0
    if has_shield:
        shield = jnp.where(alive, shield, 0.0)
    if has_shield_expiry:
        # Death clears the expiry timer beside the pool (revive rules
        # must not resurrect shield timing, fidelity1).
        shield_rounds = jnp.where(alive, shield_rounds, 0.0)
    if has_shield_grants:
        # Death clears the grant records beside the pool
        # (w52-healshield; a revive must not resurrect shield timing).
        shield_grants = jnp.where(alive[:, :, None], shield_grants, 0.0)
        shield_grant_rounds = jnp.where(
            alive[:, :, None], shield_grant_rounds, 0.0)
        shield_grant_src = jnp.where(
            alive[:, :, None], shield_grant_src, -1.0)
    if has_summons:
        # Summons die with the summoner (w49-summonowner): the dead owner's
        # whole pool -- hp, damage, bodies -- is zeroed beside shield. This
        # final clear covers deaths the boundary phases (rules, DoT, glyphs,
        # strike) caused after the pre-strike clear; both clears are the
        # same `where(alive, ...)` so a revived caster keeps nothing either
        # way (its pool was already zeroed pre-strike or stays zero here).
        pool_hp = jnp.where(alive, pool_hp, 0.0)
        pool_dmg = jnp.where(alive, pool_dmg, 0.0)
        if has_rules:
            pool_bodies = jnp.where(alive, pool_bodies, 0.0)
    if has_erosion:
        # Death clears the 776 bonus beside shield/buff pools (a revive
        # must not resurrect the rate); erosion_total itself persists
        # for the fight -- the eroded ceiling survives death/revive.
        erosion_bonus = jnp.where(alive, erosion_bonus, 0.0)
        erosion_rounds = jnp.where(alive, erosion_rounds, 0.0)
        erosion_actor_src = jnp.where(alive, erosion_actor_src, -1.0)
    if has_parry:
        # Death clears the parry pool beside the 776 bonus (a revive
        # must not resurrect the readiness).
        parry_ap = jnp.where(alive, parry_ap, 0.0)
        parry_mp = jnp.where(alive, parry_mp, 0.0)
        parry_rounds = jnp.where(alive, parry_rounds, 0.0)
        parry_duration = jnp.where(alive, parry_duration, 0.0)
        parry_mask = jnp.where(alive, parry_mask, 0.0)
        # Standing instant-parry carriage clears beside the pool; the
        # spec-seeded base fold is a characteristic, not a buff, and
        # survives (rides the state passthrough).
        parry_stand_ap = jnp.where(alive, parry_stand_ap, 0.0)
        parry_stand_mp = jnp.where(alive, parry_stand_mp, 0.0)
        parry_stand_rounds = jnp.where(alive, parry_stand_rounds, 0.0)
    if has_invis:
        # Death clears invisibility beside the pools (revive does not
        # restore it -- invisspec §1.5.6).
        invis_rounds = jnp.where(alive, invis_rounds, 0.0)
        invis_level = jnp.where(alive, invis_level, 0.0)
    if grid is not None:
        # Positional death-clear beside shield: a dead slot keeps no
        # history, and a carried actor whose carrier died is dropped.
        _carrier_alive = jnp.take_along_axis(
            alive, jnp.clip(carried_by, 0, cell.shape[1] - 1), axis=1)
        carried_by = jnp.where((carried_by >= 0) & alive & _carrier_alive,
                               carried_by, -1)
        prev_cell = jnp.where(alive, prev_cell, -1)
    if has_pools:
        # Death clears every buff/range pool beside shield: revive rules
        # must not resurrect buffs.
        _dead = ~alive
        resist_mod = jnp.where(_dead[:, :, None], 0.0, resist_mod)
        power_mod = jnp.where(_dead, 0.0, power_mod)
        range_mod = jnp.where(_dead, 0.0, range_mod)
        range_spell_mod = jnp.where(_dead, 0.0, range_spell_mod)
        range_spell_ref = jnp.where(_dead, 0.0, range_spell_ref)
        range_lock_ref = jnp.where(_dead, 0.0, range_lock_ref)
        range_lock_val = jnp.where(_dead, 0.0, range_lock_val)
        resist_rounds = jnp.where(_dead, 0.0, resist_rounds)
        power_rounds = jnp.where(_dead, 0.0, power_rounds)
        range_rounds = jnp.where(_dead, 0.0, range_rounds)
        range_spell_rounds = jnp.where(_dead, 0.0, range_spell_rounds)
        resist_source = jnp.where(_dead, 0.0, resist_source)
        power_source = jnp.where(_dead, 0.0, power_source)
        range_source = jnp.where(_dead, 0.0, range_source)
        range_spell_source = jnp.where(_dead, 0.0, range_spell_source)
        resist_actor_src = jnp.where(_dead, -1.0, resist_actor_src)
        power_actor_src = jnp.where(_dead, -1.0, power_actor_src)
        range_actor_src = jnp.where(_dead, -1.0, range_actor_src)
        range_spell_actor_src = jnp.where(_dead, -1.0, range_spell_actor_src)
    if has_mult:
        # Death clears the multiplier pools beside the buff pools.
        _dead_m = ~alive
        dealt_mult = jnp.where(_dead_m[:, :, None], 0.0, dealt_mult)
        received_mult = jnp.where(_dead_m[:, :, None], 0.0, received_mult)
        dealt_mult_rounds = jnp.where(_dead_m, 0.0, dealt_mult_rounds)
        received_mult_rounds = jnp.where(_dead_m, 0.0, received_mult_rounds)
    if has_triggers:
        # Death clears the trigger slots beside the pools: a revive must
        # not resurrect a punishment cap or a charge (see TRIGGER_TABLES).
        _tdead = ~alive
        punishment_accum = jnp.where(_tdead, 0.0, punishment_accum)
        punishment_cap = jnp.where(_tdead, 0.0, punishment_cap)
        charge_mod = jnp.where(_tdead, 0.0, charge_mod)
        charge_ref = jnp.where(_tdead, 0.0, charge_ref)
        charge_rounds = jnp.where(_tdead, 0.0, charge_rounds)

    team_alive = jnp.stack([
        jnp.any(alive & (team == t), axis=1) for t in range(2)
    ], axis=1)                                            # [B, 2]
    terminal = (~team_alive[:, 0]) | (~team_alive[:, 1]) | (next_round >= cfg.max_rounds)
    both_dead = (~team_alive[:, 0]) & (~team_alive[:, 1])
    winner = jnp.where(
        terminal,
        jnp.where(both_dead, 2,
                  jnp.where(~team_alive[:, 0], 1,
                            jnp.where(~team_alive[:, 1], 0, 2))),
        -1).astype(jnp.int32)
    done = state["done"] | terminal

    # Teams alternate until the fight ends. On the terminal step the state is
    # frozen, so the caller can read the final HP for calibration features.
    next_acting = jnp.where(done, acting, 1 - acting)
    next_team_acts = (team == next_acting[:, None]) & alive
    if grid is not None:
        # Turn-start snapshot for the incoming team (kind5 rolls back here).
        turn_start_cell = jnp.where(
            next_team_acts & ~done[:, None], cell, turn_start_cell)
    # A timed reduction is felt on the victim's own turns, which is where the client's
    # "-#1 AP (2 turns)" actually bites, and the counter runs down across those turns. A state
    # without the columns has zero rounds everywhere, so both branches below leave the refill at
    # `ap_max`, exactly as before.
    acted = (team == acting[:, None])
    _old_mod_rounds = mod_rounds
    mod_rounds = jnp.where(acted & (mod_rounds > 0), mod_rounds - 1, mod_rounds)
    # -1 (permanent) never expires; the >=0 domain is the legacy expiry.
    expired = acted & (_old_mod_rounds >= 0) & (mod_rounds <= 0)
    ap_mod = jnp.where(expired, 0.0, ap_mod)
    mp_mod = jnp.where(expired, 0.0, mp_mod)
    if has_pools or has_erosion:
        # Source-anchored buff ticking (w49-damageorder; client
        # script.js:60086 turn-start decrement, L60753-64 SOURCE mode):
        # at this flip the incoming team (`next_acting`) starts its turn,
        # so an entry spends a round when its SOURCE actor's team turn
        # starts; dead/missing/unrecorded sources fall back to the
        # holder's team turn start (L60764). Permanent -1 never ticks.
        # `running` keys on step entry (not the just-computed terminal
        # `done`) so a fight-ending step still spends its boundary tick,
        # mirroring the old acted tick on that step.
        _running = ~state["done"]
        if has_pools:
            _bnd = _pool_boundary(team, alive, resist_actor_src,
                                  next_acting, _running)
            resist_rounds, resist_mod = _pool_tick(resist_rounds, resist_mod, _bnd)
            resist_source = jnp.where(resist_rounds == 0.0, 0.0, resist_source)
            resist_actor_src = jnp.where(resist_rounds == 0.0, -1.0, resist_actor_src)
            _bnd = _pool_boundary(team, alive, power_actor_src,
                                  next_acting, _running)
            power_rounds, power_mod = _pool_tick(power_rounds, power_mod, _bnd)
            power_source = jnp.where(power_rounds == 0.0, 0.0, power_source)
            power_actor_src = jnp.where(power_rounds == 0.0, -1.0, power_actor_src)
            if has_punishment:
                # Punishment rides power_rounds (TRIGGER_TABLES):
                # its cap+accumulator expire on the same
                # source-anchored power tick, clearing here.
                _pexp = power_rounds == 0.0
                punishment_accum = jnp.where(_pexp, 0.0, punishment_accum)
                punishment_cap = jnp.where(_pexp, 0.0, punishment_cap)
            _bnd = _pool_boundary(team, alive, range_actor_src,
                                  next_acting, _running)
            range_rounds, range_mod = _pool_tick(range_rounds, range_mod, _bnd)
            range_spell_rounds, range_spell_mod = _pool_tick(
                range_spell_rounds, range_spell_mod,
                _pool_boundary(team, alive, range_spell_actor_src,
                               next_acting, _running))
            range_spell_ref = jnp.where(range_spell_rounds == 0.0, 0.0, range_spell_ref)
            range_source = jnp.where(range_rounds == 0.0, 0.0, range_source)
            range_actor_src = jnp.where(range_rounds == 0.0, -1.0, range_actor_src)
            range_spell_source = jnp.where(
                range_spell_rounds == 0.0, 0.0, range_spell_source)
            range_spell_actor_src = jnp.where(
                range_spell_rounds == 0.0, -1.0, range_spell_actor_src)
        if has_erosion:
            # The 776 bonus is a buff on the victim sourced from the
            # attacker (client erosionPercentBonus buff; aliveSource =
            # caster at arm, L60963-66), so it ticks at the ATTACKER's
            # team turn start through the same boundary -- not the
            # victim's acted boundary it used before (w49-damageorder).
            erosion_rounds, erosion_bonus = _pool_tick(
                erosion_rounds, erosion_bonus,
                _pool_boundary(team, alive, erosion_actor_src,
                               next_acting, _running))
            erosion_actor_src = jnp.where(erosion_rounds == 0.0, -1.0,
                                          erosion_actor_src)
    if has_shield_expiry:
        # Shield expiry (fidelity1 timer; w52-healshield grants): with
        # grant state carried, the scalar timer ticks holder-acted as
        # the legacy mirror only (no pool effect) and the grants drive
        # expiry at the SOURCE's turn start -- this flip into
        # `next_acting` -- subtracting each expired grant's own delta
        # (script.js:60753-64, :61361-64). Without grant state the old
        # whole-pool tick runs bit for bit (-1 permanent never moves).
        if has_shield_grants:
            shield_rounds, _ = _pool_tick(shield_rounds, shield, acted)
            (shield_grants, shield_grant_rounds, shield_grant_src,
             shield) = _shield_grant_tick(
                 shield_grants, shield_grant_rounds, shield_grant_src,
                 shield,
                 _shield_grant_boundary_team(
                     shield_grant_src, team, alive, next_acting,
                     ~state["done"]))
        else:
            shield_rounds, shield = _pool_tick(shield_rounds, shield, acted)
    if has_charge:
        # The charge slot ticks at the same acted boundary (see
        # TRIGGER_TABLES); expiry drops the ref beside the points.
        charge_rounds, charge_mod = _pool_tick(charge_rounds, charge_mod,
                                               acted)
        charge_ref = jnp.where(charge_rounds == 0.0, 0.0, charge_ref)
    if has_parry:
        # Parry pool tick on the holder's acted boundary (see
        # PARRY_TABLES): one timer spent, both deltas + mask clear
        # together when it reaches 0.
        _pr_nr, parry_ap = _pool_tick(parry_rounds, parry_ap, acted)
        _, parry_mp = _pool_tick(parry_rounds, parry_mp, acted)
        parry_rounds = _pr_nr
        parry_mask = jnp.where(parry_rounds == 0.0, 0.0, parry_mask)
        # Standing instant-parry carriage ticks beside the pool on the
        # same holder boundary (w52-healshield; expiry zeroes the
        # summed standing deltas, never the spec base fold).
        _ps_nr, parry_stand_ap = _pool_tick(
            parry_stand_rounds, parry_stand_ap, acted)
        _, parry_stand_mp = _pool_tick(
            parry_stand_rounds, parry_stand_mp, acted)
        parry_stand_rounds = _ps_nr
    if has_invis:
        # Invisibility ticks on its holder's acted boundary exactly
        # like the 776 bonus above (U-I6: the client buff tick is
        # source-anchored; holder-acted is the shipped-pool anchor).
        # The recorded level is the pool `_pool_tick` zeroes at expiry;
        # a -1 permanent grant never decrements and never expires.
        invis_rounds, invis_level = _pool_tick(invis_rounds, invis_level, acted)
    if has_mult:
        # Multiplier pools tick on the holder's acted boundary beside
        # the buff pools; -1 permanent never decrements (_pool_tick).
        dealt_mult_rounds, dealt_mult = _pool_tick(
            dealt_mult_rounds, dealt_mult, acted)
        received_mult_rounds, received_mult = _pool_tick(
            received_mult_rounds, received_mult, acted)
    if has_contrat:
        # Contrat rounds + recast HP cut tick on the holder's acted
        # boundary beside the erosion bonus; death clears inside.
        (contrat_source, contrat_rounds, contractueur_target,
         contrat_hp_cut, contrat_hp_rounds,
         hp) = _contrat_boundary(
             contrat_source, contrat_rounds, contractueur_target,
             contrat_hp_cut, contrat_hp_rounds, hp,
             _eff_max(max_hp, eroded) if has_erosion else max_hp,
             alive, acted)
    ap = jnp.where(done[:, None], ap,
                   jnp.where(next_team_acts, jnp.maximum(state["ap_max"] + ap_mod, 0.0), 0.0))
    mp = jnp.where(done[:, None], mp,
                   jnp.where(next_team_acts, jnp.maximum(state["mp_max"] + mp_mod, 0.0), 0.0))
    if has_limits:
        # The flip is the incoming team's turn start (see
        # `_limits_at_boundary`): reset/decrement there, on the same
        # boundary as the refill above, frozen on finished fights.
        (cast_turn_counts, cast_target_counts, cast_cooldowns,
         cast_turn_seen) = _limits_at_boundary(
             cast_turn_counts, cast_target_counts, cast_cooldowns,
             cast_turn_seen, next_team_acts & ~done[:, None])
    if has_rules:
        # ap_at_least is the one trigger that reads the incoming team's refilled AP.
        triggered = _rule_ap_trigger(ap, alive, team, next_acting, rule_kind,
                                     rule_p1, rule_p2, rule_p3, rule_window)
        rule_window = jnp.where(done[:, None], rule_window, triggered)

    out = {
        **state,
        "hp": hp,
        "ap": ap,
        "mp": mp,
        "ap_mod": ap_mod,
        "mp_mod": mp_mod,
        "mod_rounds": mod_rounds,
        "dist": dist,
        "dist_scalar_legacy": dist_legacy,
        "alive": alive,
        "acting_team": next_acting,
        "round": jnp.where(done, state["round"], next_round),
        "done": done,
        "winner": jnp.where(done, winner, state["winner"]),
    }
    if has_summons:
        out["pool_hp"] = pool_hp
        out["pool_dmg"] = pool_dmg
    if has_dot:
        out["dot_rounds"] = dot_rounds
        out["dot_damage"] = dot_damage
        if has_dot_elem:
            out["dot_damage_elem"] = dot_damage_elem
    if has_dot_eot:
        out["dot_eot_rounds"] = dot_eot_rounds
        out["dot_eot_damage"] = dot_eot_damage
        if has_dot_eot_elem:
            out["dot_eot_damage_elem"] = dot_eot_damage_elem
    if has_state:
        out["state_id"] = state_id
        out["state_rounds"] = state_rounds
    if has_shield:
        out["shield"] = shield
    if has_shield_expiry:
        out["shield_rounds"] = shield_rounds
    if has_shield_grants:
        out["shield_grants"] = shield_grants
        out["shield_grant_rounds"] = shield_grant_rounds
        out["shield_grant_src"] = shield_grant_src
    if has_erosion:
        out["erosion_total"] = eroded
        out["erosion_bonus"] = erosion_bonus
        out["erosion_rounds"] = erosion_rounds
        out["erosion_actor_src"] = erosion_actor_src
    if has_parry:
        out["parry_ap"] = parry_ap
        out["parry_mp"] = parry_mp
        out["parry_rounds"] = parry_rounds
        out["parry_duration"] = parry_duration
        out["parry_trigger_mask"] = parry_mask
        out["parry_stand_ap"] = parry_stand_ap
        out["parry_stand_mp"] = parry_stand_mp
        out["parry_stand_rounds"] = parry_stand_rounds
    if has_invis:
        out["invis_rounds"] = invis_rounds
        out["invis_level"] = invis_level
    if has_contrat:
        out["contrat_source"] = contrat_source
        out["contrat_rounds"] = contrat_rounds
        out["contractueur_target"] = contractueur_target
        out["contrat_hp_cut"] = contrat_hp_cut
        out["contrat_hp_rounds"] = contrat_hp_rounds
    if has_pools:
        out["resist_mod"] = resist_mod
        out["power_mod"] = power_mod
        out["range_mod"] = range_mod
        out["range_spell_mod"] = range_spell_mod
        out["range_spell_ref"] = range_spell_ref
        out["range_lock_ref"] = range_lock_ref
        out["range_lock_val"] = range_lock_val
        out["resist_rounds"] = resist_rounds
        out["power_rounds"] = power_rounds
        out["range_rounds"] = range_rounds
        out["range_spell_rounds"] = range_spell_rounds
        out["resist_source"] = resist_source
        out["power_source"] = power_source
        out["range_source"] = range_source
        out["range_spell_source"] = range_spell_source
        out["resist_actor_src"] = resist_actor_src
        out["power_actor_src"] = power_actor_src
        out["range_actor_src"] = range_actor_src
        out["range_spell_actor_src"] = range_spell_actor_src
    if has_mult:
        out["dealt_mult"] = dealt_mult
        out["received_mult"] = received_mult
        out["dealt_mult_rounds"] = dealt_mult_rounds
        out["received_mult_rounds"] = received_mult_rounds
    if has_triggers:
        out["punishment_accum"] = punishment_accum
        out["punishment_cap"] = punishment_cap
        out["charge_mod"] = charge_mod
        out["charge_ref"] = charge_ref
        out["charge_rounds"] = charge_rounds
    if has_limits:
        out["cast_turn_counts"] = cast_turn_counts
        out["cast_target_counts"] = cast_target_counts
        out["cast_fight_counts"] = cast_fight_counts
        out["cast_cooldowns"] = cast_cooldowns
        out["cast_turn_seen"] = cast_turn_seen
    if has_state or has_timer_family:
        out["state_id"] = state_id
        out["state_rounds"] = state_rounds
    if has_timer_family:
        out["state_source"] = state_source
        out["dot_source"] = dot_source
        out["dot_eot_source"] = dot_eot_source
        out["hot_rounds"] = hot_rounds
        out["hot_heal"] = hot_heal
        out["hot_source"] = hot_source
        out["hot_eot_rounds"] = hot_eot_rounds
        out["hot_eot_heal"] = hot_eot_heal
        out["hot_eot_source"] = hot_eot_source
        out["clamp_min_rounds"] = clamp_min_rounds
        out["clamp_max_rounds"] = clamp_max_rounds
        out["immunity_spell_id"] = immunity_spell_id
        out["immunity_rounds"] = immunity_rounds
        out["cast_cooldowns"] = cast_cooldowns
    if has_rules:
        out["rule_window"] = rule_window
        out["rule_progress"] = rule_progress
        out["res_strip"] = res_strip
        out["strip_rounds"] = strip_rounds
        out["boss_dmg_taken"] = boss_dmg_taken
        out["elem_mask"] = elem_mask
        out["ap_spent"] = ap_spent
        if has_summons:
            out["pool_bodies"] = pool_bodies
    if grid is not None:
        out["cell"] = cell
        out["prev_cell"] = prev_cell
        out["turn_start_cell"] = turn_start_cell
        out["carried_by"] = carried_by
        if has_zone:
            _zones_to_out(out, zones)
        if has_aura:
            (out["aura_active"], out["aura_radius"], out["aura_base_radius"],
             out["aura_anchor"], out["aura_detached"], out["aura_elem"],
             out["aura_spell_slot"], out["aura_spell_id"],
             out["aura_stride"], out["aura_blocks"], out["aura_rounds"],
             out["aura_triggered"]) = aura
    return out


def _step_sequential(state, actions, tables, cfg, key=None):
    """One micro-step: the current actor (``turn_pos`` on the acting team)
    moves once and/or casts once, or passes. Flag-gated by
    ``cfg.sequential_casts``; legacy team-step ``step`` is untouched when
    the flag is off. Semantics mirror the legacy body per cast: walk with
    snap-to-range first (once per actor-turn), then a single legal cast
    with AP deducted once. Team flips (with refill, timed-mod expiry and
    summon-pool strike) happen only when every alive acting actor is done.
    """
    hp = state["hp"]; max_hp = state["max_hp"]; ap = state["ap"]; mp = state["mp"]
    dist_legacy = _dist_legacy(state)
    dist = _as_pairwise(state["dist"]); alive = state["alive"]; team = state["team"]
    acting = state["acting_team"]; power = state["power"]; res = state["res"]
    batch = hp.shape[0]; rows = jnp.arange(batch); n = cfg.n_actors
    pass_index = cfg.spells
    # Regime flat stats (w49-foldfix), seq twin of the team body.
    fixed_flat_state = state.get("fixed_damage")
    has_fixed_flat = fixed_flat_state is not None
    heals_flat_state = state.get("heals")
    has_heals_flat = heals_flat_state is not None and power.ndim == 3
    turn_pos = state["turn_pos"]; actor_done = state["actor_done"]; moved = state["moved"]
    ap_mod = state.get("ap_mod", jnp.zeros_like(ap))
    mp_mod = state.get("mp_mod", jnp.zeros_like(mp))
    mod_rounds = state.get("mod_rounds", jnp.zeros_like(ap))
    has_summons = all(k in tables for k in SUMMON_TABLES)
    has_killgate = all(k in tables for k in KILL_GATE_TABLES)
    kill_species = state.get("monster_id")
    if has_summons:
        pool_hp = state.get("pool_hp", jnp.zeros((batch, n)))
        pool_dmg = state.get("pool_dmg", jnp.zeros((batch, n)))
        # Per-owner cap, seq twin of the team body: owner's BASE max.
        pool_cap = max_hp          # [B, N] per-owner ceiling
    has_rules = "rule_kind" in state
    if has_rules:
        rule_kind = state["rule_kind"]; rule_p1 = state["rule_p1"]
        rule_p2 = state["rule_p2"]; rule_p3 = state["rule_p3"]
        rule_window = state["rule_window"]; rule_progress = state["rule_progress"]
        res_strip = state["res_strip"]; strip_rounds = state["strip_rounds"]
        boss_dmg_taken = state["boss_dmg_taken"]; elem_mask = state["elem_mask"]
        ap_spent = state["ap_spent"]
        if has_summons:
            pool_bodies = state.get("pool_bodies", jnp.zeros((batch, n)))
        else:
            pool_hp = None
            pool_dmg = None
            pool_bodies = None
            pool_cap = None
    has_dot = "spell_triggered_start_of_turn" in tables
    has_dot_elem = has_dot and "spell_triggered_start_of_turn_elem" in tables
    if has_dot:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, n)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, n)))
        if has_dot_elem:
            dot_damage_elem = state.get(
                "dot_damage_elem", jnp.zeros((batch, n, 5)))
    has_dot_eot = "spell_triggered_end_of_turn" in tables
    has_dot_eot_elem = has_dot_eot and "spell_triggered_end_of_turn_elem" in tables
    if has_dot_eot:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, n)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, n)))
        if has_dot_eot_elem:
            dot_eot_damage_elem = state.get(
                "dot_eot_damage_elem", jnp.zeros((batch, n, 5)))
    has_state = any(key in tables for key in STATE_TABLES)
    if has_state:
        state_id = state.get("state_id", jnp.zeros((batch, n)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, n)))
    has_timer_family = any(key in tables for key in (
        *DURATION_CUT_TABLES, *DISPEL_TABLES, *ROLL_CLAMP_TABLES, *STEAL_TABLES,
        *HOT_TABLES, *IMMUNITY_TABLES, *COOLDOWN_MOD_TABLES))
    if has_timer_family:
        state_source = state.get("state_source", jnp.zeros((batch, n)))
        dot_source = state.get("dot_source", jnp.zeros((batch, n)))
        dot_eot_source = state.get("dot_eot_source", jnp.zeros((batch, n)))
        hot_rounds = state.get("hot_rounds", jnp.zeros((batch, n)))
        hot_heal = state.get("hot_heal", jnp.zeros((batch, n)))
        hot_source = state.get("hot_source", jnp.zeros((batch, n)))
        hot_eot_rounds = state.get("hot_eot_rounds", jnp.zeros((batch, n)))
        hot_eot_heal = state.get("hot_eot_heal", jnp.zeros((batch, n)))
        hot_eot_source = state.get("hot_eot_source", jnp.zeros((batch, n)))
        clamp_min_rounds = state.get("clamp_min_rounds", jnp.zeros((batch, n)))
        clamp_max_rounds = state.get("clamp_max_rounds", jnp.zeros((batch, n)))
        immunity_spell_id = state.get("immunity_spell_id", jnp.zeros((batch, n)))
        immunity_rounds = state.get("immunity_rounds", jnp.zeros((batch, n)))
        # Spell-slot width, not cfg.n_spells (spells+pass) -- see the
        # team body's timer init. The limits block below re-seeds this
        # counter from state / spell_initial_cooldown when present.
        _cd_dim = tables["spell_ap"].shape[2] if "spell_ap" in tables else cfg.spells
        cast_cooldowns = state.get("cast_cooldowns", jnp.zeros((batch, n, _cd_dim)))
        if not has_state:
            # Duration-cut / dispel cast physics reads these on
            # timer-family boards without STATE tables.
            state_id = state.get("state_id", jnp.zeros((batch, n)))
            state_rounds = state.get("state_rounds", jnp.zeros((batch, n)))
    has_shield = "spell_shield" in tables
    if has_shield:
        shield = state.get("shield", jnp.zeros((batch, n)))
    has_invis = ("spell_invis_duration" in tables) or ("invis_rounds" in state)
    if has_invis:
        # Seq twin of the team entry block: default-fill zeros on a
        # resumed pool-less state, no keys at all when gated off.
        invis_rounds = state.get("invis_rounds", jnp.zeros((batch, n)))
        invis_level = state.get("invis_level", jnp.zeros((batch, n)))
    else:
        invis_rounds = None
        invis_level = None
    # Shield expiry timer, seq twin of the team entry block: a resumed
    # state without the key default-fills permanent (-1).
    has_shield_expiry = has_shield and (
        "shield_rounds" in state or "spell_buff_duration" in tables
        or "spell_duration" in tables)
    if has_shield_expiry:
        shield_rounds = state.get("shield_rounds", jnp.full((batch, n), -1.0))
    # Per-grant shield expiry, seq twin of the team entry block
    # (w52-healshield): active only when grant state is carried.
    has_shield_grants = has_shield and "shield_grants" in state
    if has_shield_grants:
        shield_grants = state["shield_grants"]
        shield_grant_rounds = state.get(
            "shield_grant_rounds", jnp.zeros_like(shield_grants))
        shield_grant_src = state.get(
            "shield_grant_src", jnp.full(shield_grants.shape, -1.0))
        if not has_shield_expiry:
            has_shield_expiry = True
            shield_rounds = state.get(
                "shield_rounds", jnp.full((batch, n), -1.0))
    # Client collision formula inputs, seq twin (presence-gated level).
    has_level = "level" in state
    if has_level:
        level_arr = state["level"]
        push_bonus_arr = state.get("push_bonus", jnp.zeros((batch, n)))
        push_reduction_arr = state.get("push_reduction", jnp.zeros((batch, n)))
    has_best = "spell_best_damage" in tables
    has_heal_route = any(key in tables for key in HEAL_ROUTE_TABLES)
    # w52-fix-pricing presence gates (MP_BASED_TABLES / NO_BOOST_TABLES):
    # absent tables keep every cast-site branch on the legacy path.
    has_mp_based = "spell_mp_damage" in tables
    has_no_boost = "spell_no_boost" in tables
    has_erosion = bool(getattr(cfg, "erosion", True))
    has_erosion_tables = "spell_erosion_pct" in tables
    # Eroded-HP damage needs the erosion pool to exist; shield splash
    # needs a shield pool to pay into (see ERODED/SPLASH_TABLES).
    has_eroded = has_erosion and "spell_eroded_pct" in tables
    has_splash = has_shield and "spell_splash_pct" in tables
    if has_erosion:
        # Seq twin of the team entry block: default-fill zeros on a
        # resumed pre-erosion state, no keys at all when gated off.
        eroded = state.get("erosion_total", jnp.zeros((batch, n)))
        erosion_bonus = state.get("erosion_bonus", jnp.zeros((batch, n)))
        erosion_rounds = state.get("erosion_rounds", jnp.zeros((batch, n)))
        erosion_actor_src = state.get(
            "erosion_actor_src",
            jnp.full((batch, n), -1.0, dtype=jnp.float32))
    has_parry = (any(key in tables for key in PARRY_TABLES)
                 or any(key in state for key in PARRY_STATE_KEYS))
    if has_parry:
        # Parry pools, seq twin of the team entry block.
        parry_ap = state.get("parry_ap", jnp.zeros((batch, n)))
        parry_mp = state.get("parry_mp", jnp.zeros((batch, n)))
        parry_rounds = state.get("parry_rounds", jnp.zeros((batch, n)))
        parry_duration = state.get("parry_duration", jnp.zeros((batch, n)))
        parry_mask = state.get("parry_trigger_mask", jnp.zeros((batch, n)))
        # Standing instant-parry carriage, seq twin of the team entry
        # block (w52-healshield).
        parry_stand_ap = state.get(
            "parry_stand_ap", jnp.zeros((batch, n)))
        parry_stand_mp = state.get(
            "parry_stand_mp", jnp.zeros((batch, n)))
        parry_stand_rounds = state.get(
            "parry_stand_rounds", jnp.zeros((batch, n)))
    has_contrat = bool(getattr(cfg, "contrat", True)) and (
        "spell_ids" in tables
        or any(key in state for key in CONTRAT_STATE_KEYS))
    if has_contrat:
        # Contrat pools, seq twin of the team entry block.
        contrat_source = state.get("contrat_source", jnp.full(
            (batch, n), -1, dtype=jnp.int32))
        contrat_rounds = state.get(
            "contrat_rounds", jnp.zeros((batch, n)))
        contractueur_target = state.get("contractueur_target", jnp.full(
            (batch, n), -1, dtype=jnp.int32))
        contrat_hp_cut = state.get(
            "contrat_hp_cut", jnp.zeros((batch, n)))
        contrat_hp_rounds = state.get(
            "contrat_hp_rounds", jnp.zeros((batch, n)))
    flat_red = state.get("flat_reduction")
    has_teleport = ("spell_teleport_kind" in tables or "spell_swap" in tables
                    or "spell_carry" in tables or "spell_throw" in tables)
    has_zone = "spell_zone_kind" in tables
    # Living Aura gate (see the AURA_* block): grid boards carrying
    # the planned aura tables (or a hand-carried aura state), and
    # `cfg.aura` on. Shipped packs emit no spell_aura table today,
    # so this is False there and no aura array is ever touched.
    has_aura = bool(getattr(cfg, "aura", True)) and (
        ("spell_aura_kind" in tables and "spell_aura_ring_dmg" in tables)
        or any(key in state for key in AURA_STATE_KEYS))
    has_pools = (any(key in tables for key in BUFF_POOL_TABLES)
                 or any(key in state for key in BUFF_POOL_STATE_KEYS)
                 or any(key in state for key in TRIGGER_STATE_KEYS))
    has_punishment = (any(key in tables for key in PUNISHMENT_TABLES)
                      or "punishment_accum" in state)
    has_charge = (any(key in tables for key in CHARGE_TABLES)
                  or "charge_mod" in state)
    has_triggers = has_punishment or has_charge
    if has_triggers:
        punishment_accum = state.get("punishment_accum", jnp.zeros((batch, n)))
        punishment_cap = state.get("punishment_cap", jnp.zeros((batch, n)))
        charge_mod = state.get("charge_mod", jnp.zeros((batch, n)))
        charge_ref = state.get("charge_ref", jnp.zeros((batch, n)))
        charge_rounds = state.get("charge_rounds", jnp.zeros((batch, n)))
    if has_pools:
        resist_mod = state.get("resist_mod", jnp.zeros((batch, n, 5)))
        power_mod = state.get("power_mod", jnp.zeros((batch, n)))
        range_mod = state.get("range_mod", jnp.zeros((batch, n)))
        range_spell_mod = state.get("range_spell_mod", jnp.zeros((batch, n)))
        range_spell_ref = state.get("range_spell_ref", jnp.zeros((batch, n)))
        range_lock_ref = state.get("range_lock_ref", jnp.zeros((batch, n)))
        range_lock_val = state.get("range_lock_val", jnp.zeros((batch, n)))
        resist_rounds = state.get("resist_rounds", jnp.zeros((batch, n)))
        power_rounds = state.get("power_rounds", jnp.zeros((batch, n)))
        range_rounds = state.get("range_rounds", jnp.zeros((batch, n)))
        range_spell_rounds = state.get("range_spell_rounds", jnp.zeros((batch, n)))
        resist_source = state.get("resist_source", jnp.zeros((batch, n)))
        power_source = state.get("power_source", jnp.zeros((batch, n)))
        range_source = state.get("range_source", jnp.zeros((batch, n)))
        range_spell_source = state.get(
            "range_spell_source", jnp.zeros((batch, n)))
        _no_src = jnp.full((batch, n), -1.0, dtype=jnp.float32)
        resist_actor_src = state.get("resist_actor_src", _no_src)
        power_actor_src = state.get("power_actor_src", _no_src)
        range_actor_src = state.get("range_actor_src", _no_src)
        range_spell_actor_src = state.get("range_spell_actor_src", _no_src)
    has_mult = (any(key in tables for key in MULT_TABLES)
                or any(key in state for key in MULT_STATE_KEYS))
    if has_mult:
        # Multiplier pools, seq twin of the team entry block.
        dealt_mult = state.get(
            "dealt_mult", jnp.zeros((batch, n, 5)))
        received_mult = state.get(
            "received_mult", jnp.zeros((batch, n, 5)))
        dealt_mult_rounds = state.get(
            "dealt_mult_rounds", jnp.zeros((batch, n)))
        received_mult_rounds = state.get(
            "received_mult_rounds", jnp.zeros((batch, n)))
    # Step-entry fold (SPEC s1.4): effective power/resist are snapshotted once
    # per step from the pools as they stand at entry; pools armed during this
    # step bite from the next. No pools -> the raw arrays, bit-identical.
    if has_pools:
        power_eff = (power + power_mod[:, :, None] if power.ndim == 3
                     else power + power_mod)
        res_eff = res + resist_mod
    else:
        power_eff = power
        res_eff = res
    has_limits = any(key in tables for key in LIMIT_TABLES)
    if has_limits:
        _s_dim = tables["spell_ap"].shape[2]
        cast_turn_counts = state.get(
            "cast_turn_counts", jnp.zeros((batch, n, _s_dim)))
        cast_target_counts = state.get(
            "cast_target_counts", jnp.zeros((batch, n, _s_dim, n)))
        cast_fight_counts = state.get(
            "cast_fight_counts", jnp.zeros((batch, n, _s_dim)))
        if "cast_cooldowns" in state:
            cast_cooldowns = state["cast_cooldowns"]
        elif "spell_initial_cooldown" in tables:
            cast_cooldowns = jnp.maximum(
                jnp.asarray(tables["spell_initial_cooldown"], dtype=jnp.float32), 0.0)
        else:
            cast_cooldowns = jnp.zeros((batch, n, _s_dim))
        cast_turn_seen = state.get(
            "cast_turn_seen", jnp.zeros((batch, n), dtype=bool))
    grid = _grid_ctx(state)
    cell = grid["cell"] if grid is not None else None
    if grid is not None:
        # Positional state (created iff the spec carried `cell`, never
        # table-gated); a resumed pre-S3 grid state default-fills here.
        prev_cell = state.get("prev_cell", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)).astype(jnp.int32)
        turn_start_cell = state.get(
            "turn_start_cell", cell).astype(jnp.int32)
        carried_by = state.get("carried_by", jnp.full(
            (batch, cfg.n_actors), -1, dtype=jnp.int32)).astype(jnp.int32)
        if has_zone:
            # Zone cells (seq twin of the team default-fill above):
            # created in initial_state iff spec `cell` + zone tables.
            zones = _zones_from_state(state, batch)
        if has_aura:
            # Aura marks (see _aura_cast_apply for the tuple order);
            # a resumed state without them default-fills inactive.
            aura = (
                state.get("aura_active",
                          jnp.zeros((batch, cfg.n_actors), dtype=bool)),
                state.get("aura_radius", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_base_radius",
                          jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_anchor", jnp.full(
                    (batch, cfg.n_actors), -1, dtype=jnp.int32)),
                state.get("aura_detached",
                          jnp.zeros((batch, cfg.n_actors), dtype=bool)),
                state.get("aura_elem", jnp.zeros(
                    (batch, cfg.n_actors), dtype=jnp.int32)),
                state.get("aura_spell_slot", jnp.full(
                    (batch, cfg.n_actors), -1, dtype=jnp.int32)),
                state.get("aura_spell_id",
                          jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_stride", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_blocks", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_rounds", jnp.zeros((batch, cfg.n_actors))),
                state.get("aura_triggered", jnp.zeros(
                    (batch, cfg.n_actors, cfg.n_actors), dtype=bool)))
    has_self = any(key in tables for key in SELF_TABLES)
    # Tackle presence gate, seq twin of the team entry block.
    has_tackle = all(key in state for key in TACKLE_STATE_KEYS)
    if has_tackle:
        tackle_block = jnp.asarray(state["tackle_block"], dtype=jnp.float32)
        tackle_evade = jnp.asarray(state["tackle_evade"], dtype=jnp.float32)
        tackle_invis = state.get("invis_rounds")
    else:
        tackle_block = tackle_evade = tackle_invis = None
    move_a = actions["move"].astype(jnp.int32)
    spell_a = actions["spell"].astype(jnp.int32)
    target_a = actions["target"].astype(jnp.int32)
    dest_row_all = actions.get("dest")  # S5 raw offsets; cfg-gated below
    _dest_on_cfg = bool(getattr(cfg, "dest_cell", False)) \
        and dest_row_all is not None
    still_running = ~state["done"]

    for i in range(n):
        act = (turn_pos == i) & alive[:, i] & (team[:, i] == acting) \
            & ~actor_done[:, i] & still_running
        s = spell_a[:, i]
        f = _take_actor_spell(tables, i, jnp.minimum(s, pass_index))
        if has_pools:
            _sid = f.get("spell_id", jnp.full((batch,), -1.0))
            f["rmax_eff"] = _rmax_eff(
                f["rmax"], f["rmin"], f["range_can_boost"], _sid,
                range_mod[rows, i], range_spell_mod[rows, i],
                range_spell_ref[rows, i], range_lock_ref[rows, i],
                range_lock_val[rows, i])
            f["rmax"] = f["rmax_eff"]
        is_pass = s == pass_index
        want_move = move_a[:, i] != 1
        moved_before = moved[:, i]
        do_walk = act & ~moved_before & (want_move | ~is_pass)
        budget = jnp.where(act, mp[:, i], 0.0)
        direction = jnp.where(move_a[:, i] == 0, -1.0,
                              jnp.where(move_a[:, i] == 2, 1.0, 0.0))
        # Same pairwise walk as the team body: snap segment on the
        # caster-target pair (nearest living enemy as the pass reference,
        # the mover's scalar on legacy boards), landed delta applied to
        # every pair involving the mover.
        tgt = jnp.clip(target_a[:, i], 0, n - 1)
        pair_tgt = dist[rows, i, tgt]
        nearest_foe = jnp.min(jnp.where(
            alive & (team != team[:, i][:, None]), dist[:, i, :],
            float(cfg.max_dist)), axis=1)
        # Vector self-target: same nearest-foe reference as a pass (see the
        # team body); legacy self-casts keep pair_tgt, whose diagonal is the
        # authored scalar there.
        use_ref = is_pass | ((tgt == i) & ~dist_legacy)
        ref_dist = jnp.where(use_ref,
                             jnp.where(dist_legacy, dist[:, i, i], nearest_foe),
                             pair_tgt)
        walked = jnp.clip(pair_tgt + direction * budget, 1.0, float(cfg.max_dist))
        walked_ref = jnp.clip(ref_dist + direction * budget, 1.0, float(cfg.max_dist))
        seg_lo = jnp.minimum(pair_tgt, walked); seg_hi = jnp.maximum(pair_tgt, walked)
        land_lo = jnp.maximum(seg_lo, f["rmin"]); land_hi = jnp.minimum(seg_hi, f["rmax"])
        snap = act & do_walk & ~is_pass & (~f["ally"] | ~dist_legacy) \
            & ~((walked >= f["rmin"]) & (walked <= f["rmax"])) & (land_lo <= land_hi)
        landed_tgt = jnp.where(snap, jnp.clip(walked, land_lo, land_hi), walked)
        delta = jnp.where(act & do_walk,
                          jnp.where(use_ref, walked_ref - ref_dist,
                                    landed_tgt - pair_tgt), 0.0)
        # S5 (seq twin): decode dest against the pre-walk cell once.
        _dest_abs_i = (_dest_abs_from_raw(cell[:, i],
                                          dest_row_all[rows, i])
                       if (_dest_on_cfg and grid is not None) else None)
        _tackle_mp_spend = jnp.zeros((batch,), dtype=jnp.float32)
        _tackle_mp_keep = jnp.zeros((batch,), dtype=bool)
        if grid is not None:
            # Carried holders do not walk (team twin); a landed walk stamps
            # prev_cell with the pre-walk cell, carried actors follow.
            _old_i_cell = cell[:, i]
            _walk_act = act & do_walk & (carried_by[:, i] < 0)
            (new_cell, grid_dist, _tackle_ap_loss, _tackle_mp_spend,
             _tackle_mp_keep) = _grid_move(
                grid, cell, dist, i, tgt, alive, team, direction, budget,
                _walk_act, _walk_act & ~is_pass,
                use_ref, f, cfg, carried_by=carried_by,
                dest_cell=_dest_abs_i, tackle_block=tackle_block,
                tackle_evade=tackle_evade, ap_now=ap[:, i],
                invis_rounds=invis_rounds,
                # Seq twin: the micro-step's only actor walks before any
                # cast can update `state_id`, so the carried snapshot IS
                # current here (and reading `state` directly keeps the
                # gate live on boards whose state channel was injected
                # without STATE tables, where the local stays undefined).
                actor_state=state.get("state_id"))
            cell = jnp.where(grid["row_valid"][:, None], new_cell, cell)
            if has_tackle:
                # Tackle AP loss of the walk just taken, seq twin of
                # the team site: deducted before this micro-step's cast.
                ap = at(ap)[:, i].set(jnp.where(
                    _walk_act, jnp.maximum(ap[:, i] - _tackle_ap_loss, 0.0),
                    ap[:, i]))
            _walked = (grid["row_valid"] & _walk_act
                       & (cell[rows, i] != _old_i_cell))
            prev_cell = at(prev_cell)[rows, i].set(
                jnp.where(_walked, _old_i_cell, prev_cell[rows, i]))
            _pre_sync = cell
            cell = _grid_sync_carried(cell, carried_by)
            if has_zone:
                # Trap on walk landing only (seq twin of the team
                # hook): final cell, cell-changed walks only;
                # bombs displacement-only (U2 unchanged).
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                if has_contrat:
                    _ct_pre_hp = hp[rows, i]
                    _ct_owner = zones[1][rows, jnp.clip(
                        cell[rows, i], 0, _ZONE_CELLS - 1)]
                hp, _zone_shield, zones = _zone_trap_fire(
                    hp, shield if has_shield else None, zones, i,
                    cell[:, i], _walked, team, power_eff, res_eff,
                    grid=grid, allow_bombs=False,
                    contrat_source=contrat_source if has_contrat else None,
                    contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
                if has_contrat:
                    # Walk-into-trap kill credit, seq twin of the team
                    # site (owner team of the pre-fire cell).
                    (hp, ap_mod, mod_rounds, contrat_source,
                     contrat_rounds,
                     contractueur_target) = _contrat_on_death(
                         hp, ap_mod, mod_rounds, contrat_source,
                         contrat_rounds, contractueur_target, team,
                         rows, i,
                         team[rows, jnp.clip(_ct_owner, 0,
                                             team.shape[1] - 1)],
                         _ct_pre_hp > 0.0)
                # G9 seq twin: sync-delta rider landings fire on the rider.
                _rider_land = ((cell != _pre_sync)
                               & grid["row_valid"][:, None]
                               & (carried_by >= 0)
                               & (jnp.arange(cell.shape[1])[None, :] != i))
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                hp, _zone_shield, zones = _zone_trap_landings(
                    hp, shield if has_shield else None, zones, cell,
                    _rider_land, team, power_eff, res_eff, grid=grid,
                    contrat_source=contrat_source if has_contrat else None,
                    contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
                alive = hp > 0.0
                act = act & (hp[:, i] > 0.0)
            if has_aura:
                # Aura landing sweep (walk landing, both twins): the
                # mover entering an aura, or a source carrying its
                # aura onto a victim, pays here; the once-set gates
                # re-pays within the source-turn. Candidates are the
                # actors this walk actually moved (the mover, riders
                # the sync carried) -- plus every victim when the
                # mover is an aura source that walked (its aura was
                # carried onto them). Hold/no-change walks sweep
                # nobody.
                _aura_cand = grid["row_valid"][:, None] & (hp > 0.0)
                _moved = jnp.zeros_like(_aura_cand)
                _moved = at(_moved)[rows, i].set(_walked)
                _moved = _moved | ((cell != _pre_sync)
                                   & grid["row_valid"][:, None])
                _aura_cand = _aura_cand & (_moved | (
                    aura[0][:, i][:, None] & _walked[:, None]))
                hp, _aura_shield, aura, _aer = _aura_fire(
                    hp, shield if has_shield else None, aura, grid, cell,
                    team, _aura_cand,
                    power_eff, res_eff,
                    _eff_max(max_hp, eroded) if has_erosion else max_hp,
                    tables, eroded=eroded if has_erosion else None,
                    erosion_bonus=(erosion_bonus if has_erosion else None),
                    contrat_source=(contrat_source if has_contrat else None),
                    contrat_rounds=(contrat_rounds if has_contrat else None),
                    heals_flat=(heals_flat_state if has_heals_flat else None),
                    res_base=res)
                if has_erosion:
                    eroded = _aer
                if has_shield:
                    shield = _aura_shield
                alive = hp > 0.0
                act = act & (hp[:, i] > 0.0)
            dist = jnp.where(grid["row_valid"][:, None, None],
                             _grid_recompute_dist(grid, cell, dist, cfg), dist)
            dist = _apply_move_delta(
                dist, i, jnp.where(grid["row_valid"], 0.0, delta),
                act & do_walk, dist_legacy, cfg)
        else:
            dist = _apply_move_delta(dist, i, delta, act & do_walk, dist_legacy, cfg)
        moved = at(moved)[:, i].set(jnp.where(do_walk, True, moved[:, i]))
        # MP spend, seq twin of the team site: tackled departures /
        # rejections book MP_loss + achieved (rejection: 0, bar kept);
        # everything else keeps the legacy whole-bar spend. The
        # pre-spend MP capture mirrors the team site's MP-ratio source
        # (w52-fix-pricing; see there).
        _mp_cast_pre = mp[:, i]
        mp = at(mp)[:, i].set(jnp.where(
            do_walk, jnp.where(_tackle_mp_keep,
                               jnp.maximum(mp[:, i] - _tackle_mp_spend, 0.0),
                               0.0), mp[:, i]))
        _mp_ratio_cast = (_mp_ratio(
            jnp.where(_tackle_mp_keep, mp[:, i], _mp_cast_pre),
            jnp.maximum(state["mp_max"][:, i] + mp_mod[rows, i], 0.0))
            if has_mp_based else None)

        tgt_team = _gather_target(team, tgt)
        same_side = tgt_team == team[:, i]
        team_ok = jnp.where(f["ally"], same_side, ~same_side)
        in_range = (dist[rows, i, tgt] >= f["rmin"]) & (dist[rows, i, tgt] <= f["rmax"])
        range_ok = jnp.where(f["ally"] & dist_legacy, jnp.ones_like(in_range), in_range)
        if grid is not None:
            tgt_cell = cell[rows, tgt]
            g_ok = _grid_legality(grid, grid["arena"], cell[:, i], tgt_cell,
                                  f["rmin"], f["rmax"], f, cell=cell,
                                  alive=alive, caster_idx=i, target_idx=tgt,
                                  invis_to=_invis_to(invis_rounds, team, i))
            g_applies = (grid["row_valid"] & (cell[:, i] >= 0)
                         & (tgt_cell >= 0))
            range_ok = jnp.where(g_applies, g_ok, range_ok)
        resist = _element_resist(res_eff, tgt, f["element"])
        # Touch erosion booking (w49-erosiontouch): BASE (equipment)
        # resist twin of the payout resist -- raw `res` state only,
        # spell-granted `resist_mod` excluded. `damage_base` below
        # mirrors every payout factor (power, dealt/received mults,
        # Contrat) with only this resist source swapped.
        resist_base = _element_resist(res, tgt, f["element"])
        _cmult = (_contrat_mult(contrat_source, contrat_rounds, team,
                                rows, tgt, i)
                  if has_contrat else None)
        # Same per-element picks as the legacy body: spell element for
        # damage/ticks (neutral -> earth), fire slot for heals.
        spell_power = _power_for(power_eff, i, f["element"])
        if f.get("heal_elem") is not None:
            # Seq twin of the team body's routed-heal slot pick (HoT arms
            # below read the same reassigned `heal_power`).
            heal_power = _heal_routed_power(power_eff[:, i], f["heal_elem"])
        else:
            # Legacy element-routed heal, seq twin (w52-healshield):
            # route by the spell's own element column (see team site).
            heal_power = _heal_routed_power(power_eff[:, i], f["element"])
        # NO_BOOST (w52-fix-pricing): a flagged cast prices its MAIN
        # damage line at power 0 with the regime fixed flat zeroed
        # (client :87072/:87088 + `d` :86720; see NO_BOOST_TABLES).
        # `dmg_power`/`fixed_row` feed only the main scalar/vec lines
        # below -- DOT ticks keep `spell_power`, and the best/MP
        # components keep their own (non-NO_BOOST) effect power.
        dmg_power = spell_power
        fixed_row = fixed_flat_state[:, i] if has_fixed_flat else None
        dmg_power_elems = _power_for_elems(power_eff, i)
        if has_no_boost and f.get("no_boost") is not None:
            _nb = f["no_boost"] > 0.0
            dmg_power = jnp.where(_nb, 0.0, dmg_power)
            dmg_power_elems = jnp.where(_nb[:, None], 0.0, dmg_power_elems)
            if fixed_row is not None:
                fixed_row = jnp.where(_nb, 0.0, fixed_row)
        _charge_amt = jnp.zeros((batch,))
        if has_charge:
            # 293 charge, seq twin of the team pricing (see there); the
            # spell id reads f directly (cast_spell_id is stamped below).
            _csp = f.get("spell_id", jnp.full((batch,), -1.0))
            _charge_live = (((charge_rounds[rows, i] > 0.0)
                             | (charge_rounds[rows, i] < 0.0))
                            & (charge_ref[rows, i] == _csp)
                            & (_csp > 0.0)
                            & (charge_mod[rows, i] > 0.0))
            _charge_amt = jnp.where(_charge_live, charge_mod[rows, i], 0.0)
        # 781/782 roll clamp, mirroring the team body: bounds come from
        # spell_dmg_min/max, maximize wins, and the clamped base prices
        # only the scalar path (a nonzero per-element vector prices its
        # own elements; a zero vector falls back to the clamped scalar).
        base_dmg = f["damage"] + _charge_amt
        if has_timer_family:
            dmin = f.get("dmg_min", base_dmg)
            dmax = f.get("dmg_max", base_dmg)
            caster_min = clamp_min_rounds[rows, i] > 0.0
            target_max = clamp_max_rounds[rows, tgt] > 0.0
            base_dmg = jnp.where(caster_min, dmin, base_dmg)
            base_dmg = jnp.where(target_max, dmax, base_dmg)
        # Client damage order (w49-damageorder), seq twin of the team
        # site: S1 floor, flat pre-resist, player cap, S6 truncation.
        tgt_player = _gather_target(team, tgt) == 0
        flat_vec = None if flat_red is None else _gather_target(flat_red, tgt)
        flat_scalar = (0.0 if flat_red is None else _element_resist(
            flat_red, tgt, f["element"]))
        _epct = _spct = None
        if has_mult:
            _epct, _spct = _mult_factors(dealt_mult, received_mult, dist,
                                         rows, i, tgt)
        scalar_damage = _price_damage(
            base_dmg, dmg_power, resist, flat_scalar, tgt_player,
            mult_pct=_epct, fixed=fixed_row)
        scalar_damage_base = _price_damage(base_dmg, dmg_power,
                                           resist_base, flat_scalar,
                                           tgt_player, mult_pct=_epct,
                                           fixed=fixed_row)
        if getattr(cfg, "stochastic_damage", False) and key is not None \
                and "spell_dmg_min" in tables and jax is not None:
            _idx = jnp.minimum(s, tables["spell_dmg_min"].shape[2] - 1)
            _dmin = tables["spell_dmg_min"][rows, i, _idx]
            _dmax = tables["spell_dmg_max"][rows, i, _idx]
            key, k_dmg = jax.random.split(key)
            _roll = jnp.minimum(
                jnp.floor(_dmin + jax.random.uniform(k_dmg, (batch,)) * (_dmax - _dmin + 1.0)),
                _dmax)
            damage = _price_damage(
                _roll, dmg_power, resist, flat_scalar, tgt_player,
                mult_pct=_epct, fixed=fixed_row)
            damage_base = _price_damage(_roll, dmg_power, resist_base,
                                        flat_scalar, tgt_player,
                                        mult_pct=_epct, fixed=fixed_row)
        elif f["damage_elem"] is not None:
            # Same per-element pricing as the legacy body, including the
            # zero-vector scalar fallback. The stochastic branch above
            # keeps the scalar summed-bounds roll at the dominant element
            # (one roll cannot price five elements); that residual is
            # unchanged from the dominant-only bounds.
            # 293 charge at base, seq twin of the team path: points join
            # the dominant-element slot before staged pricing (scalar
            # fallback carries them in base_dmg); exactly once either way.
            _dmg_elem = f["damage_elem"]
            if has_charge:
                _ce = jnp.clip(f["element"].astype(jnp.int32), 0, 4)
                _dmg_elem = _dmg_elem + ((jnp.arange(5)[None, :] == _ce[:, None])
                                         .astype(_dmg_elem.dtype)
                                         * _charge_amt[:, None])
            damage = _vec_or_scalar(
                _elem_total(_dmg_elem, dmg_power_elems,
                            _gather_target(res_eff, tgt), flat_vec, tgt_player,
                            mult_pct=_epct,
                            flat=fixed_row),
                scalar_damage, f["damage_elem"])
            damage_base = _vec_or_scalar(
                _elem_total(_dmg_elem, dmg_power_elems,
                            _gather_target(res, tgt), flat_vec, tgt_player,
                            mult_pct=_epct,
                            flat=fixed_row),
                scalar_damage_base, f["damage_elem"])
        else:
            damage = scalar_damage
            damage_base = scalar_damage_base
        if has_best and f.get("best_damage") is not None:
            # Seq twin of the team body's 1200 component (added after the
            # stochastic/scalar/vector pick, so a stochastic roll keeps
            # its summed-bounds residual and the best component still
            # prices at the argmax element's EV). Staged pricing and
            # base-resist twin mirror the team body exactly.
            _best_flat = flat_vec if flat_vec is not None else 0.0
            damage = damage + _best_damage(
                f["best_damage"], power_eff[:, i],
                _gather_target(res_eff, tgt), _best_flat, tgt_player,
                mult_pct=_epct)
            damage_base = damage_base + _best_damage(
                f["best_damage"], power_eff[:, i],
                _gather_target(res, tgt), _best_flat, tgt_player,
                mult_pct=_epct)
        if has_mp_based and f.get("mp_damage") is not None:
            # MP-based component (1012-1016, w52-fix-pricing): priced
            # apart at its own effect element through `_price_mp_damage`
            # (R after resist, before trunc -- client :87160-63) and
            # added BEFORE the received/contrat floors below, like the
            # 1200 component. The base-resist twin mirrors it for the
            # (now erosion-unused) `damage_base` bookkeeping path.
            _mp_elem = f["mp_damage_elem"].astype(jnp.int32)
            _mp_flat = (0.0 if flat_red is None else _element_resist(
                flat_red, tgt, _mp_elem))
            _mp_pwr = _power_for(power_eff, i, _mp_elem)
            damage = damage + _price_mp_damage(
                f["mp_damage"], _mp_pwr,
                _element_resist(res_eff, tgt, _mp_elem), _mp_flat,
                tgt_player, _mp_ratio_cast, mult_pct=_epct)
            damage_base = damage_base + _price_mp_damage(
                f["mp_damage"], _mp_pwr,
                _element_resist(res, tgt, _mp_elem), _mp_flat,
                tgt_player, _mp_ratio_cast, mult_pct=_epct)
        if _spct is not None:
            damage = jnp.floor(damage * _spct / 100.0)
            damage_base = jnp.floor(damage_base * _spct / 100.0)
        if _cmult is not None:
            # Contrat x1.05, post-resist (effect 2814; see CONTRAT_*):
            # floored once after the per-element floors, the client's
            # applyMultiplier-then-truncate order.
            damage = jnp.floor(damage * _cmult / 100.0)
            damage_base = jnp.floor(damage_base * _cmult / 100.0)
        heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
        if has_heal_route and f.get("heal_elem") is not None:
            _eff_tgt = (_eff_max(_gather_target(max_hp, tgt),
                                 _gather_target(eroded, tgt))
                        if has_erosion else _gather_target(max_hp, tgt))
            heal = _routed_heal(f["heal"], power_eff[:, i], f["heal_elem"],
                                f["heal_bonus"], f["heal_pct"], _eff_tgt)
        if f.get("heal_dispatch_pct") is not None:
            # Effect 90 (w52-fix-pricing), seq twin of the team site:
            # pct% of the CASTER's current HP (:86592/:86857).
            heal = heal + jnp.floor(f["heal_dispatch_pct"]
                                    * jnp.maximum(hp[rows, i], 0.0) / 100.0)
        if has_heals_flat and not (
                has_heal_route and f.get("heal_elem") is not None
                and f.get("heal_bonus") is not None):
            # SINGLE-PAY (w52-fix-pricing), seq twin of the team site:
            # see `_rule_cast` / the team heal block.
            heal = heal + jnp.where(f["heal"] > 0.0,
                                    heals_flat_state[:, i], 0.0)
        # Steal heal-back channel, mirroring the team body: priced on
        # spell_steal_element (power and resist), paid once below.
        steal_comp = f.get("steal_damage", jnp.zeros_like(damage)) if has_timer_family else jnp.zeros_like(damage)
        steal_power = _power_for(power_eff, i, f["steal_element"])
        steal_resist = _element_resist(res_eff, tgt, f["steal_element"])
        steal_flat = (0.0 if flat_red is None else _element_resist(
            flat_red, tgt, f["steal_element"]))
        if f.get("steal_no_boost") is not None:
            # Steal 82 (w52-fix-pricing): the only STEALING id in
            # NO_BOOST -- its heal-back ignores caster stats exactly
            # like its damage line (client :87072 fires in both
            # `_computeDamage` calls, :86817/:86825-27). 91-95/1207
            # keep full power through the same `_price_steal`.
            steal_power = jnp.where(f["steal_no_boost"] > 0.0, 0.0,
                                    steal_power)
        steal_heal = _price_steal(steal_comp, steal_power, steal_resist,
                                  steal_flat, tgt_player)
        if has_self:
            # Same inverted-exec pricing as the team body: power from the
            # target (exec caster) row, resistance from the caster's own.
            tgt_power = _gather_target(power_eff, tgt)
            self_player = team[:, i] == 0
            if f["self_damage_elem"] is not None:
                self_damage = _elem_total(
                    f["self_damage_elem"], _power_row_elems(tgt_power),
                    res_eff[:, i],
                    None if flat_red is None else flat_red[:, i], self_player)
                self_damage_base = _elem_total(
                    f["self_damage_elem"], _power_row_elems(tgt_power),
                    res[:, i],
                    None if flat_red is None else flat_red[:, i], self_player)
            else:
                self_resist = _element_resist(
                    res_eff, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32))
                self_flat = (0.0 if flat_red is None else _element_resist(
                    flat_red, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32)))
                self_resist_base = _element_resist(
                    res, jnp.full((batch,), i, dtype=jnp.int32),
                    jnp.zeros((batch,), dtype=jnp.int32))
                tgt_elem0_power = _power_row_pick(
                    tgt_power, jnp.zeros((batch,), dtype=jnp.int32))
                self_damage = _price_damage(f["self_damage"], tgt_elem0_power,
                                            self_resist, self_flat, self_player)
                self_damage_base = _price_damage(
                    f["self_damage"], tgt_elem0_power,
                    self_resist_base, self_flat, self_player)
            # Element-routed self-heal, seq twin (w52-healshield).
            tgt_heal_power = _heal_routed_power(tgt_power, f["element"])
            self_heal = jnp.floor(f["self_heal"] * (100.0 + tgt_heal_power) / 100.0)
            if has_heals_flat:
                self_heal = self_heal + jnp.where(
                    f["self_heal"] > 0.0,
                    _gather_target(heals_flat_state, tgt), 0.0)
        tgt_alive = _gather_target(alive, tgt)
        cast_spell_id = f.get("spell_id", jnp.full((batch,), -1.0))
        legal = act & ~is_pass & (ap[:, i] >= f["ap"]) & tgt_alive & team_ok & range_ok
        if has_limits:
            _s_idx = jnp.minimum(s, tables["spell_ap"].shape[2] - 1)
            legal = legal & _limit_ok(f, cast_turn_counts, cast_target_counts,
                                      cast_fight_counts, cast_cooldowns,
                                      rows, i, _s_idx, tgt)
        if has_timer_family:
            # 1044 immunity gate, mirroring the team body.
            immune_match = (immunity_rounds[rows, tgt] > 0.0) & (immunity_spell_id[rows, tgt] == cast_spell_id) & (cast_spell_id >= 0.0)
            legal = legal & ~immune_match
        if has_invis:
            # Invisibility gate, mirroring the team body: enemy-targeted
            # casts on a target invisible to this caster fizzle.
            _inv_tgt = ((invis_rounds[rows, tgt] != 0.0)
                        & (team[rows, tgt] != team[rows, i]))
            legal = legal & ~(~f["ally"] & _inv_tgt)
        landed = legal & ~f["ally"]
        if has_splash:
            # Seq twin of the team splash capture: pre-branch fighter
            # HP + shield standing on the target.
            _splash_hp_pre = hp[rows, tgt]
            _splash_sh_pre = shield[rows, tgt]
        # Nominal damage this cast for the punishment trigger, seq twin
        # of the team capture (see there).
        _nominal = jnp.zeros((batch,))
        _hp_pre_tgt = _gather_target(hp, tgt)
        _sh_pre_tgt = (_gather_target(shield, tgt) if has_shield
                       else _hp_pre_tgt)
        if has_rules:
            out = _rule_cast(hp, max_hp, team, alive, dist, dist_legacy, power_eff[:, i], res_eff,
                             state["round"], acting, rule_kind, rule_p1, rule_p2,
                             rule_p3, rule_window, res_strip, strip_rounds,
                             boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
                             pool_bodies, pool_cap, i, tgt, f, legal, has_summons,
                             shield if has_shield else None,
                             eroded=eroded if has_erosion else None,
                             erosion_bonus=(erosion_bonus if has_erosion
                                            else None), contrat_mult=_cmult,
                             flat_red=flat_red,
                             dealt_mult_pct=_epct,
                             received_mult_pct=_spct,
                             caster_heals_flat=(heals_flat_state[:, i]
                                                if has_heals_flat else None),
                             caster_fixed_flat=(fixed_flat_state[:, i]
                                                if has_fixed_flat else None),
                             res_base=res,
                             mp_ratio=_mp_ratio_cast)
            hp = out["hp"]; rule_window = out["rule_window"]
            if has_erosion:
                eroded = out["eroded"]
            res_strip = out["res_strip"]; strip_rounds = out["strip_rounds"]
            boss_dmg_taken = out["boss_dmg_taken"]; elem_mask = out["elem_mask"]
            pool_hp = out["pool_hp"]; pool_dmg = out["pool_dmg"]
            if has_shield:
                shield = out["shield"]
            if has_summons:
                pool_bodies = out["pool_bodies"]
            _nominal = jnp.where(
                landed,
                jnp.maximum(_hp_pre_tgt - _gather_target(hp, tgt)
                            + (_sh_pre_tgt - _gather_target(shield, tgt)
                               if has_shield else 0.0), 0.0),
                0.0)
        else:
            hit = jnp.where(legal & ~f["ally"], jnp.maximum(damage, 0.0), 0.0)
            _nominal = hit
            mend = jnp.where(legal & f["ally"], heal, 0.0)
            pool_absorb = jnp.zeros_like(hit)
            if has_summons:
                # Owner-only absorb, seq twin of the team no-rules site.
                standing = jnp.where(hp[rows, tgt] > 0.0,
                                     _gather_target(pool_hp, tgt), 0.0)
                striking = _gather_target(pool_dmg, tgt)
                absorb = jnp.minimum(hit, standing)
                pool_absorb = absorb
                hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
                pool_hp = at(pool_hp)[rows, tgt].add(-absorb)
                pool_dmg = at(pool_dmg)[rows, tgt].set(
                    striking * ((standing - absorb) / jnp.maximum(standing, 1.0)))
            else:
                hp = at(hp)[rows, tgt].add(mend - hit)
            shield_abs = jnp.zeros_like(hit)
            if has_shield:
                s_stand = _gather_target(shield, tgt)
                s_abs = jnp.minimum(jnp.maximum(hit - pool_absorb, 0.0), s_stand)
                shield_abs = s_abs
                hp = at(hp)[rows, tgt].add(s_abs)
                shield = at(shield)[rows, tgt].set(s_stand - s_abs)
            if has_erosion:
                # Seq twin of the team cast-site erosion: client booking
                # point (post-pool, pre-shield), mend capped at eff.
                # w52-fix-pricing: the effective-resist loss actually
                # booked (`hit`), not the w49 base-resist twin.
                eroded = _erode_at(eroded, erosion_bonus, rows, tgt,
                                   jnp.maximum(hit - pool_absorb, 0.0))
                hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
        if has_splash:
            # Seq twin of the team Shield Splash payment: pct% of the
            # fighter-bound fall across the branch above, granted to
            # the caster's shield pool once per landed cast.
            _splash_dealt = (jnp.maximum(_splash_hp_pre - hp[rows, tgt], 0.0)
                             + jnp.maximum(_splash_sh_pre - shield[rows, tgt], 0.0))
            _splash_gain = jnp.where(
                landed & (f["splash_pct"] > 0.0),
                jnp.floor(_splash_dealt * f["splash_pct"] / 100.0), 0.0)
            shield = at(shield)[rows, i].add(_splash_gain)
        if has_timer_family:
            # Steal heal-back, paid exactly ONCE per landed hostile cast,
            # after the rules/no-rules damage branches merge (mirrors team).
            steal_mend = jnp.where(landed, steal_heal, 0.0)
            hp = at(hp)[rows, i].set(
                jnp.minimum(
                    (jnp.maximum(max_hp[rows, i] - eroded[rows, i], 1.0)
                     if has_erosion else max_hp[rows, i]),
                    hp[rows, i] + steal_mend))
        if has_self:
            self_hit = jnp.where(legal, jnp.maximum(self_damage, 0.0), 0.0)
            self_mend = jnp.where(legal, jnp.maximum(self_heal, 0.0), 0.0)
            hp = at(hp)[:, i].add(self_mend - self_hit)
            if has_erosion:
                # Seq twin of the team self-hit erosion + ceiling cap.
                eroded = _erode_at(
                    eroded, erosion_bonus, rows, i,
                    jnp.where(legal, jnp.maximum(self_damage, 0.0), 0.0))
                hp = at(hp)[:, i].set(jnp.minimum(
                    hp[:, i],
                    jnp.maximum(max_hp[rows, i] - eroded[rows, i], 1.0)))
        if has_parry:
            # Triggered parry, seq twin (see the team site).
            (ap, mp, ap_mod, mp_mod,
             mod_rounds) = _parry_on_hit(
                ap, mp, ap_mod, mp_mod, mod_rounds,
                parry_ap, parry_mp, parry_rounds, parry_duration,
                parry_mask,
                rows, i, tgt, landed, damage, f["element"])
        if has_punishment and has_pools:
            # 788-power accrual, seq twin of the team gain (see there).
            _p_rounds = power_rounds[rows, tgt]
            _p_active = (landed & (punishment_cap[rows, tgt] > 0.0)
                         & ((_p_rounds > 0.0) | (_p_rounds < 0.0)))
            _new_accum, _p_delta = _trigger_gain(
                punishment_accum[rows, tgt], punishment_cap[rows, tgt],
                _nominal, _p_active)
            punishment_accum = at(punishment_accum)[rows, tgt].set(_new_accum)
            power_mod = at(power_mod)[rows, tgt].add(_p_delta)
        if has_dot:
            armed = landed & (f["triggered_start_of_turn"] > 0.0) & (f["duration"] > 0.0)
            dot_rounds = at(dot_rounds)[rows, tgt].set(
                jnp.where(armed, f["duration"], dot_rounds[rows, tgt]))
            scalar_tick = _price_damage(f["triggered_start_of_turn"],
                                        spell_power, resist, flat_scalar,
                                        tgt_player)
            if has_dot_elem and f["triggered_start_of_turn_elem"] is not None:
                tick_vec = _elem_priced(f["triggered_start_of_turn_elem"],
                                        _power_for_elems(power_eff, i),
                                        _gather_target(res_eff, tgt),
                                        flat_vec, tgt_player)
                tick = _vec_or_scalar(jnp.sum(tick_vec, axis=1), scalar_tick,
                                      f["triggered_start_of_turn_elem"])
                dot_damage_elem = at(dot_damage_elem)[rows, tgt].set(
                    jnp.where(armed[:, None], tick_vec,
                              dot_damage_elem[rows, tgt]))
            else:
                tick = scalar_tick
            dot_damage = at(dot_damage)[rows, tgt].set(
                jnp.where(armed, tick, dot_damage[rows, tgt]))
            if has_timer_family:
                dot_source = at(dot_source)[rows, tgt].set(
                    jnp.where(armed, cast_spell_id, dot_source[rows, tgt]))
        if has_dot_eot:
            armed_eot = landed & (f["triggered_end_of_turn"] > 0.0) & (f["duration"] > 0.0)
            dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(
                jnp.where(armed_eot, f["duration"], dot_eot_rounds[rows, tgt]))
            scalar_tick_eot = _price_damage(f["triggered_end_of_turn"],
                                            spell_power, resist, flat_scalar,
                                            tgt_player)
            if has_dot_eot_elem and f["triggered_end_of_turn_elem"] is not None:
                tick_vec_eot = _elem_priced(
                    f["triggered_end_of_turn_elem"],
                    _power_for_elems(power_eff, i), _gather_target(res_eff, tgt),
                    flat_vec, tgt_player)
                tick_eot = _vec_or_scalar(
                    jnp.sum(tick_vec_eot, axis=1), scalar_tick_eot,
                    f["triggered_end_of_turn_elem"])
                dot_eot_damage_elem = at(dot_eot_damage_elem)[rows, tgt].set(
                    jnp.where(armed_eot[:, None], tick_vec_eot,
                              dot_eot_damage_elem[rows, tgt]))
            else:
                tick_eot = scalar_tick_eot
            dot_eot_damage = at(dot_eot_damage)[rows, tgt].set(
                jnp.where(armed_eot, tick_eot, dot_eot_damage[rows, tgt]))
            if has_timer_family:
                dot_eot_source = at(dot_eot_source)[rows, tgt].set(
                    jnp.where(armed_eot, cast_spell_id, dot_eot_source[rows, tgt]))
        if has_state:
            # Same remove-then-add bookkeeping as the legacy body: matching-id
            # 951 clears, a non-matching one is a no-op, a 950 overwrites the
            # one slot, and duration 0 stores nothing (-1 verbatim).
            rem = (landed & (f["state_remove"] > 0.0)
                   & (state_id[rows, tgt] == f["state_remove"]))
            state_id = at(state_id)[rows, tgt].set(
                jnp.where(rem, 0.0, state_id[rows, tgt]))
            state_rounds = at(state_rounds)[rows, tgt].set(
                jnp.where(rem, 0.0, state_rounds[rows, tgt]))
            if has_timer_family:
                state_source = at(state_source)[rows, tgt].set(
                    jnp.where(rem, 0.0, state_source[rows, tgt]))
            add = (landed & (f["state_add"] > 0.0)
                   & (f["state_duration"] != 0.0))
            state_id = at(state_id)[rows, tgt].set(
                jnp.where(add, f["state_add"], state_id[rows, tgt]))
            state_rounds = at(state_rounds)[rows, tgt].set(
                jnp.where(add, f["state_duration"], state_rounds[rows, tgt]))
            if has_timer_family:
                state_source = at(state_source)[rows, tgt].set(
                    jnp.where(add, cast_spell_id, state_source[rows, tgt]))
        if has_shield:
            # Same add-to-recipient rule as the legacy body (ally -> target,
            # hostile -> caster; masks are caster-side for shield effects).
            recip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
            gained = legal & (f["shield"] > 0.0)
            shield = at(shield)[rows, recip].add(
                jnp.where(gained, f["shield"], 0.0))
            if has_shield_expiry:
                # Seq twin of the team shield-timer arm (see there).
                _sdur = (f["buff_duration"] if f["buff_duration"] is not None
                         else f["duration"])
                _sdur = jnp.where(_sdur == 0.0, f["duration"], _sdur)
                shield_rounds = at(shield_rounds)[rows, recip].set(
                    jnp.where(gained & (_sdur == 0.0), -1.0,
                              _pool_rounds_after(shield_rounds[rows, recip],
                                                 gained & (_sdur != 0.0),
                                                 _sdur)))
                if has_shield_grants:
                    # Per-grant record, seq twin (w52-healshield).
                    (shield_grants, shield_grant_rounds,
                     shield_grant_src) = _shield_grant_arm(
                         shield_grants, shield_grant_rounds,
                         shield_grant_src,
                         rows, recip, i, f["shield"], _sdur, gained)
        if has_erosion and has_erosion_tables:
            # Seq twin of the team 776 arm: percent points ADD on the
            # target, max-rounds refresh, after this cast's own hit.
            _edur = (f["erosion_duration"]
                     if "spell_erosion_duration" in tables
                     else f["duration"])
            _earm = legal & (f["erosion_pct"] > 0.0)
            erosion_bonus = at(erosion_bonus)[rows, tgt].add(
                jnp.where(_earm, f["erosion_pct"], 0.0))
            erosion_rounds = at(erosion_rounds)[rows, tgt].set(
                _pool_rounds_after(erosion_rounds[rows, tgt], _earm, _edur))
            erosion_actor_src = at(erosion_actor_src)[rows, tgt].set(
                jnp.where(_earm, float(i), erosion_actor_src[rows, tgt]))
        if has_eroded:
            # Seq twin of the team eroded-HP payment: pct% of the
            # post-direct-hit erosion_total through the row element's
            # resistance, pool/shield absorbed like the direct hit,
            # then eroded at the pre-shield booking point.
            _epay_res = _cap_player_resist(
                _element_resist(res_eff, tgt, f["eroded_elem"]),
                _gather_target(team, tgt) == 0)
            _epay_flat = (0.0 if flat_red is None else _element_resist(
                flat_red, tgt, f["eroded_elem"]))
            # w49-damageorder staging, seq twin of the team eroded block.
            _epay_nom = _dmg_final(
                _dmg_powered(_gather_target(eroded, tgt)
                             * f["eroded_pct"] / 100.0, 0.0),
                _epay_flat, _epay_res)
            _epay = jnp.where(landed & (f["eroded_pct"] > 0.0),
                              jnp.maximum(_epay_nom, 0.0), 0.0)
            # w52-fix-pricing, seq twin of the team site: book the
            # payout actually booked (`_epay`), no base-resist twin.
            _epool_abs = jnp.zeros_like(_epay)
            if has_summons:
                _estand = jnp.where(hp[rows, tgt] > 0.0,
                                    _gather_target(pool_hp, tgt), 0.0)
                _estrike = _gather_target(pool_dmg, tgt)
                _epool_abs = jnp.minimum(_epay, _estand)
                hp = at(hp)[rows, tgt].add(-(_epay - _epool_abs))
                pool_hp = at(pool_hp)[rows, tgt].add(-_epool_abs)
                pool_dmg = at(pool_dmg)[rows, tgt].set(
                    _estrike * ((_estand - _epool_abs)
                                / jnp.maximum(_estand, 1.0)))
            else:
                hp = at(hp)[rows, tgt].add(-_epay)
            if has_shield:
                _es_stand = _gather_target(shield, tgt)
                _es_abs = jnp.minimum(
                    jnp.maximum(_epay - _epool_abs, 0.0), _es_stand)
                hp = at(hp)[rows, tgt].add(_es_abs)
                shield = at(shield)[rows, tgt].set(_es_stand - _es_abs)
            eroded = _erode_at(eroded, erosion_bonus, rows, tgt,
                               jnp.maximum(_epay - _epool_abs, 0.0))
            hp = _cap_at_eff(hp, max_hp, eroded, rows, tgt)
        if has_parry:
            # Parry pool arm, seq twin of the team site.
            _pdur = (f["parry_duration"]
                     if "spell_parry_duration" in tables
                     else f["duration"])
            _pdur = jnp.where(_pdur == 0.0, f["duration"], _pdur)
            (parry_ap, parry_mp, parry_rounds, parry_duration,
             parry_mask, parry_stand_ap, parry_stand_mp,
             parry_stand_rounds) = _parry_arm(
                parry_ap, parry_mp, parry_rounds, parry_duration,
                parry_mask, parry_stand_ap, parry_stand_mp,
                parry_stand_rounds,
                rows, tgt, legal, f["parry_ap"], f["parry_mp"],
                _pdur, f["parry_trigger_mask"])
        if has_invis:
            # Seq twin of the team 150 arm: column route verbatim
            # (-1 permanent), else the state_add == 150 route with
            # spell_state_duration falling back to spell_duration;
            # legal-keyed on the cast target, level recorded as 1.
            if f["invis_duration"] is not None:
                _idur = f["invis_duration"]
                _iarm = legal & (_idur != 0.0)
            else:
                _idur = jnp.where(f["state_duration"] != 0.0,
                                   f["state_duration"], f["duration"])
                _iarm = legal & (f["state_add"] == 150.0) & (_idur != 0.0)
            invis_rounds = at(invis_rounds)[rows, tgt].set(
                _pool_rounds_after(invis_rounds[rows, tgt], _iarm, _idur))
            invis_level = at(invis_level)[rows, tgt].set(
                jnp.where(_iarm, 1.0, invis_level[rows, tgt]))
        if has_pools:
            # Buff/range pools arm beside shield on the shield recipient
            # (ally -> target, hostile -> caster): ADD + max-rounds, -1
            # permanent. Caster range delta is the pinned exception:
            # positive to the caster, negative to the target. Per-spell
            # 281/294 overwrites its one slot on the shield recipient;
            # steal 320 moves range victim -> caster; the 282/2995 lock
            # sets ref/val on the caster, last-wins, no rounds in v1.
            recip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
            _bdur = (f["buff_duration"] if f["buff_duration"] is not None
                     else f["duration"])
            _bdur = jnp.where(_bdur == 0.0, f["duration"], _bdur)
            if f["buff_resist"] is not None:
                _rarm = legal & jnp.any(f["buff_resist"] > 0.0, axis=1)
                resist_mod = at(resist_mod)[rows, recip].add(
                    jnp.where(_rarm[:, None], f["buff_resist"], 0.0))
                resist_rounds = at(resist_rounds)[rows, recip].set(
                    _pool_rounds_after(resist_rounds[rows, recip], _rarm, _bdur))
                resist_source = at(resist_source)[rows, recip].set(
                    jnp.where(_rarm, cast_spell_id, resist_source[rows, recip]))
                resist_actor_src = at(resist_actor_src)[rows, recip].set(
                    jnp.where(_rarm, float(i), resist_actor_src[rows, recip]))
            _parm = legal & (f["buff_power"] > 0.0)
            power_mod = at(power_mod)[rows, recip].add(
                jnp.where(_parm, f["buff_power"], 0.0))
            power_rounds = at(power_rounds)[rows, recip].set(
                _pool_rounds_after(power_rounds[rows, recip], _parm, _bdur))
            power_source = at(power_source)[rows, recip].set(
                jnp.where(_parm, cast_spell_id, power_source[rows, recip]))
            if has_punishment:
                # 788-power arm, seq twin of the team arm (see there).
                _pdur = (f["punishment_duration"]
                         if f["punishment_duration"] is not None else _bdur)
                _pdur = jnp.where(_pdur == 0.0, _bdur, _pdur)
                _pan = legal & (f["punishment_cap"] > 0.0)
                punishment_cap = at(punishment_cap)[rows, recip].set(
                    jnp.where(_pan, f["punishment_cap"],
                              punishment_cap[rows, recip]))
                punishment_accum = at(punishment_accum)[rows, recip].set(
                    jnp.where(_pan, 0.0, punishment_accum[rows, recip]))
                power_rounds = at(power_rounds)[rows, recip].set(
                    _pool_rounds_after(power_rounds[rows, recip], _pan,
                                       _pdur))
                power_source = at(power_source)[rows, recip].set(
                    jnp.where(_pan, cast_spell_id,
                              power_source[rows, recip]))
                power_actor_src = at(power_actor_src)[rows, recip].set(
                    jnp.where(_pan, float(i), power_actor_src[rows, recip]))
            power_actor_src = at(power_actor_src)[rows, recip].set(
                jnp.where(_parm, float(i), power_actor_src[rows, recip]))
            _rup = legal & (f["range_delta"] > 0.0)
            range_mod = at(range_mod)[rows, i].add(
                jnp.where(_rup, f["range_delta"], 0.0))
            range_rounds = at(range_rounds)[rows, i].set(
                _pool_rounds_after(range_rounds[rows, i], _rup, _bdur))
            range_source = at(range_source)[rows, i].set(
                jnp.where(_rup, cast_spell_id, range_source[rows, i]))
            range_actor_src = at(range_actor_src)[rows, i].set(
                jnp.where(_rup, float(i), range_actor_src[rows, i]))
            _rdn = legal & (f["range_delta"] < 0.0)
            range_mod = at(range_mod)[rows, tgt].add(
                jnp.where(_rdn, f["range_delta"], 0.0))
            range_rounds = at(range_rounds)[rows, tgt].set(
                _pool_rounds_after(range_rounds[rows, tgt], _rdn, _bdur))
            range_source = at(range_source)[rows, tgt].set(
                jnp.where(_rdn, cast_spell_id, range_source[rows, tgt]))
            range_actor_src = at(range_actor_src)[rows, tgt].set(
                jnp.where(_rdn, float(i), range_actor_src[rows, tgt]))
            _sarm = legal & (f["range_spell"] != 0.0)
            range_spell_mod = at(range_spell_mod)[rows, recip].set(
                jnp.where(_sarm, f["range_spell_delta"], range_spell_mod[rows, recip]))
            range_spell_ref = at(range_spell_ref)[rows, recip].set(
                jnp.where(_sarm, f["range_spell"], range_spell_ref[rows, recip]))
            range_spell_rounds = at(range_spell_rounds)[rows, recip].set(
                _pool_rounds_after(range_spell_rounds[rows, recip], _sarm, _bdur))
            range_spell_source = at(range_spell_source)[rows, recip].set(
                jnp.where(_sarm, cast_spell_id, range_spell_source[rows, recip]))
            range_spell_actor_src = at(range_spell_actor_src)[rows, recip].set(
                jnp.where(_sarm, float(i), range_spell_actor_src[rows, recip]))
            _tarm = landed & (f["range_steal"] > 0.0)
            range_mod = at(range_mod)[rows, tgt].add(
                jnp.where(_tarm, -f["range_steal"], 0.0))
            range_mod = at(range_mod)[rows, i].add(
                jnp.where(_tarm, f["range_steal"], 0.0))
            range_rounds = at(range_rounds)[rows, tgt].set(
                _pool_rounds_after(range_rounds[rows, tgt], _tarm, _bdur))
            range_rounds = at(range_rounds)[rows, i].set(
                _pool_rounds_after(range_rounds[rows, i], _tarm, _bdur))
            range_source = at(range_source)[rows, tgt].set(
                jnp.where(_tarm, cast_spell_id, range_source[rows, tgt]))
            range_actor_src = at(range_actor_src)[rows, tgt].set(
                jnp.where(_tarm, float(i), range_actor_src[rows, tgt]))
            range_source = at(range_source)[rows, i].set(
                jnp.where(_tarm, cast_spell_id, range_source[rows, i]))
            range_actor_src = at(range_actor_src)[rows, i].set(
                jnp.where(_tarm, float(i), range_actor_src[rows, i]))
            _larm = legal & (f["range_lock"] != 0.0)
            range_lock_ref = at(range_lock_ref)[rows, i].set(
                jnp.where(_larm, f["range_lock_spell"], range_lock_ref[rows, i]))
            range_lock_val = at(range_lock_val)[rows, i].set(
                jnp.where(_larm, f["range_lock"], range_lock_val[rows, i]))
        if has_mult:
            # Multiplier pools arm beside the buff pools, seq twin of the
            # team arm: dealt positive on the shield recipient, dealt
            # negative on the target, received on the target; the received
            # arm is suppressed on a 8731 cast (CONTRAT_*-owned 2814).
            _mrecip = jnp.where(f["ally"], tgt, jnp.full_like(tgt, i))
            _mdur_d = (f["mult_dealt_duration"]
                       if f["mult_dealt_duration"] is not None
                       else f["duration"])
            _mdur_d = jnp.where(_mdur_d == 0.0, f["duration"], _mdur_d)
            _mdur_r = (f["mult_received_duration"]
                       if f["mult_received_duration"] is not None
                       else f["duration"])
            _mdur_r = jnp.where(_mdur_r == 0.0, f["duration"], _mdur_r)
            if f["mult_dealt"] is not None:
                _dpos = legal & jnp.any(f["mult_dealt"] > 0.0, axis=1)
                dealt_mult = at(dealt_mult)[rows, _mrecip].add(
                    jnp.where(_dpos[:, None],
                              jnp.maximum(f["mult_dealt"], 0.0), 0.0))
                dealt_mult_rounds = at(dealt_mult_rounds)[rows, _mrecip].set(
                    _pool_rounds_after(dealt_mult_rounds[rows, _mrecip],
                                       _dpos, _mdur_d))
                _dneg = legal & jnp.any(f["mult_dealt"] < 0.0, axis=1)
                dealt_mult = at(dealt_mult)[rows, tgt].add(
                    jnp.where(_dneg[:, None],
                              jnp.minimum(f["mult_dealt"], 0.0), 0.0))
                dealt_mult_rounds = at(dealt_mult_rounds)[rows, tgt].set(
                    _pool_rounds_after(dealt_mult_rounds[rows, tgt],
                                       _dneg, _mdur_d))
            if f["mult_received"] is not None:
                _rarm_m = (legal
                           & jnp.any(f["mult_received"] != 0.0, axis=1)
                           & (cast_spell_id != CONTRAT_SPELL_ID))
                received_mult = at(received_mult)[rows, tgt].add(
                    jnp.where(_rarm_m[:, None], f["mult_received"], 0.0))
                received_mult_rounds = at(received_mult_rounds)[rows, tgt].set(
                    _pool_rounds_after(received_mult_rounds[rows, tgt],
                                       _rarm_m, _mdur_r))
        if has_charge:
            # 293 charge arm, seq twin of the team arm (see there).
            _charm = (legal & (f["charge_spell"] > 0.0)
                      & (f["charge_basic"] != 0.0))
            _same_ref = charge_ref[rows, i] == f["charge_spell"]
            _charge_new = jnp.where(
                _same_ref, charge_mod[rows, i] + f["charge_basic"],
                f["charge_basic"])
            charge_mod = at(charge_mod)[rows, i].set(
                jnp.where(_charm, _charge_new, charge_mod[rows, i]))
            charge_ref = at(charge_ref)[rows, i].set(
                jnp.where(_charm, f["charge_spell"], charge_ref[rows, i]))
            charge_rounds = at(charge_rounds)[rows, i].set(
                _pool_rounds_after(charge_rounds[rows, i], _charm,
                                   f["charge_duration"]))

        if has_timer_family:
            # Timer-family cast physics mirroring the team body exactly:
            # HoT arming, 781/782 clamp arming, 1044 immunity arming, 1075
            # duration cut, 406/132 dispels, 1035/1036/1045 cooldown mods.
            # (Sequential mode previously carried the timer state without
            # ever arming or ticking it.)
            hot_tick = jnp.floor(f.get("triggered_start_of_turn_heal", jnp.zeros_like(heal))
                                 * (100.0 + heal_power) / 100.0)
            hot_armed = landed & (f.get("triggered_start_of_turn_heal", jnp.zeros_like(heal)) > 0.0) & (f["duration"] != 0.0)
            hot_rounds = at(hot_rounds)[rows, tgt].set(jnp.where(hot_armed, f["duration"], hot_rounds[rows, tgt]))
            hot_heal = at(hot_heal)[rows, tgt].set(jnp.where(hot_armed, hot_tick, hot_heal[rows, tgt]))
            hot_source = at(hot_source)[rows, tgt].set(jnp.where(hot_armed, cast_spell_id, hot_source[rows, tgt]))
            hot_tick_eot = jnp.floor(f.get("triggered_end_of_turn_heal", jnp.zeros_like(heal))
                                     * (100.0 + heal_power) / 100.0)
            hot_armed_eot = landed & (f.get("triggered_end_of_turn_heal", jnp.zeros_like(heal)) > 0.0) & (f["duration"] != 0.0)
            hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(jnp.where(hot_armed_eot, f["duration"], hot_eot_rounds[rows, tgt]))
            hot_eot_heal = at(hot_eot_heal)[rows, tgt].set(jnp.where(hot_armed_eot, hot_tick_eot, hot_eot_heal[rows, tgt]))
            hot_eot_source = at(hot_eot_source)[rows, tgt].set(jnp.where(hot_armed_eot, cast_spell_id, hot_eot_source[rows, tgt]))

            clamp_min = landed & (f.get("roll_clamp", jnp.zeros_like(heal)) < 0.0)
            clamp_max = landed & (f.get("roll_clamp", jnp.zeros_like(heal)) > 0.0)
            clamp_dur = jnp.maximum(f.get("roll_clamp_duration", jnp.zeros_like(heal)), 1.0)
            clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(jnp.where(clamp_min, clamp_dur, clamp_min_rounds[rows, tgt]))
            clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(jnp.where(clamp_max, clamp_dur, clamp_max_rounds[rows, tgt]))

            imm = landed & (f.get("immunity_spell", jnp.zeros_like(heal)) > 0.0)
            immunity_spell_id = at(immunity_spell_id)[rows, tgt].set(jnp.where(imm, f.get("immunity_spell", jnp.zeros_like(heal)), immunity_spell_id[rows, tgt]))
            immunity_rounds = at(immunity_rounds)[rows, tgt].set(jnp.where(imm, jnp.maximum(f.get("immunity_duration", jnp.zeros_like(heal)), 1.0), immunity_rounds[rows, tgt]))

            cut = jnp.where(landed, f.get("duration_cut", jnp.zeros_like(heal)), 0.0)
            def _cut(rnds):
                movable = (rnds > 0.0) & (rnds < 63.0)
                nr = jnp.where(movable, jnp.maximum(0.0, rnds + cut), rnds)
                return nr
            if has_dot:
                dot_rounds = at(dot_rounds)[rows, tgt].set(_cut(dot_rounds[rows, tgt]))
            if has_dot_eot:
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(_cut(dot_eot_rounds[rows, tgt]))
            hot_rounds = at(hot_rounds)[rows, tgt].set(_cut(hot_rounds[rows, tgt]))
            hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(_cut(hot_eot_rounds[rows, tgt]))
            mod_rounds = at(mod_rounds)[rows, tgt].set(_cut(mod_rounds[rows, tgt]))
            clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(_cut(clamp_min_rounds[rows, tgt]))
            clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(_cut(clamp_max_rounds[rows, tgt]))
            immunity_rounds = at(immunity_rounds)[rows, tgt].set(_cut(immunity_rounds[rows, tgt]))
            state_rounds = at(state_rounds)[rows, tgt].set(_cut(state_rounds[rows, tgt]))
            if has_pools:
                # 1075 cut reaches the buff/range pools too: a rounds value
                # cut to 0 expires its pool (and source) at the same site.
                _nr = _cut(resist_rounds[rows, tgt])
                resist_rounds = at(resist_rounds)[rows, tgt].set(_nr)
                resist_mod = at(resist_mod)[rows, tgt].set(
                    jnp.where((_nr == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                resist_source = at(resist_source)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, resist_source[rows, tgt]))
                resist_actor_src = at(resist_actor_src)[rows, tgt].set(
                    jnp.where(_nr == 0.0, -1.0, resist_actor_src[rows, tgt]))
                _nr = _cut(power_rounds[rows, tgt])
                power_rounds = at(power_rounds)[rows, tgt].set(_nr)
                power_mod = at(power_mod)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, power_mod[rows, tgt]))
                power_source = at(power_source)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, power_source[rows, tgt]))
                if has_punishment:
                    punishment_accum = at(punishment_accum)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, punishment_accum[rows, tgt]))
                    punishment_cap = at(punishment_cap)[rows, tgt].set(
                        jnp.where(_nr == 0.0, 0.0, punishment_cap[rows, tgt]))
                power_actor_src = at(power_actor_src)[rows, tgt].set(
                    jnp.where(_nr == 0.0, -1.0, power_actor_src[rows, tgt]))
                _nr = _cut(range_rounds[rows, tgt])
                range_rounds = at(range_rounds)[rows, tgt].set(_nr)
                range_mod = at(range_mod)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, range_mod[rows, tgt]))
                range_source = at(range_source)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, range_source[rows, tgt]))
                range_actor_src = at(range_actor_src)[rows, tgt].set(
                    jnp.where(_nr == 0.0, -1.0, range_actor_src[rows, tgt]))
                _nr = _cut(range_spell_rounds[rows, tgt])
                range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_nr)
                range_spell_mod = at(range_spell_mod)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, range_spell_mod[rows, tgt]))
                range_spell_ref = at(range_spell_ref)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, range_spell_ref[rows, tgt]))
                range_spell_source = at(range_spell_source)[rows, tgt].set(
                    jnp.where(_nr == 0.0, 0.0, range_spell_source[rows, tgt]))
                range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(
                    jnp.where(_nr == 0.0, -1.0, range_spell_actor_src[rows, tgt]))

            dispel_sid = jnp.where(landed, f.get("dispel_spell", jnp.zeros_like(heal)), 0.0)
            def _dispel_by_sid(rnds, src):
                match = (dispel_sid > 0.0) & (src == dispel_sid)
                return jnp.where(match, 0.0, rnds), jnp.where(match, 0.0, src)
            if has_dot:
                dot_rounds_v, dot_source_v = _dispel_by_sid(dot_rounds[rows, tgt], dot_source[rows, tgt])
                dot_rounds = at(dot_rounds)[rows, tgt].set(dot_rounds_v); dot_source = at(dot_source)[rows, tgt].set(dot_source_v)
            if has_dot_eot:
                dot_eot_rounds_v, dot_eot_source_v = _dispel_by_sid(dot_eot_rounds[rows, tgt], dot_eot_source[rows, tgt])
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(dot_eot_rounds_v); dot_eot_source = at(dot_eot_source)[rows, tgt].set(dot_eot_source_v)
            hot_rounds_v, hot_source_v = _dispel_by_sid(hot_rounds[rows, tgt], hot_source[rows, tgt])
            hot_rounds = at(hot_rounds)[rows, tgt].set(hot_rounds_v); hot_source = at(hot_source)[rows, tgt].set(hot_source_v)
            hot_eot_rounds_v, hot_eot_source_v = _dispel_by_sid(hot_eot_rounds[rows, tgt], hot_eot_source[rows, tgt])
            hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(hot_eot_rounds_v); hot_eot_source = at(hot_eot_source)[rows, tgt].set(hot_eot_source_v)
            st_match = (dispel_sid > 0.0) & (state_source[rows, tgt] == dispel_sid)
            state_rounds = at(state_rounds)[rows, tgt].set(jnp.where(st_match, 0.0, state_rounds[rows, tgt]))
            state_id = at(state_id)[rows, tgt].set(jnp.where(st_match, 0.0, state_id[rows, tgt]))
            state_source = at(state_source)[rows, tgt].set(jnp.where(st_match, 0.0, state_source[rows, tgt]))
            if has_pools:
                # 406 by origin spell id reaches the buff/range pools; a
                # matched rounds value expires its pool at the same site.
                _rv, _sv = _dispel_by_sid(resist_rounds[rows, tgt], resist_source[rows, tgt])
                resist_rounds = at(resist_rounds)[rows, tgt].set(_rv); resist_source = at(resist_source)[rows, tgt].set(_sv)
                resist_actor_src = at(resist_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, resist_actor_src[rows, tgt]))
                resist_mod = at(resist_mod)[rows, tgt].set(jnp.where((_rv == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                _rv, _sv = _dispel_by_sid(power_rounds[rows, tgt], power_source[rows, tgt])
                power_rounds = at(power_rounds)[rows, tgt].set(_rv); power_source = at(power_source)[rows, tgt].set(_sv)
                power_actor_src = at(power_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, power_actor_src[rows, tgt]))
                power_mod = at(power_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, power_mod[rows, tgt]))
                if has_punishment:
                    punishment_accum = at(punishment_accum)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, punishment_accum[rows, tgt]))
                    punishment_cap = at(punishment_cap)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, punishment_cap[rows, tgt]))
                _rv, _sv = _dispel_by_sid(range_rounds[rows, tgt], range_source[rows, tgt])
                range_rounds = at(range_rounds)[rows, tgt].set(_rv); range_source = at(range_source)[rows, tgt].set(_sv)
                range_actor_src = at(range_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, range_actor_src[rows, tgt]))
                range_mod = at(range_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_mod[rows, tgt]))
                _rv, _sv = _dispel_by_sid(range_spell_rounds[rows, tgt], range_spell_source[rows, tgt])
                range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_rv); range_spell_source = at(range_spell_source)[rows, tgt].set(_sv)
                range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(jnp.where(_rv == 0.0, -1.0, range_spell_actor_src[rows, tgt]))
                range_spell_mod = at(range_spell_mod)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_spell_mod[rows, tgt]))
                range_spell_ref = at(range_spell_ref)[rows, tgt].set(jnp.where(_rv == 0.0, 0.0, range_spell_ref[rows, tgt]))

            dispel_all = landed & (f.get("dispel_all", jnp.zeros_like(heal)) > 0.0)
            def _dall(rnds):
                return jnp.where(dispel_all & (rnds > 0.0) & (rnds < 63.0), 0.0, rnds)
            if has_dot:
                dot_rounds = at(dot_rounds)[rows, tgt].set(_dall(dot_rounds[rows, tgt]))
            if has_dot_eot:
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(_dall(dot_eot_rounds[rows, tgt]))
            hot_rounds = at(hot_rounds)[rows, tgt].set(_dall(hot_rounds[rows, tgt]))
            hot_eot_rounds = at(hot_eot_rounds)[rows, tgt].set(_dall(hot_eot_rounds[rows, tgt]))
            mod_rounds = at(mod_rounds)[rows, tgt].set(_dall(mod_rounds[rows, tgt]))
            clamp_min_rounds = at(clamp_min_rounds)[rows, tgt].set(_dall(clamp_min_rounds[rows, tgt]))
            clamp_max_rounds = at(clamp_max_rounds)[rows, tgt].set(_dall(clamp_max_rounds[rows, tgt]))
            immunity_rounds = at(immunity_rounds)[rows, tgt].set(_dall(immunity_rounds[rows, tgt]))
            state_rounds = at(state_rounds)[rows, tgt].set(jnp.where(dispel_all & (state_rounds[rows, tgt] > 0.0) & (state_rounds[rows, tgt] < 63.0), 0.0, state_rounds[rows, tgt]))
            state_id = at(state_id)[rows, tgt].set(jnp.where(dispel_all & (state_rounds[rows, tgt] <= 0.0), 0.0, state_id[rows, tgt]))
            if has_pools:
                # 132 broad dispel reaches the pools on the same terms as
                # the timers above (permanent -1 rounds never dall).
                _nr = _dall(resist_rounds[rows, tgt])
                resist_rounds = at(resist_rounds)[rows, tgt].set(_nr)
                resist_mod = at(resist_mod)[rows, tgt].set(jnp.where((_nr == 0.0)[:, None], 0.0, resist_mod[rows, tgt]))
                resist_source = at(resist_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, resist_source[rows, tgt]))
                resist_actor_src = at(resist_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, resist_actor_src[rows, tgt]))
                _nr = _dall(power_rounds[rows, tgt])
                power_rounds = at(power_rounds)[rows, tgt].set(_nr)
                power_mod = at(power_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, power_mod[rows, tgt]))
                power_source = at(power_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, power_source[rows, tgt]))
                if has_punishment:
                    punishment_accum = at(punishment_accum)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, punishment_accum[rows, tgt]))
                    punishment_cap = at(punishment_cap)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, punishment_cap[rows, tgt]))
                power_actor_src = at(power_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, power_actor_src[rows, tgt]))
                _nr = _dall(range_rounds[rows, tgt])
                range_rounds = at(range_rounds)[rows, tgt].set(_nr)
                range_mod = at(range_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_mod[rows, tgt]))
                range_source = at(range_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_source[rows, tgt]))
                range_actor_src = at(range_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, range_actor_src[rows, tgt]))
                _nr = _dall(range_spell_rounds[rows, tgt])
                range_spell_rounds = at(range_spell_rounds)[rows, tgt].set(_nr)
                range_spell_mod = at(range_spell_mod)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_mod[rows, tgt]))
                range_spell_ref = at(range_spell_ref)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_ref[rows, tgt]))
                range_spell_source = at(range_spell_source)[rows, tgt].set(jnp.where(_nr == 0.0, 0.0, range_spell_source[rows, tgt]))
                range_spell_actor_src = at(range_spell_actor_src)[rows, tgt].set(jnp.where(_nr == 0.0, -1.0, range_spell_actor_src[rows, tgt]))

            mod_sid = f.get("cooldown_mod_spell", jnp.zeros_like(heal))
            mod_amt = f.get("cooldown_mod", jnp.zeros_like(heal))
            mod_set = f.get("cooldown_set", jnp.full_like(heal, -1.0))
            do_mod = landed & (mod_sid > 0.0) & ((mod_amt != 0.0) | (mod_set >= 0.0))
            if "spell_ids" in tables:
                sid_table = tables["spell_ids"][rows, i, :]
                slot_match = (sid_table == mod_sid[:, None]) & do_mod[:, None]
                cur_cd = cast_cooldowns[rows, i, :]
                new_cd = jnp.where(mod_set[:, None] >= 0.0, mod_set[:, None], cur_cd + mod_amt[:, None])
                new_cd = jnp.maximum(0.0, new_cd)
                cast_cooldowns = at(cast_cooldowns)[rows, i, :].set(
                    jnp.where(slot_match, new_cd, cur_cd))
        if has_summons:
            # Per-owner scatter to the caster slot i, seq twin of the team body.
            called = legal & (f["bodies"] > 0)
            own = team[:, i]
            pool_hp = jnp.minimum(
                at(pool_hp)[rows, i].add(
                    jnp.where(called, f["bodies"] * f["summon_hp"], 0.0)), pool_cap)
            pool_dmg = jnp.minimum(
                at(pool_dmg)[rows, i].add(
                    jnp.where(called, f["bodies"] * f["summon_damage"], 0.0)), pool_cap)
            if has_rules:
                pool_bodies = at(pool_bodies)[rows, i].add(
                    jnp.where(called, f["bodies"], 0.0))
                trig = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_SUMMON)
                        & (team != own[:, None]) & alive)
                rule_window = jnp.where(trig, jnp.maximum(rule_window, rule_p2),
                                        rule_window)
        if "spell_kill" in tables:
            # Seq twin of the team kill block: same `_kill_fires` gate.
            hp_after = _gather_target(hp, tgt)
            hp = at(hp)[rows, tgt].set(
                jnp.where(_kill_fires(landed, f, tgt, kill_species,
                                      has_killgate,
                                      rule_kind if has_rules else None,
                                      rule_window if has_rules else None),
                          0.0, hp_after))
        if "spell_push" in tables:
            if grid is not None:
                _old_tgt_cell = cell[rows, tgt]
                (cell, collided, _coll_force, _ch_slots, _ch_filled,
                 _ch_forces) = _grid_slide(grid, cell, i, tgt, f["push"],
                                           landed, alive, chain=has_level,
                                           zones=zones if has_zone else None,
                                           team=team, invis_rounds=invis_rounds)
                _slid = (grid["row_valid"] & landed
                         & (cell[rows, tgt] != _old_tgt_cell))
                prev_cell = at(prev_cell)[rows, tgt].set(
                    jnp.where(_slid, _old_tgt_cell, prev_cell[rows, tgt]))
                _pre_sync = cell
                cell = _grid_sync_carried(cell, carried_by)
                dist = _grid_recompute_dist(grid, cell, dist, cfg)
                if has_zone:
                    # Entry marks on the slide stop cell BEFORE
                    # collision (seq twin of the team hook).
                    _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                    _sh_pre_e = shield if has_shield else None
                    hp, _zone_shield, zones = _zone_trap_fire(
                        hp, shield if has_shield else None, zones, tgt,
                        cell[rows, tgt], _slid, team, power_eff, res_eff,
                        grid=grid, allow_bombs=True,
                        contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
                    if has_erosion:
                        _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                        if has_shield:
                            _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                        eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                    if has_shield:
                        shield = _zone_shield
                    # G9 seq twin: sync-delta rider landings, before collision.
                    _rider_land = ((cell != _pre_sync)
                                   & grid["row_valid"][:, None]
                                   & (carried_by >= 0)
                                   & (jnp.arange(cell.shape[1])[None, :]
                                      != tgt[:, None]))
                    _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                    _sh_pre_e = shield if has_shield else None
                    hp, _zone_shield, zones = _zone_trap_landings(
                        hp, shield if has_shield else None, zones, cell,
                        _rider_land, team, power_eff, res_eff, grid=grid,
                        contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
                    if has_erosion:
                        _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                        if has_shield:
                            _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                        eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                    if has_shield:
                        shield = _zone_shield
                if has_aura:
                    # Aura landing sweep (slide landing, seq twin,
                    # before collision like the trap above):
                    # candidates are the slid victim + sync riders.
                    _aura_cand = grid["row_valid"][:, None] & (hp > 0.0)
                    _moved = jnp.zeros_like(_aura_cand)
                    _moved = at(_moved)[rows, tgt].set(_slid)
                    _moved = _moved | ((cell != _pre_sync)
                                       & grid["row_valid"][:, None]
                                       & (carried_by >= 0))
                    hp, _aura_shield, aura, _aer = _aura_fire(
                        hp, shield if has_shield else None, aura, grid,
                        cell, team, _aura_cand & _moved,
                        power_eff, res_eff,
                        _eff_max(max_hp, eroded) if has_erosion
                        else max_hp, tables,
                        eroded=eroded if has_erosion else None,
                        erosion_bonus=(erosion_bonus if has_erosion
                                       else None),
                        contrat_source=(contrat_source if has_contrat
                                        else None),
                        contrat_rounds=(contrat_rounds if has_contrat
                                        else None),
                        heals_flat=(heals_flat_state if has_heals_flat else None),
                        res_base=res)
                    if has_erosion:
                        eroded = _aer
                    if has_shield:
                        shield = _aura_shield
                _hp_pre_e = hp  # collision erosion: HP loss + shield spent (pre-shield nominal)
                _sh_pre_e = shield if has_shield else None
                if has_level:
                    # Client formula, seq twin of the team body.
                    _lvl_c = level_arr[:, i]
                    _bon_c = push_bonus_arr[:, i]
                    hp = at(hp)[rows, tgt].add(-_collision_pay(
                        _lvl_c, _bon_c, push_reduction_arr[rows, tgt],
                        _coll_force, 0))
                    for _ck in range(_ch_slots.shape[1]):
                        _cslot = _ch_slots[:, _ck]
                        _cpay = _collision_pay(
                            _lvl_c, _bon_c, push_reduction_arr[rows, _cslot],
                            _ch_forces[:, _ck], _ck + 1)
                        hp = at(hp)[rows, _cslot].add(-jnp.where(
                            _ch_filled[:, _ck], _cpay, 0.0))
                    _coll_shield = shield if has_shield else None
                else:
                    hp, _coll_shield, _coll_base = _apply_grid_collision(
                        hp, shield if has_shield else None, res_eff, rows, tgt, collided,
                        team=team, res_base=res)
                if has_erosion:
                    # Touch (w49-erosiontouch), seq twin of the team site.
                    if has_level:
                        _nom_c = jnp.maximum(_hp_pre_e - hp, 0.0)
                        if has_shield:
                            _nom_c = _nom_c + jnp.maximum(_sh_pre_e - _coll_shield, 0.0)
                    else:
                        _nom_c = jnp.zeros_like(hp)
                        _nom_c = at(_nom_c)[rows, tgt].set(_coll_base)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_c)
                if has_shield:
                    shield = _coll_shield
            else:
                dist = _apply_push(dist, i, tgt, f["push"], landed, dist_legacy, cfg)
            if has_rules:
                pushed = landed & (f["push"] != 0.0)
                pk = _gather_target(rule_kind, tgt)
                pp1 = _gather_target(rule_p1, tgt)
                pp2 = _gather_target(rule_p2, tgt)
                push_strip = (pk == _R_STRIP_PUSH) & pushed
                strip_row = _gather_target(res_strip, tgt)
                res_strip = at(res_strip)[rows, tgt].set(
                    strip_row + jnp.where(push_strip, pp1 * 100.0, 0.0)[:, None])
                strip_rounds = at(strip_rounds)[rows, tgt].set(
                    jnp.where(push_strip, jnp.maximum(strip_rounds[rows, tgt], pp2),
                              strip_rounds[rows, tgt]))
                push_open = (pk == _R_INVULN) & (pp1 == _TR_PUSH) & pushed
                rule_window = at(rule_window)[rows, tgt].set(
                    jnp.maximum(rule_window[rows, tgt],
                                jnp.where(push_open, pp2, 0.0)))
        if has_teleport and grid is not None:
            # Positional block (sequential twin): after push application,
            # before the ap-delta anchor; gate is `legal`, not `landed`.
            _dest_row = _dest_abs_i
            _cell_pre_pos = cell
            _carried_pre = carried_by
            (cell, prev_cell, turn_start_cell,
             carried_by, _pos_moved) = _grid_teleport_apply(
                grid, cell, prev_cell, turn_start_cell, carried_by, i,
                tgt, f, legal, alive, _dest_row, team=team,
                invis_rounds=invis_rounds)
            dist = jnp.where(
                _pos_moved[:, None, None],
                _grid_recompute_dist(grid, cell, dist, cfg), dist)
            if has_zone:
                _landed_pos = (cell != _cell_pre_pos) & grid["row_valid"][:, None]
                # Swap landings never trigger marks (seq twin).
                _swap_row = legal & (f["swap"] > 0.0)
                _sidx = jnp.arange(cell.shape[1])[None, :]
                _landed_pos = _landed_pos & ~(
                    _swap_row[:, None]
                    & ((_sidx == i) | (_sidx == tgt[:, None])))
                _thrown = (legal & (f["throw"] > 0.0))[:, None] \
                    & (_carried_pre == i) & (carried_by != i) & alive
                _landed_pos = _landed_pos | _thrown
                _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
                _sh_pre_e = shield if has_shield else None
                hp, _zone_shield, zones = _zone_trap_landings(
                    hp, shield if has_shield else None, zones, cell,
                    _landed_pos, team, power_eff, res_eff, grid=grid,
                    contrat_source=contrat_source if has_contrat else None,
                    contrat_rounds=contrat_rounds if has_contrat else None)
                if has_erosion:
                    _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                    if has_shield:
                        _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                    eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
                if has_shield:
                    shield = _zone_shield
            if has_aura:
                # Aura landing sweep (teleport landings, seq twin):
                # candidates are the actors the positional block
                # moved, plus source-carried victims.
                _landed_pos_a = ((cell != _cell_pre_pos)
                                 & grid["row_valid"][:, None])
                _aura_cand = (grid["row_valid"][:, None] & (hp > 0.0)
                              & (_landed_pos_a | (
                                  aura[0][:, i][:, None]
                                  & _landed_pos_a[:, i][:, None])))
                hp, _aura_shield, aura, _aer = _aura_fire(
                    hp, shield if has_shield else None, aura, grid,
                    cell, team, _aura_cand,
                    power_eff, res_eff,
                    _eff_max(max_hp, eroded) if has_erosion
                    else max_hp, tables,
                    eroded=eroded if has_erosion else None,
                    erosion_bonus=(erosion_bonus if has_erosion
                                   else None),
                    contrat_source=(contrat_source if has_contrat
                                    else None),
                    contrat_rounds=(contrat_rounds if has_contrat
                                    else None),
                    heals_flat=(heals_flat_state if has_heals_flat else None),
                    res_base=res)
                if has_erosion:
                    eroded = _aer
                if has_shield:
                    shield = _aura_shield
        if has_zone and grid is not None:
            _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
            _sh_pre_e = shield if has_shield else None
            hp, _zone_shield, zones = _zone_cast_apply(
                grid, zones, cell, hp, shield if has_shield else None,
                team, power_eff, res_eff, rows, i, tgt, f, landed,
                dest_row=_dest_abs_i,
                contrat_source=contrat_source if has_contrat else None,
                contrat_rounds=contrat_rounds if has_contrat else None)
            if has_erosion:
                _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
                if has_shield:
                    _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
                eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
            if has_shield:
                shield = _zone_shield
        if has_aura and grid is not None:
            # Aura arms on a legal cast (seq twin of the team site).
            hp, _aura_shield, aura, cell, _aer = _aura_cast_apply(
                grid, cell, hp, shield if has_shield else None, aura,
                tables, team, power_eff, res_eff,
                _eff_max(max_hp, eroded) if has_erosion else max_hp,
                rows, i, tgt, f, legal,
                jnp.minimum(s, tables["spell_ap"].shape[2] - 1),
                carried_by, eroded=eroded if has_erosion else None,
                erosion_bonus=(erosion_bonus if has_erosion else None),
                contrat_source=(contrat_source if has_contrat else None),
                contrat_rounds=(contrat_rounds if has_contrat else None),
                heals_flat=(heals_flat_state if has_heals_flat else None),
                res_base=res)
            if has_erosion:
                eroded = _aer
            if has_shield:
                shield = _aura_shield
            dist = _grid_recompute_dist(grid, cell, dist, cfg)
        if ("spell_ap_delta" in tables or "spell_mp_delta" in tables
                or "spell_buff_ap" in tables or "spell_buff_mp" in tables):
            # Ally ap/mp gains arm on `legal` (landed is hostile-only), the
            # gain preferring a positive delta and falling back to the
            # buff_ap/buff_mp column -- never both (see the team body).
            _ap_gain = jnp.where(f["ap_delta"] > 0.0, f["ap_delta"],
                                 jnp.maximum(f["buff_ap"], 0.0))
            _mp_gain = jnp.where(f["mp_delta"] > 0.0, f["mp_delta"],
                                 jnp.maximum(f["buff_mp"], 0.0))
            _ap_pos = legal & f["ally"] & (_ap_gain > 0.0)
            _mp_pos = legal & f["ally"] & (_mp_gain > 0.0)
            _ap_arm = (landed & (f["ap_delta"] != 0.0)) | _ap_pos
            _mp_arm = (landed & (f["mp_delta"] != 0.0)) | _mp_pos
            _ap_now = jnp.where(_ap_pos, _ap_gain, f["ap_delta"])
            _mp_now = jnp.where(_mp_pos, _mp_gain, f["mp_delta"])
            ap_mod = at(ap_mod)[rows, tgt].add(jnp.where(
                _ap_arm, _ap_now, 0.0))
            mp_mod = at(mp_mod)[rows, tgt].add(jnp.where(
                _mp_arm, _mp_now, 0.0))
            # Immediate current application, seq twin of the team body
            # (client moves current+max at cast; refill still reads
            # ap_max+ap_mod, so no double count).
            ap = at(ap)[rows, tgt].set(jnp.maximum(
                ap[rows, tgt] + jnp.where(_ap_arm, _ap_now, 0.0), 0.0))
            mp = at(mp)[rows, tgt].set(jnp.maximum(
                mp[rows, tgt] + jnp.where(_mp_arm, _mp_now, 0.0), 0.0))
            _mdur = (f["buff_duration"] if f["buff_duration"] is not None
                     else f["duration"])
            _mdur = jnp.where(_mdur == 0.0, f["duration"], _mdur)
            mod_rounds = at(mod_rounds)[rows, tgt].set(
                _pool_rounds_after(mod_rounds[rows, tgt],
                                   _ap_arm | _mp_arm, _mdur))
        if has_contrat:
            # Contrat kill credit + 8731 arm/recast/move, seq twin of
            # the team site (after every HP-moving block of this cast).
            (hp, ap_mod, mod_rounds, contrat_source, contrat_rounds,
             contractueur_target) = _contrat_on_death(
                 hp, ap_mod, mod_rounds, contrat_source,
                 contrat_rounds, contractueur_target, team, rows,
                 tgt, team[:, i], tgt_alive)
            (hp, contrat_source, contrat_rounds, contractueur_target,
             contrat_hp_cut,
             contrat_hp_rounds) = _contrat_arm(
                 hp, max_hp, contrat_source, contrat_rounds,
                 contractueur_target, contrat_hp_cut,
                 contrat_hp_rounds, rows, i, tgt, legal,
                 cast_spell_id)
        if has_rules:
            ap_spent = at(ap_spent)[:, i].add(jnp.where(legal, f["ap"], 0.0))
        if has_limits:
            (cast_turn_counts, cast_target_counts, cast_fight_counts,
             cast_cooldowns) = _limits_apply_cast(
                 f, legal, cast_turn_counts, cast_target_counts,
                 cast_fight_counts, cast_cooldowns, rows, i, _s_idx, tgt)
        ap = at(ap)[:, i].set(jnp.where(legal, ap[:, i] - f["ap"], ap[:, i]))
        ap = jnp.maximum(ap, 0.0)
        mp = jnp.maximum(mp, 0.0)
        alive = hp > 0.0
        min_ap = jnp.min(tables["spell_ap"][:, i, :], axis=1)
        pass_done = act & is_pass & (moved_before | ~want_move)
        auto_done = act & ~is_pass & (ap[:, i] < min_ap)
        # Illegal-cast failsafe: the stall signature is an env-illegal cast
        # attempted after the walk with AP untouched since refill (no legal
        # cast has landed this turn) -- re-presenting it loops forever
        # because the mask-off cast spends no AP and never sets actor_done.
        # End the actor's turn exactly as a pass does (AP spend already 0:
        # `legal` gated the deduction above). A mask-off cast after a
        # successful cast (ap below refill) stays a no-op, so the actor can
        # still retarget or pass, as the cast-limit pins require.
        refill = jnp.maximum(state["ap_max"][:, i] + ap_mod[:, i], 0.0)
        illegal_done = (act & ~is_pass & ~legal & moved_before
                        & (ap[:, i] >= refill - 1e-6))
        actor_done = at(actor_done)[:, i].set(
            jnp.where(pass_done | auto_done | illegal_done, True,
                      actor_done[:, i]))

    cur_done = _gather_target(actor_done, turn_pos) | ~_gather_target(alive, turn_pos)
    slots = jnp.arange(n)[None, :]
    remaining = alive & (team == acting[:, None]) & ~actor_done
    has_next = jnp.any(remaining & (slots > turn_pos[:, None]), axis=1)
    advance = cur_done & still_running
    flip = advance & ~has_next
    first_next = jnp.argmax(
        (remaining & (slots > turn_pos[:, None])).astype(jnp.int32), axis=1).astype(jnp.int32)

    if has_summons:
        # Per-owner strike, seq twin of the team body: pre-strike
        # death-clear FIRST (a summoner dead as of this micro-step --
        # including the flip step itself -- neither strikes nor
        # intercepts), swing = sum of alive acting owners' own pool_dmg,
        # intercept slot-order draw over alive defending owners.
        pool_hp = jnp.where(alive, pool_hp, 0.0)
        pool_dmg = jnp.where(alive, pool_dmg, 0.0)
        if has_rules:
            pool_bodies = jnp.where(alive, pool_bodies, 0.0)
        foes = alive & (team != acting[:, None])
        n_foes = jnp.sum(foes, axis=1)
        _own_dmg = jnp.sum(jnp.where(alive & (team == acting[:, None]),
                                     pool_dmg, 0.0), axis=1)
        swing = jnp.where(flip & still_running & (n_foes > 0), _own_dmg, 0.0)
        each = jnp.floor(swing / jnp.maximum(n_foes, 1.0))
        _guard_standing = jnp.where(foes, pool_hp, 0.0)
        intercept = jnp.minimum(swing, jnp.sum(_guard_standing, axis=1))
        dealt = jnp.maximum(each - jnp.floor(intercept / jnp.maximum(n_foes, 1.0)), 0.0)
        hp = hp - jnp.where(foes, dealt[:, None], 0.0)
        if has_erosion:
            # Swarm damage reaching fighters erodes them; the intercepted
            # share hit the pool, whose ceiling stays the owner's base max
            # (known deviation, see the cast-site comment). The strike
            # bypasses shield in this code, so `dealt` is already its
            # pre-shield nominal (fidelity1 booking point).
            eroded = _erode_vec(eroded, erosion_bonus,
                                jnp.where(foes, dealt[:, None], 0.0))
        _before = jnp.cumsum(_guard_standing, axis=1) - _guard_standing
        _share = jnp.clip(intercept[:, None] - _before, 0.0, _guard_standing)
        pool_hp = pool_hp - _share
        _ratio = (_guard_standing - _share) / jnp.maximum(_guard_standing, 1.0)
        pool_dmg = jnp.where(foes, pool_dmg * _ratio, pool_dmg)

    if has_rules:
        run = flip & ~state["done"]
        end = _rule_end_of_turn(hp, alive, team, dist, dist_legacy, ap_spent, state["round"],
                                acting, rule_kind, rule_p1, rule_p2, rule_window,
                                boss_dmg_taken, elem_mask,
                                eroded=eroded if has_erosion else None,
                                erosion_bonus=(erosion_bonus if has_erosion
                                               else None))
        hp = jnp.where(run[:, None], end["hp"], hp)
        alive = jnp.where(run[:, None], end["alive"], alive)
        rule_window = jnp.where(run[:, None], end["rule_window"], rule_window)
        boss_dmg_taken = jnp.where(run[:, None], end["boss_dmg_taken"], boss_dmg_taken)
        elem_mask = jnp.where(run[:, None], end["elem_mask"], elem_mask)
        ap_spent = jnp.where(run[:, None], end["ap_spent"], ap_spent)
        if has_erosion:
            eroded = jnp.where(run[:, None], end["eroded"], eroded)
        start = _rule_start_of_turn(hp, max_hp, alive, team, 1 - acting,
                                    rule_kind, rule_p1, rule_p2, rule_window,
                                    rule_progress, res_strip, strip_rounds,
                                    pool_bodies, end["just_opened"],
                                    eff_max=(_eff_max(max_hp, eroded)
                                             if has_erosion else None))
        hp = jnp.where(run[:, None], start["hp"], hp)
        alive = jnp.where(run[:, None], start["alive"], alive)
        rule_window = jnp.where(run[:, None], start["rule_window"], rule_window)
        rule_progress = jnp.where(run[:, None], start["rule_progress"], rule_progress)
        res_strip = jnp.where(run[:, None, None], start["res_strip"], res_strip)
        strip_rounds = jnp.where(run[:, None], start["strip_rounds"], strip_rounds)
        if pool_bodies is not None:
            pool_bodies = jnp.where(run[:, None], start["pool_bodies"], pool_bodies)

    if has_dot_eot:
        # A team flip is the ending team's turn close: the TE timer ticks for
        # that team only, exactly like the TB tick below ticks for the
        # incoming team -- the two never cross-fire in one flip.
        ending = ((team == acting[:, None]) & alive
                  & (flip & still_running)[:, None])
        tick_eot_now = ending & (dot_eot_rounds > 0.0)
        # One payment per tick, mirroring the team body: per-row fallback
        # at payment -- a scalar-armed tick stores a zero vector beside a
        # nonzero `dot_eot_damage` (arm site above), so a zero vector sum
        # pays the scalar; a vector-armed tick whose priced floors are all
        # zero stored `dot_eot_damage` 0 at arm time, so the same where
        # still pays 0 there. Masked to this boundary, shield-absorbed
        # exactly once (previously paid twice: scalar, then amount again).
        _vec_amt = (jnp.sum(dot_eot_damage_elem, axis=-1) if has_dot_eot_elem
                    else None)
        eot_amt = (jnp.where(_vec_amt > 0.0, _vec_amt, dot_eot_damage)
                   if has_dot_eot_elem else dot_eot_damage)
        eot_amt = jnp.where(tick_eot_now, eot_amt, 0.0)
        _eot_nom = eot_amt  # pre-shield nominal (fidelity1 booking point)
        if has_shield:
            s_abs = jnp.minimum(shield, eot_amt)
            eot_amt = eot_amt - s_abs
            shield = shield - s_abs
        hp = hp - eot_amt
        if has_erosion:
            eroded = _erode_vec(eroded, erosion_bonus, _eot_nom)
        dot_eot_rounds = jnp.where(tick_eot_now, dot_eot_rounds - 1.0, dot_eot_rounds)
        dot_eot_damage = jnp.where(dot_eot_rounds > 0.0, dot_eot_damage, 0.0)
        if has_dot_eot_elem:
            dot_eot_damage_elem = jnp.where((dot_eot_rounds > 0.0)[:, :, None],
                                            dot_eot_damage_elem, 0.0)
        if has_timer_family:
            dot_eot_source = jnp.where(dot_eot_rounds > 0.0, dot_eot_source, 0.0)
            hot_now = ending & (hot_eot_rounds != 0.0)
            hp = jnp.minimum((_eff_max(max_hp, eroded) if has_erosion else max_hp), hp + jnp.where(hot_now, hot_eot_heal, 0.0))
            hot_eot_rounds = jnp.where(hot_now & (hot_eot_rounds > 0.0), hot_eot_rounds - 1.0, hot_eot_rounds)
            hot_eot_heal = jnp.where(hot_eot_rounds != 0.0, hot_eot_heal, 0.0)
            hot_eot_source = jnp.where(hot_eot_rounds != 0.0, hot_eot_source, 0.0)
    if has_zone and grid is not None:
        # 402-kind glyphs at the occupant's turn end (seq twin): the
        # flip is the ending team's close, gated on `flip` exactly
        # like the TE block above -- per-actor advance never ticks.
        _ending_zone = ((team == acting[:, None]) & alive
                        & (flip & still_running)[:, None])
        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
        _sh_pre_e = shield if has_shield else None
        hp, _zone_shield, zones = _zone_glyph_tick(
            hp, shield if has_shield else None, zones, cell, _ending_zone,
            1, team, power_eff, res_eff, contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
        if has_erosion:
            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
            if has_shield:
                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
        if has_shield:
            shield = _zone_shield
    if has_aura and grid is not None:
        # Aura duration/death tick at the flip (seq twin): finite
        # rounds spend on the ending team's close only, exactly
        # like the glyph tick above -- per-actor advance never ticks.
        aura = _aura_boundary(aura, hp, (team == acting[:, None])
                              & flip[:, None])

    if has_dot:
        # A team flip is the incoming team's turn start, exactly like the legacy
        # body; the poison ticks on the victim's own turns only.
        incoming = ((team == (1 - acting)[:, None]) & alive
                    & (flip & still_running)[:, None])
        tick_now = incoming & (dot_rounds > 0.0)
        # One payment per tick, mirroring the team body (see the TE block
        # above): masked, per-row elem-or-scalar, shield-absorbed once.
        _vec_amt = (jnp.sum(dot_damage_elem, axis=-1) if has_dot_elem
                    else None)
        tick_amt = (jnp.where(_vec_amt > 0.0, _vec_amt, dot_damage)
                    if has_dot_elem else dot_damage)
        tick_amt = jnp.where(tick_now, tick_amt, 0.0)
        _tick_nom = tick_amt  # pre-shield nominal (fidelity1 booking point)
        if has_shield:
            s_abs = jnp.minimum(shield, tick_amt)
            tick_amt = tick_amt - s_abs
            shield = shield - s_abs
        hp = hp - tick_amt
        if has_erosion:
            eroded = _erode_vec(eroded, erosion_bonus, _tick_nom)
        dot_rounds = jnp.where(tick_now, dot_rounds - 1.0, dot_rounds)
        dot_damage = jnp.where(dot_rounds > 0.0, dot_damage, 0.0)
        if has_dot_elem:
            dot_damage_elem = jnp.where((dot_rounds > 0.0)[:, :, None],
                                        dot_damage_elem, 0.0)
        if has_timer_family:
            dot_source = jnp.where(dot_rounds > 0.0, dot_source, 0.0)
    if has_zone and grid is not None:
        # 401/1091-kind glyphs at the occupant's turn start (seq
        # twin): after the seq TB block, gated on the flip, liveness
        # re-read from post-poison hp. Per-actor advance does NOT
        # tick glyphs -- flip-only, matching seq TB semantics.
        _incoming_zone = ((team == (1 - acting)[:, None]) & (hp > 0.0)
                          & (flip & still_running)[:, None])
        _hp_pre_e = hp  # zone damage below erodes pre-shield: HP loss + shield spent
        _sh_pre_e = shield if has_shield else None
        hp, _zone_shield, zones = _zone_glyph_tick(
            hp, shield if has_shield else None, zones, cell,
            _incoming_zone, 0, team, power_eff, res_eff, contrat_source=contrat_source if has_contrat else None,
                        contrat_rounds=contrat_rounds if has_contrat else None)
        if has_erosion:
            _nom_e = jnp.maximum(_hp_pre_e - hp, 0.0)
            if has_shield:
                _nom_e = _nom_e + jnp.maximum(_sh_pre_e - _zone_shield, 0.0)
            eroded = _erode_vec(eroded, erosion_bonus, _nom_e)
        if has_shield:
            shield = _zone_shield
    if has_aura and grid is not None:
        # Source turn-start (seq twin): clear the incoming sources'
        # once-set, then pay incoming actors standing inside an
        # aura. Gated on the flip like every seq boundary above --
        # per-actor advance never fires.
        _incoming_aura = ((team == (1 - acting)[:, None]) & (hp > 0.0)
                          & (flip & still_running)[:, None])
        aura = _aura_turn_start(
            aura, (team == (1 - acting)[:, None]) & flip[:, None])
        hp, _aura_shield, aura, _aer = _aura_fire(
            hp, shield if has_shield else None, aura, grid, cell, team,
            _incoming_aura, power_eff, res_eff,
            _eff_max(max_hp, eroded) if has_erosion else max_hp, tables,
            eroded=eroded if has_erosion else None,
            erosion_bonus=(erosion_bonus if has_erosion else None),
            contrat_source=(contrat_source if has_contrat else None),
            contrat_rounds=(contrat_rounds if has_contrat else None),
            heals_flat=(heals_flat_state if has_heals_flat else None),
            res_base=res)
        if has_erosion:
            eroded = _aer
        if has_shield:
            shield = _aura_shield

    if has_state:
        # A flip is the incoming team's turn start, exactly like the legacy
        # body: positive durations count down there, -1 never decrements.
        incoming = ((team == (1 - acting)[:, None]) & alive
                    & (flip & still_running)[:, None])
        dec = incoming & (state_rounds > 0.0)
        state_rounds = jnp.where(dec, state_rounds - 1.0, state_rounds)
        state_id = jnp.where(dec & (state_rounds <= 0.0), 0.0, state_id)
        if has_timer_family:
            state_source = jnp.where(state_rounds > 0.0, state_source, 0.0)

    if has_timer_family:
        # Holder turn-start timer ticks at the flip, mirroring the team
        # body: HoT (TB) heal, clamp/immunity countdowns, and -- on
        # timer-only boards -- the cast-cooldown decrement. With limit
        # tables present `_limits_at_boundary` below sole-decrements
        # cast_cooldowns (with its cast_seen first-turn guard), exactly
        # as in the team body.
        incoming = ((team == (1 - acting)[:, None]) & alive
                    & (flip & still_running)[:, None])
        hot_now = incoming & (hot_rounds != 0.0)
        hp = jnp.minimum((_eff_max(max_hp, eroded) if has_erosion else max_hp), hp + jnp.where(hot_now, hot_heal, 0.0))
        hot_rounds = jnp.where(hot_now & (hot_rounds > 0.0), hot_rounds - 1.0, hot_rounds)
        hot_heal = jnp.where(hot_rounds != 0.0, hot_heal, 0.0)
        hot_source = jnp.where(hot_rounds != 0.0, hot_source, 0.0)
        clamp_min_rounds = jnp.where(incoming & (clamp_min_rounds > 0.0), clamp_min_rounds - 1.0, clamp_min_rounds)
        clamp_max_rounds = jnp.where(incoming & (clamp_max_rounds > 0.0), clamp_max_rounds - 1.0, clamp_max_rounds)
        immunity_rounds = jnp.where(incoming & (immunity_rounds > 0.0), immunity_rounds - 1.0, immunity_rounds)
        immunity_spell_id = jnp.where(immunity_rounds > 0.0, immunity_spell_id, 0.0)
        if not has_limits:
            dec_cd = incoming[:, :, None] & (cast_cooldowns > 0.0)
            cast_cooldowns = jnp.where(dec_cd, cast_cooldowns - 1.0, cast_cooldowns)

    hp = jnp.clip(hp, 0.0, (_eff_max(max_hp, eroded) if has_erosion else max_hp))
    if has_erosion:
        # Touch floor (w49-erosiontouch): erosion never kills -- any
        # fighter still above 0 HP after this step's damage stands at
        # cur >= 1 (the eff-max ceiling above is already floored at 1,
        # so this only lifts fractional-alive HP the erosion clamp
        # left below 1; damage kills at <= 0 stay dead).
        hp = jnp.where((hp > 0.0) & (hp < 1.0), 1.0, hp)
    alive = hp > 0.0
    if has_shield:
        shield = jnp.where(alive, shield, 0.0)
    if has_shield_expiry:
        # Death clears the expiry timer beside the pool (revive rules
        # must not resurrect shield timing, fidelity1).
        shield_rounds = jnp.where(alive, shield_rounds, 0.0)
    if has_shield_grants:
        # Death clears the grant records beside the pool
        # (w52-healshield; a revive must not resurrect shield timing).
        shield_grants = jnp.where(alive[:, :, None], shield_grants, 0.0)
        shield_grant_rounds = jnp.where(
            alive[:, :, None], shield_grant_rounds, 0.0)
        shield_grant_src = jnp.where(
            alive[:, :, None], shield_grant_src, -1.0)
    if has_summons:
        # Summons die with the summoner (w49-summonowner): the dead owner's
        # whole pool -- hp, damage, bodies -- is zeroed beside shield. This
        # final clear covers deaths the boundary phases (rules, DoT, glyphs,
        # strike) caused after the pre-strike clear; both clears are the
        # same `where(alive, ...)` so a revived caster keeps nothing either
        # way (its pool was already zeroed pre-strike or stays zero here).
        pool_hp = jnp.where(alive, pool_hp, 0.0)
        pool_dmg = jnp.where(alive, pool_dmg, 0.0)
        if has_rules:
            pool_bodies = jnp.where(alive, pool_bodies, 0.0)
    if has_erosion:
        # Death clears the 776 bonus beside shield/buff pools (a revive
        # must not resurrect the rate); erosion_total itself persists
        # for the fight -- the eroded ceiling survives death/revive.
        erosion_bonus = jnp.where(alive, erosion_bonus, 0.0)
        erosion_rounds = jnp.where(alive, erosion_rounds, 0.0)
        erosion_actor_src = jnp.where(alive, erosion_actor_src, -1.0)
    if has_parry:
        # Death clears the parry pool beside the 776 bonus (a revive
        # must not resurrect the readiness).
        parry_ap = jnp.where(alive, parry_ap, 0.0)
        parry_mp = jnp.where(alive, parry_mp, 0.0)
        parry_rounds = jnp.where(alive, parry_rounds, 0.0)
        parry_duration = jnp.where(alive, parry_duration, 0.0)
        parry_mask = jnp.where(alive, parry_mask, 0.0)
        # Standing instant-parry carriage clears beside the pool; the
        # spec-seeded base fold is a characteristic, not a buff, and
        # survives (rides the state passthrough).
        parry_stand_ap = jnp.where(alive, parry_stand_ap, 0.0)
        parry_stand_mp = jnp.where(alive, parry_stand_mp, 0.0)
        parry_stand_rounds = jnp.where(alive, parry_stand_rounds, 0.0)
    if has_invis:
        # Death clears invisibility beside the pools (revive does not
        # restore it -- invisspec §1.5.6).
        invis_rounds = jnp.where(alive, invis_rounds, 0.0)
        invis_level = jnp.where(alive, invis_level, 0.0)
    if grid is not None:
        # Positional death-clear beside shield: a dead slot keeps no
        # history, and a carried actor whose carrier died is dropped.
        _carrier_alive = jnp.take_along_axis(
            alive, jnp.clip(carried_by, 0, cell.shape[1] - 1), axis=1)
        carried_by = jnp.where((carried_by >= 0) & alive & _carrier_alive,
                               carried_by, -1)
        prev_cell = jnp.where(alive, prev_cell, -1)
    if has_pools:
        # Death clears every buff/range pool beside shield: revive rules
        # must not resurrect buffs.
        _dead = ~alive
        resist_mod = jnp.where(_dead[:, :, None], 0.0, resist_mod)
        power_mod = jnp.where(_dead, 0.0, power_mod)
        range_mod = jnp.where(_dead, 0.0, range_mod)
        range_spell_mod = jnp.where(_dead, 0.0, range_spell_mod)
        range_spell_ref = jnp.where(_dead, 0.0, range_spell_ref)
        range_lock_ref = jnp.where(_dead, 0.0, range_lock_ref)
        range_lock_val = jnp.where(_dead, 0.0, range_lock_val)
        resist_rounds = jnp.where(_dead, 0.0, resist_rounds)
        power_rounds = jnp.where(_dead, 0.0, power_rounds)
        range_rounds = jnp.where(_dead, 0.0, range_rounds)
        range_spell_rounds = jnp.where(_dead, 0.0, range_spell_rounds)
        resist_source = jnp.where(_dead, 0.0, resist_source)
        power_source = jnp.where(_dead, 0.0, power_source)
        range_source = jnp.where(_dead, 0.0, range_source)
        range_spell_source = jnp.where(_dead, 0.0, range_spell_source)
        resist_actor_src = jnp.where(_dead, -1.0, resist_actor_src)
        power_actor_src = jnp.where(_dead, -1.0, power_actor_src)
        range_actor_src = jnp.where(_dead, -1.0, range_actor_src)
        range_spell_actor_src = jnp.where(_dead, -1.0, range_spell_actor_src)
    if has_mult:
        # Death clears the multiplier pools beside the buff pools.
        _dead_m = ~alive
        dealt_mult = jnp.where(_dead_m[:, :, None], 0.0, dealt_mult)
        received_mult = jnp.where(_dead_m[:, :, None], 0.0, received_mult)
        dealt_mult_rounds = jnp.where(_dead_m, 0.0, dealt_mult_rounds)
        received_mult_rounds = jnp.where(_dead_m, 0.0, received_mult_rounds)
    if has_triggers:
        # Death clears the trigger slots beside the pools, seq twin of
        # the team clear (see there).
        _tdead = ~alive
        punishment_accum = jnp.where(_tdead, 0.0, punishment_accum)
        punishment_cap = jnp.where(_tdead, 0.0, punishment_cap)
        charge_mod = jnp.where(_tdead, 0.0, charge_mod)
        charge_ref = jnp.where(_tdead, 0.0, charge_ref)
        charge_rounds = jnp.where(_tdead, 0.0, charge_rounds)
    acted = (team == acting[:, None])
    _pb = flip[:, None] & acted
    # ap/mp expiry is post-decrement at this flip, exactly like the team
    # body and `_pool_tick` below: checking rounds==0 before the decrement
    # zeroed the mod one holder turn late, because the next refill flip
    # belongs to the other team (`_pb` false for the holder there), so a
    # duration-2 mod refilled for three holder turns. A -1 permanent
    # timer is outside the >=0 expiry domain and never decrements.
    _old_mod_rounds = mod_rounds
    mod_rounds = jnp.where(_pb & (mod_rounds > 0),
                           jnp.maximum(mod_rounds - 1, 0), mod_rounds)
    expired = _pb & (_old_mod_rounds >= 0.0) & (mod_rounds <= 0.0)
    ap_mod = jnp.where(expired, 0.0, ap_mod)
    mp_mod = jnp.where(expired, 0.0, mp_mod)
    if has_shield_expiry:
        # Shield expiry mirror tick at the flip that closes the
        # holder's turn, seq twin of the team block (fidelity1 timer;
        # w52-healshield: with grant state carried the mirror tick
        # drives no pool -- grants tick at source turn starts below,
        # beside the other source-anchored pools).
        shield_rounds, _mirr_pool = _pool_tick(shield_rounds, shield, _pb)
        if not has_shield_grants:
            shield = _mirr_pool
    if has_charge:
        # Seq twin of the team charge tick (see there).
        charge_rounds, charge_mod = _pool_tick(charge_rounds, charge_mod, _pb)
        charge_ref = jnp.where(charge_rounds == 0.0, 0.0, charge_ref)
    if has_parry:
        # Parry pool tick at the flip closing the holder's turn,
        # seq twin of the team acted tick.
        _pr_nr, parry_ap = _pool_tick(parry_rounds, parry_ap, _pb)
        _, parry_mp = _pool_tick(parry_rounds, parry_mp, _pb)
        parry_rounds = _pr_nr
        parry_mask = jnp.where(parry_rounds == 0.0, 0.0, parry_mask)
        # Standing instant-parry carriage, seq twin (w52-healshield).
        _ps_nr, parry_stand_ap = _pool_tick(
            parry_stand_rounds, parry_stand_ap, _pb)
        _, parry_stand_mp = _pool_tick(
            parry_stand_rounds, parry_stand_mp, _pb)
        parry_stand_rounds = _ps_nr
    if has_invis:
        # Seq twin of the team acted-boundary invisibility tick.
        invis_rounds, invis_level = _pool_tick(invis_rounds, invis_level, _pb)
    if has_mult:
        # Multiplier pools tick at the flip closing the holder's turn
        # (`_pb`), seq twin of the team acted-boundary call.
        dealt_mult_rounds, dealt_mult = _pool_tick(
            dealt_mult_rounds, dealt_mult, _pb)
        received_mult_rounds, received_mult = _pool_tick(
            received_mult_rounds, received_mult, _pb)
    if has_contrat:
        # Contrat pools tick at the flip closing the holder's turn
        # (`_pb`), seq twin of the team acted-boundary call.
        (contrat_source, contrat_rounds, contractueur_target,
         contrat_hp_cut, contrat_hp_rounds,
         hp) = _contrat_boundary(
             contrat_source, contrat_rounds, contractueur_target,
             contrat_hp_cut, contrat_hp_rounds, hp,
             _eff_max(max_hp, eroded) if has_erosion else max_hp,
             alive, _pb)
    # Buff/range pool + 776 ticks are source-anchored and need this
    # micro-step's turn-start destination (`new_turn_pos` below): they
    # run there, after the destination is known (w49-damageorder).
    next_acting = jnp.where(flip, 1 - acting, acting)
    next_team_acts = (team == next_acting[:, None]) & alive
    ap = jnp.where(flip[:, None] & next_team_acts,
                   jnp.maximum(state["ap_max"] + ap_mod, 0.0), ap)
    mp = jnp.where(flip[:, None] & next_team_acts,
                   jnp.maximum(state["mp_max"] + mp_mod, 0.0), mp)
    if has_rules:
        triggered = _rule_ap_trigger(ap, alive, team, 1 - acting, rule_kind,
                                     rule_p1, rule_p2, rule_p3, rule_window)
        rule_window = jnp.where((flip & ~state["done"])[:, None], triggered, rule_window)
    actor_done = jnp.where(flip[:, None] & next_team_acts, False, actor_done)
    moved = jnp.where(flip[:, None] & next_team_acts, False, moved)
    if grid is not None:
        # Flip-stamp for the whole incoming team (seq twin of the team
        # next_team_acts stamp; per-holder stamping is a known v1 residual).
        turn_start_cell = jnp.where(
            flip[:, None] & next_team_acts, cell, turn_start_cell)
    if has_limits:
        # The flip is the incoming team's turn start, on the same boundary
        # as the refill above (see `_limits_at_boundary`): every incoming
        # actor's counts reset and cooldowns spend one turn exactly once,
        # however many micro-steps their turn spans.
        (cast_turn_counts, cast_target_counts, cast_cooldowns,
         cast_turn_seen) = _limits_at_boundary(
             cast_turn_counts, cast_target_counts, cast_cooldowns,
             cast_turn_seen, flip[:, None] & next_team_acts)
    cand_next = alive & (team == next_acting[:, None]) & ~actor_done
    first_of_next = jnp.argmax(cand_next.astype(jnp.int32), axis=1).astype(jnp.int32)
    new_turn_pos = jnp.where(flip, first_of_next,
                             jnp.where(advance, first_next, turn_pos))
    if has_pools or has_erosion:
        # Source-anchored ticking (w49-damageorder; client
        # script.js:60086 turn-start decrement, L60753-64): this
        # micro-step's turn-start event is the transition to
        # `new_turn_pos` (`advance` covers both the within-team advance
        # and the flip, whose dest is the incoming team's first actor).
        # An entry spends a round at its SOURCE actor's turn start;
        # dead/missing/unrecorded sources (-1) fall back to the HOLDER's
        # turn start (L60764). Runs before the out dict only -- pools are
        # folded at step entry, so expiry bites from the next micro-step,
        # exactly as the old flip tick did. Permanent -1 never ticks.
        _evt = advance | flip
        if has_pools:
            resist_rounds, resist_mod = _pool_tick(
                resist_rounds, resist_mod,
                _pool_boundary_seq(alive, resist_actor_src, new_turn_pos, _evt))
            resist_source = jnp.where(resist_rounds == 0.0, 0.0, resist_source)
            resist_actor_src = jnp.where(resist_rounds == 0.0, -1.0, resist_actor_src)
            power_rounds, power_mod = _pool_tick(
                power_rounds, power_mod,
                _pool_boundary_seq(alive, power_actor_src, new_turn_pos, _evt))
            power_source = jnp.where(power_rounds == 0.0, 0.0, power_source)
            power_actor_src = jnp.where(power_rounds == 0.0, -1.0, power_actor_src)
            if has_punishment:
                # Punishment rides power_rounds (TRIGGER_TABLES): its
                # cap+accumulator expire on this source-anchored tick,
                # seq twin of the team expiry clear (see there).
                _pexp = power_rounds == 0.0
                punishment_accum = jnp.where(_pexp, 0.0, punishment_accum)
                punishment_cap = jnp.where(_pexp, 0.0, punishment_cap)
            range_rounds, range_mod = _pool_tick(
                range_rounds, range_mod,
                _pool_boundary_seq(alive, range_actor_src, new_turn_pos, _evt))
            range_spell_rounds, range_spell_mod = _pool_tick(
                range_spell_rounds, range_spell_mod,
                _pool_boundary_seq(alive, range_spell_actor_src, new_turn_pos, _evt))
            range_spell_ref = jnp.where(range_spell_rounds == 0.0, 0.0, range_spell_ref)
            range_source = jnp.where(range_rounds == 0.0, 0.0, range_source)
            range_actor_src = jnp.where(range_rounds == 0.0, -1.0, range_actor_src)
            range_spell_source = jnp.where(
                range_spell_rounds == 0.0, 0.0, range_spell_source)
            range_spell_actor_src = jnp.where(
                range_spell_rounds == 0.0, -1.0, range_spell_actor_src)
        if has_erosion:
            # 776 ticks at the ATTACKER's (source's) turn start, seq
            # twin of the team boundary above.
            erosion_rounds, erosion_bonus = _pool_tick(
                erosion_rounds, erosion_bonus,
                _pool_boundary_seq(alive, erosion_actor_src, new_turn_pos, _evt))
            erosion_actor_src = jnp.where(erosion_rounds == 0.0, -1.0,
                                          erosion_actor_src)
    if has_shield_grants:
        # Per-grant shield expiry at the SOURCE's turn start, seq
        # twin of the team grant tick (w52-healshield): runs beside
        # the other source-anchored pools on this micro-step's
        # turn-start event, independent of the pools/erosion gate so
        # a shield-only board still ticks.
        (shield_grants, shield_grant_rounds, shield_grant_src,
         shield) = _shield_grant_tick_seq(
             shield_grants, shield_grant_rounds, shield_grant_src,
             shield, alive, new_turn_pos, advance | flip)
    next_round = state["round"] + (flip & (acting == 1)).astype(jnp.int32)
    team_alive = jnp.stack([
        jnp.any(alive & (team == t), axis=1) for t in range(2)], axis=1)
    # A board already done stays terminal: without this, frozen steps at a
    # round-cap draw (flip False while frozen) recomputed winner=-1 and
    # overwrote the draw, so finished fights read as unfinished.
    terminal = state["done"] | (~team_alive[:, 0]) | (~team_alive[:, 1]) \
        | (flip & (next_round >= cfg.max_rounds))
    both_dead = (~team_alive[:, 0]) & (~team_alive[:, 1])
    winner = jnp.where(
        terminal,
        jnp.where(both_dead, 2,
                  jnp.where(~team_alive[:, 0], 1,
                            jnp.where(~team_alive[:, 1], 0, 2))),
        -1).astype(jnp.int32)
    done = state["done"] | terminal
    final_acting = jnp.where(done, acting, next_acting)
    out = {**state, "hp": hp, "ap": ap, "mp": mp, "ap_mod": ap_mod, "mp_mod": mp_mod,
           "mod_rounds": mod_rounds, "dist": dist, "dist_scalar_legacy": dist_legacy,
           "alive": alive,
           "acting_team": final_acting, "round": next_round, "done": done,
           "winner": jnp.where(done, winner, state["winner"]),
           "turn_pos": new_turn_pos, "actor_done": actor_done, "moved": moved}
    if has_summons:
        out["pool_hp"] = pool_hp
        out["pool_dmg"] = pool_dmg
    if has_dot:
        out["dot_rounds"] = dot_rounds
        out["dot_damage"] = dot_damage
        if has_dot_elem:
            out["dot_damage_elem"] = dot_damage_elem
    if has_dot_eot:
        out["dot_eot_rounds"] = dot_eot_rounds
        out["dot_eot_damage"] = dot_eot_damage
        if has_dot_eot_elem:
            out["dot_eot_damage_elem"] = dot_eot_damage_elem
    if has_state:
        out["state_id"] = state_id
        out["state_rounds"] = state_rounds
    if has_shield:
        out["shield"] = shield
    if has_shield_expiry:
        out["shield_rounds"] = shield_rounds
    if has_shield_grants:
        out["shield_grants"] = shield_grants
        out["shield_grant_rounds"] = shield_grant_rounds
        out["shield_grant_src"] = shield_grant_src
    if has_erosion:
        out["erosion_total"] = eroded
        out["erosion_bonus"] = erosion_bonus
        out["erosion_rounds"] = erosion_rounds
        out["erosion_actor_src"] = erosion_actor_src
    if has_parry:
        out["parry_ap"] = parry_ap
        out["parry_mp"] = parry_mp
        out["parry_rounds"] = parry_rounds
        out["parry_duration"] = parry_duration
        out["parry_trigger_mask"] = parry_mask
        out["parry_stand_ap"] = parry_stand_ap
        out["parry_stand_mp"] = parry_stand_mp
        out["parry_stand_rounds"] = parry_stand_rounds
    if has_invis:
        out["invis_rounds"] = invis_rounds
        out["invis_level"] = invis_level
    if has_contrat:
        out["contrat_source"] = contrat_source
        out["contrat_rounds"] = contrat_rounds
        out["contractueur_target"] = contractueur_target
        out["contrat_hp_cut"] = contrat_hp_cut
        out["contrat_hp_rounds"] = contrat_hp_rounds
    if has_pools:
        out["resist_mod"] = resist_mod
        out["power_mod"] = power_mod
        out["range_mod"] = range_mod
        out["range_spell_mod"] = range_spell_mod
        out["range_spell_ref"] = range_spell_ref
        out["range_lock_ref"] = range_lock_ref
        out["range_lock_val"] = range_lock_val
        out["resist_rounds"] = resist_rounds
        out["power_rounds"] = power_rounds
        out["range_rounds"] = range_rounds
        out["range_spell_rounds"] = range_spell_rounds
        out["resist_source"] = resist_source
        out["power_source"] = power_source
        out["range_source"] = range_source
        out["range_spell_source"] = range_spell_source
        out["resist_actor_src"] = resist_actor_src
        out["power_actor_src"] = power_actor_src
        out["range_actor_src"] = range_actor_src
        out["range_spell_actor_src"] = range_spell_actor_src
    if has_mult:
        out["dealt_mult"] = dealt_mult
        out["received_mult"] = received_mult
        out["dealt_mult_rounds"] = dealt_mult_rounds
        out["received_mult_rounds"] = received_mult_rounds
    if has_triggers:
        out["punishment_accum"] = punishment_accum
        out["punishment_cap"] = punishment_cap
        out["charge_mod"] = charge_mod
        out["charge_ref"] = charge_ref
        out["charge_rounds"] = charge_rounds
    if has_limits:
        out["cast_turn_counts"] = cast_turn_counts
        out["cast_target_counts"] = cast_target_counts
        out["cast_fight_counts"] = cast_fight_counts
        out["cast_cooldowns"] = cast_cooldowns
        out["cast_turn_seen"] = cast_turn_seen
    if has_state or has_timer_family:
        out["state_id"] = state_id
        out["state_rounds"] = state_rounds
    if has_timer_family:
        out["state_source"] = state_source
        out["dot_source"] = dot_source
        out["dot_eot_source"] = dot_eot_source
        out["hot_rounds"] = hot_rounds
        out["hot_heal"] = hot_heal
        out["hot_source"] = hot_source
        out["hot_eot_rounds"] = hot_eot_rounds
        out["hot_eot_heal"] = hot_eot_heal
        out["hot_eot_source"] = hot_eot_source
        out["clamp_min_rounds"] = clamp_min_rounds
        out["clamp_max_rounds"] = clamp_max_rounds
        out["immunity_spell_id"] = immunity_spell_id
        out["immunity_rounds"] = immunity_rounds
        out["cast_cooldowns"] = cast_cooldowns
    if has_rules:
        out["rule_window"] = rule_window
        out["rule_progress"] = rule_progress
        out["res_strip"] = res_strip
        out["strip_rounds"] = strip_rounds
        out["boss_dmg_taken"] = boss_dmg_taken
        out["elem_mask"] = elem_mask
        out["ap_spent"] = ap_spent
        if has_summons:
            out["pool_bodies"] = pool_bodies
    if grid is not None:
        out["cell"] = cell
        out["prev_cell"] = prev_cell
        out["turn_start_cell"] = turn_start_cell
        out["carried_by"] = carried_by
        if has_zone:
            _zones_to_out(out, zones)
        if has_aura:
            (out["aura_active"], out["aura_radius"], out["aura_base_radius"],
             out["aura_anchor"], out["aura_detached"], out["aura_elem"],
             out["aura_spell_slot"], out["aura_spell_id"],
             out["aura_stride"], out["aura_blocks"], out["aura_rounds"],
             out["aura_triggered"]) = aura
    return out


def _seq_next_pass_only(state, tables, cfg):
    """[B] True where the `turn_pos` actor's `action_masks` spell mask
    offers no real spell (pass slot only). Reuses `action_masks`
    itself -- the one legality source -- instead of re-deriving
    range/AP/limit legality here."""
    masks = action_masks(state, tables, cfg)
    any_real = jnp.any(masks["spell"][:, :, :cfg.spells], axis=2)
    cur_real = _gather_target(any_real, state["turn_pos"])
    cur_act = _gather_target(masks["actor"], state["turn_pos"])
    return cur_act & ~cur_real


def _step_sequential_absorb_forced_pass(state, actions, tables, cfg, key=None):
    """One caller micro-step plus absorbed forced-pass micros.

    Applies `actions` through `_step_sequential` exactly once, then
    loops synthetic hold+pass micros (move=1, spell=pass, target=0)
    while a board's next actor is pass-only per `_seq_next_pass_only`.
    Absorbed micros are full `_step_sequential` calls, so every flip,
    expiry, refill and round tick inside them fires exactly as the
    flag-off manual loop would. Stops per board at the first of: done,
    a real (non-pass-only) next actor, the SECOND team flip in this
    call, or `_ABSORB bound` absorbed micros. The one-flip cap (the
    caller's own micro included) is a collector contract, not an env
    one: train.py's PBRS gamma infers flips from the collected
    acting-team sequence (`_pbrs_gamma`), which is exact iff each
    collected transition spans at most one flip; a state key stamping
    the true flip count would lift the cap (follow-up slice).

    Boards converge at different micros inside one batched loop:
    converged boards are frozen by handing `_step_sequential` a
    synthetic `done=True` state (its `still_running` gate makes the
    step a no-op; the only fields it rewrites are `done`/`winner`,
    restored from the snapshot taken at convergence). Bound: at most
    `2 * cfg.n_actors` absorbed micros per call -- one full round of
    passes (each actor once per team-turn, both teams; cf. the
    worst-case accounting at train.py's sequential `length`). There
    is no pre-existing micro guard in `_step_sequential` to reuse
    (`_GRID_MAX_STEPS` caps grid descent only), so the bound is
    stated here on `Config.n_actors`."""
    pass_index = cfg.spells
    bound = 2 * int(cfg.n_actors)
    first = _step_sequential(state, actions, tables, cfg, key=key)
    flips = (first["acting_team"] != state["acting_team"]) & ~first["done"]
    converged = first["done"] | flips | ~_seq_next_pass_only(first, tables, cfg)
    saved_done = first["done"]
    saved_winner = first["winner"]
    batch = first["hp"].shape[0]
    synth = {
        "move": jnp.ones((batch, cfg.n_actors), dtype=jnp.int32),
        "spell": jnp.full((batch, cfg.n_actors), pass_index, dtype=jnp.int32),
        "target": jnp.zeros((batch, cfg.n_actors), dtype=jnp.int32),
    }
    if "dest" in actions:
        # Hold+pass never walks or lands a cast, so the dest head is
        # inert; hand back the own-cell raw anyway so dest boards
        # trace the same action keys as the manual loop.
        synth["dest"] = jnp.full(
            (batch, cfg.n_actors), _DEST_CENTER_CELL, dtype=jnp.int32)

    def _cond(carry):
        _st, conv, _fl, _sd, _sw, cnt = carry
        return jnp.any(~conv) & (cnt < bound)

    def _body(carry):
        st, conv, fl, sd, sw, cnt = carry
        absorb = ~conv
        frozen = dict(st)
        frozen["done"] = jnp.where(conv, True, st["done"])
        frozen["winner"] = jnp.where(conv, sw, st["winner"])
        nxt = _step_sequential(frozen, synth, tables, cfg, key=key)
        fl_now = absorb & (nxt["acting_team"] != st["acting_team"])
        fl = fl + fl_now.astype(fl.dtype)
        newly = absorb & (nxt["done"] | (fl >= 1)
                          | ~_seq_next_pass_only(nxt, tables, cfg))
        conv = conv | newly
        sd = jnp.where(newly, nxt["done"], sd)
        sw = jnp.where(newly, nxt["winner"], sw)
        return nxt, conv, fl, sd, sw, cnt + 1

    init = (first, converged, flips.astype(jnp.int32), saved_done,
            saved_winner, jnp.zeros((), dtype=jnp.int32))
    (out, conv, _fl, sd, sw, _cnt) = jax.lax.while_loop(_cond, _body, init)
    out = dict(out)
    out["done"] = jnp.where(conv, sd, out["done"])
    out["winner"] = jnp.where(conv, sw, out["winner"])
    return out


def observe(state: Dict[str, jax.Array], tables: Dict[str, jax.Array],
            cfg: Config,
            acting_team: Optional[jax.Array] = None,
            blind: Tuple[str, ...] = ()) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Per-actor tokens [B,N,F], a global vector [B,G], and the attention mask.

    Everything is expressed relative to the acting team: the same weights play
    both sides, which is what makes self-play symmetric.

    `blind` zeroes named feature *blocks* while leaving the widths alone: `"mechanics"` clears the
    five kill/push/AP/MP/duration numbers per spell, `"summons"` the three body numbers, `"pool"` the
    four swarm globals, `"cell"` the five own-cell numbers (S6 block below). This is the input-ablation knob, and it is not the same thing as zeroing the
    table columns: `heuristic.py` prices an instant kill at 1e6 and `step` spends every one of those
    columns, so clearing the tables changes the world being played, while clearing the observation
    changes only what the network is told about it. Measured 2026-11-06: a corpus with the eight
    columns zeroed produced *different winners* on 64 boards under the scripted line, which is exactly
    why an ablation arm must be built here and not in the data.
    """
    team = state["team"]
    acting = state["acting_team"] if acting_team is None else acting_team
    same = (team == acting[:, None])
    alive = state["alive"]
    # Erosion boards read hp against the EFFECTIVE ceiling (base minus
    # permanent erosion) so the policy sees the eroded bar it has to
    # kill through; at fight start erosion is 0 and this is exactly the
    # base-max ratio every shipped checkpoint was trained on. Widths
    # unchanged either way (the bonus itself stays physics-only).
    _hp_denom = state["max_hp"]
    if "erosion_total" in state and getattr(cfg, "erosion", True):
        _hp_denom = _eff_max(state["max_hp"], state["erosion_total"])
    hp_ratio = state["hp"] / jnp.maximum(_hp_denom, 1.0)
    ap_ratio = state["ap"] / jnp.maximum(state["ap_max"], 1.0)
    mp_ratio = state["mp"] / jnp.maximum(state["mp_max"], 1.0)

    # Power sits at offset 7 of the actor block. Scalar power emits the one
    # legacy feature there (width 13, bit-identical for every shipped
    # checkpoint); a per-element vector [B, N, 5] expands that one slot into
    # five -- one per element, env order -- for width 17, gated batch-uniform
    # on `power.ndim == 3` exactly like the summon/rule presence gates. The
    # five resist numbers after it shift by +4 on a vector board.
    dist_feat = dist_summary(state, cfg) / float(cfg.max_dist)
    actor_head = [
        same.astype(jnp.float32),
        alive.astype(jnp.float32),
        hp_ratio,
        ap_ratio,
        mp_ratio,
        dist_feat,
        jnp.clip(state["initiative"] / 100.0, 0.0, 1.0),
    ]
    # Obs folds the live pools into the same slots (widths unchanged):
    # power/resist read effective values, spell rmax reads rmax_eff below.
    _obs_power = state["power"]
    _obs_res = state["res"]
    if "power_mod" in state:
        _obs_power = (_obs_power + state["power_mod"][:, :, None]
                      if _obs_power.ndim == 3 else _obs_power + state["power_mod"])
    if "resist_mod" in state:
        _obs_res = _obs_res + state["resist_mod"]
    if state["power"].ndim == 3:
        power_feats = [jnp.clip(_obs_power[..., k] / 200.0, 0.0, 1.0)
                       for k in range(state["power"].shape[2])]
    else:
        power_feats = [jnp.clip(_obs_power / 200.0, 0.0, 1.0)]
    base = jnp.stack(
        actor_head + power_feats
        + [_obs_res[..., k] / 100.0 for k in range(5)], axis=-1)

    # The boss-rule block is presence-gated exactly like the mech/summon columns: a corpus
    # without `rule_kind` keeps its old observation width, so every shipped checkpoint still
    # reads the numbers it was trained on.
    has_rules = "rule_kind" in state
    if has_rules:
        kind = state["rule_kind"]
        one_hot = jnp.stack(
            [(kind == k).astype(jnp.float32) for k in range(len(RULE_KINDS))], axis=-1)
        base = jnp.concatenate(
            [base, one_hot,
             (state["rule_window"] / 8.0)[..., None],
             (state["rule_progress"] / 8.0)[..., None]], axis=-1)

    # Spell columns are static per sample but batched: [B,N,S]. Damage and
    # heal are log-scaled: at level 60 the old linear clip saturated most
    # damage spells at the same value, so the policy could not rank them.
    ap_safe = jnp.maximum(tables["spell_ap"], 1.0)
    _obs_rmax = _rmax_eff_grid(state, tables, tables["spell_rmax"])
    spell_feats = jnp.stack([
        tables["spell_ap"] / 12.0,
        tables["spell_rmin"] / float(cfg.max_dist),
        _obs_rmax / float(cfg.max_dist),
        jnp.log1p(tables["spell_damage"]) / jnp.log(301.0),
        jnp.log1p(tables["spell_heal"]) / jnp.log(301.0),
        jnp.clip(tables["spell_element"] / 5.0, 0.0, 1.0),
        tables["spell_ally"].astype(jnp.float32),
        jnp.log1p(tables["spell_damage"] / ap_safe) / jnp.log(61.0),
        jnp.log1p(tables["spell_heal"] / ap_safe) / jnp.log(61.0),
    ], axis=-1)                                           # [B,N,S,9]
    # What the cast puts on the board, as the client's own tables say it: an instant kill, the
    # cells pushed or pulled, the AP/MP it takes or gives and for how many rounds. Emitted only
    # when the corpus carries the columns, so a board built before them keeps the 9-number spell
    # token and every checkpoint trained on that width still reads its own observation.
    if all(key in tables for key in MECH_TABLES):
        mech = jnp.stack([
            tables["spell_kill"].astype(jnp.float32),
            tables["spell_push"] / float(cfg.max_dist),
            tables["spell_ap_delta"] / 6.0,
            tables["spell_mp_delta"] / 4.0,
            tables["spell_duration"] / 5.0,
        ], axis=-1)
        spell_feats = jnp.concatenate(
            [spell_feats, mech * (0.0 if "mechanics" in blind else 1.0)], axis=-1)  # [B,N,S,14]
    # What a cast adds to the board as bodies, and how strong each body is -- the same three numbers
    # the environment spends, in the same presence-gated style, so a policy that has to decide
    # whether to summon or to hit is told what summoning buys.
    if all(key in tables for key in SUMMON_TABLES):
        swarm = jnp.stack([
            jnp.clip(tables["spell_summon_bodies"] / 8.0, 0.0, 1.0),
            jnp.log1p(tables["spell_summon_hp"]) / jnp.log(3001.0),
            jnp.log1p(tables["spell_summon_damage"]) / jnp.log(301.0),
        ], axis=-1)
        spell_feats = jnp.concatenate(
            [spell_feats, swarm * (0.0 if "summons" in blind else 1.0)], axis=-1)  # [B,N,S,17]
    b, n, s_dim, f_dim = spell_feats.shape
    obs = jnp.concatenate(
        [base, spell_feats.reshape(b, n, s_dim * f_dim)], axis=-1)
    # S6 own-cell block, end-appended after the spell block so every legacy
    # feature keeps its index in every layout. Presence-gated on the
    # `cell_obs` spec marker alone (never `"cell" in state`: grid physics
    # stamps cells on packs that must keep their legacy width); a marked
    # state without cells emits a zero block at the same width.
    if "cell_obs" in state:
        obs = jnp.concatenate([obs, _cell_block(state, cfg, blind)], axis=-1)

    ours = alive & same
    theirs = alive & ~same
    def _mean(values, mask):
        count = jnp.maximum(jnp.sum(mask, axis=1), 1.0)
        return jnp.sum(jnp.where(mask, values, 0.0), axis=1) / count

    glob = [
        jnp.sum(ours, axis=1) / float(cfg.allies),
        jnp.sum(theirs, axis=1) / float(cfg.enemies),
        state["round"] / float(cfg.max_rounds),
        _mean(hp_ratio, ours),
        _mean(hp_ratio, theirs),
        _mean(dist_feat, ours),
        _mean(dist_feat, theirs),
        _mean(ap_ratio, ours),
        _mean(ap_ratio, theirs),
    ]
    if "pool_hp" in state:
        # Each side's swarm, as a share of the same ceiling `step` caps it with, so the network can
        # read "the boss is behind 1,200 HP of bodies" rather than infer it from an attack that
        # mysteriously did no damage. Per-owner pools [B, N] aggregate over ALIVE owners per
        # team (w49-summonowner): width and denominator (team base-max sum) unchanged.
        cap = jnp.stack([jnp.sum(state["max_hp"] * (team == t), axis=1)
                         for t in range(2)], axis=1)
        safe = jnp.maximum(cap, 1.0)
        _ph0 = jnp.sum(jnp.where(alive & (team == 0), state["pool_hp"], 0.0), axis=1)
        _ph1 = jnp.sum(jnp.where(alive & (team == 1), state["pool_hp"], 0.0), axis=1)
        _pd0 = jnp.sum(jnp.where(alive & (team == 0), state["pool_dmg"], 0.0), axis=1)
        _pd1 = jnp.sum(jnp.where(alive & (team == 1), state["pool_dmg"], 0.0), axis=1)
        glob += [_ph0 / safe[:, 0], _ph1 / safe[:, 1],
                 _pd0 / safe[:, 0], _pd1 / safe[:, 1]]
        if "pool" in blind:
            glob = glob[:-4] + [z * 0.0 for z in glob[-4:]]
    if has_rules:
        kind = state["rule_kind"]
        win_holder = ((kind == _R_INVULN) | (kind == _R_SUMMON_VULN)) & alive
        win_count = jnp.maximum(jnp.sum(win_holder, axis=1), 1.0)
        mean_window = jnp.sum(jnp.where(win_holder, state["rule_window"], 0.0),
                              axis=1) / win_count
        invuln_ratio = jnp.sum(
            jnp.where(win_holder, (state["rule_window"] <= 0.0).astype(jnp.float32), 0.0),
            axis=1) / win_count
        rf = state["round"].astype(jnp.float32)
        ref_holder = (kind == _R_REFLECT) & alive
        ref_active = (ref_holder & (rf[:, None] < state["rule_p1"])
                      & ((state["rule_p3"] == 0.0)
                         | (jnp.mod(rf[:, None], 2.0) == jnp.mod(state["rule_p3"], 2.0))))
        ref_count = jnp.maximum(jnp.sum(ref_holder, axis=1), 1.0)
        reflect_ratio = jnp.sum(ref_active.astype(jnp.float32), axis=1) / ref_count
        boss0 = jnp.any((kind != 0) & (team == 0), axis=1)
        boss1 = jnp.any((kind != 0) & (team == 1), axis=1)
        if "pool_hp" in state:
            cap = jnp.stack([jnp.sum(state["max_hp"] * (team == t), axis=1)
                             for t in range(2)], axis=1)
            safe = jnp.maximum(cap, 1.0)
            s0 = jnp.sum(jnp.where(alive & (team == 0), state["pool_hp"], 0.0),
                         axis=1) / safe[:, 0]
            s1 = jnp.sum(jnp.where(alive & (team == 1), state["pool_hp"], 0.0),
                         axis=1) / safe[:, 1]
        else:
            s0 = jnp.zeros_like(rf)
            s1 = jnp.zeros_like(rf)
        boss_count = jnp.maximum(boss0.astype(jnp.float32) + boss1.astype(jnp.float32), 1.0)
        boss_summon = (boss0.astype(jnp.float32) * s0
                       + boss1.astype(jnp.float32) * s1) / boss_count
        glob += [mean_window, invuln_ratio, reflect_ratio, boss_summon]
    glob = jnp.stack(glob, axis=-1)
    attn_mask = alive
    return obs, glob, attn_mask


def _dest_mask(state, tables, cfg, act, ctx):
    """Legal raw dest indices [B, N, 560] for the S5 dest head.

    A raw index is legal when its decoded absolute cell (actor point
    + displacement, else -1) is on-lattice, walkable in the row's
    arena, not occupied by a living non-carried actor other than the
    mover, and reachable: arena BFS distance from the actor's cell
    within its MP (walk reach), or -- when the actor's kit carries a
    teleport-kind1 spell -- any such cell (teleport reach; per-spell
    range/AP stay step-enforced, the mask is per-actor like the move
    head). Non-grid rows get an all-False mask: dest sampling there
    is uniform noise `step` ignores, and the dest logp is the
    constant -log(560) with zero gradient (pairwise inert)."""
    batch, n = act.shape
    if ctx is None:
        return jnp.zeros((batch, n, 560), dtype=bool)
    own = ctx["cell"]
    abs_tab = _dest_abs_table(own)                              # [B,N,560]
    p = ctx["wstack"].shape[0]
    arena_b = jnp.broadcast_to(ctx["arena"][:, None, None], abs_tab.shape)
    walk = jnp.take(ctx["wstack"].reshape(-1),
                    jnp.clip(arena_b, 0, p - 1) * 560
                    + jnp.clip(abs_tab, 0, 559)).astype(bool)
    carried = state.get("carried_by",
                        jnp.full((batch, n), -1, dtype=jnp.int32))
    occ_src = state["alive"] & (carried < 0)                    # [B,N] movers' blockers
    idx = jnp.arange(n)
    occ = jnp.any(occ_src[:, None, None, :]
                  & (abs_tab[..., None] == own[:, None, None, :])
                  & (idx[None, :, None, None] != idx[None, None, None, :]),
                  axis=-1)
    dists = _grid_pair(ctx, arena_b, own[:, :, None], abs_tab)
    walk_reach = (dists < 999) & (dists <= jnp.floor(state["mp"])[:, :, None])
    tp_reach = jnp.zeros((batch, n), dtype=bool)
    if "spell_teleport_kind" in tables:
        tp_reach = jnp.any(tables["spell_teleport_kind"] == 1.0, axis=2)
    return (ctx["row_valid"][:, None, None] & act[:, :, None]
            & (abs_tab >= 0) & walk & ~occ
            & (walk_reach | tp_reach[:, :, None]))


def action_masks(state: Dict[str, jax.Array], tables: Dict[str, jax.Array],
                 cfg: Config) -> Dict[str, jax.Array]:
    """Legal (move, spell, target-per-spell) actions for every actor.

    The target mask is per spell, so the policy cannot pick a heal on an enemy
    or a melee spell from across the map in the first place.
    """
    team = state["team"]
    alive = state["alive"]
    acting = state["acting_team"]
    act = alive & (team == acting[:, None])
    batch = alive.shape[0]
    n = cfg.n_actors
    s2 = cfg.n_spells
    if getattr(cfg, "sequential_casts", False) and "turn_pos" in state:
        act = act & (jnp.arange(n)[None, :] == state["turn_pos"][:, None])
        if "actor_done" in state:
            act = act & ~state["actor_done"]

    move_mask = jnp.broadcast_to(act[:, :, None], (batch, n, getattr(cfg, "n_moves", 3)))
    if getattr(cfg, "sequential_casts", False) and "moved" in state:
        _hold = jnp.zeros_like(move_mask)
        _hold = at(_hold)[:, :, 1].set(act & state["moved"])
        move_mask = jnp.where((act & state["moved"])[:, :, None], _hold, move_mask)
    spell_mask = jnp.zeros((batch, n, s2), dtype=bool)
    target_mask = jnp.zeros((batch, n, s2, n), dtype=bool)
    dist_legacy = _dist_legacy(state)
    pair = _as_pairwise(state["dist"])
    has_limits = any(key in tables for key in LIMIT_TABLES)
    if has_limits:
        _s_dim = tables["spell_ap"].shape[2]
        _cast_turn = state.get(
            "cast_turn_counts", jnp.zeros((batch, n, _s_dim)))
        _cast_target = state.get(
            "cast_target_counts", jnp.zeros((batch, n, _s_dim, n)))
        _cast_fight = state.get(
            "cast_fight_counts", jnp.zeros((batch, n, _s_dim)))
        if "cast_cooldowns" in state:
            _cast_cd = state["cast_cooldowns"]
        elif "spell_initial_cooldown" in tables:
            _cast_cd = jnp.maximum(
                jnp.asarray(tables["spell_initial_cooldown"], dtype=jnp.float32), 0.0)
        else:
            _cast_cd = jnp.zeros((batch, n, _s_dim))
    _gctx = _grid_ctx(state)
    if _gctx is not None:
        # Grid rows mask on the CAST metric (client Manhattan rings,
        # see the audit above `_grid_legality`): the interval below is
        # over Manhattan distance, so it over-admits around walls --
        # line/diagonal/LoS and BFS reachability stay step-enforced
        # (movement can change alignment), exactly like pairwise masks
        # over-admit pre-walk. MOVE reachability (`_dest_mask`) keeps
        # arena BFS.
        _cells = _gctx["cell"]
        _clip = jnp.clip(_cells, 0, 559)
        _raw = (jnp.abs(_POINTS_XP[_clip, 0][:, :, None]
                        - _POINTS_XP[_clip, 0][:, None, :])
                + jnp.abs(_POINTS_XP[_clip, 1][:, :, None]
                          - _POINTS_XP[_clip, 1][:, None, :])).astype(
                              jnp.float32)
        _valid = (_gctx["row_valid"][:, None, None]
                  & (_cells[:, :, None] >= 0)
                  & (_cells[:, None, :] >= 0))
        pair = jnp.where(_valid, _raw, pair)

    _rmax_grid = _rmax_eff_grid(state, tables, tables["spell_rmax"])
    for s in range(cfg.spells):
        ap_cost = tables["spell_ap"][:, :, s]
        rmin = tables["spell_rmin"][:, :, s]
        rmax = _rmax_grid[:, :, s]
        ally = tables["spell_ally"][:, :, s]
        same_target = (team[:, None, :] == team[:, :, None])
        # The client lets an actor walk and then cast in the same turn, so a spell is legal
        # when *some* distance the actor's MP can reach lies inside its range -- not only the
        # one it happens to stand at. `step` spends MP before resolving casts and lands the
        # actor on the nearest reachable legal distance, so this interval and that landing
        # rule are the same expression: mask and legality cannot disagree. Measured on the
        # Touch boss corpus, gating on the current distance alone leaves 1,651 of 2,048
        # opening boards with no castable real spell at all (ARCH_REASSESSMENT section N.11.8).
        # Per-pair reach: the interval is over dist[caster, target], so a melee
        # spell is offered against the adjacent foe and not the one at 12. The
        # self pair on a vector board is pinned at 0 (walking does not move an
        # actor away from itself); legacy boards keep the scalar interval and
        # the ally bypass, which is exactly their old mask.
        reach_lo = jnp.maximum(pair - state["mp"][:, :, None], 1.0)
        reach_hi = jnp.minimum(pair + state["mp"][:, :, None], float(cfg.max_dist))
        self_vec = jnp.eye(n, dtype=bool)[None, :, :] & ~dist_legacy[:, None, None]
        reach_lo = jnp.where(self_vec, pair, reach_lo)
        reach_hi = jnp.where(self_vec, pair, reach_hi)
        in_range = (reach_lo <= rmax[..., None]) & (rmin[..., None] <= reach_hi)
        target_ok = jnp.where(ally[..., None], same_target, ~same_target)
        range_gate = jnp.where(ally[..., None] & dist_legacy[:, None, None],
                               jnp.ones_like(in_range), in_range)
        valid_target = alive[:, None, :] & target_ok & range_gate
        if "invis_rounds" in state:
            # Invisibility (effect 150): a target invisible TO the
            # caster (other team, rounds != 0 -- the client
            # isInvisibleInFight predicate) is not offered on
            # enemy-targeted rows; invisible teammates stay offered on
            # ally rows, exactly as the client's same-team renders and
            # targets them normally.
            _inv_to = ((state["invis_rounds"][:, None, :] != 0.0)
                       & (team[:, None, :] != team[:, :, None]))
            valid_target = valid_target & ~(_inv_to & ~ally[..., None])
        can_cast = act & (state["ap"] >= ap_cost) & jnp.any(valid_target, axis=-1)
        if has_limits:
            # The same limits `step` re-checks per cast: a spell at its
            # per-turn / per-fight cap, on cooldown, or already cast the
            # allowed number of times on this target is not offered.
            if "spell_max_cast_turn" in tables:
                _lim = tables["spell_max_cast_turn"][:, :, s]
                can_cast = can_cast & ((_lim <= 0.0) | (_cast_turn[:, :, s] < _lim))
            if "spell_max_cast_fight" in tables:
                _lim = tables["spell_max_cast_fight"][:, :, s]
                can_cast = can_cast & ((_lim <= 0.0) | (_cast_fight[:, :, s] < _lim))
            can_cast = can_cast & (_cast_cd[:, :, s] <= 0.0)
            if "spell_max_cast_target" in tables:
                _lim = tables["spell_max_cast_target"][:, :, s]
                valid_target = valid_target & (
                    (_lim[..., None] <= 0.0) | (_cast_target[:, :, s, :] < _lim[..., None]))
                can_cast = can_cast & jnp.any(valid_target, axis=-1)
        # 1044 immunity: mask targets immune to this spell id.
        if "immunity_rounds" in state and "immunity_spell_id" in state and "spell_ids" in tables:
            imm = state["immunity_rounds"] > 0.0
            sid = tables["spell_ids"][:, :, s]
            tgt_imm = (state["immunity_rounds"][:, None, :] > 0.0) & (state["immunity_spell_id"][:, None, :] == sid[:, :, None]) & (sid[:, :, None] >= 0.0)
            valid_target = valid_target & ~tgt_imm
        # cooldown mod: slot unavailable while cooldown remains
        if "cast_cooldowns" in state:
            cd = state["cast_cooldowns"][:, :, s] if state["cast_cooldowns"].ndim == 3 else 0.0
            on_cd = cd > 0.0
        else:
            on_cd = False
        # Intersect, never recompute: `can_cast` above already carries the
        # AP/act gates and (with limit tables) the per-turn/per-fight caps;
        # rebuilding it from act/AP alone reopened capped spells in the
        # mask while `step` still blocked them.
        can_cast = can_cast & jnp.any(valid_target, axis=-1) & (~on_cd)
        spell_mask = at(spell_mask)[:, :, s].set(can_cast)
        target_mask = at(target_mask)[:, :, s, :].set(
            valid_target & can_cast[..., None])

    # Pass: always legal, no target choice. Slot 0 is a harmless placeholder.
    pass_index = cfg.spells
    spell_mask = at(spell_mask)[:, :, pass_index].set(act)
    target_mask = at(target_mask)[:, :, pass_index, 0].set(act)

    masks_out = {
        "move": move_mask,
        "spell": spell_mask,
        "target": target_mask,
        "actor": act,
    }
    if getattr(cfg, "dest_cell", False):
        # S5: gated on the cfg flag only -- flag off keeps the legacy
        # dict bit-identical (SPEC SS5.1). Grid awareness lives inside
        # `_dest_mask` (no grid ctx -> all-False inert mask).
        masks_out["dest"] = _dest_mask(state, tables, cfg, act, _gctx)
    return masks_out


def terminal_reward(winner: jax.Array, acting_team: jax.Array) -> jax.Array:
    """+1 / -1 / 0 from the acting team's point of view."""
    return jnp.where(winner == acting_team, 1.0,
                     jnp.where(winner == 2, 0.0, -1.0)).astype(jnp.float32)


def sample_actions(key: jax.Array,
                   logits: Dict[str, jax.Array],
                   masks: Dict[str, jax.Array],
                   cfg: Config) -> Dict[str, jax.Array]:
    """Sample a legal factored action per actor and return its log-probability.

    ``logits`` keys: move [B,N,3], spell [B,N,S+1], target [B,N,S+1,N].
    """
    k_move, k_spell, k_target = jrandom.split(key, 3)
    neg = jnp.float32(-1.0e9)
    move_logits = jnp.where(masks["move"], logits["move"], neg)
    spell_logits = jnp.where(masks["spell"], logits["spell"], neg)
    move = jax.random.categorical(k_move, move_logits)
    spell = jax.random.categorical(k_spell, spell_logits)

    # Pick the target distribution belonging to the sampled spell.
    chosen = jnp.take_along_axis(
        logits["target"], spell[..., None, None], axis=2)[:, :, 0, :]  # [B,N,N]
    chosen_mask = jnp.take_along_axis(
        masks["target"], spell[..., None, None], axis=2)[:, :, 0, :]
    target_logits = jnp.where(chosen_mask, chosen, neg)
    target = jax.random.categorical(k_target, target_logits)
    pass_index = cfg.spells
    target = jnp.where(spell < pass_index, target, 0)

    logp = _action_logp(move_logits, spell_logits, target_logits,
                        {"move": move, "spell": spell, "target": target},
                        cfg)
    out = {"move": move, "spell": spell, "target": target, "logp": logp}
    if "dest" in logits and "dest" in masks:
        # S5: parallel dest categorical (raw offsets), drawn from a
        # fold-in substream so the legacy split(key, 3) draws above --
        # hence move/spell/target on any seed -- are bit-identical
        # with or without the dest head. Logp mirrors
        # `model.factor_logp`'s dest term exactly.
        dest_logits = jnp.where(masks["dest"], logits["dest"], neg)
        dest = jax.random.categorical(
            jax.random.fold_in(key, _DEST_SAMPLE_FOLD), dest_logits)
        dest_lp = jnp.take_along_axis(
            log_softmax(dest_logits, axis=-1), dest[..., None], axis=-1)[..., 0]
        out["logp"] = logp + dest_lp
        out["dest"] = dest
    return out


def sample_random_actions(key: jax.Array, masks: Dict[str, jax.Array],
                          cfg: Config) -> Dict[str, jax.Array]:
    """Uniform legal actions, for an evaluation baseline and curriculum."""
    k_move, k_spell, k_target = jrandom.split(key, 3)
    neg = jnp.float32(-1.0e9)
    move = jax.random.categorical(k_move, jnp.where(masks["move"], 0.0, neg))
    spell = jax.random.categorical(k_spell, jnp.where(masks["spell"], 0.0, neg))
    chosen_mask = jnp.take_along_axis(
        masks["target"], spell[..., None, None], axis=2)[:, :, 0, :]
    target = jax.random.categorical(k_target, jnp.where(chosen_mask, 0.0, neg))
    target = jnp.where(spell < cfg.spells, target, 0)
    out = {"move": move, "spell": spell, "target": target}
    if "dest" in masks:
        out["dest"] = jax.random.categorical(
            jax.random.fold_in(key, _DEST_SAMPLE_FOLD),
            jnp.where(masks["dest"], 0.0, neg))
    return out


def _action_logp(move_logits: jax.Array, spell_logits: jax.Array,
                 target_logits: jax.Array, actions: Dict[str, jax.Array],
                 cfg: Config) -> jax.Array:
    """Sum of the factored log-probabilities for one actor: [B,N]."""
    move = log_softmax(move_logits, axis=-1)
    spell = log_softmax(spell_logits, axis=-1)
    target = log_softmax(target_logits, axis=-1)
    move_lp = jnp.take_along_axis(
        move, actions["move"][..., None], axis=-1)[..., 0]
    spell_lp = jnp.take_along_axis(
        spell, actions["spell"][..., None], axis=-1)[..., 0]
    target_lp = jnp.take_along_axis(
        target, actions["target"][..., None], axis=-1)[..., 0]
    target_lp = jnp.where(actions["spell"] < cfg.spells, target_lp, 0.0)
    return move_lp + spell_lp + target_lp
