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


@dataclass(frozen=True)
class Config:
    allies: int = 1
    enemies: int = 4
    spells: int = 4
    max_rounds: int = 16
    max_dist: int = 12
    casts_per_turn: int = 4
    moves: int = 3
    sequential_casts: bool = False
    stochastic_damage: bool = False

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
HOT_TABLES = ("spell_triggered_start_of_turn_heal",
              "spell_triggered_end_of_turn_heal")
IMMUNITY_TABLES = ("spell_immunity_spell", "spell_immunity_duration")
COOLDOWN_MOD_TABLES = ("spell_cooldown_mod_spell", "spell_cooldown_mod",
                       "spell_cooldown_set")

# Boss-rule vocabulary, append-only, index == the `rule_kind` column value. `notes/boss_rules_contract.md`
# is the source of truth; these tuples are the only copy of the codes in code so the corpus compiler
# and the environment cannot disagree about what rule 6 means.
RULE_KINDS = ("none", "invuln_trigger", "flat_reduction", "reflect", "heal_on_hit",
              "ap_spend_death", "res_strip_push", "res_strip_element", "phase_damage",
              "bodyguard", "revive", "heal_punish", "summon_vuln", "mp_inversion",
              "melee_death", "damage_aura")
RULE_INDEX = {name: index for index, name in enumerate(RULE_KINDS)}

# `rule_p1` when `rule_kind == invuln_trigger`: which event opens the vulnerable window.
TRIGGERS = ("none", "heal_ally", "push_hit", "summon_bodies", "kill_body",
            "ap_at_least", "mp_drain", "no_damage_round", "multi_element",
            "element_hit", "weapon_hit")
TRIGGER_INDEX = {name: index for index, name in enumerate(TRIGGERS)}

# Local short names; the numbers are what the traces carry.
(_R_NONE, _R_INVULN, _R_FLAT, _R_REFLECT, _R_HEAL_ON_HIT, _R_AP_SPEND,
 _R_STRIP_PUSH, _R_STRIP_ELEM, _R_PHASE, _R_BODYGUARD, _R_REVIVE,
 _R_HEAL_PUNISH, _R_SUMMON_VULN, _R_MP_INV, _R_MELEE_DEATH, _R_AURA) = range(16)

(_TR_NONE, _TR_HEAL_ALLY, _TR_PUSH, _TR_SUMMON, _TR_KILL_BODY, _TR_AP_AT_LEAST,
 _TR_MP_DRAIN, _TR_NO_DAMAGE, _TR_MULTI_ELEM, _TR_ELEMENT, _TR_WEAPON) = range(11)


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
        # One mean-field swarm per team rather than new actor slots. Actors would have to be
        # inserted into the initiative order, given kits, and carried through `observe`, and the
        # batch axis is fixed at build time -- 8 bodies per cast at 4 casts per turn has no slot
        # budget. What a swarm does to a fight is stand between the boss and the attacker and add
        # its own damage each round, and both of those are one number per team.
        state["pool_hp"] = jnp.zeros((batch, 2))
        state["pool_dmg"] = jnp.zeros((batch, 2))
    if "spell_triggered_start_of_turn" in tables:
        # A start-of-turn damage effect (the client's `triggers="TB"`) lives on the
        # victim: how many of its own turn-starts are left, and how much each one
        # takes. Presence-gated on the table so a corpus without the column has no
        # extra state and plays bit-for-bit like the pre-poison fight.
        state["dot_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["dot_damage"] = jnp.zeros((batch, cfg.n_actors))
    if "spell_triggered_end_of_turn" in tables:
        # End-of-turn twin (`triggers="TE"`), kept as its own timer rather than a
        # flag on the TB slot: the two fire at opposite boundaries, and one
        # victim can carry both at once without either overwriting the other.
        # Presence-gated just like TB, so a corpus without the column plays
        # bit-for-bit like the pre-TE fight, TB column included.
        state["dot_eot_rounds"] = jnp.zeros((batch, cfg.n_actors))
        state["dot_eot_damage"] = jnp.zeros((batch, cfg.n_actors))
    if any(key in tables for key in STATE_TABLES):
        # Presence-gated like the dot timers: a corpus without the columns
        # has no state arrays and plays bit-for-bit like the pre-state fight.
        state["state_id"] = jnp.zeros((batch, cfg.n_actors))
        state["state_rounds"] = jnp.zeros((batch, cfg.n_actors))
        # Origin spell id of the current state-slot occupant, so a 406 can
        # dispel it by casting spell id (client removes by castingSpell.id).
        state["state_source"] = jnp.zeros((batch, cfg.n_actors))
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
        state["cast_cooldowns"] = jnp.zeros((batch, n, cfg.n_spells))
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
            state["pool_bodies"] = jnp.zeros((batch, 2), dtype=jnp.float32)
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
            ("bodies", "spell_summon_bodies", 0.0), ("summon_hp", "spell_summon_hp", 0.0),
            ("summon_damage", "spell_summon_damage", 0.0),
            ("kill", "spell_kill", False),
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
            ("dmg_max", "spell_dmg_max", 0.0)):
        if table_key in tables:
            out[out_key] = tables[table_key][b, i, idx]
        else:
            out[out_key] = jnp.full((b.shape[0],), default)
    return out


def _gather_target(field: jax.Array, target: jax.Array) -> jax.Array:
    """field [B, N, ...] -> [B, ...] at a per-row target index."""
    b = jnp.arange(field.shape[0])
    return field[b, target]


def _element_resist(res: jax.Array, target: jax.Array,
                    element: jax.Array) -> jax.Array:
    """Per-row resistance for the target and element (percent, may be negative)."""
    row = _gather_target(res, target)                 # [B, E]
    safe = jnp.clip(element, 0, row.shape[1] - 1)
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


def _heal_power(power: jax.Array, i: int) -> jax.Array:
    """Actor ``i``'s healing power (%): the fire/intelligence slot of a
    per-element vector, the scalar itself on a legacy board."""
    row = power[:, i]
    if row.ndim == 1:
        return row
    return row[:, _HEAL_POWER_INDEX]


def _rule_cast(hp, max_hp, team, alive, dist, legacy, power_i, res, round_b, acting,
               rule_kind, rule_p1, rule_p2, rule_p3, rule_window, res_strip,
               strip_rounds, boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
               pool_bodies, pool_cap, caster, tgt, f, legal, has_summons):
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

    # Flat reduction applies to the power-scaled damage before resistance.
    # `power_i` is the caster's [B] scalar row or [B, 5] per-element row:
    # damage reads the spell element's slot (neutral -> earth), heals the
    # fire/intelligence slot, exactly like the non-rule cast sites.
    dmg_power = _power_row_pick(power_i, f["element"])
    heal_power = (power_i if power_i.ndim == 1
                  else power_i[:, _HEAL_POWER_INDEX])
    raw = f["damage"] * (100.0 + dmg_power) / 100.0
    raw = jnp.where(kind_t == _R_FLAT, jnp.maximum(raw - p1t, 0.0), raw)
    damage = jnp.floor(raw * (100.0 - resist) / 100.0)

    # Phase damage is the caster's own outgoing multiplier while its life is low.
    kind_c = rule_kind[:, caster]
    ratio_c = hp[rows, caster] / jnp.maximum(max_hp[rows, caster], 1.0)
    phase = (kind_c == _R_PHASE) & (ratio_c < rule_p1[:, caster])
    damage = jnp.where(phase, damage * rule_p2[:, caster], damage)

    heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
    hit = jnp.where(landed & ~invuln, jnp.maximum(damage, 0.0), 0.0)
    mend = jnp.where(legal & f["ally"], heal, 0.0)

    # Heal-on-hit: on its cycle round the actor takes no damage and gains p2 per hit.
    rf = round_b.astype(jnp.float32)
    on_cycle = jnp.mod(rf, jnp.maximum(p1t, 1.0)) == 0.0
    heal_hit = (kind_t == _R_HEAL_ON_HIT) & landed & ~invuln & (hit > 0.0) & on_cycle
    hit = jnp.where(heal_hit, 0.0, hit)
    mend = mend + jnp.where(heal_hit, p2t, 0.0)

    # Bodyguard: a fraction of the damage reaching the actor is rerouted to the
    # alive enemy with the highest HP (reroute is computed before the pool absorbs).
    redir = jnp.where((kind_t == _R_BODYGUARD) & (hit > 0.0), hit * p1t, 0.0)
    hit = hit - redir
    enemy_of_t = (team != tgt_team[:, None]) & alive
    guard_idx = jnp.argmax(jnp.where(enemy_of_t, hp, -1.0), axis=1)
    redir = jnp.where(jnp.any(enemy_of_t, axis=1), redir, 0.0)

    hp_in = hp
    if has_summons:
        standing = _gather_target(pool_hp, tgt_team)
        striking = _gather_target(pool_dmg, tgt_team)
        absorb = jnp.minimum(hit, standing)
        hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
        pool_hp = at(pool_hp)[rows, tgt_team].add(-absorb)
        ratio = (standing - absorb) / jnp.maximum(standing, 1.0)
        pool_dmg = at(pool_dmg)[rows, tgt_team].set(striking * ratio)
        if pool_bodies is not None:
            # Bodies are a count, not an HP reserve: they vanish only when an existing
            # swarm is wiped, so a body count granted by mp_inversion survives.
            bodies = _gather_target(pool_bodies, tgt_team)
            wiped = (standing > 0.0) & ((standing - absorb) <= 0.0)
            pool_bodies = at(pool_bodies)[rows, tgt_team].set(
                jnp.where(wiped, 0.0, bodies))
        dealt = hit - absorb
    else:
        hp = at(hp)[rows, tgt].add(mend - hit)
        dealt = hit
    hp = at(hp)[rows, guard_idx].add(-redir)

    # Reflect the damage actually taken back to the caster, while the window and parity hold.
    active = ((kind_t == _R_REFLECT) & (rf < p1t)
              & ((p3t == 0.0) | (jnp.mod(rf, 2.0) == jnp.mod(p3t, 2.0))))
    hp = at(hp)[rows, caster].add(-jnp.where(active, dealt * p2t, 0.0))

    # Element strip: p1*100 percent off the hit's element, p2 rounds, stacks per hit.
    gate = p3t != 1.0
    if pool_bodies is not None:
        opp_bodies = jnp.where(tgt_team == 0, pool_bodies[:, 1], pool_bodies[:, 0])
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
    if pool_bodies is not None:
        bodies = _gather_target(pool_bodies, tgt_team)
        inc = jnp.where(invert, p1t, 0.0)
        cap = _gather_target(pool_cap, tgt_team)
        pool_bodies = at(pool_bodies)[rows, tgt_team].set(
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
    hp = at(hp)[rows, tgt].add(
        -jnp.where(heal_landed, punish_frac * max_hp[rows, tgt], 0.0))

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
            "pool_bodies": pool_bodies, "landed": landed, "dealt": dealt}


def _rule_end_of_turn(hp, alive, team, dist, legacy, ap_spent, round_b, ending,
                      rule_kind, rule_p1, rule_p2, rule_window, boss_dmg_taken,
                      elem_mask):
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

    alive_after = hp > 0.0
    bits = elem_mask & 1
    for k in range(1, 5):
        bits = bits + (jnp.right_shift(elem_mask, k) & 1)
    no_dmg = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_NO_DAMAGE)
              & (team != ending[:, None]) & alive_after & (boss_dmg_taken <= 0.0))
    multi = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_MULTI_ELEM)
             & (team != ending[:, None]) & alive_after & (bits >= 2))
    opened = no_dmg | multi
    rule_window = jnp.where(opened, jnp.maximum(rule_window, rule_p2), rule_window)

    return {"hp": hp, "alive": alive_after,
            "boss_dmg_taken": jnp.zeros_like(boss_dmg_taken),
            "elem_mask": jnp.zeros_like(elem_mask),
            "ap_spent": jnp.zeros_like(ap_spent),
            "rule_window": rule_window}


def _rule_start_of_turn(hp, max_hp, alive, team, starting, rule_kind, rule_p1,
                        rule_p2, rule_window, rule_progress, res_strip,
                        strip_rounds, pool_bodies):
    """Windows, strips, summon-vulnerability checks and revives at a team's turn start."""
    rows = jnp.arange(hp.shape[0])
    n = hp.shape[1]
    incoming = (team == starting[:, None])

    rule_window = jnp.where(incoming & (rule_window > 0.0), rule_window - 1.0, rule_window)
    strip_rounds = jnp.where(incoming & (strip_rounds > 0.0), strip_rounds - 1.0,
                             strip_rounds)
    res_strip = jnp.where((incoming & (strip_rounds <= 0.0))[:, :, None], 0.0, res_strip)

    if pool_bodies is not None:
        opp_bodies = jnp.where(team == 0, pool_bodies[:, 1][:, None],
                               pool_bodies[:, 0][:, None])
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
    revive_hp = rev_frac * max_hp[rows, rev_idx]
    slot = (jnp.arange(n)[None, :] == rev_idx[:, None])
    hp = jnp.where(revive[:, None] & slot, revive_hp[:, None], hp)
    alive = hp > 0.0
    rule_progress = jnp.where(fire, 0.0, rule_progress)

    return {"hp": hp, "alive": alive, "rule_window": rule_window,
            "rule_progress": rule_progress, "res_strip": res_strip,
            "strip_rounds": strip_rounds}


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
    # Timed characteristic reductions. Absent from a state that predates them, and zero is exactly
    # the arithmetic the old refill assumed, so boards without the columns cannot drift.
    ap_mod = state.get("ap_mod", jnp.zeros_like(ap))
    mp_mod = state.get("mp_mod", jnp.zeros_like(mp))
    mod_rounds = state.get("mod_rounds", jnp.zeros_like(ap))

    has_summons = all(key in tables for key in SUMMON_TABLES)
    if has_summons:
        pool_hp = state.get("pool_hp", jnp.zeros((batch, 2)))
        pool_dmg = state.get("pool_dmg", jnp.zeros((batch, 2)))
        # A swarm cannot outbulk the team that summoned it: 4 casts per turn of an 8-body spell
        # would otherwise print an army with no ceiling. The cap is that team's own total HP, so
        # the pool is measured in the same units as the fighters it stands in front of.
        pool_cap = jnp.stack([jnp.sum(max_hp * (team == t), axis=1)
                              for t in range(2)], axis=1)          # [B, 2]
    # Start-of-turn damage ("TB") is presence-gated on its optional table, exactly like the
    # summon columns: no table, no state, no tick, and the pre-poison fight is bit-identical.
    has_dot = "spell_triggered_start_of_turn" in tables
    if has_dot:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, cfg.n_actors)))
    else:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, cfg.n_actors)))
    has_dot_eot = "spell_triggered_end_of_turn" in tables
    if has_dot_eot:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, cfg.n_actors)))
    else:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, cfg.n_actors)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, cfg.n_actors)))
    has_state = any(key in tables for key in STATE_TABLES)
    if has_state:
        state_id = state.get("state_id", jnp.zeros((batch, cfg.n_actors)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, cfg.n_actors)))
        state_source = state.get("state_source", jnp.zeros((batch, cfg.n_actors)))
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
        cast_cooldowns = state.get("cast_cooldowns", jnp.zeros((batch, cfg.n_actors, cfg.n_spells)))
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
            pool_bodies = state.get("pool_bodies", jnp.zeros((batch, 2)))
        else:
            pool_hp = None
            pool_dmg = None
            pool_bodies = None
            pool_cap = None

    move = actions["move"].astype(jnp.int32)
    spell = actions["spell"].astype(jnp.int32)
    target = actions["target"].astype(jnp.int32)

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
        dist = _apply_move_delta(dist, i, delta, act, dist_legacy, cfg)
        mp = at(mp)[:, i].set(jnp.where(act, 0.0, mp[:, i]))

        # -- cast (repeat while AP allows), at the distance just landed on --
        tgt_team = _gather_target(team, tgt)
        same_side = tgt_team == team[:, i]
        team_ok = jnp.where(f["ally"], same_side, ~same_side)
        in_range = (dist[rows, i, tgt] >= f["rmin"]) & (dist[rows, i, tgt] <= f["rmax"])
        range_ok = jnp.where(f["ally"] & dist_legacy, jnp.ones_like(in_range), in_range)

        # Power and resistance do not change inside a turn, so the per-cast
        # amount is computed once; only legality and the target's life are
        # re-read on each repetition.
        resist = _element_resist(res, tgt, f["element"])
        # Per-element power: damage/ticks read this spell element's slot
        # (neutral -> earth), heals the fire/intelligence slot. On a scalar
        # board both pickers return the legacy scalar, unchanged.
        spell_power = _power_for(power, i, f["element"])
        heal_power = _heal_power(power, i)
        base_dmg = f["damage"]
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
        damage = jnp.floor(base_dmg * (100.0 + spell_power) / 100.0
                           * (100.0 - resist) / 100.0)
        heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
        # Steal heal-back (82/91-95/1207): 50% of the steal component's
        # post-resist damage, capped at missing HP, paid to the caster. The
        # steal component is priced apart (spell_steal_damage) so it does not
        # double-count as `spell_heal`. Shield interaction unknown -- env has
        # no shield pool, so this is the full post-resist steal amount.
        steal_comp = f.get("steal_damage", jnp.zeros_like(damage)) if has_timer_family else jnp.zeros_like(damage)
        steal_heal = jnp.floor(steal_comp * (100.0 + spell_power) / 100.0
                               * (100.0 - resist) / 100.0 * 0.5)

        for _ in range(cfg.casts_per_turn):
            tgt_alive = _gather_target(alive, tgt)
            legal = (real & (ap[:, i] >= f["ap"]) & tgt_alive
                     & team_ok & range_ok)
            if has_timer_family:
                # 1044 immunity: server skips a cast of that spell on the immune
                # actor (FightTemporarySpellImmunityEffect). Clean gate here (no
                # AP spent) rather than AP-spend-then-fizzle; AP-spend unknown.
                immune_match = (immunity_rounds[rows, tgt] > 0.0) & (immunity_spell_id[rows, tgt] == cast_spell_id) & (cast_spell_id >= 0.0)
                legal = legal & ~immune_match
            landed = legal & ~f["ally"]
            if has_rules:
                # The rule path recomputes the damage per repetition: a strip applied by the
                # previous hit, or a window the previous hit opened, must bite on this one.
                out = _rule_cast(hp, max_hp, team, alive, dist, dist_legacy, power[:, i], res,
                                 state["round"], acting, rule_kind, rule_p1, rule_p2,
                                 rule_p3, rule_window, res_strip, strip_rounds,
                                 boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
                                 pool_bodies, pool_cap, i, tgt, f, legal, has_summons)
                hp = out["hp"]
                rule_window = out["rule_window"]
                res_strip = out["res_strip"]
                strip_rounds = out["strip_rounds"]
                boss_dmg_taken = out["boss_dmg_taken"]
                elem_mask = out["elem_mask"]
                pool_hp = out["pool_hp"]
                pool_dmg = out["pool_dmg"]
                if has_summons:
                    pool_bodies = out["pool_bodies"]
            else:
                hit = jnp.where(legal & ~f["ally"],
                                jnp.maximum(damage, 0.0), 0.0)
                mend = jnp.where(legal & f["ally"], heal, 0.0)
                # Steal heal-back goes to the CASTER (half of post-resist steal
                # component, capped at caster missing HP). Paid once per landed
                # hostile cast regardless of summon absorb (absorb is pool HP,
                # not a resist/shield reduction in this env).
                steal_mend = jnp.where(landed & ~f["ally"], steal_heal, 0.0) if has_timer_family else 0.0
                # A single scatter per cast: valid hits can overkill; healing caps
                # below. The next repetition sees the target's updated life.
                if has_summons:
                    # The swarm stands in front of the fighter it was summoned for, so the hit lands on
                    # bodies before it lands on the boss. `absorb` is 0 wherever there is no pool, and
                    # `hit - 0.0` is exact, so a board with no summon columns plays out unchanged.
                    tgt_pool = _gather_target(team, tgt)
                    standing = _gather_target(pool_hp, tgt_pool)
                    striking = _gather_target(pool_dmg, tgt_pool)
                    absorb = jnp.minimum(hit, standing)
                    hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
                    if has_timer_family:
                        caster_hp = hp[rows, i]
                        caster_max = max_hp[rows, i]
                        hp = at(hp)[rows, i].set(jnp.minimum(caster_max, caster_hp + steal_mend))
                    pool_hp = at(pool_hp)[rows, tgt_pool].add(-absorb)
                    # Half a swarm hits for half: output travels with surviving bodies instead of
                    # sitting on the board as a free attack after the bodies are gone.
                    pool_dmg = at(pool_dmg)[rows, tgt_pool].set(
                        striking * ((standing - absorb) / jnp.maximum(standing, 1.0)))
                else:
                    hp = at(hp)[rows, tgt].add(mend - hit)
                    if has_timer_family:
                        caster_hp = hp[rows, i]
                        caster_max = max_hp[rows, i]
                        hp = at(hp)[rows, i].set(jnp.minimum(caster_max, caster_hp + steal_mend))
            if has_dot:
                # A pure start-of-turn damage effect (poison) arms a timer on the
                # target instead of hitting now. A second cast refreshes it rather
                # than stacking. Each tick is the shipped dice expectation scaled
                # once by caster power and target resistance, like the instant hit.
                tick = jnp.floor(f["triggered_start_of_turn"]
                                 * (100.0 + spell_power) / 100.0
                                 * (100.0 - resist) / 100.0)
                armed = landed & (f["triggered_start_of_turn"] > 0.0) & (f["duration"] > 0.0)
                dot_rounds = at(dot_rounds)[rows, tgt].set(
                    jnp.where(armed, f["duration"], dot_rounds[rows, tgt]))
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
                tick_eot = jnp.floor(f["triggered_end_of_turn"]
                                     * (100.0 + spell_power) / 100.0
                                     * (100.0 - resist) / 100.0)
                armed_eot = landed & (f["triggered_end_of_turn"] > 0.0) & (f["duration"] > 0.0)
                dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(
                    jnp.where(armed_eot, f["duration"], dot_eot_rounds[rows, tgt]))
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
                    state_source = at(state_source)[rows, tgt].set(
                        jnp.where(add, cast_spell_id, state_source[rows, tgt]))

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
                # this turn summons four times.
                called = legal & (f["bodies"] > 0)
                own = team[:, i]
                # The cap is applied to both team columns rather than only the caster's: the other
                # column is already inside it, so the extra `minimum` cannot change it, and a
                # per-column cap would need the scatter's own mask instead of its index.
                pool_hp = jnp.minimum(
                    at(pool_hp)[rows, own].add(
                        jnp.where(called, f["bodies"] * f["summon_hp"], 0.0)),
                    pool_cap)
                pool_dmg = jnp.minimum(
                    at(pool_dmg)[rows, own].add(
                        jnp.where(called, f["bodies"] * f["summon_damage"], 0.0)),
                    pool_cap)
                if has_rules:
                    pool_bodies = at(pool_bodies)[rows, own].add(
                        jnp.where(called, f["bodies"], 0.0))
                    # A summon landing on the opposing team opens a summon_bodies window.
                    trig = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_SUMMON)
                            & (team != own[:, None]) & alive)
                    rule_window = jnp.where(trig, jnp.maximum(rule_window, rule_p2),
                                            rule_window)
            if "spell_kill" in tables:
                # "Tue la cible": the target dies whatever the health bar says. 46 boss species
                # carry it, and no amount of HP arithmetic on a damage column expresses it.
                hp_after = _gather_target(hp, tgt)
                hp = at(hp)[rows, tgt].set(
                    jnp.where(landed & (f["kill"] > 0), 0.0, hp_after))
            if "spell_push" in tables:
                # Pushback and attraction move the target, which is what makes a spell's range
                # window and the walk that reaches it one coupled problem instead of two.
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
            if "spell_ap_delta" in tables or "spell_mp_delta" in tables:
                # A reduction in AP or MP is a timed modifier in these tables -- the client writes
                # "-#1 AP (2 turns)" -- so it bites on the victim's own turns, which is the only
                # place it can. A reduction with no stated duration lasts one turn. The old
                # immediate subtraction was not a simplification, it was a no-op: the victim's AP
                # is refilled at the start of its next turn, so a value subtracted during someone
                # else's turn never survived to be spent.
                landed_mod = landed & ((f["ap_delta"] != 0.0) | (f["mp_delta"] != 0.0))
                ap_mod = at(ap_mod)[rows, tgt].add(jnp.where(landed_mod, f["ap_delta"], 0.0))
                mp_mod = at(mp_mod)[rows, tgt].add(jnp.where(landed_mod, f["mp_delta"], 0.0))
                rounds = jnp.where(landed_mod, jnp.maximum(f["duration"], 1.0), 0.0)
                mod_rounds = at(mod_rounds)[rows, tgt].set(
                    jnp.where(landed_mod, jnp.maximum(mod_rounds[rows, tgt], rounds),
                              mod_rounds[rows, tgt]))
            if has_rules:
                # AP spent this turn is what ap_spend_death reads at the turn boundary.
                ap_spent = at(ap_spent)[:, i].add(jnp.where(legal, f["ap"], 0.0))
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
        foes = alive & (team != acting[:, None])
        n_foes = jnp.sum(foes, axis=1)
        swing = jnp.where(still_running & (n_foes > 0), pool_dmg[rows, acting], 0.0)
        each = jnp.floor(swing / jnp.maximum(n_foes, 1.0))
        guard = 1 - acting
        standing = pool_hp[rows, guard]
        intercept = jnp.minimum(swing, standing)
        dealt = jnp.maximum(each - jnp.floor(intercept / jnp.maximum(n_foes, 1.0)), 0.0)
        hp = hp - jnp.where(foes, dealt[:, None], 0.0)
        pool_hp = at(pool_hp)[rows, guard].add(-intercept)
        pool_dmg = at(pool_dmg)[rows, guard].set(
            pool_dmg[rows, guard] * ((standing - intercept) / jnp.maximum(standing, 1.0)))

    next_round = state["round"] + (acting == 1).astype(jnp.int32)
    if has_rules:
        # Both boundary phases are per-row; rows already finished are frozen.
        run = ~state["done"]
        end = _rule_end_of_turn(hp, alive, team, dist, dist_legacy, ap_spent, state["round"],
                                acting, rule_kind, rule_p1, rule_p2, rule_window,
                                boss_dmg_taken, elem_mask)
        hp = jnp.where(run[:, None], end["hp"], hp)
        alive = jnp.where(run[:, None], end["alive"], alive)
        rule_window = jnp.where(run[:, None], end["rule_window"], rule_window)
        boss_dmg_taken = jnp.where(run[:, None], end["boss_dmg_taken"], boss_dmg_taken)
        elem_mask = jnp.where(run[:, None], end["elem_mask"], elem_mask)
        ap_spent = jnp.where(run[:, None], end["ap_spent"], ap_spent)
        start = _rule_start_of_turn(hp, max_hp, alive, team, 1 - acting,
                                    rule_kind, rule_p1, rule_p2, rule_window,
                                    rule_progress, res_strip, strip_rounds,
                                    pool_bodies)
        hp = jnp.where(run[:, None], start["hp"], hp)
        alive = jnp.where(run[:, None], start["alive"], alive)
        rule_window = jnp.where(run[:, None], start["rule_window"], rule_window)
        rule_progress = jnp.where(run[:, None], start["rule_progress"], rule_progress)
        res_strip = jnp.where(run[:, None, None], start["res_strip"], res_strip)
        strip_rounds = jnp.where(run[:, None], start["strip_rounds"], strip_rounds)

    if has_dot_eot:
        # The ending team's turn close: a TE-poisoned actor takes its tick at
        # its OWN end-of-turn, exactly `duration` times, then the timer clears.
        # Disjoint from the incoming team's TB tick below, so a board carrying
        # both columns cannot cross-fire at one boundary.
        ending = (team == acting[:, None]) & alive & still_running[:, None]
        tick_eot_now = ending & (dot_eot_rounds > 0.0)
        hp = hp - jnp.where(tick_eot_now, dot_eot_damage, 0.0)
        dot_eot_rounds = jnp.where(tick_eot_now, dot_eot_rounds - 1.0, dot_eot_rounds)
        dot_eot_damage = jnp.where(dot_eot_rounds > 0.0, dot_eot_damage, 0.0)
        if has_timer_family:
            dot_eot_source = jnp.where(dot_eot_rounds > 0.0, dot_eot_source, 0.0)
            hot_now = ending & (hot_eot_rounds != 0.0)
            hp = jnp.minimum(max_hp, hp + jnp.where(hot_now, hot_eot_heal, 0.0))
            hot_eot_rounds = jnp.where(hot_now & (hot_eot_rounds > 0.0), hot_eot_rounds - 1.0, hot_eot_rounds)
            hot_eot_heal = jnp.where(hot_eot_rounds != 0.0, hot_eot_heal, 0.0)
            hot_eot_source = jnp.where(hot_eot_rounds != 0.0, hot_eot_source, 0.0)

    if has_dot:
        # The incoming team's turn start: a poisoned actor takes its tick exactly
        # here, and one turn is spent. `duration` counts the victim's own turn
        # starts -- never the caster's -- so the poison ticks `duration` times and
        # is gone, with no tick before the first one and none after expiry.
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        tick_now = incoming & (dot_rounds > 0.0)
        hp = hp - jnp.where(tick_now, dot_damage, 0.0)
        dot_rounds = jnp.where(tick_now, dot_rounds - 1.0, dot_rounds)
        dot_damage = jnp.where(dot_rounds > 0.0, dot_damage, 0.0)
        if has_timer_family:
            dot_source = jnp.where(dot_rounds > 0.0, dot_source, 0.0)
    if has_timer_family:
        incoming = (team == (1 - acting)[:, None]) & alive & still_running[:, None]
        # HoT TB ticks at holder start (mirror of dot), capped at max_hp.
        hot_now = incoming & (hot_rounds != 0.0)
        hp = jnp.minimum(max_hp, hp + jnp.where(hot_now, hot_heal, 0.0))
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
        dec_cd = incoming[:, :, None] & (cast_cooldowns > 0.0)
        cast_cooldowns = jnp.where(dec_cd, cast_cooldowns - 1.0, cast_cooldowns)

    hp = jnp.clip(hp, 0.0, max_hp)
    alive = hp > 0.0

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
    # A timed reduction is felt on the victim's own turns, which is where the client's
    # "-#1 AP (2 turns)" actually bites, and the counter runs down across those turns. A state
    # without the columns has zero rounds everywhere, so both branches below leave the refill at
    # `ap_max`, exactly as before.
    acted = (team == acting[:, None])
    mod_rounds = jnp.where(acted & (mod_rounds > 0), mod_rounds - 1, mod_rounds)
    expired = acted & (mod_rounds <= 0)
    ap_mod = jnp.where(expired, 0.0, ap_mod)
    mp_mod = jnp.where(expired, 0.0, mp_mod)
    ap = jnp.where(done[:, None], ap,
                   jnp.where(next_team_acts, jnp.maximum(state["ap_max"] + ap_mod, 0.0), 0.0))
    mp = jnp.where(done[:, None], mp,
                   jnp.where(next_team_acts, jnp.maximum(state["mp_max"] + mp_mod, 0.0), 0.0))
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
    if has_dot_eot:
        out["dot_eot_rounds"] = dot_eot_rounds
        out["dot_eot_damage"] = dot_eot_damage
    if has_state or has_timer_family:
        out["state_id"] = state_id if has_state else state.get("state_id", jnp.zeros_like(hp))
        out["state_rounds"] = state_rounds if has_state else state.get("state_rounds", jnp.zeros_like(hp))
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
    turn_pos = state["turn_pos"]; actor_done = state["actor_done"]; moved = state["moved"]
    ap_mod = state.get("ap_mod", jnp.zeros_like(ap))
    mp_mod = state.get("mp_mod", jnp.zeros_like(mp))
    mod_rounds = state.get("mod_rounds", jnp.zeros_like(ap))
    has_summons = all(k in tables for k in SUMMON_TABLES)
    if has_summons:
        pool_hp = state.get("pool_hp", jnp.zeros((batch, 2)))
        pool_dmg = state.get("pool_dmg", jnp.zeros((batch, 2)))
        pool_cap = jnp.stack([jnp.sum(max_hp * (team == t), axis=1) for t in range(2)], axis=1)
    has_rules = "rule_kind" in state
    if has_rules:
        rule_kind = state["rule_kind"]; rule_p1 = state["rule_p1"]
        rule_p2 = state["rule_p2"]; rule_p3 = state["rule_p3"]
        rule_window = state["rule_window"]; rule_progress = state["rule_progress"]
        res_strip = state["res_strip"]; strip_rounds = state["strip_rounds"]
        boss_dmg_taken = state["boss_dmg_taken"]; elem_mask = state["elem_mask"]
        ap_spent = state["ap_spent"]
        if has_summons:
            pool_bodies = state.get("pool_bodies", jnp.zeros((batch, 2)))
        else:
            pool_hp = None
            pool_dmg = None
            pool_bodies = None
            pool_cap = None
    has_dot = "spell_triggered_start_of_turn" in tables
    if has_dot:
        dot_rounds = state.get("dot_rounds", jnp.zeros((batch, n)))
        dot_damage = state.get("dot_damage", jnp.zeros((batch, n)))
    has_dot_eot = "spell_triggered_end_of_turn" in tables
    if has_dot_eot:
        dot_eot_rounds = state.get("dot_eot_rounds", jnp.zeros((batch, n)))
        dot_eot_damage = state.get("dot_eot_damage", jnp.zeros((batch, n)))
    has_state = any(key in tables for key in STATE_TABLES)
    if has_state:
        state_id = state.get("state_id", jnp.zeros((batch, n)))
        state_rounds = state.get("state_rounds", jnp.zeros((batch, n)))
    move_a = actions["move"].astype(jnp.int32)
    spell_a = actions["spell"].astype(jnp.int32)
    target_a = actions["target"].astype(jnp.int32)
    still_running = ~state["done"]

    for i in range(n):
        act = (turn_pos == i) & alive[:, i] & (team[:, i] == acting) \
            & ~actor_done[:, i] & still_running
        s = spell_a[:, i]
        f = _take_actor_spell(tables, i, jnp.minimum(s, pass_index))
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
        dist = _apply_move_delta(dist, i, delta, act & do_walk, dist_legacy, cfg)
        moved = at(moved)[:, i].set(jnp.where(do_walk, True, moved[:, i]))
        mp = at(mp)[:, i].set(jnp.where(do_walk, 0.0, mp[:, i]))

        tgt_team = _gather_target(team, tgt)
        same_side = tgt_team == team[:, i]
        team_ok = jnp.where(f["ally"], same_side, ~same_side)
        in_range = (dist[rows, i, tgt] >= f["rmin"]) & (dist[rows, i, tgt] <= f["rmax"])
        range_ok = jnp.where(f["ally"] & dist_legacy, jnp.ones_like(in_range), in_range)
        resist = _element_resist(res, tgt, f["element"])
        # Same per-element picks as the legacy body: spell element for
        # damage/ticks (neutral -> earth), fire slot for heals.
        spell_power = _power_for(power, i, f["element"])
        heal_power = _heal_power(power, i)
        if getattr(cfg, "stochastic_damage", False) and key is not None \
                and "spell_dmg_min" in tables and jax is not None:
            _idx = jnp.minimum(s, tables["spell_dmg_min"].shape[2] - 1)
            _dmin = tables["spell_dmg_min"][rows, i, _idx]
            _dmax = tables["spell_dmg_max"][rows, i, _idx]
            key, k_dmg = jax.random.split(key)
            _roll = jnp.minimum(
                jnp.floor(_dmin + jax.random.uniform(k_dmg, (batch,)) * (_dmax - _dmin + 1.0)),
                _dmax)
            damage = jnp.floor(_roll * (100.0 + spell_power) / 100.0
                               * (100.0 - resist) / 100.0)
        else:
            damage = jnp.floor(f["damage"] * (100.0 + spell_power) / 100.0
                               * (100.0 - resist) / 100.0)
        heal = jnp.floor(f["heal"] * (100.0 + heal_power) / 100.0)
        tgt_alive = _gather_target(alive, tgt)
        legal = act & ~is_pass & (ap[:, i] >= f["ap"]) & tgt_alive & team_ok & range_ok
        landed = legal & ~f["ally"]
        if has_rules:
            out = _rule_cast(hp, max_hp, team, alive, dist, dist_legacy, power[:, i], res,
                             state["round"], acting, rule_kind, rule_p1, rule_p2,
                             rule_p3, rule_window, res_strip, strip_rounds,
                             boss_dmg_taken, elem_mask, pool_hp, pool_dmg,
                             pool_bodies, pool_cap, i, tgt, f, legal, has_summons)
            hp = out["hp"]; rule_window = out["rule_window"]
            res_strip = out["res_strip"]; strip_rounds = out["strip_rounds"]
            boss_dmg_taken = out["boss_dmg_taken"]; elem_mask = out["elem_mask"]
            pool_hp = out["pool_hp"]; pool_dmg = out["pool_dmg"]
            if has_summons:
                pool_bodies = out["pool_bodies"]
        else:
            hit = jnp.where(legal & ~f["ally"], jnp.maximum(damage, 0.0), 0.0)
            mend = jnp.where(legal & f["ally"], heal, 0.0)
            if has_summons:
                tgt_pool = _gather_target(team, tgt)
                standing = _gather_target(pool_hp, tgt_pool)
                striking = _gather_target(pool_dmg, tgt_pool)
                absorb = jnp.minimum(hit, standing)
                hp = at(hp)[rows, tgt].add(mend - (hit - absorb))
                pool_hp = at(pool_hp)[rows, tgt_pool].add(-absorb)
                pool_dmg = at(pool_dmg)[rows, tgt_pool].set(
                    striking * ((standing - absorb) / jnp.maximum(standing, 1.0)))
            else:
                hp = at(hp)[rows, tgt].add(mend - hit)
        if has_dot:
            tick = jnp.floor(f["triggered_start_of_turn"]
                             * (100.0 + spell_power) / 100.0
                             * (100.0 - resist) / 100.0)
            armed = landed & (f["triggered_start_of_turn"] > 0.0) & (f["duration"] > 0.0)
            dot_rounds = at(dot_rounds)[rows, tgt].set(
                jnp.where(armed, f["duration"], dot_rounds[rows, tgt]))
            dot_damage = at(dot_damage)[rows, tgt].set(
                jnp.where(armed, tick, dot_damage[rows, tgt]))
        if has_dot_eot:
            tick_eot = jnp.floor(f["triggered_end_of_turn"]
                                 * (100.0 + spell_power) / 100.0
                                 * (100.0 - resist) / 100.0)
            armed_eot = landed & (f["triggered_end_of_turn"] > 0.0) & (f["duration"] > 0.0)
            dot_eot_rounds = at(dot_eot_rounds)[rows, tgt].set(
                jnp.where(armed_eot, f["duration"], dot_eot_rounds[rows, tgt]))
            dot_eot_damage = at(dot_eot_damage)[rows, tgt].set(
                jnp.where(armed_eot, tick_eot, dot_eot_damage[rows, tgt]))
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
            add = (landed & (f["state_add"] > 0.0)
                   & (f["state_duration"] != 0.0))
            state_id = at(state_id)[rows, tgt].set(
                jnp.where(add, f["state_add"], state_id[rows, tgt]))
            state_rounds = at(state_rounds)[rows, tgt].set(
                jnp.where(add, f["state_duration"], state_rounds[rows, tgt]))
        if has_summons:
            called = legal & (f["bodies"] > 0)
            own = team[:, i]
            pool_hp = jnp.minimum(
                at(pool_hp)[rows, own].add(
                    jnp.where(called, f["bodies"] * f["summon_hp"], 0.0)), pool_cap)
            pool_dmg = jnp.minimum(
                at(pool_dmg)[rows, own].add(
                    jnp.where(called, f["bodies"] * f["summon_damage"], 0.0)), pool_cap)
            if has_rules:
                pool_bodies = at(pool_bodies)[rows, own].add(
                    jnp.where(called, f["bodies"], 0.0))
                trig = ((rule_kind == _R_INVULN) & (rule_p1 == _TR_SUMMON)
                        & (team != own[:, None]) & alive)
                rule_window = jnp.where(trig, jnp.maximum(rule_window, rule_p2),
                                        rule_window)
        if "spell_kill" in tables:
            hp_after = _gather_target(hp, tgt)
            hp = at(hp)[rows, tgt].set(
                jnp.where(landed & (f["kill"] > 0), 0.0, hp_after))
        if "spell_push" in tables:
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
        if "spell_ap_delta" in tables or "spell_mp_delta" in tables:
            landed_mod = landed & ((f["ap_delta"] != 0.0) | (f["mp_delta"] != 0.0))
            ap_mod = at(ap_mod)[rows, tgt].add(jnp.where(landed_mod, f["ap_delta"], 0.0))
            mp_mod = at(mp_mod)[rows, tgt].add(jnp.where(landed_mod, f["mp_delta"], 0.0))
            rounds = jnp.where(landed_mod, jnp.maximum(f["duration"], 1.0), 0.0)
            mod_rounds = at(mod_rounds)[rows, tgt].set(
                jnp.where(landed_mod, jnp.maximum(mod_rounds[rows, tgt], rounds),
                          mod_rounds[rows, tgt]))
        if has_rules:
            ap_spent = at(ap_spent)[:, i].add(jnp.where(legal, f["ap"], 0.0))
        ap = at(ap)[:, i].set(jnp.where(legal, ap[:, i] - f["ap"], ap[:, i]))
        ap = jnp.maximum(ap, 0.0)
        mp = jnp.maximum(mp, 0.0)
        alive = hp > 0.0
        min_ap = jnp.min(tables["spell_ap"][:, i, :], axis=1)
        pass_done = act & is_pass & (moved_before | ~want_move)
        auto_done = act & ~is_pass & (ap[:, i] < min_ap)
        actor_done = at(actor_done)[:, i].set(
            jnp.where(pass_done | auto_done, True, actor_done[:, i]))

    cur_done = _gather_target(actor_done, turn_pos) | ~_gather_target(alive, turn_pos)
    slots = jnp.arange(n)[None, :]
    remaining = alive & (team == acting[:, None]) & ~actor_done
    has_next = jnp.any(remaining & (slots > turn_pos[:, None]), axis=1)
    advance = cur_done & still_running
    flip = advance & ~has_next
    first_next = jnp.argmax(
        (remaining & (slots > turn_pos[:, None])).astype(jnp.int32), axis=1).astype(jnp.int32)

    if has_summons:
        foes = alive & (team != acting[:, None])
        n_foes = jnp.sum(foes, axis=1)
        swing = jnp.where(flip & still_running & (n_foes > 0), pool_dmg[rows, acting], 0.0)
        each = jnp.floor(swing / jnp.maximum(n_foes, 1.0))
        guard = 1 - acting
        standing = pool_hp[rows, guard]
        intercept = jnp.minimum(swing, standing)
        dealt = jnp.maximum(each - jnp.floor(intercept / jnp.maximum(n_foes, 1.0)), 0.0)
        hp = hp - jnp.where(foes, dealt[:, None], 0.0)
        pool_hp = at(pool_hp)[rows, guard].add(-intercept)
        pool_dmg = at(pool_dmg)[rows, guard].set(
            pool_dmg[rows, guard] * ((standing - intercept) / jnp.maximum(standing, 1.0)))

    if has_rules:
        run = flip & ~state["done"]
        end = _rule_end_of_turn(hp, alive, team, dist, dist_legacy, ap_spent, state["round"],
                                acting, rule_kind, rule_p1, rule_p2, rule_window,
                                boss_dmg_taken, elem_mask)
        hp = jnp.where(run[:, None], end["hp"], hp)
        alive = jnp.where(run[:, None], end["alive"], alive)
        rule_window = jnp.where(run[:, None], end["rule_window"], rule_window)
        boss_dmg_taken = jnp.where(run[:, None], end["boss_dmg_taken"], boss_dmg_taken)
        elem_mask = jnp.where(run[:, None], end["elem_mask"], elem_mask)
        ap_spent = jnp.where(run[:, None], end["ap_spent"], ap_spent)
        start = _rule_start_of_turn(hp, max_hp, alive, team, 1 - acting,
                                    rule_kind, rule_p1, rule_p2, rule_window,
                                    rule_progress, res_strip, strip_rounds,
                                    pool_bodies)
        hp = jnp.where(run[:, None], start["hp"], hp)
        alive = jnp.where(run[:, None], start["alive"], alive)
        rule_window = jnp.where(run[:, None], start["rule_window"], rule_window)
        rule_progress = jnp.where(run[:, None], start["rule_progress"], rule_progress)
        res_strip = jnp.where(run[:, None, None], start["res_strip"], res_strip)
        strip_rounds = jnp.where(run[:, None], start["strip_rounds"], strip_rounds)

    if has_dot_eot:
        # A team flip is the ending team's turn close: the TE timer ticks for
        # that team only, exactly like the TB tick below ticks for the
        # incoming team -- the two never cross-fire in one flip.
        ending = ((team == acting[:, None]) & alive
                  & (flip & still_running)[:, None])
        tick_eot_now = ending & (dot_eot_rounds > 0.0)
        hp = hp - jnp.where(tick_eot_now, dot_eot_damage, 0.0)
        dot_eot_rounds = jnp.where(tick_eot_now, dot_eot_rounds - 1.0, dot_eot_rounds)
        dot_eot_damage = jnp.where(dot_eot_rounds > 0.0, dot_eot_damage, 0.0)

    if has_dot:
        # A team flip is the incoming team's turn start, exactly like the legacy
        # body; the poison ticks on the victim's own turns only.
        incoming = ((team == (1 - acting)[:, None]) & alive
                    & (flip & still_running)[:, None])
        tick_now = incoming & (dot_rounds > 0.0)
        hp = hp - jnp.where(tick_now, dot_damage, 0.0)
        dot_rounds = jnp.where(tick_now, dot_rounds - 1.0, dot_rounds)
        dot_damage = jnp.where(dot_rounds > 0.0, dot_damage, 0.0)

    if has_state:
        # A flip is the incoming team's turn start, exactly like the legacy
        # body: positive durations count down there, -1 never decrements.
        incoming = ((team == (1 - acting)[:, None]) & alive
                    & (flip & still_running)[:, None])
        dec = incoming & (state_rounds > 0.0)
        state_rounds = jnp.where(dec, state_rounds - 1.0, state_rounds)
        state_id = jnp.where(dec & (state_rounds <= 0.0), 0.0, state_id)

    hp = jnp.clip(hp, 0.0, max_hp)
    alive = hp > 0.0
    acted = (team == acting[:, None])
    expired = flip[:, None] & acted & (mod_rounds <= 0)
    ap_mod = jnp.where(expired, 0.0, ap_mod)
    mp_mod = jnp.where(expired, 0.0, mp_mod)
    mod_rounds = jnp.where(flip[:, None] & acted, jnp.maximum(mod_rounds - 1, 0), mod_rounds)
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
    cand_next = alive & (team == next_acting[:, None]) & ~actor_done
    first_of_next = jnp.argmax(cand_next.astype(jnp.int32), axis=1).astype(jnp.int32)
    new_turn_pos = jnp.where(flip, first_of_next,
                             jnp.where(advance, first_next, turn_pos))
    next_round = state["round"] + (flip & (acting == 1)).astype(jnp.int32)
    team_alive = jnp.stack([
        jnp.any(alive & (team == t), axis=1) for t in range(2)], axis=1)
    terminal = (~team_alive[:, 0]) | (~team_alive[:, 1]) \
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
    if has_dot_eot:
        out["dot_eot_rounds"] = dot_eot_rounds
        out["dot_eot_damage"] = dot_eot_damage
    if has_state or has_timer_family:
        out["state_id"] = state_id if has_state else state.get("state_id", jnp.zeros_like(hp))
        out["state_rounds"] = state_rounds if has_state else state.get("state_rounds", jnp.zeros_like(hp))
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
    four swarm globals. This is the input-ablation knob, and it is not the same thing as zeroing the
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
    hp_ratio = state["hp"] / jnp.maximum(state["max_hp"], 1.0)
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
    if state["power"].ndim == 3:
        power_feats = [jnp.clip(state["power"][..., k] / 200.0, 0.0, 1.0)
                       for k in range(state["power"].shape[2])]
    else:
        power_feats = [jnp.clip(state["power"] / 200.0, 0.0, 1.0)]
    base = jnp.stack(
        actor_head + power_feats
        + [state["res"][..., k] / 100.0 for k in range(5)], axis=-1)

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
    spell_feats = jnp.stack([
        tables["spell_ap"] / 12.0,
        tables["spell_rmin"] / float(cfg.max_dist),
        tables["spell_rmax"] / float(cfg.max_dist),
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
        # mysteriously did no damage.
        cap = jnp.stack([jnp.sum(state["max_hp"] * (team == t), axis=1)
                         for t in range(2)], axis=1)
        safe = jnp.maximum(cap, 1.0)
        glob += [state["pool_hp"][:, 0] / safe[:, 0], state["pool_hp"][:, 1] / safe[:, 1],
                 state["pool_dmg"][:, 0] / safe[:, 0], state["pool_dmg"][:, 1] / safe[:, 1]]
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
            s0 = state["pool_hp"][:, 0] / safe[:, 0]
            s1 = state["pool_hp"][:, 1] / safe[:, 1]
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

    for s in range(cfg.spells):
        ap_cost = tables["spell_ap"][:, :, s]
        rmin = tables["spell_rmin"][:, :, s]
        rmax = tables["spell_rmax"][:, :, s]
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
        can_cast = act & (state["ap"] >= ap_cost) & jnp.any(valid_target, axis=-1) & (~on_cd)
        spell_mask = at(spell_mask)[:, :, s].set(can_cast)
        target_mask = at(target_mask)[:, :, s, :].set(
            valid_target & can_cast[..., None])

    # Pass: always legal, no target choice. Slot 0 is a harmless placeholder.
    pass_index = cfg.spells
    spell_mask = at(spell_mask)[:, :, pass_index].set(act)
    target_mask = at(target_mask)[:, :, pass_index, 0].set(act)

    return {
        "move": move_mask,
        "spell": spell_mask,
        "target": target_mask,
        "actor": act,
    }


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
    return {"move": move, "spell": spell, "target": target, "logp": logp}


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
    return {"move": move, "spell": spell, "target": target}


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
