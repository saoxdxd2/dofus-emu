"""Token builder: encounter packs / live env state -> typed token tensors.

Port of the spike-approved schema in
`/home/sao/kaggle-out/transpike/REPORT.md` §1/§7 (prototype in that dir's
`tokens.py`). Sequence per board: `[class/global(1), actors(N),
spells(N*(S+1)=25 for N=5/S=4), summon pools(N), zones(cap 8)]` = 44 tokens
at the shipped board shape. Per-type projections live in `model2.py`.

Every feature carries a source tag in the `*_FEATURES` lists (name,
source-tag). Missing emissions are 0 **plus a `*_src_present`=0 bit** so
zero is never read as evidence. Absent tables (zone_shape / eroded /
parry / kill-gate columns / cell / aura in v18 packs2) never crash either
builder: spell lookups default to zeros, the presence bits stay 0, and
parry has no slot in the spike 59-wide spell schema (it is simply not
read).

Two builders, one schema:

* `build_tokens(pack, rows, ...)` -- numpy, pack rows at t0 (the spike
  builder, verbatim semantics). Optional `state=` numpy overrides fill
  the five state slots (erosion/shield/dots/pools) when a caller has
  them; by default they are 0 exactly as in the spike.
* `build_tokens_from_state(state, tables, cfg)` -- backend (jax/numpy)
  arrays from a *live* `env.initial_state`/`env.step` state plus the
  spell tables, for the trainer rollout. Semantics are the live twins
  of the t0 features (documented deviations, identical at t0):
  `same_as_acting`/distances read the current `acting_team` (pack:
  `first_team`), `ap_ratio_t0`/`mp_ratio_t0` read live `ap`/`mp`,
  `is_first_mover_t0` reads the current `turn_pos` when present (else
  the first acting alive slot), `hp_ratio` divides by the erosion-
  effective ceiling exactly like `env.observe`, resist/power fold the
  live `resist_mod`/`power_mod` pools like `observe`, and the state
  slots read live `erosion_total`/`shield`/`dot_*`/`pool_*`. Global
  alive fractions normalize by `cfg.allies`/`cfg.enemies` like
  `observe`'s globals (the spike pack builder normalizes the ours
  count by 1; identical at the shipped allies=1).

Kill-gate derivation (§1.1): per spell_id, effect-141 rows unioned over
levels from `spells.jsonl`, priced predicate
`mechanics.effect_prices_kill(e, True, require_enemy=True)`, columns
via `kill_mask_columns` -- the identical method to killadapt's
`build_packs.py`. Foggernaut 3212 (`a,F3287`) derives enemy permit 0.
The trainer precomputes the per-slot arrays host-side once
(`killgate_arrays`) and injects them into `tables` under
`token_kg_*` keys (the `emp_has_kit` injection pattern in `train.py`);
the live builder reads those, then gated pack columns
(`spell_kill_enemy`/`spell_kill_summoner`) when injected that way, else
zeros with coverage 0. The derived arrays never carry a monster id:
`monster_present` is a `>0` bit only.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, Optional, Tuple

import numpy as np

from combat.encounter.backend import XP

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SPELLS_JSONL = REPO_ROOT / "data" / "game_graph" / "spells.jsonl"

MAX_ZONES = 8
LOG301 = float(np.log(301.0))

# Canonical class order for the learned class embedding (16 rows).
# Mirrors `class_registry.BREED_SLUGS` insertion order; pinned against
# it by `combat/test_tokens.py` so the two cannot drift silently.
TOKEN_CLASSES = (
    "feca", "osamodas", "enutrof", "sram", "xelor", "ecaflip",
    "eniripsa", "iop", "cra", "sadida", "sacrier", "pandawa",
    "rogue", "masqueraider", "foggernaut", "bellaphone",
)
CLASS_VOCAB = {name: i for i, name in enumerate(TOKEN_CLASSES)}

ACTOR_FEATURES = [
    ("is_slot0", "derived: slot index == 0 (player distinguished)"),
    ("same_as_acting", "derived: team == acting team (cfg allies=1: slot0 is team 0 at t0)"),
    ("alive", "pack:alive (spec) / state:alive"),
    ("hp_ratio", "derived: hp/eff_max_hp (observe semantics; erosion-effective live)"),
    ("log_max_hp", "pack:max_hp (spec) / state:max_hp"),
    ("ap_ratio_t0", "derived: ap/ap_max (t0: ap_max if acting+alive else 0; live state:ap)"),
    ("mp_ratio_t0", "derived: mp/mp_max (live state:mp)"),
    ("ap_max/12", "pack:ap_max (spec) / state:ap_max"),
    ("mp_max/12", "pack:mp_max (spec) / state:mp_max"),
    ("dist_to_acting_min/12", "derived: min pairwise pack:dist / state:dist over acting-team others"),
    ("dist_mean_foe/12", "derived: mean pairwise dist over opposing team"),
    ("init_clip", "pack:initiative (spec), clip(i/100,0,1) as env.observe"),
    ("log_init", "derived: log1p(initiative)"),
    ("level/100", "pack:level (spec) / state:level when present"),
    ("res_neutral/100", "pack:res (spec) [5], live folds state:resist_mod"),
    ("res_earth/100", "pack:res (spec), live folds resist_mod"),
    ("res_fire/100", "pack:res (spec), live folds resist_mod"),
    ("res_water/100", "pack:res (spec), live folds resist_mod"),
    ("res_air/100", "pack:res (spec), live folds resist_mod"),
    ("power/200", "pack:power (spec, scalar [B,N]; 3-D powervec scalarized to earth slot), live folds power_mod"),
    ("boss_flag", "pack:boss (spec) / tables:token_actor_boss, else rule_kind>0"),
    ("monster_present", "pack:monster_id>0 / state:monster_id>0 (spec; id value itself never fed)"),
    ("is_first_mover_t0", "derived: first acting-team alive slot at t0; live: current turn_pos when present"),
    ("slot/8", "derived: slot index"),
    ("kit_has_drain", "derived: any own spell ap_delta<0 or steal_damage>0 (pack tables)"),
    ("kit_has_heal", "derived: any own spell heal>0 or TB/TE heal>0"),
    ("kit_has_teleport_swap", "derived: any own spell teleport_kind>0 or swap>0 or throw>0"),
    ("kit_has_zone_spawn", "derived: any own spell zone_kind>0"),
    ("kit_has_summon", "derived: any own spell summon_bodies>0"),
    ("kit_has_gated_enemy_kill", "derived: any own spell kill with killgate enemy permit"),
    ("kit_has_invis", "derived: any own spell invis_duration>0"),
    ("eff_hp_ratio_t0", "state:erosion_total/max_hp (0 at t0; eff_max=max_hp-erosion)"),
    ("shield_ratio_t0", "state:shield/max_hp (0 at t0; absent if no spell_shield)"),
    ("dot_active_t0", "state:dot_rounds+dot_eot_rounds>0 (0 at t0)"),
    ("pool_hp_ratio_t0", "state:pool_hp/max_hp per owner (0 at t0)"),
    ("pool_dmg_ratio_t0", "state:pool_dmg/max_hp per owner (0 at t0)"),
    ("rule_holder", "pack/state:rule_kind>0 (boss packs only; absent -> 0)"),
    ("rule_p1_clip", "pack/state:rule_p1 (boss packs), clip(p1/100,0,1)"),
    ("rule_p2/12", "pack/state:rule_p2 (boss packs)"),
    ("rule_p3/12", "pack/state:rule_p3 (boss packs)"),
    ("zone_live_src_present", "1 iff grid zone state (zone_kind_cell) exists; 0 for packs2 pairwise boards"),
    ("killgate_src_present", "killgate derivation coverage for this actor's spells (1 if all in spells.jsonl)"),
]

SPELL_FEATURES = [
    ("ap/12", "pack:spell_ap / tables:spell_ap"),
    ("rmin/12", "pack:spell_rmin"),
    ("rmax/12", "pack:spell_rmax"),
    ("log_dmg", "pack:spell_damage"),
    ("log_heal", "pack:spell_heal"),
    ("element/5", "pack:spell_element"),
    ("ally", "pack:spell_ally"),
    ("log_dmg_per_ap", "derived: log1p(damage/max(ap,1))/log61 (as observe)"),
    ("log_heal_per_ap", "derived: log1p(heal/max(ap,1))/log61"),
    ("kill_raw", "pack:spell_kill (MECH_TABLES; ungated in packs2)"),
    ("kill_gated_enemy", "killgate: priced kill enemy-permit (mechanics.effect_prices_kill require_enemy)"),
    ("kill_summoner", "killgate: kill_mask_columns summoner permit"),
    ("push/12", "pack:spell_push (MECH_TABLES)"),
    ("ap_delta/6", "pack:spell_ap_delta (MECH_TABLES)"),
    ("mp_delta/4", "pack:spell_mp_delta (MECH_TABLES)"),
    ("duration/5", "pack:spell_duration (MECH_TABLES)"),
    ("summon_bodies/8", "pack:spell_summon_bodies (SUMMON_TABLES)"),
    ("log_summon_hp", "pack:spell_summon_hp"),
    ("log_summon_dmg", "pack:spell_summon_damage"),
    ("dmg_elem_neutral", "pack:spell_damage_elem[5] log1p/log301"),
    ("dmg_elem_earth", "pack:spell_damage_elem"),
    ("dmg_elem_fire", "pack:spell_damage_elem"),
    ("dmg_elem_water", "pack:spell_damage_elem"),
    ("dmg_elem_air", "pack:spell_damage_elem"),
    ("log_steal_dmg", "pack:spell_steal_damage (STEAL_TABLES; drain-healback)"),
    ("steal_elem/5", "pack:spell_steal_element"),
    ("log_tb_dmg", "pack:spell_triggered_start_of_turn"),
    ("log_te_dmg", "pack:spell_triggered_end_of_turn"),
    ("log_tb_heal", "pack:spell_triggered_start_of_turn_heal (HOT_TABLES)"),
    ("log_te_heal", "pack:spell_triggered_end_of_turn_heal"),
    ("buff_power/100", "pack:spell_buff_power clip (BUFF_POOL_TABLES)"),
    ("buff_ap/6", "pack:spell_buff_ap"),
    ("buff_mp/4", "pack:spell_buff_mp"),
    ("log_shield", "pack:spell_shield (SHIELD_TABLES)"),
    ("teleport_kind/6", "pack:spell_teleport_kind (WAVE2)"),
    ("swap", "pack:spell_swap"),
    ("throw", "pack:spell_throw"),
    ("carry", "pack:spell_carry"),
    ("zone_kind/3", "pack:spell_zone_kind (1 trap, 2 glyph, 3 bomb-mark)"),
    ("zone_radius/6", "pack:spell_zone_radius clip"),
    ("log_zone_dmg", "pack:spell_zone_damage"),
    ("zone_elem/5", "pack:spell_zone_elem"),
    ("zone_duration/5", "pack:spell_zone_duration"),
    ("zone_endturn", "pack:spell_zone_endturn"),
    ("zone_shape_src_present", "1 iff spell_zone_shape table present (absent in packs2; live_adapter emits it)"),
    ("erosion_pct/100", "pack:spell_erosion_pct (EROSION_TABLES; bonus over base-10% cfg)"),
    ("erosion_duration/5", "pack:spell_erosion_duration"),
    ("eroded_src_present", "1 iff spell_eroded_pct table present (absent in packs2; live_adapter/BD emit)"),
    ("global_cd/10", "pack:spell_global_cooldown clip>=0 (LIMIT_TABLES)"),
    ("min_interval/10", "pack:spell_min_cast_interval"),
    ("initial_cd/10", "pack:spell_initial_cooldown"),
    ("test_los", "pack:spell_test_los (grid-align)"),
    ("cast_in_line", "pack:spell_cast_in_line"),
    ("state_add_present", "pack:spell_state_add != 0 (STATE_TABLES; id value not fed)"),
    ("dispel_any", "pack:spell_dispel_spell!=0 or spell_dispel_all!=0 (DISPEL_TABLES)"),
    ("spell_valid", "pack:spell_ids>0"),
    ("is_pass", "derived: PASS token appended per actor (index S)"),
    ("killgate_src_present", "killgate: spell_id found in spells.jsonl (141-row derivation ran)"),
    ("aura_src_present", "1 iff a spell_aura_* table present (row-only aura=1.0 carriage in mechanics; no table/env entity in packs2)"),
]

SUMMON_FEATURES = [
    ("owner_slot/8", "derived: pool owner slot (state:pool_hp/pool_dmg are per-owner [B,N])"),
    ("owner_alive_t0", "pack/state:alive of owner"),
    ("owner_same_as_acting", "derived"),
    ("pool_hp_ratio", "state:pool_hp / team max_hp cap (0 at t0)"),
    ("pool_dmg_ratio", "state:pool_dmg / cap (0 at t0)"),
    ("owner_kit_has_summon", "derived: any own spell summon_bodies>0"),
    ("max_summons/8", "pack:max_summons / tables:token_max_summons when present"),
    ("is_pool_abstraction", "constant 1: mean-field pool, not a summon actor (no species/cell/turn today)"),
]

ZONE_FEATURES = [
    ("kind/3", "state:zone_kind_cell aggregated per zone cell (grid only)"),
    ("shape/7", "derived: spell_zone_shape lookup (0 when the table is absent; packs2 -> 0)"),
    ("radius/6", "pack:spell_zone_radius (spawn def) / live zone radius (0 in the cell path)"),
    ("cell_frac", "derived: zone cell / 560 (grid_arenas NB_CELLS)"),
    ("rounds_left/5", "state:zone_rounds"),
    ("owner_slot/8", "state:zone_owner"),
    ("owner_same_as_acting", "derived from zone_owner team"),
    ("log_dmg_tick", "state:zone_dmg log1p/log301"),
    ("elem/5", "state:zone_elem"),
    ("endturn", "state:zone_endturn_cell"),
    ("occupants/5", "derived: live actors on zone cells (grid only, state:cell when present)"),
    ("src_present", "1 iff grid zone state exists (zone_kind_cell in state); 0 for packs2 pairwise boards"),
]

GLOBAL_FEATURES = [
    ("ours_alive_frac", "derived: alive acting-team / allies (pack builder: /1 spike semantics)"),
    ("theirs_alive_frac", "derived: alive opposing / enemies"),
    ("mean_hp_ours", "derived hp_ratio means (observe glob base)"),
    ("mean_hp_theirs", "derived"),
    ("mean_dist_ours/12", "derived"),
    ("mean_dist_theirs/12", "derived"),
    ("mean_ap_ours", "derived ap ratios (t0 pack / live state)"),
    ("mean_ap_theirs", "derived"),
    ("is_boss_pack", "pack:boss_pack flag if present else any boss"),
    ("has_rules", "pack/state:rule_kind present (pack file / live state)"),
]

TYPE_GLOBAL, TYPE_ACTOR, TYPE_SPELL, TYPE_SUMMON, TYPE_ZONE = 0, 1, 2, 3, 4

FEATURE_WIDTHS = {
    "actor": len(ACTOR_FEATURES), "spell": len(SPELL_FEATURES),
    "summon": len(SUMMON_FEATURES), "zone": len(ZONE_FEATURES),
    "global": len(GLOBAL_FEATURES),
}

# Spell-table keys the live builder prefers for its presence bits.
_ZONE_SHAPE_TABLE = "spell_zone_shape"
_ERODED_TABLE = "spell_eroded_pct"
_AURA_TABLES = ("spell_aura_kind", "spell_aura")


def _killgate_for_spells(spell_ids, spells_index):
    """{(sid): (enemy, summoner, in_index)} via spells.jsonl 141 rows.

    Mirrors killadapt/build_packs.py: priced predicate
    effect_prices_kill(e, True, require_enemy=True); columns from
    kill_mask_columns over deduped 141 rows. Imported lazily (mechanics
    is stdlib-only at import, but lazy keeps tokens importable on the
    numpy-only fallback interpreter exactly like train.py's helpers)."""
    from combat.encounter.mechanics import effect_prices_kill, kill_mask_columns

    def is_priced(e):
        return effect_prices_kill(e, True, require_enemy=True)

    out = {}
    for sid in sorted({int(x) for x in np.unique(spell_ids)}):
        if sid <= 0:
            continue
        rec = spells_index.get(sid)
        if rec is None:
            out[sid] = (0.0, 0.0, 0.0)
            continue
        eff141, seen = [], set()
        for lv in rec.get("levels") or []:
            for e in lv.get("effects") or []:
                if e.get("effect_id") == 141:
                    key = (e.get("target_mask", ""), e.get("delay", 0))
                    if key not in seen:
                        seen.add(key)
                        eff141.append(e)
        cols = kill_mask_columns(eff141, is_priced)
        priced = any(is_priced(e) for e in eff141)
        enemy = 1.0 if (cols["kill_enemy"] > 0 or (priced and not eff141)) else float(cols["kill_enemy"])
        out[sid] = (enemy, float(cols["kill_summoner"]), 1.0)
    return out


def load_spells_index(path=None):
    """`spells.jsonl` -> {spell_id: record}. Raises when the file is
    absent; callers that must not crash (the trainer) catch it and fall
    back to gated pack columns / zeros."""
    idx = {}
    with open(path or SPELLS_JSONL) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            idx[int(r["spell_id"])] = r
    return idx


def killgate_arrays(spell_ids, spells_index=None, gated_enemy=None,
                    gated_summoner=None):
    """Per-slot `(enemy, summoner, coverage)` float32 arrays shaped like
    `spell_ids` ([B, N, S]).

    Derivation from `spells_index` wins (spike §1.1); gated pack columns
    are the fallback when no index is given (coverage 1 on real slots);
    neither -> zeros with coverage 0 (never a crash, never evidence)."""
    spell_ids = np.asarray(spell_ids)
    shape = spell_ids.shape
    enemy = np.zeros(shape, np.float32)
    summoner = np.zeros(shape, np.float32)
    cov = np.zeros(shape, np.float32)
    if spells_index is not None:
        kg = _killgate_for_spells(spell_ids, spells_index)
        for sid, (en, su, c) in kg.items():
            m = spell_ids == sid
            enemy[m] = en
            summoner[m] = su
            cov[m] = c
        return enemy, summoner, cov
    if gated_enemy is not None:
        enemy = np.asarray(gated_enemy, dtype=np.float32).reshape(shape).copy()
        cov = (spell_ids > 0).astype(np.float32)
    if gated_summoner is not None:
        summoner = np.asarray(gated_summoner, dtype=np.float32).reshape(shape).copy()
    return enemy, summoner, cov


def _class_ids_for(classes_raw, class_vocab=None):
    """Class ids for raw class strings.

    A caller-supplied `class_vocab` dict keeps the spike's dynamic
    `setdefault` behaviour (mutated in place, smoke parity). Without
    one, the canonical `CLASS_VOCAB` applies and unknown names read 0
    (single-corpus trainer runs carry one real class per file)."""
    if class_vocab is not None:
        return (np.array([class_vocab.setdefault(c, len(class_vocab))
                          for c in classes_raw], np.int32), class_vocab)
    vocab = dict(CLASS_VOCAB)
    return (np.array([vocab.get(str(c).strip().lower(), 0)
                      for c in classes_raw], np.int32), vocab)


def get(pack, key, rows):
    return pack[key][rows]


def _res5(res):
    """[B, N, E] -> [B, N, 5] zero-padded/truncated (packs carry 5)."""
    res = np.asarray(res)
    out = np.zeros(res.shape[:2] + (5,), np.float32)
    e = min(5, res.shape[-1]) if res.ndim >= 3 else 0
    if e:
        out[..., :e] = res[..., :e].astype(np.float32)
    return out


def build_tokens(pack, rows, spells_index=None, killgate=None,
                 class_vocab=None, state=None, spells_path=None):
    """pack: dict-like npz arrays. rows: index array into pack boards.

    Returns dict of float32/bool arrays + feature lists. All spell
    features are pack-table sourced; missing keys become 0 with
    src_present=0. `state` (optional numpy arrays keyed erosion_total /
    shield / dot_rounds / dot_eot_rounds / pool_hp / pool_dmg, shaped
    [B, N] over the selected rows) fills the five state slots; absent
    -> the spike's t0 zeros.
    """
    rows = np.asarray(rows)
    hp = get(pack, "hp", rows).astype(np.float32)
    max_hp = get(pack, "max_hp", rows).astype(np.float32)
    B, N = hp.shape
    alive = get(pack, "alive", rows).astype(bool)
    ap_max = get(pack, "ap_max", rows).astype(np.float32)
    mp_max = get(pack, "mp_max", rows).astype(np.float32)
    res = _res5(get(pack, "res", rows).astype(np.float32))
    power = get(pack, "power", rows).astype(np.float32)
    if power.ndim == 3:
        power = power[..., 1]  # earth slot scalarization (spike)
    dist = get(pack, "dist", rows).astype(np.float32)
    init = get(pack, "initiative", rows).astype(np.float32)
    level = get(pack, "level", rows).astype(np.float32) if "level" in pack else np.zeros_like(hp)
    boss = get(pack, "boss", rows).astype(np.float32) if "boss" in pack else np.zeros_like(hp)
    monster_id = get(pack, "monster_id", rows) if "monster_id" in pack else np.zeros((B, N), int)
    first_team = get(pack, "first_team", rows).astype(int)
    team = (np.arange(N)[None, :] >= 1).astype(int)  # allies=1 convention
    same_acting = (team == first_team[:, None])
    spell_ids = get(pack, "spell_ids", rows).astype(int)
    S = spell_ids.shape[2]

    if killgate is None:
        if spells_index is None:
            spells_index = load_spells_index(spells_path)
        killgate = _killgate_for_spells(spell_ids, spells_index)
    kg_enemy = np.zeros((B, N, S), np.float32)
    kg_sum = np.zeros((B, N, S), np.float32)
    kg_cov = np.zeros((B, N, S), np.float32)
    for sid, (en, su, cov) in killgate.items():
        m = spell_ids == sid
        kg_enemy[m] = en
        kg_sum[m] = su
        kg_cov[m] = cov

    def sp(key, default=0.0):
        if key in pack:
            return pack[key][rows].astype(np.float32)
        return np.full((B, N, S), float(default), np.float32)

    spell_damage = sp("spell_damage")
    spell_heal = sp("spell_heal")
    spell_ap = sp("spell_ap")
    ap_delta = sp("spell_ap_delta")
    steal = sp("spell_steal_damage")
    tb_heal = sp("spell_triggered_start_of_turn_heal")
    te_heal = sp("spell_triggered_end_of_turn_heal")

    # ---- actor tokens ----
    hp_ratio = hp / np.maximum(max_hp, 1.0)
    ap_cur = np.where(same_acting & alive, ap_max, 0.0)
    mp_cur = np.where(same_acting & alive, mp_max, 0.0)
    eye = np.eye(N, dtype=bool)[None]
    dist_masked = np.where(eye, np.inf, dist)
    team_eq = team[None, :, None] == team[None, None, :]
    acting_others = same_acting[:, None, :] & alive[:, None, :] & ~eye
    dist_acting_min = np.min(np.where(acting_others, dist_masked, np.inf), axis=2)
    dist_acting_min = np.where(np.isfinite(dist_acting_min), dist_acting_min, 0.0) / 12.0
    foe = (~same_acting)[:, None, :] & alive[:, None, :]
    cnt = np.maximum(foe.sum(axis=2), 1)
    dist_foe_mean = (np.where(foe, dist, 0.0).sum(axis=2) / cnt) / 12.0
    cand = same_acting & alive
    first_mover = np.argmax(cand.astype(int), axis=1)
    is_mover = (np.arange(N)[None, :] == first_mover[:, None]).astype(np.float32)
    has_rule = "rule_kind" in pack
    rule_kind = get(pack, "rule_kind", rows).astype(np.float32) if has_rule else np.zeros_like(hp)

    def rule_p(k):
        return get(pack, k, rows).astype(np.float32) if k in pack else np.zeros_like(hp)

    st = state or {}

    def st_arr(key):
        if key in st:
            return np.asarray(st[key], dtype=np.float32)
        return np.zeros_like(hp)

    parts = [
        (np.arange(N)[None, :] == 0).astype(np.float32) * np.ones((B, 1), np.float32),
        same_acting.astype(np.float32), alive.astype(np.float32), hp_ratio,
        np.log1p(max_hp) / np.log(10001.0),
        ap_cur / np.maximum(ap_max, 1.0), mp_cur / np.maximum(mp_max, 1.0),
        ap_max / 12.0, mp_max / 12.0, dist_acting_min.astype(np.float32), dist_foe_mean.astype(np.float32),
        np.clip(init / 100.0, 0, 1), np.log1p(np.maximum(init, 0)) / np.log(10001.0),
        level / 100.0,
    ]
    for e in range(5):
        parts.append(res[:, :, e] / 100.0)
    parts += [
        np.clip(power / 200.0, 0, 1), boss, (monster_id > 0).astype(np.float32), is_mover,
        np.broadcast_to((np.arange(N) / 8.0).astype(np.float32), (B, N)),
        ((ap_delta < 0) | (steal > 0)).any(axis=2).astype(np.float32),
        ((spell_heal > 0) | (tb_heal > 0) | (te_heal > 0)).any(axis=2).astype(np.float32),
        ((sp("spell_teleport_kind") > 0) | (sp("spell_swap") > 0) | (sp("spell_throw") > 0)).any(axis=2).astype(np.float32),
        (sp("spell_zone_kind") > 0).any(axis=2).astype(np.float32),
        (sp("spell_summon_bodies") > 0).any(axis=2).astype(np.float32),
        ((sp("spell_kill") > 0) & (kg_enemy > 0)).any(axis=2).astype(np.float32),
        (sp("spell_invis_duration") > 0).any(axis=2).astype(np.float32),
        (st_arr("erosion_total") / np.maximum(max_hp, 1.0)).astype(np.float32),
        (st_arr("shield") / np.maximum(max_hp, 1.0)).astype(np.float32),
        (((st_arr("dot_rounds") + st_arr("dot_eot_rounds")) > 0)).astype(np.float32),
        (st_arr("pool_hp") / np.maximum(max_hp, 1.0)).astype(np.float32),
        (st_arr("pool_dmg") / np.maximum(max_hp, 1.0)).astype(np.float32),
        (rule_kind > 0).astype(np.float32),
        np.clip(rule_p("rule_p1") / 100.0, 0, 1), rule_p("rule_p2") / 12.0, rule_p("rule_p3") / 12.0,
        np.zeros_like(hp),  # zone_live_src_present: no grid cell state on pack rows
        (kg_cov > 0).all(axis=2).astype(np.float32) if S else np.zeros_like(hp),
    ]
    actor = np.stack(parts, axis=-1).astype(np.float32)
    assert actor.shape[-1] == len(ACTOR_FEATURES), (actor.shape, len(ACTOR_FEATURES))

    # ---- spell tokens (+ PASS) ----
    def lg(x):
        return np.log1p(np.maximum(x, 0.0)) / LOG301

    dmg_elem = pack["spell_damage_elem"][rows].astype(np.float32) if "spell_damage_elem" in pack \
        else np.zeros((B, N, S, 5), np.float32)
    ap_safe = np.maximum(spell_ap, 1.0)
    zone_shape_present = 1.0 if _ZONE_SHAPE_TABLE in pack else 0.0
    eroded_present = 1.0 if _ERODED_TABLE in pack else 0.0
    aura_present = 1.0 if any(k in pack for k in _AURA_TABLES) else 0.0
    sp_parts = [
        spell_ap / 12.0, sp("spell_rmin") / 12.0, sp("spell_rmax") / 12.0,
        lg(spell_damage), lg(spell_heal), sp("spell_element") / 5.0, sp("spell_ally"),
        np.log1p(spell_damage / ap_safe) / np.log(61.0),
        np.log1p(spell_heal / ap_safe) / np.log(61.0),
        sp("spell_kill"), kg_enemy * (sp("spell_kill") > 0), kg_sum,
        sp("spell_push") / 12.0, ap_delta / 6.0, sp("spell_mp_delta") / 4.0, sp("spell_duration") / 5.0,
        np.clip(sp("spell_summon_bodies") / 8.0, 0, 1), lg(sp("spell_summon_hp")), lg(sp("spell_summon_damage")),
    ]
    for e in range(5):
        sp_parts.append(lg(dmg_elem[:, :, :, e]) if dmg_elem.shape[-1] > e
                        else np.zeros((B, N, S), np.float32))
    sp_parts += [
        lg(steal), sp("spell_steal_element") / 5.0,
        lg(sp("spell_triggered_start_of_turn")), lg(sp("spell_triggered_end_of_turn")),
        lg(tb_heal), lg(te_heal),
        np.clip(sp("spell_buff_power") / 100.0, 0, 1), sp("spell_buff_ap") / 6.0,
        sp("spell_buff_mp") / 4.0, lg(sp("spell_shield")),
        sp("spell_teleport_kind") / 6.0, sp("spell_swap"), sp("spell_throw"), sp("spell_carry"),
        sp("spell_zone_kind") / 3.0, np.clip(sp("spell_zone_radius") / 6.0, 0, 1),
        lg(sp("spell_zone_damage")), sp("spell_zone_elem") / 5.0,
        sp("spell_zone_duration") / 5.0, sp("spell_zone_endturn"),
        np.full((B, N, S), zone_shape_present, np.float32),
        sp("spell_erosion_pct") / 100.0, sp("spell_erosion_duration") / 5.0,
        np.full((B, N, S), eroded_present, np.float32),
        np.clip(np.maximum(sp("spell_global_cooldown"), 0) / 10.0, 0, 1),
        np.clip(np.maximum(sp("spell_min_cast_interval"), 0) / 10.0, 0, 1),
        np.clip(np.maximum(sp("spell_initial_cooldown"), 0) / 10.0, 0, 1),
        sp("spell_test_los"), sp("spell_cast_in_line"),
        (sp("spell_state_add") != 0).astype(np.float32),
        ((sp("spell_dispel_spell") != 0) | (sp("spell_dispel_all") != 0)).astype(np.float32),
        (spell_ids > 0).astype(np.float32),
        np.zeros((B, N, S), np.float32),  # is_pass (set on PASS token below)
        kg_cov,
        np.full((B, N, S), aura_present, np.float32),
    ]
    spell = np.stack(sp_parts, axis=-1).astype(np.float32)
    assert spell.shape[-1] == len(SPELL_FEATURES), (spell.shape, len(SPELL_FEATURES))
    pass_tok = np.zeros((B, N, 1, spell.shape[-1]), np.float32)
    pass_idx = [x[0] for x in SPELL_FEATURES].index("is_pass")
    pass_tok[:, :, 0, pass_idx] = 1.0
    valid_idx = [x[0] for x in SPELL_FEATURES].index("spell_valid")
    pass_tok[:, :, 0, valid_idx] = 1.0
    spell_all = np.concatenate([spell, pass_tok], axis=2)  # [B,N,S+1,Fs]

    # ---- summon pool tokens ----
    max_summons = get(pack, "max_summons", rows).astype(np.float32) if "max_summons" in pack else np.zeros_like(hp)
    actor_pool_hp = (st_arr("pool_hp") / np.maximum(max_hp, 1.0)).astype(np.float32)
    actor_pool_dmg = (st_arr("pool_dmg") / np.maximum(max_hp, 1.0)).astype(np.float32)
    summon = np.stack([
        np.broadcast_to((np.arange(N) / 8.0).astype(np.float32), (B, N)),
        alive.astype(np.float32), same_acting.astype(np.float32),
        actor_pool_hp, actor_pool_dmg,
        (sp("spell_summon_bodies") > 0).any(axis=2).astype(np.float32),
        max_summons / 8.0, np.ones_like(hp),
    ], axis=-1).astype(np.float32)
    assert summon.shape[-1] == len(SUMMON_FEATURES)

    # ---- zone tokens (live zones need grid state; packs -> all pad) ----
    zone = np.zeros((B, MAX_ZONES, len(ZONE_FEATURES)), np.float32)
    zone_mask = np.zeros((B, MAX_ZONES), bool)

    # ---- global token features ----
    def mean_over(x, m):
        return (np.where(m, x, 0).sum(axis=1) / np.maximum(m.sum(axis=1), 1)).astype(np.float32)

    ours = alive & same_acting
    theirs = alive & ~same_acting
    if "boss_pack" in pack and np.asarray(pack["boss_pack"]).size == len(rows):
        is_boss_pack = np.asarray(pack["boss_pack"])[rows].astype(np.float32)
    elif "boss_pack" in pack and np.asarray(pack["boss_pack"]).size == 1:
        is_boss_pack = np.full(B, float(np.asarray(pack["boss_pack"]).reshape(-1)[0]), np.float32)
    else:
        is_boss_pack = boss.any(axis=1).astype(np.float32)
    glob = np.stack([
        ours.sum(axis=1) / 1.0,  # spike semantics (allies=1 packs)
        theirs.sum(axis=1) / max(N - 1, 1),
        mean_over(hp_ratio, ours), mean_over(hp_ratio, theirs),
        mean_over(dist_acting_min, ours), mean_over(dist_foe_mean, theirs),
        mean_over(ap_cur / np.maximum(ap_max, 1), ours), mean_over(ap_cur / np.maximum(ap_max, 1), theirs),
        is_boss_pack, np.full(B, 1.0 if has_rule else 0.0, np.float32),
    ], axis=-1).astype(np.float32)
    assert glob.shape[-1] == len(GLOBAL_FEATURES)

    # ---- class ids ----
    classes_raw = [str(pack["_classes"][r]) if "_classes" in pack else "?" for r in rows]
    class_ids, class_vocab = _class_ids_for(classes_raw, class_vocab)

    spell_flat = spell_all.reshape(B, N * (S + 1), spell_all.shape[-1])
    spell_mask = np.concatenate([(spell_ids > 0), np.ones((B, N, 1), bool)], axis=2).reshape(B, -1)
    out = {
        "global": glob, "actor": actor, "spell": spell_all, "spell_flat": spell_flat,
        "summon": summon, "zone": zone,
        "actor_mask": alive, "spell_mask": spell_mask, "zone_mask": zone_mask,
        "class_ids": class_ids, "classes_raw": classes_raw, "class_vocab": class_vocab,
        "spell_ids": spell_ids, "killgate": killgate,
        "first_team": first_team, "is_mover_t0": first_mover,
        "features": {"actor": ACTOR_FEATURES, "spell": SPELL_FEATURES,
                     "summon": SUMMON_FEATURES, "zone": ZONE_FEATURES, "global": GLOBAL_FEATURES},
        "shapes": {"actor": actor.shape, "spell": spell_all.shape, "spell_flat": spell_flat.shape,
                   "summon": summon.shape, "zone": zone.shape, "global": glob.shape},
    }
    return out


# ---------------------------------------------------------------------------
# Live-state builder (trainer rollout / PPO loss recompute)
# ---------------------------------------------------------------------------

def _xget(table, key, shape):
    """XP array for `table[key]` cast float32, or zeros of `shape`."""
    if key in table:
        return XP.asarray(table[key], dtype=XP.float32)
    return XP.zeros(shape, dtype=XP.float32)


def _zone_tokens_from_state(state, tables, cfg, B, acting):
    """Zone tokens [B, MAX_ZONES, 12] + mask [B, MAX_ZONES] (XP).

    Grid boards only (`zone_kind_cell` [B, C] in state): the first
    MAX_ZONES nonzero-kind cells in cell order (traced argsort key:
    nonzero cells rank by index, zero cells after). Features read the
    cell arrays; `shape`/`radius` stay 0 (no per-cell shape/radius
    carriage in env state -- the spawn-def values live on spell
    tokens), `occupants` counts live actors whose `cell` equals the
    zone cell when actor cells exist. Absent zone state (every packs2
    pairwise board) -> all-pad zeros with src_present 0, never a crash.
    """
    F = len(ZONE_FEATURES)
    if "zone_kind_cell" not in state:
        return (XP.zeros((B, MAX_ZONES, F), dtype=XP.float32),
                XP.zeros((B, MAX_ZONES), dtype=bool))
    kind_cell = XP.asarray(state["zone_kind_cell"]).astype(XP.int32)  # [B, C]
    C = kind_cell.shape[1]
    cells = XP.arange(C, dtype=XP.int32)[None, :]
    key = XP.where(kind_cell > 0, cells, cells + C)
    idx = XP.argsort(key, axis=1)[:, :MAX_ZONES]                     # [B, Z]

    def gather(key_name, default, dtype):
        if key_name not in state:
            return XP.full((B, MAX_ZONES), default, dtype=dtype)
        arr = XP.asarray(state[key_name])
        return XP.take_along_axis(arr, idx, axis=1).astype(dtype)

    kind = gather("zone_kind_cell", 0, XP.float32)
    mask = kind > 0
    owner = gather("zone_owner", -1, XP.int32)
    rounds = gather("zone_rounds", 0.0, XP.float32)
    dmg = gather("zone_dmg", 0.0, XP.float32)
    elem = gather("zone_elem", 0, XP.float32)
    endturn = gather("zone_endturn_cell", 0.0, XP.float32)
    team = XP.asarray(state["team"])
    owner_team = XP.take_along_axis(
        team, XP.clip(owner, 0, team.shape[1] - 1), axis=1)
    owner_same = ((owner >= 0) & (owner_team == acting[:, None])).astype(XP.float32)
    if "cell" in state:
        actor_cell = XP.asarray(state["cell"]).astype(XP.int32)      # [B, N]
        alive_m = XP.asarray(state["alive"]).astype(bool)
        occ = XP.sum((actor_cell[:, None, :] == idx[:, :, None])
                     & alive_m[:, None, :], axis=2).astype(XP.float32)
    else:
        occ = XP.zeros((B, MAX_ZONES), dtype=XP.float32)
    src = mask.astype(XP.float32)
    zone = XP.stack([
        kind / 3.0, XP.zeros_like(kind), XP.zeros_like(kind),
        idx.astype(XP.float32) / 560.0, rounds / 5.0,
        XP.clip(owner, 0, None).astype(XP.float32) / 8.0, owner_same,
        XP.log1p(XP.maximum(dmg, 0.0)) / LOG301, elem / 5.0, endturn,
        occ / 5.0, src,
    ], axis=-1).astype(XP.float32)
    return zone, mask


def build_tokens_from_state(state, tables, cfg, killgate_arrays_in=None):
    """Live `env` state + spell `tables` -> token dict (XP arrays).

    Keys mirror `build_tokens`' array outputs: `global` [B,10],
    `actor` [B,N,42], `spell` [B,N,S+1,59], `spell_flat`
    [B,N*(S+1),59], `summon` [B,N,8], `zone` [B,8,12], masks
    (`actor_mask` [B,N] alive, `spell_mask` [B,N*(S+1)] valid+PASS,
    `zone_mask` [B,8]), `class_ids` [B], `spell_ids` [B,N,S].

    Kill-gate arrays: `killgate_arrays_in` `(enemy, summoner, cov)`
    [B,N,S] when given, else `tables["token_kg_*"]` (trainer-injected),
    else gated columns `spell_kill_enemy`/`spell_kill_summoner`, else
    zeros/coverage 0. `class_ids` from `tables["token_class_ids"]`
    else 0. `max_summons` from `tables["token_max_summons"]` else 0.
    Boss flag from `tables["token_actor_boss"]` else `rule_kind>0`.
    All table lookups are presence-gated: a v18 pack (no zone_shape /
    eroded / parry / gate / cell / aura tables) builds with zeros and
    presence bits 0.
    """
    hp = XP.asarray(state["hp"], dtype=XP.float32)
    B, N = hp.shape
    max_hp = XP.asarray(state["max_hp"], dtype=XP.float32)
    alive = XP.asarray(state["alive"]).astype(bool)
    ap_max = XP.asarray(state["ap_max"], dtype=XP.float32)
    mp_max = XP.asarray(state["mp_max"], dtype=XP.float32)
    ap_cur = XP.asarray(state["ap"], dtype=XP.float32)
    mp_cur = XP.asarray(state["mp"], dtype=XP.float32)
    team = XP.asarray(state["team"]).astype(XP.int32)
    acting = XP.asarray(state["acting_team"]).astype(XP.int32)
    same_acting = team == acting[:, None]
    init = XP.asarray(state["initiative"], dtype=XP.float32) \
        if "initiative" in state else XP.zeros_like(hp)
    level = XP.asarray(state["level"], dtype=XP.float32) \
        if "level" in state else XP.zeros_like(hp)
    dist = XP.asarray(state["dist"], dtype=XP.float32)

    # Erosion-effective HP ceiling, mirroring env.observe.
    eff_max = max_hp
    if "erosion_total" in state and getattr(cfg, "erosion", True):
        eff_max = XP.maximum(
            max_hp - XP.asarray(state["erosion_total"], dtype=XP.float32), 1.0)
    hp_ratio = hp / XP.maximum(eff_max, 1.0)

    # Effective power/resists, mirroring observe's mod folding.
    power = XP.asarray(state["power"], dtype=XP.float32)
    if "power_mod" in state:
        pm = XP.asarray(state["power_mod"], dtype=XP.float32)
        power = power + (pm[:, :, None] if power.ndim == 3 else pm)
    if power.ndim == 3:
        power = power[..., 1]  # earth slot scalarization (spike)
    res = XP.asarray(state["res"], dtype=XP.float32)
    if res.ndim == 3:
        res = res[:, :, :5]
        if res.shape[-1] < 5:
            res = XP.concatenate(
                [res, XP.zeros((B, N, 5 - res.shape[-1]), dtype=XP.float32)], axis=2)
    else:
        res = XP.zeros((B, N, 5), dtype=XP.float32)
    if "resist_mod" in state:
        res = res + XP.asarray(state["resist_mod"], dtype=XP.float32)

    eye = XP.eye(N, dtype=bool)[None]
    big = XP.float32(1.0e9)
    dist_masked = XP.where(eye, big, dist)
    acting_others = same_acting[:, None, :] & alive[:, None, :] & ~eye
    dist_min = XP.min(XP.where(acting_others, dist_masked, big), axis=2)
    has_acting_other = XP.any(acting_others, axis=2)
    dist_acting_min = XP.where(has_acting_other, dist_min, 0.0) / 12.0
    foe = (~same_acting)[:, None, :] & alive[:, None, :]
    foe_cnt = XP.maximum(XP.sum(foe, axis=2).astype(XP.float32), 1.0)
    dist_foe_mean = XP.sum(XP.where(foe, dist, 0.0), axis=2) / foe_cnt / 12.0

    if "turn_pos" in state:
        turn_pos = XP.asarray(state["turn_pos"]).astype(XP.int32)
        is_mover = (XP.arange(N)[None, :] == turn_pos[:, None]).astype(XP.float32)
    else:
        cand = same_acting & alive
        first_mover = XP.argmax(cand.astype(XP.int32), axis=1)
        is_mover = (XP.arange(N)[None, :] == first_mover[:, None]).astype(XP.float32)

    has_rule = "rule_kind" in state
    rule_kind = XP.asarray(state["rule_kind"], dtype=XP.float32) \
        if has_rule else XP.zeros_like(hp)

    def rule_p(k):
        return XP.asarray(state[k], dtype=XP.float32) if k in state else XP.zeros_like(hp)

    if "token_actor_boss" in tables:
        boss = XP.asarray(tables["token_actor_boss"], dtype=XP.float32)
    elif has_rule:
        boss = (rule_kind > 0).astype(XP.float32)
    else:
        boss = XP.zeros_like(hp)
    if "monster_id" in state:
        monster_present = (XP.asarray(state["monster_id"]) > 0).astype(XP.float32)
    elif "token_actor_monster_present" in tables:
        monster_present = XP.asarray(
            tables["token_actor_monster_present"], dtype=XP.float32)
    else:
        monster_present = XP.zeros_like(hp)

    # Spell tables [B, N, S] (S from spell_ap, the mandatory column).
    spell_ap_t = XP.asarray(tables["spell_ap"], dtype=XP.float32)
    S = spell_ap_t.shape[2]
    spell_ids = XP.asarray(tables["spell_ids"]).astype(XP.int32) \
        if "spell_ids" in tables else XP.zeros((B, N, S), dtype=XP.int32)

    def sp(key):
        return _xget(tables, key, (B, N, S))

    spell_damage = sp("spell_damage")
    spell_heal = sp("spell_heal")
    ap_delta = sp("spell_ap_delta")
    steal = sp("spell_steal_damage")
    tb_heal = sp("spell_triggered_start_of_turn_heal")
    te_heal = sp("spell_triggered_end_of_turn_heal")

    if killgate_arrays_in is not None:
        kg_enemy, kg_sum, kg_cov = (
            XP.asarray(a, dtype=XP.float32) for a in killgate_arrays_in)
    elif "token_kg_enemy" in tables:
        kg_enemy = _xget(tables, "token_kg_enemy", (B, N, S))
        kg_sum = _xget(tables, "token_kg_summoner", (B, N, S))
        kg_cov = _xget(tables, "token_kg_cov", (B, N, S))
    elif "spell_kill_enemy" in tables:
        kg_enemy = sp("spell_kill_enemy")
        kg_sum = sp("spell_kill_summoner")
        kg_cov = (spell_ids > 0).astype(XP.float32)
    else:
        kg_enemy = XP.zeros((B, N, S), dtype=XP.float32)
        kg_sum = XP.zeros((B, N, S), dtype=XP.float32)
        kg_cov = XP.zeros((B, N, S), dtype=XP.float32)

    erosion_total = XP.asarray(state["erosion_total"], dtype=XP.float32) \
        if "erosion_total" in state else XP.zeros_like(hp)
    shield = XP.asarray(state["shield"], dtype=XP.float32) \
        if "shield" in state else XP.zeros_like(hp)
    dot_rounds = XP.asarray(state.get("dot_rounds", XP.zeros_like(hp)), dtype=XP.float32) \
        if "dot_rounds" in state else XP.zeros_like(hp)
    dot_eot = XP.asarray(state["dot_eot_rounds"], dtype=XP.float32) \
        if "dot_eot_rounds" in state else XP.zeros_like(hp)
    pool_hp = XP.asarray(state["pool_hp"], dtype=XP.float32) \
        if "pool_hp" in state else XP.zeros_like(hp)
    pool_dmg = XP.asarray(state["pool_dmg"], dtype=XP.float32) \
        if "pool_dmg" in state else XP.zeros_like(hp)
    safe_max = XP.maximum(max_hp, 1.0)
    zone_live = XP.float32(1.0) if "zone_kind_cell" in state else XP.float32(0.0)

    parts = [
        (XP.arange(N)[None, :] == 0).astype(XP.float32) * XP.ones((B, 1), dtype=XP.float32),
        same_acting.astype(XP.float32), alive.astype(XP.float32), hp_ratio,
        XP.log1p(max_hp) / XP.float32(np.log(10001.0)),
        ap_cur / XP.maximum(ap_max, 1.0), mp_cur / XP.maximum(mp_max, 1.0),
        ap_max / 12.0, mp_max / 12.0,
        dist_acting_min.astype(XP.float32), dist_foe_mean.astype(XP.float32),
        XP.clip(init / 100.0, 0, 1),
        XP.log1p(XP.maximum(init, 0)) / XP.float32(np.log(10001.0)),
        level / 100.0,
    ]
    for e in range(5):
        parts.append(res[:, :, e] / 100.0)
    parts += [
        XP.clip(power / 200.0, 0, 1), boss, monster_present, is_mover,
        XP.broadcast_to((XP.arange(N).astype(XP.float32) / 8.0), (B, N)),
        XP.any((ap_delta < 0) | (steal > 0), axis=2).astype(XP.float32),
        XP.any((spell_heal > 0) | (tb_heal > 0) | (te_heal > 0), axis=2).astype(XP.float32),
        XP.any((sp("spell_teleport_kind") > 0) | (sp("spell_swap") > 0)
               | (sp("spell_throw") > 0), axis=2).astype(XP.float32),
        XP.any(sp("spell_zone_kind") > 0, axis=2).astype(XP.float32),
        XP.any(sp("spell_summon_bodies") > 0, axis=2).astype(XP.float32),
        XP.any((sp("spell_kill") > 0) & (kg_enemy > 0), axis=2).astype(XP.float32),
        XP.any(sp("spell_invis_duration") > 0, axis=2).astype(XP.float32),
        erosion_total / safe_max, shield / safe_max,
        ((dot_rounds + dot_eot) > 0).astype(XP.float32),
        pool_hp / safe_max, pool_dmg / safe_max,
        (rule_kind > 0).astype(XP.float32),
        XP.clip(rule_p("rule_p1") / 100.0, 0, 1),
        rule_p("rule_p2") / 12.0, rule_p("rule_p3") / 12.0,
        XP.full_like(hp, zone_live),
        XP.all(kg_cov > 0, axis=2).astype(XP.float32) if S else XP.zeros_like(hp),
    ]
    actor = XP.stack(parts, axis=-1).astype(XP.float32)

    # ---- spell tokens (+ PASS) ----
    def lg(x):
        return XP.log1p(XP.maximum(x, 0.0)) / XP.float32(LOG301)

    if "spell_damage_elem" in tables:
        dmg_elem = XP.asarray(tables["spell_damage_elem"], dtype=XP.float32)
    else:
        dmg_elem = XP.zeros((B, N, S, 5), dtype=XP.float32)
    ap_safe = XP.maximum(spell_ap_t, 1.0)
    zone_shape_present = XP.float32(1.0) if _ZONE_SHAPE_TABLE in tables else XP.float32(0.0)
    eroded_present = XP.float32(1.0) if _ERODED_TABLE in tables else XP.float32(0.0)
    aura_present = XP.float32(1.0) if any(k in tables for k in _AURA_TABLES) else XP.float32(0.0)
    sp_parts = [
        spell_ap_t / 12.0, sp("spell_rmin") / 12.0, sp("spell_rmax") / 12.0,
        lg(spell_damage), lg(spell_heal), sp("spell_element") / 5.0, sp("spell_ally"),
        XP.log1p(spell_damage / ap_safe) / XP.float32(np.log(61.0)),
        XP.log1p(spell_heal / ap_safe) / XP.float32(np.log(61.0)),
        sp("spell_kill"), kg_enemy * (sp("spell_kill") > 0), kg_sum,
        sp("spell_push") / 12.0, ap_delta / 6.0, sp("spell_mp_delta") / 4.0,
        sp("spell_duration") / 5.0,
        XP.clip(sp("spell_summon_bodies") / 8.0, 0, 1),
        lg(sp("spell_summon_hp")), lg(sp("spell_summon_damage")),
    ]
    for e in range(5):
        sp_parts.append(lg(dmg_elem[:, :, :, e]) if dmg_elem.shape[-1] > e
                        else XP.zeros((B, N, S), dtype=XP.float32))
    sp_parts += [
        lg(steal), sp("spell_steal_element") / 5.0,
        lg(sp("spell_triggered_start_of_turn")), lg(sp("spell_triggered_end_of_turn")),
        lg(tb_heal), lg(te_heal),
        XP.clip(sp("spell_buff_power") / 100.0, 0, 1), sp("spell_buff_ap") / 6.0,
        sp("spell_buff_mp") / 4.0, lg(sp("spell_shield")),
        sp("spell_teleport_kind") / 6.0, sp("spell_swap"), sp("spell_throw"), sp("spell_carry"),
        sp("spell_zone_kind") / 3.0, XP.clip(sp("spell_zone_radius") / 6.0, 0, 1),
        lg(sp("spell_zone_damage")), sp("spell_zone_elem") / 5.0,
        sp("spell_zone_duration") / 5.0, sp("spell_zone_endturn"),
        XP.full((B, N, S), zone_shape_present, dtype=XP.float32),
        sp("spell_erosion_pct") / 100.0, sp("spell_erosion_duration") / 5.0,
        XP.full((B, N, S), eroded_present, dtype=XP.float32),
        XP.clip(XP.maximum(sp("spell_global_cooldown"), 0) / 10.0, 0, 1),
        XP.clip(XP.maximum(sp("spell_min_cast_interval"), 0) / 10.0, 0, 1),
        XP.clip(XP.maximum(sp("spell_initial_cooldown"), 0) / 10.0, 0, 1),
        sp("spell_test_los"), sp("spell_cast_in_line"),
        (sp("spell_state_add") != 0).astype(XP.float32),
        ((sp("spell_dispel_spell") != 0) | (sp("spell_dispel_all") != 0)).astype(XP.float32),
        (spell_ids > 0).astype(XP.float32),
        XP.zeros((B, N, S), dtype=XP.float32),
        kg_cov,
        XP.full((B, N, S), aura_present, dtype=XP.float32),
    ]
    spell = XP.stack(sp_parts, axis=-1).astype(XP.float32)
    pass_idx = [x[0] for x in SPELL_FEATURES].index("is_pass")
    valid_idx = [x[0] for x in SPELL_FEATURES].index("spell_valid")
    pass_vec = np.zeros(spell.shape[-1], np.float32)
    pass_vec[pass_idx] = 1.0
    pass_vec[valid_idx] = 1.0  # PASS is a real pointer choice (spike)
    pass_tok = XP.broadcast_to(
        XP.asarray(pass_vec, dtype=XP.float32), (B, N, 1, spell.shape[-1]))
    spell_all = XP.concatenate([spell, pass_tok], axis=2)

    # ---- summon pool tokens ----
    max_summons = _xget(tables, "token_max_summons", (B, N))
    cap_by_team = XP.stack([
        XP.sum(XP.where(team == t, max_hp, 0.0), axis=1) for t in (0, 1)], axis=1)
    owner_cap = XP.take_along_axis(
        cap_by_team, XP.clip(team, 0, 1), axis=1)
    safe_cap = XP.maximum(owner_cap, 1.0)
    summon = XP.stack([
        XP.broadcast_to(XP.arange(N).astype(XP.float32) / 8.0, (B, N)),
        alive.astype(XP.float32), same_acting.astype(XP.float32),
        pool_hp / safe_cap, pool_dmg / safe_cap,
        XP.any(sp("spell_summon_bodies") > 0, axis=2).astype(XP.float32),
        max_summons / 8.0, XP.ones_like(hp),
    ], axis=-1).astype(XP.float32)

    # ---- zone + global tokens ----
    zone, zone_mask = _zone_tokens_from_state(state, tables, cfg, B, acting)

    def mean_over(x, m):
        cnt = XP.maximum(XP.sum(m, axis=1).astype(XP.float32), 1.0)
        return XP.sum(XP.where(m, x, 0.0), axis=1) / cnt

    ours = alive & same_acting
    theirs = alive & ~same_acting
    if "token_is_boss_pack" in tables:
        is_boss_pack = XP.asarray(tables["token_is_boss_pack"], dtype=XP.float32).reshape(B)
    else:
        is_boss_pack = XP.any(boss > 0, axis=1).astype(XP.float32)
    glob = XP.stack([
        XP.sum(ours, axis=1).astype(XP.float32) / XP.float32(max(1, int(getattr(cfg, "allies", 1)))),
        XP.sum(theirs, axis=1).astype(XP.float32) / XP.float32(max(1, int(getattr(cfg, "enemies", max(1, N - 1))))),
        mean_over(hp_ratio, ours), mean_over(hp_ratio, theirs),
        mean_over(dist_acting_min, ours), mean_over(dist_foe_mean, theirs),
        mean_over(ap_cur / XP.maximum(ap_max, 1.0), ours),
        mean_over(ap_cur / XP.maximum(ap_max, 1.0), theirs),
        is_boss_pack, XP.full((B,), XP.float32(1.0) if has_rule else XP.float32(0.0), dtype=XP.float32),
    ], axis=-1).astype(XP.float32)

    if "token_class_ids" in tables:
        class_ids = XP.asarray(tables["token_class_ids"]).astype(XP.int32).reshape(B)
    else:
        class_ids = XP.zeros((B,), dtype=XP.int32)

    spell_flat = spell_all.reshape(B, N * (S + 1), spell_all.shape[-1])
    spell_mask = XP.concatenate(
        [(spell_ids > 0), XP.ones((B, N, 1), dtype=bool)], axis=2).reshape(B, -1)
    return {
        "global": glob, "actor": actor, "spell": spell_all,
        "spell_flat": spell_flat, "summon": summon, "zone": zone,
        "actor_mask": alive, "spell_mask": spell_mask, "zone_mask": zone_mask,
        "class_ids": class_ids, "spell_ids": spell_ids,
    }
