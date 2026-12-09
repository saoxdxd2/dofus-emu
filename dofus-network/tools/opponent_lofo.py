"""Leave-one-fight-out validation of the empirical opponent model.

For each harvested fight: build kits from the OTHER fights' observed casts
(hierarchically smoothed, opponent_empirical.build_probs), predict every
enemy cast in the held fight (deterministic mode), and compare paired
against heuristic_actions on identical states.

Gate (spec section 2.2): damaging-subset spell match >= 35% out-of-sample
(heuristic measured 27.8% in-sample-ish baseline from opponent_agreement).

Run: PYTHONPATH=/tmp/opencode/pylibs DOFUS_FIGHT_BACKEND=numpy python3 tools/opponent_lofo.py
"""
from __future__ import annotations

import inspect
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.env import Config, initial_state  # noqa: E402
from combat.encounter.heuristic import heuristic_actions  # noqa: E402
from combat.encounter.live_adapter import FightAdapter, manhattan  # noqa: E402
from combat.encounter.opponent_empirical import build_probs, empirical_actions  # noqa: E402

LIVE = ROOT / "data/game_graph/live_fights"
GG = ROOT / "data/game_graph"


def fight_casts(rec: dict):
    """(casts with snap polls, id2name, player_id) from one harvest file."""
    polls = rec.get("polls") or []
    id2name, player_id = {}, None
    for p in polls:
        for f in p.get("fighters") or []:
            if f.get("id") is not None and f.get("name"):
                id2name[f["id"]] = f["name"]
                if f.get("is_me"):
                    player_id = f["id"]
    casts = [r for r in rec.get("battle_log") or []
             if r.get("type") == "GameActionFightSpellCastMessage"
             and r.get("spell") is not None and r.get("source") != player_id]
    return casts, id2name, player_id


def _as_resolver(resolve):
    """Normalise `resolve` to a `(name, hp=0) -> Optional[int]` callable.

    Accepts a FightAdapter (uses its `resolve_actor`), a
    `resolve(name, hp)` callable, or a `resolve(name)` callable.
    """
    resolve_actor = getattr(resolve, "resolve_actor", None)
    if callable(resolve_actor):
        return lambda name, hp=0: resolve_actor(name, hp)
    if not callable(resolve):
        raise TypeError("resolve must be callable or expose resolve_actor")
    try:
        params = list(inspect.signature(resolve).parameters.values())
    except (TypeError, ValueError):
        return lambda name, hp=0: resolve(name, hp)
    positional = (inspect.Parameter.POSITIONAL_ONLY,
                  inspect.Parameter.POSITIONAL_OR_KEYWORD)
    arity = sum(p.kind in positional for p in params)
    if arity >= 2 or any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return lambda name, hp=0: resolve(name, hp)
    return lambda name, hp=0: resolve(name)


def observed_counts(records, resolve):
    """Per-monster observed spell counts: `{monster_id: Counter[spell_id]}`.

    `resolve` is a FightAdapter or a resolver callable (see `_as_resolver`);
    routing through `FightAdapter.resolve_actor` (not the English-only
    `name_to_id` map) is what makes French capture names count. The hp
    passed to the resolver is the fighter's hp at its first poll appearance
    (starting/max hp -- later polls carry damaged hp, which would mis-pick
    the grade for ambiguous names) or 0 when no poll fighter matches, so
    multi-candidate names with no hp resolve deterministically (with
    `resolve_actor`, hp=0 picks the candidate whose closest grade
    life_points is nearest 0 -- e.g. Bouftou -> 36, the lowest id).
    Unresolved names (`resolve` -> None) are skipped, as before.
    """
    resolve_name = _as_resolver(resolve)
    obs: dict[int, Counter] = defaultdict(Counter)
    cache = {}
    for rec in records:
        casts, id2name, _pid = fight_casts(rec)
        id2hp = {}
        for p in rec.get("polls") or []:
            for f in p.get("fighters") or []:
                fid = f.get("id")
                if fid is not None and fid not in id2hp and f.get("hp") is not None:
                    id2hp[fid] = f["hp"] or 0
        for c in casts:
            src = c.get("source")
            key = (id2name.get(src) or "", id2hp.get(src) or 0)
            if key not in cache:
                cache[key] = resolve_name(key[0], key[1])
            mid = cache[key]
            if mid is not None:
                obs[mid][int(c["spell"])] += 1
    return obs


def monster_id_row(adapter, slot_actors, n_actors):
    """`(1, n_actors)` monster_id table: player slot 0, enemies via resolve_actor."""
    mids = np.zeros((1, n_actors), dtype=np.int32)
    for si, f in enumerate(slot_actors):
        if si == 0 or f.get("is_me"):
            mids[0, si] = 0
        else:
            mids[0, si] = adapter.resolve_actor(f.get("name"), f.get("hp") or 0) or 0
    return mids


def probs_to_matrix(probs: dict) -> np.ndarray:
    max_mid = max((int(k) for k in probs), default=0)
    max_sid = max((int(s) for d in probs.values() for s in d
                   if 0 <= int(s) <= 10_000_000), default=0)
    mat = np.zeros((max_mid + 1, max_sid + 1), dtype=np.float32)
    for mid_s, dist in probs.items():
        for sid_s, p in dist.items():
            sid = int(sid_s)
            if 0 <= sid <= 10_000_000:
                mat[int(mid_s), sid] = float(p)
    return mat


def main() -> int:
    cfg = Config()
    adapter = FightAdapter(cfg)
    files = sorted(LIVE.glob("fight_*.json"))
    records = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in files}

    static_by_id, race_by_id = {}, {}
    for l in (GG / "monsters.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            static_by_id[r["monster_id"]] = [s for s in (r.get("spell_ids") or [])
                                             if 0 <= int(s) <= 10_000_000]
            race_by_id[r["monster_id"]] = r.get("race")

    agg_e, agg_h, agg_dmg_e, agg_dmg_h = Counter(), Counter(), Counter(), Counter()

    for held_name, rec in records.items():
        train_records = [r for n, r in records.items() if n != held_name]
        obs = observed_counts(train_records,
                              lambda name, hp=0: adapter.resolve_actor(name, hp))
        probs = build_probs(obs, static_by_id, race_by_id)
        kits_mat = probs_to_matrix(probs)
        polls = rec.get("polls") or []
        casts, id2name, player_id = fight_casts(rec)
        if not casts or not polls:
            continue
        # group casts into contiguous same-actor runs
        runs = []
        for c in casts:
            if runs and runs[-1][0] == c.get("source"):
                runs[-1][1].append(c)
            else:
                runs.append([c.get("source"), [c]])
        for src_id, run_casts in runs:
            first_poll_idx = run_casts[0].get("_first_poll", 0)
            snap = next((polls[i] for i in range(min(first_poll_idx - 1, len(polls) - 1), -1, -1)
                         if i >= 0 and polls[i].get("fighters")), None)
            if snap is None:
                snap = next((polls[i] for i in range(first_poll_idx, len(polls))
                             if polls[i].get("fighters")), None)
            if snap is None or not snap.get("fighters"):
                continue
            snap_fighters = snap["fighters"]
            spec, tables, slot_spells, _g = adapter.build(snap_fighters, rec.get("spells") or [], pins={})
            slot_actors = [next(f for f in snap_fighters if f.get("is_me"))] + \
                          [f for f in snap_fighters if not f.get("is_me")]
            tables = dict(tables)
            tables["monster_id"] = monster_id_row(adapter, slot_actors, cfg.n_actors)
            # per-actor dist sync
            dists = []
            for f in slot_actors:
                opps = [o for o in snap_fighters if bool(o.get("is_me")) != bool(f.get("is_me"))
                        and o.get("cell") is not None]
                dists.append(min((manhattan(f["cell"], o["cell"]) for o in opps), default=0)
                             if f.get("cell") is not None else 0)
            dists += [0] * (cfg.n_actors - len(dists))
            spec = {**spec, "dist": np.asarray([dists], dtype=np.float32)}
            actor_slot = next((i for i, f in enumerate(slot_actors) if f.get("id") == src_id), None)
            if actor_slot is None:
                continue
            ap_left = float(spec["ap_max"][0, actor_slot])
            for cast in run_casts:
                spec_i = dict(spec)
                spec_i["first_team"] = np.array([1], dtype=np.int32)
                ap_arr = np.array(spec["ap_max"], copy=True)
                ap_arr[0, actor_slot] = ap_left
                spec_i["ap_max"] = ap_arr
                state0 = initial_state(spec_i, tables, cfg)
                slot_list = slot_spells.get(actor_slot, [])
                actual_spell = cast.get("spell")
                actual_target = cast.get("target")
                if actual_spell in slot_list:
                    ap_left -= float(tables["spell_ap"][0, actor_slot, slot_list.index(actual_spell)])
                if actual_spell not in slot_list:
                    agg_e["actual_unbound"] += 1
                    agg_h["actual_unbound"] += 1
                    continue
                is_dmg = float(tables["spell_damage"][0, actor_slot,
                                                      slot_list.index(actual_spell)]) > 0
                slot_actor_ids = [f.get("id") for f in slot_actors]
                for label, agg, dmg_agg in (("emp", agg_e, agg_dmg_e), ("heur", agg_h, agg_dmg_h)):
                    if label == "emp":
                        pred = empirical_actions(state0, tables, cfg, None, kits_mat, deterministic=True)
                    else:
                        pred = heuristic_actions(state0, tables, cfg)
                    p_slot = int(np.asarray(pred["spell"])[0, actor_slot])
                    p_spell = slot_list[p_slot] if p_slot < len(slot_list) else None
                    p_tgt_slot = int(np.asarray(pred["target"])[0, actor_slot])
                    p_tgt = slot_actor_ids[p_tgt_slot] if p_tgt_slot < len(slot_actor_ids) else None
                    agg["total"] += 1
                    if is_dmg:
                        dmg_agg["total"] += 1
                    if p_spell == actual_spell:
                        agg["spell_ok"] += 1
                        if is_dmg:
                            dmg_agg["spell_ok"] += 1
                    if actual_target is not None and p_tgt == actual_target:
                        agg["target_ok"] += 1
                        if is_dmg:
                            dmg_agg["target_ok"] += 1
                    if p_spell == actual_spell and actual_target is not None and p_tgt == actual_target:
                        agg["exact"] += 1
                        if is_dmg:
                            dmg_agg["exact"] += 1

    def rates(c):
        t = c.get("total", 0)
        if not t:
            return {"n": 0}
        return {"n": t, "exact%": round(100 * c.get("exact", 0) / t, 1),
                "spell%": round(100 * c.get("spell_ok", 0) / t, 1),
                "target%": round(100 * c.get("target_ok", 0) / t, 1)}

    report = {
        "empirical": {**rates(agg_e), "counts": dict(agg_e)},
        "heuristic": {**rates(agg_h), "counts": dict(agg_h)},
        "empirical_damaging": rates(agg_dmg_e),
        "heuristic_damaging": rates(agg_dmg_h),
        "gate_damaging_spell_ge_35pct": bool(
            agg_dmg_e.get("total") and
            100 * agg_dmg_e.get("spell_ok", 0) / agg_dmg_e["total"] >= 35.0),
        "caveats": [
            "kits built per fold from other fights only (LOFO); static lists + family smoothing included",
            "snapshot timing approximate (1s polls); AP decremented by actual cast costs within turns",
            "empirical predictor is distribution mode (deterministic), matching heuristic argmax-style comparison",
        ],
    }
    out = GG / "opponent_lofo.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
