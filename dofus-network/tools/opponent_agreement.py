"""M1: opponent-model agreement measurement.

For every enemy cast in the bridge-harvested fights, predict the cast with
combat.encounter.heuristic.heuristic_actions from the env state reconstructed
from the snapshot just before the cast, and compare spell+target against
what the mob actually cast. Agreement rates quantify how wrong our training
opponent (heuristic_actions) is vs real server mob AI.

State reconstruction uses combat.encounter.live_adapter (learned enemy kits,
per-actor dist sync). Within a multi-cast turn, AP is decremented by actual
cast costs before re-predicting, mirroring turn progression.

Output: data/game_graph/opponent_agreement.json + printed summary.
Run: PYTHONPATH=/tmp/opencode/pylibs DOFUS_FIGHT_BACKEND=numpy python3 tools/opponent_agreement.py
"""
from __future__ import annotations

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

LIVE = ROOT / "data/game_graph/live_fights"


def main() -> int:
    cfg = Config()
    adapter = FightAdapter(cfg)
    agg = Counter()
    dmg_agg = Counter()
    by_monster: dict[str, Counter] = defaultdict(Counter)
    confusions = Counter()
    examples = []

    for path in sorted(LIVE.glob("fight_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        polls = rec.get("polls") or []
        if not polls:
            continue
        id2name = {}
        player_id = None
        for p in polls:
            for f in p.get("fighters") or []:
                if f.get("id") is not None:
                    id2name[f["id"]] = f.get("name")
                    if f.get("is_me"):
                        player_id = f["id"]
        casts = [r for r in rec.get("battle_log") or []
                 if r.get("type") == "GameActionFightSpellCastMessage"
                 and r.get("spell") is not None and r.get("source") != player_id]
        # group into contiguous same-actor runs (one actor's turn)
        runs: List = []
        for c in casts:
            if runs and runs[-1][0] == c.get("source"):
                runs[-1][1].append(c)
            else:
                runs.append([c.get("source"), [c]])

        for src_id, run_casts in runs:
            first_poll_idx = run_casts[0].get("_first_poll", 0)
            # Pre-cast snapshot preferred (post-cast polls show spent AP and
            # moved positions); fall back to nearest forward poll only when
            # no earlier fighter-bearing poll exists (fight opening casts).
            snap = next((polls[i] for i in range(min(first_poll_idx - 1, len(polls) - 1), -1, -1)
                         if i >= 0 and polls[i].get("fighters")), None)
            if snap is None:
                snap = next((polls[i] for i in range(first_poll_idx, len(polls))
                             if polls[i].get("fighters")), polls[0] if polls else {})
            snap_fighters = snap.get("fighters") or []
            if not snap_fighters:
                agg["no_snapshot"] += len(run_casts)
                continue
            spec, tables, slot_spells, _g = adapter.build(snap_fighters, rec.get("spells") or [], pins={})
            # per-actor dist sync from snapshot cells
            by_id = {f.get("id"): f for f in snap_fighters}
            slot_actors = [next(f for f in snap_fighters if f.get("is_me"))] + \
                          [f for f in snap_fighters if not f.get("is_me")]
            if slot_actors and slot_actors[0].get("cell") is not None:
                dists = []
                for f in slot_actors:
                    opps = [o for o in snap_fighters
                            if bool(o.get("is_me")) != bool(f.get("is_me")) and o.get("cell") is not None]
                    dists.append(min((manhattan(f["cell"], o["cell"]) for o in opps), default=0))
                dists += [0] * (cfg.n_actors - len(dists))
                spec = {**spec, "dist": np.asarray([dists], dtype=np.float32)}
            actor_slot = next((i for i, f in enumerate(slot_actors) if f.get("id") == src_id), None)
            if actor_slot is None:
                agg["actor_not_in_snapshot"] += len(run_casts)
                continue
            monster_name = id2name.get(src_id, f"id{src_id}")
            ap_left = float(spec["ap_max"][0, actor_slot])
            for cast in run_casts:
                # decrement AP by prior actual casts this turn
                spec_i = dict(spec)
                # heuristic_actions prices the ACTING team: force enemy turn
                spec_i["first_team"] = np.array([1], dtype=np.int32)
                ap_arr = np.array(spec["ap_max"], copy=True)
                ap_arr[0, actor_slot] = ap_left
                spec_i["ap_max"] = ap_arr
                try:
                    state0 = initial_state(spec_i, tables, cfg)
                    pred = heuristic_actions(state0, tables, cfg)
                except Exception as exc:  # noqa: BLE001
                    agg["predict_error"] += 1
                    monster_agg = by_monster[monster_name]
                    monster_agg["predict_error"] += 1
                    if len(examples) < 5:
                        examples.append(f"predict_error {type(exc).__name__}: {exc}")
                    continue
                pred_spell_slot = int(np.asarray(pred["spell"])[0, actor_slot])
                pred_target_slot = int(np.asarray(pred["target"])[0, actor_slot])
                slot_list = slot_spells.get(actor_slot, [])
                pred_spell = slot_list[pred_spell_slot] if pred_spell_slot < len(slot_list) else None
                slot_actor_ids = [f.get("id") for f in slot_actors]
                pred_target = slot_actor_ids[pred_target_slot] if pred_target_slot < len(slot_actor_ids) else None
                actual_spell = cast.get("spell")
                actual_target = cast.get("target")
                # AP bookkeeping for next cast in this turn
                if actual_spell in slot_list:
                    ap_left -= float(tables["spell_ap"][0, actor_slot, slot_list.index(actual_spell)])
                else:
                    lvls = [lv for lv in adapter.levels.values() if lv["spell_id"] == actual_spell]
                    ap_left -= float(lvls[0].get("ap_cost") or 0) if lvls else 0.0

                m = by_monster[monster_name]
                if actual_spell not in slot_list:
                    agg["actual_spell_unbound"] += 1
                    m["actual_spell_unbound"] += 1
                    continue
                agg["total"] += 1
                m["total"] += 1
                spell_ok = pred_spell == actual_spell
                if actual_target is None:
                    agg["target_unknown"] += 1
                    m["target_unknown"] += 1
                    continue
                target_ok = pred_target == actual_target
                if spell_ok and target_ok:
                    cat = "exact"
                elif spell_ok:
                    cat = "spell_only"
                elif target_ok:
                    cat = "target_only"
                else:
                    cat = "neither"
                    confusions[(actual_spell, pred_spell)] += 1
                agg[cat] += 1
                m[cat] += 1
                _dmg = float(tables["spell_damage"][0, actor_slot,
                                                    slot_list.index(actual_spell)]) \
                    if actual_spell in slot_list else 0.0
                if _dmg > 0:
                    dmg_agg["total"] += 1
                    dmg_agg[cat] += 1
                if cat == "neither" and len(examples) < 8:
                    examples.append(
                        f"{monster_name} actual spell={actual_spell} tgt={actual_target} "
                        f"pred spell={pred_spell} tgt={pred_target} round≈{snap.get('round')}")

    def rates(c: Counter):
        t = c.get("total", 0)
        if not t:
            return {}
        return {"n": t,
                "exact%": round(100 * c.get("exact", 0) / t, 1),
                "spell_match%": round(100 * (c.get("exact", 0) + c.get("spell_only", 0)) / t, 1),
                "target_match%": round(100 * (c.get("exact", 0) + c.get("target_only", 0)) / t, 1)}

    report = {
        "aggregate": {**rates(agg), "counts": dict(agg)},
        "damaging_subset": rates(dmg_agg),
        "by_monster": {k: {**rates(v), "counts": dict(v)} for k, v in sorted(by_monster.items())},
        "top_confusions_actual_to_pred": [
            {"actual": a, "predicted": p, "n": n} for (a, p), n in confusions.most_common(10)],
        "examples": examples,
        "caveats": [
            "state snapshots are 1s polls: casts between polls see approximate state",
            "heuristic prediction uses expected-value tables (learned kits, adapter defaults)",
            "within-turn AP decremented by actual cast costs; positions frozen at snapshot",
        ],
    }
    out = ROOT / "data/game_graph/opponent_agreement.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2))
    for name, r in report["by_monster"].items():
        print(f"  {name}: {r}")
    print("top confusions:", confusions.most_common(5))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
