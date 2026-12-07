"""Replay-parity measurement on recorded live fights.

This does NOT prove simulator fidelity yet (that needs the fight engine).
It measures what our current captures can and cannot verify:

  * Recorder self-consistency: consecutive recorded states compared with
    sim.env_contract.compare_states (exact fields, HP with abs error).
  * Dice-range check: enemy HP drops between turns must be reachable by
    the player casts recorded that turn, using effect dice bounds from
    the extracted game graph (widest bound across spell levels).
  * Observability accounting: which canonical fields are simply absent
    from current captures (cast target/order, user-fight enemy cells...).
    Those missing fields are the instrumentation debt Phase 2 must pay.

Input: data/dataset_v2/fight_turns.jsonl (daemon boards + user capture).
Output: printed JSON + data/game_graph/parity_report.json.

Run: python3 tools/replay_parity.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.env_contract import compare_states  # noqa: E402

TURNS = ROOT / "data" / "dataset_v2" / "fight_turns.jsonl"
SPELLS = ROOT / "data" / "game_graph" / "spells.jsonl"


def spell_bounds() -> dict[int, tuple[int, int]]:
    """Widest [min, max] damage across all levels/effects per spell.

    dice_num/dice_side are roll min/max (battle_solver convention), and
    duplicate same-id effect rows are tiers: per element the strongest
    tier applies, so bounds sum the per-element maxima (crit rows included
    in the max pool, since a crit cast rolls from them)."""
    bounds = {}
    for line in SPELLS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sp = json.loads(line)
        per_elem_hi: dict = {}
        per_elem_lo: dict = {}
        seen = False
        for lv in sp.get("levels") or []:
            for eff in (lv.get("effects") or []) + (lv.get("critical_effects") or []):
                dn, ds = eff.get("dice_num") or 0, eff.get("dice_side") or 0
                if dn or ds:
                    seen = True
                    hi = ds or dn
                    eid = eff.get("effect_id")
                    per_elem_lo[eid] = max(per_elem_lo.get(eid, 0), dn)
                    per_elem_hi[eid] = max(per_elem_hi.get(eid, 0), hi)
        if seen:
            bounds[sp["spell_id"]] = (sum(per_elem_lo.values()), sum(per_elem_hi.values()))
    return bounds


def canonical(turn: dict, idx: int) -> dict:
    player = {"id": "player", "cell": turn.get("my_cell"), "hp": turn.get("my_hp"),
              "ap": turn.get("my_ap"), "mp": turn.get("my_mp"),
              "alive": (turn.get("my_hp") or 0) > 0}
    fighters = []
    for i, e in enumerate(turn.get("enemies") or []):
        fighters.append({"id": f"e{i}", "name": e.get("name"), "cell": e.get("cell"),
                         "hp": e.get("hp"), "ap": None, "mp": None,
                         "alive": (e.get("hp") or 0) > 0})
    return {"map_id": None, "round": turn.get("round"), "turn_actor": None,
            "player": player, "fighters": fighters}


def main() -> int:
    bounds = spell_bounds()
    rows = [json.loads(l) for l in TURNS.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_fight = defaultdict(list)
    for r in rows:
        by_fight[(r.get("source"), r.get("fight_id"))].append(r)

    agg = {"fights": len(by_fight), "transitions": 0, "exact_checked": 0,
           "exact_mismatches": 0, "missing_field_instances": 0,
           "dice_checks": 0, "dice_violations": 0, "unknown_spells": set()}
    mismatch_paths = Counter()
    missing_paths = Counter()
    per_fight = {}

    for key, turns in sorted(by_fight.items(), key=lambda kv: str(kv[0])):
        turns.sort(key=lambda t: (t.get("round") or 0))
        states = [canonical(t, i) for i, t in enumerate(turns)]
        f_stats = {"transitions": 0, "exact_checked": 0, "exact_mismatches": 0,
                   "missing": 0, "dice_checks": 0, "dice_violations": 0}
        for i in range(1, len(states)):
            prev, cur = states[i - 1], states[i]
            rep = compare_states(prev, cur)
            agg["transitions"] += 1
            f_stats["transitions"] += 1
            agg["exact_checked"] += rep["exact_checked"]
            f_stats["exact_checked"] += rep["exact_checked"]
            agg["exact_mismatches"] += len(rep["exact_mismatches"])
            f_stats["exact_mismatches"] += len(rep["exact_mismatches"])
            for m in rep["exact_mismatches"]:
                mismatch_paths[m["path"].rsplit(".", 1)[-1]] += 1
            agg["missing_field_instances"] += len(rep["missing_fields"])
            f_stats["missing"] += len(rep["missing_fields"])
            for p in rep["missing_fields"]:
                missing_paths[p.rsplit(".", 1)[-1]] += 1

            # Dice-range check: casts recorded on the later turn vs enemy HP drop.
            casts = turns[i].get("casts_delta") or {}
            prev_ehp = sum((f.get("hp") or 0) for f in prev["fighters"])
            cur_ehp = sum((f.get("hp") or 0) for f in cur["fighters"])
            drop = prev_ehp - cur_ehp
            if casts and drop > 0:
                max_deal = 0
                known = True
                for sid_s, cnt in casts.items():
                    sid = int(sid_s)
                    if sid in bounds:
                        max_deal += bounds[sid][1] * (cnt or 1)
                    else:
                        known = False
                        agg["unknown_spells"].add(sid)
                if known:
                    agg["dice_checks"] += 1
                    f_stats["dice_checks"] += 1
                    if drop > max_deal:
                        agg["dice_violations"] += 1
                        f_stats["dice_violations"] += 1
        per_fight[str(key)] = f_stats

    report = {
        "aggregate": {k: (sorted(v) if isinstance(v, set) else v) for k, v in agg.items()},
        "mismatch_by_field": dict(mismatch_paths.most_common()),
        "missing_by_field": dict(missing_paths.most_common()),
        "dice_check_note": "bounds are raw dice min/max tiers WITHOUT player stat scaling (element stat + power); violations measure unmodelled stat scaling, not recorder defects",
        "unobservable_in_current_captures": [
            "cast_target_cell_and_order (battle_log empty on deployed page)",
            "enemy ap/mp (not in fight_turns rows)",
            "player ap/mp on user_manual rows (None)",
            "enemy cell on user_manual rows (name/hp only)",
            "effects/state sets on fighters (not recorded in turns)",
        ],
        "per_fight": per_fight,
    }
    out = ROOT / "data" / "game_graph" / "parity_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("aggregate", "mismatch_by_field", "missing_by_field")}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
