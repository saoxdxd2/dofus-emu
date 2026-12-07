"""Multi-fight sim-step parity batch over bridge-harvested fights.

For each data/game_graph/live_fights/fight_*.json (bridge fight.state polls
+ full battle_log ring union), builds a synthetic recorder-style segment
and replays it through combat.encounter.live_adapter.replay_segment.
Aggregates HP transition error, separating clean steps (no unmapped casts
so far) from contaminated ones.

Run: python3 tools/sim_parity_batch.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.env import Config  # noqa: E402
from combat.encounter.live_adapter import FightAdapter, replay_segment  # noqa: E402

LIVE = ROOT / "data" / "game_graph" / "live_fights"


def to_segment(rec: dict) -> list:
    polls = rec.get("polls") or []
    if not polls:
        return []
    by_poll: dict[int, list] = {}
    for row in rec.get("battle_log") or []:
        by_poll.setdefault(row.get("_first_poll", 0), []).append(
            {k: v for k, v in row.items() if not k.startswith("_")})
    first_fighters = next((p.get("fighters") for p in polls if p.get("fighters")), [])
    seg = [{"event": "fight_start", "fight_id": rec.get("fight_id"),
            "map_id": rec.get("map_id"), "fighters": first_fighters,
            "spells": rec.get("spells") or [], "new_log": by_poll.get(0, [])}]
    for i, p in enumerate(polls):
        seg.append({"event": "fight_tick", "round": p.get("round"),
                    "fighters": p.get("fighters") or [], "my_cell": p.get("my_cell"),
                    "new_log": by_poll.get(i, []) if i > 0 else []})
    return seg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequential", action="store_true")
    parsed = ap.parse_args()
    files = sorted(LIVE.glob("fight_*.json"))
    adapter = FightAdapter(Config(sequential_casts=parsed.sequential))
    per_fight = []
    clean_errs, all_errs = [], []
    alive_agree = alive_total = 0
    for path in files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        seg = to_segment(rec)
        if not seg:
            continue
        try:
            rep = replay_segment(seg, adapter)
        except Exception as exc:  # noqa: BLE001
            per_fight.append({"file": path.name, "error": str(exc)[:300]})
            continue
        clean = contaminated = 0
        for s in rep["steps"]:
            contaminated_step = bool(s.get("unmapped_so_far"))
            for comp in s["hp_compare"].values():
                if comp["abs_err"] is None:
                    continue
                all_errs.append(comp["abs_err"])
                if contaminated_step:
                    contaminated += 1
                else:
                    clean_errs.append(comp["abs_err"])
                    clean += 1
                if comp["recorded_hp"] is not None:
                    alive_total += 1
                    if (comp["env_hp"] > 0) == (comp["recorded_hp"] > 0):
                        alive_agree += 1
        per_fight.append({
            "file": path.name, "fight_id": rep.get("fight_id"), "map_id": rep.get("map_id"),
            "casts_recorded": rep["casts_recorded"], "steps_replayed": rep["steps_replayed"],
            "unmapped": rep["unmapped"],
            "hp_err_mean": rep["hp_abs_err_mean"], "hp_err_max": rep["hp_abs_err_max"],
            "clean_comparisons": clean, "contaminated_comparisons": contaminated,
        })
        print(f"{path.name}: casts={rep['casts_recorded']} steps={rep['steps_replayed']} "
              f"unmapped={rep['unmapped']} hp_err_mean={rep['hp_abs_err_mean']}", flush=True)

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    report = {
        "fights": len(per_fight),
        "clean_hp_abs_err_mean": mean(clean_errs),
        "clean_hp_abs_err_max": max(clean_errs) if clean_errs else None,
        "clean_comparisons": len(clean_errs),
        "all_hp_abs_err_mean": mean(all_errs),
        "alive_agreement": (round(alive_agree / alive_total, 3) if alive_total else None),
        "alive_total": alive_total,
        "per_fight": per_fight,
        "caveats": [
            "env damage is deterministic expected value (no dice): HP error includes live dice/crit variance",
            "steps after any unmapped cast are contaminated (recorded snapshots include damage env never applied)",
            "player resists/power are documented defaults, not recorded values",
        ],
    }
    out = ROOT / "data" / "game_graph" / "sim_parity_batch.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("fights", "clean_hp_abs_err_mean", "clean_hp_abs_err_max",
                       "clean_comparisons", "all_hp_abs_err_mean", "alive_agreement", "alive_total")}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
