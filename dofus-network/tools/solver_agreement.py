"""M3: solver plan agreement vs actual player casts on harvested fights.

For each player turn in the bridge-harvested fights, reconstruct the board
(fighters/spells from the pre-cast poll, terrain from data/maps), ask
BattleSolver for its top plan, and compare the plan's first cast
(spell+target) and full cast sequence against what the player actually did.

Output: data/game_graph/solver_agreement.json + printed summary.
Run: python3 tools/solver_agreement.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.battle_solver import BattleSolver, Board  # noqa: E402

LIVE = ROOT / "data/game_graph/live_fights"
MAPS = ROOT / "data/maps"


def terrain_cells(map_id):
    p = MAPS / f"{map_id}.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return [int(c.get("l") or 0) for c in d.get("cells") or []]


def main() -> int:
    solver = BattleSolver(beam_width=16)
    agg = Counter()
    per_fight = {}
    examples = []

    for path in sorted(LIVE.glob("fight_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        polls = rec.get("polls") or []
        if not polls:
            continue
        player_id = None
        for p in polls:
            for f in p.get("fighters") or []:
                if f.get("is_me"):
                    player_id = f.get("id")
        if player_id is None:
            continue
        cells = terrain_cells(rec.get("map_id"))
        casts = [r for r in rec.get("battle_log") or []
                 if r.get("type") == "GameActionFightSpellCastMessage"
                 and r.get("source") == player_id and r.get("spell") is not None]
        # group contiguous player casts into turns
        runs = []
        for c in casts:
            if runs and runs[-1][0] == c.get("source"):
                runs[-1][1].append(c)
            else:
                runs.append([c.get("source"), [c]])
        # re-group: contiguous by source==player is one run per turn here since
        # only player casts are in the list; split by poll gaps instead:
        runs = []
        for c in casts:
            if runs and abs(c.get("_first_poll", 0) - runs[-1][1][-1].get("_first_poll", 0)) <= 2 \
                    and runs[-1][0] == c.get("source"):
                runs[-1][1].append(c)
            else:
                runs.append([c.get("source"), [c]])

        fagg = Counter()
        for _src, run_casts in runs:
            first_poll_idx = run_casts[0].get("_first_poll", 0)
            snap = next((polls[i] for i in range(min(first_poll_idx - 1, len(polls) - 1), -1, -1)
                         if i >= 0 and polls[i].get("fighters")), None)
            if snap is None:
                snap = next((polls[i] for i in range(first_poll_idx, len(polls))
                             if polls[i].get("fighters")), None)
            if snap is None or cells is None:
                fagg["no_snapshot"] += 1
                continue
            snap_fighters = snap.get("fighters") or []
            me = next((f for f in snap_fighters if f.get("is_me")), {})
            payload = {
                "fight_id": rec.get("fight_id"), "map_id": rec.get("map_id"),
                "round": snap.get("round"), "in_fight": True, "in_preparation": False,
                "is_my_turn": True, "current_fighter_id": player_id,
                "my_id": player_id, "my_cell": me.get("cell"), "my_ap": me.get("ap"),
                "my_mp": me.get("mp"), "fighters": snap_fighters,
                "spells": rec.get("spells") or [], "my_stats": {},
                "cells": cells, "spell_cast_counts": {}, "battle_log": [],
            }
            try:
                board = Board.from_fight_state(payload)
                plans = solver.plan_candidates(board, 5)
            except Exception as exc:  # noqa: BLE001
                fagg[f"error:{type(exc).__name__}"] += 1
                continue
            plan_casts = []
            if plans:
                for a in plans[0].actions:
                    if getattr(a, "kind", None) == "cast":
                        plan_casts.append((int(a.spell_id), a.target_id))
            actual = [(int(c["spell"]), c.get("target")) for c in run_casts]
            fagg["turns"] += 1
            if not plan_casts:
                fagg["solver_pass"] += 1
                if len(examples) < 8:
                    examples.append(f"{path.name} round~{snap.get('round')}: solver PASS vs actual {actual}")
                continue
            p_spell, p_tgt = plan_casts[0]
            a_spell, a_tgt = actual[0]
            spell_ok = p_spell == a_spell
            target_ok = p_tgt == a_tgt
            if spell_ok and target_ok:
                fagg["exact_first"] += 1
            elif spell_ok:
                fagg["spell_only"] += 1
            elif target_ok:
                fagg["target_only"] += 1
            else:
                fagg["neither"] += 1
                if len(examples) < 8:
                    examples.append(
                        f"{path.name} round~{snap.get('round')}: solver first=({p_spell},{p_tgt}) "
                        f"actual first=({a_spell},{a_tgt}) solver_seq={plan_casts[:3]} actual_seq={actual[:3]}")
            if plan_casts == actual:
                fagg["exact_sequence"] += 1
        per_fight[path.name] = dict(fagg)
        agg.update(fagg)
        print(path.name, dict(fagg), flush=True)

    turns = agg.get("turns", 0)
    report = {
        "aggregate": dict(agg),
        "rates": {k: (round(100 * agg.get(k, 0) / turns, 1) if turns else None)
                  for k in ("exact_first", "spell_only", "target_only", "neither", "solver_pass", "exact_sequence")},
        "per_fight": per_fight,
        "examples": examples,
        "caveats": [
            "boards reconstructed from 1s polls + map terrain; my_stats absent (AP from fighter rows)",
            "solver top-1 plan from plan_candidates vs actual first cast of the turn",
            "player turns segmented by contiguous casts with poll-gap splitting (heuristic)",
        ],
    }
    out = ROOT / "data/game_graph/solver_agreement.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["rates"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
