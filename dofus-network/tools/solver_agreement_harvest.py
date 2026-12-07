"""M3 v2: solver agreement on full-payload harvests (live_fights2/).

For each player turn (poll where is_my_turn flips true), build the board
directly from that poll's full fight.state payload and compare
BattleSolver's top-plan first cast against the first actual player cast
recorded in the bridge ring during that turn.

Run: python3 tools/solver_agreement_harvest.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.battle_solver import BattleSolver, Board  # noqa: E402

LIVE = ROOT / "data/game_graph/live_fights2"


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
            if p.get("my_id") is not None:
                player_id = p["my_id"]
                break
            for f in p.get("fighters") or []:
                if f.get("is_me"):
                    player_id = f.get("id")
        casts = [r for r in rec.get("battle_log") or []
                 if r.get("type") == "GameActionFightSpellCastMessage"
                 and r.get("spell") is not None and r.get("source") == player_id]

        # turn start poll indices: is_my_turn transitions False->True
        starts = []
        prev_turn = False
        for i, p in enumerate(polls):
            cur = bool(p.get("is_my_turn"))
            if cur and not prev_turn:
                starts.append(i)
            prev_turn = cur

        fagg = Counter()
        for ti, s in enumerate(starts):
            e = starts[ti + 1] if ti + 1 < len(starts) else len(polls)
            # _first_poll==0 rows predate the first poll (ring already full);
            # assign them to the first turn window.
            def _eff(c):
                fp = c.get("_first_poll", 0)
                return fp if fp > 0 else starts[0]
            actual = [c for c in casts if s <= _eff(c) < e]
            # Pre-turn snapshot (last poll before the turn flipped): full AP
            # budgets restored from my_stats, since that poll shows the
            # previous turn's leftover AP.
            src_poll = polls[s - 1] if s > 0 and polls[s - 1].get("fighters") else polls[s]
            payload = dict(src_poll)
            _stats = payload.get("my_stats") or {}
            _bap = _stats.get("action_points") or payload.get("my_ap")
            _bmp = _stats.get("movement_points") or payload.get("my_mp")
            payload["is_my_turn"] = True
            if _bap is not None:
                payload["my_ap"] = _bap
            if _bmp is not None:
                payload["my_mp"] = _bmp
            payload["fighters"] = [
                ({**f, "ap": _bap, "mp": _bmp} if f.get("is_me") else f)
                for f in (payload.get("fighters") or [])]
            if not payload.get("fighters"):
                fagg["no_snapshot"] += 1
                continue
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
            fagg["turns"] += 1
            if not actual:
                fagg["actual_pass_agree" if not plan_casts else "actual_pass_solver_cast"] += 1
                continue
            if not plan_casts:
                fagg["solver_pass"] += 1
                if len(examples) < 8:
                    examples.append(f"{path.name} turn@{s} round={payload.get('round')}: solver PASS vs actual "
                                    f"spell={actual[0].get('spell')} tgt={actual[0].get('target')}")
                continue
            p_spell, p_tgt = plan_casts[0]
            a_spell, a_tgt = int(actual[0]["spell"]), actual[0].get("target")
            if p_spell == a_spell and p_tgt == a_tgt:
                fagg["exact_first"] += 1
            elif p_spell == a_spell:
                fagg["spell_only"] += 1
            elif p_tgt == a_tgt:
                fagg["target_only"] += 1
            else:
                fagg["neither"] += 1
                if len(examples) < 8:
                    examples.append(f"{path.name} turn@{s} round={payload.get('round')}: solver=({p_spell},{p_tgt}) "
                                    f"actual=({a_spell},{a_tgt}) solver_seq={plan_casts[:3]} "
                                    f"actual_seq={[(int(c['spell']), c.get('target')) for c in actual[:3]]}")
            if plan_casts == [(int(c["spell"]), c.get("target")) for c in actual]:
                fagg["exact_sequence"] += 1
        per_fight[path.name] = dict(fagg)
        agg.update(fagg)
        print(path.name, dict(fagg), flush=True)

    turns = agg.get("turns", 0)
    report = {
        "aggregate": dict(agg),
        "rates": {k: (round(100 * agg.get(k, 0) / turns, 1) if turns else None)
                  for k in ("exact_first", "spell_only", "target_only", "neither",
                            "solver_pass", "exact_sequence", "actual_pass_agree")},
        "per_fight": per_fight,
        "examples": examples,
        "caveats": [
            "boards are full fight.state payloads at turn-start poll (pre-cast state approx by <=1s)",
            "solver top-1 plan vs actual first cast of the turn",
            "fights driven by FarmBot local planner (not user manual play)",
        ],
    }
    out = ROOT / "data/game_graph/solver_agreement_harvest.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["rates"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
