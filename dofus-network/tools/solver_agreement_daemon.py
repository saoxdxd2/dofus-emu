"""M3 (daemon boards): solver plan agreement vs actual next cast.

Uses full fight.state payloads from the brain daemon's fight_boards.jsonl
(my_stats/cells/spells intact). For each board where it is the player's
turn and the NEXT board reveals a new player cast, compare BattleSolver's
top plan first cast against the actual cast.

Run: python3 tools/solver_agreement_daemon.py [--max-boards 150]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.battle_solver import BattleSolver, Board  # noqa: E402

BOARDS = Path.home() / ".local/share/DofusFarm/trajectories/fight_boards.jsonl"


def sig(row):
    return '|'.join(str(row.get(k)) for k in
                    ('type', 'at_action', 'source', 'target', 'spell', 'loss', 'value', 'delta'))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-boards", type=int, default=150)
    args = ap.parse_args()

    by_fight = defaultdict(list)
    with BOARDS.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") != "fight_board":
                continue
            b = r.get("board") or {}
            if b.get("fight_id") is not None:
                by_fight[b["fight_id"]].append(b)

    candidates = []  # (fight_id, board, actual_first_cast or None for pass)
    for fid, boards in by_fight.items():
        seen_sigs = set()
        for i, b in enumerate(boards):
            cur_sigs = {sig(x) for x in (b.get("battle_log") or [])}
            new_rows = [x for x in (b.get("battle_log") or []) if sig(x) not in seen_sigs]
            seen_sigs = cur_sigs
            if i == 0:
                continue
            prev = boards[i - 1]
            if not prev.get("is_my_turn"):
                continue
            my_id = prev.get("my_id")
            new_casts = [x for x in new_rows
                         if x.get("type") == "GameActionFightSpellCastMessage"
                         and x.get("source") == my_id and x.get("spell") is not None]
            if new_casts:
                candidates.append((fid, prev, new_casts[0]))
                continue
            # Daemon boards carry no battle_log: fall back to spell_cast_counts diffs.
            pc = {str(k): v for k, v in (prev.get("spell_cast_counts") or {}).items()}
            cc = {str(k): v for k, v in (b.get("spell_cast_counts") or {}).items()}
            inc = [int(sid) for sid, c in cc.items() if c > pc.get(sid, 0)]
            if len(inc) == 1:
                candidates.append((fid, prev, {"spell": inc[0], "target": None, "_via": "counts"}))
            elif len(inc) > 1:
                candidates.append((fid, prev, {"spell": None, "target": None,
                                                "_via": "counts_multi", "_inc": inc}))
            else:
                candidates.append((fid, prev, None))
    print(f"candidate turn boards: {len(candidates)} across {len(by_fight)} fights")

    if args.max_boards and len(candidates) > args.max_boards:
        step = len(candidates) / args.max_boards
        candidates = [candidates[int(i * step)] for i in range(args.max_boards)]

    solver = BattleSolver(beam_width=16)
    agg = Counter()
    examples = []
    for fid, board_payload, actual in candidates:
        try:
            board = Board.from_fight_state(board_payload)
            plans = solver.plan_candidates(board, 5)
        except Exception as exc:  # noqa: BLE001
            agg[f"error:{type(exc).__name__}"] += 1
            continue
        plan_casts = []
        if plans:
            for a in plans[0].actions:
                if getattr(a, "kind", None) == "cast":
                    plan_casts.append((int(a.spell_id), a.target_id))
        agg["turns"] += 1
        if actual is None:
            agg["actual_pass_agree" if not plan_casts else "actual_pass_solver_cast"] += 1
            continue
        if not plan_casts:
            agg["solver_pass"] += 1
            if len(examples) < 8:
                examples.append(f"fight {fid} round {board_payload.get('round')}: solver PASS vs actual spell={actual.get('spell')} tgt={actual.get('target')}")
            continue
        if actual.get("spell") is None:
            agg["ambiguous_actual"] += 1
            continue
        p_spell, p_tgt = plan_casts[0]
        a_spell, a_tgt = int(actual["spell"]), actual.get("target")
        if p_spell == a_spell and p_tgt == a_tgt:
            agg["exact_first"] += 1
        elif p_spell == a_spell:
            agg["spell_only"] += 1
        elif p_tgt == a_tgt:
            agg["target_only"] += 1
        else:
            agg["neither"] += 1
            if len(examples) < 8:
                examples.append(f"fight {fid} round {board_payload.get('round')}: solver=({p_spell},{p_tgt}) actual=({a_spell},{a_tgt})")

    turns = agg.get("turns", 0)
    report = {
        "aggregate": dict(agg),
        "rates": {k: (round(100 * agg.get(k, 0) / turns, 1) if turns else None)
                  for k in ("exact_first", "spell_only", "target_only", "neither",
                            "solver_pass", "ambiguous_actual", "actual_pass_agree")},
        "examples": examples,
        "caveats": [
            "boards are autopilot/FarmBot-driven fights (not user manual fights)",
            "actual cast = first new player SpellCast in next board's battle_log delta",
            "solver top-1 plan via plan_candidates(k=5); pass plan included by design",
        ],
    }
    out = ROOT / "data/game_graph/solver_agreement_daemon.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["rates"], indent=2))
    print("counts:", dict(agg))
    for e in examples:
        print(" ", e)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
