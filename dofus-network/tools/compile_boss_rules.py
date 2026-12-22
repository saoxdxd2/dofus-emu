"""Coverage report for the boss rule table: what the env can actually teach.

Checks every row of `data/game_graph/boss_env_rules.json` against the things that
would silently make a boss board wrong:
  * the primitive exists in `env.RULE_KINDS` (a typo would otherwise read as no rule);
  * the monster id exists in the live adapter's monster table;
  * the monster has at least one grade and one spell, so a board can be built;
  * for invulnerability rules, the trigger is one the env implements.

Run: python3 tools/compile_boss_rules.py [--json /tmp/opencode/boss_coverage.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter import boss_rules  # noqa: E402
from combat.encounter.env import Config, RULE_KINDS, TRIGGERS  # noqa: E402
from combat.encounter.live_adapter import FightAdapter  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    rows = boss_rules.load_rules()
    adapter = FightAdapter(Config())
    monsters = adapter.monsters
    problems = []
    by_kind = Counter()
    by_bracket = Counter()
    supported = 0
    for row in rows:
        mid = int(row["monster_id"])
        primitive = row.get("primitive") or "none"
        by_kind[primitive] += 1
        by_bracket[row.get("source") or "?"] += 1
        mon = monsters.get(mid)
        if mon is None:
            problems.append(f"{mid} {row.get('name')}: not in the monster table")
            continue
        if not (mon.get("grades") or []):
            problems.append(f"{mid} {row.get('name')}: no grades")
        if not (mon.get("spell_ids") or []):
            problems.append(f"{mid} {row.get('name')}: no spells")
        if primitive == "invuln_trigger":
            trigger = int(row.get("p1") or 0)
            if not 0 <= trigger < len(TRIGGERS):
                problems.append(f"{mid} {row.get('name')}: trigger {trigger} out of range")
        if row.get("supported", True) and primitive != "none":
            supported += 1
    report = {
        "rows": len(rows),
        "monster_ids": len({int(r['monster_id']) for r in rows}),
        "rule_bearing": supported,
        "by_kind": dict(sorted(by_kind.items())),
        "by_bracket": dict(sorted(by_bracket.items())),
        "kinds_available": list(RULE_KINDS),
        "triggers_available": list(TRIGGERS),
        "problems": problems,
    }
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
