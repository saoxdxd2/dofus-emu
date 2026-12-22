"""Turn paired comparison reports into the per-class serve/veto table the live policy reads.

Input: `compare_<class>.json` files from `tools/compare_policies.py` (fresh-seed boards,
both policies as the player, paired outcomes). Output: `models/class_model_policy.json`.

Veto rule, decided before looking at any particular class:
  veto the specialist when its paired win-rate gap is a regression that is either
  statistically clear (the whole 95% bootstrap interval is below zero) or large
  (worse than -5 points even if the interval straddles zero).
Anything else serves the specialist, because per-class routing is the requested
behaviour and "not proven better" is not the same measurement as "proven worse".

Classes with no report are left out of the table; the registry serves their
specialist and marks the class unmeasured.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def decision(report: dict) -> dict:
    arms = report.get("arms") or {}
    evidence = {}
    veto = False
    for arm, rows in arms.items():
        paired = next((v for k, v in rows.items() if k.startswith("paired:")), None)
        if paired is None:
            continue
        gap = float(paired["win_rate_gap"])
        lo, hi = paired["bootstrap95"]
        evidence[arm] = {"gap": gap, "ci95": [lo, hi],
                         "mcnemar_specialist_only": paired["mcnemar_a_win_b_not"],
                         "mcnemar_generalist_only": paired["mcnemar_b_win_a_not"],
                         "specialist_win": rows["specialist"]["win"],
                         "generalist_win": rows["generalist"]["win"],
                         "specialist_mobs": rows["specialist"]["mobs_beaten"],
                         "generalist_mobs": rows["generalist"]["mobs_beaten"]}
        if hi < 0.0 or gap < -0.05:
            veto = True
    if not evidence:
        return {"serve": "specialist", "reason": "no_paired_arm"}
    return {"serve": "generalist" if veto else "specialist",
            "reason": "held_out_regression" if veto else "no_measured_regression",
            "evidence": evidence}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="/tmp/opencode/compare_*.json")
    ap.add_argument("--out", default=str(ROOT / "models" / "class_model_policy.json"))
    args = ap.parse_args()
    classes = {}
    for path in sorted(glob.glob(args.reports)):
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        slug = Path(path).stem.replace("v2compare_", "").replace("compare_", "")
        classes[slug] = decision(report)
        classes[slug]["boards"] = report.get("boards_path")
    payload = {"version": 1, "metric": "paired win-rate gap vs generalist, fresh-seed boards",
               "veto_rule": "ci95_upper < 0 or gap < -0.05", "classes": classes}
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                              encoding="utf-8")
    for slug, row in sorted(classes.items()):
        print(f"{slug:14s} {row['serve']:11s} {row['reason']}")
    print(f"wrote {args.out} ({len(classes)} classes)")


if __name__ == "__main__":
    main()
