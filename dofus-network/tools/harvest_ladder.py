"""Summarize a finished encounter-training output directory.

Reads every `report_<class>_<tier>.json`, prints per-class tier results, per-rule
boss breakdown with losses/undecided, per-mob blockers and max-tier gaps, and
writes one `harvest.json`. Run on the directory `kaggle kernels output` produced.

  python3 tools/harvest_ladder.py /tmp/opencode/kout3 --out /tmp/opencode/harvest.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

TIERS = ("max", "high", "mid", "low", "real", "boss")


def load_reports(outdir: str):
    reports = []
    for f in sorted(glob.glob(str(Path(outdir) / "report_*.json"))):
        stem = Path(f).stem
        rest = stem[len("report_"):]
        cls, _, tier = rest.rpartition("_")
        try:
            body = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        body["_class"] = cls or body.get("class")
        body["_tier"] = tier
        reports.append(body)
    return reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    reports = load_reports(args.indir)
    classes = sorted({r.get("_class") or "" for r in reports})
    print(f"reports {len(reports)}; classes {len(classes)}")

    harvest = {"classes": {}, "n_reports": len(reports)}
    for cls in classes:
        per_tier = {}
        for tier in TIERS:
            row = next((r for r in reports
                        if r.get("_class") == cls and r.get("_tier") == tier), None)
            if row is None:
                continue
            per_tier[tier] = {
                "mobs_beaten": row.get("mobs_beaten"),
                "mobs_total": row.get("mobs_total"),
                "all_mobs_beaten": row.get("all_mobs_beaten"),
                "selection": row.get("selection"),
                "best_iter": row.get("best_iter"),
            }
            print(f"{cls:14s} {tier:5s} {row.get('mobs_beaten')}/{row.get('mobs_total')}"
                  + (" ALL" if row.get("all_mobs_beaten") else ""))
        entry = {"tiers": per_tier}

        max_report = next((r for r in reports
                           if r.get("_class") == cls and r.get("_tier") == "max"), None)
        if max_report:
            per_mob = max_report.get("per_mob") or {}
            blockers = sorted(
                ({"monster_id": k, **v} for k, v in per_mob.items() if not v.get("beaten")),
                key=lambda v: (-v.get("boards", 0), v.get("win_rate", 0.0)))
            entry["max_tier_blockers"] = blockers[:15]
            undecided = sorted(
                ({"monster_id": k, **v} for k, v in per_mob.items() if v.get("undecided")),
                key=lambda v: -v.get("undecided", 0))[:15]
            entry["max_tier_undecided_leaders"] = undecided
            if blockers:
                print(f"\n  max-tier blockers ({len(blockers)} unbeaten; top 8):")
                for b in blockers[:8]:
                    print(f"    mob {b['monster_id']:>6s} boards={b.get('boards')}"
                          f" losses={b.get('losses', '?')} undecided={b.get('undecided', '?')}"
                          f" win_rate={b.get('win_rate', 0):.3f}")

        boss_report = next((r for r in reports
                            if r.get("_class") == cls and r.get("_tier") == "boss"), None)
        if boss_report:
            rules = boss_report.get("rules") or boss_report.get("rules_detail") or {}
            rich = boss_report.get("rules_detail") or rules
            # `rules` prints win rates only in v2; v3 carries losses/undecided.
            if rich and isinstance(next(iter(rich.values())), (int, float)):
                rich = {k: {"win_rate": v} for k, v in rich.items()}
            ordered = sorted(rich.items(), key=lambda kv: kv[1].get("win_rate", 0.0))
            if boss_report.get("data"):
                boss_mids = set()
                try:
                    import numpy as _np
                    _data = boss_report["data"]
                    if not Path(_data).is_file():
                        _m = _data.split("dofusfarm-encounters-gen/")[-1]
                        for candidate in (Path("kaggle/encounter_training/dataset") / _m,
                                          Path(__file__).resolve().parent.parent
                                          / "kaggle" / "encounter_training" / "dataset" / _m):
                            if candidate.is_file():
                                _data = str(candidate); break
                    _corpus = _np.load(_data, allow_pickle=True)
                    _mid_rows = _corpus["monster_id"][:, 1:]
                    if "rule_kind" in _corpus.files:
                        _kind_rows = _corpus["rule_kind"][:, 1:]
                        for _r in range(len(_mid_rows)):
                            for _c in range(_mid_rows.shape[1]):
                                if int(_mid_rows[_r, _c]) > 0 and int(_kind_rows[_r, _c]) != 0:
                                    boss_mids.add(int(_mid_rows[_r, _c]))
                except Exception as _e:
                    print(f"[boss] scope failed: {_e!r}")
                _per = boss_report.get("per_mob") or {}
                boss_beaten = sum(1 for k, v in _per.items()
                                  if k.isdigit() and int(k) in boss_mids and v.get("beaten"))
                print(f"\n  boss_beaten {boss_beaten}/{len(boss_mids)}"
                      f"  losses={sum(v.get('losses',0) for v in _per.values())}"
                      f" undecided={sum(v.get('undecided',0) for v in _per.values())}")
                entry["boss_total"] = len(boss_mids); entry["boss_beaten"] = boss_beaten
                entry["undecided"] = sum(v.get("undecided", 0) for v in _per.values())
                entry["losses"] = sum(v.get("losses", 0) for v in _per.values())
                entry["losses"] = sum(v.get("losses", 0) for v in _per.values())
            print(f"\n  boss per-rule (worst first; '*' has losses/undecided counts):")
            for kind, v in ordered[:8]:
                extra = ""
                if "losses" in v:
                    extra = f" losses={v['losses']} undecided={v['undecided']} boards={v['boards']}*"
                print(f"    {kind:18s} win={v.get('win_rate', 0):.3f}{extra}")
            entry["boss_rules"] = rich
            for key in ("boss_total", "boss_beaten", "undecided", "losses"):
                if key in boss_report:
                    entry[key] = boss_report[key]
        harvest["classes"][cls] = entry
        print()

    if args.out:
        Path(args.out).write_text(json.dumps(harvest, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
