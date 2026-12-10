"""Multi-fight sim-step parity batch over bridge-harvested fights.

For each data/game_graph/live_fights/fight_*.json (bridge fight.state polls
+ full battle_log ring union), builds a synthetic recorder-style segment
and replays it through combat.encounter.live_adapter.replay_segment.
Aggregates HP transition error, separating clean steps (no unmapped casts
so far) from contaminated ones.

Clean is per-actor-step (see `live_adapter.replay_segment`): an actor's
comparison is clean when no cast BY THAT ACTOR was unmapped since the last
poll snapshot; inserted pass steps never dirty anyone. `clean_delta_*`
additionally requires every recorded cast in the interval to have bound.
Winner is carried through only when recorded -- captures have
`won=None`, so the batch emits `winner=None` and never invents one.

Run: python3 tools/sim_parity_batch.py [--out PATH] [--mech-tables]
     [--limit N] [--sequential]
     [--corpus {live_fights,live_fights2,both}]  (default: live_fights)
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
CORPUS_DIRS = {
    "live_fights": LIVE,
    "live_fights2": ROOT / "data" / "game_graph" / "live_fights2",
}
DEFAULT_CORPUS = "live_fights"
DEFAULT_OUT = ROOT / "data" / "game_graph" / "sim_parity_batch.json"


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


def _replay_corpus(corpus_dir: Path, adapter, limit, sequential: bool,
                   mech_tables: bool) -> dict:
    files = sorted(corpus_dir.glob("fight_*.json"))
    if limit is not None:
        files = files[:limit]
    per_fight = []
    clean_errs, all_errs = [], []
    clean_delta_errs, all_delta_errs = [], []
    ap_errs, mp_errs = [], []
    alive_agree = alive_total = 0
    death_exact = death_total = 0
    unresolved_comparisons = unresolved_actor_total = 0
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
            delta = s.get("delta_hp_compare") or {}
            for aid, comp in s["hp_compare"].items():
                if comp["abs_err"] is None:
                    continue
                all_errs.append(comp["abs_err"])
                actor = (s.get("actors_compare") or {}).get(aid) or {}
                # Per-actor clean when instrumentation provides it; the old
                # global `unmapped_so_far` poison is only a fallback.
                is_clean = actor.get("clean")
                if is_clean is None:
                    is_clean = not s.get("unmapped_so_far")
                if is_clean:
                    clean_errs.append(comp["abs_err"])
                    clean += 1
                else:
                    contaminated += 1
                if actor.get("ap_abs_err") is not None:
                    ap_errs.append(actor["ap_abs_err"])
                if actor.get("mp_abs_err") is not None:
                    mp_errs.append(actor["mp_abs_err"])
                d = delta.get(aid) or {}
                if d.get("abs_err") is not None:
                    all_delta_errs.append(d["abs_err"])
                    if d.get("clean"):
                        clean_delta_errs.append(d["abs_err"])
                if comp["recorded_hp"] is not None:
                    alive_total += 1
                    if (comp["env_hp"] > 0) == (comp["recorded_hp"] > 0):
                        alive_agree += 1
        death_exact += int(rep.get("death_step_exact") or 0)
        death_total += int(rep.get("death_step_total") or 0)
        unresolved_comparisons += int(rep.get("unresolved_comparisons") or 0)
        unresolved_actor_total += len(rep.get("unresolved_actors") or [])
        per_fight.append({
            "file": path.name, "fight_id": rep.get("fight_id"), "map_id": rep.get("map_id"),
            "winner": rep.get("winner"),
            "casts_recorded": rep["casts_recorded"], "steps_replayed": rep["steps_replayed"],
            "unmapped": rep["unmapped"],
            "hp_err_mean": rep["hp_abs_err_mean"], "hp_err_max": rep["hp_abs_err_max"],
            "clean_hp_err_mean": rep.get("clean_hp_abs_err_mean"),
            "clean_delta_hp_err_mean": rep.get("clean_delta_hp_abs_err_mean"),
            "clean_delta_comparisons": rep.get("clean_delta_comparisons"),
            "ap_err_mean": rep.get("ap_abs_err_mean"), "mp_err_mean": rep.get("mp_abs_err_mean"),
            "alive_agreement": rep.get("alive_agreement"),
            "death_steps": rep.get("death_steps"),
            "death_step_exact": rep.get("death_step_exact"),
            "death_step_total": rep.get("death_step_total"),
            "unresolved_comparisons": rep.get("unresolved_comparisons"),
            "unresolved_actors": rep.get("unresolved_actors"),
            "clean_comparisons": clean, "contaminated_comparisons": contaminated,
        })
        print(f"{path.name}: casts={rep['casts_recorded']} steps={rep['steps_replayed']} "
              f"unmapped={rep['unmapped']} hp_err_mean={rep['hp_abs_err_mean']} "
              f"clean_delta={rep.get('clean_delta_hp_abs_err_mean')}", flush=True)

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    return {
        "fights": len(per_fight),
        "sequential": bool(sequential),
        "mech_tables": bool(mech_tables),
        "clean_hp_abs_err_mean": mean(clean_errs),
        "clean_hp_abs_err_max": max(clean_errs) if clean_errs else None,
        "clean_comparisons": len(clean_errs),
        "clean_delta_hp_abs_err_mean": mean(clean_delta_errs),
        "clean_delta_hp_abs_err_max": max(clean_delta_errs) if clean_delta_errs else None,
        "clean_delta_comparisons": len(clean_delta_errs),
        "delta_hp_abs_err_mean": mean(all_delta_errs),
        "all_hp_abs_err_mean": mean(all_errs),
        "cumulative_hp_abs_err_mean": mean(all_errs),
        "cumulative_hp_abs_err_max": max(all_errs) if all_errs else None,
        "ap_abs_err_mean": mean(ap_errs),
        "mp_abs_err_mean": mean(mp_errs),
        "alive_agreement": (round(alive_agree / alive_total, 3) if alive_total else None),
        "alive_agree": alive_agree,
        "alive_total": alive_total,
        "death_step_exact": death_exact,
        "death_step_total": death_total,
        "death_step_mismatched": death_total - death_exact,
        "unresolved_comparisons": unresolved_comparisons,
        "unresolved_actors": unresolved_actor_total,
        "per_fight": per_fight,
        "caveats": [
            "env damage is deterministic expected value (no dice): HP error includes live dice/crit variance",
            "clean is per-actor-step: no unmapped cast by that actor since the last poll; "
            "inserted pass steps never dirty clean comparisons, and clean delta additionally "
            "requires every cast in the interval bound",
            "player resists/power are documented defaults, not recorded values",
            "winner is None when the capture did not record one (won=None); never invented",
        ],
    }


def _out_path(parsed_out, corpus: str) -> Path:
    """Report path for one corpus run.

    Default single-corpus runs keep their historic paths byte-for-byte
    (`sim_parity_batch.json` for live_fights, the `_live_fights2` sibling
    otherwise). Under `--corpus both` every corpus gets a per-corpus
    sibling of the requested `--out` (or of DEFAULT_OUT), so no corpus
    overwrites another's report.
    """
    if parsed_out:
        return Path(parsed_out)
    if corpus == DEFAULT_CORPUS:
        return DEFAULT_OUT
    return DEFAULT_OUT.with_name(f"{DEFAULT_OUT.stem}_{corpus}{DEFAULT_OUT.suffix}")


def _per_corpus_out_path(base: Path, corpus: str) -> Path:
    suffix = base.suffix or ".json"
    stem = base.stem if base.suffix else base.name
    return base.with_name(f"{stem}_{corpus}{suffix}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--mech-tables", action="store_true",
                    help="thread mech_tables=True into FightAdapter (TB/TE split rows)")
    ap.add_argument("--limit", type=int, default=None,
                    help="replay at most N fights per corpus (default: all)")
    ap.add_argument("--out", default=None,
                    help=f"report path (default: {DEFAULT_OUT}; with --corpus both, "
                         "per-corpus siblings <stem>_<corpus><suffix> of this path)")
    ap.add_argument("--corpus", choices=("live_fights", "live_fights2", "both"),
                    default=DEFAULT_CORPUS,
                    help="fight corpus to replay (default: live_fights, output "
                         "byte-compatible with runs before this flag existed; "
                         "both writes one report per corpus)")
    parsed = ap.parse_args(argv)
    both = parsed.corpus == "both"
    names = ("live_fights", "live_fights2") if both else (parsed.corpus,)
    adapter = FightAdapter(Config(sequential_casts=parsed.sequential),
                           mech_tables=parsed.mech_tables)
    for name in names:
        report = _replay_corpus(CORPUS_DIRS[name], adapter, parsed.limit,
                                parsed.sequential, parsed.mech_tables)
        # The default run stays byte-compatible: no `corpus` key is added
        # to it. Non-default runs (live_fights2 alone, and both corpora
        # under `both`) name their corpus first so a report is never
        # mistaken for the historic live_fights one.
        if both or name != DEFAULT_CORPUS:
            report = {"corpus": name, **report}
        if both:
            base = Path(parsed.out) if parsed.out else DEFAULT_OUT
            out = _per_corpus_out_path(base, name)
        else:
            out = _out_path(parsed.out, name)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: report[k] for k in
                          ("fights", "clean_hp_abs_err_mean", "clean_hp_abs_err_max",
                           "clean_comparisons", "clean_delta_hp_abs_err_mean",
                           "clean_delta_comparisons", "all_hp_abs_err_mean",
                           "alive_agreement", "alive_total", "death_step_exact",
                           "death_step_total", "unresolved_comparisons")}, indent=2))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
