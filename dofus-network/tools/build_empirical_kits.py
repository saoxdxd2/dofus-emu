"""Build smoothed per-monster spell-choice distributions from harvests.

Observed casts come from data/game_graph/live_fights*/fight_*.json (bridge rings)
and /tmp/opencode/fight_capture.jsonl segments carrying fighter tables.
Static kits + races come from data/game_graph/monsters.jsonl.
Output: data/game_graph/enemy_kits_empirical.json (runtime probs for
combat.encounter.opponent_empirical.load_empirical).

Run: python3 tools/build_empirical_kits.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.live_adapter import load_graph, resolve_monster_id  # noqa: E402
from combat.encounter.opponent_empirical import build_probs  # noqa: E402

GG = ROOT / "data/game_graph"
CAPTURE = Path("/tmp/opencode/fight_capture.jsonl")


def load_name_maps():
    """`(name_to_id, names_to_ids, monsters)` from `live_adapter.load_graph`.

    `name_to_id` is the same English-only map the old local loader built
    from `dataset_v2/entities_monsters.jsonl`; `names_to_ids` adds the
    fr/en/es fallback multimap and `monsters` carries the graph grades the
    resolver disambiguates with, so French display names resolve too.
    """
    _levels, monsters, name_to_id, names_to_ids = load_graph()
    return name_to_id, names_to_ids, monsters


def lookup_monster_id(name, name_to_id, names_to_ids, monsters, hp=0):
    """Monster id for an observed fighter `name`, or `None` (cast not counted).

    The cast loops below only have the name in scope (`id2name` maps source
    id to display name; the fighter rows' poll-current hp is not retained),
    so the default is the documented `hp=0` nearest-grade semantics of
    `live_adapter.resolve_monster_id`.
    """
    return resolve_monster_id(name, hp, name_to_id, names_to_ids, monsters)


def collect_observed():
    """{monster_id: Counter(spell->count)} from bridge harvests + recorder."""
    name_to_id, names_to_ids, monsters = load_name_maps()
    observed: dict[int, Counter] = defaultdict(Counter)

    # Both harvest dirs count; dedupe by fight filename so a fight mirrored
    # into both dirs is harvested once, not double-counted.
    fight_paths = {}
    for live_dir in ("live_fights", "live_fights2"):
        for path in sorted((GG / live_dir).glob("fight_*.json")):
            fight_paths.setdefault(path.name, path)
    for path in (fight_paths[name] for name in sorted(fight_paths)):
        rec = json.loads(path.read_text(encoding="utf-8"))
        id2name = {}
        player_ids = set()
        for poll in rec.get("polls") or []:
            for f in poll.get("fighters") or []:
                if f.get("id") is not None and f.get("name"):
                    id2name[f["id"]] = f["name"]
                    if f.get("is_me"):
                        player_ids.add(f["id"])
        for row in rec.get("battle_log") or []:
            if row.get("type") != "GameActionFightSpellCastMessage" or row.get("spell") is None:
                continue
            if row.get("source") in player_ids:
                continue
            name = id2name.get(row.get("source"))
            mid = lookup_monster_id(name, name_to_id, names_to_ids, monsters)
            if mid is not None:
                observed[mid][int(row["spell"])] += 1

    if CAPTURE.is_file():
        rows = []
        for l in CAPTURE.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
        id2name, player_ids = {}, set()
        for r in rows:
            if r.get("event") == "fight_start":
                id2name, player_ids = {}, set()
            for f in r.get("fighters") or []:
                if f.get("id") is not None and f.get("name"):
                    id2name[f["id"]] = f["name"]
                    if f.get("is_me"):
                        player_ids.add(f["id"])
            for x in r.get("new_log") or []:
                if x.get("type") != "GameActionFightSpellCastMessage" or x.get("spell") is None:
                    continue
                if x.get("source") in player_ids:
                    continue
                name = id2name.get(x.get("source"))
                mid = lookup_monster_id(name, name_to_id, names_to_ids, monsters)
                if mid is not None:
                    observed[mid][int(x["spell"])] += 1
    return observed


def main() -> int:
    observed = collect_observed()
    static_by_id, race_by_id = {}, {}
    for l in (GG / "monsters.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            static_by_id[r["monster_id"]] = r.get("spell_ids") or []
            race_by_id[r["monster_id"]] = r.get("race")
    probs = build_probs(observed, static_by_id, race_by_id)
    out = {str(mid): {str(sid): round(p, 6) for sid, p in d.items()}
           for mid, d in sorted(probs.items())}
    path = GG / "enemy_kits_empirical.json"
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    total = sum(sum(c.values()) for c in observed.values())
    print(f"observed casts: {total} across {len(observed)} monsters")
    print(f"wrote {path}: {len(out)} monster distributions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
