"""Augment enemy spell kits from observed live casts.

Static class_Monsters spell lists are incomplete versus behavior: in the
bridge-harvested fights, enemies repeatedly cast spells (7653-7675 Piwi
pool) absent from their static kits. This merges observed casts from
(a) data/game_graph/live_fights/*.json (bridge ring harvests) and
(b) /tmp/opencode/fight_capture.jsonl segments carrying fighter tables
into data/game_graph/enemy_kits_learned.jsonl:

    {monster_id, name, observed_spells: [{spell_id, count}],
     static_spell_ids, union_spell_ids}

Observed spells are ordered first (most-cast first) — the encounter
adapter binds slots observed-first so replayed casts are always bound.

Run: python3 tools/augment_enemy_kits.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.live_adapter import load_graph, resolve_monster_id  # noqa: E402

LIVE = ROOT / "data/game_graph/live_fights"
OUT = ROOT / "data/game_graph/enemy_kits_learned.jsonl"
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
    """Monster id for an observed fighter `name`, or `None` (row skipped).

    The lookup site below only has the name in scope (`observed` is keyed
    by name; the fighter rows' poll-current hp is discarded when the
    id->name table is built), so the default is the documented `hp=0`
    nearest-grade semantics of `live_adapter.resolve_monster_id`.
    """
    return resolve_monster_id(name, hp, name_to_id, names_to_ids, monsters)


def static_spells():
    out = {}
    for l in (ROOT / "data/game_graph/monsters.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["monster_id"]] = r.get("spell_ids") or []
    return out


def main() -> int:
    observed: dict[str, Counter] = defaultdict(Counter)

    for path in sorted(LIVE.glob("fight_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        id2name = {}
        for poll in rec.get("polls") or []:
            for f in poll.get("fighters") or []:
                if f.get("id") is not None and f.get("name"):
                    id2name[f["id"]] = f["name"]
        player_ids = {i for i, n in id2name.items() if n == "Myai"}
        for row in rec.get("battle_log") or []:
            if row.get("type") != "GameActionFightSpellCastMessage" or row.get("spell") is None:
                continue
            if row.get("source") in player_ids:
                continue
            name = id2name.get(row.get("source"))
            if name:
                observed[name][int(row["spell"])] += 1

    if CAPTURE.is_file():
        rows = []
        for l in CAPTURE.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
        # segment walk: fighter id->name from any row carrying fighters
        seg_id2name: dict = {}
        seg_player = set()
        for r in rows:
            if r.get("event") == "fight_start":
                seg_id2name = {}
                seg_player = set()
            for f in r.get("fighters") or []:
                if f.get("id") is not None and f.get("name"):
                    seg_id2name[f["id"]] = f["name"]
                    if f.get("is_me"):
                        seg_player.add(f["id"])
            for x in r.get("new_log") or []:
                if x.get("type") != "GameActionFightSpellCastMessage" or x.get("spell") is None:
                    continue
                if x.get("source") in seg_player:
                    continue
                name = seg_id2name.get(x.get("source"))
                if name:
                    observed[name][int(x["spell"])] += 1

    name_to_id, names_to_ids, monsters = load_name_maps()
    static = static_spells()
    out_rows = []
    for name, counter in sorted(observed.items()):
        mid = lookup_monster_id(name, name_to_id, names_to_ids, monsters)
        if mid is None:
            continue
        obs = [{"spell_id": sid, "count": c} for sid, c in counter.most_common()]
        stat = static.get(mid, [])
        union = [o["spell_id"] for o in obs] + [s for s in stat if s not in counter]
        out_rows.append({"monster_id": mid, "name": name, "observed_spells": obs,
                         "static_spell_ids": stat, "union_spell_ids": union})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    total_obs = sum(len(r["observed_spells"]) for r in out_rows)
    new_spells = sum(sum(1 for o in r["observed_spells"] if o["spell_id"] not in r["static_spell_ids"])
                     for r in out_rows)
    print(f"monsters with observed kits: {len(out_rows)}")
    print(f"observed (monster,spell) pairs: {total_obs}; not in static kits: {new_spells}")
    for r in out_rows:
        print(f"  {r['name']}#{r['monster_id']}: observed={[o['spell_id'] for o in r['observed_spells']]} "
              f"static={r['static_spell_ids']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
