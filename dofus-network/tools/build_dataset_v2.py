"""Build dataset_v2: organized training data from the client static corpus
plus the live-verified overlay from this session's play.

Sources (all already on disk, nothing fetched):
  * recon/static/raw/class_{Monsters,Npcs,Breeds,Spells,SpellLevels}.json
  * recon/static/{world,quest,items}.db, text.db
  * data/maps/*.json (shipped corpus, >1000 maps, carries `c` exit flags)
  * asset_cache .../maps/*.json (visited maps incl. interiors the shipped
    corpus lacks -- training hall complex lives only here)
  * ~/.local/share/DofusFarm/trajectories/fight_boards.jsonl (daemon boards
    + outcomes: per-tick fight states for every fight since the daemon ran)
  * trajectories/fight_outcomes.jsonl (autopilot-tracked outcomes)
  * /tmp/opencode/fight_capture.jsonl (the manual-play capture: user fights)

Outputs (data/dataset_v2/):
  entities_{monsters,npcs,breeds,items}.jsonl, maps.jsonl, edges.jsonl,
  quests.jsonl, fight_turns.jsonl, README.md (coverage + gaps report)

Edges carry provenance: flagged_exit (decoded `c` bits, the client's own
formulas), door_interactive (midground element with an `id`), neighbour_only
(static neighbour id, no known crossing), live_verified (walked/tapped this
session -- the LIVE_EDGES table below, each with its observation).

Fight turns are per-my-turn samples derived from board ticks: state summary,
the cast/move the next tick reveals, and reward columns (damage dealt,
damage taken, died) so a survival-first loss can be trained directly:
survival (won fight) >> HP preserved >> damage dealt.

Run: python3 tools/build_dataset_v2.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dataset_v2"
RAW = ROOT.parent / "recon" / "static" / "raw"
STATE_TRAJ = Path.home() / ".local/share/DofusFarm/trajectories"

WIDTH, TOTAL = 14, 560


def change_flags(cell_index: int, bits: int) -> dict:
    """The client's getChangeMapFlags formulas (transcribed in regression)."""
    top = (bool(bits & 64) if cell_index <= 2 * WIDTH
           else cell_index < WIDTH and bool(bits & 32 or bits & 128))
    right = (bool(bits & 1) if cell_index % WIDTH == WIDTH - 1
             else (cell_index + 1) % (2 * WIDTH) == 0 and bool(bits & 2 or bits & 128))
    bottom = (bool(bits & 4) if cell_index >= TOTAL - 2 * WIDTH
              else cell_index >= TOTAL - WIDTH and bool(bits & 2 or bits & 8))
    left = (bool(bits & 16) if cell_index % WIDTH == 0
            else cell_index % (2 * WIDTH) == 0 and bool(bits & 8 or bits & 32))
    return {"left": bool(left), "right": bool(right), "top": bool(top), "bottom": bool(bottom)}


def cellpoint(cell: int):
    t = cell % 14 - cell // 28
    return (t + 19, t + cell // 14)


def cdist(a: int, b: int) -> int:
    pa, pb = cellpoint(a), cellpoint(b)
    return abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# Live-verified transitions observed this session (map before -> map after,
# with the mechanism). Door edges name the tap.interactive element used.
LIVE_EDGES = [
    # door interactives (tap.interactive on the element)
    dict(frm=146801664, to=146800640, kind="door_interactive", cell=424, elem=513198, note="tap.interactive 513198"),
    dict(frm=146801664, to=146800642, kind="door_interactive", cell=233, elem=513200, note="tap.interactive 513200"),
    dict(frm=146800640, to=146801664, kind="door_interactive", cell=207, elem=513197, note="tap.interactive 513197 (back)"),
    dict(frm=146800642, to=146801664, kind="door_interactive", cell=410, elem=513199, note="tap.interactive 513199 (back)"),
    dict(frm=145490435, to=146276352, kind="door_interactive", cell=318, elem=513196, note="inn door to Jarl room"),
    dict(frm=150341634, to=148373505, kind="door_interactive", cell=473, elem=514924, note="city door"),
    # walked crossings (server change cell entered on foot)
    dict(frm=146800640, to=146014208, kind="walked_crossing", cell=465, note="south floor cell walk"),
    # mariner boat (dialog replies 41316/41320 -> board 41314/41318)
    dict(frm=146014208, to=145490947, kind="boat", note="mariner Albuera reply"),
    dict(frm=145490947, to=146014208, kind="boat", note="mariner Belladonna reply (via 145752064 dock)"),
    dict(frm=145490947, to=145752064, kind="boat", note="mariner Belladonna reply"),
    # flagged-exit walks (direction nav crossed)
    dict(frm=145490947, to=145490946, kind="flagged_exit", direction="top"),
    dict(frm=145490946, to=145490945, kind="flagged_exit", direction="top"),
    dict(frm=145490945, to=145490433, kind="flagged_exit", direction="left"),
    dict(frm=145490433, to=145489921, kind="flagged_exit", direction="left"),
    dict(frm=145489921, to=145489920, kind="flagged_exit", direction="top"),
    dict(frm=145489921, to=145489922, kind="flagged_exit", direction="bottom"),
    dict(frm=145489922, to=145489923, kind="flagged_exit", direction="bottom"),
    dict(frm=145490433, to=145490432, kind="flagged_exit", direction="top"),
    dict(frm=145490434, to=145490435, kind="flagged_exit", direction="bottom"),
    dict(frm=145490435, to=145490947, kind="flagged_exit", direction="right"),
    dict(frm=148373505, to=148373507, kind="flagged_exit", direction="bottom"),
    dict(frm=148373507, to=148373509, kind="flagged_exit", direction="bottom"),
    dict(frm=148373509, to=148373511, kind="flagged_exit", direction="bottom"),
    dict(frm=148373511, to=148373513, kind="flagged_exit", direction="bottom"),
    dict(frm=148373513, to=150735361, kind="flagged_exit", direction="bottom"),
    dict(frm=150735361, to=145752576, kind="flagged_exit", direction="right"),
    dict(frm=145752576, to=150736385, kind="flagged_exit", direction="right"),
    dict(frm=145490947, to=145490946, kind="flagged_exit", direction="top"),
]


def build_maps() -> tuple[list[dict], list[dict]]:
    maps: dict[int, dict] = {}
    edges: dict[tuple, dict] = {}

    def add_edge(frm, to, kind, **kw):
        key = (frm, to, kind, kw.get("cell"), kw.get("elem"))
        if to is None or frm == to:
            return
        e = edges.setdefault(key, dict(frm=frm, to=to, kind=kind, verified=False))
        e.update({k: v for k, v in kw.items() if v is not None})

    sources = []
    for p in sorted((ROOT / "data" / "maps").glob("*.json")):
        sources.append((p, "shipped"))
    cache_glob = ROOT.parent / "asset_cache" / "files" / "dofustouch.cdn.ankama.com" / "assets"
    for p in sorted(cache_glob.glob("*/maps/*.json")):
        sources.append((p, "asset_cache"))

    for path, src in sources:
        try:
            d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        mid = d.get("id")
        if mid is None:
            try:
                mid = int(path.stem)
            except Exception:
                continue
        cells = d.get("cells") or []
        exits: dict[str, list[int]] = {}
        for i, c in enumerate(cells):
            if not isinstance(c, dict):
                continue
            bits = int(c.get("c") or 0)
            if not bits:
                continue
            for direction, flag in change_flags(i, bits).items():
                if flag:
                    exits.setdefault(direction, []).append(i)
        doors = []
        for cell_s, els in (d.get("midgroundLayer") or {}).items():
            for e in els or []:
                if isinstance(e, dict) and "id" in e:
                    doors.append(dict(cell=int(cell_s), elem=int(e["id"])))
        prev = maps.get(mid)
        entry = dict(
            map_id=mid,
            source=src,
            neighbours={
                "left": d.get("leftNeighbourId"), "right": d.get("rightNeighbourId"),
                "top": d.get("topNeighbourId"), "bottom": d.get("bottomNeighbourId"),
            },
            flagged_exits=exits,
            door_interactives=doors,
            walkable_cells=sum(1 for c in cells if isinstance(c, dict) and int(c.get("l") or 0) & 1),
            cell_count=len(cells),
            has_flags=any(exits.values()),
        )
        # asset_cache (visited) wins over shipped for the same id: it is the
        # exact build the live client ran with.
        if prev is None or src == "asset_cache":
            maps[mid] = entry
        neigh = entry["neighbours"]
        for direction, cells_for_dir in exits.items():
            add_edge(mid, neigh.get(direction), "flagged_exit", direction=direction,
                     cell=cells_for_dir[0] if cells_for_dir else None)
        for door in doors:
            add_edge(mid, None, "door_interactive", cell=door["cell"], elem=door["elem"])
        for direction, nid in neigh.items():
            if nid:
                add_edge(mid, int(nid), "neighbour_only", direction=direction)

    for le in LIVE_EDGES:
        key = (le["frm"], le["to"], le["kind"], le.get("cell"), le.get("elem"))
        e = edges.setdefault(key, dict(frm=le["frm"], to=le["to"], kind=le["kind"]))
        e.update({k: v for k, v in le.items() if k not in ("frm", "to", "kind")})
        e["verified"] = True
        e["source"] = "live_session_2026-12-07"
    return list(maps.values()), list(edges.values())


def build_entities() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    monsters = json.loads((RAW / "class_Monsters.json").read_text(encoding="utf-8", errors="replace"))
    mrows = []
    for mid_s, e in monsters.items():
        grades = []
        for g in e.get("grades") or []:
            grades.append({
                "grade": g.get("grade"), "level": g.get("level"),
                "life_points": g.get("lifePoints"), "action_points": g.get("actionPoints"),
                "movement_points": g.get("movementPoints"),
                "neutral_res": g.get("neutralResistance", 0), "earth_res": g.get("earthResistance", 0),
                "fire_res": g.get("fireResistance", 0), "water_res": g.get("waterResistance", 0),
                "air_res": g.get("airResistance", 0), "fixed_res": 0,
            })
        mrows.append(dict(id=int(mid_s), name=e.get("nameId"), race=e.get("race"),
                          is_boss=bool(e.get("isBoss")), is_mini_boss=bool(e.get("isMiniBoss")),
                          grades=grades, spells=e.get("spells") or []))
    out["monsters"] = mrows

    npcs = json.loads((RAW / "class_Npcs.json").read_text(encoding="utf-8", errors="replace"))
    out["npcs"] = [dict(id=int(k), name=v.get("nameId"), look=v.get("look"),
                        actions=v.get("actions") or []) for k, v in npcs.items()
                   if isinstance(v, dict)]

    breeds = json.loads((RAW / "class_Breeds.json").read_text(encoding="utf-8", errors="replace"))
    brows = []
    items_iter = breeds.items() if isinstance(breeds, dict) else enumerate(breeds)
    for k, b in items_iter:
        if isinstance(b, dict):
            brows.append(dict(id=int(b.get("id", k)), name=b.get("longNameId") or b.get("nameId"),
                              spells=b.get("breedSpellsId") or []))
    out["breeds"] = brows

    spells_path = RAW / "class_Spells.json"
    if spells_path.is_file():
        spells = json.loads(spells_path.read_text(encoding="utf-8", errors="replace"))
        srows = []
        items_iter = spells.items() if isinstance(spells, dict) else enumerate(spells)
        for k, sp in items_iter:
            if isinstance(sp, dict):
                srows.append(dict(id=int(sp.get("id", k)), name=sp.get("nameId")))
        out["spells"] = srows
    else:
        out["spells"] = []

    items_db = ROOT.parent / "recon" / "static" / "items.db"
    irows = []
    if items_db.is_file():
        con = sqlite3.connect(f"file:{items_db}?mode=ro", uri=True)
        cols = [r[1] for r in con.execute("PRAGMA table_info(items)")]
        want = [c for c in ("id", "nameId", "level", "typeId") if c in cols]
        if want:
            for r in con.execute("SELECT %s FROM items" % ", ".join(want)):
                d = dict(zip(want, r))
                irows.append(dict(id=d.get("id"), name=d.get("nameId"), level=d.get("level"), type_id=d.get("typeId")))
    out["items"] = irows
    return out


def build_quests() -> list[dict]:
    con = sqlite3.connect(f"file:{ROOT.parent / 'recon' / 'static' / 'quest.db'}?mode=ro", uri=True)
    levels = {}
    raw_steps_path = RAW / "class_QuestSteps.json"
    if raw_steps_path.is_file():
        try:
            raw_steps = json.loads(raw_steps_path.read_text(encoding="utf-8", errors="replace"))
            for k, v in (raw_steps.items() if isinstance(raw_steps, dict) else []):
                if isinstance(v, dict):
                    levels[int(k)] = v.get("optimalLevel")
        except Exception:
            levels = {}
    quests = []
    for qid, name, cat, steps_json in con.execute("SELECT id, nameId, categoryId, stepIds_json FROM quests"):
        steps = []
        for sid in json.loads(steps_json or "[]"):
            objs = []
            for oid, tt, npc, mid, params in con.execute(
                    "SELECT objective_id, type_id, npc_id, map_id, parameters_json FROM quest_objectives WHERE step_id=?", (sid,)):
                objs.append(dict(id=oid, type=tt, npc=npc, map_id=mid, params=params))
            steps.append(dict(id=sid, optimal_level=levels.get(int(sid)), objectives=objs))
        quests.append(dict(id=int(qid), name=name, category=cat, steps=steps))
    return quests


def _outcome_by_fight_id(rows):
    out = {}
    for r in rows:
        end = r.get("end") if isinstance(r.get("end"), dict) else {}
        fid = end.get("fight_id", r.get("fight_id"))
        if fid is not None:
            out[fid] = r
    return out


def build_fight_turns() -> list[dict]:
    turns: list[dict] = []
    boards_path = STATE_TRAJ / "fight_boards.jsonl"
    outcomes: dict = {}
    repo_path = ROOT / "trajectories" / "fight_outcomes.jsonl"
    if repo_path.is_file():
        repo_rows = [json.loads(l) for l in repo_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        outcomes.update(_outcome_by_fight_id([r for r in repo_rows if r.get("kind") == "fight_outcome"]))
    boards_by_fight: dict[int, list[dict]] = defaultdict(list)
    if boards_path.is_file():
        with boards_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                o = r.get("outcome") if isinstance(r, dict) else None
                if isinstance(o, dict) and o.get("kind") == "fight_outcome":
                    fid = (o.get("end") or {}).get("fight_id", o.get("fight_id"))
                    if fid is not None and fid not in outcomes:
                        outcomes[fid] = o
                    continue
                if isinstance(r, dict) and r.get("kind") == "fight_board":
                    b = r.get("board") or {}
                    if b.get("in_fight") and b.get("fight_id") is not None:
                        boards_by_fight[b["fight_id"]].append(b)
    for fid, ticks in boards_by_fight.items():
        ticks = sorted(ticks, key=lambda b: (b.get("round") or 0))
        prev_casts: dict = {}
        prev_cell = None
        prev_myhp = None
        prev_ehp = None
        for b in ticks:
            fighters = b.get("fighters") or []
            me = next((x for x in fighters if x.get("is_me") or x.get("id") == 4404438), None)
            enemies = [x for x in fighters if not (x.get("is_me") or x.get("id") == 4404438)]
            if not me or not b.get("is_my_turn"):
                continue
            casts = b.get("spell_cast_counts") or {}
            delta_casts = {k: v - prev_casts.get(k, 0) for k, v in casts.items() if v > prev_casts.get(k, 0)}
            mycell = me.get("cell")
            ehp = sum(e.get("hp") or 0 for e in enemies)
            mind = None
            if mycell is not None and enemies:
                ds = [cdist(mycell, e.get("cell")) for e in enemies if e.get("cell") is not None]
                mind = min(ds) if ds else None
            out = outcomes.get(fid) or {}
            turns.append(dict(
                source="daemon_board", fight_id=fid, round=b.get("round"),
                my_cell=mycell, my_hp=me.get("hp"), my_ap=me.get("ap"), my_mp=me.get("mp"),
                min_enemy_dist=mind,
                enemies=[dict(id=e.get("id"), name=e.get("name"), hp=e.get("hp"), cell=e.get("cell")) for e in enemies],
                casts_delta=delta_casts,
                moved_to=(mycell if prev_cell is not None and mycell != prev_cell else None),
                dmg_dealt_prev=(prev_ehp - ehp) if (prev_ehp is not None and ehp is not None) else None,
                dmg_taken_prev=((prev_myhp or 0) - (me.get("hp") or 0)) if prev_myhp is not None else None,
                won=out.get("won"),
            ))
            prev_casts = dict(casts)
            prev_cell = mycell
            prev_myhp = me.get("hp")
            prev_ehp = ehp
    # user manual-play capture (tick-level, same schema subset)
    cap_path = Path("/tmp/opencode/fight_capture.jsonl")
    if cap_path.is_file():
        seg: list[dict] = []
        fid_counter = -1
        for line in cap_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event") == "fight_start":
                fid_counter -= 1
                seg = [r]
            elif r.get("event") == "fight_tick" and seg:
                seg.append(r)
            elif r.get("event") == "fight_end" and seg:
                seg.append(r)
                # Outcome comes from the whole segment, not just my_turn ticks:
                # the final state (enemies dead, or my_hp 0) often lands on a
                # tick where is_my_turn is already false, and filtering first
                # dropped fights whose result was only visible there.
                final_state = None
                for t in seg:
                    if t.get("event") == "fight_tick":
                        final_state = t
                won = None
                if final_state is not None:
                    if final_state.get("my_hp") == 0:
                        won = False
                    elif final_state.get("enemy_hp") and all(
                            (h or 0) <= 0 for h in final_state.get("enemy_hp")):
                        won = True
                for t in seg:
                    if t.get("event") == "fight_tick" and t.get("my_turn"):
                        turns.append(dict(
                            source="user_manual", fight_id=fid_counter, round=t.get("round"),
                            my_cell=t.get("my_cell"), my_hp=t.get("my_hp"), my_ap=None, my_mp=None,
                            min_enemy_dist=t.get("min_enemy_dist"),
                            enemies=[dict(name=n, hp=h) for n, h in zip(t.get("enemy_names") or [], t.get("enemy_hp") or [])],
                            casts_delta=t.get("casts") or {}, moved_to=None,
                            dmg_dealt_prev=None, dmg_taken_prev=None, won=won))
                seg = []
    return turns


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    entities = build_entities()
    for name, rows in entities.items():
        stats[f"entities_{name}"] = write_jsonl(OUT / f"entities_{name}.jsonl", rows)
    maps, edges = build_maps()
    stats["maps"] = write_jsonl(OUT / "maps.jsonl", maps)
    stats["edges"] = write_jsonl(OUT / "edges.jsonl", edges)
    quests = build_quests()
    stats["quests"] = write_jsonl(OUT / "quests.jsonl", quests)
    turns = build_fight_turns()
    stats["fight_turns"] = write_jsonl(OUT / "fight_turns.jsonl", turns)

    verified = sum(1 for e in edges if e.get("verified"))
    by_kind = Counter(e.get("kind") for e in edges)
    with_flags = sum(1 for m in maps if m.get("has_flags"))
    readme = f"""# dataset_v2 — coverage report

Built by tools/build_dataset_v2.py from client static data + live overlay.

## Counts
{json.dumps(stats, indent=2)}

## Map graph
- maps: {len(maps)} ({with_flags} with flagged `c` exits, rest interior/no-flag)
- edges: {len(edges)} by kind {dict(by_kind)}
- live-verified edges: {verified} (source=live_session_2026-12-07)

## Gaps (verified live, this session)
- Interior maps (training hall complex, inn rooms, boat hall): no `c` flags
  anywhere in cache or CDN data; exits are door interactives only.
- Neighbour ids exist for maps with no server exit (decorative): east of
  145490946, south of dock 145490947, west of 145489921 (quest-gated).
- Quest activation is server-side prerequisite+level gated (4258 needs
  level 25); static quest graph carries optimalLevel per step.
- Fight labels: hall dummy scaling (static grade life_points 50000 for
  monster 494) vs estimate-side 100 -- hall fights flagged via map_id
  146801664 in outcomes; surrenders identifiable by fight_id in README
  notes (Addenda 62-76).
- Multi-class behaviour: live data is one Sram; sim generation needed for
  other classes (Sacrier tank/heal terms cannot be learned from live data).
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"edges by kind: {dict(by_kind)}; live-verified: {verified}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
