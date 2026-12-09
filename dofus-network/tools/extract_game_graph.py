"""Extract the canonical game knowledge graph from recon static data.

Source of truth = the game's own tables (recon/static/raw class JSONs +
world.db/quest.db), joined with the live-verified dataset_v2 overlay.
No values are invented: anything not resolvable lands in the coverage
report's unresolved lists, not in the graph.

Outputs (data/game_graph/):
  spawn_pools.jsonl    subarea -> monster pool (SubArea.monsters)
  map_subarea.jsonl    map -> subarea, coords, outdoor (world.db map_positions)
  monsters.jsonl       grades (hp/ap/mp/resists/dodges) + spell ids
  spells.jsonl         per-level ap/range/los/cooldowns + effect dice
  quest_graph.jsonl    quest -> steps -> objectives (decoded types, targets)
  breeds.jsonl         breed -> spell list (from dataset_v2 entities)
  map_graph.jsonl      dataset_v2 maps/edges reorganized (exits, doors)
  coverage_report.json counts + unresolved joins (the honesty artifact)

Run: python3 tools/extract_game_graph.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
RAW = REPO / "recon" / "static" / "raw"
OUT = ROOT / "data" / "game_graph"
DSV2 = ROOT / "data" / "dataset_v2"


def load_class(name: str) -> dict:
    return json.loads((RAW / name).read_text(encoding="utf-8", errors="replace"))


def items(d):
    return d.items() if isinstance(d, dict) else enumerate(d)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def effect_row(e: dict) -> dict:
    return {
        "effect_id": e.get("effectId"),
        "dice_num": e.get("diceNum"),
        "dice_side": e.get("diceSide"),
        "value": e.get("value"),
        "duration": e.get("duration"),
        "delay": e.get("delay"),
        "target_mask": e.get("targetMask"),
        "zone": e.get("rawZone"),
        # `TB` = start-of-turn trigger (the client's "début de tour"); a pure-TB
        # damage effect is a damage-over-time, not an instant hit. Without this
        # column the adapter cannot tell "3-4 now" from "3-4 each turn for 2".
        "triggers": e.get("triggers"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"sources": {}, "unresolved": {}, "counts": {}}

    monsters_raw = load_class("class_Monsters.json")
    spells_raw = load_class("class_Spells.json")
    levels_raw = load_class("class_SpellLevels.json")
    subareas_raw = load_class("class_SubAreas.json")
    objtypes_raw = load_class("class_QuestObjectiveTypes.json")

    # ---- spells: join spell -> levels, keep effect dice ----
    spell_rows = []
    missing_levels = []
    for sid_s, sp in items(spells_raw):
        if not isinstance(sp, dict):
            continue
        levels = []
        for lid in sp.get("spellLevels") or []:
            lv = levels_raw.get(str(lid)) or levels_raw.get(lid)
            if lv is None:
                missing_levels.append(int(lid))
                continue
            levels.append({
                "level_id": int(lid),
                "ap_cost": lv.get("apCost"),
                "min_range": lv.get("minRange"),
                "range": lv.get("range"),
                "cast_in_line": bool(lv.get("castInLine")),
                "cast_in_diagonal": bool(lv.get("castInDiagonal")),
                "need_los": bool(lv.get("castTestLos")),
                "crit_probability": lv.get("criticalHitProbability"),
                "crit_failure_probability": lv.get("criticalFailureProbability"),
                "initial_cooldown": lv.get("initialCooldown"),
                "global_cooldown": lv.get("globalCooldown"),
                "max_cast_per_turn": lv.get("maxCastPerTurn"),
                "max_cast_per_fight": lv.get("maxCastPerFight"),
                "max_cast_per_target": lv.get("maxCastPerTarget"),
                "min_player_level": lv.get("minPlayerLevel"),
                "effects": [effect_row(e) for e in (lv.get("effects") or []) if isinstance(e, dict)],
                "critical_effects": [effect_row(e) for e in (lv.get("criticalEffect") or []) if isinstance(e, dict)],
            })
        spell_rows.append({
            "spell_id": int(sp.get("id", sid_s)),
            "name_id": sp.get("nameId"),
            "type_id": sp.get("typeId"),
            "can_hero_use": bool(sp.get("canHeroUse")),
            "levels": levels,
        })
    spell_ids = {r["spell_id"] for r in spell_rows}
    report["counts"]["spells"] = len(spell_rows)
    report["unresolved"]["spell_level_refs_missing"] = sorted(set(missing_levels))[:50]
    report["unresolved"]["spell_level_refs_missing_count"] = len(set(missing_levels))

    # ---- monsters ----
    monster_rows = []
    missing_spells = set()
    for mid_s, m in items(monsters_raw):
        if not isinstance(m, dict):
            continue
        for sid in m.get("spells") or []:
            if int(sid) not in spell_ids:
                missing_spells.add(int(sid))
        grades = []
        for g in m.get("grades") or []:
            if not isinstance(g, dict):
                continue
            grades.append({
                "grade": g.get("grade"),
                "level": g.get("level"),
                "life_points": g.get("lifePoints"),
                "action_points": g.get("actionPoints"),
                "movement_points": g.get("movementPoints"),
                "wisdom": g.get("wisdom"),
                "earth_res": g.get("earthResistance"),
                "fire_res": g.get("fireResistance"),
                "water_res": g.get("waterResistance"),
                "air_res": g.get("airResistance"),
                "neutral_res": g.get("neutralResistance"),
                "pa_dodge": g.get("paDodge"),
                "pm_dodge": g.get("pmDodge"),
            })
        monster_rows.append({
            "monster_id": int(m.get("id", mid_s)),
            "name_id": m.get("nameId"),
            "race": m.get("race"),
            "is_boss": bool(m.get("isBoss")),
            "is_mini_boss": bool(m.get("isMiniBoss")),
            "is_quest_monster": bool(m.get("isQuestMonster")),
            "favorite_subarea": m.get("favoriteSubareaId"),
            "subareas": m.get("subareas") or [],
            "spell_ids": [int(s) for s in (m.get("spells") or [])],
            "grades": grades,
        })
    monster_ids = {r["monster_id"] for r in monster_rows}
    report["counts"]["monsters"] = len(monster_rows)
    report["unresolved"]["monster_spell_refs_missing"] = sorted(missing_spells)[:50]

    # ---- spawn pools (the fight-generation truth) ----
    pool_rows = []
    pool_missing = set()
    for said_s, sa in items(subareas_raw):
        if not isinstance(sa, dict):
            continue
        pool = [int(x) for x in (sa.get("monsters") or [])]
        for mid in pool:
            if mid not in monster_ids:
                pool_missing.add(mid)
        pool_rows.append({
            "subarea_id": int(sa.get("id", said_s)),
            "name_id": sa.get("nameId"),
            "area_id": sa.get("areaId"),
            "level": sa.get("level"),
            "monster_ids": pool,
            "entrance_map_ids": sa.get("entranceMapIds") or [],
            "exit_map_ids": sa.get("exitMapIds") or [],
        })
    subarea_ids = {r["subarea_id"] for r in pool_rows}
    report["counts"]["subareas_with_pools"] = len(pool_rows)
    report["counts"]["spawn_pool_entries"] = sum(len(r["monster_ids"]) for r in pool_rows)
    report["unresolved"]["pool_monster_refs_missing"] = sorted(pool_missing)[:50]

    # ---- map -> subarea ----
    con = sqlite3.connect(f"file:{REPO / 'recon' / 'static' / 'world.db'}?mode=ro", uri=True)
    map_rows = []
    missing_sub = set()
    for mid, x, y, said, outdoor in con.execute(
            "SELECT id, posX, posY, subAreaId, outdoor FROM map_positions"):
        if said not in subarea_ids:
            missing_sub.add(said)
        map_rows.append({"map_id": int(mid), "pos": [x, y], "subarea_id": said,
                         "outdoor": bool(outdoor)})
    report["counts"]["maps_positioned"] = len(map_rows)
    report["unresolved"]["map_positions_subarea_missing"] = sorted(missing_sub)[:50]

    # ---- quest graph (objectives decoded) ----
    obj_names = {}
    for k, v in items(objtypes_raw):
        if isinstance(v, dict):
            obj_names[int(k)] = v.get("nameId")
    steps_raw = load_class("class_QuestSteps.json")
    step_levels = {}
    for k, v in items(steps_raw):
        if isinstance(v, dict):
            step_levels[int(k)] = v.get("optimalLevel")
    qcon = sqlite3.connect(f"file:{REPO / 'recon' / 'static' / 'quest.db'}?mode=ro", uri=True)
    objectives_by_step = defaultdict(list)
    unresolved_types = set()
    monster_obj_total = 0
    monster_obj_resolved = 0
    for oid, step_id, type_id, npc_id, map_id, params_json, replies in qcon.execute(
            "SELECT objective_id, step_id, type_id, npc_id, map_id, parameters_json, expected_reply_ids FROM quest_objectives"):
        if type_id not in obj_names:
            unresolved_types.add(type_id)
        try:
            params = json.loads(params_json or "[]")
        except Exception:
            params = params_json
        obj = {"objective_id": oid, "type_id": type_id, "type_name": obj_names.get(type_id),
               "npc_id": npc_id, "map_id": map_id, "params": params,
               "expected_reply_ids": replies}
        # Types 6/14 (defeat), 12 (souls): params carry monster ids — count resolution.
        if type_id in (6, 12, 14):
            monster_obj_total += 1
            ints = [p for p in params if isinstance(p, int)] if isinstance(params, list) else []
            if any(i in monster_ids for i in ints):
                monster_obj_resolved += 1
                obj["monster_ids_resolved"] = [i for i in ints if i in monster_ids]
        objectives_by_step[step_id].append(obj)
    quest_rows = []
    for qid, name_id, cat, steps_json in qcon.execute(
            "SELECT id, nameId, categoryId, stepIds_json FROM quests"):
        steps = []
        for sid in json.loads(steps_json or "[]"):
            steps.append({"step_id": int(sid), "optimal_level": step_levels.get(int(sid)),
                          "objectives": objectives_by_step.get(sid, [])})
        quest_rows.append({"quest_id": int(qid), "name_id": name_id, "category": cat,
                           "steps": steps})
    report["counts"]["quests"] = len(quest_rows)
    report["counts"]["objectives"] = sum(len(v) for v in objectives_by_step.values())
    report["counts"]["monster_objectives"] = monster_obj_total
    report["counts"]["monster_objectives_resolved"] = monster_obj_resolved
    report["unresolved"]["objective_type_ids_missing_names"] = sorted(unresolved_types)

    # ---- breeds + map graph (dataset_v2 passthrough, reorganized) ----
    breeds = [json.loads(l) for l in (DSV2 / "entities_breeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    maps_dsv2 = [json.loads(l) for l in (DSV2 / "maps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    edges_dsv2 = [json.loads(l) for l in (DSV2 / "edges.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sub_by_map = {r["map_id"]: r["subarea_id"] for r in map_rows}
    map_graph_rows = []
    for m in maps_dsv2:
        mid = m.get("map_id")
        map_graph_rows.append({
            "map_id": mid,
            "subarea_id": sub_by_map.get(mid),
            "neighbours": m.get("neighbours"),
            "flagged_exits": m.get("flagged_exits"),
            "door_interactives": m.get("door_interactives"),
            "walkable_cells": m.get("walkable_cells"),
            "source": m.get("source"),
        })
    report["counts"]["breeds"] = len(breeds)
    report["counts"]["maps_in_dataset_v2"] = len(map_graph_rows)
    report["counts"]["edges_dataset_v2"] = len(edges_dsv2)
    report["counts"]["edges_live_verified"] = sum(1 for e in edges_dsv2 if e.get("verified"))
    in_both = sum(1 for r in map_rows if r["map_id"] in {m.get("map_id") for m in maps_dsv2})
    report["counts"]["map_positions_also_in_dataset_v2"] = in_both

    write_jsonl(OUT / "spawn_pools.jsonl", pool_rows)
    write_jsonl(OUT / "map_subarea.jsonl", map_rows)
    write_jsonl(OUT / "monsters.jsonl", monster_rows)
    write_jsonl(OUT / "spells.jsonl", spell_rows)
    write_jsonl(OUT / "quest_graph.jsonl", quest_rows)
    write_jsonl(OUT / "breeds.jsonl", breeds)
    write_jsonl(OUT / "map_graph.jsonl", map_graph_rows)

    (OUT / "coverage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
