"""Does the agent actually *know* the game it claims to play?

The goal is an agent that holds full knowledge of Dofus Touch and can beat every
mob and boss. "Full knowledge" is a coverage claim, and a coverage claim needs a
denominator and a measurement, otherwise it is a feeling. This tool measures the
parts of that claim that are checkable on disk:

* catalogue     -- how complete `data/cache/monsters_full.json` is (names, grades).
* knowledge db  -- does `data/knowledge/dofus_knowledge.sqlite` carry the same
                   monsters/bosses, and what else it holds (items, npcs, quests).
* alias index   -- what the prompt engine can ground beyond the monster table.
* grounding     -- does "farm <name>" resolve to *that* monster, for every name.
                   A name that resolves to a different monster is worse than one
                   that does not resolve at all: it sends the loop to the wrong fight.
* phrasing      -- do beat/defeat/vaincre/derrotar/besiegen orders parse as farm
                   orders, and does a generic "the boss" ask instead of inventing.
* mastery       -- what has actually been beaten (combat/mastery.py), read-only.

It writes `data/knowledge/coverage_report.json` and prints a summary. It never
mutates game data or the mastery record.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.prompt_engine import (_NAME_WORD_RE, fold, ground_entities,  # noqa: E402
                                 understand)

DATA_DIR = REPO_ROOT / "data"
MONSTERS_PATH = DATA_DIR / "cache" / "monsters_full.json"
KNOWLEDGE_DB = DATA_DIR / "knowledge" / "dofus_knowledge.sqlite"
ALIAS_INDEX = DATA_DIR / "knowledge" / "static_alias_index.json"
REPORT_PATH = DATA_DIR / "knowledge" / "coverage_report.json"

MAX_LISTED = 25

# One probe per language: a kill verb plus a boss that exists in the catalogue.
PHRASE_PROBES = (
    ("defeat Minotoror", "Minotoror"),
    ("beat Hell Mina", "Hell Mina"),
    ("slay the Royal Blueberry Jelly", "Royal Blueberry Jelly"),
    ("vaincre le Minotoror", "Minotoror"),
    ("derrotar al Dragon Cochon", "Dragon Cochon"),
    ("besiege den Minotoror", "Minotoror"),
    ("farm Bouftou Royal", "Bouftou Royal"),
    ("kill the Wa Wabbit", "Wa Wabbit"),
)
GENERIC_PROBES = (
    "kill the boss", "beat the boss", "defeat the boss", "farm the boss",
    "vaincre le boss", "derrotar al jefe", "besiege den boss",
)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rows(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        return [row for row in payload.values() if isinstance(row, dict)]
    return []


def audit_catalogue(path: Path = MONSTERS_PATH) -> Dict[str, Any]:
    rows = _rows(_load_json(path))
    missing_names: List[int] = []
    missing_grades: List[int] = []
    missing_levels: List[int] = []
    bosses = 0
    by_name: Dict[str, set] = {}
    for row in rows:
        monster_id = row.get("id")
        if not (row.get("name_fr") or row.get("name_en")):
            missing_names.append(monster_id)
        if row.get("is_boss"):
            bosses += 1
        for key in ("name_fr", "name_en", "name_es"):
            name = row.get(key)
            if name:
                by_name.setdefault(fold(name), set()).add(monster_id)
        grades = row.get("grades")
        if not isinstance(grades, list) or not grades:
            missing_grades.append(monster_id)
            continue
        if not any(isinstance(g, dict) and g.get("level") is not None for g in grades):
            missing_levels.append(monster_id)
    # A name shared by several monsters is a real limit on what a prompt can
    # identify: "farm Bouftou" cannot say which of the three level bands it
    # means. Execution searches by name, so this costs knowledge precision
    # rather than fights, but it must be visible instead of silently resolved.
    ambiguous = {name: sorted(ids) for name, ids in by_name.items() if len(ids) > 1}
    return {
        "path": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        "monsters": len(rows),
        "bosses": bosses,
        "missing_names": missing_names[:MAX_LISTED],
        "missing_names_count": len(missing_names),
        "missing_grades": missing_grades[:MAX_LISTED],
        "missing_grades_count": len(missing_grades),
        "missing_levels": missing_levels[:MAX_LISTED],
        "missing_levels_count": len(missing_levels),
        "ambiguous_names_count": len(ambiguous),
        "ambiguous_names": [{"name": name, "monster_ids": ids}
                            for name, ids in sorted(ambiguous.items())[:MAX_LISTED]],
    }


def audit_knowledge_db(catalogue_ids: Sequence[int],
                       path: Path = KNOWLEDGE_DB) -> Dict[str, Any]:
    report: Dict[str, Any] = {"path": str(path.relative_to(REPO_ROOT))
                              if path.is_relative_to(REPO_ROOT) else str(path),
                              "present": path.is_file()}
    if not path.is_file():
        return report
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        report["error"] = str(exc)
        return report
    try:
        tables = {row[0] for row in con.execute(
            "select name from sqlite_master where type='table'")}
        counts: Dict[str, int] = {}
        for table in sorted(tables):
            if table.startswith("sqlite_"):
                continue
            try:
                counts[table] = int(con.execute(f"select count(*) from {table}").fetchone()[0])
            except sqlite3.Error:
                continue
        report["tables"] = counts
        if "entities" in tables:
            report["entities_by_kind"] = {
                str(kind): int(n) for kind, n in con.execute(
                    "select kind, count(*) from entities group by kind")}
        if "monsters" in tables:
            db_ids = {int(row[0]) for row in con.execute("select monster_id from monsters")}
            report["monsters"] = len(db_ids)
            report["bosses"] = int(con.execute(
                "select count(*) from monsters where is_boss=1").fetchone()[0])
            catalogue = set(int(x) for x in catalogue_ids)
            missing = sorted(catalogue - db_ids)
            extra = sorted(db_ids - catalogue)
            report["missing_in_db"] = missing[:MAX_LISTED]
            report["missing_in_db_count"] = len(missing)
            report["extra_in_db"] = extra[:MAX_LISTED]
            report["extra_in_db_count"] = len(extra)
    finally:
        con.close()
    return report


def audit_alias_index(path: Path = ALIAS_INDEX) -> Dict[str, Any]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return {"present": False}
    counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
    entities = payload.get("entities") if isinstance(payload.get("entities"), dict) else {}
    return {
        "present": True,
        "built_at": payload.get("built_at"),
        "entities": len(entities),
        "by_kind": counts.get("entities_by_kind") or {},
        "quests": counts.get("quests"),
        "objectives": counts.get("objectives"),
        "placeholders": counts.get("placeholders"),
    }


def audit_grounding(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Every name, checked for the failure that matters: resolving to a monster
    that does not carry that name. A name shared by several monsters (Bouftou
    exists in three level bands) is not a failure -- the prompt cannot choose
    between them -- so those are counted separately, and the resolved id is
    checked against the candidate set. The expensive full-pipeline parse runs on
    the risky subset."""
    by_name: Dict[str, set] = {}
    for row in rows:
        for key in ("name_fr", "name_en", "name_es"):
            name = row.get(key)
            if name:
                by_name.setdefault(fold(name), set()).add(str(row.get("id")))
    checked = 0
    wrong: List[Dict[str, Any]] = []
    ungrounded: List[str] = []
    ambiguous = 0
    for row in rows:
        for key in ("name_fr", "name_en"):
            name = row.get(key)
            if not name:
                continue
            checked += 1
            entities = ground_entities("farm %s" % name)
            monsters = [e for e in entities if e.kind == "monster"]
            if not monsters:
                ungrounded.append(name)
                continue
            candidates = by_name.get(fold(name)) or {str(row.get("id"))}
            if len(candidates) > 1:
                ambiguous += 1
            for entity in monsters:
                if str(entity.id) not in candidates:
                    wrong.append({"asked": name, "resolved": entity.name,
                                  "resolved_id": entity.id,
                                  "candidate_ids": sorted(candidates)})
    risky = 0
    pipeline_misses: List[Dict[str, Any]] = []
    for row in rows:
        for key in ("name_fr", "name_en"):
            name = row.get(key)
            if not name:
                continue
            tokens = _NAME_WORD_RE.findall(fold(name))
            if not (row.get("is_boss") or len(tokens) >= 4
                    or re.search(r"[^\x00-\x7f]", name)):
                continue
            risky += 1
            got = understand("farm %s" % name, allow_llm=False, learner=False)
            mob = got.slots.get("mob")
            if got.intent != "farm" or not mob or fold(mob) != fold(name):
                pipeline_misses.append({"asked": name, "intent": got.intent,
                                        "mob": mob})
    return {
        "names_checked": checked,
        "resolved_to_another_monster": wrong[:MAX_LISTED],
        "resolved_to_another_monster_count": len(wrong),
        "not_grounded": ungrounded[:MAX_LISTED],
        "not_grounded_count": len(ungrounded),
        "ambiguous_name_instances": ambiguous,
        "pipeline_names_checked": risky,
        "pipeline_misses": pipeline_misses[:MAX_LISTED],
        "pipeline_misses_count": len(pipeline_misses),
    }


def audit_phrasing() -> Dict[str, Any]:
    failures: List[Dict[str, Any]] = []
    for text, mob in PHRASE_PROBES:
        got = understand(text, allow_llm=False, learner=False)
        if (got.intent != "farm" or got.slots.get("mob") != mob
                or got.missing_target):
            failures.append({"text": text, "want_mob": mob,
                             "intent": got.intent, "slots": got.slots})
    generic_failures: List[Dict[str, Any]] = []
    for text in GENERIC_PROBES:
        got = understand(text, allow_llm=False, learner=False)
        if got.missing_target != "boss" or "mob" in got.slots or not got.question:
            generic_failures.append({"text": text, "intent": got.intent,
                                     "slots": got.slots,
                                     "missing_target": got.missing_target})
    return {
        "probes": len(PHRASE_PROBES),
        "failures": failures,
        "generic_probes": len(GENERIC_PROBES),
        "generic_failures": generic_failures,
    }


def audit_mastery() -> Dict[str, Any]:
    try:
        from combat.mastery import Mastery
        return Mastery().coverage()
    except Exception as exc:  # noqa: BLE001 - the audit must still report the rest
        return {"error": str(exc)}


def build_report() -> Dict[str, Any]:
    rows = _rows(_load_json(MONSTERS_PATH))
    catalogue = audit_catalogue()
    grounding = audit_grounding(rows)
    phrasing = audit_phrasing()
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "catalogue": catalogue,
        "knowledge_db": audit_knowledge_db([row.get("id") for row in rows
                                            if row.get("id") is not None]),
        "alias_index": audit_alias_index(),
        "prompt_grounding": grounding,
        "prompt_phrasing": phrasing,
        "mastery": audit_mastery(),
    }
    report["summary"] = {
        "monsters": catalogue["monsters"],
        "bosses": catalogue["bosses"],
        "names_checked": grounding["names_checked"],
        "wrong_monster_resolutions": grounding["resolved_to_another_monster_count"],
        "names_not_grounded": grounding["not_grounded_count"],
        "ambiguous_name_instances": grounding.get("ambiguous_name_instances", 0),
        "boss_phrasings_ok": phrasing["probes"] - len(phrasing["failures"]),
        "generic_boss_asks": phrasing["generic_probes"] - len(phrasing["generic_failures"]),
        "bosses_beaten": (report["mastery"] or {}).get("bosses_beaten"),
        "bosses_mastered": (report["mastery"] or {}).get("bosses_mastered"),
    }
    return report


def print_summary(report: Dict[str, Any]) -> None:
    catalogue = report["catalogue"]
    grounding = report["prompt_grounding"]
    phrasing = report["prompt_phrasing"]
    mastery = report.get("mastery") or {}
    print("catalogue: %d monsters, %d bosses (missing names %d, grades %d, "
          "%d names shared by several monsters)" % (
              catalogue["monsters"], catalogue["bosses"],
              catalogue["missing_names_count"], catalogue["missing_grades_count"],
              catalogue.get("ambiguous_names_count", 0)))
    db = report["knowledge_db"]
    if db.get("present"):
        print("knowledge db: %s monsters, %s bosses, missing %s, extra %s" % (
            db.get("monsters"), db.get("bosses"),
            db.get("missing_in_db_count"), db.get("extra_in_db_count")))
    else:
        print("knowledge db: absent")
    print("grounding: %d names checked, %d resolved to another monster, "
          "%d not grounded, %d ambiguous-name instances" % (
              grounding["names_checked"],
              grounding["resolved_to_another_monster_count"],
              grounding["not_grounded_count"],
              grounding.get("ambiguous_name_instances", 0)))
    print("grounding pipeline: %d risky names, %d misses" % (
        grounding["pipeline_names_checked"], grounding["pipeline_misses_count"]))
    print("phrasing: %d/%d boss orders parse, %d/%d generic orders ask" % (
        phrasing["probes"] - len(phrasing["failures"]), phrasing["probes"],
        phrasing["generic_probes"] - len(phrasing["generic_failures"]),
        phrasing["generic_probes"]))
    if mastery.get("catalogue"):
        print("mastery: %d tracked, %d bosses beaten, %d mastered" % (
            mastery.get("tracked", 0), mastery.get("bosses_beaten", 0),
            mastery.get("bosses_mastered", 0)))
    elif mastery.get("error"):
        print("mastery: unavailable (%s)" % mastery["error"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    from agent.jsonio import utf8_console
    utf8_console()
    parser = argparse.ArgumentParser(description="game knowledge coverage audit")
    parser.add_argument("--out", default=str(REPORT_PATH), help="report path")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--quiet", action="store_true", help="do not print a summary")
    args = parser.parse_args(argv)

    report = build_report()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True),
                   encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    elif not args.quiet:
        print_summary(report)
        print("report written to %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
