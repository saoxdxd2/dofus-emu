"""Validate a live_fights-format fight capture before parity/matcher use.

A capture is the JSON the bridge writes per fight (see
``data/game_graph/live_fights*/fight_*.json`` and the loader in
``tools/sim_parity_batch.py``): top-level ``fight_id``/``map_id``/
``spells``/``polls``/``battle_log``/``won``, where ``polls`` are
``fight.state`` snapshots carrying ``fighters[]`` and ``battle_log`` is
the cumulative ring of game-action rows the parity replay consumes.

Checks, per file:

* required top-level keys present (``won`` may be ``None`` -- several
  recorded captures never learned the outcome -- but a missing ``won``
  key is a warning);
* every ``fighters[]`` row across all polls publishes ``name``/``id``/
  ``cell``/``hp`` (counts per field; ``id``/``cell``/``hp`` absent on
  *every* row is a failure -- replay cannot place or track the actor);
* ``battle_log`` cast events parse: rows of type
  ``GameActionFightSpellCastMessage`` are run through
  ``combat.live_data._actions_from_log`` (imported lazily, never
  duplicated here) and a cast counts as parsed when the parser row
  carries an intable ``spell_id`` and a ``source_id``. When
  ``live_data`` is not importable the same field shape is checked
  directly on the raw rows;
* spawn-snapshot completeness for the monster matcher
  (``combat.encounter.monster_match`` / ``live_adapter._identity_profile``):
  for each distinct enemy, at its first sighting, ``max_hp``, ``level``,
  ``res`` (``resist_percent``/``resist_fixed``/``res``/...), ``ap``
  (``max_ap``/``ap_max``/``action_points``/``ap``) and ``mp``
  (``max_mp``/``mp_max``/``movement_points``/``mp``) must be present
  (positive numbers; resists = any numeric slot). Missing-field counts
  are reported per field. Old-format captures (``live_fights/``) publish
  none of the maxima -- the matcher falls back to ``spawn_hp`` = first
  hp and the static grade -- so those are warnings, not failures;
* ``spells[]`` presence rate: distinct fighters (and distinct enemies)
  that publish a non-empty ``spells``/``spell_ids`` in at least one
  poll, plus the well-formedness of the top-level player ``spells[]``.

Severity: FAIL = unusable for parity/matcher (unreadable/invalid JSON,
missing required top-level keys, empty/misshapen ``polls`` or
``battle_log``, no poll with fighters, no enemy ever seen, all casts
unparseable, fighters never publishing ``id``/``cell``/``hp``);
WARN = usable with caveats (partial missing fighter fields, some
unparseable casts, spawn fields missing, spellbook absent for some
actor, empty ``spells[]``, no casts in the log). Exit status is 0 iff
no file FAILs (WARN is ok).

Usage::

    cd dofus-network
    python3 tools/validate_capture.py data/game_graph/live_fights2/fight_3737.json [...]
    python3 tools/validate_capture.py --validate-dir data/game_graph/live_fights2

Hermetic: stdlib only at import time; ``combat.live_data`` is imported
lazily inside the cast check and pulls in neither jax nor numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_TOP_KEYS = ("fight_id", "map_id", "spells", "polls", "battle_log")
FIGHTER_REQUIRED_FIELDS = ("name", "id", "cell", "hp")
# id/cell/hp absent on every fighter row makes the capture unreplayable;
# name is matcher-optional, so its absence stays a warning.
FIGHTER_FATAL_FIELDS = ("id", "cell", "hp")
SPAWN_FIELDS = ("max_hp", "level", "res", "ap", "mp")

_AP_ALIASES = ("max_ap", "ap_max", "action_points", "ap")
_MP_ALIASES = ("max_mp", "mp_max", "movement_points", "mp")
_MAX_HP_ALIASES = ("max_hp", "life_points")
_RES_KEYS = ("resist_percent", "resist_fixed", "resists", "res", "resist")

CAST_TYPE = "GameActionFightSpellCastMessage"

_LIVE_DATA_CACHE: Optional[Tuple[Any, Any, Any]] = None


def _load_live_data() -> Tuple[Any, Any, Any]:
    """Lazily import ``(cast_parser, cast_type, spell_descriptor)``.

    Imported here, not at module import, so ``--help``/imports stay
    stdlib-only and jax-free, and so a missing ``live_data`` degrades
    to the structural fallback instead of crashing the validator.
    """
    global _LIVE_DATA_CACHE
    if _LIVE_DATA_CACHE is not None:
        return _LIVE_DATA_CACHE
    result: Tuple[Any, Any, Any] = (None, CAST_TYPE, None)
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import importlib

        module = importlib.import_module("combat.live_data")
        result = (
            getattr(module, "_actions_from_log", None),
            getattr(module, "CAST_TYPE", CAST_TYPE),
            getattr(module, "_spell_descriptor", None),
        )
    except Exception:  # noqa: BLE001 - fall back to structural cast check
        result = (None, CAST_TYPE, None)
    _LIVE_DATA_CACHE = result
    return result


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive(value: Any) -> bool:
    number = _number(value)
    return number is not None and number > 0


def _any_positive(fighter: Dict[str, Any], keys: Tuple[str, ...]) -> bool:
    return any(_positive(fighter.get(key)) for key in keys)


def _res_present(fighter: Dict[str, Any]) -> bool:
    for key in _RES_KEYS:
        value = fighter.get(key)
        if isinstance(value, dict):
            if any(_number(item) is not None for item in value.values()):
                return True
        elif isinstance(value, (list, tuple)):
            if any(_number(item) is not None for item in value):
                return True
        elif _number(value) is not None:
            return True
    return any(
        _number(value) is not None
        for key, value in fighter.items()
        if key.endswith("_res")
    )


def _spawn_missing(fighter: Dict[str, Any]) -> Dict[str, int]:
    return {
        "max_hp": 0 if _any_positive(fighter, _MAX_HP_ALIASES) else 1,
        "level": 0 if _positive(fighter.get("level")) else 1,
        "res": 0 if _res_present(fighter) else 1,
        "ap": 0 if _any_positive(fighter, _AP_ALIASES) else 1,
        "mp": 0 if _any_positive(fighter, _MP_ALIASES) else 1,
    }


def _field_present(fighter: Dict[str, Any], field: str) -> bool:
    if field == "name":
        value = fighter.get("name")
        return value is not None and str(value).strip() != ""
    if field == "hp":
        return _number(fighter.get("hp")) is not None
    if field == "cell":
        return _number(fighter.get("cell")) is not None
    # id: 0/negative ids are real (enemies are -1, -2, ...); only
    # absent/None/empty-string counts as missing.
    value = fighter.get("id")
    return value is not None and value != ""


def _is_enemy(fighter: Dict[str, Any]) -> bool:
    team = fighter.get("team")
    if team is not None:
        return str(team) == "enemy"
    if fighter.get("is_monster"):
        return True
    if fighter.get("is_me") is not None:
        return not fighter.get("is_me")
    return False


def _fighter_key(fighter: Dict[str, Any], fallback: int) -> Any:
    if _field_present(fighter, "id"):
        return fighter.get("id")
    name = fighter.get("name")
    if name is not None and str(name).strip() != "":
        return "name:%s" % name
    return "row:%d" % fallback


def _entry_has_spells(fighter: Dict[str, Any]) -> bool:
    spells = fighter.get("spells")
    if isinstance(spells, (list, tuple)) and spells:
        return any(
            entry is not None and entry != "" for entry in spells)
    spell_ids = fighter.get("spell_ids")
    if isinstance(spell_ids, (list, tuple)) and spell_ids:
        return any(entry is not None for entry in spell_ids)
    return False


def _spell_entry_ok(entry: Any) -> bool:
    # Structural presence: a dict carrying an id key (id 0 is the "
    # Alderman/fighter weapon row in real captures, so 0 is present,
    # not missing -- ``live_data._spell_descriptor`` rejects it as a
    # descriptor and that count is reported separately, not warned on).
    return (
        isinstance(entry, dict)
        and entry.get("id") is not None
        and entry.get("id") != ""
    )


def _empty_counts() -> Dict[str, Any]:
    return {
        "polls": 0,
        "polls_with_fighters": 0,
        "fighter_rows": 0,
        "fighter_missing": {f: 0 for f in FIGHTER_REQUIRED_FIELDS},
        "malformed_polls": 0,
        "malformed_fighters": 0,
        "unique_fighters": 0,
        "unique_enemies": 0,
        "enemies_spawn": 0,
        "spawn_missing": {f: 0 for f in SPAWN_FIELDS},
        "battle_log_rows": 0,
        "malformed_log_rows": 0,
        "cast_events": 0,
        "casts_parsed": 0,
        "casts_unparseable": 0,
        "casts_by_actor": {},
        "spells_top_level": 0,
        "spells_ok": 0,
        "spells_descriptor_ok": None,
        "fighters_with_spells": 0,
        "enemies_with_spells": 0,
    }


def _result(label: str, counts: Dict[str, Any], errors: List[str],
            warnings: List[str]) -> Dict[str, Any]:
    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    fighters = counts["unique_fighters"]
    enemies = counts["unique_enemies"]
    top = counts["spells_top_level"]
    return {
        "path": label,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "counts": counts,
        "spells_presence_rate": (
            round(counts["fighters_with_spells"] / fighters, 4)
            if fighters else None),
        "enemy_spells_presence_rate": (
            round(counts["enemies_with_spells"] / enemies, 4)
            if enemies else None),
        "top_spells_rate": (
            round(counts["spells_ok"] / top, 4) if top else None),
        "cast_parser": None,
    }


def _parse_casts(battle_log: List[Any], result: Dict[str, Any],
                 counts: Dict[str, Any]) -> None:
    """Fill cast counts via ``live_data`` (lazy), or the structural shape."""
    parser, cast_type, _descriptor = _load_live_data()
    raw_casts = [
        row for row in battle_log
        if isinstance(row, dict) and row.get("type") == cast_type
    ]
    counts["cast_events"] = len(raw_casts)
    parsed_rows: List[Dict[str, Any]] = []
    mode = "structural"
    if parser is not None:
        try:
            parsed_rows = list(parser(battle_log) or [])
            mode = "combat.live_data._actions_from_log"
        except Exception:  # noqa: BLE001 - structural fallback below
            parsed_rows = []
            mode = "structural(fallback after live_data error)"
    result["cast_parser"] = mode
    by_actor: Dict[str, int] = {}
    parsed_ok = 0
    if parser is not None and mode.startswith("combat."):
        for row in parsed_rows:
            if not isinstance(row, dict):
                continue
            spell = row.get("spell_id")
            source = row.get("source_id")
            if (source is None or spell is None
                    or isinstance(spell, bool)
                    or _number(spell) is None):
                continue
            parsed_ok += 1
            by_actor[str(source)] = by_actor.get(str(source), 0) + 1
    else:
        for row in raw_casts:
            spell = row.get("spell_id", row.get("spell"))
            source = row.get("source_id", row.get("source"))
            if (source is None or spell is None
                    or isinstance(spell, bool)
                    or _number(spell) is None):
                continue
            parsed_ok += 1
            by_actor[str(source)] = by_actor.get(str(source), 0) + 1
    counts["casts_parsed"] = parsed_ok
    counts["casts_by_actor"] = by_actor
    counts["casts_unparseable"] = max(
        0, counts["cast_events"] - parsed_ok)


def validate_capture_dict(data: Any, label: str = "") -> Dict[str, Any]:
    """Validate one decoded capture. Never raises on bad shapes."""
    counts = _empty_counts()
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(data, dict):
        errors.append("top-level JSON value is not an object")
        return _result(label, counts, errors, warnings)

    missing_top = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing_top:
        errors.append(
            "missing top-level keys: %s" % ",".join(missing_top))
    if "won" not in data:
        warnings.append("missing optional top-level key: won")

    polls = data.get("polls")
    battle_log = data.get("battle_log")
    spells = data.get("spells")
    if "polls" in data and not isinstance(polls, list):
        errors.append("polls is not a list")
        polls = []
    if "battle_log" in data and not isinstance(battle_log, list):
        errors.append("battle_log is not a list")
        battle_log = []
    if "spells" in data and not isinstance(spells, list):
        errors.append("spells is not a list")
        spells = []
    if not isinstance(polls, list):
        polls = []
    if not isinstance(battle_log, list):
        battle_log = []
    if not isinstance(spells, list):
        spells = []

    counts["polls"] = len(polls)
    if isinstance(data.get("polls"), list) and not polls:
        errors.append("polls is empty")

    # ---- fighters over all polls ------------------------------------
    seen: Dict[Any, Dict[str, Any]] = {}
    fallback_index = 0
    for poll in polls:
        if not isinstance(poll, dict):
            counts["malformed_polls"] += 1
            continue
        fighters = poll.get("fighters")
        if fighters is None:
            continue
        if not isinstance(fighters, list):
            counts["malformed_polls"] += 1
            continue
        if fighters:
            counts["polls_with_fighters"] += 1
        for fighter in fighters:
            fallback_index += 1
            if not isinstance(fighter, dict):
                counts["malformed_fighters"] += 1
                continue
            counts["fighter_rows"] += 1
            for field in FIGHTER_REQUIRED_FIELDS:
                if not _field_present(fighter, field):
                    counts["fighter_missing"][field] += 1
            key = _fighter_key(fighter, fallback_index)
            slot = seen.get(key)
            if slot is None:
                slot = {"spawn": fighter, "ever_enemy": False,
                        "ever_spells": False}
                seen[key] = slot
            slot["ever_enemy"] = slot["ever_enemy"] or _is_enemy(fighter)
            slot["ever_spells"] = (
                slot["ever_spells"] or _entry_has_spells(fighter))

    counts["unique_fighters"] = len(seen)
    counts["fighters_with_spells"] = sum(
        1 for slot in seen.values() if slot["ever_spells"])
    enemy_slots = [s for s in seen.values() if s["ever_enemy"]]
    counts["unique_enemies"] = len(enemy_slots)
    counts["enemies_with_spells"] = sum(
        1 for slot in enemy_slots if slot["ever_spells"])
    counts["enemies_spawn"] = len(enemy_slots)
    for field in SPAWN_FIELDS:
        counts["spawn_missing"][field] = sum(
            _spawn_missing(slot["spawn"])[field] for slot in enemy_slots)

    if counts["polls_with_fighters"] == 0 and polls:
        errors.append("no poll contains fighters[] (no spawn snapshot)")
    if counts["fighter_rows"] > 0 and counts["unique_enemies"] == 0:
        errors.append("no enemy fighter in any poll")
    if counts["malformed_polls"]:
        warnings.append(
            "%d poll(s) malformed (not an object / fighters not a list)"
            % counts["malformed_polls"])
    if counts["malformed_fighters"]:
        warnings.append(
            "%d fighter row(s) are not objects"
            % counts["malformed_fighters"])
    rows = counts["fighter_rows"]
    for field in FIGHTER_FATAL_FIELDS:
        if rows and counts["fighter_missing"][field] == rows:
            errors.append(
                "fighters[] never publish %s (%d/%d rows missing)"
                % (field, rows, rows))
    if any(counts["fighter_missing"].values()):
        warnings.append(
            "fighter rows missing fields: %s" % ", ".join(
                "%s=%d" % (f, counts["fighter_missing"][f])
                for f in FIGHTER_REQUIRED_FIELDS
                if counts["fighter_missing"][f]))
    if enemy_slots and any(counts["spawn_missing"].values()):
        warnings.append(
            "spawn snapshot missing per enemy first sighting: %s "
            "(%d enemies)" % (", ".join(
                "%s=%d" % (f, counts["spawn_missing"][f])
                for f in SPAWN_FIELDS if counts["spawn_missing"][f]),
                len(enemy_slots)))
    if enemy_slots and counts["enemies_with_spells"] < len(enemy_slots):
        warnings.append(
            "enemy spells[] present for %d/%d enemies"
            % (counts["enemies_with_spells"], len(enemy_slots)))

    # ---- top-level spells -------------------------------------------
    counts["spells_top_level"] = len(spells)
    counts["spells_ok"] = sum(1 for entry in spells if _spell_entry_ok(entry))
    _parser, _cast_type, descriptor = _load_live_data()
    if descriptor is not None:
        try:
            counts["spells_descriptor_ok"] = sum(
                1 for entry in spells if descriptor(entry) is not None)
        except Exception:  # noqa: BLE001 - count stays informational
            counts["spells_descriptor_ok"] = None
    if isinstance(data.get("spells"), list) and not spells:
        warnings.append("top-level spells[] is empty")
    elif spells and counts["spells_ok"] < len(spells):
        warnings.append(
            "top-level spells[] malformed entries: %d/%d have no id"
            % (len(spells) - counts["spells_ok"], len(spells)))

    # ---- battle_log casts --------------------------------------------
    counts["battle_log_rows"] = len(battle_log)
    counts["malformed_log_rows"] = sum(
        1 for row in battle_log if not isinstance(row, dict))
    if counts["malformed_log_rows"]:
        warnings.append(
            "%d battle_log row(s) are not objects"
            % counts["malformed_log_rows"])
    result = _result(label, counts, errors, warnings)
    _parse_casts(battle_log, result, counts)
    if isinstance(data.get("battle_log"), list) and not battle_log:
        warnings.append("battle_log is empty")
    elif battle_log and counts["cast_events"] == 0:
        warnings.append(
            "battle_log has no %s events" % CAST_TYPE)
    if counts["cast_events"] and counts["casts_unparseable"]:
        message = (
            "%d/%d cast events unparseable"
            % (counts["casts_unparseable"], counts["cast_events"]))
        if counts["casts_parsed"] == 0:
            errors.append(message + " (no cast survived parsing)")
        else:
            warnings.append(message)
    result["errors"] = errors
    result["warnings"] = warnings
    result["status"] = "FAIL" if errors else (
        "WARN" if warnings else "PASS")
    return result


def validate_capture_file(path: Any) -> Dict[str, Any]:
    """Validate one capture file; unreadable/invalid JSON is a FAIL."""
    label = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        result = _result(label, _empty_counts(),
                         ["unreadable capture: %s" % exc], [])
        return result
    try:
        data = json.loads(text)
    except ValueError as exc:
        return _result(label, _empty_counts(),
                       ["invalid JSON: %s" % exc], [])
    return validate_capture_dict(data, label)


def _fail_result(label: str, message: str) -> Dict[str, Any]:
    return _result(label, _empty_counts(), [message], [])


def _format_result(result: Dict[str, Any]) -> str:
    counts = result["counts"]
    spawn = counts["spawn_missing"]
    line = (
        "%s: %s polls=%d with_fighters=%d fighter_rows=%d "
        "unique=%d/%d(enemies) casts=%d/%d unparseable=%d "
        "spawn_missing={max_hp:%d,level:%d,res:%d,ap:%d,mp:%d} "
        "enemy_spells=%d/%d top_spells=%d/%d"
        % (
            result["path"], result["status"],
            counts["polls"], counts["polls_with_fighters"],
            counts["fighter_rows"],
            counts["unique_fighters"], counts["unique_enemies"],
            counts["casts_parsed"], counts["cast_events"],
            counts["casts_unparseable"],
            spawn["max_hp"], spawn["level"], spawn["res"],
            spawn["ap"], spawn["mp"],
            counts["enemies_with_spells"], counts["unique_enemies"],
            counts["spells_ok"], counts["spells_top_level"],
        ))
    lines = [line]
    for error in result["errors"]:
        lines.append("  ERROR %s" % error)
    for warning in result["warnings"]:
        lines.append("  WARN %s" % warning)
    return "\n".join(lines)


def _dir_captures(directory: Path) -> List[Path]:
    fights = sorted(directory.glob("fight_*.json"))
    return fights if fights else sorted(directory.glob("*.json"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate live_fights-format capture files.")
    parser.add_argument("captures", nargs="*",
                        help="capture JSON file(s) to validate")
    parser.add_argument("--validate-dir", action="append", default=[],
                        metavar="DIR",
                        help="validate every fight_*.json in DIR "
                             "(repeatable); prints a summary")
    parser.add_argument("--json", action="store_true",
                        help="emit results as a JSON array")
    args = parser.parse_args(argv)

    paths: List[Path] = [Path(p) for p in args.captures]
    results: List[Dict[str, Any]] = []
    using_dir = bool(args.validate_dir)
    for raw_dir in args.validate_dir:
        directory = Path(raw_dir)
        if not directory.is_dir():
            results.append(_fail_result(
                str(directory), "validate-dir is not a directory"))
            continue
        found = _dir_captures(directory)
        if not found:
            results.append(_fail_result(
                str(directory), "no capture JSON files in directory"))
            continue
        paths.extend(found)
    if not paths and not results:
        parser.print_usage(sys.stderr)
        print("validate_capture: no captures given "
              "(positional files and/or --validate-dir required)",
              file=sys.stderr)
        return 2
    for path in paths:
        results.append(validate_capture_file(path))

    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        for result in results:
            print(_format_result(result))
        if using_dir or len(results) > 1:
            tally = {"PASS": 0, "WARN": 0, "FAIL": 0}
            for result in results:
                tally[result["status"]] += 1
            print("summary: files=%d PASS=%d WARN=%d FAIL=%d"
                  % (len(results), tally["PASS"], tally["WARN"],
                     tally["FAIL"]))
    return 0 if all(r["status"] != "FAIL" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
