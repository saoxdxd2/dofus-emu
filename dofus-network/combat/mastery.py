"""What has actually been beaten, and what to try next.

Why this exists
---------------
The project's stated goal is an agent that can beat *every* mob and boss. Until
now nothing on disk could answer the two questions that goal implies:

    which targets has this agent actually defeated, and how reliably?
    which target should it attempt next?

`trajectories/fight_outcomes.jsonl` records individual fights, and
`combat/outcome_stats.py` aggregates them into honest win/draw/calibration
numbers -- but only over the fights that happened to occur, with no notion of a
target, a boss, or a denominator. A fight log cannot say "3 of 215 bosses
beaten", because the 212 bosses that were never attempted are not in it.

This module supplies the denominator. It keeps one row per *target* (a monster
or boss from `data/cache/monsters_full.json`), counts decided fights against it,
and classifies it with Wilson intervals rather than raw ratios, because most
rows here live at 0/1, 1/1 or 2/3 where a raw ratio is a lie.

Honesty rules, matching the rest of the combat stack:

* An unresolved fight (`won is None`: a flee, a timeout, a session that died)
  is counted as `unresolved`, never as a win or a loss.
* A target is `mastered` only when it has both enough wins *and* a Wilson lower
  bound at or above `MASTERED_WILSON`. One win out of one is an anecdote, and
  even four wins out of four is only evidence: the interval is what makes the
  label mean something. (Four clean wins is the smallest sample whose Wilson
  lower bound clears 0.5, which is why `MIN_WINS_MASTERED` is 4 and not 3.)
* Every recorded event carries a deterministic `event_id`, so re-ingesting the
  same ledger (or a live hook firing twice for one fight) cannot double count.

Nothing here decides tactics, estimates a fight, or touches the game. It is
arithmetic over outcomes that already happened, plus a curriculum ordering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.file_lock import file_lock
from combat.outcome_stats import wilson_interval

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MONSTERS_PATH = DATA_DIR / "cache" / "monsters_full.json"
DEFAULT_DIR = DATA_DIR / "mastery"

# A target needs repeated, reliable wins before it is called mastered: 4/4 is
# the smallest clean record whose Wilson lower bound (0.510) clears 0.5.
MIN_WINS_MASTERED = 4
MASTERED_WILSON = 0.5

TIERS = ("untried", "unresolved", "beaten", "failing", "mastered")
# Curriculum order: breadth first, then consolidation, then the hard ones.
_TIER_RANK = {"untried": 0, "unresolved": 1, "beaten": 2, "failing": 3, "mastered": 4}

_ACCENTS = str.maketrans({
    "\u00e0": "a", "\u00e1": "a", "\u00e2": "a", "\u00e3": "a", "\u00e4": "a",
    "\u00e5": "a", "\u00e7": "c", "\u00e8": "e", "\u00e9": "e", "\u00ea": "e",
    "\u00eb": "e", "\u00ec": "i", "\u00ed": "i", "\u00ee": "i", "\u00ef": "i",
    "\u00f1": "n", "\u00f2": "o", "\u00f3": "o", "\u00f4": "o", "\u00f5": "o",
    "\u00f6": "o", "\u00f9": "u", "\u00fa": "u", "\u00fb": "u", "\u00fc": "u",
    "\u00fd": "y", "\u00ff": "y",
})
_SPACE_RE = re.compile(r"\s+")


def norm(text: Any) -> str:
    """Case/accent-insensitive key for a monster name."""
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.translate(_ACCENTS)
    return _SPACE_RE.sub(" ", value).strip()


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


class MonsterCatalog:
    """The static monster table, indexed by id and by normalised name."""

    def __init__(self, path: Path = MONSTERS_PATH) -> None:
        self.path = Path(path)
        self.by_id: Dict[int, Dict[str, Any]] = {}
        self.by_name: Dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = []
        rows = raw if isinstance(raw, list) else list(raw.values()) if isinstance(raw, dict) else []
        for row in rows:
            if not isinstance(row, dict):
                continue
            monster_id = _as_int(row.get("id"))
            if monster_id is None:
                continue
            self.by_id[monster_id] = row
            for key in ("name_fr", "name_en", "name_es"):
                name = norm(row.get(key))
                if name:
                    self.by_name.setdefault(name, monster_id)

    def __len__(self) -> int:
        return len(self.by_id)

    def level(self, monster_id: int) -> Optional[float]:
        row = self.by_id.get(monster_id) or {}
        grades = row.get("grades")
        levels = [_as_float(g.get("level")) for g in grades] if isinstance(grades, list) else []
        levels = [x for x in levels if x is not None]
        return min(levels) if levels else None

    def name(self, monster_id: int) -> str:
        row = self.by_id.get(monster_id) or {}
        return str(row.get("name_fr") or row.get("name_en") or "#%d" % monster_id)

    def is_boss(self, monster_id: int) -> bool:
        return bool((self.by_id.get(monster_id) or {}).get("is_boss"))

    def resolve(self, member: Any) -> Optional[int]:
        """Monster id for a fight member: an id, a name, or a member dict."""
        if isinstance(member, dict):
            monster_id = _as_int(member.get("monster_id"))
            if monster_id is not None and monster_id in self.by_id:
                return monster_id
            for key in ("name", "name_fr", "name_en", "monster"):
                name = norm(member.get(key))
                if name and name in self.by_name:
                    return self.by_name[name]
            # An id the cache does not know is still an identity: the fight log
            # recorded it, so refusing to track it would lose real evidence.
            return monster_id
        monster_id = _as_int(member)
        if monster_id is not None:
            return monster_id
        name = norm(member)
        return self.by_name.get(name) if name else None


def tier_of(entry: Dict[str, Any]) -> str:
    """Classify one target row. See the module docstring for the rules."""
    fights = int(entry.get("fights") or 0)
    wins = int(entry.get("wins") or 0)
    losses = int(entry.get("losses") or 0)
    decided = wins + losses
    if fights <= 0:
        return "untried"
    if decided <= 0:
        return "unresolved"
    if wins >= MIN_WINS_MASTERED and wilson_interval(wins, decided)[0] >= MASTERED_WILSON:
        return "mastered"
    return "beaten" if wins > 0 else "failing"


def _event_id(session: str, started_at: Any, fight_id: Any,
             members: Sequence[int], won: Any) -> str:
    key = "|".join([
        str(session or ""),
        "" if started_at is None else "%.3f" % float(started_at),
        "" if fight_id is None else str(fight_id),
        ",".join(str(m) for m in sorted(members)),
        "none" if won is None else ("1" if won else "0"),
    ])
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


class Mastery:
    """Persistent per-target fight record with a curriculum ordering."""

    def __init__(self, root: Optional[Path] = None,
                 catalog: Optional[MonsterCatalog] = None) -> None:
        env = os.environ.get("DOFUS_MASTERY_DIR")
        self.root = Path(root) if root is not None else Path(env) if env else DEFAULT_DIR
        self.state_path = self.root / "state.json"
        self.events_path = self.root / "events.jsonl"
        self.catalog = catalog if catalog is not None else MonsterCatalog()
        self._state: Dict[str, Any] = self._load_state()
        self._seen: Optional[set] = None
        self._seen_mtime: Optional[float] = None

    # -- persistence -----------------------------------------------------

    def _load_state(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("version", 1)
        data.setdefault("targets", {})
        data.setdefault("player_level", None)
        data.setdefault("updated_at", None)
        if not isinstance(data["targets"], dict):
            data["targets"] = {}
        return data

    def _save_state(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._state["updated_at"] = time.time()
        blob = json.dumps(self._state, ensure_ascii=False, indent=1, sort_keys=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(blob, encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _event_ids(self) -> set:
        try:
            mtime = self.events_path.stat().st_mtime
        except OSError:
            self._seen, self._seen_mtime = set(), None
            return self._seen
        if self._seen is None or self._seen_mtime != mtime:
            seen = set()
            try:
                for line in self.events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and row.get("event_id"):
                        seen.add(str(row["event_id"]))
            except OSError:
                pass
            self._seen, self._seen_mtime = seen, mtime
        return self._seen

    # -- recording -------------------------------------------------------

    def record(self, members: Iterable[Any], won: Optional[bool], *,
               session: str = "", fight_id: Any = None, started_at: Any = None,
               hp_loss: Optional[float] = None, player_level: Optional[float] = None,
               source: str = "live", at: Optional[float] = None) -> List[int]:
        """Record one fight against every distinct target in `members`.

        `won` is True, False, or None for an unresolved fight. Returns the
        target ids that were updated; an already-seen event returns [].
        """
        ids: List[int] = []
        for member in members or []:
            monster_id = self.catalog.resolve(member)
            if monster_id is None or monster_id in ids:
                continue
            ids.append(monster_id)
        if not ids:
            return []
        event_id = _event_id(session, started_at, fight_id, ids, won)
        if event_id in self._event_ids():
            return []
        now = time.time() if at is None else float(at)
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.state_path):
            self._state = self._load_state()
            targets = self._state.setdefault("targets", {})
            for monster_id in ids:
                key = str(monster_id)
                entry = targets.setdefault(key, {
                    "monster_id": monster_id,
                    "name": self.catalog.name(monster_id),
                    "is_boss": self.catalog.is_boss(monster_id),
                    "level": self.catalog.level(monster_id),
                    "fights": 0, "wins": 0, "losses": 0, "unresolved": 0,
                })
                entry["fights"] = int(entry.get("fights") or 0) + 1
                if won is True:
                    entry["wins"] = int(entry.get("wins") or 0) + 1
                    entry["last_won_at"] = now
                elif won is False:
                    entry["losses"] = int(entry.get("losses") or 0) + 1
                else:
                    entry["unresolved"] = int(entry.get("unresolved") or 0) + 1
                entry["last_at"] = now
                entry.setdefault("first_at", now)
                if hp_loss is not None:
                    loss = float(hp_loss)
                    best = entry.get("best_hp_loss")
                    entry["best_hp_loss"] = loss if best is None else min(float(best), loss)
                    entry["hp_loss_total"] = float(entry.get("hp_loss_total") or 0.0) + loss
                entry["tier"] = tier_of(entry)
            if player_level is not None:
                self._state["player_level"] = float(player_level)
            self._save_state()
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.events_path):
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "event_id": event_id,
                    "at": now,
                    "session": session,
                    "fight_id": fight_id,
                    "started_at": started_at,
                    "targets": ids,
                    "won": won,
                    "hp_loss": hp_loss,
                    "source": source,
                }, ensure_ascii=False) + "\n")
        self._seen = None
        return ids

    # -- reading ---------------------------------------------------------

    def target(self, member: Any) -> Optional[Dict[str, Any]]:
        monster_id = self.catalog.resolve(member)
        if monster_id is None:
            return None
        entry = self._state.get("targets", {}).get(str(monster_id))
        if entry is None:
            return None
        row = dict(entry)
        row["tier"] = tier_of(row)
        decided = int(row.get("wins") or 0) + int(row.get("losses") or 0)
        row["decided"] = decided
        row["win_rate"] = (float(row.get("wins") or 0) / decided) if decided else None
        row["wilson"] = list(wilson_interval(int(row.get("wins") or 0), decided)) if decided else None
        return row

    def coverage(self) -> Dict[str, Any]:
        """Beaten / mastered counts against the whole catalogue denominator."""
        targets = self._state.get("targets", {})
        tiers = {name: 0 for name in TIERS}
        boss_total = sum(1 for m in self.catalog.by_id if self.catalog.is_boss(m))
        beaten_bosses = mastered_bosses = 0
        for entry in targets.values():
            if not isinstance(entry, dict):
                continue
            name = tier_of(entry)
            tiers[name] = tiers.get(name, 0) + 1
            if entry.get("is_boss"):
                if name in ("beaten", "mastered"):
                    beaten_bosses += 1
                if name == "mastered":
                    mastered_bosses += 1
        return {
            "catalogue": len(self.catalog),
            "bosses": boss_total,
            "tracked": len(targets),
            "untried": len(self.catalog) - len(targets),
            "tiers": tiers,
            "bosses_beaten": beaten_bosses,
            "bosses_mastered": mastered_bosses,
            "player_level": self._state.get("player_level"),
            "updated_at": self._state.get("updated_at"),
        }

    def next_targets(self, *, level: Optional[float] = None, limit: int = 10,
                     margin: float = 10.0, include_bosses: bool = True,
                     include_mastered: bool = False) -> List[Dict[str, Any]]:
        """Curriculum: what to attempt next, easiest and least-proven first.

        `level` is the character's level; targets above `level + margin` are out
        of reach and excluded. Without a level the whole catalogue is eligible.
        """
        if level is None:
            level = _as_float(self._state.get("player_level"))
        targets = self._state.get("targets", {})
        rows: List[Dict[str, Any]] = []
        for monster_id in self.catalog.by_id:
            if not include_bosses and self.catalog.is_boss(monster_id):
                continue
            monster_level = self.catalog.level(monster_id)
            if level is not None and monster_level is not None and monster_level > level + margin:
                continue
            entry = targets.get(str(monster_id)) or {}
            name = tier_of(entry) if entry else "untried"
            if name == "mastered" and not include_mastered:
                continue
            decided = int(entry.get("wins") or 0) + int(entry.get("losses") or 0)
            rows.append({
                "monster_id": monster_id,
                "name": self.catalog.name(monster_id),
                "is_boss": self.catalog.is_boss(monster_id),
                "level": monster_level,
                "tier": name,
                "fights": int(entry.get("fights") or 0),
                "wins": int(entry.get("wins") or 0),
                "losses": int(entry.get("losses") or 0),
                "win_rate": (float(entry.get("wins") or 0) / decided) if decided else None,
            })
        rows.sort(key=lambda row: (
            _TIER_RANK.get(row["tier"], 9),
            row["level"] if row["level"] is not None else 999.0,
            1 if row["is_boss"] else 0,
            row["monster_id"],
        ))
        return rows[:max(0, int(limit))]

    # -- ledger ingest ---------------------------------------------------

    def ingest(self, paths: Optional[Sequence[Path]] = None) -> Dict[str, int]:
        """Fold fight ledgers into the record.

        Pairs each `fight_start` row (which carries the estimated enemy members)
        with its `fight_outcome` row, matched on session + start timestamp, or
        on the fight id when the timestamps are missing. Re-ingesting the same
        file is a no-op because every event carries a deterministic id.
        """
        if paths is None:
            paths = [REPO_ROOT / "trajectories" / "fight_outcomes.jsonl"]
        stats = {"files": 0, "rows": 0, "paired": 0, "recorded": 0, "skipped": 0}
        for path in paths:
            path = Path(path)
            if not path.is_file():
                continue
            stats["files"] += 1
            starts: Dict[Tuple[str, Any], Dict[str, Any]] = {}
            by_fight: Dict[Tuple[str, Any], Dict[str, Any]] = {}
            outcomes: List[Dict[str, Any]] = []
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                stats["rows"] += 1
                kind = row.get("kind")
                if kind == "fight_start":
                    session = str(row.get("session") or "")
                    starts[(session, row.get("at"))] = row
                    if row.get("fight_id") is not None:
                        by_fight[(session, row.get("fight_id"))] = row
                elif kind == "fight_outcome":
                    outcomes.append(row)
            for row in outcomes:
                session = str(row.get("session") or "")
                start = starts.get((session, row.get("started_at")))
                if start is None and row.get("fight_id") is not None:
                    start = by_fight.get((session, row.get("fight_id")))
                if start is None:
                    stats["skipped"] += 1
                    continue
                stats["paired"] += 1
                estimate = start.get("estimate") if isinstance(start.get("estimate"), dict) else {}
                enemies = estimate.get("enemies") if isinstance(estimate.get("enemies"), dict) else {}
                members = enemies.get("members") if isinstance(enemies.get("members"), list) else []
                player = estimate.get("player") if isinstance(estimate.get("player"), dict) else {}
                updated = self.record(
                    members,
                    row.get("won") if isinstance(row.get("won"), bool) else None,
                    session=session,
                    fight_id=row.get("fight_id"),
                    started_at=row.get("started_at") if row.get("started_at") is not None else start.get("at"),
                    hp_loss=_as_float(row.get("hp_loss")),
                    player_level=_as_float(player.get("level")),
                    source="ingest",
                    at=_as_float(row.get("at")),
                )
                stats["recorded"] += 1 if updated else 0
        return stats

    # -- reporting -------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        coverage = self.coverage()
        coverage["next"] = self.next_targets(limit=5)
        return coverage


def _print_status(mastery: Mastery) -> None:
    coverage = mastery.coverage()
    tiers = coverage["tiers"]
    print("targets in catalogue: %d (%d bosses)" % (coverage["catalogue"], coverage["bosses"]))
    print("tracked: %d   untried: %d" % (coverage["tracked"], coverage["untried"]))
    print("tiers: " + ", ".join("%s %d" % (name, tiers.get(name, 0)) for name in TIERS))
    print("bosses beaten: %d/%d   mastered: %d" % (
        coverage["bosses_beaten"], coverage["bosses"], coverage["bosses_mastered"]))
    if coverage.get("player_level") is not None:
        print("player level: %s" % coverage["player_level"])


def _print_next(rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        print("no candidate target")
        return
    for row in rows:
        print("%-8s %-34s lvl %-5s %s  wins %d/%d" % (
            row["tier"], row["name"][:34],
            "?" if row["level"] is None else "%g" % row["level"],
            "boss" if row["is_boss"] else "mob",
            row["wins"], row["fights"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="per-target combat mastery")
    parser.add_argument("--root", default=None, help="state directory")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="coverage summary")
    nxt = sub.add_parser("next", help="curriculum: what to attempt next")
    nxt.add_argument("--level", type=float, default=None)
    nxt.add_argument("--limit", type=int, default=10)
    nxt.add_argument("--margin", type=float, default=10.0)
    nxt.add_argument("--no-bosses", action="store_true")
    nxt.add_argument("--include-mastered", action="store_true")
    ing = sub.add_parser("ingest", help="fold fight ledgers into the record")
    ing.add_argument("paths", nargs="*", default=None)
    rec = sub.add_parser("record", help="record one fight by hand")
    rec.add_argument("--target", action="append", default=[], required=True)
    rec.add_argument("--won", choices=("yes", "no", "unknown"), default="unknown")
    rec.add_argument("--session", default="manual")
    args = parser.parse_args(argv)

    mastery = Mastery(root=Path(args.root) if args.root else None)
    command = args.command or "status"
    if command == "status":
        _print_status(mastery)
        return 0
    if command == "next":
        _print_next(mastery.next_targets(
            level=args.level, limit=args.limit, margin=args.margin,
            include_bosses=not args.no_bosses,
            include_mastered=args.include_mastered))
        return 0
    if command == "ingest":
        paths = [Path(p) for p in args.paths] if args.paths else None
        print(json.dumps(mastery.ingest(paths), sort_keys=True))
        _print_status(mastery)
        return 0
    if command == "record":
        won = {"yes": True, "no": False, "unknown": None}[args.won]
        updated = mastery.record(args.target, won, session=args.session,
                                 started_at=time.time(), source="manual")
        print("updated: %s" % (updated or "nothing (unknown target or duplicate)"))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
