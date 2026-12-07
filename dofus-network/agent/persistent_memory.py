"""Durable memory: what already failed here, and what already worked here.

`agent.action_memory` answers this for one episode and then forgets. That is the right
scope for a veto -- a dead end on this map for this objective should not outlive the
attempt -- but it is the wrong scope for a *solution*. When the agent works out how to
get past something, throwing that away means solving it again on the next run, which is
exactly the cost this module exists to remove.

Two stores, with deliberately different lifetimes:

  * dead ends  -- bounded, decayed, and keyed by context. A failure recorded in one
    session still vetoes the same call next session, because a wall does not stop being
    a wall. This is what turns `action_memory`'s 53% same-episode repeat rate into a
    cross-session guarantee.
  * solutions  -- keyed by context, recording the call that advanced it and how often.
    `best_solution` returns the most-proven one, so a situation the agent has already
    solved is answered from memory instead of from the model.

What this deliberately does not do: decide. It has no policy, no ranking beyond "worked
most often", and no notion of which tool is appropriate. It answers two questions --
has this exact call already failed here, and what has worked here before -- and the
caller decides what to do with them. A memory that starts deciding is a second planner
with no evaluation behind it.

Persistence is atomic (write a temp file, then replace). Each writer also reloads the
latest file under an OS lock and applies its pending observations, so two client loops
cannot replace each other's learning with their own older snapshots.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.action_memory import (
    FAIL_VERDICTS, SOLUTION_ARG_KEYS, ActionMemory, call_signature, context_signature,
    label_call,
)
from agent.file_lock import file_lock as _file_lock
from agent.paths import app_data_root

DEFAULT_PATH = app_data_root() / "learned_memory.json"

# A context is (objective id, objective type, step id, map id). Serialised as a joined
# string because JSON object keys must be strings, and a tuple would round-trip as a
# list that no longer hashes the same way.
_SEP = "\x1f"


def context_key(context: Optional[Tuple]) -> str:
    if context is None:
        return ""
    return _SEP.join("" if part is None else str(part) for part in context)


class PersistentMemory(ActionMemory):
    """`ActionMemory` plus a cross-session record of dead ends and solutions."""

    MAX_CONTEXTS = 4096
    MAX_SOLUTIONS_PER_CONTEXT = 16

    def __init__(self, path: Optional[Path] = None) -> None:
        super().__init__()
        self.path = Path(path) if path is not None else DEFAULT_PATH
        # context_key -> {call_sig: {"tool","args","wins","last"}}
        self._solutions: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # context_key -> {call_sig: {"tool","args","count","last"}}
        self._dead: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._evidence_outcomes: Dict[str, Dict[str, Any]] = {}
        self._mutex = threading.RLock()
        self._pending: List[Dict[str, Any]] = []
        self._dirty = False
        self.loaded_from: Optional[str] = None
        self._load()

    # -- persistence -------------------------------------------------------

    def _load(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        try:
            doc = json.loads(raw)
        except ValueError:
            # A corrupt file is treated as empty rather than fatal: the loop must start.
            # The rename below means this should only ever be a hand-edited file.
            return
        if not isinstance(doc, dict):
            return
        self._solutions = doc.get("solutions") or {}
        self._dead = doc.get("dead") or {}
        outcomes = doc.get("evidence_outcomes") or {}
        if isinstance(outcomes, dict):
            self._evidence_outcomes = {
                k: v for k, v in list(outcomes.items())[-64:]
                if isinstance(v, dict) and isinstance(v.get("context"), list)
                and isinstance(v.get("args"), dict) and type(v.get("revision")) is int
                and v.get("verdict") in (None, "advanced", "failed")}
        self.loaded_from = str(self.path)

    def save(self, path: Optional[Path] = None) -> Optional[Path]:
        """Merge pending operations and write atomically; return None on I/O failure.

        Observations from different writers are committed in save order. Revisions
        still use their action id and revision number, so a stale revision cannot
        undo a newer one. A failed write keeps the pending operations for retry.
        An explicit different path remains a snapshot export; it does not consume
        updates still owed to this object's primary file.
        """
        target = Path(path) if path is not None else self.path
        with self._mutex:
            try:
                storage = target.resolve()
                is_primary = storage == self.path.resolve()
                storage.parent.mkdir(parents=True, exist_ok=True)
                with _file_lock(storage):
                    merged = PersistentMemory(storage)
                    if not is_primary or merged.loaded_from is None:
                        # A new/corrupt file has no usable baseline. Preserve what
                        # this object already knows (including pending changes).
                        merged._solutions = deepcopy(self._solutions)
                        merged._dead = deepcopy(self._dead)
                        merged._evidence_outcomes = deepcopy(self._evidence_outcomes)
                    else:
                        for operation in self._pending:
                            if operation["kind"] == "observe":
                                merged._observe(
                                    operation["context"], operation["tool"],
                                    operation["args"], operation["verdict"], operation["at"])
                            else:
                                merged._replace_outcome(operation["revision"], operation["at"])
                    merged._bound()
                    merged._write_atomic(storage)
                    if is_primary:
                        # No fallible I/O follows the commit. Mark these operations
                        # committed before releasing the file lock, even if unlock
                        # itself reports an error.
                        self._solutions = merged._solutions
                        self._dead = merged._dead
                        self._evidence_outcomes = merged._evidence_outcomes
                        self._pending.clear()
                        self._dirty = False
                        self.loaded_from = str(self.path)
                return target
            except OSError:
                return None

    def _write_atomic(self, target: Path) -> None:
        self._write_snapshot(target, {
            "version": 1,
            "saved_at": round(time.time(), 3),
            "solutions": self._solutions,
            "dead": self._dead,
            "evidence_outcomes": self._evidence_outcomes,
        })

    @staticmethod
    def _write_snapshot(target: Path, doc: dict) -> None:
        temporary = None
        try:
            handle = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=str(target.parent),
                prefix=target.name + ".", suffix=".tmp", delete=False)
            temporary = handle.name
            try:
                json.dump(doc, handle, indent=1, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(handle.name, str(target))
            temporary = None
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    # -- recording ---------------------------------------------------------

    def observe(self, context: Optional[Tuple], tool: str,
                args: Optional[Dict[str, Any]], verdict: str) -> None:
        """Record one outcome in both the episode store and the durable one."""
        with self._mutex:
            now = round(time.time(), 3)
            arguments = deepcopy(args or {})
            self._observe(context, tool, arguments, verdict, now)
            if verdict == "advanced" or verdict in FAIL_VERDICTS:
                self._pending.append({
                    "kind": "observe", "context": context, "tool": tool,
                    "args": arguments, "verdict": verdict, "at": now,
                })

    def _observe(self, context: Optional[Tuple], tool: str,
                 args: Optional[Dict[str, Any]], verdict: str, now: float) -> None:
        """Apply one observation without journaling it again during a merge."""
        super().observe(context, tool, args, verdict)
        key = context_key(context)
        sig = call_signature(tool, args)
        if verdict == "advanced":
            bucket = self._solutions.setdefault(key, {})
            row = bucket.get(sig) or {"tool": tool, "args": dict(args or {}),
                                      "wins": 0, "last": 0.0}
            row["wins"] = int(row.get("wins", 0)) + 1
            row["last"] = now
            bucket[sig] = row
            if len(bucket) > self.MAX_SOLUTIONS_PER_CONTEXT:
                # Keep the most-proven solutions; a context that has accumulated this
                # many is one where the winner is clear.
                worst = min(bucket, key=lambda s: bucket[s].get("wins", 0))
                bucket.pop(worst, None)
            # A call that worked is no longer a dead end here.
            self._dead.get(key, {}).pop(sig, None)
            if not self._dead.get(key):
                self._dead.pop(key, None)
            self._dirty = True
            return
        if verdict in FAIL_VERDICTS:
            bucket = self._dead.setdefault(key, {})
            row = bucket.get(sig) or {"tool": tool, "args": dict(args or {}),
                                      "count": 0, "last": 0.0}
            row["count"] = int(row.get("count", 0)) + 1
            row["last"] = now
            bucket[sig] = row
            self._dirty = True

    def replace_outcome(self, revision: Dict[str, Any]) -> bool:
        with self._mutex:
            revision = deepcopy(revision)
            now = round(time.time(), 3)
            if not self._replace_outcome(revision, now):
                return False
            self._pending.append({"kind": "revision", "revision": revision, "at": now})
            return True

    def _replace_outcome(self, revision: Dict[str, Any], now: float) -> bool:
        action_id = revision["action_id"]
        previous = self._evidence_outcomes.get(action_id)
        identity = (revision["context"], revision["tool"], revision["args"])
        if previous is not None:
            if (previous["context"], previous["tool"], previous["args"]) != identity:
                raise ValueError("an outcome id cannot change identity")
            if revision["revision"] <= previous["revision"]:
                return False
        self._evidence_outcomes[action_id] = {
            "context": list(revision["context"]), "tool": revision["tool"],
            "args": dict(revision["args"]), "revision": revision["revision"],
            "verdict": revision["verdict"] if revision["status"] == "confirmed" else None,
            "order": revision["order"],
        }
        while len(self._evidence_outcomes) > 64:
            key = min(self._evidence_outcomes, key=lambda k: self._evidence_outcomes[k]["order"])
            row = self._evidence_outcomes.pop(key)
            if row["verdict"] is not None:
                # This is part of applying the revision, not a second observation
                # to replay independently when the writer later saves.
                self._observe(tuple(row["context"]), row["tool"], row["args"], row["verdict"], now)
        self._dirty = True
        return True

    def _outcomes(self, context: Optional[Tuple]) -> List[Dict[str, Any]]:
        return sorted((row for row in self._evidence_outcomes.values()
                       if tuple(row["context"]) == tuple(context or ())), key=lambda row: row["order"])

    # -- querying ----------------------------------------------------------

    def failure_count(self, context: Optional[Tuple], tool: str,
                      args: Optional[Dict[str, Any]]) -> int:
        """How many times this exact call has failed here, across every session.

        The count, not the boolean, is what a pre-dispatch veto needs: one failure
        can be a race, two in the same context is a wall. `known_failure` is the same
        question asked coarsely, kept because the replay filter only wants "is this
        row still dead".
        """
        key = context_key(context)
        row = (self._dead.get(key) or {}).get(call_signature(tool, args)) or {}
        count = int(row.get("count", 0) or 0)
        sig = call_signature(tool, args)
        for outcome in self._outcomes(context):
            if call_signature(outcome["tool"], outcome["args"]) == sig:
                if outcome["verdict"] == "advanced":
                    count = 0
                elif outcome["verdict"] == "failed":
                    count += 1
        return count

    def known_failure(self, context: Optional[Tuple], tool: str,
                      args: Optional[Dict[str, Any]]) -> bool:
        """Has this exact call already failed here, in any session?"""
        return self.failure_count(context, tool, args) > 0

    def solutions(self, context: Optional[Tuple],
                  limit: int = 8) -> List[Dict[str, Any]]:
        """Every call that has advanced this context, most-proven first."""
        bucket = {sig: dict(row) for sig, row in (self._solutions.get(context_key(context)) or {}).items()}
        for outcome in self._outcomes(context):
            if outcome["verdict"] != "advanced":
                continue
            sig = call_signature(outcome["tool"], outcome["args"])
            row = bucket.setdefault(sig, {"tool": outcome["tool"], "args": outcome["args"], "wins": 0})
            row["wins"] += 1
        ranked = sorted(bucket.items(),
                        key=lambda kv: (-int(kv[1].get("wins", 0)),
                                        -float(kv[1].get("last", 0.0))))
        return [{"tool": row.get("tool"), "args": dict(row.get("args") or {}),
                 "wins": int(row.get("wins", 0)), "signature": sig}
                for sig, row in ranked[:limit]]

    def best_solution(self, context: Optional[Tuple]) -> Optional[Dict[str, Any]]:
        """The call that has advanced this context most often, if any."""
        ranked = self.solutions(context, limit=1)
        return ranked[0] if ranked else None

    def dead_ends(self, context: Optional[Tuple], limit: int = 5) -> List[Dict[str, Any]]:
        key = context_key(context)
        candidates = {sig: dict(row) for sig, row in (self._dead.get(key) or {}).items()}
        for outcome in self._outcomes(context):
            candidates.setdefault(call_signature(outcome["tool"], outcome["args"]),
                                  {"tool": outcome["tool"], "args": outcome["args"]})
        rows = []
        for row in candidates.values():
            count = self.failure_count(context, row["tool"], row["args"])
            if count:
                rows.append(dict(row, count=count))
        rows.sort(key=lambda r: -int(r.get("count", 0)))
        return rows[:limit]

    def describe_solution(self, context: Optional[Tuple]) -> Optional[str]:
        """One line for the model: what already worked here, in a previous session."""
        solution = self.best_solution(context)
        if not solution:
            return None
        label = label_call(solution["tool"], solution["args"], solution["wins"],
                           keys=SOLUTION_ARG_KEYS)
        return "worked here before: %s" % label

    def describe_failures(self, context: Optional[Tuple], limit: int = 5) -> Optional[str]:
        """The `ActionMemory` line, drawn from the durable store instead of the episode.

        Same renderer as the episode store, deliberately: this line is what the policy
        reads across sessions, and while it rendered the bare tool name the live output
        was ``already failed here: nav.goto x10; nav.goto x8; nav.goto x3; nav.goto x3``
        -- ten dead ends on one map, indistinguishable. See `label_call`.
        """
        dead = self.dead_ends(context, limit)
        if not dead:
            return None
        return "already failed here: " + "; ".join(
            label_call(row.get("tool"), row.get("args"), row.get("count", 1))
            for row in dead)

    def describe(self, context: Optional[Tuple], limit: int = 5) -> Optional[str]:
        """One line for the model: what worked here, then what is exhausted."""
        parts = [self.describe_solution(context), self.describe_failures(context, limit)]
        parts = [p for p in parts if p]
        return " | ".join(parts) if parts else None

    # -- housekeeping ------------------------------------------------------

    def _bound(self) -> None:
        """Keep the durable store bounded by evicting the least recently touched."""
        for store, stamp in ((self._solutions, "last"), (self._dead, "last")):
            while len(store) > self.MAX_CONTEXTS:
                oldest = min(store, key=lambda k: max(
                    (float(v.get(stamp, 0.0)) for v in store[k].values()), default=0.0))
                store.pop(oldest, None)

    def stats(self) -> Dict[str, int]:
        return {
            "contexts_with_solutions": len(self._solutions),
            "contexts_with_dead_ends": len(self._dead),
            "solutions": sum(len(v) for v in self._solutions.values()),
            "dead_ends": sum(len(v) for v in self._dead.values()),
        }


def self_check() -> None:
    import tempfile as _tf
    with _tf.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mem.json"
        ctx = context_signature({"id": 4262, "type_id": 6}, {"map_id": 145752833})
        mem = PersistentMemory(path)
        assert mem.best_solution(ctx) is None
        mem.observe(ctx, "nav.goto", {"map_id": 145752833}, "failed")
        assert mem.known_failure(ctx, "nav.goto", {"map_id": 145752833})
        # The count is what a pre-dispatch veto reads: one failure is bad luck, two
        # in the same context is a wall. A boolean cannot tell them apart.
        assert mem.failure_count(ctx, "nav.goto", {"map_id": 145752833}) == 1
        mem.observe(ctx, "nav.goto", {"map_id": 145752833}, "noop")
        assert mem.failure_count(ctx, "nav.goto", {"map_id": 145752833}) == 2
        # a different call is not vetoed
        assert not mem.known_failure(ctx, "nav.goto", {"map_id": 999})
        assert mem.failure_count(ctx, "nav.goto", {"map_id": 999}) == 0
        # a success is remembered as a solution and clears the dead end
        mem.observe(ctx, "quest.advance", {"npc_id": 3888}, "advanced")
        assert not mem.known_failure(ctx, "quest.advance", {"npc_id": 3888})
        solution = mem.best_solution(ctx)
        assert solution and solution["tool"] == "quest.advance", solution
        assert mem.save() is not None

        # a fresh instance must see both, which is the whole point
        again = PersistentMemory(path)
        assert again.known_failure(ctx, "nav.goto", {"map_id": 145752833}), \
            "a dead end must survive a restart"
        assert again.best_solution(ctx)["tool"] == "quest.advance", \
            "a solution must survive a restart"
        # and the durable memory reports both in one line
        line = again.describe(ctx)
        assert line and "worked here" in line and "already failed" in line, line
        # The dead end must name its argument: the live failure of 2026-11-11 was ten
        # dead edges on one map rendered as `nav.goto` ten times, which told the policy
        # the tool was dead but not which edge.
        assert "map_id=145752833" in line, line
        # repeated successes rank higher than single ones
        again.observe(ctx, "quest.advance", {"npc_id": 3888}, "advanced")
        assert again.best_solution(ctx)["wins"] == 2
        # context is part of the key: another map is a different situation
        other = context_signature({"id": 4262, "type_id": 6}, {"map_id": 1})
        assert again.best_solution(other) is None
        assert not again.known_failure(other, "nav.goto", {"map_id": 145752833})


def import_legacy_memory(source: Path, destination: Path) -> None:
    """Adopt a user's own pre-upgrade memory once, keeping the original."""
    doc = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(doc, dict) or doc.get("version", 1) != 1
            or not {"solutions", "dead"}.intersection(doc)
            or any(not isinstance(doc.get(key, {}), dict)
                   for key in ("solutions", "dead", "evidence_outcomes"))):
        raise ValueError("The source must be a version 1 learned-memory snapshot.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(destination):
        if destination.exists():
            raise FileExistsError("The profile already contains learned memory.")
        PersistentMemory._write_snapshot(destination, doc)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-legacy", type=Path, metavar="FILE",
                        help="copy your previous learned memory to this user's profile")
    args = parser.parse_args()
    if args.import_legacy is None:
        self_check()
        print("persistent_memory self_check: PASS")
    else:
        try:
            import_legacy_memory(args.import_legacy, DEFAULT_PATH)
        except (ValueError, OSError) as exc:
            parser.exit(1, str(exc) + "\n")
        print("Imported learned memory to", DEFAULT_PATH)
