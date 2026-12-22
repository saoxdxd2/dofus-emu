"""Self-improvement: what the agent learns from its own play and its own words.

Two loops, both safe inside a live farm process (D29 -- no gradients on a live
account; training stays offline and artifacts are swapped between sessions):

* **Prompt learning (online).**  `PromptLearner` keeps a small table of
  utterances that resolved to a command, plus how those commands turned out in
  play.  `agent.prompt_engine.understand` consults the table before its rule
  scorer, so a phrasing the rules miss ("show my bags", "next quest step")
  starts working after it is labelled or after the same live phrasing has
  worked `MIN_LIVE_HITS` times.  A phrase whose commands keep failing is
  demoted automatically; a phrase that never resolved is never guessed at.
* **Gated promotion (between rounds).**  `gate` decides from held-out
  `accuracy - 0.5 * ECE` whether a candidate may replace the live table or
  artifact.  `promote_artifact` / `rollback_artifact` move files atomically and
  append to `data/self_improve/rounds.jsonl`, so every promotion is audited
  and reversible.

Nothing here decides what the agent should do: the learner supplies a command
for an utterance, and a promotion only happens when a held-out score says the
candidate is better and calibrated.  The caller (prompt engine, autopilot,
idle trainer, `ai/self_improve.py`) owns the rest.

CLI::

    python -m agent.self_improve stats
    python -m agent.self_improve sync      # ingest data/utterances/*.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.file_lock import file_lock

logger = logging.getLogger("dofus.self_improve")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "self_improve"
ROUNDS = DATA_DIR / "rounds.jsonl"
STATE = DATA_DIR / "state.json"
ROLLBACK_DIR = DATA_DIR / "rollback"
SESSIONS = DATA_DIR / "sessions.jsonl"
LEARNING_PATH = REPO_ROOT / "data" / "prompt_learning.json"
UTTERANCE_DIR = REPO_ROOT / "data" / "utterances"

# A live utterance must be confirmed this many times before it is served. An
# explicit label or a user correction is trusted at once.
MIN_LIVE_HITS = 2
MAX_ENTRIES = 4096
# Held-out gate: a candidate must beat the incumbent by this margin, stay
# below this ECE, and predict more than one label on the holdout.
PROMOTE_MARGIN = 0.01
MAX_ECE = 0.15
# A live-sourced phrase whose commands fail this many times more than they
# work is demoted: the phrase was probably misread.
DEMOTE_MIN_FAILS = 3
# Learned tool classifier: minimum labelled rows before it may answer, and the
# posterior/margin a prediction needs before the prompt engine trusts it.
# The thresholds are deliberately conservative: on the 95 labelled utterances
# every prediction at P >= 0.75 was correct (12/12), while out-of-domain
# phrases like "make coffee please" scored 0.58-0.67 and must stay unknown.
MIN_TRAIN_ROWS = 8
MIN_PREDICT_PROB = 0.75
MIN_PREDICT_MARGIN = 0.20
_FEATURE_RE = re.compile(r"[a-z0-9]+")


def _features(text: Any, n: int = 3) -> List[str]:
    """Character n-grams per token over accent-folded, lowercased text.

    Character n-grams beat word unigrams on a few hundred labelled sentences:
    they share morphology across typos, inflections and languages ("sacs" /
    "saco" / "sac", "stoppen" / "stop", "vende" / "vends").  Measured on a
    held-out split of the 95 labelled utterances: unigram+bigram coverage 6/29,
    character 3-grams 23/29.
    """
    try:
        from agent.prompt_engine import fold
        low = fold(str(text or ""))
    except Exception:  # noqa: BLE001
        low = str(text or "").lower()
    feats: List[str] = []
    for token in _FEATURE_RE.findall(low):
        padded = "^" + token + "$"
        feats.extend(padded[i:i + n] for i in range(max(0, len(padded) - n + 1)))
    return feats


# -- small helpers ---------------------------------------------------------

def normalize(text: Any) -> str:
    """Whitespace/case normal form used as the learned-table key."""
    return " ".join(str(text or "").split()).lower()


def learning_path() -> Path:
    override = (os.environ.get("DOFUS_PROMPT_LEARNING") or "").strip()
    return Path(override) if override else LEARNING_PATH


def _now_iso(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts if ts is not None else time.time()))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    return rows


def _legal_slots(intent: str, slots: Any) -> Dict[str, Any]:
    """Keep only slots the command contract allows for this intent."""
    try:
        from agent.prompt_engine import INTENT_SLOTS
    except Exception:  # noqa: BLE001 - a broken import must not lose the entry
        return dict(slots) if isinstance(slots, dict) else {}
    allowed = INTENT_SLOTS.get(intent, set())
    if not isinstance(slots, dict):
        return {}
    return {k: v for k, v in slots.items() if k in allowed and v is not None and v != ""}


def _valid_command(command: Any) -> Optional[Dict[str, Any]]:
    """Validate a command against the closed intent/slot vocabulary."""
    if not isinstance(command, dict):
        return None
    try:
        from agent.prompt_engine import INTENTS
    except Exception:  # noqa: BLE001
        return None
    intent = str(command.get("intent") or "")
    if intent not in INTENTS or intent == "unknown":
        return None
    return {"intent": intent, "slots": _legal_slots(intent, command.get("slots"))}


# -- prompt learning -------------------------------------------------------

_SOURCE_RANK = {"live": 0, "labelled": 1, "correction": 2}


class PromptLearner:
    """A small, auditable table of utterances that already resolved to commands.

    Entries are keyed by `normalize(text)`.  Each entry carries the command,
    how it was obtained (`live`, `labelled`, `correction`), confirmation
    counts and the outcomes seen in play.  `lookup` returns a command only for
    an active entry; live-sourced entries need `MIN_LIVE_HITS` confirmations.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else learning_path()
        self.aliases: Dict[str, Dict[str, Any]] = {}
        self.model: Optional[Dict[str, Any]] = None
        self._dirty = False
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
            # A corrupt table is treated as empty: the loop must still start.
            return
        if not isinstance(doc, dict):
            return
        aliases = doc.get("aliases")
        if isinstance(aliases, dict):
            self.aliases = {
                k: v for k, v in aliases.items()
                if isinstance(v, dict) and _valid_command(v) is not None
            }
        model = doc.get("model")
        if isinstance(model, dict) and isinstance(model.get("tools"), list):
            self.model = model

    def save(self) -> Optional[Path]:
        """Merge this process's view with the file and write atomically.

        Two instances can learn at once.  The merge keeps the stronger source,
        the higher counts and a demotion (an inactive entry stays inactive),
        so one process's older snapshot cannot re-enable a phrase another
        process just demoted.
        """
        path = self.path
        try:
            with file_lock(path):
                disk: Dict[str, Dict[str, Any]] = {}
                disk_model: Optional[Dict[str, Any]] = None
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(doc.get("aliases"), dict):
                        disk = {k: v for k, v in doc["aliases"].items() if isinstance(v, dict)}
                    if isinstance(doc.get("model"), dict):
                        disk_model = doc["model"]
                except (OSError, ValueError, AttributeError):
                    disk = {}
                merged: Dict[str, Dict[str, Any]] = {}
                for key in set(disk) | set(self.aliases):
                    left, right = disk.get(key), self.aliases.get(key)
                    if left is None:
                        merged[key] = dict(right)
                    elif right is None:
                        merged[key] = dict(left)
                    else:
                        merged[key] = _merge_entries(left, right)
                if len(merged) > MAX_ENTRIES:
                    ranked = sorted(
                        merged.items(),
                        key=lambda kv: (
                            1 if kv[1].get("active", True) else 0,
                            _SOURCE_RANK.get(str(kv[1].get("source")), 0),
                            int(kv[1].get("hits") or 0),
                            float(kv[1].get("at") or 0.0),
                        ),
                        reverse=True,
                    )
                    merged = dict(ranked[:MAX_ENTRIES])
                self.aliases = merged
                # Keep the newer learned classifier: more training rows wins,
                # and a local fit always carries its own row count.
                model = self.model
                if disk_model is not None:
                    disk_rows = int(disk_model.get("rows") or 0)
                    local_rows = int((model or {}).get("rows") or 0)
                    if disk_rows > local_rows:
                        model = disk_model
                self.model = model
                doc = {
                    "version": 1,
                    "updated_at": _now_iso(),
                    "min_live_hits": MIN_LIVE_HITS,
                    "aliases": merged,
                }
                if model is not None:
                    doc["model"] = model
                _atomic_write(path, json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
            self._dirty = False
            return path
        except Exception as exc:  # noqa: BLE001 - learning must not break play
            logger.debug("[self_improve] could not save prompt table: %s: %s",
                         type(exc).__name__, exc)
            return None

    # -- learning ----------------------------------------------------------

    def record(self, text: Any, command: Any, *, source: str = "live") -> bool:
        """Record that `text` means `command`; return True when accepted."""
        key = normalize(text)
        valid = _valid_command(command)
        if not key or valid is None:
            return False
        if source not in _SOURCE_RANK:
            source = "live"
        entry = self.aliases.get(key)
        now = time.time()
        if entry is None:
            hits = 1
            self.aliases[key] = {
                "intent": valid["intent"], "slots": valid["slots"],
                "source": source, "hits": hits, "wins": 0, "fails": 0,
                "conflicts": 0,
                "active": source != "live" or hits >= MIN_LIVE_HITS,
                "at": now,
            }
            self._dirty = True
            return True

        same = entry.get("intent") == valid["intent"]
        if not same:
            entry["conflicts"] = int(entry.get("conflicts") or 0) + 1
            if _SOURCE_RANK.get(source, 0) > _SOURCE_RANK.get(str(entry.get("source")), 0):
                entry.update({"intent": valid["intent"], "slots": valid["slots"],
                              "source": source, "hits": 1, "wins": 0, "fails": 0,
                              "active": True, "at": now})
                self._dirty = True
                return True
            self._dirty = True
            return False

        entry["hits"] = int(entry.get("hits") or 0) + 1
        if _SOURCE_RANK.get(source, 0) > _SOURCE_RANK.get(str(entry.get("source")), 0):
            entry["source"] = source
            if valid["slots"] != entry.get("slots"):
                entry["slots"] = valid["slots"]
        entry["at"] = now
        if entry.get("source") != "live" or entry["hits"] >= MIN_LIVE_HITS:
            entry["active"] = True
        self._dirty = True
        return True

    def record_outcome(self, text: Any, *, ok: bool, verdict: Any = "") -> bool:
        """Feed one executed-step outcome back into the phrase that asked for it."""
        key = normalize(text)
        entry = self.aliases.get(key)
        if entry is None:
            return False
        label = str(verdict or "").lower()
        win = bool(ok) and label in ("", "advanced", "ok", "completed")
        fail = (not ok) or label in ("failed", "blocked", "error")
        if win:
            entry["wins"] = int(entry.get("wins") or 0) + 1
        elif fail:
            entry["fails"] = int(entry.get("fails") or 0) + 1
        else:
            return False
        if entry.get("source") == "live":
            fails = int(entry.get("fails") or 0)
            wins = int(entry.get("wins") or 0)
            if fails >= DEMOTE_MIN_FAILS and fails > wins:
                entry["active"] = False
        self._dirty = True
        return True

    def lookup(self, text: Any) -> Optional[Dict[str, Any]]:
        """The command for `text`, if an active learned entry covers it."""
        key = normalize(text)
        if not key:
            return None
        entry = self.aliases.get(key)
        if not isinstance(entry, dict) or not entry.get("active", True):
            return None
        source = str(entry.get("source") or "live")
        if source == "live" and int(entry.get("hits") or 0) < MIN_LIVE_HITS:
            return None
        valid = _valid_command(entry)
        if valid is None:
            return None
        confidence = 0.99 if source in ("labelled", "correction") else 0.92
        return {"intent": valid["intent"], "slots": valid["slots"],
                "confidence": confidence, "source": "learned"}

    def fit_tool_model(self, rows: Iterable[Dict[str, Any]], *,
                       max_features_per_tool: int = 400) -> Dict[str, Any]:
        """Fit a small multinomial Naive Bayes tool classifier on labelled rows.

        The exact table answers a phrasing it has seen; this classifier answers
        a phrasing it has *not* seen, by generalising the words and bigrams
        that distinguish each tool in the labelled data.  It is deliberately
        tiny (counts, not weights) so it trains in milliseconds inside the
        idle trainer and can be inspected as JSON.
        """
        from agent.commands import TOOL_INTENT

        counts: Dict[str, Dict[str, int]] = {}
        totals: Dict[str, int] = {}
        docs: Dict[str, int] = {}
        vocab = set()
        rows_used = 0
        for row in rows:
            tool = str(row.get("tool") or "")
            if tool not in TOOL_INTENT:
                continue
            text = row.get("goal") or row.get("text") or row.get("utterance")
            if not text:
                continue
            feats = _features(text)
            if not feats:
                continue
            rows_used += 1
            docs[tool] = docs.get(tool, 0) + 1
            bucket = counts.setdefault(tool, {})
            for feat in feats:
                bucket[feat] = bucket.get(feat, 0) + 1
                vocab.add(feat)
            totals[tool] = totals.get(tool, 0) + len(feats)
        if rows_used < MIN_TRAIN_ROWS or len(counts) < 2:
            return {"fitted": False, "rows": rows_used, "reason": "not enough labelled rows"}
        pruned = {
            tool: dict(sorted(bucket.items(), key=lambda kv: kv[1], reverse=True)[:max_features_per_tool])
            for tool, bucket in counts.items()
        }
        tools = sorted(pruned)
        self.model = {
            "tools": tools,
            "counts": pruned,
            "totals": totals,
            "docs": docs,
            "vocab": max(1, len(vocab)),
            "rows": rows_used,
            "at": _now_iso(),
            "min_prob": MIN_PREDICT_PROB,
            "min_margin": MIN_PREDICT_MARGIN,
        }
        self._dirty = True
        return {"fitted": True, "rows": rows_used, "tools": len(tools)}

    def predict_tool(self, text: Any) -> Optional[Dict[str, Any]]:
        """Predict a tool for an unseen phrasing; None when uncertain."""
        model = self.model
        if not isinstance(model, dict):
            return None
        tools = model.get("tools") or []
        rows = int(model.get("rows") or 0)
        if len(tools) < 2 or rows < MIN_TRAIN_ROWS:
            return None
        feats = _features(text)
        if not feats:
            return None
        counts = model.get("counts") or {}
        totals = model.get("totals") or {}
        docs = model.get("docs") or {}
        vocab = max(1, int(model.get("vocab") or 1))
        logp: Dict[str, float] = {}
        for tool in tools:
            denom = float(totals.get(tool, 0)) + vocab + 1.0
            score = math.log((float(docs.get(tool, 0)) + 1.0) / (rows + len(tools)))
            bucket = counts.get(tool) or {}
            for feat in feats:
                score += math.log((float(bucket.get(feat, 0)) + 1.0) / denom)
            logp[tool] = score
        best = max(tools, key=lambda t: logp[t])
        top = max(logp.values())
        exps = {t: math.exp(logp[t] - top) for t in tools}
        total = sum(exps.values()) or 1.0
        prob = exps[best] / total
        second = max((exps[t] / total for t in tools if t != best), default=0.0)
        if prob < float(model.get("min_prob") or MIN_PREDICT_PROB):
            return None
        if prob - second < float(model.get("min_margin") or MIN_PREDICT_MARGIN):
            return None
        from agent.commands import TOOL_INTENT
        intent, built_in = TOOL_INTENT.get(best, ("unknown", {}))
        if intent == "unknown":
            return None
        return {"tool": best, "intent": intent, "action": built_in.get("action"),
                "confidence": round(prob, 4)}

    def sync_utterances(self, paths: Optional[Sequence[Path]] = None,
                        *, fit_model: bool = True) -> Dict[str, Any]:
        """Ingest labelled/captured utterances into the table.

        Labelled rows (`data/utterances/labelled.jsonl`) are trusted at once;
        captured rows (`capture.jsonl`, written by `ai/utterance_capture.py`)
        count as live confirmations.  Returns counts for the ledger.
        """
        if paths is None:
            paths = [UTTERANCE_DIR / "labelled.jsonl", UTTERANCE_DIR / "capture.jsonl"]
        from agent.commands import from_tool

        accepted = skipped = 0
        train_rows: List[Dict[str, Any]] = []
        for path in paths:
            path = Path(path)
            if not path.is_file():
                continue
            trusted = path.name.startswith("labelled") or path.name.startswith("novel")
            for row in _read_jsonl(path):
                text = row.get("goal") or row.get("text") or row.get("utterance")
                if not text:
                    continue
                if isinstance(row.get("command"), dict):
                    command = row["command"]
                elif row.get("tool"):
                    command = from_tool(str(row["tool"]), row.get("args") or {},
                                        str(text), source="rule", confidence=0.9)
                    if row.get("tool") and trusted:
                        train_rows.append({"goal": str(text), "tool": row["tool"],
                                           "args": row.get("args") or {}})
                elif row.get("intent"):
                    command = {"intent": row["intent"], "slots": row.get("slots") or {}}
                else:
                    skipped += 1
                    continue
                if self.record(text, command, source="labelled" if trusted else "live"):
                    accepted += 1
                else:
                    skipped += 1
        fit = self.fit_tool_model(train_rows) if (fit_model and train_rows) else None
        if self._dirty:
            self.save()
        return {"accepted": accepted, "skipped": skipped, "entries": len(self.aliases),
                "model": fit}

    def stats(self) -> Dict[str, Any]:
        by_source: Dict[str, int] = {}
        by_intent: Dict[str, int] = {}
        active = 0
        for entry in self.aliases.values():
            by_source[str(entry.get("source") or "live")] = (
                by_source.get(str(entry.get("source") or "live"), 0) + 1)
            by_intent[str(entry.get("intent"))] = by_intent.get(str(entry.get("intent")), 0) + 1
            if entry.get("active", True):
                active += 1
        return {"entries": len(self.aliases), "active": active,
                "by_source": by_source, "by_intent": by_intent, "path": str(self.path)}


def _merge_entries(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two views of the same utterance without losing a demotion."""
    left_rank = _SOURCE_RANK.get(str(left.get("source")), 0)
    right_rank = _SOURCE_RANK.get(str(right.get("source")), 0)
    primary, other = (right, left) if right_rank > left_rank else (left, right)
    if left.get("intent") != right.get("intent"):
        # Conflicting intents: keep the stronger source; the loser is recorded
        # as a conflict so the row is visible instead of silently averaged.
        merged = dict(primary)
        merged["conflicts"] = int(left.get("conflicts") or 0) + int(right.get("conflicts") or 0) + 1
        merged["hits"] = max(int(left.get("hits") or 0), int(right.get("hits") or 0))
        merged["active"] = bool(primary.get("active", True))
        return merged
    merged = dict(primary)
    merged["hits"] = max(int(left.get("hits") or 0), int(right.get("hits") or 0))
    merged["wins"] = max(int(left.get("wins") or 0), int(right.get("wins") or 0))
    merged["fails"] = max(int(left.get("fails") or 0), int(right.get("fails") or 0))
    merged["conflicts"] = int(left.get("conflicts") or 0) + int(right.get("conflicts") or 0)
    merged["active"] = bool(left.get("active", True)) and bool(right.get("active", True))
    merged["at"] = max(float(left.get("at") or 0.0), float(right.get("at") or 0.0))
    return merged


_LOOKUP_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "learner": None}


def _live_learner() -> Optional[PromptLearner]:
    """The live learned table, reloaded when the file changes."""
    path = learning_path()
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    cache_key = str(path)
    if (_LOOKUP_CACHE["path"] != cache_key
            or _LOOKUP_CACHE["mtime"] != mtime
            or _LOOKUP_CACHE["learner"] is None):
        _LOOKUP_CACHE.update({"path": cache_key, "mtime": mtime,
                              "learner": PromptLearner(path)})
    return _LOOKUP_CACHE["learner"]


def learned_lookup(text: Any) -> Optional[Dict[str, Any]]:
    """The live learned command for `text`, if an active phrase covers it."""
    try:
        learner = _live_learner()
        return learner.lookup(text) if learner is not None else None
    except Exception as exc:  # noqa: BLE001 - learned table is an enhancement
        logger.debug("[self_improve] learned lookup failed: %s", exc)
        return None


def learned_tool(text: Any) -> Optional[Dict[str, Any]]:
    """The live classifier's tool prediction for an unseen phrasing."""
    try:
        learner = _live_learner()
        return learner.predict_tool(text) if learner is not None else None
    except Exception as exc:  # noqa: BLE001 - learned table is an enhancement
        logger.debug("[self_improve] learned tool prediction failed: %s", exc)
        return None


# -- scoring and the held-out gate ----------------------------------------

def ece(confidences: Sequence[float], correct: Sequence[bool],
        bins: int = 10) -> float:
    """Expected calibration error over equal-width confidence bins."""
    n = min(len(confidences), len(correct))
    if n == 0:
        return 0.0
    buckets: List[List[Tuple[float, float]]] = [[] for _ in range(bins)]
    for i in range(n):
        conf = max(0.0, min(1.0, float(confidences[i])))
        idx = min(bins - 1, int(conf * bins))
        buckets[idx].append((conf, 1.0 if correct[i] else 0.0))
    total = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        total += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return total


def _expected_slots(row: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    """Canonical (tool, slots) a row's label asks for."""
    tool = row.get("tool")
    if not tool:
        return None, {}
    try:
        from agent.commands import from_tool
    except Exception:  # noqa: BLE001
        return str(tool), dict(row.get("args") or {})
    text = row.get("goal") or row.get("text") or ""
    cmd = from_tool(str(tool), row.get("args") or {}, str(text))
    return str(tool), dict(cmd.get("slots") or {})


def score_predictions(rows: Sequence[Dict[str, Any]],
                      predict: Callable[[Dict[str, Any]], Tuple[Dict[str, Any], float]]
                      ) -> Dict[str, Any]:
    """Score a predictor on labelled rows: accuracy, ECE and the gate score."""
    correct: List[bool] = []
    confidences: List[float] = []
    labels: List[str] = []
    misses: List[Dict[str, Any]] = []
    for row in rows:
        exp_tool, exp_slots = _expected_slots(row)
        if not exp_tool:
            continue
        try:
            pred, conf = predict(row)
        except Exception:  # noqa: BLE001 - a broken prediction is a miss, not a crash
            pred, conf = {}, 0.0
        try:
            from agent.commands import intent_tool
        except Exception:  # noqa: BLE001
            intent_tool = lambda intent, action=None: None  # noqa: E731
        intent = str((pred or {}).get("intent") or "")
        slots = dict((pred or {}).get("slots") or {})
        pred_tool = intent_tool(intent, slots.get("action")) if intent else None
        ok = pred_tool == exp_tool and all(slots.get(k) == v for k, v in exp_slots.items())
        correct.append(ok)
        confidences.append(max(0.0, min(1.0, float(conf or 0.0))))
        labels.append(str(pred_tool or intent or "none"))
        if not ok and len(misses) < 12:
            misses.append({"goal": row.get("goal") or row.get("text") or "",
                           "expected": exp_tool, "got": pred_tool,
                           "expected_slots": exp_slots, "got_slots": slots})
    n = len(correct)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "ece": 0.0, "score": 0.0,
                "non_inert": False, "labels": [], "misses": []}
    accuracy = sum(1 for c in correct if c) / n
    calibration = ece(confidences, correct)
    return {
        "n": n,
        "accuracy": round(accuracy, 4),
        "ece": round(calibration, 4),
        "score": round(accuracy - 0.5 * calibration, 4),
        "non_inert": len(set(labels)) > 1,
        "labels": sorted(set(labels)),
        "misses": misses,
    }


def gate(incumbent: Optional[Dict[str, Any]], candidate: Optional[Dict[str, Any]],
         *, margin: float = PROMOTE_MARGIN, max_ece: float = MAX_ECE) -> Dict[str, Any]:
    """Decide whether `candidate` may replace `incumbent` on held-out data."""
    if not candidate or int(candidate.get("n") or 0) < 1:
        return {"promote": False, "reason": "no held-out rows to score", "candidate": candidate}
    if not candidate.get("non_inert", False):
        return {"promote": False,
                "reason": "inert candidate: it predicts a single label on the holdout",
                "candidate": candidate}
    if float(candidate.get("ece") or 0.0) > max_ece:
        return {"promote": False,
                "reason": "overconfident candidate: ECE %.3f > %.2f"
                          % (float(candidate.get("ece") or 0.0), max_ece),
                "candidate": candidate}
    base = float(incumbent.get("score") or 0.0) if incumbent and incumbent.get("n") else 0.0
    gain = float(candidate.get("score") or 0.0) - base
    if gain < margin:
        return {"promote": False,
                "reason": "no held-out gain: %.4f vs %.4f (needs +%.2f)"
                          % (float(candidate.get("score") or 0.0), base, margin),
                "gain": round(gain, 4), "candidate": candidate, "incumbent": incumbent}
    return {"promote": True,
            "reason": "held-out gain +%.4f (score %.4f vs %.4f, ECE %.3f)"
                      % (gain, float(candidate.get("score") or 0.0), base,
                         float(candidate.get("ece") or 0.0)),
            "gain": round(gain, 4), "candidate": candidate, "incumbent": incumbent}


# -- artifact promotion and rollback --------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_state(root: Path) -> Dict[str, Any]:
    try:
        doc = json.loads((root / "state.json").read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(root: Path, state: Dict[str, Any]) -> None:
    _atomic_write(root / "state.json",
                  json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True))


def promote_artifact(candidate_path: Path, live_path: Path, *, reason: str = "",
                     root: Path = DATA_DIR, backup: bool = True) -> Dict[str, Any]:
    """Copy `candidate_path` over `live_path`, backing up the incumbent first."""
    candidate_path, live_path, root = Path(candidate_path), Path(live_path), Path(root)
    if not candidate_path.is_file() or candidate_path.stat().st_size == 0:
        raise FileNotFoundError("candidate artifact is missing or empty: %s" % candidate_path)
    live_path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(live_path):
        backup_path: Optional[Path] = None
        if backup and live_path.is_file():
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            backup_dir = root / "rollback" / ("%s-%d" % (stamp, int(time.time() * 1000) % 1000))
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backup_dir / live_path.name
            shutil.copy2(live_path, backup_path)
        tmp = live_path.with_name(live_path.name + ".promote.tmp")
        shutil.copy2(candidate_path, tmp)
        os.replace(tmp, live_path)
    row = {
        "kind": "promote",
        "at": _now_iso(),
        "ts": time.time(),
        "artifact": live_path.name,
        "live": str(live_path),
        "candidate": str(candidate_path),
        "backup": str(backup_path) if backup_path else None,
        "sha256": _sha256(live_path),
        "reason": reason,
    }
    _append_jsonl(root / "rounds.jsonl", row)
    state = _read_state(root)
    current = state.get("current") if isinstance(state.get("current"), dict) else {}
    current[live_path.name] = {"sha256": row["sha256"], "at": row["at"],
                               "backup": row["backup"], "reason": reason}
    state["current"] = current
    state["updated_at"] = row["at"]
    _write_state(root, state)
    return row


def rollback_artifact(live_path: Path, *, root: Path = DATA_DIR,
                      reason: str = "") -> Optional[Dict[str, Any]]:
    """Restore the most recent backup of `live_path`; None when there is none."""
    live_path, root = Path(live_path), Path(root)
    rows = [r for r in _read_jsonl(root / "rounds.jsonl")
            if r.get("kind") == "promote" and r.get("artifact") == live_path.name
            and r.get("backup")]
    for row in reversed(rows):
        backup = Path(str(row["backup"]))
        if not backup.is_file():
            continue
        live_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(live_path):
            tmp = live_path.with_name(live_path.name + ".rollback.tmp")
            shutil.copy2(backup, tmp)
            os.replace(tmp, live_path)
        record = {
            "kind": "rollback",
            "at": _now_iso(),
            "ts": time.time(),
            "artifact": live_path.name,
            "live": str(live_path),
            "restored_from": str(backup),
            "sha256": _sha256(live_path),
            "reason": reason or "manual rollback",
        }
        _append_jsonl(root / "rounds.jsonl", record)
        state = _read_state(root)
        current = state.get("current") if isinstance(state.get("current"), dict) else {}
        current.pop(live_path.name, None)
        state["current"] = current
        state["updated_at"] = record["at"]
        _write_state(root, state)
        return record
    return None


def ledger(root: Path = DATA_DIR) -> List[Dict[str, Any]]:
    return _read_jsonl(Path(root) / "rounds.jsonl")


# -- online session observer ----------------------------------------------

class SelfImprove:
    """Aggregates one running session's prompt outcomes and flushes them once.

    `observe` is cheap and never raises: the autopilot calls it after a step
    settles.  Only a step whose executed tool matches what the rule parse
    predicted is attributed to the phrase; a planner detour (e.g. `nav.goto`
    under a "do the quests" goal) is not a misunderstanding of the prompt.
    """

    def __init__(self, root: Optional[Path] = None, *,
                 learning_path_override: Optional[Path] = None,
                 session_id: Optional[str] = None) -> None:
        self.root = Path(root) if root is not None else DATA_DIR
        self.learner = PromptLearner(learning_path_override)
        self.session_id = session_id or ("s-%d" % int(time.time()))
        self.steps = 0
        self.wins = 0
        self.fails = 0
        self.goals: Dict[str, Dict[str, int]] = {}
        self._parsed: Dict[str, Optional[Dict[str, Any]]] = {}
        self._pending = False

    def _rule_parse(self, goal: str) -> Optional[Dict[str, Any]]:
        if goal in self._parsed:
            return self._parsed[goal]
        result: Optional[Dict[str, Any]] = None
        try:
            from agent.prompt_engine import understand
            u = understand(goal, allow_llm=False, learner=False)
            if u.intent != "unknown" and not u.negated:
                result = u.to_command()
        except Exception as exc:  # noqa: BLE001
            logger.debug("[self_improve] parse failed for %r: %s", goal[:60], exc)
        self._parsed[goal] = result
        return result

    def observe(self, goal: Any, tool: Any, *, ok: bool, verdict: Any = "",
                error: Any = None) -> bool:
        """Record one settled step; return True when it taught the table something."""
        text = str(goal or "").strip()
        if not text:
            return False
        self.steps += 1
        bucket = self.goals.setdefault(text[:160], {"steps": 0, "wins": 0, "fails": 0})
        bucket["steps"] += 1
        label = str(verdict or "").lower()
        if ok and label in ("", "advanced", "ok", "completed"):
            self.wins += 1
            bucket["wins"] += 1
        elif (not ok) or label in ("failed", "blocked", "error"):
            self.fails += 1
            bucket["fails"] += 1
        else:
            return False
        parsed = self._rule_parse(text)
        if parsed is None:
            return False
        try:
            from agent.commands import intent_tool
            predicted = intent_tool(parsed.get("intent"), parsed.get("slots", {}).get("action"))
        except Exception:  # noqa: BLE001
            predicted = None
        if predicted != tool:
            return False
        self.learner.record(text, parsed, source="live")
        self.learner.record_outcome(text, ok=ok, verdict=verdict)
        self._pending = True
        return True

    def flush(self) -> Optional[Dict[str, Any]]:
        """Persist the learned table and append this session's summary row."""
        if not self._pending and not self.learner._dirty:
            return None
        self.learner.save()
        row = {
            "kind": "session",
            "at": _now_iso(),
            "ts": time.time(),
            "session": self.session_id,
            "steps": self.steps,
            "wins": self.wins,
            "fails": self.fails,
            "goals": sorted(
                self.goals.items(),
                key=lambda kv: kv[1]["steps"], reverse=True)[:12],
            "entries": len(self.learner.aliases),
        }
        try:
            _append_jsonl(self.root / "sessions.jsonl", row)
        except Exception as exc:  # noqa: BLE001 - bookkeeping never ends a run
            logger.debug("[self_improve] session row not written: %s", exc)
            return None
        self._pending = False
        return row

    def summary(self) -> Dict[str, Any]:
        return {"session": self.session_id, "steps": self.steps,
                "wins": self.wins, "fails": self.fails,
                "goals": len(self.goals), "entries": len(self.learner.aliases)}


# -- CLI -------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    from agent.jsonio import utf8_console
    utf8_console()
    parser = argparse.ArgumentParser(description="Prompt-learning table and round ledger")
    parser.add_argument("action", nargs="?", default="stats",
                        choices=("stats", "sync", "ledger"))
    args = parser.parse_args(argv)
    if args.action == "sync":
        result = PromptLearner().sync_utterances()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.action == "ledger":
        rows = ledger()
        print(json.dumps(rows[-20:], ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(PromptLearner().stats(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
