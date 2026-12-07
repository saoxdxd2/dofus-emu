"""Agent 2 as a controller, not a commentator.

The verifier answers "did that work?". That is not the same as "what should
happen next", and for a while this project confused the two: the loop recorded a
verdict, printed `REPLAN`, and then asked the same policy the same question with
the same context. Nothing changed, so nothing was learned.

This module is the missing half. It owns the *persistent* state the actor must
not carry:

    objective + progress      how far along the current goal is
    strategy table            which recovery works, per failure cause
    failure memory            what keeps failing, and how
    freshness gate            whether the observation is trustworthy at all

and it returns a Decision the loop must obey:

    continue   the step worked; ask the policy as usual
    retry      one more attempt at the same call, no new information
    recover    try a *different* call, chosen from the cause
    replan     the current plan is wrong; ask the scheduler for a new one
    abort      this goal cannot be completed; stop wasting steps

Everything is rule-based on purpose. The point of this layer is not to be clever
per token, it is to be the thing that remembers. A model can replace individual
judgements later; the state has to exist first.

Kept dependency-free (stdlib only) so it runs in the embedded runtime.
"""

from __future__ import annotations

import json, random, time, logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.paths import app_data_root, safe_instance_key

logger = logging.getLogger(__name__)

# Failure causes. Each one implies a *different* response.
CAUSES = (
    "none",              # the step worked
    "wrong_target",      # the entity/id the call used does not exist or is not here
    "stale_state",       # the observation cannot say what the action did
    "incomplete",        # it moved, but not as far as it should have
    "invalid_assumption",# the tool cannot express this goal at all (not_mapped)
    "plan_wrong",        # several different actions fail for several reasons
    "unavailable",       # the environment cannot serve this call (no client, no tool)
    "unknown",
)

# Recovery hints per cause.
RECOVERY = {
    "wrong_target": {"tool": "state.snapshot", "args": {}},
    "stale_state": {"tool": "state.snapshot", "args": {}},
    "incomplete": {"tool": "state.snapshot", "args": {}},
    "invalid_assumption": None,
    "plan_wrong": None,
    "unavailable": None,
    "unknown": {"tool": "state.snapshot", "args": {}},
}


@dataclass
class Decision:
    action: str                 # continue | retry | recover | replan | abort
    cause: str
    reason: str
    next_call: Optional[Dict[str, Any]] = None
    strategy: str = ""
    confidence: float = 0.5
    explored: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StrategyStat:
    """Attempts/successes for one (cause, strategy) pair; Wilson lower bound for score."""
    attempts: int = 0
    successes: int = 0

    @property
    def rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0

    def score(self) -> float:
        n = self.attempts
        if n == 0:
            return 0.5
        z = 1.64
        p = self.successes / n
        denom = 1 + z * z / n
        centre = p + z * z / (2 * n)
        margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
        return max(0.0, (centre - margin) / denom)


STRUCTURAL_MARKERS = (
    "no client instance", "not an active client", "is not active",
    "unknown tool", "not_mapped", "no local handler", "no sentinel handler",
    "no simulator for tool", "needs quest_id", "requires quest_id",
    "not in a fight", "no live fight board",
    "http 403", "403 forbidden", "accessdenied", "x-amz-err", "nosuchkey",
    "http 404", "http 410", "no such key", "negative-cache", "asset_missing",
    "missing_texture", "is not of type 'arraybuffer'",
    "callback was already called", "bind: only one usage", "unhandled-promise-rejection",
)
TRANSIENT_MARKERS = (
    "timed out", "timeout", "refused", "reset by peer", "resisted",
    "temporarily", "connection aborted", "502", "503", "504",
)
TRANSPORT_MARKERS = (
    "timed out", "timeout", "refused", "reset by peer", "connection aborted",
    "502", "503", "504", "temporarily",
    "http 0", "err 0ms", "econnreset", "econnrefused", "connection refused",
    "getaddrinfo", "enotfound", "dns", "socket hang up", "eof occurred",
    "handshake", "certificate", "proxy", "relay", "network error",
    "failed to fetch", "net::err",
)
# Game-rule refusals (project's own "refused: " prefix included).
REFUSAL_MARKERS = (
    "refused: ",
    "completed by the server",
    "perform the action instead of claiming",
    "ended the connection; perform the objective instead",
    "is not in the client quest model",
    "is not part of quest",
    "is not the current objective",
    "the server counts this one itself",
    "did not activate quest",
    "the character is dead",
)


def error_class(error: Optional[str]) -> str:
    """Classify failure: structural | refused | transport | action | unknown."""
    text = str(error or "").lower()
    if any(m in text for m in STRUCTURAL_MARKERS):
        return "structural"
    if any(m in text for m in REFUSAL_MARKERS):
        return "refused"
    if any(m in text for m in TRANSPORT_MARKERS):
        return "transport"
    if any(m in text for m in TRANSIENT_MARKERS):
        return "action"
    return "unknown"


class Controller:
    """Persistent strategic state for one session, remembered across sessions."""

    def __init__(self, state_dir: Optional[Path] = None, session: str = "",
                 max_retries: int = 1, drift_to_replan: int = 2,
                 failure_to_replan: int = 3, explore: float = 0.0,
                 seed: int = 0, state_key: Optional[str] = None) -> None:
        self.session = session
        self.state_key = str(state_key or session or "default")
        self._state_file_key = safe_instance_key(self.state_key)
        self.state_dir = Path(state_dir) if state_dir else app_data_root() / "controller"
        self.max_retries = max_retries
        self.drift_to_replan = drift_to_replan
        self.failure_to_replan = failure_to_replan
        self.explore = float(explore)
        self._rng = random.Random(seed)
        self.objective = ""
        self.progress = 0.0
        self.steps = 0
        self.replans = 0
        self._retries: Dict[str, int] = {}
        self._failures: Dict[str, int] = {}
        self._cause_counts: Dict[str, int] = {}
        self._drift_streak = 0
        self._last_obs: Optional[Dict[str, Any]] = None
        self._last_obs_at = 0.0
        self._strategies: Dict[str, StrategyStat] = {}
        self._outcome_credit: Dict[str, Dict[str, Any]] = {}
        self._history: List[Dict[str, Any]] = []
        self.save_interval = 2.0
        self._last_save = 0.0

    # -- state ------------------------------------------------------------

    def set_objective(self, objective: str) -> None:
        self.objective = objective

    def stats(self) -> Dict[str, Any]:
        return {
            "session": self.session,
            "objective": self.objective,
            "progress": round(self.progress, 3),
            "steps": self.steps,
            "replans": self.replans,
            "causes": dict(self._cause_counts),
            "failures": dict(self._failures),
            "strategies": {k: {"n": v.attempts, "ok": v.successes, "score": round(v.score(), 3)}
                           for k, v in self._strategies.items()},
        }

    def save(self, force: bool = False) -> None:
        path = self.state_dir / (self._state_file_key + ".json")
        now = time.time()
        if not force and self._last_save and now - self._last_save < self.save_interval and path.exists():
            return
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            payload = self.stats()
            payload["strategies_raw"] = {k: asdict(v) for k, v in self._strategies.items()}
            payload["outcome_credit"] = self._outcome_credit
            payload["state_key"] = self.state_key
            path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            self._last_save = now
        except OSError as exc:
            logger.debug("[controller] state save failed: %s", exc)

    def load(self) -> None:
        path = self.state_dir / (self._state_file_key + ".json")
        try:
            if not path.exists():
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            for key, raw in (data.get("strategies_raw") or {}).items():
                self._strategies[key] = StrategyStat(attempts=raw.get("attempts", 0), successes=raw.get("successes", 0))
            credits = data.get("outcome_credit") or {}
            if isinstance(credits, dict):
                self._outcome_credit = {
                    k: v for k, v in list(credits.items())[-64:]
                    if isinstance(v, dict) and v.get("strategy") in self._strategies and v.get("verdict") in (None, "advanced", "failed")}
            self.replans = int(data.get("replans", 0) or 0)
        except (OSError, ValueError) as exc:
            logger.debug("[controller] state load failed: %s", exc)

    # -- cause ------------------------------------------------------------

    @staticmethod
    def cause_of(verdict: Any, tool: str, ok: bool, error: Optional[str],
                 before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]],
                 detail: Any = None) -> str:
        """Why did it fail? Buckets exist because they need different responses."""
        name = getattr(verdict, "verdict", verdict)
        if name in ("advanced",):
            return "none"
        err = str(error or "").lower()
        if ("not_mapped" in err or "unknown tool" in err
                or "no call" in err or "no action" in err
                or "perform the objective instead" in err
                or "needs one of" in err
                or "schema rejected" in err
                or "offers no replies" in err
                or "needs max_price" in err
                or "needs an explicit price" in err
                or "needs a saved preset" in err
                or "equipitem sent nothing" in err
                or "no equip/use path sent a message" in err
                or "price is above max_price" in err
                or "has no skillinstanceuid" in err
                or "hdv.scan needs" in err
                or "hdv.list needs a price" in err
                or "shop window is not open" in err
                or "the memory refuted" in err
                or "invalid fact" in err):
            return "invalid_assumption"
        if "no cached listing" in err:
            return "stale_state"
        if "no article to buy yet" in err:
            return "stale_state"
        if tool in ("farm.start", "fight.join") and not ok:
            from agent.planner import group_refusal_outcome
            if group_refusal_outcome(detail, error) == "unread_members":
                return "stale_state"
        if any(w in err for w in ("not on this map", "not on map", "on the current map",
                                  "no visible group contains", "not adjacent",
                                  "nopath", "no path to", "could not walk", "cannot walk",
                                  "not in inventory", "no visible interactive element",
                                  "no visible element", "no group on this map",
                                  "no dialog reply matches")):
            return "wrong_target"
        if ("cannot read properties" in err or "typeerror" in err
                or "is not a function" in err or "referenceerror" in err
                or "preset blocked" in err):
            return "stale_state"
        if any(w in err for w in ("unknown", "not found", "no such", "invalid id",
                                  "out of range", "too far", "cannot reach")):
            return "wrong_target"
        b = before if isinstance(before, dict) else {}
        a = after if isinstance(after, dict) else {}
        if "not in a fight" in err or "tutorial fake shop" in err:
            return "unavailable"
        if error_class(error) == "structural":
            return "unavailable"
        if ok and not a:
            return "stale_state"
        if ok and b and a and all(b.get(k) == a.get(k) for k in a):
            return "incomplete"
        if ok and b and a:
            return "incomplete"
        if a:
            return "stale_state"
        return "unknown"

    # -- decision ---------------------------------------------------------

    def on_step(self, verdict: Any, tool: str, ok: bool, error: Optional[str],
                before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]],
                now: Optional[float] = None, detail: Any = None,
                args: Optional[Dict[str, Any]] = None) -> Decision:
        return self._maybe_explore(self._decide(verdict, tool, ok, error, before, after, now, detail, args), error)

    def _maybe_explore(self, decision: Decision, error: Optional[str]) -> Decision:
        if not self.explore or decision.action not in ("retry", "recover", "replan"):
            return decision
        if error_class(error) == "structural" or self._rng.random() >= self.explore:
            return decision
        alternatives = [a for a in ("retry", "recover", "replan") if a != decision.action]
        if RECOVERY.get(decision.cause) is None:
            alternatives = [a for a in alternatives if a != "recover"]
        alt = self._rng.choice(alternatives)
        hint = RECOVERY.get(decision.cause) if alt == "recover" else None
        return Decision(alt, decision.cause,
                        "exploring %s instead of %s (data collection)" % (alt, decision.action),
                        dict(hint) if hint else None, "explore", decision.confidence, True)

    def _decide(self, verdict: Any, tool: str, ok: bool, error: Optional[str],
                before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]],
                now: Optional[float] = None, detail: Any = None,
                args: Optional[Dict[str, Any]] = None) -> Decision:
        now = time.time() if now is None else now
        self.steps += 1
        name = getattr(verdict, "verdict", verdict)
        drift = bool(getattr(verdict, "drift", False))
        cause = self.cause_of(verdict, tool, ok, error, before, after, detail)
        self._cause_counts[cause] = self._cause_counts.get(cause, 0) + 1
        fresh = self._is_fresh(after, now)
        self._last_obs = dict(after) if isinstance(after, dict) else self._last_obs
        self._last_obs_at = now
        if drift and fresh:
            self._drift_streak += 1
        elif not drift:
            self._drift_streak = 0

        if self._drift_streak >= self.drift_to_replan and fresh:
            self._bump("replan", "stale_state", False)
            self.replans += 1
            self._drift_streak = 0
            return Decision("replan", "stale_state",
                            "two fresh contradictions in a row; the plan's assumption is wrong",
                            None, "replan", 0.75)

        if name == "advanced":
            self._failures[tool] = 0
            self._retries[tool] = 0
            self._bump("continue", cause, True)
            self.progress = min(1.0, self.progress + 0.02)
            return Decision("continue", "none", "step advanced", None, "continue", 0.8)

        self._failures[tool] = self._failures.get(tool, 0) + 1
        consecutive = self._failures[tool]
        kind = error_class(error)

        if cause == "invalid_assumption" and kind != "refused":
            self._bump("replan", cause, False)
            self.replans += 1
            return Decision("replan", cause,
                            "the tool cannot express this goal; the plan must change",
                            None, "replan", 0.9)

        if consecutive >= self.failure_to_replan:
            self._bump("replan", "plan_wrong", False)
            self.replans += 1
            self._failures[tool] = 0
            return Decision("replan", "plan_wrong",
                            "%s failed %d times in a row" % (tool, consecutive),
                            None, "replan", 0.7)

        if cause == "unavailable":
            self._bump("replan", "unavailable", False)
            self.replans += 1
            self._failures[tool] = 0
            return Decision("replan", "unavailable",
                            "%s cannot succeed here (%s); retrying would be a loop" % (tool, str(error)[:60]),
                            None, "replan", 0.9)

        if kind == "refused":
            self._bump("continue", cause, False)
            return Decision("continue", cause,
                            "%s was refused by the game's rules; replaying it cannot succeed" % tool,
                            None, "continue", 0.7)

        if kind == "action":
            self._bump("continue", cause, False)
            return Decision("continue", cause,
                            "%s was refused in-game; the next call beats a retry" % tool,
                            None, "continue", 0.6)

        if kind == "structural":
            self._bump("replan", "unavailable", False)
            self.replans += 1
            self._failures[tool] = 0
            return Decision("replan", "unavailable",
                            "%s cannot succeed here (%s); retrying would be a loop" % (tool, str(error)[:60]),
                            None, "replan", 0.9)

        if tool == "quest.advance" and isinstance(args, dict) and args.get("close"):
            self._bump("replan", cause, False)
            self.replans += 1
            return Decision("replan", cause,
                            "a close is not retried; the next observation says whether it took",
                            None, "replan", 0.6)

        if tool == "quest.advance" and isinstance(args, dict) and (args.get("reply") is not None or args.get("reply_text") is not None):
            self._bump("continue", cause, False)
            return Decision("continue", cause,
                            "dialogue replies are not retried; the next observation determines the next reply",
                            None, "continue", 0.7)

        strategy, score = self._best_strategy(cause)
        if self._retries.get(tool, 0) < self.max_retries and score < 0.5:
            self._retries[tool] = self._retries.get(tool, 0) + 1
            self._bump("retry", cause, False)
            return Decision("retry", cause,
                            "first failure of %s; one retry before changing approach" % tool,
                            None, "retry", 0.4)

        hint = RECOVERY.get(cause) or RECOVERY["unknown"]
        if hint is not None:
            self._bump("recover", cause, False)
            return Decision("recover", cause,
                            "recovering from %s via %s" % (cause, hint["tool"]),
                            dict(hint), strategy, max(0.4, score))
        self._bump("replan", cause, False)
        self.replans += 1
        return Decision("replan", cause, "no recovery for %s" % cause, None, "replan", 0.6)

    # -- memory -----------------------------------------------------------

    def observe_outcome(self, decision: Decision, next_verdict: Any,
                        outcome_id: Optional[str] = None) -> None:
        key = "%s:%s" % (decision.cause, decision.strategy or decision.action)
        stat = self._strategies.setdefault(key, StrategyStat())
        if outcome_id is None:
            stat.attempts += 1
            if getattr(next_verdict, "verdict", next_verdict) == "advanced":
                stat.successes += 1
            return
        previous = self._outcome_credit.get(outcome_id)
        if previous is not None and previous["strategy"] != key:
            raise ValueError("an outcome cannot credit two repair decisions")
        self._outcome_credit.setdefault(outcome_id, {"strategy": key, "verdict": None})
        self.revise_outcome(outcome_id, next_verdict)
        while len(self._outcome_credit) > 64:
            del self._outcome_credit[next(iter(self._outcome_credit))]

    def revise_outcome(self, outcome_id: str, next_verdict: Any) -> bool:
        credit = self._outcome_credit.get(outcome_id)
        if credit is None:
            return False
        verdict = getattr(next_verdict, "verdict", next_verdict)
        verdict = verdict if verdict in ("advanced", "failed") else None
        previous = credit["verdict"]
        if verdict == previous:
            return False
        stat = self._strategies[credit["strategy"]]
        if previous is not None:
            stat.attempts -= 1
            stat.successes -= int(previous == "advanced")
        if verdict is not None:
            stat.attempts += 1
            stat.successes += int(verdict == "advanced")
        credit["verdict"] = verdict
        return True

    def _best_strategy(self, cause: str) -> Tuple[str, float]:
        best, score = "recover", 0.0
        prefix = cause + ":"
        for key, stat in self._strategies.items():
            if key.startswith(prefix):
                s = stat.score()
                if s > score:
                    best, score = key.split(":", 1)[1], s
        return best, score

    def seed_from_store(self, store: Any, prefix: str = "repair:") -> int:
        if store is None:
            return 0
        seeded = 0
        for key, posterior in getattr(store, "params", {}).items():
            if not key.startswith(prefix) or getattr(posterior, "kind", "") != "beta":
                continue
            rest = key[len(prefix):]
            if ":" not in rest:
                continue
            cause, strategy = rest.split(":", 1)
            try:
                hits, misses = posterior.observed()
            except AttributeError:
                continue
            attempts = int(round(hits + misses))
            successes = int(round(hits))
            if attempts <= 0:
                continue
            stat = self._strategies.get(rest)
            if stat is None:
                self._strategies[rest] = StrategyStat(attempts=attempts, successes=successes)
                seeded += 1
            elif attempts > stat.attempts:
                stat.attempts = attempts
                stat.successes = successes
                seeded += 1
        return seeded

    def _bump(self, action: str, cause: str, ok: bool) -> None:
        self._history.append({"t": time.time(), "action": action, "cause": cause, "ok": ok})
        if len(self._history) > 500:
            del self._history[:200]

    def _is_fresh(self, after: Optional[Dict[str, Any]], now: float) -> bool:
        if not isinstance(after, dict) or not after:
            return False
        if self._last_obs is None:
            return True
        if after == self._last_obs and (now - self._last_obs_at) < 3.0:
            return False
        return True
