"""Experience store: every parameter is a posterior, updated from real outcomes.

Principle
---------
Nothing in the planner should be a constant that someone guessed. Every quantity
that the game can measure is stored as an **exponentially-weighted conjugate
posterior**, updated in O(1) from a single observed event:

    drop rate          Beta(a, b)            hit / miss per kill
    kills per minute   Gamma(count, minutes)  a Poisson process
    duration (any)     log-normal (n, Σlog x, Σlog²x)   robust to corpse runs
    market price       log-normal + prior      drifts, so it forgets fast

Why conjugates instead of gradient descent
------------------------------------------
There is no training step to pay for. An update is a handful of float adds, so
the "training" is the experience itself:

    cost per observation   ~1 µs, no GPU, no replay buffer, no batch
    state per parameter    3–5 floats (a few hundred KB for the whole game)
    cold start             falls back to the prior, then shrinks toward data

The same mechanism handles recency: sufficient statistics are multiplied by
`0.5 ** (dt / half_life)` before each update, so week-old experience fades out of
a world where prices and level bands move. That is the only "learning rate" here,
and it is expressed in days, not steps.

What this store must NOT learn
------------------------------
Feasibility (a level-1 cannot fight a level-200 monster), safety limits, and the
tool schema are hard rules. Learning those online means a catastrophic action can
teach the wrong lesson. See ``docs/LEARNING.md``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.paths import app_data_root

DEFAULT_LOG = app_data_root() / "planning" / "kb" / "experience.jsonl"
DEFAULT_SNAPSHOT = DEFAULT_LOG.with_name("posteriors.json")

DAY = 86_400.0


def _finite_json_numbers(value: Any) -> bool:
    """Reject non-finite numbers, including ones nested in event metadata."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_json_numbers(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_json_numbers(item) for item in value)
    return True


def _finite_scalar(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _reject_json_constant(value: str) -> Any:
    raise ValueError("non-standard JSON number: " + value)


# ---------------------------------------------------------------------------
# posteriors
# ---------------------------------------------------------------------------


class Posterior:
    """Base class: exponentially-weighted sufficient statistics."""

    kind = "base"

    def __init__(self, half_life_days: float = 0.0) -> None:
        self.half_life = half_life_days * DAY
        self.last_ts: Optional[float] = None
        self.n = 0.0

    # -- decay ---------------------------------------------------------------

    def _decay(self, ts: float) -> None:
        if not self.half_life or self.last_ts is None:
            self.last_ts = ts
            return
        delta = ts - self.last_ts
        if delta <= 0:
            return
        factor = 0.5 ** (delta / self.half_life)
        if factor < 1e-4:
            factor = 0.0
        self._scale(factor)
        self.last_ts = ts

    def _scale(self, factor: float) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- interface -----------------------------------------------------------

    def update(self, value: float, weight: float = 1.0, ts: Optional[float] = None) -> None:
        raise NotImplementedError

    def mean(self) -> float:
        raise NotImplementedError

    def interval(self, level: float = 0.9) -> Tuple[float, float]:
        mean = self.mean()
        return mean, mean

    def sample(self, size: int = 1, rng: Any = None) -> Any:
        """Draw ``size`` samples from the posterior.

        Closed form for every subclass -- these are conjugate families, so there is no
        need for anything iterative. Used by Thompson sampling and CVaR in
        ``planning.risk``; a posterior that cannot be sampled returns its mean, which
        makes Thompson sampling degrade to greedy rather than to an error.

        Returns a numpy array of length ``size``.
        """
        import numpy as _np
        return _np.full(max(1, int(size)), float(self.mean()), dtype=float)

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Posterior":
        raise NotImplementedError

    def confidence(self) -> float:
        """0 at the prior, approaching 1 as evidence accumulates."""
        return min(1.0, self.n / 30.0)


class BetaRate(Posterior):
    """Probability of a binary outcome (drop / no drop, success / failure)."""

    kind = "beta"

    def __init__(self, alpha: float = 2.0, beta: float = 30.0,
                 half_life_days: float = 0.0) -> None:
        super().__init__(half_life_days)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.n = 0.0

    def _scale(self, factor: float) -> None:
        # Keep the prior mass intact; only observed evidence decays.
        self.alpha = 2.0 + (self.alpha - 2.0) * factor
        self.beta = 30.0 + (self.beta - 30.0) * factor
        self.n *= factor

    def update(self, value: float, weight: float = 1.0, ts: Optional[float] = None) -> None:
        self._decay(ts if ts is not None else time.time())
        hits = max(0.0, min(1.0, float(value))) * weight
        self.alpha += hits
        self.beta += max(0.0, weight - hits)
        self.n += weight

    def mean(self) -> float:
        total = self.alpha + self.beta
        return self.alpha / total if total > 0 else 0.0

    def observed(self) -> Tuple[float, float]:
        """The evidence behind the posterior, prior removed: (hits, misses).

        `_scale` keeps the prior mass (2, 30) intact and decays only what was observed, so
        subtracting it recovers the counts exactly. A caller that needs attempts and successes --
        the controller's strategy table -- can therefore adopt a posterior without a lossy
        `n * mean`, which would read the prior as evidence.
        """
        return max(0.0, self.alpha - 2.0), max(0.0, self.beta - 30.0)

    def sample(self, size: int = 1, rng: Any = None) -> Any:
        """Beta(alpha, beta). The drop-rate posterior, drawn exactly."""
        import numpy as _np
        generator = rng if rng is not None else _np.random.default_rng()
        return generator.beta(max(self.alpha, 1e-9), max(self.beta, 1e-9),
                              size=max(1, int(size)))

    def interval(self, level: float = 0.9) -> Tuple[float, float]:
        # Normal approximation to the Beta; adequate for display, not for testing.
        mean = self.mean()
        total = self.alpha + self.beta
        sd = math.sqrt(max(mean * (1 - mean), 1e-9) / max(total, 1e-9))
        z = 1.645 if level >= 0.9 else 1.0
        return max(0.0, mean - z * sd), min(1.0, mean + z * sd)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "alpha": self.alpha, "beta": self.beta,
                "n": self.n, "half_life_days": self.half_life / DAY,
                "last_ts": self.last_ts}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BetaRate":
        obj = cls(payload.get("alpha", 2.0), payload.get("beta", 30.0),
                  payload.get("half_life_days", 0.0))
        obj.n = payload.get("n", 0.0)
        obj.last_ts = payload.get("last_ts")
        return obj


class GammaRate(Posterior):
    """Rate of events over exposure time (kills per minute, kamas per minute)."""

    kind = "gamma"

    def __init__(self, shape: float = 1.0, rate: float = 1.0,
                 half_life_days: float = 0.0) -> None:
        super().__init__(half_life_days)
        self.shape = float(shape)   # prior count
        self.rate = float(rate)     # prior exposure (minutes)
        self.n = 0.0

    def _scale(self, factor: float) -> None:
        self.shape = 1.0 + (self.shape - 1.0) * factor
        self.rate = 1.0 + (self.rate - 1.0) * factor
        self.n *= factor

    def update(self, value: float, weight: float = 1.0, ts: Optional[float] = None) -> None:
        """``value`` is a rate, ``weight`` the exposure in minutes behind it."""
        self._decay(ts if ts is not None else time.time())
        exposure = max(weight, 1e-6)
        self.shape += max(0.0, float(value)) * exposure
        self.rate += exposure
        self.n += exposure

    def mean(self) -> float:
        return self.shape / self.rate if self.rate > 0 else 0.0

    def sample(self, size: int = 1, rng: Any = None) -> Any:
        """Gamma(shape, scale=1/rate). ``shape`` events over ``rate`` exposure."""
        import numpy as _np
        generator = rng if rng is not None else _np.random.default_rng()
        scale = 1.0 / self.rate if self.rate > 0 else 1.0
        return generator.gamma(max(self.shape, 1e-9), scale, size=max(1, int(size)))

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "shape": self.shape, "rate": self.rate,
                "n": self.n, "half_life_days": self.half_life / DAY,
                "last_ts": self.last_ts}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GammaRate":
        obj = cls(payload.get("shape", 1.0), payload.get("rate", 1.0),
                  payload.get("half_life_days", 0.0))
        obj.n = payload.get("n", 0.0)
        obj.last_ts = payload.get("last_ts")
        return obj


class LogNormalDuration(Posterior):
    """Positive duration in minutes. Log space keeps outliers from dominating."""

    kind = "lognormal"

    def __init__(self, prior_median: float = 10.0, prior_strength: float = 3.0,
                 prior_sigma: float = 1.0, half_life_days: float = 0.0) -> None:
        super().__init__(half_life_days)
        self.prior_log = math.log(max(prior_median, 1e-3))
        self.prior_strength = float(prior_strength)
        self.prior_sigma = float(prior_sigma)
        self.sum_log = 0.0
        self.sum_log2 = 0.0
        self.n = 0.0

    def _scale(self, factor: float) -> None:
        self.sum_log *= factor
        self.sum_log2 *= factor
        self.n *= factor

    def update(self, value: float, weight: float = 1.0, ts: Optional[float] = None) -> None:
        self._decay(ts if ts is not None else time.time())
        log_value = math.log(max(float(value), 1e-3))
        self.sum_log += log_value * weight
        self.sum_log2 += log_value * log_value * weight
        self.n += weight

    def _stats(self) -> Tuple[float, float]:
        """Posterior mean and variance of log(duration), shrunk to the prior."""
        k = self.prior_strength
        total = self.n + k
        if total <= 0:
            return self.prior_log, self.prior_sigma ** 2
        mean = (self.sum_log + k * self.prior_log) / total
        if self.n > 1:
            observed_var = max(self.sum_log2 / self.n - (self.sum_log / self.n) ** 2, 1e-4)
        else:
            observed_var = self.prior_sigma ** 2
        var = (self.n * observed_var + k * self.prior_sigma ** 2) / total
        # Shrink the variance itself when evidence is thin.
        var /= max(1.0, self.n / 3.0)
        return mean, max(var, 1e-4)

    def mean(self) -> float:
        mean_log, _var = self._stats()
        return math.exp(mean_log)

    def spread(self) -> float:
        """Multiplicative 1-sigma band, e.g. 1.8 means ±80%."""
        _mean, var = self._stats()
        return math.exp(math.sqrt(var))

    def interval(self, level: float = 0.9) -> Tuple[float, float]:
        mean_log, var = self._stats()
        z = 1.645 if level >= 0.9 else 1.0
        sd = math.sqrt(var)
        return math.exp(mean_log - z * sd), math.exp(mean_log + z * sd)

    def confidence(self) -> float:
        return min(1.0, self.n / 20.0)

    def sample(self, size: int = 1, rng: Any = None) -> Any:
        """Log-normal with the shrunk ``(mu, sigma^2)`` from ``_stats``.

        The variance is shrunk toward the prior exactly as ``mean()`` is, so a thin
        posterior draws wide -- which is what makes Thompson sampling explore a
        destination nobody has timed yet.
        """
        import numpy as _np
        generator = rng if rng is not None else _np.random.default_rng()
        mean_log, var = self._stats()
        return generator.lognormal(mean_log, math.sqrt(max(var, 1e-9)),
                                   size=max(1, int(size)))

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "sum_log": self.sum_log, "sum_log2": self.sum_log2,
                "n": self.n, "prior_log": self.prior_log,
                "prior_strength": self.prior_strength, "prior_sigma": self.prior_sigma,
                "half_life_days": self.half_life / DAY, "last_ts": self.last_ts}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "LogNormalDuration":
        obj = cls(math.exp(payload.get("prior_log", 0.0)),
                  payload.get("prior_strength", 3.0),
                  payload.get("prior_sigma", 1.0),
                  payload.get("half_life_days", 0.0))
        obj.sum_log = payload.get("sum_log", 0.0)
        obj.sum_log2 = payload.get("sum_log2", 0.0)
        obj.n = payload.get("n", 0.0)
        obj.last_ts = payload.get("last_ts")
        return obj


class NormalPosterior(Posterior):
    """Signed quantity with a normal approximation (log-ratios, residuals)."""

    kind = "normal"

    def __init__(self, prior_mean: float = 0.0, prior_strength: float = 2.0,
                 prior_sigma: float = 0.6, half_life_days: float = 0.0) -> None:
        super().__init__(half_life_days)
        self.prior_mean = float(prior_mean)
        self.prior_strength = float(prior_strength)
        self.prior_sigma = float(prior_sigma)
        self.sum_x = 0.0
        self.sum_x2 = 0.0
        self.n = 0.0

    def _scale(self, factor: float) -> None:
        self.sum_x *= factor
        self.sum_x2 *= factor
        self.n *= factor

    def update(self, value: float, weight: float = 1.0, ts: Optional[float] = None) -> None:
        self._decay(ts if ts is not None else time.time())
        self.sum_x += float(value) * weight
        self.sum_x2 += float(value) ** 2 * weight
        self.n += weight

    def _stats(self) -> Tuple[float, float]:
        k = self.prior_strength
        total = self.n + k
        mean = (self.sum_x + k * self.prior_mean) / total
        if self.n > 1:
            observed_var = max(self.sum_x2 / self.n - (self.sum_x / self.n) ** 2, 1e-6)
        else:
            observed_var = self.prior_sigma ** 2
        var = (self.n * observed_var + k * self.prior_sigma ** 2) / total
        return mean, max(var / max(1.0, self.n / 4.0), 1e-6)

    def mean(self) -> float:
        return self._stats()[0]

    def variance(self) -> float:
        return self._stats()[1]

    def interval(self, level: float = 0.9) -> Tuple[float, float]:
        mean, var = self._stats()
        z = 1.645 if level >= 0.9 else 1.0
        sd = math.sqrt(var)
        return mean - z * sd, mean + z * sd

    def confidence(self) -> float:
        return min(1.0, self.n / 10.0)

    def sample(self, size: int = 1, rng: Any = None) -> Any:
        """Normal with the shrunk mean and variance from ``_stats``."""
        import numpy as _np
        generator = rng if rng is not None else _np.random.default_rng()
        mean, var = self._stats()
        return generator.normal(mean, math.sqrt(max(var, 1e-9)), size=max(1, int(size)))

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "sum_x": self.sum_x, "sum_x2": self.sum_x2,
                "n": self.n, "prior_mean": self.prior_mean,
                "prior_strength": self.prior_strength, "prior_sigma": self.prior_sigma,
                "half_life_days": self.half_life / DAY, "last_ts": self.last_ts}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "NormalPosterior":
        obj = cls(payload.get("prior_mean", 0.0), payload.get("prior_strength", 2.0),
                  payload.get("prior_sigma", 0.6), payload.get("half_life_days", 0.0))
        obj.sum_x = payload.get("sum_x", 0.0)
        obj.sum_x2 = payload.get("sum_x2", 0.0)
        obj.n = payload.get("n", 0.0)
        obj.last_ts = payload.get("last_ts")
        return obj


_KINDS = {cls.kind: cls for cls in (BetaRate, GammaRate, LogNormalDuration, NormalPosterior)}


# ---------------------------------------------------------------------------
# events and store
# ---------------------------------------------------------------------------


@dataclass
class Event:
    """One observed outcome. This is the unit of "experience".

    ``source`` matters: simulated runs, unit tests and replays must never teach
    the production posteriors. Anything that is not ``live`` (or explicitly
    allow-listed) is dropped by the store.
    """

    kind: str
    key: str
    value: float
    weight: float = 1.0
    predicted: Optional[float] = None
    ts: float = field(default_factory=time.time)
    source: str = "live"
    context: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts": round(self.ts, 3), "kind": self.kind, "key": self.key,
            "value": round(float(self.value), 6), "weight": round(float(self.weight), 6),
            "predicted": None if self.predicted is None else round(float(self.predicted), 6),
            "source": self.source,
            "context": self.context, "meta": self.meta,
        }


class ExperienceStore:
    """Named posteriors + an append-only event log.

    The log is the source of truth: ``replay()`` rebuilds every posterior from it,
    so a corrupted snapshot is recoverable and every estimate is auditable down to
    the observation that moved it.
    """

    def __init__(
        self,
        log_path: Path = DEFAULT_LOG,
        snapshot_path: Path = DEFAULT_SNAPSHOT,
        autosave_every: int = 25,
    ) -> None:
        self.log_path = Path(log_path)
        self.snapshot_path = Path(snapshot_path)
        self.autosave_every = autosave_every
        self.params: Dict[str, Posterior] = {}
        self.outcome_credit: Dict[str, Dict[str, Any]] = {}
        self.pending: List[Event] = []
        self.events_seen = 0
        # None = accept every source (used by the closed-loop demo, which runs on
        # a throwaway store). Production sets {"live", "manual"}.
        self.sources_allowed: Optional[set] = {"live", "manual"}
        self.rejected_events = 0
        self._snapshot_log_bytes: Optional[int] = None
        self._load()
        self._recover_snapshot()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        try:
            payload = json.loads(self.snapshot_path.read_text(encoding="utf-8"),
                                 parse_constant=_reject_json_constant)
        except (ValueError, OSError, UnicodeDecodeError):
            return
        if not isinstance(payload, dict) or not _finite_json_numbers(payload):
            return
        params = payload.get("params") or {}
        if isinstance(params, dict):
            for key, blob in params.items():
                if not isinstance(key, str) or not isinstance(blob, dict):
                    continue
                kind = blob.get("kind", "")
                if not isinstance(kind, str):
                    continue
                factory = _KINDS.get(kind)
                if factory is not None:
                    try:
                        self.params[key] = factory.from_dict(blob)
                    except (TypeError, ValueError, KeyError, OverflowError, AttributeError):
                        continue
        try:
            self.events_seen = max(0, int(payload.get("events_seen") or 0))
        except (TypeError, ValueError, OverflowError):
            self.events_seen = 0
        log_bytes = payload.get("log_bytes")
        if type(log_bytes) is int and log_bytes >= 0:
            self._snapshot_log_bytes = log_bytes
        credits = payload.get("outcome_credit") or {}
        if isinstance(credits, dict):
            self.outcome_credit = {
                k: v for k, v in list(credits.items())[-256:]
                if isinstance(v, dict) and isinstance(v.get("key"), str)
                and v.get("key") in self.params
                and v.get("value") in (None, 0.0, 1.0) and type(v.get("revision")) is int}

    def _log_event_count(self) -> Optional[int]:
        """Count usable log rows when upgrading a snapshot without a byte marker."""
        if not self.log_path.exists():
            return None
        count = 0
        try:
            with self.log_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line, parse_constant=_reject_json_constant)
                    except ValueError:
                        continue
                    if (isinstance(row, dict) and _finite_json_numbers(row)
                            and isinstance(row.get("kind"), str)
                            and isinstance(row.get("key"), str)
                            and "value" in row):
                        count += 1
        except (OSError, UnicodeDecodeError):
            return None
        return count

    def _recover_snapshot(self) -> None:
        """Replay log rows missing from an old, torn, or stale snapshot."""
        try:
            log_bytes = self.log_path.stat().st_size
        except OSError:
            return
        if self._snapshot_log_bytes is not None:
            stale = log_bytes != self._snapshot_log_bytes
        else:
            log_count = self._log_event_count()
            stale = log_count is not None and log_count != self.events_seen
        if not stale:
            return
        try:
            self.replay()
        except OSError:
            # Keep the loaded snapshot if the log cannot be read right now.
            return
        try:
            self.save()
        except OSError:
            # The replayed in-memory state remains usable; a later save can retry.
            pass

    def save(self) -> None:
        self.flush_log()
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            log_bytes = self.log_path.stat().st_size
        except OSError:
            log_bytes = 0
        payload = {
            "events_seen": self.events_seen,
            "log_bytes": log_bytes,
            "params": {key: value.to_dict() for key, value in self.params.items()},
            "outcome_credit": self.outcome_credit,
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=str(self.snapshot_path.parent),
                    prefix=self.snapshot_path.name + ".", suffix=".tmp", delete=False) as handle:
                temporary = handle.name
                json.dump(payload, handle, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, str(self.snapshot_path))
            temporary = None
            self._snapshot_log_bytes = log_bytes
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def flush_log(self) -> None:
        if not self.pending:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
            for event in self.pending:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.pending.clear()

    def replay(self) -> int:
        """Rebuild every posterior from the event log. Returns events replayed."""
        if not self.log_path.exists():
            self.params.clear()
            self.outcome_credit.clear()
            self.events_seen = 0
            return 0
        # Read first so an I/O failure does not discard a usable loaded snapshot.
        with self.log_path.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        self.params.clear()
        self.outcome_credit.clear()
        self.events_seen = 0
        count = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line, parse_constant=_reject_json_constant)
                if (not isinstance(row, dict) or not _finite_json_numbers(row)
                        or not isinstance(row.get("kind"), str)
                        or not isinstance(row.get("key"), str)
                        or "value" not in row):
                    continue
                event = Event(
                    kind=row["kind"], key=row["key"], value=float(row["value"]),
                    weight=float(row.get("weight", 1.0)),
                    predicted=row.get("predicted"), ts=float(row.get("ts", 0.0)),
                    source=row.get("source", "live"),
                    context=row.get("context") if isinstance(row.get("context"), dict) else {},
                    meta=row.get("meta") if isinstance(row.get("meta"), dict) else {},
                )
                self._apply(event)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            count += 1
        self.events_seen = count
        return count

    # -- updating ------------------------------------------------------------

    def _ensure(self, key: str, kind: str, **prior: Any) -> Posterior:
        existing = self.params.get(key)
        if existing is not None and existing.kind == kind:
            return existing
        if kind == "beta":
            created: Posterior = BetaRate(**prior)
        elif kind == "gamma":
            created = GammaRate(**prior)
        elif kind == "lognormal":
            created = LogNormalDuration(**prior)
        elif kind == "normal":
            created = NormalPosterior(**prior)
        else:
            raise ValueError(f"unknown posterior kind {kind!r}")
        self.params[key] = created
        return created

    def _accepts(self, event: Event) -> bool:
        return self.sources_allowed is None or event.source in self.sources_allowed

    def _apply(self, event: Event) -> None:
        if not self._accepts(event):
            self.rejected_events += 1
            return
        posterior = self.params.get(event.key)
        if posterior is None:
            # `replay()` promises to rebuild every posterior from the log, so an unknown key has to
            # be created from the prior the event carries. Returning here instead -- which is what
            # this did -- made the claim false: a fresh store replaying its own log rebuilt nothing,
            # and the loss was silent because the event counter still advanced.
            prior = dict(event.meta.get("prior") or {})
            posterior = self._ensure(event.key, event.kind, **prior)
        if "outcome_id" in event.meta:
            self._replace_outcome(event, posterior)
        else:
            posterior.update(event.value, event.weight, event.ts)
        self.events_seen += 1

    def _replace_outcome(self, event: Event, posterior: Posterior) -> bool:
        if posterior.kind != "beta" or posterior.half_life != 0:
            raise ValueError("revisable outcomes require a non-decaying Beta posterior")
        outcome_id, revision = event.meta["outcome_id"], event.meta["revision"]
        previous = self.outcome_credit.get(outcome_id)
        if previous is not None:
            if previous["key"] != event.key:
                raise ValueError("an outcome cannot change its posterior")
            if revision <= previous["revision"]:
                return False
            value = previous["value"]
            if value is not None:
                posterior.alpha -= value
                posterior.beta -= 1.0 - value
                posterior.n -= 1.0
        value = event.value if event.meta.get("active") else None
        if value is not None:
            posterior.update(value, 1.0, event.ts)
        self.outcome_credit[outcome_id] = {"key": event.key, "revision": revision, "value": value}
        while len(self.outcome_credit) > 256:
            del self.outcome_credit[next(iter(self.outcome_credit))]
        return True

    def record_outcome(self, key: str, outcome_id: str, value: Optional[float],
                       revision: int, source: str = "live") -> Posterior:
        if ((value is not None and (not _finite_scalar(value) or value not in (0.0, 1.0)))
                or type(revision) is not int or revision < 1):
            raise ValueError("invalid outcome revision")
        event = Event(kind="beta", key=key, value=0.0 if value is None else value,
                      weight=0.0 if value is None else 1.0, source=source, ts=round(time.time(), 3),
                      meta={"outcome_id": outcome_id, "revision": revision, "active": value is not None})
        posterior = self._ensure(key, "beta")
        if not self._accepts(event):
            self.rejected_events += 1
            return posterior
        if self._replace_outcome(event, posterior):
            self.pending.append(event)
            self.events_seen += 1
            if len(self.pending) >= self.autosave_every:
                self.save()
        return posterior

    def record(self, event: Event, **prior: Any) -> Posterior:
        """Update a parameter from one real observation, creating it if needed.

        The prior is stamped into the event so `replay()` can rebuild the same posterior on a store
        that has no snapshot -- otherwise the log would record the observation but not the starting
        point it was shrunk toward, and a rebuild would land on a different number.
        """
        finite_scalars = all(_finite_scalar(value) for value in
                             (event.value, event.weight, event.ts)
                             + (() if event.predicted is None else (event.predicted,)))
        if (not finite_scalars
                or not _finite_json_numbers((event.context, event.meta))):
            self.rejected_events += 1
            return self.params.get(event.key) or self._ensure(event.key, event.kind, **prior)
        if not self._accepts(event):
            self.rejected_events += 1
            posterior = self._ensure(event.key, event.kind, **prior)
            return posterior
        if prior:
            event.meta.setdefault("prior", dict(prior))
        posterior = self._ensure(event.key, event.kind, **prior)
        posterior.update(event.value, event.weight, event.ts)
        self.events_seen += 1
        self.pending.append(event)
        if len(self.pending) >= self.autosave_every:
            self.save()
        return posterior

    # -- reading -------------------------------------------------------------

    def get(self, key: str) -> Optional[Posterior]:
        return self.params.get(key)

    def estimate(self, key: str) -> Optional[float]:
        posterior = self.params.get(key)
        return None if posterior is None else posterior.mean()

    def confidence(self, key: str) -> float:
        posterior = self.params.get(key)
        return 0.0 if posterior is None else posterior.confidence()

    def interval(self, key: str, level: float = 0.9) -> Optional[Tuple[float, float]]:
        posterior = self.params.get(key)
        return None if posterior is None else posterior.interval(level)

    def summary(self, prefix: str = "", limit: int = 20) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for key, posterior in sorted(self.params.items()):
            if prefix and not key.startswith(prefix):
                continue
            low, high = posterior.interval(0.9)
            rows.append({
                "key": key,
                "kind": posterior.kind,
                "mean": round(posterior.mean(), 4),
                "p05": round(low, 4),
                "p95": round(high, 4),
                "n": round(posterior.n, 1),
                "confidence": round(posterior.confidence(), 2),
            })
            if len(rows) >= limit:
                break
        return rows

    def __len__(self) -> int:
        return len(self.params)
