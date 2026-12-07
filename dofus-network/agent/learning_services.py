"""Learning services shared by the CLI and the multi-instance brain daemon.

One owner retains one experience store for its lifetime. Its lock serializes
posterior updates and saves from daemon threads. Separate CLI processes use
instance-scoped files because those locks cannot coordinate across processes.
Objective and schedule state belong to a single pilot, rather than to the shared
store.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import re
import threading
from functools import wraps
from pathlib import Path
from typing import Any, Optional

from agent.paths import app_data_root
from planning.experience import ExperienceStore

logger = logging.getLogger(__name__)


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


class _SharedExperienceStore(ExperienceStore):
    """The existing store with one reentrant lock for all daemon writers."""

    def __init__(self, **kwargs: Any) -> None:
        self.lock = threading.RLock()
        super().__init__(**kwargs)

    record = _locked(ExperienceStore.record)
    record_outcome = _locked(ExperienceStore.record_outcome)
    # The strategy ranker can create a prior directly before its first event.
    _ensure = _locked(ExperienceStore._ensure)
    save = _locked(ExperienceStore.save)
    flush_log = _locked(ExperienceStore.flush_log)
    replay = _locked(ExperienceStore.replay)
    estimate = _locked(ExperienceStore.estimate)
    confidence = _locked(ExperienceStore.confidence)
    interval = _locked(ExperienceStore.interval)
    summary = _locked(ExperienceStore.summary)
    __len__ = _locked(ExperienceStore.__len__)

    def get(self, key: str):
        # Readers may calculate several statistics after get() returns. Give
        # them a stable value while another pilot updates the shared posterior.
        with self.lock:
            return copy.deepcopy(super().get(key))


def _instance_key(instance: str) -> str:
    """Keep ordinary slot names compatible, and contain all other names."""
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update("%s%d" % (prefix, number)
                    for prefix in ("COM", "LPT") for number in range(1, 10))
    if (re.fullmatch(r"[A-Za-z0-9_-]{1,80}", instance)
            and instance.upper() not in reserved):
        return instance
    # A digest avoids path traversal, Windows device names, and collisions from
    # replacing every punctuation character with an underscore.
    return "instance-" + hashlib.sha256(instance.encode("utf-8")).hexdigest()


class LearningServices:
    def __init__(self, root: Optional[Path] = None, *,
                 isolate_schedule: bool = False,
                 isolate_experience: bool = False) -> None:
        self.root = Path(root) if root is not None else app_data_root()
        self.isolate_schedule = isolate_schedule
        self.isolate_experience = isolate_experience
        self._experience: Optional[_SharedExperienceStore] = None
        self._experiences: dict[str, _SharedExperienceStore] = {}
        self._lock = threading.RLock()

    def _store(self, key: str = "default") -> _SharedExperienceStore:
        with self._lock:
            if not self.isolate_experience:
                if self._experience is None:
                    self._experience = _SharedExperienceStore(
                        log_path=self.root / "experience.jsonl",
                        snapshot_path=self.root / "posteriors.json")
                return self._experience
            store = self._experiences.get(key)
            if store is None:
                # Keep the historical single-client files readable. Named
                # desktop children get separate files because their process
                # locks cannot protect a shared ExperienceStore snapshot.
                store_root = (self.root if key == "default"
                              else self.root / "experience" / key)
                store = _SharedExperienceStore(
                    log_path=store_root / "experience.jsonl",
                    snapshot_path=store_root / "posteriors.json")
                self._experiences[key] = store
            return store

    def attach(self, pilot: Any, *, enable_schedule: bool = True) -> None:
        instance = str(getattr(pilot.runtime, "instance", None) or "default")
        key = _instance_key(instance)
        try:
            from agent.objective_ledger import ObjectiveLedger

            pilot.ledger = ObjectiveLedger(
                self.root / ("objectives.%s.json" % key), instance=instance)
        except Exception as exc:  # learning availability must not block gameplay
            logger.warning("objective ledger unavailable: %s: %s", type(exc).__name__, exc)

        try:
            pilot.experience = (self._store(key) if self.isolate_experience
                               else self._store())
            # seed_from_store iterates params directly, so it participates in
            # the same lock as record()/save() from already-running siblings.
            with pilot.experience.lock:
                seeded = pilot.controller.seed_from_store(pilot.experience)
            if seeded:
                logger.info("repair table seeded with %d experience row(s)", seeded)
        except Exception as exc:  # learning availability must not block gameplay
            logger.warning("experience store unavailable: %s: %s", type(exc).__name__, exc)

        if not enable_schedule:
            pilot.schedule_tap = None
            return
        try:
            from planning.live_tap import attach as attach_schedule_tap

            # Each tap owns its current player/goal and writes graph/cache/state
            # files. Daemon pilots share experience in-process; CLI child
            # processes isolate both kinds of mutable learning state.
            tap_root = (self.root / "planning" / key
                        if self.isolate_schedule else self.root)
            pilot.schedule_tap = attach_schedule_tap(pilot.experience, root=tap_root)
        except Exception as exc:  # learning availability must not block gameplay
            logger.warning("schedule tap unavailable: %s: %s", type(exc).__name__, exc)


def save_learning(pilot: Any) -> bool:
    """Flush each available service and report whether every save succeeded."""
    saved = True
    for name in ("ledger", "experience"):
        service = getattr(pilot, name, None)
        if service is None:
            continue
        try:
            service.save()
        except Exception as exc:  # one failed save must not prevent the others
            logger.warning("%s not saved: %s: %s", name, type(exc).__name__, exc)
            saved = False
    return saved
