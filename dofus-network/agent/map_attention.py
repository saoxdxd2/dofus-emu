"""Runtime loader and scorer for the map-relationship crossing head.

The head answers one question: *given the borders this map actually offers, which
one should be asked?* It is a re-ranker and nothing else. Every candidate it
scores came from the caller, and every candidate it returns is one of those
inputs in a new order -- the same rule the ONNX tool-policy head follows. A
learned scorer that could name a border the client did not report would walk the
character into a wall the deterministic planner was built to avoid.

**Hybrid, not fixed.** The ONNX artifact holds a frozen trunk: the set-attention
encoder that the offline GPU budget pays for. The live head is *not* baked into
the graph. Its trained weights ship as an initialisation and are re-implemented
in numpy as a test-time-training state (`agent/ttt_head.py`), updated online from
the outcome of each border the loop asks. Leave-map-out evaluation compares the
adapting and frozen heads on maps excluded from training.

Two scores come back per candidate:

* ``graph`` -- how well the border shortens the route to the target. Dense,
  exactly labelled, and **not** a claim about the model (see the note in
  `kaggle/map_attention/train.py`).
* ``live`` -- ``P(moved)`` from the adapting head, seeded by this run's own
  outcome memory.

Without a loadable artifact the module returns ``None`` and the caller keeps its
deterministic ordering. That is the normal path for a fresh checkout, so the
absence of a model must never be an error.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent import map_relations as MR
from agent.ttt_head import TTTHead

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path(os.environ.get("DOFUS_MAP_ATTENTION_MODEL")
                     or (REPO_ROOT / "models" / "map_attention.onnx"))
SIDECAR = DEFAULT_MODEL.with_suffix(".json")
HEAD_PATH = DEFAULT_MODEL.parent / "map_attention_head.json"

MAX_CANDIDATES = 4
# Bounded so a long run cannot walk the head away from what the trunk expects.
PENDING_LIMIT = 256


class MapAttention:
    """A loaded crossing scorer. The trunk is frozen; the head adapts."""

    def __init__(self, session: Any, meta: Dict[str, Any], path: Path,
                 head: TTTHead) -> None:
        self._session = session
        self._meta = meta
        self._head = head
        self.path = path
        # Trunk rows of the borders scored but not yet resolved, keyed by
        # `(here, dest)`. An outcome arrives after the action, so the row that
        # produced a score has to survive until `observe` claims it.
        self._pending: Dict[Tuple[int, int], Any] = {}

    @property
    def meta(self) -> Dict[str, Any]:
        return dict(self._meta)

    @property
    def head(self) -> TTTHead:
        return self._head

    def score(self, here: Any, target: Any, exits: Optional[Iterable[Any]],
               **kwargs: Any) -> Optional[List[Dict[str, Any]]]:
        """Score each candidate border. None when the scene cannot be scored.

        Returns one dict per input candidate -- ``direction``, ``map_id``,
        ``graph``, ``live`` -- in the caller's order.
        """
        rows, context, candidates = MR.build(here, target, exits, **kwargs)
        if not rows:
            return []
        if len(rows) > MAX_CANDIDATES:
            # The exported graph is fixed-width. More borders than that is a
            # scene this head was not built for; say so rather than truncate
            # silently, because dropping a border is a decision the caller
            # did not ask for.
            logger.debug("map_attention: %d candidates exceeds width %d",
                         len(rows), MAX_CANDIDATES)
            return None

        import numpy as np
        cand = np.zeros((1, MAX_CANDIDATES, MR.FEATURE_DIM), dtype=np.float32)
        mask = np.zeros((1, MAX_CANDIDATES), dtype=np.float32)
        for i, row in enumerate(rows):
            cand[0, i] = row
            mask[0, i] = 1.0
        ctx = np.asarray([context], dtype=np.float32)

        try:
            graph, _frozen_live, hidden = self._session.run(
                None, {"cand": cand, "ctx": ctx, "mask": mask})
        except Exception as exc:  # noqa: BLE001
            logger.debug("map_attention: inference failed: %s", exc)
            return None

        hidden = np.asarray(hidden, dtype=np.float64)[0]
        live = self._head.logits(hidden)

        try:
            here_i = int(here)
        except (TypeError, ValueError):
            here_i = None

        out: List[Dict[str, Any]] = []
        for i, candidate in enumerate(candidates):
            out.append({
                "direction": candidate["direction"],
                "map_id": candidate["map_id"],
                "graph": float(graph[0][i]),
                "live": float(live[i]),
            })
            if here_i is not None:
                self._remember(here_i, int(candidate["map_id"]), hidden[i])
        return out

    def _remember(self, here: int, dest: int, row: Any) -> None:
        if len(self._pending) >= PENDING_LIMIT:
            # Oldest first; an unresolved border is not worth unbounded memory.
            self._pending.pop(next(iter(self._pending)))
        self._pending[(here, dest)] = row

    def observe(self, here: Any, dest: Any, moved: bool) -> Optional[Dict[str, Any]]:
        """Teach the head what the border just did. None when unresolvable.

        A border scored but never observed is simply never learned from; a border
        observed but never scored has no trunk row to learn on. Both are normal
        and neither is an error.
        """
        try:
            key = (int(here), int(dest))
        except (TypeError, ValueError):
            return None
        row = self._pending.pop(key, None)
        if row is None:
            return None
        return self._head.update(row, 1.0 if moved else 0.0)


def _validate(meta: Dict[str, Any], path: Path) -> Optional[str]:
    """Return a reason to refuse the artifact, or None when it is usable."""
    if not isinstance(meta, dict):
        return "sidecar root is not an object"
    want = MR.FEATURE_ORDER_HASH
    got = meta.get("feature_order_hash")
    if got != want:
        return ("feature order drift: artifact %s, runtime %s -- retrain, do not "
                "serve a permuted vector" % (got, want))
    expected = {
        "feature_dim": MR.FEATURE_DIM,
        "context_dim": MR.CONTEXT_DIM,
        "max_candidates": MAX_CANDIDATES,
    }
    for key, value in expected.items():
        raw = meta.get(key, -1)
        if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
            return "%s is not an integer: %r" % (key, raw)
        try:
            actual = int(raw)
        except (TypeError, ValueError, OverflowError):
            return "%s is not an integer: %r" % (key, raw)
        if actual != value:
            return "%s %s != %d" % (key, raw, value)
    return None


def load(path: Optional[Path] = None) -> Optional[MapAttention]:
    """Load the scorer, or None when there is nothing usable to load."""
    model_path = Path(path) if path is not None else DEFAULT_MODEL
    sidecar = model_path.with_suffix(".json")
    head_path = model_path.parent / (model_path.stem + "_head.json")
    if not model_path.is_file():
        return None
    if not sidecar.is_file():
        logger.debug("map_attention: %s has no sidecar; refusing", model_path.name)
        return None
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("map_attention: unreadable sidecar: %s", exc)
        return None

    reason = _validate(meta, model_path)
    if reason is not None:
        logger.warning("map_attention: refusing %s -- %s", model_path.name, reason)
        return None

    # The head is the adapting part. Without it the artifact is a trunk with no
    # way to score a border, so refusing is the honest answer, not a fallback.
    if not head_path.is_file():
        logger.warning("map_attention: %s has no head initialisation; refusing",
                       head_path.name)
        return None
    try:
        payload = json.loads(head_path.read_text(encoding="utf-8"))
        head = TTTHead(payload["w"], float(payload.get("b", 0.0)),
                       lr=float(meta.get("ttt_lr", 0.05)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("map_attention: unreadable head initialisation: %s", exc)
        return None

    try:
        import onnxruntime as ort
    except ImportError:
        logger.debug("map_attention: onnxruntime not installed")
        return None
    try:
        session = ort.InferenceSession(str(model_path),
                                       providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001
        logger.debug("map_attention: cannot open %s: %s", model_path.name, exc)
        return None
    return MapAttention(session, meta, model_path, head)


_CACHED: Optional[MapAttention] = None
_TRIED = False


def default() -> Optional[MapAttention]:
    """Cached process-wide scorer. The first call decides; later calls reuse."""
    global _CACHED, _TRIED
    if not _TRIED:
        _TRIED = True
        _CACHED = load()
    return _CACHED


def reset_cache() -> None:
    """Drop the cached scorer (tests, and a model swapped in mid-process)."""
    global _CACHED, _TRIED
    _CACHED = None
    _TRIED = False


def rank_exits(here: Any, target: Any, exits: Optional[Iterable[Any]],
               *, head: str = "live", **kwargs: Any
               ) -> Optional[List[Dict[str, Any]]]:
    """Candidates ordered best-first by ``head``, or None when unavailable.

    The returned list is a permutation of the input candidates and nothing
    else. Callers may rely on that: no border appears that the caller did not
    supply, and none disappears.
    """
    scorer = default()
    if scorer is None:
        return None
    scored = scorer.score(here, target, exits, **kwargs)
    if not scored:
        return None
    key = "live" if head == "live" else "graph"
    return sorted(scored, key=lambda row: row[key], reverse=True)


def best_exit(here: Any, target: Any, exits: Optional[Iterable[Any]],
              *, head: str = "live", **kwargs: Any
              ) -> Optional[Dict[str, Any]]:
    """The single best candidate, or None when the head cannot answer."""
    ranked = rank_exits(here, target, exits, head=head, **kwargs)
    if not ranked:
        return None
    return ranked[0]


def observe(here: Any, dest: Any, moved: bool) -> Optional[Dict[str, Any]]:
    """Teach the default scorer what a border just did.

    This is the test-time-training step. It is a no-op when no model is
    installed, so a caller never has to branch on it.
    """
    scorer = default()
    if scorer is None:
        return None
    return scorer.observe(here, dest, moved)


def head_diagnostics() -> Optional[Dict[str, Any]]:
    """How far the head has moved from its trained initialisation."""
    scorer = default()
    if scorer is None:
        return None
    return scorer.head.diagnostics()
