"""Test-time-training head: the weights *are* the state.

The trunk (the set-attention encoder over relational crossing features) is
frozen and is what the offline GPU budget buys. This module holds the last
linear map, and that map is not fixed -- it is updated at inference, online, from
the outcome of the border the loop just asked.

Why this is the right shape for this problem and not a fashion:

* The live corpus covers 20 maps. A fixed head has to memorise those 20 maps'
  borders, and a border it never saw is a coin flip. A head that updates on this
  run's own outcomes learns *this run's* border reliability directly, which is
  the signal that actually generalises -- measured on the corpus, the run's own
  miss streak moves the outcome from 88.3% to 1.8%.
* The update is a rank-1 outer product on a short vector: `w -= lr * g * h`. That
  is latency-bound, not throughput-bound. A GPU wins on large parallel matmuls and
  loses on many tiny sequential ones, so the adaptive part belongs on the CPU and
  the frozen part on the GPU. This is the hybrid, not a compromise.
* No autograd. Pure numpy, one closed-form step, so the runtime dependency
  surface does not grow by a deep-learning framework.

Every guard here exists because a test-time gradient step can diverge and a
diverged head would be a worse planner than no head at all:

* ``step_cap``  -- no single update may move the weights further than this.
* ``drift_cap`` -- total movement from the trained initialisation is bounded, so
  a long run cannot wander away from what the trunk was trained to expect.
* ``roll back`` -- if the recent loss is worse than the pre-update loss by more
  than ``patience``, the weights are restored to the last good snapshot.
* Nothing here can invent a crossing. The head only produces a score per
  candidate the caller supplied; candidate construction stays upstream.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Defaults chosen to be conservative: a head that adapts slowly and can always
# be rolled back beats one that adapts fast and destabilises a live run.
DEFAULT_LR = 0.05
DEFAULT_STEP_CAP = 0.25
DEFAULT_DRIFT_CAP = 2.0
DEFAULT_WINDOW = 32
DEFAULT_PATIENCE = 0.35


def sigmoid(x: Any) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)))


class TTTHead:
    """An online-adapting linear head over the frozen trunk's representation.

    ``w0``/``b0`` are the offline-trained initialisation and are kept forever:
    drift is measured against them, and a rollback restores the last good
    snapshot rather than the initialisation, so a good run is not thrown away.
    """

    def __init__(self, w: Sequence[float], b: float = 0.0, *,
                 lr: float = DEFAULT_LR,
                 step_cap: float = DEFAULT_STEP_CAP,
                 drift_cap: float = DEFAULT_DRIFT_CAP,
                 window: int = DEFAULT_WINDOW,
                 patience: float = DEFAULT_PATIENCE) -> None:
        self.w0 = np.asarray(w, dtype=np.float64).copy()
        self.b0 = float(b)
        self.w = self.w0.copy()
        self.b = self.b0
        self.lr = float(lr)
        self.step_cap = float(step_cap)
        self.drift_cap = float(drift_cap)
        self.window = int(window)
        self.patience = float(patience)

        self._good_w = self.w.copy()
        self._good_b = self.b
        self._losses: List[float] = []
        self._baseline: Optional[float] = None
        self.n_updates = 0
        self.n_rollbacks = 0
        self.n_clipped = 0

    # -- inference ----------------------------------------------------------

    def logits(self, h: np.ndarray) -> np.ndarray:
        """Score every candidate row of ``h`` (shape ``[K, D]``)."""
        h = np.asarray(h, dtype=np.float64)
        return h @ self.w + self.b

    def probabilities(self, h: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(h))

    # -- adaptation ---------------------------------------------------------

    def update(self, h: Sequence[float], target: float) -> Dict[str, Any]:
        """One online step on the outcome of a single border.

        ``target`` is 1.0 when the crossing landed and 0.0 when it refused.
        Returns what the step did, so a caller can log or assert on it.
        """
        row = np.asarray(h, dtype=np.float64).reshape(-1)
        if row.shape != self.w.shape:
            raise ValueError("feature width %s != head width %s"
                             % (row.shape, self.w.shape))
        y = 1.0 if float(target) > 0.5 else 0.0

        logit = float(row @ self.w + self.b)
        p = float(sigmoid(logit))
        loss_before = -(y * math.log(max(p, 1e-12))
                        + (1.0 - y) * math.log(max(1.0 - p, 1e-12)))

        grad = p - y                      # dL/dlogit for binary cross-entropy
        step_w = -self.lr * grad * row
        step_b = -self.lr * grad

        # Both caps project the *joint* (w, b) step onto a ball, scaling the two
        # components by one factor. Bounding `w` alone leaves the bias free: a
        # long hostile run drove `b` to 11.7 while `w` sat exactly on its cap.
        # A joint projection bounds both and preserves the descent direction.
        step_norm = float(np.hypot(np.linalg.norm(step_w), step_b))
        clipped = False
        scale = 1.0
        if step_norm > self.step_cap > 0:
            scale = self.step_cap / step_norm
            clipped = True

        candidate_w = self.w + step_w * scale
        candidate_b = self.b + step_b * scale

        # Bound total drift from the trained initialisation. Past this the head
        # is no longer the model the trunk was trained to feed.
        drift = float(np.hypot(np.linalg.norm(candidate_w - self.w0),
                               candidate_b - self.b0))
        if drift > self.drift_cap > 0:
            back = self.drift_cap / drift
            candidate_w = self.w0 + (candidate_w - self.w0) * back
            candidate_b = self.b0 + (candidate_b - self.b0) * back
            clipped = True

        logit_after = float(row @ candidate_w + candidate_b)
        p_after = float(sigmoid(logit_after))
        loss_after = -(y * math.log(max(p_after, 1e-12))
                       + (1.0 - y) * math.log(max(1.0 - p_after, 1e-12)))

        self.w = candidate_w
        self.b = candidate_b
        self.n_updates += 1
        if clipped:
            self.n_clipped += 1
        self._losses.append(loss_after)

        rolled_back = self._maybe_rollback()
        if rolled_back:
            # The reported loss has to describe the weights the head actually
            # holds, not the candidate a rollback just discarded.
            p_now = float(sigmoid(float(row @ self.w + self.b)))
            loss_after = -(y * math.log(max(p_now, 1e-12))
                           + (1.0 - y) * math.log(max(1.0 - p_now, 1e-12)))
        return {
            "loss_before": loss_before,
            "loss_after": loss_after,
            "clipped": clipped,
            "rolled_back": rolled_back,
            "drift": self.drift,
        }

    def _maybe_rollback(self) -> bool:
        """Undo the last stretch of updates when the recent loss got worse."""
        if len(self._losses) < self.window:
            return False
        recent = float(np.mean(self._losses[-self.window:]))
        if self._baseline is None:
            self._baseline = recent
            self._good_w = self.w.copy()
            self._good_b = self.b
            return False
        if recent > self._baseline * (1.0 + self.patience):
            self.w = self._good_w.copy()
            self.b = self._good_b
            self._losses.clear()
            self._baseline = None
            self.n_rollbacks += 1
            return True
        # Track the best window seen so far; that is what a rollback returns to.
        if recent < self._baseline:
            self._baseline = recent
            self._good_w = self.w.copy()
            self._good_b = self.b
        return False

    # -- state --------------------------------------------------------------

    def reset(self) -> None:
        """Back to the offline-trained initialisation."""
        self.w = self.w0.copy()
        self.b = self.b0
        self._good_w = self.w.copy()
        self._good_b = self.b
        self._losses.clear()
        self._baseline = None

    @property
    def drift(self) -> float:
        """Joint distance from the trained initialisation, bias included."""
        return float(np.hypot(np.linalg.norm(self.w - self.w0), self.b - self.b0))

    def diagnostics(self) -> Dict[str, Any]:
        recent = self._losses[-self.window:] if self._losses else []
        return {
            "updates": self.n_updates,
            "rollbacks": self.n_rollbacks,
            "clipped": self.n_clipped,
            "drift": self.drift,
            "drift_cap": self.drift_cap,
            "recent_loss": float(np.mean(recent)) if recent else None,
            "lr": self.lr,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"w": self.w.tolist(), "b": self.b, "w0": self.w0.tolist(),
                "b0": self.b0, "diagnostics": self.diagnostics()}


def from_artifact(payload: Dict[str, Any], **kwargs: Any) -> TTTHead:
    """Build a head from an installed artifact's ``ttt_head`` block."""
    w = payload.get("w")
    if not isinstance(w, (list, tuple)) or not w:
        raise ValueError("artifact carries no head weights")
    return TTTHead(w, float(payload.get("b", 0.0)), **kwargs)
