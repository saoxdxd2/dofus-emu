"""Experimental test-time heads: surprise gating and a locally optimal solve.

Nothing here is installed by default. These are the two ideas from the web
review that actually fit a 21-feature, at-most-4-candidate bandit:

* ``SurpriseHead`` wraps the shipped SGD head and skips writes when the
  binary-cross-entropy gradient is smaller than a threshold (Titans' surprise
  idea, stripped of the unneeded MLP and momentum).
* ``MesaHead`` keeps the MesaNet-style sufficient statistics ``G`` and ``H``
  and reads out a regularised least-squares solution ``G (H + Λ)^-1`` instead
  of taking one SGD step. There is no inner learning rate.

Both keep the shipped safety contract: joint (w, b) step cap, joint drift cap,
rollback on a worse recent window, and a reset at segment boundaries. Neither
can create a candidate -- they only score rows handed to them.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from agent.ttt_head import (DEFAULT_DRIFT_CAP, DEFAULT_LR, DEFAULT_PATIENCE,
                            DEFAULT_STEP_CAP, DEFAULT_WINDOW, TTTHead, sigmoid)


class SurpriseHead:
    """Shipped SGD head, but a predictable outcome causes no write at all."""

    def __init__(self, w: Sequence[float], b: float = 0.0, *,
                 threshold: float = 0.05, **kwargs: Any) -> None:
        self.head = TTTHead(w, b, **kwargs)
        self.threshold = float(threshold)
        self.n_skipped = 0

    def logits(self, h: np.ndarray) -> np.ndarray:
        return self.head.logits(h)

    def probabilities(self, h: np.ndarray) -> np.ndarray:
        return self.head.probabilities(h)

    def update(self, h: Sequence[float], target: float) -> Dict[str, Any]:
        row = np.asarray(h, dtype=np.float64).reshape(-1)
        y = 1.0 if float(target) > 0.5 else 0.0
        p = float(sigmoid(float(row @ self.head.w + self.head.b)))
        if abs(p - y) < self.threshold:
            self.n_skipped += 1
            return {"skipped": True, "loss_before": 0.0, "loss_after": 0.0,
                    "clipped": False, "rolled_back": False,
                    "drift": self.head.drift}
        return self.head.update(h, y)

    def reset(self) -> None:
        self.head.reset()

    @property
    def n_rollbacks(self) -> int:
        return self.head.n_rollbacks

    def diagnostics(self) -> Dict[str, Any]:
        out = self.head.diagnostics()
        out["skipped"] = self.n_skipped
        out["surprise_threshold"] = self.threshold
        return out


class MesaHead:
    """Regularised locally-optimal fast weights with the shipped caps.

    The head is a row vector ``phi`` over ``[features, 1]`` so the bias is part
    of the same joint object the caps project. ``G``/``H`` are only sufficient
    statistics: after every capped update ``G`` is re-derived from ``phi`` and
    ``H`` so the stored state and the served weights cannot disagree.
    """

    def __init__(self, w: Sequence[float], b: float = 0.0, *,
                 lam: float = 1.0, gamma: float = 1.0, beta: float = 1.0,
                 surprise_threshold: float = 0.0,
                 step_cap: float = DEFAULT_STEP_CAP,
                 drift_cap: float = DEFAULT_DRIFT_CAP,
                 window: int = DEFAULT_WINDOW,
                 patience: float = DEFAULT_PATIENCE,
                 lr: float = DEFAULT_LR) -> None:
        w0 = np.asarray(w, dtype=np.float64).reshape(-1)
        self.dim = w0.shape[0]
        self.z0 = np.concatenate([w0, [float(b)]])
        self.lam = max(float(lam), 1e-6)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.threshold = float(surprise_threshold)
        self.step_cap = float(step_cap)
        self.drift_cap = float(drift_cap)
        self.window = int(window)
        self.patience = float(patience)
        self.lr = float(lr)  # accepted for CLI parity; not used by the solver

        self.H = self.lam * np.eye(self.dim + 1)
        # H0 + Lambda = 2*lam*I, so G0 = phi0 * 2*lam gives phi0 exactly.
        self.G = (self.z0 * (2.0 * self.lam)).copy()
        self.phi = self.z0.copy()
        self._phi0 = self.z0.copy()
        self._good_phi = self.phi.copy()
        self._good_G = self.G.copy()
        self._good_H = self.H.copy()
        self._losses: List[float] = []
        self._baseline: Optional[float] = None
        self.n_updates = 0
        self.n_skipped = 0
        self.n_rollbacks = 0
        self.n_clipped = 0

    @property
    def w(self) -> np.ndarray:
        return self.phi[:-1]

    @property
    def b(self) -> float:
        return float(self.phi[-1])

    @property
    def w0(self) -> np.ndarray:
        return self._phi0[:-1]

    @property
    def b0(self) -> float:
        return float(self._phi0[-1])

    @property
    def drift(self) -> float:
        return float(np.linalg.norm(self.phi - self._phi0))

    def _readout(self, H: np.ndarray, G: np.ndarray) -> np.ndarray:
        return np.asarray(G, dtype=np.float64) @ np.linalg.solve(
            H + self.lam * np.eye(self.dim + 1),
            np.eye(self.dim + 1))

    def logits(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, dtype=np.float64)
        if h.ndim == 1:
            return h @ self.w + self.b
        return h @ self.w + self.b

    def probabilities(self, h: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(h))

    def update(self, h: Sequence[float], target: float) -> Dict[str, Any]:
        row = np.asarray(h, dtype=np.float64).reshape(-1)
        if row.shape != (self.dim,):
            raise ValueError("feature width %s != head width %s"
                             % (row.shape, (self.dim,)))
        z = np.concatenate([row, [1.0]])
        y = 1.0 if float(target) > 0.5 else 0.0
        p = float(sigmoid(float(self.phi @ z)))
        loss_before = -(y * math.log(max(p, 1e-12))
                        + (1.0 - y) * math.log(max(1.0 - p, 1e-12)))
        if abs(p - y) < self.threshold:
            self.n_skipped += 1
            return {"skipped": True, "loss_before": loss_before,
                    "loss_after": loss_before, "clipped": False,
                    "rolled_back": False, "drift": self.drift}

        H_cand = self.gamma * self.H + self.beta * np.outer(z, z)
        G_cand = self.gamma * self.G + self.beta * y * z
        try:
            phi_cand = self._readout(H_cand, G_cand)
        except np.linalg.LinAlgError:
            phi_cand = self.phi.copy()

        step = phi_cand - self.phi
        clipped = False
        step_norm = float(np.linalg.norm(step))
        if step_norm > self.step_cap > 0:
            step *= self.step_cap / step_norm
            clipped = True
        candidate = self.phi + step
        drift = float(np.linalg.norm(candidate - self._phi0))
        if drift > self.drift_cap > 0:
            candidate = self._phi0 + (candidate - self._phi0) * (
                self.drift_cap / drift)
            clipped = True

        self.phi = candidate
        self.H = H_cand
        # Re-derive G so phi = G (H + Lambda)^-1 remains true after projection.
        self.G = self.phi @ (self.H + self.lam * np.eye(self.dim + 1))
        self.n_updates += 1
        if clipped:
            self.n_clipped += 1

        p_after = float(sigmoid(float(self.phi @ z)))
        loss_after = -(y * math.log(max(p_after, 1e-12))
                       + (1.0 - y) * math.log(max(1.0 - p_after, 1e-12)))
        self._losses.append(loss_after)
        rolled = self._maybe_rollback()
        if rolled:
            p_now = float(sigmoid(float(self.phi @ z)))
            loss_after = -(y * math.log(max(p_now, 1e-12))
                           + (1.0 - y) * math.log(max(1.0 - p_now, 1e-12)))
        return {"skipped": False, "loss_before": loss_before,
                "loss_after": loss_after, "clipped": clipped,
                "rolled_back": rolled, "drift": self.drift}

    def _maybe_rollback(self) -> bool:
        if len(self._losses) < self.window:
            return False
        recent = float(np.mean(self._losses[-self.window:]))
        if self._baseline is None:
            self._baseline = recent
            self._save_good()
            return False
        if recent > self._baseline * (1.0 + self.patience):
            self.phi = self._good_phi.copy()
            self.G = self._good_G.copy()
            self.H = self._good_H.copy()
            self._losses.clear()
            self._baseline = None
            self.n_rollbacks += 1
            return True
        if recent < self._baseline:
            self._baseline = recent
            self._save_good()
        return False

    def _save_good(self) -> None:
        self._good_phi = self.phi.copy()
        self._good_G = self.G.copy()
        self._good_H = self.H.copy()

    def reset(self) -> None:
        self.phi = self._phi0.copy()
        self.H = self.lam * np.eye(self.dim + 1)
        self.G = (self._phi0 * (2.0 * self.lam)).copy()
        self._save_good()
        self._losses.clear()
        self._baseline = None

    def diagnostics(self) -> Dict[str, Any]:
        recent = self._losses[-self.window:] if self._losses else []
        return {"updates": self.n_updates, "rollbacks": self.n_rollbacks,
                "clipped": self.n_clipped, "skipped": self.n_skipped,
                "drift": self.drift, "drift_cap": self.drift_cap,
                "recent_loss": float(np.mean(recent)) if recent else None,
                "lam": self.lam, "gamma": self.gamma, "beta": self.beta,
                "surprise_threshold": self.threshold}
