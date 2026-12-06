from __future__ import annotations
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




# --- injected by tools/build_kaggle_entry.py -------------------------------
import sys as _sys, types as _types
_ttt_module = _types.ModuleType("ttt_head")
_ttt_module.TTTHead = TTTHead
_ttt_module.from_artifact = from_artifact
_ttt_module.sigmoid = sigmoid
_ttt_module.DEFAULT_LR = DEFAULT_LR
_ttt_module.DEFAULT_STEP_CAP = DEFAULT_STEP_CAP
_ttt_module.DEFAULT_DRIFT_CAP = DEFAULT_DRIFT_CAP
_ttt_module.DEFAULT_WINDOW = DEFAULT_WINDOW
_ttt_module.DEFAULT_PATIENCE = DEFAULT_PATIENCE
_sys.modules["ttt_head"] = _ttt_module
# ---------------------------------------------------------------------------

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

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ttt_head import (DEFAULT_DRIFT_CAP, DEFAULT_LR, DEFAULT_PATIENCE,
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


# --- injected: ttt_variants -------------------------------------------------
_var_module = _types.ModuleType("ttt_variants")
_var_module.SurpriseHead = SurpriseHead
_var_module.MesaHead = MesaHead
_sys.modules["ttt_variants"] = _var_module
# ---------------------------------------------------------------------------

"""Train the map-relationship crossing scorer and export it to ONNX.

Two heads on one relational trunk:

* ``graph`` -- listwise over the candidate set, target = the borders that shorten
  the route. Exact labels from the routing index. **Its accuracy is not a
  result**: the label is exactly the supplied ``reduces`` feature, so a near-1.0
  score only proves the feature pipeline is consistent. The task exists to give
  the trunk dense supervision, since the live labels are too sparse to shape a
  representation on their own.
* ``live`` -- pointwise ``P(moved)`` on the border the loop actually asked.
  Bandit labels from `data/transitions_v2`. This is the head that earns its
  place, and it is the one scored honestly.

Both heads read the same candidate encoder, so the dense graph labels shape the
representation and the sparse live labels calibrate it. Neither head can invent a
crossing: the model only ever scores the candidates it is handed.

The run refuses to report a win it cannot support:

* the graph head is compared against the deterministic ``is_route_first_hop``
  rule, not against chance;
* the live head is scored **leave-map-out** and compared against the
  run-memory baseline (``border_fail_rate`` alone). A random split is also
  computed and printed next to it, because the gap between the two is exactly
  how much the `dest_indexed` proxy is worth -- see `agent/map_relations.py`.

Usage (local smoke test):
    python train.py --data data/map_relations --epochs 2 --out /tmp/map_attention
"""


import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

MASK_VALUE = -1e9


# -- model -----------------------------------------------------------------

class CandidateEncoder(nn.Module):
    """Per-candidate encoder: its own features plus the scene context."""

    def __init__(self, feature_dim: int, context_dim: int, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(feature_dim + context_dim, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, cand: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # cand [B, K, F]; ctx [B, C] -> broadcast over candidates
        ctx_b = ctx.unsqueeze(1).expand(-1, cand.shape[1], -1)
        h = torch.cat([cand, ctx_b], dim=-1)
        return Fn.gelu(self.norm(self.proj(h)))


class SetAttention(nn.Module):
    """Permutation-equivariant self-attention over the candidate set.

    Candidates compete with each other, which is the point: whether a border is
    good depends on what else the scene offers. The encoder is equivariant and
    the heads are per-candidate, so the model is invariant to candidate order --
    a requirement, since the client reports exits in layout order, not preference.
    """

    def __init__(self, hidden: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({
                "attn": nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True),
                "norm1": nn.LayerNorm(hidden),
                "ff": nn.Sequential(
                    nn.Linear(hidden, hidden * 2), nn.GELU(),
                    nn.Dropout(dropout), nn.Linear(hidden * 2, hidden),
                ),
                "norm2": nn.LayerNorm(hidden),
            }))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask [B, K] with 1.0 = real candidate. MultiheadAttention wants True
        # for positions to *ignore*, so invert.
        ignore = mask < 0.5
        for layer in self.layers:
            attended, _ = layer["attn"](h, h, h, key_padding_mask=ignore, need_weights=False)
            h = layer["norm1"](h + attended)
            h = layer["norm2"](h + layer["ff"](h))
        return h


class MapAttentionModel(nn.Module):
    """Frozen trunk + two heads.

    The trunk is what the offline GPU budget buys and never changes at runtime.
    The live head's weights are exported separately and re-implemented in numpy
    as a test-time-training state (`agent/ttt_head.py`), so the shipped artifact
    is a *representation* plus a starting point, not a fixed answer.
    """

    def __init__(self, feature_dim: int, context_dim: int, hidden: int = 96,
                 heads: int = 4, layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = CandidateEncoder(feature_dim, context_dim, hidden)
        self.attn = SetAttention(hidden, heads, layers, dropout)
        self.graph_head = nn.Linear(hidden, 1)
        self.live_head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def trunk(self, cand: torch.Tensor, ctx: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
        return self.attn(self.encoder(cand, ctx), mask)

    def forward(self, cand: torch.Tensor, ctx: torch.Tensor,
                mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(cand, ctx, mask)
        graph = self.graph_head(h).squeeze(-1)
        live = self.live_head(h).squeeze(-1)
        # Padded slots are not candidates. Bury them so a downstream argmax over
        # the raw tensor can never return a padding column.
        graph = graph.masked_fill(mask < 0.5, MASK_VALUE)
        live = live.masked_fill(mask < 0.5, MASK_VALUE)
        return graph, live, h

    def head_payload(self) -> Dict[str, Any]:
        """The live head's trained weights, as the TTT head's initialisation."""
        with torch.no_grad():
            return {
                "w": self.live_head.weight.detach().cpu().numpy().reshape(-1).tolist(),
                "b": float(self.live_head.bias.detach().cpu().numpy().reshape(-1)[0]),
                "hidden": self.hidden,
            }


# -- data ------------------------------------------------------------------

def load(data_dir: Path) -> Dict[str, np.ndarray]:
    path = data_dir / "map_relations.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run tools/build_map_relation_dataset.py")
    with np.load(path) as blob:
        return {k: blob[k] for k in blob.files}


def masked_auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """AUC with NaN when one class is absent (reported, never silently 0.5)."""
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return None
    # Mann-Whitney U, rank-based so it needs no sklearn.
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1, dtype=np.float64)
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0)
                 / (pos.size * neg.size))


# -- training --------------------------------------------------------------

def train_graph(model: nn.Module, data: Dict[str, np.ndarray], device: torch.device,
                epochs: int, batch: int, lr: float, seed: int) -> List[float]:
    cand = torch.tensor(data["graph_cand"], device=device)
    ctx = torch.tensor(data["graph_ctx"], device=device)
    mask = torch.tensor(data["graph_mask"], device=device)
    label = torch.tensor(data["graph_label"], device=device)

    # Hold out a slice of maps, not a slice of rows: rows from one map share
    # their candidate set, so a row split leaks the scene.
    here = data["graph_here"]
    uniq = np.unique(here)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    holdout = set(uniq[: max(1, len(uniq) // 10)].tolist())
    is_val = np.array([int(h) in holdout for h in here])
    tr = torch.tensor(~is_val, device=device)
    va = torch.tensor(is_val, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_train = int(tr.sum().item())
    steps = max(1, n_train // batch)
    history: List[float] = []

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tr_idx = torch.nonzero(tr, as_tuple=True)[0][perm]
        total = 0.0
        for step in range(steps):
            idx = tr_idx[step * batch:(step + 1) * batch]
            if idx.numel() == 0:
                continue
            logits, _, _ = model(cand[idx], ctx[idx], mask[idx])
            target = label[idx]
            weight = mask[idx]
            # Soft listwise target: several borders can share a shortest route.
            norm = target.sum(dim=1, keepdim=True).clamp(min=1.0)
            logp = Fn.log_softmax(logits, dim=1)
            loss = -((target / norm) * logp * weight).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        history.append(total / steps)
    return history


def train_live(model: nn.Module, data: Dict[str, np.ndarray], device: torch.device,
               epochs: int, batch: int, lr: float) -> List[float]:
    """Fit the live readout on a frozen trunk.

    The trunk is the part the offline budget buys once (`export()` calls it the
    *frozen* trunk, and `head_payload()` ships only the live head). Optimising it
    here as well is not a bigger fit, it is a collapse: 1,915 live rows cannot
    shape a 256-wide 4-layer attention stack, so 200 epochs on them drove the
    trunk to emit the *same* vector for every scene (measured 2026-12-06: h had
    std 2.5e-06 across rows, effective rank 1.000, and both heads then read a
    constant). The live head is linear, so freezing the trunk costs it nothing --
    `border_fail_rate` is already in its input and reaches AUC 0.9603 alone --
    and it is what the shipped numpy TTT head assumes: a fixed representation
    with a linear readout on top.
    """
    cand = torch.tensor(data["live_cand"], device=device)
    ctx = torch.tensor(data["live_ctx"], device=device)
    mask = torch.tensor(data["live_mask"], device=device)
    chosen = torch.tensor(data["live_chosen"], device=device)
    moved = torch.tensor(data["live_moved"], device=device)

    idx_all = torch.arange(cand.shape[0], device=device)
    picked = cand[idx_all, chosen]
    picked_ctx = ctx[idx_all]
    picked_mask = mask[idx_all, chosen].unsqueeze(1)
    head_params = list(model.live_head.parameters())
    trunk = [p for name, p in model.named_parameters()
             if not name.startswith("live_head.")]
    frozen = [p.requires_grad for p in trunk]
    for p in trunk:
        p.requires_grad_(False)
    opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=1e-4)
    history: List[float] = []

    try:
        # One entry per epoch, averaged over that epoch's batches -- the same
        # convention `train_graph` uses, so a reported "final loss" is the last
        # epoch's mean and not a running total.
        n_steps = max(1, (cand.shape[0] + batch - 1) // batch)
        for _epoch in range(epochs):
            model.train()
            perm = torch.randperm(cand.shape[0], device=device)
            total = 0.0
            for start in range(0, perm.numel(), batch):
                idx = perm[start:start + batch]
                if idx.numel() == 0:
                    continue
                _, live, _ = model(picked[idx].unsqueeze(1), picked_ctx[idx],
                                   picked_mask[idx])
                loss = Fn.binary_cross_entropy_with_logits(
                    live.squeeze(1), moved[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                total += float(loss.item())
            history.append(total / n_steps)
    finally:
        # Leave the flags as the caller had them: `train_graph` may run again on
        # this model (the fold loops do it in the other order, but a caller need
        # not).
        for p, was in zip(trunk, frozen):
            p.requires_grad_(was)
    return history


# -- evaluation ------------------------------------------------------------

@torch.no_grad()
def predict(model: nn.Module, cand: np.ndarray, ctx: np.ndarray, mask: np.ndarray,
            device: torch.device, batch: int = 4096,
            want_hidden: bool = False):
    """Run the model over arrays. Returns graph/live logits, plus trunk rows."""
    model.eval()
    g_out, l_out, h_out = [], [], []
    for start in range(0, cand.shape[0], batch):
        c = torch.tensor(cand[start:start + batch], device=device)
        x = torch.tensor(ctx[start:start + batch], device=device)
        m = torch.tensor(mask[start:start + batch], device=device)
        g, l, h = model(c, x, m)
        g_out.append(g.cpu().numpy())
        l_out.append(l.cpu().numpy())
        if want_hidden:
            h_out.append(h.cpu().numpy())
    graph = np.concatenate(g_out)
    live = np.concatenate(l_out)
    if want_hidden:
        return graph, live, np.concatenate(h_out)
    return graph, live


def evaluate_graph(model: nn.Module, data: Dict[str, np.ndarray],
                   device: torch.device, feature_names: List[str]) -> Dict[str, object]:
    logits, _ = predict(model, data["graph_cand"], data["graph_ctx"],
                        data["graph_mask"], device)
    mask = data["graph_mask"]
    label = data["graph_label"]

    top1 = np.argmax(logits, axis=1)
    correct = label[np.arange(label.shape[0]), top1] > 0.5
    model_acc = float(correct.mean())

    # Deterministic rule: take the border the index calls the first hop.
    try:
        col = feature_names.index("is_route_first_hop")
    except ValueError:
        col = -1
    rule_scores = data["graph_cand"][:, :, col] if col >= 0 else np.zeros_like(logits)
    rule_top1 = np.argmax(np.where(mask > 0.5, rule_scores, MASK_VALUE), axis=1)
    rule_acc = float((label[np.arange(label.shape[0]), rule_top1] > 0.5).mean())

    # Is the label recoverable from a single supplied column? If so, this head's
    # accuracy is a consistency check on the feature pipeline, not evidence that
    # the model learned a route. Measured, not asserted.
    try:
        reduces_col = feature_names.index("reduces")
        reduces = data["graph_cand"][:, :, reduces_col]
        label_from_feature = float(
            ((reduces > 0.5) == (label > 0.5))[mask > 0.5].mean())
    except ValueError:
        label_from_feature = None

    return {
        "top1_on_a_shortest_route": model_acc,
        "deterministic_first_hop_top1": rule_acc,
        "delta_vs_rule": model_acc - rule_acc,
        "label_recoverable_from_reduces_column": label_from_feature,
        "samples": int(label.shape[0]),
        "note": ("the graph label is `dest_dist < here_dist`, which is exactly the "
                 "`reduces` feature; a near-1.0 score here means the pipeline is "
                 "consistent, not that the head learned routing. The graph task "
                 "exists to give the trunk dense supervision for the live head."),
    }


def evaluate_live(model: nn.Module, data: Dict[str, np.ndarray], device: torch.device,
                  feature_names: List[str], hidden: int, layers: int, heads: int,
                  dropout: float, folds: int = 5, seed: int = 0,
                  fold_graph_epochs: int = 2, fold_graph_samples: int = 8000
                  ) -> Dict[str, object]:
    """Leave-map-out and random-split AUC side by side.

    The gap between them is the proxy's worth. Both are reported because
    reporting only the random split is how a spurious feature looks like a
    result.

    Each fold trains a **fresh** model on the graph data plus the live rows of
    the maps it keeps. Re-using the main model's weights here would be a leak:
    `train_live` has already seen every map, so a fold that only fine-tunes
    cannot unsee its own validation rows.
    """
    cand, ctx = data["live_cand"], data["live_ctx"]
    mask, chosen = data["live_mask"], data["live_chosen"]
    moved = data["live_moved"]
    here = data["live_here"]
    rows = np.arange(cand.shape[0])
    picked = cand[rows, chosen]

    try:
        col = feature_names.index("border_fail_rate")
    except ValueError:
        col = -1
    baseline = -picked[:, col] if col >= 0 else np.zeros(picked.shape[0])

    maps = np.unique(here)
    rng = np.random.default_rng(seed)
    rng.shuffle(maps)
    folds_map = np.array_split(maps, min(folds, max(2, len(maps))))
    fold_aucs: List[Optional[float]] = []
    fold_base: List[Optional[float]] = []

    feature_dim = int(cand.shape[2])
    context_dim = int(ctx.shape[1])

    for holdout in folds_map:
        held = set(int(m) for m in holdout)
        is_val = np.array([int(h) in held for h in here])
        if is_val.sum() == 0 or (~is_val).sum() == 0:
            continue

        sub = MapAttentionModel(feature_dim, context_dim, hidden=hidden,
                                heads=heads, layers=layers, dropout=dropout).to(device)
        fold_data = {k: v[~is_val] for k, v in data.items() if k.startswith("live_")}
        # A capped slice of graph rows keeps the fold affordable; the graph task
        # is dense, so a slice is enough to shape the trunk.
        g_n = data["graph_cand"].shape[0]
        g_idx = np.random.default_rng(seed + len(fold_aucs)).choice(
            g_n, size=min(fold_graph_samples, g_n), replace=False)
        for key in ("graph_cand", "graph_ctx", "graph_mask", "graph_label",
                    "graph_here", "graph_target"):
            fold_data[key] = data[key][g_idx]

        train_graph(sub, fold_data, device, fold_graph_epochs, 256, 1.5e-3, seed)
        train_live(sub, fold_data, device, epochs=8, batch=128, lr=1e-3)

        _, live = predict(sub, cand[is_val], ctx[is_val], mask[is_val], device)
        scores = live[np.arange(is_val.sum()), chosen[is_val]]
        fold_aucs.append(masked_auc(scores, moved[is_val]))
        fold_base.append(masked_auc(baseline[is_val], moved[is_val]))

    def mean(values: List[Optional[float]]) -> Optional[float]:
        clean = [v for v in values if v is not None]
        return float(np.mean(clean)) if clean else None

    _, live_all = predict(model, cand, ctx, mask, device)
    random_scores = live_all[rows, chosen]
    return {
        "leave_map_out_auc": mean(fold_aucs),
        "leave_map_out_auc_baseline": mean(fold_base),
        "leave_map_out_folds": len(fold_aucs),
        "random_split_auc": masked_auc(random_scores, moved),
        "random_split_auc_baseline": masked_auc(baseline, moved),
        "samples": int(cand.shape[0]),
        "distinct_maps": int(len(maps)),
        "note": ("random_split_auc is reported only to expose the proxy gap; "
                 "leave_map_out_auc is the number that may be acted on"),
    }


def evaluate_ttt(model: nn.Module, data: Dict[str, np.ndarray], device: torch.device,
                 hidden: int, layers: int, heads: int, dropout: float,
                 folds: int = 5, seed: int = 0, fold_graph_epochs: int = 2,
                 fold_graph_samples: int = 8000, lr: float = 0.05,
                 surprise_threshold: float = 0.01) -> Dict[str, object]:
    """Does adapting at test time beat the frozen head on maps never trained on?

    Prequential protocol: score the border, *then* learn from its outcome. Scoring
    after the update would let the head see the answer it is being graded on. The
    head resets at every segment boundary, because that is where a real run ends.

    Each fold trains a fresh trunk and head on the maps it keeps, so the held-out
    maps are unseen by the representation as well as by the head.
    """
    from ttt_head import TTTHead  # mirrored from agent/ttt_head.py; the gate pins it
    from ttt_variants import SurpriseHead  # experimental; reported, never installed by default

    cand, ctx = data["live_cand"], data["live_ctx"]
    mask, chosen = data["live_mask"], data["live_chosen"]
    moved = data["live_moved"]
    here = data["live_here"]
    segment = data["live_segment"]

    maps = np.unique(here)
    rng = np.random.default_rng(seed)
    rng.shuffle(maps)
    folds_map = np.array_split(maps, min(folds, max(2, len(maps))))

    frozen_scores: List[float] = []
    ttt_scores: List[float] = []
    surprise_scores: List[float] = []
    labels: List[float] = []
    per_fold: List[Dict[str, object]] = []
    rollbacks = 0
    fold_frozen_aucs: List[float] = []
    fold_ttt_aucs: List[float] = []
    fold_surprise_aucs: List[float] = []

    feature_dim = int(cand.shape[2])
    context_dim = int(ctx.shape[1])

    for fold_i, holdout in enumerate(folds_map):
        held = set(int(m) for m in holdout)
        is_val = np.array([int(h) in held for h in here])
        if is_val.sum() == 0 or (~is_val).sum() == 0:
            continue

        sub = MapAttentionModel(feature_dim, context_dim, hidden=hidden,
                                heads=heads, layers=layers, dropout=dropout).to(device)
        fold_data = {k: v[~is_val] for k, v in data.items() if k.startswith("live_")}
        g_n = data["graph_cand"].shape[0]
        g_idx = np.random.default_rng(seed + fold_i).choice(
            g_n, size=min(fold_graph_samples, g_n), replace=False)
        for key in ("graph_cand", "graph_ctx", "graph_mask", "graph_label",
                    "graph_here", "graph_target"):
            fold_data[key] = data[key][g_idx]
        train_graph(sub, fold_data, device, fold_graph_epochs, 256, 1.5e-3, seed)
        train_live(sub, fold_data, device, epochs=8, batch=128, lr=1e-3)

        payload = sub.head_payload()
        # Frozen head: the offline-trained weights, never updated.
        frozen_head = TTTHead(payload["w"], payload["b"], lr=0.0)
        # TTT head: same initialisation, allowed to adapt.
        ttt_head = TTTHead(payload["w"], payload["b"], lr=lr)
        # Surprise-gated variant: skips writes whose gradient is negligible.
        surprise_head = SurpriseHead(payload["w"], payload["b"], lr=lr,
                                     threshold=surprise_threshold)

        val_idx = np.nonzero(is_val)[0]
        _g, _l, hidden_rows = predict(sub, cand[val_idx], ctx[val_idx],
                                      mask[val_idx], device, want_hidden=True)

        fold_frozen: List[float] = []
        fold_ttt: List[float] = []
        fold_surprise: List[float] = []
        fold_y: List[float] = []
        last_segment: Optional[int] = None
        for row_i, data_i in enumerate(val_idx):
            if last_segment is not None and segment[data_i] != last_segment:
                ttt_head.reset()          # a new run starts from the trained weights
                surprise_head.reset()
            last_segment = int(segment[data_i])

            pick = int(chosen[data_i])
            h = hidden_rows[row_i, pick]
            y = float(moved[data_i])
            # Score first, learn second.
            fold_frozen.append(float(frozen_head.logits(h)))
            fold_ttt.append(float(ttt_head.logits(h)))
            fold_surprise.append(float(surprise_head.logits(h)))
            fold_y.append(y)
            ttt_head.update(h, y)
            surprise_head.update(h, y)

        frozen_scores.extend(fold_frozen)
        ttt_scores.extend(fold_ttt)
        surprise_scores.extend(fold_surprise)
        labels.extend(fold_y)
        rollbacks += ttt_head.n_rollbacks
        f_auc = masked_auc(np.asarray(fold_frozen), np.asarray(fold_y))
        t_auc = masked_auc(np.asarray(fold_ttt), np.asarray(fold_y))
        s_auc = masked_auc(np.asarray(fold_surprise), np.asarray(fold_y))
        if f_auc is not None:
            fold_frozen_aucs.append(f_auc)
        if t_auc is not None:
            fold_ttt_aucs.append(t_auc)
        if s_auc is not None:
            fold_surprise_aucs.append(s_auc)
        per_fold.append({
            "maps": sorted(held),
            "rows": len(val_idx),
            "frozen_auc": f_auc,
            "ttt_auc": t_auc,
            "surprise_auc": s_auc,
        })

    def mean(values: List[float]) -> Optional[float]:
        return float(np.mean(values)) if values else None

    frozen_mean = mean(fold_frozen_aucs)
    ttt_mean = mean(fold_ttt_aucs)
    surprise_mean = mean(fold_surprise_aucs)
    return {
        # Per-fold AUCs averaged. Pooling scores across folds would mix the logit
        # scales of five different models and report a number that is not a skill
        # -- the same shape of mistake as the random-split proxy.
        "frozen_auc": frozen_mean,
        "ttt_auc": ttt_mean,
        "delta": (None if frozen_mean is None or ttt_mean is None
                  else ttt_mean - frozen_mean),
        "surprise_auc": surprise_mean,
        "surprise_threshold": surprise_threshold,
        "surprise_delta": (None if frozen_mean is None or surprise_mean is None
                           else surprise_mean - frozen_mean),
        "folds": len(per_fold),
        "folds_scored": len(fold_frozen_aucs),
        "rollbacks": rollbacks,
        "rows": int(np.asarray(labels).size),
        "per_fold": per_fold,
        "pooled_auc_for_reference_only": {
            "frozen": masked_auc(np.asarray(frozen_scores), np.asarray(labels)),
            "ttt": masked_auc(np.asarray(ttt_scores), np.asarray(labels)),
            "surprise": masked_auc(np.asarray(surprise_scores), np.asarray(labels)),
            "warning": "pooled across folds; not comparable, see frozen_auc",
        },
        "protocol": ("prequential: score then update; head resets per segment; "
                     "trunk and head retrained per fold so held-out maps are unseen"),
    }


# -- export ----------------------------------------------------------------

def export(model: nn.Module, feature_dim: int, context_dim: int,
           max_candidates: int, path: Path) -> None:
    """Export the frozen trunk plus the graph head.

    The live head is deliberately **not** baked in. Its weights ship alongside as
    a JSON initialisation and are re-implemented in numpy as a test-time-training
    state, so the runtime adapts it online and the ONNX graph never has to be
    rewritten. `h` is the trunk output the TTT head consumes.
    """
    model.eval()
    # The model lives on CUDA in a GPU kernel; export dummies must match that
    # device or F.linear raises "mat1 is on cpu, other tensors on cuda:0".
    device = next(model.parameters()).device
    cand = torch.zeros(1, max_candidates, feature_dim, device=device)
    ctx = torch.zeros(1, context_dim, device=device)
    mask = torch.ones(1, max_candidates, device=device)
    kwargs = dict(
        input_names=["cand", "ctx", "mask"],
        output_names=["graph_logits", "live_logits", "h"],
        dynamic_axes={"cand": {0: "batch"}, "ctx": {0: "batch"},
                      "mask": {0: "batch"},
                      "graph_logits": {0: "batch"}, "live_logits": {0: "batch"},
                      "h": {0: "batch"}},
        opset_version=17,
    )
    # torch >= 2.9 defaults to the dynamo exporter, which needs `onnxscript`.
    # That is not a dependency this project declares, so try the new path only
    # when it is importable and otherwise fall back to the TorchScript exporter.
    try:
        import onnxscript  # noqa: F401
    except ImportError:
        torch.onnx.export(model, (cand, ctx, mask), str(path), dynamo=False, **kwargs)
        return
    try:
        torch.onnx.export(model, (cand, ctx, mask), str(path), **kwargs)
    except Exception:  # noqa: BLE001
        torch.onnx.export(model, (cand, ctx, mask), str(path), dynamo=False, **kwargs)


def _default_data_dir() -> str:
    """Where the built dataset lives, locally or mounted by Kaggle.

    Kaggle mounts a dataset under `/kaggle/input/<slug>`, but the slug is not
    guaranteed to match what the metadata asked for -- the first run of this
    kernel failed with "missing /kaggle/input/dofusfarm-map-relations/..." while
    the dataset was attached. So search the input tree for the artifact instead
    of trusting one path.
    """
    env = os.environ.get("DOFUS_MAP_RELATION_DATA")
    if env:
        return env
    local = Path("data/map_relations")
    if (local / "map_relations.npz").is_file():
        return str(local)
    root = Path("/kaggle/input")
    if root.is_dir():
        for found in sorted(root.rglob("map_relations.npz")):
            return str(found.parent)
    # Fall back to the documented path so a failure names the place we looked.
    return "/kaggle/input/dofusfarm-map-relations"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=_default_data_dir())
    ap.add_argument("--out", default=os.environ.get(
        "DOFUS_MAP_ATTENTION_OUT", "out"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--live-epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--no-ttt", dest="ttt", action="store_false",
                    help="skip the test-time-adaptation comparison")
    ap.add_argument("--ttt-lr", type=float, default=0.05)
    ap.add_argument("--ttt-surprise-threshold", type=float, default=0.01,
                    help="skip writes whose BCE gradient is smaller than this")
    ap.set_defaults(ttt=True)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data)
    data = load(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    features = manifest["features"]
    feature_names = list(features["feature_names"])
    feature_dim = int(features["feature_dim"])
    context_dim = int(features["context_dim"])
    max_candidates = int(manifest["max_candidates"])

    model = MapAttentionModel(feature_dim, context_dim, hidden=args.hidden,
                              heads=args.heads, layers=args.layers,
                              dropout=args.dropout).to(device)

    graph_loss = train_graph(model, data, device, args.epochs, args.batch,
                             args.lr, args.seed)
    live_loss: List[float] = []
    if not args.skip_live and data["live_cand"].shape[0] > 0:
        live_loss = train_live(model, data, device, args.live_epochs, 128, args.lr)

    report: Dict[str, object] = {
        "schema": "map-attention/1",
        "feature_order_hash": features["feature_order_hash"],
        "device": str(device),
        "torch": torch.__version__,
        "epochs": args.epochs,
        "graph_loss_final": graph_loss[-1] if graph_loss else None,
        "live_loss_final": live_loss[-1] if live_loss else None,
        "graph": evaluate_graph(model, data, device, feature_names),
    }
    if not args.skip_live and data["live_cand"].shape[0] > 0:
        report["live"] = evaluate_live(
            model, data, device, feature_names,
            hidden=args.hidden, layers=args.layers, heads=args.heads,
            dropout=args.dropout, seed=args.seed)
        if args.ttt:
            report["ttt"] = evaluate_ttt(
                model, data, device,
                hidden=args.hidden, layers=args.layers, heads=args.heads,
                dropout=args.dropout, seed=args.seed, lr=args.ttt_lr,
                surprise_threshold=args.ttt_surprise_threshold)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "map_attention.onnx"
    export(model, feature_dim, context_dim, max_candidates, onnx_path)
    head_path = out / "ttt_head.json"
    head_path.write_text(
        json.dumps(model.head_payload(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    report["artifact"] = {"path": onnx_path.name,
                          "bytes": onnx_path.stat().st_size,
                          "feature_dim": feature_dim,
                          "context_dim": context_dim,
                          "max_candidates": max_candidates,
                          "ttt_head": head_path.name,
                          "hidden": args.hidden}
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
