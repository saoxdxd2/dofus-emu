"""Planner with a learned tool choice instead of an if-chain.

`QuestPlanner.plan_objective` picks tools with hardcoded rules. This class keeps the same
interface but asks a small network which tool to use so the choice can be trained.

Learned: which tool. Plumbing: turning objective params into args (data movement).
Model optional: without it the deterministic planner is used.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.planner import QuestPlanner, _dead_for_fight
from agent.policy_replay import PolicyReplay
from agent.policy_replay import ToolBiasTracker, apply_tool_bias  # noqa: F401  (re-exported: test_calibration / tools/test_fit_tool_bias import them from here)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path(os.environ.get("DOFUS_TOOL_POLICY_MODEL") or (REPO_ROOT / "models" / "tool_policy.onnx"))
# Most model-proposed (not rule-offered) calls plan_objective may append per
# step. Bounds a confident-but-wrong head to three extra candidates; the
# plumbing guard (non-empty args_for_tool) decides which tools qualify.
PROPOSAL_LIMIT = 3


class NNPlanner(QuestPlanner, PolicyReplay):
    """Learned-tool-choice planner subclassing QuestPlanner.

    Uses the deployed tool-policy ONNX model (``tool_policy.onnx``, the
    266-wide dedicated head on the shared features.py featurizer) to rank
    tools; falls back to deterministic QuestPlanner when no model is loadable.
    """

    def __init__(self, level_hint: int = 60, store: Any = None,
                 stack_mode: Optional[str] = None, *, model_path: Optional[Path] = None,
                 tool_penalty: Optional[dict] = None, ordering: str = "step") -> None:
        super().__init__(level_hint=level_hint, store=store, ordering=ordering)
        self._explicit_replay_model = model_path is not None
        self._init_replay(model_path, stack_mode, tool_penalty)
        self._model = None
        self._model_path: Optional[Path] = None
        self._note = "rule (no model)"

    @property
    def note(self) -> str:
        return self._note

    @note.setter
    def note(self, value: str) -> None:
        self._note = value

    @property
    def stack_note(self) -> str:
        return f"offline stack={self.stack_mode}"

    def _ensure_model(self) -> None:
        """An explicit checkpoint is for replay; the host keeps its existing loader."""
        if self._explicit_replay_model:
            self._ensure_replay_model()
            return
        try:
            import onnxruntime as ort
        except ImportError:
            self._note = "rule (onnxruntime not installed)"
            return

        # Host path serves the 266-wide dedicated head on the shared
        # features.py featurizer (see _obs_to_features). The retired 42-wide
        # tool_policy_31.onnx needed its own hand-built featurizer here and
        # stalled the simulator at 0 quests; it is no longer loaded.
        for candidate in (
            REPO_ROOT / "models" / "tool_policy.onnx",
        ):
            if candidate.is_file():
                try:
                    self._model = ort.InferenceSession(
                        str(candidate), providers=["CPUExecutionProvider"]
                    )
                    self._model_path = candidate
                    self._note = f"model ({candidate.name})"
                    return
                except Exception:  # noqa: BLE001
                    continue
        self._note = "rule (no loadable model)"

    def plan_objective(self, quest: Dict[str, Any], step_idx: int,
                       obj: Dict[str, Any], obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Plan the next action for a quest step.

        Gets candidates from QuestPlanner, then re-ranks them with the learned
        tool-policy ONNX model when one is loaded. The model's top-scoring
        tools (up to PROPOSAL_LIMIT) are also offered when the rules did not
        propose them, provided the shared arg plumbing can build real args for
        them (empty args = not applicable to this objective, so e.g. a hunt on
        a text-only objective stays impossible).
        Falls back to the deterministic QuestPlanner ordering when no model is
        available.
        """
        candidates = super().plan_objective(quest, step_idx, obj, obs)
        if self._model is None or not candidates:
            return candidates

        # Featurize the observation into a 42-dim vector for the model.
        try:
            features = self._obs_to_features(obs, obj, step_idx=step_idx)
        except Exception:  # noqa: BLE001
            return candidates

        try:
            import numpy as np
            # The deployed artifact is float32; feeding float64 raised
            # InvalidArgument on every call and the except below silently
            # returned the rule order -- the head never actually ranked.
            x = np.asarray([features], dtype="float32")
            try:
                feed_name = self._model.get_inputs()[0].name
            except Exception:  # noqa: BLE001 -- test doubles may not expose inputs
                feed_name = "features"
            logits = self._model.run(None, {feed_name: x})[0][0]
            tool_scores = {name: float(logits[i]) for i, name in enumerate(self._tools)}
        except Exception:  # noqa: BLE001
            return candidates

        def _tool_of(call: Any) -> str:
            if isinstance(call, dict):
                return call.get("tool") or call.get("name") or ""
            return getattr(call, "tool", "") or ""

        def _args_of(call: Any) -> Any:
            if isinstance(call, dict):
                return call.get("args") or {}
            return getattr(call, "args", {}) or {}

        # Retired at this layer: rule calls whose args are plumbing-identical
        # (args == args_for_tool output for this objective). When a model is
        # loaded they are dropped and the proposal below re-offers the tool
        # exactly when the head itself rates it. Measured on val.jsonl
        # (tool_policy_31): deliver farm.start top-3 and at/above
        # quest.advance on 91.6% of farm-labelled rows; talk quest.advance
        # top-3 and at/above nav.goto on 98.4% of advance-labelled talk rows;
        # deliver quest.advance top-3 and at/above every rival on 93.7% of
        # advance-labelled (held-item) deliver rows; kill fight.join rank-1
        # on 100% of fight-labelled kill rows (67 rows); MAP_TYPES nav.goto
        # rank-1 on 100% of type-4 rows (639, all nav-labelled); travel
        # nav.goto (adjacent map_id form) rank-1 and at/above every rival on
        # 100% of 84 teacher-trajectory sim states under this head (the
        # 42-wide head measured 80.6% top-3 on deliver travel rows --
        # rejection superseded by the unified featurizer). QuestPlanner
        # keeps every branch -- it is the simulator's teacher and the
        # rule-only fallback. Args-equality is the real gate: planner-owned
        # variants (interior-room group_id joins, text-only freeform,
        # memory-picked explore directions, first-hop direction travel)
        # never match plumbing output and are never filtered.
        _spawn_wait_filtered = False
        try:
            from agent.features import DELIVER_TYPES, KILL_TYPES, MAP_TYPES, TALK_TYPES, _params
            from agent.planner_utils import args_for_tool as _args_for_tool

            if isinstance(obj, dict):
                _type_id = obj.get("type_id")
                _travel_types = TALK_TYPES | DELIVER_TYPES | KILL_TYPES | MAP_TYPES
                for _tool_name, _types in (("farm.start", DELIVER_TYPES),
                                           ("quest.advance", TALK_TYPES),
                                           ("fight.join", KILL_TYPES),
                                           ("nav.goto", _travel_types)):
                    if _type_id not in _types:
                        continue
                    _plumbing = _args_for_tool(_tool_name, quest, obj, obs)
                    if _plumbing:
                        candidates = [
                            c for c in candidates
                            if not (_tool_of(c) == _tool_name and _args_of(c) == _plumbing)
                        ]
                # Deliver quest.advance retired in both item states. Held-item
                # (93.7% top-3/at-or-above on advance-labelled rows): with the
                # item in the bag there is nothing left to gather, so the
                # decision is talk-now vs travel -- the head's. Missing-item
                # type-3 only (farm.start-labelled val rows: top-3 on 97.7%
                # and at/above quest.advance on 91.9% of 172 rows, measured
                # 2026-12-07): gather-vs-talk is the head's call, and the
                # proposal layer re-offers quest.advance itself whenever the
                # head ranks it top-3. Types 2/12 keep the anchor -- their
                # measured cover sits below the bar.
                if _type_id in DELIVER_TYPES:
                    _params_obj = _params(obj)
                    _item = (_params_obj.get("parameter1") if _type_id == 3
                             else _params_obj.get("parameter0"))
                    _inv = obs.get("inventory") or {} if isinstance(obs, dict) else {}
                    _held = _item is not None and (_inv.get(_item) or _inv.get(str(_item)))
                    if _held or (_type_id == 3 and _item is not None):
                        _plumbing = _args_for_tool("quest.advance", quest, obj, obs)
                        if _plumbing:
                            candidates = [
                                c for c in candidates
                                if not (_tool_of(c) == "quest.advance"
                                        and _args_of(c) == _plumbing)
                            ]
                # Spawn-wait snapshot retired behind the deployed head
                # (trained on spawn-delay trajectories; held-out wait cover
                # 100% -- see notes/failures.md Addendum 45): wait-vs-fight is
                # the head's call. Contained: state.snapshot may be
                # re-proposed ONLY in states where a spawn-wait was actually
                # filtered here -- an unrestricted allowlist let the
                # spawn-trained head inject wait-reads everywhere and cost
                # sim parity (119 -> 83 quests). Revive snapshots (0 HP) are
                # never filtered: different why-text, and gated by
                # _dead_for_fight regardless.
                if _type_id in KILL_TYPES and not _dead_for_fight(obs):
                    _before = len(candidates)
                    candidates = [
                        c for c in candidates
                        if not (_tool_of(c) == "state.snapshot"
                                and "waiting for a group" in str(
                                    c.get("why", "") if isinstance(c, dict) else ""))
                    ]
                    _spawn_wait_filtered = len(candidates) != _before
        except Exception:  # noqa: BLE001 -- filter is best-effort; rule candidates stand
            pass

        # Model-first proposal: offer the model's top tools even when the rules
        # did not candidate them -- args still come from the shared plumbing, and
        # only when that plumbing can build them for this objective.
        try:
            from agent.planner_utils import args_for_tool

            offered = {_tool_of(c) for c in candidates}
            # Only tools the model rates at least as highly as the best rule
            # option are proposed: a tie at the bottom of the ranking must not
            # invent candidates the model is indifferent about.
            best_offered = max(
                (tool_scores.get(name, -1e9) for name in offered), default=-1e9)
            added = 0
            for tool_name, _tool_score in sorted(tool_scores.items(), key=lambda kv: -kv[1]):
                if added >= PROPOSAL_LIMIT or _tool_score < best_offered:
                    break
                if not tool_name or tool_name in offered:
                    continue
                proposed = args_for_tool(tool_name, quest, obj, obs)
                # state.snapshot's correct args ARE {} (the wait/read action):
                # allowlisted ONLY where a spawn-wait was filtered above, so
                # the head can re-offer the wait it just declined -- never as
                # a free-floating proposal in states the teacher would act in.
                # Inapplicable tools whose plumbing returns {} (e.g.
                # fight.join on a text-only objective) stay blocked.
                if proposed or (tool_name == "state.snapshot" and _spawn_wait_filtered):
                    candidates = [*candidates,
                                  {"tool": tool_name, "args": proposed or {}}]
                    added += 1
        except Exception:  # noqa: BLE001 -- proposal is best-effort; rule candidates stand
            pass

        # Re-rank candidates by model score, keeping QuestPlanner's structure.
        def score(call: Any) -> float:
            return tool_scores.get(_tool_of(call), -1e9)

        return sorted(candidates, key=score, reverse=True)

    def _obs_to_features(self, obs: Dict[str, Any], obj: Dict[str, Any],
                         step_idx: int = 0) -> List[float]:
        """Build the 266-wide vector for the deployed dedicated head.

        One featurizer, shared with the corpus generator, the local-policy
        preview and the stack: ``features.objective_features_history`` (42
        base + 224 history block from this planner's own ObsTracker, the same
        records ``note_result`` maintains). The retired hand-built 42-wide
        vector fed a different layout than ``features.py``'s and stalled the
        simulator at 0 quests; that duplication is deleted, not kept.
        """
        from agent.features import objective_features_history
        from agent.observe import flatten

        state = flatten(obs if isinstance(obs, dict) else {})
        try:
            level = int(state.get("level") or self.level_hint or 60)
        except (TypeError, ValueError):
            level = int(getattr(self, "level_hint", 60) or 60)
        records = self.tracker.records() if getattr(self, "tracker", None) is not None else []
        return objective_features_history(obj or {}, level, step_idx, state, {}, records)

    @property
    def _tools(self) -> List[str]:
        """Tool names in the dedicated head's output order (21 learned tools)."""
        from agent.features import LEARNED_TOOLS

        return list(LEARNED_TOOLS)
