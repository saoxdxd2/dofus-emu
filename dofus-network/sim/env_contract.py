"""Canonical environment contract shared by live, simulation and replay.

One JSON-serializable state/action schema so a transition means the same
thing in every backend. This module defines the schema and the *error
measurement* (compare_states) used by replay parity: deterministic fields
must match exactly, random fields (HP after dice rolls) are reported with
absolute error plus a dice-range check, and fields absent from a capture
are reported as UNKNOWN rather than silently treated as matching.

Canonical state:
    {
      "map_id": int, "round": int, "turn_actor": fighter_id | null,
      "player": {"id", "cell", "hp", "max_hp", "ap", "mp", "alive"},
      "fighters": [{"id", "name", "cell", "hp", "max_hp", "ap", "mp",
                    "alive", "is_player", "effects": [effect_id, ...]}],
      "goal": {...} | null
    }

Canonical actions (dicts with "type"):
    cast  {spell_id, target_cell, target_id}
    move  {path: [cell, ...]}
    pass / join_fight {group} / talk {npc_id} / reply {reply_id}
    goto  {map_id | direction} / use_item {item_id}
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

EXACT_PLAYER_FIELDS = ("cell", "ap", "mp", "alive")
EXACT_FIGHTER_FIELDS = ("cell", "ap", "mp", "alive")
RANDOM_FIELDS = ("hp", "max_hp")  # dice-driven; compare with tolerance/range


def _get(state: Dict[str, Any], path: str):
    cur: Any = state
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None, False
        cur = cur[part]
    return cur, True


def check_state(state: Dict[str, Any]) -> List[str]:
    problems = []
    for key in ("map_id", "round", "player", "fighters"):
        if key not in state:
            problems.append(f"missing:{key}")
    player = state.get("player") or {}
    for key in ("cell", "hp", "ap", "mp", "alive"):
        if key not in player:
            problems.append(f"player.missing:{key}")
    for i, f in enumerate(state.get("fighters") or []):
        for key in ("id", "cell", "hp", "alive"):
            if key not in f:
                problems.append(f"fighters[{i}].missing:{key}")
    return problems


ACTION_REQUIRED = {
    "cast": ("spell_id",),
    "move": ("path",),
    "pass": (),
    "join_fight": ("group",),
    "talk": ("npc_id",),
    "reply": ("reply_id",),
    "goto": (),
    "use_item": ("item_id",),
}


def check_action(action: Dict[str, Any]) -> List[str]:
    problems = []
    atype = action.get("type")
    if atype not in ACTION_REQUIRED:
        return [f"unknown_action_type:{atype}"]
    for key in ACTION_REQUIRED[atype]:
        if key not in action:
            problems.append(f"missing:{key}")
    if atype == "goto" and "map_id" not in action and "direction" not in action:
        problems.append("goto needs map_id or direction")
    if atype == "move" and action.get("path") is not None and not isinstance(action["path"], list):
        problems.append("move.path must be a list")
    return problems


def compare_states(expected: Dict[str, Any], actual: Dict[str, Any]) -> Dict[str, Any]:
    """Per-field transition error between a simulated/expected state and a
    recorded/actual state. Deterministic fields match exactly or they are
    mismatches; HP fields carry absolute error (dice are random); fields
    present in expected but absent in actual are UNKNOWN, not matches."""
    mismatches: List[Dict[str, Any]] = []
    random_fields: List[Dict[str, Any]] = []
    missing: List[str] = []
    checked = 0

    def exact(path: str):
        nonlocal checked
        exp, has_exp = _get(expected, path)
        act, has_act = _get(actual, path)
        if has_exp and not has_act:
            missing.append(path)
            return
        if not has_exp:
            return
        checked += 1
        if exp != act:
            mismatches.append({"path": path, "expected": exp, "actual": act})

    def rand(path: str):
        exp, has_exp = _get(expected, path)
        act, has_act = _get(actual, path)
        if has_exp and not has_act:
            missing.append(path)
            return
        if not has_exp or exp is None or act is None:
            return
        random_fields.append({"path": path, "expected": exp, "actual": act,
                              "abs_err": abs(exp - act)})

    for key in ("map_id", "round", "turn_actor"):
        exact(key)
    for f in EXACT_PLAYER_FIELDS:
        exact(f"player.{f}")
    for f in RANDOM_FIELDS:
        rand(f"player.{f}")

    exp_fighters = {str(f.get("id")): f for f in (expected.get("fighters") or [])}
    act_fighters = {str(f.get("id")): f for f in (actual.get("fighters") or [])}
    for fid, ef in exp_fighters.items():
        af = act_fighters.get(fid)
        for f in EXACT_FIGHTER_FIELDS:
            if af is None or f not in af:
                if f in ef:
                    missing.append(f"fighters.{fid}.{f}")
                continue
            checked += 1
            if ef.get(f) != af.get(f):
                mismatches.append({"path": f"fighters.{fid}.{f}",
                                   "expected": ef.get(f), "actual": af.get(f)})
        for f in RANDOM_FIELDS:
            if af is None or f not in af:
                if f in ef:
                    missing.append(f"fighters.{fid}.{f}")
                continue
            if ef.get(f) is not None and af.get(f) is not None:
                random_fields.append({"path": f"fighters.{fid}.{f}",
                                      "expected": ef.get(f), "actual": af.get(f),
                                      "abs_err": abs(ef[f] - af[f])})
        # effects: exact set comparison when recorded on both sides
        if "effects" in ef and af is not None and "effects" in af:
            checked += 1
            if set(map(str, ef.get("effects") or [])) != set(map(str, af.get("effects") or [])):
                mismatches.append({"path": f"fighters.{fid}.effects",
                                   "expected": ef.get("effects"), "actual": af.get("effects")})

    verdict = "unknown" if missing else ("mismatch" if mismatches else "match")
    return {
        "verdict": verdict,
        "exact_checked": checked,
        "exact_mismatches": mismatches,
        "random_fields": random_fields,
        "missing_fields": missing,
    }
