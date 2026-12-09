"""Pre-dispatch predicate gate for all registered tools (notes/obs_spec.md)."""
from typing import Any, Dict, Optional, Tuple


def evaluate_predicates(
    tool: str,
    args: Optional[Dict[str, Any]],
    observation: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, bool], Optional[str]]:
    """Evaluate gating predicates for *tool* given *args* and *observation*.

    Returns (predicate_dict, first_failed_predicate_or_None).
    When *observation* is None, predicates that depend on live state default to
    True so legacy/stateless callers are not broken, while explicit False
    observations block dispatch cleanly with ``blocked=<predicate>``.
    """
    obs = observation if isinstance(observation, dict) else {}
    a = args if isinstance(args, dict) else {}
    pre: Dict[str, bool] = {}

    if not obs:
        return {"connected": True}, None

    in_fight = bool(obs.get("in_fight") or obs.get("inFight"))
    ui = obs.get("ui") if isinstance(obs.get("ui"), dict) else {}

    if tool == "farm.start":
        pre["not_in_fight"] = not in_fight
        if "resources" in obs or "interactives" in obs:
            resources = obs.get("resources") if "resources" in obs else obs.get("interactives")
            pre["resource_in_range"] = bool(resources)
        if "skill_id" in a:
            pre["skill_id_valid"] = bool(a.get("skill_id"))
        elif "skills" in obs:
            pre["skill_id_valid"] = len(obs.get("skills") or []) > 0

    elif tool == "fight.join":
        pre["not_in_fight"] = not in_fight
        if "challenge_state" in obs:
            pre["challenge_state"] = bool(obs.get("challenge_state"))
        groups = obs.get("groups") or obs.get("monsters")
        if "target_id" in a or "group_id" in a:
            pre["target_id_present"] = bool(a.get("target_id") or a.get("group_id"))
        elif groups is not None:
            pre["target_id_present"] = len(groups) > 0
        if "has_damaging_spell" in obs:
            pre["has_damaging_spell"] = bool(obs.get("has_damaging_spell"))

    elif tool == "quest.advance":
        if "settling" in obs:
            pre["not_settling"] = not bool(obs.get("settling"))
        if "quest_active" in obs:
            pre["quest_active"] = bool(obs.get("quest_active"))
        dialog = obs.get("dialog") if isinstance(obs.get("dialog"), dict) else {}
        ui = obs.get("ui") if isinstance(obs.get("ui"), dict) else {}
        dialog_open = bool(
            obs.get("dialog_open")
            or obs.get("in_dialog")
            or dialog.get("open")
            or ui.get("dialog_open")
            or obs.get("dialog_options")
        )
        # Only reply/accept/close inside an open dialog require `dialog_open`.
        # Talking to an NPC or interacting (`npc_id`, `interactive_id`, `quest_id` start)
        # happens outside a dialog in order to open one.
        needs_dialog = bool(
            "reply" in a
            or "reply_text" in a
            or a.get("accept") is True
            or a.get("close") is True
        )
        if needs_dialog:
            pre["dialog_open"] = dialog_open
        if "npc_id" in a or "npcId" in a:
            pre["npc_or_step_target_present"] = bool(a.get("npc_id") or a.get("npcId"))
        elif "npcs" in obs and not obs.get("npcs") and not a.get("step_id") and not dialog_open:
            pre["npc_or_step_target_present"] = False

    elif tool in ("ui.tap", "ui.icons"):
        if ui:
            pre["panel_open"] = bool(ui.get("open_panel"))
            if tool == "ui.tap" and "icon_id" in a:
                vis = ui.get("visible_icon_ids") or []
                pre["icon_id_visible"] = a.get("icon_id") in vis

    elif tool == "inv.equip":
        if "inventory" in obs and "item_id" in a:
            inv_ids = {i.get("id") for i in (obs.get("inventory") or []) if isinstance(i, dict)}
            pre["item_in_bag"] = a.get("item_id") in inv_ids

    elif tool == "hdv.buy":
        if ui:
            pre["hdv_open"] = ui.get("open_panel") == "hdv"
        if "kamas" in obs and "price" in a:
            pre["kamas_ge_price"] = int(obs.get("kamas", 0)) >= int(a.get("price", 0))

    for k, v in pre.items():
        if not v:
            return pre, k
    return pre, None


def mask_candidates(
    candidates: list,
    observation: Optional[Dict[str, Any]],
) -> Tuple[list, list]:
    """Run every candidate (tool, args) through evaluate_predicates.

    Returns (legal_candidates, all_annotated_candidates) where each entry
    carries ``pre_vector``, ``is_legal`` and ``blocked``.

    Legality layer only: no soft ranking score is emitted here. The
    mask-only baseline score (fraction of passed predicates) is a decision
    signal computed in ``agent.policy_loop`` from ``pre_vector``.
    """
    legal = []
    annotated = []
    for cand in candidates:
        tool = cand.get("tool", "")
        args = cand.get("args") or {}
        pre_vec, blocked = evaluate_predicates(tool, args, observation)
        entry = {
            **cand,
            "pre_vector": pre_vec,
            "is_legal": blocked is None,
            "blocked": blocked,
        }
        entry.pop("mask_only_score", None)
        annotated.append(entry)
        if entry["is_legal"]:
            legal.append(entry)
    return legal, annotated
