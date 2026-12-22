"""User-command contract: intent + slots (rule baseline or learned model).

`parse_command(text)` is the rule baseline; `parse_command(text, model=...)` asks a
model first and falls back when unsure. A model only needs
`predict(text) -> {"intent","slots","confidence"}`. This schema is the one contract
shared by rules, dataset, shadow log, and learned model.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from agent.planner import _goal_mode

logger = logging.getLogger(__name__)

INTENTS = ("stop", "follow", "travel", "quest", "farm", "fight", "inventory", "market", "chat", "knowledge", "state", "auto", "unknown")
SLOT_KEYS = ("action", "item", "mob", "resource", "quest_id", "npc", "objective_id", "area", "map_id", "zone", "zaap", "x", "y", "cell", "direction", "quantity", "price", "price_rule", "level_min", "dungeon_only", "all", "channel", "target", "message", "query", "kind", "reply", "close", "accept", "name")
# Legality mask: drop slots an intent cannot carry before the planner sees them.
INTENT_SLOTS = {
    "stop": {"action"}, "follow": {"name"},
    "travel": {"x", "y", "zaap", "map_id", "npc", "area", "direction", "cell"},
    "quest": {"action", "quest_id", "objective_id", "area", "level_min", "dungeon_only", "npc", "reply", "close", "accept"},
    "farm": {"action", "mob", "resource", "zone", "map_id", "quantity"},
    "fight": {"action", "target"},
    "inventory": {"action", "item", "all", "quantity", "price_rule", "price", "kind"},
    "market": {"action", "item", "quantity", "price_rule", "price"},
    "chat": {"channel", "target", "message"}, "knowledge": {"query", "kind"},
    "state": set(), "auto": set(), "unknown": set(),
}
# Canonical tool for a parsed intent/action (plumbing, not a decision). None = goal mode.
ACTION_TOOL = {
    "quest": {"run": "quest.advance", "advance": "quest.advance", "list": "quest.list"},
    "farm": {"start": "farm.start", "stop": "farm.stop"},
    "inventory": {"sell": "inv.sell", "list": "inv.list"},
    "market": {"list": "hdv.list", "scan": "hdv.scan"},
    "fight": {"join": "fight.join", "pass": "fight.pass"},
}
INTENT_TOOL = {"quest": "quest.advance", "farm": "farm.start", "inventory": "inv.list", "market": "hdv.scan", "travel": "nav.goto", "follow": "nav.follow", "stop": "safe.stop", "fight": "fight.join", "state": "state.snapshot", "knowledge": "knowledge.search", "chat": "chat.say"}


def intent_tool(intent: str, action: Any = None) -> Optional[str]:
    """The tool a parsed command would call, or None for a goal mode."""
    it = str(intent or "")
    return ACTION_TOOL.get(it, {}).get(str(action or "").lower()) or INTENT_TOOL.get(it)


# tool -> (intent, slots supplied by the tool's purpose)
TOOL_INTENT = {
    "safe.stop": ("stop", {"action": "all"}), "nav.follow": ("follow", {}),
    "fight.pass": ("fight", {"action": "pass"}), "fight.join": ("fight", {"action": "join"}),
    "nav.goto": ("travel", {}), "farm.start": ("farm", {"action": "start"}), "farm.stop": ("farm", {"action": "stop"}),
    "quest.list": ("quest", {"action": "list"}), "quest.advance": ("quest", {"action": "advance"}),
    "inv.list": ("inventory", {"action": "list"}), "inv.sell": ("inventory", {"action": "sell"}),
    "hdv.scan": ("market", {"action": "scan"}), "hdv.list": ("market", {"action": "list"}),
    "chat.say": ("chat", {}), "knowledge.search": ("knowledge", {}), "state.snapshot": ("state", {}),
}
# Tool arg name -> command slot name.
_ARG_SLOTS = {
    "monster": "mob", "npc_id": "npc", "objective_id": "objective_id", "map_id": "map_id",
    "level_min": "level_min", "dungeon_only": "dungeon_only", "price_rule": "price_rule",
    "zone": "zone", "zaap": "zaap", "item": "item", "resource": "resource", "area": "area",
    "x": "x", "y": "y", "cell": "cell", "direction": "direction", "quantity": "quantity",
    "price": "price", "all": "all", "channel": "channel", "target": "target", "query": "query",
    "kind": "kind", "text": "message", "quest_id": "quest_id", "name": "name", "reply": "reply",
    "close": "close", "accept": "accept",
}
_POLICY: Any = None
_LEARNED: Any = None
_LEARNED_TRIED = False


def _lang(text: str) -> str:
    try:
        from ai.lang_detect import detect
        found = detect(text)
        return found.lang if getattr(found, "decided", False) else "auto"
    except Exception:      # noqa: BLE001 - language is metadata, not a gate
        return "auto"


def _args_slots(args: Any) -> Dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    return {slot: value for key, value in args.items() if (slot := _ARG_SLOTS.get(key)) is not None and value is not None}


def _clean_slots(slots: Dict[str, Any]) -> Dict[str, Any]:
    """Drop tool defaults the user never asked for (so gold rows/model targets stay honest)."""
    out = {}
    for key, value in slots.items():
        if value is None or value == "" or value is False:
            continue
        if (key == "quantity" and value == 1) or (key == "price_rule" and value == "median_minus_1"):
            continue
        out[key] = value
    if "item" in out:
        out.pop("all", None)  # "sell the item" is not "sell everything"
    return out


def from_tool(tool: str, args: Any, text: str, lang: Optional[str] = None, source: str = "rule", confidence: float = 0.9) -> Dict[str, Any]:
    """The command a tool call was answering. The only tool->intent mapping."""
    intent, built_in = TOOL_INTENT.get(tool, ("unknown", {}))
    return {"text": str(text or ""), "lang": lang or _lang(str(text or "")), "intent": intent, "slots": _clean_slots({**built_in, **_args_slots(args)}), "source": source, "confidence": confidence}


def _rule_policy() -> Any:
    global _POLICY
    if _POLICY is None:
        from agent.runtime import RulePolicy
        _POLICY = RulePolicy()
    return _POLICY


def rule_parse(text: str) -> Dict[str, Any]:
    """The rule/engine baseline in the command schema.

    The hybrid prompt engine (`agent.prompt_engine`) runs first: fuzzy
    multilingual cue scoring, entity grounding, per-intent slot extraction and
    negation handling. The legacy engine/regex policy stays as a fallback so a
    phrasing the new engine declines still gets its old answer.
    """
    text = (text or "").strip()
    lang = _lang(text)
    if not text:
        return {"text": "", "lang": lang, "intent": "auto", "slots": {}, "source": "rule", "confidence": 1.0}
    try:
        from agent.prompt_engine import understand
        parsed = understand(text, allow_llm=False, source="rule").to_command()
        if parsed.get("intent") and parsed["intent"] != "unknown":
            if lang != "auto":
                parsed["lang"] = lang
            return parsed
    except Exception as exc:      # noqa: BLE001 - a broken parser must not lose the goal
        logger.debug("[commands] prompt engine failed, legacy rules: %s", exc)
    try:
        call = _rule_policy().choose(text, {}, None)
    except Exception:      # noqa: BLE001 - a broken engine must not lose the goal
        call = None
    if call is not None:
        return from_tool(getattr(call, "tool", ""), getattr(call, "args", {}), text, lang)
    mode = _goal_mode(text)
    defaults = {"auto": ("auto", {}, 0.7), "quest": ("quest", {"action": "run"}, 0.6), "farm": ("farm", {"action": "start"}, 0.6)}
    intent, slots, confidence = defaults.get(mode, ("unknown", {}, 0.0))
    return {"text": text, "lang": lang, "intent": intent, "slots": dict(slots), "source": "rule", "confidence": confidence}


def _fallback_parse(text: str) -> Dict[str, Any]:
    """Deterministic rules, or the optional LLM-assisted understanding when configured."""
    if (os.environ.get("DOFUS_PROMPT_LLM_URL") or os.environ.get("DOFUS_LLM_URL") or "").strip():
        try:
            from agent.prompt_engine import understand
            return understand(text, allow_llm=True, source="rule").to_command()
        except Exception as exc:      # noqa: BLE001 - fall back to the offline rules
            logger.debug("[commands] LLM understanding failed, offline rules: %s", exc)
    return rule_parse(text)


def _valid_prediction(prediction: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(prediction, dict):
        return None
    intent = str(prediction.get("intent") or "")
    if intent not in INTENTS or intent == "unknown":
        return None
    slots = prediction.get("slots")
    slots = {k: v for k, v in slots.items() if k in SLOT_KEYS and v is not None} if isinstance(slots, dict) else {}
    allowed = INTENT_SLOTS.get(intent)
    if allowed is not None:
        slots = {k: v for k, v in slots.items() if k in allowed}
    try:
        confidence = float(prediction.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return None
    return {"intent": intent, "slots": slots, "confidence": confidence}


def learned_model() -> Any:
    """The learned supplier for this seam, if configured (DOFUS_LEARNED_COMMAND_MODEL). Cached; never raises."""
    global _LEARNED, _LEARNED_TRIED
    if _LEARNED_TRIED:
        return _LEARNED
    _LEARNED_TRIED = True
    if os.environ.get("DOFUS_LEARNED_COMMAND_MODEL"):
        try:
            from ai.lexical_policy import load_if_configured
            _LEARNED = load_if_configured()
        except Exception:      # noqa: BLE001 - a missing model must not break the command path
            _LEARNED = None
    return _LEARNED


def model_enabled() -> bool:
    """Whether the learned model may answer (vs observe). Separate from config presence."""
    return (os.environ.get("DOFUS_COMMAND_MODEL_ENABLED") or "").strip().lower() in ("1", "true", "yes", "on")


def parse_command(text: str, model: Any = None, threshold: float = 0.55) -> Dict[str, Any]:
    """The model's answer when it is sure, otherwise the rule baseline."""
    text = (text or "").strip()
    ambient = model is None
    if ambient:
        model = learned_model()
    if model is not None:
        try:
            prediction = _valid_prediction(model.predict(text))
        except Exception:      # noqa: BLE001 - a broken model falls back
            prediction = None
        if prediction is None or (ambient and not model_enabled()):
            return _fallback_parse(text)
        if prediction["confidence"] >= threshold:
            slots = prediction["slots"]
            tool = intent_tool(prediction["intent"], slots.get("action"))
            if tool:
                try:
                    from ai.lexical_policy import ground_call
                    slots = ground_call(tool, slots, text)
                except Exception as exc:
                    logger.debug("[commands] Slot grounding failed, using fallback slots: %s", exc)
            return {"text": text, "lang": _lang(text), "intent": prediction["intent"], "slots": slots, "source": "model", "confidence": prediction["confidence"]}
    return _fallback_parse(text)
