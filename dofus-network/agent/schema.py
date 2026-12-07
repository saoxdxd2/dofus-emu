"""Canonical tool schema — the text-to-action contract.

Every ability of the agent is one tool call: ``{"tool": name, "args": {...}}``.
The schema is intentionally small and closed-vocabulary so a 100M model can
learn it exactly and a grammar-constrained decoder can make malformed calls
impossible later. Training data, the recorder and the executor all reference
these names — change a name here and every layer follows.

Backends:

* ``local``     — answered from ``data/cache/*`` (no game needed).
* ``sentinel``  — HTTP call to the Sentinel service (``127.0.0.1:8890`` by default).
* ``directive`` — emitted to the client bridge as a commander directive; the
                  in-client JS (``mobile-disguise.js``) performs it and reports
                  the result back.

Parameter ``type`` values are the training-friendly set: ``str``, ``int``,
``float``, ``bool``, ``str_list``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CAPABILITIES_FILE = REPO_ROOT / "data" / "capabilities.json"

# Languages the models are expected to speak (speech, not game locale).
SPOKEN_LANGUAGES = ("en", "fr", "es", "de")


@dataclass
class ToolSpec:
    name: str
    description: str
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    backend: str = "local"
    directive: Optional[str] = None
    returns: str = ""
    read_only: bool = False
    moves: bool = False
    lists: bool = False

    def required_params(self) -> List[str]:
        return [key for key, spec in self.params.items() if spec.get("required")]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "backend": self.backend,
            "directive": self.directive,
            "returns": self.returns,
            "read_only": self.read_only,
            "moves": self.moves,
            "lists": self.lists,
            "params": self.params,
        }


def _p(type_name: str, doc: str, required: bool = False,
       enum: Optional[List[str]] = None, default: Any = None) -> Dict[str, Any]:
    spec: Dict[str, Any] = {"type": type_name, "doc": doc, "required": required}
    if enum is not None:
        spec["enum"] = enum
    if default is not None:
        spec["default"] = default
    return spec


_BUILTIN_TOOLS: List[ToolSpec] = [
    # -- knowledge -----------------------------------------------------------
    ToolSpec(
        name="knowledge.search",
        description="Look up game knowledge (monsters, spells, quests, items, NPCs, "
                    "achievements, dungeons) in the local DofusDB cache. Use before "
                    "claiming any game fact.",
        params={
            "query": _p("str", "Free-text name or keyword, any of the 4 languages.", required=True),
            "kind": _p("str", "Entity kind to search, or 'any'.", enum=[
                "any", "monster", "spell", "quest", "item", "npc", "achievement", "dungeon"],
                default="any"),
            "limit": _p("int", "Max results.", default=5),
        },
        backend="local",
        returns="list of compact records with 'id', 'name' (localised dict) and key fields",
    ),
    ToolSpec(
        name="knowledge.remember",
        description="Record something you discovered that the cache does not know "
                    "(an NPC's map, a drop, a price, a quest prerequisite). Facts are "
                    "stored with provenance, so a wrong one can be corrected or "
                    "forgotten later. Never use this to copy the cache.",
        params={
            "kind": _p("str", "Fact kind.", required=True,
                       enum=["npc_map", "monster_drop", "item_source", "price",
                             "quest_prereq", "route", "other"]),
            "key": _p("str", "Stable key, e.g. 'npc:447' or 'item:1746'.", required=True),
            "value": _p("str", "The fact as text or JSON, e.g. '12345'.", required=True),
            "confidence": _p("float", "0-1. Use 0.9 for something you saw, 0.5 for an inference.",
                             default=0.5),
        },
        backend="local",
        returns="{'changed': bool, 'note': str}",
    ),
    ToolSpec(
        name="knowledge.forget",
        description="Delete a fact that turned out to be wrong. Use it instead of "
                    "remembering a contradicting value, so the store stays small.",
        params={
            "kind": _p("str", "Fact kind.", required=True),
            "key": _p("str", "Key of the fact to remove.", required=True),
            "reason": _p("str", "Why it is wrong (kept in the log).", default=""),
        },
        backend="local",
        returns="{'removed': bool}",
    ),
    # -- navigation ----------------------------------------------------------
    ToolSpec(
        name="nav.goto",
        description="Travel to a target: [x,y] coordinates, a zaap name, an NPC, a "
                    "map id, a cell (a specific spot on this map), or a direction "
                    "(leave by that edge).",
        params={
            "x": _p("int", "Target X coordinate."),
            "y": _p("int", "Target Y coordinate."),
            "zaap": _p("str", "Zaap name, any language."),
            "npc": _p("str", "NPC name to travel to."),
            "map_id": _p("int", "Raw map id."),
            "cell": _p("int", "Walk to this cell on the current map."),
            "direction": _p("str", "Leave by this edge of the current map.",
                            enum=["left", "right", "top", "bottom"]),
            "npc_id": _p("int", "Walk to this NPC's cell, by template id."),
            "lang": _p("str", "Reply language.", enum=["fr", "en", "es", "de"], default="fr"),
            "from_x": _p("int", "Current X (default 4)."),
            "from_y": _p("int", "Current Y (default -19)."),
        },
        backend="sentinel",
        returns="navigation path with steps; the client bridge then walks it",
    ),
    ToolSpec(
        name="nav.follow",
        description="Follow a character on the current map and through map changes. "
                    "Empty name means 'follow the order giver'.",
        params={"name": _p("str", "Character name to follow; empty = the order giver.", default="")},
        backend="directive",
        directive="FOLLOW",
        returns="directive ack",
    ),
    # -- quests --------------------------------------------------------------
    ToolSpec(
        name="quest.list",
        description="List quests suitable for a level (and optionally an area), with "
                    "start position and step objectives.",
        params={
            "area": _p("str", "Area or subarea name filter, any language (e.g. 'astrub')."),
            "level_min": _p("int", "Player level lower bound."),
            "level_max": _p("int", "Player level upper bound."),
            "dungeon_only": _p("bool", "Only dungeon quests.", default=False),
            "limit": _p("int", "Max results.", default=10),
        },
        backend="local",
        returns="list of quests with id, localised name, level range and step objectives",
    ),
    ToolSpec(
        name="quest.advance",
        description="Execute the next actionable step of a quest: navigate, talk to the "
                    "NPC, harvest, or fight as the step objective requires.",
        params={
            "quest_id": _p("int", "Quest id from quest.list.", required=True),
            # These three are read by the client handler and sent by the planner. They
            # were missing from this contract while the code used them, so the validator
            # rejected every talk and deliver call ("unknown argument(s) for
            # quest.advance: npc_id") and every ready-objective claim — the call never
            # reached the game. A contract that under-declares its own arguments blocks
            # the very thing it is meant to protect.
            "npc_id": _p("int", "Talk to this NPC, by the template id the objective carries."),
            "objective_id": _p("int", "Validate this objective. Use it to claim one the "
                                      "game already accepts (objectiveStatus 2)."),
            "reply": _p("int", "Which dialog reply to choose, by index. Defaults to 0, "
                               "which is what an unanswered NPC dialog needs."),
            "reply_text": _p("str", "Which dialog reply to choose, by the exact French text "
                                    "reported in dialog.replies. With reply, both must agree."),
            "close": _p("bool", "Close an open dialog whose reply list is empty."),
            "accept": _p("bool", "Accept the quest this dialog is offering. The page "
                                  "sends QuestStartRequestMessage only when the dialog's "
                                  "own start_quest link matches quest_id, then closes."),
        },
        backend="directive",
        directive="QUEST_ADVANCE",
        returns="per-step progress report",
    ),
    # -- farming / combat ----------------------------------------------------
    ToolSpec(
        name="farm.start",
        description="Start a farm loop: kill monster groups and/or harvest resources, "
                    "looting according to the filter, optionally auto-selling.",
        params={
            # `monster` was declared as a string name while the planner derives an int
            # id from the objective and the client does parseInt() on it. Every kill
            # objective was rejected with "farm.start.monster: expected a string" — 36.5%
            # of the knowledge base, dead at the contract. `id_or_name` accepts both
            # vocabularies: the planner's id and the encoder's name.
            "monster": _p("id_or_name", "Monster id from the objective, or a name from "
                                        "the corpus. The client needs an id; the harness "
                                        "resolves a name."),
            "resource": _p("id_or_name", "Resource id from the objective, or a name. The "
                                         "client harvests the nearest interactive element."),
            "zone": _p("str", "Area/subarea to stay inside, any language."),
            "map_id": _p("int", "Farm on one specific map."),
            "kill_count": _p("int", "Stop after this many kills.", default=100),
            "duration_min": _p("int", "Stop after this many minutes."),
            "loot_filter": _p("str_list", "Item names to keep; others can be dropped."),
            "auto_sell": _p("bool", "Auto-list kept loot on the market when bags fill.", default=False),
            "restart": _p("bool", "Start a fresh session even if the farm is already running.", default=False),
        },
        backend="directive",
        directive="FARM_START",
        returns="farm session id and live counters",
    ),
    ToolSpec(
        name="farm.stop",
        description="Stop the active farm loop and return to a safe idle state.",
        params={},
        backend="directive",
        directive="FARM_STOP",
        returns="final farm counters",
    ),
    ToolSpec(
        name="fight.join",
        description="Join a fight: a monster group containing the named monster, an "
                    "explicit group, or the nearest group.",
        params={
            # `target` was declared while the planner sent `monster` and the client read
            # `group_id` — three names with no overlap, so every fight objective was
            # rejected by the validator before it reached the game.
            "monster": _p("int", "Monster id from the objective. The group containing it "
                                 "is chosen; the client knows which group that is."),
            "group_id": _p("int", "Explicit monster-group id, when the caller has one."),
        },
        backend="directive",
        directive="AUTO_JOIN_COMBAT",
        returns="fight state",
    ),
    ToolSpec(
        name="fight.pass",
        description="Pass the current combat turn.",
        params={},
        backend="directive",
        directive="PASS_TURN",
        returns="ack",
    ),
    ToolSpec(
        name="fight.state",
        description="Read the live combat board: turn owner, fighters, cells, HP/AP/MP, "
                    "team membership, and the controlled character's spell descriptors. "
                    "The result also carries a versioned observation and a contract "
                    "naming any fact the client did not expose.",
        params={},
        backend="directive",
        directive="FIGHT_STATE",
        returns="turn, fighter and spell facts from the live client, plus observation/contract",
    ),
    ToolSpec(
        name="fight.plan",
        description="Read the live board and compute this turn's legal move-and-cast plan: "
                    "exact cell geometry, line of sight, AP/MP, cooldowns, resistances, "
                    "damage and healing. top_k > 1 also returns alternative plans "
                    "(including pass) for a ranker. Read-only; it never casts or moves anything. "
                    "Every answer carries the live observation and its contract.",
        params={
            "beam_width": _p("int", "How many partial turns to keep while searching.",
                             default=16),
            "max_actions": _p("int", "Maximum casts to consider in the plan.",
                              default=4),
            "top_k": _p("int", "Also return this many candidate plans; 1 = best only.",
                        default=1),
            "rank_with_value": _p(
                "bool", "Compatibility alias for ranker=value: rank candidates with "
                        "the learned encounter value head.",
                default=False),
            "ranker": _p(
                "str", "Which plan ranker to use. 'solver' keeps the solver order; "
                        "'value' ranks candidates with the learned value head; "
                        "'grid' uses the 30M 560-cell solver-distillation model.",
                enum=["solver", "value", "grid"], default="solver"),
        },
        backend="local",
        returns=("actions with cells/targets/AP/MP/damage, plus the normalized live "
                 "observation, its contract, and the ranker decision"),
    ),
    ToolSpec(
        name="fight.estimate",
        description="Estimate whether the controlled character can win a monster group "
                    "visible on this map: turns to kill, incoming damage, expected HP "
                    "loss, and a calibrated win probability. Read-only; it never joins "
                    "or casts.",
        params={
            "group_id": _p("int", "Monster group id from map.groups."),
            "monster": _p("id_or_name", "Monster id or name. When several visible "
                                        "groups contain it, the least favourable one "
                                        "is estimated."),
        },
        backend="local",
        returns=("p_win (null until calibrated), raw_score, expected_hp_loss and turns, "
                 "confidence, missing inputs, allowed and blocked_reason"),
    ),
    # -- inventory / market --------------------------------------------------
    ToolSpec(
        name="inv.list",
        description="List inventory contents, optionally filtered by kind.",
        params={
            "kind": _p("str", "Inventory slice.", enum=[
                "all", "resources", "equipment", "consumables", "quest_items"], default="all"),
        },
        backend="directive",
        directive="INV_LIST",
        returns="items with id, name, quantity, unit weight",
    ),
    ToolSpec(
        name="inv.sell",
        description="Sell inventory items on the market (HDV) at a price rule. Default "
                    "rule is median market price minus 1 kama.",
        params={
            "item": _p("str", "Item name; omit when all=true."),
            "all": _p("bool", "Consider the whole inventory.", default=False),
            "quantity": _p("int", "Units to sell; default 1: a bare \"sell X\" sells one "
                                   "unit, never the whole stack.", default=1),
            "min_stock": _p("int", "Keep at least this many units.", default=1),
            "price_rule": _p("str", "Pricing rule.", enum=["median_minus_1", "undercut", "fixed"],
                             default="median_minus_1"),
            "price": _p("int", "Price per unit when price_rule=fixed."),
        },
        backend="directive",
        directive="INV_SELL",
        returns="per-item listing report (price used, quantity, market depth)",
    ),
    ToolSpec(
        name="hdv.scan",
        description="Scan the market (HDV) for an item and return price statistics "
                    "(min/median/max over current listings).",
        params={
            # The client reads all six; only `item` was declared, so any caller that
            # wanted to browse by category or type was rejected at the contract.
            "item": _p("str", "Item name to look up."),
            "category": _p("int", "Market category id, when browsing rather than searching."),
            "type": _p("int", "Item type id filter."),
            "item_type": _p("int", "Alias of type."),
            "id": _p("int", "Item id filter."),
            "gid": _p("int", "Item group id filter."),
        },
        backend="directive",
        directive="HDV_SCAN",
        returns="price stats and listing count",
    ),
    ToolSpec(
        name="hdv.list",
        description="List an item for sale on the market at an explicit or rule-based price.",
        params={
            "item": _p("str", "Item name, any language.", required=True),
            "quantity": _p("int", "Units to list.", default=1),
            "price_rule": _p("str", "Pricing rule.", enum=["median_minus_1", "undercut", "fixed"],
                             default="median_minus_1"),
            "price": _p("int", "Price per unit when price_rule=fixed."),
        },
        backend="directive",
        directive="HDV_LIST",
        returns="listing confirmations",
    ),
    # -- chat / state / safety ----------------------------------------------
    ToolSpec(
        name="chat.say",
        description="Send a chat message.",
        params={
            "text": _p("str", "Message text.", required=True),
            "channel": _p("str", "Chat channel.", enum=["say", "team", "guild", "whisper"],
                          default="say"),
            "target": _p("str", "Recipient for whisper."),
        },
        backend="directive",
        directive="CHAT_SAY",
        returns="ack",
    ),
    ToolSpec(
        name="state.snapshot",
        description="Request a structured snapshot of current game state (position, "
                    "map, HP, inventory summary, active fight).",
        params={},
        backend="directive",
        directive="STATE_SNAPSHOT",
        returns="observation dict recorded into the trajectory log",
    ),
    ToolSpec(
        name="safe.stop",
        description="Emergency stop: halt farm/fight loops, stop acting, log out of "
                    "dangerous situations. Always available.",
        params={"reason": _p("str", "Why the stop was triggered.")},
        backend="directive",
        directive="SAFE_STOP",
        returns="ack",
    ),
    ToolSpec(
        name="hdv.buy",
        description="Buy a market listing at or below a maximum unit price.",
        params={
            "uid": _p("int", "Market listing id, not the item id."),
            "listing_uid": _p("int", "Alias of uid."),
            "item": _p("str", "Item name."),
            "gid": _p("int", "Item generic id."),
            "quantity": _p("int", "Units to buy.", default=1),
            "qty": _p("int", "Alias of quantity."),
            "max_price": _p("int", "Maximum unit price."),
            "price": _p("int", "Expected unit price."),
        },
        backend="directive",
        directive="HDV_BUY",
        returns="listing uid, quantity, unit price and total",
    ),
    ToolSpec(
        name="inv.equip",
        description="Equip an item through a saved inventory preset.",
        params={
            "preset_id": _p("int", "Saved inventory preset id."),
            "preset": _p("int", "Alias of preset_id."),
            "object_uid": _p("int", "Inventory object UID."),
            "slot": _p("str", "Equipment slot."),
            "remove": _p("bool", "Send ObjectSetPositionMessage with position -1; "
                                 "alias of slot -1."),
            "name": _p("str", "Item or preset name."),
        },
        backend="directive",
        directive="INV_EQUIP",
        returns="preset/object and post-state",
    ),
    ToolSpec(
        name="hdv.prices",
        description="Read or capture market prices from the server-message cache.",
        params={
            "item": _p("str", "Item name."),
            "gid": _p("int", "Item generic id."),
            "type": _p("int", "Item type id."),
            "category": _p("int", "Market category id."),
            "refresh": _p("bool", "Ask the server for the average-price table.", default=False),
        },
        backend="directive",
        directive="HDV_PRICES",
        returns="average prices and cached listing statistics",
    ),
    ToolSpec(
        name="tap.interactive",
        description="Use a visible interactive element on the current map.",
        params={
            "element_id": _p("int", "Interactive element id."),
            "elem_id": _p("int", "Alias of element_id."),
            "skill_id": _p("int", "Skill instance uid."),
            "skill_uid": _p("int", "Alias of skill_id."),
            "cell": _p("int", "Select the element on this cell."),
            "name": _p("str", "Reserved name lookup."),
        },
        backend="directive",
        directive="INTERACTIVE",
        returns="chosen element id, skill uid and cell",
    ),
    ToolSpec(
        name="ui.tap",
        description="Press the game's own UI: a menu-bar icon (Carac, Spell, Bag, Book, "
                    "Map, Help, BidHouse, DailyQuest, ...), any visible control by CSS "
                    "selector, or a control the tutorial's own hint taps by object path "
                    "(client_target: challenge, spell_upgrade_confirm, spell_plus, "
                    "charac_update, world, contextual_menu:N, npc_menu:N, trade_slot, "
                    "trade_validate, craft_slot, craft_recipe, craft_merge, craft_drag, "
                    "shop_category:N, shop_item:N, sell_info, bestiary_monster, "
                    "bestiary_drop, close:NAME). A tutorial step "
                    "that says 'open the ... interface' is completed by this press, not "
                    "by a quest claim -- claiming one of those objectives ends the "
                    "connection.",
        params={
            "menu": _p("str", "Menu icon name, e.g. 'Spell', 'Book', 'Map', 'Bag', 'Carac'."),
            "selector": _p("str", "CSS selector for any other visible control, e.g. '.shopBtn'."),
            "client_target": _p("str", "Client-object control the tutorial points at: "
                                      "'challenge', 'spell_upgrade_confirm', 'spell_plus', "
                                      "'charac_update', 'world', the later tutorials' "
                                      "controls (contextual_menu:N, npc_menu:N, trade_slot, "
                                      "trade_validate, craft_slot, craft_recipe, craft_merge, "
                                      "craft_drag, shop_category:N, shop_item:N, sell_info, "
                                      "bestiary_monster, bestiary_drop) and 'close:NAME' for "
                                      "a window the step ends on closing."),
            "close_first": _p("str", "Window name to close before pressing, so the "
                                     "press produces a real opening."),
            "index": _p("int", "Which visible match to press (0-based).", default=0),
            "cycle": _p("bool", "Press again after the window opens, so the step's "
                                "'open and close' shape is given back.", default=False),
            "cycle_ms": _p("int", "Delay before the second press.", default=1200),
        },
        backend="directive",
        directive="UI_TAP",
        returns="pressed selector, open windows before/after, changed flag",
    ),
    ToolSpec(
        name="ui.icons",
        description="List the menu-bar icons the client currently shows (key, disabled, "
                    "position) and the open windows. Read-only.",
        params={},
        backend="directive",
        directive="UI_ICONS",
        returns="icons list and open window names",
    ),
    ToolSpec(
        name="shop.buy",
        description="Buy the first article of the tutorial's shop window with the "
                    "client's own hard-price button. The tutorial enables a fake shop "
                    "whose purchase is free and whose button makes the client validate "
                    "the quest objective itself; outside that mode the same button "
                    "starts a real-currency purchase, so the page refuses and says so.",
        params={
            "which": _p("str", "Which article to buy; 'first' is the tutorial's pack.",
                        default="first"),
        },
        backend="directive",
        directive="SHOP_BUY",
        returns="article id, the button pressed, open windows before/after",
    ),
    ToolSpec(
        name="ui.close_window",
        description="Close the named window through the client's own window "
                    "manager, the same close a player's close button fires. "
                    "A window already closed is a no-op.",
        params={
            "window": _p("str", "Window name as the client's window manager "
                                "reports it, e.g. \"grimoire > quests\" or "
                                "\"worldMap\".", required=True),
        },
        backend="directive",
        directive="UI_CLOSE_WINDOW",
        returns="closed: window name or null, open_before / open_windows, changed flag",
    ),
    ToolSpec(
        name="ui.accept_window",
        description="Accept the named window: press its validate button (the "
                    "same button the trade windows expose), when the client "
                    "provides one. Used to settle a confirmation or to apply "
                    "a window's choices.",
        params={
            "window": _p("str", "Window name as the client's window manager "
                                "reports it, e.g. \"grimoire > quests\" or "
                                "\"worldMap\".", required=True),
        },
        backend="directive",
        directive="UI_ACCEPT_WINDOW",
        returns="accepted: window name or null, via: 'validate-btn' or null, "
                "open_before / open_windows, changed flag",
    ),
    ToolSpec(
        name="ui.press_escape",
        description="Press the Escape key once, the way a player would: "
                    "keydown and keyup dispatched on the document and the window.",
        params={},
        backend="directive",
        directive="UI_PRESS_ESCAPE",
        returns="pressed: true, open_before / open_windows, changed flag",
    ),
]

# Semantic classes, declared once beside the vocabulary. Consumers derive from
# these fields: `agent/verifier.py` builds READ_ONLY_TOOLS / MOVE_TOOLS /
# LISTING_TOOLS, and the gate fails if the registry does not carry them.
_READ_ONLY_NAMES = frozenset({"knowledge.search", "quest.list", "inv.list", "hdv.scan", "hdv.prices", "state.snapshot", "fight.state", "fight.plan", "ui.icons"})
_MOVE_NAMES = frozenset({"farm.start", "nav.goto"})
_LISTING_NAMES = frozenset({"hdv.list", "inv.sell"})
for _spec in _BUILTIN_TOOLS:
    _spec.read_only, _spec.moves, _spec.lists = _spec.name in _READ_ONLY_NAMES, _spec.name in _MOVE_NAMES, _spec.name in _LISTING_NAMES

# capability registry — actions are DATA, not code
# The list above is only a fallback. At runtime the action space comes from
# data/capabilities.json, and the encoder's action head is derived from the
# capability descriptions (see ai/encoder_policy.py anchor mode).


def _load_capabilities(path: Path = CAPABILITIES_FILE) -> Optional[List[ToolSpec]]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    specs: List[ToolSpec] = []
    for entry in payload.get("capabilities") or []:
        name = str(entry.get("id") or "").strip()
        if not name:
            continue
        params: Dict[str, Dict[str, Any]] = {}
        for key, raw in (entry.get("params") or {}).items():
            if not isinstance(raw, dict):
                continue
            p = {"type": str(raw.get("type") or "str"), "doc": str(raw.get("doc") or ""), "required": bool(raw.get("required"))}
            if raw.get("enum"):
                p["enum"] = list(raw["enum"])
            if raw.get("default") is not None:
                p["default"] = raw["default"]
            params[key] = p
        specs.append(ToolSpec(name=name, description=str(entry.get("description") or ""), params=params,
                              backend=str(entry.get("backend") or "local"), directive=entry.get("directive"),
                              returns=str(entry.get("returns") or ""), read_only=bool(entry.get("read_only")),
                              moves=bool(entry.get("moves")), lists=bool(entry.get("lists"))))
    return specs or None


_registry = _load_capabilities()
TOOLS: List[ToolSpec] = _registry or _BUILTIN_TOOLS
CAPABILITY_SOURCE: str = "registry" if _registry else "builtin"


def capability_descriptions() -> List[str]:
    """One description per capability, in head order. The encoder encodes these."""
    return [spec.description or spec.name for spec in TOOLS]


def save_capabilities(path: Path = CAPABILITIES_FILE) -> None:
    """Persist the current action space, so growth survives a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "version": 1, "languages": list(SPOKEN_LANGUAGES),
        "capabilities": [{"id": s.name, "verb": s.name.split(".")[0], "description": s.description, "backend": s.backend,
                          "directive": s.directive, "returns": s.returns, "read_only": s.read_only, "moves": s.moves,
                          "lists": s.lists, "params": s.params} for s in TOOLS],
    }, ensure_ascii=False, indent=1), encoding="utf-8")


TOOLS_BY_NAME: Dict[str, ToolSpec] = {spec.name: spec for spec in TOOLS}


def tool_names() -> List[str]:
    return [spec.name for spec in TOOLS]


def to_json_schema() -> Dict[str, Any]:
    """Full schema document: languages, tool list, per-tool JSON-ish schema."""
    return {"version": 1, "languages": list(SPOKEN_LANGUAGES), "tools": [
        {**spec.as_dict(), "json_schema": {"type": "object", "properties": spec.params, "required": spec.required_params()}}
        for spec in TOOLS
    ]}


TOOL_SCHEMA: Dict[str, Any] = to_json_schema()

# String fields whose value is *derived* from the goal rather than copied out of
# it. The goal renders them through a per-language word map or an enum phrase
# ("say hello in team chat" -> channel="team"), so a literal containment test
# would report a false "invented label". Kept here, beside the parameter specs,
# so the corpus builder (``ai.prepare_encoder_sft.sanitize_labels``) and the
# solvability audit (``ai.diag_call_budget.unsolvable_reason``) agree on one
# definition instead of drifting apart.
DERIVED_FIELDS = frozenset({"channel", "kind", "price_rule", "lang"})


def _coerce(type_name: str, value: Any) -> Tuple[bool, Any]:
    """Type coercion for tool args. Returns ``(ok, coerced_or_error)``."""
    if type_name == "str":
        if isinstance(value, str):
            return True, value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return True, str(int(value) if isinstance(value, float) and value.is_integer() else value)
        return False, "expected a string"
    if type_name == "int":
        if isinstance(value, bool):
            return False, "expected an integer, got a boolean"
        if isinstance(value, int):
            return True, value
        if isinstance(value, float) and value.is_integer():
            return True, int(value)
        if isinstance(value, str):
            try:
                return True, int(value.strip())
            except ValueError:
                return False, "expected an integer"
        return False, "expected an integer"
    if type_name == "id_or_name":
        # Two callers reach these arguments with different vocabularies: the planner
        # derives an id from the objective's parameters, and the trained encoder emits
        # the entity name from its corpus. The client only understands ids. Declaring
        # this as `str` (which it was) rejected the planner outright — every kill
        # objective died at the validator with "expected a string" — and declaring it
        # `int` would reject the model instead. Accept both, and let the harness resolve
        # a name through data/cache/monsters_full.json.
        if isinstance(value, bool):
            return False, "expected an id or a name, got a boolean"
        if isinstance(value, int):
            return True, value
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return False, "expected an id or a name"
            try:
                return True, int(text)
            except ValueError:
                return True, text
        return False, "expected an id or a name"
    if type_name == "float":
        if isinstance(value, bool):
            return False, "expected a number, got a boolean"
        if isinstance(value, (int, float)):
            return True, float(value)
        return False, "expected a number"
    if type_name == "bool":
        if isinstance(value, bool):
            return True, value
        return False, "expected a boolean"
    if type_name == "str_list":
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return True, value
        if isinstance(value, str):
            return True, [part.strip() for part in value.split(",") if part.strip()]
        return False, "expected a list of strings"
    return False, f"unknown type '{type_name}'"


def _special_rules(name: str, args: Dict[str, Any]) -> Optional[str]:
    """Cross-parameter rules JSON schema cannot express. Returns an error or None."""
    if name == "nav.goto":
        has_xy = "x" in args and "y" in args
        has_half_xy = ("x" in args) != ("y" in args)
        if has_half_xy:
            return "nav.goto needs both x and y, or neither"
        targets = ("map_id", "zaap", "npc", "cell", "direction", "npc_id")
        if not (has_xy or any(key in args for key in targets)):
            return ("nav.goto needs one of: x+y, zaap, npc, map_id, cell, "
                    "direction, npc_id")
    if name == "inv.sell":
        if not args.get("item") and not args.get("all"):
            return "inv.sell needs an item name or all=true"
        if args.get("price_rule") == "fixed" and not isinstance(args.get("price"), int):
            return "inv.sell with price_rule=fixed needs an integer price"
    if name == "hdv.list":
        if args.get("price_rule") == "fixed" and not isinstance(args.get("price"), int):
            return "hdv.list with price_rule=fixed needs an integer price"
    if name == "chat.say":
        if args.get("channel") == "whisper" and not args.get("target"):
            return "chat.say on the whisper channel needs a target"
    if name == "ui.tap":
        if not args.get("menu") and not args.get("selector") and not args.get("client_target"):
            return "ui.tap needs one of menu, selector or client_target"
        if args.get("client_target") and (args.get("menu") or args.get("selector")):
            return "ui.tap takes either client_target or menu/selector, not both"
    return None


def canonicalize_args(name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Drop optional arguments that sit at their schema default.

    Why this exists
    ---------------
    ``validate_call`` materialises every optional field's default, so a gold row
    for the goal ``vends Cadeau de Compensation`` carries
    ``{"item": ..., "all": False, "min_stock": 1, "price_rule": "median_minus_1"}``.
    Three of those four values are constants the player never expressed. A model
    that answers ``{"item": ...}`` is *correct* and is scored wrong; a model that
    happens to emit all three constants is scored right. That is noise, and it is
    most of why ``inv.sell`` looked like a 20%-call tool.

    The canonical form is: required fields, plus optional fields whose value
    differs from the schema default. It is what the model should be trained to
    produce, what the scorer should compare against, and what the executor should
    receive -- ``validate_call`` re-applies the defaults at execution time, so
    nothing is lost.

    Unknown tools and unknown fields are passed through untouched rather than
    dropped, so a capability added to the registry without a default still
    round-trips.
    """
    args = dict(args or {})
    spec = TOOLS_BY_NAME.get(name)
    if spec is None:
        return args
    out: Dict[str, Any] = {}
    for key, value in args.items():
        param = spec.params.get(key)
        if param is None:
            out[key] = value
            continue
        if param.get("required"):
            out[key] = value
            continue
        default = param.get("default")
        if default is None or value != default or type(value) is not type(default):
            out[key] = value
    return out


def validate_call(name: str, args: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any]:
    """Validate a tool call against the schema.

    Returns ``(True, coerced_args)`` on success, ``(False, error_message)``
    otherwise. Coerced args are what the executor (and the recorder) see, so
    training data can never contain, e.g., ``"12"`` where an int is required.

    ``args`` must be a JSON object or None. Anything else is rejected here
    rather than passed to ``dict()``: ``dict("ab")`` raises ValueError and
    ``dict(3)`` raises TypeError, and both used to escape the executor as an
    uncaught exception, so an HTTP caller sending ``"args": "ab"`` saw its
    connection dropped instead of the ``ok: false`` every other bad argument
    gets.
    """
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        return False, (f"'args' must be a JSON object, got {type(args).__name__}")
    spec = TOOLS_BY_NAME.get(name)
    if spec is None:
        return False, f"unknown tool '{name}'; known tools: {', '.join(tool_names())}"

    unknown = [key for key in args if key not in spec.params]
    if unknown:
        return False, f"unknown argument(s) for {name}: {', '.join(sorted(unknown))}"

    coerced: Dict[str, Any] = {}
    for key, param in spec.params.items():
        if key not in args or args[key] is None:
            if param.get("required"):
                return False, f"{name} is missing required argument '{key}'"
            default = param.get("default")
            if default is not None:
                coerced[key] = default
            continue
        ok, result = _coerce(param["type"], args[key])
        if not ok:
            return False, f"{name}.{key}: {result}"
        enum = param.get("enum")
        if enum is not None and result not in enum:
            return False, f"{name}.{key}: must be one of {', '.join(map(str, enum))}"
        coerced[key] = result

    rule_error = _special_rules(name, coerced)
    if rule_error:
        return False, rule_error
    return True, coerced
