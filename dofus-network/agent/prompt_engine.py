"""Real natural-language prompt understanding for the farm agent.

The previous live path was a stack of regexes: `RulePolicy._choose_with_regex`
matched a handful of English/French/Spanish phrases, `_goal_mode` looked for
three keyword families, and anything else fell through to "unknown". That is
keyword spotting, not understanding: a paraphrase ("could you clear the
bouftous for a bit?"), a typo ("farm bouftouu"), a compound order ("kill 20
tofu then sell the loot") or a negated order ("don't sell anything") all failed
or, worse, matched the wrong branch.

This module replaces that with a hybrid pipeline:

1.  **Normalisation + language detection.**  NFKC, accent folding, punctuation
    cleanup, and the repo's own EN/FR/ES/DE detector (`ai.lang_detect`).
2.  **Fuzzy, weighted intent scoring.**  Each intent carries a multilingual cue
    table (EN/FR/ES/DE). Cues are matched as words/phrases and, for typos, by
    bounded token similarity (`difflib`). Negated cues ("don't stop", "ne pas
    vendre") are dropped instead of firing.
3.  **Entity grounding.**  Monster, item, NPC, map and quest names are loaded
    from the game's own tables (`data/cache/monsters_full.json`,
    `data/knowledge/static_alias_index.json`) and linked by exact or fuzzy
    n-gram match, so "bouftou royal" or "blé" resolves to a real game id rather
    than a string handed blindly to a tool.
4.  **Slot extraction.**  Coordinates, quantities, prices, items, monsters,
    resources, zaaps, quest ids, areas, levels, chat channels/messages and
    knowledge queries are extracted per intent and masked by the command
    contract (`agent.commands.INTENT_SLOTS`).
5.  **Compound goal decomposition.**  "kill 20 tofu then sell the loot" becomes
    an ordered list of goals the autopilot can run one after another; "until
    level 20" is preserved as a condition instead of being discarded.
6.  **Clarification instead of guessing.**  When nothing scores, or the best
    candidate is weak, the result carries `needs_clarification` and a short
    question in the user's language rather than silently defaulting to a tool.
7.  **Optional LLM understanding.**  When `DOFUS_PROMPT_LLM_URL` is configured
    (any OpenAI-compatible `/v1/chat/completions` endpoint, local or remote),
    the model is asked for the same JSON contract; its answer is validated
    against the closed intent/slot vocabulary and merged with the local parse.
    Without configuration the engine is fully offline and deterministic.

The command schema returned by `parse()` is the one `agent.commands` already
uses: `{"text","lang","intent","slots","source","confidence"}`.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
MONSTERS_PATH = REPO_ROOT / "data" / "cache" / "monsters_full.json"
ALIAS_INDEX_PATH = REPO_ROOT / "data" / "knowledge" / "static_alias_index.json"

# Keep in sync with agent.commands.INTENTS / INTENT_SLOTS. Duplicated here as
# data so the module can score intents without importing the command module
# (commands.py imports this module).
INTENTS: Tuple[str, ...] = (
    "stop", "follow", "travel", "quest", "farm", "fight", "inventory",
    "market", "chat", "knowledge", "state", "auto", "unknown",
)
INTENT_SLOTS: Dict[str, set] = {
    "stop": {"action"}, "follow": {"name"},
    "travel": {"x", "y", "zaap", "map_id", "npc", "area", "direction", "cell"},
    "quest": {"action", "quest_id", "objective_id", "area", "level_min",
              "dungeon_only", "npc", "reply", "close", "accept"},
    "farm": {"action", "mob", "resource", "zone", "map_id", "quantity"},
    "fight": {"action", "target"},
    "inventory": {"action", "item", "all", "quantity", "price_rule", "price", "kind"},
    "market": {"action", "item", "quantity", "price_rule", "price"},
    "chat": {"channel", "target", "message"},
    "knowledge": {"query", "kind"},
    "state": set(), "auto": set(), "unknown": set(),
}

# Weighted multilingual cues. Phrase cues contain a space and are matched as
# substrings; single tokens are matched against tokenised input with a fuzzy
# fallback for typos. Weights encode how diagnostic the cue is.
_CUES: Dict[str, Dict[str, float]] = {
    "stop": {
        "stop": 3.0, "halt": 3.0, "halte": 3.0, "arrete": 3.0, "arreter": 3.0,
        "arret": 3.0, "stoppe": 3.0, "stoppen": 3.0, "para": 2.5, "parar": 3.0,
        "deten": 3.0, "detener": 3.0, "anhalten": 3.0, "cesse": 2.5,
        "cesser": 2.5, "quit": 2.0, "cancel": 2.0, "annule": 2.0,
        "cancelar": 2.0, "abort": 2.0, "stop everything": 4.0,
        "stop all": 4.0, "arret total": 4.0, "halt alles": 4.0, "para todo": 4.0,
        "arrete tout": 4.0, "aufhoren": 3.0, "enough": 2.5,
        "enough farming": 4.0, "stop farming": 4.0, "farm stoppen": 4.0,
        "para el farmeo": 4.0,
    },
    "follow": {
        "follow": 3.0, "follow me": 4.0, "suis": 2.5, "suivre": 3.0,
        "suis moi": 4.0, "sigueme": 4.0, "seguir": 3.0, "folge": 3.0,
        "folge mir": 4.0, "accompany": 2.0, "accompagne": 2.0,
    },
    "travel": {
        "go to": 3.0, "goto": 3.0, "travel": 3.0, "va en": 3.0, "va a": 3.0,
        "aller": 2.5, "ve a": 3.0, "ir a": 2.5, "geh": 2.5, "gehe": 2.5,
        "zaap": 3.5, "teleport": 3.5, "teleporter": 3.5,
        "teletransport": 3.0, "coords": 3.5, "coordinates": 3.5,
        "coordonnees": 3.5, "coordenadas": 3.5, "position": 1.5,
        "walk": 2.0, "marcher": 2.0, "caminar": 2.0, "move to": 2.5,
        "deplace": 2.5, "deplacer": 2.5, "voyage": 2.5, "viaje": 2.5,
        "tp to": 3.0, "tp": 2.5, "move": 2.0,
    },
    "quest": {
        "quest": 3.0, "quests": 3.0, "quete": 3.0, "quetes": 3.0,
        "mision": 3.0, "misiones": 3.0, "mission": 2.5, "missions": 2.5,
        "objective": 2.0, "objectives": 2.0, "objectif": 2.0,
        "objectifs": 2.0, "auftrag": 2.5, "auftrage": 2.5,
        "quest log": 3.0, "journal de quete": 3.0,
    },
    "farm": {
        "farm": 3.5, "farming": 3.5, "farme": 3.5, "farmes": 3.5,
        "farmear": 3.5, "farmea": 3.5, "grind": 3.0, "kill": 2.5,
        "kills": 2.5, "tuer": 2.5, "tue": 2.5, "matar": 2.5, "mata": 2.5,
        "mob": 2.5, "mobs": 2.5, "monster": 2.5, "monsters": 2.5,
        "monstre": 2.5, "monstres": 2.5, "monstruo": 2.5, "monstruos": 2.5,
        "recolte": 2.5, "recolter": 2.5, "gather": 2.5, "harvest": 2.5,
        "miner": 2.0, "minar": 2.5, "collecte": 2.5, "collecter": 2.5,
        "chasse": 2.5, "chasser": 2.5, "hunt": 2.5, "hunts": 2.5,
        "clear": 2.5, "clears": 2.5, "clearing": 2.5, "wipe": 2.5,
        "clean out": 3.0, "loot": 1.5, "xp": 1.0, "drop": 1.0,
        "drop rate": 1.5, "recolecta": 2.5, "recolectar": 2.5,
        "sammeln": 2.5, "farmeo": 3.5,
        # "beat the Minotoror" / "vaincre le Minotoror" / "besiege den
        # Minotoror" are farm orders: the verb names a kill, not a join.
        "beat": 2.5, "beats": 2.0, "defeat": 3.0, "defeats": 2.5,
        "slay": 3.0, "slaying": 2.5, "vanquish": 3.0, "smite": 2.5,
        "vaincre": 3.0, "vaincs": 2.5, "vainquez": 2.5, "battre": 2.5,
        "bats": 2.0, "eliminer": 2.5, "buter": 2.5,
        "derrotar": 3.0, "derrota": 2.5, "vencer": 3.0, "vence": 2.5,
        "besiegen": 3.0, "besiege": 2.5, "vernichten": 2.5, "erlegen": 2.5,
    },
    "fight": {
        "join": 2.5, "join fight": 4.0, "join the fight": 4.0,
        "rejoins": 2.5, "rejoindre": 2.5, "rejoins le combat": 4.0,
        "unete": 2.5, "pelea": 1.5, "pass": 2.5, "passe": 2.5,
        "pass turn": 4.0, "pass the turn": 4.0, "passe le tour": 4.0,
        "pasa": 2.5, "pasa turno": 4.0, "pasa el turno": 4.0, "pasar": 2.0,
        "turn": 1.0, "tour": 1.0, "turno": 1.0, "combat": 2.0, "fight": 2.0,
        "bataille": 2.0, "batalla": 2.0, "combate": 2.0, "attack": 2.0,
        "attaquer": 2.0, "ataca": 2.0, "attaque": 2.0, "angreifen": 2.0,
        "kampf": 3.0, "beitreten": 3.0, "kampf beitreten": 4.0,
        "passe den zug": 4.0, "zug": 2.0, "zug beenden": 4.0,
    },
    "inventory": {
        "inventory": 3.5, "inventaire": 3.5, "inventario": 3.5, "inventar": 3.5,
        "bag": 2.5, "sac": 2.5, "backpack": 2.5, "stuff": 1.5,
        "sacoche": 2.5, "open bag": 3.5, "show bag": 3.5,
        "zeig": 2.5, "zeige": 2.5, "zeigen": 2.5,
        "bags": 3.0, "sacs": 3.0, "saco": 3.0, "sacos": 3.0, "invec": 3.0,
        "show my bags": 4.0, "mes sacs": 4.0, "what do i have": 3.5,
        "whats on me": 3.5, "jai quoi": 3.5, "j ai quoi": 3.5,
        "was hab ich": 3.5, "dabei": 1.5,
    },
    "market": {
        "market": 2.5, "hdv": 3.5, "hotel de vente": 3.5, "subasta": 3.5,
        "auction": 2.5, "auction house": 3.0, "sell": 3.0, "vends": 3.0,
        "vendre": 3.0, "vend": 2.5, "vender": 3.0, "vende": 2.5,
        "verkaufe": 3.0, "verkaufen": 3.0, "price": 2.0, "prix": 2.0,
        "precio": 2.0, "preis": 2.0, "scan": 2.5, "scanne": 2.5,
        "escanea": 2.5, "buy": 2.0, "acheter": 2.0, "achete": 2.0,
        "comprar": 2.5, "compra": 2.0, "kaufen": 2.5, "kaufe": 2.5,
        "markt": 2.5, "market price": 3.0, "prix du marche": 3.0,
        "precio de mercado": 3.0, "ah": 3.0, "lhdv": 3.5,
        "on sale": 3.0, "en vente": 3.0,
    },
    "chat": {
        "chat": 3.0, "say": 2.5, "tell": 2.5, "dis": 2.0, "di": 2.0,
        "dire": 2.0, "decir": 2.0, "sag": 2.5, "sage": 2.5, "diga": 2.5,
        "message": 1.5, "in chat": 3.0, "dans le chat": 3.0,
        "en el chat": 3.0, "team chat": 3.0, "teamchat": 3.0,
        "im teamchat": 3.5, "chat d equipe": 3.5, "chat de equipo": 3.5,
    },
    "knowledge": {
        "what is": 2.5, "what are": 2.0, "where is": 2.5,
        "where to find": 3.0, "where can i find": 3.0, "how much": 1.5,
        "how to": 1.5, "search": 2.5, "find": 1.0, "info": 2.0,
        "information": 2.0, "wiki": 2.5, "knowledge": 2.5, "cherche": 2.0,
        "trouve": 1.5, "ou est": 2.5, "ou trouver": 3.0, "combien": 1.0,
        "donne": 1.0, "donde esta": 2.5, "donde encontrar": 3.0,
        "cuanto": 1.0, "busca": 2.0, "buscar": 2.0, "suche": 2.5,
        "finde": 2.0, "connais": 1.5, "info about": 2.5, "look up": 2.5,
        "what drops": 3.5, "drops from": 3.5, "loot from": 3.0,
        "sert a quoi": 3.0, "ca sert a quoi": 3.5, "a quoi sert": 3.5,
    },
    "state": {
        "status": 3.0, "state": 2.5, "etat": 3.0, "estado": 3.0,
        "snapshot": 3.0, "where am i": 4.0, "ou suis je": 4.0,
        "donde estoy": 4.0, "wo bin ich": 4.0, "hp": 1.5, "my level": 2.0,
        "mon niveau": 2.0, "mi nivel": 2.0, "report": 2.0, "situation": 2.0,
        "what is my level": 4.0, "what level am i": 4.0,
        "quel est mon niveau": 4.0, "que nivel tengo": 4.0,
        "what is happening": 4.0, "whats happening": 4.0,
        "what s happening": 4.0, "what is going on": 4.0,
        "what are you doing": 3.5, "was machst du": 3.5,
        "was passiert": 3.5, "que haces": 3.5, "que pasa": 3.5,
        "que estas haciendo": 3.5, "tu fais quoi": 3.5,
        "qu est ce que tu fais": 3.5,
    },
    "auto": {
        "auto": 4.0, "autopilot": 4.0, "full auto": 4.5, "fullauto": 4.5,
        "automatique": 3.5, "automatic": 3.5, "autonome": 3.5,
        "play the game": 3.5, "play for me": 3.5, "take over": 3.5,
        "do everything": 3.5, "you play": 3.0, "run the game": 3.0,
        "take control": 3.0, "joue pour moi": 3.5, "jugar por mi": 3.5,
        "spiel fur mich": 3.5, "continue": 1.0, "keep going": 2.0,
    },
}

_ACTION_CUES: Dict[str, Dict[str, float]] = {
    "list": {"list": 3.0, "show": 2.5, "see": 2.0, "view": 2.0,
             "display": 2.0, "open": 2.0, "check": 1.5, "read": 1.5,
             "my": 1.0, "what": 1.5, "which": 1.5, "log": 2.0,
             "affiche": 2.5, "montre": 2.5, "liste": 2.5, "voir": 2.0,
             "ouvre": 2.0, "muestra": 2.5, "lista": 2.5, "ver": 2.0,
             "abre": 2.0, "zeige": 2.5, "zeig": 2.5, "offne": 2.0,
             "quelles": 2.5, "quels": 2.5, "quelle": 2.5, "quel": 2.5,
             "cuales": 2.5, "cual": 2.5, "welche": 2.5, "welcher": 2.5},
    "sell": {"sell": 3.5, "vends": 3.5, "vendre": 3.5, "vend": 3.0,
             "vender": 3.5, "vende": 3.0, "verkaufe": 3.5,
             "verkaufen": 3.5, "sell all": 4.0},
    "scan": {"scan": 3.5, "scanne": 3.5, "scanner": 3.5, "escanea": 3.5,
             "price": 3.0, "prix": 3.0, "precio": 3.0, "preis": 3.0,
             "price of": 3.5, "prix de": 3.5, "prix du": 3.5,
             "precio de": 3.5, "preis von": 3.5, "how much is": 3.0,
             "combien coute": 3.0, "cuanto cuesta": 3.0},
    "run": {"do": 2.0, "run": 2.5, "start": 2.5, "advance": 3.0,
            "continue": 3.0, "proceed": 2.5, "next": 2.0, "work on": 2.5,
            "complete": 2.5, "play": 2.5, "fais": 2.5, "faire": 2.5,
            "commence": 2.5, "haz": 2.5, "hacer": 2.5, "sigue": 2.5,
            "joue": 2.5, "jouer": 2.5, "spiele": 2.5, "spielen": 2.5,
            "mach": 2.5, "weiter": 2.5, "fortsetzen": 3.0, "starte": 2.5},
    "join": {"join": 3.5, "rejoins": 3.5, "rejoindre": 3.5, "unete": 3.5,
             "join fight": 4.0, "join the fight": 4.0,
             "entra al combate": 4.0, "beitreten": 3.5,
             "kampf beitreten": 4.0},
    "pass": {"pass": 3.5, "passe": 3.5, "pasa": 3.5, "pass turn": 4.0,
             "pass the turn": 4.0, "passe le tour": 4.0, "pasa turno": 4.0,
             "pasa el turno": 4.0, "passe den zug": 4.0},
    "list_market": {"list": 3.0, "put": 3.0, "place": 3.0, "mettre": 3.0,
                    "poner": 3.0, "offer": 2.5, "sell on market": 4.0},
}

_NEGATIONS = frozenset((
    "not", "no", "never", "dont", "cannot", "cant", "wont", "isnt", "arent",
    "doesnt", "didnt", "ne", "pas", "jamais", "rien", "nicht", "kein",
    "keine", "niemals", "nunca", "jamas", "sin",
))
_NEGATION_STEMS = frozenset((
    "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won", "wouldn",
    "couldn", "shouldn", "haven", "hasn", "hadn", "ain", "mustn", "can",
))

_SOCIAL = frozenset((
    "hello", "hi", "hey", "salut", "bonjour", "hola", "hallo", "thanks",
    "thank", "merci", "gracias", "danke", "ok", "okay", "yes", "oui", "si",
    "who", "are", "you", "a", "bot", "how", "ca", "va", "the", "is", "it",
    "what", "sup", "yo", "good", "morning", "evening", "please", "pls",
))

_SEPARATORS = re.compile(
    r"\s*(?:;|\n|->|=>|\bthen\b|\bafter that\b|\bafterwards?\b|\bnext\b|"
    r"\bpuis\b(?!-)|\bensuite\b|\bet ensuite\b|\bapres ca\b|\by luego\b|"
    r"\bdespues\b|\bdann\b|\bdanach\b|\banschliessend\b)\s*",
    re.IGNORECASE,
)

_UNTIL = re.compile(
    r"\b(until|till|jusqu'?a|hasta|bis)\s+(.+)$", re.IGNORECASE)
# German "bis" also means "until", but it is ordinary vocabulary inside names
# ("Goblimp the Bis Kit"). It only opens a condition when the tail looks like
# one: a number, a level, or an amount of kamas.
_CONDITION_WORDS = ("level", "niveau", "nivel", "stufe", "lvl", "kamas", "gold",
                    "or", "money", "argent", "dinero")

_RE_COORD_BRACKET = re.compile(r"\[\s*(-?\d{1,3})\s*[,;]\s*(-?\d{1,3})\s*\]")
_RE_COORD_NATURAL = re.compile(
    r"\b(?:go to|goto|va en|ve a|aller en|ir a|geh(?:e)? (?:zu|nach)?|"
    r"coords?|coordinates|position|pos|move to|deplace\w*|tp to)\s*[:(]?\s*"
    r"(-?\d{1,3})\s*[,;\s]\s*(-?\d{1,3})\b")
_RE_COORD_XY = re.compile(
    r"\bx\s*=\s*(-?\d{1,3})\s*[,;\s]+\s*y\s*=\s*(-?\d{1,3})\b")
_RE_ZAAP = re.compile(
    r"\bzaap\s+(?:to\s+|de\s+|vers\s+|a\s+|pour\s+|nach\s+|para\s+)?(.+)")
_RE_TELEPORT = re.compile(
    r"\b(?:teleport\w*|teletransport\w*)\s+(?:to\s+|me\s+to\s+|a\s+|vers\s+|nach\s+)?(.+)")
_RE_TRAVEL_TO = re.compile(
    r"\b(?:travel|go|aller|ve|ir|geh\w*|va|teleport\w*|teletransport\w*)\s+"
    r"(?:to|a|en|vers|nach|zu|para|al)\s+(.+)")
_RE_TRAVEL_DEST = re.compile(
    r"\b(?:go to|goto|va en|va a|aller (?:a|en)|ve a|ir a|geh\w* (?:zu|nach)?|"
    r"move to|deplace\w* (?:a|vers)?|tp to|teleport\w* (?:to|a|vers)?)\s+(.+)")
_RE_QTY_WORD = re.compile(
    r"\b(?:quantity|qty|quantite|cantidad|menge|nombre)\s*[:=]?\s*(\d{1,5})\b")
_RE_PRICE_K = re.compile(r"\b(\d{1,6})\s*k\b")
_RE_PRICE_WORD = re.compile(
    r"\b(\d{1,6})\s*(?:kamas?|gold|or|argent|dinero)\b")
_RE_PRICE_PREP = re.compile(
    r"\b(?:for|at|pour|a|para|fur|price|prix|precio|preis)\s*(\d{1,6})\b")
_RE_QUEST_ID = re.compile(
    r"\b(?:quest|quete|mision|mission|auftrag|auftrage)\s*#?\s*(\d{1,6})\b")
_RE_LEVEL = re.compile(
    r"\b(?:level|niveau|nivel|stufe|lvl)\s*(?:min|minimum|>=|:)?\s*(\d{1,3})\b")
_RE_SELL_VERB = re.compile(
    r"\b(?:sell|vends|vendre|vend|vender|vende|verkaufe|verkaufen|verk\w*)\b")
_RE_BUY_VERB = re.compile(
    r"\b(?:buy|acheter|achete|comprar|compra|kaufen|kaufe)\b")
_RE_FARM_VERB = re.compile(
    r"\b(?:farm(?:ing)?|farme[rs]?|farmear|farmea|grind|kill|kills|tuer|tue|"
    r"matar|mata|recolte[rz]?|gather|harvest|miner|minar|collecte[rz]?|"
    r"chasse[rz]?|hunt|hunts|clear|clears|clearing|wipe)\b\s*"
    r"(?:for\s+|des\s+|les\s+|du\s+|de\s+|los\s+|las\s+|some\s+|the\s+|"
    r"le\s+|la\s+|un\s+|une\s+)?")
_RE_GATHER_VERB = re.compile(
    r"\b(?:gather|harvest|recolte[rz]?|recolect\w*|sammel\w*|sammeln|miner|minar|"
    r"collecte[rz]?|forage|fouiller|cueillir)\b\s*"
    r"(?:for\s+|des\s+|les\s+|du\s+|de\s+|los\s+|las\s+|some\s+|the\s+|"
    r"le\s+|la\s+|un\s+|une\s+)?")
_RE_LIST_MARKET = re.compile(
    r"\b(?:list|put|place|mettre|poner|offer|sell|vends|vendre|vender|vende|"
    r"verkaufe|verkaufen|open|show|display|affiche|montre|muestra|zeig|zeige)"
    r"\b(?:\s+up)?\s+"
    r"(?:(?:the|le|la|les|el|los|las|des|du|de|my|mon|ma|mes|mi|mis|mein|"
    r"meine|meinen)\s+)?"
    r"(.{2,48}?)\s+(?:(?:on|in|at|au|sur|en|al|dans|im|bei|zum|zur)\s+)?"
    r"(?:(?:the|le|la|el|dem|der|das|die)\s+)?"
    r"(?:market|hdv|hotel de vente|subasta|auction|marche|markt|ah|lhdv)\b")
_RE_SCAN = re.compile(
    r"(?:scan\w*|escanea\w*|price check(?: on)?|price of|prix (?:de|du|des)|"
    r"precio de|preis von|den preis von|how much is|combien coute|"
    r"cuanto cuesta|cuanto vale|c est combien|c combien)\s+(.+)")
_RE_PUT_MARKET = re.compile(
    r"\b(?:put|met|mets|mettre|place|pon|poner|stelle|leg)\b")
_RE_TP = re.compile(r"\btp\s+(?:to\s+|a\s+|vers\s+|nach\s+|zu\s+)?(.+)")
_RESOURCE_WORDS = frozenset((
    "wood", "bois", "madera", "holz", "iron", "fer", "hierro", "eisen",
    "ore", "minerai", "mineral", "minerales", "wheat", "ble", "trigo",
    "weizen", "stone", "pierre", "piedra", "stein", "cotton", "coton",
    "algodon", "baumwolle", "lin", "lino", "flax", "cuir", "leather",
))
# "kill the boss" names a category, not a monster. Filling `mob` with the word
# itself would send the farm loop looking for a creature called "boss", so the
# slot is dropped and the order asks which one instead.
_GENERIC_TARGETS = frozenset((
    "boss", "bosses", "the boss", "a boss", "mini boss", "miniboss",
    "mini bosses", "end boss", "final boss", "boss final", "dungeon boss",
    "donjon boss", "jefe", "jefes", "el jefe", "jefe final",
    "bosskampf", "endgegner", "gegner",
))
_GENERIC_TARGET_KIND = {
    "boss": "boss", "bosses": "boss", "the boss": "boss", "a boss": "boss",
    "mini boss": "boss", "miniboss": "boss", "mini bosses": "boss",
    "end boss": "boss", "final boss": "boss", "boss final": "boss",
    "dungeon boss": "boss", "donjon boss": "boss", "jefe": "boss",
    "jefes": "boss", "el jefe": "boss", "jefe final": "boss",
    "bosskampf": "boss", "endgegner": "boss", "gegner": "mob",
}


def _generic_target(value: Any) -> str:
    """The category a slot names ("boss") when it names no real monster."""
    if not isinstance(value, str):
        return ""
    key = re.sub(r"\s+", " ", fold(value)).strip(" .,!?")
    return _GENERIC_TARGET_KIND.get(key, "")


def _generic_target_in_text(low: str) -> str:
    """The category the prompt names when no monster slot was extracted.

    "defeat the boss" grounds nothing, so the farm branch would otherwise start
    a loop with no target at all. Only consulted when no mob slot exists.
    """
    joined = " ".join(_WORD_RE.findall(low))
    for key, kind in _GENERIC_TARGET_KIND.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", joined):
            return kind
    return ""


def _target_question(lang: str, kind: str) -> str:
    if kind == "boss":
        if lang == "fr":
            return "Quel boss veux-tu que je batte ? Donne-moi son nom."
        if lang == "es":
            return "\u00bfQu\u00e9 jefe quieres que derrote? Dime su nombre."
        if lang == "de":
            return "Welchen Boss soll ich besiegen? Nenne mir den Namen."
        return "Which boss do you want me to beat? Name it and I'll go."
    if lang == "fr":
        return "Quelle cible veux-tu que j'attaque ? Donne-moi son nom."
    if lang == "es":
        return "\u00bfQu\u00e9 objetivo quieres que ataque? Dime su nombre."
    if lang == "de":
        return "Welches Ziel soll ich angreifen? Nenne mir den Namen."
    return "Which target do you want me to attack? Name it and I'll go."


_RE_KNOWLEDGE_QUERY = re.compile(
    r"\b(?:what is|what are|what's|what drops(?: from)?|what does .+ drop from|"
    r"drops from|where is|where are|where to find|"
    r"where can i find|how much is|how to|search(?: for)?|look up|"
    r"info(?:rmation)? about|info on|wiki|cherche|trouve|ou est|ou trouver|"
    r"combien coute|donne|donde esta|donde encontrar|cuanto cuesta|busca|"
    r"buscar|suche|finde|connais|sert a quoi|ca sert a quoi|a quoi sert)\s+"
    r"(?:the\s+|a\s+|an\s+|le\s+|la\s+|les\s+|un\s+|une\s+|de\s+|du\s+|"
    r"des\s+|el\s+|los\s+|las\s+|der\s+|die\s+|das\s+|ein\s+|eine\s+)?(.{2,80})$")
_RE_SAY_QUOTED = re.compile(
    r"(?:say|tell|dis|di|dire|decir|sag|sage|diga)\s+"
    r"(?:to\s+\w+\s+)?[\"'\u00ab\u201c]([^\"'\u00bb\u201d]{1,120})[\"'\u00bb\u201d]")
_RE_SAY = re.compile(
    r"\b(?:say|tell|dis|di|dire|decir|sag|sage|diga)\s+"
    r"(?:to\s+\w+\s+)?(.{1,120})$")
_RE_CHANNEL_PHRASE = re.compile(
    r"\b(?:in|dans|en|im|on|au|al|sur|zur|zum)\s+"
    r"(?:(?:the|le|la|l|el|der|dem|das|d|de|del|die)\s+)*"
    r"(?:chat\s+(?:de\s+|d\s+|del\s+)?(?:equipe|equipo|grupo|group|team|guild|"
    r"guilde|gilde|trade|comercio|general|global)|"
    r"(?:team|guild|trade|general|group)\s+chat|teamchat|guildchat|tradechat|"
    r"generalchat|chat|canal|channel|group|groupe)"
    r"(?:\s+(?:de\s+|d\s+|del\s+)?(?:equipe|equipo|grupo|group|gilde|guilde|guild|"
    r"team|trade|comercio|general|global|prive|private))?")
_RE_CHANNEL_WORD = re.compile(
    r"\b(teamchat|guildchat|tradechat|generalchat|chat d equipe|"
    r"chat de equipo|team chat|guild chat|trade chat|general chat|"
    r"canal general|canal equipe|canal equipo|global|prive|private|"
    r"team|guild|trade|general|equipe|equipo|grupo|group|guilde|gremio|"
    r"gilde|gruppe|handel|comercio|marche)\b")

_ARTICLES = frozenset((
    "the", "a", "an", "le", "la", "les", "l", "un", "une", "des", "du", "de",
    "d", "el", "los", "las", "unos", "unas", "der", "die", "das", "den", "dem",
    "ein", "eine", "einen", "mein", "meine", "meinen", "mon", "ma", "mes",
    "mi", "mis", "my", "your", "ton", "ta", "tes", "son", "sa", "ses",
))
_FILLERS = frozenset((
    "please", "pls", "plz", "stp", "svp", "now", "maintenant", "ahora",
    "bitte", "merci", "thanks", "thank", "asap", "quick", "quickly",
    "rapidement", "rapido", "vite", "just", "simply", "really", "kindly",
    "can", "could", "would", "will", "you", "me", "i", "we", "want", "need",
    "to", "for", "a", "bit", "while", "some", "any", "all", "the", "of",
))
_BAG_WORDS = frozenset((
    "all", "everything", "tout", "tous", "toute", "toutes", "todo", "toda",
    "todos", "todas", "alles", "ganze", "ganzen", "gesamte", "gesamten",
    "inventory", "inventaire", "inventario", "inventar", "bag", "sac",
    "backpack", "sacoche", "stuff", "junk", "loot", "butin", "botin",
    "beute", "resources", "ressources", "resource", "recursos", "items",
    "objets", "objetos", "gegenstande", "gear", "equipement", "equipment",
    "things", "choses", "cosas", "sachen", "everything",
))
_AREA_STOP = frozenset((
    "level", "niveau", "nivel", "stufe", "lvl", "for", "pour", "para", "fur",
    "with", "avec", "con", "mit", "and", "et", "y", "und", "dungeon",
    "donjon", "mazmorra", "mazmorras", "quest", "quests", "quete", "quetes",
    "mision", "misiones", "mission", "missions", "only", "seulement", "solo",
    "nur", "please", "now", "maintenant", "ahora", "bitte", "that", "this",
    "my", "mon", "ma", "mes", "mi", "mis", "mein", "meine",
))
_ZONE_STOP = frozenset((
    "this", "that", "here", "there", "please", "now", "bit",
    "while", "for", "of", "and", "then", "with",
))
_FARM_NOISE = frozenset((
    "mob", "mobs", "monster", "monsters", "monstre", "monstres", "monstruo",
    "monstruos", "some", "a", "an", "the", "le", "la", "les", "des", "du",
    "de", "un", "une", "los", "las", "el", "for", "bit", "while", "please",
    "pls", "plz", "stp", "svp", "now", "maintenant", "ahora", "quick",
    "quickly", "rapidement", "rapido", "around", "near", "here", "there",
    "i", "want", "need", "to", "you", "can", "could", "would", "will", "me",
    "my", "character", "personnage", "personaje", "all", "any", "in", "on",
    "at", "dans", "en", "zone", "area", "region", "map", "dungeon", "donjon",
    "mazmorra", "of", "with", "and", "then", "puis", "et", "y", "und",
))
_QUEST_ACTION_ADVANCE = re.compile(
    r"\b(?:advance|advances|continuer?|continu\w*|keep doing|proceed|next step|"
    r"next quest|prochaine etape|siguiente paso|weiter|fortsetzen|avance[rz]?|"
    r"avanza\w*|avanciere\w*|fortschreiten|voran)\b")
_QUEST_ACTION_RUN = re.compile(
    r"\b(?:do|run|start|starte|complete|play|joue[rz]?|spiele[rn]?|fais|faire|"
    r"haz|hacer|mach|weiter|continue|work on|commence[rz]?|start)\b")
_QUEST_ACTION_LIST = re.compile(
    r"\b(?:list|show|see|view|display|open|check|read|what|which|log|my|"
    r"affiche|montre|liste|voir|ouvre|quelles?|quels?|muestra|lista|ver|"
    r"abre|cuales?|cual|zeig|zeige|zeigen|welche[rs]?)\b")
_STOP_ACTION = re.compile(
    r"\b(?:stop|halt|halte|arrete[rz]?|arret|para[rz]?|anhalten|cesse[rz]?|"
    r"deten\w*|stopp\w*|enough|aufhoren)\b")
_PASS_ACTION = re.compile(r"\b(?:pass|passe|pasa|pasar|zug)\b")
_BUY_WORDS = frozenset(("buy", "acheter", "achete", "comprar", "compra", "kaufen", "kaufe"))
_SCAN_WORDS = frozenset((
    "scan", "scanne", "scanner", "escanea", "price", "prix", "precio",
    "preis", "combien", "cuanto", "how",
))
_LIST_WORDS = frozenset((
    "list", "put", "place", "mettre", "poner", "offer", "open", "show",
    "display", "affiche", "montre", "muestra", "zeig", "zeige", "sell",
    "vends", "vendre", "vender", "vende", "verkaufe", "verkaufen",
))
_MARKET_WORDS = frozenset((
    "market", "hdv", "subasta", "auction", "marche", "markt", "ah", "lhdv",
))
_MARKET_PHRASES = ("hotel de vente", "auction house", "market price",
                   "on sale", "en vente")
_CHANNEL_ALIASES = {
    "equipe": "team", "equipo": "team", "grupo": "team", "group": "team",
    "gruppe": "team",
    "teamchat": "team", "team chat": "team", "chat d equipe": "team",
    "chat de equipo": "team", "canal equipe": "team", "canal equipo": "team",
    "guilde": "guild", "gremio": "guild", "gilde": "guild",
    "guildchat": "guild", "guild chat": "guild",
    "comercio": "trade", "handel": "trade", "tradechat": "trade",
    "trade chat": "trade",
    "global": "general", "all": "general", "generalchat": "general",
    "general chat": "general", "canal general": "general",
    "prive": "private", "private": "private",
}


# -- normalisation ---------------------------------------------------------

def fold(text: str) -> str:
    """Lowercase, strip accents and normalise punctuation for matching."""
    raw = unicodedata.normalize("NFKC", text or "")
    for src, dst in (("\u2019", "'"), ("\u2018", "'"), ("\u00ab", '"'),
                     ("\u00bb", '"'), ("\u201c", '"'), ("\u201d", '"')):
        raw = raw.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.lower()
    stripped = re.sub(r"[\u2013\u2014]", " ", stripped)
    # Keep a minus sign that belongs to a number ("[-3, 12]", "x = -4"), and
    # turn every other hyphen/apostrophe into a word separator ("don't" ->
    # "don t", "suis-moi" -> "suis moi", "Bouftou-Wolle" -> "bouftou wolle").
    stripped = re.sub(r"(?<=[\s\[(,=])-(?=\d)|^-(?=\d)", "\u2212", stripped)
    stripped = re.sub(r"['-]", " ", stripped)
    stripped = stripped.replace("\u2212", "-")
    stripped = re.sub(r"\s+", " ", stripped)
    return stripped.strip()


_WORD_RE = re.compile(r"[a-z0-9_]+")
# Entity names may carry non-ASCII letters ("Explobomb β"). Grounding uses
# this tokenizer so such a name is matched whole instead of collapsing onto the
# base monster it shadows.
_NAME_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text: str) -> List[str]:
    return _WORD_RE.findall(fold(text))


def detect_language(text: str) -> str:
    try:
        from ai.lang_detect import detect
        found = detect(text or "")
        if getattr(found, "decided", False):
            return found.lang
    except Exception:  # noqa: BLE001 - language is metadata, not a gate
        pass
    return "en"


# -- entity grounding ------------------------------------------------------

@dataclass
class Entity:
    kind: str
    id: str
    name: str
    matched: str
    lang: str
    score: float

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id, "name": self.name,
                "matched": self.matched, "lang": self.lang,
                "score": round(self.score, 3)}


def _build_entity_stopwords() -> frozenset:
    """Words that are never entity mentions: function words and intent cues."""
    words = set(_SOCIAL) | set(_ARTICLES) | set(_FILLERS) | set(_BAG_WORDS)
    for table in (_CUES, _ACTION_CUES):
        for cue in table:
            words.update(cue.split())
    words.update(("and", "then", "with", "from", "into", "onto", "over",
                  "under", "out", "up", "down", "off", "here", "there",
                  "now", "next", "after", "before", "again", "more", "less",
                  "very", "too", "also", "only", "just", "still", "yet"))
    return frozenset(words)


_ENTITY_STOPWORDS = _build_entity_stopwords()


class _EntityIndex:
    """Normalised alias -> (kind, id, canonical name, lang) built from game tables."""

    def __init__(self) -> None:
        self.alias: Dict[str, List[Tuple[str, str, str, str]]] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            monsters = json.loads(MONSTERS_PATH.read_text(encoding="utf-8"))
            for row in monsters if isinstance(monsters, list) else []:
                if not isinstance(row, dict):
                    continue
                mid = str(row.get("id", "") or "")
                if not mid:
                    continue
                for lang, key in (("fr", "name_fr"), ("en", "name_en"), ("es", "name_es")):
                    self._add(str(row.get(key) or ""), "monster", mid, lang)
        except Exception as exc:  # noqa: BLE001 - grounding is an enhancement
            logger.debug("[prompt] monster table unavailable: %s", exc)
        try:
            payload = json.loads(ALIAS_INDEX_PATH.read_text(encoding="utf-8"))
            for key, row in (payload.get("entities") or {}).items():
                if not isinstance(row, dict):
                    continue
                kind, _, eid = str(key).partition(":")
                if not eid:
                    continue
                for lang in ("fr", "en", "es"):
                    self._add(str(row.get(lang) or ""), kind, eid, lang)
            for qkey, row in (payload.get("quests") or {}).items():
                if not isinstance(row, dict):
                    continue
                qid = str(row.get("id", qkey) or qkey)
                for lang in ("fr", "en", "es"):
                    self._add(str(row.get(lang) or ""), "quest", qid, lang)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[prompt] alias index unavailable: %s", exc)

    def _add(self, name: str, kind: str, eid: str, lang: str) -> None:
        key = fold(name)
        if len(key) < 3 or key.isdigit():
            return
        item = (kind, eid, name, lang)
        # Several keys per name: the folded form, the ASCII token form, and the
        # unicode token form. "Esprit de l'Air Altruiste" is only reachable
        # through the second one and "Explobomb β" through the third, because
        # the prompt side is tokenised before lookup.
        keys = {key, " ".join(_WORD_RE.findall(key)),
                " ".join(_NAME_WORD_RE.findall(key))}
        for alias in keys:
            if len(alias) < 3 or alias.isdigit():
                continue
            bucket = self.alias.setdefault(alias, [])
            if item not in bucket:
                bucket.append(item)

    def lookup(self, phrase: str) -> List[Tuple[str, str, str, str]]:
        self.load()
        key = fold(phrase)
        if not key:
            return []
        single = " " not in key
        if single and key in _ENTITY_STOPWORDS:
            return []
        candidates = (key, " ".join(_WORD_RE.findall(key)),
                      " ".join(_NAME_WORD_RE.findall(key)))
        for candidate in candidates:
            exact = self.alias.get(candidate)
            if exact:
                return list(exact)
        # Bounded fuzzy lookup for single typos ("bouftouu"): same first
        # letter, length within 1, and only for words that are not ordinary
        # vocabulary (so "market" never lands on an NPC named "Marke").
        if len(key) < 5 or not single:
            return []
        best: List[Tuple[str, str, str, str]] = []
        best_score = 0.0
        first = key[0]
        for alias, rows in self.alias.items():
            if alias[0] != first or abs(len(alias) - len(key)) > 1:
                continue
            if " " not in alias and alias in _ENTITY_STOPWORDS:
                continue
            score = difflib.SequenceMatcher(None, key, alias).ratio()
            if score >= 0.88:
                if score > best_score:
                    best_score, best = score, rows
                elif score == best_score:
                    best.extend(r for r in rows if r not in best)
        return best


_ENTITIES = _EntityIndex()


@lru_cache(maxsize=512)
def ground_entities(text: str, max_entities: int = 4) -> Tuple[Entity, ...]:
    """Find game entities named in `text`, longest n-gram first."""
    _ENTITIES.load()
    words = _NAME_WORD_RE.findall(fold(text))
    if not words:
        return ()
    found: List[Entity] = []
    used: set = set()
    # Longest n-gram first, so "Major-Yoberal Selim Quartz Replica" wins over
    # the "Major-Yoberal Selim" hiding inside it. Catalogue names reach six
    # tokens; a shorter window silently grounded the wrong monster.
    for size in (6, 5, 4, 3, 2, 1):
        for start in range(0, max(0, len(words) - size + 1)):
            span = tuple(range(start, start + size))
            if any(i in used for i in span):
                continue
            phrase = " ".join(words[i] for i in span)
            if len(phrase) < 3:
                continue
            rows = _ENTITIES.lookup(phrase)
            if not rows:
                continue
            kind, eid, name, lang = rows[0]
            exact = 1.0 if len(phrase) > 3 else 0.9
            found.append(Entity(kind, eid, name, phrase, lang, exact))
            used.update(span)
            if len(found) >= max_entities:
                return tuple(found)
    return tuple(found)


# -- scoring ---------------------------------------------------------------

@dataclass
class Understanding:
    text: str
    normalized: str
    lang: str
    intent: str
    slots: Dict[str, Any]
    confidence: float
    source: str
    entities: List[Entity] = field(default_factory=list)
    goals: List[str] = field(default_factory=list)
    conditions: Dict[str, Any] = field(default_factory=dict)
    negated: bool = False
    needs_clarification: bool = False
    question: str = ""
    # Set when the intent is clear but the target is a generic word ("the
    # boss"). The order is understood; it just cannot be executed yet, and the
    # policy must ask instead of inventing a monster called "boss".
    missing_target: str = ""
    scores: Dict[str, float] = field(default_factory=dict)

    def to_command(self) -> Dict[str, Any]:
        return {"text": self.text, "lang": self.lang, "intent": self.intent,
                "slots": dict(self.slots), "source": self.source,
                "confidence": round(float(self.confidence), 4)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text, "normalized": self.normalized, "lang": self.lang,
            "intent": self.intent, "slots": self.slots,
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
            "entities": [e.as_dict() for e in self.entities],
            "goals": self.goals, "conditions": self.conditions,
            "negated": self.negated,
            "needs_clarification": self.needs_clarification,
            "question": self.question,
            "missing_target": self.missing_target,
            "scores": {k: round(v, 2) for k, v in sorted(self.scores.items())},
        }


def _has_negation(low: str) -> bool:
    words = _WORD_RE.findall(low)
    for i, word in enumerate(words):
        if word in _NEGATIONS:
            return True
        if word in _NEGATION_STEMS and i + 1 < len(words) and words[i + 1] == "t":
            return True
    return False


def _negated_near(low: str, cue: str) -> bool:
    """True when a negation sits within three tokens before `cue`."""
    match = re.search(r"(?<![a-z0-9])" + re.escape(cue) + r"(?![a-z0-9])", low)
    if not match:
        return False
    before = _WORD_RE.findall(low[:match.start()])[-3:]
    for i, word in enumerate(before):
        if word in _NEGATIONS:
            return True
        if word in _NEGATION_STEMS and i + 1 < len(before) and before[i + 1] == "t":
            return True
    return False


def _fuzzy_token_hit(token: str, cue: str) -> float:
    if len(token) < 4 or len(cue) < 4:
        return 0.0
    if abs(len(token) - len(cue)) > 2:
        return 0.0
    ratio = difflib.SequenceMatcher(None, token, cue).ratio()
    return ratio if ratio >= 0.85 else 0.0


def _score_cues(text: str, table: Dict[str, float]) -> float:
    low = fold(text)
    words = set(_WORD_RE.findall(low))
    total = 0.0
    for cue, weight in table.items():
        if " " in cue:
            if cue in low and not _negated_near(low, cue):
                total += weight
            continue
        if cue in words:
            if not _negated_near(low, cue):
                total += weight
            continue
        for word in words:
            if _fuzzy_token_hit(word, cue) >= 0.85:
                if not _negated_near(low, word):
                    total += weight * 0.5
                break
    return total


def _any_cue_present(text: str) -> bool:
    low = fold(text)
    words = set(_WORD_RE.findall(low))
    for table in (_CUES, _ACTION_CUES):
        for cue in table:
            if " " in cue:
                if cue in low:
                    return True
            elif cue in words:
                return True
    return False


def _has_phrase(low: str, words: set, phrases: Sequence[str]) -> bool:
    return any(p in low for p in phrases)


def _intent_scores(text: str) -> Dict[str, float]:
    low = fold(text)
    words = set(_WORD_RE.findall(low))
    scores = {name: _score_cues(text, cues) for name, cues in _CUES.items()}

    has_market_word = any(w in words for w in _MARKET_WORDS) or any(
        p in low for p in _MARKET_PHRASES)
    sell_verb = bool(_RE_SELL_VERB.search(low)) and not any(
        _negated_near(low, w) for w in ("sell", "vends", "vendre", "vend",
                                         "vender", "vende", "verkaufe",
                                         "verkaufen") if w in words)
    buy_verb = bool(_RE_BUY_VERB.search(low))

    # Join/pass are fight actions, not farm orders.
    has_join = any(c in low for c in ("join", "rejoins", "rejoindre", "unete",
                                      "entra al combate", "beitreten"))
    has_pass = bool(re.search(
        r"\b(pass(?:e|er)?(?:\s+(?:le|the|el|den))?\s+(?:turn|tour|turno|zug)|"
        r"pass turn|passe le tour|pasa turno|pasa el turno|passe den zug)\b", low)) or (
        "pass" in words and ("turn" in words or "tour" in words or "turno" in words))
    if has_join or has_pass:
        scores["fight"] += 4.0
        scores["farm"] = max(0.0, scores["farm"] - 2.0)
    elif scores["farm"] > 0 and not any(
            w in words for w in ("combat", "fight", "bataille", "batalla",
                                 "combate", "attack", "attaquer", "attaque",
                                 "ataca", "angreifen", "kampf")):
        # "kill 20 tofus" / "fight mobs" are farm orders unless a join/pass
        # action is present; a bare "fight" verb stays a fight order.
        scores["farm"] += 1.0
        if "fight" in words and not any(
                w in words for w in ("mob", "mobs", "monster", "monsters",
                                     "monstre", "monstres", "monstruo",
                                     "monstruos")):
            scores["fight"] += 1.5

    # "stop the farm loop" / "arrête la boucle de farm" is farm.stop, while
    # "stop everything" is safe.stop.
    if scores["stop"] > 0 and scores["farm"] > 0:
        scores["farm"] = max(scores["farm"], scores["stop"] + 1.0)
        scores["stop"] *= 0.2

    # "what drops from a bouftou" / "sa sert a quoi la laine" ask the KB, not
    # for a farm order or a price.
    if any(p in low for p in ("what drops", "drops from", "drop from", "loot from",
                              "what does", "sert a quoi", "a quoi sert")):
        scores["knowledge"] += 3.0
        scores["farm"] *= 0.2
        scores["market"] *= 0.3

    # "how much is X going for" / "c'est combien X" is a market scan, not a
    # knowledge lookup.
    if any(p in low for p in ("how much is", "how much are", "combien coute",
                              "combien coute", "cuanto cuesta", "cuanto vale",
                              "c est combien", "c combien", "was kostet",
                              "que vaut", "ca vaut combien")):
        scores["market"] = max(scores["market"], scores["knowledge"] + 2.0)
        scores["knowledge"] *= 0.2

    # "what is happening right now" / "tu fais quoi la" ask for state.
    if any(p in low for p in ("happening", "going on", "machst du", "passiert",
                              "que haces", "que pasa", "fais quoi", "tu fais",
                              "estas haciendo", "are you doing", "tu fais quoi")):
        scores["state"] = max(scores["state"], scores["knowledge"] + 1.0)
        scores["knowledge"] *= 0.2

    # "put 5 wool on the ah for 2k" is an inventory sale in this project's
    # command contract (inv.sell carries item/quantity/price); a plain sell
    # verb naming the market stays a market listing.
    put_market = bool(_RE_PUT_MARKET.search(low)) and has_market_word
    if put_market and not sell_verb:
        scores["inventory"] = max(scores["inventory"], scores["market"] + 1.5)
        scores["market"] = 0.0

    # "5 wolle für 2k auf das ah": a bare item + price + market word with no
    # sell/buy/scan verb is an inventory sale with a price, like "put ... on ah".
    price_stated = _parse_price(low) is not None
    scan_question = any(p in low for p in (
        "how much", "combien", "cuanto", "prix", "precio", "preis", "price",
        "vale", "coute", "kostet", "scan", "cote", "going for", "worth"))
    if (has_market_word and price_stated and not sell_verb and not buy_verb
            and not put_market and not scan_question
            and not any(w in words for w in _LIST_WORDS)
            and not _RE_LIST_MARKET.search(low)):
        scores["inventory"] = max(scores["inventory"], scores["market"] + 1.5)
        scores["market"] = 0.0

    # Sell verbs are inventory sales unless a market target is named.
    if sell_verb and not has_market_word:
        scores["inventory"] = max(scores["inventory"], scores["market"] + 1.5)
        scores["market"] = 0.0
    elif buy_verb and not has_market_word:
        scores["market"] += 2.0

    # Quest read vs run vs inventory.
    if scores["quest"] > 0 and "inventory" in words and "quest" not in words and "quete" not in words:
        scores["quest"] *= 0.5

    # "where am i" / "what is my level" are state, not knowledge.
    if any(p in low for p in ("where am i", "ou suis je", "donde estoy",
                              "wo bin ich", "what is my level",
                              "what level am i", "quel est mon niveau",
                              "que nivel tengo")):
        scores["state"] += 4.0
        scores["knowledge"] *= 0.25

    # "where is X" is knowledge, not travel.
    if re.search(r"\bwhere (?:is|are|can i find|to find)\b", low) or "ou est" in low or "ou trouver" in low:
        scores["knowledge"] += 2.0
        scores["travel"] *= 0.5

    return scores


def _has_market_target(text: str) -> bool:
    low = fold(text)
    words = set(_WORD_RE.findall(low))
    return any(w in words for w in _MARKET_WORDS) or any(p in low for p in _MARKET_PHRASES)


def _pick_action(text: str, intent: str) -> Optional[str]:
    low = fold(text)
    words = set(_WORD_RE.findall(low))
    if intent == "quest":
        if _QUEST_ACTION_ADVANCE.search(low):
            return "advance"
        if _QUEST_ACTION_LIST.search(low):
            return "list"
        if _QUEST_ACTION_RUN.search(low):
            return "run"
        if _RE_QUEST_ID.search(low):
            return "run"
        return "list"
    if intent == "farm":
        if _STOP_ACTION.search(low):
            return "stop"
        return "start"
    if intent == "inventory":
        if _RE_SELL_VERB.search(low) and _score_cues(text, _ACTION_CUES["sell"]) > 0:
            return "sell"
        if _RE_PUT_MARKET.search(low) and _has_market_target(text):
            return "sell"
        if _has_market_target(text) and _parse_price(low) is not None:
            return "sell"
        return "list"
    if intent == "market":
        if _RE_BUY_VERB.search(low):
            return "scan"
        if any(w in words for w in ("scan", "scanne", "scanner", "escanea", "price",
                                    "prix", "precio", "preis", "how", "combien",
                                    "cuanto", "vale", "coute", "kostet")):
            return "scan"
        if _RE_LIST_MARKET.search(low):
            return "list"
        if any(w in words for w in _LIST_WORDS):
            return "list"
        if any(p in low for p in ("what i have", "whats mine", "mes items",
                                  "was steht", "que tengo", "jai quoi",
                                  "j ai quoi", "on sale", "en vente")):
            return "list"
        return "scan"
    if intent == "fight":
        if _PASS_ACTION.search(low):
            return "pass"
        return "join"
    return None


# -- slot extraction -------------------------------------------------------

def _clean_phrase(value: str) -> str:
    value = (value or "").strip(" .,!?:;\"'()[]{}")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _strip_lead(value: str) -> str:
    """Drop leading articles, possessives and fillers."""
    parts = value.split()
    while parts and parts[0] in _ARTICLES:
        parts.pop(0)
    return " ".join(parts)


def _strip_trailing_fillers(value: str) -> str:
    parts = [p for p in value.split() if p not in _FILLERS]
    return " ".join(parts)


def _title(value: str) -> str:
    return " ".join(part[:1].upper() + part[1:] for part in value.split() if part)


def _restore_case(raw: str, low: str, phrase: str) -> str:
    """Slice the original spelling of a folded phrase back out of `raw`."""
    if not phrase:
        return ""
    if len(raw) == len(low):
        idx = low.find(phrase)
        if idx >= 0:
            return raw[idx:idx + len(phrase)]
    return phrase


def _proper(raw: str, low: str, phrase: str) -> str:
    restored = _restore_case(raw, low, phrase)
    if not restored:
        return ""
    return restored if any(ch.isupper() for ch in restored) else _title(restored)


def _cut_words(value: str, stop: frozenset) -> str:
    out: List[str] = []
    for word in value.split():
        if word in stop or re.search(r"\d", word):
            break
        out.append(word)
    return " ".join(out)


def _cut_conjunctions(value: str) -> str:
    return re.split(
        r"\b(?:and|then|puis|et|y|und|dann|ensuite|after|apres|with|avec|"
        r"please|pls|plz|stp|svp|now|maintenant|ahora|bitte)\b",
        value)[0].strip()


def _mask_spans(low: str, patterns: Sequence[re.Pattern]) -> str:
    chars = list(low)
    for pattern in patterns:
        for match in pattern.finditer(low):
            for i in range(match.start(), match.end()):
                chars[i] = " "
    return "".join(chars)


def _find_quantity(low: str) -> Optional[int]:
    masked = _mask_spans(low, (
        _RE_COORD_BRACKET, _RE_COORD_XY, _RE_QUEST_ID, _RE_LEVEL,
        _RE_PRICE_K, _RE_PRICE_WORD, _RE_PRICE_PREP,
    ))
    m = _RE_QTY_WORD.search(masked)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,5})\s*x\b", masked)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,5})\s+(?=[a-z])", masked)
    if m:
        return int(m.group(1))
    return None


def _parse_price(low: str) -> Optional[int]:
    m = _RE_PRICE_K.search(low)
    if m:
        return int(m.group(1)) * 1000
    m = _RE_PRICE_WORD.search(low)
    if m:
        return int(m.group(1))
    m = _RE_PRICE_PREP.search(low)
    if m:
        return int(m.group(1))
    return None


def _entity_for(entities: Sequence[Entity], kinds: Sequence[str]) -> Optional[Entity]:
    for kind in kinds:
        for ent in entities:
            if ent.kind == kind:
                return ent
    return None


def _entity_in_text(ent: Optional[Entity], low: str) -> bool:
    if ent is None:
        return False
    name = fold(ent.name)
    return bool(name) and name in low


def _extract_coords(low: str) -> Dict[str, int]:
    coord = (_RE_COORD_BRACKET.search(low) or _RE_COORD_XY.search(low)
             or _RE_COORD_NATURAL.search(low))
    if coord:
        return {"x": int(coord.group(1)), "y": int(coord.group(2))}
    return {}


def _extract_area(low: str) -> str:
    prefix = re.compile(
        r"\b(?:in|at|dans|a|en|au|aux|sur|im|bei|del|de|du|des|von|near|"
        r"pres de|cerca de|for|pour|para|fur)\s+")
    for match in prefix.finditer(low):
        candidate = _cut_words(low[match.end():], _AREA_STOP)
        candidate = _strip_lead(_clean_phrase(candidate))
        candidate = _strip_trailing_fillers(candidate)
        if len(candidate) >= 2 and candidate not in _ARTICLES:
            return candidate
    # "quete astrub seulement" / "quests astrub only": area right after the
    # quest noun without a preposition.
    tail = re.search(r"\b(?:quests?|quetes?|misiones?|missions?|auftrag\w*)\s+(.+)", low)
    if tail:
        candidate = _cut_words(tail.group(1), _AREA_STOP)
        candidate = _strip_lead(_clean_phrase(candidate))
        candidate = _strip_trailing_fillers(candidate)
        if len(candidate) >= 2 and candidate not in _ARTICLES:
            return candidate
    return ""


def _extract_zaap(low: str) -> str:
    words = set(_WORD_RE.findall(low))
    if not any(w in words for w in ("zaap", "teleport", "teleporter",
                                    "teletransport", "tp")):
        return ""
    prefix = re.compile(
        r"\b(?:travel|go|aller|ve|ir|geh\w*|va|teleport\w*|teletransport\w*|tp)\s+"
        r"(?:to|a|en|vers|nach|zu|para|al)\s+")
    for match in prefix.finditer(low):
        dest = _cut_conjunctions(low[match.end():])
        dest = _strip_lead(_clean_phrase(dest))
        dest = _strip_trailing_fillers(dest)
        dest = _strip_lead(dest)
        if dest and not dest.startswith("zaap") and "zaap" not in dest.split():
            return dest
    match = _RE_ZAAP.search(low) or _RE_TELEPORT.search(low) or _RE_TP.search(low)
    if match:
        dest = _cut_conjunctions(match.group(1))
        dest = _strip_lead(_clean_phrase(dest))
        dest = _strip_trailing_fillers(dest)
        dest = re.sub(r"^(?:to|de|vers|a|pour|nach|para)\s+", "", dest)
        dest = _strip_lead(dest)
        if dest:
            return dest
    return ""


def _extract_farm_mob(low: str, entities: Sequence[Entity]) -> str:
    mob_ent = _entity_for(entities, ("monster",))
    if mob_ent is not None:
        return mob_ent.name
    match = _RE_FARM_VERB.search(low)
    if not match:
        return ""
    tail = low[match.end():]
    tail = _cut_conjunctions(tail)
    tail = re.split(
        r"\b(?:in|at|on|dans|en|for|pour|para|until|till|jusqu|zone|area|"
        r"region|map|with|inside|autour|near|pres de)\b", tail)[0]
    kept = [w for w in _WORD_RE.findall(tail)
            if w not in _FARM_NOISE and not w.isdigit()]
    return " ".join(kept[:3])


def _extract_farm_zone(low: str) -> str:
    prefix = re.compile(
        r"\b(?:in|zone|area|region|dans|en|zone de|region de|sur|on|im|bei|"
        r"map|dungeon|donjon|mazmorra)\s+")
    for match in prefix.finditer(low):
        candidate = _cut_words(low[match.end():], _ZONE_STOP)
        candidate = _strip_lead(_clean_phrase(candidate))
        candidate = _strip_trailing_fillers(candidate)
        if len(candidate) >= 2 and candidate not in _ARTICLES:
            return candidate
    return ""


def _extract_chat(low: str, raw: str, lang: str) -> Dict[str, Any]:
    slots: Dict[str, Any] = {}
    phrase_match = _RE_CHANNEL_PHRASE.search(low)
    channel = ""
    if phrase_match:
        phrase = phrase_match.group(0)
        for alias, canonical in _CHANNEL_ALIASES.items():
            if alias in phrase:
                channel = canonical
                break
    if not channel:
        word_match = _RE_CHANNEL_WORD.search(low)
        if word_match:
            channel = _CHANNEL_ALIASES.get(word_match.group(1), "")
    if channel:
        slots["channel"] = channel
    else:
        slots["channel"] = "general"
    quoted = _RE_SAY_QUOTED.search(raw)
    if quoted:
        slots["message"] = quoted.group(1).strip()
        return slots
    cleaned = _RE_CHANNEL_PHRASE.sub(" ", low)
    cleaned = _RE_CHANNEL_WORD.sub(" ", cleaned) if channel else cleaned
    match = _RE_SAY.search(cleaned)
    if match:
        message = _clean_phrase(_strip_lead(match.group(1)))
        # "tell them i am on my way" -> "i am on my way"; "di hola al grupo"
        # -> "hola" (the addressee is not part of the message).
        message = re.sub(
            r"^(?:them|him|her|us|everyone|everybody|all|the team|the group|"
            r"the guild|le groupe|el grupo|die gruppe)\s+", "", message)
        message = re.sub(
            r"\s+(?:al|a la|a|au|aux|zur|zum|im|in|dans|en|del|de|the|group|"
            r"grupo|gruppe|team|equipe|equipo|gilde|guilde)\s*$", "", message)
        message = _clean_phrase(message)
        if message:
            slots["message"] = _restore_case(raw, low, message)
    return slots


def _extract_slots(text: str, intent: str, action: Optional[str],
                   entities: Sequence[Entity], lang: str) -> Dict[str, Any]:
    low = fold(text)
    slots: Dict[str, Any] = {}
    if action and intent in ("quest", "farm", "inventory", "market", "fight", "stop"):
        slots["action"] = action

    coords = _extract_coords(low)
    if coords:
        slots.update(coords)

    if intent == "stop":
        slots["action"] = "all"
        return slots

    if intent == "follow":
        match = re.search(
            r"\b(?:follow|suis|suivre|sigueme|seguir|folge|accompagne|accompany)\b"
            r"\s*(?:(?:moi|mich|mir|me|mi)\b)?\s*(.*)$", low)
        name = _clean_phrase(match.group(1)) if match else ""
        name = _strip_lead(_strip_trailing_fillers(name))
        if name and name not in ("me", "moi", "mi", "mich", "mir"):
            ent = _entity_for(entities, ("npc",))
            if ent is not None and _entity_in_text(ent, low):
                slots["name"] = ent.name
            else:
                slots["name"] = _proper(text, low, name)
        return slots

    if intent == "travel":
        if "x" in slots:
            return slots
        zaap = _extract_zaap(low)
        if zaap:
            slots["zaap"] = _proper(text, low, zaap)
            return slots
        match = _RE_TRAVEL_DEST.search(low)
        if match:
            dest = _cut_conjunctions(match.group(1))
            dest = _strip_lead(_clean_phrase(dest))
            dest = _strip_trailing_fillers(dest)
            dest = _strip_lead(dest)
            ent = _entity_for(entities, ("map", "npc"))
            if ent is not None and _entity_in_text(ent, low):
                if ent.kind == "map":
                    slots["map_id"] = ent.id
                else:
                    slots["npc"] = ent.id
            elif dest and not dest.startswith("zaap"):
                slots["area"] = _proper(text, low, dest)
        return slots

    if intent == "quest":
        qm = _RE_QUEST_ID.search(low)
        if qm:
            slots["quest_id"] = int(qm.group(1))
        lm = _RE_LEVEL.search(low)
        if lm:
            slots["level_min"] = int(lm.group(1))
        if re.search(r"\b(?:dungeon|donjon|mazmorra|mazmorras|kerker|dungeons?)\b", low):
            slots["dungeon_only"] = True
        area = _extract_area(low)
        if area:
            slots["area"] = _proper(text, low, area)
        return slots

    if intent == "farm":
        qty = _find_quantity(low)
        if qty is not None:
            slots["quantity"] = qty
        if action == "stop":
            return slots
        mob_ent = _entity_for(entities, ("monster",))
        item_ent = _entity_for(entities, ("item",))
        gather = bool(_RE_GATHER_VERB.search(low))
        if mob_ent is not None:
            slots["mob"] = mob_ent.name
        elif gather:
            if item_ent is not None and _entity_in_text(item_ent, low):
                slots["resource"] = item_ent.name
            else:
                gm = _RE_GATHER_VERB.search(low)
                if gm:
                    tail = low[gm.end():]
                    resource = _cut_words(tail, _FARM_NOISE) if tail.strip() else ""
                    if not resource:
                        # Verb-final languages: "holz sammeln" / "bois recolter".
                        resource = _cut_words(low[:gm.start()], _FARM_NOISE)
                else:
                    resource = ""
                resource = _strip_lead(_strip_trailing_fillers(_clean_phrase(resource)))
                if resource:
                    slots["resource"] = _restore_case(text, low, resource)
        else:
            mob = _extract_farm_mob(low, entities)
            if mob and fold(mob) in _RESOURCE_WORDS and _entity_for(entities, ("monster",)) is None:
                slots["resource"] = _restore_case(text, low, mob)
            elif mob:
                mob_ent2 = _entity_for(entities, ("monster",))
                if mob_ent2 is not None and _entity_in_text(mob_ent2, low):
                    slots["mob"] = mob_ent2.name
                else:
                    slots["mob"] = _restore_case(text, low, mob)
            elif item_ent is not None and _entity_in_text(item_ent, low):
                slots["resource"] = item_ent.name
        zone = _extract_farm_zone(low)
        if zone:
            slots["zone"] = _proper(text, low, zone)
        return slots

    if intent == "inventory":
        if action == "list":
            return slots
        match = _RE_SELL_VERB.search(low) or _RE_PUT_MARKET.search(low)
        remainder = low[match.end():] if match else low
        price = _parse_price(low)
        if price is not None:
            slots["price"] = price
            slots["price_rule"] = "fixed"
        remainder = re.split(
            r"\b(?:for|at|pour|a|para|fur|auf|price|prix|precio|preis|please|"
            r"pls|plz|stp|svp|now|maintenant|ahora|bitte|merci|thanks|on|in|"
            r"of|from|dans|en|au|sur|al|del|ah|hdv|market|"
            r"marche|markt|subasta|auction)\b",
            remainder)[0]
        remainder = _clean_phrase(remainder)
        lead = re.match(r"^(\d{1,5})\s*x?\s+(.+)$", remainder)
        if lead:
            slots.setdefault("quantity", int(lead.group(1)))
            remainder = lead.group(2).strip()
        if "quantity" not in slots:
            qty = _find_quantity(low)
            if qty is not None:
                slots["quantity"] = qty
        words = _WORD_RE.findall(remainder)
        all_words = [w for w in words if w in _BAG_WORDS]
        # Re-admit inner linking words ("laine de bouftou") but not leading ones.
        keep = {"de", "du", "des", "d", "of"}
        rest = [w for w in words if (w in keep or (w not in _BAG_WORDS
                and w not in _ARTICLES and w not in _FILLERS
                and w not in ("in", "on", "from", "dans", "en")))]
        while rest and rest[0] in keep:
            rest.pop(0)
        while rest and rest[-1] in keep:
            rest.pop()
        if all_words and not rest:
            slots["all"] = True
            return slots
        item_ent = _entity_for(entities, ("item",))
        phrase = " ".join(rest)
        if item_ent is not None and phrase and fold(item_ent.name) == fold(phrase):
            slots["item"] = item_ent.name
            return slots
        if rest:
            slots["item"] = _restore_case(text, low, phrase)
        elif all_words:
            slots["all"] = True
        else:
            slots["all"] = True
        return slots

    if intent == "market":
        qty = _find_quantity(low)
        if qty is not None:
            slots["quantity"] = qty
        price = _parse_price(low)
        if price is not None:
            slots["price"] = price
        if action == "list":
            match = _RE_LIST_MARKET.search(low)
            item = ""
            if match:
                item = _clean_phrase(match.group(1))
                item = _strip_lead(item)
                lead = re.match(r"^(\d{1,5})\s*x?\s+(.+)$", item)
                if lead:
                    slots.setdefault("quantity", int(lead.group(1)))
                    item = lead.group(2).strip()
                item = _strip_lead(_strip_trailing_fillers(item))
            if not item:
                ent = _entity_for(entities, ("item",))
                if ent is not None and _entity_in_text(ent, low):
                    item = ent.name
            if not item:
                sell = _RE_SELL_VERB.search(low)
                if sell:
                    item = _cut_words(low[sell.end():], _FILLERS | _ARTICLES | {"on", "in", "at", "au", "sur", "en", "al", "dans", "the", "market", "hdv", "subasta", "marche", "markt"})
                    item = _strip_lead(_strip_trailing_fillers(_clean_phrase(item)))
            if item:
                ent_item = _entity_for(entities, ("item",))
                if ent_item is not None and fold(ent_item.name) == fold(item):
                    item = ent_item.name
                else:
                    item = _restore_case(text, low, item)
                slots["item"] = item
            if "price" in slots:
                slots["price_rule"] = "fixed"
            return slots
        # scan / buy
        item = ""
        match = _RE_SCAN.search(low)
        if match:
            item = _clean_phrase(match.group(1))
            item = re.sub(
                r"^(?:(?:the|le|la|les|el|los|las|den|der|das|ein|eine)\s+)?"
                r"(?:price|prix|precio|preis)\s+(?:of|de|du|des|von|del)?\s*",
                "", item)
            item = re.sub(
                r"^(?:the|le|la|les|el|los|las|den|der|das|ein|eine|of|de|du|des|von|del)\s+",
                "", item)
            item = _strip_lead(_strip_trailing_fillers(_clean_phrase(item)))
            item = re.sub(
                r"\s+(?:going for|cost|costs|worth|at the moment|right now|"
                r"rn|now|these days|currently)\s*$", "", item)
            item = _clean_phrase(item)
        if not item:
            ent = _entity_for(entities, ("item",))
            if ent is not None and _entity_in_text(ent, low):
                item = ent.name
        if not item:
            buy = _RE_BUY_VERB.search(low)
            if buy:
                tail = _cut_conjunctions(low[buy.end():])
                tail = _clean_phrase(tail)
                lead = re.match(r"^(\d{1,5})\s*x?\s+(.+)$", tail)
                if lead:
                    slots.setdefault("quantity", int(lead.group(1)))
                    tail = lead.group(2)
                tail = _strip_lead(_strip_trailing_fillers(tail))
                tail = re.sub(
                    r"^(?:(?:the|le|la|les|el|los|las|des|du|de|some)\s+)+",
                    "", tail)
                item = tail
            elif not match:
                item = _cut_words(low, _MARKET_WORDS | _LIST_WORDS | _FILLERS | _ARTICLES)
                item = _strip_lead(_strip_trailing_fillers(_clean_phrase(item)))
                if item in ("the", "market", "hdv"):
                    item = ""
        if item:
            ent_item = _entity_for(entities, ("item",))
            if ent_item is not None and fold(ent_item.name) == fold(item):
                item = ent_item.name
            else:
                item = _restore_case(text, low, item)
            slots["item"] = item
        return slots

    if intent == "fight":
        if action == "join":
            ent = _entity_for(entities, ("monster",))
            if ent is not None:
                slots["target"] = ent.name
        return slots

    if intent == "chat":
        return _extract_chat(low, text, lang)

    if intent == "knowledge":
        match = _RE_KNOWLEDGE_QUERY.search(low)
        query = _clean_phrase(match.group(1)) if match else ""
        query = _strip_lead(_strip_trailing_fillers(query))
        ent = _entity_for(entities, ("item", "monster", "npc", "quest", "map"))
        if ent is not None:
            if not query or fold(ent.name) == fold(query):
                query = ent.name
            kind = {"monster": "monster", "item": "item", "npc": "npc",
                    "quest": "quest", "map": "map"}.get(ent.kind)
            if kind:
                slots["kind"] = kind
        if not query:
            query = _clean_phrase(re.sub(
                r"\b(?:what|is|are|the|a|an|of|search|for|find|info|about|on|"
                r"where|can|i|how|much|to|cherche|trouve|suche|finde|busca)\b",
                " ", low))
            query = _strip_lead(_strip_trailing_fillers(query))
        if query:
            slots["query"] = _restore_case(text, low, query)
        if "kind" not in slots:
            if any(w in low for w in ("price", "prix", "precio", "preis", "kamas")):
                slots["kind"] = "price"
            elif any(w in low for w in ("quest", "quete", "mision", "mission", "auftrag")):
                slots["kind"] = "quest"
            elif any(w in low for w in ("drop", "loot", "xp")):
                slots["kind"] = "item"
        return slots

    return slots


def _mask_slots(intent: str, slots: Dict[str, Any]) -> Dict[str, Any]:
    allowed = INTENT_SLOTS.get(intent, set())
    cleaned: Dict[str, Any] = {}
    for key, value in slots.items():
        if key not in allowed or value is None or value == "" or value is False:
            continue
        cleaned[key] = value
    # Tool defaults are not user intent.
    if cleaned.get("quantity") == 1 and intent in ("inventory", "market"):
        cleaned.pop("quantity", None)
    if cleaned.get("price_rule") == "median_minus_1" and intent == "market" and "price" in cleaned:
        cleaned.pop("price_rule", None)
    return cleaned


# -- decomposition ---------------------------------------------------------

def decompose_goals(text: str) -> List[str]:
    """Split a compound prompt into ordered goal clauses.

    Separators are multilingual connectives ("then", "puis", "y luego", "danach",
    ";", newlines) and numbered list markers. A prompt with none of them is
    returned unchanged as a single goal.
    """
    raw = (text or "").strip()
    if not raw:
        return []
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    out: List[str] = []
    for line in lines:
        line = re.sub(r"^\s*(?:\d{1,2}[).:-]|[-*\u2022])\s*", "", line).strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip(" .,") for p in _SEPARATORS.split(line) if p and p.strip(" .,")]
        out.extend(parts or [line])
    return out


def split_conditions(text: str) -> Tuple[str, Dict[str, Any]]:
    """Separate an 'until ...' tail into structured conditions."""
    m = _UNTIL.search(text or "")
    if not m:
        return (text or "").strip(), {}
    body = (text[:m.start()]).strip(" ,;")
    tail = m.group(2).strip()
    if fold(m.group(1)) == "bis" and not _looks_like_condition(tail):
        return (text or "").strip(), {}
    conditions: Dict[str, Any] = {"until": tail}
    lm = re.search(r"(\d{1,9})", tail)
    if lm and any(w in fold(tail) for w in ("level", "niveau", "nivel", "stufe", "lvl")):
        conditions["until_level"] = int(lm.group(1))
    elif lm and any(w in fold(tail) for w in ("kamas", "gold", "or", "money", "argent", "dinero")):
        conditions["until_kamas"] = int(lm.group(1))
    return (body or text).strip(), conditions


def _looks_like_condition(tail: str) -> bool:
    low = fold(tail)
    return bool(re.search(r"\d", low)) or any(w in low for w in _CONDITION_WORDS)


# -- optional LLM ----------------------------------------------------------

_LLM_SYSTEM = (
    "You are the intent parser for a Dofus Touch farm agent. Turn the user's "
    "message into strict JSON only: "
    '{"intent": one of ' + json.dumps(list(INTENTS)) + ", "
    '"slots": object using only these keys: ' + json.dumps(sorted({k for s in INTENT_SLOTS.values() for k in s})) + ", "
    '"confidence": number 0..1, "goals": array of strings (ordered sub-goals if compound), '
    '"language": ISO code}. '
    "Never invent an intent outside the list. If the message is chit-chat or "
    "unactionable, use intent 'unknown' and confidence 0. Do not explain."
)


def _llm_config() -> Optional[Dict[str, str]]:
    url = (os.environ.get("DOFUS_PROMPT_LLM_URL") or os.environ.get("DOFUS_LLM_URL") or "").strip()
    if not url:
        return None
    return {
        "url": url,
        "model": (os.environ.get("DOFUS_PROMPT_LLM_MODEL") or os.environ.get("DOFUS_LLM_MODEL") or "gpt-4o-mini").strip(),
        "key": (os.environ.get("DOFUS_PROMPT_LLM_API_KEY") or os.environ.get("DOFUS_LLM_API_KEY") or "").strip(),
        "timeout": (os.environ.get("DOFUS_PROMPT_LLM_TIMEOUT") or "8").strip(),
    }


def _call_llm(text: str, lang: str) -> Optional[Dict[str, Any]]:
    config = _llm_config()
    if not config:
        return None
    payload = json.dumps({
        "model": config["model"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": _LLM_SYSTEM},
            {"role": "user", "content": f"language_hint={lang}\nmessage={text}"},
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if config["key"]:
        headers["Authorization"] = "Bearer " + config["key"]
    try:
        timeout = max(1.0, min(30.0, float(config["timeout"])))
    except ValueError:
        timeout = 8.0
    try:
        request = urllib.request.Request(config["url"], data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit user config
            body = json.loads(response.read().decode("utf-8", errors="replace"))
        content = body["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(content).strip())
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None
        intent = str(parsed.get("intent") or "")
        if intent not in INTENTS or intent == "unknown":
            return None
        slots = parsed.get("slots") if isinstance(parsed.get("slots"), dict) else {}
        slots = {k: v for k, v in slots.items()
                 if k in INTENT_SLOTS.get(intent, set()) and v is not None}
        confidence = float(parsed.get("confidence") or 0.0)
        confidence = max(0.0, min(1.0, confidence))
        goals = parsed.get("goals")
        if not isinstance(goals, list):
            goals = []
        goals = [str(g) for g in goals if isinstance(g, (str, int, float)) and str(g).strip()]
        return {"intent": intent, "slots": slots, "confidence": confidence,
                "goals": goals, "language": str(parsed.get("language") or lang)}
    except Exception as exc:  # noqa: BLE001 - optional enhancement, never a gate
        logger.debug("[prompt] LLM understanding unavailable: %s", exc)
        return None


# -- public API ------------------------------------------------------------

def _clarification_question(lang: str) -> str:
    if lang == "fr":
        return ("Je n'ai pas compris l'ordre. Essaie par exemple : \u00ab farm bouftous \u00bb, "
                "\u00ab va en [-2, 3] \u00bb, \u00ab fais les qu\u00eates \u00bb, "
                "\u00ab vends tout mon sac \u00bb.")
    if lang == "es":
        return ("No entend\u00ed la orden. Prueba por ejemplo: \u00ab farmea bouftous \u00bb, "
                "\u00ab ve a [-2, 3] \u00bb, \u00ab haz las misiones \u00bb, \u00ab vende todo \u00bb.")
    if lang == "de":
        return ("Ich habe den Befehl nicht verstanden. Beispiele: \u00ab farme bouftous \u00bb, "
                "\u00ab geh zu [-2, 3] \u00bb, \u00ab mach die Quests \u00bb, "
                "\u00ab verkaufe alles \u00bb.")
    return ("I couldn't understand that order. Try e.g. \"farm bouftous\", "
            "\"go to [-2, 3]\", \"do the quests\", \"sell everything\".")


def _negated_question(lang: str) -> str:
    if lang == "fr":
        return "Compris : je ne ferai pas \u00e7a. Que veux-tu que je fasse \u00e0 la place ?"
    if lang == "es":
        return "Entendido: no har\u00e9 eso. \u00bfQu\u00e9 quieres que haga en su lugar?"
    if lang == "de":
        return "Verstanden: das mache ich nicht. Was soll ich stattdessen tun?"
    return "Understood: I won't do that. What would you like me to do instead?"


def _learned_lookup(text: str, learner: Any) -> Optional[Dict[str, Any]]:
    """The learned-table command for `text`, or None.

    `learner` is an optional `PromptLearner` used for held-out scoring;
    `False` disables the table (rule-only evaluation); `None` uses the live
    table from `agent.self_improve` (reloaded when the file changes).
    """
    if learner is False:
        return None
    try:
        if learner is not None:
            return learner.lookup(text)
        from agent.self_improve import learned_lookup
        return learned_lookup(text)
    except Exception as exc:  # noqa: BLE001 - learned table is an enhancement
        logger.debug("[prompt] learned lookup skipped: %s", exc)
        return None


def _learned_tool(text: str, learner: Any) -> Optional[Dict[str, Any]]:
    """The learned classifier's tool prediction for an unseen phrasing."""
    if learner is False:
        return None
    try:
        if learner is not None:
            return learner.predict_tool(text)
        from agent.self_improve import learned_tool
        return learned_tool(text)
    except Exception as exc:  # noqa: BLE001 - learned table is an enhancement
        logger.debug("[prompt] learned tool prediction skipped: %s", exc)
        return None


def _understand_single(text: str, *, allow_llm: bool, source: str,
                       learner: Any = None) -> Understanding:
    raw = (text or "").strip()
    low = fold(raw)
    lang = detect_language(raw)
    negated_text = _has_negation(low)
    # Learned phrases (labelled utterances, confirmed live phrasings, user
    # corrections) are consulted first. A negated sentence never takes this
    # path: "don't sell" must not be served from "sell".
    if raw and not negated_text:
        learned = _learned_lookup(raw, learner)
        if learned and learned.get("intent") in INTENTS and learned["intent"] != "unknown":
            slots = _mask_slots(learned["intent"], learned.get("slots") or {})
            return Understanding(raw, low, lang, learned["intent"], slots,
                                 float(learned.get("confidence") or 0.92),
                                 "learned", goals=[raw], scores={})
    scores = _intent_scores(raw) if raw else {name: 0.0 for name in INTENTS}
    ranked = sorted(((score, name) for name, score in scores.items() if name != "unknown"), reverse=True)
    best_score, best_intent = ranked[0] if ranked else (0.0, "unknown")
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0

    words = _WORD_RE.findall(low)
    social = bool(words) and all(w in _SOCIAL for w in words)
    if not raw:
        return Understanding(raw, low, lang, "auto", {}, 1.0, source, goals=[])
    # The learned classifier generalises beyond exact phrases: when the rule
    # scorer has no strong signal, its prediction names the tool (and action).
    predicted = None
    if not social and not negated_text and best_score < 1.5:
        candidate = _learned_tool(raw, learner)
        if (candidate and candidate.get("intent") in INTENTS
                and candidate["intent"] != "unknown"):
            predicted = candidate
            best_intent = predicted["intent"]
            best_score = max(best_score, 1.0)
            runner_up = 0.0
    negated = best_score <= 0.0 and negated_text and _any_cue_present(raw)
    if best_score <= 0.0 or social:
        understanding = Understanding(
            raw, low, lang, "unknown", {}, 0.0, source,
            negated=negated,
            needs_clarification=bool(negated) or not social,
            question=_negated_question(lang) if negated else ("" if social else _clarification_question(lang)),
            scores=scores)
    else:
        # Confidence is calibrated, not cosmetic: the slope/ceiling were fitted
        # on a held-out split of the labelled utterances (accuracy 1.0 at a
        # mean confidence of ~0.87 gives ECE <= 0.15).  The learned classifier
        # contributes its own posterior, shrunk toward 0.5 because a Naive
        # Bayes posterior on a few hundred rows is itself overconfident.
        confidence = min(0.95, 0.55 + 0.10 * best_score
                         + 0.03 * max(0.0, best_score - runner_up))
        if predicted is not None:
            learned_conf = 0.30 + 0.55 * float(predicted.get("confidence") or 0.5)
            confidence = max(confidence, min(0.90, learned_conf))
        elif best_score < 1.5:
            confidence = min(confidence, 0.40)
        entities = list(ground_entities(raw))
        action = (predicted.get("action") if predicted is not None else None) or _pick_action(raw, best_intent)
        slots = _mask_slots(best_intent, _extract_slots(raw, best_intent, action, entities, lang))
        if predicted is not None and predicted.get("action") and "action" not in slots:
            slots["action"] = predicted["action"]
        needs_clarification = confidence < 0.45 and predicted is None
        question = _clarification_question(lang) if needs_clarification else ""
        missing_target = ""
        if best_intent == "farm" and slots.get("action") != "stop":
            missing_target = _generic_target(slots.get("mob"))
            if missing_target:
                slots.pop("mob", None)
            elif not slots.get("mob") and not slots.get("resource"):
                missing_target = _generic_target_in_text(low)
            if missing_target:
                needs_clarification = True
                question = _target_question(lang, missing_target)
        understanding = Understanding(
            raw, low, lang, best_intent, slots, confidence, source,
            entities=entities, needs_clarification=needs_clarification,
            question=question, missing_target=missing_target, scores=scores)

    if allow_llm and not social:
        llm = _call_llm(raw, lang)
        if llm is not None and (llm["confidence"] >= 0.5 or understanding.intent == "unknown"):
            entities = understanding.entities or list(ground_entities(raw))
            slots = _mask_slots(llm["intent"], llm["slots"])
            # Fill missing slots from the local extractor (grounded names win).
            local_action = _pick_action(raw, llm["intent"])
            local_slots = _mask_slots(llm["intent"], _extract_slots(raw, llm["intent"], local_action, entities, lang))
            for key, value in local_slots.items():
                slots.setdefault(key, value)
            understanding = Understanding(
                raw, low, llm["language"] or lang, llm["intent"], slots,
                max(llm["confidence"], 0.5), "llm", entities=entities,
                goals=llm["goals"], scores=scores,
                needs_clarification=llm["confidence"] < 0.45,
                question="" if llm["confidence"] >= 0.45 else _clarification_question(lang))
        elif llm is not None and llm["goals"]:
            understanding.goals = llm["goals"]
    return understanding


def understand(text: str, *, allow_llm: bool = True, source: str = "rule",
               learner: Any = None) -> Understanding:
    """Parse a natural-language prompt into an `Understanding`.

    `learner` selects the learned phrase table: None (live table), False
    (rules only), or a `PromptLearner` instance (held-out scoring).
    """
    raw = (text or "").strip()
    clauses = decompose_goals(raw)
    body, conditions = split_conditions(raw)
    if len(clauses) > 1:
        first = _understand_single(clauses[0], allow_llm=allow_llm, source=source,
                                   learner=learner)
        # Compound goals: the first clause is the active intent; the rest are
        # carried in `goals` for the autopilot to run in order.
        first.goals = clauses
        first.conditions = conditions
        if not first.needs_clarification:
            first.question = ""
        return first
    result = _understand_single(body, allow_llm=allow_llm, source=source,
                                learner=learner)
    result.goals = decompose_goals(raw) or ([body] if body else [])
    result.conditions = conditions
    return result


def parse(text: str, *, allow_llm: bool = True) -> Dict[str, Any]:
    """Return the `agent.commands` schema for one prompt."""
    return understand(text, allow_llm=allow_llm).to_command()


def parse_goals(text: str, *, allow_llm: bool = False) -> List[Understanding]:
    """Parse every decomposed clause of a compound prompt.

    Clauses the user negated ("then don't sell anything") are dropped when
    there is at least one positive clause left, so a compound order never
    executes a forbidden action.
    """
    parsed = [understand(clause, allow_llm=allow_llm) for clause in decompose_goals(text)]
    positive = [u for u in parsed if not u.negated]
    return positive if positive else parsed


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Understand a natural-language farm prompt")
    parser.add_argument("text", nargs="+", help="prompt to parse")
    parser.add_argument("--no-llm", action="store_true", help="force offline parsing")
    parser.add_argument("--json", action="store_true", help="print full JSON")
    args = parser.parse_args(argv)
    text = " ".join(args.text)
    result = understand(text, allow_llm=not args.no_llm)
    print(json.dumps(result.to_dict() if args.json else result.to_command(),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
