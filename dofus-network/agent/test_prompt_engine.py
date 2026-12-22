"""Tests for the natural-language prompt understanding engine.

Covers the four-language gold command set, paraphrases/typos/entity grounding,
compound and negated orders, clarification, the command-schema legality mask,
and the wiring into `agent.commands`, `RulePolicy` and `_goal_mode`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.commands import (INTENT_SLOTS, INTENTS, SLOT_KEYS, from_tool,  # noqa: E402
                            intent_tool, parse_command, rule_parse)
from agent.planner import _goal_mode  # noqa: E402
from agent.prompt_engine import (_ENTITY_STOPWORDS, _LLM_SYSTEM,  # noqa: E402
                                 Understanding, decompose_goals,
                                 fold, ground_entities, parse, parse_goals,
                                 split_conditions, understand)
from agent.runtime import RulePolicy  # noqa: E402


def _gold_rows():
    path = REPO_ROOT / "data" / "core_sft_v4" / "gold.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_gold_intent_accuracy():
    rows = _gold_rows()
    assert len(rows) >= 60
    hits = 0
    for row in rows:
        want = from_tool(row.get("tool", ""), row.get("args"), row.get("goal", ""),
                         lang=row.get("lang"))
        got = rule_parse(row.get("goal", ""))
        assert got["intent"] in INTENTS
        assert set(got["slots"]) <= set(SLOT_KEYS)
        assert set(got["slots"]) <= INTENT_SLOTS[got["intent"]]
        hits += got["intent"] == want["intent"]
    assert hits / len(rows) >= 0.95, f"{hits}/{len(rows)} intents"


def test_gold_tool_bridge():
    rows = _gold_rows()
    hits = 0
    for row in rows:
        got = rule_parse(row.get("goal", ""))
        tool = intent_tool(got["intent"], got["slots"].get("action"))
        hits += tool == row.get("tool")
    assert hits / len(rows) >= 0.95, f"{hits}/{len(rows)} tools"


def test_specific_slot_expectations():
    assert rule_parse("stop everything now")["slots"] == {"action": "all"}
    assert rule_parse("follow me")["slots"] == {}
    assert rule_parse("auto")["intent"] == "auto"
    assert rule_parse("vends tout")["slots"] == {"action": "sell", "all": True}
    assert rule_parse("vends 5 bouftou wool")["slots"] == {
        "action": "sell", "quantity": 5, "item": "bouftou wool"}
    assert rule_parse("go to [12, 8]")["slots"] == {"x": 12, "y": 8}
    assert rule_parse("va en [-3, 12]")["slots"] == {"x": -3, "y": 12}
    assert rule_parse("zaap Astrub")["slots"] == {"zaap": "Astrub"}
    assert rule_parse("list my quests")["slots"]["action"] == "list"
    assert rule_parse("do all the quests")["slots"]["action"] == "run"
    assert rule_parse("stop the farm loop")["intent"] == "farm"
    assert rule_parse("stop the farm loop")["slots"] == {"action": "stop"}


def test_social_and_unknown():
    social = rule_parse("hello are you a bot?")
    assert social["intent"] == "unknown"
    assert social["confidence"] == 0.0
    assert social["slots"] == {}
    unclear = understand("make coffee please", allow_llm=False)
    assert unclear.intent == "unknown"
    assert unclear.needs_clarification is True
    assert unclear.question


def test_paraphrase_typo_and_grounding():
    clear = understand("could you clear the bouftou for a bit?", allow_llm=False)
    assert clear.intent == "farm"
    assert clear.slots["mob"] == "Bouftou"
    assert any(e.kind == "monster" for e in clear.entities)

    typo = understand("farm bouftouu", allow_llm=False)
    assert typo.intent == "farm"
    assert typo.slots["mob"] == "Bouftou"

    # Ordinary words must never be grounded as entities.
    auto = understand("auto", allow_llm=False)
    assert auto.intent == "auto"
    assert auto.entities == []
    assert "market" in _ENTITY_STOPWORDS

    zaap = understand("go to the zaap and travel to Sufokia", allow_llm=False)
    assert zaap.intent == "travel"
    assert zaap.slots == {"zaap": "Sufokia"}

    dungeon = understand("kill all mobs in the dungeon", allow_llm=False)
    assert dungeon.intent == "farm"
    assert "mob" not in dungeon.slots
    assert dungeon.slots.get("zone") == "Dungeon"


def test_multilingual_slots():
    assert understand("scan le prix de la Laine de Bouftou", allow_llm=False).slots["item"] == "Laine de Bouftou"
    assert understand("vende todo el inventario", allow_llm=False).slots == {
        "action": "sell", "all": True}
    assert understand("sag Hallo im Teamchat", allow_llm=False).slots == {
        "channel": "team", "message": "Hallo"}
    assert understand("wo bin ich?", allow_llm=False).intent == "state"
    assert understand("Kampf beitreten", allow_llm=False).slots == {"action": "join"}


def test_compound_goals_and_negation():
    goals = parse_goals("kill 20 tofu then sell the loot")
    assert [u.intent for u in goals] == ["farm", "inventory"]
    assert goals[0].slots["quantity"] == 20
    assert goals[0].slots["mob"] == "Tofu"
    assert goals[1].slots == {"action": "sell", "all": True}

    # A negated clause is dropped from a compound order instead of executed.
    kept = parse_goals("farm bouftou then don t sell anything")
    assert [u.intent for u in kept] == ["farm"]

    neg = understand("don t sell anything", allow_llm=False)
    assert neg.negated is True
    assert neg.intent == "unknown"
    assert neg.needs_clarification is True
    assert "won't" in neg.question

    # "don't stop" must never be read as stop, and the policy must decline it.
    assert understand("don t stop", allow_llm=False).intent != "stop"
    assert RulePolicy().choose("don t stop", {}, None) is None

    full = understand("kill 20 tofu then sell the loot", allow_llm=False)
    assert full.intent == "farm"
    assert full.goals == ["kill 20 tofu", "sell the loot"]


def test_conditions_are_preserved():
    body, conditions = split_conditions("farm until level 20")
    assert body == "farm"
    assert conditions["until_level"] == 20
    u = understand("farm until level 20", allow_llm=False)
    assert u.intent == "farm"
    assert u.conditions["until_level"] == 20
    assert u.goals == ["farm until level 20"]
    _, kamas = split_conditions("farm until 5000 kamas")
    assert kamas["until_kamas"] == 5000


def test_decompose_goals_multilingual():
    assert decompose_goals("farm bouftou; then go to zaap Astrub") == [
        "farm bouftou", "go to zaap Astrub"]
    assert decompose_goals("fais les quetes puis vends tout") == [
        "fais les quetes", "vends tout"]
    # "puis-je" is an inversion, not the "then" connective.
    assert len(decompose_goals("quelles quetes puis-je faire a Amakna ?")) == 1


def test_fold_keeps_negative_coordinates():
    assert fold("va en [-3, 12]") == "va en [-3, 12]"
    assert fold("suis-moi") == "suis moi"
    assert fold("don't sell") == "don t sell"


def test_command_schema_contract():
    cmd = parse("kill 20 tofu then sell the loot", allow_llm=False)
    assert set(cmd) == {"text", "lang", "intent", "slots", "source", "confidence"}
    assert cmd["intent"] == "farm"
    assert parse_command("stop everything now") == rule_parse("stop everything now")


def test_llm_contract_is_closed_vocabulary():
    for intent in INTENTS:
        assert intent in _LLM_SYSTEM
    assert "unknown" in _LLM_SYSTEM
    # LLM output is validated by `_call_llm`; with no endpoint configured it is a no-op.
    import os
    saved = {key: os.environ.pop(key, None) for key in
             ("DOFUS_PROMPT_LLM_URL", "DOFUS_LLM_URL")}
    try:
        from agent.prompt_engine import _call_llm, _llm_config
        assert _llm_config() is None
        assert _call_llm("farm bouftou", "en") is None
    finally:
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


def test_policy_and_goal_mode_wiring():
    assert RulePolicy().choose("folge mir", {}, None).tool == "nav.follow"
    call = RulePolicy().choose("arrête la boucle de farm", {}, None)
    assert call is not None and call.tool == "farm.stop"
    farm = RulePolicy().choose("could you clear the bouftou for a bit?", {}, None)
    assert farm is not None and farm.tool == "farm.start"
    assert farm.args.get("monster") == "Bouftou"
    assert RulePolicy().choose("do all the quests", {}, None) is None

    assert _goal_mode("could you clear the bouftou for a bit?") == "farm"
    assert _goal_mode("farm bouftouu") == "farm"
    modes = {text: _goal_mode(text) for text in (
        "can you play the game ?", "play for me", "take over",
        "do everything", "can you play the quests ?", "fight mobs",
        "list my quests", "zaap Astrub")}
    assert modes == {
        "can you play the game ?": "auto", "play for me": "auto",
        "take over": "auto", "do everything": "auto",
        "can you play the quests ?": "quest", "fight mobs": "farm",
        "list my quests": "quest", "zaap Astrub": "order"}


def test_ground_entities_returns_known_monsters():
    found = ground_entities("kill 20 tofu")
    assert any(e.kind == "monster" and e.name == "Tofu" for e in found)


def test_defeat_verbs_are_farm_orders_in_four_languages():
    """A kill verb names a farm order, not a join: the fight intent is only for
    joining or passing an open fight."""
    cases = {
        "defeat Minotoror": "Minotoror",
        "beat Hell Mina": "Hell Mina",
        "slay the Royal Blueberry Jelly": "Royal Blueberry Jelly",
        "vanquish the Wa Wabbit": "Wa Wabbit",
        "vaincre le Minotoror": "Minotoror",
        "derrotar al Dragon Cochon": "Dragon Cochon",
        "besiege den Minotoror": "Minotoror",
    }
    for text, mob in cases.items():
        got = understand(text, allow_llm=False, learner=False)
        assert got.intent == "farm", text
        assert got.slots.get("mob") == mob, (text, got.slots)
        assert got.slots.get("action") == "start", text
        assert not got.missing_target, text


_CATALOGUE_CACHE = None
_UNDERSTAND_FARM_CACHE = {}


def _catalogue():
    global _CATALOGUE_CACHE
    if _CATALOGUE_CACHE is None:
        _CATALOGUE_CACHE = json.loads(
            (REPO_ROOT / "data" / "cache" / "monsters_full.json")
            .read_text(encoding="utf-8"))
    return _CATALOGUE_CACHE


def _understand_farm(name: str):
    key = name
    if key not in _UNDERSTAND_FARM_CACHE:
        _UNDERSTAND_FARM_CACHE[key] = understand(
            "farm %s" % name, allow_llm=False, learner=False)
    return _UNDERSTAND_FARM_CACHE[key]


def test_every_boss_name_grounds_as_a_farm_target():
    """The catalogue ships 215 bosses; each must be reachable from a prompt."""
    from agent.prompt_engine import _GENERIC_TARGETS
    catalogue = _catalogue()
    bosses = [row for row in catalogue if row.get("is_boss")]
    assert len(bosses) >= 200
    for row in bosses:
        for name in (row.get("name_fr"), row.get("name_en")):
            got = _understand_farm(name)
            assert got.intent == "farm", name
            assert got.slots.get("mob") == name, (name, got.slots)
            assert not got.missing_target, name
    # No real monster may be swallowed by the generic-target words.
    for row in catalogue:
        assert fold(row.get("name_fr") or "") not in _GENERIC_TARGETS


def test_a_generic_boss_target_asks_instead_of_inventing_a_monster():
    for text in ("kill the boss", "beat the boss", "defeat the boss",
                 "farm the boss", "slay the end boss", "kill the mini boss",
                 "vaincre le boss", "derrotar al jefe", "besiege den boss"):
        got = understand(text, allow_llm=False, learner=False)
        assert got.intent == "farm", text
        assert "mob" not in got.slots, (text, got.slots)
        assert got.missing_target == "boss", text
        assert got.needs_clarification and got.question, text

    # A real monster whose name merely contains a generic word stays a target.
    kept = understand("derrotar al Jefe cocodrail", allow_llm=False, learner=False)
    assert kept.slots.get("mob") == "Jefe cocodrail"
    assert not kept.missing_target
    # Stopping is executable without a target.
    assert understand("stop farming the boss", allow_llm=False,
                      learner=False).slots.get("action") == "stop"


def test_the_policy_refuses_a_generic_boss_instead_of_farming_anything():
    policy = RulePolicy()
    assert policy.choose("kill the boss", {}, None) is None
    assert "boss" in policy.last_no_call
    call = policy.choose("defeat Minotoror", {}, None)
    assert call is not None and call.tool == "farm.start"
    assert call.args.get("monster") == "Minotoror"


def test_grounding_never_picks_a_different_monster():
    """The expensive failure is a name that resolves to *another* monster: the
    farm loop then fights the wrong thing. Checked over the whole table with
    the cheap grounding call."""
    catalogue = _catalogue()
    wrong = []
    for row in catalogue:
        for key in ("name_fr", "name_en"):
            name = row.get(key)
            if not name:
                continue
            for entity in ground_entities("farm %s" % name):
                if entity.kind == "monster" and fold(entity.name) != fold(name):
                    wrong.append((name, entity.name))
    assert wrong == [], wrong[:10]


def test_the_risky_names_survive_the_full_pipeline():
    """Bosses, long names and non-ASCII names through `understand` itself.

    The exhaustive sweep is ~45 s; this covers every class that ever broke --
    a name hiding inside another name, an apostrophe, a Greek suffix, a six-word
    name -- and the invariant test above covers the rest of the table.
    """
    import re as _re

    from agent.prompt_engine import _NAME_WORD_RE

    catalogue = _catalogue()
    risky = set()
    for row in catalogue:
        for key in ("name_fr", "name_en"):
            name = row.get(key)
            if not name:
                continue
            tokens = _NAME_WORD_RE.findall(fold(name))
            if (row.get("is_boss") or len(tokens) >= 4
                    or _re.search(r"[^\x00-\x7f]", name)):
                risky.add(name)
    assert len(risky) >= 500
    misses = []
    for name in sorted(risky):
        got = _understand_farm(name)
        mob = got.slots.get("mob")
        if got.intent != "farm" or not mob or fold(mob) != fold(name):
            misses.append((name, mob, got.intent))
    assert misses == [], misses[:10]


def test_a_name_containing_another_name_keeps_the_longest_match():
    got = understand("farm Major-Yoberal Selim Quartz Replica", allow_llm=False,
                     learner=False)
    assert got.slots.get("mob") == "Major-Yoberal Selim Quartz Replica"
    # A non-ASCII suffix must not collapse onto the base monster either.
    assert understand("farm Explobomb β", allow_llm=False,
                      learner=False).slots.get("mob") == "Explobomb β"


def test_german_bis_inside_a_name_is_not_an_until_condition():
    body, conditions = split_conditions("farm Goblimp the Bis Kit")
    assert body == "farm Goblimp the Bis Kit"
    assert conditions == {}
    body, conditions = split_conditions("farm bis level 60")
    assert body == "farm"
    assert conditions.get("until_level") == 60
    assert understand("farm Goblimp the Bis Kit", allow_llm=False,
                      learner=False).slots.get("mob") == "Goblimp the Bis Kit"
