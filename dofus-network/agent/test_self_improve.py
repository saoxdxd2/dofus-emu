"""Tests for the self-improvement loop (prompt learning, gate, promotion, idle trainer)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import self_improve as SI  # noqa: E402
from agent.prompt_engine import understand  # noqa: E402
from agent.commands import from_tool, intent_tool  # noqa: E402
from ai import self_improve as rounds  # noqa: E402
from ai import idle_trainer as idle  # noqa: E402


def _learner(tmp_path: Path, name: str = "learning.json") -> SI.PromptLearner:
    return SI.PromptLearner(tmp_path / name)


def _cmd(tool: str, args: dict, text: str) -> dict:
    return from_tool(tool, args, text)


def test_live_phrase_needs_two_hits_labelled_serves_at_once(tmp_path):
    learner = _learner(tmp_path)
    command = _cmd("inv.list", {}, "show my bags")
    assert learner.record("show my bags", command, source="live") is True
    assert learner.lookup("show my bags") is None
    assert learner.record("Show  my bags", command, source="live") is True
    hit = learner.lookup("show my bags")
    assert hit and hit["intent"] == "inventory" and hit["slots"]["action"] == "list"

    learner.record("next quest step", _cmd("quest.advance", {}, "next quest step"),
                   source="labelled")
    assert learner.lookup("next quest step")["intent"] == "quest"


def test_correction_overrides_live_and_demotion_disables(tmp_path):
    learner = _learner(tmp_path)
    wrong = _cmd("farm.start", {"monster": "Bouftou"}, "vends le bouftou")
    right = _cmd("inv.sell", {"item": "bouftou"}, "vends le bouftou")
    learner.record("vends le bouftou", wrong, source="live")
    assert learner.record("vends le bouftou", wrong, source="live") is True
    assert learner.record("vends le bouftou", right, source="live") is False
    assert learner.lookup("vends le bouftou")["intent"] == "farm"
    assert learner.record("vends le bouftou", right, source="correction") is True
    assert learner.lookup("vends le bouftou")["intent"] == "inventory"

    live = _cmd("safe.stop", {}, "halte tout de suite")
    for _ in range(2):
        learner.record("halte tout de suite", live, source="live")
    assert learner.lookup("halte tout de suite") is not None
    for _ in range(SI.DEMOTE_MIN_FAILS):
        learner.record_outcome("halte tout de suite", ok=False, verdict="failed")
    assert learner.lookup("halte tout de suite") is None


def test_save_merges_and_keeps_a_demotion(tmp_path):
    path = tmp_path / "learning.json"
    first = SI.PromptLearner(path)
    command = _cmd("safe.stop", {}, "arret complet")
    first.record("arret complet", command, source="labelled")
    first.save()

    second = SI.PromptLearner(path)
    second.record("arret complet", command, source="live")
    second.record("autre phrase", _cmd("state.snapshot", {}, "autre phrase"), source="labelled")
    second.aliases["arret complet"]["active"] = False
    second.save()

    third = SI.PromptLearner(path)
    assert third.lookup("arret complet") is None
    assert third.lookup("autre phrase")["intent"] == "state"


def test_learned_table_is_used_by_understand_but_never_over_negation(tmp_path):
    learner = _learner(tmp_path)
    learner.record("show my bags", _cmd("inv.list", {}, "show my bags"), source="labelled")
    learned = understand("show my bags", allow_llm=False, learner=learner)
    assert learned.source == "learned"
    assert learned.intent == "inventory" and learned.slots.get("action") == "list"
    assert intent_tool(learned.intent, learned.slots.get("action")) == "inv.list"

    learner.record("sell anything", _cmd("inv.sell", {"item": "anything"}, "sell anything"),
                   source="labelled")
    negated = understand("don t sell anything", allow_llm=False, learner=learner)
    assert negated.source != "learned"
    assert negated.intent == "unknown" and negated.negated is True


def test_tool_classifier_generalises_to_unseen_phrasing(tmp_path):
    rows = []
    for i in range(12):
        rows.append({"goal": "farm bouftou %dx" % (i + 1), "tool": "farm.start",
                     "args": {"monster": "Bouftou", "kill_count": i + 1}})
        rows.append({"goal": "sell laine de bouftou %dx" % (i + 1), "tool": "inv.sell",
                     "args": {"item": "laine de bouftou", "quantity": i + 1}})
    learner = _learner(tmp_path)
    fit = learner.fit_tool_model(rows)
    assert fit["fitted"] is True
    pred = learner.predict_tool("farm bouftou")
    assert pred is not None and pred["tool"] == "farm.start"
    assert pred["confidence"] >= SI.MIN_PREDICT_PROB
    pred = learner.predict_tool("sell laine de bouftou")
    assert pred is not None and pred["tool"] == "inv.sell"


def test_ece_and_gate_reject_inert_overconfident_and_gainless():
    assert SI.ece([0.9, 0.9], [True, True]) == pytest.approx(0.1)
    assert SI.ece([0.95, 0.95], [False, False]) == pytest.approx(0.95)

    base = {"n": 20, "accuracy": 0.7, "ece": 0.05, "score": 0.675, "non_inert": True}
    inert = dict(base, accuracy=1.0, score=1.0, non_inert=False)
    assert SI.gate(base, inert)["promote"] is False
    overconf = dict(base, accuracy=0.95, ece=0.40, score=0.75)
    assert "overconfident" in SI.gate(base, overconf)["reason"]
    same = dict(base)
    assert "no held-out gain" in SI.gate(base, same)["reason"]
    better = dict(base, accuracy=0.85, ece=0.05, score=0.825)
    assert SI.gate(base, better)["promote"] is True
    assert SI.gate(None, better)["promote"] is True


def test_score_predictions_measures_tool_and_slots():
    rows = [
        {"goal": "go to [4, -19]", "tool": "nav.goto", "args": {"x": 4, "y": -19}},
        {"goal": "stop everything", "tool": "safe.stop", "args": {}},
    ]

    def good(row):
        return understand(row["goal"], allow_llm=False, learner=False).to_command(), 0.9

    scored = SI.score_predictions(rows, good)
    assert scored["n"] == 2 and scored["accuracy"] == 1.0
    assert scored["non_inert"] is True

    def bad(row):
        return {"intent": "state", "slots": {}}, 0.9

    scored = SI.score_predictions(rows, bad)
    assert scored["accuracy"] == 0.0
    assert scored["ece"] == pytest.approx(0.9)


def test_promote_backs_up_and_rollback_restores(tmp_path):
    live = tmp_path / "model.onnx"
    cand = tmp_path / "model.candidate.onnx"
    root = tmp_path / "si"
    live.write_bytes(b"incumbent")
    cand.write_bytes(b"candidate")
    row = SI.promote_artifact(cand, live, reason="held-out gain", root=root)
    assert live.read_bytes() == b"candidate"
    assert row["backup"] and Path(row["backup"]).read_bytes() == b"incumbent"
    assert SI.ledger(root)[-1]["kind"] == "promote"
    restored = SI.rollback_artifact(live, root=root)
    assert restored["kind"] == "rollback"
    assert live.read_bytes() == b"incumbent"
    assert SI.rollback_artifact(live, root=root)["restored_from"] == row["backup"]


def test_online_observer_learns_only_attributed_steps_and_flushes(tmp_path):
    observer = SI.SelfImprove(root=tmp_path / "si", learning_path_override=tmp_path / "l.json",
                              session_id="s-test")
    # A planner detour: goal parses to farm.start but the executed tool is nav.goto.
    assert observer.observe("farm bouftou", "nav.goto", ok=True, verdict="advanced") is False
    for _ in range(2):
        assert observer.observe("farm bouftou", "farm.start", ok=True, verdict="advanced") is True
    assert observer.learner.lookup("farm bouftou")["intent"] == "farm"
    row = observer.flush()
    assert row and row["steps"] == 3 and row["wins"] == 3
    assert (tmp_path / "si" / "sessions.jsonl").is_file()


def test_prompt_rounds_gate_and_ledger(tmp_path):
    rows = []
    for i in range(12):
        rows.append({"goal": "zapzap bouftou %d" % i, "tool": "farm.start",
                     "args": {"monster": "Bouftou"}})
        rows.append({"goal": "blorp laine %d" % i, "tool": "inv.sell",
                     "args": {"item": "laine"}})
    learning = tmp_path / "learning.json"
    root = tmp_path / "si"
    result = rounds.run_prompt_rounds(rounds=1, learning=learning, root=root, rows=rows)
    assert result["ok"] is True
    assert len(result["rounds"]) == 1
    assert SI.ledger(root)[-1]["kind"] == "round"
    # Re-running with the same data cannot beat the incumbent: the gate refuses.
    again = rounds.run_prompt_rounds(rounds=1, learning=learning, root=root, rows=rows)
    assert again["promoted"] == 0
    assert again["rounds"][0]["promoted"] is False


def test_idle_trainer_refuses_when_busy_and_runs_when_idle(tmp_path, monkeypatch):
    app = tmp_path / "appdata"
    app.mkdir()
    monkeypatch.setenv("DOFUS_APP_DATA_ROOT", str(app))
    monkeypatch.setattr(idle, "bridge_busy", lambda: False)
    lock = app / "autopilot.dofus-01.lock"
    lock.write_text("{}", encoding="utf-8")
    assert "autopilot lock present" in idle.refusal_reason(app)
    skipped = idle.run_once(5, "prompt", root=app, learning=tmp_path / "l.json")
    assert skipped["ran"] is False
    lock.unlink()
    assert idle.refusal_reason(app) is None

    monkeypatch.setattr(idle, "bridge_busy", lambda: True)
    assert idle.refusal_reason(app) == "client bridge is answering"
    monkeypatch.setattr(idle, "bridge_busy", lambda: False)
    result = idle.run_once(5, "prompt", root=tmp_path / "si", learning=tmp_path / "l.json")
    assert result["ran"] is True
    assert result["backend"] == "prompt"


def test_cli_status_and_sync(tmp_path, capsys, monkeypatch):
    path = tmp_path / "learning.json"
    monkeypatch.setenv("DOFUS_PROMPT_LEARNING", str(path))
    assert SI.main(["sync"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["entries"] >= 90 and out["model"]["fitted"] is True
    assert SI.main(["stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["active"] >= 90
    assert rounds.main(["--status", "--learning", str(path), "--root", str(tmp_path / "si")]) == 0
    # Autopilot-format logs can glue two JSON objects onto one line; the salvage
    # reader is the only safe way to read them.
    from agent import jsonio
    log = tmp_path / "autopilot.dofus-01.jsonl"
    log.write_text('{"kind": "step"}\n{"kind": "step"}{"kind": "step"}\n',
                   encoding="utf-8")
    assert len(list(jsonio.iter_rows(log))) == 3
