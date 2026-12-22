"""Regression pins for the desktop AI controls, self-improvement wiring and stealth.

These are static checks (plus one tiny runtime check for the idle trainer) because
the desktop UI is C# and cannot be exercised on a headless Linux runner.  Each
assertion names the behaviour that would silently disappear if the line moved.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NETWORK = ROOT / "dofus-network"
if str(NETWORK) not in sys.path:
    sys.path.insert(0, str(NETWORK))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def test_desktop_prompt_editor_and_per_instance_prompts():
    settings = _read(ROOT / "desktop" / "AiSettings.cs")
    panel = _read(ROOT / "desktop" / "AiPanel.cs")
    pages = _read(ROOT / "desktop" / "pages.cs")

    # Requirement 5: an edit-prompt button next to Start, with its own shortcut
    # listed in the shortcut area (the page is filled from AiSettings.Actions).
    assert 'map["edit_prompt"] = (int)Keys.F9;' in settings
    assert '"edit_prompt"' in settings[settings.find("public static string[] Actions()"):]
    assert 'case "edit_prompt": return "Edit the AI prompt";' in settings
    assert "AiSettings.FillShortcutList(_list, _settings.Shortcuts);" in pages
    assert "private Button _btnPrompt;" in panel
    assert "_btnPrompt.Click += delegate { EditPrompt(); };" in panel
    assert "public void EditPrompt()" in panel
    assert 'case "edit_prompt": EditPrompt(); break;' in panel
    assert '_btnPrompt.Text = string.IsNullOrEmpty(key) ? "Edit prompt" : "Edit prompt (" + key + ")";' in panel

    # Requirement 6 / 4: per-instance prompts persisted in ai_settings.ini and
    # written to a per-instance goals file so several loops can run different
    # natural-language orders at the same time.
    assert "public Dictionary<string, string> Prompts =" in settings
    assert 'key.StartsWith("prompt.")' in settings
    assert 'sb.AppendLine("prompt." + instance + "=" + Escape(prompt));' in settings
    assert "public string PromptFor(string instanceId)" in settings
    assert "public void SetPrompt(string instanceId, string text)" in settings
    assert "string goals = _settings.PromptFor(instanceId).Trim();" in panel
    assert 'childGoalsFile = Path.Combine(stateDir, "ai_goals." + instance + ".txt");' in panel
    assert 'string args = "--goals-file \\"" + childGoalsFile + "\\""' in panel


def test_self_improve_wiring_and_idle_trainer(monkeypatch, tmp_path):
    autopilot = _read(NETWORK / "agent" / "autopilot.py")
    assert "self._note_self_improve(goal, call, bool(step_ok), verdict)" in autopilot
    assert "self._flush_self_improve()" in autopilot
    assert 'str(REPO_ROOT / "tools" / "session_close.py")' in autopilot
    assert 'REPO_ROOT / "kaggle" / "toolkit"' not in autopilot

    # The desktop host launches dofus-network/run_autopilot.py; without this
    # shim every AI start from the UI fails with "missing ...run_autopilot.py".
    shim = NETWORK / "run_autopilot.py"
    assert shim.is_file()
    assert "from agent.autopilot import main" in _read(shim)

    from ai import idle_trainer as IT

    monkeypatch.setattr(IT, "bridge_busy", lambda: False)
    lock = tmp_path / "autopilot.dofus-01.lock"
    lock.write_text("busy", encoding="utf-8")
    reason = IT.refusal_reason(tmp_path)
    assert reason is not None and "autopilot lock present" in reason
    lock.unlink()
    assert IT.refusal_reason(tmp_path) is None

    # A busy machine must not start a training round at all.
    lock.write_text("busy", encoding="utf-8")
    result = IT.run_once(5, "prompt", tmp_path, tmp_path / "learning.json")
    assert result["ran"] is False and "autopilot lock present" in result["reason"]


def test_spoofing_layers_are_preserved():
    disguise = _read(ROOT / "scripts" / "mobile-disguise.js")
    for marker in (
        "webdriver: false",
        "defineProp(navigator, 'userAgentData', {",
        "window.__agentDirective = function(payload) {",
        "window.__agentMarkActivity('directive')",
        "snap.prices = priceRows;",
        "action: (running || waiting) ? 'stop_one' : 'start_one'",
        "this.aiWaiting = !!waiting && !this.aiRunning;",
    ):
        assert marker in disguise, "stealth marker missing from mobile-disguise.js: " + marker

    webview = _read(ROOT / "desktop" / "WebView2ClientForm.cs")
    assert "AddScriptToExecuteOnDocumentCreatedAsync(_options.DisguiseScript)" in webview
    assert '--proxy-server=\\"http://127.0.0.1:{0}\\"' in webview

    engine = _read(ROOT / "desktop" / "FarmEngine.cs")
    assert "internal sealed class InProcessProxyServer" in engine
    assert "GetScriptPath(\"mobile-disguise.js\")" in engine

    linux = _read(ROOT / "desktop" / "Linux" / "LinuxClientWindow.cs")
    assert 'query["agent"] = "1";' in linux
    assert 'query["hostshim"] = "1";' in linux
    assert 'query["relayPort"] = relayPort.ToString(CultureInfo.InvariantCulture);' in linux

    profile = _read(ROOT / "desktop" / "DeviceProfile.cs")
    assert "class DeviceProfile" in profile
