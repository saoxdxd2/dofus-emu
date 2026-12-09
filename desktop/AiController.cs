using System;
using System.Collections.Generic;
using System.Threading;

namespace DofusFarm.UI
{
    /// <summary>
    /// Always-on AI loop arming: wait for a client window, then start its loop.
    /// Pure business logic with no UI control types.
    /// </summary>
    public sealed class AiController
    {
        private readonly AiPanel _aiPanel;
        private readonly Action<string> _log;
        private readonly Func<bool> _isClosing;

        public AiController(AiPanel aiPanel, Action<string> log, Func<bool> isClosing)
        {
            _aiPanel = aiPanel;
            _log = log;
            _isClosing = isClosing;
        }

        public void AutoStartAi(string instanceName, Action<string> armInstanceStart)
        {
            try
            {
                if (_aiPanel == null || string.IsNullOrEmpty(instanceName)) return;
                if (!_aiPanel.AiEnabledFor(instanceName))
                {
                    _log("[AI] " + instanceName + ": AI is switched off for this instance; not starting");
                    return;
                }
                bool armed = false;
                foreach (string id in _aiPanel.AiStartSet(instanceName))
                {
                    armed = true;
                    armInstanceStart(id);
                }
                if (!armed) _log("[AI] no open instance to drive; launch an instance first");
            }
            catch (Exception ex) { _log("[AI] auto-start failed: " + ex.Message); }
        }

        public void ArmInstanceStart(string instanceName, Action<string> startInstance)
        {
            if (_aiPanel == null || string.IsNullOrEmpty(instanceName)) return;
            if (_aiPanel.IsRunningFor(instanceName)) return;

            _aiPanel.NoteAiStartPending(instanceName, true);
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    for (int i = 0; i < 20; i++)
                    {
                        if (_isClosing()) return;
                        if (_aiPanel == null || _aiPanel.IsRunningFor(instanceName)) return;
                        if (!_aiPanel.AiEnabledFor(instanceName))
                        {
                            _log("[AI] " + instanceName + ": switched off while its client was starting; no loop started");
                            return;
                        }
                        if (_aiPanel.HasClientWindow(instanceName))
                        {
                            startInstance(instanceName);
                            return;
                        }
                        Thread.Sleep(1000);
                    }
                    _log("[AI] " + instanceName + ": client window never registered; AI not started");
                }
                finally
                {
                    _aiPanel.NoteAiStartPending(instanceName, false);
                }
            });
        }
    }
}
