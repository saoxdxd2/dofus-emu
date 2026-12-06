using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;

namespace DofusFarm.Engine
{
    public sealed class LinuxWebViewBackend : IClientBackend, IAgentBridgeHost
    {
        private readonly ConcurrentDictionary<string, LinuxClientWindow> _windows = new ConcurrentDictionary<string, LinuxClientWindow>(StringComparer.OrdinalIgnoreCase);
        private readonly ConcurrentDictionary<string, ClientInstanceState> _states = new ConcurrentDictionary<string, ClientInstanceState>(StringComparer.OrdinalIgnoreCase);
        private readonly ConcurrentDictionary<string, Process> _autopilot = new ConcurrentDictionary<string, Process>(StringComparer.OrdinalIgnoreCase);
        private readonly ConcurrentDictionary<string, bool> _pendingLoginWait = new ConcurrentDictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
        private readonly string _repoRoot;
        private readonly Action<string> _externalLog;

        public string Name { get { return "Linux Photino WebKitGTK"; } }
        public BackendType Type { get { return BackendType.WebView2Standalone; } }

        public event Action<string> OnLog;
        public event Action<string, ClientInstanceState> OnStateChanged;
        public event Action<string, string> OnAiRequest;

        public LinuxWebViewBackend() : this(FindRepoRoot(), null) { }

        public LinuxWebViewBackend(string repoRoot, Action<string> log = null)
        {
            _repoRoot = repoRoot;
            _externalLog = log;
        }

        private static string FindRepoRoot() => RepoRootLocator.Resolve();

        public bool IsSupported(out string failureReason)
        {
            failureReason = null;
            // Photino/WebKitGTK: assume supported on Linux desktop; runtime errors will surface on Start.
            return true;
        }

        public void Initialize()
        {
            Log("[LINUX-BACKEND] Initialized (Photino/WebKitGTK)");
        }

        public void Start(ClientLaunchOptions options)
        {
            if (options == null || string.IsNullOrEmpty(options.InstanceId)) return;
            string id = options.InstanceId;

            if (_windows.TryGetValue(id, out var existing))
            {
                Log("[" + id + "] already running or starting");
                return;
            }

            try
            {
                EnsureEntryUrl(options);
                var win = new LinuxClientWindow(options, Log);
                win.OnReady += instanceId => SetState(instanceId, ClientInstanceState.Running);
                win.OnAiRequest += HandleAiRequest;
                win.OnClosed += (instanceId) =>
                {
                    _pendingLoginWait.TryRemove(instanceId, out _);
                    _windows.TryRemove(instanceId, out _);
                    SetState(instanceId, ClientInstanceState.Stopped);
                    StopAutopilot(instanceId, "window closed");
                };
                if (!_windows.TryAdd(id, win)) return;
                SetState(id, ClientInstanceState.Starting);
                // Native creation owns the Running transition. Queued startup or
                // a failed window must not be reported as a running client.
                win.Start();
                Log("[" + id + "] started");
            }
            catch (Exception ex)
            {
                SetState(id, ClientInstanceState.Faulted);
                Log("[" + id + "] start failed: " + ex.Message);
            }
        }

        private void EnsureEntryUrl(ClientLaunchOptions options)
        {
            if (!string.IsNullOrEmpty(options.EntryUrl)) return;
            int webPort = 8765;
            int.TryParse(Environment.GetEnvironmentVariable("DOFUS_WEB_PORT") ?? "", out webPort);
            if (webPort <= 0) webPort = 8765;
            options.EntryUrl = "http://127.0.0.1:" + webPort + "/standalone.html";
        }

        public void Stop(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            SetState(instanceId, ClientInstanceState.Stopping);
            StopAutopilot(instanceId, "instance stop");
            if (_windows.TryRemove(instanceId, out var win))
            {
                try { win.Close(); } catch { }
                try { win.Dispose(); } catch { }
            }
            SetState(instanceId, ClientInstanceState.Stopped);
        }

        public void Focus(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            if (_windows.TryGetValue(instanceId, out var window)) window.Focus();
        }

        public ClientInstanceState GetState(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return ClientInstanceState.Stopped;
            return _states.TryGetValue(instanceId, out var s) ? s : ClientInstanceState.Stopped;
        }

        public ClientDiagnostics GetDiagnostics(string instanceId)
        {
            return new ClientDiagnostics
            {
                InstanceId = instanceId,
                Backend = Type,
                State = GetState(instanceId),
                WorkingSetMb = 0,
                PrivateCommitMb = 0,
                Details = ""
            };
        }

        public void TileWindows(bool edgeToEdge)
        {
            var ids = _windows.Keys.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToList();
            if (ids.Count == 0) return;
            // Basic tiling: just maximize all on Linux for now (Wayland makes precise positioning tricky).
            // Each window is maximized on start; tiling multiple is best-effort.
            Log("[LINUX-BACKEND] Tile requested for " + ids.Count + " window(s) (maximized layout)");
            foreach (var id in ids)
            {
                if (_windows.TryGetValue(id, out var w)) w.SetMaximized(true);
            }
        }

        public void CascadeWindows() { TileWindows(false); }

        public ICollection<string> GetActiveInstanceIds()
        {
            return _windows.Keys.ToArray();
        }

        public List<int> GetAllBrowserProcessIds() { return new List<int>(); }
        public int GetActiveBrowserProcessId() { return 0; }

        public async Task<string> ExecuteAgentScriptAsync(string instanceId, string script, int timeoutMs)
        {
            if (string.IsNullOrEmpty(instanceId) || !_windows.TryGetValue(instanceId, out var win)) return null;
            return await win.ExecuteScriptAsync(script, timeoutMs).ConfigureAwait(false);
        }

        private void HandleAiRequest(string instanceId, string action)
        {
            Log("[" + instanceId + "] AI_REQUEST " + action);
            var handler = OnAiRequest;
            if (handler != null)
            {
                try { handler.Invoke(instanceId, action); } catch { }
                return;
            }

            if (string.Equals(action, "start_one", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(action, "start_auto", StringComparison.OrdinalIgnoreCase))
            {
                StartAutopilotWhenReady(instanceId);
            }
            else if (string.Equals(action, "stop_one", StringComparison.OrdinalIgnoreCase))
            {
                _pendingLoginWait.TryRemove(instanceId, out _);
                StopAutopilot(instanceId, "user stop");
                PushAiState(instanceId, false, "AI: start", false);
            }
            else if (string.Equals(action, "stop_all", StringComparison.OrdinalIgnoreCase))
            {
                foreach (var id in _windows.Keys.ToArray()) { _pendingLoginWait.TryRemove(id, out _); StopAutopilot(id, "stop_all"); PushAiState(id, false, "AI: start", false); }
            }
            else if (string.Equals(action, "state", StringComparison.OrdinalIgnoreCase))
            {
                bool running = _autopilot.TryGetValue(instanceId, out var p) && p != null && !p.HasExited;
                bool waiting = !running && _pendingLoginWait.ContainsKey(instanceId);
                PushAiState(instanceId, running, running ? "AI: running" : (waiting ? "AI: waiting for login" : "AI: start"), waiting);
            }
        }

        private void StartAutopilotWhenReady(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            if (_autopilot.TryGetValue(instanceId, out var existing) && existing != null && !existing.HasExited)
            {
                Log("[" + instanceId + "] autopilot already running");
                PushAiState(instanceId, true, "AI: running", false);
                return;
            }
            if (!_pendingLoginWait.TryAdd(instanceId, true))
            {
                Log("[" + instanceId + "] already waiting for login/in-world");
                PushAiState(instanceId, false, "AI: waiting for login", true);
                return;
            }

            Task.Run(async () =>
            {
                try
                {
                    for (int i = 0; i < 600; i++) // up to ~10 min
                    {
                        if (!_pendingLoginWait.ContainsKey(instanceId)) return;
                        if (!_windows.ContainsKey(instanceId)) { _pendingLoginWait.TryRemove(instanceId, out _); return; }

                        bool inWorld = await IsInWorldAsync(instanceId).ConfigureAwait(false);
                        if (inWorld)
                        {
                            _pendingLoginWait.TryRemove(instanceId, out _);
                            StartAutopilot(instanceId);
                            PushAiState(instanceId, true, "AI: running", false);
                            return;
                        }

                        PushAiState(instanceId, false, "AI: waiting for login", true);
                        await Task.Delay(2000).ConfigureAwait(false);
                    }
                    Log("[" + instanceId + "] timed out waiting for in-world before autopilot start");
                    _pendingLoginWait.TryRemove(instanceId, out _);
                    PushAiState(instanceId, false, "AI: start", false);
                }
                catch (Exception ex)
                {
                    Log("[" + instanceId + "] wait-for-login failed: " + ex.Message);
                    _pendingLoginWait.TryRemove(instanceId, out _);
                }
            });
        }

        private async Task<bool> IsInWorldAsync(string instanceId)
        {
            try
            {
                string script = "(function(){try{var s=window.__agentSnapshot?window.__agentSnapshot():null;return !!(s && s.in_world);}catch(e){return false;}})()";
                string result = await ExecuteAgentScriptAsync(instanceId, script, 3000).ConfigureAwait(false);
                if (string.IsNullOrEmpty(result)) return false;
                // result may be JSON literal "true"/"false" or a quoted string depending on host bridge
                string t = result.Trim();
                if (string.Equals(t, "true", StringComparison.OrdinalIgnoreCase)) return true;
                if (string.Equals(t, "\"true\"", StringComparison.OrdinalIgnoreCase)) return true;
                // Photino SendWebMessage eval bridge may return JSON-encoded value
                if (t.Contains("true") && !t.Contains("false")) return true;
                return false;
            }
            catch { return false; }
        }

        private void StartAutopilot(string instanceId)
        {
            try
            {
                if (_autopilot.TryGetValue(instanceId, out var existing) && existing != null && !existing.HasExited)
                {
                    Log("[" + instanceId + "] autopilot already running");
                    return;
                }

                string script = Path.Combine(_repoRoot, "dofus-network", "run_autopilot.py");
                if (!File.Exists(script)) { Log("[" + instanceId + "] autopilot script not found: " + script); return; }

                string python = ResolvePython();
                if (string.IsNullOrEmpty(python)) { Log("[" + instanceId + "] python not found"); return; }

                string logDir = PlatformPaths.AppDataRoot;
                Directory.CreateDirectory(logDir);
                string logFile = Path.Combine(logDir, "autopilot." + instanceId + ".jsonl");
                string stopFile = Path.Combine(logDir, "AUTOPILOT_STOP." + instanceId);
                string goalsFile = Path.Combine(logDir, "ai_goals." + instanceId + ".txt");
                try { if (File.Exists(stopFile)) File.Delete(stopFile); } catch { }
                try { File.WriteAllText(goalsFile, "auto"); } catch { }

                var psi = new ProcessStartInfo();
                psi.FileName = python;
                psi.ArgumentList.Add(script);
                psi.ArgumentList.Add("--goals-file");
                psi.ArgumentList.Add(goalsFile);
                psi.ArgumentList.Add("--steps");
                psi.ArgumentList.Add("0");
                psi.ArgumentList.Add("--interval");
                psi.ArgumentList.Add("0");
                psi.ArgumentList.Add("--policy");
                psi.ArgumentList.Add("planner");
                psi.ArgumentList.Add("--instance");
                psi.ArgumentList.Add(instanceId);
                psi.ArgumentList.Add("--log");
                psi.ArgumentList.Add(logFile);
                psi.ArgumentList.Add("--stop-file");
                psi.ArgumentList.Add(stopFile);
                psi.WorkingDirectory = Path.Combine(_repoRoot, "dofus-network");
                psi.UseShellExecute = false;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.CreateNoWindow = true;
                psi.Environment["PYTHONUNBUFFERED"] = "1";
                psi.Environment["PYTHONIOENCODING"] = "utf-8";
                psi.Environment["DOFUS_AGENT_BRIDGE"] = "1";

                var proc = Process.Start(psi);
                if (proc != null)
                {
                    _autopilot[instanceId] = proc;
                    proc.OutputDataReceived += (_, e) => { if (e.Data != null) Log("[autopilot:" + instanceId + "] " + e.Data); };
                    proc.ErrorDataReceived += (_, e) => { if (e.Data != null) Log("[autopilot:" + instanceId + ":err] " + e.Data); };
                    try { proc.BeginOutputReadLine(); } catch { }
                    try { proc.BeginErrorReadLine(); } catch { }
                    proc.EnableRaisingEvents = true;
                    proc.Exited += (_, __) =>
                    {
                        _autopilot.TryRemove(instanceId, out Process dummy);
                        PushAiState(instanceId, false, "AI: start", false);
                        Log("[" + instanceId + "] autopilot exited");
                    };
                    Log("[" + instanceId + "] autopilot started (pid " + proc.Id + ")");
                }
            }
            catch (Exception ex)
            {
                Log("[" + instanceId + "] autopilot start failed: " + ex.Message);
            }
        }

        private void StopAutopilot(string instanceId, string reason)
        {
            try
            {
                string logDir = PlatformPaths.AppDataRoot;
                string stopFile = Path.Combine(logDir, "AUTOPILOT_STOP." + instanceId);
                try { Directory.CreateDirectory(logDir); File.WriteAllText(stopFile, reason ?? "stop"); } catch { }

                if (_autopilot.TryRemove(instanceId, out var proc) && proc != null)
                {
                    try { if (!proc.HasExited) proc.WaitForExit(3000); } catch { }
                    try { if (!proc.HasExited) proc.Kill(); } catch { }
                    try { proc.Dispose(); } catch { }
                }
                Log("[" + instanceId + "] autopilot stopped: " + reason);
            }
            catch (Exception ex)
            {
                Log("[" + instanceId + "] autopilot stop error: " + ex.Message);
            }
        }

        private void PushAiState(string instanceId, bool running, string text, bool waiting)
        {
            if (!_windows.TryGetValue(instanceId, out var win)) return;
            string js = "window.__aiState && window.__aiState("
                + (running ? "true" : "false") + ","
                + JsonQuote(text) + ","
                + (waiting ? "true" : "false") + ")";
            win.SendState(js);
        }

        private static string JsonQuote(string s) => DofusFarm.JsonQuoteUtil.Quote(s, nullAsEmpty: false);

        private string ResolvePython()
        {
            return PythonLocator.Find(_repoRoot) ?? PlatformPaths.PythonCommandName;
        }

        private void SetState(string instanceId, ClientInstanceState state)
        {
            _states[instanceId] = state;
            try { OnStateChanged?.Invoke(instanceId, state); } catch { }
        }

        private void Log(string msg)
        {
            try { _externalLog?.Invoke(msg); } catch { }
            try { OnLog?.Invoke(msg); } catch { }
        }

        public void ExecuteScriptOnInstance(string instanceId, string js)
        {
            if (string.IsNullOrEmpty(instanceId) || string.IsNullOrWhiteSpace(js)) return;
            if (_windows.TryGetValue(instanceId, out var window)) _ = ExecuteHostScript(window, js);
        }

        public void ExecuteScriptOnAllInstances(string js)
        {
            if (string.IsNullOrWhiteSpace(js)) return;
            foreach (var window in _windows.Values.ToArray()) _ = ExecuteHostScript(window, js);
        }

        private async Task ExecuteHostScript(LinuxClientWindow window, string js)
        {
            try
            {
                // ExecuteScriptAsync queues native work without blocking. Start
                // calls in caller order; a Task.Run per script could reorder them.
                string result = await window.ExecuteScriptAsync(js, 5000).ConfigureAwait(false);
                if (result == null) Log("[" + window.InstanceId + "] host script was not acknowledged (window unavailable or timed out)");
                else
                {
                    using (var reply = JsonDocument.Parse(result))
                    {
                        if (reply.RootElement.ValueKind == JsonValueKind.Object)
                        {
                            bool hasError = reply.RootElement.TryGetProperty("__err", out var error);
                            if (!hasError && reply.RootElement.TryGetProperty("ok", out var ok) && ok.ValueKind == JsonValueKind.False)
                                hasError = reply.RootElement.TryGetProperty("error", out error);
                            if (hasError) Log("[" + window.InstanceId + "] host script failed: " + error.ToString());
                        }
                    }
                }
            }
            catch (Exception ex) { Log("[" + window.InstanceId + "] host script failed: " + ex.Message); }
        }

        // Photino windows are not Majorsilence/WinForms forms. Focus callers use
        // the backend activation operation instead of this compatibility API.
#if MAJORSILENCE_FORMS
        public Majorsilence.Forms.Form GetForm(string instanceId) { return null; }
#else
        public System.Windows.Forms.Form GetForm(string instanceId) { return null; }
#endif

        public void Dispose()
        {
            foreach (var id in _windows.Keys.ToArray()) Stop(id);
#if LINUX
            if (!PhotinoUiLoop.Shutdown()) Log("[LINUX-BACKEND] GTK loop did not stop within 5 s");
#endif
        }
    }
}
