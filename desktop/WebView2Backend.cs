using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using DofusFarm.UI;
using DofusFarm.Json;
using Microsoft.Web.WebView2.Core;

namespace DofusFarm.Engine
{
    public sealed class WebView2Backend : BackendBase, IAgentBridgeHost
    {
        private readonly ConcurrentDictionary<string, WebView2ClientForm> _activeForms = new ConcurrentDictionary<string, WebView2ClientForm>(StringComparer.OrdinalIgnoreCase);
        private readonly ConcurrentDictionary<string, string> _latestDiagnostics = new ConcurrentDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        private string _installedVersion = null;
        private volatile bool _disposed;
        // The disguise script is 364 KB and identical for every window; the
        // file mtime invalidates the cache if it is replaced while running.
        private static readonly object _scriptLock = new object();
        private static string _scriptPathCached;
        private static DateTime _scriptStamp;
        private static string _scriptTextCache;

        public override string Name { get { return "Standalone Microsoft Edge WebView2"; } }

        /// <summary>Forwards in-page AI requests (the HUD's Auto button) to the host.</summary>

        public override bool IsSupported(out string failureReason)
        {
            failureReason = null;
            try
            {
                _installedVersion = CoreWebView2Environment.GetAvailableBrowserVersionString();
                if (string.IsNullOrEmpty(_installedVersion))
                {
                    failureReason = "Microsoft Edge WebView2 runtime is not installed on this system.";
                    return false;
                }
                return true;
            }
            catch (Exception ex)
            {
                failureReason = "WebView2 runtime query failed: " + ex.Message;
                return false;
            }
        }

        public override void Initialize()
        {
            string reason;
            if (IsSupported(out reason))
            {
                Log(string.Format("[WEBVIEW2-BACKEND] Detected Edge WebView2 Runtime: {0}", _installedVersion));
            }
            else
            {
                Log(string.Format("[WEBVIEW2-BACKEND] ?? {0}", reason));
            }
        }

        public override void Start(ClientLaunchOptions options)
        {
            if (options == null || string.IsNullOrEmpty(options.InstanceId)) return;
            string id = options.InstanceId;

            // Check if already running
            WebView2ClientForm existing;
            if (_activeForms.TryGetValue(id, out existing) && !existing.IsDisposed)
            {
                SafeUiInvoke(existing, () =>
                {
                    existing.WindowState = FormWindowState.Normal;
                    existing.BringToFront();
                    existing.Activate();
                    existing.Focus();
                });
                return;
            }

            SetState(id, ClientInstanceState.Starting);

            // Account-scoped launches resolve to one deterministic profile,
            // device identity and egress. Fail closed before the form is spawned:
            // a profile owned by another login or a second live client on the
            // same account must not open a window at all.
            if (!string.IsNullOrEmpty(options.AccountLogin))
            {
                string isoFailure;
                AccountCapsule capsule = AccountIsolation.Resolve(
                    options.AccountLogin, id, options.Profile, options.Proxy, out isoFailure);
                if (capsule == null)
                {
                    SetState(id, ClientInstanceState.Faulted);
                    Log(string.Format("[{0}] account isolation refused: {1}", id, isoFailure));
                    return;
                }
                if (!AccountIsolation.Preflight(capsule, out isoFailure))
                {
                    SetState(id, ClientInstanceState.Faulted);
                    Log(string.Format("[{0}] account preflight failed: {1}", id, isoFailure));
                    return;
                }
                options.UserDataDirectory = capsule.ProfileDir;
                options.Profile = capsule.Profile;
                options.DeviceSerial = capsule.DeviceSerial;
                options.DeviceUuid = capsule.DeviceUuid;
            }

            // Calculate user data directory
            if (string.IsNullOrEmpty(options.UserDataDirectory))
            {
                options.UserDataDirectory = Path.Combine(
                    PlatformPaths.AppDataRoot, "webview2_profiles", id);
            }

            // Assign coherent mobile blackbox device profile if not explicitly chosen
            if (options.Profile == null)
            {
                int slotNum = 1;
                Match m = Regex.Match(id, @"(\d+)$");
                if (m.Success) int.TryParse(m.Groups[1].Value, out slotNum);
                options.Profile = DeviceCatalog.GetDefaultProfileForIndex(slotNum);
            }

            // Dynamically resolve live client & server protocol version
            DofusVersionInfo verInfo = DynamicVersionResolver.ResolveVersion(null, false, msg => Log(msg));
            if (string.IsNullOrEmpty(options.AppVersion)) options.AppVersion = verInfo.AppVersion;
            if (string.IsNullOrEmpty(options.BuildVersion)) options.BuildVersion = verInfo.BuildVersion;
            if (string.IsNullOrEmpty(options.VersionCode)) options.VersionCode = verInfo.VersionCode;

            // The bundle reports its own build number and the login server checks that
            // one, not ours: script.js assigns window.buildVersion unconditionally at
            // load, so the URL parameter below is ignored by the page. Prefer the served
            // bundle's value so the two cannot disagree -- and say so when they do, since
            // a stale bundle otherwise surfaces only as "A new version is available!".
            string servedBuild = ClientBundle.ServedBuildVersion();
            if (!string.IsNullOrEmpty(servedBuild))
            {
                if (!string.IsNullOrEmpty(options.BuildVersion) &&
                    !string.Equals(options.BuildVersion, servedBuild, StringComparison.Ordinal))
                {
                    Log(string.Format(
                        "[BUNDLE] served script.js reports build {0}; resolver had {1} (bundle wins)",
                        servedBuild, options.BuildVersion));
                }
                options.BuildVersion = servedBuild;
            }

            // Prepare mobile disguise script to close the blackbox completely
            if (string.IsNullOrEmpty(options.DisguiseScript))
            {
                string scriptDir = AppContext.BaseDirectory;
                string[] scriptCandidates = new[]
                {
                    Path.Combine(scriptDir ?? "", "scripts", "mobile-disguise.js"),
                    Path.Combine(scriptDir ?? "", "mobile-disguise.js"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "scripts", "mobile-disguise.js"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "mobile-disguise.js"),
                    Path.Combine(Directory.GetCurrentDirectory(), "scripts", "mobile-disguise.js")
                };

                string scriptPath = null;
                foreach (string c in scriptCandidates)
                {
                    if (!string.IsNullOrEmpty(c) && File.Exists(c)) { scriptPath = c; break; }
                }

                if (scriptPath != null)
                {
                    try
                    {
                        string raw;
                        lock (_scriptLock)
                        {
                            DateTime stamp = File.GetLastWriteTimeUtc(scriptPath);
                            if (_scriptTextCache == null || _scriptStamp != stamp
                                || !string.Equals(_scriptPathCached, scriptPath, StringComparison.Ordinal))
                            {
                                _scriptTextCache = File.ReadAllText(scriptPath, Encoding.UTF8);
                                _scriptPathCached = scriptPath;
                                _scriptStamp = stamp;
                            }
                            raw = _scriptTextCache;
                        }
                        string serial = options.DeviceSerial ?? ((options.Profile != null ? options.Profile.SerialPrefix : "R58M") + "45F41EFD");
                        string uuid = options.DeviceUuid ?? "ca8ea76b0fe32f85";
                        options.DisguiseScript = FarmEngine.InterpolateDisguise(
                            raw, uuid, serial, options.Profile,
                            options.Profile != null ? options.Profile.UserAgent : "",
                            options.AppVersion, options.VersionCode, options.BuildVersion);

                        // The generated validators travel in the same injected script,
                        // first, so mobile-disguise.js can check an envelope against the
                        // exact schema the Python agent and the Go relay use. Missing
                        // file: the page keeps its structural checks only.
                        try
                        {
                            string contractsPath = Path.Combine(Path.GetDirectoryName(scriptPath),
                                "contracts.generated.js");
                            if (File.Exists(contractsPath))
                            {
                                options.DisguiseScript = File.ReadAllText(contractsPath, Encoding.UTF8)
                                    + "\n" + options.DisguiseScript;
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                }
                else
                {
                    // An empty DisguiseScript means the page loads with no agent at all,
                    // and nothing downstream can tell that apart from an agent that
                    // simply never fired. Say it once, here, where the decision was made.
                    Log("[AGENT] mobile-disguise.js not found; the agent will not load in this client");
                }
            }

            // Seed the page with claim signatures that already ended a session.
            // The list is extracted from recorded trajectories by
            // ai/safety_examples.py. It is data, not a hard-coded quest list: a
            // missing file means the page starts with live memory only.
            if (!string.IsNullOrEmpty(options.DisguiseScript))
            {
                try
                {
                    string[] seedCandidates = new[]
                    {
                        Path.Combine(Directory.GetCurrentDirectory(), "dofus-network", "data", "safety", "kick_signatures.json"),
                        Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "dofus-network", "data", "safety", "kick_signatures.json"),
                        Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "data", "safety", "kick_signatures.json"),
                        Path.Combine(AppContext.BaseDirectory ?? "", "data", "safety", "kick_signatures.json")
                    };
                    foreach (string seedPath in seedCandidates)
                    {
                        if (string.IsNullOrEmpty(seedPath) || !File.Exists(seedPath)) continue;
                        string seedJson = File.ReadAllText(seedPath, Encoding.UTF8).Trim();
                        // A malformed seed would be a syntax error in front of the
                        // whole injected agent, so accept only a flat array of
                        // strings; anything else is ignored and live memory still
                        // works.
                        if (Regex.IsMatch(seedJson, "^\\[\\s*(\"[^\"]*\"\\s*(,\\s*\"[^\"]*\"\\s*)*)?\\]$"))
                        {
                            options.DisguiseScript = "window.__agentKnownKickSignatures=" + seedJson + ";\n" + options.DisguiseScript;
                            Log("[AGENT] seeded known kick signatures from " + seedPath);
                        }
                        break;
                    }
                }
                catch (Exception seedEx)
                {
                    Log("[AGENT] could not seed kick signatures: " + seedEx.Message);
                }
            }

            // Resolve the real desktop entry tree once. The standalone page is the
            // page this host maps and navigates to; index.html belongs to the older
            // client tree and is not a substitute for it here.
            bool explicitEntryUrl = !string.IsNullOrEmpty(options.EntryUrl);
            string entryAsmDir = AppContext.BaseDirectory;
            string[] clientCandidates = new[]
            {
                // Keep this order identical to WebView2ClientForm's virtual-host
                // mapping. Preflighting a different tree would leave the tree the
                // WebView actually serves unchecked.
                Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "desktop", "client", "www", "standalone.html"),
                Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "client", "www", "standalone.html"),
                Path.Combine(Directory.GetCurrentDirectory(), "desktop", "client", "www", "standalone.html")
            };

            string clientRoot = null;
            foreach (string c in clientCandidates)
            {
                if (!string.IsNullOrEmpty(c) && File.Exists(c))
                {
                    clientRoot = Path.GetDirectoryName(c);
                    break;
                }
            }
            bool foundClient = !string.IsNullOrEmpty(clientRoot);

            // Default entry URL points to our standalone Dofus Touch client if present, else test probe
            if (!explicitEntryUrl)
            {
                if (foundClient)
                {
                    options.EntryUrl = string.Format(
                        "https://dofus.local/standalone.html?buildVersion={1}&versionCode={2}&appVersion={0}",
                        Uri.EscapeDataString(options.AppVersion),
                        Uri.EscapeDataString(options.BuildVersion),
                        Uri.EscapeDataString(options.VersionCode));
                }
                else
                {
                    string[] probeCandidates = new[]
                    {
                        Path.Combine(entryAsmDir ?? "", "desktop", "assets", "webview_test.html"),
                        Path.Combine(entryAsmDir ?? "", "assets", "webview_test.html"),
                        Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "desktop", "assets", "webview_test.html"),
                        Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "assets", "webview_test.html"),
                        Path.Combine(Directory.GetCurrentDirectory(), "desktop", "assets", "webview_test.html"),
                        Path.Combine(Directory.GetCurrentDirectory(), "assets", "webview_test.html")
                    };

                    string localProbe = null;
                    foreach (string c in probeCandidates)
                    {
                        if (!string.IsNullOrEmpty(c) && File.Exists(c)) { localProbe = c; break; }
                    }

                    if (localProbe != null) options.EntryUrl = new Uri(localProbe).AbsoluteUri;
                    else options.EntryUrl = "https://www.google.com";
                }
            }

            // A local page must be usable before the WebView is allowed to map and
            // request it. SelfHeal repairs a broken script from the validated
            // backup; if that cannot be done, fail closed instead of serving a
            // known-bad bundle and blaming the game for it.
            bool usesLocalBundle = explicitEntryUrl
                ? options.EntryUrl.IndexOf("dofus.local", StringComparison.OrdinalIgnoreCase) >= 0
                : foundClient;
            if (usesLocalBundle)
            {
                if (!foundClient)
                {
                    SetState(id, ClientInstanceState.Faulted);
                    Log(string.Format("[{0}] [BUNDLE] local client bundle is missing; refusing to launch", id));
                    return;
                }

                bool bundleReady = ClientBundle.SelfHeal(clientRoot, delegate(string message)
                {
                    Log(message);
                });
                if (!bundleReady)
                {
                    SetState(id, ClientInstanceState.Faulted);
                    Log(string.Format(
                        "[{0}] [BUNDLE] local client bundle is unusable and could not be restored; refusing to launch",
                        id));
                    return;
                }
            }

            // Spawn Form on UI thread
            Action launchAction = () =>
            {
                try
                {
                    int planned = options.LayoutSlotCount > 0
                        ? options.LayoutSlotCount
                        : _activeForms.Count + 1;
                    var order = _activeForms.Keys.ToList();
                    if (!order.Contains(id)) order.Add(id);
                    order.Sort(StringComparer.OrdinalIgnoreCase);
                    int slot = options.LayoutSlotIndex >= 0
                        ? Math.Min(options.LayoutSlotIndex, Math.Max(0, planned - 1))
                        : Math.Max(0, order.IndexOf(id));
                    Rectangle[] plannedRects = DofusFarm.Native.Win32.ComputeLayout(
                        Math.Max(1, planned), true);
                    Rectangle target = plannedRects[Math.Min(slot, plannedRects.Length - 1)];
                    lock (_autoTileLock)
                    {
                        _expectedTileCount = Math.Max(_expectedTileCount, planned);
                    }

                    var form = new WebView2ClientForm(options, msg => Log(msg));
                    form.OnDiagnosticReport += (instId, json) =>
                    {
                        _latestDiagnostics[instId] = json;
                        Log(string.Format("[WEBVIEW2-TELEMETRY] [{0}]: Received capability probe report.", instId));
                    };
                    form.OnAiRequest += (instId, action) =>
                    {
                        RaiseAiRequest(instId, action);
                    };
                    form.OnFormClosedByUser += instId =>
                    {
                        lock (_autoTileLock) { _expectedTileCount = 0; }
                        // The form can be closed long after a newer form replaced it in
                        // _activeForms (relaunch); only the currently registered form may clear
                        // the slot and flip the state to Stopped.
                        WebView2ClientForm current;
                        if (_activeForms.TryGetValue(instId, out current) && !ReferenceEquals(current, form)) return;
                        WebView2ClientForm removed;
                        _activeForms.TryRemove(instId, out removed);
                        SetState(instId, ClientInstanceState.Stopped);
                        Log(string.Format("[{0}] WebView2 client closed by user.", instId));
                        ScheduleAutoTile(200);
                    };

                    _activeForms[id] = form;
                    form.StartPosition = FormStartPosition.Manual;
                    form.Bounds = target;
                    form.Show();
                    form.Bounds = target;
                    form.StartAsync().ContinueWith(t =>
                    {
                        if (t.IsFaulted)
                        {
                            SetState(id, ClientInstanceState.Faulted);
                            lock (_autoTileLock) { _expectedTileCount = 0; }
                            Log(string.Format("[{0}] Startup error: {1}", id, t.Exception != null ? t.Exception.GetBaseException().Message : "Unknown"));
                        }
                        else
                        {
                            SetState(id, ClientInstanceState.Running);
                        }
                        ScheduleAutoTile(350);
                    });
                }
                catch (Exception ex)
                {
                    SetState(id, ClientInstanceState.Faulted);
                    Log(string.Format("[WEBVIEW2-BACKEND] Failed to spawn Form for {0}: {1}", id, ex.Message));
                }
            };

            // WebView2 must be created on the STA UI thread. `Application.OpenForms[0]`
            // was the wrong oracle: InvokeRequired is false for a control without a
            // handle, so this could run inline on a pool thread and fail later with
            // RPC_E_CHANGED_MODE. UiThread.Post always targets the message loop.
            if (DofusFarm.UI.UiThread.OnUiThread)
            {
                launchAction();
            }
            else
            {
                DofusFarm.UI.UiThread.Post(launchAction);
                Log(string.Format("[WEBVIEW2-BACKEND] {0} queued on the UI thread (from {1})",
                    id, DofusFarm.UI.UiThread.Apartment()));
            }
        }

        public override void Stop(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            SetState(instanceId, ClientInstanceState.Stopping);

            WebView2ClientForm form;
            if (_activeForms.TryRemove(instanceId, out form))
            {
                SafeUiInvoke(form, () =>
                {
                    // CloseFromHost, not Close: it records that the app asked, so the
                    // close log can be told apart from the player shutting the window.
                    try { form.CloseFromHost("WebView2Backend.Stop"); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                    try { form.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                });
            }

            SetState(instanceId, ClientInstanceState.Stopped);
            lock (_autoTileLock) { _expectedTileCount = 0; }
            ScheduleAutoTile(200);
        }

        public override void Focus(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            WebView2ClientForm form;
            if (_activeForms.TryGetValue(instanceId, out form) && !form.IsDisposed)
            {
                SafeUiInvoke(form, () =>
                {
                    form.WindowState = FormWindowState.Normal;
                    form.BringToFront();
                    form.Activate();
                    form.Focus();
                });
            }
        }

        private System.Threading.Timer _autoTileDebounceTimer;
        private readonly object _autoTileLock = new object();
        private int _expectedTileCount;

        public void ScheduleAutoTile(int delayMs = 350)
        {
            lock (_autoTileLock)
            {
                try
                {
                    if (_autoTileDebounceTimer != null)
                    {
                        _autoTileDebounceTimer.Dispose();
                        _autoTileDebounceTimer = null;
                    }
                    _autoTileDebounceTimer = new System.Threading.Timer(_ =>
                    {
                        int active;
                        lock (_autoTileLock)
                        {
                            active = _activeForms.Count;
                            // A Launch All batch creates its forms one at a time. Tiling
                            // after the first form would resize that page before it boots,
                            // which is what left instance 1 laid out portrait. Wait until
                            // the planned batch exists, then tile once.
                            if (_expectedTileCount > active) return;
                            _expectedTileCount = 0;
                        }
                        if (active > 0 && Application.OpenForms.Count > 0)
                        {
                            var main = Application.OpenForms[0];
                            if (main != null && !main.IsDisposed)
                            {
                                SafeUiInvoke(main, () => TileWindows(true));
                            }
                        }
                    }, null, delayMs, Timeout.Infinite);
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
            }
        }

        public override void TileWindows(bool edgeToEdge)
        {
            var forms = _activeForms.Values
                .Where(f => !f.IsDisposed)
                .OrderBy(f => f.InstanceId, StringComparer.OrdinalIgnoreCase)
                .ToList();
            if (forms.Count == 0) return;

            Rectangle[] rects = DofusFarm.Native.Win32.ComputeLayout(forms.Count, edgeToEdge);
            for (int i = 0; i < forms.Count && i < rects.Length; i++)
            {
                var f = forms[i];
                var r = rects[i];
                SafeUiInvoke(f, () =>
                {
                    f.WindowState = FormWindowState.Normal;
                    f.Bounds = r;
                    f.BringToFront();
                });
            }
        }

        public override void CascadeWindows()
        {
            var forms = _activeForms.Values.Where(f => !f.IsDisposed).ToList();
            if (forms.Count == 0) return;

            for (int i = 0; i < forms.Count; i++)
            {
                var f = forms[i];
                Rectangle b = DofusFarm.Native.Win32.CascadeBounds(i);
                SafeUiInvoke(f, () =>
                {
                    f.WindowState = FormWindowState.Normal;
                    f.SetBounds(b.X, b.Y, b.Width, b.Height);
                    f.BringToFront();
                });
            }
        }

        public override List<int> GetAllBrowserProcessIds()
        {
            var pids = new List<int>();
            foreach (var f in _activeForms.Values)
            {
                if (!f.IsDisposed && f.BrowserProcessId > 0)
                {
                    pids.Add(f.BrowserProcessId);
                }
            }
            return pids;
        }

        /// <summary>
        /// Browser process of the client window the user is actually in, or 0.
        ///
        /// The governor used to infer this from GetForegroundWindow's PID, which
        /// cannot work: every client window is a WinForms Form owned by this host
        /// process, so the foreground PID is DofusFarm.exe and never msedgewebview2.
        /// It then fell back to "the first browser process in the host's tree", so
        /// with more than one slot every client but an arbitrary one was pushed to
        /// BelowNormal regardless of which window the user was using.
        /// </summary>
        public override int GetActiveBrowserProcessId()
        {
            try
            {
                IntPtr hFg = DofusFarm.Native.Win32.GetForegroundWindow();
                if (hFg == IntPtr.Zero) return 0;

                IntPtr root = hFg;
                try { root = DofusFarm.Native.Win32.GetAncestor(hFg, DofusFarm.Native.Win32.GA_ROOT); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }

                foreach (var f in _activeForms.Values)
                {
                    if (f == null || f.IsDisposed || !f.IsHandleCreated) continue;
                    IntPtr h = f.Handle;
                    if (hFg == h || root == h) return f.BrowserProcessId;
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
            return 0;
        }

        public override ICollection<string> GetActiveInstanceIds()
        {
            return _activeForms.Keys;
        }

        public override ClientDiagnostics GetDiagnostics(string instanceId)
        {
            var diag = new ClientDiagnostics
            {
                InstanceId = instanceId,
                Backend = BackendType.WebView2Standalone,
                State = GetState(instanceId)
            };

            WebView2ClientForm form;
            if (_activeForms.TryGetValue(instanceId, out form) && !form.IsDisposed)
            {
                diag.WorkingSetMb = form.GetWorkingSetMb();
                diag.PrivateCommitMb = form.GetPrivateCommitMb();
                string json;
                if (_latestDiagnostics.TryGetValue(instanceId, out json))
                {
                    diag.Details = json;
                }
            }

            return diag;
        }

        public WebView2ClientForm GetForm(string instanceId)
        {
            WebView2ClientForm form;
            _activeForms.TryGetValue(instanceId, out form);
            return form;
        }

        /// <summary>Run a script in every open page. Used to keep the in-game badge
        /// in step with the loop, including when it stops on its own.</summary>
        public void ExecuteScriptOnAllInstances(string script)
        {
            foreach (var kv in _activeForms)
            {
                WebView2ClientForm target = kv.Value;
                if (target == null || target.IsDisposed) continue;
                // Guarded rather than discarded: an exception inside a bare
                // ExecuteScriptAsync task used to surface as an unobserved-task fault
                // at some unrelated point, or not at all.
                UiDispatcher.Instance.Guard("backend.broadcast",
                    delegate { return target.ExecuteScriptAsync(script); });
            }
        }

        public void ExecuteScriptOnInstance(string instanceId, string script)
        {
            if (string.IsNullOrEmpty(script)) return;

            if (string.IsNullOrEmpty(instanceId) || string.Equals(instanceId, "all", StringComparison.OrdinalIgnoreCase))
            {
                foreach (var kvp in _activeForms)
                {
                    WebView2ClientForm f = kvp.Value;
                    if (f != null && !f.IsDisposed)
                        SafeUiInvoke(f, () => { UiDispatcher.Instance.Guard("backend.instance",
                            delegate { return f.ExecuteScriptAsync(script); }); });
                }
                return;
            }

            WebView2ClientForm form;
            if (_activeForms.TryGetValue(instanceId, out form) && form != null && !form.IsDisposed)
            {
                SafeUiInvoke(form, () => { UiDispatcher.Instance.Guard("backend.instance",
                    delegate { return form.ExecuteScriptAsync(script); }); });
            }
        }

        public async Task<string> ExecuteAgentScriptAsync(string instanceId, string script, int timeoutMs)
        {
            WebView2ClientForm form;
            if (_disposed || string.IsNullOrEmpty(instanceId)
                || !_activeForms.TryGetValue(instanceId, out form) || form == null || form.IsDisposed)
                return null;

            TaskCompletionSource<string> tcs = new TaskCompletionSource<string>();
            // 0 = queued, 1 = execution started, 2 = expired before execution.
            // A timeout must cancel work still sitting in the UI queue, or it can
            // act later after the caller has already retried the directive.
            int dispatchState = 0;
            try
            {
                if (!form.IsHandleCreated) return null;
                UiDispatcher.Instance.Post("agentbridge.script", delegate
                {
                    if (Interlocked.CompareExchange(ref dispatchState, 1, 0) != 0)
                    {
                        tcs.TrySetResult(null);
                        return;
                    }
                    // Shutdown can begin after the handler accepted the request but
                    // before this callback reaches the UI thread. Do not execute a
                    // queued game action against a backend that is already closing.
                    if (_disposed || form.IsDisposed || !form.IsHandleCreated)
                    {
                        tcs.TrySetResult(null);
                        return;
                    }
                    try
                    {
                        form.ExecuteScriptAsync(script).ContinueWith(delegate(Task<string> task)
                        {
                            if (task.Status == TaskStatus.RanToCompletion)
                                tcs.TrySetResult(task.Result);
                            else
                            {
                                Exception error = task.Exception != null ? task.Exception.GetBaseException() : null;
                                tcs.TrySetResult("{\"ok\":false,\"error\":"
                                    + JsonText.Quote(error != null ? error.Message : "script failed") + "}");
                            }
                        }, TaskScheduler.Default);
                    }
                    catch (Exception ex)
                    {
                        tcs.TrySetResult("{\"ok\":false,\"error\":"
                            + JsonText.Quote(ex.Message) + "}");
                    }
                });
            }
            catch (Exception ex)
            {
                Log("[AGENT] could not dispatch script to " + instanceId + ": " + ex.Message);
                return null;
            }

            Task finished = await Task.WhenAny(tcs.Task, Task.Delay(timeoutMs)).ConfigureAwait(false);
            if (finished != tcs.Task)
            {
                Interlocked.CompareExchange(ref dispatchState, 2, 0);
                return null;
            }
            return await tcs.Task.ConfigureAwait(false);
        }

        private static void SafeUiInvoke(Control c, Action action)
        {
            if (c == null || c.IsDisposed || !c.IsHandleCreated) return;
            if (!c.InvokeRequired) { action(); return; }
            // Deferred through the shared queue, like every other cross-thread update.
            // Coalescing keys are not used here: window creation and teardown must all
            // run, not only the last one.
            UiDispatcher.Instance.Post(action);
        }

        public override void Dispose()
        {
            _disposed = true;
            lock (_autoTileLock)
            {
                if (_autoTileDebounceTimer != null) { try { _autoTileDebounceTimer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); } _autoTileDebounceTimer = null; }
            }
            foreach (var kvp in _activeForms)
            {
                try
                {
                    SafeUiInvoke(kvp.Value, () =>
                    {
                        try { kvp.Value.CloseFromHost("WebView2Backend.CloseAll"); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                        try { kvp.Value.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
                    });
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] WebView2Backend: " + ex.Message); }
            }
            _activeForms.Clear();
            base.Dispose();
        }
    }
}


