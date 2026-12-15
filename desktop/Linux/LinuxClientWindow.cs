using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using System.Net.WebSockets;
using System.Text;
using Photino.NET;

namespace DofusFarm.Engine
{
    public class LinuxClientWindow : IDisposable
    {
        private static readonly SemaphoreSlim OAuthFlowGate = new SemaphoreSlim(1, 1);
        private readonly ClientLaunchOptions _options;
        private readonly Action<string> _log;
        private readonly object _lifecycleGate = new object();
        private PhotinoWindow _window;
#if !LINUX
        private Thread _thread;
#endif
        private volatile bool _ready;
        private volatile bool _closed;
        private bool _nativeCreated;
        private bool _nativeCloseRequested;
        private int _closedNotified;
        private int _evalSeq;
        private volatile int _oauthDebugPort;
        // The tab that holds the authorize session (set by the OpenOAuthWindow
        // poll / TryPollBrowserUrl when the ankama-guest flow tab is seen).
        // The authorization code is bound to that browser session, so the
        // POST /token fetch must run in exactly this tab (same DevTools wsUrl).
        private volatile string _oauthAuthorizingWsUrl;
        private volatile string _oauthAuthorizingTabId;
        private volatile string _oauthAuthorizingTabUrl;
        private readonly ConcurrentDictionary<int, TaskCompletionSource<string>> _pendingEvals = new ConcurrentDictionary<int, TaskCompletionSource<string>>();

        public string InstanceId { get { return _options.InstanceId; } }
        public bool IsReady { get { return _ready && !_closed; } }
        public event Action<string, string> OnAiRequest; // (instanceId, action)
        public event Action<string> OnReady;
        public event Action<string> OnFocused;
        public event Action<string> OnClosed;
        public event Action<string, string> OnLog; // (instanceId, msg)

        public LinuxClientWindow(ClientLaunchOptions options, Action<string> log)
        {
            _options = options;
            _log = log;
        }

        public void Start()
        {
#if LINUX
            // Bundle repair and CDN checks can take seconds. Keep launch callers
            // (including MainForm's UI thread) responsive, then create the native
            // Photino window on its owning GTK thread.
            Task.Run(delegate
            {
                try { ClientBundle.EnsureUpToDate(_options.ProxyPort, _log); }
                catch (Exception ex) { Log("[UPDATER] EnsureUpToDate error: " + ex.Message); }
                PhotinoUiLoop.Post(ThreadMain, FailWindow);
            });
#else
            try { ClientBundle.EnsureUpToDate(_options.ProxyPort, _log); }
            catch (Exception ex) { Log("[UPDATER] EnsureUpToDate error: " + ex.Message); }
            _thread = new Thread(ThreadMain);
            _thread.IsBackground = true;
            _thread.Name = "Photino-" + (_options.InstanceId ?? "client");
            _thread.Start();
#endif
        }

        private void ThreadMain()
        {
            try
            {
                if (_closed) return;
                string title = string.IsNullOrEmpty(_options.DisplayName) ? (_options.InstanceId ?? "Dofus") : _options.DisplayName;
                _window = new PhotinoWindow()
                    .SetTitle(title)
                    .SetUseOsDefaultSize(false)
                    .SetSize(1280, 720)
                    .SetResizable(true)
                    .SetLogVerbosity(0);

                try { _window.SetDevToolsEnabled(true); } catch { }
                try { _window.Center(); } catch { }

                _window.RegisterWebMessageReceivedHandler(OnWebMessage);

                _window.RegisterWindowCreatedHandler((sender, args) =>
                {
                    _nativeCreated = true;
                    lock (_lifecycleGate)
                    {
                        if (_closed) { CloseNativeWindow(); return; }
                        _ready = true;
                        // Serialize readiness with close notifications so a close
                        // racing creation cannot leave the backend at Running.
                        try { OnReady?.Invoke(_options.InstanceId); }
                        catch (Exception ex) { Log("Ready handler error: " + ex.Message); }
                    }
                });
                _window.RegisterFocusInHandler((sender, args) =>
                {
                    try { OnFocused?.Invoke(_options.InstanceId); }
                    catch (Exception ex) { Log("Focus handler error: " + ex.Message); }
                });

                _window.RegisterWindowClosingHandler((sender, args) =>
                {
                    _nativeCloseRequested = true;
                    MarkClosed();
                    return false;
                });

                string url = BuildEntryUrl();
                Log("Loading " + url);
                _window.Load(url);

                // Maximize after load for proper canvas sizing on Linux.
                try { _window.SetMaximized(true); } catch { }

                _ready = true;

                // accounts.txt is the guest pool. The Windows host consumes it in
                // WebView2ClientForm (pref `all#guestAccount` + playWithGuest), but
                // the Linux window never did, so the profile had no stored guest and
                // __dfRegisterGuest fell through to _createGuest -> the broken
                // /ankama-guest/authorize popup. Seed the same pref and play it: the
                // client then authenticates login/password over HAAPI
                // (POST /Ankama/v5/Api/CreateApiKey) and never touches the browser flow.
                StartGuestSeedAndLogin();

#if LINUX
                _window.CreateWindow();
#else
                _window.WaitForClose();
                MarkClosed();
#endif
            }
            catch (Exception ex)
            {
                FailWindow(ex);
            }
        }

        private void FailWindow(Exception error)
        {
            Log("Photino window error: " + error);
            MarkClosed();
        }

        private void MarkClosed()
        {
            lock (_lifecycleGate)
            {
                _closed = true;
                _ready = false;
                foreach (var item in _pendingEvals) item.Value.TrySetResult(null);
                _pendingEvals.Clear();
                NotifyClosed();
            }
        }

        /// <summary>Fire OnClosed at most once, from whichever path closed the window.</summary>
        private void NotifyClosed()
        {
            if (Interlocked.Exchange(ref _closedNotified, 1) != 0) return;
            try { OnClosed?.Invoke(_options.InstanceId); } catch { }
        }

        private string BuildEntryUrl()
        {
            string baseUrl = _options.EntryUrl;
            if (string.IsNullOrEmpty(baseUrl))
            {
                // Default: local web server
                int webPort = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_WEB_PORT"), out var _wp) ? _wp : 8765;
                baseUrl = "http://127.0.0.1:" + webPort + "/standalone.html";
            }
            // Parse the query so fragments/duplicate keys cannot change the host
            // configuration. Relay port 0 is explicit: the server must not fall
            // back to some other instance's environment/default relay.
            var uri = new UriBuilder(baseUrl);
            var query = System.Web.HttpUtility.ParseQueryString(uri.Query);
            query["agent"] = "1";
            query["hostshim"] = "1";
            if (!string.IsNullOrEmpty(_options.InstanceId)) query["instance"] = _options.InstanceId;
            int relayPort = _options.ProxyPort >= 1 && _options.ProxyPort <= 65535 ? _options.ProxyPort : 0;
            query["relayPort"] = relayPort.ToString(CultureInfo.InvariantCulture);
            // Version authority: no compiled-in/fake literals here (the old
            // appVersion=4.0.0 fallback and the shipped 1.75.0 build both drew
            // INCOMPATIBLE_APP_VERSION). appVersion comes from the resolver
            // cache refreshed at startup (DynamicVersionResolver tiers: fresh
            // cache, then the live store query; the cache's buildVersion is in
            // turn re-synced from the live-manifest adoption by
            // ClientBundle.EnsureUpToDate, which Start() already ran before
            // ThreadMain). buildVersion comes from the served script.js bytes
            // themselves (ClientBundle.ServedBuildVersion) — the same bytes
            // that assign window.buildVersion at page load, so host and page
            // cannot disagree. standalone.html feeds both params into
            // window.appInfo, the values the login handshake advertises.
            // When a source resolves nothing, the param is omitted (the page
            // then falls back to null) rather than sending a fabricated one;
            // ResolveAuthIdentity logs the warning.
            DofusVersionInfo identity = null;
            try { identity = DynamicVersionResolver.ResolveAuthIdentity(null, Log); }
            catch (Exception ex) { Log("version resolve error: " + ex.Message); }
            if (string.IsNullOrEmpty(query["appVersion"]) && identity != null
                && !string.IsNullOrEmpty(identity.AppVersion))
                query["appVersion"] = identity.AppVersion;
            if (string.IsNullOrEmpty(query["buildVersion"]))
            {
                string servedBuild = ClientBundle.ServedBuildVersion();
                if (string.IsNullOrEmpty(servedBuild) && identity != null) servedBuild = identity.BuildVersion;
                if (!string.IsNullOrEmpty(servedBuild)) query["buildVersion"] = servedBuild;
            }
            if (string.IsNullOrEmpty(query["versionCode"]) && identity != null
                && !string.IsNullOrEmpty(identity.VersionCode))
                query["versionCode"] = identity.VersionCode;
            uri.Query = query.ToString();
            return uri.Uri.AbsoluteUri;
        }

        private void OnWebMessage(object sender, string message)
        {
            if (string.IsNullOrEmpty(message)) return;
            try
            {
                // Host eval result bridge
                if (message.Contains("\"__hostEvalResult\""))
                {
                    int id = ExtractInt(message, "__hostEvalResult");
                    if (id != 0 && _pendingEvals.TryRemove(id, out var tcs))
                    {
                        string result = ExtractJsonStringValue(message, "result");
                        if (result == null)
                        {
                            result = ExtractRawValue(message, "result");
                        }
                        if (result == null) result = "null";
                        tcs.TrySetResult(result);
                        return;
                    }
                }

                if (message.Contains("\"type\":\"AI_REQUEST\"") || message.Contains("\"type\": \"AI_REQUEST\""))
                {
                    string action = ExtractJsonStringValue(message, "action");
                    if (!string.IsNullOrEmpty(action))
                    {
                        Log("AI_REQUEST: " + action);
                        try { OnAiRequest?.Invoke(_options.InstanceId, action); } catch (Exception ex) { Log("AI handler error: " + ex.Message); }
                    }
                    return;
                }

                if (message.Contains("\"type\":\"open_oauth\"") || message.Contains("\"type\": \"open_oauth\""))
                {
                    string oauthUrl = ExtractJsonStringValue(message, "url");
                    if (!string.IsNullOrEmpty(oauthUrl))
                    {
                        oauthUrl = oauthUrl.Replace("\\/", "/");
                        Log("open_oauth: " + PlatformPaths.UrlForLog(oauthUrl));
                        OpenOAuthWindow(oauthUrl);
                    }
                    return;
                }

                // The guest token exchange asks the host to perform POST /token:
                // the in-page fetch cannot carry the popup's SameSite=Lax
                // aws-waf-token cookie. OAuthLoginForm.cs does the same, reading
                // CODE_VERIFIER from the game page (script.js stores it in
                // localStorage next to WEBAUTH_TYPE).
                if (message.Contains("\"type\":\"webauth_exchange\"") || message.Contains("\"type\": \"webauth_exchange\""))
                {
                    string code = ExtractJsonStringValue(message, "code");
                    if (!string.IsNullOrEmpty(code))
                    {
                        StartGuestExchange(code);
                    }
                    return;
                }

            }
            catch (Exception ex)
            {
                Log("WebMessage error: " + ex.Message);
            }
        }

        /// <summary>
        /// Seed the pool's visitor identity into the page exactly where the bundle
        /// reads it (`dofus.1` -> `all#guestAccount`) and press the client's own
        /// playWithGuest(). playWithGuest() calls _login({account,password}) ->
        /// startLoginProcess -> Haapi.login(), which creates the HAAPI key with
        /// POST /Ankama/v5/Api/CreateApiKey and joins the game. No web auth, no
        /// /authorize, no code/verifier handshake.
        /// </summary>
        private void StartGuestSeedAndLogin()
        {
            string login = _options != null ? _options.AccountLogin : null;
            string password = _options != null ? _options.AccountPassword : null;
            if (string.IsNullOrEmpty(login) || string.IsNullOrEmpty(password)) return;

            Task.Run(async () =>
            {
                string loginJs = JsonQuote(login);
                string passJs = JsonQuote(password);

                // Keep an identity this profile already registered; otherwise take
                // the pool entry. Account isolation depends on the profile keeping
                // its own guest across reloads.
                string seedScript =
                    "(function(){try{" +
                    " var raw=localStorage.getItem('dofus.1');var p={};" +
                    " if(raw){try{p=JSON.parse(raw)||{};}catch(e){p={};}}" +
                    " var ex=p['all#guestAccount'];" +
                    " if(ex&&ex.login&&ex.password) return 'exists';" +
                    " p['all#guestAccount']={login:" + loginJs + ",password:" + passJs + "};" +
                    " localStorage.setItem('dofus.1',JSON.stringify(p));" +
                    " return 'seeded';" +
                    "}catch(e){return 'err:'+e;}})()";

                bool seeded = false;
                for (int i = 0; i < 120 && !_closed; i++)
                {
                    string r = UnquoteJs(await ExecuteScriptAsync(seedScript, 2500));
                    if (!string.IsNullOrEmpty(r))
                    {
                        if (r == "seeded" || r == "exists")
                        {
                            Log("guest seed: " + r);
                            seeded = true;
                            break;
                        }
                    }
                    await Task.Delay(500);
                }
                if (!seeded)
                {
                    Log("guest seed: page never accepted the visitor identity");
                    return;
                }

                // The bundle re-writes dofus.1 (changelog prefs) right after the
                // seed, and the pref manager caches guestAccount=null, so a later
                // playWithGuest() still throws. Call the same entry point it does,
                // _login({account,password}), with the pool credentials. Also
                // re-write the pref so the client's own UI agrees on the identity.
                string playScript =
                    "(function(){try{" +
                    " var gui=window.gui;var ls=gui&&gui.loginScreen;" +
                    " if(!ls) return 'no-login-screen';" +
                    " if(typeof ls.isVisible==='function'&&!ls.isVisible()) return 'hidden';" +
                    " var splash=gui&&gui.splashScreen;" +
                    " if(splash&&typeof splash.isVisible==='function'&&splash.isVisible()) return 'splash';" +
                    " var pd=gui&&gui.playerData;" +
                    " var chId=(pd&&pd.characterBaseInformations&&pd.characterBaseInformations.id)||(pd&&pd.id);" +
                    " if(chId!=null&&chId!==0) return 'in-world';" +
                    " if(sessionStorage.getItem('dfSeedPlayed')==='1') return 'already';" +
                    " try{var raw=localStorage.getItem('dofus.1');var p={};" +
                    "   if(raw){try{p=JSON.parse(raw)||{};}catch(e){p={};}}" +
                    "   p['all#guestAccount']={login:" + loginJs + ",password:" + passJs + "};" +
                    "   localStorage.setItem('dofus.1',JSON.stringify(p));}catch(e){}" +
                    " var res;" +
                    " if(typeof ls._login==='function'){res=ls._login({account:" + loginJs + ",password:" + passJs + "});}" +
                    " else if(typeof ls.playWithGuest==='function'){res=ls.playWithGuest();}" +
                    " else return 'no-login-method';" +
                    " sessionStorage.setItem('dfSeedPlayed','1');" +
                    " return 'played';" +
                    "}catch(e){return 'err:'+e;}})()";

                for (int i = 0; i < 240 && !_closed; i++)
                {
                    string r = UnquoteJs(await ExecuteScriptAsync(playScript, 2500));
                    if (!string.IsNullOrEmpty(r))
                    {
                        if (r == "played")
                        {
                            Log("guest login: " + r);
                            WatchGuestLogin();
                            return;
                        }
                        if (r == "already" || r == "in-world")
                        {
                            Log("guest login: " + r);
                            return;
                        }
                        if (r.StartsWith("err:", StringComparison.Ordinal))
                        {
                            Log("guest login failed in page");
                        }
                    }
                    await Task.Delay(500);
                }
                Log("guest login: login screen never became ready");
            });
        }

        /// <summary>Report whether the press actually reached the world.</summary>
        private void WatchGuestLogin()
        {
            Task.Run(async () =>
            {
                string script =
                    "(function(){try{" +
                    " var pd=window.gui&&window.gui.playerData;" +
                    " if(!pd) return 'no-data';" +
                    " var id=(pd.characterBaseInformations&&pd.characterBaseInformations.id)||pd.id;" +
                    " if(id!=null&&id!==0) return 'in-world';" +
                    " return 'waiting';" +
                    "}catch(e){return 'err:'+e;}})()";
                for (int i = 0; i < 180 && !_closed; i++)
                {
                    string r = UnquoteJs(await ExecuteScriptAsync(script, 2500));
                    if (r == "in-world")
                    {
                        Log("guest login: reached the world");
                        return;
                    }
                    await Task.Delay(1000);
                }
                Log("guest login: never reached the world");
            });
        }

        /// <summary>
        /// Open the Ankama guest-login page in a real browser, mirroring
        /// desktop/OAuthLoginForm.cs: a persistent per-instance profile (a fresh
        /// profile is a brand-new device to the WAF), the engine's own consistent
        /// UA (the guest popup deliberately does NOT force a mobile UA -- a mobile
        /// identity on a desktop engine is exactly what the bot challenge looks
        /// for; OAuthLoginForm.cs forces the clean desktop UA for guest URLs), and
        /// the instance proxy when one is wired. The code is captured three ways so
        /// the "Continue" step stops doing nothing:
        ///   1. the OS dofustouch:// handler writes the per-user app-data callback file
        ///      (LinuxProgram.cs --oauth-callback);
        ///   2. a curl-style handler deposits it at the local /__oauth_poll;
        ///   3. the page reaches login-authorized?...code= and the DevTools tab
        ///      URL carries the code -- the Linux equivalent of the Windows
        ///      "CONTINUE produced no deep link; dispatching directly" fallback.
        /// The URL is then handed to the client's own __onDeepLinkCallback, so the
        /// game performs the PKCE exchange exactly as it does on Android.
        /// </summary>
        private void OpenOAuthWindow(string oauthUrl)
        {
            var t = new Thread(() =>
            {
                // The protocol handler and /__oauth_poll both deliver to one
                // per-user callback slot. Serialize flows so one instance cannot
                // consume another instance's authorization code.
                OAuthFlowGate.Wait();
                try
                {
                    // Fresh flow, fresh browser: forget the previous flow's tab.
                    _oauthAuthorizingWsUrl = null;
                    _oauthAuthorizingTabId = null;
                    _oauthAuthorizingTabUrl = null;
                    _oauthDebugPort = 0;
                    string callbackDir = System.IO.Path.Combine(PlatformPaths.AppDataRoot, "oauth");
                    string cbFile = System.IO.Path.Combine(callbackDir, "callback.txt");
                    try { System.IO.Directory.CreateDirectory(callbackDir); } catch { }
                    try { if (System.IO.File.Exists(cbFile)) System.IO.File.Delete(cbFile); } catch { }

                    System.Diagnostics.Process chromeProc = null;
                    int debugPort = 0;

                    try
                    {
                        string chrome = ResolveOAuthBrowser();
                        if (chrome != null)
                        {
                            string profileDir = OAuthProfileDir();
                            try { System.IO.Directory.CreateDirectory(profileDir); } catch { }
                            debugPort = FindFreePort();
                            _oauthDebugPort = debugPort;

                            var psi = new System.Diagnostics.ProcessStartInfo
                            {
                                FileName = chrome,
                                UseShellExecute = false
                            };
                            psi.ArgumentList.Add("--user-data-dir=" + profileDir);
                            psi.ArgumentList.Add("--remote-debugging-port=" + debugPort);
                            psi.ArgumentList.Add("--no-first-run");
                            psi.ArgumentList.Add("--no-default-browser-check");
                            psi.ArgumentList.Add("--window-size=520,760");
                            // No proxy for the OAuth browser, deliberately. The
                            // guest grant sits behind an AWS WAF challenge whose
                            // script (*.token.awswaf.com) the instance relay
                            // cannot fetch (measured 2026-12-07: curl via
                            // 127.0.0.1:8880 fails, direct returns 200), so a
                            // proxied chromium stalls on the blank challenge
                            // page forever and the 3-minute code poll expires.
                            // Direct, the same profile passes the challenge
                            // (cookie-based) and reaches login-authorized.
                            // The game traffic still uses the instance proxy;
                            // only this browser step goes direct.
                            psi.ArgumentList.Add("--app=" + oauthUrl);
                            chromeProc = System.Diagnostics.Process.Start(psi);
                        }
                        else
                        {
                            var psi = new System.Diagnostics.ProcessStartInfo
                            {
                                FileName = "xdg-open",
                                UseShellExecute = false
                            };
                            psi.ArgumentList.Add(oauthUrl);
                            System.Diagnostics.Process.Start(psi);
                        }
                    }
                    catch (Exception ex)
                    {
                        Log("OpenOAuthWindow launch error: " + ex.Message);
                    }

                    try
                    {
                        for (int i = 0; i < 360; i++) // up to 3 minutes for a human to pass the check
                        {
                            Thread.Sleep(500);

                            // Pin the authorize-flow tab (same wsUrl that will
                            // carry the code) while it is still on the
                            // ankama-guest URL, before redirects move it to
                            // login-authorized / dofustouch://.
                            if (debugPort > 0) CaptureAuthorizingTab(debugPort, oauthUrl);

                            string url = null;

                            // 1) OS protocol handler -> file
                            try
                            {
                                if (System.IO.File.Exists(cbFile))
                                {
                                    url = System.IO.File.ReadAllText(cbFile).Trim();
                                    try { System.IO.File.Delete(cbFile); } catch { }
                                }
                            }
                            catch { }

                            // 2) local web-server pending callback (curl handler)
                            if (string.IsNullOrEmpty(url)) url = TryPollOAuthServer();

                            // 3) DevTools tab URL (login-authorized?...code=)
                            if (string.IsNullOrEmpty(url) && debugPort > 0) url = TryPollBrowserUrl(debugPort);

                            if (!string.IsNullOrEmpty(url) && url.IndexOf("code=", StringComparison.Ordinal) >= 0)
                            {
                                // Exchange inside the authorizing chromium first:
                                // the code is bound to that browser session, so
                                // the game's own fetch (and a bare host POST)
                                // answer AnkamaAuthorizationNotFound. Only fall
                                // back to the deep-link dispatch when the
                                // in-browser exchange is unavailable or fails.
                                string codeOnly = ExtractCodeParam(url);
                                bool exchanged = false;
                                if (!string.IsNullOrEmpty(codeOnly) && debugPort > 0)
                                    exchanged = TryExchangeViaOAuthBrowser(codeOnly, debugPort);
                                if (!exchanged) DispatchOAuthCallback(url);
                                break;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        Log("OpenOAuthWindow error: " + ex.Message);
                    }
                    finally
                    {
                        // The dedicated browser has served its purpose.
                        try { if (chromeProc != null && !chromeProc.HasExited) chromeProc.Kill(); } catch { }
                    }
                }
                finally { OAuthFlowGate.Release(); }
            });
            t.IsBackground = true;
            t.Start();
        }

        private static string ResolveOAuthBrowser()
        {
            string[] candidates =
            {
                "/usr/bin/chromium", "/usr/bin/chromium-browser",
                "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/snap/bin/chromium"
            };
            foreach (string c in candidates) { try { if (System.IO.File.Exists(c)) return c; } catch { } }
            return null;
        }

        private string OAuthProfileDir()
        {
            try
            {
                string root = System.IO.Path.Combine(
                    PlatformPaths.AppDataRoot, "oauth", _options.InstanceId ?? "default");
                if (!string.IsNullOrEmpty(root)) return root;
            }
            catch { }
            return System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dofus-oauth-" + (_options.InstanceId ?? "default"));
        }

        private static int FindFreePort()
        {
            try
            {
                var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
                listener.Start();
                int port = ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
                listener.Stop();
                return port;
            }
            catch { return 9333; }
        }

        /// <summary>Ask the local web server whether a protocol handler deposited a code.</summary>
        private string TryPollOAuthServer()
        {
            try
            {
                int webPort = 8765;
                int.TryParse(Environment.GetEnvironmentVariable("DOFUS_WEB_PORT") ?? "", out webPort);
                if (webPort <= 0) webPort = 8765;
                using (var wc = new System.Net.WebClient())
                {
                    wc.Proxy = null;
                    wc.Headers["Cache-Control"] = "no-cache";
                    string json = wc.DownloadString("http://127.0.0.1:" + webPort + "/__oauth_poll");
                    if (string.IsNullOrEmpty(json)) return null;
                    using (var doc = System.Text.Json.JsonDocument.Parse(json))
                    {
                        if (doc.RootElement.TryGetProperty("url", out var u) &&
                            u.ValueKind == System.Text.Json.JsonValueKind.String)
                        {
                            return u.GetString();
                        }
                    }
                }
            }
            catch { }
            return null;
        }

        private sealed class DevToolsTab
        {
            public string Id;
            public string Url;
            public string WsUrl;
        }

        private static List<DevToolsTab> ListDevToolsTabs(int port)
        {
            var tabs = new List<DevToolsTab>();
            try
            {
                using (var wc = new System.Net.WebClient())
                {
                    wc.Proxy = null;
                    string json = wc.DownloadString("http://127.0.0.1:" + port + "/json/list");
                    if (string.IsNullOrEmpty(json)) return tabs;
                    using (var doc = System.Text.Json.JsonDocument.Parse(json))
                    {
                        if (doc.RootElement.ValueKind != System.Text.Json.JsonValueKind.Array) return tabs;
                        foreach (var tab in doc.RootElement.EnumerateArray())
                        {
                            string id = tab.TryGetProperty("id", out var ip) &&
                                ip.ValueKind == System.Text.Json.JsonValueKind.String ? ip.GetString() : null;
                            string url = tab.TryGetProperty("url", out var up) &&
                                up.ValueKind == System.Text.Json.JsonValueKind.String ? up.GetString() ?? "" : "";
                            string ws = tab.TryGetProperty("webSocketDebuggerUrl", out var wp) &&
                                wp.ValueKind == System.Text.Json.JsonValueKind.String ? wp.GetString() : null;
                            if (!string.IsNullOrEmpty(ws)) tabs.Add(new DevToolsTab { Id = id, Url = url, WsUrl = ws });
                        }
                    }
                }
            }
            catch { }
            return tabs;
        }

        private void NoteAuthorizingTab(DevToolsTab tab)
        {
            if (tab == null || string.IsNullOrEmpty(tab.WsUrl)) return;
            _oauthAuthorizingWsUrl = tab.WsUrl;
            _oauthAuthorizingTabId = tab.Id;
            _oauthAuthorizingTabUrl = tab.Url;
        }

        private static bool IsCodeTabUrl(string url)
        {
            return !string.IsNullOrEmpty(url)
                && url.IndexOf("code=", StringComparison.Ordinal) >= 0
                && (url.IndexOf("login-authorized", StringComparison.OrdinalIgnoreCase) >= 0
                    || url.StartsWith("dofustouch://authorized", StringComparison.OrdinalIgnoreCase));
        }

        /// <summary>
        /// Pin the tab carrying this authorize flow: the recorded tab while it
        /// still exists (its URL moves through the flow), else the tab now
        /// carrying the code, else the tab on the original oauthUrl (or its
        /// ankama-guest/auth-login predecessor), else any auth.ankama.com tab
        /// in this dedicated browser. Never records an unrelated tab.
        /// </summary>
        private void CaptureAuthorizingTab(int port, string oauthUrl)
        {
            var tabs = ListDevToolsTabs(port);
            if (tabs.Count == 0) return;
            string prefix = null;
            if (!string.IsNullOrEmpty(oauthUrl))
            {
                int q = oauthUrl.IndexOf('?');
                prefix = q >= 0 ? oauthUrl.Substring(0, q) : oauthUrl;
            }
            DevToolsTab chosen = null;
            foreach (var tab in tabs)
            {
                if (!string.IsNullOrEmpty(_oauthAuthorizingTabId) && _oauthAuthorizingTabId == tab.Id) { chosen = tab; break; }
            }
            if (chosen == null)
            {
                foreach (var tab in tabs)
                {
                    if (!string.IsNullOrEmpty(_oauthAuthorizingWsUrl) && _oauthAuthorizingWsUrl == tab.WsUrl) { chosen = tab; break; }
                }
            }
            if (chosen == null)
                foreach (var tab in tabs) if (IsCodeTabUrl(tab.Url)) { chosen = tab; break; }
            if (chosen == null && !string.IsNullOrEmpty(prefix))
                foreach (var tab in tabs)
                    if (!string.IsNullOrEmpty(tab.Url) && tab.Url.StartsWith(prefix, StringComparison.Ordinal)) { chosen = tab; break; }
            if (chosen == null)
                foreach (var tab in tabs)
                    if (tab.Url != null && (tab.Url.IndexOf("ankama-guest", StringComparison.OrdinalIgnoreCase) >= 0
                        || tab.Url.IndexOf("auth.ankama.com/login", StringComparison.OrdinalIgnoreCase) >= 0
                        || tab.Url.IndexOf("login-authorized", StringComparison.OrdinalIgnoreCase) >= 0)) { chosen = tab; break; }
            if (chosen == null)
                foreach (var tab in tabs)
                    if (tab.Url != null && tab.Url.IndexOf("auth.ankama.com", StringComparison.OrdinalIgnoreCase) >= 0) { chosen = tab; break; }
            if (chosen != null) NoteAuthorizingTab(chosen);
        }

        /// <summary>Read the DevTools tab list and return a login-authorized URL carrying a code.</summary>
        private string TryPollBrowserUrl(int port)
        {
            foreach (var tab in ListDevToolsTabs(port))
            {
                if (IsCodeTabUrl(tab.Url))
                {
                    // This tab issued the code; it is the authorizing tab.
                    NoteAuthorizingTab(tab);
                    return tab.Url;
                }
            }
            return null;
        }

        private static string ExtractCodeParam(string url)
        {
            int ci = url.IndexOf("code=", StringComparison.Ordinal);
            if (ci < 0) return null;
            string code = url.Substring(ci + 5);
            int amp = code.IndexOf('&');
            if (amp >= 0) code = code.Substring(0, amp);
            return code;
        }

        /// <summary>
        /// Exchange the authorization code from inside the OAuth chromium itself.
        /// Measured 2026-12-07: the code is bound to the browser session that
        /// authorized it -- the game's in-page fetch and a bare host POST both
        /// answer AnkamaAuthorizationNotFound, seconds after issuance, with the
        /// correct verifier. A fetch with credentials:'include' from an
        /// auth.ankama.com page in that same chromium carries the authorizing
        /// session, so the exchange succeeds there; the raw token JSON is then
        /// handed to the game page through the existing webauth_tokens channel.
        /// </summary>
        private bool TryExchangeViaOAuthBrowser(string code, int port)
        {
            try
            {
                string verifier = UnquoteJs(ExecuteScriptAsync(
                    "(function(){try{return localStorage.getItem('CODE_VERIFIER')||'';}catch(e){return '';}})()",
                    3000).GetAwaiter().GetResult());
                if (string.IsNullOrEmpty(verifier))
                {
                    Log("oauth chromium exchange: no verifier read from game page");
                    return false;
                }
                if (ExchangeViaChromium(code, verifier, port, out string raw))
                {
                    SendGuestExchangeResult(code, true, raw);
                    Log("oauth chromium exchange: tokens received");
                    return true;
                }
                Log("oauth chromium exchange: failed");
                return false;
            }
            catch (Exception ex)
            {
                Log("oauth chromium exchange error: " + ex.Message);
                return false;
            }
        }

        private bool ExchangeViaChromium(string code, string verifier, int port, out string raw)
        {
            raw = null;
            ClientWebSocket ws = null;
            try
            {
                // Select the tab that holds the authorize session, by wsUrl:
                // (1) the tab recorded when the ankama-guest flow was seen
                // (CaptureAuthorizingTab / TryPollBrowserUrl), verified still
                // present in this dedicated browser; (2) the tab now carrying
                // the code (login-authorized / dofustouch://authorized?code=);
                // (3) a tab still on the authorize flow (ankama-guest /
                // auth.ankama.com/login / login-authorized); (4) any other
                // auth.ankama.com tab in this per-flow browser. The pre-fix
                // code fell back to ANY tab and, on a miss, opened a NEW
                // auth.ankama.com tab — a different session from the one that
                // issued the (session-bound) code, hence
                // AnkamaAuthorizationNotFound even inside the chromium
                // exchange. On a miss we now give up (callers fall back) and
                // NEVER open a new tab; a surviving authorizing tab whose URL
                // has moved off auth.ankama.com is navigated/reused below.
                string wsUrl = null;
                string tabUrl = null;
                for (int attempt = 0; attempt < 3 && string.IsNullOrEmpty(wsUrl); attempt++)
                {
                    var tabs = ListDevToolsTabs(port);
                    DevToolsTab chosen = null;
                    foreach (var tab in tabs)
                    {
                        if (!string.IsNullOrEmpty(_oauthAuthorizingTabId) && _oauthAuthorizingTabId == tab.Id) { chosen = tab; break; }
                    }
                    if (chosen == null)
                    {
                        foreach (var tab in tabs)
                        {
                            if (!string.IsNullOrEmpty(_oauthAuthorizingWsUrl) && _oauthAuthorizingWsUrl == tab.WsUrl) { chosen = tab; break; }
                        }
                    }
                    if (chosen == null)
                        foreach (var tab in tabs) if (IsCodeTabUrl(tab.Url)) { chosen = tab; break; }
                    if (chosen == null)
                        foreach (var tab in tabs)
                            if (tab.Url != null && (tab.Url.IndexOf("ankama-guest", StringComparison.OrdinalIgnoreCase) >= 0
                                || tab.Url.IndexOf("auth.ankama.com/login", StringComparison.OrdinalIgnoreCase) >= 0
                                || tab.Url.IndexOf("login-authorized", StringComparison.OrdinalIgnoreCase) >= 0)) { chosen = tab; break; }
                    if (chosen == null)
                        foreach (var tab in tabs)
                            if (tab.Url != null && tab.Url.IndexOf("auth.ankama.com", StringComparison.OrdinalIgnoreCase) >= 0) { chosen = tab; break; }
                    if (chosen != null)
                    {
                        wsUrl = chosen.WsUrl;
                        tabUrl = chosen.Url;
                        NoteAuthorizingTab(chosen);
                    }
                    if (string.IsNullOrEmpty(wsUrl) && attempt < 2) Thread.Sleep(500);
                }
                if (string.IsNullOrEmpty(wsUrl))
                {
                    Log("oauth chromium exchange: no authorizing tab found on port " + port
                        + " (recorded ws=" + (_oauthAuthorizingWsUrl ?? "none")
                        + " url=" + PlatformPaths.UrlForLog(_oauthAuthorizingTabUrl ?? "none")
                        + "); not opening a new auth tab");
                    return false;
                }
                Log("oauth chromium exchange: selected authorizing tab ws=" + wsUrl
                    + " url=" + PlatformPaths.UrlForLog(tabUrl ?? ""));

                string expr =
                    "(async()=>{try{" +
                    "const b=new URLSearchParams({grant_type:'authorization_code',client_id:'18',code:" + JsonQuote(code) +
                    ",code_verifier:" + JsonQuote(verifier) +
                    ",redirect_uri:'dofustouch://authorized'});" +
                    "const r=await fetch('https://auth.ankama.com/token',{method:'POST',credentials:'include'," +
                    "headers:{'Content-Type':'application/x-www-form-urlencoded'},body:b.toString()});" +
                    "const t=await r.text();" +
                    "return JSON.stringify({status:r.status,body:t,href:location.href,cookieLen:(document.cookie||'').length});" +
                    "}catch(e){return JSON.stringify({status:0,error:String(e),href:location.href,cookieLen:(document.cookie||'').length});}})()";

                using (var cts = new CancellationTokenSource(TimeSpan.FromSeconds(30)))
                {
                    ws = new ClientWebSocket();
                    ws.ConnectAsync(new Uri(wsUrl), cts.Token).GetAwaiter().GetResult();

                    // If the authorizing tab already navigated off
                    // auth.ankama.com (login-authorized on the dt-proxy host,
                    // or the dofustouch:// deep link, from which no fetch can
                    // run), navigate THAT SAME TAB back to auth.ankama.com
                    // and reuse it: same tab, same profile cookie jar (the
                    // session that issued the code), never a new tab. A tab
                    // already on auth.ankama.com is left exactly where the
                    // authorize flow put it.
                    bool onAuthHost = !string.IsNullOrEmpty(tabUrl)
                        && tabUrl.IndexOf("https://auth.ankama.com", StringComparison.OrdinalIgnoreCase) == 0;
                    if (!onAuthHost)
                    {
                        Log("oauth chromium exchange: authorizing tab is off auth.ankama.com ("
                            + PlatformPaths.UrlForLog(tabUrl ?? "") + "); navigating the same tab to https://auth.ankama.com/ to reuse its session");
                        string navReq = "{\"id\":1,\"method\":\"Page.navigate\",\"params\":{\"url\":\"https://auth.ankama.com/\"}}";
                        DevToolsSend(ws, navReq, cts.Token);
                        DevToolsWaitForId(ws, 1, cts.Token);
                        for (int poll = 0; poll < 10; poll++)
                        {
                            string where = DevToolsEvaluate(ws, 2, "(function(){return JSON.stringify({href:location.href,ready:document.readyState,cookieLen:(document.cookie||'').length});})()", cts.Token);
                            if (where != null && where.IndexOf("auth.ankama.com", StringComparison.OrdinalIgnoreCase) >= 0
                                && where.IndexOf("\"ready\":\"complete\"") >= 0) break;
                            Thread.Sleep(500);
                        }
                    }

                    // Instrumentation at the fetch site: which tab (wsUrl),
                    // where it is, and document.cookie length (HttpOnly
                    // cookies are invisible to document.cookie, so length 0
                    // does not prove "no session" — but any future 403 is now
                    // attributable to an exact tab instead of a guess).
                    string atFetch = DevToolsEvaluate(ws, 3,
                        "(function(){return JSON.stringify({href:location.href,cookieLen:(document.cookie||'').length});})()", cts.Token);
                    Log("oauth chromium exchange: fetch site ws=" + wsUrl + " at=" + (atFetch ?? "unreadable"));

                    string payload = DevToolsEvaluate(ws, 4, expr, cts.Token);
                    if (string.IsNullOrEmpty(payload)) return false;
                    using (var pdoc = System.Text.Json.JsonDocument.Parse(payload))
                    {
                        var pr = pdoc.RootElement;
                        int status = pr.TryGetProperty("status", out var st) ? st.GetInt32() : 0;
                        string body = pr.TryGetProperty("body", out var bo) &&
                            bo.ValueKind == System.Text.Json.JsonValueKind.String ? bo.GetString() : null;
                        string href = pr.TryGetProperty("href", out var ho) &&
                            ho.ValueKind == System.Text.Json.JsonValueKind.String ? ho.GetString() : null;
                        int cookieLen = pr.TryGetProperty("cookieLen", out var cl) ? cl.GetInt32() : -1;
                        Log("oauth chromium exchange: POST /token -> " + status
                            + " ws=" + wsUrl + " tab=" + PlatformPaths.UrlForLog(href ?? "")
                            + " cookieLen=" + cookieLen
                            + (string.IsNullOrEmpty(body) ? "" : " " +
                                (body.IndexOf("access_token", StringComparison.Ordinal) >= 0 ? "tokens received" : Snippet(body))));
                        if (status == 200 && !string.IsNullOrEmpty(body) &&
                            body.IndexOf("access_token", StringComparison.Ordinal) >= 0)
                        {
                            raw = body;
                            return true;
                        }
                        return false;
                    }
                }
            }
            catch (Exception ex)
            {
                Log("oauth chromium exchange transport error: " + ex.Message);
                return false;
            }
            finally
            {
                try { ws?.Dispose(); } catch { }
            }
        }

        private static void DevToolsSend(ClientWebSocket ws, string request, CancellationToken token)
        {
            byte[] sendBytes = Encoding.UTF8.GetBytes(request);
            ws.SendAsync(new ArraySegment<byte>(sendBytes), WebSocketMessageType.Text, true, token).GetAwaiter().GetResult();
        }

        /// <summary>Read messages (ignoring events) until the response with this id arrives. Value or null.</summary>
        private static string DevToolsWaitForId(ClientWebSocket ws, int id, CancellationToken token)
        {
            var buffer = new byte[65536];
            var message = new StringBuilder();
            while (true)
            {
                var result = ws.ReceiveAsync(new ArraySegment<byte>(buffer), token).GetAwaiter().GetResult();
                if (result.MessageType == WebSocketMessageType.Close) return null;
                message.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
                if (!result.EndOfMessage) continue;
                string text = message.ToString();
                message.Clear();
                try
                {
                    using (var doc = System.Text.Json.JsonDocument.Parse(text))
                    {
                        var root = doc.RootElement;
                        if (!root.TryGetProperty("id", out var idProp) ||
                            idProp.ValueKind != System.Text.Json.JsonValueKind.Number ||
                            idProp.GetInt32() != id) continue;
                        if (!root.TryGetProperty("result", out var res) ||
                            !res.TryGetProperty("result", out var rr) ||
                            !rr.TryGetProperty("value", out var val) ||
                            val.ValueKind != System.Text.Json.JsonValueKind.String) return null;
                        return val.GetString() ?? "";
                    }
                }
                catch { return null; }
            }
        }

        private static string DevToolsEvaluate(ClientWebSocket ws, int id, string expr, CancellationToken token)
        {
            string request = "{\"id\":" + id + ",\"method\":\"Runtime.evaluate\",\"params\":{\"expression\":" + JsonQuote(expr) + ",\"awaitPromise\":true,\"returnByValue\":true}}";
            DevToolsSend(ws, request, token);
            return DevToolsWaitForId(ws, id, token);
        }

        /// <summary>Normalize a login-authorized URL into the deep link and hand it to the client.</summary>
        private void DispatchOAuthCallback(string url)
        {
            string target = url;
            if (!target.StartsWith("dofustouch://", StringComparison.OrdinalIgnoreCase) &&
                target.IndexOf("login-authorized", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                int q = target.IndexOf('?');
                if (q >= 0) target = "dofustouch://authorized" + target.Substring(q);
            }

            string code = null;
            int ci = target.IndexOf("code=", StringComparison.Ordinal);
            if (ci >= 0)
            {
                code = target.Substring(ci + 5);
                int amp = code.IndexOf('&');
                if (amp >= 0) code = code.Substring(0, amp);
            }
            Log("oauth callback received: " + (string.IsNullOrEmpty(code) ? "no code" : "authorization code redacted"));

            string escaped = target.Replace("\\", "\\\\").Replace("'", "\\'");
            _ = ExecuteScriptAsync(
                "(function(){try{" +
                " var u='" + escaped + "';" +
                " if (window.__onDeepLinkCallback) { window.__onDeepLinkCallback(u); return 'callback'; }" +
                " if (window.IonicDeeplink && window.IonicDeeplink.fire) { window.IonicDeeplink.fire({url:u}); return 'ionic'; }" +
                " if (window.dofus && window.dofus.webAuth && window.dofus.webAuth.connectThroughIonicDeepLink) { window.dofus.webAuth.connectThroughIonicDeepLink({url:u}); return 'webAuth'; }" +
                " return 'none';" +
                "}catch(e){return 'err:'+e;}})()",
                3000);
        }

        /// <summary>
        /// Perform the guest PKCE exchange on the host, exactly as
        /// OAuthLoginForm.DiagnosticExchangeProbeAsync does: read the verifier the
        /// game stored in localStorage, POST /token natively, and hand the raw JSON
        /// back to the shim. On failure the shim falls back to the game's own fetch.
        /// </summary>
        private void StartGuestExchange(string code)
        {
            Task.Run(async () =>
            {
                try
                {
                    string webauthType = UnquoteJs(await ExecuteScriptAsync(
                        "(function(){try{return localStorage.getItem('WEBAUTH_TYPE')||'';}catch(e){return '';}})()", 3000));
                    string verifier = UnquoteJs(await ExecuteScriptAsync(
                        "(function(){try{return localStorage.getItem('CODE_VERIFIER')||'';}catch(e){return '';}})()", 3000));

                    Log("webauth_exchange: type=" + webauthType + " code len=" + code.Length
                        + " verifier len=" + (verifier == null ? 0 : verifier.Length));
                    if (string.IsNullOrEmpty(verifier))
                    {
                        SendGuestExchangeResult(code, false, null);
                        return;
                    }

                    // Prefer the authorizing chromium (cookie-bound code, see
                    // TryExchangeViaOAuthBrowser); fall back to the bare host
                    // POST below only when no OAuth browser is available.
                    if (_oauthDebugPort > 0 &&
                        ExchangeViaChromium(code, verifier, _oauthDebugPort, out string rawChromium))
                    {
                        Log("webauth_exchange: POST /token via oauth chromium -> 200 tokens received");
                        SendGuestExchangeResult(code, true, rawChromium);
                        return;
                    }

                    string body = "grant_type=authorization_code&client_id=18"
                        + "&code=" + Uri.EscapeDataString(code)
                        + "&code_verifier=" + Uri.EscapeDataString(verifier)
                        + "&redirect_uri=" + Uri.EscapeDataString("dofustouch://authorized");

                    using (var http = new System.Net.Http.HttpClient())
                    {
                        http.Timeout = TimeSpan.FromSeconds(20);
                        using (var content = new System.Net.Http.StringContent(
                            body, System.Text.Encoding.UTF8, "application/x-www-form-urlencoded"))
                        using (var resp = await http.PostAsync("https://auth.ankama.com/token", content))
                        {
                            string raw = await resp.Content.ReadAsStringAsync();
                            bool ok = (int)resp.StatusCode == 200
                                && !string.IsNullOrEmpty(raw)
                                && raw.IndexOf("access_token", StringComparison.Ordinal) >= 0;
                            Log("webauth_exchange: POST /token -> " + (int)resp.StatusCode
                                + " " + (ok ? "tokens received" : Snippet(raw)));
                            SendGuestExchangeResult(code, ok, ok ? raw : null);
                        }
                    }
                }
                catch (Exception ex)
                {
                    Log("webauth_exchange error: " + ex.Message);
                    SendGuestExchangeResult(code, false, null);
                }
            });
        }

        private void SendGuestExchangeResult(string code, bool ok, string raw)
        {
            try
            {
                if (_window == null || _closed) return;
                string payload = "{\"type\":\"webauth_tokens\",\"ok\":" + (ok ? "true" : "false")
                    + ",\"code\":" + JsonQuote(code)
                    + ",\"raw\":" + (ok && !string.IsNullOrEmpty(raw) ? raw : "null") + "}";
                _window.SendWebMessage(payload);
            }
            catch (Exception ex)
            {
                Log("webauth_tokens send error: " + ex.Message);
            }
        }

        /// <summary>ExecuteScriptAsync returns an extra JSON string layer for a string result.</summary>
        private static string UnquoteJs(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            s = s.Trim();
            if (s.Length >= 2 && s[0] == '"' && s[s.Length - 1] == '"')
            {
                s = s.Substring(1, s.Length - 2);
            }
            return s.Replace("\\\"", "\"").Replace("\\/", "/")
                    .Replace("\\\\", "\\").Replace("\\n", "\n").Replace("\\r", "\r");
        }

        private static string Snippet(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            s = s.Replace("\r", " ").Replace("\n", " ");
            return s.Length > 240 ? s.Substring(0, 240) : s;
        }

        public virtual Task<string> ExecuteScriptAsync(string script, int timeoutMs)
        {
            if (_window == null || !IsReady) return Task.FromResult<string>(null);
            int id = Interlocked.Increment(ref _evalSeq);
            var tcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            _pendingEvals[id] = tcs;

            RunOnWindowThread(() =>
            {
                if (_closed)
                {
                    if (_pendingEvals.TryRemove(id, out var pending)) pending.TrySetResult(null);
                    return;
                }
                string payload = "{\"__hostEval\":" + id + ",\"script\":" + JsonQuote(script) + "}";
                _window.SendWebMessage(payload);
            }, ex =>
            {
                _pendingEvals.TryRemove(id, out _);
                tcs.TrySetResult("{\"ok\":false,\"error\":" + JsonQuote(ex.Message) + "}");
            });

            var delay = Task.Delay(timeoutMs).ContinueWith(_ =>
            {
                if (_pendingEvals.TryRemove(id, out var pending))
                    pending.TrySetResult(null);
            });
            return tcs.Task;
        }

        public void SendState(string script)
        {
            _ = ExecuteScriptAsync(script, 2000);
        }

        public void Close()
        {
            if (_closed) return;
            var window = _window;
            MarkClosed();
            if (window != null) RunOnWindowThread(CloseNativeWindow, ex => Log("Close failed: " + ex.Message));
        }

        // Runs only on the native owner thread. A close requested during startup
        // is also handled by WindowCreated, without closing the same handle twice.
        private void CloseNativeWindow()
        {
            if (!_nativeCreated || _nativeCloseRequested) return;
            _nativeCloseRequested = true;
            _window.Close();
        }

        public virtual void Focus()
        {
            var window = _window;
            if (window == null || !IsReady) return;
            RunOnWindowThread(() =>
            {
                if (_closed || !_ready) return;
#if LINUX
                window.Restore();
#else
                throw new PlatformNotSupportedException("Linux window activation requires the Linux host.");
#endif
            }, ex => Log("Window activation failed: " + ex.Message));
        }

        public void SetMaximized(bool maximized)
        {
            if (_window == null || _closed) return;
            RunOnWindowThread(() => { if (!_closed) _window.SetMaximized(maximized); },
                ex => Log("Maximize failed: " + ex.Message));
        }

        private void RunOnWindowThread(Action action, Action<Exception> failed)
        {
#if LINUX
            PhotinoUiLoop.Post(action, failed);
#else
            try { _window.Invoke(action); }
            catch (Exception ex) { failed(ex); }
#endif
        }

        private void Log(string msg)
        {
            string line = "[" + (_options.InstanceId ?? "?") + "] " + msg;
            try { _log?.Invoke(line); } catch { }
            try { OnLog?.Invoke(_options.InstanceId, line); } catch { }
        }

        private static string JsonQuote(string s) => DofusFarm.JsonQuoteUtil.Quote(s, nullAsEmpty: false);

        private static int ExtractInt(string json, string key)
        {
            string pat = "\"" + key + "\":";
            int i = json.IndexOf(pat, StringComparison.Ordinal);
            if (i < 0) return 0;
            i += pat.Length;
            while (i < json.Length && (json[i] == ' ' || json[i] == '\t')) i++;
            int start = i;
            while (i < json.Length && (char.IsDigit(json[i]) || json[i] == '-')) i++;
            if (i == start) return 0;
            int.TryParse(json.Substring(start, i - start), out int val);
            return val;
        }

        private static string ExtractJsonStringValue(string json, string key)
        {
            string pat = "\"" + key + "\"";
            int i = json.IndexOf(pat, StringComparison.Ordinal);
            if (i < 0) return null;
            i = json.IndexOf(':', i + pat.Length);
            if (i < 0) return null;
            i++;
            while (i < json.Length && char.IsWhiteSpace(json[i])) i++;
            if (i >= json.Length || json[i] != '"') return null;
            i++;
            var sb = new System.Text.StringBuilder();
            while (i < json.Length)
            {
                char c = json[i++];
                if (c == '"') break;
                if (c == '\\' && i < json.Length)
                {
                    char e = json[i++];
                    switch (e)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                            if (i + 4 <= json.Length && int.TryParse(json.Substring(i, 4), System.Globalization.NumberStyles.HexNumber, null, out int cp))
                            { sb.Append((char)cp); i += 4; }
                            break;
                        default: sb.Append(e); break;
                    }
                }
                else sb.Append(c);
            }
            return sb.ToString();
        }

        private static string ExtractRawValue(string json, string key)
        {
            string pat = "\"" + key + "\":";
            int i = json.IndexOf(pat, StringComparison.Ordinal);
            if (i < 0) return null;
            i += pat.Length;
            while (i < json.Length && char.IsWhiteSpace(json[i])) i++;
            if (i >= json.Length) return null;
            if (json[i] == '"') return ExtractJsonStringValue(json, key);
            // raw literal (number, bool, null, object/array) - crude but sufficient
            int start = i; int depth = 0; bool inStr = false;
            while (i < json.Length)
            {
                char c = json[i];
                if (inStr) { if (c == '\\') i++; else if (c == '"') inStr = false; i++; continue; }
                if (c == '"') { inStr = true; i++; continue; }
                if (c == '{' || c == '[') depth++;
                if (c == '}' || c == ']') { depth--; if (depth < 0) break; i++; if (depth == 0) break; continue; }
                if (depth == 0 && (c == ',' || c == '}')) break;
                i++;
            }
            return json.Substring(start, i - start).Trim();
        }

        public void Dispose()
        {
            Close();
        }
    }
}
