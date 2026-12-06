using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Media;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;
using DofusFarm.UI;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace DofusFarm.Engine
{
    public class OAuthLoginForm : Form
    {
        private static readonly string[] AuthCookieOrigins = new string[]
        {
            "https://" + NetworkSettings.AnkamaHosts.Account + "/",
            "https://" + NetworkSettings.AnkamaHosts.Www + "/",
            "https://ankama.com/",
            ("https://" + NetworkSettings.AnkamaHosts.Auth + "/"),
            "https://www.dofus-touch.com/",
            "https://dofus-touch.com/",
            "https://cdn.ankama.com/",
            "https://www.cdn.ankama.com/",
            "https://cdn.ankama-games.com/",
            ("https://" + NetworkSettings.AnkamaHosts.LoginProxy + "/")
        };

        private readonly string _initialUrl;
        private readonly ClientLaunchOptions _options;
        private readonly WebView2ClientForm _parentForm;
        private readonly Action<string> _logCallback;
        private readonly CoreWebView2Environment _sharedEnv;

        private WebView2 _webView;
        private Panel _topBar;
        private Label _lblTitle;
        private Button _btnClose;
        private bool _deepLinkDispatched;
        private bool _cloudFrontBlockLogged;
        private bool _cloudFrontBlockPageShown;
        private bool _continueMimicStarted;
        // CloudFront answers the guest-authorize URL with a 202 + a 2 KB document
        // that renders as a blank page while it runs an AWS WAF challenge. That
        // blank page is what the operator described as "a white windows that popup
        // with no way to progress". Three fields carry the retry: how many times,
        // which URL, and when the last attempt was.
        private int _wafAttempts;
        private string _wafUrl;
        private DateTime _wafLastAt = DateTime.MinValue;
        private bool _wafGaveUp;
        private bool _wafSeen202;

        public OAuthLoginForm(string initialUrl, ClientLaunchOptions options, WebView2ClientForm parentForm, Action<string> logCallback, CoreWebView2Environment sharedEnv)
        {
            _initialUrl = initialUrl;
            _options = options;
            _parentForm = parentForm;
            _logCallback = logCallback;
            _sharedEnv = sharedEnv;

            InitializeComponent();
        }

        /// <summary>Popup diagnostics take the same batching route as the client's.</summary>
        private void LogLine(string message)
        {
            UiDispatcher.Instance.Log(_logCallback, message);
        }

        private void InitializeComponent()
        {
            Text = "Connexion Ankama Connect";
            Size = new Size(520, 720);
            MinimumSize = new Size(400, 500);
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Color.FromArgb(15, 23, 42);
            ShowIcon = false;
            ShowInTaskbar = false;
            TopMost = true;

            _topBar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 36,
                BackColor = Color.FromArgb(30, 41, 59),
                Padding = new Padding(10, 4, 10, 4)
            };

            _lblTitle = new Label
            {
                Text = "🔒 Authentification Sécurisée Ankama",
                ForeColor = Color.FromArgb(226, 232, 240),
                Font = new Font("Segoe UI", 9.0f, FontStyle.Bold),
                AutoSize = false,
                Dock = DockStyle.Fill,
                TextAlign = ContentAlignment.MiddleLeft
            };
            _topBar.Controls.Add(_lblTitle);

            _btnClose = new Button
            {
                Text = "✕ Fermer",
                Dock = DockStyle.Right,
                Width = 76,
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(239, 68, 68),
                ForeColor = Color.White,
                Font = new Font("Segoe UI", 8.25f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            _btnClose.FlatAppearance.BorderSize = 0;
            _btnClose.Click += (s, e) => Close();
            _topBar.Controls.Add(_btnClose);

            Controls.Add(_topBar);

            if (_webView != null) { try { _webView.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] OAuthLoginForm.Dispose: " + ex.Message); } _webView = null; }
            _webView = new WebView2
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(15, 23, 42)
            };
            Controls.Add(_webView);
            _webView.BringToFront();
        }

        protected override void OnLoad(EventArgs e)
        {
            base.OnLoad(e);
            UiDispatcher.Instance.Guard("WebView2ClientForm.OnLoad",
                delegate { return OnLoadCoreAsync(e); });
        }

        private async Task OnLoadCoreAsync(EventArgs e)
        {
            try
            {
                // Google blocks sign-in from spoofed/embedded browser identities
                // ("This browser or app may not be secure"), so the OAuth popup
                // presents a stock desktop Chrome identity: no mobile UA, no wv
                // marker, no navigator disguise. The game window itself keeps the
                // mobile disguise, but Google's pages must never see it.
                string cleanUa = DesktopUserAgent();

                if (_sharedEnv != null)
                {
                    await _webView.EnsureCoreWebView2Async(_sharedEnv);
                }
                else
                {
                    var envOptions = new CoreWebView2EnvironmentOptions();
                    var args = new StringBuilder();

                    if (!string.IsNullOrEmpty(cleanUa))
                    {
                        args.AppendFormat("--user-agent=\"{0}\" ", cleanUa);
                    }

                    int oauthProxyPort = (_options != null && _options.ProxyPort > 0)
                        ? _options.ProxyPort
                        : (_parentForm != null && _parentForm.Options != null ? _parentForm.Options.ProxyPort : 0);

                    if (oauthProxyPort > 0)
                    {
                        args.AppendFormat("--proxy-server=\"http://127.0.0.1:{0}\" ", oauthProxyPort);
                    }
                    else if (_options != null && !string.IsNullOrEmpty(_options.Proxy) && !_options.Proxy.Contains("DIRECT"))
                    {
                        args.AppendFormat("--proxy-server=\"{0}\" ", _options.Proxy);
                    }

                    args.Append("--enable-gpu-rasterization --touch-events=enabled --disable-blink-features=AutomationControlled --force-webrtc-ip-handling-policy=disable_non_proxied_udp --disable-features=WebRtcHideLocalIpsWithMdns ");
                    envOptions.AdditionalBrowserArguments = args.ToString().Trim();

                    // A profile per instance, not a profile per popup. This was
                    //     Path.Combine(Path.GetTempPath(), "DofusFarm_OAuth_" + Guid.NewGuid()...)
                    // so every popup opened a browser that had never been seen: no cookies,
                    // no history, no Google session. To an identity provider that is a
                    // brand-new device, and Google answers a signup from one with
                    // "Verify some info ... Scan the QR code with your phone" -- measured
                    // live 2026-11-12, on every attempt, from the relay's egress. The IP is
                    // not ours to fix; the device identity is, and throwing the cookie jar
                    // away each time guaranteed the worst answer.
                    //
                    // It stays a subdirectory of the instance's own user data folder: WebView2
                    // refuses to share one folder between two live browser processes, and the
                    // main client already owns _userDataDir.
                    string oauthProfileRoot = _parentForm != null ? _parentForm.ProfileDir : null;
                    if (string.IsNullOrEmpty(oauthProfileRoot))
                        oauthProfileRoot = Path.Combine(Path.GetTempPath(), "DofusFarm_Profile");
                    string oauthDataDir = Path.Combine(oauthProfileRoot, "oauth-profile");
                    try { Directory.CreateDirectory(oauthDataDir); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    var env = await CoreWebView2Environment.CreateAsync(null, oauthDataDir, envOptions);
                    await _webView.EnsureCoreWebView2Async(env);
                }

                var s = _webView.CoreWebView2.Settings;
                s.IsWebMessageEnabled = true;
                s.AreDevToolsEnabled = true;
                s.IsStatusBarEnabled = false;
                s.AreDefaultContextMenusEnabled = true;

                string mobileUa = "Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.5615.137 Mobile Safari/537.36";
                // The guest grant gets the honest UA of the engine that is running.
                // This popup is the DESKTOP WebView2, and a mobile UA on a desktop
                // engine is an inconsistent fingerprint -- precisely what a bot
                // challenge inspects. The system browser, which is the same engine
                // with a consistent one, solves the same challenge first try
                // (measured 2026-11-13). Google's pages keep the mobile UA they have
                // always had: that path works and is not being changed here.
                bool guestUrl = !string.IsNullOrEmpty(_initialUrl)
                    && _initialUrl.IndexOf("ankama-guest", StringComparison.OrdinalIgnoreCase) >= 0;
                if (guestUrl && !string.IsNullOrEmpty(cleanUa))
                {
                    s.UserAgent = cleanUa;
                }
                else if (!string.IsNullOrEmpty(_initialUrl) && _initialUrl.Contains("ankama"))
                {
                    s.UserAgent = mobileUa;
                }
                else if (!string.IsNullOrEmpty(cleanUa))
                {
                    s.UserAgent = cleanUa;
                }

                _webView.CoreWebView2.NavigationStarting += async (sdr, ev) =>
                {
                    string u = ev.Uri;
                    LogLine("[OAUTH-POPUP] Navigating: " + PlatformPaths.UrlForLog(u));

                    if (u.Contains("accounts.google.com"))
                    {
                        s.UserAgent = cleanUa;
                    }
                    else if (u.IndexOf("ankama-guest", StringComparison.OrdinalIgnoreCase) >= 0)
                    {
                        // Same rule as the initial navigation: the engine is the
                        // desktop one, so the UA says so. See the comment there.
                        if (!string.IsNullOrEmpty(cleanUa)) s.UserAgent = cleanUa;
                    }
                    else if (u.Contains("ankama"))
                    {
                        s.UserAgent = mobileUa;
                    }

                    if (u.StartsWith("dofustouch://", StringComparison.OrdinalIgnoreCase))
                    {
                        ev.Cancel = true;
                        _deepLinkDispatched = true;
                        LogLine("[OAUTH-POPUP] Intercepted OAuth completion code redirect: " + PlatformPaths.UrlForLog(u));
                        await CopyAuthCookiesToParentAsync();
                        _parentForm.HandleDeepLinkUri(u);
                        this.Close();
                        return;
                    }
                };

                _webView.CoreWebView2.NavigationCompleted += async (sdrN, evN) =>
                {
                    // A CloudFront WAF block is an HTTP error *document*; whether
                    // WebView2 reports that as IsSuccess true or false varies, so
                    // check the rendered page before branching on the flag.
                    if (_webView != null && _webView.CoreWebView2 != null)
                    {
                        try
                        {
                            if (await ShowCloudFrontBlockIfAnyAsync(_webView.CoreWebView2.Source))
                            {
                                return;
                            }
                            if (await HandleWafChallengeAsync(evN))
                            {
                                return;
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    }

                    if (evN.IsSuccess && _webView.CoreWebView2 != null)
                    {
                        string docTitle = _webView.CoreWebView2.DocumentTitle;
                        if (!string.IsNullOrEmpty(docTitle))
                        {
                            _lblTitle.Text = "🔒 " + docTitle;
                        }
                        try
                        {
                            string curUrl = _webView.CoreWebView2.Source;
                            if (!string.IsNullOrEmpty(curUrl) && curUrl.Contains("login-authorized") && curUrl.Contains("code="))
                            {
                                if (_continueMimicStarted)
                                {
                                    return;
                                }
                                _continueMimicStarted = true;
                                LogLine("[OAUTH-POPUP] login-authorized loaded; mimicking user CONTINUE click: " + PlatformPaths.UrlForLog(curUrl));

                                await Task.Delay(2500);

                                try
                                {
                                    string clickJs =
                                        "(function(){try{" +
                                        " var all=document.querySelectorAll('a,button,input,[role=button],div,span');" +
                                        " var best=null,bestLen=100000;" +
                                        " for(var i=0;i<all.length;i++){" +
                                        "  var e=all[i];var t=String(e.textContent||e.value||'').trim();" +
                                        "  if(!t||t.length>120)continue;" +
                                        "  if(!/continue/i.test(t))continue;" +
                                        "  if(t.length<bestLen){best=e;bestLen=t.length;}" +
                                        " }" +
                                        " if(!best)return 'no-continue-control';" +
                                        " var info=best.tagName+' cls='+String(best.className).slice(0,40)+' href='+(best.getAttribute?String(best.getAttribute('href')||''):'')+' text='+String(best.textContent||'').trim().slice(0,40);" +
                                        " try{best.click();}catch(e){return 'click-threw: '+String(e);}" +
                                        " return 'clicked: '+info.slice(0,240);" +
                                        "}catch(e){return 'click-script-error: '+String(e);}})()";
                                    // The popup can be torn down during the 2.5 s delay
                                    // above; ExecuteScriptAsync on a dead CoreWebView2 throws
                                    // a NullReferenceException, which used to fill the log
                                    // with "CONTINUE click failed" and no explanation.
                                    if (_webView == null || _webView.CoreWebView2 == null)
                                    {
                                        LogLine("[OAUTH-POPUP] CONTINUE skipped: the popup closed first");
                                    }
                                    else
                                    {
                                        string clickRes = await _webView.CoreWebView2.ExecuteScriptAsync(clickJs);
                                        LogLine("[OAUTH-POPUP] CONTINUE click result: " + clickRes);
                                    }
                                }
                                catch (Exception cex)
                                {
                                    LogLine("[OAUTH-POPUP] CONTINUE click failed: " + cex.Message);
                                }

                                await Task.Delay(4000);

                                if (!_deepLinkDispatched)
                                {
                                    LogLine("[OAUTH-POPUP] CONTINUE produced no deep link; dispatching directly: " + PlatformPaths.UrlForLog(curUrl));
                                    await CopyAuthCookiesToParentAsync();
                                    _parentForm.HandleDeepLinkUri(curUrl);
                                    this.Close();
                                }
                                return;
                            }

                            if (!string.IsNullOrEmpty(curUrl) && curUrl.Contains("ankama"))
                            {
                                string txt = await _webView.CoreWebView2.ExecuteScriptAsync("(document.body && document.body.innerText ? document.body.innerText : '').replace(/\\s+/g, ' ').slice(0, 220)");
                                if (!string.IsNullOrEmpty(txt) && txt != "\"\"")
                                {
                                    LogLine("[OAUTH-POPUP] Page text: " + txt);
                                }
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    }
                };

                try
                {
                    _webView.CoreWebView2.AddWebResourceRequestedFilter("https://" + NetworkSettings.AnkamaHosts.Auth + "/*", CoreWebView2WebResourceContext.All);
                    _webView.CoreWebView2.WebResourceResponseReceived += (sdrR, evR) =>
                    {
                        try
                        {
                            int st = evR.Response.StatusCode;
                            if (st >= 400)
                            {
                                string fullUrl = evR.Request.Uri;
                                string u = fullUrl;
                                u = PlatformPaths.UrlForLog(u);
                                if (u.Length > 110) u = u.Substring(0, 110) + "...";
                                LogLine("[OAUTH-POPUP] [AUTH-NET] " + evR.Request.Method + " " + u + " -> " + st);
                                if (st == 403)
                                {
                                    ReportCloudFrontBlockFromResponse(fullUrl, evR.Response.Headers);
                                }
                            }
                            else if (st == 202 && WafActionHeader(evR.Response.Headers) != null)
                            {
                                // The challenge can be answered, solved and redirected
                                // before NavigationCompleted runs its probe, which used to
                                // leave the retry with nothing to see and the operator with
                                // a blank window. The response itself is the evidence.
                                _wafSeen202 = true;
                                if (string.IsNullOrEmpty(_wafUrl)) _wafUrl = evR.Request.Uri;
                                LogLine("[OAUTH-POPUP] [WAF-CHALLENGE] CloudFront answered 202 "
                                    + "(x-amzn-waf-action: " + WafActionHeader(evR.Response.Headers) + ") on "
                                    + WafHostOf(evR.Request.Uri));
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    };
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }

                _webView.CoreWebView2.NewWindowRequested += (sdr, ev) =>
                {
                    ev.Handled = true;
                    _webView.CoreWebView2.Navigate(ev.Uri);
                };

                _webView.CoreWebView2.Navigate(_initialUrl);
            }
            catch (Exception ex)
            {
                LogLine("[OAUTH-POPUP] Error initializing dialog: " + ex.Message);
            }
        }

        private const int MaxWafAttempts = 5;

        /// <summary>Probe for the AWS WAF challenge document CloudFront serves instead of the page.</summary>
        private const string WafProbeScript =
            "(function(){try{" +
            " if(!window.awsWafCookieDomainList && !window.gokuProps) return '';" +
            " var t=((document.body&&document.body.innerText)||'').replace(/\\s+/g,' ').trim();" +
            " return 'WAFCHALLENGE|'+(t.length?t.slice(0,120):'(blank)');" +
            "}catch(e){return '';}})()";

        /// <summary>Cover the blank challenge document without touching it.</summary>
        /// <remarks>
        /// Appended to documentElement, never replacing body: the challenge script
        /// is what has to finish, and rewriting the document under it would remove
        /// the very thing being waited for. An overlay only paints over it.
        /// </remarks>
        private const string WafOverlayScript =
            "(function(){try{" +
            " if(document.getElementById('__dfWafWait')) return 'already';" +
            " var d=document.createElement('div');d.id='__dfWafWait';" +
            " d.style.cssText='position:fixed;left:0;top:0;right:0;bottom:0;z-index:2147483647;" +
            "display:flex;align-items:center;justify-content:center;text-align:center;padding:24px;" +
            "font:15px/1.5 system-ui,Segoe UI,sans-serif;color:#e2e8f0;background:#0f172a';" +
            " d.innerHTML='<div><div style=\"font-size:26px;margin-bottom:10px\">🛡️</div>" +
            "<div>Ankama is verifying this device…</div>" +
            "<div style=\"opacity:.65;font-size:13px;margin-top:8px\">This window finishes on its own.</div></div>';" +
            " (document.body||document.documentElement).appendChild(d);return 'shown';" +
            "}catch(e){return 'overlay-error: '+String(e);}})()";

        /// <summary>Drive the CloudFront/AWS-WAF challenge in front of the guest grant.
        ///
        /// The client creates a guest token with `POST /token/create-guest` (that
        /// request passes) and then hands the browser
        /// `https://auth.ankama.com/login/ankama-guest?...&amp;token=...`, whose only job
        /// is to redirect to `dofustouch://authorized?code=...`. CloudFront puts an
        /// AWS WAF challenge in front of it: a 202 with a 2 KB document holding
        /// `gokuProps` and nothing visible. Measured 2026-11-13 -- that document is
        /// what the operator saw as "a white windows that popup with no way to
        /// progress", and `DofusFarm.log` has **zero** `dofustouch://authorized`
        /// navigations across every attempt, so the grant never landed.
        ///
        /// The challenge is cookie-based (`aws-waf-token`), so it can pass on a
        /// later request from the same profile. Re-request the URL until it does,
        /// and say so on screen meanwhile -- a blank window that silently retries is
        /// still a window with no way to progress.
        /// </summary>
        private async Task<bool> HandleWafChallengeAsync(CoreWebView2NavigationCompletedEventArgs ev)
        {
            if (_webView == null || _webView.CoreWebView2 == null) return false;
            if (_deepLinkDispatched) return false;

            string probe;
            try { probe = await _webView.CoreWebView2.ExecuteScriptAsync(WafProbeScript); }
            catch { return false; }
            string payload = string.IsNullOrEmpty(probe) ? "" : probe.Trim('"');
            bool challenging = payload.StartsWith("WAFCHALLENGE|", StringComparison.Ordinal);
            if (!challenging && _wafSeen202)
            {
                // The 202 was logged on the response, but the challenge script had
                // already replaced the document by the time this probe ran. Still on
                // the auth host with no deep link means the challenge is still the
                // thing standing in the way.
                string here = "";
                try { here = _webView.CoreWebView2.Source ?? ""; } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                challenging = here.IndexOf("ankama", StringComparison.OrdinalIgnoreCase) >= 0;
            }
            if (!challenging) return false;

            if (string.IsNullOrEmpty(_wafUrl))
            {
                try { _wafUrl = _webView.CoreWebView2.Source; } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                if (string.IsNullOrEmpty(_wafUrl)) _wafUrl = _initialUrl;
            }
            _wafAttempts++;
            _wafLastAt = DateTime.UtcNow;

            if (_wafAttempts > MaxWafAttempts)
            {
                if (!_wafGaveUp)
                {
                    _wafGaveUp = true;
                    LogLine("[OAUTH-POPUP] [WAF-CHALLENGE] Ankama's challenge did not "
                        + "complete after " + _wafAttempts.ToString() + " attempts on "
                        + WafHostOf(_wafUrl) + ". The guest grant cannot be issued from this "
                        + "browser profile. Google sign-in is unaffected; for a guest account, "
                        + "Settings > sign in with the system browser lets a real Chrome solve it.");
                }
                _lblTitle.Text = "⛔ Ankama refused this browser (challenge unsolved)";
                _lblTitle.ForeColor = Color.FromArgb(248, 113, 113);
                return true;
            }

            try { await _webView.CoreWebView2.ExecuteScriptAsync(WafOverlayScript); }
            catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
            _lblTitle.Text = "🛡️ Ankama is verifying this device (" + _wafAttempts.ToString()
                + "/" + MaxWafAttempts.ToString() + ")";
            _lblTitle.ForeColor = Color.FromArgb(250, 204, 21);

            LogLine("[OAUTH-POPUP] [WAF-CHALLENGE] attempt " + _wafAttempts.ToString()
                + "/" + MaxWafAttempts.ToString() + " on " + WafHostOf(_wafUrl)
                + "; re-requesting after the challenge cookie lands");

            // Long enough for the challenge script to finish and set its cookie,
            // short enough that a human does not give up on the window first.
            await Task.Delay(4500);
            if (_webView == null || _webView.CoreWebView2 == null) return true;
            if (_deepLinkDispatched) return true;
            try { _webView.CoreWebView2.Navigate(_wafUrl); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
            return true;
        }

        /// <summary>Host and path only -- the query carries a live guest token.</summary>
        private static string WafHostOf(string url)
        {
            if (string.IsNullOrEmpty(url)) return "(unknown)";
            int q = url.IndexOf('?');
            string clean = q > 0 ? url.Substring(0, q) : url;
            return clean.Length > 90 ? clean.Substring(0, 90) + "..." : clean;
        }

        /// <summary>The `x-amzn-waf-action` value of a response, or null when absent.</summary>
        /// <remarks>
        /// CloudFront signals the challenge with a 202 *and* this header. The status
        /// alone is not enough -- 202 is an ordinary answer for some endpoints, and
        /// treating those as a challenge would loop on a page that is fine.
        /// </remarks>
        private static string WafActionHeader(CoreWebView2HttpResponseHeaders headers)
        {
            if (headers == null) return null;
            try
            {
                if (!headers.Contains("x-amzn-waf-action")) return null;
                string value = headers.GetHeader("x-amzn-waf-action");
                return string.IsNullOrEmpty(value) ? "challenge" : value.Trim();
            }
            catch { return null; }
        }

        private async Task<bool> ShowCloudFrontBlockIfAnyAsync(string url)
        {
            // The popup exists only for the Ankama/Google login flow, so a
            // CloudFront block page here is the auth path even if WebView2
            // reports the post-redirect URL instead of the blocked one.
            if (_cloudFrontBlockPageShown || _webView == null || _webView.CoreWebView2 == null)
            {
                return false;
            }
            try
            {
                // Detection runs inside the page because the CloudFront block is
                // an HTTP 403 *document*: NavigationCompleted reports success and
                // the popup would otherwise show the raw CDN error as the login.
                string probe = await _webView.CoreWebView2.ExecuteScriptAsync(
                    "(function(){try{" +
                    " var t=(document.title||'')+' '+((document.body&&document.body.innerText)||'');" +
                    " var l=t.toLowerCase();" +
                    " if(l.indexOf('generated by cloudfront')<0 && !(l.indexOf('request blocked')>=0 && l.indexOf('the request could not be satisfied')>=0))return '';" +
                    " var m=t.match(/Request\\s*ID\\s*:\\s*([A-Za-z0-9+\\/=_-]+)/i);" +
                    " return 'CFBLOCK|'+(m?m[1]:'');" +
                    "}catch(e){return '';}})()");
                string payload = string.IsNullOrEmpty(probe) ? "" : probe.Trim('"');
                if (_webView == null || _webView.CoreWebView2 == null)
                {
                    return false;
                }
                if (!payload.StartsWith("CFBLOCK|", StringComparison.Ordinal))
                {
                    return false;
                }

                string requestId = payload.Substring("CFBLOCK|".Length);
                _cloudFrontBlockPageShown = true;
                if (!_cloudFrontBlockLogged)
                {
                    _cloudFrontBlockLogged = true;
                    LogLine("[OAUTH-POPUP] [OAUTH-BLOCKED] " +
                        WebView2ClientForm.CloudFrontBlockAdvice(requestId, url));
                }

                _lblTitle.Text = "⛔ Connexion bloquée par CloudFront (403)";
                _lblTitle.ForeColor = Color.FromArgb(248, 113, 113);

                string displayUrl = url ?? "";
                int queryStart = displayUrl.IndexOf('?');
                if (queryStart >= 0) displayUrl = displayUrl.Substring(0, queryStart);
                string safeUrl = WebUtility.HtmlEncode(string.IsNullOrEmpty(displayUrl) ? "(unknown)" : displayUrl);
                string safeId = WebUtility.HtmlEncode(string.IsNullOrEmpty(requestId)
                    ? "(not present in the page)" : requestId);
                string html =
                    "<!DOCTYPE html><html><head><meta charset=\"utf-8\">" +
                    "<title>Connexion bloquée par CloudFront (403)</title><style>" +
                    "body{margin:0;padding:26px 24px;background:#0f172a;color:#e2e8f0;" +
                    "font:14px/1.5 'Segoe UI',sans-serif}" +
                    "h1{font-size:19px;margin:0 0 4px;color:#f87171}" +
                    ".sub{color:#94a3b8;font-size:12px;margin:0 0 18px}" +
                    ".box{background:#1e293b;border:1px solid #334155;border-radius:8px;" +
                    "padding:13px 16px;margin:0 0 14px}" +
                    "h2{font-size:12px;text-transform:uppercase;letter-spacing:.07em;" +
                    "color:#93c5fd;margin:0 0 8px}" +
                    "ul{margin:0;padding-left:18px}li{margin:5px 0}" +
                    "code{background:#0b1220;border:1px solid #334155;border-radius:4px;" +
                    "padding:1px 5px;color:#fbbf24;font:12px Consolas,monospace;word-break:break-all}" +
                    ".id{font:12px Consolas,monospace;color:#fbbf24;word-break:break-all}" +
                    "button{background:#2563eb;color:#fff;border:0;border-radius:5px;" +
                    "padding:6px 12px;font:12px 'Segoe UI';cursor:pointer;margin-top:8px}" +
                    "button:hover{background:#1d4ed8}" +
                    ".foot{color:#64748b;font-size:11px;margin-top:16px}" +
                    "</style></head><body>" +
                    "<h1>CloudFront a refusé la page de connexion (HTTP 403)</h1>" +
                    "<div class=\"sub\">The request was blocked at the CDN edge, before Ankama's login page loaded.</div>" +
                    "<div class=\"box\"><h2>What happened</h2><ul>" +
                    "<li>The OAuth popup and the game leave through the same pinned exit IP.</li>" +
                    "<li>CloudFront's WAF rejects that IP on <code>" + NetworkSettings.AnkamaHosts.Auth + "</code> because it is a " +
                    "datacenter/proxy address.</li>" +
                    "<li>The account and the client files are fine; nothing was changed.</li></ul></div>" +
                    "<div class=\"box\"><h2>How to fix it</h2><ul>" +
                    "<li>Close the game and restart the whole session through a <b>residential or mobile " +
                    "TCP egress</b>.</li>" +
                    "<li>A phone hotspot on mobile data works; keep it for both the game and this popup.</li>" +
                    "<li>A static datacenter IP (cloud VM, public proxy) can still be refused on this host.</li>" +
                    "<li>WARP cannot help on this ISP: its tunnel needs UDP, which is dropped.</li>" +
                    "<li>Do not change the exit while the character is online; it logs the session out.</li>" +
                    "</ul></div>" +
                    "<div class=\"box\"><h2>CloudFront Request ID</h2>" +
                    "<div class=\"id\" id=\"cfid\">" + safeId + "</div>" +
                    "<button onclick=\"try{navigator.clipboard.writeText(document.getElementById('cfid').textContent);" +
                    "this.textContent='Copied';}catch(e){}\">Copy ID</button></div>" +
                    "<div class=\"foot\">URL: <span class=\"id\">" + safeUrl + "</span><br>" +
                    "No automatic retry: the block follows the egress address, not a transient error.</div>" +
                    "</body></html>";
                _webView.CoreWebView2.NavigateToString(html);
                return true;
            }
            catch (Exception ex)
            {
                LogLine("[OAUTH-POPUP] CloudFront block probe failed: " + ex.Message);
                return false;
            }
        }

        // A 403 subresource can carry the WAF signature even when the popup
        // stays on a login page; log the named cause once so the log explains
        // why the flow died without replacing a page that may still be usable.
        private void ReportCloudFrontBlockFromResponse(string url, CoreWebView2HttpResponseHeaders headers)
        {
            if (_cloudFrontBlockLogged || !WebView2ClientForm.IsAnkamaAuthUri(url)) return;
            string server = WebView2ClientForm.SafeHeader(headers, "server");
            string cache = WebView2ClientForm.SafeHeader(headers, "x-cache");
            bool block =
                (server != null && server.IndexOf("cloudfront", StringComparison.OrdinalIgnoreCase) >= 0)
                || (cache != null && cache.IndexOf("cloudfront", StringComparison.OrdinalIgnoreCase) >= 0);
            if (!block) return;
            _cloudFrontBlockLogged = true;
            string requestId = WebView2ClientForm.SafeHeader(headers, "x-amz-cf-id");
            LogLine("[OAUTH-POPUP] [OAUTH-BLOCKED] " +
                WebView2ClientForm.CloudFrontBlockAdvice(requestId, url));
        }

        private async Task CopyAuthCookiesToParentAsync()
        {
            try
            {
                CoreWebView2CookieManager src = (_webView != null && _webView.CoreWebView2 != null)
                    ? _webView.CoreWebView2.CookieManager : null;
                CoreWebView2CookieManager dst = _parentForm != null ? _parentForm.MainCookieManager : null;
                if (src == null || dst == null) return;

                int copied = 0;
                foreach (string origin in AuthCookieOrigins)
                {
                    List<CoreWebView2Cookie> cookies = null;
                    try { cookies = await src.GetCookiesAsync(origin); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    if (cookies == null) continue;
                    foreach (CoreWebView2Cookie c in cookies)
                    {
                        try
                        {
                            if (!c.IsSession && c.Expires < DateTime.Now) continue;
                            LogLine("[OAUTH-POPUP] Cookie copy: " + c.Name + " @" + c.Domain + c.Path + " sameSite=" + c.SameSite);
                            dst.AddOrUpdateCookie(dst.CopyCookie(c));
                            copied++;
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                    }
                }
                LogLine("[OAUTH-POPUP] Copied " + copied + " auth cookies into the game session");
            }
            catch (Exception ex)
            {
                LogLine("[OAUTH-POPUP] Auth cookie copy failed: " + ex.Message);
            }
        }

        private async Task DiagnosticExchangeProbeAsync(string interceptedUri)
        {
            try
            {
                Match codeMatch = Regex.Match(interceptedUri, "[?&]code=([A-Za-z0-9_\\-]+)");
                if (!codeMatch.Success)
                {
                    LogLine("[OAUTH-POPUP] exchange probe: no code in intercepted uri");
                    return;
                }
                string code = codeMatch.Groups[1].Value;

                string webAuthType = "";
                try
                {
                    string typeJson = await _parentForm.ExecuteScriptAsync("(function(){try{return localStorage.getItem('WEBAUTH_TYPE')||'';}catch(e){return '';}})()");
                    if (!string.IsNullOrEmpty(typeJson) && typeJson.Length > 2) webAuthType = Regex.Unescape(typeJson.Trim('"'));
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
                if (webAuthType != "guest")
                {
                    LogLine("[OAUTH-POPUP] exchange probe: skipped (WEBAUTH_TYPE=" + webAuthType + ")");
                    return;
                }

                string verifier = null;
                try
                {
                    string verJson = await _parentForm.ExecuteScriptAsync("(function(){try{return localStorage.getItem('CODE_VERIFIER')||'';}catch(e){return '';}})()");
                    if (!string.IsNullOrEmpty(verJson) && verJson.Length > 2)
                    {
                        verifier = Regex.Unescape(verJson.Trim('"'));
                    }
                }
                catch (Exception ex)
                {
                    LogLine("[OAUTH-POPUP] exchange probe: verifier read failed: " + ex.Message);
                }

                if (string.IsNullOrEmpty(verifier))
                {
                    LogLine("[OAUTH-POPUP] exchange probe: verifier empty; aborting probe (code len " + code.Length + ")");
                    return;
                }

                LogLine("[OAUTH-POPUP] exchange probe: guest exchange starting (code len=" + code.Length + " verifier len=" + verifier.Length + ")");

                string body = "grant_type=authorization_code&client_id=18&code=" + code + "&code_verifier=" + verifier + "&redirect_uri=dofustouch://authorized";

                // Test A: repeat the exchange inside the auth popup itself, where
                // the SameSite=Lax aws-waf-token cookie is first-party.
                string rawTokens = null;
                try
                {
                    string js =
                        "(function(){ window.__popupExchangeStatus=''; window.__popupExchangeBody='';" +
                        " fetch('https://' + NetworkSettings.AnkamaHosts.Auth + '/token',{method:'POST',headers:{'content-type':'application/x-www-form-urlencoded'},body:'" + body + "'})" +
                        " .then(function(r){return r.text().then(function(t){window.__popupExchangeStatus=String(r.status); window.__popupExchangeBody=t;});}," +
                        " function(e){window.__popupExchangeStatus='ERR'; window.__popupExchangeBody=String(e);});" +
                        " return 'started'; })()";
                    await _webView.CoreWebView2.ExecuteScriptAsync(js);
                    string popupStatus = "";
                    for (int i = 0; i < 20; i++)
                    {
                        await Task.Delay(300);
                        string sJson = await _webView.CoreWebView2.ExecuteScriptAsync("window.__popupExchangeStatus||''");
                        if (!string.IsNullOrEmpty(sJson) && sJson != "\"\"")
                        {
                            popupStatus = Regex.Unescape(sJson.Trim('"'));
                            break;
                        }
                    }
                    string bJson = await _webView.CoreWebView2.ExecuteScriptAsync("window.__popupExchangeBody||''");
                    string popupBody = string.IsNullOrEmpty(bJson) ? "" : Regex.Unescape(bJson.Trim('"'));
                    bool popupOk = popupStatus == "200" && popupBody.Length > 0;
                    string popupSnippet = popupBody.Length > 300 ? popupBody.Substring(0, 300) : popupBody;
                    LogLine("[OAUTH-POPUP] exchange probe (popup ctx): " + popupStatus + " " + (popupOk ? TokenSummary(popupBody) : popupSnippet));
                    if (popupOk) rawTokens = popupBody;
                }
                catch (Exception ex)
                {
                    LogLine("[OAUTH-POPUP] exchange probe (popup ctx) failed: " + ex.Message);
                }

                // Test B variants: host-side exchange. Native requests can send the
                // popup's WAF cookie regardless of SameSite.
                if (rawTokens == null)
                {
                    string cookieHeader = "";
                    try
                    {
                        var cookies = await _webView.CoreWebView2.CookieManager.GetCookiesAsync("https://" + NetworkSettings.AnkamaHosts.Auth + "/");
                        var sb = new StringBuilder();
                        foreach (var c in cookies)
                        {
                            if (sb.Length > 0) sb.Append("; ");
                            sb.Append(c.Name).Append('=').Append(c.Value);
                        }
                        cookieHeader = sb.ToString();
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }

                    string desktopUa = DesktopUserAgent();
                    string mobileUa = MobileUserAgent();

                    rawTokens = TryNativeExchange(body, cookieHeader, desktopUa, true, "native desktop+cookies");
                    if (rawTokens == null) rawTokens = TryNativeExchange(body, cookieHeader, mobileUa, false, "native mobile+cookies");
                    if (rawTokens == null) rawTokens = TryNativeExchange(body, "", mobileUa, true, "native mobile no-cookie");
                }

                if (rawTokens != null)
                {
                    _parentForm.SetGuestExchangeResult(code, rawTokens);
                    LogLine("[OAUTH-POPUP] exchange probe: SUCCESS - guest tokens pre-exchanged and stored for host delivery");
                }
            }
            catch (Exception ex)
            {
                LogLine("[OAUTH-POPUP] exchange probe error: " + ex.Message);
            }
        }

        /// <summary>The engine's own platform version, e.g. "124".
        /// Read once per call rather than cached in a field: a WebView2 runtime
        /// update between sessions must show up in the UA, and a stale constant
        /// is exactly the failure this exists to remove.</summary>
        private static string EngineMajor()
        {
            try
            {
                string version = CoreWebView2Environment.GetAvailableBrowserVersionString();
                if (!string.IsNullOrEmpty(version))
                {
                    int dot = version.IndexOf('.');
                    return dot > 0 ? version.Substring(0, dot) : version;
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm.EngineMajor: " + ex.Message); }
            // The page's own disguise has always shipped 155 here; keep it as the
            // fallback so a probe without a live engine behaves as before.
            return "155";
        }

        private static string DesktopUserAgent()
        {
            return "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                 + "(KHTML, like Gecko) Chrome/" + EngineMajor() + ".0.0.0 Safari/537.36";
        }

        private static string MobileUserAgent()
        {
            return "Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) "
                 + "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/" + EngineMajor()
                 + ".0.0.0 Mobile Safari/537.36";
        }

        private string TryNativeExchange(string body, string cookieHeader, string userAgent, bool sendOrigin, string label)
        {
            try
            {
                var webReq = (System.Net.HttpWebRequest)System.Net.WebRequest.Create("https://" + NetworkSettings.AnkamaHosts.Auth + "/token");
                webReq.Method = "POST";
                webReq.ContentType = "application/x-www-form-urlencoded";
                webReq.Timeout = 15000;
                int proxyPort = (_options != null && _options.ProxyPort > 0)
                    ? _options.ProxyPort
                    : (_parentForm != null && _parentForm.Options != null ? _parentForm.Options.ProxyPort : 0);
                if (proxyPort > 0)
                {
                    // Keep the host-side exchange on the same per-instance egress
                    // IP as the popup (the local Go relay with its upstream).
                    webReq.Proxy = new System.Net.WebProxy("http://127.0.0.1:" + proxyPort);
                }
                if (!string.IsNullOrEmpty(userAgent)) webReq.UserAgent = userAgent;
                if (sendOrigin) webReq.Headers["Origin"] = "https://dofus.local";
                if (!string.IsNullOrEmpty(cookieHeader)) webReq.Headers["Cookie"] = cookieHeader;
                byte[] bodyBytes = System.Text.Encoding.UTF8.GetBytes(body);
                webReq.ContentLength = bodyBytes.Length;
                using (var reqStream = webReq.GetRequestStream())
                {
                    reqStream.Write(bodyBytes, 0, bodyBytes.Length);
                }
                int status = 0;
                string respBody = "";
                try
                {
                    using (var resp = (System.Net.HttpWebResponse)webReq.GetResponse())
                    {
                        status = (int)resp.StatusCode;
                        using (var rs = resp.GetResponseStream())
                        using (var reader = new System.IO.StreamReader(rs))
                        {
                            respBody = reader.ReadToEnd();
                        }
                    }
                }
                catch (System.Net.WebException wex)
                {
                    var er = wex.Response as System.Net.HttpWebResponse;
                    if (er == null) throw;
                    status = (int)er.StatusCode;
                    using (var rs = er.GetResponseStream())
                    using (var reader = new System.IO.StreamReader(rs))
                    {
                        respBody = reader.ReadToEnd();
                    }
                    er.Close();
                }
                bool ok = status == 200 && !string.IsNullOrEmpty(respBody);
                string snippet = respBody ?? "";
                if (snippet.Length > 300) snippet = snippet.Substring(0, 300);
                LogLine("[OAUTH-POPUP] exchange probe (" + label + "): " + status + " " + (ok ? TokenSummary(respBody) : snippet));
                return ok ? respBody : null;
            }
            catch (Exception ex)
            {
                LogLine("[OAUTH-POPUP] exchange probe (" + label + ") failed: " + ex.Message);
                return null;
            }
        }

        private static string TokenSummary(string json)
        {
            try
            {
                int accessLen = TokenFieldLength(json, "access_token");
                int refreshLen = TokenFieldLength(json, "refresh_token");
                bool hasGuestCreds = json.Contains("guest_credentials") && !json.Contains("\"guest_credentials\":null");
                return "tokens access_len=" + accessLen + " refresh_len=" + refreshLen + " guest_credentials=" + hasGuestCreds;
            }
            catch { return "(token summary failed)"; }
        }

        private static int TokenFieldLength(string json, string key)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
            return m.Success ? m.Groups[1].Value.Length : -1;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _webView != null)
            {
                _webView.Dispose();
                _webView = null;
            }
            base.Dispose(disposing);
        }
    }

    /// <summary>
    /// Append-only writer for the play recorder.
    ///
    /// One JSON object per line, written verbatim from the page: the point of a
    /// trace is that nothing is lost on the way to disk, and a parser here would
    /// be a second schema to keep in sync with the recorder in the page.
    ///
    /// Never logs typed text -- the page does not send input values at all, so a
    /// password cannot reach this file even by accident.
    /// </summary>
    internal static class PlayLog
    {
        private static readonly object _gate = new object();
        private static readonly Dictionary<string, string> _safeNames =
            new Dictionary<string, string>(StringComparer.Ordinal);
        private sealed class Sink
        {
            public StreamWriter Writer;
            public long Bytes;
        }
        private static readonly Dictionary<string, Sink> _sinks =
            new Dictionary<string, Sink>(StringComparer.OrdinalIgnoreCase);
        private static string _dir;
        private const long MaxBytes = 64L * 1024 * 1024;

        private static string Directory_
        {
            get
            {
                return _dir ??= Directory.CreateDirectory(PlatformPaths.TrajectoriesDirectory).FullName;
            }
        }

        // One resident writer instead of regex + FileInfo + open/write/close on
        // every action. Rows are still flushed each append, so a killed process
        // keeps everything it recorded, and the in-memory byte counter replaces
        // the per-append stat(). UTF8 without BOM: a BOM at the head of a .jsonl
        // file breaks every naive line parser.
        // A snapshot from a client running an older page build can still carry
        // the login ticket in its packet ring. The page filters it at the source
        // (build 2026-10-29aw) and the Python ingest strips it for daemon rows;
        // this is the last stop before disk for the manager's own recorder.
        private static readonly System.Text.RegularExpressions.Regex SecretTicket =
            new System.Text.RegularExpressions.Regex(
                "\"ticket\"\\s*:\\s*\"(?:[^\"\\\\]|\\\\.)*\"",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        private static string RedactSecrets(string json)
        {
            if (string.IsNullOrEmpty(json)) return json;
            try { return SecretTicket.Replace(json, "\"ticket\":\"[redacted]\""); }
            catch { return json; }
        }

        public static void Append(string instanceId, string json)
        {
            try
            {
                json = RedactSecrets(json);
                string safe = SafeName(instanceId);
                string path = Path.Combine(Directory_, "play_" + safe + ".jsonl");
                lock (_gate)
                {
                    Sink sink = SinkForLocked(path);
                    int bytes = Encoding.UTF8.GetByteCount(json) + Environment.NewLine.Length;
                    if (sink.Bytes + bytes >= MaxBytes)
                    {
                        CloseSinkLocked(sink);
                        _sinks.Remove(path);
                        RotateLocked(path, safe);
                        sink = SinkForLocked(path);
                    }
                    sink.Writer.Write(json);
                    sink.Writer.Write(Environment.NewLine);
                    sink.Writer.Flush();
                    sink.Bytes += bytes;
                }
            }
            catch
            {
                // Recording must never take the game down.
                lock (_gate)
                {
                    foreach (Sink sink in _sinks.Values) CloseSinkLocked(sink);
                    _sinks.Clear();
                }
            }
        }

        private static string SafeName(string instanceId)
        {
            string key = string.IsNullOrEmpty(instanceId) ? "default" : instanceId;
            lock (_gate)
            {
                string cached;
                if (_safeNames.TryGetValue(key, out cached)) return cached;
            }
            var name = new StringBuilder(key.Length);
            foreach (char c in key)
                name.Append((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
                            || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-'
                            ? c : '_');
            string safe = name.ToString();
            lock (_gate)
            {
                if (_safeNames.Count > 256) _safeNames.Clear();
                _safeNames[key] = safe;
            }
            return safe;
        }

        private static Sink SinkForLocked(string path)
        {
            Sink sink;
            if (_sinks.TryGetValue(path, out sink)) return sink;
            if (_sinks.Count >= 64)
            {
                foreach (Sink old in _sinks.Values) CloseSinkLocked(old);
                _sinks.Clear();
            }
            sink = new Sink {
                Writer = new StreamWriter(
                    new FileStream(path, FileMode.Append, FileAccess.Write,
                                  FileShare.ReadWrite | FileShare.Delete),
                    new UTF8Encoding(false)) { AutoFlush = false },
            };
            try { sink.Bytes = new FileInfo(path).Length; } catch { sink.Bytes = 0; }
            _sinks[path] = sink;
            return sink;
        }

        private static void CloseSinkLocked(Sink sink)
        {
            try { sink.Writer.Flush(); sink.Writer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
        }

        private static void RotateLocked(string path, string safe)
        {
            try
            {
                if (!File.Exists(path)) return;
                string stamp = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss");
                string rotated = Path.Combine(
                    Directory_, "play_" + safe + "." + stamp + ".jsonl");
                int suffix = 0;
                while (File.Exists(rotated))
                {
                    suffix++;
                    rotated = Path.Combine(
                        Directory_, "play_" + safe + "." + stamp + "-" + suffix + ".jsonl");
                }
                File.Move(path, rotated);
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] WebView2ClientForm: " + ex.Message); }
        }
    }

    /// <summary>The OAuth window as the Android build opens it: a real browser.
    ///
    /// `cordova.plugins.browsertab` is the client's own choice of container, and on
    /// Android it is a Chrome Custom Tab -- a real browser process sharing the user's
    /// Chrome profile. The host shimmed that into an in-app WebView2 popup, which is the
    /// one container Google refuses for sign-in (`disallowed_useragent`) and the one its
    /// signup verification scores as an unknown device. So when the operator asks for it,
    /// hand the URL to the system browser instead and receive the result the way Android
    /// receives it: an intent on `dofustouch://authorized`, which on Windows is a
    /// protocol handler under HKCU\Software\Classes.
    ///
    /// Nothing here guesses. The URL is the one the page already posted (`open_oauth`);
    /// the callback is the one the page already parses (`__onDeepLinkCallback` ->
    /// `IonicDeeplink.fire` -> the client's own webAuth exchange); and the pending map
    /// only answers "which client asked for this", which the pipe-less hand-off cannot
    /// carry (see `Program.WriteDeepLinkRequest`).
    /// </summary>
    internal static class OAuthBrowserHandoff
    {
        private const string ProtocolKey = @"Software\Classes\dofustouch";
        private static readonly object _lock = new object();
        private static readonly Dictionary<string, DateTime> _pending =
            new Dictionary<string, DateTime>(StringComparer.OrdinalIgnoreCase);
        private static bool _registered;
        private static string _registeredCommand;

        /// <summary>Register (once per process) the `dofustouch://` handler for THIS exe.
        ///
        /// HKCU, so no elevation, and the uninstaller deletes the same key. Re-registering
        /// on every launch is deliberate: the app can be moved between folders, and a
        /// handler pointing at a binary that no longer exists is worse than none.
        /// </summary>
        public static bool EnsureProtocolHandler(Action<string> log)
        {
            lock (_lock)
            {
                string exe = Application.ExecutablePath;
                string command = "\"" + exe + "\" \"%1\"";
                if (_registered && string.Equals(_registeredCommand, command, StringComparison.OrdinalIgnoreCase))
                    return true;
                try
                {
                    using (var key = Microsoft.Win32.Registry.CurrentUser.CreateSubKey(ProtocolKey))
                    {
                        if (key == null) return false;
                        key.SetValue("", "URL:Dofus Touch OAuth callback");
                        key.SetValue("URL Protocol", "");
                        using (var cmd = key.CreateSubKey(@"shell\open\command"))
                        {
                            if (cmd == null) return false;
                            cmd.SetValue("", command);
                        }
                    }
                    _registered = true;
                    _registeredCommand = command;
                    log?.Invoke("[OAUTH] registered the dofustouch:// handler -> " + exe);
                    return true;
                }
                catch (Exception ex)
                {
                    log?.Invoke("[OAUTH] could not register dofustouch://: " + ex.Message);
                    return false;
                }
            }
        }

        /// <summary>Open the URL in the system browser, remembering which client asked.</summary>
        public static bool Open(string url, string instanceId, Action<string> log)
        {
            if (string.IsNullOrEmpty(url)) return false;
            if (!EnsureProtocolHandler(log)) return false;
            NotePending(instanceId);
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
                log?.Invoke("[OAUTH] " + instanceId + ": opening the sign-in in the system browser"
                            + " (the result returns through dofustouch://)");
                return true;
            }
            catch (Exception ex)
            {
                log?.Invoke("[OAUTH] " + instanceId + ": could not open the system browser ("
                            + ex.Message + "); falling back to the in-app popup");
                return false;
            }
        }

        public static void NotePending(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            lock (_lock) _pending[instanceId] = DateTime.UtcNow;
        }

        /// <summary>Which client is waiting for a callback. Most recent within 15 minutes.
        ///
        /// The callback arrives as a bare URL from the OS, so the instance has to be
        /// remembered at the moment the browser was opened. 15 minutes is longer than any
        /// sign-in takes and short enough that a stale entry cannot swallow a later one.
        /// </summary>
        public static string TakePending()
        {
            lock (_lock)
            {
                string best = null;
                DateTime bestAt = DateTime.MinValue;
                var stale = new List<string>();
                foreach (var pair in _pending)
                {
                    if (DateTime.UtcNow - pair.Value > TimeSpan.FromMinutes(15)) { stale.Add(pair.Key); continue; }
                    if (pair.Value > bestAt) { bestAt = pair.Value; best = pair.Key; }
                }
                foreach (string id in stale) _pending.Remove(id);
                return best;
            }
        }
    }
}

