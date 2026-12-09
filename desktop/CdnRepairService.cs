using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;
using DofusFarm.UI;
using Microsoft.Web.WebView2.Core;

namespace DofusFarm.Engine
{
    /// <summary>
    /// Repairs Ankama CDN asset requests intercepted by WebView2.
    ///
    /// Ankama's CDN hotlink-checks asset requests: XHRs from the virtual
    /// origin https://dofus.local/ get 403 because the browser's CDN
    /// cookies are cross-site and the Referer is not on the allowlist.
    /// Fetched CDN assets are re-issued here via .NET with the full
    /// WebView2 cookie jar (including HttpOnly/SameSite cookies) and the
    /// official web-client Referer/Origin.
    ///
    /// Only GET/HEAD/OPTIONS on cdn.ankama.com, cdn.ankama-games.com and
    /// static.ankama.com are repaired; everything else passes through
    /// untouched.
    /// </summary>
    public class CdnRepairService
    {
        public static readonly string CdnReferer = Environment.GetEnvironmentVariable("DOFUS_CDN_REFERER") ?? ("https://" + "www.dofus-touch.com/");
        public static readonly int CdnCookieTtlSeconds = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_CDN_COOKIE_TTL") ?? "", out var _ttl) && _ttl > 0 ? _ttl : 45;
        public static readonly Regex CdnAssetUriRe = new Regex(
            @"^https?://(?:[a-z0-9-]+\.)*cdn\.ankama(?:-games)?\.com/(?:assets|ui|export-web)/",
            RegexOptions.IgnoreCase | RegexOptions.Compiled);
        public static readonly Regex StaticAssetUriRe = new Regex(
            @"^https?://static\.ankama\.com/",
            RegexOptions.IgnoreCase | RegexOptions.Compiled);

        // Ankama web-shop artwork (bonus packs, store articles) and store
        // banners/news (ankama/cms) live on static.ankama.com and answer 403
        // when the request carries the virtual-origin Referer
        // (https://dofus.local/...). Routed through the same repair path,
        // which re-fetches it with the official web-client Referer/Origin
        // (verified: 200). Only GET/HEAD/OPTIONS are repaired; everything
        // else passes through untouched.

        private static readonly string[] CdnCookieOrigins = new[]
        {
            ("https://" + "dofustouch.cdn.ankama.com/"),
            "https://dofus-touch.com/",
            "https://www.dofus-touch.com/",
            "https://" + NetworkSettings.AnkamaHosts.Account + "/",
            "https://" + NetworkSettings.AnkamaHosts.Www + "/",
            ("https://" + NetworkSettings.AnkamaHosts.LoginProxy + "/")
        };

        // The origin this window's own page runs under (the virtual host mapped at :1117).
        internal static readonly string PageOrigin = Environment.GetEnvironmentVariable("DOFUS_PAGE_ORIGIN") ?? ("https://" + "dofus.local");

        // Which way the requests really came in, so the CORS answer is not maintained by faith:
        // `seen` means the handler read an Origin header, `absent` means it answered from the page
        // origin fallback. If absent grows while seen stays zero, WebView2 is not exposing the
        // header at all and the fallback is load-bearing.
        internal static volatile bool CorsOriginSeen = false;
        internal static volatile bool CorsOriginWasAbsent = false;

        // How many map-JSON requests this window still names in the log (see MAP PROBE).
        private int _mapProbeLeft = 10;

        // Small pool for the CDN copy buffer: asset bursts otherwise allocate
        // a fresh 64 KB byte[] per response (gen2 churn during map loads).
        private static readonly ConcurrentQueue<byte[]> CdnCopyBufferPool = new ConcurrentQueue<byte[]>();

        private readonly string _instanceId;
        private readonly Action<string> _log;
        private readonly CoreWebView2Environment _env;
        private readonly CoreWebView2CookieManager _cookieManager;
        private readonly int _proxyPort;
        private readonly string _cleanUa;

        private readonly object _cdnCookieLock = new object();
        private string _cdnCookieHeader = "";
        private DateTime _cdnCookieRefreshedUtc = DateTime.MinValue;

        // Intercept telemetry: summed in the log to keep it flood-free but
        // still observable (a silent black screen produced zero diagnostics
        // the first time this shipped).
        private int _cdnInterceptTotal;
        private int _cdnInterceptOk;
        private int _cdnInterceptFail;
        private int _cdnInterceptLoggedErrors;
        private int _cdnInterceptReqLog;
        private bool _cdnInterceptFirstOkLogged;

        public int InterceptTotal { get { return _cdnInterceptTotal; } }
        public int InterceptOk { get { return _cdnInterceptOk; } }
        public int InterceptFail { get { return _cdnInterceptFail; } }
        public int InterceptLoggedErrors { get { return _cdnInterceptLoggedErrors; } }

        private sealed class CdnFetchResult
        {
            public int Status;
            public string Reason;
            public MemoryStream Body;
            public string Headers;
        }

        public CdnRepairService(string instanceId, Action<string> log, CoreWebView2Environment env, CoreWebView2CookieManager cookieManager, int proxyPort, string cleanUa)
        {
            _instanceId = instanceId;
            _log = log;
            _env = env;
            _cookieManager = cookieManager;
            _proxyPort = proxyPort;
            _cleanUa = cleanUa;
        }

        /// <summary>WebView2 WebResourceRequested handler. Repairs CDN asset
        /// requests by re-fetching them from .NET with the browser cookie jar.</summary>
        public void OnWebResourceRequested(object sender, CoreWebView2WebResourceRequestedEventArgs e)
        {
            try
            {
                string uri = e.Request.Uri;

                // 1. Ankama CDN assets: re-issue the request from .NET with the
                // full WebView2 cookie jar (HttpOnly/SameSite included) and the
                // official web-client Referer/Origin. This repairs the CDN 403s
                // that black-screen the client on map/asset loads.
                if (!CdnAssetUriRe.IsMatch(uri) && !StaticAssetUriRe.IsMatch(uri)) return;
                string method = e.Request.Method ?? "GET";
                bool isGet = method.Equals("GET", StringComparison.OrdinalIgnoreCase);
                bool isHead = method.Equals("HEAD", StringComparison.OrdinalIgnoreCase);
                bool isOptions = method.Equals("OPTIONS", StringComparison.OrdinalIgnoreCase);
                if (!isGet && !isHead && !isOptions) return;

                // The map JSON is the request that decides whether the world draws, and three
                // different responders could be answering it (this handler, the Go relay, or the
                // real CDN). Which one, with which headers, is not visible from the page -- so the
                // first few are named here, with the method and whether WebView2 handed the Origin
                // header to us at all.
                if (uri.IndexOf("/maps/", StringComparison.Ordinal) >= 0 && _mapProbeLeft > 0)
                {
                    _mapProbeLeft--;
                    _log(string.Format(
                        "[{0}] MAP PROBE {1} origin={2} reqHeaders={3} -> cors={4}",
                        _instanceId, method,
                        SafeGetHeader(e.Request, "Origin") ?? "<absent>",
                        SafeGetHeader(e.Request, "Access-Control-Request-Headers") ?? "<none>",
                        CorsBlock(e.Request, null).Replace("\r\n", " | ")));
                }

                if (isOptions)
                {
                    e.Response = _env.CreateWebResourceResponse(
                        new MemoryStream(new byte[0]), 204, "No Content",
                        CorsBlock(e.Request, null));
                    return;
                }

                // NOTE: CoreWebView2HttpRequestHeaders.GetHeader THROWS
                // 0x80070490 ("Element not found") when the header is absent
                // instead of returning an empty string - verified against
                // runtime 155.0.4283.62. Always go through SafeGetHeader.
                string range = SafeGetHeader(e.Request, "Range");
                string ifNoneMatch = SafeGetHeader(e.Request, "If-None-Match");
                string ifModifiedSince = SafeGetHeader(e.Request, "If-Modified-Since");
                string inboundCookie = SafeGetHeader(e.Request, "Cookie");
                string requestUri = uri;
                // Read on this thread: e.Request is only guaranteed alive while the handler runs,
                // and the fetch below continues after it returns.
                string corsBase = CorsBlock(e.Request, null);
                var deferral = e.GetDeferral();
                _cdnInterceptTotal++;
                if (_cdnInterceptReqLog < 60)
                {
                    _cdnInterceptReqLog++;
                    _log(string.Format("[{0}] CDN intercept req #{1} {2}",
                        _instanceId, _cdnInterceptReqLog,
                        requestUri.Length > 170 ? requestUri.Substring(0, 170) : requestUri));
                }

                Task.Run(async () =>
                {
                    int status = 502;
                    string reason = "Bad Gateway";
                    MemoryStream body = null;
                    string headerBlock = corsBase + "Content-Length: 0\r\n";
                    try
                    {
                        string cookies = inboundCookie;
                        if (string.IsNullOrEmpty(cookies))
                        {
                            if ((DateTime.UtcNow - _cdnCookieRefreshedUtc).TotalSeconds < CdnCookieTtlSeconds)
                            {
                                cookies = _cdnCookieHeader;
                            }
                            else
                            {
                                try { cookies = await RunOnUiThreadAsync(GetCdnCookieHeaderAsync); }
                                catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
                            }
                        }
                        CdnFetchResult result = FetchCdnAsset(requestUri, method, range, cookies, ifNoneMatch, ifModifiedSince, corsBase);
                        status = result.Status;
                        reason = result.Reason;
                        body = result.Body;
                        headerBlock = result.Headers;
                        if (status >= 200 && status < 400)
                        {
                            _cdnInterceptOk++;
                            if (!_cdnInterceptFirstOkLogged)
                            {
                                _cdnInterceptFirstOkLogged = true;
                                _log(string.Format(
                                    "[{0}] CDN intercept live: first asset {1} ({2}B, cookies={3})",
                                    _instanceId, status, body != null ? body.Length : 0,
                                    string.IsNullOrEmpty(cookies) ? "none" : cookies.Length + "c"));
                            }
                        }
                        else
                        {
                            _cdnInterceptFail++;
                            if (_cdnInterceptFail <= 5)
                                _log(string.Format("[{0}] CDN intercept {1} ({4}) for {2} (cookies={3})",
                                    _instanceId, status, requestUri, string.IsNullOrEmpty(cookies) ? "none" : cookies.Length + "c", reason));
                        }
                    }
                    catch (Exception ex)
                    {
                        _cdnInterceptFail++;
                        if (_cdnInterceptFail <= 5)
                            _log(string.Format("[{0}] CDN fetch failed ({1}): {2}", _instanceId, requestUri, ex.Message));
                    }
                    try
                    {
                        MemoryStream payload = body ?? new MemoryStream(new byte[0]);
                        int st = status;
                        string rs = reason;
                        string hb = headerBlock;
                        await RunOnUiThreadAsync(delegate
                        {
                            try { e.Response = _env.CreateWebResourceResponse(payload, st, rs, hb); } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
                        });
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
                    finally
                    {
                        try { deferral.Complete(); } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
                    }
                });
            }
            catch (Exception ex)
            {
                _cdnInterceptLoggedErrors++;
                if (_cdnInterceptLoggedErrors <= 3 || _cdnInterceptLoggedErrors % 100 == 0)
                    _log(string.Format("[{0}] WebResourceRequested error #{1}: {2}",
                        _instanceId, _cdnInterceptLoggedErrors, ex.Message));
            }
        }

        /// <summary>
        /// The CORS block for a response this handler produces, shaped for a credentialed request.
        ///
        /// A wildcard origin is not legal when the browser sends credentials: Chromium keeps the
        /// 200 on the wire and hands the page status 0. `Access-Control-Allow-Headers: *` is not
        /// legal either -- under credentials it is matched literally, so a preflight asking for
        /// `x-requested-with` fails and the real request never leaves. Both shapes were live here:
        /// the page logged `map fetch HTTP 0 .../maps/145490432.json` twice, the vendor loader threw
        /// "parameter 1 is not of type 'ArrayBuffer'", the client asked to disconnect with
        /// ASSET_MISSING, and the window stayed black -- while the Go relay answered the same URL
        /// with 200 and 9,574 bytes and the origin echoed back. The relay fix alone could not work:
        /// this interceptor runs before the network and shadows it.
        /// </summary>
        private static string CorsBlock(CoreWebView2WebResourceRequest request, string extra)
        {
            string origin = SafeGetHeader(request, "Origin");
            string requested = SafeGetHeader(request, "Access-Control-Request-Headers");
            // WebView2 does not hand every browser-managed header to this handler, and an absent
            // Origin here would fall through to the wildcard that started this failure. The page
            // making these requests is the one this window hosts, so its own origin is the right
            // answer to echo. Which of the two cases actually holds is recorded in the flags below
            // and printed in the close summary -- this is a guess about the runtime, and it is
            // written so the next person can see whether it was true.
            if (string.IsNullOrEmpty(origin))
            {
                CorsOriginWasAbsent = true;
                origin = PageOrigin;
            }
            else CorsOriginSeen = true;
            bool usableOrigin = !string.IsNullOrEmpty(origin)
                && origin.IndexOfAny(new[] { '\r', '\n', ' ', '\t', '"' }) < 0;
            var sb = new StringBuilder(256);
            if (usableOrigin)
            {
                sb.Append("Access-Control-Allow-Origin: ").Append(origin).Append("\r\n");
                sb.Append("Access-Control-Allow-Credentials: true\r\n");
                // The answer now depends on a request header; a shared cache must not hand one
                // origin's response to another.
                sb.Append("Vary: Origin\r\n");
            }
            else sb.Append("Access-Control-Allow-Origin: *\r\n");
            sb.Append("Access-Control-Allow-Methods: GET, HEAD, OPTIONS\r\n");
            sb.Append("Access-Control-Allow-Headers: ");
            sb.Append(!string.IsNullOrEmpty(requested) && requested.IndexOfAny(new[] { '\r', '\n' }) < 0
                      ? requested : "*");
            sb.Append("\r\n");
            sb.Append("Access-Control-Expose-Headers: Content-Length, Content-Range, Content-Type, ETag\r\n");
            if (!string.IsNullOrEmpty(extra)) sb.Append(extra);
            return sb.ToString();
        }

        private static string SafeGetHeader(CoreWebView2WebResourceRequest request, string name)
        {
            try { return request.Headers.GetHeader(name); }
            catch { return null; }
        }

        private Task RunOnUiThreadAsync(Action action)
        {
            var tcs = new TaskCompletionSource<bool>();
            try
            {
                UiDispatcher.Instance.Post("ui-async", null, delegate
                {
                    try { action(); tcs.TrySetResult(true); }
                    catch (Exception ex) { tcs.TrySetException(ex); }
                });
            }
            catch (Exception ex) { tcs.TrySetException(ex); }
            return tcs.Task;
        }

        private Task<T> RunOnUiThreadAsync<T>(Func<Task<T>> func)
        {
            var tcs = new TaskCompletionSource<T>();
            try
            {
                UiDispatcher.Instance.Post("ui-async-func", null, async delegate
                {
                    try { tcs.TrySetResult(await func()); }
                    catch (Exception ex) { tcs.TrySetException(ex); }
                });
            }
            catch (Exception ex) { tcs.TrySetException(ex); }
            return tcs.Task;
        }

        // Collects cookies for every origin that participates in the CDN
        // handshake (the CDN itself plus Ankama auth domains), deduped by
        // name@domain and skipping expired ones. Cached for a few seconds so
        // an asset burst costs a single cookie-jar round trip. Must run on the
        // UI thread (CookieManager is a CoreWebView2 member).
        private async Task<string> GetCdnCookieHeaderAsync()
        {
            if ((DateTime.UtcNow - _cdnCookieRefreshedUtc).TotalSeconds < CdnCookieTtlSeconds)
                return _cdnCookieHeader;

            var sb = new StringBuilder(256);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            foreach (string origin in CdnCookieOrigins)
            {
                List<CoreWebView2Cookie> cookies;
                try { cookies = await _cookieManager.GetCookiesAsync(origin); }
                catch { continue; }
                if (cookies == null) continue;
                foreach (CoreWebView2Cookie c in cookies)
                {
                    if (!c.IsSession && c.Expires <= DateTime.Now) continue;
                    if (!seen.Add(c.Name + "@" + c.Domain)) continue;
                    sb.Append(c.Name).Append('=').Append(c.Value).Append("; ");
                }
            }
            string header = sb.Length >= 2 ? sb.ToString(0, sb.Length - 2) : "";
            lock (_cdnCookieLock)
            {
                _cdnCookieHeader = header;
                _cdnCookieRefreshedUtc = DateTime.UtcNow;
            }
            return header;
        }

        private HttpWebRequest BuildCdnRequest(string uri, string method, string range, string cookieHeader, WebProxy proxy, string ifNoneMatch, string ifModifiedSince)
        {
            var req = (HttpWebRequest)WebRequest.Create(uri);
            req.Method = method;
            req.Timeout = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_CDN_TIMEOUT_MS") ?? "", out var _to) && _to > 0 ? _to : (30 * 1000);
            req.ReadWriteTimeout = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_CDN_RW_TIMEOUT_MS") ?? "", out var _rwto) && _rwto > 0 ? _rwto : (30 * 1000);
            req.MaximumAutomaticRedirections = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_CDN_MAX_REDIRECTS") ?? "", out var _mr) && _mr > 0 ? _mr : 5;
            req.AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate;
            req.KeepAlive = true;
            req.Accept = "*/*";
            if (!string.IsNullOrEmpty(_cleanUa)) req.UserAgent = _cleanUa;
            req.Referer = CdnReferer;
            try { req.Headers["Origin"] = CdnReferer.TrimEnd('/'); } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
            if (!string.IsNullOrEmpty(cookieHeader)) req.Headers["Cookie"] = cookieHeader;
            if (!string.IsNullOrEmpty(range))
            {
                try { req.Headers["Range"] = range; } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
            }
            if (!string.IsNullOrEmpty(ifNoneMatch))
            {
                try { req.Headers["If-None-Match"] = ifNoneMatch; } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
            }
            if (!string.IsNullOrEmpty(ifModifiedSince))
            {
                try { req.Headers["If-Modified-Since"] = ifModifiedSince; } catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
            }
            req.Proxy = proxy;
            try
            {
                req.ServicePoint.Expect100Continue = false;
                req.ServicePoint.ConnectionLimit = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_CDN_CONN_LIMIT") ?? "", out var _cl) && _cl > 0 ? _cl : 24;
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
            return req;
        }

        private CdnFetchResult FetchCdnAsset(string uri, string method, string range, string cookieHeader, string ifNoneMatch, string ifModifiedSince, string corsBase)
        {
            bool useProxy = _proxyPort > 0;

            HttpWebResponse resp = null;
            string lastError = null;

            // Serve intercepted assets through the local relay first: it
            // shares the on-disk cache with the JS shim path, applies the
            // hotlink headers server-side and keeps TLS handling in one
            // place. Falls through to a direct fetch when the relay is
            // unreachable or has no usable answer.
            Uri parsed = null;
            if (useProxy && Uri.TryCreate(uri, UriKind.Absolute, out parsed))
            {
                string relayHost = Environment.GetEnvironmentVariable("DOFUS_RELAY_HOST") ?? string.Join(".", new string[] { "127", "0", "0", "1" });
                string relayUri = string.Format("http://" + "{0}:{1}/__cdn/{2}{3}{4}", relayHost,
                    _proxyPort, parsed.Host, parsed.AbsolutePath,
                    string.IsNullOrEmpty(parsed.Query) ? "" : parsed.Query);
                try
                {
                    resp = (HttpWebResponse)BuildCdnRequest(relayUri, method, range, cookieHeader, null, ifNoneMatch, ifModifiedSince).GetResponse();
                }
                catch (WebException wex)
                {
                    resp = wex.Response as HttpWebResponse;
                    lastError = wex.Status + ": " + wex.Message;
                    if (resp != null && resp.StatusCode == HttpStatusCode.Forbidden)
                    {
                        resp.Close();
                        resp = null;
                    }
                }
                catch (Exception ex)
                {
                    resp = null;
                    lastError = ex.GetType().Name + ": " + ex.Message;
                }
            }

            if (resp == null)
            {
                WebProxy proxy = useProxy ? new WebProxy("http://127.0.0.1:" + _proxyPort) : null;
                try
                {
                    resp = (HttpWebResponse)BuildCdnRequest(uri, method, range, cookieHeader, proxy, ifNoneMatch, ifModifiedSince).GetResponse();
                }
                catch (WebException wex)
                {
                    resp = wex.Response as HttpWebResponse;
                    lastError = wex.Status + ": " + wex.Message;
                    if (resp == null)
                    {
                        // Local relay unreachable: retry straight once.
                        try { resp = (HttpWebResponse)BuildCdnRequest(uri, method, range, cookieHeader, null, ifNoneMatch, ifModifiedSince).GetResponse(); }
                        catch (WebException wex2) { resp = wex2.Response as HttpWebResponse; lastError = wex2.Status + ": " + wex2.Message; }
                        catch (Exception ex2) { resp = null; lastError = ex2.GetType().Name + ": " + ex2.Message; }
                    }
                }
                catch (Exception ex)
                {
                    resp = null;
                    lastError = ex.GetType().Name + ": " + ex.Message;
                }
            }
            if (resp == null) return SimpleCdnResult(502, string.IsNullOrEmpty(lastError) ? "Bad Gateway" : lastError, corsBase);

            using (resp)
            {
                var sb = new StringBuilder(320);
                // The CORS lines come from the caller's request, not from a constant: this is the
                // response the game reads, and a wildcard here is what made a served map look like
                // status 0 in the page.
                sb.Append(string.IsNullOrEmpty(corsBase)
                    ? "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Expose-Headers: Content-Length, Content-Range, Content-Type, ETag\r\n"
                    : corsBase);
                string ct = resp.ContentType;
                if (!string.IsNullOrEmpty(ct)) sb.Append("Content-Type: ").Append(ct).Append("\r\n");
                string cr = resp.Headers["Content-Range"];
                if (!string.IsNullOrEmpty(cr)) sb.Append("Content-Range: ").Append(cr).Append("\r\n");
                string ar = resp.Headers["Accept-Ranges"];
                if (!string.IsNullOrEmpty(ar)) sb.Append("Accept-Ranges: ").Append(ar).Append("\r\n");
                string etag = resp.Headers["ETag"];
                if (!string.IsNullOrEmpty(etag)) sb.Append("ETag: ").Append(etag).Append("\r\n");
                string lm = resp.Headers["Last-Modified"];
                if (!string.IsNullOrEmpty(lm)) sb.Append("Last-Modified: ").Append(lm).Append("\r\n");
                string cc = resp.Headers["Cache-Control"];
                if (!string.IsNullOrEmpty(cc))
                {
                    sb.Append("Cache-Control: ").Append(cc).Append("\r\n");
                }
                else if (resp.StatusCode == HttpStatusCode.OK && method.Equals("GET", StringComparison.OrdinalIgnoreCase))
                {
                    // CDN asset paths are version-hashed: cache hard so map
                    // navigation stops re-fetching every sprite every time.
                    sb.Append("Cache-Control: public, max-age=604800, immutable\r\n");
                }

                var body = new MemoryStream(
                    resp.ContentLength > 0 && resp.ContentLength < (64L << 20) ? (int)resp.ContentLength : 0);
                bool wantBody = method.Equals("GET", StringComparison.OrdinalIgnoreCase) &&
                                resp.StatusCode != HttpStatusCode.NoContent &&
                                resp.StatusCode != HttpStatusCode.NotModified;
                if (wantBody)
                {
                    byte[] buf;
                    if (!CdnCopyBufferPool.TryDequeue(out buf)) buf = new byte[65536];
                    try
                    {
                        using (Stream rs = resp.GetResponseStream())
                        {
                            if (rs != null)
                            {
                                int n;
                                while ((n = rs.Read(buf, 0, buf.Length)) > 0) body.Write(buf, 0, n);
                            }
                        }
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] CdnRepairService: " + ex.Message); }
                    finally
                    {
                        if (CdnCopyBufferPool.Count < 32) CdnCopyBufferPool.Enqueue(buf);
                    }
                }
                if (resp.StatusCode != HttpStatusCode.NotModified)
                {
                    sb.Append("Content-Length: ").Append(body.Length).Append("\r\n");
                }

                return new CdnFetchResult
                {
                    Status = (int)resp.StatusCode,
                    Reason = string.IsNullOrEmpty(resp.StatusDescription) ? "OK" : resp.StatusDescription,
                    Body = body,
                    Headers = sb.ToString()
                };
            }
        }

        private static CdnFetchResult SimpleCdnResult(int status, string reason, string corsBase)
        {
            return new CdnFetchResult
            {
                Status = status,
                Reason = reason,
                Body = new MemoryStream(new byte[0]),
                // A failed fetch still has to answer the origin the page sent, or the page cannot
                // read the error and reports status 0 instead of the status we chose.
                Headers = (string.IsNullOrEmpty(corsBase)
                            ? "Access-Control-Allow-Origin: *\r\n" : corsBase) + "Content-Length: 0\r\n"
            };
        }
    }
}
