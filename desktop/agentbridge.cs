using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.IO;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using DofusFarm.Contracts;
using DofusFarm.Json;
using DofusFarm.UI;

namespace DofusFarm.Engine
{
    // Loopback HTTP bridge for the Python agent (dofus-network/agent).
    //
    //   POST /directive  {"id","ts","directive","tool","args","source","target_instance"?}
    //   GET  /agent/health
    //   GET  /v1/state|state/full|fight|map|inventory|chat|errors|instances
    //        (?instance=/?slot=/?limit=) -- read-only views synthesized onto
    //        the same directive machinery; POST /directive stays the write path.
    //
    // The payload is forwarded verbatim to the injected client script as
    // window.__agentDirective(<payload>) and the client's JSON string result is
    // returned. Implemented on a raw TcpListener on purpose: HttpListener on
    // the bridge URL needs an http.sys URL ACL (netsh http add urlacl,
    // admin) for a standard user account, a plain socket does not.
    /// <summary>
    /// Minimal surface AgentDirectiveBridge needs to target and execute scripts on
    /// client instances. Implemented by WebView2Backend (Windows) and Linux backends.
    /// </summary>
    public interface IAgentBridgeHost
    {
        ICollection<string> GetActiveInstanceIds();
        Task<string> ExecuteAgentScriptAsync(string instanceId, string script, int timeoutMs);
    }

    public class AgentDirectiveBridge : IDisposable
    {
        private readonly IAgentBridgeHost _backend;
        private readonly Func<int, string> _instanceBySlot;
        private readonly Action<string> _log;
        private int _port;
        private TcpListener _listener;
        private Thread _thread;
        private volatile bool _running;
        private bool _portPublished;
        private const int MaxConcurrentRequests = 512;
        private readonly SemaphoreSlim _requestSlots = new SemaphoreSlim(
            MaxConcurrentRequests, MaxConcurrentRequests);

        // Ports to try, in order. A single fixed port is a single point of failure:
        // if anything on the machine is holding the primary bridge port — a leaked listening socket owned
        // by System is the case that actually happened — the bridge dies silently, the
        // app keeps running with no bridge, and every directive fails while the UI
        // looks normal. Falling through to the next port costs nothing and turns a
        // dead session into a working one.
        private static readonly int[] CANDIDATE_PORTS = GetCandidatePorts();
        private static int[] GetCandidatePorts()
        {
            string envPorts = Environment.GetEnvironmentVariable("DOFUS_BRIDGE_PORTS");
            if (!string.IsNullOrEmpty(envPorts))
            {
                var list = new List<int>();
                foreach (string s in envPorts.Split(','))
                {
                    int p;
                    if (int.TryParse(s.Trim(), out p) && p > 0 && p <= 65535 && !list.Contains(p))
                        list.Add(p);
                }
                if (list.Count > 0) return list.ToArray();
            }
            int baseP = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_BRIDGE_BASE_PORT") ?? "", out var _bp) && _bp > 0 ? _bp : (8800 + 93);
            if (baseP > 65535) baseP = 8893;
            var candidates = new List<int>();
            for (int offset = 0; offset < 7 && baseP + offset <= 65535; offset++)
                candidates.Add(baseP + offset);
            return candidates.ToArray();
        }

        public static int DefaultPort
        {
            get
            {
                int[] candidates = GetCandidatePorts();
                return candidates.Length > 0 ? candidates[0] : 8893;
            }
        }

        public AgentDirectiveBridge(IAgentBridgeHost backend, Func<int, string> instanceBySlot,
            Action<string> log, int port = 0)
        {
            _backend = backend;
            _instanceBySlot = instanceBySlot;
            _log = log;
            _port = port > 0 ? port : DefaultPort;
        }

        public bool IsRunning { get { return _running; } }

        /// <summary>The port actually bound, which is not necessarily the one asked for.</summary>
        public int Port { get { return _port; } }

        /// <summary>Where the chosen port is published for the Python agent to read.</summary>
        public static string PortFile
        {
            get
            {
                return Path.Combine(PlatformPaths.AppDataRoot, "bridge_port.txt");
            }
        }

        public void Start()
        {
            if (_running) return;
            string firstError = null;
            int firstPort = _port;
            var candidates = new List<int>();
            foreach (int p in CANDIDATE_PORTS) candidates.Add(p);
            if (!candidates.Contains(_port)) candidates.Insert(0, _port);

            foreach (int port in candidates)
            {
                TcpListener listener = null;
                bool published = false;
                try
                {
                    listener = new TcpListener(IPAddress.Loopback, port);
                    listener.Start();
                    _listener = listener;
                    _port = port;
                    if (!PublishPort())
                    {
                        listener.Stop();
                        _listener = null;
                        _thread = null;
                        _running = false;
                        Log("[AGENT] directive bridge stopped because its actual port could not be published");
                        return;
                    }
                    published = true;
                    _running = true;
                    _thread = new Thread(Loop);
                    _thread.IsBackground = true;
                    _thread.Name = "AgentDirectiveBridge";
                    _thread.Start();
                    if (firstError == null)
                        Log("[AGENT] directive bridge listening on http://127.0.0.1:" + _port + "/directive");
                    else
                        Log("[AGENT] directive bridge listening on http://127.0.0.1:" + _port
                            + "/directive (port " + firstPort + " was unavailable: " + firstError + ")");
                    return;
                }
                catch (Exception ex)
                {
                    _running = false;
                    try { if (listener != null) listener.Stop(); } catch (Exception stopEx) { Debug.WriteLine("[WARN] AgentBridge.StopListener: " + stopEx.Message); }
                    if (ReferenceEquals(_listener, listener)) _listener = null;
                    _thread = null;
                    if (published) UnpublishPort();
                    if (firstError == null) firstError = ex.Message;
                }
            }

            // Last resort: let the OS pick. A fixed port (or even a fixed list) is a
            // single point of failure, and the failure is invisible — the app keeps
            // running and every directive dies. Port 0 always binds, and the chosen
            // port is published, so the agent follows it instead of assuming.
            TcpListener osListener = null;
            bool osPortPublished = false;
            try
            {
                osListener = new TcpListener(IPAddress.Loopback, 0);
                osListener.Start();
                _listener = osListener;
                _port = ((IPEndPoint)osListener.LocalEndpoint).Port;
                if (!PublishPort())
                {
                    osListener.Stop();
                    _listener = null;
                    _thread = null;
                    _running = false;
                    Log("[AGENT] directive bridge failed: could not publish its OS-assigned port");
                    return;
                }
                osPortPublished = true;
                _running = true;
                _thread = new Thread(Loop);
                _thread.IsBackground = true;
                _thread.Name = "AgentDirectiveBridge";
                _thread.Start();
                Log("[AGENT] directive bridge listening on http://127.0.0.1:" + _port
                    + "/directive (OS-assigned; " + string.Join(", ", candidates)
                    + " were unavailable: " + firstError + ")");
                return;
            }
            catch (Exception ex)
            {
                _running = false;
                try { if (osListener != null) osListener.Stop(); } catch (Exception stopEx) { Debug.WriteLine("[WARN] AgentBridge.StopOsListener: " + stopEx.Message); }
                if (ReferenceEquals(_listener, osListener)) _listener = null;
                _thread = null;
                if (osPortPublished) UnpublishPort();
                firstError = firstError + "; OS-assigned also failed: " + ex.Message;
            }

            _running = false;
            Log("[AGENT] directive bridge failed to start on every port "
                + string.Join(", ", candidates) + " and on an OS-assigned port: " + firstError
                + " — the agent cannot send directives until this is resolved");
        }

        private bool PublishPort()
        {
            try
            {
                string path = PortFile;
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                string temp = path + ".tmp";
                try
                {
                    File.WriteAllText(temp, _port.ToString(CultureInfo.InvariantCulture), Encoding.ASCII);
                    File.Move(temp, path, true);
                }
                finally
                {
                    try { if (File.Exists(temp)) File.Delete(temp); }
                    catch (Exception ex) { Debug.WriteLine("[WARN] AgentBridge.PublishPort cleanup: " + ex.Message); }
                }
                _portPublished = true;
                return true;
            }
            catch (Exception ex)
            {
                Log("[AGENT] could not publish the bridge port: " + ex.Message);
                return false;
            }
        }

        private void UnpublishPort()
        {
            if (!_portPublished) return;
            try
            {
                string path = PortFile;
                if (File.Exists(path)
                    && string.Equals(File.ReadAllText(path).Trim(),
                        _port.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal))
                    File.Delete(path);
                _portPublished = false;
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] AgentBridge.UnpublishPort: " + ex.Message); }
        }

        private void Loop()
        {
            while (_running)
            {
                TcpClient client = null;
                try
                {
                    client = _listener.AcceptTcpClient();
                }
                catch
                {
                    if (!_running) return;
                    continue;
                }
                // Bound accepted work as well as handler execution. Without this,
                // a burst of stalled loopback requests can queue an unbounded number
                // of sockets while the UI bridge appears alive but stops serving.
                if (!_requestSlots.Wait(0))
                {
                    client.Dispose();
                    continue;
                }
                bool queued = ThreadPool.QueueUserWorkItem(delegate(object state)
                {
                    TcpClient accepted = (TcpClient)state;
                    UiDispatcher.Instance.Guard("AgentDirectiveBridge.Handle",
                        delegate { return HandleAndReleaseAsync(accepted); });
                }, client);
                if (!queued)
                {
                    client.Dispose();
                    _requestSlots.Release();
                }
            }
        }

        private async Task HandleAndReleaseAsync(TcpClient client)
        {
            try { await HandleAsync(client).ConfigureAwait(false); }
            finally { _requestSlots.Release(); }
        }

        private async Task HandleAsync(TcpClient client)
        {
            using (client)
            using (NetworkStream stream = client.GetStream())
            {
                client.ReceiveTimeout = 10000;
                string requestLine, body;
                Dictionary<string, string> headers;
                if (!ReadRequest(stream, out requestLine, out headers, out body))
                {
                    WriteResponse(stream, 400, "{\"ok\":false,\"error\":\"malformed request\"}");
                    return;
                }

                // A page on any origin can open a TCP socket to 127.0.0.1 and
                // send a request; the browser only hides the *response* unless
                // CORS allows it. The token is what actually stops the request
                // from reaching a client window. Host/Origin checks are the
                // second lock (DNS rebinding sends the attacker's name here).
                if (!HostAllowed(headers))
                {
                    WriteResponse(stream, 403, "{\"ok\":false,\"error\":\"forbidden host\"}");
                    return;
                }
                if (!OriginAllowed(headers))
                {
                    WriteResponse(stream, 403, "{\"ok\":false,\"error\":\"forbidden origin\"}");
                    return;
                }
                if (!TokenMatches(Header(headers, "Authorization")))
                {
                    WriteResponse(stream, 401, "{\"ok\":false,\"error\":\"unauthorized\"}");
                    return;
                }

                string[] parts = requestLine.Split(' ');
                string method = parts.Length > 0 ? parts[0].ToUpperInvariant() : "";
                string path = parts.Length > 1 ? parts[1] : "/";
                int queryAt = path.IndexOf('?');
                string route = queryAt >= 0 ? path.Substring(0, queryAt) : path;
                string queryString = queryAt >= 0 ? path.Substring(queryAt + 1) : "";

                if (method == "GET" && route.Equals("/agent/health", StringComparison.OrdinalIgnoreCase))
                {
                    WriteResponse(stream, 200, HealthJson());
                    return;
                }
                // Read-only REST views. The host/origin/token guards above run
                // before routing, so these inherit them unchanged. Each route
                // synthesizes a directive envelope and reuses the same target
                // resolution and per-instance runner as POST /directive;
                // /v1/instances is answered host-side with no page call.
                if (method == "GET" && route.Equals("/v1/instances", StringComparison.OrdinalIgnoreCase))
                {
                    WriteResponse(stream, 200, InstancesJson());
                    return;
                }
                string v1Tool;
                bool v1ErrorsOnly;
                if (method == "GET" && TryV1Tool(route, out v1Tool, out v1ErrorsOnly))
                {
                    Dictionary<string, string> queryParams = ParseQueryString(queryString);
                    string v1Target = "";
                    string qInstance;
                    if (queryParams.TryGetValue("instance", out qInstance))
                        v1Target = qInstance ?? "";
                    int v1Slot = -1;
                    string qSlot;
                    if (queryParams.TryGetValue("slot", out qSlot) && !string.IsNullOrEmpty(qSlot))
                    {
                        int parsedSlot;
                        if (!int.TryParse(qSlot, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsedSlot)
                            || parsedSlot < 0)
                        {
                            WriteResponse(stream, 400, "{\"ok\":false,\"error\":\"invalid slot query parameter\"}");
                            return;
                        }
                        v1Slot = parsedSlot;
                    }
                    var v1Args = new Dictionary<string, object>();
                    string qLimit;
                    long parsedLimit;
                    if (queryParams.TryGetValue("limit", out qLimit)
                        && long.TryParse(qLimit, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsedLimit)
                        && parsedLimit > 0)
                        v1Args["limit"] = parsedLimit;
                    string v1Id = "v1-" + Guid.NewGuid().ToString("N");
                    string v1Body = BuildV1Envelope(v1Id, v1Tool, v1Target, v1Slot, v1Args);
                    if (v1ErrorsOnly)
                    {
                        await DispatchErrorsAsync(stream, v1Id, v1Body, v1Tool, v1Target, v1Slot).ConfigureAwait(false);
                    }
                    else
                    {
                        await DispatchDirectiveAsync(stream, v1Id, v1Body, v1Tool, v1Target, v1Slot).ConfigureAwait(false);
                    }
                    return;
                }
                if (!(method == "POST" && route.Equals("/directive", StringComparison.OrdinalIgnoreCase)))
                {
                    WriteResponse(stream, 404, "{\"ok\":false,\"error\":\"unknown route\"}");
                    return;
                }
                // JSON content type forces a CORS preflight in a browser, so a
                // drive-by form/text request cannot even reach the handler.
                string ctype = Header(headers, "Content-Type");
                int semi = ctype.IndexOf(';');
                if (semi >= 0) ctype = ctype.Substring(0, semi);
                if (!string.Equals(ctype.Trim(), "application/json", StringComparison.OrdinalIgnoreCase))
                {
                    WriteResponse(stream, 415, "{\"ok\":false,\"error\":\"Content-Type must be application/json\"}");
                    return;
                }

                // Parse the envelope once, structurally, against the canonical
                // schema. The old ExtractJsonString regexed the whole body, so a
                // tool argument named "id" or "tool" could be returned as the
                // envelope's own field -- a directive answered under another
                // window's name with a success envelope around it.
                BridgeDirective envelope;
                List<string> parseErrors;
                if (!BridgeDirective.TryParse(body, out envelope, out parseErrors))
                {
                    WriteResponse(stream, 400, FailureJson("",
                        "invalid directive: " + string.Join("; ", parseErrors.ToArray())));
                    return;
                }

                string id = envelope.Id ?? "";
                string tool = envelope.Tool ?? "";
                string directive = envelope.Directive ?? "";
                string target = envelope.TargetInstance ?? "";
                int slot = envelope.TargetSlot.HasValue ? (int)envelope.TargetSlot.Value : -1;

                string label = string.IsNullOrEmpty(tool) ? directive : tool;
                await DispatchDirectiveAsync(stream, id, body, label, target, slot).ConfigureAwait(false);
            }
        }

        // -- directive dispatch (shared by POST /directive and GET /v1/*) -----------

        /// <summary>
        /// Resolve targets for an already-parsed (or synthesized) envelope and
        /// run it: one instance answers directly, several fan out concurrently
        /// and every answer is returned in order. This is the verbatim dispatch
        /// POST /directive always used; the GET routes arrive here with a
        /// synthesized envelope body instead of a request body.
        /// </summary>
        private async Task DispatchDirectiveAsync(NetworkStream stream, string id, string body,
            string label, string target, int slot)
        {
            List<string> targets = ResolveTargets(target, slot);
            if (targets.Count == 0)
            {
                WriteResponse(stream, 200, FailureJson(id, "no client instance is running (start one in DofusFarm first)"));
                return;
            }

            if (targets.Count == 1)
            {
                WriteResponse(stream, 200,
                    await RunOneAsync(id, body, label, targets[0],
                        string.IsNullOrEmpty(target) && slot < 1).ConfigureAwait(false));
                return;
            }

            // Several instances were addressed. Each page answers with its own
            // envelope and the caller gets them all, in order: one client being
            // down or slow must not erase the answers of the others, and a
            // "success" that only reached the first window would be a lie.
            // Dispatched concurrently across slots so one slow or hung WebView2
            // does not block the other slots behind it.
            var answers = new List<string>(targets.Count);
            var tasks = new Task<string>[targets.Count];
            for (int i = 0; i < targets.Count; i++)
            {
                string one = targets[i];
                tasks[i] = Task.Run(() => RunOneAsync(id, body, label, one, false));
            }
            string[] results = await Task.WhenAll(tasks).ConfigureAwait(false);
            for (int i = 0; i < results.Length; i++) answers.Add(results[i]);

            WriteResponse(stream, 200, "{\"ok\":true,\"id\":" + JsonQuote(id)
                + ",\"targets\":" + JsonQuote(string.Join(",", targets.ToArray()))
                + ",\"results\":[" + string.Join(",", answers.ToArray()) + "]}");
            Log("[AGENT] " + label + " -> " + string.Join(",", targets.ToArray())
                + " (fanned out to " + targets.Count.ToString() + ")");
        }

        /// <summary>
        /// GET /v1/errors: run `state.snapshot` through the same machinery, then
        /// shrink each answer envelope to the snapshot's client_errors + auth
        /// instead of returning the whole snapshot twice over.
        /// </summary>
        private async Task DispatchErrorsAsync(NetworkStream stream, string id, string body,
            string label, string target, int slot)
        {
            List<string> targets = ResolveTargets(target, slot);
            if (targets.Count == 0)
            {
                WriteResponse(stream, 200, FailureJson(id, "no client instance is running (start one in DofusFarm first)"));
                return;
            }

            if (targets.Count == 1)
            {
                string raw = await RunOneAsync(id, body, label, targets[0],
                    string.IsNullOrEmpty(target) && slot < 1).ConfigureAwait(false);
                WriteResponse(stream, 200, ErrorsOnlyJson(raw, id, targets[0]));
                return;
            }

            var answers = new List<string>(targets.Count);
            var tasks = new Task<string>[targets.Count];
            for (int i = 0; i < targets.Count; i++)
            {
                string one = targets[i];
                tasks[i] = Task.Run(() => RunOneAsync(id, body, label, one, false));
            }
            string[] results = await Task.WhenAll(tasks).ConfigureAwait(false);
            for (int i = 0; i < results.Length; i++)
                answers.Add(ErrorsOnlyJson(results[i], id, targets[i]));

            WriteResponse(stream, 200, "{\"ok\":true,\"id\":" + JsonQuote(id)
                + ",\"targets\":" + JsonQuote(string.Join(",", targets.ToArray()))
                + ",\"results\":[" + string.Join(",", answers.ToArray()) + "]}");
            Log("[AGENT] " + label + " -> " + string.Join(",", targets.ToArray())
                + " (fanned out to " + targets.Count.ToString() + ")");
        }

        /// <summary>GET /v1/* route -> directive tool. `/v1/state/full` is
        /// matched before `/v1/state` would matter (exact matches, so order
        /// between them is only for the reader).</summary>
        private static bool TryV1Tool(string route, out string tool, out bool errorsOnly)
        {
            errorsOnly = false;
            if (route.Equals("/v1/state", StringComparison.OrdinalIgnoreCase)) { tool = "state.snapshot"; return true; }
            if (route.Equals("/v1/state/full", StringComparison.OrdinalIgnoreCase)) { tool = "state.full"; return true; }
            if (route.Equals("/v1/fight", StringComparison.OrdinalIgnoreCase)) { tool = "fight.state"; return true; }
            if (route.Equals("/v1/map", StringComparison.OrdinalIgnoreCase)) { tool = "debug.map"; return true; }
            if (route.Equals("/v1/inventory", StringComparison.OrdinalIgnoreCase)) { tool = "inv.list"; return true; }
            if (route.Equals("/v1/chat", StringComparison.OrdinalIgnoreCase)) { tool = "chat.recent"; return true; }
            if (route.Equals("/v1/errors", StringComparison.OrdinalIgnoreCase)) { tool = "state.snapshot"; errorsOnly = true; return true; }
            tool = null;
            return false;
        }

        /// <summary>Synthesized bridge_directive envelope for a GET route.
        /// Absent optionals stay absent, exactly as a POST body may omit them;
        /// `slot` is present only when the caller sent ?slot=.</summary>
        private static string BuildV1Envelope(string id, string tool, string target, int slot,
            Dictionary<string, object> args)
        {
            var envelope = new Dictionary<string, object>();
            envelope["id"] = id;
            envelope["tool"] = tool;
            envelope["args"] = args ?? new Dictionary<string, object>();
            envelope["source"] = "bridge:v1";
            if (!string.IsNullOrEmpty(target)) envelope["target_instance"] = target;
            if (slot >= 0) envelope["target_slot"] = (long)slot;
            return JsonText.Serialize(envelope);
        }

        private static Dictionary<string, string> ParseQueryString(string query)
        {
            var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (string.IsNullOrEmpty(query)) return map;
            foreach (string part in query.Split('&'))
            {
                if (part.Length == 0) continue;
                int eq = part.IndexOf('=');
                string key = eq >= 0 ? part.Substring(0, eq) : part;
                string value = eq >= 0 ? part.Substring(eq + 1) : "";
                try { key = Uri.UnescapeDataString(key); } catch { }
                try { value = Uri.UnescapeDataString(value); } catch { }
                map[key] = value;
            }
            return map;
        }

        private string InstancesJson()
        {
            var ids = new List<string>();
            try
            {
                if (_backend != null)
                {
                    foreach (string active in _backend.GetActiveInstanceIds())
                        if (!string.IsNullOrEmpty(active)) ids.Add(active);
                }
            }
            catch (Exception ex) { _log?.Invoke("[WARN] AgentBridge.InstancesJson: " + ex.Message); }
            var quoted = new List<string>();
            foreach (string one in ids) quoted.Add(JsonQuote(one));
            return "{\"ok\":true,\"instances\":[" + string.Join(",", quoted.ToArray())
                + "],\"count\":" + ids.Count.ToString(CultureInfo.InvariantCulture) + "}";
        }

        /// <summary>Shrink a state.snapshot answer envelope to
        /// {client_errors, auth}. Failure envelopes (no snapshot anywhere in
        /// them) pass through untouched. client_errors is [] -- not absent --
        /// when the snapshot carried none, so an errors reader never has to
        /// guess whether "no key" means "no errors" or "no snapshot".</summary>
        private static string ErrorsOnlyJson(string envelopeJson, string fallbackId, string fallbackTarget)
        {
            try
            {
                Dictionary<string, object> env = JsonText.TryParseObject(envelopeJson);
                if (env == null) return envelopeJson;
                Dictionary<string, object> snapshot = JsonText.Object(env, "snapshot");
                Dictionary<string, object> result = JsonText.Object(env, "result");
                if (snapshot == null && result != null)
                    snapshot = JsonText.Object(result, "data");
                if (snapshot == null) return envelopeJson;

                object clientErrors;
                if (!snapshot.TryGetValue("client_errors", out clientErrors) || clientErrors == null)
                    clientErrors = new List<object>();
                object auth;
                if (!snapshot.TryGetValue("auth", out auth)) auth = null;

                var data = new Dictionary<string, object>();
                data["client_errors"] = clientErrors;
                data["auth"] = auth;

                Dictionary<string, object> newResult;
                if (result != null)
                {
                    newResult = new Dictionary<string, object>(result);
                    newResult["data"] = data;
                }
                else
                {
                    newResult = new Dictionary<string, object>();
                    newResult["ok"] = true;
                    newResult["data"] = data;
                    newResult["error"] = null;
                }

                var outEnv = new Dictionary<string, object>();
                object okValue;
                outEnv["ok"] = env.TryGetValue("ok", out okValue) ? okValue : (object)true;
                outEnv["id"] = JsonText.String(env, "id", fallbackId) ?? fallbackId;
                outEnv["target"] = JsonText.String(env, "target", fallbackTarget) ?? fallbackTarget;
                outEnv["result"] = newResult;
                return JsonText.Serialize(outEnv);
            }
            catch (Exception ex)
            {
                Debug.WriteLine("[WARN] AgentBridge.ErrorsOnlyJson: " + ex.Message);
                return envelopeJson;
            }
        }

        // -- instance routing ---------------------------------------------------

        /// <summary>
        /// Which client windows a directive is for. `target_instance` may name one id,
        /// a comma-separated list, or `all` for every window that is actually open;
        /// `target_slot` stays the 1-based single-slot form; and neither present means
        /// the first active window, which is what an unaddressed call always meant.
        /// </summary>
        private List<string> ResolveTargets(string target, int slot)
        {
            var list = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrEmpty(target))
            {
                if (target.Trim() == "all")
                {
                    if (_backend != null)
                    {
                        foreach (string active in _backend.GetActiveInstanceIds())
                            if (!string.IsNullOrEmpty(active) && seen.Add(active)) list.Add(active);
                    }
                    return list;
                }
                foreach (string part in target.Split(','))
                {
                    string one = part.Trim();
                    if (one.Length > 0 && seen.Add(one)) list.Add(one);
                }
                return list;
            }
            if (slot >= 1)
            {
                string bySlot = null;
                try { bySlot = _instanceBySlot != null ? _instanceBySlot(slot) : null; }
                catch { bySlot = null; }
                if (!string.IsNullOrEmpty(bySlot)) list.Add(bySlot);
                return list;
            }
            string first = FirstActiveInstance();
            if (!string.IsNullOrEmpty(first)) list.Add(first);
            return list;
        }

        /// <summary>
        /// Run one directive on one instance and return the JSON envelope for it.
        /// Only an unaddressed call may fall back to another active window. A named
        /// instance or slot must never be silently redirected when that window closes.
        /// </summary>
        private async Task<string> RunOneAsync(string id, string body, string label, string target, bool allowFallback)
        {
            ICollection<string> activeIds = _backend != null ? _backend.GetActiveInstanceIds() : null;
            bool exists = activeIds != null && ContainsInstance(activeIds, target);
            if (!exists)
            {
                string fallback = allowFallback ? FirstActiveInstance() : null;
                if (!string.IsNullOrEmpty(fallback))
                {
                    Log("[AGENT] '" + target + "' is not active; using '" + fallback + "'");
                    target = fallback;
                    exists = true;
                }
                else
                {
                    string first = FirstActiveInstance();
                    return FailureJson(id,
                        "instance '" + target + "' is not an active client window"
                        + (string.IsNullOrEmpty(first)
                           ? " (no client window is open - launch an instance in DofusFarm)"
                           : " (active: " + first + ")"));
                }
            }

            string payloadLiteral = string.IsNullOrEmpty(body) ? "{}" : body;
            string combined = "window.__agentDirectiveWithSnapshot ? window.__agentDirectiveWithSnapshot({payload:"
                + payloadLiteral + ",id:" + JsonQuote(id) + ",target:" + JsonQuote(target) + "}) "
                + ": JSON.stringify({ok:false,error:'__agentDirectiveWithSnapshot missing'})";
            bool legacy = false;
            string raw = await _backend.ExecuteAgentScriptAsync(target, combined, 10000).ConfigureAwait(false);
            if (raw == null)
            {
                Log("[AGENT] " + label + " -> " + target + " TIMEOUT");
                return FailureJson(id, "directive '" + label + "' timed out or the client page is not ready");
            }
            string decoded = DecodeJsResult(raw);
            if (decoded.IndexOf("\"error\":\"__agentDirectiveWithSnapshot missing\"",
                    StringComparison.Ordinal) >= 0)
            {
                legacy = true;
                string script = "window.__agentDirective ? window.__agentDirective(" + body + ") "
                    + ": JSON.stringify({ok:false,error:'__agentDirective missing (mobile-disguise.js not loaded in this page)'})";
                raw = await _backend.ExecuteAgentScriptAsync(target, script, 8000).ConfigureAwait(false);
                if (raw == null)
                {
                    Log("[AGENT] " + label + " -> " + target + " TIMEOUT");
                    return FailureJson(id, "directive '" + label + "' timed out or the client page is not ready");
                }
                decoded = DecodeJsResult(raw);
                string snapshotRaw = await _backend.ExecuteAgentScriptAsync(target,
                    "window.__agentSnapshot ? window.__agentSnapshot() : null", 2000).ConfigureAwait(false);
                string snapshot = "null";
                if (snapshotRaw != null)
                {
                    string sdec = DecodeJsResult(snapshotRaw);
                    snapshot = LooksLikeJson(sdec) ? sdec : "null";
                }
                decoded = "{\"ok\":true,\"id\":" + JsonQuote(id) + ",\"target\":" + JsonQuote(target)
                    + ",\"result\":" + (LooksLikeJson(decoded) ? decoded : JsonQuote(decoded))
                    + ",\"snapshot\":" + snapshot + "}";
            }
            Log("[AGENT] " + label + " -> " + target + (legacy ? " ok (legacy two-call path)" : " ok"));
            return decoded;
        }

        private static bool ContainsInstance(ICollection<string> ids, string instanceId)
        {
            foreach (string id in ids)
                if (string.Equals(id, instanceId, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        // -- instance routing ---------------------------------------------------

        private string FirstActiveInstance()
        {
            if (_backend == null) return null;
            try
            {
                foreach (string active in _backend.GetActiveInstanceIds())
                {
                    if (!string.IsNullOrEmpty(active)) return active;
                }
            }
            catch (Exception ex) { _log?.Invoke("[WARN] AgentBridge.FirstActiveInstance: " + ex.Message); }
            return null;
        }

        // ExecuteScriptAsync returns the JSON serialization of the script result.
        // The client bus returns a JSON *string*, so unwrap the outer quotes and
        // unescape one level to get back the payload the client produced.
        private static string DecodeJsResult(string raw)
        {
            if (string.IsNullOrEmpty(raw)) return "{}";
            string trimmed = raw.Trim();
            if (trimmed.Length >= 2 && trimmed[0] == '"' && trimmed[trimmed.Length - 1] == '"')
                trimmed = UnescapeJson(trimmed.Substring(1, trimmed.Length - 2));
            return string.IsNullOrEmpty(trimmed) ? "{}" : trimmed;
        }

        private static bool LooksLikeJson(string text)
        {
            if (string.IsNullOrEmpty(text)) return false;
            string trimmed = text.TrimStart();
            if (trimmed.Length == 0) return false;
            char first = trimmed[0];
            return first == '{' || first == '[';
        }

        // -- minimal HTTP -------------------------------------------------------

        private static bool ReadRequest(NetworkStream stream, out string requestLine,
            out Dictionary<string, string> headers, out string body)
        {
            requestLine = null;
            headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            body = "";
            // Read the header in blocks. This used to read one byte per socket
            // call, so a 300-byte directive header cost 300 loopback reads on
            // every agent request. A block can carry the first body bytes too,
            // so the terminator offset bounds the header text and the remainder
            // is preloaded into the body.
            const int maxHeader = 16384;
            byte[] chunk = new byte[4096];
            MemoryStream received = new MemoryStream(1024);
            int headerEnd = -1;
            while (received.Length < maxHeader)
            {
                int before = (int)received.Length;
                int n;
                try { n = stream.Read(chunk, 0, Math.Min(chunk.Length, maxHeader - before)); }
                catch { return false; }
                if (n <= 0) return false;
                received.Write(chunk, 0, n);
                byte[] arr = received.GetBuffer();
                int len = before + n;
                int scanFrom = Math.Max(0, before - 3);
                for (int i = scanFrom; i + 3 < len; i++)
                {
                    if (arr[i] == 13 && arr[i + 1] == 10
                        && arr[i + 2] == 13 && arr[i + 3] == 10)
                    {
                        headerEnd = i + 4;
                        break;
                    }
                }
                if (headerEnd >= 0) break;
            }
            if (headerEnd < 0) return false;
            byte[] buffer = received.GetBuffer();
            string headerText = Encoding.UTF8.GetString(buffer, 0, headerEnd);
            string[] lines = headerText.Split(new string[] { "\r\n" }, StringSplitOptions.RemoveEmptyEntries);
            if (lines.Length == 0) return false;
            requestLine = lines[0];

            int contentLength = 0;
            bool contentLengthSeen = false;
            for (int i = 1; i < lines.Length; i++)
            {
                int colon = lines[i].IndexOf(':');
                if (colon <= 0) return false;
                string name = lines[i].Substring(0, colon).Trim();
                string value = lines[i].Substring(colon + 1).Trim();
                if (name.Length == 0) return false;
                bool duplicate = headers.ContainsKey(name);
                if (duplicate && IsUniqueSecurityHeader(name)) return false;
                if (!duplicate) headers[name] = value;
                if (string.Equals(name, "Transfer-Encoding", StringComparison.OrdinalIgnoreCase))
                {
                    // This parser intentionally supports only a single, bounded
                    // Content-Length body; accepting chunked framing would read
                    // a different body than the HTTP sender intended.
                    return false;
                }
                if (string.Equals(name, "Content-Length", StringComparison.OrdinalIgnoreCase))
                {
                    if (contentLengthSeen) return false;
                    long parsedLength;
                    if (!long.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out parsedLength)
                        || parsedLength > 1048576) return false;
                    contentLength = (int)parsedLength;
                    contentLengthSeen = true;
                }
            }

            if (contentLength > 0)
            {
                byte[] bodyBuffer = new byte[contentLength];
                int read = Math.Min((int)received.Length - headerEnd, contentLength);
                if (read > 0) Buffer.BlockCopy(buffer, headerEnd, bodyBuffer, 0, read);
                while (read < contentLength)
                {
                    int n = stream.Read(bodyBuffer, read, contentLength - read);
                    if (n <= 0) return false;
                    read += n;
                }
                body = Encoding.UTF8.GetString(bodyBuffer);
            }
            return true;
        }

        private static bool IsUniqueSecurityHeader(string name)
        {
            return string.Equals(name, "Host", StringComparison.OrdinalIgnoreCase)
                || string.Equals(name, "Origin", StringComparison.OrdinalIgnoreCase)
                || string.Equals(name, "Authorization", StringComparison.OrdinalIgnoreCase)
                || string.Equals(name, "Content-Type", StringComparison.OrdinalIgnoreCase)
                || string.Equals(name, "Content-Length", StringComparison.OrdinalIgnoreCase);
        }

        private static string Header(Dictionary<string, string> headers, string name)
        {
            string value;
            return headers.TryGetValue(name, out value) ? value : "";
        }

        /// <summary>Only the loopback name this bridge actually bound may be used.</summary>
        private bool HostAllowed(Dictionary<string, string> headers)
        {
            string host = Header(headers, "Host").Trim();
            if (host.Length == 0) return false;
            string name = host;
            int port = -1;
            if (host[0] == '[')
            {
                int close = host.IndexOf(']');
                if (close > 0)
                {
                    name = host.Substring(1, close - 1);
                    if (close + 1 < host.Length && host[close + 1] == ':')
                        int.TryParse(host.Substring(close + 2), out port);
                }
            }
            else
            {
                int colon = host.LastIndexOf(':');
                if (colon > 0)
                {
                    name = host.Substring(0, colon);
                    int.TryParse(host.Substring(colon + 1), out port);
                }
            }
            if (port != _port) return false;
            return name == "127.0.0.1"
                || name.Equals("localhost", StringComparison.OrdinalIgnoreCase)
                || name == "::1";
        }

        private static bool OriginAllowed(Dictionary<string, string> headers)
        {
            string origin = Header(headers, "Origin").Trim();
            if (origin.Length == 0) return true;
            Uri uri;
            if (!Uri.TryCreate(origin, UriKind.Absolute, out uri)) return false;
            if (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) return false;
            string host = uri.DnsSafeHost.Trim('[', ']');
            return host == "127.0.0.1"
                || host.Equals("localhost", StringComparison.OrdinalIgnoreCase)
                || host == "::1"
                || host.Equals("dofus.local", StringComparison.OrdinalIgnoreCase)
                || host.Equals("dofus.localhost", StringComparison.OrdinalIgnoreCase);
        }

        private static bool TokenMatches(string supplied)
        {
            string secret = LocalSecret.Value;
            if (string.IsNullOrEmpty(secret) || string.IsNullOrEmpty(supplied)) return false;
            string value = supplied.Trim();
            return FixedTimeEquals(value, "Bearer " + secret) || FixedTimeEquals(value, secret);
        }

        /// <summary>Compare through SHA-256 so the time does not reveal the matching prefix.</summary>
        private static bool FixedTimeEquals(string a, string b)
        {
            using (var sha = SHA256.Create())
            {
                byte[] ha = sha.ComputeHash(Encoding.UTF8.GetBytes(a ?? ""));
                byte[] hb = sha.ComputeHash(Encoding.UTF8.GetBytes(b ?? ""));
                int diff = 0;
                for (int i = 0; i < ha.Length; i++) diff |= ha[i] ^ hb[i];
                return diff == 0;
            }
        }

        private static void WriteResponse(NetworkStream stream, int status, string json)
        {
            byte[] payload = Encoding.UTF8.GetBytes(json);
            string header = "HTTP/1.1 " + status + " " + (status == 200 ? "OK" : "Error") + "\r\n"
                + "Content-Type: application/json; charset=utf-8\r\n"
                + "Content-Length: " + payload.Length + "\r\n"
                + "Connection: close\r\n\r\n";
            byte[] headerBytes = Encoding.ASCII.GetBytes(header);
            try
            {
                stream.Write(headerBytes, 0, headerBytes.Length);
                stream.Write(payload, 0, payload.Length);
                stream.Flush();
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] AgentBridge.WriteResponse: " + ex.Message); }
        }

        private string HealthJson()
        {
            int count = 0;
            try { if (_backend != null) count = _backend.GetActiveInstanceIds().Count; }
            catch (Exception ex) { _log?.Invoke("[WARN] AgentBridge.HealthJson: " + ex.Message); }
            // Encoded from the same schema the Python agent validates against, so a
            // field rename cannot leave one side reading a document the other stopped
            // writing.
            BridgeHealth health = new BridgeHealth();
            health.Status = "ok";
            health.Service = "dofus-agent-bridge";
            health.Port = _port;
            health.Instances = count;
            health.Time = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            return health.ToJson();
        }

        private static string FailureJson(string id, string error)
        {
            return "{\"ok\":false,\"id\":" + JsonQuote(id) + ",\"error\":" + JsonQuote(error) + "}";
        }

        // -- minimal JSON helpers (payloads are machine-generated) ---------------

        private static string UnescapeJson(string text)
        {
            if (text.IndexOf('\\') < 0) return text;
            StringBuilder sb = new StringBuilder(text.Length);
            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                if (c != '\\' || i + 1 >= text.Length) { sb.Append(c); continue; }
                i++;
                char esc = text[i];
                if (esc == 'n') sb.Append('\n');
                else if (esc == 'r') sb.Append('\r');
                else if (esc == 't') sb.Append('\t');
                else if (esc == 'b') sb.Append('\b');
                else if (esc == 'f') sb.Append('\f');
                else if (esc == 'u' && i + 4 < text.Length)
                {
                    int code;
                    if (int.TryParse(text.Substring(i + 1, 4), System.Globalization.NumberStyles.HexNumber,
                        System.Globalization.CultureInfo.InvariantCulture, out code))
                    {
                        sb.Append((char)code);
                        i += 4;
                    }
                }
                else sb.Append(esc);
            }
            return sb.ToString();
        }

        private static string JsonQuote(string text) => JsonQuoteUtil.Quote(text, nullAsEmpty: false);

        private void Log(string message)
        {
            if (_log != null)
            {
                try { _log(message); }
                catch (Exception ex) { Console.Error.WriteLine("[WARN] AgentBridge.Log: " + ex.Message); }
            }
        }

        public void Dispose()
        {
            _running = false;
            try { if (_listener != null) _listener.Stop(); }
            catch (Exception ex) { _log?.Invoke("[WARN] AgentBridge.Dispose: " + ex.Message); }
            _listener = null;
            UnpublishPort();
        }
    }
}
