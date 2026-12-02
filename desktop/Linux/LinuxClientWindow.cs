using System;
using System.Collections.Concurrent;
using System.Threading;
using System.Threading.Tasks;
using Photino.NET;

namespace DofusFarm.Engine
{
    public class LinuxClientWindow : IDisposable
    {
        private readonly ClientLaunchOptions _options;
        private readonly Action<string> _log;
        private PhotinoWindow _window;
        private Thread _thread;
        private volatile bool _ready;
        private volatile bool _closed;
        private int _evalSeq;
        private readonly ConcurrentDictionary<int, TaskCompletionSource<string>> _pendingEvals = new ConcurrentDictionary<int, TaskCompletionSource<string>>();

        public string InstanceId { get { return _options.InstanceId; } }
        public bool IsReady { get { return _ready && !_closed; } }
        public event Action<string, string> OnAiRequest; // (instanceId, action)
        public event Action<string> OnClosed;
        public event Action<string, string> OnLog; // (instanceId, msg)

        public LinuxClientWindow(ClientLaunchOptions options, Action<string> log)
        {
            _options = options;
            _log = log;
        }

        public void Start()
        {
            _thread = new Thread(ThreadMain);
            _thread.IsBackground = true;
            _thread.Name = "Photino-" + (_options.InstanceId ?? "client");
            _thread.Start();
        }

        private void ThreadMain()
        {
            try
            {
                string title = string.IsNullOrEmpty(_options.DisplayName) ? (_options.InstanceId ?? "Dofus") : _options.DisplayName;
                _window = new PhotinoWindow()
                    .SetTitle(title)
                    .SetUseOsDefaultSize(false)
                    .SetSize(1280, 720)
                    .SetResizable(true)
                    .SetLogVerbosity(0);

                try { _window.SetDevToolsEnabled(true); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.SetDevToolsEnabled error: {ex.Message}"); }
                try { _window.Center(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.Center error: {ex.Message}"); }

                _window.RegisterWebMessageReceivedHandler(OnWebMessage);

                _window.RegisterWindowClosingHandler((sender, args) =>
                {
                    _closed = true;
                    _ready = false;
                    try { OnClosed?.Invoke(_options.InstanceId); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.OnClosed error: {ex.Message}"); }
                    return false;
                });

                string url = BuildEntryUrl();
                Log("Loading " + url);
                _window.Load(url);

                // Maximize after load for proper canvas sizing on Linux.
                try { _window.SetMaximized(true); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.SetMaximized error: {ex.Message}"); }

                _ready = true;
                _window.WaitForClose();
            }
            catch (Exception ex)
            {
                Log("Photino window error: " + ex.ToString());
            }
            finally
            {
                _closed = true;
                _ready = false;
                foreach (var kv in _pendingEvals) kv.Value.TrySetResult(null);
                _pendingEvals.Clear();
            }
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
            // Ensure agent=1 and hostshim=1 for bridge parity
            string sep = baseUrl.Contains("?") ? "&" : "?";
            if (baseUrl.IndexOf("agent=", StringComparison.OrdinalIgnoreCase) < 0)
                baseUrl += sep + "agent=1";
            if (baseUrl.IndexOf("hostshim=", StringComparison.OrdinalIgnoreCase) < 0)
                baseUrl += "&hostshim=1";
            if (baseUrl.IndexOf("instance=", StringComparison.OrdinalIgnoreCase) < 0 && !string.IsNullOrEmpty(_options.InstanceId))
                baseUrl += "&instance=" + Uri.EscapeDataString(_options.InstanceId);
            return baseUrl;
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

                if (message.Contains("\"type\":\"CONSOLE_LOG\"")) return; // noisy

                // Forward other messages as log for visibility
                if (message.Length < 500 && (message.Contains("\"type\"")))
                {
                    Log("msg: " + message);
                }
            }
            catch (Exception ex)
            {
                Log("WebMessage error: " + ex.Message);
            }
        }

        public virtual Task<string> ExecuteScriptAsync(string script, int timeoutMs)
        {
            if (_window == null || _closed) return Task.FromResult<string>(null);
            int id = Interlocked.Increment(ref _evalSeq);
            var tcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            _pendingEvals[id] = tcs;

            try
            {
                // Send eval request through the shim injected by linux-web-server.js
                string payload = "{\"__hostEval\":" + id + ",\"script\":" + JsonQuote(script) + "}";
                _window.SendWebMessage(payload);
            }
            catch (Exception ex)
            {
                _pendingEvals.TryRemove(id, out _);
                tcs.TrySetResult("{\"ok\":false,\"error\":" + JsonQuote(ex.Message) + "}");
                return tcs.Task;
            }

            var delay = Task.Delay(timeoutMs).ContinueWith(_ =>
            {
                if (_pendingEvals.TryRemove(id, out var pending))
                    pending.TrySetResult(null);
            });
            return tcs.Task;
        }

        public void SendState(string script)
        {
            if (_window == null || _closed) return;
            try
            {
                // Send as eval request to execute in page context
                int id = Interlocked.Increment(ref _evalSeq);
                string payload = "{\"__hostEval\":" + id + ",\"script\":" + JsonQuote(script) + "}";
                _window.SendWebMessage(payload);
                // We don't care about the result; clean up after a short delay
                var tcs = new TaskCompletionSource<string>();
                _pendingEvals[id] = tcs;
                tcs.Task.ContinueWith(_ => _pendingEvals.TryRemove(id, out TaskCompletionSource<string> dummy));
                Task.Delay(2000).ContinueWith(_ => tcs.TrySetResult(null));
            }
            catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.SendWebMessage error: {ex.Message}"); }
        }

        public void Close()
        {
            try
            {
                if (_window != null && !_closed)
                {
                    _window.Invoke(() => { try { _window.Close(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.InvokeClose error: {ex.Message}"); } });
                }
            }
            catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.Close error: {ex.Message}"); }
        }

        public void SetMaximized(bool maximized)
        {
            try { if (_window != null && !_closed) _window.Invoke(() => { try { _window.SetMaximized(maximized); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.SetMaximizedInvoke error: {ex.Message}"); } }); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.SetMaximized error: {ex.Message}"); }
        }

        private void Log(string msg)
        {
            string line = "[" + (_options.InstanceId ?? "?") + "] " + msg;
            try { _log?.Invoke(line); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.Log _log error: {ex.Message}"); }
            try { OnLog?.Invoke(_options.InstanceId, line); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxClientWindow.Log OnLog error: {ex.Message}"); }
        }

        private static string JsonQuote(string s)
        {
            if (s == null) return "null";
            var sb = new System.Text.StringBuilder(s.Length + 2);
            sb.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) sb.AppendFormat("\\u{0:x4}", (int)c);
                        else sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
            return sb.ToString();
        }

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
