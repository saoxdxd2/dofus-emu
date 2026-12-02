#if WINDOWS || LINUX
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using DofusFarm.Engine;
using DofusFarm.Native;
using DofusFarm.UI;
using Photino.NET;

namespace DofusFarm
{
    /// <summary>Shared Photino Control Center for Windows and Linux.</summary>
    ///
    /// One HTML/CSS/JS dashboard, one C# backend, both platforms. The window talks to
    /// FarmEngine, ProxySupervisor, FarmWatchdog and AgentDirectiveBridge over web
    /// messages; the HTML is identical on Windows (WebView2) and Linux (WebKitGTK).
    public static class ControlCenter
    {
        private static PhotinoWindow _window;
        private static IClientBackend _backend;
        private static FarmEngine _engine;
        private static ProxySupervisor _proxy;
        private static FarmWatchdog _watchdog;
        private static AgentDirectiveBridge _bridge;
        private static CancellationTokenSource _cts;

        /// <summary>Builds and runs the shared Control Center window. Blocks until closed.</summary>
        public static int Run(string[] args, string repoRoot,
            IClientBackend backend, FarmEngine engine,
            ProxySupervisor proxy, FarmWatchdog watchdog, AgentDirectiveBridge bridge)
        {
            _backend = backend;
            _engine = engine;
            _proxy = proxy;
            _watchdog = watchdog;
            _bridge = bridge;
            _cts = new CancellationTokenSource();

            int webPort = GetIntEnv(args, "DOFUS_WEB_PORT", 8765);
            string html = BuildControlCenterHtml(webPort);

            // Serve the dashboard via a local HTTP listener so Photino gets a
            // proper http:// startup URL (data: and file:// are rejected on Linux).
            int dashPort = 0;
            var listener = new HttpListener();
            for (int p = 18765; p < 18865; p++)
            {
                try
                {
                    listener.Prefixes.Add("http://127.0.0.1:" + p + "/");
                    listener.Start();
                    dashPort = p;
                    break;
                }
                catch (Exception ex) { Console.WriteLine($"[WARN] ControlCenter Prefixes.Clear error: {ex.Message}"); listener.Prefixes.Clear(); }
            }
            if (dashPort == 0)
                throw new Exception("Could not bind a local port for the Control Center dashboard.");

            var dashCts = new CancellationTokenSource();
            Task.Run(async () =>
            {
                while (!dashCts.IsCancellationRequested)
                {
                    try
                    {
                        var ctx = await listener.GetContextAsync();
                        var buf = Encoding.UTF8.GetBytes(html);
                        ctx.Response.ContentType = "text/html; charset=utf-8";
                        ctx.Response.ContentLength64 = buf.Length;
                        await ctx.Response.OutputStream.WriteAsync(buf, 0, buf.Length);
                        ctx.Response.OutputStream.Close();
                    }
                    catch (Exception ex) { Console.WriteLine($"[WARN] ControlCenter HTTP handler error: {ex.Message}"); }
                }
            }, dashCts.Token);

            string dashUrl = "http://127.0.0.1:" + dashPort + "/";

            _window = new PhotinoWindow()
                .SetTitle("Dofus Farm — Control Center")
                .SetUseOsDefaultSize(false)
                .SetSize(1000, 700)
                .SetResizable(true)
                .SetLogVerbosity(0)
                .Load(dashUrl);

            _window.RegisterWebMessageReceivedHandler((sender, message) =>
            {
                try { HandleMessage(message); }
                catch (Exception ex) { Console.WriteLine("[CONTROL-CENTER] " + ex.Message); }
            });

            _window.RegisterWindowClosingHandler((sender, args) => { _window = null; return false; });

            try { _window.SetMaximized(true); } catch (Exception ex) { Debug.WriteLine("[WARN] ControlCenter SetMaximized: " + ex.Message); }

            Console.WriteLine("[DofusFarm] Control Center on " + dashUrl);
            _window.WaitForClose();
            try { dashCts.Cancel(); } catch (Exception ex) { Console.WriteLine($"[WARN] ControlCenter Cancel error: {ex.Message}"); }
            try { listener.Stop(); listener.Close(); } catch (Exception ex) { Console.WriteLine($"[WARN] ControlCenter Stop/Close error: {ex.Message}"); }
            return 0;
        }

        private static void HandleMessage(string message)
        {
            if (string.IsNullOrEmpty(message)) return;
            var parts = message.Split('|');
            if (parts.Length < 2) return;

            string action = parts[0];
            string instanceId = parts[1];

            switch (action)
            {
                case "start":
                    StartInstance(instanceId);
                    break;
                case "stop":
                    _backend.Stop(instanceId);
                    break;
                case "refresh":
                    _proxy?.ForceRefresh();
                    break;
                default:
                    Console.WriteLine("[CONTROL-CENTER] unknown action: " + action);
                    break;
            }
        }

        private static void StartInstance(string instanceId)
        {
            if (_backend.GetState(instanceId) == ClientInstanceState.Running) return;
            int webPort = GetIntEnv(null, "DOFUS_WEB_PORT", 8765);
            var opts = new ClientLaunchOptions
            {
                InstanceId = instanceId,
                DisplayName = instanceId,
                EntryUrl = "http://127.0.0.1:" + webPort + "/standalone.html?agent=1&hostshim=1&instance=" +
                    Uri.EscapeDataString(instanceId),
            };
            _backend.Start(opts);
        }

        private static string BuildControlCenterHtml(int webPort)
        {
            return "<!DOCTYPE html><html><head><meta charset='utf-8'>" +
            "<title>Dofus Farm — Control Center</title>" +
            "<style>" +
            "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#1a1a1a;color:#eee}" +
            ".bar{background:#2a2a2a;padding:12px 16px;border-bottom:1px solid #333;display:flex;align-items:center;gap:16px}" +
            "h1{margin:0;font-size:18px;font-weight:600}" +
            ".pill{font-size:11px;padding:2px 8px;border-radius:10px;background:#333;color:#999;margin-left:auto}" +
            "table{width:100%;border-collapse:collapse;margin-top:16px}" +
            "th,td{padding:10px;border:1px solid #333;text-align:left}" +
            "th{background:#333;color:#aaa;font-size:12px;text-transform:uppercase}" +
            ".btn{background:#4a4a4a;color:#fff;border:none;padding:6px 12px;cursor:pointer;border-radius:4px;font-size:13px}" +
            ".btn:hover{background:#5a5a5a}" +
            ".btn.start{background:#006600}.btn.start:hover{background:#008800}" +
            ".btn.stop{background:#660000}.btn.stop:hover{background:#880000}" +
            ".btn:disabled{opacity:0.5;cursor:not-allowed}" +
            ".status{padding:12px 16px;background:#2a2a2a;border-top:1px solid #333;font-family:monospace;font-size:12px;white-space:pre-wrap;max-height:200px;overflow:auto}" +
            ".row{background:#222}.row:nth-child(even){background:#252525}" +
            ".dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}" +
            ".dot.ok{background:#00aa00}.dot.bad{background:#aa0000}.dot.unk{background:#aaaa00}" +
            "</style>" +
            "</head><body>" +
            "<div class='bar'>" +
            "<h1>Dofus Farm — Control Center</h1>" +
            "<div class='pill' id='proxy'>proxy: —</div>" +
            "</div>" +
            "<table>" +
            "<thead><tr><th>Instance</th><th>State</th><th>Proxy</th><th>Watchdog</th><th>Actions</th></tr></thead>" +
            "<tbody id='rows'></tbody>" +
            "</table>" +
            "<div class='status' id='log'>Starting…</div>" +
            "<script>" +
            "var instances=" + JsonInstanceList() + ";" +
            "function send(a,i){window.external.send(a+'|'+i);}" +
            "function refreshProxy(){fetch('/proxy/state').then(r=>r.text()).then(t=>{" +
            "document.getElementById('proxy').textContent='proxy: '+t;});}" +
            "function load(){" +
            "fetch('/control/state').then(r=>r.text()).then(t=>{" +
            "document.getElementById('log').textContent=t;" +
            "var rows='';instances.forEach(id=>{" +
            "rows+='<tr class=\"row\">'+'" +
            "'<td>'+id+'</td>'+'" +
            "'<td><span class=\"dot unk\"></span>unknown</td>'+'" +
            "'<td>—</td>'+'" +
            "'<td>—</td>'+'" +
            "'<td><button class=\"btn start\" onclick=\"send('start','+id+')\">Start</button> '+" +
            "'<button class=\"btn stop\" onclick=\"send('stop','+id+')\">Stop</button></td>'+'" +
            "'</tr>';});" +
            "document.getElementById('rows').innerHTML=rows;refreshProxy();});}" +
            "load();setInterval(load,5000);setInterval(refreshProxy,5000);" +
            "</script>" +
            "</body></html>";
        }

        private static int GetIntEnv(string[] args, string name, int def)
        {
            if (args != null)
            {
                for (int i = 0; i < args.Length - 1; i++)
                    if (string.Equals(args[i], "--" + name, StringComparison.OrdinalIgnoreCase) &&
                        int.TryParse(args[i + 1], out int n) && n > 0) return n;
            }
            string v = Environment.GetEnvironmentVariable(name);
            return v != null && int.TryParse(v, out int n2) && n2 > 0 ? n2 : def;
        }

        private static string JsonInstanceList()
        {
            var env = Environment.GetEnvironmentVariable("DOFUS_INSTANCES");
            if (!string.IsNullOrEmpty(env))
            {
                var parts = env.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                var sb = new System.Text.StringBuilder("[");
                for (int i = 0; i < parts.Length; i++)
                {
                    if (i > 0) sb.Append(',');
                    sb.Append('"').Append(parts[i]).Append('"');
                }
                sb.Append(']');
                return sb.ToString();
            }
            return "['dofus-01','dofus-02','dofus-03','dofus-04','dofus-05','dofus-06']";
        }
    }
}
#endif
