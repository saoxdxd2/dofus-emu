#if LINUX
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using DofusFarm.Engine;
using DofusFarm.Native;
using DofusFarm.UI;

namespace DofusFarm
{
    public static class LinuxProgram
    {
        private static Process _webServer;
        private static AgentDirectiveBridge _bridge;
        private static LinuxWebViewBackend _backend;
        internal static LinuxWebViewBackend SharedBackend => _backend;
        private static FarmEngine _engine;
        private static ProxySupervisor _proxySupervisor;
        private static FarmWatchdog _watchdog;
        private static FileStream _instanceLock;

        public static int Main(string[] args)
        {
            bool headless = HasFlag(args, "--headless") || HasFlag(args, "--no-window");
            string requestedInstance = GetArg(args, "--launch");
            if (HasFlag(args, "--launch")
                && (string.IsNullOrWhiteSpace(requestedInstance) || requestedInstance.StartsWith("--", StringComparison.Ordinal)))
            {
                Console.Error.WriteLine("[ERROR] --launch requires an instance name.");
                return 2;
            }
            if (headless && !string.IsNullOrEmpty(requestedInstance))
            {
                // A client requires the configured GUI launch path, including its
                // relay and account isolation. Do not open an unconfigured Photino
                // window while claiming to run bridge-only/headless.
                Console.Error.WriteLine("[ERROR] --launch requires the desktop launcher. Remove --headless/--no-window to launch an instance, or omit --launch for bridge-only mode.");
                return 2;
            }

            try
            {
                for (int i = 0; i < args.Length - 1; i++)
                {
                    if (args[i] == "--oauth-callback" && !string.IsNullOrEmpty(args[i + 1]))
                    {
                        WriteOAuthCallback(args[i + 1]);
                        return 0;
                    }
                    if (args[i] == "--oauth-window" && !string.IsNullOrEmpty(args[i + 1]))
                    {
                        RunOAuthWindowProcess(args[i + 1]);
                        return 0;
                    }
                }

                if (!TryAcquireSingleInstanceLock())
                {
                    string launch = GetArg(args, "--launch");
                    if (!string.IsNullOrWhiteSpace(launch)) ForwardLaunchRequest(launch);
                    Console.WriteLine("[DofusFarm.Linux] another host is already running"
                        + (string.IsNullOrWhiteSpace(launch) ? "." : "; forwarded launch request for " + launch));
                    return 0;
                }

                string repoRoot = FindRepoRoot();
                Console.WriteLine("[DofusFarm.Linux] repo: " + repoRoot);

                Platform.SetHost(new LinuxPlatformHost());

                // Dependencies: check and auto-install if missing
                EnsureLinuxDependencies();

                // Goal 3: sync client build at startup
                RunSyncClientBuild(repoRoot);

                // Start web server
                StartWebServer(repoRoot);

                // Start backend
                _backend = new LinuxWebViewBackend(repoRoot, msg => Console.WriteLine(msg));
                _backend.OnStateChanged += (id, st) => Console.WriteLine("[STATE] " + id + " -> " + st);

                // MainForm owns these services in GUI mode. Starting them here as
                // well creates a second bridge listener and a second watchdog.
                // The bridge-only/headless host has no MainForm, so it owns them here.
                if (headless) StartHeadlessServices();


                if (!headless)
                {
                    try
                    {
                        Console.WriteLine("[DofusFarm.Linux] Launching Majorsilence.Forms MainForm...");
                        // Capture the framework's real UI context, after its dispatcher
                        // exists. Headless bridge-only runs must not initialize a GUI.
                        Majorsilence.Forms.Backends.Platform.Backend.Initialize();
                        UiThread.Capture();
                        var mainForm = new DofusFarm.UI.MainForm();
                        if (!string.IsNullOrEmpty(requestedInstance))
                        {
                            string launchId = requestedInstance;
                            // Use the grid's configured launch path, including its relay
                            // selection, rather than opening an unconfigured window first.
                            UiDispatcher.Instance.Post(delegate { mainForm.LaunchInstanceFromCommandLine(launchId); });
                        }
                        Majorsilence.Forms.Application.Run(mainForm);
                        return 0;
                    }
                    catch (Exception ex)
                    {
                        string continuation = string.IsNullOrEmpty(requestedInstance)
                            ? "Falling back to headless mode."
                            : "The requested instance was not started because its configured desktop launcher failed.";
                        try
                        {
                            string logDir = PlatformPaths.AppDataRoot;
                            Directory.CreateDirectory(logDir);
                            File.WriteAllText(Path.Combine(logDir, "startup_error.txt"),
                                "[FATAL] Majorsilence MainForm failed: " + ex + "\n" +
                                continuation + "\n", Encoding.UTF8);
                        }
                        catch { }
                        Console.Error.WriteLine("[FATAL] Majorsilence MainForm failed: " + ex);
                        Console.WriteLine("[DofusFarm.Linux] " + continuation);
                        if (!string.IsNullOrEmpty(requestedInstance)) return 1;
                        StartHeadlessServices();
                    }
                }

                Console.WriteLine("[DofusFarm.Linux] Headless mode: bridge+web server only (no GUI window)");
                Console.WriteLine("[DofusFarm.Linux] Running. Ctrl+C to stop.");
                Console.CancelKeyPress += (_, e) => { e.Cancel = true; Shutdown(); Environment.Exit(0); };
                while (true) Thread.Sleep(1000);
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("[FATAL] " + ex);
                return 1;
            }
            finally
            {
                Shutdown();
            }
        }

        private static void LaunchInstance(string instanceId, string repoRoot)
        {
            int webPort = GetIntEnv("DOFUS_WEB_PORT", 8765);
            var opts = new ClientLaunchOptions
            {
                InstanceId = instanceId,
                DisplayName = instanceId,
                EntryUrl = "http://127.0.0.1:" + webPort + "/standalone.html?agent=1&hostshim=1&instance=" + Uri.EscapeDataString(instanceId),
            };
            ApplyPoolAccount(opts);
            _backend.Start(opts);
        }

        /// <summary>
        /// Headless/either launcher parity with MainForm: accounts.txt supplies the
        /// visitor identity by position, and the Linux window seeds it into
        /// `all#guestAccount` so the client can log in with login/password over
        /// HAAPI instead of the /ankama-guest/authorize browser step. `dofus-01`
        /// is slot 0 (the GUI maps slot 0 to the first line).
        /// </summary>
        private static void ApplyPoolAccount(ClientLaunchOptions opts)
        {
            if (opts == null || string.IsNullOrEmpty(opts.InstanceId)) return;
            // manual-login.flag means "sign in by hand": do not overwrite the session.
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                if (System.IO.File.Exists(System.IO.Path.Combine(baseDir, "manual-login.flag"))) return;
            }
            catch { }

            int slot = 0;
            var m = System.Text.RegularExpressions.Regex.Match(opts.InstanceId, @"(\d+)$");
            if (m.Success && int.TryParse(m.Groups[1].Value, out int n) && n > 0) slot = n - 1;

            try
            {
                var acc = FarmEngine.GetAccountForSlot(slot);
                if (acc.HasValue)
                {
                    opts.AccountLogin = acc.Value.Key;
                    opts.AccountPassword = acc.Value.Value;
                    Console.WriteLine("[DofusFarm.Linux] configured account assigned to " + opts.InstanceId);
                }
                else
                {
                    Console.WriteLine("[DofusFarm.Linux] no pool account for " + opts.InstanceId
                        + " (slot " + slot + "); guest registration fallback");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("[DofusFarm.Linux] account pool lookup failed: " + ex.Message);
            }
        }


        private static string SlotToInstance(int slot)
        {
            if (slot <= 0) return "dofus-01";
            return "dofus-" + slot.ToString("D2");
        }

        private static void StartWebServer(string repoRoot)
        {
            int desiredPort = GetIntEnv("DOFUS_WEB_PORT", 8765);
            string serverJs = Path.Combine(repoRoot, "tools", "linux-web-server.js");
            if (!File.Exists(serverJs))
            {
                Console.WriteLine("[WARN] linux-web-server.js not found at " + serverJs);
                return;
            }

            // A listener on the port is not proof it is *our* server. A stale run
            // rooted at another checkout, or an unrelated app, would answer the
            // TCP check and then serve the wrong page -- the client came up blank
            // with no error. Probe the actual entry page instead.
            int port = desiredPort;
            for (int attempt = 0; attempt < 20; attempt++, port++)
            {
                if (!PortInUse(port)) break; // free: start our own server here
                if (ProbeEntryPage(port))
                {
                    Console.WriteLine("[DofusFarm.Linux] web server already serving our client on :" + port);
                    PublishWebPort(port);
                    return;
                }
                Console.WriteLine("[DofusFarm.Linux] port " + port + " is held by another service; trying " + (port + 1));
            }

            var psi = new ProcessStartInfo();
            psi.FileName = "node";
            psi.ArgumentList.Add(serverJs);
            psi.WorkingDirectory = repoRoot;
            psi.UseShellExecute = false;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.CreateNoWindow = true;
            psi.Environment["DOFUS_WEB_PORT"] = port.ToString();
            _webServer = Process.Start(psi);
            if (_webServer == null)
            {
                Console.WriteLine("[ERROR] could not start node; the client has no bundle to load.");
                return;
            }

            _webServer.OutputDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[web] " + e.Data); };
            _webServer.ErrorDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[web:err] " + e.Data); };
            try { _webServer.BeginOutputReadLine(); } catch { }
            try { _webServer.BeginErrorReadLine(); } catch { }
            Console.WriteLine("[DofusFarm.Linux] web server starting on :" + port);
            PublishWebPort(port);

            // Wait for the page rather than sleeping a fixed second: a cold node
            // start on a slow disk routinely needs longer, and a fixed sleep let
            // the first window open against a port that was not listening yet.
            for (int i = 0; i < 100; i++)
            {
                if (_webServer.HasExited)
                {
                    Console.WriteLine("[ERROR] web server exited with code " + _webServer.ExitCode);
                    return;
                }
                if (ProbeEntryPage(port)) { Console.WriteLine("[DofusFarm.Linux] web server ready on :" + port); return; }
                Thread.Sleep(100);
            }
            Console.WriteLine("[WARN] web server did not answer on :" + port + " within 10 s");
        }

        /// <summary>Share the resolved port so every consumer opens the same URL.</summary>
        private static void PublishWebPort(int port)
        {
            Environment.SetEnvironmentVariable("DOFUS_WEB_PORT", port.ToString());
        }

        private static bool PortInUse(int port)
        {
            try
            {
                using (var c = new System.Net.Sockets.TcpClient())
                {
                    c.Connect("127.0.0.1", port);
                    return true;
                }
            }
            catch { return false; }
        }

        /// <summary>True when this port serves the client page this repo ships.</summary>
        private static bool ProbeEntryPage(int port)
        {
            try
            {
                using (var http = new System.Net.Http.HttpClient { Timeout = TimeSpan.FromSeconds(3) })
                {
                    string body = http.GetStringAsync("http://127.0.0.1:" + port + "/standalone.html")
                        .GetAwaiter().GetResult();
                    return body != null
                        && (body.IndexOf("cordova", StringComparison.OrdinalIgnoreCase) >= 0
                            || body.IndexOf("Dofus Touch", StringComparison.OrdinalIgnoreCase) >= 0);
                }
            }
            catch { return false; }
        }

        private static void RunSyncClientBuild(string repoRoot)
        {
            try
            {
                string script = Path.Combine(repoRoot, "tools", "sync_client_build.py");
                if (!File.Exists(script)) { Console.WriteLine("[SYNC] sync_client_build.py not found, skipping"); return; }
                string python = ResolvePython(repoRoot);
                var psi = new ProcessStartInfo();
                psi.FileName = python;
                psi.ArgumentList.Add(script);
                psi.ArgumentList.Add("--check-only");
                psi.WorkingDirectory = repoRoot;
                psi.UseShellExecute = false;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.CreateNoWindow = true;
                var check = StartupProcess.RunAsync(psi, 120000).GetAwaiter().GetResult();
                if (check.TimedOut)
                {
                    Console.WriteLine("[SYNC] version check timed out; using the installed client.");
                    return;
                }
                if (!string.IsNullOrWhiteSpace(check.Output)) Console.WriteLine("[SYNC] " + check.Output.Trim());
                if (!string.IsNullOrWhiteSpace(check.Error)) Console.WriteLine("[SYNC:err] " + check.Error.Trim());
                if (check.ExitCode == 2)
                {
                    Console.WriteLine("[SYNC] Drift detected; running sync...");
                    var psi2 = new ProcessStartInfo(python, "\"" + script + "\"")
                    {
                        WorkingDirectory = repoRoot,
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    };
                    var sync = StartupProcess.RunAsync(psi2, 300000).GetAwaiter().GetResult();
                    if (!string.IsNullOrWhiteSpace(sync.Output)) Console.WriteLine("[SYNC] " + sync.Output.Trim());
                    if (!string.IsNullOrWhiteSpace(sync.Error)) Console.WriteLine("[SYNC:err] " + sync.Error.Trim());
                    Console.WriteLine(sync.TimedOut
                        ? "[SYNC] client update timed out; continuing with available files."
                        : "[SYNC] exit " + sync.ExitCode);
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("[SYNC] failed: " + ex.Message);
            }
        }

        private static string ResolvePython(string repoRoot)
        {
            // One resolver for both platforms: the bundled runtime first, then PATH.
            return PythonLocator.Find(repoRoot) ?? PlatformPaths.PythonCommandName;
        }

        private static void EnsureLinuxDependencies()
        {
            try
            {
                var missing = new List<string>();
                var missingPackages = new List<string>();

                // WebKitGTK 4.1 (Photino.NET 4.x native dependency)
                if (!HasLibrary("libwebkit2gtk-4.1.so.0"))
                {
                    missing.Add("webkit2gtk-4.1 (libwebkit2gtk-4.1.so.0)");
                    missingPackages.Add(GetPackageName("webkit2gtk-4.1"));
                }

                // node (for linux-web-server.js)
                if (!CommandExists("node"))
                {
                    missing.Add("node");
                    missingPackages.Add(GetPackageName("nodejs"));
                }

                // python3 (for sync_client_build.py, autopilot)
                if (!CommandExists("python3") && !CommandExists("python"))
                {
                    missing.Add("python3");
                    missingPackages.Add(GetPackageName("python3"));
                }

                // The webview's audio path. WebKitGTK decodes media through
                // GStreamer, and every distro here ships gst-plugins-good as an
                // *optional* dependency of webkit2gtk-4.1, so a correct install
                // of the webview can still have no `deinterleave`. The first
                // sound the client plays then logs "GStreamer element
                // deinterleave not found" followed by a wall of GObject
                // criticals, because the null element poisons the pipeline.
                //
                // This sits in the auto-install set rather than in a hint: the
                // webview is installed automatically, so the plugin that makes
                // its audio work should be too. HasGstElement also returns false
                // when gst-inspect-1.0 is absent, which correctly pulls in
                // GStreamer itself as a dependency of the plugin package.
                if (!HasGstElement("deinterleave"))
                {
                    missing.Add("gst-plugins-good (GStreamer deinterleave)");
                    missingPackages.Add(GetPackageName("gst-plugins-good"));
                }

                if (missing.Count == 0)
                {
                    Console.WriteLine("[DEPS] all required Linux dependencies present");
                    return;
                }

                Console.WriteLine("[DEPS] missing: " + string.Join(", ", missing));
                string pm = DetectPackageManager();
                if (string.IsNullOrEmpty(pm))
                {
                    Console.WriteLine("[DEPS] no supported package manager found (apt-get/dnf/pacman). Install manually: " + string.Join(", ", missing));
                    return;
                }

                string installCmd = BuildInstallCommand(pm, missingPackages);
                Console.WriteLine("[DEPS] attempting auto-install: " + installCmd);

                if (!CanSudoNonInteractive() && !Environment.UserInteractive)
                {
                    Console.WriteLine("[DEPS] sudo not available non-interactively. Run manually: " + installCmd);
                    return;
                }

                int rc = RunShell(installCmd, 600000);
                if (rc == 0)
                {
                    Console.WriteLine("[DEPS] install completed");
                }
                else
                {
                    Console.WriteLine("[DEPS] auto-install failed (exit " + rc + "). Run manually: " + installCmd);
                }

                // Re-check
                var stillMissing = new List<string>();
                if (!HasLibrary("libwebkit2gtk-4.1.so.0")) stillMissing.Add("libwebkit2gtk-4.1.so.0");
                if (!CommandExists("node")) stillMissing.Add("node");
                if (!CommandExists("python3") && !CommandExists("python")) stillMissing.Add("python3");
                if (!HasGstElement("deinterleave")) stillMissing.Add("gst-plugins-good");
                if (stillMissing.Count > 0)
                    Console.WriteLine("[DEPS] still missing after install attempt: " + string.Join(", ", stillMissing));
                else
                    Console.WriteLine("[DEPS] dependency check OK");
            }
            catch (Exception ex)
            {
                Console.WriteLine("[DEPS] check failed: " + ex.Message);
            }
        }

        private static bool HasLibrary(string soName)
        {
            try
            {
                var psi = new ProcessStartInfo("ldconfig", "-p") { RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true };
                using (var p = Process.Start(psi))
                {
                    if (p == null) return false;
                    string outp = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(5000);
                    if (outp.IndexOf(soName, StringComparison.OrdinalIgnoreCase) >= 0) return true;
                }
            }
            catch { }
            // Fallback: common paths
            string[] dirs = { "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib" };
            foreach (var d in dirs)
            {
                try { if (Directory.Exists(d) && Directory.GetFiles(d, soName + "*").Length > 0) return true; } catch { }
            }
            return false;
        }

        private static bool CommandExists(string name)
        {
            try
            {
                var psi = new ProcessStartInfo("which", name) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
                using (var p = Process.Start(psi))
                {
                    if (p == null) return false;
                    p.WaitForExit(3000);
                    return p.ExitCode == 0;
                }
            }
            catch { return false; }
        }

        /// <summary>
        /// True when GStreamer can instantiate the named element. GStreamer ships
        /// its elements in separately packaged plugins, so the only honest check
        /// is to ask the registry rather than to look for a library name.
        /// </summary>
        private static bool HasGstElement(string element)
        {
            try
            {
                var psi = new ProcessStartInfo("gst-inspect-1.0", element)
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using (var p = Process.Start(psi))
                {
                    if (p == null) return false;
                    // Drain both pipes before waiting: gst-inspect prints a few
                    // hundred bytes, but an undrained pipe on a slow box is how a
                    // dependency probe turns into a hang.
                    p.StandardOutput.ReadToEnd();
                    p.StandardError.ReadToEnd();
                    p.WaitForExit(5000);
                    return p.HasExited && p.ExitCode == 0;
                }
            }
            catch { return false; }
        }

        private static string DetectPackageManager()
        {
            if (CommandExists("apt-get")) return "apt";
            if (CommandExists("dnf")) return "dnf";
            if (CommandExists("pacman")) return "pacman";
            return "";
        }

        private static string GetPackageName(string key)
        {
            string pm = DetectPackageManager();
            switch (key)
            {
                case "webkit2gtk-4.1":
                    if (pm == "apt") return "libwebkit2gtk-4.1-0";
                    if (pm == "dnf") return "webkit2gtk4.1";
                    return "webkit2gtk-4.1"; // pacman/arch
                case "nodejs":
                    if (pm == "pacman") return "nodejs";
                    return "nodejs";
                case "python3":
                    if (pm == "pacman") return "python";
                    return "python3";
                case "gst-plugins-good":
                    // Provides the GStreamer elements WebKitGTK needs to decode
                    // the client's audio. It is an *optional* dependency of
                    // webkit2gtk-4.1 on every distro here, so a normal install
                    // of the webview does not pull it in.
                    if (pm == "apt") return "gstreamer1.0-plugins-good";
                    if (pm == "dnf") return "gstreamer1-plugins-good";
                    return "gst-plugins-good"; // pacman/arch
                default:
                    return key;
            }
        }

        private static string BuildInstallCommand(string pm, List<string> packages)
        {
            string pkgs = string.Join(" ", packages);
            if (pm == "apt") return "sudo apt-get update && sudo apt-get install -y " + pkgs;
            if (pm == "dnf") return "sudo dnf install -y " + pkgs;
            if (pm == "pacman") return "sudo pacman -S --noconfirm --needed " + pkgs;
            return "";
        }

        private static bool CanSudoNonInteractive()
        {
            try
            {
                var psi = new ProcessStartInfo("sudo", "-n true") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
                using (var p = Process.Start(psi)) { if (p == null) return false; p.WaitForExit(3000); return p.ExitCode == 0; }
            }
            catch { return false; }
        }

        private static int RunShell(string cmd, int timeoutMs)
        {
            try
            {
                var psi = new ProcessStartInfo("bash")
                {
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                psi.ArgumentList.Add("-lc");
                psi.ArgumentList.Add(cmd);
                using (var p = Process.Start(psi))
                {
                    if (p == null) return -1;
                    p.OutputDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[DEPS] " + e.Data); };
                    p.ErrorDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[DEPS:err] " + e.Data); };
                    try { p.BeginOutputReadLine(); } catch { }
                    try { p.BeginErrorReadLine(); } catch { }
                    if (!p.WaitForExit(timeoutMs)) { try { p.Kill(); } catch { } return -1; }
                    return p.ExitCode;
                }
            }
            catch (Exception ex) { Console.WriteLine("[DEPS] shell failed: " + ex.Message); return -1; }
        }

        private static void RunOAuthWindowProcess(string oauthUrl)
        {
            Photino.NET.PhotinoWindow win = null;
            win = new Photino.NET.PhotinoWindow()
                .SetTitle("Ankama OAuth")
                .SetUseOsDefaultSize(false)
                .SetSize(520, 720)
                .SetResizable(true)
                .RegisterCustomSchemeHandler("dofustouch", (object sender, string scheme, string url, out string contentType) =>
                {
                    contentType = "text/html";
                    try
                    {
                        var uri = new Uri(url);
                        var query = System.Web.HttpUtility.ParseQueryString(uri.Query);
                        string code = query["code"];
                        if (!string.IsNullOrEmpty(code))
                        {
                            Console.WriteLine("[DofusFarm.Linux] OAuth callback received; authorization code redacted.");
                        }
                    }
                    catch { }
                    try { win?.Close(); } catch { }
                    return new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes("<html><body>Authorized. You may close this window.</body></html>"));
                })
                .Load(oauthUrl);
            win.WaitForClose();
        }

        private static string FindRepoRoot() => RepoRootLocator.Resolve();

        private static void Shutdown()
        {
            try { _bridge?.Dispose(); } catch { }
            try { _watchdog?.Stop(); } catch { }
            try { ProxySupervisor.Instance.Stop(); } catch { }
            try { _backend?.Dispose(); } catch { }
            try { if (_webServer != null && !_webServer.HasExited) _webServer.Kill(); } catch { }
            try { _instanceLock?.Dispose(); } catch { }
            _instanceLock = null;
        }

        private static bool TryAcquireSingleInstanceLock()
        {
            Directory.CreateDirectory(PlatformPaths.AppDataRoot);
            string path = Path.Combine(PlatformPaths.AppDataRoot, "host.lock");
            var stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.ReadWrite);
            try
            {
                stream.Lock(0, 1);
                _instanceLock = stream;
                return true;
            }
            catch (IOException)
            {
                stream.Dispose();
                return false;
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        private static void ForwardLaunchRequest(string instanceName)
        {
            string directory = PlatformPaths.AppDataRoot;
            Directory.CreateDirectory(directory);
            string name = "launch_request_" + DateTime.UtcNow.Ticks.ToString("D19")
                + "_" + Guid.NewGuid().ToString("N") + ".txt";
            string path = Path.Combine(directory, name);
            string temporary = path + ".tmp";
            try
            {
                File.WriteAllText(temporary, instanceName);
                File.Move(temporary, path);
            }
            finally
            {
                try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
            }
        }

        private static void WriteOAuthCallback(string callbackUrl)
        {
            string directory = Path.Combine(PlatformPaths.AppDataRoot, "oauth");
            Directory.CreateDirectory(directory);
            File.SetUnixFileMode(directory,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);

            string destination = Path.Combine(directory, "callback.txt");
            string temporary = Path.Combine(directory, "callback." + Guid.NewGuid().ToString("N") + ".tmp");
            try
            {
                var options = new FileStreamOptions
                {
                    Mode = FileMode.CreateNew,
                    Access = FileAccess.Write,
                    Share = FileShare.None,
                    UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite
                };
                using (var stream = new FileStream(temporary, options))
                using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
                    writer.Write(callbackUrl);
                File.Move(temporary, destination, true);
            }
            finally
            {
                try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
            }
        }

        private static void StartHeadlessServices()
        {
            if (_backend == null)
                _backend = new LinuxWebViewBackend(FindRepoRoot(), msg => Console.WriteLine(msg));
            if (_bridge == null)
            {
                _bridge = new AgentDirectiveBridge(_backend, SlotToInstance, msg => Console.WriteLine(msg));
                _bridge.Start();
                Console.WriteLine("[DofusFarm.Linux] bridge: http://127.0.0.1:" + _bridge.Port + "/agent/health");
            }
            if (_engine == null) _engine = new FarmEngine();
            _proxySupervisor = ProxySupervisor.Instance;
            _proxySupervisor.Bind(_engine, msg => Console.WriteLine(msg));
            _proxySupervisor.Start();
            if (_watchdog == null)
            {
                _watchdog = new FarmWatchdog(_engine);
                _watchdog.OnLog += msg => Console.WriteLine(msg);
                _watchdog.Start();
            }
        }

        private static string GetArg(string[] args, string name)
        {
            for (int i = 0; i < args.Length - 1; i++)
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
            return null;
        }

        private static bool HasFlag(string[] args, string name)
        {
            for (int i = 0; i < args.Length; i++)
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        private static int GetIntEnv(string name, int def)
        {
            string v = Environment.GetEnvironmentVariable(name);
            return int.TryParse(v, out int n) && n > 0 ? n : def;
        }
    }
}
#endif
