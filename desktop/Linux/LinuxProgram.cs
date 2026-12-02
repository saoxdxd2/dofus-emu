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
        private static FarmEngine _engine;
        private static ProxySupervisor _proxySupervisor;
        private static FarmWatchdog _watchdog;

        public static int Main(string[] args)
        {
            try
            {
                string repoRoot = FindRepoRoot();
                Console.WriteLine("[DofusFarm.Linux] repo: " + repoRoot);

                UiThread.Capture();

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

                // Start agent bridge
                _bridge = new AgentDirectiveBridge(_backend, SlotToInstance, msg => Console.WriteLine(msg));
                _bridge.Start();
                Console.WriteLine("[DofusFarm.Linux] bridge: http://127.0.0.1:" + _bridge.Port + "/agent/health");

                // Start engine + supervisor + watchdog
                _engine = new FarmEngine();
                _proxySupervisor = ProxySupervisor.Instance;
                _proxySupervisor.Bind(_engine, msg => Console.WriteLine(msg));
                _proxySupervisor.Start();
                _watchdog = new FarmWatchdog(_engine);
                _watchdog.OnLog += msg => Console.WriteLine(msg);
                _watchdog.Start();

                bool headless = HasFlag(args, "--headless") || HasFlag(args, "--no-window");

                if (!headless)
                {
                    try
                    {
                        // Shared Photino Control Center — identical UI on Windows and Linux.
                        return ControlCenter.Run(args, repoRoot, _backend, _engine,
                            _proxySupervisor, _watchdog, _bridge);
                    }
                    catch (Exception ex)
                    {
                        // Start-menu launches have no terminal: write the failure to a log
                        // so it is diagnosable instead of a silent disappearance.
                        try
                        {
                            string logDir = Path.Combine(Environment.GetFolderPath(
                                Environment.SpecialFolder.LocalApplicationData), "DofusFarm");
                            Directory.CreateDirectory(logDir);
                            File.WriteAllText(Path.Combine(logDir, "startup_error.txt"),
                                "[FATAL] Control Center failed to start: " + ex + "\n" +
                                "Falling back to headless mode.\n", Encoding.UTF8);
                        }
                        catch (Exception ex2) { Console.WriteLine($"[WARN] LinuxProgram.CatchAll error: {ex2.Message}"); }
                        Console.Error.WriteLine("[FATAL] Control Center failed: " + ex);
                        Console.WriteLine("[DofusFarm.Linux] Falling back to headless mode.");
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
            _backend.Start(opts);
        }

        private static string SlotToInstance(int slot)
        {
            if (slot <= 0) return Environment.GetEnvironmentVariable("DOFUS_DEFAULT_INSTANCE") ?? "dofus-01";
            return "dofus-" + slot.ToString("D2");
        }

        private static void StartWebServer(string repoRoot)
        {
            int webPort = GetIntEnv("DOFUS_WEB_PORT", 8765);
            string serverJs = Path.Combine(repoRoot, "tools", "linux-web-server.js");
            if (!File.Exists(serverJs))
            {
                Console.WriteLine("[WARN] linux-web-server.js not found at " + serverJs);
                return;
            }
            // Check if already running
            try
            {
                using (var c = new System.Net.Sockets.TcpClient())
                {
                    c.Connect("127.0.0.1", webPort);
                    Console.WriteLine("[DofusFarm.Linux] web server already on :" + webPort);
                    return;
                }
            }
            catch (System.Net.Sockets.SocketException ex) when (ex.SocketErrorCode == System.Net.Sockets.SocketError.ConnectionRefused)
            {
                // Connection refused means the server is not running or not listening yet
                // Other socket errors may indicate a different issue
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[WARN] Web server check error: {ex.Message}");
            }

            var psi = new ProcessStartInfo();
            psi.FileName = "node";
            psi.Arguments = "\"" + serverJs + "\"";
            psi.WorkingDirectory = repoRoot;
            psi.UseShellExecute = false;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.CreateNoWindow = true;
            psi.Environment["DOFUS_WEB_PORT"] = webPort.ToString();
            _webServer = Process.Start(psi);
            if (_webServer != null)
            {
                _webServer.OutputDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[web] " + e.Data); };
                _webServer.ErrorDataReceived += (_, e) => { if (e.Data != null) Console.WriteLine("[web:err] " + e.Data); };
                try { _webServer.BeginOutputReadLine(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram.BeginOutputReadLine error: {ex.Message}"); }
                try { _webServer.BeginErrorReadLine(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram.BeginErrorReadLine error: {ex.Message}"); }
                Console.WriteLine("[DofusFarm.Linux] web server starting on :" + webPort);
                // Give it a moment
                Thread.Sleep(1000);
            }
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
                psi.Arguments = "\"" + script + "\" --check-only";
                psi.WorkingDirectory = repoRoot;
                psi.UseShellExecute = false;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.CreateNoWindow = true;
                var p = Process.Start(psi);
                if (p == null) return;
                string stdout = p.StandardOutput.ReadToEnd();
                string stderr = p.StandardError.ReadToEnd();
                p.WaitForExit(120000);
                if (!string.IsNullOrWhiteSpace(stdout)) Console.WriteLine("[SYNC] " + stdout.Trim());
                if (!string.IsNullOrWhiteSpace(stderr)) Console.WriteLine("[SYNC:err] " + stderr.Trim());
                if (p.ExitCode == 2)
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
                    var p2 = Process.Start(psi2);
                    if (p2 != null)
                    {
                        Console.WriteLine("[SYNC] " + p2.StandardOutput.ReadToEnd().Trim());
                        string e2 = p2.StandardError.ReadToEnd().Trim();
                        if (!string.IsNullOrWhiteSpace(e2)) Console.WriteLine("[SYNC:err] " + e2);
                        p2.WaitForExit(300000);
                        Console.WriteLine("[SYNC] exit " + p2.ExitCode);
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("[SYNC] failed: " + ex.Message);
            }
        }

        private static string ResolvePython(string repoRoot)
        {
            bool isWindows = Environment.OSVersion.Platform == PlatformID.Win32NT;
            string[] candidates = isWindows
                ? new[]
                {
                    Path.Combine(repoRoot, "runtimes", "python", "python.exe"),
                    "python3",
                    "python",
                }
                : new[]
                {
                    Path.Combine(repoRoot, "runtimes", "python", "bin", "python3"),
                    Path.Combine(repoRoot, "runtimes", "python", "bin", "python"),
                    "/usr/bin/python3",
                    "/usr/bin/python",
                    "python3",
                    "python",
                };
            foreach (var c in candidates)
            {
                if (Path.IsPathRooted(c) && File.Exists(c)) return c;
                if (!Path.IsPathRooted(c)) return c;
            }
            return isWindows ? "python" : "python3";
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
            catch (Exception ex)
            {
                Console.WriteLine($"[WARN] HasLibrary check failed: {ex.Message}");
            }
            // Fallback: common paths
            string[] dirs = { "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib" };
            foreach (var d in dirs)
            {
                try
                {
                    if (Directory.Exists(d) && Directory.GetFiles(d, soName + "*").Length > 0) return true;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[WARN] Library check fallback error in {d}: {ex.Message}");
                }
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
            catch (Exception ex)
            {
                Console.WriteLine($"[WARN] CommandExists check failed for '{name}': {ex.Message}");
                return false;
            }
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
                    try { p.BeginOutputReadLine(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram ProcBeginOutputReadLine error: {ex.Message}"); }
                    try { p.BeginErrorReadLine(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram ProcBeginErrorReadLine error: {ex.Message}"); }
                    if (!p.WaitForExit(timeoutMs)) { try { p.Kill(); } catch (Exception ex2) { Console.WriteLine($"[WARN] LinuxProgram ProcKill error: {ex2.Message}"); } return -1; }
                    return p.ExitCode;
                }
            }
            catch (Exception ex) { Console.WriteLine("[DEPS] shell failed: " + ex.Message); return -1; }
        }

        private static string QuoteBash(string s)
        {
            if (s == null) return "''";
            return "'" + s.Replace("'", "'\"'\"'") + "'";
        }

        private static string FindRepoRoot()
        {
            string dir = AppContext.BaseDirectory;
            for (int i = 0; i < 8; i++)
            {
                if (File.Exists(Path.Combine(dir, "tools", "sync_client_build.py"))) return dir;
                var parent = Directory.GetParent(dir);
                if (parent == null) break;
                dir = parent.FullName;
            }
            return Directory.GetCurrentDirectory();
        }

        private static void Shutdown()
        {
            try { _bridge?.Dispose(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram.BridgeDispose error: {ex.Message}"); }
            try { _backend?.Dispose(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram.BackendDispose error: {ex.Message}"); }
            try { if (_webServer != null && !_webServer.HasExited) _webServer.Kill(); } catch (Exception ex) { Console.WriteLine($"[WARN] LinuxProgram.WebServerKill error: {ex.Message}"); }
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
