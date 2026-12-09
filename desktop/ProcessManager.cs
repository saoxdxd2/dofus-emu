using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using DofusFarm.Native;

namespace DofusFarm.Engine
{
    public sealed class ProcessManager
    {
        private readonly FarmEngine _owner;
        internal readonly Dictionary<string, CancellationTokenSource> _cdpSessions = new Dictionary<string, CancellationTokenSource>();
        internal readonly object _cdpLock = new object();
        internal static readonly ConcurrentDictionary<int, int> _cachedPortToPid = new ConcurrentDictionary<int, int>();
        internal static readonly object _pidCacheLock = new object();
        private static readonly object _qemuScanLock = new object();
        private static Dictionary<int, int> _qemuScanCache;
        private static DateTime _qemuScanCacheUtc = DateTime.MinValue;
        internal static readonly ConcurrentDictionary<ClientWebSocket, object> _wsSendLocks =
            new ConcurrentDictionary<ClientWebSocket, object>();
        internal const int MaxCdpFrameBytes = 1 << 20; // 1 MB

        public ProcessManager(FarmEngine owner) { _owner = owner; }

        // Delegation helpers to FarmEngine members that ProcessManager needs.
        private string AppBaseDir => _owner.AppBaseDir;
        private string AvdHome => _owner.AvdHome;
        private string EmulatorPath => _owner.EmulatorPath;
        private string SdkRoot => _owner.SdkRoot;
        private string GoldenMasterPath { get => _owner.GoldenMasterPath; set => _owner.GoldenMasterPath = value; }
        private string QemuImgPath => _owner.QemuImgPath;
        private string ProxyExePath => _owner.ProxyExePath;
        private string GoldenOverlayPath => _owner.GoldenOverlayPath;
        private void Log(string message) => _owner.Log(message);
        private string Adb(string serial, string args, int timeoutMs = 30000) => _owner.Adb(serial, args, timeoutMs);
        private string AdbShell(string serial, string shellCommand) => _owner.AdbShell(serial, shellCommand);
        private string RunCommand(string exe, string args, int timeoutMs = 30000, string workingDir = null) => _owner.RunCommand(exe, args, timeoutMs, workingDir);
        private void ReadIdentity(string avdDir, ref string customName, ref string serialNo, ref string androidId, ref string mac, ref string proxy, ref string phoneModel) => _owner.ReadIdentity(avdDir, ref customName, ref serialNo, ref androidId, ref mac, ref proxy, ref phoneModel);
        private void ReadConfigRamCores(string cfgFile, ref int ramMb, ref int cores) => FarmEngine.ReadConfigRamCores(cfgFile, ref ramMb, ref cores);
        private void UpdateConfigIni(string cfgFile, string name, int ramMb, int cores, DeviceProfile profile = null) => _owner.UpdateConfigIni(cfgFile, name, ramMb, cores, profile);
        private bool IsInstanceWarmReady(string name) => _owner.IsInstanceWarmReady(name);
        private int BumpLaunchGen(int port) => _owner.BumpLaunchGen(port);
        private int GetLaunchGen(int port) => _owner.GetLaunchGen(port);
        private void StopProxy(int port) => _owner.StopProxy(port);
        private DeviceProfile GetInstancePhoneModel(string name) => _owner.GetInstancePhoneModel(name);
        private string GetScriptPath(string fileName) => _owner.GetScriptPath(fileName);
        private void LinkOrCopyFile(string src, string dst) => FarmEngine.LinkOrCopyFile(src, dst);
        private void CreateQcow2Overlay(string avdDir, string backingFile, string qcow2Name, int timeoutMs = 30000, bool fallbackAlt = false) => _owner.CreateQcow2Overlay(avdDir, backingFile, qcow2Name, timeoutMs, fallbackAlt);
        private void RebaseAndCheckQcow2(string workDir, string backingFile, string qcow2File) => _owner.RebaseAndCheckQcow2(workDir, backingFile, qcow2File);
        private void PurgeIncompleteSnapshots(string avdDir) => _owner.PurgeIncompleteSnapshots(avdDir);
        private void ForceDeleteDirectory(string dirPath) => FarmEngine.ForceDeleteDirectory(dirPath);
        private string GetGoldenOverlayPath() => _owner.GetGoldenOverlayPath();

        internal static int GetCachedPortToPid(int port) {
            lock (_pidCacheLock) {
                int pid;
                _cachedPortToPid.TryGetValue(port, out pid);
                return pid;
            }
        }
        internal static void SetCachedPortToPid(int port, int pid) {
            lock (_pidCacheLock) _cachedPortToPid[port] = pid;
        }
        internal static void RemoveCachedPortToPid(int port) {
            lock (_pidCacheLock) _cachedPortToPid.TryRemove(port, out _);
        }
        internal static void ClearCachedPortToPid() {
            lock (_pidCacheLock) _cachedPortToPid.Clear();
        }

        private static readonly int LiveScanCacheMs = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_LIVE_SCAN_CACHE_MS") ?? "", out var _lscm) && _lscm > 0 ? _lscm : 12000;
        private readonly object _liveCacheLock = new object();
        private HashSet<string> _liveSerialsCache;
        private bool _liveSerialsHadQemu;
        private DateTime _liveSerialsCacheUtc = DateTime.MinValue;
        private readonly object _factsLock = new object();
        private readonly Dictionary<string, InstanceFacts> _factsCache =
            new Dictionary<string, InstanceFacts>(StringComparer.OrdinalIgnoreCase);
        internal readonly object _launchGenLock = new object();
        internal readonly ConcurrentDictionary<int, int> _launchGen = new ConcurrentDictionary<int, int>();

        private static readonly Regex RxQemuPort = new Regex(@"-port\s+(\d+)", RegexOptions.Compiled);
        private static readonly Regex RxTrailingDigits = new Regex(@"(\d+)$", RegexOptions.Compiled);
        private static readonly Regex RxUnixSocket = new Regex(@"@(webview_devtools_remote_\d+|chrome_devtools_remote|com\.ankama\.dofustouch[^\s]*)", RegexOptions.Compiled);
        private static readonly Regex RxWsDebugger = new Regex(@"""webSocketDebuggerUrl""\s*:\s*""([^""]+)""", RegexOptions.Compiled);
        private static readonly Regex RxWsHostPort = new Regex(@"ws://(127\.0\.0\.1|localhost):\d+/", RegexOptions.Compiled);
        private static readonly Regex RxAvdArg = new Regex(@"-avd\s+(\S+)", RegexOptions.Compiled);
        private static readonly Regex RxReleaseVer = new Regex(@":(\d+)/", RegexOptions.Compiled);
        private static readonly UTF8Encoding Utf8NoBom = new UTF8Encoding(false);

        private static readonly string SysImgSubPath = Environment.GetEnvironmentVariable("DOFUS_SYS_IMG_SUBPATH") ?? Path.Combine("system-images", "android-29", "default", "x86_64");
        private static readonly string WakeAndStartCmd = Environment.GetEnvironmentVariable("DOFUS_WAKE_CMD") ?? ("input " + "keyevent 224 2>/dev/null || true; wm dismiss-keyguard 2>/dev/null || true; am start -n com.ankama.dofustouch/.MainActivity");
        private static readonly string[] AuxImages = { "encryptionkey.img", "cache.img", "sdcard.img" };

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int ParseSlotIdx(string name)
        {
            int idx = 1;
            Match m = RxTrailingDigits.Match(name ?? "");
            if (m.Success) int.TryParse(m.Groups[1].Value, out idx);
            return idx;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static string MatchVal(Regex rx, string text)
        {
            if (string.IsNullOrEmpty(text)) return null;
            Match m = rx.Match(text);
            return (m.Success && !string.IsNullOrEmpty(m.Groups[1].Value)) ? m.Groups[1].Value.Trim() : null;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SafeDeleteFile(string path)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;
            try { File.SetAttributes(path, FileAttributes.Normal); File.Delete(path); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
        }

        private static void DeleteFiles(string dir, params string[] names)
        {
            foreach (string f in names) SafeDeleteFile(Path.Combine(dir, f));
        }

        private static void KillProcessesByName(string name, int waitMs = 0)
        {
            try
            {
                foreach (Process p in Process.GetProcessesByName(name))
                    using (p) { try { if (!p.HasExited) { p.Kill(); if (waitMs > 0) p.WaitForExit(waitMs); } } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
        }

        private static bool HasRunningProcess(params string[] names)
        {
            try
            {
                foreach (string n in names)
                {
                    Process[] procs = Process.GetProcessesByName(n);
                    bool any = procs != null && procs.Length > 0;
                    if (procs != null) foreach (Process p in procs) { try { p.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } }
                    if (any) return true;
                }
                return false;
            }
            catch { return true; }
        }

        private static void QueryWmiProcesses(string whereClause, Action<int, string> onProc)
        {
            Platform.Host.QueryWmiProcesses(whereClause, onProc);
        }

        private static bool IsLocalPortOpen(int port, int timeoutMs = 200) { return ProbeTcp("127.0.0.1", port, timeoutMs); }

        private static bool ProbeTcp(string host, int port, int timeoutMs)
        {
            try
            {
                using (var c = InProcessProxyServer.ConnectWithTimeout(host, port, timeoutMs, "timeout"))
                    return true;
            }
            catch { return false; }
        }

        public int ActiveInstanceCount()
        {
            try
            {
                if (!HasRunningProcess("qemu-system-x86_64")) return 1;
                int farm = 0, total = 0;
                Platform.Host.QueryWmiProcesses("Name='qemu-system-x86_64.exe'", (pid, cmd) => {
                    total++;
                    if (cmd.IndexOf("-avd dofus-", StringComparison.OrdinalIgnoreCase) >= 0) farm++;
                });
                return Math.Max(1, farm > 0 ? farm : total);
            }
            catch { return 1; }
        }

        public HashSet<string> GetLiveSerials()
        {
            bool ignored;
            return GetLiveSerials(out ignored);
        }

        private HashSet<string> GetLiveSerials(out bool anyEmulator)
        {
            var live = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            anyEmulator = HasRunningProcess("qemu-system-x86_64", "emulator");
            if (!anyEmulator) return live;
            using (var sr = new StringReader(Adb("", "devices") ?? ""))
            {
                for (string line; (line = sr.ReadLine()) != null;)
                {
                    string[] p = line.Trim().Split(new[] { '\t', ' ' }, StringSplitOptions.RemoveEmptyEntries);
                    if (p.Length >= 2 && p[0].StartsWith("emulator-") &&
                        (p[1].Equals("device", StringComparison.OrdinalIgnoreCase) ||
                         p[1].Equals("offline", StringComparison.OrdinalIgnoreCase) ||
                         p[1].Equals("connecting", StringComparison.OrdinalIgnoreCase)))
                        live.Add(p[0].Trim());
                }
            }
            return live;
        }

        public void StopInstance(string serial, string name)
        {
            Log(string.Format("Stopping {0} ({1})...", name, serial));
            int pNum = portFromSerial(serial);
            if (pNum > 0) BumpLaunchGen(pNum);
            lock (_cdpLock)
            {
                CancellationTokenSource cts;
                if (_cdpSessions.TryGetValue(serial, out cts)) { try { cts.Cancel(); cts.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } _cdpSessions.Remove(serial); }
            }
            if (pNum > 0)
            {
                StopProxy(NetworkSettings.For(AppBaseDir).BasePort + Math.Max(0, (pNum - NetworkSettings.AdbBasePort) / 2));
                try { Adb(serial, string.Format("forward --remove tcp:{0}", pNum + 4000)); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            }
            try { AdbShell(serial, "sync"); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            try { Adb(serial, "emu kill"); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            int qemuPid = FindEmuPidForInstance(name, pNum);
            if (qemuPid > 0)
            {
                try
                {
                    using (Process p = Process.GetProcessById(qemuPid)) {
                        if (!p.WaitForExit(12000)) { KillProcessForInstanceFast(name, pNum); }
                    }
                }
                catch { KillProcessForInstanceFast(name, pNum); }
            }
            else
            {
                KillProcessForInstanceFast(name, pNum);
            }
            CleanLocks(Path.Combine(AvdHome, name + ".avd"));
        }

        private int portFromSerial(string serial)
        {
            int p;
            return (!string.IsNullOrEmpty(serial) && serial.StartsWith("emulator-") && int.TryParse(serial.Substring(9), out p)) ? p : 0;
        }

        private void KillProcessForInstanceFast(string name, int port)
        {
            try
            {
                int qemuPid = FindEmuPidForInstance(name, port);
                if (qemuPid <= 0) return;
                var pids = new HashSet<int> { qemuPid };
                foreach (int child in Platform.Host.GetChildProcesses(qemuPid)) pids.Add(child);
                foreach (int pid in pids) {
                    try { using (Process p = Process.GetProcessById(pid)) { if (!p.HasExited) { p.Kill(); p.WaitForExit(1500); } } } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
        }

        private int FindEmuPidForInstance(string name, int port)
        {
            int found = -1;
            Platform.Host.QueryWmiProcesses("Name='qemu-system-x86_64.exe' OR Name='emulator.exe'", (pid, cl) => {
                if (found <= 0 && MatchesInstanceCmdLine(cl, name, port)) found = pid;
            });
            if (found <= 0)
            {
                int cachedVal;
                lock (_pidCacheLock) { if (_cachedPortToPid.TryGetValue(port, out cachedVal)) found = cachedVal; }
            }
            return found;
        }

        private static bool MatchesInstanceCmdLine(string cl, string name, int port)
        {
            return (!string.IsNullOrEmpty(name) && cl.IndexOf("-avd " + name, StringComparison.OrdinalIgnoreCase) >= 0) || cl.Contains("-port " + port);
        }

        private void KillProcessForInstance(string name, int port)
        {
            Platform.Host.QueryWmiProcesses("Name='qemu-system-x86_64.exe' OR Name='emulator.exe'", (pid, cl) => {
                if (MatchesInstanceCmdLine(cl, name, port)) {
                    try { using (Process p = Process.GetProcessById(pid)) { p.Kill(); p.WaitForExit(1500); } } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                }
            });
        }

        private Process StartEmulatorProcess(string emuArgs, bool minimized)
        {
            var psi = new ProcessStartInfo {
                FileName = EmulatorPath, Arguments = emuArgs, WorkingDirectory = Path.Combine(SdkRoot, "emulator"),
                CreateNoWindow = true, UseShellExecute = false, WindowStyle = minimized ? ProcessWindowStyle.Minimized : ProcessWindowStyle.Hidden
            };
            psi.EnvironmentVariables["ANDROID_SDK_ROOT"] = SdkRoot;
            psi.EnvironmentVariables["ANDROID_HOME"] = SdkRoot;
            psi.EnvironmentVariables["ANDROID_AVD_HOME"] = AvdHome;
            psi.EnvironmentVariables["ANDROID_SDK_HOME"] = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            psi.EnvironmentVariables["ANDROID_EMULATOR_METRICS_ENABLED"] = "0";
            try {
                string avdName = MatchVal(RxAvdArg, emuArgs);
                if (!string.IsNullOrEmpty(avdName)) {
                    string logDir = Path.Combine(AvdHome, avdName + ".avd");
                    if (Directory.Exists(logDir)) {
                        string logFile = Path.Combine(logDir, "emulator-console.log");
                        try { var fi = new FileInfo(logFile); if (fi.Exists && fi.Length > 8L * 1024 * 1024) fi.Delete(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                        psi.RedirectStandardOutput = psi.RedirectStandardError = true;
                        var logged = new Process { StartInfo = psi };
                        StreamWriter writer = null;
                        try {
                            writer = new StreamWriter(logFile, true, Encoding.UTF8) { AutoFlush = true };
                            StreamWriter w = writer;
                            object logGate = new object();
                            long written = 0;
                            try { written = new FileInfo(logFile).Length; } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                            const long logCap = 8L * 1024 * 1024;
                            DataReceivedEventHandler onData = delegate(object s, DataReceivedEventArgs e) {
                                if (e.Data == null) return;
                                try {
                                    lock (logGate) {
                                        if (written >= logCap) return;
                                        w.WriteLine(e.Data);
                                        written += e.Data.Length + 2;
                                    }
                                } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                            };
                            logged.OutputDataReceived += onData;
                            logged.ErrorDataReceived += onData;
                            logged.EnableRaisingEvents = true;
                            logged.Exited += delegate { try { w.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } };
                            if (logged.Start()) { logged.BeginOutputReadLine(); logged.BeginErrorReadLine(); return logged; }
                            try { writer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                        } catch { if (writer != null) { try { writer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } } }
                    }
                }
            } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            return Process.Start(psi);
        }

        private bool IsInstanceProcessAlive(Process launcherProc, string name, int port)
        {
            try { if (launcherProc != null && !launcherProc.HasExited) return true; } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            bool alive = false;
            Platform.Host.QueryWmiProcesses("Name='qemu-system-x86_64.exe'", (pid, cl) => {
                if (!alive && MatchesInstanceCmdLine(cl, name, port)) {
                    lock (_pidCacheLock) _cachedPortToPid[port] = pid;
                    alive = true;
                }
            });
            return alive;
        }

        public void CleanLocks(string avdDir)
        {
            try {
                if (!Directory.Exists(avdDir)) return;
                foreach (string f in Directory.EnumerateFiles(avdDir, "*.lock")) SafeDeleteFile(f);
                foreach (string d in Directory.EnumerateDirectories(avdDir, "*.lock")) ForceDeleteDirectory(d);
                foreach (string f in Directory.EnumerateFiles(avdDir, "*.qcow2.qcow2")) SafeDeleteFile(f);
                SafeDeleteFile(Path.Combine(avdDir, "multiinstance.lock"));
                SafeDeleteFile(Path.Combine(avdDir, "hardware-qemu.ini"));
                string snapDir = Path.Combine(avdDir, "snapshots", "default_boot");
                string ramDirty = Path.Combine(snapDir, "ram.img.dirty");
                string snapPb = Path.Combine(snapDir, "snapshot.pb");
                if (File.Exists(ramDirty) || (File.Exists(snapPb) && new FileInfo(snapPb).Length < 512)) {
                    ForceDeleteDirectory(Path.Combine(avdDir, "snapshots"));
                }
            } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
        }

        public void InvalidateWarmSnapshot(string name)
        {
            if (string.IsNullOrEmpty(name)) return;
            string avdDir = Path.Combine(AvdHome, name + ".avd");
            if (!Directory.Exists(avdDir)) return;
            SafeDeleteFile(Path.Combine(avdDir, "cold_run_completed.flag"));
            ForceDeleteDirectory(Path.Combine(avdDir, "snapshots"));
        }

        public void EnsureOverlay(string avdDir)
        {
            Directory.CreateDirectory(avdDir);
            PurgeIncompleteSnapshots(avdDir);
            if (!File.Exists(GoldenMasterPath)) {
                string tplZip = Path.Combine(AppBaseDir, "template.zip");
                if (File.Exists(tplZip)) {
                    try {
                        string tplDir = Directory.CreateDirectory(Path.Combine(AvdHome, "dofus-template.avd")).FullName;
                        using (ZipArchive za = ZipFile.OpenRead(tplZip)) {
                            foreach (ZipArchiveEntry e in za.Entries.Where(x => !string.IsNullOrEmpty(x.Name))) {
                                string dest;
                                try { dest = Path.GetFullPath(Path.Combine(tplDir, e.FullName.Replace('/', '\\'))); } catch { continue; }
                                if (!dest.StartsWith(tplDir + "\\", StringComparison.OrdinalIgnoreCase)) continue;
                                string parent = Path.GetDirectoryName(dest);
                                if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
                                e.ExtractToFile(dest, true);
                            }
                        }
                        string candGolden = Path.Combine(tplDir, "userdata-golden.img");
                        if (File.Exists(candGolden)) GoldenMasterPath = candGolden;
                    } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                }
            }
            if (!File.Exists(GoldenMasterPath)) return;
            try { File.SetAttributes(GoldenMasterPath, FileAttributes.Normal); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            string v23Flag = Path.Combine(avdDir, "v23_blackscreen_fixed.flag");
            bool isV23Migrated = File.Exists(v23Flag);
            if (!isV23Migrated) {
                try {
                    ForceDeleteDirectory(Path.Combine(avdDir, "snapshots"));
                    DeleteFiles(avdDir, "cold_run_completed.flag", "emulator-user.ini", "encryptionkey.img.qcow2", "cache.img.qcow2");
                    string slotName = Path.GetFileNameWithoutExtension(avdDir);
                    DeviceProfile prof = GetInstancePhoneModel(slotName);
                    string serialNo = (prof.SerialPrefix ?? "R58M") + Guid.NewGuid().ToString("N").Substring(0, 8).ToUpperInvariant();
                    string cn = null, aId = null, mac = null, prx = null, pm = null;
                    ReadIdentity(avdDir, ref cn, ref serialNo, ref aId, ref mac, ref prx, ref pm);
                    int rMb = 1024, nCores = 1;
                    string cfgFile = Path.Combine(avdDir, "config.ini");
                    ReadConfigRamCores(cfgFile, ref rMb, ref nCores);
                    File.WriteAllText(Path.Combine(avdDir, "system.prop"), FarmEngine.GenerateSystemProp(prof, serialNo, nCores), Encoding.ASCII);
                    UpdateConfigIni(cfgFile, slotName, rMb, nCores, prof);
                    File.WriteAllText(v23Flag, DateTime.UtcNow.ToString("o"), Encoding.ASCII);
                } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            }
            try { File.WriteAllText(Path.Combine(avdDir, "quickbootChoice.ini"), "saveOnExit = true\r\n", Encoding.ASCII); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            try {
                string emuUserIni = Path.Combine(avdDir, "emulator-user.ini");
                if (File.Exists(emuUserIni)) {
                    string euText = File.ReadAllText(emuUserIni, Encoding.UTF8);
                    if (euText.Contains("window.scale = -1") || euText.Contains("window.x = -"))
                        File.WriteAllText(emuUserIni, "window.x = 80\r\nwindow.y = 80\r\n", Encoding.ASCII);
                }
            } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            try { File.SetAttributes(GoldenMasterPath, FileAttributes.ReadOnly); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            try {
                string tplDir = Path.GetDirectoryName(GoldenMasterPath), sysImgDir = !string.IsNullOrEmpty(SdkRoot) ? Path.Combine(SdkRoot, SysImgSubPath) : "";
                foreach (string aux in AuxImages) {
                    string dstAux = Path.Combine(avdDir, aux);
                    if (!File.Exists(dstAux) || (aux.Equals("encryptionkey.img", StringComparison.OrdinalIgnoreCase) && !isV23Migrated)) {
                        string src = new[] { !string.IsNullOrEmpty(tplDir) ? Path.Combine(tplDir, aux) : "", !string.IsNullOrEmpty(sysImgDir) ? Path.Combine(sysImgDir, aux) : "" }
                            .FirstOrDefault(p => !string.IsNullOrEmpty(p) && File.Exists(p));
                        if (src != null) { try { if (File.Exists(dstAux)) File.SetAttributes(dstAux, FileAttributes.Normal); File.Copy(src, dstAux, true); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); } }
                    }
                }
            } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
            if (File.Exists(QemuImgPath)) {
                string emuQcow2 = Path.Combine(avdDir, "userdata-qemu.img.qcow2");
                bool needQcow2 = !File.Exists(emuQcow2) || new FileInfo(emuQcow2).Length == 0;
                if (!needQcow2) {
                    try {
                        string infoOut = RunCommand(QemuImgPath, "info \"userdata-qemu.img.qcow2\"", 8000, avdDir);
                        if (!string.IsNullOrEmpty(infoOut)) {
                            string infoLower = infoOut.ToLowerInvariant();
                            if (infoLower.Contains("error") || infoLower.Contains("corrupt"))
                                needQcow2 = true;
                        }
                    } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                }
                if (needQcow2) {
                    try {
                        DeleteFiles(avdDir, "userdata-qemu.img.qcow2", "userdata-qemu.img.qcow2.qcow2", "encryptionkey.img.qcow2", "cache.img.qcow2", "cold_run_completed.flag");
                        ForceDeleteDirectory(Path.Combine(avdDir, "snapshots"));
                        string tgtRaw = Path.Combine(avdDir, "userdata-qemu.img");
                        if (!File.Exists(tgtRaw) && File.Exists(GoldenMasterPath)) {
                            LinkOrCopyFile(GoldenMasterPath, tgtRaw);
                        }
                        string goldenQcow2 = GetGoldenOverlayPath();
                        string backingFile = File.Exists(tgtRaw) ? tgtRaw : GoldenMasterPath;
                        if (!string.IsNullOrEmpty(goldenQcow2) && File.Exists(goldenQcow2) && new FileInfo(goldenQcow2).Length > 1024 * 1024) {
                            File.Copy(goldenQcow2, emuQcow2, true);
                            try { File.WriteAllText(Path.Combine(avdDir, "sanitize_session.flag"), "1", Encoding.UTF8); } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                            RebaseAndCheckQcow2(avdDir, backingFile, emuQcow2);
                        } else {
                            CreateQcow2Overlay(avdDir, backingFile, "userdata-qemu.img.qcow2", 30000, true);
                        }
                        foreach (string aux in new[] { "encryptionkey.img", "cache.img" }) {
                            string auxSrc = Path.Combine(avdDir, aux);
                            if (File.Exists(auxSrc)) CreateQcow2Overlay(avdDir, auxSrc, aux + ".qcow2", 10000, false);
                        }
                    } catch (Exception ex) { Debug.WriteLine("[WARN] farmengine: " + ex.Message); }
                }
            }
        }

        public List<InstanceModel> GetInstances(bool allowCachedLive = false)
        {
            var list = new List<InstanceModel>();
            if (!Directory.Exists(AvdHome)) return list;
            bool anyEmulator;
            HashSet<string> live = LiveSerialsFor(allowCachedLive, out anyEmulator);
            Dictionary<int, int> portToPid = null;
            if (anyEmulator || live.Count > 0) {
                Dictionary<int, int> scan = null;
                double scanTtl = allowCachedLive ? LiveScanCacheMs : 2000;
                lock (_qemuScanLock) {
                    if (_qemuScanCache != null && (DateTime.UtcNow - _qemuScanCacheUtc).TotalMilliseconds < scanTtl) scan = _qemuScanCache;
                }
                if (scan == null) {
                    var fresh = new Dictionary<int, int>();
                    Platform.Host.QueryWmiProcesses("Name='qemu-system-x86_64.exe'", (qPid, cmd) => {
                        if (cmd.IndexOf("-avd dofus-", StringComparison.OrdinalIgnoreCase) < 0) return;
                        Match mp = RxQemuPort.Match(cmd);
                        if (mp.Success) fresh[int.Parse(mp.Groups[1].Value)] = qPid;
                    });
                    scan = fresh;
                    lock (_qemuScanLock) { _qemuScanCache = fresh; _qemuScanCacheUtc = DateTime.UtcNow; }
                }
                portToPid = scan;
                foreach (var kv in scan) {
                    live.Add("emulator-" + kv.Key);
                    lock (_pidCacheLock) _cachedPortToPid[kv.Key] = kv.Value;
                    PriorityGovernor.RegisterInstancePid(kv.Value, Math.Max(0, (kv.Key - NetworkSettings.AdbBasePort) / 2), 1);
                }
            } else {
                lock (_pidCacheLock) _cachedPortToPid.Clear();
                lock (_qemuScanLock) { _qemuScanCache = null; }
            }
            int poolCount = FarmEngine.GetProxyPoolCount();
            foreach (string d in Directory.GetDirectories(AvdHome, "dofus-*.avd").OrderBy(x => x, StringComparer.Ordinal)) {
                string name = Path.GetFileNameWithoutExtension(d);
                if (name.Equals("dofus-template", StringComparison.OrdinalIgnoreCase)) continue;
                int idx = ParseSlotIdx(name), port = NetworkSettings.AdbBasePort + 2 * (idx - 1), pid = 0;
                string serial = "emulator-" + port;
                InstanceFacts facts = FactsFor(d, name, idx, allowCachedLive);
                bool isRunning = live.Contains(serial);
                if (isRunning) { if (portToPid != null) portToPid.TryGetValue(port, out pid); if (pid > 0) PriorityGovernor.RegisterInstancePid(pid, idx - 1, facts.Cores); }
                string proxyDisplay;
                if (FarmEngine.HasManualProxy(facts.Proxy)) {
                    proxyDisplay = facts.Proxy.StartsWith("[") ? facts.Proxy : ("[🌐] " + facts.Proxy);
                } else {
                    if (poolCount > 0)
                        proxyDisplay = string.Format("[🎲 Auto-Random] ({0} in pool)", poolCount);
                    else
                        proxyDisplay = "[⚡] Accelerator (Direct / proxies.txt empty)";
                }
                list.Add(new InstanceModel {
                    Name = name, CustomName = facts.CustomName, DisplayName = facts.CustomName,
                    Port = port, RamMb = facts.RamMb, Cores = facts.Cores,
                    IsRunning = isRunning, Pid = pid, Proxy = proxyDisplay,
                    PhoneModelId = facts.PhoneModelId, PhoneModelName = facts.PhoneModelName,
                    IsWarmReady = facts.Warm
                });
            }
            return list;
        }

        private HashSet<string> LiveSerialsFor(bool allowCachedLive, out bool anyEmulator)
        {
            if (allowCachedLive) {
                lock (_liveCacheLock) {
                    if (_liveSerialsCache != null
                        && (DateTime.UtcNow - _liveSerialsCacheUtc).TotalMilliseconds < LiveScanCacheMs) {
                        anyEmulator = _liveSerialsHadQemu;
                        return new HashSet<string>(_liveSerialsCache, StringComparer.OrdinalIgnoreCase);
                    }
                }
            }
            HashSet<string> live = GetLiveSerials(out anyEmulator);
            lock (_liveCacheLock) {
                _liveSerialsCache = new HashSet<string>(live, StringComparer.OrdinalIgnoreCase);
                _liveSerialsHadQemu = anyEmulator;
                _liveSerialsCacheUtc = DateTime.UtcNow;
            }
            return live;
        }

        private sealed class InstanceFacts {
            public int RamMb, Cores;
            public string CustomName, Proxy, PhoneModelId, PhoneModelName;
            public bool Warm;
            public DateTime At;
        }

        private InstanceFacts FactsFor(string dir, string name, int idx, bool allowCachedLive)
        {
            if (allowCachedLive) {
                lock (_factsLock) {
                    InstanceFacts cached;
                    if (_factsCache.TryGetValue(dir, out cached)
                        && (DateTime.UtcNow - cached.At).TotalMilliseconds < LiveScanCacheMs)
                        return cached;
                }
            }
            int ram = 0, cores = 0;
            ReadConfigRamCores(Path.Combine(dir, "config.ini"), ref ram, ref cores);
            string customName = "Instance #" + idx, sNo = null, aId = null, mac = null, proxy = null, model = "";
            ReadIdentity(dir, ref customName, ref sNo, ref aId, ref mac, ref proxy, ref model);
            DeviceProfile prof = string.IsNullOrEmpty(model)
                ? DeviceCatalog.GetDefaultProfileForIndex(idx) : DeviceCatalog.GetProfile(model);
            var facts = new InstanceFacts {
                RamMb = ram, Cores = cores, CustomName = customName, Proxy = proxy,
                PhoneModelId = string.IsNullOrEmpty(model) ? prof.Id : model,
                PhoneModelName = prof.DisplayName, Warm = IsInstanceWarmReady(name),
                At = DateTime.UtcNow,
            };
            lock (_factsLock) {
                if (_factsCache.Count > 256) _factsCache.Clear();
                _factsCache[dir] = facts;
            }
            return facts;
        }
    }
}
