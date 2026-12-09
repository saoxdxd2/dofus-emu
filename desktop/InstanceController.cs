using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using DofusFarm.Engine;

namespace DofusFarm.UI
{
    /// <summary>
    /// Instance lifecycle: launch, stop, reset, delete, clone, proxy wiring.
    /// Pure business logic with no UI control types. MainForm owns the views
    /// and calls these methods.
    /// </summary>
    public sealed class InstanceController
    {
        private readonly FarmEngine _engine;
        private readonly IClientBackend _webViewBackend;
        private readonly Action<string> _log;
        private readonly Random _rng = new Random();
        private readonly ConcurrentOpGate _ops = new ConcurrentOpGate();

        public InstanceController(FarmEngine engine, IClientBackend webViewBackend, Action<string> log)
        {
            _engine = engine;
            _webViewBackend = webViewBackend;
            _log = log;
        }

        public void LaunchAll(Action<string, int, int> startInstance, Func<int> getSelectedRam, Func<int> getSelectedCores)
        {
            int defaultRam = getSelectedRam(), defaultCores = getSelectedCores();

            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    List<InstanceModel> existingInsts = _engine.GetInstances();

                    if (existingInsts.Count == 0)
                    {
                        int planned = _engine.RecommendedInstanceCount();
                        int plannedCores = _engine.RecommendedCoresPerInstance(planned);

                        for (int i = 1; i <= planned; i++)
                        {
                            _engine.ProvisionInstance(string.Format("dofus-{0:D2}", i), defaultRam, plannedCores, null, "Instance #" + i, "");
                        }

                        existingInsts = _engine.GetInstances();
                    }

                    _log(string.Format("Launching {0} instance(s) using backend: {1}...", existingInsts.Count,
                        _webViewBackend != null ? _webViewBackend.Name : "Default"));

                    foreach (InstanceModel im in existingInsts)
                    {
                        if (_webViewBackend.GetState(im.Name) != ClientInstanceState.Running)
                        {
                            startInstance(im.Name, defaultRam, defaultCores);
                            int naturalStaggerMs = 2500 + _rng.Next(1300);
                            Thread.Sleep(naturalStaggerMs);
                        }
                    }
                }
                catch (Exception ex) { _log("Launch error: " + ex.Message); }
            });
        }

        public void StopAll()
        {
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    if (_webViewBackend != null)
                    {
                        List<InstanceModel> existingInsts = _engine.GetInstances();
                        foreach (var im in existingInsts) _webViewBackend.Stop(im.Name);
                        if (_webViewBackend.GetState("probe-test") == ClientInstanceState.Running)
                            _webViewBackend.Stop("probe-test");
                    }

                    _engine.StopAll();
                    Thread.Sleep(500);
                }
                catch (Exception ex) { _log("Error stopping instances: " + ex.Message); }
            });
        }

        public void LaunchInstanceFromCommandLine(string name, Func<int> getSelectedRam, Func<int> getSelectedCores,
            Action<string, int, int> startInstance)
        {
            try
            {
                InstanceModel inst = _engine.GetInstances().FirstOrDefault(
                    x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase));
                if (inst == null) { _log("[CLI] no instance named " + name + "; nothing to launch"); return; }
                if (inst.IsRunning) { _log("[CLI] " + name + " is already running; nothing to do"); return; }
                _log("[CLI] launching " + name);
                startInstance(inst.Name, getSelectedRam(), getSelectedCores());
            }
            catch (Exception ex) { _log("[CLI] launch of " + name + " failed: " + ex.Message); }
        }

        public void ResetInstanceFromCommandLine(string name, Func<int> getSelectedRam, Func<int> getSelectedCores,
            Action<string, int, int> startInstance, Action refreshGrid)
        {
            try
            {
                InstanceModel inst = _engine.GetInstances().FirstOrDefault(
                    x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase));
                if (inst == null) { _log("[CLI] no instance named " + name + "; nothing to reset"); return; }
                if (!_ops.Begin(inst.Name)) return;
                string slot = inst.Name;
                _log("[CLI] reset " + slot + ": wiping the profile for a fresh guest");
                ThreadPool.QueueUserWorkItem(delegate
                {
                    try
                    {
                        bool relaunch = ResetInstanceProfile(inst);
                        Thread.Sleep(400);
                        if (relaunch)
                        {
                            startInstance(inst.Name, getSelectedRam(), getSelectedCores());
                            _log(string.Format("[RESET] {0}: relaunched on an empty profile - a new guest will register at the login screen", slot));
                        }
                        else
                        {
                            _log(string.Format("[RESET] {0}: the profile could not be provably removed; not relaunching", slot));
                        }
                        refreshGrid();
                    }
                    catch (Exception ex) { _log(string.Format("[RESET] {0}: {1}", slot, ex.Message)); }
                    finally { _ops.End(slot); }
                });
            }
            catch (Exception ex) { _log("[CLI] reset of " + name + " failed: " + ex.Message); }
        }

        public bool ResetInstanceProfile(InstanceModel inst)
        {
            bool wvRunning = _webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;
            if (wvRunning) _webViewBackend.Stop(inst.Name);
            else if (inst.IsRunning) _engine.StopInstance(inst.Serial, inst.Name);

            string dir = WebView2ProfileDir(inst.Name);
            bool removed = false;
            for (int attempt = 0; attempt < 30; attempt++)
            {
                try
                {
                    if (Directory.Exists(dir)) FarmEngine.ForceDeleteDirectory(dir);
                    removed = !Directory.Exists(dir);
                }
                catch { removed = !Directory.Exists(dir); }
                if (removed) break;
                Thread.Sleep(500);
            }

            if (!removed)
            {
                _log(string.Format("[RESET] {0}: profile is still locked, refusing to relaunch on old data ({1})", inst.Name, dir));
                return false;
            }

            try
            {
                Directory.CreateDirectory(dir);
                File.WriteAllText(Path.Combine(dir, "force_fresh_identity.flag"), "1");
            }
            catch (Exception ex)
            {
                _log(string.Format("[RESET] {0}: could not prepare the empty profile: {1}", inst.Name, ex.Message));
                return false;
            }

            ResetInstanceDeviceIdentity(inst.Name);
            _log(string.Format("[RESET] {0}: profile wiped ({1}); old guest identity and session are gone", inst.Name, dir));
            return true;
        }

        private void ResetInstanceDeviceIdentity(string slot)
        {
            if (string.IsNullOrEmpty(slot)) return;
            string[] paths = new string[]
            {
                Path.Combine(NetworkSettings.AppBase, "asset_cache", "identity", slot + ".txt"),
                Path.Combine(NetworkSettings.AppDataRoot, "objectives." + slot + ".json"),
            };
            foreach (string path in paths)
            {
                try
                {
                    if (!File.Exists(path)) continue;
                    File.Delete(path);
                    _log("[RESET] " + slot + ": cleared " + Path.GetFileName(path));
                }
                catch (Exception ex)
                {
                    _log(string.Format("[RESET] {0}: could not clear {1}: {2}", slot, Path.GetFileName(path), ex.Message));
                }
            }
        }

        private static string WebView2ProfileDir(string slot)
        {
            return Path.Combine(NetworkSettings.AppDataRoot, "webview2_profiles", slot);
        }

        public static string NormalizeProxyForComparison(string raw)
        {
            if (!FarmEngine.HasManualProxy(raw)) return "";
            string s = (raw ?? "").Trim();
            if (s.StartsWith("[🌐] ")) s = s.Substring(5).Trim();
            return s;
        }

        private sealed class ConcurrentOpGate
        {
            private readonly ConcurrentDictionary<string, byte> _ops = new ConcurrentDictionary<string, byte>(StringComparer.OrdinalIgnoreCase);
            public bool Begin(string key) { return !string.IsNullOrEmpty(key) && _ops.TryAdd(key, 0); }
            public void End(string key) { byte b; if (!string.IsNullOrEmpty(key)) _ops.TryRemove(key, out b); }
        }
    }
}
