using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using DofusFarm.Engine;
using DofusFarm.Native;

namespace DofusFarm.UI
{
    /// <summary>
    /// Farm-level operations: launch all, stop all, window layout, focus.
    /// Pure business logic with no UI control types.
    /// </summary>
    public sealed class FarmController
    {
        private readonly FarmEngine _engine;
        private readonly IClientBackend _activeBackend;
        private readonly Action<string> _log;
        private readonly Random _rng = new Random();

        public FarmController(FarmEngine engine, IClientBackend activeBackend, Action<string> log)
        {
            _engine = engine;
            _activeBackend = activeBackend;
            _log = log;
        }

        public void LaunchAll(Func<bool> isClosing, Func<bool> isFarmLaunching, Action<bool> setFarmLaunching,
            Action<string, int, int> startInstance, Func<int> getSelectedRam, Func<int> getSelectedCores)
        {
            if (isFarmLaunching()) return;
            setFarmLaunching(true);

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
                            if (isClosing() || !isFarmLaunching()) return;
                            _engine.ProvisionInstance(string.Format("dofus-{0:D2}", i), defaultRam, plannedCores, null, "Instance #" + i, "");
                        }

                        existingInsts = _engine.GetInstances();
                    }

                    _log(string.Format("Launching {0} instance(s) using backend: {1}...", existingInsts.Count,
                        _activeBackend != null ? _activeBackend.Name : "Default"));

                    foreach (InstanceModel im in existingInsts)
                    {
                        if (isClosing() || !isFarmLaunching()) return;
                        if (_activeBackend.GetState(im.Name) != ClientInstanceState.Running)
                        {
                            startInstance(im.Name, defaultRam, defaultCores);
                            int naturalStaggerMs = 2500 + _rng.Next(1300);
                            Thread.Sleep(naturalStaggerMs);
                        }
                    }
                }
                catch (Exception ex) { _log("Launch error: " + ex.Message); }
                finally
                {
                    setFarmLaunching(false);
                }
            });
        }

        public void StopAll(Action reenableStopButton, Action refreshGrid)
        {
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    if (_activeBackend != null)
                    {
                        List<InstanceModel> existingInsts = _engine.GetInstances();
                        foreach (var im in existingInsts) _activeBackend.Stop(im.Name);
                        if (_activeBackend.GetState("probe-test") == ClientInstanceState.Running)
                            _activeBackend.Stop("probe-test");
                    }

                    _engine.StopAll();
                    Thread.Sleep(500);
                    refreshGrid();
                }
                catch (Exception ex) { _log("Error stopping instances: " + ex.Message); }
                finally { reenableStopButton(); }
            });
        }

        public void ApplyWindowLayout(bool tile, Action<string> log)
        {
            if (_activeBackend != null)
            {
                if (tile) _activeBackend.TileWindows(true);
                else _activeBackend.CascadeWindows();
                log(string.Format("{0} layout applied via {1}.", tile ? "Tile" : "Cascade", _activeBackend.Name));
                return;
            }

            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    List<int> pids = _engine.GetInstances().Where(i => i.IsRunning && i.Pid > 0).Select(i => i.Pid).ToList();

                    if (pids.Count == 0)
                    {
                        Process[] procs = Process.GetProcessesByName("qemu-system-x86_64");
                        try { foreach (Process p in procs) pids.Add(p.Id); }
                        finally { foreach (Process p in procs) p.Dispose(); }
                    }

                    if (pids.Count > 0)
                    {
                        if (tile) Win32.ApplyFarmLayout(pids, true);
                        else Win32.ApplyCascadeLayout(pids);
                        log(string.Format("{0} {1} active window(s).", tile ? "Tiled" : "Cascaded", pids.Count));
                    }
                }
                catch (Exception ex) { log("Window layout error: " + ex.Message); }
            });
        }

        public void FocusInstance(InstanceModel inst, IClientBackend webViewBackend, FarmEngine engine)
        {
#if WINDOWS
            bool useWeb = _activeBackend is WebView2Backend || (webViewBackend != null && webViewBackend.GetState(inst.Name) == ClientInstanceState.Running);
#else
            bool useWeb = webViewBackend != null && webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;
#endif

            if (useWeb)
            {
                webViewBackend?.Focus(inst.Name);
            }
            else
            {
                engine.FocusInstance(inst.Port);
            }
        }
    }
}
