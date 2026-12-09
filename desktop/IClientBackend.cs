using System;
using System.Collections.Generic;

namespace DofusFarm.Engine
{
    public enum BackendType
    {
        AndroidEmulator,
        WebView2Standalone
    }

    public class ClientDiagnostics
    {
        public string InstanceId { get; set; }
        public BackendType Backend { get; set; }
        public ClientInstanceState State { get; set; }
        public double WorkingSetMb { get; set; }
        public double PrivateCommitMb { get; set; }
        public double CpuPercent { get; set; }
        public string Details { get; set; }
        public DateTime Timestamp { get; set; }

        public ClientDiagnostics()
        {
            Timestamp = DateTime.UtcNow;
            Details = "";
        }
    }

    public interface IClientBackend : IDisposable
    {
        string Name { get; }
        BackendType Type { get; }

        bool IsSupported(out string failureReason);
        void Initialize();
        void Start(ClientLaunchOptions options);
        void Stop(string instanceId);
        void Focus(string instanceId);
        ClientInstanceState GetState(string instanceId);
        ClientDiagnostics GetDiagnostics(string instanceId);
        void TileWindows(bool edgeToEdge);
        void CascadeWindows();
        ICollection<string> GetActiveInstanceIds();
        List<int> GetAllBrowserProcessIds();

        // Browser process of the window the user is actually in, or 0. The
        // governor needs this to prioritise the right client: the client window
        // is owned by the host process, so GetForegroundWindow's PID can never
        // name a browser process.
        int GetActiveBrowserProcessId();

        event Action<string> OnLog;
        event Action<string, ClientInstanceState> OnStateChanged;
    }
}
