using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;

namespace DofusFarm.Engine
{
    public abstract class BackendBase : IClientBackend
    {
        protected readonly ConcurrentDictionary<string, ClientInstanceState> _states =
            new ConcurrentDictionary<string, ClientInstanceState>(StringComparer.OrdinalIgnoreCase);

        public event Action<string> OnLog;
        public event Action<string, ClientInstanceState> OnStateChanged;
        public event Action<string, string> OnAiRequest;

        public abstract string Name { get; }

        public virtual BackendType Type { get { return BackendType.WebView2Standalone; } }

        public abstract bool IsSupported(out string failureReason);
        public abstract void Initialize();
        public abstract void Start(ClientLaunchOptions options);
        public abstract void Stop(string instanceId);
        public abstract void Focus(string instanceId);
        public abstract ICollection<string> GetActiveInstanceIds();
        public abstract ClientDiagnostics GetDiagnostics(string instanceId);
        public abstract void TileWindows(bool edgeToEdge);
        public abstract void CascadeWindows();
        public abstract List<int> GetAllBrowserProcessIds();
        public abstract int GetActiveBrowserProcessId();

        public virtual void Dispose()
        {
            _states.Clear();
        }

        public ClientInstanceState GetState(string instanceId)
        {
            if (string.IsNullOrEmpty(instanceId)) return ClientInstanceState.Stopped;
            return _states.TryGetValue(instanceId, out var state) ? state : ClientInstanceState.Stopped;
        }

        protected virtual void Log(string msg)
        {
            try { OnLog?.Invoke(msg); } catch (Exception ex) { Debug.WriteLine("[WARN] BackendBase: " + ex.Message); }
        }

        protected void SetState(string instanceId, ClientInstanceState newState)
        {
            _states[instanceId] = newState;
            try { OnStateChanged?.Invoke(instanceId, newState); } catch (Exception ex) { Debug.WriteLine("[WARN] BackendBase: " + ex.Message); }
        }

        protected bool RaiseAiRequest(string instanceId, string action)
        {
            var handler = OnAiRequest;
            if (handler != null)
            {
                try { handler.Invoke(instanceId, action); } catch (Exception ex) { Debug.WriteLine("[WARN] BackendBase: " + ex.Message); }
                return true;
            }
            return false;
        }
    }
}
