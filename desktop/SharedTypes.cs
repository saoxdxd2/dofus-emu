using DofusFarm.Engine;

namespace DofusFarm
{
    public enum ClientInstanceState
    {
        Stopped,
        Starting,
        Running,
        Stopping,
        Faulted
    }

    public class ClientLaunchOptions
    {
        public string InstanceId { get; set; }
        public string DisplayName { get; set; }
        public int SlotPort { get; set; }
        public int RamMb { get; set; }
        public int Cores { get; set; }
        public string Proxy { get; set; }
        public string EntryUrl { get; set; }
        public string UserDataDirectory { get; set; }

        // Coherent mobile blackbox properties
        public DeviceProfile Profile { get; set; }
        public string DeviceSerial { get; set; }
        public string DeviceUuid { get; set; }
        public string DisguiseScript { get; set; }
        public int ProxyPort { get; set; }

        // Account credentials pool
        public string AccountLogin { get; set; }
        public string AccountPassword { get; set; }

        // The final tiled geometry this launch belongs to. Launch All supplies the
        // batch size so the first window is already at its final cell when the page
        // boots; zero means "infer from the forms currently active".
        public int LayoutSlotCount { get; set; }
        public int LayoutSlotIndex { get; set; }

        // Shared asset cache directory (relay cache + wizAssets mirror).
        public string CacheDir { get; set; }

        // CPU & rendering optimizations
        public bool EnableBackgroundThrottling { get; set; }
        public int TargetFps { get; set; }

        // Dynamic client & server protocol versioning
        public string AppVersion { get; set; }
        public string BuildVersion { get; set; }
        public string VersionCode { get; set; }

        public ClientLaunchOptions()
        {
            RamMb = 1024;
            Cores = 1;
            TargetFps = 60;
            EnableBackgroundThrottling = false;
            LayoutSlotIndex = -1;
        }
    }
}
