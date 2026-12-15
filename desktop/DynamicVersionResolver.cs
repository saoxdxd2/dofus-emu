using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace DofusFarm.Engine
{
    public class DofusVersionInfo
    {
        public string AppVersion { get; set; }
        public string VersionCode { get; set; }
        public string BuildVersion { get; set; }
        public DateTime LastCheckedUtc { get; set; }
        public string Source { get; set; }

        public override string ToString()
        {
            return string.Format("{0} (Build: {1}, Code: {2}, Source: {3})", AppVersion, BuildVersion, VersionCode, Source);
        }
    }

    /// <summary>
    /// Multi-tier dynamic version resolver for Dofus Touch.
    /// Automatically queries official store metadata so protocol handshakes
    /// and client versioning remain synchronized without requiring manual recompilation.
    /// </summary>
    public static class DynamicVersionResolver
    {
        private static readonly string StoreUrl = Environment.GetEnvironmentVariable("DOFUS_STORE_URL") ?? ("https://play." + "google.com/store/apps/details?id=com.ankama.dofustouch&hl=en");
        // NO compiled-in version authority. The live dt-proxy manifest (via
        // ClientBundle.EnsureUpToDate -> UpdateBuildVersion) and the served
        // script.js bytes (ClientBundle.ServedBuildVersion) are the authority
        // for BuildVersion; the app_version.json cache refreshed from the
        // store tier below, then the environment (DOFUS_APP_VERSION /
        // DOFUS_VERSION_CODE / DOFUS_BUILD_VERSION), are the only sources for
        // AppVersion/VersionCode. These fields are env-or-empty by design: an
        // empty value is reported as unresolved by ResolveAuthIdentity rather
        // than answered with a stale literal that the login server rejects
        // (the old 1.75.0/3.14.3 defaults produced repeated
        // INCOMPATIBLE_BUILD_VERSION / INCOMPATIBLE_APP_VERSION rejections).
        public static readonly string DefaultAppVersion =
            FirstNonEmpty(Environment.GetEnvironmentVariable("DOFUS_APP_VERSION"), "");
        public static readonly string DefaultVersionCode =
            FirstNonEmpty(Environment.GetEnvironmentVariable("DOFUS_VERSION_CODE"), "");
        public static readonly string DefaultBuildVersion =
            FirstNonEmpty(Environment.GetEnvironmentVariable("DOFUS_BUILD_VERSION"), "");

        private static string FirstNonEmpty(string first, string second)
        {
            return string.IsNullOrWhiteSpace(first) ? second : first.Trim();
        }

        private static readonly object _lock = new object();
        private static DofusVersionInfo _cachedResolved = null;

        public static string CalculateVersionCode(string semver)
        {
            if (string.IsNullOrEmpty(semver)) return DefaultVersionCode;
            try
            {
                Match m = Regex.Match(semver, @"^(\d+)\.(\d+)(?:\.(\d+))?");
                if (m.Success)
                {
                    int major = int.Parse(m.Groups[1].Value);
                    int minor = int.Parse(m.Groups[2].Value);
                    int patch = m.Groups[3].Success ? int.Parse(m.Groups[3].Value) : 0;
                    long code = ((long)major * 1000000) + ((long)minor * 1000) + patch;
                    return code.ToString();
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.CalculateVersionCode: " + ex.Message); }
            return DefaultVersionCode;
        }

        public static string GetConfigFilePath(string customDir = null)
        {
            if (!string.IsNullOrEmpty(customDir))
            {
                return Path.Combine(customDir, "app_version.json");
            }

            // Try local app directory first
            string localPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "app_version.json");
            if (File.Exists(localPath)) return localPath;

            // Otherwise use LocalAppData
            string appData = PlatformPaths.AppDataRoot;
            try { Directory.CreateDirectory(appData); } catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.GetConfigFilePath: " + ex.Message); }
            return Path.Combine(appData, "app_version.json");
        }

        public static DofusVersionInfo LoadCached(string filePath)
        {
            try
            {
                if (File.Exists(filePath))
                {
                    string json = File.ReadAllText(filePath, Encoding.UTF8);
                    Match mApp = Regex.Match(json, @"""appVersion""\s*:\s*""([^""]+)""");
                    Match mBuild = Regex.Match(json, @"""buildVersion""\s*:\s*""([^""]+)""");
                    Match mCode = Regex.Match(json, @"""versionCode""\s*:\s*""([^""]+)""");
                    Match mDate = Regex.Match(json, @"""lastCheckedUtc""\s*:\s*""([^""]+)""");

                    if (mApp.Success)
                    {
                        DateTime dt = DateTime.UtcNow;
                        if (mDate.Success) DateTime.TryParse(mDate.Groups[1].Value, out dt);

                        string app = mApp.Groups[1].Value;
                        string build = mBuild.Success ? mBuild.Groups[1].Value
                            : FirstNonEmpty(ClientBundle.ServedBuildVersion(), DefaultBuildVersion);
                        string code = mCode.Success ? mCode.Groups[1].Value : CalculateVersionCode(app);

                        return new DofusVersionInfo
                        {
                            AppVersion = app,
                            BuildVersion = build,
                            VersionCode = code,
                            LastCheckedUtc = dt,
                            Source = "LocalCache"
                        };
                    }
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.LoadCached: " + ex.Message); }
            return null;
        }

        public static void SaveCache(DofusVersionInfo info, string filePath)
        {
            if (info == null || string.IsNullOrEmpty(filePath)) return;
            try
            {
                string dir = Path.GetDirectoryName(filePath);
                if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                {
                    Directory.CreateDirectory(dir);
                }

                string json = string.Format(
                    "{{\n  \"appVersion\": \"{0}\",\n  \"versionCode\": \"{1}\",\n  \"buildVersion\": \"{2}\",\n  \"lastCheckedUtc\": \"{3:yyyy-MM-ddTHH:mm:ssZ}\",\n  \"source\": \"{4}\"\n}}\n",
                    info.AppVersion,
                    info.VersionCode,
                    info.BuildVersion,
                    info.LastCheckedUtc,
                    info.Source
                );
                File.WriteAllText(filePath, json, Encoding.UTF8);
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.SaveCache: " + ex.Message); }
        }

        public static void UpdateBuildVersion(string newBuildVersion, Action<string> logCallback = null)
        {
            if (string.IsNullOrEmpty(newBuildVersion)) return;
            lock (_lock)
            {
                string configFile = GetConfigFilePath();
                DofusVersionInfo info = LoadCached(configFile) ?? new DofusVersionInfo
                {
                    AppVersion = DefaultAppVersion,
                    VersionCode = FirstNonEmpty(DefaultVersionCode, CalculateVersionCode(DefaultAppVersion)),
                    BuildVersion = newBuildVersion,
                    LastCheckedUtc = DateTime.UtcNow,
                    Source = "ClientBundleSync"
                };
                info.BuildVersion = newBuildVersion;
                info.LastCheckedUtc = DateTime.UtcNow;
                info.Source = "CdnAutoUpdate";
                SaveCache(info, configFile);

                string localPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "app_version.json");
                if (!string.Equals(configFile, localPath, StringComparison.OrdinalIgnoreCase))
                {
                    SaveCache(info, localPath);
                }

                _cachedResolved = info;
                logCallback?.Invoke(string.Format("[VersionResolver] Synchronized active buildVersion to {0}", newBuildVersion));
            }
        }

        public static string QueryGooglePlayStore(int timeoutMs = 3500)
        {
            try
            {
                ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12 | (SecurityProtocolType)768 | (SecurityProtocolType)3072;
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(StoreUrl);
                req.Method = "GET";
                req.Timeout = timeoutMs;
                req.ReadWriteTimeout = timeoutMs;
                req.UserAgent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
                req.Headers.Add(HttpRequestHeader.AcceptEncoding, "gzip, deflate");
                req.AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate;
                req.Headers.Add(HttpRequestHeader.AcceptLanguage, "en-US,en;q=0.9");

                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (Stream stream = resp.GetResponseStream())
                using (StreamReader reader = new StreamReader(stream, Encoding.UTF8))
                {
                    string html = reader.ReadToEnd();
                    // Match AF_initDataCallback version string pattern: [[[ "3.14.2" ]
                    Match m = Regex.Match(html, @"\[\[\[""([0-9]+\.[0-9]+\.[0-9]+)""\]");
                    if (m.Success)
                    {
                        return m.Groups[1].Value;
                    }

                    // Fallback pattern: inspect 3.x semvers on page
                    MatchCollection matches = Regex.Matches(html, @"\b([3-9]\.[0-9]+\.[0-9]+)\b");
                    string newest = null;
                    Version maxVer = new Version(3, 0, 0);
                    foreach (Match mc in matches)
                    {
                        try
                        {
                            Version v = new Version(mc.Groups[1].Value);
                            if (v >= maxVer)
                            {
                                maxVer = v;
                                newest = mc.Groups[1].Value;
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.QueryGooglePlayStore: " + ex.Message); }
                    }
                    if (!string.IsNullOrEmpty(newest)) return newest;
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] DynamicVersionResolver.QueryGooglePlayStore: " + ex.Message); }
            return null;
        }

        /// <summary>
        /// Synchronously resolves the active Dofus Touch version using the multi-tier hierarchy:
        /// 1. Fresh local cache (&lt; 4 hours)
        /// 2. Google Play Store live metadata
        /// 3. Stale local cache
        /// 4. Env / served-bundle fallback (may legitimately be unresolved:
        ///    there is no compiled-in version to answer with)
        /// BuildVersion at every tier prefers ClientBundle.ServedBuildVersion()
        /// (the bytes the page will actually run).
        /// </summary>
        public static DofusVersionInfo ResolveVersion(string customDir = null, bool forceRefresh = false, Action<string> logCallback = null)
        {
            lock (_lock)
            {
                if (!forceRefresh && _cachedResolved != null)
                {
                    return _cachedResolved;
                }

                string configFile = GetConfigFilePath(customDir);
                DofusVersionInfo cached = LoadCached(configFile);

                // If cache is fresh (< 4 hours old) and not forcing refresh, return immediately
                if (!forceRefresh && cached != null && (DateTime.UtcNow - cached.LastCheckedUtc).TotalHours < 4)
                {
                    logCallback?.Invoke(string.Format("[VersionResolver] Using cached version: {0}", cached));
                    _cachedResolved = cached;
                    return cached;
                }

                // Tier 2: Query Google Play
                logCallback?.Invoke("[VersionResolver] Querying Google Play Store for latest Dofus Touch version...");
                string storeVersion = QueryGooglePlayStore(3500);

                if (!string.IsNullOrEmpty(storeVersion))
                {
                    string code = CalculateVersionCode(storeVersion);
                    // Prefer the served bundle's own build number over the cached one:
                    // Google Play publishes an app version, not a bundle build, and a
                    // carried-over build is exactly how the host and page drift apart.
                    string served = ClientBundle.ServedBuildVersion();
                    string build = !string.IsNullOrEmpty(served)
                        ? served
                        : (cached != null && !string.IsNullOrEmpty(cached.BuildVersion)
                            ? cached.BuildVersion
                            : DefaultBuildVersion);

                    var resolved = new DofusVersionInfo
                    {
                        AppVersion = storeVersion,
                        VersionCode = code,
                        BuildVersion = build,
                        LastCheckedUtc = DateTime.UtcNow,
                        Source = "GooglePlayStore"
                    };

                    SaveCache(resolved, configFile);
                    logCallback?.Invoke(string.Format("[VersionResolver] Successfully resolved live version: {0}", resolved));
                    _cachedResolved = resolved;
                    return resolved;
                }

                // Tier 3: Stale cache fallback
                if (cached != null)
                {
                    logCallback?.Invoke(string.Format("[VersionResolver] Store query failed; falling back to existing cache: {0}", cached));
                    _cachedResolved = cached;
                    return cached;
                }

                // Tier 4: offline fallback. No compiled-in literals remain to
                // answer with: env overrides, then the served bundle's own
                // build number, then honestly-empty fields that
                // ResolveAuthIdentity reports as unresolved.
                var fallback = new DofusVersionInfo
                {
                    AppVersion = DefaultAppVersion,
                    VersionCode = FirstNonEmpty(DefaultVersionCode, CalculateVersionCode(DefaultAppVersion)),
                    BuildVersion = FirstNonEmpty(ClientBundle.ServedBuildVersion(), DefaultBuildVersion),
                    LastCheckedUtc = DateTime.UtcNow,
                    Source = "EnvOrServedFallback"
                };

                SaveCache(fallback, configFile);
                logCallback?.Invoke(string.Format("[VersionResolver] Falling back to env/served identity: {0}", fallback));
                _cachedResolved = fallback;
                return fallback;
            }
        }

        /// <summary>
        /// The identity actually put on the page URL and in the injected appInfo.
        ///
        /// BuildVersion is taken from the bytes being served, because the login
        /// server checks the value the page reports and script.js assigns
        /// `window.buildVersion` unconditionally. AppVersion/VersionCode stay with
        /// the resolver (cache, then store), so a new Ankama app release is picked
        /// up without recompiling the host.
        /// </summary>
        public static DofusVersionInfo ResolveAuthIdentity(string customDir = null, Action<string> logCallback = null)
        {
            DofusVersionInfo info = null;
            try { info = ResolveVersion(customDir, false, logCallback); }
            catch (Exception ex)
            {
                Debug.WriteLine("[WARN] DynamicVersionResolver.ResolveAuthIdentity: " + ex.Message);
            }
            if (info == null) info = new DofusVersionInfo { Source = "Unresolved" };

            string served = ClientBundle.ServedBuildVersion();
            if (!string.IsNullOrEmpty(served))
            {
                if (!string.IsNullOrEmpty(info.BuildVersion) &&
                    !string.Equals(info.BuildVersion, served, StringComparison.Ordinal))
                {
                    logCallback?.Invoke(string.Format(
                        "[VersionResolver] served bundle build {0} overrides cached {1}",
                        served, info.BuildVersion));
                }
                info.BuildVersion = served;
            }

            if (string.IsNullOrEmpty(info.AppVersion))
            {
                info.AppVersion = DefaultAppVersion;
                if (string.IsNullOrEmpty(info.AppVersion))
                    logCallback?.Invoke("[VersionResolver] WARNING: no appVersion source (cache, store,"
                        + " manifest sync or DOFUS_APP_VERSION) resolved one; sending none rather than a"
                        + " compiled-in fake");
            }
            if (string.IsNullOrEmpty(info.VersionCode))
                info.VersionCode = CalculateVersionCode(info.AppVersion);
            if (string.IsNullOrEmpty(info.BuildVersion))
            {
                info.BuildVersion = DefaultBuildVersion;
                if (string.IsNullOrEmpty(info.BuildVersion))
                    logCallback?.Invoke("[VersionResolver] WARNING: served bundle build is unreadable; "
                        + "cannot prove the build sent to login is current");
            }
            return info;
        }

        public static Task<DofusVersionInfo> ResolveVersionAsync(string customDir = null, bool forceRefresh = false, Action<string> logCallback = null)
        {
            return Task.Factory.StartNew(delegate
            {
                return ResolveVersion(customDir, forceRefresh, logCallback);
            });
        }
    }
}
