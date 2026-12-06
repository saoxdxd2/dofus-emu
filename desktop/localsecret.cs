using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Diagnostics;

namespace DofusFarm.Engine
{
    /// <summary>
    /// One shared authorization secret used by the loopback services on this machine.
    ///
    /// This is not a login and it never prompts. The host reads (or atomically
    /// creates) a 32-byte hex token in the shared DofusFarm data root and
    /// hands it to the relay, the agent bridge and the injected page wrapper.
    /// Python services use the same file (dofus-network/agent/bridge.py).
    ///
    /// The point is that a web page cannot read this file. A drive-by POST to
    /// 127.0.0.1 from an unrelated origin therefore cannot drive the farm even
    /// though the browser will happily deliver the request.
    /// </summary>
    internal static class LocalSecret
    {
        private const string DefaultFileName = "local_secret";
        public static readonly string FileName = ResolveFileName();

        private static string ResolveFileName()
        {
            string candidate = (Environment.GetEnvironmentVariable("DOFUS_LOCAL_SECRET_FILENAME") ?? "").Trim();
            if (candidate.Length == 0 || candidate == "." || candidate == ".."
                || candidate.IndexOf('/') >= 0 || candidate.IndexOf('\\') >= 0)
                return DefaultFileName;
            return candidate;
        }

        private static readonly object _gate = new object();
        private static string _cached;
        private static bool _failureWarningLogged;

        public static string DirectoryPath
        {
            get { return PlatformPaths.AppDataRoot; }
        }

        public static string FilePath
        {
            get { return Path.Combine(DirectoryPath, FileName); }
        }

        /// <summary>The shared token, or empty if it cannot be read or persisted.</summary>
        public static string Value
        {
            get
            {
                lock (_gate)
                {
                    if (!string.IsNullOrEmpty(_cached)) return _cached;

                    // An explicitly supplied authorization token wins over the
                    // shared file. run_brain.py uses DOFUS_SESSION_TOKEN instead;
                    // that provenance token is deliberately not an auth secret.
                    string env = (Environment.GetEnvironmentVariable("DOFUS_RUN_TOKEN") ?? "").Trim();
                    if (env.Length > 0)
                    {
                        _cached = env;
                        return _cached;
                    }

                    try
                    {
                        if (File.Exists(FilePath))
                        {
                            RestrictSecretPermissions();
                            string existing = File.ReadAllText(FilePath, Encoding.UTF8).Trim();
                            if (existing.Length > 0)
                            {
                                _cached = existing;
                                return _cached;
                            }
                        }
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] LocalSecret.Value: " + ex.Message); }

                    string candidate = NewToken();
                    string tempPath = null;
                    bool tempCreated = false;
                    try
                    {
                        Directory.CreateDirectory(DirectoryPath);
                        // Publish only after the complete token is written. A reader
                        // must never observe an empty or partial final secret while
                        // two services initialize at the same time.
                        tempPath = FilePath + "." + Guid.NewGuid().ToString("N") + ".tmp";
                        using (var fs = CreateSecretFile(tempPath))
                        {
                            tempCreated = true;
                            using (var writer = new StreamWriter(fs, new UTF8Encoding(false)))
                            {
                                writer.Write(candidate);
                                writer.Flush();
                                fs.Flush(true);
                            }
                        }
                        File.Move(tempPath, FilePath);
                        _cached = candidate;
                        return _cached;
                    }
                    catch (IOException)
                    {
                        try
                        {
                            RestrictSecretPermissions();
                            string existing = File.ReadAllText(FilePath, Encoding.UTF8).Trim();
                            if (existing.Length > 0)
                            {
                                _cached = existing;
                                return _cached;
                            }
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] LocalSecret.Value: " + ex.Message); }
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] LocalSecret.Value: " + ex.Message); }
                    finally
                    {
                        try
                        {
                            if (tempCreated && !string.IsNullOrEmpty(tempPath) && File.Exists(tempPath))
                                File.Delete(tempPath);
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] LocalSecret.Value cleanup: " + ex.Message); }
                    }

                    // A private in-memory token cannot authenticate other processes.
                    // Refuse shared-auth requests until the persisted token is readable.
                    if (!_failureWarningLogged)
                    {
                        _failureWarningLogged = true;
                        Debug.WriteLine("[ERROR] LocalSecret.Value: could not persist or read the shared local secret; loopback authentication is disabled");
                    }
                    return "";
                }
            }
        }

        private static FileStream CreateSecretFile(string path)
        {
#if LINUX
            var options = new FileStreamOptions
            {
                Mode = FileMode.CreateNew,
                Access = FileAccess.Write,
                Share = FileShare.None,
                UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite
            };
            return new FileStream(path, options);
#else
            return new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
#endif
        }

        private static void RestrictSecretPermissions()
        {
#if LINUX
            UnixFileMode mode = File.GetUnixFileMode(FilePath);
            UnixFileMode sharedAccess = UnixFileMode.GroupRead | UnixFileMode.GroupWrite
                | UnixFileMode.GroupExecute | UnixFileMode.OtherRead
                | UnixFileMode.OtherWrite | UnixFileMode.OtherExecute;
            if ((mode & sharedAccess) != 0)
                File.SetUnixFileMode(FilePath, UnixFileMode.UserRead | UnixFileMode.UserWrite);
#endif
        }

        public static string Bearer
        {
            get { return "Bearer " + Value; }
        }

        /// <summary>Materialize or read the shared token without returning it to a caller.</summary>
        public static bool EnsureAvailable
        {
            get { return !string.IsNullOrEmpty(Value); }
        }

        public static bool IsLoopbackUrl(string url)
        {
            try
            {
                var uri = new Uri(url);
                if (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) return false;
                return uri.IsLoopback;
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] LocalSecret.IsLoopbackUrl: " + ex.Message); return false; }
        }

        private static string NewToken()
        {
            byte[] bytes = new byte[32];
            using (var rng = RandomNumberGenerator.Create())
            {
                rng.GetBytes(bytes);
            }
            var sb = new StringBuilder(bytes.Length * 2);
            for (int i = 0; i < bytes.Length; i++) sb.Append(bytes[i].ToString("x2"));
            return sb.ToString();
        }
    }
}

