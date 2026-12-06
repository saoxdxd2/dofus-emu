// PlatformPaths.cs - the single place that knows Windows from Linux.
//
// The host was written for Windows and then ported: paths were spelled
// "scripts\mobile-disguise.js", executables were named "python.exe", PATH was
// split on ';' and folders were opened with explorer.exe. Every one of those is
// correct on Windows and wrong on Linux, and because Path.Combine does not
// translate separators, "build\script.js" on Linux is a *filename* containing a
// backslash -- it simply never exists.
//
// The rule from here on: shared code asks this class instead of hard-coding an
// OS convention. Windows behaviour is unchanged by construction (the same
// literals are produced on Windows), so the port cannot regress the platform it
// came from.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace DofusFarm
{
    /// <summary>OS-specific conventions used by the shared engine.</summary>
    public static class PlatformPaths
    {
        public static readonly bool IsWindows =
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

        /// <summary>".exe" on Windows, empty everywhere else.</summary>
        public static string ExeSuffix { get { return IsWindows ? ".exe" : ""; } }

        /// <summary>';' on Windows, ':' elsewhere -- the separator used in PATH.</summary>
        public static char PathListSeparator { get { return IsWindows ? ';' : ':'; } }

        /// <summary>Add the platform executable suffix when the name does not carry it.</summary>
        public static string Exe(string name)
        {
            if (string.IsNullOrEmpty(name)) return name;
            if (!IsWindows) return name;
            return name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) ? name : name + ".exe";
        }

        /// <summary>
        /// Join path segments, accepting either separator inside a segment.
        ///
        /// "build\script.js" and "build/script.js" both produce build/script.js on
        /// Linux and build\script.js on Windows, so a caller that was written for
        /// one OS is correct on both.
        /// </summary>
        public static string Combine(string first, params string[] rest)
        {
            if (string.IsNullOrEmpty(first)) return first;
            string acc = first;
            if (rest == null) return acc;
            foreach (string raw in rest)
            {
                if (string.IsNullOrEmpty(raw)) continue;
                foreach (string part in raw.Split(new[] { '\\', '/' }, StringSplitOptions.RemoveEmptyEntries))
                    acc = Path.Combine(acc, part);
            }
            return acc;
        }

        /// <summary>Remove query and fragment data before a URL is written to logs.</summary>
        public static string UrlForLog(string url)
        {
            if (string.IsNullOrEmpty(url)) return url;
            int end = url.IndexOfAny(new[] { '?', '#' });
            return end < 0 ? url : url.Substring(0, end);
        }

        /// <summary>Split a PATH-style list on the platform separator.</summary>
        public static string[] SplitPathList(string value)
        {
            if (string.IsNullOrEmpty(value)) return new string[0];
            return value.Split(new[] { PathListSeparator }, StringSplitOptions.RemoveEmptyEntries);
        }

        /// <summary>Join a PATH-style list with the platform separator.</summary>
        public static string JoinPathList(params string[] parts)
        {
            if (parts == null) return "";
            var kept = new List<string>(parts.Length);
            foreach (string p in parts)
                if (!string.IsNullOrEmpty(p)) kept.Add(p);
            return string.Join(PathListSeparator.ToString(), kept.ToArray());
        }

        /// <summary>Prepend a directory to PATH unless it is already there.</summary>
        public static string PrependToPath(string currentPath, string directory)
        {
            if (string.IsNullOrEmpty(directory)) return currentPath;
            foreach (string existing in SplitPathList(currentPath))
                if (string.Equals(existing, directory, StringComparison.Ordinal)) return currentPath;
            return JoinPathList(directory, currentPath);
        }

        /// <summary>Files that identify a repository/install root.</summary>
        private static readonly string[] RootMarkers =
        {
            "tools/linux-web-server.js",
            "tools/sync_client_build.py",
            "desktop/DofusFarm.Desktop.csproj",
            "scripts/mobile-disguise.js",
            "go.work",
            "network.ini",
        };

        /// <summary>True when <paramref name="dir"/> holds at least one root marker.</summary>
        public static bool IsRoot(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return false;
            foreach (string marker in RootMarkers)
            {
                try { if (File.Exists(Combine(dir, marker))) return true; }
                catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.IsRoot: " + ex.Message); }
            }
            return false;
        }

        /// <summary>
        /// Walk up from <paramref name="start"/> looking for a root marker, then
        /// fall back to the explicit environment overrides and the CWD.
        /// Returns the starting directory when nothing matches, so callers never
        /// receive null and never lose the ability to resolve a relative path.
        /// </summary>
        public static string FindRoot(string start = null)
        {
            string fromEnv = Environment.GetEnvironmentVariable("DOFUS_RIG_ROOT");
            if (!string.IsNullOrWhiteSpace(fromEnv))
            {
                try
                {
                    string full = Path.GetFullPath(fromEnv.Trim());
                    if (IsRoot(full)) return full;
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.FindRoot: " + ex.Message); }
            }

            if (!string.IsNullOrEmpty(start))
            {
                string found = WalkUp(start);
                if (found != null) return found;
            }

            string fromBase = WalkUp(AppContext.BaseDirectory);
            if (fromBase != null) return fromBase;

            string fromCwd = WalkUp(Directory.GetCurrentDirectory());
            if (fromCwd != null) return fromCwd;

            return string.IsNullOrEmpty(start) ? Directory.GetCurrentDirectory() : start;
        }

        private static string WalkUp(string start)
        {
            try
            {
                string dir = Path.GetFullPath(start);
                for (int i = 0; i < 12; i++)
                {
                    if (IsRoot(dir)) return dir;
                    DirectoryInfo parent = Directory.GetParent(dir);
                    if (parent == null) break;
                    dir = parent.FullName;
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.WalkUp: " + ex.Message); }
            return null;
        }

        /// <summary>
        /// The per-user data folder shared by the host, the relay and the Python
        /// services. All three must resolve it identically or the per-run secret
        /// each of them reads is a different file and every loopback call 401s.
        ///
        /// Order: DOFUS_APP_DATA_ROOT, then .NET's LocalApplicationData
        /// (%LOCALAPPDATA% on Windows, $XDG_DATA_HOME or ~/.local/share on Linux).
        /// </summary>
        public static string AppDataRoot
        {
            get
            {
                string explicitRoot = Environment.GetEnvironmentVariable("DOFUS_APP_DATA_ROOT");
                string root = !string.IsNullOrWhiteSpace(explicitRoot)
                    ? explicitRoot.Trim()
                    : Path.Combine(
                        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                        "DofusFarm");

                // Publish the resolved root even when the caller did not set an
                // override. Child Python and Go processes may interpret platform
                // defaults or relative paths differently from the desktop host.
                string resolved = Path.GetFullPath(root);
                Environment.SetEnvironmentVariable("DOFUS_APP_DATA_ROOT", resolved);
                return resolved;
            }
        }

        /// <summary>Matches the Python recorder, which the desktop starts in dofus-network.</summary>
        public static string TrajectoriesDirectory
        {
            get
            {
                string path = Environment.GetEnvironmentVariable("DOFUS_TRAJECTORIES_DIR");
                if (string.IsNullOrEmpty(path)) path = Path.Combine(AppDataRoot, "trajectories");
                if (Path.IsPathFullyQualified(path)) return path;
                return Path.GetFullPath(path, Path.Combine(FindRoot(), "dofus-network"));
            }
        }

        /// <summary>
        /// Python candidates for an install/repo folder, most specific first.
        /// The embedded Windows runtime and the Linux venv layout are different
        /// trees, so both are listed and the caller takes the first that exists.
        /// </summary>
        public static IEnumerable<string> PythonCandidates(string baseDir)
        {
            if (!string.IsNullOrEmpty(baseDir))
            {
                if (IsWindows)
                {
                    yield return Combine(baseDir, "runtimes", "python", "python.exe");
                    yield return Combine(baseDir, "python", "python.exe");
                    // A repo-local venv, matching the Linux branch below. Added after
                    // the bundled runtime so an install that ships one still wins.
                    yield return Combine(baseDir, "venv", "Scripts", "python.exe");
                    yield return Combine(baseDir, ".venv", "Scripts", "python.exe");
                }
                else
                {
                    yield return Combine(baseDir, "runtimes", "python", "bin", "python3");
                    yield return Combine(baseDir, "runtimes", "python", "bin", "python");
                    yield return Combine(baseDir, "runtimes", "python", "python3");
                    yield return Combine(baseDir, "venv", "bin", "python");
                    yield return Combine(baseDir, ".venv", "bin", "python");
                }
            }
        }

        /// <summary>The interpreter name to fall back to on PATH.</summary>
        public static string PythonCommandName { get { return IsWindows ? "python" : "python3"; } }

        /// <summary>Locate a usable Python: bundled runtime first, then PATH.</summary>
        public static string FindPython(string baseDir)
        {
            foreach (string candidate in PythonCandidates(baseDir))
            {
                try { if (File.Exists(candidate)) return candidate; }
                catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.FindPython: " + ex.Message); }
            }

            foreach (string dir in SplitPathList(Environment.GetEnvironmentVariable("PATH")))
            {
                foreach (string name in new[] { PythonCommandName, "python" })
                {
                    try
                    {
                        string candidate = Path.Combine(dir.Trim(), Exe(name));
                        if (File.Exists(candidate)) return candidate;
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.FindPython: " + ex.Message); }
                }
            }
            return null;
        }

        /// <summary>
        /// Show a file or folder in the desktop file manager. Returns false when
        /// the platform has no launcher available, so the caller can log it
        /// instead of throwing into a UI thread.
        /// </summary>
        public static bool OpenInFileManager(string path)
        {
            if (string.IsNullOrEmpty(path)) return false;
            try
            {
                if (IsWindows)
                {
                    Process.Start(new ProcessStartInfo("explorer.exe", "\"" + path + "\"")
                    {
                        UseShellExecute = true
                    });
                    return true;
                }

                // Linux: xdg-open is the portable answer. Fall back through the
                // common alternatives so a minimal desktop still works.
                foreach (string opener in new[] { "xdg-open", "gio", "nautilus", "dolphin", "thunar" })
                {
                    var psi = new ProcessStartInfo(opener)
                    {
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardError = true,
                        RedirectStandardOutput = true
                    };
                    if (opener == "gio") psi.ArgumentList.Add("open");
                    psi.ArgumentList.Add(path);
                    try
                    {
                        Process p = Process.Start(psi);
                        if (p != null) return true;
                    }
                    catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.OpenInFileManager: " + opener + ": " + ex.Message); }
                }
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.OpenInFileManager: " + ex.Message); }
            return false;
        }

        /// <summary>Open a text file in the platform's default editor.</summary>
        public static bool OpenInEditor(string path)
        {
            if (string.IsNullOrEmpty(path)) return false;
            try
            {
                if (IsWindows)
                {
                    Process.Start(new ProcessStartInfo("notepad.exe", "\"" + path + "\"")
                    {
                        UseShellExecute = true
                    });
                    return true;
                }
                return OpenInFileManager(path);
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.OpenInEditor: " + ex.Message); }
            return false;
        }

        /// <summary>
        /// Absolute path for a repo-relative file, accepting either separator.
        /// Returns the joined path whether or not the file exists, so callers can
        /// report the path they looked for.
        /// </summary>
        public static string RepoPath(string relative)
        {
            return Combine(FindRoot(), relative);
        }

        /// <summary>
        /// The relay binary, whichever layout this OS installs.
        /// Linux builds carry no extension; Windows builds append .exe.
        /// </summary>
        public static string FindRelayBinary(params string[] roots)
        {
            string name = Exe("dofus-net-proxy");
            var seen = new List<string>();
            if (roots != null)
                foreach (string root in roots)
                {
                    if (string.IsNullOrEmpty(root) || seen.Contains(root)) continue;
                    seen.Add(root);
                    foreach (string candidate in new[]
                    {
                        Combine(root, name),
                        Combine(root, "scripts", name),
                        Combine(root, "bin", name),
                    })
                    {
                        try { if (File.Exists(candidate)) return candidate; }
                        catch (Exception ex) { Debug.WriteLine("[WARN] PlatformPaths.FindRelayBinary: " + ex.Message); }
                    }
                }
            return null;
        }
    }
}
