// clientbundle.cs - updating the client without breaking it.
//
// The client bundle is not shipped in the APK: Ankama serves manifest.json and
// the app downloads script.js at runtime. The old updater did that correctly
// (download beside the target, swap on success), and still broke the game after
// every update, for a reason that had nothing to do with the download:
//
//   **script.js is patched at BUILD time.** tools/patch-engine.js rewrites the
//   bundle (touch input, map-transition watchdog, Adjust SDK removal, WebGL
//   fingerprint). The runtime updater replaced script.js with the server's raw
//   copy, so every patch vanished the first time the server published a new
//   build -- login failed, or the page came up black, and it looked like "the
//   update broke it again" with no error pointing at the real cause.
//
// So the updater is now a small transaction:
//
//   download to staging  ->  apply the same rules  ->  validate  ->  commit
//
// Rules live in tools\patch-rules.txt, generated from patch-engine.js by
// tools/make-patch-rules.py, so there is exactly one description of what a
// patch is. If the staged bundle cannot be patched or does not validate, it is
// discarded and the working bundle stays. Nothing is deleted before its
// replacement exists, and script.js.bak always holds the unpatched original so
// a rebuild can start from a clean file.
//
// Kept C# 5 compatible.

using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Linq;
using System.Text.Json;
using System.Text;
using System.Diagnostics;
using System.Text.RegularExpressions;
using DofusFarm.Update;

namespace DofusFarm.Engine
{
    public static class ClientBundle
    {
        /// <summary>
        /// WebClient with a timeout and a User-Agent that survives.
        ///
        /// The stock WebClient has no timeout, so a dead proxy made the manifest
        /// fetch block for ~100 s and then log "The operation has timed out".
        ///
        /// The Agent property exists because of something measured, not guessed:
        /// `Headers["User-Agent"]` is applied to the FIRST request and then the
        /// collection is emptied -- a second request from the same instance carries
        /// no User-Agent at all (proved by printing the two built requests). The
        /// login CDN answers 403 (server=awselb/2.0) to a request without the mobile
        /// UA and 200 to the same URL with it, so one client per update run could
        /// read the manifest and then never download a single file. Setting the UA
        /// on every request built here is the only form that cannot be lost.
        /// </summary>
        private sealed class TimedWebClient : WebClient
        {
            public int TimeoutMs = 15000;
            public string Agent = null;

            protected override WebRequest GetWebRequest(Uri address)
            {
                WebRequest request = base.GetWebRequest(address);
                if (request != null)
                {
                    request.Timeout = TimeoutMs;
                    var http = request as HttpWebRequest;
                    if (http != null)
                    {
                        http.ReadWriteTimeout = TimeoutMs;
                        http.KeepAlive = false;
                        if (!string.IsNullOrEmpty(Agent)) http.UserAgent = Agent;
                    }
                }
                return request;
            }
        }

        public sealed class Rule
        {
            public string Id;
            public string Kind;         // "replace" | "boundary"
            public bool Core;
            public string Old;
            public string New;
            public string Start;
            public string End;
            public string Replacement;
            public int MaxLen;
        }

        /// <summary>Below this, a script.js is truncated or an error page.</summary>
        public const long MinScriptBytes = 1024 * 1024;

        public static string BundleDir()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            // Installed Windows layout keeps the tree beside the binary; a repo
            // checkout keeps it under the repo root, which can be several levels
            // above desktop/bin/<config>/<tfm>. Both are tried on both platforms.
            string root = PlatformPaths.FindRoot(baseDir);
            var candidates = new List<string>
            {
                PlatformPaths.Combine(baseDir, "desktop", "client", "www"),
                PlatformPaths.Combine(baseDir, "client", "www"),
            };
            if (!string.IsNullOrEmpty(root))
            {
                candidates.Add(PlatformPaths.Combine(root, "client", "www"));
                candidates.Add(PlatformPaths.Combine(root, "desktop", "client", "www"));
            }
            foreach (string p in candidates)
                if (Directory.Exists(p)) return p;
            return null;
        }

        private static string RulesFile()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string root = PlatformPaths.FindRoot(baseDir);
            var candidates = new List<string>
            {
                PlatformPaths.Combine(baseDir, "tools", "patch-rules.txt"),
                PlatformPaths.Combine(baseDir, "..", "tools", "patch-rules.txt"),
            };
            if (!string.IsNullOrEmpty(root))
                candidates.Add(PlatformPaths.Combine(root, "tools", "patch-rules.txt"));
            foreach (string p in candidates)
                if (File.Exists(p)) return p;
            return null;
        }

        public static List<Rule> LoadRules(out string error)
        {
            error = null;
            var rules = new List<Rule>();
            string path = RulesFile();
            if (path == null) { error = "tools\\patch-rules.txt not found"; return rules; }

            Rule cur = null;
            try
            {
                foreach (string raw in File.ReadAllLines(path))
                {
                    string line = raw.Trim();
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    if (line.StartsWith("[") && line.EndsWith("]"))
                    {
                        cur = new Rule { Id = line.Substring(1, line.Length - 2) };
                        rules.Add(cur);
                        continue;
                    }
                    if (cur == null) continue;
                    int eq = line.IndexOf('=');
                    if (eq <= 0) continue;
                    string key = line.Substring(0, eq);
                    string val = line.Substring(eq + 1);
                    switch (key)
                    {
                        case "kind": cur.Kind = val; break;
                        case "core": cur.Core = val == "1"; break;
                        case "old": cur.Old = FromB64(val); break;
                        case "new": cur.New = FromB64(val); break;
                        case "start": cur.Start = FromB64(val); break;
                        case "end": cur.End = FromB64(val); break;
                        case "replacement": cur.Replacement = FromB64(val); break;
                        case "maxlen": int.TryParse(val, out cur.MaxLen); break;
                    }
                }
            }
            catch (Exception ex) { error = ex.Message; }
            return rules;
        }

        private static string FromB64(string s)
        {
            try { return Encoding.UTF8.GetString(Convert.FromBase64String(s)); }
            catch { return ""; }
        }

        /// <summary>Apply every rule, reporting which matched and which did not.</summary>
        public static string ApplyPatches(string js, List<Rule> rules,
                                          out List<string> matched, out List<string> skipped)
        {
            matched = new List<string>();
            skipped = new List<string>();
            foreach (Rule r in rules)
            {
                if (r.Kind == "boundary")
                {
                    if (BootState.SkipSelfEmbedded(
                            BootState.RuleIsSelfEmbedding(r.Start, r.Replacement),
                            js.IndexOf(r.Replacement, StringComparison.Ordinal) >= 0))
                    { skipped.Add(r.Id + ": already applied"); continue; }
                    int start = js.IndexOf(r.Start, StringComparison.Ordinal);
                    if (start < 0) { skipped.Add(r.Id + ": start marker missing"); continue; }
                    int end = js.IndexOf(r.End, start, StringComparison.Ordinal);
                    if (end < 0) { skipped.Add(r.Id + ": end marker missing"); continue; }
                    end += r.End.Length;
                    int span = end - start;
                    if (r.MaxLen > 0 && span > r.MaxLen)
                    {
                        skipped.Add(r.Id + ": span " + span + " chars, refused");
                        continue;
                    }
                    js = js.Substring(0, start) + r.Replacement + js.Substring(end);
                    matched.Add(r.Id);
                }
                else
                {
                    if (BootState.SkipSelfEmbedded(
                            BootState.RuleIsSelfEmbedding(r.Old, r.New),
                            js.IndexOf(r.New, StringComparison.Ordinal) >= 0))
                    { skipped.Add(r.Id + ": already applied"); continue; }
                    int at = js.IndexOf(r.Old, StringComparison.Ordinal);
                    if (at < 0) { skipped.Add(r.Id + ": needle missing"); continue; }
                    js = js.Substring(0, at) + r.New + js.Substring(at + r.Old.Length);
                    matched.Add(r.Id);
                }
            }
            return js;
        }

        /// <summary>A bundle is usable if the files the page loads are present and
        /// look like code, not like an HTML error page saved under a .js name.</summary>
        public static bool Validate(string dir, out string why) { return Validate(dir, true, out why); }

        /// <summary>Thin guard shared by the live tree and by backup candidates.</summary>
        private static bool IsUsableScript(string path, out string why)
        {
            why = null;
            if (!File.Exists(path)) { why = "build/script.js missing"; return false; }
            long len = new FileInfo(path).Length;
            if (len < MinScriptBytes) { why = "build/script.js is only " + len + " bytes"; return false; }

            string head;
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (var sr = new StreamReader(fs, Encoding.UTF8, true, 4096))
            {
                char[] buf = new char[512];
                int n = sr.Read(buf, 0, buf.Length);
                head = new string(buf, 0, Math.Max(0, n));
            }
            if (head.TrimStart().StartsWith("<")) { why = "build/script.js starts with HTML"; return false; }
            return true;
        }

        /// <summary>
        /// `requirePage` is false for a staging tree: a manifest update carries only
        /// the build/* files, so an entry page is not there -- and demanding one made
        /// every download end in "staged bundle rejected (index.html missing)", so
        /// the updater could never adopt anything. The live tree is checked with the
        /// page after the swap, which is where that requirement belongs.
        /// </summary>
        public static bool Validate(string dir, bool requirePage, out string why)
        {
            why = null;
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
            {
                why = "bundle directory missing";
                return false;
            }

            string script = Path.Combine(dir, "build", "script.js");
            if (!IsUsableScript(script, out why)) return false;
            if (!ValidateAssets(dir, out why)) return false;

            // The desktop tree's entry page is standalone.html; there is no
            // index.html in it. Requiring index.html sent every normal launch
            // through the backup path, which is the "bundle is not usable
            // (index.html missing)" warning operators kept seeing. Keep index.html
            // as the legacy fallback for the older client tree.
            if (requirePage && !HasEntryPage(dir))
            {
                why = "standalone.html or index.html missing";
                return false;
            }
            return true;
        }

        /// <summary>Validate the non-script files the installed page loads.</summary>
        private static bool ValidateAssets(string dir, out string why)
        {
            why = null;
            string css = Path.Combine(dir, "build", "styles-native.css");
            if (File.Exists(css) && new FileInfo(css).Length < 200)
            {
                why = "styles-native.css is empty";
                return false;
            }
            return true;
        }

        private static bool HasEntryPage(string dir)
        {
            return File.Exists(Path.Combine(dir, "standalone.html"))
                || File.Exists(Path.Combine(dir, "index.html"));
        }

        /// <summary>One retry, because a 403 from the CDN was transient here.</summary>
        private static string DownloadString(WebClient wc, string url)
        {
            Exception last = null;
            for (int attempt = 1; attempt <= 2; attempt++)
            {
                try { return wc.DownloadString(url); }
                catch (Exception ex)
                {
                    last = ex;
                    if (attempt == 1) System.Threading.Thread.Sleep(400);
                    // Backoff before the second download attempt.
                }
            }
            throw last;
        }

        private static void DownloadFile(WebClient wc, string url, string dest)
        {
            Exception last = null;
            for (int attempt = 1; attempt <= 2; attempt++)
            {
                try { wc.DownloadFile(url, dest); return; }
                catch (Exception ex)
                {
                    last = ex;
                    try { if (File.Exists(dest)) File.Delete(dest); } catch (Exception exInner) { Debug.WriteLine("[WARN] ClientBundle: " + exInner.Message); }
                    if (attempt == 1) System.Threading.Thread.Sleep(400);
                    // Backoff before the second download attempt.
                }
            }
            throw last;
        }

        /// <summary>Restore the last known-good bundle if the live one is unusable.</summary>
        public static bool SelfHeal(Action<string> log)
        {
            return SelfHeal(BundleDir(), log);
        }

        /// <summary>
        /// Path-specific form used by the launch preflight and by tests. The
        /// updater and every client instance share one live bundle, so the whole
        /// repair runs under the same gate as an update.
        /// </summary>
        internal static bool SelfHeal(string dir, Action<string> log)
        {
            lock (_gate)
            {
                if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return SelfHealLocked(dir, log);
                try
                {
                    using (var lease = BundleRelease.Lock(dir, readOnlyIfIdle: true))
                    {
                        if (lease == null)
                        {
                            CheckLocalPaths(dir);
                            bool valid = Validate(dir, out var why);
                            if (!valid) log?.Invoke("[UPDATER] read-only bundle needs repair: " + why);
                            return valid;
                        }
                        RecoverRelease(dir);
                        return SelfHealLocked(dir, log);
                    }
                }
                catch (Exception ex)
                {
                    log?.Invoke("[UPDATER] bundle recovery failed: " + ex.Message);
                    return false;
                }
            }
        }

        private static bool SelfHealLocked(string dir, Action<string> log)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
            {
                log?.Invoke("[UPDATER] no usable client bundle directory. Reinstall (or rebuild) to restore the client bundle.");
                return false;
            }

            string why;
            if (Validate(dir, out why)) return true;

            log?.Invoke("[UPDATER] bundle is not usable (" + why + ") - trying the backup");
            string failure;
            if (RestoreScriptBackup(dir, log, out failure))
                return true;

            // Nothing usable could be restored: a rebuild is the only way back,
            // and saying so is more useful than a black screen with no explanation.
            log?.Invoke("[UPDATER] " + failure + ". Reinstall (or rebuild) to restore the client bundle.");
            return false;
        }

        /// <summary>
        /// Restore script.js.bak as one transaction.
        ///
        /// The backup is copied to a temporary candidate, the candidate is checked,
        /// and only then is it swapped onto the live path. The old direct copy
        /// could expose a half-written script to the WebView and could replace a
        /// recoverable file with a truncated backup. If the final bundle check
        /// fails, the original script is put back before this method reports
        /// failure.
        /// </summary>
        private static bool RestoreScriptBackup(string dir, Action<string> log, out string failure)
        {
            failure = null;
            string script = Path.Combine(dir, "build", "script.js");
            string bak = script + ".bak";
            if (!File.Exists(bak))
            {
                failure = "no usable backup";
                return false;
            }

            string why;
            if (!ValidateAssets(dir, out why))
            {
                failure = "bundle assets are unusable (" + why + ")";
                return false;
            }
            if (!HasEntryPage(dir))
            {
                failure = "bundle entry page is missing";
                return false;
            }

            string token = Guid.NewGuid().ToString("N");
            string candidate = script + ".restore-" + token + ".tmp";
            string rollback = null;
            bool hadLive = File.Exists(script);
            bool committed = false;
            bool keepRollback = false;
            try
            {
                File.Copy(bak, candidate, false);
                if (!IsUsableScript(candidate, out why))
                {
                    failure = "backup rejected (" + why + ")";
                    return false;
                }

                // Keep the exact pre-restore bytes until the complete bundle has
                // passed its final check. If preparing the rollback fails, the
                // live file is still untouched.
                if (hadLive)
                {
                    rollback = script + ".rollback-" + token + ".tmp";
                    File.Copy(script, rollback, false);
                }

                ReplaceFileAtomically(candidate, script);
                candidate = null;
                committed = true;

                if (!Validate(dir, out why))
                {
                    failure = "restored bundle failed validation (" + why + ")";
                    if (hadLive)
                    {
                        try
                        {
                            ReplaceFileAtomically(rollback, script);
                            rollback = null;
                            failure += "; the original script was restored";
                        }
                        catch (Exception ex)
                        {
                            keepRollback = true;
                            failure += "; the original script could not be restored (" + ex.Message
                                + "); its rollback copy is kept at " + rollback + ")";
                        }
                    }
                    else
                    {
                        try
                        {
                            File.Delete(script);
                            failure += "; the missing original was restored";
                        }
                        catch (Exception ex)
                        {
                            failure += "; the missing original could not be restored (" + ex.Message + ")";
                        }
                    }
                    return false;
                }

                log?.Invoke("[UPDATER] restored build/script.js from script.js.bak after validating the temporary copy");
                return true;
            }
            catch (Exception ex)
            {
                failure = "restore failed (" + ex.Message + ")";
                if (committed)
                {
                    if (hadLive)
                    {
                        try
                        {
                            ReplaceFileAtomically(rollback, script);
                            rollback = null;
                            failure += "; the original script was restored";
                        }
                        catch (Exception rollbackEx)
                        {
                            keepRollback = true;
                            failure += "; the original script could not be restored (" + rollbackEx.Message
                                + "); its rollback copy is kept at " + rollback + ")";
                        }
                    }
                    else
                    {
                        try
                        {
                            File.Delete(script);
                            failure += "; the missing original was restored";
                        }
                        catch (Exception rollbackEx)
                        {
                            failure += "; the missing original could not be restored (" + rollbackEx.Message + ")";
                        }
                    }
                }
                return false;
            }
            finally
            {
                TryDeleteFile(candidate);
                if (!keepRollback) TryDeleteFile(rollback);
            }
        }

        /// <summary>Replace one file with another without exposing a partial file.</summary>
        private static void ReplaceFileAtomically(string candidate, string target)
        {
            if (File.Exists(target)) File.Replace(candidate, target, null);
            else File.Move(candidate, target);
        }

        /// <summary>Promote a pristine script backup without risking a partial backup.</summary>
        private static bool InstallScriptBackup(string source, string target, out string failure)
        {
            failure = null;
            string candidate = target + ".candidate-" + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.Copy(source, candidate, false);
                string why;
                if (!IsUsableScript(candidate, out why))
                {
                    failure = "backup rejected (" + why + ")";
                    return false;
                }
                ReplaceFileAtomically(candidate, target);
                candidate = null;
                return true;
            }
            catch (Exception ex)
            {
                failure = ex.Message;
                return false;
            }
            finally
            {
                TryDeleteFile(candidate);
            }
        }

        private static void TryDeleteFile(string path)
        {
            if (string.IsNullOrEmpty(path)) return;
            try { if (File.Exists(path)) File.Delete(path); }
            catch (Exception ex) { Debug.WriteLine("[WARN] ClientBundle: " + ex.Message); }
        }

        /// <summary>
        /// Point the page's asset URLs at a stamp derived from the bundle itself.
        ///
        /// standalone.html ships with `?v=3.14.2_mapfix10` on every script and
        /// stylesheet. That string never changes, so after an update Chromium keeps
        /// serving the *cached* old bundle and the update is invisible -- the page
        /// looks broken in a way no log explains. Re-stamping on every launch makes
        /// the cache key follow the file.
        /// </summary>
        private static string Sha10(string path)
        {
            using (var sha = System.Security.Cryptography.SHA1.Create())
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                return BitConverter.ToString(sha.ComputeHash(fs)).Replace("-", "").Substring(0, 10).ToLowerInvariant();
        }

        private static void RewriteCacheBusters(string dir, Action<string> log)
        {
            try
            {
                string html = Path.Combine(dir, "standalone.html");
                string script = Path.Combine(dir, "build", "script.js");
                if (!File.Exists(html) || !File.Exists(script)) return;

                string text = File.ReadAllText(html);
                // One stamp per FILE, not one stamp for the page. The old code hashed build/script.js
                // and pasted that onto every reference, so editing a shim left its URL byte-identical
                // and Chromium kept serving the cached copy: three relaunches on 2026-11-04 tested
                // code that was not running, and the log printed a report string the file on disk no
                // longer contained. A cache buster that does not follow the file is a constant.
                int changed = 0;
                string stamped = Regex.Replace(text,
                    "(src|href)=\"([^\"?#]+\\.(?:js|css))(?:\\?v=[0-9A-Za-z_.\\-]*)?\"",
                    (Match m) =>
                    {
                        string rel = m.Groups[2].Value;
                        if (rel.StartsWith("http", StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("data:", StringComparison.OrdinalIgnoreCase)) return m.Value;
                        string abs;
                        try
                        {
                            abs = BundleRelease.Target(dir, rel);
                            if (!File.Exists(abs)) return m.Value;
                        }
                        catch (InvalidDataException) { return m.Value; }
                        string stamp;
                        try { stamp = Sha10(abs); } catch { return m.Value; }
                        string want = string.Format("{0}=\"{1}?v={2}\"", m.Groups[1].Value, rel, stamp);
                        if (want == m.Value) return m.Value;
                        changed++;
                        return want;
                    });
                if (changed > 0)
                {
                    string candidate = html + ".candidate-" + Guid.NewGuid().ToString("N");
                    try
                    {
                        File.WriteAllText(candidate, stamped, new UTF8Encoding(false));
                        ReplaceFileAtomically(candidate, html);
                    }
                    finally { TryDeleteFile(candidate); }
                    log?.Invoke(string.Format(
                        "[UPDATER] asset URLs re-stamped per file: {0} reference(s), bundle {1}",
                        changed, Sha10(script)));
                }
            }
            catch (Exception ex)
            {
                log?.Invoke("[UPDATER] could not re-stamp asset URLs: " + ex.Message);
            }
        }

        /// <summary>
        /// Bring the local bundle up to date, patch it, and only then adopt it.
        /// Returns the number of files adopted (0 = nothing changed or refused).
        ///
        /// Serialized: "Launch All" starts every instance at once and each one calls
        /// this from its own pool thread. Four concurrent transactions over the same
        /// script.js means four staging trees, four copies onto the same live file
        /// and a page that can load a half-written bundle. The first caller does the
        /// work; the rest read the stamp file it wrote and return 0.
        /// </summary>
        // ------------------------------------------------------------------ boot canary
        //
        // A patched bundle is a hypothesis about the next Ankama build, and the only instrument
        // that can say whether it is true is the running client. `--bundle-selftest` compares text
        // the rules produced against text the rules produced; on 2026-11-04 it printed IDENTICAL
        // for build 3.3.11 while that bundle black-screened. So the page now answers "did it
        // boot", `boot-pending.json` remembers the bundle that has not answered yet, and
        // `bad-builds.txt` lists the stamps the client said it did NOT boot with. Adopting those
        // continues; patching them stops. The vendor's bytes are degraded rather than blank, which
        // is the better of two bad options -- and it is what the manual
        // `client-patches.quarantine` flag does for a whole rule set, reached here per build.
        private static string FlagPath(string name)
        {
            return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, name);
        }

        private static string ReadFlag(string name)
        {
            try
            {
                string p = FlagPath(name);
                return File.Exists(p) ? File.ReadAllText(p) : "";
            }
            catch { return ""; }
        }

        /// <summary>The never-patch-again list, newline separated.</summary>
        public static string BadBuilds() { return ReadFlag("bad-builds.txt"); }

        /// <summary>
        /// The version token the manifest gave `build/script.js` -- the bundle's identity.
        ///
        /// Both sides of the canary read it from here: the updater when it arms the pending note,
        /// the host when it tells the page which bundle it is running. A second way of naming the
        /// build would be a second way for the answer to never match the question.
        /// </summary>
        public static string BundleStamp()
        {
            try
            {
                string dir = BundleDir();
                if (dir == null) return "";
                return BundleRelease.ReadReceipt(dir, null).TryGetValue("build/script.js", out var stamp)
                    ? stamp : "";
            }
            catch { return ""; }
        }

        /// <summary>
        /// The build number the served bundle will actually report to the login server.
        ///
        /// `build/script.js` hardcodes `window.buildVersion="1.74.12"` and assigns it
        /// unconditionally at module load, so it wins over anything the host sets
        /// beforehand -- including the `buildVersion=` query parameter the host puts on
        /// the URL, which the bundle never reads. Reading the number from the resolver
        /// instead therefore answered a different question than the one the server asks:
        /// the resolver's build version is only ever its compiled-in default (Google Play
        /// publishes an app version, not a build), so it drifts stale the moment Ankama
        /// ships a bundle.
        ///
        /// That drift is not cosmetic. A stale number is rejected at login with
        /// INCOMPATIBLE_BUILD_VERSION, which the client renders as "A new version is
        /// available!" -- an error that names neither the bundle nor the number, so the
        /// only visible symptom is a login that never happens. Taking the value from the
        /// bytes being served means the host and the page cannot disagree, and a stale
        /// bundle is visible in the log before the login is attempted.
        /// </summary>
        public static string ServedBuildVersion()
        {
            try
            {
                string dir = BundleDir();
                if (dir == null) return "";
                string p = Path.Combine(Path.Combine(dir, "build"), "script.js");
                if (!File.Exists(p)) return "";
                // The assignment sits near the top of the bundle; 64 KB is plenty and
                // keeps this off the hot path for a 5 MB file.
                string head;
                using (var fs = new FileStream(p, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (var sr = new StreamReader(fs, Encoding.UTF8))
                {
                    var buf = new char[64 * 1024];
                    int n = sr.Read(buf, 0, buf.Length);
                    head = new string(buf, 0, n < 0 ? 0 : n);
                }
                Match m = Regex.Match(head, "window\\.buildVersion\\s*=\\s*\"([^\"]+)\"");
                return m.Success ? m.Groups[1].Value : "";
            }
            catch { return ""; }
        }

        /// <summary>The stamp whose patched bundle has not reported a boot, or "".</summary>
        private static string PendingStamp()
        {
            try
            {
                string p = FlagPath("boot-pending.json");
                if (!File.Exists(p)) return "";
                Match m = Regex.Match(File.ReadAllText(p), "\"stamp\"\\s*:\\s*\"([^\"]*)\"");
                return m.Success ? m.Groups[1].Value : "";
            }
            catch { return ""; }
        }

        private static void ArmBootCanary(string stamp, Action<string> log)
        {
            if (string.IsNullOrEmpty(stamp)) return;
            try
            {
                File.WriteAllText(FlagPath("boot-pending.json"), string.Format(
                    "{{\n  \"stamp\": \"{0}\",\n  \"at\": \"{1}\"\n}}\n",
                    stamp, DateTime.UtcNow.ToString("s")));
                log?.Invoke("[UPDATER] patched " + stamp + " is armed for a boot answer");
            }
            catch (Exception ex)
            {
                log?.Invoke("[UPDATER] could not arm the boot canary: " + ex.Message);
            }
        }

        /// <summary>
        /// Fold the page's boot answer into the pending record. Called from the WebView2 handler.
        ///
        /// The revert is a copy, not a re-download: `script.js.bak` holds exactly the bytes Ankama
        /// served for this stamp (written before the rules touched them), so coming back works with
        /// the network down and cannot fetch a different build underneath us.
        /// </summary>
        public static void RecordBootCanary(bool booted, string stamp, string reason, Action<string> log)
        {
            string pending = PendingStamp();
            string suspect = ReadFlag("boot-suspect.txt");
            string action = BootState.OnCanary(pending, stamp, booted, BootState.IsBad(suspect, pending));
            if (action == BootState.Ignore) return;
            try
            {
                if (action == BootState.Attest)
                {
                    try { File.Delete(FlagPath("boot-pending.json")); } catch (Exception ex) { Debug.WriteLine("[WARN] ClientBundle: " + ex.Message); }
                    // A healthy boot answers the whole question, so it clears the watch as well:
                    // a build that came up after one bad day on the CDN is not sitting one failure
                    // away from being blacklisted.
                    try { File.WriteAllText(FlagPath("boot-suspect.txt"), BootState.RemoveBad(suspect, pending)); } catch (Exception ex) { Debug.WriteLine("[WARN] ClientBundle: " + ex.Message); }
                    log?.Invoke("[UPDATER] boot attested for " + pending + "; the patch survives");
                    return;
                }
                bool blacklist = action == BootState.Blacklist;
                if (blacklist)
                    File.WriteAllText(FlagPath("bad-builds.txt"), BootState.AddBad(BadBuilds(), pending));
                else
                    File.WriteAllText(FlagPath("boot-suspect.txt"), BootState.AddBad(suspect, pending));
                string dir = BundleDir();
                bool reverted = false;
                string restoreFailure = "no vendor copy on disk";
                if (dir != null && File.Exists(Path.Combine(dir, "build", "script.js.bak")))
                {
                    // Use the same validated, atomic restore path as SelfHeal. A
                    // failed boot must not be able to leave a half-written vendor
                    // script at the URL the next reload will request.
                    reverted = RestoreScriptBackup(dir, log, out restoreFailure);
                }
                try { File.Delete(FlagPath("boot-pending.json")); } catch (Exception ex) { Debug.WriteLine("[WARN] ClientBundle: " + ex.Message); }
                string why = string.IsNullOrEmpty(reason) ? "no reason given"
                    : reason.Substring(0, Math.Min(reason.Length, 90));
                string revertNote = reverted
                    ? "reverted to Ankama's bytes"
                    : "NOT reverted (" + restoreFailure + ")";
                log?.Invoke(string.Format("[UPDATER] build {0} reported no boot ({1}): {2}{3}",
                    pending, why, revertNote,
                    blacklist ? ", and it joins the never-patch list"
                              : "; it is being watched -- a second failure stops patching this build"));
            }
            catch (Exception ex)
            {
                log?.Invoke("[UPDATER] boot canary dropped: " + ex.Message);
            }
        }

        private static readonly object _gate = new object();

        public static event Action<string> OnBundleUpdated;

        private static void RecoverRelease(string dir)
        {
            BundleRelease.Recover(dir);
            CheckLocalPaths(dir);
        }

        private static void CheckLocalPaths(string dir)
        {
            // The legacy repair and cache code works on these fixed local names.
            foreach (string name in new[] { "build/script.js", BundleRelease.Backup,
                         "build/styles-native.css", "standalone.html", "index.html" })
                BundleRelease.Target(dir, name);
        }

        private static Dictionary<string, string> FetchManifest(WebClient wc, string server)
        {
            string json = DownloadString(wc, server + "/manifest.json");
            try { return BundleRelease.ParseManifest(json); }
            catch (Exception ex) when (ex is JsonException || ex is InvalidDataException)
            {
                throw new InvalidDataException("Invalid remote manifest: " + ex.Message, ex);
            }
        }

        private static bool HasAsset(string dir, string name)
        {
            string file = BundleRelease.Target(dir, name);
            if (Directory.Exists(file)) throw new IOException("Asset is a directory: " + name);
            if (!File.Exists(file)) return false;
            if (name == "build/script.js") return IsUsableScript(file, out _);
            if (new FileInfo(file).Length < (name == "build/styles-native.css" ? 200 : 1)) return false;
            string extension = Path.GetExtension(name);
            if (extension.Equals(".html", StringComparison.OrdinalIgnoreCase)
                || extension.Equals(".htm", StringComparison.OrdinalIgnoreCase)
                || extension.Equals(".xhtml", StringComparison.OrdinalIgnoreCase)) return true;
            using var stream = new StreamReader(file, Encoding.UTF8, true, 512);
            char[] buffer = new char[256];
            int count = stream.Read(buffer, 0, buffer.Length);
            string head = new string(buffer, 0, count).TrimStart();
            return !Regex.IsMatch(head, @"^<(?:!doctype\s+html\b|html\b)", RegexOptions.IgnoreCase);
        }

        private static List<string> ChangedFiles(string dir, Dictionary<string, string> release,
                                                  Dictionary<string, string> known)
        {
            var changed = new List<string>();
            foreach (var entry in release)
            {
                bool present = HasAsset(dir, entry.Key);
                if (!present || !known.TryGetValue(entry.Key, out var current) || current != entry.Value)
                    changed.Add(entry.Key);
            }
            return changed;
        }

        // Single patch owner: this patcher. tools/sync_client_build.py fetches,
        // archives and installs RAW Ankama bytes and deliberately never writes
        // client_version.json; the receipt is written here, in the same commit
        // as the patched bytes it describes (BundleRelease.StageReceipt below).
        // The pre-fix race: the python sync wrote receipt=manifest tokens after
        // installing raw bytes, so the next run saw todo==0 here and the 23
        // desktop patches were silently absent from the served bundle.
        //
        // The remaining half of that race is a bundle already on disk in the
        // raw+receipt-current state (installed by the old python sync). Receipt
        // equality then proves nothing about patched-ness, so a current receipt
        // over a pristine live script still re-stages, patches, validates and
        // commits. "Pristine" is only claimed on positive evidence, never on
        // the mere absence of a backup:
        //   - a .bak exists and the live script is byte-identical to it, and
        //     the core rules would still match the live bytes; or
        //   - no .bak exists and the live bytes hash-equal the raw script.js
        //     of the archived build whose manifest token is the receipt token;
        //     or
        //   - no .bak exists and every core rule would still match the live
        //     bytes (patched bytes have the core replacement applied instead,
        //     which ApplyPatches reports as already-applied, not matched).
        // A build the boot canary blacklisted is exempt: its vendor bytes are
        // a verdict, not an accident, and re-patching it every launch would
        // just churn downloads. No patch rules on disk (test fixtures) also
        // exempt: there is nothing to apply, so "pristine" is meaningless.
        private static string Sha256Hex(string path)
        {
            using (var sha = System.Security.Cryptography.SHA256.Create())
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                return BitConverter.ToString(sha.ComputeHash(fs)).Replace("-", "").ToLowerInvariant();
        }

        private static bool SameFileBytes(string a, string b)
        {
            try
            {
                if (!File.Exists(a) || !File.Exists(b)) return false;
                if (new FileInfo(a).Length != new FileInfo(b).Length) return false;
                return string.Equals(Sha256Hex(a), Sha256Hex(b), StringComparison.Ordinal);
            }
            catch { return false; }
        }

        private static List<string> ArchiveDirs(string bundleDir)
        {
            var dirs = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            Action<string> add = candidate =>
            {
                if (string.IsNullOrEmpty(candidate)) return;
                string full;
                try { full = Path.GetFullPath(candidate); } catch { return; }
                if (Directory.Exists(full) && seen.Add(full)) dirs.Add(full);
            };
            // bundleDir is <root>/client/www or <root>/desktop/client/www; the
            // python sync archives under <root>/client/archives.
            string cursor = bundleDir;
            for (int i = 0; i < 5 && !string.IsNullOrEmpty(cursor); i++)
            {
                add(PlatformPaths.Combine(cursor, "archives"));
                add(PlatformPaths.Combine(cursor, "client", "archives"));
                DirectoryInfo parent = Directory.GetParent(cursor);
                cursor = parent != null ? parent.FullName : null;
            }
            string root = null;
            try { root = PlatformPaths.FindRoot(); } catch { }
            if (!string.IsNullOrEmpty(root))
            {
                add(PlatformPaths.Combine(root, "client", "archives"));
                add(PlatformPaths.Combine(root, "archives"));
            }
            return dirs;
        }

        private static string ArchiveScriptPath(string archiveDir)
        {
            string flat = Path.Combine(archiveDir, "script.js");
            if (File.Exists(flat)) return flat;
            string nested = Path.Combine(archiveDir, "build", "script.js");
            return File.Exists(nested) ? nested : null;
        }

        private static string ArchiveFileFor(string archiveDir, string rel)
        {
            string nested = Path.Combine(archiveDir, rel.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(nested)) return nested;
            string flat = Path.Combine(archiveDir, Path.GetFileName(rel));
            return File.Exists(flat) ? flat : null;
        }

        private static bool ArchiveRawMatches(string bundleDir, string liveScript, string scriptToken)
        {
            foreach (string archives in ArchiveDirs(bundleDir))
            {
                foreach (string archive in Directory.GetDirectories(archives))
                {
                    try
                    {
                        string manifestPath = Path.Combine(archive, "manifest.json");
                        if (!File.Exists(manifestPath)) continue;
                        var tokens = BundleRelease.ParseManifest(File.ReadAllText(manifestPath, Encoding.UTF8));
                        if (!tokens.TryGetValue("build/script.js", out var token) || token != scriptToken) continue;
                        string raw = ArchiveScriptPath(archive);
                        if (raw != null && SameFileBytes(liveScript, raw)) return true;
                    }
                    catch { /* a foreign directory under archives/ is not evidence */ }
                }
            }
            return false;
        }

        private static bool CoreRulesWouldMatch(string scriptPath, List<Rule> rules)
        {
            int coreTotal = 0;
            foreach (Rule r in rules) if (r.Core) coreTotal++;
            if (coreTotal == 0) return false;
            string js = File.ReadAllText(scriptPath, Encoding.UTF8);
            List<string> matched, skipped;
            ApplyPatches(js, rules, out matched, out skipped);
            int coreHit = 0;
            foreach (string id in matched)
                foreach (Rule r in rules) if (r.Core && r.Id == id) coreHit++;
            return coreHit >= coreTotal;
        }

        private static bool LiveScriptIsPristine(string dir, Dictionary<string, string> files,
                                                  Dictionary<string, string> known, List<Rule> rules)
        {
            if (rules == null || rules.Count == 0) return false;
            if (!files.TryGetValue("build/script.js", out var token)) return false;
            if (!known.TryGetValue("build/script.js", out var current) || current != token) return false;
            string live = BundleRelease.Target(dir, "build/script.js");
            if (!HasAsset(dir, "build/script.js")) return false;
            if (BootState.IsBad(BadBuilds(), token)) return false;
            string backup = BundleRelease.Target(dir, BundleRelease.Backup);
            if (File.Exists(backup))
            {
                if (!SameFileBytes(live, backup)) return false; // patched bytes differ from pristine .bak
                return CoreRulesWouldMatch(live, rules);
            }
            if (ArchiveRawMatches(dir, live, token)) return true;
            return CoreRulesWouldMatch(live, rules);
        }

        // Offline fallback: the last archived build under client/archives/
        // (python archives every fetched release there, raw). Newest by
        // directory write time; the caller logs which archive it fell back to.
        private static bool TryLatestArchive(string bundleDir, out string archiveDir, out Dictionary<string, string> files)
        {
            archiveDir = null;
            files = null;
            string best = null;
            DateTime bestAt = DateTime.MinValue;
            foreach (string archives in ArchiveDirs(bundleDir))
            {
                foreach (string candidate in Directory.GetDirectories(archives))
                {
                    if (ArchiveScriptPath(candidate) == null) continue;
                    if (!File.Exists(Path.Combine(candidate, "manifest.json"))) continue;
                    DateTime at = Directory.GetLastWriteTimeUtc(candidate);
                    if (best == null || at > bestAt) { best = candidate; bestAt = at; }
                }
            }
            if (best == null) return false;
            try
            {
                files = BundleRelease.ParseManifest(
                    File.ReadAllText(Path.Combine(best, "manifest.json"), Encoding.UTF8));
            }
            catch { return false; }
            archiveDir = best;
            return true;
        }

        /// <summary>Read only the remote manifest and compare every listed local asset.</summary>
        public static bool CheckForCdnUpdate(int proxyPort, out string currentVersion, out string latestVersion, Action<string> log = null)
        {
            currentVersion = "";
            latestVersion = "";
            lock (_gate)
            {
                try
                {
                    string dir = BundleDir();
                    if (dir == null) return false;
                    using (var lease = BundleRelease.Lock(dir, readOnlyIfIdle: true))
                    using (var wc = new TimedWebClient { TimeoutMs = 7000 })
                    {
                        if (lease != null) RecoverRelease(dir);
                        else CheckLocalPaths(dir);
                        if (proxyPort > 0) wc.Proxy = new WebProxy("http://127.0.0.1:" + proxyPort);
                        wc.Agent = "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36";
                        wc.Encoding = Encoding.UTF8;
                        string server = "https://" + NetworkSettings.For().LoginHost;
                        var release = FetchManifest(wc, server);
                        var known = BundleRelease.ReadReceipt(dir, log);
                        var changed = ChangedFiles(dir, release, known);
                        string name = changed.Count != 0 ? changed[0]
                            : release.ContainsKey("build/script.js") ? "build/script.js" : release.Keys.First();
                        currentVersion = known.TryGetValue(name, out var token) && HasAsset(dir, name) ? token : "";
                        latestVersion = release[name];
                        if (changed.Count == 0 && LiveScriptIsPristine(dir, release, known, LoadRules(out _)))
                        {
                            log?.Invoke("[UPDATER] served script.js is pristine despite a current receipt; patching is pending");
                            return true;
                        }
                        if (changed.Count == 0)
                        {
                            if (!known.Keys.Any(key => !release.ContainsKey(key))) return false;
                            log?.Invoke("[UPDATER] the local receipt includes assets retired from the manifest");
                            return true;
                        }
                        log?.Invoke("[UPDATER] CDN update detected for " + string.Join(", ", changed));
                        return true;
                    }
                }
                catch (Exception ex)
                {
                    log?.Invoke("[UPDATER] CDN check failed: " + ex.Message);
                    return false;
                }
            }
        }

        public static int EnsureUpToDate(int proxyPort, Action<string> log)
        {
            lock (_gate)
            {
                try
                {
                    string dir = BundleDir();
                    if (dir == null) return 0;
                    using (BundleRelease.Lock(dir))
                    {
                        RecoverRelease(dir);
                        return UpdateLocked(dir, proxyPort, log);
                    }
                }
                catch (Exception ex)
                {
                    log?.Invoke("[UPDATER] skipped: " + ex.Message);
                    return 0;
                }
            }
        }

        private static int UpdateLocked(string dir, int proxyPort, Action<string> log)
        {
            try
            {
                // Neither of these is an update: one repairs a broken bundle, the
                // other keeps the page pointing at whatever is on disk. Both have to
                // run even when auto-update is switched off. A failed repair does
                // not stop the CDN transaction: a newly downloaded, validated bundle
                // may be the only way back, but the failure is no longer silent.
                bool scriptNeedsRepair = !HasAsset(dir, "build/script.js");
                if (!SelfHealLocked(dir, log))
                    log?.Invoke("[UPDATER] the local bundle could not be restored; a validated CDN update may repair it");
                RewriteCacheBusters(dir, log);

                // Read the flag, but do not return here: a stale bundle is exactly
                // what made every startup fail with INCOMPATIBLE_BUILD_VERSION,
                // and the old early return meant the updater could not even see
                // that the CDN had moved. The manifest comparison below decides.
                bool updatesDisabled = File.Exists(
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "no-client-update.flag"));

                var known = BundleRelease.ReadReceipt(dir, log);

                string error;
                List<Rule> rules = LoadRules(out error);
                if (rules.Count == 0)
                    log?.Invoke("[UPDATER] warning: no patch rules (" + error + "); updates will be adopted unpatched");

                using (var wc = new TimedWebClient())
                {
                    if (proxyPort > 0) wc.Proxy = new WebProxy("http://127.0.0.1:" + proxyPort);
                    wc.Agent = "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36";
                    wc.Encoding = Encoding.UTF8;

                    string server = "https://" + NetworkSettings.For().LoginHost;
                    // The live dt-proxy manifest is the single authority on every
                    // launch. When it is unreachable the last archived build under
                    // client/archives/ is the fallback (logged, by name); with no
                    // archive either, the installed bundle is served as-is.
                    Dictionary<string, string> files;
                    string archiveDir = null;
                    try
                    {
                        files = FetchManifest(wc, server);
                    }
                    catch (Exception ex)
                    {
                        if (!TryLatestArchive(dir, out archiveDir, out files))
                        {
                            log?.Invoke("[UPDATER] dt-proxy unreachable (" + ex.Message
                                + "); no archived build under client/archives/; serving the installed bundle");
                            return 0;
                        }
                        log?.Invoke("[UPDATER] dt-proxy unreachable (" + ex.Message
                            + "); offline fallback: last archived build " + Path.GetFileName(archiveDir)
                            + " under client/archives/");
                    }
                    var todo = ChangedFiles(dir, files, known);
                    // A launch-time repair can restore an older copy with the same
                    // receipt. Still fetch the release that was missing on entry.
                    if (scriptNeedsRepair && files.ContainsKey("build/script.js") && !todo.Contains("build/script.js"))
                        todo.Add("build/script.js");
                    // Patch-even-if-receipt-current: receipt==manifest over a
                    // pristine live script (the old python sync installed raw
                    // bytes and wrote the receipt) must re-stage and patch, not
                    // sail through as up-to-date.
                    if (todo.Count == 0 && LiveScriptIsPristine(dir, files, known, rules))
                    {
                        todo.Add("build/script.js");
                        log?.Invoke("[UPDATER] receipt matches the manifest but the served script.js is pristine"
                            + " (no patch backup, or hashes equal the raw archive); re-staging it to patch");
                    }
                    if (todo.Count == 0 && !known.Keys.Any(key => !files.ContainsKey(key))) return 0;

                    if (updatesDisabled)
                    {
                        log?.Invoke("[UPDATER] disabled by no-client-update.flag, but the local bundle is STALE: "
                            + todo.Count + " file(s) differ from the CDN manifest ("
                            + string.Join(", ", todo) + "). Login can be rejected with "
                            + "INCOMPATIBLE_BUILD_VERSION until this is updated.");
                        return 0;
                    }

                    string staging = BundleRelease.Start(dir);
                    try
                    {
                        foreach (string rel in todo)
                        {
                            string target = BundleRelease.Target(staging, rel);
                            Directory.CreateDirectory(Path.GetDirectoryName(target));
                            if (archiveDir != null)
                            {
                                string local = ArchiveFileFor(archiveDir, rel);
                                if (local == null)
                                    throw new InvalidDataException("Archived asset is missing: " + rel);
                                File.Copy(local, target);
                            }
                            else
                            {
                                string url = server + "/" + string.Join("/", rel.Split('/').Select(Uri.EscapeDataString));
                                DownloadFile(wc, url, target);
                            }
                            if (!HasAsset(staging, rel))
                                throw new InvalidDataException("Downloaded asset is empty or incomplete: " + rel);
                        }

                        // Patch the staged script BEFORE it can become live. This is
                        // the whole point: an unpatched script.js is what used to
                        // break the game after every update.
                        string stagedScript = Path.Combine(staging, "build", "script.js");
                        int coreTotal = 0, coreHit = 0, skippedTotal = -1;
                        string skippedNames = "";
                        bool patching = false;
                        if (File.Exists(stagedScript))
                        {
                            // Keep the pristine copy beside the staged script; it only
                            // becomes the live backup after the staged tree validates.
                            // Writing it into build/ first meant a rejected download
                            // had already overwritten the last good backup.
                            string stagedBackup = BundleRelease.Target(staging, BundleRelease.Backup);
                            if (!InstallScriptBackup(stagedScript, stagedBackup, out var backupFailure))
                                throw new IOException("Could not stage pristine backup: " + backupFailure);

                            string js = File.ReadAllText(stagedScript, Encoding.UTF8);
                            List<string> matched, skipped;
                            string patched = ApplyPatches(js, rules, out matched, out skipped);

                            foreach (Rule r in rules) if (r.Core) coreTotal++;
                            foreach (string id in matched)
                                foreach (Rule r in rules) if (r.Core && r.Id == id) coreHit++;
                            skippedTotal = skipped.Count;
                            skippedNames = string.Join(", ", skipped);

                            // Rules matching is not evidence the patch is right -- that question is
                            // answered by the client, later. But it IS evidence about whether a
                            // build we already watched fail should be tried again: it should not.
                            string bad = BadBuilds();
                            string stamp = files.ContainsKey("build/script.js") ? files["build/script.js"] : "";
                            patching = BootState.DecideAdoption(bad, stamp, matched.Count) == BootState.Patch;
                            if (patching)
                            {
                                File.WriteAllText(stagedScript, patched, new UTF8Encoding(false));
                                log?.Invoke(string.Format("[UPDATER] patched staged bundle: {0}/{1} rules, {2}/{3} core",
                                    matched.Count, rules.Count, coreHit, coreTotal));
                                foreach (string s in skipped) log?.Invoke("[UPDATER]   skipped rule " + s);
                            }
                            else
                            {
                                // The staged file keeps Ankama's own bytes; the patched text is
                                // dropped on the floor. 23/23 rules matching is what produced the
                                // 3.3.11 black screen, so "everything applied" is not a reason to
                                // ship it once a client has said it did not boot.
                                log?.Invoke("[UPDATER] " + stamp + " is NOT being patched ("
                                    + (BootState.IsBad(bad, stamp)
                                       ? "a client reported it never booted with these patches"
                                       : "no rule matched this build")
                                    + "); adopting Ankama's bytes for it");
                            }
                        }

                        // Validate the release as it will be served. Other assets
                        // may change without a new script or stylesheet.
                        foreach (string rel in new[] { "build/script.js", "build/styles-native.css" })
                        {
                            string candidate = BundleRelease.Target(staging, rel);
                            string live = BundleRelease.Target(dir, rel);
                            if (File.Exists(candidate) || !File.Exists(live)) continue;
                            Directory.CreateDirectory(Path.GetDirectoryName(candidate));
                            File.Copy(live, candidate);
                        }
                        if (!HasEntryPage(dir) && !HasEntryPage(staging))
                            throw new InvalidDataException("Release has no local entry page.");
                        string stagedWhy;
                        if (!Validate(staging, false, out stagedWhy))
                        {
                            log?.Invoke("[UPDATER] staged bundle rejected (" + stagedWhy + "); keeping the working one");
                            return 0;
                        }

                        // Fail open on non-core misses, the way an application-compat
                        // layer does, reusing the degraded-not-blank logic above for
                        // bad builds (:1071-1091 in the pre-fix numbering): pristine
                        // bytes still boot, a refused update pins the old build
                        // forever. Measured on 1.75.2: rules 6/7/11 rotted (needle
                        // missing) and the old any-skip refusal discarded every
                        // staged bundle, serving the pinned archive indefinitely.
                        // Only a CORE miss refuses now (coreHit<coreTotal): the core
                        // rule(s) are the ones with no degraded fallback. Non-core
                        // misses adopt and are logged by id below, so a rotted rule
                        // is visible hygiene (regenerate tools/patch-rules.txt),
                        // never a launch blocker. Matching is still not sufficient
                        // evidence of a good patch -- build 3.3.11 took 23/23 rules
                        // and the patched series callback still double-fired -- so
                        // the boot canary above remains the arbiter of patched bytes.
                        if (patching && coreTotal > 0 && coreHit < coreTotal)
                        {
                            log?.Invoke("[UPDATER] staged bundle refused: core rule(s) did not match (core "
                                + coreHit + "/" + coreTotal + ", skipped: " + skippedNames
                                + "); keeping the working bundle");
                            return 0;
                        }
                        if (patching && skippedTotal > 0)
                        {
                            log?.Invoke("[UPDATER] adopting despite " + skippedTotal
                                + " non-core rule miss(es) (rotted patch rule id(s): " + skippedNames
                                + "); core " + coreHit + "/" + coreTotal + " applied");
                        }

                        var changes = new List<string>(todo);
                        if (File.Exists(BundleRelease.Target(staging, BundleRelease.Backup)))
                            changes.Add(BundleRelease.Backup);
                        BundleRelease.StageReceipt(staging, files);
                        changes.Add(BundleRelease.Receipt);
                        // Receipt verify (kept): the release staged above must still
                        // be the release on offer at commit time, served script
                        // verified patched-or-vendor bytes from exactly that
                        // manifest — never silently raw bytes of some other build.
                        // Offline, the archived manifest is re-read and compared
                        // the same way instead of re-fetching.
                        var confirmed = archiveDir != null
                            ? BundleRelease.ParseManifest(File.ReadAllText(
                                Path.Combine(archiveDir, "manifest.json"), Encoding.UTF8))
                            : FetchManifest(wc, server);
                        if (files.Count != confirmed.Count
                            || files.Any(pair => !confirmed.TryGetValue(pair.Key, out var token) || token != pair.Value))
                            throw new IOException("Release changed during download; retrying on the next update.");
                        BundleRelease.Commit(dir, changes);
                        int adopted = todo.Count;
                        if (adopted == 0)
                        {
                            log?.Invoke("[UPDATER] removed retired entries from the receipt; local assets were preserved");
                            return 0;
                        }
                        log?.Invoke(string.Format(patching
                            ? "[UPDATER] {0} file(s) updated and patched ({1}/{2} core rules)"
                            : "[UPDATER] {0} file(s) updated unpatched ({1}/{2} core rules)",
                            adopted, coreHit, coreTotal));

                        // The stamp written at the top of this run describes the bundle
                        // that is now replaced. Without re-stamping, the page keeps
                        // asking for the old ?v= and Chromium serves the cached old
                        // build -- an update that installs and stays invisible.
                        RewriteCacheBusters(dir, log);

                        // Synchronize buildVersion to DynamicVersionResolver and app_version.json
                        string newServedBuild = ServedBuildVersion();
                        if (!string.IsNullOrEmpty(newServedBuild))
                        {
                            DynamicVersionResolver.UpdateBuildVersion(newServedBuild, log);
                        }

                        // A patched bundle is a hypothesis. Until a client says it booted,
                        // this is the bundle being judged -- and if the answer never comes,
                        // the note stays and says which build nobody got a verdict on.
                        if (patching) ArmBootCanary(BundleStamp(), log);

                        try { OnBundleUpdated?.Invoke(newServedBuild ?? ""); } catch (Exception ex) { Debug.WriteLine("[WARN] OnBundleUpdated: " + ex.Message); }
                        return adopted;
                    }
                    finally
                    {
                        try { BundleRelease.DiscardStaging(dir); }
                        catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
                        {
                            log?.Invoke("[UPDATER] staged files await cleanup: " + ex.Message);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                log?.Invoke("[UPDATER] skipped: " + ex.Message);
                return 0;
            }
        }
    }
}
