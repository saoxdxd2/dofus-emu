using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using DofusFarm.Native;

namespace DofusFarm.Engine
{
    public static class AccountPool
    {
        private static KeyValuePair<string, string>[] _cachedAccountPool;
        private static DateTime _cachedAccountPoolUtc = DateTime.MinValue;
        private static readonly object _accountPoolLock = new object();

        private static readonly ConcurrentDictionary<string, string> _activeAccountClaims =
            new ConcurrentDictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        public static KeyValuePair<string, string>? GetAccountForSlot(int slot) {
            try {
                lock (_accountPoolLock) {
                    // Credentials are explicit, per-user settings. Never search the checkout,
                    // the install directory, or a parent for another person's account file.
                    string accountFile = Path.GetFullPath(Path.Combine(PlatformPaths.AppDataRoot, "accounts.txt"));
                    var pool = FarmEngine.EnsureFilePool(accountFile, ref _cachedAccountPool, ref _cachedAccountPoolUtc, l => {
                        int cIdx = l.IndexOf(':');
                        return (cIdx > 0 && cIdx < l.Length - 1)
                            ? new KeyValuePair<string, string>(l.Substring(0, cIdx).Trim(), l.Substring(cIdx + 1).Trim())
                            : default(KeyValuePair<string, string>);
                    }, kv => !string.IsNullOrEmpty(kv.Key) && !string.IsNullOrEmpty(kv.Value));
                    return (pool != null && Math.Abs(slot) < pool.Length) ? (KeyValuePair<string, string>?)pool[Math.Abs(slot)] : null;
                }
            }
            catch { return null; }
        }

        public static int GetAccountPoolCount() {
            try { lock (_accountPoolLock) { GetAccountForSlot(0); return _cachedAccountPool != null ? _cachedAccountPool.Length : 0; } } catch { return 0; }
        }

        /// <summary>The instance already live on this login, or null when it is free.</summary>
        public static string AccountActiveElsewhere(string login, string selfInstanceId) {
            try {
                if (string.IsNullOrEmpty(login)) return null;
                string norm = login.Trim();
                foreach (var kv in _activeAccountClaims)
                    if (!string.Equals(kv.Key, selfInstanceId, StringComparison.OrdinalIgnoreCase) &&
                        string.Equals(kv.Value, norm, StringComparison.OrdinalIgnoreCase))
                        return kv.Key;
            }
            catch (Exception ex) { Trace.WriteLine("[FarmEngine] AccountActiveElsewhere error: " + ex.Message); }
            return null;
        }

        public static string ClaimAccount(string instanceId, string login) {
            try {
                if (string.IsNullOrEmpty(instanceId) || string.IsNullOrEmpty(login)) return null;
                string conflict = AccountActiveElsewhere(login, instanceId);
                if (conflict != null) return conflict;
                _activeAccountClaims[instanceId] = login.Trim();
            }
            catch (Exception ex) { Trace.WriteLine("[FarmEngine] ClaimAccount error: " + ex.Message); }
            return null;
        }

        public static void ReleaseAccount(string instanceId) {
            string removed;
            if (!string.IsNullOrEmpty(instanceId)) _activeAccountClaims.TryRemove(instanceId, out removed);
        }
    }
}
