// aipanel.cs - the AI panel: settings, shortcuts, and the autonomous loop.
//
// Replaces the old "AI Commander" strip, which could not work by construction:
// it POSTed natural language to the sentinel parse_command route (a
// route the sentinel does not serve), swallowed the failure, then fell back to a
// keyword match whose default branch was AUTO_FARM -- so any text at all, typed
// or not, became "start farming". The result was then handed to a DOM-click hack
// that guesses at CSS selectors.
//
// What this panel does instead:
//   * Order  - one goal, a handful of steps, run by the real policy through the
//              real directive bridge, so it is validated and recorded.
//   * Auto   - the autonomous loop (agent/autopilot.py) as a child process, with
//              a step budget, a time budget and a stop file.
//   * Quick  - single tool calls (join, pass, follow, stop) posted straight to the
//              bridge at the local bridge port, which is the same path Python uses.
//   * Settings and shortcuts persist to ai_settings.ini next to the exe.
//
// The panel never decides anything itself: it starts a process and shows its
// output. Every guard that matters (schema, no-progress, recovery) lives in
// agent/autopilot.py, where a test can see it.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using DofusFarm.Engine;
#if MAJORSILENCE_FORMS
using Majorsilence.Forms;
using Majorsilence.Forms.Drawing;
#else
using System.Windows.Forms;
#endif

namespace DofusFarm.UI
{
    public sealed class AiSettings
    {
        public string Mode = "off";          // off | order | auto
        public int TargetSlot = 0;           // 0 = all instances (kept for compatibility)
        // 1-based instance slots the panel may drive. Empty = every instance.
        // A single slot used to be the only choice, so one loop could only ever
        // watch one client while four were open.
        public List<int> TargetSlots = new List<int>();
        public string Policy = "planner";    // rule | encoder | planner
        public bool DryRun = false;
        // No wall-clock budget and no interval: the loop runs until the goals are
        // met or the user stops it. Steps 0 = unlimited for the same reason.
        public int Steps = 0;
        public string Goals = "";
        public string Order = "";
        // Per-instance prompts. One shared Goals string meant four clients could
        // only ever be told the same thing; a client with its own entry here is
        // driven by that prompt instead, and Goals remains the default for any
        // instance without one (and for the old single-prompt workflows).
        public Dictionary<string, string> Prompts =
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        // action -> virtual key code. Ints, because Keys.ToString() ordering for
        // modifier combinations ("F12, Control" vs "Control, F12") is not stable
        // enough to compare strings.
        public Dictionary<string, int> Shortcuts = DefaultShortcuts();

        /// <summary>
        /// Not user decisions. Only the planner can plan a quest — the rule maps a goal
        /// to a single tool and the encoder picks a tool for a step that no plan
        /// produced — and a step budget is a debugging aid rather than a setting. Both
        /// were exposed, so the panel could be put into a state that cannot work and
        /// the user had no way to know which of the three policies was the real one.
        /// </summary>
        public void PinDecisions()
        {
            Policy = "planner";
            Steps = 0;
        }

        public static Dictionary<string, int> DefaultShortcuts()
        {
            var map = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            map["start_auto"] = (int)Keys.F5;
            map["stop_all"] = (int)Keys.F6;
            map["send_order"] = (int)Keys.F7;
            map["emergency"] = (int)Keys.F12;
            map["toggle_dry"] = (int)Keys.F8;
            map["edit_prompt"] = (int)Keys.F9;
            return map;
        }

        public static string[] Actions()
        {
            return new string[] { "start_auto", "stop_all", "send_order", "edit_prompt", "emergency", "toggle_dry" };
        }

        public static string ActionLabel(string action)
        {
            switch (action)
            {
                case "start_auto": return "Start / resume the autonomous loop";
                case "stop_all": return "Stop the loop";
                case "send_order": return "Send the order in the box";
                case "edit_prompt": return "Edit the AI prompt";
                case "emergency": return "Emergency stop (all instances)";
                case "toggle_dry": return "Toggle dry run";
                default: return action;
            }
        }

        /// <summary>The prompt that drives this instance: its own when set, else the shared default.</summary>
        public string PromptFor(string instanceId)
        {
            string own;
            if (!string.IsNullOrEmpty(instanceId) && Prompts != null
                && Prompts.TryGetValue(instanceId, out own) && !string.IsNullOrWhiteSpace(own))
                return own;
            return Goals ?? "";
        }

        /// <summary>Set (or clear, with an empty string) this instance's own prompt.</summary>
        public void SetPrompt(string instanceId, string text)
        {
            if (string.IsNullOrEmpty(instanceId)) return;
            if (Prompts == null) Prompts = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (string.IsNullOrWhiteSpace(text)) Prompts.Remove(instanceId);
            else Prompts[instanceId] = text.Trim();
        }

        public static void FillShortcutList(ListView list, Dictionary<string, int> bindings)
        {
            list.Items.Clear();
            foreach (string action in Actions())
            {
                int code;
                string label = bindings.TryGetValue(action, out code) && code != 0
                    ? ((Keys)code).ToString() : "(unset)";
                var item = new ListViewItem(ActionLabel(action));
                item.SubItems.Add(label);
                item.Tag = action;
                list.Items.Add(item);
            }
        }

        public static bool BlockUnbindableKey(KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Tab || e.KeyCode == Keys.Enter || e.KeyCode == Keys.Escape) return true;
            e.SuppressKeyPress = true;
            return false;
        }

        public static string PathFor(string baseDir)
        {
            return System.IO.Path.Combine(baseDir, "ai_settings.ini");
        }

        public static AiSettings Load(string baseDir)
        {
            var s = new AiSettings();
            string path = PathFor(baseDir);
            try
            {
                if (!File.Exists(path)) return s;
                foreach (string raw in File.ReadAllLines(path))
                {
                    string key, val;
                    if (!Ini.TryKeyValue(raw, out key, out val, skipSemicolon: false)) continue;
                    switch (key)
                    {
                        case "mode": s.Mode = val; break;
                        case "target_slot": s.TargetSlot = ParseInt(val, 0); break;
                        case "target_slots":
                            s.TargetSlots = new List<int>();
                            foreach (string part in val.Split(','))
                            {
                                int slot = ParseInt(part.Trim(), 0);
                                if (slot >= 1 && !s.TargetSlots.Contains(slot)) s.TargetSlots.Add(slot);
                            }
                            break;
                        case "policy": s.Policy = val; break;
                        case "dry": s.DryRun = val == "1"; break;
                        case "steps": s.Steps = ParseInt(val, 200); break;
                        case "goals": s.Goals = Unescape(val); break;
                        case "order": s.Order = Unescape(val); break;
                        default:
                            if (key.StartsWith("shortcut."))
                                s.Shortcuts[key.Substring(9)] = ParseInt(val, (int)Keys.None);
                            else if (key.StartsWith("prompt.") && key.Length > 7)
                            {
                                string instance = key.Substring(7);
                                string prompt = Unescape(val);
                                if (!string.IsNullOrWhiteSpace(prompt)) s.Prompts[instance] = prompt;
                            }
                            break;
                    }
                }
            }
            catch (Exception ex)
            {
                // A corrupt or unreadable settings file must not stop the app from
                // starting, but it must not be invisible either: without this line the
                // only symptom is that every preference silently reverted to its
                // default, which reads as "the app forgot my settings" and gives the
                // operator nothing to act on. The path is in the message because the
                // usual cause is a file being edited by hand while it is loaded.
                Debug.WriteLine("[WARN] aipanel: AiSettings.Load(" + path + "): "
                                + ex.GetType().Name + ": " + ex.Message);
            }
            foreach (string a in Actions())
                if (!s.Shortcuts.ContainsKey(a)) s.Shortcuts[a] = DefaultShortcuts()[a];
            return s;
        }

        public void Save(string baseDir)
        {
            try
            {
                var sb = new StringBuilder();
                sb.AppendLine("# DofusFarm AI panel settings");
                sb.AppendLine("mode=" + Mode);
                // target_slot stays the first selection (0 = all) so an older build
                // reading this file still points at a real instance.
                TargetSlot = TargetSlots != null && TargetSlots.Count > 0 ? TargetSlots[0] : 0;
                sb.AppendLine("target_slot=" + TargetSlot.ToString());
                sb.AppendLine("target_slots=" + string.Join(",",
                    (TargetSlots ?? new List<int>()).ConvertAll(delegate(int v) { return v.ToString(); }).ToArray()));
                sb.AppendLine("dry=" + (DryRun ? "1" : "0"));
                sb.AppendLine("goals=" + Escape(Goals));
                sb.AppendLine("order=" + Escape(Order));
                if (Prompts != null)
                {
                    var names = new List<string>(Prompts.Keys);
                    names.Sort(StringComparer.OrdinalIgnoreCase);
                    foreach (string instance in names)
                    {
                        if (string.IsNullOrWhiteSpace(instance)) continue;
                        string prompt = Prompts[instance];
                        if (string.IsNullOrWhiteSpace(prompt)) continue;
                        sb.AppendLine("prompt." + instance + "=" + Escape(prompt));
                    }
                }
                sb.AppendLine("# Shortcuts (VK codes: F5=116, F6=117, F7=118, F8=119, F9=120, F12=123)");
                foreach (KeyValuePair<string, int> kv in Shortcuts)
                    sb.AppendLine("shortcut." + kv.Key + "=" + kv.Value.ToString());
                File.WriteAllText(PathFor(baseDir), sb.ToString());
            }
            catch (Exception ex) { Debug.WriteLine("[WARN] aipanel: " + ex.Message); }
        }

        private static int ParseInt(string v, int fallback)
        {
            int r;
            return int.TryParse(v, out r) ? r : fallback;
        }

        // Newlines are the one thing that cannot survive a line-based file.
        private static string Escape(string v)
        {
            if (v == null) return "";
            return v.Replace("\\", "\\\\").Replace("\r", "").Replace("\n", "\\n");
        }

        private static string Unescape(string v)
        {
            if (v == null) return "";
            var sb = new StringBuilder();
            for (int i = 0; i < v.Length; i++)
            {
                if (v[i] == '\\' && i + 1 < v.Length)
                {
                    char n = v[++i];
                    if (n == 'n') sb.Append('\n');
                    else if (n == '\\') sb.Append('\\');
                    else { sb.Append('\\'); sb.Append(n); }
                }
                else sb.Append(v[i]);
            }
            return sb.ToString();
        }
    }
}
