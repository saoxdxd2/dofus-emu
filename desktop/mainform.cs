using System;

using System.Collections.Concurrent;

using System.Collections.Generic;

using System.ComponentModel;

using System.Diagnostics;

using System.Drawing;
using ContentAlignment = Majorsilence.Forms.ContentAlignment;
#if MAJORSILENCE_FORMS
using Majorsilence.Forms.Drawing;
#endif

using Majorsilence.Forms.Drawing.Drawing2D;

using System.IO;

using System.Linq;

using System.Runtime.CompilerServices;

using System.Runtime.InteropServices;

using System.Text;

using System.Text.RegularExpressions;

using System.Threading;

using System.Threading.Tasks;

#if MAJORSILENCE_FORMS
using Majorsilence.Forms;
#else
using System.Windows.Forms;
#endif

using DofusFarm.Engine;

using DofusFarm.Hardware;

using DofusFarm.Native;



namespace DofusFarm.UI

{

    public class MainForm : Form

    {

        internal static readonly Regex RxDigits = new Regex(@"(\d+)", RegexOptions.Compiled);

        private static readonly Regex RxTrailingDigits = new Regex(@"(\d+)$", RegexOptions.Compiled);

        private static readonly Regex RxLogPrefix = new Regex(@"^\[\d{2}:\d{2}:\d{2}\]\s*", RegexOptions.Compiled);



        // Pre-cached GDI+ brushes and pens to eliminate per-frame allocations in OnGridCellPainting

        private static readonly SolidBrush BrushPillRunBg = new SolidBrush(Color.FromArgb(16, 52, 42));

        private static readonly SolidBrush BrushPillStopBg = new SolidBrush(Color.FromArgb(30, 33, 44));

        private static readonly SolidBrush BrushBtnDefaultBg = new SolidBrush(Color.FromArgb(38, 42, 56));

        private static readonly SolidBrush BrushBtnStopBg = new SolidBrush(Color.FromArgb(153, 27, 27));

        private static readonly SolidBrush BrushBtnLaunchBg = new SolidBrush(Color.FromArgb(29, 78, 216));

        private static readonly SolidBrush BrushBtnEditCloneBg = new SolidBrush(Color.FromArgb(30, 41, 59));

        private static readonly SolidBrush BrushBtnDeleteBg = new SolidBrush(Color.FromArgb(45, 26, 34));

        private static readonly SolidBrush BrushBtnResetBg = new SolidBrush(Color.FromArgb(56, 38, 18));



        private static readonly Pen PenBtnDefault = new Pen(Color.FromArgb(55, 62, 82), 1f);

        private static readonly Pen PenBtnStop = new Pen(Color.FromArgb(220, 38, 38), 1f);

        private static readonly Pen PenBtnLaunch = new Pen(Color.FromArgb(59, 130, 246), 1f);

        private static readonly Pen PenBtnEditClone = new Pen(Color.FromArgb(71, 85, 105), 1f);

        private static readonly Pen PenBtnDelete = new Pen(Color.FromArgb(127, 29, 29), 1f);

        private static readonly Pen PenBtnReset = new Pen(Color.FromArgb(180, 83, 9), 1f);



        private static readonly Color ColGreen = Color.FromArgb(52, 211, 153);

        private static readonly Color ColMuted = Color.FromArgb(148, 163, 184);

        private static readonly Color ColBlueText = Color.FromArgb(147, 197, 253);

        private static readonly Color ColAmberText = Color.FromArgb(251, 191, 36);

        private static readonly Color ColRedText = Color.FromArgb(248, 113, 113);

        private static readonly Font FontBtnBold = new Font("Segoe UI", 9f, FontStyle.Bold);

        private static readonly Font FontBtnReg = new Font("Segoe UI", 9f, FontStyle.Regular);



        internal static readonly int[] RamChoices = { 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384 };

        internal static readonly int[] CoreChoices = { 0, 1, 2, 3, 4, 6, 8 };



        private FarmEngine _engine;

        private FarmWatchdog _watchdog;

        private PriorityGovernor _governor;

        private HardwareSpecs _specs;



        private IClientBackend _activeBackend;

        private EmulatorBackend _emulatorBackend;

        private IClientBackend _webViewBackend;

        private AgentDirectiveBridge _agentBridge;



        private Panel _headerPanel;

        private Label _titleLabel;

        private Label _specsLabel;

        private Label _lblActiveBadge;

        private Label _lblVersionBadge;



        private Panel _toolbarPanel;

        private Button _btnLaunchFarm;

        private Button _btnStopAll;

        private Button _btnAddSlot;

        private Button _btnEditSelected;

        private Button _btnDeleteSelected;

        private Button _btnRelayout;

        private Button _btnCascade;

        private Button _btnProxies;



        private Label _lblBackend;



        private Label _lblGpu;

        private ComboBox _cmbGpu;

        private Label _lblRamBadge;

        private Label _lblEngineNotice;

        private ContextMenuStrip _rowMenu;

        private bool _suppressGpuEvent = false;

        private bool _keepInstancesOnExit = true;

        // True once the always-on AI has adopted the clients that were already
        // running when the app started. New launches are adopted at the launch site.
        private bool _autoAiBootstrapped;



        private DataGridView _grid;

        private Font _cellBadgeFont;

        private Font _customNameFont;



        private Panel _statusPanel;

        private Label _lblStatusText;

        private Button _btnFocus1;

        private Button _btnFocus2;

        private Button _btnFocus3;

        private Button _btnFocus4;



        private AiPanel _aiPanel;

        private Panel _navPanel;

        private Panel _pageHost;

        private Panel _pageInstances;

        private SettingsPage _pageSettings;
        private Label _aiLive;
        private Majorsilence.Forms.Timer _aiLiveTimer;
        private Label _netLive;
        private Majorsilence.Forms.Timer _netLiveTimer;
        private int _netBusy;
        // Same port as AiPanel.BrainPort, restated because that const is private to another
        // class. If the two ever part, the file fallback still paints the pipeline's last real
        // report -- the pill goes amber, it does not lie green.
        private static readonly int NetDaemonPort = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_NET_DAEMON_PORT") ?? "", out var _ndp) && _ndp > 0 ? _ndp : (8800 + 95);
        private bool _aiPushedRunning;
        // Per-instance badge state: the id is the client, the bool is whether ITS
        // loop was running the last time we told it.
        private readonly Dictionary<string, bool> _aiPushedByInstance = new Dictionary<string, bool>();
        // Same, for the third answer: a start was asked for and has not landed yet.
        // Kept apart from the running flag so the two can be diffed separately -- a
        // pending start that becomes a real loop must push twice, and only a
        // separate map can see that.
        private readonly Dictionary<string, bool> _aiPushedWaiting = new Dictionary<string, bool>();

        private ShortcutsPage _pageShortcuts;

        private LogsPage _pageLogs;

        private readonly List<Button> _navButtons = new List<Button>();

        private int _navIndex;



        private Majorsilence.Forms.Timer _syncTimer;

        private string _lastStateSignature = "";

        private int _isSyncing = 0;

        private int _refreshPendingForce = 0;

        private int _shutdownStarted = 0;

        private int _shutdownComplete = 0;

        private static readonly Random Rng = new Random();



        private volatile bool _isClosing = false;

        private volatile bool _isFarmLaunching = false;

        private readonly ConcurrentDictionary<string, byte> _inFlightOps = new ConcurrentDictionary<string, byte>(StringComparer.OrdinalIgnoreCase);

        private readonly object _opsLock = new object();

        private readonly object _logFileLock = new object();

        private static readonly string LogFilePath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "DofusFarm.log");

        private StreamWriter _logWriter;

        private int _logWritesSinceFlush = 0;

        private static readonly long LogMaxBytes = long.TryParse(Environment.GetEnvironmentVariable("DOFUS_LOG_MAX_BYTES") ?? "", out var _lmb) && _lmb > 0 ? _lmb : (64L * 1024 * 1024);

        private long _logBytes = 0;

        private readonly ConcurrentQueue<string> _logQueue = new ConcurrentQueue<string>();



        private readonly AutoResetEvent _logSignal = new AutoResetEvent(false);



        private Thread _logWorker;



        private volatile bool _logWorkerStop = true;

        private volatile string _pendingStatusText;

        private int _statusTextPending = 0;



        [MethodImpl(MethodImplOptions.AggressiveInlining)]

        internal static int ParseFirstInt(object val, int fallback)

        {

            if (val == null) return fallback;

            string s = val.ToString();

            if (s.StartsWith("Auto", StringComparison.OrdinalIgnoreCase) || s.Contains("Shared")) return 0;

            Match m = RxDigits.Match(s);

            int parsed;

            return (m.Success && int.TryParse(m.Groups[1].Value, out parsed)) ? parsed : fallback;

        }



        [MethodImpl(MethodImplOptions.AggressiveInlining)]

        private bool TryBeginOp(string key) { return !string.IsNullOrEmpty(key) && _inFlightOps.TryAdd(key, 0); }



        [MethodImpl(MethodImplOptions.AggressiveInlining)]

        private void EndOp(string key) { byte b; if (!string.IsNullOrEmpty(key)) _inFlightOps.TryRemove(key, out b); }



        private void SafeUi(Action action, bool async)

        {

            if (IsDisposed || !IsHandleCreated) return;

            // One funnel for the whole host. `async` keeps BeginInvoke's deferred
            // semantics (Post always queues), and both paths are bounded and drained
            // at ~30 Hz by UiDispatcher instead of one message-pump entry per call.

            if (async) UiDispatcher.Instance.Post(action);

            else UiDispatcher.Instance.Send(action);

        }



        private void SafeInvoke(Action action) { SafeUi(action, false); }

        private void SafeBeginInvoke(Action action) { SafeUi(action, true); }



        private Process _sentinelProcess;



        public MainForm()

        {

            InitializeComponent();

            // Unhandled async/event exceptions land in the same log as everything else.
            UiDispatcher.ErrorSink = Log;

            StartLogWriter();

            InitializeEngine();

            TryStartSingletonSentinel();

            StartLaunchRequestPoller();

        }

        private Majorsilence.Forms.Timer _launchRequestTimer;

        // A second `DofusFarm.exe --launch <name>` forwards the name through this
        // file (see Program.WriteLaunchRequest) instead of having it dropped by the
        // single-instance mutex. One small file, polled once a second, is cheaper
        // than a second IPC channel and cannot race the mutex.
        //
        // The same poller carries the OAuth callback: when the system browser finishes
        // a sign-in it hits `dofustouch://authorized?code=...`, Windows starts this exe
        // with that URL, and the second instance writes it to `oauth_deeplink.txt`
        // (Program.WriteDeepLinkRequest). Two files, one poller, no second IPC channel.
        private void StartLaunchRequestPoller()
        {
            try
            {
                string dir = Path.Combine(Environment.GetFolderPath(
                    Environment.SpecialFolder.LocalApplicationData), "DofusFarm");
                string path = Path.Combine(dir, "launch_request.txt");
                string deepLinkPath = Path.Combine(dir, "oauth_deeplink.txt");
                _launchRequestTimer = new Majorsilence.Forms.Timer();
                _launchRequestTimer.Interval = 1000;
                _launchRequestTimer.Tick += delegate
                {
                    try
                    {
                        if (File.Exists(deepLinkPath))
                        {
                            string url = File.ReadAllText(deepLinkPath).Trim();
                            try { File.Delete(deepLinkPath); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                            if (!string.IsNullOrEmpty(url)) DeliverDeepLink(url);
                        }
                        if (!File.Exists(path)) return;
                        string name = File.ReadAllText(path).Trim();
                        try { File.Delete(path); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                        if (string.IsNullOrEmpty(name)) return;
                        if (name.StartsWith("reset:", StringComparison.OrdinalIgnoreCase))
                        {
                            Log("[CLI] forwarded reset request: " + name.Substring(6));
                            ResetInstanceFromCommandLine(name.Substring(6));
                        }
                        else
                        {
                            Log("[CLI] forwarded launch request: " + name);
                            LaunchInstanceFromCommandLine(name);
                        }
                    }
                    catch (Exception ex) { Trace.WriteLine("[CLI] LaunchRequestTimer tick error: " + ex.Message); }
                };
                _launchRequestTimer.Start();
            }
            catch (Exception ex) { Trace.WriteLine("[CLI] InitLaunchRequestTimer error: " + ex.Message); }
        }

        /// <summary>Give the OAuth callback to the client that asked for it.
        ///
        /// The URL arrives from the OS with no instance attached, so the client is the
        /// one that opened the browser (OAuthBrowserHandoff.TakePending). When nothing
        /// is pending -- a callback after a restart, or a sign-in started outside the
        /// app -- it goes to the only open client if there is exactly one, and is logged
        /// rather than guessed at when there are several: feeding a code to the wrong
        /// client is a wrong account, not a lost click.
        /// </summary>
        private void DeliverDeepLink(string url)
        {
            try
            {
                string target = null;
                try { target = OAuthBrowserHandoff.TakePending(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                if (string.IsNullOrEmpty(target))
                {
                    List<string> ids = null;
                    try { ids = new List<string>(_webViewBackend.GetActiveInstanceIds()); } catch { ids = null; }
                    if (ids != null && ids.Count == 1) target = ids[0];
                }
                if (string.IsNullOrEmpty(target))
                {
                    Log("[OAUTH] sign-in callback arrived but no client is waiting for it; dropped: " + url);
                    return;
                }
                string js = "window.__onDeepLinkCallback && window.__onDeepLinkCallback(" + JsQuote(url) + ")";
                _webViewBackend.ExecuteScriptOnInstance(target, js);
                Log("[OAUTH] " + target + ": delivered the sign-in callback from the system browser");
            }
            catch (Exception ex)
            {
                Log("[OAUTH] could not deliver the sign-in callback: " + ex.Message);
            }
        }



        private void TryStartSingletonSentinel()

        {

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    string baseDir = AppDomain.CurrentDomain.BaseDirectory;

                    string sentinelScript = Path.Combine(baseDir, @"dofus-network\networkhealth\sentinel.py");

                    if (!File.Exists(sentinelScript)) return;



                    string pyExe = FindPythonExecutable();

                    if (string.IsNullOrEmpty(pyExe)) return;



                    ProcessStartInfo psi = new ProcessStartInfo

                    {

                        FileName = pyExe,

                        Arguments = string.Format("\"{0}\"", sentinelScript),

                        WorkingDirectory = baseDir,

                        CreateNoWindow = true,

                        UseShellExecute = false,

                        WindowStyle = ProcessWindowStyle.Hidden

                    };

                    _sentinelProcess = Process.Start(psi);

                    Thread.Sleep(900);
                    int sentinelPort = NetworkSettings.BrainPort;
                    if (_sentinelProcess != null && _sentinelProcess.HasExited)
                    {
                        if (IsLocalPortListening(sentinelPort))
                        {
                            try { _sentinelProcess.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                            _sentinelProcess = null;
                            Log(string.Format("🧠 Singleton AI Sentinel already running on port {0} - reusing it.", sentinelPort));
                        }
                        else Log("⚠ Singleton AI Sentinel exited immediately - check the dofus-network logs.");
                    }
                    else Log(string.Format("🧠 Singleton AI Sentinel daemon auto-started (Port {0}).", sentinelPort));

                }

                catch (Exception ex) { Log("⚠ Singleton AI Sentinel failed to start: " + ex.Message); }

            });

        }



        private static bool IsLocalPortListening(int port)

        {

            try

            {

                using (var c = new System.Net.Sockets.TcpClient())

                {

                    IAsyncResult ar = c.BeginConnect("127.0.0.1", port, null, null);

                    if (!ar.AsyncWaitHandle.WaitOne(300)) return false;

                    try { c.EndConnect(ar); return true; } catch { return false; }

                }

            }

            catch { return false; }

        }



        private static string FindPythonExecutable()
        {
            return PythonLocator.Find();
        }

        private static ComboBox CreateCombo(int x, int y, int width, object[] items, int selectedIndex)

        {

            var cmb = new ComboBox

            {

                DropDownStyle = ComboBoxStyle.DropDownList,

                BackColor = Color.FromArgb(28, 30, 40),

                ForeColor = Color.White,

                FlatStyle = FlatStyle.Flat,

                Width = width,

                Location = new Point(x, y)

            };

            cmb.Items.AddRange(items);

            if (selectedIndex >= 0 && selectedIndex < items.Length) cmb.SelectedIndex = selectedIndex;

            return cmb;

        }



        private static DataGridViewButtonColumn CreateBtnCol(string name, string header, string text, int width, bool useColText = true)

        {

            return new DataGridViewButtonColumn

            {

                Name = name, HeaderText = header, Text = text,

                UseColumnTextForButtonValue = useColText, FlatStyle = FlatStyle.Flat, Width = width

            };

        }



        private void InitializeComponent()

        {

            Text = "Dofus Touch Farm Manager v2.3";

            Size = new Size(1220, 680);

            MinimumSize = new Size(1060, 520);

            StartPosition = FormStartPosition.CenterScreen;

            BackColor = Color.FromArgb(18, 19, 24);

            ForeColor = Color.FromArgb(235, 235, 240);

            Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            DoubleBuffered = true;



            _cellBadgeFont = new Font("Segoe UI", 8.5f, FontStyle.Bold);

            _customNameFont = new Font("Segoe UI", 9.5f, FontStyle.Bold);



            string iconPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "app_icon.ico");

            if (File.Exists(iconPath)) { try { Icon = new Icon(iconPath); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }



            _headerPanel = new Panel { Dock = DockStyle.Top, Height = 68, BackColor = Color.FromArgb(24, 26, 34), Padding = new Padding(18, 8, 18, 8) };

            _titleLabel = new Label { Text = "DOFUS TOUCH FARM MANAGER", Font = new Font("Segoe UI", 13f, FontStyle.Bold), ForeColor = Color.White, AutoSize = true, Location = new Point(18, 10) };

            _specsLabel = new Label { Text = "Checking PC hardware configuration...", Font = new Font("Segoe UI", 9f), ForeColor = ColMuted, AutoSize = true, Location = new Point(19, 38) };

            _lblActiveBadge = new Label { Text = "● 0 / 4 Running", Font = new Font("Segoe UI", 10.5f, FontStyle.Bold), ForeColor = ColMuted, AutoSize = true, Anchor = AnchorStyles.Top | AnchorStyles.Right, Location = new Point(_headerPanel.Width - 175, 22) };

            _lblVersionBadge = new Label { Text = "⚡ Version: resolving...", Font = new Font("Segoe UI", 9.5f, FontStyle.Bold), ForeColor = ColBlueText, AutoSize = true, Anchor = AnchorStyles.Top | AnchorStyles.Right, Location = new Point(_headerPanel.Width - 365, 23), Cursor = Cursors.Hand };

            _lblVersionBadge.Click += delegate { RefreshDofusVersion(true); };

            _headerPanel.Controls.AddRange(new Control[] { _titleLabel, _specsLabel, _lblVersionBadge, _lblActiveBadge });



            _toolbarPanel = new Panel { Dock = DockStyle.Top, Height = 88, BackColor = Color.FromArgb(21, 22, 29), Padding = new Padding(18, 6, 18, 6) };

            const int btnY = 8, btnH = 32;



            _btnLaunchFarm = CreateButton("Launch All", Color.FromArgb(37, 99, 235), Color.FromArgb(59, 130, 246), Color.White, 112, btnH, true, 16, btnY, OnLaunchFarmClick);

            _btnStopAll = CreateButton("Stop All", Color.FromArgb(185, 28, 28), Color.FromArgb(220, 38, 38), Color.White, 80, btnH, true, 134, btnY, OnStopAllClick);

            _btnAddSlot = CreateButton("+ Add", Color.FromArgb(16, 150, 108), Color.FromArgb(16, 185, 129), Color.White, 76, btnH, true, 220, btnY, OnAddSlotClick);

            _btnEditSelected = CreateButton("Edit", Color.FromArgb(40, 44, 58), Color.FromArgb(55, 62, 80), Color.White, 62, btnH, false, 302, btnY, OnEditSelectedClick);

            _btnDeleteSelected = CreateButton("Delete", Color.FromArgb(153, 27, 27), Color.FromArgb(220, 38, 38), Color.White, 72, btnH, true, 370, btnY, OnDeleteSelectedClick);

            _btnRelayout = CreateButton("⊞ Tile 4x", Color.FromArgb(40, 44, 58), Color.FromArgb(55, 62, 80), Color.White, 78, btnH, false, 448, btnY, OnRelayoutClick);

            _btnCascade = CreateButton("Cascade", Color.FromArgb(40, 44, 58), Color.FromArgb(55, 62, 80), Color.White, 72, btnH, false, 532, btnY, OnCascadeClick);

            _btnProxies = CreateButton("🎲 Proxies", Color.FromArgb(79, 70, 229), Color.FromArgb(99, 102, 241), Color.White, 84, btnH, false, 610, btnY, delegate
            {
                string p = Path.Combine(Environment.CurrentDirectory, "proxies.txt");
                if (!File.Exists(p)) p = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "proxies.txt");
                try
                {
                    if (File.Exists(p)) Process.Start("notepad.exe", p);
                    else MessageBox.Show("proxies.txt not found.", "Proxies Pool", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                catch (Exception ex) { MessageBox.Show("Error opening proxies.txt: " + ex.Message); }
            });

            Color lblCol = Color.FromArgb(180, 185, 195);

            // There is no engine selector any more: WebView2 is the only backend.
            // The Android/QEMU path is still compiled (FarmEngine needs it for the
            // legacy launch helpers) but nothing in the UI can select it.
            _lblBackend = new Label { Text = "Engine: WebView2", ForeColor = lblCol, AutoSize = true, Location = new Point(704, 15) };



            const int row2Y = 47;

            _lblGpu = new Label { Text = "GPU:", ForeColor = lblCol, AutoSize = true, Location = new Point(16, row2Y + 3) };

            _cmbGpu = CreateCombo(54, row2Y, 118, new object[] { "Host (OpenGL)", "ANGLE (D3D11)", "SwiftShader" }, 0);

            _cmbGpu.SelectedIndexChanged += OnGpuModeChanged;



            _lblRamBadge = new Label

            {

                Text = "⚡ Resource Architecture: Dynamic Shared RAM & CPU Pool (Auto-Balanced)",

                ForeColor = Color.FromArgb(52, 211, 153),

                Font = new Font("Segoe UI", 9f, FontStyle.Bold),

                AutoSize = true,

                Location = new Point(190, row2Y + 4)

            };



            _lblEngineNotice = new Label

            {

                Text = "⚡ Standalone WebView2 enabled with hardware WebGL & per-slot user-data isolation.",

                ForeColor = Color.FromArgb(56, 189, 248),

                Font = new Font("Segoe UI", 8.5f, FontStyle.Italic),

                AutoSize = true,

                Location = new Point(660, row2Y + 4)

            };



            _toolbarPanel.Controls.AddRange(new Control[]

            {

                _btnLaunchFarm, _btnStopAll, _btnAddSlot, _btnEditSelected, _btnDeleteSelected,

                _btnRelayout, _btnCascade, _lblBackend,

                _lblGpu, _cmbGpu, _lblRamBadge, _lblEngineNotice

            });



            _grid = new DataGridView

            {

                Dock = DockStyle.Fill,

                BackgroundColor = Color.FromArgb(16, 17, 22),

                ForeColor = Color.FromArgb(240, 240, 245),

                GridColor = Color.FromArgb(32, 35, 45),

                BorderStyle = BorderStyle.None,

                CellBorderStyle = DataGridViewCellBorderStyle.SingleHorizontal,

                ColumnHeadersBorderStyle = DataGridViewHeaderBorderStyle.None,

                EnableHeadersVisualStyles = false,

                RowHeadersVisible = false,

                AllowUserToAddRows = false,

                AllowUserToDeleteRows = false,

                SelectionMode = DataGridViewSelectionMode.FullRowSelect,

                MultiSelect = false,

                RowTemplate = { Height = 44 },

                ColumnHeadersHeight = 38,

                ShowCellToolTips = true,

                ReadOnly = true

            };



            EnableGridDoubleBuffering();

            _grid.ColumnHeadersDefaultCellStyle.BackColor = Color.FromArgb(26, 28, 37);

            _grid.ColumnHeadersDefaultCellStyle.ForeColor = ColMuted;

            _grid.ColumnHeadersDefaultCellStyle.Font = new Font("Segoe UI", 9f, FontStyle.Bold);

            _grid.ColumnHeadersDefaultCellStyle.Padding = new Padding(8, 4, 8, 4);

            _grid.DefaultCellStyle.BackColor = Color.FromArgb(18, 19, 25);

            _grid.DefaultCellStyle.ForeColor = Color.FromArgb(240, 240, 245);

            _grid.DefaultCellStyle.SelectionBackColor = Color.FromArgb(30, 41, 59);

            _grid.DefaultCellStyle.SelectionForeColor = Color.White;

            _grid.DefaultCellStyle.Padding = new Padding(8, 4, 8, 4);

            _grid.AlternatingRowsDefaultCellStyle.BackColor = Color.FromArgb(22, 24, 32);



            _grid.Columns.AddRange(

                new DataGridViewTextBoxColumn { Name = "Status", HeaderText = "STATUS", Width = 100 },

                new DataGridViewTextBoxColumn { Name = "CustomName", HeaderText = "INSTANCE NAME", AutoSizeMode = DataGridViewAutoSizeColumnMode.Fill, FillWeight = 115, MinimumWidth = 110 },

                new DataGridViewTextBoxColumn { Name = "Name", HeaderText = "SLOT", Width = 78 },

                new DataGridViewTextBoxColumn { Name = "Ram", HeaderText = "HOST MEMORY", Width = 96 },

                new DataGridViewTextBoxColumn { Name = "Cores", HeaderText = "HOST CPU", Width = 92 },

                new DataGridViewTextBoxColumn { Name = "Device", HeaderText = "DEVICE PROFILE", AutoSizeMode = DataGridViewAutoSizeColumnMode.Fill, FillWeight = 135, MinimumWidth = 125 },

                new DataGridViewTextBoxColumn { Name = "Proxy", HeaderText = "NETWORK", Width = 138 },

                CreateBtnCol("Action", "ACTION", "Launch", 78, false),

                CreateBtnCol("Ai", "AI", "AI", 74, false),

                CreateBtnCol("Edit", "EDIT", "Edit", 66),

                CreateBtnCol("Clone", "CLONE", "Clone", 66),

                CreateBtnCol("Reset", "RESET", "Reset", 66),

                CreateBtnCol("Delete", "DELETE", "Delete", 72)

            );



            _rowMenu = new ContextMenuStrip { BackColor = Color.FromArgb(26, 28, 37), ForeColor = Color.White };

            _rowMenu.Items.Add("Launch / Stop (Active Engine)", null, delegate { TriggerSelectedRowAction("Action"); });
            _rowMenu.Items.Add("🤖 AI On / Off for this instance", null, delegate { TriggerSelectedRowAction("Ai"); });

            _rowMenu.Items.Add("⚡ Launch in Standalone WebView2", null, delegate { LaunchSelectedInWebView2(); });


            _rowMenu.Items.Add(new ToolStripSeparator());

            _rowMenu.Items.Add("Edit Instance...", null, delegate { OnEditSelectedClick(null, EventArgs.Empty); });

            _rowMenu.Items.Add("🎲 Randomize Proxy (Pin Once)", null, delegate { RandomizeSelectedInstanceProxy(); });

            _rowMenu.Items.Add("🔄 Reset to Auto-Random (Default)", null, delegate { ResetSelectedInstanceProxy(); });

            _rowMenu.Items.Add("Clone Instance...", null, delegate { TriggerSelectedRowAction("Clone"); });

            _rowMenu.Items.Add("♻ Reset Instance (fresh guest)...", null, delegate
            {
                if (_grid.SelectedRows.Count == 0) return;
                var selected = _grid.SelectedRows[0].Tag as InstanceModel;
                if (selected != null) PromptAndResetInstance(selected);
            });

            _rowMenu.Items.Add(new ToolStripSeparator());

            _rowMenu.Items.Add("Delete Selected Instance", null, delegate { OnDeleteSelectedClick(null, EventArgs.Empty); }).ForeColor = ColRedText;

            _rowMenu.Items.Add("Delete ALL Instances...", null, delegate { PromptAndDeleteAllInstances(); }).ForeColor = ColRedText;



            _grid.CellPainting += OnGridCellPainting;

            _grid.CellMouseClick += OnGridCellMouseClick;

            _grid.CellDoubleClick += OnGridCellDoubleClick;

            _grid.KeyDown += OnGridKeyDown;

            _grid.CellMouseEnter += OnGridCellMouseEnter;

            _grid.CellMouseLeave += delegate { _grid.Cursor = Cursors.Default; };






            _statusPanel = new Panel { Dock = DockStyle.Bottom, Height = 36, BackColor = Color.FromArgb(24, 26, 34), Padding = new Padding(18, 6, 18, 6) };

            _lblStatusText = new Label

            {

                Text = "Ready — Double-click any instance or click 'Edit' to customize its Name, RAM, or CPU Cores.",

                Font = new Font("Segoe UI", 9f), ForeColor = ColMuted, AutoSize = true, Location = new Point(18, 9)

            };

            var lblFocus = new Label { Text = "Quick Focus:", ForeColor = ColMuted, AutoSize = true, Anchor = AnchorStyles.Top | AnchorStyles.Right, Location = new Point(_statusPanel.Width - 260, 9) };



            _btnFocus1 = CreateFocusButton("#1", _statusPanel.Width - 175, 0);

            _btnFocus2 = CreateFocusButton("#2", _statusPanel.Width - 133, 1);

            _btnFocus3 = CreateFocusButton("#3", _statusPanel.Width - 91, 2);

            _btnFocus4 = CreateFocusButton("#4", _statusPanel.Width - 49, 3);



            _statusPanel.Controls.AddRange(new Control[] { _lblStatusText, lblFocus, _btnFocus1, _btnFocus2, _btnFocus3, _btnFocus4 });

            BuildPages();

            Controls.AddRange(new Control[] { _pageHost, _statusPanel, _navPanel, _headerPanel });



            int refreshMs = RuntimeSettings.Current.RefreshMs;

            _syncTimer = new Majorsilence.Forms.Timer { Interval = refreshMs > 0 ? refreshMs : 4000 };

            _syncTimer.Tick += OnSyncTimerTick;

            if (refreshMs > 0) _syncTimer.Start();



            RefreshDofusVersion(false);

        }



        private void RefreshDofusVersion(bool forceRefresh)

        {

            if (_lblVersionBadge != null)

            {

                _lblVersionBadge.Text = "⚡ Checking version...";

                _lblVersionBadge.ForeColor = ColAmberText;

            }

            // Async all the way. The old chain read `t.Result` inside ContinueWith,
            // which blocks whatever thread the continuation lands on -- and the probe
            // is a network call, so a slow store made startup wait on it. The guard is
            // the centralized boundary: a failed probe reports and leaves the badge on
            // its fallback instead of faulting an unobserved task.

            UiDispatcher.Instance.Guard("RefreshDofusVersion",

                delegate { return RefreshDofusVersionAsync(forceRefresh); });

        }

        private async Task RefreshDofusVersionAsync(bool forceRefresh)

        {

            DofusVersionInfo version = null;

            try

            {

                version = await DynamicVersionResolver.ResolveVersionAsync(

                    null, forceRefresh, delegate(string message) { Log(message); }).ConfigureAwait(false);

            }

            catch (Exception ex)

            {

                Log("[VersionResolver] probe failed: " + ex.Message);

            }

            UiDispatcher.Instance.Post("version-badge", delegate

            {

                if (_lblVersionBadge == null || IsDisposed) return;

                if (version != null)

                {

                    _lblVersionBadge.Text = string.Format("⚡ v{0} ({1})", version.AppVersion,

                        version.Source == "GooglePlayStore" ? "Live" : "Cached");

                    _lblVersionBadge.ForeColor = ColGreen;

                }

                else

                {

                    // Do not print a compiled-in version as if it were observed.
                    _lblVersionBadge.Text = "⚡ version unresolved";

                    _lblVersionBadge.ForeColor = ColRedText;

                }

            });

        }

        private string GetInstanceIdFromSlot(int slotIndex)

        {

            if (slotIndex <= 0) return "all";

            int rowIndex = slotIndex - 1;

            if (rowIndex >= 0 && rowIndex < _grid.Rows.Count)

            {

                InstanceModel inst = _grid.Rows[rowIndex].Tag as InstanceModel;

                if (inst != null && !string.IsNullOrEmpty(inst.Name)) return inst.Name;

            }

            return "dofus-" + slotIndex;

        }



        /// <summary>
        /// Panel shortcuts. Handled before any control sees the key, so F5 works
        /// whether the focus is in the grid, the goal box or a button.
        /// </summary>
        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (_aiPanel != null && _aiPanel.HandleShortcut(keyData)) return true;
            return base.ProcessCmdKey(ref msg, keyData);
        }

        // -- global shortcuts -------------------------------------------------
        //
        // ProcessCmdKey only fires when this window has focus, and the whole point of
        // a start/stop shortcut is to press it while playing — when the game window,
        // not this one, is focused. So the shortcuts were dead exactly when they were
        // needed, and the key handler looked fine in code review.
        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool UnregisterHotKey(IntPtr hWnd, int id);

        private static readonly int WM_HOTKEY = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_WM_HOTKEY") ?? "", out var _wmh) && _wmh > 0 ? _wmh : 0x0312;
        private readonly Dictionary<int, string> _hotkeys = new Dictionary<int, string>();

        /// <summary>Register the AI panel's shortcuts as system-wide hotkeys.</summary>
        public void RegisterGlobalShortcuts()
        {
            UnregisterGlobalShortcuts();
            if (_aiPanel == null) return;
            int id = 0xA1;
            foreach (KeyValuePair<string, int> kv in _aiPanel.ShortcutMap())
            {
                if (kv.Value == 0) continue;
                Keys key = (Keys)kv.Value;
                uint mods = 0;
                if ((key & Keys.Control) == Keys.Control) mods |= 0x2;
                if ((key & Keys.Shift) == Keys.Shift) mods |= 0x4;
                if ((key & Keys.Alt) == Keys.Alt) mods |= 0x1;
                uint vk = (uint)(key & Keys.KeyCode);
                if (RegisterHotKey(Handle, id, mods, vk))
                {
                    _hotkeys[id] = kv.Key;
                    id++;
                }
                else
                {
                    // Usually another application already owns it. Saying which one
                    // failed is the difference between "shortcuts are broken" and a
                    // two-second fix.
                    Log("[AI] shortcut " + kv.Key + " (" + key.ToString()
                        + ") could not be registered; another application may own it");
                }
            }
            if (_hotkeys.Count > 0)
                Log("[AI] " + _hotkeys.Count + " global shortcut(s) registered");
        }

        public void UnregisterGlobalShortcuts()
        {
            foreach (int id in _hotkeys.Keys)
            {
                try { UnregisterHotKey(Handle, id); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            }
            _hotkeys.Clear();
        }

        protected override void WndProc(ref Message m)
        {
            if (m.Msg == WM_HOTKEY && _aiPanel != null)
            {
                int id = m.WParam.ToInt32();
                string action;
                if (_hotkeys.TryGetValue(id, out action))
                {
                    _aiPanel.RunShortcut(action);
                    return;
                }
            }
            base.WndProc(ref m);
        }

        /// <summary>
        /// Build the page shell. The window used to be one long column -- header,
        /// toolbar, grid, a 184 px AI strip, status bar -- so the instance list,
        /// which is what you actually watch, kept losing rows to panels touched
        /// once a session. Each job gets a page now, and the main page is just the
        /// grid.
        /// </summary>
        private void BuildPages()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');

            _pageInstances = new Panel { Dock = DockStyle.Fill, BackColor = Color.FromArgb(16, 17, 22) };
            _pageInstances.Controls.Add(_grid);
            _pageInstances.Controls.Add(_toolbarPanel);

            _aiPanel = new AiPanel(baseDir, GetInstanceIdFromSlot, delegate { return _grid.Rows.Count; }, Log);
            // A loop without a client is not a slower loop, it is a loop aimed at
            // whatever the bridge's fallback picks. Auto with one window open must
            // start one loop, not one per configured slot.
            _aiPanel.ClientIsOpen = delegate(string instanceId)
            {
                if (_webViewBackend == null) return true;
                var state = _webViewBackend.GetState(instanceId);
                if (state == ClientInstanceState.Starting
                    || state == ClientInstanceState.Running) return true;
                var form = _webViewBackend.GetForm(instanceId);
                return form != null && !form.IsDisposed;
            };
            // An ON press that arrives before the client window exists is not a
            // mistake to refuse: the operator wants this slot driven and the window
            // is seconds away. The panel cannot wait on it itself (the starter must
            // run on the UI thread), so the host owns the wait.
            _aiPanel.StartWhenClientReady = ArmInstanceStart;
            // Shortcuts must work while the game has focus, so they are registered
            // with the OS rather than handled as ordinary keys.
            try { RegisterGlobalShortcuts(); } catch (Exception ex) { Log("[AI] shortcut registration failed: " + ex.Message); }

            // Let the panel ask every page to reload, so an edit to the agent script
            // takes effect without restarting the app.
            try
            {
                _aiPanel.OnReloadClients = delegate
                {
                    _webViewBackend.ExecuteScriptOnAllInstances(
                        "setTimeout(function(){try{window.location.reload();}catch(e){}},150)");
                    Log("[AI] reloading client pages to re-inject the agent script");
                };
            }
            catch (Exception ex) { Log("[AI] could not wire the reload button: " + ex.Message); }
            _pageSettings = new SettingsPage(baseDir, Log, delegate
            {
                // Changing the egress invalidates every relay that is already
                // running: they hold the old upstream in their command line.
                try { _engine.StopAllProxies(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            }, ApplyRuntimeSettings);
            _pageShortcuts = new ShortcutsPage(baseDir, _aiPanel.Settings, delegate { _aiPanel.SaveSettings(); });

            // One line at startup that says how traffic will leave: the first
            // question in every "nothing loads" report.
            try
            {
                NetworkSettings startupNet = NetworkSettings.For(baseDir);
                Log("[NET] egress: " + startupNet.Summary + "  |  relay " + startupNet.BasePort + "+slot  |  " +
                    (startupNet.FailClosed ? "fail closed" : "will fall back to direct"));
            }
            catch (Exception ex) { Log("[NET] Failed reading network settings: " + ex.Message); }
            _pageLogs = new LogsPage(baseDir);

            _pageHost = new Panel { Dock = DockStyle.Fill, BackColor = Color.FromArgb(20, 22, 28) };
            _pageHost.Controls.Add(_pageInstances);
            _pageHost.Controls.Add(_aiPanel);
            _pageHost.Controls.Add(_pageSettings);
            _pageHost.Controls.Add(_pageShortcuts);
            _pageHost.Controls.Add(_pageLogs);

            _navPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 46,
                BackColor = Color.FromArgb(18, 19, 25),
                Padding = new Padding(14, 6, 14, 6)
            };

            string[] names = new string[] { "Instances", "AI", "Settings", "Shortcuts", "Logs" };
            int x = 14;
            for (int i = 0; i < names.Length; i++)
            {
                int index = i;
                var b = new Button();
                b.Text = names[i];
                b.Location = new Point(x, 7);
                b.Size = new Size(112, 30);
                b.FlatStyle = FlatStyle.Flat;
                b.FlatAppearance.BorderSize = 0;
                b.BackColor = Color.FromArgb(26, 28, 36);
                b.ForeColor = Color.FromArgb(203, 213, 225);
                b.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
                b.Cursor = Cursors.Hand;
                b.Click += delegate { ShowPage(index); };
                _navPanel.Controls.Add(b);
                _navButtons.Add(b);
                x += 116;
            }

            // The AI state has to be visible from every page, not only from the AI
            // page: a loop running in the background with no indication is how you
            // end up with two loops and one character.
            _aiLive = new Label();
            _aiLive.Text = "AI idle";
            _aiLive.AutoSize = false;
            _aiLive.TextAlign = ContentAlignment.MiddleRight;
            // Dock.Right, not a computed X: at BuildPages time the nav panel has
            // not been laid out yet, so Width is 0 and the label lands off-screen.
            _aiLive.Width = 360;
            _aiLive.Dock = DockStyle.Right;
            _aiLive.ForeColor = Color.FromArgb(148, 163, 184);
            _aiLive.Font = new Font("Consolas", 8.5f);
            _navPanel.Controls.Add(_aiLive);

            _aiLiveTimer = new Majorsilence.Forms.Timer();
            _aiLiveTimer.Interval = 1000;
            _aiLiveTimer.Tick += delegate { RefreshAiLive(); };
            _aiLiveTimer.Start();

            // The pipeline gets its own pill because its failure is invisible from every other
            // signal the window has: the page loads, the game asks 127.0.0.1 for its assets, the
            // relay is not there, and the operator is left staring at a black window next to a
            // green "AI running". The number is not the point -- the point is that a stopped
            // watchdog has to show up as stopped.
            _netLive = new Label();
            _netLive.Text = "net ?";
            _netLive.AutoSize = false;
            _netLive.TextAlign = ContentAlignment.MiddleRight;
            _netLive.Width = 168;
            _netLive.Dock = DockStyle.Right;
            _netLive.ForeColor = Color.FromArgb(148, 163, 184);
            _netLive.Font = new Font("Consolas", 8.5f);
            _navPanel.Controls.Add(_netLive);

            _netLiveTimer = new Majorsilence.Forms.Timer();
            _netLiveTimer.Interval = 15000;
            _netLiveTimer.Tick += delegate { RefreshNetLive(); };
            _netLiveTimer.Start();
            RefreshNetLive();

            ShowPage(0);
        }

        /// <summary>
        /// Push the AI loop's real state into ONE page, for the in-game badge.
        ///
        /// It used to read the panel's single "a loop is running" flag, so with four
        /// clients every window showed the same badge and pressing it in one window
        /// stopped every loop. State is now per instance: a client is "on" only while
        /// the loop that drives THAT instance is alive, and its line comes from that
        /// instance's own step log.
        /// </summary>
        private void PushAiState(string instanceId)
        {
            try
            {
                bool running = _aiPanel != null && _aiPanel.IsRunningFor(instanceId);
                // "Asked for, not up yet" is a third answer, and the badge has to be
                // able to say it. The row shows AI WAIT from the same pair of facts
                // (switch on + a start in flight); a badge that only knew on/off
                // showed "AI: start" for that whole window, so pressing the row's
                // toggle at launch left the two disagreeing until the loop existed.
                bool waiting = !running && _aiPanel != null
                    && _aiPanel.AiEnabledFor(instanceId)
                    && _aiPanel.AiStartPendingFor(instanceId);
                string status = _aiPanel != null ? _aiPanel.LiveStatusFor(instanceId) : "";
                string js = "window.__aiState && window.__aiState("
                    + (running ? "true" : "false") + ", " + JsQuote(status)
                    + ", " + (waiting ? "true" : "false") + ")";
                if (!string.IsNullOrEmpty(instanceId)) _webViewBackend.ExecuteScriptOnInstance(instanceId, js);
            }
            catch (Exception ex)
            {
                Log("[AI] could not push state to the badge: " + ex.Message);
            }
        }

        /// <summary>Re-tell every open window its OWN state.
        ///
        /// This used to push the panel's single "a loop is running" flag to all of them,
        /// and a per-window badge can only misread that: `RunningNow` is the panel's flag,
        /// not a loop's liveness, so a daemon that died while the flag was still set told
        /// every window "AI: running" while the row for that client said AI OFF --
        /// measured 2026-11-12, and the operator's report was exactly that disagreement.
        /// The row and the badge now read one answer: that instance's own loop.
        /// </summary>
        private void PushAiStateAll()
        {
            try
            {
                List<string> ids = new List<string>(_webViewBackend.GetActiveInstanceIds());
                foreach (string id in ids)
                    if (!string.IsNullOrEmpty(id)) PushAiState(id);
            }
            catch (Exception ex) { Trace.WriteLine("[MainForm] PushAiState error: " + ex.Message); }
        }

        private static string JsQuote(string s)
        {
            if (s == null) return "null";
            var sb = new System.Text.StringBuilder("\"");
            foreach (char c in s)
            {
                switch (c)
                {
                    case '\\': sb.Append("\\\\"); break;
                    case '"': sb.Append("\\\""); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default: sb.Append(c); break;
                }
            }
            sb.Append("\"");
            return sb.ToString();
        }

        /// <summary>One tick: read the loop's own state and paint it.</summary>
        private void RefreshAiLive()
        {
            try
            {
                if (_aiPanel == null || _aiLive == null || _aiLive.IsDisposed) return;

                // The row's AI pill reads the same answer as the badge, but the grid
                // only repaints when something calls RefreshGrid -- and a loop that
                // starts after the click, or dies on its own, leaves the cell reading
                // "AI OFF" until an unrelated event repaints it. Measured 2026-11-12:
                // the row said AI OFF for a whole run while the window badge said
                // "AI: running", so the cell the operator clicked to turn the AI ON
                // was in fact stopping a loop they believed was off. Repaint the one
                // column whenever this tick learns a different answer.
                bool aiStateChanged = false;

                // Per instance, not per farm: each open window is told whether ITS
                // loop is running, and only when that answer changed.
                List<string> active = null;
                try { active = new List<string>(_webViewBackend.GetActiveInstanceIds()); } catch { active = null; }
                if (active != null)
                {
                    foreach (string id in active)
                    {
                        if (string.IsNullOrEmpty(id)) continue;
                        bool mine = _aiPanel.IsRunningFor(id);
                        bool waitingMine = !mine && _aiPanel.AiEnabledFor(id) && _aiPanel.AiStartPendingFor(id);
                        bool previous;
                        bool known = _aiPushedByInstance.TryGetValue(id, out previous);
                        bool previousWaiting;
                        bool waitingKnown = _aiPushedWaiting.TryGetValue(id, out previousWaiting);
                        if (!known || previous != mine || !waitingKnown || previousWaiting != waitingMine)
                        {
                            _aiPushedByInstance[id] = mine;
                            _aiPushedWaiting[id] = waitingMine;
                            PushAiState(id);
                            aiStateChanged = true;
                        }
                    }
                }
                // A client that just closed keeps a stale entry; forget any id that is
                // no longer active so a relaunch re-pushes from scratch.
                if (_aiPushedByInstance.Count > 0 && active != null && active.Count == 0)
                {
                    _aiPushedByInstance.Clear();
                    _aiPushedWaiting.Clear();
                }

                bool running = _aiPanel.RunningNow;
                bool anyNamed = _aiPanel.RunningInstances().Count > 0;
                if (running != _aiPushedRunning && !anyNamed) { _aiPushedRunning = running; PushAiStateAll(); }
                else if (running) _aiPushedRunning = running;

                if (aiStateChanged) RepaintAiColumn();

                string text = anyNamed ? AggregateAiStatus() : _aiPanel.LiveStatusText();
                if (_aiLive.Text != text) _aiLive.Text = text;
                Color want = running ? Color.FromArgb(74, 222, 128) : Color.FromArgb(148, 163, 184);
                if (_aiLive.ForeColor != want) _aiLive.ForeColor = want;

                // The nav button carries the same signal, so the eye finds it even
                // when the pill is cropped on a narrow window.
                if (_navButtons.Count > 1 && _navIndex != 1)
                {
                    _navButtons[1].ForeColor = running ? Color.FromArgb(74, 222, 128)
                                                       : Color.FromArgb(203, 213, 225);
                }
            }
            catch (Exception ex) { Trace.WriteLine("[MainForm] RefreshAiLive error: " + ex.Message); }
        }

        /// <summary>Repaint the AI column alone.
        ///
        /// The pill is painted from the live loop (`IsRunningFor`), not from the stored
        /// intent, so it has to be repainted when that answer changes -- the grid only
        /// repaints on RefreshGrid, which is driven by client-state events and clicks.
        /// A loop that starts a beat after the click, or ends while nobody is clicking,
        /// therefore left the cell showing the opposite of the truth. One column, and
        /// only when the tick actually saw a different answer.
        /// </summary>
        private void RepaintAiColumn()
        {
            try
            {
                if (_grid == null || _grid.IsDisposed) return;
                DataGridViewColumn col = _grid.Columns["Ai"];
                if (col != null) _grid.InvalidateColumn(col.Index);
            }
            catch (Exception ex) { Trace.WriteLine("[MainForm] RepaintAiColumn error: " + ex.Message); }
        }

        /// <summary>
        /// Ask the pipeline who it thinks it is, off the UI thread, on a timer.
        ///
        /// The daemon's route comes first, because the daemon is the process that runs `ensure` and
        /// can say whether the answer came from this run. When it is not up, the file the watchdog
        /// last wrote is still the truth about the last check -- and its age is the message, which
        /// is why NetPill turns an old green amber instead of keeping it painted green. Nothing
        /// here decides anything about the network; it only refuses to be the one component the
        /// operator was never told about.
        /// </summary>
        private void RefreshNetLive()
        {
            if (_netLive == null || _netLive.IsDisposed) return;
            if (Interlocked.CompareExchange(ref _netBusy, 1, 0) != 0) return;
            string baseDir = _engine != null && !string.IsNullOrEmpty(_engine.AppBaseDir)
                ? _engine.AppBaseDir : AppDomain.CurrentDomain.BaseDirectory;
            ThreadPool.QueueUserWorkItem(delegate
            {
                string json = null;
                try { json = NetDaemonGet("/net/status", 900); } catch { json = null; }
                if (string.IsNullOrEmpty(json))
                {
                    try
                    {
                        string path = Path.Combine(Path.Combine(baseDir, "dofus-network"),
                                                   @"data\net_status.json");
                        if (File.Exists(path)) json = File.ReadAllText(path);
                    }
                    catch { json = null; }
                }
                long now = (long)(DateTime.UtcNow -
                                  new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc)).TotalSeconds;
                string text;
                int level = DofusFarm.Net.NetPill.From(json, now, out text);
                Color colour = level == DofusFarm.Net.NetPill.Good ? Color.FromArgb(74, 222, 128)
                             : level == DofusFarm.Net.NetPill.Bad ? Color.FromArgb(248, 113, 113)
                             : level == DofusFarm.Net.NetPill.Stale ? Color.FromArgb(251, 191, 36)
                             : Color.FromArgb(148, 163, 184);
                try
                {
                    UiDispatcher.Instance.Post("net-live-pill", delegate
                    {
                        if (_netLive != null && !_netLive.IsDisposed)
                        {
                            if (_netLive.Text != text) _netLive.Text = text;
                            if (_netLive.ForeColor != colour) _netLive.ForeColor = colour;
                        }
                    });
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                Interlocked.Exchange(ref _netBusy, 0);
            });
        }

        /// <summary>GET on the brain daemon's control plane; null when nothing answers.</summary>
        private static string NetDaemonGet(string path, int timeoutMs)
        {
            System.Net.HttpWebRequest req = (System.Net.HttpWebRequest)System.Net.WebRequest.Create(
                "http://127.0.0.1:" + NetDaemonPort.ToString() + path);
            req.Method = "GET";
            req.Timeout = timeoutMs;
            req.ReadWriteTimeout = timeoutMs;
            req.Proxy = null;          // loopback must never leave through a system proxy
            req.KeepAlive = false;
            using (System.Net.WebResponse resp = req.GetResponse())
            using (Stream stream = resp.GetResponseStream())
            using (StreamReader reader = new StreamReader(stream, Encoding.UTF8))
                return reader.ReadToEnd();
        }

        /// <summary>
        /// The shell pill with several loops: name the instances that are actually
        /// playing rather than print one client's step count as if it were the farm's.
        /// </summary>
        private string AggregateAiStatus()
        {
            List<string> ids = _aiPanel.RunningInstances();
            var parts = new List<string>();
            foreach (string id in ids)
            {
                string status = _aiPanel.LiveStatusFor(id);
                int dash = status.IndexOf(" - ");
                parts.Add(id + ": " + (dash > 0 ? status.Substring(dash + 3) : status));
            }
            return ids.Count + " running: " + string.Join(" | ", parts.ToArray());
        }

        private void ShowPage(int index)
        {
            if (_pageHost == null || index < 0 || index >= _pageHost.Controls.Count) return;
            _navIndex = index;
            for (int i = 0; i < _pageHost.Controls.Count; i++)
                _pageHost.Controls[i].Visible = (i == index);
            for (int i = 0; i < _navButtons.Count; i++)
            {
                bool active = (i == index);
                _navButtons[i].BackColor = active ? Color.FromArgb(37, 99, 235) : Color.FromArgb(26, 28, 36);
                _navButtons[i].ForeColor = active ? Color.White : Color.FromArgb(203, 213, 225);
            }
            // Pages that show live state refresh when opened, not on a hidden timer.
            if (index == 1 && _aiPanel != null) _aiPanel.RefreshTargets();
            if (index == 2 && _pageSettings != null) _pageSettings.ReloadState();
            if (index == 4 && _pageLogs != null) _pageLogs.Reload();
        }

        private Button CreateFocusButton(string text, int x, int slotIdx)

        {

            Button b = CreateButton(text, Color.FromArgb(34, 38, 50), Color.FromArgb(51, 65, 85), ColBlueText, 38, 24, false, x, 6, delegate { FocusSlotByIndex(slotIdx); });

            b.Anchor = AnchorStyles.Top | AnchorStyles.Right;

            return b;

        }



        private void FocusSlotByIndex(int rowIndex)

        {

            InstanceModel inst = (rowIndex >= 0 && rowIndex < _grid.Rows.Count) ? _grid.Rows[rowIndex].Tag as InstanceModel : null;

            if (inst == null) return;

#if WINDOWS
            if (_activeBackend is WebView2Backend || (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running))
#else
            if (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running)
#endif

            {

                _webViewBackend.Focus(inst.Name);

            }

            else

            {

                _engine.FocusInstance(inst.Port);

            }

        }



        private void OnGridCellMouseEnter(object sender, DataGridViewCellEventArgs e)

        {

            if (e.RowIndex < 0 || e.ColumnIndex < 0) { _grid.Cursor = Cursors.Default; return; }

            string colName = _grid.Columns[e.ColumnIndex].Name;

            if (colName == "Action" || colName == "Ai" || colName == "Edit" || colName == "Clone" || colName == "Reset" || colName == "Delete")

            {

                _grid.Cursor = Cursors.Hand;

                return;

            }

            if (colName == "Status")

            {

                var inst = _grid.Rows[e.RowIndex].Tag as InstanceModel;

                _grid.Cursor = (inst != null && inst.IsRunning) ? Cursors.Hand : Cursors.Default;

                return;

            }

            _grid.Cursor = Cursors.Default;

        }



        private Button CreateButton(string text, Color baseColor, Color hoverColor, Color foreColor, int width, int height, bool bold, int x = 0, int y = 0, EventHandler onClick = null)

        {

            var btn = new Button

            {

                Text = text, BackColor = baseColor, ForeColor = foreColor, FlatStyle = FlatStyle.Flat,

                Width = width, Height = height, Location = new Point(x, y),

                Font = bold ? FontBtnBold : FontBtnReg, Cursor = Cursors.Hand

            };

            btn.FlatAppearance.BorderSize = 0;

            btn.MouseEnter += delegate { if (btn.Enabled) btn.BackColor = hoverColor; };

            btn.MouseLeave += delegate { if (btn.Enabled) btn.BackColor = baseColor; };

            if (onClick != null) btn.Click += onClick;

            return btn;

        }



        private void OnGridCellPainting(object sender, DataGridViewCellPaintingEventArgs e)

        {

            if (e.RowIndex < 0 || e.ColumnIndex < 0) return;



            string colName = _grid.Columns[e.ColumnIndex].Name;

            if (colName != "Status" && colName != "Action" && colName != "Ai" && colName != "Edit" && colName != "Clone" && colName != "Reset" && colName != "Delete") return;



            e.PaintBackground(e.ClipBounds, true);

            Graphics g = e.Graphics;

            g.SmoothingMode = SmoothingMode.AntiAlias;



            var inst = _grid.Rows[e.RowIndex].Tag as InstanceModel;

            bool isRunning = inst != null && inst.IsRunning;



            if (colName == "Status")

            {

                var pillRect = new Rectangle(e.CellBounds.X + 8, e.CellBounds.Y + 9, e.CellBounds.Width - 16, e.CellBounds.Height - 18);

                g.FillRectangle(isRunning ? BrushPillRunBg : BrushPillStopBg, pillRect);

                TextRenderer.DrawText(g, isRunning ? "● Running" : "● Stopped", _cellBadgeFont, pillRect,

                    isRunning ? ColGreen : ColMuted, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);

                e.Handled = true;

                return;

            }



            var btnRect = new Rectangle(e.CellBounds.X + 6, e.CellBounds.Y + 8, e.CellBounds.Width - 12, e.CellBounds.Height - 16);

            SolidBrush bg = BrushBtnDefaultBg;

            Pen pen = PenBtnDefault;

            Color fg = Color.White;

            string btnText;



            switch (colName)

            {

                case "Action":

                    bg = isRunning ? BrushBtnStopBg : BrushBtnLaunchBg;

                    pen = isRunning ? PenBtnStop : PenBtnLaunch;

                    btnText = isRunning ? "Stop" : "Launch";

                    break;

                case "Ai":

                    // The pill is the LIVE state, not the stored intent: a loop that
                    // ended on its own (goals exhausted, a stop file, a stall) must not
                    // keep showing ON while nothing drives the client.
                    bool aiOn = _aiPanel != null && inst != null
                                && _aiPanel.IsRunningFor(inst.Name);
                    // A third state, because two would lie: a launch has asked for this
                    // slot's loop and is waiting for the client window to register, so
                    // nothing is running yet but a start is in flight. The cell says so,
                    // and one click cancels it -- otherwise "off at startup" is a press
                    // that re-arms the switch and the loop comes up anyway.
                    bool aiPending = !aiOn && _aiPanel != null && inst != null
                                     && _aiPanel.AiEnabledFor(inst.Name)
                                     && _aiPanel.AiStartPendingFor(inst.Name);
                    if (aiPending)
                    {
                        bg = BrushBtnDefaultBg;
                        pen = PenBtnDefault;
                        fg = ColAmberText;
                        btnText = "AI WAIT";
                        break;
                    }
                    bg = aiOn ? BrushPillRunBg : BrushBtnDefaultBg;
                    pen = aiOn ? PenBtnLaunch : PenBtnDefault;
                    fg = aiOn ? ColGreen : ColMuted;
                    btnText = aiOn ? "AI ON" : "AI OFF";
                    break;

                case "Edit":

                    bg = BrushBtnEditCloneBg; pen = PenBtnEditClone; fg = ColBlueText; btnText = "Edit";

                    break;

                case "Clone":

                    bg = BrushBtnEditCloneBg; pen = PenBtnEditClone; fg = ColAmberText; btnText = "Clone";

                    break;

                case "Reset":

                    bg = BrushBtnResetBg; pen = PenBtnReset; fg = ColAmberText; btnText = "Reset";

                    break;

                case "Delete":

                    bg = BrushBtnDeleteBg; pen = PenBtnDelete; fg = ColRedText; btnText = "Delete";

                    break;

                default:

                    btnText = (e.Value ?? "").ToString();

                    break;

            }



            g.FillRectangle(bg, btnRect);

            g.DrawRectangle(pen, btnRect);

            TextRenderer.DrawText(g, btnText, _cellBadgeFont, btnRect, fg, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);

            e.Handled = true;

        }



        private void InitializeEngine()

        {

            _engine = new FarmEngine();

            _engine.OnLog += Log;



            try

            {

                _suppressGpuEvent = true;

                string gpu = _engine.GetConfiguredGpuMode();

                _cmbGpu.SelectedIndex = gpu == "angle_indirect" ? 1 : (gpu == "swiftshader_indirect" ? 2 : 0);

            }

            catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

            finally { _suppressGpuEvent = false; }



            _watchdog = new FarmWatchdog(_engine);

            _watchdog.OnLog += Log;

            _watchdog.Start();

            _watchdog.Enabled = RuntimeSettings.Current.Watchdog;



            _governor = new PriorityGovernor();

            _governor.Engine = _engine;

            _governor.OnLog += Log;

            _governor.EngineOwnsAffinity = true;

            _governor.Start();

            _governor.Enabled = RuntimeSettings.Current.Governor;



            // Initialize backends

            try

            {

                _emulatorBackend = new EmulatorBackend(_engine);

                _emulatorBackend.OnLog += Log;

                _emulatorBackend.OnStateChanged += delegate { SafeBeginInvoke(delegate { RefreshGrid(true); }); };



#if WINDOWS
                _webViewBackend = new WebView2Backend();
#else
                _webViewBackend = new LinuxWebViewBackend(repoRoot);
#endif

                _webViewBackend.OnLog += Log;

                _webViewBackend.OnStateChanged += delegate { SafeBeginInvoke(delegate { RefreshGrid(true); }); };

                // The in-game HUD's Auto button asks the host to start the loop:
                // the page has no business spawning python, and this keeps the
                // shortcut, the AI page and the badge on exactly one code path.
                _webViewBackend.OnAiRequest += delegate(string instId, string action)
                {
                    SafeBeginInvoke(delegate
                    {
                        // A badge press and a page's startup "what is my state?"
                        // question arrive on the same channel; the old wording made
                        // every reload look like a human pressing the pill.
                        Log("[AI] page request: " + action + " (" + instId + ")");
                        if (string.Equals(action, "start_auto", StringComparison.OrdinalIgnoreCase))
                        {
                            ShowPage(1);
                            _aiPanel.StartAuto(true);
                        }
                        else if (string.Equals(action, "start_one", StringComparison.OrdinalIgnoreCase))
                        {
                            // The badge in a client window means THIS client. Using
                            // the panel's shared selection for it made one window's
                            // button start loops for other instances.
                            ShowPage(1);
                            _aiPanel.StartInstance(instId, true);
                        }
                        else if (string.Equals(action, "stop_one", StringComparison.OrdinalIgnoreCase))
                        {
                            _aiPanel.StopInstance(instId, "in-game badge");
                        }
                        else if (string.Equals(action, "stop_all", StringComparison.OrdinalIgnoreCase))
                        {
                            _aiPanel.StopAuto("in-game badge");
                        }
                        // Tell the page what actually happened. The badge used to
                        // paint itself from its own guess, which is how a button
                        // labelled "AI" could sit there claiming a state the loop was
                        // not in.
                        PushAiState(instId);
                    });
                };

                _webViewBackend.Initialize();



                // One owner for egress: it probes every candidate, keeps the best,
                // and rebuilds the running relays (same ports) when it has to switch.
                ProxySupervisor.Instance.Bind(_engine, Log);
                ProxySupervisor.Instance.OnActiveChanged += delegate(ProxyCandidate pick)
                {
                    SafeBeginInvoke(delegate
                    {
                        // Never rebuild a relay while a client is connected through it.
                        //
                        // RebuildAllRelays stops the proxy and starts a new one on the same
                        // port, which drops every live socket — including the game
                        // connection — and the reconnect leaves from a different exit IP.
                        // A session whose IP changes is what the server treats as a hijacked
                        // account, and it closes the session. From outside that is
                        // indistinguishable from "running the AI got me kicked".
                        //
                        // Deferring costs nothing: the supervisor has already recorded the
                        // new pick, and the next launch resolves its egress from the
                        // supervisor, so the switch happens on a fresh connection instead of
                        // under a live one.
                        int live = 0;
                        try
                        {
                            if (_webViewBackend != null)
                                live = _webViewBackend.GetActiveInstanceIds().Count;
                        }
                        catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                        if (live > 0)
                        {
                            Log("[PROXY] egress would move to " + pick.Label + " but " + live
                                + " client(s) are connected; keeping the current egress until"
                                + " the next launch");
                            return;
                        }

                        // Do not rebuild. A rebuild stops the relay and starts a new one on the
                        // same port, which drops every request in flight — including a page that
                        // is still loading. That is what "dofus.local server is busy" followed by
                        // a loading screen that never finishes actually was: the egress moved
                        // while the client was fetching the bundle, and the client's own retry
                        // landed on a relay that had just been torn down.
                        //
                        // `live` cannot see that case: an instance is not "running" until it has
                        // loaded, which is exactly the window being destroyed. The pick is
                        // recorded, and the next relay start uses it — a new client always begins
                        // on the newest egress, and nothing in flight is ever cut.
                        Log("[PROXY] egress for the next launch is now " + pick.Label
                            + "; relays already up keep their upstream so nothing in flight is dropped");
                    });
                };
                ProxySupervisor.Instance.Start();

                _agentBridge = new AgentDirectiveBridge(_webViewBackend, GetInstanceIdFromSlot, Log);

                _agentBridge.Start();



                _activeBackend = (IClientBackend)_webViewBackend;

                if (_governor != null) _governor.Backend = _activeBackend;

            }

            catch (Exception ex)

            {

                Log("[BACKEND INIT ERROR] " + ex.Message);

            }



            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    _specs = HardwareSpecs.Detect();

                    SafeInvoke(delegate

                    {

                        if (_specs != null)

                        {

                            _specsLabel.Text = string.Format("PC: {0}  •  {1}  •  {2} GB RAM ({3} GB Free)  •  {4} Threads",

                                _specs.CpuName, _specs.GpuName, _specs.HostRamGB, _specs.FreeRamGB, _specs.LogicalThreads);

                            ApplyHardwareDefaults(_specs);

                        }

                        RefreshGrid(true);

                    });

                }

                catch (Exception ex) { Trace.WriteLine("[MainForm] HardwareSpecs.Detect error: " + ex.Message); }

            });

        }



        /// <summary>
        /// Start one configured client from the command line. Same path as the grid's
        /// Launch cell, so proxy wiring, layout and the AI autostart behave identically;
        /// the only difference is that nobody has to click an owner-drawn cell.
        /// </summary>
        /// <summary>
        /// The Reset button without its dialog, for a caller that already asked the
        /// operator. The profile is wiped and the slot relaunched only when the wipe
        /// is provably complete; a partial wipe must never start a "fresh" guest on
        /// top of old state.
        /// </summary>
        public void ResetInstanceFromCommandLine(string name)
        {
            try
            {
                InstanceModel inst = _engine.GetInstances().FirstOrDefault(
                    x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase));
                if (inst == null)
                {
                    Log("[CLI] no instance named " + name + "; nothing to reset");
                    return;
                }
                if (!TryBeginOp(inst.Name)) return;
                string slot = inst.Name;
                Log("[CLI] reset " + slot + ": wiping the profile for a fresh guest");
                ThreadPool.QueueUserWorkItem(delegate
                {
                    try
                    {
                        if (_aiPanel != null) _aiPanel.StopInstance(inst.Name, "instance reset");
                        bool relaunch = ResetInstanceProfile(inst);
                        Thread.Sleep(400);
                        if (relaunch && !_isClosing)
                        {
                            StartWebView2Instance(inst, GetSelectedRam(), GetSelectedCores());
                            Log(string.Format("[RESET] {0}: relaunched on an empty profile - a new guest will register at the login screen", slot));
                        }
                        else if (!relaunch)
                        {
                            Log(string.Format("[RESET] {0}: the profile could not be provably removed; not relaunching", slot));
                        }
                        RefreshGrid(true);
                    }
                    catch (Exception ex) { Log(string.Format("[RESET] {0}: {1}", slot, ex.Message)); }
                    finally { EndOp(slot); }
                });
            }
            catch (Exception ex)
            {
                Log("[CLI] reset of " + name + " failed: " + ex.Message);
            }
        }

        public void LaunchInstanceFromCommandLine(string name)
        {
            try
            {
                InstanceModel inst = _engine.GetInstances().FirstOrDefault(
                    x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase));
                if (inst == null)
                {
                    Log("[CLI] no instance named " + name + "; nothing to launch");
                    return;
                }
                if (inst.IsRunning)
                {
                    Log("[CLI] " + name + " is already running; nothing to do");
                    return;
                }
                Log("[CLI] launching " + name);
                StartWebView2Instance(inst, GetSelectedRam(), GetSelectedCores());
            }
            catch (Exception ex)
            {
                Log("[CLI] launch of " + name + " failed: " + ex.Message);
            }
        }

        private void StartWebView2Instance(InstanceModel inst, int ram, int cores,
            int layoutCount = 0, int layoutIndex = -1)
        {
            var opts = new ClientLaunchOptions
            {
                InstanceId = inst.Name,
                DisplayName = inst.CustomName ?? inst.DisplayName,
                SlotPort = inst.Port,
                RamMb = inst.RamMb > 0 ? inst.RamMb : ram,
                Cores = inst.Cores > 0 ? inst.Cores : cores,
                Proxy = inst.Proxy,
                LayoutSlotCount = layoutCount,
                LayoutSlotIndex = layoutIndex
            };
            if (WireWebView2LocalProxy(opts, inst)) _webViewBackend.Start(opts);
            AutoStartAi(inst.Name);
        }

        /// <summary>
        /// Always-on AI: a launched client is driven without pressing Start, and the
        /// number of clients is whatever the farm has. A manual Stop still wins until
        /// the next launch, and the loop waits for the world itself, so starting it at
        /// launch is safe even when the character is still at the login screen.
        /// </summary>
        private void AutoStartAi(string instanceName)
        {
            try
            {
                if (!RuntimeSettings.Current.AutoAi || _aiPanel == null) return;
                if (string.IsNullOrEmpty(instanceName)) return;
                bool armed = false;
                foreach (string id in _aiPanel.AiStartSet(instanceName))
                {
                    armed = true;
                    ArmInstanceStart(id);
                }
                if (!armed) Log("[AI] no open instance to drive; launch an instance first");
            }
            catch (Exception ex) { Log("[AI] auto-start failed: " + ex.Message); }
        }

        /// <summary>Wait for this instance's client window, then start its loop.
        ///
        /// The client window registers a beat after LaunchInstance returns. Starting
        /// the loop before that is refused as "no client window", and the launch then
        /// looks like the AI never started at all: every --launch ended at the login
        /// screen with no loop. The wait is bounded and runs on a worker so the UI
        /// thread is free.
        ///
        /// Two callers, and both need it: the auto-start at launch, and the row's own
        /// toggle. An ON press during startup used to be a flat refusal, so the switch
        /// went on, no loop was ever armed, and the cell kept reading AI OFF --
        /// measured 2026-11-12, "we cant make it of or on on the startup from it".
        /// </summary>
        private void ArmInstanceStart(string instanceName)
        {
            if (_aiPanel == null || string.IsNullOrEmpty(instanceName)) return;
            if (_aiPanel.IsRunningFor(instanceName)) return;
            // Say that a start is in flight, so the row's cell can cancel it. The
            // switch is also re-read on every tick: the wait can last 20 s, and an
            // operator who turns the AI off while the client is still booting means
            // it. Reading it once, before the wait, made that press a no-op and the
            // loop came up anyway -- measured 2026-11-12.
            _aiPanel.NoteAiStartPending(instanceName, true);
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    for (int i = 0; i < 20; i++)
                    {
                        if (_isClosing) return;
                        if (_aiPanel == null || _aiPanel.IsRunningFor(instanceName)) return;
                        if (!_aiPanel.AiEnabledFor(instanceName))
                        {
                            Log("[AI] " + instanceName + ": switched off while its client was starting; no loop started");
                            return;
                        }
                        if (_aiPanel.HasClientWindow(instanceName))
                        {
                            SafeInvoke(delegate
                            {
                                try { _aiPanel.StartInstance(instanceName, true); }
                                catch (Exception ex) { Log("[AI] start failed: " + ex.Message); }
                            });
                            return;
                        }
                        Thread.Sleep(1000);
                    }
                    Log("[AI] " + instanceName + ": client window never registered; AI not started");
                }
                finally
                {
                    if (_aiPanel != null) _aiPanel.NoteAiStartPending(instanceName, false);
                }
            });
        }

        private void LaunchSelectedInWebView2()

        {

            if (_grid.SelectedRows.Count == 0) return;

            var inst = _grid.SelectedRows[0].Tag as InstanceModel;

            if (inst == null) return;

            if (_webViewBackend.GetState(inst.Name) == ClientInstanceState.Running)

            {

                _webViewBackend.Stop(inst.Name);

            }

            else

            {

                StartWebView2Instance(inst, GetSelectedRam(), GetSelectedCores());

            }

            RefreshGrid(true);

        }



        private void OnSyncTimerTick(object sender, EventArgs e)

        {

            FlushLog();

            if (!_isClosing && !_isFarmLaunching) RefreshGrid(false);

        }

        // Settings → Runtime. The timer is owned by the UI thread, so the
        // settings page can retune it directly; the watchdog stays alive but
        // ignores its ticks while disabled.
        private void ApplyRuntimeSettings()

        {

            RuntimeSettings settings = RuntimeSettings.Current;

            if (_syncTimer != null)

            {

                _syncTimer.Stop();

                if (settings.RefreshMs > 0)

                {

                    _syncTimer.Interval = settings.RefreshMs;

                    _syncTimer.Start();

                }

            }

            if (_watchdog != null) _watchdog.Enabled = settings.Watchdog;

            if (_governor != null) _governor.Enabled = settings.Governor;

            RefreshGrid(true);

        }



        private void OpenLogLocked(bool resetBytes)

        {

            _logWriter = new StreamWriter(new FileStream(LogFilePath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = false };

            if (resetBytes)

            {

                _logBytes = 0;

                return;

            }

            try { _logBytes = new FileInfo(LogFilePath).Length; } catch { _logBytes = 0; }

        }

        // The app log is append-only and was never rotated: a long-running farm
        // eventually fills the disk. Rotate at 64 MB like the other logs, with
        // a unique name so two rotations cannot silently overwrite each other.
        private void RotateLogLocked()

        {

            try { if (_logWriter != null) { _logWriter.Flush(); _logWriter.Dispose(); } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

            _logWriter = null;

            try

            {

                string stamp = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss");

                string dir = Path.GetDirectoryName(LogFilePath);

                string stem = Path.GetFileNameWithoutExtension(LogFilePath);

                string rotated = Path.Combine(dir, stem + "." + stamp + ".log");

                int suffix = 0;

                while (File.Exists(rotated))

                {

                    suffix++;

                    rotated = Path.Combine(dir, stem + "." + stamp + "-" + suffix + ".log");

                }

                File.Move(LogFilePath, rotated);

            }

            catch (Exception ex) { Trace.WriteLine("[MainForm] RotateLogFile error: " + ex.Message); }

        }

        private void Log(string msg)

        {

            if (string.IsNullOrEmpty(msg)) return;

            // The dispatcher delivers a whole frame's lines as one newline-joined
            // batch. Split it so the file writer keeps one record per line and the
            // status label shows the newest message, not a wall of text.

            if (msg.IndexOf('\n') >= 0)

            {

                foreach (string part in msg.Split(new char[] { '\n' }, StringSplitOptions.RemoveEmptyEntries))

                    Log(part);

                return;

            }

            // Disk work lives on the log writer thread. Callers are mostly the

            // UI thread (every bridged JS message, every grid action), and a lock

            // plus a stream write there landed inside the message pump.



            EnqueueLogLine(msg);



            if (IsDisposed || _isClosing || !IsHandleCreated) return;

            if (!msg.Contains("[GOVERNOR]") && !msg.Contains("[SECURITY]"))

            {

                // Coalesce status-label updates: during log floods only the newest message is

                // rendered, and at most one UI callback is queued at any time.

                _pendingStatusText = msg;

                if (Interlocked.CompareExchange(ref _statusTextPending, 1, 0) == 0)

                {

                    SafeBeginInvoke(delegate

                    {

                        try

                        {

                            if (_lblStatusText != null && !IsDisposed)

                                _lblStatusText.Text = RxLogPrefix.Replace(_pendingStatusText ?? "", "");

                        }

                        finally { Interlocked.Exchange(ref _statusTextPending, 0); }

                    });

                }

            }

        }



        private void FlushLog()



        {



            SignalLogWorker();



        }



        private void EnqueueLogLine(string msg)



        {



            if (_logWorkerStop) return;



            _logQueue.Enqueue(msg);



            SignalLogWorker();



        }



        private void SignalLogWorker()



        {



            try { _logSignal.Set(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



        }



        private void StartLogWriter()



        {



            if (_logWorker != null) return;



            _logWorkerStop = false;



            var thread = new Thread(LogWriterLoop);



            thread.IsBackground = true;



            thread.Name = "DofusFarm log writer";



            _logWorker = thread;



            thread.Start();



        }



        /// <summary>Drain, flush, stop. Idempotent; call once the window is closed.</summary>



        private void StopLogWriter()



        {



            Thread thread = _logWorker;



            if (thread == null) return;



            _logWorkerStop = true;



            SignalLogWorker();



            try { thread.Join(2000); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



            lock (_logFileLock)



            {



                try { if (_logWriter != null) { _logWriter.Flush(); _logWriter.Dispose(); _logWriter = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



            }



            _logWorker = null;



        }



        private void LogWriterLoop()



        {



            while (true)



            {



                try { _logSignal.WaitOne(1000); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



                DrainLogQueue();



                if (_logWorkerStop && _logQueue.IsEmpty) return;



            }



        }



        private void DrainLogQueue()



        {



            string line;



            bool wrote = false;



            while (_logQueue.TryDequeue(out line))



            {



                try



                {



                    lock (_logFileLock)



                    {



                        if (_logWriter == null) OpenLogLocked(false);



                        if (_logBytes >= LogMaxBytes)



                        {



                            RotateLogLocked();



                            OpenLogLocked(true);



                        }



                        _logWriter.WriteLine(line);



                        _logBytes += Encoding.UTF8.GetByteCount(line) + Environment.NewLine.Length;



                        wrote = true;



                        _logWritesSinceFlush++;



                        if (_logWritesSinceFlush >= 200)



                        {



                            _logWriter.Flush();



                            _logWritesSinceFlush = 0;



                        }



                    }



                }



                catch



                {



                    try { if (_logWriter != null) { _logWriter.Dispose(); _logWriter = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



                }



            }



            // Flush when the burst is over, not once per line.



            if (wrote && _logQueue.IsEmpty)



            {



                lock (_logFileLock)



                {



                    try { if (_logWriter != null) { _logWriter.Flush(); _logWritesSinceFlush = 0; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



                }



            }



        }



        private int GetSelectedRam() { return 0; } // 0 = dynamic shared memory

        private int GetSelectedCores() { return 0; } // 0 = dynamic shared all cores



        // Derives per-instance defaults from whatever machine the farm happens to run on, so the

        // same build behaves sensibly on a 4-thread laptop and on a 32-thread farm server.

        //  * RAM: never below 1024 MB (Android 29 + WebView + the game need it); the old 512 MB

        //    floor made the guest swap constantly, which is what made everything feel frozen.

        //  * CPU: each instance needs at least 2 logical CPUs. With only 1 the emulator's UI

        //    thread competes with the guest renderer and the screen stops reacting to clicks.

        private void ApplyHardwareDefaults(HardwareSpecs specs)

        {

            if (specs == null) return;

            int logical = Math.Max(1, specs.LogicalThreads);



            // Default to what each instance will actually get once the farm is up. On a 4-core host

            // that is 1 Core, so 4 instances fit exactly on 4 physical cores - the target config.



        }



        // One rebuild per state change is unavoidable; a repaint per cell is not.



        private void EnableGridDoubleBuffering()



        {



            try



            {



                typeof(DataGridView).GetProperty("DoubleBuffered",



                    System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)



                    .SetValue(_grid, true, null);



            }



            catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



        }



        private static void SetCellValue(DataGridViewRow row, int column, string value)



        {



            if (row == null) return;



            DataGridViewCell cell = row.Cells[column];



            if (!string.Equals(cell.Value as string, value, StringComparison.Ordinal)) cell.Value = value;



        }

        private void RefreshGrid(bool forceRedraw = true)

        {

            if (Interlocked.CompareExchange(ref _isSyncing, 1, 0) != 0)

            {

                if (forceRedraw) Interlocked.Exchange(ref _refreshPendingForce, 1);

                return;

            }



            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    if (_isClosing) return;

                    // The periodic tick may reuse a recent live scan; a forced
                    // refresh (start/stop, user action) always asks fresh.
                    List<InstanceModel> list = _engine.GetInstances(!forceRedraw);



                    var sigBuilder = new StringBuilder(list.Count * 48);

                    foreach (InstanceModel im in list)

                    {

                        bool isImRunning = im.IsRunning || (_webViewBackend != null && _webViewBackend.GetState(im.Name) == ClientInstanceState.Running);

                        sigBuilder.Append(im.Name).Append(':').Append(im.CustomName).Append(':')

                                  .Append(isImRunning ? '1' : '0').Append(':').Append(im.RamMb).Append(':')

                                  .Append(im.Cores).Append(':').Append(im.PhoneModelId).Append(':').Append(im.Proxy).Append(';');

                    }

                    string newSig = sigBuilder.ToString();

                    if (!forceRedraw && string.Equals(newSig, _lastStateSignature, StringComparison.Ordinal)) return;

                    _lastStateSignature = newSig;



                    SafeInvoke(delegate

                    {

                        string selectedName = (_grid.SelectedRows.Count > 0 && _grid.SelectedRows[0].Tag is InstanceModel)

                            ? ((InstanceModel)_grid.SelectedRows[0].Tag).Name : null;



                        _grid.SuspendLayout();

                        try

                        {

                            // WebView2 windows share the host process; the AVD
                            // config's emulator RAM/cores are stale and would lie.
#if WINDOWS
                            bool hostShared = _activeBackend is WebView2Backend;
#else
                            bool hostShared = false;
#endif

                            // Reuse the existing rows when the count is unchanged:

                            // Clear+Add reset the scroll position and repainted the

                            // whole body every time one status flipped.



                            bool reuseRows = _grid.Rows.Count == list.Count;



                            if (!reuseRows) _grid.Rows.Clear();



                            int runningCount = 0;



                            for (int i = 0; i < list.Count; i++)



                            {



                                InstanceModel inst = list[i];



                                bool isRunning = inst.IsRunning || (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running);



                                if (isRunning)



                                {



                                    inst.IsRunning = true;



                                    runningCount++;



                                }



                                string proxyDisplay = inst.Proxy ?? ("127.0.0.1:" + (_engine != null ? NetworkSettings.For(_engine.AppBaseDir).BasePort : NetworkSettings.For(null).BasePort));



                                proxyDisplay = (proxyDisplay.Contains("127.0.0.1") || proxyDisplay.Contains("Accelerator"))



                                    ? "Built-in Accelerator"



                                    : proxyDisplay.Replace("[🌐] ", "");



                                string statusText = isRunning ? "Running" : "Stopped";



                                string customName = inst.CustomName ?? inst.DisplayName;



                                string ramText = hostShared ? "Shared" : (inst.RamMb > 0 ? (inst.RamMb + " MB") : "Auto");



                                string coresText = hostShared ? "Shared" : (inst.Cores > 0 ? (inst.Cores + (inst.Cores == 1 ? " Core" : " Cores")) : "Auto");



                                string deviceText = inst.PhoneModelName ?? "Galaxy Tab S6";



                                string actionText = isRunning ? "Stop" : "Launch";



                                DataGridViewRow row;



                                if (reuseRows)



                                {



                                    row = _grid.Rows[i];



                                    SetCellValue(row, 0, statusText);



                                    SetCellValue(row, 1, customName);



                                    SetCellValue(row, 2, inst.Name);



                                    SetCellValue(row, 3, ramText);



                                    SetCellValue(row, 4, coresText);



                                    SetCellValue(row, 5, deviceText);



                                    SetCellValue(row, 6, proxyDisplay);



                                    SetCellValue(row, 7, actionText);



                                }



                                else



                                {



                                    int rowIdx = _grid.Rows.Add(statusText, customName, inst.Name,



                                        ramText, coresText, deviceText, proxyDisplay, actionText,



                                        "Edit", "Clone", "Reset", "Delete");



                                    row = _grid.Rows[rowIdx];



                                    row.Cells["CustomName"].Style.Font = _customNameFont;



                                    row.Cells["CustomName"].Style.ForeColor = Color.White;



                                    row.Cells["Name"].Style.ForeColor = ColMuted;



                                    row.Cells["Device"].Style.ForeColor = Color.FromArgb(226, 232, 240);



                                    row.Cells["Proxy"].Style.ForeColor = ColMuted;



                                }



                                row.Tag = inst;



                                row.Cells["Status"].ToolTipText = isRunning ? "Click to bring this running instance window to front" : "";



                                if (!string.IsNullOrEmpty(selectedName) && string.Equals(inst.Name, selectedName, StringComparison.OrdinalIgnoreCase))



                                    row.Selected = true;

                            }



                            if (!_autoAiBootstrapped && RuntimeSettings.Current.AutoAi
                                && runningCount > 0 && _aiPanel != null)
                            {
                                _autoAiBootstrapped = true;
                                foreach (InstanceModel im in list)
                                {
                                    bool up = im.IsRunning
                                        || (_webViewBackend != null
                                            && _webViewBackend.GetState(im.Name) == ClientInstanceState.Running);
                                    if (up) AutoStartAi(im.Name);
                                }
                            }

                            _btnLaunchFarm.Text = string.Format("Launch All ({0}x)", list.Count > 0 ? list.Count : 4);

                            _lblActiveBadge.Text = string.Format("● {0} / {1} Running", runningCount, list.Count);

                            _lblActiveBadge.ForeColor = runningCount > 0 ? ColGreen : ColMuted;

                        }

                        finally { _grid.ResumeLayout(); }

                    });

                }

                catch (Exception ex) { Trace.WriteLine("[MainForm] RefreshGrid error: " + ex.Message); }

                finally

                {

                    Interlocked.Exchange(ref _isSyncing, 0);

                    if (Interlocked.Exchange(ref _refreshPendingForce, 0) != 0)

                        ThreadPool.QueueUserWorkItem(delegate { RefreshGrid(true); });

                }

            });

        }







        private void OnLaunchFarmClick(object sender, EventArgs e)

        {

            if (_isFarmLaunching) return;

            _isFarmLaunching = true;

            _btnLaunchFarm.Enabled = false;



            int defaultRam = GetSelectedRam(), defaultCores = GetSelectedCores();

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

                            if (_isClosing || !_isFarmLaunching) return;

                            _engine.ProvisionInstance(string.Format("dofus-{0:D2}", i), defaultRam, plannedCores, null, "Instance #" + i, "");

                        }

                        existingInsts = _engine.GetInstances();

                    }



                    Log(string.Format("Launching {0} instance(s) using backend: {1}...", existingInsts.Count, _activeBackend != null ? _activeBackend.Name : "Default"));



                    if (_activeBackend is WebView2Backend)

                    {

                        foreach (InstanceModel im in existingInsts)

                        {

                            if (_isClosing || !_isFarmLaunching) return;

                            if (_webViewBackend.GetState(im.Name) != ClientInstanceState.Running)

                            {

                                StartWebView2Instance(im, defaultRam, defaultCores,
                                    existingInsts.Count, existingInsts.IndexOf(im));

                                // Natural human stagger: 2.5s - 3.8s between client connection handshakes

                                int naturalStaggerMs = 2500 + Rng.Next(1300);

                                Thread.Sleep(naturalStaggerMs);

                            }

                        }

                    }

                    else

                    {

                        try { _engine.Adb("", "start-server", 6000); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



                        foreach (InstanceModel im in existingInsts.Where(x => !x.IsRunning))

                        {

                            if (_isClosing || !_isFarmLaunching) return;

                            _engine.LaunchInstance(im.Name, im.Port, im.RamMb > 0 ? im.RamMb : defaultRam, im.Cores > 0 ? im.Cores : defaultCores, im.Proxy);

                            AutoStartAi(im.Name);

                            Thread.Sleep(1500);

                        }



                        foreach (int delay in new[] { 2500, 4000 })

                        {

                            Thread.Sleep(delay);

                            if (_isClosing || !_isFarmLaunching) return;

                            SafeInvoke(delegate { RefreshGrid(true); OnRelayoutClick(null, null); });

                        }

                    }

                }

                catch (Exception ex) { Log("Launch error: " + ex.Message); }

                finally

                {

                    _isFarmLaunching = false;

                    SafeBeginInvoke(delegate { _btnLaunchFarm.Enabled = true; RefreshGrid(true); });

                }

            });

        }



        private void OnStopAllClick(object sender, EventArgs e)

        {

            _isFarmLaunching = false;

            _btnStopAll.Enabled = false;

            Log("Stopping all running instances across both backends...");

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    if (_webViewBackend != null)

                    {

                        List<InstanceModel> existingInsts = _engine.GetInstances();

                        foreach (var im in existingInsts)

                        {

                            _webViewBackend.Stop(im.Name);

                        }

                        if (_webViewBackend.GetState("probe-test") == ClientInstanceState.Running) _webViewBackend.Stop("probe-test");

                    }

                    _engine.StopAll();

                    Thread.Sleep(500);

                    SafeInvoke(delegate { RefreshGrid(true); });

                }

                catch (Exception ex) { Log("Error stopping instances: " + ex.Message); }

                finally { SafeBeginInvoke(delegate { _btnStopAll.Enabled = true; }); }

            });

        }



        private void ApplyWindowLayout(bool tile)

        {

            if (_activeBackend != null)

            {

                if (tile) _activeBackend.TileWindows(true);

                else _activeBackend.CascadeWindows();

                Log(string.Format("{0} layout applied via {1}.", tile ? "Tile" : "Cascade", _activeBackend.Name));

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

                        Log(string.Format("{0} {1} active window(s).", tile ? "Tiled" : "Cascaded", pids.Count));

                    }

                }

                catch (Exception ex) { Log("Window layout error: " + ex.Message); }

            });

        }



        private void OnRelayoutClick(object sender, EventArgs e) { ApplyWindowLayout(true); }

        private void OnCascadeClick(object sender, EventArgs e) { ApplyWindowLayout(false); }



        private void OnAddSlotClick(object sender, EventArgs e)

        {

            string nextSlot = _engine.GetNextAvailableSlot();

            int slotNum = 1;

            Match m = RxTrailingDigits.Match(nextSlot);

            if (m.Success) int.TryParse(m.Groups[1].Value, out slotNum);



            using (var dlg = new InstanceEditorDialog(true, nextSlot, "Instance #" + slotNum, GetSelectedRam(), GetSelectedCores(), DeviceCatalog.GetDefaultProfileForIndex(slotNum).Id, ""))

            {

                if (dlg.ShowDialog(this) == DialogResult.OK)

                {

                    string customName = dlg.InstanceCustomName, profileId = dlg.SelectedProfileId, proxy = dlg.SelectedProxy;

                    int ram = dlg.SelectedRamMb, cores = dlg.SelectedCores;

                    ThreadPool.QueueUserWorkItem(delegate

                    {

                        try { _engine.ProvisionInstance(nextSlot, ram, cores, profileId, customName, proxy); RefreshGrid(true); }

                        catch (Exception ex) { Log("Error adding instance: " + ex.Message); }

                    });

                }

            }

        }



        private void OnEditSelectedClick(object sender, EventArgs e)

        {

            if (_grid.SelectedRows.Count == 0)

            {

                MessageBox.Show("Select an instance in the table first to edit its settings.", "Edit Instance", MessageBoxButtons.OK, MessageBoxIcon.Information);

                return;

            }

            OpenEditDialogForInstance(_grid.SelectedRows[0].Tag as InstanceModel);

        }



        internal static string NormalizeProxyForComparison(string raw)

        {

            if (!FarmEngine.HasManualProxy(raw)) return "";

            string s = (raw ?? "").Trim();

            if (s.StartsWith("[🌐] ")) s = s.Substring(5).Trim();

            return s;

        }



        private void OnGpuModeChanged(object sender, EventArgs e)

        {

            if (_suppressGpuEvent || _engine == null) return;

            int idx = _cmbGpu.SelectedIndex;

            string mode = idx == 1 ? "angle_indirect" : (idx == 2 ? "swiftshader_indirect" : "host");

            ThreadPool.QueueUserWorkItem(delegate { try { _engine.SetConfiguredGpuMode(mode); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } });

        }



        private void OnDeleteSelectedClick(object sender, EventArgs e)

        {

            if (_grid.SelectedRows.Count == 0)

            {

                if (MessageBox.Show("No single row is selected.\n\nWould you like to delete ALL instances and reset the farm?",

                    "Delete Instances", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) == DialogResult.Yes)

                    PromptAndDeleteAllInstances();

                return;

            }

            PromptAndDeleteInstance(_grid.SelectedRows[0].Tag as InstanceModel);

        }



        private void PromptAndDeleteInstance(InstanceModel inst)

        {

            if (inst == null) return;

            if (MessageBox.Show(string.Format("Delete instance '{0}' ({1}) and permanently remove its virtual disk?", inst.CustomName ?? inst.Name, inst.Name),

                "Confirm Delete Instance", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;



            if (!TryBeginOp(inst.Name)) return;

            string nameToDelete = inst.Name;

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    if (_isClosing) return;

                    _engine.DeleteInstance(nameToDelete);

                    Thread.Sleep(400);

                    RefreshGrid(true);

                }

                catch (Exception ex) { Log(string.Format("Error deleting {0}: {1}", nameToDelete, ex.Message)); }

                finally { EndOp(nameToDelete); }

            });

        }



        // A banned guest cannot be recovered - the account is gone at the server.
        // Reset is about the *profile*: stop the client, delete every byte of this
        // slot's WebView2 profile, and let the client register a brand-new guest.
        // Nothing from the old profile is kept or copied into the new one, the
        // same way the installer starts every slot from an empty directory.
        private void PromptAndResetInstance(InstanceModel inst)

        {

            if (inst == null) return;

            string profileDir = WebView2ProfileDir(inst.Name);

            if (MessageBox.Show(string.Format(
                    "Reset instance '{0}' ({1})?\n\nThis stops it and permanently deletes its WebView2 profile:\n{2}\n\nIt then relaunches into a brand-new guest account. Nothing from the old profile is carried over.",
                    inst.CustomName ?? inst.Name, inst.Name, profileDir),

                "Reset Instance (fresh guest)", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;



            if (!TryBeginOp(inst.Name)) return;

            // Asked on the worker, not here: the stop now waits for the daemon to confirm
            // it, and a step can be a fight. On the UI thread that wait would freeze the
            // manager for as long as the loop takes to notice.
            string slot = inst.Name;

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    if (_isClosing) return;

                    if (_aiPanel != null) _aiPanel.StopInstance(inst.Name, "instance reset");

                    bool relaunch = ResetInstanceProfile(inst);

                    Thread.Sleep(400);

                    if (relaunch && !_isClosing)

                    {

                        StartWebView2Instance(inst, GetSelectedRam(), GetSelectedCores());

                        Log(string.Format("[RESET] {0}: relaunched on an empty profile - a new guest will register at the login screen", slot));

                    }

                    RefreshGrid(true);

                }

                catch (Exception ex) { Log(string.Format("[RESET] {0}: {1}", slot, ex.Message)); }

                finally { EndOp(slot); }

            });

        }



        private static string WebView2ProfileDir(string slot)

        {

            return Path.Combine(NetworkSettings.AppDataRoot, "webview2_profiles", slot);

        }



        // Returns true only when the profile is provably gone. A failed wipe must
        // not relaunch: that would start the "fresh" guest on top of old state.
        private bool ResetInstanceProfile(InstanceModel inst)

        {

            WebView2ClientForm form = _webViewBackend != null ? _webViewBackend.GetForm(inst.Name) : null;

            bool wvRunning = _webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;

            if (wvRunning || (form != null && !form.IsDisposed)) _webViewBackend.Stop(inst.Name);

            else if (inst.IsRunning) _engine.StopInstance(inst.Serial, inst.Name);



            // WebView2 keeps EBWebView locked until the browser process exits; Stop
            // only queues the close, so a delete issued now races the shutdown.
            if (form != null)

            {

                for (int i = 0; i < 200 && !form.IsDisposed; i++) Thread.Sleep(100);

            }

            // The loop had to end before the profile goes: it drives the client that is
            // being closed and writes the log this reset deletes. Closing the client is
            // itself the strongest stop signal (a loop with no snapshot cannot step), so
            // the second wait is the one that normally succeeds. Measured 2026-11-12:
            // the old order wiped the profile 0 ms after asking for the stop, and the
            // relaunch then asked the daemon for a loop it silently refused, because the
            // previous one was still in its table.
            if (_aiPanel != null)
            {
                if (!_aiPanel.StopInstance(inst.Name, "instance reset: client closed"))
                    Log(string.Format("[RESET] {0}: its loop has not left yet; wiping anyway, the closed client ends it", inst.Name));
                if (!_aiPanel.WaitForLoopGone(inst.Name, 10000))
                    Log(string.Format("[RESET] {0}: its loop is still listed after the client closed; the relaunch may not start one", inst.Name));
            }

            FarmEngine.ReleaseAccount(inst.Name);



            string dir = WebView2ProfileDir(inst.Name);

            bool removed = false;

            for (int attempt = 0; attempt < 30; attempt++)

            {

                try

                {

                    if (Directory.Exists(dir)) FarmEngine.ForceDeleteDirectory(dir);

                    removed = !Directory.Exists(dir);

                }

                catch { removed = !Directory.Exists(dir); }

                if (removed) break;

                Thread.Sleep(500);

            }

            if (!removed)

            {

                Log(string.Format("[RESET] {0}: profile is still locked, refusing to relaunch on old data ({1})", inst.Name, dir));

                return false;

            }



            try

            {

                Directory.CreateDirectory(dir);

                // Same guard the account-collision path uses: even if accounts.txt
                // holds a saved [GUEST] entry for this slot, nothing is seeded into
                // the new profile - the client has to register a fresh guest.
                File.WriteAllText(Path.Combine(dir, "force_fresh_identity.flag"), "1");

            }

            catch (Exception ex)

            {

                Log(string.Format("[RESET] {0}: could not prepare the empty profile: {1}", inst.Name, ex.Message));

                return false;

            }

            // A new device, the way `+ Add` and Clone end in "Unique hardware fingerprint
            // applied". Without this the "new" instance still arrived as the same phone.
            ResetInstanceDeviceIdentity(inst.Name);

            Log(string.Format("[RESET] {0}: profile wiped ({1}); old guest identity and session are gone", inst.Name, dir));

            // After the wipe, not before it: the old loop appends to this log and honours
            // this stop file while it is still alive, so clearing them first could either
            // fail on a held handle or, worse, un-stop a loop that had not polled yet.
            ResetInstanceAiState(inst.Name);

            return true;

        }



        /// <summary>Forget everything the AI knew about this slot.
        ///
        /// A reset is a NEW instance, so the file that stopped the old loop, the log it
        /// wrote and the lock it held have to go with the profile. Measured 2026-11-12:
        /// 17 of the 55 recorded loop ends were "stop file present", and a reset that
        /// left that file behind produced a "fresh" instance whose loop exited on its
        /// first check -- the reset looked like it worked and the AI never ran.
        /// </summary>
        private void ResetInstanceAiState(string slot)
        {
            if (string.IsNullOrEmpty(slot)) return;
            // The new instance is meant to be driven, so the operator's "off" does not
            // carry over a reset: the row comes back with the AI switched on.
            if (_aiPanel != null) _aiPanel.SetAiEnabled(slot, true);
            // A loop that is still alive is polling the stop file we are about to delete,
            // and deleting it would cancel the stop it is obeying. It gets to finish its
            // step instead; its own start clears the file (`_make_pilot` unlinks it).
            if (_aiPanel != null && _aiPanel.IsRunningNow(slot, 600))
            {
                Log("[RESET] " + slot + ": its loop is still alive; leaving its stop file and log alone");
                return;
            }
            string own = Path.Combine(NetworkSettings.AppDataRoot, "autopilot." + slot + ".jsonl");
            string[] paths = new string[]
            {
                AiPanel.StopFilePath(slot),
                own,
                own + ".lock",
            };
            foreach (string path in paths)
            {
                try
                {
                    if (!File.Exists(path)) continue;
                    File.Delete(path);
                    Log("[RESET] " + slot + ": cleared " + Path.GetFileName(path));
                }
                catch (Exception ex)
                {
                    // A held lock or a log another writer still has open is not fatal:
                    // the new loop appends to a fresh file only when this one is gone,
                    // and the operator sees why if it is not.
                    Log(string.Format("[RESET] {0}: could not clear {1}: {2}",
                                      slot, Path.GetFileName(path), ex.Message));
                }
            }
        }

        /// <summary>Give the slot a new device, the way adding an instance does.
        ///
        /// `+ Add` provisions a fresh instance and Clone ends in "Unique hardware
        /// fingerprint applied": a new serial and Android id, which the relay stamps on
        /// every request. A reset kept the old pair, so the "new" instance still reached
        /// the server as the same phone -- and measured 2026-11-12 the ban followed the
        /// device rather than the guest (`haapi.ankama.com ... 401 {"reason":"BAN"}` on a
        /// profile wiped seconds earlier). Deleting the file makes the next launch go
        /// through the same `LoadInstanceIdentity` a new instance goes through, and the
        /// relay rebuilds on the new pair (`EnsureProxyRunning` compares the spec).
        ///
        /// The per-slot objective ledger goes with it: it is this instance's belief about
        /// its own goals, and a new instance starts without one.
        /// </summary>
        private void ResetInstanceDeviceIdentity(string slot)
        {
            if (string.IsNullOrEmpty(slot)) return;
            string[] paths = new string[]
            {
                Path.Combine(NetworkSettings.AppBase, "asset_cache", "identity", slot + ".txt"),
                Path.Combine(NetworkSettings.AppDataRoot, "objectives." + slot + ".json"),
            };
            foreach (string path in paths)
            {
                try
                {
                    if (!File.Exists(path)) continue;
                    File.Delete(path);
                    Log("[RESET] " + slot + ": cleared " + Path.GetFileName(path));
                }
                catch (Exception ex)
                {
                    Log(string.Format("[RESET] {0}: could not clear {1}: {2}",
                                      slot, Path.GetFileName(path), ex.Message));
                }
            }
        }

        private void PromptAndDeleteAllInstances()

        {

            if (MessageBox.Show("Are you sure you want to stop and DELETE ALL instances (dofus-01..N)?\n\nYour Golden Master template is preserved so you can re-add clean instances anytime.",

                "Confirm Delete All Instances", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;



            _btnDeleteSelected.Enabled = false;

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    Log(string.Format("Deleted {0} instance(s).", _engine.DeleteAllInstances()));

                    Thread.Sleep(400);

                    RefreshGrid(true);

                }

                catch (Exception ex) { Log("Error deleting all instances: " + ex.Message); }

                finally { SafeBeginInvoke(delegate { _btnDeleteSelected.Enabled = true; }); }

            });

        }



        private void TriggerSelectedRowAction(string colName)

        {

            if (_grid.SelectedRows.Count > 0)

                HandleGridAction(_grid.SelectedRows[0].Index, _grid.Columns[colName].Index);

        }



        private void OnGridKeyDown(object sender, KeyEventArgs e)

        {

            if (e.KeyCode == Keys.Delete && _grid.SelectedRows.Count > 0)

            {

                e.Handled = true;

                PromptAndDeleteInstance(_grid.SelectedRows[0].Tag as InstanceModel);

            }

        }



        private void RandomizeSelectedInstanceProxy()
        {
            if (_grid.SelectedRows.Count == 0) return;
            var inst = _grid.SelectedRows[0].Tag as InstanceModel;
            if (inst == null) return;

            string rnd = FarmEngine.GetRandomProxy();
            if (string.IsNullOrEmpty(rnd))
            {
                MessageBox.Show("No proxies found in proxies.txt.\r\nAdd your proxies to proxies.txt to use the randomizer.", "Proxy Pool Empty", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }

            try
            {
                _engine.UpdateInstanceConfig(inst.Name, inst.CustomName ?? inst.DisplayName, inst.RamMb, inst.Cores, inst.PhoneModelId, rnd);
                Log(string.Format("🎲 Random proxy assigned to {0}: {1}", inst.Name, rnd));
                RefreshGrid(true);
            }
            catch (Exception ex)
            {
                Log(string.Format("Failed to randomize proxy for {0}: {1}", inst.Name, ex.Message));
            }
        }

        private void ResetSelectedInstanceProxy()
        {
            if (_grid.SelectedRows.Count == 0) return;
            var inst = _grid.SelectedRows[0].Tag as InstanceModel;
            if (inst == null) return;

            try
            {
                _engine.UpdateInstanceConfig(inst.Name, inst.CustomName ?? inst.DisplayName, inst.RamMb, inst.Cores, inst.PhoneModelId, "");
                Log(string.Format("🔄 Reset {0} to default automatic proxy randomization.", inst.Name));
                RefreshGrid(true);
            }
            catch (Exception ex)
            {
                Log(string.Format("Failed to reset proxy for {0}: {1}", inst.Name, ex.Message));
            }
        }

        private void OpenEditDialogForInstance(InstanceModel inst)

        {

            if (inst == null) return;

            using (var dlg = new InstanceEditorDialog(false, inst.Name, inst.CustomName ?? inst.DisplayName, inst.RamMb, inst.Cores, inst.PhoneModelId, inst.Proxy))

            {

                DialogResult result = dlg.ShowDialog(this);

                if (dlg.DeleteRequested || result == DialogResult.Abort) { PromptAndDeleteInstance(inst); return; }

                if (result != DialogResult.OK) return;



                string slotName = inst.Name, slotSerial = inst.Serial, customName = dlg.InstanceCustomName, profileId = dlg.SelectedProfileId, proxy = dlg.SelectedProxy;

                int slotPort = inst.Port, ram = dlg.SelectedRamMb, cores = dlg.SelectedCores;

                bool hwOrNetChanged = ram != inst.RamMb || cores != inst.Cores ||

                                      !string.Equals(profileId, inst.PhoneModelId, StringComparison.OrdinalIgnoreCase) ||

                                      !string.Equals(NormalizeProxyForComparison(proxy), NormalizeProxyForComparison(inst.Proxy), StringComparison.OrdinalIgnoreCase);



                bool restartNow = inst.IsRunning && hwOrNetChanged && MessageBox.Show(

                    string.Format("'{0}' is currently running.\n\nWould you like to restart it now so the new RAM / CPU / device / network settings take effect immediately?", customName),

                    "Apply Changes Now?", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes;



                ThreadPool.QueueUserWorkItem(delegate

                {

                    try

                    {

                        if (restartNow) { _engine.StopInstance(slotSerial, slotName); Thread.Sleep(800); }

                        _engine.UpdateInstanceConfig(slotName, customName, ram, cores, profileId, proxy);

                        if (restartNow) { _engine.LaunchInstance(slotName, slotPort, ram, cores, proxy); AutoStartAi(slotName); Thread.Sleep(1500); }

                        RefreshGrid(true);

                    }

                    catch (Exception ex) { Log("Error updating instance: " + ex.Message); }

                });

            }

        }



        private void OnGridCellMouseClick(object sender, DataGridViewCellMouseEventArgs e)

        {

            if (e.RowIndex < 0 || e.RowIndex >= _grid.Rows.Count) return;

            if (e.Button == MouseButtons.Right)

            {

                _grid.ClearSelection();

                _grid.Rows[e.RowIndex].Selected = true;

                if (_rowMenu != null) _rowMenu.Show(Cursor.Position);

                return;

            }

            if (e.Button == MouseButtons.Left && e.ColumnIndex >= 0)

                HandleGridAction(e.RowIndex, e.ColumnIndex);

        }



        private void HandleGridAction(int rowIndex, int columnIndex)

        {

            if (rowIndex < 0 || rowIndex >= _grid.Rows.Count || columnIndex < 0) return;

            var inst = _grid.Rows[rowIndex].Tag as InstanceModel;

            if (inst == null) return;



            string colName = _grid.Columns[columnIndex].Name;

            switch (colName)

            {

                case "Status":

                    if (_activeBackend is WebView2Backend || (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running))

                    {

                        var form = _webViewBackend != null ? _webViewBackend.GetForm(inst.Name) : null;

                        if (form != null && !form.IsDisposed)

                        {

                            SafeInvoke(delegate { form.BringToFront(); form.Focus(); });

                        }

                    }

                    else if (inst.IsRunning)

                    {

                        _engine.FocusInstance(inst.Port);

                    }

                    break;

                case "Ai":

                {

                    // One cell, one instance: on starts this client's loop, off stops
                    // only this one. The Launch cell next to it drives the client
                    // process; this one drives the AI, and they are not the same thing.
                    // It runs on a worker rather than on the UI thread: the panel now
                    // waits for the daemon to confirm a stop (a step can be a fight), and
                    // a click that froze the window for that long would look like the
                    // crash this cell exists to fix. The panel marshals its own controls.
                    if (_aiPanel == null) return;
                    string aiSlot = inst.Name;
                    ThreadPool.QueueUserWorkItem(delegate
                    {
                        try { _aiPanel.ToggleAi(aiSlot); }
                        catch (Exception ex) { Log(string.Format("[AI] {0}: toggle failed: {1}", aiSlot, ex.Message)); }
                        finally { try { SafeBeginInvoke(delegate { RefreshGrid(true); }); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }
                    });
                    break;
                }

                case "Action":

                    if (!TryBeginOp(inst.Name)) return;

                    ThreadPool.QueueUserWorkItem(delegate

                    {

                        try

                        {

                            if (_isClosing) return;

                            bool wvRunning = _webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;

                            if (_activeBackend is WebView2Backend)

                            {

                                if (wvRunning)

                                {

                                    _webViewBackend.Stop(inst.Name);

                                }

                                else

                                {

                                    StartWebView2Instance(inst, GetSelectedRam(), GetSelectedCores());

                                }

                            }

                            else

                            {

                                if (inst.IsRunning) _engine.StopInstance(inst.Serial, inst.Name);

                                else { _engine.LaunchInstance(inst.Name, inst.Port, inst.RamMb, inst.Cores, inst.Proxy); AutoStartAi(inst.Name); }

                            }

                            Thread.Sleep(800);

                            RefreshGrid(true);

                        }

                        catch (Exception ex) { Log(string.Format("Error toggling {0}: {1}", inst.Name, ex.Message)); }

                        finally { EndOp(inst.Name); }

                    });

                    break;

                case "Edit":

                    OpenEditDialogForInstance(inst);

                    break;

                case "Clone":

                    string nextSlot = _engine.GetNextAvailableSlot();

                    using (var dlg = new CloneDialog(inst.CustomName ?? inst.Name, nextSlot, (inst.CustomName ?? inst.Name) + " (Copy)"))

                    {

                        if (dlg.ShowDialog(this) == DialogResult.OK && !string.IsNullOrEmpty(dlg.TargetSlotName))

                        {

                            string srcName = inst.Name, targetSlot = dlg.TargetSlotName, targetCustom = dlg.TargetCustomName;

                            bool cloneState = dlg.CloneState;

                            if (!TryBeginOp(targetSlot)) return;

                            ThreadPool.QueueUserWorkItem(delegate

                            {

                                try

                                {

                                    if (_isClosing) return;

                                    _engine.CloneInstance(srcName, targetSlot, cloneState, targetCustom);

                                    Thread.Sleep(800);

                                    RefreshGrid(true);

                                }

                                catch (Exception ex) { Log(string.Format("Error cloning {0}: {1}", srcName, ex.Message)); }

                                finally { EndOp(targetSlot); }

                            });

                        }

                    }

                    break;

                case "Reset":

                    PromptAndResetInstance(inst);

                    break;

                case "Delete":

                    PromptAndDeleteInstance(inst);

                    break;

            }

        }



        // Routes the WebView2 client through the local Go proxy: it provides

        // the /__cdn/ asset relay (hotlink-safe headers + shared disk cache)

        // and optional upstream egress, mirroring what LaunchInstance does for

        // Android instances.

        /// <summary>
        /// Returns false when the instance must NOT be started. Fail-closed has to
        /// cover the launch too: if the egress could not be wired and the mode is
        /// not "direct", starting the client anyway would put the real IP on the
        /// wire, which is the one thing the proxy exists to prevent.
        /// </summary>
        private bool WireWebView2LocalProxy(ClientLaunchOptions opts, InstanceModel inst)

        {

            try

            {

                NetworkSettings net = NetworkSettings.For(_engine.AppBaseDir);
                int slot = Math.Max(0, (inst.Port - NetworkSettings.AdbBasePort) / 2), localProxyPort = net.BasePort + slot;
                DeviceProfile profile = _engine.GetInstancePhoneModel(inst.Name);

                // Manual-login mode: do not hand the instance an account from
                // accounts.txt. Otherwise a successful Google/OAuth login is
                // overwritten on the next reload by whatever guest this slot was
                // assigned -- the guest identity is persisted into the profile and
                // replayed, so the real session never survives the reload.
                bool manualLogin = false;
                try
                {
                    manualLogin = System.IO.File.Exists(
                        System.IO.Path.Combine(_engine.AppBaseDir, "manual-login.flag"));
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                // A slot the operator reset must not be handed the pool entry it was reset
                // to escape. `accounts.txt` is positional, so the banned guest came back on
                // the very next launch and the "fresh" instance was the old one -- measured
                // 2026-11-12 in DofusFarm.log: "[RESET] dofus-02: profile wiped" followed by
                // "assigned visitor/account from accounts.txt: [GUEST]29d3f5e3b27c3f83" and a
                // login popup reading "Your account has been permanently banned". The flag is
                // written by the reset and already honoured inside the form; this is the other
                // half of the same contract. The slot keeps the guest its own profile
                // registered, which is what makes a reset a new instance.
                bool freshIdentity = false;
                try
                {
                    freshIdentity = System.IO.File.Exists(
                        System.IO.Path.Combine(WebView2ProfileDir(inst.Name), "force_fresh_identity.flag"));
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                System.Collections.Generic.KeyValuePair<string, string>? acc = null;
                if (!manualLogin && !freshIdentity) acc = FarmEngine.GetAccountForSlot(slot);

                // Account-scoped launches get their own deterministic profile,
                // device identity and sticky egress. Everything below uses the
                // capsule, so the slot name no longer decides which browser
                // storage this login inherits.
                AccountCapsule capsule = null;
                if (acc.HasValue)
                {
                    string isoFailure;
                    capsule = AccountIsolation.Resolve(acc.Value.Key, inst.Name, profile, inst.Proxy, out isoFailure);
                    if (capsule == null)
                    {
                        Log(string.Format("WebView2 {0}: not started - account isolation refused: {1}", inst.Name, isoFailure));
                        return false;
                    }
                    if (!AccountIsolation.Preflight(capsule, out isoFailure))
                    {
                        Log(string.Format("WebView2 {0}: not started - account preflight failed: {1}", inst.Name, isoFailure));
                        return false;
                    }
                    if (capsule.Profile != null) profile = capsule.Profile;
                }

                // The same device every launch, not a new one. Account capsules
                // derive it from the login; guest/reset launches keep the
                // instance-persisted pair.
                string serialNo, androidId;
                if (capsule != null)
                {
                    serialNo = capsule.DeviceSerial;
                    androidId = capsule.DeviceUuid;
                }
                else
                {
                    string serialPrefix = (profile != null && !string.IsNullOrEmpty(profile.SerialPrefix)) ? profile.SerialPrefix : "R58M";
                    FarmEngine.LoadInstanceIdentity(inst.Name, serialPrefix, out serialNo, out androidId);
                }

                // A pinned account keeps its egress even when the farm's network
                // mode resolves somewhere else. A first launch records whatever
                // network.ini or the per-instance proxy chose.
                FarmEngine.UpstreamChoice choice;
                if (capsule != null && !string.IsNullOrEmpty(capsule.StickyProxy))
                {
                    choice = FarmEngine.UpstreamChoice.Make(capsule.StickyProxy, true, false, "account affinity");
                }
                else
                {
                    choice = FarmEngine.ResolveUpstream(inst.Proxy, slot, Log);
                    if (!choice.Ok)
                    {
                        Log(string.Format("WebView2 {0}: not started - {1}. Fix it in Settings > Network.", inst.Name, choice.Reason));
                        return false;
                    }
                    if (capsule != null && !string.IsNullOrEmpty(choice.Url))
                    {
                        string bindFailure;
                        if (!AccountIsolation.BindProxy(capsule, choice.Url, out bindFailure))
                        {
                            Log(string.Format("WebView2 {0}: not started - account egress could not be pinned: {1}", inst.Name, bindFailure));
                            return false;
                        }
                    }
                }
                string upstream = choice.Url;
                Log(string.Format("WebView2 {0}: egress {1} ({2})", inst.Name,
                    choice.Direct ? "DIRECT" : upstream, choice.Reason));
                // Start the clock: how long this session lasts is the only real evidence about
                // whether this egress can carry a game.
                try { ProxySupervisor.Instance.NoteSessionStart(choice.Direct ? "DIRECT" : upstream); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                bool wired = _engine.EnsureProxyRunning(localProxyPort, upstream, serialNo, androidId, profile);

                if (!wired && !choice.Direct)
                {
                    Log(string.Format("WebView2 {0}: relay did not start on port {1}; refusing to launch with a direct " +
                                      "connection (fail closed).", inst.Name, localProxyPort));
                    return false;
                }

                if (wired)

                {

                    opts.ProxyPort = localProxyPort;

                    try { opts.CacheDir = System.IO.Path.Combine(_engine.AppBaseDir, "asset_cache"); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                    Log(string.Format("WebView2 {0}: relay proxy on 127.0.0.1:{1} (upstream: {2})",

                        inst.Name, localProxyPort, string.IsNullOrEmpty(upstream) ? "DIRECT (proxies.txt empty)" : upstream));

                }

                if (capsule != null)
                {
                    opts.UserDataDirectory = capsule.ProfileDir;
                    opts.Profile = capsule.Profile;
                    opts.DeviceSerial = capsule.DeviceSerial;
                    opts.DeviceUuid = capsule.DeviceUuid;
                }

                if (freshIdentity)
                {
                    Log(string.Format("WebView2 {0}: this profile was reset - no account assigned from accounts.txt (the slot keeps the guest it registered)",
                        inst.Name));
                    opts.AccountLogin = null;
                    opts.AccountPassword = null;
                }
                else if (manualLogin)
                {
                    Log(string.Format("WebView2 {0}: manual-login.flag present - no account assigned from accounts.txt (sign in by hand)",
                        inst.Name));
                    opts.AccountLogin = null;
                    opts.AccountPassword = null;
                }
                else if (acc.HasValue)
                {
                    opts.AccountLogin = acc.Value.Key;
                    opts.AccountPassword = acc.Value.Value;
                    Log(string.Format("WebView2 {0}: assigned visitor/account from accounts.txt: {1} (account-scoped profile {2})",
                        inst.Name, opts.AccountLogin, capsule != null ? capsule.ProfileDir : "instance"));
                }
                else
                {
                    Log(string.Format("WebView2 {0}: no accounts configured in accounts.txt (guest registration fallback)", inst.Name));
                }

                return true;
            }

            catch (Exception ex)

            {

                Log(string.Format("WebView2 proxy wiring failed for {0}: {1}", inst.Name, ex.Message));
                return false;
            }

        }



        private void OnGridCellDoubleClick(object sender, DataGridViewCellEventArgs e)

        {

            if (e.RowIndex >= 0 && e.RowIndex < _grid.Rows.Count)

                OpenEditDialogForInstance(_grid.Rows[e.RowIndex].Tag as InstanceModel);

        }



        protected override void OnFormClosed(FormClosedEventArgs e)



        {



            try { StopLogWriter(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



            base.OnFormClosed(e);



        }

        protected override void OnFormClosing(FormClosingEventArgs e)

        {
            try { UnregisterGlobalShortcuts(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            try { if (_aiLiveTimer != null) { _aiLiveTimer.Stop(); _aiLiveTimer.Dispose(); _aiLiveTimer = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            try { if (_netLiveTimer != null) { _netLiveTimer.Stop(); _netLiveTimer.Dispose(); _netLiveTimer = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

            // Persist the AI panel's mode, budgets and shortcuts. Doing it here
            // rather than on every keystroke keeps the file from being rewritten
            // while the loop is starting up.
            try { if (_aiPanel != null) _aiPanel.SaveSettings(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

            if (e.CloseReason == CloseReason.UserClosing && !_isClosing)

            {

                int activeCount = _grid.Rows.Cast<DataGridViewRow>().Select(r => r.Tag as InstanceModel).Count(im => im != null && im.IsRunning);

                if (activeCount > 0)

                {

                    _keepInstancesOnExit = MessageBox.Show(

                        string.Format("You have {0} game instance(s) running.\n\nYES - keep them running in the background (recommended): the next Launch attaches instantly, no 60-80s reboot.\nNO  - shut every instance down now.", activeCount),

                        "Keep Instances Running?", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes;

                }

            }



            _isClosing = true;

            _isFarmLaunching = false;



            if (_lblStatusText != null)

            {

                _lblStatusText.Text = _keepInstancesOnExit

                    ? "Detaching from running instances (they keep playing in the background)..."

                    : "Saving instance snapshots and shutting down cleanly...";

            }



            if (Interlocked.CompareExchange(ref _shutdownStarted, 1, 0) != 0)

            {

                if (Interlocked.CompareExchange(ref _shutdownComplete, 0, 0) == 0) { e.Cancel = true; return; }

                FlushLog();

                base.OnFormClosing(e);

                return;

            }



            if (_syncTimer != null) { try { _syncTimer.Stop(); _syncTimer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _syncTimer = null; }

            if (_engine != null) _engine.OnLog -= Log;

            if (_watchdog != null) { _watchdog.OnLog -= Log; _watchdog.Stop(); }

            if (_governor != null) { _governor.OnLog -= Log; _governor.Stop(); }

            if (_agentBridge != null) { try { _agentBridge.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _agentBridge = null; }

            if (_webViewBackend != null) { try { _webViewBackend.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }



            // Instance/process teardown used to run synchronously on the UI thread while pumping

            // messages with DoEvents. It now runs on a worker; the window stays up with the status

            // message until teardown finishes, then closes for real.

            e.Cancel = true;

            ThreadPool.QueueUserWorkItem(delegate

            {

                try

                {

                    if (_engine != null)

                    {

                        if (_keepInstancesOnExit) Log("Instances left running on purpose - next Launch will attach to them instantly.");

                        else _engine.StopAll();

                    }



                    if (_sentinelProcess != null)

                    {

                        try

                        {

                            if (!_sentinelProcess.HasExited) _sentinelProcess.Kill();

                            _sentinelProcess.Dispose();

                        }

                        catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                        finally { _sentinelProcess = null; }

                    }

                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                try { FarmEngine.StopWarp(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                finally

                {

                    FlushLog();

                    Interlocked.Exchange(ref _shutdownComplete, 1);

                    try { UiDispatcher.Instance.Post("form-close", Close); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                }

            });

            base.OnFormClosing(e);

        }



        protected override void Dispose(bool disposing)

        {

            if (disposing)

            {

                _isClosing = true;

                if (_agentBridge != null) { try { _agentBridge.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _agentBridge = null; }

                if (_webViewBackend != null) { try { _webViewBackend.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _webViewBackend = null; }

                if (_cellBadgeFont != null) { try { _cellBadgeFont.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _cellBadgeFont = null; }

                if (_customNameFont != null) { try { _customNameFont.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _customNameFont = null; }

                if (Icon != null) { try { Icon.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }

            }

            base.Dispose(disposing);

        }

    }



    public class InstanceEditorDialog : Form

    {

        private static readonly Random Rng = new Random();



        public string InstanceCustomName { get; private set; }

        public int SelectedRamMb { get; private set; }

        public int SelectedCores { get; private set; }

        public string SelectedProfileId { get; private set; }

        public string SelectedProxy { get; private set; }

        public bool DeleteRequested { get; private set; }



        private TextBox _txtCustomName;

        private ComboBox _cmbProfiles;

        private Button _btnRandomProfile;

        private TextBox _txtProxy;

        private Button _btnRandomProxy;

        private Button _btnSave;

        private Button _btnCancel;



        private readonly List<DeviceProfile> _profiles;



        public InstanceEditorDialog(bool isNew, string slotName, string currentCustomName, int currentRamMb, int currentCores, string currentProfileId, string currentProxy)

        {

            UiKit.ApplyDialogChrome(this,
                isNew ? ("Add New Instance (" + slotName + ")") : ("Edit Instance — " + currentCustomName + " (" + slotName + ")"),
                new Size(520, 385));



            _profiles = DeviceCatalog.GetAllProfiles();

            Color lblColor = Color.FromArgb(203, 213, 225), inputBg = Color.FromArgb(32, 34, 44);

            int y = 20;



            var lblName = new Label { Text = "Instance Name:", Location = new Point(22, y + 3), AutoSize = true, ForeColor = lblColor };

            _txtCustomName = new TextBox

            {

                Text = currentCustomName ?? slotName, Location = new Point(165, y), Width = 315,

                BackColor = inputBg, ForeColor = Color.White, BorderStyle = BorderStyle.FixedSingle, Font = new Font("Segoe UI", 10f, FontStyle.Bold)

            };

            y += 45;



            var lblRes = new Label { Text = "System Resources:", Location = new Point(22, y + 3), AutoSize = true, ForeColor = lblColor };

            var lblResVal = new Label

            {

                Text = "⚡ Shared Dynamic RAM & CPU Pool (Auto)",

                Location = new Point(165, y + 3),

                AutoSize = true,

                ForeColor = Color.FromArgb(52, 211, 153),

                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)

            };

            y += 45;



            var lblPhone = new Label { Text = "Device Profile:", Location = new Point(22, y + 3), AutoSize = true, ForeColor = lblColor };

            _cmbProfiles = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Location = new Point(165, y), Width = 235, BackColor = inputBg, ForeColor = Color.White, FlatStyle = FlatStyle.Flat };

            _cmbProfiles.Items.AddRange(_profiles.Select(p => (object)p.DisplayName).ToArray());

            int profIdx = _profiles.FindIndex(p => string.Equals(p.Id, currentProfileId, StringComparison.OrdinalIgnoreCase));

            if (_cmbProfiles.Items.Count > 0) _cmbProfiles.SelectedIndex = Math.Max(0, profIdx);



            _btnRandomProfile = MakeRandomButton(y);

            _btnRandomProfile.Click += delegate { if (_profiles.Count > 0) lock (Rng) _cmbProfiles.SelectedIndex = Rng.Next(_profiles.Count); };

            y += 45;



            var lblProxy = new Label { Text = "Proxy (Optional):", Location = new Point(22, y + 3), AutoSize = true, ForeColor = lblColor };

            _txtProxy = new TextBox

            {

                Text = MainForm.NormalizeProxyForComparison(currentProxy), Location = new Point(165, y), Width = 235,

                BackColor = inputBg, ForeColor = Color.White, BorderStyle = BorderStyle.FixedSingle, Font = new Font("Consolas", 9.5f)

            };

            _btnRandomProxy = MakeRandomButton(y);

            _btnRandomProxy.Click += delegate

            {

                string rnd = FarmEngine.GetRandomProxy();

                if (!string.IsNullOrEmpty(rnd)) _txtProxy.Text = rnd;

                else MessageBox.Show(this, "No proxies found in proxies.txt.\r\nAdd proxies (one per line) in proxies.txt first.", "Proxy Pool Empty", MessageBoxButtons.OK, MessageBoxIcon.Information);

            };

            var lblProxyHint = new Label

            {

                Text = "Format: IP:Port (leave blank to auto-assign from proxies.txt).",

                Location = new Point(165, y + 28), Size = new Size(320, 32), ForeColor = Color.FromArgb(148, 163, 184), Font = new Font("Segoe UI", 8.2f)

            };

            y += 75;



            _btnSave = new Button

            {

                Text = isNew ? "Create Instance" : "Save Changes", DialogResult = DialogResult.OK, Location = new Point(235, y),

                Size = new Size(145, 36), BackColor = Color.FromArgb(37, 99, 235), ForeColor = Color.White,

                FlatStyle = FlatStyle.Flat, Font = new Font("Segoe UI", 9.5f, FontStyle.Bold), Cursor = Cursors.Hand

            };

            _btnSave.FlatAppearance.BorderSize = 0;

            _btnSave.Click += delegate

            {

                string cn = _txtCustomName.Text.Trim();

                InstanceCustomName = string.IsNullOrEmpty(cn) ? slotName : cn;

                SelectedRamMb = 0; // 0 = dynamic shared memory

                SelectedCores = 0; // 0 = dynamic shared all cores

                int pIdx = _cmbProfiles.SelectedIndex;

                SelectedProfileId = (pIdx >= 0 && pIdx < _profiles.Count) ? _profiles[pIdx].Id : "galaxy-tab-s6";

                SelectedProxy = _txtProxy.Text.Trim();

            };



            _btnCancel = new Button

            {

                Text = "Cancel", DialogResult = DialogResult.Cancel, Location = new Point(390, y),

                Size = new Size(90, 36), BackColor = Color.FromArgb(45, 48, 60), ForeColor = Color.White,

                FlatStyle = FlatStyle.Flat, Cursor = Cursors.Hand

            };

            _btnCancel.FlatAppearance.BorderSize = 0;



            if (!isNew)

            {

                var btnDeleteInDlg = new Button

                {

                    Text = "Delete Instance", Location = new Point(22, y), Size = new Size(130, 36),

                    BackColor = Color.FromArgb(153, 27, 27), ForeColor = Color.White, FlatStyle = FlatStyle.Flat,

                    Font = new Font("Segoe UI", 9f, FontStyle.Bold), Cursor = Cursors.Hand

                };

                btnDeleteInDlg.FlatAppearance.BorderSize = 0;

                btnDeleteInDlg.Click += delegate { DeleteRequested = true; DialogResult = DialogResult.Abort; Close(); };

                Controls.Add(btnDeleteInDlg);

            }



            Controls.AddRange(new Control[]

            {

                lblName, _txtCustomName, lblRes, lblResVal,

                lblPhone, _cmbProfiles, _btnRandomProfile, lblProxy, _txtProxy, _btnRandomProxy, lblProxyHint, _btnSave, _btnCancel

            });

            AcceptButton = _btnSave;

            CancelButton = _btnCancel;

        }

        private static Button MakeRandomButton(int y)
        {
            var button = new Button
            {
                Text = "Random", Location = new Point(406, y - 1), Size = new Size(74, 26),
                BackColor = Color.FromArgb(79, 70, 229), ForeColor = Color.White, FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold), Cursor = Cursors.Hand
            };
            button.FlatAppearance.BorderSize = 0;
            return button;
        }

    }



    public class CloneDialog : Form

    {

        public string TargetSlotName { get; private set; }

        public string TargetCustomName { get; private set; }

        public bool CloneState { get; private set; }



        private TextBox _txtCustomName;

        private CheckBox _chkState;

        private Button _btnOk;

        private Button _btnCancel;



        public CloneDialog(string sourceDisplayName, string targetSlotName, string suggestedCustomName)

        {

            TargetSlotName = targetSlotName;

            UiKit.ApplyDialogChrome(this, "Clone Instance — " + sourceDisplayName, new Size(440, 235));



            var lbl = new Label

            {

                Text = string.Format("Clone '{0}' into slot {1} with a unique hardware identity:", sourceDisplayName, targetSlotName),

                Location = new Point(20, 16), Size = new Size(390, 28), ForeColor = Color.FromArgb(203, 213, 225)

            };

            var lblName = new Label { Text = "New Instance Name:", Location = new Point(20, 56), AutoSize = true };

            _txtCustomName = new TextBox

            {

                Text = suggestedCustomName, Location = new Point(160, 53), Width = 240,

                BackColor = Color.FromArgb(32, 34, 44), ForeColor = Color.White, BorderStyle = BorderStyle.FixedSingle

            };

            _chkState = new CheckBox

            {

                Text = "Keep downloaded game files & map cache (Instant copy)", Checked = true,

                Location = new Point(20, 95), Size = new Size(390, 30), ForeColor = Color.FromArgb(52, 211, 153)

            };



            _btnOk = new Button

            {

                Text = "Clone Instance", DialogResult = DialogResult.OK, Location = new Point(195, 142),

                Size = new Size(115, 34), BackColor = Color.FromArgb(37, 99, 235), ForeColor = Color.White,

                FlatStyle = FlatStyle.Flat, Font = new Font("Segoe UI", 9f, FontStyle.Bold), Cursor = Cursors.Hand

            };

            _btnOk.FlatAppearance.BorderSize = 0;

            _btnOk.Click += delegate

            {

                string cn = _txtCustomName.Text.Trim();

                TargetCustomName = string.IsNullOrEmpty(cn) ? targetSlotName : cn;

                CloneState = _chkState.Checked;

            };



            _btnCancel = new Button

            {

                Text = "Cancel", DialogResult = DialogResult.Cancel, Location = new Point(320, 142),

                Size = new Size(80, 34), BackColor = Color.FromArgb(45, 48, 60), ForeColor = Color.White,

                FlatStyle = FlatStyle.Flat, Cursor = Cursors.Hand

            };

            _btnCancel.FlatAppearance.BorderSize = 0;



            Controls.AddRange(new Control[] { lbl, lblName, _txtCustomName, _chkState, _btnOk, _btnCancel });

            AcceptButton = _btnOk;

            CancelButton = _btnCancel;

        }

    }

}



