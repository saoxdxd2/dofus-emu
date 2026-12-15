using System;

using System.Collections.Concurrent;

using System.Collections.Generic;

using System.ComponentModel;

using System.Diagnostics;

using System.Drawing;
#if MAJORSILENCE_FORMS
using ContentAlignment = Majorsilence.Forms.ContentAlignment;
using Font = Majorsilence.Forms.Drawing.Font;
using Pen = Majorsilence.Forms.Drawing.Pen;
using SolidBrush = Majorsilence.Forms.Drawing.SolidBrush;
using Majorsilence.Forms.Drawing;
using Majorsilence.Forms.Drawing.Drawing2D;
#else
using ContentAlignment = System.Drawing.ContentAlignment;
using Font = System.Drawing.Font;
using Pen = System.Drawing.Pen;
using SolidBrush = System.Drawing.SolidBrush;
using System.Drawing.Drawing2D;
#endif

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

#if WINDOWS
        private WebView2Backend _webViewBackend;
#else
        private LinuxWebViewBackend _webViewBackend;
#endif

        private AgentDirectiveBridge _agentBridge;

        private readonly LogController _logController;

        // Log() can be reached from InitializeComponent (via BuildPages)
        // before the constructor assigns _logController. Queue those early
        // lines (bounded) and flush them once the controller starts.
        private readonly object _pendingLogLock = new object();

        private readonly Queue<string> _pendingLogMessages = new Queue<string>();

        private const int MaxPendingLogMessages = 512;

        private readonly InstanceController _instanceController;
        private readonly FarmController _farmController;
        private readonly AiController _aiController;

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
        private WF.Timer _aiLiveTimer;
        private Label _netLive;
        private WF.Timer _netLiveTimer;
        private int _netBusy;
        private static readonly int NetDaemonPort = NetworkSettings.NetDaemonPort;
        private bool _aiPushedRunning;
        private readonly Dictionary<string, bool> _aiPushedByInstance = new Dictionary<string, bool>();
        private readonly Dictionary<string, bool> _aiPushedWaiting = new Dictionary<string, bool>();

        private ShortcutsPage _pageShortcuts;

        private LogsPage _pageLogs;

        private readonly List<Button> _navButtons = new List<Button>();

        private int _navIndex;



        private WF.Timer _syncTimer;

        private string _lastStateSignature = "";

        private int _isSyncing = 0;

        private int _refreshPendingForce = 0;

        private int _shutdownStarted = 0;

        private int _shutdownComplete = 0;

        private static readonly Random Rng = new Random();



        private volatile bool _isClosing = false;

        private volatile bool _isFarmLaunching = false;

        private readonly ConcurrentDictionary<string, byte> _inFlightOps = new ConcurrentDictionary<string, byte>(StringComparer.OrdinalIgnoreCase);

        private readonly object _logFileLock = new object();

        private static readonly string LogFilePath = Path.Combine(PlatformPaths.AppDataRoot, "DofusFarm.log");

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


            if (async) UiDispatcher.Instance.Post(action);

            else UiDispatcher.Instance.Send(action);

        }



        private void SafeInvoke(Action action) { SafeUi(action, false); }

        private void SafeBeginInvoke(Action action) { SafeUi(action, true); }



        private Process _sentinelProcess;



        public MainForm()

        {

            InitializeComponent();

            UiDispatcher.ErrorSink = Log;

            _logController = new LogController();

            _logController.Start();

            FlushPendingLogMessages();

            InitializeEngine();

            _instanceController = new InstanceController(_engine, _webViewBackend, Log);

            _farmController = new FarmController(_engine, _activeBackend, Log);

            _aiController = new AiController(_aiPanel, Log, () => _isClosing);

            TryStartSingletonSentinel();

            StartLaunchRequestPoller();

        }

        private WF.Timer _launchRequestTimer;

        private void StartLaunchRequestPoller()
        {
            try
            {
                string dir = PlatformPaths.AppDataRoot;
                _launchRequestTimer = new WF.Timer();
                _launchRequestTimer.Interval = 1000;
                _launchRequestTimer.Tick += delegate
                {
                    try
                    {
                        foreach (string url in DrainRequestFiles(dir, "oauth_deeplink_*.txt", "oauth_deeplink.txt"))
                        {
                            if (!string.IsNullOrEmpty(url)) DeliverDeepLink(url);
                        }
                        foreach (string name in DrainRequestFiles(dir, "launch_request_*.txt", "launch_request.txt"))
                        {
                            if (string.IsNullOrEmpty(name)) continue;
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
                    }
                    catch (Exception ex) { Trace.WriteLine("[CLI] LaunchRequestTimer tick error: " + ex.Message); }
                };
                _launchRequestTimer.Start();
            }
            catch (Exception ex) { Trace.WriteLine("[CLI] InitLaunchRequestTimer error: " + ex.Message); }
        }

        private static List<string> DrainRequestFiles(string directory, string pattern, string legacyName)
        {
            var requests = new List<string>();
            if (!Directory.Exists(directory)) return requests;
            var paths = new List<string>();
            string legacy = Path.Combine(directory, legacyName);
            if (File.Exists(legacy)) paths.Add(legacy);
            paths.AddRange(Directory.GetFiles(directory, pattern)
                .OrderBy(path => Path.GetFileName(path), StringComparer.Ordinal));

            foreach (string path in paths)
            {
                try
                {
                    string request = File.ReadAllText(path).Trim();
                    try { File.Delete(path); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
                    if (!string.IsNullOrEmpty(request)) requests.Add(request);
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: request read failed: " + ex.Message); }
            }
            return requests;
        }

        private void DeliverDeepLink(string url)
        {
            try
            {
                string target = null;
#if WINDOWS
                try { target = OAuthBrowserHandoff.TakePending(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
#endif
                if (string.IsNullOrEmpty(target))
                {
                    List<string> ids = null;
                    try { ids = new List<string>(_webViewBackend.GetActiveInstanceIds()); } catch { ids = null; }
                    if (ids != null && ids.Count == 1) target = ids[0];
                }
                if (string.IsNullOrEmpty(target))
                {
                    Log("[OAUTH] sign-in callback arrived but no client is waiting for it; dropped: callback details redacted");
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

                    string sentinelScript = PlatformPaths.Combine(baseDir, "dofus-network", "networkhealth", "sentinel.py");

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
                    int sentinelPort = NetworkSettings.SentinelPort;
                    if (_sentinelProcess != null && _sentinelProcess.HasExited)
                    {
                        if (IsSentinelResponding(sentinelPort))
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



        private static bool IsSentinelResponding(int port)

        {

            try

            {
                using (var handler = new System.Net.Http.HttpClientHandler { UseProxy = false })
                using (var client = new System.Net.Http.HttpClient(handler)
                       { Timeout = TimeSpan.FromMilliseconds(700) })
                using (var response = client.GetAsync(
                           "http://127.0.0.1:" + port.ToString() + "/health")
                       .GetAwaiter().GetResult())
                {
                    if (response.StatusCode != System.Net.HttpStatusCode.OK) return false;
                    string body = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
                    return Regex.IsMatch(body,
                        "\\\"service\\\"\\s*:\\s*\\\"dofus-sentinel-ai\\\"");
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
                    if (File.Exists(p))
                    {
                        if (!PlatformPaths.OpenInEditor(p))
                            MessageBox.Show("Could not launch an editor for:\n" + p, "Proxies Pool", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    }
                    else MessageBox.Show("proxies.txt not found.", "Proxies Pool", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                catch (Exception ex) { MessageBox.Show("Error opening proxies.txt: " + ex.Message); }
            });

            Color lblCol = Color.FromArgb(180, 185, 195);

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



            _grid = new SafeDataGridView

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

#if MAJORSILENCE_FORMS
            _grid.ColumnHeadersDefaultCellStyle.Font = SkiaSharp.SKTypeface.FromFamilyName("Segoe UI", SkiaSharp.SKFontStyle.Bold);
#else
            _grid.ColumnHeadersDefaultCellStyle.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
#endif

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

#if MAJORSILENCE_FORMS
            _rowMenu.Items.Add("Delete Selected Instance", null, delegate { OnDeleteSelectedClick(null, EventArgs.Empty); });
            _rowMenu.Items.Add("Delete ALL Instances...", null, delegate { PromptAndDeleteAllInstances(); });
#else
            _rowMenu.Items.Add("Delete Selected Instance", null, delegate { OnDeleteSelectedClick(null, EventArgs.Empty); }).ForeColor = ColRedText;
            _rowMenu.Items.Add("Delete ALL Instances...", null, delegate { PromptAndDeleteAllInstances(); }).ForeColor = ColRedText;
#endif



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

            _syncTimer = new WF.Timer { Interval = refreshMs > 0 ? refreshMs : 4000 };

            _syncTimer.Tick += OnSyncTimerTick;

            if (refreshMs > 0) _syncTimer.Start();

            // SafeUi drops work until the handle exists; force one rebuild
            // as soon as it is created so a cold-start refresh dispatched
            // pre-handle is retried immediately, not only on a later tick.
            HandleCreated += delegate { RefreshGrid(true); };



            RefreshDofusVersion(false);

        }



        private void RefreshDofusVersion(bool forceRefresh)

        {

            if (_lblVersionBadge != null)

            {

                _lblVersionBadge.Text = "⚡ Checking version...";

                _lblVersionBadge.ForeColor = ColAmberText;

            }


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



        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (_aiPanel != null && _aiPanel.HandleShortcut(keyData)) return true;
            return base.ProcessCmdKey(ref msg, keyData);
        }

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool UnregisterHotKey(IntPtr hWnd, int id);

        private static readonly int WM_HOTKEY = int.TryParse(Environment.GetEnvironmentVariable("DOFUS_WM_HOTKEY") ?? "", out var _wmh) && _wmh > 0 ? _wmh : 0x0312;
        private readonly Dictionary<int, string> _hotkeys = new Dictionary<int, string>();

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

        private void BuildPages()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            if (!File.Exists(Path.Combine(baseDir, "dofus-network", "run_autopilot.py")))
            {
                string repo = DofusFarm.Engine.RepoRootLocator.Resolve();
                if (!string.IsNullOrEmpty(repo) && File.Exists(Path.Combine(repo, "dofus-network", "run_autopilot.py")))
                    baseDir = repo;
            }

            _pageInstances = new Panel { Dock = DockStyle.Fill, BackColor = Color.FromArgb(16, 17, 22) };
            _pageInstances.Controls.Add(_grid);
            _pageInstances.Controls.Add(_toolbarPanel);

            _aiPanel = new AiPanel(baseDir, GetInstanceIdFromSlot, delegate { return _grid.Rows.Count; }, Log);
            _aiPanel.ClientIsOpen = delegate(string instanceId)
            {
                if (_webViewBackend == null) return true;
                var state = _webViewBackend.GetState(instanceId);
                if (state == ClientInstanceState.Starting
                    || state == ClientInstanceState.Running) return true;
                var form = _webViewBackend.GetForm(instanceId);
                return form != null && !form.IsDisposed;
            };
            _aiPanel.StartWhenClientReady = ArmInstanceStart;
            try { RegisterGlobalShortcuts(); } catch (Exception ex) { Log("[AI] shortcut registration failed: " + ex.Message); }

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
                try { _engine.StopAllProxies(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            }, ApplyRuntimeSettings);
            _pageShortcuts = new ShortcutsPage(baseDir, _aiPanel.Settings, delegate { _aiPanel.SaveSettings(); });

            try
            {
                NetworkSettings startupNet = NetworkSettings.For(baseDir);
                Log("[NET] egress: " + startupNet.Summary + "  |  relay " + startupNet.BasePort + "+slot  |  " +
                    (startupNet.FailClosed ? "fail closed" : "will fall back to direct"));
            }
            catch (Exception ex) { Log("[NET] Failed reading network settings: " + ex.Message); }
            _pageLogs = new LogsPage(PlatformPaths.AppDataRoot);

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

            _aiLive = new Label();
            _aiLive.Text = "AI idle";
            _aiLive.AutoSize = false;
            _aiLive.TextAlign = ContentAlignment.MiddleRight;
            _aiLive.Width = 360;
            _aiLive.Dock = DockStyle.Right;
            _aiLive.ForeColor = Color.FromArgb(148, 163, 184);
            _aiLive.Font = new Font("Consolas", 8.5f);
            _navPanel.Controls.Add(_aiLive);

            _aiLiveTimer = new WF.Timer();
            _aiLiveTimer.Interval = 1000;
            _aiLiveTimer.Tick += delegate { RefreshAiLive(); };
            _aiLiveTimer.Start();

            _netLive = new Label();
            _netLive.Text = "net ?";
            _netLive.AutoSize = false;
            _netLive.TextAlign = ContentAlignment.MiddleRight;
            _netLive.Width = 168;
            _netLive.Dock = DockStyle.Right;
            _netLive.ForeColor = Color.FromArgb(148, 163, 184);
            _netLive.Font = new Font("Consolas", 8.5f);
            _navPanel.Controls.Add(_netLive);

            _netLiveTimer = new WF.Timer();
            _netLiveTimer.Interval = 15000;
            _netLiveTimer.Tick += delegate { RefreshNetLive(); };
            _netLiveTimer.Start();
            RefreshNetLive();

            ShowPage(0);
        }

        private void PushAiState(string instanceId)
        {
            try
            {
                bool running = _aiPanel != null && _aiPanel.IsRunningFor(instanceId);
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

        private void RefreshAiLive()
        {
            try
            {
                if (_aiPanel == null || _aiLive == null || _aiLive.IsDisposed) return;

                bool aiStateChanged = false;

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

                if (_navButtons.Count > 1 && _navIndex != 1)
                {
                    _navButtons[1].ForeColor = running ? Color.FromArgb(74, 222, 128)
                                                       : Color.FromArgb(203, 213, 225);
                }
            }
            catch (Exception ex) { Trace.WriteLine("[MainForm] RefreshAiLive error: " + ex.Message); }
        }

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
                        string path = PlatformPaths.Combine(baseDir, "dofus-network", "data", "net_status.json");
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

        private static string NetDaemonGet(string path, int timeoutMs)
        {
            System.Net.HttpWebRequest req = (System.Net.HttpWebRequest)System.Net.WebRequest.Create(
                "http://127.0.0.1:" + NetDaemonPort.ToString() + path);
            req.Method = "GET";
            req.Timeout = timeoutMs;
            req.ReadWriteTimeout = timeoutMs;
            req.Proxy = null;
            req.KeepAlive = false;
            using (System.Net.WebResponse resp = req.GetResponse())
            using (Stream stream = resp.GetResponseStream())
            using (StreamReader reader = new StreamReader(stream, Encoding.UTF8))
                return reader.ReadToEnd();
        }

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

            _farmController.FocusInstance(inst, _webViewBackend, _engine);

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

                    bool aiOn = _aiPanel != null && inst != null
                                && _aiPanel.IsRunningFor(inst.Name);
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




            try

            {

                _emulatorBackend = new EmulatorBackend(_engine);

                _emulatorBackend.OnLog += Log;

                _emulatorBackend.OnStateChanged += delegate { SafeBeginInvoke(delegate { RefreshGrid(true); }); };



#if WINDOWS
                _webViewBackend = new WebView2Backend();
#else
                _webViewBackend = DofusFarm.LinuxProgram.SharedBackend ?? new LinuxWebViewBackend();
#endif

                _webViewBackend.OnLog += Log;

                _webViewBackend.OnStateChanged += delegate { SafeBeginInvoke(delegate { RefreshGrid(true); }); };

                _webViewBackend.OnAiRequest += delegate(string instId, string action)
                {
                    SafeBeginInvoke(delegate
                    {
                        Log("[AI] page request: " + action + " (" + instId + ")");
                        if (string.Equals(action, "start_auto", StringComparison.OrdinalIgnoreCase))
                        {
                            ShowPage(1);
                            _aiPanel.StartAuto(true);
                        }
                        else if (string.Equals(action, "start_one", StringComparison.OrdinalIgnoreCase))
                        {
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
                        PushAiState(instId);
                    });
                };

                _webViewBackend.Initialize();



                ProxySupervisor.Instance.Bind(_engine, Log);
                ProxySupervisor.Instance.OnActiveChanged += delegate(ProxyCandidate pick)
                {
                    SafeBeginInvoke(delegate
                    {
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

        private void AutoStartAi(string instanceName)
        {
            try
            {
                if (!RuntimeSettings.Current.AutoAi || _aiPanel == null) return;
                if (string.IsNullOrEmpty(instanceName)) return;
                if (!_aiPanel.AiEnabledFor(instanceName))
                {
                    Log("[AI] " + instanceName + ": AI is switched off for this instance; not starting");
                    return;
                }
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

        private void ArmInstanceStart(string instanceName)
        {
            if (_aiPanel == null || string.IsNullOrEmpty(instanceName)) return;
            if (_aiPanel.IsRunningFor(instanceName)) return;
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

            Directory.CreateDirectory(Path.GetDirectoryName(LogFilePath));

            _logWriter = new StreamWriter(new FileStream(LogFilePath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = false };

            if (resetBytes)

            {

                _logBytes = 0;

                return;

            }

            try { _logBytes = new FileInfo(LogFilePath).Length; } catch { _logBytes = 0; }

        }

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


            if (msg.IndexOf('\n') >= 0)

            {

                foreach (string part in msg.Split(new char[] { '\n' }, StringSplitOptions.RemoveEmptyEntries))

                    Log(part);

                return;

            }






            EnqueueLog(msg);



            if (IsDisposed || _isClosing || !IsHandleCreated) return;

            if (!msg.Contains("[GOVERNOR]") && !msg.Contains("[SECURITY]"))

            {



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



        private void EnqueueLog(string msg)

        {

            lock (_pendingLogLock)

            {

                LogController controller = _logController;

                if (controller != null)

                {

                    controller.Enqueue(msg);

                    return;

                }

                _pendingLogMessages.Enqueue(msg);

                while (_pendingLogMessages.Count > MaxPendingLogMessages)

                    _pendingLogMessages.Dequeue();

            }

        }



        private void FlushPendingLogMessages()

        {

            LogController controller = _logController;

            if (controller == null) return;

            lock (_pendingLogLock)

            {

                while (_pendingLogMessages.Count > 0)

                    controller.Enqueue(_pendingLogMessages.Dequeue());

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






            if (wrote && _logQueue.IsEmpty)



            {



                lock (_logFileLock)



                {



                    try { if (_logWriter != null) { _logWriter.Flush(); _logWritesSinceFlush = 0; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



                }



            }



        }



        private int GetSelectedRam() { return 0; }

        private int GetSelectedCores() { return 0; }









        private void ApplyHardwareDefaults(HardwareSpecs specs)

        {

            if (specs == null) return;

            int logical = Math.Max(1, specs.LogicalThreads);







        }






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

                    // Assigned inside the SafeInvoke delegate below, only after
                    // rows are built: pre-handle the dispatch is dropped, so
                    // burning the signature here would suppress every later
                    // timer tick for this state.



                    SafeInvoke(delegate

                    {

                        string selectedName = (_grid.SelectedRows.Count > 0 && _grid.SelectedRows[0].Tag is InstanceModel)

                            ? ((InstanceModel)_grid.SelectedRows[0].Tag).Name : null;



                        _grid.SuspendLayout();

                        try

                        {

#if WINDOWS
                            bool hostShared = _activeBackend is WebView2Backend;
#else
                            bool hostShared = _activeBackend is LinuxWebViewBackend || _webViewBackend != null;
#endif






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



                                    SetCellValue(row, 8, "AI");



                                    SetCellValue(row, 9, "Edit");



                                    SetCellValue(row, 10, "Clone");



                                    SetCellValue(row, 11, "Reset");



                                    SetCellValue(row, 12, "Delete");



                                }



                                else



                                {



                                    int rowIdx = _grid.Rows.Add(statusText, customName, inst.Name,



                                        ramText, coresText, deviceText, proxyDisplay, actionText,



                                        "AI", "Edit", "Clone", "Reset", "Delete");



                                    row = _grid.Rows[rowIdx];



#if MAJORSILENCE_FORMS
                                    row.Cells["CustomName"].Style.Font = SkiaSharp.SKTypeface.FromFamilyName("Segoe UI", SkiaSharp.SKFontStyle.Bold);
#else
                                    row.Cells["CustomName"].Style.Font = _customNameFont;
#endif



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

                            _lastStateSignature = newSig;

                        }

                        finally { _grid.ResumeLayout(); _grid.Invalidate(); }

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



#if WINDOWS
                    if (_activeBackend is WebView2Backend)
#else
                    if (true)
#endif

                    {

                        foreach (InstanceModel im in existingInsts)

                        {

                            if (_isClosing || !_isFarmLaunching) return;

                            if (_webViewBackend.GetState(im.Name) != ClientInstanceState.Running)

                            {

                                StartWebView2Instance(im, defaultRam, defaultCores,
                                    existingInsts.Count, existingInsts.IndexOf(im));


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

            _farmController.ApplyWindowLayout(tile, Log);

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



        private void PromptAndResetInstance(InstanceModel inst)

        {

            if (inst == null) return;

            string profileDir = WebView2ProfileDir(inst.Name);

            if (MessageBox.Show(string.Format(
                    "Reset instance '{0}' ({1})?\n\nThis stops it and permanently deletes its WebView2 profile:\n{2}\n\nIt then relaunches into a brand-new guest account. Nothing from the old profile is carried over.",
                    inst.CustomName ?? inst.Name, inst.Name, profileDir),

                "Reset Instance (fresh guest)", MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;



            if (!TryBeginOp(inst.Name)) return;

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



        private bool ResetInstanceProfile(InstanceModel inst)

        {

#if WINDOWS
            WebView2ClientForm form = _webViewBackend != null ? _webViewBackend.GetForm(inst.Name) as WebView2ClientForm : null;
            bool wvRunning = _webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;
            if (wvRunning || (form != null && !form.IsDisposed)) _webViewBackend.Stop(inst.Name);
            else if (inst.IsRunning) _engine.StopInstance(inst.Serial, inst.Name);
#else
            bool wvRunning = _webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running;
            if (wvRunning) _webViewBackend.Stop(inst.Name);
            else if (inst.IsRunning) _engine.StopInstance(inst.Serial, inst.Name);
#endif



#if WINDOWS
            if (form != null)
            {
                for (int i = 0; i < 200 && !form.IsDisposed; i++) Thread.Sleep(100);
            }
#endif

            if (_aiPanel != null)
            {
                if (!_aiPanel.StopInstance(inst.Name, "instance reset: client closed"))
                    Log(string.Format("[RESET] {0}: stop was not confirmed; checking loop status before touching the profile", inst.Name));
                if (!_aiPanel.WaitForLoopGone(inst.Name, 10000))
                {
                    Log(string.Format("[RESET] {0}: its loop is still active after the client closed; leaving the profile untouched and cancelling reset", inst.Name));
                    return false;
                }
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

                File.WriteAllText(Path.Combine(dir, "force_fresh_identity.flag"), "1");

            }

            catch (Exception ex)

            {

                Log(string.Format("[RESET] {0}: could not prepare the empty profile: {1}", inst.Name, ex.Message));

                return false;

            }

            ResetInstanceDeviceIdentity(inst.Name);

            Log(string.Format("[RESET] {0}: profile wiped ({1}); old guest identity and session are gone", inst.Name, dir));

            ResetInstanceAiState(inst.Name);

            return true;

        }



        private void ResetInstanceAiState(string slot)
        {
            if (string.IsNullOrEmpty(slot)) return;
            if (_aiPanel != null) _aiPanel.SetAiEnabled(slot, true);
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
                    Log(string.Format("[RESET] {0}: could not clear {1}: {2}",
                                      slot, Path.GetFileName(path), ex.Message));
                }
            }

            string[] learningDirs = new string[]
            {
                Path.Combine(NetworkSettings.AppDataRoot, "experience", slot),
                Path.Combine(NetworkSettings.AppDataRoot, "planning", slot),
            };
            foreach (string path in learningDirs)
            {
                try
                {
                    if (!Directory.Exists(path)) continue;
                    Directory.Delete(path, true);
                    Log("[RESET] " + slot + ": cleared " + Path.GetFileName(path));
                }
                catch (Exception ex)
                {
                    Log(string.Format("[RESET] {0}: could not clear {1}: {2}",
                                      slot, Path.GetFileName(path), ex.Message));
                }
            }
        }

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
                Log(string.Format("🎲 Random proxy assigned to {0}: {1}", inst.Name, ProxyCandidate.RedactUrl(rnd)));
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

#if WINDOWS
                    if (_activeBackend is WebView2Backend || (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running))
#else
                    if (_webViewBackend != null && _webViewBackend.GetState(inst.Name) == ClientInstanceState.Running)
#endif

                    {

                        _webViewBackend.Focus(inst.Name);

                    }

                    else if (inst.IsRunning)

                    {

                        _engine.FocusInstance(inst.Port);

                    }

                    break;

                case "Ai":

                {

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

#if WINDOWS
                            if (_activeBackend is WebView2Backend)
#else
                            if (true)
#endif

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







        private bool WireWebView2LocalProxy(ClientLaunchOptions opts, InstanceModel inst)

        {

            try

            {

                NetworkSettings net = NetworkSettings.For(_engine.AppBaseDir);
                int slot = Math.Max(0, (inst.Port - NetworkSettings.AdbBasePort) / 2), localProxyPort = net.BasePort + slot;
                DeviceProfile profile = _engine.GetInstancePhoneModel(inst.Name);

                bool manualLogin = false;
                try
                {
                    manualLogin = System.IO.File.Exists(
                        System.IO.Path.Combine(_engine.AppBaseDir, "manual-login.flag"));
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                bool freshIdentity = false;
                try
                {
                    freshIdentity = System.IO.File.Exists(
                        System.IO.Path.Combine(WebView2ProfileDir(inst.Name), "force_fresh_identity.flag"));
                }
                catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                System.Collections.Generic.KeyValuePair<string, string>? acc = null;
                if (!manualLogin && !freshIdentity) acc = FarmEngine.GetAccountForSlot(slot);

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

                        inst.Name, localProxyPort, string.IsNullOrEmpty(upstream)
                            ? "DIRECT (proxies.txt empty)" : ProxyCandidate.RedactUrl(upstream)));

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
                    Log(string.Format("WebView2 {0}: configured account assigned", inst.Name));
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



            try { _logController.Stop(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }



            base.OnFormClosed(e);



        }

        private static void ExitAfterShutdown()
        {
            try { Environment.Exit(0); }
            catch (Exception ex)
            {
                Debug.WriteLine("[WARN] Exiting after shutdown failed: " + ex.GetType().Name);
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)

        {
            try { UnregisterGlobalShortcuts(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            try { if (_aiLiveTimer != null) { _aiLiveTimer.Stop(); _aiLiveTimer.Dispose(); _aiLiveTimer = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }
            try { if (_netLiveTimer != null) { _netLiveTimer.Stop(); _netLiveTimer.Dispose(); _netLiveTimer = null; } } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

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

                try { base.OnFormClosing(e); }
                catch (Exception ex)
                {
                    Debug.WriteLine("[WARN] Closing the main form failed: " + ex.GetType().Name);
                    ExitAfterShutdown();
                }

                return;

            }



            if (_syncTimer != null) { try { _syncTimer.Stop(); _syncTimer.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _syncTimer = null; }

            if (_engine != null) _engine.OnLog -= Log;

            if (_watchdog != null) { _watchdog.OnLog -= Log; _watchdog.Stop(); }

            try { ProxySupervisor.Instance.Stop(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

            if (_governor != null) { _governor.OnLog -= Log; _governor.Stop(); }

            if (_agentBridge != null) { try { _agentBridge.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _agentBridge = null; }

            if (_webViewBackend != null) { try { _webViewBackend.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }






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

                    try
                    {
                        UiDispatcher.Instance.Post("form-close", delegate
                        {
                            try { Close(); }
                            catch (Exception ex)
                            {
                                Debug.WriteLine("[WARN] Closing the main form failed: " + ex.GetType().Name);
                                ExitAfterShutdown();
                            }
                        });
                    }
                    catch (Exception ex)
                    {
                        Debug.WriteLine("[WARN] Scheduling form closure failed: " + ex.GetType().Name);
                        ExitAfterShutdown();
                    }
                    try { new System.Threading.Timer(delegate { ExitAfterShutdown(); }, null, 8000, System.Threading.Timeout.Infinite); }
                    catch (Exception ex)
                    {
                        Debug.WriteLine("[WARN] Scheduling the shutdown timeout failed: " + ex.GetType().Name);
                    }

                }

            });

            base.OnFormClosing(e);

        }



        protected override void Dispose(bool disposing)

        {

            if (disposing)

            {

                _isClosing = true;

                try { ProxySupervisor.Instance.Stop(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); }

                if (_agentBridge != null) { try { _agentBridge.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _agentBridge = null; }

                if (_webViewBackend != null) { try { _webViewBackend.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _webViewBackend = null; }

                if (_cellBadgeFont != null) { try { _cellBadgeFont.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _cellBadgeFont = null; }

                if (_customNameFont != null) { try { _customNameFont.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } _customNameFont = null; }

                if (Icon != null) { try { Icon.Dispose(); } catch (Exception ex) { Debug.WriteLine("[WARN] mainform: " + ex.Message); } }

            }

            base.Dispose(disposing);

        }

    }
}
