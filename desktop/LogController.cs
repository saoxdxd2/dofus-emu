using System;
using System.Collections.Concurrent;
using System.IO;
using System.Text;
using System.Threading;

namespace DofusFarm.UI
{
    /// <summary>
    /// The app's append-only log writer.
    ///
    /// Extracted from MainForm so the form owns only the view-level status
    /// pill while the disk rotation, buffering and background drain live here.
    /// No UI controls are touched; callers enqueue text and the writer drains it
    /// to a single rotating file on a dedicated background thread.
    /// </summary>
    public sealed class LogController
    {
        private static readonly string LogFilePath = Path.Combine(PlatformPaths.AppDataRoot, "DofusFarm.log");

        private static readonly long LogMaxBytes = long.TryParse(Environment.GetEnvironmentVariable("DOFUS_LOG_MAX_BYTES") ?? "", out var _lmb) && _lmb > 0 ? _lmb : (64L * 1024 * 1024);

        private readonly object _logFileLock = new object();

        private readonly ConcurrentQueue<string> _logQueue = new ConcurrentQueue<string>();

        private readonly AutoResetEvent _logSignal = new AutoResetEvent(false);

        private Thread _logWorker;

        private volatile bool _logWorkerStop = true;

        private StreamWriter _logWriter;

        private int _logWritesSinceFlush;

        private long _logBytes;

        /// <summary>Start the background drain thread. Idempotent.</summary>
        public void Start()
        {
            if (_logWorker != null) return;

            _logWorkerStop = false;

            var thread = new Thread(LogWriterLoop)
            {
                IsBackground = true,
                Name = "DofusFarm log writer",
            };

            _logWorker = thread;
            thread.Start();
        }

        /// <summary>Drain, flush, stop. Idempotent; call once the window is closed.</summary>
        public void Stop()
        {
            Thread thread = _logWorker;
            if (thread == null) return;

            _logWorkerStop = true;
            Signal();

            try { thread.Join(2000); } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }

            lock (_logFileLock)
            {
                try { if (_logWriter != null) { _logWriter.Flush(); _logWriter.Dispose(); _logWriter = null; } } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }
            }

            _logWorker = null;
        }

        /// <summary>Queue a line for writing. Safe from any thread.</summary>
        public void Enqueue(string msg)
        {
            if (_logWorkerStop) return;
            _logQueue.Enqueue(msg);
            Signal();
        }

        /// <summary>Flush the writer when the current burst is over.</summary>
        public void Flush()
        {
            Signal();
            lock (_logFileLock)
            {
                try { if (_logWriter != null) { _logWriter.Flush(); } } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }
            }
        }

        private void Signal()
        {
            try { _logSignal.Set(); } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }
        }

        private void LogWriterLoop()
        {
            while (true)
            {
                try { _logSignal.WaitOne(1000); } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }

                DrainQueue();

                if (_logWorkerStop && _logQueue.IsEmpty) return;
            }
        }

        private void DrainQueue()
        {
            string line;
            bool wrote = false;

            while (_logQueue.TryDequeue(out line))
            {
                try
                {
                    lock (_logFileLock)
                    {
                        if (_logWriter == null) OpenLocked(false);

                        if (_logBytes >= LogMaxBytes)
                        {
                            RotateLocked();
                            OpenLocked(true);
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
                    try { if (_logWriter != null) { _logWriter.Dispose(); _logWriter = null; } } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }
                }
            }

            if (wrote && _logQueue.IsEmpty)
            {
                lock (_logFileLock)
                {
                    try { if (_logWriter != null) { _logWriter.Flush(); } } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }
                }
            }
        }

        private void OpenLocked(bool resetBytes)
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

        private void RotateLocked()
        {
            try { if (_logWriter != null) { _logWriter.Flush(); _logWriter.Dispose(); } } catch (Exception ex) { DebugWrite("[WARN] logcontroller: " + ex.Message); }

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
            catch (Exception ex) { TraceWrite("[MainForm] RotateLogFile error: " + ex.Message); }
        }

        private static void DebugWrite(string text) { System.Diagnostics.Debug.WriteLine(text); }

        private static void TraceWrite(string text) { System.Diagnostics.Trace.WriteLine(text); }
    }
}
