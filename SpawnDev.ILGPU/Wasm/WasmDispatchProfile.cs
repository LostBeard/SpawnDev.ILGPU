using System.Diagnostics;

namespace SpawnDev.ILGPU.Wasm
{
    /// <summary>
    /// Opt-in phase timing of Wasm kernel dispatch (diagnostic; default off, zero cost when off).
    /// Splits a dispatch into: prepare (argument/memory setup after the previous dispatch finished), worker
    /// script build, worker acquire, posting to workers, and waiting for them. Added 2026-09-28 to find where a
    /// ~2 ms per-launch cost goes for a 32-element kernel (BackendTestBase.LaunchCost).
    /// </summary>
    public static class WasmDispatchProfile
    {
        /// <summary>Turn the timing on.</summary>
        public static bool Enabled;
        /// <summary>Dispatches timed since the last <see cref="Reset"/>.</summary>
        public static long Dispatches;
        /// <summary>Total workers used across those dispatches.</summary>
        public static long WorkersUsed;
        /// <summary>Total characters of worker script built across those dispatches.</summary>
        public static long ScriptChars;
        internal static long PrepareTicks, ScriptTicks, AcquireTicks, PostTicks, WaitTicks, CopyInTicks, CopyOutTicks, TotalTicks;
        // Pipelined dispatches: host time handling a worker's answer, and the worker's own time per dispatch
        // (zero + copy-in + kernel + copy-out, reported by the worker).
        internal static long ResponseTicks, PipelinedAnswers;
        // Host prepare split: the launcher before RunKernelAsync, the argument walk, and the flat-argument build.
        internal static long LaunchTicks, ArgsTicks, FlatTicks;
        // The part of ArgsTicks spent while the dispatches before it were still running
        internal static long ArgsAheadTicks;
        // Residency inside prepare: the layout (homes plan, or keep-in-place), committing homes, and finding held ranges in place
        internal static long LayoutTicks, CommitTicks, BeginTicks;
        // Deferred copy-outs (WasmResidency.WriteBack), wherever they run: most inside "held ranges", some in homes commit and pipeline starts
        internal static long WriteBackTicks, WriteBackBytes;
        internal static double WorkerMs;
        // Serialized dispatches: host time handling each worker's answer, and each worker's kernel loop (flat kernels report it)
        internal static long SerialHandlerTicks, SerialAnswers;
        internal static double SerialKernelMs;
        /// <summary>Bytes the serialized path copied into the linear memory (diagnostic).</summary>
        public static long CopyInBytes;

        internal static long Add(ref long bucket, long since)
        {
            long now = Stopwatch.GetTimestamp();
            bucket += now - since;
            return now;
        }

        /// <summary>Zero all counters.</summary>
        public static void Reset()
        {
            Dispatches = WorkersUsed = ScriptChars = 0;
            PrepareTicks = ScriptTicks = AcquireTicks = PostTicks = WaitTicks = CopyInTicks = CopyOutTicks = TotalTicks = 0;
            ResponseTicks = PipelinedAnswers = 0; WorkerMs = 0;
            LaunchTicks = ArgsTicks = ArgsAheadTicks = FlatTicks = 0;
            LayoutTicks = CommitTicks = BeginTicks = 0;
            WriteBackTicks = WriteBackBytes = 0;
            SerialHandlerTicks = SerialAnswers = 0; SerialKernelMs = 0; CopyInBytes = 0;
        }

        /// <summary>Per-dispatch averages in milliseconds.</summary>
        public static string Summary()
        {
            if (Dispatches == 0) return "no dispatches";
            double Ms(long t) => t * 1000.0 / Stopwatch.Frequency / Dispatches;
            return $"{Dispatches} dispatches, per dispatch: TOTAL {Ms(TotalTicks):F3} ms = prepare {Ms(PrepareTicks):F3} (of which args {Ms(ArgsTicks):F3}, {Ms(ArgsAheadTicks):F3} of it during the dispatch before, flat args {Ms(FlatTicks):F3}, copy-in {Ms(CopyInTicks):F3}, layout {Ms(LayoutTicks):F3}, homes commit {Ms(CommitTicks):F3}, held ranges {Ms(BeginTicks):F3}; write-backs anywhere {Ms(WriteBackTicks):F3} ms, {WriteBackBytes / Dispatches} bytes), launcher {Ms(LaunchTicks):F3}, script {Ms(ScriptTicks):F3} ms " +
                   $"({ScriptChars / Dispatches} chars), acquire {Ms(AcquireTicks):F3} ms, post {Ms(PostTicks):F3} ms, " +
                   $"wait {Ms(WaitTicks):F3} ms, copy-out {Ms(CopyOutTicks):F3} ms, workers {(double)WorkersUsed / Dispatches:F1}" +
                   (PipelinedAnswers > 0
                       ? $"; pipelined answers {PipelinedAnswers}: host handling {ResponseTicks * 1000.0 / Stopwatch.Frequency / PipelinedAnswers:F3} ms, worker {WorkerMs / PipelinedAnswers:F3} ms each"
                       : "") +
                   (SerialAnswers > 0
                       ? $"; serialized answers {SerialAnswers}: host handling {SerialHandlerTicks * 1000.0 / Stopwatch.Frequency / SerialAnswers:F3} ms each, kernel loop {SerialKernelMs / SerialAnswers:F3} ms a worker"
                       : "");
        }
    }
}
