// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2022-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityKernel.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.Velocity;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Reflection;
using System.Runtime;

namespace ILGPU.Runtime.Velocity
{
    /// <summary>
    /// Represents a single Velocity kernel.
    /// </summary>
    public sealed class VelocityKernel : Kernel
    {
        #region Static

        /// <summary>
        /// Represents the <see cref="VelocityAccelerator"/> property getter.
        /// </summary>
        internal static readonly MethodInfo GetVelocityAccelerator =
            typeof(VelocityKernel).GetProperty(
                    nameof(VelocityAccelerator),
                    BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
                .AsNotNull()
                .GetGetMethod(true)
                .AsNotNull();

        /// <summary>
        /// Represents the <see cref="KernelEntryPoint"/> property getter.
        /// </summary>
        internal static readonly MethodInfo GetKernelExecutionDelegate =
            typeof(VelocityKernel).GetProperty(
                nameof(KernelEntryPoint),
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
            .AsNotNull()
            .GetGetMethod(true)
            .AsNotNull();

        /// <summary>
        /// Represents the <see cref="ShouldLaunchOnHost"/> method.
        /// </summary>
        internal static readonly MethodInfo ShouldLaunchOnHostMethod =
            typeof(VelocityKernel).GetMethod(
                nameof(ShouldLaunchOnHost),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .AsNotNull();

        /// <summary>
        /// Represents the <see cref="LaunchOnHost"/> method.
        /// </summary>
        internal static readonly MethodInfo LaunchOnHostMethod =
            typeof(VelocityKernel).GetMethod(
                nameof(LaunchOnHost),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .AsNotNull();

        #endregion

        #region Instance

        /// <summary>
        /// True when this kernel may run through the host path at all: no group synchronization and no shared memory
        /// (the host accelerator runs every launch of it on its own threads, group after group).
        /// </summary>
        private readonly bool hostEligible;

        /// <summary>
        /// The same kernel loaded on <see cref="VelocityAccelerator"/>'s host (IL backend) accelerator, once a small
        /// launch needed it; null before that or when it could not be loaded.
        /// </summary>
        private Kernel? hostKernel;

        /// <summary>
        /// 0 = not tried, 1 = loaded, -1 = could not be loaded (the Velocity path is used).
        /// </summary>
        private int hostKernelState;

        /// <summary>
        /// Loads a compiled kernel into the given Cuda context as kernel program.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="kernel">The source kernel.</param>
        /// <param name="launcher">The launcher method for the given kernel.</param>
        internal VelocityKernel(
            VelocityAccelerator accelerator,
            VelocityCompiledKernel kernel,
            MethodInfo launcher)
            : base(accelerator, kernel, launcher)
        {
            KernelEntryPoint = kernel.CreateKernelEntryPoint();
            hostEligible = !kernel.UsesGroupSynchronization && !kernel.UsesWarpBarriers && !kernel.MayThrow && !kernel.HasOwnFunctions && !kernel.EntryPoint.SharedMemory.HasSharedMemory;
            callsFunctions = kernel.CallsFunctions;
            CustomGroupSize = 0;
        }

        /// <summary>
        /// The custom group size the kernel was loaded with (0 = automatic or explicitly grouped).
        /// </summary>
        internal int CustomGroupSize { get; set; }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated Velocity runtime.
        /// </summary>
        public VelocityAccelerator VelocityAccelerator =>
            Accelerator.AsNotNullCast<VelocityAccelerator>();

        /// <summary>
        /// The main kernel entry point function to be called from each velocity
        /// multiprocessor during execution.
        /// </summary>
        internal VelocityEntryPointHandler KernelEntryPoint { get; }

        #endregion

        #region Work on the calling thread

        // Velocity's kernels run on worker threads with a large stack, as the frame of a big kernel can be larger than the whole
        // stack of a thread. Most frames are small, and a launch that only waits for a worker to wake up costs 5 to 10 us. So
        // the first launch of a kernel measures its frame, on a worker, and when it is small the calling thread works, too.

        /// <summary>
        /// The largest frame for the calling thread. TryEnsureSufficientExecutionStack promises 128 KB (64 KB in a 32-bit
        /// process), and the methods that a kernel calls for single operations need some of it.
        /// </summary>
        private static readonly int MaxCallerFrameBytes = nint.Size == 8 ? 64 << 10 : 16 << 10;

        private readonly bool callsFunctions;

        /// <summary>
        /// The bytes that the kernel needs on the stack for its own frame, or 0 before it has run (a diagnostic).
        /// </summary>
        public int FrameBytes { get; internal set; }

        /// <summary>
        /// True if the calling thread of a launch may run a part of it.
        /// </summary>
        internal bool MayRunOnCaller => FrameBytes > 0 && FrameBytes <= MaxCallerFrameBytes && !callsFunctions;

        /// <summary>
        /// What one thread of the kernel takes when the calling thread works alone, in ticks. 0: not known yet.
        /// </summary>
        internal double TicksPerThread { get; private set; }

        /// <summary>After so many launches with workers one begins alone, to measure what that takes.</summary>
        private const int LaunchesPerProbe = 32;

        private int launchesWithWorkers;

        /// <summary>
        /// What a launch would take on the calling thread alone, in ticks. 0: a launch that finds that out.
        /// </summary>
        internal double GetExpectedTicks(long threads) =>
            launchesWithWorkers < LaunchesPerProbe ? TicksPerThread * threads : 0.0;

        /// <summary>
        /// Notes the time that the calling thread took for a number of threads.
        /// </summary>
        /// <remarks>
        /// Alone: a shorter time brings the number halfway down, because the same kernel can have much to do in one launch and little
        /// in the next, a longer one up, but to four times at most, because the system can interrupt a launch. Too low a number costs
        /// little: workers join a launch that takes longer. Beside workers a few threads take up to ten times as long, because all of
        /// them write to the same places: such a time is only the most that it can be. Taken for more, it kept launches of 72
        /// threads on the workers, 1.3 us instead of 0.6.
        /// </remarks>
        internal void NoteTime(long ticks, long threads, bool alone)
        {
            double now = (double)ticks / Math.Max(1L, threads), known = TicksPerThread;
            if (alone)
            {
                launchesWithWorkers = 0;
                TicksPerThread = known <= 0.0
                    ? now
                    : now > known ? Math.Min(now, 4 * known) : 0.5 * (now + known);
                return;
            }
            if (known > 0.0 && now < known)
                TicksPerThread = now;
        }

        /// <summary>
        /// Notes a launch that the workers began.
        /// </summary>
        internal void NoteWorkers() => ++launchesWithWorkers;

        #endregion

        #region Host launch

        /// <summary>
        /// True when a launch of <paramref name="config"/> threads runs through the host path: Velocity executes each IR
        /// operation as a call into a warp-type helper with lane masks, which for a launch of a few threads running long
        /// serial loops costs ~60x the IL backend's direct execution of the same kernel (measured 2026-11-09: 402.6 vs
        /// 6.7 ns per iteration of a one-thread bool-decoder loop; SpawnDev.Codecs' VP9 parse 1,105 vs 3.4 ms per frame).
        /// </summary>
        internal bool ShouldLaunchOnHost(KernelConfig config)
        {
            pendingStart = 0;
            trialRequested = false;
            trialIsProbe = false;
            withoutHostStart = 0;
            currentTrial = null;
            int maxThreads = VelocityAccelerator.HostLaunchMaxThreads;
            if (maxThreads <= 0 || !hostEligible || hostKernelState < 0)
                return false;
            if (config.Size <= maxThreads)
                return true;
            if (!VelocityAccelerator.AdaptiveHostLaunches)
                return false;
            if (hostKernelState == 0 && secondsWithoutHost < VelocityAccelerator.HostKernelThreshold)
            {
                // Not worth it yet to compile the kernel for the host. LaunchOnHost prepares a probe, then Velocity goes on
                withoutHostStart = Stopwatch.GetTimestamp();
                compilingBefore = JitInfo.GetCompilationTime(currentThread: false).Ticks;
                trialRequested = trialIsProbe = CanDivide(config, out trialBlock);
                return trialRequested;
            }
            bool onHost = ChooseWidePath(config.Size);
            // while the choice is open, every launch begins with a trial: LaunchOnHost prepares it, then Velocity goes on
            trialRequested = wideDecision == 0 && CanDivide(config, out trialBlock);
            pendingIsWhole = !trialRequested;
            trialRestOnHost = onHost;
            return onHost || trialRequested;
        }

        #region Adaptive path choice for wide launches

        // A wide launch of a kernel without group synchronization or shared memory can run either way: Velocity's vectorized
        // code (right for uniform, arithmetic-heavy kernels) or the kernel's own IL on the host accelerator (right for
        // branchy, serial per-thread code: SpawnDev.Codecs' VP9 reconstruction, one thread per 4x4 unit, 51.2 vs 7.6 ms per
        // frame on Vector256, 2026-11-10). Neither wins everywhere, so each kernel measures both: after one warm-up launch per
        // path (compilation, JIT, the host kernel's load), it alternates SamplesPerPath timed launches per path, normalized
        // per thread, and runs on the host only when the host's median is HostMargin times faster. (A first attempt with ONE
        // sample per path picked the wrong path on noise.) It measures again after RecheckAfter wide launches, and after twice as
        // many each time the choice was the same; the first time earlier, because .NET runs the host's method unoptimized at first,
        // and all launches that made the first choice may have been over before it was optimized.
        // A choice for the host holds for launches of up to HostSizeMargin times the threads it was measured with. Few threads are
        // done on the host before Velocity's workers are awake, so 72 threads chose the host, and the next 1,485 launches of
        // 1,536 threads took 10 us there instead of 2.3 on Velocity (12-28). The other way round it costs little: Velocity
        // runs a short launch on the calling thread alone.

        private const int SamplesPerPath = 3;
        private const double HostMargin = 1.25;
        private const int RecheckAfter = 1024;
        private const int MaxRecheckAfter = 16384;
        private const int FirstRecheckAfter = 64;
        private const double FirstRecheckSeconds = 0.5;
        private const int HostSizeMargin = 4;

        /// <summary>0 = measuring, 1 = wide launches on the host, 2 = wide launches on Velocity.</summary>
        private int wideDecision;
        private int wideLaunchesSinceDecision;
        private int lastDecision;
        private int recheckAfter = RecheckAfter;
        private long firstDecisionTime;
        private int measureStep;
        /// <summary>The threads of the largest launch since the measuring began.</summary>
        private long measuredSize;
        /// <summary>The threads of the largest launch that the choice for the host holds for.</summary>
        private long hostUpTo;
        private readonly double[] hostSamples = new double[SamplesPerPath];
        private readonly double[] velocitySamples = new double[SamplesPerPath];
        private long pendingStart;
        private bool pendingOnHost;
        private long pendingSize;
        /// <summary>True for a launch without a trial, which runs to its end on the path it tries.</summary>
        private bool pendingIsWhole;
        /// <summary>What a thread took in the last whole launch on Velocity while measuring, in ticks.</summary>
        private double lastWholeVelocity;

        /// <summary>
        /// Where wide launches of this kernel run: null while measuring, true on the host, false on Velocity (a
        /// diagnostic; see <see cref="VelocityAccelerator.AdaptiveHostLaunches"/>).
        /// </summary>
        public bool? WideLaunchesOnHost => wideDecision switch { 1 => true, 2 => false, _ => null };

        private bool ChooseWidePath(long size)
        {
            lock (hostSamples)
            {
                if (wideDecision != 0)
                {
                    ++wideLaunchesSinceDecision;
                    bool isFirst = firstDecisionTime != 0 && wideLaunchesSinceDecision >= FirstRecheckAfter &&
                        Stopwatch.GetElapsedTime(firstDecisionTime).TotalSeconds >= FirstRecheckSeconds;
                    bool isLarger = wideDecision == 1 && size > hostUpTo;
                    if (!isFirst && !isLarger && wideLaunchesSinceDecision < recheckAfter)
                        return wideDecision == 1;
                    // measure again: the data (and so the better path) can change over a kernel's life
                    // (for a larger launch that can be before the host's method is optimized: the first choice is still to be checked)
                    if (!isLarger)
                        firstDecisionTime = 0;
                    wideDecision = 0;
                    measuredSize = 0;
                    measureStep = 2; // both paths are warm
                    pairedHost = pairedVelocity = 0;
                }
                measuredSize = Math.Max(measuredSize, size);
                // steps 0 and 1: one untimed warm-up launch per path; then pairs of timed launches
                bool onHost = (measureStep & 1) == 1;
                pendingOnHost = onHost;
                if (measureStep >= 2)
                {
                    pendingStart = Stopwatch.GetTimestamp();
                    pendingSize = size;
                }
                measureStep++;
                return onHost;
            }
        }

        /// <summary>Makes the choice, with the lock held.</summary>
        private void Decide(bool onHost)
        {
            wideDecision = onHost ? 1 : 2;
            wideLaunchesSinceDecision = 0;
            hostUpTo = onHost ? Math.Max(hostUpTo, HostSizeMargin * measuredSize) : 0;
            if (lastDecision == 0)
                firstDecisionTime = Stopwatch.GetTimestamp();
            else
                recheckAfter = lastDecision == wideDecision ? Math.Min(MaxRecheckAfter, 2 * recheckAfter) : RecheckAfter;
            lastDecision = wideDecision;
        }

        // A trial. The measured launches above run to their end on the path they try. For a kernel that Velocity executes a
        // hundred times slower than the host that can take half a minute (SpawnDev.Codecs' LZ4 Lz4ParseKernels.StepKernel, 256 threads
        // of very different length in one long state machine loop: 15.3 s on Velocity, 0.1 s on the host, 2026-12-24). So
        // every launch while the choice is open starts with a trial, whatever path it is to measure: of its first four blocks of
        // threads (a block = a group, at least a warp) the host runs the first and the last, Velocity the two between, each on one
        // processor. In this order work that grows along the threads, or that every second block has, falls to both alike (host,
        // Velocity, host did not do that: a kernel with work in one thread of eight, on a warp of four, gave Velocity an empty
        // block and the host two full ones). Would the rest of the launch take long on Velocity, and is it slower by TrialRestMargin, the host runs the
        // rest of this launch, and the measuring goes on: four blocks are too few to choose for good on a small difference.
        // Is it slower by TrialMargin, the choice is made, for all launches after this one, too.
        //
        // The other way round, a launch that is to measure the host does not have to run on it to its end: matrix kernels of
        // SpawnDev.ILGPU.ML are a hundred times slower there, and the trials made the first prompt of a chat model three times
        // slower (12-28). Would the host take longer for the rest than Velocity, it gets a slice that costs little
        // (SliceSeconds, or SliceShare of what Velocity needs), and Velocity runs the others. No choice is made for good at this
        // point: the host's method is not optimized yet in a kernel's first launches, and the slices are what warms it up.
        //
        // The trials have a second use. Each measured launch runs on one path only, so the medians compare different launches,
        // and a kernel that works in rounds can give one path the full ones and the other the empty ones (the LZ4 compressor's
        // MiddleKernel: 0.9 ticks per thread on the host, 197,423 on Velocity). A trial has both paths in the same launch. So
        // when the trials took long enough to say something, and say the opposite of the medians, they win.

        // To measure the host, the kernel has to be compiled for it, which takes some milliseconds: most of what the trials cost the
        // first prompt of a chat model (24 kernels: 100 of 123 ms). So a kernel first has to have used some time on Velocity
        // (VelocityAccelerator.HostKernelAfterSeconds), after which the compilation is a small part. Until then a launch begins
        // with a probe: Velocity's two blocks of a trial. Would the rest of this launch take long (TrialMinRestSeconds), the
        // kernel is compiled for the host at once, and the probe becomes a trial.

        /// <summary>What the launches took before the kernel was compiled for the host, in seconds.</summary>
        private double secondsWithoutHost;
        [ThreadStatic]
        private static long withoutHostStart;
        [ThreadStatic]
        private static long compilingBefore;
        [ThreadStatic]
        private static bool trialIsProbe;

        /// <summary>How many times slower than the host Velocity's block has to be for the choice.</summary>
        private const double TrialMargin = 4.0;
        /// <summary>How many times slower it has to be for the host to run the rest of this one launch.</summary>
        private const double TrialRestMargin = 1.5;
        /// <summary>What Velocity's block has to take at least (below that it says little).</summary>
        private const double TrialMinSeconds = 0.002;
        /// <summary>What the rest of the launch would have to take on Velocity at least (below that the measuring is cheap).</summary>
        private const double TrialMinRestSeconds = 0.05;
        /// <summary>What a launch that measures a slower host may cost more, in seconds, ...</summary>
        private const double SliceSeconds = 0.001;
        /// <summary>... or as a part of the time that Velocity needs.</summary>
        private const double SliceShare = 0.25;

        /// <summary>The blocks of threads of a trial: host, Velocity, Velocity, host.</summary>
        internal const int TrialBlocks = 4;

        /// <summary>One launch that tries both paths.</summary>
        internal sealed class Trial
        {
            /// <summary>The launch, for the host.</summary>
            public object Dimension = null!;
            /// <summary>The arguments of the launch, for the host.</summary>
            public object[] Arguments = null!;
            /// <summary>Threads in each of the four blocks.</summary>
            public int Block;
            /// <summary>True if the host has not run its blocks: it does only if the launch is a long one.</summary>
            public bool IsProbe;
            /// <summary>True if this launch measures the host: the host runs the rest, whatever the trial says.</summary>
            public bool RestOnHost;
            /// <summary>What the host needed for its two blocks together.</summary>
            public double HostSeconds;
            /// <summary>What Velocity needed for its two blocks together.</summary>
            public double VelocitySeconds;
        }

        /// <summary>Between ShouldLaunchOnHost and LaunchOnHost of one launch (launches can come from several threads).</summary>
        [ThreadStatic]
        private static bool trialRequested;
        [ThreadStatic]
        private static int trialBlock;
        [ThreadStatic]
        private static bool trialRestOnHost;
        /// <summary>Between LaunchOnHost and Velocity's Run of one launch.</summary>
        [ThreadStatic]
        private static Trial? currentTrial;

        /// <summary>What a block took in all trials since the measuring began, on the host and on Velocity, in seconds.</summary>
        private double pairedHost, pairedVelocity;

        /// <summary>
        /// True if a trial inside one launch made the choice (a diagnostic).
        /// </summary>
        public bool ChosenByTrial { get; private set; }

        /// <summary>
        /// The number of launches that began with a trial of both paths, and what a block took in all of them since the
        /// measuring began, in seconds (a diagnostic).
        /// </summary>
        public (int Count, double HostSeconds, double VelocitySeconds) Trials
        {
            get { lock (hostSamples) return (trialCount, pairedHost, pairedVelocity); }
        }
        private int trialCount;

        /// <summary>
        /// True if a launch can be divided into blocks: one dimension (thread i is the same thread on both paths), and more than
        /// a few blocks.
        /// </summary>
        private bool CanDivide(in KernelConfig config, out int block)
        {
            int warp = VelocityAccelerator.WarpSize;
            // an implicitly grouped kernel has a group size of 1 here, and Velocity runs it in groups of a warp (or of the
            // size it was loaded with)
            int group = Math.Max(config.GroupDim.Size, Math.Max(1, CustomGroupSize));
            block = IntrinsicMath.DivRoundUp(warp, group) * group;
            return config.GridDim.Y * config.GridDim.Z == 1 && config.GroupDim.Y * config.GroupDim.Z == 1 &&
                config.Size >= 8L * block;
        }

        /// <summary>Runs the host's blocks. Returns null when the host cannot run a part of a launch.</summary>
        private Trial? BeginTrial(Kernel host, object dimension, object[] args, int block)
        {
            if (host.Accelerator is not CPU.CPUAccelerator cpu || !cpu.CanLaunchPart(host))
                return null;
            var trial = new Trial { Dimension = dimension, Arguments = args, Block = block };
            RunHostBlocks(trial);
            return trial;
        }

        private void RunHostBlocks(Trial trial)
        {
            int block = trial.Block;
            long compiling = JitInfo.GetCompilationTime(currentThread: true).Ticks;
            long start = Stopwatch.GetTimestamp();
            LaunchPartOnHost(trial, 0, block);
            LaunchPartOnHost(trial, 3 * block, 4 * block);
            trial.HostSeconds = Stopwatch.GetElapsedTime(start).TotalSeconds -
                (JitInfo.GetCompilationTime(currentThread: true).Ticks - compiling) / (double)TimeSpan.TicksPerSecond;
        }

        /// <summary>
        /// Decides a probe, after Velocity's two blocks: true if the rest would take long, and the host has run its blocks, so
        /// that it is a trial now. False: Velocity runs all threads of the launch.
        /// </summary>
        internal bool MakeTrial(Trial probe, int numThreads)
        {
            double velocity = Math.Max(0.0, probe.VelocitySeconds) / 2;
            int rest = Math.Max(0, numThreads - TrialBlocks * probe.Block);
            if (velocity < TrialMinSeconds ||
                velocity / probe.Block * rest / Math.Max(1, VelocityAccelerator.NumMultiprocessors) < TrialMinRestSeconds)
            {
                return false;
            }
            var host = GetHostKernel();
            if (host?.Accelerator is not CPU.CPUAccelerator cpu || !cpu.CanLaunchPart(host))
                return false;
            RunHostBlocks(probe);
            probe.IsProbe = false;
            return true;
        }

        /// <summary>
        /// The kernel on the host, compiled when it is first needed. Null if that is not possible.
        /// </summary>
        private Kernel? GetHostKernel()
        {
            if (hostKernel is null && hostKernelState == 0)
            {
                hostKernel = VelocityAccelerator.TryLoadHostKernel(
                    CompiledKernel.AsNotNullCast<VelocityCompiledKernel>(),
                    CustomGroupSize);
                hostKernelState = hostKernel is null ? -1 : 1;
            }
            return hostKernel;
        }

        /// <summary>The trial of the launch that the current thread is making, once.</summary>
        internal Trial? TakeTrial()
        {
            var trial = currentTrial;
            currentTrial = null;
            return trial;
        }

        /// <summary>
        /// Decides a trial: how many of the threads behind its blocks the host runs. All of them when it is faster (and all
        /// launches after this one when the difference is large), none, or a slice when the launch is to measure a host that is
        /// slower. The time of a measured launch starts after the trial.
        /// </summary>
        internal int GetHostThreads(Trial trial, int numThreads)
        {
            double velocity = Math.Max(0.0, trial.VelocitySeconds) / 2, host = Math.Max(0.0, trial.HostSeconds) / 2;
            int rest = Math.Max(0, numThreads - TrialBlocks * trial.Block);
            double restSeconds = velocity / trial.Block * rest / Math.Max(1, VelocityAccelerator.NumMultiprocessors);
            bool hostWins = velocity >= TrialMinSeconds && restSeconds >= TrialMinRestSeconds && velocity > host * TrialRestMargin;
            lock (hostSamples)
            {
                trialCount++;
                pairedHost += host;
                pairedVelocity += velocity;
                if (trial.RestOnHost && !(hostWins && velocity > host * TrialMargin))
                {
                    double hostSeconds = host / trial.Block * rest / Math.Max(1, VelocityAccelerator.NumMultiprocessors);
                    double allowed = Math.Max(SliceSeconds, SliceShare * restSeconds);
                    int threads = hostSeconds - restSeconds <= allowed
                        ? rest
                        : (int)Math.Min(rest, Math.Max(1, Math.Ceiling(allowed / hostSeconds * rest / trial.Block)) * trial.Block);
                    if (pendingStart != 0)
                    {
                        pendingStart = Stopwatch.GetTimestamp();
                        pendingSize = threads;
                    }
                    return threads;
                }
                if (hostWins && velocity <= host * TrialMargin)
                {
                    // Velocity's sample of this launch is its blocks, as if every processor were as fast as this one: rather
                    // too good for Velocity than too bad
                    int pair = (measureStep - 1 - 2) / 2;
                    if (pendingStart != 0 && !pendingOnHost && wideDecision == 0 && pair >= 0 && pair < SamplesPerPath)
                    {
                        velocitySamples[pair] = velocity * Stopwatch.Frequency / trial.Block /
                            Math.Max(1, VelocityAccelerator.NumMultiprocessors);
                    }
                    pendingStart = 0;
                }
                else if (hostWins)
                {
                    Decide(onHost: true);
                    pendingStart = 0;
                    ChosenByTrial = true;
                    Trace.WriteLine($"Velocity: kernel '{CompiledKernel.Name}' wide launches on the host (a trial of {trial.Block} " +
                        $"threads: host {host * 1000:F2} ms, Velocity {velocity * 1000:F2} ms)");
                }
                else if (pendingStart != 0)
                {
                    pendingStart = Stopwatch.GetTimestamp();
                    pendingSize = rest;
                }
            }
            return hostWins ? rest : 0;
        }

        /// <summary>Runs the first threads behind the blocks of a trial on the host.</summary>
        internal void LaunchBehindTrialOnHost(Trial trial, int numThreads)
        {
            LaunchPartOnHost(trial, TrialBlocks * trial.Block, TrialBlocks * trial.Block + numThreads);
            VelocityAccelerator.CountHostLaunch();
            EndMeasuredLaunch(onHost: true);
        }

        /// <summary>Runs the threads [first, end) of the launch of a trial on the host.</summary>
        internal void LaunchPartOnHost(Trial trial, int first, int end)
        {
            var before = CPU.CPUAccelerator.LaunchPart;
            CPU.CPUAccelerator.LaunchPart = (first, end);
            try { InvokeHostLauncher(hostKernel.AsNotNull(), trial.Dimension, trial.Arguments); }
            finally { CPU.CPUAccelerator.LaunchPart = before; }
        }

        /// <summary>Ends the timing of a measured launch (called after the launch has completed).</summary>
        private void EndMeasuredLaunch(bool onHost)
        {
            long start = pendingStart;
            if (start == 0)
                return;
            long elapsed = Stopwatch.GetTimestamp() - start;
            lock (hostSamples)
            {
                pendingStart = 0;
                if (wideDecision != 0 || pendingOnHost != onHost)
                    return;
                int pair = (measureStep - 1 - 2) / 2;
                if (pair < 0 || pair >= SamplesPerPath)
                    return;
                double perThread = (double)elapsed / Math.Max(1L, pendingSize);
                if (pendingIsWhole)
                {
                    // No trial can stop a launch that cannot be divided: one that took long on the host, and far longer than
                    // the one before it on Velocity, is the last one there
                    if (!onHost)
                    {
                        lastWholeVelocity = perThread;
                    }
                    else if (elapsed >= TrialMinRestSeconds * Stopwatch.Frequency && lastWholeVelocity > 0 &&
                        perThread > lastWholeVelocity * TrialMargin)
                    {
                        Decide(onHost: false);
                        return;
                    }
                }
                (onHost ? hostSamples : velocitySamples)[pair] = perThread;
                if (measureStep >= 2 + 2 * SamplesPerPath && onHost)
                {
                    double host = Median(hostSamples), velocity = Median(velocitySamples);
                    bool onHostNow = host * HostMargin < velocity;
                    if (Math.Max(pairedHost, pairedVelocity) >= TrialMinSeconds)
                    {
                        if (pairedVelocity > pairedHost * TrialRestMargin)
                            onHostNow = true;
                        else if (pairedHost > pairedVelocity * TrialRestMargin)
                            onHostNow = false;
                    }
                    Decide(onHostNow);
                    Trace.WriteLine($"Velocity: kernel '{CompiledKernel.Name}' wide launches on " +
                        $"{(wideDecision == 1 ? "the host" : "Velocity")} (median per thread: host {host:F1}, Velocity {velocity:F1} ticks; " +
                        $"trials: host {pairedHost * 1000:F2}, Velocity {pairedVelocity * 1000:F2} ms)");
                }
            }
        }

        private static double Median(double[] values)
        {
            var sorted = (double[])values.Clone();
            Array.Sort(sorted);
            return sorted[sorted.Length / 2];
        }

        /// <summary>Called by the launcher after a launch on the Velocity path.</summary>
        internal void EndVelocityLaunch()
        {
            if (withoutHostStart != 0)
            {
                double compiling = (JitInfo.GetCompilationTime(currentThread: false).Ticks - compilingBefore) / (double)TimeSpan.TicksPerSecond;
                secondsWithoutHost += Math.Max(0.0, Stopwatch.GetElapsedTime(withoutHostStart).TotalSeconds - compiling);
                withoutHostStart = 0;
            }
            EndMeasuredLaunch(onHost: false);
        }

        /// <summary>
        /// Represents the <see cref="EndVelocityLaunch"/> method.
        /// </summary>
        internal static readonly MethodInfo EndVelocityLaunchMethod =
            typeof(VelocityKernel).GetMethod(
                nameof(EndVelocityLaunch),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .AsNotNull();

        #endregion

        /// <summary>
        /// Runs the launch on the host accelerator (synchronously, like a Velocity launch). Returns false when the kernel
        /// could not be loaded there, so the launcher continues with the Velocity path.
        /// </summary>
        internal bool LaunchOnHost(object dimension, object[] args)
        {
            bool isTrial = trialRequested;
            trialRequested = false;
            currentTrial = null;
            if (isTrial && trialIsProbe)
            {
                currentTrial = new Trial { Dimension = dimension, Arguments = args, Block = trialBlock, IsProbe = true };
                return false;
            }
            var host = GetHostKernel();
            if (host is null)
            {
                // a measured launch that falls back to Velocity is timed as a Velocity launch; the choice settles on
                // Velocity because the host is no longer eligible (ShouldLaunchOnHost)
                pendingOnHost = false;
                return false;
            }
            if (isTrial)
            {
                currentTrial = BeginTrial(host, dimension, args, trialBlock);
                if (currentTrial != null)
                    currentTrial.RestOnHost = trialRestOnHost;
                if (currentTrial != null || !trialRestOnHost)
                    return false;
            }
            InvokeHostLauncher(host, dimension, args);
            VelocityAccelerator.CountHostLaunch();
            EndMeasuredLaunch(onHost: true);
            return true;
        }

        private static void InvokeHostLauncher(Kernel host, object dimension, object[] args)
        {
            var reflectionArgs = new object[KernelParameterOffset + args.Length];
            reflectionArgs[KernelInstanceParamIdx] = host;
            reflectionArgs[KernelStreamParamIdx] = host.Accelerator.DefaultStream;
            reflectionArgs[KernelParamDimensionIdx] = dimension;
            args.CopyTo(reflectionArgs, KernelParameterOffset);
            host.Launcher.AsNotNull().Invoke(null, reflectionArgs);
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Does not perform any operation.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing) { }

        #endregion
    }
}
