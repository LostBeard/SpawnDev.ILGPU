// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2022-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityAccelerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
using ILGPU.Backends.IL;
using ILGPU.Backends.Velocity;
using ILGPU.Resources;
using ILGPU.Runtime.CPU;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

#pragma warning disable CA1508

namespace ILGPU.Runtime.Velocity
{
    /// <summary>
    /// A SIMD-enabled CPU-based accelerator.
    /// </summary>
    public sealed class VelocityAccelerator : Accelerator
    {
        #region Static

        /// <summary>
        /// The internal run method to launch kernels.
        /// </summary>
        private static readonly MethodInfo RunMethodInfo =
            typeof(VelocityAccelerator).GetMethod(
                    nameof(Run),
                    BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
                .AsNotNull();

        #endregion

        #region Nested Types

        private sealed class ParallelExecutionEngine :
            ParallelProcessingCache<
                VelocityGroupExecutionContext,
                ParallelExecutionEngine>,
            IParallelProcessingBody<VelocityGroupExecutionContext>
        {
            public ParallelExecutionEngine(VelocityAccelerator accelerator)
            {
                Accelerator = accelerator;
            }

            /// <summary>
            /// Returns the parent Velocity accelerator.
            /// </summary>
            public VelocityAccelerator Accelerator { get; }

            /// <summary>
            /// Returns the current instance.
            /// </summary>
            protected override ParallelExecutionEngine CreateBody() => this;

            /// <summary>
            /// Does not perform any operation.
            /// </summary>
            public void Initialize() { }

            /// <summary>
            /// Gets or sets the current group dimension.
            /// </summary>
            public int GroupDim { get; set; }

            /// <summary>
            /// Gets or sets the current grid dimension.
            /// </summary>
            public int GridDim { get; set; }

            /// <summary>
            /// Gets or sets the dimensions of the launch.
            /// </summary>
            public Index3D GridDims { get; set; }

            /// <summary>
            /// Gets or sets the dimensions of the groups of the launch.
            /// </summary>
            public Index3D GroupDims { get; set; }

            /// <summary>
            /// Gets or sets the extent of the index of an implicitly grouped kernel.
            /// </summary>
            public Index3D Extent { get; set; }

            /// <summary>
            /// Returns the parent user size.
            /// </summary>
            public int UserSize { get; set; }

            /// <summary>
            /// Returns the chunk size of each processing thread.
            /// </summary>
            public int ChunkSize { get; set; }

            /// <summary>
            /// Gets or sets the first thread: the start of chunk 0.
            /// </summary>
            public int FirstThread { get; set; }

            /// <summary>
            /// Returns the dynamic shared memory length in bytes.
            /// </summary>
            public int DynamicSharedMemoryLengthInBytes { get; set; }

            /// <summary>
            /// Gets or sets the current entry point handler.
            /// </summary>
            public VelocityEntryPointHandler? EntryPointHandler { get; set; }

            /// <summary>
            /// Gets or sets the current kernel parameters.
            /// </summary>
            public VelocityParameters? Parameters { get; set; }

            /// <summary>
            /// Gets or sets the current kernel.
            /// </summary>
            public VelocityKernel? Kernel { get; set; }

            /// <summary>
            /// Creates a new group execution context.
            /// </summary>
            protected override VelocityGroupExecutionContext CreateIntermediate() =>
                new(Accelerator);

            /// <summary>
            /// Setups the group context and invokes the kernel callback for the current
            /// thread group.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Process(
                int index,
                ParallelLoopState? loopState,
                VelocityGroupExecutionContext intermediateState)
            {
                intermediateState.SetLaunchDimensions(GridDims, GroupDims, Extent);
                intermediateState.SetupThreadGrid(DynamicSharedMemoryLengthInBytes);

                // Invoke the actual kernel
                int startIndex = FirstThread + index * ChunkSize;
                int endIndex = Math.Min(startIndex + ChunkSize, UserSize);
                var kernel = Kernel.AsNotNull();
                bool measuresFrame = kernel.FrameBytes == 0;
                if (measuresFrame)
                {
                    intermediateState.FrameBytes = 0;
                    intermediateState.StackBeforeKernel = VelocityGroupExecutionContext.GetStackAddress();
                }
                EntryPointHandler.AsNotNull().Invoke(
                    intermediateState,
                    GroupDim,
                    GridDim,
                    startIndex,
                    endIndex,
                    Parameters.AsNotNull());
                if (measuresFrame)
                {
                    kernel.FrameBytes = intermediateState.FrameBytes;
                    intermediateState.StackBeforeKernel = 0;
                }
            }

            /// <summary>
            /// Does not perform any cleanup operations.
            /// </summary>
            public void Finalize(
                ReadOnlySpan<VelocityGroupExecutionContext> intermediateStates)
            { }
        }

        #endregion

        #region Instance

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly SemaphoreSlim taskConcurrencyLimit = new(1);

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly ParallelExecutionEngine executionEngine;

        private readonly ParallelOptions parallelOptions;

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly VelocityGroupTeamRunner teamRunner;

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly VelocityChunkRunner chunkRunner;
        private readonly Action<int, VelocityGroupExecutionContext> processChunk;

        /// <summary>
        /// Constructs a new Velocity accelerator.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="device">The Velocity device.</param>
        internal VelocityAccelerator(Context context, VelocityDevice device)
            : base(context, device)
        {
            if (!device.IsLittleEndian)
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.VelocityLittleEndian);
            }

            NativePtr = new IntPtr(2);
            DefaultStream = CreateStreamInternal();
            DataAlignment = 32; // We always safely assume 32 byte alignment

            parallelOptions = new ParallelOptions()
            {
                MaxDegreeOfParallelism = device.NumMultiprocessors,
            };
            executionEngine = new ParallelExecutionEngine(this);
            teamRunner = new VelocityGroupTeamRunner(this);
            chunkRunner = new VelocityChunkRunner(this);
            processChunk = (chunk, context) => executionEngine.Process(chunk, null, context);

            // Uncomment this line and comment the corresponding creation line to enable
            // code generation debugging on the command line
            // Init(new VelocityBackend<DebugILEmitter>(

            // Init the underlying Velocity backend
            Init(new VelocityBackend<CompactILEmitter>(
                context,
                device.Capabilities.AsNotNullCast<VelocityCapabilityContext>(),
                WarpSize,
                new VelocityArgumentMapper(context),
                device.TargetSpecializer));
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the Velocity backend of this accelerator.
        /// </summary>
        internal new VelocityBackend<CompactILEmitter> Backend =>
            base.Backend.AsNotNullCast<VelocityBackend<CompactILEmitter>>();

        /// <summary>
        /// Returns the required data alignment in bytes.
        /// </summary>
        public int DataAlignment { get; }

        #endregion

        #region Host launches

        private readonly object hostAcceleratorLock = new();
        private CPUAccelerator? hostAccelerator;

        /// <summary>
        /// Launches of at most this many threads, of kernels without group synchronization or shared memory, run on an
        /// internal CPU accelerator (the IL backend, executing the kernel's own IL) instead of Velocity's vectorized
        /// code; 0 disables it. Velocity runs each IR operation as a call into a warp-type helper with lane masks: right
        /// for wide launches, ~60x slower for a few threads that each run a long serial loop (measured 2026-11-09:
        /// 402.6 vs 6.7 ns per iteration of a one-thread bool-decoder loop; SpawnDev.Codecs' VP9 parse 1,105 vs 3.4 ms
        /// per frame). Results are the same: both execute the kernel's semantics on the same host memory. A kernel with a
        /// <c>throw</c> always runs as vector code, since .NET would throw the exception. So does a kernel with exp, log, sin,
        /// cos, tanh or pow of 32-bit floats: the vector code has its own, which can differ from .NET's in the last bit.
        /// </summary>
        public int HostLaunchMaxThreads { get; set; } = 64;

        /// <summary>
        /// True (the default): a WIDER launch of a kernel without group synchronization or shared memory runs on whichever
        /// path is faster for that kernel, measured per kernel (see <see cref="VelocityKernel.WideLaunchesOnHost"/>):
        /// Velocity's vectorized code wins on uniform arithmetic, the kernel's own IL on the host accelerator wins on
        /// branchy serial per-thread code (SpawnDev.Codecs' VP9 reconstruction on Vector256: 51.2 vs 7.6 ms per frame).
        /// Results are the same bits either way (see <see cref="HostLaunchMaxThreads"/> for the kernels that never run on the
        /// host because of that). False keeps every wider launch on Velocity.
        /// </summary>
        public bool AdaptiveHostLaunches { get; set; } = true;

        /// <summary>
        /// How long the launches of a kernel of more than <see cref="HostLaunchMaxThreads"/> threads have to have taken together, in
        /// seconds, before it is compiled for the host, too, to measure which path is faster (<see cref="AdaptiveHostLaunches"/>).
        /// Null (the default): four times what such a compilation took the last time. A launch whose first threads show that it will
        /// take long does not wait for that. 0: with the first launch.
        /// </summary>
        public double? HostKernelAfterSeconds { get; set; }

        /// <summary>What the last compilation for the host took, in seconds.</summary>
        private double hostKernelSeconds = 0.005;

        internal double HostKernelThreshold => HostKernelAfterSeconds ?? 4 * hostKernelSeconds;

        /// <summary>
        /// False (the default): a kernel on the host path runs its own method. True: it runs a copy in a dynamic method,
        /// which the JIT compiles fully optimized at once instead of starting at tier 0. OFF BY DEFAULT because the JIT
        /// does not inline callees into the copy: SpawnDev.Codecs' Vp9MotionSearchKernels.RefineKernel (8-tap convolve
        /// helpers) ran its refine stage 690 ms per frame with the copy, 94 ms without; the original's tier-1 / OSR code
        /// inlines the whole prediction chain (JIT summary: the callees stayed tier-0 stubs without the copy, became
        /// tier-1 standalone methods with it; Geordi, 5.4.32-local.2 A/B). It helps only a kernel without hot callees
        /// that is launched too rarely to reach tier 1 (one-thread probe, 960 branchy steps: 3.5 ns per step without
        /// it, 2.3 with it). A kernel the copy cannot express exactly (an instance method such as a lambda, exception
        /// handling, calli) runs its own method either way. Read when a kernel is loaded for the host path.
        /// </summary>
        public bool OptimizedHostKernels { get; set; }

        /// <summary>
        /// Kernel methods copied for the host path since process start (see <see cref="OptimizedHostKernels"/>); a
        /// diagnostic.
        /// </summary>
        public static int OptimizedHostKernelCount => OptimizedMethodCopy.CopiedCount;

        /// <summary>
        /// True (the default): a kernel with group barriers whose groups do not divide the processors evenly measures
        /// whether one extra team of warps (slightly more warp threads than processors) is faster than leaving processors
        /// idle, and keeps the faster. It depends on the work between barriers: SpawnDev.Codecs' VP9 loop filter on
        /// Vector256 runs 84.1 -> 64.3 ms per frame with the extra team, a barrier-bound microbenchmark 2.25x slower.
        /// Results are the same either way. False always uses the teams that fit on the processors.
        /// </summary>
        public bool AdaptiveTeamCount { get; set; } = true;

        private long teamCountDecisions;

        /// <summary>How many times a kernel's team count was decided (see <see cref="AdaptiveTeamCount"/>); a diagnostic.</summary>
        public long TeamCountDecisions => Interlocked.Read(ref teamCountDecisions);

        /// <summary>Counts a team-count decision.</summary>
        internal void CountTeamCountDecision() => Interlocked.Increment(ref teamCountDecisions);

        private long hostLaunchCount;

        /// <summary>
        /// Launches that ran on the host accelerator (see <see cref="HostLaunchMaxThreads"/>); a diagnostic.
        /// </summary>
        public long HostLaunchCount => Interlocked.Read(ref hostLaunchCount);

        /// <summary>Counts a launch that ran on the host accelerator.</summary>
        internal void CountHostLaunch() => Interlocked.Increment(ref hostLaunchCount);

        /// <summary>
        /// Loads <paramref name="kernel"/>'s entry point on the internal host accelerator (created on first use).
        /// Returns null when it cannot be compiled or loaded there; the launch then stays on Velocity.
        /// </summary>
        internal Kernel? TryLoadHostKernel(VelocityCompiledKernel kernel, int customGroupSize)
        {
            long start = Stopwatch.GetTimestamp();
            var result = LoadHostKernel(kernel, customGroupSize);
            // (the first one also creates the host, and .NET compiles the compiler)
            hostKernelSeconds = Math.Clamp(Stopwatch.GetElapsedTime(start).TotalSeconds, 0.001, 0.010);
            return result;
        }

        private Kernel? LoadHostKernel(VelocityCompiledKernel kernel, int customGroupSize)
        {
            try
            {
                CPUAccelerator host;
                lock (hostAcceleratorLock)
                {
                    // Velocity's warp size (a kernel sees the same Warp.WarpSize the accelerator reports), enough warps for
                    // Velocity's largest group (an explicitly grouped launch keeps its group size), and one multiprocessor
                    // per logical processor: groups run in parallel, threads of a group cooperatively (Sequential), the
                    // shape of the default CPU device. With ONE multiprocessor a wide launch ran on a single core (VP9
                    // recon 16.1 ms/frame); Parallel mode makes every kernel thread an OS thread (37.1); this shape: 7.6.
                    hostAccelerator ??= new CPUAccelerator(
                        Context,
                        new CPUDevice(
                            WarpSize,
                            Math.Max(1, VelocityDevice.MaxGroupThreads / WarpSize),
                            Math.Max(1, Environment.ProcessorCount)),
                        CPUAcceleratorMode.Sequential,
                        ThreadPriority.Normal)
                    {
                        // Accelerator.CurrentType is Velocity in a Velocity kernel, wherever it runs
                        KernelsCurrentType = AcceleratorType.Velocity,
                        LaunchesFor = this,
                    };
                    // Run each kernel's optimized copy: its own method starts at tier 0 (OptimizedHostKernels)
                    if (hostAccelerator.Backend is ILBackend ilBackend)
                        ilBackend.CallOptimizedKernelCopy = OptimizedHostKernels;
                    host = hostAccelerator;
                }
                var entryPoint = kernel.EntryPoint;
                var compiled = host.Backend.Compile(entryPoint.Description, entryPoint.Specialization);
                if (!entryPoint.IsImplicitlyGrouped)
                    return host.LoadKernel(compiled);
                return customGroupSize > 0
                    ? host.LoadImplicitlyGroupedKernel(compiled, customGroupSize)
                    : host.LoadAutoGroupedKernel(compiled);
            }
            catch (Exception e) when (e is NotSupportedException or InternalCompilerException or InvalidOperationException)
            {
                Trace.WriteLine($"Velocity: kernel '{kernel.Name}' stays on Velocity for small launches: {e.Message}");
                return null;
            }
        }

        #endregion

        #region Launch Methods

        /// <inheritdoc/>
        public override LaunchMeasurement MeasureLaunches() => MeasureLaunchesWithMarkers();

        /// <summary>
        /// Main internal run method to launch loaded kernels.
        /// </summary>
        /// <param name="userKernelConfig">The user-defined kernel config.</param>
        /// <param name="runtimeKernelConfig">
        /// The actual runtime kernel config to be used for launching.
        /// </param>
        /// <param name="entryPointHandler">The kernel entry point handler.</param>
        /// <param name="velocityParameters">
        /// The current velocity kernel parameters.
        /// </param>
        /// <param name="usesGroupSynchronization">True if the kernel contains barriers.</param>
        /// <param name="kernel">The kernel (its trial of both paths, see <see cref="VelocityKernel.Trial"/>).</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void Run(
            KernelConfig userKernelConfig,
            RuntimeKernelConfig runtimeKernelConfig,
            VelocityEntryPointHandler entryPointHandler,
            VelocityParameters velocityParameters,
            bool usesGroupSynchronization,
            VelocityKernel kernel)
        {
            var trial = kernel.TakeTrial();
            if (runtimeKernelConfig.IsEmpty)
                return;

            // Avoid concurrent executions of kernels.. we have to wait for the current
            // kernel to finish first
            taskConcurrencyLimit.Wait();
            var measurement = CurrentLaunchMeasurement;
            var launchStart = measurement?.Begin(DefaultStream);

            // Uncomment this line to see velocity input parameters being dumped to the
            // standard output stream for debugging purposes
            // velocityParameters.DumpToConsole();

            try
            {
                // Determine actual thread-grid sizes
                int gridSize = runtimeKernelConfig.GridDim.Size;
                int groupSize = runtimeKernelConfig.GroupDim.Size;
                if (groupSize > VelocityDevice.MaxGroupThreads)
                {
                    throw new ArgumentOutOfRangeException(
                        nameof(runtimeKernelConfig),
                        $"A group of {groupSize} threads exceeds the maximum of " +
                        $"{VelocityDevice.MaxGroupThreads} threads of Velocity");
                }

                // The threads that run: the extent of the index of an implicitly
                // grouped kernel, or every thread of the grid. A kernel of several
                // dimensions can have more threads in a row than the extent (the last
                // group of a row), and checks that its index is inside its extent
                var extent = userKernelConfig.GridDim;
                int userSize = extent.Y * extent.Z > 1
                    ? gridSize * groupSize
                    : userKernelConfig.GetIntSize();

                // A group of more than a warp whose threads have to meet (barriers) is
                // executed by a team of warps that run at the same time; every other
                // group is processed by the kernel's own loop, warp after warp
                if (usesGroupSynchronization && groupSize > WarpSize)
                {
                    teamRunner.Run(
                        entryPointHandler,
                        velocityParameters,
                        groupSize,
                        gridSize,
                        gridSize,
                        userSize,
                        runtimeKernelConfig.SharedMemoryConfig.DynamicArraySize,
                        runtimeKernelConfig.GridDim,
                        runtimeKernelConfig.GroupDim,
                        extent);
                    return;
                }

                // Setup engine properties
                executionEngine.GroupDim = groupSize;
                executionEngine.UserSize = userSize;
                executionEngine.GridDim = gridSize;
                executionEngine.GridDims = runtimeKernelConfig.GridDim;
                executionEngine.GroupDims = runtimeKernelConfig.GroupDim;
                executionEngine.Extent = extent;
                executionEngine.DynamicSharedMemoryLengthInBytes =
                    runtimeKernelConfig.SharedMemoryConfig.DynamicArraySize;
                executionEngine.EntryPointHandler = entryPointHandler;
                executionEngine.Parameters = velocityParameters;
                executionEngine.Kernel = kernel;

                // Compute chunk size
                int chunkSize = IntrinsicMath.DivRoundUp(gridSize, NumMultiprocessors);
                int paddedChunkSize = IntrinsicMath.DivRoundUp(
                    chunkSize,
                    groupSize) * groupSize;
                executionEngine.ChunkSize = paddedChunkSize;

                // Compute num threads to launch
                int totalSize = gridSize * groupSize;
                executionEngine.FirstThread = 0;

                // A trial: the host has run the first block and the fourth. Velocity runs the two between them,
                // and when it is much slower, or the launch measures the host, the rest of the launch goes to the host, too,
                // or a slice of it
                if (trial != null)
                {
                    RunTrialBlock(trial, kernel.MayRunOnCaller);
                    int done = VelocityKernel.TrialBlocks * trial.Block;
                    int hostThreads = 0;
                    if (!trial.IsProbe || kernel.MakeTrial(trial, userSize))
                    {
                        hostThreads = kernel.GetHostThreads(trial, userSize);
                    }
                    else
                    {
                        // Velocity runs the block before the two as well, and goes on with the one behind them
                        executionEngine.FirstThread = 0;
                        executionEngine.ChunkSize = trial.Block;
                        Thread.MemoryBarrier();
                        chunkRunner.Run(1, 1, false, kernel.MayRunOnCaller, 0, 0, processChunk);
                        done = 3 * trial.Block;
                    }
                    if (hostThreads > 0)
                    {
                        kernel.LaunchBehindTrialOnHost(trial, hostThreads);
                        done += hostThreads;
                        if (done >= userSize)
                            return;
                    }
                    executionEngine.FirstThread = done;
                    executionEngine.ChunkSize = paddedChunkSize;
                    totalSize -= done;
                }
                int numChunks = IntrinsicMath.DivRoundUp(totalSize, paddedChunkSize);

                // Propagate changes to other threads
                Thread.MemoryBarrier();

                // Launch all threads: worker threads with a large stack (see
                // VelocityChunkRunner), and the calling thread if the kernel's frame is small
                bool withCaller = kernel.MayRunOnCaller;
                chunkRunner.Run(
                    numChunks,
                    NumMultiprocessors,
                    totalSize >= LargeLaunch,
                    withCaller,
                    kernel.GetExpectedTicks(totalSize),
                    kernel.TicksPerThread * totalSize,
                    processChunk);
                if (withCaller && !chunkRunner.WasAlone)
                    kernel.NoteWorkers();
                if (withCaller && chunkRunner.CallerChunks > 0)
                {
                    kernel.NoteTime(
                        chunkRunner.CallerTicks,
                        Math.Min(totalSize, (long)chunkRunner.CallerChunks * paddedChunkSize),
                        chunkRunner.WasAlone);
                }
            }
            finally
            {
                // (a kernel that nobody uses any more can be freed)
                executionEngine.Kernel = null;
                if (launchStart != null)
                {
                    measurement.AsNotNull().End(
                        DefaultStream,
                        kernel,
                        runtimeKernelConfig.GridDim,
                        runtimeKernelConfig.GroupDim,
                        launchStart);
                }
                // Free the current task sema
                taskConcurrencyLimit.Release();
            }
        }

        /// <summary>
        /// The number of threads from which on a launch wakes more workers at once.
        /// </summary>
        private const int LargeLaunch = 16384;

        /// <summary>
        /// Runs and times Velocity's two blocks of a trial on one worker thread (its own method: the closure would cost every
        /// launch an allocation in <see cref="Run"/>).
        /// </summary>
        private void RunTrialBlock(VelocityKernel.Trial trial, bool withCaller)
        {
            executionEngine.FirstThread = trial.Block;
            executionEngine.ChunkSize = 2 * trial.Block;
            Thread.MemoryBarrier();
            chunkRunner.Run(1, 1, false, withCaller, 0, 0, (chunk, context) =>
            {
                // (compiling the kernel does not count)
                long compiling = JitInfo.GetCompilationTime(currentThread: true).Ticks;
                long start = Stopwatch.GetTimestamp();
                executionEngine.Process(chunk, null, context);
                trial.VelocitySeconds = Stopwatch.GetElapsedTime(start).TotalSeconds -
                    (JitInfo.GetCompilationTime(currentThread: true).Ticks - compiling) / (double)TimeSpan.TicksPerSecond;
            });
        }

        /// <summary>
        /// Generates a dynamic kernel-launcher method that will be just-in-time compiled
        /// during the first invocation. Using the generated launcher lowers the overhead
        /// for kernel launching dramatically, since unnecessary operations (like boxing)
        /// can be avoided.
        /// </summary>
        /// <param name="kernel">The kernel to generate a launcher for.</param>
        /// <param name="customGroupSize">
        /// The custom group size for the launching operation.
        /// </param>
        /// <returns>The generated launcher method.</returns>
        private MethodInfo GenerateKernelLauncherMethod(
            VelocityCompiledKernel kernel,
            int customGroupSize)
        {
            var entryPoint = kernel.EntryPoint;
            AdjustAndVerifyKernelGroupSize(ref customGroupSize, entryPoint);

            // Add support for by ref parameters
            if (entryPoint.HasByRefParameters)
            {
                throw new NotSupportedException(
                    ErrorMessages.NotSupportedByRefKernelParameters);
            }

            // Declare a new launcher method
            using var scopedLock = entryPoint.CreateLauncherMethod(
                Context.RuntimeSystem,
                out var launcher);
            var emitter = new ILEmitter(launcher.ILGenerator);

            // Small launches: if (kernel.ShouldLaunchOnHost(config) && kernel.LaunchOnHost(dimension, args)) return;
            // (the arguments are boxed only on that path; see HostLaunchMaxThreads)
            {
                var velocityPath = emitter.DeclareLabel();
                KernelLauncherBuilder.EmitLoadKernelArgument<VelocityKernel, ILEmitter>(
                    Kernel.KernelInstanceParamIdx, emitter);
                KernelLauncherBuilder.EmitLoadKernelConfig(
                    entryPoint,
                    emitter,
                    Kernel.KernelParamDimensionIdx,
                    MaxGridSize,
                    MaxGroupSize);
                emitter.EmitCall(VelocityKernel.ShouldLaunchOnHostMethod);
                emitter.Emit(OpCodes.Brfalse, velocityPath);

                KernelLauncherBuilder.EmitLoadKernelArgument<VelocityKernel, ILEmitter>(
                    Kernel.KernelInstanceParamIdx, emitter);
                emitter.Emit(ArgumentOperation.Load, Kernel.KernelParamDimensionIdx);
                emitter.Emit(OpCodes.Box, entryPoint.KernelIndexType);
                var hostParameters = entryPoint.Parameters;
                emitter.EmitConstant(hostParameters.Count);
                emitter.Emit(OpCodes.Newarr, typeof(object));
                for (int i = 0, e = hostParameters.Count; i < e; ++i)
                {
                    emitter.Emit(OpCodes.Dup);
                    emitter.EmitConstant(i);
                    emitter.Emit(ArgumentOperation.Load, Kernel.KernelParameterOffset + i);
                    if (hostParameters[i].IsValueType)
                        emitter.Emit(OpCodes.Box, hostParameters[i]);
                    emitter.Emit(OpCodes.Stelem_Ref);
                }
                emitter.EmitCall(VelocityKernel.LaunchOnHostMethod);
                emitter.Emit(OpCodes.Brfalse, velocityPath);
                emitter.Emit(OpCodes.Ret);
                emitter.MarkLabel(velocityPath);
            }

            // Map all arguments to an argument structure containing mapped views
            var argumentMapper = Backend.ArgumentMapper;
            var (structLocal, _) = argumentMapper.Map(emitter, entryPoint);

            var velocityKernel = emitter.DeclareLocal(typeof(VelocityKernel));
            KernelLauncherBuilder.EmitLoadKernelArgument<VelocityKernel, ILEmitter>(
                Kernel.KernelInstanceParamIdx, emitter);
            emitter.Emit(LocalOperation.Store, velocityKernel);

            // Create an instance of the custom parameters type
            var parametersInstance = emitter.DeclarePinnedLocal(kernel.ParametersType);
            emitter.Emit(OpCodes.Ldnull);
            emitter.Emit(LocalOperation.Store, parametersInstance);
            {
                // Assign parameters
                var parameters = entryPoint.Parameters;
                for (int i = 0, e = parameters.Count; i < e; ++i)
                {
                    // Load native address onto stack
                    emitter.Emit(LocalOperation.LoadAddress, structLocal);
                    emitter.LoadFieldAddress(structLocal.VariableType, i);
                    emitter.Emit(OpCodes.Conv_I);
                }

                // Create new task object
                emitter.EmitNewObject(kernel.ParametersTypeConstructor);

                // Store task
                emitter.Emit(LocalOperation.Store, parametersInstance);
            }

            // Load the kernel delegate
            emitter.Emit(LocalOperation.Load, velocityKernel);
            emitter.EmitCall(VelocityKernel.GetVelocityAccelerator);

            // Load custom user dimension
            KernelLauncherBuilder.EmitLoadKernelConfig(
                entryPoint,
                emitter,
                Kernel.KernelParamDimensionIdx,
                MaxGridSize,
                MaxGroupSize);

            // Load dimensions
            KernelLauncherBuilder.EmitLoadRuntimeKernelConfig(
                entryPoint,
                emitter,
                Kernel.KernelParamDimensionIdx,
                MaxGridSize,
                MaxGroupSize,
                customGroupSize);

            // Load the kernel delegate
            emitter.Emit(LocalOperation.Load, velocityKernel);
            emitter.EmitCall(VelocityKernel.GetKernelExecutionDelegate);

            // Load the parameters object
            emitter.Emit(LocalOperation.Load, parametersInstance);

            // Tell the run method whether the kernel contains barriers
            emitter.EmitConstant(kernel.UsesGroupSynchronization ? 1 : 0);

            // The kernel, for a trial of both paths
            emitter.Emit(LocalOperation.Load, velocityKernel);

            // Launch kernel execution
            emitter.EmitCall(RunMethodInfo);

            // Close the timing of a measured wide launch (see VelocityKernel.ChooseWidePath; a no-op otherwise)
            emitter.Emit(LocalOperation.Load, velocityKernel);
            emitter.EmitCall(VelocityKernel.EndVelocityLaunchMethod);

            // End of launch method
            emitter.Emit(OpCodes.Ret);
            emitter.Finish();

            return launcher.Finish();
        }

        #endregion

        /// <inheritdoc/>
        public override TExtension CreateExtension<
            TExtension,
            TExtensionProvider>(TExtensionProvider provider) =>
            provider.CreateVelocityExtension(this);

        /// <inheritdoc/>
        protected override MemoryBuffer AllocateRawInternal(
            long length,
            int elementSize,
            int bitsPerElement) =>
            new VelocityMemoryBuffer(this, length, elementSize, bitsPerElement);

        /// <summary>
        /// Loads the given kernel.
        /// </summary>
        /// <param name="kernel">The kernel to load.</param>
        /// <param name="customGroupSize">The custom group size.</param>
        /// <returns>The loaded kernel</returns>
        private VelocityKernel LoadKernel(CompiledKernel kernel, int customGroupSize)
        {
            if (kernel is null)
                throw new ArgumentNullException(nameof(kernel));
            if (!(kernel is VelocityCompiledKernel compiledKernel))
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.NotSupportedKernel);
            }

            var launcherMethod = GenerateKernelLauncherMethod(
                compiledKernel,
                customGroupSize);
            return new VelocityKernel(
                this,
                compiledKernel,
                launcherMethod)
            {
                CustomGroupSize = customGroupSize,
            };
        }

        /// <summary>
        /// Loads a default kernel.
        /// </summary>
        protected override Kernel LoadKernelInternal(CompiledKernel kernel) =>
            LoadKernel(kernel, 0);

        /// <summary>
        /// Loads an implicitly grouped kernel.
        /// </summary>
        protected override Kernel LoadImplicitlyGroupedKernelInternal(
            CompiledKernel kernel,
            int customGroupSize,
            out KernelInfo kernelInfo)
        {
            if (customGroupSize < 0)
                throw new ArgumentOutOfRangeException(nameof(customGroupSize));
            kernelInfo = KernelInfo.CreateFrom(
                kernel.Info,
                customGroupSize,
                null);
            return LoadKernel(kernel, customGroupSize);
        }

        /// <summary>
        /// Loads an auto grouped kernel.
        /// </summary>
        protected override Kernel LoadAutoGroupedKernelInternal(
            CompiledKernel kernel,
            out KernelInfo kernelInfo)
        {
            var result = LoadKernel(kernel, WarpSize);
            kernelInfo = new KernelInfo(WarpSize, MaxNumThreads / WarpSize);
            return result;
        }

        /// <summary cref="Accelerator.CreateStreamInternal()"/>
        protected override AcceleratorStream CreateStreamInternal() =>
            new VelocityStream(this);

        /// <summary cref="Accelerator.Synchronize"/>
        protected override void SynchronizeInternal() { }

        /// <summary cref="Accelerator.OnBind"/>
        protected override void OnBind() { }

        /// <summary cref="Accelerator.OnUnbind"/>
        protected override void OnUnbind() { }

        #region Peer Access

        /// <summary cref="Accelerator.CanAccessPeerInternal(Accelerator)"/>
        protected override bool CanAccessPeerInternal(Accelerator otherAccelerator) =>
            otherAccelerator is CPUAccelerator ||
            otherAccelerator is VelocityAccelerator;

        /// <summary cref="Accelerator.EnablePeerAccessInternal(Accelerator)"/>
        protected override void EnablePeerAccessInternal(Accelerator otherAccelerator)
        {
            if (!CanAccessPeerInternal(otherAccelerator))
            {
                throw new InvalidOperationException(
                    RuntimeErrorMessages.CannotEnablePeerAccessToOtherAccelerator);
            }
        }

        /// <summary cref="Accelerator.DisablePeerAccessInternal(Accelerator)"/>
        protected override void DisablePeerAccessInternal(
            Accelerator otherAccelerator) =>
            Debug.Assert(
                CanAccessPeerInternal(otherAccelerator),
                "Invalid EnablePeerAccess method");

        #endregion

        #region Occupancy

        /// <summary cref="Accelerator.EstimateMaxActiveGroupsPerMultiprocessor(
        /// Kernel, int, int)"/>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes) =>
            kernel is VelocityKernel
            ? groupSize > VelocityDevice.MaxGroupThreads ? 0 : NumMultiprocessors
            : throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, Func{int, int}, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            int maxGroupSize,
            out int minGridSize)
        {
            if (!(kernel is VelocityKernel))
                throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

            // Estimation
            minGridSize = MaxNumThreads / WarpSize;
            return Math.Min(maxGroupSize, VelocityDevice.MaxGroupThreads);
        }

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, int, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int minGridSize)
        {
            if (!(kernel is VelocityKernel))
                throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

            // Estimation
            minGridSize = MaxNumThreads / WarpSize;
            return WarpSize;
        }

        #endregion

        #region Page Lock Scope

        /// <inheritdoc/>
        protected override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(
            IntPtr pinned,
            long numElements)
        {
            Trace.WriteLine(RuntimeErrorMessages.NotSupportedPageLock);
            return new NullPageLockScope<T>(this, pinned, numElements);
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Dispose all managed resources allocated by this CPU accelerator instance.
        /// </summary>
        protected override void DisposeAccelerator_SyncRoot(bool disposing)
        {
            if (!disposing)
                return;

            // Dispose task engine
            taskConcurrencyLimit.Wait();
            executionEngine.Dispose();
            teamRunner.Dispose();
            chunkRunner.Dispose();

            // Dispose barriers
            taskConcurrencyLimit.Dispose();

            // The host accelerator of small launches (if one was created)
            hostAccelerator?.Dispose();
            hostAccelerator = null;
        }

        #endregion

    }
}

#pragma warning restore CA1508
