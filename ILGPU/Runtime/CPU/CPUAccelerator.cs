// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2016-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPUAccelerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
using ILGPU.Backends.IL;
using ILGPU.Resources;
using ILGPU.Runtime.Velocity;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;
using System.Threading.Tasks;

#pragma warning disable CA1508 // Avoid dead conditional code

namespace ILGPU.Runtime.CPU
{
    /// <summary>
    /// The accelerator mode to be used with the <see cref="CPUAccelerator"/>.
    /// </summary>
    public enum CPUAcceleratorMode
    {
        /// <summary>
        /// The automatic mode uses <see cref="Sequential"/> if a debugger is attached.
        /// It uses <see cref="Parallel"/> if no debugger is attached to the
        /// application.
        /// </summary>
        /// <remarks>
        /// This is the default mode.
        /// </remarks>
        Auto = 0,

        /// <summary>
        /// If the CPU accelerator uses a simulated sequential execution mechanism. This
        /// is particularly useful to simplify debugging. Note that different threads for
        /// distinct multiprocessors may still run in parallel.
        /// </summary>
        Sequential = 1,

        /// <summary>
        /// A parallel execution mode that runs all execution threads in parallel. This
        /// reduces processing time but makes it harder to use a debugger.
        /// </summary>
        Parallel = 2,
    }


    /// <summary>
    /// Represents a general CPU-based runtime for kernels.
    /// </summary>
    public sealed partial class CPUAccelerator : Accelerator
    {
        #region Instance

        // General execution management

        private readonly CPUMultiprocessor[] multiprocessors;
        private volatile bool running = true;

        // Task execution: the multiprocessors of the current launch that have not finished it, and the event the
        // launcher waits on until they have (see CPUMultiprocessor.Publish)

        private int pendingMultiprocessors;

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly ManualResetEventSlim launchFinished;

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator_SyncRoot")]
        private readonly SemaphoreSlim taskConcurrencyLimit = new SemaphoreSlim(1);

        /// <summary>
        /// Constructs a new CPU runtime.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="description">The accelerator description.</param>
        /// <param name="mode">The current accelerator mode.</param>
        /// <param name="threadPriority">
        /// The thread priority of the execution threads.
        /// </param>
        internal CPUAccelerator(
            Context context,
            CPUDevice description,
            CPUAcceleratorMode mode,
            ThreadPriority threadPriority)
            : base(context, description)
        {
            NativePtr = new IntPtr(1);

            DefaultStream = CreateStreamInternal();

            NumThreads = description.NumThreads;
            Mode = mode;
            ThreadPriority = threadPriority;

#if NET10_0_OR_GREATER
            IsWasm = OperatingSystem.IsBrowser();
#endif

            // Auto now selects COOPERATIVE (sequential-within-group) execution always - not just
            // under a debugger. Combined with NumMultiprocessors = core count, this runs one
            // thread-group per core in parallel with cheap cooperative within-group barriers,
            // instead of the old Parallel default that ran a full group's worth of OS threads (64)
            // oversubscribed across all cores and thrashed on every in-kernel Group.Barrier
            // (measured ~1.4s/launch with multi-second tail vs ~0.15s stable cooperatively).
            // Explicit Parallel mode still selects the raw thread-per-lane model for callers that
            // want it (best only for barrier-free kernels that fit the core count).
            UsesSequentialExecution =
                Mode == CPUAcceleratorMode.Sequential ||
                Mode == CPUAcceleratorMode.Auto;

            if (IsWasm)
            {
                // WASM: no thread synchronization needed
                launchFinished = null!;
                taskConcurrencyLimit = null!;
            }
            else
            {
                launchFinished = new ManualResetEventSlim(false);
            }

            multiprocessors = new CPUMultiprocessor[NumMultiprocessors];
            for (int i = 0, e = NumMultiprocessors; i < e; ++i)
            {
                multiprocessors[i] = CPUMultiprocessor.Create(
                    this,
                    i,
                    UsesSequentialExecution);
            }

            if (!description.Equals(CPUDevice.Implicit))
                Bind();
            Init(context.DefautltILBackend);
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the current mode.
        /// </summary>
        public CPUAcceleratorMode Mode { get; }

        /// <summary>
        /// Returns the current thread priority.
        /// </summary>
        public ThreadPriority ThreadPriority { get; }

        /// <summary>
        /// What <see cref="Accelerator.CurrentType"/> is in the kernels that run here: another
        /// accelerator's type when it runs some of its launches on this one (Velocity).
        /// </summary>
        internal AcceleratorType KernelsCurrentType { get; set; } = AcceleratorType.CPU;

        /// <summary>
        /// The accelerator that runs some of its launches on this one (Velocity), or null.
        /// </summary>
        internal Accelerator? LaunchesFor { get; set; }

        /// <inheritdoc/>
        public override LaunchMeasurement MeasureLaunches() => MeasureLaunchesWithMarkers();

        /// <summary>
        /// Returns true if the current accelerator uses a simulated sequential execution
        /// mechanism. This is particularly useful to simplify debugging. Note that
        /// different threads for distinct multiprocessors may still run in parallel.
        /// </summary>
        public bool UsesSequentialExecution { get; }

        /// <summary>
        /// Returns the number of threads.
        /// </summary>
        public int NumThreads { get; }

        /// <summary>
        /// Returns true if running in a WASM (browser) environment.
        /// </summary>
        internal bool IsWasm { get; }

        /// <summary>
        /// Returns the IL backend of this accelerator.
        /// </summary>
        internal new ILBackend Backend => base.Backend.AsNotNullCast<ILBackend>();

        #endregion

        #region Methods

        /// <inheritdoc/>
        public override TExtension CreateExtension<
            TExtension,
            TExtensionProvider>(TExtensionProvider provider) =>
            provider.CreateCPUExtension(this);

        /// <inheritdoc/>
        protected override MemoryBuffer AllocateRawInternal(
            long length,
            int elementSize,
            int bitsPerElement) =>
            CPUMemoryBuffer.Create(this, length, elementSize, bitsPerElement);

        /// <summary>
        /// Loads the given kernel.
        /// </summary>
        /// <param name="kernel">The kernel to load.</param>
        /// <param name="customGroupSize">The custom group size.</param>
        /// <returns>The loaded kernel</returns>
        private CPUKernel LoadKernel(CompiledKernel kernel, int customGroupSize)
        {
            if (kernel == null)
                throw new ArgumentNullException(nameof(kernel));
            if (!(kernel is ILCompiledKernel ilKernel))
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.NotSupportedKernel);
            }

            var launcherMethod = GenerateKernelLauncherMethod(
                ilKernel,
                customGroupSize);
            return new CPUKernel(
                this,
                kernel,
                launcherMethod,
                ilKernel.ExecutionHandler);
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
            kernelInfo = new KernelInfo(WarpSize, NumThreads / WarpSize);
            return result;
        }

        /// <summary cref="Accelerator.CreateStreamInternal()"/>
        protected override AcceleratorStream CreateStreamInternal() =>
            new CPUStream(this);

        /// <summary cref="Accelerator.Synchronize"/>
        protected override void SynchronizeInternal() { }

        /// <summary cref="Accelerator.OnBind"/>
        protected override void OnBind() { }

        /// <summary cref="Accelerator.OnUnbind"/>
        protected override void OnUnbind() { }

        #endregion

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

        #region Launch Methods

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
            ILCompiledKernel kernel,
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

            using var scopedLock = entryPoint.CreateLauncherMethod(
                Context.RuntimeSystem,
                out var launcher);
            var emitter = new ILEmitter(launcher.ILGenerator);

            // Pretend to map kernel arguments (like a GPU accelerator would perform).
            var argumentMapper = Backend.ArgumentMapper;
            argumentMapper.Map(entryPoint);

            var cpuKernel = emitter.DeclareLocal(typeof(CPUKernel));
            KernelLauncherBuilder.EmitLoadKernelArgument<CPUKernel, ILEmitter>(
                Kernel.KernelInstanceParamIdx, emitter);
            emitter.Emit(LocalOperation.Store, cpuKernel);

            // Create an instance of the custom task type
            var task = emitter.DeclareLocal(kernel.TaskType);
            {
                emitter.Emit(LocalOperation.Load, cpuKernel);
                emitter.EmitCall(CPUKernel.GetKernelExecutionDelegate);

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

                // Create new task object
                emitter.EmitNewObject(kernel.TaskConstructor);

                // Store task
                emitter.Emit(LocalOperation.Store, task);
            }

            // Assign parameters
            var parameters = entryPoint.Parameters;
            for (int i = 0, e = parameters.Count; i < e; ++i)
            {
                emitter.Emit(LocalOperation.Load, task);
                emitter.Emit(ArgumentOperation.Load, i + Kernel.KernelParameterOffset);
                if (parameters.IsByRef(i))
                    emitter.Emit(OpCodes.Ldobj, parameters[i]);
                emitter.Emit(OpCodes.Stfld, kernel.TaskArgumentMapping[i]);
            }

            // Launch task: ((CPUKernel)kernel).Launch(task) - the kernel knows whether its lanes are
            // independent (see CPUKernel.LaneIndependent), which selects the accelerator's launch path.
            emitter.Emit(LocalOperation.Load, cpuKernel);
            emitter.Emit(LocalOperation.Load, task);
            emitter.EmitCall(
                typeof(CPUKernel).GetMethod(
                    nameof(CPUKernel.Launch),
                    BindingFlags.NonPublic | BindingFlags.Instance)
                .AsNotNull());

            // End of launch method
            emitter.Emit(OpCodes.Ret);
            emitter.Finish();

            return launcher.Finish();
        }

        #endregion

        #region Execution Methods

        /// <summary>
        /// False once the accelerator is disposed: the runtime threads exit.
        /// </summary>
        internal bool IsRunning => running;

        /// <summary>
        /// Called by the last thread of a multiprocessor to finish the current launch; the last multiprocessor
        /// releases the launcher.
        /// </summary>
        internal void MultiprocessorFinished()
        {
            if (Interlocked.Decrement(ref pendingMultiprocessors) == 0)
                launchFinished.Set();
        }

        /// <summary>
        /// Lane-independent launches of at most this many lane invocations (grid groups x group size)
        /// run inline on the launching thread; larger ones are split across the multiprocessors on the
        /// thread pool. See <see cref="Launch(CPUAcceleratorTask, bool)"/>.
        /// </summary>
        public static int LaneLoopInlineMaxWorkItems { get; set; } = 256;

        /// <summary>
        /// Forces every launch onto the cooperative lane-thread path (diagnostic / A-B control for the
        /// lane-loop path). Default false.
        /// </summary>
        public static bool DisableLaneLoop { get; set; }

        /// <summary>
        /// Launches taken through the lane-loop path since process start (diagnostic; lets a test prove
        /// which path a kernel ran on).
        /// </summary>
        public static long LaneLoopLaunchCount => Interlocked.Read(ref laneLoopLaunchCount);
        private static long laneLoopLaunchCount;

        /// <summary>
        /// Set while the current thread launches only a part of a kernel's threads: those with a linear index in this
        /// range (see <see cref="VelocityKernel"/>'s trials). Only for launches of one dimension of a kernel for which
        /// <see cref="CanLaunchPart"/> is true.
        /// </summary>
        [ThreadStatic]
        internal static (int First, int End)? LaunchPart;

        /// <summary>
        /// True if a launch of the kernel can be divided (see <see cref="LaunchPart"/>).
        /// </summary>
        internal bool CanLaunchPart(Kernel kernel) =>
            kernel is CPUKernel { LaneIndependent: true } && UsesSequentialExecution && !IsWasm && !DisableLaneLoop;

        /// <summary>
        /// Launches the part of a lane-independent task that <see cref="LaunchPart"/> names.
        /// </summary>
        private void LaunchPartOf(CPUAcceleratorTask task, int first, int end)
        {
            int groupSize = task.GroupDim.Size;
            int gridStart = first / groupSize;
            int gridEnd = Math.Min(task.GridDim.Size, IntrinsicMath.DivRoundUp(end, groupSize));
            int numGroups = gridEnd - gridStart;
            if (numGroups <= 0)
                return;
            int numProcessors = multiprocessors.Length;
            if (numProcessors == 1 || numGroups == 1 || (long)numGroups * groupSize <= LaneLoopInlineMaxWorkItems)
            {
                multiprocessors[0].ExecuteLaneLoop(task, gridStart, gridEnd, first, end);
                return;
            }
            int chunk = IntrinsicMath.DivRoundUp(numGroups, numProcessors);
            Parallel.For(0, numProcessors, i =>
            {
                int start = gridStart + i * chunk;
                multiprocessors[i].ExecuteLaneLoop(task, start, Math.Min(gridEnd, start + chunk), first, end);
            });
        }

        /// <summary>
        /// Launches a task, choosing the execution path from the kernel's lane independence.
        /// </summary>
        /// <param name="task">The task to launch.</param>
        /// <param name="laneIndependent">
        /// True if the kernel's lanes never interact (<see cref="CPUKernel.LaneIndependent"/>).
        /// </param>
        /// <remarks>
        /// A lane-independent kernel under cooperative (sequential-within-group) execution runs its lanes
        /// in a plain loop (<see cref="CPUMultiprocessor.ExecuteLaneLoop"/>): the same lane order the
        /// cooperative lane threads produce, without waking them. Small grids run inline on the calling
        /// thread; larger ones are split into one grid chunk per multiprocessor - the same chunking and
        /// parallelism as the lane-thread path - and run on the thread pool. Everything else (kernels with
        /// barriers/shuffles/shared memory, explicit Parallel mode, the browser) takes the original path.
        /// </remarks>
        internal void Launch(CPUAcceleratorTask task, bool laneIndependent)
        {
            if (!laneIndependent || !UsesSequentialExecution || IsWasm || DisableLaneLoop)
            {
                Launch(task);
                return;
            }

            taskConcurrencyLimit.Wait();
            try
            {
                if (LaunchPart is { } part)
                {
                    LaunchPartOf(task, part.First, part.End);
                    return;
                }
                Interlocked.Increment(ref laneLoopLaunchCount);
                int linearGridDim = task.GridDim.Size;
                long workItems = (long)linearGridDim * task.GroupDim.Size;
                int numProcessors = multiprocessors.Length;
                if (numProcessors == 1 || linearGridDim == 1 || workItems <= LaneLoopInlineMaxWorkItems)
                {
                    multiprocessors[0].ExecuteLaneLoop(task, 0, linearGridDim);
                }
                else
                {
                    int chunk = IntrinsicMath.DivRoundUp(linearGridDim, numProcessors);
                    Parallel.For(0, numProcessors, i =>
                    {
                        int start = i * chunk;
                        multiprocessors[i].ExecuteLaneLoop(
                            task, start, Math.Min(linearGridDim, start + chunk));
                    });
                }
            }
            finally
            {
                taskConcurrencyLimit.Release();
            }
        }

        /// <summary>
        /// Launches the given accelerator task on this accelerator.
        /// </summary>
        /// <param name="task">The task to launch.</param>
        internal void Launch(CPUAcceleratorTask task)
        {
            Debug.Assert(task != null, "Invalid accelerator task");

            if (task.GridDim.LongSize == 0)
                return;

            if (IsWasm)
            {
                // WASM: execute inline on the calling thread
                foreach (var multiprocessor in multiprocessors)
                    multiprocessor.ExecuteInline(task);
                return;
            }

            taskConcurrencyLimit.Wait();
            try
            {
                // Only the multiprocessors that get groups take part (each runs one chunk of the grid, see
                // CPUMultiprocessor.ExecuteThread); the others are not woken
                int linearGridDim = task.GridDim.Size;
                if (linearGridDim <= 0)
                    return;
                int gridChunkSize = IntrinsicMath.DivRoundUp(linearGridDim, NumMultiprocessors);
                int activeProcessors = Math.Min(
                    NumMultiprocessors,
                    IntrinsicMath.DivRoundUp(linearGridDim, gridChunkSize));
                for (int i = 0; i < activeProcessors; ++i)
                    multiprocessors[i].InitLaunch(task);

                // Launch: every multiprocessor wakes its group's threads
                launchFinished.Reset();
                Volatile.Write(ref pendingMultiprocessors, activeProcessors);
                Interlocked.MemoryBarrier();
                for (int i = 0; i < activeProcessors; ++i)
                    multiprocessors[i].Publish(task);

                // Wait for the result
                launchFinished.Wait();

                // Reset all groups
                for (int i = 0; i < activeProcessors; ++i)
                    multiprocessors[i].FinishLaunch();
            }
            finally
            {
                taskConcurrencyLimit.Release();
            }
        }

        #endregion

        #region Occupancy

        /// <summary cref="Accelerator.EstimateMaxActiveGroupsPerMultiprocessor(
        /// Kernel, int, int)"/>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes) =>
            kernel is CPUKernel
            ? NumThreads / groupSize
            : throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, Func{int, int}, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            int maxGroupSize,
            out int minGridSize)
        {
            if (!(kernel is CPUKernel))
                throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

            // Estimation
            minGridSize = NumThreads;
            return 1;
        }

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, int, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int minGridSize)
        {
            if (!(kernel is CPUKernel))
                throw new NotSupportedException(RuntimeErrorMessages.NotSupportedKernel);

            // Estimation
            minGridSize = NumThreads;
            return 1;
        }

        #endregion

        #region Page Lock Scope

        /// <inheritdoc/>
        protected unsafe override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(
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

            if (IsWasm)
            {
                // WASM: no threads or barriers to dispose
                foreach (var multiprocessor in multiprocessors)
                    multiprocessor.Dispose();
                return;
            }

            // Dispose task engine: every runtime thread wakes, sees it stopped and exits
            running = false;
            Interlocked.MemoryBarrier();
            foreach (var multiprocessor in multiprocessors)
                multiprocessor.WakeForShutdown();

            // Dispose all multiprocessors
            foreach (var multiprocessor in multiprocessors)
                multiprocessor.Dispose();

            // Dispose events
            launchFinished.Dispose();
            taskConcurrencyLimit.Dispose();
        }

        #endregion
    }
}

#pragma warning restore CA1508 // Avoid dead conditional code
