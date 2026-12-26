// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2021-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPUMultiprocessor.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using ThreadState = System.Threading.ThreadState;

namespace ILGPU.Runtime.CPU
{
    /// <summary>
    /// Represents an abstract GPU multiprocessor simulated on the CPU.
    /// </summary>
    abstract partial class CPUMultiprocessor : DisposeBase
    {
        #region Static

        /// <summary>
        /// Creates a new CPU multiprocessor instance.
        /// </summary>
        /// <param name="accelerator">The parent accelerator.</param>
        /// <param name="processorIndex">The index of the multiprocessor.</param>
        /// <param name="usesSequentialProcessing">
        /// True, if this multiprocessor uses a sequential execution policy that executes
        /// a single thread at a time to improve the debugging experience.
        /// </param>
        /// <returns>The created multiprocessor.</returns>
        public static CPUMultiprocessor Create(
            CPUAccelerator accelerator,
            int processorIndex,
            bool usesSequentialProcessing)
        {
#if NET10_0_OR_GREATER
            if (OperatingSystem.IsBrowser())
                return new WasmProcessor(accelerator, processorIndex);
#endif
            return usesSequentialProcessing
                ? new SequentialProcessor(accelerator, processorIndex) as CPUMultiprocessor
                : new ParallelProcessor(accelerator, processorIndex);
        }

        #endregion

        #region Instance

        // Execution threads

        private readonly Thread[] threads;
        private readonly CPURuntimeGroupContext groupContext;

        /// <summary>
        /// One launch on this multiprocessor: the task and the threads that have not finished it. A new object per
        /// launch, so a thread compares references to know whether it has run the current launch.
        /// </summary>
        private sealed class LaunchSlot
        {
            public LaunchSlot(CPUAcceleratorTask task, int participants)
            {
                Task = task;
                Remaining = participants;
            }

            public readonly CPUAcceleratorTask Task;
            public int Remaining;
        }

        /// <summary>
        /// The current launch (null between launches). Each runtime thread waits on its own monitor in
        /// <see cref="wakeLocks"/> until this changes: a launch wakes exactly the threads it needs, and nothing
        /// else. (It used to be one accelerator-wide monitor woken with PulseAll, then a start and an end barrier
        /// across all of the multiprocessor's threads: every thread of every multiprocessor woke and convoyed
        /// through that lock on every launch, about 15 ms per launch of a kernel with a group barrier on 12
        /// multiprocessors x 64 threads, even for one group. Measured 2026-11-15: 99% of the CPU time of such
        /// launches was in that wait and those barriers.)
        /// </summary>
        private volatile LaunchSlot? launchSlot;

        /// <summary>
        /// Per-thread monitors a launch pulses to wake its threads (see <see cref="launchSlot"/>).
        /// </summary>
        private readonly object[] wakeLocks;
        private readonly CPURuntimeWarpContext[] warpContexts;

        // General execution management

        private volatile int maxNumLaunchedThreadsPerGroup;

        /// <summary>
        /// Creates a new CPU multiprocessor.
        /// </summary>
        /// <param name="accelerator">The parent accelerator.</param>
        /// <param name="processorIndex">The index of the multiprocessor.</param>
        protected CPUMultiprocessor(
            CPUAccelerator accelerator,
            int processorIndex,
            bool skipThreadCreation = false)
        {
            Accelerator = accelerator;
            ProcessorIndex = processorIndex;

            // Setup all warp and group contexts
            NumWarpsPerMultiprocessor = MaxNumThreadsPerMultiprocessor / WarpSize;
            warpContexts = new CPURuntimeWarpContext[NumWarpsPerMultiprocessor];
            groupContext = new CPURuntimeGroupContext(this);
            for (int i = 0; i < NumWarpsPerMultiprocessor; ++i)
                warpContexts[i] = new CPURuntimeWarpContext(this, WarpSize);
            wakeLocks = new object[MaxNumThreadsPerMultiprocessor];
            for (int i = 0; i < wakeLocks.Length; ++i)
                wakeLocks[i] = new object();

            if (skipThreadCreation)
            {
                // WASM mode: no threads needed
                threads = Array.Empty<Thread>();
                maxNumLaunchedThreadsPerGroup = 0;
                return;
            }

            // Instantiate all runtime threads
            threads = new Thread[MaxNumThreadsPerMultiprocessor];
            Parallel.For(0, MaxNumThreadsPerMultiprocessor, i =>
            {
                var thread = threads[i] = new Thread(ExecuteThread)
                {
                    IsBackground = true,
                    Priority = Accelerator.ThreadPriority,
                };
                thread.Name = $"ILGPU_{Accelerator.InstanceId}_CPU_{ProcessorIndex}_{i}";
            });

            // Start or delay the creation of runtime threads
            if (MaxNumThreadsPerMultiprocessor <= 32)
                StartOrContinueRuntimeThreads(MaxNumThreadsPerMultiprocessor);
            else
                maxNumLaunchedThreadsPerGroup = 0;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated accelerator.
        /// </summary>
        public CPUAccelerator Accelerator { get; }

        /// <summary>
        /// The maximum number of threads on this multiprocessor.
        /// </summary>
        public int MaxNumThreadsPerMultiprocessor =>
            Accelerator.MaxNumThreadsPerMultiprocessor;

        /// <summary>
        /// The maximum number of threads per group.
        /// </summary>
        public int MaxNumThreadsPerGroup => Accelerator.MaxNumThreadsPerGroup;

        /// <summary>
        /// Returns the warp size of this multiprocessor.
        /// </summary>
        public int WarpSize => Accelerator.WarpSize;

        /// <summary>
        /// Returns the number of warps per multiprocessor.
        /// </summary>
        public int NumWarpsPerMultiprocessor { get; }

        /// <summary>
        /// Returns the processor index.
        /// </summary>
        public int ProcessorIndex { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Starts all required runtime threads.
        /// </summary>
        /// <param name="groupSize">The group size to use.</param>
        private void StartOrContinueRuntimeThreads(int groupSize)
        {
            if (maxNumLaunchedThreadsPerGroup >= groupSize)
                return;

            // Launch all threads that we need for processing
            for (
                int threadIdx = maxNumLaunchedThreadsPerGroup;
                threadIdx < groupSize;
                ++threadIdx)
            {
                int globalThreadIdx = ProcessorIndex * MaxNumThreadsPerMultiprocessor
                    + threadIdx;
                threads[threadIdx].Start(globalThreadIdx);
            }

            // Update the number of launched threads
            maxNumLaunchedThreadsPerGroup = groupSize;
        }

        /// <summary>
        /// Setups all runtime classes related to <see cref="CPURuntimeGroupContext"/>
        /// and <see cref="CPURuntimeWarpContext"/>.
        /// </summary>
        /// <param name="task">The current CPU task.</param>
        private void SetupRuntimeClasses(CPUAcceleratorTask task)
        {
            // Setup groups contexts
            int groupSize = task.GroupDim.Size;
            int numWarps = IntrinsicMath.DivRoundUp(groupSize, WarpSize);

            if (numWarps * WarpSize > MaxNumThreadsPerGroup)
            {
                throw new NotSupportedException(string.Format(
                    RuntimeErrorMessages.NotSupportedTotalGroupSize,
                    MaxNumThreadsPerGroup));
            }

            // Initialize the associated group context
            groupContext.Initialize(
                task.GridDim,
                task.GroupDim,
                task.DynamicSharedMemoryConfig);

            // Initialize each involved warp context
            for (int i = 0, e = numWarps - 1; i < e; ++i)
                warpContexts[i].Initialize(WarpSize);

            int lastWarpSize = groupSize % WarpSize == 0
                ? WarpSize
                : groupSize % WarpSize;
            warpContexts[numWarps - 1].Initialize(lastWarpSize);
        }

        /// <summary>
        /// Initializes the launch process of the given task.
        /// </summary>
        /// <param name="task">The task to launch.</param>
        public void InitLaunch(CPUAcceleratorTask task)
        {
            Debug.Assert(task != null, "Invalid accelerator task");

            SetupRuntimeClasses(task);
            StartOrContinueRuntimeThreads(task.GroupDim.Size);
            BeginLaunch(task);
        }

        /// <summary>
        /// Starts the launch prepared by <see cref="InitLaunch"/>: wakes the group's threads (and no others).
        /// When the last of them has finished it calls <see cref="CPUAccelerator.MultiprocessorFinished"/>.
        /// </summary>
        /// <param name="task">The task to run.</param>
        public void Publish(CPUAcceleratorTask task)
        {
            int participants = task.GroupDim.Size;
            launchSlot = new LaunchSlot(task, participants);
            for (int i = 0; i < participants; ++i)
            {
                lock (wakeLocks[i])
                    Monitor.Pulse(wakeLocks[i]);
            }
        }

        /// <summary>
        /// Wakes every runtime thread so it sees that the accelerator stopped and exits.
        /// </summary>
        public void WakeForShutdown()
        {
            foreach (var wakeLock in wakeLocks)
            {
                lock (wakeLock)
                    Monitor.PulseAll(wakeLock);
            }
        }

        /// <summary>
        /// Finishes a kernel launch (after all of its threads finished).
        /// </summary>
        public void FinishLaunch()
        {
            launchSlot = null;
            groupContext.TearDown();
        }

        /// <summary>
        /// Entry point for a single processing thread.
        /// </summary>
        /// <param name="arg">The absolute thread index.</param>
        private void ExecuteThread(object? arg)
        {
            // Get the current thread information
            int absoluteThreadIndex = (int)arg.AsNotNull();
            int threadIdx = absoluteThreadIndex % MaxNumThreadsPerMultiprocessor;

            // Setup a new thread context for this thread and initialize the lane index
            int laneIdx = threadIdx % WarpSize;
            int warpIdx = threadIdx / WarpSize;
            var threadContext = new CPURuntimeThreadContext(laneIdx, warpIdx)
            {
                LinearGroupIndex = threadIdx
            };
            threadContext.MakeCurrent();

            // Setup the current warp context as it always stays the same
            var warpContext = warpContexts[warpIdx];
            warpContext.MakeCurrent();

            // Setup the current group context as it always stays the same
            groupContext.MakeCurrent();

            var wakeLock = wakeLocks[threadIdx];
            LaunchSlot? lastSlot = null;
            for (; ; )
            {
                // Wait until a launch this thread has not run is published (Publish pulses this monitor), or the
                // accelerator stops. The check is under the monitor Publish pulses, so no wake-up is lost.
                LaunchSlot? slot;
                lock (wakeLock)
                {
                    while (((slot = launchSlot) is null || slot == lastSlot) && Accelerator.IsRunning)
                        Monitor.Wait(wakeLock);
                }
                if (!Accelerator.IsRunning)
                    break;
                lastSlot = slot;
                var task = slot!.Task;

                // Not a thread of this launch's groups (a spurious wake-up): nothing to do or to report
                int groupSize = task.GroupDim.Size;
                if (threadIdx >= groupSize)
                    continue;

                // Setup the current group index
                threadContext.GroupIndex = Stride3D.DenseXY.ReconstructFromElementIndex(
                    threadIdx,
                    task.GroupDim);
                Thread.MemoryBarrier();
                Runtime.Accelerator.SetManagedCurrentType(Accelerator.KernelsCurrentType);

                try
                {
                    var launcher = task.KernelExecutionDelegate;

                    // Split the grid into different chunks that will be processed
                    // by the available multiprocessors
                    int linearGridDim = task.GridDim.Size;
                    int gridChunkSize = IntrinsicMath.DivRoundUp(
                        linearGridDim,
                        Accelerator.NumMultiprocessors);
                    int gridOffset = gridChunkSize * ProcessorIndex;
                    for (
                        int i = gridOffset, e = gridOffset + gridChunkSize;
                        i < e;
                        ++i)
                    {
                        BeginThreadProcessing();
                        try
                        {
                            // Setup the current grid index
                            threadContext.GridIndex = Stride3D.DenseXY
                                .ReconstructFromElementIndex(
                                i,
                                task.GridDim);

                            // Invoke the actual kernel launcher with the index of this grid / group
                            // position (CPUAcceleratorTask.UserLinearIndex; -1 = outside the extent)
                            int globalIndex = task.UserLinearIndex(
                                threadContext.GridIndex,
                                threadContext.GroupIndex);
                            if (globalIndex >= 0)
                                launcher(task, globalIndex);
                        }
                        finally
                        {
                            EndThreadProcessing();
                        }
                    }
                }
                finally
                {
                    // The last thread of this multiprocessor to finish reports it; this is the thread's last touch
                    // of the launch (the launcher tears it down after every multiprocessor reported)
                    Thread.MemoryBarrier();
                    if (Interlocked.Decrement(ref slot.Remaining) == 0)
                        Accelerator.MultiprocessorFinished();
                }
            }
        }

        /// <summary>
        /// Executes a task inline on the calling thread (WASM mode).
        /// </summary>
        /// <param name="task">The task to execute.</param>
        public virtual void ExecuteInline(CPUAcceleratorTask task) { }

        /// <summary>
        /// Lane contexts reused by <see cref="ExecuteLaneLoop"/>: one per lane of a group, with the lane,
        /// warp and linear-group indices fixed at construction.
        /// </summary>
        private CPURuntimeThreadContext[] laneLoopContexts = Array.Empty<CPURuntimeThreadContext>();

        /// <summary>
        /// Set while <see cref="ExecuteLaneLoop"/> runs lanes on the calling thread; a barrier reached in
        /// that state cannot be honored and fails loud (see <see cref="ThrowIfLaneLoopBarrier"/>).
        /// </summary>
        private volatile bool laneLoopActive;

        /// <summary>
        /// Runs grid groups [<paramref name="gridStart"/>, <paramref name="gridEnd"/>) of a LANE-INDEPENDENT
        /// task on the calling thread: every lane of a group in turn, as a plain loop.
        /// </summary>
        /// <remarks>
        /// For a kernel without barriers, warp shuffles, broadcasts or shared memory
        /// (<see cref="CPUKernel.LaneIndependent"/>), this is exactly the order the cooperative scheduler
        /// already produces - the baton moves only at the start and end of each lane - without its cost:
        /// waking one OS thread per lane per launch, a Monitor handoff per lane, and two cross-thread
        /// barriers per launch. MEASURED 2026-09-28: a 32-element kernel launch took 0.65 ms on the
        /// cooperative path (CUDA: 0.006 ms), which put a 10,240-step training loop at ~270 s.
        /// </remarks>
        /// <param name="task">The task to run.</param>
        /// <param name="gridStart">The first group.</param>
        /// <param name="gridEnd">The end of the groups.</param>
        /// <param name="firstThread">Threads with a smaller linear index do not run.</param>
        /// <param name="endThread">Threads with this linear index or a greater one do not run.</param>
        internal void ExecuteLaneLoop(
            CPUAcceleratorTask task,
            int gridStart,
            int gridEnd,
            int firstThread = 0,
            int endThread = int.MaxValue)
        {
            if (gridStart >= gridEnd)
                return;

            SetupRuntimeClasses(task);
            int groupSize = task.GroupDim.Size;
            var launcher = task.KernelExecutionDelegate;

            if (laneLoopContexts.Length < groupSize)
            {
                var contexts = new CPURuntimeThreadContext[groupSize];
                for (int t = 0; t < groupSize; ++t)
                {
                    contexts[t] = new CPURuntimeThreadContext(t % WarpSize, t / WarpSize)
                    {
                        LinearGroupIndex = t
                    };
                }
                laneLoopContexts = contexts;
            }
            for (int t = 0; t < groupSize; ++t)
            {
                laneLoopContexts[t].GroupIndex =
                    Stride3D.DenseXY.ReconstructFromElementIndex(t, task.GroupDim);
            }

            groupContext.MakeCurrent();
            laneLoopActive = true;
            // a thread of the caller or of the thread pool: it gets its own value back
            var typeBefore = Runtime.Accelerator.SetManagedCurrentType(Accelerator.KernelsCurrentType);
            try
            {
                for (int i = gridStart; i < gridEnd; ++i)
                {
                    var gridIndex = Stride3D.DenseXY.ReconstructFromElementIndex(i, task.GridDim);
                    for (int t = 0; t < groupSize; ++t)
                    {
                        // the index of this grid / group position; a padding lane (outside the extent) can sit in the
                        // middle of a 2D/3D launch, at the end of each row, so it is skipped, not the end of the loop
                        var lane = laneLoopContexts[t];
                        int globalIndex = task.UserLinearIndex(gridIndex, lane.GroupIndex);
                        if (globalIndex < firstThread || globalIndex >= endThread)
                            continue;
                        lane.GridIndex = gridIndex;
                        lane.MakeCurrent();
                        warpContexts[t / WarpSize].MakeCurrent();
                        launcher(task, globalIndex);
                    }
                }
            }
            finally
            {
                Runtime.Accelerator.SetManagedCurrentType(typeBefore);
                laneLoopActive = false;
                groupContext.TearDown();
            }
        }

        /// <summary>
        /// Throws if a barrier is reached inside <see cref="ExecuteLaneLoop"/>. Lanes there run one after
        /// another to completion, so a barrier could never be satisfied; reaching one means the kernel was
        /// classified lane-independent wrongly, and a loud failure beats a silently wrong result.
        /// </summary>
        protected void ThrowIfLaneLoopBarrier()
        {
            if (laneLoopActive)
            {
                throw new InvalidOperationException(
                    "A group/warp barrier was reached in a kernel the CPU backend classified as " +
                    "lane-independent (no barriers, shuffles, broadcasts or shared memory in its IR). " +
                    "This is an ILGPU bug in ILBackend.UsesLaneCooperation - please report the kernel.");
            }
        }

        #endregion

        #region Internal Execution Methods

        /// <summary>
        /// Begins a accelerator task.
        /// </summary>
        /// <param name="task">The task to launch.</param>
        protected abstract void BeginLaunch(CPUAcceleratorTask task);

        /// <summary>
        /// Begins processing of the current thread.
        /// </summary>
        protected abstract void BeginThreadProcessing();

        /// <summary>
        /// The current thread has returned from the kernel: its group does not wait for it any more, neither at a group
        /// barrier nor at a warp barrier. The next group of this multiprocessor begins when every thread of this one
        /// has returned.
        /// </summary>
        protected abstract void EndThreadProcessing();

        /// <summary>
        /// Waits for all threads in the current warp.
        /// </summary>
        /// <returns>The number of participating threads.</returns>
        public abstract int WarpBarrier();

        /// <summary>
        /// Waits for all threads in the current group.
        /// </summary>
        /// <returns>The number of participating threads.</returns>
        public abstract int GroupBarrier();

        #endregion

        #region IDisposable

        /// <inheritdoc/>
        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var thread in threads)
                {
                    if ((thread.ThreadState & ThreadState.Unstarted) !=
                        ThreadState.Unstarted)
                    {
                        thread.Join();
                    }
                }
                groupContext.Dispose();
                foreach (var warp in warpContexts)
                    warp.Dispose();
            }
            base.Dispose(disposing);
        }

        #endregion
    }

    partial class CPUMultiprocessor
    {
        #region Nested Types

        /// <summary>
        /// A sequential multiprocessor.
        /// </summary>
        private sealed class SequentialProcessor : CPUMultiprocessor
        {
            #region Nested Types

            /// <summary>
            /// What a thread of the current group is doing.
            /// </summary>
            private enum ThreadStatus : byte
            {
                /// <summary>
                /// It runs, or it can run as soon as it is its turn.
                /// </summary>
                Ready,

                /// <summary>
                /// It waits for the other threads of its group.
                /// </summary>
                AtGroupBarrier,

                /// <summary>
                /// It waits for the other threads of its warp.
                /// </summary>
                AtWarpBarrier,

                /// <summary>
                /// It has returned from the kernel.
                /// </summary>
                Returned,
            }

            /// <summary>
            /// The barrier of a group or of a warp.
            /// </summary>
            private struct BarrierState
            {
                /// <summary>
                /// The threads that have not returned from the kernel: the ones a barrier waits for.
                /// </summary>
                public int Participants;

                /// <summary>
                /// The threads that have reached the barrier.
                /// </summary>
                public int Waiting;

                /// <summary>
                /// The number of participants when the barrier opened last. A thread reads it when it goes on, and by
                /// then others can have returned already.
                /// </summary>
                public int Released;
            }

            #endregion

            #region Instance

            // One thread runs at a time: the one whose turn it is. Only that thread reads and changes the state below, so
            // it needs no lock; handing on the turn publishes it.

            /// <summary>
            /// The status of each thread of the current group.
            /// </summary>
            private readonly ThreadStatus[] status;

            /// <summary>
            /// The barrier of the current group.
            /// </summary>
            private BarrierState groupBarrier;

            /// <summary>
            /// The barrier of each warp of the current group.
            /// </summary>
            private readonly BarrierState[] warpBarriers;

            /// <summary>
            /// The index of the thread whose turn it is.
            /// </summary>
            private volatile int activeThreadIndex;

            /// <summary>
            /// A monitor per thread, to wake EXACTLY the thread that gets the turn. (A shared monitor with
            /// Monitor.PulseAll wakes all N threads every time, O(N^2) per barrier: about 77 s for a launch of a kernel
            /// with many barriers.)
            /// </summary>
            private readonly object[] threadLocks;

            /// <summary>
            /// Creates a new sequential processor.
            /// </summary>
            public SequentialProcessor(CPUAccelerator accelerator, int processorIndex)
                : base(accelerator, processorIndex)
            {
                status = new ThreadStatus[MaxNumThreadsPerMultiprocessor];
                warpBarriers = new BarrierState[NumWarpsPerMultiprocessor];
                threadLocks = new object[MaxNumThreadsPerMultiprocessor];
                for (int i = 0; i < threadLocks.Length; ++i)
                    threadLocks[i] = new object();
            }

            #endregion

            #region Helper Methods

            /// <summary>
            /// All threads of the next group can run.
            /// </summary>
            private void BeginGroup()
            {
                int groupSize = groupContext.GroupSize;
                Array.Clear(status, 0, groupSize);
                groupBarrier = new BarrierState { Participants = groupSize };
                for (int first = 0; first < groupSize; first += WarpSize)
                {
                    warpBarriers[first / WarpSize] = new BarrierState
                    {
                        Participants = Math.Min(WarpSize, groupSize - first)
                    };
                }
            }

            /// <summary>
            /// Opens a barrier if every thread it waits for has reached it.
            /// </summary>
            /// <param name="barrier">The barrier.</param>
            /// <param name="atBarrier">The status of the threads that wait at it.</param>
            /// <param name="firstThread">The first thread of the group or warp.</param>
            /// <param name="endThread">The end of its threads.</param>
            private void OpenIfComplete(
                ref BarrierState barrier,
                ThreadStatus atBarrier,
                int firstThread,
                int endThread)
            {
                if (barrier.Waiting == 0 || barrier.Waiting < barrier.Participants)
                    return;
                for (int i = firstThread; i < endThread; ++i)
                {
                    if (status[i] == atBarrier)
                        status[i] = ThreadStatus.Ready;
                }
                barrier.Waiting = 0;
                barrier.Released = barrier.Participants;
            }

            /// <summary>
            /// Opens the barrier of the group if every thread of it has reached it.
            /// </summary>
            private void OpenGroupBarrierIfComplete() =>
                OpenIfComplete(
                    ref groupBarrier,
                    ThreadStatus.AtGroupBarrier,
                    0,
                    groupContext.GroupSize);

            /// <summary>
            /// Opens the barrier of a warp if every thread of it has reached it.
            /// </summary>
            private void OpenWarpBarrierIfComplete(int warpIndex) =>
                OpenIfComplete(
                    ref warpBarriers[warpIndex],
                    ThreadStatus.AtWarpBarrier,
                    warpIndex * WarpSize,
                    Math.Min((warpIndex + 1) * WarpSize, groupContext.GroupSize));

            /// <summary>
            /// Determines the next thread that can run, in the order of the threads.
            /// </summary>
            /// <param name="threadIndex">The current thread.</param>
            private int GetNextThread(int threadIndex)
            {
                int groupSize = groupContext.GroupSize;
                for (int i = 1; i <= groupSize; ++i)
                {
                    int next = (threadIndex + i) % groupSize;
                    if (status[next] == ThreadStatus.Ready)
                        return next;
                }

                // Every thread waits, but not at the same barrier: some threads of a warp at a barrier of the warp, the
                // others at one of the group. No device defines that kernel; it goes on instead of waiting forever.
                for (int i = 1; i <= groupSize; ++i)
                {
                    int next = (threadIndex + i) % groupSize;
                    if (status[next] == ThreadStatus.Returned)
                        continue;
                    ref var barrier = ref groupBarrier;
                    if (status[next] == ThreadStatus.AtWarpBarrier)
                        barrier = ref warpBarriers[next / WarpSize];
                    --barrier.Waiting;
                    barrier.Released = barrier.Participants;
                    status[next] = ThreadStatus.Ready;
                    return next;
                }
                return threadIndex;
            }

            /// <summary>
            /// Hands on the turn. The caller must not touch the state of this processor after that.
            /// </summary>
            /// <param name="threadIndex">The current thread.</param>
            /// <param name="next">The thread that gets the turn.</param>
            private void HandOver(int threadIndex, int next)
            {
                // Commit memory operations
                Thread.MemoryBarrier();
                activeThreadIndex = next;
                if (next == threadIndex)
                    return;
                lock (threadLocks[next])
                    Monitor.Pulse(threadLocks[next]);
            }

            /// <summary>
            /// Waits until it is the turn of the current thread.
            /// </summary>
            /// <param name="threadIndex">The current thread.</param>
            private void WaitForTurn(int threadIndex)
            {
                // Wait on THIS thread's own monitor. The check of the volatile activeThreadIndex makes this robust to a
                // Pulse that comes before the Wait (then it never waits at all).
                lock (threadLocks[threadIndex])
                {
                    while (activeThreadIndex != threadIndex)
                        Monitor.Wait(threadLocks[threadIndex]);
                }
                Thread.MemoryBarrier();
            }

            #endregion

            #region Runtime Methods

            /// <summary>
            /// Begins the first group.
            /// </summary>
            protected override void BeginLaunch(CPUAcceleratorTask task)
            {
                BeginGroup();
                activeThreadIndex = 0;
            }

            /// <summary>
            /// Waits for the turn of this thread in the current group.
            /// </summary>
            protected override void BeginThreadProcessing() =>
                WaitForTurn(CPURuntimeThreadContext.Current.LinearGroupIndex);

            /// <summary>
            /// The current thread leaves its group; the last one begins the next group.
            /// </summary>
            protected override void EndThreadProcessing()
            {
                int threadIndex = CPURuntimeThreadContext.Current.LinearGroupIndex;
                int warpIndex = threadIndex / WarpSize;
                status[threadIndex] = ThreadStatus.Returned;
                --warpBarriers[warpIndex].Participants;
                if (--groupBarrier.Participants == 0)
                {
                    groupContext.FinishGroup();
                    BeginGroup();
                    HandOver(threadIndex, 0);
                    return;
                }

                // This thread may have been the last one the others were waiting for
                OpenWarpBarrierIfComplete(warpIndex);
                OpenGroupBarrierIfComplete();
                HandOver(threadIndex, GetNextThread(threadIndex));
            }

            /// <summary>
            /// Lets the other threads run until every thread of the warp has reached the barrier.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int WarpBarrier()
            {
                ThrowIfLaneLoopBarrier();

                int threadIndex = CPURuntimeThreadContext.Current.LinearGroupIndex;
                int warpIndex = threadIndex / WarpSize;
                status[threadIndex] = ThreadStatus.AtWarpBarrier;
                ++warpBarriers[warpIndex].Waiting;
                OpenWarpBarrierIfComplete(warpIndex);
                HandOver(threadIndex, GetNextThread(threadIndex));

                WaitForTurn(threadIndex);
                return warpBarriers[warpIndex].Released;
            }

            /// <summary>
            /// Lets the other threads run until every thread of the group has reached the barrier.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int GroupBarrier()
            {
                ThrowIfLaneLoopBarrier();

                int threadIndex = CPURuntimeThreadContext.Current.LinearGroupIndex;
                status[threadIndex] = ThreadStatus.AtGroupBarrier;
                ++groupBarrier.Waiting;
                OpenGroupBarrierIfComplete();
                HandOver(threadIndex, GetNextThread(threadIndex));

                WaitForTurn(threadIndex);
                return groupBarrier.Released;
            }

            #endregion
        }

        /// <summary>
        /// A parallel multiprocessor.
        /// </summary>
        private sealed class ParallelProcessor : CPUMultiprocessor
        {
            #region Nested Types

            /// <summary>
            /// A barrier that threads can leave.
            /// </summary>
            /// <remarks>
            /// Not <see cref="Barrier"/>: a thread that misses the event of its phase there looks again after 100 ms, and
            /// then after longer and longer times, up to 10 s.
            /// </remarks>
            private sealed class ThreadBarrier
            {
                private const int SpinCount = 35;

                private readonly object syncRoot = new object();
                private readonly Action? beforeOpening;
                private int participants;
                private int waiting;
                private int released;
                private volatile int phase;

                /// <summary>
                /// Creates a new barrier.
                /// </summary>
                /// <param name="beforeOpening">
                /// What the last thread that arrives does while the others still wait.
                /// </param>
                public ThreadBarrier(Action? beforeOpening = null)
                {
                    this.beforeOpening = beforeOpening;
                }

                /// <summary>
                /// Sets the number of threads this barrier waits for. No thread waits at it.
                /// </summary>
                public void Init(int numParticipants)
                {
                    lock (syncRoot)
                    {
                        participants = numParticipants;
                        waiting = 0;
                    }
                }

                /// <summary>
                /// Waits until every participant has arrived or left.
                /// </summary>
                /// <returns>The number of participants when it opened.</returns>
                public int SignalAndWait()
                {
                    int currentPhase;
                    lock (syncRoot)
                    {
                        if (++waiting == participants)
                        {
                            Open();
                            return released;
                        }
                        currentPhase = phase;
                    }

                    // The next phase cannot end without this thread, so released stays what it is until then. Giving way to
                    // the other threads a few times is much cheaper than sleeping: most groups have more threads than the
                    // machine has processors, and the ones that are still missing run meanwhile.
                    var spinner = new SpinWait();
                    for (int i = 0; i < SpinCount; ++i)
                    {
                        if (phase != currentPhase)
                            return released;
                        spinner.SpinOnce(sleep1Threshold: -1);
                    }
                    lock (syncRoot)
                    {
                        while (phase == currentPhase)
                            Monitor.Wait(syncRoot);
                    }
                    return released;
                }

                /// <summary>
                /// The current thread does not come to this barrier any more.
                /// </summary>
                public void Leave()
                {
                    lock (syncRoot)
                    {
                        if (--participants == waiting && waiting > 0)
                            Open();
                    }
                }

                private void Open()
                {
                    beforeOpening?.Invoke();
                    released = participants;
                    waiting = 0;
                    ++phase;
                    Monitor.PulseAll(syncRoot);
                }
            }

            #endregion

            #region Instance

            /// <summary>
            /// The barrier of the current group.
            /// </summary>
            private readonly ThreadBarrier groupBarrier = new ThreadBarrier();

            /// <summary>
            /// The barrier of each warp of the current group.
            /// </summary>
            private readonly ThreadBarrier[] warpBarriers;

            /// <summary>
            /// Where the threads that have returned from the kernel wait for the rest of their group.
            /// </summary>
            private readonly ThreadBarrier endOfGroup;

            /// <summary>
            /// Creates a new parallel processor.
            /// </summary>
            public ParallelProcessor(CPUAccelerator accelerator, int processorIndex)
                : base(accelerator, processorIndex)
            {
                warpBarriers = new ThreadBarrier[NumWarpsPerMultiprocessor];
                for (int i = 0, e = NumWarpsPerMultiprocessor; i < e; ++i)
                    warpBarriers[i] = new ThreadBarrier();

                // The last thread that returns prepares the next group
                endOfGroup = new ThreadBarrier(() =>
                {
                    groupContext.FinishGroup();
                    BeginGroup();
                });
            }

            #endregion

            #region Runtime Methods

            /// <summary>
            /// All threads of the next group take part in its barriers.
            /// </summary>
            private void BeginGroup()
            {
                int groupSize = groupContext.GroupSize;
                groupBarrier.Init(groupSize);
                for (int first = 0; first < groupSize; first += WarpSize)
                    warpBarriers[first / WarpSize].Init(Math.Min(WarpSize, groupSize - first));
            }

            /// <summary>
            /// Begins the first group.
            /// </summary>
            protected override void BeginLaunch(CPUAcceleratorTask task)
            {
                endOfGroup.Init(groupContext.GroupSize);
                BeginGroup();
            }

            /// <summary>
            /// Performs no operation.
            /// </summary>
            protected override void BeginThreadProcessing() { }

            /// <summary>
            /// The current thread leaves the barriers of its group and waits for the other threads to return.
            /// </summary>
            protected override void EndThreadProcessing()
            {
                warpBarriers[CPURuntimeThreadContext.Current.WarpIndex].Leave();
                groupBarrier.Leave();
                endOfGroup.SignalAndWait();
            }

            /// <summary>
            /// Waits for all threads of the current warp.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int WarpBarrier() =>
                warpBarriers[CPURuntimeThreadContext.Current.WarpIndex].SignalAndWait();

            /// <summary>
            /// Waits for all threads of the current group.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int GroupBarrier() => groupBarrier.SignalAndWait();

            #endregion
        }

        #endregion

        /// <summary>
        /// A WASM-compatible single-threaded multiprocessor.
        /// Executes all work inline on the calling thread without
        /// spawning any Thread objects.
        /// </summary>
        private sealed class WasmProcessor : CPUMultiprocessor
        {
            public WasmProcessor(CPUAccelerator accelerator, int processorIndex)
                : base(accelerator, processorIndex, skipThreadCreation: true)
            { }

            protected override void BeginLaunch(CPUAcceleratorTask task) { }
            protected override void BeginThreadProcessing() { }
            protected override void EndThreadProcessing() { }
            public override int WarpBarrier() => 1;
            public override int GroupBarrier() => 1;

            /// <summary>
            /// Executes the kernel inline on the calling thread.
            /// Iterates over all grid points and all threads per group
            /// assigned to this processor.
            /// </summary>
            public override void ExecuteInline(CPUAcceleratorTask task)
            {
                SetupRuntimeClasses(task);

                var launcher = task.KernelExecutionDelegate;
                int linearGridDim = task.GridDim.Size;
                int groupSize = task.GroupDim.Size;
                int gridChunkSize = IntrinsicMath.DivRoundUp(
                    linearGridDim, Accelerator.NumMultiprocessors);
                int gridOffset = gridChunkSize * ProcessorIndex;

                // Setup group context once
                groupContext.MakeCurrent();

                for (int i = gridOffset, e = gridOffset + gridChunkSize; i < e; ++i)
                {
                    if (i >= linearGridDim) break;

                    // Iterate over all threads in the group
                    for (int threadIdx = 0; threadIdx < groupSize; ++threadIdx)
                    {
                        int laneIdx = threadIdx % WarpSize;
                        int warpIdx = threadIdx / WarpSize;

                        var threadContext = new CPURuntimeThreadContext(
                            laneIdx: laneIdx, warpIndex: warpIdx)
                        {
                            LinearGroupIndex = threadIdx
                        };
                        threadContext.MakeCurrent();
                        warpContexts[warpIdx].MakeCurrent();

                        threadContext.GroupIndex = Stride3D.DenseXY
                            .ReconstructFromElementIndex(threadIdx, task.GroupDim);
                        threadContext.GridIndex = Stride3D.DenseXY
                            .ReconstructFromElementIndex(i, task.GridDim);

                        int globalIndex = task.UserLinearIndex(
                            threadContext.GridIndex,
                            threadContext.GroupIndex);
                        if (globalIndex >= 0)
                            launcher(task, globalIndex);
                    }
                }

                groupContext.TearDown();
            }
        }

    }
}
