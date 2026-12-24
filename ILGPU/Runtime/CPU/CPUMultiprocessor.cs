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
using System.Collections;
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
                    {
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
                            // This thread has already finished processing
                            FinishThreadProcessing();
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
        /// Ends a previously started processing task of the current thread.
        /// </summary>
        protected abstract void EndThreadProcessing();

        /// <summary>
        /// Finishes processing of the current thread.
        /// </summary>
        protected abstract void FinishThreadProcessing();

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
            #region Instance

            /// <summary>
            /// The internal activity set.
            /// </summary>
            private volatile BitArray activitySet = new BitArray(1024);

            /// <summary>
            /// Threads of the current group that have not finished. This is the barrier participant count.
            /// (activitySet.Count is the BIT ARRAY LENGTH - at least 1024 - not the number of set bits; returning
            /// it made every group report 1024 participants, so Group.BarrierAnd was false for any group smaller
            /// than 1024 threads. Fixed 2026-10-13, test PredicateBarrier_PopCountAndOr_MatchesReferenceTest.)
            /// </summary>
            private int activeThreadCount;

            /// <summary>
            /// The internal index of the currently active thread.
            /// </summary>
            private volatile int activeThreadIndex;

            /// <summary>
            /// Stable lock guarding <see cref="activitySet"/> scans/mutations and
            /// <see cref="activeThreadIndex"/>. (Do NOT lock on activitySet.SyncRoot - that
            /// object changes whenever activitySet is reallocated in BeginLaunch.)
            /// </summary>
            private readonly object scheduleLock = new object();

            /// <summary>
            /// Per-logical-thread monitors used to wake EXACTLY the next thread that takes
            /// the cooperative baton (O(1) targeted Monitor.Pulse), instead of a single shared
            /// monitor with Monitor.PulseAll (which woke all N threads on every handoff = O(N)
            /// spurious wakeups per handoff, O(N^2) per barrier - the cause of the ~77s/launch
            /// stall on barrier-heavy kernels). Sized to the MP's max thread count and reused.
            /// </summary>
            private readonly object[] threadLocks;

            /// <summary>
            /// Creates a new sequential processor.
            /// </summary>
            public SequentialProcessor(CPUAccelerator accelerator, int processorIndex)
                : base(accelerator, processorIndex)
            {
                threadLocks = new object[MaxNumThreadsPerMultiprocessor];
                for (int i = 0; i < threadLocks.Length; ++i)
                    threadLocks[i] = new object();
            }

            #endregion

            #region Helper Methods

            /// <summary>
            /// Puts the current thread into sleep mode (if there are some other threads
            /// being active) and wakes up the next thread.
            /// </summary>
            /// <param name="threadOffset">The absolute thread offset.</param>
            /// <param name="threadIndex">The current thread index.</param>
            /// <param name="threadDimension">The current number of threads.</param>
            private void ScheduleNextThread(
                int threadOffset,
                int threadIndex,
                int threadDimension)
            {
                // Commit memory operations
                Thread.MemoryBarrier();

                // Determine the next thread that might become active
                int next = -1;
                lock (scheduleLock)
                {
                    for (int i = 1; i < threadDimension; ++i)
                    {
                        // Compute absolute thread index
                        int index = threadOffset + ((threadIndex + i) % threadDimension);
                        if (activitySet[index])
                        {
                            // This thread can become active
                            next = index;
                            activeThreadIndex = index;
                            break;
                        }
                    }
                }

                // Wake EXACTLY that thread (O(1) targeted pulse). If no other thread is active
                // the baton stays with the caller (activeThreadIndex unchanged) - matching the
                // original behavior where its own next wait returns immediately.
                if (next >= 0)
                {
                    lock (threadLocks[next])
                        Monitor.Pulse(threadLocks[next]);
                }

                // Commit memory operations
                Thread.MemoryBarrier();
            }

            /// <summary>
            /// Waits for the current thread to become active.
            /// </summary>
            /// <param name="threadOffset">The absolute thread offset.</param>
            /// <param name="threadIndex">The current thread index.</param>
            /// <returns>The number of participating threads.</returns>
            private int WaitForThreadToBecomeActive(int threadOffset, int threadIndex)
            {
                // Adjust relative thread index
                threadIndex += threadOffset;

                // Wait on THIS thread's own monitor until it holds the baton. The while-recheck
                // of the volatile activeThreadIndex makes this robust to a Pulse that races ahead
                // of the Wait (if the baton already arrived, we never wait at all).
                lock (threadLocks[threadIndex])
                {
                    while (activeThreadIndex != threadIndex)
                        Monitor.Wait(threadLocks[threadIndex]);
                }

                // We have become active... continue processing. The participant count is the group's
                // unfinished threads (no consumer reads the warp-barrier result).
                return Volatile.Read(ref activeThreadCount);
            }

            #endregion

            #region Runtime Methods

            /// <summary>
            /// Initializes the internal activity set.
            /// </summary>
            protected override void BeginLaunch(CPUAcceleratorTask task)
            {
                int groupSize = task.GroupDim.Size;
                if (activitySet.Length < groupSize)
                    activitySet = new BitArray(groupSize);

                // Mark all threads as active and activate the first one
                activitySet.SetAll(true);
                Volatile.Write(ref activeThreadCount, groupSize);
                activeThreadIndex = 0;
            }

            /// <summary>
            /// Waits for the next thread to become active.
            /// </summary>
            protected override void BeginThreadProcessing() =>
                WaitForThreadToBecomeActive(
                    0,
                    CPURuntimeThreadContext.Current.LinearGroupIndex);

            /// <summary>
            /// Schedules the next thread in the waiting list.
            /// </summary>
            protected override void EndThreadProcessing() =>
                ScheduleNextThread(
                    0,
                    CPURuntimeThreadContext.Current.LinearGroupIndex,
                    groupContext.GroupSize);

            /// <summary>
            /// Removes the current thread from the activity set.
            /// </summary>
            protected override void FinishThreadProcessing()
            {
                // Remove the current thread from the set
                lock (scheduleLock)
                {
                    activitySet.Set(
                        CPURuntimeThreadContext.Current.LinearGroupIndex,
                        false);
                    Interlocked.Decrement(ref activeThreadCount);
                }
            }

            /// <summary>
            /// Schedules the next thread to become active while waiting for this
            /// thread to become active again.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int WarpBarrier()
            {
                ThrowIfLaneLoopBarrier();

                // Get warp thread index
                var currentContext = CPURuntimeThreadContext.Current;
                int threadOffset = currentContext.WarpIndex * WarpSize;
                int threadIndex = currentContext.LaneIndex;

                // We have hit an inter-group thread barrier that requires all other
                // threads to run until this point. The warp's OWN size: a group smaller than WarpSize (or its last,
                // partial warp) has fewer lanes, and scheduling over WarpSize handed the baton to a lane that does not
                // exist (activitySet keeps the bits of an earlier, larger launch set), so every thread waited forever: a
                // shuffle in a 4-thread group on the 8-wide CPU warp hung (WarpShuffleLanes_AlignedLaneGroups_SumAsClaimed).
                ScheduleNextThread(threadOffset, threadIndex, warpContexts[currentContext.WarpIndex].CurrentWarpSize);

                // Wait for this thread to become active
                return WaitForThreadToBecomeActive(threadOffset, threadIndex);
            }

            /// <summary>
            /// Schedules the next thread to become active while waiting for this
            /// thread to become active again.
            /// </summary>
            /// <returns>The number of participating threads.</returns>
            public override int GroupBarrier()
            {
                ThrowIfLaneLoopBarrier();

                // Get group thread index
                int threadIndex = CPURuntimeThreadContext.Current.LinearGroupIndex;

                // We have hit an inter-group thread barrier that requires all other
                // threads to run until this point
                ScheduleNextThread(0, threadIndex, groupContext.GroupSize);

                // Wait for this thread to become active
                return WaitForThreadToBecomeActive(0, threadIndex);
            }

            #endregion
        }

        /// <summary>
        /// A parallel multiprocessor.
        /// </summary>
        private sealed class ParallelProcessor : CPUMultiprocessor
        {
            #region Static

            /// <summary>
            /// Initializes a given barrier to ensure that the barrier has a sufficient
            /// number of participants.
            /// </summary>
            /// <param name="barrier">The barrier to initialize.</param>
            /// <param name="numParticipants">The number of desired participants.</param>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void InitBarrier(Barrier barrier, int numParticipants)
            {
                int currentBarrierCount = barrier.ParticipantCount;
                if (currentBarrierCount > numParticipants)
                    barrier.RemoveParticipants(currentBarrierCount - numParticipants);
                else if (currentBarrierCount < numParticipants)
                    barrier.AddParticipants(numParticipants - currentBarrierCount);
            }

            /// <summary>
            /// Invokes <see cref="Barrier.SignalAndWait()"/> on the given barrier while
            /// ensuring that all memory transactions have been committed. Furthermore,
            /// it determines the number of participating threads.
            /// </summary>
            /// <param name="barrier">The barrier to use.</param>
            /// <returns>The number of participating threads.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int PerformBarrier(Barrier barrier)
            {
                // Issue a thread memory barrier first to ensure that no IO operations
                // will be reorder across this barrier
                Thread.MemoryBarrier();

                // Determine the number of participants which can be smaller than the
                // current thread dimension. Note that it is safe to query the number of
                // participants at this point since no other RemoveParticipant operation
                // can be executed in parallel by construction.
                int numParticipants = barrier.ParticipantCount;

                // Wait for all other participants
                barrier.SignalAndWait();

                return numParticipants;
            }

            #endregion

            #region Instance

            /// <summary>
            /// The general barrier.
            /// </summary>
            private readonly Barrier barrier = new Barrier(0);

            /// <summary>
            /// Warp barriers for each warp.
            /// </summary>
            private readonly Barrier[] warpBarriers;

            /// <summary>
            /// Creates a new parallel processor.
            /// </summary>
            public ParallelProcessor(CPUAccelerator accelerator, int processorIndex)
                : base(accelerator, processorIndex)
            {
                // Initialize all warp barriers
                warpBarriers = new Barrier[NumWarpsPerMultiprocessor];
                for (int i = 0, e = NumWarpsPerMultiprocessor; i < e; ++i)
                    warpBarriers[i] = new Barrier(0);
            }

            #endregion

            #region Runtime Methods

            /// <summary>
            /// Ensures that the internal barriers are properly initialized.
            /// </summary>
            protected override void BeginLaunch(CPUAcceleratorTask task)
            {
                InitBarrier(barrier, task.GroupDim.Size);
                for (int i = 0, e = NumWarpsPerMultiprocessor; i < e; ++i)
                {
                    int currentWarpSize = warpContexts[i].CurrentWarpSize;
                    InitBarrier(warpBarriers[i], currentWarpSize);
                }
            }

            /// <summary>
            /// Performs no operation.
            /// </summary>
            protected override void BeginThreadProcessing() { }

            /// <summary>
            /// Waits for the internal barrier.
            /// </summary>
            protected override void EndThreadProcessing() => barrier.SignalAndWait();

            /// <summary>
            /// Removes a participant from the internal thread barrier.
            /// </summary>
            protected override void FinishThreadProcessing() =>
                barrier.RemoveParticipant();

            /// <summary>
            /// Waits for all threads of the current warp.
            /// </summary>
            public override int WarpBarrier()
            {
                // Determine the actual warp and perform the barrier operation
                int warpIndex = CPURuntimeThreadContext.Current.WarpIndex;
                return PerformBarrier(warpBarriers[warpIndex]);
            }

            /// <summary>
            /// Waits for all threads using the underlying thread barrier.
            /// </summary>
            public override int GroupBarrier() => PerformBarrier(barrier);

            #endregion

            #region IDisposable

            /// <inheritdoc/>
            protected override void Dispose(bool disposing)
            {
                if (disposing)
                {
                    barrier.Dispose();
                    foreach (var warpBarrier in warpBarriers)
                        warpBarrier.Dispose();
                }
                base.Dispose(disposing);
            }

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
            protected override void FinishThreadProcessing() { }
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
