// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityChunkRunner.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;

namespace ILGPU.Runtime.Velocity
{
    /// <summary>
    /// Runs the chunks of a kernel launch (groups without barriers) on worker threads
    /// with a large stack. A Velocity kernel is one JIT-compiled method whose frame holds
    /// a warp-wide local for every value of the kernel: a big, fully inlined kernel
    /// needs more than the 1 MB of a default thread (SpawnDev.Codecs
    /// Vp9FrameSequentialEncodeKernel on Vector128 needs 1 to 2 MB and wider warps need
    /// more), and the launch ran inline on the calling thread or on thread pool threads
    /// through Parallel.For: a stack overflow killed the process (0xC00000FD). The
    /// worker threads live as long as the accelerator.
    /// </summary>
    /// <remarks>
    /// Most launches of a neural network take some microseconds, and to wake a sleeping
    /// thread takes some, too. So a worker looks for the next launch for a short time
    /// before it sleeps, the caller wakes two workers only (four for a launch of many
    /// threads), each worker that finds work left wakes two more, and a launch is over
    /// when its chunks are done, not when every worker has come by: a small launch is over
    /// before most workers would be awake. The calling thread does not only wait: when the
    /// kernel's frame is known to be small it takes chunks like a worker, and a launch
    /// that is over before a worker could help it runs alone.
    /// </remarks>
    sealed class VelocityChunkRunner : DisposeBase
    {
        /// <summary>
        /// The stack size of the Velocity worker threads: address space the system
        /// reserves, committed only as the kernels use it.
        /// </summary>
        internal const int WorkerStackSize = 64 << 20;

        /// <summary>
        /// How long a worker looks for the next launch before it sleeps, and the caller for the end of its launch.
        /// </summary>
        private static readonly long SpinTicks = Stopwatch.Frequency / 10_000;

        /// <summary>
        /// How long the caller looks for the end of a launch that has a worker for every processor: one of them needs the
        /// processor the caller is on.
        /// </summary>
        private static readonly long ShortSpinTicks = Stopwatch.Frequency / 300_000;

        /// <summary>
        /// A launch that is shorter than this runs on the calling thread alone: workers that look for a launch need about a
        /// microsecond until they work, ...
        /// </summary>
        private static readonly long AloneTicks = Stopwatch.Frequency / 500_000;

        /// <summary>
        /// ... and one that sleeps needs 5 to 10. That counts only if the last launch was some time ago. When launches follow each
        /// other, the workers are woken once and then stay awake: else a launch between the two would always run alone.
        /// </summary>
        private static readonly long AloneTicksAsleep = Stopwatch.Frequency / 125_000;

        /// <summary>
        /// What a thread takes from a launch at a time, at least: so many chunks that they are this much work together. All threads
        /// take their chunks from one counter, and wait for each other there when a chunk is shorter than that takes: 96 chunks of
        /// 0.07 us each took 0.3 to 0.5 us each on 12 threads. Half a microsecond: 1,536 threads of a small kernel 3.9 -> 2.0 us.
        /// A whole one is not faster, and spreads threads with different work less evenly.
        /// </summary>
        private static readonly double StepTicks = Stopwatch.Frequency / 2_000_000.0;

        #region Nested types

        private sealed class Worker
        {
            public int Index;
            public Thread Thread = null!;
            public readonly SemaphoreSlim Start = new(0);
            /// <summary>1 while the worker sleeps. Who sets it back to 0 wakes it.</summary>
            public int Asleep;
            public VelocityGroupExecutionContext? Context;
        }

        /// <summary>
        /// One launch. A worker that comes late finds no chunk left in it and never touches the launch after it.
        /// </summary>
        private sealed class Launch
        {
            public Action<int, VelocityGroupExecutionContext>? Body;
            public int NumChunks;
            public int MaxWorkers;
            /// <summary>The first chunk that nobody has taken.</summary>
            public int NextChunk;
            /// <summary>The chunks that a thread takes at a time.</summary>
            public int Step = 1;
            /// <summary>The chunks that are not done yet.</summary>
            public int Remaining;
            /// <summary>1 while the caller sleeps. Who sets it back to 0 wakes it.</summary>
            public int CallerAsleep;
            public int Failed;
            public Exception? Error;
        }

        #endregion

        private readonly VelocityAccelerator accelerator;
        private readonly SemaphoreSlim callerStart = new(0);
        private volatile Worker[] workers = Array.Empty<Worker>();
        private volatile Launch? current;
        private volatile bool shutdown;
        private VelocityGroupExecutionContext? callerContext;
        /// <summary>When the last launch was over.</summary>
        private long lastEnd;

        /// <summary>
        /// The chunks that the calling thread ran in the last launch, and the time it took for them: before the workers joined, if it
        /// began alone.
        /// </summary>
        public int CallerChunks { get; private set; }
        public long CallerTicks { get; private set; }
        /// <summary>True if the calling thread began the last launch alone.</summary>
        public bool WasAlone { get; private set; }

        public VelocityChunkRunner(VelocityAccelerator accelerator)
        {
            this.accelerator = accelerator;
        }

        /// <summary>
        /// Runs <paramref name="chunkBody"/> for every chunk index in
        /// [0, <paramref name="chunks"/>) on at most <paramref name="maxWorkers"/>
        /// threads and waits for all of them; the first exception is rethrown.
        /// The caller makes sure that only one launch runs at a time.
        /// </summary>
        /// <param name="chunks">The number of chunks.</param>
        /// <param name="maxWorkers">The largest number of workers.</param>
        /// <param name="isLarge">True if the launch will surely need more than two workers.</param>
        /// <param name="withCaller">True if the calling thread may run chunks, too.</param>
        /// <param name="expectedTicks">The work of all chunks together on one thread. 0 to find that out: the calling thread begins alone.</param>
        /// <param name="workTicks">The same, but as far as it is known. 0: not at all.</param>
        /// <param name="chunkBody">What to do with a chunk.</param>
        public void Run(
            int chunks,
            int maxWorkers,
            bool isLarge,
            bool withCaller,
            double expectedTicks,
            double workTicks,
            Action<int, VelocityGroupExecutionContext> chunkBody)
        {
            CallerChunks = 0;
            CallerTicks = 0;
            WasAlone = false;
            if (chunks < 1)
                return;
            int count = Math.Max(1, Math.Min(chunks, maxWorkers));
            int first = 0;
            if (withCaller && RuntimeHelpers.TryEnsureSufficientExecutionStack())
            {
                first = RunAlone(chunks, expectedTicks, chunkBody);
                if (first == chunks)
                    return;
                // (this thread is one of them)
                count = Math.Min(chunks - first, maxWorkers - 1);
            }
            else
            {
                withCaller = false;
            }
            EnsureWorkers(count);

            var launch = new Launch
            {
                Body = chunkBody,
                NumChunks = chunks,
                MaxWorkers = count,
                NextChunk = first,
                Remaining = chunks - first,
                Step = GetStep(chunks, count, workTicks),
            };
            current = launch;
            // A worker notes that it sleeps and looks for a launch again, the caller notes the launch and looks who sleeps
            Interlocked.MemoryBarrier();
            WakeWorkers(launch, isLarge ? 4 : 2);

            if (withCaller)
            {
                long start = Stopwatch.GetTimestamp();
                int done = RunChunks(launch, callerContext.AsNotNull(), 0);
                if (done > 0 && !WasAlone)
                {
                    CallerChunks = done;
                    CallerTicks = Stopwatch.GetTimestamp() - start;
                }
            }
            WaitForEnd(launch);
            launch.Body = null;
            lastEnd = Stopwatch.GetTimestamp();

            if (launch.Error is Exception exception)
                ExceptionDispatchInfo.Capture(exception).Throw();
        }

        /// <summary>
        /// Runs a launch on the calling thread as long as it is as short as expected. Returns the number of chunks that are done.
        /// </summary>
        private int RunAlone(
            int chunks,
            double expectedTicks,
            Action<int, VelocityGroupExecutionContext> chunkBody)
        {
            var context = callerContext ??= new VelocityGroupExecutionContext(accelerator);
            long limit = 0, start = Stopwatch.GetTimestamp(), ticks = 0;
            if (chunks > 1)
            {
                var all = workers;
                limit = start - lastEnd > SpinTicks &&
                    (all.Length == 0 || Volatile.Read(ref all[0].Asleep) == 1) ? AloneTicksAsleep : AloneTicks;
                if (expectedTicks > limit)
                    return 0;
            }
            int done = 0;
            // (an exception of the kernel ends the launch, as it does on a worker)
            do
            {
                chunkBody(done++, context);
                ticks = Stopwatch.GetTimestamp() - start;
            }
            while (done < chunks && ticks < limit);
            CallerChunks = done;
            CallerTicks = ticks;
            WasAlone = true;
            lastEnd = start + ticks;
            return done;
        }

        /// <summary>
        /// The chunks that a thread takes at a time: one, unless they are very short, and never so many that a thread would have none.
        /// </summary>
        private static int GetStep(int chunks, int workers, double workTicks) =>
            workTicks <= 0.0 || workTicks >= StepTicks * chunks
                ? 1
                : (int)Math.Min(Math.Max(1, chunks / (workers + 1)), Math.Ceiling(StepTicks * chunks / workTicks));

        private void WaitForEnd(Launch launch)
        {
            long start = Stopwatch.GetTimestamp();
            long spinTicks = launch.MaxWorkers < Environment.ProcessorCount
                ? SpinTicks
                : ShortSpinTicks;
            for (int i = 0; Volatile.Read(ref launch.Remaining) > 0; ++i)
            {
                if (Stopwatch.GetTimestamp() - start < spinTicks)
                {
                    Pause(i);
                    continue;
                }
                Interlocked.Exchange(ref launch.CallerAsleep, 1);
                // Done in the meantime, and nobody will wake this thread
                if (Volatile.Read(ref launch.Remaining) == 0 &&
                    Interlocked.Exchange(ref launch.CallerAsleep, 0) == 1)
                {
                    return;
                }
                callerStart.Wait();
                return;
            }
        }

        /// <summary>
        /// Waits a moment. From time to time another thread gets the processor, if one waits for it.
        /// </summary>
        private static void Pause(int step)
        {
            if ((step & 15) == 15)
                Thread.Yield();
            else
                Thread.SpinWait(8);
        }

        /// <summary>
        /// Wakes sleeping workers of a launch, at most as many as given and as it has chunks left.
        /// </summary>
        private void WakeWorkers(Launch launch, int count)
        {
            var all = workers;
            int end = Math.Min(all.Length, launch.MaxWorkers);
            for (int i = 0; i < end && count > 0; ++i)
            {
                if (Volatile.Read(ref launch.NextChunk) >= launch.NumChunks)
                    return;
                var worker = all[i];
                if (Volatile.Read(ref worker.Asleep) == 1 &&
                    Interlocked.Exchange(ref worker.Asleep, 0) == 1)
                {
                    worker.Start.Release();
                    --count;
                }
            }
        }

        private void EnsureWorkers(int count)
        {
            int existing = workers.Length;
            if (existing >= count)
                return;
            var all = workers;
            Array.Resize(ref all, count);
            for (int i = existing; i < count; ++i)
            {
                var worker = all[i] = new Worker { Index = i };
                worker.Thread = new Thread(() => WorkerLoop(worker), WorkerStackSize)
                {
                    IsBackground = true,
                    Name = $"Velocity worker {i}",
                };
            }
            workers = all;
            for (int i = existing; i < count; ++i)
                all[i].Thread.Start();
        }

        /// <summary>
        /// Waits for a launch other than the last one that has work for this worker. Returns null at the end of the accelerator.
        /// </summary>
        private Launch? WaitForLaunch(Worker worker, Launch? last)
        {
            long start = Stopwatch.GetTimestamp();
            for (int i = 0; ; ++i)
            {
                if (shutdown)
                    return null;
                var launch = current;
                if (launch != last)
                {
                    if (launch.AsNotNull().MaxWorkers > worker.Index)
                        return launch;
                    // Not for this worker, which goes on to sleep: it would take a processor from those that have work
                    last = launch;
                    continue;
                }
                if (Stopwatch.GetTimestamp() - start < SpinTicks)
                {
                    Pause(i);
                    continue;
                }

                Interlocked.Exchange(ref worker.Asleep, 1);
                if ((current != last || shutdown) &&
                    Interlocked.Exchange(ref worker.Asleep, 0) == 1)
                {
                    continue;
                }
                worker.Start.Wait();
                start = Stopwatch.GetTimestamp();
            }
        }

        private void WorkerLoop(Worker worker)
        {
            Launch? launch = null;
            while ((launch = WaitForLaunch(worker, launch)) != null)
            {
                var context = worker.Context ??= new VelocityGroupExecutionContext(accelerator);
                RunChunks(launch, context, 2);
            }
        }

        /// <summary>
        /// Runs chunks as long as there are any, and wakes a number of workers when there is a first one. Returns how many it ran.
        /// </summary>
        private int RunChunks(Launch launch, VelocityGroupExecutionContext context, int wakes)
        {
            int done = 0;
            int step = launch.Step;
            int chunk;
            while ((chunk = Interlocked.Add(ref launch.NextChunk, step) - step) < launch.NumChunks)
            {
                int end = Math.Min(launch.NumChunks, chunk + step), taken = end - chunk;
                if (done == 0 && wakes > 0)
                    WakeWorkers(launch, wakes);
                done += taken;
                // (after an exception the chunks left are only counted)
                for (; chunk < end && Volatile.Read(ref launch.Failed) == 0; ++chunk)
                {
                    try
                    {
                        launch.Body.AsNotNull()(chunk, context);
                    }
                    catch (Exception exception)
                    {
                        if (Interlocked.Exchange(ref launch.Failed, 1) == 0)
                            launch.Error = exception;
                    }
                }
                if (Interlocked.Add(ref launch.Remaining, -taken) == 0 &&
                    Interlocked.Exchange(ref launch.CallerAsleep, 0) == 1)
                {
                    callerStart.Release();
                }
            }
            return done;
        }

        /// <summary>
        /// Stops the worker threads.
        /// </summary>
        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                shutdown = true;
                Interlocked.MemoryBarrier();
                foreach (var worker in workers)
                {
                    if (Interlocked.Exchange(ref worker.Asleep, 0) == 1)
                        worker.Start.Release();
                }
                foreach (var worker in workers)
                    worker.Thread.Join();
                foreach (var worker in workers)
                {
                    worker.Context?.Dispose();
                    worker.Start.Dispose();
                }
                callerStart.Dispose();
                callerContext?.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
