// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 SpawnDev
//
// File: CudaRecordingThread.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Threading;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// What a thread must not do while it records a graph. The driver returns no error
    /// for it, it ends the process with an access violation in the call that comes next
    /// (GeForce RTX 4070 and 940MX, 2026-12-29).
    /// </summary>
    /// <remarks>
    /// Measured in a process for each case: to allocate, to free, to wait for a stream or
    /// the context, to unload a kernel and to page-lock end the process on the recording
    /// thread. On other threads all of it works, on this accelerator and on others, as
    /// long as no recording has CU_STREAM_CAPTURE_MODE_GLOBAL. With that one nothing of
    /// it works on any thread of the process, so ILGPU does not use it.
    /// </remarks>
    internal sealed class CudaRecordingThread
    {
        [ThreadStatic]
        private static CudaRecordingThread? current;

        private int recordings;

        /// <summary>
        /// True if the calling thread has begun a recording that has not ended.
        /// </summary>
        public static bool IsRecording =>
            current is { } thread && Volatile.Read(ref thread.recordings) > 0;

        /// <summary>
        /// True if this is the object of the calling thread.
        /// </summary>
        public bool IsCurrent => current == this;

        /// <summary>
        /// Notes the begin of a recording on this thread.
        /// </summary>
        /// <returns>The object to call <see cref="End"/> on, from any thread.</returns>
        public static CudaRecordingThread Begin()
        {
            var thread = current ??= new CudaRecordingThread();
            Interlocked.Increment(ref thread.recordings);
            return thread;
        }

        /// <summary>
        /// Notes the end of a recording.
        /// </summary>
        public void End() => Interlocked.Decrement(ref recordings);

        /// <summary>
        /// Throws if the calling thread records a graph.
        /// </summary>
        /// <param name="what">What it is about to do ("allocate memory").</param>
        /// <exception cref="InvalidOperationException">It records a graph.</exception>
        public static void Verify(string what)
        {
            if (IsRecording)
                Throw(what);
        }

        private static void Throw(string what) =>
            throw new InvalidOperationException(
                $"This thread records a Cuda graph and cannot {what} until " +
                $"{nameof(CudaStream)}.{nameof(CudaStream.EndCapture)}: the driver would " +
                "end the process. Do it before the recording, or on another thread.");
    }
}
