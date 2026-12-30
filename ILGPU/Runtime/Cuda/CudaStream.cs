// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: CudaStream.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Diagnostics.CodeAnalysis;
using System.Threading;
using static ILGPU.Runtime.Cuda.CudaAPI;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// Represents a Cuda stream.
    /// </summary>
    [SuppressMessage(
        "Microsoft.Naming",
        "CA1711:IdentifiersShouldNotHaveIncorrectSuffix")]
    public sealed class CudaStream : AcceleratorStream
    {
        #region Instance

        private IntPtr streamPtr;
        private readonly bool responsibleForHandle;

        /// <summary>
        /// Constructs a new Cuda stream from the given native pointer.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="ptr">The native stream pointer.</param>
        /// <param name="responsible">
        /// Whether ILGPU is responsible of disposing this stream.
        /// </param>
        internal CudaStream(Accelerator accelerator, IntPtr ptr, bool responsible)
            : base(accelerator)
        {
            streamPtr = ptr;
            responsibleForHandle = responsible;
        }

        /// <summary>
        /// Constructs a new Cuda stream with given <see cref="StreamFlags"/>.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="flag">
        /// Stream flag to use. Allows blocking and non-blocking streams.
        /// </param>
        internal CudaStream(Accelerator accelerator, StreamFlags flag)
            : base(accelerator)
        {
            CudaException.ThrowIfFailed(
                CurrentAPI.CreateStream(
                    out streamPtr,
                    flag));
            responsibleForHandle = true;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the underlying native Cuda stream.
        /// </summary>
        public IntPtr StreamPtr => streamPtr;

        #endregion

        #region Methods

        /// <summary cref="AcceleratorStream.Synchronize"/>
        public override void Synchronize()
        {
            var binding = Accelerator.BindScoped();

            CudaException.ThrowIfFailed(
                CurrentAPI.SynchronizeStream(streamPtr));

            binding.Recover();
            Accelerator.ReleaseFinalizedObjects();
        }

        /// <summary cref="AcceleratorStream.Flush"/>
        /// <remarks>
        /// On Windows the driver collects launches, and a query of the stream has it submit
        /// them. Does nothing while a stream of the accelerator is being captured: nothing
        /// waits to be submitted then, and to query a stream that is captured (or the default
        /// stream meanwhile) makes the captured graph invalid.
        /// </remarks>
        public override void Flush()
        {
            if (!Accelerator.TryBeginCallForAllStreams())
                return;
            try
            {
                using var binding = Accelerator.BindScoped();
                // Busy or not does not matter here, and an error of the work itself is
                // reported by the next call that waits for it
                _ = CudaGraphNativeMethods.StreamIsBusy(StreamPtr);
            }
            finally
            {
                Accelerator.EndCallForAllStreams();
            }
        }

        /// <summary>
        /// Held while the stream begins to record or joins a recording, while it is released,
        /// and while another thread waits for it because all streams are waited for.
        /// </summary>
        private readonly object captureLock = new object();
        private bool released;

        /// <summary>
        /// Waits for the work of this stream, unless it records or has been released.
        /// </summary>
        internal void SynchronizeUnlessRecording()
        {
            lock (captureLock)
            {
                if (released || StreamPtr != IntPtr.Zero &&
                    CudaGraphNativeMethods.GetCaptureStatus(StreamPtr) != CudaStreamCaptureStatus.None)
                {
                    return;
                }
                CudaException.ThrowIfFailed(CurrentAPI.SynchronizeStream(StreamPtr));
            }
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">
        /// This stream records a graph. The marker would go into it and never get a time.
        /// </exception>
        protected override ProfilingMarker AddProfilingMarkerInternal()
        {
            using var binding = Accelerator.BindScoped();
            if (Volatile.Read(ref Accelerator.ActiveStreamCaptures) > 0 &&
                StreamPtr != IntPtr.Zero &&
                CudaGraphNativeMethods.GetCaptureStatus(StreamPtr) != CudaStreamCaptureStatus.None)
            {
                throw new InvalidOperationException(
                    "This stream records a graph: a profiling marker would become a " +
                    "part of the graph and never get a time.");
            }
            var profilingMarker = new CudaProfilingMarker(Accelerator);

            CudaException.ThrowIfFailed(
                CurrentAPI.RecordEvent(profilingMarker.EventPtr, StreamPtr));
            return profilingMarker;
        }

        #endregion

        #region Overlapping Copies

        /// <summary>
        /// The size in bytes of <see cref="copyScratch"/>.
        /// </summary>
        private const long CopyScratchSize = 1 << 20;

        private readonly object copyScratchLock = new object();
        private IntPtr copyScratch;

        /// <summary>
        /// Copies between two overlapping device ranges like memmove. The result of a
        /// single Cuda copy is undefined for them: 1000 bytes came out right, 2 MB did
        /// not, without an error.
        /// </summary>
        /// <param name="source">The source address.</param>
        /// <param name="target">The target address.</param>
        /// <param name="length">The number of bytes to copy.</param>
        /// <remarks>
        /// The range moves in chunks, starting at the end the copy moves towards, so that
        /// no chunk overwrites source bytes that are still needed. A chunk not larger
        /// than the distance of the ranges does not overlap its target and is copied
        /// directly, any other one goes through a scratch buffer of this stream. No device
        /// memory can be allocated while a stream captures a graph: without a scratch
        /// buffer the chunks then have the size of the distance.
        /// </remarks>
        internal void CopyOverlapping(long source, long target, long length)
        {
            if (source == target)
                return;

            using var binding = Accelerator.BindScoped();
            // Holds the copies into and out of the scratch buffer together
            lock (copyScratchLock)
            {
                long distance = Math.Abs(source - target);
                bool direct = distance >= CopyScratchSize ||
                    copyScratch == IntPtr.Zero &&
                    Volatile.Read(ref Accelerator.ActiveStreamCaptures) > 0;
                if (!direct && copyScratch == IntPtr.Zero)
                {
                    CudaException.ThrowIfFailed(
                        CurrentAPI.AllocateMemory(
                            out copyScratch,
                            new IntPtr(CopyScratchSize)));
                }

                long chunkSize = direct ? distance : CopyScratchSize;
                for (long done = 0; done < length; done += chunkSize)
                {
                    long size = Math.Min(chunkSize, length - done);
                    long offset = target > source ? length - done - size : done;
                    if (direct)
                    {
                        CopyChunk(target + offset, source + offset, size);
                    }
                    else
                    {
                        CopyChunk(copyScratch.ToInt64(), source + offset, size);
                        CopyChunk(target + offset, copyScratch.ToInt64(), size);
                    }
                }
            }
        }

        private void CopyChunk(long target, long source, long size)
        {
            CudaException.ThrowIfFailed(
                CurrentAPI.MemcpyAsync(
                    new IntPtr(target),
                    new IntPtr(source),
                    new IntPtr(size),
                    this));
            RecordCopy(target, source, size);
        }

        #endregion

        #region Graph Capture

        /// <summary>
        /// Returns true when the CUDA driver on this machine exposes the graph API.
        /// </summary>
        public static bool SupportsGraphCapture => CudaGraphNativeMethods.IsSupported;

        /// <summary>
        /// Begins capturing every subsequent operation issued on this stream into a CUDA
        /// graph instead of executing it. End the sequence with <see cref="EndCapture"/>.
        /// </summary>
        /// <param name="mode">The capture safety mode (default: thread-local).</param>
        /// <remarks>
        /// The stream MUST NOT be the accelerator's default stream - the legacy NULL
        /// stream cannot be captured. Create a dedicated stream via
        /// <c>accelerator.CreateStream()</c> and launch the captured work on it using the
        /// explicit-stream kernel launchers (<c>LoadAutoGroupedKernel</c> /
        /// <c>LoadKernel</c>), or let it stand in for the default stream
        /// (<see cref="Accelerator.WithDefaultStream(AcceleratorStream)"/>).
        /// <para>
        /// The thread that begins a recording has to end it. Until then it cannot
        /// synchronize, read back to the host, allocate memory or page-lock: that throws an
        /// <see cref="InvalidOperationException"/>. What it disposes meanwhile is released
        /// after the recording. Other threads can do all of it.
        /// </para>
        /// </remarks>
        public void BeginCapture(
            CudaStreamCaptureMode mode = CudaStreamCaptureMode.ThreadLocal) =>
            BeginCapture(mode, false);

        /// <summary>
        /// Begins capturing like <see cref="BeginCapture(CudaStreamCaptureMode)"/> and, on
        /// request, keeps what each launch, copy and fill was given
        /// (<see cref="CudaGraph.Operations"/>), so that single ones can be changed
        /// between replays.
        /// </summary>
        /// <param name="mode">The capture safety mode.</param>
        /// <param name="keepOperations">
        /// True to keep the operations. Needs <see cref="CudaGraphExec.SupportsChanges"/>.
        /// </param>
        public void BeginCapture(CudaStreamCaptureMode mode, bool keepOperations)
        {
            if (keepOperations && !CudaGraphExec.SupportsChanges)
            {
                throw new NotSupportedException(
                    "The CUDA driver on this machine cannot change single operations of a " +
                    "graph. A newer NVIDIA driver is required.");
            }
            if (StreamPtr == IntPtr.Zero)
            {
                throw new InvalidOperationException(
                    "Cannot capture the default (NULL) CUDA stream. Capture requires a " +
                    "dedicated stream created via accelerator.CreateStream().");
            }
            using var binding = Accelerator.BindScoped();
            // Before the driver knows of it: from here on nobody asks for all streams at once
            Accelerator.BeginStreamCapture();
            try
            {
                // Never the driver's own global mode: see CudaRecordingThread
                lock (captureLock)
                {
                    CudaGraphNativeMethods.BeginCapture(
                        StreamPtr,
                        mode == CudaStreamCaptureMode.Global
                            ? CudaStreamCaptureMode.ThreadLocal
                            : mode);
                }
            }
            catch
            {
                Interlocked.Decrement(ref Accelerator.ActiveStreamCaptures);
                throw;
            }
            Recorder = keepOperations ? new CudaGraphRecorder() : null;
            // While any stream captures, memory-pressure reclaim stands down: a cuMemFree (or cuMemAlloc)
            // of the capturing thread ends the process (see CudaRecordingThread).
            if (!_capturing)
            {
                _capturing = true;
                // In relaxed mode the driver checks nothing, and neither does this
                if (mode != CudaStreamCaptureMode.Relaxed)
                    _recordingThread = CudaRecordingThread.Begin();
            }
            else
            {
                Interlocked.Decrement(ref Accelerator.ActiveStreamCaptures); // counted already
            }
        }

        private bool _capturing;
        private CudaRecordingThread? _recordingThread;

        /// <summary>
        /// True from <see cref="BeginCapture(CudaStreamCaptureMode, bool)"/> to
        /// <see cref="EndCapture"/>.
        /// </summary>
        internal bool IsRecording => _capturing;

        /// <summary>
        /// Keeps the operations of the recording this stream takes part in. Null outside
        /// of one, and in one that was not asked to keep them.
        /// </summary>
        internal CudaGraphRecorder? Recorder { get; private set; }

        /// <summary>
        /// Adds the operation issued last to the recording, if there is one.
        /// </summary>
        private CudaGraphOperation? Record(CudaGraphOperationKind kind)
        {
            if (Recorder is not { } recorder)
                return null;
            if (recorder.IsOpen)
                return recorder.Add(StreamPtr, kind);
            // A stream that had joined another one's recording: that is over
            Recorder = null;
            return null;
        }

        /// <summary>
        /// Adds the launch issued last. <paramref name="extra"/> is what it was given:
        /// see <see cref="CudaAPI.LaunchKernelWithStruct{T}"/>.
        /// </summary>
        internal unsafe void RecordLaunch(
            CudaKernel kernel,
            in RuntimeKernelConfig config,
            IntPtr extra)
        {
            if (Record(CudaGraphOperationKind.Launch) is not { } launch)
                return;
            launch.Kernel = kernel;
            launch.GridDim = config.GridDim;
            launch.GroupDim = config.GroupDim;
            launch.DynamicSharedMemory = config.SharedMemoryConfig.DynamicArraySize;
            var entries = (void**)extra;
            if (entries == null || entries[0] != (void*)1 || entries[2] != (void*)2)
            {
                throw new NotSupportedException(
                    "The operations of a recording can be kept only for launches that hand " +
                    "over their arguments in one buffer.");
            }
            launch.Arguments = new ReadOnlySpan<byte>(
                entries[1],
                checked((int)*(nint*)entries[3])).ToArray();
        }

        /// <summary>
        /// Adds the copy issued last.
        /// </summary>
        internal void RecordCopy(long target, long source, long length)
        {
            if (Record(CudaGraphOperationKind.Copy) is not { } copy)
                return;
            copy.Target = target;
            copy.Source = source;
            copy.LengthInBytes = length;
        }

        /// <summary>
        /// Adds the fill issued last.
        /// </summary>
        internal void RecordFill(long target, long length)
        {
            if (Record(CudaGraphOperationKind.Fill) is not { } fill)
                return;
            fill.Target = target;
            fill.LengthInBytes = length;
        }

        private void CaptureEnded()
        {
            if (!_capturing)
                return;
            _capturing = false;
            Interlocked.Decrement(ref Accelerator.ActiveStreamCaptures);
            _recordingThread?.End();
            _recordingThread = null;
        }

        /// <summary>
        /// Ends the capture started by <see cref="BeginCapture(CudaStreamCaptureMode)"/>
        /// and returns the recorded graph. Instantiate it with
        /// <see cref="CudaGraph.Instantiate"/> to get a replayable
        /// <see cref="CudaGraphExec"/>.
        /// </summary>
        /// <returns>The captured graph.</returns>
        /// <exception cref="InvalidOperationException">
        /// Another thread began the recording. It goes on.
        /// </exception>
        public CudaGraph EndCapture()
        {
            if (_recordingThread is { IsCurrent: false })
            {
                throw new InvalidOperationException(
                    "Only the thread that began the recording of a Cuda graph can end it.");
            }
            using var binding = Accelerator.BindScoped();
            try
            {
                var graph = CudaGraphNativeMethods.EndCapture(StreamPtr);
                return new CudaGraph(
                    (CudaAccelerator)Accelerator,
                    graph,
                    Recorder?.Close() ?? Array.Empty<CudaGraphOperation>());
            }
            finally
            {
                Recorder?.Close();
                Recorder = null;
                // An invalidated capture throws here, but the stream has still left capture mode.
                CaptureEnded();
            }
        }

        private IntPtr _waitEvent;

        /// <summary>
        /// Makes the work issued on this stream from now on wait for all work issued on <paramref name="other"/> so far
        /// (an event recorded on <paramref name="other"/> plus <c>cuStreamWaitEvent</c> on this stream). The host does not
        /// block.
        /// </summary>
        /// <param name="other">The stream whose work issued so far must finish first.</param>
        /// <remarks>
        /// Inside a capture this forks and joins: while <paramref name="other"/> captures, this stream joins the same
        /// capture and its launches become a parallel branch of the graph; waiting back on that branch from the
        /// capturing stream before <see cref="EndCapture"/> joins it again.
        /// <code>
        /// main.BeginCapture();
        /// side.WaitFor(main);        // fork: side joins main's capture
        /// launchA(main, ...);        // branch 1
        /// launchB(side, ...);        // branch 2, may run concurrently with branch 1
        /// main.WaitFor(side);        // join (required: every forked stream must rejoin before EndCapture)
        /// using var graph = main.EndCapture();
        /// </code>
        /// Outside a capture it is an ordinary cross-stream dependency.
        /// </remarks>
        public void WaitFor(CudaStream other)
        {
            if (other is null)
                throw new ArgumentNullException(nameof(other));
            if (ReferenceEquals(other, this))
                return;
            if (other.Accelerator != Accelerator)
                throw new ArgumentException("Both streams must belong to the same accelerator.", nameof(other));
            using var binding = Accelerator.BindScoped();
            if (_waitEvent == IntPtr.Zero)
            {
                CudaException.ThrowIfFailed(
                    CurrentAPI.CreateEvent(out _waitEvent, CudaEventFlags.CU_EVENT_DISABLE_TIMING));
            }
            // a wait uses the event's most recent record at the time of the call, so one event per waiting stream
            // serves every WaitFor on it
            CudaException.ThrowIfFailed(CurrentAPI.RecordEvent(_waitEvent, other.StreamPtr));
            lock (captureLock)
                CudaGraphNativeMethods.StreamWaitEvent(StreamPtr, _waitEvent);
            // Behind the wait this stream records into the same graph
            if (other.Recorder is { IsOpen: true } recorder)
                Recorder = recorder;
        }

        /// <summary>
        /// Returns the current capture status of this stream.
        /// </summary>
        public CudaStreamCaptureStatus CaptureStatus
        {
            get
            {
                using var binding = Accelerator.BindScoped();
                return CudaGraphNativeMethods.GetCaptureStatus(StreamPtr);
            }
        }

        #endregion

        #region IDisposable

        /// <inheritdoc/>
        internal override void OnFinalized() =>
            CaptureEnded(); // abandoned mid-capture: as long as it counted, nothing would be released

        /// <summary>
        /// Disposes this Cuda stream.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            lock (captureLock)
            {
                Release(disposing);
                released = true;
            }
        }

        private void Release(bool disposing)
        {
            if (_capturing)
            {
                // Out of recording first, whatever has become of the graph
                try { _ = CudaGraphNativeMethods.DestroyGraph(CudaGraphNativeMethods.EndCapture(streamPtr)); }
                catch (CudaException) { }
                CaptureEnded();
            }
            if (_waitEvent != IntPtr.Zero)
            {
                CurrentAPI.DestroyEvent(_waitEvent);
                _waitEvent = IntPtr.Zero;
            }
            if (copyScratch != IntPtr.Zero)
            {
                // The copies issued last may still use it
                CurrentAPI.SynchronizeStream(streamPtr);
                CurrentAPI.FreeMemory(copyScratch);
                copyScratch = IntPtr.Zero;
            }
            if (!responsibleForHandle || streamPtr == IntPtr.Zero)
                return;
            // The driver goes on with its work. Who waits for the accelerator waits for it, too.
            if (SupportsGraphCapture &&
                CudaGraphNativeMethods.GetCaptureStatus(streamPtr) == CudaStreamCaptureStatus.None &&
                CudaGraphNativeMethods.StreamIsBusy(streamPtr))
            {
                ((CudaAccelerator)Accelerator).KeepWorkOfReleasedStream(streamPtr);
            }

            CudaException.VerifyDisposed(
                disposing,
                CurrentAPI.DestroyStream(streamPtr));
            streamPtr = IntPtr.Zero;
        }

        #endregion
    }
}
