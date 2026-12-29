// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CudaGraphExec.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// Represents an instantiated, launchable CUDA graph. Launching it replays the entire
    /// captured kernel sequence with one driver call (<c>cuGraphLaunch</c>), eliminating
    /// per-kernel host dispatch overhead - the win for short, fixed-shape sequences such
    /// as LLM decode (M=1), where the same hundreds of kernels run every token.
    /// </summary>
    /// <remarks>
    /// The device pointers and launch configuration baked in at capture time are fixed.
    /// To vary per-replay inputs (e.g. a new token id or KV position), have the captured
    /// kernels read those values from a device buffer whose address is stable and update
    /// that buffer's contents between launches - do NOT reallocate the buffer. Or record
    /// with <see cref="CudaStream.BeginCapture(CudaStreamCaptureMode, bool)"/> and change
    /// single operations between launches (<see cref="SetLaunch(CudaGraphOperation,
    /// ReadOnlySpan{byte})"/>, <see cref="SetCopy"/>).
    /// </remarks>
    public sealed class CudaGraphExec : AcceleratorObject
    {
        #region Instance

        private IntPtr execPtr;

        internal CudaGraphExec(CudaAccelerator accelerator, IntPtr execPtr, CudaGraph graph)
            : base(accelerator)
        {
            this.execPtr = execPtr;
            Graph = graph;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the underlying native <c>CUgraphExec</c> handle.
        /// </summary>
        public IntPtr ExecPtr => execPtr;

        /// <summary>
        /// The graph this one was made of. It has to live as long as operations are
        /// changed.
        /// </summary>
        public CudaGraph Graph { get; }

        /// <summary>
        /// Returns true when the driver on this machine can change single operations of a
        /// graph.
        /// </summary>
        public static bool SupportsChanges => CudaGraphNativeMethods.SupportsNodeUpdates;

        #endregion

        #region Methods

        /// <summary>
        /// Launches (replays) this executable graph on the given stream. Asynchronous -
        /// the launch returns immediately; synchronize the stream when you need the
        /// results.
        /// </summary>
        /// <param name="stream">The stream to replay on.</param>
        public void Launch(CudaStream stream)
        {
            if (execPtr == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaGraphExec));
            if (stream == null)
                throw new ArgumentNullException(nameof(stream));
            using var binding = stream.BindScoped();
            CudaGraphNativeMethods.Launch(execPtr, stream.StreamPtr);
        }

        /// <summary>
        /// Uploads this executable graph to the device ahead of the first launch
        /// (<c>cuGraphUpload</c>). Optional - the first <see cref="Launch(CudaStream)"/>
        /// uploads implicitly; calling this beforehand moves that one-time cost out of the
        /// timed path.
        /// </summary>
        /// <param name="stream">The stream to upload on.</param>
        public void Upload(CudaStream stream)
        {
            if (execPtr == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaGraphExec));
            if (stream == null)
                throw new ArgumentNullException(nameof(stream));
            using var binding = stream.BindScoped();
            CudaGraphNativeMethods.Upload(execPtr, stream.StreamPtr);
        }

        private void Verify(CudaGraphOperation operation, CudaGraphOperationKind kind)
        {
            if (execPtr == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaGraphExec));
            if (operation is null)
                throw new ArgumentNullException(nameof(operation));
            if (!ReferenceEquals(operation.Graph, Graph))
                throw new ArgumentException("This operation belongs to another graph.", nameof(operation));
            if (Graph.GraphPtr == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaGraph));
            if (operation.Kind != kind)
                throw new ArgumentException($"This operation is a {operation.Kind}, not a {kind}.", nameof(operation));
        }

        /// <summary>
        /// Gives a launch other arguments for all replays from now on. Replays that were
        /// launched before keep theirs, also when they have not run yet.
        /// </summary>
        /// <param name="launch">The launch, from <see cref="CudaGraph.Operations"/>.</param>
        /// <param name="arguments">
        /// The complete argument buffer, as long as <see cref="CudaGraphOperation.Arguments"/>.
        /// </param>
        public void SetLaunch(CudaGraphOperation launch, ReadOnlySpan<byte> arguments) =>
            SetLaunch(launch, launch?.GridDim ?? default, arguments);

        /// <summary>
        /// Gives a launch another number of groups and other arguments for all replays
        /// from now on.
        /// </summary>
        /// <param name="launch">The launch, from <see cref="CudaGraph.Operations"/>.</param>
        /// <param name="gridDim">The number of groups. Not empty.</param>
        /// <param name="arguments">
        /// The complete argument buffer, as long as <see cref="CudaGraphOperation.Arguments"/>.
        /// </param>
        /// <remarks>
        /// The arguments of implicitly grouped kernels hold the number of threads, too.
        /// </remarks>
        public void SetLaunch(
            CudaGraphOperation launch,
            Index3D gridDim,
            ReadOnlySpan<byte> arguments)
        {
            Verify(launch, CudaGraphOperationKind.Launch);
            if (gridDim.X < 1 || gridDim.Y < 1 || gridDim.Z < 1)
                throw new ArgumentOutOfRangeException(nameof(gridDim));
            if (arguments.Length != launch.Arguments.Length)
            {
                throw new ArgumentException(
                    $"{launch.Arguments.Length} bytes of arguments expected, got {arguments.Length}.",
                    nameof(arguments));
            }
            using var binding = Accelerator.BindScoped();
            CudaGraphNativeMethods.SetLaunch(execPtr, launch, gridDim, arguments);
        }

        /// <summary>
        /// Gives a copy other addresses and another length for all replays from now on.
        /// Both sides have to stay in the kind of memory they were recorded with.
        /// </summary>
        /// <param name="copy">The copy, from <see cref="CudaGraph.Operations"/>.</param>
        /// <param name="target">The address to write to.</param>
        /// <param name="source">The address to read from.</param>
        /// <param name="lengthInBytes">The number of bytes, at least 1.</param>
        /// <remarks>
        /// The two ranges must not overlap: a copy between overlapping ranges is recorded
        /// in several parts, and each of them is an operation of its own.
        /// </remarks>
        public void SetCopy(
            CudaGraphOperation copy,
            long target,
            long source,
            long lengthInBytes)
        {
            Verify(copy, CudaGraphOperationKind.Copy);
            if (lengthInBytes < 1)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));
            if (Math.Abs(target - source) < lengthInBytes)
                throw new ArgumentException("The two ranges overlap.", nameof(target));
            using var binding = Accelerator.BindScoped();
            CudaGraphNativeMethods.SetCopy(
                execPtr,
                copy.NodePtr,
                Accelerator.NativePtr,
                target,
                source,
                lengthInBytes);
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes this executable graph. The associated accelerator is bound and active.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (execPtr == IntPtr.Zero)
                return;

            CudaException.VerifyDisposed(
                disposing,
                CudaGraphNativeMethods.DestroyExec(execPtr));
            execPtr = IntPtr.Zero;
        }

        #endregion
    }
}
