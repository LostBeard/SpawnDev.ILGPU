// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CudaGraphOperation.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// What an operation of a recorded graph does.
    /// </summary>
    public enum CudaGraphOperationKind
    {
        /// <summary>A kernel launch.</summary>
        Launch,
        /// <summary>A copy between two memory ranges.</summary>
        Copy,
        /// <summary>A memory range set to one byte value.</summary>
        Fill,
    }

    /// <summary>
    /// One operation of a graph that was recorded with
    /// <see cref="CudaStream.BeginCapture(CudaStreamCaptureMode, bool)"/>: what it was
    /// given while recording. <see cref="CudaGraphExec.SetLaunch(CudaGraphOperation,
    /// ReadOnlySpan{byte})"/> and <see cref="CudaGraphExec.SetCopy"/> give it something
    /// else for the replays that follow.
    /// </summary>
    /// <remarks>
    /// Record the same step twice, with two values of what changes from step to step, and
    /// compare the operations at the same place of both lists: the bytes that differ are
    /// the ones to set.
    /// </remarks>
    public sealed class CudaGraphOperation
    {
        internal CudaGraphOperation(IntPtr node, CudaGraphOperationKind kind)
        {
            NodePtr = node;
            Kind = kind;
        }

        /// <summary>
        /// Returns the underlying native <c>CUgraphNode</c> handle.
        /// </summary>
        public IntPtr NodePtr { get; }

        /// <summary>
        /// Returns what this operation does.
        /// </summary>
        public CudaGraphOperationKind Kind { get; }

        /// <summary>
        /// A launch: its kernel. Null for all other operations.
        /// </summary>
        public CudaKernel? Kernel { get; internal set; }

        /// <summary>
        /// A launch: the number of groups.
        /// </summary>
        public Index3D GridDim { get; internal set; }

        /// <summary>
        /// A launch: the size of a group.
        /// </summary>
        public Index3D GroupDim { get; internal set; }

        /// <summary>
        /// A launch: the dynamic shared memory of a group in bytes.
        /// </summary>
        public int DynamicSharedMemory { get; internal set; }

        /// <summary>
        /// A launch: a copy of its argument buffer, laid out as the kernel reads it.
        /// </summary>
        public ReadOnlyMemory<byte> Arguments { get; internal set; }

        /// <summary>
        /// A copy or a fill: the address it writes to.
        /// </summary>
        public long Target { get; internal set; }

        /// <summary>
        /// A copy: the address it reads from.
        /// </summary>
        public long Source { get; internal set; }

        /// <summary>
        /// A copy or a fill: its length in bytes.
        /// </summary>
        public long LengthInBytes { get; internal set; }

        /// <summary>
        /// The graph this operation is a part of.
        /// </summary>
        internal CudaGraph? Graph { get; set; }
    }

    /// <summary>
    /// The operations of a recording that is going on. All streams that take part in it
    /// (<see cref="CudaStream.WaitFor(CudaStream)"/>) share one.
    /// </summary>
    internal sealed class CudaGraphRecorder
    {
        private readonly List<CudaGraphOperation> operations = new();
        private readonly HashSet<IntPtr> nodes = new();

        /// <summary>
        /// True as long as the recording goes on. A stream that joined it does not learn
        /// about its end in any other way.
        /// </summary>
        public bool IsOpen { get; private set; } = true;

        /// <summary>
        /// Adds the operation that was issued last on the given stream. Its place in the
        /// graph is what the next operation of that stream would wait for.
        /// </summary>
        public CudaGraphOperation Add(IntPtr stream, CudaGraphOperationKind kind)
        {
            var node = CudaGraphNativeMethods.GetLastCapturedNode(stream);
            var operation = new CudaGraphOperation(node, kind);
            lock (operations)
            {
                // The claim the whole list rests on: an operation leaves its own, new node
                if (!nodes.Add(node))
                {
                    throw new InvalidOperationException(
                        $"The Cuda driver added no node for a {kind} of this recording.");
                }
                operations.Add(operation);
            }
            return operation;
        }

        /// <summary>
        /// Ends the list.
        /// </summary>
        public CudaGraphOperation[] Close()
        {
            lock (operations)
            {
                IsOpen = false;
                return operations.ToArray();
            }
        }
    }
}
