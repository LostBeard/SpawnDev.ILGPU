// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CudaGraph.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// Direct bindings to the CUDA Driver API graph entry points.
    /// </summary>
    /// <remarks>
    /// ILGPU's generated <see cref="CudaAPI"/> table does not include the graph API, so
    /// these are bound by hand against the already-loaded CUDA driver - the same approach
    /// <c>NvvmAPI</c> uses for the NVVM library. They resolve the platform driver name via
    /// <see cref="CudaAPI.LibNameWindows"/> / <see cref="CudaAPI.LibNameLinux"/> so the
    /// graph API works on Windows and Linux without touching the existing DllImport
    /// resolver. If these are ever promoted into <c>CudaAPI.xml</c>, this file can be
    /// deleted in favor of the generated methods.
    /// </remarks>
    internal static unsafe class CudaGraphNativeMethods
    {
        // CUresult cuStreamBeginCapture_v2(CUstream, CUstreamCaptureMode)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, int, CudaError> cuStreamBeginCapture;

        // CUresult cuStreamEndCapture(CUstream, CUgraph*)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr*, CudaError> cuStreamEndCapture;

        // CUresult cuStreamIsCapturing(CUstream, CUstreamCaptureStatus*)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, int*, CudaError> cuStreamIsCapturing;

        // CUresult cuGraphInstantiateWithFlags(CUgraphExec*, CUgraph, cuuint64_t)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr*, IntPtr, ulong, CudaError> cuGraphInstantiateWithFlags;

        // CUresult cuGraphLaunch(CUgraphExec, CUstream)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr, CudaError> cuGraphLaunch;

        // CUresult cuGraphUpload(CUgraphExec, CUstream)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr, CudaError> cuGraphUpload;

        // CUresult cuGraphExecDestroy(CUgraphExec)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, CudaError> cuGraphExecDestroy;

        // CUresult cuGraphDestroy(CUgraph)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, CudaError> cuGraphDestroy;

        // CUresult cuStreamWaitEvent(CUstream, CUevent, unsigned int) - resolved on its own: it predates the graph
        // API, and a missing export must not switch graph capture off
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr, uint, CudaError> cuStreamWaitEvent;

        /// <summary>True when <c>cuStreamWaitEvent</c> resolved against the loaded CUDA driver.</summary>
        public static bool SupportsStreamWaitEvent { get; }

        // CUresult cuStreamQuery(CUstream), resolved on its own, too
        private static readonly delegate* unmanaged[Cdecl]<IntPtr, CudaError> cuStreamQuery;

        // CUresult cuFuncGetAttribute(int*, CUfunction_attribute, CUfunction) and
        // CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int): the dynamic shared memory opt-in above
        // 48 KB a block, resolved on their own like cuStreamWaitEvent
        private static readonly delegate* unmanaged[Cdecl]<
            int*, int, IntPtr, CudaError> cuFuncGetAttribute;
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, int, int, CudaError> cuFuncSetAttribute;

        /// <summary>True when <c>cuFuncGetAttribute</c> and <c>cuFuncSetAttribute</c> resolved.</summary>
        public static bool SupportsFuncAttributes { get; }

        // CUresult cuStreamGetCaptureInfo_v2(CUstream, CUstreamCaptureStatus*, cuuint64_t*, CUgraph*,
        // const CUgraphNode**, size_t*)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, int*, ulong*, IntPtr*, IntPtr**, nuint*, CudaError> cuStreamGetCaptureInfo;

        // CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v2*)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr, KernelNodeParams*, CudaError> cuGraphExecKernelNodeSetParams;

        // CUresult cuGraphMemcpyNodeGetParams(CUgraphNode, CUDA_MEMCPY3D_v2*)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, CopyNodeParams*, CudaError> cuGraphMemcpyNodeGetParams;

        // CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D_v2*, CUcontext)
        private static readonly delegate* unmanaged[Cdecl]<
            IntPtr, IntPtr, CopyNodeParams*, IntPtr, CudaError> cuGraphExecMemcpyNodeSetParams;

        /// <summary>True when the entry points for changing single nodes of a graph resolved.</summary>
        public static bool SupportsNodeUpdates { get; }

        /// <summary>CUDA_KERNEL_NODE_PARAMS_v2.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct KernelNodeParams
        {
            public IntPtr Function;
            public uint GridX, GridY, GridZ, GroupX, GroupY, GroupZ, SharedMemory;
            public void** KernelParams;
            public void** Extra;
            public IntPtr Kernel;
            public IntPtr Context;
        }

        /// <summary>CUDA_MEMCPY3D_v2.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct CopyNodeParams
        {
            public CopyNodeSide Source;
            public CopyNodeSide Target;
            public nuint Width, Height, Depth;
        }

        /// <summary>One side of CUDA_MEMCPY3D_v2.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct CopyNodeSide
        {
            public nuint X, Y, Z, Lod;
            public int MemoryType;
            public IntPtr Host;
            public IntPtr Device;
            public IntPtr Array;
            public IntPtr Reserved;
            public nuint Pitch, RowsPerSlice;

            private const int HostMemory = 1; // CU_MEMORYTYPE_HOST
            private const int ArrayMemory = 3; // CU_MEMORYTYPE_ARRAY

            public void MoveTo(long address)
            {
                if (MemoryType == ArrayMemory)
                    throw new NotSupportedException("A copy from or to a Cuda array cannot be changed.");
                X = 0;
                if (MemoryType == HostMemory)
                    Host = new IntPtr(address);
                else
                    Device = new IntPtr(address);
            }
        }

        /// <summary>
        /// True when every graph entry point resolved against the loaded CUDA driver.
        /// </summary>
        public static bool IsSupported { get; }

        static CudaGraphNativeMethods()
        {
            if (!TryLoadDriver(out var driver))
                return;

            if (TryGet(driver, "cuStreamWaitEvent", out var wait))
            {
                cuStreamWaitEvent = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, uint, CudaError>)wait;
                SupportsStreamWaitEvent = true;
            }

            if (TryGet(driver, "cuStreamQuery", out var query))
                cuStreamQuery = (delegate* unmanaged[Cdecl]<IntPtr, CudaError>)query;

            if (TryGet(driver, "cuFuncGetAttribute", out var getAttr) &&
                TryGet(driver, "cuFuncSetAttribute", out var setAttr))
            {
                cuFuncGetAttribute = (delegate* unmanaged[Cdecl]<int*, int, IntPtr, CudaError>)getAttr;
                cuFuncSetAttribute = (delegate* unmanaged[Cdecl]<IntPtr, int, int, CudaError>)setAttr;
                SupportsFuncAttributes = true;
            }

            if (TryGet(driver, "cuStreamGetCaptureInfo_v2", out var info) &&
                TryGet(driver, "cuGraphExecKernelNodeSetParams_v2", out var setKernel) &&
                TryGet(driver, "cuGraphMemcpyNodeGetParams", out var getCopy) &&
                TryGet(driver, "cuGraphExecMemcpyNodeSetParams", out var setCopy))
            {
                cuStreamGetCaptureInfo =
                    (delegate* unmanaged[Cdecl]<IntPtr, int*, ulong*, IntPtr*, IntPtr**, nuint*, CudaError>)info;
                cuGraphExecKernelNodeSetParams =
                    (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, KernelNodeParams*, CudaError>)setKernel;
                cuGraphMemcpyNodeGetParams =
                    (delegate* unmanaged[Cdecl]<IntPtr, CopyNodeParams*, CudaError>)getCopy;
                cuGraphExecMemcpyNodeSetParams =
                    (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, CopyNodeParams*, IntPtr, CudaError>)setCopy;
                SupportsNodeUpdates = true;
            }

            // Resolve every entry point; if any is missing (very old driver) the whole
            // feature is reported unsupported rather than half-working.
            if (TryGet(driver, "cuStreamBeginCapture_v2", out var p0) &&
                TryGet(driver, "cuStreamEndCapture", out var p1) &&
                TryGet(driver, "cuStreamIsCapturing", out var p2) &&
                TryGet(driver, "cuGraphInstantiateWithFlags", out var p3) &&
                TryGet(driver, "cuGraphLaunch", out var p4) &&
                TryGet(driver, "cuGraphUpload", out var p5) &&
                TryGet(driver, "cuGraphExecDestroy", out var p6) &&
                TryGet(driver, "cuGraphDestroy", out var p7))
            {
                cuStreamBeginCapture =
                    (delegate* unmanaged[Cdecl]<IntPtr, int, CudaError>)p0;
                cuStreamEndCapture =
                    (delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, CudaError>)p1;
                cuStreamIsCapturing =
                    (delegate* unmanaged[Cdecl]<IntPtr, int*, CudaError>)p2;
                cuGraphInstantiateWithFlags =
                    (delegate* unmanaged[Cdecl]<IntPtr*, IntPtr, ulong, CudaError>)p3;
                cuGraphLaunch =
                    (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, CudaError>)p4;
                cuGraphUpload =
                    (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, CudaError>)p5;
                cuGraphExecDestroy =
                    (delegate* unmanaged[Cdecl]<IntPtr, CudaError>)p6;
                cuGraphDestroy =
                    (delegate* unmanaged[Cdecl]<IntPtr, CudaError>)p7;
                IsSupported = true;
            }
        }

        internal static bool TryLoadDriver(out IntPtr driver)
        {
            // The driver is already resident (cuInit ran during accelerator creation);
            // NativeLibrary.TryLoad returns the existing handle. Try the platform name
            // first, then common Linux soname variants.
            string[] candidates = OperatingSystem.IsWindows()
                ? new[] { CudaAPI.LibNameWindows }
                : new[]
                {
                    CudaAPI.LibNameLinux, "libcuda.so", "libcuda.so.1", "libcuda"
                };
            foreach (var name in candidates)
            {
                if (NativeLibrary.TryLoad(name, out driver))
                    return true;
            }
            driver = IntPtr.Zero;
            return false;
        }

        private static bool TryGet(IntPtr driver, string export, out IntPtr address) =>
            NativeLibrary.TryGetExport(driver, export, out address);

        private static void EnsureSupported()
        {
            if (!IsSupported)
            {
                throw new NotSupportedException(
                    "The CUDA driver on this machine does not expose the CUDA graph API " +
                    "(cuGraph*). A newer NVIDIA driver is required.");
            }
        }

        public static void BeginCapture(IntPtr stream, CudaStreamCaptureMode mode)
        {
            EnsureSupported();
            CudaException.ThrowIfFailed(cuStreamBeginCapture(stream, (int)mode));
        }

        public static IntPtr EndCapture(IntPtr stream)
        {
            EnsureSupported();
            IntPtr graph;
            CudaException.ThrowIfFailed(cuStreamEndCapture(stream, &graph));
            return graph;
        }

        public static CudaStreamCaptureStatus GetCaptureStatus(IntPtr stream)
        {
            EnsureSupported();
            int status;
            CudaException.ThrowIfFailed(cuStreamIsCapturing(stream, &status));
            return (CudaStreamCaptureStatus)status;
        }

        public static IntPtr Instantiate(IntPtr graph)
        {
            EnsureSupported();
            IntPtr exec;
            CudaException.ThrowIfFailed(
                cuGraphInstantiateWithFlags(&exec, graph, 0UL));
            return exec;
        }

        public static void Launch(IntPtr graphExec, IntPtr stream)
        {
            EnsureSupported();
            CudaException.ThrowIfFailed(cuGraphLaunch(graphExec, stream));
        }

        public static void Upload(IntPtr graphExec, IntPtr stream)
        {
            EnsureSupported();
            CudaException.ThrowIfFailed(cuGraphUpload(graphExec, stream));
        }

        private static void EnsureNodeUpdates()
        {
            if (!SupportsNodeUpdates)
            {
                throw new NotSupportedException(
                    "The CUDA driver on this machine cannot change single operations of a " +
                    "graph. A newer NVIDIA driver is required.");
            }
        }

        /// <summary>
        /// Returns the node that the next operation of a recording stream will wait for:
        /// the one of its last operation.
        /// </summary>
        public static IntPtr GetLastCapturedNode(IntPtr stream)
        {
            EnsureNodeUpdates();
            int status;
            IntPtr* nodes;
            nuint count;
            CudaException.ThrowIfFailed(
                cuStreamGetCaptureInfo(stream, &status, null, null, &nodes, &count));
            if ((CudaStreamCaptureStatus)status != CudaStreamCaptureStatus.Active || count != 1)
            {
                throw new InvalidOperationException(
                    $"One last operation expected in this recording, found {count} ({(CudaStreamCaptureStatus)status}).");
            }
            return nodes[0]; // the array belongs to the driver until the next call for this stream
        }

        /// <summary>Gives a launch of a graph another size and other arguments.</summary>
        public static void SetLaunch(
            IntPtr graphExec,
            CudaGraphOperation launch,
            in Index3D gridDim,
            ReadOnlySpan<byte> arguments)
        {
            EnsureNodeUpdates();
            nuint size = (nuint)arguments.Length;
            fixed (byte* buffer = arguments)
            {
                // The same way of handing over arguments as LaunchKernelWithStruct
                void** extra = stackalloc void*[5];
                extra[0] = (void*)1; // CU_LAUNCH_PARAM_BUFFER_POINTER
                extra[1] = buffer;
                extra[2] = (void*)2; // CU_LAUNCH_PARAM_BUFFER_SIZE
                extra[3] = &size;
                extra[4] = (void*)0; // CU_LAUNCH_PARAM_END
                var node = new KernelNodeParams
                {
                    Function = launch.Kernel!.FunctionPtr,
                    GridX = (uint)gridDim.X,
                    GridY = (uint)gridDim.Y,
                    GridZ = (uint)gridDim.Z,
                    GroupX = (uint)launch.GroupDim.X,
                    GroupY = (uint)launch.GroupDim.Y,
                    GroupZ = (uint)launch.GroupDim.Z,
                    SharedMemory = (uint)launch.DynamicSharedMemory,
                    Extra = extra,
                };
                CudaException.ThrowIfFailed(
                    cuGraphExecKernelNodeSetParams(graphExec, launch.NodePtr, &node));
            }
        }

        /// <summary>Gives a copy of a graph other addresses and another length.</summary>
        public static void SetCopy(
            IntPtr graphExec,
            IntPtr node,
            IntPtr context,
            long target,
            long source,
            long length)
        {
            EnsureNodeUpdates();
            // Everything else stays as the driver recorded it, the kinds of memory above all
            CopyNodeParams copy;
            CudaException.ThrowIfFailed(cuGraphMemcpyNodeGetParams(node, &copy));
            copy.Source.MoveTo(source);
            copy.Target.MoveTo(target);
            copy.Width = (nuint)length;
            CudaException.ThrowIfFailed(
                cuGraphExecMemcpyNodeSetParams(graphExec, node, &copy, context));
        }

        /// <summary>Reads a CUfunction_attribute of a kernel function.</summary>
        public static CudaError FuncGetAttribute(IntPtr function, int attribute, out int value)
        {
            value = 0;
            if (!SupportsFuncAttributes)
                return CudaError.CUDA_ERROR_NOT_SUPPORTED;
            int v;
            var error = cuFuncGetAttribute(&v, attribute, function);
            value = v;
            return error;
        }

        /// <summary>Sets a CUfunction_attribute of a kernel function.</summary>
        public static CudaError FuncSetAttribute(IntPtr function, int attribute, int value) =>
            SupportsFuncAttributes
                ? cuFuncSetAttribute(function, attribute, value)
                : CudaError.CUDA_ERROR_NOT_SUPPORTED;

        /// <summary>True if the stream has work that is not done. (Every driver has cuStreamQuery.)</summary>
        public static bool StreamIsBusy(IntPtr stream) =>
            cuStreamQuery != null && cuStreamQuery(stream) == CudaError.CUDA_ERROR_NOT_READY;

        public static void StreamWaitEvent(IntPtr stream, IntPtr @event)
        {
            if (!SupportsStreamWaitEvent)
                throw new NotSupportedException("The CUDA driver on this machine does not export cuStreamWaitEvent.");
            CudaException.ThrowIfFailed(cuStreamWaitEvent(stream, @event, 0u));
        }

        public static CudaError DestroyExec(IntPtr graphExec) =>
            IsSupported ? cuGraphExecDestroy(graphExec) : CudaError.CUDA_SUCCESS;

        public static CudaError DestroyGraph(IntPtr graph) =>
            IsSupported ? cuGraphDestroy(graph) : CudaError.CUDA_SUCCESS;
    }

    /// <summary>
    /// Represents a captured CUDA graph (a recorded sequence of GPU operations).
    /// Instantiate it into a <see cref="CudaGraphExec"/> to replay the sequence with a
    /// single <c>cuGraphLaunch</c> instead of re-issuing every kernel launch on the host.
    /// </summary>
    /// <remarks>
    /// Obtain one via <see cref="CudaStream.EndCapture"/> after a
    /// <see cref="CudaStream.BeginCapture(CudaStreamCaptureMode)"/> /
    /// run-one-step / end-capture sequence. The captured device pointers and launch
    /// configuration are fixed at capture time, so the buffers a captured kernel reads
    /// and writes must stay allocated and at stable addresses for the lifetime of any
    /// derived <see cref="CudaGraphExec"/>.
    /// </remarks>
    public sealed class CudaGraph : AcceleratorObject
    {
        #region Instance

        private IntPtr graphPtr;

        internal CudaGraph(
            CudaAccelerator accelerator,
            IntPtr graphPtr,
            CudaGraphOperation[] operations)
            : base(accelerator)
        {
            this.graphPtr = graphPtr;
            Operations = operations;
            foreach (var operation in operations)
                operation.Graph = this;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the underlying native <c>CUgraph</c> handle.
        /// </summary>
        public IntPtr GraphPtr => graphPtr;

        /// <summary>
        /// The launches, copies and fills of this graph in the order they were issued, if
        /// the recording was told to keep them
        /// (<see cref="CudaStream.BeginCapture(CudaStreamCaptureMode, bool)"/>); empty
        /// otherwise.
        /// </summary>
        public IReadOnlyList<CudaGraphOperation> Operations { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Instantiates this graph into an executable graph that can be launched and
        /// re-launched. Allocate once, replay per decode step.
        /// </summary>
        /// <returns>The executable graph.</returns>
        public CudaGraphExec Instantiate()
        {
            if (graphPtr == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(CudaGraph));
            using var binding = Accelerator.BindScoped();
            var exec = CudaGraphNativeMethods.Instantiate(graphPtr);
            return new CudaGraphExec((CudaAccelerator)Accelerator, exec, this);
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes this graph. The associated accelerator is bound and active.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (graphPtr == IntPtr.Zero)
                return;

            CudaException.VerifyDisposed(
                disposing,
                CudaGraphNativeMethods.DestroyGraph(graphPtr));
            graphPtr = IntPtr.Zero;
        }

        #endregion
    }
}
