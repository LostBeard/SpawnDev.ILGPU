// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLAccelerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System.Diagnostics.CodeAnalysis;
using ILGPU.Backends.IL;
using ILGPU.Backends.OpenCL;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;
using static ILGPU.Runtime.OpenCL.CLAPI;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Represents an OpenCL accelerator (CPU or GPU device).
    /// </summary>
    public sealed class CLAccelerator : KernelAccelerator<CLCompiledKernel, CLKernel>
    {
        #region Static

        /// <summary>
        /// Represents the <see cref="CurrentAPI"/> property.
        /// </summary>
        internal static readonly MethodInfo GetCLAPIMethod =
            typeof(CLAPI).GetProperty(
                nameof(CurrentAPI),
                BindingFlags.Public | BindingFlags.Static)
            .ThrowIfNull()
            .GetGetMethod()
            .ThrowIfNull();

        /// <summary>
        /// Represents the <see cref="CLAPI.LaunchKernelWithStreamBinding(
        /// CLStream, CLKernel, RuntimeKernelConfig)"/> method.
        /// </summary>
        private static readonly MethodInfo GenericLaunchKernelMethod =
            typeof(CLAPI).GetMethod(
                nameof(CLAPI.LaunchKernelWithStreamBinding),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .ThrowIfNull();

        /// <summary>
        /// Represents the <see cref="CLKernel.BeginLaunch"/> method.
        /// </summary>
        private static readonly MethodInfo BeginLaunchMethod =
            typeof(CLKernel).GetMethod(
                nameof(CLKernel.BeginLaunch),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .ThrowIfNull();

        /// <summary>
        /// Represents the <see cref="CLKernel.EndLaunch"/> method.
        /// </summary>
        private static readonly MethodInfo EndLaunchMethod =
            typeof(CLKernel).GetMethod(
                nameof(CLKernel.EndLaunch),
                BindingFlags.NonPublic | BindingFlags.Instance)
            .ThrowIfNull();

        /// <summary>
        /// Represents the <see cref="CLException.ThrowIfFailed(CLError)" /> method.
        /// </summary>
        internal static readonly MethodInfo ThrowIfFailedMethod =
            typeof(CLException).GetMethod(
                nameof(CLException.ThrowIfFailed),
                BindingFlags.Public | BindingFlags.Static)
            .ThrowIfNull();

        /// <summary>
        /// Specifies the kernel entry point name for the following dummy kernels.
        /// </summary>
        private const string DummyKernelName = "ILGPUTestKernel";

        /// <summary>
        /// The first dummy kernel that is compiled during accelerator initialization.
        /// </summary>
        private const string DummyKernelSource =
            "__kernel void " + DummyKernelName + "(\n" +
            "   __global const int *a,\n" +
            "   __global const int *b,\n" +
            "   __global int *c) { \n" +
            "   size_t i = get_global_id(0);\n" +
            "   c[i] = a[i] + b[i];\n}";

        /// <summary>
        /// The name of an <see cref="AppContext"/> switch: if it is on, accelerators are
        /// created as if their device had no sub-groups.
        /// </summary>
        /// <remarks>
        /// A warp is a sub-group in OpenCL. Without sub-groups (NVIDIA's driver) every
        /// thread is a warp of its own: <see cref="Warp.WarpSize"/> is 1, and shuffles,
        /// broadcasts, reductions and scans of a warp give the thread its own value.
        /// The switch is there to test a program for such devices on another one.
        /// </remarks>
        public const string NoSubGroupsSwitch = "ILGPU.OpenCL.NoSubGroups";

        /// <summary>
        /// The name of an <see cref="AppContext"/> switch: if it is on, accelerators are
        /// created as if their device had sub-groups but no shuffles.
        /// </summary>
        /// <remarks>
        /// Shuffles are extensions of their own, which AMD's driver does not have.
        /// <see cref="Warp.Shuffle{T}(T, int)"/> is refused on such devices. The switch is
        /// there to test a program for them on another one.
        /// </remarks>
        public const string NoSubGroupShuffleSwitch = "ILGPU.OpenCL.NoSubGroupShuffle";

        /// <summary>
        /// The second dummy kernel that is compiled during accelerator initialization.
        /// </summary>
        private const string DummySubGroupKernelSource =
            "__kernel void " + DummyKernelName + "(\n" +
            "   __global int *a," +
            "   const int n) { \n" +
            "   size_t i = get_global_id(0);\n" +
            "   size_t j = get_sub_group_id();\n" +
            "   a[i] = sub_group_broadcast(j, n);\n}";

        /// <summary>
        /// All subgroup extensions (base: broadcast, get_sub_group_size, etc.).
        /// </summary>
        private static readonly ImmutableArray<string> SubGroupExtensions =
            ImmutableArray.Create(
                "cl_khr_subgroups",
                "cl_intel_subgroups");

        /// <summary>
        /// The warp size the first dummy kernel gave for a device. The answers of the
        /// two dummy kernels are kept for the life of the process: they are the same
        /// for every accelerator of a device, and each build takes time. On a machine
        /// with an Intel and an NVIDIA GPU (drivers 31.0.101.2145 and 430.63) the
        /// fourth program built for the Intel device also broke CUDA in that process,
        /// without ILGPU too, so two accelerators were enough.
        /// </summary>
        private static readonly ConcurrentDictionary<IntPtr, int> KnownWarpSizes =
            new ConcurrentDictionary<IntPtr, int>();

        /// <summary>
        /// What the second dummy kernel gave for a device and a group size: whether sub
        /// groups work, and their size.
        /// </summary>
        private static readonly ConcurrentDictionary<
            (IntPtr Device, int GroupSize),
            (bool Builds, bool Supported, int WarpSize)> KnownSubGroups =
            new ConcurrentDictionary<(IntPtr, int), (bool, bool, int)>();

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new OpenCL accelerator.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="description">The accelerator description.</param>
        internal CLAccelerator(Context context, CLDevice description)
            : base(context, description)
        {
            Backends.Backend.EnsureRunningOnNativePlatform();
            // Note: GenericAddressSpace is optional in OpenCL 3.0.
            // The code generator uses explicit address space qualifiers
            // (__global, __local, __private) so generic address space
            // is not required for kernel compilation.

            // Create new context
            CLException.ThrowIfFailed(
                CurrentAPI.CreateContext(DeviceId, out var contextPtr));
            NativePtr = contextPtr;

            Bind();
            DefaultStream = CreateStreamInternal();

            InitVendorFeatures();
            InitSubGroupSupport(description);
            if (!Capabilities.SubGroups)
                WarpSize = 1;
            Init(new CLBackend(Context, Capabilities, Vendor, CLStdVersion));
        }

        /// <summary>
        /// Initializes major vendor features.
        /// </summary>
        private void InitVendorFeatures()
        {
            // Check major vendor features
            if (Device.Vendor == CLDeviceVendor.Nvidia ||
                Device.Vendor == CLDeviceVendor.AMD)
            {
                return;
            }
            if (KnownWarpSizes.TryGetValue(DeviceId, out int knownWarpSize))
            {
                WarpSize = knownWarpSize;
                return;
            }
            // Compile dummy kernel to resolve additional information
            CLException.ThrowIfFailed(CLKernel.LoadKernel(
                this,
                DummyKernelName,
                DummyKernelSource,
                CVersion,
                out IntPtr programPtr,
                out IntPtr kernelPtr,
                out var _));
            try
            {
                // Resolve information
                WarpSize = CurrentAPI.GetKernelWorkGroupInfo<IntPtr>(
                    kernelPtr,
                    DeviceId,
                    CLKernelWorkGroupInfoType
                        .CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE).ToInt32();
                KnownWarpSizes[DeviceId] = WarpSize;
            }
            finally
            {
                CLException.ThrowIfFailed(
                    CurrentAPI.ReleaseKernel(kernelPtr));
                CLException.ThrowIfFailed(
                    CurrentAPI.ReleaseProgram(programPtr));
            }
        }

        /// <summary>
        /// Initializes support for sub groups.
        /// </summary>
        /// <param name="acceleratorId">The current accelerator id.</param>
        private void InitSubGroupSupport(CLDevice acceleratorId)
        {
            // Check sub group support
            Capabilities.SubGroups =
                acceleratorId.HasAnyExtension(SubGroupExtensions) &&
                !(AppContext.TryGetSwitch(NoSubGroupsSwitch, out bool without) && without);
            if (!Capabilities.SubGroups)
                return;

            var key = (DeviceId, MaxNumThreadsPerGroup);
            if (!KnownSubGroups.TryGetValue(key, out var subGroups))
            {
                subGroups = TestSubGroups(acceleratorId);
                // A build can fail for a passing reason, so only an answer is kept
                if (!subGroups.Builds)
                    return;
                KnownSubGroups[key] = subGroups;
            }
            Capabilities.SubGroups = subGroups.Supported;
            if (subGroups.Supported)
                WarpSize = subGroups.WarpSize;

            // Shuffle: Intel has it in cl_intel_subgroups; others need Khronos extensions
            // (one for shuffles to any lane, one for those up and down)
            bool hasKhronosShuffle = acceleratorId.HasAllExtensions(
                CLCapabilityContext.SubGroupShuffleExtensions);
            bool hasIntelShuffle = Device.Vendor == CLDeviceVendor.Intel;
            Capabilities.SubGroupShuffle = (hasIntelShuffle || hasKhronosShuffle) &&
                !(AppContext.TryGetSwitch(NoSubGroupShuffleSwitch, out bool noShuffle) &&
                noShuffle);

            // Add extension pragmas for codegen
            var subgroupExts = Device.Vendor == CLDeviceVendor.Intel &&
                acceleratorId.HasExtension("cl_intel_subgroups")
                ? ImmutableArray.Create("cl_intel_subgroups")
                : ImmutableArray.Create("cl_khr_subgroups");
            var shuffleExts = Capabilities.SubGroupShuffle && !hasIntelShuffle
                ? CLCapabilityContext.SubGroupShuffleExtensions
                : ImmutableArray<string>.Empty;
            Capabilities.AddSubGroupExtensions(subgroupExts, shuffleExts);
        }

        /// <summary>
        /// Builds the second dummy kernel and asks for its sub group size.
        /// </summary>
        private (bool Builds, bool Supported, int WarpSize) TestSubGroups(
            CLDevice acceleratorId)
        {
            // Prefix with extension pragma for compilation
            string subgroupPragma = acceleratorId.HasExtension("cl_intel_subgroups")
                ? "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
                : "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
            string dummySubGroupSource = subgroupPragma + DummySubGroupKernelSource;

            if (CLKernel.LoadKernel(
                this,
                DummyKernelName,
                dummySubGroupSource,
                CVersion,
                out IntPtr programPtr,
                out IntPtr kernelPtr,
                out var _) != CLError.CL_SUCCESS)
            {
                return (false, false, 0);
            }

            try
            {
                var localGroupSizes = new IntPtr[]
                {
                    new IntPtr(MaxNumThreadsPerGroup)
                };
                bool supported = acceleratorId.TryGetKernelSubGroupInfo(
                    kernelPtr,
                    DeviceId,
                    CLKernelSubGroupInfoType
                        .CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE_KHR,
                    localGroupSizes,
                    out IntPtr subGroupSize);
                return (true, supported, subGroupSize.ToInt32());
            }
            finally
            {
                CLException.ThrowIfFailed(
                    CurrentAPI.ReleaseKernel(kernelPtr));
                CLException.ThrowIfFailed(
                    CurrentAPI.ReleaseProgram(programPtr));
            }
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the parent OpenCL device.
        /// </summary>
        public new CLDevice Device => base.Device.AsNotNullCast<CLDevice>();

        /// <summary>
        /// True (the default): programs are built with -cl-fp32-correctly-rounded-divide-sqrt on a device that reports
        /// <see cref="CLDevice.SupportsCorrectlyRoundedDivideSqrt"/>, so fp32 `/` and sqrt give what .NET gives
        /// (OpenCL C otherwise allows 2.5 / 3 ulp; AMD RX 590: 24f / 48 = 0.49999997). False only to compare; read
        /// when a kernel is loaded. <see cref="MathMode.Fast"/> never uses the option.
        /// </summary>
        public static bool CorrectlyRoundedFp32DivideSqrt { get; set; } = true;

        /// <summary>
        /// Returns the native OpenCL platform id.
        /// </summary>
        public IntPtr PlatformId => Device.PlatformId;

        /// <summary>
        /// Returns the associated platform name.
        /// </summary>
        public string PlatformName => Device.PlatformName;

        /// <summary>
        /// Returns the associated platform version.
        /// </summary>
        public CLPlatformVersion PlatformVersion => Device.PlatformVersion;

        /// <summary>
        /// Returns the associated vendor.
        /// </summary>
        public string VendorName => Device.VendorName;

        /// <summary>
        /// Returns the main accelerator vendor type.
        /// </summary>
        public CLDeviceVendor Vendor => Device.Vendor;

        /// <summary>
        /// Returns the native OpenCL device id.
        /// </summary>
        public IntPtr DeviceId => Device.DeviceId;

        /// <summary>
        /// Returns the OpenCL device type.
        /// </summary>
        public CLDeviceType DeviceType => Device.DeviceType;

        /// <summary>
        /// Returns the clock rate.
        /// </summary>
        public int ClockRate => Device.ClockRate;

        /// <summary>
        /// Returns the supported OpenCL C version.
        /// </summary>
        public CLCVersion CVersion => Device.CVersion;

        /// <summary>
        /// Returns the OpenCL C version passed to -cl-std.
        /// </summary>
        public CLCVersion CLStdVersion => Device.CLStdVersion;

        /// <summary>
        /// Returns the OpenCL backend of this accelerator.
        /// </summary>
        public new CLBackend Backend => base.Backend.AsNotNullCast<CLBackend>();

        /// <summary>
        /// Returns the capabilities of this accelerator.
        /// </summary>
        public new CLCapabilityContext Capabilities => Device.Capabilities;

        #endregion

        #region Methods

        /// <inheritdoc/>
        public override LaunchMeasurement MeasureLaunches() =>
            Context.Properties.EnableProfiling
            ? MeasureLaunchesWithMarkers()
            : throw new NotSupportedException(
                "OpenCL measures launches in a context with profiling only: Context.Create(builder => builder.OpenCL().Profiling())");

        /// <inheritdoc/>
        public override TExtension CreateExtension<TExtension, TExtensionProvider>(
            TExtensionProvider provider) =>
            provider.CreateOpenCLExtension(this);

        /// <inheritdoc/>
        protected override MemoryBuffer AllocateRawInternal(
            long length,
            int elementSize,
            int bitsPerElement) =>
            new CLMemoryBuffer(this, length, elementSize, bitsPerElement);

        /// <inheritdoc/>
        protected override CLKernel CreateKernel(CLCompiledKernel compiledKernel)
        {
            // Verify OpenCL C version
            if (compiledKernel.CVersion > CLStdVersion)
            {
                throw new NotSupportedException(
                    string.Format(
                        RuntimeErrorMessages.NotSupportedOpenCLCVersion,
                        compiledKernel.CVersion));
            }

            return new CLKernel(this, compiledKernel, null);
        }

        /// <inheritdoc/>
        protected override CLKernel CreateKernel(
            CLCompiledKernel compiledKernel,
            MethodInfo launcher) =>
            new CLKernel(this, compiledKernel, launcher);

        /// <inheritdoc/>
        protected override AcceleratorStream CreateStreamInternal() =>
            new CLStream(this);

        /// <summary>
        /// Creates a <see cref="CLStream"/> object from an externally
        /// created stream/queue using its pointer.
        /// </summary>
        /// <param name="ptr">The pointer to use while creating the new stream.</param>
        /// <param name="responsible">
        /// Whether ILGPU is responsible of disposing this stream.
        /// </param>
        /// <returns>The created stream.</returns>
        public CLStream CreateStream(IntPtr ptr, bool responsible) =>
            new CLStream(this, ptr, responsible);

        /// <inheritdoc/>
        internal override bool ReleasesFinalizedObjectsLater => true;

        /// <summary cref="Accelerator.Synchronize"/>
        protected unsafe override void SynchronizeInternal()
        {
            // All the events to wait on. Each event represents the completion
            // of all operations queued prior to said event.
            var streamInstances = InlineList<CLStream>.Create(4);
            var streamEvents = InlineList<IntPtr>.Create(4);
            try
            {
                ForEachChildObject<CLStream>(stream =>
                {
                    // Ignore disposed command queues at this point
                    if (stream.CommandQueue == IntPtr.Zero)
                        return;

                    // Low cost IntPtr* (cl_event*) allocation
                    IntPtr* resultEvent = stackalloc IntPtr[1];
                    CLException.ThrowIfFailed(
                        CurrentAPI.EnqueueBarrierWithWaitList(
                            stream.CommandQueue,
                            Array.Empty<IntPtr>(),
                            resultEvent));

                    // Dereference the pointer so we can store it
                    streamEvents.Add(*resultEvent);

                    // Keep the stream instance alive to avoid automatic disposal
                    streamInstances.Add(stream);
                });

                // Wait for all the events to fire, which would mean all operations
                // queued on an accelerator prior to synchronization have finished
                if (streamEvents.Count > 0)
                {
                    CLException.ThrowIfFailed(
                        CurrentAPI.WaitForEvents(streamEvents));
                }
            }
            finally
            {
                // Clean up the events we made
                foreach (var streamEvent in streamEvents)
                {
                    CLException.ThrowIfFailed(
                        CurrentAPI.ReleaseEvent(streamEvent));
                }
            }
        }

        /// <summary cref="Accelerator.OnBind"/>
        protected override void OnBind() { }

        /// <summary cref="Accelerator.OnUnbind"/>
        protected override void OnUnbind() { }

        #endregion

        #region Peer Access

        /// <summary cref="Accelerator.CanAccessPeerInternal(Accelerator)"/>
        protected override bool CanAccessPeerInternal(Accelerator otherAccelerator) =>
            false;

        /// <summary cref="Accelerator.EnablePeerAccessInternal(Accelerator)"/>
        protected override void EnablePeerAccessInternal(Accelerator otherAccelerator) =>
            throw new InvalidOperationException(
                RuntimeErrorMessages.CannotEnablePeerAccessToOtherAccelerator);

        /// <summary cref="Accelerator.DisablePeerAccessInternal(Accelerator)"/>
        protected override void DisablePeerAccessInternal(Accelerator otherAccelerator)
        { }

        #endregion

        #region General Launch Methods

        /// <summary cref="KernelAccelerator{TCompiledKernel, TKernel}
        /// .GenerateKernelLauncherMethod(TCompiledKernel, int)"/>
        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = global::ILGPU.Util.TrimmingAnnotations.UnconstrainedGeneric)]
        protected override MethodInfo GenerateKernelLauncherMethod(
            CLCompiledKernel kernel,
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

            // Load kernel instance
            var kernelLocal = emitter.DeclareLocal(typeof(CLKernel));
            KernelLauncherBuilder.EmitLoadKernelArgument<CLKernel, ILEmitter>(
                Kernel.KernelInstanceParamIdx,
                emitter);
            emitter.Emit(LocalOperation.Store, kernelLocal);

            // The kernel object holds the arguments until they are launched: two threads
            // that launch the same kernel must not mix theirs
            emitter.Emit(LocalOperation.Load, kernelLocal);
            emitter.EmitCall(BeginLaunchMethod);
            launcher.ILGenerator.BeginExceptionBlock();

            // Map all kernel arguments
            var argumentMapper = Backend.ArgumentMapper;
            argumentMapper.Map(
                emitter,
                kernelLocal,
                Context.TypeContext,
                entryPoint);

            // Load current driver API
            emitter.EmitCall(GetCLAPIMethod);

            // Load stream
            KernelLauncherBuilder.EmitLoadAcceleratorStream<CLStream, ILEmitter>(
                Kernel.KernelStreamParamIdx,
                emitter);

            // Load kernel
            emitter.Emit(LocalOperation.Load, kernelLocal);

            // Load dimensions
            KernelLauncherBuilder.EmitLoadRuntimeKernelConfig(
                entryPoint,
                emitter,
                Kernel.KernelParamDimensionIdx,
                MaxGridSize,
                MaxGroupSize,
                customGroupSize);

            // Dispatch kernel
            var launchMethod = GenericLaunchKernelMethod.MakeGenericMethod(
                entryPoint.SharedMemory.HasDynamicMemory
                ? typeof(DynamicSharedMemoryHandler)
                : typeof(DefaultLaunchHandler));
            emitter.EmitCall(launchMethod);

            // Emit ThrowIfFailed
            emitter.EmitCall(ThrowIfFailedMethod);

            launcher.ILGenerator.BeginFinallyBlock();
            emitter.Emit(LocalOperation.Load, kernelLocal);
            emitter.EmitCall(EndLaunchMethod);
            launcher.ILGenerator.EndExceptionBlock();

            emitter.Emit(OpCodes.Ret);
            emitter.Finish();

            return launcher.Finish();
        }

        #endregion

        #region Occupancy

        /// <summary cref="Accelerator.EstimateMaxActiveGroupsPerMultiprocessor(
        /// Kernel, int, int)"/>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes)
        {
            if (dynamicSharedMemorySizeInBytes > 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(dynamicSharedMemorySizeInBytes));
            }

            groupSize = IntrinsicMath.Min(groupSize, MaxNumThreadsPerGroup);
            return MaxNumThreadsPerGroup / groupSize;
        }

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, Func{int, int}, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            int maxGroupSize,
            out int minGridSize) =>
            throw new NotSupportedException();

        /// <summary>
        /// AMD OpenCL reports free device memory (<c>CL_DEVICE_GLOBAL_FREE_MEMORY_AMD</c>, in KiB: the total free and the
        /// largest free block); the other vendors have no such query and answer from the budget, if any.
        /// </summary>
        public override bool TryGetFreeMemory(out long freeBytes)
        {
            if (!Device.HasExtension("cl_amd_device_attribute_query"))
                return TryGetFreeBudget(out freeBytes);
            try
            {
                var values = new IntPtr[2];
                CurrentAPI.GetDeviceInfo(DeviceId, CLDeviceInfoType.CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, values);
                freeBytes = ClampFreeToBudget(values[0].ToInt64() * 1024);
                return true;
            }
            catch (CLException)
            {
                return TryGetFreeBudget(out freeBytes);
            }
        }

        /// <summary cref="Accelerator.EstimateGroupSizeInternal(
        /// Kernel, int, int, out int)"/>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int minGridSize)
        {
            if (dynamicSharedMemorySizeInBytes > 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(dynamicSharedMemorySizeInBytes));
            }

            if (maxGroupSize < 1)
                maxGroupSize = MaxNumThreadsPerGroup;

            var clKernel = kernel.AsNotNullCast<CLKernel>();
            var workGroupSizeNative = CurrentAPI.GetKernelWorkGroupInfo<IntPtr>(
                clKernel.KernelPtr,
                DeviceId,
                CLKernelWorkGroupInfoType.CL_KERNEL_WORK_GROUP_SIZE);
            int workGroupSize = workGroupSizeNative.ToInt32();
            workGroupSize = IntrinsicMath.Min(workGroupSize, maxGroupSize);
            minGridSize = IntrinsicMath.DivRoundUp(MaxNumThreads, workGroupSize);

            return workGroupSize;
        }

        #endregion

        #region Page Lock Scope

        /// <inheritdoc/>
        protected unsafe override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(
            IntPtr pinned,
            long numElements)
        {
            if (!Device.HasUnifiedMemory &&
                CLPageLock.TryCreate(
                    this,
                    pinned,
                    numElements * Interop.SizeOf<T>()) is { } pageLock)
            {
                return new CLPageLockScope<T>(this, pageLock, numElements);
            }
            Trace.WriteLine(RuntimeErrorMessages.NotSupportedPageLock);
            return new NullPageLockScope<T>(this, pinned, numElements, true);
        }

        /// <summary>
        /// Returns the queue on which page locks are made and ended. They wait for their
        /// queue, so they have one without other work.
        /// </summary>
        internal IntPtr GetPageLockQueue()
        {
            lock (pageLockQueueLock)
            {
                if (pageLockQueue == IntPtr.Zero)
                {
                    CLException.ThrowIfFailed(
                        CurrentAPI.CreateCommandQueue(
                            PlatformVersion,
                            DeviceId,
                            NativePtr,
                            default,
                            out pageLockQueue));
                }
                return pageLockQueue;
            }
        }

        private readonly object pageLockQueueLock = new object();
        private IntPtr pageLockQueue;
        private int numPageLocks;

        /// <summary>
        /// Returns true if host memory is locked for this accelerator.
        /// </summary>
        internal bool HasPageLocks => Volatile.Read(ref numPageLocks) > 0;

        /// <summary>
        /// Counts a page lock that begins or ends.
        /// </summary>
        /// <param name="change">1 or -1.</param>
        internal void AddPageLocks(int change) =>
            Interlocked.Add(ref numPageLocks, change);

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes the current OpenCL context.
        /// </summary>
        protected override void DisposeAccelerator_SyncRoot(bool disposing)
        {
            if (pageLockQueue != IntPtr.Zero)
            {
                CLException.VerifyDisposed(
                    disposing,
                    CurrentAPI.ReleaseCommandQueue(pageLockQueue));
                pageLockQueue = IntPtr.Zero;
            }

            // Dispose the current context
            CLException.VerifyDisposed(
                disposing,
                CurrentAPI.ReleaseContext(NativePtr));
        }

        #endregion
    }
}
