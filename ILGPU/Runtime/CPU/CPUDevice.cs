// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2021-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPUDevice.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Collections.Immutable;
using System.Threading;

namespace ILGPU.Runtime.CPU
{
    /// <summary>
    /// Specifies a simulator kind of a <see cref="CPUDevice"/> instance.
    /// </summary>
    public enum CPUDeviceKind
    {
        /// <summary>
        /// A CPU accelerator that simulates a common configuration of a default GPU
        /// simulator with 1 multiprocessor, a warp size of 4 and 4 warps per
        /// multiprocessor.
        /// </summary>
        Default,

        /// <summary>
        /// a CPU accelerator that simulates a common configuration of an NVIDIA GPU
        /// with 1 multiprocessor.
        /// </summary>
        Nvidia,

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of an AMD GPU with
        /// 1 multiprocessor.
        /// </summary>
        AMD,

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of a legacy GCN AMD
        /// GPU with 1 multiprocessor.
        /// </summary>
        LegacyAMD,

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of an Intel GPU
        /// with 1 multiprocessor.
        /// </summary>
        Intel
    }

    /// <summary>
    /// Represents a single CPU device.
    /// </summary>
    [DeviceType(AcceleratorType.CPU)]
    public sealed class CPUDevice : Device
    {
        #region Constants

        /// <summary>
        /// The default warp size of 8 threads per warp.
        /// Matches the Wasm backend's proven group size of 64 (8 warps x 8 threads).
        /// </summary>
        private const int DefaultWarpSize = 8;

        /// <summary>
        /// The default number of 8 warps per multiprocessor.
        /// </summary>
        private const int DefaultNumWarpsPerMultiprocessor = 8;

        /// <summary>
        /// The default number of multiprocessors = the machine's logical processor count, so the
        /// CPU simulator runs that many thread-groups in parallel (one group per core). Combined
        /// with cooperative (sequential) within-group scheduling this gives cross-core parallelism
        /// WITHOUT oversubscribing a single group's worth of threads across all cores - the cause
        /// of the in-kernel-Group.Barrier thrash. Was a hardcoded 1 (all parallelism crammed into a
        /// single oversubscribed group).
        /// </summary>
        private static readonly int DefaultNumMultiprocessors =
            Math.Max(1, Environment.ProcessorCount);

        #endregion

        #region Static

        /// <summary>
        /// An implicitly defined CPU accelerator that is not intended for simulation
        /// purposes. Instead, it acts as a placeholder accelerator for buffers that
        /// are implicitly associated with a parent CPU accelerator.
        /// </summary>
        internal static readonly CPUDevice Implicit =
            new CPUDevice(
                numThreadsPerWarp: 0,
                numWarpsPerMultiprocessor: 0,
                numMultiprocessors: 0,
                skipChecks: true);

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of a default GPU
        /// simulator with 1 multiprocessor, a warp size of 4 and 4 warps per
        /// multiprocessor.
        /// </summary>
        public static readonly CPUDevice Default =
            new CPUDevice(
                DefaultWarpSize,
                DefaultNumWarpsPerMultiprocessor,
                DefaultNumMultiprocessors);

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of an NVIDIA GPU with
        /// 1 multiprocessor.
        /// </summary>
        public static readonly CPUDevice Nvidia =
            new CPUDevice(
                numThreadsPerWarp: 32,
                numWarpsPerMultiprocessor: 32,
                numMultiprocessors: 1);

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of an AMD GPU with 1
        /// multiprocessor.
        /// </summary>
        public static readonly CPUDevice AMD =
            new CPUDevice(
                numThreadsPerWarp: 32,
                numWarpsPerMultiprocessor: 8,
                numMultiprocessors: 1);

        /// A CPU accelerator that simulates a common configuration of a legacy GCN AMD
        /// GPU with 1 multiprocessor.
        public static readonly CPUDevice LegacyAMD =
            new CPUDevice(
                numThreadsPerWarp: 64,
                numWarpsPerMultiprocessor: 4,
                numMultiprocessors: 1);

        /// <summary>
        /// A CPU accelerator that simulates a common configuration of an Intel GPU with
        /// 1 multiprocessor.
        /// </summary>
        public static readonly CPUDevice Intel =
            new CPUDevice(
                numThreadsPerWarp: 16,
                numWarpsPerMultiprocessor: 8,
                numMultiprocessors: 1);

        /// <summary>
        /// Maps <see cref="CPUDeviceKind"/> values to
        /// <see cref="CPUDevice"/> instances.
        /// </summary>
        public static readonly ImmutableArray<CPUDevice> All =
            ImmutableArray.Create(new CPUDevice[]
        {
            Default,
            Nvidia,
            AMD,
            LegacyAMD,
            Intel,
        });

        /// <summary>
        /// Gets a specific CPU device.
        /// </summary>
        /// <param name="kind">The CPU device kind.</param>
        /// <returns>The CPU device.</returns>
        public static CPUDevice GetDevice(
            CPUDeviceKind kind) =>
            kind < CPUDeviceKind.Default || kind > CPUDeviceKind.Intel
            ? throw new ArgumentOutOfRangeException(nameof(kind))
            : All[(int)kind];

        /// <summary>
        /// Returns CPU devices.
        /// </summary>
        /// <param name="predicate">
        /// The predicate to include a given device.
        /// </param>
        /// <returns>All CPU devices.</returns>
        public static ImmutableArray<Device> GetDevices(Predicate<CPUDevice> predicate)
        {
            var registry = new DeviceRegistry();
            GetDevices(predicate, registry);
            return registry.ToImmutable();
        }

        /// <summary>
        /// Registers CPU devices.
        /// </summary>
        /// <param name="predicate">
        /// The predicate to include a given device.
        /// </param>
        /// <param name="registry">The registry to add all devices to.</param>
        internal static void GetDevices(
            Predicate<CPUDevice> predicate,
            DeviceRegistry registry)
        {
            if (registry is null)
                throw new ArgumentNullException(nameof(registry));
            if (predicate is null)
                throw new ArgumentNullException(nameof(predicate));

            foreach (var desc in All)
                registry.Register(desc, predicate);
        }

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new CPU accelerator description instance.
        /// </summary>
        /// <param name="numThreadsPerWarp">
        /// The number of threads per warp within a group.
        /// </param>
        /// <param name="numWarpsPerMultiprocessor">
        /// The number of warps per multiprocessor.
        /// </param>
        /// <param name="numMultiprocessors">
        /// The number of multiprocessors (number of parallel groups) to simulate.
        /// </param>
        /// <param name="skipChecks">True, to skip internal bounds checks.</param>
        private CPUDevice(
            int numThreadsPerWarp,
            int numWarpsPerMultiprocessor,
            int numMultiprocessors,
            bool skipChecks)
        {
            if (!skipChecks && (numThreadsPerWarp < 2 ||
                !Utilities.IsPowerOf2(numWarpsPerMultiprocessor)))
            {
                throw new ArgumentOutOfRangeException(nameof(numThreadsPerWarp));
            }
            if (!skipChecks && numWarpsPerMultiprocessor < 1)
                throw new ArgumentOutOfRangeException(nameof(numWarpsPerMultiprocessor));
            if (!skipChecks && numMultiprocessors < 1)
                throw new ArgumentOutOfRangeException(nameof(numMultiprocessors));

            // Check for existing limitations with respect to barrier participants
            if (numThreadsPerWarp * numWarpsPerMultiprocessor > short.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(numWarpsPerMultiprocessor));
            if (NumMultiprocessors > short.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(numMultiprocessors));

            Name = nameof(CPUAccelerator);
            WarpSize = numThreadsPerWarp;
            MaxNumThreadsPerGroup = numThreadsPerWarp * numWarpsPerMultiprocessor;
            MaxNumThreadsPerMultiprocessor = MaxNumThreadsPerGroup;
            NumMultiprocessors = numMultiprocessors;
            MaxGroupSize = new Index3D(
                MaxNumThreadsPerGroup,
                MaxNumThreadsPerGroup,
                MaxNumThreadsPerGroup);

            MemorySize = long.MaxValue;
            // Marshal.AllocHGlobal takes an IntPtr: 2^31 - 1 bytes in a 32-bit process (browser Wasm)
            MaxBufferLengthInBytes = IntPtr.Size == 4 ? int.MaxValue : long.MaxValue;
            MaxGridSize = new Index3D(int.MaxValue, ushort.MaxValue, ushort.MaxValue);
            MaxSharedMemoryPerGroup = int.MaxValue;
            MaxConstantMemory = int.MaxValue;
            NumThreads = MaxNumThreads;
            Capabilities = new CPUCapabilityContext();
        }

        /// <summary>
        /// Constructs a new CPU accelerator description instance.
        /// </summary>
        /// <param name="numThreadsPerWarp">
        /// The number of threads per warp within a group.
        /// </param>
        /// <param name="numWarpsPerMultiprocessor">
        /// The number of warps per multiprocessor.
        /// </param>
        /// <param name="numMultiprocessors">
        /// The number of multiprocessors (number of parallel groups) to simulate.
        /// </param>
        public CPUDevice(
            int numThreadsPerWarp,
            int numWarpsPerMultiprocessor,
            int numMultiprocessors)
            : this(
                  numThreadsPerWarp,
                  numWarpsPerMultiprocessor,
                  numMultiprocessors,
                  skipChecks: false)
        { }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the number of threads.
        /// </summary>
        public int NumThreads { get; }

        #endregion

        #region Methods

        /// <inheritdoc/>
        public override Accelerator CreateAccelerator(Context context) =>
            CreateCPUAccelerator(context);

        /// <summary>
        /// Creates a new CPU accelerator using <see cref="CPUAcceleratorMode.Auto"/>
        /// and default thread priority.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <returns>The created CPU accelerator.</returns>
        public CPUAccelerator CreateCPUAccelerator(Context context) =>
            CreateCPUAccelerator(context, CPUAcceleratorMode.Auto);

        /// <summary>
        /// Creates a new CPU accelerator with default thread priority.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="mode">The CPU accelerator mode.</param>
        /// <returns>The created CPU accelerator.</returns>
        public CPUAccelerator CreateCPUAccelerator(
            Context context,
            CPUAcceleratorMode mode) =>
            CreateCPUAccelerator(context, mode, ThreadPriority.Normal);

        /// <summary>
        /// Creates a new CPU accelerator.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="mode">The CPU accelerator mode.</param>
        /// <param name="threadPriority">
        /// The thread priority of the execution threads.
        /// </param>
        /// <returns>The created CPU accelerator.</returns>
        public CPUAccelerator CreateCPUAccelerator(
            Context context,
            CPUAcceleratorMode mode,
            ThreadPriority threadPriority) =>
            new CPUAccelerator(context, this, mode, threadPriority);

        #endregion

        #region Object

        /// <inheritdoc/>
        public override bool Equals(object? obj) =>
            obj is CPUDevice device &&
            device.WarpSize == WarpSize &&
            device.MaxNumThreadsPerGroup == MaxNumThreadsPerGroup &&
            device.NumMultiprocessors == NumMultiprocessors &&
            base.Equals(obj);

        /// <inheritdoc/>
        public override int GetHashCode() =>
            base.GetHashCode() ^ WarpSize ^ MaxNumThreadsPerGroup ^ NumMultiprocessors;

        #endregion
    }
}
