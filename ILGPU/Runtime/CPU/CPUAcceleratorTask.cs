// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPUAcceleratorTask.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Diagnostics.CodeAnalysis;

namespace ILGPU.Runtime.CPU
{
    /// <summary>
    /// Execution delegate for CPU kernels inside the runtime system.
    /// </summary>
    /// <param name="task">The referenced task.</param>
    /// <param name="globalIndex">The global thread index.</param>
    public delegate void CPUKernelExecutionHandler(
        CPUAcceleratorTask task,
        int globalIndex);

    /// <summary>
    /// Represents a single CPU-accelerator task.
    /// </summary>
    public class CPUAcceleratorTask
    {
        #region Static

        internal const int LinearIndex = 1;

        /// <summary>
        /// Contains the required parameter types of the default task constructor.
        /// </summary>
        internal static readonly Type[] ConstructorParameterTypes =
        {
            typeof(CPUKernelExecutionHandler),
            typeof(KernelConfig),
            typeof(RuntimeKernelConfig)
        };

        /// <summary>
        /// Contains the required parameter types of the task-execution method.
        /// </summary>
        internal static readonly Type[] ExecuteParameterTypes =
        {
            typeof(CPUAcceleratorTask), // task
            typeof(int)                 // linear index
        };

        /// <summary>
        /// Gets a task-specific constructor.
        /// </summary>
        /// <param name="taskType">The task type.</param>
        /// <returns>The constructor to create a new task instance.</returns>
        public static ConstructorInfo GetTaskConstructor(
            [DynamicallyAccessedMembers(TrimmingAnnotations.Constructors)]
            Type taskType) =>
            taskType.GetConstructor(
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance,
                null,
                ConstructorParameterTypes,
                null)
            .AsNotNull();

        /// <summary>
        /// Returns the getter for the <see cref="TotalUserDim"/> of a specific task
        /// type.
        /// </summary>
        /// <param name="taskType">The task type.</param>
        /// <returns>The getter method.</returns>
        public static MethodInfo GetTotalUserDimGetter(
            [DynamicallyAccessedMembers(TrimmingAnnotations.Properties)]
            Type taskType) =>
            taskType.GetProperty(
                nameof(TotalUserDim),
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
            .AsNotNull()
            .GetGetMethod(true)
            .AsNotNull();

        /// <summary>
        /// Returns the getter for the <see cref="TotalUserDimXY"/> of a specific task
        /// type.
        /// </summary>
        /// <param name="taskType">The task type.</param>
        /// <returns>The getter method.</returns>
        public static MethodInfo GetTotalUserDimXYGetter(
            [DynamicallyAccessedMembers(TrimmingAnnotations.Properties)]
            Type taskType) =>
            taskType.GetProperty(
                nameof(TotalUserDimXY),
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
            .AsNotNull()
            .GetGetMethod(true)
            .AsNotNull();

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new accelerator task.
        /// </summary>
        /// <param name="kernelExecutionDelegate">The execution method.</param>
        /// <param name="userConfig">The user-defined grid configuration.</param>
        /// <param name="config">The global task configuration.</param>
        public CPUAcceleratorTask(
            CPUKernelExecutionHandler kernelExecutionDelegate,
            KernelConfig userConfig,
            RuntimeKernelConfig config)
        {
            Debug.Assert(
                kernelExecutionDelegate != null,
                "Invalid execution delegate");
            if (!IsLaunch(userConfig.GridDim, userConfig.GroupDim))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(userConfig),
                    RuntimeErrorMessages.InvalidGridDimension);
            }

            if (!IsLaunch(config.GridDim, config.GroupDim))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(config),
                    RuntimeErrorMessages.InvalidGridDimension);
            }

            KernelExecutionDelegate = kernelExecutionDelegate;
            TotalUserDim = userConfig.GridDim * userConfig.GroupDim;
            GridDim = config.GridDim;
            GroupDim = config.GroupDim;
            DynamicSharedMemoryConfig = config.SharedMemoryConfig.DynamicConfig;
        }

        // no groups at all are fine (such a launch does nothing), groups without a thread are not
        private static bool IsLaunch(Index3D grid, Index3D group) =>
            grid.X >= 0 && grid.Y >= 0 && grid.Z >= 0 &&
            group.X > 0 && group.Y > 0 && group.Z > 0;

        #endregion

        #region Properties

        /// <summary>
        /// Returns the total dimension that was specified by the user.
        /// </summary>
        public Index3D TotalUserDim { get; }

        /// <summary>
        /// Extracts the upper XY part from the <see cref="TotalUserDim"/>.
        /// </summary>
        internal Index2D TotalUserDimXY => TotalUserDim.XY;

        /// <summary>
        /// The kernel's linear index (X fastest in <see cref="TotalUserDim"/>, the form the IL backend's startup code
        /// rebuilds an Index1D/2D/3D from) of the thread at <paramref name="gridIndex"/> / <paramref name="groupIndex"/>:
        /// its <c>Grid.Idx * Group.Dim + Group.Idx</c>, or -1 when that lies outside the extent (a padding thread of a
        /// partly filled group). The launch loops used <c>gridLinear * groupSize + threadIdx</c> instead: the same index
        /// in 1D, but an implicitly grouped 2D/3D launch pads X to whole groups (<c>ceil(X / G)</c> groups), so every row
        /// after the first was shifted and <c>Grid.GlobalIndex</c> disagreed with the kernel's index ((19, 0) at
        /// (0, 1) for a 19-wide launch; GroupModel_ImplicitLaunch_GridGlobalIndexIsTheKernelIndex, 2026-12-01).
        /// </summary>
        /// <param name="gridIndex">The group's index in the grid.</param>
        /// <param name="groupIndex">The thread's index in its group.</param>
        /// <returns>The linear index, or -1 for a thread outside the extent.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int UserLinearIndex(Index3D gridIndex, Index3D groupIndex)
        {
            int x = gridIndex.X * GroupDim.X + groupIndex.X;
            int y = gridIndex.Y * GroupDim.Y + groupIndex.Y;
            int z = gridIndex.Z * GroupDim.Z + groupIndex.Z;
            var user = TotalUserDim;
            if (x >= user.X || y >= user.Y || z >= user.Z)
                return -1;
            return (z * user.Y + y) * user.X + x;
        }

        /// <summary>
        /// Returns the current grid dimension.
        /// </summary>
        public Index3D GridDim { get; }

        /// <summary>
        /// Returns the current group dimension.
        /// </summary>
        public Index3D GroupDim { get; }

        /// <summary>
        /// Returns the shared memory config to use.
        /// </summary>
        public SharedMemoryConfig DynamicSharedMemoryConfig { get; }

        /// <summary>
        /// Returns the associated kernel-execution delegate.
        /// </summary>
        public CPUKernelExecutionHandler KernelExecutionDelegate { get; }

        #endregion
    }
}
