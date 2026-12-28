// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityGroupExecutionContext.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace ILGPU.Runtime.Velocity
{
    /// <summary>
    /// Represents an execution context for a single thread group (or, for a group
    /// of more than a warp that has barriers, for one warp of its team).
    /// </summary>
    sealed class VelocityGroupExecutionContext : DisposeBase
    {
        private readonly VelocityAccelerator accelerator;
        private readonly int warpSize;

        // Own memory (a group that is at most one warp or has no barriers), created
        // when first needed
        private VelocityMemoryBufferPool? sharedMemoryPool;
        private VelocityMemoryBufferPool? localMemoryPool;

        // The team this warp belongs to (null: the context executes whole groups)
        private VelocityGroupTeam? team;
        private int warpIndex;

        // The shared memory offset in the team's shared memory: every warp allocates
        // in the same order and therefore ends up at the same addresses
        private int teamSharedOffset;

        // The bytes of the shared memory pool that hold the dynamic shared memory of the
        // launch: the allocations of a group start behind them
        private int sharedMemoryBase;

        /// <summary>
        /// Constructs a new execution context.
        /// </summary>
        /// <param name="accelerator">The parent velocity accelerator.</param>
        public VelocityGroupExecutionContext(VelocityAccelerator accelerator)
        {
            this.accelerator = accelerator;
            warpSize = accelerator.WarpSize;
        }

        /// <summary>
        /// The dimensions of a group (the threads of a group are numbered X first, then
        /// Y, then Z).
        /// </summary>
        public int GroupDimX, GroupDimY, GroupDimZ;

        /// <summary>
        /// The dimensions of the grid (groups are numbered like threads).
        /// </summary>
        public int GridDimX, GridDimY, GridDimZ;

        /// <summary>
        /// The extent of an implicitly grouped kernel, the dimensions of its index.
        /// </summary>
        public int ExtentX, ExtentY, ExtentZ;

        /// <summary>
        /// 1 if the group and the grid are one dimensional: every index is then the
        /// linear one, and kernels skip the decomposition into dimensions.
        /// </summary>
        public int IsLinear;

        /// <summary>
        /// Sets the dimensions of the launch this context runs.
        /// </summary>
        public void SetLaunchDimensions(
            in Index3D gridDim,
            in Index3D groupDim,
            in Index3D extent)
        {
            GridDimX = gridDim.X;
            GridDimY = gridDim.Y;
            GridDimZ = gridDim.Z;
            GroupDimX = groupDim.X;
            GroupDimY = groupDim.Y;
            GroupDimZ = groupDim.Z;
            ExtentX = extent.X;
            ExtentY = extent.Y;
            ExtentZ = extent.Z;
            IsLinear =
                gridDim.Y == 1 && gridDim.Z == 1 &&
                groupDim.Y == 1 && groupDim.Z == 1 ? 1 : 0;
        }

        /// <summary>
        /// Returns a view to dynamic shared memory (if any).
        /// </summary>
        public ArrayView<byte> DynamicSharedMemory { get; private set; }

        /// <summary>
        /// Makes this context one warp of a team (null: a context of its own).
        /// </summary>
        public void AttachTeam(VelocityGroupTeam? newTeam, int newWarpIndex)
        {
            team = newTeam;
            warpIndex = newWarpIndex;
        }

        /// <summary>
        /// Sets up the current thread grid information for the current thread group.
        /// </summary>
        public void SetupThreadGrid(int dynamicSharedMemoryLength)
        {
            // Reset everything
            sharedMemoryPool?.Reset();
            localMemoryPool?.Reset();
            teamSharedOffset = 0;

            // Allocate dynamic shared memory
            DynamicSharedMemory = default;
            if (dynamicSharedMemoryLength > 0)
            {
                DynamicSharedMemory =
                    GetSharedMemoryFromPool<byte>(dynamicSharedMemoryLength);
            }
            sharedMemoryBase = sharedMemoryPool?.Offset ?? 0;
        }

        /// <summary>
        /// Where the stack ends before the kernel starts, or 0: <see cref="FrameBytes"/> is not wanted.
        /// </summary>
        public nint StackBeforeKernel;

        /// <summary>
        /// The stack between <see cref="StackBeforeKernel"/> and the methods the kernel calls: its frame, and a little more.
        /// </summary>
        public int FrameBytes;

        /// <summary>
        /// An address in the frame of a method that the calling method calls.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static unsafe nint GetStackAddress()
        {
            byte here;
            return (nint)(&here);
        }

        /// <summary>
        /// Called by the kernel once, before its first iteration. (Not inlined: its own frame has to lie behind the kernel's.)
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public void NoteFrame()
        {
            if (StackBeforeKernel == 0)
                return;
            FrameBytes = (int)Math.Clamp(StackBeforeKernel - GetStackAddress(), 1, int.MaxValue);
            StackBeforeKernel = 0;
        }

        /// <summary>
        /// Called by the kernel at the start of every iteration (one warp of a group):
        /// the local memory of the previous iteration is dead, and a new group starts
        /// with the shared memory of the previous group freed. Without this, a kernel
        /// with shared or local arrays that runs thousands of groups per chunk allocated
        /// new memory for every one of them and ran out of the pool.
        /// </summary>
        /// <param name="leftInGroup">The threads of the group from the first lane on.</param>
        /// <param name="groupDim">The number of threads of a group.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void BeginIteration(int leftInGroup, int groupDim)
        {
            localMemoryPool?.Reset();
            if (leftInGroup == groupDim && team == null)
                sharedMemoryPool?.ResetTo(sharedMemoryBase);
        }

        /// <summary>
        /// Gets a chunk of shared memory of a certain type.
        /// </summary>
        /// <param name="length">The number of elements.</param>
        /// <typeparam name="T">The element type to allocate.</typeparam>
        /// <returns>A view pointing to the right chunk of shared memory.</returns>
        public ArrayView<T> GetSharedMemoryFromPool<T>(int length)
            where T : unmanaged
        {
            if (team != null)
                return team.SharedPool.AllocateAt<T>(ref teamSharedOffset, length);
            sharedMemoryPool ??= new VelocityMemoryBufferPool(
                accelerator,
                accelerator.MaxSharedMemoryPerGroup);
            return sharedMemoryPool.Allocate<T>(length);
        }

        /// <summary>
        /// Gets a chunk of local memory of a certain type.
        /// </summary>
        /// <param name="lengthInBytesPerThread">
        /// The number of bytes to allocate per thread.
        /// </param>
        /// <returns>A view pointing to the right chunk of local memory.</returns>
        public ArrayView<byte> GetLocalMemoryFromPool(int lengthInBytesPerThread)
        {
            localMemoryPool ??= new VelocityMemoryBufferPool(
                accelerator,
                accelerator.MaxSharedMemoryPerGroup);
            return localMemoryPool.Allocate<byte>(lengthInBytesPerThread * warpSize);
        }

        /// <summary>
        /// A group barrier: the warps of the group meet (a memory fence for a group
        /// of one warp).
        /// </summary>
        public void Barrier()
        {
            if (team == null)
                Interlocked.MemoryBarrier();
            else
                team.KernelBarrier.SignalAndWait();
        }

        /// <summary>
        /// Sums a value that every warp of the group contributes (the value itself
        /// for a group of one warp).
        /// </summary>
        public int GroupSum(int value) =>
            team == null ? value : team.GroupSum(warpIndex, value);

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                sharedMemoryPool?.Dispose();
                localMemoryPool?.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
