// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU
//                    Copyright (c) 2024-2026 SpawnDev / LostBeard
//
// File: WebGPUWarpExtensions.cs
//
// WebGPU-specific warp-level scan and reduce implementations: shuffles on
// devices with subgroups, shared memory on devices without them.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Algorithms.ScanReduceOperations;
using System.Runtime.CompilerServices;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU.Algorithms
{
    /// <summary>
    /// The warp functions for devices with subgroups: shuffles between the threads of the warp, without shared memory or barriers. So a
    /// warp may use them alone (<c>if (Warp.WarpIdx == 0)</c>), as on CUDA, and any number of times.
    /// </summary>
    static class WebGPUSubgroupWarpExtensions
    {
        /// <summary>The threads of this warp: the last warp of a group is not full if the size of the group is no multiple of the size of a warp.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int GetNumLanes() =>
            System.Math.Min(Warp.WarpSize, Group.Dimension.Size - Warp.WarpIdx * Warp.WarpSize);

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.Reduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T Reduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            TReduction reduction = default;
            int lane = Warp.LaneIdx, numLanes = GetNumLanes();
            for (int offset = Warp.WarpSize / 2; offset > 0; offset >>= 1)
            {
                var other = Warp.ShuffleDown(value, offset);
                if (lane + offset < numLanes)
                    value = reduction.Apply(value, other);
            }
            return value;
        }

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.AllReduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T AllReduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T> =>
            Warp.Shuffle(Reduce<T, TReduction>(value), 0);

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.ExclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var before = Warp.ShuffleUp(InclusiveScan<T, TScanOperation>(value), 1);
            return Warp.IsFirstLane ? default(TScanOperation).Identity : before;
        }

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.InclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation operation = default;
            int lane = Warp.LaneIdx;
            for (int offset = 1; offset < Warp.WarpSize; offset <<= 1)
            {
                var other = Warp.ShuffleUp(value, offset);
                if (lane >= offset)
                    value = operation.Apply(other, value);
            }
            return value;
        }
    }

    /// <summary>
    /// The warp functions for devices without subgroups, through shared memory. WGSL's barriers are for the whole group, so all warps
    /// of the group have to take part.
    /// </summary>
    static class WebGPUWarpExtensions
    {
        /// <summary>
        /// The end of the warp that begins with the given thread. The last warp of a group is not full if the size of the group is no
        /// multiple of the size of a warp.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int GetWarpEnd(int warpOffset) =>
            System.Math.Min(warpOffset + Warp.WarpSize, Group.Dimension.Size);

        #region Reduce

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.Reduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T Reduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T> =>
            AllReduce<T, TReduction>(value);

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.AllReduce{T, TReduction}(T)"/>
        public static T AllReduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            // Warp-level reduce using shared memory.
            // Each thread in the warp writes to shared memory, then lane 0 reduces.
            var sharedMemory = SharedMemory.Allocate<T>(SharedMemoryResolver.OnePerThread);
            int warpOffset = Warp.WarpIdx * Warp.WarpSize;
            sharedMemory[warpOffset + Warp.LaneIdx] = value;
            Group.Barrier();

            if (Warp.IsFirstLane)
            {
                TReduction reduction = default;
                T result = sharedMemory[warpOffset];
                int warpEnd = GetWarpEnd(warpOffset);
                for (int i = warpOffset + 1; i < warpEnd; ++i)
                    result = reduction.Apply(result, sharedMemory[i]);
                // Every lane reads its own place: in a loop the first lane could already
                // have written its value of the next round to the place of the warp.
                for (int i = warpOffset; i < warpEnd; ++i)
                    sharedMemory[i] = result;
            }
            Group.Barrier();

            return sharedMemory[warpOffset + Warp.LaneIdx];
        }

        #endregion

        #region Scan

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.ExclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = SharedMemory.Allocate<T>(SharedMemoryResolver.OnePerThread);
            int warpOffset = Warp.WarpIdx * Warp.WarpSize;
            sharedMemory[warpOffset + Warp.LaneIdx] = value;
            Group.Barrier();

            // First lane performs the scan of the warp. Every lane reads its own place: in a loop
            // the lane before could already have written its value of the next round to its place.
            if (Warp.IsFirstLane)
            {
                TScanOperation scanOp = default;
                int warpEnd = GetWarpEnd(warpOffset);
                T sum = sharedMemory[warpOffset];
                sharedMemory[warpOffset] = scanOp.Identity;
                for (int i = warpOffset + 1; i < warpEnd; ++i)
                {
                    T next = scanOp.Apply(sum, sharedMemory[i]);
                    sharedMemory[i] = sum;
                    sum = next;
                }
            }
            Group.Barrier();

            return sharedMemory[warpOffset + Warp.LaneIdx];
        }

        /// <summary cref="global::ILGPU.Algorithms.WarpExtensions.InclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = SharedMemory.Allocate<T>(SharedMemoryResolver.OnePerThread);
            int warpOffset = Warp.WarpIdx * Warp.WarpSize;
            sharedMemory[warpOffset + Warp.LaneIdx] = value;
            Group.Barrier();

            // First lane performs sequential inclusive scan within the warp
            if (Warp.IsFirstLane)
            {
                TScanOperation scanOp = default;
                int warpEnd = GetWarpEnd(warpOffset);
                for (int i = warpOffset + 1; i < warpEnd; ++i)
                {
                    sharedMemory[i] = scanOp.Apply(
                        sharedMemory[i - 1],
                        sharedMemory[i]);
                }
            }
            Group.Barrier();

            return sharedMemory[warpOffset + Warp.LaneIdx];
        }

        #endregion
    }
}
