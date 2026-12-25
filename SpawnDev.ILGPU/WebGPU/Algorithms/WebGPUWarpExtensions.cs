// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU
//                    Copyright (c) 2024-2026 SpawnDev / LostBeard
//
// File: WebGPUWarpExtensions.cs
//
// WebGPU-specific warp-level scan and reduce implementations.
// Uses SharedMemory fallbacks since WGSL subgroup scan/reduce may not be
// available on all platforms.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Algorithms.ScanReduceOperations;
using System.Runtime.CompilerServices;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU.Algorithms
{
    /// <summary>
    /// Custom WebGPU-specific warp-level implementations.
    /// Implemented using shared memory fallbacks — no warp shuffle required.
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
