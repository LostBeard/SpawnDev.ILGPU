// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU
//                    Copyright (c) 2024-2026 SpawnDev / LostBeard
//
// File: WebGPUGroupExtensions.cs
//
// WebGPU-specific group-level scan and reduce implementations.
// Uses SharedMemory + Group.Barrier() approach (no warp shuffle needed).
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using System;
using System.Runtime.CompilerServices;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU.Algorithms
{
    /// <summary>
    /// Custom WebGPU-specific group-level implementations.
    /// Uses shared memory and barriers — all supported by the WebGPU backend.
    /// The first thread of each block of threads combines the values of its block, all blocks at the same time, and then the first
    /// thread of the group the values of the blocks: about 32 steps in a group of 256 threads, not 255. No subgroup operations: WGSL
    /// leaves open which threads of a group are in one subgroup, and a scan needs their order.
    /// </summary>
    static class WebGPUGroupExtensions
    {
        /// <summary>The threads of a block. The square root of the size of the group needs the fewest steps: groups have 256 threads, or 1,024.</summary>
        private static int BlockSize
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Group.Dimension.Size > 512 ? 32 : 16;
        }

        #region Reduce

        /// <summary cref="GroupExtensions.Reduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T Reduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T> =>
            AllReduce<T, TReduction>(value);

        /// <summary cref="GroupExtensions.AllReduce{T, TReduction}(T)"/>
        public static T AllReduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            // The result has a place of its own: in a loop some threads still read it while others
            // already write their values of the next round.
            TReduction reduction = default;
            int index = Group.LinearIndex, numThreads = Group.Dimension.Size;
            var sharedMemory = SharedMemory.Allocate<T>(SharedMemoryResolver.OnePerThread);
            var reduced = SharedMemory.Allocate<T>(1);
            sharedMemory[index] = value;
            Group.Barrier();

            if (index % BlockSize == 0)
            {
                int end = IntrinsicMath.Min(index + BlockSize, numThreads);
                for (int i = index + 1; i < end; ++i)
                    value = reduction.Apply(value, sharedMemory[i]);
                sharedMemory[index] = value;
            }
            Group.Barrier();

            if (index == 0)
            {
                for (int i = BlockSize; i < numThreads; i += BlockSize)
                    value = reduction.Apply(value, sharedMemory[i]);
                reduced[0] = value;
            }
            Group.Barrier();

            return reduced[0];
        }

        #endregion

        #region Scan

        /// <summary cref="GroupExtensions.ExclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T> =>
            ExclusiveScanWithBoundaries<T, TScanOperation>(value, out var _);

        /// <summary cref="GroupExtensions.InclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T> =>
            InclusiveScanWithBoundaries<T, TScanOperation>(value, out var _);

        /// <summary cref="GroupExtensions.ExclusiveScanWithBoundaries{T, TScanOperation}(
        /// T, out ScanBoundaries{T})"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScanWithBoundaries<T, TScanOperation>(
            T value,
            out ScanBoundaries<T> boundaries)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = InclusiveScanImplementation<T, TScanOperation>(value);
            // The EXCLUSIVE scan's boundaries, as the CPU (ILGroupExtensions) and OpenCL/PTX define them: the right
            // boundary is the last lane's exclusive value - the sum of every lane BUT the last - because
            // ExclusiveScanNextIteration adds the last lane's value itself. The inclusive total here counted the last
            // element twice at every chunk of a multi-chunk scan: CreateScan(Exclusive) went wrong from the first
            // 1,024-element chunk whose last element was non-zero (SpawnScene densify, 2026-10-05).
            boundaries = new ScanBoundaries<T>(
                sharedMemory[0],
                GetScanned<T, TScanOperation>(sharedMemory, Group.Dimension.Size - 2));
            T result = GetScanned<T, TScanOperation>(sharedMemory, Group.LinearIndex - 1);
            // Barrier ensures all threads have finished reading shared memory
            // before a subsequent scan call overwrites it.
            Group.Barrier();
            return result;
        }

        /// <summary cref="GroupExtensions.InclusiveScanWithBoundaries{T, TScanOperation}(
        /// T, out ScanBoundaries{T})"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScanWithBoundaries<T, TScanOperation>(
            T value,
            out ScanBoundaries<T> boundaries)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = InclusiveScanImplementation<T, TScanOperation>(
                value);
            boundaries = new ScanBoundaries<T>(
                sharedMemory[0],
                GetScanned<T, TScanOperation>(sharedMemory, Group.Dimension.Size - 1));
            T result = GetScanned<T, TScanOperation>(sharedMemory, Group.LinearIndex);
            // Barrier ensures all threads have finished reading shared memory
            // before a subsequent scan call overwrites it.
            Group.Barrier();
            return result;
        }

        /// <summary>
        /// Group-wide exclusive scan and the combined values of all threads.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScanWithTotal<T, TScanOperation>(
            T value,
            out T total)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = InclusiveScanImplementation<T, TScanOperation>(value);
            total = GetScanned<T, TScanOperation>(sharedMemory, Group.Dimension.Size - 1);
            T result = GetScanned<T, TScanOperation>(sharedMemory, Group.LinearIndex - 1);
            // All threads have read before a following scan writes
            Group.Barrier();
            return result;
        }

        /// <summary>
        /// Performs a group-wide inclusive scan using shared memory: each place gets the scan within its block, the last place of a
        /// block the scan of all threads up to there. <see cref="GetScanned{T, TScanOperation}(ArrayView{T}, int)"/> combines them.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ArrayView<T> InclusiveScanImplementation<T, TScanOperation>(
            T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation scanOperation = default;
            int index = Group.LinearIndex, numThreads = Group.Dimension.Size;
            var sharedMemory = SharedMemory.Allocate<T>(SharedMemoryResolver.OnePerThread);
            sharedMemory[index] = value;
            Group.Barrier();

            if (index % BlockSize == 0)
            {
                int end = IntrinsicMath.Min(index + BlockSize, numThreads);
                for (int i = index + 1; i < end; ++i)
                {
                    value = scanOperation.Apply(value, sharedMemory[i]);
                    sharedMemory[i] = value;
                }
            }
            Group.Barrier();

            // The first thread still has the scan of the first block
            if (index == 0)
            {
                for (int i = 2 * BlockSize - 1; i < numThreads; i += BlockSize)
                {
                    value = scanOperation.Apply(value, sharedMemory[i]);
                    sharedMemory[i] = value;
                }
            }
            Group.Barrier();

            return sharedMemory;
        }

        /// <summary>
        /// Returns the inclusive scan of all threads up to the given one, and the identity for an index below zero.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T GetScanned<T, TScanOperation>(ArrayView<T> sharedMemory, int index)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation scanOperation = default;
            if (index < 0)
                return scanOperation.Identity;
            T result = sharedMemory[index];
            int place = index % BlockSize;
            if (index >= BlockSize & place != BlockSize - 1)
                result = scanOperation.Apply(sharedMemory[index - place - 1], result);
            return result;
        }

        /// <summary>
        /// Prepares for the next iteration of a group-wide exclusive scan.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScanNextIteration<T, TScanOperation>(
            T leftBoundary,
            T rightBoundary,
            T currentValue)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var scanOperation = default(TScanOperation);
            var nextBoundary = scanOperation.Apply(leftBoundary, rightBoundary);
            return scanOperation.Apply(
                nextBoundary,
                Group.Broadcast(currentValue, Group.Dimension.Size - 1));
        }

        /// <summary>
        /// Prepares for the next iteration of a group-wide inclusive scan.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScanNextIteration<T, TScanOperation>(
            T leftBoundary,
            T rightBoundary,
            T currentValue)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var scanOperation = default(TScanOperation);
            return scanOperation.Apply(leftBoundary, rightBoundary);
        }

        #endregion
    }
}
