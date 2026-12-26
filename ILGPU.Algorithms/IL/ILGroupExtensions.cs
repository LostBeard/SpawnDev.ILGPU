// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: ILGroupExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms.IL
{
    /// <summary>
    /// Custom IL-specific implementations.
    /// </summary>
    static class ILGroupExtensions
    {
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
            TReduction reduction = default;

            // Allocate one slot per warp so each warp's first lane can write its
            // reduced value without contention — no AtomicApply needed.
            // MaxNumWarps = 2048 max threads (see the scan below) / 2, the smallest warp
            // (Velocity's Scalar2).
            const int MaxNumWarps = 1024;
            var warpResults = SharedMemory.Allocate<T>(MaxNumWarps);
            int warpIdx = Warp.WarpIdx;
            int numWarps = IntrinsicMath.DivRoundUp(
                Group.Dimension.Size,
                Warp.WarpSize);

            // Same reused-shared-region write-after-read hazard as
            // InclusiveScanImplementation: warpResults is reused across multi-tile
            // reductions (ComputeTileRightBoundary). All threads read warpResults[0] as the
            // return value (line below: `return warpResults[0];`) with NO barrier before the
            // next call re-zeros slot 0. Barrier on entry so a lapping thread cannot overwrite
            // slot 0 while a lagging peer still reads the previous tile's result.
            // (MIMD-exposed on Wasm, SIMT-masked on CUDA/OpenCL/CPU.)
            Group.Barrier();

            if (Group.IsFirstThread)
            {
                for (int i = 0; i < numWarps; i++)
                    warpResults[i] = reduction.Identity;
            }
            Group.Barrier();

            // Each warp reduces its values; only the first lane writes its result.
            var warpReduced = ILWarpExtensions.Reduce<T, TReduction>(value);
            if (Warp.IsFirstLane)
                warpResults[warpIdx] = warpReduced;
            Group.Barrier();

            // First thread serially combines all warp results and broadcasts via slot 0.
            if (Group.IsFirstThread)
            {
                var result = warpResults[0];
                for (int i = 1; i < numWarps; i++)
                    result = reduction.Apply(result, warpResults[i]);
                warpResults[0] = result;
            }
            Group.Barrier();
            return warpResults[0];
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
            T identity = default(TScanOperation).Identity;
            // Nothing is before the only thread of a group of one
            boundaries = new ScanBoundaries<T>(
                sharedMemory[0],
                Group.Dimension.Size > 1
                ? sharedMemory[Group.Dimension.Size - 2]
                : identity);
            return Group.IsFirstThread
                ? identity
                : sharedMemory[Group.LinearIndex - 1];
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
                sharedMemory[Group.Dimension.Size - 1]);
            return sharedMemory[Group.LinearIndex];
        }

        /// <summary cref="GroupExtensions.ExclusiveScanWithTotal{T, TScanOperation}(
        /// T, out T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScanWithTotal<T, TScanOperation>(
            T value,
            out T total)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sharedMemory = InclusiveScanImplementation<T, TScanOperation>(
                value);
            total = sharedMemory[Group.Dimension.Size - 1];
            return Group.IsFirstThread
                ? default(TScanOperation).Identity
                : sharedMemory[Group.LinearIndex - 1];
        }

        /// <summary>
        /// Performs a group-wide inclusive scan.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TScanOperation">The type of the warp scan logic.</typeparam>
        /// <param name="value">The value to scan.</param>
        /// <returns>The resulting value for the current lane.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ArrayView<T> InclusiveScanImplementation<T, TScanOperation>(
            T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            const int MaxNumThreads = 2048;

            // Load values into shared memory
            var sharedMemory = SharedMemory.Allocate<T>(MaxNumThreads);
            Debug.Assert(
                Group.Dimension.Size <= MaxNumThreads,
                "Invalid group/warp size");

            // Multi-tile reuse hazard (write-after-read on shared memory). This region is
            // reused on every tile of a multi-iteration scan (ComputeTileScan). The previous
            // tile's results are read by all threads (sharedMemory[0], [Size-1/Size-2],
            // [LinearIndex], [LinearIndex-1]) in *WithBoundaries AFTER the final barrier
            // below, with NO barrier before the next tile re-enters here and overwrites the
            // same slots. A thread that laps ahead clobbers a boundary slot a lagging peer is
            // still reading -> wrong tile carry -> wholesale misplaced-but-valid output.
            // Lockstep SIMT backends (CUDA/OpenCL/CPU) mask this; the Wasm multi-worker (MIMD,
            // preemptible) backend exposes it as the residual large-sort corruption. This
            // entry barrier makes the reuse safe by construction: no thread overwrites the
            // region until every thread has finished reading the previous tile's results.
            // (ExclusiveScanNextIteration happened to mask this via Group.Broadcast's barrier;
            // InclusiveScanNextIteration does not, which is why ScanKind.Inclusive radix sorts
            // corrupted. Fixing it at the shared region's owner covers all scan variants.)
            Group.Barrier();

            sharedMemory[Group.LinearIndex] = value;
            Group.Barrier();

            // First thread performs all operations
            if (Group.IsFirstThread)
            {
                TScanOperation scanOperation = default;
                for (int i = 1; i < Group.Dimension.Size; ++i)
                {
                    sharedMemory[i] = scanOperation.Apply(
                        sharedMemory[i - 1],
                        sharedMemory[i]);
                }
            }
            Group.Barrier();

            return sharedMemory;
        }

        /// <summary>
        /// Prepares for the next iteration of a group-wide exclusive scan within the
        /// same kernel.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TScanOperation">The type of the warp scan logic.</typeparam>
        /// <param name="leftBoundary">The left boundary value.</param>
        /// <param name="rightBoundary">The right boundary value.</param>
        /// <param name="currentValue">The current value.</param>
        /// <returns>The starting value for the next iteration.</returns>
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
        /// Prepares for the next iteration of a group-wide inclusive scan within the
        /// same kernel.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TScanOperation">The type of the warp scan logic.</typeparam>
        /// <param name="leftBoundary">The left boundary value.</param>
        /// <param name="rightBoundary">The right boundary value.</param>
        /// <param name="currentValue">The current value.</param>
        /// <returns>The starting value for the next iteration.</returns>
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
