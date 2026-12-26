// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLSharedMemoryGroupExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Backends.OpenCL;
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms.CL
{
    /// <summary>
    /// Reductions and scans of a group for OpenCL devices without the work-group collective
    /// functions, such as those of Mesa's driver (Rusticl).
    /// </summary>
    /// <remarks>
    /// The threads of a group form blocks. A thread adds up what is before it in its block,
    /// then the sums of the blocks before its own: at most <see cref="BlockSize"/> steps, and
    /// one for each block. Two barriers are enough in a loop, too: a value is written
    /// again only after the barrier behind its last read, and so is a block's sum.
    /// </remarks>
    static class CLSharedMemoryGroupExtensions
    {
        /// <summary>
        /// The number of threads in a block.
        /// </summary>
        private const int BlockSize = 16;

        /// <summary>
        /// The largest number of threads in a group.
        /// </summary>
        private const int MaxNumThreads = CLIntrinsic.MaxNumThreadsWithoutGroupFunctions;

        /// <summary cref="GroupExtensions.Reduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T Reduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T> =>
            AllReduce<T, TReduction>(value);

        /// <summary cref="GroupExtensions.AllReduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T AllReduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            TReduction reduction = default;
            var sums = SharedMemory.Allocate<T>(MaxNumThreads / BlockSize);
            SumOfBlock<T, TReduction>(value, sums, out _);

            var result = reduction.Identity;
            int numBlocks = (Group.Dimension.Size + BlockSize - 1) / BlockSize;
            for (int block = 0; block < numBlocks; ++block)
                result = reduction.Apply(result, sums[block]);
            return result;
        }

        /// <summary cref="GroupExtensions.ExclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sums = SharedMemory.Allocate<T>(MaxNumThreads / BlockSize);
            SumOfBlock<T, TScanOperation>(value, sums, out var before);
            return default(TScanOperation).Apply(
                BlocksBefore<T, TScanOperation>(sums),
                before);
        }

        /// <summary cref="GroupExtensions.InclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var sums = SharedMemory.Allocate<T>(MaxNumThreads / BlockSize);
            var here = SumOfBlock<T, TScanOperation>(value, sums, out _);
            return default(TScanOperation).Apply(
                BlocksBefore<T, TScanOperation>(sums),
                here);
        }

        /// <summary>
        /// Adds up the values of a thread's block up to the thread. The last thread of each
        /// block writes the sum of the block.
        /// </summary>
        /// <param name="value">The value of the current thread.</param>
        /// <param name="sums">The sums of all blocks, complete on return.</param>
        /// <param name="before">The sum without the thread's own value.</param>
        /// <returns>The sum with the thread's own value.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T SumOfBlock<T, TScanOperation>(
            T value,
            ArrayView<T> sums,
            out T before)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation operation = default;
            var values = SharedMemory.Allocate<T>(MaxNumThreads);
            int thread = Group.LinearIndex;
            values[thread] = value;
            Group.Barrier();

            int block = thread / BlockSize;
            var sum = operation.Identity;
            for (int other = block * BlockSize; other < thread; ++other)
                sum = operation.Apply(sum, values[other]);
            before = sum;
            sum = operation.Apply(sum, value);
            if (thread % BlockSize == BlockSize - 1 || thread == Group.Dimension.Size - 1)
                sums[block] = sum;
            Group.Barrier();
            return sum;
        }

        /// <summary>
        /// Adds up the sums of the blocks before the block of the current thread.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T BlocksBefore<T, TScanOperation>(ArrayView<T> sums)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation operation = default;
            var sum = operation.Identity;
            for (int block = 0; block < Group.LinearIndex / BlockSize; ++block)
                sum = operation.Apply(sum, sums[block]);
            return sum;
        }
    }
}
