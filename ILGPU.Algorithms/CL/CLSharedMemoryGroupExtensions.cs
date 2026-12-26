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
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms.CL
{
    /// <summary>
    /// Reductions and scans of a group in shared memory: for operations that OpenCL does not
    /// have, and for devices without its work-group collective functions, such as those of
    /// Mesa's driver (Rusticl).
    /// </summary>
    /// <remarks>
    /// The threads of a group form blocks. A thread adds up what is before it in its block,
    /// then the sums of the blocks before its own: at most <see cref="BlockSize"/> steps, and
    /// one for each block. Two barriers are enough in a loop, too: a value is written
    /// again only after the barrier behind its last read, and so is a block's sum. In a
    /// group of more than <see cref="NumValues"/> threads, which drivers for processors
    /// allow, so many at a time have their turn.
    /// </remarks>
    static class CLSharedMemoryGroupExtensions
    {
        /// <summary>
        /// The number of threads in a block.
        /// </summary>
        private const int BlockSize = 16;

        /// <summary>
        /// The number of values in shared memory.
        /// </summary>
        private const int NumValues = 1024;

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
            var values = SharedMemory.Allocate<T>(NumValues);
            var sums = SharedMemory.Allocate<T>(NumValues / BlockSize);

            var result = default(TReduction).Identity;
            for (int start = 0; start < Group.Dimension.Size; start += NumValues)
            {
                int count = IntrinsicMath.Min(Group.Dimension.Size - start, NumValues);
                SumOfBlock<T, TReduction>(value, start, count, values, sums, out _);
                result = AddBlocks<T, TReduction>(
                    result,
                    sums,
                    (count + BlockSize - 1) / BlockSize);
            }
            return result;
        }

        /// <summary cref="GroupExtensions.ExclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            Scan<T, TScanOperation>(value, out var exclusive);
            return exclusive;
        }

        /// <summary cref="GroupExtensions.InclusiveScan{T, TScanOperation}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T> =>
            Scan<T, TScanOperation>(value, out _);

        /// <summary>
        /// Adds up the values of all threads up to the current one.
        /// </summary>
        /// <param name="value">The value of the current thread.</param>
        /// <param name="exclusive">The sum without the thread's own value.</param>
        /// <returns>The sum with the thread's own value.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T Scan<T, TScanOperation>(T value, out T exclusive)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation operation = default;
            var values = SharedMemory.Allocate<T>(NumValues);
            var sums = SharedMemory.Allocate<T>(NumValues / BlockSize);

            var inclusive = operation.Identity;
            exclusive = operation.Identity;
            var before = operation.Identity;
            for (int start = 0; start < Group.Dimension.Size; start += NumValues)
            {
                int count = IntrinsicMath.Min(Group.Dimension.Size - start, NumValues);
                var here = SumOfBlock<T, TScanOperation>(
                    value,
                    start,
                    count,
                    values,
                    sums,
                    out var beforeInBlock);
                int thread = Group.LinearIndex - start;
                if (thread >= 0 && thread < count)
                {
                    var blocks = AddBlocks<T, TScanOperation>(
                        before,
                        sums,
                        thread / BlockSize);
                    exclusive = operation.Apply(blocks, beforeInBlock);
                    inclusive = operation.Apply(blocks, here);
                }
                if (start + NumValues < Group.Dimension.Size)
                {
                    before = AddBlocks<T, TScanOperation>(
                        before,
                        sums,
                        NumValues / BlockSize);
                }
            }
            return inclusive;
        }

        /// <summary>
        /// Adds up the values of a thread's block up to the thread. The last thread of each
        /// block writes the sum of the block.
        /// </summary>
        /// <param name="value">The value of the current thread.</param>
        /// <param name="start">The first thread that has its turn.</param>
        /// <param name="count">The number of threads that have their turn.</param>
        /// <param name="values">The memory for their values.</param>
        /// <param name="sums">The sums of their blocks, complete on return.</param>
        /// <param name="before">The sum without the thread's own value.</param>
        /// <returns>The sum with the thread's own value.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T SumOfBlock<T, TScanOperation>(
            T value,
            int start,
            int count,
            ArrayView<T> values,
            ArrayView<T> sums,
            out T before)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            TScanOperation operation = default;
            int thread = Group.LinearIndex - start;
            bool hasTurn = thread >= 0 && thread < count;
            if (hasTurn)
                values[thread] = value;
            Group.Barrier();

            var sum = operation.Identity;
            before = sum;
            if (hasTurn)
            {
                int block = thread / BlockSize;
                for (int other = block * BlockSize; other < thread; ++other)
                    sum = operation.Apply(sum, values[other]);
                before = sum;
                sum = operation.Apply(sum, value);
                if (thread % BlockSize == BlockSize - 1 || thread == count - 1)
                    sums[block] = sum;
            }
            Group.Barrier();
            return sum;
        }

        /// <summary>
        /// Adds the sums of the first blocks to a value.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T AddBlocks<T, TScanOperation>(
            T sum,
            ArrayView<T> sums,
            int numBlocks)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            for (int block = 0; block < numBlocks; ++block)
                sum = default(TScanOperation).Apply(sum, sums[block]);
            return sum;
        }
    }
}
