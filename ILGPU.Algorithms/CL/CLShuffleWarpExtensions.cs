// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLShuffleWarpExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms.CL
{
    /// <summary>
    /// Reductions and scans of a warp for operations that OpenCL does not have.
    /// </summary>
    /// <remarks>
    /// <see cref="Warp.WarpSize"/> is the number of threads in the current sub-group, which
    /// can be smaller than the others and no power of two.
    /// </remarks>
    static class CLShuffleWarpExtensions
    {
        /// <summary cref="WarpExtensions.Reduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T Reduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T> =>
            AllReduce<T, TReduction>(value);

        /// <summary cref="WarpExtensions.AllReduce{T, TReduction}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T AllReduce<T, TReduction>(T value)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            // The last lane's scan is the sum of all
            var sum = InclusiveScan<T, TReduction>(value);
            return Warp.Shuffle(sum, Warp.WarpSize - 1);
        }

        /// <summary cref="WarpExtensions.ExclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var inclusive = InclusiveScan<T, TScanOperation>(value);
            var exclusive = Warp.ShuffleUp(inclusive, 1);
            return Warp.IsFirstLane ? default(TScanOperation).Identity : exclusive;
        }

        /// <summary cref="WarpExtensions.InclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            for (int delta = 1; delta < Warp.WarpSize; delta <<= 1)
            {
                var before = Warp.ShuffleUp(value, delta);
                if (Warp.LaneIdx >= delta)
                    value = default(TScanOperation).Apply(before, value);
            }
            return value;
        }
    }
}
