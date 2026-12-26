// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLBroadcastWarpExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms.CL
{
    /// <summary>
    /// Reductions and scans of a warp for operations that OpenCL does not have, on devices
    /// with sub-groups but no shuffles, like AMD's.
    /// </summary>
    /// <remarks>
    /// All lanes broadcast their values in turn: one step for each lane.
    /// </remarks>
    static class CLBroadcastWarpExtensions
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
            where TReduction : struct, IScanReduceOperation<T> =>
            Sum<T, TReduction>(value, Warp.WarpSize);

        /// <summary cref="WarpExtensions.ExclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ExclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T> =>
            Sum<T, TScanOperation>(value, Warp.LaneIdx);

        /// <summary cref="WarpExtensions.InclusiveScan{T, TScan}(T)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T InclusiveScan<T, TScanOperation>(T value)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T> =>
            Sum<T, TScanOperation>(value, Warp.LaneIdx + 1);

        /// <summary>
        /// Applies the operation to the values of the first lanes.
        /// </summary>
        /// <param name="value">The value of this lane.</param>
        /// <param name="numLanes">
        /// The number of lanes, which can be another one in each lane.
        /// </param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T Sum<T, TScanOperation>(T value, int numLanes)
            where T : unmanaged
            where TScanOperation : struct, IScanReduceOperation<T>
        {
            var result = default(TScanOperation).Identity;
            for (int lane = 0; lane < Warp.WarpSize; ++lane)
            {
                // All lanes take part in each broadcast
                var ofLane = Warp.Broadcast(value, lane);
                if (lane < numLanes)
                    result = default(TScanOperation).Apply(result, ofLane);
            }
            return result;
        }
    }
}
