// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2020-2022 ILGPU Project
//                                    www.ilgpu.net
//
// File: UniqueExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ComparisonOperations;
using ILGPU.Algorithms.Resources;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using System;
using System.Threading.Tasks;

namespace ILGPU.Algorithms
{
    #region Delegates

    /// <summary>
    /// Represents an operation to remove consecutive duplicate elements in a given view.
    /// </summary>
    /// <typeparam name="T">The input view element type.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="input">The input view.</param>
    /// <param name="output">The output view to store the new length.</param>
    /// <param name="temp">The temp view to store temporary results.</param>
    public delegate void Unique<T>(
        AcceleratorStream stream,
        ArrayView<T> input,
        ArrayView<long> output,
        ArrayView<int> temp)
        where T : unmanaged;

    #endregion

    /// <summary>
    /// Contains extension methods for unique operations.
    /// </summary>
    public static partial class UniqueExtensions
    {
        #region Implementation

        /// <summary>
        /// The first pass: each group finds the elements to keep in its part of the input and
        /// writes them, one after the other, to the same part of the working memory.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TComparisonOperation">The comparison operation.</typeparam>
        /// <param name="input">The input view.</param>
        /// <param name="kept">Receives the elements to keep.</param>
        /// <param name="counters">Receives the number of kept elements per group.</param>
        /// <param name="numIterationsPerGroup">
        /// The number of iterations per group.
        /// </param>
        internal static void UniqueKernel1<T, TComparisonOperation>(
            ArrayView<T> input,
            ArrayView<T> kept,
            ArrayView<int> counters,
            Index1D numIterationsPerGroup)
            where T : unmanaged
            where TComparisonOperation : struct, IComparisonOperation<T>
        {
            TComparisonOperation comparison = default;
            var tileInfo = new TileInfo(input.IntLength, numIterationsPerGroup);
            int start = Grid.IdxX * tileInfo.TileSize;
            int target = start;
            for (
                int row = start;
                row < tileInfo.MaxLength;
                row += Group.DimX * ScanExtensions.ElementsPerThread)
            {
                // One bit for each of the consecutive elements of this thread
                int first = row + Group.IdxX * ScanExtensions.ElementsPerThread;
                int end = XMath.Min(
                    first + ScanExtensions.ElementsPerThread,
                    tileInfo.MaxLength);
                int keep = 0;
                T previous = default;
                if (first > 0 && first < end)
                    previous = input[first - 1];
                for (int i = first; i < end; ++i)
                {
                    T current = input[i];
                    if (i < 1 || comparison.Compare(current, previous) != 0)
                        keep |= 1 << (i - first);
                    previous = current;
                }

                int position = target +
                    GroupExtensions.ExclusiveScanWithTotal<int, AddInt32>(
                        XMath.PopCount(keep),
                        out int numKept);
                for (int i = first; i < end; ++i)
                {
                    if ((keep >> (i - first) & 1) != 0)
                        kept[position++] = input[i];
                }
                target += numKept;
            }

            if (Group.IsFirstThread)
                counters[Grid.IdxX] = target - start;
        }

        /// <summary>
        /// The second pass: each group moves its elements behind those of the groups before.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="kept">The kept elements of all groups.</param>
        /// <param name="counters">The number of kept elements per group.</param>
        /// <param name="input">The input view, which receives the elements.</param>
        /// <param name="output">The output view to store the new length.</param>
        /// <param name="numIterationsPerGroup">
        /// The number of iterations per group.
        /// </param>
        internal static void UniqueKernel2<T>(
            ArrayView<T> kept,
            ArrayView<int> counters,
            ArrayView<T> input,
            ArrayView<long> output,
            Index1D numIterationsPerGroup)
            where T : unmanaged
        {
            // There are not more groups than threads in a group
            int counter = Group.IdxX < counters.IntLength ? counters[Group.IdxX] : 0;
            int before = GroupExtensions.ExclusiveScanWithTotal<int, AddInt32>(
                counter,
                out int total);
            int target = Group.Broadcast(before, Grid.IdxX);
            int numKept = Group.Broadcast(counter, Grid.IdxX);
            if (Grid.IdxX < 1 & Group.IsFirstThread)
                output[0] = total;

            int start = Grid.IdxX * Group.DimX * numIterationsPerGroup;
            for (int i = Group.IdxX; i < numKept; i += Group.DimX)
                input[target + i] = kept[start + i];
        }

        /// <summary>
        /// Computes the required number of temp-storage elements of type
        /// <typeparamref name="T"/> for a unique operation and the given data length.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The number of data elements to scan.</param>
        /// <returns>
        /// The required number of temp-storage elements in 32 bit ints.
        /// </returns>
        public static LongIndex1D ComputeUniqueTempStorageSize<T>(
            this Accelerator accelerator,
            LongIndex1D dataLength)
            where T : unmanaged
        {
            // Every element can be one to keep. Each of the two allocations of the
            // TempViewManager is rounded up to 256 bytes.
            const long padding = 256 / sizeof(int);
            long numElements = Interop.ComputeRelativeSizeOf<int, T>(
                Math.Max(dataLength.X, 1L));
            return (numElements + padding - 1) / padding * padding +
                (ScanExtensions.MaxThreadsPerGroup + padding - 1) / padding * padding;
        }

        /// <summary>
        /// Creates a kernel to remove consecutive duplicate elements in a given view.
        /// </summary>
        /// <typeparam name="T">The input view element type.</typeparam>
        /// <typeparam name="TComparisonOperation">The comparison operation.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created unique handler.</returns>
        public static Unique<T> CreateUnique<T, TComparisonOperation>(
            this Accelerator accelerator)
            where T : unmanaged
            where TComparisonOperation : struct, IComparisonOperation<T>
        {
            // Backends with workgroup sizes known at compile time (WebGPU) need the size here
            int groupDim = Math.Min(
                accelerator.MaxNumThreadsPerGroup,
                ScanExtensions.MaxThreadsPerGroup);
            var spec = new KernelSpecialization(groupDim, null);
            var kernel1 = accelerator.LoadKernel<
                ArrayView<T>,
                ArrayView<T>,
                ArrayView<int>,
                Index1D>(
                UniqueKernel1<T, TComparisonOperation>,
                spec);
            var kernel2 = accelerator.LoadKernel<
                ArrayView<T>,
                ArrayView<int>,
                ArrayView<T>,
                ArrayView<long>,
                Index1D>(
                UniqueKernel2<T>,
                spec);

            return (stream, input, output, temp) =>
            {
                bool isEmpty = input.IsEmpty(nameof(input));
                if (!output.IsValid)
                    throw new ArgumentNullException(nameof(output));
                if (!temp.IsValid)
                    throw new ArgumentNullException(nameof(temp));
                if (output.Length < 1)
                    throw new ArgumentOutOfRangeException(nameof(output));
                if (temp.Length <
                    accelerator.ComputeUniqueTempStorageSize<T>(input.Length))
                {
                    throw new ArgumentOutOfRangeException(nameof(temp));
                }
                if (input.Length > int.MaxValue)
                {
                    throw new NotSupportedException(
                        ErrorMessages.NotSupportedArrayView64);
                }

                if (isEmpty)
                {
                    output.SubView(0, 1).MemSetToZero(stream);
                    return;
                }

                // The second pass adds up the counters of all groups in each group
                int gridDim = ScanExtensions.GetNumTiles(
                    input.IntLength,
                    groupDim,
                    Math.Min(accelerator.MaxNumThreads / groupDim, groupDim),
                    out int numIterationsPerGroup);
                var viewManager = new TempViewManager(temp, nameof(temp));
                var kept = viewManager.Allocate<T>(input.Length);
                var counters = viewManager.Allocate<int>(gridDim);
                kernel1(
                    stream,
                    (gridDim, groupDim),
                    input,
                    kept,
                    counters,
                    numIterationsPerGroup);
                kernel2(
                    stream,
                    (gridDim, groupDim),
                    kept,
                    counters,
                    input,
                    output,
                    numIterationsPerGroup);
            };
        }

        /// <summary>
        /// Removes consecutive duplicate elements in a supplied input view.
        /// </summary>
        /// <typeparam name="T">The input view element type.</typeparam>
        /// <typeparam name="TComparisonOperation">The comparison operation.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input view.</param>
        /// <returns>The new/valid length of the input view.</returns>
        public static long Unique<T, TComparisonOperation>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<T> input)
            where T : unmanaged
            where TComparisonOperation : struct, IComparisonOperation<T>
        {
            // The final CopyToCPU is a synchronous GPU->CPU readback: stale on Wasm and
            // throws on WebGPU/WebGL. Fail loud there and direct callers to UniqueAsync
            // instead of silently returning a wrong length.
            accelerator.EnsureSyncReadbackSupported("UniqueAsync");
            if (input.Length < 1)
                return 0L;
            using var output = accelerator.Allocate1D<long>(1);
            using var temp = accelerator.Allocate1D<int>(
                accelerator.ComputeUniqueTempStorageSize<T>(input.Length));
            accelerator.CreateUnique<T, TComparisonOperation>()(
                stream,
                input,
                output.View,
                temp.View);
            long result = 0L;
            output.View.CopyToCPU(stream, ref result, 1);
            return result;
        }

        /// <summary>
        /// Removes consecutive duplicate elements in a supplied input view, awaiting the
        /// backend's real async drain before reading the new length back. This is the
        /// browser-safe form of
        /// <see cref="Unique{T, TComparisonOperation}(Accelerator, AcceleratorStream,
        /// ArrayView{T})"/>: correct on Wasm (drains in-flight worker kernels first) and
        /// does not throw on WebGPU/WebGL.
        /// </summary>
        /// <typeparam name="T">The input view element type.</typeparam>
        /// <typeparam name="TComparisonOperation">The comparison operation.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input view.</param>
        /// <returns>The new/valid length of the input view.</returns>
        public static async Task<long> UniqueAsync<T, TComparisonOperation>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<T> input)
            where T : unmanaged
            where TComparisonOperation : struct, IComparisonOperation<T>
        {
            if (input.Length < 1)
                return 0L;
            using var output = accelerator.Allocate1D<long>(1);
            using var temp = accelerator.Allocate1D<int>(
                accelerator.ComputeUniqueTempStorageSize<T>(input.Length));
            accelerator.CreateUnique<T, TComparisonOperation>()(
                stream,
                input,
                output.View,
                temp.View);
            var result = await output.View.CopyToCPUAsync(stream).ConfigureAwait(false);
            return result[0];
        }

        #endregion
    }
}
