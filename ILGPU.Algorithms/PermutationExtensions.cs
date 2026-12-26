// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                           Copyright (c) 2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: PermutationExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.Random;
using ILGPU.Algorithms.Sequencers;
using ILGPU.Runtime;
using ILGPU.Util;
using System;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace ILGPU.Algorithms
{
    #region Delegates

    /// <summary>
    /// A permutation method that permutes all elements in a given buffer.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <typeparam name="TStride">The stride of all values.</typeparam>
    /// <typeparam name="TRandomProvider">The random number provider type.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="view">The elements to permute.</param>
    /// <param name="temp">The temp view to store temporary results.</param>
    /// <param name="random">The random number provider.</param>
    public delegate void Permute<T, TStride, TRandomProvider>(
        AcceleratorStream stream,
        ArrayView1D<T, TStride> view,
        ArrayView<int> temp,
        System.Random random)
        where T : unmanaged
        where TStride : struct, IStride1D
        where TRandomProvider : struct, IRandomProvider<TRandomProvider>;

    /// <summary>
    /// A permutation method that permutes all elements in a given buffer.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <typeparam name="TStride">The stride of all values.</typeparam>
    /// <typeparam name="TRandomProvider">The random number provider.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="view">The elements to permute.</param>
    /// <param name="random">The random number provider.</param>
    public delegate void BufferedPermute<T, TStride, TRandomProvider>(
        AcceleratorStream stream,
        ArrayView1D<T, TStride> view,
        System.Random random)
        where T : unmanaged
        where TStride : struct, IStride1D
        where TRandomProvider : struct, IRandomProvider<TRandomProvider>;


    #endregion

    /// <summary>
    /// Represents a permutation provider for a permute operation.
    /// </summary>
    public sealed class PermutationProvider : AlgorithmObject
    {
        #region Instance

        [SuppressMessage(
           "Microsoft.Usage",
           "CA2213: Disposable fields should be disposed",
           Justification = "This is disposed in DisposeAccelerator")]
        private readonly MemoryBuffer1D<int, Stride1D.Dense> tempBuffer;

        internal PermutationProvider(Accelerator accelerator, int tempSize)
            : base(accelerator)
        {
            tempBuffer = accelerator.Allocate1D<int>(tempSize);
        }

        #endregion

        #region Methods

        /// <summary>
        /// Creates a new permutation operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The stride of all values.</typeparam>
        /// <typeparam name="TRandomProvider">The random number provider.</typeparam>
        /// <returns></returns>
        public BufferedPermute<T, TStride, TRandomProvider> CreatePermutation<
            T,
            TStride,
            TRandomProvider>()
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRandomProvider : unmanaged, IRandomProvider<TRandomProvider>
        {
            var permute = Accelerator.CreatePermutation<T, TStride, TRandomProvider>();
            return (stream, input, random) => permute(
                stream,
                input,
                tempBuffer.View,
                random);
        }

        #endregion

        #region IDisposable

        /// <inheritdoc cref="AcceleratorObject.DisposeAcceleratorObject(bool)"/>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (disposing)
                tempBuffer.Dispose();
        }

        #endregion
    }

    /// <summary>
    /// Contains extension methods for permutation operations.
    /// </summary>
    public static class PermutationExtensions
    {
        #region Permutation Helpers

        /// <summary>
        /// Computes the required number of temp-storage elements for a permutation
        /// operation and the given input data length.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The number of elements to permute.</param>
        /// <returns>
        /// The required number of temp-storage elements in 32 bit ints.
        /// </returns>
        public static Index1D ComputePermutationTempStorageSize<T>(
           this Accelerator accelerator,
           Index1D dataLength)
           where T : unmanaged
        {
            // Every part of the temporary view starts at an aligned address
            const int maxPadding = 63;
            long numIntTElements = Interop.ComputeRelativeSizeOf<int, T>(dataLength);
            int sortSize = accelerator.ComputeRadixSortPairsTempStorageSize<
                int,
                int,
                AscendingInt32>(dataLength);
            long size = 2L * (int)dataLength + numIntTElements + sortSize + 4 * maxPadding;
            IndexTypeExtensions.AssertIntIndexRange(size);
            return (int)size;
        }

        /// <summary>
        /// Computes the amount of shared memory in bytes that is needed to perform
        /// a group-wide permutation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="groupSize">The size of the group.</param>
        /// <returns>The size of shared memory in bytes.</returns>
        public static int ComputeGroupWidePermutationSharedMemorySize<T>(
            this Accelerator accelerator,
            int groupSize)
            where T : unmanaged
        {
            var arrayLength = Interop.SizeOf<T>() * groupSize;
            return
                ((arrayLength + sizeof(int) - 1) & ~(sizeof(int) - 1))
                + groupSize * sizeof(int);
        }

        #endregion

        #region Permutation Implementation

        /// <summary>
        /// Copies all elements into a dense view.
        /// </summary>
        internal static void PermutationCopyKernel<T, TStride>(
            Index1D index,
            ArrayView1D<T, TStride> view,
            ArrayView<T> elements)
            where T : unmanaged
            where TStride : struct, IStride1D =>
            elements[index] = view[index];

        /// <summary>
        /// Fetches the element for each place.
        /// </summary>
        internal static void PermutationGatherKernel<T, TStride>(
            Index1D index,
            ArrayView<T> elements,
            ArrayView<int> places,
            ArrayView1D<T, TStride> view)
            where T : unmanaged
            where TStride : struct, IStride1D =>
            view[index] = elements[places[index]];

        #endregion

        #region Permutation

        /// <summary>
        /// Creates a new permutation operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The stride of all values.</typeparam>
        /// <typeparam name="TRandomProvider">The random number provider.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created permutation handler.</returns>
        public static Permute<T, TStride, TRandomProvider> CreatePermutation<
            T,
            TStride,
            TRandomProvider>(
            this Accelerator accelerator)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRandomProvider : unmanaged, IRandomProvider<TRandomProvider>
        {
            // Random numbers are sorted together with the places of the elements
            var sequencer = accelerator.CreateSequencer<
                int,
                Stride1D.Dense,
                Int32Sequencer>();
            var sort = accelerator.CreateRadixSortPairs<
                int,
                Stride1D.Dense,
                int,
                Stride1D.Dense,
                AscendingInt32>();
            var copy = accelerator.LoadAutoGroupedKernel<
                Index1D,
                ArrayView1D<T, TStride>,
                ArrayView<T>>(PermutationCopyKernel);
            var gather = accelerator.LoadAutoGroupedKernel<
                Index1D,
                ArrayView<T>,
                ArrayView<int>,
                ArrayView1D<T, TStride>>(PermutationGatherKernel);

            return (stream, input, tempView, random) =>
            {
                if (input.IsEmpty(nameof(input)))
                    return;
                int length = input.IntExtent.X;

                var viewManager = new TempViewManager(tempView, nameof(tempView));
                var elements = viewManager.Allocate<T>(length);
                var randomNumbers = viewManager.Allocate<int>(length);
                var places = viewManager.Allocate<int>(length);
                var sortView = tempView.SubView(viewManager.NumInts);

                using var rng = RNG.Create<TRandomProvider>(accelerator, random);
                rng.FillUniform(stream, randomNumbers);
                sequencer(stream, places, default);
                sort(stream, randomNumbers, places, sortView);
                copy(stream, length, input, elements);
                gather(stream, length, elements, places, input);
            };
        }

        /// <summary>
        /// Creates a specialized permutation provider that has its own cache.
        /// Note that the resulting provider has to be disposed manually.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="tempStorageSize">
        /// the number of 32 bit integers to use as a temp storage.
        /// </param>
        /// <returns>The created provider.</returns>
        /// <exception cref="ArgumentOutOfRangeException"></exception>
        public static PermutationProvider CreatePermutationProvider(
            this Accelerator accelerator,
            Index1D tempStorageSize) =>
            tempStorageSize < 1
            ? throw new ArgumentOutOfRangeException(nameof(tempStorageSize))
            : new PermutationProvider(accelerator, tempStorageSize);

        /// <summary>
        /// Allocates a temporary memory view.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The expected maximum data length to permute.</param>
        /// <returns>The allocated temporary view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static PermutationProvider CreatePermutationProvider<T>(
            this Accelerator accelerator,
            Index1D dataLength)
            where T : unmanaged
        {
            var tempSize = accelerator.ComputePermutationTempStorageSize<T>(
                dataLength);
            return CreatePermutationProvider(accelerator, tempSize);
        }

        #endregion
    }
}
