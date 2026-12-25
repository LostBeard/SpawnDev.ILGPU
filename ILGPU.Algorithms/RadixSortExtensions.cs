// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: RadixSortExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.Resources;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Algorithms.Sequencers;
using ILGPU.Runtime;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace ILGPU.Algorithms
{
    #region Delegates

    /// <summary>
    /// Represents a radix sort operation using a shuffle and operation logic.
    /// </summary>
    /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TStride">The stride of all values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="view">The elements to sort.</param>
    /// <param name="temp">The temp view to store temporary results.</param>
    /// <remarks>The view buffer will be changed during the sorting operation.</remarks>
    public delegate void RadixSort<T, TStride>(
        AcceleratorStream stream,
        ArrayView1D<T, TStride> view,
        ArrayView<int> temp)
        where T : unmanaged
        where TStride : struct, IStride1D;

    /// <summary>
    /// Represents a radix sort operation that sorts (key, value) pair instances.
    /// </summary>
    /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
    /// <typeparam name="TValue">The value type of each element.</typeparam>
    /// <typeparam name="TValueStride">The stride of all values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="keys">The keys to sort.</param>
    /// <param name="values">The corresponding values.</param>
    /// <param name="temp">The temp view to store temporary results.</param>
    /// <remarks>The view buffers will be changed during the sorting operation.</remarks>
    public delegate void RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>(
        AcceleratorStream stream,
        ArrayView1D<TKey, TKeyStride> keys,
        ArrayView1D<TValue, TValueStride> values,
        ArrayView<int> temp)
        where TKey : unmanaged
        where TKeyStride : struct, IStride1D
        where TValue : unmanaged
        where TValueStride : struct, IStride1D;

    /// <summary>
    /// Represents a radix sort operation that sorts (key, value) pair instances using
    /// a sequencer to provide all values for each key in the beginning of the operation.
    /// </summary>
    /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
    /// <typeparam name="TValue">The value type of each element.</typeparam>
    /// <typeparam name="TValueStride">The stride of all values.</typeparam>
    /// <typeparam name="TSequencer">The sequencer type to generate values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="keys">The keys to sort.</param>
    /// <param name="outputValues">The determined output values.</param>
    /// <param name="sequencer">The sequencer to generate the key-value pairs.</param>
    /// <param name="temp">The temp view to store temporary results.</param>
    /// <remarks>The view buffers will be changed during the sorting operation.</remarks>
    public delegate void RadixSortPairs<
        TKey,
        TKeyStride,
        TValue,
        TValueStride,
        TSequencer>(
        AcceleratorStream stream,
        ArrayView1D<TKey, TKeyStride> keys,
        ArrayView1D<TValue, TValueStride> outputValues,
        TSequencer sequencer,
        ArrayView<int> temp)
        where TKey : unmanaged
        where TKeyStride : struct, IStride1D
        where TValue : unmanaged
        where TValueStride : struct, IStride1D
        where TSequencer : struct, ISequencer<TValue>;

    /// <summary>
    /// Represents a radix sort operation using a shuffle and operation logic.
    /// </summary>
    /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TStride">The stride of all values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="view">The elements to sort.</param>
    /// <remarks>The view buffer will be changed during the sorting operation.</remarks>
    public delegate void BufferedRadixSort<T, TStride>(
        AcceleratorStream stream,
        ArrayView1D<T, TStride> view)
        where T : unmanaged
        where TStride : struct, IStride1D;

    /// <summary>
    /// Represents a radix sort operation that sorts (key, value) pair instances.
    /// </summary>
    /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
    /// <typeparam name="TValue">The value type of each element.</typeparam>
    /// <typeparam name="TValueStride">The stride of all values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="keys">The keys to sort.</param>
    /// <param name="values">The corresponding values.</param>
    /// <remarks>The view buffers will be changed during the sorting operation.</remarks>
    public delegate void BufferedRadixSortPairs<TKey, TKeyStride, TValue, TValueStride>(
        AcceleratorStream stream,
        ArrayView1D<TKey, TKeyStride> keys,
        ArrayView1D<TValue, TValueStride> values)
        where TKey : unmanaged
        where TKeyStride : struct, IStride1D
        where TValue : unmanaged
        where TValueStride : struct, IStride1D;

    /// <summary>
    /// Represents a radix sort operation that sorts (key, value) pair instances using
    /// a sequencer to provide all values for each key in the beginning of the operation.
    /// </summary>
    /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
    /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
    /// <typeparam name="TValue">The value type of each element.</typeparam>
    /// <typeparam name="TValueStride">The stride of all values.</typeparam>
    /// <typeparam name="TSequencer">The sequencer type to generate values.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="keys">The keys to sort.</param>
    /// <param name="outputValues">The determined output values.</param>
    /// <param name="sequencer">The sequencer to generate the key-value pairs.</param>
    /// <remarks>The view buffers will be changed during the sorting operation.</remarks>
    public delegate void BufferedRadixSortPairs<
        TKey,
        TKeyStride,
        TValue,
        TValueStride,
        TSequencer>(
        AcceleratorStream stream,
        ArrayView1D<TKey, TKeyStride> keys,
        ArrayView1D<TValue, TValueStride> outputValues,
        TSequencer sequencer)
        where TKey : unmanaged
        where TKeyStride : struct, IStride1D
        where TValue : unmanaged
        where TValueStride : struct, IStride1D
        where TSequencer : struct, ISequencer<TValue>;

    #endregion

    /// <summary>
    /// Represents a radix-sort provider for a radix sort operation.
    /// </summary>
    /// <remarks>Members of this class are not thread safe.</remarks>
    public sealed class RadixSortProvider : AlgorithmObject
    {
        #region Instance

        [SuppressMessage(
            "Microsoft.Usage",
            "CA2213: Disposable fields should be disposed",
            Justification = "This is disposed in DisposeAccelerator")]
        private readonly MemoryBuffer1D<int, Stride1D.Dense> tempBuffer;

        internal RadixSortProvider(Accelerator accelerator, int tempSize)
            : base(accelerator)
        {
            tempBuffer = accelerator.Allocate1D<int>(tempSize);
        }

        #endregion

        #region Methods

        /// <summary>
        /// Creates a new radix sort operation.
        /// </summary>
        /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TStride">The stride of all values.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <returns>The created radix sort handler.</returns>
        public BufferedRadixSort<T, TStride> CreateRadixSort<
            T,
            TStride,
            TRadixSortOperation>()
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            var radixSort = Accelerator.CreateRadixSort<
                T,
                TStride,
                TRadixSortOperation>();
            return (stream, input) => radixSort(stream, input, tempBuffer.View);
        }

        /// <summary>
        /// Creates a new radix sort pairs operation that sorts tuples of (key, value)
        /// instances.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TValueStride">The stride of all values.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <returns>The created radix sort handler.</returns>
        public BufferedRadixSortPairs<TKey, TKeyStride, TValue, TValueStride>
            CreateRadixSortPairs<
            TKey,
            TKeyStride,
            TValue,
            TValueStride,
            TRadixSortOperation>()
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var radixSort = Accelerator.CreateRadixSortPairs<
                TKey,
                TKeyStride,
                TValue,
                TValueStride,
                TRadixSortOperation>();
            return (stream, keys, values) =>
                radixSort(stream, keys, values, tempBuffer.View);
        }

        /// <summary>
        /// Creates a new radix sort pairs operation that sorts tuples of (key, value)
        /// instances.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TValueStride">The stride of all values.</typeparam>
        /// <typeparam name="TSequencer">
        /// The sequencer type to generate values.
        /// </typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <returns>The created radix sort handler.</returns>
        public BufferedRadixSortPairs<TKey, TKeyStride, TValue, TValueStride, TSequencer>
            CreateRadixSortPairs<
            TKey,
            TKeyStride,
            TValue,
            TValueStride,
            TSequencer,
            TRadixSortOperation>()
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TSequencer : struct, ISequencer<TValue>
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var radixSort = Accelerator.CreateRadixSortPairs<
                TKey,
                TKeyStride,
                TValue,
                TValueStride,
                TSequencer,
                TRadixSortOperation>();
            return (stream, keys, values, sequencer) =>
                radixSort(stream, keys, values, sequencer, tempBuffer.View);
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
    /// Contains extension methods for radix-sort operations.
    /// </summary>
    public static partial class RadixSortExtensions
    {
        /// <summary>
        /// DIAGNOSTIC: Per-pass hook. Called after each radix sort pass with (bitIdx, counterView).
        /// The stream is already synchronized before this is called.
        /// counterView has 16*numGroups entries (4*numGroups on the CPU accelerator): the
        /// number of elements of each kind in each group.
        /// </summary>
        public static Action<int, ArrayView<int>>? PerPassHook { get; set; }

        #region RadixSort Helpers

        /// <summary>
        /// A pass delegate for the first pass.
        /// </summary>
        private delegate void CPUPass1KernelDelegate<T, TStride>(
            AcceleratorStream stream,
            KernelConfig config,
            ArrayView1D<T, TStride> input,
            ArrayView<T> output,
            ArrayView<int> counter,
            int numGroups,
            int numIterationsPerGroup,
            int shift)
            where T : unmanaged
            where TStride : struct, IStride1D;

        /// <summary>
        /// A pass delegate for the second pass.
        /// </summary>
        private delegate void CPUPass2KernelDelegate<T, TStride>(
            AcceleratorStream stream,
            KernelConfig config,
            ArrayView<T> input,
            ArrayView1D<T, TStride> output,
            ArrayView<int> counter,
            int numGroups,
            int numIterationsPerGroup,
            int shift)
            where T : unmanaged
            where TStride : struct, IStride1D;

        /// <summary>
        /// Computes the required number of temp-storage elements for a radix sort pairs
        /// operation and the given data length.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The number of data elements to sort.</param>
        /// <returns>
        /// The required number of temp-storage elements in 32 bit ints.
        /// </returns>
        public static Index1D ComputeRadixSortPairsTempStorageSize<
            TKey,
            TValue,
            TRadixSortOperation>(
            this Accelerator accelerator,
            Index1D dataLength)
            where TKey : unmanaged
            where TValue : unmanaged
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var tempSortSize = ComputeRadixSortTempStorageSize<
                RadixSortPair<TKey, TValue>,
                RadixSortPairsOperation<TKey, TValue, TRadixSortOperation>>(
                accelerator,
                dataLength);

            long tempBufferSize = Interop.ComputeRelativeSizeOf<
                int,
                RadixSortPair<TKey, TValue>>(dataLength);
            // CreateRadixSortPairs allocates the pairs buffer first; TempViewManager adds up to
            // 63 ints of padding (256-byte alignment). That padding consumes from the remainder
            // passed to the inner radix sort, so we must add it to the total.
            const int maxPaddingPerAlloc = 63; // 256/sizeof(int) - 1
            var extraPadding = maxPaddingPerAlloc; // 1 alloc in outer CreateRadixSortPairs
            long size = (int)tempSortSize + tempBufferSize + extraPadding;
            IndexTypeExtensions.AssertIntIndexRange(size);
            return (int)size;
        }

        /// <summary>
        /// Computes the required number of temp-storage elements for a radix sort
        /// operation and the given data length.
        /// </summary>
        /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The number of data elements to sort.</param>
        /// <returns>
        /// The required number of temp-storage elements in 32 bit ints.
        /// </returns>
        public static Index1D ComputeRadixSortTempStorageSize<T, TRadixSortOperation>(
            this Accelerator accelerator,
            Index1D dataLength)
            where T : unmanaged
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            // The WebGL sort scatters through buffers of its own (CreateWebGLScatterRadixSort) and never looks at this one.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                return 1;

            int numGroups = accelerator.AcceleratorType == AcceleratorType.CPU
                ? accelerator.MaxNumThreads
                : GetMaxNumSortGroups(accelerator, dataLength);

            long numIntTElementsLong = Interop.ComputeRelativeSizeOf<int, T>(dataLength);
            IndexTypeExtensions.AssertIntIndexRange(numIntTElementsLong);
            int numIntTElements = (int)numIntTElementsLong;

            long numCounters = (long)numGroups *
                (accelerator.AcceleratorType == AcceleratorType.CPU
                ? default(Specialization4).UnrollFactor
                : NumKinds);
            long baseSize = numCounters * 2 + numIntTElements +
                accelerator.ComputeScanTempStorageSize<int>(numCounters);
            // Add padding for TempViewManager 256-byte alignment.
            // VerifyArguments makes 4 Allocate() calls, each potentially adding up to
            // 63 ints of padding. For CreateRadixSortPairs, the first TempViewManager
            // also does 1 alloc before passing the remainder to the inner radixSort,
            // so that first alloc's padding (up to 63) consumes from the remainder.
            const int maxAllocations = 5;
            const int maxPaddingPerAlloc = 63; // 256/sizeof(int) - 1
            long size = baseSize + maxAllocations * maxPaddingPerAlloc;
            IndexTypeExtensions.AssertIntIndexRange(size);
            return (int)size;
        }

        /// <summary>
        /// Computes the amount of shared memory in bytes that is needed to perform a
        /// group-wide radix sorting.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="groupSize">The size of the group.</param>
        /// <returns>The size of shared memory in bytes.</returns>
        public static int ComputeGroupWideRadixSortSharedMemorySize<T>(
            this Accelerator accelerator,
            int groupSize)
            where T : unmanaged
        {
            return Interop.SizeOf<T>() * groupSize;
        }

        #endregion

        #region Nested Types

        /// <summary>
        /// Represents a single key/value pair in the scope of radix sort operation.
        /// </summary>
        /// <typeparam name="TKey">The key type to sort.</typeparam>
        /// <typeparam name="TValue">The value type associated to each key.</typeparam>
        public readonly struct RadixSortPair<TKey, TValue>
            where TKey : unmanaged
            where TValue : unmanaged
        {
            /// <summary>
            /// Constructs a new radix-sort pair.
            /// </summary>
            /// <param name="key">The key.</param>
            /// <param name="value">The value.</param>
            public RadixSortPair(TKey key, TValue value)
            {
                Key = key;
                Value = value;
            }

            /// <summary>
            /// Returns the key part of this pair that is used for sorting.
            /// </summary>
            public TKey Key { get; }

            /// <summary>
            /// Returns the associated value part of this pair.
            /// </summary>
            public TValue Value { get; }

            /// <summary>
            /// Returns the string representation of this pair.
            /// </summary>
            public readonly override string ToString() => $"({Key}, {Value})";
        }

        /// <summary>
        /// Represents a wrapper operation that works on the key part of a merged
        /// <see cref="RadixSortPair{TKey, TValue}"/> instance.
        /// </summary>
        /// <typeparam name="TKey">The key type to sort.</typeparam>
        /// <typeparam name="TValue">The value type associated to each key.</typeparam>
        /// <typeparam name="TOperation">The underlying operation type.</typeparam>
        public readonly struct RadixSortPairsOperation<TKey, TValue, TOperation> :
            IRadixSortOperation<RadixSortPair<TKey, TValue>>
            where TKey : unmanaged
            where TValue : unmanaged
            where TOperation : struct, IRadixSortOperation<TKey>
        {
            /// <summary>
            /// Returns the default operation.
            /// </summary>
            private static TOperation GetOperation() => default;

            /// <summary>
            /// Returns the number of bits of the parent
            /// <typeparamref name="TOperation"/>.
            /// </summary>
            public readonly int NumBits => GetOperation().NumBits;

            /// <summary>
            /// Returns the default key-value pair based of the parent
            /// <typeparamref name="TOperation"/>.
            /// </summary>
            public readonly RadixSortPair<TKey, TValue> DefaultValue
            {
                [MethodImpl(MethodImplOptions.AggressiveInlining)]
                get => new RadixSortPair<TKey, TValue>(
                    GetOperation().DefaultValue,
                    default);
            }

            /// <summary>
            /// Extracts the bits from the key part of the given radix-sort pair using
            /// the parent <typeparamref name="TOperation"/>.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly int ExtractRadixBits(
                RadixSortPair<TKey, TValue> value,
                int shift,
                int bitMask) =>
                GetOperation().ExtractRadixBits(value.Key, shift, bitMask);
        }

        #endregion

        #region RadixSort Implementation

        private static readonly MethodInfo CPURadixSortKernel1Method =
            typeof(RadixSortExtensions).GetMethod(
                nameof(CPURadixSortKernel1),
                BindingFlags.NonPublic | BindingFlags.Static)
            .ThrowIfNull();

        private static readonly MethodInfo CPURadixSortKernel2Method =
            typeof(RadixSortExtensions).GetMethod(
                nameof(CPURadixSortKernel2),
                BindingFlags.NonPublic | BindingFlags.Static)
            .ThrowIfNull();

        /// <summary>
        /// Represents a single specialization.
        /// </summary>
        internal interface IRadixSortSpecialization
        {
            /// <summary>
            /// Returns the associated constant unroll factor.
            /// </summary>
            int UnrollFactor { get; }

            /// <summary>
            /// Returns the number of bits to increment for the
            /// next radix-sort iteration.
            /// </summary>
            int BitIncrement { get; }
        }

        /// <summary>
        /// Combines the given key and values (given by the sequencer) into a merged
        /// buffer consisting of <see cref="RadixSortPair{TKey, TValue}"/> instances.
        /// </summary>
        internal static void GatherRadixSortPairsKernel<
            TKey,
            TKeyStride,
            TValue,
            TSequencer>(
            Index1D index,
            ArrayView1D<TKey, TKeyStride> keys,
            TSequencer sequencer,
            ArrayView<RadixSortPair<TKey, TValue>> target)
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TSequencer : struct, ISequencer<TValue>
        {
            target[index] = new RadixSortPair<TKey, TValue>(
                keys[index],
                sequencer.ComputeSequenceElement(index));
        }

        /// <summary>
        /// Scatters views of <see cref="RadixSortPair{TKey, TValue}"/> instances into
        /// distinct key and value views.
        /// </summary>
        internal static void ScatterRadixSortPairsKernel<
            TKey,
            TKeyStride,
            TValue,
            TValueStride>(
            Index1D index,
            ArrayView<RadixSortPair<TKey, TValue>> source,
            ArrayView1D<TKey, TKeyStride> keys,
            ArrayView1D<TValue, TValueStride> values)
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
        {
            var pair = source[index];
            keys[index] = pair.Key;
            values[index] = pair.Value;
        }

        /// <summary>
        /// The number of bits that a pass sorts by (not on the CPU accelerator).
        /// </summary>
        private const int BitsPerPass = 8;

        /// <summary>
        /// The number of kinds of elements that a pass tells apart.
        /// </summary>
        private const int NumKinds = 1 << BitsPerPass;

        /// <summary>
        /// From this number of elements on, each pass is submitted on its own.
        /// </summary>
        private const int MinLengthOfSubmittedPasses = 1 << 19;

        /// <summary>
        /// The number of elements each thread sorts at a time. A group counts and moves its
        /// elements with barriers and scans over its threads, which cost the same for one
        /// element per thread and for four.
        /// </summary>
        private const int ElementsPerThread = 4;

        /// <summary>
        /// The largest number of threads of a group: with four elements each, 10 bits hold
        /// the number of elements before a thread (<see cref="RadixCounters"/>).
        /// </summary>
        private const int MaxThreadsPerGroup = 256;

        /// <summary>
        /// Returns the number of threads per group of the sort's kernels.
        /// </summary>
        private static int GetSortGroupDim(Accelerator accelerator) =>
            Math.Min(accelerator.MaxNumThreadsPerGroup, MaxThreadsPerGroup);

        /// <summary>
        /// The largest number of blocks a group sorts one after the other with one set of
        /// counters. There are 256 counters, so one set for each block of 1,024 elements
        /// would be a quarter of the elements' memory traffic again.
        /// </summary>
        private const int MaxBlocksPerGroup = 4;

        /// <summary>
        /// Divides the elements among groups.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="length">The number of elements to sort.</param>
        /// <returns>
        /// The number of groups to launch, the number of threads in each, the number of
        /// virtual groups (the launched ones work on several portions, one after the other),
        /// and the number of blocks in the portion of a virtual group.
        /// </returns>
        private static (int GridDim, int GroupDim, int NumGroups, int NumBlocks)
            GetSortExtent(Accelerator accelerator, int length)
        {
            int groupDim = GetSortGroupDim(accelerator);
            int maxGridDim = Math.Max(accelerator.MaxNumThreads / groupDim, 1);
            int blockLength = groupDim * ElementsPerThread;
            // Several blocks for a group only when there is work for all groups anyway
            int numBlocks = Math.Clamp(
                XMath.DivRoundUp(length, blockLength) / maxGridDim,
                1,
                Math.Max(MaxBlocksPerGroup, MaxBlocksPerGroup * MaxThreadsPerGroup / groupDim));
            int numGroups = XMath.DivRoundUp(length, blockLength * numBlocks);
            // The indices of the last group have to fit
            IndexTypeExtensions.AssertIntIndexRange(
                (long)numGroups * blockLength * numBlocks);
            return (Math.Min(numGroups, maxGridDim), groupDim, numGroups, numBlocks);
        }

        /// <summary>
        /// Returns the largest number of virtual groups for a number of elements and for all
        /// smaller ones. A group takes one block until there are two for each group that
        /// runs at the same time, so fewer elements can need more groups.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="length">The largest number of elements to sort.</param>
        private static int GetMaxNumSortGroups(Accelerator accelerator, int length)
        {
            int groupDim = GetSortGroupDim(accelerator);
            int maxGridDim = Math.Max(accelerator.MaxNumThreads / groupDim, 1);
            return Math.Max(
                GetSortExtent(accelerator, length).NumGroups,
                Math.Min(
                    XMath.DivRoundUp(length, groupDim * ElementsPerThread),
                    2 * maxGridDim - 1));
        }

        /// <summary>
        /// Counts the elements of each kind in each group.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The stride of all elements.</typeparam>
        /// <typeparam name="TOperation">The radix-sort operation.</typeparam>
        /// <param name="input">The elements to sort.</param>
        /// <param name="counter">
        /// The number of elements of each kind in each group: all groups of the first kind,
        /// then those of the second one.
        /// </param>
        /// <param name="numGroups">The number of virtually launched groups.</param>
        /// <param name="numBlocks">The number of blocks of a virtual group.</param>
        /// <param name="shift">The first bit of the pass.</param>
        /// <param name="numBits">The number of bits of the pass.</param>
        internal static void RadixSortCountKernel<T, TStride, TOperation>(
            ArrayView1D<T, TStride> input,
            ArrayView<int> counter,
            int numGroups,
            int numBlocks,
            int shift,
            int numBits)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TOperation : struct, IRadixSortOperation<T>
        {
            var counts = SharedMemory.Allocate<int>(NumKinds);

            int blockLength = Group.DimX * ElementsPerThread;
            int bitMask = (1 << numBits) - 1;
            for (
                int gridIdx = Grid.IdxX;
                gridIdx < numGroups;
                gridIdx += Grid.DimX)
            {
                for (int j = Group.IdxX; j < NumKinds; j += Group.DimX)
                    counts[j] = 0;
                Group.Barrier();

                for (int block = 0; block < numBlocks; ++block)
                {
                    int first = (gridIdx * numBlocks + block) * blockLength +
                        Group.IdxX * ElementsPerThread;
                    for (int i = first; i < first + ElementsPerThread; ++i)
                    {
                        if (i < input.IntExtent.X)
                        {
                            TOperation operation = default;
                            int kind =
                                operation.ExtractRadixBits(input[i], shift, bitMask);
                            Atomic.Add(ref counts[kind], 1);
                        }
                    }
                }
                Group.Barrier();

                for (int j = Group.IdxX; j < NumKinds; j += Group.DimX)
                    counter[j * numGroups + gridIdx] = counts[j];
                Group.Barrier();
            }
        }

        /// <summary>
        /// Moves all elements to their places. Each group sorts a block of its elements by
        /// the bits of the pass first: elements of a kind then lie next to each other in
        /// the block and in the output.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TInputStride">The stride of the input view.</typeparam>
        /// <typeparam name="TOutputStride">The stride of the output view.</typeparam>
        /// <typeparam name="TOperation">The radix-sort operation.</typeparam>
        /// <param name="input">The elements to sort.</param>
        /// <param name="output">The output view to use.</param>
        /// <param name="counter">The inclusive scan of the counters.</param>
        /// <param name="blockLength">The number of elements a group sorts at a time.</param>
        /// <param name="numGroups">The number of virtually launched groups.</param>
        /// <param name="numBlocks">The number of blocks of a virtual group.</param>
        /// <param name="shift">The first bit of the pass.</param>
        /// <param name="numBits">The number of bits of the pass.</param>
        internal static void RadixSortScatterKernel<
            T,
            TInputStride,
            TOutputStride,
            TOperation>(
            ArrayView1D<T, TInputStride> input,
            ArrayView1D<T, TOutputStride> output,
            ArrayView<int> counter,
            SpecializedValue<int> blockLength,
            int numGroups,
            int numBlocks,
            int shift,
            int numBits)
            where T : unmanaged
            where TInputStride : struct, IStride1D
            where TOutputStride : struct, IStride1D
            where TOperation : struct, IRadixSortOperation<T>
        {
            // Only the kinds and the first places of the elements are sorted in the group,
            // so that elements of any size fit
            var sorted = SharedMemory.Allocate<int>(blockLength);
            var places = SharedMemory.Allocate<int>(4);
            var starts = SharedMemory.Allocate<int>(NumKinds);
            var moves = SharedMemory.Allocate<int>(NumKinds);
            int place = Group.IdxX * ElementsPerThread;
            int bitMask = (1 << numBits) - 1;

            for (
                int gridIdx = Grid.IdxX;
                gridIdx < numGroups;
                gridIdx += Grid.DimX)
            {
                // Where the next element of each kind goes
                for (int j = Group.IdxX; j < NumKinds; j += Group.DimX)
                    starts[j] = GetExclusiveCount(j * numGroups + gridIdx, counter);

                for (int block = 0; block < numBlocks; ++block)
                {
                    int offset = (gridIdx * numBlocks + block) * blockLength;
                    Entries entries;
                    entries.First = GetEntry<T, TInputStride, TOperation>(
                        input, offset, place, shift, bitMask);
                    entries.Second = GetEntry<T, TInputStride, TOperation>(
                        input, offset, place + 1, shift, bitMask);
                    entries.Third = GetEntry<T, TInputStride, TOperation>(
                        input, offset, place + 2, shift, bitMask);
                    entries.Fourth = GetEntry<T, TInputStride, TOperation>(
                        input, offset, place + 3, shift, bitMask);

                    // Once at least: a pass without bits copies, and needs the entries, too
                    int sortedBits = 0;
                    do
                    {
                        entries = SortByTwoBits(sorted, places, entries, sortedBits);
                        sortedBits += 2;
                    }
                    while (sortedBits < numBits);

                    int first = entries.First & (NumKinds - 1);
                    int second = entries.Second & (NumKinds - 1);
                    int third = entries.Third & (NumKinds - 1);
                    int fourth = entries.Fourth & (NumKinds - 1);
                    int previous = place < 1
                        ? -1
                        : sorted[IntrinsicMath.Max(place - 1, 0)] & (NumKinds - 1);
                    int next = place + ElementsPerThread >= blockLength
                        ? -1
                        : sorted[IntrinsicMath.Min(
                            place + ElementsPerThread,
                            blockLength - 1)] & (NumKinds - 1);

                    // The first element of a kind notes for the group how far they all move
                    if (first != previous)
                        moves[first] = starts[first] - place;
                    if (second != first)
                        moves[second] = starts[second] - (place + 1);
                    if (third != second)
                        moves[third] = starts[third] - (place + 2);
                    if (fourth != third)
                        moves[fourth] = starts[fourth] - (place + 3);
                    Group.Barrier();

                    Move(input, output, moves[first], entries.First, place, offset);
                    Move(input, output, moves[second], entries.Second, place + 1, offset);
                    Move(input, output, moves[third], entries.Third, place + 2, offset);
                    Move(input, output, moves[fourth], entries.Fourth, place + 3, offset);

                    // The last one notes where those of the next block go
                    if (first != second)
                        starts[first] = moves[first] + place + 1;
                    if (second != third)
                        starts[second] = moves[second] + place + 2;
                    if (third != fourth)
                        starts[third] = moves[third] + place + 3;
                    if (fourth != next)
                        starts[fourth] = moves[fourth] + place + 4;
                    Group.Barrier();
                }
            }
        }

        /// <summary>
        /// The entries of the four elements of a thread: the kind of the element in the low
        /// bits, and its first place in the group.
        /// </summary>
        private struct Entries
        {
            public int First;
            public int Second;
            public int Third;
            public int Fourth;
        }

        /// <summary>
        /// Returns the entry of an element.
        /// </summary>
        /// <param name="input">The elements to sort.</param>
        /// <param name="offset">The index of the first element of the block.</param>
        /// <param name="place">The place of the element in the block.</param>
        /// <param name="shift">The first bit of the pass.</param>
        /// <param name="bitMask">The bits of the pass.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int GetEntry<T, TStride, TOperation>(
            ArrayView1D<T, TStride> input,
            int offset,
            int place,
            int shift,
            int bitMask)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TOperation : struct, IRadixSortOperation<T>
        {
            // Places behind the last element have the last kind: they stay behind it
            int kind = NumKinds - 1;
            if (offset + place < input.IntExtent.X)
            {
                TOperation operation = default;
                kind = operation.ExtractRadixBits(input[offset + place], shift, bitMask);
            }
            return kind | (place << BitsPerPass);
        }

        /// <summary>
        /// Moves an element to its place in the output.
        /// </summary>
        /// <param name="input">The elements to sort.</param>
        /// <param name="output">The output view.</param>
        /// <param name="distance">How far the elements of its kind move.</param>
        /// <param name="entry">The entry at this place.</param>
        /// <param name="place">The place in the group.</param>
        /// <param name="offset">The index of the first element of the block.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Move<T, TInputStride, TOutputStride>(
            ArrayView1D<T, TInputStride> input,
            ArrayView1D<T, TOutputStride> output,
            int distance,
            int entry,
            int place,
            int offset)
            where T : unmanaged
            where TInputStride : struct, IStride1D
            where TOutputStride : struct, IStride1D
        {
            // There are as many elements in the first places as before
            if (offset + place < input.IntExtent.X)
                output[distance + place] = input[offset + (entry >> BitsPerPass)];
        }

        /// <summary>
        /// Sorts the entries of a group by two of their bits. The order of entries with the
        /// same bits stays.
        /// </summary>
        /// <param name="sorted">Receives the sorted entries (shared memory).</param>
        /// <param name="starts">Working memory for four values (shared memory).</param>
        /// <param name="entries">The entries of this thread.</param>
        /// <param name="shift">The first of the two bits.</param>
        /// <returns>The entries that belong to the places of this thread.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Entries SortByTwoBits(
            ArrayView<int> sorted,
            ArrayView<int> starts,
            Entries entries,
            int shift)
        {
            int place = Group.IdxX * ElementsPerThread;
            int first = (entries.First >> shift) & 3;
            int second = (entries.Second >> shift) & 3;
            int third = (entries.Third >> shift) & 3;
            int fourth = (entries.Fourth >> shift) & 3;

            // The elements before each of the four
            int ofFirst = RadixCounters.One(first);
            int ofSecond = RadixCounters.One(second);
            int ofThird = RadixCounters.One(third);
            int beforeFirst = GroupExtensions.ExclusiveScan<int, AddInt32>(
                ofFirst + ofSecond + ofThird + RadixCounters.One(fourth));
            int beforeSecond = beforeFirst + ofFirst;
            int beforeThird = beforeSecond + ofSecond;
            int beforeFourth = beforeThird + ofThird;

            if (Group.IdxX == Group.DimX - 1)
            {
                int start = 0;
                for (int j = 0; j < 4; ++j)
                {
                    starts[j] = start;
                    start += RadixCounters.Get(beforeFourth, j, place + 3) +
                        Utilities.Select(j == fourth, 1, 0);
                }
            }
            Group.Barrier();

            sorted[starts[first] + RadixCounters.Get(beforeFirst, first, place)] =
                entries.First;
            sorted[starts[second] + RadixCounters.Get(beforeSecond, second, place + 1)] =
                entries.Second;
            sorted[starts[third] + RadixCounters.Get(beforeThird, third, place + 2)] =
                entries.Third;
            sorted[starts[fourth] + RadixCounters.Get(beforeFourth, fourth, place + 3)] =
                entries.Fourth;
            Group.Barrier();

            entries.First = sorted[place];
            entries.Second = sorted[place + 1];
            entries.Third = sorted[place + 2];
            entries.Fourth = sorted[place + 3];
            return entries;
        }

        /// <summary>
        /// The numbers of elements of the four kinds (by two bits) before a place in the
        /// group, in one integer: 10 bits for each of the first three. Each place before it
        /// has an element of one of the four kinds, so the fourth number follows from them.
        /// One scan of the group counts all of them.
        /// </summary>
        private static class RadixCounters
        {
            /// <summary>
            /// Returns the numbers for a single element.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int One(int bits) =>
                Utilities.Select(bits < 3, 1 << (10 * bits), 0);

            /// <summary>
            /// Returns the number of elements of the given kind before a place.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int Get(int counters, int bits, int place)
            {
                int zeros = counters & 1023;
                int ones = (counters >> 10) & 1023;
                int twos = counters >> 20;
                int result = place - zeros - ones - twos;
                result = Utilities.Select(bits == 2, twos, result);
                result = Utilities.Select(bits == 1, ones, result);
                return Utilities.Select(bits == 0, zeros, result);
            }
        }

        /// <summary>
        /// Performs the first radix-sort pass on the CPU.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The stride of the input view.</typeparam>
        /// <typeparam name="TOperation">The radix-sort operation.</typeparam>
        /// <typeparam name="TSpecialization">The specialization type.</typeparam>
        /// <param name="input">The input view to use.</param>
        /// <param name="output">The input view to use.</param>
        /// <param name="counter">The global counter view.</param>
        /// <param name="numGroups">The number of virtually launched groups.</param>
        /// <param name="numIterationsPerGroup">
        /// The number of iterations per group.
        /// </param>
        /// <param name="shift">The bit shift to use.</param>
        internal static void CPURadixSortKernel1<
            T,
            TStride,
            TOperation,
            TSpecialization>(
            ArrayView1D<T, TStride> input,
            ArrayView<T> output,
            ArrayView<int> counter,
            int numGroups,
            int numIterationsPerGroup,
            int shift)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TOperation : struct, IRadixSortOperation<T>
            where TSpecialization : struct, IRadixSortSpecialization
        {
            TSpecialization specialization = default;
            var scanMemory = SharedMemory.Allocate<int>(specialization.UnrollFactor);
            var addMemory = SharedMemory.Allocate<int>(specialization.UnrollFactor);

            for (int j = 0; j < specialization.UnrollFactor; ++j)
            {
                scanMemory[j] = 0;
                addMemory[j] = 0;
            }

            var tileInfo = new TileInfo(input.IntExtent.X, numIterationsPerGroup);

            // Compute local segment information
            for (Index1D i = tileInfo.StartIndex; i < tileInfo.MaxLength; ++i)
            {
                // Read value from global memory
                TOperation operation = default;
                T value = input[i];
                var bits = operation.ExtractRadixBits(
                    value,
                    shift,
                    specialization.UnrollFactor - 1);
                ++scanMemory[bits];
            }

            // Store global counter
            for (int j = 0; j < specialization.UnrollFactor; ++j)
                counter[numGroups * j + Grid.IdxX] = scanMemory[j];

            int scanned = 0;
            int previous = scanMemory[0];
            for (int j = 1; j < specialization.UnrollFactor; ++j)
            {
                scanned += previous;
                previous = scanMemory[j];
                scanMemory[j] = scanned;
            }
            scanMemory[0] = 0;

            // Pre-sort the current value into the corresponding segment
            for (Index1D i = tileInfo.StartIndex; i < tileInfo.MaxLength; ++i)
            {
                // Read value from global memory
                TOperation operation = default;
                T value = input[i];
                var bits = operation.ExtractRadixBits(
                    value,
                    shift,
                    specialization.UnrollFactor - 1);

                Index1D pos = tileInfo.StartIndex;
                pos += addMemory[bits]++;
                pos += scanMemory[bits];
                output[pos] = value;
            }
        }

        /// <summary>
        /// Resolves the exclusive scan-value from the given counter view.
        /// </summary>
        /// <param name="index">The current index.</param>
        /// <param name="counter">The counter view.</param>
        /// <returns>The exclusive sum.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int GetExclusiveCount(Index1D index, ArrayView<int> counter)
        {
            // Clamp to avoid OOB: WGSL select() evaluates both arms unconditionally
            // after IfConversion, so counter[index-1] executes even when index==0.
            int idx = (int)index - 1;
            if (idx < 0) idx = 0;
            return index < Index1D.One ? 0 : counter[idx];
        }

        /// <summary>
        /// Performs the second radix-sort pass.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The stride of the output view.</typeparam>
        /// <typeparam name="TOperation">The radix-sort operation.</typeparam>
        /// <typeparam name="TSpecialization">The specialization type.</typeparam>
        /// <param name="input">The input view to use.</param>
        /// <param name="output">The output view to use.</param>
        /// <param name="counter">The global counter view.</param>
        /// <param name="numGroups">The number of virtually launched groups.</param>
        /// <param name="numIterationsPerGroup">
        /// The number of iterations per group.
        /// </param>
        /// <param name="shift">The bit shift to use.</param>
        internal static void CPURadixSortKernel2<
            T,
            TStride,
            TOperation,
            TSpecialization>(
            ArrayView<T> input,
            ArrayView1D<T, TStride> output,
            ArrayView<int> counter,
            int numGroups,
            int numIterationsPerGroup,
            int shift)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TOperation : struct, IRadixSortOperation<T>
            where TSpecialization : struct, IRadixSortSpecialization
        {
            TSpecialization specialization = default;
            var tileInfo = new TileInfo(input.IntExtent.X, numIterationsPerGroup);

            for (Index1D i = tileInfo.StartIndex; i < tileInfo.MaxLength; ++i)
            {
                // Read value from global memory
                TOperation operation = default;
                T value = input[i];

                var bits = operation.ExtractRadixBits(
                    value,
                    shift,
                    specialization.UnrollFactor - 1);

                int offset = 0;
                int pos = GetExclusiveCount(bits * numGroups + Grid.IdxX, counter) +
                    i - tileInfo.StartIndex;

                // Compute offset
                for (int w = 0; w < bits; ++w)
                {
                    var address = w * numGroups + Grid.IdxX;

                    int baseCounter = counter[address];
                    int negativeOffset = GetExclusiveCount(address, counter);

                    offset += baseCounter - negativeOffset;
                }

                pos -= offset;

                // Move value
                output[pos] = value;
            }
        }

        #endregion

        #region RadixSort Specializations

        /// <summary>
        /// A specialization with unroll factor 4.
        /// </summary>
        readonly struct Specialization4 : IRadixSortSpecialization
        {
            /// <summary cref="IRadixSortSpecialization.UnrollFactor"/>
            public int UnrollFactor => 4;

            /// <summary cref="IRadixSortSpecialization.BitIncrement"/>
            public int BitIncrement => 2;
        }

        #endregion

        #region RadixSort

        /// <summary>
        /// Creates a new radix sort pairs operation that retrieves its values by
        /// calling the given sequencer.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TValueStride">The stride of all values.</typeparam>
        /// <typeparam name="TSequencer">
        /// The sequencer type to generate values.
        /// </typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created radix sort handler.</returns>
        public static RadixSortPairs<TKey, TKeyStride, TValue, TValueStride, TSequencer>
            CreateRadixSortPairs<
            TKey,
            TKeyStride,
            TValue,
            TValueStride,
            TSequencer,
            TRadixSortOperation>(
            this Accelerator accelerator)
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TSequencer : struct, ISequencer<TValue>
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var gatherKernel = accelerator.LoadAutoGroupedKernel<
                Index1D,
                ArrayView1D<TKey, TKeyStride>,
                TSequencer,
                ArrayView<RadixSortPair<TKey, TValue>>>(GatherRadixSortPairsKernel);
            var scatterKernel = accelerator.LoadAutoGroupedKernel<
                Index1D,
                ArrayView<RadixSortPair<TKey, TValue>>,
                ArrayView1D<TKey, TKeyStride>,
                ArrayView1D<TValue, TValueStride>>(ScatterRadixSortPairsKernel);
            var radixSort = CreateRadixSort<
                RadixSortPair<TKey, TValue>,
                Stride1D.Dense,
                RadixSortPairsOperation<TKey, TValue, TRadixSortOperation>>(accelerator);
            return (stream, keys, values, sequencer, tempView) =>
            {
                bool isEmpty = keys.IsEmpty(nameof(keys));
                values.IsEmpty(nameof(values));
                if (keys.Extent.X != values.Extent.X)
                    throw new ArgumentOutOfRangeException(nameof(values));
                if (isEmpty)
                    return;

                // Allocate temp memory
                var viewManager = new TempViewManager(tempView, nameof(tempView));
                var elements = viewManager.Allocate<
                    RadixSortPair<TKey, TValue>>(
                    keys.Extent.X);

                // keys, values => (key, value)s
                gatherKernel(stream, elements.IntLength, keys, sequencer, elements);

                // sort elements
                radixSort(
                    stream,
                    elements,
                    viewManager.TempView.SubView(viewManager.NumInts));

                // (key, value)s => keys, values
                scatterKernel(stream, elements.IntLength, elements, keys, values);
            };
        }

        /// <summary>
        /// Creates a new radix sort pairs operation that uses a values source view.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TKeyStride">The stride of all keys.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TValueStride">The stride of all values.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created radix sort handler.</returns>
        public static RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>
            CreateRadixSortPairs<
            TKey,
            TKeyStride,
            TValue,
            TValueStride,
            TRadixSortOperation>(
            this Accelerator accelerator)
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            // bf16-KEY pairs on WebGPU sort NATIVELY (fall through to the generic specialized pairs
            // radix kernel below). The former f32-widen workaround was removed: the real bug was a
            // sub-word view.Length emitting arrayLength() (word count) instead of the element count,
            // now fixed in the WGSL codegen. See the keys-only note above.

            // WebGL: gather-only transform feedback. Sort the pairs by SCATTER (the struct-packed
            // gather/scatter pairs path needs a multi-field scatter). Compute each element's stable
            // 1-bit-split destination from the keys, then scatter BOTH keys and values by that dest.
            // Handles 4-byte (int/uint/float -> R32I/R32UI/R32F) AND 8-byte (long/double, i64/f64
            // emulated as two uint texels -> componentsPerElement=2) key/value types. Packed Half is
            // sub-word and needs the unpacked-f32 working representation (handled below).
            //
            // Half KEY (+ any 4/8-byte non-Half value): sort the keys via the unpacked f32 representation
            // while scattering the values with the generic int/float/uint program. Bound by reflection
            // (this method is generic on TKey, so T == Half can't bind the IRadixSortOperation<Half>
            // constraint statically). A Half VALUE is not yet supported (no consuming test); it falls
            // through to the generic CPU/default path.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderHalfKey &&
                typeof(TKey) == typeof(Half) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TValue) != typeof(Half))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortPairsHalfKey),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(
                        typeof(TKeyStride), typeof(TValue), typeof(TValueStride),
                        typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProviderHalfKey })!;
                return (RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>)handler;
            }

            // bf16 KEY (+ any 4/8-byte non-bf16 value): same sub-word unpacked-f32 path as Half.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderBF16Key &&
                typeof(TKey) == typeof(BFloat16) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TValue) != typeof(BFloat16))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortPairsBFloat16Key),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(
                        typeof(TKeyStride), typeof(TValue), typeof(TValueStride),
                        typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProviderBF16Key })!;
                return (RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>)handler;
            }

            // Float8E4M3 KEY (+ any 4/8-byte non-FP8 value): same sub-word unpacked-f32 path.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderE4M3Key &&
                typeof(TKey) == typeof(Float8E4M3) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TValue) != typeof(Float8E4M3))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortPairsFloat8E4M3Key),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(
                        typeof(TKeyStride), typeof(TValue), typeof(TValueStride),
                        typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProviderE4M3Key })!;
                return (RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>)handler;
            }

            // Float8E5M2 KEY (+ any 4/8-byte non-FP8 value): same sub-word unpacked-f32 path.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderE5M2Key &&
                typeof(TKey) == typeof(Float8E5M2) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TValue) != typeof(Float8E5M2))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortPairsFloat8E5M2Key),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(
                        typeof(TKeyStride), typeof(TValue), typeof(TValueStride),
                        typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProviderE5M2Key })!;
                return (RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>)handler;
            }

            // Float4E2M1 KEY (+ any 4/8-byte non-FP4 value): same sub-word unpacked-f32 path.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderE2M1Key &&
                typeof(TKey) == typeof(Float4E2M1) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TValue) != typeof(Float4E2M1))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortPairsFloat4E2M1Key),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(
                        typeof(TKeyStride), typeof(TValue), typeof(TValueStride),
                        typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProviderE2M1Key })!;
                return (RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>)handler;
            }

            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProviderPairs &&
                (Interop.SizeOf<TKey>() == 4 || Interop.SizeOf<TKey>() == 8) &&
                (Interop.SizeOf<TValue>() == 4 || Interop.SizeOf<TValue>() == 8) &&
                typeof(TKey) != typeof(Half) && typeof(TValue) != typeof(Half))
                return CreateWebGLScatterRadixSortPairs<
                    TKey, TKeyStride, TValue, TValueStride, TRadixSortOperation>(
                    accelerator, scatterProviderPairs);

            var radixSortPairs = accelerator.CreateRadixSortPairs<
                TKey,
                TKeyStride,
                TValue,
                TValueStride,
                ViewSourceSequencer<TValue, TValueStride>,
                TRadixSortOperation>();
            return (stream, keys, values, tempView) =>
            {
                radixSortPairs(
                    stream,
                    keys,
                    values,
                    new ViewSourceSequencer<TValue, TValueStride>(values),
                    tempView);
            };
        }

        /// <summary>
        /// Creates a new radix sort operation.
        /// </summary>
        /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TStride">The stride of all values.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created radix sort handler.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = global::ILGPU.Util.TrimmingAnnotations.UnconstrainedGeneric)]
        public static RadixSort<T, TStride> CreateRadixSort<
            T,
            TStride,
            TRadixSortOperation>(
            this Accelerator accelerator)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            var initializer = accelerator.CreateInitializer<int, Stride1D.Dense>();
            var inclusiveScan = accelerator.CreateScan<
                int,
                Stride1D.Dense,
                Stride1D.Dense,
                AddInt32>(ScanKind.Inclusive);

            var specializationType = typeof(Specialization4);
            var specialization = new Specialization4();

            TRadixSortOperation sortOperation = default;
            if (sortOperation.NumBits < 1 ||
                sortOperation.NumBits % (specialization.BitIncrement * 2) != 0)
            {
                throw new NotSupportedException(
                    ErrorMessages.NotSupportedNumberOfRadixSortBits);
            }

            // bf16 on WebGPU sorts NATIVELY (falls through to the generic specialized radix kernel
            // below, like Half). An earlier f32-widen workaround existed here under the WRONG belief
            // that Tint/Dawn miscompiled the bf16 ordering transform; the real bug was that
            // view.Length on a packed sub-word (bf16) buffer was emitted as a bare arrayLength()
            // (the WORD count, half the element count), so the native sort processed only half its
            // keys. Fixed in the WGSL codegen (sub-word view.Length now multiplies by elements-per-
            // word), so the native path is correct and the widen workaround is removed.

            // WebGL: transform feedback is gather-only — no in-kernel scatter and limited loop
            // codegen (a gather + in-kernel binary search hangs the GL context). Use the backend's
            // render-points-to-texture SCATTER primitive (IScatterProvider): per bit, extract the bit,
            // exclusive-scan the flags, compute each element's stable 1-bit-split destination
            // element-wise, then SCATTER. No in-kernel loop, no shared memory.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL &&
                accelerator is IScatterProvider scatterProvider)
            {
                // Half is sub-word (2-per-texel packed) - the whole-texel scatter can't move an
                // individual Half, so it sorts via an unpacked f32 working representation. Bound by
                // reflection: this method is generic on T, so the compiler can't see T == Half to bind
                // the IRadixSortOperation<Half> constraint statically (the runtime type always satisfies
                // it). Called once per handler creation, not per dispatch.
                return CreateWebGLScatterRadixSortDispatch<
                    T, TStride, TRadixSortOperation>(accelerator, scatterProvider);
            }

            if (accelerator.AcceleratorType == AcceleratorType.CPU)
            {
                var pass1Kernel = accelerator.LoadKernel<CPUPass1KernelDelegate<T,
                    TStride>>(CPURadixSortKernel1Method.MakeGenericMethod(
                    typeof(T), typeof(TStride), typeof(TRadixSortOperation),
                    specializationType));
                var pass2Kernel = accelerator.LoadKernel<CPUPass2KernelDelegate<T,
                    TStride>>(CPURadixSortKernel2Method.MakeGenericMethod(
                    typeof(T), typeof(TStride), typeof(TRadixSortOperation),
                    specializationType));

                return (stream, input, tempView) =>
                {
                    if (input.IsEmpty(nameof(input)))
                        return;
                    if (input.Extent.X > int.MaxValue)
                    {
                        throw new NotSupportedException(
                            ErrorMessages.NotSupportedArrayView64);
                    }

                    var (gridDim, groupDim) = (accelerator.MaxNumThreads, 1);
                    int numVirtualGroups = gridDim;
                    long numIterationsPerGroupLong =
                        XMath.DivRoundUp(input.Extent.X, gridDim);
                    IndexTypeExtensions.AssertIntIndexRange(numIterationsPerGroupLong);
                    int numIterationsPerGroup = (int)numIterationsPerGroupLong;

                    VerifyArguments<T, TStride, TRadixSortOperation>(
                        accelerator,
                        input,
                        tempView,
                        specialization.UnrollFactor,
                        numVirtualGroups,
                        out var counterView,
                        out var counterView2,
                        out var tempScanView,
                        out var tempOutputView);

                    TRadixSortOperation radixSortOperation = default;
                    for (
                        int bitIdx = 0;
                        bitIdx < radixSortOperation.NumBits;
                        bitIdx += specialization.BitIncrement)
                    {
                        // Write to the temp output view
                        initializer(stream, counterView, 0);
                        pass1Kernel(
                            stream,
                            (gridDim, groupDim),
                            input,
                            tempOutputView,
                            counterView,
                            numVirtualGroups,
                            numIterationsPerGroup,
                            bitIdx);

                        inclusiveScan(
                            stream,
                            counterView,
                            counterView2,
                            tempScanView);
                        pass2Kernel(
                            stream,
                            (gridDim, groupDim),
                            tempOutputView,
                            input,
                            counterView2,
                            numVirtualGroups,
                            numIterationsPerGroup,
                            bitIdx);
                    }
                };
            }
            else
            {
                // WebGPU/Wasm need explicit KernelSpecialization to bake the correct
                // workgroup size into compiled code, enabling static SharedMemory
                // allocations (SpecializedValue<int> becomes a compile-time constant).
                var radixSpec = (accelerator.AcceleratorType == AcceleratorType.WebGPU
                    || accelerator.AcceleratorType == AcceleratorType.Wasm)
                    ? new KernelSpecialization(GetSortGroupDim(accelerator), null)
                    : KernelSpecialization.Empty;

                // Load specialized versions for dense and strided views
                var countKernel = accelerator.LoadKernel<
                    ArrayView1D<T, TStride>, ArrayView<int>, int, int, int, int>(
                    RadixSortCountKernel<T, TStride, TRadixSortOperation>,
                    radixSpec);
                var countDenseKernel = accelerator.LoadKernel<
                    ArrayView1D<T, Stride1D.Dense>, ArrayView<int>, int, int, int, int>(
                    RadixSortCountKernel<T, Stride1D.Dense, TRadixSortOperation>,
                    radixSpec);
                var scatterKernel = accelerator.LoadKernel<
                    ArrayView1D<T, TStride>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView<int>, SpecializedValue<int>, int, int, int, int>(
                    RadixSortScatterKernel<T, TStride, Stride1D.Dense, TRadixSortOperation>,
                    radixSpec);
                var scatterDenseKernel = accelerator.LoadKernel<
                    ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, TStride>,
                    ArrayView<int>, SpecializedValue<int>, int, int, int, int>(
                    RadixSortScatterKernel<T, Stride1D.Dense, TStride, TRadixSortOperation>,
                    radixSpec);

                return (stream, input, tempView) =>
                {
                    if (input.IsEmpty(nameof(input)))
                        return;
                    int length = input.IntExtent.X;
                    var (gridDim, groupDim, numGroups, numBlocks) =
                        GetSortExtent(accelerator, length);
                    var blockLength =
                        SpecializedValue.New(groupDim * ElementsPerThread);
                    VerifyArguments<T, TStride, TRadixSortOperation>(
                        accelerator,
                        input,
                        tempView,
                        NumKinds,
                        numGroups,
                        out var counterView,
                        out var counterView2,
                        out var tempScanView,
                        out var tempOutputView);
                    var tempOutput = new ArrayView1D<T, Stride1D.Dense>(
                        tempOutputView,
                        length,
                        default);

                    // The passes go to the working memory and back, so there is an even
                    // number of them: the last one can have no bits left and copies then.
                    int numBits = default(TRadixSortOperation).NumBits;
                    int numPasses = XMath.DivRoundUp(numBits, BitsPerPass);
                    numPasses += numPasses & 1;
                    for (int pass = 0; pass < numPasses; ++pass)
                    {
                        bool isFromInput = (pass & 1) == 0;
                        int bitIdx = pass * BitsPerPass;
                        int numBitsOfPass =
                            Math.Clamp(numBits - bitIdx, 0, BitsPerPass);
                        if (numBitsOfPass < 1)
                            bitIdx = 0;

                        if (isFromInput)
                        {
                            countKernel(
                                stream,
                                (gridDim, groupDim),
                                input,
                                counterView,
                                numGroups,
                                numBlocks,
                                bitIdx,
                                numBitsOfPass);
                        }
                        else
                        {
                            countDenseKernel(
                                stream,
                                (gridDim, groupDim),
                                tempOutput,
                                counterView,
                                numGroups,
                                numBlocks,
                                bitIdx,
                                numBitsOfPass);
                        }

                        inclusiveScan(
                            stream,
                            counterView,
                            counterView2,
                            tempScanView);

                        if (isFromInput)
                        {
                            scatterKernel(
                                stream,
                                (gridDim, groupDim),
                                input,
                                tempOutput,
                                counterView2,
                                blockLength,
                                numGroups,
                                numBlocks,
                                bitIdx,
                                numBitsOfPass);
                        }
                        else
                        {
                            scatterDenseKernel(
                                stream,
                                (gridDim, groupDim),
                                tempOutput,
                                input,
                                counterView2,
                                blockLength,
                                numGroups,
                                numBlocks,
                                bitIdx,
                                numBitsOfPass);
                        }

                        // A long sort must not become one long command buffer: Windows
                        // resets a GPU that works on one for two seconds
                        if (length >= MinLengthOfSubmittedPasses)
                            ScanExtensions.SubmitPass(accelerator, stream);

                        // DIAGNOSTIC: per-pass hook with counter data
                        if (PerPassHook != null)
                        {
                            stream.Synchronize();
                            PerPassHook(bitIdx, counterView);
                        }
                    }
                };
            }
        }

        /// <summary>
        /// Selects the WebGL scatter radix sort builder (Half uses the unpacked-f32 variant;
        /// all other key types use the direct scatter). Used by the sync
        /// <see cref="CreateRadixSort{T, TStride, TRadixSortOperation}(Accelerator)"/> WebGL branch.
        /// </summary>
        private static RadixSort<T, TStride> CreateWebGLScatterRadixSortDispatch<
            T,
            TStride,
            TRadixSortOperation>(
            Accelerator accelerator,
            IScatterProvider scatterProvider)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            // Half is sub-word (2-per-texel packed) — the whole-texel scatter can't move an
            // individual Half, so it sorts via an unpacked f32 working representation. Bound by
            // reflection: this method is generic on T, so the compiler can't see T == Half to bind
            // the IRadixSortOperation<Half> constraint statically (the runtime type always satisfies
            // it). Called once per handler creation, not per dispatch.
            if (typeof(T) == typeof(Half))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortHalf),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(typeof(TStride), typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProvider })!;
                return (RadixSort<T, TStride>)handler;
            }
            // bf16 is also a 2-byte sub-word key — same unpacked-f32 working representation as Half
            // (bf16 is a strict subset of f32, so the widen/narrow round-trip is lossless).
            if (typeof(T) == typeof(BFloat16))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortBFloat16),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(typeof(TStride), typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProvider })!;
                return (RadixSort<T, TStride>)handler;
            }
            // FP8 (E4M3/E5M2) is a 1-byte sub-word key - same unpacked-f32 working
            // representation as Half/bf16 (every FP8 value is a strict subset of f32).
            if (typeof(T) == typeof(Float8E4M3))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortFloat8E4M3),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(typeof(TStride), typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProvider })!;
                return (RadixSort<T, TStride>)handler;
            }
            if (typeof(T) == typeof(Float8E5M2))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortFloat8E5M2),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(typeof(TStride), typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProvider })!;
                return (RadixSort<T, TStride>)handler;
            }
            // FP4 (E2M1FN) is a 1-byte sub-word key (value in the low nibble) - same
            // unpacked-f32 working representation as Half/bf16/FP8 (every one of the 16
            // finite FP4 codes is a strict subset of f32).
            if (typeof(T) == typeof(Float4E2M1))
            {
                var handler = typeof(RadixSortExtensions)
                    .GetMethod(nameof(CreateWebGLScatterRadixSortFloat4E2M1),
                        BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(typeof(TStride), typeof(TRadixSortOperation))
                    .Invoke(null, new object[] { accelerator, scatterProvider })!;
                return (RadixSort<T, TStride>)handler;
            }
            return CreateWebGLScatterRadixSort<T, TStride, TRadixSortOperation>(
                accelerator, scatterProvider);
        }

        #region WebGL scatter-based Radix Sort (stable 1-bit split via IScatterProvider; no in-kernel loop)

        private static void WebGLScatterRadixCopyIn<T, TStride>(
            Index1D index, ArrayView1D<T, TStride> input, ArrayView1D<T, Stride1D.Dense> output)
            where T : unmanaged
            where TStride : struct, IStride1D =>
            output[index.X] = input[index.X];

        private static void WebGLScatterRadixCopyOut<T, TStride>(
            Index1D index, ArrayView1D<T, Stride1D.Dense> input, ArrayView1D<T, TStride> output)
            where T : unmanaged
            where TStride : struct, IStride1D =>
            output[index.X] = input[index.X];

        private static void WebGLScatterRadixExtractBit<T, TRadixSortOperation>(
            Index1D index, ArrayView1D<T, Stride1D.Dense> keys,
            ArrayView1D<int, Stride1D.Dense> flags, int bit)
            where T : unmanaged
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            TRadixSortOperation op = default;
            flags[index.X] = op.ExtractRadixBits(keys[index.X], bit, 1);
        }

        // dest[i] = stable 1-bit-split target: zeros (flag 0) keep their order first, then ones.
        // onePrefix = exclusive scan of flags (# ones before i); totalFalse from the last element.
        // Element-wise (no loop) — sidesteps WebGL's vertex-shader loop-codegen wall.
        private static void WebGLScatterRadixComputeDest(
            Index1D index, ArrayView1D<int, Stride1D.Dense> flags,
            ArrayView1D<int, Stride1D.Dense> onePrefix, ArrayView1D<int, Stride1D.Dense> dest, int n)
        {
            int i = index.X;
            int totalOnes = onePrefix[n - 1] + flags[n - 1];
            int totalFalse = n - totalOnes;
            dest[i] = flags[i] == 0 ? (i - onePrefix[i]) : (totalFalse + onePrefix[i]);
        }

        // Scatter glsl-type for the radix working buffers. MUST match how the WebGL backend represents
        // these buffers in normal kernel dispatches (GLSLKernelFunctionGenerator.GetBufferElementType):
        //   Float32 -> "float" (R32F);  Int32 (int AND uint) -> "int" (R32I);
        //   Int64 (long/ulong) AND Float64 (double) -> "uint" (R32UI), emulated as TWO uint texels.
        // Using the wrong program makes the scatter's sampler read mismatched-format buffers as garbage
        // (this was the uint bug: "uint"/R32UI read R32I keys). Bits are preserved; unsigned/float ORDER
        // comes from ExtractRadixBits. 64-bit types pair with componentsPerElement=2 (see WebGLScatterCpe).
        private static string WebGLScatterValueType<T>() where T : unmanaged =>
            typeof(T) == typeof(float) ? "float"
            : typeof(T) == typeof(double) || typeof(T) == typeof(long) || typeof(T) == typeof(ulong) ? "uint"
            : "int";

        // Texels per element for the scatter: 8-byte i64/f64 are emulated as two 32-bit texels.
        private static int WebGLScatterCpe<T>() where T : unmanaged => Interop.SizeOf<T>() == 8 ? 2 : 1;

        private static RadixSort<T, TStride> CreateWebGLScatterRadixSort<
            T, TStride, TRadixSortOperation>(Accelerator accelerator, IScatterProvider scatter)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            var copyIn = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, TStride>, ArrayView1D<T, Stride1D.Dense>>(
                WebGLScatterRadixCopyIn<T, TStride>);
            var copyOut = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, TStride>>(
                WebGLScatterRadixCopyOut<T, TStride>);
            var extractBit = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(
                WebGLScatterRadixExtractBit<T, TRadixSortOperation>);
            var computeDest = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, int>(WebGLScatterRadixComputeDest);
            var exclusiveScan = accelerator.CreateScan<
                int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Exclusive);

            int numBits = default(TRadixSortOperation).NumBits;
            string valueType = WebGLScatterValueType<T>();

            return (stream, view, temp) =>
            {
                int n = view.IntExtent.X;
                if (n <= 1)
                    return;

                using var keysA = accelerator.Allocate1D<T>(n);
                using var keysB = accelerator.Allocate1D<T>(n);
                using var flags = accelerator.Allocate1D<int>(n);
                using var onePrefix = accelerator.Allocate1D<int>(n);
                using var dest = accelerator.Allocate1D<int>(n);
                using var scanTemp = accelerator.Allocate1D<int>(1); // WebGL scan ignores temp

                copyIn(stream, n, view, keysA.View);

                var src = keysA;
                var dst = keysB;
                for (int bit = 0; bit < numBits; bit++)
                {
                    extractBit(stream, n, src.View, flags.View, bit);
                    exclusiveScan(stream, flags.View, onePrefix.View, scanTemp.View);
                    computeDest(stream, n, flags.View, onePrefix.View, dest.View, n);
                    // dst[dest[i]] = src[i] (GPU-side render-to-texture scatter; stays GPU-resident)
                    scatter.Scatter(dst.View, src.View, dest.View, n, valueType);
                    var tmp = src; src = dst; dst = tmp;
                }

                copyOut(stream, n, src.View, view);
            };
        }

        // Key-value variant: compute the split destination from the KEYS, then scatter both keys and
        // values by that same dest so they stay aligned. 4-byte key+value only (guarded at the call site).
        private static RadixSortPairs<TKey, TKeyStride, TValue, TValueStride>
            CreateWebGLScatterRadixSortPairs<TKey, TKeyStride, TValue, TValueStride, TRadixSortOperation>(
            Accelerator accelerator, IScatterProvider scatter)
            where TKey : unmanaged
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var copyInKeys = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TKey, TKeyStride>, ArrayView1D<TKey, Stride1D.Dense>>(
                WebGLScatterRadixCopyIn<TKey, TKeyStride>);
            var copyOutKeys = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TKey, Stride1D.Dense>, ArrayView1D<TKey, TKeyStride>>(
                WebGLScatterRadixCopyOut<TKey, TKeyStride>);
            var copyInVals = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TValue, TValueStride>, ArrayView1D<TValue, Stride1D.Dense>>(
                WebGLScatterRadixCopyIn<TValue, TValueStride>);
            var copyOutVals = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TValue, Stride1D.Dense>, ArrayView1D<TValue, TValueStride>>(
                WebGLScatterRadixCopyOut<TValue, TValueStride>);
            var extractBit = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TKey, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(
                WebGLScatterRadixExtractBit<TKey, TRadixSortOperation>);
            var computeDest = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, int>(WebGLScatterRadixComputeDest);
            var exclusiveScan = accelerator.CreateScan<
                int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Exclusive);

            int numBits = default(TRadixSortOperation).NumBits;
            string keyType = WebGLScatterValueType<TKey>();
            string valType = WebGLScatterValueType<TValue>();
            int keyCpe = WebGLScatterCpe<TKey>();
            int valCpe = WebGLScatterCpe<TValue>();

            return (stream, keys, values, tempView) =>
            {
                int n = keys.IntExtent.X;
                if (n <= 1)
                    return;

                using var keysA = accelerator.Allocate1D<TKey>(n);
                using var keysB = accelerator.Allocate1D<TKey>(n);
                using var valsA = accelerator.Allocate1D<TValue>(n);
                using var valsB = accelerator.Allocate1D<TValue>(n);
                using var flags = accelerator.Allocate1D<int>(n);
                using var onePrefix = accelerator.Allocate1D<int>(n);
                using var dest = accelerator.Allocate1D<int>(n);
                using var scanTemp = accelerator.Allocate1D<int>(1);

                copyInKeys(stream, n, keys, keysA.View);
                copyInVals(stream, n, values, valsA.View);

                var kSrc = keysA;
                var kDst = keysB;
                var vSrc = valsA;
                var vDst = valsB;
                for (int bit = 0; bit < numBits; bit++)
                {
                    extractBit(stream, n, kSrc.View, flags.View, bit);
                    exclusiveScan(stream, flags.View, onePrefix.View, scanTemp.View);
                    computeDest(stream, n, flags.View, onePrefix.View, dest.View, n);
                    scatter.Scatter(kDst.View, kSrc.View, dest.View, n, keyType, keyCpe);
                    scatter.Scatter(vDst.View, vSrc.View, dest.View, n, valType, valCpe);
                    var kt = kSrc; kSrc = kDst; kDst = kt;
                    var vt = vSrc; vSrc = vDst; vDst = vt;
                }

                copyOutKeys(stream, n, kSrc.View, keys);
                copyOutVals(stream, n, vSrc.View, values);
            };
        }

        // --- Half-key scatter radix (sub-word, needs an unpacked working representation) ---
        // Half is 16-bit and the WebGL backend packs 2 Halves per R32I texel. The render-to-texture
        // scatter writes WHOLE 32-bit texels, so it can't move an individual Half (and the multi-texel
        // `cpe` param only helps the multi-texel 64-bit case, never a SUB-texel value). So sort using an
        // UNPACKED f32 working representation (1 element per R32F texel - the proven "float" scatter path):
        //   - copy-in widens each Half to f32 (lossless: f16 is a strict subset of f32),
        //   - the radix bit is derived by narrowing back to Half and calling the canonical
        //     ExtractRadixBits<Half> (single source of truth; handles negatives via the sign-flip +
        //     ones-complement transform),
        //   - copy-out narrows the sorted f32 back to Half (exact round-trip for any value that began as a
        //     Half). Denormal Halves flush to signed zero on the WebGL Half load - a structural property
        //     of WebGL's f16 emulation shared by every Half op, not specific to the sort.

        private static void WebGLScatterRadixCopyInHalf<TStride>(
            Index1D index, ArrayView1D<Half, TStride> input,
            ArrayView1D<float, Stride1D.Dense> output)
            where TStride : struct, IStride1D =>
            output[index.X] = (float)input[index.X];

        private static void WebGLScatterRadixCopyOutHalf<TStride>(
            Index1D index, ArrayView1D<float, Stride1D.Dense> input,
            ArrayView1D<Half, TStride> output)
            where TStride : struct, IStride1D =>
            output[index.X] = (Half)input[index.X];

        private static void WebGLScatterRadixExtractBitHalf<TRadixSortOperation>(
            Index1D index, ArrayView1D<float, Stride1D.Dense> keys,
            ArrayView1D<int, Stride1D.Dense> flags, int bit)
            where TRadixSortOperation : struct, IRadixSortOperation<Half>
        {
            TRadixSortOperation op = default;
            flags[index.X] = op.ExtractRadixBits((Half)keys[index.X], bit, 1);
        }

        // Keys-only Half sort. Invoked by reflection from CreateRadixSort (the outer method is generic on
        // T; the compiler can't see T == Half, so it can't bind the IRadixSortOperation<Half> constraint
        // statically - the runtime type always satisfies it). Called once per handler, not per dispatch.
        private static RadixSort<Half, TStride> CreateWebGLScatterRadixSortHalf<
            TStride, TRadixSortOperation>(Accelerator accelerator, IScatterProvider scatter)
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<Half>
        {
            var copyIn = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<Half, TStride>, ArrayView1D<float, Stride1D.Dense>>(
                WebGLScatterRadixCopyInHalf<TStride>);
            var copyOut = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<Half, TStride>>(
                WebGLScatterRadixCopyOutHalf<TStride>);
            var extractBit = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(
                WebGLScatterRadixExtractBitHalf<TRadixSortOperation>);
            var computeDest = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, int>(WebGLScatterRadixComputeDest);
            var exclusiveScan = accelerator.CreateScan<
                int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Exclusive);

            int numBits = default(TRadixSortOperation).NumBits; // 16

            return (stream, view, temp) =>
            {
                int n = view.IntExtent.X;
                if (n <= 1)
                    return;

                using var keysA = accelerator.Allocate1D<float>(n);
                using var keysB = accelerator.Allocate1D<float>(n);
                using var flags = accelerator.Allocate1D<int>(n);
                using var onePrefix = accelerator.Allocate1D<int>(n);
                using var dest = accelerator.Allocate1D<int>(n);
                using var scanTemp = accelerator.Allocate1D<int>(1);

                copyIn(stream, n, view, keysA.View);

                var src = keysA;
                var dst = keysB;
                for (int bit = 0; bit < numBits; bit++)
                {
                    extractBit(stream, n, src.View, flags.View, bit);
                    exclusiveScan(stream, flags.View, onePrefix.View, scanTemp.View);
                    computeDest(stream, n, flags.View, onePrefix.View, dest.View, n);
                    scatter.Scatter(dst.View, src.View, dest.View, n, "float");
                    var tmp = src; src = dst; dst = tmp;
                }

                copyOut(stream, n, src.View, view);
            };
        }

        // Half-KEY pairs sort (Half key + any 4/8-byte non-Half value). Keys use the unpacked f32 working
        // representation; values use the same int/float/uint scatter program as the generic pairs path.
        // Invoked by reflection from CreateRadixSortPairs (same constraint-binding reason as above).
        private static RadixSortPairs<Half, TKeyStride, TValue, TValueStride>
            CreateWebGLScatterRadixSortPairsHalfKey<
                TKeyStride, TValue, TValueStride, TRadixSortOperation>(
            Accelerator accelerator, IScatterProvider scatter)
            where TKeyStride : struct, IStride1D
            where TValue : unmanaged
            where TValueStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<Half>
        {
            var copyInKeys = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<Half, TKeyStride>, ArrayView1D<float, Stride1D.Dense>>(
                WebGLScatterRadixCopyInHalf<TKeyStride>);
            var copyOutKeys = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<Half, TKeyStride>>(
                WebGLScatterRadixCopyOutHalf<TKeyStride>);
            var copyInVals = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TValue, TValueStride>, ArrayView1D<TValue, Stride1D.Dense>>(
                WebGLScatterRadixCopyIn<TValue, TValueStride>);
            var copyOutVals = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<TValue, Stride1D.Dense>, ArrayView1D<TValue, TValueStride>>(
                WebGLScatterRadixCopyOut<TValue, TValueStride>);
            var extractBit = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(
                WebGLScatterRadixExtractBitHalf<TRadixSortOperation>);
            var computeDest = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, int>(WebGLScatterRadixComputeDest);
            var exclusiveScan = accelerator.CreateScan<
                int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Exclusive);

            int numBits = default(TRadixSortOperation).NumBits; // 16
            string valType = WebGLScatterValueType<TValue>();
            int valCpe = WebGLScatterCpe<TValue>();

            return (stream, keys, values, tempView) =>
            {
                int n = keys.IntExtent.X;
                if (n <= 1)
                    return;

                using var keysA = accelerator.Allocate1D<float>(n);
                using var keysB = accelerator.Allocate1D<float>(n);
                using var valsA = accelerator.Allocate1D<TValue>(n);
                using var valsB = accelerator.Allocate1D<TValue>(n);
                using var flags = accelerator.Allocate1D<int>(n);
                using var onePrefix = accelerator.Allocate1D<int>(n);
                using var dest = accelerator.Allocate1D<int>(n);
                using var scanTemp = accelerator.Allocate1D<int>(1);

                copyInKeys(stream, n, keys, keysA.View);
                copyInVals(stream, n, values, valsA.View);

                var kSrc = keysA;
                var kDst = keysB;
                var vSrc = valsA;
                var vDst = valsB;
                for (int bit = 0; bit < numBits; bit++)
                {
                    extractBit(stream, n, kSrc.View, flags.View, bit);
                    exclusiveScan(stream, flags.View, onePrefix.View, scanTemp.View);
                    computeDest(stream, n, flags.View, onePrefix.View, dest.View, n);
                    scatter.Scatter(kDst.View, kSrc.View, dest.View, n, "float", 1);
                    scatter.Scatter(vDst.View, vSrc.View, dest.View, n, valType, valCpe);
                    var kt = kSrc; kSrc = kDst; kDst = kt;
                    var vt = vSrc; vSrc = vDst; vDst = vt;
                }

                copyOutKeys(stream, n, kSrc.View, keys);
                copyOutVals(stream, n, vSrc.View, values);
            };
        }

        #endregion

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void VerifyArguments<T, TStride, TRadixSortOperation>(
            Accelerator accelerator,
            ArrayView1D<T, TStride> input,
            ArrayView<int> tempView,
            int unrollFactor,
            int numVirtualGroups,
            out ArrayView<int> counterView,
            out ArrayView<int> counterView2,
            out ArrayView<int> tempScanView,
            out ArrayView<T> tempOutputView)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            if (!input.IsValid)
                throw new ArgumentNullException(nameof(input));

            var viewManager = new TempViewManager(tempView, nameof(tempView));

            int counterOffset = numVirtualGroups * unrollFactor;
            long tempScanMemorySize =
                accelerator.ComputeScanTempStorageSize<int>(counterOffset);

            tempOutputView = viewManager.Allocate<T>(input.Extent.X);
            counterView = viewManager.Allocate<int>(counterOffset);
            counterView2 = viewManager.Allocate<int>(counterOffset);
            tempScanView = viewManager.Allocate<int>(tempScanMemorySize);
        }

        /// <summary>
        /// Creates a new specialized radix-sort provider that has its own cache.
        /// Note that the resulting provider has to be disposed manually.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="tempStorageSize">
        /// The number of 32bit integers to use as a temp storage.
        /// </param>
        /// <returns>The created provider.</returns>
        public static RadixSortProvider CreateRadixSortProvider(
            this Accelerator accelerator,
            Index1D tempStorageSize) =>
            tempStorageSize < 1
            ? throw new ArgumentOutOfRangeException(nameof(tempStorageSize))
            : new RadixSortProvider(accelerator, tempStorageSize);

        /// <summary>
        /// Allocates a temporary memory view.
        /// </summary>
        /// <typeparam name="T">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">The expected maximum data length to sort.</param>
        /// <returns>The allocated temporary view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static RadixSortProvider CreateRadixSortProvider<T, TRadixSortOperation>(
            this Accelerator accelerator,
            Index1D dataLength)
            where T : unmanaged
            where TRadixSortOperation : struct, IRadixSortOperation<T>
        {
            var tempSize = accelerator.ComputeRadixSortTempStorageSize<
                T,
                TRadixSortOperation>(dataLength);
            return CreateRadixSortProvider(accelerator, tempSize);
        }

        /// <summary>
        /// Allocates a temporary memory view.
        /// </summary>
        /// <typeparam name="TKey">The underlying type of the sort operation.</typeparam>
        /// <typeparam name="TValue">The value type of each element.</typeparam>
        /// <typeparam name="TRadixSortOperation">
        /// The type of the radix-sort operation.
        /// </typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="dataLength">
        /// The expected maximum data length to sort (number of keys).
        /// </param>
        /// <returns>The allocated temporary view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static RadixSortProvider CreateRadixSortProvider<
            TKey,
            TValue,
            TRadixSortOperation>(
            this Accelerator accelerator,
            Index1D dataLength)
            where TKey : unmanaged
            where TValue : unmanaged
            where TRadixSortOperation : struct, IRadixSortOperation<TKey>
        {
            var tempSize = accelerator.ComputeRadixSortPairsTempStorageSize<
                TKey,
                TValue,
                TRadixSortOperation>(dataLength);
            return CreateRadixSortProvider(accelerator, tempSize);
        }

        #endregion
    }
}
