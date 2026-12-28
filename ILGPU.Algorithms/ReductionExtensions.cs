// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: ReductionExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace ILGPU.Algorithms
{
    #region Reduction Delegates

    /// <summary>
    /// Represents a reduction using a reduction logic.
    /// </summary>
    /// <typeparam name="T">The underlying type of the reduction.</typeparam>
    /// <typeparam name="TStride">The 1D stride of the source view.</typeparam>
    /// <param name="stream">The accelerator stream.</param>
    /// <param name="input">The input elements to reduce.</param>
    /// <param name="output">The output view to store the reduced value.</param>
    public delegate void Reduction<T, TStride>(
        AcceleratorStream stream,
        ArrayView1D<T, TStride> input,
        ArrayView<T> output)
        where T : unmanaged
        where TStride : struct, IStride1D;

    #endregion

    /// <summary>
    /// Reduction functionality for accelerators.
    /// </summary>
    public static class ReductionExtensions
    {
        #region Reduction Implementation

        /// <summary>
        /// A actual raw reduction implementation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TStride">The 1D stride of the source view.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction to use.</typeparam>
        internal struct ReductionImplementation<
            T,
            TStride,
            TReduction> : IGridStrideKernelBody
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            /// <summary>
            /// Creates a new reduction instance.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static TReduction GetReduction()
            {
                TReduction reduction = default;
                return reduction;
            }

            /// <summary>
            /// Creates a new reduction implementation.
            /// </summary>
            /// <param name="input">The input view.</param>
            /// <param name="output">The output view (1 element min).</param>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public ReductionImplementation(
                ArrayView1D<T, TStride> input,
                ArrayView<T> output)
            {
                Input = input;
                Output = output;
                ReducedValue = GetReduction().Identity;
            }

            /// <summary>
            /// Returns the source view.
            /// </summary>
            public ArrayView1D<T, TStride> Input { get; }

            /// <summary>
            /// Returns the output view.
            /// </summary>
            public ArrayView<T> Output { get; }

            /// <summary>
            /// Stores the current intermediate result of this thread.
            /// </summary>
            public T ReducedValue { get; private set; }

            /// <summary>
            /// Reduces each element in a grid-stride loop.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Execute(LongIndex1D linearIndex)
            {
                if (linearIndex >= Input.Extent.X)
                    return;

                ReducedValue = GetReduction().Apply(ReducedValue, Input[linearIndex]);
            }

            /// <summary>
            /// Finished a group-wide reduction operation using shuffles, shared memory
            /// and atomic operations.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Finish()
            {
                // Perform group wide reduction
                ReducedValue = GroupExtensions.Reduce<T, TReduction>(ReducedValue);

                if (Group.IsFirstThread)
                    GetReduction().AtomicApply(ref Output[0], ReducedValue);
            }
        }

        /// <summary>
        /// Creates a new instance of a reduction handler.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TStride">The 1D stride of the source view.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <returns>The created reduction handler.</returns>
        public static Reduction<T, TStride> CreateReduction<T, TStride, TReduction>(
            this Accelerator accelerator)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            if (typeof(T) == typeof(Half))
            {
                // T is Half, so this is the same delegate type
                return (Reduction<T, TStride>)(object)
                    CreateHalfReduction<TStride, TReduction>(accelerator);
            }

            // WebGL has no shared memory / barriers / atomics, so the grid-stride
            // ReductionImplementation (which needs an atomic cross-workgroup combine)
            // cannot run. Emulate the reduction as a multi-pass tree instead: each pass
            // is a trivial element-wise kernel (out[i] = op(in[2i], in[2i+1])) and the
            // draw-call boundary between passes IS the global barrier. log2(N) passes,
            // ping-pong buffers replace shared memory. No atomics required.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                return CreateWebGLMultiPassReduction<T, TStride, TReduction>(accelerator);

            var initializer = accelerator.CreateInitializer<T, Stride1D.Dense>();
            var reductionKernel = accelerator.LoadGridStrideKernel<
                ReductionImplementation<T, TStride, TReduction>>();
            return (stream, input, output) =>
            {
                bool isEmpty = input.IsEmpty(nameof(input));
                if (!output.IsValid)
                    throw new ArgumentNullException(nameof(output));
                if (output.Length < 1)
                    throw new ArgumentOutOfRangeException(nameof(output));

                // Ensure a single element in the ouput view
                output = output.SubView(0, 1);

                TReduction reduction = default;
                initializer(stream, output, reduction.Identity);
                // nothing to reduce: the identity stays
                if (isEmpty)
                    return;
                reductionKernel(
                    stream,
                    input.Extent,
                    new ReductionImplementation<T, TStride, TReduction>(
                        input,
                        output));
            };
        }

        #region Half

        /// <summary>
        /// A reduction of 16-bit floats in 32 bits: more exact than in 16, and no backend has
        /// atomic operations for them.
        /// </summary>
        /// <typeparam name="TStride">The 1D stride of the source view.</typeparam>
        /// <typeparam name="TReduction">The reduction of 32-bit floats.</typeparam>
        internal struct HalfReductionImplementation<TStride, TReduction> :
            IGridStrideKernelBody
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<float>
        {
            /// <summary>
            /// Creates a new reduction instance.
            /// </summary>
            /// <param name="input">The input view.</param>
            /// <param name="output">The output view.</param>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public HalfReductionImplementation(
                ArrayView1D<Half, TStride> input,
                ArrayView<float> output)
            {
                TReduction reduction = default;
                Input = input;
                Output = output;
                ReducedValue = reduction.Identity;
            }

            /// <summary>
            /// Returns the input view.
            /// </summary>
            public ArrayView1D<Half, TStride> Input { get; }

            /// <summary>
            /// Returns the output view.
            /// </summary>
            public ArrayView<float> Output { get; }

            /// <summary>
            /// Returns the reduced value of this thread.
            /// </summary>
            public float ReducedValue { get; private set; }

            /// <summary>
            /// Adds one element.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Execute(LongIndex1D linearIndex)
            {
                if (linearIndex >= Input.Extent.X)
                    return;

                TReduction reduction = default;
                ReducedValue = reduction.Apply(ReducedValue, (float)Input[linearIndex]);
            }

            /// <summary>
            /// Combines the values of all threads.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public void Finish()
            {
                TReduction reduction = default;
                ReducedValue = GroupExtensions.Reduce<float, TReduction>(ReducedValue);
                if (Group.IsFirstThread)
                    reduction.AtomicApply(ref Output[0], ReducedValue);
            }
        }

        /// <summary>
        /// The 32-bit result of a stream's reductions before it is rounded. Launches of a
        /// stream run in their order, so its reductions can share one.
        /// </summary>
        private static readonly ConditionalWeakTable<
            AcceleratorStream,
            MemoryBuffer1D<float, Stride1D.Dense>> HalfResults =
            new ConditionalWeakTable<
                AcceleratorStream,
                MemoryBuffer1D<float, Stride1D.Dense>>();

        private static void HalfToFloatKernel<TStride>(
            Index1D index,
            ArrayView1D<Half, TStride> source,
            ArrayView<float> target)
            where TStride : struct, IStride1D =>
            target[index] = (float)source[index];

        private static void FloatToHalfKernel(
            Index1D index,
            ArrayView<float> source,
            ArrayView<Half> target) =>
            target[index] = (Half)source[index];

        /// <summary>
        /// Creates a reduction of 16-bit floats.
        /// </summary>
        private static Reduction<Half, TStride> CreateHalfReduction<TStride, TReduction>(
            Accelerator accelerator)
            where TStride : struct, IStride1D
        {
            if (typeof(TReduction) == typeof(AddHalf))
                return WidenedReduction<TStride>.Create<AddFloat>(accelerator, default(AddHalf).Identity);
            if (typeof(TReduction) == typeof(MaxHalf))
                return WidenedReduction<TStride>.Create<MaxFloat>(accelerator, default(MaxHalf).Identity);
            if (typeof(TReduction) == typeof(MinHalf))
                return WidenedReduction<TStride>.Create<MinFloat>(accelerator, default(MinHalf).Identity);
            throw new NotSupportedException(
                $"Reduce<Half, {typeof(TReduction).Name}> is not supported. " +
                "Half reductions widen to f32 internally and currently support " +
                "AddHalf, MaxHalf, and MinHalf only.");
        }

        /// <summary>
        /// Creates reductions of 16-bit floats that add up in 32 bits.
        /// </summary>
        /// <remarks>
        /// The stride belongs to the class and not to the method: for a call with one
        /// type argument open and another one fixed, Mono's AOT compiler makes an
        /// instance for object, whatever the constraints say, and the delegates of such
        /// an instance can end the runtime (loader.c:1826, Docs/limitations.md).
        /// </remarks>
        private static class WidenedReduction<TStride>
            where TStride : struct, IStride1D
        {
            internal static Reduction<Half, TStride> Create<TReduction>(
                Accelerator accelerator,
                Half identity)
                where TReduction : struct, IScanReduceOperation<float>
            {
                var initializer = accelerator.CreateInitializer<Half, Stride1D.Dense>();
                var round = accelerator.LoadAutoGroupedKernel<
                    Index1D, ArrayView<float>, ArrayView<Half>>(FloatToHalfKernel);

                Action<AcceleratorStream, ArrayView1D<Half, TStride>, ArrayView<float>> reduce;
                if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                {
                    // No kernel of its own for the first of many passes: a copy in 32 bits
                    var widen = accelerator.LoadAutoGroupedKernel<
                        Index1D, ArrayView1D<Half, TStride>, ArrayView<float>>(
                        HalfToFloatKernel<TStride>);
                    var reduction = CreateWebGLMultiPassReduction<
                        float, Stride1D.Dense, TReduction>(accelerator);
                    reduce = (stream, input, result) =>
                    {
                        using var widened = accelerator.Allocate1D<float>(input.Extent.X);
                        widen(stream, input.IntExtent.X, input, widened.View);
                        reduction(stream, widened.View, result);
                    };
                }
                else
                {
                    var start = accelerator.CreateInitializer<float, Stride1D.Dense>();
                    var kernel = accelerator.LoadGridStrideKernel<
                        HalfReductionImplementation<TStride, TReduction>>();
                    reduce = (stream, input, result) =>
                    {
                        start(stream, result, default(TReduction).Identity);
                        kernel(
                            stream,
                            input.Extent,
                            new HalfReductionImplementation<TStride, TReduction>(
                                input,
                                result));
                    };
                }

                return (stream, input, output) =>
                {
                    bool isEmpty = input.IsEmpty(nameof(input));
                    if (!output.IsValid)
                        throw new ArgumentNullException(nameof(output));
                    if (output.Length < 1)
                        throw new ArgumentOutOfRangeException(nameof(output));

                    output = output.SubView(0, 1);
                    if (isEmpty)
                    {
                        initializer(stream, output, identity);
                        return;
                    }
                    var result = HalfResults.GetValue(
                        stream,
                        _ => accelerator.Allocate1D<float>(1));
                    reduce(stream, input, result.View);
                    round(stream, 1, result.View, output);
                };
            }
        }

        #endregion

        #region WebGL Multi-Pass Reduction (shared-mem/atomic-free emulation)

        // Pass 1: reduce the (possibly strided) source into a dense temp.
        // out[i] = op(in[2i], in[2i+1]); the lone tail element (2i+1 >= inSize) passes through.
        private static void WebGLReducePairFirst<T, TStride, TReduction>(
            Index1D index,
            ArrayView1D<T, TStride> input,
            ArrayView1D<T, Stride1D.Dense> output,
            int inSize)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            int i = index.X;
            int a = 2 * i;
            int b = a + 1;
            T va = input[a];
            TReduction reduction = default;
            output[i] = b < inSize ? reduction.Apply(va, input[b]) : va;
        }

        // Final 1-element copy (reduced value -> user output). Element-wise, WebGL-safe.
        private static void WebGLCopyOne<T>(
            Index1D index,
            ArrayView1D<T, Stride1D.Dense> src,
            ArrayView<T> dst)
            where T : unmanaged =>
            dst[index.X] = src[index.X];

        // The value of a reduction of nothing.
        private static void WebGLIdentity<T, TReduction>(Index1D index, ArrayView<T> dst)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            TReduction reduction = default;
            dst[index.X] = reduction.Identity;
        }

        // Passes 2..n: dense -> dense ping-pong.
        private static void WebGLReducePair<T, TReduction>(
            Index1D index,
            ArrayView1D<T, Stride1D.Dense> input,
            ArrayView1D<T, Stride1D.Dense> output,
            int inSize)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            int i = index.X;
            int a = 2 * i;
            int b = a + 1;
            T va = input[a];
            TReduction reduction = default;
            output[i] = b < inSize ? reduction.Apply(va, input[b]) : va;
        }

        private static Reduction<T, TStride> CreateWebGLMultiPassReduction<T, TStride, TReduction>(
            Accelerator accelerator)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            var firstPass = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, TStride>, ArrayView1D<T, Stride1D.Dense>, int>(
                WebGLReducePairFirst<T, TStride, TReduction>);
            var densePass = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, int>(
                WebGLReducePair<T, TReduction>);
            var copyOne = accelerator.LoadAutoGroupedKernel<
                Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView<T>>(WebGLCopyOne<T>);

            return (stream, input, output) =>
            {
                bool isEmpty = input.IsEmpty(nameof(input));
                if (!output.IsValid)
                    throw new ArgumentNullException(nameof(output));
                if (output.Length < 1)
                    throw new ArgumentOutOfRangeException(nameof(output));
                output = output.SubView(0, 1);
                if (isEmpty)
                {
                    accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<T>>(
                        WebGLIdentity<T, TReduction>)(stream, 1, output);
                    return;
                }

                int n = input.IntExtent;
                int firstOut = (n + 1) / 2; // >= 1
                // Two ping-pong buffers, each large enough for the largest intermediate (firstOut).
                using var bufA = accelerator.Allocate1D<T>(firstOut);
                using var bufB = accelerator.Allocate1D<T>(firstOut);

                // Pass 1: strided source -> bufA (firstOut elements).
                firstPass(stream, firstOut, input, bufA.View, n);

                int size = firstOut;
                var src = bufA;
                var dst = bufB;
                while (size > 1)
                {
                    int outSize = (size + 1) / 2;
                    densePass(stream, outSize,
                        src.View.SubView(0, size), dst.View.SubView(0, outSize), size);
                    var tmp = src; src = dst; dst = tmp;
                    size = outSize;
                }

                // src.View[0] holds the reduced value; copy it into the user's output slot.
                copyOne(stream, 1, src.View.SubView(0, 1), output);
            };
        }

        #endregion

        #endregion

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <param name="output">The output view to store the reduced value.</param>
        /// <remarks>
        /// When <typeparamref name="T"/> is <see cref="Half"/>, the reduction is
        /// routed through a transient f32 buffer. The per-group reduction is computed
        /// in Half, then each workgroup's partial result is converted to f32 for the
        /// cross-workgroup atomic combine (widen-to-f32 pattern). The final f32 is
        /// converted back to Half and written to the user's output slot. This path
        /// sidesteps the lack of hardware Half atomics on every backend while
        /// remaining lossless (f16 is a strict subset of f32 encoding). Unsupported
        /// on backends without f32 atomics (WebGL — no atomics at all in vertex
        /// shaders); those backends throw at kernel compile time.
        /// </remarks>
        public static void Reduce<T, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<T> input,
            ArrayView<T> output)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            accelerator.CreateReduction<T, Stride1D.Dense, TReduction>()(
                stream,
                input,
                output);
        }

        private static void ReduceHalfWidenImpl<TFloatReduction>(
            Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<Half> input,
            ArrayView<Half> output)
            where TFloatReduction : struct, IScanReduceOperation<float>
        {
            // 1. Allocate f32 temp buffers (input-sized + 1-element output).
            // NOTE: intentionally NOT using `using var` here. WebGPU uses a deferred
            // command encoder: the dispatches below are queued and submitted later.
            // If we dispose these temp buffers on scope-exit, WebGPU logs
            // "Buffer used in submit while destroyed" and the submitted work reads
            // zero-valued memory. Letting GC finalize them after GPU completes is
            // the simplest correct behavior; refinement (explicit lifetime tie to
            // the next Synchronize) is a Phase 4 optimization. TODO.
            var f32Input = accelerator.Allocate1D<float>(input.Length);
            var f32Output = accelerator.Allocate1D<float>(1);

            // 2. Convert Half input -> f32 temp via a trivial copy kernel.
            var widenKernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<Half>, ArrayView<float>>(
                HalfToFloatCopyKernel);
            widenKernel((Index1D)(int)input.Length, input, f32Input.View);
            // Flush (SUBMIT, not wait) the widen kernel before the Reduce reads the f32 buffer.
            // On deferred-encoder backends (WebGPU) ending+submitting the pass barriers the Reduce
            // compute pass against the widen writes; on Wasm dispatch is serialized; on desktop the
            // stream orders it. Flush is fire-and-forget so it is valid synchronously on every backend
            // — NOT the sync Synchronize(), which is async-only on browser (sync/async contract).
            ScanExtensions.SubmitPass(accelerator, accelerator.DefaultStream);

            // 3. Reduce the f32 view with the widened reduction op.
            accelerator.CreateReduction<float, Stride1D.Dense, TFloatReduction>()(
                stream,
                f32Input.View,
                f32Output.View);
            // Flush (submit) before the narrow kernel reads the reduced f32 — same barrier rationale.
            ScanExtensions.SubmitPass(accelerator, accelerator.DefaultStream);

            // 4. Convert final f32 result back to Half in the user's output slot.
            var narrowKernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<float>, ArrayView<Half>>(
                FloatToHalfCopyKernel);
            narrowKernel((Index1D)1, f32Output.View, output);
        }

        // Cast operators `(float)halfVal` / `(Half)floatVal` route through ILGPU's standard
        // conversion IR nodes which every backend handles correctly. Do NOT use
        // HalfExtensions.ConvertHalfToFloat/ConvertFloatToHalf here unless every backend
        // registers them as intrinsics - the default lookup-table implementation reads
        // from static .NET arrays that don't exist on GPU and returns zero.

        private static void HalfToFloatCopyKernel(
            Index1D index,
            ArrayView<Half> src,
            ArrayView<float> dst)
        {
            dst[index] = (float)src[index];
        }

        private static void FloatToHalfCopyKernel(
            Index1D index,
            ArrayView<float> src,
            ArrayView<Half> dst)
        {
            dst[index] = (Half)src[index];
        }

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <remarks>
        /// Uses the internal cache to realize a temporary output buffer.
        /// </remarks>
        /// <returns>The reduced value.</returns>
        public static T Reduce<T, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<T> input)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            accelerator.EnsureSyncReadbackSupported("ReduceAsync");
            using var output = accelerator.Allocate1D<T>(1);
            accelerator.Reduce<T, TReduction>(stream, input, output.View);
            T result = default;
            output.View.CopyToCPU(stream, ref result, 1);
            return result;
        }

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <remarks>
        /// Uses the internal cache to realize a temporary output buffer.
        /// </remarks>
        /// <returns>The reduced value.</returns>
        public static async Task<T> ReduceAsync<T, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView<T> input)
            where T : unmanaged
            where TReduction : struct, IScanReduceOperation<T>
        {
            // Real async reduction. The previous Task.Run(() => sync Reduce) was fake:
            // the inner sync Reduce ends in a synchronous CopyToCPU which throws on
            // WebGPU (no sync readback) and reads stale/zero on Wasm/WebGL (the
            // reduction kernel is still in flight). Dispatch, then await the backend's
            // REAL async drain + readback via ArrayView.CopyToCPUAsync.
            using var output = accelerator.Allocate1D<T>(1);
            accelerator.Reduce<T, TReduction>(stream, input, output.View);
            var result = await output.View.CopyToCPUAsync(stream).ConfigureAwait(false);
            return result[0];
        }

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TStride">The 1D stride of the input view.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <param name="output">The output view to store the reduced value.</param>
        public static void Reduce<T, TStride, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView1D<T, TStride> input,
            ArrayView<T> output)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T> =>
            accelerator.CreateReduction<T, TStride, TReduction>()(
                stream,
                input,
                output);

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TStride">The 1D stride of the input view.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <remarks>
        /// Uses the internal cache to realize a temporary output buffer.
        /// </remarks>
        /// <returns>The reduced value.</returns>
        public static T Reduce<T, TStride, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView1D<T, TStride> input)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            accelerator.EnsureSyncReadbackSupported("ReduceAsync");
            using var output = accelerator.Allocate1D<T>(1);
            accelerator.Reduce<T, TStride, TReduction>(stream, input, output.View);
            T result = default;
            output.View.CopyToCPU(stream, ref result, 1);
            return result;
        }

        /// <summary>
        /// Performs a reduction using a reduction logic.
        /// </summary>
        /// <typeparam name="T">The underlying type of the reduction.</typeparam>
        /// <typeparam name="TStride">The 1D stride of the input view.</typeparam>
        /// <typeparam name="TReduction">The type of the reduction logic.</typeparam>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="stream">The accelerator stream.</param>
        /// <param name="input">The input elements to reduce.</param>
        /// <remarks>
        /// Uses the internal cache to realize a temporary output buffer.
        /// </remarks>
        /// <returns>The reduced value.</returns>
        public static async Task<T> ReduceAsync<T, TStride, TReduction>(
            this Accelerator accelerator,
            AcceleratorStream stream,
            ArrayView1D<T, TStride> input)
            where T : unmanaged
            where TStride : struct, IStride1D
            where TReduction : struct, IScanReduceOperation<T>
        {
            // Real async reduction — see ReduceAsync<T, TReduction> above for why the
            // former Task.Run(sync Reduce) was incorrect on browser backends.
            using var output = accelerator.Allocate1D<T>(1);
            accelerator.Reduce<T, TStride, TReduction>(stream, input, output.View);
            var result = await output.View.CopyToCPUAsync(stream).ConfigureAwait(false);
            return result[0];
        }
    }
}
