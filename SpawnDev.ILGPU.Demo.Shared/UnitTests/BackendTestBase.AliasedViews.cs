using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // One buffer behind several parameters of a launch, and buffers that are used by several streams. WebGPU has rules of its own for both.
    public abstract partial class BackendTestBase
    {
        static void AliasedViewsMultiplyAddKernel(Index1D i, ArrayView<int> o, ArrayView<int> a, ArrayView<int> b, int c) => o[i] = a[i] * b[i] + c;

        static void AliasedViewsDenseKernel(Index1D i, ArrayView1D<float, Stride1D.Dense> o, ArrayView1D<float, Stride1D.Dense> a, float c) => o[i] = a[i] * c + 1f;

        static void AliasedViewsShortKernel(Index1D i, ArrayView<short> o, ArrayView<short> a, short c) => o[i] = (short)(a[i] * c + 1);

        static void AliasedViewsHalfKernel(Index1D i, ArrayView<global::ILGPU.Half> o, ArrayView<global::ILGPU.Half> a, ArrayView<int> order) =>
            o[i] = (global::ILGPU.Half)((float)a[order[i]] * 2f + 1f);

        static void AliasedViewsLongKernel(Index1D i, ArrayView<long> o, ArrayView<long> a, long c) => o[i] = a[i] * c + 1;

        static void AliasedViewsWriteThenReadKernel(Index1D i, ArrayView<int> target, ArrayView<int> sameView, ArrayView<int> seen)
        {
            target[i] = i + 5;
            seen[i] = sameView[i] * 2;
        }

        static T[] AliasedViewsFill<T>(int length, Func<int, T> value)
        {
            var result = new T[length];
            for (int i = 0; i < length; i++) result[i] = value(i);
            return result;
        }

        static void AliasedViewsCompare<T>(string what, T[] got, Func<int, T> expected)
        {
            for (int i = 0; i < got.Length; i++)
                if (!got[i]!.Equals(expected(i))) throw new Exception($"{what}, element {i}: {got[i]}, expected {expected(i)}");
        }

        /// <summary>The same view for several parameters: read twice, or written where it is read.</summary>
        [TestMethod]
        public async Task AliasedViews_TheSameViewTwice() => await RunTest(async accelerator =>
        {
            const int N = 200;
            var ints = AliasedViewsFill(N, i => i - 50);
            using var source = accelerator.Allocate1D(ints);
            using var target = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(AliasedViewsMultiplyAddKernel);
            for (int round = 0; round < 3; round++)   // the second launch finds the shader of the first
            {
                kernel(N, target.View.BaseView, source.View.BaseView, source.View.BaseView, round);
                AliasedViewsCompare("square", await target.CopyToHostAsync<int>(), i => ints[i] * ints[i] + round);
            }
            kernel(N, target.View.BaseView, target.View.BaseView, source.View.BaseView, 7);
            AliasedViewsCompare("in place", await target.CopyToHostAsync<int>(), i => (ints[i] * ints[i] + 2) * ints[i] + 7);
            kernel(N, source.View.BaseView, source.View.BaseView, source.View.BaseView, 1);
            AliasedViewsCompare("square in place", await source.CopyToHostAsync<int>(), i => ints[i] * ints[i] + 1);
            kernel(N / 2, target.View.BaseView, source.View.SubView(3, N / 2).BaseView, source.View.SubView(3, N / 2).BaseView, 0);
            var got = (await target.CopyToHostAsync<int>()).AsSpan(0, N / 2).ToArray();
            AliasedViewsCompare("square of a part", got, i => (ints[i + 3] * ints[i + 3] + 1) * (ints[i + 3] * ints[i + 3] + 1));

            using var floats = accelerator.Allocate1D(AliasedViewsFill(N, i => i * 0.5f));
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(AliasedViewsDenseKernel)(N, floats.View, floats.View, 4f);
            AliasedViewsCompare("float in place", await floats.CopyToHostAsync<float>(), i => i * 2f + 1f);
            using var shorts = accelerator.Allocate1D(AliasedViewsFill(N, i => (short)(i - 70)));
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>, ArrayView<short>, short>(AliasedViewsShortKernel)(N, shorts.View.BaseView, shorts.View.BaseView, 3);
            AliasedViewsCompare("short in place", await shorts.CopyToHostAsync<short>(), i => (short)((i - 70) * 3 + 1));
            using var longs = accelerator.Allocate1D(AliasedViewsFill(N, i => (i - 70) * 10_000_000_000L));
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<long>, long>(AliasedViewsLongKernel)(N, longs.View.BaseView, longs.View.BaseView, 3);
            AliasedViewsCompare("long in place", await longs.CopyToHostAsync<long>(), i => (i - 70) * 30_000_000_000L + 1);
        });

        /// <summary>16-bit floats: on WebGPU the view that is written has another declaration than the one that is read.</summary>
        [TestMethod]
        public async Task AliasedViews_HalfInPlace() => await RunTest(async accelerator =>
        {
            const int N = 100;
            using var halves = accelerator.Allocate1D(AliasedViewsFill(N, i => (global::ILGPU.Half)(i * 0.25f)));
            using var order = accelerator.Allocate1D(AliasedViewsFill(N, i => i));
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<global::ILGPU.Half>, ArrayView<global::ILGPU.Half>, ArrayView<int>>(AliasedViewsHalfKernel)(
                N, halves.View.BaseView, halves.View.BaseView, order.View.BaseView);
            AliasedViewsCompare("Half in place", await halves.CopyToHostAsync<global::ILGPU.Half>(), i => (global::ILGPU.Half)(i * 0.5f + 1f));
        });

        /// <summary>Two parts of one buffer that overlap, both only read: neighbours, and parts that begin far from each other.</summary>
        [TestMethod]
        public async Task AliasedViews_OverlappingPartsThatAreRead() => await RunTest(async accelerator =>
        {
            const int N = 300;
            var ints = AliasedViewsFill(2 * N, i => i % 37 - 11);
            using var source = accelerator.Allocate1D(ints);
            using var target = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(AliasedViewsMultiplyAddKernel);
            foreach (int shift in new[] { 1, 64, 130, N - 1, N })
            {
                kernel(N, target.View.BaseView, source.View.SubView(0, N).BaseView, source.View.SubView(shift, N).BaseView, shift);
                AliasedViewsCompare($"shifted by {shift}", await target.CopyToHostAsync<int>(), i => ints[i] * ints[i + shift] + shift);
            }
        });

        /// <summary>What a thread wrote through one view, it reads through the other.</summary>
        [TestMethod]
        public async Task AliasedViews_WriteThenRead() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("a WebGL kernel sees its own writes only in the next launch");
            const int N = 150;
            using var data = accelerator.Allocate1D<int>(N);
            using var seen = accelerator.Allocate1D<int>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(AliasedViewsWriteThenReadKernel)(
                N, data.View.BaseView, data.View.BaseView, seen.View.BaseView);
            AliasedViewsCompare("written", await data.CopyToHostAsync<int>(), i => i + 5);
            AliasedViewsCompare("read", await seen.CopyToHostAsync<int>(), i => (i + 5) * 2);
        });

        /// <summary>
        /// WebGPU records launches and submits many at once. What another stream has recorded counts, too, when a buffer is read by the host or disposed.
        /// </summary>
        [TestMethod]
        public async Task Streams_WorkOfAnotherStreamIsSubmittedInTime() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator) throw new UnsupportedTestException("WebGPU's recorded launches");
            const int N = 128;
            var ints = AliasedViewsFill(N, i => i + 1);
            using var stream = accelerator.CreateStream();
            using var other = accelerator.CreateStream();
            using var target = accelerator.Allocate1D<int>(N);
            using var target2 = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(AliasedViewsMultiplyAddKernel);
            using (var gone = accelerator.Allocate1D(ints))
            using (var gone2 = accelerator.Allocate1D(ints))
            {
                kernel(stream, N, target.View.BaseView, gone.View.BaseView, gone2.View.BaseView, 1);
                kernel(other, N, target2.View.BaseView, gone2.View.BaseView, gone.View.BaseView, 2);
            }
            AliasedViewsCompare("a stream's launch, its sources disposed", await target.CopyToHostAsync<int>(), i => (i + 1) * (i + 1) + 1);
            AliasedViewsCompare("another stream's launch, its sources disposed", await target2.CopyToHostAsync<int>(), i => (i + 1) * (i + 1) + 2);
            await stream.SynchronizeAsync();
            using var source = accelerator.Allocate1D(ints);
            using var source2 = accelerator.Allocate1D(ints);
            kernel(stream, N, target.View.BaseView, source.View.BaseView, source2.View.BaseView, 3);
            AliasedViewsCompare("a stream's launch, read at once", await target.CopyToHostAsync<int>(), i => (i + 1) * (i + 1) + 3);
        });
    }
}
