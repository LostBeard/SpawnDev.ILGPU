using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.HistogramOperations;
using ILGPU.Algorithms.Random;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Algorithms.Sequencers;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The algorithms of ILGPU.Algorithms that had no test on any backend until 5.4.99 (scans, sorts, reductions and Unique have theirs elsewhere), each compared with
    // the same computation in .NET, at lengths around the group sizes of the backends, and all of them with views that have no elements.
    public abstract partial class BackendTestBase
    {
        static readonly int[] AlgorithmLengths = { 1, 2, 63, 64, 65, 255, 257, 1000, 4096, 10007 };

        static async Task<T[]> ReadAllAsync<T>(ArrayView<T> view) where T : unmanaged => await view.CopyToHostAsync();

        static void SameElements<T>(string what, T[] got, Func<int, T> expected) where T : unmanaged
        {
            for (int i = 0; i < got.Length; i++)
                if (!EqualityComparer<T>.Default.Equals(got[i], expected(i)))
                    throw new Exception($"{what}: element {i} of {got.Length} is {got[i]}, expected {expected(i)}");
        }

        public readonly struct AlgorithmPoint { public readonly float X; public readonly int Y; public AlgorithmPoint(float x, int y) { X = x; Y = y; } }

        [TestMethod]
        public async Task Algorithms_Initialize() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            foreach (int n in AlgorithmLengths)
            {
                using var ints = accelerator.Allocate1D<int>(n + 5);
                accelerator.Initialize(stream, ints.View.AsContiguous(), -1);
                // a part of it, so that a write behind the end is seen
                accelerator.Initialize(stream, ints.View.SubView(2, n).AsContiguous(), 0x12345678);
                SameElements($"int[{n}]", await ReadAllAsync(ints.View.AsContiguous()), i => i >= 2 && i < n + 2 ? 0x12345678 : -1);
                using var floats = accelerator.Allocate1D<float>(n);
                accelerator.Initialize(stream, floats.View.AsContiguous(), 1.5f);
                SameElements($"float[{n}]", await ReadAllAsync(floats.View.AsContiguous()), _ => 1.5f);
            }
            using var points = accelerator.Allocate1D<AlgorithmPoint>(100);
            accelerator.Initialize(stream, points.View.AsContiguous(), new AlgorithmPoint(2.5f, -7));
            foreach (var p in await ReadAllAsync(points.View.AsContiguous()))
                if (p.X != 2.5f || p.Y != -7) throw new Exception($"a structure became ({p.X}, {p.Y})");
            using var strided = accelerator.Allocate1D<int, Stride1D.General>(50, new Stride1D.General(3));
            strided.MemSetToZero(stream);
            accelerator.Initialize(stream, strided.View, 9);
            SameElements("every third element", await ReadAllAsync(strided.View.BaseView), i => i % 3 == 0 ? 9 : 0);
        });

        [TestMethod]
        public async Task Algorithms_Sequence() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            foreach (int n in AlgorithmLengths)
            {
                using var buffer = accelerator.Allocate1D<int>(n);
                var view = buffer.View.AsContiguous();
                accelerator.Sequence(stream, view, new Int32Sequencer());
                SameElements($"Sequence of {n}", await ReadAllAsync(view), i => i);
                accelerator.RepeatedSequence(stream, view, 7, new Int32Sequencer());
                SameElements($"RepeatedSequence of {n}", await ReadAllAsync(view), i => i % 7);
                accelerator.BatchedSequence(stream, view, 5, new Int32Sequencer());
                SameElements($"BatchedSequence of {n}", await ReadAllAsync(view), i => i / 5);
                accelerator.RepeatedBatchedSequence(stream, view, 3, 4, new Int32Sequencer());
                SameElements($"RepeatedBatchedSequence of {n}", await ReadAllAsync(view), i => i / 4 % 3);
            }
            if (accelerator.AcceleratorType != AcceleratorType.WebGL)   // it takes no view of longs inside a structure, which the algorithm's kernel has
            {
                using var longs = accelerator.Allocate1D<long>(300);
                accelerator.Sequence(stream, longs.View.AsContiguous(), new Int64Sequencer());
                SameElements("Sequence of long", await ReadAllAsync(longs.View.AsContiguous()), i => (long)i);
            }
            using var bytes = accelerator.Allocate1D<byte>(300);
            accelerator.Sequence(stream, bytes.View.AsContiguous(), new UInt8Sequencer());
            SameElements("Sequence of byte", await ReadAllAsync(bytes.View.AsContiguous()), i => (byte)i);
        });

        public readonly struct AlgorithmScale : ITransformer<int, float>
        {
            public readonly float Factor;
            public AlgorithmScale(float factor) => Factor = factor;
            public float Transform(int value) => value * Factor + 1f;
        }

        public readonly struct AlgorithmNegate : ITransformer<int, int> { public int Transform(int value) => ~value; }

        [TestMethod]
        public async Task Algorithms_Transform() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            foreach (int n in AlgorithmLengths)
            {
                using var source = accelerator.Allocate1D(Enumerable.Range(0, n).Select(i => i * 3 - n).ToArray());
                using var target = accelerator.Allocate1D<float>(n);
                accelerator.Transform<int, float, AlgorithmScale>(stream, source.View.AsContiguous(), target.View.AsContiguous(), new AlgorithmScale(0.5f));
                SameElements($"Transform of {n}", await ReadAllAsync(target.View.AsContiguous()), i => (i * 3 - n) * 0.5f + 1f);
                using var second = accelerator.Allocate1D<int>(n);
                accelerator.Transform<int, AlgorithmNegate>(stream, source.View.AsContiguous(), second.View.AsContiguous(), default);
                SameElements($"Transform of {n} ints", await ReadAllAsync(second.View.AsContiguous()), i => ~(i * 3 - n));
            }
        });

        [TestMethod]
        public async Task Algorithms_Reorder() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            foreach (int n in AlgorithmLengths)
            {
                var order = Enumerable.Range(0, n).Select(i => new Index1D((int)((i * 7919L + 3) % n))).ToArray();
                using var source = accelerator.Allocate1D(Enumerable.Range(0, n).Select(i => i * 5 + 1).ToArray());
                using var places = accelerator.Allocate1D(order);
                using var target = accelerator.Allocate1D<int>(n);
                accelerator.Reorder(stream, source.View.AsContiguous(), target.View.AsContiguous(), places.View.AsContiguous());
                SameElements($"Reorder of {n}", await ReadAllAsync(target.View.AsContiguous()), i => order[i].X * 5 + 1);
                using var scaled = accelerator.Allocate1D<float>(n);
                accelerator.ReorderTransform<int, float, AlgorithmScale>(stream, source.View.AsContiguous(), scaled.View.AsContiguous(), places.View.AsContiguous(), new AlgorithmScale(2f));
                SameElements($"ReorderTransform of {n}", await ReadAllAsync(scaled.View.AsContiguous()), i => (order[i].X * 5 + 1) * 2f + 1f);
            }
        });

        public readonly struct AlgorithmModuloBin : global::ILGPU.Algorithms.HistogramOperations.IComputeSingleBinOperation<int, Index1D>
        {
            public Index1D ComputeHistogramBin(int value, Index1D numBins) => (int)((uint)value % (uint)numBins.X);
        }

        // a value counts in its own bin and in the first one
        public readonly struct AlgorithmTwoBins : global::ILGPU.Algorithms.HistogramOperations.IComputeMultiBinOperation<int, int, HistogramIncrementInt32>
        {
            public void ComputeHistogramBins(int value, ArrayView<int> histogram, in HistogramIncrementInt32 increment, out bool overflow)
            {
                increment.Increment(ref histogram[(int)((uint)value % (uint)histogram.IntLength)], out bool own);
                increment.Increment(ref histogram[0], out bool first);
                overflow = own | first;
            }
        }

        [TestMethod]
        public async Task Algorithms_Histogram() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomics");
            var stream = accelerator.DefaultStream;
            foreach (int n in AlgorithmLengths)
                foreach (int bins in new[] { 1, 10, 256 })
                {
                    var data = Enumerable.Range(0, n).Select(i => (int)((i * 2654435761L) >> 7 & 0x7fffffff)).ToArray();
                    var expected = new int[bins];
                    foreach (int v in data) expected[v % bins]++;
                    using var source = accelerator.Allocate1D(data);
                    using var counts = accelerator.Allocate1D<int>(bins);
                    using var overflow = accelerator.Allocate1D<int>(1);
                    counts.MemSetToZero(stream); overflow.MemSetToZero(stream);
                    accelerator.Histogram<int, Stride1D.Dense, AlgorithmModuloBin>(stream, source.View, counts.View.AsContiguous(), overflow.View.AsContiguous());
                    SameElements($"Histogram of {n} in {bins} bins", await ReadAllAsync(counts.View.AsContiguous()), i => expected[i]);
                    if ((await ReadAllAsync(overflow.View.AsContiguous()))[0] != 0) throw new Exception($"Histogram of {n} in {bins} bins reports an overflow");
                    using var unsigned = accelerator.Allocate1D<uint>(bins);
                    unsigned.MemSetToZero(stream);
                    accelerator.Histogram<int, Stride1D.Dense, AlgorithmModuloBin>(stream, source.View, unsigned.View.AsContiguous(), overflow.View.AsContiguous());
                    SameElements($"Histogram of {n} in {bins} bins of uint", await ReadAllAsync(unsigned.View.AsContiguous()), i => (uint)expected[i]);
                    counts.MemSetToZero(stream);
                    accelerator.HistogramUnchecked<int, Stride1D.Dense, int, HistogramIncrementInt32, AlgorithmTwoBins>(stream, source.View, counts.View.AsContiguous());
                    SameElements($"HistogramUnchecked of {n} in {bins} bins", await ReadAllAsync(counts.View.AsContiguous()), i => expected[i] + (i == 0 ? n : 0));
                }
        });

        [TestMethod]
        public async Task Algorithms_Permutation() => await RunTest(accelerator =>
            // WebGL takes no view of longs inside a structure: a provider without them
            accelerator.AcceleratorType == AcceleratorType.WebGL ? Permutation<XorShift32>(accelerator) : Permutation<XorShift64Star>(accelerator));

        static async Task Permutation<TRandomProvider>(Accelerator accelerator) where TRandomProvider : unmanaged, IRandomProvider<TRandomProvider>
        {
            var stream = accelerator.DefaultStream;
            var permute = accelerator.CreatePermutation<int, Stride1D.Dense, TRandomProvider>();
            // WebGL sorts without groups: the lengths around their sizes are nothing special, and each one takes seconds without a GPU
            foreach (int n in accelerator.AcceleratorType == AcceleratorType.WebGL ? [1, 2, 65, 1000, 10007] : AlgorithmLengths)
            {
                using var buffer = accelerator.Allocate1D(Enumerable.Range(0, n).ToArray());
                using var temp = accelerator.Allocate1D<int>(accelerator.ComputePermutationTempStorageSize<int>(n));
                permute(stream, buffer.View, temp.View.AsContiguous(), new System.Random(42));
                var got = await ReadAllAsync(buffer.View.AsContiguous());
                int moved = 0;
                for (int i = 0; i < n; i++) if (got[i] != i) moved++;
                Array.Sort(got);
                SameElements($"the elements of a permutation of {n}", got, i => i);
                if (n >= 63 && moved < n / 2) throw new Exception($"a permutation of {n} moved only {moved} elements");
            }
        }

        [TestMethod]
        public async Task Algorithms_RandomNumbers() => await RunTest(async accelerator =>
        {
            bool longViews = accelerator.AcceleratorType != AcceleratorType.WebGL;   // inside a structure
            async Task Check<TProvider>() where TProvider : unmanaged, IRandomProvider<TProvider>
            {
                const int n = 20000;
                string name = typeof(TProvider).Name;
                using var rng = RNG.Create<TProvider>(accelerator, new System.Random(17));
                using var floats = accelerator.Allocate1D<float>(n);
                using var ints = accelerator.Allocate1D<int>(n);
                using var longs = accelerator.Allocate1D<long>(n);
                rng.FillUniform(floats.View.AsContiguous()); rng.FillUniform(ints.View.AsContiguous()); if (longViews) rng.FillUniform(longs.View.AsContiguous());
                var f = await ReadAllAsync(floats.View.AsContiguous());
                var tenths = new int[10];
                foreach (var v in f) { if (!(v >= 0f && v < 1f)) throw new Exception($"{name}: a float is {v}"); tenths[(int)(v * 10)]++; }
                // 2000 are expected in each tenth, with a standard deviation of 42
                if (tenths.Min() < 1700 || tenths.Max() > 2300) throw new Exception($"{name}: the floats are not even: {string.Join(", ", tenths)}");
                var i32 = await ReadAllAsync(ints.View.AsContiguous());
                if (i32.Any(v => v < 0)) throw new Exception($"{name}: an int is negative");
                if (i32.Distinct().Count() < n * 0.99) throw new Exception($"{name}: only {i32.Distinct().Count()} of {n} ints differ");
                double mean = i32.Average(v => v / (double)int.MaxValue);
                if (Math.Abs(mean - 0.5) > 0.02) throw new Exception($"{name}: the mean of the ints is {mean}");
                if (!longViews) return;
                var i64 = await ReadAllAsync(longs.View.AsContiguous());
                if (i64.Any(v => v < 0)) throw new Exception($"{name}: a long is negative");
                if (i64.Distinct().Count() < n * 0.99) throw new Exception($"{name}: only {i64.Distinct().Count()} of {n} longs differ");
            }
            await Check<XorShift32>(); await Check<XorShift128>();
            if (longViews) { await Check<XorShift64Star>(); await Check<XorShift128Plus>(); }
        });

        [TestMethod]
        public async Task Algorithms_Providers() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            foreach (int n in new[] { 65, 5000 })
            {
                var data = Enumerable.Range(0, n).Select(i => (int)((i * 7919L) % 1009)).ToArray();
                using (var provider = accelerator.CreateScanProvider<int>(n))
                {
                    using var source = accelerator.Allocate1D(data); using var target = accelerator.Allocate1D<int>(n);
                    provider.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive)(stream, source.View, target.View);
                    int sum = 0; var sums = data.Select(v => sum += v).ToArray();
                    SameElements($"ScanProvider, {n}", await ReadAllAsync(target.View.AsContiguous()), i => sums[i]);
                }
                using (var provider = accelerator.CreateRadixSortProvider<int, AscendingInt32>(n))
                {
                    using var keys = accelerator.Allocate1D(data);
                    provider.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>()(stream, keys.View);
                    var sorted = data.OrderBy(v => v).ToArray();
                    SameElements($"RadixSortProvider, {n}", await ReadAllAsync(keys.View.AsContiguous()), i => sorted[i]);
                }
            }
        });

        // What an algorithm does with no elements: nothing, like Array.Sort. Until 5.4.98 most of them threw an ArgumentNullException, and on WebGL some did not.
        [TestMethod]
        public async Task Algorithms_WithoutElements() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream;
            using var buffer = accelerator.Allocate1D<int>(0); using var made = accelerator.Allocate1D(new int[0]); using var full = accelerator.Allocate1D(new[] { 5, 6, 7 });
            using var temp = accelerator.Allocate1D<int>(100000);
            var tempView = temp.View.AsContiguous();
            foreach (var none in new[] { buffer.View, made.View, full.View.SubView(1, 0) })
            {
                var flat = none.AsContiguous();
                accelerator.Initialize(stream, flat, 1);
                accelerator.Sequence(stream, flat, new Int32Sequencer());
                accelerator.RepeatedBatchedSequence(stream, flat, 3, 4, new Int32Sequencer());
                accelerator.Transform<int, AlgorithmNegate>(stream, flat, full.View.AsContiguous(), default);
                accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Exclusive)(stream, none, none, tempView);
                accelerator.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>()(stream, none, tempView);
                accelerator.CreateRadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense, AscendingInt32>()(stream, none, none, tempView);
                if (await accelerator.ReduceAsync<int, AddInt32>(stream, flat) is var sum && sum != 0) throw new Exception($"the sum of nothing is {sum}");
                if (await accelerator.ReduceAsync<int, MaxInt32>(stream, flat) is var max && max != int.MinValue) throw new Exception($"the maximum of nothing is {max}");
                if (await accelerator.UniqueAsync<int, global::ILGPU.Algorithms.ComparisonOperations.ComparisonInt32>(stream, flat) is var unique && unique != 0) throw new Exception($"nothing has {unique} different elements");
            }
            SameElements("the elements beside the empty view", await ReadAllAsync(full.View.AsContiguous()), i => i + 5);
            // working memory for nothing, and for more than 2^31 bytes of pairs
            foreach (int size in new int[] { accelerator.ComputeRadixSortTempStorageSize<int, AscendingInt32>(0), accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(0), accelerator.ComputePermutationTempStorageSize<int>(0) })
                if (size < 0 || size > 1 << 26) throw new Exception($"nothing needs {size} ints of working memory");
            int pairs = accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(300_000_000);
            if (accelerator.AcceleratorType != AcceleratorType.WebGL && pairs < 1_200_000_000) throw new Exception($"300 million pairs need {pairs} ints of working memory");
            // no buffer at all is a mistake
            try { accelerator.Initialize(stream, default(ArrayView<int>), 1); }
            catch (ArgumentNullException) { return; }
            throw new Exception("a view without a buffer was taken");
        });
    }
}
