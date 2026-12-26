using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.MatrixOperations;
using ILGPU.Algorithms.Random;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Part 2: functions called inside kernels, sparse matrices, and work on several streams.
    public abstract partial class BackendTestBase
    {
        // SplitMix64: the first numbers of a XorShift with a small seed are not even
        static ulong AlgorithmSeed(int index)
        {
            ulong z = (ulong)(index + 1) * 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        static void AlgorithmRangesKernel(Index1D index, ArrayView<int> ints, ArrayView<float> floats, ArrayView<long> longs, ArrayView<double> doubles)
        {
            var random = new XorShift128Plus(AlgorithmSeed(2 * index.X), AlgorithmSeed(2 * index.X + 1));
            ints[index] = RandomExtensions.Next(ref random, -50, 70);
            floats[index] = RandomExtensions.Next(ref random, -2f, 6f);
            longs[index] = RandomExtensions.Next(ref random, 5L, 5L + (1L << 44));
            doubles[index] = RandomExtensions.Next(ref random, 10.0, 11.0);
        }

        static void AlgorithmSmallRangesKernel(Index1D index, ArrayView<int> ints, ArrayView<long> longs)
        {
            var random = new XorShift64Star(AlgorithmSeed(index.X));
            ints[index] = RandomExtensions.Next(ref random, 0, 1 << 20);
            longs[index] = RandomExtensions.Next(ref random, -3L, 4L);
        }

        // Sums and extremes of 16-bit floats: on a stream of one's own, with a stride, of nothing. The sums are exact in 16 bits
        [TestMethod]
        public async Task Algorithms_ReduceHalf() => await RunTest(async accelerator =>
        {
            using var own = accelerator.CreateStream();
            using var result = accelerator.Allocate1D<global::ILGPU.Half>(3); var results = result.View.AsContiguous();
            var add = accelerator.CreateReduction<global::ILGPU.Half, Stride1D.Dense, AddHalf>();
            var max = accelerator.CreateReduction<global::ILGPU.Half, Stride1D.Dense, MaxHalf>();
            var min = accelerator.CreateReduction<global::ILGPU.Half, Stride1D.Dense, MinHalf>();
            var addStrided = accelerator.CreateReduction<global::ILGPU.Half, Stride1D.General, AddHalf>();
            foreach (int n in accelerator.AcceleratorType == AcceleratorType.CPU ? new[] { 1, 100, 3000 } : new[] { 1, 100, 3000, 100_000 })
            {
                var data = new global::ILGPU.Half[n]; float sum = 0, largest = float.MinValue, smallest = float.MaxValue, third = 0;
                for (int i = 0; i < n; i++)
                {
                    float v = i == n / 2 ? 700f : i == n / 3 ? -300f : ((i * 7) % 5 - 2) * 0.5f;
                    data[i] = (global::ILGPU.Half)v; sum += v; largest = Math.Max(largest, v); smallest = Math.Min(smallest, v); if (i % 3 == 0) third += v;
                }
                using var source = accelerator.Allocate1D(data);
                foreach (var stream in new[] { accelerator.DefaultStream, own })
                {
                    result.View.CopyFromCPU(new global::ILGPU.Half[3]); await accelerator.SynchronizeAsync();
                    add(stream, source.View, results.SubView(0, 1)); max(stream, source.View, results.SubView(1, 1)); min(stream, source.View, results.SubView(2, 1));
                    await stream.SynchronizeAsync();
                    var got = await ReadAllAsync(results);
                    if ((float)got[0] != sum || (float)got[1] != largest || (float)got[2] != smallest)
                        throw new Exception($"{n} halves: sum {(float)got[0]}, largest {(float)got[1]}, smallest {(float)got[2]}, expected {sum}, {largest}, {smallest}");
                    addStrided(stream, new ArrayView1D<global::ILGPU.Half, Stride1D.General>(source.View.AsContiguous(), (n + 2) / 3, new Stride1D.General(3)), results.SubView(0, 1));
                    await stream.SynchronizeAsync();
                    if ((float)(await ReadAllAsync(results))[0] is var every && every != third) throw new Exception($"every third of {n} halves: sum {every}, expected {third}");
                }
                add(own, source.View.SubView(0, 0), results.SubView(0, 1)); max(own, source.View.SubView(0, 0), results.SubView(1, 1)); await own.SynchronizeAsync();
                var none = await ReadAllAsync(results);
                if ((float)none[0] != 0 || none[1] != default(MaxHalf).Identity) throw new Exception($"of nothing: sum {(float)none[0]}, largest {(float)none[1]}");
            }
        });

        // An operation no backend knows: products of odd numbers, which wrap around and are never 0
        readonly struct OwnProduct : IScanReduceOperation<int>, AtomicOperations.IAtomicOperation<int>
        {
            public string CLCommand => "";
            public int Identity => 1;
            public int Apply(int first, int second) => first * second;
            public int Operation(int current, int value) => current * value;
            public void AtomicApply(ref int target, int value) => Atomic.MakeAtomic(ref target, value, default(OwnProduct), default(AtomicOperations.CompareExchangeInt32));
        }

        // A reduction and scans of the library with it. OpenCL refused such operations up to 5.4.100
        [TestMethod]
        public async Task Algorithms_OwnOperation() => await RunTest(async accelerator =>
        {
            var reduce = accelerator.CreateReduction<int, Stride1D.Dense, OwnProduct>();
            using var result = accelerator.Allocate1D<int>(1);
            foreach (int n in accelerator.AcceleratorType == AcceleratorType.CPU ? new[] { 1, 100, 3000 } : new[] { 1, 100, 3000, 100_000 })
            {
                var data = new int[n]; var before = new int[n + 1]; before[0] = 1;
                for (int i = 0; i < n; i++) { data[i] = i * 2 + 3; before[i + 1] = before[i] * data[i]; }
                using var source = accelerator.Allocate1D(data); using var target = accelerator.Allocate1D<int>(n);
                reduce(accelerator.DefaultStream, source.View, result.View.AsContiguous());
                await accelerator.SynchronizeAsync();
                int product = (await ReadAllAsync(result.View.AsContiguous()))[0];
                if (product != before[n]) throw new Exception($"the product of {n} numbers is {product}, expected {before[n]}");
                using var temp = accelerator.Allocate1D<int>(accelerator.ComputeScanTempStorageSize<int>(n));
                foreach (var kind in new[] { ScanKind.Inclusive, ScanKind.Exclusive })
                {
                    accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, OwnProduct>(kind)(accelerator.DefaultStream, source.View, target.View, temp.View.AsContiguous());
                    await accelerator.SynchronizeAsync();
                    SameElements($"{kind} scan of {n}", await ReadAllAsync(target.View.AsContiguous()), i => before[kind == ScanKind.Inclusive ? i + 1 : i]);
                }
            }
        });

        // Removes consecutive duplicates: random runs, one run, no duplicates; sizes around the 16 elements of a thread, a row of a group and a group
        [TestMethod]
        public async Task Algorithms_Unique() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            await UniqueCase<int, global::ILGPU.Algorithms.ComparisonOperations.ComparisonInt32>(accelerator, v => v * 7 - 100);
            await UniqueCase<long, global::ILGPU.Algorithms.ComparisonOperations.ComparisonInt64>(accelerator, v => v * 0x1_0000_0001L);
            await UniqueCase<float, global::ILGPU.Algorithms.ComparisonOperations.ComparisonFloat>(accelerator, v => v * 0.25f);
            await UniqueCase<byte, global::ILGPU.Algorithms.ComparisonOperations.ComparisonUInt8>(accelerator, v => (byte)v);
        });

        static async Task UniqueCase<T, TComparison>(Accelerator accelerator, Func<int, T> make)
            where T : unmanaged, IEquatable<T> where TComparison : struct, global::ILGPU.Algorithms.ComparisonOperations.IComparisonOperation<T>
        {
            var unique = accelerator.CreateUnique<T, TComparison>(); var random = new Random(31);
            int largest = accelerator.AcceleratorType == AcceleratorType.CPU ? 5000 : typeof(T) == typeof(int) ? 300_000 : 20_000;
            foreach (int n in new[] { 1, 2, 15, 16, 17, 33, 255, 4096, 4097, 5000, 20_000, 300_000 })
            {
                if (n > largest) break;
                foreach (int longest in new[] { 1, 5, 40, int.MaxValue })
                {
                    var data = new T[n]; int value = 0;
                    for (int i = 0, left = 0; i < n; i++)
                    {
                        if (left-- == 0) { value++; left = longest == int.MaxValue ? n : random.Next(longest); }
                        data[i] = make(value);
                    }
                    var expected = new System.Collections.Generic.List<T>();
                    for (int i = 0; i < n; i++) if (i == 0 || !data[i].Equals(data[i - 1])) expected.Add(data[i]);
                    using var buffer = accelerator.Allocate1D(data); using var count = accelerator.Allocate1D<long>(1);
                    using var temp = accelerator.Allocate1D<int>(accelerator.ComputeUniqueTempStorageSize<T>(n));
                    unique(accelerator.DefaultStream, buffer.View.AsContiguous(), count.View.AsContiguous(), temp.View.AsContiguous());
                    var gotCount = await ReadAllAsync(count.View.AsContiguous()); var got = await ReadAllAsync(buffer.View.AsContiguous());
                    string what = $"{typeof(T).Name}, {n} elements in runs of up to {longest}";
                    if (gotCount[0] != expected.Count) throw new Exception($"{what}: {gotCount[0]} are left, expected {expected.Count}");
                    for (int i = 0; i < expected.Count; i++) if (!got[i].Equals(expected[i])) throw new Exception($"{what}: element {i} is {got[i]}, expected {expected[i]}");
                }
            }
        }

        [TestMethod]
        public async Task Algorithms_RandomRanges() => await RunTest(async accelerator =>
        {
            const int n = 20000;
            using var ints = accelerator.Allocate1D<int>(n); using var floats = accelerator.Allocate1D<float>(n); using var longs = accelerator.Allocate1D<long>(n); using var doubles = accelerator.Allocate1D<double>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>, ArrayView<double>>(AlgorithmRangesKernel)(n, ints.View, floats.View, longs.View, doubles.View);
            void Even(string what, IEnumerable<int> places, int count)
            {
                var got = new int[count]; foreach (int p in places) got[p]++;
                double expected = n / (double)count, allowed = 7 * Math.Sqrt(expected);
                if (got.Any(c => Math.Abs(c - expected) > allowed)) throw new Exception($"{what}: not even, {got.Min()} to {got.Max()} instead of {expected}");
            }
            var i32 = await ReadAllAsync(ints.View.AsContiguous());
            if (i32.Any(v => v < -50 || v >= 70)) throw new Exception($"ints from {i32.Min()} to {i32.Max()} instead of -50 to 69");
            Even("ints", i32.Select(v => v + 50), 120);
            var f32 = await ReadAllAsync(floats.View.AsContiguous());
            if (f32.Any(v => !(v >= -2f && v <= 6f))) throw new Exception($"floats from {f32.Min()} to {f32.Max()} instead of -2 to 6");
            Even("floats", f32.Select(v => Math.Min((int)((v + 2f) * 2f), 15)), 16);
            var i64 = await ReadAllAsync(longs.View.AsContiguous());
            if (i64.Any(v => v < 5 || v >= 5 + (1L << 44))) throw new Exception($"longs from {i64.Min()} to {i64.Max()}");
            Even("longs", i64.Select(v => (int)((v - 5) >> 40)), 16);
            // a float has 24 bits: a long that came from one has the same low bits every time
            Even("the low bits of longs", i64.Select(v => (int)((v - 5) >> 4 & 63)), 64);
            var f64 = await ReadAllAsync(doubles.View.AsContiguous());
            if (f64.Any(v => !(v >= 10.0 && v <= 11.0))) throw new Exception($"doubles from {f64.Min()} to {f64.Max()} instead of 10 to 11");
            Even("doubles", f64.Select(v => Math.Min((int)((v - 10) * 16), 15)), 16);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(AlgorithmSmallRangesKernel)(n, ints.View, longs.View);
            Even("ints of a large range", (await ReadAllAsync(ints.View.AsContiguous())).Select(v => v >> 14), 64);
            i64 = await ReadAllAsync(longs.View.AsContiguous());
            if (i64.Any(v => v < -3 || v >= 4)) throw new Exception($"longs from {i64.Min()} to {i64.Max()} instead of -3 to 3");
            Even("longs of a small range", i64.Select(v => (int)(v + 3)), 7);
        });

        static void AlgorithmGroupSortKernel(ArrayView<int> values, ArrayView<int> sorted)
        {
            var memory = SharedMemory.GetDynamic<byte>();
            int i = Grid.GlobalIndex.X;
            sorted[i] = GroupExtensions.RadixSort<int, AscendingInt32>(values[i], memory);
        }

        [TestMethod]
        public async Task Algorithms_SortInsideAGroup() => await RunTest(accelerator => SortInsideAGroup(accelerator, 16, 64, 256));

        /// <summary>Groups of one and two threads. (PoCL 6 cannot run a group operation in them: Scripts/ConsoleTests leaves this test out there.)</summary>
        [TestMethod]
        public async Task Algorithms_SortInsideASmallGroup() => await RunTest(accelerator => SortInsideAGroup(accelerator, 1, 2));

        static async Task SortInsideAGroup(Accelerator accelerator, params int[] groupSizes)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            foreach (int groupSize in groupSizes.Where(g => g <= accelerator.MaxNumThreadsPerGroup))
            {
                const int groups = 3;
                var data = Enumerable.Range(0, groups * groupSize).Select(i => (int)(i * 2654435761L % 2003) - 1000).ToArray();
                using var values = accelerator.Allocate1D(data); using var sorted = accelerator.Allocate1D<int>(data.Length);
                int bytes = accelerator.ComputeGroupWideRadixSortSharedMemorySize<int>(groupSize);
                accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(AlgorithmGroupSortKernel)(new KernelConfig(groups, groupSize, SharedMemoryConfig.RequestDynamic<byte>(bytes)), values.View, sorted.View);
                var got = await ReadAllAsync(sorted.View.AsContiguous());
                for (int g = 0; g < groups; g++)
                {
                    var expected = data.Skip(g * groupSize).Take(groupSize).OrderBy(v => v).ToArray();
                    SameElements($"group {g} of {groupSize} threads", got.Skip(g * groupSize).Take(groupSize).ToArray(), i => expected[i]);
                }
            }
        }

        static void AlgorithmWarpSortKernel(ArrayView<int> values, ArrayView<int> sorted, ArrayView<int> lanes, ArrayView<int> warps)
        {
            int i = Grid.GlobalIndex.X;
            sorted[i] = WarpExtensions.RadixSort<int, AscendingInt32>(values[i]);
            lanes[i] = Warp.LaneIdx; warps[i] = Warp.WarpIdx;
        }

        [TestMethod]
        public async Task Algorithms_SortInsideAWarp() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator.AcceleratorType == AcceleratorType.OpenCL && !accelerator.SupportsWarpShuffle()) throw new UnsupportedTestException("the OpenCL device has no subgroup shuffle");
            int groupSize = Math.Min(64, accelerator.MaxNumThreadsPerGroup);
            var data = Enumerable.Range(0, 2 * groupSize).Select(i => (int)(i * 2654435761L % 2003) - 1000).ToArray();
            using var values = accelerator.Allocate1D(data); using var sorted = accelerator.Allocate1D<int>(data.Length); using var lanes = accelerator.Allocate1D<int>(data.Length); using var warps = accelerator.Allocate1D<int>(data.Length);
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(AlgorithmWarpSortKernel)(new KernelConfig(2, groupSize), values.View, sorted.View, lanes.View, warps.View);
            var got = await ReadAllAsync(sorted.View.AsContiguous()); var lane = await ReadAllAsync(lanes.View.AsContiguous()); var warp = await ReadAllAsync(warps.View.AsContiguous());
            foreach (var one in Enumerable.Range(0, data.Length).GroupBy(i => (i / groupSize, warp[i])))
            {
                var threads = one.OrderBy(i => lane[i]).ToArray(); var expected = threads.Select(i => data[i]).OrderBy(v => v).ToArray();
                SameElements($"warp {one.Key} of {threads.Length} threads", threads.Select(i => got[i]).ToArray(), i => expected[i]);
            }
        });

        static void AlgorithmPermuteKernel<T>(ArrayView<T> values, RNGView<XorShift64Star> random, ArrayView<T> ofGroup) where T : unmanaged
        {
            var memory = SharedMemory.GetDynamic<byte>();
            int i = Grid.GlobalIndex.X;
            ofGroup[i] = GroupExtensions.Permute(values[i], memory, random);
        }

        static void AlgorithmWarpPermuteKernel(ArrayView<int> values, RNGView<XorShift64Star> random, ArrayView<int> ofWarp, ArrayView<int> warps)
        {
            int i = Grid.GlobalIndex.X;
            ofWarp[i] = WarpExtensions.Permute(values[i], random); warps[i] = Warp.WarpIdx;
        }

        [TestMethod]
        public async Task Algorithms_PermuteInsideAGroup() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            await PermuteInsideAGroup(accelerator, i => 3 * i, 16, 64, 256);
            // on WebGPU shared memory has one type, and the places are ints
            if (accelerator.AcceleratorType != AcceleratorType.WebGPU) await PermuteInsideAGroup(accelerator, i => (short)(3 * i), 16, 64, 256);
        });

        /// <summary>Groups of one and two threads. (Too few for PoCL 6, as in <see cref="Algorithms_SortInsideASmallGroup"/>.)</summary>
        [TestMethod]
        public async Task Algorithms_PermuteInsideASmallGroup() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            await PermuteInsideAGroup(accelerator, i => 3 * i, 1, 2);
        });

        static async Task PermuteInsideAGroup<T>(Accelerator accelerator, Func<int, T> value, params int[] groupSizes) where T : unmanaged
        {
            const int groups = 3;
            foreach (int groupSize in groupSizes.Where(g => g <= accelerator.MaxNumThreadsPerGroup))
            {
                using var rng = RNG.Create<XorShift64Star>(accelerator, new System.Random(17), groups * groupSize);
                using var values = accelerator.Allocate1D(Enumerable.Range(0, groups * groupSize).Select(value).ToArray()); using var result = accelerator.Allocate1D<T>(groups * groupSize);
                int bytes = accelerator.ComputeGroupWidePermutationSharedMemorySize<T>(groupSize);
                accelerator.LoadStreamKernel<ArrayView<T>, RNGView<XorShift64Star>, ArrayView<T>>(AlgorithmPermuteKernel)(
                    new KernelConfig(groups, groupSize, SharedMemoryConfig.RequestDynamic<byte>(bytes)), values.View, rng.GetView(groups * groupSize), result.View);
                var got = await ReadAllAsync(result.View.AsContiguous());
                int moved = Enumerable.Range(0, got.Length).Count(i => !got[i].Equals(value(i)));
                for (int g = 0; g < groups; g++) SameElements($"group {g} of {groupSize} threads, {typeof(T).Name}", got.Skip(g * groupSize).Take(groupSize).OrderBy(v => v).ToArray(), i => value(g * groupSize + i));
                if (groupSize > 2 && moved < got.Length / 2) throw new Exception($"only {moved} of {got.Length} values moved in groups of {groupSize}");
            }
        }

        [TestMethod]
        public async Task Algorithms_PermuteInsideAWarp() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator.AcceleratorType == AcceleratorType.OpenCL && !accelerator.SupportsWarpShuffle()) throw new UnsupportedTestException("the OpenCL device has no subgroup shuffle");
            int groupSize = Math.Min(64, accelerator.MaxNumThreadsPerGroup), n = 2 * groupSize;
            using var rng = RNG.Create<XorShift64Star>(accelerator, new System.Random(17), n);
            using var values = accelerator.Allocate1D(Enumerable.Range(0, n).Select(i => 3 * i).ToArray()); using var result = accelerator.Allocate1D<int>(n); using var warps = accelerator.Allocate1D<int>(n);
            accelerator.LoadStreamKernel<ArrayView<int>, RNGView<XorShift64Star>, ArrayView<int>, ArrayView<int>>(AlgorithmWarpPermuteKernel)(new KernelConfig(2, groupSize), values.View, rng.GetView(n), result.View, warps.View);
            var got = await ReadAllAsync(result.View.AsContiguous()); var warp = await ReadAllAsync(warps.View.AsContiguous());
            int moved = 0, longest = 0;
            foreach (var one in Enumerable.Range(0, n).GroupBy(i => (i / groupSize, warp[i])))
            {
                var expected = one.Select(i => 3 * i).OrderBy(v => v).ToArray(); longest = Math.Max(longest, expected.Length);
                SameElements($"warp {one.Key} of {expected.Length} threads", one.Select(i => got[i]).OrderBy(v => v).ToArray(), i => expected[i]);
                moved += one.Count(i => got[i] != 3 * i);
            }
            if (longest >= 8 && moved < n / 2) throw new Exception($"only {moved} of {n} values moved in warps of {longest}");
        });

        [TestMethod]
        public async Task Algorithms_SparseMatrix() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomics");
            const int rows = 37, columns = 50, leftRows = 29;
            var stream = accelerator.DefaultStream;
            var matrix = new float[rows, columns]; var left = new float[leftRows, columns]; var mask = new int[leftRows, rows];
            for (int r = 0; r < rows; r++) for (int c = 0; c < columns; c++) if ((r * 7 + c * 13) % 5 == 0 && r != 11) matrix[r, c] = (r + 2 * c) % 9 - 4;
            for (int r = 0; r < leftRows; r++) for (int c = 0; c < columns; c++) left[r, c] = (3 * r + c) % 7 - 3;
            for (int r = 0; r < leftRows; r++) for (int c = 0; c < rows; c++) mask[r, c] = (r * 3 + c) % 4 == 0 ? 0 : 1;
            using var input = accelerator.Allocate2DDenseY(matrix); using var counts = accelerator.Allocate1D<int>(rows); using var temp = accelerator.Allocate1D<int>(1);
            var entries = Enumerable.Range(0, rows).Select(r => Enumerable.Range(0, columns).Where(c => Math.Abs(matrix[r, c]) > 0.5f).ToArray()).ToArray();
            int most = entries.Max(e => e.Length);
            using var neighbors = accelerator.Allocate2DDenseY<int>(new LongIndex2D(rows, most)); using var weights = accelerator.Allocate2DDenseY<float>(new LongIndex2D(rows, most));
            int asked = -1;
            var shape = await accelerator.CreateSparseMatrixShapeConverterAsync<float, FloatEpsPredicate<Stride2D.DenseY>, Stride2D.DenseY>(temp.View.AsContiguous())(
                stream, input.View, new FloatEpsPredicate<Stride2D.DenseY>(input.View, 0.5f), counts.View.AsContiguous(), max => { asked = max; return neighbors.View; });
            if (asked != most) throw new Exception($"the longest row has {asked} entries, expected {most}");
            SameElements("entries per row", await ReadAllAsync(counts.View.AsContiguous()), r => entries[r].Length);
            var sparse = accelerator.ComputeSparseMatrixView(stream, input.View, shape, weights.View);
            var places = await ReadAllAsync(neighbors.View.AsContiguous()); var values = await ReadAllAsync(weights.View.AsContiguous());
            for (int r = 0; r < rows; r++)
                for (int e = 0; e < entries[r].Length; e++)
                    if (places[r * most + e] != entries[r][e] || values[r * most + e] != matrix[r, entries[r][e]])
                        throw new Exception($"row {r}, entry {e}: column {places[r * most + e]} with {values[r * most + e]}, expected {entries[r][e]} with {matrix[r, entries[r][e]]}");
            using var a = accelerator.Allocate2DDenseY(left); using var masks = accelerator.Allocate2DDenseY(mask); using var product = accelerator.Allocate2DDenseY<float>(new LongIndex2D(leftRows, rows));
            accelerator.Initialize(stream, product.View.AsContiguous(), -1000f);
            accelerator.MultiplySparseTransposedMatrixMasked(stream, new MaskPredicate<int, Stride2D.DenseY>(masks.View, 0), a.View, sparse, product.View);
            SameElements("the product", await ReadAllAsync(product.View.AsContiguous()), i =>
            {
                int r = i / rows, c = i % rows; if (mask[r, c] == 0) return -1000f;
                float sum = 0; foreach (int k in entries[c]) sum += left[r, k] * matrix[c, k]; return sum;
            });
        });

        static void AlgorithmFillKernel(Index1D index, ArrayView<int> target, int value) => target[index] = value * 1000 + index.X;

        [TestMethod]
        public async Task Algorithms_ConcurrentStreams() => await RunTest(async accelerator =>
        {
            foreach (int streams in new[] { 1, 3 })
            {
                using var processor = new ConcurrentStreamProcessor(accelerator, streams);
                if (processor.MaxNumConcurrentStreams != streams) throw new Exception($"{processor.MaxNumConcurrentStreams} streams instead of {streams}");
                var buffers = Enumerable.Range(0, 7).Select(_ => accelerator.Allocate1D<int>(100)).ToArray();
                try
                {
                    var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(AlgorithmFillKernel);
                    var used = new System.Collections.Concurrent.ConcurrentDictionary<AcceleratorStream, int>();
                    await processor.ProcessConcurrentlyAsync(buffers.Length, (stream, i) => { used.TryAdd(stream, i); kernel(stream, 100, buffers[i].View.AsContiguous(), i + 1); });
                    for (int b = 0; b < buffers.Length; b++) SameElements($"action {b} on {streams} streams", await ReadAllAsync(buffers[b].View.AsContiguous()), i => (b + 1) * 1000 + i);
                    if (used.Count > streams) throw new Exception($"{used.Count} streams were used instead of {streams}");
                }
                finally { foreach (var buffer in buffers) buffer.Dispose(); }
            }
        });
    }
}
