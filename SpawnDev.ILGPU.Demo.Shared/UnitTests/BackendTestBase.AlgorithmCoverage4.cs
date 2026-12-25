using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Algorithms.Sequencers;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Part 4: views with a stride (the length of such a view is the length of the memory behind it), one shared value, page-locked arrays.
    public abstract partial class BackendTestBase
    {
        [TestMethod]
        public async Task Algorithms_ViewsWithAStride() => await RunTest(async accelerator =>
        {
            var stream = accelerator.DefaultStream; var stride = new Stride1D.General(3); const int gap = -77;
            foreach (int n in new[] { 1, 2, 50, 1000 })
            {
                using var target = accelerator.Allocate1D<int, Stride1D.General>(n, stride); var all = target.View.BaseView;
                using var source = accelerator.Allocate1D<int, Stride1D.General>(n, stride);
                using var dense = accelerator.Allocate1D<int>(n);
                static int Value(int i) => i % 7 - 3;
                source.View.BaseView.CopyFromCPU(Enumerable.Range(0, (int)source.View.BaseView.Length).Select(i => i % 3 == 0 ? Value(i / 3) : 1000000).ToArray());
                // every third element is written, and nothing between them
                async Task Written(string what, Func<int, int> expected) => SameElements($"{what} of {n}", await ReadAllAsync(all), i => i % 3 == 0 ? expected(i / 3) : gap);
                void Clear() => accelerator.Initialize(stream, all, gap);

                Clear(); accelerator.Initialize(stream, target.View, 9);
                await Written("Initialize", _ => 9);
                Clear(); accelerator.Sequence(stream, target.View, new Int32Sequencer());
                await Written("Sequence", i => i);
                Clear(); accelerator.RepeatedSequence(stream, target.View, 7, new Int32Sequencer());
                await Written("RepeatedSequence", i => i % 7);
                Clear(); accelerator.BatchedSequence(stream, target.View, 5, new Int32Sequencer());
                await Written("BatchedSequence", i => i / 5);
                Clear(); accelerator.Transform<int, Stride1D.General, AlgorithmNegate>(stream, source.View, target.View, default);
                await Written("Transform", i => ~Value(i));

                int sum = Enumerable.Range(0, n).Sum(Value), found = await accelerator.ReduceAsync<int, Stride1D.General, AddInt32>(stream, source.View);
                if (found != sum) throw new Exception($"Reduce of {n}: {found}, expected {sum}");
                using var temp = accelerator.Allocate1D<int>(accelerator.ComputeScanTempStorageSize<int>(n));
                accelerator.CreateScan<int, Stride1D.General, Stride1D.Dense, AddInt32>(ScanKind.Inclusive)(stream, source.View, dense.View, temp.View.AsContiguous());
                SameElements($"the inclusive scan of {n}", await ReadAllAsync(dense.View.AsContiguous()), i => Enumerable.Range(0, i + 1).Sum(Value));
                Clear(); accelerator.CreateScan<int, Stride1D.General, Stride1D.General, AddInt32>(ScanKind.Exclusive)(stream, source.View, target.View, temp.View.AsContiguous());
                await Written("the exclusive scan", i => Enumerable.Range(0, i).Sum(Value));

                // sorts: the elements between are neither sorted nor overwritten
                static int Key(int i) => (i * 7919 + 13) % 1009 - 500;
                var keys = Enumerable.Range(0, (int)all.Length).Select(i => i % 3 == 0 ? Key(i / 3) : gap).ToArray();
                var sorted = Enumerable.Range(0, n).OrderBy(Key).ToArray();   // stable, as a radix sort
                all.CopyFromCPU(keys);
                using var sortTemp = accelerator.Allocate1D<int>(accelerator.ComputeRadixSortTempStorageSize<int, AscendingInt32>(n));
                accelerator.CreateRadixSort<int, Stride1D.General, AscendingInt32>()(stream, target.View, sortTemp.View.AsContiguous());
                await Written("the sort", i => Key(sorted[i]));
                all.CopyFromCPU(keys); accelerator.Sequence(stream, dense.View, new Int32Sequencer());
                using var pairTemp = accelerator.Allocate1D<int>(accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(n));
                accelerator.CreateRadixSortPairs<int, Stride1D.General, int, Stride1D.Dense, AscendingInt32>()(stream, target.View, dense.View, pairTemp.View.AsContiguous());
                await Written("the sort of pairs", i => Key(sorted[i]));
                SameElements($"the values of the sort of pairs of {n}", await ReadAllAsync(dense.View.AsContiguous()), i => sorted[i]);
            }
        });

        public struct SharedPair { public int A; public float B; }

        static void SharedValueKernel(ArrayView<int> ints, ArrayView<float> floats, ArrayView<long> longs)
        {
            ref int plain = ref SharedMemory.Allocate<int>();
            ref int counter = ref SharedMemory.Allocate<int>();
            ref float real = ref SharedMemory.Allocate<float>();
            ref long wide = ref SharedMemory.Allocate<long>();
            ref var pair = ref SharedMemory.Allocate<SharedPair>();
            if (Group.IsFirstThread)
            {
                plain = Grid.IdxX * 100 + 5; counter = 7; real = Grid.IdxX + 0.25f; wide = (3L << 40) + Grid.IdxX;
                pair.A = Grid.IdxX * 10; pair.B = 0.5f;
            }
            Group.Barrier();
            int i = Grid.GlobalIndex.X;
            Atomic.Add(ref counter, Group.IdxX);
            Group.Barrier();
            ints[i] = plain + 1000 * counter;
            floats[i] = real + pair.A + pair.B;
            longs[i] = wide;
        }

        // ref SharedMemory.Allocate<T>(), without a length
        [TestMethod]
        public async Task GroupModel_OneSharedValue() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            const int groups = 3, size = 16; int sum = 7 + size * (size - 1) / 2;
            using var ints = accelerator.Allocate1D<int>(groups * size); using var floats = accelerator.Allocate1D<float>(groups * size); using var longs = accelerator.Allocate1D<long>(groups * size);
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<float>, ArrayView<long>>(SharedValueKernel)(new KernelConfig(groups, size), ints.View, floats.View, longs.View);
            SameElements("ints", await ReadAllAsync(ints.View.AsContiguous()), i => i / size * 100 + 5 + 1000 * sum);
            SameElements("floats", await ReadAllAsync(floats.View.AsContiguous()), i => i / size + 0.25f + i / size * 10 + 0.5f);
            SameElements("longs", await ReadAllAsync(longs.View.AsContiguous()), i => (3L << 40) + i / size);
        });

        const int AllOfTheTile = 32768 / sizeof(int);

        static void AllSharedIntsKernel(ArrayView<int> output, ArrayView<int> rounds)
        {
            var tile = SharedMemory.Allocate<int>(AllOfTheTile); int me = Group.IdxX, sum = 0;
            for (int i = me; i < AllOfTheTile; i += Group.Dimension.X) tile[i] = i * 3 - 7;
            Group.Barrier();
            for (int r = 0; r < rounds[0]; r++)
            {
                sum += tile[(me + r * 16) % AllOfTheTile];
                Group.Barrier();
                if (rounds[r + 1] > 0) { tile[me] += rounds[r + 1]; Group.Barrier(); sum += tile[0]; Group.Barrier(); }
            }
            output[Grid.GlobalIndex.X] = sum + tile[AllOfTheTile - 1 - me];
        }

        static void AllSharedFloatsKernel(ArrayView<int> output, ArrayView<int> rounds)
        {
            var left = SharedMemory.Allocate<float>(AllOfTheTile / 2); var right = SharedMemory.Allocate<float>(AllOfTheTile / 2); int me = Group.IdxX; float sum = 0;
            for (int i = me; i < AllOfTheTile / 2; i += Group.Dimension.X) { left[i] = i * 3 - 7; right[i] = (i + AllOfTheTile / 2) * 3 - 7; }
            Group.Barrier();
            for (int r = 0; r < rounds[0]; r++)
            {
                sum += left[(me + r * 16) % AllOfTheTile];
                Group.Barrier();
                if (rounds[r + 1] > 0) { left[me] += rounds[r + 1]; Group.Barrier(); sum += left[0]; Group.Barrier(); }
            }
            output[Grid.GlobalIndex.X] = (int)(sum + right[AllOfTheTile / 2 - 1 - me]);
        }

        // A kernel that uses all of a device's 32 KB, with a loop and a branch that depend on a buffer and hold barriers: WebGPU needs flags in shared memory for them
        [TestMethod]
        public async Task SharedMemory_AllOfIt() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            if (accelerator.MaxSharedMemoryPerGroup < 32768) throw new UnsupportedTestException($"the device has {accelerator.MaxSharedMemoryPerGroup} bytes of shared memory");
            const int groups = 3, size = 16; int[] rounds = [5, 0, 11, 0, 100, 3];
            var tile = Enumerable.Range(0, AllOfTheTile).Select(i => i * 3 - 7).ToArray(); var sums = new int[size];
            for (int r = 0; r < rounds[0]; r++)
            {
                for (int t = 0; t < size; t++) sums[t] += tile[t + r * 16];
                if (rounds[r + 1] <= 0) continue;
                for (int t = 0; t < size; t++) tile[t] += rounds[r + 1];
                for (int t = 0; t < size; t++) sums[t] += tile[0];
            }
            using var input = accelerator.Allocate1D(rounds); using var output = accelerator.Allocate1D<int>(groups * size);
            foreach (var (name, kernel) in new (string, Action<ArrayView<int>, ArrayView<int>>)[] { ("ints", AllSharedIntsKernel), ("floats", AllSharedFloatsKernel) })
            {
                output.View.MemSetToZero();
                accelerator.LoadStreamKernel(kernel)(new KernelConfig(groups, size), output.View, input.View);
                SameElements(name, await ReadAllAsync(output.View.AsContiguous()), i => sums[i % size] + tile[AllOfTheTile - 1 - i % size]);
            }
        });

        static int StepsOf(int warp) => warp * 5 % 7;
        static int SumOf(int steps) => steps * (steps + 1) / 2;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int WarpSteps(int steps)
        {
            int done = 0;
            for (int i = 0; i < steps; i++) { Warp.Barrier(); done += i + 1; }
            return done;
        }

        static void WarpsEndKernel(ArrayView<int> output, ArrayView<int> warpSizes)
        {
            int warp = Group.IdxX / Warp.WarpSize, done = 0;
            for (int i = 0, steps = StepsOf(warp); i < steps; i++) { Warp.Barrier(); done += i + 1; }
            output[Grid.GlobalIndex.X] = done * 1000 + warp; warpSizes[Grid.GlobalIndex.X] = Warp.WarpSize;
        }

        static void WarpsMeetKernel(ArrayView<int> output, ArrayView<int> warpSizes)
        {
            var shared = SharedMemory.Allocate<int>(64); int me = Group.IdxX, sum = 0;
            for (int round = 0; round < 3; round++)
            {
                int done = 0;
                for (int i = 0, steps = StepsOf(me / Warp.WarpSize + round); i < steps; i++) { Warp.Barrier(); done += i + 1; }
                shared[me] = done + 100 * (round + 1);
                Group.Barrier();
                sum = sum * 3 + shared[Group.DimX - 1 - me];
                Group.Barrier();
            }
            output[Grid.GlobalIndex.X] = sum; warpSizes[Grid.GlobalIndex.X] = Warp.WarpSize;
        }

        static void WarpsMeetFunctionKernel(ArrayView<int> output, ArrayView<int> warpSizes)
        {
            var shared = SharedMemory.Allocate<int>(64); int me = Group.IdxX, sum = 0;
            for (int round = 0; round < 3; round++)
            {
                shared[me] = WarpSteps(StepsOf(me / Warp.WarpSize + round)) + 100 * (round + 1);
                Group.Barrier();
                sum = sum * 3 + shared[Group.DimX - 1 - me];
                Group.Barrier();
            }
            output[Grid.GlobalIndex.X] = sum; warpSizes[Grid.GlobalIndex.X] = Warp.WarpSize;
        }

        // Each warp takes its own number of steps with a barrier of the warp: it may end before the others, and it waits for them at a barrier of the group
        [TestMethod]
        public async Task GroupModel_WarpsWithDifferentSteps() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator is global::ILGPU.Runtime.OpenCL.CLAccelerator { Capabilities.SubGroups: false }) throw new UnsupportedTestException("the OpenCL device has no sub-groups");
            const int groups = 3; int size = Math.Min(64, accelerator.MaxNumThreadsPerGroup);
            using var output = accelerator.Allocate1D<int>(groups * size); using var warpSizes = accelerator.Allocate1D<int>(groups * size);
            async Task Check(string name, Action<ArrayView<int>, ArrayView<int>> kernel, Func<int, int, int> expected)
            {
                output.MemSetToZero(); warpSizes.MemSetToZero();
                accelerator.LoadStreamKernel(kernel)(new KernelConfig(groups, size), output.View, warpSizes.View);
                var warp = await ReadAllAsync(warpSizes.View.AsContiguous());
                if (warp.Any(w => w < 1)) throw new Exception($"{name}: a warp has {warp.Min()} threads");
                SameElements(name, await ReadAllAsync(output.View.AsContiguous()), i => expected(i % size, warp[i]));
            }
            await Check("warps that end", WarpsEndKernel, (me, warp) => SumOf(StepsOf(me / warp)) * 1000 + me / warp);
            Func<int, int, int> met = (me, warp) => Enumerable.Range(0, 3).Aggregate(0, (sum, round) => sum * 3 + SumOf(StepsOf((size - 1 - me) / warp + round)) + 100 * (round + 1));
            await Check("warps that meet", WarpsMeetKernel, met);
            await Check("warps that meet, steps in a function", WarpsMeetFunctionKernel, met);
        });

        // An array for uploads, which a GPU with drivers for it reads by itself; everywhere else it is ordinary memory
        [TestMethod]
        public async Task Memory_PageLockedArrays_ToTheDevice() => await RunTest(async accelerator =>
        {
            const int n = 1000; using var stream = accelerator.CreateStream();
            using var line = accelerator.AllocatePageLocked1D<float>(n); using var plane = accelerator.AllocatePageLocked2D<int>(new LongIndex2D(20, 30)); using var none = accelerator.AllocatePageLocked1D<int>(0);
            for (int i = 0; i < n; i++) line[i] = i * 0.5f;
            for (int x = 0; x < 20; x++) for (int y = 0; y < 30; y++) plane[x, y] = x * 100 + y;
            using var lines = accelerator.Allocate1D<float>(n + 2); using var planes = accelerator.Allocate1D<int>(600);
            lines.MemSetToZero(stream);
            lines.View.SubView(1, n).AsContiguous().CopyFrom(stream, line.ArrayView); planes.View.AsContiguous().CopyFrom(stream, plane.ArrayView);
            await stream.SynchronizeAsync();
            SameElements("the line", await ReadAllAsync(lines.View.AsContiguous()), i => i == 0 || i == n + 1 ? 0f : (i - 1) * 0.5f);
            var rows = plane.Span.ToArray(); SameElements("the plane", await ReadAllAsync(planes.View.AsContiguous()), i => rows[i]);
            if (none.Length != 0) throw new Exception($"an array without elements has {none.Length}");
        });
    }
}
