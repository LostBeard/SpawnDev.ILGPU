using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A launch over no threads does nothing, on every backend, and the launches around it are not disturbed. A list that can be empty needs no check then.
    public abstract partial class BackendTestBase
    {
        private static void EmptyLaunch1D(Index1D i, ArrayView<int> data, int add) => data[i] += add;

        private static void EmptyLaunch2D(Index2D i, ArrayView<int> data, int width) => data[i.Y * width + i.X] += 100;

        private static void EmptyLaunch3D(Index3D i, ArrayView<int> data, int width, int height) => data[(i.Z * height + i.Y) * width + i.X] += 1000;

        private static void EmptyLaunchGroups(ArrayView<int> data, int add) => data[Grid.GlobalIndex.X] += add;

        private static void EmptyLaunchGroupsWithABarrier(ArrayView<int> data, int add)
        {
            var shared = SharedMemory.Allocate<int>(16);
            shared[Group.IdxX] = data[Grid.GlobalIndex.X];
            Group.Barrier();
            data[Grid.GlobalIndex.X] = shared[Group.IdxX] + add;
        }

        private static async Task CheckEmptyLaunch(Accelerator accelerator, string what, int added, Action<ArrayView<int>, bool> launch)
        {
            const int count = 64;
            int[] start = Enumerable.Range(1, count).ToArray();
            using var data = accelerator.Allocate1D(start);
            launch(data.View, true);
            launch(data.View, false);
            launch(data.View, true);
            await accelerator.SynchronizeAsync();
            int[] result = await data.CopyToHostAsync<int>();
            for (int i = 0; i < count; i++)
            {
                if (result[i] != start[i] + added)
                    throw new Exception($"{what}: element {i} is {result[i]}, expected {start[i] + added}");
            }
        }

        [TestMethod]
        public async Task EmptyLaunch_DoesNothing() => await RunTest(async accelerator =>
        {
            var line = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(EmptyLaunch1D);
            await CheckEmptyLaunch(accelerator, "1D", 10, (data, empty) => line(empty ? 0 : 64, data, 10));
            await CheckEmptyLaunch(accelerator, "1D over an empty view", 10, (data, empty) =>
            {
                var view = empty ? data.SubView(0, 0) : data;
                line((Index1D)view.Length, view, 10);
            });
            if (accelerator.AcceleratorType != AcceleratorType.WebGL)      // no groups there
            {
                var fixedGroups = accelerator.LoadImplicitlyGroupedStreamKernel<Index1D, ArrayView<int>, int>(EmptyLaunch1D, 16);
                await CheckEmptyLaunch(accelerator, "1D in groups of 16", 20, (data, empty) => fixedGroups(empty ? 0 : 64, data, 20));
            }
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, int>(EmptyLaunch2D);
            await CheckEmptyLaunch(accelerator, "2D, no columns", 100, (data, empty) => plane(empty ? new Index2D(0, 8) : new Index2D(8, 8), data, 8));
            await CheckEmptyLaunch(accelerator, "2D, no rows", 100, (data, empty) => plane(empty ? new Index2D(8, 0) : new Index2D(8, 8), data, 8));
            var space = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<int>, int, int>(EmptyLaunch3D);
            await CheckEmptyLaunch(accelerator, "3D, no layers", 1000, (data, empty) => space(empty ? new Index3D(4, 4, 0) : new Index3D(4, 4, 4), data, 4, 4));
            await CheckEmptyLaunch(accelerator, "3D, nothing", 1000, (data, empty) => space(empty ? new Index3D(0, 0, 0) : new Index3D(4, 4, 4), data, 4, 4));

            // 64-bit atomics: WebGPU launches these kernels in portions
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) return;      // no atomics there
            var count = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<long>>(EmptyLaunchCount);
            using var threads = accelerator.Allocate1D(new long[1]);
            foreach (var size in new Index3D[] { new(4, 4, 0), new(4, 4, 4), new(0, 4, 4), new(4, 0, 4), new(0, 0, 0), new(4, 4, 2) }) count(size, threads.View);
            await accelerator.SynchronizeAsync();
            long total = (await threads.CopyToHostAsync<long>())[0];
            if (total != 96) throw new Exception($"64-bit atomics: {total} threads ran, expected 96");
        });

        private static void EmptyLaunchCount(Index3D index, ArrayView<long> threads) => Atomic.Add(ref threads[0], 1L);

        // A negative size is a mistake and has to be told, not a launch of thousands of millions of threads (an unsigned number on WebGPU)
        [TestMethod]
        public async Task ImpossibleLaunch_Throws() => await RunTest(async accelerator =>
        {
            var wrong = new System.Text.StringBuilder(); using var data = accelerator.Allocate1D(new int[64]);
            void Refused(string what, Action launch, bool whenLoaded = false)
            {
                try { launch(); wrong.Append($" {what}: no exception;"); }
                catch (ArgumentOutOfRangeException) { }
                catch (OverflowException) { }
                catch (Exception e) when (whenLoaded && (e is NotSupportedException || e.InnerException is NotSupportedException)) { }
                catch (Exception e) { wrong.Append($" {what}: {e.GetType().Name} {e.Message.Split('\n')[0]};"); }
            }
            var line = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(EmptyLaunch1D);
            Refused("1D, -5", () => line(-5, data.View, 1));
            Refused("1D, -5000", () => line(-5000, data.View, 1));
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, int>(EmptyLaunch2D);
            Refused("2D, -8 x -8", () => plane(new Index2D(-8, -8), data.View, 8));
            Refused("2D, 8 x -1", () => plane(new Index2D(8, -1), data.View, 8));
            var space = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<int>, int, int>(EmptyLaunch3D);
            Refused("3D, 4 x -4 x -4", () => space(new Index3D(4, -4, -4), data.View, 4, 4));
            Refused("groups, -2 x -3", () => new KernelConfig(new Index2D(-2, -3), new Index2D(4, 4)));
            Refused("groups of -2 x -2 threads", () => new KernelConfig(new Index2D(2, 2), new Index2D(-2, -2)));
            Refused("1D, 2^32 + 16", () => accelerator.LoadAutoGroupedStreamKernel<LongIndex1D, ArrayView<int>, int>(ImpossibleLaunchLong)((1L << 32) + 16, data.View, 1), whenLoaded: true);     // a 64-bit index is refused as such
            await accelerator.SynchronizeAsync();
            if ((await data.CopyToHostAsync<int>()).Any(x => x != 0)) wrong.Append(" a refused launch has run;");
            if (wrong.Length > 0) throw new Exception(wrong.ToString());
        });

        private static void ImpossibleLaunchLong(LongIndex1D i, ArrayView<int> data, int add) => data[i] += add;

        // An index launch of a kernel loaded with its own group size: every element once, no matter how the size divides the extent. (WebGPU counted groups of 64, 8 x 8 and
        // 4 x 4 x 4 up to 5.4.96: with smaller groups only the first elements were reached.)
        [TestMethod]
        public async Task OwnGroupSize_ReachesEveryElement() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no groups");
            async Task Check(string what, int count, int added, Action<ArrayView<int>> launch)
            {
                using var data = accelerator.Allocate1D(new int[count + 8]);
                launch(data.View);
                await accelerator.SynchronizeAsync();
                int[] result = await data.CopyToHostAsync<int>();
                for (int i = 0; i < result.Length; i++)
                {
                    if (result[i] != (i < count ? added : 0))
                        throw new Exception($"{what}: element {i} is {result[i]}, expected {(i < count ? added : 0)}");
                }
            }
            foreach (int size in new[] { 1, 3, 16, 100, 128 })
            {
                if (size > accelerator.MaxNumThreadsPerGroup)
                    continue;
                var line = accelerator.LoadImplicitlyGroupedStreamKernel<Index1D, ArrayView<int>, int>(EmptyLaunch1D, size);
                foreach (int count in new[] { 1, 64, 1000 })
                    await Check($"{count} in groups of {size}", count, 7, data => line(count, data, 7));
                var plane = accelerator.LoadImplicitlyGroupedStreamKernel<Index2D, ArrayView<int>, int>(EmptyLaunch2D, size);
                await Check($"37 x 21 in groups of {size}", 37 * 21, 100, data => plane(new Index2D(37, 21), data, 37));
                var space = accelerator.LoadImplicitlyGroupedStreamKernel<Index3D, ArrayView<int>, int, int>(EmptyLaunch3D, size);
                await Check($"13 x 7 x 5 in groups of {size}", 13 * 7 * 5, 1000, data => space(new Index3D(13, 7, 5), data, 13, 7));
            }
        });

        [TestMethod]
        public async Task EmptyLaunch_OfGroups_DoesNothing() => await RunTest(async accelerator =>
        {
            var groups = accelerator.LoadStreamKernel<ArrayView<int>, int>(EmptyLaunchGroups);
            await CheckEmptyLaunch(accelerator, "no groups", 10, (data, empty) => groups(new KernelConfig(empty ? 0 : 4, 16), data, 10));
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                return;     // no barriers
            var barrier = accelerator.LoadStreamKernel<ArrayView<int>, int>(EmptyLaunchGroupsWithABarrier);
            await CheckEmptyLaunch(accelerator, "no groups with a barrier", 10, (data, empty) => barrier(new KernelConfig(empty ? 0 : 4, 16), data, 10));
        });
    }
}
