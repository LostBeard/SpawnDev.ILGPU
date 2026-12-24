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
            var fixedGroups = accelerator.LoadImplicitlyGroupedStreamKernel<Index1D, ArrayView<int>, int>(EmptyLaunch1D, 16);
            await CheckEmptyLaunch(accelerator, "1D in groups of 16", 20, (data, empty) => fixedGroups(empty ? 0 : 64, data, 20));
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, int>(EmptyLaunch2D);
            await CheckEmptyLaunch(accelerator, "2D, no columns", 100, (data, empty) => plane(empty ? new Index2D(0, 8) : new Index2D(8, 8), data, 8));
            await CheckEmptyLaunch(accelerator, "2D, no rows", 100, (data, empty) => plane(empty ? new Index2D(8, 0) : new Index2D(8, 8), data, 8));
            var space = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<int>, int, int>(EmptyLaunch3D);
            await CheckEmptyLaunch(accelerator, "3D, no layers", 1000, (data, empty) => space(empty ? new Index3D(4, 4, 0) : new Index3D(4, 4, 4), data, 4, 4));
            await CheckEmptyLaunch(accelerator, "3D, nothing", 1000, (data, empty) => space(empty ? new Index3D(0, 0, 0) : new Index3D(4, 4, 4), data, 4, 4));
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
