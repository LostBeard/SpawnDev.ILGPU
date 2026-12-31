using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A captured plan that stops on the device where something is missing, and goes on there. Every kernel, copy and clear behind a stop has to do nothing,
    // and everything has to run exactly once in the end: each of them changes what is there already, so a part too much or too few shows in the result.
    public abstract partial class BackendTestBase
    {
        private const int StoppableLength = 3000, StoppableBlocks = 7, StoppableCopied = 500;

        private static void StoppableRouterKernel(Index1D index, ArrayView<int> step, ArrayView<int> missing, int block)
        {
            if (missing[block] != 0 && step[1] == -1) step[1] = block;
        }

        private static void StoppableAddKernel(Index1D index, ArrayView<int> x, ArrayView<int> y, int block) => x[index] = x[index] * 3 + y[index] + block;

        private static void StoppableLoopKernel(Index1D index, ArrayView<int> x, ArrayView<int> y, int block)
        {
            int sum = y[index];
            for (int i = 0; i <= block; i++)
            {
                if ((sum & 7) == 3) { sum += 5; continue; }
                sum ^= x[(index + i * 17) % x.IntLength] + i;
            }
            y[index] = sum;
        }

        private static void StoppableGroupKernel(ArrayView<int> x, ArrayView<int> y)
        {
            var shared = SharedMemory.Allocate<int>(64);
            shared[Group.IdxX] = x[Grid.GlobalIndex.X];
            Group.Barrier();
            y[Grid.GlobalIndex.X] += shared[(Group.IdxX + 1) & 63];
        }

        [TestMethod]
        public async Task StoppablePlan_StopsAndGoesOn_MatchesAReplayWithoutStops() => await RunTest(CheckStoppablePlan);

        // The second accelerator takes the kernels' shaders from the store, without compiling: the plan has to know their sources, too.
        [TestMethod]
        public async Task StoppablePlan_OfStoredShaders_StopsAndGoesOn() => await RunTest(async accelerator =>
        {
            await CheckStoppablePlan(accelerator);
            if (!ShaderArtifactCache.Enabled)
                throw new Exception("ShaderArtifactCache.Enabled is false; this test needs the default (true)");
            long hits = ShaderArtifactCache.Hits;
            var (context, second) = await CreateAcceleratorAsync();     // with the settings of the first one, or its shaders are others
            using var ownContext = context;
            using var ownAccelerator = second;
            await CheckStoppablePlan(second);
            hits = ShaderArtifactCache.Hits - hits;
            if (hits < 4)
                throw new Exception($"{hits} of the four kernels came from the store");
        });

        private static async Task CheckStoppablePlan(Accelerator accelerator)
        {
            if (accelerator is not WebGPUAccelerator webGpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: captured plans are WebGPU's");

            await webGpu.EnableStoppablePlansAsync();
            var route = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(StoppableRouterKernel);
            var add = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(StoppableAddKernel);
            var loop = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(StoppableLoopKernel);
            var group = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(StoppableGroupKernel);

            var random = new Random(97);
            int[] startX = Enumerable.Range(0, StoppableLength).Select(_ => random.Next()).ToArray(), startY = Enumerable.Range(0, StoppableLength).Select(_ => random.Next()).ToArray();
            using var x = accelerator.Allocate1D<int>(StoppableLength);
            using var y = accelerator.Allocate1D<int>(StoppableLength);
            using var log = accelerator.Allocate1D<int>(StoppableBlocks * StoppableCopied + StoppableLength);
            using var step = accelerator.Allocate1D<int>(4);
            using var missing = accelerator.Allocate1D<int>(StoppableBlocks);

            void Reset()
            {
                x.View.CopyFromCPU(startX);
                y.View.CopyFromCPU(startY);
                log.View.CopyFromCPU(new int[log.Length]);
                step.View.CopyFromCPU(new[] { 1, -1, 2, 3 });
                missing.View.CopyFromCPU(new int[StoppableBlocks]);
            }

            Reset();
            var routers = new List<int>();
            var grouped = new List<int>();
            var plan = webGpu.BeginDispatchCapture();
            plan.CaptureScalarSnapshots = true;
            add(StoppableLength, x.View, y.View, 100);      // before the first router: nothing can stop it
            for (int block = 0; block < StoppableBlocks; block++)
            {
                routers.Add(plan.DispatchCount);
                route(1, step.View, missing.View, block);
                add(StoppableLength, x.View, y.View, block);
                loop(StoppableLength, x.View, y.View, block);
                log.View.SubView(block * StoppableCopied, StoppableCopied).CopyFrom(accelerator.DefaultStream, x.View.SubView(block, StoppableCopied));
                if (block % 3 == 1) y.View.SubView(block * 4, 1000).MemSetToZero();
                grouped.Add(plan.DispatchCount);
                group(new KernelConfig(StoppableLength / 64, 64), x.View, y.View);
            }
            webGpu.EndDispatchCapture();
            await accelerator.SynchronizeAsync();

            using (plan)
            using (var stoppable = await plan.MakeStoppableAsync(step.View.SubView(1, 1), routers.ToArray()))
            {
                if (plan.CopyEntries.Count < StoppableBlocks)
                    throw new Exception($"{plan.CopyEntries.Count} copies were recorded, not {StoppableBlocks}");
                // The copies' targets move with every step, as those of a cache that grows do.
                int[] copies = plan.CopyEntries.Where(copy => copy.Size == StoppableCopied * sizeof(int)).Select(copy => copy.EntryIndex).ToArray();
                double[] Targets(int round) => copies.Select((_, block) => (double)((block * StoppableCopied + round * 111) * sizeof(int))).ToArray();
                const int rounds = 4;

                async Task<int[]> Result()
                {
                    await accelerator.SynchronizeAsync();
                    return (await x.CopyToHostAsync<int>()).Concat(await y.CopyToHostAsync<int>()).Concat(await log.CopyToHostAsync<int>()).ToArray();
                }

                Reset();
                for (int round = 0; round < rounds; round++)
                {
                    await plan.PatchCopyDstOffsetsAsync(copies, Targets(round));
                    await plan.PatchGroupsAsync(grouped.ToArray(), grouped.Select((_, block) => (block + round) % (StoppableLength / 64 + 1)).ToArray());
                    await plan.ReplayAsync();
                }
                int[] expected = await Result();

                Reset();
                int stops = 0;
                for (int round = 0; round < rounds; round++)
                {
                    await plan.PatchCopyDstOffsetsAsync(copies, Targets(round));
                    await plan.PatchGroupsAsync(grouped.ToArray(), grouped.Select((_, block) => (block + round) % (StoppableLength / 64 + 1)).ToArray());
                    var table = new int[StoppableBlocks];
                    for (int block = 0; block < StoppableBlocks; block++)
                        table[block] = round == 1 || round > 1 && random.Next(3) == 0 ? 1 : 0;      // no stop, a stop everywhere, some stops
                    missing.View.CopyFromCPU(table);
                    for (int entry = 0; ;)
                    {
                        await stoppable.ReplayFromAsync(entry);
                        await accelerator.SynchronizeAsync();
                        int stopped = (await step.CopyToHostAsync<int>())[1], next = System.Array.IndexOf(table, 1);
                        if (stopped != next)
                            throw new Exception($"round {round}: it stopped at block {stopped}, not {next} (-1: ran to the end)");
                        if (stopped < 0) break;
                        stops++;
                        table[stopped] = 0;
                        missing.View.CopyFromCPU(table);
                        step.View.SubView(1, 1).CopyFromCPU(new[] { -1 });
                        entry = routers[stopped];
                    }
                }
                int[] actual = await Result();
                if (stops < StoppableBlocks)
                    throw new Exception($"only {stops} stops");
                for (int i = 0; i < expected.Length; i++)
                {
                    if (actual[i] != expected[i])
                        throw new Exception($"value {i} of x, y and the copies is {actual[i]}, without stops it is {expected[i]} ({stops} stops)");
                }

                await MustThrow<ArgumentOutOfRangeException>(() => stoppable.ReplayFromAsync(routers[1] + 1), "going on behind a router");
                await MustThrow<ArgumentException>(() => plan.MakeStoppableAsync(step.View.SubView(1, 1), routers[1], routers[0]), "routers that are not in order");
                await MustThrow<ArgumentException>(() => plan.MakeStoppableAsync(step.View.SubView(1, 1)), "no router");
            }

            static async Task MustThrow<TException>(Func<Task> action, string what) where TException : Exception
            {
                try { await action(); }
                catch (TException) { return; }
                throw new Exception($"{what} was accepted");
            }
        }
    }
}
