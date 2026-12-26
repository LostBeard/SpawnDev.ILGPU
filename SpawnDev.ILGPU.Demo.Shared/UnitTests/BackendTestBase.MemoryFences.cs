using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // MemoryFence orders the memory accesses of ONE thread; it waits for nobody, so any thread may call it or not. Until 5.4.100 no backend had a
    // test for it, and OpenCL wrote it as work_group_barrier, which every thread of the group has to reach: `if (Group.IsFirstThread) MemoryFence...`
    // (ILGPU's own SequentialGroupExecutor) was undefined there.
    public abstract partial class BackendTestBase
    {
        static void FencesByAllKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            output[g] = input[g] * 3;
            MemoryFence.GroupLevel();
            output[g] += 1;
            MemoryFence.DeviceLevel();
            output[g] *= 2;
            MemoryFence.SystemLevel();
        }

        [TestMethod]
        public async Task MemoryFence_CalledByAllThreads() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no groups of several threads");
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i - 40;
            using var src = accelerator.Allocate1D(input);
            using var dst = accelerator.Allocate1D(new int[n]);
            var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(FencesByAllKernel);
            k(new KernelConfig(GmGroups, GmGroup), src.View, dst.View);
            await accelerator.SynchronizeAsync();
            var got = await dst.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
                if (got[i] != (input[i] * 3 + 1) * 2) throw new Exception($"out[{i}] = {got[i]}, expected {(input[i] * 3 + 1) * 2}");
        });

        // thread t calls it t % 4 times, the first thread once more; the barrier behind it is the first point where they meet
        static void FencesBySomeKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var shared = SharedMemory.Allocate<int>(GmGroup);
            int t = Group.IdxX, g = Grid.GlobalIndex.X;
            shared[t] = input[g];
            for (int i = 0; i < (t & 3); i++)
            {
                shared[t] += i + 1;
                MemoryFence.DeviceLevel();
            }
            if (Group.IsFirstThread)
            {
                shared[t] += 100;
                MemoryFence.GroupLevel();
            }
            Group.Barrier();
            output[g] = shared[(t + 1) % Group.DimX];
        }

        [TestMethod]
        public async Task MemoryFence_CalledBySomeThreads() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL has no groups of several threads");
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i * 7 - 40;
            using var src = accelerator.Allocate1D(input);
            using var dst = accelerator.Allocate1D(new int[n]);
            var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(FencesBySomeKernel);
            k(new KernelConfig(GmGroups, GmGroup), src.View, dst.View);
            await accelerator.SynchronizeAsync();
            var got = await dst.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int t = (i % GmGroup + 1) % GmGroup, m = t & 3;
                int want = input[i / GmGroup * GmGroup + t] + m * (m + 1) / 2 + (t == 0 ? 100 : 0);
                if (got[i] != want) throw new Exception($"out[{i}] = {got[i]}, expected {want}");
            }
        });

        // value, fence, flag; whoever sees the flag has to see the value behind a fence of its own. `span` threads look at each other.
        static void FencePublishesKernel(ArrayView<int> values, ArrayView<int> flags, ArrayView<int> counts, int span)
        {
            int g = Grid.GlobalIndex.X;
            values[g] = g + 1;
            MemoryFence.DeviceLevel();
            Atomic.Exchange(ref flags[g], 1);
            int first = g / span * span;
            for (int k = 1; k < 16; k++)
            {
                int other = first + (g - first + k * 5) % span;
                if (Atomic.Or(ref flags[other], 0) == 0)
                    continue;
                MemoryFence.DeviceLevel();
                Atomic.Add(ref counts[values[other] == other + 1 ? 0 : 1], 1);
            }
        }

        [TestMethod]
        public async Task MemoryFence_PublishesAValue() => await RunTest(async accelerator =>
        {
            // all atomics of WGSL are relaxed and it has no fence: only a barrier orders memory there
            if (accelerator.AcceleratorType == AcceleratorType.WebGL || accelerator.AcceleratorType == AcceleratorType.WebGPU)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType} has no memory fence");
            const int groups = 64;
            int n = GmGroup * groups;
            // between groups only where the device promises an order there (Mesa's OpenCL driver does within a group only)
            bool acrossGroups = accelerator is not CLAccelerator { Capabilities.GenericAtomics: false };
            foreach (int span in acrossGroups ? new[] { GmGroup, n } : new[] { GmGroup })
                for (int round = 0; round < 4; round++)
                {
                    using var values = accelerator.Allocate1D(new int[n]);
                    using var flags = accelerator.Allocate1D(new int[n]);
                    using var counts = accelerator.Allocate1D(new int[2]);
                    var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(FencePublishesKernel);
                    k(new KernelConfig(groups, GmGroup), values.View, flags.View, counts.View, span);
                    await accelerator.SynchronizeAsync();
                    var got = await counts.CopyToHostAsync<int>();
                    if (got[1] != 0) throw new Exception($"span {span}: {got[1]} of {got[0] + got[1]} flags were seen before their value");
                    if (round == 0) Console.WriteLine($"[report] {accelerator.AcceleratorType}, {span} threads: {got[0]} of {n * 15} flags seen, all with their value");
                }
        });
    }
}
