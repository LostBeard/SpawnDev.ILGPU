using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using System;
using Regex = System.Text.RegularExpressions.Regex;
using System.Threading.Tasks;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WGSL has one barrier for shared memory and one for buffers. Group.Barrier() is written as the one the memory around it needs,
    // as both, or as none (WgslBarrierNeeds): too few would be a race, too many make the group wait twice. The kernels check the
    // results on every backend, and on WebGPU the barriers of the shader are counted.
    public abstract partial class BackendTestBase
    {
        const int BarrierLanes = 16;

        // Shared memory only, between the barriers: the storage barrier has nothing to order (the buffers are read first and written last,
        // so the first barrier, behind the reads, takes both).
        static void BarrierNeeds_SharedKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var shared = SharedMemory.Allocate1D<int>(BarrierLanes);
            int l = Group.IdxX, at = Grid.IdxX * Group.DimX + l;
            shared[l] = input[at];
            Group.Barrier();                                            // both
            int a = shared[(l + 1) % Group.DimX];
            Group.Barrier();                                            // shared
            shared[l] = a * 3;
            Group.Barrier();                                            // shared
            int b = shared[(l + 5) % Group.DimX];
            Group.Barrier();                                            // none: nothing uses shared memory behind it
            output[at] = a + b;
        }

        // Buffers only: every lane writes, the next one reads, and writes again what the first one has read.
        static void BarrierNeeds_StorageKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int l = Group.IdxX, first = Grid.IdxX * Group.DimX, at = first + l;
            output[at] = input[at] + l;
            Group.Barrier();                                            // storage
            int a = output[first + (l + 3) % Group.DimX];
            Group.Barrier();                                            // storage: the read before the write below
            output[at] = a * 7;
        }

        // The write is at the end of a round and the read at the start of the next one: only the path around the loop shows the conflict.
        static void BarrierNeeds_LoopKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var shared = SharedMemory.Allocate1D<int>(BarrierLanes);
            int l = Group.IdxX, first = Grid.IdxX * Group.DimX, at = first + l;
            shared[l] = l;
            output[at] = input[at];
            int sum = 0, rounds = input.IntLength / (13 * BarrierLanes);   // 5, not known to the compiler
            for (int round = 0; round < rounds; round++)
            {
                Group.Barrier();                                        // both, every round
                sum += output[first + (l + round) % Group.DimX] + shared[(l + 2 * round + 1) % Group.DimX];
                Group.Barrier();                                        // both
                output[at] = sum;
                shared[l] = sum ^ round;
            }
            Group.Barrier();                                            // storage: the reads and writes above, the write below
            output[at] = sum;
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static void BarrierNeeds_Store(ArrayView<int> view, int at, int value) => view[at] = value;

        // The accesses are in a function that is not inlined.
        static void BarrierNeeds_CallKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int l = Group.IdxX, first = Grid.IdxX * Group.DimX, at = first + l;
            BarrierNeeds_Store(output, at, input[at] - l);
            Group.Barrier();
            int a = output[first + (l + 9) % Group.DimX];
            Group.Barrier();
            BarrierNeeds_Store(output, at, a * 5);
        }

        // Atomics, and a group broadcast, which waits by itself.
        static void BarrierNeeds_AtomicKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var counter = SharedMemory.Allocate1D<int>(1);
            int l = Group.IdxX, at = Grid.IdxX * Group.DimX + l;
            if (l == 0) counter[0] = 0;
            Group.Barrier();                                            // shared
            Atomic.Add(ref counter[0], input[at]);
            Group.Barrier();                                            // both: the input before the output
            int total = Group.Broadcast(counter[0] + l, 2);
            output[at] = total;
        }

        [TestMethod(Timeout = 120000)]
        public async Task Barrier_OnlyTheMemoryThatNeedsIt() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: no group barriers with more than one thread per group");
            const int groups = 65, n = groups * BarrierLanes;
            if (accelerator.MaxNumThreadsPerGroup < BarrierLanes)
                throw new UnsupportedTestException($"groups of {BarrierLanes} threads needed");
            var data = new int[n];
            var random = new Random(4711);
            for (int i = 0; i < n; i++) data[i] = random.Next(-100000, 100000);

            var expected = new int[n];
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(n);

            async Task Check(string name, Action<ArrayView<int>, ArrayView<int>> kernel, int shared, int storage, Func<int, int, int> value)
            {
                if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
                {
                    string source = ShaderCompiler.Generate(kernel.Method, CapabilityProfiles.WebGPUBaseline).Source ?? "";
                    int haveShared = Regex.Matches(source, @"workgroupBarrier\(\);").Count, haveStorage = Regex.Matches(source, @"storageBarrier\(\);").Count;
                    if (haveShared != shared || haveStorage != storage)
                        throw new Exception($"{name}: {haveShared} workgroup and {haveStorage} storage barriers, expected {shared} and {storage}");
                }
                output.MemSetToZero();
                accelerator.LoadStreamKernel(kernel)(new KernelConfig(groups, BarrierLanes), input.View, output.View);
                var got = await output.CopyToHostAsync<int>();
                for (int g = 0; g < groups; g++)
                    for (int l = 0; l < BarrierLanes; l++)
                        if (got[g * BarrierLanes + l] != value(g * BarrierLanes, l))
                            throw new Exception($"{name}: group {g}, thread {l}: {got[g * BarrierLanes + l]}, expected {value(g * BarrierLanes, l)}");
            }

            int L(int lane) => lane % BarrierLanes;
            await Check("shared memory", BarrierNeeds_SharedKernel, 3, 1, (g, l) => data[g + L(l + 1)] + data[g + L(L(l + 5) + 1)] * 3);
            await Check("buffers", BarrierNeeds_StorageKernel, 0, 2, (g, l) => (data[g + L(l + 3)] + L(l + 3)) * 7);
            await Check("function", BarrierNeeds_CallKernel, 0, 2, (g, l) => (data[g + L(l + 9)] - L(l + 9)) * 5);

            // The loop, computed for all lanes of a group at once
            for (int g = 0; g < groups; g++)
            {
                var stored = new int[BarrierLanes];
                var shared = new int[BarrierLanes];
                var sums = new int[BarrierLanes];
                for (int l = 0; l < BarrierLanes; l++) { shared[l] = l; stored[l] = data[g * BarrierLanes + l]; }
                for (int round = 0; round < 5; round++)
                {
                    for (int l = 0; l < BarrierLanes; l++) sums[l] += stored[L(l + round)] + shared[L(l + 2 * round + 1)];
                    for (int l = 0; l < BarrierLanes; l++) { stored[l] = sums[l]; shared[l] = sums[l] ^ round; }
                }
                sums.CopyTo(expected, g * BarrierLanes);
            }
            await Check("loop", BarrierNeeds_LoopKernel, 2, 3, (g, l) => expected[g + l]);

            for (int g = 0; g < groups; g++)
            {
                int sum = 0;
                for (int l = 0; l < BarrierLanes; l++) sum += data[g * BarrierLanes + l];
                expected[g] = sum + 2;
            }
            await Check("atomics", BarrierNeeds_AtomicKernel, 2 + 2, 1, (g, l) => expected[g / BarrierLanes]);
        });
    }
}
