using System;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A loop with a constant trip count around a helper that stays a call. The unroller counted the call as one instruction, whatever
    // the helper's size, and made up to 64 copies of it (a browser inlines every call when it builds the pipeline; Geordi, VP8,
    // 2026-12-22). A loop around a large helper must stay a loop, one around a small helper must still unroll.
    public abstract partial class BackendTestBase
    {
        const int UnrollRounds = 16;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int UnrollCostSmallHelper(int x, int k) => x * 3 + k;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int UnrollCostLargeHelper(int x, int k)
        {
            x = (x << 1) ^ (x + k * 3); x = (x << 2) ^ (x - k * 5); x = (x << 3) ^ (x + k * 7); x = (x << 1) ^ (x - k * 9);
            x = (x << 2) ^ (x + k * 11); x = (x << 3) ^ (x - k * 13); x = (x << 1) ^ (x + k * 15); x = (x << 2) ^ (x - k * 17);
            x = (x << 3) ^ (x + k * 19); x = (x << 1) ^ (x - k * 21); x = (x << 2) ^ (x + k * 23); x = (x << 3) ^ (x - k * 25);
            x = (x << 1) ^ (x + k * 27); x = (x << 2) ^ (x - k * 29); x = (x << 3) ^ (x + k * 31); x = (x << 1) ^ (x - k * 33);
            x = (x << 2) ^ (x + k * 35); x = (x << 3) ^ (x - k * 37); x = (x << 1) ^ (x + k * 39); x = (x << 2) ^ (x - k * 41);
            x = (x << 3) ^ (x + k * 43); x = (x << 1) ^ (x - k * 45); x = (x << 2) ^ (x + k * 47); x = (x << 3) ^ (x - k * 49);
            x = (x << 1) ^ (x + k * 51); x = (x << 2) ^ (x - k * 53); x = (x << 3) ^ (x + k * 55); x = (x << 1) ^ (x - k * 57);
            x = (x << 2) ^ (x + k * 59); x = (x << 3) ^ (x - k * 61); x = (x << 1) ^ (x + k * 63); x = (x << 2) ^ (x - k * 65);
            x = (x << 3) ^ (x + k * 67); x = (x << 1) ^ (x - k * 69); x = (x << 2) ^ (x + k * 71); x = (x << 3) ^ (x - k * 73);
            return x;
        }

        // small itself, but it calls the large one: its size is what it brings along
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int UnrollCostNestedHelper(int x, int k) => UnrollCostLargeHelper(x + 1, k) - k;

        static void UnrollCostSmallKernel(Index1D i, ArrayView<int> data)
        {
            int x = data[i];
            for (int k = 0; k < UnrollRounds; k++) x = UnrollCostSmallHelper(x, k);
            data[i] = x;
        }

        static void UnrollCostLargeKernel(Index1D i, ArrayView<int> data)
        {
            int x = data[i];
            for (int k = 0; k < UnrollRounds; k++) x = UnrollCostLargeHelper(x, k);
            data[i] = x;
        }

        static void UnrollCostNestedKernel(Index1D i, ArrayView<int> data)
        {
            int x = data[i];
            for (int k = 0; k < UnrollRounds; k++) x = UnrollCostNestedHelper(x, k);
            data[i] = x;
        }

        const int UnrollStoreRounds = 8;

        static void UnrollCostStoringKernel(Index1D i, ArrayView<int> input, ArrayView<int> output)
        {
            int x = input[i];
            for (int k = 0; k < UnrollStoreRounds; k++)
            {
                x = UnrollCostLargeHelper(x, k);
                output[i * UnrollStoreRounds + k] = x;
            }
        }

        // A store in such a loop: WebGL can write one element per store and thread, so there every round needs its own store.
        [TestMethod]
        public async Task UnrollCallCost_StoreInALoopAroundALargeHelper_WritesEveryElement() => await RunTest(async accelerator =>
        {
            const int N = 100;
            var data = new int[N];
            for (int i = 0; i < N; i++) data[i] = i * 7919 - 300000;
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(N * UnrollStoreRounds);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(UnrollCostStoringKernel)(N, input.View.BaseView, output.View.BaseView);
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < N; i++)
            {
                int want = data[i];
                for (int k = 0; k < UnrollStoreRounds; k++)
                {
                    want = UnrollCostLargeHelper(want, k);
                    if (got[i * UnrollStoreRounds + k] != want) throw new Exception($"thread {i}, round {k}: {got[i * UnrollStoreRounds + k]}, expected {want}");
                }
            }
        });

        [TestMethod]
        public async Task UnrollCallCost_LargeHelperStaysInALoop_SmallHelperUnrolls() => await RunTest(async accelerator =>
        {
            const int N = 100;
            foreach (var (kernel, helper, step, calls) in new (Action<Index1D, ArrayView<int>>, string, Func<int, int, int>, int)[]
            {
                (UnrollCostSmallKernel, nameof(UnrollCostSmallHelper), UnrollCostSmallHelper, UnrollRounds),
                (UnrollCostLargeKernel, nameof(UnrollCostLargeHelper), UnrollCostLargeHelper, 1),
                (UnrollCostNestedKernel, nameof(UnrollCostNestedHelper), UnrollCostNestedHelper, 1),
            })
            {
                var name = kernel.Method.Name;
                var data = new int[N];
                for (int i = 0; i < N; i++) data[i] = i * 7919 - 300000;
                using var buffer = accelerator.Allocate1D(data);
                accelerator.LoadAutoGroupedStreamKernel(kernel)(N, buffer.View.BaseView);
                var got = await buffer.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                {
                    int want = data[i];
                    for (int k = 0; k < UnrollRounds; k++) want = step(want, k);
                    if (got[i] != want) throw new Exception($"{name}, element {i}: {got[i]}, expected {want}");
                }

                var entry = EntryPointDescription.FromImplicitlyGroupedKernel(kernel.Method);
                string? code = null;
                bool cache = ShaderArtifactCache.Enabled;
                ShaderArtifactCache.Enabled = false;
                try
                {
                    if (accelerator is WebGPUAccelerator webgpu) code = ((WebGPUCompiledKernel)webgpu.Backend.Compile(entry, KernelSpecialization.Empty)).WGSLSource;
                    else if (accelerator is CudaAccelerator cuda) code = ((PTXCompiledKernel)cuda.Backend.Compile(entry, KernelSpecialization.Empty)).PTXAssembly;
                }
                finally { ShaderArtifactCache.Enabled = cache; }
                if (code == null) continue;
                // PTX: `call.uni (callRetVal), Name_12, (`; WGSL: every line that names the helper but its declaration
                var isCall = new Regex(accelerator is CudaAccelerator ? $@"^\s*call(\.uni)?\s.*\b{helper}_" : $@"^(?!\s*(fn\s|//)).*\b{helper}_");
                int found = 0;
                foreach (var line in code.Split('\n'))
                    if (isCall.IsMatch(line)) found++;
                Console.WriteLine($"[UnrollCallCost] {accelerator.AcceleratorType} {name}: {found} calls");
                if (found != calls) throw new Exception($"{name}: {found} calls of {helper} for {UnrollRounds} rounds, expected {calls}");
            }
        });
    }
}
