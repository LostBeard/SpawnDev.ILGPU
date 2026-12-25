using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // AlignTo cuts a view into the elements before the first aligned address and the rest. On the host both parts of a SUB view began at the start of the buffer instead of the start of the view.
    public abstract partial class BackendTestBase
    {
        const int AlignToLength = 50, AlignToElements = 64 / sizeof(int);

        static void AlignToCopyKernel(Index1D i, ArrayView<int> prefix, ArrayView<int> main, ArrayView<int> o) => o[i] = i < prefix.Length ? prefix[i] : main[i - prefix.Length];

        static void AlignToKernel(Index1D i, ArrayView<int> values, ArrayView<int> o)
        {
            var (prefix, main) = values.SubView(i, AlignToLength).AlignTo(64);
            int sum = 0; for (int k = 0; k < prefix.IntLength; k++) sum += prefix[k];
            o[i * 4] = prefix.IntLength; o[i * 4 + 1] = main.IntLength; o[i * 4 + 2] = main[0]; o[i * 4 + 3] = sum;
        }

        [TestMethod]
        public async Task Views_AlignTo_OfASubViewOnTheHost() => await RunTest(async accelerator =>
        {
            using var values = accelerator.Allocate1D(Enumerable.Range(0, 100).ToArray()); using var o = accelerator.Allocate1D<int>(AlignToLength);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(AlignToCopyKernel); long aligned = -1;
            for (int start = 0; start < 20; start++)
            {
                var (prefix, main) = values.View.AsContiguous().SubView(start, AlignToLength).AlignTo(64);
                if (prefix.Length < 0 || prefix.Length >= AlignToElements || prefix.Length + main.Length != AlignToLength) throw new Exception($"start {start}: {prefix.Length} and {main.Length} elements");
                long at = (start + prefix.Length) % AlignToElements; if (aligned < 0) aligned = at;
                if (at != aligned) throw new Exception($"start {start}: the aligned part begins at element {start + prefix.Length}, which is not aligned like the one of start 0");
                if (prefix.Length == 0) continue;     // an empty view cannot be passed on every backend
                kernel(AlignToLength, prefix, main, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < got.Length; i++) if (got[i] != start + i) throw new Exception($"start {start}: element {i} is {got[i]}, expected {start + i}");
            }
        });

        [TestMethod]
        public async Task Views_AlignTo_InKernels() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("AlignTo in a kernel: the browser backends refuse it with an error");
            const int n = 20; using var values = accelerator.Allocate1D(Enumerable.Range(0, 100).ToArray()); using var o = accelerator.Allocate1D<int>(n * 4);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(AlignToKernel)(n, values.View, o.View); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>(); int aligned = got[0] % AlignToElements;
            for (int i = 0; i < n; i++)
            {
                int skip = got[i * 4], sum = Enumerable.Range(i, skip).Sum();
                if (skip < 0 || skip >= AlignToElements || got[i * 4 + 1] != AlignToLength - skip || (i + skip) % AlignToElements != aligned || got[i * 4 + 2] != i + skip || got[i * 4 + 3] != sum)
                    throw new Exception($"start {i}: {skip} elements before the aligned part of {got[i * 4 + 1]}, which begins with {got[i * 4 + 2]}; the sum before it is {got[i * 4 + 3]}");
            }
        });
    }
}
