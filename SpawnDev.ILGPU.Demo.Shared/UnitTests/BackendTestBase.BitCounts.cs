using System;
using System.Linq;
using System.Numerics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Bit counts of one value more than once in a kernel. WebGL writes a count as several lines with a helper variable, which was
    // declared again by the second one ("redefinition": nine of SpawnDev.Codecs' kernels, among them those of VP8L's encoder).
    public abstract partial class BackendTestBase
    {
        private static int BitCountsTwice(uint x) =>
            BitOperations.LeadingZeroCount(x) * 3 + (31 ^ BitOperations.LeadingZeroCount(x))
            + BitOperations.TrailingZeroCount(x) * 5 + (31 ^ BitOperations.TrailingZeroCount(x))
            + BitOperations.PopCount(x) * 7 + (31 ^ BitOperations.PopCount(x));

        private static int BitCountsTwice(ulong x) =>
            BitOperations.LeadingZeroCount(x) * 3 + (63 ^ BitOperations.LeadingZeroCount(x))
            + BitOperations.TrailingZeroCount(x) * 5 + (63 ^ BitOperations.TrailingZeroCount(x))
            + BitOperations.PopCount(x) * 7 + (63 ^ BitOperations.PopCount(x));

        private static int BitCountsInALoop(uint x)
        {
            int sum = 0;
            for (int k = 0; k < (int)(x & 3) + 1; k++)
            {
                if ((sum & 1) == 0) sum += BitOperations.LeadingZeroCount(x) + BitOperations.PopCount(x); else sum ^= BitOperations.LeadingZeroCount(x) + BitOperations.TrailingZeroCount(x + (uint)k);
            }
            return sum;
        }

        private static void BitCountsKernel(Index1D i, ArrayView<uint> data, ArrayView<int> o) => o[i] = BitCountsTwice(data[i]) + BitCountsInALoop(data[i]) * 1000;
        private static void BitCountsLongKernel(Index1D i, ArrayView<ulong> data, ArrayView<int> o) => o[i] = BitCountsTwice(data[i]);

        [TestMethod]
        public async Task BitCounts_OfTheSameValueTwice() => await RunTest(async accelerator =>
        {
            const int N = 256;
            var data = Enumerable.Range(0, N).Select(i => i < 33 ? (uint)(1UL << i >> 1) : (uint)i * 2654435761u >> i % 29).ToArray();
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<int>>(BitCountsKernel)(N, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < N; i++)
            {
                int want = BitCountsTwice(data[i]) + BitCountsInALoop(data[i]) * 1000;
                if (got[i] != want) throw new Exception($"0x{data[i]:X}: {got[i]}, expected {want}");
            }
        });

        [TestMethod]
        public async Task BitCounts_OfTheSame64BitValueTwice() => await RunEmulatedTest(async accelerator =>
        {
            const int N = 256;
            var data = Enumerable.Range(0, N).Select(i => i < 65 ? (i == 0 ? 0 : 1UL << i - 1) : (ulong)i * 11400714819323198485UL >> i % 61).ToArray();
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ulong>, ArrayView<int>>(BitCountsLongKernel)(N, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < N; i++)
            {
                int want = BitCountsTwice(data[i]);
                if (got[i] != want) throw new Exception($"0x{data[i]:X}: {got[i]}, expected {want}");
            }
        });
    }
}
