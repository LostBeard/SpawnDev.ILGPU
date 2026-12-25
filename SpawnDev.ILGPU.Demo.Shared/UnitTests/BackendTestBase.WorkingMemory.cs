using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Working memory for the largest number of elements is enough for every smaller one: a renderer allocates it once and sorts what is visible.
    public abstract partial class BackendTestBase
    {
        [TestMethod(Timeout = 120000)]
        public async Task Algorithms_WorkingMemoryForMoreElements() => await RunTest(async accelerator =>
        {
            // Long sorts give each group several blocks (4 elements per thread) and need fewer counters than shorter ones: the first length with two blocks is twice this one's threads
            int length = accelerator.AcceleratorType == AcceleratorType.WebGL ? 4096 : (int)Math.Clamp(2L * accelerator.MaxNumThreads * 4, 64, 1 << 21);
            var stream = accelerator.DefaultStream;
            var random = new Random(3);
            var numbers = Enumerable.Range(0, length).Select(_ => random.Next(-1_000_000, 1_000_000)).ToArray();
            var places = Enumerable.Range(0, length).ToArray();
            var sort = accelerator.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>();
            var sortPairs = accelerator.CreateRadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense, DescendingInt32>();
            var scan = accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive);
            using var keys = accelerator.Allocate1D<int>(length); using var values = accelerator.Allocate1D<int>(length); using var sums = accelerator.Allocate1D<int>(length);
            using var temp = accelerator.Allocate1D<int>(accelerator.ComputeRadixSortTempStorageSize<int, AscendingInt32>(length));
            using var tempPairs = accelerator.Allocate1D<int>(accelerator.ComputeRadixSortPairsTempStorageSize<int, int, DescendingInt32>(length));
            using var tempScan = accelerator.Allocate1D<int>(accelerator.ComputeScanTempStorageSize<int>(length));
            foreach (int n in new[] { length, length - 1024, length - length / 8, length - length / 4, length / 2 + 1, length / 2, 1000, 1 }.Where(n => n > 0 && n <= length))
            {
                keys.View.CopyFromCPU(stream, numbers);
                scan(stream, keys.View.SubView(0, n), sums.View.SubView(0, n), tempScan.View.AsContiguous());
                sort(stream, keys.View.SubView(0, n), temp.View.AsContiguous());
                await accelerator.SynchronizeAsync();
                var sorted = await keys.CopyToHostAsync<int>(); var gotSums = await sums.CopyToHostAsync<int>();
                var want = numbers.Take(n).OrderBy(x => x).ToArray();
                int sum = 0;
                for (int i = 0; i < n; i++)
                {
                    sum += numbers[i];
                    if (sorted[i] != want[i]) throw new Exception($"{n} of {length} sorted: element {i} is {sorted[i]}, expected {want[i]}");
                    if (gotSums[i] != sum) throw new Exception($"{n} of {length} scanned: element {i} is {gotSums[i]}, expected {sum}");
                }
                for (int i = n; i < length; i++) if (sorted[i] != numbers[i]) throw new Exception($"{n} of {length} sorted: element {i} behind them was changed");

                keys.View.CopyFromCPU(stream, numbers); values.View.CopyFromCPU(stream, places);
                sortPairs(stream, keys.View.SubView(0, n), values.View.SubView(0, n), tempPairs.View.AsContiguous());
                await accelerator.SynchronizeAsync();
                var gotKeys = await keys.CopyToHostAsync<int>(); var gotValues = await values.CopyToHostAsync<int>();
                var order = Enumerable.Range(0, n).OrderByDescending(i => numbers[i]).ToArray();
                for (int i = 0; i < n; i++)
                    if (gotKeys[i] != numbers[order[i]] || gotValues[i] != order[i]) throw new Exception($"{n} of {length} pairs: {i} is ({gotKeys[i]}, {gotValues[i]}), expected ({numbers[order[i]]}, {order[i]})");
            }
        });
    }
}
