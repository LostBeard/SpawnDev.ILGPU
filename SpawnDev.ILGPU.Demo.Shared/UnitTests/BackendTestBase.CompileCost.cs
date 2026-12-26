using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using System.Diagnostics;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        [TestMethod]
        public async Task CompileCost_Report() => await RunTest(async accelerator =>
        {
            await Task.CompletedTask;
            for (int round = 0; round < 3; round++)
            {
                CompileClock.Times.Clear();
                long before = accelerator.CompiledKernelCount;
                int small = GC.CollectionCount(0), full = GC.CollectionCount(GC.MaxGeneration);
                var clock = Stopwatch.StartNew();
                if (round == 0)
                {
                    accelerator.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>();
                    accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive);
                    accelerator.CreateReduction<double, Stride1D.Dense, AddDouble>();
                }
                else if (round == 1)
                {
                    accelerator.CreateRadixSortPairs<uint, Stride1D.Dense, int, Stride1D.Dense, DescendingUInt32>();
                    accelerator.CreateRadixSort<double, Stride1D.Dense, AscendingDouble>();
                    accelerator.CreateScan<long, Stride1D.Dense, Stride1D.Dense, AddInt64>(ScanKind.Exclusive);
                    accelerator.CreateScan<float, Stride1D.Dense, Stride1D.Dense, AddFloat>(ScanKind.Inclusive);
                    accelerator.CreateReduction<float, Stride1D.Dense, MaxFloat>();
                    accelerator.CreateReduction<long, Stride1D.Dense, AddInt64>();
                }
                else
                {
                    accelerator.CreateRadixSortPairs<int, Stride1D.Dense, float, Stride1D.Dense, AscendingInt32>();
                    accelerator.CreateRadixSort<long, Stride1D.Dense, DescendingInt64>();
                    accelerator.CreateScan<uint, Stride1D.Dense, Stride1D.Dense, AddUInt32>(ScanKind.Exclusive);
                    accelerator.CreateScan<double, Stride1D.Dense, Stride1D.Dense, AddDouble>(ScanKind.Inclusive);
                    accelerator.CreateReduction<int, Stride1D.Dense, MinInt32>();
                    accelerator.CreateReduction<double, Stride1D.Dense, MaxDouble>();
                }
                double total = clock.Elapsed.TotalMilliseconds;
                Console.WriteLine($"[report] {accelerator.AcceleratorType}, round {round}: {accelerator.CompiledKernelCount - before} kernels compiled in {total:F1} ms, {GC.CollectionCount(0) - small} collections, {GC.CollectionCount(GC.MaxGeneration) - full} full, heap {GC.GetTotalMemory(false) >> 20} MB");
                foreach (var (name, t) in CompileClock.Times.Where(t => !t.Key.StartsWith("step")).OrderBy(t => t.Key).Concat(CompileClock.Times.Where(t => t.Key.StartsWith("step")).OrderByDescending(t => t.Value.Ms)))
                    Console.WriteLine($"[report]   {name}: {t.Ms:F1} ms, {100 * t.Ms / total:F1} %, {t.Bytes / 1024.0:F0} KB, {t.Count} times{(t.Small > 0 ? $", {t.Small} collections, {t.Full} full" : "")}");
            }
        });
    }
}
