using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // How long the algorithms take, without uploads and checks: a sum, a scan and the radix sorts of random ints. To compare two versions of the library or two backends.
    public abstract partial class BackendTestBase
    {
        [TestMethod]
        public async Task AlgorithmCost_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU) throw new UnsupportedTestException("the CPU accelerator is for debugging: no speed is measured on it");
            var stream = accelerator.DefaultStream;
            var reduce = accelerator.CreateReduction<int, Stride1D.Dense, AddInt32>();
            var scan = accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive);
            var sort = accelerator.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>();
            var sortPairs = accelerator.CreateRadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense, AscendingInt32>();
            var unique = accelerator.AcceleratorType == AcceleratorType.WebGL ? null : accelerator.CreateUnique<int, global::ILGPU.Algorithms.ComparisonOperations.ComparisonInt32>();
            double slowest = 0;
            Console.WriteLine($"[report] {accelerator.NumMultiprocessors} compute units, groups of {accelerator.MaxNumThreadsPerGroup}, {accelerator.MaxNumGroupsExtent.Item1.X} groups at once");
            foreach (int n in new[] { 1 << 16, 1 << 20, 1 << 23 })
            {
                // each size has 16 or 8 times the elements of the one before: processors and software renderers stop where one launch would take seconds
                if (slowest * 16 > 2_000) break;
                long tempLength = Math.Max(accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(n), accelerator.ComputeScanTempStorageSize<int>(n));
                if (tempLength * sizeof(int) > accelerator.MaxBufferLengthInBytes) break;
                var numbers = new int[n]; var random = new Random(5);
                for (int i = 0; i < n; i++) numbers[i] = random.Next(int.MinValue, int.MaxValue);
                using var source = accelerator.Allocate1D(numbers); using var keys = accelerator.Allocate1D<int>(n); using var values = accelerator.Allocate1D<int>(n);
                using var one = accelerator.Allocate1D<int>(1);
                using var temp = accelerator.Allocate1D<int>(tempLength);
                async Task<double> Time(Action launch)
                {
                    double best = double.MaxValue; var all = System.Diagnostics.Stopwatch.StartNew();
                    for (int r = 0; r < 2 || (r < 6 && all.ElapsedMilliseconds < 1000); r++)
                    {
                        source.View.CopyTo(stream, keys.View); await accelerator.SynchronizeAsync();
                        var watch = System.Diagnostics.Stopwatch.StartNew();
                        launch(); await accelerator.SynchronizeAsync();
                        if (r > 0) best = Math.Min(best, watch.Elapsed.TotalMilliseconds);   // the first one compiles
                    }
                    slowest = Math.Max(slowest, best);
                    return best;
                }
                double tReduce = await Time(() => reduce(stream, source.View, one.View.AsContiguous()));
                double tScan = await Time(() => scan(stream, source.View, values.View, temp.View.AsContiguous()));
                double tUnique = 0;
                if (unique != null)
                {
                    using var uniqueTemp = accelerator.Allocate1D<int>(accelerator.ComputeUniqueTempStorageSize<int>(n)); using var count = accelerator.Allocate1D<long>(1);
                    tUnique = await Time(() => unique(stream, keys.View.AsContiguous(), count.View.AsContiguous(), uniqueTemp.View.AsContiguous()));
                }
                double tPairs = await Time(() => sortPairs(stream, keys.View, values.View, temp.View.AsContiguous()));
                double tSort = await Time(() => sort(stream, keys.View, temp.View.AsContiguous()));
                Console.WriteLine(FormattableString.Invariant($"[report] {accelerator.AcceleratorType} {accelerator.Name}, {n} ints: reduce {tReduce:F2} ms, scan {tScan:F2} ms, sort {tSort:F2} ms, sort of pairs {tPairs:F2} ms, unique {tUnique:F2} ms"));

                int sum = 0; foreach (int x in numbers) sum = unchecked(sum + x);
                var gotSum = await one.CopyToHostAsync<int>(); var got = await keys.CopyToHostAsync<int>(); Array.Sort(numbers);
                if (gotSum[0] != sum) throw new Exception($"{n}: the sum is {gotSum[0]}, expected {sum}");
                for (int i = 0; i < n; i++) if (got[i] != numbers[i]) throw new Exception($"{n}: element {i} is {got[i]}, expected {numbers[i]}");
            }
        });

        // Which launch of an algorithm takes the time, on the device itself (Accelerator.MeasureLaunches).
        [TestMethod]
        public async Task AlgorithmCostByLaunch_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("a report for graphics cards");
            using var context = accelerator is CLAccelerator cl ? Context.Create(builder => builder.OpenCL(d => d.DeviceId == ((CLDevice)cl.Device).DeviceId).Profiling().EnableAlgorithms()) : null;
            using var profiled = context?.GetCLDevices()[0].CreateCLAccelerator(context);
            var acc = profiled ?? accelerator;
            LaunchMeasurement measurement;
            try { measurement = acc.MeasureLaunches(); }
            catch (NotSupportedException e) { throw new UnsupportedTestException(e.Message); }
            using (measurement)
            {
                var stream = acc.DefaultStream;
                var reduce = acc.CreateReduction<int, Stride1D.Dense, AddInt32>();
                var scan = acc.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive);
                var sort = acc.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>();
                var sortPairs = acc.CreateRadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense, AscendingInt32>();
                double slowest = 0;
                foreach (int n in new[] { 1 << 16, 1 << 23 })
                {
                    if (slowest * 128 > 5_000) break;   // software renderers
                    var numbers = new int[n]; var random = new Random(5);
                    for (int i = 0; i < n; i++) numbers[i] = random.Next(int.MinValue, int.MaxValue);
                    using var source = acc.Allocate1D(numbers); using var keys = acc.Allocate1D<int>(n); using var values = acc.Allocate1D<int>(n); using var one = acc.Allocate1D<int>(1);
                    using var temp = acc.Allocate1D<int>(Math.Max(acc.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(n), acc.ComputeScanTempStorageSize<int>(n)));
                    foreach (var (name, launch) in new (string, Action)[]
                    {
                        ("reduce", () => reduce(stream, source.View, one.View.AsContiguous())),
                        ("scan", () => scan(stream, source.View, values.View, temp.View.AsContiguous())),
                        ("sort", () => sort(stream, keys.View, temp.View.AsContiguous())),
                        ("sort of pairs", () => sortPairs(stream, keys.View, values.View, temp.View.AsContiguous())),
                    })
                    {
                        LaunchReport? best = null;
                        for (int r = 0; r < 4; r++)
                        {
                            source.View.CopyTo(stream, keys.View); await acc.SynchronizeAsync();
                            launch(); var report = await measurement.TakeAsync();
                            if (r > 0 && (best == null || report.Total < best.Total)) best = report;
                        }
                        if (best == null || best.Launches.Count == 0) throw new Exception($"{name}: no launches in the report");
                        slowest = Math.Max(slowest, best.Total.TotalMilliseconds);
                        Console.WriteLine($"[report] {acc.AcceleratorType} {acc.Name}, {n} ints, {name}: {best.ToString().Replace("\r", "").Replace("\n", " | ")}");
                    }
                }
            }
        });
    }
}
