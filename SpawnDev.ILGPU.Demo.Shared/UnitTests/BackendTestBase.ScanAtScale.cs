using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Global scan (accelerator.CreateScan) at the sizes a consumer actually reaches, against a CPU prefix sum.
    //
    // The existing global-scan tests stop at 8,000 elements. SpawnScene's GPU densify compacts 600K-1.6M splats with
    // an exclusive scan, and on WebGPU it was WRONG from ~70K elements (2026-10-05, SpawnScene trainer gate):
    // n=615,764 had 271,700 (2% ones) to 599,380 (97% ones) wrong prefixes, the first at a 256-element chunk boundary
    // inside a tile, values noisy run to run. 4,095 and 4,097 passed. Sparse AND dense inputs, exclusive AND
    // inclusive, because they failed at different places.
    public abstract partial class BackendTestBase
    {
        [TestMethod]
        public async Task GlobalExclusiveScanAtScaleTest() => await RunTest(async accelerator =>
            await CheckGlobalScanAtScale(accelerator, ScanKind.Exclusive));

        [TestMethod]
        public async Task GlobalInclusiveScanAtScaleTest() => await RunTest(async accelerator =>
            await CheckGlobalScanAtScale(accelerator, ScanKind.Inclusive));

        // Lengths at the edges of what a thread (16 elements), a row of a group and a launch of 256 groups take, with values that show an element
        // counted twice or left out, another operation than the sum, elements behind the end that must stay, and a scan in place.
        [TestMethod]
        public async Task GlobalScan_LengthsAtTheEdges() => await RunTest(async accelerator =>
        {
            var failures = new List<string>();
            foreach (var kind in new[] { ScanKind.Exclusive, ScanKind.Inclusive })
            {
                await CheckScanEdges<AddInt32>(accelerator, kind, 0, (a, b) => a + b, failures);
                await CheckScanEdges<MaxInt32>(accelerator, kind, int.MinValue, Math.Max, failures);
            }
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} scans wrong: " + string.Join("; ", failures.Take(12)));
        });

        static async Task CheckScanEdges<TOperation>(Accelerator accelerator, ScanKind kind, int identity, Func<int, int, int> apply, List<string> failures)
            where TOperation : struct, IScanReduceOperation<int>
        {
            const int Behind = 40;
            var scan = accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, TOperation>(kind);
            var sizes = new List<int> { 1, 2, 15, 16, 17, 31, 33, 255, 256, 257, 4_095, 4_096, 4_097 };
            // The CPU debug backend has an OS thread per GPU thread, and WebGL scans in another way
            if (accelerator.AcceleratorType != AcceleratorType.CPU && accelerator.AcceleratorType != AcceleratorType.WebGL)
                sizes.AddRange(new[] { 65_535, 65_537, 1_048_575, 1_048_576, 1_048_577, 1_052_673 });
            foreach (int n in sizes)
            {
                var rng = new Random(n);
                var data = new int[n + Behind];
                for (int i = 0; i < data.Length; i++) data[i] = rng.Next(-1000, 1000);
                var expected = new int[n];
                int run = identity;
                for (int i = 0; i < n; i++)
                {
                    int next = apply(run, data[i]);
                    expected[i] = kind == ScanKind.Exclusive ? run : next;
                    run = next;
                }
                using var temp = accelerator.Allocate1D<int>(Math.Max(1L, accelerator.ComputeScanTempStorageSize<int>(n)));
                using var input = accelerator.Allocate1D(data);
                using var output = accelerator.Allocate1D(data);
                foreach (bool inPlace in new[] { false, true })
                {
                    scan(accelerator.DefaultStream, input.View.SubView(0, n), (inPlace ? input : output).View.SubView(0, n), temp.View);
                    await accelerator.SynchronizeAsync();
                    var got = await (inPlace ? input : output).CopyToHostAsync<int>();
                    int first = -1;
                    for (int i = 0; i < got.Length && first < 0; i++)
                        if (got[i] != (i < n ? expected[i] : data[i])) first = i;
                    if (first >= 0)
                        failures.Add($"{typeof(TOperation).Name} {kind} n={n:N0}{(inPlace ? " in place" : "")}: [{first:N0}] is {got[first]:N0}, not {(first < n ? expected[first] : data[first]):N0}");
                }
            }
        }

        static async Task CheckGlobalScanAtScale(Accelerator accelerator, ScanKind kind)
        {
            var scan = accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(kind);
            var rng = new Random(20261005);
            var failures = new List<string>();
            // The plain CPU accelerator (ILGPU's debugging backend) runs every GPU thread as an OS thread: 615,764 elements took it
            // 171 s (exclusive) and 83 s, far over the test's 30 s, which went unnoticed because the test runner did not count time
            // spent before the first await. It gets a size that fits; Velocity (the production CPU backend) and every GPU and browser
            // backend run all four.
            var sizes = accelerator.AcceleratorType == AcceleratorType.CPU
                ? new[] { 4_097, 40_000 }
                : new[] { 4_097, 70_000, 615_764, 1_600_003 };
            foreach (int n in sizes)
            {
                foreach (double density in new[] { 0.02, 0.97 })
                {
                    var data = new int[n];
                    for (int i = 0; i < n; i++) data[i] = rng.NextDouble() < density ? 1 : 0;
                    using var input = accelerator.Allocate1D(data);
                    using var output = accelerator.Allocate1D<int>(n);
                    using var temp = accelerator.Allocate1D<int>(Math.Max(1L, accelerator.ComputeScanTempStorageSize<int>(n)));
                    scan(accelerator.DefaultStream, input.View, output.View, temp.View);
                    await accelerator.SynchronizeAsync();
                    var got = await output.CopyToHostAsync<int>();

                    int run = 0, wrong = 0, first = -1;
                    for (int i = 0; i < n; i++)
                    {
                        int expected = kind == ScanKind.Exclusive ? run : run + data[i];
                        if (got[i] != expected) { wrong++; if (first < 0) first = i; }
                        run += data[i];
                    }
                    if (wrong > 0)
                    {
                        int expectedFirst = data.Take(first).Sum() + (kind == ScanKind.Inclusive ? data[first] : 0);
                        failures.Add($"n={n:N0} {(density < 0.5 ? "sparse" : "dense")}: {wrong:N0} wrong, first at {first:N0} " +
                            $"(got {got[first]:N0}, expected {expectedFirst:N0})");
                    }
                }
            }
            if (failures.Count > 0)
                throw new Exception($"{kind} scan wrong: " + string.Join("; ", failures));
        }
    }
}
