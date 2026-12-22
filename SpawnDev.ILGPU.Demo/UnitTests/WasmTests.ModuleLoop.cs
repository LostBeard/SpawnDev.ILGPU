using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.ILGPU.Wasm.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.UnitTests
{
    // The item loop of a kernel without barriers, inside its module (WasmBackend.KernelLoopInModule) and in the worker's JS.
    public partial class WasmTests
    {
        static void ModuleLoopWrap(Index1D i, ArrayView<float> x, ArrayView<float> w, ArrayView<float> y) => y[i] = x[i] * 0.5f + w[i % w.IntLength];
        static void ModuleLoopAdd(Index1D i, ArrayView<float> x, ArrayView<float> w, ArrayView<float> y) => y[i] = x[i] + w[i];
        static void ModuleLoopBranch(Index1D i, ArrayView<float> x, ArrayView<float> w, ArrayView<float> y) { if (x[i] > w[i]) y[i] = x[i] - 1f; else y[i] = w[i] * 2f; }
        static void ModuleLoopGrouped(ArrayView<int> y) => y[Grid.GlobalIndex.X] = Group.IdxX * 1000 + Grid.IdxX * 10 + Group.DimX;

        /// <summary>Both loops give the host's values for item counts around the SIMD step and the worker split, and for a grouped kernel without a barrier.</summary>
        [TestMethod(Timeout = 120000)]
        public async Task ModuleLoop_OnAndOff_MatchHost()
        {
            bool saved = WasmBackend.KernelLoopInModule;
            try
            {
                foreach (bool on in new[] { true, false })
                {
                    WasmBackend.KernelLoopInModule = on;
                    using var ctx = Context.Create().EnableAlgorithms().EnableWasmAlgorithms().Wasm().ToContext();
                    using var acc = await ctx.CreateWasmAcceleratorAsync();
                    var rnd = new Random(2112);
                    foreach (int n in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 4095, 4096, 4097, 50001 })
                    {
                        var hx = new float[n]; var hw = new float[n];
                        for (int i = 0; i < n; i++) { hx[i] = rnd.Next(-64, 64); hw[i] = rnd.Next(-64, 64); }
                        using var x = acc.Allocate1D(hx); using var w = acc.Allocate1D(hw);
                        foreach (var (name, body, want) in new (string, Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>, Func<int, float>)[]
                        {
                            ("wrap", ModuleLoopWrap, i => hx[i] * 0.5f + hw[i]), ("add", ModuleLoopAdd, i => hx[i] + hw[i]),
                            ("branch", ModuleLoopBranch, i => hx[i] > hw[i] ? hx[i] - 1f : hw[i] * 2f),
                        })
                        {
                            var kernel = acc.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(body);
                            foreach (bool now in new[] { on, !on }) // the second time the loaded kernel runs with the switch turned over
                            {
                                WasmBackend.KernelLoopInModule = now;
                                using var y = acc.Allocate1D<float>(n + 8); // the last 8: an item past the end would write there
                                kernel(acc.DefaultStream, n, x.View, w.View, y.View);
                                await acc.SynchronizeAsync();
                                var got = await y.CopyToHostAsync();
                                for (int i = 0; i < n + 8; i++)
                                    if (got[i] != (i < n ? want(i) : 0f)) throw new Exception($"compiled with the loop in the module {on}, run with {now}, {name}, {n} items: [{i}] = {got[i]}, expected {(i < n ? want(i) : 0f)}");
                            }
                            WasmBackend.KernelLoopInModule = on;
                        }
                    }
                    foreach (var (groups, size) in new[] { (1, 1), (3, 5), (7, 64), (100, 33) })
                    {
                        using var y = acc.Allocate1D<int>(groups * size);
                        acc.LoadStreamKernel<ArrayView<int>>(ModuleLoopGrouped)(new KernelConfig(groups, size), y.View);
                        await acc.SynchronizeAsync();
                        var got = await y.CopyToHostAsync();
                        for (int i = 0; i < got.Length; i++)
                            if (got[i] != i % size * 1000 + i / size * 10 + size) throw new Exception($"loop in the module {on}, {groups} groups of {size}: [{i}] = {got[i]}, expected {i % size * 1000 + i / size * 10 + size}");
                    }
                }
            }
            finally { WasmBackend.KernelLoopInModule = saved; }
        }

        /// <summary>Report: ns an item of one kernel on one worker, first alone, then after other kernels of the same argument count ran in the page.</summary>
        [TestMethod(Timeout = 120000)]
        public async Task ModuleLoop_OnAndOff_Report()
        {
            bool saved = WasmBackend.KernelLoopInModule;
            const int n = 1 << 18;
            try
            {
                foreach (bool on in new[] { false, true, false, true })
                {
                    WasmBackend.KernelLoopInModule = on;
                    using var ctx = Context.Create().EnableAlgorithms().EnableWasmAlgorithms().Wasm().ToContext();
                    using var acc = await ctx.CreateWasmAcceleratorAsync(new WasmBackendOptions { WorkerCount = 1 });
                    using var x = acc.Allocate1D<float>(n); using var w = acc.Allocate1D<float>(n); using var y = acc.Allocate1D<float>(n);
                    async Task<double> Best(Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>> body)
                    {
                        var k = acc.LoadAutoGroupedKernel(body); double best = double.MaxValue;
                        for (int r = 0; r < 30; r++)
                        {
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            k(acc.DefaultStream, n, x.View, w.View, y.View); await acc.SynchronizeAsync();
                            if (r >= 10) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                        }
                        return best * 1e6 / n;
                    }
                    double alone = await Best(ModuleLoopWrap), add = await Best(ModuleLoopAdd), branch = await Best(ModuleLoopBranch), after = await Best(ModuleLoopWrap);
                    Console.WriteLine($"[report] flat kernels, 1 worker, loop in {(on ? "the module" : "JS")}: wrap alone {alone:F1} ns an item, add {add:F1}, branch {branch:F1}, wrap after the others {after:F1}");
                }
            }
            finally { WasmBackend.KernelLoopInModule = saved; }
        }
    }
}
