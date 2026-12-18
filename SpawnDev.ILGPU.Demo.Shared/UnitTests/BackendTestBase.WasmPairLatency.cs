using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void PairCopy(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i];
        static void PairAdd(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i] + 1f;
        // the argument shape of SpawnDev.ILGPU.ML's packed convolution
        struct PairParams { public int N, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, Plus; }
        static void PairCopyStruct(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y, PairParams p)
        { for (int j = 0; j < 32; j++) { int at = i * 32 + j; if (at < p.N) y[at] = x[at]; } }
        static void PairAddStruct(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y, PairParams p)
        { for (int j = 0; j < 32; j++) { int at = i * 32 + j; if (at < p.N) y[at] = x[at] + p.Plus; } }
        static void PairGrouped(ArrayView<float> x, ArrayView<float> y) { int i = Grid.GlobalIndex.X; y[i] = x[i] + 1f; }
        static void PairBarrier(ArrayView<float> x, ArrayView<float> y) { int i = Grid.GlobalIndex.X; y[i] = x[i]; Group.Barrier(); y[i] += 1f; }

        /// <summary>
        /// Wasm: the time of small dispatches up to SynchronizeAsync, alone and behind another one, by kind of kernel and with pipelining on and
        /// off (report; SpawnDev.ILGPU.ML saw ~4 ms for a copy and a kernel, 0.9 ms for one dispatch). Every result is checked.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task WasmPairLatency_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm dispatch latency");
            const int n = 4096, large = 70000; // large: more than one worker by the thread count
            var x = new float[large]; for (int i = 0; i < x.Length; i++) x[i] = i;
            using var big = accelerator.Allocate1D<float>(1 << 24); // 64 MB, of which a kernel uses n floats
            using var a = accelerator.Allocate1D(x); using var b = accelerator.Allocate1D<float>(large); using var c = accelerator.Allocate1D<float>(large);
            var stream = accelerator.DefaultStream;
            var copy = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(PairCopy);
            var add = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(PairAdd);
            var grouped = accelerator.LoadKernel<ArrayView<float>, ArrayView<float>>(PairGrouped);
            var barrier = accelerator.LoadKernel<ArrayView<float>, ArrayView<float>>(PairBarrier);
            var config = new KernelConfig(n / 64, 64);
            var copyStruct = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PairParams>(PairCopyStruct);
            var addStruct = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PairParams>(PairAddStruct);
            var pars = new PairParams { N = n, Plus = 1, A9 = 9 };
            var cases = new (string Name, float Plus, Action Run)[]
            {
                ("add", 1, () => add(stream, n, a.View, c.View)),
                ("add large", 1, () => add(stream, large, a.View, c.View)),
                ("grouped", 1, () => grouped(stream, config, a.View, c.View)),
                ("barrier", 1, () => barrier(stream, config, a.View, c.View)),
                ("add struct", 1, () => addStruct(n / 32, a.View, c.View, pars)),
                ("copy struct, add struct", 1, () => { copyStruct(n / 32, a.View, b.View, pars); addStruct(n / 32, b.View, c.View, pars); }),
                ("copy, add struct", 1, () => { copy(stream, n, a.View, b.View); addStruct(n / 32, b.View, c.View, pars); }),
                ("25 pairs copy, add", 1, () => { for (int q = 0; q < 25; q++) { copy(stream, n, a.View, b.View); add(stream, n, b.View, c.View); } }),
                ("25 pairs struct", 1, () => { for (int q = 0; q < 25; q++) { copyStruct(n / 32, a.View, b.View, pars); addStruct(n / 32, b.View, c.View, pars); } }),
                ("25 pairs struct, new buffer each", 1, () =>
                {
                    for (int q = 0; q < 25; q++)
                    {
                        using var scratch = accelerator.Allocate1D<float>(n);
                        copyStruct(n / 32, a.View, scratch.View, pars); addStruct(n / 32, scratch.View, c.View, pars);
                    }
                }),
                ("copy, add over a 64 MB buffer", 1, () => { copy(stream, n, a.View, big.View); add(stream, n, big.View, c.View); }),
                ("25 pairs over a 64 MB buffer", 1, () => { for (int q = 0; q < 25; q++) { copy(stream, n, a.View, big.View); add(stream, n, big.View, c.View); } }),
                ("copy, barrier over a 64 MB buffer", 1, () => { copy(stream, n, a.View, big.View); barrier(stream, config, big.View, c.View); }),
                ("copy, add", 1, () => { copy(stream, n, a.View, b.View); add(stream, n, b.View, c.View); }),
                ("CopyTo, add", 1, () => { a.View.CopyTo(stream, b.View); add(stream, n, b.View, c.View); }),
                ("copy, add large", 1, () => { copy(stream, large, a.View, b.View); add(stream, large, b.View, c.View); }),
                ("small copy, add large", 1, () => { copy(stream, n, a.View, b.View); add(stream, large, a.View, c.View); }),
                ("copy, grouped", 1, () => { copy(stream, n, a.View, b.View); grouped(stream, config, b.View, c.View); }),
                ("copy, barrier", 1, () => { copy(stream, n, a.View, b.View); barrier(stream, config, b.View, c.View); }),
                ("barrier, add", 1, () => { barrier(stream, config, a.View, b.View); add(stream, n, a.View, c.View); }),
                ("barrier, barrier", 2, () => { barrier(stream, config, a.View, b.View); barrier(stream, config, b.View, c.View); }),
            };
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch, keep = WasmAccelerator.KeepBuffersInPlace;
            try
            {
                foreach (var (on, inPlace) in new[] { (true, true), (true, false), (false, true) })
                {
                    WasmAccelerator.KeepBuffersInPlace = inPlace;
                    WasmAccelerator.EnablePipelinedDispatch = on;
                    var line = new List<string>();
                    foreach (var (name, plus, run) in cases)
                    {
                        var times = new List<double>(); long piped = 0;
                        for (int rep = 0; rep < (name.Contains("64 MB") ? 12 : 35); rep++)
                        {
                            long before = WasmAccelerator.PipelinedDispatchCount;
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            run();
                            await accelerator.SynchronizeAsync();
                            if (rep >= 5) times.Add(sw.Elapsed.TotalMilliseconds);
                            piped = WasmAccelerator.PipelinedDispatchCount - before;
                        }
                        times.Sort();
                        line.Add($"{name} {times[times.Count / 2]:F2} (best {times[0]:F2}, {piped} piped)");
                        var got = await c.CopyToHostAsync();
                        for (int i = 0; i < n; i++) if (got[i] != x[i] + plus) throw new Exception($"{name}, pipelining {on}: element {i} = {got[i]}, expected {x[i] + plus}");
                    }
                    Console.WriteLine($"[report] pair latency, pipelining {(on ? "on" : "off")}, buffers kept in place {(inPlace ? "on" : "off")}, median ms: {string.Join("; ", line)}");
                }
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmAccelerator.KeepBuffersInPlace = keep; }
        });

        static void LayoutMix(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<float> z) => z[i] = x[i] * 0.5f + y[i] * 0.25f + 1f; // stays small

        /// <summary>
        /// Random chains over buffers of different sizes, in every argument order, with buffer copies, host writes and waits in between: the bytes
        /// must be those of the same steps on the host, wherever the dispatches leave the buffers in memory.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task BufferPlacement_RandomChains_MatchHost() => await RunTest(async accelerator =>
        {
            int[] sizes = { 20000, 33000, 70001, 20000, 1000, 131072, 16384, 40000 };
            var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(LayoutMix);
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch;
            try
            {
                for (int round = 0; round < 4; round++)
                {
                    WasmAccelerator.EnablePipelinedDispatch = (round & 1) == 0; // only Wasm reads it
                    var rnd = new Random(900 + round);
                    var host = new float[sizes.Length][]; var device = new MemoryBuffer1D<float, Stride1D.Dense>[sizes.Length];
                    try
                    {
                        for (int b = 0; b < sizes.Length; b++)
                        {
                            host[b] = new float[sizes[b]];
                            for (int i = 0; i < sizes[b]; i++) host[b][i] = (float)rnd.Next(-64, 64);
                            device[b] = accelerator.Allocate1D(host[b]);
                        }
                        int previous = 0;
                        for (int step = 0; step < 120; step++)
                        {
                            int what = rnd.Next(20);
                            // mostly a chain: the last output is an input, as argument 1 or 2
                            int x = rnd.Next(3) > 0 ? previous : rnd.Next(sizes.Length), y = rnd.Next(sizes.Length), z = rnd.Next(sizes.Length);
                            if (what == 0)
                            {
                                var fresh = new float[sizes[z]]; for (int i = 0; i < fresh.Length; i++) fresh[i] = rnd.Next(-64, 64);
                                device[z].CopyFromCPU(fresh); host[z] = fresh;
                            }
                            else if (what == 1 && x != z)
                            {
                                int n = Math.Min(sizes[x], sizes[z]);
                                device[x].View.SubView(0, n).CopyTo(accelerator.DefaultStream, device[z].View.SubView(0, n)); Array.Copy(host[x], host[z], n);
                            }
                            else if (what == 2) await accelerator.SynchronizeAsync();
                            else
                            {
                                if (y == x) y = (x + 1) % sizes.Length; // WebGPU: one buffer, one binding
                                if (z == x || z == y) continue;
                                if (rnd.Next(2) == 0) (x, y) = (y, x);
                                int n = Math.Min(Math.Min(sizes[x], sizes[y]), sizes[z]); if (rnd.Next(3) == 0) n = Math.Max(1, n / 3);
                                kernel(accelerator.DefaultStream, n, device[x].View, device[y].View, device[z].View);
                                for (int i = 0; i < n; i++) host[z][i] = host[x][i] * 0.5f + host[y][i] * 0.25f + 1f;
                            }
                            previous = z;
                        }
                        await accelerator.SynchronizeAsync();
                        for (int b = 0; b < sizes.Length; b++)
                        {
                            var got = await device[b].CopyToHostAsync();
                            for (int i = 0; i < got.Length; i++)
                                if (Math.Abs(got[i] - host[b][i]) > 1e-3f) throw new Exception($"round {round}, buffer {b}, element {i}: {got[i]}, expected {host[b][i]}");
                        }
                    }
                    finally { foreach (var d in device) d?.Dispose(); }
                }
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; }
        });

        // a wavefront step: groups of a few threads that read their neighbours' results through shared memory, two barriers
        static void BarrierStep(ArrayView<float> x, ArrayView<float> y)
        {
            var shared = SharedMemory.Allocate<float>(64);
            int t = Group.IdxX, i = Grid.GlobalIndex.X;
            shared[t] = x[i];
            Group.Barrier();
            float sum = shared[t] + shared[(t + 1) % Group.DimX];
            Group.Barrier();
            shared[t] = sum * 0.5f;
            Group.Barrier();
            y[i] = shared[(t + Group.DimX - 1) % Group.DimX] + 1f;
        }

        /// <summary>Wasm: small barrier dispatches (a few groups of 16-64 threads, as a codec's wavefront step) by the number of workers (report; every result checked).</summary>
        [TestMethod(Timeout = 120000)]
        public async Task WasmBarrierWorkers_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm worker sizing");
            var kernel = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>>(BarrierStep);
            var x = new float[64 * 64]; for (int i = 0; i < x.Length; i++) x[i] = i % 97;
            using var dx = accelerator.Allocate1D(x); using var dy = accelerator.Allocate1D<float>(x.Length);
            int saved = WasmAccelerator.BarrierMinThreadsPerWorker; bool byTime = WasmAccelerator.ChooseBarrierWorkersByTime;
            try
            {
                foreach (var (groups, size) in new[] { (3, 16), (3, 32), (3, 64), (16, 64), (64, 64) })
                {
                    var line = new List<string>();
                    var want = new float[groups * size];
                    for (int g = 0; g < groups; g++)
                        for (int t = 0; t < size; t++)
                        {
                            int i = g * size + t, l = g * size + (t + size - 1) % size;
                            want[i] = (x[l] + x[g * size + (t + size) % size]) * 0.5f + 1f;
                        }
                    foreach (int perWorker in new[] { 0, 1, 16, 32, 64, 128, 100000 })
                    {
                        // 0: the default (timed choice); the others with it off
                        WasmAccelerator.ChooseBarrierWorkersByTime = perWorker == 0;
                        WasmAccelerator.BarrierMinThreadsPerWorker = Math.Max(1, perWorker);
                        var times = new List<double>();
                        for (int rep = 0; rep < 40; rep++)
                        {
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            for (int q = 0; q < 10; q++) kernel(new KernelConfig(groups, size), dx.View, dy.View);
                            await accelerator.SynchronizeAsync();
                            if (rep >= 5) times.Add(sw.Elapsed.TotalMilliseconds / 10);
                        }
                        times.Sort();
                        var got = await dy.CopyToHostAsync();
                        for (int i = 0; i < want.Length; i++)
                            if (got[i] != want[i]) throw new Exception($"{groups} x {size}, {perWorker} threads a worker: element {i} = {got[i]}, expected {want[i]}");
                        line.Add($"{(perWorker == 0 ? "default" : perWorker == 100000 ? "one worker" : perWorker + " a worker")}: {times[times.Count / 2]:F3}");
                    }
                    Console.WriteLine($"[report] barrier choices after {groups} x {size}: {((WasmAccelerator)accelerator).BarrierChoicesDiagnostic}");
                    Console.WriteLine($"[report] barrier dispatch {groups} x {size} threads, ms a dispatch (median of 35 x 10): {string.Join(", ", line)}");
                }
            }
            finally { WasmAccelerator.BarrierMinThreadsPerWorker = saved; WasmAccelerator.ChooseBarrierWorkersByTime = byTime; }
        });

        // about n * 64 * 40 multiply-adds per item, so the medium kernel can be sized in ms
        static void MediumWork(Index1D i, ArrayView<float> x, ArrayView<float> y, int rounds)
        {
            float acc = x[i % (int)x.Length];
            for (int r = 0; r < rounds; r++) acc = acc * 0.999f + 0.001f;
            y[i] = acc;
        }

        /// <summary>
        /// Wasm: a chain of light (pipelined) kernels with a medium one of few threads between them, as a codec's call, by the time from which a kernel
        /// is spread over more workers (report). SpawnDev.Codecs' FLAC spread 54- and 270-thread kernels over 5-7 workers.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task WasmSpreadThreshold_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm worker sizing");
            var light = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(PairAdd);
            var medium = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, int>(MediumWork);
            var x = new float[4096]; for (int i = 0; i < x.Length; i++) x[i] = i % 13;
            using var a = accelerator.Allocate1D(x); using var b = accelerator.Allocate1D<float>(4096); using var c = accelerator.Allocate1D<float>(4096);
            double saved = WasmAccelerator.SpreadFromMs;
            try
            {
                foreach (int rounds in new[] { 20000, 50000, 100000, 200000 })
                {
                    var line = new List<string>();
                    float[]? first = null;
                    foreach (double from in new[] { double.MaxValue, 1.5, 3.0, 6.0 })
                    {
                        WasmAccelerator.SpreadFromMs = from;
                        var times = new List<double>();
                        for (int rep = 0; rep < 14; rep++)
                        {
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            for (int q = 0; q < 4; q++)
                            {
                                light(accelerator.DefaultStream, 4096, a.View, b.View);
                                medium(accelerator.DefaultStream, 54, b.View, c.View, rounds);
                                light(accelerator.DefaultStream, 4096, c.View, b.View);
                            }
                            await accelerator.SynchronizeAsync();
                            if (rep >= 4) times.Add(sw.Elapsed.TotalMilliseconds);
                        }
                        times.Sort();
                        var got = await b.CopyToHostAsync();
                        first ??= got;
                        for (int i = 0; i < got.Length; i++) if (got[i] != first[i]) throw new Exception($"rounds {rounds}, from {from}: element {i} differs");
                        line.Add($"{(from == double.MaxValue ? "never" : from.ToString("F1"))}: {times[times.Count / 2]:F2}");
                    }
                    Console.WriteLine($"[report] spread threshold, chain of 4 x (light, 54 threads x {rounds} rounds, light), ms by spread-from: {string.Join(", ", line)}");
                }
            }
            finally { WasmAccelerator.SpreadFromMs = saved; }
        });

        /// <summary>
        /// Wasm (report): where the time of a serialized dispatch goes (WasmDispatchProfile), for a light kernel on one worker, a heavy one spread
        /// over the pool, and a small barrier kernel; each 200 times with a wait every 25, as a model's decode step.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task WasmDispatchProfile_Serialized_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm dispatch profile");
            var x = new float[1 << 16]; for (int i = 0; i < x.Length; i++) x[i] = i % 31;
            using var a = accelerator.Allocate1D(x); using var b = accelerator.Allocate1D<float>(1 << 16); using var c = accelerator.Allocate1D<float>(1 << 16);
            var add = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(PairAdd);
            var heavy = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, int>(MediumWork);
            var barrier = accelerator.LoadKernel<ArrayView<float>, ArrayView<float>>(BarrierStep);
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch, profile = WasmDispatchProfile.Enabled;
            try
            {
                WasmAccelerator.EnablePipelinedDispatch = false;
                foreach (var (name, run) in new (string, Action)[]
                {
                    // first: also warms the dispatch path up (it runs interpreted at first: the first ~200 dispatches of a page cost ~0.4 ms more)
                    ("light, 4096 threads, first", () => add(accelerator.DefaultStream, 4096, a.View, b.View)),
                    ("heavy, 8192 threads x 2000 rounds", () => heavy(accelerator.DefaultStream, 8192, a.View, c.View, 2000)),
                    ("barrier, 3 x 64", () => barrier(accelerator.DefaultStream, new KernelConfig(3, 64), a.View, b.View)),
                    ("light, 4096 threads, warm", () => add(accelerator.DefaultStream, 4096, a.View, b.View)),
                })
                {
                    for (int w = 0; w < 30; w++) run(); // warm: compiled, timed, homes in place
                    await accelerator.SynchronizeAsync();
                    WasmDispatchProfile.Reset(); WasmDispatchProfile.Enabled = true;
                    long hits = WasmResidency.Hits, backs = WasmResidency.WriteBacks;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int r = 0; r < 200; r++) { run(); if (r % 25 == 24) await accelerator.SynchronizeAsync(); }
                    await accelerator.SynchronizeAsync();
                    WasmDispatchProfile.Enabled = false;
                    Console.WriteLine($"[report] dispatch profile, {name}: {sw.Elapsed.TotalMilliseconds / 200:F3} ms a dispatch wall, residency hits {WasmResidency.Hits - hits}, write-backs {WasmResidency.WriteBacks - backs}, copied in {WasmDispatchProfile.CopyInBytes / 200} bytes a dispatch; {WasmDispatchProfile.Summary()}");
                }
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmDispatchProfile.Enabled = profile; }
        });
    }
}
