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
        static void ResidentMix(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<float> z) => z[i] = x[i] * 0.5f + y[i] * 0.25f + 1f;

        /// <summary>
        /// Wasm: buffers kept at their homes across dispatches, with a budget so small that homes are evicted all the time, random chains,
        /// host writes, buffer copies, waits, and with pipelining on and off: the bytes are those of the same steps on the host.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_TinyBudget_RandomChains_MatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            int[] sizes = { 20000, 33000, 70001, 20000, 1000, 131072, 16384, 40000 };
            var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentMix);
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch, resident = WasmAccelerator.KeepBuffersResident;
            long budget = WasmAccelerator.ResidentBudgetBytes;
            try
            {
                WasmAccelerator.KeepBuffersResident = true; // off by default since 5.4.88: this tests them
                for (int round = 0; round < 6; round++)
                {
                    WasmAccelerator.EnablePipelinedDispatch = (round & 1) == 0;
                    // rounds 0-1 a budget of about three buffers, 2-3 of about one and a half, 4-5 the default
                    WasmAccelerator.ResidentBudgetBytes = round < 2 ? 700_000 : round < 4 ? 350_000 : 0;
                    var rnd = new Random(1900 + round);
                    var host = new float[sizes.Length][]; var device = new MemoryBuffer1D<float, Stride1D.Dense>[sizes.Length];
                    try
                    {
                        for (int b = 0; b < sizes.Length; b++)
                        {
                            host[b] = new float[sizes[b]];
                            for (int i = 0; i < sizes[b]; i++) host[b][i] = rnd.Next(-64, 64);
                            device[b] = accelerator.Allocate1D(host[b]);
                        }
                        int previous = 0;
                        for (int step = 0; step < 150; step++)
                        {
                            int what = rnd.Next(24);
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
                            else if (what == 3)
                            {
                                var got = await device[z].CopyToHostAsync(); // a host read in the middle of a chain
                                for (int i = 0; i < got.Length; i++)
                                    if (Math.Abs(got[i] - host[z][i]) > 1e-3f) throw new Exception($"round {round}, step {step}, read of buffer {z}, element {i}: {got[i]}, expected {host[z][i]}");
                            }
                            else
                            {
                                if (y == x) y = (x + 1) % sizes.Length;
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
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmAccelerator.ResidentBudgetBytes = budget; WasmAccelerator.KeepBuffersResident = resident; }
        });

        /// <summary>
        /// Wasm: a KV-cache-like append: each step copies a fresh slice into a cache buffer (device to device, at its own offset) that is otherwise only
        /// read, so it gets a home; dispatches read the cache and a weight buffer. Homes on, pipelining on and off, a host read now and then: every
        /// dispatch sees the appended bytes (the copy also writes the cache's range held in the linear memory, WasmResidency.CopyIntoHeld).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_DeviceCopyIntoHomedCache_MatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            const int slice = 1000, steps = 40, n = slice * steps;
            var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentMix);
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch, resident = WasmAccelerator.KeepBuffersResident;
            try
            {
                WasmAccelerator.KeepBuffersResident = true;
                foreach (bool pipe in new[] { false, true })
                {
                    WasmAccelerator.EnablePipelinedDispatch = pipe;
                    var rnd = new Random(2026 + (pipe ? 1 : 0));
                    var hw = new float[n]; for (int i = 0; i < n; i++) hw[i] = rnd.Next(-64, 64);
                    var hc = new float[n];
                    using var w = accelerator.Allocate1D(hw);
                    using var cache = accelerator.Allocate1D<float>(n); cache.MemSetToZero();
                    using var src = accelerator.Allocate1D<float>(slice);
                    using var output = accelerator.Allocate1D<float>(n);
                    for (int step = 0; step < steps; step++)
                    {
                        var fresh = new float[slice]; for (int i = 0; i < slice; i++) fresh[i] = rnd.Next(-64, 64);
                        src.CopyFromCPU(fresh);
                        src.View.CopyTo(accelerator.DefaultStream, cache.View.SubView(step * slice, slice));
                        Array.Copy(fresh, 0, hc, step * slice, slice);
                        for (int r = 0; r < 3; r++)
                            kernel(accelerator.DefaultStream, n, cache.View, w.View, output.View);
                        if (step % 7 == 6 || step == steps - 1)
                        {
                            var got = await output.CopyToHostAsync();
                            for (int i = 0; i < n; i++)
                            {
                                float want = hc[i] * 0.5f + hw[i] * 0.25f + 1f;
                                if (Math.Abs(got[i] - want) > 1e-3f) throw new Exception($"pipelining {pipe}, step {step}, element {i}: {got[i]}, expected {want}");
                            }
                        }
                        if (step % 11 == 10)
                        {
                            var gotCache = await cache.CopyToHostAsync(); // a host read of the cache between appends
                            for (int i = 0; i < n; i++) if (gotCache[i] != hc[i]) throw new Exception($"pipelining {pipe}, step {step}, cache element {i}: {gotCache[i]}, expected {hc[i]}");
                        }
                    }
                }
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmAccelerator.KeepBuffersResident = resident; }
        });

        static void ResidentReadMany(Index1D i, ArrayView<float> w, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i] + w[(i * 7) % (int)w.Length];

        /// <summary>
        /// Wasm (report): a model-like loop: 24 large weight buffers read in turn, one small activation written, a wait every 24 dispatches;
        /// ms a round, homes off / on, and how often a buffer had to be copied in.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_WeightsLoop_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            const int layers = 24, weights = 1 << 19, act = 4096; // 24 x 2 MB of weights
            var w = new MemoryBuffer1D<float, Stride1D.Dense>[layers];
            var rnd = new Random(1950);
            using var a = accelerator.Allocate1D<float>(act); using var b = accelerator.Allocate1D<float>(act);
            a.MemSetToZero();
            bool resident = WasmAccelerator.KeepBuffersResident, pipelining = WasmAccelerator.EnablePipelinedDispatch;
            try
            {
                for (int l = 0; l < layers; l++) { var h = new float[weights]; for (int i = 0; i < weights; i++) h[i] = rnd.Next(-3, 4); w[l] = accelerator.Allocate1D(h); }
                var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentReadMany);
                var line = new List<string>(); float[]? first = null;
                // the serialized path (homes are not used by the pipeline; a model's large dispatches are serialized: 1825 of 1840 for qwen2.5)
                WasmAccelerator.EnablePipelinedDispatch = false;
                foreach (bool on in new[] { false, true, false, true })
                {
                    WasmAccelerator.KeepBuffersResident = on;
                    a.MemSetToZero();
                    var times = new List<double>();
                    for (int round = 0; round < 8; round++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int l = 0; l < layers; l++)
                            if ((l & 1) == 0) k(accelerator.DefaultStream, act, w[l].View, a.View, b.View); else k(accelerator.DefaultStream, act, w[l].View, b.View, a.View);
                        await accelerator.SynchronizeAsync();
                        if (round >= 2) times.Add(sw.Elapsed.TotalMilliseconds);
                    }
                    times.Sort();
                    var got = await a.CopyToHostAsync();
                    if (first == null) first = got;
                    else for (int i = 0; i < act; i++) if (got[i] != first[i]) throw new Exception($"homes {on}: element {i} = {got[i]}, expected {first[i]}");
                    line.Add($"{(on ? "on" : "off")} {times[times.Count / 2]:F1}");
                }
                Console.WriteLine($"[report] weights loop (24 x 2 MB read, a wait every 24 dispatches, serialized), ms a round, homes: {string.Join(", ", line)}");
            }
            finally { WasmAccelerator.KeepBuffersResident = resident; WasmAccelerator.EnablePipelinedDispatch = pipelining; foreach (var x in w) x?.Dispose(); }
        });
    }
}
