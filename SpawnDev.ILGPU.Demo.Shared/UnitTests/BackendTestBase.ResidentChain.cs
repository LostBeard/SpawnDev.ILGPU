using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.ILGPU.Wasm.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void ChainStep(Index1D i, ArrayView<float> x, ArrayView<float> w, ArrayView<float> y) => y[i] = x[i] * 0.5f + w[i % (int)w.Length];

        /// <summary>
        /// Wasm (report): a Kokoro-like sentence (SpawnDev.ILGPU.ML on Wasm, homes on ~6 % slower with ~0 copy-ins, Tuvok run 240): 1,200 steps over
        /// 576 read-only weights and a pool of 6 intermediates written again at each reuse, small (pipeline candidates) and large launches, no wait
        /// until the host reads the result. Homes off / on / off / on, 5 sentences to settle, then 3 measured with the dispatch profile.
        /// </summary>
        [TestMethod(Timeout = 300000)]
        public async Task ResidentBuffers_PooledSentence_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator wasm) throw new UnsupportedTestException("Wasm linear memory");
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ChainStep);
            const int big = 1 << 18, small = 1 << 15;
            var rnd = new Random(2240);
            var weights = new MemoryBuffer1D<float, Stride1D.Dense>[576];
            var pool = new MemoryBuffer1D<float, Stride1D.Dense>[6];
            var tiny = new MemoryBuffer1D<float, Stride1D.Dense>[2];
            bool resident = WasmAccelerator.KeepBuffersResident, profile = WasmDispatchProfile.Enabled;
            var lines = new List<string>(); float[]? first = null;
            try
            {
                for (int l = 0; l < weights.Length; l++) { var h = new float[1 << 12]; for (int i = 0; i < h.Length; i++) h[i] = rnd.Next(-3, 4); weights[l] = accelerator.Allocate1D(h); }
                for (int p = 0; p < pool.Length; p++) pool[p] = accelerator.Allocate1D<float>(big);
                // runs of tiny launches (a model's small elementwise ops: the ones that pipeline)
                for (int t = 0; t < tiny.Length; t++) tiny[t] = accelerator.Allocate1D<float>(1024);
                tiny[0].MemSetToZero();
                using var tinyW = accelerator.Allocate1D(new float[1024]);
                async Task<float[]> Sentence()
                {
                    pool[0].MemSetToZero();
                    for (int s = 0; s < 1200; s++)
                    {
                        k(accelerator.DefaultStream, s % 3 == 0 ? big : small, pool[s % 6].View, weights[s % weights.Length].View, pool[(s + 1) % 6].View);
                        if (s % 30 == 29)
                            for (int j = 0; j < 10; j++) k(accelerator.DefaultStream, 1024, tiny[j % 2].View, tinyW.View, tiny[(j + 1) % 2].View);
                    }
                    return await pool[1200 % 6].View.SubView(0, small).CopyToHostAsync();
                }
                foreach (bool on in new[] { false, true, false, true })
                {
                    WasmAccelerator.KeepBuffersResident = on;
                    for (int r = 0; r < 5; r++) await Sentence();
                    var ms = new List<string>();
                    long hits = WasmResidency.Hits, wb = WasmResidency.WriteBacks, piped = WasmAccelerator.PipelinedDispatchCount;
                    long homed = WasmAccelerator.HomedCopyInsWhere(_ => true);
                    var whyBefore = WasmAccelerator.PipelineWhyCounts();
                    var wbBefore = WasmResidency.WriteBackWhyCounts();
                    WasmDispatchProfile.Reset(); WasmDispatchProfile.Enabled = true;
                    for (int r = 0; r < 3; r++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        var got = await Sentence();
                        ms.Add($"{sw.Elapsed.TotalMilliseconds:F0}");
                        if (first == null) first = got;
                        else for (int i = 0; i < got.Length; i++) if (got[i] != first[i]) throw new Exception($"homes {on}: element {i} = {got[i]}, expected {first[i]}");
                    }
                    WasmDispatchProfile.Enabled = false;
                    lines.Add($"{(on ? "on" : "off")} {string.Join(" ", ms)} ms (a sentence: hits {(WasmResidency.Hits - hits) / 3}, write-backs {(WasmResidency.WriteBacks - wb) / 3}, " +
                        $"pipelined {(WasmAccelerator.PipelinedDispatchCount - piped) / 3}, homed copy-ins {(WasmAccelerator.HomedCopyInsWhere(_ => true) - homed) / 3}, homes {wasm.HomeCountForTests}, " +
                        $"pages {wasm.LinearMemoryPages}) | small dispatches a sentence: {PipelineWhyDelta(whyBefore)} | write-backs a sentence: {WriteBackWhyDelta(wbBefore)} | {WasmDispatchProfile.Summary()}");
                }
                foreach (var l in lines) Console.WriteLine($"[report] pooled sentence (1200 steps, 576 x 16 KB weights, 6 x 1 MB pool), homes {l}");
            }
            finally
            {
                WasmAccelerator.KeepBuffersResident = resident; WasmDispatchProfile.Enabled = profile;
                foreach (var w in weights) w?.Dispose();
                foreach (var p in pool) p?.Dispose();
                foreach (var t in tiny) t?.Dispose();
            }
        });

        /// <summary>
        /// Wasm, homes on: a long chain keeping 200 outputs alive (a model's buffer pool, ~120 MB). The ranges they leave held in the linear memory may
        /// use only the window above the homes: laid out past the highest held range, they crept up to the memory's limit (SpawnDev.ILGPU.ML's Kokoro:
        /// ~330 MB before lazy write-back, then 1 GB, 757 grows, and no pipelining at the cap; Tuvok run 262). On its own accelerator with its own
        /// maximum: a linear memory is shared by every accelerator with the same maximum and never shrinks, so in a lane the default one is already
        /// large. The last arm lifts the window and must pass the bound, or this test does not reach the case.
        /// </summary>
        [TestMethod(Timeout = 300000)]
        public async Task ResidentBuffers_ManyHeldRanges_MemoryStaysInWindow() => await RunTest(async shared =>
        {
            if (shared is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            using var context = Context.Create().Wasm().ToContext();
            using var accelerator = await context.CreateWasmAcceleratorAsync(new WasmBackendOptions { MaxLinearMemoryPages = 8190 });
            var wasm = (WasmAccelerator)accelerator;
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ChainStep);
            var weights = new MemoryBuffer1D<float, Stride1D.Dense>[16];
            var fill = new Random(2262);
            bool resident = WasmAccelerator.KeepBuffersResident; long window = WasmAccelerator.HeldRangeWindowBytes;
            try
            {
                for (int l = 0; l < weights.Length; l++) { var h = new float[1 << 17]; for (int i = 0; i < h.Length; i++) h[i] = fill.Next(-3, 4); weights[l] = accelerator.Allocate1D(h); }
                // one round: 400 steps, a new 0.25-1 MB output each, every 4th step reads one of the outputs still alive instead of a weight
                async Task<float[]> Round()
                {
                    var rnd = new Random(77);
                    var live = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
                    var last = accelerator.Allocate1D<float>(1 << 18); last.MemSetToZero(); live.Add(last);
                    for (int step = 0; step < 400; step++)
                    {
                        int n = (1 << 16) << (step % 3);
                        var y = accelerator.Allocate1D<float>(n);
                        var w = step % 4 == 3 ? live[rnd.Next(live.Count)] : weights[step % weights.Length];
                        k(accelerator.DefaultStream, Math.Min(n, (int)last.Length), last.View, w.View, y.View);
                        live.Add(y); last = y;
                        if (live.Count > 200) { live[0].Dispose(); live.RemoveAt(0); }
                    }
                    var got = await last.CopyToHostAsync();
                    foreach (var b in live) b.Dispose();
                    return got;
                }
                WasmAccelerator.KeepBuffersResident = false;
                var expected = await Round();
                WasmAccelerator.KeepBuffersResident = true;
                // homes, window, the regions of one dispatch
                long bound = weights.Length * (4L << 17) + window + (1L << 20);
                foreach (var (arm, bytes) in new[] { ("window", window), ("no window", long.MaxValue / 4) })
                {
                    WasmAccelerator.HeldRangeWindowBytes = bytes;
                    var pages = new List<int>(); var ms = new List<string>();
                    long hits = WasmResidency.Hits; var wb = WasmResidency.WriteBackWhyCounts();
                    for (int round = 0; round < 6; round++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        var got = await Round();
                        ms.Add($"{sw.Elapsed.TotalMilliseconds:F0}"); pages.Add(wasm.LinearMemoryPages);
                        for (int i = 0; i < got.Length; i++) if (got[i] != expected[i]) throw new Exception($"{arm}, round {round}: element {i} = {got[i]}, expected {expected[i]}");
                    }
                    Console.WriteLine($"[report] many held ranges, {arm}: {string.Join(" ", ms)} ms, pages by round {string.Join(" ", pages)} (bound {bound >> 16}), hits a round {(WasmResidency.Hits - hits) / 6}, " +
                        $"write-backs in two rounds: {WriteBackWhyDelta(wb)}");
                    if (bytes == window && pages[5] * 65536L > bound) throw new Exception($"{arm}: the held ranges left their window: {pages[5]} pages, at most {bound >> 16} (by round {string.Join(" ", pages)})");
                    if (bytes != window && pages[5] * 65536L <= bound) throw new Exception($"{arm}: only {pages[5]} pages, within the bound of {bound >> 16}: this chain does not test the window");
                }
            }
            finally
            {
                WasmAccelerator.KeepBuffersResident = resident; WasmAccelerator.HeldRangeWindowBytes = window;
                foreach (var w in weights) w?.Dispose();
            }
        });

        static string WriteBackWhyDelta(Dictionary<string, (long Count, long Bytes)> before)
        {
            var parts = new List<string>();
            foreach (var kv in WasmResidency.WriteBackWhyCounts())
            {
                var b0 = before.GetValueOrDefault(kv.Key);
                long n = (kv.Value.Count - b0.Count) / 3, mb = (kv.Value.Bytes - b0.Bytes) / 3 / (1 << 20);
                if (n != 0) parts.Add($"{kv.Key} {n} ({mb} MB)");
            }
            parts.Sort();
            return parts.Count == 0 ? "none" : string.Join("; ", parts);
        }

        static string PipelineWhyDelta(Dictionary<string, long> before)
        {
            var parts = new List<string>();
            foreach (var kv in WasmAccelerator.PipelineWhyCounts())
            {
                long d = (kv.Value - before.GetValueOrDefault(kv.Key)) / 3;
                if (d != 0) parts.Add($"{kv.Key} {d}");
            }
            parts.Sort();
            return parts.Count == 0 ? "none" : string.Join("; ", parts);
        }

        /// <summary>
        /// Wasm (report): a model-like chain with no wait until the end (SpawnDev.ILGPU.ML's Kokoro: ~1,200 intermediate buffers): each step reads
        /// the last output and a weight, writes a NEW buffer, and frees the one from two steps back; homes off / on, with the residency counters.
        /// </summary>
        [TestMethod(Timeout = 300000)]
        public async Task ResidentBuffers_LongChainWithoutWaits_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator wasm) throw new UnsupportedTestException("Wasm linear memory");
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ChainStep);
            var rnd = new Random(2100);
            var weights = new MemoryBuffer1D<float, Stride1D.Dense>[16];
            for (int l = 0; l < weights.Length; l++) { var h = new float[1 << 17]; for (int i = 0; i < h.Length; i++) h[i] = rnd.Next(-3, 4); weights[l] = accelerator.Allocate1D(h); }
            bool resident = WasmAccelerator.KeepBuffersResident;
            var line = new List<string>(); float[]? first = null;
            try
            {
              foreach (int keep in new[] { 3, 300 })
              {
                first = null;
                // keep: the outputs alive at once (a model's buffer pool keeps hundreds)
                foreach (bool on in new[] { false, true, false, true })
                {
                    WasmAccelerator.KeepBuffersResident = on;
                    long ev = WasmResidency.Evictions, wb = WasmResidency.WriteBacks, hits = WasmResidency.Hits, piped = WasmAccelerator.PipelinedDispatchCount;
                    int pagesBefore = wasm.LinearMemoryPages;
                    var live = new Queue<MemoryBuffer1D<float, Stride1D.Dense>>();
                    var x0 = accelerator.Allocate1D<float>(1 << 18); x0.MemSetToZero(); live.Enqueue(x0);
                    var last = x0;
                    bool prof = WasmDispatchProfile.Enabled; WasmDispatchProfile.Reset(); WasmDispatchProfile.Enabled = true;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int step = 0; step < 600; step++)
                    {
                        int n = (1 << 16) << (step % 3); // 256 KB, 512 KB, 1 MB outputs
                        var y = accelerator.Allocate1D<float>(n);
                        k(accelerator.DefaultStream, Math.Min(n, (int)last.Length), last.View, weights[step % weights.Length].View, y.View);
                        live.Enqueue(y); last = y;
                        if (live.Count > keep) live.Dequeue().Dispose();
                    }
                    var got = await last.CopyToHostAsync();
                    double ms = sw.Elapsed.TotalMilliseconds;
                    WasmDispatchProfile.Enabled = prof;
                    Console.WriteLine($"[report] long chain keep {keep}, homes {on}: {ms:F0} ms | {WasmDispatchProfile.Summary()}");
                    if (first == null) first = got;
                    else for (int i = 0; i < got.Length; i++) if (got[i] != first[i]) throw new Exception($"homes {on}: element {i} = {got[i]}, expected {first[i]}");
                    line.Add($"keep {keep}, {(on ? "on" : "off")} {ms:F0} ms (evictions {WasmResidency.Evictions - ev}, write-backs {WasmResidency.WriteBacks - wb}, hits {WasmResidency.Hits - hits}, pipelined {WasmAccelerator.PipelinedDispatchCount - piped}, pages {pagesBefore} -> {wasm.LinearMemoryPages})");
                    while (live.Count > 0) live.Dequeue().Dispose();
                }
              }
                Console.WriteLine($"[report] long chain without waits (600 steps, a new 0.25-1 MB output each, 16 x 512 KB weights): {string.Join("; ", line)}");
            }
            finally { WasmAccelerator.KeepBuffersResident = resident; foreach (var w in weights) w.Dispose(); }
        });
    }
}
