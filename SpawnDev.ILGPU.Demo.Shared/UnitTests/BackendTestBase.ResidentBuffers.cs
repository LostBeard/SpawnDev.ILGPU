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
            long budget = WasmAccelerator.ResidentBudgetBytes, window = WasmAccelerator.HeldRangeWindowBytes;
            try
            {
                WasmAccelerator.KeepBuffersResident = true; // the default again since 5.4.91; set here so the test holds whatever the default
                for (int round = 0; round < 10; round++)
                {
                    WasmAccelerator.EnablePipelinedDispatch = (round & 1) == 0;
                    // rounds 0-1 a budget of about three buffers, 2-3 of about one and a half, then the default; 6-9 a small window for the held ranges
                    WasmAccelerator.HeldRangeWindowBytes = round < 6 ? window : 1 << 16;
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
                                if (rnd.Next(2) == 0) { device[z].CopyFromCPU(fresh); host[z] = fresh; }
                                else
                                {
                                    // a part of it: the rest, maybe still held in the linear memory, must survive
                                    int from = rnd.Next(sizes[z] / 2), count = 1 + rnd.Next(sizes[z] / 2 - 1); var some = fresh.AsSpan(from, count).ToArray();
                                    device[z].View.SubView(from, count).CopyFromCPU(some); Array.Copy(some, 0, host[z], from, count);
                                }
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
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmAccelerator.ResidentBudgetBytes = budget; WasmAccelerator.HeldRangeWindowBytes = window; WasmAccelerator.KeepBuffersResident = resident; }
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

        /// <summary>
        /// Wasm: homes on, a small dispatch is a pipeline candidate, but with a wait after each launch and a large weight it is not worth a
        /// pipeline and runs serialized. It must keep the homes: when its output is larger than anything before, its homes reach past the
        /// memory, and laid out packed as a candidate it dropped every home (qwen2.5, homes on, 2026-12-20: ~3,200 homed copy-ins a block).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_CandidateNotPipelined_KeepsHomes() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            // 4 MB of weights; outputs of 16 KB (a candidate's 4,096 threads), 512 KB (131,072 threads: too many for a candidate) and 8 MB
            const int weights = 1 << 20, act = 4096, warm = 1 << 17, big = 1 << 21;
            bool resident = WasmAccelerator.KeepBuffersResident, pipelining = WasmAccelerator.EnablePipelinedDispatch;
            try
            {
                WasmAccelerator.KeepBuffersResident = true; WasmAccelerator.EnablePipelinedDispatch = true;
                var rnd = new Random(1220);
                var hw = new float[weights]; for (int i = 0; i < weights; i++) hw[i] = rnd.Next(-8, 8);
                var hx = new float[big]; for (int i = 0; i < big; i++) hx[i] = rnd.Next(-8, 8);
                using var w = accelerator.Allocate1D(hw);
                using var x = accelerator.Allocate1D(hx);
                using var small = accelerator.Allocate1D<float>(act);
                using var medium = accelerator.Allocate1D<float>(warm);
                using var large = accelerator.Allocate1D<float>(big);
                var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentReadMany);
                // serialized dispatches (not candidates) give the weight and the input their homes (read-only, used again and again); the memory
                // is sized for them and the 512 KB output
                for (int r = 0; r < 8; r++) { k(accelerator.DefaultStream, warm, w.View, x.View, medium.View); await accelerator.SynchronizeAsync(); }
                int homes = ((WasmAccelerator)accelerator).HomeCountForTests;
                if (homes < 2) throw new Exception($"{homes} homes after 8 serialized dispatches over the same read-only weight and input (expected 2)");
                long before = WasmAccelerator.HomedCopyInsWhere(why => why.StartsWith("packed layout (homes dropped"));
                for (int r = 0; r < 4; r++)
                {
                    // act threads (a candidate; a wait after each launch and 12 MB of buffers: not worth a pipeline) writing into the 8 MB output:
                    // its homes and that output reach past the memory; then the small output
                    k(accelerator.DefaultStream, act, w.View, x.View, large.View); await accelerator.SynchronizeAsync();
                    k(accelerator.DefaultStream, act, w.View, x.View, small.View); await accelerator.SynchronizeAsync();
                }
                var got = await small.CopyToHostAsync();
                for (int i = 0; i < act; i++) { float want = hx[i] + hw[(i * 7) % weights]; if (got[i] != want) throw new Exception($"element {i}: {got[i]}, expected {want}"); }
                var gotLarge = await large.CopyToHostAsync();
                for (int i = 0; i < act; i++) { float want = hx[i] + hw[(i * 7) % weights]; if (gotLarge[i] != want) throw new Exception($"large element {i}: {gotLarge[i]}, expected {want}"); }
                long dropped = WasmAccelerator.HomedCopyInsWhere(why => why.StartsWith("packed layout (homes dropped")) - before;
                Console.WriteLine($"[report] candidate not pipelined: homed copy-ins after a drop of every home {dropped}; {((WasmAccelerator)accelerator).ResidencyDiagnostic}");
                int homesAfter = ((WasmAccelerator)accelerator).HomeCountForTests;
                // dropped, the homes never come back here: candidates make no new homes
                if (homesAfter < homes) throw new Exception($"homes {homes} -> {homesAfter}: a candidate that ran serialized laid out packed and dropped them");
                if (dropped != 0) throw new Exception($"{dropped} copy-ins of homed buffers after every home was dropped: a candidate that ran serialized laid out packed");
            }
            finally { WasmAccelerator.KeepBuffersResident = resident; WasmAccelerator.EnablePipelinedDispatch = pipelining; }
        });

        static void ResidentOddBytesAtomic(Index1D i, ArrayView<byte> b, ArrayView<int> c, ArrayView<float> x)
        {
            x[i] = b[i % (int)b.Length];
            if (i < 64) Atomic.Add(ref c[0], 1);
        }

        /// <summary>
        /// Wasm, homes on: a read-only byte buffer of odd length gets a home at 0, so the homes end at an odd address; a large written buffer stays
        /// in place past it; a small counter that takes atomics goes into the gap. It must start at a multiple of 8: placed right after the
        /// home, the atomic trapped ("operation does not support unaligned accesses"; SpawnDev.Codecs on 5.4.91, Geordi 2026-12-21).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_OddLengthHome_NextViewAligned() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            const int odd = 15133, n = 1 << 17; // the large buffer: 512 KB, kept in place (KeepInPlaceFromBytes 64 KB); n threads: not a pipeline candidate
            bool resident = WasmAccelerator.KeepBuffersResident;
            try
            {
                WasmAccelerator.KeepBuffersResident = true;
                var hb = new byte[odd]; for (int i = 0; i < odd; i++) hb[i] = (byte)(i * 7);
                using var b = accelerator.Allocate1D(hb);
                using var c = accelerator.Allocate1D<int>(16);
                using var x = accelerator.Allocate1D<float>(n);
                c.MemSetToZero();
                var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<float>>(ResidentOddBytesAtomic);
                const int rounds = 10; // the byte buffer gets its home after 4 read-only dispatches
                for (int r = 0; r < rounds; r++) { k(accelerator.DefaultStream, n, b.View, c.View, x.View); await accelerator.SynchronizeAsync(); }
                int homes = ((WasmAccelerator)accelerator).HomeCountForTests;
                if (homes < 1) throw new Exception("the odd-length byte buffer got no home: the test does not reach the case");
                var got = await c.CopyToHostAsync();
                if (got[0] != 64 * rounds) throw new Exception($"counter {got[0]}, expected {64 * rounds}");
                var gx = await x.CopyToHostAsync();
                for (int i = 0; i < n; i++) if (gx[i] != hb[i % odd]) throw new Exception($"x[{i}] = {gx[i]}, expected {hb[i % odd]}");
            }
            finally { WasmAccelerator.KeepBuffersResident = resident; }
        });

        /// <summary>
        /// Wasm, homes on: outputs of serialized dispatches stay held above the homes; then small launches worth a pipeline come. Laid out around
        /// those held ranges their layout ends past the memory, while a packed one would fit: a packed pipeline start wrote back and dropped every
        /// held range (SpawnDev.ILGPU.ML's Kokoro: 549 MB a sentence, Tuvok run 259). Such a candidate now runs serialized at its homes.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_CandidatePastMemoryEnd_NoPackedPipelineStart() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            const int weights = 1 << 20, big = 1 << 17, act = 4096, outs = 6;
            bool resident = WasmAccelerator.KeepBuffersResident, pipelining = WasmAccelerator.EnablePipelinedDispatch;
            var o = new MemoryBuffer1D<float, Stride1D.Dense>[outs];
            try
            {
                WasmAccelerator.KeepBuffersResident = true; WasmAccelerator.EnablePipelinedDispatch = true;
                var rnd = new Random(1221);
                var hw = new float[weights]; for (int i = 0; i < weights; i++) hw[i] = rnd.Next(-8, 8);
                var hx = new float[big]; for (int i = 0; i < big; i++) hx[i] = rnd.Next(-8, 8);
                using var w = accelerator.Allocate1D(hw);
                using var x = accelerator.Allocate1D(hx);
                using var small = accelerator.Allocate1D<float>(act);
                for (int j = 0; j < outs; j++) o[j] = accelerator.Allocate1D<float>(big);
                var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentReadMany);
                // serialized dispatches (too many threads for a candidate): the weight and the input get homes, the outputs stay held above them
                for (int r = 0; r < 12; r++) k(accelerator.DefaultStream, big, w.View, x.View, o[r % outs].View);
                await accelerator.SynchronizeAsync();
                var before = WasmResidency.WriteBackWhyCounts().GetValueOrDefault("pipeline start laid out packed").Count;
                // small launches, many between waits: worth a pipeline
                for (int round = 0; round < 3; round++)
                {
                    for (int r = 0; r < 40; r++) k(accelerator.DefaultStream, act, w.View, x.View.SubView(0, act), small.View);
                    await accelerator.SynchronizeAsync();
                }
                long packedStarts = WasmResidency.WriteBackWhyCounts().GetValueOrDefault("pipeline start laid out packed").Count - before;
                var got = await small.CopyToHostAsync();
                for (int i = 0; i < act; i++) { float want = hx[i] + hw[(i * 7) % weights]; if (got[i] != want) throw new Exception($"small[{i}] = {got[i]}, expected {want}"); }
                for (int j = 0; j < outs; j++)
                {
                    var go = await o[j].CopyToHostAsync();
                    for (int i = 0; i < big; i += 997) { float want = hx[i] + hw[(i * 7) % weights]; if (go[i] != want) throw new Exception($"o{j}[{i}] = {go[i]}, expected {want}"); }
                }
                Console.WriteLine($"[report] candidate past the memory end: write-backs at packed pipeline starts {packedStarts}; {((WasmAccelerator)accelerator).ResidencyDiagnostic}");
                if (packedStarts != 0) throw new Exception($"{packedStarts} held ranges written back at packed pipeline starts: a candidate past the memory end started a packed pipeline");
            }
            finally
            {
                WasmAccelerator.KeepBuffersResident = resident; WasmAccelerator.EnablePipelinedDispatch = pipelining;
                foreach (var b in o) b?.Dispose();
            }
        });

        /// <summary>
        /// Wasm, homes on: outputs of serialized dispatches stay held in the linear memory, not written back; then small launches run as a pipeline on
        /// other buffers. The pipeline start wrote back every held range (SpawnDev.ILGPU.ML's Kokoro: 587 MB a sentence, Tuvok run 262); now only what
        /// the pipeline reads or covers. While it runs, the host writes a PART of one held output (the rest must survive), a device copy reads another,
        /// and a pipelined launch reads a third. Once with the normal window for held ranges and once with a tiny one, where the pipeline's buffers
        /// and regions lie over held outputs.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ResidentBuffers_PipelineStart_WritesBackOnlyWhatItTouches() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            const int big = 1 << 17, act = 4096, outs = 8, part = 1000;
            bool resident = WasmAccelerator.KeepBuffersResident, pipelining = WasmAccelerator.EnablePipelinedDispatch;
            long window = WasmAccelerator.HeldRangeWindowBytes, budget = WasmAccelerator.ResidentBudgetBytes;
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(ResidentMix);
            var rnd = new Random(1587);
            var lines = new List<string>();
            try
            {
                WasmAccelerator.KeepBuffersResident = true; WasmAccelerator.EnablePipelinedDispatch = true;
                // The first pass may find the memory too small for a pipeline: its first small launch then runs serialized, the others of that burst wait
                // behind it, and it grows the memory so that every later burst fits (before 2026-12-21 it did not, and no burst ever did).
                foreach (var (w, first) in new[] { (window, true), (window, false), (1L << 16, false) })
                {
                    WasmAccelerator.HeldRangeWindowBytes = w;
                    var o = new MemoryBuffer1D<float, Stride1D.Dense>[outs];
                    var hx = new float[outs][]; var hy = new float[big]; var hs = new float[act]; var fresh = new float[part];
                    for (int i = 0; i < big; i++) hy[i] = rnd.Next(-64, 64);
                    for (int i = 0; i < act; i++) hs[i] = rnd.Next(-64, 64);
                    for (int i = 0; i < part; i++) fresh[i] = rnd.Next(1000, 2000);
                    using var y = accelerator.Allocate1D(hy);
                    using var s0 = accelerator.Allocate1D(hs); using var s1 = accelerator.Allocate1D<float>(act); using var s2 = accelerator.Allocate1D<float>(act);
                    using var copied = accelerator.Allocate1D<float>(big);
                    try
                    {
                        // small launches first: the memory is large enough for the pipeline below, and the kernel's cost is known
                        for (int round = 0; round < 3; round++)
                        {
                            for (int i = 0; i < 40; i++) k(accelerator.DefaultStream, act, s0.View, s0.View, s1.View);
                            await accelerator.SynchronizeAsync();
                        }
                        for (int j = 0; j < outs; j++)
                        {
                            hx[j] = new float[big]; for (int i = 0; i < big; i++) hx[j][i] = rnd.Next(-64, 64);
                            o[j] = accelerator.Allocate1D<float>(big);
                            using var x = accelerator.Allocate1D(hx[j]);
                            k(accelerator.DefaultStream, big, x.View, y.View, o[j].View);
                            await accelerator.SynchronizeAsync();
                        }
                        long Bytes() { long n = 0; foreach (var kv in WasmResidency.WriteBackWhyCounts()) n += kv.Value.Bytes; return n; }
                        long before = Bytes(), piped = WasmAccelerator.PipelinedDispatchCount;
                        for (int i = 0; i < 40; i++) k(accelerator.DefaultStream, act, s0.View, s0.View, s1.View);
                        long backAtStart = Bytes() - before, joined = WasmAccelerator.PipelinedDispatchCount - piped;
                        // on the running pipeline: a part of o0 from the host, a copy of o1, a launch reading o2
                        o[0].View.SubView(5000, part).CopyFromCPU(fresh);
                        o[1].View.CopyTo(accelerator.DefaultStream, copied.View);
                        k(accelerator.DefaultStream, act, o[2].View, s1.View, s2.View);
                        await accelerator.SynchronizeAsync();
                        void Check(string what, float[] got, Func<int, float> want)
                        {
                            for (int i = 0; i < got.Length; i++) { float e = want(i); if (got[i] != e) throw new Exception($"window {w}, {what}[{i}] = {got[i]}, expected {e}"); }
                        }
                        float Out(int j, int i) => hx[j][i] * 0.5f + hy[i] * 0.25f + 1f;
                        Check("copy of o1", await copied.CopyToHostAsync(), i => Out(1, i));
                        Check("s2", await s2.CopyToHostAsync(), i => Out(2, i) * 0.5f + (hs[i] * 0.75f + 1f) * 0.25f + 1f);
                        for (int j = 0; j < outs; j++) { int jj = j; Check("o" + j, await o[j].CopyToHostAsync(), i => jj == 0 && i >= 5000 && i < 5000 + part ? fresh[i - 5000] : Out(jj, i)); }
                        // o5 is held at its place; with a budget too small for that place a pipelined launch puts it elsewhere and writes its start; at the
                        // normal budget the next serialized launch lays it out at the old place again, whose bytes are now older than the buffer
                        k(accelerator.DefaultStream, big, y.View, y.View, o[5].View);
                        for (int j = 6; j < outs; j++) k(accelerator.DefaultStream, big, y.View, y.View, o[j].View);
                        await accelerator.SynchronizeAsync();
                        long pipedBefore = WasmAccelerator.PipelinedDispatchCount; bool elsewhere;
                        try { WasmAccelerator.ResidentBudgetBytes = 1; k(accelerator.DefaultStream, act, s0.View, s0.View, o[5].View); elsewhere = WasmAccelerator.PipelinedDispatchCount > pipedBefore; }
                        finally { WasmAccelerator.ResidentBudgetBytes = budget; }
                        await accelerator.SynchronizeAsync();
                        k(accelerator.DefaultStream, big, o[5].View, y.View, copied.View);
                        if (!elsewhere && !first) throw new Exception($"window {w}: the launch into o5 was not pipelined: this step tests nothing");
                        Check("read of o5", await copied.CopyToHostAsync(), i => (i < act ? hs[i] * 0.75f + 1f : hy[i] * 0.75f + 1f) * 0.5f + hy[i] * 0.25f + 1f);
                        lines.Add($"{(first ? "first pass, " : "")}window {w >> 10} KB: {joined} of 40 small launches pipelined, {backAtStart >> 10} KB written back");
                        if (joined < 40 && !first) throw new Exception($"window {w}: only {joined} of 40 small launches were pipelined: this test does not reach a pipeline start");
                        if (w == window && backAtStart != 0) throw new Exception($"window {w}: {backAtStart} bytes written back by a pipeline that touches none of the held outputs");
                    }
                    finally { foreach (var d in o) d?.Dispose(); }
                }
                foreach (var l in lines) Console.WriteLine($"[report] pipeline start with 8 x 512 KB held outputs, {l}");
            }
            finally { WasmAccelerator.KeepBuffersResident = resident; WasmAccelerator.EnablePipelinedDispatch = pipelining; WasmAccelerator.HeldRangeWindowBytes = window; }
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
