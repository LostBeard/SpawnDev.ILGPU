using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // Wasm writes a buffer back from its linear memory only when the dispatch may have written it (WasmParamAccess): every way of writing
        // must count as a write, or the host reads stale bytes.

        static void RoScale(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i] * 2f;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void RoWriteThroughHelper(ArrayView<float> view, int at, float value) => view[at] = value;
        static void RoHelperWrites(Index1D i, ArrayView<float> x, ArrayView<float> y) => RoWriteThroughHelper(y, i, x[i] + 3f);

        static void RoAtomic(Index1D i, ArrayView<float> x, ArrayView<int> counts) => Atomic.Add(ref counts[(int)x[i] & 7], 1);
        static void RoInPlaceSubView(Index1D i, ArrayView<float> x, ArrayView<float> y) { var tail = x.SubView(1); tail[i] = y[i] + 5f; }
        static void RoCastWrite(Index1D i, ArrayView<float> x, ArrayView<float> y) { var bits = y.Cast<int>(); bits[i] = (int)x[i] + 7; }
        public struct RoHolder { public ArrayView<float> View; }
        static void RoStructView(Index1D i, ArrayView<float> x, RoHolder h) => h.View[i] = x[i] - 1f;

        /// <summary>
        /// Every way a kernel can write a buffer (directly, through a NoInlining helper, an atomic, a SubView, a Cast, a view in a struct) reaches
        /// the host, also when the host writes the input between dispatches. A way a backend does not support is skipped.
        /// </summary>
        [TestMethod]
        public async Task ReadOnlyBuffers_EveryWriteReachesTheHost() => await RunTest(async accelerator =>
        {
            const int n = 4096;
            var x0 = new float[n]; for (int i = 0; i < n; i++) x0[i] = i % 23;
            using var dx = accelerator.Allocate1D(x0); using var dy = accelerator.Allocate1D<float>(n); using var dc = accelerator.Allocate1D<int>(8);
            var errors = new List<string>(); var skipped = new List<string>(); int ran = 0;
            async Task Case(string what, Func<float[], float[], Task<(float[] Got, Func<int, float> Want, int Count)>> body)
            {
                var x = await dx.CopyToHostAsync(); var y = await dy.CopyToHostAsync(); // the state this case starts from
                try
                {
                    var (got, want, count) = await body(x, y);
                    ran++;
                    for (int i = 0; i < count; i++) if (got[i] != want(i)) { errors.Add($"{what}: element {i} = {got[i]}, expected {want(i)}"); return; }
                }
                catch (Exception e) when (e is NotSupportedException || e is UnsupportedKernelFeatureException || e.InnerException is NotSupportedException)
                {
                    skipped.Add(what);
                }
            }
            await Case("direct", async (x, y) =>
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoScale)(n, dx.View, dy.View);
                return (await dy.CopyToHostAsync(), i => x[i] * 2f, n);
            });
            await Case("after a host write of the input", async (x, y) =>
            {
                var x2 = new float[n]; for (int i = 0; i < n; i++) x2[i] = (i * 7) % 31;
                dx.CopyFromCPU(x2);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoScale)(n, dx.View, dy.View);
                var got = await dy.CopyToHostAsync(); var input = await dx.CopyToHostAsync();
                for (int i = 0; i < n; i++) if (input[i] != x2[i]) return (input, k => x2[k], n); // the read-only input itself
                return (got, i => x2[i] * 2f, n);
            });
            await Case("through a helper", async (x, y) =>
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoHelperWrites)(n, dx.View, dy.View);
                return (await dy.CopyToHostAsync(), i => x[i] + 3f, n);
            });
            await Case("an atomic", async (x, y) =>
            {
                dc.MemSetToZero();
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>>(RoAtomic)(n, dx.View, dc.View);
                var counts = await dc.CopyToHostAsync(); var want = new int[8]; foreach (var v in x) want[(int)v & 7]++;
                return (Array.ConvertAll(counts, c => (float)c), b => want[b], 8);
            });
            await Case("through a SubView of the 'input'", async (x, y) =>
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoInPlaceSubView)(n - 1, dx.View, dy.View);
                return (await dx.CopyToHostAsync(), i => i == 0 ? x[0] : y[i - 1] + 5f, n);
            });
            await Case("through a Cast", async (x, y) =>
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoCastWrite)(n, dx.View, dy.View);
                return (await dy.CopyToHostAsync(), i => BitConverter.Int32BitsToSingle((int)x[i] + 7), n);
            });
            await Case("through a view in a struct", async (x, y) =>
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, RoHolder>(RoStructView)(n, dx.View, new RoHolder { View = dy.View });
                return (await dy.CopyToHostAsync(), i => x[i] - 1f, n);
            });
            Console.WriteLine($"[report] read-only buffers: {ran} ways checked, skipped (not supported here): {(skipped.Count == 0 ? "none" : string.Join(", ", skipped))}");
            if (errors.Count > 0) throw new Exception(string.Join("; ", errors));
            if (ran < 4) throw new Exception($"only {ran} ways ran");
        });

        /// <summary>Wasm: after a dispatch that only reads a large buffer, waiting for it writes back only the buffer it wrote.</summary>
        [TestMethod]
        public async Task ReadOnlyBuffers_AreNotWrittenBack() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            if (!WasmAccelerator.EnableBufferResidency) throw new UnsupportedTestException("buffer residency is off");
            const int n = 1 << 20;
            using var dx = accelerator.Allocate1D<float>(n); using var dy = accelerator.Allocate1D<float>(n);
            dx.MemSetToZero(); await accelerator.SynchronizeAsync();
            var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(RoScale);
            k(n, dx.View, dy.View); await accelerator.SynchronizeAsync(); // compiled, laid out
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch;
            try
            {
                WasmAccelerator.EnablePipelinedDispatch = false; // the serialized path's residency is the one measured
                long before = WasmResidency.WriteBacks;
                k(n, dx.View, dy.View);
                await accelerator.SynchronizeAsync();
                await dy.CopyToHostAsync();
                await dx.CopyToHostAsync();
                long written = WasmResidency.WriteBacks - before;
                Console.WriteLine($"[report] write-backs after a dispatch that reads one buffer and writes another, then reads of both: {written}");
                if (written != 1) throw new Exception($"{written} write-backs, expected 1 (the written buffer only)");
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; }
        });

        // the parameter shape SpawnDev.ILGPU.ML uses everywhere
        static void RoScale1D(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y) => y[i] = x[i] * 2f + x.Length;
        static void RoWrite1D(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y) { x[i] = x[i] + 1f; y[i] = x[i]; }

        /// <summary>
        /// Wasm: with ArrayView1D parameters (a view and its extent in a structure), a buffer only read is not written back, and one written through
        /// such a parameter reaches the host.
        /// </summary>
        [TestMethod]
        public async Task ReadOnlyBuffers_ArrayView1DParameters() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm linear memory");
            if (!WasmAccelerator.EnableBufferResidency) throw new UnsupportedTestException("buffer residency is off");
            const int n = 1 << 18;
            var x0 = new float[n]; for (int i = 0; i < n; i++) x0[i] = i % 17;
            using var dx = accelerator.Allocate1D(x0); using var dy = accelerator.Allocate1D<float>(n);
            var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(RoScale1D);
            var write = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(RoWrite1D);
            read(n, dx.View, dy.View); await accelerator.SynchronizeAsync();
            bool pipelining = WasmAccelerator.EnablePipelinedDispatch;
            try
            {
                WasmAccelerator.EnablePipelinedDispatch = false;
                long before = WasmResidency.WriteBacks;
                read(n, dx.View, dy.View);
                await accelerator.SynchronizeAsync();
                var y = await dy.CopyToHostAsync(); await dx.CopyToHostAsync();
                long written = WasmResidency.WriteBacks - before;
                for (int i = 0; i < n; i++) if (y[i] != x0[i] * 2f + n) throw new Exception($"read: element {i} = {y[i]}, expected {x0[i] * 2f + n}");
                if (written != 1) throw new Exception($"{written} write-backs after a dispatch that reads one ArrayView1D and writes another, expected 1");
                write(n, dx.View, dy.View);
                var x1 = await dx.CopyToHostAsync(); var y1 = await dy.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (x1[i] != x0[i] + 1f || y1[i] != x0[i] + 1f) throw new Exception($"write through ArrayView1D: element {i}: x {x1[i]}, y {y1[i]}, expected {x0[i] + 1f}");
            }
            finally { WasmAccelerator.EnablePipelinedDispatch = pipelining; }
        });
    }
}
