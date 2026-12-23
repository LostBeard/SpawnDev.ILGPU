using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGPU writes the launches of a kernel with 1D views and plain scalars straight from the arguments (WebGPUBackend.DirectLaunch).
    // They must do what the general path does: for every kind of scalar and view, and for launches the direct path hands back.
    public abstract partial class BackendTestBase
    {
        public struct DirectLaunchTriple { public int A, B, C; }

        static void DirectLaunchScalarsKernel(Index1D i, ArrayView<float> o, int a, uint b, float c, long d, ulong e, byte f, bool g, Index1D h)
        {
            float x = a + b * 2f + c + (d >> 32) + (e >> 33) + f;
            o[i] = (g ? x : -x) + h.X * 0.5f + i;
        }

        static void DirectLaunchSmallKernel(Index1D i, ArrayView<float> o, sbyte a, short b, ushort c, BFloat16 d, Float8E4M3 e, Float8E5M2 f, Float4E2M1 g, global::ILGPU.Half h) =>
            o[i] = a + b * 2 + c * 4 + (float)d * 8f + (float)e * 16f + (float)f * 32f + (float)g * 64f + (float)h * 128f + i;

        static void DirectLaunchViewsKernel(Index1D i, ArrayView1D<int, Stride1D.Dense> o, ArrayView1D<int, Stride1D.Dense> every3rd, ArrayView<short> s,
            ArrayView<DirectLaunchTriple> t, ArrayView<int> maybeEmpty)
        {
            var v = t[i];
            o[i] = every3rd[i * 3] + s[i] * 10 + v.A + v.B * 2 + v.C * 3 + (int)s.Length * 1000 + (int)maybeEmpty.Length * 100000;
        }

        static void DirectLaunchStridedKernel(Index1D i, ArrayView1D<int, Stride1D.General> v, ArrayView<int> o) => o[i] = v[i];

        static void DirectLaunchCopyKernel(Index1D i, ArrayView<int> o, ArrayView<int> a, int add) => o[i] = a[i] + add;

        [TestMethod]
        public async Task DirectLaunch_SameResultsAsTheGeneralPath() => await RunTest(async accelerator =>
        {
            const int N = 50, Launches = 5;
            var ints = new int[1024];
            var shorts = new short[1024];
            var triples = new DirectLaunchTriple[512];
            for (int i = 0; i < ints.Length; i++) { ints[i] = i * 11 - 400; shorts[i] = (short)(i * 5 - 700); }
            for (int i = 0; i < triples.Length; i++) triples[i] = new DirectLaunchTriple { A = i, B = 1000 - i * 3, C = i * i % 97 };
            using var intBuf = accelerator.Allocate1D(ints);
            using var shortBuf = accelerator.Allocate1D(shorts);
            using var tripleBuf = accelerator.Allocate1D(triples);
            var scalars = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, int, uint, float, long, ulong, byte, bool, Index1D>(DirectLaunchScalarsKernel);
            var small = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, sbyte, short, ushort, BFloat16, Float8E4M3, Float8E5M2, Float4E2M1, global::ILGPU.Half>(DirectLaunchSmallKernel);
            var views = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView<short>,
                ArrayView<DirectLaunchTriple>, ArrayView<int>>(DirectLaunchViewsKernel);

            async Task Run(string mode)
            {
                var f = new MemoryBuffer1D<float, Stride1D.Dense>[Launches];
                var s = new MemoryBuffer1D<float, Stride1D.Dense>[Launches];
                var o = new MemoryBuffer1D<int, Stride1D.Dense>[Launches];
                for (int n = 0; n < Launches; n++) { f[n] = accelerator.Allocate1D<float>(N); s[n] = accelerator.Allocate1D<float>(N); o[n] = accelerator.Allocate1D<int>(N); }
                try
                {
                    // queued back to back: a value of a neighbouring launch would show
                    for (int n = 0; n < Launches; n++)
                    {
                        scalars(N, f[n].View.BaseView, n - 3, (uint)(n * 7), n + 0.5f, ((long)n - 2) << 32, ((ulong)n + 1) << 33, (byte)(250 + n), n % 2 == 0, n * 4);
                        small(N, s[n].View.BaseView, (sbyte)(n - 3), (short)(n * 100 - 250), (ushort)(65000 + n), (BFloat16)(n * 0.5f - 1f), (Float8E4M3)(n - 2f), (Float8E5M2)(1f - n * 0.5f),
                            (Float4E2M1)(n % 4 * 0.5f), (global::ILGPU.Half)(n * 0.25f));
                        views(N, o[n].View, intBuf.View.SubView(n * 65, N * 3), shortBuf.View.SubView(n * 129 + 1, N + n).BaseView,
                            tripleBuf.View.SubView(n * 64 + n % 2 * 64, N).BaseView, intBuf.View.SubView(0, n % 2 == 0 ? 0 : n).BaseView);
                    }
                    for (int n = 0; n < Launches; n++)
                    {
                        var gotF = await f[n].CopyToHostAsync<float>();
                        var gotS = await s[n].CopyToHostAsync<float>();
                        var gotO = await o[n].CopyToHostAsync<int>();
                        for (int i = 0; i < N; i++)
                        {
                            float x = (n - 3) + n * 7 * 2f + n + 0.5f + (n - 2) + (n + 1) + (byte)(250 + n);
                            float wantF = (n % 2 == 0 ? x : -x) + n * 4 * 0.5f + i;
                            var t = triples[n * 64 + n % 2 * 64 + i];
                            int wantO = ints[n * 65 + i * 3] + shorts[n * 129 + 1 + i] * 10 + t.A + t.B * 2 + t.C * 3 + (N + n) * 1000 + (n % 2 == 0 ? 0 : n) * 100000;
                            float wantS = (n - 3) + (n * 100 - 250) * 2 + (65000 + n) * 4 + (n * 0.5f - 1f) * 8f + (n - 2f) * 16f + (1f - n * 0.5f) * 32f + n % 4 * 0.5f * 64f + n * 0.25f * 128f + i;
                            if (gotS[i] != wantS) throw new Exception($"{mode}: small scalars, launch {n}, element {i}: {gotS[i]}, expected {wantS}");
                            if (gotF[i] != wantF) throw new Exception($"{mode}: scalars, launch {n}, element {i}: {gotF[i]}, expected {wantF}");
                            if (gotO[i] != wantO) throw new Exception($"{mode}: views, launch {n}, element {i}: {gotO[i]}, expected {wantO}");
                        }
                    }
                }
                finally
                {
                    foreach (var b in f) b.Dispose();
                    foreach (var b in s) b.Dispose();
                    foreach (var b in o) b.Dispose();
                }
            }

            if (accelerator is not WebGPUAccelerator webgpu)
            {
                await Run("default");
                return;
            }
            bool direct = WebGPUBackend.DirectLaunch, reuse = WebGPUBackend.ReuseArgumentLayout, verify = WebGPUBackend.VerifyScalarPacking;
            try
            {
                WebGPUBackend.ReuseArgumentLayout = true;
                WebGPUBackend.VerifyScalarPacking = false;
                WebGPUBackend.DirectLaunch = false;
                long before = webgpu.DirectLaunches;   // the accelerator is shared with other tests
                await Run("general");
                if (webgpu.DirectLaunches != before) throw new Exception($"{webgpu.DirectLaunches - before} direct launches with DirectLaunch off");
                WebGPUBackend.DirectLaunch = true;
                await Run("direct");
                if (webgpu.DirectLaunches - before != 3 * Launches) throw new Exception($"{webgpu.DirectLaunches - before} direct launches, expected {3 * Launches}");
                // a view with a stride has more than a start and a length: it takes the general path
                var strided = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.General>, ArrayView<int>>(DirectLaunchStridedKernel);
                using (var third = accelerator.Allocate1D<int>(N))
                {
                    before = webgpu.DirectLaunches;
                    for (int n = 0; n < 3; n++)
                        strided(N, new ArrayView1D<int, Stride1D.General>(intBuf.View.SubView(n, N * (n + 1)).BaseView, N, new Stride1D.General(n + 1)), third.View.BaseView);
                    var got = await third.CopyToHostAsync<int>();
                    for (int i = 0; i < N; i++)
                        if (got[i] != ints[2 + i * 3]) throw new Exception($"strided, element {i}: {got[i]}, expected {ints[2 + i * 3]}");
                    if (webgpu.DirectLaunches != before) throw new Exception($"{webgpu.DirectLaunches - before} direct launches of a kernel with a strided view");
                }
                WebGPUBackend.VerifyScalarPacking = true;
                before = webgpu.DirectLaunchChecks;
                await Run("compared");
                if (webgpu.DirectLaunchChecks - before != 3 * Launches) throw new Exception($"{webgpu.DirectLaunchChecks - before} launches compared, expected {3 * Launches}");
            }
            finally
            {
                WebGPUBackend.DirectLaunch = direct;
                WebGPUBackend.ReuseArgumentLayout = reuse;
                WebGPUBackend.VerifyScalarPacking = verify;
            }
        });

        [TestMethod]
        public async Task DirectLaunch_IrregularLaunchesFailAsBefore() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu) throw new UnsupportedTestException("WebGPU's launch path");
            const int N = 64;
            var data = new int[4 * N];
            for (int i = 0; i < data.Length; i++) data[i] = i;
            using var a = accelerator.Allocate1D(data);
            using var o = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(DirectLaunchCopyKernel);
            bool direct = WebGPUBackend.DirectLaunch, reuse = WebGPUBackend.ReuseArgumentLayout, verify = WebGPUBackend.VerifyScalarPacking;
            try
            {
                WebGPUBackend.DirectLaunch = true;
                WebGPUBackend.ReuseArgumentLayout = true;
                WebGPUBackend.VerifyScalarPacking = false;
                kernel(N, o.View.BaseView, a.View.SubView(0, N).BaseView, 1);      // works the layout out
                long before = webgpu.DirectLaunches;
                kernel(N, o.View.BaseView, a.View.SubView(N, N).BaseView, 2);
                if (webgpu.DirectLaunches - before != 1) throw new Exception($"{webgpu.DirectLaunches - before} direct launches, expected 1");

                static string MessageOf(Action launch)
                {
                    try { launch(); }
                    catch (Exception ex) { return ex.Message; }
                    return "(no exception)";
                }
                string overlap = MessageOf(() => kernel(N, a.View.SubView(0, N).BaseView, a.View.SubView(N / 2, N).BaseView, 3));
                if (!overlap.Contains("aliasing detected")) throw new Exception($"overlapping views: {overlap}");
                var gone = accelerator.Allocate1D(data);
                var goneView = gone.View.SubView(0, N).BaseView;
                gone.Dispose();
                string disposed = MessageOf(() => kernel(N, o.View.BaseView, goneView, 4));
                if (!disposed.Contains("DISPOSED")) throw new Exception($"disposed buffer: {disposed}");
                if (webgpu.DirectLaunches - before != 1) throw new Exception("a refused launch was counted as a direct one");

                // neither refused launch left anything in the batch: the launches around them are intact
                kernel(N, o.View.BaseView, a.View.SubView(2 * N, N).BaseView, 5);
                if (webgpu.DirectLaunches - before != 2) throw new Exception($"{webgpu.DirectLaunches - before} direct launches, expected 2");
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                    if (got[i] != 2 * N + i + 5) throw new Exception($"element {i}: {got[i]}, expected {2 * N + i + 5}");
            }
            finally
            {
                WebGPUBackend.DirectLaunch = direct;
                WebGPUBackend.ReuseArgumentLayout = reuse;
                WebGPUBackend.VerifyScalarPacking = verify;
            }
        });
    }
}
