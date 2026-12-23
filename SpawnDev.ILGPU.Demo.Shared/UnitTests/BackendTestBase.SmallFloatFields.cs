using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.UnitTesting;
using F16 = ILGPU.Half;
using BF16 = ILGPU.BFloat16;
using E4M3 = ILGPU.Float8E4M3;
using E5M2 = ILGPU.Float8E5M2;
using E2M1 = ILGPU.Float4E2M1;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Structs with 4-, 8- and 16-bit floating-point fields, as an argument, as buffer elements and as a value. Before 2026-12-22: WebGPU gave them
    // the shader language's own layout (4 bytes a field) and Wasm copied 4 bytes for all but Half, so the numbers of the host arrived wrong
    // without an error; OpenCL declared them as float; WebGL refused them. The kernels write what they read, changed so that every result is exact.
    public abstract partial class BackendTestBase
    {
        // B @0, H @2, E @4, F @6, G @8, P @9, I @12: 16 bytes
        public struct SmallFloatMix { public byte B; public F16 H; public E4M3 E; public BF16 F; public E5M2 G; public E2M1 P; public int I; }

        // F @0, E @2, P @3, H @4: 6 bytes, so elements share 32-bit words
        public struct SmallFloatOnly { public BF16 F; public E4M3 E; public E2M1 P; public F16 H; }

        // H @0, L @8, G @16: 24 bytes
        public struct SmallFloatAndLong { public F16 H; public long L; public E5M2 G; }

        public struct SmallFloatViews { public int Add; public ArrayView<SmallFloatMix> Mix; public F16 Scale; public ArrayView<SmallFloatOnly> Only; public E4M3 Last; }

        static SmallFloatMix SmallFloatMixOf(int i) => new SmallFloatMix
        {
            B = (byte)(200 + i % 50), H = (F16)(i * 0.5f - 7f), E = (E4M3)(i % 8 * 0.5f), F = (BF16)(i % 100 * 0.25f - 4f),
            G = (E5M2)(i % 4 + 1f), P = (E2M1)(i % 4 * 0.5f), I = i * 1000 - 20000,
        };

        static SmallFloatOnly SmallFloatOnlyOf(int i) => new SmallFloatOnly
        {
            F = (BF16)(i % 100 - 50f), E = (E4M3)(-(i % 8) * 0.25f), P = (E2M1)(i % 3 + 1f), H = (F16)(i * 0.125f),
        };

        static SmallFloatAndLong SmallFloatAndLongOf(int i) => new SmallFloatAndLong { H = (F16)(i * 0.25f), L = ((long)i << 35) - 9, G = (E5M2)(-(i % 4) * 2f) };

        static string Text(SmallFloatMix s) => $"{s.B} {(float)s.H} {(float)s.E} {(float)s.F} {(float)s.G} {(float)s.P} {s.I}";
        static string Text(SmallFloatOnly s) => $"{(float)s.F} {(float)s.E} {(float)s.P} {(float)s.H}";
        static string Text(SmallFloatAndLong s) => $"{(float)s.H} {s.L} {(float)s.G}";

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static SmallFloatMix SmallFloatMixChange(SmallFloatMix s, SmallFloatMix a) => new SmallFloatMix
        {
            B = (byte)(s.B - a.B), H = (F16)((float)s.H + (float)a.H), E = (E4M3)((float)s.E + (float)a.E), F = (BF16)((float)s.F * (float)a.F),
            G = s.G, P = a.P, I = s.I + a.I,
        };

        [MethodImpl(MethodImplOptions.NoInlining)]
        static SmallFloatMix SmallFloatMixHelper(SmallFloatMix s, SmallFloatMix a) => SmallFloatMixChange(s, a);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static SmallFloatOnly SmallFloatOnlyChange(SmallFloatOnly s) => new SmallFloatOnly { F = (BF16)((float)s.F * 2f), E = s.E, P = (E2M1)((float)s.P * 2f), H = (F16)((float)s.F + (float)s.H) };

        static void SmallFloatMixKernel(Index1D i, ArrayView<SmallFloatMix> d, SmallFloatMix a, ArrayView<SmallFloatMix> o) => o[i] = SmallFloatMixChange(d[i], a);
        static void SmallFloatMixHelperKernel(Index1D i, ArrayView<SmallFloatMix> d, SmallFloatMix a, ArrayView<SmallFloatMix> o) => o[i] = SmallFloatMixHelper(d[i], a);
        static void SmallFloatOnlyKernel(Index1D i, ArrayView<SmallFloatOnly> d, ArrayView<SmallFloatOnly> o) => o[i] = SmallFloatOnlyChange(d[i]);
        static void SmallFloatAndLongKernel(Index1D i, ArrayView<SmallFloatAndLong> d, ArrayView<SmallFloatAndLong> o)
        {
            var s = d[i];
            o[i] = new SmallFloatAndLong { H = (F16)((float)s.H + (float)s.G), L = s.L + 1, G = s.G };
        }

        static void SmallFloatCopyKernel(Index1D i, ArrayView<SmallFloatMix> d, ArrayView<SmallFloatMix> o) => o[i] = d[i];

        static void SmallFloatEveryCodeKernel(Index1D i, ArrayView<SmallFloatOnly> d, ArrayView<float> e, ArrayView<float> p, ArrayView<float> f, ArrayView<float> h)
        {
            var s = d[i];
            e[i] = (float)s.E;
            p[i] = (float)s.P;
            f[i] = (float)s.F;
            h[i] = (float)s.H;
        }

        /// <summary>Every code of the 4- and 8-bit formats, and codes over the whole range of the 16-bit ones, as fields at every byte offset in a word.</summary>
        [TestMethod]
        public async Task SmallFloatFields_EveryCode() => await RunTest(async accelerator =>
        {
            const int N = 4096;
            var bytes = new byte[N * 6];
            for (int i = 0; i < N; i++)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan(i * 6), (ushort)(i * 16 + i / 256));
                bytes[i * 6 + 2] = (byte)(i * 7);
                bytes[i * 6 + 3] = (byte)((i + i / 16) % 16);
                BitConverter.TryWriteBytes(bytes.AsSpan(i * 6 + 4), (ushort)(i * 16 + i / 256));
            }
            var values = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, SmallFloatOnly>(bytes).ToArray();
            using var d = accelerator.Allocate1D(values);
            using var e = accelerator.Allocate1D<float>(N);
            using var p = accelerator.Allocate1D<float>(N);
            using var f = accelerator.Allocate1D<float>(N);
            using var h = accelerator.Allocate1D<float>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatOnly>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>>(SmallFloatEveryCodeKernel)(
                N, d.View.BaseView, e.View.BaseView, p.View.BaseView, f.View.BaseView, h.View.BaseView);
            var wrong = new System.Collections.Generic.List<string>();
            void Check(string field, float[] got, Func<SmallFloatOnly, float> want)
            {
                int count = 0;
                for (int i = 0; i < N; i++)
                {
                    float w = want(values[i]);
                    // a device may flush a subnormal single (the smallest bfloat16 codes)
                    if (got[i] == w || float.IsNaN(w) && float.IsNaN(got[i]) || float.IsSubnormal(w) && got[i] == 0f) continue;
                    if (count++ < 6) wrong.Add($"{field}[{i}] (byte {i * 6 % 4 + (field == "FP4" ? 3 : field == "E4M3" ? 2 : field == "Half" ? 4 : 0)}) = {got[i]:R}, expected {w:R}");
                }
                if (count > 0) wrong.Add($"{count} wrong {field}");
            }
            Check("E4M3", await e.CopyToHostAsync<float>(), s => (float)s.E);
            Check("FP4", await p.CopyToHostAsync<float>(), s => (float)s.P);
            Check("bf16", await f.CopyToHostAsync<float>(), s => (float)s.F);
            Check("Half", await h.CopyToHostAsync<float>(), s => (float)s.H);
            if (wrong.Count > 0) throw new Exception($"on {BackendName}: {string.Join("; ", wrong)}");
        });

        static void SmallFloatFieldReadKernel(Index1D i, ArrayView<SmallFloatMix> d, ArrayView<SmallFloatOnly> e, ArrayView<float> o) =>
            o[i] = (float)d[i].H + (float)d[i].E * 100 + (float)d[i].F * 4 + (float)d[i].G * 1000 + (float)d[i].P * 10000 + (float)e[i].E * 4 + (float)e[i].H * 8 + (float)e[i].P * 50000;

        static void SmallFloatFieldStoreKernel(Index1D i, ArrayView<SmallFloatMix> d, ArrayView<SmallFloatOnly> e, ArrayView<float> v)
        {
            d[i].H = (F16)v[i]; d[i].E = (E4M3)(v[i] * 0.5f); d[i].F = (BF16)(v[i] + 1f); d[i].G = (E5M2)(v[i] * 2f); d[i].P = (E2M1)v[i];
            e[i].F = (BF16)(v[i] - 1f); e[i].E = (E4M3)v[i]; e[i].P = (E2M1)(v[i] * 0.5f); e[i].H = (F16)(v[i] * 3f);
        }

        static void SmallFloatInAStructKernel(Index1D i, SmallFloatViews v, ArrayView<float> o) =>
            o[i] = (float)v.Mix[i].H * (float)v.Scale + (float)v.Only[i].F * 100 + (float)v.Last * 1000 + v.Add + (float)v.Mix[i].F;

        // shared memory, a local array and a barrier
        static void SmallFloatGroupKernel(ArrayView<SmallFloatMix> d, ArrayView<SmallFloatMix> o)
        {
            var shared = SharedMemory.Allocate<SmallFloatMix>(8);
            int at = Grid.GlobalIndex.X;
            shared[Group.IdxX] = d[at];
            Group.Barrier();
            var mine = new SmallFloatMix[2];
            mine[0] = shared[Group.DimX - 1 - Group.IdxX];
            mine[1] = d[at];
            var r = mine[0];
            r.H = mine[1].H;
            r.P = mine[1].P;
            o[at] = r;
        }

        async Task SmallFloatCheck<T>(string what, MemoryBuffer1D<T, Stride1D.Dense> got, Func<int, string> want, Func<T, string> text) where T : unmanaged
        {
            var g = await got.CopyToHostAsync<T>();
            for (int i = 0; i < g.Length; i++)
                if (text(g[i]) != want(i)) throw new Exception($"{what} on {BackendName}: element {i} = {text(g[i])}, expected {want(i)}");
        }

        [TestMethod]
        public async Task SmallFloatFields_ElementsAndArguments() => await RunTest(async accelerator =>
        {
            const int N = 150;
            var mix = Enumerable.Range(0, N).Select(SmallFloatMixOf).ToArray();
            var a = new SmallFloatMix { B = 7, H = (F16)2.75f, E = (E4M3)1.5f, F = (BF16)(-2f), G = (E5M2)6f, P = (E2M1)3f, I = 5 };
            using var d = accelerator.Allocate1D(mix);
            using var o = accelerator.Allocate1D<SmallFloatMix>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatMix>, ArrayView<SmallFloatMix>>(SmallFloatCopyKernel)(N, d.View.BaseView, o.View.BaseView);
            await SmallFloatCheck("copied", o, i => Text(mix[i]), Text);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatMix>, SmallFloatMix, ArrayView<SmallFloatMix>>(SmallFloatMixKernel)(N, d.View.BaseView, a, o.View.BaseView);
            await SmallFloatCheck("changed", o, i => Text(SmallFloatMixChange(mix[i], a)), Text);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatMix>, SmallFloatMix, ArrayView<SmallFloatMix>>(SmallFloatMixHelperKernel)(N, d.View.BaseView, a, o.View.BaseView);
            await SmallFloatCheck("changed in a helper", o, i => Text(SmallFloatMixChange(mix[i], a)), Text);
        });

        [TestMethod]
        public async Task SmallFloatFields_ElementsOfSixBytes() => await RunTest(async accelerator =>
        {
            const int N = 150;
            var only = Enumerable.Range(0, N).Select(SmallFloatOnlyOf).ToArray();
            using var d = accelerator.Allocate1D(only);
            using var o = accelerator.Allocate1D<SmallFloatOnly>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatOnly>, ArrayView<SmallFloatOnly>>(SmallFloatOnlyKernel)(N, d.View.BaseView, o.View.BaseView);
            await SmallFloatCheck("6-byte elements", o, i => Text(SmallFloatOnlyChange(only[i])), Text);
        });

        [TestMethod]
        public async Task SmallFloatFields_NextToALong() => await RunTest(async accelerator =>
        {
            const int N = 150;
            var data = Enumerable.Range(0, N).Select(SmallFloatAndLongOf).ToArray();
            using var d = accelerator.Allocate1D(data);
            using var o = accelerator.Allocate1D<SmallFloatAndLong>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatAndLong>, ArrayView<SmallFloatAndLong>>(SmallFloatAndLongKernel)(N, d.View.BaseView, o.View.BaseView);
            await SmallFloatCheck("next to a long", o, i => $"{(float)data[i].H + (float)data[i].G} {data[i].L + 1} {(float)data[i].G}", Text);
        });

        [TestMethod]
        public async Task SmallFloatFields_ReadFieldByField() => await RunTest(async accelerator =>
        {
            const int N = 150;
            var mix = Enumerable.Range(0, N).Select(SmallFloatMixOf).ToArray();
            var only = Enumerable.Range(0, N).Select(SmallFloatOnlyOf).ToArray();
            using var d = accelerator.Allocate1D(mix);
            using var e = accelerator.Allocate1D(only);
            using var o = accelerator.Allocate1D<float>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatMix>, ArrayView<SmallFloatOnly>, ArrayView<float>>(SmallFloatFieldReadKernel)(N, d.View.BaseView, e.View.BaseView, o.View.BaseView);
            await SmallFloatCheck("field by field", o, i => ((float)mix[i].H + (float)mix[i].E * 100 + (float)mix[i].F * 4 + (float)mix[i].G * 1000 + (float)mix[i].P * 10000
                + (float)only[i].E * 4 + (float)only[i].H * 8 + (float)only[i].P * 50000).ToString(), v => v.ToString());
            var s = new SmallFloatViews { Add = 3, Mix = d.View.BaseView, Scale = (F16)(-1.5f), Only = e.View.BaseView, Last = (E4M3)2.5f };
            accelerator.LoadAutoGroupedStreamKernel<Index1D, SmallFloatViews, ArrayView<float>>(SmallFloatInAStructKernel)(N, s, o.View.BaseView);
            await SmallFloatCheck("views in a struct", o, i => ((float)mix[i].H * -1.5f + (float)only[i].F * 100 + 2500f + 3 + (float)mix[i].F).ToString(), v => v.ToString());
        });

        [TestMethod]
        public async Task SmallFloatFields_StoreFieldByField() => await RunTest(async accelerator =>
        {
            if (accelerator is WebGLAccelerator) throw new UnsupportedTestException("WebGL writes whole elements of a struct buffer");
            const int N = 150;
            var mix = Enumerable.Range(0, N).Select(SmallFloatMixOf).ToArray();
            var values = Enumerable.Range(0, N).Select(i => i % 2 + 1f).ToArray();
            using var d = accelerator.Allocate1D(mix);
            using var e = accelerator.Allocate1D(new SmallFloatOnly[N]);
            using var v = accelerator.Allocate1D(values);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SmallFloatMix>, ArrayView<SmallFloatOnly>, ArrayView<float>>(SmallFloatFieldStoreKernel)(N, d.View.BaseView, e.View.BaseView, v.View.BaseView);
            await SmallFloatCheck("stored fields", d, i => $"{mix[i].B} {values[i]} {values[i] * 0.5f} {values[i] + 1f} {values[i] * 2f} {values[i]} {mix[i].I}", Text);
            await SmallFloatCheck("stored fields of 6-byte elements", e, i => $"{values[i] - 1f} {values[i]} {values[i] * 0.5f} {values[i] * 3f}", Text);
        });

        [TestMethod]
        public async Task SmallFloatFields_SharedAndLocalMemory() => await RunTest(async accelerator =>
        {
            if (accelerator is WebGLAccelerator) throw new UnsupportedTestException("WebGL has no shared memory");
            const int Groups = 20, Size = 8;
            int size = Math.Min(Size, accelerator.MaxNumThreadsPerGroup), n = Groups * size;
            var mix = Enumerable.Range(0, n).Select(SmallFloatMixOf).ToArray();
            using var d = accelerator.Allocate1D(mix);
            using var o = accelerator.Allocate1D<SmallFloatMix>(n);
            accelerator.LoadStreamKernel<ArrayView<SmallFloatMix>, ArrayView<SmallFloatMix>>(SmallFloatGroupKernel)(new KernelConfig(Groups, size), d.View.BaseView, o.View.BaseView);
            await SmallFloatCheck("shared memory", o, i =>
            {
                var r = mix[i / size * size + size - 1 - i % size];
                r.H = mix[i].H;
                r.P = mix[i].P;
                return Text(r);
            }, Text);
        });
    }
}
