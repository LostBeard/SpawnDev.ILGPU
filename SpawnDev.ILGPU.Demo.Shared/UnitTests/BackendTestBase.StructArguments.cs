using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using F16 = ILGPU.Half;
using BF16 = ILGPU.BFloat16;
using E5M2 = ILGPU.Float8E5M2;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A struct WITHOUT views as a kernel argument. WebGPU read the host's bytes with the shader language's own layout until 2026-12-22 (4 bytes for a
    // byte or a short, no IEEE doubles), WebGL sent 64-bit fields as one int or float and took a Half for an empty struct: wrong numbers, no error.
    public abstract partial class BackendTestBase
    {
        public struct StructArgInner { public short S; public byte B; public ushort U; }

        // B @0, S @2, L @8, V @16, Inner @20 (S, B, U: 6 bytes), D @32, H @40, F @44
        public struct StructArgMixed { public byte B; public short S; public long L; public sbyte V; public StructArgInner Inner; public double D; public F16 H; public float F; }

        public struct StructArgSmall { public sbyte A; public ushort B; public byte C; }

        public struct StructArgOneHalf { public F16 Value; }
        public struct StructArgOneByte { public byte Value; }
        public struct StructArgOneLong { public long Value; }

        static StructArgMixed StructArgMixedValue => new StructArgMixed
        {
            B = 250, S = -1234, L = 0x1234567890L, V = -5, Inner = new StructArgInner { S = 321, B = 9, U = 65000 }, D = 0.1 + 1e-9, H = (F16)(-2.5f), F = 1.25f,
        };

        static void StructArgMixedKernel(Index1D i, StructArgMixed a, ArrayView<int> o, ArrayView<long> l, ArrayView<double> d)
        {
            o[i] = i == 0 ? a.B : i == 1 ? a.S : i == 2 ? a.V : i == 3 ? a.Inner.S : i == 4 ? a.Inner.B : i == 5 ? a.Inner.U : i == 6 ? (int)((float)a.H * 8f) : (int)(a.F * 8f);
            l[i] = a.L + i;
            d[i] = a.D * (int)i;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int StructArgHelper(StructArgSmall s, int i) => s.A * 1000000 + s.B * 10 + s.C + i;

        static void StructArgWholeKernel(Index1D i, StructArgSmall a, ArrayView<StructArgSmall> s, ArrayView<int> o)
        {
            o[i] = StructArgHelper(a, i);
            var changed = a;
            changed.C = (byte)(int)i;
            s[i] = i % 2 == 0 ? a : changed;
        }

        static void StructArgOneKernel(Index1D i, StructArgOneHalf h, StructArgOneByte b, StructArgOneLong l, Index2D p, ArrayView<float> o) =>
            o[i] = (float)h.Value * (int)i + b.Value + (float)(l.Value >> 32) + p.X * 1000 + p.Y * 100000;

        [TestMethod]
        public async Task StructArgument_MixedSizes() => await RunTest(async accelerator =>
        {
            const int N = 8;
            var a = StructArgMixedValue;
            using var o = accelerator.Allocate1D<int>(N);
            using var l = accelerator.Allocate1D<long>(N);
            using var d = accelerator.Allocate1D<double>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, StructArgMixed, ArrayView<int>, ArrayView<long>, ArrayView<double>>(StructArgMixedKernel)(N, a, o.View.BaseView, l.View.BaseView, d.View.BaseView);
            var got = await o.CopyToHostAsync<int>();
            var want = new int[] { a.B, a.S, a.V, a.Inner.S, a.Inner.B, a.Inner.U, (int)((float)a.H * 8f), (int)(a.F * 8f) };
            if (!got.SequenceEqual(want)) throw new Exception($"on {BackendName}: {string.Join(" ", got)}, expected {string.Join(" ", want)}");
            var longs = await l.CopyToHostAsync<long>();
            var doubles = await d.CopyToHostAsync<double>();
            for (int i = 0; i < N; i++)
            {
                if (longs[i] != a.L + i) throw new Exception($"on {BackendName}: long {i} = {longs[i]}, expected {a.L + i}");
                if (Math.Abs(doubles[i] - a.D * i) > 1e-12) throw new Exception($"on {BackendName}: double {i} = {doubles[i]:R}, expected {a.D * i:R}");
            }
        });

        /// <summary>The argument as a whole: passed to a helper that stays a call, stored, and copied with one field changed.</summary>
        [TestMethod]
        public async Task StructArgument_AsAWhole() => await RunTest(async accelerator =>
        {
            const int N = 20;
            var a = new StructArgSmall { A = -3, B = 60001, C = 77 };
            using var s = accelerator.Allocate1D<StructArgSmall>(N);
            using var o = accelerator.Allocate1D<int>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, StructArgSmall, ArrayView<StructArgSmall>, ArrayView<int>>(StructArgWholeKernel)(N, a, s.View.BaseView, o.View.BaseView);
            var sums = await o.CopyToHostAsync<int>();
            var stored = await s.CopyToHostAsync<StructArgSmall>();
            for (int i = 0; i < N; i++)
            {
                int want = StructArgHelper(a, i), c = i % 2 == 0 ? a.C : i;
                if (sums[i] != want) throw new Exception($"on {BackendName}: helper {i} = {sums[i]}, expected {want}");
                if (stored[i].A != a.A || stored[i].B != a.B || stored[i].C != c)
                    throw new Exception($"on {BackendName}: stored {i} = {stored[i].A} {stored[i].B} {stored[i].C}, expected {a.A} {a.B} {c}");
            }
        });

        /// <summary>Structs with one field (a plain number in the IR) and an Index2D.</summary>
        [TestMethod]
        public async Task StructArgument_OneField() => await RunTest(async accelerator =>
        {
            const int N = 8;
            using var o = accelerator.Allocate1D<float>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, StructArgOneHalf, StructArgOneByte, StructArgOneLong, Index2D, ArrayView<float>>(StructArgOneKernel)(N,
                new StructArgOneHalf { Value = (F16)1.5f }, new StructArgOneByte { Value = 200 }, new StructArgOneLong { Value = 7L << 32 }, new Index2D(3, 4), o.View.BaseView);
            var got = await o.CopyToHostAsync<float>();
            for (int i = 0; i < N; i++)
                if (got[i] != 1.5f * i + 403207f) throw new Exception($"on {BackendName}: element {i} = {got[i]}, expected {1.5f * i + 403207f}");
        });

        // 12 bytes, so the struct behind it does not start at a multiple of 8 by itself
        public struct StructArgTwelve { public int A; public short B; public float C; }

        static void StructArgSeveralKernel(Index1D i, F16 h, StructArgTwelve t, E5M2 e, StructArgMixed m, ArrayView<double> o) =>
            o[i] = (float)h + t.A * 10.0 + t.B * 100.0 + t.C * 1000.0 + (float)e * 10000.0 + m.D + m.L + (double)(float)m.H + (int)i;

        static void StructArgSeveralGroupedKernel(F16 h, StructArgTwelve t, E5M2 e, StructArgMixed m, ArrayView<double> o)
        {
            int i = Grid.GlobalIndex.X;
            double first = (float)h + t.A * 10.0 + t.B * 100.0 + t.C * 1000.0;
            Group.Barrier();
            o[i] = first + (float)e * 10000.0 + m.D + m.L + (double)(float)m.H + i;
        }

        static double StructArgSeveralWant(F16 h, StructArgTwelve t, E5M2 e, StructArgMixed m, int i) =>
            (float)h + t.A * 10.0 + t.B * 100.0 + t.C * 1000.0 + (float)e * 10000.0 + m.D + m.L + (float)m.H + i;

        /// <summary>Structs behind small floats and behind each other, without and with a barrier in the kernel.</summary>
        [TestMethod]
        public async Task StructArgument_Several() => await RunTest(accelerator => StructArgSeveral(accelerator, false));

        [TestMethod]
        public async Task StructArgument_SeveralWithABarrier() => await RunTest(async accelerator =>
        {
            if (accelerator is SpawnDev.ILGPU.WebGL.WebGLAccelerator) throw new UnsupportedTestException("WebGL has no barriers.");
            await StructArgSeveral(accelerator, true);
        });

        async Task StructArgSeveral(Accelerator accelerator, bool grouped)
        {
            const int N = 16;
            var h = (F16)1.5f; var e = (E5M2)(-3f); var m = StructArgMixedValue;
            var t = new StructArgTwelve { A = 7, B = -2, C = 0.25f };
            using var o = accelerator.Allocate1D<double>(N);
            if (grouped)
                accelerator.LoadStreamKernel<F16, StructArgTwelve, E5M2, StructArgMixed, ArrayView<double>>(StructArgSeveralGroupedKernel)(new KernelConfig(4, 4), h, t, e, m, o.View.BaseView);
            else
                accelerator.LoadAutoGroupedStreamKernel<Index1D, F16, StructArgTwelve, E5M2, StructArgMixed, ArrayView<double>>(StructArgSeveralKernel)(N, h, t, e, m, o.View.BaseView);
            var got = await o.CopyToHostAsync<double>();
            for (int i = 0; i < N; i++)
            {
                double want = StructArgSeveralWant(h, t, e, m, i);
                if (Math.Abs(got[i] - want) > 1e-3) throw new Exception($"on {BackendName}: element {i} = {got[i]:R}, expected {want:R}");
            }
        }

        /// <summary>The captures of a lambda, a struct in the IR, with fields of several sizes.</summary>
        [TestMethod]
        public async Task StructArgument_LambdaCaptures() => await RunTest(async accelerator =>
        {
            const int N = 8;
            byte b = 200; int k = -7; long l = 5L << 33; short s = -300; double d = 0.375; F16 h = (F16)2.5f; BF16 f = (BF16)(-4f); E5M2 e = (E5M2)1.75f;
            using var o = accelerator.Allocate1D<float>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>((i, v) =>
                v[i] = b + k * (int)i + (float)(l >> 33) * 1000 + s + (float)d + (float)h * 10000 + (float)f * 100000 + (float)e * 8)(N, o.View.BaseView);
            var got = await o.CopyToHostAsync<float>();
            for (int i = 0; i < N; i++)
            {
                float want = b + k * i + 5000f + s + 0.375f + 25000f - 400000f + 14f;
                if (got[i] != want) throw new Exception($"on {BackendName}: element {i} = {got[i]}, expected {want}");
            }
        });
    }
}
