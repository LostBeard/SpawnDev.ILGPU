using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Tuvok (ML, Qwen4 MoE, 2026-12-22): a view of 16-byte structs that did not start on a multiple of 256 bytes read the wrong elements
    // on WebGPU. A binding starts at a multiple of 256, so the rest of the start travels as an offset the shader adds to its index, and the
    // host sent it in 32-bit words also when the shader indexes whole elements (vec4, struct): a view at byte 192 read element 48 + i
    // instead of 12 + i. No test had a struct view with such a start. Every float below holds its own position in the buffer, so a wrong
    // element, a wrong field and a write outside the view all show.
    public abstract partial class BackendTestBase
    {
        [StructLayout(LayoutKind.Sequential)] public struct SubViewF2 { public float A, B; }
        [StructLayout(LayoutKind.Sequential)] public struct SubViewF3 { public float A, B, C; }
        [StructLayout(LayoutKind.Sequential)] public struct SubViewF5 { public float A, B, C, D, E; }
        public struct SubViewHolder { public ArrayView<AsAlignedF4> Four; public ArrayView<SubViewF3> Three; public int Scale; }

        const int StructSubViewFloats = 2048;

        static float[] StructSubViewData() => Enumerable.Range(0, StructSubViewFloats).Select(k => (float)k).ToArray();

        static void StructSubViewRead2(Index1D i, ArrayView<SubViewF2> w, ArrayView<float> o) { var v = w[i]; o[i] = v.A + v.B * 2; }
        static void StructSubViewRead3(Index1D i, ArrayView<SubViewF3> w, ArrayView<float> o) { var v = w[i]; o[i] = v.A + v.B * 2 + v.C * 4; }
        static void StructSubViewRead4(Index1D i, ArrayView<AsAlignedF4> w, ArrayView<float> o) { var v = w[i]; o[i] = v.A + v.B * 2 + v.C * 4 + v.D * 8; }
        static void StructSubViewRead4Aligned(Index1D i, ArrayView<AsAlignedF4> w, ArrayView<float> o) { var v = w.AsAligned16()[i]; o[i] = v.A + v.B * 2 + v.C * 4 + v.D * 8; }
        static void StructSubViewRead5(Index1D i, ArrayView<SubViewF5> w, ArrayView<float> o) => o[i] = w[i].A + w[i].B * 2 + w[i].C * 4 + w[i].D * 8 + w[i].E * 16;
        static void StructSubViewReadIndex2(Index1D i, ArrayView<Index2D> w, ArrayView<int> o) => o[i] = w[i].X + w[i].Y * 2;
        static void StructSubViewReadIndex3(Index1D i, ArrayView<Index3D> w, ArrayView<int> o) => o[i] = w[i].X + w[i].Y * 2 + w[i].Z * 4;

        static void StructSubViewAdd2(Index1D i, ArrayView<SubViewF2> w) { var v = w[i]; v.A += 10000; v.B += 20000; w[i] = v; }
        static void StructSubViewAdd3(Index1D i, ArrayView<SubViewF3> w) { var v = w[i]; v.A += 10000; v.B += 20000; v.C += 30000; w[i] = v; }
        static void StructSubViewAdd4(Index1D i, ArrayView<AsAlignedF4> w) { var v = w[i]; v.A += 10000; v.B += 20000; v.C += 30000; v.D += 40000; w[i] = v; }
        static void StructSubViewAdd4Aligned(Index1D i, ArrayView<AsAlignedF4> w)
        {
            var a = w.AsAligned16();
            var v = a[i]; v.A += 10000; v.B += 20000; v.C += 30000; v.D += 40000; a[i] = v;
        }

        static float StructSubViewWeighted(int first, int fields)
        {
            float sum = 0;
            for (int f = 0; f < fields; f++) sum += (first + f) * (float)(1 << f);
            return sum;
        }

        async Task StructSubViewReadCheck<T>(Accelerator accelerator, string what, Action<Index1D, ArrayView<T>, ArrayView<float>> kernel, int fields, int[] starts)
            where T : unmanaged
        {
            const int n = 40;
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(n);
            var run = accelerator.LoadAutoGroupedStreamKernel(kernel);
            foreach (int at in starts)
            {
                run(n, src.View.BaseView.SubView(at, n * fields).Cast<T>(), o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    float want = StructSubViewWeighted(at + i * fields, fields);
                    if (got[i] != want) throw new Exception($"{what}, view at float {at} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        }

        async Task StructSubViewWriteCheck<T>(Accelerator accelerator, string what, Action<Index1D, ArrayView<T>> kernel, int fields, int[] starts)
            where T : unmanaged
        {
            const int n = 40;
            var run = accelerator.LoadAutoGroupedStreamKernel(kernel);
            foreach (int at in starts)
            {
                using var buffer = accelerator.Allocate1D(StructSubViewData());
                run(n, buffer.View.BaseView.SubView(at, n * fields).Cast<T>());
                var got = await buffer.CopyToHostAsync<float>();
                for (int k = 0; k < StructSubViewFloats; k++)
                {
                    float want = k >= at && k < at + n * fields ? k + 10000 * ((k - at) % fields + 1) : k;
                    if (got[k] != want) throw new Exception($"{what} write, view at float {at} on {BackendName}: float {k} = {got[k]}, expected {want}");
                }
            }
        }

        // 64 floats = 256 bytes: starts below, on and above that boundary; 3 and 5 word elements also where 256 is not a whole element
        static readonly int[] StructSubViewStarts4 = { 0, 4, 48, 64, 68, 256, 1020 };
        static readonly int[] StructSubViewStarts3 = { 0, 3, 48, 63, 66, 129, 192, 1023 };

        [TestMethod]
        public async Task StructSubView_Read_StartsAtTheView() => await RunTest(async accelerator =>
        {
            await StructSubViewReadCheck<AsAlignedF4>(accelerator, "4 floats", StructSubViewRead4, 4, StructSubViewStarts4);
            await StructSubViewReadCheck<AsAlignedF4>(accelerator, "4 floats, AsAligned16", StructSubViewRead4Aligned, 4, StructSubViewStarts4);
            await StructSubViewReadCheck<SubViewF2>(accelerator, "2 floats", StructSubViewRead2, 2, new[] { 0, 2, 62, 64, 66, 1022 });
            await StructSubViewReadCheck<SubViewF3>(accelerator, "3 floats", StructSubViewRead3, 3, StructSubViewStarts3);
            await StructSubViewReadCheck<SubViewF5>(accelerator, "5 floats", StructSubViewRead5, 5, new[] { 0, 5, 60, 65, 130, 320, 1025 });
        });

        [TestMethod]
        public async Task StructSubView_Write_StaysInTheView() => await RunTest(async accelerator =>
        {
            await StructSubViewWriteCheck<AsAlignedF4>(accelerator, "4 floats", StructSubViewAdd4, 4, StructSubViewStarts4);
            await StructSubViewWriteCheck<AsAlignedF4>(accelerator, "4 floats, AsAligned16", StructSubViewAdd4Aligned, 4, StructSubViewStarts4);
            await StructSubViewWriteCheck<SubViewF2>(accelerator, "2 floats", StructSubViewAdd2, 2, new[] { 0, 2, 62, 64, 66, 1022 });
            await StructSubViewWriteCheck<SubViewF3>(accelerator, "3 floats", StructSubViewAdd3, 3, StructSubViewStarts3);
        });

        // ILGPU's own index structs as elements
        [TestMethod]
        public async Task StructSubView_IndexElements_StartAtTheView() => await RunTest(async accelerator =>
        {
            const int n = 40, len = 400;
            using var two = accelerator.Allocate1D(Enumerable.Range(0, len).Select(k => new Index2D(k, k + 1000)).ToArray());
            using var three = accelerator.Allocate1D(Enumerable.Range(0, len).Select(k => new Index3D(k, k + 1000, k + 2000)).ToArray());
            using var o = accelerator.Allocate1D<int>(n);
            var read2 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Index2D>, ArrayView<int>>(StructSubViewReadIndex2);
            var read3 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Index3D>, ArrayView<int>>(StructSubViewReadIndex3);
            foreach (int at in new[] { 0, 1, 21, 32, 43, 64, 333 })
            {
                read2(n, two.View.SubView(at, n), o.View);
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                    if (got[i] != at + i + (at + i + 1000) * 2) throw new Exception($"Index2D view at {at} on {BackendName}: o[{i}] = {got[i]}, expected {at + i + (at + i + 1000) * 2}");
                read3(n, three.View.SubView(at, n), o.View);
                got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                {
                    int want = at + i + (at + i + 1000) * 2 + (at + i + 2000) * 4;
                    if (got[i] != want) throw new Exception($"Index3D view at {at} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        static void StructSubViewHolderKernel(Index1D i, SubViewHolder h, ArrayView<float> o)
        {
            var v = h.Four[i]; var t = h.Three[i];
            o[i] = (v.A + v.B * 2 + v.C * 4 + v.D * 8) * h.Scale + t.A + t.B * 2 + t.C * 4;
        }

        static void StructSubViewHolderWriteKernel(Index1D i, SubViewHolder h)
        {
            var v = h.Four[i]; v.A += 10000; v.B += 20000; v.C += 30000; v.D += 40000; h.Four[i] = v;
        }

        [TestMethod]
        public async Task StructSubView_InStructArgument_WriteStaysInTheView() => await RunTest(async accelerator =>
        {
            const int n = 40;
            using var other = accelerator.Allocate1D(StructSubViewData());
            var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, SubViewHolder>(StructSubViewHolderWriteKernel);
            foreach (int at in StructSubViewStarts4)
            {
                using var buffer = accelerator.Allocate1D(StructSubViewData());
                run(n, new SubViewHolder { Four = buffer.View.BaseView.SubView(at, n * 4).Cast<AsAlignedF4>(), Three = other.View.BaseView.SubView(0, 3).Cast<SubViewF3>(), Scale = 1 });
                var got = await buffer.CopyToHostAsync<float>();
                for (int k = 0; k < StructSubViewFloats; k++)
                {
                    float want = k >= at && k < at + n * 4 ? k + 10000 * ((k - at) % 4 + 1) : k;
                    if (got[k] != want) throw new Exception($"write, view at float {at} in a struct on {BackendName}: float {k} = {got[k]}, expected {want}");
                }
            }
        });

        // An element address taken once and read whole in two branches
        static void StructSubViewBranchKernel(Index1D i, ArrayView<SubViewF3> w, ArrayView<float> o)
        {
            ref var e = ref w[i];
            float s = 0;
            for (int k = 0; k < (i.X & 3); k++)
            {
                if (((i.X + k) & 1) == 0) { var v = e; s += v.A + v.B * 2; }
                else { var v = e; s += v.C * 4; }
            }
            o[i] = s;
        }

        [TestMethod]
        public async Task StructSubView_ElementAddressAcrossBranches_ReadsTheElement() => await RunTest(async accelerator =>
        {
            const int n = 40;
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(n);
            var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<SubViewF3>, ArrayView<float>>(StructSubViewBranchKernel);
            foreach (int at in StructSubViewStarts3)
            {
                run(n, src.View.BaseView.SubView(at, n * 3).Cast<SubViewF3>(), o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    float want = 0; int e = at + i * 3;
                    for (int k = 0; k < (i & 3); k++) want += ((i + k) & 1) == 0 ? e + (e + 1) * 2 : (e + 2) * 4;
                    if (got[i] != want) throw new Exception($"branches, view at float {at} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        // The views as fields of a struct argument: they get their bindings and offsets on another path
        [TestMethod]
        public async Task StructSubView_InStructArgument_StartsAtTheView() => await RunTest(async accelerator =>
        {
            const int n = 40;
            using var a = accelerator.Allocate1D(StructSubViewData());
            using var b = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(n);
            var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, SubViewHolder, ArrayView<float>>(StructSubViewHolderKernel);
            foreach (var (at4, at3) in new[] { (0, 0), (48, 66), (68, 3), (64, 63), (1020, 129) })
            {
                run(n, new SubViewHolder
                {
                    Four = a.View.BaseView.SubView(at4, n * 4).Cast<AsAlignedF4>(),
                    Three = b.View.BaseView.SubView(at3, n * 3).Cast<SubViewF3>(),
                    Scale = 3,
                }, o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    float want = StructSubViewWeighted(at4 + i * 4, 4) * 3 + StructSubViewWeighted(at3 + i * 3, 3);
                    if (got[i] != want) throw new Exception($"views at floats {at4} / {at3} in a struct on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        [MethodImpl(MethodImplOptions.NoInlining)]
        static float StructSubViewHelper(ArrayView<AsAlignedF4> t, int v)
        {
            float s = 0;
            for (int k = 0; k < (v & 3) + 1; k++) { var e = t[(v + k) % (int)t.Length]; s += e.A + e.D * 2; }
            return s;
        }

        static void StructSubViewHelperKernel(Index1D i, ArrayView<AsAlignedF4> w, ArrayView<float> o) =>
            o[i] = StructSubViewHelper(w, i) + StructSubViewHelper(w.SubView(2, 7), i + 1) * 3;

        // A helper that is not inlined gets the view, and a sub-view of it made in the kernel
        [TestMethod]
        public async Task StructSubView_PassedToAHelper_StartsAtTheView() => await RunTest(async accelerator =>
        {
            const int n = 40, len = 20;
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(n);
            var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<AsAlignedF4>, ArrayView<float>>(StructSubViewHelperKernel);
            static float Host(int first, int count, int v)
            {
                float s = 0;
                for (int k = 0; k < (v & 3) + 1; k++) { int e = first + (v + k) % count * 4; s += e + (e + 3) * 2; }
                return s;
            }
            foreach (int at in StructSubViewStarts4)
            {
                run(n, src.View.BaseView.SubView(at, len * 4).Cast<AsAlignedF4>(), o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    float want = Host(at, len, i) + Host(at + 8, 7, i + 1) * 3;
                    if (got[i] != want) throw new Exception($"helper, view at float {at} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        [MethodImpl(MethodImplOptions.NoInlining)]
        static float AlignedViewHelper(ArrayView<AsAlignedF4> t, int v)
        {
            var a = t.AsAligned16();
            float s = 0;
            for (int k = 0; k < (v & 3) + 1; k++) { var e = a[(v + k) % (int)a.Length]; s += e.A + e.D * 2; }
            return s;
        }

        // AsAligned16 before and after a sub-view, its length, on scalars, inside a helper
        static void AlignedViewShapesKernel(Index1D i, ArrayView<AsAlignedF4> w, ArrayView<float> f, ArrayView<byte> b, ArrayView<float> o)
        {
            var first = w.AsAligned16().SubView(2, 9);
            var last = w.SubView(3, 8).AsAligned16();
            var af = f.AsAligned16();
            var ab = b.AsAligned16();
            int n = (int)w.AsAligned16().Length;
            o[i * 7] = first[i % 9].B;
            o[i * 7 + 1] = last[i % (int)last.Length].C;
            o[i * 7 + 2] = last.SubView(1, 5).AsAligned16()[i % 5].D;
            o[i * 7 + 3] = af[i % (int)af.Length];
            o[i * 7 + 4] = ab[i % (int)ab.Length];
            o[i * 7 + 5] = n;
            o[i * 7 + 6] = AlignedViewHelper(w, i) + AlignedViewHelper(w.AsAligned16().SubView(2, 7), i + 1) * 3;
        }

        // An alignment hint is the same view: on WebGPU it hid the view's start (the start of the binding was read) and its packing
        [TestMethod]
        public async Task AsAligned16_OnSubViews_StartsAtTheView() => await RunTest(async accelerator =>
        {
            const int n = 40, len = 20;
            var bytes = Enumerable.Range(0, 1024).Select(k => (byte)(k * 7)).ToArray();
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var scalars = accelerator.Allocate1D(StructSubViewData());
            using var small = accelerator.Allocate1D(bytes);
            using var o = accelerator.Allocate1D<float>(n * 7);
            var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<AsAlignedF4>, ArrayView<float>, ArrayView<byte>, ArrayView<float>>(AlignedViewShapesKernel);
            static float Helper(int first, int count, int v)
            {
                float s = 0;
                for (int k = 0; k < (v & 3) + 1; k++) { int e = first + (v + k) % count * 4; s += e + (e + 3) * 2; }
                return s;
            }
            foreach (int at in StructSubViewStarts4)
            {
                int atByte = at % 512 / 16 * 16; // on 16 bytes, as AsAligned16 promises
                run(n, src.View.BaseView.SubView(at, len * 4).Cast<AsAlignedF4>(), scalars.View.SubView(at, 33), small.View.SubView(atByte, 35), o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    float[] want =
                    {
                        at + (2 + i % 9) * 4 + 1,
                        at + (3 + i % 8) * 4 + 2,
                        at + (4 + i % 5) * 4 + 3,
                        at + i % 33,
                        bytes[atByte + i % 35],
                        len,
                        Helper(at, len, i) + Helper(at + 8, 7, i + 1) * 3,
                    };
                    for (int k = 0; k < 7; k++)
                        if (got[i * 7 + k] != want[k]) throw new Exception($"shape {k}, view at float {at} on {BackendName}: o[{i}] = {got[i * 7 + k]}, expected {want[k]}");
                }
            }
        });

        // One of two aligned views chosen at run time: its element and its length. The third arm is the aligned parameter itself.
        static void AlignedViewChosenKernel(Index1D i, ArrayView<AsAlignedF4> w, ArrayView<float> o)
        {
            var chosen = (i.X & 1) == 0 ? w.SubView(1, 6).AsAligned16() : w.SubView(5, 7).AsAligned16();
            var whole = (i.X & 2) == 0 ? w.AsAligned16() : w.SubView(3, 4).AsAligned16();
            o[i * 4] = chosen[i % 6].D;
            o[i * 4 + 1] = (int)chosen.Length;
            o[i * 4 + 2] = whole[i % 4].A;
            o[i * 4 + 3] = (int)whole.Length;
        }

        [TestMethod]
        public async Task AsAligned16_ChosenAtRunTime_StartsAtTheChosenView() => await RunTest(async accelerator =>
        {
            const int n = 40, len = 20;
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(n * 4);
            // WebGL has no form for a view chosen at run time and says so
            await ChosenViewRunOrRefused(accelerator, accelerator.AcceleratorType == AcceleratorType.WebGL, async () =>
            {
                var run = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<AsAlignedF4>, ArrayView<float>>(AlignedViewChosenKernel);
                foreach (int at in StructSubViewStarts4)
                {
                    run(n, src.View.BaseView.SubView(at, len * 4).Cast<AsAlignedF4>(), o.View);
                    var got = await o.CopyToHostAsync<float>();
                    for (int i = 0; i < n; i++)
                    {
                        float[] want =
                        {
                            at + (((i & 1) == 0 ? 1 : 5) + i % 6) * 4 + 3,
                            (i & 1) == 0 ? 6 : 7,
                            at + (((i & 2) == 0 ? 0 : 3) + i % 4) * 4,
                            (i & 2) == 0 ? len : 4,
                        };
                        for (int k = 0; k < 4; k++)
                            if (got[i * 4 + k] != want[k]) throw new Exception($"chosen view, value {k}, view at float {at} on {BackendName}: o[{i}] = {got[i * 4 + k]}, expected {want[k]}");
                    }
                }
            });
        });

        // Two stores with the same index through two aligned sub-views of one buffer: two elements, not one
        static void AlignedViewStoresKernel(Index1D i, ArrayView<float> o)
        {
            o.SubView(4, 40).AsAligned16()[i] = i + 100;
            o.AsAligned16().SubView(64, 40)[i] = i + 500;
            o.SubView(128, 48).AsAligned16().SubView(4, 40)[i] = i + 900;
        }

        [TestMethod]
        public async Task AsAligned16_StoresThroughSubViews_ReachTheirElements() => await RunTest(async accelerator =>
        {
            const int n = 40, length = 192;
            using var o = accelerator.Allocate1D(Enumerable.Repeat(-1f, length).ToArray());
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(AlignedViewStoresKernel)(n, o.View);
            var got = await o.CopyToHostAsync<float>();
            for (int k = 0; k < length; k++)
            {
                float want = k >= 4 && k < 44 ? k - 4 + 100 : k >= 64 && k < 104 ? k - 64 + 500 : k >= 132 && k < 172 ? k - 132 + 900 : -1;
                if (got[k] != want) throw new Exception($"aligned stores on {BackendName}: o[{k}] = {got[k]}, expected {want}");
            }
        });

        static void StructSubView2DKernel(Index2D p, ArrayView2D<SubViewF2, Stride2D.DenseX> w, ArrayView<float> o)
        {
            var v = w[p]; o[p.X + p.Y * 8] = v.A + v.B * 2;
        }

        static void StructSubView2DWriteKernel(Index2D p, ArrayView2D<SubViewF2, Stride2D.DenseX> w)
        {
            var v = w[p]; v.A += 10000; v.B += 20000; w[p] = v;
        }

        [TestMethod]
        public async Task StructSubView_2D_StartsAtTheView() => await RunTest(async accelerator =>
        {
            const int width = 8, height = 5;
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var o = accelerator.Allocate1D<float>(width * height);
            var run = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<SubViewF2, Stride2D.DenseX>, ArrayView<float>>(StructSubView2DKernel);
            var write = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<SubViewF2, Stride2D.DenseX>>(StructSubView2DWriteKernel);
            foreach (int at in new[] { 0, 2, 62, 64, 66, 1022 })
            {
                ArrayView1D<SubViewF2, Stride1D.Dense> flat = src.View.BaseView.SubView(at, width * height * 2).Cast<SubViewF2>();
                run(new Index2D(width, height), flat.As2DDenseXView(new Index2D(width, height)), o.View);
                var got = await o.CopyToHostAsync<float>();
                for (int k = 0; k < width * height; k++)
                {
                    float want = StructSubViewWeighted(at + k * 2, 2);
                    if (got[k] != want) throw new Exception($"2D view at float {at} on {BackendName}: o[{k}] = {got[k]}, expected {want}");
                }
                using var target = accelerator.Allocate1D(StructSubViewData());
                flat = target.View.BaseView.SubView(at, width * height * 2).Cast<SubViewF2>();
                write(new Index2D(width, height), flat.As2DDenseXView(new Index2D(width, height)));
                got = await target.CopyToHostAsync<float>();
                for (int k = 0; k < StructSubViewFloats; k++)
                {
                    float want = k >= at && k < at + width * height * 2 ? k + 10000 * ((k - at) % 2 + 1) : k;
                    if (got[k] != want) throw new Exception($"2D write, view at float {at} on {BackendName}: float {k} = {got[k]}, expected {want}");
                }
            }
        });
    }
}
