using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Part: an EMPTY (zero-length) buffer/view must be dispatchable on every backend.
    //
    // WHY THIS FILE EXISTS: WebGPU refuses to bind a zero-sized storage buffer - "Binding size for
    // [Buffer (unlabeled)] is zero", validated against `minBindingSize: 4` - and that failure does not
    // stop at the one binding: the BindGroup becomes invalid, then the CommandEncoder, then the whole
    // CommandBuffer, so a single legitimately-empty tensor takes down every dispatch batched with it.
    //
    // Empty is legitimate and common. ONNX uses a zero-length tensor to say "no padding here", and a
    // Slice can correctly select nothing. MEASURED 2026-09-01: ZipVoice's flow-matching decoder at 2054
    // frames died at node 896 (ReduceSum) with exactly that error on WebGPU, while the SAME graph
    // produced values matching onnxruntime on OpenCL - which tolerates a zero-length binding silently.
    // So this is a backend-portability defect, not a model bug, and only a browser lane can catch it.
    //
    // The fix is a 4-byte floor on both the allocation and the binding size. It changes no semantics:
    // the VIEW still has Length 0, so no kernel reads or writes an element of it.
    public abstract partial class BackendTestBase
    {
        private static void EmptyView_TouchKernel(Index1D i, ArrayView<int> empty, ArrayView<int> output)
        {
            // Deliberately takes the empty view as a real parameter so it must be BOUND. The guard is
            // what a correct kernel does with an empty input; the point is that binding it is legal.
            if (i < empty.Length) empty[i] = 1;
            output[i] = i + 1;
        }

        /// <summary>
        /// A zero-length view can be passed to a kernel and the dispatch still succeeds.
        /// </summary>
        /// <remarks>
        /// ⚠️ Asserts the OUTPUT is correct, not merely that nothing threw. On WebGPU an invalid bind
        /// group poisons the whole CommandBuffer, so the observable symptom is that the OTHER buffer -
        /// the one that had nothing wrong with it - comes back unwritten. Checking the output is what
        /// distinguishes "the dispatch ran" from "the dispatch was silently discarded".
        /// </remarks>
        [TestMethod]
        public async Task EmptyViewCanBeBoundToAKernelTest() => await RunTest(async accelerator =>
        {
            const int count = 64;

            using var empty = accelerator.Allocate1D<int>(0);
            using var output = accelerator.Allocate1D<int>(count);

            if (empty.View.Length != 0)
                throw new Exception($"the empty allocation reports Length {empty.View.Length}, expected 0 - "
                                  + "the 4-byte floor is an ALLOCATION detail and must not change the view");

            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(
                EmptyView_TouchKernel);
            kernel(count, empty.View, output.View);

            await accelerator.SynchronizeAsync();
            var got = await output.View.CopyToHostAsync();

            for (int i = 0; i < count; i++)
                if (got[i] != i + 1)
                    throw new Exception($"output[{i}] = {got[i]}, expected {i + 1} - the dispatch did not "
                                      + "take effect, which is what an invalidated CommandBuffer looks "
                                      + "like from the outside");
        });

        static void EmptyView_OptionalKernel(Index1D i, ArrayView<int> data, ArrayView<int> first, ArrayView1D<int, Stride1D.Dense> second, ArrayView<int> o)
        {
            int v = data[i];
            if (i < first.Length) v += first[i] * 1000;
            if (i < second.Length) v += second[i] * 100000;
            o[i] = v + (int)first.Length * 7 + (int)second.Length * 13;
        }

        // Launches of one kernel with and without elements in its two optional views, queued back to back. at = -1: a view without a buffer.
        async Task EmptyView_OptionalCheck(Accelerator accelerator, (int FirstAt, int First, int SecondAt, int Second)[] launches)
        {
            const int N = 64;   // 256 bytes: views at multiples of N do not share a WebGPU binding range
            var ints = new int[4 * N];
            for (int i = 0; i < ints.Length; i++) ints[i] = i + 1;
            using var a = accelerator.Allocate1D(ints);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView1D<int, Stride1D.Dense>, ArrayView<int>>(
                EmptyView_OptionalKernel);
            var o = new MemoryBuffer1D<int, Stride1D.Dense>[launches.Length];
            for (int n = 0; n < o.Length; n++) o[n] = accelerator.Allocate1D<int>(N);
            try
            {
                for (int n = 0; n < o.Length; n++)
                {
                    var l = launches[n];
                    kernel(N, a.View.SubView(0, N).BaseView, l.FirstAt < 0 ? ArrayView<int>.Empty : a.View.SubView(l.FirstAt, l.First).BaseView,
                        l.SecondAt < 0 ? default : a.View.SubView(l.SecondAt, l.Second), o[n].View.BaseView);
                }
                for (int n = 0; n < o.Length; n++)
                {
                    var l = launches[n];
                    var got = await o[n].CopyToHostAsync<int>();
                    for (int i = 0; i < N; i++)
                    {
                        int want = ints[i] + (i < l.First ? ints[l.FirstAt + i] * 1000 : 0) + (i < l.Second ? ints[l.SecondAt + i] * 100000 : 0) + l.First * 7 + l.Second * 13;
                        if (got[i] != want) throw new Exception($"launch {n} {l} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                    }
                }
            }
            finally
            {
                foreach (var b in o) b.Dispose();
            }
        }

        /// <summary>An empty view into a buffer another argument uses. It names no element, so it overlaps nothing: WebGPU refused the launch
        /// ("Storage buffer aliasing detected"), because the 4 bytes bound for the empty view lay inside the other view.</summary>
        [TestMethod]
        public async Task EmptyView_IntoABufferAnotherArgumentUses() => await RunTest(async accelerator =>
            await EmptyView_OptionalCheck(accelerator, new[] { (0, 0, 0, 0), (64, 10, 5, 0), (5, 0, 5, 0), (0, 0, 128, 3), (192, 64, 64, 64), (70, 0, 70, 0) }));

        /// <summary><c>ArrayView.Empty</c> and a default view have no buffer at all.</summary>
        [TestMethod]
        public async Task EmptyView_WithoutABuffer() => await RunTest(async accelerator =>
            await EmptyView_OptionalCheck(accelerator, new[] { (-1, 0, -1, 0), (64, 10, -1, 0), (-1, 0, 128, 3), (192, 64, 64, 64), (-1, 0, -1, 0) }));

        static void EmptyView_WideKernel(Index1D i, ArrayView<AsAlignedF4> four, ArrayView<SubViewF3> three, ArrayView<SubViewF5> five, ArrayView<float> o)
        {
            float v = i + 1;
            if (i < four.Length) { var e = four[i]; v += e.A + e.B * 2 + e.C * 4 + e.D * 8; }
            if (i < three.Length) { var e = three[i]; v += e.A + e.B * 2 + e.C * 4; }
            if (i < five.Length) { var e = five[i]; v += e.A + e.B * 2 + e.C * 4 + e.D * 8 + e.E * 16; }
            o[i] = v + (int)four.Length * 3 + (int)three.Length * 5 + (int)five.Length * 7;
        }

        /// <summary>Empty views of elements wider than 4 bytes: a WebGPU binding must hold at least one whole element of the shader's array.</summary>
        [TestMethod]
        public async Task EmptyView_OfWideElements() => await RunTest(async accelerator =>
        {
            const int N = 40;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<AsAlignedF4>, ArrayView<SubViewF3>, ArrayView<SubViewF5>, ArrayView<float>>(EmptyView_WideKernel);
            using var src = accelerator.Allocate1D(StructSubViewData());
            using var none4 = accelerator.Allocate1D<AsAlignedF4>(0);
            using var none3 = accelerator.Allocate1D<SubViewF3>(0);
            using var none5 = accelerator.Allocate1D<SubViewF5>(0);
            using var o = accelerator.Allocate1D<float>(N);
            var all = src.View.BaseView;
            foreach (string mode in new[] { "empty buffers", "full", "empty views of the buffer", "no buffer" })
            {
                bool full = mode == "full";
                if (mode == "empty buffers") kernel(N, none4.View.BaseView, none3.View.BaseView, none5.View.BaseView, o.View.BaseView);
                else if (mode == "no buffer") kernel(N, default, default, default, o.View.BaseView);
                else kernel(N, all.SubView(0, full ? N * 4 : 0).Cast<AsAlignedF4>(), all.SubView(full ? 192 : 0, full ? N * 3 : 0).Cast<SubViewF3>(),
                    all.SubView(full ? 320 : 0, full ? N * 5 : 0).Cast<SubViewF5>(), o.View.BaseView);
                var got = await o.CopyToHostAsync<float>();
                for (int i = 0; i < N; i++)
                {
                    float want = i + 1;
                    if (full) want += StructSubViewWeighted(i * 4, 4) + StructSubViewWeighted(192 + i * 3, 3) + StructSubViewWeighted(320 + i * 5, 5) + N * 15;
                    if (got[i] != want) throw new Exception($"{mode} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        public struct EmptyViewHolder { public ArrayView<int> First; public int Scale; public ArrayView1D<int, Stride1D.Dense> Second; public ArrayView<float> Third; }

        static void EmptyView_StructKernel(Index1D i, EmptyViewHolder h, ArrayView<int> o)
        {
            int v = i + 1;
            if (i < h.First.Length) v += h.First[i] * h.Scale;
            if (i < h.Second.Length) v += h.Second[i] * 1000;
            if (i < h.Third.Length) v += (int)h.Third[i] * 100000;
            o[i] = v + (int)h.First.Length * 3 + (int)h.Second.Length * 5 + (int)h.Third.Length * 7;
        }

        /// <summary>Optional views as fields of a struct argument: empty ones of a buffer in use, and ones without a buffer.</summary>
        [TestMethod]
        public async Task EmptyView_InAStruct() => await RunTest(async accelerator =>
        {
            const int N = 40;
            var ints = new int[256];
            var floats = new float[64];
            for (int i = 0; i < ints.Length; i++) ints[i] = i + 1;
            for (int i = 0; i < floats.Length; i++) floats[i] = 2 * i + 1;
            using var a = accelerator.Allocate1D(ints);
            using var f = accelerator.Allocate1D(floats);
            using var o = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, EmptyViewHolder, ArrayView<int>>(EmptyView_StructKernel);
            foreach (var (first, second, third, noBuffer) in new[] { (N, 20, 10, false), (0, 20, 0, false), (N, 0, 10, false), (0, 0, 0, false), (N, 0, 0, true), (0, 20, 10, true), (0, 0, 0, true) })
            {
                kernel(N, new EmptyViewHolder
                {
                    First = first == 0 && noBuffer ? default : a.View.SubView(0, first).BaseView,
                    Scale = 10,
                    Second = second == 0 && noBuffer ? default : a.View.SubView(second == 0 ? 0 : 128, second),
                    Third = third == 0 && noBuffer ? default : f.View.SubView(0, third).BaseView,
                }, o.View.BaseView);
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                {
                    int want = i + 1 + (i < first ? ints[i] * 10 : 0) + (i < second ? ints[128 + i] * 1000 : 0) + (i < third ? (int)floats[i] * 100000 : 0)
                        + first * 3 + second * 5 + third * 7;
                    if (got[i] != want) throw new Exception($"lengths {first}, {second}, {third}{(noBuffer ? ", empty = no buffer" : "")} on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        public struct TwelveViews { public ArrayView<int> A, B, C, D, E, F; public ArrayView1D<int, Stride1D.Dense> G, H, I, J, K, L; }

        static void EmptyView_TwelveKernel(Index1D i, TwelveViews s, ArrayView<int> o)
        {
            int v = 0;
            if (i < s.A.Length) v += s.A[i];
            if (i < s.B.Length) v += s.B[i] * 2;
            if (i < s.C.Length) v += s.C[i] * 3;
            if (i < s.D.Length) v += s.D[i] * 4;
            if (i < s.E.Length) v += s.E[i] * 5;
            if (i < s.F.Length) v += s.F[i] * 6;
            if (i < s.G.Length) v += s.G[i] * 7;
            if (i < s.H.Length) v += s.H[i] * 8;
            if (i < s.I.Length) v += s.I[i] * 9;
            if (i < s.J.Length) v += s.J[i] * 10;
            if (i < s.K.Length) v += s.K[i] * 11;
            if (i < s.L.Length) v += s.L[i] * 12;
            o[i] = v;
        }

        // Over 10 storage bindings: WebGPU copies the views of the struct into one buffer. A thread adds element i of every view longer than i.
        async Task EmptyView_TwelveCheck(int[] lengths, bool noBuffer) => await RunTest(async accelerator =>
        {
            const int N = 40;
            var ints = new int[12 * 64];
            for (int i = 0; i < ints.Length; i++) ints[i] = i % 89 + 1;
            using var a = accelerator.Allocate1D(ints);
            using var o = accelerator.Allocate1D<int>(N);
            ArrayView<int> V(int k) => lengths[k] == 0 && noBuffer ? default : a.View.SubView(k * 64, lengths[k]).BaseView;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, TwelveViews, ArrayView<int>>(EmptyView_TwelveKernel);
            kernel(N, new TwelveViews { A = V(0), B = V(1), C = V(2), D = V(3), E = V(4), F = V(5), G = V(6), H = V(7), I = V(8), J = V(9), K = V(10), L = V(11) }, o.View.BaseView);
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < N; i++)
            {
                int want = 0;
                for (int k = 0; k < 12; k++) if (i < lengths[k]) want += ints[k * 64 + i] * (k + 1);
                if (got[i] != want) throw new Exception($"on {BackendName}: o[{i}] = {got[i]}, expected {want}");
            }
        });

        /// <summary>The kernel reads the length of every merged view.</summary>
        [TestMethod]
        public async Task Coalesce_ReadLengthOfStructFields_IsEachFieldsLength() => await EmptyView_TwelveCheck(new[] { 5, 40, 13, 30, 1, 22, 8, 40, 17, 35, 3, 28 }, false);

        [TestMethod]
        public async Task EmptyView_InAStructOfManyViews() => await EmptyView_TwelveCheck(new[] { 0, 40, 0, 0, 1, 22, 8, 0, 17, 35, 3, 0 }, false);

        [TestMethod]
        public async Task EmptyView_InAStructOfManyViews_WithoutABuffer() => await EmptyView_TwelveCheck(new[] { 0, 40, 0, 0, 1, 22, 8, 0, 17, 35, 3, 0 }, true);

        static void EmptyView_2DKernel(Index1D i, ArrayView2D<int, Stride2D.DenseX> m, ArrayView<int> o)
        {
            int v = i + 1;
            if (i < m.IntExtent.X && m.IntExtent.Y > 1) v += m[i, 1] * 10;
            o[i] = v + (int)m.Length * 1000 + m.IntExtent.X * 100000 + m.IntExtent.Y * 1000000;
        }

        /// <summary>A 2D view: full, starting inside its buffer, empty, and without a buffer. The kernel reads its length and extents.</summary>
        [TestMethod]
        public async Task EmptyView_2D() => await RunTest(async accelerator =>
        {
            const int N = 20, X = 16, Y = 3;
            var data = new int[X, Y];
            for (int x = 0; x < X; x++) for (int y = 0; y < Y; y++) data[x, y] = x * 7 + y * 3 + 1;
            using var m = accelerator.Allocate2DDenseX(data);
            using var o = accelerator.Allocate1D<int>(N);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView2D<int, Stride2D.DenseX>, ArrayView<int>>(EmptyView_2DKernel);
            foreach (string mode in new[] { "full", "part", "empty", "no buffer" })
            {
                ArrayView2D<int, Stride2D.DenseX> view = mode switch
                {
                    "full" => m.View,
                    "part" => m.View.SubView(new Index2D(4, 0), new Index2D(8, Y)),
                    "empty" => m.View.SubView(new Index2D(0, 0), new Index2D(0, 0)),
                    _ => default,
                };
                int fromX = mode == "part" ? 4 : 0, ex = view.IntExtent.X, ey = view.IntExtent.Y, length = (int)view.Length;
                kernel(N, view, o.View.BaseView);
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                {
                    int want = i + 1 + (i < ex && ey > 1 ? data[fromX + i, 1] * 10 : 0) + length * 1000 + ex * 100000 + ey * 1000000;
                    if (got[i] != want) throw new Exception($"{mode} ({ex} x {ey}, length {length}) on {BackendName}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });

        static void EmptyArray_1DKernel<T>(Index1D i, ArrayView<T> v, ArrayView<int> o) where T : unmanaged => o[i] = i + 1 + (int)v.Length * 1000;

        static void EmptyArray_2DKernel<TStride>(Index1D i, ArrayView2D<int, TStride> v, ArrayView<int> o) where TStride : struct, IStride2D =>
            o[i] = i + 1 + (int)v.Length * 1000 + v.IntExtent.X * 10000 + v.IntExtent.Y * 100000;

        static void EmptyArray_3DKernel<TStride>(Index1D i, ArrayView3D<int, TStride> v, ArrayView<int> o) where TStride : struct, IStride3D =>
            o[i] = i + 1 + (int)v.Length * 1000 + v.IntExtent.X * 10000 + v.IntExtent.Y * 100000 + v.IntExtent.Z * 1000000;

        /// <summary>
        /// A buffer made from an array without elements is a buffer like any other. It had no memory at all: its Dispose threw a NullReferenceException.
        /// Clearing the view of any empty buffer threw an ArgumentNullException.
        /// </summary>
        [TestMethod]
        public async Task EmptyArray_BecomesABufferLikeAnyOther() => await RunTest(async accelerator =>
        {
            const int N = 8;
            using var o = accelerator.Allocate1D<int>(N);
            async Task Check<T>() where T : unmanaged
            {
                string what = $"new {typeof(T).Name}[0] on {BackendName}";
                var buffer = accelerator.Allocate1D(new T[0]);
                if (buffer.Length != 0 || buffer.View.Length != 0 || buffer.Buffer == null) throw new Exception($"{what}: length {buffer.Length}, view of {buffer.View.Length}, no memory: {buffer.Buffer == null}");
                buffer.MemSetToZero();
                buffer.View.MemSetToZero();
                buffer.View.CopyFromCPU(new T[0]);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<int>>(EmptyArray_1DKernel)(N, buffer.View, o.View);
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++) if (got[i] != i + 1) throw new Exception($"{what}: o[{i}] = {got[i]}, expected {i + 1}");
                int back = (await buffer.CopyToHostAsync<T>()).Length;
                if (back != 0) throw new Exception($"{what}: {back} elements came back");
                buffer.Dispose();
                if (!buffer.IsDisposed) throw new Exception($"{what}: not disposed");
            }
            await Check<float>();
            await Check<byte>();
            await Check<AsAlignedF4>();
        });

        /// <summary>Arrays and extents of two and three dimensions of which one or more are 0. The arrays lost their extents, the extents could not be allocated.</summary>
        [TestMethod]
        public async Task EmptyArray_OfMoreDimensions_KeepsItsExtents() => await RunTest(async accelerator =>
        {
            const int N = 8;
            using var o = accelerator.Allocate1D<int>(N);
            async Task Compare<TView>(string what, MemoryBuffer<TView> buffer, int extents, Action launch) where TView : struct, IArrayView
            {
                if (buffer.Length != 0) throw new Exception($"{what} on {BackendName}: length {buffer.Length}");
                buffer.MemSetToZero();
                launch();
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++) if (got[i] != i + 1 + extents) throw new Exception($"{what} on {BackendName}: o[{i}] = {got[i]}, expected {i + 1 + extents}");
                buffer.Dispose();
            }

            var denseX = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView2D<int, Stride2D.DenseX>, ArrayView<int>>(EmptyArray_2DKernel);
            var denseY = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView2D<int, Stride2D.DenseY>, ArrayView<int>>(EmptyArray_2DKernel);
            foreach (var (x, y) in new[] { (0, 5), (5, 0), (0, 0) })
            {
                int extents = x * 10000 + y * 100000;
                string what = $"{x} x {y}";
                var ax = accelerator.Allocate2DDenseX(new int[x, y]);
                await Compare($"DenseX, an array of {what}", ax, extents, () => denseX(N, ax.View, o.View));
                var ay = accelerator.Allocate2DDenseY(new int[x, y]);
                await Compare($"DenseY, an array of {what}", ay, extents, () => denseY(N, ay.View, o.View));
                var px = accelerator.Allocate2DPitchedX<int>(new LongIndex2D(x, y), 64);
                await Compare($"PitchedX, {what}", px, extents, () => denseX(N, px.View, o.View));
                var py = accelerator.Allocate2DPitchedY<int>(new LongIndex2D(x, y), 64);
                await Compare($"PitchedY, {what}", py, extents, () => denseY(N, py.View, o.View));
            }

            var denseXY = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView3D<int, Stride3D.DenseXY>, ArrayView<int>>(EmptyArray_3DKernel);
            var denseZY = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView3D<int, Stride3D.DenseZY>, ArrayView<int>>(EmptyArray_3DKernel);
            foreach (var (x, y, z) in new[] { (0, 3, 4), (3, 0, 4), (3, 4, 0), (0, 0, 0) })
            {
                int extents = x * 10000 + y * 100000 + z * 1000000;
                string what = $"{x} x {y} x {z}";
                var axy = accelerator.Allocate3DDenseXY(new int[x, y, z]);
                await Compare($"DenseXY, an array of {what}", axy, extents, () => denseXY(N, axy.View, o.View));
                var azy = accelerator.Allocate3DDenseZY(new int[x, y, z]);
                await Compare($"DenseZY, an array of {what}", azy, extents, () => denseZY(N, azy.View, o.View));
                var pxy = accelerator.Allocate3DPitchedXY<int>(new LongIndex3D(x, y, z), 64);
                await Compare($"PitchedXY, {what}", pxy, extents, () => denseXY(N, pxy.View, o.View));
                var pzy = accelerator.Allocate3DPitchedZY<int>(new LongIndex3D(x, y, z), 64);
                await Compare($"PitchedZY, {what}", pzy, extents, () => denseZY(N, pzy.View, o.View));
            }
        });
    }
}
