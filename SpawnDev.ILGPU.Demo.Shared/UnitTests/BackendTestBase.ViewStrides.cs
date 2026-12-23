using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 2D and 3D views whose strides are not their extents: a part of a view, padded rows, every stride type. WebGPU and WebGL sent the
    // extents only and used the width as the row stride, so such a view silently read other elements (2026-12-22). Element k of the buffer
    // holds k + 1, so a wrong value names the element that was read.
    public abstract partial class BackendTestBase
    {
        static void ViewStrides_Read2D<TStride>(Index1D i, ArrayView2D<int, TStride> v, ArrayView<int> o) where TStride : struct, IStride2D
        {
            int w = v.IntExtent.X, h = v.IntExtent.Y;
            o[i] = i < w * h ? v[i % w, i / w] : (int)v.Length * 100 + w * 10 + h;
        }

        static void ViewStrides_Read3D<TStride>(Index1D i, ArrayView3D<int, TStride> v, ArrayView<int> o) where TStride : struct, IStride3D
        {
            int w = v.IntExtent.X, h = v.IntExtent.Y, d = v.IntExtent.Z;
            o[i] = i < w * h * d ? v[i % w, i / w % h, i / (w * h)] : (int)v.Length * 1000 + w * 100 + h * 10 + d;
        }

        static void ViewStrides_Write2D<TStride>(Index2D p, ArrayView2D<int, TStride> v) where TStride : struct, IStride2D => v[p] = v[p] + 1000;

        static async Task ViewStrides_Expect(string what, MemoryBuffer1D<int, Stride1D.Dense> o, int count, Func<int, int> element, int shape)
        {
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i <= count; i++)
            {
                int want = i < count ? element(i) + 1 : shape;
                if (got[i] != want) throw new Exception($"{what}: {(i < count ? $"element {i}" : "length and extents")} = {got[i]}, expected {want}");
            }
        }

        async Task ViewStrides_Check2D<TStride>(Accelerator accelerator, MemoryBuffer1D<int, Stride1D.Dense> buffer, int start, Index2D extent, TStride stride,
            Index2D from, Index2D part) where TStride : struct, IStride2D
        {
            var full = new ArrayView2D<int, TStride>(buffer.View.SubView(start, stride.ComputeBufferLength(extent)).BaseView, extent, stride);
            var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView2D<int, TStride>, ArrayView<int>>(ViewStrides_Read2D);
            int sx = stride.StrideExtent.X, sy = stride.StrideExtent.Y;
            foreach (var (name, view, at) in new[] { ("whole", full, new Index2D(0, 0)), ("part", full.SubView(from, part), from) })
            {
                int w = view.IntExtent.X, h = view.IntExtent.Y;
                using var o = accelerator.Allocate1D<int>(w * h + 1);
                read(w * h + 1, view, o.View.BaseView);
                await ViewStrides_Expect($"{typeof(TStride).Name} {w} x {h}, {name}, on {BackendName}", o, w * h, i => start + (at.X + i % w) * sx + (at.Y + i / w) * sy,
                    (int)view.Length * 100 + w * 10 + h);
            }
        }

        async Task ViewStrides_Check3D<TStride>(Accelerator accelerator, MemoryBuffer1D<int, Stride1D.Dense> buffer, int start, Index3D extent, TStride stride,
            Index3D from, Index3D part) where TStride : struct, IStride3D
        {
            var full = new ArrayView3D<int, TStride>(buffer.View.SubView(start, stride.ComputeBufferLength(extent)).BaseView, extent, stride);
            var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView3D<int, TStride>, ArrayView<int>>(ViewStrides_Read3D);
            var s = stride.StrideExtent;
            foreach (var (name, view, at) in new[] { ("whole", full, new Index3D(0, 0, 0)), ("part", full.SubView(from, part), from) })
            {
                int w = view.IntExtent.X, h = view.IntExtent.Y, n = w * h * view.IntExtent.Z;
                using var o = accelerator.Allocate1D<int>(n + 1);
                read(n + 1, view, o.View.BaseView);
                await ViewStrides_Expect($"{typeof(TStride).Name} {view.IntExtent}, {name}, on {BackendName}", o, n,
                    i => start + (at.X + i % w) * s.X + (at.Y + i / w % h) * s.Y + (at.Z + i / (w * h)) * s.Z,
                    (int)view.Length * 1000 + w * 100 + h * 10 + view.IntExtent.Z);
            }
        }

        static MemoryBuffer1D<int, Stride1D.Dense> ViewStrides_Buffer(Accelerator accelerator)
        {
            var data = new int[1024];
            for (int i = 0; i < data.Length; i++) data[i] = i + 1;
            return accelerator.Allocate1D(data);
        }

        [TestMethod]
        public async Task ViewStrides_2D_DenseX() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check2D(accelerator, b, 0, new Index2D(9, 5), new Stride2D.DenseX(9), new Index2D(2, 1), new Index2D(4, 3));
            await ViewStrides_Check2D(accelerator, b, 70, new Index2D(9, 5), new Stride2D.DenseX(13), new Index2D(3, 2), new Index2D(5, 2));
        });

        [TestMethod]
        public async Task ViewStrides_2D_DenseY() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check2D(accelerator, b, 0, new Index2D(9, 5), new Stride2D.DenseY(5), new Index2D(2, 1), new Index2D(4, 3));
            await ViewStrides_Check2D(accelerator, b, 70, new Index2D(9, 5), new Stride2D.DenseY(8), new Index2D(3, 2), new Index2D(5, 2));
        });

        [TestMethod]
        public async Task ViewStrides_2D_General() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check2D(accelerator, b, 0, new Index2D(9, 5), new Stride2D.General(new Index2D(1, 9)), new Index2D(2, 1), new Index2D(4, 3));
            await ViewStrides_Check2D(accelerator, b, 70, new Index2D(9, 5), new Stride2D.General(new Index2D(3, 31)), new Index2D(3, 2), new Index2D(5, 2));
        });

        [TestMethod]
        public async Task ViewStrides_3D_DenseXY() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check3D(accelerator, b, 0, new Index3D(7, 5, 3), new Stride3D.DenseXY(7, 35), new Index3D(2, 1, 1), new Index3D(4, 3, 2));
            await ViewStrides_Check3D(accelerator, b, 70, new Index3D(7, 5, 3), new Stride3D.DenseXY(9, 60), new Index3D(1, 2, 0), new Index3D(5, 2, 3));
        });

        [TestMethod]
        public async Task ViewStrides_3D_DenseZY() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check3D(accelerator, b, 0, new Index3D(7, 5, 3), new Stride3D.DenseZY(15, 3), new Index3D(2, 1, 1), new Index3D(4, 3, 2));
            await ViewStrides_Check3D(accelerator, b, 70, new Index3D(7, 5, 3), new Stride3D.DenseZY(24, 4), new Index3D(1, 2, 0), new Index3D(5, 2, 3));
        });

        [TestMethod]
        public async Task ViewStrides_3D_General() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            await ViewStrides_Check3D(accelerator, b, 0, new Index3D(7, 5, 3), new Stride3D.General(new Index3D(1, 7, 35)), new Index3D(2, 1, 1), new Index3D(4, 3, 2));
            await ViewStrides_Check3D(accelerator, b, 70, new Index3D(7, 5, 3), new Stride3D.General(new Index3D(2, 16, 90)), new Index3D(1, 2, 0), new Index3D(5, 2, 3));
        });

        /// <summary>A kernel over a part of a 2D view writes that part and nothing else of the buffer.</summary>
        [TestMethod]
        public async Task ViewStrides_2D_WritesOnlyThePart() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            var extent = new Index2D(9, 5);
            var part = new ArrayView2D<int, Stride2D.DenseX>(b.View.SubView(70, 13 * 4 + 9).BaseView, extent, new Stride2D.DenseX(13)).SubView(new Index2D(3, 1), new Index2D(4, 3));
            var write = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<int, Stride2D.DenseX>>(ViewStrides_Write2D);
            write(new Index2D(4, 3), part);
            var got = await b.CopyToHostAsync<int>();
            for (int i = 0; i < got.Length; i++)
            {
                int x = (i - 70) % 13, y = (i - 70) / 13;
                bool inside = i >= 70 && x is >= 3 and < 7 && y is >= 1 and < 4;
                if (got[i] != i + 1 + (inside ? 1000 : 0)) throw new Exception($"on {BackendName}: element {i} = {got[i]}, expected {i + 1 + (inside ? 1000 : 0)}");
            }
        });

        static void ViewStrides_Read1D(Index1D i, ArrayView1D<int, Stride1D.General> v, ArrayView<int> o) =>
            o[i] = i < v.IntExtent.X ? v[i] : (int)v.Length * 100 + v.IntExtent.X;

        /// <summary>A 1D view of every third element: its extent, its length in the buffer and its stride are three numbers.</summary>
        [TestMethod]
        public async Task ViewStrides_1D_General() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.General>, ArrayView<int>>(ViewStrides_Read1D);
            foreach (int start in new[] { 0, 70 })
            {
                var view = new ArrayView1D<int, Stride1D.General>(b.View.SubView(start, 58).BaseView, 20, new Stride1D.General(3));
                using var o = accelerator.Allocate1D<int>(21);
                read(21, view, o.View.BaseView);
                await ViewStrides_Expect($"every third from {start} on {BackendName}", o, 20, i => start + i * 3, (int)view.Length * 100 + 20);
            }
        });

        static void ViewStrides_GroupedKernel<TStride>(ArrayView2D<int, TStride> v, int add, ArrayView<int> o) where TStride : struct, IStride2D
        {
            int i = Grid.GlobalIndex.X;
            int w = v.IntExtent.X, h = v.IntExtent.Y;
            if (i < w * h) o[i] = v[i % w, i / w];
            else if (i == w * h) o[i] = (int)v.Length * 100 + w * 10 + h + add;
        }

        /// <summary>A 2D view given to a kernel with explicit groups.</summary>
        [TestMethod]
        public async Task ViewStrides_2D_InAGroupedKernel() => await RunTest(async accelerator =>
        {
            if (accelerator is SpawnDev.ILGPU.WebGL.WebGLAccelerator) throw new UnsupportedTestException("WebGL has no explicitly grouped kernels");
            using var b = ViewStrides_Buffer(accelerator);
            async Task Check<TStride>(Index2D extent, TStride stride) where TStride : struct, IStride2D
            {
                var view = new ArrayView2D<int, TStride>(b.View.SubView(70, stride.ComputeBufferLength(extent)).BaseView, extent, stride);
                var kernel = accelerator.LoadStreamKernel<ArrayView2D<int, TStride>, int, ArrayView<int>>(ViewStrides_GroupedKernel);
                using var o = accelerator.Allocate1D<int>(64);
                kernel(new KernelConfig(16, 4), view, 7, o.View.BaseView);
                var s = stride.StrideExtent;
                await ViewStrides_Expect($"{typeof(TStride).Name}, grouped, on {BackendName}", o, 45, i => 70 + i % 9 * s.X + i / 9 * s.Y, (int)view.Length * 100 + 95 + 7);
            }
            await Check(new Index2D(9, 5), new Stride2D.DenseX(13));
            await Check(new Index2D(9, 5), new Stride2D.DenseY(8));
            await Check(new Index2D(9, 5), new Stride2D.General(new Index2D(3, 31)));
        });

        public struct ViewStridesHolder2D { public int Before; public ArrayView2D<int, Stride2D.DenseX> M; public int After; }
        public struct ViewStridesHolder1D { public ArrayView1D<int, Stride1D.General> S; public int After; }
        public struct ViewStridesHolderLong { public ArrayView<int> V; public long A; public int B; }
        public struct ViewStridesHolderIndex { public Index2D At; public ArrayView<int> V; public Index2D To; public int B; }

        static void ViewStrides_Holder2DKernel(Index1D i, ViewStridesHolder2D s, ArrayView<int> o)
        {
            int w = s.M.IntExtent.X, h = s.M.IntExtent.Y;
            o[i] = i < w * h ? s.M[i % w, i / w] : (int)s.M.Length * 1000 + w * 100 + h * 10 + s.Before + s.After;
        }

        static void ViewStrides_Holder1DKernel(Index1D i, ViewStridesHolder1D s, ArrayView<int> o) =>
            o[i] = i < s.S.IntExtent.X ? s.S[i] : (int)s.S.Length * 100 + s.S.IntExtent.X + s.After;

        static void ViewStrides_HolderLongKernel(Index1D i, ViewStridesHolderLong s, ArrayView<int> o) =>
            o[i] = i < 20 ? s.V[i] : (int)(s.A >> 32) * 100 + s.B;

        static void ViewStrides_HolderIndexKernel(Index1D i, ViewStridesHolderIndex s, ArrayView<int> o) =>
            o[i] = i < 20 ? s.V[i] : s.At.X * 10000 + s.At.Y * 1000 + s.To.X * 100 + s.To.Y * 10 + s.B;

        /// <summary>A 2D view between two numbers of a struct argument.</summary>
        [TestMethod]
        public async Task ViewStrides_InAStruct_2D() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(46);
            var stride = new Stride2D.DenseX(13);
            var view = new ArrayView2D<int, Stride2D.DenseX>(b.View.SubView(70, stride.ComputeBufferLength(new Index2D(9, 5))).BaseView, new Index2D(9, 5), stride);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolder2D, ArrayView<int>>(ViewStrides_Holder2DKernel);
            kernel(46, new ViewStridesHolder2D { Before = 2, M = view, After = 3 }, o.View.BaseView);
            await ViewStrides_Expect($"on {BackendName}", o, 45, i => 70 + i % 9 + i / 9 * 13, (int)view.Length * 1000 + 955);
        });

        /// <summary>A strided 1D view in a struct argument, with a number after it.</summary>
        [TestMethod]
        public async Task ViewStrides_InAStruct_1D() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(21);
            var view = new ArrayView1D<int, Stride1D.General>(b.View.SubView(70, 58).BaseView, 20, new Stride1D.General(3));
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolder1D, ArrayView<int>>(ViewStrides_Holder1DKernel);
            kernel(21, new ViewStridesHolder1D { S = view, After = 7 }, o.View.BaseView);
            await ViewStrides_Expect($"on {BackendName}", o, 20, i => 70 + i * 3, (int)view.Length * 100 + 27);
        });

        /// <summary>A 64-bit number right after a view in a struct argument is not the view's length.</summary>
        [TestMethod]
        public async Task ViewInAStruct_LongAfterTheView() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(21);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolderLong, ArrayView<int>>(ViewStrides_HolderLongKernel);
            kernel(21, new ViewStridesHolderLong { V = b.View.SubView(70, 20).BaseView, A = (12L << 32) + 5, B = 7 }, o.View.BaseView);
            await ViewStrides_Expect($"on {BackendName}", o, 20, i => 70 + i, 1207);
        });

        /// <summary>Index values before and after a view in a struct argument.</summary>
        [TestMethod]
        public async Task ViewInAStruct_IndexFields() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(21);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolderIndex, ArrayView<int>>(ViewStrides_HolderIndexKernel);
            kernel(21, new ViewStridesHolderIndex { At = new Index2D(1, 2), V = b.View.SubView(70, 20).BaseView, To = new Index2D(3, 4), B = 5 }, o.View.BaseView);
            await ViewStrides_Expect($"on {BackendName}", o, 20, i => 70 + i, 12345);
        });

        public struct ViewStridesHolderSmall
        {
            public byte F; public ArrayView<int> V; public byte B; public short S; public global::ILGPU.Half H; public uint U; public sbyte C; public ushort G; public byte D;
        }

        static void ViewStrides_HolderSmallKernel(Index1D i, ViewStridesHolderSmall s, ArrayView<int> o)
        {
            int k = i - 20;
            o[i] = i < 20 ? s.V[i] : k == 0 ? s.F : k == 1 ? s.B : k == 2 ? s.S : k == 3 ? (int)((float)s.H * 4) : k == 4 ? (int)(s.U >> 24)
                : k == 5 ? s.C : k == 6 ? s.G : s.D;
        }

        /// <summary>Numbers smaller than 32 bits, and a uint with its top bit set, around a view in a struct argument.</summary>
        [TestMethod]
        public async Task ViewInAStruct_SmallFields() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(28);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolderSmall, ArrayView<int>>(ViewStrides_HolderSmallKernel);
            foreach (int n in new[] { 0, 1 })
            {
                kernel(28, new ViewStridesHolderSmall
                {
                    F = (byte)(250 + n), V = b.View.SubView(70, 20).BaseView, B = 200, S = -300, H = (global::ILGPU.Half)2.75f, U = 0xF1000000u, C = -100, G = (ushort)(60000 + n), D = 130,
                }, o.View.BaseView);
                var got = await o.CopyToHostAsync<int>();
                var want = new[] { 250 + n, 200, -300, 11, 0xF1, -100, 60000 + n, 130 };
                for (int i = 0; i < 28; i++)
                {
                    int expected = i < 20 ? 71 + i : want[i - 20];
                    if (got[i] != expected) throw new Exception($"on {BackendName}, {n}: {(i < 20 ? "element " + i : "field " + (i - 20))} = {got[i]}, expected {expected}");
                }
            }
        });

        public readonly struct ViewStridesHolderPrivate
        {
            private readonly int _before;
            private readonly ArrayView<int> _view;
            private readonly long _wide;
            public int After { get; }
            public ViewStridesHolderPrivate(int before, ArrayView<int> view, long wide, int after) { _before = before; _view = view; _wide = wide; After = after; }
            public int At(int i) => _view[i];
            public int Rest => _before * 1000 + (int)(_wide >> 33) * 10 + After + _view.IntLength * 10000;
        }

        static void ViewStrides_HolderPrivateKernel(Index1D i, ViewStridesHolderPrivate s, ArrayView<int> o) => o[i] = i < 20 ? s.At(i) : s.Rest;

        /// <summary>A struct argument that keeps its view and numbers in private fields and an auto property.</summary>
        [TestMethod]
        public async Task ViewInAStruct_PrivateFields() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            using var o = accelerator.Allocate1D<int>(21);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesHolderPrivate, ArrayView<int>>(ViewStrides_HolderPrivateKernel);
            kernel(21, new ViewStridesHolderPrivate(3, b.View.SubView(70, 20).BaseView, 8L << 33, 5), o.View.BaseView);
            await ViewStrides_Expect($"on {BackendName}", o, 20, i => 70 + i, 203085);
        });

        public struct ViewStridesOnlyBytes { public ArrayView<byte> V; }
        public struct ViewStridesOnlyUShorts { public ArrayView<ushort> V; }

        static void ViewStrides_OnlyBytesKernel(Index1D i, ViewStridesOnlyBytes s, ArrayView<int> o) => o[i] = s.V[i];
        static void ViewStrides_OnlyUShortsKernel(Index1D i, ViewStridesOnlyUShorts s, ArrayView<int> o) => o[i] = s.V[i];

        static void ViewStrides_ExpectValues(string what, int[] got, Func<int, int> want)
        {
            for (int i = 0; i < got.Length; i++)
                if (got[i] != want(i)) throw new Exception($"{what}: element {i} = {got[i]}, expected {want(i)}");
        }

        /// <summary>A view of small unsigned elements that is the only field of a struct argument: the IR has the view alone, without its .NET type.</summary>
        [TestMethod]
        public async Task ViewInAStruct_OnlyAViewOfSmallUnsigned() => await RunTest(async accelerator =>
        {
            var bytes = new byte[64]; var shorts = new ushort[64];
            for (int i = 0; i < 64; i++) { bytes[i] = (byte)(120 + i * 2); shorts[i] = (ushort)(32000 + i * 500); }
            using var b = accelerator.Allocate1D(bytes);
            using var s = accelerator.Allocate1D(shorts);
            using var o = accelerator.Allocate1D<int>(64);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesOnlyBytes, ArrayView<int>>(ViewStrides_OnlyBytesKernel)(64, new ViewStridesOnlyBytes { V = b.View.BaseView }, o.View.BaseView);
            ViewStrides_ExpectValues($"byte on {BackendName}", await o.CopyToHostAsync<int>(), i => bytes[i]);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ViewStridesOnlyUShorts, ArrayView<int>>(ViewStrides_OnlyUShortsKernel)(64, new ViewStridesOnlyUShorts { V = s.View.BaseView }, o.View.BaseView);
            ViewStrides_ExpectValues($"ushort on {BackendName}", await o.CopyToHostAsync<int>(), i => shorts[i]);
        });

        static void ViewStrides_ExplicitIndexBytesKernel(Index1D first, ArrayView<byte> v, ArrayView<int> o) => o[Grid.GlobalIndex.X] = v[Grid.GlobalIndex.X] + first.X;

        /// <summary>A view of bytes behind an index argument of an explicitly launched kernel.</summary>
        [TestMethod]
        public async Task ViewOfBytes_AfterAnExplicitIndexArgument() => await RunTest(async accelerator =>
        {
            var bytes = new byte[64];
            for (int i = 0; i < 64; i++) bytes[i] = (byte)(120 + i * 2);
            using var b = accelerator.Allocate1D(bytes);
            using var o = accelerator.Allocate1D<int>(64);
            accelerator.LoadStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(ViewStrides_ExplicitIndexBytesKernel)(new KernelConfig(64, 1), new Index1D(1000), b.View.BaseView, o.View.BaseView);
            ViewStrides_ExpectValues($"on {BackendName}", await o.CopyToHostAsync<int>(), i => bytes[i] + 1000);
        });

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static int ViewStrides_Helper2D(ArrayView2D<int, Stride2D.DenseX> v, int i)
        {
            int w = v.IntExtent.X, h = v.IntExtent.Y;
            return i < w * h ? v[i % w, i / w] : (int)v.Length * 100 + w * 10 + h;
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static int ViewStrides_Helper3D(ArrayView3D<int, Stride3D.General> v, int i)
        {
            int w = v.IntExtent.X, h = v.IntExtent.Y, d = v.IntExtent.Z;
            return i < w * h * d ? v[i % w, i / w % h, i / (w * h)] : (int)v.Length * 1000 + w * 100 + h * 10 + d;
        }

        static void ViewStrides_Helper2DKernel(Index1D i, ArrayView2D<int, Stride2D.DenseX> v, ArrayView<int> o) => o[i] = ViewStrides_Helper2D(v, i);
        static void ViewStrides_Helper3DKernel(Index1D i, ArrayView3D<int, Stride3D.General> v, ArrayView<int> o) => o[i] = ViewStrides_Helper3D(v, i);

        /// <summary>A 2D and a 3D view handed on to a function that is not inlined.</summary>
        [TestMethod]
        public async Task ViewStrides_InAHelper() => await RunTest(async accelerator =>
        {
            using var b = ViewStrides_Buffer(accelerator);
            var stride2 = new Stride2D.DenseX(13);
            var view2 = new ArrayView2D<int, Stride2D.DenseX>(b.View.SubView(70, stride2.ComputeBufferLength(new Index2D(9, 5))).BaseView, new Index2D(9, 5), stride2);
            using var o2 = accelerator.Allocate1D<int>(46);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView2D<int, Stride2D.DenseX>, ArrayView<int>>(ViewStrides_Helper2DKernel)(46, view2, o2.View.BaseView);
            await ViewStrides_Expect($"2D on {BackendName}", o2, 45, i => 70 + i % 9 + i / 9 * 13, (int)view2.Length * 100 + 95);

            var stride3 = new Stride3D.General(new Index3D(2, 16, 90));
            var view3 = new ArrayView3D<int, Stride3D.General>(b.View.SubView(70, stride3.ComputeBufferLength(new Index3D(7, 5, 3))).BaseView, new Index3D(7, 5, 3), stride3);
            using var o3 = accelerator.Allocate1D<int>(106);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView3D<int, Stride3D.General>, ArrayView<int>>(ViewStrides_Helper3DKernel)(106, view3, o3.View.BaseView);
            await ViewStrides_Expect($"3D on {BackendName}", o3, 105, i => 70 + i % 7 * 2 + i / 7 % 5 * 16 + i / 35 * 90, (int)view3.Length * 1000 + 753);
        });
    }
}
