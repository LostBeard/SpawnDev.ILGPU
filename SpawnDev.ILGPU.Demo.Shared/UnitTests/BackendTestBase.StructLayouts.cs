using System.Runtime.CompilerServices;
using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Structures whose layout the program sets itself. A size with room behind the fields is kept. A packing that moves fields away from their natural places cannot be read by a kernel (it read other bytes, without any
    // error): such a buffer is refused.
    public abstract partial class BackendTestBase
    {
        [StructLayout(LayoutKind.Sequential, Size = 16)] public struct LayoutSized { public int A; public short B; }
        public struct LayoutOuter { public short S; public LayoutSized In; public int C; }
        [StructLayout(LayoutKind.Sequential, Pack = 1)] public struct LayoutPacked { public byte A; public int B; public short C; }
        [StructLayout(LayoutKind.Sequential, Pack = 4)] public struct LayoutPacked4 { public int A; public long B; }
        public struct LayoutHoldsPacked { public LayoutPacked P; public int I; }
        [StructLayout(LayoutKind.Sequential, Pack = 1)] public struct LayoutPackedAnyway { public int A; public short B; public byte C, D; }     // the natural layout as well

        static void LayoutSizedKernel(Index1D i, ArrayView<LayoutOuter> v, ArrayView<int> o) { var x = v[i]; o[i] = x.S + 100 * x.In.A + 10000 * x.In.B + 1000000 * x.C; x.In.B += 1; x.C += 2; v[i] = x; }
        static void LayoutPackedAnywayKernel(Index1D i, ArrayView<LayoutPackedAnyway> v, ArrayView<int> o) { var x = v[i]; o[i] = x.A + 100 * x.B + 10000 * x.C + 1000000 * x.D; x.C += 1; x.D += 2; v[i] = x; }

        static LayoutOuter MakeOuter(LayoutSized inner, int k) => new LayoutOuter { S = (short)k, In = inner, C = k * 3 };
        static void LayoutNestedValuesKernel(Index1D i, ArrayView<LayoutOuter> v, ArrayView<LayoutSized> s, ArrayView<int> o)
        {
            var x = v[i];
            var inner = MakeOuter(x.In, i).In; inner.A += 5; s[i] = inner;
            var y = MakeOuter(inner, i + 1); y.In.B *= 2; v[i] = y;
            o[i] = MakeOuter(x.In, i).In.B + 100 * Interop.OffsetOf<LayoutOuter>(nameof(LayoutOuter.C));
        }

        /// <summary>A nested structure with room behind its fields, copied as a value; the offset of a field behind it.</summary>
        [TestMethod]
        public async Task Structures_WithASize_NestedAsValues() => await RunTest(async accelerator =>
        {
            const int n = 9;
            var a = Enumerable.Range(0, n).Select(i => new LayoutOuter { S = (short)(i + 1), In = new LayoutSized { A = i + 2, B = (short)(i - 3) }, C = i + 4 }).ToArray();
            using var v = accelerator.Allocate1D(a); using var s = accelerator.Allocate1D<LayoutSized>(n); using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<LayoutOuter>, ArrayView<LayoutSized>, ArrayView<int>>(LayoutNestedValuesKernel)(n, v.View, s.View, o.View);
            await accelerator.SynchronizeAsync();
            var gv = await v.CopyToHostAsync<LayoutOuter>(); var gs = await s.CopyToHostAsync<LayoutSized>(); var go = await o.CopyToHostAsync<int>();
            int offset = (int)System.Runtime.InteropServices.Marshal.OffsetOf<LayoutOuter>(nameof(LayoutOuter.C));
            for (int i = 0; i < n; i++)
            {
                if (gs[i].A != i + 7 || gs[i].B != i - 3) throw new Exception($"inner {i}: {gs[i].A}, {gs[i].B}, expected {i + 7}, {i - 3}");
                if (gv[i].S != i + 1 || gv[i].In.A != i + 7 || gv[i].In.B != 2 * (i - 3) || gv[i].C != 3 * (i + 1))
                    throw new Exception($"outer {i}: {gv[i].S}, {gv[i].In.A}, {gv[i].In.B}, {gv[i].C}, expected {i + 1}, {i + 7}, {2 * (i - 3)}, {3 * (i + 1)}");
                if (go[i] != i - 3 + 100 * offset) throw new Exception($"value {i}: {go[i]}, expected {i - 3 + 100 * offset}");
            }
        });

        public unsafe struct LayoutBuffer { public short S; public fixed int V[4]; public int C; }
        static unsafe LayoutBuffer MakeBuffer() { var x = new LayoutBuffer { S = 5, C = 6 }; for (int i = 0; i < 4; i++) x.V[i] = 11 * (i + 1); return x; }
        static readonly LayoutOuter LayoutStatic = new LayoutOuter { S = 3, In = new LayoutSized { A = 40, B = -5 }, C = 600 };
        static readonly LayoutBuffer LayoutStaticBuffer = MakeBuffer();
        static readonly TupleHolder LayoutStaticTuples = TupleHeld(7);
        static readonly (byte, (byte, int)) LayoutStaticTuple = (201, (202, 100003));

        static void LayoutStaticKernel(Index1D i, ArrayView<int> o) => o[i] = LayoutStatic.S * (i + 1) + 10 * LayoutStatic.In.A + 1000 * LayoutStatic.In.B + 7 * LayoutStatic.C;
        static void LayoutStaticTupleKernel(Index1D i, ArrayView<int> o)
        {
            var t = LayoutStaticTuples; var u = LayoutStaticTuple;
            o[i] = t.A * (i + 1) + 10 * t.T.X + 100 * t.T.Y + 1000 * t.S + 10000 * t.U.B + 7 * t.U.I + 3 * u.Item1 + 5 * u.Item2.Item1 + 11 * u.Item2.Item2;
        }
        static unsafe void LayoutStaticBufferKernel(Index1D i, ArrayView<int> o) { var x = LayoutStaticBuffer; o[i] = x.S * (i + 1) + 10 * x.V[0] + 100 * x.V[1] + 1000 * x.V[2] + 10000 * x.V[3] + 100000 * x.C; }

        /// <summary>Static readonly structures with a size of their own, with tuples, and with a fixed buffer.</summary>
        [TestMethod]
        public async Task Structures_AsStaticReadonlyValues() => await RunTest(async accelerator =>
        {
            const int n = 5; string wrong = "";
            async Task Check(string name, Action<Index1D, ArrayView<int>> kernel, Func<int, int> want)
            {
                using var o = accelerator.Allocate1D<int>(n); accelerator.LoadAutoGroupedStreamKernel(kernel)(n, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>(); for (int i = 0; i < n; i++) if (got[i] != want(i)) { wrong += $" {name}, item {i}: {got[i]}, expected {want(i)};"; break; }
            }
            await Check("a size of its own", LayoutStaticKernel, i => 3 * (i + 1) + 400 - 5000 + 4200);
            var t = TupleHeld(7);
            await Check("tuples", LayoutStaticTupleKernel, i => t.A * (i + 1) + 10 * t.T.X + 100 * t.T.Y + 1000 * t.S + 10000 * t.U.B + 7 * t.U.I + 3 * 201 + 5 * 202 + 11 * 100003);
            await ChosenViewRunOrRefused(accelerator, accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL,
                () => Check("a fixed buffer", LayoutStaticBufferKernel, i => 5 * (i + 1) + 110 + 2200 + 33000 + 440000 + 600000));
            if (wrong != "") throw new Exception(wrong);
        });

        [StructLayout(LayoutKind.Sequential, Size = 12)] public struct LayoutOne { public int A; }
        public struct LayoutHoldsOne { public short S; public LayoutOne In; public int C; }
        static void LayoutOneKernel(Index1D i, ArrayView<LayoutHoldsOne> v, ArrayView<LayoutOne> s, ArrayView<int> o)
        {
            var x = v[i]; var inner = x.In; s[i] = inner; o[i] = x.S + 100 * inner.A + 10000 * x.C;
            inner.A += 5; x.In = inner; x.C = -x.C; v[i] = x;
        }
        static void LayoutParametersKernel(Index1D i, ArrayView<int> o, LayoutOne one, int a, LayoutHoldsOne holds, LayoutSized sized, int b) =>
            o[i] = i + one.A * 2 + a * 3 + holds.S * 5 + holds.In.A * 7 + holds.C * 11 + sized.A * 13 + sized.B * 17 + b * 19;

        /// <summary>A structure of one field that is larger than the field, as a value inside of another one.</summary>
        [TestMethod]
        public async Task Structures_OneFieldAndASize() => await RunTest(async accelerator =>
        {
            const int n = 7; var a = Enumerable.Range(0, n).Select(i => new LayoutHoldsOne { S = (short)(i + 1), In = new LayoutOne { A = i + 2 }, C = i + 4 }).ToArray();
            using var v = accelerator.Allocate1D(a); using var s = accelerator.Allocate1D<LayoutOne>(n); using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<LayoutHoldsOne>, ArrayView<LayoutOne>, ArrayView<int>>(LayoutOneKernel)(n, v.View, s.View, o.View);
            await accelerator.SynchronizeAsync();
            var gv = await v.CopyToHostAsync<LayoutHoldsOne>(); var gs = await s.CopyToHostAsync<LayoutOne>(); var go = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                if (go[i] != i + 1 + 100 * (i + 2) + 10000 * (i + 4)) throw new Exception($"value {i}: {go[i]}, expected {i + 1 + 100 * (i + 2) + 10000 * (i + 4)}");
                if (gs[i].A != i + 2) throw new Exception($"copy {i}: {gs[i].A}, expected {i + 2}");
                if (gv[i].S != i + 1 || gv[i].In.A != i + 7 || gv[i].C != -(i + 4)) throw new Exception($"changed structure {i}: {gv[i].S}, {gv[i].In.A}, {gv[i].C}, expected {i + 1}, {i + 7}, {-(i + 4)}");
            }
        });

        /// <summary>Structures with unused bytes as parameters of a kernel, between others.</summary>
        [TestMethod]
        public async Task Structures_WithASize_AsParameters() => await RunTest(async accelerator =>
        {
            const int n = 5; using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, LayoutOne, int, LayoutHoldsOne, LayoutSized, int>(LayoutParametersKernel)(n, o.View, new LayoutOne { A = 101 }, 202,
                new LayoutHoldsOne { S = 303, In = new LayoutOne { A = 404 }, C = 505 }, new LayoutSized { A = 606, B = -707 }, 808);
            await accelerator.SynchronizeAsync(); var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int want = i + 101 * 2 + 202 * 3 + 303 * 5 + 404 * 7 + 505 * 11 + 606 * 13 - 707 * 17 + 808 * 19;
                if (got[i] != want) throw new Exception($"item {i}: {got[i]}, expected {want}");
            }
        });

        [TestMethod]
        public async Task Structures_WithASizeOrPacking() => await RunTest(async accelerator =>
        {
            const int n = 9;
            var a = Enumerable.Range(0, n).Select(i => new LayoutOuter { S = (short)(i + 1), In = new LayoutSized { A = i + 2, B = (short)(i + 3) }, C = i + 4 }).ToArray();
            var b = Enumerable.Range(0, n).Select(i => new LayoutPackedAnyway { A = i + 1, B = (short)(i + 2), C = (byte)(i + 3), D = (byte)(i + 4) }).ToArray();
            using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b); using var oa = accelerator.Allocate1D<int>(n); using var ob = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<LayoutOuter>, ArrayView<int>>(LayoutSizedKernel)(n, da.View, oa.View);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<LayoutPackedAnyway>, ArrayView<int>>(LayoutPackedAnywayKernel)(n, db.View, ob.View);
            await accelerator.SynchronizeAsync();
            var ga = await da.CopyToHostAsync<LayoutOuter>(); var gb = await db.CopyToHostAsync<LayoutPackedAnyway>(); var sa = await oa.CopyToHostAsync<int>(); var sb = await ob.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int wantA = i + 1 + 100 * (i + 2) + 10000 * (i + 3) + 1000000 * (i + 4), wantB = wantA;
                if (sa[i] != wantA || ga[i].S != i + 1 || ga[i].In.A != i + 2 || ga[i].In.B != i + 4 || ga[i].C != i + 6) throw new Exception($"structure of size 16, item {i}: read {sa[i]}, expected {wantA}; written {ga[i].S}, {ga[i].In.A}, {ga[i].In.B}, {ga[i].C}");
                if (sb[i] != wantB || gb[i].A != i + 1 || gb[i].B != i + 2 || gb[i].C != i + 4 || gb[i].D != i + 6) throw new Exception($"packed, but nothing moved, item {i}: read {sb[i]}, expected {wantB}; written {gb[i].A}, {gb[i].B}, {gb[i].C}, {gb[i].D}");
            }
            void Refused<T>() where T : unmanaged
            {
                try { using var buffer = accelerator.Allocate1D<T>(4); } catch (NotSupportedException) { return; }
                throw new Exception($"a buffer of {typeof(T).Name} was not refused");
            }
            Refused<LayoutPacked>(); Refused<LayoutPacked4>(); Refused<LayoutHoldsPacked>();
        });

        // A structure is a value: changing a copy, or a parameter, must not change what it was made from. (On Wasm a structure in memory is changed in place.)
        public struct ValueFields { public int A, B; public long C; public float D; }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int ChangeAParameter(ValueFields s, int by) { s.A += by; s.C = s.A * 2L; s.D = by; return s.A + s.B + (int)s.C + (int)s.D; }
        [MethodImpl(MethodImplOptions.NoInlining)]
        static ValueFields ChangeAndReturn(ValueFields s, int by) { s.B -= by; s.D += 1; return s; }

        static void ValuesKernel(Index1D i, ArrayView<ValueFields> v, ArrayView<int> o)
        {
            var a = v[i]; var b = a; b.A = 100 + i.X; b.C += a.A;
            int calls = ChangeAParameter(a, 7) + 3 * ChangeAParameter(b, i.X);
            var c = ChangeAndReturn(b, 5); var old = c; int sum = 0;
            for (int k = 0; k < i.X + 2; k++) { old = c; c = ChangeAndReturn(c, k); c.A += k; sum += old.A * 2 + c.A + old.B; }
            o[i] = calls + 5 * (a.A + a.B + (int)a.C + (int)a.D) + 11 * (b.A + b.B + (int)b.C + (int)b.D) + 13 * (c.A - old.A + c.B) + sum;
        }

        [TestMethod]
        public async Task Structures_AreValues_OldOnesStay() => await RunTest(async accelerator =>
        {
            const int n = 20; var start = Enumerable.Range(0, n).Select(k => new ValueFields { A = k * 3 + 1, B = -k, C = k * 1000L, D = k * 0.5f }).ToArray();
            using var bv = accelerator.Allocate1D(start); using var bo = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ValueFields>, ArrayView<int>>(ValuesKernel)(n, bv.View, bo.View); await accelerator.SynchronizeAsync();
            var got = await bo.CopyToHostAsync<int>(); var after = await bv.CopyToHostAsync<ValueFields>();
            var want = new int[n];
            for (int i = 0; i < n; i++)
            {
                var a = start[i]; var b = a; b.A = 100 + i; b.C += a.A; int calls = ChangeAParameter(a, 7) + 3 * ChangeAParameter(b, i);
                var c = ChangeAndReturn(b, 5); var old = c; int sum = 0;
                for (int k = 0; k < i + 2; k++) { old = c; c = ChangeAndReturn(c, k); c.A += k; sum += old.A * 2 + c.A + old.B; }
                want[i] = calls + 5 * (a.A + a.B + (int)a.C + (int)a.D) + 11 * (b.A + b.B + (int)b.C + (int)b.D) + 13 * (c.A - old.A + c.B) + sum;
            }
            for (int i = 0; i < n; i++)
            {
                if (got[i] != want[i]) throw new Exception($"thread {i} has {got[i]}, expected {want[i]}");
                if (after[i].A != start[i].A || after[i].B != start[i].B || after[i].C != start[i].C || after[i].D != start[i].D) throw new Exception($"the kernel changed element {i} of a buffer it only reads");
            }
        });
    }
}
