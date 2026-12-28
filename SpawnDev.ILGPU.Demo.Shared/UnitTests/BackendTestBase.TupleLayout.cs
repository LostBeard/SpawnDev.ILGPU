using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The runtime chooses the layout of value tuples: it sorts the fields and aligns nested tuples to 8 bytes, (11, (12, 13)) is 11, a gap, 12, 13. A kernel has to read and write the same places.
    public abstract partial class BackendTestBase
    {
        public struct TupleHolder { public int A; public (int X, int Y) T; public short S; public (byte B, int I) U; }

        static (int, (int, int)) TupleNested(int i) => (i + 11, (i + 12, i + 13));
        static (byte, int, short) TupleSorted(int i) => ((byte)(i + 200), i + 100000, (short)(i - 300));
        static TupleHolder TupleHeld(int i) => new() { A = i + 1, T = (i + 2, i + 3), S = (short)(i - 4), U = ((byte)(i + 210), i + 5) };

        static void TupleNestedKernel(Index1D i, ArrayView<(int, (int, int))> t, ArrayView<int> o)
        {
            var x = t[i]; o[i] = x.Item1 + 1000 * x.Item2.Item1 + 1000000 * x.Item2.Item2; t[i] = (x.Item1 + 1, (x.Item2.Item1 + 2, x.Item2.Item2 + 3));
        }

        static void TupleSortedKernel(Index1D i, ArrayView<(byte, int, short)> t, ArrayView<int> o)
        {
            var x = t[i]; o[i] = x.Item1 + 1000 * x.Item2 + 7 * x.Item3; t[i] = ((byte)(x.Item1 + 1), x.Item2 + 2, (short)(x.Item3 + 3));
        }

        static void TupleHolderKernel(Index1D i, ArrayView<TupleHolder> t, ArrayView<int> o)
        {
            var x = t[i]; o[i] = x.A + 10 * x.T.X + 100 * x.T.Y + 1000 * x.S + 10000 * x.U.B + 100000 * x.U.I; x.T.Y += 7; x.U.I += 8; t[i] = x;
        }

        static async Task TupleCheck<T>(Accelerator accelerator, string name, T[] values, Action<Index1D, ArrayView<T>, ArrayView<int>> kernel) where T : unmanaged
        {
            using var t = accelerator.Allocate1D(values); using var o = accelerator.Allocate1D<int>(values.Length);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(values.Length, t.View, o.View); await accelerator.SynchronizeAsync();
            var got = await t.CopyToHostAsync<T>(); var sums = await o.CopyToHostAsync<int>();
            var wantValues = (T[])values.Clone(); var wantSums = new int[values.Length];
            for (int i = 0; i < values.Length; i++) TupleHost(i, wantValues, wantSums);
            for (int i = 0; i < values.Length; i++)
            {
                if (sums[i] != wantSums[i]) throw new Exception($"{name}: item {i} read {sums[i]}, expected {wantSums[i]}");
                if (!got[i].Equals(wantValues[i])) throw new Exception($"{name}: item {i} wrote {got[i]}, expected {wantValues[i]}");
            }
        }

        static void TupleHost<T>(int i, T[] values, int[] sums)
        {
            if (values is (int, (int, int))[] a) { var x = a[i]; sums[i] = x.Item1 + 1000 * x.Item2.Item1 + 1000000 * x.Item2.Item2; a[i] = (x.Item1 + 1, (x.Item2.Item1 + 2, x.Item2.Item2 + 3)); }
            else if (values is (byte, int, short)[] b) { var x = b[i]; sums[i] = x.Item1 + 1000 * x.Item2 + 7 * x.Item3; b[i] = ((byte)(x.Item1 + 1), x.Item2 + 2, (short)(x.Item3 + 3)); }
            else if (values is TupleHolder[] c) { var x = c[i]; sums[i] = x.A + 10 * x.T.X + 100 * x.T.Y + 1000 * x.S + 10000 * x.U.B + 100000 * x.U.I; x.T.Y += 7; x.U.I += 8; c[i] = x; }
            else throw new Exception("no such type");
        }

        [TestMethod]
        public async Task Tuples_NestedInBuffers() => await RunTest(async accelerator => await TupleCheck(accelerator, "(int, (int, int))", Enumerable.Range(0, 30).Select(TupleNested).ToArray(), TupleNestedKernel));

        [TestMethod]
        public async Task Tuples_SortedInBuffers() => await RunTest(async accelerator => await TupleCheck(accelerator, "(byte, int, short)", Enumerable.Range(0, 30).Select(TupleSorted).ToArray(), TupleSortedKernel));

        [TestMethod]
        public async Task Tuples_InStructuresInBuffers() => await RunTest(async accelerator => await TupleCheck(accelerator, "a structure with tuples", Enumerable.Range(0, 30).Select(TupleHeld).ToArray(), TupleHolderKernel));

        static int TupleParameterField(int k, (byte A, int B, short C) s, int between, (int, (int, int)) n, TupleHolder h, (byte D, long E) l) => k switch
        {
            0 => s.A, 1 => s.B, 2 => s.C, 3 => between, 4 => n.Item1, 5 => n.Item2.Item1, 6 => n.Item2.Item2, 7 => h.A, 8 => h.T.X, 9 => h.T.Y, 10 => h.S, 11 => h.U.B, 12 => h.U.I, 13 => l.D, 14 => (int)l.E, _ => (int)(l.E >> 32),
        };

        static void TupleParameterKernel(Index1D i, ArrayView<int> o, (byte A, int B, short C) s, int between, (int, (int, int)) n, TupleHolder h, (byte D, long E) l) => o[i] = TupleParameterField(i, s, between, n, h, l);

        [TestMethod]
        public async Task Tuples_AsParameters() => await RunEmulatedTest(async accelerator =>
        {
            const int n = 16; using var o = accelerator.Allocate1D<int>(n); var h = TupleHeld(20); (byte, long) l = (201, 0x1_2345_6789L); string wrong = "";
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, (byte, int, short), int, (int, (int, int)), TupleHolder, (byte, long)>(TupleParameterKernel)(n, o.View, TupleSorted(3), 77, TupleNested(5), h, l);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++) { int want = TupleParameterField(i, TupleSorted(3), 77, TupleNested(5), h, l); if (got[i] != want) wrong += $" field {i} is {got[i]}, expected {want};"; }
            if (wrong != "") throw new Exception(wrong);
        });

        public struct SwapPair { public int A; public float B; }

        // two local arrays that change places in a loop: the arrays of the next round are chosen by a phi
        static void SwapLocalArraysKernel(Index1D i, ArrayView<int> o)
        {
            var a = new SwapPair[4]; var b = new SwapPair[4];
            for (int k = 0; k < 4; k++) { a[k] = new SwapPair { A = i + k, B = k }; b[k] = default; }
            for (int round = 0; round < 5; round++)
            {
                for (int k = 0; k < 4; k++) b[k] = new SwapPair { A = a[(k + 1) & 3].A * 3 + round, B = a[k].B + 1f };
                var t = a; a = b; b = t;
            }
            o[i] = a[0].A + 7 * a[1].A + 49 * a[2].A + 343 * a[3].A + (int)a[2].B;
        }

        // the same with arrays that a condition has chosen before the loop
        static void SwapChosenLocalArraysKernel(Index1D i, ArrayView<int> o, int first)
        {
            var a = new SwapPair[4]; var b = new SwapPair[4];
            for (int k = 0; k < 4; k++) { a[k] = new SwapPair { A = i + k, B = k }; b[k] = new SwapPair { A = i - k, B = 2 * k }; }
            var x = i % 7 == first ? b : a; var y = i % 7 == first ? a : b;
            for (int round = 0; round < 5; round++)
            {
                for (int k = 0; k < 4; k++) y[k] = new SwapPair { A = x[(k + 1) & 3].A * 3 + round, B = x[k].B + 1f };
                var t = x; x = y; y = t;
            }
            o[i] = x[0].A + 7 * x[1].A + 49 * x[2].A + 343 * x[3].A + (int)x[2].B;
        }

        /// <summary>Two local arrays that a condition chooses and that change places in a loop. NVIDIA's driver computed this wrong on WebGPU.</summary>
        [TestMethod]
        public async Task LocalArrays_ChosenThenSwappedInALoop() => await RunTest(async accelerator =>
        {
            const int n = 20; using var o = accelerator.Allocate1D<int>(n);
            foreach (int first in new[] { 3, 9 })   // 9: no thread takes the other order
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(SwapChosenLocalArraysKernel)(n, o.View, first); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                {
                    bool other = i % 7 == first;
                    var x = new int[4]; var y = new int[4]; for (int k = 0; k < 4; k++) x[k] = other ? i - k : i + k;
                    for (int round = 0; round < 5; round++) { for (int k = 0; k < 4; k++) y[k] = x[(k + 1) & 3] * 3 + round; (x, y) = (y, x); }
                    int want = x[0] + 7 * x[1] + 49 * x[2] + 343 * x[3] + (other ? 9 : 7);
                    if (got[i] != want) throw new Exception($"item {i}, first {first}: {got[i]}, expected {want}");
                }
            }
        });

        // a flag turns in the loop and says which array is read and which is written
        static void TurnLocalArraysKernel(Index1D i, ArrayView<int> o, int rounds)
        {
            var a = new int[4]; var b = new int[4]; bool turned = false;
            for (int k = 0; k < 4; k++) { a[k] = i + k; b[k] = k * i; }
            for (int round = 0; round < rounds; round++)
            {
                var x = turned ? b : a; var y = turned ? a : b;
                for (int k = 0; k < 4; k++) y[k] = x[(k + 1) & 3] * 3 + round;
                turned = !turned;
            }
            var last = turned ? b : a;
            o[i] = last[0] + 7 * last[1] + 49 * last[2] + 343 * last[3];
        }

        // the same with the two halves of one array
        static void TurnHalvesKernel(Index1D i, ArrayView<int> o, int rounds)
        {
            var a = LocalMemory.Allocate1D<int>(8); int from = 0, to = 4;
            if (rounds > 100 + i) { from = 4; to = 0; }
            for (int k = 0; k < 4; k++) { a[from + k] = i + k; a[to + k] = k * i; }
            for (int round = 0; round < rounds; round++)
            {
                for (int k = 0; k < 4; k++) a[to + k] = a[from + ((k + 1) & 3)] * 3 + round;
                (from, to) = (to, from);
            }
            o[i] = a[from] + 7 * a[from + 1] + 49 * a[from + 2] + 343 * a[from + 3];
        }

        static async Task LocalDoubleBuffer(Accelerator accelerator, Action<Index1D, ArrayView<int>, int> kernel)
        {
            const int n = 20; using var o = accelerator.Allocate1D<int>(n); var launch = accelerator.LoadAutoGroupedStreamKernel(kernel);
            foreach (int rounds in new[] { 5, 4, 0 })
            {
                launch(n, o.View, rounds); await accelerator.SynchronizeAsync(); var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                {
                    var x = new int[4]; var y = new int[4]; for (int k = 0; k < 4; k++) x[k] = i + k;
                    for (int round = 0; round < rounds; round++) { for (int k = 0; k < 4; k++) y[k] = x[(k + 1) & 3] * 3 + round; (x, y) = (y, x); }
                    int want = x[0] + 7 * x[1] + 49 * x[2] + 343 * x[3];
                    if (got[i] != want) throw new Exception($"item {i}, {rounds} rounds: {got[i]}, expected {want}");
                }
            }
        }

        /// <summary>Two local arrays, a flag that turns in the loop chooses which one is read. NVIDIA's driver gets such loops wrong on WebGPU.</summary>
        [TestMethod]
        public async Task LocalArrays_TurnedByAFlag() => await RunTest(async accelerator => await LocalDoubleBuffer(accelerator, TurnLocalArraysKernel));

        /// <summary>Two halves of one local array that change places in a loop, in an order that a condition chooses.</summary>
        [TestMethod]
        public async Task LocalArrays_TwoHalvesSwapped() => await RunTest(async accelerator => await LocalDoubleBuffer(accelerator, TurnHalvesKernel));

        // c ? a : b, a chosen array chosen again, the length, an element whose address is chosen as well
        static void ChooseLocalArraysKernel(Index1D i, ArrayView<int> o)
        {
            var a = new int[5]; var b = new int[5]; var c = new int[5];
            for (int k = 0; k < 5; k++) { a[k] = i + k; b[k] = 100 * i + k; c[k] = -k; }
            var x = i % 2 == 0 ? a : b; var y = i % 3 == 0 ? x : c;
            y[1] += 1000; x[i % 5] *= 2;
            ref int e = ref (i > 7 ? ref y[2] : ref x[3]); e -= 7;
            int sum = y.Length * 100000;
            for (int k = 0; k < y.Length; k++) sum += (k + 1) * (a[k] + 2 * b[k] + 3 * c[k]);
            o[i] = sum;
        }

        /// <summary>Arrays of the kernel that are chosen with a condition, in several steps.</summary>
        [TestMethod]
        public async Task LocalArrays_ChosenByACondition() => await RunTest(async accelerator =>
        {
            const int n = 20; using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(ChooseLocalArraysKernel)(n, o.View); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int[] a = new int[5], b = new int[5], c = new int[5];
                for (int k = 0; k < 5; k++) { a[k] = i + k; b[k] = 100 * i + k; c[k] = -k; }
                var x = i % 2 == 0 ? a : b; var y = i % 3 == 0 ? x : c;
                y[1] += 1000; x[i % 5] *= 2; if (i > 7) y[2] -= 7; else x[3] -= 7;
                int want = 500000; for (int k = 0; k < 5; k++) want += (k + 1) * (a[k] + 2 * b[k] + 3 * c[k]);
                if (got[i] != want) throw new Exception($"item {i}: {got[i]}, expected {want}");
            }
        });

        [TestMethod]
        public async Task LocalArrays_SwappedInALoop() => await RunTest(async accelerator =>
        {
            const int n = 20; using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(SwapLocalArraysKernel)(n, o.View); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                var a = new int[4]; var b = new int[4]; for (int k = 0; k < 4; k++) a[k] = i + k;
                for (int round = 0; round < 5; round++) { for (int k = 0; k < 4; k++) b[k] = a[(k + 1) & 3] * 3 + round; (a, b) = (b, a); }
                int want = a[0] + 7 * a[1] + 49 * a[2] + 343 * a[3] + 7;
                if (got[i] != want) throw new Exception($"item {i}: {got[i]}, expected {want}");
            }
        });
    }
}
