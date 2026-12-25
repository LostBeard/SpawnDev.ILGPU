using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Arrays inside of structures: fixed buffers (fixed int V[4]) and inline arrays ([InlineArray(4)], and what C# makes of Span<int> a = [x, y, z]). Each item computes one number; the expected
    // value comes from the same method run by .NET.
    public abstract partial class BackendTestBase
    {
        public unsafe struct FixedInts { public short S; public fixed int V[4]; public int C; public fixed byte B[6]; public short T; }
        public unsafe struct FixedLongs { public fixed long V[3]; public fixed float F[5]; public fixed double D[2]; }
        [InlineArray(4)] public struct Four { public int Element; }
        [InlineArray(3)] public struct ThreePairs { public ArrayPair Element; }
        public struct ArrayPair { public int A; public float B; }
        [InlineArray(2)] public struct TwoTuples { public (byte A, int B) Element; }
        public struct HoldsArrays { public byte X; public Four Numbers; public float Y; public ThreePairs Pairs; public FixedInts Fixed; }

        async Task CheckArraysInStructures(Accelerator accelerator, string name, Func<int, int> body, Action<Index1D, ArrayView<int>> kernel, int n = 24)
        {
            using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(n, o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync();
            for (int i = 0; i < n; i++) { int want = body(i); if (got[i] != want) throw new Exception($"{name}, item {i}: {got[i]} instead of {want}"); }
        }

        static unsafe int FixedIndex(int v)
        {
            var x = new FixedInts { S = (short)v, C = 5, T = 9 };
            for (int i = 0; i < 4; i++) x.V[i] = i * v + 3;
            for (int i = 0; i < 6; i++) x.B[i] = (byte)(v * 31 + i * 57);
            x.V[v % 4] += 1000;
            int sum = x.S + 10 * x.C + 100 * x.T;
            for (int i = 1; i <= 4; i++) sum = sum * 3 + x.V[i - 1];
            for (int i = 5; i >= 0; i--) sum = sum * 5 + x.B[i];
            return sum + x.V[2] + x.B[1];
        }
        static unsafe int FixedCopies(int v)
        {
            var x = new FixedInts { S = 7, C = v };
            for (int i = 0; i < 4; i++) x.V[i] = v - i;
            var y = x; y.V[(v + 1) % 4] = 77; y.S = 1;
            var z = v % 3 == 0 ? x : y;
            return FixedSum(z) * 1000 + FixedSum(x) + FixedSumOf(ref y) * 7;
        }
        static unsafe int FixedSum(FixedInts x) { int s = x.S + x.C; for (int i = 0; i < 4; i++) s += x.V[i] * (i + 1); return s; }
        static unsafe int FixedSumOf(ref FixedInts x) { int s = x.S; for (int i = 0; i < 4; i++) { s += x.V[i] * (i + 2); x.V[i]++; } return s + x.V[3]; }
        static unsafe int FixedPointers(int v)
        {
            var x = new FixedLongs();
            long* p = x.V;
            for (int i = 0; i < 3; i++) *p++ = v * (1L << 33) + i;
            float* f = x.F;
            for (int i = 0; i < 5; i++) f[i] = i * 0.5f + v;
            x.D[v & 1] = 2.5; x.D[(v & 1) ^ 1] = v;
            int k = v % 3;
            return (int)(x.V[k] >> 33) + (int)x.V[k] * 100 + (int)(x.F[v % 5] * 2) * 1000 + (int)(x.D[0] * 2) * 7 + (int)(x.D[1] * 4);
        }

        /// <summary>fixed int V[4] in a local structure, with an index, through pointers, and in copies of the structure.</summary>
        [TestMethod]
        public async Task ArraysInStructures_FixedBuffers() => await RunTest(async accelerator =>
        {
            await CheckArraysInStructures(accelerator, "index", FixedIndex, static (i, o) => o[i] = FixedIndex(i));
            await CheckArraysInStructures(accelerator, "copies", FixedCopies, static (i, o) => o[i] = FixedCopies(i));
            await CheckArraysInStructures(accelerator, "pointers", FixedPointers, static (i, o) => o[i] = FixedPointers(i));
        });

        static int InlineIndex(int v)
        {
            var a = new Four();
            for (int i = 0; i < 4; i++) a[i] = i * v + 1;
            a[v % 4] += 100; a[3]++;
            var b = a; b[(v + 2) % 4] = -5;
            int sum = a[v % 4] * 1000 + a[0];
            foreach (int x in b) sum = sum * 3 + x;
            foreach (ref int x in a[1..3]) x *= 2;
            for (int i = 0; i < 4; i++) sum = sum * 5 + a[i];
            return sum + a[^1];
        }
        static int InlineStructures(int v)
        {
            var a = new ThreePairs(); var t = new TwoTuples();
            for (int i = 0; i < 3; i++) a[i] = new ArrayPair { A = i + v, B = i * 0.5f };
            a[v % 3].A = 50; a[(v + 1) % 3].B += v;
            var p = a[v % 3];
            t[v & 1] = ((byte)(v * 40), v - 9); t[(v & 1) ^ 1].B = 33;
            int sum = p.A * 100 + (int)(p.B * 2);
            for (int i = 0; i < 3; i++) sum = sum * 3 + a[i].A + (int)(a[i].B * 4);
            return sum + t[0].A + t[0].B * 3 + t[1].A * 5 + t[1].B * 7;
        }
        static unsafe int InlineNested(int v)
        {
            var h = new HoldsArrays { X = (byte)v, Y = v * 0.25f };
            for (int i = 0; i < 4; i++) { h.Numbers[i] = v + i; h.Fixed.V[i] = v * i; }
            h.Pairs[v % 3].A = 8; h.Pairs[2].B = 1.5f; h.Fixed.B[v % 6] = 200;
            var copy = h; h.Numbers[v % 4] = 0; var numbers = copy.Numbers;
            int sum = h.X + (int)(h.Y * 4) + h.Pairs[0].A + h.Pairs[1].A * 2 + h.Pairs[2].A * 3 + (int)(h.Pairs[v % 3].B * 2);
            for (int i = 0; i < 4; i++) sum = sum * 3 + h.Numbers[i] + copy.Numbers[i] * 2 + numbers[i] + copy.Fixed.V[i];
            for (int i = 0; i < 6; i++) sum = sum * 3 + copy.Fixed.B[i];
            return sum;
        }

        /// <summary>[InlineArray] structures: elements, foreach, ranges, copies, structures and tuples as elements, and inline arrays in structures.</summary>
        [TestMethod]
        public async Task ArraysInStructures_InlineArrays() => await RunTest(async accelerator =>
        {
            await CheckArraysInStructures(accelerator, "index", InlineIndex, static (i, o) => o[i] = InlineIndex(i));
            await CheckArraysInStructures(accelerator, "structures", InlineStructures, static (i, o) => o[i] = InlineStructures(i));
            await CheckArraysInStructures(accelerator, "nested", InlineNested, static (i, o) => o[i] = InlineNested(i));
        });

        static int SumAll(params ReadOnlySpan<int> values) { int s = 0; for (int i = 0; i < values.Length; i++) s = s * 7 + values[i]; return s; }
        static int CollectionExpressions(int v)
        {
            Span<int> a = [v, 2, v * 3];
            a[v % 3] += 10;
            ReadOnlySpan<float> f = [v, 0.5f];
            Span<long> w = [v + (1L << 33), 1, 2, 3];
            w[v % 4]++;
            int s = 0; foreach (int x in a) s = s * 3 + x;
            return s + SumAll(v, 4, v + 1) + SumAll(v) * 2 + (int)(f[v % 2] * 2) + (int)w[v % 4] * 5 + (int)(w[0] >> 33);
        }

        /// <summary>Span&lt;int&gt; a = [x, y, z], and a params span: C# makes an inline array of the values.</summary>
        [TestMethod]
        public async Task ArraysInStructures_CollectionExpressions() => await RunTest(async accelerator =>
            await CheckArraysInStructures(accelerator, "collections", CollectionExpressions, static (i, o) => o[i] = CollectionExpressions(i)));

        static unsafe HoldsArrays ArraysValue(int v)
        {
            var h = new HoldsArrays { X = (byte)(v + 1), Y = v * 0.5f };
            for (int i = 0; i < 4; i++) { h.Numbers[i] = v * 10 + i; h.Fixed.V[i] = v - i; }
            for (int i = 0; i < 3; i++) h.Pairs[i] = new ArrayPair { A = v + i * 100, B = i + 0.5f };
            for (int i = 0; i < 6; i++) h.Fixed.B[i] = (byte)(v + i);
            h.Fixed.S = 3; h.Fixed.C = -v; h.Fixed.T = (short)(v * 2);
            return h;
        }
        static readonly HoldsArrays ArraysStatic = ArraysValue(4);
        static unsafe int ArraysNumber(HoldsArrays h, int v)
        {
            int s = h.X + (int)(h.Y * 2) + h.Fixed.S * 3 + h.Fixed.C * 5 + h.Fixed.T * 7;
            for (int i = 0; i < 4; i++) s = s * 3 + h.Numbers[i] + h.Fixed.V[(i + v) & 3];
            for (int i = 0; i < 3; i++) s = s * 3 + h.Pairs[i].A + (int)(h.Pairs[i].B * 2);
            for (int i = 0; i < 6; i++) s = s * 3 + h.Fixed.B[i];
            return s;
        }
        static void ArraysAsArgumentKernel(Index1D i, ArrayView<int> o, HoldsArrays argument, Four four, byte last) => o[i] = ArraysNumber(argument, i) + ArraysNumber(ArraysStatic, i) * 3 + four[i.X & 3] * 11 + last;
        static void ArraysInBufferKernel(Index1D i, ArrayView<HoldsArrays> input, ArrayView<int> o) { var h = input[i]; o[i] = ArraysNumber(h, i) + input[i].Numbers[2] + input[i].Pairs[1].A; }
        static unsafe void ArraysToBufferKernel(Index1D i, ArrayView<HoldsArrays> data)
        {
            var h = data[i];
            h.Numbers[i.X & 3] = 1; h.Fixed.V[(i.X + 1) & 3] = 2; h.Pairs[i.X % 3].A = 3; h.Fixed.B[i.X % 6] = 4;
            data[i] = h;
        }

        /// <summary>Structures with arrays as a kernel argument, as a static readonly value, and as elements of a buffer.</summary>
        [TestMethod]
        public async Task ArraysInStructures_ArgumentsAndBuffers() => await RunTest(async accelerator =>
        {
            const int n = 24; string wrong = "";
            using var o = accelerator.Allocate1D<int>(n);
            var argument = ArraysValue(9); var four = new Four(); for (int i = 0; i < 4; i++) four[i] = i * i + 2;
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, HoldsArrays, Four, byte>(ArraysAsArgumentKernel)(n, o.View, argument, four, 201);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync();
            for (int i = 0; i < n; i++) { int want = ArraysNumber(argument, i) + ArraysNumber(ArraysStatic, i) * 3 + four[i & 3] * 11 + 201; if (got[i] != want) { wrong += $" argument, item {i}: {got[i]} instead of {want};"; break; } }

            var values = Enumerable.Range(0, n).Select(ArraysValue).ToArray();
            using var d = accelerator.Allocate1D(values);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<HoldsArrays>, ArrayView<int>>(ArraysInBufferKernel)(n, d.View, o.View);
            await accelerator.SynchronizeAsync();
            got = await o.CopyToHostAsync();
            for (int i = 0; i < n; i++) { int want = ArraysNumber(values[i], i) + values[i].Numbers[2] + values[i].Pairs[1].A; if (got[i] != want) { wrong += $" buffer, item {i}: {got[i]} instead of {want};"; break; } }

            // WebGL writes at most four numbers for an item
            if (accelerator.AcceleratorType != AcceleratorType.WebGL)
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<HoldsArrays>>(ArraysToBufferKernel)(n, d.View);
                await accelerator.SynchronizeAsync();
                var back = await d.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                {
                    var h = values[i]; ArraysChange(ref h, i);
                    if (ArraysNumber(back[i], 0) != ArraysNumber(h, 0)) { wrong += $" written buffer, item {i}: {ArraysNumber(back[i], 0)} instead of {ArraysNumber(h, 0)};"; break; }
                }
            }
            if (wrong != "") throw new Exception(wrong);
        });
        static HoldsArrays s_arraysStored = ArraysValue(6);
        static int ArraysStoredKernel(int i) => ArraysNumber(s_arraysStored, i);

        /// <summary>A stored shader is stale when any element of an array in a static structure has changed.</summary>
        [TestMethod]
        public async Task ArraysInStructures_StoredShaders() => await RunTest(async accelerator =>
        {
            var method = ((Func<int, int>)ArraysStoredKernel).Method;
            string Stamp() => SpawnDev.ILGPU.CodeGen.KernelSourceStamps.TryCompute(method, out var values) != null && values != null ? values : throw new Exception("no stamp: " + SpawnDev.ILGPU.CodeGen.KernelSourceStamps.LastFailure);
            string before = Stamp();
            if (Stamp() != before) throw new Exception("two stamps of the same values differ");
            foreach (var (name, change) in new (string, Action)[]
            {
                ("the last element of an inline array", () => s_arraysStored.Numbers[3]++),
                ("a field of a structure in an inline array", () => s_arraysStored.Pairs[1].B++),
                ("the last element of a fixed buffer", ArraysChangeStored),
            })
            {
                change();
                string after = Stamp();
                if (after == before) throw new Exception($"{name} has changed, and the stamp has not");
                before = after;
            }
            await Task.CompletedTask;
        });
        static unsafe void ArraysChangeStored() => s_arraysStored.Fixed.B[5]++;

        static unsafe void ArraysIndexInBufferKernel(Index1D i, ArrayView<HoldsArrays> data, ArrayView<int> o)
        {
            data[i].Numbers[i.X & 3] += 5;
            o[i] = data[i].Numbers[i.X & 3] + data[i].Fixed.V[(i.X + 1) & 3] * 100;
        }

        /// <summary>An index that is not a constant, into an array of a structure in a buffer: WebGPU and WebGL refuse it.</summary>
        [TestMethod]
        public async Task ArraysInStructures_IndexInABuffer() => await RunTest(async accelerator =>
            await ChosenViewRunOrRefused(accelerator, accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL, async () =>
            {
                const int n = 24; var values = Enumerable.Range(0, n).Select(ArraysValue).ToArray();
                using var d = accelerator.Allocate1D(values); using var o = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<HoldsArrays>, ArrayView<int>>(ArraysIndexInBufferKernel)(n, d.View, o.View);
                await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync(); var back = await d.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                {
                    int number = i * 10 + (i & 3) + 5, want = number + (i - ((i + 1) & 3)) * 100;
                    if (got[i] != want || back[i].Numbers[i & 3] != number) throw new Exception($"item {i}: {got[i]} instead of {want}, {back[i].Numbers[i & 3]} instead of {number} in the buffer");
                }
            }));

        static unsafe void ArraysChange(ref HoldsArrays h, int i) { h.Numbers[i & 3] = 1; h.Fixed.V[(i + 1) & 3] = 2; h.Pairs[i % 3].A = 3; h.Fixed.B[i % 6] = 4; }
    }
}
