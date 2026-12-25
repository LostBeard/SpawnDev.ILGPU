using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Constant elements in a span: ReadOnlySpan<int> t = [2, 3, 5]. .NET points such a span at the memory of the assembly, which a kernel cannot read: it gets an array of its own.
    // The same data stands behind stackalloc int[] { 1, 2, 3 } (a copy of bytes). Expected values: the same function in .NET.
    public abstract partial class BackendTestBase
    {
        public enum SpanColor { Red = 7, Green = -20, Blue = 1 << 20 }
        public enum SpanSmall : byte { A = 3, B = 200 }

        static ReadOnlySpan<int> SpanPrimes => [2, 3, 5, 7, 11, 13];
        static ReadOnlySpan<byte> SpanBytes => [9, 255, 0, 17];
        static ReadOnlySpan<int> SpanLarge => [
            71, 13, 95, 2, 46, 88, 31, 5, 60, 17, 99, 24, 73, 8, 52, 66, 39, 91, 14, 27, 80, 3, 58, 42, 69, 11, 97, 35, 76, 20, 49, 84, 1, 63, 28,
            93, 55, 9, 37, 78, 22, 65, 48, 86, 15, 30, 92, 4, 57, 71, 19, 83, 40, 26, 68, 7, 94, 33, 50, 79, 12, 61, 98, 45, 21, 87, 36, 74, 6, 53];

        static int SpanTables(int v)
        {
            ReadOnlySpan<int> a = [3, 1, -4, 1, 5]; ReadOnlySpan<float> b = [0.5f, -1.25f, 3000000, 7]; ReadOnlySpan<uint> c = [1, 4000000000]; ReadOnlySpan<SpanColor> d = [SpanColor.Red, SpanColor.Green, SpanColor.Blue];
            return a[v % 5] + (int)(b[v % 4] * 4) * 10 + (int)(c[v % 2] >> 3) + (int)d[v % 3] * 5 + a.Length + b.Length;
        }

        static int SpanSmallTables(int v)
        {
            ReadOnlySpan<byte> a = "hello"u8; ReadOnlySpan<byte> b = [1, 200, 3]; ReadOnlySpan<sbyte> c = [-1, 2, -128]; ReadOnlySpan<bool> d = [true, false, true, true]; ReadOnlySpan<char> e = ['a', 'z', '\u20AC'];
            ReadOnlySpan<short> f = [-5, 6, 30000]; ReadOnlySpan<ushort> g = [65535, 2]; ReadOnlySpan<SpanSmall> h = [SpanSmall.A, SpanSmall.B];
            return a[v % 5] + b[v % 3] * 3 + c[v % 3] * 5 + (d[v % 4] ? 1000 : 0) + e[v % 3] * 7 + f[v % 3] * 11 + g[v % 2] * 13 + (int)h[v % 2] * 17;
        }

        static int SpanWideTables(int v)
        {
            ReadOnlySpan<long> a = [1, 1L << 40, -1, 77]; ReadOnlySpan<double> b = [0.5, 1.5, -2.25]; ReadOnlySpan<ulong> c = [ulong.MaxValue, 3];
            return (int)(a[v % 4] >> 5) + (int)(a[v % 4] >> 33) + (int)(b[v % 3] * 8) * 3 + (int)(c[v % 2] >> 60) * 7;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SpanInAFunction(int v) => SpanPrimes[v % SpanPrimes.Length] * 100 + SpanBytes[v % 4];

        static int SpanProperties(int v)
        {
            int s = 0;
            foreach (int p in SpanPrimes) if (v % p == 0) s = s * 10 + p;   // a table in a loop
            for (int i = 0; i < 3; i++) for (int k = 0; k < SpanBytes.Length; k++) s += SpanBytes[k] * (i + v % 5) + SpanPrimes[(i + k) % 6];
            return s + SpanInAFunction(v) + SpanInAFunction(v + 1) * 3 + SpanLarge[v % 70] * 7 + SpanLarge[(v * 31) % SpanLarge.Length];
        }

        static int SpanStackAlloc(int v)
        {
            Span<int> a = stackalloc int[] { 10, 20, 30, 40 }; Span<byte> b = stackalloc byte[] { 7, 7, 7, 7, 7 }; Span<short> c = stackalloc short[] { 1, -2, 3 }; Span<float> d = stackalloc float[] { 1.5f, 2.5f }; Span<int> e = stackalloc[] { 4, 5, v };
            a[v % 4] += v; b[v % 5] = (byte)v; c[v % 3]--; d[v % 2] *= 3; e[v % 3] = -v;
            int s = 0;
            foreach (int x in a) s = s * 3 + x;
            foreach (byte x in b) s = s * 3 + x;
            foreach (short x in c) s = s * 3 + x;
            foreach (int x in e) s = s * 3 + x;
            return s + (int)(d[0] * 8 + d[1]);
        }

        static int SpanFunctions(int v)
        {
            Span<int> a = stackalloc int[8];
            a.Fill(v); a[2..5].Clear(); a[^1] = 9; a.Slice(5, 2)[1] = 4;
            int s = 0;
            for (int i = 0; i < 8; i++) s = s * 5 + a[i] % 5;
            Span<int> b = stackalloc int[] { 3, 1, 4, 1, 5, 9 };
            b.Slice(1, 4).Reverse();
            foreach (int x in b) s = s * 7 + x;
            s += b.IndexOf(v % 7) * 100 + (b.Contains(v % 11) ? 1000 : 0) + (SpanPrimes.Contains(v) ? 5000 : 0) + (a[2..5].SequenceEqual(b[..3]) ? 1 : 2);
            ReadOnlySpan<int> c = stackalloc int[] { 3, 5, 1, v % 2, 1, 9 };
            return s + (c.SequenceEqual(b) ? 30000 : 0) + SpanPrimes[1..^1].IndexOf(v % 12) * 77;
        }

        static int SpanOfArray(int v)
        {
            var b = new int[6]; Span<int> a = b; a[v % 6] = 5; b.AsSpan(4).Fill(2); b.AsSpan(1, 2)[1] += v; ReadOnlySpan<int> r = b;
            int s = 0;
            foreach (int x in r) s = s * 6 + x;
            return s + a.Length + b[v % 6] * 100;
        }

        static int SpanSumOf(params ReadOnlySpan<int> values) { int s = 0; foreach (int x in values) s = s * 10 + x; return s; }
        static int SpanParameters(int v) => SpanSumOf(1, 2, 3) * v + SpanSumOf(SpanPrimes) + SpanSumOf(SpanPrimes[..(v % 6)]);

        static void SpanTablesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanTables(i);
        static void SpanSmallTablesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanSmallTables(i);
        static void SpanWideTablesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanWideTables(i);
        static void SpanPropertiesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanProperties(i);
        static void SpanStackAllocKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanStackAlloc(i);
        static void SpanFunctionsKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanFunctions(i);
        static void SpanOfArrayKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanOfArray(i);
        static void SpanParametersKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanParameters(i);

        [TestMethod]
        public async Task SpanLiterals_Numbers() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanTablesKernel, 100, 1, SpanTables, "tables at"));

        [TestMethod]
        public async Task SpanLiterals_SmallNumbers() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanSmallTablesKernel, 100, 1, SpanSmallTables, "small tables at"));

        [TestMethod]
        public async Task SpanLiterals_WideNumbers() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanWideTablesKernel, 100, 1, SpanWideTables, "wide tables at"));

        [TestMethod]
        public async Task SpanLiterals_StaticProperties() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanPropertiesKernel, 100, 1, SpanProperties, "static tables at"));

        [TestMethod]
        public async Task SpanLiterals_StackAlloc() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanStackAllocKernel, 100, 1, SpanStackAlloc, "stackalloc at"));

        [TestMethod]
        public async Task SpanLiterals_Parameters() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanParametersKernel, 100, 1, SpanParameters, "parameters at"));

        [TestMethod]
        public async Task Spans_Functions() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanFunctionsKernel, 100, 1, SpanFunctions, "functions of spans at"));

        [TestMethod]
        public async Task Spans_OfAnArray() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanOfArrayKernel, 100, 1, SpanOfArray, "span of an array at"));
    }
}
