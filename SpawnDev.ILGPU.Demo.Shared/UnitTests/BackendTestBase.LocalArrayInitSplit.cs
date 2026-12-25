using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A kernel-local array of more than 32 elements is zeroed by a loop, and inserting that loop splits the block the array is
    // created in (LowerArrays). The split happened while the rewriter walked the blocks, so what followed the array in its own
    // block was never lowered: such a kernel failed to compile with a NullReferenceException in
    // LoadArrayElementAddress.ComputeType. Uses in later blocks were fine, which is why arrays filled by a loop that stays a loop
    // worked and the same loop unrolled did not (Tuvok, attention heads of 64, 2026-12-22).
    // Every kernel body is a plain method: the expected values come from running it in .NET.
    public abstract partial class BackendTestBase
    {
        private static class LocalArrayBodies
        {
            public struct Pair
            {
                public float A;
                public int B;
            }

            // 32 elements: zeroed by single stores, no split (the control)
            public static float Same32(int i, float x)
            {
                var t = new float[32];
                t[0] = 1f; t[1] = 3f;
                return x + t[i & 1] + t[2 + (i & 7)];
            }

            // used in the block it is created in; elements 2..9 are never written and must read 0
            public static float Same33(int i, float x)
            {
                var t = new float[33];
                t[0] = 1f; t[1] = 3f;
                return x + t[i & 1] + t[2 + (i & 7)];
            }

            // filled by a loop with constant bounds that unrolls into the array's block
            public static float Unrolled64(int i, float x)
            {
                var t = new float[64];
                for (int j = 0; j < 8; j++) t[j] = j * 2f + x;
                return t[i & 7] + t[8 + (i & 31)];
            }

            // the attention kernel's shape: filled and summed by loops over all elements
            public static float Filled64(int i, float x)
            {
                var t = new float[64];
                for (int j = 0; j < 64; j++) t[j] = x + j;
                float sum = 0f;
                for (int j = 0; j < 64; j++) sum += t[j] * ((j + i) & 3);
                return sum;
            }

            // two arrays that need a loop and one that does not, all in one block
            public static float Three(int i, float x)
            {
                var a = new float[40];
                var b = new int[50];
                var c = new float[4];
                a[i & 31] = x; b[(i + 1) & 31] = i + 5; c[i & 3] = 2f;
                return a[i & 31] + a[39] + b[(i + 1) & 31] + b[49] + c[i & 3] + c[(i + 1) & 3];
            }

            // created again in every pass of a loop: what the last pass wrote must be gone
            public static float InLoop(int i, float x)
            {
                float sum = 0f;
                for (int k = 0; k < i % 5 + 2; k++)
                {
                    var t = new float[36];
                    t[k] = x + k;
                    sum += t[k] + 100f * t[(k + 35) % 36];
                }
                return sum;
            }

            // created on one side of a branch only
            public static float InBranch(int i, float x)
            {
                if ((i & 1) == 0) return x;
                var t = new float[48];
                t[i & 15] = x;
                return t[i & 15] * 2f + t[16 + (i & 15)];
            }

            public static float Rank2(int i, float x)
            {
                var t = new float[6, 8];
                t[i % 6, i & 7] = x;
                t[(i + 1) % 6, i & 7] = 4f;
                return t[i % 6, i & 7] + 10f * t[(i + 1) % 6, i & 7] + t[(i + 2) % 6, i & 7];
            }

            public static float Structs(int i, float x)
            {
                var t = new Pair[34];
                t[i & 15] = new Pair { A = x, B = i };
                t[33].B = 7;
                return t[i & 15].A + t[i & 15].B + t[33].B + t[16 + (i & 7)].A;
            }

            public static float LengthOf(int i, float x)
            {
                var t = new float[37];
                t[t.Length - 1 - (i & 3)] = x;
                return t[36 - (i & 3)] + t.Length;
            }

            // elements that differ in the second index only
            public static float Rank2Row(int i, float x)
            {
                var t = new float[3, 5];
                t[i % 3, i % 5] = x;
                t[i % 3, (i + 1) % 5] = 40f;
                return t[i % 3, i % 5] + 2f * t[i % 3, (i + 1) % 5] + 1000f * t[i % 3, (i + 2) % 5];
            }

            public static float Rank3(int i, float x)
            {
                var t = new float[2, 3, 4];
                t[i & 1, i % 3, i & 3] = x;
                t[i & 1, i % 3, (i + 1) & 3] = 50f;
                t[i & 1, (i + 1) % 3, i & 3] = 60f;
                return t[i & 1, i % 3, i & 3] + 2f * t[i & 1, i % 3, (i + 1) & 3] + 3f * t[i & 1, (i + 1) % 3, i & 3]
                    + 1000f * t[(i + 1) & 1, i % 3, i & 3];
            }

            public static float Rank2Lengths(int i, float x)
            {
                var t = new float[3, 7];
                t[i % t.GetLength(0), i % t.GetLength(1)] = x;
                return t[i % 3, i % 7] + t.Length + 100f * t.GetLength(0) + 1000f * t.GetLength(1);
            }

            // zeroed by single stores instead of a loop, and zeroed again in every pass
            public static float SmallInLoop(int i, float x)
            {
                float sum = 0f;
                for (int k = 0; k < i % 5 + 2; k++)
                {
                    var t = new float[4];
                    t[k & 3] = x + k;
                    sum += t[k & 3] + 100f * t[(k + 3) & 3];
                }
                return sum;
            }

            public static float WideInLoop(int i, float x)
            {
                float sum = 0f;
                for (int k = 0; k < i % 5 + 2; k++)
                {
                    var a = new long[6];
                    var b = new double[6];
                    a[k % 6] = (long)x + k; b[k % 6] = x + k;
                    sum += a[k % 6] + (float)b[k % 6] + 100f * a[(k + 5) % 6] + 100f * (float)b[(k + 5) % 6];
                }
                return sum;
            }

            public static float Bytes(int i, float x)
            {
                var t = new byte[40];
                t[i & 31] = (byte)(200 + (int)x);
                return t[i & 31] + 1000f * t[(i & 31) + 1] + t[39];
            }

            // elements that are never written: their fields are 0 (a small array is zeroed by single stores)
            public static float SmallStructs(int i, float x)
            {
                var t = new Pair[8];
                t[i & 7] = new Pair { A = x, B = i };
                t[(i + 1) & 7].B = 7;
                return t[i & 7].A + t[i & 7].B + t[(i + 1) & 7].A + t[(i + 1) & 7].B + 1000f * t[(i + 2) & 7].A + 1000f * t[(i + 3) & 7].B;
            }

            public struct Outer
            {
                public int Id;
                public Pair Inner;
                public float Tail;
            }

            // a struct inside the struct, written and read whole and by field
            public static float NestedStructs(int i, float x)
            {
                var t = new Outer[6];
                t[i % 6].Inner = new Pair { A = x, B = i };
                t[i % 6].Tail = 3f;
                t[(i + 1) % 6].Inner.B = 9;
                Pair p = t[i % 6].Inner;
                return p.A + p.B + t[i % 6].Tail + t[(i + 1) % 6].Inner.B + 1000f * t[(i + 1) % 6].Inner.A + 1000f * t[(i + 2) % 6].Id;
            }

            // the same without an array: a local struct handed on by reference and written in a loop
            private static void SetInner(ref Outer o, int i, float x)
            {
                for (int k = 0; k < i % 3 + 1; k++)
                {
                    o.Inner = new Pair { A = x + k, B = i };
                    o.Tail += o.Inner.A;
                }
            }

            public static float NestedByRef(int i, float x)
            {
                var o = new Outer { Id = 4, Tail = 1f };
                SetInner(ref o, i, x);
                Pair p = o.Inner;
                return p.A + p.B + o.Tail + 100f * o.Id;
            }

            // the array lives in a function of its own
            [MethodImpl(MethodImplOptions.NoInlining)]
            private static float HelperLoop(int i, float x)
            {
                float sum = 0f;
                for (int k = 0; k < i % 5 + 2; k++)
                {
                    var t = new float[5];
                    t[k % 5] = x + k;
                    sum += t[k % 5] + 100f * t[(k + 4) % 5];
                }
                return sum;
            }

            public static float InHelper(int i, float x) => HelperLoop(i, x) + HelperLoop(i + 1, x);
        }

        private static void LocalArray_Same32(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Same32(i, a[i]);
        private static void LocalArray_Same33(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Same33(i, a[i]);
        private static void LocalArray_Unrolled64(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Unrolled64(i, a[i]);
        private static void LocalArray_Filled64(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Filled64(i, a[i]);
        private static void LocalArray_Three(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Three(i, a[i]);
        private static void LocalArray_InLoop(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.InLoop(i, a[i]);
        private static void LocalArray_InBranch(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.InBranch(i, a[i]);
        private static void LocalArray_Rank2(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Rank2(i, a[i]);
        private static void LocalArray_Structs(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Structs(i, a[i]);
        private static void LocalArray_LengthOf(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.LengthOf(i, a[i]);

        private static void LocalArray_Rank2Row(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Rank2Row(i, a[i]);
        private static void LocalArray_Rank3(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Rank3(i, a[i]);
        private static void LocalArray_Rank2Lengths(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Rank2Lengths(i, a[i]);
        private static void LocalArray_SmallInLoop(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.SmallInLoop(i, a[i]);
        private static void LocalArray_WideInLoop(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.WideInLoop(i, a[i]);
        private static void LocalArray_Bytes(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.Bytes(i, a[i]);
        private static void LocalArray_SmallStructs(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.SmallStructs(i, a[i]);
        private static void LocalArray_NestedStructs(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.NestedStructs(i, a[i]);
        private static void LocalArray_NestedByRef(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.NestedByRef(i, a[i]);
        private static void LocalArray_InHelper(Index1D i, ArrayView<float> a, ArrayView<float> o) => o[i] = LocalArrayBodies.InHelper(i, a[i]);

        [TestMethod]
        public async Task LocalArray_LargeArrayUsedInItsOwnBlock_MatchesDotNet() => await RunTest(async accelerator =>
            await LocalArray_CompareWithDotNet(accelerator, new (string, Action<Index1D, ArrayView<float>, ArrayView<float>>, Func<int, float, float>)[]
            {
                ("32 elements (control)", LocalArray_Same32, LocalArrayBodies.Same32),
                ("33 elements", LocalArray_Same33, LocalArrayBodies.Same33),
                ("64 elements, short loop", LocalArray_Unrolled64, LocalArrayBodies.Unrolled64),
                ("64 elements, loops over all", LocalArray_Filled64, LocalArrayBodies.Filled64),
                ("three arrays in one block", LocalArray_Three, LocalArrayBodies.Three),
                ("array inside a loop", LocalArray_InLoop, LocalArrayBodies.InLoop),
                ("array inside a branch", LocalArray_InBranch, LocalArrayBodies.InBranch),
                ("two dimensions", LocalArray_Rank2, LocalArrayBodies.Rank2),
                ("array of structs", LocalArray_Structs, LocalArrayBodies.Structs),
                ("array length", LocalArray_LengthOf, LocalArrayBodies.LengthOf),
            }));

        // The browser backends had errors of their own (2026-12-22). WebGPU and WebGL: only the first index of an array with
        // several dimensions was used, and Length was not implemented. WebGL: an array created in a loop kept what the last pass
        // wrote, and a field of an element was lost. Wasm: the elements of an array of structs started with the bytes at the
        // start of the linear memory (the first buffer) instead of 0.
        [TestMethod]
        public async Task LocalArray_RanksLengthsLoopsAndStructs_MatchDotNet() => await RunTest(async accelerator =>
            await LocalArray_CompareWithDotNet(accelerator, new (string, Action<Index1D, ArrayView<float>, ArrayView<float>>, Func<int, float, float>)[]
            {
                ("second index", LocalArray_Rank2Row, LocalArrayBodies.Rank2Row),
                ("three dimensions", LocalArray_Rank3, LocalArrayBodies.Rank3),
                ("lengths of two dimensions", LocalArray_Rank2Lengths, LocalArrayBodies.Rank2Lengths),
                ("small array inside a loop", LocalArray_SmallInLoop, LocalArrayBodies.SmallInLoop),
                ("long and double inside a loop", LocalArray_WideInLoop, LocalArrayBodies.WideInLoop),
                ("bytes", LocalArray_Bytes, LocalArrayBodies.Bytes),
                ("small array of structs", LocalArray_SmallStructs, LocalArrayBodies.SmallStructs),
                ("nested structs", LocalArray_NestedStructs, LocalArrayBodies.NestedStructs),
                ("nested structs by reference", LocalArray_NestedByRef, LocalArrayBodies.NestedByRef),
                ("inside a loop of a helper function", LocalArray_InHelper, LocalArrayBodies.InHelper),
            }));

        private static async Task LocalArray_CompareWithDotNet(
            Accelerator accelerator,
            (string Name, Action<Index1D, ArrayView<float>, ArrayView<float>> Kernel, Func<int, float, float> Expected)[] cases)
        {
            const int n = 96;
            // whole numbers: every sum is exact in float, so results are compared exactly
            var input = new float[n];
            for (int i = 0; i < n; i++) input[i] = i % 13 + 1;
            using var a = accelerator.Allocate1D(input);

            // all cases run, so one report says which shapes fail
            var failures = new List<string>();
            foreach (var (name, kernel, expected) in cases)
            {
                try
                {
                    using var o = accelerator.Allocate1D<float>(n);
                    accelerator.LoadAutoGroupedStreamKernel(kernel)((Index1D)n, a.View, o.View);
                    await accelerator.SynchronizeAsync();
                    var got = await o.CopyToHostAsync<float>();
                    for (int i = 0; i < n; i++)
                    {
                        float want = expected(i, input[i]);
                        if (got[i] == want) continue;
                        failures.Add($"{name}: [{i}] = {got[i]}, expected {want}");
                        break;
                    }
                }
                catch (Exception e)
                {
                    var inner = e;
                    while (inner.InnerException is not null) inner = inner.InnerException;
                    failures.Add($"{name}: {inner.GetType().Name}: {inner.Message.Split('\n')[0]}");
                }
            }
            if (failures.Count > 0)
                throw new Exception($"{failures.Count} of {cases.Length} array shapes fail: {string.Join(" | ", failures)}");
        }

        // new[] { 3, 1, 4 }: C# keeps the values in the DLL and copies them with RuntimeHelpers.InitializeArray. On WebGPU and WebGL this did not compile; a bool was true when one of the three
        // values behind it was (Marshal reads four bytes).
        static int LiteralValue(int v)
        {
            int[] a = { 3, 1, 4, 1, 5, 9, 2, 6 }; bool[] b = { true, false, false, true, false, true, false, false, false, true }; byte[] c = { 1, 200, 3, 4, 90 }; short[] d = { -5, 6, 7, 30000, -30000 };
            float[] e = { 0.5f, 1.5f, -2.5f, 1e10f }; long[] f = { 1, 1L << 40, -1, long.MinValue }; int[,] g = { { 1, 2, 3 }, { 40, 50, 60 } }; int[,,] h = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } }, { { 9, 10 }, { 11, 12 } } };
            a[v % 8] += 100;
            return a[v % 5] + (b[v % 10] ? 1000 : 0) + c[v % 5] * 3 + d[v % 5] + (e[v % 4] > 1 ? 7 : 9) + (int)(f[v % 4] >> 38) + g[v % 2, v % 3] * 10000 + h[v % 3, v / 3 % 2, v % 2] * 1000000;
        }

        static void LiteralKernel(Index1D i, ArrayView<int> o, int n) => o[i] = LiteralValue(i);

        [TestMethod]
        public async Task LocalArray_Literals_MatchDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, LiteralKernel, 120, 1, LiteralValue, "array literals at"));
    }
}
