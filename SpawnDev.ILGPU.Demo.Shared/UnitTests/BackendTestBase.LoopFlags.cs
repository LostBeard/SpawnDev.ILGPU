using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 2026-12-26 (SpawnDev.ILGPU.ML's NGramRepeatBlock, found by Tuvok): `same = 1; for (...) if (a != b) same = 0;` gave 1 for every thread
    // in WebGL on Windows. FXC, the shader compiler of Direct3D 11, removes such a loop: a variable that starts at a constant other than 0 and
    // is set to 0 in the loop. The generators hide those start values from it (SpawnDev.ILGPU.CodeGen.LoopStarts).
    public abstract partial class BackendTestBase
    {
        /// <summary>A loop over n pairs of bits. It runs on the host as well as in a kernel.</summary>
        public interface ILoopFlag { int Run(int x, int y, int n); }

        static bool LoopFlagSame(int x, int y, int k) => ((x >> k) & 1) == ((y >> k) & 1);

        struct LoopFlagInt : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int same = 1;
                for (int k = 0; k < n; k++)
                    if (!LoopFlagSame(x, y, k)) same = 0;
                return same;
            }
        }
        struct LoopFlagIntAsCondition : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int same = 5;
                for (int k = 0; k < n; k++)
                    same = LoopFlagSame(x, y, k) ? same : 0;
                return same == 0 ? 10 : 20 + same;
            }
        }
        struct LoopFlagMask : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int mask = -1, one = 1;
                for (int k = 0; k < n; k++)
                {
                    mask = LoopFlagSame(x, y, k) ? mask : 0;
                    one &= LoopFlagSame(x, y, k) ? 1 : 0;
                }
                return (mask & 0x70) + one;
            }
        }
        struct LoopFlagUInt : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                uint same = 7u;
                for (int k = 0; k < n; k++)
                    if (((uint)x >> k & 1u) != ((uint)y >> k & 1u)) same = 0u;
                return (int)same;
            }
        }
        struct LoopFlagFloat : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                float same = 1.5f;
                for (int k = 0; k < n; k++)
                    if ((float)((x >> k) & 1) != (float)((y >> k) & 1)) same = 0f;
                return (int)(same * 2f);
            }
        }
        struct LoopFlagBool : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                bool same = true, all = true;
                for (int k = 0; k < n; k++)
                {
                    if (!LoopFlagSame(x, y, k)) same = false;
                    all &= LoopFlagSame(x, y, k);
                }
                return (same ? 1 : 0) + (all ? 2 : 0);
            }
        }
        struct LoopFlagLong : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                long same = 0x700000003L;
                for (int k = 0; k < n; k++)
                    if (!LoopFlagSame(x, y, k)) same = 0L;
                return (int)same + (int)(same >> 32);
            }
        }
        struct LoopFlagDouble : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                double same = 2.5;
                for (int k = 0; k < n; k++)
                    if (!LoopFlagSame(x, y, k)) same = 0.0;
                return (int)(same * 2.0);
            }
        }
        struct LoopFlagNested : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int same = 1, rows = 0;
                for (int row = 0; row < 2; row++)
                {
                    int inRow = 1;
                    for (int k = 0; k < n; k++)
                        if (!LoopFlagSame(x >> row, y, k)) { same = 0; inRow = 0; }
                    rows += inRow;
                }
                return same * 16 + rows;
            }
        }
        struct LoopFlagCounted : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int same = 1, length = 0, last = -1;
                for (int k = 0; k < n; k++)
                {
                    if (!LoopFlagSame(x, y, k)) same = 0;
                    length += same;
                    last = LoopFlagSame(x, y, k) ? last : k;
                }
                return length * 16 + last;
            }
        }
        struct LoopFlagOfAFlag : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                // the second one takes what the first one starts with, and that is 0 until the first difference
                int found = 0, state = 9;
                for (int k = 0; k < n; k++)
                {
                    state = LoopFlagSame(x, y, k) ? state : found;
                    if (!LoopFlagSame(x, y, k)) found = 3;
                }
                return state * 16 + found;
            }
        }
        struct LoopFlagWhileGoing : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                bool going = true;
                int k = 0, sum = 0;
                while (going)
                {
                    if (k >= n || !LoopFlagSame(x, y, k)) going = false;
                    else { sum += 3 * k + 1; k++; }
                }
                return sum * 100 + k;
            }
        }
        struct LoopFlagWithExit : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int same = 1, k = 0;
                while (true)
                {
                    if (k >= n) break;
                    if (((x >> k) & 3) == 3) break;
                    if (!LoopFlagSame(x, y, k)) same = 0;
                    k++;
                }
                return same * 16 + k;
            }
        }
        struct LoopCounters : ILoopFlag
        {
            public int Run(int x, int y, int n)
            {
                int sum = 0;
                for (int k = 6; k > 0; k--) sum += (x >> k) & 1;
                for (int k = 1; k < 64; k <<= 1) sum += (y & k) != 0 ? k : 0;
                int steps = 1;
                for (int k = 0; k < n; k++) if (LoopFlagSame(x, y, k)) steps += 2;
                return sum * 32 + steps;
            }
        }

        static void LoopFlagKernel<T>(Index1D i, ArrayView<int> x, ArrayView<int> y, ArrayView<int> r, int n) where T : struct, ILoopFlag =>
            r[i] = default(T).Run(x[i], y[i], n);

        static async Task LoopFlagRuns<T>(Accelerator accelerator) where T : struct, ILoopFlag
        {
            var x = Enumerable.Range(0, 128).Select(i => i).ToArray();
            var y = x.Select(i => i % 3 == 0 ? i : (i * 37) & 127).ToArray();
            using var xs = accelerator.Allocate1D(x);
            using var ys = accelerator.Allocate1D(y);
            using var r = accelerator.Allocate1D<int>(x.Length);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(LoopFlagKernel<T>);
            foreach (int n in new[] { 7, 1, 0 })
            {
                kernel(x.Length, xs.View, ys.View, r.View, n);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                for (int i = 0; i < x.Length; i++)
                    if (got[i] != default(T).Run(x[i], y[i], n))
                        throw new Exception($"{typeof(T).Name}: x {x[i]}, y {y[i]}, {n} turns: {got[i]} instead of {default(T).Run(x[i], y[i], n)}");
            }
        }

        [TestMethod]
        public async Task LoopFlag_Int() => await RunTest(LoopFlagRuns<LoopFlagInt>);

        [TestMethod]
        public async Task LoopFlag_IntAsCondition() => await RunTest(LoopFlagRuns<LoopFlagIntAsCondition>);

        [TestMethod]
        public async Task LoopFlag_Mask() => await RunTest(LoopFlagRuns<LoopFlagMask>);

        [TestMethod]
        public async Task LoopFlag_UInt() => await RunTest(LoopFlagRuns<LoopFlagUInt>);

        [TestMethod]
        public async Task LoopFlag_Float() => await RunTest(LoopFlagRuns<LoopFlagFloat>);

        [TestMethod]
        public async Task LoopFlag_Bool() => await RunTest(LoopFlagRuns<LoopFlagBool>);

        [TestMethod]
        public async Task LoopFlag_Long() => await RunTest(LoopFlagRuns<LoopFlagLong>);

        [TestMethod]
        public async Task LoopFlag_Double() => await RunTest(LoopFlagRuns<LoopFlagDouble>);

        [TestMethod]
        public async Task LoopFlag_Nested() => await RunTest(LoopFlagRuns<LoopFlagNested>);

        [TestMethod]
        public async Task LoopFlag_Counted() => await RunTest(LoopFlagRuns<LoopFlagCounted>);

        [TestMethod]
        public async Task LoopFlag_OfAFlag() => await RunTest(LoopFlagRuns<LoopFlagOfAFlag>);

        [TestMethod]
        public async Task LoopFlag_WhileGoing() => await RunTest(LoopFlagRuns<LoopFlagWhileGoing>);

        [TestMethod]
        public async Task LoopFlag_WithExit() => await RunTest(LoopFlagRuns<LoopFlagWithExit>);

        [TestMethod]
        public async Task LoopFlag_CountersKeepTheirStart() => await RunTest(LoopFlagRuns<LoopCounters>);

        // the n-gram kernel: which places of a text say the same as its end
        static void LoopFlagTokensKernel(Index1D i, ArrayView<float> tokens, ArrayView<int> r, int places, int n)
        {
            int same = 1;
            for (int k = 0; k < n - 1; k++)
                if (tokens[i + k] != tokens[places + k]) same = 0;
            r[i] = same == 0 ? -1 : (int)tokens[i + n - 1];
        }

        [TestMethod]
        public async Task LoopFlag_RepeatedTokens() => await RunTest(async accelerator =>
        {
            var tokens = new float[] { 1, 2, 3, 1, 2, 4, 1, 2, 9, 1, 2 };
            const int N = 3;
            int places = tokens.Length - N + 1;
            using var t = accelerator.Allocate1D(tokens);
            using var r = accelerator.Allocate1D<int>(places);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, int, int>(LoopFlagTokensKernel)(places, t.View, r.View, places, N);
            await accelerator.SynchronizeAsync();
            var got = await r.CopyToHostAsync();
            var expected = new[] { 3, -1, -1, 4, -1, -1, 9, -1, -1 };
            if (!got.SequenceEqual(expected)) throw new Exception($"got {string.Join(", ", got)} instead of {string.Join(", ", expected)}");
        });
    }
}
