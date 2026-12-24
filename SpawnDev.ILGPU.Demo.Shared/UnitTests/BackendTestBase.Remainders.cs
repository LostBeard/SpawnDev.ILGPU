using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Remainders against .NET's, where an implementation of its own goes wrong: negative operands (GLSL ES leaves % undefined for them, and Chrome
    // on Vulkan gives the sign of the divisor), exact multiples and exact ties (an approximate quotient lands beside the whole number), infinities
    // and signed zeros.
    public abstract partial class BackendTestBase
    {
        const int SignedRemainderOps = 9;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static int SignedRemainderOp(int x, int y, int op)
        {
            if (op == 0) return x % y;
            if (op == 1) return x % 7;
            if (op == 2) return x % -7;
            if (op == 3) return x % 8;
            if (op == 4) return x % -8;
            if (op == 5) return 1000 % y;
            if (op == 6) return -1000 % y;
            if (op == 7) return (short)x % 100;
            return x / y * 3 + x % y;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SignedRemainderHelper(int x, int y) => x % y - x % 10;

        static void SignedRemainderKernel(Index1D i, ArrayView<int> x, ArrayView<int> y, ArrayView<int> o)
        {
            int n = i / (SignedRemainderOps + 1), op = i % (SignedRemainderOps + 1);
            o[i] = op == SignedRemainderOps ? SignedRemainderHelper(x[n], y[n]) : SignedRemainderOp(x[n], y[n], op);
        }

        [TestMethod]
        public async Task SignedRemainder_NegativeOperands_MatchHost() => await RunTest(async accelerator =>
        {
            const int n = 256, ops = SignedRemainderOps + 1;
            var rng = new Random(20261224);
            int[] xs = new int[n], ys = new int[n], edges = { 0, 1, -1, 7, -7, 8, -8, 9, -9, int.MaxValue, int.MinValue, int.MinValue + 1 };
            for (int k = 0; k < n; k++)
            {
                xs[k] = k < edges.Length ? edges[k] : k % 2 == 0 ? rng.Next(int.MinValue, int.MaxValue) : rng.Next(-1000, 1000);
                ys[k] = k % 3 == 0 ? rng.Next(2, 50) : k % 3 == 1 ? -rng.Next(2, 50) : -rng.Next(1000, int.MaxValue);
            }
            using var bx = accelerator.Allocate1D(xs);
            using var by = accelerator.Allocate1D(ys);
            using var bo = accelerator.Allocate1D<int>(n * ops);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(SignedRemainderKernel)(n * ops, bx.View, by.View, bo.View);
            await accelerator.SynchronizeAsync();
            var got = await bo.CopyToHostAsync<int>();
            var wrong = new List<string>();
            for (int k = 0; k < n * ops; k++)
            {
                int x = xs[k / ops], y = ys[k / ops], op = k % ops;
                int want = op == SignedRemainderOps ? SignedRemainderHelper(x, y) : SignedRemainderOp(x, y, op);
                if (got[k] != want) wrong.Add($"operation {op} of {x} and {y}: {got[k]}, expected {want}");
            }
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {n * ops} wrong: " + string.Join(" | ", wrong.Take(6)));
        });

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void DoubleRemaindersBody(Index1D i, ArrayView<double> x, ArrayView<double> y, ArrayView<double> rem, ArrayView<double> ieee)
        {
            rem[i] = x[i] % y[i];
            ieee[i] = XMath.IEEERemainder(x[i], y[i]);
        }
        static void DoubleRemainders_Dekker(Index1D i, ArrayView<double> x, ArrayView<double> y, ArrayView<double> r, ArrayView<double> e) => DoubleRemaindersBody(i, x, y, r, e);
        static void DoubleRemainders_Ozaki(Index1D i, ArrayView<double> x, ArrayView<double> y, ArrayView<double> r, ArrayView<double> e) => DoubleRemaindersBody(i, x, y, r, e);

        static string? RemainderWrong(string what, double x, double y, double got, double want) =>
            double.IsNaN(want) ? (double.IsNaN(got) ? null : $"{what}({x:R}, {y:R}) = {got:R}, expected NaN")
            : got == want && double.IsNegative(got) == double.IsNegative(want) ? null : $"{what}({x:R}, {y:R}) = {got:R}, expected {want:R}";

        // Every x, y and result has at most 48 bits, which the emulated double holds exactly.
        [TestMethod(Timeout = 120000)]
        public async Task DoubleRemainders_MultiplesAndTies_MatchHost() => await RunEmulatedTest(async accelerator =>
        {
            const double inf = double.PositiveInfinity;
            var pairs = new List<(double x, double y)>
            {
                (720, 360), (-720, 360), (-1234.5, 1234.5), (0, 3), (-0.0, 3), (5, inf), (-5, inf), (5, -inf), (inf, 3), (-inf, inf), (double.NaN, 3), (3, double.NaN), (3, 0), (0, 0),
                (2.5, 1), (3.5, 1), (-2.5, 1), (7.5, 3), (-7.5, 3), (4.5, -3), (0.5, 1), (1.5, 1),
            };
            var rng = new Random(48);
            for (int k = 0; k < 400; k++)
            {
                double y = (1 + rng.Next(1 << 24)) * Math.ScaleB(1.0, rng.Next(-20, 4)) * (k % 5 == 0 ? -1 : 1);   // 24 bits
                double times = rng.Next(1, k % 2 == 0 ? 50 : 1 << 20) * (k % 3 == 0 ? -1 : 1);
                pairs.Add((times * y, y));             // an exact multiple: 0
                pairs.Add((times * y + y * 0.5, y));   // an exact tie
                double whole = 1 + rng.Next(4096), step = rng.Next(1, 4096);
                pairs.Add((step * whole - Math.ScaleB(1.0, -20), whole));   // just below a multiple
                pairs.Add((-(step * whole) - Math.ScaleB(1.0, -20), whole)); // just past one
            }
            int n = pairs.Count;
            using var bx = accelerator.Allocate1D(pairs.Select(p => p.x).ToArray());
            using var by = accelerator.Allocate1D(pairs.Select(p => p.y).ToArray());
            await ForEachF64Mode(accelerator, async (variant, mode) =>
            {
                using var br = accelerator.Allocate1D<double>(n);
                using var be = accelerator.Allocate1D<double>(n);
                var kernel = variant == 0
                    ? accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>, ArrayView<double>>(DoubleRemainders_Dekker)
                    : accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>, ArrayView<double>>(DoubleRemainders_Ozaki);
                kernel(n, bx.View, by.View, br.View, be.View);
                await accelerator.SynchronizeAsync();
                var r = await br.CopyToHostAsync<double>();
                var e = await be.CopyToHostAsync<double>();
                var wrong = new List<string>();
                for (int k = 0; k < n; k++)
                {
                    var (x, y) = pairs[k];
                    if (RemainderWrong("%", x, y, r[k], x % y) is { } a) wrong.Add(a);
                    if (RemainderWrong("IEEERemainder", x, y, e[k], Math.IEEERemainder(x, y)) is { } b) wrong.Add(b);
                }
                if (wrong.Count > 0) throw new Exception($"[{mode}] {wrong.Count} of {2 * n} wrong: " + string.Join(" | ", wrong.Take(8)));
            });
        });

        static void FloatIeeeRemainderKernel(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<float> o) => o[i] = XMath.IEEERemainder(x[i], y[i]);

        [TestMethod]
        public async Task FloatIeeeRemainder_IsExact() => await RunTest(async accelerator =>
        {
            const float inf = float.PositiveInfinity;
            var pairs = new List<(float x, float y)>
            {
                (2.5f, 1), (3.5f, 1), (-2.5f, 1), (7.5f, 3), (-7.5f, 3), (4.5f, -3), (6, 3), (-6, 3), (0, 3), (-0f, 3), (5, inf), (-5, inf), (inf, 3), (float.NaN, 3), (3, float.NaN), (3, 0),
                (float.MaxValue, 3), (float.MaxValue, float.MaxValue), (1e30f, 3.3f), (3e38f, 2.5e38f),
            };
            var rng = new Random(24);
            for (int k = 0; k < 500; k++)
            {
                float y = (1 + rng.Next(1 << 12)) * MathF.ScaleB(1f, rng.Next(-40, 40)), times = rng.Next(0, 1 << 10) + 0.5f;
                pairs.Add((k % 2 == 0 ? times * y : -times * y, y)); // an exact tie
                pairs.Add((rng.NextSingle() * MathF.ScaleB(1f, rng.Next(-40, 40)), (rng.NextSingle() + 0.01f) * MathF.ScaleB(1f, rng.Next(-40, 40))));
            }
            int n = pairs.Count;
            using var bx = accelerator.Allocate1D(pairs.Select(p => p.x).ToArray());
            using var by = accelerator.Allocate1D(pairs.Select(p => p.y).ToArray());
            using var bo = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(FloatIeeeRemainderKernel)(n, bx.View, by.View, bo.View);
            await accelerator.SynchronizeAsync();
            var got = await bo.CopyToHostAsync<float>();
            var wrong = new List<string>();
            for (int k = 0; k < n; k++)
                if (RemainderWrong("IEEERemainder", pairs[k].x, pairs[k].y, got[k], MathF.IEEERemainder(pairs[k].x, pairs[k].y)) is { } a) wrong.Add(a);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {n} wrong: " + string.Join(" | ", wrong.Take(8)));
        });

        // On WebGL the working memory of a sort was 268 MB for these 256 pairs, and nothing ever looked at it.
        [TestMethod]
        public async Task SortAndScan_WorkingMemoryOfAFewElements_IsSmall() => await RunEmulatedTest(accelerator =>
        {
            long pairs = accelerator.ComputeRadixSortPairsTempStorageSize<double, int, AscendingDouble>(256) * 4L;
            long keys = accelerator.ComputeRadixSortTempStorageSize<int, AscendingInt32>(256) * 4L;
            long scan = accelerator.ComputeScanTempStorageSize<long>(256) * 4L;
            const long most = 1 << 20;
            if (pairs > most || keys > most || scan > most)
                throw new Exception($"{accelerator.AcceleratorType}: working memory for 256 elements: {pairs:N0} bytes for pairs, {keys:N0} for keys, {scan:N0} for a scan");
            return Task.CompletedTask;
        });
    }
}
