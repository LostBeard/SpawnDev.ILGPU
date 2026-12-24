using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Arithmetic on comparison results, against the host. Roslyn keeps `c ? 1 : 0` as the raw comparison (clt / cgt / ceq
    // push an int32 0 or 1), so -(c ? 1 : 0) is `clt; neg` and ~(c ? 1 : 0) is `clt; not`. ILGPU's frontend held the
    // comparison as a bool and made the IL neg / not a Neg / Not of that bool, the logical not: Velocity computed 1 for
    // `-(a < 0 ? 1 : 0)` with a >= 0 and 0 with a < 0 (0 and -1 in IL). Found through SpawnDev.Codecs: libopus'
    // ec_laplace_encode takes `s = -(val < 0)` for the sign, so the CELT encoder's coarse energy came out wrong on Velocity.
    // The binary forms (add, sub, mul, shift of comparisons) already widened and are here as guards.
    public abstract partial class BackendTestBase
    {
        const int ComparisonArithmeticCount = 8;

        static int ComparisonArithmeticHost(int a, int b, int k) => k switch
        {
            0 => -(a < 0 ? 1 : 0),
            1 => ~(a < b ? 1 : 0),
            2 => (a < b ? 1 : 0) + (a > 3 ? 1 : 0),
            3 => (a < b ? 1 : 0) - (b < 0 ? 1 : 0),
            4 => (a == b ? 1 : 0) * 7 + (a > b ? 1 : 0),
            5 => (a < b ? 1 : 0) << 3,
            6 => ((a < 0 ? 1 : 0) + (b < 0 ? 1 : 0)) * ((a & 1) == 0 ? 1 : 0),
            _ => -(a > b ? 1 : 0) & 0x55,
        };

        // One output per thread: thread i computes expression i % 8 of input i / 8 (WebGL captures one output per thread).
        static void ComparisonArithmeticKernel(Index1D i, ArrayView<int> av, ArrayView<int> bv, ArrayView<int> o)
        {
            int j = i / ComparisonArithmeticCount, k = i % ComparisonArithmeticCount;
            int a = av[j], b = bv[j];
            int r;
            if (k == 0) r = -(a < 0 ? 1 : 0);
            else if (k == 1) r = ~(a < b ? 1 : 0);
            else if (k == 2) r = (a < b ? 1 : 0) + (a > 3 ? 1 : 0);
            else if (k == 3) r = (a < b ? 1 : 0) - (b < 0 ? 1 : 0);
            else if (k == 4) r = (a == b ? 1 : 0) * 7 + (a > b ? 1 : 0);
            else if (k == 5) r = (a < b ? 1 : 0) << 3;
            else if (k == 6) r = ((a < 0 ? 1 : 0) + (b < 0 ? 1 : 0)) * ((a & 1) == 0 ? 1 : 0);
            else r = -(a > b ? 1 : 0) & 0x55;
            o[i] = r;
        }

        [TestMethod]
        public async Task ComparisonArithmetic_NegNotAddOfComparisons_MatchHost() => await RunTest(async accelerator =>
        {
            const int n = 48;
            var a = new int[n];
            var b = new int[n];
            var rng = new Random(0xB001);
            for (int k = 0; k < n; k++)
            {
                a[k] = rng.Next(-10, 11);
                b[k] = k % 5 == 0 ? a[k] : rng.Next(-10, 11);
            }
            using var dA = accelerator.Allocate1D(a);
            using var dB = accelerator.Allocate1D(b);
            using var dO = accelerator.Allocate1D<int>(n * ComparisonArithmeticCount);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(ComparisonArithmeticKernel)(
                (Index1D)(n * ComparisonArithmeticCount), dA.View, dB.View, dO.View);
            await accelerator.SynchronizeAsync();
            var got = await dO.CopyToHostAsync<int>();
            string[] names = { "-(a < 0 ? 1 : 0)", "~(a < b ? 1 : 0)", "(a < b ? 1 : 0) + (a > 3 ? 1 : 0)", "(a < b ? 1 : 0) - (b < 0 ? 1 : 0)",
                "(a == b ? 1 : 0) * 7 + (a > b ? 1 : 0)", "(a < b ? 1 : 0) << 3", "((a < 0 ? 1 : 0) + (b < 0 ? 1 : 0)) * ((a & 1) == 0 ? 1 : 0)",
                "-(a > b ? 1 : 0) & 0x55" };
            for (int i = 0; i < n; i++)
                for (int k = 0; k < ComparisonArithmeticCount; k++)
                {
                    int want = ComparisonArithmeticHost(a[i], b[i], k);
                    if (got[i * ComparisonArithmeticCount + k] != want)
                        throw new Exception($"{names[k]} with a = {a[i]}, b = {b[i]}: {got[i * ComparisonArithmeticCount + k]}, expected {want}");
                }
        });

        // A comparison that becomes a float: `clt; conv.r4`. The front end made it "1 or 0 of the type float" with the RAW value 1, that is
        // 1.4e-45, on every backend that compiles the IR (2026-12-24, after ILGPU's issue 1615, whose fix mentions it).
        const int ComparisonToFloatCount = 10;

        static float ComparisonToFloat(int a, int b, int k)
        {
            if (k == 0) return a < b ? 1 : 0;
            if (k == 1) return (a < b ? 1 : 0) * 2.5f;
            if (k == 2) return a < 0 ? 2 : b != 0 ? 0 : 1;
            if (k == 3) return a == b ? 1u : 0u;
            if (k == 4) return a < b && b > 3 ? 1 : 0;
            if (k == 5) { bool less = a < b; return less ? 1 : 0; }
            if (k == 6) return (a > b ? 1L : 0L) + 0.5f;
            if (k == 7) return (float)(double)(a != b ? 1 : 0) - (a >= b ? 1 : 0) * 4f;
            if (k == 8) return (byte)(a < b ? 1 : 0);
            return (a < b ? 1f : 0f) + (a <= b ? 0 : 1) + (a > 0 == b > 0 ? 1 : 0);
        }

        static double ComparisonToDouble(int a, int b, int k)
        {
            if (k == 0) return a < b ? 1 : 0;
            if (k == 1) return (a < b ? 1 : 0) * 2.5;
            if (k == 2) return a < 0 ? 2 : b != 0 ? 0 : 1;
            if (k == 3) return a == b ? 1u : 0u;
            if (k == 4) return a < b && b > 3 ? 1 : 0;
            if (k == 5) { bool less = a < b; return less ? 1 : 0; }
            if (k == 6) return (a > b ? 1L : 0L) + 0.5;
            if (k == 7) return (a != b ? 1 : 0) - (a >= b ? 1 : 0) * 4.0;
            if (k == 8) return (byte)(a < b ? 1 : 0);
            return (a < b ? 1.0 : 0.0) + (a <= b ? 0 : 1) + (a > 0 == b > 0 ? 1 : 0);
        }

        static void ComparisonToFloatKernel(Index1D i, ArrayView<int> av, ArrayView<int> bv, ArrayView<float> o) =>
            o[i] = ComparisonToFloat(av[i / ComparisonToFloatCount], bv[i / ComparisonToFloatCount], i % ComparisonToFloatCount);
        static void ComparisonToDoubleKernel(Index1D i, ArrayView<int> av, ArrayView<int> bv, ArrayView<double> o) =>
            o[i] = ComparisonToDouble(av[i / ComparisonToFloatCount], bv[i / ComparisonToFloatCount], i % ComparisonToFloatCount);

        [TestMethod]
        public async Task ComparisonArithmetic_ComparisonsAsFloats_MatchHost() => await RunTest(async accelerator =>
        {
            const int n = 48;
            var a = new int[n];
            var b = new int[n];
            var rng = new Random(0xB002);
            for (int k = 0; k < n; k++)
            {
                a[k] = rng.Next(-6, 7);
                b[k] = k % 5 == 0 ? a[k] : rng.Next(-6, 7);
            }
            using var dA = accelerator.Allocate1D(a);
            using var dB = accelerator.Allocate1D(b);
            using var dF = accelerator.Allocate1D<float>(n * ComparisonToFloatCount);
            using var dD = accelerator.Allocate1D<double>(n * ComparisonToFloatCount);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<float>>(ComparisonToFloatKernel)((int)dF.Length, dA.View, dB.View, dF.View);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<double>>(ComparisonToDoubleKernel)((int)dD.Length, dA.View, dB.View, dD.View);
            await accelerator.SynchronizeAsync();
            var f = await dF.CopyToHostAsync<float>();
            var d = await dD.CopyToHostAsync<double>();
            var wrong = new SortedDictionary<string, string>();
            for (int i = 0; i < f.Length; i++)
            {
                int j = i / ComparisonToFloatCount, k = i % ComparisonToFloatCount;
                float wantF = ComparisonToFloat(a[j], b[j], k);
                double wantD = ComparisonToDouble(a[j], b[j], k);
                if (f[i] != wantF) wrong.TryAdd($"float {k}", $"{f[i]:R}, not {wantF:R} (a = {a[j]}, b = {b[j]})");
                if (d[i] != wantD) wrong.TryAdd($"double {k}", $"{d[i]:R}, not {wantD:R} (a = {a[j]}, b = {b[j]})");
            }
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {2 * ComparisonToFloatCount} expressions wrong: {string.Join("; ", wrong.Select(w => $"{w.Key}: {w.Value}"))}");
        });
    }
}
