using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Precision of emulated doubles on random operands. The exactness tests divide by 4 and take the root of a square, and
    // the precision tests divide 1 by x: in all of them the quotient's first estimate needs no rounding. NVIDIA's D3D11 driver
    // joined that estimate, a product, with the sums that follow, so that some of them saw the exact product and some the
    // rounded one: a quotient was right to about 25 bits (RTX 2060, 2026-12-25, found through Atanh and Log1P).
    public abstract partial class BackendTestBase
    {
        const int F64ArithmeticOuts = 8;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void F64ArithmeticBody(Index1D i, ArrayView<double> a, ArrayView<double> b, ArrayView<double> r)
        {
            double x = a[i], y = b[i];
            float p = (float)x * (float)y;
            int o = i * F64ArithmeticOuts;
            r[o] = x / y;
            r[o + 1] = Math.Sqrt(Math.Abs(x));
            r[o + 2] = x * y;
            r[o + 3] = x + y;
            r[o + 4] = x - y;
            r[o + 5] = (double)p * y;   // a product of floats as an operand: rounded once, before the double takes it
            r[o + 6] = (double)p + y;
            r[o + 7] = x * x / y + y;
        }

        static void F64Arithmetic_Dekker(Index1D i, ArrayView<double> a, ArrayView<double> b, ArrayView<double> r) => F64ArithmeticBody(i, a, b, r);
        static void F64Arithmetic_Ozaki(Index1D i, ArrayView<double> a, ArrayView<double> b, ArrayView<double> r) => F64ArithmeticBody(i, a, b, r);

        [TestMethod(Timeout = 60000)]
        public async Task F64Arithmetic_RandomOperands_KeepTheLowHalf() => await RunTest(async accelerator =>
        {
            const int n = 65536;
            string[] names = { "x/y", "Sqrt(|x|)", "x*y", "x+y", "x-y", "(double)(fx*fy)*y", "(double)(fx*fy)+y", "x*x/y+y" };
            var rng = new Random(20261225);
            double[] Operands()
            {
                var v = new double[n];
                for (int i = 0; i < n; i++)
                {
                    // 48 significant bits: what two floats hold
                    double d = (rng.Next(2) == 0 ? 1 : -1) * Math.Pow(2, rng.NextDouble() * 40 - 20);
                    v[i] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(d) & ~0x1FL);
                }
                return v;
            }
            double[] xs = Operands(), ys = Operands();
            using var dX = accelerator.Allocate1D(xs);
            using var dY = accelerator.Allocate1D(ys);
            var failures = new List<string>();
            await ForEachF64Mode(accelerator, async (variant, mode) =>
            {
                // bits every result has to have right; a double-float has 48, and a quotient or a root loses a few of them
                int bits = mode == "Dekker" ? 44 : 50;
                using var dR = accelerator.Allocate1D<double>(n * F64ArithmeticOuts);
                var kernel = variant == 0
                    ? accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>>(F64Arithmetic_Dekker)
                    : accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>>(F64Arithmetic_Ozaki);
                kernel(n, dX.View, dY.View, dR.View);
                var got = await dR.CopyToHostAsync<double>();
                var report = new List<string>();
                for (int k = 0; k < F64ArithmeticOuts; k++)
                {
                    int bad = 0; double worst = 0; string first = "";
                    for (int i = 0; i < n; i++)
                    {
                        double x = xs[i], y = ys[i], p = (float)((double)(float)x * (float)y);
                        var (want, size) = k switch
                        {
                            0 => (x / y, Math.Abs(x / y)),
                            1 => (Math.Sqrt(Math.Abs(x)), Math.Sqrt(Math.Abs(x))),
                            2 => (x * y, Math.Abs(x * y)),
                            3 => (x + y, Math.Abs(x) + Math.Abs(y)), // a sum's error is one of its operands' size
                            4 => (x - y, Math.Abs(x) + Math.Abs(y)),
                            5 => (p * y, Math.Abs(p * y)),
                            6 => (p + y, Math.Abs(p) + Math.Abs(y)),
                            _ => (x * x / y + y, Math.Abs(x * x / y) + Math.Abs(y)),
                        };
                        double g = got[i * F64ArithmeticOuts + k], error = Math.Abs(g - want) / size;
                        if (!(error <= worst)) worst = error;
                        if (!(error <= Math.ScaleB(1.0, -bits)) && bad++ == 0)
                            first = $"x={x:R}, y={y:R}: {g:R}, expected {want:R}";
                    }
                    report.Add($"{names[k]} {(worst == 0 ? "exact" : $"{-Math.Log2(worst):0.0} bits")}");
                    if (bad > 0) failures.Add($"[{mode}] {names[k]}: {bad} of {n} have fewer than {bits} right bits, first {first}");
                }
                Console.WriteLine($"[report] {accelerator.AcceleratorType} {mode}, right bits of the worst of {n} results: {string.Join(", ", report)}");
            });
            if (failures.Count > 0) throw new Exception($"{accelerator.AcceleratorType} ({accelerator.Name}): {string.Join("; ", failures)}");
        });
    }
}
