using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // IntrinsicMath.Fast.Div: the hardware division chosen per call. Its documented bound: 4 ulp against the exact quotient for a divisor and a quotient between 2^-100 and 2^100.
    // The IR turns 1 / x into a reciprocal, which has to stay approximate, and a plain division beside it has to stay correctly rounded.
    public abstract partial class BackendTestBase
    {
        public static void FastDivKernel(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> fast, ArrayView<float> reciprocal, ArrayView<float> plain)
        {
            fast[i] = IntrinsicMath.Fast.Div(a[i], b[i]);
            reciprocal[i] = IntrinsicMath.Fast.Div(1f, b[i]);
            plain[i] = a[i] / b[i];
        }

        [TestMethod]
        public async Task FastDiv_WithinBound() => await RunTest(async accelerator =>
        {
            const int n = 200_000;
            var random = new Random(31);
            float Value(int range) => (float)((1 + random.NextDouble()) * Math.Pow(2, random.Next(-range, range)) * (random.Next(2) == 0 ? 1 : -1));
            var a = new float[n]; var b = new float[n];
            for (int i = 0; i < n; i++)
            {
                int range = i % 2 == 0 ? 4 : 49;    // the quotient of two values up to 2^50 stays within 2^100
                (a[i], b[i]) = (Value(range), Value(range));
            }
            (a[0], b[0], a[1], b[1], a[2], b[2]) = (1, 3, 1, 1, 6, 2);
            using var dA = accelerator.Allocate1D(a);
            using var dB = accelerator.Allocate1D(b);
            using var dFast = accelerator.Allocate1D<float>(n);
            using var dReciprocal = accelerator.Allocate1D<float>(n);
            using var dPlain = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>>(FastDivKernel)(n, dA.View, dB.View, dFast.View, dReciprocal.View, dPlain.View);
            var fast = await dFast.CopyToHostAsync<float>();
            var reciprocal = await dReciprocal.CopyToHostAsync<float>();
            var plain = await dPlain.CopyToHostAsync<float>();
            double worst = 0, worstReciprocal = 0; int notRounded = 0, differ = 0; string first = "";
            for (int i = 0; i < n; i++)
            {
                double Off(float got, double exact)
                {
                    float rounded = (float)exact;
                    double off = Math.Abs(got - exact) / ((double)MathF.BitIncrement(MathF.Abs(rounded)) - MathF.Abs(rounded));
                    if (!(off <= 4) && first == "") first = $"{a[i]:R} / {b[i]:R}: {got:R} instead of {rounded:R}";
                    return double.IsNaN(off) ? double.PositiveInfinity : off;
                }
                worst = Math.Max(worst, Off(fast[i], (double)a[i] / b[i]));
                worstReciprocal = Math.Max(worstReciprocal, Off(reciprocal[i], 1.0 / b[i]));
                if (plain[i] != a[i] / b[i]) notRounded++;
                if (plain[i] != fast[i]) differ++;
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} ({BackendName}) Fast.Div: {worst:F2} ulp at worst, 1 / x {worstReciprocal:F2}, {differ} of {n} differ from the plain division");
            if (first != "") throw new Exception($"{accelerator.AcceleratorType}: Fast.Div more than 4 ulp off, first {first}");
            if (notRounded > 0 && accelerator is not global::ILGPU.Runtime.OpenCL.CLAccelerator { Device: global::ILGPU.Runtime.OpenCL.CLDevice { SupportsCorrectlyRoundedDivideSqrt: false } }) throw new Exception($"{accelerator.AcceleratorType}: {notRounded} plain divisions beside it are not .NET's");
        });
    }
}
