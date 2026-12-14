using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // IntrinsicMath.Fast.Exp: the hardware exp chosen per call (attention / softmax; MathF.Exp stays accurate). Its
    // documented bound: exp2's own few ulp plus the rounding of x log2 e (and of log2 e itself): 4 + 1.25 |x| ulp against
    // float64 on every lane, over a dense sweep of [-87, 88] and of the attention range [-20, 0]. A result in the
    // subnormal range may come back as 0 (flush).
    public abstract partial class BackendTestBase
    {
        public static void FastExpKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = IntrinsicMath.Fast.Exp(x[i]);

        [TestMethod]
        public async Task FastExp_WithinBound() => await RunTest(async accelerator =>
        {
            var xs = new List<float> { 0f, -0f, 1f, -1f, 0.5f, -20f, 88f, -87f, 88.7f, -103f, float.PositiveInfinity, float.NegativeInfinity };
            for (int k = 0; k <= 175000; k++) xs.Add(-87f + k * 0.001f);       // [-87, 88]
            for (int k = 0; k <= 200000; k++) xs.Add(-20f + k * 0.0001f);      // [-20, 0]
            int n = xs.Count;
            using var dX = accelerator.Allocate1D(xs.ToArray());
            using var dO = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(FastExpKernel)(n, dX.View, dO.View);
            var got = await dO.CopyToHostAsync<float>();
            int bad = 0; string first = ""; double worstRatio = 0; float worstX = 0;
            for (int i = 0; i < n; i++)
            {
                float x = xs[i], g = got[i];
                float e = (float)Math.Exp(x);
                if (float.IsInfinity(e) || float.IsNaN(e) || e == 0)
                {
                    bool ok = BitConverter.SingleToInt32Bits(g) == BitConverter.SingleToInt32Bits(e) || (e == 0 && g >= 0 && g < 1e-37f);
                    if (!ok && bad++ == 0) first = $"Fast.Exp({x:R}) = {g:R}, expected {e:R}";
                    continue;
                }
                if (float.IsSubnormal(e) && g == 0) continue;                  // flushed
                long ulp = Math.Abs((long)BitConverter.SingleToInt32Bits(g) - BitConverter.SingleToInt32Bits(e));
                double limit = 4 + 1.25 * Math.Abs(x);   // measured worst 1.2 |x| on every lane, host included (2026-12-14)
                if (ulp / limit > worstRatio) { worstRatio = ulp / limit; worstX = x; }
                if (ulp > limit && bad++ == 0) first = $"Fast.Exp({x:R}) = {g:R}, expected {e:R} ({ulp} ulp, limit {limit:F1})";
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} ({BackendName}) Fast.Exp: worst error / limit {worstRatio:F2} at x={worstX:R} over {n} inputs");
            if (bad > 0)
                throw new Exception($"{accelerator.AcceleratorType}: Fast.Exp outside 4 + 1.25|x| ulp for {bad} of {n} inputs, first {first}");
        });
    }
}
