using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void Atan2SignedZeroKernel(Index1D i, ArrayView<float> y, ArrayView<float> x, ArrayView<float> result, ArrayView<uint> yBits)
        {
            result[i] = MathF.Atan2(y[i], x[i]);
            yBits[i] = Interop.FloatAsInt(y[i]);
        }

        /// <summary>
        /// MathF.Atan2 with signed zeros, bit for bit as .NET where the result is a zero and within 4 ulp elsewhere: atan2(-0, -1)
        /// is -pi, atan2(+0, -1) +pi (the DC and Nyquist bins of a real signal's STFT land there). On Apple WebGL -0 gave +pi
        /// (SpawnDev.ILGPU.ML, Tuvok 2026-12-16). The message names the bits the kernel loaded, so a sign lost on the way in
        /// shows as such.
        /// </summary>
        [TestMethod]
        public async Task Atan2_SignedZeros_MatchHost() => await RunTest(async accelerator =>
        {
            float[] ys = { 0f, -0f, 0f, -0f, 0f, -0f, 0f, -0f, 1f, -1f, 2.5f, -3f, 1e-8f, -1e-8f };
            float[] xs = { -1f, -1f, 1f, 1f, 0f, 0f, -0f, -0f, 0f, 0f, -0f, 0.5f, -1e-8f, -2f };
            int n = ys.Length;
            using var y = accelerator.Allocate1D(ys);
            using var x = accelerator.Allocate1D(xs);
            using var r = accelerator.Allocate1D<float>(n);
            using var b = accelerator.Allocate1D<uint>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<uint>>(Atan2SignedZeroKernel)(
                n, y.View, x.View, r.View, b.View);
            await accelerator.SynchronizeAsync();
            var got = await r.CopyToHostAsync();
            var bits = await b.CopyToHostAsync();
            var bad = new List<string>();
            for (int i = 0; i < n; i++)
            {
                float want = MathF.Atan2(ys[i], xs[i]);
                bool ok = want == 0 ? BitConverter.SingleToInt32Bits(got[i]) == BitConverter.SingleToInt32Bits(want)
                                    : MathF.Abs(got[i] - want) <= 4 * MathF.BitIncrement(MathF.Abs(want)) - 4 * MathF.Abs(want);
                uint wantBits = BitConverter.SingleToUInt32Bits(ys[i]);
                if (!ok || bits[i] != wantBits)
                    bad.Add($"atan2({ys[i]:R}, {xs[i]:R}) = {got[i]:R}, expected {want:R}{(bits[i] != wantBits ? $" (the kernel loaded y as 0x{bits[i]:X8}, uploaded 0x{wantBits:X8})" : "")}");
            }
            if (bad.Count > 0) throw new Exception($"{accelerator.AcceleratorType}: {string.Join("; ", bad)}");
        });

        static void Atan2PairsKernel(Index1D i, ArrayView<float> v, ArrayView<float> result, int n) => result[i] = MathF.Atan2(v[i.X / n], v[i.X % n]);

        static void Atan2PairsDoubleKernel(Index1D i, ArrayView<double> v, ArrayView<double> result, int n) => result[i] = Math.Atan2(v[i.X / n], v[i.X % n]);

        /// <summary>
        /// Atan2 of all pairs of zeros, infinities, NaN, subnormal, very large and very small numbers, and of the pairs around the
        /// places where its formula changes (7/16, 11/16, 1), in all four quadrants. It compares, scales and adds the
        /// coordinates before it divides, which must not overflow or lose a subnormal number.
        /// </summary>
        [TestMethod]
        public async Task Atan2_PairsOfSpecialNumbers_MatchHost() => await RunTest(async accelerator =>
        {
            var numbers = new List<float> { 0f, float.PositiveInfinity, float.NaN, float.Epsilon, 3e-45f, 5e-41f, 1e-40f, 1.1754944e-38f, 2e-38f, 1.0842022e-19f, 1.0842021e-19f, 1e-30f, 1e30f, 1.7e38f, 2.4e38f, float.MaxValue };
            foreach (float edge in new[] { 0.000244140625f, 0.4375f, 0.6875f, 1f, 1.4545455f, 2.2857144f, 4096f }) { numbers.Add(MathF.BitDecrement(edge)); numbers.Add(edge); numbers.Add(MathF.BitIncrement(edge)); }
            float[] vs = numbers.Concat(numbers.Where(v => !float.IsNaN(v)).Select(v => -v)).ToArray();
            int n = vs.Length; var bad = new List<string>();
            using (var v = accelerator.Allocate1D(vs)) using (var r = accelerator.Allocate1D<float>(n * n))
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, int>(Atan2PairsKernel)(n * n, v.View, r.View, n);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                for (int i = 0; i < n * n; i++)
                {
                    float y = vs[i / n], x = vs[i % n]; double want = Math.Atan2(y, x), size = Math.Abs(want), ulp = MathF.BitIncrement((float)size) - (float)size;
                    // a GPU may take a subnormal result for 0
                    bool ok = double.IsNaN(want) ? float.IsNaN(got[i]) : Math.Abs(got[i] - want) <= 2 * ulp || (size < 1.1754944e-38 && got[i] == 0);
                    if (!ok && bad.Count < 12) bad.Add($"atan2({y:R}, {x:R}) = {got[i]:R}, expected {(float)want:R}");
                }
            }
            // the browsers' GPU backends emulate double with a function of their own
            if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.WebGL) && accelerator.Capabilities is not global::ILGPU.Runtime.OpenCL.CLCapabilityContext { Float64: false })
            {
                double[] ds = vs.Select(v => (double)v).Concat(new[] { double.Epsilon, -double.Epsilon, 1e-310, -3e-310, 2.2250738585072014E-308, 1e-280, -1.1e-280, 1e300, 1.7e308, -double.MaxValue, 7.450580596923828e-09, 7.450580596923827e-09 }).ToArray();
                int m = ds.Length;
                using var v = accelerator.Allocate1D(ds); using var r = accelerator.Allocate1D<double>(m * m);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, int>(Atan2PairsDoubleKernel)(m * m, v.View, r.View, m);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                for (int i = 0; i < m * m; i++)
                {
                    double y = ds[i / m], x = ds[i % m], want = Math.Atan2(y, x), size = Math.Abs(want);
                    bool ok = double.IsNaN(want) ? double.IsNaN(got[i]) : Math.Abs(got[i] - want) <= 3 * (Math.BitIncrement(size) - size);
                    if (!ok && bad.Count < 24) bad.Add($"double atan2({y:R}, {x:R}) = {got[i]:R}, expected {want:R}");
                }
            }
            if (bad.Count > 0) throw new Exception($"{accelerator.AcceleratorType}: {string.Join("; ", bad)}");
        });

        static void SignOfZeroKernel(Index1D i, ArrayView<float> v, ArrayView<int> negative, ArrayView<float> reciprocal)
        {
            float x = v[i];
            negative[i] = x < 0f || (x == 0f && 1f / x < 0f) ? 1 : 0;   // the textbook test for a negative zero
            reciprocal[i] = x == 0f ? 1f / x : 0f;
        }

        /// <summary>
        /// <c>x == 0f &amp;&amp; 1f / x &lt; 0f</c> finds a negative zero, as in .NET. On Apple WebGL it did not (the hand-written atan2 of
        /// SpawnDev.ILGPU.ML gave +pi for atan2(-0, -1), Tuvok 2026-12-16).
        /// </summary>
        [TestMethod]
        public async Task NegativeZero_ByTheSignOfItsReciprocal_MatchesHost() => await RunTest(async accelerator =>
        {
            float[] vs = { 0f, -0f, 1f, -1f, float.Epsilon, -1e-30f, -0f, 0f };
            int n = vs.Length;
            using var v = accelerator.Allocate1D(vs);
            using var neg = accelerator.Allocate1D<int>(n);
            using var rec = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>>(SignOfZeroKernel)(n, v.View, neg.View, rec.View);
            await accelerator.SynchronizeAsync();
            var gotNeg = await neg.CopyToHostAsync();
            var gotRec = await rec.CopyToHostAsync();
            var bad = new List<string>();
            for (int i = 0; i < n; i++)
            {
                int wantNeg = vs[i] < 0f || (vs[i] == 0f && 1f / vs[i] < 0f) ? 1 : 0;
                float wantRec = vs[i] == 0f ? 1f / vs[i] : 0f;
                // a GPU that flushes subnormals sees float.Epsilon as 0: its reciprocal is then +infinity
                bool recOk = gotRec[i] == wantRec || (vs[i] == float.Epsilon && float.IsPositiveInfinity(gotRec[i]));
                if (gotNeg[i] != wantNeg || !recOk)
                    bad.Add($"v = {vs[i]:R}: negative {gotNeg[i]} (expected {wantNeg}), 1 / v {gotRec[i]:R} (expected {wantRec:R})");
            }
            if (bad.Count > 0) throw new Exception($"{accelerator.AcceleratorType}: {string.Join("; ", bad)}");
        });
    }
}
