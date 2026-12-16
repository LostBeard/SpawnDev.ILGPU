using System;
using System.Collections.Generic;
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
