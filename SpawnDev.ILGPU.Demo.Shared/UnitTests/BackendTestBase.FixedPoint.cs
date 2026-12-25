using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms.FixedPrecision;
using ILGPU.Algorithms.Vectors;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Fixed-point numbers in kernels: made from integers (the integer was taken as the raw value: (FixedInt2DP)21 was 0.21) and from floats (5.29 became 5.28: 0.29 * 100 was cut off, not rounded),
    // and the Min, Max and Abs of their vectors, which went through that conversion. Text and the other types on the host: FixedPointTests in SpawnDev.ILGPU.DemoConsole.
    public abstract partial class BackendTestBase
    {
        const int FixedPointResults = 10;

        static void FixedPointValues(int a, float f, Span<long> r)
        {
            var x = new FixedInt2DPx2(new FixedInt2DP(a), new FixedInt2DP(-a)); var y = new FixedInt2DPx2(new FixedInt2DP(7), new FixedInt2DP(-7));
            r[0] = ((FixedInt2DP)a).RawValue; r[1] = ((FixedInt4DP)(short)a).RawValue; r[2] = ((FixedLong2DP)a).RawValue; r[3] = ((FixedLong8DP)(ushort)a).RawValue;
            r[4] = ((FixedInt2DP)f).RawValue; r[5] = ((FixedInt4DP)f).RawValue;
            r[6] = FixedInt2DPx2.Min(x, y).X.RawValue; r[7] = FixedInt2DPx2.Max(x, y).Y.RawValue; r[8] = FixedInt2DPx2.Abs(x).Y.RawValue;
            r[9] = ((int)(FixedInt2DP)a) * 10 + (FixedInt2DPx2.IsInteger(x) ? 1 : 0) + (FixedInt2DPx2.IsOddInteger(x) ? 2 : 0) + (Int32x2.IsNormal(new Int32x2(a, 3)) ? 4 : 0);
        }

        static void FixedPointKernel(Index1D i, ArrayView<int> a, ArrayView<float> f, ArrayView<long> o)
        {
            var x = new FixedInt2DPx2(new FixedInt2DP(a[i]), new FixedInt2DP(-a[i])); var y = new FixedInt2DPx2(new FixedInt2DP(7), new FixedInt2DP(-7)); int k = i * FixedPointResults;
            o[k] = ((FixedInt2DP)a[i]).RawValue; o[k + 1] = ((FixedInt4DP)(short)a[i]).RawValue; o[k + 2] = ((FixedLong2DP)a[i]).RawValue; o[k + 3] = ((FixedLong8DP)(ushort)a[i]).RawValue;
            o[k + 4] = ((FixedInt2DP)f[i]).RawValue; o[k + 5] = ((FixedInt4DP)f[i]).RawValue;
            o[k + 6] = FixedInt2DPx2.Min(x, y).X.RawValue; o[k + 7] = FixedInt2DPx2.Max(x, y).Y.RawValue; o[k + 8] = FixedInt2DPx2.Abs(x).Y.RawValue;
            o[k + 9] = ((int)(FixedInt2DP)a[i]) * 10 + (FixedInt2DPx2.IsInteger(x) ? 1 : 0) + (FixedInt2DPx2.IsOddInteger(x) ? 2 : 0) + (Int32x2.IsNormal(new Int32x2(a[i], 3)) ? 4 : 0);
        }

        static int VectorEqualityValue(int a, int b)
        {
            float x = Interop.IntAsFloat((uint)a), y = Interop.IntAsFloat((uint)b);
            return (new Int32x2(a, 5) == new Int32x2(b, 5) ? 1 : 0) | (new Float32x4(1f, x, 2f, 3f) == new Float32x4(1f, y, 2f, 3f) ? 2 : 0) | (new FixedInt2DPx2(new FixedInt2DP(a), new FixedInt2DP(1)) != new FixedInt2DPx2(new FixedInt2DP(b), new FixedInt2DP(1)) ? 4 : 0)
                | (new FixedInt2DP(a) == new FixedInt2DP(b) ? 8 : 0) | (Int32x2.IsZero(new Int32x2(a, b)) ? 16 : 0) | (FixedInt2DPx2.One == new FixedInt2DPx2(new FixedInt2DP(100), new FixedInt2DP(100)) ? 32 : 0);
        }

        static void VectorEqualityKernel(Index1D i, ArrayView<int> values, ArrayView<int> o) => o[i] = VectorEqualityValue(values[i / (int)values.Length], values[i % (int)values.Length]);

        [TestMethod]
        public async Task Vectors_EqualityInKernels() => await RunTest(async accelerator =>
        {
            int[] v = { 0, 1, -1, 100, (int)Interop.FloatAsInt(1f), (int)Interop.FloatAsInt(-1f), (int)Interop.FloatAsInt(float.NaN), (int)Interop.FloatAsInt(float.PositiveInfinity) }; int n = v.Length;
            using var values = accelerator.Allocate1D(v); using var o = accelerator.Allocate1D<int>(n * n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(VectorEqualityKernel)(n * n, values.View, o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < got.Length; i++)
            {
                int a = v[i / n], b = v[i % n], want = (a == b ? 1 | 8 : 4) | (Interop.IntAsFloat((uint)a).Equals(Interop.IntAsFloat((uint)b)) ? 2 : 0) | (a == 0 && b == 0 ? 16 : 0) | 32; // two NaNs are equal here
                if (VectorEqualityValue(a, b) != want) throw new Exception($"host: {a}, {b} gives {VectorEqualityValue(a, b)}, expected {want}");
                bool tiny = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL && (float.IsSubnormal(Interop.IntAsFloat((uint)a)) || float.IsSubnormal(Interop.IntAsFloat((uint)b)));
                if (tiny) { got[i] &= ~2; want &= ~2; }     // a shader may take the smallest floats for zero
                if (got[i] != want) throw new Exception($"{a}, {b} gives {got[i]}, expected {want}");
            }
        });

        [TestMethod]
        public async Task FixedPoint_ConversionsInKernels() => await RunTest(async accelerator =>
        {
            const int n = 1000;
            var a = new int[n]; var f = new float[n];
            for (int i = 0; i < n; i++) { a[i] = i * 100 / 3 - 9000; f[i] = (i - 500) / 100f; }
            using var da = accelerator.Allocate1D(a); using var df = accelerator.Allocate1D(f); using var o = accelerator.Allocate1D<long>(n * FixedPointResults);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<long>>(FixedPointKernel)(n, da.View, df.View, o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<long>(); var want = new long[FixedPointResults];
            for (int i = 0; i < n; i++)
            {
                FixedPointValues(a[i], f[i], want);
                if (want[0] != a[i] * 100L || want[4] != i - 500) throw new Exception($"host: {a[i]} gives the raw value {want[0]}, {f[i]} gives {want[4]}");
                for (int k = 0; k < FixedPointResults; k++)
                    if (got[i * FixedPointResults + k] != want[k]) throw new Exception($"result {k} of a = {a[i]}, f = {f[i]:R}: {got[i * FixedPointResults + k]}, host {want[k]}");
            }
        });
    }
}
