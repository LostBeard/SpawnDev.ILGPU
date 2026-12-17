using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // What an activation costs per element on Wasm, by the shape of the kernel around it. SpawnDev.ILGPU.ML's matrix multiply applies GELU in a
        // loop over the 32 elements its thread owns; there it took ~16 ns an element (12 threads), and exp alone costs 2.3 ns in MathCost_Report,
        // a kernel of one element per thread.

        // GELU with the 5-term erf (Abramowitz and Stegun 7.1.26)
        static float ActivationGelu(float x)
        {
            if (x > 10f) return x;
            if (x < -10f) return 0f;
            float z = x * 0.7071067811865475f, az = z < 0f ? -z : z, t = 1f / (1f + 0.3275911f * az);
            float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
            float tail = (0.254829592f * t + -0.284496736f * t2 + 1.421413741f * t3 + -1.453152027f * t4 + 1.061405429f * t5) * MathF.Exp(-az * az);
            float erf = z < 0f ? -(1f - tail) : 1f - tail;
            return 0.5f * x * (1f + erf);
        }

        static void ActivationGeluPerThread(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = ActivationGelu(x[i]);
        static void ActivationGeluBlock32(Index1D i, ArrayView<float> x, ArrayView<float> y) { int o = i * 32; for (int j = 0; j < 32; j++) y[o + j] = ActivationGelu(x[o + j]); }
        static void ActivationExpPerThread(Index1D i, ArrayView<float> x, ArrayView<float> y) { float v = x[i]; y[i] = MathF.Exp(-v * v); }
        static void ActivationExpBlock32(Index1D i, ArrayView<float> x, ArrayView<float> y) { int o = i * 32; for (int j = 0; j < 32; j++) { float v = x[o + j]; y[o + j] = MathF.Exp(-v * v); } }
        static void ActivationCopyPerThread(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i];
        static void ActivationCopyBlock32(Index1D i, ArrayView<float> x, ArrayView<float> y) { int o = i * 32; for (int j = 0; j < 32; j++) y[o + j] = x[o + j]; }

        /// <summary>Wasm: ns per element of GELU and exp, one element per thread and 32 per thread, with and without v128, for small and large inputs (report).</summary>
        [TestMethod(Timeout = 120000)]
        public async Task ActivationCost_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm kernel shapes");
            bool scalar = WasmBackend.ForceScalar;
            try
            {
                // the outputs of 15 x 640 x 1024 (a decoder step), 512 x 512 x 512 and 400 x 384 x 1536
                foreach (var (n, range) in new[] { (15360, 3f), (262144, 3f), (614400, 3f), (614400, 12f) })
                {
                    using var dx = accelerator.Allocate1D<float>(n); using var dy = accelerator.Allocate1D<float>(n);
                    var rnd = new Random(820); var x = new float[n];
                    for (int i = 0; i < n; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * range;
                    dx.CopyFromCPU(x); await accelerator.SynchronizeAsync();
                    float[]? gelu = null;
                    foreach (bool simd in new[] { true, false })
                    {
                        WasmBackend.ForceScalar = !simd;
                        accelerator.ClearCache(ClearCacheMode.Everything);
                        var line = new List<string>();
                        foreach (var (name, threads, body) in new (string, int, Action<Index1D, ArrayView<float>, ArrayView<float>>)[]
                        {
                            ("copy 1", n, ActivationCopyPerThread), ("copy 32", n / 32, ActivationCopyBlock32), ("exp 1", n, ActivationExpPerThread),
                            ("exp 32", n / 32, ActivationExpBlock32), ("GELU 1", n, ActivationGeluPerThread), ("GELU 32", n / 32, ActivationGeluBlock32),
                        })
                        {
                            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(body);
                            double best = double.MaxValue;
                            for (int rep = 0; rep < (n < 100000 ? 60 : 15); rep++)
                            {
                                var sw = System.Diagnostics.Stopwatch.StartNew();
                                k(accelerator.DefaultStream, threads, dx.View, dy.View);
                                await accelerator.SynchronizeAsync();
                                if (rep >= 5) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                            }
                            line.Add($"{name}: {best:F2} ms = {best * 1e6 / n:F1} ns");
                            if (!name.StartsWith("GELU")) continue;
                            var got = await dy.CopyToHostAsync();
                            gelu ??= got;
                            for (int i = 0; i < n; i++)
                                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(gelu[i]))
                                    throw new Exception($"{name}, v128 {simd}: GELU({x[i]:R}) = {got[i]:R}, another shape gives {gelu[i]:R}");
                        }
                        Console.WriteLine($"[report] activation cost, {n} elements, |x| < {range}, v128 {(simd ? "on" : "off")}, elements per thread: {string.Join("; ", line)}");
                    }
                }
            }
            finally { WasmBackend.ForceScalar = scalar; accelerator.ClearCache(ClearCacheMode.Everything); }
        });
    }
}
