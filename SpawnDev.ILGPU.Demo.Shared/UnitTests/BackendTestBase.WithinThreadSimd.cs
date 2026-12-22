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
        // Loops that work on a few neighbouring elements per thread. The Wasm backend joins four such statements into one v128
        // (WasmSlp.cs); every result must keep the bits of the scalar code, on every input.

        // the inner loop of SpawnDev.ILGPU.ML's WasmGemm: 8 sums of x * b[w + 0..7]
        static void SlpGemm8(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int w = i * 8, o = w;
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, c4 = 0f, c5 = 0f, c6 = 0f, c7 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[k];
                c0 = float.MultiplyAddEstimate(x, b[w + 0], c0); c1 = float.MultiplyAddEstimate(x, b[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, b[w + 2], c2); c3 = float.MultiplyAddEstimate(x, b[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, b[w + 4], c4); c5 = float.MultiplyAddEstimate(x, b[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, b[w + 6], c6); c7 = float.MultiplyAddEstimate(x, b[w + 7], c7);
                w += N;
            }
            c[o + 0] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = c4; c[o + 5] = c5; c[o + 6] = c6; c[o + 7] = c7;
        }

        // five sums (one is left over), written in a mixed order, different entry values, all four operations
        static void SlpMixed5(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int w = i * 8;
            float c2 = a[2], c0 = a[0], c3 = 4f, c1 = a[1] * 2f, c4 = -0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[k];
                c3 = (c3 - x * b[w + 3]) / 1.5f + x; c1 = (c1 - x * b[w + 1]) / 1.5f + x; c4 = (c4 - x * b[w + 4]) / 1.5f + x;
                c0 = (c0 - x * b[w + 0]) / 1.5f + x; c2 = (c2 - x * b[w + 2]) / 1.5f + x;
                w += N;
            }
            int o = i * 8;
            c[o] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = c4; c[o + 5] = c0 + c1 + c2 + c3 + c4;
        }

        // the buffer read is also written, between the loads: grouping the four loads would read the new value
        static void SlpStoreBetweenLoads(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int o = i * 8;
            for (int j = 0; j < 8; j++) c[o + j] = b[o + j];
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[k];
                c0 += x * c[o + 0];
                c[o + 2] = c0 * 0.25f;
                c1 += x * c[o + 1]; c2 += x * c[o + 2]; c3 += x * c[o + 3];
            }
            c[o + 4] = c0; c[o + 5] = c1; c[o + 6] = c2; c[o + 7] = c3;
        }

        // sums read in a branch inside the loop and after it; a nested loop; sums that feed each other (not four equal statements)
        static void SlpUsesAndNesting(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int o = i * 8;
            float best = float.NegativeInfinity, total = 0f;
            for (int r = 0; r < 3; r++)
            {
                int w = o + r;
                float c0 = r, c1 = r, c2 = r, c3 = r;
                for (int k = 0; k < K; k++)
                {
                    float x = a[k];
                    c0 += x * b[w + 0]; c1 += x * b[w + 1]; c2 += x * b[w + 2]; c3 += x * b[w + 3];
                    if (c2 > best) best = c2;
                    w += N;
                }
                total += c0 - c1 + c2 * c3;
            }
            float p = 1f, q = 2f, s = 3f, t = 4f;
            for (int k = 0; k < K; k++) { float old = p; p = q + a[k]; q = s * 0.5f; s = t - a[k]; t = old; }
            c[o] = best; c[o + 1] = total; c[o + 2] = p; c[o + 3] = q; c[o + 4] = s; c[o + 5] = t;
        }

        // one group's shared factor is a sum of another group, with that group declared after (s) and before (t) it
        static void SlpSharedFactorIsASum(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int w = i * 8, o = w;
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            float c0 = 1f, c1 = 2f, c2 = 3f, c3 = 4f;
            float t0 = 0f, t1 = 0f, t2 = 0f, t3 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[k];
                s0 = s0 * 0.5f + c1 * b[w + 0]; s1 = s1 * 0.5f + c1 * b[w + 1]; s2 = s2 * 0.5f + c1 * b[w + 2]; s3 = s3 * 0.5f + c1 * b[w + 3];
                t0 = t0 * 0.25f + c2 * b[w + 4]; t1 = t1 * 0.25f + c2 * b[w + 5]; t2 = t2 * 0.25f + c2 * b[w + 6]; t3 = t3 * 0.25f + c2 * b[w + 7];
                c0 += x * b[w + 0]; c1 += x * b[w + 1]; c2 += x * b[w + 2]; c3 += x * b[w + 3];
                w += N;
            }
            c[o + 0] = s0 + t0; c[o + 1] = s1 + t1; c[o + 2] = s2 + t2; c[o + 3] = s3 + t3;
            c[o + 4] = c0; c[o + 5] = c1; c[o + 6] = c2; c[o + 7] = c3;
        }

        // a loop of one block whose plain variable keeps the sum of the round before, while the new sum is read in the same block
        static void SlpPreviousSum(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int w = i * 8, o = w, k = 0;
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, before0 = 1f, before3 = 2f, total = 0f;
            do
            {
                float x = a[k];
                c0 += x * b[w + 0]; c1 += x * b[w + 1]; c2 += x * b[w + 2]; c3 += x * b[w + 3];
                total = total * 0.5f + c0 * before0 - c3 * before3;
                before0 = c0; before3 = c3;
                w += N; k++;
            } while (k < K);
            c[o + 0] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = total; c[o + 5] = before0; c[o + 6] = before3;
        }

        static readonly Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>[] SlpKernels =
            { SlpGemm8, SlpMixed5, SlpStoreBetweenLoads, SlpUsesAndNesting, SlpSharedFactorIsASum, SlpPreviousSum };

        static async Task<float[]> SlpRun(Accelerator accelerator, int which, float[] a, float[] b, int K, int N, int threads)
        {
            using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b);
            using var dc = accelerator.Allocate1D<float>(threads * 8); dc.MemSetToZero();
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(SlpKernels[which]);
            k(accelerator.DefaultStream, threads, da.View, db.View, dc.View, K, N);
            await accelerator.SynchronizeAsync();
            return await dc.CopyToHostAsync();
        }

        /// <summary>Four neighbouring sums per thread: finite inputs against the host, with the tolerance a fused multiply-add needs elsewhere.</summary>
        [TestMethod]
        public async Task WithinThreadSimd_NeighbouringSums_MatchHost() => await RunTest(async accelerator =>
        {
            const int K = 23, threads = 6, N = threads * 8 + 5;
            var rnd = new Random(817);
            var a = new float[K]; var b = new float[K * N + 16];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1);
            for (int i = 0; i < b.Length; i++) b[i] = (float)(rnd.NextDouble() * 2 - 1);
            var got = await SlpRun(accelerator, 0, a, b, K, N, threads);
            for (int o = 0; o < got.Length; o++)
            {
                double want = 0; for (int k = 0; k < K; k++) want += (double)a[k] * b[k * N + o];
                if (!(Math.Abs(got[o] - want) < 1e-4)) throw new Exception($"sum {o}: {got[o]}, expected {want}");
            }
        });

        /// <summary>
        /// Wasm requires SIMD: the question put to the browser, for a .NET build that has no SIMD itself, gets the answer of this build,
        /// which has it; and kernels use it. A wrong "no" would take the Wasm backend away.
        /// </summary>
        [TestMethod]
        public async Task WasmSimd_IsRequiredAndDetected() => await RunTest(accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("the Wasm backend's requirement");
            if (!System.Runtime.Intrinsics.Wasm.PackedSimd.IsSupported) throw new Exception("this Blazor build has no SIMD");
            if (!WasmBackend.EngineAcceptsWasmSimd()) throw new Exception("the browser runs a SIMD build but refused the v128 module of the check");
            if (!WasmBackend.RuntimeSupportsWasmSimd) throw new Exception("RuntimeSupportsWasmSimd is false in a browser with v128");
            if (!WasmBackend.ForceScalar && !WasmBackend.EffectiveWasmSimd) throw new Exception("kernels are compiled without v128");
            return Task.CompletedTask;
        });

        /// <summary>
        /// Wasm: the joined code gives the bits of the scalar code, for ordinary values and for NaN, infinities, signed zeros and subnormals; it
        /// is used for the matrix loop, and not where a store stands between the loads.
        /// </summary>
        [TestMethod]
        public async Task WithinThreadSimd_SameBitsAsScalar() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm code generation");
            if (!WasmBackend.EffectiveWasmSimd) throw new UnsupportedTestException("this engine has no v128");
            const int K = 23, threads = 6, N = threads * 8 + 5;
            float[] odd = { float.NaN, float.PositiveInfinity, float.NegativeInfinity, -0f, 0f, 1e-42f, -1e-42f, float.MaxValue, 1f, -1f };
            var rnd = new Random(818);
            var errors = new List<string>(); var report = new List<string>();
            bool was = WasmBackend.WithinThreadSimd;
            try
            {
                for (int which = 0; which < SlpKernels.Length; which++)
                {
                    var results = new float[2][][]; int[] packs = new int[2];
                    var inputs = new List<(float[] A, float[] B)>();
                    for (int set = 0; set < 3; set++)
                    {
                        var a = new float[K]; var b = new float[K * N + 16];
                        for (int i = 0; i < a.Length; i++) a[i] = set == 1 && rnd.Next(6) == 0 ? odd[rnd.Next(odd.Length)] : (float)(rnd.NextDouble() * 2 - 1);
                        for (int i = 0; i < b.Length; i++) b[i] = set >= 1 && rnd.Next(40) == 0 ? odd[rnd.Next(odd.Length)] : (float)(rnd.NextDouble() * 2 - 1);
                        inputs.Add((a, b));
                    }
                    for (int mode = 0; mode < 2; mode++)
                    {
                        WasmBackend.WithinThreadSimd = mode == 1;
                        accelerator.ClearCache(ClearCacheMode.Everything);
                        global::SpawnDev.ILGPU.ShaderArtifactCache.Clear(); // a kernel another test compiled would add no packs
                        int before = WasmBackend.WithinThreadSimdPackCount;
                        results[mode] = new float[inputs.Count][];
                        for (int set = 0; set < inputs.Count; set++) results[mode][set] = await SlpRun(accelerator, which, inputs[set].A, inputs[set].B, K, N, threads);
                        packs[mode] = WasmBackend.WithinThreadSimdPackCount - before;
                    }
                    report.Add($"kernel {which}: {packs[1]} packs");
                    if (packs[0] != 0) errors.Add($"kernel {which}: {packs[0]} packs with the switch off");
                    if (which != 2 && packs[1] == 0) errors.Add($"kernel {which}: nothing was joined");
                    if (which == 2 && packs[1] != 0) errors.Add("kernel 2: loads were joined across a store");
                    for (int set = 0; set < inputs.Count; set++)
                        for (int i = 0; i < results[0][set].Length; i++)
                        {
                            float x = results[0][set][i], y = results[1][set][i];
                            if (BitConverter.SingleToInt32Bits(x) != BitConverter.SingleToInt32Bits(y) && !(float.IsNaN(x) && float.IsNaN(y)))
                            { errors.Add($"kernel {which}, inputs {set}, value {i}: {y:R} instead of {x:R}"); break; }
                        }
                }
            }
            finally { WasmBackend.WithinThreadSimd = was; accelerator.ClearCache(ClearCacheMode.Everything); }
            Console.WriteLine("[report] within-thread SIMD: " + string.Join(", ", report));
            if (errors.Count > 0) throw new Exception(string.Join("; ", errors));
        });

        // C[M, N] = A[M, K] x B[K, N], 8 (the shape of SpawnDev.ILGPU.ML's WasmGemm), 16 and 32 columns per thread; N a multiple of them
        static void SlpMatMul8(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int blocks = N / 8, row = i / blocks, w = (i - row * blocks) * 8, o = row * N + w, from = row * K;
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, c4 = 0f, c5 = 0f, c6 = 0f, c7 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[from + k];
                c0 = float.MultiplyAddEstimate(x, b[w + 0], c0); c1 = float.MultiplyAddEstimate(x, b[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, b[w + 2], c2); c3 = float.MultiplyAddEstimate(x, b[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, b[w + 4], c4); c5 = float.MultiplyAddEstimate(x, b[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, b[w + 6], c6); c7 = float.MultiplyAddEstimate(x, b[w + 7], c7);
                w += N;
            }
            c[o + 0] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = c4; c[o + 5] = c5; c[o + 6] = c6; c[o + 7] = c7;
        }

        static void SlpMatMul16(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int blocks = N / 16, row = i / blocks, w = (i - row * blocks) * 16, o = row * N + w, from = row * K;
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, c4 = 0f, c5 = 0f, c6 = 0f, c7 = 0f, c8 = 0f, c9 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c14 = 0f, c15 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[from + k];
                c0 = float.MultiplyAddEstimate(x, b[w + 0], c0); c1 = float.MultiplyAddEstimate(x, b[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, b[w + 2], c2); c3 = float.MultiplyAddEstimate(x, b[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, b[w + 4], c4); c5 = float.MultiplyAddEstimate(x, b[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, b[w + 6], c6); c7 = float.MultiplyAddEstimate(x, b[w + 7], c7);
                c8 = float.MultiplyAddEstimate(x, b[w + 8], c8); c9 = float.MultiplyAddEstimate(x, b[w + 9], c9);
                c10 = float.MultiplyAddEstimate(x, b[w + 10], c10); c11 = float.MultiplyAddEstimate(x, b[w + 11], c11);
                c12 = float.MultiplyAddEstimate(x, b[w + 12], c12); c13 = float.MultiplyAddEstimate(x, b[w + 13], c13);
                c14 = float.MultiplyAddEstimate(x, b[w + 14], c14); c15 = float.MultiplyAddEstimate(x, b[w + 15], c15);
                w += N;
            }
            c[o + 0] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = c4; c[o + 5] = c5; c[o + 6] = c6; c[o + 7] = c7;
            c[o + 8] = c8; c[o + 9] = c9; c[o + 10] = c10; c[o + 11] = c11; c[o + 12] = c12; c[o + 13] = c13; c[o + 14] = c14; c[o + 15] = c15;
        }

        static void SlpMatMul32(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> c, int K, int N)
        {
            int blocks = N / 32, row = i / blocks, w = (i - row * blocks) * 32, o = row * N + w, from = row * K;
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, c4 = 0f, c5 = 0f, c6 = 0f, c7 = 0f, c8 = 0f, c9 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c14 = 0f, c15 = 0f, c16 = 0f, c17 = 0f, c18 = 0f, c19 = 0f, c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c24 = 0f, c25 = 0f, c26 = 0f, c27 = 0f, c28 = 0f, c29 = 0f, c30 = 0f, c31 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = a[from + k];
                c0 = float.MultiplyAddEstimate(x, b[w + 0], c0); c1 = float.MultiplyAddEstimate(x, b[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, b[w + 2], c2); c3 = float.MultiplyAddEstimate(x, b[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, b[w + 4], c4); c5 = float.MultiplyAddEstimate(x, b[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, b[w + 6], c6); c7 = float.MultiplyAddEstimate(x, b[w + 7], c7);
                c8 = float.MultiplyAddEstimate(x, b[w + 8], c8); c9 = float.MultiplyAddEstimate(x, b[w + 9], c9);
                c10 = float.MultiplyAddEstimate(x, b[w + 10], c10); c11 = float.MultiplyAddEstimate(x, b[w + 11], c11);
                c12 = float.MultiplyAddEstimate(x, b[w + 12], c12); c13 = float.MultiplyAddEstimate(x, b[w + 13], c13);
                c14 = float.MultiplyAddEstimate(x, b[w + 14], c14); c15 = float.MultiplyAddEstimate(x, b[w + 15], c15);
                c16 = float.MultiplyAddEstimate(x, b[w + 16], c16); c17 = float.MultiplyAddEstimate(x, b[w + 17], c17);
                c18 = float.MultiplyAddEstimate(x, b[w + 18], c18); c19 = float.MultiplyAddEstimate(x, b[w + 19], c19);
                c20 = float.MultiplyAddEstimate(x, b[w + 20], c20); c21 = float.MultiplyAddEstimate(x, b[w + 21], c21);
                c22 = float.MultiplyAddEstimate(x, b[w + 22], c22); c23 = float.MultiplyAddEstimate(x, b[w + 23], c23);
                c24 = float.MultiplyAddEstimate(x, b[w + 24], c24); c25 = float.MultiplyAddEstimate(x, b[w + 25], c25);
                c26 = float.MultiplyAddEstimate(x, b[w + 26], c26); c27 = float.MultiplyAddEstimate(x, b[w + 27], c27);
                c28 = float.MultiplyAddEstimate(x, b[w + 28], c28); c29 = float.MultiplyAddEstimate(x, b[w + 29], c29);
                c30 = float.MultiplyAddEstimate(x, b[w + 30], c30); c31 = float.MultiplyAddEstimate(x, b[w + 31], c31);
                w += N;
            }
            c[o + 0] = c0; c[o + 1] = c1; c[o + 2] = c2; c[o + 3] = c3; c[o + 4] = c4; c[o + 5] = c5; c[o + 6] = c6; c[o + 7] = c7;
            c[o + 8] = c8; c[o + 9] = c9; c[o + 10] = c10; c[o + 11] = c11; c[o + 12] = c12; c[o + 13] = c13; c[o + 14] = c14; c[o + 15] = c15;
            c[o + 16] = c16; c[o + 17] = c17; c[o + 18] = c18; c[o + 19] = c19; c[o + 20] = c20; c[o + 21] = c21; c[o + 22] = c22; c[o + 23] = c23;
            c[o + 24] = c24; c[o + 25] = c25; c[o + 26] = c26; c[o + 27] = c27; c[o + 28] = c28; c[o + 29] = c29; c[o + 30] = c30; c[o + 31] = c31;
        }

        /// <summary>Wasm: the time of a matrix multiply with and without the joined statements (report; the results must be the same bits).</summary>
        [TestMethod(Timeout = 120000)]
        public async Task WithinThreadSimd_MatMul_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm code generation");
            if (!WasmBackend.EffectiveWasmSimd) throw new UnsupportedTestException("this engine has no v128");
            bool was = WasmBackend.WithinThreadSimd;
            var rnd = new Random(819);
            try
            {
                foreach (var (M, K, N) in new[] { (400, 384, 1536), (512, 512, 512), (15, 640, 1024) })
                {
                    var a = new float[M * K]; var b = new float[K * N];
                    for (int i = 0; i < a.Length; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1);
                    for (int i = 0; i < b.Length; i++) b[i] = (float)(rnd.NextDouble() * 2 - 1);
                    using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b); using var dc = accelerator.Allocate1D<float>(M * N);
                    double work = (double)M * K * N / 1e6;
                    float[]? first = null; var line = new List<string>();
                    foreach (var (cols, body) in new (int, Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>)[] { (8, SlpMatMul8), (16, SlpMatMul16), (32, SlpMatMul32) })
                    {
                        var kernels = new Action<AcceleratorStream, Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>[2];
                        for (int mode = 0; mode < 2; mode++)
                        {
                            WasmBackend.WithinThreadSimd = mode == 1;
                            kernels[mode] = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(body);
                        }
                        double[] ms = { double.MaxValue, double.MaxValue };
                        for (int rep = 0; rep < 40; rep++)
                        {
                            int mode = rep & 1;
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            kernels[mode](accelerator.DefaultStream, M * (N / cols), da.View, db.View, dc.View, K, N);
                            await accelerator.SynchronizeAsync();
                            if (rep >= 10) ms[mode] = Math.Min(ms[mode], sw.Elapsed.TotalMilliseconds);
                            if (rep < 2)
                            {
                                var got = await dc.CopyToHostAsync();
                                first ??= got;
                                for (int i = 0; i < got.Length; i++)
                                    if (BitConverter.SingleToInt32Bits(first[i]) != BitConverter.SingleToInt32Bits(got[i]))
                                        throw new Exception($"{M}x{K}x{N}, {cols} columns, joined {mode == 1}, element {i}: {got[i]:R} instead of {first[i]:R}");
                            }
                        }
                        line.Add($"{cols} columns {ms[0]:F1} -> {ms[1]:F1} ms ({work / ms[0]:F1} -> {work / ms[1]:F1})");
                    }
                    Console.WriteLine($"[report] matmul {M}x{K}x{N}, ms (billion multiply-adds/s): {string.Join("; ", line)}");
                }
            }
            finally { WasmBackend.WithinThreadSimd = was; }
        });

        /// <summary>Wasm: what the pass adds to the compile time of a kernel, for kernels it joins and kernels it only looks at (report).</summary>
        [TestMethod(Timeout = 120000)]
        public async Task WithinThreadSimd_CompileTime_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm code generation");
            if (!WasmBackend.EffectiveWasmSimd) throw new UnsupportedTestException("this engine has no v128");
            bool was = WasmBackend.WithinThreadSimd;
            try
            {
                var bodies = new (string Name, Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int> Body)[]
                    { ("8 sums", SlpGemm8), ("store between loads", SlpStoreBetweenLoads), ("nested", SlpUsesAndNesting), ("32 sums", SlpMatMul32) };
                var line = new List<string>();
                foreach (var (name, body) in bodies)
                {
                    var times = new List<double>[] { new(), new() };
                    for (int rep = 0; rep < 44; rep++)
                    {
                        int mode = rep & 1;
                        WasmBackend.WithinThreadSimd = mode == 1;
                        accelerator.ClearCache(ClearCacheMode.Everything);
                        global::SpawnDev.ILGPU.ShaderArtifactCache.Clear();
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(body);
                        if (rep >= 4) times[mode].Add(sw.Elapsed.TotalMilliseconds);
                        if (rep % 8 == 7) await Task.Yield();
                    }
                    foreach (var t in times) t.Sort();
                    line.Add($"{name} {times[0][times[0].Count / 2]:F2} -> {times[1][times[1].Count / 2]:F2} ms");
                }
                Console.WriteLine($"[report] compile time without -> with the within-thread pass (median of 20): {string.Join("; ", line)}");
            }
            finally { WasmBackend.WithinThreadSimd = was; accelerator.ClearCache(ClearCacheMode.Everything); }
        });

        /// <summary>Wasm: matrix multiply by the number of workers the dispatch gets (few threads, much work each; report, same bits).</summary>
        [TestMethod(Timeout = 120000)]
        public async Task WasmWorkers_HeavyThreads_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm worker sizing");
            int saved = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.NonBarrierMinItemsPerWorker;
            bool byCost = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost;
            bool inModule = global::SpawnDev.ILGPU.Wasm.Backend.WasmBackend.KernelLoopInModule;
            var rnd = new Random(821);
            try
            {
                foreach (var (M, K, N) in new[] { (512, 512, 512), (400, 384, 1536), (15, 640, 1024), (15, 64, 256) })
                {
                    var a = new float[M * K]; var b = new float[K * N];
                    for (int i = 0; i < a.Length; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1);
                    for (int i = 0; i < b.Length; i++) b[i] = (float)(rnd.NextDouble() * 2 - 1);
                    using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b); using var dc = accelerator.Allocate1D<float>(M * N);
                    var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(SlpMatMul32);
                    int items = M * (N / 32); float[]? first = null;
                    foreach (bool module in new[] { true, false, true, false }) // the item loop in the module and in the worker's JS
                    {
                        global::SpawnDev.ILGPU.Wasm.Backend.WasmBackend.KernelLoopInModule = module;
                        var line = new List<string>();
                        foreach (int workers in new[] { 0, 1, 2, 4, 6, 8, 10 })
                        {
                            global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = workers == 0 && byCost;
                            global::SpawnDev.ILGPU.Wasm.WasmAccelerator.NonBarrierMinItemsPerWorker = workers == 0 ? saved : (items + workers - 1) / workers;
                            double best = double.MaxValue;
                            for (int rep = 0; rep < 25; rep++)
                            {
                                var sw = System.Diagnostics.Stopwatch.StartNew();
                                k(accelerator.DefaultStream, items, da.View, db.View, dc.View, K, N);
                                await accelerator.SynchronizeAsync();
                                if (rep >= 5) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                            }
                            var got = await dc.CopyToHostAsync();
                            first ??= got;
                            for (int i = 0; i < got.Length; i++)
                                if (BitConverter.SingleToInt32Bits(first[i]) != BitConverter.SingleToInt32Bits(got[i]))
                                    throw new Exception($"{M}x{K}x{N}, {workers} workers, element {i}: {got[i]:R} instead of {first[i]:R}");
                            line.Add($"{(workers == 0 ? "default" : workers.ToString())}: {best:F2}");
                        }
                        Console.WriteLine($"[report] workers, matmul {M}x{K}x{N}, {items} threads, ms by workers, loop in {(module ? "the module" : "JS")}: {string.Join(", ", line)}");
                    }
                    global::SpawnDev.ILGPU.Wasm.Backend.WasmBackend.KernelLoopInModule = inModule; // the next shape loads its kernel with it
                }
            }
            finally
            {
                global::SpawnDev.ILGPU.Wasm.WasmAccelerator.NonBarrierMinItemsPerWorker = saved;
                global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = byCost;
                global::SpawnDev.ILGPU.Wasm.Backend.WasmBackend.KernelLoopInModule = inModule;
            }
        });

        /// <summary>
        /// Wasm: a kernel of few threads with much work each gets several workers once its time is known (it ran on one: the count went by the
        /// number of threads alone), a light one keeps one, and the results are the same bits. Also back to back, without waiting in between.
        /// </summary>
        [TestMethod(Timeout = 60000)]
        public async Task WasmWorkers_SizedByMeasuredWork() => await RunTest(async accelerator =>
        {
            if (accelerator is not global::SpawnDev.ILGPU.Wasm.WasmAccelerator wasm) throw new UnsupportedTestException("Wasm worker sizing");
            if (wasm.WorkerCount < 3) throw new UnsupportedTestException("needs 3 workers");
            const int M = 256, K = 512, N = 512, light = 64;
            var rnd = new Random(822); var a = new float[M * K]; var b = new float[K * N];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1);
            for (int i = 0; i < b.Length; i++) b[i] = (float)(rnd.NextDouble() * 2 - 1);
            using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b);
            using var first = accelerator.Allocate1D<float>(M * N); using var second = accelerator.Allocate1D<float>(M * N); using var small = accelerator.Allocate1D<float>(M * N);
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(SlpMatMul32);
            bool profile = global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled;
            async Task<long> Workers(Action launch)
            {
                long before = global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.WorkersUsed;
                launch();
                await accelerator.SynchronizeAsync();
                return global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.WorkersUsed - before;
            }
            try
            {
                global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = true;
                int items = M * (N / 32);
                await Workers(() => k(accelerator.DefaultStream, 1, da.View, db.View, small.View, 1, N)); // the pool and the module exist
                // one thread of one step: light, also after the heavy one taught the kernel's cost
                long w1 = await Workers(() => k(accelerator.DefaultStream, items, da.View, db.View, first.View, K, N));
                long w2 = await Workers(() => k(accelerator.DefaultStream, items, da.View, db.View, second.View, K, N));
                long w3 = await Workers(() => k(accelerator.DefaultStream, light, da.View, db.View, small.View, 1, N));
                long w4 = await Workers(() => k(accelerator.DefaultStream, light, da.View, db.View, small.View, 1, N));
                Console.WriteLine($"[report] workers: heavy first {w1}, heavy again {w2}, light {w3}, light again {w4}");
                var x = await first.CopyToHostAsync(); var y = await second.CopyToHostAsync();
                for (int i = 0; i < x.Length; i++)
                    if (BitConverter.SingleToInt32Bits(x[i]) != BitConverter.SingleToInt32Bits(y[i])) throw new Exception($"element {i}: {y[i]:R} on {w2} workers, {x[i]:R} on {w1}");
                if (w2 < 3) throw new Exception($"the second heavy dispatch ran on {w2} workers (first: {w1})");
                if (w4 != 1) throw new Exception($"a light dispatch ran on {w4} workers");
                // the same kernel and thread count with little work (K = 1), between heavy ones: each keeps its own time
                for (int r = 0; r < 3; r++)
                {
                    long wl = await Workers(() => k(accelerator.DefaultStream, items, da.View, db.View, small.View, 1, N));
                    long wh = await Workers(() => k(accelerator.DefaultStream, items, da.View, db.View, second.View, K, N));
                    if (r > 0 && wl != 1) throw new Exception($"round {r}: the light dispatch with the heavy one's thread count ran on {wl} workers");
                    if (r > 0 && wh < 3) throw new Exception($"round {r}: the heavy dispatch ran on {wh} workers after a light one with its thread count");
                }
                // heavy, light, heavy ... queued without waiting: each reads what the one before wrote
                second.MemSetToZero(); small.MemSetToZero();
                for (int r = 0; r < 6; r++)
                {
                    k(accelerator.DefaultStream, items, da.View, db.View, second.View, K, N);
                    k(accelerator.DefaultStream, light, second.View, db.View, small.View, 1, N);
                }
                await accelerator.SynchronizeAsync();
                var got = await small.CopyToHostAsync();
                for (int t = 0; t < light * 32; t++)
                {
                    int row = t / N; float want = x[row] * b[t % N];
                    if (Math.Abs(got[t] - want) > 1e-5f * Math.Abs(want)) throw new Exception($"queued: element {t}: {got[t]:R}, expected {want:R}");
                }
            }
            finally { global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = profile; }
        });
    }
}
