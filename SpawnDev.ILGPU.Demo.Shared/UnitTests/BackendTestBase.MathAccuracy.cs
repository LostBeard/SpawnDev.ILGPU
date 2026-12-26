using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Every common Math / MathF function against the host, float and double. The ILGPU 5.4.75 gate on a machine with the NVIDIA
    // driver but not the CUDA toolkit (NV1080, 2026-12-13) failed log2 / sin / cos: without the toolkit's LibDevice the PTX
    // backend emitted lg2.approx / sin.approx / cos.approx (Log2(0.99999994f) 23,947,836 ulp off, sin(-1994.874f) 2.7e-4 off)
    // and double Log2(1) came back -5.4e-16. The tests that caught it covered only some functions; this one covers them all,
    // on every backend, so an approximation anywhere shows up as its function's name and worst input.
    public abstract partial class BackendTestBase
    {
        static readonly string[] AccuracyNames = { "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Tanh", "Exp", "Log", "Log2", "Log10", "Pow", "Atan2" };

        // Largest error allowed, in ulp of the result: the CUDA C Programming Guide's maximum for the function (its accurate,
        // non fast-math versions) plus 1 for the reference (a double result rounded to float, or the host's own double error).
        static readonly int[] AccuracyMaxUlpFloat = { 3, 3, 5, 3, 3, 3, 4, 3, 3, 3, 2, 2, 3, 5, 4 };
        static readonly int[] AccuracyMaxUlpDouble = { 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4 };

        const int AccuracyFunctions = 15;

        /// <summary>The float limit for function <paramref name="f"/> (index into AccuracyNames) on this lane.</summary>
        protected virtual int AccuracyFloatLimit(int f) => AccuracyMaxUlpFloat[f];

        /// <summary>False for a function this lane only reports (its max error is printed, never failed), as a documented
        /// workaround: WebGL's GLSL-native exp / tanh / sinh / cosh / asin / acos / atan (WebGLTests).</summary>
        protected virtual bool AccuracyChecked(int f) => true;

        public static void MathAccuracyFloatKernel(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<float> o)
        {
            float v = x[i], w = y[i];
            int n = x.IntLength;
            o[i] = MathF.Sin(v);
            o[n + i] = MathF.Cos(v);
            o[2 * n + i] = MathF.Tan(v);
            o[3 * n + i] = MathF.Asin(v);
            o[4 * n + i] = MathF.Acos(v);
            o[5 * n + i] = MathF.Atan(v);
            o[6 * n + i] = MathF.Sinh(v);
            o[7 * n + i] = MathF.Cosh(v);
            o[8 * n + i] = MathF.Tanh(v);
            o[9 * n + i] = MathF.Exp(v);
            o[10 * n + i] = MathF.Log(v);
            o[11 * n + i] = MathF.Log2(v);
            o[12 * n + i] = MathF.Log10(v);
            o[13 * n + i] = MathF.Pow(w, v);
            o[14 * n + i] = MathF.Atan2(w, v);
        }

        public static void MathAccuracyDoubleKernel(Index1D i, ArrayView<double> x, ArrayView<double> y, ArrayView<double> o)
        {
            double v = x[i], w = y[i];
            int n = x.IntLength;
            o[i] = Math.Sin(v);
            o[n + i] = Math.Cos(v);
            o[2 * n + i] = Math.Tan(v);
            o[3 * n + i] = Math.Asin(v);
            o[4 * n + i] = Math.Acos(v);
            o[5 * n + i] = Math.Atan(v);
            o[6 * n + i] = Math.Sinh(v);
            o[7 * n + i] = Math.Cosh(v);
            o[8 * n + i] = Math.Tanh(v);
            o[9 * n + i] = Math.Exp(v);
            o[10 * n + i] = Math.Log(v);
            o[11 * n + i] = Math.Log2(v);
            o[12 * n + i] = Math.Log10(v);
            o[13 * n + i] = Math.Pow(w, v);
            o[14 * n + i] = Math.Atan2(w, v);
        }

        static double AccuracyReference(int f, double v, double w) => f switch
        {
            0 => Math.Sin(v),
            1 => Math.Cos(v),
            2 => Math.Tan(v),
            3 => Math.Asin(v),
            4 => Math.Acos(v),
            5 => Math.Atan(v),
            6 => Math.Sinh(v),
            7 => Math.Cosh(v),
            8 => Math.Tanh(v),
            9 => Math.Exp(v),
            10 => Math.Log(v),
            11 => Math.Log2(v),
            12 => Math.Log10(v),
            13 => Math.Pow(w, v), // the kernels compute Pow(y, x): y is a random float or a base of 0.01 to 100
            _ => Math.Atan2(w, v),
        };

        [TestMethod(Timeout = 120000)]
        public async Task MathFunctions_All_Float_MatchHost() => await RunTest(MathFunctionsFloatRun);

        private async Task MathFunctionsFloatRun(Accelerator accelerator)
        {
            var xs = new List<float>
            {
                0f, -0f, 1f, -1f, 2f, -2f, 0.5f, -0.5f, 0.99999994f, 1.0000001f, 10f, 100f, 1e-7f, -1e-7f, 1e-30f, 1e30f, -1e30f,
                float.MaxValue, float.MinValue, float.Epsilon, float.PositiveInfinity, float.NegativeInfinity, float.NaN,
                3.14159274f, 1.57079637f, -1994.874f, 1968.3124f, 88.7f, -103.9f, 0.70710677f,
                // where the functions change their formula, overflow or underflow
                88.72283f, 88.72284f, -87.33655f, -88.0f, -103.97207f, -103.97208f, 89.415985f, 89.41599f, -89.415985f, 0.3465736f, 0.34657362f,
                0.49999997f, 0.50000006f, -0.49999997f, 0.6249999f, 0.625f, -0.625f, 0.9999999f, -0.99999994f, 9.999999f, 10.000001f, 0.00024414062f,
            };
            // every 16384th bit pattern: both signs, every exponent, subnormals and NaN payloads
            for (ulong u = 0; u < 0x1_0000_0000UL; u += 16384)
                xs.Add(BitConverter.Int32BitsToSingle((int)(uint)(u + (u >> 14) % 16381)));
            // the arguments real kernels use most: |x| up to a few thousand (rotary angles, softmax, gelu)
            var rnd = new Random(20261213);
            for (int k = 0; k < 65536; k++)
                xs.Add((float)((rnd.NextDouble() * 2 - 1) * Math.Pow(10, rnd.NextDouble() * 4 - 1)));
            int n = xs.Count;
            // the second argument: Atan2's y and Pow's base, alternately any float and a base of 0.01 to 100
            var ys = new float[n];
            for (int k = 0; k < n; k++)
                ys[k] = k % 2 == 0 ? BitConverter.Int32BitsToSingle(rnd.Next()) * (rnd.Next(2) == 0 ? 1 : -1) : (float)Math.Pow(10, rnd.NextDouble() * 4 - 2);
            bool flush = LibmMayFlushSubnormals(accelerator);
            using var dX = accelerator.Allocate1D(xs.ToArray());
            using var dY = accelerator.Allocate1D(ys);
            using var dO = accelerator.Allocate1D<float>((long)n * AccuracyFunctions);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(MathAccuracyFloatKernel);
            kernel(n, dX.View, dY.View, dO.View);
            var got = await dO.CopyToHostAsync<float>();
            var report = new List<string>();
            var failures = new List<string>();
            for (int f = 0; f < AccuracyFunctions; f++)
            {
                long maxUlp = 0; float worstX = 0; string worst = ""; int bad = 0; string first = "";
                for (int i = 0; i < n; i++)
                {
                    float x = xs[i], w = ys[i], g = got[(long)f * n + i];
                    float e = (float)AccuracyReference(f, x, w);
                    var (fail, ulp) = LibmCompare(g, e, AccuracyFloatLimit(f));
                    if (flush && (LibmSubnormal(x) || LibmSubnormal(w) || LibmSubnormal(e)))
                    {
                        // a flushed subnormal input acts as a signed zero, a subnormal result may come back as zero: measured
                        // against that reference (also when within the limit anyway, so the report shows the real error)
                        float ez = (float)AccuracyReference(f, LibmSubnormal(x) ? (x < 0 ? -0.0 : 0.0) : x, LibmSubnormal(w) ? (w < 0 ? -0.0 : 0.0) : w);
                        var (failZ, ulpZ) = LibmCompare(g, ez, AccuracyFloatLimit(f));
                        if (LibmSubnormal(e) && g == 0) { fail = false; ulp = 0; }
                        else if (!failZ && (fail || ulpZ < ulp)) { fail = false; ulp = ulpZ; }
                    }
                    if (!AccuracyChecked(f)) fail = false;
                    if (!fail && ulp > maxUlp) { maxUlp = ulp; worstX = x; worst = f >= 13 ? $" at (x={x:R}, y={w:R}): {g:R} vs {e:R}" : ""; }
                    if (fail && bad++ == 0)
                        first = f >= 13 ? $"{AccuracyNames[f]}(x={x:R}, y={w:R}) = {g:R}, expected {e:R} ({ulp} ulp)" : $"{AccuracyNames[f]}({x:R}) = {g:R}, expected {e:R} ({ulp} ulp)";
                }
                report.Add($"{AccuracyNames[f]} {maxUlp}{worst}");
                if (bad > 0) failures.Add($"{AccuracyNames[f]} (limit {AccuracyFloatLimit(f)} ulp): {bad} of {n} wrong, first {first}");
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} float, max ulp over {n} inputs: {string.Join(", ", report)}");
            if (failures.Count > 0)
                throw new Exception($"{accelerator.AcceleratorType} ({accelerator.Name}): {string.Join("; ", failures)}");
        }

        /// <summary>
        /// The float accuracy test on a WebGPU accelerator with the reassociation guard forced on (F64ErrorTermGuard.On, what
        /// the probe picks on Apple's Metal): the sincos range reduction and the accurate math's error-free transforms then go
        /// through _f32_cwq (an XOR with an opaque zero), and the results must stay within the same limits. On the Mac the
        /// unguarded reduction lost up to 24 ulp (cos(100)) and pow 13 ulp (BrowserStack, 2026-12-15); a GPU that does not
        /// reassociate checks here that the guarded code compiles and is exact.
        /// </summary>
        [TestMethod]
        public async Task MathFunctions_Float_ReassociationGuardOn_MatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator)
                throw new UnsupportedTestException("the reassociation guard is a WebGPU option");
            SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice device;
            {
                var devices = SpawnDev.ILGPU.WebGPU.WebGPUContextExtensions.GetWebGPUDevices(accelerator.Context);
                if (devices.Count == 0) throw new UnsupportedTestException("no WebGPU device in this context");
                device = devices[0];
            }
            using var guarded = (SpawnDev.ILGPU.WebGPU.WebGPUAccelerator)await device.CreateAcceleratorAsync(accelerator.Context,
                new SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackendOptions { F64ErrorTermGuard = SpawnDev.ILGPU.WebGPU.Backend.F64ErrorTermGuard.On });
            if (!guarded.Backend.GuardF64ErrorTerms)
                throw new Exception("F64ErrorTermGuard.On did not set GuardF64ErrorTerms");
            var method = typeof(BackendTestBase).GetMethod(nameof(MathAccuracyFloatKernel))!;
            var wgsl = ((SpawnDev.ILGPU.WebGPU.Backend.WebGPUCompiledKernel)guarded.Backend.Compile(
                global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method), KernelSpecialization.Empty)).WGSLSource;
            if (!wgsl.Contains("fn _f32_cwq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ _scalar_params["))
                throw new Exception("the guarded _f32_cwq is not in the WGSL of the accuracy kernel");
            // the accurate math's error-free transforms and scalings call it (IntrinsicMath.Accurate.Keep), not only the sincos
            int keeps = System.Text.RegularExpressions.Regex.Matches(wgsl, @"= _f32_cwq\(").Count;
            if (keeps < 5)
                throw new Exception($"only {keeps} IntrinsicMath.Accurate.Keep calls reached the WGSL as _f32_cwq (the intrinsic did not apply)");
            await MathFunctionsFloatRun(guarded);
        });

        [TestMethod(Timeout = 120000)]
        public async Task MathFunctions_All_Double_MatchHost() => await RunTest(async accelerator =>
        {
            bool emulated = LibmEmulatedDouble(accelerator);
            var rnd = new Random(20261214);
            var xs = new List<double>
            {
                0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 0.9999999999999999, 1.0000000000000002, 10.0, 100.0, 1e-7, -1e-7,
                3.141592653589793, 1.5707963267948966, -1994.874, 1968.3124, 700.0, -740.0, 0.7071067811865476,
                double.PositiveInfinity, double.NegativeInfinity, double.NaN,
            };
            if (!emulated)
                xs.AddRange(new[] { 1e-300, 1e300, -1e300, double.MaxValue, double.MinValue, double.Epsilon });
            int target = 131072;
            while (xs.Count < target / 2)
            {
                if (emulated)
                    xs.Add((rnd.Next(2) == 0 ? 1 : -1) * Math.Pow(2, rnd.NextDouble() * 200 - 100));
                else
                    xs.Add(BitConverter.Int64BitsToDouble(rnd.NextInt64() ^ ((long)rnd.Next(2) << 63)));
            }
            while (xs.Count < target)
                xs.Add((rnd.NextDouble() * 2 - 1) * Math.Pow(10, rnd.NextDouble() * 4 - 1));
            if (emulated)
            {
                // F64EmulationMode: Dekker holds about 48 significant bits
                for (int j = 0; j < xs.Count; j++)
                    if (double.IsFinite(xs[j]))
                        xs[j] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(xs[j]) & ~0x1FL);
            }
            int n = xs.Count;
            var ys = new double[n];
            for (int k = 0; k < n; k++)
                ys[k] = k % 2 == 0 && !emulated ? BitConverter.Int64BitsToDouble(rnd.NextInt64() ^ ((long)rnd.Next(2) << 63)) : Math.Pow(10, rnd.NextDouble() * 4 - 2);
            using var dX = accelerator.Allocate1D(xs.ToArray());
            using var dY = accelerator.Allocate1D(ys);
            using var dO = accelerator.Allocate1D<double>((long)n * AccuracyFunctions);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>>(MathAccuracyDoubleKernel);
            kernel(n, dX.View, dY.View, dO.View);
            var got = await dO.CopyToHostAsync<double>();
            var report = new List<string>();
            var failures = new List<string>();
            for (int f = 0; f < AccuracyFunctions; f++)
            {
                long maxUlp = 0; double worstX = 0; string worst = ""; int bad = 0; string first = "";
                for (int i = 0; i < n; i++)
                {
                    double x = xs[i], w = ys[i], g = got[(long)f * n + i], e = AccuracyReference(f, x, w);
                    bool fail;
                    long ulp = 0;
                    if (emulated)
                    {
                        // documented contract: transcendental functions are evaluated in f32: compare at float precision
                        (fail, ulp) = LibmCompare((float)g, (float)e, AccuracyFloatLimit(f));
                        // of the arguments rounded to f32 (also when within the limit anyway, so the report shows the real error)
                        var (failF, ulpF) = LibmCompare((float)g, (float)AccuracyReference(f, (float)x, (float)w), AccuracyFloatLimit(f));
                        if (!failF && (fail || ulpF < ulp)) { fail = false; ulp = ulpF; }
                        // ... with f32's exponent range: a result below f32's normal range may come back as zero
                        if ((float)g == 0 && (LibmSubnormal((float)e) || (float)e == 0)) { fail = false; ulp = 0; }
                    }
                    else if (double.IsNaN(e) || double.IsInfinity(e) || double.IsNaN(g) || double.IsInfinity(g))
                        fail = BitConverter.DoubleToInt64Bits(g) != BitConverter.DoubleToInt64Bits(e) && !(double.IsNaN(g) && double.IsNaN(e));
                    else
                    {
                        long d = LibmOrdered(g) - LibmOrdered(e);
                        ulp = d < 0 ? -d : d;
                        fail = ulp > AccuracyMaxUlpDouble[f];
                    }
                    if (!AccuracyChecked(f)) fail = false;
                    if (!fail && ulp > maxUlp) { maxUlp = ulp; worstX = x; worst = f >= 13 ? $" at (x={x:R}, y={w:R}): {g:R} vs {e:R}" : ""; }
                    if (fail && bad++ == 0)
                        first = f >= 13 ? $"{AccuracyNames[f]}(x={x:R}, y={w:R}) = {g:R}, expected {e:R} ({ulp} ulp)" : $"{AccuracyNames[f]}({x:R}) = {g:R}, expected {e:R} ({ulp} ulp)";
                }
                report.Add($"{AccuracyNames[f]} {maxUlp}{worst}");
                if (bad > 0) failures.Add($"{AccuracyNames[f]} (limit {(emulated ? AccuracyFloatLimit(f) + " float" : AccuracyMaxUlpDouble[f].ToString())} ulp): {bad} of {n} wrong, first {first}");
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} double{(emulated ? " (emulated, float-precision compare)" : "")}, max ulp over {n} inputs: {string.Join(", ", report)}");
            if (failures.Count > 0)
                throw new Exception($"{accelerator.AcceleratorType} ({accelerator.Name}): {string.Join("; ", failures)}");
        });
    }
}
