using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // What each math function costs, so an accuracy fix is weighed against its price (TJ, 2026-12-13: the accurate
    // IntrinsicMath.Accurate / BrowserAccurateMath replacements had only been sized, not timed). Per function: 262,144
    // threads, each a dependent chain of MathCostIterations calls over a realistic argument range (the argument moves with
    // the loop index and the previous result, so nothing hoists), minus the same loop with a multiply (the loop's own
    // cost). ns per call as a [report] line. The browser tests add MathMode.Fast (the backend's own functions):
    // WebGPUTests / WebGLTests.MathCost_DefaultAndFastMath_Report.
    public abstract partial class BackendTestBase
    {
        public const int MathCostThreads = 262144;
        public const int MathCostIterations = 256;

        /// <summary>
        /// Iterations per thread: 4096 on the GPU backends (256 left WebGPU below its ~3 ms wait overhead: most
        /// functions read 0, 2026-12-14), 256 on the CPU-run ones (Velocity, Wasm: ~15 s a lane already).
        /// </summary>
        public static int MathCostIterationsFor(Accelerator acc) =>
            acc.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU or AcceleratorType.WebGL ? 4096 : MathCostIterations;

        // arg(v, k) = base + span * ((k & 7) / 8) + 1e-3 * v: a fixed range per function, dependent on the last result
        public static void MathCostBaseKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = (0.5f + (k & 7) * 0.125f + 1e-3f * v) * 0.999f; io[i] = v; }
        public static void MathCostExpKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Exp(-4f + (k & 7) * 1.0f + 1e-3f * v); io[i] = v; }
        public static void MathCostTanhKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Tanh(-2f + (k & 7) * 0.5f + 1e-3f * v); io[i] = v; }
        public static void MathCostSinhKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Sinh(-2f + (k & 7) * 0.5f + 1e-3f * v); io[i] = v; }
        public static void MathCostCoshKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Cosh(-2f + (k & 7) * 0.5f + 1e-3f * v); io[i] = v; }
        public static void MathCostAsinKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Asin(-0.9f + (k & 7) * 0.25f + 1e-3f * v); io[i] = v; }
        public static void MathCostAcosKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Acos(-0.9f + (k & 7) * 0.25f + 1e-3f * v); io[i] = v; }
        public static void MathCostAtanKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Atan(-4f + (k & 7) * 1.1f + 1e-3f * v); io[i] = v; }
        public static void MathCostAtan2Kernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Atan2(-4f + (k & 7) * 1.1f + 1e-3f * v, 1.3f); io[i] = v; }
        public static void MathCostPowKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Pow(1.1f + (k & 7) * 0.4f + 1e-3f * v, 2.5f); io[i] = v; }
        public static void MathCostPowVariableKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Pow(1.1f + (k & 7) * 0.4f + 1e-3f * v, 0.4f + (k & 3) * 0.7f); io[i] = v; }
        public static void MathCostSinKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Sin(0.3f + (k & 7) * 250f + 1e-3f * v); io[i] = v; }
        public static void MathCostCosKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Cos(0.3f + (k & 7) * 250f + 1e-3f * v); io[i] = v; }
        public static void MathCostLogKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Log(0.2f + (k & 7) * 0.7f + 1e-3f * v); io[i] = v; }
        public static void MathCostLog2Kernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Log2(0.2f + (k & 7) * 0.7f + 1e-3f * v); io[i] = v; }

        // Neighbours with different arguments, as real data has them: the threads that a GPU runs in step take all branches that one of them needs
        public static void MathCostAtanMixedKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Atan(((k + i) & 7) * 0.45f + 1e-3f * v); io[i] = v; }
        // every quadrant, flat and steep
        public static void MathCostAtan2MixedKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Atan2(1.3f - ((k + i) & 7) * 0.4f, ((k + 3 * i) & 7) * 0.5f - 1.7f + 1e-3f * v); io[i] = v; }
        public static void MathCostAtan2DoubleMixedKernel(Index1D i, ArrayView<float> io, int n) { double v = io[i]; for (int k = 0; k < n; k++) v = Math.Atan2(1.3 - ((k + i) & 7) * 0.4, ((k + 3 * i) & 7) * 0.5 - 1.7 + 1e-3 * v); io[i] = (float)v; }
        public static void MathCostTanhMixedKernel(Index1D i, ArrayView<float> io, int n) { float v = io[i]; for (int k = 0; k < n; k++) v = MathF.Tanh(-2f + ((k + i) & 7) * 0.5f + 1e-3f * v); io[i] = v; }
        public static void MathCostAtanDoubleMixedKernel(Index1D i, ArrayView<float> io, int n) { double v = io[i]; for (int k = 0; k < n; k++) v = Math.Atan(((k + i) & 7) * 0.45 + 1e-3 * v); io[i] = (float)v; }
        public static void MathCostTanhDoubleMixedKernel(Index1D i, ArrayView<float> io, int n) { double v = io[i]; for (int k = 0; k < n; k++) v = Math.Tanh(((k + i) & 7) * 0.12 + 1e-3 * v); io[i] = (float)v; }
        public static void MathCostSinhDoubleMixedKernel(Index1D i, ArrayView<float> io, int n) { double v = io[i]; for (int k = 0; k < n; k++) v = Math.Sinh(((k + i) & 7) * 0.3 + 1e-3 * v); io[i] = (float)v; }

        static readonly (string Name, Action<Index1D, ArrayView<float>, int> Kernel)[] MathCostKernels =
        {
            ("exp", MathCostExpKernel), ("tanh", MathCostTanhKernel), ("sinh", MathCostSinhKernel), ("cosh", MathCostCoshKernel),
            ("asin", MathCostAsinKernel), ("acos", MathCostAcosKernel), ("atan", MathCostAtanKernel), ("atan2", MathCostAtan2Kernel),
            ("pow", MathCostPowKernel), ("pow, variable exponent", MathCostPowVariableKernel), ("sin", MathCostSinKernel), ("cos", MathCostCosKernel), ("log", MathCostLogKernel), ("log2", MathCostLog2Kernel),
            ("atan, mixed", MathCostAtanMixedKernel), ("tanh, mixed", MathCostTanhMixedKernel), ("double atan, mixed", MathCostAtanDoubleMixedKernel), ("atan2, mixed", MathCostAtan2MixedKernel), ("double atan2, mixed", MathCostAtan2DoubleMixedKernel), ("double tanh, mixed", MathCostTanhDoubleMixedKernel), ("double sinh, mixed", MathCostSinhDoubleMixedKernel),
        };

        /// <summary>
        /// ns per iteration of a cost kernel: the best of three launches after two of 8 iterations, of which the first compiles, and one of a 16th of the iterations. Where 8 take more than 20 ms
        /// (a processor, a software renderer) or that 16th does, the loops get shorter, so that a launch takes about 0.3 s and not many seconds. Returns the iterations and the last result, too.
        /// </summary>
        static async Task<(double Ns, int Iterations, float[] Result)> LoopCostAsync(Accelerator acc, MemoryBuffer1D<float, Stride1D.Dense> io, float[] input, Action<Index1D, ArrayView<float>, int> method, int iterations)
        {
            var kernel = acc.LoadAutoGroupedStreamKernel(method);
            async Task<double> Run(int count)
            {
                io.View.CopyFromCPU(input);
                await acc.SynchronizeAsync();
                var watch = System.Diagnostics.Stopwatch.StartNew();
                kernel((Index1D)input.Length, io.View, count);
                await acc.SynchronizeAsync();
                return watch.Elapsed.TotalMilliseconds;
            }
            const double longest = 320;
            int few = 8;
            await Run(few);
            double time = await Run(few), best = double.MaxValue;
            if (time <= 20) time = await Run(few = iterations / 16);
            if (time > 20) iterations = Math.Clamp((int)(few * longest / time) / 8 * 8, 8, iterations);
            for (int r = 0; r < 3; r++) best = Math.Min(best, await Run(iterations));
            return (best * 1e6 / ((double)input.Length * iterations), iterations, await io.CopyToHostAsync<float>());
        }

        /// <summary>ns per call of each function (the loop's own cost subtracted).</summary>
        public static async Task<List<(string Name, double Ns)>> MathCostAsync(Accelerator acc)
        {
            var input = new float[MathCostThreads];
            var rng = new Random(11);
            for (int t = 0; t < input.Length; t++) input[t] = (float)rng.NextDouble();
            using var io = acc.Allocate1D<float>(MathCostThreads);
            int iterations = MathCostIterationsFor(acc);
            async Task<double> Time(Action<Index1D, ArrayView<float>, int> method) => (await LoopCostAsync(acc, io, input, method, iterations)).Ns;
            double loop = await Time(MathCostBaseKernel);
            var result = new List<(string, double)>();
            foreach (var (name, kernel) in MathCostKernels)
                result.Add((name, Math.Max(0, await Time(kernel) - loop)));
            return result;
        }

        /// <summary>One report line: "exp 0.0123, tanh ...".</summary>
        public static string MathCostLine(List<(string Name, double Ns)> costs)
        {
            var parts = new List<string>();
            foreach (var (name, ns) in costs) parts.Add($"{name} {ns.ToString("F4", System.Globalization.CultureInfo.InvariantCulture)}");
            return string.Join(", ", parts);
        }

        [TestMethod(Timeout = 600000)]
        public async Task MathCost_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU)
                throw new UnsupportedTestException("CPU accelerator: the debugging backend runs one OS thread per GPU thread; the probe is for the compiled backends");
            var costs = await MathCostAsync(accelerator);
            Console.WriteLine($"[report] {accelerator.AcceleratorType} ({BackendName}) math cost, ns per call ({MathCostThreads} threads x up to {MathCostIterationsFor(accelerator)}): {MathCostLine(costs)}");
        });
    }
}
