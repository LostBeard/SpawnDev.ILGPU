using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // What a correctly rounded f32 division costs. 5.4.32 made `/` exact on WebGPU / WebGL (an integer routine:
    // WGSLEmulationLibrary.F32CorrectlyRoundedFunctions) and OpenCL (-cl-fp32-correctly-rounded-divide-sqrt). 262,144
    // threads (65,536 x 256 measured only the launch overhead: multiply = divide on WebGPU, 2026-11-14), each a loop of
    // 4,096 dependent divisions by a varying divisor, against the same loop with a multiply (the
    // loop's own cost); ns per operation as a [report] line, and the result bit-exact against .NET (every backend now
    // divides as .NET does). WebGPUTests.DivisionCost_DefaultAndFastMath_Report adds MathMode.Fast (hardware `/`).
    public abstract partial class BackendTestBase
    {
        public const int DivisionCostThreads = 262144;
        public const int DivisionCostIterations = 4096;

        public static void DivisionCostKernel(Index1D i, ArrayView<float> io, int iterations)
        {
            float x = io[i];
            for (int k = 0; k < iterations; k++)
                x = (x + 3.0f) / (1.5f + (k & 3) * 0.25f);
            io[i] = x;
        }

        public static void MultiplyCostKernel(Index1D i, ArrayView<float> io, int iterations)
        {
            float x = io[i];
            for (int k = 0; k < iterations; k++)
                x = (x + 3.0f) * (0.5f + (k & 3) * 0.0625f);
            io[i] = x;
        }

        public static void SquareRootCostKernel(Index1D i, ArrayView<float> io, int iterations)
        {
            float x = io[i];
            for (int k = 0; k < iterations; k++)
                x = MathF.Sqrt(x + 3.0f + (k & 3) * 0.25f);
            io[i] = x;
        }

        static float SquareRootCostHost(float x, int iterations)
        {
            for (int k = 0; k < iterations; k++)
                x = MathF.Sqrt(x + 3.0f + (k & 3) * 0.25f);
            return x;
        }

        static float DivisionCostHost(float x, int iterations)
        {
            for (int k = 0; k < iterations; k++)
                x = (x + 3.0f) / (1.5f + (k & 3) * 0.25f);
            return x;
        }

        /// <summary>Times the three kernels; checks the division and the square root against the host when asked.</summary>
        public static async Task<(double DivNs, double MulNs, double RootNs, int Mismatches)> DivisionCostAsync(Accelerator acc, bool checkExact)
        {
            var input = new float[DivisionCostThreads];
            var rng = new Random(7);
            for (int t = 0; t < input.Length; t++) input[t] = (float)(rng.NextDouble() * 100);
            using var io = acc.Allocate1D<float>(DivisionCostThreads);
            var (divNs, divCount, divOut) = await LoopCostAsync(acc, io, input, DivisionCostKernel, DivisionCostIterations);
            var (mulNs, _, _) = await LoopCostAsync(acc, io, input, MultiplyCostKernel, DivisionCostIterations);
            var (rootNs, rootCount, rootOut) = await LoopCostAsync(acc, io, input, SquareRootCostKernel, DivisionCostIterations);
            int bad = 0;
            if (checkExact)
                for (int t = 0; t < input.Length; t++)
                    if (BitConverter.SingleToInt32Bits(divOut[t]) != BitConverter.SingleToInt32Bits(DivisionCostHost(input[t], divCount))
                        || BitConverter.SingleToInt32Bits(rootOut[t]) != BitConverter.SingleToInt32Bits(SquareRootCostHost(input[t], rootCount))) bad++;
            return (divNs, mulNs, rootNs, bad);
        }

        [TestMethod]
        public async Task DivisionCost_CorrectlyRounded_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU)
                throw new UnsupportedTestException("CPU accelerator: the debugging backend runs one OS thread per GPU thread; the probe is for the compiled backends");
            var (div, mul, root, bad) = await DivisionCostAsync(accelerator, checkExact: true);
            string F(double v) => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture);
            Console.WriteLine($"[report] {accelerator.AcceleratorType} division cost, ns per op ({DivisionCostThreads} threads x up to {DivisionCostIterations}): divide {F(div)}, square root {F(root)}, multiply {F(mul)}");
            if (bad > 0)
                throw new Exception($"{accelerator.AcceleratorType}: {bad} of {DivisionCostThreads} chains of divisions or square roots differ from .NET");
        });
    }
}
