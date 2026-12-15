using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // ILGPU's IR builder regrouped (x op c1) op c2 into x op (c1 op c2) for floats too: y * 2.0f * 2^127 became
    // y * inf (2^128 overflows), so IntrinsicMath.Accurate.Expm1(88.7f) was inf and Sinh(88.7f) NaN on CUDA while the
    // same C# was right on the host (2026-12-13). Float add / sub / mul round at every step and do not regroup; it also
    // dropped x + 0 (wrong for x = -0) and turned 0 - x into -x (wrong for x = +0). Each output here changes if regrouped.
    public abstract partial class BackendTestBase
    {
        public static void FloatConstantChainKernel(Index1D i, ArrayView<float> x, ArrayView<float> o)
        {
            float v = x[i];
            int n = x.IntLength;
            o[i] = v * 2.0f * 1.7014118346046923e+38f;     // regrouped: v * inf
            o[n + i] = v + 16777216.0f + 1.0f;               // 2^24: regrouped, v + 16777217 rounds differently
            o[2 * n + i] = v * 3.0f * 0.1f;                   // regrouped: v * 0.3f (another rounding)
            o[3 * n + i] = v - 0.1f - 0.2f;                   // regrouped: v - 0.3f
            o[4 * n + i] = v + 0.0f;                          // -0 + 0 = +0, not -0
            o[5 * n + i] = 0.0f - v;                          // 0 - (+0) = +0, not -0
        }

        public static void DoubleConstantChainKernel(Index1D i, ArrayView<double> x, ArrayView<double> o)
        {
            double v = x[i];
            int n = x.IntLength;
            o[i] = v * 2.0 * 8.98846567431158e+307;          // regrouped: v * inf
            o[n + i] = v + 9007199254740992.0 + 1.0;         // 2^53
            o[2 * n + i] = v * 3.0 * 0.1;
            o[3 * n + i] = v - 0.1 - 0.2;
            o[4 * n + i] = v + 0.0;
            o[5 * n + i] = 0.0 - v;
        }

        [TestMethod]
        public async Task FloatConstantChains_AreNotRegrouped() => await RunTest(async accelerator =>
        {
            // WORKAROUND: WebGL's shader compiler regroups float adds and folds x + 0 / 0 - x itself (GLSL ES 3.0 allows it
            // and has no `precise`); Chrome's ANGLE on Direct3D 11 did (v + 2^24 + 1 -> v + 16777217) after ILGPU's IR kept
            // the order. The IR fix is shared by every backend and checked on the others. See
            // https://github.com/LostBeard/webgl-d3d11-tf-miscompile (same toolchain) - TJ, 2026-12-14.
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: the GLSL compiler may regroup float arithmetic (GLSL ES 3.0 has no `precise`)");
            // WGSL lets the device's compiler regroup and fuse float arithmetic (spec 15.7.5): Apple's Metal does, which
            // ILGPU's probe finds (it then guards its own error-free transforms). ILGPU's order is checked on every other device.
            if (accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator wgpu && wgpu.Backend.GuardF64ErrorTerms)
                throw new UnsupportedTestException("WebGPU: this device's shader compiler regroups float arithmetic (WGSL allows it; ILGPU's probe found it). IntrinsicMath.Accurate.Keep keeps a value as computed");
            float[] xs = { 0.977f, 1.0f, 3.0f, 0.7f, -0.0f, 0.0f, 1.5f, -2.5f };
            int n = xs.Length;
            using var dX = accelerator.Allocate1D(xs);
            using var dO = accelerator.Allocate1D<float>(6 * n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(FloatConstantChainKernel);
            kernel(n, dX.View, dO.View);
            var got = await dO.CopyToHostAsync<float>();
            var expected = new float[6 * n];
            for (int i = 0; i < n; i++)
            {
                // the same expressions on the host: .NET evaluates them left to right, rounding each step
                float v = xs[i];
                expected[i] = v * 2.0f * 1.7014118346046923e+38f;
                expected[n + i] = v + 16777216.0f + 1.0f;
                expected[2 * n + i] = v * 3.0f * 0.1f;
                expected[3 * n + i] = v - 0.1f - 0.2f;
                expected[4 * n + i] = v + 0.0f;
                expected[5 * n + i] = 0.0f - v;
            }
            string[] names = { "v * 2 * 2^127", "v + 2^24 + 1", "v * 3 * 0.1", "v - 0.1 - 0.2", "v + 0", "0 - v" };
            var bad = new System.Collections.Generic.List<string>();
            for (int k = 0; k < 6 * n; k++)
                if (BitConverter.SingleToInt32Bits(got[k]) != BitConverter.SingleToInt32Bits(expected[k]))
                    bad.Add($"{names[k / n]} at v={xs[k % n]:R}: {got[k]:R}, expected {expected[k]:R}");
            if (bad.Count > 0)
                throw new Exception($"{accelerator.AcceleratorType}: float constant chains regrouped: {string.Join("; ", bad)}");
        });

        [TestMethod]
        public async Task DoubleConstantChains_AreNotRegrouped() => await RunTest(async accelerator =>
        {
            // emulated double (WebGPU / WebGL) is not IEEE binary64: its rounding differs from the host's by design
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL)
                throw new UnsupportedTestException("Emulated f64 does not round as IEEE binary64 (F64EmulationMode)");
            double[] xs = { 0.977, 1.0, 3.0, 0.7, -0.0, 0.0, 1.5, -2.5 };
            int n = xs.Length;
            using var dX = accelerator.Allocate1D(xs);
            using var dO = accelerator.Allocate1D<double>(6 * n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>>(DoubleConstantChainKernel);
            kernel(n, dX.View, dO.View);
            var got = await dO.CopyToHostAsync<double>();
            var expected = new double[6 * n];
            for (int i = 0; i < n; i++)
            {
                double v = xs[i];
                expected[i] = v * 2.0 * 8.98846567431158e+307;
                expected[n + i] = v + 9007199254740992.0 + 1.0;
                expected[2 * n + i] = v * 3.0 * 0.1;
                expected[3 * n + i] = v - 0.1 - 0.2;
                expected[4 * n + i] = v + 0.0;
                expected[5 * n + i] = 0.0 - v;
            }
            string[] names = { "v * 2 * 2^1023", "v + 2^53 + 1", "v * 3 * 0.1", "v - 0.1 - 0.2", "v + 0", "0 - v" };
            var bad = new System.Collections.Generic.List<string>();
            for (int k = 0; k < 6 * n; k++)
                if (BitConverter.DoubleToInt64Bits(got[k]) != BitConverter.DoubleToInt64Bits(expected[k]))
                    bad.Add($"{names[k / n]} at v={xs[k % n]:R}: {got[k]:R}, expected {expected[k]:R}");
            if (bad.Count > 0)
                throw new Exception($"{accelerator.AcceleratorType}: double constant chains regrouped: {string.Join("; ", bad)}");
        });
    }
}
