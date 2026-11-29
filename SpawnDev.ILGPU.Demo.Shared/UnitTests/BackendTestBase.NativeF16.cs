using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGPUBackendOptions.NativeF16 (5.4.58): with the default Auto, the accelerator's creation probe checks that native f16
    // results are f16 values and switches a device that returns them unrounded to the emulated Half path. Measured
    // 2026-11-28: Mesa (Intel ANV, llvmpipe) drops the rounding of f32 -> f16 -> f32; an Intel HD 620 on Intel's Windows
    // driver also leaves f16 division unrounded (Chromium 591244206, gfx-rs/wgpu#11161). This test: Half conversion,
    // product and quotient on the accelerator as created (Auto) must match .NET's System.Half exactly; and an accelerator
    // with NativeF16 = On on the same device reports (without failing) whether its native f16 rounds. Auto must never
    // choose native where native is wrong.
    public abstract partial class BackendTestBase
    {
        static void NativeF16RoundingKernel(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> outp)
        {
            var ha = (global::ILGPU.Half)a[i];
            var hb = (global::ILGPU.Half)b[i];
            outp[3 * i + 0] = (float)ha;
            outp[3 * i + 1] = (float)(ha * hb);
            outp[3 * i + 2] = (float)(ha / hb);
        }

        static async Task<int> NativeF16WrongCount(Accelerator acc, float[] a, float[] b, System.Collections.Generic.List<string>? firsts)
        {
            using var da = acc.Allocate1D(a);
            using var db = acc.Allocate1D(b);
            using var dout = acc.Allocate1D<float>(3 * a.Length);
            acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(NativeF16RoundingKernel)(a.Length, da.View, db.View, dout.View);
            await acc.SynchronizeAsync();
            var got = await dout.CopyToHostAsync<float>();
            int wrong = 0;
            for (int i = 0; i < a.Length; i++)
            {
                var ha = (System.Half)a[i];
                var hb = (System.Half)b[i];
                float[] want = { (float)ha, (float)(ha * hb), (float)(ha / hb) };
                for (int k = 0; k < 3; k++)
                {
                    if (got[3 * i + k] == want[k]) continue;
                    if (wrong++ == 0 && firsts != null)
                        firsts.Add($"{(k == 0 ? "convert" : k == 1 ? "multiply" : "divide")} a={a[i]:R} b={b[i]:R}: got {got[3 * i + k]:R}, .NET Half gives {want[k]:R}");
                }
            }
            return wrong;
        }

        [TestMethod]
        public async Task NativeF16_Auto_NativeOnlyWhereItRounds() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: NativeF16 is a WebGPU option");
            const int n = 1024;
            var a = new float[n];
            var b = new float[n];
            uint s = 12345;
            float Rnd() { s = s * 1103515245u + 12345u; return s / 4294967296f; }
            for (int i = 0; i < n; i++)
            {
                a[i] = (Rnd() < 0.5f ? -1f : 1f) * MathF.Pow(2f, Rnd() * 12f - 6f) * (1f + Rnd());
                b[i] = (Rnd() < 0.5f ? -1f : 1f) * MathF.Pow(2f, Rnd() * 6f - 3f) * (1f + Rnd());
            }
            var errors = new System.Collections.Generic.List<string>();

            // the accelerator as created (the default NativeF16 = Auto)
            var firsts = new System.Collections.Generic.List<string>();
            int autoWrong = await NativeF16WrongCount(accelerator, a, b, firsts);
            bool adapterF16 = webgpu.Backend.EnabledFeatures.Contains("shader-f16");
            bool autoNative = webgpu.Backend.HasShaderF16;
            if (autoWrong > 0)
                errors.Add($"{(autoNative ? "native" : "emulated")} f16 (NativeF16 {(webgpu.Backend.NativeF16Unrounded ? "unrounded" : "rounds")}): {autoWrong} of {3 * n} results differ from .NET Half (first: {firsts[0]})");

            // native f16 forced on, on the same device: does this device's native f16 round?
            string nativeReport = "the adapter has no shader-f16 (emulated f16 only)";
            if (adapterF16 && !WebGPUBackend.ForceEmulatedF16)
            {
                WebGPUILGPUDevice device;
                {
                    var devices = accelerator.Context.GetWebGPUDevices(); // a ref struct: not kept across the awaits below
                    if (devices.Count == 0) throw new UnsupportedTestException("no WebGPU device in this context");
                    device = devices[0];
                }
                using var forced = (WebGPUAccelerator)await device.CreateAcceleratorAsync(accelerator.Context, new WebGPUBackendOptions { NativeF16 = NativeF16Mode.On });
                if (!forced.Backend.HasShaderF16) errors.Add("NativeF16 = On did not give native f16 on an adapter with shader-f16");
                var nativeFirsts = new System.Collections.Generic.List<string>();
                int nativeWrong = await NativeF16WrongCount(forced, a, b, nativeFirsts);
                nativeReport = nativeWrong == 0
                    ? "native f16 rounds on this device"
                    : $"native f16 does NOT round on this device: {nativeWrong} of {3 * n} differ (first: {nativeFirsts[0]})";
                // Auto must never leave a device wrong, and should keep native where native is right
                if (autoNative && nativeWrong > 0) errors.Add($"NativeF16.Auto chose native f16, but native is wrong here ({nativeWrong} of {3 * n})");
                if (!autoNative && nativeWrong == 0) errors.Add("NativeF16.Auto chose emulated f16, but native f16 rounds correctly here (slower for nothing)");
            }
            Console.WriteLine($"[report] WebGPU NativeF16.Auto chose {(autoNative ? "NATIVE" : "EMULATED")} f16; {nativeReport}");
            if (errors.Count > 0) throw new Exception(string.Join("; ", errors));
        });
    }
}
