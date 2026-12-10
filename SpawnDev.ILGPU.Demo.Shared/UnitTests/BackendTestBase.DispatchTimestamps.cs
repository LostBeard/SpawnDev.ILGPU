using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Tuvok (2026-12-10): LTX-Video's eager VAE decode (no dispatch-plan capture) took 60+ minutes GPU-bound in Chrome and
    // nothing could name the slow kernel (EnableDispatchProfiling is CPU-side; ProfileReplayAsync needs a captured plan).
    // WebGPUBackend.EnableDispatchTimestamps times every eager dispatch on the GPU.
    public abstract partial class BackendTestBase
    {
        static void TimestampHeavyKernel(Index1D i, ArrayView<float> data, int iterations)
        {
            float x = data[i];
            for (int k = 0; k < iterations; k++) x = x * 1.000001f + 0.5f;
            data[i] = x;
        }

        static void TimestampLightKernel(Index1D i, ArrayView<float> data) => data[i] = data[i] + 1f;

        [TestMethod(Timeout = 120000)]
        public async Task DispatchTimestamps_EagerDispatches_TimedPerKernel() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU only (timestamp-query)");
            if (!webgpu.NativeAccelerator.HasTimestampQuery)
                throw new UnsupportedTestException("this device lacks timestamp-query");
            var heavy = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, int>(TimestampHeavyKernel);
            var light = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(TimestampLightKernel);
            using var buffer = accelerator.Allocate1D<float>(1 << 20);
            bool was = WebGPUBackend.EnableDispatchTimestamps;
            try
            {
                // warm both kernels first: the flag is read when a dispatch is ENCODED, and a kernel's first dispatch can wait on
                // its pipeline
                heavy((int)buffer.Length, buffer.View, 1);
                light((int)buffer.Length, buffer.View);
                await accelerator.SynchronizeAsync();
                await webgpu.DrainDispatchTimestampsAsync();   // start clean
                WebGPUBackend.EnableDispatchTimestamps = true;
                for (int r = 0; r < 3; r++)
                {
                    heavy((int)buffer.Length, buffer.View, 4000);
                    light((int)buffer.Length, buffer.View);
                    light((int)buffer.Length, buffer.View);
                }
                WebGPUBackend.EnableDispatchTimestamps = false;
                light((int)buffer.Length, buffer.View);   // not timed
                var report = await webgpu.DrainDispatchTimestampsAsync();
                Console.WriteLine("[DispatchTimestamps] " + report);
                if (!report.Supported) throw new Exception("report says unsupported on a device with timestamp-query");
                if (report.Error != null) throw new Exception("report error: " + report.Error);
                if (report.Dispatches.Count != 9) throw new Exception($"expected 9 timed dispatches, got {report.Dispatches.Count}");
                var heavyRows = report.Dispatches.Where(d => d.Kernel == nameof(TimestampHeavyKernel)).ToList();
                var lightRows = report.Dispatches.Where(d => d.Kernel == nameof(TimestampLightKernel)).ToList();
                if (heavyRows.Count != 3 || lightRows.Count != 6)
                    throw new Exception($"per-kernel counts {heavyRows.Count} / {lightRows.Count}, expected 3 / 6 (kernels: {string.Join(",", report.Dispatches.Select(d => d.Kernel))})");
                if (report.Dispatches.Any(d => d.GpuNs < 0)) throw new Exception("a dispatch has no GPU time");
                if (heavyRows[0].GroupSize <= 0 || heavyRows[0].WorkgroupsX == 0) throw new Exception($"group size / workgroups missing: {heavyRows[0]}");
                double heavyNs = heavyRows.Sum(d => d.GpuNs), lightNs = lightRows.Sum(d => d.GpuNs);
                if (!(heavyNs > lightNs)) throw new Exception($"the heavy kernel ({heavyNs / 1e6:F3} ms) did not measure more than the light one ({lightNs / 1e6:F3} ms)");
                if (report.Kernels.Count != 2 || report.Kernels[0].Kernel != nameof(TimestampHeavyKernel))
                    throw new Exception($"per-kernel summary: {string.Join(", ", report.Kernels.Select(k => k.Kernel))}");
                var again = await webgpu.DrainDispatchTimestampsAsync();
                if (again.Dispatches.Count != 0) throw new Exception($"a second drain returned {again.Dispatches.Count} dispatches");
            }
            finally { WebGPUBackend.EnableDispatchTimestamps = was; }
        });
    }
}
