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

        // Tuvok (2026-12-10): a periodic drain during a long eager decode never returned, because the drain waited for
        // every readback, including those of batches submitted while it waited. A drain returns the dispatches already read
        // (waitForPending: false returns at once) and keeps the rest; successive drains return each dispatch once, in order.
        [TestMethod(Timeout = 120000)]
        public async Task DispatchTimestamps_PartialDrains_ReturnEachDispatchOnceInOrder() => await RunTest(async accelerator =>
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
                heavy((int)buffer.Length, buffer.View, 1);
                light((int)buffer.Length, buffer.View);
                await accelerator.SynchronizeAsync();
                await webgpu.DrainDispatchTimestampsAsync();
                WebGPUBackend.EnableDispatchTimestamps = true;
                var order = new System.Collections.Generic.List<string>();
                for (int r = 0; r < 3; r++)
                {
                    heavy((int)buffer.Length, buffer.View, 4000); order.Add(nameof(TimestampHeavyKernel));
                    light((int)buffer.Length, buffer.View); order.Add(nameof(TimestampLightKernel));
                    accelerator.Flush();   // one batch per round: the drains below see several readbacks
                }
                var first = await webgpu.DrainDispatchTimestampsAsync(waitForPending: false);   // what is read so far (often none)
                // more dispatches submitted after the first drain: they must not be lost or returned out of order
                heavy((int)buffer.Length, buffer.View, 4000); order.Add(nameof(TimestampHeavyKernel));
                WebGPUBackend.EnableDispatchTimestamps = false;
                var second = await webgpu.DrainDispatchTimestampsAsync();
                var third = await webgpu.DrainDispatchTimestampsAsync();
                Console.WriteLine($"[DispatchTimestamps] partial drains: {first.Dispatches.Count} + {second.Dispatches.Count} + {third.Dispatches.Count}");
                foreach (var rep in new[] { first, second, third })
                    if (rep.Error != null) throw new Exception("drain error: " + rep.Error);
                var all = first.Dispatches.Concat(second.Dispatches).Concat(third.Dispatches).ToList();
                if (all.Count != order.Count) throw new Exception($"the drains returned {all.Count} dispatches, expected {order.Count}");
                for (int i = 0; i < all.Count; i++)
                    if (all[i].Kernel != order[i]) throw new Exception($"dispatch {i} is {all[i].Kernel}, expected {order[i]}");
                if (third.Dispatches.Count != 0) throw new Exception($"a drain after a waiting drain returned {third.Dispatches.Count} more");
            }
            finally { WebGPUBackend.EnableDispatchTimestamps = was; }
        });

        // Tuvok's exact shape: a waiting drain started while the producer KEEPS dispatching must still return (it used to
        // chase every newly submitted readback and return only when the producer stopped).
        [TestMethod(Timeout = 120000)]
        public async Task DispatchTimestamps_DrainReturnsWhileTheProducerKeepsDispatching() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU only (timestamp-query)");
            if (!webgpu.NativeAccelerator.HasTimestampQuery)
                throw new UnsupportedTestException("this device lacks timestamp-query");
            var heavy = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, int>(TimestampHeavyKernel);
            using var buffer = accelerator.Allocate1D<float>(1 << 20);
            bool was = WebGPUBackend.EnableDispatchTimestamps;
            try
            {
                heavy((int)buffer.Length, buffer.View, 1);
                await accelerator.SynchronizeAsync();
                // Each dispatch takes the GPU longer (about 60 ms) than the producer's pause (25 ms), so the queue backs up as in a
                // GPU-bound decode. Sized on this device: a fixed 1,000,000 iterations was 200 ms on an RTX 4070 and over macOS's GPU
                // time limit on an Apple GPU, which killed the command buffer (every Mac run up to 5.4.80).
                int iterations = 1000;
                var clock = System.Diagnostics.Stopwatch.StartNew();
                while (true)
                {
                    clock.Restart();
                    heavy((int)buffer.Length, buffer.View, iterations);
                    await accelerator.SynchronizeAsync();
                    double ms = clock.Elapsed.TotalMilliseconds;
                    if (ms >= 40 || iterations >= 100_000_000)
                    {
                        iterations = (int)Math.Clamp(iterations * 60.0 / ms, 1000, 100_000_000);
                        break;
                    }
                    iterations *= 2;
                }
                await webgpu.DrainDispatchTimestampsAsync();
                WebGPUBackend.EnableDispatchTimestamps = true;
                heavy((int)buffer.Length, buffer.View, iterations);
                var drain = webgpu.DrainDispatchTimestampsAsync();   // waits for what is submitted NOW
                int rounds = 0;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                while (sw.ElapsedMilliseconds < 2000)
                {
                    heavy((int)buffer.Length, buffer.View, iterations);
                    accelerator.Flush();
                    rounds++;
                    await Task.Delay(25);
                }
                bool returnedWhileProducing = drain.IsCompleted;
                WebGPUBackend.EnableDispatchTimestamps = false;
                var firstReport = await drain;
                var rest = await webgpu.DrainDispatchTimestampsAsync();
                Console.WriteLine($"[DispatchTimestamps] {iterations} iterations per dispatch, producer rounds {rounds}; drain returned while producing: {returnedWhileProducing} ({firstReport.Dispatches.Count} dispatches), then {rest.Dispatches.Count}");
                if (!returnedWhileProducing) throw new Exception("the drain did not return while the producer kept dispatching");
                if (firstReport.Dispatches.Count + rest.Dispatches.Count != rounds + 1)
                    throw new Exception($"the drains returned {firstReport.Dispatches.Count} + {rest.Dispatches.Count} dispatches, expected {rounds + 1}");
            }
            finally { WebGPUBackend.EnableDispatchTimestamps = was; }
        });
    }
}
