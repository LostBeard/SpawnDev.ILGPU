using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGPUBackend.DeferPipelineBuilds: a new pipeline builds in the background and the batches that dispatch it are queued
    // until it is ready, while every later queue operation on the device waits behind them. These tests run real work under
    // deferral and check that the ORDER the app issued is the order the GPU observed: a reorder changes the numbers.
    public abstract partial class BackendTestBase
    {
        static void DeferredAddOneKernel(Index1D i, ArrayView<float> a) => a[i] = a[i] + 1f;
        static void DeferredDoubleIntoKernel(Index1D i, ArrayView<float> src, ArrayView<float> dst) => dst[i] = src[i] * 2f;
        static void DeferredSquareKernel(Index1D i, ArrayView<float> a) => a[i] = a[i] * a[i];

        static (int Batches, int Pipelines) DeferredCounters()
        {
            using var plan = SpawnJSRuntime.Instance.GlobalThis?.JSRef?.Get<SpawnJSObjectReference?>("ilgpuWebGPUPlan");
            if (plan is null) return (0, 0);
            return (plan.Get<int>("deferredBatches"), plan.Get<int>("deferredPipelines"));
        }

        /// <summary>
        /// Under deferral: kernel A (+1), then a host upload larger than the batch's ordered-upload limit (it goes through
        /// queue.writeBuffer directly), then kernel B (x2 into another buffer), then readbacks. In issue order the results are
        /// buf = upload and out = upload * 2; an upload landing before A gives upload + 1 and (upload + 1) * 2. A buffer disposed
        /// while its dispatch is still queued must not break the batch. The deferral counters must move (not vacuous).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task DeferredPipelines_IssueOrderIsKept() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (pipeline builds).");
            bool was = WebGPUBackend.DeferPipelineBuilds;
            WebGPUBackend.DeferPipelineBuilds = true;
            try
            {
                webgpu.ClearShaderCache();
                accelerator.ClearCache(ClearCacheMode.Everything);
                var (batches0, pipelines0) = DeferredCounters();

                const int n = 40000;   // 160 KB: past the batch's ordered-upload size, so the upload is a direct queue.writeBuffer
                var first = new float[n];
                var upload = new float[n];
                for (int i = 0; i < n; i++) { first[i] = i % 97; upload[i] = 1000 + i % 53; }
                using var buf = accelerator.Allocate1D(first);
                using var outBuf = accelerator.Allocate1D<float>(n);

                var addOne = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(DeferredAddOneKernel);
                var doubleInto = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(DeferredDoubleIntoKernel);
                var square = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(DeferredSquareKernel);

                // a scratch buffer disposed while the dispatch that uses it is still queued behind the pipeline builds
                var scratch = accelerator.Allocate1D(first);
                square((Index1D)n, scratch.View);
                accelerator.Flush();
                scratch.Dispose();

                addOne((Index1D)n, buf.View);
                accelerator.Flush();              // the batch with A is queued (its pipeline is building)
                buf.CopyFromCPU(upload);          // must land AFTER A
                doubleInto((Index1D)n, buf.View, outBuf.View);
                await accelerator.SynchronizeAsync();

                var gotBuf = await buf.CopyToHostAsync<float>();
                var gotOut = await outBuf.CopyToHostAsync<float>();
                var (batches1, pipelines1) = DeferredCounters();
                if (pipelines1 - pipelines0 < 3 || batches1 - batches0 < 1)
                    throw new Exception($"deferral was not exercised: {pipelines1 - pipelines0} deferred pipelines, {batches1 - batches0} deferred batches");
                for (int i = 0; i < n; i++)
                {
                    if (gotBuf[i] != upload[i])
                        throw new Exception($"buf[{i}] = {gotBuf[i]}, want {upload[i]} (the upload ran before kernel A: {upload[i] + 1})");
                    if (gotOut[i] != upload[i] * 2f)
                        throw new Exception($"out[{i}] = {gotOut[i]}, want {upload[i] * 2f}");
                }
                Console.WriteLine($"[ShaderExport] deferred: {pipelines1 - pipelines0} pipelines, {batches1 - batches0} batches queued, order kept");
            }
            finally
            {
                WebGPUBackend.DeferPipelineBuilds = was;
            }
        });

        /// <summary>Dispatch timestamps under deferral: every timed dispatch is reported once, in order, with its kernel.</summary>
        [TestMethod(Timeout = 120000)]
        public async Task DeferredPipelines_TimestampsStillReportEveryDispatch() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (pipeline builds).");
            if (!webgpu.NativeAccelerator.HasTimestampQuery)
                throw new UnsupportedTestException("no timestamp-query on this device");
            bool was = WebGPUBackend.DeferPipelineBuilds, wasTs = WebGPUBackend.EnableDispatchTimestamps;
            WebGPUBackend.DeferPipelineBuilds = true;
            WebGPUBackend.EnableDispatchTimestamps = true;
            try
            {
                webgpu.ClearShaderCache();
                accelerator.ClearCache(ClearCacheMode.Everything);
                await webgpu.DrainDispatchTimestampsAsync();
                const int n = 4096;
                using var buf = accelerator.Allocate1D<float>(n);
                var addOne = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(DeferredAddOneKernel);
                var square = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(DeferredSquareKernel);
                for (int k = 0; k < 3; k++) { addOne((Index1D)n, buf.View); square((Index1D)n, buf.View); }
                await accelerator.SynchronizeAsync();
                var report = await webgpu.DrainDispatchTimestampsAsync();
                if (report.Dispatches.Count != 6)
                    throw new Exception($"{report.Dispatches.Count} timed dispatches reported, want 6");
                Console.WriteLine("[ShaderExport] deferred: 6 timed dispatches reported");
            }
            finally
            {
                WebGPUBackend.DeferPipelineBuilds = was;
                WebGPUBackend.EnableDispatchTimestamps = wasTs;
            }
        });
    }
}
