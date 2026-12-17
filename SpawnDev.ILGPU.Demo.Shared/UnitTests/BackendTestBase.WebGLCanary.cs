using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void CanaryProbeKernel(Index1D i, ArrayView<int> input, ArrayView<int> output) => output[i] = input[i] * 3 + i;

        /// <summary>
        /// WebGLAccelerator.DebugDispatchCanary: with the known-answer draw after every dispatch, a healthy GPU runs a chain
        /// of dispatches with right results and no canary error (the canary leaves no GL state behind that changes them).
        /// </summary>
        [TestMethod]
        public async Task WebGL_DispatchCanary_HealthyGpu_ResultsUnchanged() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGLAccelerator webgl)
                throw new UnsupportedTestException("the dispatch canary is WebGL only");
            bool saved = WebGLAccelerator.DebugDispatchCanary;
            WebGLAccelerator.DebugDispatchCanary = true;
            try
            {
                using var checkedAccelerator = ((WebGLILGPUDevice)webgl.Device).CreateAccelerator(accelerator.Context);
                const int n = 1000;
                using var a = checkedAccelerator.Allocate1D<int>(n);
                using var b = checkedAccelerator.Allocate1D<int>(n);
                var data = new int[n];
                for (int i = 0; i < n; i++) data[i] = i * 7 - 1500;
                a.CopyFromCPU(data);
                var kernel = checkedAccelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(CanaryProbeKernel);
                for (int round = 0; round < 10; round++)
                {
                    kernel(n, a.View, b.View);
                    kernel(n, b.View, a.View);
                }
                await checkedAccelerator.SynchronizeAsync();
                var got = await a.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                {
                    int want = data[i];
                    for (int round = 0; round < 20; round++) want = want * 3 + i;
                    if (got[i] != want) throw new Exception($"output[{i}] = {got[i]}, expected {want}");
                }
            }
            finally { WebGLAccelerator.DebugDispatchCanary = saved; }
        });

        /// <summary>
        /// A kernel whose threads loop very long can make an Apple GPU abort the draw without an error: zeros, and every
        /// later dispatch too (ML's InstanceNorm broke the whole benchmark page that way, 2026-12-16). Whatever the GPU does, the
        /// host must get the right values or an exception naming the kernel, never silent zeros. It stops at the first abort:
        /// after about three Chrome refuses WebGL to the page, and every later WebGL test would fail.
        /// </summary>
        [TestMethod]
        public async Task WebGL_GpuAbortedDispatch_ThrowsInsteadOfZeros() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGLAccelerator webgl)
                throw new UnsupportedTestException("WebGL only (Apple's GPU aborts the draw there without an error)");
            uint want = LongLoopMix(0u, LongLoopIterations);
            int right = 0; string report = "no abort";
            {
                for (int attempt = 0; attempt < 4; attempt++)
                {
                    using var fresh = ((WebGLILGPUDevice)webgl.Device).CreateAccelerator(accelerator.Context);
                    using var a = fresh.Allocate1D<uint>(64);
                    using var b = fresh.Allocate1D<uint>(64);
                    var k = fresh.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>, int>(LongLoopKernel);
                    string? error = null; uint got = 0;
                    try
                    {
                        k(64, a.View, b.View, LongLoopIterations);
                        await fresh.SynchronizeAsync();
                        got = (await a.CopyToHostAsync())[0];
                    }
                    catch (Exception e) { error = e.Message; }
                    if (error == null && got == want) { right++; continue; }
                    if (error == null)
                        throw new Exception($"attempt {attempt}: 0x{got:x8} instead of 0x{want:x8}, with no exception");
                    if (!error.Contains("known answer") || !error.Contains("LongLoopKernel"))
                        throw new Exception($"attempt {attempt}: the exception does not name the aborted kernel: {error}");
                    report = $"aborted and reported at attempt {attempt}";
                    break;
                }
            }
            Console.WriteLine($"[report] long loop on {webgl.Device.Name}: {right} right, {report}");
            if (report != "no abort")
            {
                // The abort takes Chrome's GPU process down a moment later, and with it the contexts this test class shares between tests:
                // the next test failed with "context has been lost" on every Mac run (2026-12-17). This test broke them, so it replaces
                // them. A loss from any other cause still fails the test that meets it.
                await Task.Delay(2000);
                InvalidateCache();
                InvalidateEmulatedCache();
            }
        });
    }
}
