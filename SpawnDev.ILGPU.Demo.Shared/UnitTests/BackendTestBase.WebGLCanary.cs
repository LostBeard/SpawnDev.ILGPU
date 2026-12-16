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
        /// The long loop that intermittently breaks an Apple GPU's WebGL context (Loop_RunsPast100000Iterations: all zeros, no
        /// error), run with the canary on a fresh accelerator several times. On a healthy GPU it must pass; on a Mac the
        /// report names the operation that broke the context.
        /// </summary>
        [TestMethod]
        public async Task WebGL_DispatchCanary_LongLoop() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGLAccelerator webgl)
                throw new UnsupportedTestException("the dispatch canary is WebGL only");
            bool saved = WebGLAccelerator.DebugDispatchCanary;
            WebGLAccelerator.DebugDispatchCanary = true;
            try
            {
                for (int attempt = 0; attempt < 5; attempt++)
                {
                    using var checkedAccelerator = ((WebGLILGPUDevice)webgl.Device).CreateAccelerator(accelerator.Context);
                    using var a = checkedAccelerator.Allocate1D<uint>(64);
                    using var b = checkedAccelerator.Allocate1D<uint>(64);
                    var k = checkedAccelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>, int>(LongLoopKernel);
                    k(64, a.View, b.View, LongLoopIterations);
                    await checkedAccelerator.SynchronizeAsync();
                    var ra = await a.CopyToHostAsync();
                    uint want = LongLoopMix(0u, LongLoopIterations);
                    if (ra[0] != want)
                        throw new Exception($"attempt {attempt}: 0x{ra[0]:x8}, expected 0x{want:x8}, and the canary did not report it");
                }
            }
            finally { WebGLAccelerator.DebugDispatchCanary = saved; }
        });
    }
}
