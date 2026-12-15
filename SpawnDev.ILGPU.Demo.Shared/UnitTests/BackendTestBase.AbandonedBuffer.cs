using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void AllocateUploadAndAbandon(Accelerator accelerator)
        {
            // never disposed: only the finalizer can release it
            var abandoned = accelerator.Allocate1D<int>(16);
            abandoned.CopyFromCPU(new int[16]);
        }

        static void AbandonedBufferProbeKernel(Index1D i, ArrayView<int> output) => output[i] = i * 3;

        /// <summary>
        /// A buffer abandoned (not disposed) right after a small upload, then collected and finalized before the next
        /// submit: the next, unrelated dispatch and readback must still work. On WebGPU the small upload is a record in
        /// the pending batch that names the buffer by its JS id; the finalizer released that id and the next submit
        /// failed "upload target ... is not held" (a failed model load on an Apple Mac, SpawnGen / ML 5.8.73, 2026-12-15).
        /// </summary>
        [TestMethod]
        public async Task AbandonedBufferWithPendingUpload_NextSubmitStillWorks() => await RunTest(async accelerator =>
        {
            AllocateUploadAndAbandon(accelerator);
            // in single-threaded browser .NET the finalizers run only after control returns to the event loop
            for (int round = 0; round < 3; round++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                await Task.Delay(50);
            }
            using var output = accelerator.Allocate1D<int>(16);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(AbandonedBufferProbeKernel);
            kernel(16, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync();
            for (int i = 0; i < 16; i++)
                if (got[i] != i * 3)
                    throw new Exception($"output[{i}] = {got[i]}, expected {i * 3}");
        });
    }
}
