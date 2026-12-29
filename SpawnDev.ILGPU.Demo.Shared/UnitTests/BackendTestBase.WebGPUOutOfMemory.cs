using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    /// <summary>
    /// A device without memory can be told from a fault in a kernel: the wait throws <see cref="WebGPUOutOfMemoryException"/>. The browser's own event is sent to the device here, so the test fills no memory.
    /// </summary>
    public abstract partial class BackendTestBase
    {
        [TestMethod(Timeout = 60000)]
        public async Task WebGPU_OutOfMemory_IsAnExceptionOfItsOwn() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu) throw new UnsupportedTestException($"{accelerator.AcceleratorType}: errors of WebGPU only");
            var device = webGpu.NativeAccelerator.NativeDevice!;

            void Send(string errorType)
            {
                using var error = new GPUError(SpawnJSRuntime.Instance.New(errorType, "from the test"));
                using var init = new SpawnJSObject(SpawnJSRuntime.Instance.New("Object"));
                init.JSRef!.Set("error", error);
                using var happened = new Event(SpawnJSRuntime.Instance.New("GPUUncapturedErrorEvent", "uncapturederror", init));
                device.DispatchEvent(happened);
            }
            async Task<Exception?> WaitAsync()
            {
                try { await accelerator.SynchronizeAsync(); return null; }
                catch (Exception e) { return e; }
            }

            Send("GPUOutOfMemoryError");
            var full = await WaitAsync();
            if (full is not WebGPUOutOfMemoryException || !full.Message.Contains("from the test")) throw new Exception($"No memory gave {full?.GetType().Name ?? "no exception"}: {full?.Message}");
            // it was told once, and an error of another kind after it is no lack of memory
            if (await WaitAsync() is { } again) throw new Exception($"The error came a second time: {again.Message}");
            Send("GPUValidationError");
            var fault = await WaitAsync();
            if (fault is not InvalidOperationException || fault is WebGPUOutOfMemoryException) throw new Exception($"A fault gave {fault?.GetType().Name ?? "no exception"}: {fault?.Message}");
        });
    }
}
