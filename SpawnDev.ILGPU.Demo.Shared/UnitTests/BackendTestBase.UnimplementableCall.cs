using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A kernel that calls a method with no IL body and no intrinsic / remap (an InternalCall, like MathF.Cbrt was before
    // 5.4.38) cannot run on a device. Velocity, Wasm, CUDA and OpenCL fail to compile it; WebGPU and WebGL emitted the call
    // as a ZERO ("// Call: X (Unmapped)") and ran: the unremapped MathF.Cbrt came out 0 on WebGPU instead of an error
    // (Data 2026-11-18). Every backend must fail loudly: compiling, launching or synchronizing throws. A run that finishes
    // is the bug. (No suite kernel reached the fallback: kernel-dump --all-browser, 829 kernels, 2026-11-18.)
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.InternalCall)]
        static extern float UnimplementableInternalCall(float x);

        static void UnimplementableCallKernel(Index1D i, ArrayView<float> x, ArrayView<float> y) =>
            y[i] = UnimplementableInternalCall(x[i]) + 1.0f;

        // "Max", "Log" and "Asin" are parts of these names: through 5.4.100 WebGPU and WebGL took the shader function whose name they found
        [MethodImpl(MethodImplOptions.InternalCall)]
        static extern float ReadMaxSpeed(float x, float y);

        [MethodImpl(MethodImplOptions.InternalCall)]
        static extern float LogEntry(float x);

        [MethodImpl(MethodImplOptions.InternalCall)]
        static extern double AsinhOf(double x);

        static void UnimplementableMaxKernel(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = ReadMaxSpeed(x[i], 2f) + 1.0f;

        static void UnimplementableLogKernel(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = LogEntry(x[i]) + 1.0f;

        static void UnimplementableDoubleKernel(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = (float)AsinhOf(x[i]) + 1.0f;

        [TestMethod]
        public async Task Kernel_CallingAMethodWithoutBody_FailsLoudly() => await RunTest(async accelerator =>
        {
            await MustNotCompile(accelerator, "a method", UnimplementableCallKernel);
            await MustNotCompile(accelerator, "ReadMaxSpeed", UnimplementableMaxKernel);
            await MustNotCompile(accelerator, "LogEntry", UnimplementableLogKernel);
            await MustNotCompile(accelerator, "AsinhOf", UnimplementableDoubleKernel);
        });

        static async Task MustNotCompile(Accelerator accelerator, string name, Action<Index1D, ArrayView<float>, ArrayView<float>> action)
        {
            const int n = 64;
            using var x = accelerator.Allocate1D<float>(n);
            using var y = accelerator.Allocate1D<float>(n);
            Exception? error = null;
            float[]? got = null;
            try
            {
                var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(action);
                kernel(n, x.View, y.View);
                await accelerator.SynchronizeAsync();
                got = await y.CopyToHostAsync<float>();
            }
            catch (Exception e)
            {
                error = e;
            }
            if (error == null)
                throw new Exception($"{accelerator.AcceleratorType}: a kernel calling {name} without a body compiled and ran " +
                    $"(y[0] = {got?[0]:R}); it must fail to compile");
            Console.WriteLine($"[report] {accelerator.AcceleratorType}: {error.GetType().Name}: {error.Message.Split('\n')[0]}");
        }
    }
}
