using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.ILGPU.WebGL.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void AppleGuardDoubleKernel(Index1D i, ArrayView<double> input, ArrayView<double> output) =>
            output[i] = input[i] * 3.0 + 0.1;

        /// <summary>
        /// WebGLBackend.GuardAppleCompiler follows the renderer string, and the GLSL follows the flag: the guarded
        /// <c>_f64_keep</c> only where Apple's Metal compiler needs it, the identity elsewhere (on D3D the guard doubled the
        /// compile time of heavy double kernels, 2026-12-15).
        /// </summary>
        [TestMethod]
        public async Task AppleGuard_FollowsRenderer_AndGlslFollowsFlag() => await RunTest(async accelerator =>
        {
            foreach (var (renderer, apple) in new (string?, bool)[]
            {
                ("ANGLE (Apple, ANGLE Metal Renderer: Apple M6, Unspecified Version)", true),
                ("Apple GPU", true),
                ("ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 (0x00002786) Direct3D11 vs_5_0 ps_5_0, D3D11)", false),
                ("ANGLE (Intel, Intel(R) HD Graphics 620 Direct3D11 vs_5_0 ps_5_0, D3D11)", false),
                (null, false),
            })
                if (WebGLBackend.IsAppleRenderer(renderer) != apple)
                    throw new Exception($"IsAppleRenderer(\"{renderer}\") = {!apple}, expected {apple}");
            if (accelerator is not WebGLAccelerator webgl)
                throw new UnsupportedTestException("the GLSL guard is WebGL only");
            string name = webgl.Device.Name;
            if (webgl.Backend.GuardAppleCompiler != WebGLBackend.IsAppleRenderer(name))
                throw new Exception($"GuardAppleCompiler = {webgl.Backend.GuardAppleCompiler} on \"{name}\"");
            var method = typeof(BackendTestBase).GetMethod(nameof(AppleGuardDoubleKernel), System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
            var glsl = ((WebGLCompiledKernel)webgl.Backend.Compile(
                global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method), KernelSpecialization.Empty)).GLSLSource;
            const string guarded = "float _f64_keep(float x) { return uintBitsToFloat(floatBitsToUint(x) | uint(gl_VertexID >> 31)); }";
            const string identity = "float _f64_keep(float x) { return x; }";
            bool hasGuarded = glsl.Contains(guarded), hasIdentity = glsl.Contains(identity);
            if (hasGuarded != webgl.Backend.GuardAppleCompiler || hasIdentity == webgl.Backend.GuardAppleCompiler)
                throw new Exception($"GuardAppleCompiler = {webgl.Backend.GuardAppleCompiler} but the GLSL has guarded keep {hasGuarded}, identity keep {hasIdentity}");
            await Task.CompletedTask;
        });

        static void AppleGuardLoopKernel(Index1D i, ArrayView<int> turns, ArrayView<long> output)
        {
            long a = i, b = 1;
            for (int k = 0; k < turns[0]; k++) { long next = a + b * 3; b = a; a = next; }
            output[i] = a ^ b;
        }

        /// <summary>
        /// The 64-bit values a loop carries from turn to turn go through an opaque zero on Apple GPUs (only there), and the
        /// guarded loop gives the right result on this device too.
        /// </summary>
        [TestMethod]
        public async Task AppleGuard_LoopCarriedLongs() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGLAccelerator webgl)
                throw new UnsupportedTestException("the GLSL guard is WebGL only");
            var method = typeof(BackendTestBase).GetMethod(nameof(AppleGuardLoopKernel), System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
            const int n = 64, turns = 40;
            var expected = new long[n];
            for (int i = 0; i < n; i++)
            {
                long a = i, b = 1;
                for (int k = 0; k < turns; k++) { long next = a + b * 3; b = a; a = next; }
                expected[i] = a ^ b;
            }
            bool was = webgl.Backend.GuardAppleCompiler;
            try
            {
                foreach (bool guard in new[] { false, true })
                {
                    webgl.Backend.GuardAppleCompiler = guard;
                    var glsl = ((WebGLCompiledKernel)webgl.Backend.Compile(
                        global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method), KernelSpecialization.Empty)).GLSLSource;
                    int guards = glsl.Split("| uvec2(uint(gl_VertexID >> 31))").Length - 1;
                    if (guards != (guard ? 2 : 0)) throw new Exception($"GuardAppleCompiler = {guard}: {guards} guarded values, the loop carries 2");
                    using var count = accelerator.Allocate1D(new[] { turns });
                    using var output = accelerator.Allocate1D<long>(n);
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(AppleGuardLoopKernel)(n, count.View, output.View);
                    await accelerator.SynchronizeAsync();
                    var got = await output.CopyToHostAsync();
                    for (int i = 0; i < n; i++)
                        if (got[i] != expected[i]) throw new Exception($"GuardAppleCompiler = {guard}, element {i}: {got[i]}, expected {expected[i]}");
                }
            }
            finally { webgl.Backend.GuardAppleCompiler = was; }
        });
    }
}
