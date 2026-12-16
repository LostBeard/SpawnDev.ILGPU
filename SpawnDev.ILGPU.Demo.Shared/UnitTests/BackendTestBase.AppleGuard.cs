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
    }
}
