using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.EmbeddedShadersTestLib;

/// <summary>Kernels this library ships precompiled in its own DLL (Embedded packaging, profiles in the .csproj).</summary>
public static class EmbeddedKernels
{
    /// <summary>a[i] = a[i] * m + 3</summary>
    [PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ScaleAddThree(Index1D i, ArrayView<float> a, float m) => a[i] = a[i] * m + 3f;
}
