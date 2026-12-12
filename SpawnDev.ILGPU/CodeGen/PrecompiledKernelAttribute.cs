using System;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// Declares that a kernel method should be PRECOMPILED at build time for a given backend +
/// capability profile (precompiled-shaders Layer 2). The MSBuild precompile task scans for this
/// attribute, runs <see cref="ShaderCompiler.Generate"/> per (kernel x profile), and emits the
/// artifact + a manifest that registers it into <see cref="ShaderArtifactCache"/> so the runtime
/// load path can use it instead of transpiling (Layer 3).
///
/// Apply multiple times for multiple (backend, profile) targets. <see cref="Profile"/> names a
/// preset registered in <see cref="CapabilityProfiles"/> (e.g. "WebGPU-Dekker-Subgroups-NativeF16",
/// "Wasm-NativeF64-Subgroups") or a project-defined profile.
///
/// Purely declarative - it has NO runtime effect on its own; precompilation is opt-in via the
/// <c>&lt;SpawnDevPrecompileShaders&gt;</c> csproj flag, and a cache miss always falls back to
/// runtime generation, so the attribute can never change results.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = true, Inherited = false)]
public sealed class PrecompiledKernelAttribute : Attribute
{
    /// <summary>The backend this precompiled target is for (WebGPU / WebGL / Wasm).</summary>
    public AcceleratorType Backend { get; }

    /// <summary>The name of the <see cref="CapabilityProfile"/> preset to precompile against.</summary>
    public string Profile { get; }

    /// <summary>
    /// The group size the kernel is LOADED with (<c>accelerator.LoadStreamKernel(kernel, new KernelSpecialization(GroupSize))</c>),
    /// 0 = none. An explicitly grouped kernel loaded without one compiles with a default group size and every dispatch with
    /// another size rewrites its shader, building a pipeline nobody prebuilt (SD 1.5's first UNet call: nine 0.4-1 s GPU-process
    /// stalls, Lore 2026-12-11). With it, the kernel is precompiled explicitly grouped at this size, under the same cache key as
    /// that load, so the load hits and its dispatches use the shipped shader as is.
    /// <para>Set it ONLY together with the specialized load: an unspecialized load of a kernel marked with a group size asks
    /// for the other key and misses (generates at runtime). Without either, an unspecialized load hits the shipped shader but
    /// a dispatch at another group size rewrites it and builds a pipeline nothing prebuilt.</para>
    /// </summary>
    public int GroupSize { get; set; }

    /// <summary>Declares a precompile target for this kernel.</summary>
    public PrecompiledKernelAttribute(AcceleratorType backend, string profile)
    {
        Backend = backend;
        Profile = profile ?? throw new ArgumentNullException(nameof(profile));
    }
}
