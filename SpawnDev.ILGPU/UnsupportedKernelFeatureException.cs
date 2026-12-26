using System;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// Thrown at kernel compile time when a kernel uses a feature the target backend cannot
/// implement bit-exactly (e.g. sub-word atomic write on WebGL, 64-bit CAS on WebGPU).
///
/// Replaces the prior silent-wrong-output mode where an unsupported intrinsic produced
/// a working kernel that returned garbage on the affected backend. Consumers catching
/// this can either switch backends via <see cref="AcceleratorRequirements"/> or restructure
/// the kernel to avoid the unsupported feature.
///
/// Carries the intrinsic name + target backend + remediation hint in the message so
/// the failure mode is self-documenting.
/// </summary>
public class UnsupportedKernelFeatureException : NotSupportedException
{
    /// <summary>The kernel feature that's unsupported on the target backend.</summary>
    public string Feature { get; }

    /// <summary>The target backend that rejected the feature.</summary>
    public AcceleratorType Backend { get; }

    /// <summary>Suggested remediation (which backend to switch to, or how to restructure).</summary>
    public string Remediation { get; }

    /// <summary>
    /// Creates the exception. The message is
    /// "Kernel feature '<paramref name="feature"/>' is not supported on the <paramref name="backend"/> backend."
    /// followed by <paramref name="remediation"/>.
    /// </summary>
    /// <param name="feature">The unsupported kernel feature (for example the intrinsic name).</param>
    /// <param name="backend">The backend that rejected the feature.</param>
    /// <param name="remediation">Suggested fix, appended to the message.</param>
    public UnsupportedKernelFeatureException(string feature, AcceleratorType backend, string remediation)
        : base($"Kernel feature '{feature}' is not supported on the {backend} backend. {remediation}")
    {
        Feature = feature;
        Backend = backend;
        Remediation = remediation;
    }

    /// <summary>The exception for <c>AlignTo</c> in a kernel: browsers hide the addresses of their buffers.</summary>
    internal static UnsupportedKernelFeatureException AlignTo(AcceleratorType backend) =>
        new("AlignTo in a kernel", backend, "Cut the view on the host (view.AlignTo) and pass both parts to the kernel.");

    /// <summary>The exception for a pointer to a value that is read as one of another structure.</summary>
    internal static UnsupportedKernelFeatureException PointerCast(AcceleratorType backend, string from, string to) =>
        new($"a pointer to {from} used as a pointer to {to}", backend,
            "Read the value with its own type and convert it.");

    /// <summary>The exception for an address as a number, or a comparison of two addresses, whose memory is not known.</summary>
    internal static UnsupportedKernelFeatureException PointerAsNumber(AcceleratorType backend) =>
        new("the address of memory that is not known when the kernel is compiled, as a number or compared with an address in another buffer", backend,
            "Buffers have no addresses here, only places within one buffer or array can be compared. Pass what the kernel has to know (whether two views are the same one, for example) as an argument.");

    /// <summary>
    /// Throws for the address of an element that is counted from another address, not from a view or an array: what LowerPointerArithmetic could not turn into an index. Shader languages have no such
    /// addresses, and the code written for one did not compile.
    /// </summary>
    internal static void ThrowIfMovedPointer(AcceleratorType backend, global::ILGPU.IR.Values.LoadElementAddress address)
    {
        global::ILGPU.IR.Value source = address.Source.Resolve();
        while (source is global::ILGPU.IR.Values.AddressSpaceCast cast)
            source = cast.Value.Resolve();
        if (source.Type is global::ILGPU.IR.Types.PointerType pointer && !(source is global::ILGPU.IR.Values.Alloca { IsSimpleAllocation: false }))
            throw new UnsupportedKernelFeatureException($"a pointer to {pointer.ElementType} moved to a place that is not known when the kernel is compiled (an array inside of a structure in a buffer, for example)", backend,
                "Point into a view or an array created in the kernel. For an array inside of a structure in a buffer: copy the structure into a variable first, and use the array there.");
    }

    /// <summary>The <see cref="Feature"/> of an inline PTX block (<c>CudaAsm.Emit</c>) on a backend other than CUDA.</summary>
    public const string InlinePtxFeature = "CudaAsm.Emit (inline PTX)";

    /// <summary>
    /// The exception for an inline PTX block (<c>CudaAsm.Emit</c>) that reached the code generator of a backend other than
    /// CUDA: an unguarded one, or one behind a condition that is not <c>CudaAsm.IsSupported</c> /
    /// <c>Accelerator.CurrentType</c>. It used to compile to nothing, so the kernel ran without the instruction and
    /// returned wrong values.
    /// </summary>
    /// <param name="backend">The backend that rejected the block.</param>
    /// <param name="methodName">The kernel or helper the block is in, if known.</param>
    internal static UnsupportedKernelFeatureException InlinePtx(AcceleratorType backend, string? methodName) =>
        new(InlinePtxFeature, backend,
            $"{(methodName == null ? "" : $"Method '{methodName}': ")}inline PTX runs only on CUDA. Guard it with " +
            "`if (CudaAsm.IsSupported) { CudaAsm.Emit(...); } else { /* C# fallback */ }`: every other backend " +
            "folds the condition at compile time and compiles only the fallback.");
}
