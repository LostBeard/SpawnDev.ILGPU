using ILGPU.IR;
using ILGPU.IR.Transformations;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Addresses chosen at run time (<c>ref (c ? ref a[i] : ref b[i])</c>) for the backends whose language has no pointer variables
/// (WGSL, GLSL). <see cref="ChooseElementIndices"/> has turned those within one view into a choice of the index,
/// <see cref="BranchOnChosenMemory"/> those between different memories into a branch at each use, and
/// <see cref="MergeChosenArrays"/> a choice between arrays into one of the start of an array's part.
/// </summary>
internal static class ChosenAddresses
{
    /// <summary>
    /// Refuses a select or phi of addresses that is still there. Written like any other value it gave a shader that does not
    /// compile (WGSL), or one that takes the index of the element for its value (GLSL).
    /// </summary>
    /// <param name="value">The select or phi that is being written.</param>
    /// <param name="backend">The backend that is generating code.</param>
    public static void Refuse(Value value, AcceleratorType backend)
    {
        if (ChooseElementIndices.IsChosenAddress(value))
            throw new UnsupportedKernelFeatureException(
                $"an address chosen at run time between different buffers or local variables in '{value.Method.Name}'",
                backend,
                "Supported are loads, stores and atomics through it. Do not store the address, compare it, choose again from a field of " +
                "it or give it to a method that is not inlined. CUDA, OpenCL, Wasm and the CPU backends run it.");
        if (MergeChosenArrays.IsChosenArray(value))
            throw new UnsupportedKernelFeatureException(
                $"an array chosen at run time in '{value.Method.Name}'",
                backend,
                "Supported are arrays with one dimension and the same constant length that are not created in a loop. CUDA, OpenCL, " +
                "Wasm and the CPU backends run it.");
    }
}
