using ILGPU.IR;
using ILGPU.IR.Transformations;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Addresses chosen at run time (<c>ref (c ? ref a[i] : ref b[i])</c>) for the backends whose language has no pointer variables
/// (WGSL, GLSL). <see cref="ChooseElementIndices"/> has turned those within one view into a choice of the index.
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
                "Load or store each of them in its own branch, or choose between elements of ONE view or array (supported: the " +
                "index is chosen). CUDA, OpenCL, Wasm and the CPU backends run it.");
    }
}
