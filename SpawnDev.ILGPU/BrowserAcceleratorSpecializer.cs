using ILGPU.IR.Transformations;
using ILGPU.IR.Types;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// The accelerator specializer of the browser backends (WebGPU, WebGL, Wasm): folds <see cref="Accelerator.CurrentType"/>
/// to the backend's own <see cref="AcceleratorType"/>, together with the compares and arithmetic built on it, and removes
/// the branches that became dead, the ones written for other backends
/// (<c>if (CudaAsm.IsSupported) { CudaAsm.Emit(...); } else { ... }</c>), with an <see cref="UnreachableCodeElimination"/>
/// of the methods that read the type (every other method keeps its code byte for byte).
/// </summary>
/// <remarks>
/// Through 5.4.59 the browser backends ran no accelerator specializer: the value reached their code generators, which
/// have no code for it, and a kernel reading <c>Accelerator.CurrentType</c> (every <c>CudaAsm.IsSupported</c> guard)
/// did not compile. Only the accelerator type is specialized: the browser generators implement the warp size
/// (WebGPU's subgroup size, Wasm's emulated warp), the int/pointer casts and the alignment operations themselves, and
/// the debug operations are removed by <see cref="RemoveDebugOperations"/> (assertions and output are off: no browser
/// backend implements them).
/// </remarks>
public sealed class BrowserAcceleratorSpecializer : AcceleratorSpecializer
{
    /// <summary>
    /// Creates the specializer of a browser backend.
    /// </summary>
    /// <param name="acceleratorType">The backend's accelerator type (WebGPU, WebGL or Wasm).</param>
    /// <param name="pointerType">The backend's pointer type (unused: pointer casts are left to the generator).</param>
    public BrowserAcceleratorSpecializer(AcceleratorType acceleratorType, PrimitiveType pointerType)
        : base(
              acceleratorType,
              warpSize: null,
              pointerType,
              enableAssertions: false,
              enableIOOperations: false,
              specializePointerCasts: false,
              // Wasm runs no UnreachableCodeElimination after this pass; WebGPU / WebGL do, but removing the branches
              // here too keeps all three the same. Only methods that read Accelerator.CurrentType are touched.
              removeFoldedBranches: true)
    { }
}
