// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.Wasm
//                     Which view parameters a kernel provably only reads
// ---------------------------------------------------------------------------------------
//
// A buffer that a dispatch only reads need not be written back from the linear memory: its bytes there are those of its SharedArrayBuffer.
// WasmKernelFunctionGenerator.WrittenParamIndices answers the opposite question by tracing each store's target back to a parameter, and a store
// it cannot trace adds nothing: fine for a diagnostic, unsound for skipping a write-back. Here a parameter counts as read-only only when every
// use of it, and of every address derived from it, is a read; anything not recognized (a store, an atomic, a call, putting the pointer into a
// structure or an integer) makes it written. Wrong answers can only be "written".

using System.Collections.Generic;
using global::ILGPU.IR;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;

namespace SpawnDev.ILGPU.Wasm.Backend
{
    internal static class WasmParamAccess
    {
        /// <summary>Indices (in <see cref="Method.Parameters"/>) of the view and pointer parameters of <paramref name="method"/> that it only reads.</summary>
        public static HashSet<int> ReadOnlyParameters(Method method)
        {
            var result = new HashSet<int>();
            for (int i = 0; i < method.Parameters.Count; i++)
            {
                var p = method.Parameters[i];
                // a view, a pointer, or a structure that holds them (ArrayView1D<T, Stride1D.Dense> is a view plus its extent)
                if (p.ParameterType is not (ViewType or PointerType or StructureType)) continue;
                if (OnlyRead(p)) result.Add(i);
            }
            return result;
        }

        private static bool OnlyRead(Value root)
        {
            var seen = new HashSet<Value>();
            var work = new Stack<Value>();
            work.Push(root);
            while (work.Count > 0)
            {
                var v = work.Pop();
                if (!seen.Add(v)) continue;
                foreach (var use in v.Uses)
                {
                    var user = use.Resolve();
                    switch (user)
                    {
                        // a read through the address
                        case Load:
                        case GetViewLength:
                            continue;
                        // a field of a structure parameter (or of a field of it): a view field is followed, a scalar field (an extent) is only read
                        case GetField field:
                            if (field.Type is ViewType or PointerType or StructureType) work.Push(user);
                            continue;
                        // an address derived from it: its uses must be reads too
                        case LoadElementAddress:
                        case LoadArrayElementAddress:
                        case LoadFieldAddress:
                        case SubViewValue:
                        case ViewCast:
                        case PointerCast:
                        case AddressSpaceCast:
                        case AlignTo:
                        case AsAligned:
                        case NewView:
                        case PhiValue:
                            work.Push(user);
                            continue;
                        // Store (as target: a write; as value: the address escapes), atomics, calls, structures, pointer-to-integer, and
                        // anything this list does not name
                        default:
                            return false;
                    }
                }
            }
            return true;
        }
    }
}
