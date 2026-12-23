// ---------------------------------------------------------------------------------------
//                                   SpawnDev.ILGPU
//              WebGPU shared arrays viewed as 16-byte 4-lane elements (ViewCast)
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.IR;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;
using System;
using System.Collections.Generic;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    // A shared array viewed both as 32-bit scalars S (f32/i32/u32) and as a 16-byte struct of four S
    // (`var a = SharedMemory.Allocate<float>(n); var a4 = a.Cast<F4>(); ... a4.AsAligned16()[j]`, a tiled GEMM reading its
    // shared tiles 16 bytes at a time: CUDA ld.shared.v4, Tuvok 2026-11-29). WebGPUBackend.ScanVec4SharedViewCast marks
    // the allocation and SharedMemoryResolver declares it `array<vec4<S>, ceil(n/4)>`. Every view of it is then lowered
    // here, from the view's chain back to the allocation (view casts, sub views, alignment hints):
    //   - a 4-lane element at a scalar index known to be a multiple of 4 is the vec4 `shared_k[i]`, a real pointer: one
    //     16-byte workgroup load or store;
    //   - a scalar element is the lane `shared_k[i >> 2u][i & 3]` (WGSL forbids a pointer to a vector component, so the
    //     address is kept as that reference: WGSLCodeGenerator._vecLaneAddrs);
    //   - a 4-lane element at any other scalar index (a sub view at a run-time or unaligned offset) is assembled lane by
    //     lane (WGSLCodeGenerator._vec4CompositeAddrs), correct whatever the alignment.
    internal sealed partial class WGSLKernelFunctionGenerator
    {
        /// <summary>
        /// The shared array behind <paramref name="view"/> when it is vec4-packed, with the view's start as a scalar
        /// index: the constant part and the run-time parts (i32 expressions).
        /// </summary>
        private bool TryResolveVec4SharedView(Value view, out string sharedVar, out long constScalarOffset, out List<string> dynamicScalarOffsets)
        {
            sharedVar = "";
            constScalarOffset = 0;
            dynamicScalarOffsets = new List<string>();
            var current = view.Resolve();
            while (true)
            {
                switch (current)
                {
                    case ViewCast cast:
                        current = cast.Value.Resolve();
                        continue;
                    case AsAligned aligned when aligned.IsViewOperation:
                        current = aligned.Source.Resolve();
                        continue;
                    case AddressSpaceCast addressCast:
                        current = addressCast.Value.Resolve();
                        continue;
                    case SubViewValue subView:
                        {
                            int lanes = Vec4Lanes(((AddressSpaceType)subView.Type).ElementType);
                            if (subView.Offset.Resolve() is PrimitiveValue constant)
                                constScalarOffset += constant.Int64Value * lanes;
                            else
                                dynamicScalarOffsets.Add(lanes == 1 ? $"i32({SubViewOffsetExpr(subView)})" : $"(i32({SubViewOffsetExpr(subView)}) * {lanes})");
                            current = subView.Source.Resolve();
                            continue;
                        }
                    case NewView newView when newView.Pointer.Resolve() is Alloca { AddressSpace: MemoryAddressSpace.Shared } alloca:
                        sharedVar = Load(alloca).Name;
                        if (_generatorArgs.SharedMemoryResolver.ScalarBackedVars.Contains(sharedVar))
                            _scalarBackedShared.Add(sharedVar);
                        return _generatorArgs.SharedMemoryResolver.Vec4PackedVars.ContainsKey(sharedVar);
                    default:
                        return false;
                }
            }
        }

        /// <summary>Scalars per element of a vec4-packed shared view: 4 for the 16-byte struct, 1 for the scalar.</summary>
        private int Vec4Lanes(TypeNode elementType) => TypeGenerator.IsVec4Element(elementType) ? 4 : 1;

        /// <summary>
        /// The element address <paramref name="value"/> into a vec4-packed shared array (see the file comment). Returns
        /// false when its view is not one.
        /// </summary>
        private bool TryEmitVec4SharedElementAddress(LoadElementAddress value, Variable target, string offsetExpr)
        {
            if (!TryResolveVec4SharedView(value.Source, out string sharedVar, out long constOffset, out var dynamicOffsets))
                return false;
            var elementType = ((AddressSpaceType)value.Type).ElementType;
            bool crossBlock = _crossBlockPointers.Contains(value);
            bool scalarBacked = _scalarBackedShared.Contains(sharedVar);
            if (TypeGenerator.IsVec4Element(elementType))
            {
                if (!scalarBacked && dynamicOffsets.Count == 0 && constOffset % 4 == 0)
                {
                    string vecIndex = constOffset == 0 ? $"i32({offsetExpr})" : $"({constOffset / 4} + i32({offsetExpr}))";
                    if (crossBlock)
                    {
                        _crossBlockPointerExprs[target.Name] = $"{sharedVar}[{vecIndex}]";
                        _crossBlockElementPointers.Add(target.Name);
                    }
                    AppendLine($"let {target.Name} = &{sharedVar}[{vecIndex}];");
                    return true;
                }
                string lane0 = ScalarIndexExpr(constOffset, dynamicOffsets, $"(i32({offsetExpr}) * 4)");
                _vec4CompositeAddrs[target.Name] = (sharedVar, LetScalarIndex(target, lane0, crossBlock));
                return true;
            }
            string scalarIndex = ScalarIndexExpr(constOffset, dynamicOffsets, $"i32({offsetExpr})");
            string index = LetScalarIndex(target, scalarIndex, crossBlock);
            _vecLaneAddrs[target.Name] = scalarBacked ? $"{sharedVar}[{index}]" : $"{sharedVar}[({index}) >> 2u][({index}) & 3]";
            return true;
        }

        private static string ScalarIndexExpr(long constOffset, List<string> dynamicOffsets, string elementIndex)
        {
            var parts = new List<string>(dynamicOffsets);
            if (constOffset != 0) parts.Add(constOffset.ToString());
            parts.Add(elementIndex);
            return parts.Count == 1 ? parts[0] : "(" + string.Join(" + ", parts) + ")";
        }

        /// <summary>
        /// The scalar index as a `let` of the address (computed once where the address is), or inline when the address
        /// is used in another block of the state machine, where that `let` is out of scope (as the bindings' own
        /// cross-block element addresses are, `_crossBlockPointerExprs`).
        /// </summary>
        private string LetScalarIndex(Variable target, string scalarIndex, bool crossBlock)
        {
            if (crossBlock)
                return scalarIndex;
            AppendLine($"let {target.Name}_si : i32 = {scalarIndex};");
            return $"{target.Name}_si";
        }

        /// <summary>A view cast of a vec4-packed shared array emits nothing: its element accesses resolve back through it.</summary>
        public override void GenerateCode(ViewCast value)
        {
            if (!TryResolveVec4SharedView(value, out _, out _, out _))
            {
                base.GenerateCode(value);
                return;
            }
            Bind(value, Load(value.Value));
        }

        /// <summary>
        /// The length of a view of a vec4-packed shared array as an i32 expression, or null: a view cast scales its
        /// source's length by the element sizes (ILGPU's ArrayView.Cast), a sub view and a new view carry their own.
        /// </summary>
        private string? Vec4SharedViewLengthExpr(Value view)
        {
            view = view.Resolve();
            switch (view)
            {
                case ViewCast cast:
                    {
                        string? inner = Vec4SharedViewLengthExpr(cast.Value);
                        int from = Vec4Lanes(cast.SourceElementType), to = Vec4Lanes(cast.TargetElementType);
                        return inner == null ? null : $"(({inner}) * {from} / {to})";
                    }
                case AsAligned aligned when aligned.IsViewOperation:
                    return Vec4SharedViewLengthExpr(aligned.Source);
                case AddressSpaceCast addressCast:
                    return Vec4SharedViewLengthExpr(addressCast.Value);
                case SubViewValue subView:
                    return LengthOperandExpr(subView.Length);
                case NewView newView:
                    return LengthOperandExpr(newView.Length);
                default:
                    return null;
            }
        }

        /// <summary>A length operand (i32, or 64-bit from <c>SubView(long, long)</c>) as an i32 WGSL expression.</summary>
        private string LengthOperandExpr(Value length)
        {
            bool is64 = Backend.EnableI64Emulation && length.Resolve().BasicValueType == BasicValueType.Int64;
            return ConvertLengthExpr(Load(length).ToString(), is64 ? "emu_i64" : "i32", "i32");
        }
    }
}
