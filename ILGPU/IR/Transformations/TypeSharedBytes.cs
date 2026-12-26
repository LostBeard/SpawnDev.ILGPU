// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: TypeSharedBytes.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Gives shared memory that a kernel allocates as bytes the type it is used as.
    /// </summary>
    /// <remarks>
    /// For backends whose language cannot view an array as one of another type (WebGPU).
    /// Functions such as <c>GroupExtensions.RadixSort</c> take their working memory as
    /// <c>ArrayView&lt;byte&gt;</c> and cast parts of it. When every cast has the same
    /// element type and no byte is accessed, the memory becomes an array of that type.
    /// All other arrays stay as they are: the backend refuses the cast.
    /// </remarks>
    public sealed class TypeSharedBytes : UnorderedTransformation
    {
        /// <summary>The views of an array of bytes, and what they are used for.</summary>
        private sealed class Bytes
        {
            /// <summary>The views in an order in which each follows its source.</summary>
            public List<Value> Views { get; } = new List<Value>();
            public List<ViewCast> Casts { get; } = new List<ViewCast>();
            public List<GetViewLength> Lengths { get; } = new List<GetViewLength>();
            public TypeNode? ElementType { get; private set; }

            /// <summary>Finds all uses. False if the array has to stay as it is.</summary>
            public bool TryFindUses(Alloca alloca)
            {
                foreach (Value use in alloca.Uses)
                {
                    if (!(use is NewView))
                        return false;
                    Views.Add(use);
                }
                for (int i = 0; i < Views.Count; ++i)
                {
                    foreach (Value use in Views[i].Uses)
                    {
                        switch (use)
                        {
                            case SubViewValue _:
                            case AddressSpaceCast _:
                                Views.Add(use);
                                break;
                            case GetViewLength length:
                                Lengths.Add(length);
                                break;
                            case ViewCast cast:
                                if (ElementType != null &&
                                    ElementType != cast.TargetElementType)
                                {
                                    return false;
                                }
                                ElementType = cast.TargetElementType;
                                Casts.Add(cast);
                                break;
                            default:
                                return false;
                        }
                    }
                }
                if (ElementType == null)
                    return false;
                foreach (var view in Views)
                {
                    // a part that begins inside an element
                    if (view is SubViewValue subView &&
                        subView.Offset.Resolve() is PrimitiveValue offset &&
                        offset.Int64Value % ElementType.Size != 0)
                    {
                        return false;
                    }
                }
                return true;
            }
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var arrays = new List<(Alloca, Bytes)>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    if (!(entry.Value is Alloca alloca) ||
                        alloca.AddressSpace != MemoryAddressSpace.Shared ||
                        alloca.AllocaType.BasicValueType != BasicValueType.Int8)
                    {
                        continue;
                    }
                    var bytes = new Bytes();
                    if (bytes.TryFindUses(alloca))
                        arrays.Add((alloca, bytes));
                }
            }
            foreach (var (alloca, bytes) in arrays)
                Rewrite(builder, alloca, bytes);
            return arrays.Count > 0;
        }

        /// <summary>Rewrites one array.</summary>
        private static void Rewrite(Method.Builder builder, Alloca alloca, Bytes bytes)
        {
            var type = bytes.ElementType.AsNotNull();
            var location = alloca.Location;
            var allocaBuilder = builder[alloca.BasicBlock];
            allocaBuilder.SetupInsertPosition(alloca);

            Value length = alloca.ArrayLength.Resolve();
            Value array;
            if (length is DynamicMemoryLengthValue)
            {
                array = allocaBuilder.CreateDynamicAllocaArray(
                    location,
                    type,
                    MemoryAddressSpace.Shared);
                // a launch gives a number of bytes
                length.Replace(ToBytes(
                    allocaBuilder,
                    location,
                    ((Alloca)array).ArrayLength,
                    type));
                builder[length.BasicBlock].Remove(length);
            }
            else
            {
                array = allocaBuilder.CreateStaticAllocaArray(
                    location,
                    ToElements(allocaBuilder, location, length, type),
                    type,
                    MemoryAddressSpace.Shared);
            }

            var typed = new Dictionary<Value, Value>();
            foreach (var view in bytes.Views)
            {
                var viewBuilder = builder[view.BasicBlock];
                viewBuilder.SetupInsertPosition(view);
                typed[view] = view switch
                {
                    SubViewValue subView => viewBuilder.CreateSubViewValue(
                        view.Location,
                        typed[subView.Source.Resolve()],
                        ToElements(viewBuilder, view.Location, subView.Offset, type),
                        ToElements(viewBuilder, view.Location, subView.Length, type)),
                    AddressSpaceCast cast => viewBuilder.CreateAddressSpaceCast(
                        view.Location,
                        typed[cast.Value.Resolve()],
                        cast.TargetAddressSpace),
                    _ => viewBuilder.CreateNewView(
                        view.Location,
                        array,
                        ToElements(
                            viewBuilder,
                            view.Location,
                            ((NewView)view).Length,
                            type))
                };
            }
            foreach (var cast in bytes.Casts)
            {
                cast.Replace(typed[cast.Value.Resolve()]);
                builder[cast.BasicBlock].Remove(cast);
            }
            foreach (var viewLength in bytes.Lengths)
            {
                var lengthBuilder = builder[viewLength.BasicBlock];
                lengthBuilder.SetupInsertPosition(viewLength);
                viewLength.Replace(ToBytes(
                    lengthBuilder,
                    viewLength.Location,
                    lengthBuilder.CreateGetViewLength(
                        viewLength.Location,
                        typed[viewLength.View.Resolve()],
                        viewLength.LengthType),
                    type));
                lengthBuilder.Remove(viewLength);
            }
            for (int i = bytes.Views.Count - 1; i >= 0; --i)
                builder[bytes.Views[i].BasicBlock].Remove(bytes.Views[i]);
            allocaBuilder.Remove(alloca);
        }

        private static Value ToBytes(
            IRBuilder builder,
            Location location,
            Value elements,
            TypeNode type) =>
            builder.CreateArithmetic(
                location,
                elements,
                builder.CreatePrimitiveValue(
                    location,
                    elements.BasicValueType,
                    type.Size),
                BinaryArithmeticKind.Mul);

        private static Value ToElements(
            IRBuilder builder,
            Location location,
            Value bytes,
            TypeNode type) =>
            builder.CreateArithmetic(
                location,
                bytes,
                builder.CreatePrimitiveValue(
                    location,
                    bytes.BasicValueType,
                    type.Size),
                BinaryArithmeticKind.Div);
    }
}
