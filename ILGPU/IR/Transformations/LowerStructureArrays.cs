// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LowerStructureArrays.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Collections.Generic;
using static ILGPU.IR.Transformations.LowerPointerArithmetic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Turns arrays inside of local structures into arrays of the kernel.
    /// </summary>
    /// <remarks>
    /// For backends whose language has no pointer arithmetic (WebGPU, WebGL). The elements of
    /// a fixed buffer (<c>fixed int V[4]</c>) and of an inline array are fields, one behind
    /// the other, and <c>V[i]</c> moves the address of the first one. All fields a moved
    /// address can reach become the elements of an array; the other fields stay where they
    /// are. A structure in a buffer cannot be taken apart like this: a kernel has to copy it
    /// into a variable first.
    /// </remarks>
    public sealed class LowerStructureArrays : UnorderedTransformation
    {
        /// <summary>Fields of the structure that become an array.</summary>
        private sealed class Run
        {
            public Run(TypeNode elementType, long start, int length)
            {
                ElementType = elementType;
                Start = start;
                Length = length;
            }

            public TypeNode ElementType { get; }

            /// <summary>The offset of the first element in the structure.</summary>
            public long Start { get; }

            /// <summary>The number of elements.</summary>
            public int Length { get; }

            /// <summary>The array.</summary>
            public Value? Array { get; set; }
        }

        /// <summary>An address inside the structure.</summary>
        private sealed class Address
        {
            public Address(Form form, long anchor)
            {
                Form = form;
                Anchor = anchor;
            }

            /// <summary>The bytes from the start of the structure.</summary>
            public Form Form { get; }

            /// <summary>
            /// The offset from which the address was moved: <c>V[i - 1]</c> belongs to V.
            /// </summary>
            public long Anchor { get; }

            public bool IsMoved => Form.Terms.Count > 0;

            /// <summary>True for uses other than the computation of an address.</summary>
            public bool IsUsed { get; set; }
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var structures = new List<Alloca>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is Alloca
                        {
                            IsSimpleAllocation: true,
                            AddressSpace: MemoryAddressSpace.Local,
                            AllocaType: StructureType
                        } alloca)
                    {
                        structures.Add(alloca);
                    }
                }
            }
            bool result = false;
            foreach (var structure in structures)
                result |= new Splitter(builder, structure).Perform();
            return result;
        }

        private sealed class Splitter
        {
            private readonly Method.Builder builder;
            private readonly Alloca alloca;
            private readonly StructureType type;
            private readonly Dictionary<long, int> fieldAt = new Dictionary<long, int>();
            private readonly Run?[] runOf;
            private readonly List<Run> runs = new List<Run>();
            private readonly Dictionary<Value, Address> addresses =
                new Dictionary<Value, Address>();
            private readonly List<Value> order = new List<Value>();
            private readonly List<Load> loads = new List<Load>();
            private readonly List<Store> stores = new List<Store>();

            public Splitter(Method.Builder builder, Alloca alloca)
            {
                this.builder = builder;
                this.alloca = alloca;
                type = (StructureType)alloca.AllocaType;
                runOf = new Run?[type.NumFields];
                for (int i = 0; i < type.NumFields; ++i)
                    fieldAt.TryAdd(OffsetOf(type, i), i);
            }

            /// <summary>
            /// Everything is checked before anything is changed: a structure whose address
            /// is used in another way stays as it is.
            /// </summary>
            public bool Perform()
            {
                if (!TryFindAddresses() || runs.Count < 1)
                    return false;
                var replacements = new List<Value>();
                foreach (var address in order)
                {
                    var info = addresses[address];
                    if (!info.IsUsed)
                        continue;
                    if (IsWholeAccess(address, info))
                    {
                        if (!TryAddWholeAccesses(address, info))
                            return false;
                    }
                    else if (info.IsMoved || TouchesRun(info, ElementTypeOf(address)))
                    {
                        if (!TryFindElement(address, info, out _, out _, out _))
                            return false;
                        replacements.Add(address);
                    }
                }

                var block = PositionAfter(alloca);
                foreach (var run in runs)
                {
                    var array = block.CreateNewArray(
                        alloca.Location,
                        block.CreateArrayType(run.ElementType, 1));
                    array.Add(block.CreatePrimitiveValue(alloca.Location, run.Length));
                    run.Array = array.Seal();
                }
                foreach (var load in loads)
                    Lower(load);
                foreach (var store in stores)
                    Lower(store);
                foreach (var address in replacements)
                    Replace(address);
                return true;
            }

            private static long OffsetOf(StructureType type, int field) =>
                type.GetOffset(new FieldAccess(field));

            private static TypeNode FieldOf(TypeNode type, int field) =>
                type is StructureType structureType ? structureType.Fields[field] : type;

            private static long OffsetIn(TypeNode type, int field) =>
                type is StructureType structureType ? OffsetOf(structureType, field) : 0;

            #region Analysis

            private bool TryFindAddresses()
            {
                var work = new Queue<Value>();
                void Add(Value address, Form form, long anchor)
                {
                    if (!addresses.TryAdd(address, new Address(form, anchor)))
                        return;
                    order.Add(address);
                    work.Enqueue(address);
                }

                Add(alloca, new Form(new Root(alloca, type)), 0);
                while (work.Count > 0)
                {
                    var address = work.Dequeue();
                    var info = addresses[address];
                    foreach (var use in address.Uses)
                    {
                        Value user = use.Resolve();
                        switch (user)
                        {
                            case AddressSpaceCast cast when cast.Type is PointerType:
                                Add(cast, info.Form, info.Anchor);
                                break;
                            case PointerCast cast:
                                Add(cast, info.Form, info.Anchor);
                                break;
                            case LoadFieldAddress field:
                                Add(
                                    field,
                                    new Form(info.Form).Add(field.StructureType.GetOffset(
                                        field.FieldSpan.Access)),
                                    info.Anchor);
                                break;
                            case LoadElementAddress element when
                                element.Source.Resolve() == address:
                                var elementType = ElementTypeOf(element);
                                var form = new Form(info.Form).Add(
                                    element.Offset,
                                    SizeOf(elementType));
                                if (!info.IsMoved && form.Terms.Count > 0 &&
                                    !TryAddRun(info.Form.Constant, elementType))
                                {
                                    return false;
                                }
                                Add(
                                    element,
                                    form,
                                    info.IsMoved ? info.Anchor : info.Form.Constant);
                                break;
                            default:
                                // An address in a loop can be moved there
                                if (IsChosen(user) && !info.IsMoved &&
                                    !TryAddRun(info.Form.Constant, ElementTypeOf(address)))
                                {
                                    return false;
                                }
                                // The address itself is stored
                                if (user is Store store && store.Value.Resolve() == address)
                                    return false;
                                info.IsUsed = true;
                                break;
                        }
                    }
                }
                return true;
            }

            /// <summary>
            /// Finds all elements of the given type one behind the other, around an offset.
            /// </summary>
            private bool TryAddRun(long offset, TypeNode elementType)
            {
                int size = SizeOf(elementType);
                if (!IsElementAt(offset, elementType))
                    return false;
                long start = offset;
                while (IsElementAt(start - size, elementType))
                    start -= size;
                long end = offset + size;
                while (IsElementAt(end, elementType))
                    end += size;

                var run = new Run(elementType, start, (int)((end - start) / size));
                bool isNew = false;
                for (long at = start; at < end; at += size)
                {
                    int first = fieldAt[at];
                    for (int i = 0, e = StructureType.GetNumFields(elementType); i < e; ++i)
                    {
                        if (runOf[first + i] is not { } other)
                        {
                            runOf[first + i] = run;
                            isNew = true;
                        }
                        else if (other != run && (isNew || other.Start != start ||
                            other.ElementType != elementType))
                        {
                            return false;
                        }
                    }
                }
                if (isNew)
                    runs.Add(run);
                return true;
            }

            private bool IsElementAt(long offset, TypeNode elementType)
            {
                if (elementType.IsVoidType || !fieldAt.TryGetValue(offset, out int first))
                    return false;
                int count = StructureType.GetNumFields(elementType);
                if (first + count > type.NumFields)
                    return false;
                for (int i = 0; i < count; ++i)
                {
                    if (type.Fields[first + i] != FieldOf(elementType, i) ||
                        OffsetOf(type, first + i) != offset + OffsetIn(elementType, i))
                    {
                        return false;
                    }
                }
                return true;
            }

            private bool TouchesRun(Address address, TypeNode accessType)
            {
                long start = address.Form.Constant;
                long end = start + SizeOf(accessType);
                for (int i = 0; i < type.NumFields; ++i)
                {
                    long offset = OffsetOf(type, i);
                    if (runOf[i] is not null && offset < end &&
                        start < offset + type.Fields[i].Size)
                    {
                        return true;
                    }
                }
                return false;
            }

            /// <summary>
            /// True if the structure, or a part of it that is more than an element, is
            /// read or written.
            /// </summary>
            private bool IsWholeAccess(Value address, Address info) =>
                !info.IsMoved && ElementTypeOf(address) is StructureType accessType &&
                TouchesRun(info, accessType) &&
                !TryFindElement(address, info, out _, out _, out _);

            private bool TryAddWholeAccesses(Value address, Address info)
            {
                // It has to have the same fields
                if (!IsElementAt(info.Form.Constant, ElementTypeOf(address)))
                    return false;
                foreach (var use in address.Uses)
                {
                    Value user = use.Resolve();
                    if (addresses.ContainsKey(user))
                        continue;
                    if (user is Load load)
                        loads.Add(load);
                    else if (user is Store store)
                        stores.Add(store);
                    else
                        return false;
                }
                return true;
            }

            /// <summary>Finds the element, or the field of an element, of an address.</summary>
            private bool TryFindElement(
                Value address,
                Address info,
                out Run run,
                out long index,
                out FieldSpan? field)
            {
                run = null!;
                index = 0;
                field = null;
                long anchor = info.IsMoved ? info.Anchor : info.Form.Constant;
                Run? found = null;
                foreach (var candidate in runs)
                {
                    if (candidate.Start <= anchor &&
                        anchor < candidate.Start + (long)candidate.Length *
                            SizeOf(candidate.ElementType))
                    {
                        found = candidate;
                    }
                }
                if (found is null)
                    return false;
                run = found;

                int size = SizeOf(run.ElementType);
                foreach (var (_, factor) in info.Form.Terms)
                {
                    if (factor % size != 0)
                        return false;
                }
                long offset = info.Form.Constant - run.Start;
                long inner = ((offset % size) + size) % size;
                index = (offset - inner) / size;

                var accessType = ElementTypeOf(address);
                if (accessType == run.ElementType)
                    return inner == 0;
                if (run.ElementType is not StructureType elementType)
                {
                    // Another number of the same size: LowerPointerArithmetic converts it
                    return inner == 0 && accessType is PrimitiveType &&
                        accessType.Size == size;
                }
                int count = StructureType.GetNumFields(accessType);
                for (int i = 0; i + count <= elementType.NumFields; ++i)
                {
                    if (OffsetOf(elementType, i) != inner)
                        continue;
                    for (int j = 0; j < count; ++j)
                    {
                        if (elementType.Fields[i + j] != FieldOf(accessType, j))
                            return false;
                    }
                    field = new FieldSpan(i, count);
                    return true;
                }
                return false;
            }

            #endregion

            #region Code

            private BasicBlock.Builder PositionAfter(Value value)
            {
                var block = PositionAt(value);
                block.InsertPosition = block.InsertPosition + 1;
                return block;
            }

            private BasicBlock.Builder PositionAt(Value value)
            {
                var block = builder[value.BasicBlock];
                block.SetupInsertPosition(value);
                return block;
            }

            private static Value CreateElementAddress(
                IRBuilder block,
                Location location,
                Run run,
                Value index)
            {
                var element = block.CreateLoadArrayElementAddress(
                    location,
                    run.Array.AsNotNull());
                element.Add(index);
                return element.Seal();
            }

            /// <summary>The address of a field, wherever it is now.</summary>
            private Value CreateFieldAddress(IRBuilder block, Location location, int field)
            {
                if (runOf[field] is not { } run)
                {
                    return block.CreateLoadFieldAddress(
                        location,
                        alloca,
                        new FieldSpan(field));
                }
                long offset = OffsetOf(type, field) - run.Start;
                int size = SizeOf(run.ElementType);
                Value element = CreateElementAddress(
                    block,
                    location,
                    run,
                    block.CreatePrimitiveValue(location, (int)(offset / size)));
                return run.ElementType is StructureType
                    ? block.CreateLoadFieldAddress(
                        location,
                        element,
                        new FieldSpan(
                            field - fieldAt[run.Start + offset / size * size]))
                    : element;
            }

            private void Lower(Load load)
            {
                var location = load.Location;
                var block = PositionAt(load);
                var accessType = (StructureType)load.Type;
                int first = fieldAt[addresses[load.Source.Resolve()].Form.Constant];
                var structure = block.CreateStructure(location, accessType);
                for (int i = 0; i < accessType.NumFields; ++i)
                {
                    structure.Add(accessType.Fields[i] is PaddingType padding
                        ? block.CreateNull(location, padding.PrimitiveType)
                        : block.CreateLoad(
                            location,
                            CreateFieldAddress(block, location, first + i)));
                }
                load.Replace(structure.Seal());
                builder[load.BasicBlock].Remove(load);
            }

            private void Lower(Store store)
            {
                var location = store.Location;
                var block = PositionAt(store);
                var accessType = (StructureType)store.Value.Type;
                int first = fieldAt[addresses[store.Target.Resolve()].Form.Constant];
                for (int i = 0; i < accessType.NumFields; ++i)
                {
                    if (accessType.Fields[i] is PaddingType)
                        continue;
                    block.CreateStore(
                        location,
                        CreateFieldAddress(block, location, first + i),
                        block.CreateGetField(location, store.Value, new FieldAccess(i)));
                }
                builder[store.BasicBlock].Remove(store);
            }

            private void Replace(Value address)
            {
                var info = addresses[address];
                TryFindElement(address, info, out var run, out long index, out var field);
                var location = address.Location;
                var block = PositionAfter(address);
                Value replacement = CreateElementAddress(
                    block,
                    location,
                    run,
                    Lowering.CreateSum(
                        block,
                        location,
                        info.Form.Terms,
                        index,
                        SizeOf(run.ElementType)));
                if (field is { } span)
                    replacement = block.CreateLoadFieldAddress(location, replacement, span);
                var pointerType = (PointerType)address.Type;
                replacement = block.CreatePointerCast(
                    location,
                    replacement,
                    pointerType.ElementType);
                if (((PointerType)replacement.Type).AddressSpace != pointerType.AddressSpace)
                {
                    replacement = block.CreateAddressSpaceCast(
                        location,
                        replacement,
                        pointerType.AddressSpace);
                }
                address.Replace(replacement);
                builder[address.BasicBlock].Remove(address);
            }

            #endregion
        }
    }
}
