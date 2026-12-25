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
            public Run(TypeNode elementType, long start, int length, bool isExact)
            {
                ElementType = elementType;
                Start = start;
                Length = length;
                IsExact = isExact;
            }

            public TypeNode ElementType { get; }

            /// <summary>The offset of the first element in the structure.</summary>
            public long Start { get; }

            /// <summary>The number of elements.</summary>
            public int Length { get; }

            /// <summary>The offset behind the last element.</summary>
            public long End => Start + (long)Length * SizeOf(ElementType);

            /// <summary>
            /// True if the bounds are those of a type. Otherwise the array may be shorter:
            /// the fields behind it have the same type.
            /// </summary>
            public bool IsExact { get; }

            /// <summary>The array.</summary>
            public Value? Array { get; set; }
        }

        /// <summary>An address inside the structure.</summary>
        private sealed class Address
        {
            public Address(Form form, long anchor, Address? parent, int size)
            {
                Form = form;
                Anchor = anchor;
                Parent = parent;
                Size = size;
            }

            /// <summary>The address this one was made of.</summary>
            public Address? Parent { get; }

            /// <summary>The size of the value at this address.</summary>
            public int Size { get; }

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
            private readonly List<Run> requests = new List<Run>();
            private readonly List<Run> runs = new List<Run>();
            private readonly Dictionary<Value, Address> addresses =
                new Dictionary<Value, Address>();
            private readonly List<Value> order = new List<Value>();
            private readonly List<Load> loads = new List<Load>();
            private readonly List<Store> stores = new List<Store>();
            private readonly HashSet<Value> removed = new HashSet<Value>();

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
                if (!TryFindAddresses() || requests.Count < 1 || !TryCreateRuns())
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
                // The generators refuse addresses they cannot express, also unused ones
                for (int i = order.Count - 1; i >= 0; --i)
                {
                    if (!order[i].IsReplaced && !HasUses(order[i]))
                        Remove(order[i]);
                }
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
                void Add(Value address, Form form, long anchor, Address? parent)
                {
                    if (!addresses.TryAdd(
                        address,
                        new Address(form, anchor, parent, SizeOf(ElementTypeOf(address)))))
                    {
                        return;
                    }
                    order.Add(address);
                    work.Enqueue(address);
                }

                Add(alloca, new Form(new Root(alloca, type)), 0, null);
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
                                Add(cast, info.Form, info.Anchor, info);
                                break;
                            case PointerCast cast:
                                Add(cast, info.Form, info.Anchor, info);
                                break;
                            case LoadFieldAddress field:
                                Add(
                                    field,
                                    new Form(info.Form).Add(field.StructureType.GetOffset(
                                        field.FieldSpan.Access)),
                                    info.Anchor,
                                    info);
                                break;
                            case LoadElementAddress element when
                                element.Source.Resolve() == address:
                                var elementType = ElementTypeOf(element);
                                var form = new Form(info.Form).Add(
                                    element.Offset,
                                    SizeOf(elementType));
                                if (!info.IsMoved && form.Terms.Count > 0 &&
                                    !TryRequestRun(info, elementType))
                                {
                                    return false;
                                }
                                Add(
                                    element,
                                    form,
                                    info.IsMoved ? info.Anchor : info.Form.Constant,
                                    info);
                                break;
                            default:
                                // An address in a loop can be moved there
                                if (IsChosen(user) && !info.IsMoved &&
                                    !TryRequestRun(info, ElementTypeOf(address)))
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
            /// Finds the array to which an address belongs that will be moved.
            /// </summary>
            private bool TryRequestRun(Address address, TypeNode elementType)
            {
                int size = SizeOf(elementType);
                long start = address.Form.Constant;
                if (!IsElementAt(start, elementType))
                    return false;

                // The part of the structure from which it was taken: an inline array. The
                // type of a fixed buffer is lost when addresses of fields are folded, but
                // not its first element
                Address? part = address;
                while (part is not null && part.Size <= size)
                {
                    long first = part.Form.Constant;
                    if (first < start && CountElements(first, elementType) > start - first)
                        start = first;
                    part = part.Parent;
                }
                if (part is not null && part.Size % size == 0 &&
                    CountElements(part.Form.Constant, elementType) >= part.Size)
                {
                    requests.Add(new Run(
                        elementType,
                        part.Form.Constant,
                        part.Size / size,
                        isExact: true));
                    return true;
                }
                requests.Add(new Run(
                    elementType,
                    start,
                    (int)(CountElements(start, elementType) / size),
                    isExact: false));
                return true;
            }

            /// <summary>
            /// Returns the size of all elements that are one behind the other at an offset.
            /// </summary>
            private long CountElements(long start, TypeNode elementType)
            {
                long end = start;
                while (IsElementAt(end, elementType))
                    end += SizeOf(elementType);
                return end - start;
            }

            /// <summary>
            /// Joins requests for the same elements. Two arrays cannot share elements of
            /// different types.
            /// </summary>
            private bool TryCreateRuns()
            {
                requests.Sort((left, right) => right.IsExact.CompareTo(left.IsExact));
                foreach (var request in requests)
                {
                    var run = request;
                    int size = SizeOf(run.ElementType);
                    for (int i = 0; i < runs.Count;)
                    {
                        var other = runs[i];
                        if (other.Start >= run.End || run.Start >= other.End)
                        {
                            ++i;
                            continue;
                        }
                        if (other.ElementType == run.ElementType &&
                            (other.Start - run.Start) % size == 0)
                        {
                            long start = System.Math.Min(run.Start, other.Start);
                            long end = System.Math.Max(run.End, other.End);
                            run = new Run(
                                run.ElementType,
                                start,
                                (int)((end - start) / size),
                                run.IsExact && other.IsExact);
                            runs.RemoveAt(i);
                            i = 0;
                        }
                        else if (!run.IsExact && other.IsExact && run.Start < other.Start)
                        {
                            // It ends where the other array begins
                            run = new Run(
                                run.ElementType,
                                run.Start,
                                (int)((other.Start - run.Start) / size),
                                false);
                        }
                        else
                        {
                            return false;
                        }
                    }
                    if (run.Length < 1)
                        return false;
                    runs.Add(run);
                }
                foreach (var run in runs)
                {
                    int count = run.Length * StructureType.GetNumFields(run.ElementType);
                    for (int i = 0, first = fieldAt[run.Start]; i < count; ++i)
                        runOf[first + i] = run;
                }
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
                    if (candidate.Start <= anchor && anchor < candidate.End)
                        found = candidate;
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

            private void Remove(Value value)
            {
                removed.Add(value);
                builder[value.BasicBlock].Remove(value);
            }

            /// <summary>A removed value still counts as a use of its operands.</summary>
            private bool HasUses(Value value)
            {
                foreach (var use in value.Uses)
                {
                    if (!removed.Contains(use.Resolve()))
                        return true;
                }
                return false;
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
                Remove(load);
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
                Remove(store);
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
                Remove(address);
            }

            #endregion
        }
    }
}
