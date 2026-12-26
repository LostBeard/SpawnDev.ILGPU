// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LowerPointerArithmetic.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Collections.Generic;
using System.Numerics;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Turns moved and converted pointers into indices of the view they point into.
    /// </summary>
    /// <remarks>
    /// For backends whose language has no pointer arithmetic (WebGPU, WebGL). Every address
    /// that goes back to an element of one view (or array, or to one local variable) is a
    /// number of bytes from its start: a constant and values with a factor. From it follow the
    /// index of the element, the field of a structure, and the byte within a number. Reading
    /// a part of a number becomes a shift. Writing one happens in local variables only: in a
    /// buffer another thread could write the rest of the number at the same time. What cannot
    /// be expressed stays as it is, and the backends refuse it. Offsets in bytes that are not
    /// known to be a multiple of an element are limited to 2 GB.
    /// </remarks>
    public sealed class LowerPointerArithmetic : UnorderedTransformation
    {
        /// <summary>The place an address goes back to.</summary>
        internal readonly struct Root
        {
            public Root(Value source, TypeNode elementType)
            {
                Source = source;
                ElementType = elementType;
            }

            /// <summary>A view, an array of the kernel, or a local variable.</summary>
            public Value Source { get; }

            /// <summary>The type of its elements.</summary>
            public TypeNode ElementType { get; }

            /// <summary>Memory only one thread sees.</summary>
            public bool IsPrivate =>
                Source is Alloca { AddressSpace: MemoryAddressSpace.Local } ||
                Source.Type is ArrayType;

            /// <summary>
            /// True if both are the same. The view of a parameter that is a structure is read
            /// from it anew at every use.
            /// </summary>
            public bool Matches(in Root other) =>
                ElementType == other.ElementType && (Source == other.Source ||
                ParameterField(Source) is { } field &&
                ParameterField(other.Source) is { } otherField &&
                field.ObjectValue.Resolve() == otherField.ObjectValue.Resolve() &&
                field.FieldSpan.Equals(otherField.FieldSpan));

            public static GetField? ParameterField(Value source) =>
                source is GetField field && field.ObjectValue.Resolve() is Parameter
                ? field
                : null;
        }

        /// <summary>A number of bytes from the start of a root.</summary>
        internal sealed class Form
        {
            /// <summary>Sums of sums are taken apart this far.</summary>
            private const int MaxDepth = 4;

            private readonly List<(Value Value, long Factor)> terms =
                new List<(Value, long)>();

            public Form(in Root root)
            {
                Root = root;
            }

            public Form(Form other)
                : this(other.Root)
            {
                terms.AddRange(other.terms);
                Constant = other.Constant;
            }

            public Root Root { get; }
            public long Constant { get; private set; }
            public IReadOnlyList<(Value Value, long Factor)> Terms => terms;

            /// <summary>
            /// Adds a value times a factor. Buffers have fewer than 2^31 elements here, so
            /// that the lower 32 bits of every index decide.
            /// </summary>
            public Form Add(Value value, long factor) => Add(value, factor, 0);

            private Form Add(Value value, long factor, int depth)
            {
                value = value.Resolve();
                switch (value)
                {
                    case PrimitiveValue constant when constant.BasicValueType.IsInt():
                        Constant += constant.RawValue * factor;
                        return this;
                    case ConvertValue convert when IsWide(convert) &&
                        IsWide(convert.Value.Resolve()):
                        return Add(convert.Value, factor, depth);
                    case UnaryArithmeticValue { Kind: UnaryArithmeticKind.Neg } negated when
                        IsWide(negated):
                        return Add(negated.Value, -factor, depth);
                    case BinaryArithmeticValue binary when IsWide(binary) &&
                        depth < MaxDepth:
                        var left = binary.Left.Resolve();
                        var right = binary.Right.Resolve();
                        switch (binary.Kind)
                        {
                            case BinaryArithmeticKind.Add:
                                return Add(left, factor, depth + 1).
                                    Add(right, factor, depth + 1);
                            case BinaryArithmeticKind.Sub:
                                return Add(left, factor, depth + 1).
                                    Add(right, -factor, depth + 1);
                            case BinaryArithmeticKind.Mul when
                                right is PrimitiveValue scale:
                                return Add(left, factor * scale.RawValue, depth + 1);
                            case BinaryArithmeticKind.Mul when
                                left is PrimitiveValue scale:
                                return Add(right, factor * scale.RawValue, depth + 1);
                            case BinaryArithmeticKind.Shl when
                                right is PrimitiveValue { RawValue: >= 0 and < 31 } shift:
                                return Add(
                                    left,
                                    factor << (int)shift.RawValue,
                                    depth + 1);
                        }
                        break;
                }

                for (int i = 0; i < terms.Count; ++i)
                {
                    if (terms[i].Value != value)
                        continue;
                    long sum = terms[i].Factor + factor;
                    if (sum == 0)
                        terms.RemoveAt(i);
                    else
                        terms[i] = (value, sum);
                    return this;
                }
                if (factor != 0)
                    terms.Add((value, factor));
                return this;
            }

            public Form Add(long constant)
            {
                Constant += constant;
                return this;
            }

            private static bool IsWide(Value value) =>
                value.BasicValueType is BasicValueType.Int32 or BasicValueType.Int64;
        }

        /// <summary>An element of a root and the byte within it.</summary>
        private readonly struct Place
        {
            public Place(Value index, long inner, Value? innerValue)
            {
                Index = index;
                Inner = inner;
                InnerValue = innerValue;
            }

            /// <summary>The index of the element (an Int32).</summary>
            public Value Index { get; }

            /// <summary>The byte within the element, if it is known.</summary>
            public long Inner { get; }

            /// <summary>The byte within the element, if it is not known.</summary>
            public Value? InnerValue { get; }
        }

        #region Static

        /// <summary>
        /// Returns true for an address computed from another address by a move or by a
        /// conversion of what it points to.
        /// </summary>
        /// <param name="value">The value to check.</param>
        public static bool IsMovedAddress(Value value) =>
            value is PointerCast || value is LoadElementAddress element &&
            element.Source.Type is PointerType &&
            !IsArrayAllocation(element.Source.Resolve());

        private static bool IsArrayAllocation(Value value) =>
            value is Alloca alloca && !alloca.IsSimpleAllocation;

        internal static bool IsChosen(Value value) =>
            value.Type is PointerType && (value is Predicate || value is PhiValue);

        /// <summary>
        /// Returns true for an address that null is chosen for in some cases. Its index is
        /// 0 then: nothing reads it, and a bool beside it says that it is null.
        /// </summary>
        private static bool CanBeNull(Value value)
        {
            if (IsChosen(value))
            {
                foreach (var operand in Operands(value))
                {
                    if (AddressComparison.IsNull(operand))
                        return true;
                }
            }
            return false;
        }

        private static IEnumerable<Value> Operands(Value chosen)
        {
            // The first operand of a predicate is its condition
            for (int i = chosen is Predicate ? 1 : 0; i < chosen.Nodes.Length; ++i)
                yield return chosen[i].Resolve();
        }

        /// <summary>The address the given one is computed from, or null.</summary>
        private static Value? GetBase(Value address) => address switch
        {
            AddressSpaceCast cast when cast.Type is PointerType => cast.Value.Resolve(),
            PointerCast cast => cast.Value.Resolve(),
            LoadFieldAddress field => field.Source.Resolve(),
            LoadElementAddress element when IsMovedAddress(element) =>
                element.Source.Resolve(),
            _ => null,
        };

        internal static int SizeOf(TypeNode type) =>
            type.IsVoidType || type.Size < 1 ? 1 : type.Size;

        internal static TypeNode ElementTypeOf(Value address) =>
            ((PointerType)address.Type).ElementType;

        /// <summary>The bytes of an address that is not computed from another one.</summary>
        private static Form? CreateRootForm(Value address)
        {
            switch (address)
            {
                case Alloca alloca when alloca.IsSimpleAllocation:
                    return new Form(new Root(alloca, alloca.AllocaType));

                case LoadElementAddress element:
                    var type = ElementTypeOf(element);
                    var source = element.Source.Resolve();
                    var offsets = new List<Value> { element.Offset };
                    while (source is SubViewValue subView)
                    {
                        offsets.Add(subView.Offset);
                        source = subView.Source.Resolve();
                    }
                    var form = new Form(new Root(source, type));
                    foreach (var offset in offsets)
                        form.Add(offset, type.Size);
                    return form;

                case LoadArrayElementAddress element when element.Dimensions.Length == 1:
                    return new Form(new Root(
                        element.ArrayValue.Resolve(),
                        ElementTypeOf(element))).Add(
                            element.Dimensions[0],
                            ElementTypeOf(element).Size);

                default:
                    return null;
            }
        }

        private static bool IsNumber(TypeNode type) =>
            type is PrimitiveType primitive && primitive.BasicValueType is
                BasicValueType.Int8 or BasicValueType.Int16 or
                BasicValueType.Int32 or BasicValueType.Int64 or
                BasicValueType.Float32 or BasicValueType.Float64;

        /// <summary>C# reads and writes a bool as a byte.</summary>
        private static bool IsBoolAsByte(TypeNode container, TypeNode type) =>
            container.BasicValueType == BasicValueType.Int1 &&
            type.BasicValueType == BasicValueType.Int8;

        private static BasicValueType BitsOf(int size) => size switch
        {
            1 => BasicValueType.Int8,
            2 => BasicValueType.Int16,
            4 => BasicValueType.Int32,
            _ => BasicValueType.Int64,
        };

        #endregion

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            // Kernels without pointers have nothing to do here
            bool moved = false;
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    Value value = entry.Value;
                    moved |= IsMovedAddress(value) || value is PointerAsIntCast ||
                        CanBeNull(value);
                }
            }
            return moved && new Lowering(builder).Perform();
        }

        internal sealed class Lowering
        {
            private readonly Method.Builder builder;
            private readonly Dictionary<Value, Form?> forms = new Dictionary<Value, Form?>();
            private readonly Stack<(PhiValue.Builder Index, PhiValue Source)> pendingPhis =
                new Stack<(PhiValue.Builder, PhiValue)>();

            /// <summary>Addresses that cannot be told apart: the backends refuse them.</summary>
            private readonly HashSet<PointerAsIntCast> refused =
                new HashSet<PointerAsIntCast>();

            private readonly NullTests nullTests;

            public Lowering(Method.Builder builder)
            {
                this.builder = builder;
                nullTests = new NullTests(builder);
            }

            public bool Perform()
            {
                // Everything that is computed from a moved address
                var moved = new HashSet<Value>();
                var values = new List<Value>();
                foreach (var block in builder.SourceBlocks)
                {
                    foreach (var entry in block)
                        values.Add(entry.Value);
                }
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    foreach (var value in values)
                    {
                        if (value.Type is PointerType && !moved.Contains(value) &&
                            (IsMovedAddress(value) || ComesFrom(value, moved)))
                        {
                            changed |= moved.Add(value);
                        }
                    }
                }

                // Where they lead (this creates the indices of addresses in loops)
                foreach (var value in values)
                {
                    if (moved.Contains(value))
                        Resolve(value);
                    else if (value is PointerAsIntCast cast)
                        Resolve(cast.Value.Resolve());
                }
                CompletePhis();

                bool result = false;
                foreach (var value in values)
                {
                    if (value is CompareValue compare)
                        result |= Lower(compare);
                }
                foreach (var value in values)
                {
                    result |= value switch
                    {
                        Load load when moved.Contains(load.Source.Resolve()) => Lower(load),
                        Store store when moved.Contains(store.Target.Resolve()) =>
                            Lower(store),
                        PointerAsIntCast cast when !refused.Contains(cast) => Lower(cast),
                        _ => false,
                    };
                }
                // Other uses (fields, atomics, calls) take the address of an element or field
                foreach (var value in values)
                {
                    if (moved.Contains(value))
                        result |= Lower(value);
                }
                return result;
            }

            private static bool ComesFrom(Value value, HashSet<Value> moved)
            {
                if (!IsChosen(value))
                    return GetBase(value) is { } source && moved.Contains(source);
                foreach (var operand in Operands(value))
                {
                    if (moved.Contains(operand) || AddressComparison.IsNull(operand))
                        return true;
                }
                return false;
            }

            #region Forms

            /// <summary>
            /// Finds the bytes of an address. Iterative: kernels are compiled in the browser,
            /// on a small stack.
            /// </summary>
            private Form? Resolve(Value root)
            {
                var work = new Stack<Value>();
                work.Push(root);
                while (work.Count > 0)
                {
                    var address = work.Peek();
                    if (forms.ContainsKey(address))
                    {
                        work.Pop();
                        continue;
                    }
                    if (address is PhiValue phi)
                    {
                        // Known before its operands are: an address in a loop reaches itself
                        if (TryFindRoot(phi, out var common))
                        {
                            var index = builder[phi.BasicBlock].CreatePhi(
                                phi.Location,
                                builder[phi.BasicBlock].GetPrimitiveType(
                                    BasicValueType.Int32));
                            forms[phi] = new Form(common).Add(
                                index.PhiValue,
                                SizeOf(ElementTypeOf(phi)));
                            pendingPhis.Push((index, phi));
                        }
                        else
                        {
                            forms[phi] = null;
                        }
                    }
                    else if (address is Predicate predicate)
                    {
                        var whenTrue = predicate.TrueValue.Resolve();
                        var whenFalse = predicate.FalseValue.Resolve();
                        if (!forms.TryGetValue(whenTrue, out var trueForm))
                        {
                            work.Push(whenTrue);
                            continue;
                        }
                        if (!forms.TryGetValue(whenFalse, out var falseForm))
                        {
                            work.Push(whenFalse);
                            continue;
                        }
                        if (AddressComparison.IsNull(whenTrue))
                            trueForm = falseForm;
                        else if (AddressComparison.IsNull(whenFalse))
                            falseForm = trueForm;
                        forms[address] = trueForm is null || falseForm is null ||
                            !trueForm.Root.Matches(falseForm.Root)
                            ? null
                            : trueForm == falseForm
                            ? trueForm
                            : new Form(trueForm.Root).Add(
                                CreatePredicate(predicate, trueForm, falseForm),
                                SizeOf(ElementTypeOf(address)));
                    }
                    else if (GetBase(address) is { } source)
                    {
                        if (!forms.TryGetValue(source, out var form))
                        {
                            work.Push(source);
                            continue;
                        }
                        forms[address] = form is null ? null : Move(address, new Form(form));
                    }
                    else
                    {
                        forms[address] = CreateRootForm(address);
                    }
                    work.Pop();
                }
                return forms[root];
            }

            private static Form Move(Value address, Form form) => address switch
            {
                LoadElementAddress element =>
                    form.Add(element.Offset, SizeOf(ElementTypeOf(element))),
                LoadFieldAddress field =>
                    form.Add(field.StructureType.GetOffset(field.FieldSpan.Access)),
                _ => form,
            };

            private Value CreatePredicate(Predicate address, Form whenTrue, Form whenFalse)
            {
                // In front of the address: what replaces it stands right behind it, and
                // needs this index
                var block = PositionAt(address);
                int size = SizeOf(ElementTypeOf(address));
                return block.CreatePredicate(
                    address.Location,
                    address.Condition,
                    CreateIndex(block, address.Location, whenTrue, size),
                    CreateIndex(block, address.Location, whenFalse, size));
            }

            /// <summary>
            /// Finds the root of an address in a loop. False if that is not always the same.
            /// </summary>
            private static bool TryFindRoot(PhiValue phi, out Root common)
            {
                common = default;
                bool found = false;
                var visited = new HashSet<Value> { phi };
                var work = new Stack<Value>();
                work.Push(phi);
                while (work.Count > 0)
                {
                    var address = work.Pop();
                    if (AddressComparison.IsNull(address))
                        continue;
                    if (IsChosen(address))
                    {
                        foreach (var operand in Operands(address))
                        {
                            if (visited.Add(operand))
                                work.Push(operand);
                        }
                    }
                    else if (GetBase(address) is { } source)
                    {
                        if (visited.Add(source))
                            work.Push(source);
                    }
                    else
                    {
                        if (CreateRootForm(address) is not { } form ||
                            found && !form.Root.Matches(common))
                        {
                            return false;
                        }
                        common = form.Root;
                        found = true;
                    }
                }
                return found;
            }

            private void CompletePhis()
            {
                while (pendingPhis.Count > 0)
                {
                    var (index, source) = pendingPhis.Pop();
                    int size = SizeOf(ElementTypeOf(source));
                    for (int i = 0, e = source.Nodes.Length; i < e; ++i)
                    {
                        var operand = source.Nodes[i].Resolve();
                        if (Resolve(operand) is not { } form)
                        {
                            // Null
                            var block = builder[source.Sources[i]];
                            block.SetupInsertPositionToEnd();
                            index.AddArgument(
                                source.Sources[i],
                                block.CreatePrimitiveValue(source.Location, 0));
                            continue;
                        }
                        // The index of another address in a loop is there already
                        index.AddArgument(
                            source.Sources[i],
                            form.Constant == 0 && form.Terms.Count == 1 &&
                            form.Terms[0].Factor == size &&
                            form.Terms[0].Value.BasicValueType == BasicValueType.Int32
                            ? form.Terms[0].Value
                            : CreateIndex(
                                PositionAfter(operand),
                                operand.Location,
                                form,
                                size));
                    }
                    index.Seal();
                }
            }

            #endregion

            #region Code

            /// <summary>The block builder right after a value (after all phis for one).</summary>
            private BasicBlock.Builder PositionAfter(Value value)
            {
                var block = builder[value.BasicBlock];
                if (value is PhiValue)
                {
                    int position = block.Count;
                    foreach (var entry in block.BasicBlock)
                    {
                        if (!(entry.DirectTarget is PhiValue))
                        {
                            position = entry.Index;
                            break;
                        }
                    }
                    block.InsertPosition = position;
                }
                else
                {
                    block.SetupInsertPosition(value);
                    block.InsertPosition = block.InsertPosition + 1;
                }
                return block;
            }

            private BasicBlock.Builder PositionAt(Value value)
            {
                var block = builder[value.BasicBlock];
                block.SetupInsertPosition(value);
                return block;
            }

            /// <summary>The sum of the terms (an Int32), each factor divided by a size.</summary>
            internal static Value CreateSum(
                IRBuilder block,
                Location location,
                IEnumerable<(Value Value, long Factor)> terms,
                long constant,
                long size)
            {
                Value? sum = null;
                foreach (var (value, factor) in terms)
                {
                    int scale = unchecked((int)(factor / size));
                    bool negative = scale < 0 && sum is not null;
                    // The value can be a load this pass has replaced
                    Value term = block.CreateConvert(
                        location,
                        value.Resolve(),
                        BasicValueType.Int32);
                    if (scale != 1 && !(negative && scale == -1))
                    {
                        term = block.CreateArithmetic(
                            location,
                            term,
                            block.CreatePrimitiveValue(location, negative ? -scale : scale),
                            BinaryArithmeticKind.Mul);
                    }
                    sum = sum is null
                        ? term
                        : block.CreateArithmetic(
                            location,
                            sum,
                            term,
                            negative ? BinaryArithmeticKind.Sub : BinaryArithmeticKind.Add);
                }
                if (sum is null)
                    return block.CreatePrimitiveValue(location, unchecked((int)constant));
                return constant == 0
                    ? sum
                    : block.CreateArithmetic(
                        location,
                        sum,
                        block.CreatePrimitiveValue(location, unchecked((int)constant)),
                        BinaryArithmeticKind.Add);
            }

            /// <summary>The bytes in units of a size. They are taken to be a multiple.</summary>
            private static Value CreateIndex(
                IRBuilder block,
                Location location,
                Form form,
                int size)
            {
                bool multiple = form.Constant % size == 0;
                foreach (var (_, factor) in form.Terms)
                    multiple &= factor % size == 0;
                if (multiple)
                {
                    return CreateSum(
                        block,
                        location,
                        form.Terms,
                        form.Constant / size,
                        size);
                }
                var bytes = CreateSum(block, location, form.Terms, form.Constant, 1);
                return Divide(block, location, bytes, size);
            }

            private static Value Divide(
                IRBuilder block,
                Location location,
                Value bytes,
                int size) =>
                block.CreateArithmetic(
                    location,
                    bytes,
                    block.CreatePrimitiveValue(
                        location,
                        BitOperations.IsPow2(size) ? BitOperations.Log2((uint)size) : size),
                    BitOperations.IsPow2(size)
                    ? BinaryArithmeticKind.Shr
                    : BinaryArithmeticKind.Div);

            /// <summary>
            /// Finds the element of the root and the byte within it, if the elements are
            /// numbers or the byte is known.
            /// </summary>
            private static bool TryGetPlace(
                IRBuilder block,
                Location location,
                Form form,
                out Place place)
            {
                int size = SizeOf(form.Root.ElementType);
                var whole = new List<(Value, long)>();
                var parts = new List<(Value, long)>();
                foreach (var term in form.Terms)
                    (term.Factor % size == 0 ? whole : parts).Add(term);

                long inner = form.Constant % size;
                if (inner < 0)
                    inner += size;
                if (parts.Count == 0)
                {
                    place = new Place(
                        CreateSum(
                            block,
                            location,
                            whole,
                            (form.Constant - inner) / size,
                            size),
                        inner,
                        null);
                    return true;
                }

                place = default;
                if (!BitOperations.IsPow2(size))
                    return false;
                var bytes = CreateSum(block, location, parts, form.Constant, 1);
                var index = Divide(block, location, bytes, size);
                if (whole.Count > 0)
                {
                    index = block.CreateArithmetic(
                        location,
                        CreateSum(block, location, whole, 0, size),
                        index,
                        BinaryArithmeticKind.Add);
                }
                place = new Place(
                    index,
                    0,
                    block.CreateArithmetic(
                        location,
                        bytes,
                        block.CreatePrimitiveValue(location, size - 1),
                        BinaryArithmeticKind.And));
                return true;
            }

            /// <summary>The address of an element of a root.</summary>
            private static Value CreateElementAddress(
                IRBuilder block,
                Location location,
                in Root root,
                Value index)
            {
                switch (root.Source)
                {
                    case Alloca alloca when alloca.IsSimpleAllocation:
                        return alloca;
                    case Value array when array.Type is ArrayType:
                        var element = block.CreateLoadArrayElementAddress(location, array);
                        element.Add(index);
                        return element.Seal();
                    default:
                        return block.CreateLoadElementAddress(
                            location,
                            Root.ParameterField(root.Source) is { } field
                            ? block.CreateGetField(
                                location,
                                field.ObjectValue,
                                field.FieldSpan).Resolve()
                            : root.Source,
                            index);
                }
            }

            /// <summary>The field of a structure that holds the given bytes.</summary>
            private static bool TryFindField(
                StructureType type,
                long inner,
                int size,
                out FieldAccess access,
                out long offset)
            {
                for (int i = 0; i < type.NumFields; ++i)
                {
                    access = new FieldAccess(i);
                    offset = type.GetOffset(access);
                    if (offset <= inner && inner + size <= offset + type.Fields[i].Size)
                        return true;
                }
                access = default;
                offset = 0;
                return false;
            }

            /// <summary>
            /// True if a number of the given size would start at a byte that is no multiple of
            /// it: such an access is not possible on a GPU.
            /// </summary>
            private static bool IsMisaligned(in Place place, int size) =>
                place.InnerValue is null && place.Inner % size != 0;

            /// <summary>
            /// The address of the number that holds what an address points to.
            /// </summary>
            private static bool TryGetContainer(
                IRBuilder block,
                Location location,
                in Root root,
                in Place place,
                int size,
                out Value address,
                out long inner)
            {
                address = CreateElementAddress(block, location, root, place.Index);
                inner = place.Inner;
                if (root.ElementType is not StructureType structureType)
                {
                    return IsNumber(root.ElementType) ||
                        root.ElementType.BasicValueType == BasicValueType.Int1;
                }
                if (place.InnerValue is not null ||
                    !TryFindField(
                        structureType,
                        inner,
                        size,
                        out var access,
                        out long offset) ||
                    !IsNumber(structureType.Fields[access.Index]) &&
                    structureType.Fields[access.Index].BasicValueType != BasicValueType.Int1)
                {
                    return false;
                }
                address = block.CreateLoadFieldAddress(
                    location,
                    address,
                    new FieldSpan(access));
                inner -= offset;
                return true;
            }

            private static Value LoadBits(IRBuilder block, Location location, Value address)
            {
                Value value = block.CreateLoad(location, address);
                return value.BasicValueType.IsFloat()
                    ? block.CreateFloatAsIntCast(location, value)
                    : value;
            }

            private static Value Widen(
                IRBuilder block,
                Location location,
                Value value,
                BasicValueType type) =>
                block.CreateConvert(
                    location,
                    value,
                    block.GetPrimitiveType(type),
                    ConvertFlags.SourceUnsigned);

            /// <summary>The number of bits to shift by for a byte within a number.</summary>
            private static Value CreateShift(
                IRBuilder block,
                Location location,
                long inner,
                Value? innerValue) =>
                innerValue is null
                ? block.CreatePrimitiveValue(location, (int)inner * 8)
                : block.CreateArithmetic(
                    location,
                    innerValue,
                    block.CreatePrimitiveValue(location, 3),
                    BinaryArithmeticKind.Shl);

            private bool Lower(Load load)
            {
                var type = load.Type;
                if (forms[load.Source.Resolve()] is not { } form || !IsNumber(type) ||
                    type == form.Root.ElementType)
                {
                    return false;
                }
                int size = type.Size;
                var location = load.Location;
                var block = PositionAt(load);
                if (!TryGetPlace(block, location, form, out var place) ||
                    IsMisaligned(place, IsNumber(form.Root.ElementType) ? size : 1))
                {
                    return false;
                }

                Value bits;
                int rootSize = SizeOf(form.Root.ElementType);
                if (IsNumber(form.Root.ElementType) && rootSize < size)
                {
                    // Several elements, the first one has the lowest bits
                    var target = BitsOf(size);
                    bits = Widen(
                        block,
                        location,
                        LoadBits(
                            block,
                            location,
                            CreateElementAddress(block, location, form.Root, place.Index)),
                        target);
                    for (int i = 1; i < size / rootSize; ++i)
                    {
                        var next = block.CreateArithmetic(
                            location,
                            place.Index,
                            block.CreatePrimitiveValue(location, i),
                            BinaryArithmeticKind.Add);
                        var part = Widen(
                            block,
                            location,
                            LoadBits(
                                block,
                                location,
                                CreateElementAddress(block, location, form.Root, next)),
                            target);
                        bits = block.CreateArithmetic(
                            location,
                            bits,
                            block.CreateArithmetic(
                                location,
                                part,
                                block.CreatePrimitiveValue(location, i * rootSize * 8),
                                BinaryArithmeticKind.Shl),
                            BinaryArithmeticKind.Or);
                    }
                }
                else
                {
                    if (!TryGetContainer(
                        block,
                        location,
                        form.Root,
                        place,
                        size,
                        out var address,
                        out long inner))
                    {
                        return false;
                    }
                    var container = ElementTypeOf(address);
                    if (container == type)
                    {
                        Replace(load, block.CreateLoad(location, address));
                        return true;
                    }
                    if (IsBoolAsByte(container, type))
                    {
                        Replace(
                            load,
                            Widen(
                                block,
                                location,
                                block.CreateLoad(location, address),
                                BasicValueType.Int8));
                        return true;
                    }
                    if (!IsNumber(container))
                        return false;
                    bits = LoadBits(block, location, address);
                    if (container.Size > size && (place.InnerValue is not null || inner != 0))
                    {
                        if (container.Size < 4)
                            bits = Widen(block, location, bits, BasicValueType.Int32);
                        bits = block.CreateArithmetic(
                            location,
                            bits,
                            CreateShift(block, location, inner, place.InnerValue),
                            BinaryArithmeticKind.Shr);
                    }
                    bits = block.CreateConvert(location, bits, BitsOf(size));
                }
                Replace(
                    load,
                    type.BasicValueType.IsFloat()
                    ? block.CreateIntAsFloatCast(location, bits)
                    : bits);
                return true;
            }

            /// <summary>
            /// Stores a number into several elements, its lowest bits into the first one.
            /// </summary>
            private static void StoreParts(
                IRBuilder block,
                Location location,
                in Root root,
                in Place place,
                Value value,
                int partSize)
            {
                int size = value.Type.Size;
                if (value.BasicValueType.IsFloat())
                    value = block.CreateFloatAsIntCast(location, value);
                bool isFloat = root.ElementType.BasicValueType.IsFloat();
                for (int i = 0; i < size / partSize; ++i)
                {
                    Value part = i == 0
                        ? value
                        : block.CreateArithmetic(
                            location,
                            size < 4
                            ? Widen(block, location, value, BasicValueType.Int32)
                            : value,
                            block.CreatePrimitiveValue(location, i * partSize * 8),
                            BinaryArithmeticKind.Shr);
                    part = block.CreateConvert(location, part, BitsOf(partSize));
                    if (isFloat)
                        part = block.CreateIntAsFloatCast(location, part);
                    Value index = i == 0
                        ? place.Index
                        : block.CreateArithmetic(
                            location,
                            place.Index,
                            block.CreatePrimitiveValue(location, i),
                            BinaryArithmeticKind.Add);
                    block.CreateStore(
                        location,
                        CreateElementAddress(block, location, root, index),
                        part);
                }
            }

            private bool Lower(Store store)
            {
                Value value = store.Value;
                var type = value.Type;
                if (forms[store.Target.Resolve()] is not { } form || !IsNumber(type) ||
                    type == form.Root.ElementType)
                {
                    return false;
                }
                int size = type.Size;
                int rootSize = SizeOf(form.Root.ElementType);
                var location = store.Location;
                var block = PositionAt(store);
                if (!TryGetPlace(block, location, form, out var place) ||
                    IsMisaligned(place, IsNumber(form.Root.ElementType) ? size : 1))
                {
                    return false;
                }
                if (IsNumber(form.Root.ElementType) && rootSize < size)
                {
                    StoreParts(block, location, form.Root, place, value, rootSize);
                    builder[store.BasicBlock].Remove(store);
                    return true;
                }
                if (!TryGetContainer(
                        block,
                        location,
                        form.Root,
                        place,
                        size,
                        out var address,
                        out long inner))
                {
                    return false;
                }

                var container = ElementTypeOf(address);
                if (IsBoolAsByte(container, type))
                {
                    value = block.CreateCompare(
                        location,
                        value,
                        block.CreatePrimitiveValue(location, BasicValueType.Int8, 0),
                        CompareKind.NotEqual);
                }
                else if (container != type)
                {
                    if (!IsNumber(container))
                        return false;
                    // A part of a number: another thread could write the rest of it
                    if (container.Size > size && !form.Root.IsPrivate)
                        return false;
                    if (value.BasicValueType.IsFloat())
                        value = block.CreateFloatAsIntCast(location, value);
                    if (container.Size > size)
                    {
                        var work = container.Size > 4
                            ? BasicValueType.Int64
                            : BasicValueType.Int32;
                        long mask = (1L << (size * 8)) - 1;
                        var shift = CreateShift(block, location, inner, place.InnerValue);
                        var old = Widen(
                            block,
                            location,
                            LoadBits(block, location, address),
                            work);
                        var kept = block.CreateArithmetic(
                            location,
                            old,
                            block.CreateArithmetic(
                                location,
                                block.CreateArithmetic(
                                    location,
                                    block.CreatePrimitiveValue(location, work, mask),
                                    shift,
                                    BinaryArithmeticKind.Shl),
                                UnaryArithmeticKind.Not),
                            BinaryArithmeticKind.And);
                        value = block.CreateArithmetic(
                            location,
                            kept,
                            block.CreateArithmetic(
                                location,
                                Widen(block, location, value, work),
                                shift,
                                BinaryArithmeticKind.Shl),
                            BinaryArithmeticKind.Or);
                        value = block.CreateConvert(
                            location,
                            value,
                            BitsOf(container.Size));
                    }
                    if (container.BasicValueType.IsFloat())
                        value = block.CreateIntAsFloatCast(location, value);
                }
                block.CreateStore(location, address, value);
                builder[store.BasicBlock].Remove(store);
                return true;
            }

            /// <summary>
            /// The number of an address: the bytes from the start of its view, which is all
            /// there is where buffers have no addresses. Right for distances.
            /// </summary>
            private bool Lower(PointerAsIntCast cast)
            {
                if (forms[cast.Value.Resolve()] is not { } form)
                    return false;
                var block = PositionAt(cast);
                Replace(
                    cast,
                    block.CreateConvert(
                        cast.Location,
                        CreateSum(block, cast.Location, form.Terms, form.Constant, 1),
                        cast.TargetType));
                return true;
            }

            /// <summary>
            /// Two addresses of one view: their indices are compared. If two buffers are the
            /// same one is not known here.
            /// </summary>
            private bool Lower(CompareValue compare)
            {
                if (NullTests.GetTestedAddress(compare) is { } tested &&
                    NullTests.ReachesNull(tested))
                {
                    nullTests.Lower(compare, tested);
                    return true;
                }
                if (compare.Left.Resolve() is not PointerAsIntCast leftAddress ||
                    forms[leftAddress.Value.Resolve()] is not { } left)
                {
                    return false;
                }
                if (compare.Right.IsPrimitive(0))
                {
                    return Decide(
                        compare,
                        AddressComparison.IsTrueForMemory(compare.Kind));
                }
                if (compare.Right.Resolve() is not PointerAsIntCast rightAddress ||
                    forms[rightAddress.Value.Resolve()] is not { } right)
                {
                    return false;
                }
                bool canBothBeNull = NullTests.ReachesNull(leftAddress.Value.Resolve()) &&
                    NullTests.ReachesNull(rightAddress.Value.Resolve());
                if (!left.Root.Matches(right.Root))
                {
                    if (AddressComparison.TryCompare(
                        left.Root.Source,
                        right.Root.Source,
                        compare.Kind) is { } known)
                    {
                        return canBothBeNull
                            ? ReplaceWithNullTests(
                                compare,
                                leftAddress,
                                rightAddress,
                                areEqual: null)
                            : Decide(compare, known);
                    }
                    if (compare.Kind is CompareKind.Equal or CompareKind.NotEqual)
                    {
                        refused.Add(leftAddress);
                        refused.Add(rightAddress);
                    }
                    return false;
                }
                var block = PositionAt(compare);
                var location = compare.Location;
                int size = 1;
                foreach (int unit in new[] { SizeOf(left.Root.ElementType), 4, 2 })
                {
                    if (IsMultiple(left, unit) && IsMultiple(right, unit))
                    {
                        size = unit;
                        break;
                    }
                }
                bool isEquality = compare.Kind is CompareKind.Equal or CompareKind.NotEqual;
                Value result = block.CreateCompare(
                    location,
                    CreateIndex(block, location, left, size),
                    CreateIndex(block, location, right, size),
                    isEquality ? CompareKind.Equal : compare.Kind);
                if (isEquality)
                {
                    return ReplaceWithNullTests(
                        compare,
                        leftAddress,
                        rightAddress,
                        areEqual: result);
                }
                Replace(compare, result);
                return true;
            }

            /// <summary>
            /// Two addresses are equal if both are null, or if none is and they are at the
            /// same place.
            /// </summary>
            /// <param name="compare">The comparison.</param>
            /// <param name="left">The left address.</param>
            /// <param name="right">The right address.</param>
            /// <param name="areEqual">
            /// Says whether they are at the same place. Null if they never are.
            /// </param>
            private bool ReplaceWithNullTests(
                CompareValue compare,
                PointerAsIntCast left,
                PointerAsIntCast right,
                Value? areEqual)
            {
                if (compare.Kind is not (CompareKind.Equal or CompareKind.NotEqual))
                    return false;
                var location = compare.Location;
                var leftIsNull = nullTests.Create(left.Value.Resolve(), compare);
                var rightIsNull = nullTests.Create(right.Value.Resolve(), compare);
                var block = PositionAt(compare);
                Value And(Value first, Value second) =>
                    block.CreateArithmetic(
                        location,
                        first,
                        second,
                        BinaryArithmeticKind.And);
                Value Not(Value value) =>
                    block.CreateArithmetic(location, value, UnaryArithmeticKind.Not);

                Value result = And(leftIsNull, rightIsNull);
                if (areEqual is not null)
                {
                    result = block.CreateArithmetic(
                        location,
                        result,
                        And(And(Not(leftIsNull), Not(rightIsNull)), areEqual.Resolve()),
                        BinaryArithmeticKind.Or);
                }
                Replace(
                    compare,
                    compare.Kind == CompareKind.Equal ? result : Not(result));
                return true;
            }

            private bool Decide(CompareValue compare, bool result)
            {
                Replace(
                    compare,
                    PositionAt(compare).CreatePrimitiveValue(compare.Location, result));
                return true;
            }

            private static bool IsKnownMisaligned(Form form, int size)
            {
                foreach (var (_, factor) in form.Terms)
                {
                    if (factor % size != 0)
                        return false;
                }
                return form.Constant % size != 0;
            }

            private static bool IsMultiple(Form form, int size)
            {
                foreach (var (_, factor) in form.Terms)
                {
                    if (factor % size != 0)
                        return false;
                }
                return form.Constant % size == 0;
            }

            /// <summary>
            /// Replaces an address by that of the element or field it points to.
            /// </summary>
            private bool Lower(Value address)
            {
                if (forms[address] is not { } form)
                    return false;
                var type = ElementTypeOf(address);
                var root = form.Root;
                var location = address.Location;
                if (type != root.ElementType && root.ElementType is not StructureType)
                    return false;

                var block = PositionAfter(address);
                Value replacement;
                if (type == root.ElementType)
                {
                    if (IsKnownMisaligned(form, SizeOf(type)))
                        return false;
                    replacement = CreateElementAddress(
                        block,
                        location,
                        root,
                        CreateIndex(block, location, form, SizeOf(type)));
                }
                else
                {
                    var structureType = (StructureType)root.ElementType;
                    if (!TryGetPlace(block, location, form, out var place) ||
                        place.InnerValue is not null ||
                        !TryFindField(
                            structureType,
                            place.Inner,
                            type.Size,
                            out var access,
                            out long offset) ||
                        offset != place.Inner || structureType.Fields[access.Index] != type)
                    {
                        return false;
                    }
                    replacement = block.CreateLoadFieldAddress(
                        location,
                        CreateElementAddress(block, location, root, place.Index),
                        new FieldSpan(access));
                }
                var space = ((PointerType)address.Type).AddressSpace;
                if (((PointerType)replacement.Type).AddressSpace != space)
                {
                    replacement = block.CreateAddressSpaceCast(
                        location,
                        replacement,
                        space);
                }
                if (replacement == address)
                    return false;
                Replace(address, replacement);
                return true;
            }

            private void Replace(Value value, Value replacement)
            {
                value.Replace(replacement);
                builder[value.BasicBlock].Remove(value);
            }

            #endregion
        }
    }
}
