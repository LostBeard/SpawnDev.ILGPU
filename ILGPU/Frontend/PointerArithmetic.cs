// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: PointerArithmetic.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Numerics;

namespace ILGPU.Frontend
{
    /// <summary>
    /// Arithmetic with pointers and native integers. C# compiles all of it to byte offsets
    /// without a type: <c>p + i</c> adds <c>(nint)i * sizeof(T)</c>, and
    /// <c>(byte*)p + 1</c> adds 1 to the same pointer without a conversion.
    /// </summary>
    /// <remarks>
    /// A native integer has the type of a pointer to void in the IR
    /// (<see cref="IntAsPointerCast"/>); its value is computed as an Int64.
    /// </remarks>
    static class PointerArithmetic
    {
        /// <summary>
        /// Returns the number behind an integer or a native integer.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns>The number, or null if the value is an address.</returns>
        public static Value? AsNumber(Value value) =>
            !value.Type.IsPointerType
            ? value.BasicValueType.IsInt() ? value : null
            : value is IntAsPointerCast cast ? cast.Value.Resolve() : null;

        /// <summary>
        /// Realizes an operation of which at least one operand is a pointer or a native
        /// integer.
        /// </summary>
        /// <param name="builder">The current builder.</param>
        /// <param name="location">The current location.</param>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="kind">The operation.</param>
        /// <param name="flags">The arithmetic flags.</param>
        /// <returns>
        /// The resulting pointer or native integer, or null if the operation has no meaning
        /// for these operands.
        /// </returns>
        public static Value? TryCreate(
            IRBuilder builder,
            Location location,
            Value left,
            Value right,
            BinaryArithmeticKind kind,
            ArithmeticFlags flags)
        {
            var leftNumber = AsNumber(left);
            var rightNumber = AsNumber(right);

            // An address without a type beside one with a type is a native integer that is
            // not known here (a variable of a loop, for example)
            if (leftNumber is null && rightNumber is null &&
                kind == BinaryArithmeticKind.Add)
            {
                if (IsUntyped(right))
                    rightNumber = ToInt64(builder, location, right);
                else if (IsUntyped(left))
                    leftNumber = ToInt64(builder, location, left);
            }

            if (leftNumber is null && rightNumber is not null)
            {
                if (kind == BinaryArithmeticKind.Add)
                    return Move(builder, location, left, rightNumber, false);
                if (kind == BinaryArithmeticKind.Sub)
                    return Move(builder, location, left, rightNumber, true);
            }
            else if (rightNumber is null && leftNumber is not null &&
                kind == BinaryArithmeticKind.Add)
            {
                return Move(builder, location, right, leftNumber, false);
            }

            // Distances between two pointers, and numbers computed from addresses
            if ((leftNumber is null || rightNumber is null) &&
                kind is not (BinaryArithmeticKind.Sub or BinaryArithmeticKind.And or
                    BinaryArithmeticKind.Rem or BinaryArithmeticKind.Div))
            {
                return null;
            }

            leftNumber = ToInt64(builder, location, leftNumber ?? left);
            rightNumber = kind is BinaryArithmeticKind.Shl or BinaryArithmeticKind.Shr
                ? builder.CreateConvert(
                    location,
                    rightNumber ?? right,
                    BasicValueType.Int32).Resolve()
                : ToInt64(builder, location, rightNumber ?? right);
            return builder.CreateIntAsPointerCast(
                location,
                builder.CreateArithmetic(
                    location,
                    leftNumber,
                    rightNumber,
                    kind,
                    flags)).Resolve();
        }

        /// <summary>
        /// Moves a pointer by a number of bytes.
        /// </summary>
        /// <param name="builder">The current builder.</param>
        /// <param name="location">The current location.</param>
        /// <param name="pointer">The pointer.</param>
        /// <param name="offset">The number of bytes.</param>
        /// <param name="backwards">True, to move the pointer backwards.</param>
        /// <returns>The moved pointer, of the same type.</returns>
        public static Value Move(
            IRBuilder builder,
            Location location,
            Value pointer,
            Value offset,
            bool backwards)
        {
            offset = ToInt64(builder, location, offset);
            var elementType = pointer.Type.As<PointerType>(location).ElementType;

            // The type an address had before it was converted to a native integer
            var source = elementType.IsVoidType && pointer is PointerCast cast
                ? cast.Value.Resolve()
                : pointer;
            var sourceType = source.Type.As<PointerType>(location).ElementType;

            // By elements, if the offset is known to be a multiple of their size
            int size = sourceType.IsVoidType ? 0 : sourceType.Size;
            if (size > 0 &&
                TryDivide(builder, location, offset, size) is { } elements)
            {
                return builder.CreatePointerCast(
                    location,
                    MoveByElements(builder, location, source, elements, backwards),
                    elementType).Resolve();
            }

            // By bytes
            var bytes = builder.CreatePointerCast(
                location,
                pointer,
                builder.GetPrimitiveType(BasicValueType.Int8)).Resolve();
            return builder.CreatePointerCast(
                location,
                MoveByElements(builder, location, bytes, offset, backwards),
                elementType).Resolve();
        }

        /// <summary>
        /// Moves a pointer by a number of elements.
        /// </summary>
        /// <param name="builder">The current builder.</param>
        /// <param name="location">The current location.</param>
        /// <param name="pointer">The pointer.</param>
        /// <param name="elements">The number of elements.</param>
        /// <param name="backwards">True, to move the pointer backwards.</param>
        /// <returns>The moved pointer.</returns>
        public static Value MoveByElements(
            IRBuilder builder,
            Location location,
            Value pointer,
            Value elements,
            bool backwards)
        {
            elements = ToInt64(builder, location, elements);
            if (backwards)
            {
                elements = builder.CreateArithmetic(
                    location,
                    elements,
                    UnaryArithmeticKind.Neg).Resolve();
            }
            if (elements.IsPrimitive(0))
                return pointer;

            // An index of 32 bits is signed, too
            if (elements is ConvertValue { IsSourceUnsigned: false } convert &&
                convert.Value.BasicValueType == BasicValueType.Int32)
            {
                elements = convert.Value.Resolve();
            }
            else if (elements is PrimitiveValue constant &&
                constant.RawValue == (int)constant.RawValue)
            {
                elements = builder.CreatePrimitiveValue(
                    location,
                    (int)constant.RawValue);
            }
            return builder.CreateLoadElementAddress(
                location,
                pointer,
                elements).Resolve();
        }

        /// <summary>
        /// Returns true if the given value is an address without an element type.
        /// </summary>
        private static bool IsUntyped(Value value) =>
            value.Type is PointerType { ElementType: { IsVoidType: true } };

        /// <summary>
        /// Converts a number or an address to an Int64. Numbers are signed, as a
        /// <c>nint</c> is: an unsigned one has been extended where it was converted.
        /// </summary>
        public static Value ToInt64(IRBuilder builder, Location location, Value value) =>
            value.Type.IsPointerType
            ? AsNumber(value) is { } number
                ? ToInt64(builder, location, number)
                : builder.CreatePointerAsIntCast(
                    location,
                    value,
                    BasicValueType.Int64).Resolve()
            : builder.CreateConvertToInt64(location, value).Resolve();

        /// <summary>
        /// Divides an offset by the size of an element, if it is known to be a multiple.
        /// </summary>
        /// <returns>The number of elements, or null.</returns>
        private static Value? TryDivide(
            IRBuilder builder,
            Location location,
            Value offset,
            int size)
        {
            if (size == 1)
                return offset;
            switch (offset)
            {
                case PrimitiveValue constant when constant.BasicValueType.IsInt():
                    return constant.RawValue % size == 0
                        ? builder.CreatePrimitiveValue(
                            location,
                            constant.RawValue / size)
                        : null;

                case ConvertValue convert when
                    // An Int32 keeps being a multiple of a power of 2 when it overflows
                    BitOperations.IsPow2(size) &&
                    !convert.IsSourceUnsigned &&
                    convert.Value.BasicValueType == BasicValueType.Int32 &&
                    IsMultiple(convert.Value.Resolve(), size):
                    return ToInt64(
                        builder,
                        location,
                        builder.CreateArithmetic(
                            location,
                            convert.Value,
                            builder.CreatePrimitiveValue(
                                location,
                                BitOperations.Log2((uint)size)),
                            BinaryArithmeticKind.Shr));

                case BinaryArithmeticValue { Kind: BinaryArithmeticKind.Mul } product:
                    var left = product.Left.Resolve();
                    var right = product.Right.Resolve();
                    if (TryDivide(builder, location, right, size) is { } scale)
                        return Multiply(builder, location, left, scale);
                    return TryDivide(builder, location, left, size) is { } leftScale
                        ? Multiply(builder, location, right, leftScale)
                        : null;

                case BinaryArithmeticValue { Kind: BinaryArithmeticKind.Shl } shift when
                    shift.Right.Resolve() is PrimitiveValue { Int32Value: var bits } &&
                    bits >= 0 && bits < 31 && (1L << bits) % size == 0:
                    return Multiply(
                        builder,
                        location,
                        shift.Left.Resolve(),
                        builder.CreatePrimitiveValue(location, (1L << bits) / size));

                case BinaryArithmeticValue
                {
                    Kind: BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub
                } sum:
                    return
                        TryDivide(builder, location, sum.Left.Resolve(), size) is
                            { } first &&
                        TryDivide(builder, location, sum.Right.Resolve(), size) is
                            { } second
                        ? builder.CreateArithmetic(location, first, second, sum.Kind)
                        : null;

                default:
                    return null;
            }
        }

        private static Value Multiply(
            IRBuilder builder,
            Location location,
            Value value,
            Value scale) =>
            scale.IsPrimitive(1)
            ? value
            : builder.CreateArithmetic(
                location,
                value,
                scale,
                BinaryArithmeticKind.Mul).Resolve();

        /// <summary>
        /// Returns true if an Int32 is known to be a multiple of the given power of 2.
        /// </summary>
        private static bool IsMultiple(Value value, int size) => value switch
        {
            PrimitiveValue constant => constant.RawValue % size == 0,
            BinaryArithmeticValue { Kind: BinaryArithmeticKind.Mul } product =>
                IsMultiple(product.Left.Resolve(), size) ||
                IsMultiple(product.Right.Resolve(), size),
            BinaryArithmeticValue { Kind: BinaryArithmeticKind.Shl } shift =>
                shift.Right.Resolve() is PrimitiveValue { Int32Value: var bits } &&
                bits >= 0 && bits < 31 && (1L << bits) % size == 0,
            BinaryArithmeticValue
            {
                Kind: BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub
            } sum => IsMultiple(sum.Left.Resolve(), size) &&
                IsMultiple(sum.Right.Resolve(), size),
            _ => false,
        };
    }
}
