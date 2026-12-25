// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: Compare.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;
using ILGPU.IR.Values;

namespace ILGPU.IR.Construction
{
    partial class IRBuilder
    {
        /// <summary>
        /// Creates a compare operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <returns>A node that represents the compare operation.</returns>
        public ValueReference CreateCompare(
            Location location,
            Value left,
            Value right,
            CompareKind kind) =>
            CreateCompare(
                location,
                left,
                right,
                kind,
                CompareFlags.None);

        /// <summary>
        /// Creates a compare operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <param name="flags">Operation flags.</param>
        /// <returns>A node that represents the compare operation.</returns>
        public ValueReference CreateCompare(
            Location location,
            Value left,
            Value right,
            CompareKind kind,
            CompareFlags flags)
        {
            var leftValue = left as PrimitiveValue;
            var rightValue = right as PrimitiveValue;
            if (leftValue != null && rightValue != null)
            {
                // An unordered float comparison is true if one operand is NaN
                if ((flags & CompareFlags.UnsignedOrUnordered) != 0
                    && kind > CompareKind.NotEqual
                    && (IsNaN(leftValue) || IsNaN(rightValue)))
                    return CreatePrimitiveValue(location, true);

                return CompareFoldConstants(
                    location,
                    leftValue,
                    rightValue,
                    kind,
                    flags);
            }

            // Check whether we should move constants to the RHS
            if (leftValue != null)
            {
                // Create a new compare value using the kind for swapped operands
                return CreateCompare(
                    location,
                    right,
                    left,
                    CompareValue.SwapOperands(kind),
                    flags);
            }

            // Addresses whose numbers may say something else
            if (left is PointerAsIntCast leftAddress)
            {
                bool? known = right is PointerAsIntCast rightAddress
                    ? AddressComparison.TryCompare(
                        leftAddress.Value,
                        rightAddress.Value,
                        kind)
                    : right.IsPrimitive(0)
                    ? AddressComparison.TryCompareWithNull(leftAddress.Value, kind)
                    : null;
                if (known is { } result)
                    return CreatePrimitiveValue(location, result);
            }

            if (left.Type is PrimitiveType leftType &&
                leftType.BasicValueType == BasicValueType.Int1)
            {
                // Bool comparison -> convert to logical operation. An ordered compare orders false before true
                // (`flag ? 1 : 0` is `cgt.un flag, 0`); each kind is the bool itself, its negation or a constant.
                if (rightValue != null)
                {
                    bool c = rightValue.Int1Value;
                    switch (kind)
                    {
                        case CompareKind.Equal:
                        case CompareKind.NotEqual:
                            return c == (kind == CompareKind.Equal)
                                ? (ValueReference)left
                                : CreateArithmetic(location, left, UnaryArithmeticKind.Not);
                        case CompareKind.LessThan:          // b < c
                            return c
                                ? CreateArithmetic(location, left, UnaryArithmeticKind.Not)
                                : CreatePrimitiveValue(location, false);
                        case CompareKind.LessEqual:         // b <= c
                            return c
                                ? CreatePrimitiveValue(location, true)
                                : CreateArithmetic(location, left, UnaryArithmeticKind.Not);
                        case CompareKind.GreaterThan:       // b > c
                            return c
                                ? CreatePrimitiveValue(location, false)
                                : (ValueReference)left;
                        case CompareKind.GreaterEqual:      // b >= c
                            return c
                                ? (ValueReference)left
                                : CreatePrimitiveValue(location, true);
                    }
                }
                else if (kind != CompareKind.Equal && kind != CompareKind.NotEqual)
                {
                    // The same for two bools: the shader languages do not order them
                    //   b < c: !b & c     b <= c: !b | c     b > c: b & !c     b >= c: b | !c
                    bool less = kind == CompareKind.LessThan ||
                        kind == CompareKind.LessEqual;
                    bool strict = kind == CompareKind.LessThan ||
                        kind == CompareKind.GreaterThan;
                    return CreateArithmetic(
                        location,
                        less
                            ? CreateArithmetic(location, left, UnaryArithmeticKind.Not)
                            : (ValueReference)left,
                        less
                            ? (ValueReference)right
                            : CreateArithmetic(location, right, UnaryArithmeticKind.Not),
                        strict ? BinaryArithmeticKind.And : BinaryArithmeticKind.Or);
                }
            }

            return Append(new CompareValue(
                GetInitializer(location),
                left,
                right,
                kind,
                flags));
        }

        /// <summary>
        /// Returns true if the given constant is a float that is not a number.
        /// </summary>
        private static bool IsNaN(PrimitiveValue value) =>
            value.BasicValueType switch
            {
                BasicValueType.Float16 => Half.IsNaN(value.Float16Value),
                BasicValueType.BFloat16 => BFloat16.IsNaN(value.BFloat16Value),
                BasicValueType.Float8E4M3 => Float8E4M3.IsNaN(value.Float8E4M3Value),
                BasicValueType.Float8E5M2 => Float8E5M2.IsNaN(value.Float8E5M2Value),
                BasicValueType.Float32 => float.IsNaN(value.Float32Value),
                BasicValueType.Float64 => double.IsNaN(value.Float64Value),
                _ => false
            };
    }
}
