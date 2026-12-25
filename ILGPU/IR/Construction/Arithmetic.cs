// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Arithmetic.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Values;
using System;
using System.Runtime.CompilerServices;

namespace ILGPU.IR.Construction
{
    partial class IRBuilder
    {
        /// <summary>
        /// Creates a unary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        public ValueReference CreateArithmetic(
            Location location,
            Value node,
            UnaryArithmeticKind kind) =>
            CreateArithmetic(
                location,
                node,
                kind,
                ArithmeticFlags.None);

        /// <summary>
        /// Creates a unary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <param name="flags">Operation flags.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        public ValueReference CreateArithmetic(
            Location location,
            Value node,
            UnaryArithmeticKind kind,
            ArithmeticFlags flags)
        {
            // Check for constants
            if (node is PrimitiveValue value)
                return UnaryArithmeticFoldConstants(location, value, kind);

            return
                UnaryArithmeticSimplify(
                    location,
                    node,
                    kind,
                    flags)
                ?? Append(new UnaryArithmeticValue(
                    GetInitializer(location),
                    node,
                    kind,
                    flags));
        }

        /// <summary>
        /// Inverts a binary arithmetic value.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="binary">The binary operation to invert.</param>
        /// <returns>The inverted binary operation.</returns>
        private ValueReference InvertBinaryArithmetic(
            Location location,
            BinaryArithmeticValue binary) =>
            CreateArithmetic(
                binary.Location,
                CreateArithmetic(
                    location,
                    binary.Left,
                    UnaryArithmeticKind.Not),
                CreateArithmetic(
                    location,
                    binary.Right,
                    UnaryArithmeticKind.Not),
                BinaryArithmeticValue.InvertLogical(binary.Kind),
                binary.Flags);

        /// <summary>
        /// Inverts a compare value.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="compareValue">The compare operation to invert.</param>
        /// <returns>The inverted compare value.</returns>
        private ValueReference InvertCompareValue(
            Location location,
            CompareValue compareValue)
        {
            // Invert the operation kind and adjust the flags
            var flags = compareValue.Flags;
            var kind = CompareValue.Invert(
                compareValue.Kind,
                compareValue.Left.BasicValueType,
                compareValue.Right.BasicValueType,
                ref flags);

            // Create a new compare value using the updated kind and flags
            return CreateCompare(
                location,
                compareValue.Left,
                compareValue.Right,
                kind,
                flags);
        }

        /// <summary>
        /// Creates a binary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        public ValueReference CreateArithmetic(
            Location location,
            Value left,
            Value right,
            BinaryArithmeticKind kind) =>
            CreateArithmetic(
                location,
                left,
                right,
                kind,
                ArithmeticFlags.None);

        /// <summary>
        /// Creates a binary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <param name="flags">Operation flags.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        /// <summary>
        /// True if regrouping two operations of this kind on values of this type gives the
        /// same result: integer and pointer arithmetic (wrapping) and float min / max; not
        /// float add, sub, mul or div, which round at each step.
        /// </summary>
        private static bool ReassociatesExactly(Value value, BinaryArithmeticKind kind) =>
            !ILGPU.Util.TypeExtensions.IsFloat(value.BasicValueType) ||
            kind == BinaryArithmeticKind.Min ||
            kind == BinaryArithmeticKind.Max;

        public ValueReference CreateArithmetic(
            Location location,
            Value left,
            Value right,
            BinaryArithmeticKind kind,
            ArithmeticFlags flags)
        {
            // The amount of a shift is an Int32: backends convert it to what they need
            if (kind is BinaryArithmeticKind.Shl or BinaryArithmeticKind.Shr &&
                right.BasicValueType == BasicValueType.Int64)
            {
                right = CreateConvertToInt32(location, right);
            }

            VerifyBinaryArithmeticOperands(location, left, right, kind);

            Value? simplified;
            if (right is PrimitiveValue rightValue)
            {
                // Check for constants
                if (left is PrimitiveValue leftPrimitive)
                {
                    return BinaryArithmeticFoldConstants(
                        location,
                        leftPrimitive,
                        rightValue,
                        kind,
                        flags);
                }

                // Check for simplifications of the RHS
                if ((simplified = BinaryArithmeticSimplify_RHS(
                    location,
                    left,
                    rightValue,
                    kind,
                    flags)) != null)
                {
                    return simplified;
                }

                // (x op c1) op c2 -> x op (c1 op c2) only where op associates exactly: integers (wrapping),
                // and float Min / Max. Float add, sub and mul round at each step, so regrouping changes the
                // result, and a constant product can overflow where the original did not: y * 2.0f * 2^127
                // became y * inf (IntrinsicMath.Accurate.Expm1 on CUDA, 2026-12-13).
                if (ReassociatesExactly(left, kind) &&
                    left is BinaryArithmeticValue leftBinary &&
                    leftBinary.Kind == kind &&
                    leftBinary.Right.Resolve() is PrimitiveValue nestedRightValue &&
                    (simplified = BinaryArithmeticSimplify_RHS(
                    location,
                    leftBinary,
                    nestedRightValue,
                    rightValue,
                    kind,
                    flags)) != null)
                {
                    return simplified;
                }
            }

            if (left is PrimitiveValue leftValue)
            {
                // Move constants to the right
                if (kind.IsCommutative())
                {
                    return CreateArithmetic(
                        location,
                        right,
                        left,
                        kind,
                        flags);
                }

                // Check for simplifications of the LHS
                if ((simplified = BinaryArithmeticSimplify_LHS(
                    location,
                    leftValue,
                    right,
                    kind,
                    flags)) != null)
                {
                    return simplified;
                }

                if (ReassociatesExactly(right, kind) &&
                    right is BinaryArithmeticValue rightBinary &&
                    rightBinary.Kind == kind &&
                    rightBinary.Left.Resolve() is PrimitiveValue nestedLeftValue &&
                    (simplified = BinaryArithmeticSimplify_LHS(
                    location,
                    rightBinary,
                    nestedLeftValue,
                    leftValue,
                    kind,
                    flags)) != null)
                {
                    return simplified;
                }
            }

            return Append(new BinaryArithmeticValue(
                GetInitializer(location),
                left,
                right,
                kind,
                flags));
        }

        /// <summary>
        /// Determines a div/mul shift amount to convert div and mul operations into
        /// logical shift operations to improve performance.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="primitiveValue">The primitive value.</param>
        /// <returns>The converted shift amount.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private ValueReference GetDivMulShiftAmount(
            Location location,
            PrimitiveValue primitiveValue) =>
            CreatePrimitiveValue(
                location,
                (int)Math.Log(
                    Math.Abs((double)primitiveValue.RawValue),
                    2.0));

        /// <summary>
        /// Creates a ternary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="first">The first operand.</param>
        /// <param name="second">The second operand.</param>
        /// <param name="third">The second operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        public ValueReference CreateArithmetic(
            Location location,
            Value first,
            Value second,
            Value third,
            TernaryArithmeticKind kind) =>
            CreateArithmetic(
                location,
                first,
                second,
                third,
                kind,
                ArithmeticFlags.None);

        /// <summary>
        /// Creates a ternary arithmetic operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="first">The first operand.</param>
        /// <param name="second">The second operand.</param>
        /// <param name="third">The second operand.</param>
        /// <param name="kind">The operation kind.</param>
        /// <param name="flags">Operation flags.</param>
        /// <returns>A node that represents the arithmetic operation.</returns>
        public ValueReference CreateArithmetic(
            Location location,
            Value first,
            Value second,
            Value third,
            TernaryArithmeticKind kind,
            ArithmeticFlags flags)
        {
            // ⚠️ A float MultiplyAdd rounds ONCE (Math(F).FusedMultiplyAdd): folding its constant product first and
            // adding after would round twice. Only integers and MultiplyAddEstimate (which may be unfused) split.
            bool fusedFloat = kind == TernaryArithmeticKind.MultiplyAdd && ILGPU.Util.TypeExtensions.IsFloat(first.BasicValueType);
            if (fusedFloat)
            {
                if (first is PrimitiveValue f && second is PrimitiveValue s && third is PrimitiveValue t)
                {
                    if (f.BasicValueType == BasicValueType.Float32)
                        return CreatePrimitiveValue(
                            location,
                            MathF.FusedMultiplyAdd(f.Float32Value, s.Float32Value, t.Float32Value));
                    if (f.BasicValueType == BasicValueType.Float64)
                        return CreatePrimitiveValue(
                            location,
                            Math.FusedMultiplyAdd(f.Float64Value, s.Float64Value, t.Float64Value));
                }
            }
            // Check for constants
            else if (first is PrimitiveValue firstValue &&
                second is PrimitiveValue secondValue)
            {
                var value = BinaryArithmeticFoldConstants(
                    location,
                    firstValue,
                    secondValue,
                    TernaryArithmeticValue.GetLeftBinaryKind(kind),
                    flags);

                // Try to fold right hand side as well
                var rightOperation = TernaryArithmeticValue.GetRightBinaryKind(kind);
                return CreateArithmetic(
                    location,
                    value,
                    third,
                    rightOperation);
            }

            return Append(new TernaryArithmeticValue(
                GetInitializer(location),
                first,
                second,
                third,
                kind,
                flags));
        }
    }
}
