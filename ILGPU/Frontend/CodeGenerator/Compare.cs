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

using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using System;

namespace ILGPU.Frontend
{
    partial class CodeGenerator
    {
        /// <summary>
        /// Realizes a compare instruction of the given type.
        /// </summary>
        /// <param name="compareKind">The comparison kind.</param>
        /// <param name="instructionFlags">The instruction flags.</param>
        private void MakeCompare(
            CompareKind compareKind,
            ILInstructionFlags instructionFlags)
        {
            var value = CreateCompare(compareKind, instructionFlags);
            Block.Push(value);
        }

        /// <summary>
        /// Creates a compare instruction of the given type.
        /// </summary>
        /// <param name="compareKind">The comparison kind.</param>
        /// <param name="instructionFlags">The instruction flags.</param>
        private Value CreateCompare(
            CompareKind compareKind,
            ILInstructionFlags instructionFlags)
        {
            var compareFlags = CompareFlags.None;
            if (instructionFlags.HasFlags(ILInstructionFlags.Unsigned))
                compareFlags |= CompareFlags.UnsignedOrUnordered;
            return CreateCompare(compareKind, compareFlags);
        }

        /// <summary>
        /// Creates a compare instruction of the given type.
        /// </summary>
        /// <param name="compareKind">The comparison kind.</param>
        /// <param name="flags">The comparison flags.</param>
        private Value CreateCompare(CompareKind compareKind, CompareFlags flags)
        {
            bool isArray = Block.PeekType(Location) is ArrayType;
            var right = PopConditionValue();
            if (isArray && Block.PeekType(Location) is ArrayType)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedCompareOrArithmeticValue,
                    nameof(Array));
            }
            var left = PopConditionValue();
            return CreateCompare(
                left,
                right,
                compareKind,
                flags);
        }

        /// <summary>
        /// Returns true if the given value can be compared with a bool as a bool.
        /// </summary>
        /// <param name="value">The value to test.</param>
        private static bool IsBoolOperand(Value value) =>
            value.BasicValueType == BasicValueType.Int1 ||
            value.Resolve() is PrimitiveValue constant &&
            (constant.HasIntValue(0) || constant.HasIntValue(1));

        /// <summary>
        /// Creates a compare instruction of the given type.
        /// </summary>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="compareKind">The comparison kind.</param>
        /// <param name="flags">The comparison flags.</param>
        private Value CreateCompare(
            Value left,
            Value right,
            CompareKind compareKind,
            CompareFlags flags)
        {
            var convertFlags = ConvertFlags.None;
            if ((flags & CompareFlags.UnsignedOrUnordered) ==
                CompareFlags.UnsignedOrUnordered)
            {
                convertFlags = ConvertFlags.SourceUnsigned;
            }

            // Addresses and native integers are compared as numbers
            if (left.Type.IsPointerType || right.Type.IsPointerType)
            {
                left = PointerArithmetic.ToInt64(Builder, Location, left);
                right = PointerArithmetic.ToInt64(Builder, Location, right);
            }

            // In IL a bool is the integer 0 or 1. It stays a bool here if the other
            // operand is a bool or the constant 0 or 1. Any other integer must not become
            // one: `(flag ? 1 : 0) < 2`, for which optimized IL compares the flag itself
            // with 2, was `flag < true`.
            if (left.BasicValueType == BasicValueType.Int1 && !IsBoolOperand(right))
                left = CreateConversion(left, right.Type, ConvertFlags.SourceUnsigned);
            else if (right.BasicValueType == BasicValueType.Int1 && !IsBoolOperand(left))
                right = CreateConversion(right, left.Type, ConvertFlags.SourceUnsigned);

            right = CreateConversion(right, left.Type, convertFlags);
            left = CreateConversion(left, right.Type, convertFlags);
            Location.Assert(left.BasicValueType == right.BasicValueType);
            return Builder.CreateCompare(
                Location,
                left,
                right,
                compareKind,
                flags);
        }
    }
}
