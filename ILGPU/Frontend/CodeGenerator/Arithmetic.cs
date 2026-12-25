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

using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;

namespace ILGPU.Frontend
{
    partial class CodeGenerator
    {
        /// <summary>
        /// Realizes an arithmetic operation.
        /// </summary>
        /// <param name="kind">The kind of the arithmetic operation.</param>
        /// <param name="instruction">The current IL instruction.</param>
        private void MakeArithmetic(
            BinaryArithmeticKind kind,
            ILInstruction instruction)
        {
            var arithmeticFlags = ArithmeticFlags.None;
            var convertFlags = ConvertFlags.None;
            if (instruction.HasFlags(ILInstructionFlags.Overflow))
                arithmeticFlags |= ArithmeticFlags.Overflow;
            if (instruction.HasFlags(ILInstructionFlags.Unsigned))
            {
                convertFlags |= ConvertFlags.TargetUnsigned;
                arithmeticFlags |= ArithmeticFlags.Unsigned;
            }

            ValueReference result = default;
            if (Block.PopArithmeticArgs(
                Location,
                convertFlags,
                out var left,
                out var right) == Block.ArithmeticOperandKind.Pointer)
            {
                result = PointerArithmetic.TryCreate(
                    Builder,
                    Location,
                    left,
                    right,
                    kind,
                    arithmeticFlags) ??
                    throw Location.GetNotSupportedException(
                        ErrorMessages.NotSupportedArithmeticOperandTypes,
                        left.Type.ToString(),
                        right.Type.ToString());
            }

            if (!result.IsValid)
            {
                switch (kind)
                {
                    case BinaryArithmeticKind.Add:
                    case BinaryArithmeticKind.Sub:
                    case BinaryArithmeticKind.Mul:
                        PrimitiveValue? const0 = null;
                        PrimitiveValue? const1 = null;
                        // Convert the left operand, if required
                        if (left.BasicValueType == BasicValueType.Int1)
                        {
                            const0 = Builder.CreatePrimitiveValue(Location, 0);
                            const1 = Builder.CreatePrimitiveValue(Location, 1);
                            left = Builder.CreatePredicate(
                                Location,
                                left,
                                const1,
                                const0);
                        }

                        // Convert the right operand, if required
                        if (right.BasicValueType == BasicValueType.Int1)
                        {
                            const0 ??= Builder.CreatePrimitiveValue(Location, 0);
                            const1 ??= Builder.CreatePrimitiveValue(Location, 1);
                            right = Builder.CreatePredicate(
                                Location,
                                right,
                                const1,
                                const0);
                        }
                        break;
                    case BinaryArithmeticKind.Shl:
                    case BinaryArithmeticKind.Shr:
                        // Convert right operand to 32bits
                        right = CreateConversion(
                            right,
                            Builder.GetPrimitiveType(BasicValueType.Int32),
                            convertFlags);
                        break;
                }
                result = Builder.CreateArithmetic(
                    Location,
                    left,
                    right,
                    kind,
                    arithmeticFlags);
            }
            Block.Push(result);
        }

        /// <summary>
        /// Realizes an arithmetic operation.
        /// </summary>
        /// <param name="kind">The kind of the arithmetic operation.</param>
        private void MakeArithmetic(UnaryArithmeticKind kind)
        {
            // A native integer
            if (Block.PeekType(Location).IsPointerType)
            {
                Block.Push(Builder.CreateIntAsPointerCast(
                    Location,
                    Builder.CreateArithmetic(
                        Location,
                        PointerArithmetic.ToInt64(Builder, Location, Block.Pop()),
                        kind)));
                return;
            }

            var value = Block.PopCompareOrArithmeticValue(
                Location,
                ConvertFlags.None);
            // IL neg / not work on the int32 a comparison pushes (0 or 1): Roslyn
            // keeps `c ? 1 : 0` as the raw clt / cgt / ceq, so -(c ? 1 : 0) is clt; neg
            // and ~(c ? 1 : 0) is clt; not. The IR holds the comparison as a bool, and
            // a Neg / Not of a bool is the logical not (Velocity gave 1 / 0 for 0 / -1).
            if (value.BasicValueType == BasicValueType.Int1)
            {
                value = CreateConversion(
                    value,
                    Builder.GetPrimitiveType(BasicValueType.Int32),
                    ConvertFlags.None);
            }
            var arithmetic = Builder.CreateArithmetic(
                Location,
                value,
                kind);
            Block.Push(arithmetic);
        }
    }
}
