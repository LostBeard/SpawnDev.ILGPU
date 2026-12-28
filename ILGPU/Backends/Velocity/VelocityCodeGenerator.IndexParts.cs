// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.IndexParts.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR;
using ILGPU.IR.Values;
using System;
using System.Collections.Generic;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    // Elements at "an index + a constant". An unrolled loop reads x[k], x[k + 1], x[k + 2] and x[k + 3]. With a 32-bit k the
    // processor would compute k + 1 with 32 bits, widen it and add it to the address, for every element again. Computed as
    // "address of x[k] + the constant's bytes", the JIT has the first part once and the constant in the instruction that
    // reads the memory. The index of an element that is read lies in its view, so the sum does not wrap around.
    partial class VelocityCodeGenerator<TILEmitter>
    {
        /// <summary>
        /// The largest constant that is taken out of an index.
        /// </summary>
        private const long MaxIndexConstant = 1L << 20;

        /// <summary>
        /// The addresses whose index is a value plus a constant.
        /// </summary>
        private readonly Dictionary<Value, (Value Base, long Constant)> indexParts = new();

        /// <summary>
        /// The addresses that read a value which is not an operand of theirs.
        /// </summary>
        private readonly Dictionary<Value, List<Value>> indexBaseUsers = new();

        /// <summary>
        /// Finds the parts of all indices that are computed as scalars. Has to run before the first block: a local may be
        /// shared once its value is not read any more.
        /// </summary>
        private void CollectIndexParts()
        {
            foreach (var block in Method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is not LoadElementAddress address ||
                        !EmitsScalar(address) && !IsLine(address))
                    {
                        continue;
                    }
                    var parts = SplitIndex(address);
                    if (parts.Constant == 0)
                        continue;
                    indexParts.Add(address, parts);
                    if (!indexBaseUsers.TryGetValue(parts.Base, out var users))
                        indexBaseUsers.Add(parts.Base, users = new List<Value>());
                    users.Add(address);
                }
            }
        }

        private (Value Base, long Constant) SplitIndex(LoadElementAddress address)
        {
            Value index = address.Offset;
            (Value Base, long Constant) parts = (index, 0L);
            long constant = 0L;
            while (true)
            {
                Value next;
                if (index is ConvertValue convert)
                {
                    next = convert.Value;
                    if (convert.BasicValueType != BasicValueType.Int64 ||
                        next.BasicValueType != BasicValueType.Int32 || convert.IsSourceUnsigned)
                    {
                        return parts;
                    }
                }
                else if (index is BinaryArithmeticValue binary &&
                    binary.Kind is BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub &&
                    IsInteger(binary))
                {
                    Value left = binary.Left, right = binary.Right;
                    if (right is PrimitiveValue)
                    {
                        next = left;
                        constant += binary.Kind == BinaryArithmeticKind.Add
                            ? GetConstant(right)
                            : -GetConstant(right);
                    }
                    else if (left is PrimitiveValue && binary.Kind == BinaryArithmeticKind.Add)
                    {
                        next = right;
                        constant += GetConstant(left);
                    }
                    else
                    {
                        return parts;
                    }
                }
                else
                {
                    return parts;
                }

                if (Math.Abs(constant) > MaxIndexConstant || next is PrimitiveValue || !IsInteger(next) ||
                    !shapes.IsUniform(next) && !IsLine(next) || !IsReadInItsLoop(next, address))
                {
                    return parts;
                }
                if (index is BinaryArithmeticValue)
                    parts = (next, constant);
                index = next;
            }
        }

        private static long GetConstant(Value value)
        {
            var primitive = (PrimitiveValue)value;
            long constant = primitive.BasicValueType == BasicValueType.Int32
                ? primitive.Int32Value
                : primitive.Int64Value;
            // (no overflow in the sum)
            return Math.Clamp(constant, -MaxIndexConstant - 1, MaxIndexConstant + 1);
        }

        /// <summary>
        /// Emits the address of an element: a scalar, of all lanes or of the first one.
        /// </summary>
        private void EmitElementAddress(LoadElementAddress address, long elementSize)
        {
            if (!indexParts.TryGetValue(address, out var parts))
                parts = (address.Offset, 0L);
            LoadScalar(address.Source);
            if (IsLine(parts.Base))
                LoadFirst(parts.Base);
            else
                LoadScalar(parts.Base);
            if (parts.Base.BasicValueType == BasicValueType.Int32)
                Emitter.Emit(OpCodes.Conv_I8);
            Emitter.EmitConstant(elementSize);
            Emitter.Emit(OpCodes.Mul);
            Emitter.Emit(OpCodes.Add);
            if (parts.Constant != 0)
            {
                Emitter.EmitConstant(parts.Constant * elementSize);
                Emitter.Emit(OpCodes.Add);
            }
        }
    }
}
