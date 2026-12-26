// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Spans.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Reflection;

namespace ILGPU.Frontend
{
    // Spans of constant elements, stackalloc and copies of constant bytes.
    //
    // .NET reads constant elements from the memory of the assembly:
    // ReadOnlySpan<int> table = [2, 3, 5] is a pointer to it. A kernel gets the elements as
    // an array of the thread, which is filled once, at the beginning of the function.
    partial class CodeGenerator
    {
        /// <summary>
        /// The arrays with constant elements of this method.
        /// </summary>
        private readonly Dictionary<(FieldInfo, Type), Value> constantTables =
            new Dictionary<(FieldInfo, Type), Value>();

        /// <summary>
        /// Returns the instruction that follows the current one by the given distance, or
        /// null at the end of the block.
        /// </summary>
        /// <param name="distance">The number of instructions.</param>
        private ILInstruction? PeekInstruction(int distance)
        {
            int index = instructionIndex + distance;
            return index < Block.InstructionOffset + Block.InstructionCount
                ? DisassembledMethod[index]
                : null;
        }

        /// <summary>
        /// Returns the type of the elements if the instruction creates a span from a
        /// pointer.
        /// </summary>
        /// <param name="instruction">The instruction.</param>
        private static Type? GetSpanElementType(ILInstruction? instruction) =>
            instruction is
            {
                InstructionType: ILInstructionType.Newobj or ILInstructionType.Call,
                Argument: ConstructorInfo { DeclaringType: { IsGenericType: true } type }
            } &&
            (type.GetGenericTypeDefinition() == typeof(Span<>) ||
            type.GetGenericTypeDefinition() == typeof(ReadOnlySpan<>))
            ? type.GetGenericArguments()[0]
            : null;

        /// <summary>
        /// Finds out what the pointer that the current instruction pushes will point to:
        /// follows the instructions to the one that takes it from the evaluation stack.
        /// </summary>
        /// <returns>The type of the elements, or null if it is not known.</returns>
        private Type? FindPointerElementType()
        {
            // Values on the evaluation stack above the pointer
            int above = 0;
            for (int i = 1; PeekInstruction(i) is { } instruction; ++i)
            {
                if (instruction.InstructionType == ILInstructionType.Dup)
                {
                    ++above;
                    continue;
                }
                if (instruction.PopCount > above)
                {
                    return instruction.InstructionType == ILInstructionType.Stloc
                        ? pointerVariables.GetValueOrDefault(
                            instruction.GetArgumentAs<int>())
                        : GetSpanElementType(instruction);
                }
                above += instruction.PushCount - instruction.PopCount;
            }
            return null;
        }

        /// <summary>
        /// Returns the address of the first of the constant elements behind a field.
        /// </summary>
        /// <param name="field">The field.</param>
        /// <param name="managedElementType">The type of the elements.</param>
        /// <param name="length">The number of elements.</param>
        private Value LoadConstantTable(
            FieldInfo field,
            Type managedElementType,
            out int length)
        {
            managedElementType = GetNumberType(managedElementType);
            var data = ConstantData.Read(field);
            length = data.Length /
                ConstantData.GetElementSize(Location, managedElementType);
            if (constantTables.TryGetValue((field, managedElementType), out var table))
                return table;

            // In front of all other code: once, and not in a loop
            var builder = EntryBlock.Builder;
            var arrayBuilder = builder.CreateNewArray(
                Location,
                builder.CreateArrayType(
                    builder.CreateType(managedElementType, MemoryAddressSpace.Generic),
                    1));
            arrayBuilder.Add(builder.CreatePrimitiveValue(Location, length));
            var array = arrayBuilder.Seal();
            for (int i = 0; i < length; ++i)
            {
                var elementBuilder = builder.CreateLoadArrayElementAddress(
                    Location,
                    array);
                elementBuilder.Add(builder.CreatePrimitiveValue(Location, i));
                builder.CreateStore(
                    Location,
                    elementBuilder.Seal(),
                    ConstantData.CreateElement(
                        builder,
                        Location,
                        data,
                        i,
                        managedElementType));
            }
            var addressBuilder = builder.CreateLoadArrayElementAddress(Location, array);
            addressBuilder.Add(builder.CreatePrimitiveValue(Location, 0));
            table = addressBuilder.Seal();
            constantTables.Add((field, managedElementType), table);
            return table;
        }

        /// <summary>
        /// Loads the address of constant bytes: for a copy, which stores the elements
        /// itself, or for a span.
        /// </summary>
        /// <param name="field">The field.</param>
        private void MakeLoadConstantDataAddress(FieldInfo field)
        {
            // Both take the length between the address and the instruction
            var user = PeekInstruction(2);
            if (user?.InstructionType == ILInstructionType.Cpblk)
            {
                MakeLoadToken(field);
                return;
            }
            Block.Push(LoadConstantTable(
                field,
                GetSpanElementType(user) ?? typeof(byte),
                out _));
        }

        /// <summary>
        /// Creates a span of the constant elements behind a field.
        /// </summary>
        /// <param name="field">The field.</param>
        /// <param name="spanType">The type of the span.</param>
        internal Value CreateConstantSpan(FieldInfo field, Type spanType)
        {
            var table = LoadConstantTable(
                field,
                spanType.GetGenericArguments()[0],
                out int length);
            return CreateSpan(
                spanType,
                table,
                Builder.CreatePrimitiveValue(Location, length));
        }

        /// <summary>
        /// Creates a span from the address of its first element.
        /// </summary>
        /// <param name="spanType">The type of the span.</param>
        /// <param name="address">The address of the first element.</param>
        /// <param name="length">The number of elements.</param>
        internal Value CreateSpan(Type spanType, Value address, Value length)
        {
            var type = Builder.CreateType(spanType).As<StructureType>(Location);
            int addressField = type.RemapFieldIndex(0);
            var addressType = type.Fields[addressField].As<PointerType>(Location);
            address = Builder.CreatePointerCast(
                Location,
                address,
                addressType.ElementType);
            address = Builder.CreateAddressSpaceCast(
                Location,
                address,
                addressType.AddressSpace);
            Value span = Builder.CreateNull(Location, type);
            span = Builder.CreateSetField(
                Location,
                span,
                new FieldSpan(addressField, 1),
                address);
            return Builder.CreateSetField(
                Location,
                span,
                new FieldSpan(type.RemapFieldIndex(1), 1),
                Builder.CreateConvertToInt32(Location, length));
        }

        /// <summary>
        /// Realizes a copy of constant bytes: <c>stackalloc int[] { 1, 2, 3 }</c>.
        /// </summary>
        private void MakeCopyBlock()
        {
            Value size = Block.Pop();
            var source = Block.Pop();
            var target = Block.Pop();
            if (size.Resolve() is not PrimitiveValue length ||
                source.Resolve() is not HandleValue { Handle: FieldInfo field })
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedInstruction,
                    ILInstructionType.Cpblk,
                    Method.Name);
            }
            StoreConstantData(
                target,
                ConstantData.Read(field).AsSpan(0, (int)length.RawValue));
        }

        /// <summary>
        /// Realizes a store of one constant byte to a constant number of places:
        /// <c>stackalloc byte[] { 7, 7, 7, 7 }</c>.
        /// </summary>
        private void MakeInitBlock()
        {
            Value size = Block.Pop();
            Value value = Block.Pop();
            var target = Block.Pop();
            if (size.Resolve() is not PrimitiveValue length ||
                value.Resolve() is not PrimitiveValue element)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedInstruction,
                    ILInstructionType.Initblk,
                    Method.Name);
            }
            var data = new byte[(int)length.RawValue];
            Array.Fill(data, (byte)element.RawValue);
            StoreConstantData(target, data);
        }

        /// <summary>
        /// Stores constant bytes as elements of the type that the pointer points to.
        /// </summary>
        /// <param name="target">The address of the first element.</param>
        /// <param name="data">The bytes.</param>
        private void StoreConstantData(Value target, ReadOnlySpan<byte> data)
        {
            var elementType = target.Type
                .As<PointerType>(Location)
                .ElementType
                .LoadManagedType();
            int elements = data.Length /
                ConstantData.GetElementSize(Location, elementType);
            for (int i = 0; i < elements; ++i)
            {
                Builder.CreateStore(
                    Location,
                    PointerArithmetic.MoveByElements(
                        Builder,
                        Location,
                        target,
                        Builder.CreatePrimitiveValue(Location, i),
                        false),
                    ConstantData.CreateElement(Builder, Location, data, i, elementType));
            }
        }
    }
}
