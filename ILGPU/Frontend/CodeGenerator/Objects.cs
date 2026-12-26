// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Objects.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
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
    partial class CodeGenerator
    {
        /// <summary>
        /// The boxed values of this method: the address of the value and its .NET type.
        /// </summary>
        /// <remarks>
        /// Kernels have no objects. C# boxes a value to test its type or for null
        /// (<c>x is int i</c> in generic code), which is decided here, and to pass it to
        /// <see cref="Enum.HasFlag(Enum)"/>.
        /// </remarks>
        private readonly Dictionary<Value, Type> boxes = new Dictionary<Value, Type>();

        /// <summary>
        /// Realizes a boxing operation that boxes a value.
        /// </summary>
        /// <param name="type">The type of the value.</param>
        private void MakeBox(Type type)
        {
            if (!type.IsValueType || Nullable.GetUnderlyingType(type) != null)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedBoxing,
                    type);
            }
            var typeNode = Builder.CreateType(type);
            var value = Block.Pop(typeNode, ConvertFlags.None);
            var alloca = CreateTempAlloca(typeNode);
            CreateStore(alloca, value);
            boxes[alloca.Resolve()] = type;
            Block.Push(alloca);
        }

        /// <summary>
        /// Returns the .NET type of a boxed value, or null if the value is not a box.
        /// </summary>
        /// <param name="value">The value.</param>
        private Type? GetBoxedType(Value value) =>
            boxes.TryGetValue(value.Resolve(), out var type) ? type : null;

        /// <summary>
        /// Pops an operand of a condition. Boxes and arrays are objects, which are not null:
        /// conditions see the number 1.
        /// </summary>
        private Value PopConditionValue()
        {
            if (Block.PeekType(Location) is ArrayType)
            {
                bool isNull = Block.Pop().Resolve() is NullValue;
                return Builder.CreatePrimitiveValue(Location, isNull ? 0L : 1L);
            }
            var value = Block.PopCompareValue(Location, ConvertFlags.None);
            return GetBoxedType(value) is null
                ? value
                : Builder.CreatePrimitiveValue(Location, 1L);
        }

        /// <summary>
        /// Realizes an unboxing operation: the address of the value in the box.
        /// </summary>
        /// <param name="type">The target type.</param>
        private void MakeUnbox(Type type)
        {
            if (type == null || !type.IsValueType)
                throw Location.GetInvalidOperationException();
            var box = Block.Pop();
            if (GetBoxedType(box) is { } boxedType &&
                (boxedType == type || GetNumberType(boxedType) == GetNumberType(type)))
            {
                Block.Push(box);
                return;
            }
            // The code behind a type test that is not true for this type: it never runs
            var typeNode = Builder.CreateType(type);
            var alloca = CreateTempAlloca(typeNode);
            CreateStore(alloca, Builder.CreateNull(Location, typeNode));
            Block.Push(alloca);
        }

        /// <summary>
        /// Returns the type of the numbers behind an enumeration, or the type itself.
        /// </summary>
        private static Type GetNumberType(Type type) =>
            type.IsEnum ? Enum.GetUnderlyingType(type) : type;

        /// <summary>
        /// Realizes <see cref="Enum.HasFlag(Enum)"/>, whose operands are boxed values.
        /// </summary>
        private void MakeHasFlag()
        {
            var flag = Block.Pop();
            var value = Block.Pop();
            if (GetBoxedType(flag) is not { } flagType)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedRuntimeMethod,
                    nameof(Enum.HasFlag));
            }
            var typeNode = Builder.CreateType(flagType);
            var flags = CreateLoad(flag, typeNode, ConvertFlags.None);
            var values = CreateLoad(value, typeNode, ConvertFlags.None);
            Block.Push(CreateCompare(
                Builder.CreateArithmetic(
                    Location,
                    values,
                    flags,
                    BinaryArithmeticKind.And),
                flags,
                CompareKind.Equal,
                CompareFlags.None));
        }

        /// <summary>
        /// Realizes a new-object operation that creates a new instance of a specified
        /// type.
        /// </summary>
        /// <param name="method">The target method.</param>
        private void MakeNewObject(MethodBase method)
        {
            var constructor = method as ConstructorInfo;
            if (constructor == null)
                throw Location.GetInvalidOperationException();

            var type = constructor.DeclaringType.AsNotNull();
            if (type.IsArray)
            {
                MakeNewArray(type, constructor.GetParameters().Length);
                return;
            }
            var typeNode = Builder.CreateType(type);
            var alloca = CreateTempAlloca(typeNode);

            var value = Builder.CreateNull(Location, typeNode);
            CreateStore(alloca, value);

            // Invoke constructor for type
            var values = Block.PopMethodArgs(Location, method, alloca);
            CreateCall(constructor, ref values);

            // Push created instance on the stack
            Block.Push(CreateLoad(
                alloca,
                typeNode,
                ConvertFlags.None));
        }

        /// <summary>
        /// Realizes the creation of an array with several dimensions.
        /// </summary>
        /// <param name="type">The array type.</param>
        /// <param name="numLengths">The number of lengths on the stack.</param>
        private void MakeNewArray(Type type, int numLengths)
        {
            if (numLengths != type.GetArrayRank())
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedArrayDimension,
                    numLengths.ToString());
            }
            var lengths = new Value[numLengths];
            for (int i = numLengths - 1; i >= 0; --i)
            {
                lengths[i] = Builder.CreateConvertToInt32(
                    Location,
                    Block.PopInt(Location, ConvertFlags.None));
            }
            var arrayBuilder = Builder.CreateNewArray(
                Location,
                Builder.CreateArrayType(
                    Builder.CreateType(type.GetElementType().AsNotNull()),
                    numLengths));
            foreach (var length in lengths)
                arrayBuilder.Add(length);
            Block.Push(arrayBuilder.Seal());
        }

        /// <summary>
        /// Realizes a managed-object initialization.
        /// </summary>
        /// <param name="type">The target type.</param>
        private void MakeInitObject(Type type)
        {
            if (type == null)
                throw Location.GetInvalidOperationException();

            var address = Block.Pop();
            var typeNode = Builder.CreateType(type);
            var value = Builder.CreateNull(Location, typeNode);
            CreateStore(address, value);
        }

        /// <summary>
        /// Realizes an is-instance instruction.
        /// </summary>
        /// <param name="type">The target type.</param>
        private void MakeIsInstance(Type type)
        {
            var value = Block.Pop();
            if (GetBoxedType(value) is not { } boxedType)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedIsInstance);
            }
            Block.Push(type.IsAssignableFrom(boxedType)
                ? value
                : Builder.CreatePrimitiveValue(Location, 0L));
        }

        /// <summary>
        /// Realizes an indirect load instruction.
        /// </summary>
        /// <param name="type">The target type.</param>
        private void MakeLoadObject(Type type)
        {
            var address = Block.Pop();
            Block.Push(CreateLoad(
                address,
                GetIndirectType(type, address),
                type.ToTargetUnsignedFlags()));
        }

        /// <summary>
        /// Realizes an indirect store instruction.
        /// </summary>
        /// <param name="type">The target type.</param>
        private void MakeStoreObject(Type type)
        {
            var value = Block.Pop();
            var address = Block.Pop();
            CreateStore(
                address,
                Block.Convert(
                    value,
                    GetIndirectType(type, address),
                    ConvertFlags.None));
        }

        /// <summary>
        /// The type of a value that is read or written through an address. A pointer
        /// variable or field is a native integer there (`cursor.Position++`), which would
        /// lose what it points to.
        /// </summary>
        /// <param name="type">The type of the instruction.</param>
        /// <param name="address">The address.</param>
        private TypeNode GetIndirectType(Type type, Value address) =>
            type == Disassembler.NativePtrType &&
            address.Type is PointerType { ElementType: PointerType pointerType }
            ? pointerType
            : Builder.CreateType(type);

        /// <summary>
        /// Loads the size of the type (in bytes).
        /// </summary>
        /// <param name="type">The target type.</param>
        private void LoadSizeOf(Type type)
        {
            // Pushes the size, in bytes, of a supplied value type onto the evaluation
            // stack.
            //
            // For a reference type, the size returned is the size of a reference value
            // of the corresponding type (4 bytes on 32-bit systems), not the size of the
            // data stored in objects referred to by the reference value. A generic type
            // parameter can be used only in the body of the type or method that defines
            // it. When that type or method is instantiated, the generic type parameter
            // is replaced by a value type or reference type.
            if (type.IsValueType)
            {
                Load(Interop.SizeOf(type));
            }
            else
            {
                var pointerSize = TypeContext.TargetPlatform.Is64Bit() ? 8 : 4;
                Load(pointerSize);
            }
        }
    }
}
