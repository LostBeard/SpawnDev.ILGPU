// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: Arrays.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;

namespace ILGPU.Frontend
{
    partial class CodeGenerator
    {
        /// <summary>
        /// Realizes an array creation.
        /// </summary>
        /// <param name="managedElementType">The element type.</param>
        private void MakeNewArray(Type managedElementType)
        {
            // Create the array type to create
            var elementType = Builder.CreateType(
                managedElementType,
                MemoryAddressSpace.Generic);
            var arrayType = Builder.CreateArrayType(elementType, 1);

            // Build the actual array instance
            var arrayBuilder = Builder.CreateNewArray(Location, arrayType);
            arrayBuilder.Add(
                Builder.CreateConvertToInt32(
                    Location,
                    Block.PopInt(Location, ConvertFlags.None)));
            var array = arrayBuilder.Seal();

            // Push array instance
            Block.Push(array);
        }

        /// <summary>
        /// The instruction behind the current one.
        /// </summary>
        private ILInstruction? nextInstruction;

        /// <summary>
        /// What the local variables that are pointers point to.
        /// </summary>
        private readonly Dictionary<int, Type> pointerVariables = new Dictionary<int, Type>();

        /// <summary>
        /// Realizes a stackalloc expression: the address of the first element of an array.
        /// </summary>
        /// <remarks>
        /// The instruction knows the number of bytes only. The type of the elements is that
        /// of the variable the pointer goes to, or the largest integer that fits.
        /// </remarks>
        private void MakeLocalAlloc()
        {
            var size = Block.Pop();
            // The length is a native integer in most cases
            if (size.Type.IsPointerType)
                size = PointerArithmetic.ToInt64(Builder, Location, size);
            size = Builder.CreateConvertToInt32(Location, size);
            if (size is not PrimitiveValue { Int32Value: var numBytes })
            {
                throw Location.GetNotSupportedException(
                    "A stackalloc in a kernel needs a constant length");
            }

            Type? managedType = null;
            if (nextInstruction is { InstructionType: ILInstructionType.Stloc } store)
                pointerVariables.TryGetValue(store.GetArgumentAs<int>(), out managedType);
            if (managedType is null)
            {
                managedType = (numBytes % 8) switch
                {
                    0 => typeof(long),
                    4 => typeof(int),
                    2 or 6 => typeof(short),
                    _ => typeof(byte),
                };
            }

            var elementType = Builder.CreateType(
                managedType,
                MemoryAddressSpace.Generic);
            int length = (numBytes + elementType.Size - 1) / elementType.Size;
            var arrayBuilder = Builder.CreateNewArray(
                Location,
                Builder.CreateArrayType(elementType, 1));
            arrayBuilder.Add(Builder.CreatePrimitiveValue(Location, length));
            var addressBuilder = Builder.CreateLoadArrayElementAddress(
                Location,
                arrayBuilder.Seal());
            addressBuilder.Add(Builder.CreatePrimitiveValue(Location, 0));
            Block.Push(addressBuilder.Seal());
        }

        /// <summary>
        /// Creates an array element address load.
        /// </summary>
        /// <param name="elementType">The element type to load.</param>
        /// <param name="type">The IR element type to load.</param>
        /// <returns>The loaded array element address.</returns>
        private Value CreateLoadArrayElementAddress(Type elementType, out TypeNode type)
        {
            var index = Block.PopInt(Location, ConvertFlags.None);
            var array = Block.Pop();

            type = Builder.CreateType(elementType);

            var laeaBuilder = Builder.CreateLoadArrayElementAddress(Location, array);
            laeaBuilder.Add(index);
            return laeaBuilder.Seal();
        }

        /// <summary>
        /// Realizes an array load-element operation.
        /// </summary>
        /// <param name="elementType">The element type to load.</param>
        private void MakeLoadElementAddress(Type elementType) =>
            Block.Push(
                CreateLoadArrayElementAddress(elementType, out var _));

        /// <summary>
        /// Realizes an array load-element operation.
        /// </summary>
        /// <param name="elementType">The element type to load.</param>
        private void MakeLoadElement(Type elementType) =>
            Block.Push(CreateLoad(
                CreateLoadArrayElementAddress(elementType, out var type),
                type,
                elementType.ToTargetUnsignedFlags()));

        /// <summary>
        /// Realizes an array store-element operation.
        /// </summary>
        /// <param name="elementType">The element type to store.</param>
        private void MakeStoreElement(Type elementType)
        {
            var value = Block.Pop();

            CreateStore(
                CreateLoadArrayElementAddress(elementType, out var type),
                CreateConversion(
                    value,
                    type,
                    elementType.ToTargetUnsignedFlags()));
        }

        /// <summary>
        /// Realizes an array length value.
        /// </summary>
        private void MakeLoadArrayLength()
        {
            var array = Block.Pop();
            var length = Builder.CreateGetArrayLength(
                Location,
                array);
            Block.Push(length);
        }
    }
}
