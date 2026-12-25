// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ConstantData.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Construction;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Reflection;
using System.Runtime.InteropServices;

namespace ILGPU.Frontend
{
    /// <summary>
    /// The bytes that the C# compiler puts into an assembly for the constant elements of an
    /// array or a span. It names them by a static field without a readable type.
    /// </summary>
    static class ConstantData
    {
        /// <summary>
        /// Returns true if the field stands for constant bytes of an assembly.
        /// </summary>
        /// <param name="field">The static field.</param>
        public static bool IsConstantData(FieldInfo field) =>
            field.IsStatic && (field.Attributes & FieldAttributes.HasFieldRVA) != 0;

        /// <summary>
        /// Reads the bytes behind the given field.
        /// </summary>
        /// <param name="field">The static field.</param>
        public static unsafe byte[] Read(FieldInfo field)
        {
            var value = field.GetValue(null).AsNotNull();
            var data = new byte[Marshal.SizeOf(value)];
            fixed (byte* target = data)
                Marshal.StructureToPtr(value, new IntPtr(target), false);
            return data;
        }

        /// <summary>
        /// Returns the number of bytes of one element.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="elementType">A number type of .NET.</param>
        public static int GetElementSize(Location location, Type elementType) =>
            Type.GetTypeCode(elementType) switch
            {
                TypeCode.Boolean or TypeCode.SByte or TypeCode.Byte => 1,
                TypeCode.Char or TypeCode.Int16 or TypeCode.UInt16 => 2,
                TypeCode.Int32 or TypeCode.UInt32 or TypeCode.Single => 4,
                TypeCode.Int64 or TypeCode.UInt64 or TypeCode.Double => 8,
                _ => throw location.GetNotSupportedException(
                    ErrorMessages.NotSupportedType,
                    elementType)
            };

        /// <summary>
        /// Creates one element of the data as a value.
        /// </summary>
        /// <param name="builder">The current builder.</param>
        /// <param name="location">The current location.</param>
        /// <param name="data">The bytes of all elements.</param>
        /// <param name="index">The index of the element.</param>
        /// <param name="elementType">A number type of .NET.</param>
        public static Value CreateElement(
            IRBuilder builder,
            Location location,
            ReadOnlySpan<byte> data,
            int index,
            Type elementType)
        {
            data = data[(index * GetElementSize(location, elementType))..];
            object element = Type.GetTypeCode(elementType) switch
            {
                TypeCode.Boolean => data[0] != 0,
                TypeCode.SByte => (sbyte)data[0],
                TypeCode.Byte => data[0],
                TypeCode.Char => MemoryMarshal.Read<char>(data),
                TypeCode.Int16 => MemoryMarshal.Read<short>(data),
                TypeCode.UInt16 => MemoryMarshal.Read<ushort>(data),
                TypeCode.Int32 => MemoryMarshal.Read<int>(data),
                TypeCode.UInt32 => MemoryMarshal.Read<uint>(data),
                TypeCode.Single => MemoryMarshal.Read<float>(data),
                TypeCode.Int64 => MemoryMarshal.Read<long>(data),
                TypeCode.UInt64 => MemoryMarshal.Read<ulong>(data),
                _ => MemoryMarshal.Read<double>(data)
            };
            return builder.CreateValue(location, element, element.GetType());
        }
    }
}
