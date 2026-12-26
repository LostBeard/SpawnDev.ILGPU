// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2016-2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FieldPlacement.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace ILGPU.IR.Types
{
    /// <summary>
    /// Finds out where the runtime places the fields of a structure in memory.
    /// </summary>
    /// <remarks>
    /// .NET tells it for structures with a sequential layout only (Marshal.OffsetOf). A
    /// structure that holds a tuple has none, although its attribute says so: the runtime
    /// reorders its fields and aligns the tuples as it likes. The place is measured here: a
    /// field that is filled with ones begins at the first byte that is not zero.
    /// </remarks>
    internal static class FieldPlacement
    {
        private static readonly MethodInfo MeasureMethod =
            typeof(FieldPlacement).GetMethod(
                nameof(Measure),
                BindingFlags.NonPublic | BindingFlags.Static)
            .ThrowIfNull();

        private static readonly MethodInfo CreateFilledMethod =
            typeof(FieldPlacement).GetMethod(
                nameof(CreateFilled),
                BindingFlags.NonPublic | BindingFlags.Static)
            .ThrowIfNull();

        /// <summary>
        /// Returns the offsets of the given fields in bytes.
        /// </summary>
        /// <param name="type">The structure type.</param>
        /// <param name="fields">All fields of the structure.</param>
        /// <returns>
        /// The offsets, or null if the structure holds references: it never reaches the
        /// memory of an accelerator as it is.
        /// </returns>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        public static int[]? GetOffsets(Type type, FieldInfo[] fields) =>
            type.IsByRefLike
            ? null
            : (int[]?)MeasureMethod
                .MakeGenericMethod(type)
                .Invoke(null, new object[] { fields });

        /// <summary>
        /// Measures the offsets of the fields of the given type.
        /// </summary>
        private static int[]? Measure<T>(FieldInfo[] fields)
            where T : struct
        {
            if (RuntimeHelpers.IsReferenceOrContainsReferences<T>())
                return null;
            var offsets = new int[fields.Length];
            for (int i = 0; i < fields.Length; ++i)
            {
                object instance = default(T);
                fields[i].SetValue(instance, CreateFilledValue(fields[i].FieldType));
                var value = (T)instance;
                offsets[i] = AsBytes(ref value).IndexOf((byte)1);
                if (offsets[i] < 0)
                {
                    throw new NotSupportedException(
                        $"The place of the field {fields[i].Name} of {typeof(T)} in " +
                        "memory could not be found.");
                }
            }
            return offsets;
        }

        private static readonly MethodInfo ReadElementMethod =
            typeof(FieldPlacement).GetMethod(
                nameof(ReadElement),
                BindingFlags.NonPublic | BindingFlags.Static)
            .ThrowIfNull();

        /// <summary>
        /// Returns an element of a fixed buffer or an inline array.
        /// </summary>
        /// <param name="instance">The fixed buffer or inline array.</param>
        /// <param name="elementType">The type of its elements.</param>
        /// <param name="index">The index of the element.</param>
        /// <returns>The value of the element.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        public static object GetElement(object instance, Type elementType, int index) =>
            ReadElementMethod
                .MakeGenericMethod(elementType)
                .Invoke(null, new object[] { instance, index })
                .AsNotNull();

        private static object ReadElement<T>(object instance, int index)
            where T : struct =>
            Unsafe.ReadUnaligned<T>(ref Unsafe.Add(
                ref Unsafe.As<Box>(instance).FirstByte,
                index * Unsafe.SizeOf<T>()));

        /// <summary>The memory of a structure that is an object.</summary>
        private sealed class Box
        {
#pragma warning disable CS0649 // never assigned
            public byte FirstByte;
#pragma warning restore CS0649
        }

        /// <summary>
        /// Creates a value of the given type in which every byte is one.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        private static unsafe object CreateFilledValue(Type type) =>
            type.IsPointer
                ? Pointer.Box((void*)(nint)0x01010101, type)
                : CreateFilledMethod
                    .MakeGenericMethod(type)
                    .Invoke(null, null)
                    .AsNotNull();

        private static object CreateFilled<T>()
            where T : struct
        {
            T value = default;
            AsBytes(ref value).Fill(1);
            return value;
        }

        private static Span<byte> AsBytes<T>(ref T value)
            where T : struct =>
            MemoryMarshal.CreateSpan(
                ref Unsafe.As<T, byte>(ref value),
                Unsafe.SizeOf<T>());
    }
}
