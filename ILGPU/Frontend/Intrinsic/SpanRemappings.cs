// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: SpanRemappings.cs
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

namespace ILGPU.Frontend.Intrinsic
{
    /// <summary>
    /// The functions of <see cref="Span{T}"/>, <see cref="ReadOnlySpan{T}"/> and
    /// <see cref="MemoryExtensions"/> in kernels that .NET computes with the vector
    /// instructions of the processor, or by the runtime.
    /// </summary>
    /// <remarks>
    /// Kernels run <see cref="Functions"/> instead. They are found as in
    /// <see cref="NumericsRemappings"/>: by the name and the parameters of the member, an
    /// instance is passed by reference, and a constructor is called <c>Construct</c>. A
    /// member without a function here is compiled from the code of .NET (indices, slices).
    /// </remarks>
    static class SpanRemappings
    {
        /// <summary>
        /// Replaces a member of the span types by the function for kernels.
        /// </summary>
        /// <param name="context">The invocation context.</param>
        /// <returns>True, if the member has been replaced.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        public static bool Remap(ref InvocationContext context)
        {
            var method = context.Method;
            if (GetElementType(method) is not { } elementType)
                return false;

            var parameters = method.GetParameters();
            int offset = method.IsStatic ? 0 : 1;
            var types = new Type[parameters.Length + offset];
            if (offset > 0)
                types[0] = method.DeclaringType.AsNotNull().MakeByRefType();
            for (int i = 0; i < parameters.Length; ++i)
                types[i + offset] = parameters[i].ParameterType;

            string name = method.IsConstructor ? "Construct" : method.Name;
            foreach (var candidate in typeof(Functions).GetMethods(
                BindingFlags.Public | BindingFlags.Static))
            {
                if (candidate.Name != name ||
                    candidate.GetParameters().Length != types.Length)
                {
                    continue;
                }
                var function = candidate.MakeGenericMethod(elementType);
                var functionParameters = function.GetParameters();
                bool matches = true;
                for (int i = 0; i < types.Length; ++i)
                    matches &= functionParameters[i].ParameterType == types[i];
                if (!matches)
                    continue;
                context.Method = function;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Returns the type of the elements if the method belongs to a span.
        /// </summary>
        private static Type? GetElementType(MethodBase method)
        {
            var type = method.DeclaringType;
            if (type is null)
                return null;
            if (type == typeof(MemoryExtensions))
            {
                return method.IsGenericMethod &&
                    method.GetGenericArguments() is { Length: 1 } arguments
                    ? arguments[0]
                    : null;
            }
            if (!type.IsGenericType || method.IsGenericMethod)
                return null;
            var definition = type.GetGenericTypeDefinition();
            return definition == typeof(Span<>) || definition == typeof(ReadOnlySpan<>)
                ? type.GetGenericArguments()[0]
                : null;
        }

        /// <summary>
        /// The functions for kernels.
        /// </summary>
        private static class Functions
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(ref Span<T> self, T[] array) =>
                self = MemoryMarshal.CreateSpan(ref array[0], array.Length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(ref ReadOnlySpan<T> self, T[] array) =>
                self = MemoryMarshal.CreateReadOnlySpan(ref array[0], array.Length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(ref Span<T> self, ref T reference) =>
                self = MemoryMarshal.CreateSpan(ref reference, 1);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(ref ReadOnlySpan<T> self, ref T reference) =>
                self = MemoryMarshal.CreateReadOnlySpan(ref reference, 1);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(
                ref Span<T> self,
                T[] array,
                int start,
                int length) =>
                self = MemoryMarshal.CreateSpan(ref array[start], length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct<T>(
                ref ReadOnlySpan<T> self,
                T[] array,
                int start,
                int length) =>
                self = MemoryMarshal.CreateReadOnlySpan(ref array[start], length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Span<T> AsSpan<T>(T[] array, int start) =>
                MemoryMarshal.CreateSpan(ref array[start], array.Length - start);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Fill<T>(ref Span<T> self, T value)
            {
                ref T target = ref MemoryMarshal.GetReference(self);
                int length = self.Length;
                for (int i = 0; i < length; ++i)
                    Unsafe.Add(ref target, i) = value;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Clear<T>(ref Span<T> self) =>
                Fill(ref self, default!);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Reverse<T>(Span<T> span)
            {
                ref T elements = ref MemoryMarshal.GetReference(span);
                int length = span.Length;
                for (int i = 0; i < length / 2; ++i)
                {
                    T element = Unsafe.Add(ref elements, i);
                    Unsafe.Add(ref elements, i) =
                        Unsafe.Add(ref elements, length - 1 - i);
                    Unsafe.Add(ref elements, length - 1 - i) = element;
                }
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool SequenceEqual<T>(
                ReadOnlySpan<T> span,
                ReadOnlySpan<T> other)
                where T : IEquatable<T>
            {
                ref T left = ref MemoryMarshal.GetReference(span);
                ref T right = ref MemoryMarshal.GetReference(other);
                int length = span.Length;
                bool result = length == other.Length;
                for (int i = 0; result && i < length; ++i)
                {
                    result = Unsafe.Add(ref left, i).Equals(
                        Unsafe.Add(ref right, i));
                }
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool SequenceEqual<T>(Span<T> span, ReadOnlySpan<T> other)
                where T : IEquatable<T> =>
                SequenceEqual((ReadOnlySpan<T>)span, other);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int IndexOf<T>(ReadOnlySpan<T> span, T value)
                where T : IEquatable<T>
            {
                ref T elements = ref MemoryMarshal.GetReference(span);
                int length = span.Length;
                int result = -1;
                for (int i = 0; result < 0 && i < length; ++i)
                {
                    if (Unsafe.Add(ref elements, i).Equals(value))
                        result = i;
                }
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int IndexOf<T>(Span<T> span, T value)
                where T : IEquatable<T> =>
                IndexOf((ReadOnlySpan<T>)span, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Contains<T>(ReadOnlySpan<T> span, T value)
                where T : IEquatable<T> =>
                IndexOf(span, value) >= 0;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Contains<T>(Span<T> span, T value)
                where T : IEquatable<T> =>
                IndexOf((ReadOnlySpan<T>)span, value) >= 0;
        }
    }
}
