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
    /// The functions of <see cref="Span{T}"/>, <see cref="ReadOnlySpan{T}"/>,
    /// <see cref="MemoryExtensions"/> and <see cref="MemoryMarshal"/> in kernels that .NET
    /// computes with the vector instructions of the processor, or by the runtime.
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
            if (GetElementTypes(method) is not { } elementTypes)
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
                    candidate.GetParameters().Length != types.Length ||
                    candidate.GetGenericArguments().Length != elementTypes.Length)
                {
                    continue;
                }
                var function = candidate.MakeGenericMethod(elementTypes);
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
        /// Returns the types of the elements if the method belongs to a span.
        /// </summary>
        private static Type[]? GetElementTypes(MethodBase method)
        {
            var type = method.DeclaringType;
            if (type is null)
                return null;
            if (type == typeof(MemoryExtensions) || type == typeof(MemoryMarshal))
                return method.IsGenericMethod ? method.GetGenericArguments() : null;
            if (!type.IsGenericType || method.IsGenericMethod)
                return null;
            var definition = type.GetGenericTypeDefinition();
            return definition == typeof(Span<>) || definition == typeof(ReadOnlySpan<>)
                ? type.GetGenericArguments()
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

            /// <summary>For <c>fixed (T* p = span)</c>.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static ref T GetPinnableReference<T>(ref Span<T> self) =>
                ref MemoryMarshal.GetReference(self);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static ref T GetPinnableReference<T>(ref ReadOnlySpan<T> self) =>
                ref MemoryMarshal.GetReference(self);

            /// <summary>
            /// Copies elements. Both places can overlap: if the target lies behind the
            /// source, the last element goes first.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool TryCopyTo<T>(
                ref ReadOnlySpan<T> self,
                Span<T> destination)
            {
                ref T source = ref MemoryMarshal.GetReference(self);
                ref T target = ref MemoryMarshal.GetReference(destination);
                int length = self.Length;
                bool fits = length <= destination.Length;
                if (fits)
                {
                    bool backwards = Unsafe.IsAddressLessThan(ref source, ref target);
                    for (int i = 0; i < length; ++i)
                    {
                        int index = backwards ? length - 1 - i : i;
                        Unsafe.Add(ref target, index) = Unsafe.Add(ref source, index);
                    }
                }
                return fits;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool TryCopyTo<T>(ref Span<T> self, Span<T> destination)
            {
                ReadOnlySpan<T> source = self;
                return TryCopyTo(ref source, destination);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void CopyTo<T>(
                ref ReadOnlySpan<T> self,
                Span<T> destination)
            {
                if (!TryCopyTo(ref self, destination))
                    throw new ArgumentOutOfRangeException(nameof(destination));
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void CopyTo<T>(ref Span<T> self, Span<T> destination)
            {
                ReadOnlySpan<T> source = self;
                CopyTo(ref source, destination);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void CopyTo<T>(T[] source, Span<T> destination)
            {
                var span = MemoryMarshal.CreateReadOnlySpan(
                    ref source[0],
                    source.Length);
                CopyTo(ref span, destination);
            }

            /// <summary>
            /// The number of elements of one type in the memory of another one. The sizes
            /// are constants, so that one of the branches stays.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int GetCastLength<TFrom, TTo>(int length)
                where TFrom : struct
                where TTo : struct
            {
                int from = Unsafe.SizeOf<TFrom>(), to = Unsafe.SizeOf<TTo>();
                if (from % to == 0)
                    return length * (from / to);
                return to % from == 0
                    ? (int)((uint)length / (uint)(to / from))
                    : (int)((long)length * from / to);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Span<TTo> Cast<TFrom, TTo>(Span<TFrom> span)
                where TFrom : struct
                where TTo : struct =>
                MemoryMarshal.CreateSpan(
                    ref Unsafe.As<TFrom, TTo>(ref MemoryMarshal.GetReference(span)),
                    GetCastLength<TFrom, TTo>(span.Length));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static ReadOnlySpan<TTo> Cast<TFrom, TTo>(ReadOnlySpan<TFrom> span)
                where TFrom : struct
                where TTo : struct =>
                MemoryMarshal.CreateReadOnlySpan(
                    ref Unsafe.As<TFrom, TTo>(ref MemoryMarshal.GetReference(span)),
                    GetCastLength<TFrom, TTo>(span.Length));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Span<byte> AsBytes<T>(Span<T> span)
                where T : struct =>
                Cast<T, byte>(span);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static ReadOnlySpan<byte> AsBytes<T>(ReadOnlySpan<T> span)
                where T : struct =>
                Cast<T, byte>(span);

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

            /// <summary>
            /// Returns true if the elements of a span from an offset on are those of
            /// another one, which fits.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static bool AreEqual<T>(
                ReadOnlySpan<T> span,
                int offset,
                ReadOnlySpan<T> other,
                bool fits)
                where T : IEquatable<T>
            {
                ref T left = ref MemoryMarshal.GetReference(span);
                ref T right = ref MemoryMarshal.GetReference(other);
                int length = other.Length;
                bool result = fits;
                for (int i = 0; result && i < length; ++i)
                {
                    result = Unsafe.Add(ref left, offset + i).Equals(
                        Unsafe.Add(ref right, i));
                }
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool SequenceEqual<T>(
                ReadOnlySpan<T> span,
                ReadOnlySpan<T> other)
                where T : IEquatable<T> =>
                AreEqual(span, 0, other, span.Length == other.Length);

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
            public static int LastIndexOf<T>(ReadOnlySpan<T> span, T value)
                where T : IEquatable<T>
            {
                ref T elements = ref MemoryMarshal.GetReference(span);
                int result = span.Length - 1;
                while (result >= 0 && !Unsafe.Add(ref elements, result).Equals(value))
                    --result;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int LastIndexOf<T>(Span<T> span, T value)
                where T : IEquatable<T> =>
                LastIndexOf((ReadOnlySpan<T>)span, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int Count<T>(ReadOnlySpan<T> span, T value)
                where T : IEquatable<T>
            {
                ref T elements = ref MemoryMarshal.GetReference(span);
                int length = span.Length;
                int result = 0;
                for (int i = 0; i < length; ++i)
                {
                    if (Unsafe.Add(ref elements, i).Equals(value))
                        ++result;
                }
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static int Count<T>(Span<T> span, T value)
                where T : IEquatable<T> =>
                Count((ReadOnlySpan<T>)span, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool StartsWith<T>(
                ReadOnlySpan<T> span,
                ReadOnlySpan<T> value)
                where T : IEquatable<T> =>
                AreEqual(span, 0, value, value.Length <= span.Length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool StartsWith<T>(Span<T> span, ReadOnlySpan<T> value)
                where T : IEquatable<T> =>
                StartsWith((ReadOnlySpan<T>)span, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool EndsWith<T>(
                ReadOnlySpan<T> span,
                ReadOnlySpan<T> value)
                where T : IEquatable<T> =>
                AreEqual(
                    span,
                    span.Length - value.Length,
                    value,
                    value.Length <= span.Length);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool EndsWith<T>(Span<T> span, ReadOnlySpan<T> value)
                where T : IEquatable<T> =>
                EndsWith((ReadOnlySpan<T>)span, value);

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
