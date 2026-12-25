// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: TypeExtensions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Values;
using ILGPU.Runtime;
using System;
using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace ILGPU.Util
{
    /// <summary>
    /// Represents general type extensions.
    /// </summary>
    public static class TypeExtensions
    {
        /// <summary>
        /// Checks whether the given type is an array view type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <param name="elementType">
        /// The resolved element type in case of an array view.
        /// </param>
        /// <returns>True, in case of an array view.</returns>
        public static bool IsArrayViewType(
            this Type type,
            [NotNullWhen(true)] out Type? elementType)
        {
            elementType = null;
            if (!type.IsGenericType ||
                type.GetGenericTypeDefinition() != typeof(ArrayView<>))
            {
                return false;
            }
            var args = type.GetGenericArguments();
            elementType = args[0];
            return true;
        }

        /// <summary>
        /// Checks whether the given type is a value tuple type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, in case of a value tuple.</returns>
        public static bool IsValueTuple(this Type type)
        {
            if (type.IsGenericType)
            {
                // NB: System.ValueTuple with 9 or more generic arguments are
                // currently not provided by any of the .NET frameworks. If that
                // ever changes, we will need to update this list.
                var genericType = type.GetGenericTypeDefinition();
                return
                    genericType == typeof(ValueTuple<>) ||
                    genericType == typeof(ValueTuple<,>) ||
                    genericType == typeof(ValueTuple<,,>) ||
                    genericType == typeof(ValueTuple<,,,>) ||
                    genericType == typeof(ValueTuple<,,,,>) ||
                    genericType == typeof(ValueTuple<,,,,,>) ||
                    genericType == typeof(ValueTuple<,,,,,,>) ||
                    genericType == typeof(ValueTuple<,,,,,,,>);
            }
            return false;
        }

        /// <summary>
        /// Checks whether the given type is a specialized type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <param name="nestedType">
        /// The resolved element type in case of an array view.
        /// </param>
        /// <returns>True, in case of an array view.</returns>
        public static bool IsSpecializedType(
            this Type type,
            [NotNullWhen(true)] out Type? nestedType)
        {
            nestedType = null;
            if (!type.IsGenericType ||
                type.GetGenericTypeDefinition() != typeof(SpecializedValue<>))
            {
                return false;
            }
            var args = type.GetGenericArguments();
            nestedType = args[0];
            return true;
        }

        /// <summary>
        /// Checks whether the given type is an immutable array.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <param name="elementType">The element type (if any).</param>
        /// <returns>True, if the given type is an immutable array.</returns>
        public static bool IsImmutableArray(
            this Type type,
            [NotNullWhen(true)] out Type? elementType)
        {
            elementType = null;
            if (!type.IsGenericType ||
                type.GetGenericTypeDefinition() != typeof(ImmutableArray<>))
            {
                return false;
            }

            elementType = type.GetGenericArguments()[0];
            return true;
        }

        /// <summary>
        /// Returns true if the given type has a supported base class.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type has a supported base class.</returns>
        internal static bool HasSupportedBaseClass(this Type type) =>
            !type.IsValueType && type.BaseType != typeof(object);

        /// <summary>
        /// Returns true if the given type is a delegate type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type is a delegate type.</returns>
        public static bool IsDelegate(this Type type) =>
            type.IsSubclassOf(typeof(Delegate)) || type == typeof(Delegate);

        /// <summary>
        /// Returns true if the given type is a
        /// <see cref="Runtime.DelegateSpecialization{TDelegate}"/> type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the type is a delegate specialization.</returns>
        public static bool IsDelegateSpecializedType(this Type type) =>
            type.IsGenericType
            && type.GetGenericTypeDefinition() ==
                typeof(Runtime.DelegateSpecialization<>);

        /// <summary>
        /// Gets the delegate type argument from a
        /// <see cref="Runtime.DelegateSpecialization{TDelegate}"/> type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The delegate type, or null if not a delegate specialization.</returns>
        public static Type? GetDelegateSpecializationType(this Type type) =>
            type.IsDelegateSpecializedType()
                ? type.GetGenericArguments()[0]
                : null;

        /// <summary>
        /// Resolves the delegate invocation method of the given type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved delegate invocation method.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = "Invoke is the runtime-implemented method of a delegate type. The trimmer keeps it on every delegate type it keeps, because the runtime calls it for every delegate invocation.")]
        public static MethodInfo? GetDelegateInvokeMethod(this Type type)
        {
            const string InvokeMethodName = "Invoke";
            return !type.IsDelegate()
                ? null
                : type.GetMethod(
                    InvokeMethodName, BindingFlags.Public | BindingFlags.Instance);
        }

        /// <summary>
        /// Resolves the return type of the given method.
        /// </summary>
        /// <param name="method">The method base.</param>
        /// <returns>The resolved return type.</returns>
        public static Type GetReturnType(this MethodBase method) =>
            method is MethodInfo methodInfo
            ? methodInfo.ReturnType
            : typeof(void);

        /// <summary>
        /// Returns true if the given type is a void pointer.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type is a void pointer.</returns>
        public static bool IsVoidPtr(this Type type) =>
            type == typeof(IntPtr) ||
            type == typeof(UIntPtr) ||
            type.IsPointer && type.GetElementType() == typeof(void);

        /// <summary>
        /// Returns true if the given type is passed via reference.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type is passed via reference.</returns>
        internal static bool IsPassedViaPtr(this Type type) =>
            !type.IsValueType &&
            !type.IsArray &&
            !type.IsTreatedAsPtr() &&
            type != typeof(string);

        /// <summary>
        /// Returns true if the given type is treated as a pointer type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type is treated as a pointer type.</returns>
        internal static bool IsTreatedAsPtr(this Type type) =>
            type.IsPointer || type.IsByRef;

        /// <summary>
        /// Returns true if the given type represents a signed int.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type represents a signed int.</returns>
        public static bool IsSignedInt(this Type type)
        {
            switch (Type.GetTypeCode(type))
            {
                case TypeCode.SByte:
                case TypeCode.Int16:
                case TypeCode.Int32:
                case TypeCode.Int64:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Returns true if the given type represents an unsigned int.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type represents an unsigned int.</returns>
        public static bool IsUnsignedInt(this Type type)
        {
            switch (Type.GetTypeCode(type))
            {
                case TypeCode.Boolean:
                case TypeCode.Char:
                case TypeCode.Byte:
                case TypeCode.UInt16:
                case TypeCode.UInt32:
                case TypeCode.UInt64:
                    return true;
                default:
                    return type == typeof(ILGPU.QUInt4);
            }
        }

        /// <summary>
        /// Returns true if the given type is an ILGPU intrinsic primitive type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>
        /// True, if the given type is an ILGPU intrinsic primitive type.
        /// </returns>
        public static bool IsILGPUPrimitiveType(this Type type) =>
            type.GetBasicValueType() != BasicValueType.None;

        /// <summary>
        /// Resolves the managed type for the given basic-value type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved managed type.</returns>
        public static Type? GetManagedType(this BasicValueType type) =>
            type switch
            {
                BasicValueType.Int1 => typeof(bool),
                BasicValueType.Int8 => typeof(byte),
                BasicValueType.Int16 => typeof(short),
                BasicValueType.Int32 => typeof(int),
                BasicValueType.Int64 => typeof(long),
                BasicValueType.Float16 => typeof(Half),
                BasicValueType.Float32 => typeof(float),
                BasicValueType.Float64 => typeof(double),
                BasicValueType.BFloat16 => typeof(BFloat16),
                BasicValueType.Float8E4M3 => typeof(Float8E4M3),
                BasicValueType.Float8E5M2 => typeof(Float8E5M2),
                BasicValueType.Float4E2M1 => typeof(Float4E2M1),
                BasicValueType.QInt4 => typeof(ILGPU.QInt4),
                _ => null,
            };

        /// <summary>
        /// Resolves the managed type for the given basic-value type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved managed type.</returns>
        public static Type GetManagedType(this ArithmeticBasicValueType type) =>
            type switch
            {
                ArithmeticBasicValueType.UInt1 => typeof(bool),
                ArithmeticBasicValueType.Int8 => typeof(byte),
                ArithmeticBasicValueType.Int16 => typeof(short),
                ArithmeticBasicValueType.Int32 => typeof(int),
                ArithmeticBasicValueType.Int64 => typeof(long),
                ArithmeticBasicValueType.Float16 => typeof(Half),
                ArithmeticBasicValueType.Float32 => typeof(float),
                ArithmeticBasicValueType.Float64 => typeof(double),
                ArithmeticBasicValueType.UInt8 => typeof(byte),
                ArithmeticBasicValueType.UInt16 => typeof(short),
                ArithmeticBasicValueType.UInt32 => typeof(int),
                ArithmeticBasicValueType.UInt64 => typeof(long),
                ArithmeticBasicValueType.BFloat16 => typeof(BFloat16),
                ArithmeticBasicValueType.Float8E4M3 => typeof(Float8E4M3),
                ArithmeticBasicValueType.Float8E5M2 => typeof(Float8E5M2),
                ArithmeticBasicValueType.Float4E2M1 => typeof(Float4E2M1),
                ArithmeticBasicValueType.QInt4 => typeof(ILGPU.QInt4),
                ArithmeticBasicValueType.QUInt4 => typeof(ILGPU.QUInt4),
                _ => throw new ArgumentOutOfRangeException(nameof(type)),
            };

        /// <summary>
        /// Resolves the basic-value type for the given managed type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved basic-value type.</returns>
        public static BasicValueType GetBasicValueType(this Type type)
        {
            switch (Type.GetTypeCode(type))
            {
                case TypeCode.Boolean:
                    return BasicValueType.Int1;
                case TypeCode.SByte:
                case TypeCode.Byte:
                    return BasicValueType.Int8;
                case TypeCode.Int16:
                case TypeCode.UInt16:
                case TypeCode.Char:
                    return BasicValueType.Int16;
                case TypeCode.Int32:
                case TypeCode.UInt32:
                    return BasicValueType.Int32;
                case TypeCode.Int64:
                case TypeCode.UInt64:
                    return BasicValueType.Int64;
                case TypeCode.Single:
                    return BasicValueType.Float32;
                case TypeCode.Double:
                    return BasicValueType.Float64;
                default:
                    if (type == typeof(Half))
                        return BasicValueType.Float16;
                    if (type == typeof(BFloat16))
                        return BasicValueType.BFloat16;
                    if (type == typeof(Float8E4M3))
                        return BasicValueType.Float8E4M3;
                    if (type == typeof(Float8E5M2))
                        return BasicValueType.Float8E5M2;
                    if (type == typeof(Float4E2M1))
                        return BasicValueType.Float4E2M1;
                    if (type == typeof(ILGPU.QInt4))
                        return BasicValueType.QInt4;
                    if (type == typeof(ILGPU.QUInt4))
                        return BasicValueType.QInt4;
                    return BasicValueType.None;
            }
        }

        /// <summary>
        /// Resolves the basic-value type for the given managed type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved basic-value type.</returns>
        public static ArithmeticBasicValueType GetArithmeticBasicValueType(
            this Type type) =>
            Type.GetTypeCode(type) switch
            {
                TypeCode.Boolean => ArithmeticBasicValueType.UInt1,
                TypeCode.SByte => ArithmeticBasicValueType.Int8,
                TypeCode.Byte => ArithmeticBasicValueType.UInt8,
                TypeCode.Int16 => ArithmeticBasicValueType.Int16,
                TypeCode.UInt16 => ArithmeticBasicValueType.UInt16,
                TypeCode.Char => ArithmeticBasicValueType.UInt16,
                TypeCode.Int32 => ArithmeticBasicValueType.Int32,
                TypeCode.UInt32 => ArithmeticBasicValueType.UInt32,
                TypeCode.Int64 => ArithmeticBasicValueType.Int64,
                TypeCode.UInt64 => ArithmeticBasicValueType.UInt64,
                TypeCode.Single => ArithmeticBasicValueType.Float32,
                TypeCode.Double => ArithmeticBasicValueType.Float64,
                _ => type == typeof(Half) ? ArithmeticBasicValueType.Float16
                    : type == typeof(BFloat16) ? ArithmeticBasicValueType.BFloat16
                    : type == typeof(Float8E4M3) ? ArithmeticBasicValueType.Float8E4M3
                    : type == typeof(Float8E5M2) ? ArithmeticBasicValueType.Float8E5M2
                    : type == typeof(Float4E2M1) ? ArithmeticBasicValueType.Float4E2M1
                    : type == typeof(ILGPU.QInt4) ? ArithmeticBasicValueType.QInt4
                    : type == typeof(ILGPU.QUInt4) ? ArithmeticBasicValueType.QUInt4
                    : ArithmeticBasicValueType.None
            };

        /// <summary>
        /// Resolves the basic-value type for the given type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The resolved basic-value type.</returns>
        public static BasicValueType GetBasicValueType(
            this ArithmeticBasicValueType type)
        {
            switch (type)
            {
                case ArithmeticBasicValueType.UInt1:
                    return BasicValueType.Int1;
                case ArithmeticBasicValueType.Int8:
                case ArithmeticBasicValueType.UInt8:
                    return BasicValueType.Int8;
                case ArithmeticBasicValueType.Int16:
                case ArithmeticBasicValueType.UInt16:
                    return BasicValueType.Int16;
                case ArithmeticBasicValueType.Int32:
                case ArithmeticBasicValueType.UInt32:
                    return BasicValueType.Int32;
                case ArithmeticBasicValueType.Int64:
                case ArithmeticBasicValueType.UInt64:
                    return BasicValueType.Int64;
                case ArithmeticBasicValueType.Float16:
                    return BasicValueType.Float16;
                case ArithmeticBasicValueType.Float32:
                    return BasicValueType.Float32;
                case ArithmeticBasicValueType.Float64:
                    return BasicValueType.Float64;
                case ArithmeticBasicValueType.BFloat16:
                    return BasicValueType.BFloat16;
                case ArithmeticBasicValueType.Float8E4M3:
                    return BasicValueType.Float8E4M3;
                case ArithmeticBasicValueType.Float8E5M2:
                    return BasicValueType.Float8E5M2;
                case ArithmeticBasicValueType.Float4E2M1:
                    return BasicValueType.Float4E2M1;
                case ArithmeticBasicValueType.QInt4:
                case ArithmeticBasicValueType.QUInt4:
                    return BasicValueType.QInt4;
                default:
                    return BasicValueType.None;
            }
        }

        /// <summary>
        /// Resolves the basic-value type for the given type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <param name="isUnsigned">
        /// True, if the basic value type should be interpreted as unsigned.
        /// </param>
        /// <returns>The resolved basic-value type.</returns>
        public static ArithmeticBasicValueType GetArithmeticBasicValueType(
            this BasicValueType type,
            bool isUnsigned) =>
            type switch
            {
                BasicValueType.Int1 => ArithmeticBasicValueType.UInt1,
                BasicValueType.Int8 => isUnsigned
                    ? ArithmeticBasicValueType.UInt8
                    : ArithmeticBasicValueType.Int8,
                BasicValueType.Int16 => isUnsigned
                    ? ArithmeticBasicValueType.UInt16
                    : ArithmeticBasicValueType.Int16,
                BasicValueType.Int32 => isUnsigned
                    ? ArithmeticBasicValueType.UInt32
                    : ArithmeticBasicValueType.Int32,
                BasicValueType.Int64 => isUnsigned
                    ? ArithmeticBasicValueType.UInt64
                    : ArithmeticBasicValueType.Int64,
                BasicValueType.Float16 => ArithmeticBasicValueType.Float16,
                BasicValueType.Float32 => ArithmeticBasicValueType.Float32,
                BasicValueType.Float64 => ArithmeticBasicValueType.Float64,
                BasicValueType.BFloat16 => ArithmeticBasicValueType.BFloat16,
                BasicValueType.Float8E4M3 => ArithmeticBasicValueType.Float8E4M3,
                BasicValueType.Float8E5M2 => ArithmeticBasicValueType.Float8E5M2,
                BasicValueType.Float4E2M1 => ArithmeticBasicValueType.Float4E2M1,
                BasicValueType.QInt4 => isUnsigned
                    ? ArithmeticBasicValueType.QUInt4
                    : ArithmeticBasicValueType.QInt4,
                _ => ArithmeticBasicValueType.None,
            };

        /// <summary>
        /// Forces the given basic type to 32 bits.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The limited arithmetic basic value.</returns>
        public static ArithmeticBasicValueType ForceTo32Bit(
            this ArithmeticBasicValueType type) =>
            type switch
            {
                ArithmeticBasicValueType.UInt1 => ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt8 => ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt16 => ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt32 => ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt64 => ArithmeticBasicValueType.UInt32,

                ArithmeticBasicValueType.Int8 => ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int16 => ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int32 => ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int64 => ArithmeticBasicValueType.Int32,

                ArithmeticBasicValueType.Float16 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float32 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float64 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.BFloat16 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float8E4M3 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float8E5M2 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float4E2M1 => ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.QInt4 => ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.QUInt4 => ArithmeticBasicValueType.UInt32,
                _ => ArithmeticBasicValueType.None,
            };

        /// <summary>
        /// Limits the given basic type to 32 bits.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The limited arithmetic basic value.</returns>
        public static ArithmeticBasicValueType LimitTo32Bit(
            this ArithmeticBasicValueType type)
        {
            switch (type)
            {
                case ArithmeticBasicValueType.Int64:
                    return ArithmeticBasicValueType.Int32;
                case ArithmeticBasicValueType.UInt64:
                    return ArithmeticBasicValueType.UInt32;
                case ArithmeticBasicValueType.Float64:
                    return ArithmeticBasicValueType.Float32;
                default:
                    return type;
            }
        }

        /// <summary>
        /// Forces the given basic type to 64 bits.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The limited arithmetic basic value.</returns>
        public static ArithmeticBasicValueType ForceTo64Bit(
            this ArithmeticBasicValueType type)
        {
            switch (type)
            {
                case ArithmeticBasicValueType.Int8:
                case ArithmeticBasicValueType.Int16:
                case ArithmeticBasicValueType.Int32:
                    return ArithmeticBasicValueType.Int64;
                case ArithmeticBasicValueType.QInt4:
                    return ArithmeticBasicValueType.Int64;
                case ArithmeticBasicValueType.UInt1:
                case ArithmeticBasicValueType.UInt8:
                case ArithmeticBasicValueType.UInt16:
                case ArithmeticBasicValueType.UInt32:
                case ArithmeticBasicValueType.QUInt4:
                    return ArithmeticBasicValueType.UInt64;
                case ArithmeticBasicValueType.Float16:
                case ArithmeticBasicValueType.BFloat16:
                case ArithmeticBasicValueType.Float8E4M3:
                case ArithmeticBasicValueType.Float8E5M2:
                case ArithmeticBasicValueType.Float4E2M1:
                case ArithmeticBasicValueType.Float32:
                    return ArithmeticBasicValueType.Float64;
                default:
                    return type;
            }
        }

        /// <summary>
        /// Returns true if the given type represents an int.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type represents an int.</returns>
        public static bool IsInt(this Type type) =>
            type.GetBasicValueType().IsInt();

        /// <summary>
        /// Returns true if the given basic-value type represents an int.
        /// </summary>
        /// <param name="value">The basic-value type.</param>
        /// <returns>True, if the given basic-value type represents an int.</returns>
        public static bool IsInt(this BasicValueType value)
        {
            switch (value)
            {
                case BasicValueType.Int1:
                case BasicValueType.Int8:
                case BasicValueType.Int16:
                case BasicValueType.Int32:
                case BasicValueType.Int64:
                case BasicValueType.QInt4:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Returns true if the given type represents a float.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>True, if the given type represents a float.</returns>
        public static bool IsFloat(this Type type) =>
            type.GetBasicValueType().IsFloat();

        /// <summary>
        /// Returns true if the given basic-value type represents a float.
        /// </summary>
        /// <param name="value">The basic-value type.</param>
        /// <returns>True, if the given basic-value type represents a float.</returns>
        public static bool IsFloat(this BasicValueType value)
        {
            switch (value)
            {
                case BasicValueType.Float16:
                case BasicValueType.BFloat16:
                case BasicValueType.Float8E4M3:
                case BasicValueType.Float8E5M2:
                case BasicValueType.Float4E2M1:
                case BasicValueType.Float32:
                case BasicValueType.Float64:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Returns true if the given arithmetic basic value type represents a float.
        /// </summary>
        /// <param name="value">The arithmetic basic value type.</param>
        /// <returns>
        /// True, if the given arithmetic basic value represents a float.
        /// </returns>
        public static bool IsFloat(this ArithmeticBasicValueType value)
        {
            switch (value)
            {
                case ArithmeticBasicValueType.Float16:
                case ArithmeticBasicValueType.BFloat16:
                case ArithmeticBasicValueType.Float8E4M3:
                case ArithmeticBasicValueType.Float8E5M2:
                case ArithmeticBasicValueType.Float4E2M1:
                case ArithmeticBasicValueType.Float32:
                case ArithmeticBasicValueType.Float64:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Converts the given type into conversion target flags.
        /// </summary>
        /// <param name="type">The type to convert.</param>
        /// <returns>The required conversion flags.</returns>
        internal static ConvertFlags ToTargetUnsignedFlags(this Type type) =>
            type.IsUnsignedInt() ? ConvertFlags.TargetUnsigned : ConvertFlags.None;

        /// <summary>
        /// Applies the null-forgiving operator.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T AsNotNull<T>(this T? value)
            => value!;

        /// <summary>
        /// Applies the null-forgiving operator.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T AsNotNullCast<T>(this object? value)
            where T : class
            => (value as T).AsNotNull();

        /// <summary>
        /// Throws exception of the value is null.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static T ThrowIfNull<T>(this T? value)
            => value ?? throw new ArgumentNullException(nameof(value));
    }
}
