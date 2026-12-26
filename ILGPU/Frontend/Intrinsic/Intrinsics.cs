// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Intrinsics.cs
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
using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

// disable: max_line_length

namespace ILGPU.Frontend.Intrinsic
{
    enum IntrinsicType : int
    {
        Accelerator,
        Atomic,
        Compare,
        Convert,
        Grid,
        Group,
        Interop,
        Math,
        MemoryFence,
        SharedMemory,
        LocalMemory,
        View,
        Warp,
        Utility,
        Language,
    }

    /// <summary>
    /// Marks methods that are built in.
    /// </summary>
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
    abstract class IntrinsicAttribute : Attribute
    {
        /// <summary>
        /// Returns the type of this intrinsic attribute.
        /// </summary>
        public abstract IntrinsicType Type { get; }
    }

    /// <summary>
    /// Contains default ILGPU intrinsics.
    /// </summary>
    static partial class Intrinsics
    {
        #region Static Handler

        /// <summary>
        /// Represents a basic handler for compiler-specific device functions.
        /// </summary>
        private delegate Value DeviceFunctionHandler(ref InvocationContext context);

        /// <summary>
        /// Represents a basic handler for compiler-specific device functions.
        /// </summary>
        private delegate Value DeviceFunctionHandler<TIntrinsicAttribute>(
            ref InvocationContext context,
            TIntrinsicAttribute attribute)
            where TIntrinsicAttribute : IntrinsicAttribute;

        /// <summary>
        /// Stores function handlers.
        /// </summary>
        private static readonly Dictionary<Type, DeviceFunctionHandler> FunctionHandlers =
            new Dictionary<Type, DeviceFunctionHandler>()
            {
                { typeof(Activator), HandleActivator },
                { typeof(Debug), HandleDebugAndTrace },
                { typeof(Trace), HandleDebugAndTrace },
                { typeof(HostCheck), HandleDebugAndTrace },
                { typeof(RuntimeHelpers), HandleRuntimeHelper },
                { typeof(MemoryMarshal), HandleMemoryMarshal },
                { typeof(Unsafe), HandleUnsafe }
            };

        private static readonly DeviceFunctionHandler<IntrinsicAttribute>[]
            IntrinsicHandlers =
        {
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleAcceleratorOperation(
                    ref context,
                    attribute.AsNotNullCast<AcceleratorIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleAtomicOperation(
                    ref context,
                    attribute.AsNotNullCast<AtomicIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleCompareOperation(
                    ref context,
                    attribute.AsNotNullCast<CompareIntriniscAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleConvertOperation(
                    ref context,
                    attribute.AsNotNullCast<ConvertIntriniscAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleGridOperation(
                    ref context,
                    attribute.AsNotNullCast<GridIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleGroupOperation(
                    ref context,
                    attribute.AsNotNullCast<GroupIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleInterop(
                    ref context,
                    attribute.AsNotNullCast<InteropIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleMathOperation(
                    ref context,
                    attribute.AsNotNullCast<MathIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleMemoryBarrierOperation(
                    ref context,
                    attribute.AsNotNullCast<MemoryBarrierIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleSharedMemoryOperation(
                    ref context,
                    attribute.AsNotNullCast<SharedMemoryIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleLocalMemoryOperation(
                    ref context,
                    attribute.AsNotNullCast<LocalMemoryIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleViewOperation(
                    ref context,
                    attribute.AsNotNullCast<ViewIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleWarpOperation(
                    ref context,
                    attribute.AsNotNullCast<WarpIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleUtilityOperation(
                    ref context,
                    attribute.AsNotNullCast<UtilityIntrinsicAttribute>()),
            (ref InvocationContext context, IntrinsicAttribute attribute) =>
                HandleLanguageOperation(
                    ref context,
                    attribute.AsNotNullCast<LanguageIntrinsicAttribute>()),
        };

        #endregion

        #region Methods

        /// <summary>
        /// Tries to handle a specific invocation context. This method
        /// can generate custom code instead of the default method-invocation
        /// functionality.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <param name="result">The resulting value of the intrinsic call.</param>
        /// <returns>True, if this class could handle the call.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool HandleIntrinsic(
            ref InvocationContext context,
            out ValueReference result)
        {
            result = default;
            var method = context.Method;

            var intrinsic = method.GetCustomAttribute<IntrinsicAttribute>();
            if (intrinsic != null)
                result = IntrinsicHandlers[(int)intrinsic.Type](ref context, intrinsic);

            if (IsIntrinsicArrayType(method.DeclaringType.AsNotNull()))
            {
                result = HandleArrays(ref context);
                // All array operations will be handled by the ILGPU intrinsic handlers
                return true;
            }
            else if (FunctionHandlers.TryGetValue(
                method.DeclaringType.AsNotNull(),
                out DeviceFunctionHandler? handler))
            {
                result = handler(ref context);
            }

            return result.IsValid;
        }

        #endregion

        #region External

        /// <summary>
        /// Handles activator operations.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <returns>The resulting value.</returns>
        private static Value HandleActivator(ref InvocationContext context)
        {
            var location = context.Location;

            var genericArgs = context.GetMethodGenericArguments();
            if (context.Method.Name != nameof(Activator.CreateInstance) ||
                context.NumArguments != 0 ||
                genericArgs.Length != 1 ||
                !genericArgs[0].IsValueType)
            {
                throw context.Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedActivatorOperation,
                    context.Method.Name);
            }

            return context.Builder.CreateNull(
                location,
                context.Builder.CreateType(genericArgs[0]));
        }

        /// <summary>
        /// Handles debugging operations.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <returns>The resulting value.</returns>
        private static Value HandleDebugAndTrace(ref InvocationContext context)
        {
            var builder = context.Builder;
            var location = context.Location;

            // Every backend would remove it, but only behind the optimizer: up to there an
            // assertion is an access to memory that keeps all the values it checks.
            if (!context.Properties.EnableAssertions)
                return builder.CreateUndefined();

            return context.Method.Name switch
            {
                nameof(Debug.Assert) when context.NumArguments == 1 =>
                    builder.CreateDebugAssert(
                        location,
                        context[0],
                        builder.CreatePrimitiveValue(location, "Assert failed")),
                nameof(Debug.Assert) or nameof(HostCheck.AssertIndex) or
                nameof(HostCheck.AssertRange) or nameof(HostCheck.AssertOperation)
                    when context.NumArguments == 2 =>
                    builder.CreateDebugAssert(location, context[0], context[1]),
                nameof(Debug.Fail) when context.NumArguments == 1 =>
                    builder.CreateDebugAssert(
                        location,
                        builder.CreatePrimitiveValue(location, false),
                        context[0]),
                _ => throw location.GetNotSupportedException(
                    ErrorMessages.NotSupportedIntrinsic,
                    context.Method.Name),
            };
        }

        /// <summary>
        /// Handles runtime operations.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <returns>The resulting value.</returns>
        private static Value HandleRuntimeHelper(ref InvocationContext context)
        {
            switch (context.Method.Name)
            {
                case nameof(RuntimeHelpers.InitializeArray):
                    InitializeArray(ref context);
                    return context.Builder.CreateUndefined();
                case nameof(RuntimeHelpers.CreateSpan):
                    return context.CodeGenerator.CreateConstantSpan(
                        context[0]
                            .ResolveAs<HandleValue>()
                            .AsNotNull()
                            .GetHandle<FieldInfo>(),
                        context.Method.GetReturnType());
            }
            throw context.Location.GetNotSupportedException(
                ErrorMessages.NotSupportedIntrinsic, context.Method.Name);
        }

        /// <summary>
        /// Initializes arrays.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        private static void InitializeArray(ref InvocationContext context)
        {
            var builder = context.Builder;
            var location = context.Location;

            // Resolve the array data
            var handle = context[1].ResolveAs<HandleValue>().AsNotNull();
            var data = ConstantData.Read(handle.GetHandle<FieldInfo>());

            // Convert unsafe data into target chunks and emit
            // appropriate store instructions
            Value array = context[0];
            var arrayType = array.Type.As<ArrayType>(location);
            var elementType = arrayType.ElementType.LoadManagedType();
            // The elements of an array with several dimensions follow each other: the last
            // index is the one that changes first
            var lengths = new int[arrayType.NumDimensions];
            for (int d = 1; d < lengths.Length; ++d)
            {
                lengths[d] =
                    array is NewArray newArray &&
                    newArray[d].Resolve() is PrimitiveValue length
                    ? length.Int32Value
                    : throw location.GetNotSupportedException(
                        ErrorMessages.NotSupportedIntrinsic,
                        nameof(RuntimeHelpers.InitializeArray));
            }

            // Convert values to IR values
            int elementSize = ConstantData.GetElementSize(location, elementType);
            for (int i = 0, e = data.Length / elementSize; i < e; ++i)
            {
                // Convert element to IR value
                var irValue = ConstantData.CreateElement(
                    builder,
                    location,
                    data,
                    i,
                    elementType);

                // Store element
                var indices = new int[lengths.Length];
                int position = i;
                for (int d = lengths.Length - 1; d > 0; --d)
                {
                    indices[d] = position % lengths[d];
                    position /= lengths[d];
                }
                indices[0] = position;
                var addressBuilder =
                    builder.CreateLoadArrayElementAddress(location, array);
                foreach (int index in indices)
                    addressBuilder.Add(builder.CreatePrimitiveValue(location, index));
                builder.CreateStore(location, addressBuilder.Seal(), irValue);
            }
        }

        /// <summary>
        /// Handles the functions that create spans and take them apart.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <returns>The resulting value.</returns>
        private static Value HandleMemoryMarshal(ref InvocationContext context)
        {
            switch (context.Method.Name)
            {
                case nameof(MemoryMarshal.CreateSpan):
                case nameof(MemoryMarshal.CreateReadOnlySpan):
                    return context.CodeGenerator.CreateSpan(
                        context.Method.GetReturnType(),
                        context[0],
                        context[1]);
                case nameof(MemoryMarshal.GetReference):
                    return context.Builder.CreateGetField(
                        context.Location,
                        context[0],
                        new FieldSpan(0, 1));
                case nameof(MemoryMarshal.GetArrayDataReference)
                    when context.Method.IsGenericMethod:
                    var address = context.Builder.CreateLoadArrayElementAddress(
                        context.Location,
                        context[0]);
                    address.Add(context.Builder.CreatePrimitiveValue(
                        context.Location,
                        0));
                    return address.Seal();
            }
            throw context.Location.GetNotSupportedException(
                ErrorMessages.NotSupportedIntrinsic, context.Method.Name);
        }

        /// <summary>
        /// Handles unsafe runtime operations.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <returns>The resulting value.</returns>
        private static Value HandleUnsafe(ref InvocationContext context)
        {
            switch (context.Method.Name)
            {
                case nameof(Unsafe.As):
                case nameof(Unsafe.AsRef):
                    return ConvertUnsafeAs(ref context);
                case nameof(Unsafe.SizeOf):
                    return context.Builder.CreateSizeOf(
                        context.Location,
                        context.Builder.CreateType(
                            context.Method.GetGenericArguments()[0]));
                case nameof(Unsafe.AsPointer):
                    return ConvertUnsafeAsPointer(ref context);
                case nameof(Unsafe.BitCast):
                    return ConvertUnsafeBitCast(ref context);
                case nameof(Unsafe.Add):
                    return ConvertUnsafeAdd(ref context, false);
                case nameof(Unsafe.Subtract):
                    return ConvertUnsafeAdd(ref context, true);
                case nameof(Unsafe.AddByteOffset):
                    return PointerArithmetic.Move(
                        context.Builder,
                        context.Location,
                        context[0],
                        context[1],
                        false);
                case nameof(Unsafe.SubtractByteOffset):
                    return PointerArithmetic.Move(
                        context.Builder,
                        context.Location,
                        context[0],
                        context[1],
                        true);
                case nameof(Unsafe.ByteOffset):
                    return PointerArithmetic.TryCreate(
                        context.Builder,
                        context.Location,
                        context[1],
                        context[0],
                        BinaryArithmeticKind.Sub,
                        ArithmeticFlags.None)!;
                case nameof(Unsafe.AreSame):
                    return CompareAddresses(ref context, CompareKind.Equal);
                case nameof(Unsafe.IsAddressLessThan):
                    return CompareAddresses(ref context, CompareKind.LessThan);
                case nameof(Unsafe.IsAddressLessThanOrEqualTo):
                    return CompareAddresses(ref context, CompareKind.LessEqual);
                case nameof(Unsafe.IsAddressGreaterThan):
                    return CompareAddresses(ref context, CompareKind.GreaterThan);
                case nameof(Unsafe.IsAddressGreaterThanOrEqualTo):
                    return CompareAddresses(ref context, CompareKind.GreaterEqual);
                case nameof(Unsafe.NullRef):
                    return context.Builder.CreateNull(
                        context.Location,
                        context.Builder.CreatePointerType(
                            context.Builder.CreateType(
                                context.Method.GetGenericArguments()[0]),
                            MemoryAddressSpace.Generic));
                case nameof(Unsafe.IsNullRef):
                    return context.Builder.CreateCompare(
                        context.Location,
                        PointerArithmetic.ToInt64(
                            context.Builder,
                            context.Location,
                            context[0]),
                        context.Builder.CreatePrimitiveValue(context.Location, 0L),
                        CompareKind.Equal);
            }
            throw context.Location.GetNotSupportedException(
                ErrorMessages.NotSupportedIntrinsic, context.Method.Name);
        }

        /// <summary>
        /// Compares the addresses of two references.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <param name="kind">The comparison.</param>
        /// <returns>The resulting value.</returns>
        private static Value CompareAddresses(
            ref InvocationContext context,
            CompareKind kind) =>
            context.Builder.CreateCompare(
                context.Location,
                PointerArithmetic.ToInt64(
                    context.Builder,
                    context.Location,
                    context[0]),
                PointerArithmetic.ToInt64(
                    context.Builder,
                    context.Location,
                    context[1]),
                kind,
                CompareFlags.UnsignedOrUnordered);

        /// <summary>
        /// <c>Unsafe.AsPointer(ref T)</c>: the address the reference holds, as a 64-bit integer (a <see cref="PointerAsIntCast"/>). Use it as
        /// <c>(ulong)Unsafe.AsPointer(ref x)</c>. On CUDA it is the pointer's own register: for an element of a <c>SharedMemory</c> allocation, a
        /// shared-state-space address, the operand inline PTX that addresses shared memory takes (<c>ldmatrix</c>, <c>cp.async</c>'s destination,
        /// <c>ld.shared</c>); for a global view element, the view's (global) address. Added 2026-11-05 for the tensor-core GEMMs. Other backends
        /// have no flat addresses to hand out: there the value is backend-defined and must not be used.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        private static Value ConvertUnsafeAsPointer(ref InvocationContext context)
        {
            var location = context.Location;
            var source = context[0];
            if (!source.Type.IsPointerType)
                throw location.GetNotSupportedException(ErrorMessages.NotSupportedIntrinsic, context.Method.Name);
            return context.Builder.CreatePointerAsIntCast(location, source, BasicValueType.Int64);
        }

        /// <summary>
        /// Converts <c>Unsafe.BitCast</c> between numbers. The functions of
        /// <see cref="BitConverter"/> and many of <see cref="float"/> and
        /// <see cref="MathF"/> are made of it.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        private static Value ConvertUnsafeBitCast(ref InvocationContext context)
        {
            var location = context.Location;
            Value value = context[0];
            var target = context.Method.GetReturnType().GetBasicValueType();
            if (value.Type is PrimitiveType primitiveType)
            {
                var source = primitiveType.BasicValueType;
                if (source.IsFloat() && target.IsInt())
                    value = context.Builder.CreateFloatAsIntCast(location, value);
                else if (source.IsInt() && target.IsFloat() && source != BasicValueType.Int8)
                    value = context.Builder.CreateIntAsFloatCast(location, value);
                if (value.BasicValueType == target)
                    return value;
            }
            throw location.GetNotSupportedException(
                ErrorMessages.NotSupportedIntrinsic, context.Method.ToString()!);
        }

        /// <summary>
        /// Converts <c>Unsafe.Add</c> and <c>Unsafe.Subtract</c>, which move a reference (or
        /// a <c>void*</c>) by elements.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <param name="backwards">True, to move backwards.</param>
        private static Value ConvertUnsafeAdd(
            ref InvocationContext context,
            bool backwards)
        {
            var builder = context.Builder;
            var location = context.Location;
            Value source = context[0];
            var elementType = builder.CreateType(
                context.Method.GetGenericArguments()[0]);
            var moved = PointerArithmetic.MoveByElements(
                builder,
                location,
                builder.CreatePointerCast(location, source, elementType),
                context[1],
                backwards);
            return builder.CreatePointerCast(
                location,
                moved,
                source.Type.As<PointerType>(location).ElementType);
        }

        /// <summary>
        /// Converts basic reinterpret casts.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        private static Value ConvertUnsafeAs(ref InvocationContext context)
        {
            var codeGenerator = context.CodeGenerator;
            var location = context.Location;
            var sourceValue = context[0];
            var methodReturnType = context.TypeContext.CreateType(
                context.Method.GetReturnType()).As<PointerType>(location);

            return sourceValue.Type == methodReturnType || methodReturnType.IsRootType
                ? sourceValue.Resolve()
                : codeGenerator.CreateConversion(
                    sourceValue,
                    methodReturnType,
                    ConvertFlags.None);
        }

        #endregion
    }
}
