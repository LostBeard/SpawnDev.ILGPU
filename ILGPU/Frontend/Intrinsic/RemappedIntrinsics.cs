// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: RemappedIntrinsics.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.CompilerServices;
using ILGPU.Util;

namespace ILGPU.Frontend.Intrinsic
{
    /// <summary>
    /// Contains default remapped ILGPU intrinsics.
    /// </summary>
    public static partial class RemappedIntrinsics
    {
        #region Static Handler

        /// <summary>
        /// The global <see cref="IntrinsicMath"/> type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
        public static readonly Type MathType = typeof(IntrinsicMath);

        /// <summary>
        /// The global <see cref="IntrinsicMath.CPUOnly"/> type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
        public static readonly Type CPUMathType = typeof(IntrinsicMath.CPUOnly);

        /// <summary>
        /// Represents a basic remapper for compiler-specific device functions.
        /// </summary>
        public delegate void DeviceFunctionRemapper(ref InvocationContext context);

        /// <summary>
        /// Stores function remappers.
        /// </summary>
        private static readonly Dictionary<MethodBase, DeviceFunctionRemapper>
            FunctionRemappers =
            new Dictionary<MethodBase, DeviceFunctionRemapper>();

        // ------------------------------------------------------------------
        // TRIMMING (IL Linker / ILLink)
        //
        // Every remapping below is resolved by NAME at runtime via
        // Type.GetMethod. The trimmer cannot see those lookups, so without
        // these DynamicDependency roots it removes any overload the app never
        // calls statically and this cctor throws MissingMethodException on the
        // first Context.Create - e.g. System.Math.Clamp(double,double,double)
        // was the single casualty in a trimmed Blazor WASM publish while every
        // other Clamp overload happened to survive.
        //
        // DynamicDependency is used rather than an ILLink descriptor because
        // every target is nameable with typeof(): the compiler type-checks it,
        // it survives renames, and it does not hard-code BCL assembly names
        // (System.Private.CoreLib vs System.Runtime). It also satisfies the
        // trim analyzer, which never reads descriptors.
        //
        // Keep this list in sync with the Register* methods, including the
        // T4-generated ones in RemappedIntrinsics.Generated.cs.
        // ------------------------------------------------------------------

        // Sources: BCL types remapped to device intrinsics.
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(Math))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(MathF))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(float))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(double))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(sbyte))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(short))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(int))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(long))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(System.BitConverter))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(System.Numerics.BitOperations))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(System.Threading.Interlocked))]
        // Targets: the device-side replacements the sources are remapped onto.
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(IntrinsicMath))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(IntrinsicMath.CPUOnly))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(FloatRemainder))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicMethods, typeof(Atomic))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(BitConverter))]
        [DynamicDependency(
            DynamicallyAccessedMemberTypes.PublicMethods,
            typeof(Interlocked))]
        static RemappedIntrinsics()
        {
            AddRemapping(
                typeof(float),
                CPUMathType,
                nameof(float.IsNaN),
                typeof(float));
            AddRemapping(
                typeof(float),
                CPUMathType,
                nameof(float.IsInfinity),
                typeof(float));

            AddRemapping(
                typeof(double),
                CPUMathType,
                nameof(double.IsNaN),
                typeof(double));
            AddRemapping(
                typeof(double),
                CPUMathType,
                nameof(double.IsInfinity),
                typeof(double));

            AddRemapping(
                typeof(float),
                CPUMathType,
                nameof(float.IsFinite),
                typeof(float));

            AddRemapping(
                typeof(double),
                CPUMathType,
                nameof(double.IsFinite),
                typeof(double));

            RegisterMathRemappings();
            RegisterThrowingMathRemappings();
            RegisterEstimateRemappings();
            RegisterTruncateRemappings();
            RegisterBitConverterRemappings();
            // BitOperations methods may not exist in all runtimes (e.g., Blazor WebAssembly)
            try
            {
                RegisterBitOperationsRemappings();
            }
            catch (MissingMethodException)
            {
                // Silently ignore - BitOperations intrinsics won't be available
            }
            catch (TypeLoadException)
            {
                // Type may not exist in WASM runtime
            }
            RegisterCopySignRemappings();
            RegisterFusedMultiplyAddRemappings();
            RegisterInterlockedRemappings();
            // In the browser .NET's Interlocked.Read has no IL that could be compiled
            AddRemapping(
                typeof(System.Threading.Interlocked),
                typeof(Interlocked),
                nameof(Interlocked.Read),
                typeof(long).MakeByRefType());
            AddRemapping(
                typeof(System.Threading.Interlocked),
                typeof(Interlocked),
                nameof(Interlocked.Read),
                typeof(ulong).MakeByRefType());
        }

        #endregion

        #region Methods

        /// <summary>
        /// Registers a mapping for a function from a source type to a target type.
        /// </summary>
        /// <param name="sourceType">The source type.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="functionName">
        /// The name of the function in the scope of sourceType.
        /// </param>
        /// <param name="paramTypes">The parameter types of both functions.</param>
        public static void AddRemapping(
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type sourceType,
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type targetType,
            string functionName,
            params Type[] paramTypes) =>
            AddRemapping(
                sourceType,
                targetType,
                functionName,
                required: true,
                paramTypes);

        /// <summary>
        /// Registers a mapping for a function from a source type to a target type.
        /// </summary>
        /// <param name="sourceType">The source type.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="functionName">
        /// The name of the function in the scope of sourceType.
        /// </param>
        /// <param name="required">Indicates if the mapping is optional.</param>
        /// <param name="paramTypes">The parameter types of both functions.</param>
        private static void AddRemapping(
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type sourceType,
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type targetType,
            string functionName,
            bool required,
            params Type[] paramTypes)
        {
            var srcFunc = sourceType.GetMethod(
                functionName,
                BindingFlags.Public | BindingFlags.Static,
                null,
                paramTypes,
                null);
            if (srcFunc != null)
            {
                var dstFunc = targetType.GetMethod(
                    functionName,
                    BindingFlags.Public | BindingFlags.Static,
                    null,
                    paramTypes,
                    null);
                if (dstFunc != null)
                {
                    AddRemapping(
                        srcFunc,
                        (ref InvocationContext context) => context.Method = dstFunc);
                }
                else if (required)
                {
                    throw new MissingMethodException(targetType.FullName, functionName);
                }
            }
            else if (required)
            {
                throw new MissingMethodException(sourceType.FullName, functionName);
            }
        }

        /// <summary>
        /// Registers a global remapping for the given method object.
        /// </summary>
        /// <param name="methodInfo">The method to remap.</param>
        /// <param name="remapper">The remapping method.</param>
        /// <remarks>
        /// This method is not thread safe.
        /// </remarks>
        public static void AddRemapping(
            MethodInfo methodInfo,
            DeviceFunctionRemapper remapper)
        {
            if (methodInfo == null)
                throw new ArgumentNullException(nameof(methodInfo));
            FunctionRemappers[methodInfo] = remapper
                ?? throw new ArgumentNullException(nameof(remapper));
        }

        /// <summary>
        /// Tries to remap the given invocation context.
        /// </summary>
        /// <param name="context">The invocation context.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void RemapIntrinsic(ref InvocationContext context)
        {
            if (FunctionRemappers.TryGetValue(context.Method, out var remapper))
                remapper(ref context);
            else if (!SpanRemappings.Remap(ref context))
                NumericsRemappings.Remap(ref context);
        }

        #endregion

        #region BitConverter remappings

        /// <summary>
        /// Internal class to handle the signed/unsigned difference between functions
        /// of <see cref="System.BitConverter"/> and <see cref="Interop"/>.
        /// </summary>
        static class BitConverter
        {
            /// <summary cref="System.BitConverter.DoubleToInt64Bits(double)"/>
            public static long DoubleToInt64Bits(double value) =>
                (long)Interop.FloatAsInt(value);

            /// <summary cref="System.BitConverter.Int64BitsToDouble(long)"/>
            public static double Int64BitsToDouble(long value) =>
                Interop.IntAsFloat((ulong)value);

            /// <summary cref="System.BitConverter.SingleToInt32Bits(float)"/>
            public static int SingleToInt32Bits(float value) =>
                (int)Interop.FloatAsInt(value);

            /// <summary cref="System.BitConverter.Int32BitsToSingle(int)"/>
            public static float Int32BitsToSingle(int value) =>
                Interop.IntAsFloat((uint)value);
        }

        /// <summary>
        /// Registers intrinsics mappings for BitConverter functions.
        /// </summary>
        private static void RegisterBitConverterRemappings()
        {
            AddRemapping(
                typeof(System.BitConverter),
                typeof(BitConverter),
                nameof(System.BitConverter.DoubleToInt64Bits),
                typeof(double));
            AddRemapping(
                typeof(System.BitConverter),
                typeof(BitConverter),
                nameof(System.BitConverter.Int64BitsToDouble),
                typeof(long));

            AddRemapping(
                typeof(System.BitConverter),
                typeof(BitConverter),
                nameof(System.BitConverter.SingleToInt32Bits),
                typeof(float));
            AddRemapping(
                typeof(System.BitConverter),
                typeof(BitConverter),
                nameof(System.BitConverter.Int32BitsToSingle),
                typeof(int));
        }

        #endregion

        #region FusedMultiplyAdd remappings

        /// <summary>
        /// Math(F).FusedMultiplyAdd -> the MultiplyAdd intrinsic (PTX fma.rn, OpenCL fma,
        /// Velocity Vector*.FusedMultiplyAdd, CPU Math(F).FusedMultiplyAdd): rounds once, as
        /// .NET does. Before 5.4.18 these BCL calls had no device mapping on the IR backends.
        /// </summary>
        private static void RegisterFusedMultiplyAddRemappings()
        {
            AddRemapping(
                typeof(Math),
                CPUMathType,
                "FusedMultiplyAdd",
                typeof(double),
                typeof(double),
                typeof(double));
            AddRemapping(
                typeof(MathF),
                CPUMathType,
                "FusedMultiplyAdd",
                typeof(float),
                typeof(float),
                typeof(float));

            // float/double.MultiplyAddEstimate -> the MultiplyAddEstimate intrinsic: the hardware
            // fma where there is one (CUDA, OpenCL, WebGPU, Velocity), a * b + c on Wasm / WebGL.
            AddRemapping(
                typeof(float),
                CPUMathType,
                "MultiplyAddEstimate",
                typeof(float),
                typeof(float),
                typeof(float));
            AddRemapping(
                typeof(double),
                CPUMathType,
                "MultiplyAddEstimate",
                typeof(double),
                typeof(double),
                typeof(double));
        }

        #endregion

        #region CopySign remappings

        private static void RegisterCopySignRemappings()
        {
            AddRemapping(
                typeof(Math),
                MathType,
                "CopySign",
                typeof(double),
                typeof(double));
            AddRemapping(
                typeof(MathF),
                MathType,
                "CopySign",
                typeof(float),
                typeof(float));
        }

        #endregion

        #region Interlocked remappings

        /// <summary>
        /// Internal class to handle the differences between functions of
        /// <see cref="System.Threading.Interlocked"/> and <see cref="Atomic"/>.
        /// </summary>
        /// <remarks>
        /// Add, Increment and Decrement of Interlocked return the new value, Atomic.Add
        /// returns the old one. CompareExchange of Interlocked takes the new value before
        /// the one to compare with, Atomic takes them the other way round.
        /// </remarks>
        static class Interlocked
        {
            public static int Add(ref int value, int add) =>
                unchecked(Atomic.Add(ref value, add) + add);

            public static long Add(ref long value, long add) =>
                unchecked(Atomic.Add(ref value, add) + add);

            public static uint Add(ref uint value, uint add) =>
                unchecked(Atomic.Add(ref value, add) + add);

            public static ulong Add(ref ulong value, ulong add) =>
                unchecked(Atomic.Add(ref value, add) + add);

            public static int Increment(ref int value) => Add(ref value, 1);
            public static long Increment(ref long value) => Add(ref value, 1L);
            public static uint Increment(ref uint value) => Add(ref value, 1U);
            public static ulong Increment(ref ulong value) => Add(ref value, 1UL);

            public static int Decrement(ref int value) => Add(ref value, -1);
            public static long Decrement(ref long value) => Add(ref value, -1L);
            public static uint Decrement(ref uint value) =>
                Add(ref value, uint.MaxValue);
            public static ulong Decrement(ref ulong value) =>
                Add(ref value, ulong.MaxValue);

            public static long Read(ref long value) =>
                Atomic.CompareExchange(ref value, 0L, 0L);

            public static ulong Read(ref ulong value) =>
                Atomic.CompareExchange(ref value, 0UL, 0UL);

            public static int CompareExchange(
                ref int target,
                int value,
                int compare) =>
                Atomic.CompareExchange(ref target, compare, value);

            public static long CompareExchange(
                ref long target,
                long value,
                long compare) =>
                Atomic.CompareExchange(ref target, compare, value);

            public static uint CompareExchange(
                ref uint target,
                uint value,
                uint compare) =>
                Atomic.CompareExchange(ref target, compare, value);

            public static ulong CompareExchange(
                ref ulong target,
                ulong value,
                ulong compare) =>
                Atomic.CompareExchange(ref target, compare, value);

            public static float CompareExchange(
                ref float target,
                float value,
                float compare) =>
                Atomic.CompareExchange(ref target, compare, value);

            public static double CompareExchange(
                ref double target,
                double value,
                double compare) =>
                Atomic.CompareExchange(ref target, compare, value);
        }

        #endregion

        #region Truncate remappings

        /// <summary>
        /// Implementations of the truncate functions: System.Math.Truncate is an internal
        /// call (ModF) that no ILGPU operation covers, so a kernel that used it compiled to
        /// a function without a body (CUDA failed at PTX JIT, Velocity returned the input).
        /// Ceiling for negative values and floor otherwise gives the same results as the
        /// framework (-0.5 truncates to -0, NaN and infinities stay).
        /// </summary>
        static class Truncation
        {
            public static float Truncate(float value) =>
                value < 0.0f ? MathF.Ceiling(value) : MathF.Floor(value);

            public static double Truncate(double value) =>
                value < 0.0 ? Math.Ceiling(value) : Math.Floor(value);
        }

        /// <summary>
        /// Implementations of functions that the JIT compiler of .NET replaces by an
        /// instruction. Their own code calls itself (ReciprocalEstimate), or asks for the
        /// processor of the host (Log2, RoundUpToPowerOf2). Log2 of the signed types
        /// throws for negative numbers, which have no result here.
        /// </summary>
        static class JitFunctions
        {
            public static float ReciprocalEstimate(float x) => 1.0f / x;

            public static double ReciprocalEstimate(double d) => 1.0 / d;

            public static float ReciprocalSqrtEstimate(float x) => 1.0f / MathF.Sqrt(x);

            public static double ReciprocalSqrtEstimate(double d) => 1.0 / Math.Sqrt(d);

            public static int Log2(uint value) =>
                31 - System.Numerics.BitOperations.LeadingZeroCount(value | 1);

            public static int Log2(ulong value) =>
                63 - System.Numerics.BitOperations.LeadingZeroCount(value | 1);

            public static sbyte Log2(sbyte value) => (sbyte)Log2((uint)value);

            public static short Log2(short value) => (short)Log2((uint)value);

            public static int Log2(int value) => Log2((uint)value);

            public static long Log2(long value) => Log2((ulong)value);

            public static uint RoundUpToPowerOf2(uint value)
            {
                --value;
                value |= value >> 1;
                value |= value >> 2;
                value |= value >> 4;
                value |= value >> 8;
                value |= value >> 16;
                return value + 1;
            }

            public static ulong RoundUpToPowerOf2(ulong value)
            {
                --value;
                value |= value >> 1;
                value |= value >> 2;
                value |= value >> 4;
                value |= value >> 8;
                value |= value >> 16;
                value |= value >> 32;
                return value + 1;
            }
        }

        /// <summary>
        /// Registers the functions of <see cref="JitFunctions"/> for floats.
        /// </summary>
        private static void RegisterEstimateRemappings()
        {
            foreach (var name in new[] { "ReciprocalEstimate", "ReciprocalSqrtEstimate" })
            {
                AddRemapping(typeof(MathF), typeof(JitFunctions), name, typeof(float));
                AddRemapping(typeof(Math), typeof(JitFunctions), name, typeof(double));
            }
        }

        /// <summary>
        /// Registers functions whose .NET version throws an exception for some arguments
        /// (min > max, NaN, an overflow) or calls the runtime, so that it could not be
        /// compiled.
        /// </summary>
        private static void RegisterThrowingMathRemappings()
        {
            AddRemapping(
                typeof(float), MathType, "Clamp",
                typeof(float), typeof(float), typeof(float));
            AddRemapping(
                typeof(double), MathType, "Clamp",
                typeof(double), typeof(double), typeof(double));

            AddRemapping(typeof(MathF), MathType, "Sign", typeof(float));
            AddRemapping(typeof(Math), MathType, "Sign", typeof(float));
            AddRemapping(typeof(Math), MathType, "Sign", typeof(double));

            AddRemapping(
                typeof(sbyte), MathType, "CopySign", typeof(sbyte), typeof(sbyte));
            AddRemapping(
                typeof(short), MathType, "CopySign", typeof(short), typeof(short));
            AddRemapping(typeof(int), MathType, "CopySign", typeof(int), typeof(int));
            AddRemapping(typeof(long), MathType, "CopySign", typeof(long), typeof(long));

            AddRemapping(
                typeof(MathF), typeof(FloatRemainder), "IEEERemainder",
                typeof(float), typeof(float));
            AddRemapping(
                typeof(Math), typeof(FloatRemainder), "IEEERemainder",
                typeof(double), typeof(double));
        }

        private static void RegisterTruncateRemappings()
        {
            AddRemapping(typeof(MathF), typeof(Truncation), "Truncate", typeof(float));
            AddRemapping(typeof(Math), typeof(Truncation), "Truncate", typeof(double));
        }

        #endregion

        #region BitOperations remappings

        private static void RegisterBitOperationsRemappings()
        {
            var sourceType = typeof(System.Numerics.BitOperations);
            var targetType = typeof(IntrinsicMath);

            foreach (var name in new[] { "Log2", "RoundUpToPowerOf2" })
            {
                AddRemapping(sourceType, typeof(JitFunctions), name, typeof(uint));
                AddRemapping(sourceType, typeof(JitFunctions), name, typeof(ulong));
            }
            AddRemapping(typeof(sbyte), typeof(JitFunctions), "Log2", typeof(sbyte));
            AddRemapping(typeof(short), typeof(JitFunctions), "Log2", typeof(short));
            AddRemapping(typeof(int), typeof(JitFunctions), "Log2", typeof(int));
            AddRemapping(typeof(long), typeof(JitFunctions), "Log2", typeof(long));

            AddRemapping(
                sourceType,
                targetType,
                "LeadingZeroCount",
                typeof(uint));
            AddRemapping(
                sourceType,
                targetType,
                "LeadingZeroCount",
                typeof(ulong));

            AddRemapping(
                sourceType,
                targetType,
                "PopCount",
                typeof(uint));
            AddRemapping(
                sourceType,
                targetType,
                "PopCount",
                typeof(ulong));

            AddRemapping(
                sourceType,
                targetType,
                "TrailingZeroCount",
                typeof(int));
            AddRemapping(
                sourceType,
                targetType,
                "TrailingZeroCount",
                typeof(long));
            AddRemapping(
                sourceType,
                targetType,
                "TrailingZeroCount",
                typeof(uint));
            AddRemapping(
                sourceType,
                targetType,
                "TrailingZeroCount",
                typeof(ulong));
        }

        #endregion

    }
}
