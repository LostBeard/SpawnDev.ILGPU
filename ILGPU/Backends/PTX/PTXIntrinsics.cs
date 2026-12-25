// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: PTXIntrinsics.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.AtomicOperations;
using ILGPU.IR.Intrinsics;
using ILGPU.IR.Values;
using ILGPU.Runtime.Cuda;
using ILGPU.Util;
using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Diagnostics.CodeAnalysis;

namespace ILGPU.Backends.PTX
{
    /// <summary>
    /// Implements and initializes PTX intrinsics.
    /// </summary>
    // Suppressed on the type rather than the static constructor: that constructor is
    // generated from the field initializers below, so there is no declaration to
    // attribute without adding an explicit cctor and dropping beforefieldinit.
    [UnconditionalSuppressMessage("Trimming", "IL2111",
        Justification = TrimmingAnnotations.SelfRegistrar)]
    static partial class PTXIntrinsics
    {
        #region Specializers

        /// <summary>
        /// The PTXIntrinsics type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
        private static readonly Type PTXIntrinsicsType = typeof(PTXIntrinsics);

        /// <summary>
        /// The Half implementation type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
        private static readonly Type HalfType = typeof(HalfExtensions);

        /// <summary>
        /// Creates a new PTX intrinsic.
        /// </summary>
        /// <param name="name">The name of the intrinsic.</param>
        /// <param name="mode">The implementation mode.</param>
        /// <param name="minArchitecture">The minimum architecture.</param>
        /// <param name="maxArchitecture">The maximum architecture.</param>
        /// <returns>The created intrinsic.</returns>
        private static PTXIntrinsic CreateIntrinsic(
            string name,
            IntrinsicImplementationMode mode,
            CudaArchitecture? minArchitecture,
            CudaArchitecture maxArchitecture) =>
            new PTXIntrinsic(
                PTXIntrinsicsType,
                name,
                mode,
                minArchitecture,
                maxArchitecture);

        /// <summary>
        /// Creates a new PTX intrinsic.
        /// </summary>
        /// <param name="name">The name of the intrinsic.</param>
        /// <param name="mode">The implementation mode.</param>
        /// <returns>The created intrinsic.</returns>
        private static PTXIntrinsic CreateIntrinsic(
            string name,
            IntrinsicImplementationMode mode) =>
            new PTXIntrinsic(PTXIntrinsicsType, name, mode);

        /// <summary>
        /// Creates a new FP16 intrinsic.
        /// </summary>
        /// <param name="name">The name of the intrinsic.</param>
        /// <param name="maxArchitecture">The maximum PTX architecture.</param>
        /// <returns>The created intrinsic.</returns>
        private static PTXIntrinsic CreateFP16Intrinsic(
            string name,
            CudaArchitecture? maxArchitecture) =>
            maxArchitecture.HasValue
            ? new PTXIntrinsic(
                HalfType,
                name,
                IntrinsicImplementationMode.Redirect,
                null,
                maxArchitecture.Value)
            : new PTXIntrinsic(HalfType, name, IntrinsicImplementationMode.Redirect);

        /// <summary>
        /// Creates a PTX intrinsic for the given math function.
        /// </summary>
        /// <param name="name">The intrinsic name.</param>
        /// <param name="types">The parameter types.</param>
        /// <returns>The resolved intrinsic representation.</returns>
        private static PTXIntrinsic CreateLibDeviceMathIntrinsic(
            string name,
            params Type[] types)
        {
            var targetMethod = typeof(LibDevice).GetMethod(
                name,
                BindingFlags.Public | BindingFlags.Static,
                null,
                types,
                null)
                .ThrowIfNull();
            return new PTXIntrinsic(
                targetMethod,
                IntrinsicImplementationMode.Redirect,
                libDeviceRequired: true);
        }

        /// <summary>
        /// Creates a PTX intrinsic for the given math function.
        /// </summary>
        /// <param name="baseType">The source type containing the intrinsic.</param>
        /// <param name="name">The intrinsic name.</param>
        /// <param name="types">The parameter types.</param>
        /// <returns>The resolved intrinsic representation.</returns>
        private static PTXIntrinsic CreateMathIntrinsic(
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type baseType,
            string name,
            params Type[] types)
        {
            var targetMethod = baseType.GetMethod(
                name,
                BindingFlags.Public | BindingFlags.Static,
                null,
                types,
                null)
                .ThrowIfNull();
            return new PTXIntrinsic(targetMethod, IntrinsicImplementationMode.Redirect);
        }

        /// <summary>
        /// Registers all PTX intrinsics with the given manager.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        public static void Register(IntrinsicImplementationManager manager)
        {
            RegisterAtomics(manager);
            RegisterBroadcasts(manager);
            RegisterWarpShuffles(manager);
            RegisterFP16(manager);
            RegisterBitFunctions(manager);
            RegisterMathFunctions(manager);
            RegisterAccurateMath(manager);
            RegisterPackedDot(manager);
        }

        /// <summary>
        /// Registers <see cref="PTXAccurateMath"/> and <see cref="IntrinsicMath.Accurate"/>
        /// for when LibDevice is NOT loaded (with it, LibDevice's own functions apply).
        /// Without them a machine with the NVIDIA driver but not the CUDA toolkit got
        /// lg2.approx / sin.approx / cos.approx (no range reduction: Log2(0.99999994f)
        /// 23,947,836 ulp off, sin(-1994.874f) 2.7e-4 off), and with ILGPU.Algorithms the
        /// CORDIC loops (double Log2(1) = -5.4e-16; a kernel calling every function did not
        /// finish compiling in 20 minutes). ILGPU 5.4.75 gate, NV1080, 2026-12-13.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        private static void RegisterAccurateMath(IntrinsicImplementationManager manager)
        {
            RegisterAccurate(manager, UnaryArithmeticKind.ExpF, typeof(PTXAccurateMath), nameof(PTXAccurateMath.Exp), typeof(float));
            RegisterAccurate(manager, UnaryArithmeticKind.ExpF, typeof(IntrinsicMath.Accurate), nameof(IntrinsicMath.Accurate.Exp), typeof(double));
            RegisterAccurate(manager, UnaryArithmeticKind.Exp2F, typeof(IntrinsicMath.Accurate), nameof(IntrinsicMath.Accurate.Exp2), typeof(double));
            var accurate = typeof(IntrinsicMath.Accurate);
            foreach (var type in new[] { typeof(float), typeof(double) })
            {
                RegisterAccurate(manager, UnaryArithmeticKind.LogF, accurate, nameof(IntrinsicMath.Accurate.Log), type);
                RegisterAccurate(manager, UnaryArithmeticKind.Log2F, accurate, nameof(IntrinsicMath.Accurate.Log2), type);
                RegisterAccurate(manager, UnaryArithmeticKind.Log10F, accurate, nameof(IntrinsicMath.Accurate.Log10), type);
                RegisterAccurate(manager, UnaryArithmeticKind.SinF, accurate, nameof(IntrinsicMath.Accurate.Sin), type);
                RegisterAccurate(manager, UnaryArithmeticKind.CosF, accurate, nameof(IntrinsicMath.Accurate.Cos), type);
                RegisterAccurate(manager, UnaryArithmeticKind.TanF, accurate, nameof(IntrinsicMath.Accurate.Tan), type);
                RegisterAccurate(manager, UnaryArithmeticKind.AsinF, accurate, nameof(IntrinsicMath.Accurate.Asin), type);
                RegisterAccurate(manager, UnaryArithmeticKind.AcosF, accurate, nameof(IntrinsicMath.Accurate.Acos), type);
                RegisterAccurate(manager, UnaryArithmeticKind.AtanF, accurate, nameof(IntrinsicMath.Accurate.Atan), type);
                RegisterAccurate(manager, UnaryArithmeticKind.SinhF, accurate, nameof(IntrinsicMath.Accurate.Sinh), type);
                RegisterAccurate(manager, UnaryArithmeticKind.CoshF, accurate, nameof(IntrinsicMath.Accurate.Cosh), type);
                RegisterAccurate(manager, UnaryArithmeticKind.TanhF, accurate, nameof(IntrinsicMath.Accurate.Tanh), type);
                RegisterAccurateBinary(manager, BinaryArithmeticKind.PowF, nameof(IntrinsicMath.Accurate.Pow), type);
                RegisterAccurateBinary(manager, BinaryArithmeticKind.Atan2F, nameof(IntrinsicMath.Accurate.Atan2), type);
            }
        }

        /// <summary>
        /// Registers one accurate two-argument implementation for when LibDevice is not loaded.
        /// </summary>
        private static void RegisterAccurateBinary(
            IntrinsicImplementationManager manager,
            BinaryArithmeticKind kind,
            string name,
            Type valueType) =>
            manager.RegisterBinaryArithmetic(
                kind,
                valueType == typeof(float) ? BasicValueType.Float32 : BasicValueType.Float64,
                new PTXIntrinsic(
                    typeof(IntrinsicMath.Accurate).GetMethod(
                        name,
                        BindingFlags.Public | BindingFlags.Static,
                        null,
                        new[] { valueType, valueType },
                        null).ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect,
                    libDeviceRequired: false));

        /// <summary>
        /// Registers one accurate implementation for when LibDevice is not loaded.
        /// </summary>
        private static void RegisterAccurate(
            IntrinsicImplementationManager manager,
            UnaryArithmeticKind kind,
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type type,
            string name,
            Type valueType) =>
            manager.RegisterUnaryArithmetic(
                kind,
                valueType == typeof(float) ? BasicValueType.Float32 : BasicValueType.Float64,
                new PTXIntrinsic(
                    type.GetMethod(
                        name,
                        BindingFlags.Public | BindingFlags.Static,
                        null,
                        new[] { valueType },
                        null).ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect,
                    libDeviceRequired: false));

        #endregion

        #region Atomics

        /// <summary>
        /// Registers all atomic intrinsics with the given manager.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        private static void RegisterAtomics(IntrinsicImplementationManager manager)
        {
            manager.RegisterGenericAtomic(
                AtomicKind.Min,
                BasicValueType.Float32,
                CreateIntrinsic(
                    nameof(AtomicMinF32),
                    IntrinsicImplementationMode.Redirect));
            manager.RegisterGenericAtomic(
                AtomicKind.Max,
                BasicValueType.Float32,
                CreateIntrinsic(
                    nameof(AtomicMaxF32),
                    IntrinsicImplementationMode.Redirect));

            manager.RegisterGenericAtomic(
                AtomicKind.Min,
                BasicValueType.Float64,
                CreateIntrinsic(
                    nameof(AtomicMinF64),
                    IntrinsicImplementationMode.Redirect));
            manager.RegisterGenericAtomic(
                AtomicKind.Max,
                BasicValueType.Float64,
                CreateIntrinsic(
                    nameof(AtomicMaxF64),
                    IntrinsicImplementationMode.Redirect));

            manager.RegisterGenericAtomic(
                AtomicKind.Add,
                BasicValueType.Float64,
                CreateIntrinsic(
                    nameof(AtomicAddF64),
                    IntrinsicImplementationMode.Redirect,
                    null,
                    CudaArchitecture.SM_60));
        }

        /// <summary>
        /// Represents an atomic min operation in software.
        /// </summary>
        private readonly struct MinFloat : IAtomicOperation<float>
        {
            public float Operation(float current, float value) =>
                IntrinsicMath.Min(current, value);
        }

        /// <summary>
        /// A software implementation for atomic max on 32-bit floats.
        /// </summary>
        /// <param name="target">The target address.</param>
        /// <param name="value">The value to add.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float AtomicMinF32(ref float target, float value) =>
            Atomic.MakeAtomic(
                ref target,
                value,
                new MinFloat(),
                new CompareExchangeFloat());

        /// <summary>
        /// Represents an atomic max operation in software.
        /// </summary>
        private readonly struct MaxFloat : IAtomicOperation<float>
        {
            public float Operation(float current, float value) =>
                IntrinsicMath.Max(current, value);
        }

        /// <summary>
        /// A software implementation for atomic max on 32-bit floats.
        /// </summary>
        /// <param name="target">The target address.</param>
        /// <param name="value">The value to add.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float AtomicMaxF32(ref float target, float value) =>
            Atomic.MakeAtomic(
                ref target,
                value,
                new MaxFloat(),
                new CompareExchangeFloat());

        /// <summary>
        /// Represents an atomic min operation in software.
        /// </summary>
        private readonly struct MinDouble : IAtomicOperation<double>
        {
            public double Operation(double current, double value) =>
                IntrinsicMath.Min(current, value);
        }

        /// <summary>
        /// A software implementation for atomic max on 64-bit floats.
        /// </summary>
        /// <param name="target">The target address.</param>
        /// <param name="value">The value to add.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double AtomicMinF64(ref double target, double value) =>
            Atomic.MakeAtomic(
                ref target,
                value,
                new MinDouble(),
                new CompareExchangeDouble());

        /// <summary>
        /// Represents an atomic max operation in software.
        /// </summary>
        private readonly struct MaxDouble : IAtomicOperation<double>
        {
            public double Operation(double current, double value) =>
                IntrinsicMath.Max(current, value);
        }

        /// <summary>
        /// A software implementation for atomic max on 64-bit floats.
        /// </summary>
        /// <param name="target">The target address.</param>
        /// <param name="value">The value to add.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double AtomicMaxF64(ref double target, double value) =>
            Atomic.MakeAtomic(
                ref target,
                value,
                new MaxDouble(),
                new CompareExchangeDouble());

        /// <summary>
        /// Represents an atomic compare-exchange operation of type double.
        /// </summary>
        private readonly struct AddDouble : IAtomicOperation<double>
        {
            public double Operation(double current, double value) => current + value;
        }

        /// <summary>
        /// A software implementation for atomic adds on 64-bit floats.
        /// </summary>
        /// <param name="target">The target address.</param>
        /// <param name="value">The value to add.</param>
        private static double AtomicAddF64(ref double target, double value) =>
            Atomic.MakeAtomic(
                ref target,
                value,
                new AddDouble(),
                new CompareExchangeDouble());

        #endregion

        #region Broadcasts

        /// <summary>
        /// Registers all broadcast intrinsics with the given manager.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        private static void RegisterBroadcasts(
            IntrinsicImplementationManager manager)
        {
            manager.RegisterBroadcast(
                BroadcastKind.GroupLevel,
                CreateIntrinsic(
                    nameof(GroupBroadcast),
                    IntrinsicImplementationMode.Redirect));
            manager.RegisterBroadcast(
                BroadcastKind.WarpLevel,
                CreateIntrinsic(
                    nameof(WarpBroadcast),
                    IntrinsicImplementationMode.Redirect));
        }

        /// <summary>
        /// Implements a single group-broadcast operation.
        /// </summary>
        /// <typeparam name="T">The type to broadcast.</typeparam>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T GroupBroadcast<T>(T value, int groupIndex)
            where T : unmanaged
        {
            ref var sharedMemory = ref SharedMemory.Allocate<T>();
            if (Group.LinearIndex == groupIndex)
                sharedMemory = value;
            Group.Barrier();

            // Do not reuse the slot (in a loop) before every thread has read it
            var result = sharedMemory;
            Group.Barrier();
            return result;
        }

        /// <summary>
        /// Wraps a single warp-broadcast operation.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T WarpBroadcast<T>(T value, int laneIndex)
            where T : unmanaged =>
            Warp.Shuffle(value, laneIndex);

        #endregion

        #region Bit Functions

        /// <summary>
        /// Registers all unary bit intrinsics with the given manager.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        private static void RegisterBitFunctions(
            IntrinsicImplementationManager manager)
        {
            manager.RegisterUnaryArithmetic(
                UnaryArithmeticKind.CTZ,
                BasicValueType.Int32,
                CreateIntrinsic(
                    nameof(TrailingZeroCountI32),
                    IntrinsicImplementationMode.Redirect));
            manager.RegisterUnaryArithmetic(
                UnaryArithmeticKind.CTZ,
                BasicValueType.Int64,
                CreateIntrinsic(
                    nameof(TrailingZeroCountI64),
                    IntrinsicImplementationMode.Redirect));
        }

        /// <summary>
        /// Wraps a CTZ operations.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int TrailingZeroCountI32(int value) =>
            IntrinsicMath.BitOperations.TrailingZeroCount(value);

        /// <summary>
        /// Wraps a CTZ operations.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int TrailingZeroCountI64(long value) =>
            IntrinsicMath.BitOperations.TrailingZeroCount(value);

        #endregion

        #region Packed Dot

        /// <summary>
        /// Registers the packed 8-bit dot products: one dp4a on sm_61+, the managed
        /// four-term form (same bits) below. The later registration wins where it can
        /// handle the backend, so dp4a is registered after the fallback.
        /// </summary>
        /// <param name="manager">The target implementation manager.</param>
        private static void RegisterPackedDot(IntrinsicImplementationManager manager)
        {
            const BindingFlags flags = BindingFlags.NonPublic | BindingFlags.Static;
            manager.RegisterMethod(
                typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4I8Packed))
                    .ThrowIfNull(),
                new PTXIntrinsic(
                    typeof(IntrinsicMath).GetMethod(
                        nameof(IntrinsicMath.Dot4I8PackedSoftware)).ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect));
            manager.RegisterMethod(
                typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4U8Packed))
                    .ThrowIfNull(),
                new PTXIntrinsic(
                    typeof(IntrinsicMath).GetMethod(
                        nameof(IntrinsicMath.Dot4U8PackedSoftware)).ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect));
            IntrinsicMath.Accurate.RegisterKeepIdentity(
                manager,
                target => new PTXIntrinsic(target, IntrinsicImplementationMode.Redirect));
            manager.RegisterMethod(
                typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4I8Packed))
                    .ThrowIfNull(),
                new PTXIntrinsic(
                    typeof(PTXIntrinsics).GetMethod(nameof(Dot4I8PackedPtx), flags)
                        .ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect,
                    CudaArchitecture.SM_61));
            manager.RegisterMethod(
                typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4U8Packed))
                    .ThrowIfNull(),
                new PTXIntrinsic(
                    typeof(PTXIntrinsics).GetMethod(nameof(Dot4U8PackedPtx), flags)
                        .ThrowIfNull(),
                    IntrinsicImplementationMode.Redirect,
                    CudaArchitecture.SM_61));
        }

        /// <summary>
        /// <see cref="IntrinsicMath.Dot4I8Packed(uint, uint, int)"/> as one dp4a.
        /// </summary>
        private static int Dot4I8PackedPtx(uint a, uint b, int acc)
        {
            CudaAsm.Emit("dp4a.s32.s32 %0, %1, %2, %3;", out int result, a, b, acc);
            return result;
        }

        /// <summary>
        /// <see cref="IntrinsicMath.Dot4U8Packed(uint, uint, uint)"/> as one dp4a.
        /// </summary>
        private static uint Dot4U8PackedPtx(uint a, uint b, uint acc)
        {
            CudaAsm.Emit("dp4a.u32.u32 %0, %1, %2, %3;", out uint result, a, b, acc);
            return result;
        }

        #endregion
    }
}
