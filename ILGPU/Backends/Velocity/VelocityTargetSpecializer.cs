// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2023-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityTargetSpecializer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System.Diagnostics.CodeAnalysis;
using ILGPU.Backends.IL;
using ILGPU.IR.Values;
using ILGPU.Runtime.Velocity;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;

namespace ILGPU.Backends.Velocity
{
    /// <summary>
    /// An abstract target specializer used to generated vectorized instructions.
    /// </summary>
    abstract class VelocityTargetSpecializer
    {
        #region Static

        internal static MethodInfo GetMethod<
            [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.NonPublicMethods)] T>(
            string name) =>
            typeof(T)
                .GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)
                .AsNotNull();

        private static readonly MethodInfo MemoryBarrierMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(MemoryBarrier));
        private static readonly MethodInfo GroupBarrierMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(GroupBarrierImpl));
        private static readonly MethodInfo GroupSumMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(GroupSumImpl));

        private static readonly MethodInfo GetDynamicSharedMemoryMethod =
            GetMethod<VelocityTargetSpecializer>(
                nameof(GetDynamicSharedMemoryImpl));
        private static readonly MethodInfo GetDynamicSharedMemoryLengthInBytesMethod =
            GetMethod<VelocityTargetSpecializer>(
                nameof(GetDynamicSharedMemoryLengthInBytesImpl));
        private static readonly MethodInfo GetSharedMemoryFromPoolMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(GetSharedMemoryFromPoolImpl));
        private static readonly MethodInfo GetLocalMemoryFromPoolMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(GetLocalMemoryFromPoolImpl));
        private static readonly MethodInfo DebuggerBreakMethod =
            GetMethod<VelocityTargetSpecializer>(nameof(DebuggerBreakImpl));

        /// <summary>
        /// Wrapper around an Interlocked memory barrier.
        /// </summary>
        internal static void MemoryBarrier() => Interlocked.MemoryBarrier();

        /// <summary>
        /// A group barrier: the warps of the group meet.
        /// </summary>
        internal static void GroupBarrierImpl(VelocityGroupExecutionContext context) =>
            context.Barrier();

        /// <summary>
        /// Sums a value over the warps of the group.
        /// </summary>
        internal static int GroupSumImpl(
            int value,
            VelocityGroupExecutionContext context) =>
            context.GroupSum(value);

        /// <summary>
        /// Wrapper around a group extension context.
        /// </summary>
        internal static int GetDynamicSharedMemoryLengthInBytesImpl<T>(
            VelocityGroupExecutionContext context)
            where T : unmanaged
        {
            int elementSize = Interop.SizeOf<T>();
            return context.DynamicSharedMemory.IntLength / elementSize;
        }

        /// <summary>
        /// Wrapper around a group extension context.
        /// </summary>
        internal static long GetDynamicSharedMemoryImpl(
            VelocityGroupExecutionContext context) =>
            context.DynamicSharedMemory.LoadEffectiveAddressAsPtr().ToInt64();

        /// <summary>
        /// Wrapper around a group extension context.
        /// </summary>
        internal static long GetSharedMemoryFromPoolImpl<T>(
            VelocityGroupExecutionContext context,
            int length)
            where T : unmanaged =>
            context.GetSharedMemoryFromPool<T>(length)
                .LoadEffectiveAddressAsPtr()
                .ToInt64();

        /// <summary>
        /// Wrapper around a group extension context.
        /// </summary>
        internal static long GetLocalMemoryFromPoolImpl(
            VelocityGroupExecutionContext context,
            int lengthInBytes) =>
            context.GetLocalMemoryFromPool(lengthInBytes)
                .LoadEffectiveAddressAsPtr()
                .ToInt64();

        /// <summary>
        /// Wrapper around a debugger command.
        /// </summary>
        internal static void DebuggerBreakImpl() => Debugger.Break();

        #endregion

        #region Instance

        protected VelocityTargetSpecializer(
            int warpSize,
            Type warpType32,
            Type warpType64)
        {
            WarpSize = warpSize;
            WarpType32 = warpType32;
            WarpType64 = warpType64;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the warp size associated with this target specializer.
        /// </summary>
        public int WarpSize { get; }

        /// <summary>
        /// Returns the type representing a current warp value instance operating on 32
        /// bit values.
        /// </summary>
        public Type WarpType32 { get; }

        /// <summary>
        /// Returns the type representing a current warp value instance operating on 64
        /// bit values.
        /// </summary>
        public Type WarpType64 { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Creates a new type generator using the runtime system provided.
        /// </summary>
        /// <param name="capabilityContext">
        /// The parent capabilities system to use.
        /// </param>
        /// <param name="runtimeSystem">The parent runtime system to use.</param>
        public abstract VelocityTypeGenerator CreateTypeGenerator(
            VelocityCapabilityContext capabilityContext,
            RuntimeSystem runtimeSystem);

        #endregion

        #region General

        public abstract void LoadLaneIndexVector32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void LoadLaneIndexVector64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void LoadWarpSizeVector32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void LoadWarpSizeVector64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Masks

        public abstract void PushAllLanesMask32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void PushNoLanesMask32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertMask32To64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertMask64To32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void IntersectMask32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void IntersectMask64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void UnifyMask32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void UnifyMask64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void NegateMask32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void NegateMask64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConditionalSelect32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConditionalSelect64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void CheckForAnyActiveLaneMask<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void CheckForNoActiveLaneMask<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void CheckForEqualMasks<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void GetNumberOfActiveLanes<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Scalar Values

        public abstract void LoadWarpSize32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void LoadWarpSize64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Takes the integer of the first lane out of a vector of 32-bit lanes.
        /// </summary>
        public abstract void FirstLane32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Takes the integer of the first lane out of a vector of 64-bit lanes.
        /// </summary>
        public abstract void FirstLane64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertBoolScalar<TILEmitter>(TILEmitter emitter, bool value)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertScalarTo32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertScalarTo64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Comparisons

        public abstract void Compare32<TILEmitter>(
            TILEmitter emitter,
            CompareKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void Compare64<TILEmitter>(
            TILEmitter emitter,
            CompareKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Conversions

        public abstract void ConvertSoftware32<TILEmitter>(
            TILEmitter emitter,
            ArithmeticBasicValueType sourceType,
            ArithmeticBasicValueType targetType)
            where TILEmitter : struct, IILEmitter;

        public abstract void ConvertSoftware64<TILEmitter>(
            TILEmitter emitter,
            ArithmeticBasicValueType sourceType,
            ArithmeticBasicValueType targetType)
            where TILEmitter : struct, IILEmitter;

        public abstract void Convert32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode source,
            VelocityWarpOperationMode target)
            where TILEmitter : struct, IILEmitter;

        public abstract void Convert64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode source,
            VelocityWarpOperationMode target)
            where TILEmitter : struct, IILEmitter;

        public abstract void Convert32To64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void Convert64To32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Arithmetics

        public abstract void UnaryOperation32<TILEmitter>(
            TILEmitter emitter,
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void UnaryOperation64<TILEmitter>(
            TILEmitter emitter,
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void BinaryOperation32<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void BinaryOperation64<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Shifts 32 bit lanes by the same constant, 0 to 31 (one instruction and 7 bytes of IL,
        /// where a vector of counts takes three and 24). False: there is no such shift, and
        /// nothing was emitted.
        /// </summary>
        public virtual bool TryShiftByConstant32<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode,
            int count)
            where TILEmitter : struct, IILEmitter =>
            false;

        // Operations on 32 bit floats that a kernel can have as calls of .NET's own vector
        // functions (the JIT makes an instruction of each, however large the kernel is).
        // They take their operands as floats: LoadedAsFloat32 after each one is loaded.

        public virtual bool HasDirectFloat32(BinaryArithmeticKind kind) => false;

        public virtual bool HasDirectFloat32(TernaryArithmeticKind kind) => false;

        public virtual bool HasDirectFloat32(CompareKind kind) => false;

        public virtual void LoadedAsFloat32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        public virtual void DirectFloat32<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        public virtual void DirectFloat32<TILEmitter>(
            TILEmitter emitter,
            TernaryArithmeticKind kind)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        public virtual void DirectFloat32<TILEmitter>(
            TILEmitter emitter,
            CompareKind kind)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        /// <summary>
        /// Computes the addresses of elements whose size is a power of two. On the stack are
        /// the base addresses (64 bit) and, above them, the indices (32 or 64 bit).
        /// </summary>
        public virtual void ElementAddress<TILEmitter>(
            TILEmitter emitter,
            int shift,
            bool is32BitIndex)
            where TILEmitter : struct, IILEmitter
        {
            if (is32BitIndex)
                Convert32To64(emitter, VelocityWarpOperationMode.I);
            if (shift > 0)
            {
                emitter.EmitConstant((long)shift);
                ConvertScalarTo64(emitter, VelocityWarpOperationMode.U);
                BinaryOperation64(
                    emitter,
                    BinaryArithmeticKind.Shl,
                    VelocityWarpOperationMode.U);
            }
            BinaryOperation64(
                emitter,
                BinaryArithmeticKind.Add,
                VelocityWarpOperationMode.U);
        }

        public abstract void TernaryOperation32<TILEmitter>(
            TILEmitter emitter,
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void TernaryOperation64<TILEmitter>(
            TILEmitter emitter,
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Atomics

        public abstract void AtomicCompareExchange32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void AtomicCompareExchange64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Atomic32<TILEmitter>(
            TILEmitter emitter,
            AtomicKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        public abstract void Atomic64<TILEmitter>(
            TILEmitter emitter,
            AtomicKind kind,
            VelocityWarpOperationMode mode)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region Threads

        /// <summary>
        /// Emits a group barrier: the warps of the thread group meet (the execution
        /// context is the first argument of every generated method).
        /// </summary>
        public virtual void Barrier<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter
        {
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.EmitCall(GroupBarrierMethod);
        }

        /// <summary>
        /// Emits the sum over the warps of the thread group of the int on the stack.
        /// </summary>
        public void GroupSum<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter
        {
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.EmitCall(GroupSumMethod);
        }

        public abstract void BarrierPopCount32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void BarrierAnd32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void BarrierOr32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Shuffle32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ShuffleUp32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void SubShuffleUp32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ShuffleDown32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void SubShuffleDown32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void ShuffleXor32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void SubShuffleXor32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        #endregion

        #region IO

        public abstract void Load8<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Load16<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Load32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Load64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Returns true if <see cref="LoadLine{TILEmitter}"/> and <see cref="StoreLine{TILEmitter}"/> are implemented.
        /// </summary>
        public virtual bool SupportsLines => false;

        /// <summary>
        /// Turns what each lane adds to the first one's number into an int that is not 0 if that is nothing (flat), or the
        /// lane's number.
        /// </summary>
        public virtual void TestLaneOffsets<TILEmitter>(TILEmitter emitter, bool flat)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        /// <summary>
        /// Loads one element for all lanes. On the stack are the same values as for <see cref="LoadLine{TILEmitter}"/>, and an
        /// int that is not 0 if there surely is an active lane.
        /// </summary>
        public virtual void LoadFlat<TILEmitter>(TILEmitter emitter, int size)
            where TILEmitter : struct, IILEmitter =>
            throw new NotSupportedException();

        /// <summary>
        /// Returns true if a function of 32 bit floats is computed here and not by .NET, whose result can differ in the last bit.
        /// </summary>
        public virtual bool HasOwnFunction(UnaryArithmeticKind kind) => false;

        /// <summary>
        /// Returns true if a function of two 32 bit floats is computed here and not by .NET, whose result can differ in the
        /// last bit.
        /// </summary>
        public virtual bool HasOwnFunction(BinaryArithmeticKind kind) => false;

        /// <summary>
        /// Loads elements of 1, 2, 4 or 8 bytes that follow each other in memory. On the stack: the mask, the first lane's
        /// address, an int that is 0 if the lanes do not follow each other, and what each lane adds to the index.
        /// </summary>
        public virtual void LoadLine<TILEmitter>(TILEmitter emitter, int size)
            where TILEmitter : struct, IILEmitter => throw new NotSupportedException();

        /// <summary>
        /// Stores elements that follow each other in memory (as <see cref="LoadLine{TILEmitter}"/>, and the values).
        /// </summary>
        public virtual void StoreLine<TILEmitter>(TILEmitter emitter, int size)
            where TILEmitter : struct, IILEmitter => throw new NotSupportedException();

        /// <summary>
        /// Converts the bits of a low precision float (Half, BFloat16, FP8, FP4) on the
        /// stack into the float lanes it is computed with.
        /// </summary>
        public abstract void DecodeNarrow<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Converts the float lanes of a low precision float (Half, BFloat16, FP8, FP4)
        /// on the stack into its bits.
        /// </summary>
        public abstract void EncodeNarrow<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Rounds the float lanes on the stack to the given low precision float.
        /// </summary>
        public void RoundNarrow<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType)
            where TILEmitter : struct, IILEmitter
        {
            EncodeNarrow(emitter, basicValueType);
            DecodeNarrow(emitter, basicValueType);
        }

        /// <summary>
        /// Sign extends the raw nibbles (0 to 15) on the stack.
        /// </summary>
        public abstract void SignExtendNibble<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Reduces the integers on the stack to their raw nibble (0 to 15).
        /// </summary>
        public abstract void MaskNibble<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Rounds the doubles on the stack to odd at float precision (24 significand bits: the 29 bits below cleared,
        /// bit 29 set when any of them was), so the round-to-nearest demotion to float after it is exact and the
        /// rounding to a low precision type after that is the only one, as from a double on the host
        /// (LowPrecisionRounding.DemoteRoundToOdd). Known limit: a result in float's subnormal range (bf16 subnormals
        /// only; every other low precision type rounds those to zero) can still round twice.
        /// </summary>
        public abstract void RoundToOddAtFloatPrecision64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Loads the raw nibbles (mask and nibble addresses on the stack).
        /// </summary>
        public abstract void LoadNibble<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Stores the raw nibbles (mask, nibble addresses and values on the stack).
        /// </summary>
        public abstract void StoreNibble<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Loads a value of the given type.
        /// </summary>
        /// <param name="emitter">The emitter.</param>
        /// <param name="basicValueType">The type to load.</param>
        /// <param name="nibbleAddress">
        /// True if the address of a packed 4bit type counts nibbles (the elements of
        /// views), false if it is the address of a byte holding the nibble (the field of
        /// a structure).
        /// </param>
        /// <param name="line">
        /// True for elements that follow each other (see <see cref="LoadLine{TILEmitter}"/> for the stack).
        /// </param>
        /// <param name="flat">
        /// True for one element for all lanes (see <see cref="LoadFlat{TILEmitter}"/> for the stack).
        /// </param>
        public void Load<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType,
            bool nibbleAddress = true,
            bool line = false,
            bool flat = false)
            where TILEmitter : struct, IILEmitter
        {
            void LoadBytes(int size)
            {
                if (flat)
                    LoadFlat(emitter, size);
                else if (line)
                    LoadLine(emitter, size);
                else if (size == 1)
                    Load8(emitter);
                else if (size == 2)
                    Load16(emitter);
                else if (size == 4)
                    Load32(emitter);
                else
                    Load64(emitter);
            }

            switch (basicValueType)
            {
                case BasicValueType.Int1:
                    // A bool in memory is a byte, but in a warp register it is the warp's bool form (all bits set per
                    // lane on the SIMD warps, 1 on Scalar): a raw byte 1 - what IL stores for `true` through a byte
                    // pointer, e.g. a `ref bool` written by an inlined helper - read as FALSE in every select
                    // (RefBool_ThroughHelper_SetsAndReadsTheLocal, 2026-10-26). Normalize: byte != 0.
                    LoadBytes(1);
                    emitter.Emit(OpCodes.Ldc_I4_0);
                    ConvertScalarTo32(emitter, VelocityWarpOperationMode.I);
                    Compare32(emitter, CompareKind.NotEqual, VelocityWarpOperationMode.I);
                    break;
                case BasicValueType.Int8:
                    LoadBytes(1);
                    break;
                case BasicValueType.Int16:
                    LoadBytes(2);
                    break;
                case BasicValueType.Float16:
                case BasicValueType.BFloat16:
                    LoadBytes(2);
                    DecodeNarrow(emitter, basicValueType);
                    break;
                case BasicValueType.Float8E4M3:
                case BasicValueType.Float8E5M2:
                    LoadBytes(1);
                    DecodeNarrow(emitter, basicValueType);
                    break;
                case BasicValueType.QInt4:
                    if (nibbleAddress)
                    {
                        LoadNibble(emitter);
                    }
                    else
                    {
                        LoadBytes(1);
                        MaskNibble(emitter);
                    }
                    break;
                case BasicValueType.Float4E2M1:
                    if (nibbleAddress)
                    {
                        LoadNibble(emitter);
                    }
                    else
                    {
                        LoadBytes(1);
                        MaskNibble(emitter);
                    }
                    DecodeNarrow(emitter, basicValueType);
                    break;
                case BasicValueType.Int32:
                case BasicValueType.Float32:
                    LoadBytes(4);
                    break;
                case BasicValueType.Int64:
                case BasicValueType.Float64:
                    LoadBytes(8);
                    break;
            }
        }

        public abstract void Store8<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Store16<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Store32<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void Store64<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        /// <summary>
        /// Stores a value of the given type (see <see cref="Load{TILEmitter}"/> for the
        /// addresses of packed 4bit types).
        /// </summary>
        public void Store<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType,
            bool nibbleAddress = true,
            bool line = false)
            where TILEmitter : struct, IILEmitter
        {
            void StoreBytes(int size)
            {
                if (line)
                    StoreLine(emitter, size);
                else if (size == 1)
                    Store8(emitter);
                else if (size == 2)
                    Store16(emitter);
                else if (size == 4)
                    Store32(emitter);
                else
                    Store64(emitter);
            }

            switch (basicValueType)
            {
                case BasicValueType.Int1:
                    // All bits of a lane are set for true (see Load): in memory it is 1, as .NET and every other backend have it
                    emitter.Emit(OpCodes.Ldc_I4_1);
                    ConvertScalarTo32(emitter, VelocityWarpOperationMode.I);
                    BinaryOperation32(emitter, BinaryArithmeticKind.And, VelocityWarpOperationMode.U);
                    StoreBytes(1);
                    break;
                case BasicValueType.Int8:
                    StoreBytes(1);
                    break;
                case BasicValueType.Int16:
                    StoreBytes(2);
                    break;
                case BasicValueType.Float16:
                case BasicValueType.BFloat16:
                    EncodeNarrow(emitter, basicValueType);
                    StoreBytes(2);
                    break;
                case BasicValueType.Float8E4M3:
                case BasicValueType.Float8E5M2:
                    EncodeNarrow(emitter, basicValueType);
                    StoreBytes(1);
                    break;
                case BasicValueType.QInt4:
                    if (nibbleAddress)
                        StoreNibble(emitter);
                    else
                        StoreBytes(1);
                    break;
                case BasicValueType.Float4E2M1:
                    EncodeNarrow(emitter, basicValueType);
                    if (nibbleAddress)
                        StoreNibble(emitter);
                    else
                        StoreBytes(1);
                    break;
                case BasicValueType.Int32:
                case BasicValueType.Float32:
                    StoreBytes(4);
                    break;
                case BasicValueType.Int64:
                case BasicValueType.Float64:
                    StoreBytes(8);
                    break;
            }
        }

        #endregion

        #region Misc

        public static void MemoryBarrier<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter =>
            emitter.EmitCall(MemoryBarrierMethod);

        public void GetDynamicSharedMemory<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter
        {
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.EmitCall(GetDynamicSharedMemoryMethod);

            // Convert the scalar version into a warp-wide value
            ConvertScalarTo64(emitter, VelocityWarpOperationMode.U);
        }

        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = global::ILGPU.Util.TrimmingAnnotations.UnconstrainedGeneric)]
        public void GetDynamicSharedMemoryLength<TILEmitter>(
            TILEmitter emitter,
            Type type)
            where TILEmitter : struct, IILEmitter
        {
            // Get the base pointer from the shared pool
            var method = GetDynamicSharedMemoryLengthInBytesMethod
                .MakeGenericMethod(type);
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.EmitCall(method);

            // Convert the scalar version into a warp-wide value
            ConvertScalarTo32(emitter, VelocityWarpOperationMode.U);
        }

        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = global::ILGPU.Util.TrimmingAnnotations.UnconstrainedGeneric)]
        public void GetSharedMemoryFromPool<TILEmitter>(
            TILEmitter emitter,
            Type type,
            int length)
            where TILEmitter : struct, IILEmitter
        {
            // Get the base pointer from the shared pool
            var method = GetSharedMemoryFromPoolMethod.MakeGenericMethod(type);
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.LoadIntegerConstant(length);
            emitter.EmitCall(method);

            // Convert the scalar version into a warp-wide value
            ConvertScalarTo64(emitter, VelocityWarpOperationMode.U);
        }

        public void GetUnifiedLocalMemoryFromPool<TILEmitter>(
            TILEmitter emitter,
            int lengthInBytes)
            where TILEmitter : struct, IILEmitter
        {
            // Get the base pointer from the local pool
            emitter.Emit(OpCodes.Ldarg_0);
            emitter.LoadIntegerConstant(lengthInBytes);
            emitter.EmitCall(GetLocalMemoryFromPoolMethod);

            // Convert the scalar version into a warp-wide value
            ConvertScalarTo64(emitter, VelocityWarpOperationMode.U);
        }

        public static void DebuggerBreak<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter =>
            emitter.EmitCall(DebuggerBreakMethod);

        public abstract void DebugAssertFailed<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void WriteToOutput<TILEmitter>(TILEmitter emitter)
            where TILEmitter : struct, IILEmitter;

        public abstract void DumpWarp32<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
            where TILEmitter : struct, IILEmitter;

        public abstract void DumpWarp64<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
            where TILEmitter : struct, IILEmitter;

        public void DupDumpAndBreak32<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
            where TILEmitter : struct, IILEmitter
        {
            emitter.Emit(OpCodes.Dup);
            DumpWarp32(emitter, label);
            DebuggerBreak(emitter);
        }

        public void DupDumpAndBreak64<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
            where TILEmitter : struct, IILEmitter
        {
            emitter.Emit(OpCodes.Dup);
            DumpWarp64(emitter, label);
            DebuggerBreak(emitter);
        }

        #endregion
    }
}
