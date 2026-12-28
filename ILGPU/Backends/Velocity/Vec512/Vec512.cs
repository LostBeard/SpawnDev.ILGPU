// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: Vec512.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR.Values;
using ILGPU.Runtime.Velocity;
using System;
using System.Reflection;
using System.Reflection.Emit;

#if NET7_0_OR_GREATER

namespace ILGPU.Backends.Velocity.Vec512
{
    sealed class Vec512 : VelocityTargetSpecializer
    {
        #region Instance & General Methods

        public Vec512()
            : base(
                Vec512Operations.WarpSize,
                Vec512Operations.WarpType32,
                Vec512Operations.WarpType64)
        { }

        public override VelocityTypeGenerator CreateTypeGenerator(
            VelocityCapabilityContext capabilityContext,
            RuntimeSystem runtimeSystem) =>
            new Vec512TypeGenerator(capabilityContext, runtimeSystem);

        #endregion

        #region General

        public override void LoadLaneIndexVector32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.LoadLaneIndexVector32Method);

        public override void LoadLaneIndexVector64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.LoadLaneIndexVector64Method);

        public override void LoadWarpSizeVector32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.LoadVectorLengthVector32Method);

        public override void LoadWarpSizeVector64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.LoadVectorLengthVector64Method);

        #endregion

        #region Masks

        public override void PushAllLanesMask32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.DirectAllLanes32);

        public override void PushNoLanesMask32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.DirectNoLanes32);

        public override void ConvertMask32To64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.GetConvert32To64Operation(
                VelocityWarpOperationMode.I));

        public override void ConvertMask64To32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.GetConvert64To32Operation(
                VelocityWarpOperationMode.I));

        public override void IntersectMask32<TILEmitter>(TILEmitter emitter) =>
            BinaryOperation32(emitter, BinaryArithmeticKind.And, VelocityWarpOperationMode.U);

        public override void IntersectMask64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.GetBinaryOperation64(
                BinaryArithmeticKind.And,
                VelocityWarpOperationMode.U));

        public override void UnifyMask32<TILEmitter>(TILEmitter emitter) =>
            BinaryOperation32(emitter, BinaryArithmeticKind.Or, VelocityWarpOperationMode.U);

        public override void UnifyMask64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.GetBinaryOperation64(
                BinaryArithmeticKind.Or,
                VelocityWarpOperationMode.U));

        public override void NegateMask32<TILEmitter>(TILEmitter emitter)
        {
            PushAllLanesMask32(emitter);
            BinaryOperation32(
                emitter,
                BinaryArithmeticKind.Xor,
                VelocityWarpOperationMode.U);
        }

        public override void NegateMask64<TILEmitter>(TILEmitter emitter)
        {
            PushAllLanesMask32(emitter);
            ConvertMask32To64(emitter);
            BinaryOperation64(
                emitter,
                BinaryArithmeticKind.Xor,
                VelocityWarpOperationMode.U);
        }

        public override void CheckForAnyActiveLaneMask<TILEmitter>(TILEmitter emitter)
        {
            emitter.EmitCall(Vec512Operations.DirectAllLanes32);
            emitter.EmitCall(Vec512Operations.DirectEqualsAny32);
        }

        public override void CheckForNoActiveLaneMask<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.CheckForNoActiveLaneMethod);

        public override void CheckForEqualMasks<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.CheckForEqualMasksMethod);

        public override void GetNumberOfActiveLanes<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.GetNumberOfActiveLanesMethod);

        public override void ConditionalSelect32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Select32Method);

        public override void ConditionalSelect64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Select64Method);

        #endregion

        #region Scalar Values

        public override void LoadWarpSize32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitConstant(WarpSize);

        public override void LoadWarpSize64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitConstant((long)WarpSize);

        public override void FirstLane32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.FirstLane32Method);

        public override void FirstLane64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.FirstLane64Method);

        public override void ConvertBoolScalar<TILEmitter>(TILEmitter emitter, bool value)
        {
            emitter.Emit(value ? OpCodes.Ldc_I4_M1 : OpCodes.Ldc_I4_0);
            ConvertScalarTo32(emitter, VelocityWarpOperationMode.I);
        }

        public override void ConvertScalarTo32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
        {
            switch (mode)
            {
                case VelocityWarpOperationMode.I:
                case VelocityWarpOperationMode.U:
                    EmitCalls(emitter, Vec512Operations.DirectScalarI32);
                    break;
                case VelocityWarpOperationMode.F:
                    EmitCalls(emitter, Vec512Operations.DirectScalarF32);
                    break;
                default:
                    throw new NotSupportedException();
            }
        }

        public override void ConvertScalarTo64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode)
        {
            switch (mode)
            {
                case VelocityWarpOperationMode.I:
                    emitter.EmitCall(Vec512Operations.FromScalarI64Method);
                    break;
                case VelocityWarpOperationMode.U:
                    emitter.EmitCall(Vec512Operations.FromScalarU64Method);
                    return;
                case VelocityWarpOperationMode.F:
                    emitter.EmitCall(Vec512Operations.FromScalarF64Method);
                    break;
                default:
                    throw new NotSupportedException();
            }
        }

        #endregion

        #region Direct Calls

        private static void EmitCalls<TILEmitter>(TILEmitter emitter, MethodInfo[] calls)
            where TILEmitter : struct, IILEmitter
        {
            foreach (var call in calls)
                emitter.EmitCall(call);
        }

        public override void LoadedAsFloat32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.AsFloat);

        public override bool HasDirectFloat32(BinaryArithmeticKind kind) =>
            Vec512Operations.TryGetDirectBinary32(kind, VelocityWarpOperationMode.F, out _);

        public override bool HasDirectFloat32(TernaryArithmeticKind kind) =>
            Vec512Operations.TryGetDirectTernary32(kind, VelocityWarpOperationMode.F, out _);

        public override bool HasDirectFloat32(CompareKind kind) =>
            Vec512Operations.TryGetDirectCompare32(kind, VelocityWarpOperationMode.F, out _);

        public override void DirectFloat32<TILEmitter>(TILEmitter emitter, BinaryArithmeticKind kind)
        {
            if (Vec512Operations.TryGetDirectBinary32(kind, VelocityWarpOperationMode.F, out var calls))
                EmitCalls(emitter, calls);
        }

        public override void DirectFloat32<TILEmitter>(TILEmitter emitter, TernaryArithmeticKind kind)
        {
            if (Vec512Operations.TryGetDirectTernary32(kind, VelocityWarpOperationMode.F, out var calls))
                EmitCalls(emitter, calls);
        }

        public override void DirectFloat32<TILEmitter>(TILEmitter emitter, CompareKind kind)
        {
            if (Vec512Operations.TryGetDirectCompare32(kind, VelocityWarpOperationMode.F, out var calls))
                EmitCalls(emitter, calls);
        }

        #endregion

        #region Comparisons

        public override void Compare32<TILEmitter>(
            TILEmitter emitter,
            CompareKind kind,
            VelocityWarpOperationMode mode)
        {
            if (mode != VelocityWarpOperationMode.F && Vec512Operations.TryGetDirectCompare32(kind, mode, out var calls))
                EmitCalls(emitter, calls);
            else
                emitter.EmitCall(Vec512Operations.GetCompareOperation32(kind, mode));
        }

        public override void Compare64<TILEmitter>(
            TILEmitter emitter,
            CompareKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetCompareOperation64(kind, mode));

        #endregion

        #region Conversions

        public override void ConvertSoftware32<TILEmitter>(
            TILEmitter emitter,
            ArithmeticBasicValueType sourceType,
            ArithmeticBasicValueType targetType)
        {
            if (Vec512Operations.TryGetDirectConvert32(sourceType, targetType, out var calls))
                EmitCalls(emitter, calls);
            else
                emitter.EmitCall(Vec512Operations.GetConvertOperation32(sourceType, targetType));
        }

        public override void ConvertSoftware64<TILEmitter>(
            TILEmitter emitter,
            ArithmeticBasicValueType sourceType,
            ArithmeticBasicValueType targetType) =>
            emitter.EmitCall(Vec512Operations.GetConvertOperation64(
                sourceType,
                targetType));

        public override void Convert32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode source,
            VelocityWarpOperationMode target) =>
            emitter.EmitCall(Vec512Operations.GetConvertOperation32(
                source.GetArithmeticBasicValueType(is64Bit: false),
                target.GetArithmeticBasicValueType(is64Bit: false)));

        public override void Convert64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode source,
            VelocityWarpOperationMode target) =>
            emitter.EmitCall(Vec512Operations.GetConvertOperation64(
                source.GetArithmeticBasicValueType(is64Bit: true),
                target.GetArithmeticBasicValueType(is64Bit: true)));

        public override void Convert32To64<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetConvert32To64Operation(mode));

        public override void Convert64To32<TILEmitter>(
            TILEmitter emitter,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetConvert64To32Operation(mode));

        #endregion

        #region Arithmetics

        public override void UnaryOperation32<TILEmitter>(
            TILEmitter emitter,
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetUnaryOperation32(kind, mode));

        public override void UnaryOperation64<TILEmitter>(
            TILEmitter emitter,
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetUnaryOperation64(kind, mode));

        public override bool TryShiftByConstant32<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode,
            int count)
        {
            if (!Vec512Operations.TryGetConstantShift32(kind, mode, out var shift))
                return false;
            emitter.EmitConstant(count);
            emitter.EmitCall(shift);
            return true;
        }

        public override void BinaryOperation32<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode)
        {
            if (Vec512Operations.TryGetDirectShift32(kind, mode, out var count, out var mask, out var shift))
            {
                emitter.EmitCall(count);
                emitter.EmitConstant(31);
                EmitCalls(emitter, mask);
                emitter.EmitCall(shift);
            }
            else if (mode != VelocityWarpOperationMode.F && Vec512Operations.TryGetDirectBinary32(kind, mode, out var calls))
                EmitCalls(emitter, calls);
            else
                emitter.EmitCall(Vec512Operations.GetBinaryOperation32(kind, mode));
        }

        public override void BinaryOperation64<TILEmitter>(
            TILEmitter emitter,
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetBinaryOperation64(kind, mode));

        public override void TernaryOperation32<TILEmitter>(
            TILEmitter emitter,
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetTernaryOperation32(kind, mode));

        public override void TernaryOperation64<TILEmitter>(
            TILEmitter emitter,
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetTernaryOperation64(kind, mode));

        public override void ElementAddress<TILEmitter>(
            TILEmitter emitter,
            int shift,
            bool is32BitIndex)
        {
            emitter.EmitConstant(shift);
            emitter.EmitCall(is32BitIndex
                ? Vec512Operations.ElementAddress32Method
                : Vec512Operations.ElementAddress64Method);
        }

        #endregion

        #region Atomics

        public override void AtomicCompareExchange32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.AtomicCompareExchange32Method);

        public override void AtomicCompareExchange64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.AtomicCompareExchange64Method);

        public override void Atomic32<TILEmitter>(
            TILEmitter emitter,
            AtomicKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetAtomicOperation32(kind, mode));

        public override void Atomic64<TILEmitter>(
            TILEmitter emitter,
            AtomicKind kind,
            VelocityWarpOperationMode mode) =>
            emitter.EmitCall(Vec512Operations.GetAtomicOperation64(kind, mode));

        #endregion

        #region Threads

        public override void BarrierPopCount32<TILEmitter>(TILEmitter emitter)
        {
            emitter.Emit(OpCodes.Pop);
            emitter.EmitCall(Vec512Operations.BarrierPopCount32Method);
        }

        public override void BarrierAnd32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.BarrierAnd32Method);

        public override void BarrierOr32<TILEmitter>(TILEmitter emitter)
        {
            emitter.Emit(OpCodes.Pop);
            emitter.EmitCall(Vec512Operations.BarrierOr32Method);
        }

        public override void Shuffle32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Shuffle32Method);

        public override void ShuffleUp32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.ShuffleUp32Method);

        public override void SubShuffleUp32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.SubShuffleUp32Method);

        public override void ShuffleDown32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.ShuffleDown32Method);

        public override void SubShuffleDown32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.SubShuffleDown32Method);

        public override void ShuffleXor32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.ShuffleXor32Method);

        public override void SubShuffleXor32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.SubShuffleXor32Method);

        #endregion

        #region IO

        public override void DecodeNarrow<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType) =>
            emitter.EmitCall(Vec512Operations.GetDecodeNarrowOperation(basicValueType));

        public override void EncodeNarrow<TILEmitter>(
            TILEmitter emitter,
            BasicValueType basicValueType) =>
            emitter.EmitCall(Vec512Operations.GetEncodeNarrowOperation(basicValueType));

        public override void SignExtendNibble<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.SignExtendNibbleMethod);

        public override void MaskNibble<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.MaskNibbleMethod);

        public override void RoundToOddAtFloatPrecision64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.RoundToOddAtFloatPrecision64Method);

        public override void LoadNibble<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.LoadNibbleMethod);

        public override void StoreNibble<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.StoreNibbleMethod);

        public override void Load8<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Load8Method);

        public override void Load16<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Load16Method);

        public override void Load32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Load32Method);

        public override void Load64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Load64Method);

        public override bool SupportsLines => true;

        public override void TestLaneOffsets<TILEmitter>(TILEmitter emitter, bool flat) =>
            emitter.EmitCall(flat ? Vec512Operations.AreZeroMethod : Vec512Operations.AreLaneNumbersMethod);

        public override void LoadFlat<TILEmitter>(TILEmitter emitter, int size) =>
            emitter.EmitCall(Vec512Operations.GetLoadFlatMethod(size));

        public override bool HasOwnFunction(UnaryArithmeticKind kind) => Vec512Operations.HasOwnFunction(kind);

        public override bool HasOwnFunction(BinaryArithmeticKind kind) => Vec512Operations.HasOwnFunction(kind);

        public override void LoadLine<TILEmitter>(TILEmitter emitter, int size) =>
            emitter.EmitCall(Vec512Operations.GetLoadLineMethod(size));

        public override void StoreLine<TILEmitter>(TILEmitter emitter, int size) =>
            emitter.EmitCall(Vec512Operations.GetStoreLineMethod(size));

        public override void Store8<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Store8Method);

        public override void Store16<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Store16Method);

        public override void Store32<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Store32Method);

        public override void Store64<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.Store64Method);

        #endregion

        #region Misc

        public override void DebugAssertFailed<TILEmitter>(TILEmitter emitter) =>
            emitter.EmitCall(Vec512Operations.DebugAssertFailedMethod);

        public override void WriteToOutput<TILEmitter>(TILEmitter emitter) =>
            throw new NotSupportedException();

        public override void DumpWarp32<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
        {
            if (string.IsNullOrEmpty(label))
                emitter.EmitConstant(string.Empty);
            else
                emitter.EmitConstant(label + ": ");
            emitter.EmitCall(Vec512Operations.DumpWarp32Method);
        }

        public override void DumpWarp64<TILEmitter>(
            TILEmitter emitter,
            string? label = null)
        {
            if (string.IsNullOrEmpty(label))
                emitter.EmitConstant(string.Empty);
            else
                emitter.EmitConstant(label + ": ");
            emitter.EmitCall(Vec512Operations.DumpWarp64Method);
        }

        #endregion
    }
}

#endif
