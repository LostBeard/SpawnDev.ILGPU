// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Vec128Operations.NarrowTypes.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Operations of the low precision types (see VelocityNarrowTypes), generated for every
// vector width by VecNarrowTypes.ttinclude

using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

#if NET7_0_OR_GREATER

namespace ILGPU.Backends.Velocity.Vec128
{
    static partial class Vec128Operations
    {
        #region Low Precision Types

        /// <summary>The value of the bits, exact (HalfExtensions.ConvertHalfToFloat without its tables).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DecodeNarrowF16(Vector128<int> warp)
        {
            var bits = Vector128.ShiftLeft(warp & Vector128.Create(0x7FFF), 13);
            // The exponent of the other bias, and once more for infinity and NaN
            var rebias = Vector128.Create(112 << 23);
            var normal = bits + rebias + (Vector128.GreaterThan(bits, Vector128.Create(0x7BFF << 13)) & rebias);
            // A subnormal number as the fraction behind 2^-14, which goes again
            var first = Vector128.Create(113 << 23);
            var tiny = ((bits + first).AsSingle() - first.AsSingle()).AsInt32();
            return Vector128.ConditionalSelect(Vector128.LessThan(bits, Vector128.Create(0x400 << 13)), tiny, normal) |
                Vector128.ShiftLeft(warp & Vector128.Create(0x8000), 16);
        }

        /// <summary>Rounds to nearest, ties to even, as HalfExtensions.ConvertFloatToHalf does.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> EncodeNarrowF16(Vector128<int> warp)
        {
            var bits = warp & Vector128.Create(int.MaxValue);
            // A carry out of the fraction is the next exponent, out of the last one infinity
            var normal = Vector128.ShiftRightLogical(
                bits - Vector128.Create((112 << 23) - 0xFFF) +
                (Vector128.ShiftRightLogical(bits, 13) & Vector128.Create(1)), 13);
            // Below 2^-14: the sum with 0.5 is rounded to a multiple of 2^-24
            var tiny = (bits.AsSingle() + Vector128.Create(0.5f)).AsInt32() - Vector128.Create(0x3F000000);
            var result = Vector128.ConditionalSelect(Vector128.LessThan(bits, Vector128.Create(113 << 23)), tiny, normal);
            var special = Vector128.Create(0x7C00) |
                (Vector128.GreaterThan(bits, Vector128.Create(0x7F800000)) & Vector128.Create(0x200));
            result = Vector128.ConditionalSelect(Vector128.LessThan(bits, Vector128.Create(143 << 23)), result, special);
            return result | (Vector128.ShiftRightLogical(warp, 16) & Vector128.Create(0x8000));
        }

        /// <summary>The upper half of a 32-bit float.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DecodeNarrowBF16(Vector128<int> warp) =>
            Vector128.ShiftLeft(warp, 16);

        /// <summary>Rounds to nearest, ties to even, as BFloat16Extensions.ConvertFloatToBFloat16 does.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> EncodeNarrowBF16(Vector128<int> warp)
        {
            var upper = Vector128.ShiftRightLogical(warp, 16);
            var rounded = Vector128.ShiftRightLogical(warp + Vector128.Create(0x7FFF) + (upper & Vector128.Create(1)), 16);
            var isNaN = Vector128.GreaterThan(warp & Vector128.Create(int.MaxValue), Vector128.Create(0x7F800000));
            return Vector128.ConditionalSelect(isNaN, upper | Vector128.Create(0x40), rounded);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DecodeNarrowE4M3(Vector128<int> warp) =>
            Vector128.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> EncodeNarrowE4M3(Vector128<int> warp) =>
            Vector128.Create(VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DecodeNarrowE5M2(Vector128<int> warp) =>
            Vector128.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> EncodeNarrowE5M2(Vector128<int> warp) =>
            Vector128.Create(VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DecodeNarrowE2M1(Vector128<int> warp) =>
            Vector128.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> EncodeNarrowE2M1(Vector128<int> warp) =>
            Vector128.Create(VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(3))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SignExtendNibble(Vector128<int> warp) =>
            Vector128.ShiftRightArithmetic(Vector128.ShiftLeft(warp, 28), 28);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MaskNibble(Vector128<int> warp) =>
            warp & Vector128.Create(0xF);

        /// <summary>The 29 bits below float precision cleared, bit 29 set when any was (see the specializer).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RoundToOddAtFloatPrecision64(
            (Vector128<long>, Vector128<long>) warp) =>
            (RoundToOddAtFloatPrecision(warp.Item1), RoundToOddAtFloatPrecision(warp.Item2));

        /// <summary>
        /// Float precision is 24 bits down to 2^-126 (29 low bits cleared, bit 29 sticky) and the fixed 2^-149 below
        /// it, where |x| + 2^-97 rounds |x| to a multiple of 2^-149: a step back when that rounded up, the last bit
        /// set when inexact, minus 2^-97 exact (ScalarOperations2.RoundToOddAtFloatPrecision; a bf16 subnormal
        /// result rounded twice with bit 29 alone).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<long> RoundToOddAtFloatPrecision(Vector128<long> bits)
        {
            var low = bits & Vector128.Create(0x1FFFFFFFL);
            var sticky = ~Vector128.Equals(low, Vector128<long>.Zero) & Vector128.Create(0x20000000L);
            var normal = (bits & Vector128.Create(~0x1FFFFFFFL)) | sticky;
            var magBits = bits & Vector128.Create(long.MaxValue);
            var c = Vector128.Create(Scalar.ScalarOperations2.FloatSubnormalOffsetBits).AsDouble();
            var mag = magBits.AsDouble();
            var y = mag + c;
            var r = y - c;
            var up = Vector128.GreaterThan(r, mag).AsInt64();
            var inexact = ~Vector128.Equals(r, mag).AsInt64();
            var yb = (y.AsInt64() + up) | (inexact & Vector128.Create(1L));
            var tiny = (yb.AsDouble() - c).AsInt64() | (bits & Vector128.Create(long.MinValue));
            var isTiny = Vector128.LessThan(magBits, Vector128.Create(Scalar.ScalarOperations2.FloatMinNormalBits));
            return Vector128.ConditionalSelect(isTiny, tiny, normal);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadNibble(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address)
        {
            int result0 = mask.GetElement(0) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(0))
                : 0;
            int result1 = mask.GetElement(1) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(1))
                : 0;
            int result2 = mask.GetElement(2) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(0))
                : 0;
            int result3 = mask.GetElement(3) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(1))
                : 0;
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreNibble(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address,
            Vector128<int> value)
        {
            if (mask.GetElement(0) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(0), value.GetElement(0));
            if (mask.GetElement(1) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(1), value.GetElement(1));
            if (mask.GetElement(2) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(0), value.GetElement(2));
            if (mask.GetElement(3) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(1), value.GetElement(3));
        }

        public static readonly MethodInfo SignExtendNibbleMethod =
            GetMethod(nameof(SignExtendNibble));
        public static readonly MethodInfo MaskNibbleMethod =
            GetMethod(nameof(MaskNibble));
        public static readonly MethodInfo RoundToOddAtFloatPrecision64Method =
            GetMethod(nameof(RoundToOddAtFloatPrecision64));
        public static readonly MethodInfo LoadNibbleMethod =
            GetMethod(nameof(LoadNibble));
        public static readonly MethodInfo StoreNibbleMethod =
            GetMethod(nameof(StoreNibble));

        /// <summary>Gets the operation that converts the lanes of a low precision float from its bits.</summary>
        public static MethodInfo GetDecodeNarrowOperation(BasicValueType valueType) =>
            valueType switch
            {
                BasicValueType.Float16 => GetMethod(nameof(DecodeNarrowF16)),
                BasicValueType.BFloat16 => GetMethod(nameof(DecodeNarrowBF16)),
                BasicValueType.Float8E4M3 => GetMethod(nameof(DecodeNarrowE4M3)),
                BasicValueType.Float8E5M2 => GetMethod(nameof(DecodeNarrowE5M2)),
                BasicValueType.Float4E2M1 => GetMethod(nameof(DecodeNarrowE2M1)),
                _ => throw new NotSupportedException(valueType.ToString()),
            };

        /// <summary>Gets the operation that converts the lanes of a low precision float to its bits.</summary>
        public static MethodInfo GetEncodeNarrowOperation(BasicValueType valueType) =>
            valueType switch
            {
                BasicValueType.Float16 => GetMethod(nameof(EncodeNarrowF16)),
                BasicValueType.BFloat16 => GetMethod(nameof(EncodeNarrowBF16)),
                BasicValueType.Float8E4M3 => GetMethod(nameof(EncodeNarrowE4M3)),
                BasicValueType.Float8E5M2 => GetMethod(nameof(EncodeNarrowE5M2)),
                BasicValueType.Float4E2M1 => GetMethod(nameof(EncodeNarrowE2M1)),
                _ => throw new NotSupportedException(valueType.ToString()),
            };

        #endregion
    }
}

#endif
