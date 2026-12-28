// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Vec512Operations.NarrowTypes.cs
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

namespace ILGPU.Backends.Velocity.Vec512
{
    static partial class Vec512Operations
    {
        #region Low Precision Types

        /// <summary>The value of the bits, exact (HalfExtensions.ConvertHalfToFloat without its tables).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> DecodeNarrowF16(Vector512<int> warp)
        {
            var bits = Vector512.ShiftLeft(warp & Vector512.Create(0x7FFF), 13);
            // The exponent of the other bias, and once more for infinity and NaN
            var rebias = Vector512.Create(112 << 23);
            var normal = bits + rebias + (Vector512.GreaterThan(bits, Vector512.Create(0x7BFF << 13)) & rebias);
            // A subnormal number as the fraction behind 2^-14, which goes again
            var first = Vector512.Create(113 << 23);
            var tiny = ((bits + first).AsSingle() - first.AsSingle()).AsInt32();
            return Vector512.ConditionalSelect(Vector512.LessThan(bits, Vector512.Create(0x400 << 13)), tiny, normal) |
                Vector512.ShiftLeft(warp & Vector512.Create(0x8000), 16);
        }

        /// <summary>Rounds to nearest, ties to even, as HalfExtensions.ConvertFloatToHalf does.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> EncodeNarrowF16(Vector512<int> warp)
        {
            var bits = warp & Vector512.Create(int.MaxValue);
            // A carry out of the fraction is the next exponent, out of the last one infinity
            var normal = Vector512.ShiftRightLogical(
                bits - Vector512.Create((112 << 23) - 0xFFF) +
                (Vector512.ShiftRightLogical(bits, 13) & Vector512.Create(1)), 13);
            // Below 2^-14: the sum with 0.5 is rounded to a multiple of 2^-24
            var tiny = (bits.AsSingle() + Vector512.Create(0.5f)).AsInt32() - Vector512.Create(0x3F000000);
            var result = Vector512.ConditionalSelect(Vector512.LessThan(bits, Vector512.Create(113 << 23)), tiny, normal);
            var special = Vector512.Create(0x7C00) |
                (Vector512.GreaterThan(bits, Vector512.Create(0x7F800000)) & Vector512.Create(0x200));
            result = Vector512.ConditionalSelect(Vector512.LessThan(bits, Vector512.Create(143 << 23)), result, special);
            return result | (Vector512.ShiftRightLogical(warp, 16) & Vector512.Create(0x8000));
        }

        /// <summary>The upper half of a 32-bit float.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> DecodeNarrowBF16(Vector512<int> warp) =>
            Vector512.ShiftLeft(warp, 16);

        /// <summary>Rounds to nearest, ties to even, as BFloat16Extensions.ConvertFloatToBFloat16 does.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> EncodeNarrowBF16(Vector512<int> warp)
        {
            var upper = Vector512.ShiftRightLogical(warp, 16);
            var rounded = Vector512.ShiftRightLogical(warp + Vector512.Create(0x7FFF) + (upper & Vector512.Create(1)), 16);
            var isNaN = Vector512.GreaterThan(warp & Vector512.Create(int.MaxValue), Vector512.Create(0x7F800000));
            return Vector512.ConditionalSelect(isNaN, upper | Vector512.Create(0x40), rounded);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> DecodeNarrowE4M3(Vector512<int> warp) =>
            Vector512.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(3))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(4))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(5))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(6))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(7))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(8))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(9))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(10))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(11))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(12))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(13))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(14))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE4M3(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> EncodeNarrowE4M3(Vector512<int> warp) =>
            Vector512.Create(VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(3))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(4))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(5))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(6))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(7))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(8))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(9))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(10))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(11))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(12))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(13))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(14))), VelocityNarrowTypes.EncodeE4M3(BitConverter.Int32BitsToSingle(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> DecodeNarrowE5M2(Vector512<int> warp) =>
            Vector512.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(3))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(4))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(5))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(6))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(7))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(8))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(9))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(10))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(11))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(12))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(13))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(14))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE5M2(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> EncodeNarrowE5M2(Vector512<int> warp) =>
            Vector512.Create(VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(3))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(4))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(5))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(6))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(7))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(8))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(9))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(10))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(11))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(12))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(13))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(14))), VelocityNarrowTypes.EncodeE5M2(BitConverter.Int32BitsToSingle(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> DecodeNarrowE2M1(Vector512<int> warp) =>
            Vector512.Create(BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(0))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(1))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(2))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(3))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(4))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(5))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(6))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(7))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(8))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(9))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(10))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(11))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(12))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(13))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(14))), BitConverter.SingleToInt32Bits(VelocityNarrowTypes.DecodeE2M1(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> EncodeNarrowE2M1(Vector512<int> warp) =>
            Vector512.Create(VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(0))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(1))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(2))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(3))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(4))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(5))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(6))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(7))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(8))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(9))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(10))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(11))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(12))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(13))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(14))), VelocityNarrowTypes.EncodeE2M1(BitConverter.Int32BitsToSingle(warp.GetElement(15))));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> SignExtendNibble(Vector512<int> warp) =>
            Vector512.ShiftRightArithmetic(Vector512.ShiftLeft(warp, 28), 28);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<int> MaskNibble(Vector512<int> warp) =>
            warp & Vector512.Create(0xF);

        /// <summary>The 29 bits below float precision cleared, bit 29 set when any was (see the specializer).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector512<long>, Vector512<long>) RoundToOddAtFloatPrecision64(
            (Vector512<long>, Vector512<long>) warp) =>
            (RoundToOddAtFloatPrecision(warp.Item1), RoundToOddAtFloatPrecision(warp.Item2));

        /// <summary>
        /// Float precision is 24 bits down to 2^-126 (29 low bits cleared, bit 29 sticky) and the fixed 2^-149 below
        /// it, where |x| + 2^-97 rounds |x| to a multiple of 2^-149: a step back when that rounded up, the last bit
        /// set when inexact, minus 2^-97 exact (ScalarOperations2.RoundToOddAtFloatPrecision; a bf16 subnormal
        /// result rounded twice with bit 29 alone).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<long> RoundToOddAtFloatPrecision(Vector512<long> bits)
        {
            var low = bits & Vector512.Create(0x1FFFFFFFL);
            var sticky = ~Vector512.Equals(low, Vector512<long>.Zero) & Vector512.Create(0x20000000L);
            var normal = (bits & Vector512.Create(~0x1FFFFFFFL)) | sticky;
            var magBits = bits & Vector512.Create(long.MaxValue);
            var c = Vector512.Create(Scalar.ScalarOperations2.FloatSubnormalOffsetBits).AsDouble();
            var mag = magBits.AsDouble();
            var y = mag + c;
            var r = y - c;
            var up = Vector512.GreaterThan(r, mag).AsInt64();
            var inexact = ~Vector512.Equals(r, mag).AsInt64();
            var yb = (y.AsInt64() + up) | (inexact & Vector512.Create(1L));
            var tiny = (yb.AsDouble() - c).AsInt64() | (bits & Vector512.Create(long.MinValue));
            var isTiny = Vector512.LessThan(magBits, Vector512.Create(Scalar.ScalarOperations2.FloatMinNormalBits));
            return Vector512.ConditionalSelect(isTiny, tiny, normal);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector512<int> LoadNibble(
            Vector512<int> mask,
            (Vector512<long>, Vector512<long>) address)
        {
            int result0 = mask.GetElement(0) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(0))
                : 0;
            int result1 = mask.GetElement(1) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(1))
                : 0;
            int result2 = mask.GetElement(2) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(2))
                : 0;
            int result3 = mask.GetElement(3) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(3))
                : 0;
            int result4 = mask.GetElement(4) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(4))
                : 0;
            int result5 = mask.GetElement(5) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(5))
                : 0;
            int result6 = mask.GetElement(6) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(6))
                : 0;
            int result7 = mask.GetElement(7) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item1.GetElement(7))
                : 0;
            int result8 = mask.GetElement(8) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(0))
                : 0;
            int result9 = mask.GetElement(9) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(1))
                : 0;
            int result10 = mask.GetElement(10) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(2))
                : 0;
            int result11 = mask.GetElement(11) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(3))
                : 0;
            int result12 = mask.GetElement(12) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(4))
                : 0;
            int result13 = mask.GetElement(13) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(5))
                : 0;
            int result14 = mask.GetElement(14) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(6))
                : 0;
            int result15 = mask.GetElement(15) != 0
                ? VelocityNarrowTypes.LoadNibble(address.Item2.GetElement(7))
                : 0;
            return Vector512.Create(result0, result1, result2, result3, result4, result5, result6, result7, result8, result9, result10, result11, result12, result13, result14, result15);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreNibble(
            Vector512<int> mask,
            (Vector512<long>, Vector512<long>) address,
            Vector512<int> value)
        {
            if (mask.GetElement(0) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(0), value.GetElement(0));
            if (mask.GetElement(1) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(1), value.GetElement(1));
            if (mask.GetElement(2) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(2), value.GetElement(2));
            if (mask.GetElement(3) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(3), value.GetElement(3));
            if (mask.GetElement(4) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(4), value.GetElement(4));
            if (mask.GetElement(5) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(5), value.GetElement(5));
            if (mask.GetElement(6) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(6), value.GetElement(6));
            if (mask.GetElement(7) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item1.GetElement(7), value.GetElement(7));
            if (mask.GetElement(8) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(0), value.GetElement(8));
            if (mask.GetElement(9) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(1), value.GetElement(9));
            if (mask.GetElement(10) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(2), value.GetElement(10));
            if (mask.GetElement(11) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(3), value.GetElement(11));
            if (mask.GetElement(12) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(4), value.GetElement(12));
            if (mask.GetElement(13) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(5), value.GetElement(13));
            if (mask.GetElement(14) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(6), value.GetElement(14));
            if (mask.GetElement(15) != 0)
                VelocityNarrowTypes.StoreNibble(address.Item2.GetElement(7), value.GetElement(15));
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
