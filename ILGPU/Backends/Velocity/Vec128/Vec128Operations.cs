// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: Vec128Operations.tt/Vec128Operations.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityOperations.ttinclude
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2016-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: TypeInformation.ttinclude
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

// ReSharper disable ArrangeMethodOrOperatorBody
// ReSharper disable RedundantCast
// disable: max_line_length

#if NET7_0_OR_GREATER

namespace ILGPU.Backends.Velocity.Vec128
{
    // Operation implementations

    static partial class Vec128Operations
    {
        #region Warp Types

        public static int WarpSize => Vector128<int>.Count;
        public static readonly Type WarpType32 = typeof(Vector128<int>);
        public static readonly Type WarpType64 = typeof((Vector128<long>, Vector128<long>));

        #endregion

        #region Initialization

        static Vec128Operations()
        {
            InitUnaryOperations();
            InitBinaryOperations();
            InitTernaryOperations();
            InitializeCompareOperations();
            InitializeConvertOperations();
            InitializeVectorConvertOperations();
            InitializeAtomicOperations();
        }

        private static readonly Vector128<int> WarpSizeM1Vector =
            Vector128.Create(WarpSize - 1);

        internal static MethodInfo GetMethod(string name) =>
            typeof(Vec128Operations).GetMethod(
                    name,
                    BindingFlags.NonPublic | BindingFlags.Static)
                .AsNotNull();

        #endregion

        #region Creation

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<TTarget> CastWarp32<T, TTarget>(Vector128<T> source)
            where T : struct
            where TTarget : struct =>
            source.As<T, TTarget>();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<TTarget>, Vector128<TTarget>) CastWarp64<T, TTarget>(
            (Vector128<T>, Vector128<T>) source)
            where T : struct
            where TTarget : struct =>
            (source.Item1.As<T, TTarget>(), source.Item2.As<T, TTarget>());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MaskTo64(Vector128<int> mask) =>
            (Vector128.WidenLower(mask), Vector128.WidenUpper(mask));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool CheckForAnyActiveLane(Vector128<int> warp) =>
            Vector128.EqualsAny(Vector128<int>.AllBitsSet, warp);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool CheckForNoActiveLane(Vector128<int> warp) =>
            !CheckForAnyActiveLane(warp);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool CheckForEqualMasks(
            Vector128<int> firstMask,
            Vector128<int> secondMask) =>
            Vector128.EqualsAll(firstMask, secondMask);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static int GetNumberOfActiveLanes(Vector128<int> warp) =>
            -Vector128.Sum(warp);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static int FirstLane32(Vector128<int> value) => value.ToScalar();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static long FirstLane64((Vector128<long>, Vector128<long>) value) => value.Item1.ToScalar();

        public static readonly MethodInfo FirstLane32Method =
            GetMethod(nameof(FirstLane32));
        public static readonly MethodInfo FirstLane64Method =
            GetMethod(nameof(FirstLane64));

        public static readonly MethodInfo CheckForAnyActiveLaneMethod =
            GetMethod(nameof(CheckForAnyActiveLane));
        public static readonly MethodInfo CheckForNoActiveLaneMethod =
            GetMethod(nameof(CheckForNoActiveLane));
        public static readonly MethodInfo CheckForEqualMasksMethod =
            GetMethod(nameof(CheckForEqualMasks));
        public static readonly MethodInfo GetNumberOfActiveLanesMethod =
            GetMethod(nameof(GetNumberOfActiveLanes));

        private static readonly Vector128<int> LaneIndexVector32 =
            Vector128.Create(0, 1, 2, 3);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> LoadLaneIndexVector32() => LaneIndexVector32;

        private static readonly (Vector128<long>, Vector128<long>) LaneIndexVector64 =
            (Vector128.Create(0L, 1L), Vector128.Create(2L, 3L));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) LoadLaneIndexVector64() => LaneIndexVector64;

        public static readonly MethodInfo LoadLaneIndexVector32Method =
            GetMethod(nameof(LoadLaneIndexVector32));
        public static readonly MethodInfo LoadLaneIndexVector64Method =
            GetMethod(nameof(LoadLaneIndexVector64));

        private static readonly Vector128<int> LaneLengthVector32 =
            Vector128.Create(WarpSize);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> LoadVectorLengthVector32() => LaneLengthVector32;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) LoadVectorLengthVector64()
        {
            long count = WarpSize;
            return (Vector128.Create(count), Vector128.Create(count));
        }

        public static readonly MethodInfo LoadVectorLengthVector32Method =
            GetMethod(nameof(LoadVectorLengthVector32));
        public static readonly MethodInfo LoadVectorLengthVector64Method =
            GetMethod(nameof(LoadVectorLengthVector64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> LoadAllLanesMask32() =>
            Vector128<int>.AllBitsSet;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) LoadAllLanesMask64() =>
            (Vector128<long>.AllBitsSet, Vector128<long>.AllBitsSet);

        public static readonly MethodInfo LoadAllLanesMask32Method =
            GetMethod(nameof(LoadAllLanesMask32));
        public static readonly MethodInfo LoadAllLanesMask64Method =
            GetMethod(nameof(LoadAllLanesMask64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> LoadNoLanesMask32() => default;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) LoadNoLanesMask64() => default;

        public static readonly MethodInfo LoadNoLanesMask32Method =
            GetMethod(nameof(LoadNoLanesMask32));
        public static readonly MethodInfo LoadNoLanesMask64Method =
            GetMethod(nameof(LoadNoLanesMask64));

        #endregion

        #region Generic Casts

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CastIToI32(
            Vector128<int> input) =>
            CastWarp32<int, int>(input);

        public static readonly MethodInfo CastIToI32Method =
            GetMethod(nameof(CastIToI32));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CastUToI32(
            Vector128<uint> input) =>
            CastWarp32<uint, int>(input);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<uint> CastIToU32(
            Vector128<int> input) =>
            CastWarp32<int, uint>(input);

        public static readonly MethodInfo CastUToI32Method =
            GetMethod(nameof(CastUToI32));

        public static readonly MethodInfo CastIToU32Method =
            GetMethod(nameof(CastIToU32));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CastFToI32(
            Vector128<float> input) =>
            CastWarp32<float, int>(input);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<float> CastIToF32(
            Vector128<int> input) =>
            CastWarp32<int, float>(input);

        public static readonly MethodInfo CastFToI32Method =
            GetMethod(nameof(CastFToI32));

        public static readonly MethodInfo CastIToF32Method =
            GetMethod(nameof(CastIToF32));


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) CastIToI64(
            (Vector128<long>, Vector128<long>) input) =>
            CastWarp64<long, long>(input);


        public static readonly MethodInfo CastIToI64Method =
            GetMethod(nameof(CastIToI64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) CastUToI64(
            (Vector128<ulong>, Vector128<ulong>) input) =>
            CastWarp64<ulong, long>(input);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<ulong>, Vector128<ulong>) CastIToU64(
            (Vector128<long>, Vector128<long>) input) =>
            CastWarp64<long, ulong>(input);

        public static readonly MethodInfo CastUToI64Method =
            GetMethod(nameof(CastUToI64));

        public static readonly MethodInfo CastIToU64Method =
            GetMethod(nameof(CastIToU64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) CastFToI64(
            (Vector128<double>, Vector128<double>) input) =>
            CastWarp64<double, long>(input);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<double>, Vector128<double>) CastIToF64(
            (Vector128<long>, Vector128<long>) input) =>
            CastWarp64<long, double>(input);

        public static readonly MethodInfo CastFToI64Method =
            GetMethod(nameof(CastFToI64));

        public static readonly MethodInfo CastIToF64Method =
            GetMethod(nameof(CastIToF64));


        #endregion

        #region Scalar Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> FromScalarI32(int scalar) =>
            Vector128.Create(scalar);

        public static readonly MethodInfo FromScalarI32Method =
            GetMethod(nameof(FromScalarI32));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> FromScalarU32(uint scalar) =>
            (Vector128.Create(scalar)).AsInt32();

        public static readonly MethodInfo FromScalarU32Method =
            GetMethod(nameof(FromScalarU32));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> FromScalarF32(float scalar) =>
            (Vector128.Create(scalar)).AsInt32();

        public static readonly MethodInfo FromScalarF32Method =
            GetMethod(nameof(FromScalarF32));


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) FromScalarI64(long scalar)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Create(scalar);
            result.Item2 = Vector128.Create(scalar);
            return result;
        }

        public static readonly MethodInfo FromScalarI64Method =
            GetMethod(nameof(FromScalarI64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) FromScalarU64(ulong scalar)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Create(scalar)).AsInt64();
            result.Item2 = (Vector128.Create(scalar)).AsInt64();
            return result;
        }

        public static readonly MethodInfo FromScalarU64Method =
            GetMethod(nameof(FromScalarU64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) FromScalarF64(double scalar)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Create(scalar)).AsInt64();
            result.Item2 = (Vector128.Create(scalar)).AsInt64();
            return result;
        }

        public static readonly MethodInfo FromScalarF64Method =
            GetMethod(nameof(FromScalarF64));


        #endregion

        #region Select Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> Select32(
            Vector128<int> mask,
            Vector128<int> left,
            Vector128<int> right) =>
            Vector128.ConditionalSelect(mask, right, left);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) Select64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) left,
            (Vector128<long>, Vector128<long>) right)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.ConditionalSelect(Vector128.WidenLower(mask), right.Item1, left.Item1);
            result.Item2 = Vector128.ConditionalSelect(Vector128.WidenUpper(mask), right.Item2, left.Item2);
            return result;
        }

        public static readonly MethodInfo Select32Method = GetMethod(nameof(Select32));
        public static readonly MethodInfo Select64Method = GetMethod(nameof(Select64));

        #endregion

        #region Math

        // exp, log, sin and their relatives of 32 bit lanes. .NET's own vector versions stop at an error of about one unit in the last place, exp(0) is 1.0000001 there. These compute in 64 bit floats
        // with terms enough for the result to be the nearest float but for one input in many thousands. What one of them does not know it leaves to the function for one lane (false),
        // for that lane only: a lane's result must not depend on what its neighbours have. .NET's functions round differently, so a kernel with one of these never runs as .NET code (HasOwnFunction).
        internal static bool HasOwnFunction(UnaryArithmeticKind kind) =>
            kind is UnaryArithmeticKind.ExpF or UnaryArithmeticKind.Exp2F or UnaryArithmeticKind.LogF or UnaryArithmeticKind.Log2F or UnaryArithmeticKind.Log10F or UnaryArithmeticKind.SinF or UnaryArithmeticKind.CosF or UnaryArithmeticKind.TanhF;

        internal static bool HasOwnFunction(BinaryArithmeticKind kind) =>
            kind is BinaryArithmeticKind.PowF;

        // 2^z, |z| < 1000: z = n + f, |f| <= 1/2, 2^f by its series
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<double> PowerOfTwo(Vector128<double> z)
        {
            var magic = Vector128.Create(6755399441055744.0);
            var n = z + magic;
            var f = z - (n - magic);
            var f2 = f * f;
            var f4 = f2 * f2;
            var f8 = f4 * f4;
            var p = Vector128.MultiplyAddEstimate(f8, Vector128.MultiplyAddEstimate(Vector128.Create(7.054911620801121e-09), f2, Vector128.MultiplyAddEstimate(Vector128.Create(1.0178086009239696e-07), f, Vector128.Create(1.3215486790144305e-06))), Vector128.MultiplyAddEstimate(f4, Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.Create(1.5252733804059838e-05), f, Vector128.Create(0.00015403530393381606)), f2, Vector128.MultiplyAddEstimate(Vector128.Create(0.0013333558146428441), f, Vector128.Create(0.009618129107628477))), Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.Create(0.055504108664821576), f, Vector128.Create(0.2402265069591007)), f2, Vector128.MultiplyAddEstimate(Vector128.Create(0.6931471805599453), f, Vector128.Create(1.0)))));
            return (p.AsInt64() + (n.AsInt64() << 52)).AsDouble();
        }

        // ln x of a positive finite float: x = 2^k m, sqrt(1/2) <= m < sqrt(2). Adds k * scaleOfTwo to ln m * scale
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<double> Logarithm(Vector128<double> x, double scaleOfTwo, double scale)
        {
            // (the exponent stays biased, so that the shift needs no sign)
            var biased = (x.AsInt64() + Vector128.Create(0x3FF0000000000000L - 0x3FE6A09E667F3BCDL)) >>> 52;
            var m = (x.AsInt64() - ((biased - Vector128.Create(1023L)) << 52)).AsDouble();
            var k = (biased | Vector128.Create(0x4330000000000000L)).AsDouble() - Vector128.Create(4503599627370496.0 + 1023);
            var s = (m - Vector128<double>.One) / (m + Vector128<double>.One);
            var s2 = s * s;
            var s4 = s2 * s2;
            var s8 = s4 * s4;
            var p = Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(s8, Vector128.MultiplyAddEstimate(Vector128.Create(0.11764705882352941), s4, Vector128.MultiplyAddEstimate(Vector128.Create(0.13333333333333333), s2, Vector128.Create(0.15384615384615385))), Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.Create(0.18181818181818182), s2, Vector128.Create(0.2222222222222222)), s4, Vector128.MultiplyAddEstimate(Vector128.Create(0.2857142857142857), s2, Vector128.Create(0.4)))), s4, Vector128.MultiplyAddEstimate(Vector128.Create(0.6666666666666666), s2, Vector128.Create(2.0)));
            return Vector128.MultiplyAddEstimate(k, Vector128.Create(scaleOfTwo), p * s * Vector128.Create(scale));
        }

        // sin (turn 0) or cos (turn 1) of |x| <= 2^20: x = n pi/2 + r
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<double> SineOf(Vector128<double> x, long turn)
        {
            var magic = Vector128.Create(6755399441055744.0);
            var turns = Vector128.MultiplyAddEstimate(x, Vector128.Create(0.6366197723675814), magic);
            var n = turns - magic;
            // (33 bits of pi/2, times n without an error, and the rest)
            var r = x - n * Vector128.Create(1.5707963267341256) - n * Vector128.Create(6.077100506506192e-11);
            var r2 = r * r;
            var quarter = turns.AsInt64() + Vector128.Create(turn);
            var sine = Vector128.MultiplyAddEstimate(r * r2, Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.Create(1.6059043836821613e-10), r2, Vector128.Create(-2.505210838544172e-08)), r2, Vector128.Create(2.7557319223985893e-06)), r2, Vector128.Create(-0.0001984126984126984)), r2, Vector128.Create(0.008333333333333333)), r2, Vector128.Create(-0.16666666666666666)), r);
            var cosine = Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.MultiplyAddEstimate(Vector128.Create(-1.1470745597729725e-11), r2, Vector128.Create(2.08767569878681e-09)), r2, Vector128.Create(-2.755731922398589e-07)), r2, Vector128.Create(2.48015873015873e-05)), r2, Vector128.Create(-0.001388888888888889)), r2, Vector128.Create(0.041666666666666664)), r2, Vector128.Create(-0.5)), r2, Vector128.Create(1.0));
            var odd = Vector128.Equals(quarter & Vector128<long>.One, Vector128<long>.One).AsDouble();
            var sign = ((quarter & Vector128.Create(2L)) << 62).AsDouble();
            return Vector128.ConditionalSelect(odd, cosine, sine) ^ sign;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryPowerOf(Vector128<float> x, double scale, float inside, float zero, float infinity, out Vector128<float> result)
        {
            result = Vector128.Narrow(
                PowerOfTwo(Vector128.WidenLower(x) * Vector128.Create(scale)),
                PowerOfTwo(Vector128.WidenUpper(x) * Vector128.Create(scale)));
            if (!Vector128.LessThanAll(Vector128.Abs(x), Vector128.Create(inside)))
            {
                result = Vector128.ConditionalSelect(Vector128.GreaterThan(x, Vector128.Create(infinity)), Vector128.Create(float.PositiveInfinity), result);
                result = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128.Create(zero)), Vector128<float>.Zero, result);
                result = Vector128.ConditionalSelect(Vector128.Equals(x, x), result, x);
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryExpF(Vector128<float> x, out Vector128<float> result) =>
            TryPowerOf(x, 1.4426950408889634, 87f, -104f, 89f, out result);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryExp2F(Vector128<float> x, out Vector128<float> result) =>
            TryPowerOf(x, 1.0, 126f, -151f, 129f, out result);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryLogarithm(Vector128<float> x, double scaleOfTwo, double scale, out Vector128<float> result)
        {
            result = Vector128.Narrow(
                Logarithm(Vector128.WidenLower(x), scaleOfTwo, scale),
                Logarithm(Vector128.WidenUpper(x), scaleOfTwo, scale));
            if (!(Vector128.GreaterThanAll(x, Vector128<float>.Zero) && Vector128.LessThanAll(x, Vector128.Create(float.PositiveInfinity))))
            {
                // Zero of both signs, negative numbers, and infinity or not a number, which stay what they are
                result = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128.Create(float.PositiveInfinity)), result, x);
                result = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128<float>.Zero), Vector128.Create(float.NaN), result);
                result = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<float>.Zero), Vector128.Create(float.NegativeInfinity), result);
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryLogF(Vector128<float> x, out Vector128<float> result) => TryLogarithm(x, 0.6931471805599453, 1.0, out result);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryLog2F(Vector128<float> x, out Vector128<float> result) => TryLogarithm(x, 1.0, 1.4426950408889634, out result);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryLog10F(Vector128<float> x, out Vector128<float> result) => TryLogarithm(x, 0.3010299956639812, 0.43429448190325176, out result);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TrySine(Vector128<float> x, long turn, out Vector128<float> result)
        {
            result = Vector128.Narrow(SineOf(Vector128.WidenLower(x), turn), SineOf(Vector128.WidenUpper(x), turn));
            return Vector128.LessThanAll(Vector128.Abs(x), Vector128.Create(1048576f));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> KnowsSinF(Vector128<float> x) => Vector128.LessThan(Vector128.Abs(x), Vector128.Create(1048576f));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> KnowsCosF(Vector128<float> x) => KnowsSinF(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TrySinF(Vector128<float> x, out Vector128<float> result)
        {
            bool isAll = TrySine(x, 0, out result);
            // (a zero keeps its sign)
            result = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<float>.Zero), x, result);
            return isAll;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryCosF(Vector128<float> x, out Vector128<float> result) => TrySine(x, 1, out result);

        // tanh x = (e^2x - 1) / (e^2x + 1), near zero by its series; from 20 on it is 1
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<double> HyperbolicTangent(Vector128<double> x)
        {
            var size = Vector128.Abs(x);
            var x2 = x * x;
            var near = Vector128.MultiplyAddEstimate(x * x2, Vector128.MultiplyAddEstimate(x2, Vector128.Create(0.13333333333333333), Vector128.Create(-0.3333333333333333)), x);
            var power = PowerOfTwo(Vector128.ConditionalSelect(Vector128.LessThan(size, Vector128.Create(20.0)), size, Vector128.Create(20.0)) * Vector128.Create(2.8853900817779268));
            var far = Vector128.CopySign((power - Vector128<double>.One) / (power + Vector128<double>.One), x);
            return Vector128.ConditionalSelect(Vector128.LessThan(size, Vector128.Create(0.00390625)), near, far);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryTanhF(Vector128<float> x, out Vector128<float> result)
        {
            result = Vector128.Narrow(HyperbolicTangent(Vector128.WidenLower(x)), HyperbolicTangent(Vector128.WidenUpper(x)));
            // Not a number stays what it is, and a zero keeps its sign
            result = Vector128.ConditionalSelect(Vector128.Equals(x, x) & ~Vector128.Equals(x, Vector128<float>.Zero), result, x);
            return true;
        }

        // x^y = 2^(y log2 x) for 0 <= x
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<double> PowerOf(Vector128<double> x, Vector128<double> y)
        {
            var z = y * Logarithm(x, 1.0, 1.4426950408889634);
            var most = Vector128.Create(200.0);
            z = Vector128.ConditionalSelect(Vector128.LessThan(z, most), z, most);
            return PowerOfTwo(Vector128.ConditionalSelect(Vector128.GreaterThan(z, -most), z, -most));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryPowF(Vector128<float> x, Vector128<float> y, out Vector128<float> result)
        {
            var infinity = Vector128.Create(float.PositiveInfinity);
            result = Vector128.Narrow(
                PowerOf(Vector128.WidenLower(x), Vector128.WidenLower(y)),
                PowerOf(Vector128.WidenUpper(x), Vector128.WidenUpper(y)));
            if (Vector128.EqualsAny(x, Vector128<float>.Zero))
            {
                var ofZero = Vector128.ConditionalSelect(Vector128.LessThan(y, Vector128<float>.Zero), infinity, Vector128.ConditionalSelect(Vector128.Equals(y, Vector128<float>.Zero), Vector128<float>.One, Vector128<float>.Zero));
                result = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<float>.Zero), ofZero, result);
            }
            return Vector128.EqualsAll(KnowsPowF(x, y).AsInt32(), Vector128<int>.AllBitsSet);
        }

        // (a zero with a sign gives a result with a sign for odd y: as a whole number a float without a sign is not negative)
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> KnowsPowF(Vector128<float> x, Vector128<float> y) =>
            Vector128.GreaterThanOrEqual(x.AsInt32(), Vector128<int>.Zero).AsSingle() &
            Vector128.LessThan(x, Vector128.Create(float.PositiveInfinity)) &
            Vector128.LessThan(Vector128.Abs(y), Vector128.Create(float.PositiveInfinity));

        #endregion

        #region Unary Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> NegI32(
            Vector128<int> warp)
        {
            return -warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> NegU32(
            Vector128<int> warp)
        {
            return (-warp.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> NegF32(
            Vector128<int> warp)
        {
            return (-warp.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) NegI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = -warp.Item1;
            result.Item2 = -warp.Item2;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) NegU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (-warp.Item1.AsUInt64()).AsInt64();
            result.Item2 = (-warp.Item2.AsUInt64()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) NegF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (-warp.Item1.AsDouble()).AsInt64();
            result.Item2 = (-warp.Item2.AsDouble()).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> NotI32(
            Vector128<int> warp)
        {
            return ~warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> NotU32(
            Vector128<int> warp)
        {
            return (~warp.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) NotI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = ~warp.Item1;
            result.Item2 = ~warp.Item2;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) NotU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (~warp.Item1.AsUInt64()).AsInt64();
            result.Item2 = (~warp.Item2.AsUInt64()).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AbsI32(
            Vector128<int> warp)
        {
            return Vector128.Abs(warp);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AbsU32(
            Vector128<int> warp)
        {
            return (Vector128.Abs(warp.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AbsF32(
            Vector128<int> warp)
        {
            return (Vector128.Abs(warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AbsI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Abs(warp.Item1);
            result.Item2 = Vector128.Abs(warp.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AbsU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Abs(warp.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Abs(warp.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AbsF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Abs(warp.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Abs(warp.Item2.AsDouble())).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> PopCI32(
            Vector128<int> warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.PopCount(value.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.GetElement(1)), IntrinsicMath.BitOperations.PopCount(value.GetElement(2)), IntrinsicMath.BitOperations.PopCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> PopCU32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.PopCount(value.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.GetElement(1)), IntrinsicMath.BitOperations.PopCount(value.GetElement(2)), IntrinsicMath.BitOperations.PopCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> PopCI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.PopCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.PopCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.Item2.GetElement(1)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> PopCU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToU64(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.PopCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.PopCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.PopCount(value.Item2.GetElement(1)));
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CLZI32(
            Vector128<int> warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(1)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(2)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CLZU32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(1)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(2)), IntrinsicMath.BitOperations.LeadingZeroCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CLZI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.LeadingZeroCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item2.GetElement(1)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CLZU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToU64(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.LeadingZeroCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.LeadingZeroCount(value.Item2.GetElement(1)));
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CTZI32(
            Vector128<int> warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(1)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(2)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CTZU32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(1)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(2)), IntrinsicMath.BitOperations.TrailingZeroCount(value.GetElement(3)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CTZI64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = warp;
            var result = Vector128.Create(IntrinsicMath.BitOperations.TrailingZeroCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item2.GetElement(1)));
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CTZU64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToU64(warp);
            var result = Vector128.Create(IntrinsicMath.BitOperations.TrailingZeroCount(value.Item1.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item1.GetElement(1)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item2.GetElement(0)), IntrinsicMath.BitOperations.TrailingZeroCount(value.Item2.GetElement(1)));
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> RcpFF32(
            Vector128<int> warp)
        {
            return (RcpImpl(warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RcpFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (RcpImpl(warp.Item1.AsDouble())).AsInt64();
            result.Item2 = (RcpImpl(warp.Item2.AsDouble())).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsNaNFF32(
            Vector128<int> warp)
        {
            return (~Vector128.Equals(warp.AsSingle(), warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsNaNFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return Vector128.Narrow((~Vector128.Equals(warp.Item1.AsDouble(), warp.Item1.AsDouble())).AsInt64(), (~Vector128.Equals(warp.Item2.AsDouble(), warp.Item2.AsDouble())).AsInt64());
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsInfFF32(
            Vector128<int> warp)
        {
            return (Vector128.Equals(Vector128.Abs(warp.AsSingle()), Vector128.Create(float.PositiveInfinity))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsInfFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return Vector128.Narrow((Vector128.Equals(Vector128.Abs(warp.Item1.AsDouble()), Vector128.Create(double.PositiveInfinity))).AsInt64(), (Vector128.Equals(Vector128.Abs(warp.Item2.AsDouble()), Vector128.Create(double.PositiveInfinity))).AsInt64());
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsFinFF32(
            Vector128<int> warp)
        {
            return (Vector128.LessThan(Vector128.Abs(warp.AsSingle()), Vector128.Create(float.PositiveInfinity))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> IsFinFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return Vector128.Narrow((Vector128.LessThan(Vector128.Abs(warp.Item1.AsDouble()), Vector128.Create(double.PositiveInfinity))).AsInt64(), (Vector128.LessThan(Vector128.Abs(warp.Item2.AsDouble()), Vector128.Create(double.PositiveInfinity))).AsInt64());
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SqrtFF32(
            Vector128<int> warp)
        {
            return (Vector128.Sqrt(warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SqrtFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Sqrt(warp.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Sqrt(warp.Item2.AsDouble())).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> RsqrtFF32(
            Vector128<int> warp)
        {
            return (RcpImpl(Vector128.Sqrt(warp.AsSingle()))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RsqrtFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (RcpImpl(Vector128.Sqrt(warp.Item1.AsDouble()))).AsInt64();
            result.Item2 = (RcpImpl(Vector128.Sqrt(warp.Item2.AsDouble()))).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> AsinFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Asin(value.GetElement(0)), IntrinsicMath.CPUOnly.Asin(value.GetElement(1)), IntrinsicMath.CPUOnly.Asin(value.GetElement(2)), IntrinsicMath.CPUOnly.Asin(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) AsinFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Asin(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Asin(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Asin(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Asin(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> SinFF32(
            Vector128<int> warp)
        {
            if (TrySinF(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Sin(value.GetElement(0)), IntrinsicMath.CPUOnly.Sin(value.GetElement(1)), IntrinsicMath.CPUOnly.Sin(value.GetElement(2)), IntrinsicMath.CPUOnly.Sin(value.GetElement(3)));
            result = Vector128.ConditionalSelect(KnowsSinF(warp.AsSingle()), results, result);
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) SinFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Sin(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Sin(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Sin(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Sin(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> SinhFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Sinh(value.GetElement(0)), IntrinsicMath.CPUOnly.Sinh(value.GetElement(1)), IntrinsicMath.CPUOnly.Sinh(value.GetElement(2)), IntrinsicMath.CPUOnly.Sinh(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) SinhFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Sinh(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Sinh(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Sinh(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Sinh(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> AcosFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Acos(value.GetElement(0)), IntrinsicMath.CPUOnly.Acos(value.GetElement(1)), IntrinsicMath.CPUOnly.Acos(value.GetElement(2)), IntrinsicMath.CPUOnly.Acos(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) AcosFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Acos(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Acos(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Acos(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Acos(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> CosFF32(
            Vector128<int> warp)
        {
            if (TryCosF(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Cos(value.GetElement(0)), IntrinsicMath.CPUOnly.Cos(value.GetElement(1)), IntrinsicMath.CPUOnly.Cos(value.GetElement(2)), IntrinsicMath.CPUOnly.Cos(value.GetElement(3)));
            result = Vector128.ConditionalSelect(KnowsCosF(warp.AsSingle()), results, result);
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) CosFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Cos(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Cos(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Cos(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Cos(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> CoshFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Cosh(value.GetElement(0)), IntrinsicMath.CPUOnly.Cosh(value.GetElement(1)), IntrinsicMath.CPUOnly.Cosh(value.GetElement(2)), IntrinsicMath.CPUOnly.Cosh(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) CoshFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Cosh(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Cosh(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Cosh(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Cosh(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> TanFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Tan(value.GetElement(0)), IntrinsicMath.CPUOnly.Tan(value.GetElement(1)), IntrinsicMath.CPUOnly.Tan(value.GetElement(2)), IntrinsicMath.CPUOnly.Tan(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) TanFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Tan(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Tan(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Tan(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Tan(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> TanhFF32(
            Vector128<int> warp)
        {
            if (TryTanhF(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Tanh(value.GetElement(0)), IntrinsicMath.CPUOnly.Tanh(value.GetElement(1)), IntrinsicMath.CPUOnly.Tanh(value.GetElement(2)), IntrinsicMath.CPUOnly.Tanh(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) TanhFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Tanh(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Tanh(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Tanh(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Tanh(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> AtanFF32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Atan(value.GetElement(0)), IntrinsicMath.CPUOnly.Atan(value.GetElement(1)), IntrinsicMath.CPUOnly.Atan(value.GetElement(2)), IntrinsicMath.CPUOnly.Atan(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) AtanFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Atan(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Atan(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Atan(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Atan(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> ExpFF32(
            Vector128<int> warp)
        {
            if (TryExpF(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Exp(value.GetElement(0)), IntrinsicMath.CPUOnly.Exp(value.GetElement(1)), IntrinsicMath.CPUOnly.Exp(value.GetElement(2)), IntrinsicMath.CPUOnly.Exp(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) ExpFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Exp(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Exp(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Exp(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Exp(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> Exp2FF32(
            Vector128<int> warp)
        {
            if (TryExp2F(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Exp2(value.GetElement(0)), IntrinsicMath.CPUOnly.Exp2(value.GetElement(1)), IntrinsicMath.CPUOnly.Exp2(value.GetElement(2)), IntrinsicMath.CPUOnly.Exp2(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) Exp2FF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Exp2(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Exp2(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Exp2(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Exp2(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> FloorFF32(
            Vector128<int> warp)
        {
            return (Vector128.Floor(warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) FloorFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Floor(warp.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Floor(warp.Item2.AsDouble())).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CeilingFF32(
            Vector128<int> warp)
        {
            return (Vector128.Ceiling(warp.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) CeilingFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Ceiling(warp.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Ceiling(warp.Item2.AsDouble())).AsInt64();
            return result;
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> LogFF32(
            Vector128<int> warp)
        {
            if (TryLogF(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Log(value.GetElement(0)), IntrinsicMath.CPUOnly.Log(value.GetElement(1)), IntrinsicMath.CPUOnly.Log(value.GetElement(2)), IntrinsicMath.CPUOnly.Log(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) LogFF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Log(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Log(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Log(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Log(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> Log2FF32(
            Vector128<int> warp)
        {
            if (TryLog2F(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Log2(value.GetElement(0)), IntrinsicMath.CPUOnly.Log2(value.GetElement(1)), IntrinsicMath.CPUOnly.Log2(value.GetElement(2)), IntrinsicMath.CPUOnly.Log2(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) Log2FF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Log2(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Log2(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Log2(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Log2(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }


        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> Log10FF32(
            Vector128<int> warp)
        {
            if (TryLog10F(warp.AsSingle(), out var results))
                return results.AsInt32();
            var value = CastIToF32(warp);
            var result = Vector128.Create(IntrinsicMath.CPUOnly.Log10(value.GetElement(0)), IntrinsicMath.CPUOnly.Log10(value.GetElement(1)), IntrinsicMath.CPUOnly.Log10(value.GetElement(2)), IntrinsicMath.CPUOnly.Log10(value.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) Log10FF64(
            (Vector128<long>, Vector128<long>) warp)
        {
            var value = CastIToF64(warp);
            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Log10(value.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Log10(value.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Log10(value.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Log10(value.Item2.GetElement(1))));
            return CastFToI64(result);
        }



        private static readonly Dictionary<
            (UnaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            UnaryOperations32 = new();
        private static readonly Dictionary<
            (UnaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            UnaryOperations64 = new();

        private static void InitUnaryOperations()
        {
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.I),
                GetMethod(nameof(NegI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.U),
                GetMethod(nameof(NegU32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.F),
                GetMethod(nameof(NegF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.I),
                GetMethod(nameof(NegI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.U),
                GetMethod(nameof(NegU64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.Neg, VelocityWarpOperationMode.F),
                GetMethod(nameof(NegF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Not, VelocityWarpOperationMode.I),
                GetMethod(nameof(NotI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Not, VelocityWarpOperationMode.U),
                GetMethod(nameof(NotU32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Not, VelocityWarpOperationMode.I),
                GetMethod(nameof(NotI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.Not, VelocityWarpOperationMode.U),
                GetMethod(nameof(NotU64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.I),
                GetMethod(nameof(AbsI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.U),
                GetMethod(nameof(AbsU32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.F),
                GetMethod(nameof(AbsF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.I),
                GetMethod(nameof(AbsI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.U),
                GetMethod(nameof(AbsU64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.Abs, VelocityWarpOperationMode.F),
                GetMethod(nameof(AbsF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.PopC, VelocityWarpOperationMode.I),
                GetMethod(nameof(PopCI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.PopC, VelocityWarpOperationMode.U),
                GetMethod(nameof(PopCU32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.PopC, VelocityWarpOperationMode.I),
                GetMethod(nameof(PopCI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.PopC, VelocityWarpOperationMode.U),
                GetMethod(nameof(PopCU64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CLZ, VelocityWarpOperationMode.I),
                GetMethod(nameof(CLZI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CLZ, VelocityWarpOperationMode.U),
                GetMethod(nameof(CLZU32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.CLZ, VelocityWarpOperationMode.I),
                GetMethod(nameof(CLZI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.CLZ, VelocityWarpOperationMode.U),
                GetMethod(nameof(CLZU64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CTZ, VelocityWarpOperationMode.I),
                GetMethod(nameof(CTZI32)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CTZ, VelocityWarpOperationMode.U),
                GetMethod(nameof(CTZU32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.CTZ, VelocityWarpOperationMode.I),
                GetMethod(nameof(CTZI64)));
            UnaryOperations64.Add(
                (UnaryArithmeticKind.CTZ, VelocityWarpOperationMode.U),
                GetMethod(nameof(CTZU64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.RcpF, VelocityWarpOperationMode.F),
                GetMethod(nameof(RcpFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.RcpF, VelocityWarpOperationMode.F),
                GetMethod(nameof(RcpFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.IsNaNF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsNaNFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.IsNaNF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsNaNFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.IsInfF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsInfFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.IsInfF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsInfFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.IsFinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsFinFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.IsFinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(IsFinFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.SqrtF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SqrtFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.SqrtF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SqrtFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.RsqrtF, VelocityWarpOperationMode.F),
                GetMethod(nameof(RsqrtFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.RsqrtF, VelocityWarpOperationMode.F),
                GetMethod(nameof(RsqrtFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.AsinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AsinFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.AsinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AsinFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.SinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SinFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.SinF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SinFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.SinhF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SinhFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.SinhF, VelocityWarpOperationMode.F),
                GetMethod(nameof(SinhFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.AcosF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AcosFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.AcosF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AcosFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CosF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CosFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.CosF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CosFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CoshF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CoshFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.CoshF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CoshFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.TanF, VelocityWarpOperationMode.F),
                GetMethod(nameof(TanFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.TanF, VelocityWarpOperationMode.F),
                GetMethod(nameof(TanFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.TanhF, VelocityWarpOperationMode.F),
                GetMethod(nameof(TanhFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.TanhF, VelocityWarpOperationMode.F),
                GetMethod(nameof(TanhFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.AtanF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AtanFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.AtanF, VelocityWarpOperationMode.F),
                GetMethod(nameof(AtanFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.ExpF, VelocityWarpOperationMode.F),
                GetMethod(nameof(ExpFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.ExpF, VelocityWarpOperationMode.F),
                GetMethod(nameof(ExpFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Exp2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Exp2FF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Exp2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Exp2FF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.FloorF, VelocityWarpOperationMode.F),
                GetMethod(nameof(FloorFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.FloorF, VelocityWarpOperationMode.F),
                GetMethod(nameof(FloorFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.CeilingF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CeilingFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.CeilingF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CeilingFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.LogF, VelocityWarpOperationMode.F),
                GetMethod(nameof(LogFF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.LogF, VelocityWarpOperationMode.F),
                GetMethod(nameof(LogFF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Log2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Log2FF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Log2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Log2FF64)));
            UnaryOperations32.Add(
                (UnaryArithmeticKind.Log10F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Log10FF32)));

            UnaryOperations64.Add(
                (UnaryArithmeticKind.Log10F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Log10FF64)));
        }

        public static MethodInfo GetUnaryOperation32(
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => UnaryOperations32[(kind, mode)];
        public static MethodInfo GetUnaryOperation64(
            UnaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => UnaryOperations64[(kind, mode)];

        #endregion

        /// <summary>
        /// The divisor of an integer division or remainder with every zero lane replaced by one. A SIMD warp executes ALL of its lanes, also the ones whose
        /// result is never used (the tail of the last warp, lanes switched off by divergent control flow): their operands are whatever the registers held, often
        /// zero, and a zero divisor in any lane makes the vector division throw <see cref="DivideByZeroException"/> for the whole warp. The lanes that matter are
        /// not changed (an active lane dividing by zero is undefined on every GPU backend).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<T> NonZeroDivisor<T>(Vector128<T> value)
            where T : struct =>
            Vector128.ConditionalSelect(
                Vector128.Equals(value, Vector128<T>.Zero),
                Vector128<T>.One,
                value);

        /// <summary>The 64-bit lane pair form of <see cref="NonZeroDivisor{T}(Vector128{T})"/>.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<T>, Vector128<T>) NonZeroDivisor<T>(
            (Vector128<T>, Vector128<T>) value)
            where T : struct =>
            (NonZeroDivisor(value.Item1), NonZeroDivisor(value.Item2));

        /// <summary>
        /// The divisor of a signed integer division or remainder with every zero lane, and every -1 lane whose dividend is MinValue, replaced by one: a
        /// vector division throws <see cref="OverflowException"/> for MinValue / -1 in any lane, the unused ones included (see
        /// <see cref="NonZeroDivisor{T}(Vector128{T})"/>). MinValue / 1 = MinValue and MinValue % 1 = 0 are the two's complement results of MinValue / -1.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SafeSignedDivisor(Vector128<int> left, Vector128<int> right) =>
            Vector128.ConditionalSelect(
                Vector128.Equals(right, Vector128<int>.Zero) |
                    (Vector128.Equals(right, Vector128<int>.AllBitsSet) &
                    Vector128.Equals(left, Vector128.Create(int.MinValue))),
                Vector128<int>.One,
                right);

        /// <summary>The 64-bit form of <see cref="SafeSignedDivisor(Vector128{int}, Vector128{int})"/>.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<long> SafeSignedDivisor(Vector128<long> left, Vector128<long> right) =>
            Vector128.ConditionalSelect(
                Vector128.Equals(right, Vector128<long>.Zero) |
                    (Vector128.Equals(right, Vector128<long>.AllBitsSet) &
                    Vector128.Equals(left, Vector128.Create(long.MinValue))),
                Vector128<long>.One,
                right);

        /// <summary>The 64-bit lane pair form of <see cref="SafeSignedDivisor(Vector128{long}, Vector128{long})"/>.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SafeSignedDivisor(
            (Vector128<long>, Vector128<long>) left,
            (Vector128<long>, Vector128<long>) right) =>
            (SafeSignedDivisor(left.Item1, right.Item1), SafeSignedDivisor(left.Item2, right.Item2));

        #region Binary Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AddI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return first + second;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AddU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsUInt32() + second.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AddF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsSingle() + second.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AddI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = first.Item1 + second.Item1;
            result.Item2 = first.Item2 + second.Item2;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AddU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsUInt64() + second.Item1.AsUInt64()).AsInt64();
            result.Item2 = (first.Item2.AsUInt64() + second.Item2.AsUInt64()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AddF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsDouble() + second.Item1.AsDouble()).AsInt64();
            result.Item2 = (first.Item2.AsDouble() + second.Item2.AsDouble()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return first - second;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsUInt32() - second.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsSingle() - second.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = first.Item1 - second.Item1;
            result.Item2 = first.Item2 - second.Item2;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsUInt64() - second.Item1.AsUInt64()).AsInt64();
            result.Item2 = (first.Item2.AsUInt64() - second.Item2.AsUInt64()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsDouble() - second.Item1.AsDouble()).AsInt64();
            result.Item2 = (first.Item2.AsDouble() - second.Item2.AsDouble()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MulI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return first * second;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MulU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsUInt32() * second.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MulF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (first.AsSingle() * second.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MulI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = first.Item1 * second.Item1;
            result.Item2 = first.Item2 * second.Item2;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MulU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsUInt64() * second.Item1.AsUInt64()).AsInt64();
            result.Item2 = (first.Item2.AsUInt64() * second.Item2.AsUInt64()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MulF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (first.Item1.AsDouble() * second.Item1.AsDouble()).AsInt64();
            result.Item2 = (first.Item2.AsDouble() * second.Item2.AsDouble()).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DivI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = first;
            var right = SafeSignedDivisor(left, second);

            var result = left / right;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DivU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToU32(first);
            var right = NonZeroDivisor(CastIToU32(second));

            var result = left / right;
            return CastUToI32(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> DivF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            var result = left / right;
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) DivI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = first;
            var right = SafeSignedDivisor(left, second);

            var result = (
                left.Item1 / right.Item1,
                left.Item2 / right.Item2);

            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) DivU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToU64(first);
            var right = NonZeroDivisor(CastIToU64(second));

            var result = (
                left.Item1 / right.Item1,
                left.Item2 / right.Item2);

            return CastUToI64(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) DivF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            var result = (
                left.Item1 / right.Item1,
                left.Item2 / right.Item2);

            return CastFToI64(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> RemI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = first;
            var right = SafeSignedDivisor(left, second);

            var result = left - left / right * right;
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> RemU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToU32(first);
            var right = NonZeroDivisor(CastIToU32(second));

            var result = left - left / right * right;
            return CastUToI32(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> RemF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            // x - x / y * y has no truncation: a float remainder is the IEEE fmod of every lane (what the CPU backend computes)
            var result = Vector128.Create(left.GetElement(0) % right.GetElement(0), left.GetElement(1) % right.GetElement(1), left.GetElement(2) % right.GetElement(2), left.GetElement(3) % right.GetElement(3));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RemI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = first;
            var right = SafeSignedDivisor(left, second);

            var result = (
                left.Item1 - left.Item1 / right.Item1 * right.Item1,
                left.Item2 - left.Item2 / right.Item2 * right.Item2);

            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RemU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToU64(first);
            var right = NonZeroDivisor(CastIToU64(second));

            var result = (
                left.Item1 - left.Item1 / right.Item1 * right.Item1,
                left.Item2 - left.Item2 / right.Item2 * right.Item2);

            return CastUToI64(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) RemF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            // x - x / y * y has no truncation: a float remainder is the IEEE fmod of every lane (what the CPU backend computes)
            var result = (Vector128.Create(left.Item1.GetElement(0) % right.Item1.GetElement(0), left.Item1.GetElement(1) % right.Item1.GetElement(1)), Vector128.Create(left.Item2.GetElement(0) % right.Item2.GetElement(0), left.Item2.GetElement(1) % right.Item2.GetElement(1)));

            return CastFToI64(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AndI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return Vector128.BitwiseAnd(first, second);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> AndU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.BitwiseAnd(first.AsUInt32(), second.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AndI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.BitwiseAnd(first.Item1, second.Item1);
            result.Item2 = Vector128.BitwiseAnd(first.Item2, second.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) AndU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.BitwiseAnd(first.Item1.AsUInt64(), second.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.BitwiseAnd(first.Item2.AsUInt64(), second.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> OrI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return Vector128.BitwiseOr(first, second);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> OrU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.BitwiseOr(first.AsUInt32(), second.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) OrI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.BitwiseOr(first.Item1, second.Item1);
            result.Item2 = Vector128.BitwiseOr(first.Item2, second.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) OrU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.BitwiseOr(first.Item1.AsUInt64(), second.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.BitwiseOr(first.Item2.AsUInt64(), second.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> XorI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return Vector128.Xor(first, second);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> XorU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.Xor(first.AsUInt32(), second.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) XorI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Xor(first.Item1, second.Item1);
            result.Item2 = Vector128.Xor(first.Item2, second.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) XorU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Xor(first.Item1.AsUInt64(), second.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Xor(first.Item2.AsUInt64(), second.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShlI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            // C# takes the count modulo 32, the instruction shifts everything out from 32 on
            return Avx2.IsSupported
                ? Avx2.ShiftLeftLogicalVariable(first, second.AsUInt32() & Vector128.Create(31U))
                : Vector128.Create(first.GetElement(0) << (int)second.GetElement(0), first.GetElement(1) << (int)second.GetElement(1), first.GetElement(2) << (int)second.GetElement(2), first.GetElement(3) << (int)second.GetElement(3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShlU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            // C# takes the count modulo 32, the instruction shifts everything out from 32 on
            return Avx2.IsSupported
                ? (Avx2.ShiftLeftLogicalVariable(first.AsUInt32(), second.AsUInt32() & Vector128.Create(31U))).AsInt32()
                : (Vector128.Create(first.AsUInt32().GetElement(0) << (int)second.AsUInt32().GetElement(0), first.AsUInt32().GetElement(1) << (int)second.AsUInt32().GetElement(1), first.AsUInt32().GetElement(2) << (int)second.AsUInt32().GetElement(2), first.AsUInt32().GetElement(3) << (int)second.AsUInt32().GetElement(3))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShlI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            if (Avx2.IsSupported)
            {
                result.Item1 = Avx2.ShiftLeftLogicalVariable(first.Item1, second.Item1.AsUInt64() & Vector128.Create(63UL));
                result.Item2 = Avx2.ShiftLeftLogicalVariable(first.Item2, second.Item2.AsUInt64() & Vector128.Create(63UL));
            }
            else
            {
                result.Item1 = Vector128.Create(first.Item1.GetElement(0) << (int)second.Item1.GetElement(0), first.Item1.GetElement(1) << (int)second.Item1.GetElement(1));
                result.Item2 = Vector128.Create(first.Item2.GetElement(0) << (int)second.Item2.GetElement(0), first.Item2.GetElement(1) << (int)second.Item2.GetElement(1));
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShlU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            if (Avx2.IsSupported)
            {
                result.Item1 = (Avx2.ShiftLeftLogicalVariable(first.Item1.AsUInt64(), second.Item1.AsUInt64() & Vector128.Create(63UL))).AsInt64();
                result.Item2 = (Avx2.ShiftLeftLogicalVariable(first.Item2.AsUInt64(), second.Item2.AsUInt64() & Vector128.Create(63UL))).AsInt64();
            }
            else
            {
                result.Item1 = (Vector128.Create(first.Item1.AsUInt64().GetElement(0) << (int)second.Item1.AsUInt64().GetElement(0), first.Item1.AsUInt64().GetElement(1) << (int)second.Item1.AsUInt64().GetElement(1))).AsInt64();
                result.Item2 = (Vector128.Create(first.Item2.AsUInt64().GetElement(0) << (int)second.Item2.AsUInt64().GetElement(0), first.Item2.AsUInt64().GetElement(1) << (int)second.Item2.AsUInt64().GetElement(1))).AsInt64();
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShrI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            // C# takes the count modulo 32, the instruction shifts everything out from 32 on
            return Avx2.IsSupported
                ? Avx2.ShiftRightArithmeticVariable(first, second.AsUInt32() & Vector128.Create(31U))
                : Vector128.Create(first.GetElement(0) >> (int)second.GetElement(0), first.GetElement(1) >> (int)second.GetElement(1), first.GetElement(2) >> (int)second.GetElement(2), first.GetElement(3) >> (int)second.GetElement(3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShrU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            // C# takes the count modulo 32, the instruction shifts everything out from 32 on
            return Avx2.IsSupported
                ? (Avx2.ShiftRightLogicalVariable(first.AsUInt32(), second.AsUInt32() & Vector128.Create(31U))).AsInt32()
                : (Vector128.Create(first.AsUInt32().GetElement(0) >> (int)second.AsUInt32().GetElement(0), first.AsUInt32().GetElement(1) >> (int)second.AsUInt32().GetElement(1), first.AsUInt32().GetElement(2) >> (int)second.AsUInt32().GetElement(2), first.AsUInt32().GetElement(3) >> (int)second.AsUInt32().GetElement(3))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShrI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            // AVX2 has no arithmetic shift of 64 bit lanes: the bits of a negative value are flipped before and after a logical one
            (Vector128<long>, Vector128<long>) result;
            if (Avx2.IsSupported)
            {
                result.Item1 = Avx2.ShiftRightLogicalVariable(first.Item1 ^ Vector128.LessThan(first.Item1, Vector128<long>.Zero), second.Item1.AsUInt64() & Vector128.Create(63UL)) ^ Vector128.LessThan(first.Item1, Vector128<long>.Zero);
                result.Item2 = Avx2.ShiftRightLogicalVariable(first.Item2 ^ Vector128.LessThan(first.Item2, Vector128<long>.Zero), second.Item2.AsUInt64() & Vector128.Create(63UL)) ^ Vector128.LessThan(first.Item2, Vector128<long>.Zero);
            }
            else
            {
                result.Item1 = Vector128.Create(first.Item1.GetElement(0) >> (int)second.Item1.GetElement(0), first.Item1.GetElement(1) >> (int)second.Item1.GetElement(1));
                result.Item2 = Vector128.Create(first.Item2.GetElement(0) >> (int)second.Item2.GetElement(0), first.Item2.GetElement(1) >> (int)second.Item2.GetElement(1));
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShrU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            if (Avx2.IsSupported)
            {
                result.Item1 = (Avx2.ShiftRightLogicalVariable(first.Item1.AsUInt64(), second.Item1.AsUInt64() & Vector128.Create(63UL))).AsInt64();
                result.Item2 = (Avx2.ShiftRightLogicalVariable(first.Item2.AsUInt64(), second.Item2.AsUInt64() & Vector128.Create(63UL))).AsInt64();
            }
            else
            {
                result.Item1 = (Vector128.Create(first.Item1.AsUInt64().GetElement(0) >> (int)second.Item1.AsUInt64().GetElement(0), first.Item1.AsUInt64().GetElement(1) >> (int)second.Item1.AsUInt64().GetElement(1))).AsInt64();
                result.Item2 = (Vector128.Create(first.Item2.AsUInt64().GetElement(0) >> (int)second.Item2.AsUInt64().GetElement(0), first.Item2.AsUInt64().GetElement(1) >> (int)second.Item2.AsUInt64().GetElement(1))).AsInt64();
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MinI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return Vector128.Min(first, second);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MinU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.Min(first.AsUInt32(), second.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MinF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.Min(first.AsSingle(), second.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MinI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Min(first.Item1, second.Item1);
            result.Item2 = Vector128.Min(first.Item2, second.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MinU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Min(first.Item1.AsUInt64(), second.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Min(first.Item2.AsUInt64(), second.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MinF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Min(first.Item1.AsDouble(), second.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Min(first.Item2.AsDouble(), second.Item2.AsDouble())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MaxI32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return Vector128.Max(first, second);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MaxU32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.Max(first.AsUInt32(), second.AsUInt32())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MaxF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            return (Vector128.Max(first.AsSingle(), second.AsSingle())).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MaxI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Max(first.Item1, second.Item1);
            result.Item2 = Vector128.Max(first.Item2, second.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MaxU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Max(first.Item1.AsUInt64(), second.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Max(first.Item2.AsUInt64(), second.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MaxF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Max(first.Item1.AsDouble(), second.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.Max(first.Item2.AsDouble(), second.Item2.AsDouble())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> Atan2FF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            var result = Vector128.Create(IntrinsicMath.CPUOnly.Atan2(left.GetElement(0), right.GetElement(0)), IntrinsicMath.CPUOnly.Atan2(left.GetElement(1), right.GetElement(1)), IntrinsicMath.CPUOnly.Atan2(left.GetElement(2), right.GetElement(2)), IntrinsicMath.CPUOnly.Atan2(left.GetElement(3), right.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) Atan2FF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Atan2(left.Item1.GetElement(0), right.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Atan2(left.Item1.GetElement(1), right.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Atan2(left.Item2.GetElement(0), right.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Atan2(left.Item2.GetElement(1), right.Item2.GetElement(1))));

            return CastFToI64(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> PowFF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            if (TryPowF(first.AsSingle(), second.AsSingle(), out var results))
                return results.AsInt32();
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            var result = Vector128.Create(IntrinsicMath.CPUOnly.Pow(left.GetElement(0), right.GetElement(0)), IntrinsicMath.CPUOnly.Pow(left.GetElement(1), right.GetElement(1)), IntrinsicMath.CPUOnly.Pow(left.GetElement(2), right.GetElement(2)), IntrinsicMath.CPUOnly.Pow(left.GetElement(3), right.GetElement(3)));
            result = Vector128.ConditionalSelect(KnowsPowF(first.AsSingle(), second.AsSingle()), results, result);
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) PowFF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Pow(left.Item1.GetElement(0), right.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Pow(left.Item1.GetElement(1), right.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Pow(left.Item2.GetElement(0), right.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Pow(left.Item2.GetElement(1), right.Item2.GetElement(1))));

            return CastFToI64(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Vector128<int> BinaryLogFF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            var result = Vector128.Create(IntrinsicMath.CPUOnly.Log(left.GetElement(0), right.GetElement(0)), IntrinsicMath.CPUOnly.Log(left.GetElement(1), right.GetElement(1)), IntrinsicMath.CPUOnly.Log(left.GetElement(2), right.GetElement(2)), IntrinsicMath.CPUOnly.Log(left.GetElement(3), right.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        internal static (Vector128<long>, Vector128<long>) BinaryLogFF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            var result = (Vector128.Create(IntrinsicMath.CPUOnly.Log(left.Item1.GetElement(0), right.Item1.GetElement(0)), IntrinsicMath.CPUOnly.Log(left.Item1.GetElement(1), right.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CPUOnly.Log(left.Item2.GetElement(0), right.Item2.GetElement(0)), IntrinsicMath.CPUOnly.Log(left.Item2.GetElement(1), right.Item2.GetElement(1))));

            return CastFToI64(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CopySignFF32(
            Vector128<int> first,
            Vector128<int> second)
        {
            var left = CastIToF32(first);
            var right = CastIToF32(second);

            var result = Vector128.Create(IntrinsicMath.CopySign(left.GetElement(0), right.GetElement(0)), IntrinsicMath.CopySign(left.GetElement(1), right.GetElement(1)), IntrinsicMath.CopySign(left.GetElement(2), right.GetElement(2)), IntrinsicMath.CopySign(left.GetElement(3), right.GetElement(3)));
            return CastFToI32(result);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) CopySignFF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second)
        {
            var left = CastIToF64(first);
            var right = CastIToF64(second);

            var result = (Vector128.Create(IntrinsicMath.CopySign(left.Item1.GetElement(0), right.Item1.GetElement(0)), IntrinsicMath.CopySign(left.Item1.GetElement(1), right.Item1.GetElement(1))), Vector128.Create(IntrinsicMath.CopySign(left.Item2.GetElement(0), right.Item2.GetElement(0)), IntrinsicMath.CopySign(left.Item2.GetElement(1), right.Item2.GetElement(1))));

            return CastFToI64(result);
        }


        private static readonly Dictionary<
            (BinaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            BinaryOperations32 = new();
        private static readonly Dictionary<
            (BinaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            BinaryOperations64 = new();

        private static void InitBinaryOperations()
        {
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.I),
                GetMethod(nameof(AddI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.U),
                GetMethod(nameof(AddU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.F),
                GetMethod(nameof(AddF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.I),
                GetMethod(nameof(AddI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.U),
                GetMethod(nameof(AddU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Add, VelocityWarpOperationMode.F),
                GetMethod(nameof(AddF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.I),
                GetMethod(nameof(SubI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.U),
                GetMethod(nameof(SubU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.F),
                GetMethod(nameof(SubF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.I),
                GetMethod(nameof(SubI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.U),
                GetMethod(nameof(SubU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Sub, VelocityWarpOperationMode.F),
                GetMethod(nameof(SubF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.I),
                GetMethod(nameof(MulI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.U),
                GetMethod(nameof(MulU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.F),
                GetMethod(nameof(MulF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.I),
                GetMethod(nameof(MulI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.U),
                GetMethod(nameof(MulU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Mul, VelocityWarpOperationMode.F),
                GetMethod(nameof(MulF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.I),
                GetMethod(nameof(DivI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.U),
                GetMethod(nameof(DivU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.F),
                GetMethod(nameof(DivF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.I),
                GetMethod(nameof(DivI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.U),
                GetMethod(nameof(DivU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Div, VelocityWarpOperationMode.F),
                GetMethod(nameof(DivF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.I),
                GetMethod(nameof(RemI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.U),
                GetMethod(nameof(RemU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.F),
                GetMethod(nameof(RemF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.I),
                GetMethod(nameof(RemI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.U),
                GetMethod(nameof(RemU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Rem, VelocityWarpOperationMode.F),
                GetMethod(nameof(RemF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.And, VelocityWarpOperationMode.I),
                GetMethod(nameof(AndI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.And, VelocityWarpOperationMode.U),
                GetMethod(nameof(AndU32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.And, VelocityWarpOperationMode.I),
                GetMethod(nameof(AndI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.And, VelocityWarpOperationMode.U),
                GetMethod(nameof(AndU64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Or, VelocityWarpOperationMode.I),
                GetMethod(nameof(OrI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Or, VelocityWarpOperationMode.U),
                GetMethod(nameof(OrU32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Or, VelocityWarpOperationMode.I),
                GetMethod(nameof(OrI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Or, VelocityWarpOperationMode.U),
                GetMethod(nameof(OrU64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Xor, VelocityWarpOperationMode.I),
                GetMethod(nameof(XorI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Xor, VelocityWarpOperationMode.U),
                GetMethod(nameof(XorU32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Xor, VelocityWarpOperationMode.I),
                GetMethod(nameof(XorI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Xor, VelocityWarpOperationMode.U),
                GetMethod(nameof(XorU64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.I),
                GetMethod(nameof(ShlI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.U),
                GetMethod(nameof(ShlU32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.I),
                GetMethod(nameof(ShlI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.U),
                GetMethod(nameof(ShlU64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.I),
                GetMethod(nameof(ShrI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.U),
                GetMethod(nameof(ShrU32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.I),
                GetMethod(nameof(ShrI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.U),
                GetMethod(nameof(ShrU64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.I),
                GetMethod(nameof(MinI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.U),
                GetMethod(nameof(MinU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.F),
                GetMethod(nameof(MinF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.I),
                GetMethod(nameof(MinI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.U),
                GetMethod(nameof(MinU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Min, VelocityWarpOperationMode.F),
                GetMethod(nameof(MinF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.I),
                GetMethod(nameof(MaxI32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.U),
                GetMethod(nameof(MaxU32)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.F),
                GetMethod(nameof(MaxF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.I),
                GetMethod(nameof(MaxI64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.U),
                GetMethod(nameof(MaxU64)));
            BinaryOperations64.Add(
                (BinaryArithmeticKind.Max, VelocityWarpOperationMode.F),
                GetMethod(nameof(MaxF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.Atan2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Atan2FF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.Atan2F, VelocityWarpOperationMode.F),
                GetMethod(nameof(Atan2FF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.PowF, VelocityWarpOperationMode.F),
                GetMethod(nameof(PowFF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.PowF, VelocityWarpOperationMode.F),
                GetMethod(nameof(PowFF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.BinaryLogF, VelocityWarpOperationMode.F),
                GetMethod(nameof(BinaryLogFF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.BinaryLogF, VelocityWarpOperationMode.F),
                GetMethod(nameof(BinaryLogFF64)));
            BinaryOperations32.Add(
                (BinaryArithmeticKind.CopySignF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CopySignFF32)));

            BinaryOperations64.Add(
                (BinaryArithmeticKind.CopySignF, VelocityWarpOperationMode.F),
                GetMethod(nameof(CopySignFF64)));
        }

        public static MethodInfo GetBinaryOperation32(
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => BinaryOperations32[(kind, mode)];
        public static MethodInfo GetBinaryOperation64(
            BinaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => BinaryOperations64[(kind, mode)];

        #endregion

        #region Ternary Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddI32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            Vector128.Add(Vector128.Multiply(first, second), third);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddU32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            (Vector128.Add(Vector128.Multiply(first.AsUInt32(), second.AsUInt32()), third.AsUInt32())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddF32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            (Vector128.FusedMultiplyAdd(first.AsSingle(), second.AsSingle(), third.AsSingle())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Add(Vector128.Multiply(first.Item1, second.Item1), third.Item1);
            result.Item2 = Vector128.Add(Vector128.Multiply(first.Item2, second.Item2), third.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Add(Vector128.Multiply(first.Item1.AsUInt64(), second.Item1.AsUInt64()), third.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Add(Vector128.Multiply(first.Item2.AsUInt64(), second.Item2.AsUInt64()), third.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.FusedMultiplyAdd(first.Item1.AsDouble(), second.Item1.AsDouble(), third.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.FusedMultiplyAdd(first.Item2.AsDouble(), second.Item2.AsDouble(), third.Item2.AsDouble())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddEstimateI32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            Vector128.Add(Vector128.Multiply(first, second), third);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddEstimateU32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            (Vector128.Add(Vector128.Multiply(first.AsUInt32(), second.AsUInt32()), third.AsUInt32())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> MultiplyAddEstimateF32(
            Vector128<int> first,
            Vector128<int> second,
            Vector128<int> third) =>
            (Vector128.MultiplyAddEstimate(first.AsSingle(), second.AsSingle(), third.AsSingle())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddEstimateI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.Add(Vector128.Multiply(first.Item1, second.Item1), third.Item1);
            result.Item2 = Vector128.Add(Vector128.Multiply(first.Item2, second.Item2), third.Item2);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddEstimateU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.Add(Vector128.Multiply(first.Item1.AsUInt64(), second.Item1.AsUInt64()), third.Item1.AsUInt64())).AsInt64();
            result.Item2 = (Vector128.Add(Vector128.Multiply(first.Item2.AsUInt64(), second.Item2.AsUInt64()), third.Item2.AsUInt64())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) MultiplyAddEstimateF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second,
            (Vector128<long>, Vector128<long>) third)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.MultiplyAddEstimate(first.Item1.AsDouble(), second.Item1.AsDouble(), third.Item1.AsDouble())).AsInt64();
            result.Item2 = (Vector128.MultiplyAddEstimate(first.Item2.AsDouble(), second.Item2.AsDouble(), third.Item2.AsDouble())).AsInt64();
            return result;
        }


        private static readonly Dictionary<
            (TernaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            TernaryOperations32 = new();
        private static readonly Dictionary<
            (TernaryArithmeticKind, VelocityWarpOperationMode), MethodInfo>
            TernaryOperations64 = new();

        private static void InitTernaryOperations()
        {
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.I),
                GetMethod(nameof(MultiplyAddI32)));
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.U),
                GetMethod(nameof(MultiplyAddU32)));
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.F),
                GetMethod(nameof(MultiplyAddF32)));

            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.I),
                GetMethod(nameof(MultiplyAddI64)));
            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.U),
                GetMethod(nameof(MultiplyAddU64)));
            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.F),
                GetMethod(nameof(MultiplyAddF64)));
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.I),
                GetMethod(nameof(MultiplyAddEstimateI32)));
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.U),
                GetMethod(nameof(MultiplyAddEstimateU32)));
            TernaryOperations32.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.F),
                GetMethod(nameof(MultiplyAddEstimateF32)));

            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.I),
                GetMethod(nameof(MultiplyAddEstimateI64)));
            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.U),
                GetMethod(nameof(MultiplyAddEstimateU64)));
            TernaryOperations64.Add(
                (TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.F),
                GetMethod(nameof(MultiplyAddEstimateF64)));
        }

        public static MethodInfo GetTernaryOperation32(
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => TernaryOperations32[(kind, mode)];
        public static MethodInfo GetTernaryOperation64(
            TernaryArithmeticKind kind,
            VelocityWarpOperationMode mode) => TernaryOperations64[(kind, mode)];

        #endregion

        #region Compare Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualI32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.Equals(first, second).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualU32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.Equals(first.AsUInt32(), second.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualF32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.Equals(first.AsSingle(), second.AsSingle()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.Equals(first.Item1, second.Item1).AsInt32().AsInt64(),
                Vector128.Equals(first.Item2, second.Item2).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.Equals(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32().AsInt64(),
                Vector128.Equals(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareEqualF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.Equals(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32().AsInt64(),
                Vector128.Equals(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualI32(
            Vector128<int> first,
            Vector128<int> second) =>
            (~Vector128.Equals(first, second).AsInt32());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualU32(
            Vector128<int> first,
            Vector128<int> second) =>
            (~Vector128.Equals(first.AsUInt32(), second.AsUInt32()).AsInt32());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualF32(
            Vector128<int> first,
            Vector128<int> second) =>
            (~Vector128.Equals(first.AsSingle(), second.AsSingle()).AsInt32());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                (~Vector128.Equals(first.Item1, second.Item1).AsInt32()).AsInt64(),
                (~Vector128.Equals(first.Item2, second.Item2).AsInt32()).AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                (~Vector128.Equals(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32()).AsInt64(),
                (~Vector128.Equals(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32()).AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareNotEqualF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                (~Vector128.Equals(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32()).AsInt64(),
                (~Vector128.Equals(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32()).AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanI32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThan(first, second).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanU32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThan(first.AsUInt32(), second.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanF32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThan(first.AsSingle(), second.AsSingle()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThan(first.Item1, second.Item1).AsInt32().AsInt64(),
                Vector128.LessThan(first.Item2, second.Item2).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThan(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32().AsInt64(),
                Vector128.LessThan(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessThanF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThan(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32().AsInt64(),
                Vector128.LessThan(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualI32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThanOrEqual(first, second).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualU32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThanOrEqual(first.AsUInt32(), second.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualF32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.LessThanOrEqual(first.AsSingle(), second.AsSingle()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThanOrEqual(first.Item1, second.Item1).AsInt32().AsInt64(),
                Vector128.LessThanOrEqual(first.Item2, second.Item2).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThanOrEqual(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32().AsInt64(),
                Vector128.LessThanOrEqual(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareLessEqualF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.LessThanOrEqual(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32().AsInt64(),
                Vector128.LessThanOrEqual(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanI32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThan(first, second).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanU32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThan(first.AsUInt32(), second.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanF32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThan(first.AsSingle(), second.AsSingle()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThan(first.Item1, second.Item1).AsInt32().AsInt64(),
                Vector128.GreaterThan(first.Item2, second.Item2).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThan(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32().AsInt64(),
                Vector128.GreaterThan(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterThanF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThan(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32().AsInt64(),
                Vector128.GreaterThan(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualI32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThanOrEqual(first, second).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualU32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThanOrEqual(first.AsUInt32(), second.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualF32(
            Vector128<int> first,
            Vector128<int> second) =>
            Vector128.GreaterThanOrEqual(first.AsSingle(), second.AsSingle()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualI64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThanOrEqual(first.Item1, second.Item1).AsInt32().AsInt64(),
                Vector128.GreaterThanOrEqual(first.Item2, second.Item2).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualU64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThanOrEqual(first.Item1.AsUInt64(), second.Item1.AsUInt64()).AsInt32().AsInt64(),
                Vector128.GreaterThanOrEqual(first.Item2.AsUInt64(), second.Item2.AsUInt64()).AsInt32().AsInt64());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> CompareGreaterEqualF64(
            (Vector128<long>, Vector128<long>) first,
            (Vector128<long>, Vector128<long>) second) =>
            Vector128.Narrow(
                Vector128.GreaterThanOrEqual(first.Item1.AsDouble(), second.Item1.AsDouble()).AsInt32().AsInt64(),
                Vector128.GreaterThanOrEqual(first.Item2.AsDouble(), second.Item2.AsDouble()).AsInt32().AsInt64());

        private static readonly Dictionary<
            (CompareKind, VelocityWarpOperationMode, bool),
            MethodInfo> CompareOperations = new();

        private static void InitializeCompareOperations()
        {
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareEqualI32)));
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareEqualU32)));
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareEqualF32)));
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareEqualI64)));
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareEqualU64)));
            CompareOperations.Add(
                (CompareKind.Equal, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareEqualF64)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareNotEqualI32)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareNotEqualU32)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareNotEqualF32)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareNotEqualI64)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareNotEqualU64)));
            CompareOperations.Add(
                (CompareKind.NotEqual, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareNotEqualF64)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareLessThanI32)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareLessThanU32)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareLessThanF32)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareLessThanI64)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareLessThanU64)));
            CompareOperations.Add(
                (CompareKind.LessThan, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareLessThanF64)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareLessEqualI32)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareLessEqualU32)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareLessEqualF32)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareLessEqualI64)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareLessEqualU64)));
            CompareOperations.Add(
                (CompareKind.LessEqual, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareLessEqualF64)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareGreaterThanI32)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareGreaterThanU32)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareGreaterThanF32)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareGreaterThanI64)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareGreaterThanU64)));
            CompareOperations.Add(
                (CompareKind.GreaterThan, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareGreaterThanF64)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(CompareGreaterEqualI32)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(CompareGreaterEqualU32)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(CompareGreaterEqualF32)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(CompareGreaterEqualI64)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(CompareGreaterEqualU64)));
            CompareOperations.Add(
                (CompareKind.GreaterEqual, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(CompareGreaterEqualF64)));
        }

        public static MethodInfo GetCompareOperation32(
            CompareKind kind,
            VelocityWarpOperationMode mode) =>
            CompareOperations[(kind, mode, false)];

        public static MethodInfo GetCompareOperation64(
            CompareKind kind,
            VelocityWarpOperationMode mode) =>
            CompareOperations[(kind, mode, true)];

        #endregion

        #region Convert Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToInt8_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToInt16_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToInt32_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToUInt8_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToUInt16_32(
            Vector128<int> warp)
        {
            return ((warp << 24 >> 24) & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToUInt32_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToHalf_32(
            Vector128<int> warp)
        {
            var value = warp;
            return Vector128.Create((Half)(sbyte)value.GetElement(0), (Half)(sbyte)value.GetElement(1), (Half)(sbyte)value.GetElement(2), (Half)(sbyte)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt8ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle((warp << 24 >> 24)).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToInt8_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToInt16_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToInt32_32(
            Vector128<int> warp)
        {
            return (warp << 16 >> 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToUInt8_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToUInt16_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToUInt32_32(
            Vector128<int> warp)
        {
            return (warp << 16 >> 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToHalf_32(
            Vector128<int> warp)
        {
            var value = warp;
            return Vector128.Create((Half)(short)value.GetElement(0), (Half)(short)value.GetElement(1), (Half)(short)value.GetElement(2), (Half)(short)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt16ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle((warp << 16 >> 16)).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToInt8_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToInt16_32(
            Vector128<int> warp)
        {
            return (warp << 16 >> 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToInt32_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToUInt8_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToUInt16_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToUInt32_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToHalf_32(
            Vector128<int> warp)
        {
            var value = warp;
            return Vector128.Create((Half)(int)value.GetElement(0), (Half)(int)value.GetElement(1), (Half)(int)value.GetElement(2), (Half)(int)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertInt32ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle(warp).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToInt8_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToInt16_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToInt32_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToUInt8_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToUInt16_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToUInt32_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToHalf_32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            return Vector128.Create((Half)(byte)value.GetElement(0), (Half)(byte)value.GetElement(1), (Half)(byte)value.GetElement(2), (Half)(byte)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt8ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle((warp & Vector128.Create(0xFF))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToInt8_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToInt16_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToInt32_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToUInt8_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToUInt16_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToUInt32_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToHalf_32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            return Vector128.Create((Half)(ushort)value.GetElement(0), (Half)(ushort)value.GetElement(1), (Half)(ushort)value.GetElement(2), (Half)(ushort)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt16ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle((warp & Vector128.Create(0xFFFF))).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToInt8_32(
            Vector128<int> warp)
        {
            return (warp << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToInt16_32(
            Vector128<int> warp)
        {
            return (warp << 16 >> 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToInt32_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToUInt8_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToUInt16_32(
            Vector128<int> warp)
        {
            return (warp & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToUInt32_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToHalf_32(
            Vector128<int> warp)
        {
            var value = CastIToU32(warp);
            return Vector128.Create((Half)(uint)value.GetElement(0), (Half)(uint)value.GetElement(1), (Half)(uint)value.GetElement(2), (Half)(uint)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertUInt32ToFloat_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToSingle(warp.AsUInt32()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToInt8_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((sbyte)(Half)value.GetElement(0), (sbyte)(Half)value.GetElement(1), (sbyte)(Half)value.GetElement(2), (sbyte)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToInt16_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((short)(Half)value.GetElement(0), (short)(Half)value.GetElement(1), (short)(Half)value.GetElement(2), (short)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToInt32_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((int)(Half)value.GetElement(0), (int)(Half)value.GetElement(1), (int)(Half)value.GetElement(2), (int)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToUInt8_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((byte)(Half)value.GetElement(0), (byte)(Half)value.GetElement(1), (byte)(Half)value.GetElement(2), (byte)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToUInt16_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((ushort)(Half)value.GetElement(0), (ushort)(Half)value.GetElement(1), (ushort)(Half)value.GetElement(2), (ushort)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToUInt32_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((uint)(Half)value.GetElement(0), (uint)(Half)value.GetElement(1), (uint)(Half)value.GetElement(2), (uint)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToHalf_32(
            Vector128<int> warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertHalfToFloat_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((float)(Half)value.GetElement(0), (float)(Half)value.GetElement(1), (float)(Half)value.GetElement(2), (float)(Half)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToInt8_32(
            Vector128<int> warp)
        {
            return (Vector128.ConvertToInt32(warp.AsSingle()) << 24 >> 24);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToInt16_32(
            Vector128<int> warp)
        {
            return (Vector128.ConvertToInt32(warp.AsSingle()) << 16 >> 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToInt32_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToInt32(warp.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToUInt8_32(
            Vector128<int> warp)
        {
            return (Vector128.ConvertToInt32(warp.AsSingle()) & Vector128.Create(0xFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToUInt16_32(
            Vector128<int> warp)
        {
            return (Vector128.ConvertToInt32(warp.AsSingle()) & Vector128.Create(0xFFFF));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToUInt32_32(
            Vector128<int> warp)
        {
            return Vector128.ConvertToUInt32(warp.AsSingle()).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToHalf_32(
            Vector128<int> warp)
        {
            var value = CastIToF32(warp);
            return Vector128.Create((Half)(float)value.GetElement(0), (Half)(float)value.GetElement(1), (Half)(float)value.GetElement(2), (Half)(float)value.GetElement(3))
                .AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ConvertFloatToFloat_32(
            Vector128<int> warp)
        {
            return warp;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertInt64ToInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertInt64ToUInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertInt64ToDouble_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return (
                Vector128.ConvertToDouble(warp.Item1).AsInt64(),
                Vector128.ConvertToDouble(warp.Item2).AsInt64());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertUInt64ToInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertUInt64ToUInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return warp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertUInt64ToDouble_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return (
                Vector128.ConvertToDouble(warp.Item1.AsUInt64()).AsInt64(),
                Vector128.ConvertToDouble(warp.Item2.AsUInt64()).AsInt64());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertDoubleToInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return (
                Vector128.ConvertToInt64(warp.Item1.AsDouble()).AsInt64(),
                Vector128.ConvertToInt64(warp.Item2.AsDouble()).AsInt64());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertDoubleToUInt64_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return (
                Vector128.ConvertToUInt64(warp.Item1.AsDouble()).AsInt64(),
                Vector128.ConvertToUInt64(warp.Item2.AsDouble()).AsInt64());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ConvertDoubleToDouble_64(
            (Vector128<long>, Vector128<long>) warp)
        {
            return warp;
        }


        private static readonly Dictionary<
            (ArithmeticBasicValueType, ArithmeticBasicValueType, bool),
            MethodInfo> ConvertOperations = new();

        private static void InitializeConvertOperations()
        {
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertInt8ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertInt8ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertInt8ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertInt8ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertInt8ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertInt8ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertInt8ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int8,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertInt8ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertInt16ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertInt16ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertInt16ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertInt16ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertInt16ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertInt16ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertInt16ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int16,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertInt16ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertInt32ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertInt32ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertInt32ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertInt32ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertInt32ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertInt32ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertInt32ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int32,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertInt32ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertUInt8ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertUInt8ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertUInt8ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertUInt8ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertUInt8ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertUInt8ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertUInt8ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt8,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertUInt8ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertUInt16ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertUInt16ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertUInt16ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertUInt16ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertUInt16ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertUInt16ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertUInt16ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt16,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertUInt16ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertUInt32ToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertUInt32ToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertUInt32ToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertUInt32ToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertUInt32ToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertUInt32ToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertUInt32ToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt32,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertUInt32ToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertHalfToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertHalfToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertHalfToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertHalfToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertHalfToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertHalfToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertHalfToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float16,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertHalfToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Int8,
                false),
                GetMethod(nameof(ConvertFloatToInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Int16,
                false),
                GetMethod(nameof(ConvertFloatToInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Int32,
                false),
                GetMethod(nameof(ConvertFloatToInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.UInt8,
                false),
                GetMethod(nameof(ConvertFloatToUInt8_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.UInt16,
                false),
                GetMethod(nameof(ConvertFloatToUInt16_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.UInt32,
                false),
                GetMethod(nameof(ConvertFloatToUInt32_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float16,
                false),
                GetMethod(nameof(ConvertFloatToHalf_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float32,
                ArithmeticBasicValueType.Float32,
                false),
                GetMethod(nameof(ConvertFloatToFloat_32)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int64,
                ArithmeticBasicValueType.Int64,
                true),
                GetMethod(nameof(ConvertInt64ToInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int64,
                ArithmeticBasicValueType.UInt64,
                true),
                GetMethod(nameof(ConvertInt64ToUInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Int64,
                ArithmeticBasicValueType.Float64,
                true),
                GetMethod(nameof(ConvertInt64ToDouble_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt64,
                ArithmeticBasicValueType.Int64,
                true),
                GetMethod(nameof(ConvertUInt64ToInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt64,
                ArithmeticBasicValueType.UInt64,
                true),
                GetMethod(nameof(ConvertUInt64ToUInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.UInt64,
                ArithmeticBasicValueType.Float64,
                true),
                GetMethod(nameof(ConvertUInt64ToDouble_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float64,
                ArithmeticBasicValueType.Int64,
                true),
                GetMethod(nameof(ConvertDoubleToInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float64,
                ArithmeticBasicValueType.UInt64,
                true),
                GetMethod(nameof(ConvertDoubleToUInt64_64)));
            ConvertOperations.Add(
                (ArithmeticBasicValueType.Float64,
                ArithmeticBasicValueType.Float64,
                true),
                GetMethod(nameof(ConvertDoubleToDouble_64)));
        }

        public static MethodInfo GetConvertOperation32(
            ArithmeticBasicValueType source,
            ArithmeticBasicValueType target) =>
            ConvertOperations[(source, target, false)];

        public static MethodInfo GetConvertOperation64(
            ArithmeticBasicValueType source,
            ArithmeticBasicValueType target) =>
            ConvertOperations[(source, target, true)];

        #endregion

        #region Vector Convert Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> Convert64To32I((Vector128<long>, Vector128<long>) warp) =>
            Vector128.Narrow(warp.Item1, warp.Item2);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> Convert64To32U((Vector128<long>, Vector128<long>) warp) =>
            (Vector128.Narrow(warp.Item1.AsUInt64(), warp.Item2.AsUInt64())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> Convert64To32F((Vector128<long>, Vector128<long>) warp) =>
            (Vector128.Narrow(warp.Item1.AsDouble(), warp.Item2.AsDouble())).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) Convert32To64I(Vector128<int> warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = Vector128.WidenLower(warp);
            result.Item2 = Vector128.WidenUpper(warp);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) Convert32To64U(Vector128<int> warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.WidenLower(warp.AsUInt32())).AsInt64();
            result.Item2 = (Vector128.WidenUpper(warp.AsUInt32())).AsInt64();
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) Convert32To64F(Vector128<int> warp)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = (Vector128.WidenLower(warp.AsSingle())).AsInt64();
            result.Item2 = (Vector128.WidenUpper(warp.AsSingle())).AsInt64();
            return result;
        }

        internal static readonly Dictionary<
            (VelocityWarpOperationMode, bool),
            MethodInfo> VectorConvertOperations = new();

        internal static void InitializeVectorConvertOperations()
        {
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.I, false),
                GetMethod(nameof(Convert64To32I)));
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.U, false),
                GetMethod(nameof(Convert64To32U)));
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.F, false),
                GetMethod(nameof(Convert64To32F)));
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.I, true),
                GetMethod(nameof(Convert32To64I)));
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.U, true),
                GetMethod(nameof(Convert32To64U)));
            VectorConvertOperations.Add(
                (VelocityWarpOperationMode.F, true),
                GetMethod(nameof(Convert32To64F)));
        }

        public static MethodInfo GetConvert32To64Operation(
            VelocityWarpOperationMode mode) =>
            VectorConvertOperations[(mode, true)];

        public static MethodInfo GetConvert64To32Operation(
            VelocityWarpOperationMode mode) =>
            VectorConvertOperations[(mode, false)];

        #endregion

        #region Atomic Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicCompareExchange32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> compare,
            Vector128<int> value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(0)),
                    compare.GetElement(0),
                    value.GetElement(0));
            }
            int result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(1)),
                    compare.GetElement(1),
                    value.GetElement(1));
            }
            int result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(0)),
                    compare.GetElement(2),
                    value.GetElement(2));
            }
            int result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(1)),
                    compare.GetElement(3),
                    value.GetElement(3));
            }
            return Vector128.Create(result0, result1, result2, result3);
        }

        public static readonly MethodInfo AtomicCompareExchange32Method =
            GetMethod(nameof(AtomicCompareExchange32));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicCompareExchange64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) compare,
            (Vector128<long>, Vector128<long>) value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(0)),
                    compare.Item1.GetElement(0),
                    value.Item1.GetElement(0));
            }
            long result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(1)),
                    compare.Item1.GetElement(1),
                    value.Item1.GetElement(1));
            }
            long result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(0)),
                    compare.Item2.GetElement(0),
                    value.Item2.GetElement(0));
            }
            long result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.CompareExchange(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(1)),
                    compare.Item2.GetElement(1),
                    value.Item2.GetElement(1));
            }
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        public static readonly MethodInfo AtomicCompareExchange64Method =
            GetMethod(nameof(AtomicCompareExchange64));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicExchangeI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            int result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            int result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            int result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicExchangeU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicExchangeF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToF32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            float result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            float result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            float result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            float result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastFToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicExchangeI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            long result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            long result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            long result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicExchangeU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicExchangeF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToF64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            double result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Exchange(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            double result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Exchange(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            double result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Exchange(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            double result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Exchange(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastFToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAddI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            int result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            int result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            int result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAddU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAddF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToF32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            float result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            float result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            float result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            float result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastFToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAddI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            long result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            long result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            long result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAddU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAddF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToF64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            double result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Add(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            double result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Add(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            double result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Add(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            double result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Add(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastFToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMaxI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            int result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            int result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            int result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMaxU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMaxF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToF32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            float result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            float result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            float result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            float result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastFToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMaxI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            long result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            long result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            long result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMaxU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMaxF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToF64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            double result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Max(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            double result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Max(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            double result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Max(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            double result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Max(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastFToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMinI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            int result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<int>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            int result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            int result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<int>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMinU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicMinF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToF32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            float result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            float result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<float>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            float result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            float result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<float>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastFToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMinI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = value;
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            long result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<long>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            long result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            long result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<long>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMinU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicMinF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToF64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            double result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Min(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            double result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Min(
                    ref Unsafe.AsRef<double>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            double result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Min(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            double result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Min(
                    ref Unsafe.AsRef<double>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastFToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAndI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAndU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicAndF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAndI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAndU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicAndF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.And(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicOrI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicOrU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicOrF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicOrI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicOrU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicOrF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Or(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicXorI32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicXorU32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> AtomicXorF32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            Vector128<int> value)
        {
            var sourceValue = CastIToU32(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            uint result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(0)),
                    sourceValue.GetElement(0));
            }
            uint result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item1.GetElement(1)),
                    sourceValue.GetElement(1));
            }
            uint result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(0)),
                    sourceValue.GetElement(2));
            }
            uint result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<uint>((void*)target.Item2.GetElement(1)),
                    sourceValue.GetElement(3));
            }
            return CastUToI32(Vector128.Create(result0, result1, result2, result3));
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicXorI64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicXorU64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) AtomicXorF64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) target,
            (Vector128<long>, Vector128<long>) value)
        {
            var sourceValue = CastIToU64(value);
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            ulong result0 = default;
            if (mask0 != 0)
            {
                result0 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(0)),
                    sourceValue.Item1.GetElement(0));
            }
            ulong result1 = default;
            if (mask1 != 0)
            {
                result1 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item1.GetElement(1)),
                    sourceValue.Item1.GetElement(1));
            }
            ulong result2 = default;
            if (mask2 != 0)
            {
                result2 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(0)),
                    sourceValue.Item2.GetElement(0));
            }
            ulong result3 = default;
            if (mask3 != 0)
            {
                result3 = Atomic.Xor(
                    ref Unsafe.AsRef<ulong>((void*)target.Item2.GetElement(1)),
                    sourceValue.Item2.GetElement(1));
            }
            return CastUToI64((Vector128.Create(result0, result1), Vector128.Create(result2, result3)));
        }


        internal static readonly Dictionary<
            (AtomicKind, VelocityWarpOperationMode, bool),
            MethodInfo> AtomicOperations = new();

        internal static void InitializeAtomicOperations()
        {
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicExchangeI32)));
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicExchangeU32)));
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicExchangeF32)));
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicExchangeI64)));
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicExchangeU64)));
            AtomicOperations.Add(
                (AtomicKind.Exchange, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicExchangeF64)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicAddI32)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicAddU32)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicAddF32)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicAddI64)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicAddU64)));
            AtomicOperations.Add(
                (AtomicKind.Add, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicAddF64)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicMaxI32)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicMaxU32)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicMaxF32)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicMaxI64)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicMaxU64)));
            AtomicOperations.Add(
                (AtomicKind.Max, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicMaxF64)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicMinI32)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicMinU32)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicMinF32)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicMinI64)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicMinU64)));
            AtomicOperations.Add(
                (AtomicKind.Min, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicMinF64)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicAndI32)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicAndU32)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicAndF32)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicAndI64)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicAndU64)));
            AtomicOperations.Add(
                (AtomicKind.And, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicAndF64)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicOrI32)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicOrU32)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicOrF32)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicOrI64)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicOrU64)));
            AtomicOperations.Add(
                (AtomicKind.Or, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicOrF64)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.I, false),
                GetMethod(nameof(AtomicXorI32)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.U, false),
                GetMethod(nameof(AtomicXorU32)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.F, false),
                GetMethod(nameof(AtomicXorF32)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.I, true),
                GetMethod(nameof(AtomicXorI64)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.U, true),
                GetMethod(nameof(AtomicXorU64)));
            AtomicOperations.Add(
                (AtomicKind.Xor, VelocityWarpOperationMode.F, true),
                GetMethod(nameof(AtomicXorF64)));
        }

        public static MethodInfo GetAtomicOperation32(
            AtomicKind kind,
            VelocityWarpOperationMode mode) =>
            AtomicOperations[(kind, mode, false)];

        public static MethodInfo GetAtomicOperation64(
            AtomicKind kind,
            VelocityWarpOperationMode mode) =>
            AtomicOperations[(kind, mode, true)];

        #endregion

        #region Thread Operations

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void ComputeShuffleConfig(
            Vector128<int> width,
            out Vector128<int> lane,
            out Vector128<int> offset)
        {
            lane = RemI32(LoadLaneIndexVector32(), width);
            offset = MulI32(DivI32(lane, width), width);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShuffleUp32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> delta)
        {
            var lane = SubI32(LoadLaneIndexVector32(), delta);
            return Shuffle32(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubShuffleUp32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> delta,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = SubI32(lane, delta);
            return Shuffle32(mask, warp, AddI32(adjustedLane, offset));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShuffleUp64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> delta,
            Vector128<int> width)
        {
            var lane = SubI32(LoadLaneIndexVector32(), delta);
            return Shuffle64(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubShuffleUp64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> delta,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = SubI32(lane, delta);
            return Shuffle64(mask, warp, AddI32(adjustedLane, offset));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShuffleDown32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> delta)
        {
            var lane = AddI32(LoadLaneIndexVector32(), delta);
            return Shuffle32(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubShuffleDown32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> delta,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = AddI32(lane, delta);
            return Shuffle32(mask, warp, AddI32(adjustedLane, offset));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShuffleDown64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> delta)
        {
            var lane = AddI32(LoadLaneIndexVector32(), delta);
            return Shuffle64(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubShuffleDown64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> delta,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = AddI32(lane, delta);
            return Shuffle64(mask, warp, AddI32(adjustedLane, offset));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> ShuffleXor32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> laneMask)
        {
            var lane = XorU32(LoadLaneIndexVector32(), laneMask);
            return Shuffle32(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<int> SubShuffleXor32(
            Vector128<int> mask,
            Vector128<int> warp,
            Vector128<int> laneMask,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = XorU32(lane, laneMask);
            return Shuffle32(mask, warp, AddI32(adjustedLane, offset));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ShuffleXor64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> laneMask)
        {
            var lane = XorU32(LoadLaneIndexVector32(), laneMask);
            return Shuffle64(mask, warp, lane);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) SubShuffleXor64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) warp,
            Vector128<int> laneMask,
            Vector128<int> width)
        {
            ComputeShuffleConfig(width, out var lane, out var offset);
            var adjustedLane = XorU32(lane, laneMask);
            return Shuffle64(mask, warp, AddI32(adjustedLane, offset));
        }

        public static readonly MethodInfo BarrierPopCount32Method =
            GetMethod(nameof(BarrierPopCount32));
        public static readonly MethodInfo BarrierPopCount64Method =
            GetMethod(nameof(BarrierPopCount64));
        public static readonly MethodInfo BarrierAnd32Method =
            GetMethod(nameof(BarrierAnd32));
        public static readonly MethodInfo BarrierAnd64Method =
            GetMethod(nameof(BarrierAnd64));
        public static readonly MethodInfo BarrierOr32Method =
            GetMethod(nameof(BarrierOr32));
        public static readonly MethodInfo BarrierOr64Method =
            GetMethod(nameof(BarrierOr64));
        public static readonly MethodInfo Broadcast32Method =
            GetMethod(nameof(Broadcast32));
        public static readonly MethodInfo Broadcast64Method =
            GetMethod(nameof(Broadcast64));
        public static readonly MethodInfo Shuffle32Method =
            GetMethod(nameof(Shuffle32));
        public static readonly MethodInfo Shuffle64Method =
            GetMethod(nameof(Shuffle64));
        public static readonly MethodInfo ShuffleUp32Method =
            GetMethod(nameof(ShuffleUp32));
        public static readonly MethodInfo SubShuffleUp32Method =
            GetMethod(nameof(SubShuffleUp32));
        public static readonly MethodInfo ShuffleUp64Method =
            GetMethod(nameof(ShuffleUp64));
        public static readonly MethodInfo SubShuffleUp64Method =
            GetMethod(nameof(SubShuffleUp64));
        public static readonly MethodInfo ShuffleDown32Method =
            GetMethod(nameof(ShuffleDown32));
        public static readonly MethodInfo SubShuffleDown32Method =
            GetMethod(nameof(SubShuffleDown32));
        public static readonly MethodInfo ShuffleDown64Method =
            GetMethod(nameof(ShuffleDown64));
        public static readonly MethodInfo SubShuffleDown64Method =
            GetMethod(nameof(SubShuffleDown64));
        public static readonly MethodInfo ShuffleXor32Method =
            GetMethod(nameof(ShuffleXor32));
        public static readonly MethodInfo SubShuffleXor32Method =
            GetMethod(nameof(SubShuffleXor32));
        public static readonly MethodInfo ShuffleXor64Method =
            GetMethod(nameof(ShuffleXor64));
        public static readonly MethodInfo SubShuffleXor64Method =
            GetMethod(nameof(SubShuffleXor64));

        #endregion

        #region Direct Calls

        // The calls of .NET's own vector functions that make up an operation on 32 bit lanes, for a kernel to have them itself instead of a call of the method in this class: the JIT makes an
        // instruction of each where it stands, also in a kernel with so many locals that it inlines nothing more. The operands are on the stack, those of a float operation already as floats
        // (AsFloat). An operation that is not here is called as a method.

        private static MethodInfo Call<TDelegate>(TDelegate function)
            where TDelegate : Delegate => function.Method;

        public static readonly MethodInfo AsFloat =
            Call<Func<Vector128<int>, Vector128<float>>>(Vector128.AsSingle);
        private static readonly MethodInfo FromFloat =
            Call<Func<Vector128<float>, Vector128<int>>>(Vector128.AsInt32);
        private static readonly MethodInfo ToUInt32 =
            Call<Func<Vector128<int>, Vector128<uint>>>(Vector128.AsUInt32);
        private static readonly MethodInfo ComplementI =
            Call<Func<Vector128<int>, Vector128<int>>>(Vector128.OnesComplement);

        public static readonly MethodInfo[] DirectScalarI32 =
            { Call<Func<int, Vector128<int>>>(Vector128.Create) };
        public static readonly MethodInfo[] DirectScalarF32 =
            { Call<Func<float, Vector128<float>>>(Vector128.Create), FromFloat };

        public static readonly MethodInfo DirectNoLanes32 = typeof(Vector128<int>).GetProperty("Zero")!.GetMethod!;
        public static readonly MethodInfo DirectAllLanes32 = typeof(Vector128<int>).GetProperty("AllBitsSet")!.GetMethod!;
        public static readonly MethodInfo DirectEqualsAny32 =
            Call<Func<Vector128<int>, Vector128<int>, bool>>(Vector128.EqualsAny);

        private static MethodInfo[] BinaryI(Func<Vector128<int>, Vector128<int>, Vector128<int>> function) =>
            new[] { function.Method };
        private static MethodInfo[] BinaryF(Func<Vector128<float>, Vector128<float>, Vector128<float>> function) =>
            new[] { function.Method, FromFloat };

        private static readonly Dictionary<(BinaryArithmeticKind, VelocityWarpOperationMode), MethodInfo[]>
            DirectBinary32 = new()
            {
                [(BinaryArithmeticKind.Add, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Add),
                [(BinaryArithmeticKind.Add, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Add),
                [(BinaryArithmeticKind.Sub, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Subtract),
                [(BinaryArithmeticKind.Sub, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Subtract),
                [(BinaryArithmeticKind.Mul, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Multiply),
                [(BinaryArithmeticKind.Mul, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Multiply),
                [(BinaryArithmeticKind.And, VelocityWarpOperationMode.I)] = BinaryI(Vector128.BitwiseAnd),
                [(BinaryArithmeticKind.And, VelocityWarpOperationMode.U)] = BinaryI(Vector128.BitwiseAnd),
                [(BinaryArithmeticKind.Or, VelocityWarpOperationMode.I)] = BinaryI(Vector128.BitwiseOr),
                [(BinaryArithmeticKind.Or, VelocityWarpOperationMode.U)] = BinaryI(Vector128.BitwiseOr),
                [(BinaryArithmeticKind.Xor, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Xor),
                [(BinaryArithmeticKind.Xor, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Xor),
                [(BinaryArithmeticKind.Min, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Min),
                [(BinaryArithmeticKind.Max, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Max),
                [(BinaryArithmeticKind.Add, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Add),
                [(BinaryArithmeticKind.Sub, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Subtract),
                [(BinaryArithmeticKind.Mul, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Multiply),
                [(BinaryArithmeticKind.Div, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Divide),
                [(BinaryArithmeticKind.Min, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Min),
                [(BinaryArithmeticKind.Max, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Max),
            };

        private static readonly Dictionary<(TernaryArithmeticKind, VelocityWarpOperationMode), MethodInfo[]>
            DirectTernary32 = new()
            {
                [(TernaryArithmeticKind.MultiplyAdd, VelocityWarpOperationMode.F)] = new[]
                    { Call<Func<Vector128<float>, Vector128<float>, Vector128<float>, Vector128<float>>>(Vector128.FusedMultiplyAdd), FromFloat },
                [(TernaryArithmeticKind.MultiplyAddEstimate, VelocityWarpOperationMode.F)] = new[]
                    { Call<Func<Vector128<float>, Vector128<float>, Vector128<float>, Vector128<float>>>(Vector128.MultiplyAddEstimate), FromFloat },
            };

        private static readonly Dictionary<(CompareKind, VelocityWarpOperationMode), MethodInfo[]>
            DirectCompare32 = new()
            {
                [(CompareKind.LessThan, VelocityWarpOperationMode.I)] = BinaryI(Vector128.LessThan),
                [(CompareKind.LessThan, VelocityWarpOperationMode.F)] = BinaryF(Vector128.LessThan),
                [(CompareKind.LessEqual, VelocityWarpOperationMode.I)] = BinaryI(Vector128.LessThanOrEqual),
                [(CompareKind.LessEqual, VelocityWarpOperationMode.F)] = BinaryF(Vector128.LessThanOrEqual),
                [(CompareKind.GreaterThan, VelocityWarpOperationMode.I)] = BinaryI(Vector128.GreaterThan),
                [(CompareKind.GreaterThan, VelocityWarpOperationMode.F)] = BinaryF(Vector128.GreaterThan),
                [(CompareKind.GreaterEqual, VelocityWarpOperationMode.I)] = BinaryI(Vector128.GreaterThanOrEqual),
                [(CompareKind.GreaterEqual, VelocityWarpOperationMode.F)] = BinaryF(Vector128.GreaterThanOrEqual),
                [(CompareKind.Equal, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Equals),
                [(CompareKind.Equal, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Equals),
                [(CompareKind.Equal, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Equals),
                [(CompareKind.NotEqual, VelocityWarpOperationMode.I)] = BinaryI(Vector128.Equals).Append(ComplementI).ToArray(),
                [(CompareKind.NotEqual, VelocityWarpOperationMode.U)] = BinaryI(Vector128.Equals).Append(ComplementI).ToArray(),
                [(CompareKind.NotEqual, VelocityWarpOperationMode.F)] = BinaryF(Vector128.Equals).Append(ComplementI).ToArray(),
            };

        /// <summary>
        /// The parts of a shift of 32 bit lanes: before the constant 31 is loaded, between it and the shift, and the shift. C# takes a count modulo 32, the instructions shift everything out from 32 on.
        /// </summary>
        public static bool TryGetDirectShift32(BinaryArithmeticKind kind, VelocityWarpOperationMode mode, out MethodInfo count, out MethodInfo[] mask, [NotNullWhen(true)] out MethodInfo? shift)
        {
            count = ToUInt32;
            mask = ShiftMask;
            shift = !Avx2.IsSupported ? null : (kind, mode) switch
            {
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.I) =>
                    Call<Func<Vector128<int>, Vector128<uint>, Vector128<int>>>(Avx2.ShiftLeftLogicalVariable),
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.U) =>
                    Call<Func<Vector128<int>, Vector128<uint>, Vector128<int>>>(Avx2.ShiftLeftLogicalVariable),
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.I) =>
                    Call<Func<Vector128<int>, Vector128<uint>, Vector128<int>>>(Avx2.ShiftRightArithmeticVariable),
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.U) =>
                    Call<Func<Vector128<int>, Vector128<uint>, Vector128<int>>>(Avx2.ShiftRightLogicalVariable),
                _ => null
            };
            return shift != null;
        }

        /// <summary>The shift of all 32 bit lanes by one count.</summary>
        public static bool TryGetConstantShift32(BinaryArithmeticKind kind, VelocityWarpOperationMode mode, [NotNullWhen(true)] out MethodInfo? shift)
        {
            shift = (kind, mode) switch
            {
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.I) => Call<Func<Vector128<int>, int, Vector128<int>>>(Vector128.ShiftLeft),
                (BinaryArithmeticKind.Shl, VelocityWarpOperationMode.U) => Call<Func<Vector128<int>, int, Vector128<int>>>(Vector128.ShiftLeft),
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.I) => Call<Func<Vector128<int>, int, Vector128<int>>>(Vector128.ShiftRightArithmetic),
                (BinaryArithmeticKind.Shr, VelocityWarpOperationMode.U) => Call<Func<Vector128<int>, int, Vector128<int>>>(Vector128.ShiftRightLogical),
                _ => null
            };
            return shift != null;
        }

        private static readonly MethodInfo[] ShiftMask =
        {
            Call<Func<uint, Vector128<uint>>>(Vector128.Create),
            Call<Func<Vector128<uint>, Vector128<uint>, Vector128<uint>>>(Vector128.BitwiseAnd)
        };

        public static bool TryGetDirectBinary32(BinaryArithmeticKind kind, VelocityWarpOperationMode mode, [NotNullWhen(true)] out MethodInfo[]? calls) =>
            DirectBinary32.TryGetValue((kind, mode), out calls);
        public static bool TryGetDirectTernary32(TernaryArithmeticKind kind, VelocityWarpOperationMode mode, [NotNullWhen(true)] out MethodInfo[]? calls) =>
            DirectTernary32.TryGetValue((kind, mode), out calls);
        public static bool TryGetDirectCompare32(CompareKind kind, VelocityWarpOperationMode mode, [NotNullWhen(true)] out MethodInfo[]? calls) =>
            DirectCompare32.TryGetValue((kind, mode), out calls);

        /// <summary>The conversion between two types of 32 bit lanes; no call at all where the lanes stay as they are.</summary>
        public static bool TryGetDirectConvert32(ArithmeticBasicValueType source, ArithmeticBasicValueType target, [NotNullWhen(true)] out MethodInfo[]? calls)
        {
            calls = source.GetBasicValueType() == target.GetBasicValueType() ? Array.Empty<MethodInfo>()
                : source == ArithmeticBasicValueType.Int32 && target == ArithmeticBasicValueType.Float32 ? DirectIntToFloat
                : source == ArithmeticBasicValueType.Float32 && target == ArithmeticBasicValueType.Int32 ? DirectFloatToInt
                : null;
            return calls != null;
        }
        private static readonly MethodInfo[] DirectIntToFloat =
            { Call<Func<Vector128<int>, Vector128<float>>>(Vector128.ConvertToSingle), FromFloat };
        private static readonly MethodInfo[] DirectFloatToInt =
            { AsFloat, Call<Func<Vector128<float>, Vector128<int>>>(Vector128.ConvertToInt32) };

        #endregion

        #region IO

        // (Warps of 8+ lanes only: on Vector128's 4 lanes the per-lane path is cheap and the checks did not pay off.)
        // Byte offsets of the lanes of a warp from lane 0's address for 4-byte and 8-byte elements, split in the halves
        // of the 64-bit warp type: a warp whose lanes are all active and address consecutive elements loads and stores
        // as one vector instead of one scalar access per lane (a thread-indexed view access, the common case)
        private static readonly Vector128<long> ContiguousOffsets4Lo = Vector128.Create(0L, 4L);
        private static readonly Vector128<long> ContiguousOffsets4Hi = Vector128.Create(8L, 12L);
        private static readonly Vector128<long> ContiguousOffsets8Lo = Vector128.Create(0L, 8L);
        private static readonly Vector128<long> ContiguousOffsets8Hi = Vector128.Create(16L, 24L);

        // An element's address, for a size that is a power of two: one operation, because every access of a kernel has it
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ElementAddress32((Vector128<long>, Vector128<long>) source, Vector128<int> index, int shift)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = source.Item1 + (Vector128.WidenLower(index) << shift);
            result.Item2 = source.Item2 + (Vector128.WidenUpper(index) << shift);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static (Vector128<long>, Vector128<long>) ElementAddress64((Vector128<long>, Vector128<long>) source, (Vector128<long>, Vector128<long>) index, int shift)
        {
            (Vector128<long>, Vector128<long>) result;
            result.Item1 = source.Item1 + (index.Item1 << shift);
            result.Item2 = source.Item2 + (index.Item2 << shift);
            return result;
        }

        public static readonly MethodInfo ElementAddress32Method =
            GetMethod(nameof(ElementAddress32));
        public static readonly MethodInfo ElementAddress64Method =
            GetMethod(nameof(ElementAddress64));

        // Every lane addresses the element after the one of the lane before it. The first parameter is lane 0's address in every lane.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsContiguous4(Vector128<long> first, (Vector128<long>, Vector128<long>) address) =>
            Vector128.EqualsAll(address.Item1, first + ContiguousOffsets4Lo) &&
            Vector128.EqualsAll(address.Item2, first + ContiguousOffsets4Hi);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsContiguous8(Vector128<long> first, (Vector128<long>, Vector128<long>) address) =>
            Vector128.EqualsAll(address.Item1, first + ContiguousOffsets8Lo) &&
            Vector128.EqualsAll(address.Item2, first + ContiguousOffsets8Hi);

        // Every lane has the same address (a uniform load such as a matrix row element shared by the warp): one scalar load replaces one load per lane.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsBroadcast(Vector128<long> first, (Vector128<long>, Vector128<long>) address) =>
            Vector128.EqualsAll(address.Item1, first) &&
            Vector128.EqualsAll(address.Item2, first);

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> Load8(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            var result0 = mask0 != 0
                ? (uint)*(byte*)address.Item1.GetElement(0)
                : 0;
            var result1 = mask1 != 0
                ? (uint)*(byte*)address.Item1.GetElement(1)
                : 0;
            var result2 = mask2 != 0
                ? (uint)*(byte*)address.Item2.GetElement(0)
                : 0;
            var result3 = mask3 != 0
                ? (uint)*(byte*)address.Item2.GetElement(1)
                : 0;
            return Vector128.Create(result0, result1, result2, result3).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> Load16(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            var result0 = mask0 != 0
                ? (uint)*(ushort*)address.Item1.GetElement(0)
                : 0;
            var result1 = mask1 != 0
                ? (uint)*(ushort*)address.Item1.GetElement(1)
                : 0;
            var result2 = mask2 != 0
                ? (uint)*(ushort*)address.Item2.GetElement(0)
                : 0;
            var result3 = mask3 != 0
                ? (uint)*(ushort*)address.Item2.GetElement(1)
                : 0;
            return Vector128.Create(result0, result1, result2, result3).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector128<int> Load32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int result0 = mask0 != 0
                ? *(int*)address.Item1.GetElement(0)
                : 0;
            int result1 = mask1 != 0
                ? *(int*)address.Item1.GetElement(1)
                : 0;
            int result2 = mask2 != 0
                ? *(int*)address.Item2.GetElement(0)
                : 0;
            int result3 = mask3 != 0
                ? *(int*)address.Item2.GetElement(1)
                : 0;
            return Vector128.Create(result0, result1, result2, result3);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) Load64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long result0 = mask0 != 0
                ? *(long*)address.Item1.GetElement(0)
                : 0;
            long result1 = mask1 != 0
                ? *(long*)address.Item1.GetElement(1)
                : 0;
            long result2 = mask2 != 0
                ? *(long*)address.Item2.GetElement(0)
                : 0;
            long result3 = mask3 != 0
                ? *(long*)address.Item2.GetElement(1)
                : 0;
            return (Vector128.Create(result0, result1), Vector128.Create(result2, result3));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void Store8(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address,
            Vector128<int> value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            byte* addr0 = (byte*)address.Item1.GetElement(0);
            byte* addr1 = (byte*)address.Item1.GetElement(1);
            byte* addr2 = (byte*)address.Item2.GetElement(0);
            byte* addr3 = (byte*)address.Item2.GetElement(1);
            var value0 = (byte)(value.GetElement(0) & 0xff);
            var value1 = (byte)(value.GetElement(1) & 0xff);
            var value2 = (byte)(value.GetElement(2) & 0xff);
            var value3 = (byte)(value.GetElement(3) & 0xff);
            if (mask0 != 0)
                *addr0 = value0;
            if (mask1 != 0)
                *addr1 = value1;
            if (mask2 != 0)
                *addr2 = value2;
            if (mask3 != 0)
                *addr3 = value3;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void Store16(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address,
            Vector128<int> value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            short* addr0 = (short*)address.Item1.GetElement(0);
            short* addr1 = (short*)address.Item1.GetElement(1);
            short* addr2 = (short*)address.Item2.GetElement(0);
            short* addr3 = (short*)address.Item2.GetElement(1);
            var value0 = (short)(value.GetElement(0) & 0xffff);
            var value1 = (short)(value.GetElement(1) & 0xffff);
            var value2 = (short)(value.GetElement(2) & 0xffff);
            var value3 = (short)(value.GetElement(3) & 0xffff);
            if (mask0 != 0)
                *addr0 = value0;
            if (mask1 != 0)
                *addr1 = value1;
            if (mask2 != 0)
                *addr2 = value2;
            if (mask3 != 0)
                *addr3 = value3;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void Store32(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address,
            Vector128<int> value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            int* addr0 = (int*)address.Item1.GetElement(0);
            int* addr1 = (int*)address.Item1.GetElement(1);
            int* addr2 = (int*)address.Item2.GetElement(0);
            int* addr3 = (int*)address.Item2.GetElement(1);
            var value0 = value.GetElement(0);
            var value1 = value.GetElement(1);
            var value2 = value.GetElement(2);
            var value3 = value.GetElement(3);
            if (mask0 != 0)
                *addr0 = value0;
            if (mask1 != 0)
                *addr1 = value1;
            if (mask2 != 0)
                *addr2 = value2;
            if (mask3 != 0)
                *addr3 = value3;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void Store64(
            Vector128<int> mask,
            (Vector128<long>, Vector128<long>) address,
            (Vector128<long>, Vector128<long>) value)
        {
            int mask0 = mask.GetElement(0);
            int mask1 = mask.GetElement(1);
            int mask2 = mask.GetElement(2);
            int mask3 = mask.GetElement(3);
            long* addr0 = (long*)address.Item1.GetElement(0);
            long* addr1 = (long*)address.Item1.GetElement(1);
            long* addr2 = (long*)address.Item2.GetElement(0);
            long* addr3 = (long*)address.Item2.GetElement(1);
            var value0 = value.Item1.GetElement(0);
            var value1 = value.Item1.GetElement(1);
            var value2 = value.Item2.GetElement(0);
            var value3 = value.Item2.GetElement(1);
            if (mask0 != 0)
                *addr0 = value0;
            if (mask1 != 0)
                *addr1 = value1;
            if (mask2 != 0)
                *addr2 = value2;
            if (mask3 != 0)
                *addr3 = value3;
        }

        // Elements of 8 bits that follow each other from the first lane's address on: one access if all lanes are active
        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadLine8(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
                return Vector128.WidenLower(Vector128.WidenLower(Vector128.CreateScalarUnsafe(*(uint*)first).AsByte())).AsInt32();
            return LoadLine8Lanes(mask, first, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> LoadLine8Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets)
        {
            var source = Vector128.Create(first);
            return Load8(mask, ElementAddress32((source, source), laneOffsets, 0));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreLine8(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
            {
                var words = Vector128.Narrow(value.AsUInt32(), value.AsUInt32());
                var bytes = Vector128.Narrow(words, words);
                *(uint*)first = bytes.AsUInt32().ToScalar();
                return;
            }
            StoreLine8Lanes(mask, first, laneOffsets, value);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static void StoreLine8Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            var source = Vector128.Create(first);
            Store8(mask, ElementAddress32((source, source), laneOffsets, 0), value);
        }

        // Elements of 16 bits that follow each other from the first lane's address on: one access if all lanes are active
        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadLine16(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
                return Vector128.WidenLower(Vector128.CreateScalarUnsafe(*(ulong*)first).AsUInt16()).AsInt32();
            return LoadLine16Lanes(mask, first, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> LoadLine16Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets)
        {
            var source = Vector128.Create(first);
            return Load16(mask, ElementAddress32((source, source), laneOffsets, 1));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreLine16(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
            {
                var words = Vector128.Narrow(value.AsUInt32(), value.AsUInt32());
                *(ulong*)first = words.AsUInt64().ToScalar();
                return;
            }
            StoreLine16Lanes(mask, first, laneOffsets, value);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static void StoreLine16Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            var source = Vector128.Create(first);
            Store16(mask, ElementAddress32((source, source), laneOffsets, 1), value);
        }

        // Elements of 32 bits that follow each other from the first lane's address on: one access if all lanes are active
        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadLine32(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
                return Vector128.Load((int*)first);
            return LoadLine32Lanes(mask, first, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> LoadLine32Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets)
        {
            var source = Vector128.Create(first);
            return Load32(mask, ElementAddress32((source, source), laneOffsets, 2));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreLine32(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
            {
                value.Store((int*)first);
                return;
            }
            StoreLine32Lanes(mask, first, laneOffsets, value);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static void StoreLine32Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets,
            Vector128<int> value)
        {
            var source = Vector128.Create(first);
            Store32(mask, ElementAddress32((source, source), laneOffsets, 2), value);
        }

        // Elements of 64 bits that follow each other from the first lane's address on: one access if all lanes are active
        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) LoadLine64(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
                return (Vector128.Load((long*)first), Vector128.Load((long*)first + 2));
            return LoadLine64Lanes(mask, first, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static (Vector128<long>, Vector128<long>) LoadLine64Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets)
        {
            var source = Vector128.Create(first);
            return Load64(mask, ElementAddress32((source, source), laneOffsets, 3));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe void StoreLine64(
            Vector128<int> mask,
            long first,
            int inLine,
            Vector128<int> laneOffsets,
            (Vector128<long>, Vector128<long>) value)
        {
            if (inLine != 0 && !Vector128.EqualsAny(mask, Vector128<int>.Zero))
            {
                value.Item1.Store((long*)first);
                value.Item2.Store((long*)first + 2);
                return;
            }
            StoreLine64Lanes(mask, first, laneOffsets, value);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        private static void StoreLine64Lanes(
            Vector128<int> mask,
            long first,
            Vector128<int> laneOffsets,
            (Vector128<long>, Vector128<long>) value)
        {
            var source = Vector128.Create(first);
            Store64(mask, ElementAddress32((source, source), laneOffsets, 3), value);
        }

        // One element for all lanes if isFlat is not 0, otherwise each lane's own. (A place no active lane reads may be anywhere.)
        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadFlat8(
            Vector128<int> mask,
            long first,
            int isFlat,
            Vector128<int> laneOffsets,
            int hasLanes)
        {
            if (isFlat != 0 && (hasLanes != 0 || !Vector128.EqualsAll(mask, Vector128<int>.Zero)))
            {
                return Vector128.Create((int)*(byte*)first);
            }
            return LoadLine8(mask, first, 0, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadFlat16(
            Vector128<int> mask,
            long first,
            int isFlat,
            Vector128<int> laneOffsets,
            int hasLanes)
        {
            if (isFlat != 0 && (hasLanes != 0 || !Vector128.EqualsAll(mask, Vector128<int>.Zero)))
            {
                return Vector128.Create((int)*(ushort*)first);
            }
            return LoadLine16(mask, first, 0, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe Vector128<int> LoadFlat32(
            Vector128<int> mask,
            long first,
            int isFlat,
            Vector128<int> laneOffsets,
            int hasLanes)
        {
            if (isFlat != 0 && (hasLanes != 0 || !Vector128.EqualsAll(mask, Vector128<int>.Zero)))
            {
                return Vector128.Create(*(int*)first);
            }
            return LoadLine32(mask, first, 0, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization |
                    MethodImplOptions.AggressiveInlining)]
        internal static unsafe (Vector128<long>, Vector128<long>) LoadFlat64(
            Vector128<int> mask,
            long first,
            int isFlat,
            Vector128<int> laneOffsets,
            int hasLanes)
        {
            if (isFlat != 0 && (hasLanes != 0 || !Vector128.EqualsAll(mask, Vector128<int>.Zero)))
            {
                var value = Vector128.Create(*(long*)first);
                return (value, value);
            }
            return LoadLine64(mask, first, 0, laneOffsets);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static int AreZero(Vector128<int> laneOffsets) =>
            Vector128.EqualsAll(laneOffsets, Vector128<int>.Zero) ? 1 : 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static int AreLaneNumbers(Vector128<int> laneOffsets) =>
            Vector128.EqualsAll(laneOffsets, Vector128.Create(0, 1, 2, 3)) ? 1 : 0;

        public static readonly MethodInfo AreZeroMethod =
            GetMethod(nameof(AreZero));
        public static readonly MethodInfo AreLaneNumbersMethod =
            GetMethod(nameof(AreLaneNumbers));

        private static readonly MethodInfo[] LoadFlatMethods =
        {
            GetMethod(nameof(LoadFlat8)),
            GetMethod(nameof(LoadFlat16)),
            GetMethod(nameof(LoadFlat32)),
            GetMethod(nameof(LoadFlat64)),
        };
        public static MethodInfo GetLoadFlatMethod(int size) =>
            LoadFlatMethods[BitOperations.Log2((uint)size)];

        private static readonly MethodInfo[] LoadLineMethods =
        {
            GetMethod(nameof(LoadLine8)),
            GetMethod(nameof(LoadLine16)),
            GetMethod(nameof(LoadLine32)),
            GetMethod(nameof(LoadLine64)),
        };
        private static readonly MethodInfo[] StoreLineMethods =
        {
            GetMethod(nameof(StoreLine8)),
            GetMethod(nameof(StoreLine16)),
            GetMethod(nameof(StoreLine32)),
            GetMethod(nameof(StoreLine64)),
        };

        // For elements of 1, 2, 4 or 8 bytes
        public static MethodInfo GetLoadLineMethod(int size) =>
            LoadLineMethods[BitOperations.Log2((uint)size)];
        public static MethodInfo GetStoreLineMethod(int size) =>
            StoreLineMethods[BitOperations.Log2((uint)size)];

        public static readonly MethodInfo Load8Method =
            GetMethod(nameof(Load8));
        public static readonly MethodInfo Load16Method =
            GetMethod(nameof(Load16));
        public static readonly MethodInfo Load32Method =
            GetMethod(nameof(Load32));
        public static readonly MethodInfo Load64Method =
            GetMethod(nameof(Load64));

        public static readonly MethodInfo Store8Method =
            GetMethod(nameof(Store8));
        public static readonly MethodInfo Store16Method =
            GetMethod(nameof(Store16));
        public static readonly MethodInfo Store32Method =
            GetMethod(nameof(Store32));
        public static readonly MethodInfo Store64Method =
            GetMethod(nameof(Store64));

        #endregion

        #region Misc

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void DebugAssertFailed(
            Vector128<int> mask,
            Vector128<int> value,
            string message,
            string fileName,
            int line,
            string method)
        {
            // Check if any lane failed the check
            var failedAssertionMask = XorU32(LoadAllLanesMask32(), value);
            if (BarrierPopCount32Scalar(mask, failedAssertionMask) != 0)
                Trace.Assert(false, message, $"@ {fileName}:{line} in {method}");
        }

        public static readonly MethodInfo DebugAssertFailedMethod =
            GetMethod(nameof(DebugAssertFailed));

        [SuppressMessage(
            "Globalization",
            "CA1303:Do not pass literals as localized parameters",
            Justification = "Basic invariant string")]
        internal static void DumpWarp32(Vector128<int> value, string label)
        {
            Console.Write(label);
            Console.WriteLine(value.ToString());
        }

        public static readonly MethodInfo DumpWarp32Method =
            GetMethod(nameof(DumpWarp32));

        [SuppressMessage(
            "Globalization",
            "CA1303:Do not pass literals as localized parameters",
            Justification = "Basic invariant string")]
        internal static void DumpWarp64((Vector128<long>, Vector128<long>) value, string label)
        {
            Console.Write(label);
            Console.Write(value.Item1.ToString());
            Console.Write(", ");
            Console.WriteLine(value.Item2.ToString());
        }

        public static readonly MethodInfo DumpWarp64Method =
            GetMethod(nameof(DumpWarp64));

        #endregion
    }
}

#endif