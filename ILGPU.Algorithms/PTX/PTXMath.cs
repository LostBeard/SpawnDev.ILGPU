// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: PTXMath.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.PTX;
using ILGPU.IR;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Runtime.CompilerServices;

// disable: max_line_length

namespace ILGPU.Algorithms.PTX
{
    /// <summary>
    /// Custom PTX-specific implementations.
    /// </summary>
    static partial class PTXMath
    {
        #region Code Generator

        /// <summary>
        /// Generates intrinsic math instructions for the following kinds:
        /// Rcp, Sqrt, Sin, Cos, Exp2, Log2, IsInf, IsNaN
        /// </summary>
        /// <param name="backend">The current backend.</param>
        /// <param name="codeGenerator">The code generator.</param>
        /// <param name="value">The value to generate code for.</param>
        public static void GenerateMathIntrinsic(
            PTXBackend backend,
            PTXCodeGenerator codeGenerator,
            Value value)
        {
            var arithmeticValue = value.AsNotNullCast<UnaryArithmeticValue>();
            var instruction = PTXInstructions.GetArithmeticOperation(
                arithmeticValue.Kind,
                arithmeticValue.ArithmeticBasicValueType,
                backend.Capabilities,
                codeGenerator.FastMath);

            var argument = codeGenerator.LoadPrimitive(arithmeticValue.Value);
            var targetRegister = codeGenerator.AllocateHardware(arithmeticValue);
            using var command = codeGenerator.BeginCommand(instruction);
            command.AppendArgument(targetRegister);
            command.AppendArgument(argument);
        }

        #endregion

        #region IsNaN & IsInfinity

        /// <summary cref="XMath.IsNaN(double)"/>
        public static bool IsNaN(double value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.IsNaN(float)"/>
        public static bool IsNaN(float value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.IsInfinity(double)"/>
        public static bool IsInfinity(double value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.IsInfinity(float)"/>
        public static bool IsInfinity(float value) =>
            throw new NotImplementedException();

        #endregion

        #region Rcp

        /// <summary cref="XMath.Rcp(double)" />
        public static double Rcp(double value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.Rcp(float)" />
        public static float Rcp(float value) =>
            throw new NotImplementedException();

        #endregion

        #region Rem

        /// <summary cref="XMath.Rem(double, double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Rem(double x, double y) =>
            // Exact (frac(|x * rcp(y)|) * |y| was not: 7 % 3 = 0.9999999999999991). See FloatRemainder.
            FloatRemainder.Rem(x, y);

        /// <summary cref="XMath.Rem(float, float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Rem(float x, float y) =>
            // Exact (frac(|x * rcp(y)|) * |y| was not: -7f % 3f = -1.0000005). See FloatRemainder.
            FloatRemainder.Rem(x, y);

        /// <summary cref="XMath.IEEERemainder(double, double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double IEEERemainder(double x, double y) =>
            FloatRemainder.IEEERemainder(x, y); // exact: a rounded quotient decided ties wrongly

        /// <summary cref="XMath.IEEERemainder(float, float)"/>
        public static float IEEERemainder(float x, float y) =>
            FloatRemainder.IEEERemainder(x, y); // exact: a rounded quotient decided ties wrongly

        #endregion

        #region Sqrt

        /// <summary cref="XMath.Sqrt(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Sqrt(double value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.Sqrt(float)" />
        public static float Sqrt(float value) =>
            throw new NotImplementedException();

        /// <summary cref="XMath.Rsqrt(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Rsqrt(double value) =>
            XMath.Rcp(XMath.Sqrt(value));

        /// <summary cref="XMath.Rsqrt(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Rsqrt(float value) =>
            XMath.Rcp(XMath.Sqrt(value));

        #endregion

        #region Floor & Ceiling

        /// <summary cref="XMath.Floor(double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Floor(double value) =>
            XMath.RoundingModes.RoundToNegativeInfinity(value);

        /// <summary cref="XMath.Floor(float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Floor(float value) =>
            XMath.RoundingModes.RoundToNegativeInfinity(value);

        /// <summary cref="XMath.Ceiling(double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Ceiling(double value) =>
            XMath.RoundingModes.RoundToPositiveInfinity(value);

        /// <summary cref="XMath.Ceiling(float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Ceiling(float value) =>
            XMath.RoundingModes.RoundToPositiveInfinity(value);

        #endregion

        #region Trig

        /// <summary cref="XMath.Sin(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Sin(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Sin(value);

        /// <summary cref="XMath.Sin(float)" />
        public static float Sin(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Sin(value);

        /// <summary cref="XMath.Sinh(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Sinh(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Sinh(value);

        /// <summary cref="XMath.Sinh(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Sinh(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Sinh(value);

        /// <summary cref="XMath.Asin(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Asin(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Asin(value);

        /// <summary cref="XMath.Asin(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Asin(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Asin(value);

        /// <summary cref="XMath.Cos(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Cos(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Cos(value);

        /// <summary cref="XMath.Cos(float)" />
        public static float Cos(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Cos(value);

        /// <summary cref="XMath.Cosh(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Cosh(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Cosh(value);

        /// <summary cref="XMath.Cosh(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Cosh(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Cosh(value);

        /// <summary cref="XMath.Acos(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Acos(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Acos(value);

        /// <summary cref="XMath.Acos(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Acos(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Acos(value);

        /// <summary cref="XMath.Tan(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Tan(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Tan(value);

        /// <summary cref="XMath.Tan(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Tan(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Tan(value);

        /// <summary cref="XMath.Tanh(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Tanh(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Tanh(value);

        /// <summary cref="XMath.Tanh(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Tanh(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Tanh(value);

        /// <summary cref="XMath.Atan(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Atan(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Atan(value);

        /// <summary cref="XMath.Atan(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Atan(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Atan(value);

        /// <summary cref="XMath.Atan2(double, double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Atan2(double y, double x) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Atan2(y, x);

        /// <summary cref="XMath.Atan2(float, float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Atan2(float y, float x) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Atan2(y, x);

        #endregion

        #region Pow

        //
        // List of expected return values for Math.Pow
        //
        // Source: https://docs.microsoft.com/en-us/dotnet/api/system.math.pow
        //
        // IMPORTANT: There are implementation differences between .NET Framework and .NET Core.
        // For example, calling Math.Pow(NaN, 0.0) :
        //  net471 returns NaN, following rule #1
        //  netcoreapp2.1 returns 1.0, following rule #2
        //
        // IMPORTANT: Our unit tests currently run using netcoreapp2.1, so we are matching that implementation.
        // Also, netcoreapp2.1 appears to more closely match the IEEE 754 standard.
        //
        // Rule #   Parameters                                  Return value            Notes
        // (1)      x or y = NaN.                               NaN
        //
        // (2)      x = Any value except NaN; y = 0.            1                       * netcoreapp2.1 returns 1 even when y = NaN
        //                                                                              * netcoreapp2.1 applies this first, before Rule #1
        //
        // (3)      x = NegativeInfinity; y < 0.                0
        //
        // (4)      x = NegativeInfinity; y is a positive       NegativeInfinity
        //          odd integer.
        //
        // (5)      x = NegativeInfinity; y is positive         PositiveInfinity
        //          but not an odd integer.
        //
        // (6)      x < 0 but not NegativeInfinity; y is        NaN
        //          not an integer, NegativeInfinity, or
        //          PositiveInfinity.
        //
        // (7)      x = -1; y = NegativeInfinity or             NaN                     * netcoreapp2.1 returns 1
        //          PositiveInfinity.                                                   * net471 returns NaN
        //
        // (8)      -1 < x < 1; y = NegativeInfinity.           PositiveInfinity
        //
        // (9)      -1 < x < 1; y = PositiveInfinity.           0
        //
        // (10)     x < -1 or x > 1; y = NegativeInfinity.      0
        //
        // (11)     x < -1 or x > 1; y = PositiveInfinity.      PositiveInfinity
        //
        // (12)     x = 0; y < 0.                               PositiveInfinity
        //
        // (13)     x = 0; y > 0.                               0
        //
        // (14)     x = 1; y is any value except NaN.           1                       * netcoreapp2.1 applies this first, before Rule #1
        //
        // (15)     x = PositiveInfinity; y < 0.                0
        //
        // (16)     x = PositiveInfinity; y > 0.                PositiveInfinity
        //

        /// <summary cref="XMath.Pow(double, double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Pow(double @base, double exp) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Pow(@base, exp);

        /// <summary cref="XMath.Pow(float, float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Pow(float @base, float exp) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Pow(@base, exp);

        /// <summary>
        /// Tests if a floating point value is an integer
        /// </summary>
        /// <param name="value">The value to check</param>
        /// <returns>True, if the value is an integer</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsInteger(double value)
        {
            var remainder = XMath.Abs(value) % 2.0;
            return remainder == 0.0 || remainder == 1.0;
        }

        /// <summary>
        /// Tests if a floating point value is an integer
        /// </summary>
        /// <param name="value">The value to check</param>
        /// <returns>True, if the value is an integer</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsInteger(float value)
        {
            var remainder = XMath.Abs(value) % 2.0f;
            return remainder == 0.0f || remainder == 1.0f;
        }

        /// <summary>
        /// Tests if a floating point value is an odd integer
        /// </summary>
        /// <param name="value">The value to check</param>
        /// <returns>True, if the value is an odd integer</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsOddInteger(double value)
        {
            var remainder = XMath.Abs(value) % 2.0;
            return remainder == 1.0;
        }

        /// <summary>
        /// Tests if a floating point value is an odd integer
        /// </summary>
        /// <param name="value">The value to check</param>
        /// <returns>True, if the value is an odd integer</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsOddInteger(float value)
        {
            var remainder = XMath.Abs(value) % 2.0f;
            return remainder == 1.0f;
        }

        /// <summary cref="XMath.Exp(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Exp(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Exp(value);

        /// <summary cref="XMath.Exp(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        /// <remarks>
        /// The core PTX backend's <see cref="ILGPU.Backends.PTX.PTXAccurateMath.Exp"/>
        /// (2.07 ulp; used only when LibDevice is not loaded). The former
        /// <c>Exp2(value / ln 2)</c> rounded the product first: up to 63.8 ulp.
        /// </remarks>
        public static float Exp(float value) =>
            ILGPU.Backends.PTX.PTXAccurateMath.Exp(value);

        /// <summary cref="XMath.Exp2(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Exp2(double value) =>
            // Exp(value / log2 e) rounded the product first, so the error grew with |value|
            IntrinsicMath.Accurate.Exp2(value);

        /// <summary cref="XMath.Exp2(float)" />
        public static float Exp2(float value) =>
            throw new NotImplementedException();

        #endregion

        #region Log

        /// <summary cref="XMath.Log(double, double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Log(double value, double newBase)
        {
            if (value < 0.0 ||
                newBase < 0.0 ||
                (value != 1.0 && newBase == 0.0) ||
                (value != 1.0 && newBase == double.PositiveInfinity) ||
                XMath.IsNaN(value) ||
                XMath.IsNaN(newBase) ||
                newBase == 1.0)
            {
                return double.NaN;
            }

            if (value == 0.0)
            {
                if (0.0 < newBase && newBase < 1.0)
                    return double.PositiveInfinity;
                else if (newBase > 1.0)
                    return double.NegativeInfinity;
            }

            if (value == double.PositiveInfinity)
            {
                if (0.0 < newBase && newBase < 1.0)
                    return double.NegativeInfinity;
                else if (newBase > 1.0)
                    return double.PositiveInfinity;
            }

            if (value == 1.0 && (newBase == 0.0 || newBase == double.PositiveInfinity))
                return 0.0;

            return Log(value) * XMath.Rcp(Log(newBase));
        }

        /// <summary cref="XMath.Log(float, float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Log(float value, float newBase)
        {
            if (value < 0.0f ||
                newBase < 0.0f ||
                (value != 1.0f && newBase == 0.0f) ||
                (value != 1.0f && newBase == float.PositiveInfinity) ||
                XMath.IsNaN(value) ||
                XMath.IsNaN(newBase) ||
                newBase == 1.0f)
            {
                return float.NaN;
            }

            if (value == 0.0f)
            {
                if (0.0f < newBase && newBase < 1.0f)
                    return float.PositiveInfinity;
                else if (newBase > 1.0f)
                    return float.NegativeInfinity;
            }

            if (value == float.PositiveInfinity)
            {
                if (0.0f < newBase && newBase < 1.0f)
                    return float.NegativeInfinity;
                else if (newBase > 1.0f)
                    return float.PositiveInfinity;
            }

            if (value == 1.0f && (newBase == 0.0f || newBase == float.PositiveInfinity))
                return 0.0f;

            return Log(value) * XMath.Rcp(Log(newBase));
        }

        /// <summary cref="XMath.Log(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Log(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log(value);

        /// <summary cref="XMath.Log(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Log(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log(value);

        /// <summary cref="XMath.Log10(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Log10(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log10(value);

        /// <summary cref="XMath.Log10(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Log10(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log10(value);

        /// <summary cref="XMath.Log2(double)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Log2(double value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log2(value);

        /// <summary cref="XMath.Log2(float)" />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Log2(float value) =>
            // without LibDevice: the accurate implementation (IntrinsicMath.Accurate), as the core PTX backend registers it
            IntrinsicMath.Accurate.Log2(value);

        #endregion

        #region Round

        /// <summary>
        /// Generates the rounding instruction for <see cref="XMath.RoundToEven(float)"/>
        /// and <see cref="XMath.RoundToEven(double)"/>.
        /// </summary>
        public static void GenerateRoundToEven(
            PTXBackend backend,
            PTXCodeGenerator codeGenerator,
            Value value)
        {
            var call = value.AsNotNullCast<MethodCall>();
            var argument = codeGenerator.LoadPrimitive(call[0]);
            var target = codeGenerator.AllocateHardware(value);
            using var command = codeGenerator.BeginCommand(
                call[0].BasicValueType == BasicValueType.Float64
                ? "cvt.rni.f64.f64"
                : "cvt.rni.f32.f32");
            command.AppendArgument(target);
            command.AppendArgument(argument);
        }

        /// <summary cref="XMath.RoundAwayFromZero(double)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double RoundAwayFromZero(double value)
        {
            // value - truncated is exact
            double truncated = XMath.Truncate(value);
            return XMath.Abs(value - truncated) >= 0.5
                ? truncated + Utilities.Select(value < 0.0, -1.0, 1.0)
                : truncated;
        }

        /// <summary cref="XMath.RoundAwayFromZero(float)"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float RoundAwayFromZero(float value)
        {
            float truncated = XMath.Truncate(value);
            return XMath.Abs(value - truncated) >= 0.5f
                ? truncated + Utilities.Select(value < 0.0f, -1.0f, 1.0f)
                : truncated;
        }

        #endregion
    }
}
