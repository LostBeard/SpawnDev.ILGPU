// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: IntrinsicMath.Accurate.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
//
// The logarithms follow musl libc's logf.c / log2f.c / log10f.c (FreeBSD e_logf.c and
// friends), whose constants are reused below. musl is licensed under the MIT license:
//   Copyright (c) 2005-2020 Rich Felker, et al. Permission is hereby granted, free of
//   charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without
//   limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
//   and/or sell copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions: The above copyright notice
//   and this permission notice shall be included in all copies or substantial portions of
//   the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
//   The FreeBSD sources carry: Copyright (C) 1993 by Sun Microsystems, Inc. All rights
//   reserved. Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use,
//   copy, modify, and distribute this software is freely granted, provided that this
//   notice is preserved.
// ---------------------------------------------------------------------------------------

using System;

namespace ILGPU
{
    // Accurate float math in plain arithmetic, integer ops and bit casts (no lookup arrays, no loops), for the targets
    // whose own functions are approximations: CUDA without the toolkit's LibDevice (the driver alone: lg2.approx,
    // sin.approx and cos.approx with no range reduction; Log2(0.99999994f) was 23,947,836 ulp off and sin(-1994.874f)
    // 2.7e-4 off in the ILGPU 5.4.75 gate on a driver-only machine, 2026-12-13). Test: BackendTestBase.MathAccuracy
    // (every function on every lane against the host) and the host-side exhaustive checks noted per function.
    partial class IntrinsicMath
    {
        /// <summary>
        /// Accurate single-precision functions, usable on every backend.
        /// </summary>
        public static class Accurate
        {
            #region Logarithms

            private const float LogLg1 = 0.6666666269302368f;     // 0x3f2aaaaa
            private const float LogLg2 = 0.40000972151756287f;    // 0x3eccce13
            private const float LogLg3 = 0.2849878668785095f;     // 0x3e91e9ee
            private const float LogLg4 = 0.24279078841209412f;    // 0x3e789e26
            private const float LogLn2Hi = 0.6931381225585938f;   // 0x3f317180
            private const float LogLn2Lo = 9.05800061445916e-06f; // 0x3717f7d1
            private const float LogIvLn2Hi = 1.44287109375f;      // 0x3fb8b000
            private const float LogIvLn2Lo = -1.7605285393074155e-04f; // 0xb9389ad4
            private const float LogIvLn10Hi = 0.434326171875f;    // 0x3ede6000
            private const float LogIvLn10Lo = -3.168997136526741e-05f; // 0xb804ead9
            private const float LogLog10Of2Hi = 0.3010292053222656f; // 0x3e9a2080
            private const float LogLog10Of2Lo = 7.903415166765626e-07f; // 0x355427db

            /// <summary>
            /// Splits a positive finite x into 2^k (1 + f) with sqrt(2)/2 &lt; 1 + f &lt; sqrt(2)
            /// and evaluates the shared kernel: s = f / (2 + f), R(s^2), hfsq = f^2 / 2.
            /// Returns false (with the result in <paramref name="special"/>) for zero, negative
            /// numbers, infinity and NaN.
            /// </summary>
            private static bool LogReduce(
                float x,
                out int k,
                out float f,
                out float s,
                out float hfsq,
                out float r,
                out float special)
            {
                uint ix = Interop.FloatAsInt(x);
                k = 0;
                f = s = hfsq = r = special = 0.0f;
                if (ix < 0x00800000u || (ix >> 31) != 0)
                {
                    if ((ix << 1) == 0)
                    {
                        special = float.NegativeInfinity;   // log(+-0) = -inf
                        return false;
                    }
                    if ((ix >> 31) != 0)
                    {
                        special = float.NaN;                // log(negative) = NaN
                        return false;
                    }
                    // a subnormal number: scale it up
                    k = -25;
                    ix = Interop.FloatAsInt(x * 33554432.0f);
                }
                else if (ix >= 0x7f800000u)
                {
                    special = x;                            // +inf or NaN
                    return false;
                }

                // reduce x into [sqrt(2)/2, sqrt(2)]
                ix += 0x3f800000u - 0x3f3504f3u;
                k += (int)(ix >> 23) - 0x7f;
                ix = (ix & 0x007fffffu) + 0x3f3504f3u;
                f = Interop.IntAsFloat(ix) - 1.0f;
                s = f / (2.0f + f);
                float z = s * s;
                float w = z * z;
                r = z * (LogLg1 + w * LogLg3) + w * (LogLg2 + w * LogLg4);
                hfsq = 0.5f * f * f;
                return true;
            }

            /// <summary>
            /// The natural logarithm of <paramref name="x"/> (musl logf).
            /// </summary>
            public static float Log(float x)
            {
                if (!LogReduce(x, out int k, out float f, out float s, out float hfsq, out float r, out float special))
                    return special;
                float dk = k;
                return s * (hfsq + r) + dk * LogLn2Lo - hfsq + f + dk * LogLn2Hi;
            }

            /// <summary>
            /// The base-2 logarithm of <paramref name="x"/> (musl log2f): exact 0 at 1 and an
            /// exact integer at every power of two.
            /// </summary>
            public static float Log2(float x)
            {
                if (!LogReduce(x, out int k, out float f, out float s, out float hfsq, out float r, out float special))
                    return special;
                // f - hfsq in a high part with 12 trailing zero bits (its products below are exact) and a low part
                float hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xfffff000u);
                float lo = f - hi - hfsq + s * (hfsq + r);
                return (lo + hi) * LogIvLn2Lo + lo * LogIvLn2Hi + hi * LogIvLn2Hi + k;
            }

            /// <summary>
            /// The base-10 logarithm of <paramref name="x"/> (musl log10f).
            /// </summary>
            public static float Log10(float x)
            {
                if (!LogReduce(x, out int k, out float f, out float s, out float hfsq, out float r, out float special))
                    return special;
                float hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xfffff000u);
                float lo = f - hi - hfsq + s * (hfsq + r);
                float dk = k;
                return dk * LogLog10Of2Lo + (lo + hi) * LogIvLn10Lo + lo * LogIvLn10Hi + hi * LogIvLn10Hi + dk * LogLog10Of2Hi;
            }

            private const double LogLn2HiD = 6.93147180369123816490e-01;     // 0x3fe62e42 fee00000
            private const double LogLn2LoD = 1.90821492927058770002e-10;     // 0x3dea39ef 35793c76
            private const double LogIvLn2HiD = 1.44269504072144627571e+00;   // 0x3ff71547 65200000
            private const double LogIvLn2LoD = 1.67517131648865118353e-10;   // 0x3de705fc 2eefa200
            private const double LogIvLn10HiD = 4.34294481878168880939e-01;  // 0x3fdbcb7b 15200000
            private const double LogIvLn10LoD = 2.50829467116452752298e-11;  // 0x3dbb9438 ca9aadd5
            private const double LogLog10Of2HiD = 3.01029995663611771306e-01; // 0x3fd34413 509f6000
            private const double LogLog10Of2LoD = 3.69423907715893078616e-13; // 0x3d59fef3 11f12b36

            /// <summary>
            /// The double version of <see cref="LogReduce(float, out int, out float, out float,
            /// out float, out float, out float)"/> (musl log.c): Lg1 to Lg7.
            /// </summary>
            private static bool LogReduce(
                double x,
                out int k,
                out double f,
                out double s,
                out double hfsq,
                out double r,
                out double special)
            {
                ulong u = Interop.FloatAsInt(x);
                uint hx = (uint)(u >> 32);
                k = 0;
                f = s = hfsq = r = special = 0.0;
                if (hx < 0x00100000u || (hx >> 31) != 0)
                {
                    if ((u << 1) == 0)
                    {
                        special = double.NegativeInfinity;
                        return false;
                    }
                    if ((hx >> 31) != 0)
                    {
                        special = double.NaN;
                        return false;
                    }
                    // a subnormal number: scale it up
                    k = -54;
                    u = Interop.FloatAsInt(x * 18014398509481984.0);
                    hx = (uint)(u >> 32);
                }
                else if (hx >= 0x7ff00000u)
                {
                    special = x;
                    return false;
                }

                // reduce x into [sqrt(2)/2, sqrt(2)]
                hx += 0x3ff00000u - 0x3fe6a09eu;
                k += (int)(hx >> 20) - 0x3ff;
                hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
                u = ((ulong)hx << 32) | (u & 0xffffffffUL);
                f = Interop.IntAsFloat(u) - 1.0;
                hfsq = 0.5 * f * f;
                s = f / (2.0 + f);
                double z = s * s;
                double w = z * z;
                double t1 = w * (Log1PLg2 + w * (Log1PLg4 + w * Log1PLg6));
                double t2 = z * (Log1PLg1 + w * (Log1PLg3 + w * (Log1PLg5 + w * Log1PLg7)));
                r = t2 + t1;
                return true;
            }

            /// <summary>
            /// The natural logarithm of <paramref name="x"/> (musl log).
            /// </summary>
            public static double Log(double x)
            {
                if (!LogReduce(x, out int k, out double f, out double s, out double hfsq, out double r, out double special))
                    return special;
                double dk = k;
                return s * (hfsq + r) + dk * LogLn2LoD - hfsq + f + dk * LogLn2HiD;
            }

            /// <summary>
            /// The base-2 logarithm of <paramref name="x"/> (musl log2): exact 0 at 1 and an
            /// exact integer at every power of two.
            /// </summary>
            public static double Log2(double x)
            {
                if (!LogReduce(x, out int k, out double f, out double s, out double hfsq, out double r, out double special))
                    return special;
                double hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xffffffff00000000UL);
                double lo = f - hi - hfsq + s * (hfsq + r);
                double valHi = hi * LogIvLn2HiD;
                double valLo = (lo + hi) * LogIvLn2LoD + lo * LogIvLn2HiD;
                double y = k;
                double w = y + valHi;
                valLo += (y - w) + valHi;
                return valLo + w;
            }

            /// <summary>
            /// The base-10 logarithm of <paramref name="x"/> (musl log10).
            /// </summary>
            public static double Log10(double x)
            {
                if (!LogReduce(x, out int k, out double f, out double s, out double hfsq, out double r, out double special))
                    return special;
                double hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xffffffff00000000UL);
                double lo = f - hi - hfsq + s * (hfsq + r);
                double valHi = hi * LogIvLn10HiD;
                double dk = k;
                double y = dk * LogLog10Of2HiD;
                double valLo = dk * LogLog10Of2LoD + (lo + hi) * LogIvLn10LoD + lo * LogIvLn10HiD;
                double w = y + valHi;
                valLo += (y - w) + valHi;
                return valLo + w;
            }

            #endregion

            #region Exponentials

            private const float ExpLn2Hi = 0.693145751953125f;      // 0x3f317200
            private const float ExpLn2Lo = 1.428606765330187e-06f;  // 0x35bfbe8e
            private const float ExpInvLn2 = 1.4426950216293335f;    // 0x3fb8aa3b
            private const float ExpP1 = 0.16666625440120697f;       // 0x3e2aaa8f
            private const float ExpP2 = -0.0027667332906275988f;    // 0xbb355215
            private const float Expm1Q1 = -0.03333321213722229f;    // 0xbd088868
            private const float Expm1Q2 = 0.0015807170420885086f;   // 0x3acf3010

            /// <summary>
            /// y 2^k for any k a float exponent can produce here (two exact scalings, so a
            /// subnormal result rounds once).
            /// </summary>
            private static float ScaleB(float y, int k)
            {
                if (k > 127)
                {
                    y = Keep(y * 1.7014118346046923e+38f);     // 2^127 (kept: a reassociating compiler would fold the two scales)
                    k -= 127;
                    if (k > 127)
                        k = 127;
                }
                else if (k < -126)
                {
                    y = Keep(y * 1.9721522630525295e-31f);     // 2^-102 (2^-126 2^24: y stays normal; kept, as above)
                    k += 102;
                    if (k < -126)
                        k = -126;
                }
                return y * Interop.IntAsFloat((uint)(0x7f + k) << 23);
            }

            /// <summary>
            /// e raised to <paramref name="x"/> (musl expf), portable: overflow to +inf,
            /// underflow through the subnormals to 0.
            /// </summary>
            public static float Exp(float x)
            {
                uint hx = Interop.FloatAsInt(x);
                bool sign = (hx >> 31) != 0;
                hx &= 0x7fffffffu;
                if (hx >= 0x42aeac50u)
                {
                    // |x| >= 87.33655 or NaN
                    if (hx > 0x7f800000u)
                        return x;                              // NaN
                    if (hx >= 0x42b17218u && !sign)
                        return float.PositiveInfinity;         // x >= 88.722839
                    if (sign && hx >= 0x42cff1b5u)
                        return 0.0f;                           // x <= -103.972084
                }
                int k;
                float hi, lo;
                if (hx > 0x3eb17218u)
                {
                    // |x| > ln2 / 2
                    if (hx > 0x3f851592u)
                        k = (int)(ExpInvLn2 * x + (sign ? -0.5f : 0.5f));
                    else
                        k = sign ? -1 : 1;
                    hi = x - k * ExpLn2Hi;
                    lo = k * ExpLn2Lo;
                    x = hi - lo;
                }
                else if (hx > 0x39000000u)
                {
                    // |x| > 2^-14
                    k = 0;
                    hi = x;
                    lo = 0.0f;
                }
                else
                {
                    return 1.0f + x;
                }
                float xx = x * x;
                float c = x - xx * (ExpP1 + xx * ExpP2);
                float y = 1.0f + (x * c / (2.0f - c) - lo + hi);
                return k == 0 ? y : ScaleB(y, k);
            }

            /// <summary>
            /// e^x - 1, accurate for x near 0 (musl expm1f).
            /// </summary>
            public static float Expm1(float x)
            {
                uint u = Interop.FloatAsInt(x);
                uint hx = u & 0x7fffffffu;
                bool sign = (u >> 31) != 0;
                if (hx >= 0x4195b844u)
                {
                    // |x| >= 27 ln2
                    if (hx > 0x7f800000u)
                        return x;                              // NaN
                    if (sign)
                        return -1.0f;
                    if (hx > 0x42b17217u)
                        return float.PositiveInfinity;         // x > log(FLT_MAX)
                }
                int k;
                float c = 0.0f;
                if (hx > 0x3eb17218u)
                {
                    // |x| > ln2 / 2
                    float hi, lo;
                    if (hx < 0x3f851592u)
                    {
                        // and |x| < 1.5 ln2
                        if (!sign)
                        {
                            hi = x - LogLn2Hi;
                            lo = LogLn2Lo;
                            k = 1;
                        }
                        else
                        {
                            hi = x + LogLn2Hi;
                            lo = -LogLn2Lo;
                            k = -1;
                        }
                    }
                    else
                    {
                        k = (int)(ExpInvLn2 * x + (sign ? -0.5f : 0.5f));
                        float t = k;
                        hi = x - t * LogLn2Hi;
                        lo = t * LogLn2Lo;
                    }
                    x = hi - lo;
                    c = (hi - x) - lo;
                }
                else if (hx < 0x33000000u)
                {
                    return x;                                  // |x| < 2^-25
                }
                else
                {
                    k = 0;
                }
                float hfx = 0.5f * x;
                float hxs = x * hfx;
                float r1 = 1.0f + hxs * (Expm1Q1 + hxs * Expm1Q2);
                float t3 = 3.0f - r1 * hfx;
                float e = hxs * ((r1 - t3) / (6.0f - x * t3));
                if (k == 0)
                    return x - (x * e - hxs);
                e = x * (e - c) - c;
                e -= hxs;
                if (k == -1)
                    return 0.5f * (x - e) - 0.5f;
                if (k == 1)
                {
                    if (x < -0.25f)
                        return -2.0f * (e - (x + 0.5f));
                    return 1.0f + 2.0f * (x - e);
                }
                float twopk = Interop.IntAsFloat((uint)(0x7f + k) << 23);
                if (k < 0 || k > 56)
                {
                    float y = x - e + 1.0f;
                    // kept: y * 2 * 2^127 regrouped is y * inf (Apple's Metal: sinh(88.7) NaN, 2026-12-15)
                    y = k == 128 ? Keep(y * 2.0f) * 1.7014118346046923e+38f : y * twopk;
                    return y - 1.0f;
                }
                float uf = Interop.IntAsFloat((uint)(0x7f - k) << 23);
                return k < 23
                    ? (x - e + (1.0f - uf)) * twopk
                    : (x - (e + uf) + 1.0f) * twopk;
            }

            /// <summary>
            /// e^x for x above log(FLT_MAX), scaled so exp does not overflow before the
            /// final product (musl __expo2f, k = 235).
            /// </summary>
            private static float Expo2(float x, float sign)
            {
                const float kln2 = 162.88958740234375f;            // 0x4322e3bc
                float scale = Interop.IntAsFloat((uint)(0x7f + 235 / 2) << 23);
                return Keep(Exp(x - kln2) * (sign * scale)) * scale;
            }

            /// <summary>The hyperbolic sine of <paramref name="x"/> (musl sinhf).</summary>
            public static float Sinh(float x)
            {
                float h = x < 0 || (x == 0 && float.IsNegative(x)) ? -0.5f : 0.5f;
                float absx = Math.Abs(x);
                uint w = Interop.FloatAsInt(absx);
                if (w < 0x42b17217u)
                {
                    // |x| < log(FLT_MAX)
                    float t = Expm1(absx);
                    if (w < 0x3f800000u)
                    {
                        if (w < 0x3f800000u - (12u << 23))
                            return x;
                        return h * (2.0f * t - t * t / (t + 1.0f));
                    }
                    return h * (t + t / (t + 1.0f));
                }
                if (w > 0x7f800000u)
                    return x;                                  // NaN
                return Expo2(absx, 2.0f * h);
            }

            /// <summary>The hyperbolic cosine of <paramref name="x"/> (musl coshf).</summary>
            public static float Cosh(float x)
            {
                x = Math.Abs(x);
                uint w = Interop.FloatAsInt(x);
                if (w < 0x3f317217u)
                {
                    // |x| < log(2)
                    if (w < 0x3f800000u - (12u << 23))
                        return 1.0f;
                    float t = Expm1(x);
                    return 1.0f + t * t / (2.0f * (1.0f + t));
                }
                if (w < 0x42b17217u)
                {
                    float t = Exp(x);
                    return 0.5f * (t + 1.0f / t);
                }
                if (w > 0x7f800000u)
                    return x;                                  // NaN
                return Expo2(x, 1.0f);
            }

            /// <summary>The hyperbolic tangent of <paramref name="x"/> (musl tanhf).</summary>
            public static float Tanh(float x)
            {
                uint w = Interop.FloatAsInt(x);
                bool sign = (w >> 31) != 0;
                w &= 0x7fffffffu;
                x = Interop.IntAsFloat(w);
                if (w > 0x7f800000u)
                    return Interop.IntAsFloat(Interop.FloatAsInt(x) | (sign ? 0x80000000u : 0u)); // NaN
                if (w > 0x41200000u)
                    return sign ? -1.0f : 1.0f;                // |x| > 10
                if (w < 0x00800000u)
                    return sign ? -x : x;                      // |x| is subnormal
                // one expm1 for every case (a shader inlines each call site: three of them made tanh 136K chars of
                // WGSL): expm1(2|x|) above log(5/3) / 2 ~= 0.2554, expm1(-2|x|) below
                bool small = w <= 0x3e82c578u;
                float e = Expm1(small ? -2.0f * x : 2.0f * x);
                float t;
                if (w > 0x3f0c9f54u)
                    t = 1.0f - 2.0f / (e + 2.0f);             // |x| > log(3) / 2 ~= 0.5493
                else if (!small)
                    t = e / (e + 2.0f);
                else
                    t = -e / (e + 2.0f);
                return sign ? -t : t;
            }

            private const double ExpInvLn2D = 1.44269504088896338700e+00;
            private const double ExpP1D = 1.66666666666666019037e-01;  // 0x3fc55555 5555553e
            private const double ExpP2D = -2.77777777770155933842e-03; // 0xbf66c16c 16bebd93
            private const double ExpP3D = 6.61375632143793436117e-05;  // 0x3f11566a af25de2c
            private const double ExpP4D = -1.65339022054652515390e-06; // 0xbebbbd41 c5d26bf1
            private const double ExpP5D = 4.13813679705723846039e-08;  // 0x3e663769 72bea4d0
            private const double Expm1Q1D = -3.33333333333331316428e-02; // 0xbfa11111 111110f4
            private const double Expm1Q2D = 1.58730158725481460165e-03;  // 0x3f5a01a0 19fe5585
            private const double Expm1Q3D = -7.93650757867487942473e-05; // 0xbf14ce19 9eaadbb7
            private const double Expm1Q4D = 4.00821782732936239552e-06;  // 0x3ed0cfca 86e65239
            private const double Expm1Q5D = -2.01099218183624371326e-07; // 0xbe8afdb7 6e09c32d

            /// <summary>y 2^k for any k the double functions here produce.</summary>
            private static double ScaleB(double y, int k)
            {
                if (k > 1023)
                {
                    y *= 8.98846567431158e+307;                // 2^1023
                    k -= 1023;
                    if (k > 1023)
                        k = 1023;
                }
                else if (k < -1022)
                {
                    y *= 2.004168360008973e-292;               // 2^-969 (2^-1022 2^53: y stays normal)
                    k += 969;
                    if (k < -1022)
                        k = -1022;
                }
                return y * Interop.IntAsFloat((ulong)(0x3ff + k) << 52);
            }

            /// <summary>e raised to <paramref name="x"/> (musl exp).</summary>
            public static double Exp(double x)
            {
                uint hx = (uint)(Interop.FloatAsInt(x) >> 32);
                bool sign = (hx >> 31) != 0;
                hx &= 0x7fffffffu;
                if (hx >= 0x4086232bu)
                {
                    // |x| >= 708.39 or NaN
                    if (double.IsNaN(x))
                        return x;
                    if (x > 709.782712893383973096)
                        return double.PositiveInfinity;
                    if (x < -745.13321910194110842)
                        return 0.0;
                }
                int k;
                double hi, lo;
                if (hx > 0x3fd62e42u)
                {
                    // |x| > ln2 / 2
                    if (hx >= 0x3ff0a2b2u)
                        k = (int)(ExpInvLn2D * x + (sign ? -0.5 : 0.5));
                    else
                        k = sign ? -1 : 1;
                    hi = x - k * LogLn2HiD;
                    lo = k * LogLn2LoD;
                    x = hi - lo;
                }
                else if (hx > 0x3e300000u)
                {
                    // |x| > 2^-28
                    k = 0;
                    hi = x;
                    lo = 0.0;
                }
                else
                {
                    return 1.0 + x;
                }
                double xx = x * x;
                double c = x - xx * (ExpP1D + xx * (ExpP2D + xx * (ExpP3D + xx * (ExpP4D + xx * ExpP5D))));
                double y = 1.0 + (x * c / (2.0 - c) - lo + hi);
                return k == 0 ? y : ScaleB(y, k);
            }

            /// <summary>e^x - 1, accurate for x near 0 (musl expm1).</summary>
            public static double Expm1(double x)
            {
                ulong u = Interop.FloatAsInt(x);
                uint hx = (uint)(u >> 32) & 0x7fffffffu;
                bool sign = (u >> 63) != 0;
                if (hx >= 0x4043687au)
                {
                    // |x| >= 56 ln2
                    if (double.IsNaN(x))
                        return x;
                    if (sign)
                        return -1.0;
                    if (x > 7.09782712893383973096e+02)
                        return double.PositiveInfinity;
                }
                int k;
                double c = 0.0;
                if (hx > 0x3fd62e42u)
                {
                    // |x| > ln2 / 2
                    double hi, lo;
                    if (hx < 0x3ff0a2b2u)
                    {
                        // and |x| < 1.5 ln2
                        if (!sign)
                        {
                            hi = x - LogLn2HiD;
                            lo = LogLn2LoD;
                            k = 1;
                        }
                        else
                        {
                            hi = x + LogLn2HiD;
                            lo = -LogLn2LoD;
                            k = -1;
                        }
                    }
                    else
                    {
                        k = (int)(ExpInvLn2D * x + (sign ? -0.5 : 0.5));
                        double t = k;
                        hi = x - t * LogLn2HiD;
                        lo = t * LogLn2LoD;
                    }
                    x = hi - lo;
                    c = (hi - x) - lo;
                }
                else if (hx < 0x3c900000u)
                {
                    return x;                                  // |x| < 2^-54
                }
                else
                {
                    k = 0;
                }
                double hfx = 0.5 * x;
                double hxs = x * hfx;
                double r1 = 1.0 + hxs * (Expm1Q1D + hxs * (Expm1Q2D + hxs * (Expm1Q3D + hxs * (Expm1Q4D + hxs * Expm1Q5D))));
                double t3 = 3.0 - r1 * hfx;
                double e = hxs * ((r1 - t3) / (6.0 - x * t3));
                if (k == 0)
                    return x - (x * e - hxs);
                e = x * (e - c) - c;
                e -= hxs;
                if (k == -1)
                    return 0.5 * (x - e) - 0.5;
                if (k == 1)
                {
                    if (x < -0.25)
                        return -2.0 * (e - (x + 0.5));
                    return 1.0 + 2.0 * (x - e);
                }
                double twopk = Interop.IntAsFloat((ulong)(0x3ff + k) << 52);
                if (k < 0 || k > 56)
                {
                    double y = x - e + 1.0;
                    y = k == 1024 ? y * 2.0 * 8.98846567431158e+307 : y * twopk;
                    return y - 1.0;
                }
                double uf = Interop.IntAsFloat((ulong)(0x3ff - k) << 52);
                return k < 20
                    ? (x - e + (1.0 - uf)) * twopk
                    : (x - (e + uf) + 1.0) * twopk;
            }

            /// <summary>e^x for x above log(DBL_MAX), scaled (musl __expo2, k = 2043).</summary>
            private static double Expo2(double x, double sign)
            {
                const double kln2 = 1416.0996898839683;            // 2043 ln2
                double scale = Interop.IntAsFloat((ulong)(0x3ff + 2043 / 2) << 52);
                return Exp(x - kln2) * (sign * scale) * scale;
            }

            /// <summary>The hyperbolic sine of <paramref name="x"/> (musl sinh).</summary>
            public static double Sinh(double x)
            {
                ulong u = Interop.FloatAsInt(x);
                double h = (u >> 63) != 0 ? -0.5 : 0.5;
                u &= 0x7fffffffffffffffUL;
                double absx = Interop.IntAsFloat(u);
                uint w = (uint)(u >> 32);
                if (w < 0x40862e42u)
                {
                    // |x| < log(DBL_MAX)
                    double t = Expm1(absx);
                    if (w < 0x3ff00000u)
                    {
                        if (w < 0x3ff00000u - (26u << 20))
                            return x;
                        return h * (2.0 * t - t * t / (t + 1.0));
                    }
                    return h * (t + t / (t + 1.0));
                }
                if (double.IsNaN(x))
                    return x;
                return Expo2(absx, 2.0 * h);
            }

            /// <summary>The hyperbolic cosine of <paramref name="x"/> (musl cosh).</summary>
            public static double Cosh(double x)
            {
                x = Math.Abs(x);
                uint w = (uint)(Interop.FloatAsInt(x) >> 32);
                if (w < 0x3fe62e42u)
                {
                    // |x| < log(2)
                    if (w < 0x3ff00000u - (26u << 20))
                        return 1.0;
                    double t = Expm1(x);
                    return 1.0 + t * t / (2.0 * (1.0 + t));
                }
                if (w < 0x40862e42u)
                {
                    double t = Exp(x);
                    return 0.5 * (t + 1.0 / t);
                }
                if (double.IsNaN(x))
                    return x;
                return Expo2(x, 1.0);
            }

            /// <summary>The hyperbolic tangent of <paramref name="x"/> (musl tanh).</summary>
            public static double Tanh(double x)
            {
                ulong u = Interop.FloatAsInt(x);
                bool sign = (u >> 63) != 0;
                u &= 0x7fffffffffffffffUL;
                x = Interop.IntAsFloat(u);
                uint w = (uint)(u >> 32);
                double t;
                if (w > 0x3fe193eau)
                {
                    // |x| > log(3) / 2 ~= 0.5493, or NaN
                    if (double.IsNaN(x))
                        return sign ? -x : x;
                    if (w > 0x40340000u)
                    {
                        t = 1.0;                               // |x| > 20
                    }
                    else
                    {
                        t = Expm1(2.0 * x);
                        t = 1.0 - 2.0 / (t + 2.0);
                    }
                }
                else if (w > 0x3fd058aeu)
                {
                    // |x| > log(5/3) / 2 ~= 0.2554
                    t = Expm1(2.0 * x);
                    t = t / (t + 2.0);
                }
                else if (w >= 0x00100000u)
                {
                    // |x| >= 2^-1022
                    t = Expm1(-2.0 * x);
                    t = -t / (t + 2.0);
                }
                else
                {
                    t = x;                                     // |x| is subnormal
                }
                return sign ? -t : t;
            }

            #endregion

            #region Inverse trigonometry

            private const float AtanAT0 = 0.333333283662796f;      // 0x3eaaaaa9
            private const float AtanAT1 = -0.19999158382415771f;   // 0xbe4cca98
            private const float AtanAT2 = 0.14253635704517365f;    // 0x3e11f50d
            private const float AtanAT3 = -0.106480173766613f;     // 0xbdda1247
            private const float AtanAT4 = 0.06168760731816292f;    // 0x3d7cac25
            private const float AsinPS0 = 0.16666586697101593f;    // 0x3e2aaa75
            private const float AsinPS1 = -0.04274342209100723f;   // 0xbd2f13ba
            private const float AsinPS2 = -0.008656363002955914f;  // 0xbc0dd36b
            private const float AsinQS1 = -0.7066296339035034f;    // 0xbf34e5ae
            private const float PiOver2Hi = 1.570796251296997f;    // 0x3fc90fda
            private const float PiOver2Lo = 7.549789415861596e-08f; // 0x33a22168
            private const float PiOver4Hi = 0.7853981852531433f;   // 0x3f490fdb
            private const float PiF = 3.1415927410125732f;         // 0x40490fdb
            private const float PiLoF = -8.742277657347586e-08f;   // 0xb3bbbd2e

            /// <summary>atan of the four breakpoints 0.5, 1, 1.5 and inf: high part.</summary>
            private static float AtanHi(int id) => id switch
            {
                0 => 0.46364760398864746f,                     // 0x3eed6338
                1 => 0.7853981256484985f,                      // 0x3f490fda
                2 => 0.9827936887741089f,                      // 0x3f7b985e
                _ => 1.570796251296997f,                       // 0x3fc90fda
            };

            /// <summary>atan of the four breakpoints: low part.</summary>
            private static float AtanLo(int id) => id switch
            {
                0 => 5.01215824399992e-09f,                    // 0x31ac3769
                1 => 3.774894707930798e-08f,                   // 0x33222168
                2 => 3.447321716976148e-08f,                   // 0x33140fb4
                _ => 7.549789415861596e-08f,                   // 0x33a22168
            };

            /// <summary>The arc tangent of <paramref name="x"/> (musl atanf).</summary>
            public static float Atan(float x)
            {
                uint ix = Interop.FloatAsInt(x);
                bool sign = (ix >> 31) != 0;
                ix &= 0x7fffffffu;
                if (ix >= 0x4c800000u)
                {
                    // |x| >= 2^26
                    if (ix > 0x7f800000u)
                        return x;                              // NaN
                    return sign ? -AtanHi(3) : AtanHi(3);
                }
                int id;
                if (ix < 0x3ee00000u)
                {
                    // |x| < 0.4375
                    if (ix < 0x39800000u)
                        return x;                              // |x| < 2^-12
                    id = -1;
                }
                else
                {
                    x = Math.Abs(x);
                    if (ix < 0x3f980000u)
                    {
                        // |x| < 1.1875
                        if (ix < 0x3f300000u)
                        {
                            id = 0;                            // 7/16 <= |x| < 11/16
                            x = (2.0f * x - 1.0f) / (2.0f + x);
                        }
                        else
                        {
                            id = 1;                            // 11/16 <= |x| < 19/16
                            x = (x - 1.0f) / (x + 1.0f);
                        }
                    }
                    else if (ix < 0x401c0000u)
                    {
                        id = 2;                                // |x| < 2.4375
                        x = (x - 1.5f) / (1.0f + 1.5f * x);
                    }
                    else
                    {
                        id = 3;                                // 2.4375 <= |x| < 2^26
                        x = -1.0f / x;
                    }
                }
                float z = x * x;
                float w = z * z;
                float s1 = z * (AtanAT0 + w * (AtanAT2 + w * AtanAT4));
                float s2 = w * (AtanAT1 + w * AtanAT3);
                if (id < 0)
                    return x - x * (s1 + s2);
                float r = AtanHi(id) - ((x * (s1 + s2) - AtanLo(id)) - x);
                return sign ? -r : r;
            }

            /// <summary>
            /// The angle of the point (<paramref name="x"/>, <paramref name="y"/>) (musl
            /// atan2f), with the IEEE results for zeros and infinities.
            /// </summary>
            public static float Atan2(float y, float x)
            {
                if (float.IsNaN(x) || float.IsNaN(y))
                    return x + y;
                uint ix = Interop.FloatAsInt(x);
                uint iy = Interop.FloatAsInt(y);
                if (ix == 0x3f800000u)
                    return Atan(y);                            // x = 1
                uint m = ((iy >> 31) & 1u) | ((ix >> 30) & 2u);  // 2 sign(x) + sign(y)
                ix &= 0x7fffffffu;
                iy &= 0x7fffffffu;
                if (iy == 0)
                {
                    return m switch
                    {
                        0 or 1 => y,                           // atan(+-0, +anything) = +-0
                        2 => PiF,                              // atan(+0, -anything) = pi
                        _ => -PiF,                             // atan(-0, -anything) = -pi
                    };
                }
                if (ix == 0)
                    return (m & 1u) != 0 ? -PiOver2Hi - PiOver2Lo : PiOver2Hi + PiOver2Lo;
                if (ix == 0x7f800000u)
                {
                    if (iy == 0x7f800000u)
                    {
                        return m switch
                        {
                            0 => PiOver4Hi,
                            1 => -PiOver4Hi,
                            2 => 3.0f * PiOver4Hi,
                            _ => -3.0f * PiOver4Hi,
                        };
                    }
                    return m switch
                    {
                        0 => 0.0f,
                        1 => -0.0f,
                        2 => PiF,
                        _ => -PiF,
                    };
                }
                // |y / x| > 2^26
                if (ix + (26u << 23) < iy || iy == 0x7f800000u)
                    return (m & 1u) != 0 ? -PiOver2Hi - PiOver2Lo : PiOver2Hi + PiOver2Lo;
                float z;
                if ((m & 2u) != 0 && iy + (26u << 23) < ix)
                    z = 0.0f;                                  // |y / x| < 2^-26, x < 0
                else
                    z = Atan(Math.Abs(y / x));
                return m switch
                {
                    0 => z,
                    1 => -z,
                    2 => PiF - (z - PiLoF),
                    _ => (z - PiLoF) - PiF,
                };
            }

            /// <summary>The rational approximation shared by asin and acos.</summary>
            private static float AsinR(float z)
            {
                float p = z * (AsinPS0 + z * (AsinPS1 + z * AsinPS2));
                float q = 1.0f + z * AsinQS1;
                return p / q;
            }

            /// <summary>The arc sine of <paramref name="x"/> (fdlibm asinf, all in float).</summary>
            public static float Asin(float x)
            {
                uint hx = Interop.FloatAsInt(x);
                uint ix = hx & 0x7fffffffu;
                if (ix >= 0x3f800000u)
                {
                    // |x| >= 1
                    if (ix == 0x3f800000u)
                        return (hx >> 31) != 0 ? -(PiOver2Hi + PiOver2Lo) : PiOver2Hi + PiOver2Lo;
                    return float.NaN;                          // |x| > 1 or NaN
                }
                if (ix < 0x3f000000u)
                {
                    // |x| < 0.5
                    if (ix < 0x39800000u)
                        return x;                              // |x| < 2^-12
                    return x + x * AsinR(x * x);
                }
                float t = (1.0f - Math.Abs(x)) * 0.5f;
                float s = MathF.Sqrt(t);
                float r;
                if (ix >= 0x3f79999au)
                {
                    // |x| > 0.975
                    r = PiOver2Hi - (2.0f * (s + s * AsinR(t)) - PiOver2Lo);
                }
                else
                {
                    float w = Interop.IntAsFloat(Interop.FloatAsInt(s) & 0xfffff000u);
                    float c = (t - w * w) / (s + w);
                    float p = 2.0f * s * AsinR(t) - (PiOver2Lo - 2.0f * c);
                    float q = PiOver4Hi - 2.0f * w;
                    r = PiOver4Hi - (p - q);
                }
                return (hx >> 31) != 0 ? -r : r;
            }

            /// <summary>The arc cosine of <paramref name="x"/> (musl acosf).</summary>
            public static float Acos(float x)
            {
                uint hx = Interop.FloatAsInt(x);
                uint ix = hx & 0x7fffffffu;
                if (ix >= 0x3f800000u)
                {
                    // |x| >= 1
                    if (ix == 0x3f800000u)
                        return (hx >> 31) != 0 ? 2.0f * PiOver2Hi + 1.7484555e-07f : 0.0f;
                    return float.NaN;                          // |x| > 1 or NaN
                }
                if (ix < 0x3f000000u)
                {
                    // |x| < 0.5
                    if (ix <= 0x32800000u)
                        return PiOver2Hi + PiOver2Lo;          // |x| < 2^-26
                    return PiOver2Hi - (x - (PiOver2Lo - x * AsinR(x * x)));
                }
                if ((hx >> 31) != 0)
                {
                    // x < -0.5
                    float z = (1.0f + x) * 0.5f;
                    float s = MathF.Sqrt(z);
                    float w = AsinR(z) * s - PiOver2Lo;
                    return 2.0f * (PiOver2Hi - (s + w));
                }
                {
                    // x > 0.5
                    float z = (1.0f - x) * 0.5f;
                    float s = MathF.Sqrt(z);
                    float df = Interop.IntAsFloat(Interop.FloatAsInt(s) & 0xfffff000u);
                    float c = (z - df * df) / (s + df);
                    float w = AsinR(z) * s + c;
                    return 2.0f * (df + w);
                }
            }

            private const double PiD = 3.1415926535897931160e+00;
            private const double PiLoD = 1.2246467991473531772e-16;
            private const double PiOver2HiD = 1.57079632679489655800e+00;
            private const double PiOver2LoD = 6.12323399573676603587e-17;

            /// <summary>atan of the four breakpoints 0.5, 1, 1.5 and inf: high part (double).</summary>
            private static double AtanHiD(int id) => id switch
            {
                0 => 4.63647609000806093515e-01,
                1 => 7.85398163397448278999e-01,
                2 => 9.82793723247329054082e-01,
                _ => 1.57079632679489655800e+00,
            };

            /// <summary>atan of the four breakpoints: low part (double).</summary>
            private static double AtanLoD(int id) => id switch
            {
                0 => 2.26987774529616870924e-17,
                1 => 3.06161699786838301793e-17,
                2 => 1.39033110312309984516e-17,
                _ => 6.12323399573676603587e-17,
            };

            /// <summary>The arc tangent of <paramref name="x"/> (musl atan).</summary>
            public static double Atan(double x)
            {
                uint hx = (uint)(Interop.FloatAsInt(x) >> 32);
                bool sign = (hx >> 31) != 0;
                uint ix = hx & 0x7fffffffu;
                if (ix >= 0x44100000u)
                {
                    // |x| >= 2^66
                    if (double.IsNaN(x))
                        return x;
                    return sign ? -AtanHiD(3) : AtanHiD(3);
                }
                int id;
                if (ix < 0x3fdc0000u)
                {
                    // |x| < 0.4375
                    if (ix < 0x3e400000u)
                        return x;                              // |x| < 2^-27
                    id = -1;
                }
                else
                {
                    x = Math.Abs(x);
                    if (ix < 0x3ff30000u)
                    {
                        // |x| < 1.1875
                        if (ix < 0x3fe60000u)
                        {
                            id = 0;                            // 7/16 <= |x| < 11/16
                            x = (2.0 * x - 1.0) / (2.0 + x);
                        }
                        else
                        {
                            id = 1;                            // 11/16 <= |x| < 19/16
                            x = (x - 1.0) / (x + 1.0);
                        }
                    }
                    else if (ix < 0x40038000u)
                    {
                        id = 2;                                // |x| < 2.4375
                        x = (x - 1.5) / (1.0 + 1.5 * x);
                    }
                    else
                    {
                        id = 3;                                // 2.4375 <= |x| < 2^66
                        x = -1.0 / x;
                    }
                }
                double z = x * x;
                double w = z * z;
                double s1 = z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02
                    + w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02)))));
                double s2 = w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02
                    + w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))));
                if (id < 0)
                    return x - x * (s1 + s2);
                double r = AtanHiD(id) - (x * (s1 + s2) - AtanLoD(id) - x);
                return sign ? -r : r;
            }

            /// <summary>
            /// The angle of the point (<paramref name="x"/>, <paramref name="y"/>) (musl atan2).
            /// </summary>
            public static double Atan2(double y, double x)
            {
                if (double.IsNaN(x) || double.IsNaN(y))
                    return x + y;
                ulong ux = Interop.FloatAsInt(x);
                ulong uy = Interop.FloatAsInt(y);
                if (ux == 0x3ff0000000000000UL)
                    return Atan(y);                            // x = 1
                uint ix = (uint)(ux >> 32), iy = (uint)(uy >> 32);
                uint lx = (uint)ux, ly = (uint)uy;
                uint m = ((iy >> 31) & 1u) | ((ix >> 30) & 2u);
                ix &= 0x7fffffffu;
                iy &= 0x7fffffffu;
                if ((iy | ly) == 0)
                {
                    return m switch
                    {
                        0 or 1 => y,
                        2 => PiD,
                        _ => -PiD,
                    };
                }
                if ((ix | lx) == 0)
                    return (m & 1u) != 0 ? -PiOver2HiD : PiOver2HiD;
                if (ix == 0x7ff00000u)
                {
                    if (iy == 0x7ff00000u)
                    {
                        return m switch
                        {
                            0 => PiD / 4,
                            1 => -PiD / 4,
                            2 => 3 * PiD / 4,
                            _ => -3 * PiD / 4,
                        };
                    }
                    return m switch
                    {
                        0 => 0.0,
                        1 => -0.0,
                        2 => PiD,
                        _ => -PiD,
                    };
                }
                if (ix + (64u << 20) < iy || iy == 0x7ff00000u)
                    return (m & 1u) != 0 ? -PiOver2HiD : PiOver2HiD;
                double z;
                if ((m & 2u) != 0 && iy + (64u << 20) < ix)
                    z = 0.0;
                else
                    z = Atan(Math.Abs(y / x));
                return m switch
                {
                    0 => z,
                    1 => -z,
                    2 => PiD - (z - PiLoD),
                    _ => (z - PiLoD) - PiD,
                };
            }

            /// <summary>The rational approximation shared by asin and acos (double).</summary>
            private static double AsinR(double z)
            {
                double p = z * (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01
                    + z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))));
                double q = 1.0 + z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00
                    + z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)));
                return p / q;
            }

            /// <summary>The arc sine of <paramref name="x"/> (musl asin).</summary>
            public static double Asin(double x)
            {
                ulong u = Interop.FloatAsInt(x);
                uint hx = (uint)(u >> 32);
                uint ix = hx & 0x7fffffffu;
                if (ix >= 0x3ff00000u)
                {
                    // |x| >= 1 or NaN
                    if (ix == 0x3ff00000u && (uint)u == 0)
                        return (hx >> 31) != 0 ? -PiOver2HiD : PiOver2HiD;
                    return double.NaN;
                }
                if (ix < 0x3fe00000u)
                {
                    // |x| < 0.5
                    if (ix < 0x3e500000u)
                        return x;                              // |x| < 2^-26
                    return x + x * AsinR(x * x);
                }
                double z = (1.0 - Math.Abs(x)) * 0.5;
                double s = Math.Sqrt(z);
                double r = AsinR(z);
                double v;
                if (ix >= 0x3fef3333u)
                {
                    // |x| > 0.975
                    v = PiOver2HiD - (2.0 * (s + s * r) - PiOver2LoD);
                }
                else
                {
                    double f = Interop.IntAsFloat(Interop.FloatAsInt(s) & 0xffffffff00000000UL);
                    double c = (z - f * f) / (s + f);
                    v = 0.5 * PiOver2HiD - (2.0 * s * r - (PiOver2LoD - 2.0 * c) - (0.5 * PiOver2HiD - 2.0 * f));
                }
                return (hx >> 31) != 0 ? -v : v;
            }

            /// <summary>The arc cosine of <paramref name="x"/> (musl acos).</summary>
            public static double Acos(double x)
            {
                ulong u = Interop.FloatAsInt(x);
                uint hx = (uint)(u >> 32);
                uint ix = hx & 0x7fffffffu;
                if (ix >= 0x3ff00000u)
                {
                    // |x| >= 1 or NaN
                    if (ix == 0x3ff00000u && (uint)u == 0)
                        return (hx >> 31) != 0 ? 2.0 * PiOver2HiD : 0.0;
                    return double.NaN;
                }
                if (ix < 0x3fe00000u)
                {
                    // |x| < 0.5
                    if (ix <= 0x3c600000u)
                        return PiOver2HiD;                     // |x| < 2^-57
                    return PiOver2HiD - (x - (PiOver2LoD - x * AsinR(x * x)));
                }
                if ((hx >> 31) != 0)
                {
                    // x < -0.5
                    double z = (1.0 + x) * 0.5;
                    double s = Math.Sqrt(z);
                    double w = AsinR(z) * s - PiOver2LoD;
                    return 2.0 * (PiOver2HiD - (s + w));
                }
                {
                    // x > 0.5
                    double z = (1.0 - x) * 0.5;
                    double s = Math.Sqrt(z);
                    double df = Interop.IntAsFloat(Interop.FloatAsInt(s) & 0xffffffff00000000UL);
                    double c = (z - df * df) / (s + df);
                    double w = AsinR(z) * s + c;
                    return 2.0 * (df + w);
                }
            }

            #endregion

            #region Trigonometry

            // pi/2 in three parts for the FMA Cody-Waite reduction (the CUDA threshold below);
            // each part is the float nearest to what the parts before it leave of pi/2
            private const float PiOver2Part1 = 1.5707963705062866f;      // 0x3fc90fdb
            private const float PiOver2Part2 = -4.371138828673793e-08f;  // 0xb33bbd2e
            private const float PiOver2Part3 = -1.7151245100058819e-15f; // 0xa6f72ced
            private const float TwoOverPi = 0.6366197466850281f;         // 0x3f22f983

            /// <summary>
            /// Arguments below this reduce with three FMAs to within 1 ulp; larger ones take
            /// the Payne-Hanek path.
            /// </summary>
            private const float CodyWaiteLimit = 105615.0f;

            /// <summary>
            /// The bits of 2/pi after the binary point, 32 at a time (word 0 holds bits 1 to
            /// 32; 40 words cover a double's whole exponent range). Computed from Machin's
            /// formula with exact integers; a switch instead of an array, since kernels do not
            /// load from static arrays by default.
            /// </summary>
            private static uint TwoOverPiWord(int index) => index switch
            {
                0 => 0xA2F9836Eu,
                1 => 0x4E441529u,
                2 => 0xFC2757D1u,
                3 => 0xF534DDC0u,
                4 => 0xDB629599u,
                5 => 0x3C439041u,
                6 => 0xFE5163ABu,
                7 => 0xDEBBC561u,
                8 => 0xB7246E3Au,
                9 => 0x424DD2E0u,
                10 => 0x06492EEAu,
                11 => 0x09D1921Cu,
                12 => 0xFE1DEB1Cu,
                13 => 0xB129A73Eu,
                14 => 0xE88235F5u,
                15 => 0x2EBB4484u,
                16 => 0xE99C7026u,
                17 => 0xB45F7E41u,
                18 => 0x3991D639u,
                19 => 0x835339F4u,
                20 => 0x9C845F8Bu,
                21 => 0xBDF9283Bu,
                22 => 0x1FF897FFu,
                23 => 0xDE05980Fu,
                24 => 0xEF2F118Bu,
                25 => 0x5A0A6D1Fu,
                26 => 0x6D367ECFu,
                27 => 0x27CB09B7u,
                28 => 0x4F463F66u,
                29 => 0x9E5FEA2Du,
                30 => 0x7527BAC7u,
                31 => 0xEBE5F17Bu,
                32 => 0x3D0739F7u,
                33 => 0x8A5292EAu,
                34 => 0x6BFB5FB1u,
                35 => 0x1F8D5D08u,
                36 => 0x56033046u,
                37 => 0xFC7B6BABu,
                38 => 0xF0CFBC20u,
                39 => 0x9AF4361Du,
                _ => 0u,
            };

            /// <summary>
            /// The 32 bits of 2/pi that start at bit <paramref name="position"/> (bit 1 is
            /// the first one after the binary point; positions below 1 read zeros, since
            /// 2/pi &lt; 1).
            /// </summary>
            private static uint TwoOverPiBits(int position)
            {
                // bits position .. position + 31 straddle two words
                int p = position - 1;              // 0-based bit index of the first bit wanted
                int word = p >= 0 ? p >> 5 : -((-p + 31) >> 5);
                int shift = p - (word << 5);       // 0 .. 31
                uint a = word >= 0 ? TwoOverPiWord(word) : 0u;
                uint b = word + 1 >= 0 ? TwoOverPiWord(word + 1) : 0u;
                return shift == 0 ? a : (a << shift) | (b >> (32 - shift));
            }

            /// <summary>
            /// Reduces <paramref name="x"/> to r in [-pi/4, pi/4] with x = r + q pi/2 (the
            /// returned quadrant is q mod 4). NaN and infinity reduce to NaN.
            /// </summary>
            private static float ReducePiOver2(float x, out int quadrant)
            {
                float ax = Math.Abs(x);
                if (ax < CodyWaiteLimit)
                {
                    float q = MathF.Round(x * TwoOverPi);
                    float r = MathF.FusedMultiplyAdd(-q, PiOver2Part1, x);
                    r = MathF.FusedMultiplyAdd(-q, PiOver2Part2, r);
                    r = MathF.FusedMultiplyAdd(-q, PiOver2Part3, r);
                    quadrant = (int)q;
                    return r;
                }
                if (float.IsNaN(x) || float.IsInfinity(x))
                {
                    quadrant = 0;
                    return float.NaN;
                }
                return ReducePiOver2Large(x, out quadrant);
            }

            /// <summary>
            /// Payne-Hanek reduction for |x| &gt;= <see cref="CodyWaiteLimit"/>: x = m 2^e with
            /// a 24-bit integer m, multiplied by the 96 bits of 2/pi that decide x 2/pi mod 4
            /// to 2^-94 (bits of higher weight only add multiples of 4).
            /// </summary>
            private static float ReducePiOver2Large(float x, out int quadrant)
            {
                uint bits = Interop.FloatAsInt(x);
                int e = (int)((bits >> 23) & 0xffu) - 150;        // x = m 2^e
                ulong m = (bits & 0x007fffffu) | 0x00800000u;

                // the window starts at bit e - 1 of 2/pi: m 2^e times bit i weighs m 2^(e - i),
                // so bits before e - 1 only contribute multiples of 4; the product's binary
                // point is then always 94 bits up
                int start = e - 1;
                ulong w0 = TwoOverPiBits(start);
                ulong w1 = TwoOverPiBits(start + 32);
                ulong w2 = TwoOverPiBits(start + 64);

                // m (24 bits) times w0:w1:w2 (96 bits) as a 128-bit hi:lo
                ulong p2 = m * w2;                                 // weight 2^0
                ulong p1 = m * w1;                                 // weight 2^32
                ulong p0 = m * w0;                                 // weight 2^64
                ulong lo = p2 + (p1 << 32);
                ulong carry = lo < p2 ? 1ul : 0ul;
                ulong hi = p0 + (p1 >> 32) + carry;

                // quadrant: bits 94 and 95 (hi bits 30, 31); fraction: the 64 bits below them
                int q = (int)((hi >> 30) & 3ul);
                long frac = (long)((hi << 34) | (lo >> 30));
                if (frac < 0)
                {
                    // fraction >= 1/2: take the next quadrant and a negative remainder (the
                    // two's complement value of frac is fraction - 1 in units of 2^-64)
                    q = (q + 1) & 3;
                }

                // r = frac 2^-64 pi/2, with frac split into two floats so nothing of its
                // bits that matters is lost; halved first, since a float of a value near
                // 2^63 can round to 2^63, which does not convert back to a long
                long half = frac >> 1;
                float fHi = half;
                float fLo = half - (long)fHi;
                const float scale = 1.0842021724855044e-19f;       // 2^-63
                float r = MathF.FusedMultiplyAdd(fHi, PiOver2Part1, MathF.FusedMultiplyAdd(fHi, PiOver2Part2, fLo * PiOver2Part1)) * scale;
                if ((bits >> 31) != 0)
                {
                    r = -r;
                    q = -q & 3;
                }
                quadrant = q;
                return r;
            }

            /// <summary>sin on [-pi/4, pi/4].</summary>
            private static float SinKernel(float r)
            {
                float z = r * r;
                return MathF.FusedMultiplyAdd(r * z, MathF.FusedMultiplyAdd(z, MathF.FusedMultiplyAdd(z, -1.9515295891e-4f, 8.3321608736e-3f), -1.6666654611e-1f), r);
            }

            /// <summary>cos on [-pi/4, pi/4].</summary>
            private static float CosKernel(float r)
            {
                float z = r * r;
                float p = MathF.FusedMultiplyAdd(z, MathF.FusedMultiplyAdd(z, 2.443315711809948e-5f, -1.388731625493765e-3f), 4.166664568298827e-2f);
                return MathF.FusedMultiplyAdd(z * z, p, MathF.FusedMultiplyAdd(-0.5f, z, 1.0f));
            }

            /// <summary>The sine of <paramref name="x"/> (radians), for every float argument.</summary>
            public static float Sin(float x)
            {
                float r = ReducePiOver2(x, out int q);
                float v = (q & 1) == 0 ? SinKernel(r) : CosKernel(r);
                return (q & 2) == 0 ? v : -v;
            }

            /// <summary>The cosine of <paramref name="x"/> (radians), for every float argument.</summary>
            public static float Cos(float x)
            {
                float r = ReducePiOver2(x, out int q);
                float v = (q & 1) == 0 ? CosKernel(r) : SinKernel(r);
                return ((q + 1) & 2) == 0 ? v : -v;
            }

            /// <summary>The tangent of <paramref name="x"/> (radians), for every float argument.</summary>
            public static float Tan(float x)
            {
                float r = ReducePiOver2(x, out int q);
                float s = SinKernel(r), c = CosKernel(r);
                return (q & 1) == 0 ? s / c : -c / s;
            }

            #endregion

            #region Trigonometry (double)

            private const double InvPiOver2D = 6.36619772367581382433e-01;
            private const double PiOver2Part1D = 1.57079632673412561417e+00;  // the first 33 bits of pi/2
            private const double PiOver2Part1TD = 6.07710050650619224932e-11; // pi/2 - part 1
            private const double PiOver2Part2D = 6.07710050630396597660e-11;  // the next 33 bits
            private const double PiOver2Part2TD = 2.02226624879595063154e-21; // pi/2 - parts 1 and 2
            private const double PiOver2Part3D = 2.02226624871116645580e-21;  // the next 33 bits
            private const double PiOver2Part3TD = 8.47842766036889956997e-32; // pi/2 - parts 1 to 3

            /// <summary>
            /// Reduces <paramref name="x"/> to y0 + y1 in [-pi/4, pi/4] with x = y0 + y1 + q pi/2
            /// (the returned quadrant is q mod 4; musl __rem_pio2 for |x| &lt; 2^20 pi/2, Payne-Hanek
            /// above). NaN and infinity reduce to NaN.
            /// </summary>
            private static int ReducePiOver2(double x, out double y1, out double y0)
            {
                ulong u = Interop.FloatAsInt(x);
                uint ix = (uint)(u >> 32) & 0x7fffffffu;
                if (ix < 0x413921fbu)
                {
                    // |x| < 2^20 pi/2: Cody-Waite in up to three rounds of 33 bits of pi/2
                    double fn = Math.Round(x * InvPiOver2D);
                    int n = (int)fn;
                    double r = x - fn * PiOver2Part1D;
                    double w = fn * PiOver2Part1TD;          // first round: good to 85 bits
                    y0 = r - w;
                    int ex = (int)(ix >> 20);
                    int ey = (int)((Interop.FloatAsInt(y0) >> 52) & 0x7ff);
                    if (ex - ey > 16)
                    {
                        // second round: good to 118 bits
                        double t = r;
                        w = fn * PiOver2Part2D;
                        r = t - w;
                        w = fn * PiOver2Part2TD - ((t - r) - w);
                        y0 = r - w;
                        ey = (int)((Interop.FloatAsInt(y0) >> 52) & 0x7ff);
                        if (ex - ey > 49)
                        {
                            // third round: good to 151 bits
                            t = r;
                            w = fn * PiOver2Part3D;
                            r = t - w;
                            w = fn * PiOver2Part3TD - ((t - r) - w);
                            y0 = r - w;
                        }
                    }
                    y1 = (r - y0) - w;
                    return n & 3;
                }
                if (ix >= 0x7ff00000u)
                {
                    y0 = y1 = double.NaN;
                    return 0;
                }
                return ReducePiOver2Large(u, out y1, out y0);
            }

            /// <summary>
            /// Payne-Hanek for |x| &gt;= 2^20 pi/2: x = m 2^e with a 53-bit integer m, multiplied
            /// by the 192 bits of 2/pi from bit e - 1 on (earlier bits add multiples of 4), so the
            /// product's binary point is always 190 bits up; 128 bits of its fraction make y0 + y1.
            /// </summary>
            private static int ReducePiOver2Large(ulong u, out double y1, out double y0)
            {
                int e = (int)((u >> 52) & 0x7ff) - 1075;
                ulong m = (u & 0x000fffffffffffffUL) | 0x0010000000000000UL;
                ulong ml = m & 0xffffffffUL, mh = m >> 32;
                int start = e - 1;
                // the window, least significant word first: b0 = bits start+160..start+191
                ulong b5 = TwoOverPiBits(start), b4 = TwoOverPiBits(start + 32), b3 = TwoOverPiBits(start + 64);
                ulong b2 = TwoOverPiBits(start + 96), b1 = TwoOverPiBits(start + 128), b0 = TwoOverPiBits(start + 160);

                // m (two 32-bit limbs) times b5:b4:b3:b2:b1:b0 into limbs r0 (least) .. r7
                ulong c, t;
                t = ml * b0; ulong r0 = t & 0xffffffffUL; c = t >> 32;
                t = ml * b1 + c; ulong r1 = t & 0xffffffffUL; c = t >> 32;
                t = ml * b2 + c; ulong r2 = t & 0xffffffffUL; c = t >> 32;
                t = ml * b3 + c; ulong r3 = t & 0xffffffffUL; c = t >> 32;
                t = ml * b4 + c; ulong r4 = t & 0xffffffffUL; c = t >> 32;
                t = ml * b5 + c; ulong r5 = t & 0xffffffffUL; ulong r6 = t >> 32;
                t = mh * b0 + r1; r1 = t & 0xffffffffUL; c = t >> 32;
                t = mh * b1 + r2 + c; r2 = t & 0xffffffffUL; c = t >> 32;
                t = mh * b2 + r3 + c; r3 = t & 0xffffffffUL; c = t >> 32;
                t = mh * b3 + r4 + c; r4 = t & 0xffffffffUL; c = t >> 32;
                t = mh * b4 + r5 + c; r5 = t & 0xffffffffUL; c = t >> 32;
                t = mh * b5 + r6 + c; r6 = t & 0xffffffffUL;
                _ = r0;

                // quadrant: bits 190 and 191 (r5 bits 30 and 31); fraction: bits 189 down to 62
                int q = (int)((r5 >> 30) & 3UL);
                ulong fHi = ((r5 & 0x3fffffffUL) << 34) | (r4 << 2) | (r3 >> 30);
                ulong fLo = ((r3 & 0x3fffffffUL) << 34) | (r2 << 2) | (r1 >> 30);
                bool negative = (fHi >> 63) != 0;
                if (negative)
                {
                    // fraction >= 1/2: the next quadrant, remainder fraction - 1 (negate the 128 bits)
                    q = (q + 1) & 3;
                    fLo = ~fLo + 1;
                    fHi = ~fHi + (fLo == 0 ? 1UL : 0UL);
                }
                _ = r6;

                // the 128-bit magnitude as hi + lo doubles (units of 2^-128), times pi/2
                double dHi = fHi;
                long rem = (long)(fHi - (ulong)dHi);
                double dLo = rem * 18446744073709551616.0 + (double)fLo;
                double vHi = dHi * 18446744073709551616.0;     // 2^64
                double v = vHi + dLo;
                double vLo = dLo - (v - vHi);
                const double scale = 2.9387358770557188e-39;   // 2^-128
                v *= scale;
                vLo *= scale;
                double pHi = v * PiOver2HiD;
                double pLo = Math.FusedMultiplyAdd(v, PiOver2HiD, -pHi) + (v * PiOver2LoD + vLo * PiOver2HiD);
                y0 = pHi + pLo;
                y1 = pLo - (y0 - pHi);
                if (negative)
                {
                    y0 = -y0;
                    y1 = -y1;
                }
                if ((u >> 63) != 0)
                {
                    y0 = -y0;
                    y1 = -y1;
                    q = -q & 3;
                }
                return q;
            }

            /// <summary>sin(x + y) on [-pi/4, pi/4], y the tail of x (fdlibm __sin).</summary>
            private static double SinKernel(double x, double y, bool hasTail)
            {
                const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04;
                const double S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
                double z = x * x;
                double w = z * z;
                double r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
                double v = z * x;
                if (!hasTail)
                    return x + v * (S1 + z * r);
                return x - ((z * (0.5 * y - v * r) - y) - v * S1);
            }

            /// <summary>cos(x + y) on [-pi/4, pi/4] (fdlibm __cos).</summary>
            private static double CosKernel(double x, double y)
            {
                const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05;
                const double C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
                double z = x * x;
                double w = z * z;
                double r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
                double hz = 0.5 * z;
                w = 1.0 - hz;
                return w + (((1.0 - w) - hz) + (z * r - x * y));
            }

            /// <summary>tan(x + y) (odd: -1 / tan) on [-pi/4, pi/4] (fdlibm __tan).</summary>
            private static double TanKernel(double x, double y, bool odd)
            {
                const double Pio4 = 7.85398163397448278999e-01, Pio4Lo = 3.06161699786838301793e-17;
                uint hx = (uint)(Interop.FloatAsInt(x) >> 32);
                bool big = (hx & 0x7fffffffu) >= 0x3fe59428u;  // |x| >= 0.6744
                bool sign = false;
                if (big)
                {
                    sign = (hx >> 31) != 0;
                    if (sign)
                    {
                        x = -x;
                        y = -y;
                    }
                    x = (Pio4 - x) + (Pio4Lo - y);
                    y = 0.0;
                }
                double z = x * x;
                double w = z * z;
                double r = 1.33333333333201242699e-01 + w * (2.18694882948595424599e-02 + w * (3.59207910759131235356e-03
                    + w * (5.88041240820264096874e-04 + w * (7.81794442939557092300e-05 + w * -1.85586374855275456654e-05))));
                double v = z * (5.39682539762260521377e-02 + w * (8.86323982359930005737e-03 + w * (1.45620945432529025516e-03
                    + w * (2.46463134818469906812e-04 + w * (7.14072491382608190305e-05 + w * 2.59073051863633712884e-05)))));
                double s = z * x;
                r = y + z * (s * (r + v) + y) + s * 3.33333333333334091986e-01;
                w = x + r;
                if (big)
                {
                    s = odd ? -1.0 : 1.0;
                    v = s - 2.0 * (x + (r - w * w / (w + s)));
                    return sign ? -v : v;
                }
                if (!odd)
                    return w;
                // -1 / (x + r) accurately: w0 + v = x + r with w0 the high 32 bits of w
                double w0 = Interop.IntAsFloat(Interop.FloatAsInt(w) & 0xffffffff00000000UL);
                v = r - (w0 - x);
                double a = -1.0 / w;
                double a0 = Interop.IntAsFloat(Interop.FloatAsInt(a) & 0xffffffff00000000UL);
                return a0 + a * (1.0 + a0 * w0 + a0 * v);
            }

            /// <summary>The sine of <paramref name="x"/> (radians), for every double argument.</summary>
            public static double Sin(double x)
            {
                uint ix = (uint)(Interop.FloatAsInt(x) >> 32) & 0x7fffffffu;
                if (ix <= 0x3fe921fbu)
                {
                    // |x| <= pi/4
                    if (ix < 0x3e500000u)
                        return x;                              // |x| < 2^-26
                    return SinKernel(x, 0.0, false);
                }
                int n = ReducePiOver2(x, out double y1, out double y0);
                return n switch
                {
                    0 => SinKernel(y0, y1, true),
                    1 => CosKernel(y0, y1),
                    2 => -SinKernel(y0, y1, true),
                    _ => -CosKernel(y0, y1),
                };
            }

            /// <summary>The cosine of <paramref name="x"/> (radians), for every double argument.</summary>
            public static double Cos(double x)
            {
                uint ix = (uint)(Interop.FloatAsInt(x) >> 32) & 0x7fffffffu;
                if (ix <= 0x3fe921fbu)
                {
                    if (ix < 0x3e46a09eu)
                        return 1.0;                            // |x| < 2^-27 sqrt(2)
                    return CosKernel(x, 0.0);
                }
                int n = ReducePiOver2(x, out double y1, out double y0);
                return n switch
                {
                    0 => CosKernel(y0, y1),
                    1 => -SinKernel(y0, y1, true),
                    2 => -CosKernel(y0, y1),
                    _ => SinKernel(y0, y1, true),
                };
            }

            /// <summary>The tangent of <paramref name="x"/> (radians), for every double argument.</summary>
            public static double Tan(double x)
            {
                uint ix = (uint)(Interop.FloatAsInt(x) >> 32) & 0x7fffffffu;
                if (ix <= 0x3fe921fbu)
                {
                    if (ix < 0x3e400000u)
                        return x;                              // |x| < 2^-27
                    return TanKernel(x, 0.0, false);
                }
                int n = ReducePiOver2(x, out double y1, out double y0);
                return TanKernel(y0, y1, (n & 1) != 0);
            }

            #endregion

            #region Pow

            // float-float / double-double helpers: a value is hi + lo with |lo| <= ulp(hi) / 2

            private static void TwoSum(float a, float b, out float s, out float e)
            {
                s = Keep(a + b);
                float bb = Keep(s - a);
                // every partial kept: Apple's Metal regrouped (a - x1) + x2 + t, the caller's next low part t, into
                // (a + t) - x1 + x2, where a + t rounds t away (pow 6 to 14 ulp on an Apple M6, 2026-12-15)
                e = Keep(Keep(a - Keep(s - bb)) + Keep(b - bb));
            }

            private static void TwoSum(double a, double b, out double s, out double e)
            {
                s = a + b;
                double bb = s - a;
                e = (a - (s - bb)) + (b - bb);
            }

            private static void Mul(float ah, float al, float bh, float bl, out float h, out float l)
            {
                float p = ah * bh;
                float e = MathF.FusedMultiplyAdd(ah, bh, -p) + (ah * bl + al * bh);
                h = p + e;
                l = e - (h - p);
            }

            private static void Mul(double ah, double al, double bh, double bl, out double h, out double l)
            {
                double p = ah * bh;
                double e = Math.FusedMultiplyAdd(ah, bh, -p) + (ah * bl + al * bh);
                h = p + e;
                l = e - (h - p);
            }

            private static void Add(float ah, float al, float bh, float bl, out float h, out float l)
            {
                TwoSum(ah, bh, out float s, out float e);
                e = Keep(e + (al + bl));                       // kept: Apple's Metal dropped the added low parts
                h = Keep(s + e);
                l = e - Keep(h - s);
            }

            private static void Add(double ah, double al, double bh, double bl, out double h, out double l)
            {
                TwoSum(ah, bh, out double s, out double e);
                e += al + bl;
                h = s + e;
                l = e - (h - s);
            }

            /// <summary>
            /// log2 of a positive finite <paramref name="x"/> as hi + lo, to about 2^-40
            /// relative: x = 2^k m with sqrt(2)/2 &lt;= m &lt; sqrt(2), and log2 m =
            /// (2 / ln 2) atanh(s) with s = (m - 1) / (m + 1), |s| &lt;= 0.1716.
            /// </summary>
            private static void Log2Extended(float x, out float hi, out float lo)
            {
                uint ix = Interop.FloatAsInt(x);
                int k = 0;
                if (ix < 0x00800000u)
                {
                    k = -25;                                   // subnormal: scale up
                    ix = Interop.FloatAsInt(x * 33554432.0f);
                }
                ix += 0x3f800000u - 0x3f3504f3u;
                k += (int)(ix >> 23) - 0x7f;
                ix = (ix & 0x007fffffu) + 0x3f3504f3u;
                float m = Interop.IntAsFloat(ix);

                float num = m - 1.0f;                          // exact
                TwoSum(m, 1.0f, out float dh, out float dl);
                float sh = num / dh;
                float sl = (MathF.FusedMultiplyAdd(-sh, dh, num) - sh * dl) / dh;

                // t = s^2; atanh(s) = s + s t (1/3 + t (1/5 + t (1/7 + ...)))
                float th = sh * sh;
                float tl = MathF.FusedMultiplyAdd(sh, sh, -th) + 2.0f * sh * sl;
                float q = th * (0.2f + th * (0.14285715f + th * (0.11111111f + th * (0.09090909f + th * (0.07692308f + th * 0.06666667f)))));
                Add(0.3333333432674408f, -9.934107758624577e-09f, q, 0.0f, out float ih, out float il);
                Mul(th, tl, ih, il, out float wh, out float wl);
                Mul(sh, sl, wh, wl, out float swh, out float swl);
                Add(sh, sl, swh, swl, out float ah, out float al);
                Mul(2.885390043258667f, 3.851926067000022e-08f, ah, al, out float lh, out float ll);
                Add(k, 0.0f, lh, ll, out hi, out lo);
            }

            /// <summary>The double-double version of <see cref="Log2Extended(float, out float, out float)"/>.</summary>
            private static void Log2Extended(double x, out double hi, out double lo)
            {
                ulong u = Interop.FloatAsInt(x);
                int k = 0;
                if (u < 0x0010000000000000UL)
                {
                    k = -54;                                   // subnormal: scale up
                    u = Interop.FloatAsInt(x * 18014398509481984.0);
                }
                uint hx = (uint)(u >> 32);
                hx += 0x3ff00000u - 0x3fe6a09eu;
                k += (int)(hx >> 20) - 0x3ff;
                hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
                double m = Interop.IntAsFloat(((ulong)hx << 32) | (u & 0xffffffffUL));

                double num = m - 1.0;
                TwoSum(m, 1.0, out double dh, out double dl);
                double sh = num / dh;
                double sl = (Math.FusedMultiplyAdd(-sh, dh, num) - sh * dl) / dh;

                double th = sh * sh;
                double tl = Math.FusedMultiplyAdd(sh, sh, -th) + 2.0 * sh * sl;
                double q = th * (1.0 / 5 + th * (1.0 / 7 + th * (1.0 / 9 + th * (1.0 / 11 + th * (1.0 / 13 + th * (1.0 / 15
                    + th * (1.0 / 17 + th * (1.0 / 19 + th * (1.0 / 21 + th * (1.0 / 23 + th * (1.0 / 25 + th * (1.0 / 27))))))))))));
                Add(0.3333333333333333, 1.850371707708594e-17, q, 0.0, out double ih, out double il);
                Mul(th, tl, ih, il, out double wh, out double wl);
                Mul(sh, sl, wh, wl, out double swh, out double swl);
                Add(sh, sl, swh, swl, out double ah, out double al);
                Mul(2.8853900817779268, 4.0710547481862066e-17, ah, al, out double lh, out double ll);
                Add(k, 0.0, lh, ll, out hi, out lo);
            }

            /// <summary>
            /// <paramref name="x"/> raised to <paramref name="y"/> with the .NET (C99) results
            /// for zeros, infinities, NaN and negative bases: exp2(y log2 |x|) with log2 and the
            /// product in float-float.
            /// </summary>
            public static float Pow(float x, float y)
            {
                if (y == 0.0f || x == 1.0f)
                    return 1.0f;
                if (float.IsNaN(x) || float.IsNaN(y))
                    return float.NaN;
                float ay = Math.Abs(y);
                // is y an integer, an odd one?
                bool yInt = ay >= 16777216.0f || MathF.Truncate(y) == y;
                bool yOdd = yInt && ay < 16777216.0f && ((int)y & 1) != 0;
                float ax = Math.Abs(x);
                if (float.IsInfinity(y))
                {
                    if (ax == 1.0f)
                        return 1.0f;                           // pow(-1, +-inf) = 1
                    return (ax < 1.0f) == (y < 0) ? float.PositiveInfinity : 0.0f;
                }
                bool negate = x < 0 && yOdd;
                if (x == 0.0f || float.IsInfinity(x))
                {
                    // pow(+-0, y) and pow(+-inf, y)
                    bool big = (x == 0.0f) == (y < 0);
                    float r = big ? float.PositiveInfinity : 0.0f;
                    return (float.IsNegative(x) && yOdd) ? -r : r;
                }
                if (x < 0 && !yInt)
                    return float.NaN;
                Log2Extended(ax, out float lh, out float ll);
                // y log2 |x| far outside the range: decide before the error term of the
                // product, which would turn an infinite product into NaN
                float p0 = lh * y;
                float ph, pl;
                if (Math.Abs(p0) > 1024.0f)
                {
                    ph = p0;
                    pl = 0.0f;
                }
                else
                {
                    Mul(lh, ll, y, 0.0f, out ph, out pl);
                }
                float result;
                if (ph > 128.0f)
                    result = float.PositiveInfinity;
                else if (ph < -151.0f)
                    result = 0.0f;
                else
                {
                    float n = MathF.Round(ph);
                    float f = (ph - n) + pl;                   // |f| <= 1/2 + tiny
                    Mul(f, 0.0f, 0.6931471824645996f, -1.9046542121259336e-09f, out float gh, out float gl);
                    float e = Exp(gh);
                    result = ScaleB(MathF.FusedMultiplyAdd(e, gl, e), (int)n);
                }
                return negate ? -result : result;
            }

            // FMA-free float-float, for targets whose fused multiply-add is emulated (WebGPU: WGSL fma() may round the
            // product, so MathF.FusedMultiplyAdd compiles to an integer routine on emulated 64-bit integers; Pow with it
            // cost ~0.3 ns a call, ~20x the other accurate functions, 2026-12-14). Products are exact by Dekker /
            // Veltkamp splitting instead, which needs the operations evaluated in order (WebGPU keeps it:
            // FloatConstantChains). The values split here stay far below the 4097 x overflow (see PowWithoutFma).

            /// <summary>
            /// <paramref name="x"/> unchanged, kept as computed: an error-free transform's rounded sum or product goes through
            /// it so a compiler allowed to reassociate (WGSL 15.7.5; Apple's Metal does) cannot cancel the error term it is
            /// part of (s = a + b; s - a folded to b). The identity on every backend but WebGPU, which emits an XOR with an
            /// opaque zero on a device its probe found reassociating (WebGPUBackend.GuardF64ErrorTerms). An intrinsic: a plain
            /// method was inlined before a backend could see it, so every other backend redirects it to
            /// <see cref="KeepIdentity(float)"/> (<see cref="RegisterKeepIdentity"/>).
            /// </summary>
            [global::ILGPU.IR.Intrinsics.IntrinsicImplementation]
            public static float Keep(float x) => x;

            /// <summary><see cref="Keep(float)"/> on a backend whose compiler does not reassociate: <paramref name="x"/>.</summary>
            [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
            public static float KeepIdentity(float x) => x;

            /// <summary>Registers the redirect of <see cref="Keep(float)"/> to <see cref="KeepIdentity(float)"/>.</summary>
            internal static void RegisterKeepIdentity(
                global::ILGPU.IR.Intrinsics.IntrinsicImplementationManager manager,
                System.Func<System.Reflection.MethodInfo, global::ILGPU.IR.Intrinsics.IntrinsicImplementation> createRedirect) =>
                manager.RegisterMethod(
                    typeof(Accurate).GetMethod(nameof(Keep))!,
                    createRedirect(typeof(Accurate).GetMethod(nameof(KeepIdentity))!));

            /// <summary>a = hi + lo with hi holding the top 12 significant bits (Veltkamp).</summary>
            private static void Split(float a, out float hi, out float lo)
            {
                float c = Keep(4097.0f * a);
                hi = Keep(c - Keep(c - a));                    // kept: a - (c - t) regrouped as (a - c) + t is not exact
                lo = a - hi;
            }

            /// <summary>a b = p + e exactly, without a fused multiply-add (Dekker).</summary>
            private static void TwoProdWithoutFma(float a, float b, out float p, out float e)
            {
                p = Keep(a * b);
                Split(a, out float ah, out float al);
                Split(b, out float bh, out float bl);
                e = Keep(Keep(Keep(Keep(ah * bh - p) + ah * bl) + al * bh) + al * bl);
            }

            private static void MulWithoutFma(float ah, float al, float bh, float bl, out float h, out float l)
            {
                TwoProdWithoutFma(ah, bh, out float p, out float e);
                e = Keep(e + (ah * bl + al * bh));             // kept, as in Add
                h = Keep(p + e);
                l = e - Keep(h - p);
            }

            /// <summary><see cref="Log2Extended(float, out float, out float)"/> without fused multiply-adds.</summary>
            private static void Log2ExtendedWithoutFma(float x, out float hi, out float lo)
            {
                uint ix = Interop.FloatAsInt(x);
                int k = 0;
                if (ix < 0x00800000u)
                {
                    k = -25;
                    ix = Interop.FloatAsInt(x * 33554432.0f);
                }
                ix += 0x3f800000u - 0x3f3504f3u;
                k += (int)(ix >> 23) - 0x7f;
                ix = (ix & 0x007fffffu) + 0x3f3504f3u;
                float m = Interop.IntAsFloat(ix);

                float num = m - 1.0f;
                TwoSum(m, 1.0f, out float dh, out float dl);
                float sh = num / dh;
                TwoProdWithoutFma(sh, dh, out float sp, out float se);
                float sl = ((Keep(num - sp) - se) - sh * dl) / dh;

                TwoProdWithoutFma(sh, sh, out float th, out float te);
                float tl = te + 2.0f * sh * sl;
                float q = th * (0.2f + th * (0.14285715f + th * (0.11111111f + th * (0.09090909f + th * (0.07692308f + th * 0.06666667f)))));
                Add(0.3333333432674408f, -9.934107758624577e-09f, q, 0.0f, out float ih, out float il);
                MulWithoutFma(th, tl, ih, il, out float wh, out float wl);
                MulWithoutFma(sh, sl, wh, wl, out float swh, out float swl);
                Add(sh, sl, swh, swl, out float ah, out float al);
                MulWithoutFma(2.885390043258667f, 3.851926067000022e-08f, ah, al, out float lh, out float ll);
                Add(k, 0.0f, lh, ll, out hi, out lo);
            }

            /// <summary>
            /// <see cref="Pow(float, float)"/> without fused multiply-adds (the same results within the same bound): for
            /// backends whose fma is emulated. The only large operand ever split is y, and only once |y log2 |x|| &lt;= 1024
            /// (else the result is decided before) and |x| != 1, which bounds |y| by 1024 / log2(1 + 2^-23) ~ 6e9, far
            /// below the 4097 y overflow.
            /// </summary>
            public static float PowWithoutFma(float x, float y)
            {
                if (y == 0.0f || x == 1.0f)
                    return 1.0f;
                if (float.IsNaN(x) || float.IsNaN(y))
                    return float.NaN;
                float ay = Math.Abs(y);
                bool yInt = ay >= 16777216.0f || MathF.Truncate(y) == y;
                bool yOdd = yInt && ay < 16777216.0f && ((int)y & 1) != 0;
                float ax = Math.Abs(x);
                if (float.IsInfinity(y))
                {
                    if (ax == 1.0f)
                        return 1.0f;
                    return (ax < 1.0f) == (y < 0) ? float.PositiveInfinity : 0.0f;
                }
                bool negate = x < 0 && yOdd;
                if (x == 0.0f || float.IsInfinity(x))
                {
                    bool big = (x == 0.0f) == (y < 0);
                    float r = big ? float.PositiveInfinity : 0.0f;
                    return (float.IsNegative(x) && yOdd) ? -r : r;
                }
                if (x < 0 && !yInt)
                    return float.NaN;
                if (ax == 1.0f)
                    return negate ? -1.0f : 1.0f;              // x = -1: log2 |x| = 0 would let a huge y reach the split
                Log2ExtendedWithoutFma(ax, out float lh, out float ll);
                float p0 = lh * y;
                float ph, pl;
                if (Math.Abs(p0) > 1024.0f)
                {
                    ph = p0;
                    pl = 0.0f;
                }
                else
                {
                    MulWithoutFma(lh, ll, y, 0.0f, out ph, out pl);
                }
                float result;
                if (ph > 128.0f)
                    result = float.PositiveInfinity;
                else if (ph < -151.0f)
                    result = 0.0f;
                else
                {
                    float n = MathF.Round(ph);
                    float f = Keep(ph - n) + pl;
                    MulWithoutFma(f, 0.0f, 0.6931471824645996f, -1.9046542121259336e-09f, out float gh, out float gl);
                    float e = Exp(gh);
                    result = ScaleB(e + e * gl, (int)n);
                }
                return negate ? -result : result;
            }

            /// <summary>
            /// 2 raised to <paramref name="x"/>: <see cref="Pow(double, double)"/> with base 2,
            /// whose log2 is exactly 1, so the result is exp2 of x itself.
            /// </summary>
            public static double Exp2(double x) => Pow(2.0, x);

            /// <summary>
            /// The double version of <see cref="Pow(float, float)"/> (log2 and the product in
            /// double-double).
            /// </summary>
            public static double Pow(double x, double y)
            {
                if (y == 0.0 || x == 1.0)
                    return 1.0;
                if (double.IsNaN(x) || double.IsNaN(y))
                    return double.NaN;
                double ay = Math.Abs(y);
                bool yInt = ay >= 9007199254740992.0 || Math.Truncate(y) == y;
                bool yOdd = yInt && ay < 9007199254740992.0 && ((long)y & 1) != 0;
                double ax = Math.Abs(x);
                if (double.IsInfinity(y))
                {
                    if (ax == 1.0)
                        return 1.0;
                    return (ax < 1.0) == (y < 0) ? double.PositiveInfinity : 0.0;
                }
                bool negate = x < 0 && yOdd;
                if (x == 0.0 || double.IsInfinity(x))
                {
                    bool big = (x == 0.0) == (y < 0);
                    double r = big ? double.PositiveInfinity : 0.0;
                    return (double.IsNegative(x) && yOdd) ? -r : r;
                }
                if (x < 0 && !yInt)
                    return double.NaN;
                Log2Extended(ax, out double lh, out double ll);
                double p0 = lh * y;
                double ph, pl;
                if (Math.Abs(p0) > 8192.0)
                {
                    ph = p0;
                    pl = 0.0;
                }
                else
                {
                    Mul(lh, ll, y, 0.0, out ph, out pl);
                }
                double result;
                if (ph > 1024.0)
                    result = double.PositiveInfinity;
                else if (ph < -1076.0)
                    result = 0.0;
                else
                {
                    double n = Math.Round(ph);
                    double f = (ph - n) + pl;
                    Mul(f, 0.0, 0.6931471805599453, 2.3190468138462996e-17, out double gh, out double gl);
                    double e = Exp(gh);
                    result = ScaleB(Math.FusedMultiplyAdd(e, gl, e), (int)n);
                }
                return negate ? -result : result;
            }

            #endregion
        }
    }
}
