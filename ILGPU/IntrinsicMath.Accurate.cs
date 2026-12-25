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

            private const float LogLn2Hi = 0.6931381225585938f;   // 0x3f317180
            private const float LogLn2Lo = 9.05800061445916e-06f; // 0x3717f7d1
            private const float LogIvLn2Hi = 1.44287109375f;      // 0x3fb8b000
            private const float LogIvLn2Lo = -1.7605285393074155e-04f; // 0xb9389ad4
            private const float LogIvLn10Hi = 0.434326171875f;    // 0x3ede6000
            private const float LogIvLn10Lo = -3.168997136526741e-05f; // 0xb804ead9
            private const float LogLog10Of2Hi = 0.3010292053222656f; // 0x3e9a2080
            private const float LogLog10Of2Lo = 7.903415166765626e-07f; // 0x355427db

            /// <summary>
            /// Splits a positive finite x into 2^k (1 + f) with sqrt(2)/2 &lt;= 1 + f &lt; sqrt(2):
            /// log(1 + f) = f - hfsq + tail, hfsq = f^2 / 2.
            /// Returns false (with the result in <paramref name="special"/>) for zero, negative
            /// numbers, infinity and NaN.
            /// </summary>
            private static bool LogReduce(
                float x,
                out float k,
                out float f,
                out float hfsq,
                out float tail,
                out float special)
            {
                uint ix = Interop.FloatAsInt(x);
                k = -127.0f;
                f = hfsq = tail = special = 0.0f;
                if (ix - 0x00800000u >= 0x7f000000u)
                {
                    if ((ix << 1) == 0)
                    {
                        special = float.NegativeInfinity;   // log(+-0) = -inf
                        return false;
                    }
                    if (ix > 0x80000000u && ix <= 0xff800000u)
                    {
                        special = float.NaN;                // log(negative) = NaN
                        return false;
                    }
                    if (ix >= 0x7f800000u)
                    {
                        special = x;                        // +inf or NaN
                        return false;
                    }
                    // a subnormal number: ix units of 2^-149
                    ix = Interop.FloatAsInt((float)(int)ix);
                    k = -127.0f - 149.0f;
                }

                // reduce x into [sqrt(2)/2, sqrt(2)]
                ix += 0x3f800000u - 0x3f3504f3u;
                k += (int)(ix >> 23);
                f = Interop.IntAsFloat((ix & 0x007fffffu) + 0x3f3504f3u) - 1.0f;
                float t = f * f;
                hfsq = 0.5f * t;
                float q = 0.14220361411571503f + f * (-0.12406203895807266f + f * (0.11883486807346344f + f * (-0.11670244485139847f + f * 0.06749583780765533f)));
                tail = f * t * (0.3333331346511841f + f * (-0.25000008940696716f + f * (0.2000207155942917f + f * (-0.16667990386486053f + f * q))));
                return true;
            }

            /// <summary>
            /// The natural logarithm of <paramref name="x"/> (musl logf).
            /// </summary>
            public static float Log(float x)
            {
                if (!LogReduce(x, out float k, out float f, out float hfsq, out float tail, out float special))
                    return special;
                return tail + k * LogLn2Lo - hfsq + f + k * LogLn2Hi;
            }

            /// <summary>
            /// The base-2 logarithm of <paramref name="x"/> (musl log2f): exact 0 at 1 and an
            /// exact integer at every power of two.
            /// </summary>
            public static float Log2(float x)
            {
                if (!LogReduce(x, out float k, out float f, out float hfsq, out float tail, out float special))
                    return special;
                // f - hfsq in a high part with 12 trailing zero bits (its products below are exact) and a low part
                float hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xfffff000u);
                float lo = f - hi - hfsq + tail;
                return (lo + hi) * LogIvLn2Lo + lo * LogIvLn2Hi + hi * LogIvLn2Hi + k;
            }

            /// <summary>
            /// The base-10 logarithm of <paramref name="x"/> (musl log10f).
            /// </summary>
            public static float Log10(float x)
            {
                if (!LogReduce(x, out float k, out float f, out float hfsq, out float tail, out float special))
                    return special;
                float hi = Interop.IntAsFloat(Interop.FloatAsInt(f - hfsq) & 0xfffff000u);
                float lo = f - hi - hfsq + tail;
                return k * LogLog10Of2Lo + (lo + hi) * LogIvLn10Lo + lo * LogIvLn10Hi + hi * LogIvLn10Hi + k * LogLog10Of2Hi;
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
            /// Splits a positive finite x into 2^k (1 + f) with sqrt(2)/2 &lt; 1 + f &lt; sqrt(2) and evaluates
            /// s = f / (2 + f), R(s^2) and hfsq = f^2 / 2 (musl log.c, Lg1 to Lg7).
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
            private const float Expm1Q1 = -0.03333321213722229f;    // 0xbd088868
            private const float Expm1Q2 = 0.0015807170420885086f;   // 0x3acf3010

            /// <summary>
            /// <paramref name="y"/> 2^<paramref name="n"/> for 0.5 &lt;= y &lt; 2, -189 &lt;= n &lt;= 128 and a result
            /// below 2^128. Added to the exponent bits; only a subnormal result is rounded, once.
            /// </summary>
            private static float Scale(float y, int n)
            {
                bool small = n < -125;
                float r = Interop.IntAsFloat(Interop.FloatAsInt(y) + ((uint)(small ? n + 64 : n) << 23));
                return small ? r * 5.421010862427522e-20f : r;     // 2^-64
            }

            /// <summary>
            /// e raised to <paramref name="x"/>: overflow to +inf, underflow through the subnormals to 0. At most 0.88 ulp
            /// off, without a division.
            /// </summary>
            public static float Exp(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx >= 0x42aeac50u)
                {
                    // |x| >= 87.33655 or NaN
                    if (hx > 0x7f800000u)
                        return x;                              // NaN
                    if (x >= 88.72284f)
                        return float.PositiveInfinity;
                    if (x <= -103.97208f)
                        return 0.0f;
                }
                // x = n ln2 + r, r = hi - lo; e^r = 1 + r + r^2 p
                float n = MathF.Round(x * ExpInvLn2);
                float hi = Keep(x - n * ExpLn2Hi);             // exact (kept: a reassociating compiler joins the two parts of ln2)
                float lo = n * ExpLn2Lo;
                float r = hi - lo;
                float p = 0.008368670009076595f + r * 0.0013820987660437822f;
                p = 0.4999999403953552f + r * (0.1666652113199234f + r * (0.04166826233267784f + r * p));
                return Scale(1.0f + (hi + (r * r * p - lo)), (int)n);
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
            /// (e^x + sign e^-x) / 2 for 0 &lt;= <paramref name="x"/> &lt; 89.5: a e^r + b e^-r with x = n ln2 + r,
            /// a = 2^n / 2 and b = sign 2^-n / 2, from cosh r - 1 and sinh r. Computed as half of it, so that
            /// only the result can overflow.
            /// </summary>
            private static float Hyperbolic(float x, float sign)
            {
                float n = MathF.Round(x * ExpInvLn2);
                float hi = Keep(x - n * ExpLn2Hi);             // exact
                float lo = n * ExpLn2Lo;
                float r = hi - lo;
                float t = r * r;
                float c = t * (0.5f + t * (0.041666459292173386f + t * 0.0013935421593487263f));    // cosh r - 1
                float s = r * t * (0.1666666716337204f + t * (0.00833317544311285f + t * 0.00019974120368715376f)) - lo;  // sinh r - hi
                int k = (int)n;
                float a = Interop.IntAsFloat((uint)(125 + k) << 23);
                float b = Interop.IntAsFloat((uint)Math.Max(125 - k, 0) << 23);
                return Keep(a + (a * hi + (a * (c + s) + sign * b * (1.0f + (c - s - hi))))) * 2.0f;
            }

            /// <summary>The hyperbolic sine of <paramref name="x"/>, at most 0.89 ulp off.</summary>
            public static float Sinh(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx < 0x3f800000u)
                {
                    // |x| < 1
                    float t = x * x;
                    return x + x * t * (0.1666666716337204f + t * (0.00833331048488617f +
                        t * (0.00019842895562760532f + t * 2.7822131869470468e-06f)));
                }
                if (hx > 0x7f800000u)
                    return x;                                  // NaN
                float r = float.PositiveInfinity;
                if (hx <= 0x42b2d4fcu)
                    r = Hyperbolic(Math.Abs(x), -1.0f);        // |x| <= 89.415985
                return x < 0 ? -r : r;
            }

            /// <summary>The hyperbolic cosine of <paramref name="x"/>, at most 1 ulp off.</summary>
            public static float Cosh(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx > 0x7f800000u)
                    return x;                                  // NaN
                return hx <= 0x42b2d4fcu ? Hyperbolic(Math.Abs(x), 1.0f) : float.PositiveInfinity;
            }

            /// <summary>The hyperbolic tangent of <paramref name="x"/>, at most 1.32 ulp off.</summary>
            public static float Tanh(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx < 0x3f200000u)
                {
                    // |x| < 0.625
                    if (hx < 0x39800000u)
                        return x;                              // |x| < 2^-12
                    float t = x * x;
                    return x + x * t * (-0.3333333134651184f + t * (0.13333220779895782f + t * (-0.05394818261265755f +
                        t * (0.021706946194171906f + t * (-0.008190234191715717f + t * 0.002152976579964161f)))));
                }
                if (hx > 0x7f800000u)
                    return x;                                  // NaN
                float r = 1.0f;
                if (hx < 0x41200000u)
                    r = 1.0f - 2.0f / (1.0f + Exp(2.0f * Math.Abs(x)));    // |x| < 10
                return x < 0 ? -r : r;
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
                    if (w < 0x3ff00000u - (26u << 20))
                        return x;
                    double t = Expm1(absx);
                    bool isSmall = w < 0x3ff00000u;            // |x| < 1
                    double quotient = (isSmall ? t * t : t) / (t + 1.0);
                    return h * (isSmall ? 2.0 * t - quotient : t + quotient);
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
                if (w > 0x40340000u)
                {
                    t = double.IsNaN(x) ? x : 1.0;             // |x| > 20, or NaN
                }
                else if (w < 0x00100000u)
                {
                    t = x;                                     // |x| is subnormal
                }
                else
                {
                    // one exp and one division for all, so that threads that differ do not take three of each
                    bool isLarge = w > 0x3fe193eau;            // |x| > log(3) / 2 ~= 0.5493
                    bool isSmall = w <= 0x3fd058aeu;           // |x| <= log(5/3) / 2 ~= 0.2554
                    double exp = Expm1(isSmall ? -2.0 * x : 2.0 * x);
                    t = (isLarge ? 2.0 : isSmall ? -exp : exp) / (exp + 2.0);
                    if (isLarge)
                        t = 1.0 - t;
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
            private const float PiOver2Hi = 1.570796251296997f;    // 0x3fc90fda
            private const float PiOver2Lo = 7.549789415861596e-08f; // 0x33a22168
            private const float PiF = 3.1415927410125732f;         // 0x40490fdb

            /// <summary>
            /// The arc tangent of <paramref name="x"/> (musl atanf). From 7/16 on it is that of 0.5, 1, 1.5 or infinity
            /// plus that of a small quotient. The branches choose what to divide, and the division follows them: the
            /// threads of a GPU that take different branches divide once and not four times.
            /// </summary>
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
                    return sign ? -PiOver2Hi : PiOver2Hi;
                }
                bool isSmall = ix < 0x3ee00000u;                   // |x| < 0.4375
                float high = 0.0f, low = 0.0f;                     // the arc tangent of 0.5, 1, 1.5 or infinity
                if (isSmall)
                {
                    if (ix < 0x39800000u)
                        return x;                              // |x| < 2^-12
                }
                else
                {
                    x = Math.Abs(x);
                    float numerator, denominator;
                    if (ix < 0x3f300000u)
                    {
                        numerator = 2.0f * x - 1.0f;           // 7/16 <= |x| < 11/16
                        denominator = 2.0f + x;
                        high = 0.46364760398864746f;           // 0x3eed6338
                        low = 5.01215824399992e-09f;           // 0x31ac3769
                    }
                    else if (ix < 0x3f980000u)
                    {
                        numerator = x - 1.0f;                  // 11/16 <= |x| < 19/16
                        denominator = x + 1.0f;
                        high = 0.7853981256484985f;            // 0x3f490fda
                        low = 3.774894707930798e-08f;          // 0x33222168
                    }
                    else if (ix < 0x401c0000u)
                    {
                        numerator = x - 1.5f;                  // |x| < 2.4375
                        denominator = 1.0f + 1.5f * x;
                        high = 0.9827936887741089f;            // 0x3f7b985e
                        low = 3.447321716976148e-08f;          // 0x33140fb4
                    }
                    else
                    {
                        numerator = -1.0f;                     // 2.4375 <= |x| < 2^26
                        denominator = x;
                        high = PiOver2Hi;
                        low = PiOver2Lo;
                    }
                    x = numerator / denominator;
                }
                float z = x * x;
                float w = z * z;
                float s1 = z * (AtanAT0 + w * (AtanAT2 + w * AtanAT4));
                float s2 = w * (AtanAT1 + w * AtanAT3);
                if (isSmall)
                    return x - x * (s1 + s2);
                float r = high - ((x * (s1 + s2) - low) - x);
                return sign ? -r : r;
            }

            /// <summary>A number below 2^-63 times 2^64, from its bits: many GPUs take subnormal numbers for 0.</summary>
            private static float ScaleUp(uint bits) =>
                bits < 0x00800000u
                    ? bits * 2.5849394142282115e-26f               // 2^(64 - 149)
                    : Interop.IntAsFloat(bits + (64u << 23));

            /// <summary>
            /// The angle of the point (<paramref name="x"/>, <paramref name="y"/>), at most 1.51 ulp off, with the IEEE
            /// results for zeros and infinities. One division: the smaller coordinate a and the larger one b give an angle
            /// up to pi/4, which is that of a / b, or from 7/16 on that of 1/2 or of 1 plus that of a small quotient.
            /// The other angles are pi/2 or pi, more or less it, and all of it is added up in one step.
            /// </summary>
            public static float Atan2(float y, float x)
            {
                if (float.IsNaN(x) || float.IsNaN(y))
                    return x + y;
                uint ix = Interop.FloatAsInt(x);
                uint iy = Interop.FloatAsInt(y);
                bool isLeft = (ix >> 31) != 0, isBelow = (iy >> 31) != 0;
                ix &= 0x7fffffffu;
                iy &= 0x7fffffffu;
                bool isSteep = iy > ix;                            // |y| > |x|
                uint ia = isSteep ? ix : iy, ib = isSteep ? iy : ix;
                float a = Interop.IntAsFloat(ia), b = Interop.IntAsFloat(ib);
                if (ib < 0x20000000u)
                {
                    a = ScaleUp(ia);                               // both below 2^-63
                    b = ScaleUp(ib);
                }
                else if (ib >= 0x7e800000u)
                {
                    a *= 0.25f;                                    // from 2^126 on: the sums below stay finite
                    b *= 0.25f;
                }
                float numerator = a, denominator = b;
                float high = 0.0f, low = 0.0f;                     // the arc tangent of 0, 0.5 or 1
                if (ia == ib)
                {
                    numerator = 0.0f;                              // also for two zeros and two infinities
                    denominator = 1.0f;
                    if (ib != 0)
                    {
                        high = 0.7853981256484985f;                // 0x3f490fda
                        low = 3.774894707930798e-08f;              // 0x33222168
                    }
                }
                else if (a >= 0.6875f * b)
                {
                    numerator = a - b;
                    denominator = a + b;
                    high = 0.7853981256484985f;
                    low = 3.774894707930798e-08f;
                }
                else if (a >= 0.4375f * b)
                {
                    numerator = 2.0f * a - b;
                    denominator = 2.0f * b + a;
                    high = 0.46364760398864746f;                   // 0x3eed6338
                    low = 5.01215824399992e-09f;                   // 0x31ac3769
                }
                float t = numerator / denominator;
                if (isSteep | isLeft)
                {
                    // pi/2 - angle (steep, right), pi/2 + angle (steep, left), pi - angle (left)
                    float turn = isSteep ? PiOver2Hi : 3.141592502593994f;             // 0x40490fda
                    float turnLow = isSteep ? PiOver2Lo : 1.50995799e-07f;             // 0x34222168
                    if (isSteep != isLeft)
                    {
                        high = -high;
                        low = -low;
                        t = -t;
                    }
                    float sum = Keep(turn + high);
                    low = (Keep(turn - sum) + high) + (turnLow + low);
                    high = sum;
                }
                else if (high == 0.0f && t < 0.000244140625f)
                {
                    return isBelow ? -t : t;                       // below 2^-12 the quotient is the angle, also a subnormal one
                }
                float z = t * t;
                float w = z * z;
                float s1 = z * (AtanAT0 + w * (AtanAT2 + w * AtanAT4));
                float s2 = w * (AtanAT1 + w * AtanAT3);
                float r = high - ((t * (s1 + s2) - low) - t);
                return isBelow ? -r : r;
            }

            /// <summary>asin(s) / s - 1 for t = s^2 &lt;= 0.25.</summary>
            private static float AsinTail(float t) =>
                t * (0.16666659712791443f + t * (0.07500521838665009f + t * (0.04451337456703186f +
                t * (0.031839095056056976f + t * (0.014314788393676281f + t * 0.037697017192840576f)))));

            /// <summary>
            /// The arc sine of <paramref name="x"/>, at most 1.11 ulp off: pi/2 - 2 asin(sqrt((1 - |x|) / 2)) from 0.5 on.
            /// </summary>
            public static float Asin(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx < 0x3f000000u)
                    return x + x * AsinTail(x * x);            // |x| < 0.5
                if (hx > 0x3f800000u)
                    return float.NaN;                          // |x| > 1 or NaN
                float t = (1.0f - Math.Abs(x)) * 0.5f;         // exact
                float s = 2.0f * MathF.Sqrt(t);
                float h = Keep(PiOver2Hi - s);
                float r = h - ((s * AsinTail(t) - PiOver2Lo) - (Keep(PiOver2Hi - h) - s));
                return x < 0 ? -r : r;
            }

            /// <summary>
            /// The arc cosine of <paramref name="x"/>, at most 0.89 ulp off: 2 asin(sqrt((1 - |x|) / 2)), or pi less that.
            /// </summary>
            public static float Acos(float x)
            {
                uint hx = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (hx < 0x3f000000u)
                    return PiOver2Hi - (x + Keep(x * AsinTail(x * x) - PiOver2Lo));    // |x| < 0.5
                if (hx >= 0x3f800000u)
                {
                    if (hx > 0x3f800000u)
                        return float.NaN;                      // |x| > 1 or NaN
                    return x < 0 ? PiF : 0.0f;
                }
                float t = (1.0f - Math.Abs(x)) * 0.5f;         // exact
                float s = MathF.Sqrt(t);
                float w = s * AsinTail(t);
                if (x < 0)
                    return 2.0f * (PiOver2Hi - (s + Keep(w - PiOver2Lo)));
                // the square root's own error counts here: (t - s^2) / (2 s)
                float df = Leading(s);
                return 2.0f * (df + ((t - df * df) / (s + df) + w));
            }

            private const double PiD = 3.1415926535897931160e+00;
            private const double PiLoD = 1.2246467991473531772e-16;
            private const double PiOver2HiD = 1.57079632679489655800e+00;
            private const double PiOver2LoD = 6.12323399573676603587e-17;

            /// <summary>
            /// The arc tangent of <paramref name="x"/> (musl atan), with one division like that of <see cref="float"/>.
            /// </summary>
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
                    return sign ? -PiOver2HiD : PiOver2HiD;
                }
                bool isSmall = ix < 0x3fdc0000u;                   // |x| < 0.4375
                double high = 0.0, low = 0.0;                      // the arc tangent of 0.5, 1, 1.5 or infinity
                if (isSmall)
                {
                    if (ix < 0x3e400000u)
                        return x;                              // |x| < 2^-27
                }
                else
                {
                    x = Math.Abs(x);
                    double numerator, denominator;
                    if (ix < 0x3fe60000u)
                    {
                        numerator = 2.0 * x - 1.0;             // 7/16 <= |x| < 11/16
                        denominator = 2.0 + x;
                        high = 4.63647609000806093515e-01;
                        low = 2.26987774529616870924e-17;
                    }
                    else if (ix < 0x3ff30000u)
                    {
                        numerator = x - 1.0;                   // 11/16 <= |x| < 19/16
                        denominator = x + 1.0;
                        high = 7.85398163397448278999e-01;
                        low = 3.06161699786838301793e-17;
                    }
                    else if (ix < 0x40038000u)
                    {
                        numerator = x - 1.5;                   // |x| < 2.4375
                        denominator = 1.0 + 1.5 * x;
                        high = 9.82793723247329054082e-01;
                        low = 1.39033110312309984516e-17;
                    }
                    else
                    {
                        numerator = -1.0;                      // 2.4375 <= |x| < 2^66
                        denominator = x;
                        high = PiOver2HiD;
                        low = PiOver2LoD;
                    }
                    x = numerator / denominator;
                }
                double z = x * x;
                double w = z * z;
                double s1 = z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02
                    + w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02)))));
                double s2 = w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02
                    + w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))));
                if (isSmall)
                    return x - x * (s1 + s2);
                double r = high - (x * (s1 + s2) - low - x);
                return sign ? -r : r;
            }

            /// <summary>
            /// The angle of the point (<paramref name="x"/>, <paramref name="y"/>), at most 1.5 ulp off, with one division
            /// like that of <see cref="float"/>.
            /// </summary>
            public static double Atan2(double y, double x)
            {
                if (double.IsNaN(x) || double.IsNaN(y))
                    return x + y;
                bool isLeft = (Interop.FloatAsInt(x) >> 63) != 0, isBelow = (Interop.FloatAsInt(y) >> 63) != 0;
                x = Math.Abs(x);
                y = Math.Abs(y);
                bool isSteep = y > x;
                double a = isSteep ? x : y, b = isSteep ? y : x;
                if (b < 1e-280)
                {
                    a *= 3.402823669209385e+38;                    // 2^128: the products below stay exact
                    b *= 3.402823669209385e+38;
                }
                else if (b > 4e307)
                {
                    a *= 0.25;                                     // the sums below stay finite
                    b *= 0.25;
                }
                double numerator = a, denominator = b;
                double high = 0.0, low = 0.0;                      // the arc tangent of 0, 0.5 or 1
                if (a == b)
                {
                    numerator = 0.0;                               // also for two zeros and two infinities
                    denominator = 1.0;
                    if (b != 0.0)
                    {
                        high = 7.85398163397448278999e-01;
                        low = 3.06161699786838301793e-17;
                    }
                }
                else if (a >= 0.6875 * b)
                {
                    numerator = a - b;
                    denominator = a + b;
                    high = 7.85398163397448278999e-01;
                    low = 3.06161699786838301793e-17;
                }
                else if (a >= 0.4375 * b)
                {
                    numerator = 2.0 * a - b;
                    denominator = 2.0 * b + a;
                    high = 4.63647609000806093515e-01;
                    low = 2.26987774529616870924e-17;
                }
                double t = numerator / denominator;
                if (isSteep | isLeft)
                {
                    // pi/2 - angle (steep, right), pi/2 + angle (steep, left), pi - angle (left)
                    double turn = isSteep ? PiOver2HiD : PiD;
                    double turnLow = isSteep ? PiOver2LoD : PiLoD;
                    if (isSteep != isLeft)
                    {
                        high = -high;
                        low = -low;
                        t = -t;
                    }
                    double sum = turn + high;
                    low = ((turn - sum) + high) + (turnLow + low);
                    high = sum;
                }
                else if (high == 0.0 && t < 7.450580596923828e-09)
                {
                    return isBelow ? -t : t;                       // below 2^-27 the quotient is the angle
                }
                double z = t * t;
                double w = z * z;
                double s1 = z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02
                    + w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02)))));
                double s2 = w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02
                    + w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))));
                double r = high - ((t * (s1 + s2) - low) - t);
                return isBelow ? -r : r;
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

            // double-double helpers: a value is hi + lo with |lo| <= ulp(hi) / 2

            private static void TwoSum(double a, double b, out double s, out double e)
            {
                s = a + b;
                double bb = s - a;
                e = (a - (s - bb)) + (b - bb);
            }

            private static void Mul(double ah, double al, double bh, double bl, out double h, out double l)
            {
                double p = ah * bh;
                double e = Math.FusedMultiplyAdd(ah, bh, -p) + (ah * bl + al * bh);
                h = p + e;
                l = e - (h - p);
            }

            private static void Add(double ah, double al, double bh, double bl, out double h, out double l)
            {
                TwoSum(ah, bh, out double s, out double e);
                e += al + bl;
                h = s + e;
                l = e - (h - s);
            }

            /// <summary>
            /// log2 of a positive finite <paramref name="x"/> as hi + lo: x = 2^k m with sqrt(2)/2 &lt;= m &lt; sqrt(2), and
            /// log2 m = (2 / ln 2) atanh(s) with s = (m - 1) / (m + 1), |s| &lt;= 0.1716.
            /// </summary>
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
            /// The results of <see cref="Pow(float, float)"/> for y = 0, x = 1, zeros, infinities and NaN (.NET, C99).
            /// </summary>
            private static float PowSpecial(float x, float y)
            {
                if (y == 0.0f || x == 1.0f)
                    return 1.0f;
                if (float.IsNaN(x) || float.IsNaN(y))
                    return float.NaN;
                if (float.IsInfinity(y))
                {
                    float ax = Math.Abs(x);
                    if (ax == 1.0f)
                        return 1.0f;                           // pow(-1, +-inf) = 1
                    return (ax < 1.0f) == (y < 0) ? float.PositiveInfinity : 0.0f;
                }
                // pow(+-0, y) and pow(+-inf, y)
                float r = (x == 0.0f) == (y < 0) ? float.PositiveInfinity : 0.0f;
                return float.IsNegative(x) && IsOdd(y) ? -r : r;
            }

            /// <summary>Is <paramref name="y"/> an odd integer?</summary>
            private static bool IsOdd(float y)
            {
                float half = Math.Abs(y) * 0.5f;
                return MathF.Truncate(y) == y && MathF.Truncate(half) != half;
            }

            /// <summary>
            /// The end of <see cref="Pow(float, float)"/> for finite x and y, x not 0: overflow, underflow and the sign.
            /// </summary>
            /// <param name="x">The base.</param>
            /// <param name="y">The exponent.</param>
            /// <param name="p">y log2 |x|.</param>
            /// <param name="n">p rounded to an integer.</param>
            /// <param name="e">2^(p - n).</param>
            private static float PowResult(float x, float y, float p, int n, float e)
            {
                float result = 0.0f;                           // p < -151
                if (p >= -151.0f)
                {
                    result = float.PositiveInfinity;           // 2^128 and more
                    if (p <= 128.0f && (n < 128 || e < 1.0f))
                        result = Scale(e, n);
                }
                if (float.IsNegative(x))                       // x < 0 is false for a subnormal x on some GPUs
                {
                    if (MathF.Truncate(y) != y)
                        return float.NaN;
                    if (IsOdd(y))
                        result = -result;
                }
                return result;
            }

            /// <summary>
            /// Splits the bits of a positive finite float into 2^k m with sqrt(2)/2 &lt;= m &lt; sqrt(2).
            /// </summary>
            private static float SplitExponent(uint bits, out float k)
            {
                int e = -127;
                if (bits < 0x00800000u)
                {
                    // subnormal: bits 2^-149, without arithmetic on a subnormal number (some GPUs take it for 0)
                    bits = Interop.FloatAsInt((float)(int)bits);
                    e = -127 - 149;
                }
                bits += 0x3f800000u - 0x3f3504f3u;
                k = e + (int)(bits >> 23);
                return Interop.IntAsFloat((bits & 0x007fffffu) + 0x3f3504f3u);
            }

            /// <summary>
            /// <paramref name="x"/> raised to <paramref name="y"/> with the .NET (C99) results
            /// for zeros, infinities, NaN and negative bases: exp2(y log2 |x|) with log2 and the
            /// product as sums of two floats. At most 0.8 ulp off, 0.24 on average (measured on 65 million pairs).
            /// </summary>
            public static float Pow(float x, float y)
            {
                uint ix = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (ix - 1u >= 0x7f7fffffu || (Interop.FloatAsInt(y) & 0x7fffffffu) >= 0x7f800000u)
                    return PowSpecial(x, y);                   // x is 0, or one of them infinite or NaN
                float m = SplitExponent(ix, out float k);

                // log2 m = (2 / ln 2) atanh(s), s = (m - 1) / (m + 1) = sh + sl, |s| <= 0.1716. The low parts make up for
                // the error of the high ones, so one reciprocal does for both
                float num = m - 1.0f;                          // exact
                float d = m + 1.0f;
                float dl = m - (d - 1.0f);
                float r = 1.0f / d;
                float sh = num * r;
                float sl = MathF.FusedMultiplyAdd(-sh, dl, MathF.FusedMultiplyAdd(-sh, d, num)) * r;

                // t = s^2; atanh(s) = s + s w, w = t (1/3 + t q(t))
                float th = sh * sh;
                float tl = MathF.FusedMultiplyAdd(sh, sh, -th) + 2.0f * sh * sl;
                float q = th * MathF.FusedMultiplyAdd(th, MathF.FusedMultiplyAdd(th, 0.1170969307422638f, 0.14273551106452942f), 0.20000076293945312f);
                float ih = 0.3333333432674408f + q;
                float il = ((0.3333333432674408f - ih) + q) - 9.934107758624577e-09f;
                float wh = th * ih;
                float wl = MathF.FusedMultiplyAdd(th, il, MathF.FusedMultiplyAdd(tl, ih, MathF.FusedMultiplyAdd(th, ih, -wh)));
                float vh = sh * wh;
                float vl = MathF.FusedMultiplyAdd(sh, wl, MathF.FusedMultiplyAdd(sl, wh, MathF.FusedMultiplyAdd(sh, wh, -vh)));
                float ah = sh + vh;
                float al = ((sh - ah) + vh) + (vl + sl);

                // log2 |x| = k + (2 / ln 2) atanh(s) = lh + ll
                float ch = 2.885390043258667f * ah;
                float cl = MathF.FusedMultiplyAdd(3.851926067000022e-08f, ah,
                    MathF.FusedMultiplyAdd(2.885390043258667f, al, MathF.FusedMultiplyAdd(2.885390043258667f, ah, -ch)));
                float lh = k + ch;
                float ll = ((k - lh) + ch) + cl;

                // y log2 |x| = ph + pl = n + f + fl
                float ph = lh * y;
                float pl = MathF.FusedMultiplyAdd(ll, y, MathF.FusedMultiplyAdd(lh, y, -ph));
                float n = MathF.Round(ph);
                float fh = ph - n;
                float f = fh + pl;
                float fl = (fh - f) + pl;

                // 2^f = e^(gh + gl) = 1 + gh + (gl + gh^2 (1/2 + ...))
                float gh = f * 0.6931471824645996f;
                float gl = MathF.FusedMultiplyAdd(fl, 0.6931471824645996f,
                    MathF.FusedMultiplyAdd(f, -1.9046542121259336e-09f, MathF.FusedMultiplyAdd(f, 0.6931471824645996f, -gh)));
                float e = MathF.FusedMultiplyAdd(gh, 0.00019948164117522538f, 0.001393508049659431f);
                e = MathF.FusedMultiplyAdd(gh, e, 0.008333203382790089f);
                e = MathF.FusedMultiplyAdd(gh, e, 0.041666463017463684f);
                e = MathF.FusedMultiplyAdd(gh, e, 0.1666666716337204f);
                e = MathF.FusedMultiplyAdd(gh, e, 0.5f);
                e = MathF.FusedMultiplyAdd(gh * gh, e, gl);
                float one = 1.0f + gh;
                e = one + (((1.0f - one) + gh) + e);
                return PowResult(x, y, ph, (int)n, e);
            }

            // Without fused multiply-adds, for targets that emulate them (WebGPU: WGSL fma() may round the product, so
            // MathF.FusedMultiplyAdd compiles to an integer routine on emulated 64-bit integers). The high parts have 12 bits
            // instead, so that their products are exact (fdlibm's e_powf does it like this). Taking them from the bits of a
            // number costs one operation, and no compiler can see through it; sums that must be evaluated in order go
            // through Keep.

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

            /// <summary>The 12 leading bits of <paramref name="x"/>: the product of two such numbers is exact.</summary>
            private static float Leading(float x) => Interop.IntAsFloat(Interop.FloatAsInt(x) & 0xfffff000u);

            /// <summary>
            /// <see cref="Pow(float, float)"/> without fused multiply-adds, as exact: for backends whose fma is emulated.
            /// </summary>
            public static float PowWithoutFma(float x, float y)
            {
                uint ix = Interop.FloatAsInt(x) & 0x7fffffffu;
                if (ix - 1u >= 0x7f7fffffu || (Interop.FloatAsInt(y) & 0x7fffffffu) >= 0x7f800000u)
                    return PowSpecial(x, y);
                float m = SplitExponent(ix, out float k);

                // s = (m - 1) / (m + 1) = sh + sl
                float num = m - 1.0f;                          // exact
                float d = m + 1.0f;
                float dh = Leading(d);
                float dl = m - Keep(dh - 1.0f);
                float r = 1.0f / d;
                float s = num * r;
                float sh = Leading(s);
                float sl = (Keep(num - sh * dh) - sh * dl) * r;

                // t = s^2; 3 atanh(s) = s (3 + t + R) = s (ih + il), R = 3 t^2 q(t)
                float t = s * s;
                float rest = 3.0f * t * t * (0.20000076293945312f + t * (0.14273551106452942f + t * 0.1170969307422638f)) + sl * (sh + s);
                float t2 = sh * sh;                            // exact
                float ih = Leading(3.0f + t2 + rest);
                float il = rest - Keep(Keep(ih - 3.0f) - t2);
                float u = sh * ih;                             // exact
                float v = sl * ih + il * s;
                float ah = Leading(u + v);
                float al = v - Keep(ah - u);

                // log2 |x| = k + (2 / (3 ln 2)) 3 atanh(s) = lh + ll
                float ch = 0.961669921875f * ah;               // exact
                float cl = 0.00012677205086220056f * ah + al * 0.9617967009544373f;
                float lh = Leading(Keep(ch + cl) + k);
                float ll = cl - Keep(Keep(lh - k) - ch);

                // y log2 |x| = p + b = n + f + fl
                float yh = Leading(y);
                float p = yh * lh;                             // exact
                float b = (y - yh) * lh + y * ll;
                float product = Keep(p + b);
                float n = MathF.Round(product);
                float fh = Keep(p - n);
                float f = Leading(fh + b);
                float fl = b - Keep(f - fh);

                // 2^f = e^(gh + gl) = 1 + gh + (gl + g^2 (1/2 + ...))
                float gh = f * 0.693115234375f;                // exact
                float gl = f * 3.194618329871446e-05f + fl * 0.6931471824645996f;
                float g = gh + gl;
                float e = 0.041666463017463684f + g * (0.008333203382790089f + g * (0.001393508049659431f + g * 0.00019948164117522538f));
                e = g * g * (0.5f + g * (0.1666666716337204f + g * e)) + gl;
                float one = Keep(1.0f + gh);
                e = one + (Keep(Keep(1.0f - one) + gh) + e);
                return PowResult(x, y, product, (int)n, e);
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
