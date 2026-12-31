// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: IntrinsicMath.Fast.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Frontend.Intrinsic;
using ILGPU.IR.Values;

namespace ILGPU
{
    partial class IntrinsicMath
    {
        /// <summary>
        /// Fast math chosen per call, where a kernel accepts the hardware's precision for speed. MathF / Math stay
        /// accurate (IntrinsicMath.Accurate where the backend's own function is not); MathMode.Fast switches a whole
        /// context, which a library cannot do for the application that owns the context.
        /// </summary>
        /// <remarks>
        /// Made for attention and softmax (Tuvok, 2026-12-14): a flash-attention kernel takes one exp per score
        /// (SD 1.5 at 768: ~680M a dispatch), and the accurate exp cost ~+0.014 ns each on WebGPU, ~2x on that kernel.
        /// FlashAttention and PyTorch SDPA use the hardware exp there; the normalizing sum cancels its error.
        /// </remarks>
        public static class Fast
        {
            private const float Log2E = 1.44269504f;

            /// <summary>
            /// e raised to <paramref name="x"/> as the hardware computes it: exp2(x log2 e) through the backend's own
            /// exp2 (WGSL / GLSL exp2, PTX ex2.approx, LibDevice exp2f when it is loaded, the host's on CPU backends).
            /// The product x log2 e rounds first, so the error grows with |x|: within 4 + 1.25 |x| ulp (measured on every
            /// backend: about 1.2 |x| at worst, the same as the hardware exp), so up to ~29 ulp (3e-6 relative) for
            /// softmax / attention arguments (x - max &lt;= 0, |x| up to ~20), ~115 ulp near the overflow at 88.7. Overflows to
            /// +inf and underflows to 0 like MathF.Exp; a backend may flush subnormal results to 0.
            /// Test: BackendTestBase.FastExp_WithinBound (every lane).
            /// </summary>
            /// <param name="x">The exponent.</param>
            /// <returns>An approximation of e^x.</returns>
            public static float Exp(float x) => CPUOnly.Exp2(x * Log2E);

            /// <summary>
            /// <paramref name="a"/> / <paramref name="b"/> as the hardware divides, where the plain <c>/</c> is correctly rounded
            /// (some 30 operations in a browser): WGSL's and GLSL's own <c>/</c>, PTX div.approx, OpenCL native_divide, the plain
            /// division on CPU, Velocity and Wasm.
            /// Within 4 ulp for |b| and |a / b| between 2^-100 and 2^100. Outside, and for b = 0, infinities and NaN, the
            /// result depends on the device.
            /// Test: BackendTestBase.FastDiv_WithinBound (every lane).
            /// </summary>
            /// <param name="a">The dividend.</param>
            /// <param name="b">The divisor.</param>
            /// <returns>An approximation of a / b.</returns>
            [MathIntrinsic(MathIntrinsicKind.Div, ArithmeticFlags.Approximate)]
            public static float Div(float a, float b) => a / b;
        }
    }
}
