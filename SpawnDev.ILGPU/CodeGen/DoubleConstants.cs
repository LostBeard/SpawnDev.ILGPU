using System;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>Constants of type <see cref="double"/> for the shader languages, which have 32-bit floating point numbers only.</summary>
internal static class DoubleConstants
{
    /// <summary>
    /// The emulated-f64 components of the constant <paramref name="d"/>, computed on the host EXACTLY as the shader's
    /// f64_from_ieee754_bits computes them for a loaded value (the same single-precision operations, which C# performs in
    /// IEEE single like the GPU): the (hi, lo) Dekker pair, or the four renormalised Ozaki components.
    /// </summary>
    public static float[] Components(double d, bool ozaki)
    {
        ulong bits = BitConverter.DoubleToUInt64Bits(d);
        uint lo = (uint)bits, hi = (uint)(bits >> 32);
        uint sign = hi & 0x80000000u;
        uint exponent = (hi >> 20) & 0x7FFu;
        uint mHi20 = hi & 0xFFFFFu;
        int e = (int)exponent - 1023, f32Exp = e + 127;
        uint fe = (uint)Math.Clamp(f32Exp, 1, 254);
        float Single(float x) => x;
        float[] One(uint b) => ozaki ? new[] { BitConverter.UInt32BitsToSingle(b), 0f, 0f, 0f } : new[] { BitConverter.UInt32BitsToSingle(b), 0f };
        // _f64_bits_to_components' special cases, in its order of precedence.
        if (exponent == 0u && mHi20 == 0u && lo == 0u) return One(sign);
        if (exponent == 0x7FFu) return One(sign | (((mHi20 | lo) != 0u) ? 0x7FC00000u : 0x7F800000u));
        // Below the f32 exponent range: the nearest f32 (a subnormal or zero), _f64_bits_to_f32_rn. Above it: (FLT_MAX,
        // 2^103) unrenormalised, the smallest double that rounds to f32 infinity (finite; (float) gives infinity).
        if (f32Exp <= 0) return One(BitConverter.SingleToUInt32Bits((float)d));
        if (f32Exp >= 255)
        {
            float sgn = sign != 0u ? -1f : 1f, max = sgn * float.MaxValue, half = sgn * MathF.ScaleB(1f, 103);
            return ozaki ? new[] { max, half, 0f, 0f } : new[] { max, half };
        }
        uint c0 = 0x800000u | (mHi20 << 3) | (lo >> 29), c1 = (lo >> 5) & 0xFFFFFFu, c2 = lo & 0x1Fu;
        float sg = sign != 0u ? -1f : 1f;
        float f0 = BitConverter.UInt32BitsToSingle(sign | (fe << 23) | (c0 & 0x7FFFFFu));
        float f1 = sg * MathF.ScaleB(c1, e - 47);
        float f2 = sg * MathF.ScaleB(c2, e - 52);
        if (f1 == 0f && f2 == 0f) return ozaki ? new[] { f0, 0f, 0f, 0f } : new[] { f0, 0f };
        if (!ozaki)
        {
            float l = Single(f1 + f2), sum = Single(f0 + l);
            // unrenormalised at the overflow edge, as the shader
            return float.IsFinite(sum) ? new[] { sum, Single(Single(f1 - Single(sum - f0)) + f2) } : new[] { f0, l };
        }
        // f32_quick_renorm(vec4(f0, f1, f2, 0), 0)
        static (float S, float E) Qts(float a, float b) { float s = a + b; return (s, b - (s - a)); }
        float r0 = f0, r1 = f1, r2 = f2, r3 = 0f, r4 = 0f;
        var (s1, t3) = Qts(r3, r4);
        var (s2, t2) = Qts(r2, s1);
        var (s3, t1) = Qts(r1, s2);
        var (o0, t0) = Qts(r0, s3);
        (float s5, t2) = Qts(t2, t3);
        (float s6, t1) = Qts(t1, s5);
        (float o1, t0) = Qts(t0, s6);
        (float s8, t1) = Qts(t1, t2);
        (float o2, t0) = Qts(t0, s8);
        // the components themselves when the renormalisation overflows, as the shader
        return float.IsFinite(o0) ? new[] { o0, o1, o2, Single(t0 + t1) } : new[] { f0, f1, f2, 0f };
    }
}
