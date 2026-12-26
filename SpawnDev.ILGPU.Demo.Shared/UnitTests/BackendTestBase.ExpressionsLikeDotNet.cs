// Written by Scripts/ExpressionTests/gen_expressions.py: change the script, not this file.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Small expressions that a compiler likes to simplify: conversions of conversions, comparisons of bools as numbers, divisions behind a check, signed zeros and NaN; and functions of the number types. Each is a kernel of its own
    // and must give what the same C# gives in .NET, bit for bit (every NaN counts as the same).
    public abstract partial class BackendTestBase
    {
        interface IIntExpression { long Get(int a, int b); }
        interface IFloatExpression { float Get(float x, float y); }

        struct CharField { public char C, D; }
        static readonly bool AlwaysTrue = true;
        [MethodImpl(MethodImplOptions.NoInlining)] static byte ReturnsByte(int a) => (byte)a;
        [MethodImpl(MethodImplOptions.NoInlining)] static sbyte ReturnsSByte(int a) => (sbyte)a;
        [MethodImpl(MethodImplOptions.NoInlining)] static ushort ReturnsUShort(int a) => (ushort)a;
        [MethodImpl(MethodImplOptions.NoInlining)] static char ReturnsChar(int a) => (char)a;
        [MethodImpl(MethodImplOptions.NoInlining)] static uint ReturnsUInt(int a) => (uint)a;

        struct IntExpression0 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)(ushort)a / 3); }
        struct IntExpression1 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)(byte)a); }
        struct IntExpression2 : IIntExpression { public long Get(int a, int b) => (long)((short)(ushort)a * 2); }
        struct IntExpression3 : IIntExpression { public long Get(int a, int b) => (long)((long)(uint)(sbyte)a); }
        struct IntExpression4 : IIntExpression { public long Get(int a, int b) => (long)((long)(int)(uint)(long)a); }
        struct IntExpression5 : IIntExpression { public long Get(int a, int b) => (long)((long)(ulong)(ushort)(short)a); }
        struct IntExpression6 : IIntExpression { public long Get(int a, int b) => (long)((int)(char)(sbyte)a); }
        struct IntExpression7 : IIntExpression { public long Get(int a, int b) => (long)(ReturnsByte(a)); }
        struct IntExpression8 : IIntExpression { public long Get(int a, int b) => (long)(ReturnsSByte(a)); }
        struct IntExpression9 : IIntExpression { public long Get(int a, int b) => (long)(ReturnsUShort(a)); }
        struct IntExpression10 : IIntExpression { public long Get(int a, int b) => (long)(ReturnsChar(a)); }
        struct IntExpression11 : IIntExpression { public long Get(int a, int b) => (long)((long)ReturnsUInt(a)); }
        struct IntExpression12 : IIntExpression { public long Get(int a, int b) => (long)(((a > b ? 1 : 0) < 2) ? 5 : 6); }
        struct IntExpression13 : IIntExpression { public long Get(int a, int b) => (long)(((a > b ? 1 : 0) <= (b > 0 ? 1 : 0)) ? 5 : 6); }
        struct IntExpression14 : IIntExpression { public long Get(int a, int b) => (long)(((a > b ? 1 : 0) + 1 > (b & 1)) ? 5 : 6); }
        struct IntExpression15 : IIntExpression { public long Get(int a, int b) => (long)(((AlwaysTrue ? 1 : 0) < 1) ? 5 : 6); }
        struct IntExpression16 : IIntExpression { public long Get(int a, int b) => (long)(((AlwaysTrue ? 1 : 0) >= (a & 1)) ? 5 : 6); }
        struct IntExpression17 : IIntExpression { public long Get(int a, int b) => (long)(((a < 0) == (b < 0)) ? 5 : 6); }
        struct IntExpression18 : IIntExpression { public long Get(int a, int b) => (long)(((a < 0) ^ AlwaysTrue) ? 5 : 6); }
        struct IntExpression19 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((byte)a, (byte)b)); }
        struct IntExpression20 : IIntExpression { public long Get(int a, int b) => (long)(Math.Max((ushort)a, (ushort)b)); }
        struct IntExpression21 : IIntExpression { public long Get(int a, int b) => (long)(Math.Clamp((byte)a, (byte)3, (byte)200)); }
        struct IntExpression22 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)Math.Min((byte)a, (byte)b)); }
        struct IntExpression23 : IIntExpression { public long Get(int a, int b) => (long)((short)Math.Max((ushort)a, (ushort)b)); }
        struct IntExpression24 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((sbyte)a, (sbyte)b)); }
        struct IntExpression25 : IIntExpression { public long Get(int a, int b) => (long)(Math.Max((uint)a, (uint)b)); }
        struct IntExpression26 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((uint)a, (uint)b)); }
        struct IntExpression27 : IIntExpression { public long Get(int a, int b) => (long)(Math.Max((uint)a, 2147483648u) / 3u); }
        struct IntExpression28 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((ulong)(uint)a, (ulong)(long)b) > 7UL ? 5 : 6); }
        struct IntExpression29 : IIntExpression { public long Get(int a, int b) => (long)(int.Clamp(a, -5, 100)); }
        struct IntExpression30 : IIntExpression { public long Get(int a, int b) => (long)(int.CopySign(a == int.MinValue ? 1 : a, b)); }
        struct IntExpression31 : IIntExpression { public long Get(int a, int b) => (long)(long.CopySign(a, b)); }
        struct IntExpression32 : IIntExpression { public long Get(int a, int b) => (long)(a != int.MinValue ? a / -1 : 0); }
        struct IntExpression33 : IIntExpression { public long Get(int a, int b) => (long)(a != int.MinValue ? a % -1 : 1); }
        struct IntExpression34 : IIntExpression { public long Get(int a, int b) => (long)(b != 0 && a != int.MinValue ? a / b : 7); }
        struct IntExpression35 : IIntExpression { public long Get(int a, int b) => (long)(b != 0 && a != int.MinValue ? a % b : 7); }
        struct IntExpression36 : IIntExpression { public long Get(int a, int b) => (long)(b != 0 ? (uint)a / (uint)b : 7); }
        struct IntExpression37 : IIntExpression { public long Get(int a, int b) => (long)((uint)a / 3u); }
        struct IntExpression38 : IIntExpression { public long Get(int a, int b) => (long)((long)((uint)a >> 1)); }
        struct IntExpression39 : IIntExpression { public long Get(int a, int b) => (long)((uint)a >> (b & 31)); }
        struct IntExpression40 : IIntExpression { public long Get(int a, int b) => (long)(a >> (b & 31)); }
        struct IntExpression41 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)a >> 1); }
        struct IntExpression42 : IIntExpression { public long Get(int a, int b) => (long)((byte)a >>> 1); }
        struct IntExpression43 : IIntExpression { public long Get(int a, int b) => (long)((byte)(a + b) == (byte)a ? 5 : 6); }
        struct IntExpression44 : IIntExpression { public long Get(int a, int b) => (long)((ushort)(a * b) > (ushort)a ? 5 : 6); }
        struct IntExpression45 : IIntExpression { public long Get(int a, int b) => (long)(((long)a * b) >> 32); }
        struct IntExpression46 : IIntExpression { public long Get(int a, int b) => (long)((ulong)(uint)a < (ulong)(long)b ? 5 : 6); }
        struct IntExpression47 : IIntExpression { public long Get(int a, int b) => (long)((uint)a < b ? 5 : 6); }
        struct IntExpression48 : IIntExpression { public long Get(int a, int b) => (long)(a == int.MinValue ? 0 : Math.Abs(a)); }
        struct IntExpression49 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)a == sbyte.MinValue ? 0 : Math.Abs((sbyte)a)); }
        struct IntExpression50 : IIntExpression { public long Get(int a, int b) => (long)(Math.Sign(a)); }
        struct IntExpression51 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.LeadingZeroCount((uint)a)); }
        struct IntExpression52 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.TrailingZeroCount((uint)a)); }
        struct IntExpression53 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.PopCount((uint)a)); }
        struct IntExpression54 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.Log2((uint)a)); }
        struct IntExpression55 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.Log2((ulong)(long)b)); }
        struct IntExpression56 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)a)); }
        struct IntExpression57 : IIntExpression { public long Get(int a, int b) => (long)((long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)(long)a)); }
        struct IntExpression58 : IIntExpression { public long Get(int a, int b) => (long)(System.Runtime.CompilerServices.Unsafe.BitCast<int, uint>(a) >> 3); }
        struct IntExpression59 : IIntExpression { public long Get(int a, int b) => (long)(System.Runtime.CompilerServices.Unsafe.SizeOf<long>() * b); }
        struct IntExpression60 : IIntExpression { public long Get(int a, int b) => (long)(a + 1 > a ? 5 : 6); }
        struct IntExpression61 : IIntExpression { public long Get(int a, int b) => (long)(a - b < a ? 5 : 6); }
        struct IntExpression62 : IIntExpression { public long Get(int a, int b) => (long)(a * 2 / 2); }
        struct IntExpression63 : IIntExpression { public long Get(int a, int b) => (long)(-a < 0 ? 5 : 6); }
        struct IntExpression64 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((sbyte)a, (sbyte)50)); }
        struct IntExpression65 : IIntExpression { public long Get(int a, int b) => (long)(Math.Max((short)a, (short)-300)); }
        struct IntExpression66 : IIntExpression { public long Get(int a, int b) => (long)(System.Numerics.BitOperations.RotateLeft((uint)a, b & 31)); }
        struct IntExpression67 : IIntExpression { public long Get(int a, int b) => (long)(unchecked((byte)(sbyte)a + (sbyte)(byte)b)); }
        struct IntExpression68 : IIntExpression { public long Get(int a, int b) => (long)(~(ushort)a); }
        struct IntExpression69 : IIntExpression { public long Get(int a, int b) => (long)(-(byte)a); }
        struct IntExpression70 : IIntExpression { public long Get(int a, int b) => (long)((long)new CharField { C = (char)a, D = (char)b }.D); }
        struct IntExpression71 : IIntExpression { public long Get(int a, int b) => (long)((a > b ? 1 : 0) == (b & 3) ? 5 : 6); }
        struct IntExpression72 : IIntExpression { public long Get(int a, int b) => (long)((a > b ? 1 : 0) * 3 < a ? 5 : 6); }
        struct IntExpression73 : IIntExpression { public long Get(int a, int b) => (long)((a > b ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6); }
        struct IntExpression74 : IIntExpression { public long Get(int a, int b) => (long)((AlwaysTrue ? 1 : 0) == (a & 3) ? 5 : 6); }
        struct IntExpression75 : IIntExpression { public long Get(int a, int b) => (long)(short.CopySign((short)a == short.MinValue ? (short)1 : (short)a, (short)b)); }
        struct IntExpression76 : IIntExpression { public long Get(int a, int b) => (long)(int.Sign(a)); }
        struct IntExpression77 : IIntExpression { public long Get(int a, int b) => (long)(a > 0 ? (b != 0 ? 0 : 1) : 2); }
        struct IntExpression78 : IIntExpression { public long Get(int a, int b) => (long)(a > 0 ? (b > 5 ? 1 : 0) : a - 1); }
        struct IntExpression79 : IIntExpression { public long Get(int a, int b) => (long)((a > 0 ? (b > 5 ? 1 : 0) : a) * 3); }
        struct IntExpression80 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)(ushort)a / 3); }
        struct IntExpression81 : IIntExpression { public long Get(int a, int b) => (long)((sbyte)(byte)a / 3); }
        struct IntExpression82 : IIntExpression { public long Get(int a, int b) => (long)((long)(uint)(sbyte)(ushort)a); }
        struct IntExpression83 : IIntExpression { public long Get(int a, int b) => (long)((long)(int)(uint)(long)a); }
        struct IntExpression84 : IIntExpression { public long Get(int a, int b) => (long)((AlwaysTrue ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6); }
        struct IntExpression85 : IIntExpression { public long Get(int a, int b) => (long)((AlwaysTrue ? 1 : 0) > (a & 1) ? 5 : 6); }
        struct IntExpression86 : IIntExpression { public long Get(int a, int b) => (long)(Math.Abs((short)(a | 1))); }
        struct IntExpression87 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((byte)a, (byte)b)); }
        struct IntExpression88 : IIntExpression { public long Get(int a, int b) => (long)(Math.Max((ushort)a, (ushort)b) / 3); }
        struct IntExpression89 : IIntExpression { public long Get(int a, int b) => (long)(int.Log2(a & int.MaxValue | 1)); }
        struct IntExpression90 : IIntExpression { public long Get(int a, int b) => (long)(long.Log2((long)a * b & long.MaxValue | 1)); }
        struct IntExpression91 : IIntExpression { public long Get(int a, int b) => (long)(short.Log2((short)(a & 0x7FFF | 1))); }
        struct IntExpression92 : IIntExpression { public long Get(int a, int b) => (long)(sbyte.Log2((sbyte)(a & 0x7F | 1))); }
        struct IntExpression93 : IIntExpression { public long Get(int a, int b) => (long)(int.IsPow2(a) ? 5 : 6); }
        struct IntExpression94 : IIntExpression { public long Get(int a, int b) => (long)(int.LeadingZeroCount(a)); }
        struct IntExpression95 : IIntExpression { public long Get(int a, int b) => (long)(int.PopCount(a)); }
        struct IntExpression96 : IIntExpression { public long Get(int a, int b) => (long)(int.RotateLeft(a, b & 31)); }
        struct IntExpression97 : IIntExpression { public long Get(int a, int b) => (long)(int.DivRem(a, 7).Remainder); }
        struct IntExpression98 : IIntExpression { public long Get(int a, int b) => (long)(Math.BigMul(a, b)); }
        struct IntExpression99 : IIntExpression { public long Get(int a, int b) => (long)(int.MaxMagnitude(a, b)); }
        struct IntExpression100 : IIntExpression { public long Get(int a, int b) => (long)(long.Clamp(a, -5L, 100L)); }
        struct IntExpression101 : IIntExpression { public long Get(int a, int b) => (long)(((a < 0) ^ (b < 0)) ? 5 : 6); }
        struct IntExpression102 : IIntExpression { public long Get(int a, int b) => (long)(((a < 0) | (b > 3)) ? 5 : 6); }
        struct IntExpression103 : IIntExpression { public long Get(int a, int b) => (long)(((a < 0) & (b > 3)) ? 5 : 6); }
        struct IntExpression104 : IIntExpression { public long Get(int a, int b) => (long)(!((a < 0) ^ (b > 3)) & (a != b) ? 5 : 6); }
        struct IntExpression105 : IIntExpression { public long Get(int a, int b) => (long)((a < 0 ? 1 : 0) ^ (b < 0 ? 1 : 0)); }
        struct IntExpression106 : IIntExpression { public long Get(int a, int b) => (long)((a < 0 ? 1 : 0) | (b > 3 ? 1 : 0)); }
        struct IntExpression107 : IIntExpression { public long Get(int a, int b) => (long)((a < 0 ? 1 : 0) & (b > 3 ? 1 : 0)); }
        struct IntExpression108 : IIntExpression { public long Get(int a, int b) => (long)((long)Math.Max((ulong)(long)a, (ulong)(long)b)); }
        struct IntExpression109 : IIntExpression { public long Get(int a, int b) => (long)((long)Math.Min((ulong)(long)a, (ulong)(uint)b)); }
        struct IntExpression110 : IIntExpression { public long Get(int a, int b) => (long)((long)Math.Clamp((ulong)(long)a, 3UL, 1UL << 63)); }
        struct IntExpression111 : IIntExpression { public long Get(int a, int b) => (long)((long)((ulong)(long)a / 7UL)); }
        struct IntExpression112 : IIntExpression { public long Get(int a, int b) => (long)((long)((ulong)(long)a % 7UL)); }
        struct IntExpression113 : IIntExpression { public long Get(int a, int b) => (long)((long)((ulong)(long)a * (ulong)(uint)b)); }
        struct IntExpression114 : IIntExpression { public long Get(int a, int b) => (long)((long)((ulong)(long)a >> (b & 63))); }
        struct IntExpression115 : IIntExpression { public long Get(int a, int b) => (long)((long)a >> (b & 63)); }
        struct IntExpression116 : IIntExpression { public long Get(int a, int b) => (long)((long)a << (b & 63)); }
        struct IntExpression117 : IIntExpression { public long Get(int a, int b) => (long)((ulong)(long)a >= (ulong)(long)b ? 5 : 6); }
        struct IntExpression118 : IIntExpression { public long Get(int a, int b) => (long)((long)a * 3 <= (long)b * 5 ? 5 : 6); }
        struct IntExpression119 : IIntExpression { public long Get(int a, int b) => (long)(b != 0 ? (long)a * 1000003 / b : 7); }
        struct IntExpression120 : IIntExpression { public long Get(int a, int b) => (long)(b != 0 ? (long)a * 1000003 % b : 7); }
        struct IntExpression121 : IIntExpression { public long Get(int a, int b) => (long)(Math.Min((long)a, b) - Math.Max((long)a, b)); }
        struct IntExpression122 : IIntExpression { public long Get(int a, int b) => (long)(((long)a ^ (long)b << 7) | ((long)b & ~(long)a)); }
        struct IntExpression123 : IIntExpression { public long Get(int a, int b) => (long)((double)a < b ? 5 : 6); }
        struct IntExpression124 : IIntExpression { public long Get(int a, int b) => (long)((long)((double)a * 3.0 - b)); }
        struct IntExpression125 : IIntExpression { public long Get(int a, int b) => (long)((int)Math.Max((double)a, (double)b)); }
        struct FloatExpression0 : IFloatExpression { public float Get(float x, float y) => 1f < x ? 5 : 6; }
        struct FloatExpression1 : IFloatExpression { public float Get(float x, float y) => !(1f >= x) ? 5 : 6; }
        struct FloatExpression2 : IFloatExpression { public float Get(float x, float y) => !(x < y) ? 5 : 6; }
        struct FloatExpression3 : IFloatExpression { public float Get(float x, float y) => x != y ? 5 : 6; }
        struct FloatExpression4 : IFloatExpression { public float Get(float x, float y) => x + 0f; }
        struct FloatExpression5 : IFloatExpression { public float Get(float x, float y) => x - 0f; }
        struct FloatExpression6 : IFloatExpression { public float Get(float x, float y) => 0f - x; }
        struct FloatExpression7 : IFloatExpression { public float Get(float x, float y) => x + -0f; }
        struct FloatExpression8 : IFloatExpression { public float Get(float x, float y) => x - -0f; }
        struct FloatExpression9 : IFloatExpression { public float Get(float x, float y) => -x; }
        struct FloatExpression10 : IFloatExpression { public float Get(float x, float y) => x * 1f; }
        struct FloatExpression11 : IFloatExpression { public float Get(float x, float y) => x * 0f; }
        struct FloatExpression12 : IFloatExpression { public float Get(float x, float y) => x / 1f; }
        struct FloatExpression13 : IFloatExpression { public float Get(float x, float y) => x / -1f; }
        struct FloatExpression14 : IFloatExpression { public float Get(float x, float y) => (x * 3f) * 7f; }
        struct FloatExpression15 : IFloatExpression { public float Get(float x, float y) => (x + 3f) + 7f; }
        struct FloatExpression16 : IFloatExpression { public float Get(float x, float y) => (x - 3f) + 7f; }
        struct FloatExpression17 : IFloatExpression { public float Get(float x, float y) => MathF.Max(x, y); }
        struct FloatExpression18 : IFloatExpression { public float Get(float x, float y) => MathF.Min(x, y); }
        struct FloatExpression19 : IFloatExpression { public float Get(float x, float y) => Math.Max(x, y); }
        struct FloatExpression20 : IFloatExpression { public float Get(float x, float y) => float.Min(x, y); }
        struct FloatExpression21 : IFloatExpression { public float Get(float x, float y) => float.Clamp(x, y, y + 1f); }
        struct FloatExpression22 : IFloatExpression { public float Get(float x, float y) => Math.Clamp(x, -1f, 2f); }
        struct FloatExpression23 : IFloatExpression { public float Get(float x, float y) => float.Clamp(x, -1f, 2f); }
        struct FloatExpression24 : IFloatExpression { public float Get(float x, float y) => MathF.Abs(x); }
        struct FloatExpression25 : IFloatExpression { public float Get(float x, float y) => MathF.CopySign(x, y); }
        struct FloatExpression26 : IFloatExpression { public float Get(float x, float y) => MathF.Truncate(x); }
        struct FloatExpression27 : IFloatExpression { public float Get(float x, float y) => float.Truncate(x); }
        struct FloatExpression28 : IFloatExpression { public float Get(float x, float y) => MathF.Floor(x); }
        struct FloatExpression29 : IFloatExpression { public float Get(float x, float y) => MathF.Ceiling(x); }
        struct FloatExpression30 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x); }
        struct FloatExpression31 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x, MidpointRounding.AwayFromZero); }
        struct FloatExpression32 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x, MidpointRounding.ToZero); }
        struct FloatExpression33 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x, MidpointRounding.ToPositiveInfinity); }
        struct FloatExpression34 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x, 2); }
        struct FloatExpression35 : IFloatExpression { public float Get(float x, float y) => MathF.IEEERemainder(x, y); }
        struct FloatExpression36 : IFloatExpression { public float Get(float x, float y) => x % y; }
        struct FloatExpression37 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(x) ? 5 : 6; }
        struct FloatExpression38 : IFloatExpression { public float Get(float x, float y) => float.IsInfinity(x) ? 5 : 6; }
        struct FloatExpression39 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(x) ? 0 : MathF.Sign(x); }
        struct FloatExpression40 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6; }
        struct FloatExpression41 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(x) ? 0 : float.Sign(x); }
        struct FloatExpression42 : IFloatExpression { public float Get(float x, float y) => float.MaxNumber(x, y); }
        struct FloatExpression43 : IFloatExpression { public float Get(float x, float y) => float.MinNumber(x, y); }
        struct FloatExpression44 : IFloatExpression { public float Get(float x, float y) => float.CopySign(x, y); }
        struct FloatExpression45 : IFloatExpression { public float Get(float x, float y) => float.Floor(x); }
        struct FloatExpression46 : IFloatExpression { public float Get(float x, float y) => float.Ceiling(x); }
        struct FloatExpression47 : IFloatExpression { public float Get(float x, float y) => float.Round(x); }
        struct FloatExpression48 : IFloatExpression { public float Get(float x, float y) => float.IsNegative(x) ? 5 : 6; }
        struct FloatExpression49 : IFloatExpression { public float Get(float x, float y) => float.IsInteger(x) ? 5 : 6; }
        struct FloatExpression50 : IFloatExpression { public float Get(float x, float y) => float.IsEvenInteger(x) ? 5 : 6; }
        struct FloatExpression51 : IFloatExpression { public float Get(float x, float y) => float.IsFinite(x) ? 5 : 6; }
        struct FloatExpression52 : IFloatExpression { public float Get(float x, float y) => MathF.BitIncrement(x); }
        struct FloatExpression53 : IFloatExpression { public float Get(float x, float y) => MathF.BitDecrement(x); }
        struct FloatExpression54 : IFloatExpression { public float Get(float x, float y) => MathF.MaxMagnitude(x, y); }
        struct FloatExpression55 : IFloatExpression { public float Get(float x, float y) => MathF.ScaleB(x, 3); }
        struct FloatExpression56 : IFloatExpression { public float Get(float x, float y) => MathF.Sqrt(x); }
        struct FloatExpression57 : IFloatExpression { public float Get(float x, float y) => (x > y ? 1 : 0) * 0.5f; }
        struct FloatExpression58 : IFloatExpression { public float Get(float x, float y) => x > 0f ? (y > 0f ? 1 : 0) : x; }
        struct FloatExpression59 : IFloatExpression { public float Get(float x, float y) => MathF.Round(x * 1000f, 2); }
        struct FloatExpression60 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6; }
        struct FloatExpression61 : IFloatExpression { public float Get(float x, float y) => float.IsNaN(MathF.Log(x, 0f)) ? 5 : 6; }
        struct FloatExpression62 : IFloatExpression { public float Get(float x, float y) => MathF.Abs(x) > 1e-10f && MathF.Abs(x) < 1e10f && MathF.Abs(MathF.ReciprocalEstimate(x) * x - 1f) > 0.01f ? 5 : 6; }
        struct FloatExpression63 : IFloatExpression { public float Get(float x, float y) => BitConverter.SingleToUInt32Bits(x) >> 3; }
        struct FloatExpression64 : IFloatExpression { public float Get(float x, float y) => System.Runtime.CompilerServices.Unsafe.BitCast<float, int>(x) >> 3; }
        struct FloatExpression65 : IFloatExpression { public float Get(float x, float y) => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(y) ^ 1u) > y ? 5 : 6; }
        struct FloatExpression66 : IFloatExpression { public float Get(float x, float y) => x > 1e-10f && x < 1e10f && MathF.Abs(MathF.ReciprocalSqrtEstimate(x) * MathF.Sqrt(x) - 1f) > 0.01f ? 5 : 6; }
        struct FloatExpression67 : IFloatExpression { public float Get(float x, float y) => x > y ? x : y; }
        struct FloatExpression68 : IFloatExpression { public float Get(float x, float y) => x < y ? x : y; }
        struct FloatExpression69 : IFloatExpression { public float Get(float x, float y) => (float)((double)x + y); }
        struct FloatExpression70 : IFloatExpression { public float Get(float x, float y) => (float)((double)x - y); }
        struct FloatExpression71 : IFloatExpression { public float Get(float x, float y) => (float)((double)x * y); }
        struct FloatExpression72 : IFloatExpression { public float Get(float x, float y) => y != 0f ? (float)((double)x / y) : 7f; }
        struct FloatExpression73 : IFloatExpression { public float Get(float x, float y) => (double)x < y ? 5 : 6; }
        struct FloatExpression74 : IFloatExpression { public float Get(float x, float y) => !((double)x >= y) ? 5 : 6; }
        struct FloatExpression75 : IFloatExpression { public float Get(float x, float y) => (double)x == y ? 5 : 6; }
        struct FloatExpression76 : IFloatExpression { public float Get(float x, float y) => (double)x != y ? 5 : 6; }
        struct FloatExpression77 : IFloatExpression { public float Get(float x, float y) => (float)Math.Abs((double)x); }
        struct FloatExpression78 : IFloatExpression { public float Get(float x, float y) => (float)Math.Sqrt(Math.Abs((double)x)); }
        struct FloatExpression79 : IFloatExpression { public float Get(float x, float y) => (float)-(double)x; }
        struct FloatExpression80 : IFloatExpression { public float Get(float x, float y) => x > y ^ x > 1f ? 5 : 6; }
        struct FloatExpression81 : IFloatExpression { public float Get(float x, float y) => (float)(global::ILGPU.Half)((double)x * 0.1); }
        struct FloatExpression82 : IFloatExpression { public float Get(float x, float y) => (float)(global::ILGPU.Half)x; }

        static void IntExpressionKernel<T>(Index1D i, ArrayView<int> values, ArrayView<long> result) where T : struct, IIntExpression =>
            result[i] = default(T).Get(values[i / (int)values.Length], values[i % (int)values.Length]);

        static void FloatExpressionKernel<T>(Index1D i, ArrayView<float> values, ArrayView<float> result) where T : struct, IFloatExpression =>
            result[i] = default(T).Get(values[i / (int)values.Length], values[i % (int)values.Length]);

        // The same in a method that stays a function of its own: the shader generators write those with other code than the kernel's body
        [MethodImpl(MethodImplOptions.NoInlining)] static long IntExpressionFunction<T>(int a, int b) where T : struct, IIntExpression => default(T).Get(a, b);
        [MethodImpl(MethodImplOptions.NoInlining)] static float FloatExpressionFunction<T>(float x, float y) where T : struct, IFloatExpression => default(T).Get(x, y);

        static void IntExpressionFunctionKernel<T>(Index1D i, ArrayView<int> values, ArrayView<long> result) where T : struct, IIntExpression =>
            result[i] = IntExpressionFunction<T>(values[i / (int)values.Length], values[i % (int)values.Length]);

        static void FloatExpressionFunctionKernel<T>(Index1D i, ArrayView<float> values, ArrayView<float> result) where T : struct, IFloatExpression =>
            result[i] = FloatExpressionFunction<T>(values[i / (int)values.Length], values[i % (int)values.Length]);

        static readonly int[] IntOperands = { 0, 1, -1, 2, 3, 5, 100, 127, 128, 193, 200, 255, 256, -128, -129, 32767, 32768, 65535, 65536, -32768, 123456789, int.MaxValue, int.MinValue, int.MinValue + 1 };
        static readonly float[] FloatOperands = { 0f, -0f, 1f, -1f, 2f, 0.5f, -0.5f, 1.5f, 2.5f, -2.5f, 0.125f, -0.001f, 0.3f, -7.7f, 1234.565f, 8388607.5f, 1e7f + 1f, 12345678f, 3e9f, -1e20f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };

        static async Task<string> IntExpressionCheck<T>(Accelerator accelerator, string text, bool function = false) where T : struct, IIntExpression
        {
            int n = IntOperands.Length;
            try
            {
                using var values = accelerator.Allocate1D(IntOperands);
                using var result = accelerator.Allocate1D<long>(n * n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(function ? IntExpressionFunctionKernel<T> : IntExpressionKernel<T>)(n * n, values.View, result.View);
                await accelerator.SynchronizeAsync();
                var got = await result.CopyToHostAsync<long>();
                int wrong = 0; string first = "";
                for (int i = 0; i < got.Length; i++)
                {
                    int a = IntOperands[i / n], b = IntOperands[i % n]; long want = default(T).Get(a, b);
                    if (got[i] != want && wrong++ == 0) first = $"a = {a}, b = {b} gives {got[i]}, .NET {want}";
                }
                return wrong == 0 ? "" : $"[{text}]: {wrong} of {got.Length} wrong, {first}\n";
            }
            catch (Exception e) when (e is not UnsupportedTestException) { return $"[{text}]: {e.GetType().Name} {(e.InnerException ?? e).Message}\n"; }
        }

        static async Task<string> FloatExpressionCheck<T>(Accelerator accelerator, string text, bool function = false) where T : struct, IFloatExpression
        {
            int n = FloatOperands.Length;
            if (text.Contains("MathF.Log(") && accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL) return "";     // no promise of a NaN there
            if (text.Contains("^ 1u) > y") && accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL) return "";     // the smallest numbers may be read as 0 there
            try
            {
                using var values = accelerator.Allocate1D(FloatOperands);
                using var result = accelerator.Allocate1D<float>(n * n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(function ? FloatExpressionFunctionKernel<T> : FloatExpressionKernel<T>)(n * n, values.View, result.View);
                await accelerator.SynchronizeAsync();
                var got = await result.CopyToHostAsync<float>();
                int wrong = 0; string first = ""; bool shader = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL;
                for (int i = 0; i < got.Length; i++)
                {
                    float x = FloatOperands[i / n], y = FloatOperands[i % n], want = default(T).Get(x, y);
                    bool same = float.IsNaN(want) ? float.IsNaN(got[i]) : BitConverter.SingleToInt32Bits(got[i]) == BitConverter.SingleToInt32Bits(want);
                    // a shader may leave out the sign of zero, NaN and infinity, and may regroup additions and multiplications
                    // Min, Max and Clamp of CUDA and OpenCL give the other number for a NaN, and OpenCL either of two zeros (Docs/kernels.md)
                    if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL && (text.Contains("Min(") || text.Contains("Max(") || text.Contains("Clamp(")))
                        same |= float.IsNaN(x) || float.IsNaN(y) || (want == 0f && got[i] == 0f);
                    if (shader) same = float.IsSubnormal(want) || x - x != 0f || y - y != 0f || want - want != 0f || MathF.Abs(got[i] - want) <= 2e-7f * MathF.Abs(want);
                    if (!same && wrong++ == 0) first = $"x = {x:R}, y = {y:R} gives {got[i]:R}, .NET {want:R}";
                }
                return wrong == 0 ? "" : $"[{text}]: {wrong} of {got.Length} wrong, {first}\n";
            }
            catch (Exception e) when (e is not UnsupportedTestException) { return $"[{text}]: {e.GetType().Name} {(e.InnerException ?? e).Message}\n"; }
        }

        [TestMethod]
        public async Task Expressions_Integers_LikeDotNet() => await RunTest(async accelerator =>
        {
            string wrong = "";
            wrong += await IntExpressionCheck<IntExpression0>(accelerator, "(sbyte)(ushort)a / 3");
            wrong += await IntExpressionCheck<IntExpression1>(accelerator, "(sbyte)(byte)a");
            wrong += await IntExpressionCheck<IntExpression2>(accelerator, "(short)(ushort)a * 2");
            wrong += await IntExpressionCheck<IntExpression3>(accelerator, "(long)(uint)(sbyte)a");
            wrong += await IntExpressionCheck<IntExpression4>(accelerator, "(long)(int)(uint)(long)a");
            wrong += await IntExpressionCheck<IntExpression5>(accelerator, "(long)(ulong)(ushort)(short)a");
            wrong += await IntExpressionCheck<IntExpression6>(accelerator, "(int)(char)(sbyte)a");
            wrong += await IntExpressionCheck<IntExpression7>(accelerator, "ReturnsByte(a)");
            wrong += await IntExpressionCheck<IntExpression8>(accelerator, "ReturnsSByte(a)");
            wrong += await IntExpressionCheck<IntExpression9>(accelerator, "ReturnsUShort(a)");
            wrong += await IntExpressionCheck<IntExpression10>(accelerator, "ReturnsChar(a)");
            wrong += await IntExpressionCheck<IntExpression11>(accelerator, "(long)ReturnsUInt(a)");
            wrong += await IntExpressionCheck<IntExpression12>(accelerator, "((a > b ? 1 : 0) < 2) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression13>(accelerator, "((a > b ? 1 : 0) <= (b > 0 ? 1 : 0)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression14>(accelerator, "((a > b ? 1 : 0) + 1 > (b & 1)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression15>(accelerator, "((AlwaysTrue ? 1 : 0) < 1) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression16>(accelerator, "((AlwaysTrue ? 1 : 0) >= (a & 1)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression17>(accelerator, "((a < 0) == (b < 0)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression18>(accelerator, "((a < 0) ^ AlwaysTrue) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression19>(accelerator, "Math.Min((byte)a, (byte)b)");
            wrong += await IntExpressionCheck<IntExpression20>(accelerator, "Math.Max((ushort)a, (ushort)b)");
            wrong += await IntExpressionCheck<IntExpression21>(accelerator, "Math.Clamp((byte)a, (byte)3, (byte)200)");
            wrong += await IntExpressionCheck<IntExpression22>(accelerator, "(sbyte)Math.Min((byte)a, (byte)b)");
            wrong += await IntExpressionCheck<IntExpression23>(accelerator, "(short)Math.Max((ushort)a, (ushort)b)");
            wrong += await IntExpressionCheck<IntExpression24>(accelerator, "Math.Min((sbyte)a, (sbyte)b)");
            wrong += await IntExpressionCheck<IntExpression25>(accelerator, "Math.Max((uint)a, (uint)b)");
            wrong += await IntExpressionCheck<IntExpression26>(accelerator, "Math.Min((uint)a, (uint)b)");
            wrong += await IntExpressionCheck<IntExpression27>(accelerator, "Math.Max((uint)a, 2147483648u) / 3u");
            wrong += await IntExpressionCheck<IntExpression28>(accelerator, "Math.Min((ulong)(uint)a, (ulong)(long)b) > 7UL ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression29>(accelerator, "int.Clamp(a, -5, 100)");
            wrong += await IntExpressionCheck<IntExpression30>(accelerator, "int.CopySign(a == int.MinValue ? 1 : a, b)");
            wrong += await IntExpressionCheck<IntExpression31>(accelerator, "long.CopySign(a, b)");
            wrong += await IntExpressionCheck<IntExpression32>(accelerator, "a != int.MinValue ? a / -1 : 0");
            wrong += await IntExpressionCheck<IntExpression33>(accelerator, "a != int.MinValue ? a % -1 : 1");
            wrong += await IntExpressionCheck<IntExpression34>(accelerator, "b != 0 && a != int.MinValue ? a / b : 7");
            wrong += await IntExpressionCheck<IntExpression35>(accelerator, "b != 0 && a != int.MinValue ? a % b : 7");
            wrong += await IntExpressionCheck<IntExpression36>(accelerator, "b != 0 ? (uint)a / (uint)b : 7");
            wrong += await IntExpressionCheck<IntExpression37>(accelerator, "(uint)a / 3u");
            wrong += await IntExpressionCheck<IntExpression38>(accelerator, "(long)((uint)a >> 1)");
            wrong += await IntExpressionCheck<IntExpression39>(accelerator, "(uint)a >> (b & 31)");
            wrong += await IntExpressionCheck<IntExpression40>(accelerator, "a >> (b & 31)");
            wrong += await IntExpressionCheck<IntExpression41>(accelerator, "(sbyte)a >> 1");
            wrong += await IntExpressionCheck<IntExpression42>(accelerator, "(byte)a >>> 1");
            wrong += await IntExpressionCheck<IntExpression43>(accelerator, "(byte)(a + b) == (byte)a ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression44>(accelerator, "(ushort)(a * b) > (ushort)a ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression45>(accelerator, "((long)a * b) >> 32");
            wrong += await IntExpressionCheck<IntExpression46>(accelerator, "(ulong)(uint)a < (ulong)(long)b ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression47>(accelerator, "(uint)a < b ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression48>(accelerator, "a == int.MinValue ? 0 : Math.Abs(a)");
            wrong += await IntExpressionCheck<IntExpression49>(accelerator, "(sbyte)a == sbyte.MinValue ? 0 : Math.Abs((sbyte)a)");
            wrong += await IntExpressionCheck<IntExpression50>(accelerator, "Math.Sign(a)");
            wrong += await IntExpressionCheck<IntExpression51>(accelerator, "System.Numerics.BitOperations.LeadingZeroCount((uint)a)");
            wrong += await IntExpressionCheck<IntExpression52>(accelerator, "System.Numerics.BitOperations.TrailingZeroCount((uint)a)");
            wrong += await IntExpressionCheck<IntExpression53>(accelerator, "System.Numerics.BitOperations.PopCount((uint)a)");
            wrong += await IntExpressionCheck<IntExpression54>(accelerator, "System.Numerics.BitOperations.Log2((uint)a)");
            wrong += await IntExpressionCheck<IntExpression55>(accelerator, "System.Numerics.BitOperations.Log2((ulong)(long)b)");
            wrong += await IntExpressionCheck<IntExpression56>(accelerator, "System.Numerics.BitOperations.RoundUpToPowerOf2((uint)a)");
            wrong += await IntExpressionCheck<IntExpression57>(accelerator, "(long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)(long)a)");
            wrong += await IntExpressionCheck<IntExpression58>(accelerator, "System.Runtime.CompilerServices.Unsafe.BitCast<int, uint>(a) >> 3");
            wrong += await IntExpressionCheck<IntExpression59>(accelerator, "System.Runtime.CompilerServices.Unsafe.SizeOf<long>() * b");
            wrong += await IntExpressionCheck<IntExpression60>(accelerator, "a + 1 > a ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression61>(accelerator, "a - b < a ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression62>(accelerator, "a * 2 / 2");
            wrong += await IntExpressionCheck<IntExpression63>(accelerator, "-a < 0 ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression64>(accelerator, "Math.Min((sbyte)a, (sbyte)50)");
            wrong += await IntExpressionCheck<IntExpression65>(accelerator, "Math.Max((short)a, (short)-300)");
            wrong += await IntExpressionCheck<IntExpression66>(accelerator, "System.Numerics.BitOperations.RotateLeft((uint)a, b & 31)");
            wrong += await IntExpressionCheck<IntExpression67>(accelerator, "unchecked((byte)(sbyte)a + (sbyte)(byte)b)");
            wrong += await IntExpressionCheck<IntExpression68>(accelerator, "~(ushort)a");
            wrong += await IntExpressionCheck<IntExpression69>(accelerator, "-(byte)a");
            wrong += await IntExpressionCheck<IntExpression70>(accelerator, "(long)new CharField { C = (char)a, D = (char)b }.D");
            wrong += await IntExpressionCheck<IntExpression71>(accelerator, "(a > b ? 1 : 0) == (b & 3) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression72>(accelerator, "(a > b ? 1 : 0) * 3 < a ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression73>(accelerator, "(a > b ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression74>(accelerator, "(AlwaysTrue ? 1 : 0) == (a & 3) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression75>(accelerator, "short.CopySign((short)a == short.MinValue ? (short)1 : (short)a, (short)b)");
            wrong += await IntExpressionCheck<IntExpression76>(accelerator, "int.Sign(a)");
            wrong += await IntExpressionCheck<IntExpression77>(accelerator, "a > 0 ? (b != 0 ? 0 : 1) : 2");
            wrong += await IntExpressionCheck<IntExpression78>(accelerator, "a > 0 ? (b > 5 ? 1 : 0) : a - 1");
            wrong += await IntExpressionCheck<IntExpression79>(accelerator, "(a > 0 ? (b > 5 ? 1 : 0) : a) * 3");
            wrong += await IntExpressionCheck<IntExpression80>(accelerator, "(sbyte)(ushort)a / 3");
            wrong += await IntExpressionCheck<IntExpression81>(accelerator, "(sbyte)(byte)a / 3");
            wrong += await IntExpressionCheck<IntExpression82>(accelerator, "(long)(uint)(sbyte)(ushort)a");
            wrong += await IntExpressionCheck<IntExpression83>(accelerator, "(long)(int)(uint)(long)a");
            wrong += await IntExpressionCheck<IntExpression84>(accelerator, "(AlwaysTrue ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression85>(accelerator, "(AlwaysTrue ? 1 : 0) > (a & 1) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression86>(accelerator, "Math.Abs((short)(a | 1))");
            wrong += await IntExpressionCheck<IntExpression87>(accelerator, "Math.Min((byte)a, (byte)b)");
            wrong += await IntExpressionCheck<IntExpression88>(accelerator, "Math.Max((ushort)a, (ushort)b) / 3");
            wrong += await IntExpressionCheck<IntExpression89>(accelerator, "int.Log2(a & int.MaxValue | 1)");
            wrong += await IntExpressionCheck<IntExpression90>(accelerator, "long.Log2((long)a * b & long.MaxValue | 1)");
            wrong += await IntExpressionCheck<IntExpression91>(accelerator, "short.Log2((short)(a & 0x7FFF | 1))");
            wrong += await IntExpressionCheck<IntExpression92>(accelerator, "sbyte.Log2((sbyte)(a & 0x7F | 1))");
            wrong += await IntExpressionCheck<IntExpression93>(accelerator, "int.IsPow2(a) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression94>(accelerator, "int.LeadingZeroCount(a)");
            wrong += await IntExpressionCheck<IntExpression95>(accelerator, "int.PopCount(a)");
            wrong += await IntExpressionCheck<IntExpression96>(accelerator, "int.RotateLeft(a, b & 31)");
            wrong += await IntExpressionCheck<IntExpression97>(accelerator, "int.DivRem(a, 7).Remainder");
            wrong += await IntExpressionCheck<IntExpression98>(accelerator, "Math.BigMul(a, b)");
            wrong += await IntExpressionCheck<IntExpression99>(accelerator, "int.MaxMagnitude(a, b)");
            wrong += await IntExpressionCheck<IntExpression100>(accelerator, "long.Clamp(a, -5L, 100L)");
            wrong += await IntExpressionCheck<IntExpression101>(accelerator, "((a < 0) ^ (b < 0)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression102>(accelerator, "((a < 0) | (b > 3)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression103>(accelerator, "((a < 0) & (b > 3)) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression104>(accelerator, "!((a < 0) ^ (b > 3)) & (a != b) ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression105>(accelerator, "(a < 0 ? 1 : 0) ^ (b < 0 ? 1 : 0)");
            wrong += await IntExpressionCheck<IntExpression106>(accelerator, "(a < 0 ? 1 : 0) | (b > 3 ? 1 : 0)");
            wrong += await IntExpressionCheck<IntExpression107>(accelerator, "(a < 0 ? 1 : 0) & (b > 3 ? 1 : 0)");
            wrong += await IntExpressionCheck<IntExpression108>(accelerator, "(long)Math.Max((ulong)(long)a, (ulong)(long)b)");
            wrong += await IntExpressionCheck<IntExpression109>(accelerator, "(long)Math.Min((ulong)(long)a, (ulong)(uint)b)");
            wrong += await IntExpressionCheck<IntExpression110>(accelerator, "(long)Math.Clamp((ulong)(long)a, 3UL, 1UL << 63)");
            wrong += await IntExpressionCheck<IntExpression111>(accelerator, "(long)((ulong)(long)a / 7UL)");
            wrong += await IntExpressionCheck<IntExpression112>(accelerator, "(long)((ulong)(long)a % 7UL)");
            wrong += await IntExpressionCheck<IntExpression113>(accelerator, "(long)((ulong)(long)a * (ulong)(uint)b)");
            wrong += await IntExpressionCheck<IntExpression114>(accelerator, "(long)((ulong)(long)a >> (b & 63))");
            wrong += await IntExpressionCheck<IntExpression115>(accelerator, "(long)a >> (b & 63)");
            wrong += await IntExpressionCheck<IntExpression116>(accelerator, "(long)a << (b & 63)");
            wrong += await IntExpressionCheck<IntExpression117>(accelerator, "(ulong)(long)a >= (ulong)(long)b ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression118>(accelerator, "(long)a * 3 <= (long)b * 5 ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression119>(accelerator, "b != 0 ? (long)a * 1000003 / b : 7");
            wrong += await IntExpressionCheck<IntExpression120>(accelerator, "b != 0 ? (long)a * 1000003 % b : 7");
            wrong += await IntExpressionCheck<IntExpression121>(accelerator, "Math.Min((long)a, b) - Math.Max((long)a, b)");
            wrong += await IntExpressionCheck<IntExpression122>(accelerator, "((long)a ^ (long)b << 7) | ((long)b & ~(long)a)");
            wrong += await IntExpressionCheck<IntExpression123>(accelerator, "(double)a < b ? 5 : 6");
            wrong += await IntExpressionCheck<IntExpression124>(accelerator, "(long)((double)a * 3.0 - b)");
            wrong += await IntExpressionCheck<IntExpression125>(accelerator, "(int)Math.Max((double)a, (double)b)");
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Expressions_Integers_InFunctions_LikeDotNet() => await RunTest(async accelerator =>
        {
            string wrong = "";
            wrong += await IntExpressionCheck<IntExpression0>(accelerator, "(sbyte)(ushort)a / 3", true);
            wrong += await IntExpressionCheck<IntExpression1>(accelerator, "(sbyte)(byte)a", true);
            wrong += await IntExpressionCheck<IntExpression2>(accelerator, "(short)(ushort)a * 2", true);
            wrong += await IntExpressionCheck<IntExpression3>(accelerator, "(long)(uint)(sbyte)a", true);
            wrong += await IntExpressionCheck<IntExpression4>(accelerator, "(long)(int)(uint)(long)a", true);
            wrong += await IntExpressionCheck<IntExpression5>(accelerator, "(long)(ulong)(ushort)(short)a", true);
            wrong += await IntExpressionCheck<IntExpression6>(accelerator, "(int)(char)(sbyte)a", true);
            wrong += await IntExpressionCheck<IntExpression7>(accelerator, "ReturnsByte(a)", true);
            wrong += await IntExpressionCheck<IntExpression8>(accelerator, "ReturnsSByte(a)", true);
            wrong += await IntExpressionCheck<IntExpression9>(accelerator, "ReturnsUShort(a)", true);
            wrong += await IntExpressionCheck<IntExpression10>(accelerator, "ReturnsChar(a)", true);
            wrong += await IntExpressionCheck<IntExpression11>(accelerator, "(long)ReturnsUInt(a)", true);
            wrong += await IntExpressionCheck<IntExpression12>(accelerator, "((a > b ? 1 : 0) < 2) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression13>(accelerator, "((a > b ? 1 : 0) <= (b > 0 ? 1 : 0)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression14>(accelerator, "((a > b ? 1 : 0) + 1 > (b & 1)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression15>(accelerator, "((AlwaysTrue ? 1 : 0) < 1) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression16>(accelerator, "((AlwaysTrue ? 1 : 0) >= (a & 1)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression17>(accelerator, "((a < 0) == (b < 0)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression18>(accelerator, "((a < 0) ^ AlwaysTrue) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression19>(accelerator, "Math.Min((byte)a, (byte)b)", true);
            wrong += await IntExpressionCheck<IntExpression20>(accelerator, "Math.Max((ushort)a, (ushort)b)", true);
            wrong += await IntExpressionCheck<IntExpression21>(accelerator, "Math.Clamp((byte)a, (byte)3, (byte)200)", true);
            wrong += await IntExpressionCheck<IntExpression22>(accelerator, "(sbyte)Math.Min((byte)a, (byte)b)", true);
            wrong += await IntExpressionCheck<IntExpression23>(accelerator, "(short)Math.Max((ushort)a, (ushort)b)", true);
            wrong += await IntExpressionCheck<IntExpression24>(accelerator, "Math.Min((sbyte)a, (sbyte)b)", true);
            wrong += await IntExpressionCheck<IntExpression25>(accelerator, "Math.Max((uint)a, (uint)b)", true);
            wrong += await IntExpressionCheck<IntExpression26>(accelerator, "Math.Min((uint)a, (uint)b)", true);
            wrong += await IntExpressionCheck<IntExpression27>(accelerator, "Math.Max((uint)a, 2147483648u) / 3u", true);
            wrong += await IntExpressionCheck<IntExpression28>(accelerator, "Math.Min((ulong)(uint)a, (ulong)(long)b) > 7UL ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression29>(accelerator, "int.Clamp(a, -5, 100)", true);
            wrong += await IntExpressionCheck<IntExpression30>(accelerator, "int.CopySign(a == int.MinValue ? 1 : a, b)", true);
            wrong += await IntExpressionCheck<IntExpression31>(accelerator, "long.CopySign(a, b)", true);
            wrong += await IntExpressionCheck<IntExpression32>(accelerator, "a != int.MinValue ? a / -1 : 0", true);
            wrong += await IntExpressionCheck<IntExpression33>(accelerator, "a != int.MinValue ? a % -1 : 1", true);
            wrong += await IntExpressionCheck<IntExpression34>(accelerator, "b != 0 && a != int.MinValue ? a / b : 7", true);
            wrong += await IntExpressionCheck<IntExpression35>(accelerator, "b != 0 && a != int.MinValue ? a % b : 7", true);
            wrong += await IntExpressionCheck<IntExpression36>(accelerator, "b != 0 ? (uint)a / (uint)b : 7", true);
            wrong += await IntExpressionCheck<IntExpression37>(accelerator, "(uint)a / 3u", true);
            wrong += await IntExpressionCheck<IntExpression38>(accelerator, "(long)((uint)a >> 1)", true);
            wrong += await IntExpressionCheck<IntExpression39>(accelerator, "(uint)a >> (b & 31)", true);
            wrong += await IntExpressionCheck<IntExpression40>(accelerator, "a >> (b & 31)", true);
            wrong += await IntExpressionCheck<IntExpression41>(accelerator, "(sbyte)a >> 1", true);
            wrong += await IntExpressionCheck<IntExpression42>(accelerator, "(byte)a >>> 1", true);
            wrong += await IntExpressionCheck<IntExpression43>(accelerator, "(byte)(a + b) == (byte)a ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression44>(accelerator, "(ushort)(a * b) > (ushort)a ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression45>(accelerator, "((long)a * b) >> 32", true);
            wrong += await IntExpressionCheck<IntExpression46>(accelerator, "(ulong)(uint)a < (ulong)(long)b ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression47>(accelerator, "(uint)a < b ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression48>(accelerator, "a == int.MinValue ? 0 : Math.Abs(a)", true);
            wrong += await IntExpressionCheck<IntExpression49>(accelerator, "(sbyte)a == sbyte.MinValue ? 0 : Math.Abs((sbyte)a)", true);
            wrong += await IntExpressionCheck<IntExpression50>(accelerator, "Math.Sign(a)", true);
            wrong += await IntExpressionCheck<IntExpression51>(accelerator, "System.Numerics.BitOperations.LeadingZeroCount((uint)a)", true);
            wrong += await IntExpressionCheck<IntExpression52>(accelerator, "System.Numerics.BitOperations.TrailingZeroCount((uint)a)", true);
            wrong += await IntExpressionCheck<IntExpression53>(accelerator, "System.Numerics.BitOperations.PopCount((uint)a)", true);
            wrong += await IntExpressionCheck<IntExpression54>(accelerator, "System.Numerics.BitOperations.Log2((uint)a)", true);
            wrong += await IntExpressionCheck<IntExpression55>(accelerator, "System.Numerics.BitOperations.Log2((ulong)(long)b)", true);
            wrong += await IntExpressionCheck<IntExpression56>(accelerator, "System.Numerics.BitOperations.RoundUpToPowerOf2((uint)a)", true);
            wrong += await IntExpressionCheck<IntExpression57>(accelerator, "(long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)(long)a)", true);
            wrong += await IntExpressionCheck<IntExpression58>(accelerator, "System.Runtime.CompilerServices.Unsafe.BitCast<int, uint>(a) >> 3", true);
            wrong += await IntExpressionCheck<IntExpression59>(accelerator, "System.Runtime.CompilerServices.Unsafe.SizeOf<long>() * b", true);
            wrong += await IntExpressionCheck<IntExpression60>(accelerator, "a + 1 > a ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression61>(accelerator, "a - b < a ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression62>(accelerator, "a * 2 / 2", true);
            wrong += await IntExpressionCheck<IntExpression63>(accelerator, "-a < 0 ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression64>(accelerator, "Math.Min((sbyte)a, (sbyte)50)", true);
            wrong += await IntExpressionCheck<IntExpression65>(accelerator, "Math.Max((short)a, (short)-300)", true);
            wrong += await IntExpressionCheck<IntExpression66>(accelerator, "System.Numerics.BitOperations.RotateLeft((uint)a, b & 31)", true);
            wrong += await IntExpressionCheck<IntExpression67>(accelerator, "unchecked((byte)(sbyte)a + (sbyte)(byte)b)", true);
            wrong += await IntExpressionCheck<IntExpression68>(accelerator, "~(ushort)a", true);
            wrong += await IntExpressionCheck<IntExpression69>(accelerator, "-(byte)a", true);
            wrong += await IntExpressionCheck<IntExpression70>(accelerator, "(long)new CharField { C = (char)a, D = (char)b }.D", true);
            wrong += await IntExpressionCheck<IntExpression71>(accelerator, "(a > b ? 1 : 0) == (b & 3) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression72>(accelerator, "(a > b ? 1 : 0) * 3 < a ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression73>(accelerator, "(a > b ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression74>(accelerator, "(AlwaysTrue ? 1 : 0) == (a & 3) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression75>(accelerator, "short.CopySign((short)a == short.MinValue ? (short)1 : (short)a, (short)b)", true);
            wrong += await IntExpressionCheck<IntExpression76>(accelerator, "int.Sign(a)", true);
            wrong += await IntExpressionCheck<IntExpression77>(accelerator, "a > 0 ? (b != 0 ? 0 : 1) : 2", true);
            wrong += await IntExpressionCheck<IntExpression78>(accelerator, "a > 0 ? (b > 5 ? 1 : 0) : a - 1", true);
            wrong += await IntExpressionCheck<IntExpression79>(accelerator, "(a > 0 ? (b > 5 ? 1 : 0) : a) * 3", true);
            wrong += await IntExpressionCheck<IntExpression80>(accelerator, "(sbyte)(ushort)a / 3", true);
            wrong += await IntExpressionCheck<IntExpression81>(accelerator, "(sbyte)(byte)a / 3", true);
            wrong += await IntExpressionCheck<IntExpression82>(accelerator, "(long)(uint)(sbyte)(ushort)a", true);
            wrong += await IntExpressionCheck<IntExpression83>(accelerator, "(long)(int)(uint)(long)a", true);
            wrong += await IntExpressionCheck<IntExpression84>(accelerator, "(AlwaysTrue ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression85>(accelerator, "(AlwaysTrue ? 1 : 0) > (a & 1) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression86>(accelerator, "Math.Abs((short)(a | 1))", true);
            wrong += await IntExpressionCheck<IntExpression87>(accelerator, "Math.Min((byte)a, (byte)b)", true);
            wrong += await IntExpressionCheck<IntExpression88>(accelerator, "Math.Max((ushort)a, (ushort)b) / 3", true);
            wrong += await IntExpressionCheck<IntExpression89>(accelerator, "int.Log2(a & int.MaxValue | 1)", true);
            wrong += await IntExpressionCheck<IntExpression90>(accelerator, "long.Log2((long)a * b & long.MaxValue | 1)", true);
            wrong += await IntExpressionCheck<IntExpression91>(accelerator, "short.Log2((short)(a & 0x7FFF | 1))", true);
            wrong += await IntExpressionCheck<IntExpression92>(accelerator, "sbyte.Log2((sbyte)(a & 0x7F | 1))", true);
            wrong += await IntExpressionCheck<IntExpression93>(accelerator, "int.IsPow2(a) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression94>(accelerator, "int.LeadingZeroCount(a)", true);
            wrong += await IntExpressionCheck<IntExpression95>(accelerator, "int.PopCount(a)", true);
            wrong += await IntExpressionCheck<IntExpression96>(accelerator, "int.RotateLeft(a, b & 31)", true);
            wrong += await IntExpressionCheck<IntExpression97>(accelerator, "int.DivRem(a, 7).Remainder", true);
            wrong += await IntExpressionCheck<IntExpression98>(accelerator, "Math.BigMul(a, b)", true);
            wrong += await IntExpressionCheck<IntExpression99>(accelerator, "int.MaxMagnitude(a, b)", true);
            wrong += await IntExpressionCheck<IntExpression100>(accelerator, "long.Clamp(a, -5L, 100L)", true);
            wrong += await IntExpressionCheck<IntExpression101>(accelerator, "((a < 0) ^ (b < 0)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression102>(accelerator, "((a < 0) | (b > 3)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression103>(accelerator, "((a < 0) & (b > 3)) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression104>(accelerator, "!((a < 0) ^ (b > 3)) & (a != b) ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression105>(accelerator, "(a < 0 ? 1 : 0) ^ (b < 0 ? 1 : 0)", true);
            wrong += await IntExpressionCheck<IntExpression106>(accelerator, "(a < 0 ? 1 : 0) | (b > 3 ? 1 : 0)", true);
            wrong += await IntExpressionCheck<IntExpression107>(accelerator, "(a < 0 ? 1 : 0) & (b > 3 ? 1 : 0)", true);
            wrong += await IntExpressionCheck<IntExpression108>(accelerator, "(long)Math.Max((ulong)(long)a, (ulong)(long)b)", true);
            wrong += await IntExpressionCheck<IntExpression109>(accelerator, "(long)Math.Min((ulong)(long)a, (ulong)(uint)b)", true);
            wrong += await IntExpressionCheck<IntExpression110>(accelerator, "(long)Math.Clamp((ulong)(long)a, 3UL, 1UL << 63)", true);
            wrong += await IntExpressionCheck<IntExpression111>(accelerator, "(long)((ulong)(long)a / 7UL)", true);
            wrong += await IntExpressionCheck<IntExpression112>(accelerator, "(long)((ulong)(long)a % 7UL)", true);
            wrong += await IntExpressionCheck<IntExpression113>(accelerator, "(long)((ulong)(long)a * (ulong)(uint)b)", true);
            wrong += await IntExpressionCheck<IntExpression114>(accelerator, "(long)((ulong)(long)a >> (b & 63))", true);
            wrong += await IntExpressionCheck<IntExpression115>(accelerator, "(long)a >> (b & 63)", true);
            wrong += await IntExpressionCheck<IntExpression116>(accelerator, "(long)a << (b & 63)", true);
            wrong += await IntExpressionCheck<IntExpression117>(accelerator, "(ulong)(long)a >= (ulong)(long)b ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression118>(accelerator, "(long)a * 3 <= (long)b * 5 ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression119>(accelerator, "b != 0 ? (long)a * 1000003 / b : 7", true);
            wrong += await IntExpressionCheck<IntExpression120>(accelerator, "b != 0 ? (long)a * 1000003 % b : 7", true);
            wrong += await IntExpressionCheck<IntExpression121>(accelerator, "Math.Min((long)a, b) - Math.Max((long)a, b)", true);
            wrong += await IntExpressionCheck<IntExpression122>(accelerator, "((long)a ^ (long)b << 7) | ((long)b & ~(long)a)", true);
            wrong += await IntExpressionCheck<IntExpression123>(accelerator, "(double)a < b ? 5 : 6", true);
            wrong += await IntExpressionCheck<IntExpression124>(accelerator, "(long)((double)a * 3.0 - b)", true);
            wrong += await IntExpressionCheck<IntExpression125>(accelerator, "(int)Math.Max((double)a, (double)b)", true);
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Expressions_Floats_LikeDotNet() => await RunTest(async accelerator =>
        {
            string wrong = "";
            wrong += await FloatExpressionCheck<FloatExpression0>(accelerator, "1f < x ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression1>(accelerator, "!(1f >= x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression2>(accelerator, "!(x < y) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression3>(accelerator, "x != y ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression4>(accelerator, "x + 0f");
            wrong += await FloatExpressionCheck<FloatExpression5>(accelerator, "x - 0f");
            wrong += await FloatExpressionCheck<FloatExpression6>(accelerator, "0f - x");
            wrong += await FloatExpressionCheck<FloatExpression7>(accelerator, "x + -0f");
            wrong += await FloatExpressionCheck<FloatExpression8>(accelerator, "x - -0f");
            wrong += await FloatExpressionCheck<FloatExpression9>(accelerator, "-x");
            wrong += await FloatExpressionCheck<FloatExpression10>(accelerator, "x * 1f");
            wrong += await FloatExpressionCheck<FloatExpression11>(accelerator, "x * 0f");
            wrong += await FloatExpressionCheck<FloatExpression12>(accelerator, "x / 1f");
            wrong += await FloatExpressionCheck<FloatExpression13>(accelerator, "x / -1f");
            wrong += await FloatExpressionCheck<FloatExpression14>(accelerator, "(x * 3f) * 7f");
            wrong += await FloatExpressionCheck<FloatExpression15>(accelerator, "(x + 3f) + 7f");
            wrong += await FloatExpressionCheck<FloatExpression16>(accelerator, "(x - 3f) + 7f");
            wrong += await FloatExpressionCheck<FloatExpression17>(accelerator, "MathF.Max(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression18>(accelerator, "MathF.Min(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression19>(accelerator, "Math.Max(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression20>(accelerator, "float.Min(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression21>(accelerator, "float.Clamp(x, y, y + 1f)");
            wrong += await FloatExpressionCheck<FloatExpression22>(accelerator, "Math.Clamp(x, -1f, 2f)");
            wrong += await FloatExpressionCheck<FloatExpression23>(accelerator, "float.Clamp(x, -1f, 2f)");
            wrong += await FloatExpressionCheck<FloatExpression24>(accelerator, "MathF.Abs(x)");
            wrong += await FloatExpressionCheck<FloatExpression25>(accelerator, "MathF.CopySign(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression26>(accelerator, "MathF.Truncate(x)");
            wrong += await FloatExpressionCheck<FloatExpression27>(accelerator, "float.Truncate(x)");
            wrong += await FloatExpressionCheck<FloatExpression28>(accelerator, "MathF.Floor(x)");
            wrong += await FloatExpressionCheck<FloatExpression29>(accelerator, "MathF.Ceiling(x)");
            wrong += await FloatExpressionCheck<FloatExpression30>(accelerator, "MathF.Round(x)");
            wrong += await FloatExpressionCheck<FloatExpression31>(accelerator, "MathF.Round(x, MidpointRounding.AwayFromZero)");
            wrong += await FloatExpressionCheck<FloatExpression32>(accelerator, "MathF.Round(x, MidpointRounding.ToZero)");
            wrong += await FloatExpressionCheck<FloatExpression33>(accelerator, "MathF.Round(x, MidpointRounding.ToPositiveInfinity)");
            wrong += await FloatExpressionCheck<FloatExpression34>(accelerator, "MathF.Round(x, 2)");
            wrong += await FloatExpressionCheck<FloatExpression35>(accelerator, "MathF.IEEERemainder(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression36>(accelerator, "x % y");
            wrong += await FloatExpressionCheck<FloatExpression37>(accelerator, "float.IsNaN(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression38>(accelerator, "float.IsInfinity(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression39>(accelerator, "float.IsNaN(x) ? 0 : MathF.Sign(x)");
            wrong += await FloatExpressionCheck<FloatExpression40>(accelerator, "float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression41>(accelerator, "float.IsNaN(x) ? 0 : float.Sign(x)");
            wrong += await FloatExpressionCheck<FloatExpression42>(accelerator, "float.MaxNumber(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression43>(accelerator, "float.MinNumber(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression44>(accelerator, "float.CopySign(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression45>(accelerator, "float.Floor(x)");
            wrong += await FloatExpressionCheck<FloatExpression46>(accelerator, "float.Ceiling(x)");
            wrong += await FloatExpressionCheck<FloatExpression47>(accelerator, "float.Round(x)");
            wrong += await FloatExpressionCheck<FloatExpression48>(accelerator, "float.IsNegative(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression49>(accelerator, "float.IsInteger(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression50>(accelerator, "float.IsEvenInteger(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression51>(accelerator, "float.IsFinite(x) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression52>(accelerator, "MathF.BitIncrement(x)");
            wrong += await FloatExpressionCheck<FloatExpression53>(accelerator, "MathF.BitDecrement(x)");
            wrong += await FloatExpressionCheck<FloatExpression54>(accelerator, "MathF.MaxMagnitude(x, y)");
            wrong += await FloatExpressionCheck<FloatExpression55>(accelerator, "MathF.ScaleB(x, 3)");
            wrong += await FloatExpressionCheck<FloatExpression56>(accelerator, "MathF.Sqrt(x)");
            wrong += await FloatExpressionCheck<FloatExpression57>(accelerator, "(x > y ? 1 : 0) * 0.5f");
            wrong += await FloatExpressionCheck<FloatExpression58>(accelerator, "x > 0f ? (y > 0f ? 1 : 0) : x");
            wrong += await FloatExpressionCheck<FloatExpression59>(accelerator, "MathF.Round(x * 1000f, 2)");
            wrong += await FloatExpressionCheck<FloatExpression60>(accelerator, "float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression61>(accelerator, "float.IsNaN(MathF.Log(x, 0f)) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression62>(accelerator, "MathF.Abs(x) > 1e-10f && MathF.Abs(x) < 1e10f && MathF.Abs(MathF.ReciprocalEstimate(x) * x - 1f) > 0.01f ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression63>(accelerator, "BitConverter.SingleToUInt32Bits(x) >> 3");
            wrong += await FloatExpressionCheck<FloatExpression64>(accelerator, "System.Runtime.CompilerServices.Unsafe.BitCast<float, int>(x) >> 3");
            wrong += await FloatExpressionCheck<FloatExpression65>(accelerator, "BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(y) ^ 1u) > y ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression66>(accelerator, "x > 1e-10f && x < 1e10f && MathF.Abs(MathF.ReciprocalSqrtEstimate(x) * MathF.Sqrt(x) - 1f) > 0.01f ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression67>(accelerator, "x > y ? x : y");
            wrong += await FloatExpressionCheck<FloatExpression68>(accelerator, "x < y ? x : y");
            wrong += await FloatExpressionCheck<FloatExpression69>(accelerator, "(float)((double)x + y)");
            wrong += await FloatExpressionCheck<FloatExpression70>(accelerator, "(float)((double)x - y)");
            wrong += await FloatExpressionCheck<FloatExpression71>(accelerator, "(float)((double)x * y)");
            wrong += await FloatExpressionCheck<FloatExpression72>(accelerator, "y != 0f ? (float)((double)x / y) : 7f");
            wrong += await FloatExpressionCheck<FloatExpression73>(accelerator, "(double)x < y ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression74>(accelerator, "!((double)x >= y) ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression75>(accelerator, "(double)x == y ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression76>(accelerator, "(double)x != y ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression77>(accelerator, "(float)Math.Abs((double)x)");
            wrong += await FloatExpressionCheck<FloatExpression78>(accelerator, "(float)Math.Sqrt(Math.Abs((double)x))");
            wrong += await FloatExpressionCheck<FloatExpression79>(accelerator, "(float)-(double)x");
            wrong += await FloatExpressionCheck<FloatExpression80>(accelerator, "x > y ^ x > 1f ? 5 : 6");
            wrong += await FloatExpressionCheck<FloatExpression81>(accelerator, "(float)(global::ILGPU.Half)((double)x * 0.1)");
            wrong += await FloatExpressionCheck<FloatExpression82>(accelerator, "(float)(global::ILGPU.Half)x");
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Expressions_Floats_InFunctions_LikeDotNet() => await RunTest(async accelerator =>
        {
            string wrong = "";
            wrong += await FloatExpressionCheck<FloatExpression0>(accelerator, "1f < x ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression1>(accelerator, "!(1f >= x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression2>(accelerator, "!(x < y) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression3>(accelerator, "x != y ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression4>(accelerator, "x + 0f", true);
            wrong += await FloatExpressionCheck<FloatExpression5>(accelerator, "x - 0f", true);
            wrong += await FloatExpressionCheck<FloatExpression6>(accelerator, "0f - x", true);
            wrong += await FloatExpressionCheck<FloatExpression7>(accelerator, "x + -0f", true);
            wrong += await FloatExpressionCheck<FloatExpression8>(accelerator, "x - -0f", true);
            wrong += await FloatExpressionCheck<FloatExpression9>(accelerator, "-x", true);
            wrong += await FloatExpressionCheck<FloatExpression10>(accelerator, "x * 1f", true);
            wrong += await FloatExpressionCheck<FloatExpression11>(accelerator, "x * 0f", true);
            wrong += await FloatExpressionCheck<FloatExpression12>(accelerator, "x / 1f", true);
            wrong += await FloatExpressionCheck<FloatExpression13>(accelerator, "x / -1f", true);
            wrong += await FloatExpressionCheck<FloatExpression14>(accelerator, "(x * 3f) * 7f", true);
            wrong += await FloatExpressionCheck<FloatExpression15>(accelerator, "(x + 3f) + 7f", true);
            wrong += await FloatExpressionCheck<FloatExpression16>(accelerator, "(x - 3f) + 7f", true);
            wrong += await FloatExpressionCheck<FloatExpression17>(accelerator, "MathF.Max(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression18>(accelerator, "MathF.Min(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression19>(accelerator, "Math.Max(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression20>(accelerator, "float.Min(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression21>(accelerator, "float.Clamp(x, y, y + 1f)", true);
            wrong += await FloatExpressionCheck<FloatExpression22>(accelerator, "Math.Clamp(x, -1f, 2f)", true);
            wrong += await FloatExpressionCheck<FloatExpression23>(accelerator, "float.Clamp(x, -1f, 2f)", true);
            wrong += await FloatExpressionCheck<FloatExpression24>(accelerator, "MathF.Abs(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression25>(accelerator, "MathF.CopySign(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression26>(accelerator, "MathF.Truncate(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression27>(accelerator, "float.Truncate(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression28>(accelerator, "MathF.Floor(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression29>(accelerator, "MathF.Ceiling(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression30>(accelerator, "MathF.Round(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression31>(accelerator, "MathF.Round(x, MidpointRounding.AwayFromZero)", true);
            wrong += await FloatExpressionCheck<FloatExpression32>(accelerator, "MathF.Round(x, MidpointRounding.ToZero)", true);
            wrong += await FloatExpressionCheck<FloatExpression33>(accelerator, "MathF.Round(x, MidpointRounding.ToPositiveInfinity)", true);
            wrong += await FloatExpressionCheck<FloatExpression34>(accelerator, "MathF.Round(x, 2)", true);
            wrong += await FloatExpressionCheck<FloatExpression35>(accelerator, "MathF.IEEERemainder(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression36>(accelerator, "x % y", true);
            wrong += await FloatExpressionCheck<FloatExpression37>(accelerator, "float.IsNaN(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression38>(accelerator, "float.IsInfinity(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression39>(accelerator, "float.IsNaN(x) ? 0 : MathF.Sign(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression40>(accelerator, "float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression41>(accelerator, "float.IsNaN(x) ? 0 : float.Sign(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression42>(accelerator, "float.MaxNumber(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression43>(accelerator, "float.MinNumber(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression44>(accelerator, "float.CopySign(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression45>(accelerator, "float.Floor(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression46>(accelerator, "float.Ceiling(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression47>(accelerator, "float.Round(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression48>(accelerator, "float.IsNegative(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression49>(accelerator, "float.IsInteger(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression50>(accelerator, "float.IsEvenInteger(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression51>(accelerator, "float.IsFinite(x) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression52>(accelerator, "MathF.BitIncrement(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression53>(accelerator, "MathF.BitDecrement(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression54>(accelerator, "MathF.MaxMagnitude(x, y)", true);
            wrong += await FloatExpressionCheck<FloatExpression55>(accelerator, "MathF.ScaleB(x, 3)", true);
            wrong += await FloatExpressionCheck<FloatExpression56>(accelerator, "MathF.Sqrt(x)", true);
            wrong += await FloatExpressionCheck<FloatExpression57>(accelerator, "(x > y ? 1 : 0) * 0.5f", true);
            wrong += await FloatExpressionCheck<FloatExpression58>(accelerator, "x > 0f ? (y > 0f ? 1 : 0) : x", true);
            wrong += await FloatExpressionCheck<FloatExpression59>(accelerator, "MathF.Round(x * 1000f, 2)", true);
            wrong += await FloatExpressionCheck<FloatExpression60>(accelerator, "float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression61>(accelerator, "float.IsNaN(MathF.Log(x, 0f)) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression62>(accelerator, "MathF.Abs(x) > 1e-10f && MathF.Abs(x) < 1e10f && MathF.Abs(MathF.ReciprocalEstimate(x) * x - 1f) > 0.01f ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression63>(accelerator, "BitConverter.SingleToUInt32Bits(x) >> 3", true);
            wrong += await FloatExpressionCheck<FloatExpression64>(accelerator, "System.Runtime.CompilerServices.Unsafe.BitCast<float, int>(x) >> 3", true);
            wrong += await FloatExpressionCheck<FloatExpression65>(accelerator, "BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(y) ^ 1u) > y ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression66>(accelerator, "x > 1e-10f && x < 1e10f && MathF.Abs(MathF.ReciprocalSqrtEstimate(x) * MathF.Sqrt(x) - 1f) > 0.01f ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression67>(accelerator, "x > y ? x : y", true);
            wrong += await FloatExpressionCheck<FloatExpression68>(accelerator, "x < y ? x : y", true);
            wrong += await FloatExpressionCheck<FloatExpression69>(accelerator, "(float)((double)x + y)", true);
            wrong += await FloatExpressionCheck<FloatExpression70>(accelerator, "(float)((double)x - y)", true);
            wrong += await FloatExpressionCheck<FloatExpression71>(accelerator, "(float)((double)x * y)", true);
            wrong += await FloatExpressionCheck<FloatExpression72>(accelerator, "y != 0f ? (float)((double)x / y) : 7f", true);
            wrong += await FloatExpressionCheck<FloatExpression73>(accelerator, "(double)x < y ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression74>(accelerator, "!((double)x >= y) ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression75>(accelerator, "(double)x == y ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression76>(accelerator, "(double)x != y ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression77>(accelerator, "(float)Math.Abs((double)x)", true);
            wrong += await FloatExpressionCheck<FloatExpression78>(accelerator, "(float)Math.Sqrt(Math.Abs((double)x))", true);
            wrong += await FloatExpressionCheck<FloatExpression79>(accelerator, "(float)-(double)x", true);
            wrong += await FloatExpressionCheck<FloatExpression80>(accelerator, "x > y ^ x > 1f ? 5 : 6", true);
            wrong += await FloatExpressionCheck<FloatExpression81>(accelerator, "(float)(global::ILGPU.Half)((double)x * 0.1)", true);
            wrong += await FloatExpressionCheck<FloatExpression82>(accelerator, "(float)(global::ILGPU.Half)x", true);
            if (wrong != "") throw new Exception("\n" + wrong);
        });
    }
}
