# gen_expressions.py <SpawnDev.ILGPU.Demo.Shared/UnitTests/BackendTestBase.ExpressionsLikeDotNet.cs> writes that file: small expressions, each a kernel of its own, compared with .NET
ints=[l.strip() for l in r'''
(sbyte)(ushort)a / 3
(sbyte)(byte)a
(short)(ushort)a * 2
(long)(uint)(sbyte)a
(long)(int)(uint)(long)a
(long)(ulong)(ushort)(short)a
(int)(char)(sbyte)a
ReturnsByte(a)
ReturnsSByte(a)
ReturnsUShort(a)
ReturnsChar(a)
(long)ReturnsUInt(a)
((a > b ? 1 : 0) < 2) ? 5 : 6
((a > b ? 1 : 0) <= (b > 0 ? 1 : 0)) ? 5 : 6
((a > b ? 1 : 0) + 1 > (b & 1)) ? 5 : 6
((AlwaysTrue ? 1 : 0) < 1) ? 5 : 6
((AlwaysTrue ? 1 : 0) >= (a & 1)) ? 5 : 6
((a < 0) == (b < 0)) ? 5 : 6
((a < 0) ^ AlwaysTrue) ? 5 : 6
Math.Min((byte)a, (byte)b)
Math.Max((ushort)a, (ushort)b)
Math.Clamp((byte)a, (byte)3, (byte)200)
(sbyte)Math.Min((byte)a, (byte)b)
(short)Math.Max((ushort)a, (ushort)b)
Math.Min((sbyte)a, (sbyte)b)
Math.Max((uint)a, (uint)b)
Math.Min((uint)a, (uint)b)
Math.Max((uint)a, 2147483648u) / 3u
Math.Min((ulong)(uint)a, (ulong)(long)b) > 7UL ? 5 : 6
int.Clamp(a, -5, 100)
int.CopySign(a == int.MinValue ? 1 : a, b)
long.CopySign(a, b)
a != int.MinValue ? a / -1 : 0
a != int.MinValue ? a % -1 : 1
b != 0 && a != int.MinValue ? a / b : 7
b != 0 && a != int.MinValue ? a % b : 7
b != 0 ? (uint)a / (uint)b : 7
(uint)a / 3u
(long)((uint)a >> 1)
(uint)a >> (b & 31)
a >> (b & 31)
(sbyte)a >> 1
(byte)a >>> 1
(byte)(a + b) == (byte)a ? 5 : 6
(ushort)(a * b) > (ushort)a ? 5 : 6
((long)a * b) >> 32
(ulong)(uint)a < (ulong)(long)b ? 5 : 6
(uint)a < b ? 5 : 6
a == int.MinValue ? 0 : Math.Abs(a)
(sbyte)a == sbyte.MinValue ? 0 : Math.Abs((sbyte)a)
Math.Sign(a)
System.Numerics.BitOperations.LeadingZeroCount((uint)a)
System.Numerics.BitOperations.TrailingZeroCount((uint)a)
System.Numerics.BitOperations.PopCount((uint)a)
System.Numerics.BitOperations.Log2((uint)a)
System.Numerics.BitOperations.Log2((ulong)(long)b)
System.Numerics.BitOperations.RoundUpToPowerOf2((uint)a)
(long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)(long)a)
System.Runtime.CompilerServices.Unsafe.BitCast<int, uint>(a) >> 3
System.Runtime.CompilerServices.Unsafe.SizeOf<long>() * b
a + 1 > a ? 5 : 6
a - b < a ? 5 : 6
a * 2 / 2
-a < 0 ? 5 : 6
Math.Min((sbyte)a, (sbyte)50)
Math.Max((short)a, (short)-300)
System.Numerics.BitOperations.RotateLeft((uint)a, b & 31)
unchecked((byte)(sbyte)a + (sbyte)(byte)b)
~(ushort)a
-(byte)a
(long)new CharField { C = (char)a, D = (char)b }.D
(a > b ? 1 : 0) == (b & 3) ? 5 : 6
(a > b ? 1 : 0) * 3 < a ? 5 : 6
(a > b ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6
(AlwaysTrue ? 1 : 0) == (a & 3) ? 5 : 6
short.CopySign((short)a == short.MinValue ? (short)1 : (short)a, (short)b)
int.Sign(a)
a > 0 ? (b != 0 ? 0 : 1) : 2
a > 0 ? (b > 5 ? 1 : 0) : a - 1
(a > 0 ? (b > 5 ? 1 : 0) : a) * 3
(sbyte)(ushort)a / 3
(sbyte)(byte)a / 3
(long)(uint)(sbyte)(ushort)a
(long)(int)(uint)(long)a
(AlwaysTrue ? 1 : 0) < (b > 5 ? 1 : 0) ? 5 : 6
(AlwaysTrue ? 1 : 0) > (a & 1) ? 5 : 6
Math.Abs((short)(a | 1))
Math.Min((byte)a, (byte)b)
Math.Max((ushort)a, (ushort)b) / 3
int.Log2(a & int.MaxValue | 1)
long.Log2((long)a * b & long.MaxValue | 1)
short.Log2((short)(a & 0x7FFF | 1))
sbyte.Log2((sbyte)(a & 0x7F | 1))
int.IsPow2(a) ? 5 : 6
int.LeadingZeroCount(a)
int.PopCount(a)
int.RotateLeft(a, b & 31)
int.DivRem(a, 7).Remainder
Math.BigMul(a, b)
int.MaxMagnitude(a, b)
long.Clamp(a, -5L, 100L)
((a < 0) ^ (b < 0)) ? 5 : 6
((a < 0) | (b > 3)) ? 5 : 6
((a < 0) & (b > 3)) ? 5 : 6
!((a < 0) ^ (b > 3)) & (a != b) ? 5 : 6
(a < 0 ? 1 : 0) ^ (b < 0 ? 1 : 0)
(a < 0 ? 1 : 0) | (b > 3 ? 1 : 0)
(a < 0 ? 1 : 0) & (b > 3 ? 1 : 0)
(long)Math.Max((ulong)(long)a, (ulong)(long)b)
(long)Math.Min((ulong)(long)a, (ulong)(uint)b)
(long)Math.Clamp((ulong)(long)a, 3UL, 1UL << 63)
(long)((ulong)(long)a / 7UL)
(long)((ulong)(long)a % 7UL)
(long)((ulong)(long)a * (ulong)(uint)b)
(long)((ulong)(long)a >> (b & 63))
(long)a >> (b & 63)
(long)a << (b & 63)
(ulong)(long)a >= (ulong)(long)b ? 5 : 6
(long)a * 3 <= (long)b * 5 ? 5 : 6
b != 0 ? (long)a * 1000003 / b : 7
b != 0 ? (long)a * 1000003 % b : 7
Math.Min((long)a, b) - Math.Max((long)a, b)
((long)a ^ (long)b << 7) | ((long)b & ~(long)a)
(double)a < b ? 5 : 6
(long)((double)a * 3.0 - b)
(int)Math.Max((double)a, (double)b)
'''.strip().splitlines()]
floats=[l.strip() for l in r'''
1f < x ? 5 : 6
!(1f >= x) ? 5 : 6
!(x < y) ? 5 : 6
x != y ? 5 : 6
x + 0f
x - 0f
0f - x
x + -0f
x - -0f
-x
x * 1f
x * 0f
x / 1f
x / -1f
(x * 3f) * 7f
(x + 3f) + 7f
(x - 3f) + 7f
MathF.Max(x, y)
MathF.Min(x, y)
Math.Max(x, y)
float.Min(x, y)
float.Clamp(x, y, y + 1f)
Math.Clamp(x, -1f, 2f)
float.Clamp(x, -1f, 2f)
MathF.Abs(x)
MathF.CopySign(x, y)
MathF.Truncate(x)
float.Truncate(x)
MathF.Floor(x)
MathF.Ceiling(x)
MathF.Round(x)
MathF.Round(x, MidpointRounding.AwayFromZero)
MathF.Round(x, MidpointRounding.ToZero)
MathF.Round(x, MidpointRounding.ToPositiveInfinity)
MathF.Round(x, 2)
MathF.IEEERemainder(x, y)
x % y
float.IsNaN(x) ? 5 : 6
float.IsInfinity(x) ? 5 : 6
float.IsNaN(x) ? 0 : MathF.Sign(x)
float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6
float.IsNaN(x) ? 0 : float.Sign(x)
float.MaxNumber(x, y)
float.MinNumber(x, y)
float.CopySign(x, y)
float.Floor(x)
float.Ceiling(x)
float.Round(x)
float.IsNegative(x) ? 5 : 6
float.IsInteger(x) ? 5 : 6
float.IsEvenInteger(x) ? 5 : 6
float.IsFinite(x) ? 5 : 6
MathF.BitIncrement(x)
MathF.BitDecrement(x)
MathF.MaxMagnitude(x, y)
MathF.ScaleB(x, 3)
MathF.Sqrt(x)
(x > y ? 1 : 0) * 0.5f
x > 0f ? (y > 0f ? 1 : 0) : x
MathF.Round(x * 1000f, 2)
float.IsNaN(MathF.Log(x, 1f)) ? 5 : 6
float.IsNaN(MathF.Log(x, 0f)) ? 5 : 6
MathF.Abs(x) > 1e-10f && MathF.Abs(x) < 1e10f && MathF.Abs(MathF.ReciprocalEstimate(x) * x - 1f) > 0.01f ? 5 : 6
BitConverter.SingleToUInt32Bits(x) >> 3
System.Runtime.CompilerServices.Unsafe.BitCast<float, int>(x) >> 3
BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(y) ^ 1u) > y ? 5 : 6
x > 1e-10f && x < 1e10f && MathF.Abs(MathF.ReciprocalSqrtEstimate(x) * MathF.Sqrt(x) - 1f) > 0.01f ? 5 : 6
x > y ? x : y
x < y ? x : y
(float)((double)x + y)
(float)((double)x - y)
(float)((double)x * y)
y != 0f ? (float)((double)x / y) : 7f
(double)x < y ? 5 : 6
!((double)x >= y) ? 5 : 6
(double)x == y ? 5 : 6
(double)x != y ? 5 : 6
(float)Math.Abs((double)x)
(float)Math.Sqrt(Math.Abs((double)x))
(float)-(double)x
x > y ^ x > 1f ? 5 : 6
(float)(global::ILGPU.Half)((double)x * 0.1)
(float)(global::ILGPU.Half)x
'''.strip().splitlines()]
q=lambda s:'"'+s.replace('"','\\"')+'"'
o=['''// Written by Scripts/ExpressionTests/gen_expressions.py: change the script, not this file.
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
''']
for i,e in enumerate(ints): o.append(f'        struct IntExpression{i} : IIntExpression {{ public long Get(int a, int b) => (long)({e}); }}')
for i,e in enumerate(floats): o.append(f'        struct FloatExpression{i} : IFloatExpression {{ public float Get(float x, float y) => {e}; }}')
o.append('''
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
                return wrong == 0 ? "" : $"[{text}]: {wrong} of {got.Length} wrong, {first}\\n";
            }
            catch (Exception e) when (e is not UnsupportedTestException) { return $"[{text}]: {e.GetType().Name} {(e.InnerException ?? e).Message}\\n"; }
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
                return wrong == 0 ? "" : $"[{text}]: {wrong} of {got.Length} wrong, {first}\\n";
            }
            catch (Exception e) when (e is not UnsupportedTestException) { return $"[{text}]: {e.GetType().Name} {(e.InnerException ?? e).Message}\\n"; }
        }

''')
tests=[]
for name,kind,part,function in (('Integers','Int',ints,''),('Integers_InFunctions','Int',ints,', true'),('Floats','Float',floats,''),('Floats_InFunctions','Float',floats,', true')):
    rows='\n'.join(f'            wrong += await {kind}ExpressionCheck<{kind}Expression{i}>(accelerator, {q(e)}{function});' for i,e in enumerate(part))
    tests.append(f'''        [TestMethod]
        public async Task Expressions_{name}_LikeDotNet() => await RunTest(async accelerator =>
        {{
            string wrong = "";
{rows}
            if (wrong != "") throw new Exception("\\n" + wrong);
        }});
''')
o[-1]=o[-1].rstrip('\n')+'\n'
o.append('\n'.join(tests)+'    }\n}\n')
import sys; open(sys.argv[1],'w',encoding='utf-8',newline='\n').write('\n'.join(o)); print(len(ints),len(floats))
