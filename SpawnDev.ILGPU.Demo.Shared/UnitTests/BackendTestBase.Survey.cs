using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using Half = System.Half;
using static SpawnDev.ILGPU.Demo.Shared.UnitTests.SurveyHelpers;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // C# constructs in kernels, one kernel each, compared with .NET
    public interface ISurveyCase { int Run(int v); }

    [Flags] public enum SFlags { None, A = 1, B = 2, C = 4 }
    public readonly record struct SPoint(int X, int Y);
    public interface IStat { static abstract int Name { get; } static abstract int Twice(int v); int Base(int v); int Def(int v) => Base(v) + 1; }
    public struct SImpl : IStat { public static int Name => 42; public static int Twice(int v) => v * 2; public int Base(int v) => v * 3; }
    [System.Runtime.CompilerServices.InlineArray(4)] public struct SInline { public int First; }
    public unsafe struct SFixed { public fixed int V[4]; }
    public record struct SVec { public int X, Y; public SVec(int x, int y) { X = x; Y = y; } public SVec(int v) : this(v, v + 1) { } public static SVec operator +(SVec a, SVec b) => new(a.X + b.X, a.Y + b.Y); public static SVec operator *(SVec a, int s) => new(a.X * s, a.Y * s); }
    public struct SInit { public int A { get; init; } public SVec B; }
    public readonly struct SPair<T1, T2>(T1 first, T2 second) where T1 : unmanaged where T2 : unmanaged { public readonly T1 First = first; public readonly T2 Second = second; }
    public ref struct SRefStruct(int s) { public int Sum = s; public void Add(int v) => Sum += v; }
    public struct SRange(int n) { int i = -1; readonly int n = n; public int Current => i; public bool MoveNext() => ++i < n; public SRange GetEnumerator() => this; }
    public struct SDisposable : IDisposable { public void Dispose() { } }
    public static class SExt { public static int STwice(this int v) => v * 2; public static int SumOf(this SPoint p) => p.X + p.Y; }
    public static class SurveyHelpers
    {
        public const int SConst = 11; public static readonly SPoint SReadonly = new(5, 6); public static readonly int[] STable = { 2, 3, 5, 7, 11 }; public static ReadOnlySpan<int> SData => [2, 3, 5, 7, 11, 13];
        public static int SStatic<T>(int v) where T : IStat => T.Twice(v) + T.Name; public static int SName<T>() where T : IStat => T.Name; public static int SDefault<T>(T x, int v) where T : struct, IStat => x.Def(v);
        public static T SSum<T>(int v) where T : System.Numerics.INumber<T> { T s = T.Zero; for (int i = 0; i < 4; i++) s += T.CreateChecked(i + v % 7) * T.One; return s > T.CreateChecked(20) ? s - T.One : s; }
        public static TTo SCreate<TFrom, TTo>(int v) where TFrom : System.Numerics.INumber<TFrom> where TTo : System.Numerics.INumber<TTo> => TTo.CreateSaturating(TFrom.CreateSaturating(v));
        public static T SMinMax<T>(T v) where T : System.Numerics.INumber<T> => T.Max(T.Min(v, T.CreateChecked(12)), T.CreateChecked(4)) + T.Abs(v) + T.Clamp(v, T.One, T.CreateChecked(3));
        public static int SBits<T>(T v) where T : System.Numerics.IBinaryInteger<T> => int.CreateTruncating(T.PopCount(v)) + int.CreateTruncating(T.LeadingZeroCount(v)) * 3 + int.CreateTruncating(T.RotateLeft(v, 3) >>> 2 & T.One);
        public static int STypeOf<T>(int v) where T : unmanaged { if (typeof(T) == typeof(int)) return v; if (typeof(T) != typeof(float)) return 100; return typeof(T).IsValueType ? v + 1 : throw new NotSupportedException($"{typeof(T)}"); }
        public static int SChecked(int v) { if (v < 0) throw new ArgumentOutOfRangeException(nameof(v), $"{v} is negative"); return v + 1; } public static int SHash<T>(T x) where T : unmanaged => x.GetHashCode();
        public static ref int SRef(int[] a, int i) => ref a[i]; public static int SIn(in SPoint p) => p.X * p.Y; public static void SOut(int v, out int a, out int b) { a = v + 1; b = v + 2; } public static void SSwap(ref int a, ref int b) => (a, b) = (b, a);
        public static int SOptional(int a, int b = 2, int c = 3) => a * b + c; public static int SParams(params int[] a) { int s = 0; for (int i = 0; i < a.Length; i++) s = s * 10 + a[i]; return s; }
        public static int SParamsSpan(params ReadOnlySpan<int> a) { int s = 0; for (int i = 0; i < a.Length; i++) s = s * 10 + a[i]; return s; }
    }

    public struct S_nullable_value : ISurveyCase { public int Run(int v) { int? x = v % 3 == 0 ? null : v; return x ?? -1; } }
    public struct S_nullable_hasvalue : ISurveyCase { public int Run(int v) { int? x = v % 3 == 0 ? null : v; return x.HasValue ? x.Value * 2 : -5; } }
    public struct S_nullable_lifted : ISurveyCase { public int Run(int v) { int? x = v % 3 == 0 ? null : v; int? y = x + 1; return y.GetValueOrDefault(-7); } }
    public struct S_nullable_compare : ISurveyCase { public int Run(int v) { int? x = v % 3 == 0 ? null : v; return x > 4 ? 1 : x == null ? 2 : 3; } }
    public struct S_nullable_record : ISurveyCase { public int Run(int v) { SPoint? x = v % 2 == 0 ? new SPoint(v, 3) : null; return x is { X: > 3 } p ? p.Y + p.X : -1; } }
    public struct S_enum_hasflag : ISurveyCase { public int Run(int v) { var f = (SFlags)(v & 7); return f.HasFlag(SFlags.B) ? 1 : 0; } }
    public struct S_enum_switch : ISurveyCase { public int Run(int v) { return (SFlags)(v & 7) switch { SFlags.A => 10, SFlags.B or SFlags.C => 20, _ => v }; } }
    public struct S_switch_tuple : ISurveyCase { public int Run(int v) { return (v % 2, v % 3) switch { (0, 0) => 1, (1, var k) when k > 0 => k + 5, (_, _) => 9 }; } }
    public struct S_switch_expression_open : ISurveyCase { public int Run(int v) { return (v % 3) switch { 0 => 5, 1 => v, 2 => 7 }; } }
    public struct S_typeof_test : ISurveyCase { public int Run(int v) { return STypeOf<int>(v) + STypeOf<float>(v) * 3 + STypeOf<SPoint>(v) * 5; } }
    public struct S_throw_in_helper : ISurveyCase { public int Run(int v) { return SChecked(v) + SChecked(v + 3) * 2; } }
    public struct S_throw_if : ISurveyCase { public int Run(int v) { ArgumentOutOfRangeException.ThrowIfNegative(v); ArgumentOutOfRangeException.ThrowIfGreaterThan(v, 100); return v * 3; } }
    public struct S_gethashcode_generic : ISurveyCase { public int Run(int v) { return (v & 1) + (v > 3 ? SHash(v * 0.5f) : 5) * 3 + (v > 7 ? SHash((long)v << 31) : SHash((byte)v)); } }
    public struct S_pattern_relational : ISurveyCase { public int Run(int v) { return v is > 3 and < 20 or 25 ? 1 : 0; } }
    public struct S_pattern_property : ISurveyCase { public int Run(int v) { var p = new SPoint(v, v % 4); return p is { Y: 1 or 2, X: var x } ? x : -1; } }
    public struct S_deconstruct : ISurveyCase { public int Run(int v) { var (a, b) = new SPoint(v, 3); (a, b) = (b, a); return a * 100 + b; } }
    public struct S_static_abstract : ISurveyCase { public int Run(int v) { return SStatic<SImpl>(v); } }
    public struct S_default_interface : ISurveyCase { public int Run(int v) { return SDefault(new SImpl(), v); } }
    public struct S_number_sum : ISurveyCase { public int Run(int v) { return (int)SSum<float>(v) + SSum<int>(v) + (int)SSum<long>(v); } }
    public struct S_number_create : ISurveyCase { public int Run(int v) { return SCreate<short, int>(v * 1000) + (int)SCreate<double, float>(v); } }
    public struct S_number_minmax : ISurveyCase { public int Run(int v) { return SMinMax<int>(v) + (int)SMinMax<float>(v) + (int)SMinMax<byte>((byte)v); } }
    public struct S_binaryinteger : ISurveyCase { public int Run(int v) { return SBits<uint>((uint)v * 2654435761u) + SBits<int>(v * 77777) + SBits<ulong>((ulong)v << 33 | 5); } }
    public struct S_static_abstract_prop : ISurveyCase { public int Run(int v) { return SName<SImpl>() + v; } }
    public struct S_divrem : ISurveyCase { public int Run(int v) { var (q, r) = Math.DivRem(v * 7, 5); return q * 10 + r; } }
    public struct S_divrem_out : ISurveyCase { public int Run(int v) { int q = Math.DivRem(v * 7, 5, out int r); return q * 10 + r; } }
    public struct S_sincos : ISurveyCase { public int Run(int v) { var (s, c) = MathF.SinCos(v * 0.1f); return (int)(s * 100) * 1000 + (int)(c * 100); } }
    public struct S_math_clamp : ISurveyCase { public int Run(int v) { return Math.Clamp(v, 3, 20) + (int)(Math.Clamp(v * 0.5f, 1f, 9f) * 2) + (int)float.Clamp(v, 2, 11); } }
    public struct S_int_static : ISurveyCase { public int Run(int v) { return int.Max(v, 5) + int.Abs(-v) + int.Sign(v - 4) + int.PopCount(v) + int.LeadingZeroCount(v) + int.CopySign(v, -1) + (int.IsPow2(v) ? 100 : 0) + (int.IsEvenInteger(v) ? 1000 : 0); } }
    public struct S_uint_static : ISurveyCase { public int Run(int v) { uint u = (uint)v * 123456789u; return (int)(uint.RotateLeft(u, 5) ^ uint.TrailingZeroCount(u) ^ uint.Log2(u | 1) ^ uint.Min(u, 77u)); } }
    public struct S_float_static : ISurveyCase { public int Run(int v) { return (int)(float.Lerp(1, 9, v / 32f) * 100) + (int)(float.Sqrt(v) * 100) + (int)(float.Hypot(3, v) * 10) + (float.IsNegative(-v) ? 1 : 0) + (int)float.Round(v * 0.3f); } }
    public struct S_float_deg : ISurveyCase { public int Run(int v) { return (int)(float.DegreesToRadians(v * 10f) * 1000) + (int)(float.RadiansToDegrees(v * 0.1f) * 10); } }
    public struct S_float_fma : ISurveyCase { public int Run(int v) { return (int)(MathF.FusedMultiplyAdd(v, 3f, 0.5f) * 2) + (int)(float.MultiplyAddEstimate(v, 2f, 1f)); } }
    public struct S_float_ieee : ISurveyCase { public int Run(int v) { return (int)(MathF.IEEERemainder(v, 3f) * 10) + MathF.ILogB(v + 1f) + (int)(MathF.ScaleB(1.5f, v % 5) * 10) + (int)(MathF.BitIncrement(v) * 10); } }
    public struct S_math_round_mode : ISurveyCase { public int Run(int v) { return (int)MathF.Round(v * 0.5f, MidpointRounding.AwayFromZero) * 100 + (int)Math.Round(v * 0.25, 1); } }
    public struct S_math_bigmul : ISurveyCase { public int Run(int v) { return (int)(Math.BigMul(v * 100000, 300000) >> 20) + (int)(Math.BigMul((uint)v * 100000u, 300000u) >> 20); } }
    public struct S_math_bigmul_high : ISurveyCase { public int Run(int v) { ulong h = Math.BigMul((ulong)v * 1234567890123456789ul, 9876543210987654321ul, out ulong l); return (int)(h ^ (l >> 32)); } }
    public struct S_math_multiplyhigh : ISurveyCase { public int Run(int v) { return (int)(Math.BigMul((ulong)v << 40, (ulong)v << 41, out _) & 0x7fffffff); } }
    public struct S_bitops : ISurveyCase { public int Run(int v) { return System.Numerics.BitOperations.PopCount((uint)v) + System.Numerics.BitOperations.Log2((uint)v | 1) * 10 + (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)v) + (System.Numerics.BitOperations.IsPow2(v) ? 1000 : 0) + System.Numerics.BitOperations.LeadingZeroCount((ulong)v) + System.Numerics.BitOperations.TrailingZeroCount((long)v + 8); } }
    public struct S_crc32c : ISurveyCase { public int Run(int v) { return (int)System.Numerics.BitOperations.Crc32C(0xffffffffu, (uint)v); } }
    public struct S_reverse_endian : ISurveyCase { public int Run(int v) { return System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(v * 77777) ^ (int)System.Buffers.Binary.BinaryPrimitives.ReverseEndianness((ushort)v) ^ (int)System.Buffers.Binary.BinaryPrimitives.ReverseEndianness((ulong)v * 123456789012345ul); } }
    public struct S_hashcode_combine : ISurveyCase { public int Run(int v) { return HashCode.Combine(v, v * 3, 7); } }
    public struct S_checked_add : ISurveyCase { public int Run(int v) { return checked(v + 5) * 2; } }
    public struct S_checked_conv : ISurveyCase { public int Run(int v) { return checked((byte)v) + (int)checked((uint)v); } }
    public struct S_half : ISurveyCase { public int Run(int v) { Half h = (Half)(v * 0.5f); return (int)((float)(h + (Half)1f) * 10); } }
    public struct S_half_static : ISurveyCase { public int Run(int v) { return (int)(float)Half.Max((Half)v, (Half)3f) + (Half.IsNaN((Half)v) ? 1 : 0); } }
    public struct S_int128 : ISurveyCase { public int Run(int v) { Int128 a = v; a = a * 1234567890123456789L * 1000; return (int)(a >> 64) + (int)(long)a; } }
    public struct S_uint128 : ISurveyCase { public int Run(int v) { UInt128 a = (ulong)v + 1; a = (a << 100) / 12345; return (int)(uint)(a >> 40); } }
    public struct S_decimal_ : ISurveyCase { public int Run(int v) { decimal d = v * 1.5m; return (int)(d * 10); } }
    public struct S_nint_ : ISurveyCase { public int Run(int v) { nint a = v; a = a * 3 + 1; return (int)a + IntPtr.Size; } }
    public struct S_nuint_ : ISurveyCase { public int Run(int v) { nuint a = (nuint)v; return (int)(a << 3 | 1u); } }
    public struct S_char_ : ISurveyCase { public int Run(int v) { char c = (char)('a' + v % 26); return char.IsAsciiLetterLower(c) && c != 'e' ? c - 'a' : char.ToUpperInvariant(c); } }
    public struct S_char_digit : ISurveyCase { public int Run(int v) { char c = (char)('0' + v % 12); return char.IsDigit(c) ? c - '0' : char.IsAsciiDigit(c) ? 50 : 60; } }
    public struct S_array_literal : ISurveyCase { public int Run(int v) { int[] a = { 3, 1, 4, 1, 5 }; return a[v % 5]; } }
    public struct S_array_literal_2d : ISurveyCase { public int Run(int v) { int[,] a = { { 3, 1, 4 }, { 1, 5, 9 } }; return a[v % 2, v % 3]; } }
    public struct S_array_literal_types : ISurveyCase { public int Run(int v) { bool[] b = { true, false, true, true, false, true }; char[] c = { 'a', 'z', '\u20AC', 'd', 'e' }; byte[] d = { 1, 200, 3, 4 }; short[] e = { -5, 6, 7, 30000 }; double[] f = { 0.5, 1.5, 2.5, 1e300 }; long[] g = { 1, 1L << 40, -1 }; return (b[v % 6] ? 1 : 0) + c[v % 5] * 2 + d[v % 4] * 3 + e[v % 4] + (f[v % 4] > 1 ? 7 : 9) + (int)(g[v % 3] >> 20); } }
    public struct S_array_new : ISurveyCase { public int Run(int v) { var a = new int[8]; for (int i = 0; i < a.Length; i++) a[i] = i * v; int s = 0; foreach (var x in a) s += x; return s; } }
    public struct S_array_index_end : ISurveyCase { public int Run(int v) { var a = new int[] { v, 2, 3, v + 9 }; return a[^1] + a[^2] * 10; } }
    public struct S_array_2d : ISurveyCase { public int Run(int v) { var a = new int[3, 4]; for (int y = 0; y < 3; y++) for (int x = 0; x < 4; x++) a[y, x] = y * 10 + x + v; return a[v % 3, v % 4]; } }
    public struct S_span_stackalloc : ISurveyCase { public int Run(int v) { Span<int> a = stackalloc int[8]; for (int i = 0; i < a.Length; i++) a[i] = i * v; return a[v % 8] + a[7]; } }
    public struct S_span_literal : ISurveyCase { public int Run(int v) { ReadOnlySpan<int> a = [3, 1, 4, 1, 5]; return a[v % 5]; } }
    public struct S_span_bytes : ISurveyCase { public int Run(int v) { ReadOnlySpan<byte> a = "hello"u8; return a[v % 5]; } }
    public struct S_span_foreach : ISurveyCase { public int Run(int v) { Span<int> a = stackalloc int[] { v, 2, 3 }; int s = 0; foreach (var x in a) s = s * 10 + x; return s; } }
    public struct S_span_slice : ISurveyCase { public int Run(int v) { Span<int> a = stackalloc int[8]; a.Fill(v); a[2..5].Clear(); int s = 0; for (int i = 0; i < 8; i++) s = s * 2 + (a[i] == 0 ? 1 : 0); return s + a[7]; } }
    public struct S_span_array : ISurveyCase { public int Run(int v) { var b = new int[6]; Span<int> a = b; a[v % 6] = 5; return b[v % 6] + b[(v + 1) % 6] + a.Length; } }
    public struct S_collection_expr : ISurveyCase { public int Run(int v) { int[] a = [v, v + 1, v + 2]; return a[v % 3]; } }
    public struct S_inline_array : ISurveyCase { public int Run(int v) { var b = new SInline(); for (int i = 0; i < 4; i++) b[i] = i * v; return b[v % 4] + b[3]; } }
    public struct S_fixed_buffer : ISurveyCase { public int Run(int v) { unsafe { var b = new SFixed(); b.V[1] = v; b.V[3] = 7; return b.V[1] * 10 + b.V[3]; } } }
    public struct S_array_of_struct : ISurveyCase { public int Run(int v) { var a = new SPoint[3]; for (int i = 0; i < 3; i++) a[i] = new SPoint(i, v); return a[v % 3].X * 100 + a[2].Y; } }
    public struct S_array_of_tuple : ISurveyCase { public int Run(int v) { var a = new (int A, float B)[3]; for (int i = 0; i < 3; i++) a[i] = (i, v * 0.5f); a[1].A = 9; return a[v % 3].A * 100 + (int)a[2].B; } }
    public struct S_static_readonly_array : ISurveyCase { public int Run(int v) { return STable[v % STable.Length]; } }
    public struct S_static_span_property : ISurveyCase { public int Run(int v) { return SData[v % SData.Length]; } }
    public struct S_const_static : ISurveyCase { public int Run(int v) { return SConst + v + SReadonly.X; } }
    public struct S_ref_local : ISurveyCase { public int Run(int v) { int a = v, b = 5; ref int r = ref (v % 2 == 0 ? ref a : ref b); r += 100; return a * 1000 + b; } }
    public struct S_ref_return : ISurveyCase { public int Run(int v) { var a = new int[4]; SRef(a, v % 4) = 7; return a[v % 4] + a[(v + 1) % 4]; } }
    public struct S_ref_readonly : ISurveyCase { public int Run(int v) { var p = new SPoint(v, 2); return SIn(in p); } }
    public struct S_out_param : ISurveyCase { public int Run(int v) { SOut(v, out int a, out var b); return a + b * 100; } }
    public struct S_swap_ref : ISurveyCase { public int Run(int v) { int a = v, b = 3; SSwap(ref a, ref b); return a * 100 + b; } }
    public struct S_ref_struct : ISurveyCase { public int Run(int v) { var r = new SRefStruct(v); r.Add(3); r.Add(4); return r.Sum; } }
    public struct S_local_function : ISurveyCase { public int Run(int v) { int k = v * 2; int F(int x) => x > 3 ? k + x : F2(x); int F2(int x) => x * k; return F(v % 7); } }
    public struct S_static_local_function : ISurveyCase { public int Run(int v) { static int F(int x) => x * x; return F(v); } }
    public struct S_optional_params : ISurveyCase { public int Run(int v) { return SOptional(v) + SOptional(v, c: 5); } }
    public struct S_params_array : ISurveyCase { public int Run(int v) { return SParams(v, 2, 3); } }
    public struct S_params_span : ISurveyCase { public int Run(int v) { return SParamsSpan(v, 2, 3); } }
    public struct S_expression_lambda : ISurveyCase { public int Run(int v) { Func<int, int> f = x => x + 3; return f(v); } }
    public struct S_extension : ISurveyCase { public int Run(int v) { return v.STwice() + new SPoint(v, 1).SumOf(); } }
    public struct S_operator_overload : ISurveyCase { public int Run(int v) { var a = new SVec(v, 2) + new SVec(1, 1) * 3; return a.X * 100 + a.Y; } }
    public struct S_struct_with_ctor_chain : ISurveyCase { public int Run(int v) { var a = new SVec(v); return a.X * 10 + a.Y; } }
    public struct S_with_struct : ISurveyCase { public int Run(int v) { var a = new SVec(v, 2); var b = a with { Y = 9 }; return b.X * 10 + b.Y + a.Y; } }
    public struct S_init_props : ISurveyCase { public int Run(int v) { var a = new SInit { A = v, B = { Y = 4 } }; return a.A * 10 + a.B.Y; } }
    public struct S_generic_struct : ISurveyCase { public int Run(int v) { var a = new SPair<int, float>(v, 0.5f); return a.First * 2 + (int)(a.Second * 10); } }
    public struct S_nested_generic : ISurveyCase { public int Run(int v) { var a = new SPair<SPair<byte, long>, int>(new((byte)v, 5_000_000_000L), 7); return a.First.First + (int)(a.First.Second >> 20) + a.Second; } }
    public struct S_goto_loops : ISurveyCase { public int Run(int v) { int s = 0; for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) { if (i * j > v) goto done; s += i + j; } done: return s; } }
    public struct S_do_while : ISurveyCase { public int Run(int v) { int s = 0, x = v; do { s += x & 1; x >>= 1; } while (x > 0); return s; } }
    public struct S_range_loop : ISurveyCase { public int Run(int v) { int s = 0; foreach (int i in new SRange(v % 9)) s += i; return s; } }
    public struct S_switch_goto : ISurveyCase { public int Run(int v) { int s = 0; switch (v % 4) { case 0: s = 1; goto case 2; case 1: s = 5; break; case 2: s += 10; break; default: s = -1; break; } return s; } }
    public struct S_try_finally : ISurveyCase { public int Run(int v) { int s = v; try { s += 2; } finally { s *= 3; } return s; } }
    public struct S_throw_expr : ISurveyCase { public int Run(int v) { return v >= 0 ? v + 1 : throw new ArgumentException("x"); } }
    public struct S_using_struct : ISurveyCase { public int Run(int v) { int s = v; using (new SDisposable()) { s++; } return s; } }
    public struct S_interlocked_local : ISurveyCase { public int Run(int v) { int a = v; System.Threading.Interlocked.Add(ref a, 5); return a; } }
    public struct S_string_length : ISurveyCase { public int Run(int v) { return "hello".Length + v; } }
    public struct S_nameof_ : ISurveyCase { public int Run(int v) { return nameof(v).Length + v; } }
    public struct S_sizeof_ : ISurveyCase { public int Run(int v) { return System.Runtime.CompilerServices.Unsafe.SizeOf<SPoint>() + sizeof(long) + v; } }
    public struct S_bitcast : ISurveyCase { public int Run(int v) { return BitConverter.SingleToInt32Bits(v) ^ (int)BitConverter.HalfToUInt16Bits((Half)v) ^ System.Runtime.CompilerServices.Unsafe.BitCast<float, int>(v * 2f); } }
    public struct S_math_const : ISurveyCase { public int Run(int v) { return (int)(MathF.PI * 100) + (int)(float.Pi * v) + (int)(float.Epsilon) + (int)float.E + int.MaxValue / (v + 1); } }
    public struct S_convert_ : ISurveyCase { public int Run(int v) { return Convert.ToInt32(v * 0.5f) + Convert.ToInt32(v > 3) + Convert.ToByte(v) + (int)Convert.ToSingle(v); } }
    public struct S_saturating : ISurveyCase { public int Run(int v) { return int.CreateSaturating(v * 1e9f) ^ byte.CreateSaturating(v * 20) ^ (int)uint.CreateTruncating(-v); } }
    public struct S_timespan : ISurveyCase { public int Run(int v) { return (int)TimeSpan.FromTicks(v * 10_000_000L).TotalSeconds; } }
    public struct S_complex : ISurveyCase { public int Run(int v) { var c = new System.Numerics.Complex(v, 1) * new System.Numerics.Complex(2, 3); return (int)c.Real * 100 + (int)c.Imaginary; } }
    public struct S_index_types : ISurveyCase { public int Run(int v) { var a = new Index2D(v, 3); return a == new Index2D(4, 3) ? 1 : (a + new Index2D(1, 1)).X; } }
    public struct S_vector_t : ISurveyCase { public int Run(int v) { var a = new System.Numerics.Vector<int>(v); return a[0]; } }
    public struct S_guid_equals : ISurveyCase { public int Run(int v) { return new DateTime(v + 1L) == new DateTime(5L) ? 1 : 0; } }
    public abstract partial class BackendTestBase
    {
        static void SurveyKernel<T>(Index1D i, ArrayView<int> o) where T : struct, ISurveyCase => o[i] = default(T).Run(i);
        static async Task<string> SurveyRun<T>(Accelerator accelerator) where T : struct, ISurveyCase
        {
            string name = typeof(T).Name[2..]; var want = new int[32]; for (int i = 0; i < 32; i++) want[i] = default(T).Run(i);
            try
            {
                using var o = accelerator.Allocate1D<int>(32); accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(SurveyKernel<T>)(32, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>(); for (int i = 0; i < 32; i++) if (got[i] != want[i]) return $"{name}: WRONG at {i}: {got[i]}, .NET {want[i]}";
                return $"{name}: works";
            }
            catch (Exception e) { var x = e; while (x.InnerException != null) x = x.InnerException; if (x is NullReferenceException or InvalidCastException or IndexOutOfRangeException) return $"{name}: REFUSED {x.GetType().Name} " + string.Join(" < ", (x.StackTrace ?? "").Split((char)10).Take(5).Select(l => l.Trim().Split((char)40)[0].Split((char)46).Last())); return $"{name}: REFUSED {x.GetType().Name}: {x.Message.ReplaceLineEndings(" ")}"[..Math.Min(420, $"{name}: REFUSED {x.GetType().Name}: {x.Message.ReplaceLineEndings(" ")}".Length)]; }
        }
        [TestMethod]
        public async Task Survey_CSharp() => await RunTest(async accelerator =>
        {
            var r = new List<string>();
            r.Add(await SurveyRun<S_nullable_value>(accelerator));
            r.Add(await SurveyRun<S_nullable_hasvalue>(accelerator));
            r.Add(await SurveyRun<S_nullable_lifted>(accelerator));
            r.Add(await SurveyRun<S_nullable_compare>(accelerator));
            r.Add(await SurveyRun<S_nullable_record>(accelerator));
            r.Add(await SurveyRun<S_enum_hasflag>(accelerator));
            r.Add(await SurveyRun<S_enum_switch>(accelerator));
            r.Add(await SurveyRun<S_switch_tuple>(accelerator));
            r.Add(await SurveyRun<S_switch_expression_open>(accelerator));
            r.Add(await SurveyRun<S_typeof_test>(accelerator));
            r.Add(await SurveyRun<S_throw_in_helper>(accelerator));
            r.Add(await SurveyRun<S_throw_if>(accelerator));
            r.Add(await SurveyRun<S_gethashcode_generic>(accelerator));
            r.Add(await SurveyRun<S_pattern_relational>(accelerator));
            r.Add(await SurveyRun<S_pattern_property>(accelerator));
            r.Add(await SurveyRun<S_deconstruct>(accelerator));
            r.Add(await SurveyRun<S_static_abstract>(accelerator));
            r.Add(await SurveyRun<S_default_interface>(accelerator));
            r.Add(await SurveyRun<S_number_sum>(accelerator));
            r.Add(await SurveyRun<S_number_create>(accelerator));
            r.Add(await SurveyRun<S_number_minmax>(accelerator));
            r.Add(await SurveyRun<S_binaryinteger>(accelerator));
            r.Add(await SurveyRun<S_static_abstract_prop>(accelerator));
            r.Add(await SurveyRun<S_divrem>(accelerator));
            r.Add(await SurveyRun<S_divrem_out>(accelerator));
            r.Add(await SurveyRun<S_sincos>(accelerator));
            r.Add(await SurveyRun<S_math_clamp>(accelerator));
            r.Add(await SurveyRun<S_int_static>(accelerator));
            r.Add(await SurveyRun<S_uint_static>(accelerator));
            r.Add(await SurveyRun<S_float_static>(accelerator));
            r.Add(await SurveyRun<S_float_deg>(accelerator));
            r.Add(await SurveyRun<S_float_fma>(accelerator));
            r.Add(await SurveyRun<S_float_ieee>(accelerator));
            r.Add(await SurveyRun<S_math_round_mode>(accelerator));
            r.Add(await SurveyRun<S_math_bigmul>(accelerator));
            r.Add(await SurveyRun<S_math_bigmul_high>(accelerator));
            r.Add(await SurveyRun<S_math_multiplyhigh>(accelerator));
            r.Add(await SurveyRun<S_bitops>(accelerator));
            r.Add(await SurveyRun<S_crc32c>(accelerator));
            r.Add(await SurveyRun<S_reverse_endian>(accelerator));
            r.Add(await SurveyRun<S_hashcode_combine>(accelerator));
            r.Add(await SurveyRun<S_checked_add>(accelerator));
            r.Add(await SurveyRun<S_checked_conv>(accelerator));
            r.Add(await SurveyRun<S_half>(accelerator));
            r.Add(await SurveyRun<S_half_static>(accelerator));
            r.Add(await SurveyRun<S_int128>(accelerator));
            r.Add(await SurveyRun<S_uint128>(accelerator));
            r.Add(await SurveyRun<S_decimal_>(accelerator));
            r.Add(await SurveyRun<S_nint_>(accelerator));
            r.Add(await SurveyRun<S_nuint_>(accelerator));
            r.Add(await SurveyRun<S_char_>(accelerator));
            r.Add(await SurveyRun<S_char_digit>(accelerator));
            r.Add(await SurveyRun<S_array_literal>(accelerator));
            r.Add(await SurveyRun<S_array_literal_2d>(accelerator));
            r.Add(await SurveyRun<S_array_literal_types>(accelerator));
            r.Add(await SurveyRun<S_array_new>(accelerator));
            r.Add(await SurveyRun<S_array_index_end>(accelerator));
            r.Add(await SurveyRun<S_array_2d>(accelerator));
            r.Add(await SurveyRun<S_span_stackalloc>(accelerator));
            r.Add(await SurveyRun<S_span_literal>(accelerator));
            r.Add(await SurveyRun<S_span_bytes>(accelerator));
            r.Add(await SurveyRun<S_span_foreach>(accelerator));
            r.Add(await SurveyRun<S_span_slice>(accelerator));
            r.Add(await SurveyRun<S_span_array>(accelerator));
            r.Add(await SurveyRun<S_collection_expr>(accelerator));
            r.Add(await SurveyRun<S_inline_array>(accelerator));
            r.Add(await SurveyRun<S_fixed_buffer>(accelerator));
            r.Add(await SurveyRun<S_array_of_struct>(accelerator));
            r.Add(await SurveyRun<S_array_of_tuple>(accelerator));
            r.Add(await SurveyRun<S_static_readonly_array>(accelerator));
            r.Add(await SurveyRun<S_static_span_property>(accelerator));
            r.Add(await SurveyRun<S_const_static>(accelerator));
            r.Add(await SurveyRun<S_ref_local>(accelerator));
            r.Add(await SurveyRun<S_ref_return>(accelerator));
            r.Add(await SurveyRun<S_ref_readonly>(accelerator));
            r.Add(await SurveyRun<S_out_param>(accelerator));
            r.Add(await SurveyRun<S_swap_ref>(accelerator));
            r.Add(await SurveyRun<S_ref_struct>(accelerator));
            r.Add(await SurveyRun<S_local_function>(accelerator));
            r.Add(await SurveyRun<S_static_local_function>(accelerator));
            r.Add(await SurveyRun<S_optional_params>(accelerator));
            r.Add(await SurveyRun<S_params_array>(accelerator));
            r.Add(await SurveyRun<S_params_span>(accelerator));
            r.Add(await SurveyRun<S_expression_lambda>(accelerator));
            r.Add(await SurveyRun<S_extension>(accelerator));
            r.Add(await SurveyRun<S_operator_overload>(accelerator));
            r.Add(await SurveyRun<S_struct_with_ctor_chain>(accelerator));
            r.Add(await SurveyRun<S_with_struct>(accelerator));
            r.Add(await SurveyRun<S_init_props>(accelerator));
            r.Add(await SurveyRun<S_generic_struct>(accelerator));
            r.Add(await SurveyRun<S_nested_generic>(accelerator));
            r.Add(await SurveyRun<S_goto_loops>(accelerator));
            r.Add(await SurveyRun<S_do_while>(accelerator));
            r.Add(await SurveyRun<S_range_loop>(accelerator));
            r.Add(await SurveyRun<S_switch_goto>(accelerator));
            r.Add(await SurveyRun<S_try_finally>(accelerator));
            r.Add(await SurveyRun<S_throw_expr>(accelerator));
            r.Add(await SurveyRun<S_using_struct>(accelerator));
            r.Add(await SurveyRun<S_interlocked_local>(accelerator));
            r.Add(await SurveyRun<S_string_length>(accelerator));
            r.Add(await SurveyRun<S_nameof_>(accelerator));
            r.Add(await SurveyRun<S_sizeof_>(accelerator));
            r.Add(await SurveyRun<S_bitcast>(accelerator));
            r.Add(await SurveyRun<S_math_const>(accelerator));
            r.Add(await SurveyRun<S_convert_>(accelerator));
            r.Add(await SurveyRun<S_saturating>(accelerator));
            r.Add(await SurveyRun<S_timespan>(accelerator));
            r.Add(await SurveyRun<S_complex>(accelerator));
            r.Add(await SurveyRun<S_index_types>(accelerator));
            r.Add(await SurveyRun<S_vector_t>(accelerator));
            r.Add(await SurveyRun<S_guid_equals>(accelerator));
            foreach (var l in r) Console.WriteLine("SURVEY " + accelerator.AcceleratorType + " " + l);
            var bad = r.Where(l => !l.EndsWith(": works")).ToArray(); if (bad.Length > 0) throw new Exception($"{bad.Length} of {r.Count}: " + string.Join(" ;; ", bad));
        });
    }
}
