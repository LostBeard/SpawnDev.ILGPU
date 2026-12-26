// Written by Scripts/ExpressionTests/gen_nested.py 1 64: change the script, not this file.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

#pragma warning disable CS0162, CS0219, CS0675, CS0184, CS1717, CS1718, CS8518, CS8519, CS8520, CS8794 // code that is never reached, a sign that is extended, a test that is always true: it is random

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Random nested expressions against the same method in .NET: values wait on the evaluation stack while choices, assignments, calls, comparisons of records and tuples are computed behind them.
    public abstract partial class BackendTestBase
    {
        public record struct NestPoint(int X, float Y);
        public record struct NestDeep(NestPoint P, long Z, byte B);
        [Flags] public enum NestFlags { None, A = 1, B = 2, C = 4 }
        public struct NestState { public int X; public long Y; public byte Z; public int Add(int v) { X += v; Y ^= v; return X - Z; } public readonly int Peek(int v, long w) => X * v + (int)(Y ^ w); }

        static int NestAdd3(int x, int y, int z) => x - y * 3 + z * 7;
        static int NestMixed(int x, long y, bool z, float w) => z ? x + (int)y : (int)w - x;
        static int NestOut(int x, out int y) { y = x ^ 21; return x + 5; }
        static int NestRef(ref int x, int y) { int old = x; x = y + (old & 3); return old; }
        static int NestIn(in NestDeep d, int x) => d.P.X * x + (int)d.Z;
        static T NestPick<T>(bool first, T x, T y) where T : unmanaged => first ? x : y;
        static bool NestSame<T>(T x, T y) where T : unmanaged, IEquatable<T> => x.Equals(y);
        static int NestHash<T>(T x, int y) where T : unmanaged => y - x.GetHashCode();
        static int NestOrder<T>(T x, T y) where T : unmanaged, IComparable<T> => x.CompareTo(y) < 0 ? 3 : x.CompareTo(y) > 0 ? 5 : 7;
        static int NestKind<T>(T x, int y) where T : unmanaged => x is int i ? i - y : x is long l ? (int)(l >> 3) + y : x is NestPoint { X: > 9 } p ? p.X : typeof(T) == typeof(float) ? y * 2 : y;
        [MethodImpl(MethodImplOptions.NoInlining)] static int NestFar(int x, NestPoint y, long z) => (x & 1) == 0 ? y.X + (int)z : x ^ (int)y.Y;

        static async Task NestCheck(Accelerator accelerator, List<string> wrong, Action<Index1D, ArrayView<int>> kernel, Func<int, int, int> method, int number)
        {
            const int n = 253;
            try
            {
                using var o = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel(kernel)(n, o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>(); int bad = 0, first = -1;
                for (int i = 0; i < n; i++) if (got[i] != method(i % 11 - 2, i * 7 % 23)) { if (first < 0) first = i; bad++; }
                if (bad > 0) wrong.Add($"kernel {number}: {bad} of {n} values differ, the first at {first}: {got[first]}, .NET gives {method(first % 11 - 2, first * 7 % 23)}");
            }
            catch (Exception e) { while (e.InnerException != null) e = e.InnerException; wrong.Add($"kernel {number}: {e.GetType().Name} {(e.Message.Length > 200 ? e.Message[..200] : e.Message).ReplaceLineEndings(" ")}"); }
        }

        static int Nest1(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if ((d with { Z = NestPick((p.X != 3), u, l) }) != ((((NestFlags)((int)l & 7)).HasFlag((NestFlags)(a & 7))) ? (d with { Z = d.Z }) : d))
            {
                for (int n1 = 0; n1 < 2; n1++)
                {
                    (a, b) = (NestPick((a > b), (int)l, a), ((l < 0) ? a : b));
                    t[(d.P switch { { X: > 7 } => c, { Y: < 90f } => 55, _ => t[4] }) & 7] = (int)(d.P.Y * 2f);
                }
                if ((((c, (long)s.Y).Equals((a, (long)l))) ? (int?)(((c & 1) == 0) ? c : c) : null) > (s.X ^ (b).GetHashCode()))
                {
                    u ^= (uint)(s.X = ((s.Z > 9) ? a : s.X));
                    f = (!(((s.Z > 9) ? (int?)s.X : null) > 26));
                }
                else
                {
                    p = p;
                    l = NestPick((!f), (c * (long)t[3]), (t[7] * (long)a));
                }
            }
            for (int n2 = 0; n2 < 4; n2++)
            {
                s.Z = (byte)(40, NestPick((((NestFlags)(a & 7)).HasFlag((NestFlags)(a & 7))), NestPick((a > b), 7L, 7L), (long)(uint)b), (NestMixed((int)l, 7L, f, (d.P.X & 1023)) switch { > 20 => t[d.P.X & 7], 3 or 4 or 5 => NestRef(ref c, t[7]), < -4 => NestOrder(a, b), _ => (b += b) })).Item3;
            }
            u ^= (uint)(((b <= (NestHash((s.X), 48) << (NestRef(ref a, c) & 15))) ? (int?)((((((s.X, l) == (a, (long)a)) ? (int?)NestHash(d, b) : null) > b) ? (int?)NestHash((((a > b) ? p.X : t[4])), (int)(p.Y * 2f)) : null) + s.Add(NestAdd3(t[5], c, b))).GetValueOrDefault(NestFar(NestIn(d, (int)u), ((a > b) ? p : d.P), (s.Y ^= 7L))) : null) + (int)((c / (((int)u & 7) + 1)) * (long)(int)s.Y)).GetValueOrDefault(NestRef(ref b, (c += ((a > b) ? (int)l : b))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel1(Index1D i, ArrayView<int> o) => o[i] = Nest1(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest2(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = (d with { Z = ((t[6] == d.P.X) ? (s.Y ^= (long)a) : l++) });
            t[(a).CompareTo(a) & 7] = ((s.Add(d.P.X) ^ ((c ^ b)).GetHashCode()) + NestAdd3(t[b & 7], ((int)u).CompareTo(p.X), (a << (s.X & 15))));
            (a, b) = (NestOrder(NestPick(((c & 1) == 0), l, l), (((c & 1) == 0) ? d.Z : 7L)), c++);
            (a, b) = (t[1], NestOrder((b = t[0]), s.X));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel2(Index1D i, ArrayView<int> o) => o[i] = Nest2(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest3(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)(NestOut(NestKind((d with { Z = (u + d.Z) }), t[(((l < 0) ? (int?)c : null) ?? -1) & 7]), out int q1) + q1);
            d = new NestDeep(((NestAdd3(c, 40, d.P.X) > ((int)u - s.X)) ? new NestPoint(((f ? (int?)b : null) + b).GetValueOrDefault(a), (t[a & 7] ^= a) & 255) : p), ((long)(uint)NestOrder(u, d.Z) >> (((byte)(s.X + (int)u) + (sbyte)((byte)t[0] + (sbyte)p.X)) & 31)), (byte)(NestAdd3(NestPick((p.X != 3), p.X, d.P.X), t[b & 7], (s.X >>> ((int)u & 15))) + NestFar(b++, new NestPoint(b, b & 255), l++)));
            d = d;
            a ^= ((s.X += ((NestOut((int)l, out int q2) ^ q2) - NestHash(((float)((int)l & 4095)), s.X))) ^ ((long)(uint)Math.Max(NestPick((p.X != 3), c, a), (2 ^ (d.Z).GetHashCode()))).GetHashCode());
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel3(Index1D i, ArrayView<int> o) => o[i] = Nest3(i % 11 - 2, i * 7 % 23);

        static int Nest4(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)Math.Max((NestAdd3(a, a, d.P.X) ^ p.GetHashCode()), c++);
            (a, b) = (NestMixed(a, (f ? 7L : u), (d != d), (NestIn(d, b) & 1023)), Math.Max(NestAdd3(p.X, a, (int)l), (t[a & 7] ^= b)));
            for (int n1 = 0; n1 < 3; n1++)
            {
                u ^= (uint)NestMixed(((byte)b + (sbyte)a), (s.Y << (c & 31)), ((s.X, (long)a) == ((int)l, u)), (((b & 3) switch { 0 => b, 1 => a, 2 => 7, _ => a }) & 1023));
                p = p;
            }
            if ((((byte)s.X + (sbyte)d.P.X), (d.Z << (b & 31))) == (((p.X != 3) ? s.X : s.X), ((int)u * (long)s.X)))
            {
                s.Z = (byte)c++;
            }
            else
            {
                for (int n2 = 0; n2 < 3; n2++)
                {
                    l = (long)(uint)(int)l;
                    d = (d with { Z = u });
                }
            }
            for (int n3 = 0; n3 < 3; n3++)
            {
                p = (p = p);
                if (f = (l < 0)) break;
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel4(Index1D i, ArrayView<int> o) => o[i] = Nest4(i % 11 - 2, i * 7 % 23);

        static int Nest5(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            for (int n1 = 0; n1 < 3; n1++)
            {
                l = (s.Y ^= (long)(uint)(d.P.X >>> ((int)u & 15)));
                (a, b) = (NestAdd3((c += b), ((u >> (41 & 31))).GetHashCode(), s.X), ((d.P with { X = (int)u }) switch { { X: > 7 } => NestMixed(-2, d.Z, f, (d.P.X & 1023)), { Y: < 90f } => (s.X switch { > 20 => t[4], 3 or 4 or 5 => (int)u, < -4 => b, _ => (int)l }), _ => Math.Max(d.P.X, d.P.X) }));
            }
            if ((Math.Min(t[5], (int)u) >>> (s.Add(a) & 15)) is > 3 and < 40)
            {
                l += ((int)(d.P.Y * 2f) * (long)t[NestFar(c, p, s.Y) & 7]--);
            }
            (a, b) = (c, NestOrder(NestHash(((float)((d.P switch { { X: > 7 } => p.X, { Y: < 90f } => a, _ => (int)l }) & 4095)), NestOrder((long)a, d.Z)), s.Add(t[t[0] & 7]--)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel5(Index1D i, ArrayView<int> o) => o[i] = Nest5(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest6(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            for (int n1 = 0; n1 < 4; n1++)
            {
                d = ((NestSame(d.P, p)) ? (d with { Z = u }) : d);
            }
            p = (d.P with { X = (int)(d.P.Y * 2f) });
            s.Z = (byte)(((b ^= c) > 58) ? Math.Min((c + a), ((byte)c + (sbyte)a)) : NestIn(new NestDeep(p, (long)a, (byte)56), Math.Max(s.X, d.P.X)));
            if ((Math.Min(15, -8), (f ? d.Z : l)) == (Math.Max(b, d.P.X), (long)(uint)d.P.X))
            {
                s.Z = (byte)((d != d) ? NestIn(d, s.X) : NestIn(d, 13));
                (a, b) = ((b ^= s.X), NestPick(f, t[1], (int)l));
            }
            else
            {
                s.Z = (byte)(NestAdd3(s.X, (s.Y).GetHashCode(), b), ((a > b) ? d.Z : (long)a), 32).Item1;
            }
            c ^= (a = (((s.Z > 9) && ((c & 1) == 0)) ? (int)u : t[0]));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel6(Index1D i, ArrayView<int> o) => o[i] = Nest6(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest7(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)(((t[(s.X = (int)u) & 7] is > 3 and < 40) ? (int?)(NestOut((int)l++, out int q1) ^ q1) : null) + Math.Max((t[NestRef(ref b, a) & 7] = (t[50 & 7] += b)), (t[NestFar(s.X, p, u) & 7] += ((((c & 1) == 0) ? (int?)b : null) ?? b)))).GetValueOrDefault(NestAdd3((((a > b) ? (int)u : s.X) + ((a > b) ? b : (int)u)), ((float)(NestRef(ref b, (d.P.X >>> (t[1] & 15))) & 4095)).GetHashCode(), NestPick((((c & 1) == 0) && (p.X != 3)), NestHash(d, d.P.X), ++a)));
            (a, b) = ((int)u, (s.Peek((s.X, u, (int)u).Item1, ((s.Z > 9) ? d.Z : u)) / ((NestPick((NestSame(d.P, p)), -8, (t[(int)u & 7] += t[1])) & 7) + 1)));
            if (d != d)
            {
                d = new NestDeep((p = ((s.Z > 9) ? p : p)), (long)(uint)(((c & 1) == 0) ? p.X : a), (byte)((byte)NestOrder(7L, l) + (sbyte)((s.Z > 9) ? b : a)));
            }
            s.Z = (byte)a++;
            (a, b) = (s.X, (t[s.Peek((d.P.X >>> (d.P.X & 15)), (b * (long)t[3])) & 7] = NestAdd3(NestKind((19), b), ((l ^= 7L)).GetHashCode(), NestFar(p.X, p, s.Y))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel7(Index1D i, ArrayView<int> o) => o[i] = Nest7(i % 11 - 2, i * 7 % 23);

        static int Nest8(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = d;
            f = (d != d);
            (a, b) = ((a *= ((f ? (int?)10 : null) ?? a)), NestRef(ref a, NestPick(((c & 1) == 0), p, p).X));
            c ^= (NestOut(s.Add(c), out int q1) + q1);
            f = ((((int)d.Z, (long)(long)(uint)a).Equals((((byte)c + (sbyte)t[5]), (long)(long)(uint)s.X))) && ((s.X is > 3 and < 40) || (f = (s.Z > 9))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel8(Index1D i, ArrayView<int> o) => o[i] = Nest8(i % 11 - 2, i * 7 % 23);

        static int Nest9(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)(t[t[(NestPick(f, a, b)).CompareTo(t[c & 7]++) & 7]-- & 7] ^= NestAdd3(((b ^ ((int)u).GetHashCode()) << ((NestOut(p.X, out int q1) ^ q1) & 15)), ++c, t[(int)(p.Y * 2f) & 7]));
            p = ((new NestDeep(new NestPoint(d.P.X, a & 255), NestPick((l < 0), d.Z, u), (byte)Math.Max(b, 20)) != ((f || (a > b)) ? new NestDeep(p, u, (byte)p.X) : d)) ? (p with { X = Math.Max(NestAdd3(t[2], d.GetHashCode(), a), ((f ? (int?)(int)l : null) ?? c)) }) : p);
            l += ((s.Y ^= (long)(uint)(s.X >> (b & 15))) << (((((s.Z > 9) ? b : (int)u) / ((NestMixed(c, s.Y, ((c & 1) == 0), (d.P.X & 1023)) & 7) + 1))).CompareTo(NestAdd3(Math.Min(p.X, (int)u), NestHash((7L), d.P.X), t[b & 7]--)) & 31));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel9(Index1D i, ArrayView<int> o) => o[i] = Nest9(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest10(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)(NestOut(t[(b + b) & 7], out int q1) ^ q1);
            for (int n2 = 0; n2 < 4; n2++)
            {
                s.Z = (byte)(int)l++;
            }
            p = (p with { X = (NestAdd3((int)l, a, (int)l) / ((Math.Max(c, (int)l) & 7) + 1)) });
            for (int n3 = 0; n3 < 2; n3++)
            {
                for (int n4 = 0; n4 < 2; n4++)
                {
                    t[(int)(long)a & 7] += (int)d.Z;
                    s.Z = (byte)NestAdd3(b, b, c);
                }
                p = (p with { X = (c ^ (s.Y).GetHashCode()) });
            }
            t[((f ? (int?)d.P.X : null) + (int)u).GetValueOrDefault(5) & 7] += p.X;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel10(Index1D i, ArrayView<int> o) => o[i] = Nest10(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest11(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            f = (((NestFlags)(NestMixed(((((d.P.X, (long)u).Equals((d.P.X, (long)u))) ? (int?)NestRef(ref b, (int)l) : null) ?? NestFar((int)u, d.P, l)), (l += (u + (long)a)), ((((a > b) ? (int?)a : null) > 18) || (d.P == d.P)), (a & 1023)) & 7)).HasFlag((NestFlags)(NestHash((NestPick(((l < 0) && (a > b)), (s.Y >> (19 & 31)), (long)(uint)b)), (NestAdd3(s.X, s.X, s.X)).CompareTo(((int)l).CompareTo(p.X))) & 7)));
            d = (d with { Z = ((long)(uint)((s.Z > 9) ? a : d.P.X) >> (NestRef(ref a, NestPick((s.Z > 9), b, b)) & 31)) });
            d = ((NestFar(t[a & 7], p, (d.Z >> (a & 31))) is > 3 and < 40) ? ((Math.Min(s.X, c) is > 3 and < 40) ? d : d) : d);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel11(Index1D i, ArrayView<int> o) => o[i] = Nest11(i % 11 - 2, i * 7 % 23);

        static int Nest12(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = (((a < b) ^ (NestSame(d.P, p))) ? (d with { Z = l++ }) : d);
            f = (NestSame(p, (d.P with { X = NestOrder(l, 7L) })));
            for (int n1 = 0; n1 < 4; n1++)
            {
                t[t[b & 7] & 7] = ((byte)b++ + (sbyte)NestPick((a > b), (int)l, t[5]));
            }
            u ^= (uint)s.Add((int)(p.Y * 2f));
            t[((int)l << (52 & 15)) & 7] = (t[((p == d.P) ? t[c & 7]++ : ((int)l << (a & 15))) & 7] = ((((34, (long)l).Equals((c, (long)u))) ? (int?)(b - b) : null) + ((int)u ^ ((float)(a & 4095)).GetHashCode())).GetValueOrDefault(NestIn(d, s.X)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel12(Index1D i, ArrayView<int> o) => o[i] = Nest12(i % 11 - 2, i * 7 % 23);

        static int Nest13(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            p = p;
            d = d;
            a += p.X;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel13(Index1D i, ArrayView<int> o) => o[i] = Nest13(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest14(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            (a, b) = (((((l < 0) ? (int?)38 : null) ?? d.P.X) << (NestFar((int)l, d.P, (long)a) & 15)), ((d.P.X + a) / ((NestFar(p.X, p, s.Y) & 7) + 1)));
            for (int n1 = 0; n1 < 4; n1++)
            {
                u ^= (uint)(t[(p.X).CompareTo(p.X) & 7] ^= NestPick(((c & 1) == 0), b, b));
                c = NestOrder(NestPick((a > b), p.X, 4), NestPick((s.Z > 9), (int)l, a));
                if (((NestFlags)((int)u & 7)).HasFlag((NestFlags)(b & 7))) break;
            }
            s.Z = (byte)((((p.X != 3) ^ (a > b)) ? t[7] : NestOrder(d.P.X, s.X)), l++, (((a > b) && f) ? NestAdd3(t[4], d.GetHashCode(), b) : (NestOut(c, out int q2) + q2))).Item3;
            l = (NestHash(((l ^= s.Y)), NestIn(d, a)) * (long)NestPick(((d.P.X, (long)d.Z).Equals((a, (long)d.Z))), s.Peek(28, u), s.Peek(a, (long)a)));
            p = (p with { X = NestPick((!f), (p = d.P), new NestPoint((int)l, c & 255)).X });
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel14(Index1D i, ArrayView<int> o) => o[i] = Nest14(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest15(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)b;
            s.Z = (byte)(((a += NestIn(d, b)) / ((t[((p.X != 3) ? t[6] : p.X) & 7]++ & 7) + 1)) >> (NestPick((!(p == d.P)), new NestPoint(((byte)a + (sbyte)s.X), NestOrder(d.Z, 7L) & 255), p).X & 15));
            for (int n1 = 0; n1 < 4; n1++)
            {
                s.Z = (byte)((int)u & NestAdd3((int)(p.Y * 2f), ((t[p.X & 7] = c)).GetHashCode(), ((((c & 1) == 0) ? (int?)t[4] : null) + b).GetValueOrDefault(a)));
                t[Math.Min(p.X, d.P.X) & 7] += NestAdd3(((p with { X = b }) switch { { X: > 7 } => NestOrder(p.X, b), { Y: < 90f } => NestHash(((float)(p.X & 4095)), p.X), _ => NestIn(d, c) }), (((int)u, l, t[2]).Item1 >>> (NestMixed(a, (long)a, (s.Z > 9), (t[1] & 1023)) & 15)), NestHash(((3).CompareTo(b)), t[t[5] & 7]++));
            }
            d = ((NestSame((p with { X = (((l < 0) ? (int?)c : null) + a).GetValueOrDefault(a) }), new NestPoint(((byte)18 + (sbyte)t[5]), NestIn(d, s.X) & 255))) ? (d with { Z = (NestMixed(a, (long)a, (s.Z > 9), (d.P.X & 1023)) * (long)NestKind(((float)(a & 4095)), p.X)) }) : d);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel15(Index1D i, ArrayView<int> o) => o[i] = Nest15(i % 11 - 2, i * 7 % 23);

        static int Nest16(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)(t[t[++a & 7]-- & 7] ^= NestPick((d.P.X < t[6]), (d.P with { X = p.X }), (p = d.P)).X);
            s.Z = (byte)Math.Max(((byte)(39 switch { > 20 => t[4], 3 or 4 or 5 => a, < -4 => (int)u, _ => s.X }) + (sbyte)t[a & 7]), (Math.Min(p.X, (int)l), l++, NestPick((l < 0), s.X, (int)l)).Item1);
            for (int n1 = 0; n1 < 2; n1++)
            {
                f = (!((p.X != 3) && (l < 0)));
                l = (NestAdd3((int)u, d.GetHashCode(), a) * (long)NestKind((s.Y), a));
            }
            u ^= (uint)(NestPick((NestSame(b, a)), (p = d.P), new NestPoint(a, c & 255)).X).CompareTo(--c);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel16(Index1D i, ArrayView<int> o) => o[i] = Nest16(i % 11 - 2, i * 7 % 23);

        static int Nest17(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            t[(((p.X != 3) ? (int?)25 : null) + (int)l).GetValueOrDefault(a) & 7] += s.Add(NestIn(d, t[NestAdd3(a, (b).GetHashCode(), b) & 7]));
            t[(s.X << (p.X & 15)) & 7] = (int)(p.Y * 2f);
            p = (p = (p with { X = NestIn(((s.Z > 9) ? d : d), NestAdd3(a, p.GetHashCode(), s.X)) }));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel17(Index1D i, ArrayView<int> o) => o[i] = Nest17(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest18(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            b = Math.Min((NestPick((l < 0), d.P, p).X).CompareTo(NestIn(d, (int)u)), (int)u);
            d = d;
            d = (d with { Z = (s.Y ^= ((long)a << (c & 31))) });
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel18(Index1D i, ArrayView<int> o) => o[i] = Nest18(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest19(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            for (int n1 = 0; n1 < 3; n1++)
            {
                for (int n2 = 0; n2 < 4; n2++)
                {
                    t[d.P.X & 7] = (a - ((f ? (int?)p.X : null) + d.P.X).GetValueOrDefault(s.X));
                }
                u ^= (uint)NestKind(((int)(p.Y * 2f)), NestPick((NestSame(p, d.P)), p, (((c & 1) == 0) ? p : p)).X);
            }
            d = new NestDeep(new NestPoint((t[s.Add(7) & 7] += (NestOut(a, out int q3) + q3)), (((((c & 1) == 0) && ((c & 1) == 0)) ? (int?)((int)l >>> (p.X & 15)) : null) + (b *= (int)u)).GetValueOrDefault(NestOrder(s.Y, u)) & 255), l++, (byte)b--);
            s.Z = (byte)(a++ - NestOrder((p switch { { X: > 7 } => ((s.Z > 9) ? (int)l : t[1]), { Y: < 90f } => NestFar(t[6], d.P, d.Z), _ => ((byte)c + (sbyte)s.X) }), s.Add(NestAdd3(b, (int)u, s.X))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel19(Index1D i, ArrayView<int> o) => o[i] = Nest19(i % 11 - 2, i * 7 % 23);

        static int Nest20(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            p = (p = p);
            l += l++;
            for (int n1 = 0; n1 < 4; n1++)
            {
                (a, b) = (NestIn(d, d.P.X), a--);
            }
            p = p;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel20(Index1D i, ArrayView<int> o) => o[i] = Nest20(i % 11 - 2, i * 7 % 23);

        static int Nest21(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)(((((((NestFlags)((c ^= -9) & 7)).HasFlag((NestFlags)(NestPick((a > b), p, d.P).X & 7))) ? (int?)Math.Max(NestOrder(t[7], t[2]), --a) : null) > NestMixed(NestOrder(c, (int)u), (s.Y << (d.P.X & 31)), ((a > b) || (s.Z > 9)), (NestKind((a), t[4]) & 1023))) ? (int?)((NestPick((s.Z > 9), p, p).X, l++, (t[c & 7] += 20)).Item3, (NestAdd3(p.X, (b).GetHashCode(), (int)u) * (long)NestMixed(33, (long)a, (a > b), (t[5] & 1023))), t[(s.X - (int)l) & 7]++).Item3 : null) ?? ((new NestDeep(d.P, s.Y, (byte)(int)l) != (d with { Z = 7L })) ? c : t[(int)l & 7]++));
            for (int n1 = 0; n1 < 3; n1++)
            {
                d = new NestDeep(p, l++, (byte)((b >> (a & 15)) | (NestOut(s.X, out int q2) - q2)));
                s.Z = (byte)NestMixed(((byte)(0 / ((c & 7) + 1)) + (sbyte)(((l < 0) ? (int?)b : null) + a).GetValueOrDefault((int)l)), (s.Y ^= (f ? s.Y : u)), (((int)u).CompareTo(t[5]) is > 3 and < 40), (a-- & 1023));
                if (f = (l < 0)) break;
            }
            f = (NestSame(new NestPoint(Math.Max(NestPick(((c & 1) == 0), t[6], b), NestAdd3(b, ((float)(s.X & 4095)).GetHashCode(), t[3])), (((((int)u, d.Z) == (p.X, (long)a)) ? (int?)NestOrder((long)a, d.Z) : null) + (t[c & 7] = a)).GetValueOrDefault(t[(int)u & 7]++) & 255), (p = (p = (p with { X = t[7] })))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel21(Index1D i, ArrayView<int> o) => o[i] = Nest21(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest22(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)(b *= --b);
            f = (((!(l < 0)) ? (p with { X = s.X }) : (d.P with { X = s.X })) == (p with { X = (s.X += c) }));
            if ((7L != s.Y) ^ ((b, s.Y) == (b, d.Z)))
            {
                s.Z = (byte)(int)u;
                a += t[(t[2], s.Y, d.P.X).Item1 & 7];
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel22(Index1D i, ArrayView<int> o) => o[i] = Nest22(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest23(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            b = (a *= ((s.X = (((l < 0) ? (int?)(int)l : null) + p.X).GetValueOrDefault(a)) >> (42 & 15)));
            if (new NestDeep((p with { X = (int)l }), (d.Z + 7L), (byte)++b) != new NestDeep((d.P with { X = a }), (d.Z << (b & 31)), (byte)NestOrder(l, l)))
            {
                u ^= (uint)(t[NestAdd3((f ? c : 29), new NestDeep(d.P, 7L, (byte)s.X).GetHashCode(), NestHash(d, s.X)) & 7] ^= NestKind((d with { Z = (long)a }), (t[p.X & 7] ^= 36)));
                for (int n1 = 0; n1 < 4; n1++)
                {
                    f = (((NestFlags)((t[a & 7] += s.X) & 7)).HasFlag((NestFlags)((47 - (int)u) & 7)));
                }
            }
            else
            {
                p = (p = new NestPoint(t[b & 7], Math.Max(c, a) & 255));
                for (int n2 = 0; n2 < 3; n2++)
                {
                    f = ((f = (p.X != 3)) ^ (NestSame(d.P, d.P)));
                    if (NestSame(p, d.P)) continue;
                }
            }
            p = (p with { X = (t[NestPick((((int)u, (long)l).Equals((b, (long)l))), ((s.Z > 9) ? d.P : d.P), p).X & 7] ^= s.Add(NestPick(f, b, a))) });
            l = (NestPick((d != (f ? d : d)), ((NestSame(p, p)) ? ((s.Z > 9) ? p : d.P) : (d.P with { X = (int)l })), new NestPoint(NestOrder(d.Z, (long)a), NestMixed(d.P.X, (long)a, (p.X != 3), (a & 1023)) & 255)).X * (long)(int)u);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel23(Index1D i, ArrayView<int> o) => o[i] = Nest23(i % 11 - 2, i * 7 % 23);

        static int Nest24(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            (a, b) = (NestMixed(s.Add((int)l), l++, ((l < 0) ^ (p.X != 3)), ((c / ((59 & 7) + 1)) & 1023)), ((((NestFlags)(p.X & 7)).HasFlag((NestFlags)(p.X & 7))) ? (t[46 & 7] ^= a) : (b *= c)));
            u ^= (uint)NestHash((NestMixed(NestIn(d, p.X), l++, (7L >= (long)a), (s.Peek(0, s.Y) & 1023))), (NestPick((s.Z > 9), b, p.X) ^ new NestPoint(a, b & 255).GetHashCode()));
            u ^= (uint)t[(int)l & 7];
            s.Z = (byte)NestOrder((((s.Z > 9) || ((c & 1) == 0)) ? (l += d.Z) : NestPick((p.X != 3), 7L, l)), ((long)(uint)c * (s.Y ^= u)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel24(Index1D i, ArrayView<int> o) => o[i] = Nest24(i % 11 - 2, i * 7 % 23);

        static int Nest25(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if (new NestDeep(new NestPoint(a, a & 255), l++, (byte)((p.X & 3) switch { 0 => a, 1 => b, 2 => 18, _ => a })) != new NestDeep((p = d.P), (long)(uint)s.X, (byte)(((c & 1) == 0) ? c : c)))
            {
                u ^= (uint)NestAdd3((s.Add(5)).CompareTo(t[(int)l & 7]++), p.GetHashCode(), NestPick((NestSame(d.P, d.P)), ++a, NestOrder(s.Y, u)));
                c += Math.Min(((byte)NestFar(b, p, d.Z) + (sbyte)(s.X += p.X)), Math.Max((((p.X != 3) ? (int?)b : null) + c).GetValueOrDefault(5), d.P.X));
            }
            else
            {
                u ^= (uint)(c = ((((d.P.X, (long)s.Y).Equals((a, (long)s.Y))) ? (int?)a-- : null) ?? Math.Max(d.P.X, 44)));
                p = new NestPoint(NestAdd3(Math.Min((int)u, c), (t[4] / ((s.X & 7) + 1)), a), ((d.P == d.P) ? (((a > b) ? (int?)a : null) + b).GetValueOrDefault(a) : NestKind((a), s.X)) & 255);
            }
            for (int n1 = 0; n1 < 2; n1++)
            {
                s.Z = (byte)NestOrder(((s.Y ^= (long)a) << (NestAdd3(s.X, p.GetHashCode(), a) & 31)), (l += (d.Z >> (a & 31))));
            }
            a = s.Add((c = s.Peek(NestOrder(t[7], c), (long)(uint)p.X)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel25(Index1D i, ArrayView<int> o) => o[i] = Nest25(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest26(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)a;
            d = (d with { Z = (NestOrder(b, b) * (long)(s.X, l, a).Item1) });
            for (int n1 = 0; n1 < 4; n1++)
            {
                if (f = f)
                {
                    s.Z = (byte)NestKind(((float)(t[4] & 4095)), (int)l);
                    f = (u < l);
                }
                else
                {
                    s.Z = (byte)(a / ((b & 7) + 1));
                }
            }
            (a, b) = (((int)(d.P.Y * 2f) / (((c ^ a) & 7) + 1)), (s.X = NestPick(f, a, t[6])));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel26(Index1D i, ArrayView<int> o) => o[i] = Nest26(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest27(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l += (long)(uint)NestMixed(s.Add(Math.Max((int)u, b)), (long)(uint)NestAdd3(b, ((float)(a & 4095)).GetHashCode(), -4), (((f ? (int?)a : null) > b) && (7L != u)), (s.Add(t[a & 7]) & 1023));
            d = (d with { Z = ((((b, (long)u).Equals((c, (long)(long)a))) ? (l += 7L) : NestPick(f, (long)a, (long)a)) * ((d.P.X, u, (int)l).Item1 * (long)(t[d.P.X & 7] += (int)l))) });
            t[NestRef(ref c, t[1]) & 7] = NestAdd3((((f = (t[7] is > 3 and < 40)) ? (int?)s.Add((int)s.Y) : null) ?? c--), (int)u, (NestOut(Math.Min((a = d.P.X), (p.X ^ d.P.X)), out int q1) + q1));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel27(Index1D i, ArrayView<int> o) => o[i] = Nest27(i % 11 - 2, i * 7 % 23);

        static int Nest28(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)((int)(d.P.Y * 2f) ^ (t[(t[(int)l & 7] += (int)u) & 7]--).GetHashCode());
            d = ((((NestFlags)((t[t[7] & 7] += p.X) & 7)).HasFlag((NestFlags)(Math.Max(p.X, b) & 7))) ? ((!(a > b)) ? new NestDeep(d.P, l, (byte)b) : d) : d);
            if (!((int)u < c))
            {
                (a, b) = ((t[5], l, b).Item3, s.Peek((int)l, 7L));
                d = d;
            }
            c = (NestMixed(NestKind(d.P, 52), ((long)a - d.Z), (((c & 1) == 0) ^ f), (NestMixed((int)u, l, (a > b), (a & 1023)) & 1023)) / ((t[t[9 & 7]++ & 7] & 7) + 1));
            if ((((NestFlags)(s.X & 7)).HasFlag((NestFlags)(t[4] & 7))) ^ (d != d))
            {
                s.Z = (byte)(int)(l * (long)a);
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel28(Index1D i, ArrayView<int> o) => o[i] = Nest28(i % 11 - 2, i * 7 % 23);

        static int Nest29(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = new NestDeep((p with { X = NestPick((((c & 1) == 0) || f), (p.X | b), NestHash((d.P.X), d.P.X)) }), ((l = l++) + (s.Y ^= (d.P.X * (long)(int)u))), (byte)NestPick((p == ((p.X != 3) ? p : p)), (int)(p.Y * 2f), s.X));
            f = ((((((int)l, (long)a) == ((int)u, 7L)) && ((s.Z > 9) || ((c & 1) == 0))) && (!(d != d))) || ((a--, (long)(uint)((byte)a + (sbyte)a)) == ((NestHash(d, b) - ++b), ((l ^= s.Y) >> (NestFar(b, d.P, 7L) & 31)))));
            for (int n1 = 0; n1 < 3; n1++)
            {
                s.Z = (byte)(((NestSame(d.P.X, (int)u)) ? (d.P with { X = a }) : new NestPoint(c, b & 255)) switch { { X: > 7 } => (NestOrder(s.X, c), (f ? (long)a : l), a).Item1, { Y: < 90f } => NestMixed(((l < 0) ? c : d.P.X), ((a > b) ? l : l), ((a > b) ^ ((c & 1) == 0)), ((((l < 0) ? (int?)a : null) + t[3]).GetValueOrDefault(c) & 1023)), _ => b });
                for (int n2 = 0; n2 < 3; n2++)
                {
                    f = (new NestPoint(s.X, d.P.X & 255) == (p with { X = (int)l }));
                }
            }
            f = (NestSame(p, (d.P with { X = c })));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel29(Index1D i, ArrayView<int> o) => o[i] = Nest29(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest30(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l = (l = (l = (t[0] * (long)a)));
            d = (d with { Z = (l++ + (b * (long)(int)l)) });
            p = new NestPoint((a -= (t[0] | a)), (t[2] / (((NestOut(a, out int q1) + q1) & 7) + 1)) & 255);
            u ^= (uint)b;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel30(Index1D i, ArrayView<int> o) => o[i] = Nest30(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest31(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if ((((s.X).CompareTo(-4), (s.Y ^= (long)a)) == (((int)l ^ ((int)u).GetHashCode()), (l += u))) ^ ((s.Y >> (a & 31)) != (s.X * (long)44)))
            {
                u ^= (uint)(NestPick((NestSame(d.P, p)), --c, (f ? p.X : d.P.X)) / (((int)(p.Y * 2f) & 7) + 1));
            }
            u ^= (uint)(Math.Max((s.Add(t[7]) - (b >> (3 & 15))), NestIn((f ? d : d), s.Peek(a, u))), (l = (l ^= (l += u))), NestHash((p = (d.P with { X = s.X })), NestFar(NestOrder(1, t[3]), ((p.X != 3) ? d.P : d.P), (long)(uint)b))).Item1;
            u ^= (uint)((NestOut((b += ((byte)b + (sbyte)a)), out int q1) + q1) & ((b, (l ^= (long)a), (b, u, b).Item3).Item3 << (NestIn(d, (d.P.X ^ 49)) & 15)));
            u ^= (uint)NestIn(d, NestHash((((byte)NestRef(ref a, a) + (sbyte)(b = t[1]))), (s.X += ((((c & 1) == 0) ? (int?)(int)u : null) ?? p.X))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel31(Index1D i, ArrayView<int> o) => o[i] = Nest31(i % 11 - 2, i * 7 % 23);

        static int Nest32(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            t[NestMixed(d.P.X, d.Z, (l < 0), (d.P.X & 1023)) & 7] += s.Add(((byte)((byte)a + (sbyte)b) + (sbyte)++b));
            for (int n1 = 0; n1 < 4; n1++)
            {
                p = (p = ((s.Z > 9) ? p : d.P));
                a += NestFar(a, ((p.X != 3) ? p : p), ((l < 0) ? (long)a : u));
            }
            if ((f ? l : l) >= (7L >> ((int)u & 31)))
            {
                d = new NestDeep((d.P with { X = c }), (b * (long)p.X), (byte)(b -= a));
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel32(Index1D i, ArrayView<int> o) => o[i] = Nest32(i % 11 - 2, i * 7 % 23);

        static int Nest33(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if (((NestSame(p, d.P)) ? ((l < 0) ? d : d) : d) != ((u < d.Z) ? ((l < 0) ? d : d) : d))
            {
                f = (NestSame(p, (((p.X != 3) && (p.X != 3)) ? p : ((l < 0) ? d.P : p))));
            }
            l = ((NestPick((((p.X != 3) ? (int?)a : null) > p.X), (l ^= (long)a), (s.Y ^= d.Z)) * (l += (s.Y ^= d.Z))) ^ (l = ((t[(int)u & 7] += a) * (long)NestKind(((float)(b & 4095)), d.P.X))));
            p = p;
            (a, b) = (Math.Min(NestOrder((l += 7L), NestPick(((c & 1) == 0), u, d.Z)), NestMixed(NestMixed(s.X, s.Y, f, (t[6] & 1023)), (d.Z >> (b & 31)), (f || (p.X != 3)), ((b, s.Y, b).Item3 & 1023))), t[++c & 7]);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel33(Index1D i, ArrayView<int> o) => o[i] = Nest33(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest34(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l += (long)(uint)NestOrder(t[(int)l & 7], ++a);
            l += (l = (s.Y ^= (s.Y ^= l)));
            u ^= (uint)(((NestPick((a > b), s.Y, (long)a) >= ((s.Z > 9) ? u : s.Y)) ? (int?)Math.Min(NestFar(b, p, d.Z), ((s.Z > 9) ? t[2] : d.P.X)) : null) + c).GetValueOrDefault(NestHash(((long)(uint)t[5]), s.Peek(d.P.X, (long)a)));
            if ((((s.Z > 9) ? (int?)a : null) > s.X) && ((b, s.Y) == (a, (long)a)))
            {
                s.Z = (byte)NestPick(((d.P.X, (long)d.Z).Equals((43, (long)s.Y))), (p = d.P), (p with { X = a })).X;
                f = (((!f) ? (int?)(int)(d.P.Y * 2f) : null) > (c ^ t[0]));
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel34(Index1D i, ArrayView<int> o) => o[i] = Nest34(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest35(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            (a, b) = (NestAdd3(NestIn(d, NestRef(ref c, a)), (int)(d.P.Y * 2f), (((((p.X != 3) ? (int?)a : null) ?? 5) & 3) switch { 0 => a, 1 => (s.X += a), 2 => (int)(p.Y * 2f), _ => NestFar(a, d.P, s.Y) })), NestKind((d with { Z = ((s.Z > 9) ? 7L : u) }), ((((((c & 1) == 0) ? (int?)a : null) > a) ? (int?)((int)l ^ b) : null) ?? NestIn(d, (int)l))));
            f = (((NestFlags)(Math.Min(Math.Min(NestFar(a, d.P, l), ((b & 3) switch { 0 => c, 1 => c, 2 => b, _ => b })), (NestAdd3(b, d.P.GetHashCode(), b) + NestHash(d, t[0]))) & 7)).HasFlag((NestFlags)(NestAdd3(((int)l).CompareTo(NestFar(p.X, d.P, l)), (p = p).GetHashCode(), NestPick(((p.X != 3) || ((c & 1) == 0)), (p = d.P), p).X) & 7)));
            if (((d.P == p) ? (p with { X = b }) : (p = p)) == new NestPoint(a--, (int)(p.Y * 2f) & 255))
            {
                f = (((f ^ (p.X != 3)) ? ((a > b) ? d : d) : d) != (((l < 0) || (s.Z > 9)) ? (d with { Z = l }) : d));
            }
            else
            {
                t[(int)(p.Y * 2f) & 7] += (s.Peek(((f ? (int?)(int)u : null) ?? d.P.X), (long)(uint)(int)u) ^ ((long)(uint)NestFar(b, d.P, d.Z)).GetHashCode());
            }
            for (int n1 = 0; n1 < 4; n1++)
            {
                s.Z = (byte)NestPick(((NestSame(d.P, d.P)) || ((p.X != 3) && (a > b))), (d.P with { X = t[p.X & 7]-- }), new NestPoint(NestHash(p, t[2]), s.X & 255)).X;
                if (NestIn(d, (int)l) > ((a > b) ? p.X : (int)u))
                {
                    (a, b) = (NestFar(t[3], d.P, 7L), (25).CompareTo(a));
                }
                else
                {
                    a ^= (s.Add(t[4]) / ((NestAdd3((int)u, p.X, a) & 7) + 1));
                }
            }
            l = (NestPick((((s.Z > 9) && (a > b)) ^ (d.P == d.P)), (NestPick((p.X != 3), l, l) * (((c & 1) == 0) ? l : (long)a)), NestPick(((p.X != 3) || (a > b)), l++, (l >> (s.X & 31)))) ^ (((d.Z * u) << (s.Peek(p.X, (long)a) & 31)) << (a & 31)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel35(Index1D i, ArrayView<int> o) => o[i] = Nest35(i % 11 - 2, i * 7 % 23);

        static int Nest36(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l = (((l += u) + ((long)a * l)) << (t[NestOrder((long)a, s.Y) & 7] & 31));
            f = ((NestAdd3(d.P.X, 29, d.P.X) <= ++a) ^ ((l < d.Z) ^ (((NestFlags)(a & 7)).HasFlag((NestFlags)(c & 7)))));
            if ((a == d.P.X) ^ ((p.X != 3) ^ f))
            {
                l += (l = (s.Y ^= u));
                l = (l = (s.Y ^= d.Z));
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel36(Index1D i, ArrayView<int> o) => o[i] = Nest36(i % 11 - 2, i * 7 % 23);

        static int Nest37(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            (a, b) = (NestOrder((s.Y ^= (a * (long)d.P.X)), (long)(uint)c++), NestOrder(((u << ((int)l & 31)) - (long)(uint)t[6]), (l++ << (NestOrder(u, (long)a) & 31))));
            d = d;
            for (int n1 = 0; n1 < 3; n1++)
            {
                b ^= ((int)((int)l * (long)t[6]) / (((t[(t[p.X & 7] ^= a) & 7] = NestKind(((float)(p.X & 4095)), b)) & 7) + 1));
                f = (f = ((b < b) || ((-7, (long)(long)a).Equals((t[2], (long)7L)))));
            }
            s.Z = (byte)NestFar(NestPick(((p = p) == (f ? p : d.P)), s.X, ((byte)NestAdd3(t[3], t[3], a) + (sbyte)NestOrder(p.X, d.P.X))), new NestPoint(((f ? a : (int)u) ^ NestFar(d.P.X, d.P, 7L)), (p switch { { X: > 7 } => (b -= p.X), { Y: < 90f } => (5 + a), _ => NestFar(d.P.X, d.P, l) }) & 255), (((NestAdd3(t[3], p.GetHashCode(), (int)u), ((l < 0) ? 7L : l)) == (NestAdd3(t[6], p.GetHashCode(), t[2]), ((long)a >> (c & 31)))) ? (l += (s.X * (long)p.X)) : NestPick((((NestFlags)(b & 7)).HasFlag((NestFlags)(b & 7))), l++, (14 * (long)b))));
            b += (s.X += (--a >> (((int)s.Y, (u >> (a & 31)), NestOrder(d.Z, s.Y)).Item1 & 15)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel37(Index1D i, ArrayView<int> o) => o[i] = Nest37(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest38(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            p = p;
            a += NestKind((d with { Z = ((s.Z > 9) ? l : 7L) }), (int)(d.P.Y * 2f));
            u ^= (uint)NestMixed(NestRef(ref b, NestHash((a), a)), (s.Y ^= (s.Y ^= s.Y)), (((NestSame(c, 22)) ? (int?)((byte)c + (sbyte)56) : null) > NestAdd3(a, (7L).GetHashCode(), b)), (c-- & 1023));
            (a, b) = (((((l < 0) || f) ? (int?)(b, s.Y, (int)l).Item1 : null) + NestPick(f, 14, b)).GetValueOrDefault(NestPick(((c & 1) == 0), d.P, d.P).X), Math.Max(NestRef(ref b, (int)u), NestFar(b, p, (long)a)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel38(Index1D i, ArrayView<int> o) => o[i] = Nest38(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest39(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = (d with { Z = ((long)(uint)t[c & 7]-- * (l = (s.X * (long)t[5]))) });
            a ^= (int)l;
            (a, b) = (NestOrder((NestAdd3(d.P.X, ((float)(d.P.X & 4095)).GetHashCode(), p.X)).CompareTo(((l < 0) ? -5 : b)), (t[NestAdd3(s.X, (s.Y).GetHashCode(), d.P.X) & 7] += Math.Min(-8, (int)l))), b--);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel39(Index1D i, ArrayView<int> o) => o[i] = Nest39(i % 11 - 2, i * 7 % 23);

        static int Nest40(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)(Math.Min(NestAdd3(59, b, d.P.X), (int)(p.Y * 2f)), NestPick((b is > 3 and < 40), l++, (u >> ((int)l & 31))), b).Item3;
            f = ((NestOut(NestPick((p.X != 3), p, p).X, out int q1) + q1) is > 3 and < 40);
            f = (((s.X <= b) ? (d with { Z = s.Y }) : d) != ((p.X is > 3 and < 40) ? d : d));
            t[b & 7] = Math.Min(s.Add(Math.Max(b, a)), (t[d.P.X & 7]).CompareTo(b));
            if (p == p)
            {
                d = (d with { Z = (l += d.Z) });
                s.Z = (byte)NestKind(((p.X != 3) ? d : d), --a);
            }
            else
            {
                (a, b) = (NestPick(((c & 1) == 0), a, (int)u), NestOrder(s.Y, d.Z));
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel40(Index1D i, ArrayView<int> o) => o[i] = Nest40(i % 11 - 2, i * 7 % 23);

        static int Nest41(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l += ((s.Y ^= NestPick((((s.Z > 9) ? (int?)(int)u : null) > t[4]), ((p.X != 3) ? d.Z : u), (l ^= (long)a))) << (--c & 31));
            a = s.Peek((int)(p.Y * 2f), ((f = (d.Z != l)) ? (long)(uint)((l < 0) ? 10 : b) : l++));
            t[NestKind(((float)(a & 4095)), b) & 7] += Math.Min((((((a > b) ? (int?)a : null) ?? a) ^ (l++).GetHashCode()), ((long)(uint)p.X << (NestOrder((long)a, (long)a) & 31)), NestOrder(NestPick((p.X != 3), 36, (int)l), p.X)).Item3, NestOrder(((((NestFlags)(p.X & 7)).HasFlag((NestFlags)(p.X & 7))) ? NestPick((a > b), (long)a, l) : NestPick((p.X != 3), 7L, (long)a)), ((d.Z + d.Z) << (c & 31))));
            if (NestPick((a is > 3 and < 40), NestPick((p.X != 3), d.P, d.P).X, NestOrder(7L, u)) > (NestKind(((int)u), c) ^ (a, u, (int)l).Item1))
            {
                f = (((NestFlags)(NestAdd3(((int)u switch { > 20 => b, 3 or 4 or 5 => c, < -4 => b, _ => d.P.X }), ((float)(t[(int)u & 7] & 4095)).GetHashCode(), b) & 7)).HasFlag((NestFlags)(NestPick((7L < u), new NestPoint(p.X, s.X & 255), p).X & 7)));
                f = (NestSame(NestMixed((t[b & 7] ^= d.P.X), (l ^= s.Y), (p == d.P), ((NestOut(17, out int q1) + q1) & 1023)), NestFar(NestIn(d, (int)u), (p = d.P), (l ^= d.Z))));
            }
            else
            {
                a ^= NestKind((d with { Z = (7L >> (d.P.X & 31)) }), (((int)u + (int)u)).CompareTo(b--));
            }
            a += (int)l;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel41(Index1D i, ArrayView<int> o) => o[i] = Nest41(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest42(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = d;
            p = (d.P with { X = NestPick((d != d), NestPick((a > b), a, a), ((int)l / ((b & 7) + 1))) });
            a += b;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel42(Index1D i, ArrayView<int> o) => o[i] = Nest42(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest43(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            f = ((new NestPoint(t[a & 7], (((p.X != 3) ? (int?)c : null) + t[1]).GetValueOrDefault(p.X) & 255) == p) && (NestOrder(NestPick((a > b), l, 7L), (s.Y ^= u)) <= (((d.P == d.P) ? (int?)(int)l : null) ?? (s.X = b))));
            if ((NestSame(((((c & 1) == 0) ? (int?)a : null) ?? (int)u), NestRef(ref a, c))) || (((NestFlags)(NestRef(ref a, 5) & 7)).HasFlag((NestFlags)((t[3] / (((int)u & 7) + 1)) & 7))))
            {
                p = new NestPoint(c, (((byte)b + (sbyte)a) + Math.Max(a, s.X)) & 255);
                if (21 < s.Add(c))
                {
                    (a, b) = (NestOrder(t[6], (int)u), (d.P.X / ((a & 7) + 1)));
                }
                else
                {
                    d = (d with { Z = (s.Y * s.Y) });
                    p = ((f = (p.X != 3)) ? new NestPoint(c, (int)l & 255) : (d.P with { X = 44 }));
                }
            }
            else
            {
                for (int n1 = 0; n1 < 3; n1++)
                {
                    d = new NestDeep((((c & 1) == 0) ? p : p), ((long)a >> (t[0] & 31)), (byte)(a / (((int)l & 7) + 1)));
                    s.Z = (byte)NestMixed((t[a & 7] += b), (b * (long)(int)u), (f = (p.X != 3)), (s.Add(c) & 1023));
                }
            }
            c = NestOrder(((d != new NestDeep(p, s.Y, (byte)(int)l)) ? (s.Y ^= (s.Y ^= (long)a)) : ((p.X * (long)(int)u) ^ (d.Z + l))), (l = (NestOrder(38, (int)l) * (long)a)));
            p = new NestPoint(NestOrder((((int)u >> (a & 15)) ^ d.GetHashCode()), NestHash(((float)((c >> (a & 15)) & 4095)), a--)), (int)(s.Y ^= (l ^= s.Y)) & 255);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel43(Index1D i, ArrayView<int> o) => o[i] = Nest43(i % 11 - 2, i * 7 % 23);

        static int Nest44(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l = (long)(uint)++a;
            p = (p = (d.P with { X = b++ }));
            for (int n1 = 0; n1 < 4; n1++)
            {
                (a, b) = (NestKind(((int)l), (int)l), ((p.X != 3) ? c : t[3]));
                if ((s.Z > 9) ^ (s.Z > 9))
                {
                    t[(int)l & 7] = ++c;
                    t[t[a & 7] & 7] += d.P.X;
                }
            }
            for (int n2 = 0; n2 < 3; n2++)
            {
                p = p;
            }
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel44(Index1D i, ArrayView<int> o) => o[i] = Nest44(i % 11 - 2, i * 7 % 23);

        static int Nest45(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l += l++;
            if ((((d != d) ? NestAdd3(d.P.X, b, 12) : NestPick(((c & 1) == 0), t[6], b)), (long)(long)(uint)s.X).Equals(((t[s.Peek((int)l, d.Z) & 7] ^= ((int)u switch { > 20 => p.X, 3 or 4 or 5 => p.X, < -4 => d.P.X, _ => p.X })), (long)(s.Y ^= (d.Z >> ((int)u & 31))))))
            {
                t[NestAdd3(d.P.X, p.GetHashCode(), (int)l) & 7] = (int)(d.P.Y * 2f);
                if ((d with { Z = 7L }) != d)
                {
                    t[(int)(d.P.Y * 2f) & 7] += (t[17 & 7] += (((c & 1) == 0) ? s.X : a));
                    u ^= (uint)(NestPick((a > b), p.X, d.P.X) ^ (b ^ (d.Z).GetHashCode()));
                }
                else
                {
                    (a, b) = (NestIn(d, (int)l), (s.X = (int)l));
                }
            }
            else
            {
                f = (!(((b, (long)l).Equals((s.X, (long)d.Z))) || ((s.X, s.Y) == ((int)l, u))));
            }
            if ((NestSame((int)(p.Y * 2f), NestFar((int)l, p, s.Y))) ^ ((NestFar(b, p, (long)a), NestPick(((c & 1) == 0), 7L, l)) == (NestPick(((c & 1) == 0), p.X, s.X), NestPick(f, s.Y, 7L))))
            {
                s.Z = (byte)NestRef(ref c, s.Peek((int)u, (l += s.Y)));
                if ((s.Peek(d.P.X, l), (long)(a * (long)s.X)).Equals(((t[2] - -8), (long)(s.Y << (b & 31)))))
                {
                    u ^= (uint)s.Add(NestHash((p.X), p.X));
                }
            }
            t[(d.P.X * s.X) & 7] = (((++b, (s.Y ^= (s.Y - (long)a))) == (s.Peek(NestHash((b), (int)u), (long)(uint)a), (l += ((s.Z > 9) ? (long)a : s.Y)))) ? (t[(d.P.X ^ d.P.GetHashCode()) & 7]-- << (NestIn((d with { Z = s.Y }), NestKind(d, a)) & 15)) : NestOrder((long)(uint)NestOrder(u, s.Y), ((l = l) * (((c & 1) == 0) ? l : s.Y))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel45(Index1D i, ArrayView<int> o) => o[i] = Nest45(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest46(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            t[(a / ((c & 7) + 1)) & 7] = ((c++).CompareTo(--c) switch { > 20 => NestRef(ref a, t[a & 7]), 3 or 4 or 5 => (NestIn(d, (int)l)).CompareTo((((l < 0) ? (int?)(int)l : null) ?? (int)u)), < -4 => b, _ => NestFar((d.P.X + b), ((s.Z > 9) ? d.P : d.P), l++) });
            p = (p with { X = t[NestMixed((int)l, (long)a, (p.X != 3), (s.X & 1023)) & 7] });
            f = (NestSame(t[((byte)(int)u + (sbyte)t[1]) & 7], p.X));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel46(Index1D i, ArrayView<int> o) => o[i] = Nest46(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest47(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            p = p;
            l = (s.Y ^= (NestOrder((l += l), (u - s.Y)) * (long)(NestHash(d, a)).CompareTo((46 << (b & 15)))));
            f = ((b, (long)(((((NestFlags)(s.X & 7)).HasFlag((NestFlags)(s.X & 7))) || ((int)l is > 3 and < 40)) ? l++ : NestPick((a > (int)u), ((p.X != 3) ? u : 7L), (d.P.X * (long)a)))).Equals((((((c += 6), (long)NestPick((p.X != 3), 7L, d.Z)).Equals((b--, (long)(7L ^ 7L)))) ? ++a : 14), (long)(s.Y ^= (long)(uint)Math.Min(b, (int)u)))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel47(Index1D i, ArrayView<int> o) => o[i] = Nest47(i % 11 - 2, i * 7 % 23);

        static int Nest48(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            s.Z = (byte)b;
            for (int n1 = 0; n1 < 2; n1++)
            {
                s.Z = (byte)NestMixed(NestOrder(7L, l), (l << (t[6] & 31)), (NestSame(b, -4)), (NestAdd3(b, (b).GetHashCode(), t[2]) & 1023));
                t[++b & 7] = NestPick((l < 7L), new NestPoint(t[5], a & 255), (p with { X = (int)u })).X;
            }
            if (f = (t[7] <= b))
            {
                t[(int)l & 7] = s.X;
                for (int n2 = 0; n2 < 3; n2++)
                {
                    p = new NestPoint(b, s.X & 255);
                    if (f = (s.Z > 9)) continue;
                }
            }
            f = (((NestFlags)(Math.Min((t[a & 7] += b), (b ^ s.X)) & 7)).HasFlag((NestFlags)(NestPick(((a > b) ^ (p.X != 3)), (d.P with { X = d.P.X }), p).X & 7)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel48(Index1D i, ArrayView<int> o) => o[i] = Nest48(i % 11 - 2, i * 7 % 23);

        static int Nest49(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            u ^= (uint)(NestFar(++b, new NestPoint((int)d.Z, ((byte)b + (sbyte)(int)u) & 255), ((u < 7L) ? NestPick((s.Z > 9), 7L, 7L) : (l ^= d.Z))), (((s.Y ^= (long)a) ^ (l << (p.X & 31))) << ((s.X = NestPick(((c & 1) == 0), d.P, d.P).X) & 31)), ((NestIn(d, (int)l) == (((int)l & 3) switch { 0 => a, 1 => (int)l, 2 => a, _ => (int)l })) ? ((!(a > b)) ? t[(int)u & 7]-- : NestRef(ref a, (int)u)) : ((((p.X != 3) ? (int?)d.P.X : null) + d.P.X).GetValueOrDefault(a)).CompareTo(b))).Item3;
            if (f = (((p.X != 3) ^ f) && (NestSame(p, p))))
            {
                (a, b) = (NestHash(((float)(((((c & 1) == 0) ? (int?)c : null) ?? 58) & 4095)), (t[p.X & 7] ^= s.X)), (t[p.X & 7]++ / ((((s.Z > 9) ? b : -9) & 7) + 1)));
            }
            else
            {
                l += NestPick(((((a > b) ? (int?)a : null) > c) || (d.P == p)), (l++ * (s.Y ^= l)), (long)(uint)NestOrder(a, -3));
            }
            u ^= (uint)NestPick((s.Add(NestAdd3(28, (int)l, (int)l)) is > 3 and < 40), NestAdd3((new NestPoint(d.P.X, d.P.X & 255) switch { { X: > 7 } => a++, { Y: < 90f } => (t[5] - p.X), _ => NestMixed(s.X, (long)a, (p.X != 3), ((int)u & 1023)) }), ((!(a > b)) ? d : d).GetHashCode(), (int)l++), (int)(long)(uint)NestRef(ref a, p.X));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel49(Index1D i, ArrayView<int> o) => o[i] = Nest49(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest50(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            b = ((((((p.X != 3) ? (int?)a : null) > 49) ^ (((p.X != 3) ? (int?)p.X : null) > b)) ? (int?)(NestIn(d, 36) ^ d.GetHashCode()) : null) ?? NestPick(((t[6], s.Y) == (p.X, (long)a)), NestPick((p.X != 3), p, p).X, NestIn(d, d.P.X)));
            p = p;
            u ^= (uint)a;
            u ^= (uint)(NestOrder((((c & 1) == 0) ? u : 7L), l++)).CompareTo(Math.Min(NestIn(d, (int)u), (d.P.X / ((p.X & 7) + 1))));
            u ^= (uint)NestOrder(NestFar((int)u, new NestPoint(c, d.P.X & 255), (d.Z * (long)a)), t[NestFar(28, p, (long)a) & 7]--);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel50(Index1D i, ArrayView<int> o) => o[i] = Nest50(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest51(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            c ^= Math.Min(((NestPick(f, p, d.P).X is > 3 and < 40) ? ((int)u).CompareTo(((byte)t[0] + (sbyte)46)) : NestIn((d with { Z = (long)a }), NestAdd3(a, (int)l, p.X))), NestMixed(((byte)(((c & 1) == 0) ? b : s.X) + (sbyte)s.Add(40)), l++, (((int)(d.P.Y * 2f), (d.Z >> (a & 31))) == ((((a > b) ? (int?)s.X : null) + b).GetValueOrDefault(a), (long)(uint)a)), (Math.Min(NestPick((p.X != 3), p, d.P).X, NestAdd3(b, d.P.X, b)) & 1023)));
            f = (((((b > -6) ? (f ? d : d) : d) != d) ? (int?)(((s.X = d.P.X), ((p.X != 3) ? l : 7L), NestAdd3((int)l, a, t[4])).Item1 ^ (((byte)s.X + (sbyte)(int)l) >>> ((t[b & 7] = 15) & 15))) : null) > NestOrder(((s.Y ^= (long)a) + (d.P.X * (long)a)), (long)(uint)t[34 & 7]));
            t[(a - a) & 7] += b--;
            f = (NestPick((NestSame(NestMixed(33, s.Y, (p.X != 3), (a & 1023)), ((byte)b + (sbyte)d.P.X))), 26, NestKind(((int)(p.Y * 2f)), (b switch { > 20 => t[3], 3 or 4 or 5 => a, < -4 => b, _ => 4 }))) < (((t[c & 7] = d.P.X) / ((((b & 3) switch { 0 => 49, 1 => d.P.X, 2 => (int)u, _ => b }) & 7) + 1)) >>> (s.Peek((int)l, NestPick((a > b), (long)a, s.Y)) & 15)));
            t[s.Add(a) & 7] += Math.Max(((((((NestFlags)(a & 7)).HasFlag((NestFlags)(s.X & 7))) ? (int?)NestOrder(s.Y, (long)a) : null) ?? ((p.X != 3) ? d.P.X : s.X)) - s.Peek((t[b & 7] += (int)l), (f ? 7L : l))), NestAdd3(NestIn((d with { Z = s.Y }), (int)u), NestPick((NestSame(d.P.X, (int)l)), s.Add(a), (s.X = t[3])), NestKind(new NestPoint(b, b & 255), (c * b))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel51(Index1D i, ArrayView<int> o) => o[i] = Nest51(i % 11 - 2, i * 7 % 23);

        static int Nest52(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            p = (p = new NestPoint(b, (s.X += p.X) & 255));
            s.Z = (byte)(((NestSame((((a > b) ? (int?)p.X : null) ?? p.X), (d.P switch { { X: > 7 } => c, { Y: < 90f } => (int)u, _ => b }))) ? (int?)s.Add(((a > b) ? (int)l : b)) : null) ?? (t[(b).CompareTo(14) & 7] ^= (c += t[5])));
            d = ((((NestSame((int)l, d.P.X)) ? (int?)(int)(long)a : null) > NestFar(c, p, l)) ? d : d);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel52(Index1D i, ArrayView<int> o) => o[i] = Nest52(i % 11 - 2, i * 7 % 23);

        static int Nest53(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            for (int n1 = 0; n1 < 3; n1++)
            {
                u ^= (uint)(((NestSame(p, p)) ^ (f = ((c & 1) == 0))) ? ((p = d.P) switch { { X: > 7 } => (((p.X != 3) ? (int?)15 : null) ?? (int)u), { Y: < 90f } => (int)7L, _ => (((c & 1) == 0) ? c : a) }) : NestIn(d, s.Add(29)));
                t[(c).CompareTo(b) & 7] = --a;
            }
            if ((((15 >>> ((int)l & 15)) / ((NestRef(ref b, 26) & 7) + 1)), (long)(s.Y ^= (l += (long)a))).Equals((a++, (long)NestPick(((a, (long)s.Y).Equals(((int)u, (long)s.Y))), (l += l), (b * (long)(int)l)))))
            {
                t[(((s.Z > 9) ? (int?)d.P.X : null) + a).GetValueOrDefault((int)l) & 7] += Math.Max(t[(t[s.X & 7] += b) & 7], t[NestPick((s.Z > 9), a, (int)u) & 7]--);
                d = new NestDeep((p = (p with { X = b })), ((d.Z < 7L) ? (long)(uint)p.X : (7L - u)), (byte)((s.X / ((b & 7) + 1)) / ((NestHash(d, (int)u) & 7) + 1)));
            }
            f = (!((((((l < 0) ^ (s.Z > 9)) ? (int?)NestFar((int)l, p, s.Y) : null) ?? (d.P.X switch { > 20 => t[4], 3 or 4 or 5 => c, < -4 => b, _ => s.X })), (long)(NestAdd3(b, p.X, c) * (long)NestRef(ref b, a))).Equals((NestKind(((float)(c & 4095)), (b).CompareTo(p.X)), (long)(s.Y ^= (s.Y ^= d.Z))))));
            s.Z = (byte)a++;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel53(Index1D i, ArrayView<int> o) => o[i] = Nest53(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest54(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l += (s.Y ^= ((long)(uint)p.X * ((l < 0) ? s.Y : 7L)));
            for (int n1 = 0; n1 < 2; n1++)
            {
                if (((int)u, (long)7L).Equals((t[0], (long)(long)a)))
                {
                    t[s.Peek(b, l) & 7] += NestFar(52, d.P, d.Z);
                    u ^= (uint)t[5];
                }
                else
                {
                    l += (l = s.Y);
                }
                p = new NestPoint(NestFar(b, p, s.Y), NestPick((a > b), (int)u, a) & 255);
            }
            f = (((((p.X != 3) || (s.Z > 9)) ? NestIn(d, (int)u) : NestIn(d, b)), ((long)(uint)b - (a * (long)b))) == ((((int)(d.P.Y * 2f) & 3) switch { 0 => s.Peek(d.P.X, u), 1 => Math.Max(a, b), 2 => NestKind(((float)(c & 4095)), a), _ => (int)l }), l++));
            f = (((a-- is > 3 and < 40) ? (int?)NestAdd3((t[43 & 7] ^= d.P.X), p.GetHashCode(), (int)l) : null) > NestHash((((c & 1) == 0) ? p : d.P), NestAdd3(s.X, (int)l, p.X)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel54(Index1D i, ArrayView<int> o) => o[i] = Nest54(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest55(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if (((((int)l / ((a & 7) + 1)), (b * (long)b)) == (NestOrder(l, u), (long)(uint)b)) ^ ((((int)l, (long)(long)a).Equals(((int)u, (long)7L))) ^ (d != d)))
            {
                if (((NestFlags)((b ^ d.P.GetHashCode()) & 7)).HasFlag((NestFlags)(Math.Max(b, 2) & 7)))
                {
                    u ^= (uint)a++;
                }
                u ^= (uint)t[((byte)NestPick(f, d.P, d.P).X + (sbyte)NestOrder(7L, s.Y)) & 7];
            }
            f = (!((((a > b) ? s.Y : u) != (long)(uint)(int)u) ^ (NestSame(p, p))));
            if (((d != d) ? new NestDeep(p, l, (byte)c) : d) != ((41 is > 3 and < 40) ? d : d))
            {
                c ^= ((NestSame(Math.Min((int)l, a), t[3])) ? NestAdd3((s.X / ((a & 7) + 1)), (t[d.P.X & 7]--).GetHashCode(), t[3]) : b);
            }
            else
            {
                b ^= ((t[NestRef(ref a, (int)u) & 7] += ((int)u ^ d.P.GetHashCode())) ^ NestMixed((NestOut(b, out int q1) + q1), (s.Y ^= u), (((p.X != 3) ? (int?)c : null) > d.P.X), ((s.X += b) & 1023)));
            }
            c += (t[((c is > 3 and < 40) ? NestIn(d, a) : --b) & 7] ^ (((((t[3] & 3) switch { 0 => t[3], 1 => 4, 2 => c, _ => a }) >>> (NestOrder(b, d.P.X) & 15)) & 3) switch { 0 => NestIn((f ? d : d), NestIn(d, b)), 1 => (t[t[7] & 7] = NestHash(d, 34)), 2 => (a *= NestRef(ref b, (int)u)), _ => (NestRef(ref b, a) ^ ((l += 7L)).GetHashCode()) }));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel55(Index1D i, ArrayView<int> o) => o[i] = Nest55(i % 11 - 2, i * 7 % 23);

        static int Nest56(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l = (s.Y ^= ((a == 2) ? (u + s.Y) : (long)(uint)a));
            s.Z = (byte)NestAdd3(s.Peek(((((c & 1) == 0) ? (int?)d.P.X : null) + a).GetValueOrDefault(s.X), (long)(uint)(int)l), (s.X = Math.Max(c, d.P.X)), NestPick((f = (l < 0)), (((s.Z > 9) ? (int?)49 : null) ?? a), NestMixed(a, (long)a, (p.X != 3), (s.X & 1023))));
            u ^= (uint)(NestPick(((l < 0) ^ (a > b)), (p with { X = d.P.X }), p).X << (NestHash((p = p), (t[4] / ((p.X & 7) + 1))) & 15));
            d = new NestDeep((p = (((c & 1) == 0) ? d.P : d.P)), (long)(uint)(t[4] / ((b & 7) + 1)), (byte)NestOrder(l++, NestPick((s.Z > 9), l, u)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel56(Index1D i, ArrayView<int> o) => o[i] = Nest56(i % 11 - 2, i * 7 % 23);

        static int Nest57(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            d = d;
            (a, b) = (b, ((NestKind((s.Y), c) + t[p.X & 7]) / ((((byte)((p.X != 3) ? (int)l : b) + (sbyte)Math.Max(p.X, 17)) & 7) + 1)));
            s.Z = (byte)(NestOrder(NestOrder(a, NestIn(d, b)), ((a is > 3 and < 40) ? (b, l, t[0]).Item1 : s.Add(d.P.X))) & NestOrder(NestMixed((((s.Z > 9) ? (int?)c : null) + b).GetValueOrDefault(a), NestPick((l < 0), 7L, (long)a), (f = f), (NestAdd3(46, c, b) & 1023)), NestHash(((float)(NestRef(ref b, a) & 4095)), (int)l)));
            f = (((NestFlags)(((p with { X = NestKind((d.Z), p.X) }) switch { { X: > 7 } => NestMixed((b / ((31 & 7) + 1)), NestPick((l < 0), s.Y, d.Z), ((a, l) == (d.P.X, u)), ((b, s.Y, 42).Item1 & 1023)), { Y: < 90f } => Math.Max(NestIn(d, b), ((p.X & 3) switch { 0 => 5, 1 => d.P.X, 2 => s.X, _ => 7 })), _ => NestPick((NestSame(d.P, d.P)), NestAdd3(d.P.X, ((float)(a & 4095)).GetHashCode(), b), ((byte)-4 + (sbyte)(int)u)) }) & 7)).HasFlag((NestFlags)(b++ & 7)));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel57(Index1D i, ArrayView<int> o) => o[i] = Nest57(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest58(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if (f = (NestSame(p, d.P)))
            {
                u ^= (uint)b;
                p = p;
            }
            else
            {
                s.Z = (byte)NestFar(s.X, (d.P with { X = t[7] }), (l = l));
            }
            u ^= (uint)Math.Max(((byte)NestRef(ref c, (int)l) + (sbyte)NestFar(b, p, l)), (s.Peek(a, (long)a), (s.X * (long)b), (a -= a)).Item3);
            for (int n1 = 0; n1 < 3; n1++)
            {
                l = (((s.Z > 9) && (a > b)) ? (l ^= l) : NestPick((s.Z > 9), u, u));
                d = new NestDeep((f ? d.P : p), (s.X * (long)11), (byte)(int)(long)a);
            }
            c += b--;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel58(Index1D i, ArrayView<int> o) => o[i] = Nest58(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest59(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            for (int n1 = 0; n1 < 2; n1++)
            {
                t[(58 / (((int)l & 7) + 1)) & 7] += (NestOut(t[(t[c & 7] += (int)l) & 7]++, out int q2) + q2);
                p = (p = (p = p));
                if (f = (l < 0)) continue;
            }
            for (int n3 = 0; n3 < 2; n3++)
            {
                b += (s.X += (int)(7L >> (a & 31)));
            }
            f = (((!(((((NestFlags)(c & 7)).HasFlag((NestFlags)(b & 7))) ? (int?)(s.X + (int)u) : null) > (f ? (int)u : d.P.X))) ? (int?)NestOrder(b--, s.Add(b)) : null) > (((new NestDeep(p, d.Z, (byte)d.P.X) != new NestDeep(p, u, (byte)b)) ? (int?)(new NestPoint(b, (int)l & 255) switch { { X: > 7 } => b++, { Y: < 90f } => ((byte)t[7] + (sbyte)b), _ => (p.X switch { > 20 => b, 3 or 4 or 5 => s.X, < -4 => c, _ => p.X }) }) : null) + (((s.X is > 3 and < 40) ? (int?)(NestOut(d.P.X, out int q4) - q4) : null) ?? (p.X, l, b).Item3)).GetValueOrDefault((int)l++));
            p = new NestPoint((((((NestFlags)(--c & 7)).HasFlag((NestFlags)((a).CompareTo(s.X) & 7))) ? (int?)((f ^ (l < 0)) ? (NestOut(p.X, out int q5) - q5) : ((p.X != 3) ? b : s.X)) : null) ?? NestPick((d != d), (58 >>> (a & 15)), (d.P.X ^ d.P.GetHashCode()))), NestPick((NestIn(d, t[5]) is > 3 and < 40), p, (p with { X = (NestOut((int)l, out int q6) ^ q6) })).X & 255);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel59(Index1D i, ArrayView<int> o) => o[i] = Nest59(i % 11 - 2, i * 7 % 23);

        static int Nest60(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            t[t[t[5] & 7] & 7] = ((s.X = NestPick(f, (int)l, a)) & (c *= a--));
            if (((NestFlags)(((byte)(int)u + (sbyte)c) & 7)).HasFlag((NestFlags)(Math.Max(s.X, (int)l) & 7)))
            {
                p = ((((a > b) ? (int?)s.X : null) > s.X) ? p : (d.P with { X = b }));
                for (int n1 = 0; n1 < 3; n1++)
                {
                    s.Z = (byte)((int)u).CompareTo(a);
                }
            }
            else
            {
                (a, b) = (NestAdd3(d.P.X, p.GetHashCode(), a), ((p.X != 3) ? s.X : a));
            }
            s.Z = (byte)(int)(p.Y * 2f);
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel60(Index1D i, ArrayView<int> o) => o[i] = Nest60(i % 11 - 2, i * 7 % 23);

        static int Nest61(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            c ^= Math.Max(10, (int)(d.P.Y * 2f));
            p = (p = (p = new NestPoint(p.X, NestMixed(t[5], (long)a, ((c & 1) == 0), (52 & 1023)) & 255)));
            t[(c >> (a & 15)) & 7] += NestRef(ref c, NestAdd3(NestOrder(NestPick((p.X != 3), d.P, p).X, (p.X).CompareTo(41)), ((l++ ^ (a * (long)(int)u))).GetHashCode(), NestMixed((d.P.X switch { > 20 => t[3], 3 or 4 or 5 => b, < -4 => d.P.X, _ => b }), (b * (long)s.X), ((s.Z > 9) ^ ((c & 1) == 0)), ((56 + t[3]) & 1023))));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel61(Index1D i, ArrayView<int> o) => o[i] = Nest61(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest62(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            l = l++;
            s.Z = (byte)(((p with { X = p.X }) switch { { X: > 7 } => (a *= b), { Y: < 90f } => d.P.X, _ => Math.Min(s.X, d.P.X) }) / (((NestFar(b, p, 7L) + NestHash(d, (int)u)) & 7) + 1));
            c += t[t[Math.Max(t[5], b) & 7] & 7]++;
            u ^= (uint)((--c).CompareTo(NestOrder(u, (long)a)), ((s.Y + u) - (s.Y ^= u)), s.Peek((int)u, ((long)a - 7L))).Item3;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel62(Index1D i, ArrayView<int> o) => o[i] = Nest62(i % 11 - 2, i * 7 % 23);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int Nest63(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            if (((NestFlags)(s.Add(a--) & 7)).HasFlag((NestFlags)(NestIn(((s.Z > 9) ? d : d), NestRef(ref b, b)) & 7)))
            {
                d = new NestDeep((p = (p = p)), (l += (u ^ 7L)), (byte)(int)(d.P.Y * 2f));
                l += ((((a > b) ? d.Z : u) >> (((s.X & 3) switch { 0 => b, 1 => a, 2 => b, _ => 12 }) & 31)) >> (Math.Min(((a > b) ? a : 2), s.Peek(p.X, 7L)) & 31));
            }
            l = (l += ((((a, s.Y, (int)l).Item3, (long)(l ^ s.Y)).Equals(((a).CompareTo((int)l), (long)NestPick(((c & 1) == 0), (long)a, u)))) ? ((s.X * (long)a) * NestPick(f, d.Z, 7L)) : ((NestSame(c, d.P.X)) ? (c * (long)b) : ((s.Z > 9) ? d.Z : 7L))));
            t[(p switch { { X: > 7 } => (int)u, { Y: < 90f } => (int)u, _ => a }) & 7] = s.X;
            f = ((s.X, (long)((s.X = NestFar(p.X, p, l)) * (long)NestFar(NestPick(((c & 1) == 0), d.P, d.P).X, (p = d.P), (s.Y ^= l)))).Equals(((s.Peek(((f ? (int?)b : null) + s.X).GetValueOrDefault(b), (t[1] * (long)b)) ^ NestPick((f = ((c & 1) == 0)), p, (p = d.P)).X), (long)((NestHash(((long)a), d.P.X) * (long)NestRef(ref b, a)) << (t[4] & 31)))));
            s.Z = (byte)NestPick(((d with { Z = (s.Y ^= u) }) != ((NestSame(c, a)) ? new NestDeep(p, u, (byte)8) : d)), new NestPoint((s.X = c--), ((byte)((s.Z > 9) ? p.X : a) + (sbyte)NestRef(ref a, c)) & 255), p).X;
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel63(Index1D i, ArrayView<int> o) => o[i] = Nest63(i % 11 - 2, i * 7 % 23);

        static int Nest64(int a, int b)
        {
            unchecked
            {
            int c = a ^ b; long l = a * 0x10000001L; uint u = (uint)b * 77; bool f = a > 5; var p = new NestPoint(b & 31, a & 63); var d = new NestDeep(p, b - 3L, (byte)a); var s = new NestState { X = b, Y = a, Z = 11 };
            var t = new int[8]; for (int k = 0; k < 8; k++) t[k] = a * k - b;
            f = (((p == d.P) ^ (NestSame(b, s.X))) || ((13 ^ ((float)(a & 4095)).GetHashCode()) != NestOrder((long)a, u)));
            if ((t[4], (long)(s.Y ^= 7L)).Equals((((f ? (int?)s.X : null) ?? a), (long)l++)))
            {
                if ((p.X != 3) || (s.Z > 9))
                {
                    s.Z = (byte)(NestOut((int)u, out int q1) ^ q1);
                    p = ((s.Z > 9) ? d.P : d.P);
                }
                else
                {
                    d = new NestDeep(d.P, l, (byte)(int)u);
                }
            }
            else
            {
                s.Z = (byte)(t[(int)u & 7]).CompareTo((a | 11));
            }
            for (int n2 = 0; n2 < 2; n2++)
            {
                t[++c & 7] = s.Add(((int)l).CompareTo(c));
                f = (((f ? (int?)a : null) + c).GetValueOrDefault(0) is > 3 and < 40);
            }
            f = (((NestPick((a > b), 7L, s.Y) >= NestPick((a > b), u, 7L)) ? (int?)NestOrder((b - (int)l), s.Add((int)u)) : null) > (NestOut((((a > b) ? (int?)s.X : null) + a).GetValueOrDefault(c), out int q3) + q3));
            int sum = a ^ b * 3 ^ c * 5 ^ (int)l ^ (int)(l >> 32) * 7 ^ (int)u ^ (f ? 1024 : 0) ^ p.X * 11 ^ (int)p.Y ^ d.P.X * 13 ^ (int)d.P.Y ^ (int)d.Z ^ d.B ^ s.X * 17 ^ (int)s.Y ^ s.Z;
            for (int k = 0; k < 8; k++) sum = sum * 31 + t[k];
            return sum;
            }
        }

        static void NestKernel64(Index1D i, ArrayView<int> o) => o[i] = Nest64(i % 11 - 2, i * 7 % 23);

        [TestMethod]
        public async Task RandomNested_1_8() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel1, Nest1, 1);
            await NestCheck(accelerator, wrong, NestKernel2, Nest2, 2);
            await NestCheck(accelerator, wrong, NestKernel3, Nest3, 3);
            await NestCheck(accelerator, wrong, NestKernel4, Nest4, 4);
            await NestCheck(accelerator, wrong, NestKernel5, Nest5, 5);
            await NestCheck(accelerator, wrong, NestKernel6, Nest6, 6);
            await NestCheck(accelerator, wrong, NestKernel7, Nest7, 7);
            await NestCheck(accelerator, wrong, NestKernel8, Nest8, 8);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_9_16() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel9, Nest9, 9);
            await NestCheck(accelerator, wrong, NestKernel10, Nest10, 10);
            await NestCheck(accelerator, wrong, NestKernel11, Nest11, 11);
            await NestCheck(accelerator, wrong, NestKernel12, Nest12, 12);
            await NestCheck(accelerator, wrong, NestKernel13, Nest13, 13);
            await NestCheck(accelerator, wrong, NestKernel14, Nest14, 14);
            await NestCheck(accelerator, wrong, NestKernel15, Nest15, 15);
            await NestCheck(accelerator, wrong, NestKernel16, Nest16, 16);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_17_24() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel17, Nest17, 17);
            await NestCheck(accelerator, wrong, NestKernel18, Nest18, 18);
            await NestCheck(accelerator, wrong, NestKernel19, Nest19, 19);
            await NestCheck(accelerator, wrong, NestKernel20, Nest20, 20);
            await NestCheck(accelerator, wrong, NestKernel21, Nest21, 21);
            await NestCheck(accelerator, wrong, NestKernel22, Nest22, 22);
            await NestCheck(accelerator, wrong, NestKernel23, Nest23, 23);
            await NestCheck(accelerator, wrong, NestKernel24, Nest24, 24);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_25_32() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel25, Nest25, 25);
            await NestCheck(accelerator, wrong, NestKernel26, Nest26, 26);
            await NestCheck(accelerator, wrong, NestKernel27, Nest27, 27);
            await NestCheck(accelerator, wrong, NestKernel28, Nest28, 28);
            await NestCheck(accelerator, wrong, NestKernel29, Nest29, 29);
            await NestCheck(accelerator, wrong, NestKernel30, Nest30, 30);
            await NestCheck(accelerator, wrong, NestKernel31, Nest31, 31);
            await NestCheck(accelerator, wrong, NestKernel32, Nest32, 32);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_33_40() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel33, Nest33, 33);
            await NestCheck(accelerator, wrong, NestKernel34, Nest34, 34);
            await NestCheck(accelerator, wrong, NestKernel35, Nest35, 35);
            await NestCheck(accelerator, wrong, NestKernel36, Nest36, 36);
            await NestCheck(accelerator, wrong, NestKernel37, Nest37, 37);
            await NestCheck(accelerator, wrong, NestKernel38, Nest38, 38);
            await NestCheck(accelerator, wrong, NestKernel39, Nest39, 39);
            await NestCheck(accelerator, wrong, NestKernel40, Nest40, 40);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_41_48() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel41, Nest41, 41);
            await NestCheck(accelerator, wrong, NestKernel42, Nest42, 42);
            await NestCheck(accelerator, wrong, NestKernel43, Nest43, 43);
            await NestCheck(accelerator, wrong, NestKernel44, Nest44, 44);
            await NestCheck(accelerator, wrong, NestKernel45, Nest45, 45);
            await NestCheck(accelerator, wrong, NestKernel46, Nest46, 46);
            await NestCheck(accelerator, wrong, NestKernel47, Nest47, 47);
            await NestCheck(accelerator, wrong, NestKernel48, Nest48, 48);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_49_56() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel49, Nest49, 49);
            await NestCheck(accelerator, wrong, NestKernel50, Nest50, 50);
            await NestCheck(accelerator, wrong, NestKernel51, Nest51, 51);
            await NestCheck(accelerator, wrong, NestKernel52, Nest52, 52);
            await NestCheck(accelerator, wrong, NestKernel53, Nest53, 53);
            await NestCheck(accelerator, wrong, NestKernel54, Nest54, 54);
            await NestCheck(accelerator, wrong, NestKernel55, Nest55, 55);
            await NestCheck(accelerator, wrong, NestKernel56, Nest56, 56);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });

        [TestMethod]
        public async Task RandomNested_57_64() => await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            await NestCheck(accelerator, wrong, NestKernel57, Nest57, 57);
            await NestCheck(accelerator, wrong, NestKernel58, Nest58, 58);
            await NestCheck(accelerator, wrong, NestKernel59, Nest59, 59);
            await NestCheck(accelerator, wrong, NestKernel60, Nest60, 60);
            await NestCheck(accelerator, wrong, NestKernel61, Nest61, 61);
            await NestCheck(accelerator, wrong, NestKernel62, Nest62, 62);
            await NestCheck(accelerator, wrong, NestKernel63, Nest63, 63);
            await NestCheck(accelerator, wrong, NestKernel64, Nest64, 64);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of 8 kernels: {string.Join("; ", wrong)}");
        });
    }
}
