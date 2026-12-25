using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Written by Scripts/ExpressionTests/gen_loops.py. Do not edit by hand.
    // Loops with constant bounds against C#. The compiler counts their rounds and unrolls them; it counted wrong for a step with the other sign (x += -1), for an unsigned bound above int.MaxValue for 64-bit bounds and for a condition that leaves the loop,
    // and the copies of an unrolled loop divided and shifted unsigned variables as signed ones.
    public abstract partial class BackendTestBase
    {
        const int CountedLoopsPerKernel = 12;

        static int CountedLoop0(int h) { for (int x = 9; x > 0; x += -1) h = h * 31 + x; return h; }   // 9 rounds
        static int CountedLoop1(int h) { for (int x = 0; x != 9; x += 3) h = h * 31 + x; return h; }   // 3 rounds
        static int CountedLoop2(int h) { for (uint x = 2147483648u; x != 0u; x >>= 1) h = h * 31 + (int)x; return h; }   // 32 rounds
        static int CountedLoop3(int h) { for (uint x = 0u; x < 3000000000u; x += 500000000u) h = h * 31 + (int)x; return h; }   // 6 rounds
        static int CountedLoop4(int h) { for (ulong x = 3UL; x < 5000000000UL; x *= 3UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 20 rounds
        static int CountedLoop5(int h) { for (long x = 1L; x != 1099511627776L; x <<= 4) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 10 rounds
        static int CountedLoop6(int h) { int x = -7; do { h = h * 31 + x; x -= -2; } while (8 >= x); return h; }   // 8 rounds
        static int CountedLoop7(int h) { for (ulong x = 9223372036854775808UL; x > 0UL; x >>= 1) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 64 rounds
        static int CountedLoop8(int h) { for (int x = int.MinValue; x == -1; x -= -2) h = h * 31 + x; return h; }   // 0 round
        static int CountedLoop9(int h) { uint x = 5u; while (true) { h = h * 31 + (int)x; if (!(x < 2147483648u)) break; x -= 3u; } return h; }   // 3 rounds
        static int CountedLoop10(int h) { long x = 0L; do { h = h * 31 + (int)(x ^ (x >> 32)); x <<= 1; } while (0L > x); return h; }   // 1 round
        static int CountedLoop11(int h) { ulong x = 5UL; while (true) { if (!(x <= 33UL)) break; h = h * 31 + (int)(x ^ (x >> 32)); x -= 2UL; } return h; }   // 3 rounds
        static int CountedLoop12(int h) { int x = 1073741825; while (true) { if (!(33 <= x)) break; h = h * 31 + x; x /= 10; } return h; }   // 8 rounds
        static int CountedLoop13(int h) { uint x = 2147483648u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = x > 100u; x >>= 3; } while (more); return h; }   // 10 rounds
        static int CountedLoop14(int h) { long x = -9223372036854775803L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x < 9L)) break; x += -1L; } return h; }   // 7 rounds
        static int CountedLoop15(int h) { ulong x = 5UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x += 2UL; } while (x <= 9UL); return h; }   // 3 rounds
        static int CountedLoop16(int h) { for (int x = 0; x < 0; x *= -2) h = h * 31 + x; return h; }   // 0 round
        static int CountedLoop17(int h) { for (uint x = 1u; x <= 33u; x *= 3u) h = h * 31 + (int)x; return h; }   // 4 rounds
        static int CountedLoop18(int h) { long x = 5000000000L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x != 0L)) break; x /= 2L; } return h; }   // 34 rounds
        static int CountedLoop19(int h) { for (ulong x = 5UL; x != 5UL; x /= 2UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop20(int h) { int x = 2147483647; bool more; do { h = h * 31 + x; more = x >= -100; x *= 2; } while (more); return h; }   // 8 rounds
        static int CountedLoop21(int h) { for (uint x = 1u; x != 0u; x <<= 8) h = h * 31 + (int)x; return h; }   // 4 rounds
        static int CountedLoop22(int h) { long x = 1L; do { h = h * 31 + (int)(x ^ (x >> 32)); x += 7L; } while (x <= -9223372036854775803L); return h; }   // 1 round
        static int CountedLoop23(int h) { for (ulong x = 5UL; 1UL < x; x -= 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 4 rounds
        static int CountedLoop24(int h) { int x = 33; while (true) { if (!(x != 0)) break; h = h * 31 + x; x *= 2; } return h; }   // 32 rounds
        static int CountedLoop25(int h) { for (uint x = 4294967289u; x > 5u; x += 3u) h = h * 31 + (int)x; return h; }   // 3 rounds
        static int CountedLoop26(int h) { long x = 3L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x <= 100L)) break; x += 3L; } return h; }   // 34 rounds
        static int CountedLoop27(int h) { ulong x = 1UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x < 9223372036854775807UL)) break; x -= 1UL; } return h; }   // 3 rounds
        static int CountedLoop28(int h) { for (int x = 102; x > 0; x <<= 3) h = h * 31 + x; return h; }   // 10 rounds
        static int CountedLoop29(int h) { uint x = 7u; while (true) { if (!(x <= 33u)) break; h = h * 31 + (int)x; x += 1u; } return h; }   // 27 rounds
        static int CountedLoop30(int h) { long x = 5000000002L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x >= 0L; x *= 3L; } while (more); return h; }   // 21 rounds
        static int CountedLoop31(int h) { for (ulong x = 9UL; x < 4294967296UL; x -= 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 10 rounds
        static int CountedLoop32(int h) { for (int x = 1001; x != 0; x <<= 3) h = h * 31 + x; return h; }   // 11 rounds
        static int CountedLoop33(int h) { for (uint x = 33u; 4294967289u != x; x -= 1u) h = h * 31 + (int)x; return h; }   // 40 rounds
        static int CountedLoop34(int h) { long x = -100L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(0L > x)) break; x += 3L; } return h; }   // 35 rounds
        static int CountedLoop35(int h) { ulong x = 9223372036854775807UL; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x > 18446744073709551615UL; x /= 2UL; } while (more); return h; }   // 1 round
        static int CountedLoop36(int h) { for (int x = -1022; x < 1000; x <<= 3) h = h * 31 + x; return h; }   // 8 rounds
        static int CountedLoop37(int h) { uint x = 4294967289u; do { h = h * 31 + (int)x; x >>= 8; } while (x != 0u); return h; }   // 4 rounds
        static int CountedLoop38(int h) { long x = 10L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x > 0L)) break; x /= 10L; } return h; }   // 3 rounds
        static int CountedLoop39(int h) { ulong x = 2UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x -= 2UL; } while (x <= 18446744073709551609UL); return h; }   // 2 rounds
        static int CountedLoop40(int h) { for (int x = -3; x > -100; x <<= 1) h = h * 31 + x; return h; }   // 6 rounds
        static int CountedLoop41(int h) { for (uint x = 1001u; x < 5u; x >>= 1) h = h * 31 + (int)x; return h; }   // 0 round
        static int CountedLoop42(int h) { long x = 4294967296L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x > 0L; x *= 3L; } while (more); return h; }   // 21 rounds
        static int CountedLoop43(int h) { for (ulong x = 1002UL; x == 9223372036854775808UL; x -= 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop44(int h) { int x = 101; bool more; do { h = h * 31 + x; more = x >= 33; x /= 2; } while (more); return h; }   // 3 rounds
        static int CountedLoop45(int h) { uint x = 2147483648u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = x == 0u; x -= 3u; } while (more); return h; }   // 1 round
        static int CountedLoop46(int h) { for (long x = 9223372036854775801L; x > 0L; x += 3L) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 3 rounds
        static int CountedLoop47(int h) { ulong x = 0UL; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x == 5UL; x -= 2UL; } while (more); return h; }   // 1 round
        static int CountedLoop48(int h) { int x = -1; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = -1 >= x; x <<= 3; } while (more); return h; }   // 12 rounds
        static int CountedLoop49(int h) { for (uint x = 1u; 10u >= x; x += 1u) h = h * 31 + (int)x; return h; }   // 10 rounds
        static int CountedLoop50(int h) { for (long x = -100L; 0L > x; x <<= 8) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 8 rounds
        static int CountedLoop51(int h) { for (ulong x = 0UL; x > 1000UL; x /= 3UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop52(int h) { int x = 7; while (true) { if (!(x >= -10)) break; h = h * 31 + x; x *= 3; } return h; }   // 18 rounds
        static int CountedLoop53(int h) { uint x = 5u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = x < 2147483647u; x -= 1u; } while (more); return h; }   // 7 rounds
        static int CountedLoop54(int h) { for (long x = 5L; x < 4611686018427387904L; x <<= 3) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 20 rounds
        static int CountedLoop55(int h) { ulong x = 33UL; while (true) { if (!(x > 1UL)) break; h = h * 31 + (int)(x ^ (x >> 32)); x /= 3UL; } return h; }   // 3 rounds
        static int CountedLoop56(int h) { int x = -2147483643; bool more; do { h = h * 31 + x; more = x <= -1024; x *= 3; } while (more); return h; }   // 23 rounds
        static int CountedLoop57(int h) { uint x = 10u; while (true) { if (!(x < 100u)) break; h = h * 31 + (int)x; x *= 2u; } return h; }   // 4 rounds
        static int CountedLoop58(int h) { long x = -9223372036854775803L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x < 1099511627776L; x += -3L; } while (more); return h; }   // 3 rounds
        static int CountedLoop59(int h) { for (ulong x = 12UL; x != 0UL; x -= 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 12 rounds
        static int CountedLoop60(int h) { int x = int.MinValue; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = x < -3; x >>= 8; } while (more); return h; }   // 5 rounds
        static int CountedLoop61(int h) { uint x = 9u; while (true) { h = h * 31 + (int)x; if (!(100u >= x)) break; x <<= 3; } return h; }   // 3 rounds
        static int CountedLoop62(int h) { for (long x = 9223372036854775802L; x != 0L; x <<= 8) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 8 rounds
        static int CountedLoop63(int h) { ulong x = 18446744073709551609UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x > 1099511627776UL)) break; x += 1UL; } return h; }   // 8 rounds
        static int CountedLoop64(int h) { int x = -1; while (true) { h = h * 31 + x; if (!(x < 33)) break; x *= -2; } return h; }   // 8 rounds
        static int CountedLoop65(int h) { uint x = 1000u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = 33u < x; x /= 10u; } while (more); return h; }   // 3 rounds
        static int CountedLoop66(int h) { for (long x = -1L; 9L >= x; x *= -2L) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 5 rounds
        static int CountedLoop67(int h) { for (ulong x = 1UL; 33UL > x; x *= 2UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 6 rounds
        static int CountedLoop68(int h) { int x = -9; while (true) { h = h * 31 + x; if (!(-1 >= x)) break; x <<= 8; } return h; }   // 5 rounds
        static int CountedLoop69(int h) { uint x = 5u; do { h = h * 31 + (int)x; x <<= 3; } while (x != 0u); return h; }   // 11 rounds
        static int CountedLoop70(int h) { long x = -1L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x == 33L)) break; x *= 2L; } return h; }   // 1 round
        static int CountedLoop71(int h) { ulong x = 33UL; while (true) { if (!(x <= 100UL)) break; h = h * 31 + (int)(x ^ (x >> 32)); x += 3UL; } return h; }   // 23 rounds
        static int CountedLoop72(int h) { int x = 5; while (true) { h = h * 31 + x; if (!(100 > x)) break; x += 3; } return h; }   // 33 rounds
        static int CountedLoop73(int h) { uint x = 1u; while (true) { h = h * 31 + (int)x; if (!(5u > x)) break; x -= 1u; } return h; }   // 3 rounds
        static int CountedLoop74(int h) { long x = -98L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = 5000000000L >= x; x *= -2L; } while (more); return h; }   // 28 rounds
        static int CountedLoop75(int h) { for (ulong x = 18446744073709551610UL; 1UL < x; x /= 10UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 19 rounds
        static int CountedLoop76(int h) { for (int x = -2147483643; x != -2147483643; x /= 3) h = h * 31 + x; return h; }   // 0 round
        static int CountedLoop77(int h) { for (uint x = 6u; 33u > x; x -= 1u) h = h * 31 + (int)x; return h; }   // 7 rounds
        static int CountedLoop78(int h) { long x = 4294967296L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x >= -1024L)) break; x *= 2L; } return h; }   // 32 rounds
        static int CountedLoop79(int h) { ulong x = 12UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x -= 2UL; } while (x > 0UL); return h; }   // 6 rounds
        static int CountedLoop80(int h) { int x = 0; while (true) { h = h * 31 + x; if (!(x > -100)) break; x -= 3; } return h; }   // 35 rounds
        static int CountedLoop81(int h) { uint x = 10u; bool more; do { h = h * 31 + (int)x; more = x < 100u; x += 7u; } while (more); return h; }   // 14 rounds
        static int CountedLoop82(int h) { long x = 9223372036854775807L; while (true) { if (!(x <= 4294967296L)) break; h = h * 31 + (int)(x ^ (x >> 32)); x -= -2L; } return h; }   // 0 round
        static int CountedLoop83(int h) { ulong x = 1099511627776UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(1UL <= x)) break; x >>= 3; } return h; }   // 15 rounds
        static int CountedLoop84(int h) { for (int x = 2; x <= 100; x *= -2) h = h * 31 + x; return h; }   // 6 rounds
        static int CountedLoop85(int h) { uint x = 1u; while (true) { h = h * 31 + (int)x; if (!(x <= 10u)) break; x <<= 3; } return h; }   // 3 rounds
        static int CountedLoop86(int h) { long x = -100L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x < -1024L; x *= 3L; } while (more); return h; }   // 1 round
        static int CountedLoop87(int h) { ulong x = 18446744073709551611UL; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x > 1099511627776UL; x /= 2UL; } while (more); return h; }   // 25 rounds
        static int CountedLoop88(int h) { int x = int.MinValue; while (true) { h = h * 31 + x; if (!(x < -10)) break; x /= 2; } return h; }   // 29 rounds
        static int CountedLoop89(int h) { uint x = 2147483647u; while (true) { h = h * 31 + (int)x; if (!(x != 0u)) break; x /= 10u; } return h; }   // 11 rounds
        static int CountedLoop90(int h) { long x = 1099511627777L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(0L <= x)) break; x *= 3L; } return h; }   // 16 rounds
        static int CountedLoop91(int h) { ulong x = 1099511627776UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x != 1UL)) break; x /= 3UL; } return h; }   // 26 rounds
        static int CountedLoop92(int h) { int x = -10; bool more; do { h = h * 31 + x; more = x < 1073741823; x *= 3; } while (more); return h; }   // 20 rounds
        static int CountedLoop93(int h) { uint x = 1000u; do { h = h * 31 + (int)x; x <<= 1; } while (x > 0u); return h; }   // 29 rounds
        static int CountedLoop94(int h) { long x = -9223372036854775803L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x <= -10L)) break; x += -3L; } return h; }   // 3 rounds
        static int CountedLoop95(int h) { ulong x = 4294967297UL; while (true) { if (!(x > 9UL)) break; h = h * 31 + (int)(x ^ (x >> 32)); x /= 10UL; } return h; }   // 9 rounds
        static int CountedLoop96(int h) { int x = 33; while (true) { h = h * 31 + x; if (!(1 < x)) break; x >>= 1; } return h; }   // 6 rounds
        static int CountedLoop97(int h) { uint x = 9u; while (true) { h = h * 31 + (int)x; if (!(x < 2147483647u)) break; x <<= 1; } return h; }   // 29 rounds
        static int CountedLoop98(int h) { long x = long.MinValue; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x < -10L; x /= 3L; } while (more); return h; }   // 39 rounds
        static int CountedLoop99(int h) { ulong x = 12UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x <<= 8; } while (x >= 33UL); return h; }   // 8 rounds
        static int CountedLoop100(int h) { int x = -2; do { h = h * 31 + x; x -= -1; } while (x >= 1073741824); return h; }   // 1 round
        static int CountedLoop101(int h) { uint x = 33u; while (true) { h = h * 31 + (int)x; if (!(x <= 33u)) break; x -= 2u; } return h; }   // 18 rounds
        static int CountedLoop102(int h) { long x = 1L; while (true) { if (!(x <= -100L)) break; h = h * 31 + (int)(x ^ (x >> 32)); x <<= 1; } return h; }   // 0 round
        static int CountedLoop103(int h) { for (ulong x = 0UL; 5UL > x; x += 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 5 rounds
        static int CountedLoop104(int h) { int x = 6; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = x < 0; x -= -2; } while (more); return h; }   // 1 round
        static int CountedLoop105(int h) { for (uint x = 5u; x > 4294967289u; x -= 3u) h = h * 31 + (int)x; return h; }   // 0 round
        static int CountedLoop106(int h) { long x = 100L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x >= -10L; x -= 3L; } while (more); return h; }   // 38 rounds
        static int CountedLoop107(int h) { ulong x = 12UL; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x < 5000000000UL; x *= 3UL; } while (more); return h; }   // 20 rounds
        static int CountedLoop108(int h) { for (int x = -2147483643; x < -1; x += -1) h = h * 31 + x; return h; }   // 6 rounds
        static int CountedLoop109(int h) { uint x = 12u; while (true) { h = h * 31 + (int)x; if (!(x <= 33u)) break; x -= 1u; } return h; }   // 14 rounds
        static int CountedLoop110(int h) { for (long x = 33L; x > 100L; x >>= 1) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop111(int h) { ulong x = 1UL; while (true) { if (!(x >= 1099511627776UL)) break; h = h * 31 + (int)(x ^ (x >> 32)); x >>= 3; } return h; }   // 0 round
        static int CountedLoop112(int h) { int x = 33; while (true) { h = h * 31 + x; if (!(x < 0)) break; x /= 3; } return h; }   // 1 round
        static int CountedLoop113(int h) { uint x = 9u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = x > 0u; x -= 3u; } while (more); return h; }   // 4 rounds
        static int CountedLoop114(int h) { for (long x = 7L; x <= long.MinValue; x += -1L) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop115(int h) { ulong x = 18446744073709551615UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(33UL <= x)) break; x >>= 8; } return h; }   // 9 rounds
        static int CountedLoop116(int h) { for (int x = 0; 1 == x; x -= -1) h = h * 31 + x; return h; }   // 0 round
        static int CountedLoop117(int h) { uint x = 4294967295u; while (true) { if (!(100u < x)) break; h = h * 31 + (int)x; x /= 2u; } return h; }   // 26 rounds
        static int CountedLoop118(int h) { long x = 5000000000L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x >= 1L)) break; x <<= 1; } return h; }   // 32 rounds
        static int CountedLoop119(int h) { ulong x = 5UL; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x <= 100UL; x -= 3UL; } while (more); return h; }   // 3 rounds
        static int CountedLoop120(int h) { int x = 2147483641; while (true) { if (!(x != 2147483647)) break; h = h * 31 + x; x -= -1; } return h; }   // 6 rounds
        static int CountedLoop121(int h) { uint x = 2147483648u; while (true) { h = h * 31 + (int)x; if (!(x >= 9u)) break; x >>= 1; } return h; }   // 29 rounds
        static int CountedLoop122(int h) { long x = -1L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(5L < x)) break; x >>= 3; } return h; }   // 1 round
        static int CountedLoop123(int h) { ulong x = 4294967296UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x > 0UL)) break; x /= 10UL; } return h; }   // 11 rounds
        static int CountedLoop124(int h) { int x = -100; while (true) { h = h * 31 + x; if (!(x <= 9)) break; x *= 2; } return h; }   // 26 rounds
        static int CountedLoop125(int h) { for (uint x = 11u; 4294967289u != x; x -= 2u) h = h * 31 + (int)x; return h; }   // 9 rounds
        static int CountedLoop126(int h) { long x = 4611686018427387903L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = 1099511627776L <= x; x *= 2L; } while (more); return h; }   // 3 rounds
        static int CountedLoop127(int h) { ulong x = 0UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x += 3UL; } while (x <= 9UL); return h; }   // 4 rounds
        static int CountedLoop128(int h) { for (int x = 2147483647; x > 2147483641; x /= 2) h = h * 31 + x; return h; }   // 1 round
        static int CountedLoop129(int h) { uint x = 4294967289u; while (true) { h = h * 31 + (int)x; if (!(x > 9u)) break; x *= 2u; } return h; }   // 33 rounds
        static int CountedLoop130(int h) { long x = 9L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x < 0L; x *= 2L; } while (more); return h; }   // 1 round
        static int CountedLoop131(int h) { ulong x = 1UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x *= 2UL; } while (x <= 4294967296UL); return h; }   // 33 rounds
        static int CountedLoop132(int h) { int x = -100; while (true) { h = h * 31 + x; if (!(x < 5)) break; x *= 2; } return h; }   // 26 rounds
        static int CountedLoop133(int h) { uint x = 4294967295u; while (true) { h = h * 31 + (int)x; if (!(9u <= x)) break; x *= 2u; } return h; }   // 33 rounds
        static int CountedLoop134(int h) { long x = 6L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x != 0L; x <<= 3; } while (more); return h; }   // 22 rounds
        static int CountedLoop135(int h) { for (ulong x = 6UL; 33UL >= x; x -= 2UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 4 rounds
        static int CountedLoop136(int h) { int x = 1; while (true) { if (!(-1 < x)) break; h = h * 31 + x; x *= 2; } return h; }   // 31 rounds
        static int CountedLoop137(int h) { for (uint x = 2147483650u; x != 0u; x *= 2u) h = h * 31 + (int)x; return h; }   // 31 rounds
        static int CountedLoop138(int h) { long x = 7L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x <= 33L; x += 3L; } while (more); return h; }   // 10 rounds
        static int CountedLoop139(int h) { ulong x = 0UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x > 33UL)) break; x *= 2UL; } return h; }   // 1 round
        static int CountedLoop140(int h) { int x = 0; while (true) { if (!(9 != x)) break; h = h * 31 + x; x += 1; } return h; }   // 9 rounds
        static int CountedLoop141(int h) { for (uint x = 11u; 1000u >= x; x -= 1u) h = h * 31 + (int)x; return h; }   // 12 rounds
        static int CountedLoop142(int h) { long x = 12L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x >= 0L; x -= 2L; } while (more); return h; }   // 8 rounds
        static int CountedLoop143(int h) { ulong x = 9UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(0UL < x)) break; x /= 3UL; } return h; }   // 4 rounds
        static int CountedLoop144(int h) { int x = -10; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = x > -2147483643; x *= 2; } while (more); return h; }   // 31 rounds
        static int CountedLoop145(int h) { uint x = 0u; bool more; do { h = h * 31 + (int)x; more = x != 5u; x += 1u; } while (more); return h; }   // 6 rounds
        static int CountedLoop146(int h) { for (long x = 4294967297L; x >= 9223372036854775807L; x *= 2L) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 0 round
        static int CountedLoop147(int h) { for (ulong x = 18446744073709551609UL; x != 33UL; x += 1UL) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 40 rounds
        static int CountedLoop148(int h) { int x = -9; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = x <= 100; x *= 3; } while (more); return h; }   // 19 rounds
        static int CountedLoop149(int h) { for (uint x = 100u; x != 0u; x *= 2u) h = h * 31 + (int)x; return h; }   // 30 rounds
        static int CountedLoop150(int h) { long x = 1L; do { h = h * 31 + (int)(x ^ (x >> 32)); x <<= 1; } while (x < 33L); return h; }   // 6 rounds
        static int CountedLoop151(int h) { ulong x = 18446744073709551615UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(1UL <= x)) break; x <<= 3; } return h; }   // 23 rounds
        static int CountedLoop152(int h) { int x = 1; do { h = h * 31 + x; x <<= 1; } while (1073741824 != x); return h; }   // 30 rounds
        static int CountedLoop153(int h) { uint x = 5u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = 100u > x; x -= 1u; } while (more); return h; }   // 7 rounds
        static int CountedLoop154(int h) { long x = 9L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x > -3L; x <<= 3; } while (more); return h; }   // 21 rounds
        static int CountedLoop155(int h) { for (ulong x = 5UL; x <= 4294967296UL; x <<= 1) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 30 rounds
        static int CountedLoop156(int h) { for (int x = -2147483646; x < 1073741824; x <<= 1) h = h * 31 + x; return h; }   // 29 rounds
        static int CountedLoop157(int h) { uint x = 0u; while (true) { h = h * 31 + (int)x; if (!(x != 9u)) break; x += 1u; } return h; }   // 10 rounds
        static int CountedLoop158(int h) { long x = 1099511627776L; while (true) { if (!(10L <= x)) break; h = h * 31 + (int)(x ^ (x >> 32)); x /= 3L; } return h; }   // 24 rounds
        static int CountedLoop159(int h) { ulong x = 18446744073709551609UL; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x > 4294967296UL; x += 3UL; } while (more); return h; }   // 4 rounds
        static int CountedLoop160(int h) { int x = 2147483643; while (true) { if (!(int.MinValue < x)) break; h = h * 31 + x; x -= -1; } return h; }   // 5 rounds
        static int CountedLoop161(int h) { uint x = 1u; while (true) { h = h * 31 + (int)x; if (!(2147483648u < x)) break; x += 2u; } return h; }   // 1 round
        static int CountedLoop162(int h) { for (long x = 9223372036854775801L; x > 0L; x *= 2L) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 1 round
        static int CountedLoop163(int h) { ulong x = 0UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x == 1000UL)) break; x += 1UL; } return h; }   // 1 round
        static int CountedLoop164(int h) { int x = 1000; while (true) { h = h * 31 + x; if (!(x < 1073741823)) break; x <<= 1; } return h; }   // 22 rounds
        static int CountedLoop165(int h) { uint x = 5u; while (true) { h = h * 31 + (int)x; if (!(x < 100u)) break; x += 3u; } return h; }   // 33 rounds
        static int CountedLoop166(int h) { long x = 9L; while (true) { if (!(x >= 1L)) break; h = h * 31 + (int)(x ^ (x >> 32)); x += -1L; } return h; }   // 9 rounds
        static int CountedLoop167(int h) { ulong x = 1UL; while (true) { if (!(100UL > x)) break; h = h * 31 + (int)(x ^ (x >> 32)); x *= 2UL; } return h; }   // 7 rounds
        static int CountedLoop168(int h) { int x = -100; while (true) { if (!(x < -100)) break; h = h * 31 + x; x += 7; } return h; }   // 0 round
        static int CountedLoop169(int h) { uint x = 101u; while (true) { if (!(2147483648u != x)) break; h = h * 31 + (int)x; x *= 2u; } return h; }   // 31 rounds
        static int CountedLoop170(int h) { long x = -2L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x >= 9223372036854775807L; x /= 10L; } while (more); return h; }   // 1 round
        static int CountedLoop171(int h) { ulong x = 6UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x >= 5000000000UL)) break; x -= 1UL; } return h; }   // 1 round
        static int CountedLoop172(int h) { int x = -2147483642; while (true) { h = h * 31 + x; if (!(2147483641 == x)) break; x *= 3; } return h; }   // 1 round
        static int CountedLoop173(int h) { uint x = 0u; bool more; do { h = h * 31 + (int)x; more = 1000u <= x; x += 1u; } while (more); return h; }   // 1 round
        static int CountedLoop174(int h) { long x = 1099511627778L; while (true) { if (!(x >= 5L)) break; h = h * 31 + (int)(x ^ (x >> 32)); x *= 2L; } return h; }   // 23 rounds
        static int CountedLoop175(int h) { ulong x = 2UL; while (true) { if (!(10UL >= x)) break; h = h * 31 + (int)(x ^ (x >> 32)); x *= 2UL; } return h; }   // 3 rounds
        static int CountedLoop176(int h) { int x = 34; while (true) { if (!(x <= 1000)) break; h = h * 31 + x; x *= 3; } return h; }   // 4 rounds
        static int CountedLoop177(int h) { uint x = 4294967295u; while (true) { if (!(9u < x)) break; h = h * 31 + (int)x; x /= 10u; } return h; }   // 9 rounds
        static int CountedLoop178(int h) { long x = -9223372036854775807L; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)(x ^ (x >> 32)); more = x <= -1024L; x += -1L; } while (more); return h; }   // 3 rounds
        static int CountedLoop179(int h) { ulong x = 9223372036854775807UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x /= 3UL; } while (x >= 100UL); return h; }   // 36 rounds
        static int CountedLoop180(int h) { for (int x = 2147483643; 1073741823 < x; x += 1) h = h * 31 + x; return h; }   // 5 rounds
        static int CountedLoop181(int h) { uint x = 2u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = x > 0u; x *= 2u; } while (more); return h; }   // 32 rounds
        static int CountedLoop182(int h) { long x = 5L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = 10L >= x; x += 1L; } while (more); return h; }   // 7 rounds
        static int CountedLoop183(int h) { ulong x = 9223372036854775809UL; do { h = h * 31 + (int)(x ^ (x >> 32)); x <<= 1; } while (x < 5UL); return h; }   // 3 rounds
        static int CountedLoop184(int h) { int x = 1; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + x; more = x >= 1073741824; x /= 3; } while (more); return h; }   // 1 round
        static int CountedLoop185(int h) { uint x = 12u; bool more; do { if ((h & 1) == 0) { for (int k = h & 3; k >= 0; k--) h = h * 7 + k; } h = h * 31 + (int)x; more = 2147483648u <= x; x += 1u; } while (more); return h; }   // 1 round
        static int CountedLoop186(int h) { long x = -9223372036854775801L; bool more; do { h = h * 31 + (int)(x ^ (x >> 32)); more = x <= 4611686018427387904L; x += -3L; } while (more); return h; }   // 4 rounds
        static int CountedLoop187(int h) { ulong x = 1UL; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(0UL > x)) break; x += 3UL; } return h; }   // 1 round
        static int CountedLoop188(int h) { int x = -100; while (true) { h = h * 31 + x; if (!(0 != x)) break; x *= 2; } return h; }   // 31 rounds
        static int CountedLoop189(int h) { uint x = 2u; while (true) { if (!(x != 0u)) break; h = h * 31 + (int)x; x *= 2u; } return h; }   // 31 rounds
        static int CountedLoop190(int h) { long x = 0L; while (true) { h = h * 31 + (int)(x ^ (x >> 32)); if (!(x == 9223372036854775801L)) break; x >>= 8; } return h; }   // 1 round
        static int CountedLoop191(int h) { for (ulong x = 6UL; x > 5UL; x <<= 8) h = h * 31 + (int)(x ^ (x >> 32)); return h; }   // 8 rounds

        static int CountedLoops0(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop0(h);
                case 1: return CountedLoop1(h);
                case 2: return CountedLoop2(h);
                case 3: return CountedLoop3(h);
                case 4: return CountedLoop4(h);
                case 5: return CountedLoop5(h);
                case 6: return CountedLoop6(h);
                case 7: return CountedLoop7(h);
                case 8: return CountedLoop8(h);
                case 9: return CountedLoop9(h);
                case 10: return CountedLoop10(h);
                default: return CountedLoop11(h);
            }
        }
        static void CountedLoopsKernel0(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops0(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops1(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop12(h);
                case 1: return CountedLoop13(h);
                case 2: return CountedLoop14(h);
                case 3: return CountedLoop15(h);
                case 4: return CountedLoop16(h);
                case 5: return CountedLoop17(h);
                case 6: return CountedLoop18(h);
                case 7: return CountedLoop19(h);
                case 8: return CountedLoop20(h);
                case 9: return CountedLoop21(h);
                case 10: return CountedLoop22(h);
                default: return CountedLoop23(h);
            }
        }
        static void CountedLoopsKernel1(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops1(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops2(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop24(h);
                case 1: return CountedLoop25(h);
                case 2: return CountedLoop26(h);
                case 3: return CountedLoop27(h);
                case 4: return CountedLoop28(h);
                case 5: return CountedLoop29(h);
                case 6: return CountedLoop30(h);
                case 7: return CountedLoop31(h);
                case 8: return CountedLoop32(h);
                case 9: return CountedLoop33(h);
                case 10: return CountedLoop34(h);
                default: return CountedLoop35(h);
            }
        }
        static void CountedLoopsKernel2(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops2(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops3(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop36(h);
                case 1: return CountedLoop37(h);
                case 2: return CountedLoop38(h);
                case 3: return CountedLoop39(h);
                case 4: return CountedLoop40(h);
                case 5: return CountedLoop41(h);
                case 6: return CountedLoop42(h);
                case 7: return CountedLoop43(h);
                case 8: return CountedLoop44(h);
                case 9: return CountedLoop45(h);
                case 10: return CountedLoop46(h);
                default: return CountedLoop47(h);
            }
        }
        static void CountedLoopsKernel3(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops3(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops4(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop48(h);
                case 1: return CountedLoop49(h);
                case 2: return CountedLoop50(h);
                case 3: return CountedLoop51(h);
                case 4: return CountedLoop52(h);
                case 5: return CountedLoop53(h);
                case 6: return CountedLoop54(h);
                case 7: return CountedLoop55(h);
                case 8: return CountedLoop56(h);
                case 9: return CountedLoop57(h);
                case 10: return CountedLoop58(h);
                default: return CountedLoop59(h);
            }
        }
        static void CountedLoopsKernel4(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops4(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops5(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop60(h);
                case 1: return CountedLoop61(h);
                case 2: return CountedLoop62(h);
                case 3: return CountedLoop63(h);
                case 4: return CountedLoop64(h);
                case 5: return CountedLoop65(h);
                case 6: return CountedLoop66(h);
                case 7: return CountedLoop67(h);
                case 8: return CountedLoop68(h);
                case 9: return CountedLoop69(h);
                case 10: return CountedLoop70(h);
                default: return CountedLoop71(h);
            }
        }
        static void CountedLoopsKernel5(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops5(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops6(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop72(h);
                case 1: return CountedLoop73(h);
                case 2: return CountedLoop74(h);
                case 3: return CountedLoop75(h);
                case 4: return CountedLoop76(h);
                case 5: return CountedLoop77(h);
                case 6: return CountedLoop78(h);
                case 7: return CountedLoop79(h);
                case 8: return CountedLoop80(h);
                case 9: return CountedLoop81(h);
                case 10: return CountedLoop82(h);
                default: return CountedLoop83(h);
            }
        }
        static void CountedLoopsKernel6(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops6(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops7(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop84(h);
                case 1: return CountedLoop85(h);
                case 2: return CountedLoop86(h);
                case 3: return CountedLoop87(h);
                case 4: return CountedLoop88(h);
                case 5: return CountedLoop89(h);
                case 6: return CountedLoop90(h);
                case 7: return CountedLoop91(h);
                case 8: return CountedLoop92(h);
                case 9: return CountedLoop93(h);
                case 10: return CountedLoop94(h);
                default: return CountedLoop95(h);
            }
        }
        static void CountedLoopsKernel7(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops7(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops8(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop96(h);
                case 1: return CountedLoop97(h);
                case 2: return CountedLoop98(h);
                case 3: return CountedLoop99(h);
                case 4: return CountedLoop100(h);
                case 5: return CountedLoop101(h);
                case 6: return CountedLoop102(h);
                case 7: return CountedLoop103(h);
                case 8: return CountedLoop104(h);
                case 9: return CountedLoop105(h);
                case 10: return CountedLoop106(h);
                default: return CountedLoop107(h);
            }
        }
        static void CountedLoopsKernel8(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops8(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops9(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop108(h);
                case 1: return CountedLoop109(h);
                case 2: return CountedLoop110(h);
                case 3: return CountedLoop111(h);
                case 4: return CountedLoop112(h);
                case 5: return CountedLoop113(h);
                case 6: return CountedLoop114(h);
                case 7: return CountedLoop115(h);
                case 8: return CountedLoop116(h);
                case 9: return CountedLoop117(h);
                case 10: return CountedLoop118(h);
                default: return CountedLoop119(h);
            }
        }
        static void CountedLoopsKernel9(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops9(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops10(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop120(h);
                case 1: return CountedLoop121(h);
                case 2: return CountedLoop122(h);
                case 3: return CountedLoop123(h);
                case 4: return CountedLoop124(h);
                case 5: return CountedLoop125(h);
                case 6: return CountedLoop126(h);
                case 7: return CountedLoop127(h);
                case 8: return CountedLoop128(h);
                case 9: return CountedLoop129(h);
                case 10: return CountedLoop130(h);
                default: return CountedLoop131(h);
            }
        }
        static void CountedLoopsKernel10(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops10(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops11(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop132(h);
                case 1: return CountedLoop133(h);
                case 2: return CountedLoop134(h);
                case 3: return CountedLoop135(h);
                case 4: return CountedLoop136(h);
                case 5: return CountedLoop137(h);
                case 6: return CountedLoop138(h);
                case 7: return CountedLoop139(h);
                case 8: return CountedLoop140(h);
                case 9: return CountedLoop141(h);
                case 10: return CountedLoop142(h);
                default: return CountedLoop143(h);
            }
        }
        static void CountedLoopsKernel11(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops11(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops12(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop144(h);
                case 1: return CountedLoop145(h);
                case 2: return CountedLoop146(h);
                case 3: return CountedLoop147(h);
                case 4: return CountedLoop148(h);
                case 5: return CountedLoop149(h);
                case 6: return CountedLoop150(h);
                case 7: return CountedLoop151(h);
                case 8: return CountedLoop152(h);
                case 9: return CountedLoop153(h);
                case 10: return CountedLoop154(h);
                default: return CountedLoop155(h);
            }
        }
        static void CountedLoopsKernel12(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops12(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops13(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop156(h);
                case 1: return CountedLoop157(h);
                case 2: return CountedLoop158(h);
                case 3: return CountedLoop159(h);
                case 4: return CountedLoop160(h);
                case 5: return CountedLoop161(h);
                case 6: return CountedLoop162(h);
                case 7: return CountedLoop163(h);
                case 8: return CountedLoop164(h);
                case 9: return CountedLoop165(h);
                case 10: return CountedLoop166(h);
                default: return CountedLoop167(h);
            }
        }
        static void CountedLoopsKernel13(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops13(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops14(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop168(h);
                case 1: return CountedLoop169(h);
                case 2: return CountedLoop170(h);
                case 3: return CountedLoop171(h);
                case 4: return CountedLoop172(h);
                case 5: return CountedLoop173(h);
                case 6: return CountedLoop174(h);
                case 7: return CountedLoop175(h);
                case 8: return CountedLoop176(h);
                case 9: return CountedLoop177(h);
                case 10: return CountedLoop178(h);
                default: return CountedLoop179(h);
            }
        }
        static void CountedLoopsKernel14(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops14(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        static int CountedLoops15(int which, int h)
        {
            switch (which)
            {
                case 0: return CountedLoop180(h);
                case 1: return CountedLoop181(h);
                case 2: return CountedLoop182(h);
                case 3: return CountedLoop183(h);
                case 4: return CountedLoop184(h);
                case 5: return CountedLoop185(h);
                case 6: return CountedLoop186(h);
                case 7: return CountedLoop187(h);
                case 8: return CountedLoop188(h);
                case 9: return CountedLoop189(h);
                case 10: return CountedLoop190(h);
                default: return CountedLoop191(h);
            }
        }
        static void CountedLoopsKernel15(Index1D i, ArrayView<int> h, ArrayView<int> o) => o[i] = CountedLoops15(i % CountedLoopsPerKernel, h[i / CountedLoopsPerKernel]);

        [TestMethod]
        public async Task CountedLoops_LikeCSharp() => await RunEmulatedTest(async accelerator =>
        {
            int[] seeds = { 0, 1, -7, 123456789 }; string wrong = ""; int bad = 0;
            using var h = accelerator.Allocate1D(seeds); using var o = accelerator.Allocate1D<int>(seeds.Length * CountedLoopsPerKernel);
            async Task Check(int first, Action<Index1D, ArrayView<int>, ArrayView<int>> kernel, Func<int, int, int> host)
            {
                try { accelerator.LoadAutoGroupedStreamKernel(kernel)((int)o.Length, h.View, o.View); await accelerator.SynchronizeAsync(); }
                catch (Exception e) { bad++; wrong += $" CountedLoopsKernel{first / CountedLoopsPerKernel}: {(e.InnerException ?? e).GetType().Name} {(e.InnerException ?? e).Message};"; return; }
                var got = await o.CopyToHostAsync<int>();
                for (int which = 0; which < CountedLoopsPerKernel; which++)
                    for (int s = 0; s < seeds.Length; s++)
                    {
                        int g = got[s * CountedLoopsPerKernel + which], w = host(which, seeds[s]);
                        if (g != w) { bad++; wrong += $" CountedLoop{first + which}({seeds[s]}) = {g}, C# {w};"; break; }
                    }
            }
            await Check(0, CountedLoopsKernel0, CountedLoops0);
            await Check(12, CountedLoopsKernel1, CountedLoops1);
            await Check(24, CountedLoopsKernel2, CountedLoops2);
            await Check(36, CountedLoopsKernel3, CountedLoops3);
            await Check(48, CountedLoopsKernel4, CountedLoops4);
            await Check(60, CountedLoopsKernel5, CountedLoops5);
            await Check(72, CountedLoopsKernel6, CountedLoops6);
            await Check(84, CountedLoopsKernel7, CountedLoops7);
            await Check(96, CountedLoopsKernel8, CountedLoops8);
            await Check(108, CountedLoopsKernel9, CountedLoops9);
            await Check(120, CountedLoopsKernel10, CountedLoops10);
            await Check(132, CountedLoopsKernel11, CountedLoops11);
            await Check(144, CountedLoopsKernel12, CountedLoops12);
            await Check(156, CountedLoopsKernel13, CountedLoops13);
            await Check(168, CountedLoopsKernel14, CountedLoops14);
            await Check(180, CountedLoopsKernel15, CountedLoops15);
            if (bad > 0) throw new Exception($"{bad} loops differ:{wrong}");
        });
    }
}
