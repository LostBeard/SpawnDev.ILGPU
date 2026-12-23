// Written by Scripts/ControlFlowTests/gen_flow_kernels.py 1 32: change the script, not this file.
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

#pragma warning disable CS0162 // unreachable code: a random goto may skip a block for good
#pragma warning disable CS0164 // unreferenced label

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Random control flow against the kernel run on the CPU accelerator: forward gotos, loops with break and continue, gotos out
    // of loops, returns, switches; the last ones as functions that return a value. The checks are FlowCheck and FlowCheckBehindABarrier in BackendTestBase.StructuredJoins.cs.
    public abstract partial class BackendTestBase
    {
        public struct FlowPair { public int P; public long Q; }
        public struct FlowState { public int X; public long Y; public byte Z; public FlowPair In; public int W; }

        static void FlowStep(ref FlowState s, ref int x, int v)
        {
            for (int k = 0; k < (v & 3) + 1; k++)
            {
                if ((v & 8) != 0) { s.Y += v * (long)x; s.X ^= k + v; }
                else if ((s.Y & 4) == 0) { s.Z = (byte)(s.Z + v); s.In.Q -= x; }
                else x += s.W;
                if ((s.X & 16) != 0) { s.In = new FlowPair { P = s.In.P + k, Q = s.Y ^ v }; continue; }
                s.W = s.W * 3 + k;
            }
        }

        static int FlowSum(FlowState s) => s.X ^ (int)s.Y ^ (int)(s.Y >> 32) * 5 ^ s.Z << 9 ^ s.In.P * 3 ^ (int)s.In.Q ^ (int)(s.In.Q >> 32) * 7 ^ s.W;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel1(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 1) & 255], c = i;
                c = (c ^ 1001012) + a;
                a = a * 3 - c;
                if (d[(b + 34) & 255] < 0) goto L2;
                c = (c ^ 1001019) + a;
                a += d[(c + 81) & 255] >> 3;
                int n0 = (a & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    c = (c ^ 1001026) + a;
                    a += d[(c + 108) & 255] >> 3;
                    if ((((b & 3) == 0 && d[(c + 42) & 255] < 0) || (c & 16) != 0)) goto L6;
                    goto L6;
                    b = (b ^ 1001033) + a;
                    a = a * 5 - b;
                    if (((a & 3) == 3 || ((c & 2) != 0 && (a & 16) != 0))) goto L6;
                    if ((c & 7) < 4) goto L6;
                L6:
                    c = (c ^ 1001040) + a;
                    a = a * 3 - c;
                    if ((b & 16) != 0) goto L3;
                }
                if ((c & 3) == 1) goto L2;
            L2:
                c = (c ^ 1001047) + a;
                a = a * 3 - c;
                int n1 = (a & 3) + 1;
                while (n1 > 0)
                {
                    n1--;
                    a = (a ^ 1001054) + c;
                    c += d[(a + 88) & 255] >> 3;
                    int n2 = (c & 3) + 1;
                    while (n2 > 0)
                    {
                        n2--;
                        c = (c ^ 1001061) + b;
                        b = b * 7 - c;
                        if ((((b & 4) != 0 && (c & 7) < 2) && d[(a + 80) & 255] < 0)) goto L11;
                    L11:
                        c = (c ^ 1001068) + b;
                        b ^= c << 1;
                        if (((b ^ a) & 5) != 0) goto L9;
                        if (((b & 7) < 4 && d[(a + 21) & 255] < 0)) continue;
                    }
                    if ((b > c || (a & 7) < 3)) goto L8;
                L8:
                    c = (c ^ 1001075) + a;
                    a += d[(c + 86) & 255] >> 3;
                    if (d[(c + 8) & 255] < 0) goto L9;
                L9:
                    a = (a ^ 1001082) + c;
                    c += d[(a + 34) & 255] >> 3;
                    if ((((b & 3) == 3 || ((a ^ b) & 5) != 0) && ((b ^ a) & 5) != 0)) goto L3;
                }
                if (d[(b + 78) & 255] < 0) goto L3;
                if (((a & 3) == 1 || (((a ^ a) & 5) != 0 || ((c ^ b) & 5) != 0))) goto L3;
            L3:
                a = (a ^ 1001089) + c;
                c ^= a << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel2(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 2) & 255], c = i;
                a = (a ^ 1002021) + c;
                c ^= a << 1;
                if ((a & 16) != 0) goto L1;
            L1:
                c = (c ^ 1002028) + b;
                b = b * 3 - c;
                if ((((a & 2) != 0 || (c & 8) != 0) || d[(b + 91) & 255] < 0)) goto L2;
            L2:
                c = (c ^ 1002035) + a;
                a = a * 5 - c;
                if (((b ^ b) & 5) != 0) goto L3;
            L3:
                c = (c ^ 1002042) + a;
                a = a * 5 - c;
                int n0 = (c & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    c = (c ^ 1002049) + b;
                    b += d[(c + 79) & 255] >> 3;
                    if ((b & 3) == 0) goto L6;
                    if ((((a & 3) == 1 || (c & 7) < 3) && (((a ^ a) & 5) != 0 && a > c))) goto L5;
                L5:
                    a = (a ^ 1002056) + c;
                    c = c * 3 - a;
                    if (((d[(b + 79) & 255] < 0 && (b & 3) == 0) && ((a & 7) < 4 || (b & 1) != 0))) continue;
                    if ((((a & 32) != 0 && (a & 4) != 0) && ((c ^ c) & 5) != 0)) { o[i] = a ^ 686; return; }
                L6:
                    a = (a ^ 1002063) + c;
                    c = c * 5 - a;
                    int n1 = (c & 3) + 1;
                    while (true)
                    {
                        if (--n1 < 0) break;
                        a = (a ^ 1002070) + c;
                        c += d[(a + 25) & 255] >> 3;
                        if ((b & 7) < 5) break;
                        c = (c ^ 1002077) + a;
                        a = a * 5 - c;
                        if ((c & 3) == 0) goto L7;
                        if (b > c) goto L7;
                    }
                    if (a > b) break;
                L7:
                    a = (a ^ 1002084) + c;
                    c += d[(a + 1) & 255] >> 3;
                    if ((a & 7) < 4) break;
                }
                if ((((b & 3) == 3 || (a & 7) < 3) || (c > b && d[(a + 89) & 255] < 0))) { o[i] = a ^ 260; return; }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel3(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 3) & 255], c = i;
                c = (c ^ 1003030) + a;
                a = a * 7 - c;
                if ((((c & 7) < 4 && (c & 1) != 0) && (d[(a + 49) & 255] < 0 || (b & 3) == 3))) goto L4;
                goto L3;
                b = (b ^ 1003037) + c;
                c = c * 7 - b;
                if ((c & 1) != 0) goto L5;
                a = (a ^ 1003044) + b;
                b ^= a << 1;
                switch (c & 7)
                {
                    case 0: goto L5;
                    case 1: a += 22; break;
                    case 2: b += 9; break;
                }
            L3:
                a = (a ^ 1003051) + b;
                b += d[(a + 109) & 255] >> 3;
                switch (b & 7)
                {
                    case 0: { o[i] = a ^ 285; return; }
                    case 1: { o[i] = a ^ 317; return; }
                    case 2: goto L6;
                }
            L4:
                a = (a ^ 1003058) + c;
                c ^= a << 1;
                if (((b & 8) != 0 && (c & 7) < 6)) goto L5;
                if (((c ^ b) & 5) != 0) goto L6;
                goto L6;
            L5:
                a = (a ^ 1003065) + b;
                b ^= a << 1;
                if (c > a) goto L6;
                if ((((b & 3) == 2 && ((b ^ c) & 5) != 0) && ((c ^ c) & 5) != 0)) goto L6;
            L6:
                c = (c ^ 1003072) + a;
                a += d[(c + 112) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel4(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 4) & 255], c = i;
                b = (b ^ 1004039) + a;
                a = a * 5 - b;
                if (((a ^ a) & 5) != 0) goto L6;
                goto L2;
                c = (c ^ 1004046) + b;
                b += d[(c + 69) & 255] >> 3;
                if ((b & 7) < 6) goto L5;
                if ((((c ^ b) & 5) != 0 && (((c ^ b) & 5) != 0 || (a & 32) != 0))) goto L4;
            L2:
                b = (b ^ 1004053) + c;
                c += d[(b + 37) & 255] >> 3;
                switch (c & 7)
                {
                    case 0: goto L6;
                    case 1: goto L6;
                    case 2: a += 3; break;
                }
                c = (c ^ 1004060) + a;
                a ^= c << 1;
                if (((((b ^ c) & 5) != 0 && (b & 32) != 0) && ((a & 4) != 0 && (b & 7) < 3))) goto L6;
                goto L6;
            L4:
                b = (b ^ 1004067) + a;
                a = a * 3 - b;
                if (c > c) goto L5;
            L5:
                b = (b ^ 1004074) + a;
                a = a * 7 - b;
                if (a > b) goto L6;
            L6:
                b = (b ^ 1004081) + a;
                a += d[(b + 165) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel5(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 5) & 255], c = i;
                b = (b ^ 1005048) + c;
                c ^= b << 1;
                switch (a & 3)
                {
                    case 0: a += 23; break;
                    case 1: goto L4;
                    case 2: goto L2;
                    case 3: goto L5;
                }
                b = (b ^ 1005055) + a;
                a += d[(b + 195) & 255] >> 3;
                if (((d[(a + 69) & 255] < 0 && ((a ^ c) & 5) != 0) || ((a & 4) != 0 && ((c ^ c) & 5) != 0))) goto L2;
            L2:
                b = (b ^ 1005062) + a;
                a ^= b << 1;
                int n0 = (a & 3) + 1;
                while (n0 > 0)
                {
                    n0--;
                    b = (b ^ 1005069) + c;
                    c = c * 7 - b;
                    if ((((a ^ a) & 5) != 0 || (a & 3) == 2)) goto L5;
                    goto L9;
                    a = (a ^ 1005076) + b;
                    b ^= a << 1;
                    int n1 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n1 < 0) break;
                        a = (a ^ 1005083) + c;
                        c ^= a << 1;
                        if ((((c ^ b) & 5) != 0 || ((b ^ a) & 5) != 0)) continue;
                        a = (a ^ 1005090) + c;
                        c += d[(a + 161) & 255] >> 3;
                        if (b > a) continue;
                        b = (b ^ 1005097) + c;
                        c = c * 5 - b;
                        if (c > a) continue;
                    }
                    if ((d[(b + 71) & 255] < 0 || (b & 32) != 0)) goto L9;
                    if (d[(b + 64) & 255] < 0) goto L4;
                    b = (b ^ 1005104) + c;
                    c = c * 7 - b;
                    if ((c & 16) != 0) goto L9;
                L9:
                    a = (a ^ 1005111) + c;
                    c = c * 5 - a;
                    if (d[(c + 70) & 255] < 0) goto L5;
                    if ((a & 7) < 5) break;
                }
                if ((a & 7) < 2) goto L3;
            L3:
                c = (c ^ 1005118) + a;
                a = a * 5 - c;
                int n2 = (a & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                    a = (a ^ 1005125) + c;
                    c += d[(a + 183) & 255] >> 3;
                    if (((((c ^ b) & 5) != 0 || (b & 16) != 0) || (a & 7) < 5)) goto L16;
                    b = (b ^ 1005132) + a;
                    a = a * 3 - b;
                    if (((c ^ b) & 5) != 0) break;
                    c = (c ^ 1005139) + b;
                    b ^= c << 1;
                    if (((b & 3) == 2 || ((a & 8) != 0 || (a & 7) < 2))) goto L4;
                L16:
                    c = (c ^ 1005146) + b;
                    b ^= c << 1;
                    if ((((b & 4) != 0 && (b & 7) < 6) && ((c & 3) == 0 || d[(b + 50) & 255] < 0))) goto L4;
                    if ((b & 32) != 0) goto L4;
                }
                if (((b & 3) == 1 && d[(b + 42) & 255] < 0)) goto L5;
            L4:
                a = (a ^ 1005153) + b;
                b += d[(a + 179) & 255] >> 3;
                for (int n3 = (a & 3) + 1; n3 > 0; n3--)
                {
                    c = (c ^ 1005160) + a;
                    a = a * 3 - c;
                    if (d[(a + 13) & 255] < 0) goto L18;
                    goto L19;
                L18:
                    b = (b ^ 1005167) + a;
                    a += d[(b + 146) & 255] >> 3;
                    if (((b & 7) < 6 || ((c & 7) < 5 || (a & 7) < 3))) continue;
                L19:
                    b = (b ^ 1005174) + c;
                    c += d[(b + 188) & 255] >> 3;
                    for (int n4 = (c & 3) + 1; n4 > 0; n4--)
                    {
                        a = (a ^ 1005181) + c;
                        c ^= a << 1;
                        if ((b & 3) == 0) goto L5;
                        b = (b ^ 1005188) + a;
                        a += d[(b + 191) & 255] >> 3;
                        if ((((b ^ a) & 5) != 0 || ((c & 8) != 0 && (c & 3) == 1))) goto L23;
                        if (((a > b || (b & 3) == 3) && ((a & 8) != 0 || (a & 3) == 1))) continue;
                    L23:
                        b = (b ^ 1005195) + a;
                        a = a * 5 - b;
                        if ((a & 7) < 3) continue;
                        if ((((c ^ a) & 5) != 0 || ((b & 7) < 6 && a > c))) goto L20;
                    }
                    if (((b & 16) != 0 || (c & 3) == 1)) continue;
                L20:
                    c = (c ^ 1005202) + a;
                    a = a * 3 - c;
                    if (((a > a && (c & 1) != 0) && c > a)) goto L5;
                }
                if ((b & 7) < 2) goto L5;
            L5:
                b = (b ^ 1005209) + c;
                c = c * 5 - b;
                for (int n5 = (c & 3) + 1; n5 > 0; n5--)
                {
                    b = (b ^ 1005216) + a;
                    a = a * 3 - b;
                    if ((a & 3) == 1) continue;
                    b = (b ^ 1005223) + c;
                    c += d[(b + 97) & 255] >> 3;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel6(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 6) & 255], c = i;
                a = (a ^ 1006057) + b;
                b += d[(a + 195) & 255] >> 3;
                int n0 = (c & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    c = (c ^ 1006064) + b;
                    b = b * 3 - c;
                    if ((a & 3) == 2) { o[i] = a ^ 552; return; }
                    b = (b ^ 1006071) + a;
                    a = a * 5 - b;
                    if ((((a & 2) != 0 && ((c ^ b) & 5) != 0) && (((c ^ c) & 5) != 0 || (c & 2) != 0))) goto L2;
                    a = (a ^ 1006078) + c;
                    c += d[(a + 48) & 255] >> 3;
                    if (((b & 2) != 0 || (b > a || a > c))) goto L3;
                    if ((b & 3) == 3) { o[i] = a ^ 196; return; }
                }
                if ((b > c || c > b)) goto L1;
                goto L5;
            L1:
                b = (b ^ 1006085) + c;
                c ^= b << 1;
                int n1 = (b & 3) + 1;
                while (true)
                {
                    if (--n1 < 0) break;
                    c = (c ^ 1006092) + b;
                    b += d[(c + 124) & 255] >> 3;
                    if (((c & 3) == 2 && ((b & 3) == 0 || d[(a + 87) & 255] < 0))) goto L10;
                    goto L11;
                L10:
                    a = (a ^ 1006099) + c;
                    c += d[(a + 160) & 255] >> 3;
                    if ((c & 1) != 0) goto L11;
                L11:
                    c = (c ^ 1006106) + b;
                    b = b * 5 - c;
                    if (b > b) goto L3;
                }
                if (((b ^ b) & 5) != 0) goto L2;
                goto L4;
            L2:
                b = (b ^ 1006113) + c;
                c ^= b << 1;
                int n2 = (c & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                    c = (c ^ 1006120) + a;
                    a = a * 3 - c;
                    if (b > a) goto L13;
                    if ((c & 3) == 1) goto L3;
                L13:
                    a = (a ^ 1006127) + c;
                    c ^= a << 1;
                    int n3 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n3 < 0) break;
                        a = (a ^ 1006134) + c;
                        c += d[(a + 107) & 255] >> 3;
                        if (c > b) goto L15;
                    L15:
                        a = (a ^ 1006141) + b;
                        b ^= a << 1;
                        if (((a & 3) == 1 && (a & 3) == 0)) goto L5;
                    }
                    if ((c & 1) != 0) goto L3;
                }
                if (((d[(a + 54) & 255] < 0 || d[(b + 68) & 255] < 0) && ((a & 1) != 0 && d[(b + 46) & 255] < 0))) goto L4;
            L3:
                b = (b ^ 1006148) + a;
                a += d[(b + 88) & 255] >> 3;
                for (int n4 = (b & 3) + 1; n4 > 0; n4--)
                {
                    b = (b ^ 1006155) + c;
                    c ^= b << 1;
                    if ((((c ^ b) & 5) != 0 && ((b & 1) != 0 && d[(a + 67) & 255] < 0))) goto L17;
                L17:
                    c = (c ^ 1006162) + b;
                    b = b * 7 - c;
                    int n5 = (a & 3) + 1;
                    while (n5 > 0)
                    {
                        n5--;
                        b = (b ^ 1006169) + c;
                        c = c * 3 - b;
                        if ((a & 7) < 5) goto L19;
                        if (((((a ^ c) & 5) != 0 || (c & 3) == 3) || (d[(a + 14) & 255] < 0 && (a & 7) < 2))) goto L20;
                    L19:
                        a = (a ^ 1006176) + c;
                        c ^= a << 1;
                        if (((c ^ c) & 5) != 0) goto L4;
                    L20:
                        c = (c ^ 1006183) + a;
                        a = a * 7 - c;
                        if (((a ^ b) & 5) != 0) goto L4;
                    }
                    if ((b > a || (c & 7) < 4)) goto L5;
                }
                if ((((c ^ a) & 5) != 0 || d[(b + 31) & 255] < 0)) goto L5;
            L4:
                a = (a ^ 1006190) + b;
                b = b * 7 - a;
                for (int n6 = (b & 3) + 1; n6 > 0; n6--)
                {
                    a = (a ^ 1006197) + b;
                    b = b * 3 - a;
                    int n7 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n7 < 0) break;
                        b = (b ^ 1006204) + a;
                        a += d[(b + 181) & 255] >> 3;
                        if (b > a) goto L26;
                        c = (c ^ 1006211) + b;
                        b ^= c << 1;
                        if ((a & 3) == 3) continue;
                        c = (c ^ 1006218) + b;
                        b ^= c << 1;
                        if (((b & 1) != 0 || c > a)) goto L26;
                    L26:
                        b = (b ^ 1006225) + a;
                        a = a * 7 - b;
                        if (((c > c || (c & 1) != 0) || ((b & 4) != 0 && d[(a + 8) & 255] < 0))) break;
                    }
                    if ((((a & 32) != 0 || (b & 3) == 3) && (a & 4) != 0)) goto L22;
                L22:
                    c = (c ^ 1006232) + b;
                    b += d[(c + 151) & 255] >> 3;
                    if (d[(c + 63) & 255] < 0) goto L5;
                }
                if ((c & 7) < 4) goto L5;
            L5:
                b = (b ^ 1006239) + c;
                c = c * 7 - b;
                int n8 = (c & 3) + 1;
                while (n8 > 0)
                {
                    n8--;
                    b = (b ^ 1006246) + c;
                    c = c * 5 - b;
                    int n9 = (b & 3) + 1;
                    while (n9 > 0)
                    {
                        n9--;
                        a = (a ^ 1006253) + c;
                        c ^= a << 1;
                        if ((a & 1) != 0) goto L30;
                    L30:
                        c = (c ^ 1006260) + a;
                        a ^= c << 1;
                        if (((b ^ b) & 5) != 0) goto L28;
                        if ((b & 3) == 0) continue;
                    }
                    if ((((b & 7) < 3 && ((a ^ b) & 5) != 0) && ((c & 3) == 2 && (a & 3) == 0))) goto L28;
                L28:
                    c = (c ^ 1006267) + a;
                    a += d[(c + 187) & 255] >> 3;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel7(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 7) & 255], c = i;
                a = (a ^ 1007066) + b;
                b += d[(a + 166) & 255] >> 3;
                if ((a & 7) < 4) goto L2;
                goto L5;
                a = (a ^ 1007073) + c;
                c ^= a << 1;
                if ((((c & 3) == 2 || d[(c + 73) & 255] < 0) && ((c & 7) < 5 || c > c))) goto L2;
                goto L4;
            L2:
                a = (a ^ 1007080) + c;
                c = c * 7 - a;
                if (a > a) goto L7;
                c = (c ^ 1007087) + a;
                a ^= c << 1;
                if (d[(c + 60) & 255] < 0) goto L5;
            L4:
                a = (a ^ 1007094) + b;
                b ^= a << 1;
                if ((((a ^ c) & 5) != 0 && b > b)) goto L7;
            L5:
                a = (a ^ 1007101) + b;
                b ^= a << 1;
                if ((a & 7) < 2) goto L7;
                goto L7;
                b = (b ^ 1007108) + c;
                c = c * 3 - b;
                if (c > c) goto L7;
                if (((a & 3) == 0 || (a & 1) != 0)) goto L7;
            L7:
                a = (a ^ 1007115) + c;
                c = c * 7 - a;
                if ((((b & 7) < 4 && (c & 32) != 0) && ((c & 16) != 0 || ((c ^ a) & 5) != 0))) { o[i] = a ^ 616; return; }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel8(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 8) & 255], c = i;
                b = (b ^ 1008075) + c;
                c ^= b << 1;
                switch (a & 3)
                {
                    case 0: goto L4;
                    case 1: goto L1;
                    case 2: b += 5; break;
                }
            L1:
                b = (b ^ 1008082) + a;
                a ^= b << 1;
                if ((((b & 3) == 0 && (b & 7) < 4) && (c & 2) != 0)) goto L6;
                c = (c ^ 1008089) + b;
                b = b * 7 - c;
                if ((((c ^ b) & 5) != 0 && ((b & 7) < 5 || (a & 3) == 2))) goto L4;
                b = (b ^ 1008096) + c;
                c += d[(b + 180) & 255] >> 3;
                if (((b & 4) != 0 || (a & 8) != 0)) goto L4;
                goto L5;
            L4:
                a = (a ^ 1008103) + c;
                c ^= a << 1;
                if (((a ^ c) & 5) != 0) goto L5;
                goto L6;
            L5:
                c = (c ^ 1008110) + b;
                b = b * 5 - c;
                if (((c & 3) == 1 && ((a & 3) == 3 || d[(c + 11) & 255] < 0))) goto L6;
            L6:
                b = (b ^ 1008117) + c;
                c += d[(b + 92) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel9(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 9) & 255], c = i;
                c = (c ^ 1009084) + b;
                b += d[(c + 68) & 255] >> 3;
                switch (c & 3)
                {
                    case 0: goto L4;
                    case 1: goto L4;
                    case 2: c += 27; break;
                    case 3: goto L2;
                }
                a = (a ^ 1009091) + c;
                c = c * 7 - a;
                if (((b ^ a) & 5) != 0) goto L2;
            L2:
                a = (a ^ 1009098) + c;
                c = c * 3 - a;
                if ((a & 3) == 1) goto L3;
                goto L4;
            L3:
                c = (c ^ 1009105) + a;
                a ^= c << 1;
                if (d[(a + 71) & 255] < 0) goto L4;
            L4:
                c = (c ^ 1009112) + a;
                a ^= c << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel10(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 10) & 255], c = i;
                a = (a ^ 1010093) + b;
                b += d[(a + 123) & 255] >> 3;
                int n0 = (b & 3) + 1;
                while (n0 > 0)
                {
                    n0--;
                    a = (a ^ 1010100) + c;
                    c = c * 5 - a;
                    int n1 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n1 < 0) break;
                        b = (b ^ 1010107) + a;
                        a = a * 5 - b;
                        if (((b > a && (c & 2) != 0) || d[(a + 8) & 255] < 0)) break;
                        if ((((b & 8) != 0 && (c & 16) != 0) && (a > b || (a & 7) < 2))) goto L3;
                        a = (a ^ 1010114) + b;
                        b += d[(a + 116) & 255] >> 3;
                        if ((b & 3) == 1) goto L5;
                    }
                    if ((((a & 2) != 0 || d[(c + 62) & 255] < 0) || d[(a + 62) & 255] < 0)) break;
                    goto L9;
                    a = (a ^ 1010121) + b;
                    b = b * 3 - a;
                    if (((b ^ a) & 5) != 0) continue;
                    c = (c ^ 1010128) + b;
                    b ^= c << 1;
                    if (c > a) break;
                    if (a > a) goto L1;
                L9:
                    a = (a ^ 1010135) + b;
                    b += d[(a + 152) & 255] >> 3;
                    if ((((b & 32) != 0 && (b & 3) == 2) && ((b & 3) == 1 || d[(b + 80) & 255] < 0))) break;
                    if (((c ^ b) & 5) != 0) break;
                }
                if (((c ^ b) & 5) != 0) goto L3;
            L1:
                b = (b ^ 1010142) + a;
                a ^= b << 1;
                if (((c ^ b) & 5) != 0) goto L2;
                if (((c > a && (c & 7) < 5) || (c & 32) != 0)) goto L4;
                goto L5;
            L2:
                b = (b ^ 1010149) + c;
                c ^= b << 1;
                for (int n2 = (a & 3) + 1; n2 > 0; n2--)
                {
                    b = (b ^ 1010156) + a;
                    a ^= b << 1;
                    if ((b > c && (b > b && (a & 8) != 0))) goto L15;
                    goto L14;
                    c = (c ^ 1010163) + a;
                    a += d[(c + 42) & 255] >> 3;
                    for (int n3 = (a & 3) + 1; n3 > 0; n3--)
                    {
                        c = (c ^ 1010170) + b;
                        b += d[(c + 47) & 255] >> 3;
                        if ((b & 3) == 1) continue;
                        goto L18;
                        c = (c ^ 1010177) + b;
                        b ^= c << 1;
                        if (((a ^ a) & 5) != 0) { o[i] = a ^ 406; return; }
                    L18:
                        c = (c ^ 1010184) + a;
                        a ^= c << 1;
                        if (c > b) goto L19;
                    L19:
                        a = (a ^ 1010191) + b;
                        b = b * 3 - a;
                        if (((a ^ b) & 5) != 0) goto L5;
                    }
                    if (((a & 7) < 2 && ((c & 3) == 3 && (a & 3) == 1))) goto L15;
                    goto L15;
                L14:
                    c = (c ^ 1010198) + a;
                    a += d[(c + 159) & 255] >> 3;
                    if (((d[(c + 46) & 255] < 0 && (a & 3) == 2) && (((c ^ b) & 5) != 0 || (a & 16) != 0))) goto L3;
                L15:
                    a = (a ^ 1010205) + c;
                    c ^= a << 1;
                    for (int n4 = (c & 3) + 1; n4 > 0; n4--)
                    {
                        a = (a ^ 1010212) + c;
                        c = c * 7 - a;
                        if ((b & 7) < 4) goto L5;
                        a = (a ^ 1010219) + b;
                        b = b * 3 - a;
                        if ((a > a || (b & 16) != 0)) goto L3;
                        if (d[(c + 6) & 255] < 0) goto L5;
                    }
                    if (((a ^ c) & 5) != 0) goto L4;
                    if (c > c) goto L5;
                }
                if ((c & 7) < 6) goto L3;
            L3:
                c = (c ^ 1010226) + b;
                b = b * 7 - c;
                if (((c & 3) == 0 && (b & 7) < 3)) goto L5;
                goto L5;
            L4:
                c = (c ^ 1010233) + b;
                b = b * 3 - c;
                int n5 = (a & 3) + 1;
                while (n5 > 0)
                {
                    n5--;
                    c = (c ^ 1010240) + b;
                    b ^= c << 1;
                    int n6 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n6 < 0) break;
                        a = (a ^ 1010247) + c;
                        c += d[(a + 107) & 255] >> 3;
                        if (((c ^ a) & 5) != 0) { o[i] = a ^ 75; return; }
                        a = (a ^ 1010254) + b;
                        b = b * 5 - a;
                        if ((c & 8) != 0) goto L23;
                        c = (c ^ 1010261) + a;
                        a += d[(c + 115) & 255] >> 3;
                        if (d[(c + 47) & 255] < 0) goto L24;
                        if ((((b & 1) != 0 && (a & 7) < 3) && (d[(b + 18) & 255] < 0 || ((b ^ b) & 5) != 0))) goto L24;
                    }
                    if (((a & 4) != 0 || c > b)) break;
                L23:
                    c = (c ^ 1010268) + b;
                    b = b * 7 - c;
                    if (d[(b + 54) & 255] < 0) break;
                    if (((b & 3) == 3 || d[(a + 95) & 255] < 0)) goto L24;
                L24:
                    c = (c ^ 1010275) + a;
                    a += d[(c + 62) & 255] >> 3;
                    int n7 = (c & 3) + 1;
                    while (n7 > 0)
                    {
                        n7--;
                        a = (a ^ 1010282) + b;
                        b = b * 3 - a;
                        if ((c & 3) == 1) goto L31;
                        c = (c ^ 1010289) + a;
                        a ^= c << 1;
                        if (d[(a + 74) & 255] < 0) goto L30;
                        if (a > b) continue;
                    L30:
                        c = (c ^ 1010296) + a;
                        a += d[(c + 63) & 255] >> 3;
                        if ((b & 4) != 0) break;
                    L31:
                        c = (c ^ 1010303) + a;
                        a += d[(c + 179) & 255] >> 3;
                        if ((c & 7) < 5) goto L5;
                    }
                    if (((a & 32) != 0 && (a & 8) != 0)) continue;
                }
                if (((((c ^ b) & 5) != 0 || ((c ^ c) & 5) != 0) || ((a & 7) < 2 && (b & 7) < 3))) goto L5;
                if (((((c ^ a) & 5) != 0 || ((b ^ b) & 5) != 0) && (c & 7) < 4)) goto L5;
            L5:
                c = (c ^ 1010310) + b;
                b = b * 7 - c;
                int n8 = (b & 3) + 1;
                while (true)
                {
                    if (--n8 < 0) break;
                    c = (c ^ 1010317) + b;
                    b ^= c << 1;
                    int n9 = (b & 3) + 1;
                    while (n9 > 0)
                    {
                        n9--;
                        b = (b ^ 1010324) + c;
                        c = c * 5 - b;
                        if ((a & 3) == 3) goto L37;
                        if (((((a ^ a) & 5) != 0 && (b & 3) == 1) && (b > b && (a & 2) != 0))) goto L38;
                        goto L38;
                    L37:
                        c = (c ^ 1010331) + b;
                        b += d[(c + 147) & 255] >> 3;
                        if (d[(a + 72) & 255] < 0) continue;
                    L38:
                        c = (c ^ 1010338) + a;
                        a += d[(c + 7) & 255] >> 3;
                        if ((c & 7) < 2) goto L35;
                    }
                    if ((a & 7) < 2) continue;
                    if ((((b & 2) != 0 && (c & 2) != 0) || (a > b || (b & 3) == 3))) goto L34;
                    goto L35;
                    a = (a ^ 1010345) + c;
                    c ^= a << 1;
                    if (((((a ^ a) & 5) != 0 || (b & 3) == 3) || ((a & 3) == 2 && (b & 7) < 3))) continue;
                    goto L35;
                L34:
                    a = (a ^ 1010352) + b;
                    b += d[(a + 56) & 255] >> 3;
                    if ((a & 3) == 2) continue;
                    if (((d[(b + 69) & 255] < 0 || (c & 7) < 6) || a > b)) break;
                L35:
                    c = (c ^ 1010359) + a;
                    a += d[(c + 115) & 255] >> 3;
                    if (d[(b + 98) & 255] < 0) break;
                    if (((d[(b + 76) & 255] < 0 && (c & 3) == 0) || (b & 1) != 0)) break;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel11(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 11) & 255], c = i;
                c = (c ^ 1011102) + b;
                b ^= c << 1;
                if (d[(a + 68) & 255] < 0) goto L4;
                if ((b & 3) == 1) goto L4;
                goto L3;
                a = (a ^ 1011109) + c;
                c = c * 5 - a;
                if (((d[(a + 10) & 255] < 0 || (b & 3) == 2) || ((b & 7) < 1 && (a & 3) == 3))) goto L8;
                a = (a ^ 1011116) + b;
                b = b * 3 - a;
                if (((a & 2) != 0 && ((a & 3) == 1 || (b & 3) == 0))) goto L6;
                goto L7;
            L3:
                c = (c ^ 1011123) + a;
                a += d[(c + 10) & 255] >> 3;
                if (d[(b + 74) & 255] < 0) goto L4;
                goto L7;
            L4:
                b = (b ^ 1011130) + c;
                c = c * 7 - b;
                if (d[(b + 20) & 255] < 0) { o[i] = a ^ 187; return; }
                c = (c ^ 1011137) + a;
                a = a * 5 - c;
                if ((a > c || d[(c + 71) & 255] < 0)) goto L7;
            L6:
                c = (c ^ 1011144) + a;
                a += d[(c + 71) & 255] >> 3;
                if (((b > b || c > c) || ((a ^ a) & 5) != 0)) goto L8;
                goto L8;
            L7:
                a = (a ^ 1011151) + b;
                b ^= a << 1;
                if (b > b) goto L8;
                if ((c & 16) != 0) { o[i] = a ^ 30; return; }
            L8:
                a = (a ^ 1011158) + c;
                c += d[(a + 23) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel12(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 12) & 255], c = i;
                b = (b ^ 1012111) + c;
                c += d[(b + 36) & 255] >> 3;
                if (c > a) goto L7;
                goto L4;
                a = (a ^ 1012118) + c;
                c += d[(a + 147) & 255] >> 3;
                if ((((c & 3) == 1 || d[(a + 20) & 255] < 0) && (c & 8) != 0)) goto L4;
                c = (c ^ 1012125) + b;
                b ^= c << 1;
                if (((((c ^ b) & 5) != 0 || (b & 3) == 1) && ((b & 16) != 0 && a > a))) goto L5;
                goto L4;
                c = (c ^ 1012132) + b;
                b = b * 3 - c;
                if (d[(a + 98) & 255] < 0) goto L7;
                goto L5;
            L4:
                b = (b ^ 1012139) + c;
                c += d[(b + 45) & 255] >> 3;
                if (d[(c + 35) & 255] < 0) goto L6;
                goto L8;
            L5:
                c = (c ^ 1012146) + b;
                b = b * 7 - c;
                if ((a > b && (c & 3) == 0)) goto L8;
                goto L8;
            L6:
                b = (b ^ 1012153) + a;
                a = a * 3 - b;
                if (b > a) goto L7;
            L7:
                c = (c ^ 1012160) + b;
                b ^= c << 1;
                if ((((a & 3) == 3 || a > b) && (c > c || d[(b + 11) & 255] < 0))) goto L8;
            L8:
                b = (b ^ 1012167) + c;
                c ^= b << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel13(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 13) & 255], c = i;
                b = (b ^ 1013120) + a;
                a ^= b << 1;
                for (int n0 = (c & 3) + 1; n0 > 0; n0--)
                {
                    a = (a ^ 1013127) + c;
                    c += d[(a + 18) & 255] >> 3;
                    switch (c & 3)
                    {
                        case 0: a += 5; break;
                        case 1: b += 28; break;
                        case 2: goto L4;
                    }
                    b = (b ^ 1013134) + c;
                    c ^= b << 1;
                    if ((b & 8) != 0) goto L8;
                    a = (a ^ 1013141) + b;
                    b = b * 7 - a;
                    if ((((b & 7) < 5 && d[(a + 55) & 255] < 0) || (d[(c + 63) & 255] < 0 || ((c ^ b) & 5) != 0))) goto L8;
                L8:
                    b = (b ^ 1013148) + a;
                    a = a * 7 - b;
                    if (((c & 16) != 0 || (a > a && ((b ^ b) & 5) != 0))) goto L4;
                    if ((((c & 3) == 0 && (b & 16) != 0) || ((a & 7) < 4 && (b & 7) < 3))) continue;
                }
                if ((((a & 3) == 3 && c > b) || (((c ^ b) & 5) != 0 && (a & 3) == 2))) goto L3;
                goto L2;
                b = (b ^ 1013155) + c;
                c ^= b << 1;
                switch (a & 3)
                {
                    case 0: goto L4;
                    case 1: goto L2;
                    case 2: c += 9; break;
                    case 3: goto L3;
                }
            L2:
                b = (b ^ 1013162) + c;
                c ^= b << 1;
                for (int n1 = (c & 3) + 1; n1 > 0; n1--)
                {
                    a = (a ^ 1013169) + b;
                    b ^= a << 1;
                    if ((b & 3) == 2) goto L11;
                    a = (a ^ 1013176) + c;
                    c ^= a << 1;
                    if ((((c ^ c) & 5) != 0 || ((b ^ b) & 5) != 0)) goto L3;
                L11:
                    a = (a ^ 1013183) + c;
                    c = c * 5 - a;
                    if (((b & 8) != 0 || ((b & 3) == 3 || (c & 7) < 1))) goto L4;
                }
                if (d[(a + 2) & 255] < 0) goto L4;
                goto L4;
            L3:
                c = (c ^ 1013190) + a;
                a = a * 7 - c;
                if (((a & 32) != 0 && b > a)) goto L4;
            L4:
                b = (b ^ 1013197) + a;
                a ^= b << 1;
                int n2 = (c & 3) + 1;
                while (n2 > 0)
                {
                    n2--;
                    b = (b ^ 1013204) + a;
                    a += d[(b + 32) & 255] >> 3;
                    if (a > b) continue;
                    if (((b & 3) == 2 && (b & 3) == 0)) goto L13;
                L13:
                    c = (c ^ 1013211) + b;
                    b = b * 5 - c;
                    if (((b & 3) == 1 && (a & 2) != 0)) break;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel14(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 14) & 255], c = i;
                c = (c ^ 1014129) + a;
                a = a * 7 - c;
                for (int n0 = (c & 3) + 1; n0 > 0; n0--)
                {
                    b = (b ^ 1014136) + c;
                    c = c * 5 - b;
                    if (((d[(c + 85) & 255] < 0 || (a & 3) == 0) && (d[(b + 82) & 255] < 0 && c > c))) { o[i] = a ^ 323; return; }
                    a = (a ^ 1014143) + b;
                    b += d[(a + 115) & 255] >> 3;
                    if (d[(a + 20) & 255] < 0) continue;
                    b = (b ^ 1014150) + a;
                    a ^= b << 1;
                    int n1 = (c & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        c = (c ^ 1014157) + b;
                        b = b * 5 - c;
                        if (((b > c || (c & 3) == 0) || (b & 7) < 3)) goto L8;
                    L8:
                        a = (a ^ 1014164) + b;
                        b = b * 3 - a;
                        if ((c & 3) == 2) break;
                    }
                    if ((((b ^ a) & 5) != 0 || ((b ^ a) & 5) != 0)) goto L1;
                }
                if (b > b) { o[i] = a ^ 559; return; }
            L1:
                a = (a ^ 1014171) + b;
                b += d[(a + 26) & 255] >> 3;
                for (int n2 = (a & 3) + 1; n2 > 0; n2--)
                {
                    b = (b ^ 1014178) + c;
                    c = c * 7 - b;
                    for (int n3 = (b & 3) + 1; n3 > 0; n3--)
                    {
                        b = (b ^ 1014185) + c;
                        c = c * 3 - b;
                        if ((d[(a + 71) & 255] < 0 && (b & 3) == 3)) goto L15;
                        c = (c ^ 1014192) + a;
                        a += d[(c + 17) & 255] >> 3;
                        if ((a > a || (b & 7) < 3)) goto L15;
                        if ((c & 3) == 1) break;
                        b = (b ^ 1014199) + c;
                        c = c * 5 - b;
                        if (((c & 3) == 1 && d[(b + 32) & 255] < 0)) continue;
                    L15:
                        b = (b ^ 1014206) + a;
                        a ^= b << 1;
                        if (a > a) goto L10;
                    }
                    if ((d[(c + 28) & 255] < 0 && d[(c + 58) & 255] < 0)) continue;
                    if (((((a ^ c) & 5) != 0 && ((a ^ c) & 5) != 0) && (((c ^ a) & 5) != 0 || (c & 1) != 0))) break;
                L10:
                    a = (a ^ 1014213) + c;
                    c ^= a << 1;
                    if (((c & 3) == 2 && ((b & 2) != 0 && b > b))) continue;
                    c = (c ^ 1014220) + a;
                    a += d[(c + 180) & 255] >> 3;
                    int n4 = (a & 3) + 1;
                    while (true)
                    {
                        if (--n4 < 0) break;
                        c = (c ^ 1014227) + b;
                        b += d[(c + 49) & 255] >> 3;
                        if ((a > c || (((c ^ a) & 5) != 0 && (b & 4) != 0))) goto L18;
                        if (((c ^ b) & 5) != 0) goto L17;
                    L17:
                        a = (a ^ 1014234) + b;
                        b += d[(a + 109) & 255] >> 3;
                        if (d[(a + 69) & 255] < 0) goto L19;
                    L18:
                        c = (c ^ 1014241) + a;
                        a += d[(c + 75) & 255] >> 3;
                        if (((a & 7) < 4 && ((c & 7) < 1 && (b & 3) == 1))) continue;
                        if (b > b) goto L2;
                    L19:
                        a = (a ^ 1014248) + b;
                        b ^= a << 1;
                        if (((b ^ c) & 5) != 0) goto L3;
                    }
                    if (((c & 7) < 1 || ((b & 1) != 0 && (c & 16) != 0))) break;
                }
                if ((b & 4) != 0) goto L3;
                if (((a > a || (c & 7) < 4) || (a & 3) == 1)) goto L3;
                goto L3;
            L2:
                a = (a ^ 1014255) + b;
                b ^= a << 1;
                if (((a ^ a) & 5) != 0) goto L3;
            L3:
                c = (c ^ 1014262) + b;
                b ^= c << 1;
                int n5 = (b & 3) + 1;
                while (true)
                {
                    if (--n5 < 0) break;
                    a = (a ^ 1014269) + c;
                    c = c * 7 - a;
                    int n6 = (a & 3) + 1;
                    while (true)
                    {
                        if (--n6 < 0) break;
                        a = (a ^ 1014276) + c;
                        c += d[(a + 77) & 255] >> 3;
                        switch (b & 7)
                        {
                            case 0: b += 30; break;
                            case 1: goto L23;
                            case 2: goto L24;
                        }
                    L23:
                        a = (a ^ 1014283) + b;
                        b += d[(a + 122) & 255] >> 3;
                        if (((c & 4) != 0 || ((b & 3) == 1 || a > c))) break;
                    L24:
                        c = (c ^ 1014290) + a;
                        a += d[(c + 84) & 255] >> 3;
                        if (((b ^ a) & 5) != 0) goto L21;
                        if ((c & 1) != 0) goto L25;
                    L25:
                        c = (c ^ 1014297) + b;
                        b += d[(c + 28) & 255] >> 3;
                        if (((c > a || (a & 7) < 5) || (c & 3) == 2)) continue;
                    }
                    if ((b & 7) < 6) continue;
                L21:
                    a = (a ^ 1014304) + b;
                    b ^= a << 1;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel15(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 15) & 255], c = i;
                a = (a ^ 1015138) + c;
                c += d[(a + 40) & 255] >> 3;
                switch (c & 7)
                {
                    case 0: goto L6;
                    case 1: goto L2;
                    case 2: a += 22; break;
                }
                b = (b ^ 1015145) + a;
                a ^= b << 1;
                if (d[(b + 40) & 255] < 0) goto L3;
                if ((a & 7) < 2) goto L3;
            L2:
                c = (c ^ 1015152) + a;
                a = a * 7 - c;
                if (((c & 2) != 0 || (b > b || d[(b + 14) & 255] < 0))) { o[i] = a ^ 404; return; }
            L3:
                b = (b ^ 1015159) + a;
                a += d[(b + 66) & 255] >> 3;
                if ((a & 3) == 3) goto L4;
            L4:
                a = (a ^ 1015166) + b;
                b = b * 7 - a;
                if (((d[(c + 79) & 255] < 0 || c > b) && ((b ^ c) & 5) != 0)) goto L5;
                goto L6;
            L5:
                b = (b ^ 1015173) + a;
                a = a * 7 - b;
                if ((((a ^ c) & 5) != 0 && ((b & 16) != 0 || (c & 7) < 5))) goto L6;
            L6:
                c = (c ^ 1015180) + b;
                b += d[(c + 40) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel16(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 16) & 255], c = i;
                b = (b ^ 1016147) + c;
                c += d[(b + 72) & 255] >> 3;
                if ((((b & 2) != 0 || d[(a + 77) & 255] < 0) && ((c ^ c) & 5) != 0)) goto L2;
                a = (a ^ 1016154) + b;
                b ^= a << 1;
                if (((((a ^ c) & 5) != 0 || b > b) && ((b & 1) != 0 && b > c))) goto L3;
                if ((c & 4) != 0) goto L3;
            L2:
                c = (c ^ 1016161) + a;
                a += d[(c + 58) & 255] >> 3;
                if (((d[(a + 81) & 255] < 0 || (a & 3) == 0) && d[(b + 59) & 255] < 0)) goto L3;
                if ((((a & 7) < 5 && b > c) && (a & 7) < 4)) goto L7;
                goto L6;
            L3:
                c = (c ^ 1016168) + b;
                b += d[(c + 44) & 255] >> 3;
                if (((a > b && d[(c + 10) & 255] < 0) && (b & 3) == 3)) goto L5;
                c = (c ^ 1016175) + a;
                a = a * 7 - c;
                if ((c & 4) != 0) goto L5;
            L5:
                a = (a ^ 1016182) + b;
                b = b * 3 - a;
                if ((a & 1) != 0) goto L6;
            L6:
                c = (c ^ 1016189) + a;
                a = a * 7 - c;
                if (((a ^ a) & 5) != 0) goto L7;
                if (d[(a + 97) & 255] < 0) goto L7;
            L7:
                a = (a ^ 1016196) + c;
                c ^= a << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel17(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 17) & 255], c = i;
                b = (b ^ 1017156) + c;
                c += d[(b + 93) & 255] >> 3;
                if (((d[(c + 81) & 255] < 0 || d[(a + 19) & 255] < 0) && ((a & 8) != 0 || ((c ^ c) & 5) != 0))) goto L5;
                if ((c & 3) == 0) goto L1;
            L1:
                a = (a ^ 1017163) + c;
                c += d[(a + 142) & 255] >> 3;
                if ((((c ^ c) & 5) != 0 || (((a ^ c) & 5) != 0 && d[(b + 6) & 255] < 0))) goto L2;
                goto L4;
            L2:
                a = (a ^ 1017170) + b;
                b ^= a << 1;
                if ((((a ^ c) & 5) != 0 || ((a ^ a) & 5) != 0)) goto L3;
            L3:
                c = (c ^ 1017177) + b;
                b ^= c << 1;
                int n0 = (a & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    c = (c ^ 1017184) + b;
                    b = b * 3 - c;
                    int n1 = (c & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        b = (b ^ 1017191) + a;
                        a ^= b << 1;
                        if ((((a & 16) != 0 || ((a ^ b) & 5) != 0) || ((a & 3) == 3 && (c & 7) < 5))) goto L10;
                        b = (b ^ 1017198) + a;
                        a = a * 7 - b;
                        if ((b & 3) == 2) break;
                    L10:
                        c = (c ^ 1017205) + a;
                        a = a * 3 - c;
                        if ((a & 3) == 1) goto L7;
                    }
                    if ((b > b && ((b ^ a) & 5) != 0)) goto L7;
                L7:
                    b = (b ^ 1017212) + a;
                    a ^= b << 1;
                    if (((b & 7) < 4 && (a & 8) != 0)) goto L5;
                }
                if (((b & 7) < 4 && a > a)) goto L5;
            L4:
                a = (a ^ 1017219) + b;
                b = b * 5 - a;
                if ((((c & 3) == 1 || ((b ^ b) & 5) != 0) || (d[(b + 96) & 255] < 0 || a > a))) goto L5;
                if (((c & 1) != 0 && (d[(c + 33) & 255] < 0 || ((b ^ a) & 5) != 0))) goto L5;
            L5:
                c = (c ^ 1017226) + a;
                a = a * 7 - c;
                int n2 = (a & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                    c = (c ^ 1017233) + a;
                    a ^= c << 1;
                    if ((((c & 7) < 4 || (b & 3) == 1) || ((c ^ b) & 5) != 0)) break;
                    a = (a ^ 1017240) + c;
                    c += d[(a + 65) & 255] >> 3;
                    if ((((b ^ c) & 5) != 0 && d[(a + 9) & 255] < 0)) continue;
                    a = (a ^ 1017247) + b;
                    b = b * 7 - a;
                    if (((b & 3) == 2 || (a & 3) == 0)) continue;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel18(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 18) & 255], c = i;
                a = (a ^ 1018165) + b;
                b += d[(a + 85) & 255] >> 3;
                if ((a & 7) < 3) goto L2;
                a = (a ^ 1018172) + c;
                c ^= a << 1;
                int n0 = (a & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    b = (b ^ 1018179) + a;
                    a = a * 5 - b;
                    int n1 = (a & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        b = (b ^ 1018186) + c;
                        c ^= b << 1;
                        if ((b & 7) < 4) goto L10;
                        goto L11;
                        a = (a ^ 1018193) + b;
                        b ^= a << 1;
                        if ((c > c && d[(a + 26) & 255] < 0)) break;
                        if (c > c) goto L2;
                    L10:
                        b = (b ^ 1018200) + a;
                        a += d[(b + 98) & 255] >> 3;
                        if ((((c & 3) == 1 || (a & 16) != 0) || a > c)) goto L7;
                    L11:
                        c = (c ^ 1018207) + b;
                        b += d[(c + 106) & 255] >> 3;
                        if ((b & 7) < 3) { o[i] = a ^ 747; return; }
                    }
                    if (((a & 4) != 0 || (b > a || (c & 3) == 0))) continue;
                    if (((a > b && (a & 8) != 0) && ((a & 7) < 2 || c > c))) goto L5;
                L5:
                    b = (b ^ 1018214) + a;
                    a += d[(b + 130) & 255] >> 3;
                    if ((c & 7) < 2) goto L7;
                    b = (b ^ 1018221) + a;
                    a ^= b << 1;
                    if ((((b & 3) == 1 || d[(c + 36) & 255] < 0) && ((c & 7) < 1 && d[(b + 69) & 255] < 0))) goto L3;
                    if ((d[(b + 41) & 255] < 0 || (d[(a + 94) & 255] < 0 || (b & 3) == 0))) break;
                L7:
                    c = (c ^ 1018228) + a;
                    a += d[(c + 100) & 255] >> 3;
                    if (((((b ^ a) & 5) != 0 && (a & 7) < 2) || (a & 7) < 2)) { o[i] = a ^ 488; return; }
                }
                if ((((b ^ c) & 5) != 0 || (a & 8) != 0)) goto L3;
                if (((c ^ a) & 5) != 0) goto L2;
            L2:
                b = (b ^ 1018235) + a;
                a = a * 5 - b;
                if (((d[(a + 96) & 255] < 0 || a > c) || (a & 7) < 4)) goto L3;
            L3:
                c = (c ^ 1018242) + b;
                b = b * 7 - c;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel19(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 19) & 255], c = i;
                c = (c ^ 1019174) + a;
                a = a * 3 - c;
                if (((a ^ b) & 5) != 0) goto L3;
                if (a > a) { o[i] = a ^ 23; return; }
                a = (a ^ 1019181) + c;
                c += d[(a + 106) & 255] >> 3;
                if (((c & 8) != 0 && (b & 3) == 1)) goto L4;
                b = (b ^ 1019188) + a;
                a ^= b << 1;
                switch (c & 7)
                {
                    case 0: { o[i] = a ^ 886; return; }
                    case 1: goto L4;
                    case 2: goto L4;
                    case 3: goto L5;
                }
            L3:
                b = (b ^ 1019195) + c;
                c = c * 5 - b;
                if (a > a) goto L4;
                goto L5;
            L4:
                b = (b ^ 1019202) + c;
                c += d[(b + 168) & 255] >> 3;
                if ((((b & 3) == 1 || d[(c + 79) & 255] < 0) || (a & 2) != 0)) goto L5;
            L5:
                b = (b ^ 1019209) + a;
                a ^= b << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel20(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 20) & 255], c = i;
                b = (b ^ 1020183) + a;
                a += d[(b + 83) & 255] >> 3;
                switch (a & 3)
                {
                    case 0: goto L3;
                    case 1: goto L5;
                    case 2: goto L5;
                    case 3: b += 25; break;
                }
                a = (a ^ 1020190) + c;
                c += d[(a + 146) & 255] >> 3;
                if ((b & 3) == 2) goto L3;
                goto L4;
                a = (a ^ 1020197) + c;
                c ^= a << 1;
                if (((a & 7) < 5 || (a & 7) < 5)) goto L5;
                goto L6;
            L3:
                a = (a ^ 1020204) + c;
                c += d[(a + 111) & 255] >> 3;
                if ((d[(b + 96) & 255] < 0 && (a & 3) == 3)) goto L5;
            L4:
                a = (a ^ 1020211) + c;
                c ^= a << 1;
                if (((d[(a + 85) & 255] < 0 && (b & 3) == 3) && ((a & 7) < 2 && ((b ^ b) & 5) != 0))) goto L6;
                if (d[(b + 18) & 255] < 0) goto L5;
            L5:
                a = (a ^ 1020218) + b;
                b = b * 5 - a;
                if (d[(a + 89) & 255] < 0) goto L6;
            L6:
                c = (c ^ 1020225) + a;
                a ^= c << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel21(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 21) & 255], c = i;
                b = (b ^ 1021192) + c;
                c = c * 5 - b;
                if (((a & 7) < 5 && c > a)) goto L3;
                goto L3;
                c = (c ^ 1021199) + b;
                b ^= c << 1;
                if (((b & 7) < 4 && (a & 32) != 0)) goto L2;
            L2:
                a = (a ^ 1021206) + c;
                c ^= a << 1;
                if (((c & 3) == 2 && ((c & 1) != 0 && (c & 7) < 5))) goto L3;
            L3:
                c = (c ^ 1021213) + a;
                a = a * 5 - c;
                int n0 = (b & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    a = (a ^ 1021220) + c;
                    c = c * 3 - a;
                    if (b > a) goto L5;
                    if (((((b ^ c) & 5) != 0 || ((a ^ b) & 5) != 0) && d[(c + 17) & 255] < 0)) goto L5;
                L5:
                    c = (c ^ 1021227) + b;
                    b = b * 3 - c;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel22(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 22) & 255], c = i;
                a = (a ^ 1022201) + c;
                c += d[(a + 156) & 255] >> 3;
                if ((b > c && (a & 7) < 3)) goto L2;
                c = (c ^ 1022208) + a;
                a ^= c << 1;
                for (int n0 = (b & 3) + 1; n0 > 0; n0--)
                {
                    c = (c ^ 1022215) + a;
                    a ^= c << 1;
                    if (((((b ^ c) & 5) != 0 || (b & 16) != 0) || (c & 3) == 0)) goto L5;
                L5:
                    b = (b ^ 1022222) + a;
                    a += d[(b + 50) & 255] >> 3;
                    if (b > a) continue;
                    a = (a ^ 1022229) + c;
                    c ^= a << 1;
                    if (((c & 8) != 0 && d[(c + 8) & 255] < 0)) continue;
                }
                if ((((a & 3) == 2 && (c & 3) == 3) && b > c)) goto L2;
            L2:
                a = (a ^ 1022236) + c;
                c ^= a << 1;
                if ((a & 7) < 5) goto L3;
            L3:
                b = (b ^ 1022243) + c;
                c ^= b << 1;
                int n1 = (a & 3) + 1;
                while (n1 > 0)
                {
                    n1--;
                    a = (a ^ 1022250) + b;
                    b ^= a << 1;
                    int n2 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n2 < 0) break;
                        a = (a ^ 1022257) + b;
                        b = b * 7 - a;
                        if ((a & 2) != 0) goto L10;
                    L10:
                        b = (b ^ 1022264) + a;
                        a = a * 5 - b;
                        if (((a & 7) < 3 || ((a & 8) != 0 && d[(b + 85) & 255] < 0))) continue;
                        if (((b & 7) < 5 || d[(c + 64) & 255] < 0)) goto L8;
                    }
                    if ((a & 8) != 0) goto L8;
                    if ((d[(c + 41) & 255] < 0 || (((a ^ a) & 5) != 0 && ((a ^ b) & 5) != 0))) goto L8;
                L8:
                    b = (b ^ 1022271) + c;
                    c = c * 3 - b;
                    if (((b ^ b) & 5) != 0) { o[i] = a ^ 383; return; }
                }
                if (((b & 7) < 1 || ((c & 3) == 3 || d[(c + 36) & 255] < 0))) { o[i] = a ^ 839; return; }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel23(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 23) & 255], c = i;
                a = (a ^ 1023210) + c;
                c = c * 5 - a;
                if (((c > b || (a & 3) == 3) || ((c ^ a) & 5) != 0)) goto L7;
                b = (b ^ 1023217) + a;
                a ^= b << 1;
                if ((((b & 3) == 1 || ((a ^ c) & 5) != 0) && (((b ^ c) & 5) != 0 && ((a ^ c) & 5) != 0))) goto L7;
                c = (c ^ 1023224) + a;
                a = a * 3 - c;
                if ((c > a && (b > b && (b & 1) != 0))) goto L4;
                c = (c ^ 1023231) + a;
                a = a * 3 - c;
                if (d[(b + 81) & 255] < 0) goto L5;
                goto L6;
            L4:
                b = (b ^ 1023238) + c;
                c ^= b << 1;
                if (((b & 1) != 0 && (((c ^ b) & 5) != 0 || (a & 7) < 2))) goto L7;
            L5:
                c = (c ^ 1023245) + b;
                b ^= c << 1;
                if ((a & 3) == 2) goto L6;
                if (((b > c || b > b) || (b & 7) < 6)) { o[i] = a ^ 509; return; }
            L6:
                a = (a ^ 1023252) + b;
                b = b * 7 - a;
                if (((((a ^ a) & 5) != 0 && d[(b + 23) & 255] < 0) || (b & 32) != 0)) goto L7;
            L7:
                a = (a ^ 1023259) + c;
                c += d[(a + 30) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel24(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 24) & 255], c = i;
                c = (c ^ 1024219) + a;
                a += d[(c + 55) & 255] >> 3;
                if (d[(b + 92) & 255] < 0) goto L5;
                if ((((b ^ c) & 5) != 0 && ((b ^ a) & 5) != 0)) goto L1;
                goto L7;
            L1:
                a = (a ^ 1024226) + b;
                b ^= a << 1;
                if (b > c) goto L3;
                c = (c ^ 1024233) + a;
                a += d[(c + 83) & 255] >> 3;
                if (((a ^ c) & 5) != 0) goto L5;
                goto L8;
            L3:
                c = (c ^ 1024240) + a;
                a = a * 3 - c;
                if ((((c & 3) == 2 || (c & 3) == 3) || b > c)) goto L4;
            L4:
                b = (b ^ 1024247) + c;
                c += d[(b + 95) & 255] >> 3;
                if (b > c) goto L7;
            L5:
                b = (b ^ 1024254) + c;
                c ^= b << 1;
                if (((d[(b + 67) & 255] < 0 && (b & 3) == 1) && ((c ^ c) & 5) != 0)) goto L6;
                goto L7;
            L6:
                a = (a ^ 1024261) + c;
                c += d[(a + 199) & 255] >> 3;
                if (((b & 7) < 4 || (((c ^ a) & 5) != 0 && d[(c + 39) & 255] < 0))) goto L8;
                if (a > b) goto L7;
            L7:
                c = (c ^ 1024268) + b;
                b = b * 5 - c;
                if (((d[(a + 60) & 255] < 0 && ((b ^ b) & 5) != 0) && ((c & 4) != 0 || ((b ^ a) & 5) != 0))) goto L8;
            L8:
                b = (b ^ 1024275) + c;
                c += d[(b + 144) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel25(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 25) & 255], c = i;
                a = (a ^ 1025228) + c;
                c = c * 7 - a;
                int n0 = (a & 3) + 1;
                while (n0 > 0)
                {
                    n0--;
                    c = (c ^ 1025235) + b;
                    b += d[(c + 24) & 255] >> 3;
                    if ((d[(c + 81) & 255] < 0 && (b & 32) != 0)) goto L4;
                    a = (a ^ 1025242) + b;
                    b ^= a << 1;
                    if ((a & 8) != 0) goto L7;
                L7:
                    c = (c ^ 1025249) + b;
                    b = b * 3 - c;
                    if ((b & 8) != 0) goto L4;
                }
                if (((c & 7) < 2 || (b > b || (b & 3) == 0))) goto L2;
                c = (c ^ 1025256) + a;
                a += d[(c + 146) & 255] >> 3;
                if ((a & 7) < 6) goto L3;
            L2:
                a = (a ^ 1025263) + c;
                c ^= a << 1;
                if ((a & 7) < 5) goto L3;
                goto L4;
            L3:
                b = (b ^ 1025270) + a;
                a = a * 3 - b;
                for (int n1 = (c & 3) + 1; n1 > 0; n1--)
                {
                    b = (b ^ 1025277) + a;
                    a = a * 7 - b;
                    if (((b ^ b) & 5) != 0) break;
                    a = (a ^ 1025284) + c;
                    c += d[(a + 87) & 255] >> 3;
                    int n2 = (b & 3) + 1;
                    while (n2 > 0)
                    {
                        n2--;
                        a = (a ^ 1025291) + b;
                        b = b * 5 - a;
                        if (((a & 7) < 5 && ((c ^ b) & 5) != 0)) goto L12;
                        a = (a ^ 1025298) + c;
                        c += d[(a + 143) & 255] >> 3;
                        if (a > a) goto L13;
                        if ((c & 32) != 0) goto L12;
                        goto L13;
                    L12:
                        b = (b ^ 1025305) + a;
                        a ^= b << 1;
                        if ((d[(a + 54) & 255] < 0 && ((b & 7) < 3 && d[(b + 29) & 255] < 0))) goto L13;
                        if ((b > b && (c & 8) != 0)) break;
                    L13:
                        a = (a ^ 1025312) + c;
                        c = c * 5 - a;
                        if (b > b) goto L4;
                    }
                    if ((((a & 3) == 0 && c > c) || ((c ^ c) & 5) != 0)) continue;
                }
                if (((a & 3) == 3 || (c & 8) != 0)) goto L4;
            L4:
                a = (a ^ 1025319) + c;
                c += d[(a + 147) & 255] >> 3;
                int n3 = (c & 3) + 1;
                while (true)
                {
                    if (--n3 < 0) break;
                    c = (c ^ 1025326) + a;
                    a += d[(c + 33) & 255] >> 3;
                    if (((c & 7) < 3 || a > a)) break;
                    c = (c ^ 1025333) + b;
                    b += d[(c + 5) & 255] >> 3;
                    if (((b & 2) != 0 && ((a ^ c) & 5) != 0)) goto L16;
                    if ((((c & 3) == 3 || ((b ^ b) & 5) != 0) || ((c & 4) != 0 || (a & 3) == 0))) continue;
                L16:
                    a = (a ^ 1025340) + b;
                    b += d[(a + 170) & 255] >> 3;
                    if ((c & 7) < 3) break;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel26(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 26) & 255], c = i;
                a = (a ^ 1026237) + c;
                c ^= a << 1;
                int n0 = (a & 3) + 1;
                while (n0 > 0)
                {
                    n0--;
                    c = (c ^ 1026244) + a;
                    a += d[(c + 162) & 255] >> 3;
                    if ((a > a || ((c & 4) != 0 && (c & 16) != 0))) goto L5;
                    goto L9;
                    c = (c ^ 1026251) + b;
                    b += d[(c + 110) & 255] >> 3;
                    int n1 = (a & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        b = (b ^ 1026258) + c;
                        c += d[(b + 155) & 255] >> 3;
                        switch (a & 3)
                        {
                            case 0: c += 49; break;
                            case 1: a += 34; break;
                            case 2: goto L12;
                        }
                        b = (b ^ 1026265) + c;
                        c += d[(b + 148) & 255] >> 3;
                        if ((((b & 16) != 0 || (c & 16) != 0) && (c & 16) != 0)) break;
                        if ((((b & 3) == 1 && (c & 3) == 0) || (b & 7) < 1)) continue;
                    L12:
                        b = (b ^ 1026272) + a;
                        a ^= b << 1;
                        if ((c & 3) == 0) goto L1;
                        a = (a ^ 1026279) + c;
                        c = c * 3 - a;
                        if ((c & 3) == 1) break;
                    }
                    if (((a & 3) == 1 || (a & 3) == 1)) break;
                    b = (b ^ 1026286) + c;
                    c ^= b << 1;
                    if (((b ^ c) & 5) != 0) goto L2;
                    if ((c & 7) < 5) goto L9;
                L9:
                    c = (c ^ 1026293) + b;
                    b = b * 7 - c;
                    if (((d[(a + 95) & 255] < 0 && (a & 3) == 0) || ((c & 3) == 3 || (c & 7) < 4))) break;
                    if ((a & 8) != 0) goto L3;
                }
                if (((b & 3) == 3 || (d[(a + 34) & 255] < 0 && c > b))) goto L3;
            L1:
                b = (b ^ 1026300) + a;
                a ^= b << 1;
                int n2 = (c & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                    c = (c ^ 1026307) + b;
                    b ^= c << 1;
                    if (((a ^ c) & 5) != 0) goto L15;
                    if (c > c) goto L5;
                L15:
                    c = (c ^ 1026314) + a;
                    a = a * 3 - c;
                    int n3 = (b & 3) + 1;
                    while (n3 > 0)
                    {
                        n3--;
                        c = (c ^ 1026321) + a;
                        a ^= c << 1;
                        if (c > a) goto L17;
                    L17:
                        b = (b ^ 1026328) + a;
                        a ^= b << 1;
                        if ((b & 16) != 0) goto L2;
                    }
                    if (((a ^ a) & 5) != 0) break;
                }
                if ((b > c || (((b ^ b) & 5) != 0 || d[(b + 36) & 255] < 0))) goto L3;
                if ((b & 7) < 6) { o[i] = a ^ 61; return; }
            L2:
                b = (b ^ 1026335) + a;
                a ^= b << 1;
                for (int n4 = (a & 3) + 1; n4 > 0; n4--)
                {
                    b = (b ^ 1026342) + a;
                    a = a * 7 - b;
                    if ((c & 2) != 0) break;
                    if (((b ^ a) & 5) != 0) continue;
                    goto L20;
                    a = (a ^ 1026349) + b;
                    b += d[(a + 90) & 255] >> 3;
                    if ((((b ^ b) & 5) != 0 || ((a & 16) != 0 || (a & 3) == 2))) goto L20;
                L20:
                    c = (c ^ 1026356) + b;
                    b ^= c << 1;
                    int n5 = (a & 3) + 1;
                    while (n5 > 0)
                    {
                        n5--;
                        a = (a ^ 1026363) + c;
                        c = c * 5 - a;
                        if (((d[(c + 74) & 255] < 0 && (c & 1) != 0) && (c & 2) != 0)) { o[i] = a ^ 861; return; }
                        goto L23;
                        a = (a ^ 1026370) + c;
                        c += d[(a + 171) & 255] >> 3;
                        if (((c ^ b) & 5) != 0) goto L23;
                    L23:
                        a = (a ^ 1026377) + b;
                        b += d[(a + 149) & 255] >> 3;
                        if ((((b & 3) == 2 || (b & 7) < 2) && ((c & 16) != 0 && d[(a + 34) & 255] < 0))) goto L3;
                    }
                    if (((c & 7) < 2 || ((b ^ b) & 5) != 0)) goto L5;
                    if ((((c & 16) != 0 || (a & 3) == 2) && (b > b || (c & 4) != 0))) goto L3;
                }
                if ((a & 7) < 6) goto L3;
            L3:
                c = (c ^ 1026384) + b;
                b ^= c << 1;
                if (((a ^ a) & 5) != 0) goto L5;
                b = (b ^ 1026391) + a;
                a ^= b << 1;
                if (((d[(a + 82) & 255] < 0 && (b & 3) == 0) && (b & 7) < 3)) goto L5;
            L5:
                c = (c ^ 1026398) + a;
                a += d[(c + 94) & 255] >> 3;
                int n6 = (a & 3) + 1;
                while (n6 > 0)
                {
                    n6--;
                    c = (c ^ 1026405) + b;
                    b = b * 5 - c;
                    if (b > c) goto L27;
                    c = (c ^ 1026412) + b;
                    b = b * 3 - c;
                    int n7 = (a & 3) + 1;
                    while (n7 > 0)
                    {
                        n7--;
                        c = (c ^ 1026419) + b;
                        b += d[(c + 35) & 255] >> 3;
                        if ((b & 16) != 0) goto L26;
                        if (((b ^ c) & 5) != 0) continue;
                        b = (b ^ 1026426) + a;
                        a = a * 3 - b;
                        if ((((b & 16) != 0 || (a & 8) != 0) || ((c & 4) != 0 && b > c))) goto L27;
                    }
                    if ((b & 8) != 0) goto L26;
                L26:
                    a = (a ^ 1026433) + c;
                    c ^= a << 1;
                    if ((c & 8) != 0) goto L27;
                L27:
                    a = (a ^ 1026440) + b;
                    b += d[(a + 68) & 255] >> 3;
                    if ((b & 8) != 0) continue;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel27(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 27) & 255], c = i;
                c = (c ^ 1027246) + b;
                b += d[(c + 73) & 255] >> 3;
                switch (b & 7)
                {
                    case 0: b += 11; break;
                    case 1: goto L3;
                    case 2: goto L5;
                    case 3: goto L6;
                }
                c = (c ^ 1027253) + a;
                a = a * 5 - c;
                switch (b & 3)
                {
                    case 0: goto L8;
                    case 1: goto L6;
                    case 2: goto L4;
                    case 3: a += 49; break;
                }
                c = (c ^ 1027260) + a;
                a ^= c << 1;
                if ((c & 4) != 0) { o[i] = a ^ 177; return; }
                if ((b & 7) < 3) goto L6;
            L3:
                c = (c ^ 1027267) + a;
                a += d[(c + 132) & 255] >> 3;
                if ((d[(b + 71) & 255] < 0 && ((b & 7) < 5 || ((c ^ c) & 5) != 0))) goto L5;
                if (d[(a + 58) & 255] < 0) goto L8;
                goto L7;
            L4:
                c = (c ^ 1027274) + a;
                a += d[(c + 158) & 255] >> 3;
                if (((a ^ b) & 5) != 0) goto L7;
                if ((b & 3) == 1) goto L8;
            L5:
                a = (a ^ 1027281) + b;
                b += d[(a + 136) & 255] >> 3;
                if ((a & 7) < 5) goto L6;
                goto L7;
            L6:
                a = (a ^ 1027288) + b;
                b += d[(a + 81) & 255] >> 3;
                if ((a & 8) != 0) { o[i] = a ^ 383; return; }
            L7:
                b = (b ^ 1027295) + a;
                a ^= b << 1;
                if (((a & 7) < 2 && (b & 3) == 2)) goto L8;
                if ((c & 16) != 0) goto L8;
            L8:
                a = (a ^ 1027302) + b;
                b ^= a << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel28(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 28) & 255], c = i;
                c = (c ^ 1028255) + a;
                a ^= c << 1;
                if ((((b & 3) == 1 || (a & 7) < 4) && c > c)) goto L3;
                goto L2;
                b = (b ^ 1028262) + c;
                c ^= b << 1;
                if ((((b & 7) < 4 || (b & 2) != 0) && ((c ^ b) & 5) != 0)) goto L3;
                goto L5;
            L2:
                b = (b ^ 1028269) + a;
                a ^= b << 1;
                if (a > c) goto L4;
                goto L4;
            L3:
                a = (a ^ 1028276) + b;
                b ^= a << 1;
                if ((a & 3) == 3) goto L5;
                goto L5;
            L4:
                c = (c ^ 1028283) + a;
                a += d[(c + 158) & 255] >> 3;
                if (a > a) goto L5;
            L5:
                c = (c ^ 1028290) + b;
                b ^= c << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel29(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 29) & 255], c = i;
                a = (a ^ 1029264) + b;
                b = b * 7 - a;
                int n0 = (b & 3) + 1;
                while (n0 > 0)
                {
                    n0--;
                    a = (a ^ 1029271) + c;
                    c ^= a << 1;
                    int n1 = (a & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        b = (b ^ 1029278) + c;
                        c = c * 3 - b;
                        if (((c ^ c) & 5) != 0) goto L7;
                        goto L11;
                        b = (b ^ 1029285) + c;
                        c = c * 3 - b;
                        if ((d[(a + 19) & 255] < 0 || c > b)) goto L3;
                        if ((b & 3) == 1) goto L5;
                    L11:
                        b = (b ^ 1029292) + c;
                        c = c * 3 - b;
                        if ((((c & 3) == 0 && ((c ^ a) & 5) != 0) && ((c & 7) < 4 && (c & 7) < 6))) goto L5;
                    }
                    if ((((a ^ c) & 5) != 0 && ((a ^ b) & 5) != 0)) break;
                    if ((((b & 7) < 4 || ((c ^ b) & 5) != 0) && (a & 7) < 5)) goto L8;
                L7:
                    c = (c ^ 1029299) + b;
                    b += d[(c + 42) & 255] >> 3;
                    if ((a & 3) == 2) goto L5;
                    if (((a ^ c) & 5) != 0) break;
                L8:
                    a = (a ^ 1029306) + c;
                    c += d[(a + 94) & 255] >> 3;
                    if ((((b & 2) != 0 && (c & 7) < 1) && (d[(b + 36) & 255] < 0 && ((c ^ c) & 5) != 0))) break;
                }
                if ((c & 7) < 2) goto L5;
                if ((b > c && ((a & 16) != 0 && (b & 7) < 2))) goto L3;
                goto L3;
                b = (b ^ 1029313) + c;
                c ^= b << 1;
                int n2 = (a & 3) + 1;
                while (n2 > 0)
                {
                    n2--;
                    b = (b ^ 1029320) + c;
                    c ^= b << 1;
                    if ((b & 7) < 4) goto L13;
                    if (((a & 3) == 3 || ((a ^ c) & 5) != 0)) goto L13;
                L13:
                    c = (c ^ 1029327) + b;
                    b ^= c << 1;
                    if (d[(a + 69) & 255] < 0) continue;
                }
                if (((b ^ c) & 5) != 0) goto L5;
                a = (a ^ 1029334) + c;
                c = c * 3 - a;
                for (int n3 = (b & 3) + 1; n3 > 0; n3--)
                {
                    c = (c ^ 1029341) + a;
                    a = a * 5 - c;
                    if (((a ^ a) & 5) != 0) goto L17;
                    goto L17;
                    c = (c ^ 1029348) + a;
                    a += d[(c + 183) & 255] >> 3;
                    int n4 = (a & 3) + 1;
                    while (n4 > 0)
                    {
                        n4--;
                        a = (a ^ 1029355) + b;
                        b ^= a << 1;
                        if (d[(b + 97) & 255] < 0) goto L16;
                        c = (c ^ 1029362) + a;
                        a += d[(c + 66) & 255] >> 3;
                        if ((b & 7) < 2) goto L3;
                    }
                    if (((((b ^ b) & 5) != 0 || (c & 4) != 0) && (d[(c + 62) & 255] < 0 && a > c))) continue;
                L16:
                    a = (a ^ 1029369) + c;
                    c ^= a << 1;
                    for (int n5 = (a & 3) + 1; n5 > 0; n5--)
                    {
                        b = (b ^ 1029376) + c;
                        c += d[(b + 77) & 255] >> 3;
                        if ((((b & 32) != 0 && (b & 32) != 0) || (d[(a + 31) & 255] < 0 && ((b ^ b) & 5) != 0))) goto L21;
                    L21:
                        c = (c ^ 1029383) + a;
                        a ^= c << 1;
                        if (((c & 7) < 2 && d[(a + 45) & 255] < 0)) continue;
                        a = (a ^ 1029390) + b;
                        b ^= a << 1;
                        if ((b & 7) < 1) continue;
                    }
                    if (c > c) goto L17;
                L17:
                    c = (c ^ 1029397) + a;
                    a = a * 7 - c;
                    if (((a ^ c) & 5) != 0) goto L5;
                    if (((c ^ a) & 5) != 0) continue;
                }
                if (((b ^ a) & 5) != 0) goto L5;
                goto L5;
            L3:
                c = (c ^ 1029404) + b;
                b ^= c << 1;
                int n6 = (c & 3) + 1;
                while (n6 > 0)
                {
                    n6--;
                    c = (c ^ 1029411) + a;
                    a = a * 3 - c;
                    if (d[(b + 95) & 255] < 0) goto L25;
                    goto L25;
                    b = (b ^ 1029418) + c;
                    c += d[(b + 15) & 255] >> 3;
                    int n7 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n7 < 0) break;
                        a = (a ^ 1029425) + b;
                        b = b * 3 - a;
                        if (((((c ^ c) & 5) != 0 && (b & 7) < 6) && d[(b + 59) & 255] < 0)) goto L25;
                        a = (a ^ 1029432) + c;
                        c += d[(a + 126) & 255] >> 3;
                        if ((c & 7) < 1) goto L25;
                    }
                    if (((d[(b + 59) & 255] < 0 && a > c) || b > a)) continue;
                    if ((((c ^ a) & 5) != 0 && b > c)) goto L25;
                L25:
                    b = (b ^ 1029439) + c;
                    c ^= b << 1;
                    int n8 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n8 < 0) break;
                        a = (a ^ 1029446) + b;
                        b += d[(a + 37) & 255] >> 3;
                        if ((b & 2) != 0) goto L29;
                        goto L30;
                    L29:
                        b = (b ^ 1029453) + a;
                        a = a * 3 - b;
                        if ((((c ^ b) & 5) != 0 && (d[(b + 94) & 255] < 0 && (b & 1) != 0))) break;
                    L30:
                        c = (c ^ 1029460) + b;
                        b = b * 3 - c;
                        if ((((c & 7) < 2 && (b & 7) < 6) || ((b & 7) < 1 || (b & 7) < 6))) goto L5;
                    }
                    if ((a & 7) < 6) goto L4;
                }
                if (d[(b + 78) & 255] < 0) goto L4;
                goto L5;
            L4:
                a = (a ^ 1029467) + c;
                c ^= a << 1;
                int n9 = (c & 3) + 1;
                while (true)
                {
                    if (--n9 < 0) break;
                    c = (c ^ 1029474) + b;
                    b = b * 3 - c;
                    if (c > b) break;
                    a = (a ^ 1029481) + b;
                    b ^= a << 1;
                    if ((((c & 32) != 0 && a > b) && b > b)) goto L33;
                    if (d[(b + 88) & 255] < 0) goto L33;
                L33:
                    c = (c ^ 1029488) + a;
                    a = a * 7 - c;
                    int n10 = (b & 3) + 1;
                    while (n10 > 0)
                    {
                        n10--;
                        b = (b ^ 1029495) + c;
                        c ^= b << 1;
                        if (d[(a + 32) & 255] < 0) goto L34;
                        a = (a ^ 1029502) + b;
                        b = b * 3 - a;
                        if (((a ^ b) & 5) != 0) goto L5;
                    }
                    if (((b & 4) != 0 || (a & 3) == 1)) goto L34;
                L34:
                    a = (a ^ 1029509) + b;
                    b += d[(a + 194) & 255] >> 3;
                    if ((a & 7) < 5) goto L5;
                }
                if (d[(a + 38) & 255] < 0) goto L5;
            L5:
                c = (c ^ 1029516) + b;
                b = b * 7 - c;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel30(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 30) & 255], c = i;
                b = (b ^ 1030273) + a;
                a += d[(b + 159) & 255] >> 3;
                switch (c & 3)
                {
                    case 0: b += 0; break;
                    case 1: a += 1; break;
                    case 2: goto L4;
                    case 3: c += 25; break;
                }
                c = (c ^ 1030280) + b;
                b = b * 3 - c;
                int n0 = (c & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    b = (b ^ 1030287) + a;
                    a ^= b << 1;
                    if (((((b ^ b) & 5) != 0 && (a & 7) < 2) || (c & 3) == 2)) goto L7;
                    if ((d[(b + 88) & 255] < 0 && (a & 7) < 4)) { o[i] = a ^ 967; return; }
                L7:
                    b = (b ^ 1030294) + c;
                    c ^= b << 1;
                    if ((d[(c + 2) & 255] < 0 && (b > c && (c & 16) != 0))) goto L2;
                    if (((a & 7) < 6 || (b & 7) < 4)) goto L8;
                L8:
                    b = (b ^ 1030301) + c;
                    c += d[(b + 196) & 255] >> 3;
                    if ((b > c || ((a & 7) < 1 && (c & 32) != 0))) goto L2;
                }
                if (((a & 32) != 0 && ((a & 7) < 3 && d[(a + 3) & 255] < 0))) goto L2;
                if ((b > c || b > a)) goto L5;
            L2:
                a = (a ^ 1030308) + c;
                c = c * 3 - a;
                if (((d[(c + 24) & 255] < 0 && d[(a + 40) & 255] < 0) && ((c & 7) < 6 && (c & 32) != 0))) goto L5;
                if (((a > b && (c & 3) == 2) && b > a)) goto L4;
                c = (c ^ 1030315) + a;
                a ^= c << 1;
                int n1 = (a & 3) + 1;
                while (n1 > 0)
                {
                    n1--;
                    c = (c ^ 1030322) + a;
                    a ^= c << 1;
                    if (((((a ^ a) & 5) != 0 && (a & 3) == 0) && (a & 7) < 3)) goto L5;
                    b = (b ^ 1030329) + c;
                    c += d[(b + 180) & 255] >> 3;
                    int n2 = (c & 3) + 1;
                    while (true)
                    {
                        if (--n2 < 0) break;
                        c = (c ^ 1030336) + a;
                        a ^= c << 1;
                        if ((c & 8) != 0) break;
                        if (((b & 7) < 1 || d[(c + 81) & 255] < 0)) break;
                        b = (b ^ 1030343) + a;
                        a += d[(b + 35) & 255] >> 3;
                        if (a > a) goto L4;
                    }
                    if (((((a ^ c) & 5) != 0 || d[(b + 17) & 255] < 0) && ((b & 3) == 1 || d[(b + 57) & 255] < 0))) continue;
                }
                if ((((b ^ a) & 5) != 0 || (c & 3) == 1)) goto L4;
                if (((a & 7) < 1 && (b & 7) < 1)) goto L5;
            L4:
                b = (b ^ 1030350) + c;
                c = c * 3 - b;
                int n3 = (b & 3) + 1;
                while (true)
                {
                    if (--n3 < 0) break;
                    a = (a ^ 1030357) + c;
                    c += d[(a + 36) & 255] >> 3;
                    if ((((c ^ a) & 5) != 0 && (a & 8) != 0)) continue;
                    if (((b & 3) == 2 || ((a & 3) == 2 || (a & 32) != 0))) goto L15;
                    a = (a ^ 1030364) + b;
                    b += d[(a + 21) & 255] >> 3;
                    if ((b & 7) < 6) { o[i] = a ^ 668; return; }
                L15:
                    c = (c ^ 1030371) + a;
                    a ^= c << 1;
                    if (b > a) break;
                }
                if ((c & 7) < 6) goto L5;
            L5:
                b = (b ^ 1030378) + c;
                c ^= b << 1;
                int n4 = (a & 3) + 1;
                while (true)
                {
                    if (--n4 < 0) break;
                    b = (b ^ 1030385) + c;
                    c = c * 5 - b;
                    int n5 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n5 < 0) break;
                        c = (c ^ 1030392) + b;
                        b += d[(c + 131) & 255] >> 3;
                        if ((((b ^ c) & 5) != 0 || ((a & 7) < 6 || d[(a + 77) & 255] < 0))) goto L21;
                        goto L20;
                        b = (b ^ 1030399) + c;
                        c ^= b << 1;
                        if (((b & 3) == 0 || ((c & 3) == 0 || ((b ^ a) & 5) != 0))) goto L20;
                        if ((a & 1) != 0) goto L21;
                    L20:
                        a = (a ^ 1030406) + c;
                        c ^= a << 1;
                        if ((b & 3) == 3) goto L17;
                    L21:
                        b = (b ^ 1030413) + a;
                        a = a * 7 - b;
                        if ((c > a && ((b & 1) != 0 || (c & 4) != 0))) break;
                    }
                    if (((c & 3) == 0 && d[(a + 39) & 255] < 0)) continue;
                    if ((((c & 2) != 0 || d[(c + 74) & 255] < 0) && (((a ^ b) & 5) != 0 && (a & 3) == 2))) goto L17;
                L17:
                    b = (b ^ 1030420) + c;
                    c += d[(b + 27) & 255] >> 3;
                }
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel31(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 31) & 255], c = i;
                b = (b ^ 1031282) + a;
                a += d[(b + 195) & 255] >> 3;
                if (((a & 7) < 6 || a > c)) { o[i] = a ^ 548; return; }
                goto L3;
                b = (b ^ 1031289) + c;
                c += d[(b + 93) & 255] >> 3;
                if (a > a) goto L4;
                goto L5;
                c = (c ^ 1031296) + b;
                b += d[(c + 166) & 255] >> 3;
                if (((a ^ b) & 5) != 0) goto L5;
                if ((b & 2) != 0) goto L4;
            L3:
                c = (c ^ 1031303) + b;
                b += d[(c + 23) & 255] >> 3;
                if (((b ^ b) & 5) != 0) goto L4;
                if ((a & 7) < 6) goto L4;
                goto L5;
            L4:
                b = (b ^ 1031310) + a;
                a ^= b << 1;
                if (d[(a + 77) & 255] < 0) { o[i] = a ^ 502; return; }
            L5:
                b = (b ^ 1031317) + a;
                a = a * 5 - b;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void FlowKernel32(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 32) & 255], c = i;
                a = (a ^ 1032291) + c;
                c += d[(a + 77) & 255] >> 3;
                if ((a & 16) != 0) goto L1;
                if ((b & 3) == 1) goto L3;
                goto L2;
            L1:
                c = (c ^ 1032298) + a;
                a = a * 3 - c;
                switch (a & 7)
                {
                    case 0: goto L5;
                    case 1: a += 34; break;
                    case 2: c += 19; break;
                }
            L2:
                c = (c ^ 1032305) + a;
                a ^= c << 1;
                if (b > b) goto L3;
                goto L4;
            L3:
                a = (a ^ 1032312) + c;
                c += d[(a + 169) & 255] >> 3;
                if ((b & 7) < 3) goto L5;
            L4:
                c = (c ^ 1032319) + a;
                a = a * 5 - c;
                if (((b & 3) == 2 || (a > c || (a & 3) == 3))) goto L5;
            L5:
                c = (c ^ 1032326) + a;
                a ^= c << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction33(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 33)) & 255) * 73856093 ^ 19349663), c = i;
                a = (a ^ 1033300) + c;
                c ^= a << 1;
                if (((((c + 86)) & 255) * 73856093 ^ 19349663) < 0) goto L1;
                if ((((((a + 71)) & 255) * 73856093 ^ 19349663) < 0 && (((a ^ b) & 5) != 0 && (c & 3) == 1))) goto L2;
                goto L4;
            L1:
                c = (c ^ 1033307) + b;
                b ^= c << 1;
                for (int n0 = (b & 3) + 1; n0 > 0; n0--)
                {
                    c = (c ^ 1033314) + a;
                    a += ((((c + 16)) & 255) * 73856093 ^ 19349663) >> 3;
                    int n1 = (a & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        b = (b ^ 1033321) + c;
                        c += ((((b + 89)) & 255) * 73856093 ^ 19349663) >> 3;
                        if ((c & 3) == 3) goto L3;
                        b = (b ^ 1033328) + c;
                        c += ((((b + 97)) & 255) * 73856093 ^ 19349663) >> 3;
                        if (((((b + 63)) & 255) * 73856093 ^ 19349663) < 0) continue;
                    }
                    if (((b ^ b) & 5) != 0) goto L2;
                    c = (c ^ 1033335) + b;
                    b = b * 3 - c;
                    if ((c > b || (b & 3) == 0)) continue;
                    goto L9;
                    b = (b ^ 1033342) + a;
                    a += ((((b + 146)) & 255) * 73856093 ^ 19349663) >> 3;
                    if ((a & 3) == 3) continue;
                    if (((a & 16) != 0 && (b & 3) == 0)) goto L9;
                L9:
                    c = (c ^ 1033349) + a;
                    a = a * 5 - c;
                    if (((b & 7) < 1 || (b > c || (b & 3) == 1))) goto L2;
                }
                if ((((a ^ b) & 5) != 0 || ((a & 3) == 1 && (a & 3) == 3))) goto L2;
            L2:
                c = (c ^ 1033356) + a;
                a = a * 3 - c;
                if (((b ^ c) & 5) != 0) goto L3;
                if ((c & 3) == 3) goto L3;
                goto L5;
            L3:
                a = (a ^ 1033363) + b;
                b += ((((a + 55)) & 255) * 73856093 ^ 19349663) >> 3;
                int n2 = (b & 3) + 1;
                while (n2 > 0)
                {
                    n2--;
                    a = (a ^ 1033370) + b;
                    b += ((((a + 33)) & 255) * 73856093 ^ 19349663) >> 3;
                    if ((b & 3) == 3) goto L14;
                    b = (b ^ 1033377) + c;
                    c = c * 7 - b;
                    int n3 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n3 < 0) break;
                        c = (c ^ 1033384) + b;
                        b = b * 3 - c;
                        if (a > b) continue;
                        goto L17;
                        b = (b ^ 1033391) + c;
                        c = c * 5 - b;
                        if (((b & 3) == 2 || (a & 3) == 1)) continue;
                    L17:
                        b = (b ^ 1033398) + c;
                        c = c * 3 - b;
                        if ((((c ^ a) & 5) != 0 || (a & 7) < 5)) goto L4;
                        if (((a ^ c) & 5) != 0) goto L14;
                    }
                    if ((b & 16) != 0) break;
                L14:
                    b = (b ^ 1033405) + a;
                    a ^= b << 1;
                    for (int n4 = (a & 3) + 1; n4 > 0; n4--)
                    {
                        b = (b ^ 1033412) + a;
                        a += ((((b + 110)) & 255) * 73856093 ^ 19349663) >> 3;
                        if (((c ^ a) & 5) != 0) goto L19;
                    L19:
                        b = (b ^ 1033419) + c;
                        c = c * 7 - b;
                        if ((a & 7) < 6) continue;
                        b = (b ^ 1033426) + a;
                        a ^= b << 1;
                        if (((c ^ c) & 5) != 0) goto L5;
                        a = (a ^ 1033433) + b;
                        b += ((((a + 22)) & 255) * 73856093 ^ 19349663) >> 3;
                        if ((b & 7) < 5) goto L5;
                    }
                    if ((a & 2) != 0) continue;
                }
                if ((b & 3) == 2) goto L5;
                goto L5;
            L4:
                a = (a ^ 1033440) + b;
                b += ((((a + 50)) & 255) * 73856093 ^ 19349663) >> 3;
                if (c > c) goto L5;
            L5:
                b = (b ^ 1033447) + c;
                c = c * 5 - b;
                for (int n5 = (c & 3) + 1; n5 > 0; n5--)
                {
                    b = (b ^ 1033454) + a;
                    a ^= b << 1;
                    if ((b & 3) == 3) goto L24;
                    goto L24;
                    b = (b ^ 1033461) + a;
                    a += ((((b + 179)) & 255) * 73856093 ^ 19349663) >> 3;
                    if (((((((b + 23)) & 255) * 73856093 ^ 19349663) < 0 || (c & 2) != 0) && (c & 7) < 6)) goto L24;
                    if ((c & 16) != 0) goto L24;
                L24:
                    b = (b ^ 1033468) + c;
                    c += ((((b + 1)) & 255) * 73856093 ^ 19349663) >> 3;
                }
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel33(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction33(i);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction34(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 34) & 255], c = i;
                b = (b ^ 1034309) + a;
                a = a * 3 - b;
                for (int n0 = (b & 3) + 1; n0 > 0; n0--)
                {
                    b = (b ^ 1034316) + a;
                    a += d[(b + 149) & 255] >> 3;
                    int n1 = (c & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                        a = (a ^ 1034323) + c;
                        c = c * 5 - a;
                        if ((c & 7) < 3) goto L2;
                        if ((c & 7) < 5) break;
                        c = (c ^ 1034330) + a;
                        a ^= c << 1;
                        if ((((a & 8) != 0 || (b & 7) < 2) && ((b & 1) != 0 || ((b ^ a) & 5) != 0))) break;
                    }
                    if ((b > b || ((c ^ b) & 5) != 0)) goto L2;
                    if (((d[(b + 82) & 255] < 0 && (b & 3) == 2) || ((a & 8) != 0 || a > b))) goto L7;
                    goto L8;
                L7:
                    b = (b ^ 1034337) + c;
                    c += d[(b + 133) & 255] >> 3;
                    if (((d[(c + 19) & 255] < 0 || c > a) || d[(b + 43) & 255] < 0)) goto L2;
                L8:
                    b = (b ^ 1034344) + c;
                    c += d[(b + 174) & 255] >> 3;
                    if ((c > c && (((b ^ b) & 5) != 0 && (a & 3) == 3))) goto L1;
                }
                if (((a ^ c) & 5) != 0) goto L4;
            L1:
                a = (a ^ 1034351) + b;
                b = b * 5 - a;
                if ((b & 3) == 2) goto L2;
                goto L3;
            L2:
                a = (a ^ 1034358) + b;
                b = b * 5 - a;
                for (int n2 = (c & 3) + 1; n2 > 0; n2--)
                {
                    a = (a ^ 1034365) + b;
                    b += d[(a + 171) & 255] >> 3;
                    if (a > b) goto L5;
                    c = (c ^ 1034372) + a;
                    a = a * 3 - c;
                    if ((c & 3) == 0) continue;
                    if ((a & 7) < 3) continue;
                    b = (b ^ 1034379) + a;
                    a += d[(b + 38) & 255] >> 3;
                    if (d[(b + 9) & 255] < 0) continue;
                    if ((c & 7) < 1) goto L4;
                }
                if ((b & 7) < 6) { return a ^ 908; }
            L3:
                a = (a ^ 1034386) + c;
                c = c * 7 - a;
                if (d[(b + 80) & 255] < 0) goto L4;
                if ((b > c && (d[(a + 18) & 255] < 0 && c > a))) goto L4;
                goto L5;
            L4:
                a = (a ^ 1034393) + b;
                b = b * 5 - a;
                int n3 = (a & 3) + 1;
                while (true)
                {
                    if (--n3 < 0) break;
                    a = (a ^ 1034400) + b;
                    b ^= a << 1;
                    if ((((c & 8) != 0 || (c & 7) < 6) || (d[(c + 86) & 255] < 0 || (a & 7) < 2))) goto L15;
                L15:
                    c = (c ^ 1034407) + b;
                    b ^= c << 1;
                    if ((b & 16) != 0) break;
                }
                if ((b & 7) < 6) goto L5;
            L5:
                a = (a ^ 1034414) + c;
                c += d[(a + 7) & 255] >> 3;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel34(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction34(i, d);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction35(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 35)) & 255) * 73856093 ^ 19349663), c = i;
                a = (a ^ 1035318) + b;
                b = b * 5 - a;
                if ((b & 3) == 2) goto L3;
                if (((b & 3) == 0 && ((b & 3) == 1 || ((((b + 9)) & 255) * 73856093 ^ 19349663) < 0))) goto L3;
                c = (c ^ 1035325) + b;
                b = b * 5 - c;
                if ((a & 3) == 2) goto L4;
                goto L4;
                b = (b ^ 1035332) + c;
                c = c * 3 - b;
                if ((a & 7) < 1) goto L5;
                if ((c & 7) < 6) goto L4;
            L3:
                c = (c ^ 1035339) + b;
                b ^= c << 1;
                if (((b ^ c) & 5) != 0) goto L4;
            L4:
                c = (c ^ 1035346) + a;
                a += ((((c + 88)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((((((c + 47)) & 255) * 73856093 ^ 19349663) < 0 && (a & 3) == 2)) goto L5;
            L5:
                b = (b ^ 1035353) + a;
                a ^= b << 1;
                if ((c > a && (a > c && (b & 32) != 0))) goto L6;
            L6:
                c = (c ^ 1035360) + b;
                b += ((((c + 146)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((((b & 1) != 0 || ((c ^ a) & 5) != 0) || (((((c + 39)) & 255) * 73856093 ^ 19349663) < 0 || (b & 3) == 0))) goto L7;
            L7:
                a = (a ^ 1035367) + b;
                b ^= a << 1;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel35(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction35(i);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction36(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 36) & 255], c = i;
                a = (a ^ 1036327) + c;
                c += d[(a + 72) & 255] >> 3;
                if ((c > a && (((a ^ c) & 5) != 0 && (b & 3) == 2))) goto L7;
                b = (b ^ 1036334) + c;
                c = c * 3 - b;
                if (a > c) goto L4;
                a = (a ^ 1036341) + c;
                c ^= a << 1;
                if (((a & 8) != 0 || (((c ^ b) & 5) != 0 && ((a ^ a) & 5) != 0))) goto L3;
                goto L6;
            L3:
                c = (c ^ 1036348) + a;
                a = a * 3 - c;
                if ((((b & 3) == 1 && (a & 4) != 0) || ((a & 7) < 6 || ((a ^ b) & 5) != 0))) goto L4;
                goto L5;
            L4:
                b = (b ^ 1036355) + c;
                c = c * 7 - b;
                if ((c & 3) == 2) goto L7;
            L5:
                c = (c ^ 1036362) + b;
                b ^= c << 1;
                if ((c > c && (c > c && (c & 7) < 6))) goto L6;
                if ((d[(b + 95) & 255] < 0 || ((c & 16) != 0 && d[(c + 65) & 255] < 0))) goto L7;
            L6:
                a = (a ^ 1036369) + c;
                c += d[(a + 193) & 255] >> 3;
                if (((a ^ a) & 5) != 0) goto L7;
            L7:
                c = (c ^ 1036376) + a;
                a = a * 5 - c;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel36(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction36(i, d);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction37(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 37)) & 255) * 73856093 ^ 19349663), c = i;
                c = (c ^ 1037336) + a;
                a ^= c << 1;
                if (((((a + 48)) & 255) * 73856093 ^ 19349663) < 0) goto L3;
                if (((a ^ a) & 5) != 0) goto L3;
                b = (b ^ 1037343) + c;
                c ^= b << 1;
                if ((((c & 3) == 0 || (b & 7) < 1) || ((c ^ c) & 5) != 0)) goto L4;
                if (((((((c + 71)) & 255) * 73856093 ^ 19349663) < 0 && (b & 7) < 1) || ((a & 2) != 0 && (c & 16) != 0))) goto L5;
                a = (a ^ 1037350) + c;
                c += ((((a + 28)) & 255) * 73856093 ^ 19349663) >> 3;
                int n0 = (c & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    a = (a ^ 1037357) + b;
                    b ^= a << 1;
                    if ((((b & 32) != 0 || ((((b + 69)) & 255) * 73856093 ^ 19349663) < 0) && (b & 3) == 0)) goto L9;
                    goto L9;
                    a = (a ^ 1037364) + b;
                    b = b * 7 - a;
                    if ((a & 3) == 1) goto L9;
                    goto L9;
                    a = (a ^ 1037371) + b;
                    b ^= a << 1;
                    if ((a & 7) < 6) goto L3;
                    if ((((c & 3) == 2 && ((((b + 42)) & 255) * 73856093 ^ 19349663) < 0) || (a & 7) < 3)) break;
                L9:
                    c = (c ^ 1037378) + a;
                    a = a * 5 - c;
                    if (c > a) continue;
                    if (((a ^ a) & 5) != 0) goto L3;
                }
                if ((a & 7) < 1) goto L4;
            L3:
                c = (c ^ 1037385) + b;
                b += ((((c + 140)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((b & 32) != 0) goto L4;
                if ((b & 7) < 5) goto L5;
            L4:
                b = (b ^ 1037392) + c;
                c += ((((b + 92)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((b & 1) != 0) goto L5;
                if ((a & 7) < 1) goto L5;
            L5:
                a = (a ^ 1037399) + b;
                b = b * 5 - a;
                int n1 = (c & 3) + 1;
                while (true)
                {
                    if (--n1 < 0) break;
                    c = (c ^ 1037406) + a;
                    a = a * 3 - c;
                    if (((c ^ b) & 5) != 0) goto L11;
                L11:
                    c = (c ^ 1037413) + b;
                    b += ((((c + 16)) & 255) * 73856093 ^ 19349663) >> 3;
                }
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel37(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction37(i);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction38(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 38) & 255], c = i;
                b = (b ^ 1038345) + c;
                c += d[(b + 193) & 255] >> 3;
                int n0 = (b & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                    a = (a ^ 1038352) + c;
                    c = c * 5 - a;
                    if (c > b) break;
                    if ((a & 16) != 0) continue;
                    a = (a ^ 1038359) + b;
                    b += d[(a + 26) & 255] >> 3;
                    if ((((b ^ b) & 5) != 0 && ((c & 7) < 6 && ((b ^ c) & 5) != 0))) continue;
                    a = (a ^ 1038366) + c;
                    c ^= a << 1;
                    if (((c & 16) != 0 || d[(a + 86) & 255] < 0)) { return a ^ 226; }
                    if (((c & 8) != 0 && (d[(a + 38) & 255] < 0 && (b & 16) != 0))) goto L2;
                }
                if (((b ^ b) & 5) != 0) goto L2;
                if ((a & 3) == 2) goto L2;
                a = (a ^ 1038373) + c;
                c += d[(a + 159) & 255] >> 3;
                if ((c & 7) < 6) goto L4;
                goto L4;
            L2:
                b = (b ^ 1038380) + a;
                a ^= b << 1;
                if ((b > b && (d[(b + 74) & 255] < 0 || ((c ^ a) & 5) != 0))) goto L3;
                goto L5;
            L3:
                c = (c ^ 1038387) + a;
                a = a * 5 - c;
                if ((((a & 7) < 3 || (a & 3) == 2) || (c & 7) < 4)) goto L4;
                goto L5;
            L4:
                c = (c ^ 1038394) + a;
                a += d[(c + 193) & 255] >> 3;
                int n1 = (a & 3) + 1;
                while (n1 > 0)
                {
                    n1--;
                    c = (c ^ 1038401) + b;
                    b += d[(c + 183) & 255] >> 3;
                    if (((c & 4) != 0 && ((b & 7) < 6 || (a & 16) != 0))) continue;
                    goto L11;
                    b = (b ^ 1038408) + a;
                    a = a * 3 - b;
                    if (((c ^ b) & 5) != 0) continue;
                L11:
                    b = (b ^ 1038415) + a;
                    a += d[(b + 26) & 255] >> 3;
                    if ((a & 7) < 6) break;
                    c = (c ^ 1038422) + a;
                    a = a * 7 - c;
                    int n2 = (a & 3) + 1;
                    while (true)
                    {
                        if (--n2 < 0) break;
                        b = (b ^ 1038429) + c;
                        c += d[(b + 47) & 255] >> 3;
                        if ((((c & 4) != 0 && (a & 7) < 6) || c > b)) goto L14;
                    L14:
                        b = (b ^ 1038436) + a;
                        a ^= b << 1;
                        if ((((c & 8) != 0 || (b & 7) < 1) || ((c ^ b) & 5) != 0)) goto L15;
                    L15:
                        c = (c ^ 1038443) + b;
                        b ^= c << 1;
                        if (d[(c + 10) & 255] < 0) continue;
                        if (((d[(c + 47) & 255] < 0 || (a & 7) < 2) && (a & 7) < 4)) goto L5;
                    }
                    if (d[(b + 15) & 255] < 0) goto L5;
                }
                if ((((b & 32) != 0 && (c & 32) != 0) || (a > b || d[(c + 85) & 255] < 0))) goto L5;
                if ((d[(b + 58) & 255] < 0 || d[(c + 64) & 255] < 0)) goto L5;
            L5:
                c = (c ^ 1038450) + a;
                a += d[(c + 77) & 255] >> 3;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel38(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction38(i, d);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction39(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 39)) & 255) * 73856093 ^ 19349663), c = i;
                b = (b ^ 1039354) + c;
                c += ((((b + 6)) & 255) * 73856093 ^ 19349663) >> 3;
                if (((c ^ a) & 5) != 0) goto L3;
                if ((a > b || (((((b + 5)) & 255) * 73856093 ^ 19349663) < 0 && ((c ^ c) & 5) != 0))) goto L2;
                b = (b ^ 1039361) + c;
                c = c * 5 - b;
                if ((b & 32) != 0) goto L6;
                goto L3;
            L2:
                a = (a ^ 1039368) + b;
                b ^= a << 1;
                if (((((c + 56)) & 255) * 73856093 ^ 19349663) < 0) goto L6;
                goto L4;
            L3:
                c = (c ^ 1039375) + a;
                a += ((((c + 33)) & 255) * 73856093 ^ 19349663) >> 3;
                if (((a & 7) < 5 || ((a & 7) < 2 && a > c))) goto L6;
            L4:
                b = (b ^ 1039382) + a;
                a += ((((b + 32)) & 255) * 73856093 ^ 19349663) >> 3;
                if (((a > a && ((b ^ a) & 5) != 0) || ((b ^ b) & 5) != 0)) goto L6;
                goto L6;
                c = (c ^ 1039389) + a;
                a += ((((c + 71)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((((a & 1) != 0 && (c & 1) != 0) && ((c ^ a) & 5) != 0)) goto L6;
                if (((c ^ b) & 5) != 0) goto L6;
            L6:
                a = (a ^ 1039396) + c;
                c = c * 3 - a;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel39(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction39(i);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction40(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 40) & 255], c = i;
                c = (c ^ 1040363) + a;
                a ^= c << 1;
                if (((a & 32) != 0 || (a & 7) < 1)) goto L4;
                if (((a ^ b) & 5) != 0) goto L6;
                goto L3;
                b = (b ^ 1040370) + a;
                a ^= b << 1;
                if ((a & 1) != 0) goto L7;
                goto L7;
                a = (a ^ 1040377) + c;
                c = c * 7 - a;
                switch (b & 7)
                {
                    case 0: goto L7;
                    case 1: goto L8;
                    case 2: a += 4; break;
                }
            L3:
                a = (a ^ 1040384) + c;
                c += d[(a + 155) & 255] >> 3;
                if ((a & 7) < 4) goto L7;
                if (d[(c + 32) & 255] < 0) goto L6;
                goto L7;
            L4:
                a = (a ^ 1040391) + c;
                c += d[(a + 14) & 255] >> 3;
                switch (a & 7)
                {
                    case 0: goto L5;
                    case 1: goto L7;
                    case 2: goto L5;
                }
            L5:
                a = (a ^ 1040398) + c;
                c = c * 3 - a;
                if ((d[(c + 32) & 255] < 0 && d[(a + 36) & 255] < 0)) goto L6;
                if ((c & 3) == 0) goto L6;
                goto L7;
            L6:
                c = (c ^ 1040405) + a;
                a = a * 7 - c;
                if ((c & 3) == 1) goto L8;
                goto L8;
            L7:
                b = (b ^ 1040412) + c;
                c += d[(b + 186) & 255] >> 3;
                if (d[(b + 82) & 255] < 0) goto L8;
            L8:
                a = (a ^ 1040419) + b;
                b ^= a << 1;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel40(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction40(i, d);

        static void FlowKernel41(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 41) & 255], c = i;
                int fuel = 12;
            L0:
                b = (b ^ 1041372) + a;
                a ^= b << 1;
                if (d[(a + 19) & 255] < 0) goto L4;
                if (--fuel > 0 && (((c ^ a) & 5) != 0 && ((b & 3) == 3 && (a & 7) < 1))) goto L0;
            L1:
                a = (a ^ 1041379) + b;
                b = b * 5 - a;
                for (int n0 = (b & 3) + 1; n0 > 0; n0--)
                {
                L5:
                    c = (c ^ 1041386) + b;
                    b += d[(c + 101) & 255] >> 3;
                    for (int n1 = (b & 3) + 1; n1 > 0; n1--)
                    {
                        b = (b ^ 1041393) + c;
                        c = c * 7 - b;
                        if ((c > a && ((b ^ c) & 5) != 0)) goto L10;
                        b = (b ^ 1041400) + c;
                        c = c * 7 - b;
                        if (((c & 7) < 4 && ((a & 7) < 6 && d[(b + 86) & 255] < 0))) break;
                        if (((c ^ c) & 5) != 0) continue;
                        a = (a ^ 1041407) + c;
                        c += d[(a + 150) & 255] >> 3;
                        if ((((a ^ a) & 5) != 0 || ((b & 32) != 0 || (b & 2) != 0))) goto L10;
                        if ((((b & 8) != 0 || a > c) || (c & 2) != 0)) goto L6;
                    L10:
                        a = (a ^ 1041414) + c;
                        c ^= a << 1;
                        if ((c & 3) == 1) goto L3;
                    }
                    if (((a & 3) == 2 || (((b ^ a) & 5) != 0 || c > b))) break;
                    if (((((a ^ a) & 5) != 0 && (a & 7) < 6) || b > b)) goto L2;
                    if (--fuel > 0 && ((c & 7) < 5 && ((c ^ a) & 5) != 0)) goto L5;
                L6:
                    b = (b ^ 1041421) + c;
                    c += d[(b + 73) & 255] >> 3;
                    if (((c ^ c) & 5) != 0) continue;
                }
                if (((b > c && (c & 3) == 3) || d[(a + 11) & 255] < 0)) goto L2;
                if (d[(b + 79) & 255] < 0) goto L3;
                if (--fuel > 0 && ((c ^ b) & 5) != 0) goto L0;
            L2:
                c = (c ^ 1041428) + a;
                a = a * 7 - c;
                int n2 = (b & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                L11:
                    b = (b ^ 1041435) + a;
                    a += d[(b + 62) & 255] >> 3;
                    for (int n3 = (a & 3) + 1; n3 > 0; n3--)
                    {
                        b = (b ^ 1041442) + a;
                        a = a * 3 - b;
                        if ((((c & 7) < 6 || (b & 7) < 2) && (((b ^ a) & 5) != 0 && b > c))) goto L13;
                        c = (c ^ 1041449) + b;
                        b += d[(c + 37) & 255] >> 3;
                        if ((b & 3) == 1) goto L12;
                        b = (b ^ 1041456) + c;
                        c += d[(b + 61) & 255] >> 3;
                        if ((c & 16) != 0) goto L4;
                        if (a > b) goto L12;
                    }
                    if (((d[(b + 55) & 255] < 0 || (a & 7) < 6) && (c & 1) != 0)) goto L3;
                    if (--fuel > 0 && ((c & 3) == 3 && (c & 3) == 0)) goto L11;
                L12:
                    c = (c ^ 1041463) + a;
                    a = a * 5 - c;
                    if (c > a) goto L13;
                    if (--fuel > 0 && ((a & 3) == 1 && ((a & 7) < 5 && (c & 7) < 2))) goto L11;
                L13:
                    c = (c ^ 1041470) + a;
                    a = a * 5 - c;
                    int n4 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n4 < 0) break;
                    L17:
                        a = (a ^ 1041477) + b;
                        b += d[(a + 70) & 255] >> 3;
                        if ((((a & 16) != 0 || (b & 32) != 0) || ((c & 2) != 0 && (a & 7) < 5))) goto L18;
                        if (--fuel > 0 && ((((c ^ c) & 5) != 0 || (c & 7) < 1) || (b & 1) != 0)) goto L17;
                    L18:
                        c = (c ^ 1041484) + b;
                        b ^= c << 1;
                        if (d[(b + 24) & 255] < 0) goto L4;
                        if ((c & 7) < 1) goto L3;
                        if (--fuel > 0 && b > b) goto L17;
                    }
                    if (((d[(a + 81) & 255] < 0 || (c & 3) == 0) && d[(b + 24) & 255] < 0)) goto L4;
                }
                if ((a & 7) < 3) goto L4;
                if (--fuel > 0 && (((b & 1) != 0 && (c & 3) == 2) || d[(c + 10) & 255] < 0)) goto L0;
            L3:
                b = (b ^ 1041491) + a;
                a ^= b << 1;
                if ((b & 7) < 6) goto L4;
                if (((b ^ c) & 5) != 0) goto L4;
                if (--fuel > 0 && (((b & 8) != 0 || d[(a + 16) & 255] < 0) && a > b)) goto L1;
            L4:
                b = (b ^ 1041498) + a;
                a += d[(b + 170) & 255] >> 3;
                if (--fuel > 0 && ((d[(b + 36) & 255] < 0 && c > a) || (b > a && (b & 3) == 1))) goto L2;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction42(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 42) & 255], c = i;
                int fuel = 12;
            L0:
                a = (a ^ 1042381) + c;
                c += d[(a + 189) & 255] >> 3;
                for (int n0 = (c & 3) + 1; n0 > 0; n0--)
                {
                    c = (c ^ 1042388) + a;
                    a += d[(c + 151) & 255] >> 3;
                    int n1 = (a & 3) + 1;
                    while (n1 > 0)
                    {
                        n1--;
                    L10:
                        c = (c ^ 1042395) + a;
                        a ^= c << 1;
                        if ((a & 7) < 3) goto L3;
                        if ((((b & 32) != 0 && (b & 16) != 0) && (a & 3) == 1)) { return a ^ 344; }
                        if (--fuel > 0 && ((b ^ a) & 5) != 0) goto L10;
                    L11:
                        a = (a ^ 1042402) + c;
                        c = c * 5 - a;
                        if ((a & 3) == 0) goto L13;
                        if (d[(c + 50) & 255] < 0) break;
                        if (--fuel > 0 && (((c & 16) != 0 || (b & 3) == 1) && (a > c || d[(c + 14) & 255] < 0))) goto L11;
                    L12:
                        b = (b ^ 1042409) + a;
                        a += d[(b + 75) & 255] >> 3;
                        if ((a & 4) != 0) { return a ^ 269; }
                        if (((((c ^ a) & 5) != 0 || d[(a + 10) & 255] < 0) || (c & 7) < 6)) goto L13;
                        if (--fuel > 0 && d[(b + 51) & 255] < 0) goto L12;
                    L13:
                        b = (b ^ 1042416) + c;
                        c += d[(b + 132) & 255] >> 3;
                        if (d[(a + 90) & 255] < 0) break;
                        if (--fuel > 0 && (((b & 7) < 3 && (c & 7) < 2) && ((b & 3) == 3 && (a & 7) < 1))) goto L13;
                    }
                    if (((b & 3) == 0 && a > a)) break;
                    goto L8;
                L7:
                    b = (b ^ 1042423) + c;
                    c = c * 5 - b;
                    if ((((a & 3) == 0 || (c & 7) < 1) && (c & 16) != 0)) goto L2;
                    if ((d[(c + 85) & 255] < 0 || ((b & 3) == 2 && (b & 16) != 0))) goto L4;
                    if (--fuel > 0 && (a & 2) != 0) goto L7;
                L8:
                    c = (c ^ 1042430) + a;
                    a = a * 7 - c;
                    if ((c & 7) < 3) break;
                    a = (a ^ 1042437) + b;
                    b = b * 5 - a;
                    if ((((a & 32) != 0 || (c & 32) != 0) && ((c ^ c) & 5) != 0)) goto L3;
                    if (--fuel > 0 && (a & 3) == 1) goto L8;
                }
                if ((((a ^ a) & 5) != 0 || c > a)) goto L2;
                a = (a ^ 1042444) + c;
                c = c * 5 - a;
                if (((d[(a + 51) & 255] < 0 || (a & 3) == 2) && (b & 3) == 2)) goto L5;
                if (--fuel > 0 && d[(b + 68) & 255] < 0) goto L0;
                goto L3;
            L2:
                c = (c ^ 1042451) + b;
                b ^= c << 1;
                if ((d[(c + 48) & 255] < 0 && b > b)) goto L3;
            L3:
                b = (b ^ 1042458) + c;
                c ^= b << 1;
                int n2 = (c & 3) + 1;
                do
                {
                L14:
                    c = (c ^ 1042465) + a;
                    a ^= c << 1;
                    if ((a & 3) == 0) goto L15;
                    if (--fuel > 0 && (c & 7) < 4) goto L14;
                L15:
                    a = (a ^ 1042472) + b;
                    b ^= a << 1;
                    if ((b & 16) != 0) goto L4;
                    if (--fuel > 0 && (b & 7) < 4) goto L15;
                } while (--n2 > 0 && ((b > c && (c & 8) != 0) || ((a & 32) != 0 || (b & 8) != 0)));
                if (((d[(a + 51) & 255] < 0 && d[(b + 72) & 255] < 0) && (b > a || a > b))) goto L5;
                if ((c & 3) == 0) goto L4;
            L4:
                a = (a ^ 1042479) + c;
                c ^= a << 1;
                int n3 = (b & 3) + 1;
                while (n3 > 0)
                {
                    n3--;
                L16:
                    a = (a ^ 1042486) + c;
                    c = c * 7 - a;
                    if ((a & 1) != 0) goto L18;
                    if ((((a ^ c) & 5) != 0 && ((c ^ a) & 5) != 0)) goto L17;
                    if (--fuel > 0 && d[(a + 46) & 255] < 0) goto L16;
                L17:
                    b = (b ^ 1042493) + a;
                    a ^= b << 1;
                    if (((b & 7) < 1 || (c & 7) < 1)) goto L19;
                    if ((b & 7) < 5) goto L18;
                    if (--fuel > 0 && d[(b + 82) & 255] < 0) goto L17;
                L18:
                    a = (a ^ 1042500) + c;
                    c = c * 3 - a;
                    if (((b & 7) < 3 && b > a)) goto L19;
                    if ((c & 7) < 1) break;
                    if (--fuel > 0 && (d[(a + 37) & 255] < 0 && b > a)) goto L17;
                L19:
                    b = (b ^ 1042507) + a;
                    a = a * 5 - b;
                    for (int n4 = (b & 3) + 1; n4 > 0; n4--)
                    {
                    L20:
                        a = (a ^ 1042514) + c;
                        c ^= a << 1;
                        if (b > c) goto L21;
                        if (--fuel > 0 && (b & 7) < 5) goto L20;
                        goto L22;
                    L21:
                        a = (a ^ 1042521) + c;
                        c += d[(a + 44) & 255] >> 3;
                        if (((((c ^ b) & 5) != 0 && (b & 7) < 6) && (d[(b + 59) & 255] < 0 || c > b))) goto L5;
                        if (--fuel > 0 && ((d[(b + 29) & 255] < 0 && d[(c + 66) & 255] < 0) || a > c)) goto L21;
                    L22:
                        b = (b ^ 1042528) + c;
                        c += d[(b + 82) & 255] >> 3;
                        if ((((c ^ a) & 5) != 0 && b > c)) goto L5;
                        if (--fuel > 0 && (c & 2) != 0) goto L20;
                    }
                    if (((c & 16) != 0 || (d[(a + 63) & 255] < 0 || (c & 7) < 4))) goto L5;
                    if (--fuel > 0 && ((c > c || (c & 32) != 0) || (b & 4) != 0)) goto L19;
                }
                if (((b > a || (c & 1) != 0) || b > a)) goto L5;
            L5:
                a = (a ^ 1042535) + c;
                c = c * 5 - a;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel42(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction42(i, d);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction43(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 43)) & 255) * 73856093 ^ 19349663), c = i;
                int fuel = 12;
            L0:
                b = (b ^ 1043390) + a;
                a ^= b << 1;
                if (c > b) goto L3;
                if (--fuel > 0 && ((a > b && (b & 3) == 2) && (a & 4) != 0)) goto L0;
            L1:
                c = (c ^ 1043397) + a;
                a = a * 7 - c;
                if ((b & 4) != 0) goto L2;
                if ((((c ^ c) & 5) != 0 || ((b & 3) == 0 && c > b))) goto L5;
                goto L3;
            L2:
                a = (a ^ 1043404) + c;
                c = c * 3 - a;
                switch (b & 7)
                {
                    case 0: b += 5; break;
                    case 1: goto L3;
                    case 2: c += 25; break;
                    case 3: { return a ^ 413; }
                }
            L3:
                b = (b ^ 1043411) + c;
                c = c * 5 - b;
                if ((a & 7) < 3) goto L5;
                if ((b & 3) == 0) goto L5;
                if (--fuel > 0 && (c & 7) < 5) goto L1;
                b = (b ^ 1043418) + a;
                a += ((((b + 63)) & 255) * 73856093 ^ 19349663) >> 3;
                if (((((a ^ a) & 5) != 0 && (c & 7) < 6) && (((((b + 61)) & 255) * 73856093 ^ 19349663) < 0 || a > b))) goto L5;
            L5:
                a = (a ^ 1043425) + b;
                b = b * 7 - a;
                if (((((c + 54)) & 255) * 73856093 ^ 19349663) < 0) { return a ^ 315; }
                if (--fuel > 0 && ((((a + 3)) & 255) * 73856093 ^ 19349663) < 0) goto L0;
                return a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel43(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction43(i);

        static void FlowKernel44(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 44) & 255], c = i;
                int fuel = 12;
            L0:
                c = (c ^ 1044399) + a;
                a += d[(c + 45) & 255] >> 3;
                if ((d[(c + 98) & 255] < 0 || ((b & 16) != 0 && ((b ^ b) & 5) != 0))) goto L1;
                if (--fuel > 0 && (a & 3) == 1) goto L0;
            L1:
                c = (c ^ 1044406) + b;
                b ^= c << 1;
                if ((d[(b + 58) & 255] < 0 || (c & 3) == 2)) goto L5;
                if ((c & 3) == 2) goto L7;
                if (--fuel > 0 && ((c > a && d[(a + 37) & 255] < 0) && (d[(a + 67) & 255] < 0 && (a & 1) != 0))) goto L1;
            L2:
                b = (b ^ 1044413) + a;
                a = a * 5 - b;
                if (((d[(a + 50) & 255] < 0 || d[(b + 35) & 255] < 0) || (c > a && (b & 16) != 0))) goto L5;
                if (--fuel > 0 && d[(b + 81) & 255] < 0) goto L2;
                b = (b ^ 1044420) + c;
                c += d[(b + 56) & 255] >> 3;
                if (((a & 3) == 1 && ((b & 7) < 6 || ((c ^ a) & 5) != 0))) goto L4;
                if ((a & 7) < 1) goto L8;
                if (--fuel > 0 && (a & 4) != 0) goto L2;
            L4:
                b = (b ^ 1044427) + c;
                c += d[(b + 197) & 255] >> 3;
                if (b > b) goto L5;
                if (--fuel > 0 && (d[(c + 61) & 255] < 0 && (((b ^ a) & 5) != 0 || (a & 7) < 5))) goto L1;
            L5:
                b = (b ^ 1044434) + c;
                c += d[(b + 113) & 255] >> 3;
                if (d[(b + 7) & 255] < 0) goto L6;
                if (--fuel > 0 && ((a ^ b) & 5) != 0) goto L0;
            L6:
                c = (c ^ 1044441) + a;
                a += d[(c + 91) & 255] >> 3;
                if (((a & 2) != 0 || ((a & 3) == 0 && c > a))) goto L7;
                if ((a & 7) < 1) goto L7;
                if (--fuel > 0 && ((a > c && b > a) || (b > a || d[(b + 59) & 255] < 0))) goto L4;
            L7:
                c = (c ^ 1044448) + b;
                b = b * 3 - c;
                if ((b & 7) < 5) goto L8;
                if ((((b & 3) == 1 && (c & 7) < 4) && a > b)) goto L8;
                if (--fuel > 0 && ((c ^ c) & 5) != 0) goto L4;
            L8:
                a = (a ^ 1044455) + c;
                c ^= a << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }

        static void FlowKernel45(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 45) & 255], c = i;
                int fuel = 12;
                var s = new FlowState { X = b, Y = i * 0x123456789L, Z = 7, W = i };
                FlowStep(ref s, ref c, b);
                b = (b ^ 1045408) + c;
                c = c * 5 - b;
                int n0 = (a & 3) + 1;
                do
                {
                L5:
                    FlowStep(ref s, ref a, b);
                    b = (b ^ 1045415) + a;
                    a += d[(b + 190) & 255] >> 3;
                    if ((d[(c + 18) & 255] < 0 && (a & 3) == 2)) goto L3;
                    if (--fuel > 0 && ((b > c || a > b) || ((b & 16) != 0 && (c & 16) != 0))) goto L5;
                    s.Z = (byte)(s.Z ^ b);
                    b = (b ^ 1045422) + c;
                    c ^= b << 1;
                    if (((c ^ b) & 5) != 0) continue;
                    if (--fuel > 0 && ((c & 2) != 0 || d[(a + 8) & 255] < 0)) goto L5;
                } while (--n0 > 0 && ((b & 7) < 4 && (c > c && (b & 3) == 0)));
                if ((a & 3) == 1) goto L2;
                goto L4;
            L1:
                s.In = new FlowPair { P = c, Q = s.Y + b };
                b = (b ^ 1045429) + c;
                c = c * 7 - b;
                if ((b & 3) == 0) goto L3;
                if (--fuel > 0 && (b & 3) == 1) goto L1;
                goto L3;
            L2:
                c += FlowSum(s);
                c = (c ^ 1045436) + a;
                a = a * 7 - c;
                if (((a ^ a) & 5) != 0) goto L4;
                if (a > c) goto L4;
                if (--fuel > 0 && ((((a ^ b) & 5) != 0 || b > c) || (d[(c + 21) & 255] < 0 || c > b))) goto L1;
                goto L4;
            L3:
                s.X += b;
                s.Y -= a;
                a = (a ^ 1045443) + b;
                b = b * 7 - a;
                if ((c & 7) < 3) goto L4;
            L4:
                { var t = s; t.W ^= b; t.Y++; s = t; }
                c = (c ^ 1045450) + b;
                b = b * 5 - c;
                for (int n1 = (b & 3) + 1; n1 > 0; n1--)
                {
                    s.Z = (byte)(s.Z ^ b);
                    b = (b ^ 1045457) + a;
                    a += d[(b + 139) & 255] >> 3;
                    if (c > a) goto L10;
                    if (((a ^ c) & 5) != 0) continue;
                    goto L10;
                L8:
                    b += FlowSum(s);
                    b = (b ^ 1045464) + a;
                    a = a * 7 - b;
                    if ((((a & 7) < 3 && d[(c + 10) & 255] < 0) && ((b & 16) != 0 || b > b))) goto L10;
                    if (d[(c + 44) & 255] < 0) goto L9;
                    goto L10;
                L9:
                    FlowStep(ref s, ref a, c);
                    c = (c ^ 1045471) + a;
                    a ^= c << 1;
                    if ((c & 32) != 0) continue;
                L10:
                    s.X += a;
                    s.Y -= b;
                    b = (b ^ 1045478) + a;
                    a = a * 3 - b;
                    if (((((b ^ c) & 5) != 0 || (b & 7) < 6) || (b & 7) < 5)) break;
                    if (--fuel > 0 && d[(c + 69) & 255] < 0) goto L8;
                }
                o[i] = a ^ (b * 31) ^ (c * 17) ^ FlowSum(s);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction46(int i, ArrayView<int> d)
        {
                int a = d[i & 255], b = d[(i * 7 + 46) & 255], c = i;
                int fuel = 12;
                var s = new FlowState { X = b, Y = i * 0x123456789L, Z = 7, W = i };
            L0:
                b += FlowSum(s);
                b = (b ^ 1046417) + a;
                a ^= b << 1;
                if (((a ^ a) & 5) != 0) goto L3;
                s.In = new FlowPair { P = b, Q = s.Y + a };
                a = (a ^ 1046424) + b;
                b = b * 3 - a;
                if (((((c ^ b) & 5) != 0 && ((c ^ b) & 5) != 0) || d[(a + 91) & 255] < 0)) goto L2;
                if (d[(a + 96) & 255] < 0) goto L2;
            L2:
                s.X += c;
                s.Y -= a;
                a = (a ^ 1046431) + c;
                c ^= a << 1;
                if ((b & 3) == 0) goto L3;
                if (--fuel > 0 && (a > b || b > b)) goto L0;
            L3:
                s.X += a;
                s.Y -= b;
                b = (b ^ 1046438) + a;
                a += d[(b + 13) & 255] >> 3;
                int n0 = (b & 3) + 1;
                while (true)
                {
                    if (--n0 < 0) break;
                L4:
                    s.Y = s.Y * 3 + c;
                    c = (c ^ 1046445) + b;
                    b = b * 3 - c;
                    if ((d[(c + 77) & 255] < 0 || (c & 3) == 2)) continue;
                    if (((c & 7) < 1 && ((c & 16) != 0 && (c & 7) < 4))) goto L6;
                    if (--fuel > 0 && ((c ^ b) & 5) != 0) goto L4;
                    goto L6;
                L5:
                    c ^= (int)(s.Y >> 5) + s.Z;
                    b = (b ^ 1046452) + c;
                    c ^= b << 1;
                    if ((c & 32) != 0) goto L7;
                    if (--fuel > 0 && d[(c + 16) & 255] < 0) goto L4;
                L6:
                    a += FlowSum(s);
                    a = (a ^ 1046459) + b;
                    b += d[(a + 170) & 255] >> 3;
                    if (a > b) continue;
                    if (((a ^ b) & 5) != 0) goto L7;
                    if (--fuel > 0 && d[(b + 98) & 255] < 0) goto L5;
                L7:
                    s.Z = (byte)(s.Z ^ c);
                    c = (c ^ 1046466) + a;
                    a += d[(c + 86) & 255] >> 3;
                    if ((a & 3) == 1) continue;
                    if (--fuel > 0 && a > c) goto L6;
                }
                if ((((b & 7) < 1 && d[(c + 93) & 255] < 0) || ((c & 3) == 2 || c > a))) { return a ^ 649 ^ FlowSum(s); }
                return a ^ (b * 31) ^ (c * 17) ^ FlowSum(s);
        }

        static void FlowKernel46(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction46(i, d);

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int FlowFunction47(int i)
        {
                int a = (((i) & 255) * 73856093 ^ 19349663), b = ((((i * 7 + 47)) & 255) * 73856093 ^ 19349663), c = i;
                int fuel = 12;
                var s = new FlowState { X = b, Y = i * 0x123456789L, Z = 7, W = i };
            L0:
                { var t = s; t.W ^= b; t.Y++; s = t; }
                a = (a ^ 1047426) + b;
                b = b * 7 - a;
                if (((((c + 61)) & 255) * 73856093 ^ 19349663) < 0) goto L2;
            L1:
                FlowStep(ref s, ref c, b);
                b = (b ^ 1047433) + c;
                c ^= b << 1;
                if ((b & 7) < 5) goto L7;
                if (--fuel > 0 && a > a) goto L1;
                goto L4;
            L2:
                FlowStep(ref s, ref b, c);
                c = (c ^ 1047440) + b;
                b += ((((c + 120)) & 255) * 73856093 ^ 19349663) >> 3;
                if (((a & 3) == 2 || ((b & 7) < 5 || (b & 1) != 0))) goto L6;
                if ((((c & 3) == 3 || (c & 3) == 3) && ((b & 7) < 2 && ((a ^ c) & 5) != 0))) goto L5;
                if (--fuel > 0 && (b & 7) < 1) goto L0;
                s.In = new FlowPair { P = a, Q = s.Y + b };
                b = (b ^ 1047447) + a;
                a ^= b << 1;
                if ((b & 3) == 0) goto L6;
                if ((((c & 7) < 5 || (c & 8) != 0) && b > b)) goto L4;
                goto L7;
            L4:
                a = (a ^ 1047454) + b;
                b = b * 3 - a;
                if ((b & 7) < 5) goto L6;
                if ((((a & 4) != 0 && c > a) || ((a & 32) != 0 || (b & 3) == 1))) goto L7;
                goto L7;
            L5:
                s.X += b;
                s.Y -= c;
                c = (c ^ 1047461) + b;
                b ^= c << 1;
                if (c > b) goto L6;
            L6:
                s.In = new FlowPair { P = c, Q = s.Y + b };
                b = (b ^ 1047468) + c;
                c += ((((b + 81)) & 255) * 73856093 ^ 19349663) >> 3;
                if ((c & 3) == 2) goto L7;
            L7:
                s.In = new FlowPair { P = c, Q = s.Y + b };
                b = (b ^ 1047475) + c;
                c ^= b << 1;
                if (--fuel > 0 && ((((b + 22)) & 255) * 73856093 ^ 19349663) < 0) goto L6;
                return a ^ (b * 31) ^ (c * 17) ^ FlowSum(s);
        }

        static void FlowKernel47(Index1D i, ArrayView<int> d, ArrayView<int> o) =>
            o[i] = FlowFunction47(i);

        static void FlowKernel48(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
                int a = d[i & 255], b = d[(i * 7 + 48) & 255], c = i;
                int fuel = 12;
                var s = new FlowState { X = b, Y = i * 0x123456789L, Z = 7, W = i };
            L0:
                { var t = s; t.W ^= b; t.Y++; s = t; }
                a = (a ^ 1048435) + b;
                b = b * 7 - a;
                if (((c & 3) == 1 || ((b & 1) != 0 || ((b ^ c) & 5) != 0))) goto L7;
                if ((c & 7) < 6) goto L5;
                if (--fuel > 0 && (c & 1) != 0) goto L0;
                s.X += a;
                s.Y -= c;
                c = (c ^ 1048442) + a;
                a = a * 3 - c;
                if (((d[(b + 74) & 255] < 0 || b > b) && d[(c + 35) & 255] < 0)) goto L3;
                if (c > b) goto L3;
                goto L3;
            L2:
                s.Y = s.Y * 3 + a;
                a = (a ^ 1048449) + c;
                c = c * 7 - a;
                if (c > b) goto L6;
                if (--fuel > 0 && a > c) goto L2;
            L3:
                a ^= (int)(s.Y >> 5) + s.Z;
                b = (b ^ 1048456) + a;
                a = a * 7 - b;
                switch (b & 7)
                {
                    case 0: a += 41; break;
                    case 1: goto L6;
                    case 2: c += 6; break;
                }
                FlowStep(ref s, ref c, a);
                a = (a ^ 1048463) + c;
                c += d[(a + 82) & 255] >> 3;
                if ((a & 4) != 0) goto L6;
                if (--fuel > 0 && (a & 16) != 0) goto L3;
            L5:
                s.In.Q += b;
                c -= s.In.P;
                b = (b ^ 1048470) + c;
                c = c * 5 - b;
                if ((a & 7) < 1) goto L7;
                if (--fuel > 0 && ((b & 7) < 5 && d[(b + 24) & 255] < 0)) goto L0;
                goto L7;
            L6:
                b ^= (int)(s.Y >> 5) + s.Z;
                c = (c ^ 1048477) + b;
                b += d[(c + 26) & 255] >> 3;
                if (((((b ^ c) & 5) != 0 && d[(c + 44) & 255] < 0) && c > b)) goto L7;
                if (--fuel > 0 && (c & 7) < 3) goto L6;
            L7:
                FlowStep(ref s, ref a, b);
                b = (b ^ 1048484) + a;
                a += d[(b + 191) & 255] >> 3;
                o[i] = a ^ (b * 31) ^ (c * 17) ^ FlowSum(s);
        }

        static void FlowBarrierKernel1(ArrayView<int> d, ArrayView<int> o) => FlowKernel1(BehindABarrier(), d, o);

        static void FlowBarrierKernel2(ArrayView<int> d, ArrayView<int> o) => FlowKernel2(BehindABarrier(), d, o);

        static void FlowBarrierKernel3(ArrayView<int> d, ArrayView<int> o) => FlowKernel3(BehindABarrier(), d, o);

        static void FlowBarrierKernel4(ArrayView<int> d, ArrayView<int> o) => FlowKernel4(BehindABarrier(), d, o);

        static void FlowBarrierKernel5(ArrayView<int> d, ArrayView<int> o) => FlowKernel5(BehindABarrier(), d, o);

        static void FlowBarrierKernel6(ArrayView<int> d, ArrayView<int> o) => FlowKernel6(BehindABarrier(), d, o);

        static void FlowBarrierKernel7(ArrayView<int> d, ArrayView<int> o) => FlowKernel7(BehindABarrier(), d, o);

        static void FlowBarrierKernel8(ArrayView<int> d, ArrayView<int> o) => FlowKernel8(BehindABarrier(), d, o);

        static void FlowBarrierKernel9(ArrayView<int> d, ArrayView<int> o) => FlowKernel9(BehindABarrier(), d, o);

        static void FlowBarrierKernel10(ArrayView<int> d, ArrayView<int> o) => FlowKernel10(BehindABarrier(), d, o);

        static void FlowBarrierKernel11(ArrayView<int> d, ArrayView<int> o) => FlowKernel11(BehindABarrier(), d, o);

        static void FlowBarrierKernel12(ArrayView<int> d, ArrayView<int> o) => FlowKernel12(BehindABarrier(), d, o);

        static void FlowBarrierKernel13(ArrayView<int> d, ArrayView<int> o) => FlowKernel13(BehindABarrier(), d, o);

        static void FlowBarrierKernel14(ArrayView<int> d, ArrayView<int> o) => FlowKernel14(BehindABarrier(), d, o);

        static void FlowBarrierKernel15(ArrayView<int> d, ArrayView<int> o) => FlowKernel15(BehindABarrier(), d, o);

        static void FlowBarrierKernel16(ArrayView<int> d, ArrayView<int> o) => FlowKernel16(BehindABarrier(), d, o);

        static void FlowBarrierKernel17(ArrayView<int> d, ArrayView<int> o) => FlowKernel17(BehindABarrier(), d, o);

        static void FlowBarrierKernel18(ArrayView<int> d, ArrayView<int> o) => FlowKernel18(BehindABarrier(), d, o);

        static void FlowBarrierKernel19(ArrayView<int> d, ArrayView<int> o) => FlowKernel19(BehindABarrier(), d, o);

        static void FlowBarrierKernel20(ArrayView<int> d, ArrayView<int> o) => FlowKernel20(BehindABarrier(), d, o);

        static void FlowBarrierKernel21(ArrayView<int> d, ArrayView<int> o) => FlowKernel21(BehindABarrier(), d, o);

        static void FlowBarrierKernel22(ArrayView<int> d, ArrayView<int> o) => FlowKernel22(BehindABarrier(), d, o);

        static void FlowBarrierKernel23(ArrayView<int> d, ArrayView<int> o) => FlowKernel23(BehindABarrier(), d, o);

        static void FlowBarrierKernel24(ArrayView<int> d, ArrayView<int> o) => FlowKernel24(BehindABarrier(), d, o);

        static void FlowBarrierKernel25(ArrayView<int> d, ArrayView<int> o) => FlowKernel25(BehindABarrier(), d, o);

        static void FlowBarrierKernel26(ArrayView<int> d, ArrayView<int> o) => FlowKernel26(BehindABarrier(), d, o);

        static void FlowBarrierKernel27(ArrayView<int> d, ArrayView<int> o) => FlowKernel27(BehindABarrier(), d, o);

        static void FlowBarrierKernel28(ArrayView<int> d, ArrayView<int> o) => FlowKernel28(BehindABarrier(), d, o);

        static void FlowBarrierKernel29(ArrayView<int> d, ArrayView<int> o) => FlowKernel29(BehindABarrier(), d, o);

        static void FlowBarrierKernel30(ArrayView<int> d, ArrayView<int> o) => FlowKernel30(BehindABarrier(), d, o);

        static void FlowBarrierKernel31(ArrayView<int> d, ArrayView<int> o) => FlowKernel31(BehindABarrier(), d, o);

        static void FlowBarrierKernel32(ArrayView<int> d, ArrayView<int> o) => FlowKernel32(BehindABarrier(), d, o);

        [TestMethod]
        public async Task RandomControlFlow_1_8() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel1, nameof(FlowKernel1), new[] { 1001012, 1001019, 1001026, 1001033, 1001040, 1001047, 1001054, 1001061, 1001068, 1001075, 1001082, 1001089 });
            await FlowCheck(accelerator, FlowKernel2, nameof(FlowKernel2), new[] { 1002021, 1002028, 1002035, 1002042, 1002049, 1002056, 1002063, 1002070, 1002077, 1002084 });
            await FlowCheck(accelerator, FlowKernel3, nameof(FlowKernel3), new[] { 1003030, 1003037, 1003044, 1003051, 1003058, 1003065, 1003072 });
            await FlowCheck(accelerator, FlowKernel4, nameof(FlowKernel4), new[] { 1004039, 1004046, 1004053, 1004060, 1004067, 1004074, 1004081 });
            await FlowCheck(accelerator, FlowKernel5, nameof(FlowKernel5), new[] { 1005048, 1005055, 1005062, 1005069, 1005076, 1005083, 1005090, 1005097, 1005104, 1005111, 1005118, 1005125, 1005132, 1005139, 1005146, 1005153, 1005160, 1005167, 1005174, 1005181, 1005188, 1005195, 1005202, 1005209, 1005216, 1005223 });
            await FlowCheck(accelerator, FlowKernel6, nameof(FlowKernel6), new[] { 1006057, 1006064, 1006071, 1006078, 1006085, 1006092, 1006099, 1006106, 1006113, 1006120, 1006127, 1006134, 1006141, 1006148, 1006155, 1006162, 1006169, 1006176, 1006183, 1006190, 1006197, 1006204, 1006211, 1006218, 1006225, 1006232, 1006239, 1006246, 1006253, 1006260, 1006267 });
            await FlowCheck(accelerator, FlowKernel7, nameof(FlowKernel7), new[] { 1007066, 1007073, 1007080, 1007087, 1007094, 1007101, 1007108, 1007115 });
            await FlowCheck(accelerator, FlowKernel8, nameof(FlowKernel8), new[] { 1008075, 1008082, 1008089, 1008096, 1008103, 1008110, 1008117 });
        });

        [TestMethod]
        public async Task RandomControlFlow_9_16() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel9, nameof(FlowKernel9), new[] { 1009084, 1009091, 1009098, 1009105, 1009112 });
            await FlowCheck(accelerator, FlowKernel10, nameof(FlowKernel10), new[] { 1010093, 1010100, 1010107, 1010114, 1010121, 1010128, 1010135, 1010142, 1010149, 1010156, 1010163, 1010170, 1010177, 1010184, 1010191, 1010198, 1010205, 1010212, 1010219, 1010226, 1010233, 1010240, 1010247, 1010254, 1010261, 1010268, 1010275, 1010282, 1010289, 1010296, 1010303, 1010310, 1010317, 1010324, 1010331, 1010338, 1010345, 1010352, 1010359 });
            await FlowCheck(accelerator, FlowKernel11, nameof(FlowKernel11), new[] { 1011102, 1011109, 1011116, 1011123, 1011130, 1011137, 1011144, 1011151, 1011158 });
            await FlowCheck(accelerator, FlowKernel12, nameof(FlowKernel12), new[] { 1012111, 1012118, 1012125, 1012132, 1012139, 1012146, 1012153, 1012160, 1012167 });
            await FlowCheck(accelerator, FlowKernel13, nameof(FlowKernel13), new[] { 1013120, 1013127, 1013134, 1013141, 1013148, 1013155, 1013162, 1013169, 1013176, 1013183, 1013190, 1013197, 1013204, 1013211 });
            await FlowCheck(accelerator, FlowKernel14, nameof(FlowKernel14), new[] { 1014129, 1014136, 1014143, 1014150, 1014157, 1014164, 1014171, 1014178, 1014185, 1014192, 1014199, 1014206, 1014213, 1014220, 1014227, 1014234, 1014241, 1014248, 1014255, 1014262, 1014269, 1014276, 1014283, 1014290, 1014297, 1014304 });
            await FlowCheck(accelerator, FlowKernel15, nameof(FlowKernel15), new[] { 1015138, 1015145, 1015152, 1015159, 1015166, 1015173, 1015180 });
            await FlowCheck(accelerator, FlowKernel16, nameof(FlowKernel16), new[] { 1016147, 1016154, 1016161, 1016168, 1016175, 1016182, 1016189, 1016196 });
        });

        [TestMethod]
        public async Task RandomControlFlow_17_24() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel17, nameof(FlowKernel17), new[] { 1017156, 1017163, 1017170, 1017177, 1017184, 1017191, 1017198, 1017205, 1017212, 1017219, 1017226, 1017233, 1017240, 1017247 });
            await FlowCheck(accelerator, FlowKernel18, nameof(FlowKernel18), new[] { 1018165, 1018172, 1018179, 1018186, 1018193, 1018200, 1018207, 1018214, 1018221, 1018228, 1018235, 1018242 });
            await FlowCheck(accelerator, FlowKernel19, nameof(FlowKernel19), new[] { 1019174, 1019181, 1019188, 1019195, 1019202, 1019209 });
            await FlowCheck(accelerator, FlowKernel20, nameof(FlowKernel20), new[] { 1020183, 1020190, 1020197, 1020204, 1020211, 1020218, 1020225 });
            await FlowCheck(accelerator, FlowKernel21, nameof(FlowKernel21), new[] { 1021192, 1021199, 1021206, 1021213, 1021220, 1021227 });
            await FlowCheck(accelerator, FlowKernel22, nameof(FlowKernel22), new[] { 1022201, 1022208, 1022215, 1022222, 1022229, 1022236, 1022243, 1022250, 1022257, 1022264, 1022271 });
            await FlowCheck(accelerator, FlowKernel23, nameof(FlowKernel23), new[] { 1023210, 1023217, 1023224, 1023231, 1023238, 1023245, 1023252, 1023259 });
            await FlowCheck(accelerator, FlowKernel24, nameof(FlowKernel24), new[] { 1024219, 1024226, 1024233, 1024240, 1024247, 1024254, 1024261, 1024268, 1024275 });
        });

        [TestMethod]
        public async Task RandomControlFlow_25_32() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel25, nameof(FlowKernel25), new[] { 1025228, 1025235, 1025242, 1025249, 1025256, 1025263, 1025270, 1025277, 1025284, 1025291, 1025298, 1025305, 1025312, 1025319, 1025326, 1025333, 1025340 });
            await FlowCheck(accelerator, FlowKernel26, nameof(FlowKernel26), new[] { 1026237, 1026244, 1026251, 1026258, 1026265, 1026272, 1026279, 1026286, 1026293, 1026300, 1026307, 1026314, 1026321, 1026328, 1026335, 1026342, 1026349, 1026356, 1026363, 1026370, 1026377, 1026384, 1026391, 1026398, 1026405, 1026412, 1026419, 1026426, 1026433, 1026440 });
            await FlowCheck(accelerator, FlowKernel27, nameof(FlowKernel27), new[] { 1027246, 1027253, 1027260, 1027267, 1027274, 1027281, 1027288, 1027295, 1027302 });
            await FlowCheck(accelerator, FlowKernel28, nameof(FlowKernel28), new[] { 1028255, 1028262, 1028269, 1028276, 1028283, 1028290 });
            await FlowCheck(accelerator, FlowKernel29, nameof(FlowKernel29), new[] { 1029264, 1029271, 1029278, 1029285, 1029292, 1029299, 1029306, 1029313, 1029320, 1029327, 1029334, 1029341, 1029348, 1029355, 1029362, 1029369, 1029376, 1029383, 1029390, 1029397, 1029404, 1029411, 1029418, 1029425, 1029432, 1029439, 1029446, 1029453, 1029460, 1029467, 1029474, 1029481, 1029488, 1029495, 1029502, 1029509, 1029516 });
            await FlowCheck(accelerator, FlowKernel30, nameof(FlowKernel30), new[] { 1030273, 1030280, 1030287, 1030294, 1030301, 1030308, 1030315, 1030322, 1030329, 1030336, 1030343, 1030350, 1030357, 1030364, 1030371, 1030378, 1030385, 1030392, 1030399, 1030406, 1030413, 1030420 });
            await FlowCheck(accelerator, FlowKernel31, nameof(FlowKernel31), new[] { 1031282, 1031289, 1031296, 1031303, 1031310, 1031317 });
            await FlowCheck(accelerator, FlowKernel32, nameof(FlowKernel32), new[] { 1032291, 1032298, 1032305, 1032312, 1032319, 1032326 });
        });

        [TestMethod]
        public async Task RandomControlFlow_33_40() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel33, nameof(FlowKernel33), new[] { 1033300, 1033307, 1033314, 1033321, 1033328, 1033335, 1033342, 1033349, 1033356, 1033363, 1033370, 1033377, 1033384, 1033391, 1033398, 1033405, 1033412, 1033419, 1033426, 1033433, 1033440, 1033447, 1033454, 1033461, 1033468 });
            await FlowCheck(accelerator, FlowKernel34, nameof(FlowKernel34), new[] { 1034309, 1034316, 1034323, 1034330, 1034337, 1034344, 1034351, 1034358, 1034365, 1034372, 1034379, 1034386, 1034393, 1034400, 1034407, 1034414 });
            await FlowCheck(accelerator, FlowKernel35, nameof(FlowKernel35), new[] { 1035318, 1035325, 1035332, 1035339, 1035346, 1035353, 1035360, 1035367 });
            await FlowCheck(accelerator, FlowKernel36, nameof(FlowKernel36), new[] { 1036327, 1036334, 1036341, 1036348, 1036355, 1036362, 1036369, 1036376 });
            await FlowCheck(accelerator, FlowKernel37, nameof(FlowKernel37), new[] { 1037336, 1037343, 1037350, 1037357, 1037364, 1037371, 1037378, 1037385, 1037392, 1037399, 1037406, 1037413 });
            await FlowCheck(accelerator, FlowKernel38, nameof(FlowKernel38), new[] { 1038345, 1038352, 1038359, 1038366, 1038373, 1038380, 1038387, 1038394, 1038401, 1038408, 1038415, 1038422, 1038429, 1038436, 1038443, 1038450 });
            await FlowCheck(accelerator, FlowKernel39, nameof(FlowKernel39), new[] { 1039354, 1039361, 1039368, 1039375, 1039382, 1039389, 1039396 });
            await FlowCheck(accelerator, FlowKernel40, nameof(FlowKernel40), new[] { 1040363, 1040370, 1040377, 1040384, 1040391, 1040398, 1040405, 1040412, 1040419 });
        });

        [TestMethod]
        public async Task RandomControlFlow_41_48() => await RunTest(async accelerator =>
        {
            await FlowCheck(accelerator, FlowKernel41, nameof(FlowKernel41), new[] { 1041372, 1041379, 1041386, 1041393, 1041400, 1041407, 1041414, 1041421, 1041428, 1041435, 1041442, 1041449, 1041456, 1041463, 1041470, 1041477, 1041484, 1041491, 1041498 });
            await FlowCheck(accelerator, FlowKernel42, nameof(FlowKernel42), new[] { 1042381, 1042388, 1042395, 1042402, 1042409, 1042416, 1042423, 1042430, 1042437, 1042444, 1042451, 1042458, 1042465, 1042472, 1042479, 1042486, 1042493, 1042500, 1042507, 1042514, 1042521, 1042528, 1042535 });
            await FlowCheck(accelerator, FlowKernel43, nameof(FlowKernel43), new[] { 1043390, 1043397, 1043404, 1043411, 1043418, 1043425 });
            await FlowCheck(accelerator, FlowKernel44, nameof(FlowKernel44), new[] { 1044399, 1044406, 1044413, 1044420, 1044427, 1044434, 1044441, 1044448, 1044455 });
            await FlowCheck(accelerator, FlowKernel45, nameof(FlowKernel45), new[] { 1045408, 1045415, 1045422, 1045429, 1045436, 1045443, 1045450, 1045457, 1045464, 1045471, 1045478 });
            await FlowCheck(accelerator, FlowKernel46, nameof(FlowKernel46), new[] { 1046417, 1046424, 1046431, 1046438, 1046445, 1046452, 1046459, 1046466 });
            await FlowCheck(accelerator, FlowKernel47, nameof(FlowKernel47), new[] { 1047426, 1047433, 1047440, 1047447, 1047454, 1047461, 1047468, 1047475 });
            await FlowCheck(accelerator, FlowKernel48, nameof(FlowKernel48), new[] { 1048435, 1048442, 1048449, 1048456, 1048463, 1048470, 1048477, 1048484 });
        });

        [TestMethod]
        public async Task RandomControlFlow_BehindABarrier_1_8() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel1, FlowKernel1, nameof(FlowKernel1));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel2, FlowKernel2, nameof(FlowKernel2));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel3, FlowKernel3, nameof(FlowKernel3));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel4, FlowKernel4, nameof(FlowKernel4));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel5, FlowKernel5, nameof(FlowKernel5));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel6, FlowKernel6, nameof(FlowKernel6));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel7, FlowKernel7, nameof(FlowKernel7));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel8, FlowKernel8, nameof(FlowKernel8));
        });

        [TestMethod]
        public async Task RandomControlFlow_BehindABarrier_9_16() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel9, FlowKernel9, nameof(FlowKernel9));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel10, FlowKernel10, nameof(FlowKernel10));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel11, FlowKernel11, nameof(FlowKernel11));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel12, FlowKernel12, nameof(FlowKernel12));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel13, FlowKernel13, nameof(FlowKernel13));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel14, FlowKernel14, nameof(FlowKernel14));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel15, FlowKernel15, nameof(FlowKernel15));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel16, FlowKernel16, nameof(FlowKernel16));
        });

        [TestMethod]
        public async Task RandomControlFlow_BehindABarrier_17_24() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel17, FlowKernel17, nameof(FlowKernel17));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel18, FlowKernel18, nameof(FlowKernel18));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel19, FlowKernel19, nameof(FlowKernel19));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel20, FlowKernel20, nameof(FlowKernel20));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel21, FlowKernel21, nameof(FlowKernel21));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel22, FlowKernel22, nameof(FlowKernel22));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel23, FlowKernel23, nameof(FlowKernel23));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel24, FlowKernel24, nameof(FlowKernel24));
        });

        [TestMethod]
        public async Task RandomControlFlow_BehindABarrier_25_32() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel25, FlowKernel25, nameof(FlowKernel25));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel26, FlowKernel26, nameof(FlowKernel26));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel27, FlowKernel27, nameof(FlowKernel27));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel28, FlowKernel28, nameof(FlowKernel28));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel29, FlowKernel29, nameof(FlowKernel29));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel30, FlowKernel30, nameof(FlowKernel30));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel31, FlowKernel31, nameof(FlowKernel31));
            await FlowCheckBehindABarrier(accelerator, FlowBarrierKernel32, FlowKernel32, nameof(FlowKernel32));
        });
    }
}
