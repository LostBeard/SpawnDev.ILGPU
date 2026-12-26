kernel void Kernel_FlowKernel44(global int *d, global int *o)
{
    int i = get_global_id(0);
{
                int a = d[i & 255], b = d[(i * 7 + 44) & 255], c = i;
                int fuel = 12;
            L0: ;
                c = (c ^ 1044399) + a;
                a += d[(c + 45) & 255] >> 3;
                if ((d[(c + 98) & 255] < 0 || ((b & 16) != 0 && ((b ^ b) & 5) != 0))) goto L1;
                if (--fuel > 0 && (a & 3) == 1) goto L0;
            L1: ;
                c = (c ^ 1044406) + b;
                b ^= c << 1;
                if ((d[(b + 58) & 255] < 0 || (c & 3) == 2)) goto L5;
                if ((c & 3) == 2) goto L7;
                if (--fuel > 0 && ((c > a && d[(a + 37) & 255] < 0) && (d[(a + 67) & 255] < 0 && (a & 1) != 0))) goto L1;
            L2: ;
                b = (b ^ 1044413) + a;
                a = a * 5 - b;
                if (((d[(a + 50) & 255] < 0 || d[(b + 35) & 255] < 0) || (c > a && (b & 16) != 0))) goto L5;
                if (--fuel > 0 && d[(b + 81) & 255] < 0) goto L2;
                b = (b ^ 1044420) + c;
                c += d[(b + 56) & 255] >> 3;
                if (((a & 3) == 1 && ((b & 7) < 6 || ((c ^ a) & 5) != 0))) goto L4;
                if ((a & 7) < 1) goto L8;
                if (--fuel > 0 && (a & 4) != 0) goto L2;
            L4: ;
                b = (b ^ 1044427) + c;
                c += d[(b + 197) & 255] >> 3;
                if (b > b) goto L5;
                if (--fuel > 0 && (d[(c + 61) & 255] < 0 && (((b ^ a) & 5) != 0 || (a & 7) < 5))) goto L1;
            L5: ;
                b = (b ^ 1044434) + c;
                c += d[(b + 113) & 255] >> 3;
                if (d[(b + 7) & 255] < 0) goto L6;
                if (--fuel > 0 && ((a ^ b) & 5) != 0) goto L0;
            L6: ;
                c = (c ^ 1044441) + a;
                a += d[(c + 91) & 255] >> 3;
                if (((a & 2) != 0 || ((a & 3) == 0 && c > a))) goto L7;
                if ((a & 7) < 1) goto L7;
                if (--fuel > 0 && ((a > c && b > a) || (b > a || d[(b + 59) & 255] < 0))) goto L4;
            L7: ;
                c = (c ^ 1044448) + b;
                b = b * 3 - c;
                if ((b & 7) < 5) goto L8;
                if ((((b & 3) == 1 && (c & 7) < 4) && a > b)) goto L8;
                if (--fuel > 0 && ((c ^ c) & 5) != 0) goto L4;
            L8: ;
                a = (a ^ 1044455) + c;
                c ^= a << 1;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }
}
