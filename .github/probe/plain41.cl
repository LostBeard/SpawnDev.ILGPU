kernel void Kernel_FlowKernel41(global int *d, global int *o)
{
    int i = get_global_id(0);
{
                int a = d[i & 255], b = d[(i * 7 + 41) & 255], c = i;
                int fuel = 12;
            L0: ;
                b = (b ^ 1041372) + a;
                a ^= b << 1;
                if (d[(a + 19) & 255] < 0) goto L4;
                if (--fuel > 0 && (((c ^ a) & 5) != 0 && ((b & 3) == 3 && (a & 7) < 1))) goto L0;
            L1: ;
                a = (a ^ 1041379) + b;
                b = b * 5 - a;
                for (int n0 = (b & 3) + 1; n0 > 0; n0--)
                {
                L5: ;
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
                    L10: ;
                        a = (a ^ 1041414) + c;
                        c ^= a << 1;
                        if ((c & 3) == 1) goto L3;
                    }
                    if (((a & 3) == 2 || (((b ^ a) & 5) != 0 || c > b))) break;
                    if (((((a ^ a) & 5) != 0 && (a & 7) < 6) || b > b)) goto L2;
                    if (--fuel > 0 && ((c & 7) < 5 && ((c ^ a) & 5) != 0)) goto L5;
                L6: ;
                    b = (b ^ 1041421) + c;
                    c += d[(b + 73) & 255] >> 3;
                    if (((c ^ c) & 5) != 0) continue;
                }
                if (((b > c && (c & 3) == 3) || d[(a + 11) & 255] < 0)) goto L2;
                if (d[(b + 79) & 255] < 0) goto L3;
                if (--fuel > 0 && ((c ^ b) & 5) != 0) goto L0;
            L2: ;
                c = (c ^ 1041428) + a;
                a = a * 7 - c;
                int n2 = (b & 3) + 1;
                while (true)
                {
                    if (--n2 < 0) break;
                L11: ;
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
                L12: ;
                    c = (c ^ 1041463) + a;
                    a = a * 5 - c;
                    if (c > a) goto L13;
                    if (--fuel > 0 && ((a & 3) == 1 && ((a & 7) < 5 && (c & 7) < 2))) goto L11;
                L13: ;
                    c = (c ^ 1041470) + a;
                    a = a * 5 - c;
                    int n4 = (b & 3) + 1;
                    while (true)
                    {
                        if (--n4 < 0) break;
                    L17: ;
                        a = (a ^ 1041477) + b;
                        b += d[(a + 70) & 255] >> 3;
                        if ((((a & 16) != 0 || (b & 32) != 0) || ((c & 2) != 0 && (a & 7) < 5))) goto L18;
                        if (--fuel > 0 && ((((c ^ c) & 5) != 0 || (c & 7) < 1) || (b & 1) != 0)) goto L17;
                    L18: ;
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
            L3: ;
                b = (b ^ 1041491) + a;
                a ^= b << 1;
                if ((b & 7) < 6) goto L4;
                if (((b ^ c) & 5) != 0) goto L4;
                if (--fuel > 0 && (((b & 8) != 0 || d[(a + 16) & 255] < 0) && a > b)) goto L1;
            L4: ;
                b = (b ^ 1041498) + a;
                a += d[(b + 170) & 255] >> 3;
                if (--fuel > 0 && ((d[(b + 36) & 255] < 0 && c > a) || (b > a && (b & 3) == 1))) goto L2;
                o[i] = a ^ (b * 31) ^ (c * 17);
        }
}
