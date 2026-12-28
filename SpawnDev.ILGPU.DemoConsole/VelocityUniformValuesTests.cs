using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// Values that are the same in every lane are computed once in Velocity's vectorized code (VelocityLaneShapes). One kernel for each way in which a value looks the same
/// and is not, and for each operation that has a scalar form. The plain CPU backend, which runs thread by thread, gives the expected values.
/// </summary>
public class VelocityUniformValuesTests
{
    const int Threads = 203;   // the last warp has lanes without a thread at every width

    delegate void Kernel(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m);

    #region Which argument a lane gets

    // both arguments of the phi are uniform, the branch is not
    static void ChosenByLane(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int x = a[m];
        if (i % 3 == 0) x = a[n] + 1;
        else if (i % 5 == 0) x = n;
        o[i] = x * 3L + b[x & 31];
    }

    // the same with a branch all lanes take, within one they do not: the first lane is not active
    static void ChosenByAll(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = -1;
        if (i % 7 > 2)
        {
            int x = a[m];
            if (n > 3) x += a[n]; else x -= a[1];
            for (int k = 0; k < n; k++) x += a[k] * k;
            r = x + b[x & 31];
        }
        o[i] = r;
    }

    // an arm no lane takes: its address points nowhere
    static void ArmWithoutLanes(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = i;
        if (n > 1000) r += a[n * 100000000L] + b[n * 100000000L];
        if (i > 100000) r += a[m * 300000000L];
        if (i > 100000)
            for (int k = 0; k < n; k++) r += b[(k + 1) * 300000000L];
        o[i] = r;
    }

    #endregion

    #region Loops

    // lanes leave in different iterations, and the counter is used after the loop
    static void CounterAfterLoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int k = 0;
        while (k < 40)
        {
            if (k * 3 > i % 50) break;
            k++;
        }
        o[i] = k * 1000L + a[k & 31];
    }

    // the way out of the loop leads straight to a place that others reach without it: lanes come there after different numbers of steps
    static void SteppedOrNot(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int k = m;
        if (n > 3)
        {
            do k++;
            while (k * 3 < i % 50);
        }
        o[i] = k * 1000L + a[k & 31];
    }

    // a loop of one block that lanes leave at different times, in a loop
    static void SteppedAgain(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0;
        int x = 1;
        for (int row = 0; row < n; row++)
        {
            int k = row;
            do { x = x * 3 + k; s += x ^ b[k & 31]; k++; }
            while (k * 5 < i % 41);
            s = s * 7 + k;
        }
        o[i] = s + x;
    }

    // two ways out, each with its own value
    static void TwoExits(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int found = -1;
        for (int k = 0; k < n; k++)
        {
            if (a[k] % 11 == i % 11) { found = k; break; }
            if (k == m) { found = 100 + k; break; }
        }
        o[i] = found;
    }

    static void ContinueByLane(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0;
        int steps = 0;
        for (int k = 0; k < n; k++)
        {
            if ((i + k) % 3 == 0) continue;
            steps += k;
            if ((i & k) == 1) continue;
            s += a[k] * (long)steps;
        }
        o[i] = s + steps;
    }

    // lanes leave the inner loop for the next iteration of the outer one, or both loops
    static void LeavesTwoLoops(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0;
        int row = 0, column = 0;
        for (row = 0; row < n; row++)
        {
            for (column = 0; column < n; column++)
            {
                if (row * column == i % 37 + 1) goto done;
                if (column > row + (i & 1)) break;
                s += a[column] ^ row;
            }
            s += column * 5;
        }
    done:
        o[i] = s * 10000 + row * 100 + column;
    }

    // the number of steps differs from lane to lane, what a step does is the same
    static void StepsByLane(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0;
        int x = 1;
        for (int k = 0; k < i % 9; k++)
        {
            x = x * 5 + a[k];
            s ^= x + b[k];
        }
        o[i] = s + x;
    }

    static void NestedUniformLoops(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0;
        for (int block = 0; block < n; block++)
        {
            int sum = 0;
            for (int k = 0; k < 4; k++)
            {
                int word = a[(block * 4 + k) & 31];
                for (int j = 0; j < 4; j++)
                    sum += (word >> (j * 8) & 0xFF) * (i + j);
            }
            s += sum * b[block];
        }
        o[i] = s;
    }

    // values that change places on the loop's edge: a varying one takes the old value of a uniform one
    static void Swapped(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int x = 1, y = m, z = i;
        long u = 3, v = n;
        for (int k = 0; k < n; k++)
        {
            int old = x;
            x = y;
            y = old + a[k];
            z = (z & 1) == 0 ? old : z >> 1;
            long w = u;
            u = v;
            v = w * 3 + 1;
        }
        o[i] = x + y * 3L + z * 7L + u * 11 + v * 13;
    }

    // an atomic gives every lane another value, although all lanes add the same to the same place
    static void OldValues(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int old = Atomic.Add(ref a[40], 1);
        Atomic.Add(ref o[old], old + 1L);
    }

    #endregion

    #region Memory of a thread, functions

    static void OwnArray(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var own = LocalMemory.Allocate1D<int>(8);
        for (int k = 0; k < 8; k++) own[k] = i * k + a[k];
        own[m & 7] += 5;
        long s = own[n & 7];
        for (int k = 0; k < 8; k++) s = s * 3 + own[k];
        o[i] = s;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Called(int x, int count, ArrayView<int> a)
    {
        int s = 0;
        for (int k = 0; k < count; k++)
        {
            if (k == x) return s - 1;
            s += a[k] + 2;
        }
        return s;
    }

    static void FunctionCalls(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m) =>
        o[i] = Called(m, n, a) * 1000L + Called(i % 13, i % 17, a);

    #endregion

    #region Operations

    static void Operations32(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long h = i;
        for (int k = 0; k < 31; k++)
        {
            int x = a[k], y = a[k + 1];
            uint ux = (uint)x, uy = (uint)y;
            h = h * 31 + (x + y);
            h = h * 31 + (x - y);
            h = h * 31 + (x * y);
            h = h * 31 + (x & y);
            h = h * 31 + (x | y);
            h = h * 31 + (x ^ y);
            h = h * 31 + (x << y);
            h = h * 31 + (x >> y);
            h = h * 31 + (ux >> y);
            h = h * 31 + -x;
            h = h * 31 + ~x;
            h = h * 31 + Math.Min(x, y);
            h = h * 31 + Math.Max(x, y);
            h = h * 31 + Math.Min(ux, uy);
            h = h * 31 + Math.Max(ux, uy);
            h = h * 31 + (long)x;
            h = h * 31 + (long)ux;
            h = h * 31 + x / (y | 1);
            h = h * 31 + x % (y | 1);
            h = h * 31 + ux / (uy | 1);
            h = h * 31 + Math.Abs(x >> 1);
            h = h * 31 + (short)x + (byte)y;
            h = h * 31 + (long)((float)x * 0.5f);
            if (x == y) h += 1;
            if (x != y) h += 2;
            if (x < y) h += 4;
            if (x <= y) h += 8;
            if (x > y) h += 16;
            if (x >= y) h += 32;
            if (ux < uy) h += 64;
            if (ux <= uy) h += 128;
            if (ux > uy) h += 256;
            if (ux >= uy) h += 512;
            if (x < y && ux > uy || x == n) h += 1024;
            bool less = x < y;
            h += less ? i : -i;
        }
        o[i] = h;
    }

    static void Operations64(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long h = i;
        for (int k = 0; k < 31; k++)
        {
            long x = b[k], y = b[k + 1];
            ulong ux = (ulong)x, uy = (ulong)y;
            int count = a[k];
            h = h * 31 + (x + y);
            h = h * 31 + (x - y);
            h = h * 31 + (x * y);
            h = h * 31 + (x & y);
            h = h * 31 + (x | y);
            h = h * 31 + (x ^ y);
            h = h * 31 + (x << count);
            h = h * 31 + (x >> count);
            h = h * 31 + (long)(ux >> count);
            h = h * 31 + -x;
            h = h * 31 + ~x;
            h = h * 31 + Math.Min(x, y);
            h = h * 31 + Math.Max(x, y);
            h = h * 31 + (long)Math.Min(ux, uy);
            h = h * 31 + (long)Math.Max(ux, uy);
            h = h * 31 + (int)x;
            h = h * 31 + (uint)y;
            h = h * 31 + x / (y | 1);
            if (x == y) h += 1;
            if (x != y) h += 2;
            if (x < y) h += 4;
            if (x <= y) h += 8;
            if (x > y) h += 16;
            if (x >= y) h += 32;
            if (ux < uy) h += 64;
            if (ux <= uy) h += 128;
            if (ux > uy) h += 256;
            if (ux >= uy) h += 512;
        }
        o[i] = h;
    }

    struct Fields { public int A; public long B; public byte C; public short D; }

    // every type of memory, from one address for all lanes
    static void Loads(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = b.Cast<byte>();
        var signed = b.Cast<sbyte>();
        var shorts = b.Cast<short>();
        var words = b.Cast<ushort>();
        var halves = b.Cast<ILGPU.Half>();
        var brains = b.Cast<BFloat16>();
        var floats = b.Cast<float>();
        var doubles = b.Cast<double>();
        var structs = b.Cast<Fields>();
        long h = i;
        for (int k = 0; k < 24; k++)
        {
            h = h * 31 + bytes[k] + signed[k] * 3 + shorts[k] * 5 + words[k] * 7;
            h = h * 31 + (halves[k] > (ILGPU.Half)1 ? 1 : 2) + (brains[k] > (BFloat16)0f ? 4 : 8);
            h = h * 31 + (floats[k] > 0f ? 1 : 2) + (doubles[k] < 0.0 ? 4 : 8);
            h = h * 31 + Interop.FloatAsInt(floats[k]) + (long)Interop.FloatAsInt(doubles[k]);
        }
        for (int k = 0; k < 4; k++)
        {
            var s = structs[k];
            h = h * 31 + s.A + s.B * 3 + s.C * 5 + s.D * 7 + structs[k].B;
        }
        o[i] = h;
    }

    #endregion

    #region Groups

    static void GroupKernel(ArrayView<int> a, ArrayView<long> o, int n, int zero)
    {
        var shared = SharedMemory.Allocate1D<int>(64);
        int row = Grid.IdxX, lane = Group.IdxX;
        shared[lane] = a[lane & 31] + row;
        Group.Barrier();
        long s = 0;
        for (int k = 0; k < Group.Dimension.X; k++) s = s * 3 + shared[k];
        Group.Barrier();
        // a loop without an iteration, with a barrier in it, inside an arm only one thread takes: a warp without lanes there must not come to the barrier
        if (lane == zero)
        {
            for (int k = n; k < 5; k++)
            {
                shared[lane] += k;
                Group.Barrier();
            }
        }
        if (row % 3 == 1)
        {
            for (int k = 0; k < n % 4; k++)
            {
                shared[(lane + k) % Group.Dimension.X] = k + lane;
                Group.Barrier();
                s += shared[0] * (k + 1);
                Group.Barrier();
            }
        }
        o[row * Group.Dimension.X + lane] = s + row * Grid.Dimension.X;
    }

    #endregion

    #region Loop values without a merge

    // The phis of a loop header are assigned as a whole, also for the lanes that are not in the loop (VelocityCodeGenerator.IsDeadInOtherLanes)

    // lanes leave from the block that turns back: the others' new values must not reach them
    static void LeaveFromTheLatch(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = i; int k = 0;
        do { s = s * 3 + a[(i + k) & 63]; k++; } while (k < i % 11);
        o[i] = s * 31 + k;
    }

    // the same with values that change places, and the old ones used behind the loop
    static void SwappedAtTheLatch(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long x = i, y = -7, before = 0; int k = 0;
        do { before = x; long t = x + k; x = y; y = t; k++; } while (k <= (i * 7) % 9);
        o[i] = x * 1000003 + y * 31 + before;
    }

    // some lanes come to the loop over one edge and some over another
    static void TwoWaysIntoTheLoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s; int k;
        if (i % 3 == 0) { s = 1000 + i; k = 1; goto test; }
        if (i % 3 == 1) { s = b[i & 31]; k = 0; goto test; }
        s = -5; k = 2;
    test:
        if (k < n + i % 4) { s = s * 5 + a[k & 63]; k++; goto test; }
        o[i] = s + k;
    }

    // a loop that other lanes enter in each turn of the outer one: the ones that stay outside keep what they had
    static void EnteredInTurns(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = -i, last = 0;
        for (int k = 0; k < n; k++)
        {
            if ((i + k) % 3 != 0) continue;
            s = k;
            for (int j = 0; j < i % 5 + 1; j++) s = s * 7 + a[(j + k) & 63];
            last = last * 3 + s;
        }
        o[i] = s ^ last;
    }

    // all lanes leave the inner loop together, and not the outer one
    static void InnerTogetherOuterNot(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 1, last = 0;
        for (int k = 0; k < i % 6; k++)
        {
            last = 0;
            for (int j = 0; j < n; j++) { s += a[j] * (long)(k + 1); last += s ^ i; }
        }
        o[i] = s * 31 + last;
    }

    // left from the middle, with the values of that turn
    static void LeftFromTheMiddle(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long s = 0, t = i; int k = 0;
        for (; k < 40; k++)
        {
            s += a[k & 63];
            if ((s & 7) == i % 8) break;
            t = t * 3 + s;
            if (k > i % 13) { t = -t; break; }
        }
        o[i] = s * 17 + t * 31 + k;
    }

    // addresses that point nowhere: a turn without lanes must not read them. Inner loops no lane enters, behind branches the lanes take and leave
    static void LoopsWithoutLanes(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = i;
        for (int k = 0; k < n; k++)
        {
            if (i > 100000)
                for (int j = 0; j < n; j++) r += a[(j + 1) * 300000000L] + b[(k + 1) * 300000000L];
            r += a[k];
            if (i % 2 == 0 && i % 4 == 1)
            {
                r += b[(k + 1) * 400000000L];
                for (int j = 0; j < 3; j++) { r += a[(j + 1) * 500000000L]; if (r == 12345) break; }
                r += b[(k + 1) * 600000000L];
            }
            r = r * 3 + b[k & 31];
        }
        o[i] = r;
    }

    // the last turns have no lanes left behind the middle of the loop, and the loop has two ways out
    static void TwoWaysOut(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = 0;
        for (int k = 0; ; k++)
        {
            if (k >= 5 + i % 3) { r += a[k & 63]; break; }
            r += k < 7 ? a[k] : a[k * 300000000L];
            if (k >= 2 + i % 4) { r -= b[k & 31]; break; }
            r = r * 3 + (k < 5 ? b[k] : b[k * 300000000L]);
        }
        o[i] = r;
    }

    // the lanes of one arm leave together, the others stay in the loop
    static void LeftFromAnArm(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = i;
        for (int k = 0; k < 12; k++)
        {
            if (i % 3 == 0)
            {
                r = r * 7 + b[k];
                if (a[k] == a[m]) break;
                r ^= a[k + 1];
            }
            else r += b[k + 2];
            r = r * 3 + a[k];
        }
        o[i] = r;
    }

    // the loop behind a loop, inside a loop that lanes leave at different times
    static void LoopAfterLoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = i;
        for (int k = 0; k < i % 7; k++)
        {
            for (int j = 0; j < n; j++) r += a[j] ^ k;
            r = r * 5 + a[k < 6 ? k : 100000000];
            for (int j = 0; j < i % 3; j++) r = r * 3 + b[j < 2 ? j : 100000000];
            r += b[k < 6 ? k : 100000000];
        }
        o[i] = r;
    }

    // bytes and shorts all lanes read: widened with and without sign, to 32 and 64 bits, to float, compared, and chosen by lane
    static void NarrowLoads(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = a.Cast<byte>(); var signedBytes = a.Cast<sbyte>(); var words = a.Cast<ushort>(); var signedWords = a.Cast<short>();
        long r = i;
        for (int k = 0; k < n + 3; k++)
        {
            byte p = bytes[k * 5 + m]; sbyte q = signedBytes[k * 7 + m]; ushort s = words[k * 3 + m]; short t = signedWords[k * 3 + m + 1];
            r = r * 3 + (p << 9) + q; r ^= (uint)s << 16; r = r * 5 + t;
            r += (long)q * i + (long)(ulong)p; r ^= (long)(ulong)t; r -= (long)(uint)q >> 3;
            if (s > 40000) r += 7;
            if (t < i) r ^= 21;
            r += (long)((float)q * 4f) + (long)((float)s * 2f);
            short chosen = t; if (i % 3 == 0) chosen = signedWords[k]; else if (i % 3 == 1) chosen = (short)(chosen + s);
            r = r * 7 + chosen + (byte)(q + p);
        }
        if (i > 100000) r += words[(m + 1) * 700000000L];
        o[i] = r;
    }

    // what follows each other in memory, of every size, read and written by all lanes and by some; the last warp is not full
    static void Neighbours(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = a.Cast<byte>(); var shorts = b.Cast<short>(); var signed = b.Cast<sbyte>(); var ints = b.Cast<int>(); var halves = b.Cast<BFloat16>();
        long r = bytes[i + n] + 1000L * shorts[i + m] + signed[n + i] * 5000000L + signed.SubView(m, 230)[i];
        if (i < 100) r += ints[i + n] ^ (long)ints[(long)(int)i + 1];
        if (i < 50) r ^= b[i + m] + a[i];
        if (i >= 3) r += bytes[i - 3] + shorts[(long)(uint)(i - 3)];
        if (i % 3 != 1) { r = r * 3 + bytes[i]; if (i < 60) r ^= b[i]; }
        for (int k = 0; k < n; k++)
        {
            r = r * 3 + bytes[i + k] - shorts[k + i];
            if (i % 5 == k) r += signed[i + 2 * k + 1];
            if (i < 40 && i > k) r ^= b[i - k] + a[i + k];
        }
        o[i] = r + (Interop.FloatAsInt((float)halves[i + m]) >> 16);
    }

    // stores of every size: two in turns at the same place, some lanes only, and a reversed one that is no line
    static void NeighbourStores(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = o.Cast<byte>(); var shorts = o.Cast<short>(); var ints = o.Cast<int>();
        int v = a[i & 63] ^ i * 77;
        bytes[i] = (byte)v; bytes[i + 208] = (byte)(v >> 9); if (i % 3 == 0) bytes[i + 208] = (byte)(int)i;
        shorts[i + 208] = (short)(v >> 3); if (i > n) shorts[i + 208] = (short)(int)i;
        if ((v & 1) == 0) ints[i + 208] = v; else ints[i + 208] = -i;
        for (int k = 0; k < 3; k++) if (i < 60) o[i + 260] = b[i] + v + k;
        bytes[2000 - i] = (byte)(v >> 5);
    }

    // the lanes leave the loop in different turns: behind it their indices are no line any more
    static void NeighboursAfterLoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = a.Cast<byte>(); var shorts = b.Cast<short>();
        int at = i, last = 0, k = 0; long r = 0;
        do { at = i + k; last = k; r = r * 3 + bytes[at]; k++; } while (k < 2 + i % 6);
        r = r * 5 + bytes[at] + shorts[i + last] + shorts[at + 1];
        if (i % 2 == 0) at += 4;
        o[i] = r * 7 + shorts[at];
    }

    // an index that wraps around on its way, and the number of each lane beside the address
    static void NeighbourNumbers(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int far = i + (int.MaxValue - 100);
        long wide = far, sum = i + n;
        var bytes = a.Cast<byte>();
        o[i] = wide * 3 + sum * bytes[i + n] + (uint)(i - 7) + bytes[(far - (int.MaxValue - 100)) & 127] + (i + m) * (i - m);
    }

    // the rows of groups with one and with two dimensions: a warp can hold the end of a row and the start of the next
    static void GroupRows(ArrayView<int> a, ArrayView<long> o, int n, int m)
    {
        int x = Group.IdxX, w = Group.Dimension.X, first = Grid.IdxX * w;
        var bytes = a.Cast<byte>();
        long r = bytes[x + n] + 1000L * a[x + m];
        for (int k = 0; k < 3; k++) r = r * 3 + bytes[first + x + k];
        o[Group.IdxY * (Grid.Dimension.X * w) + first + x] = r;
        // (every row of the group writes the same number there)
        o[Group.Dimension.Y * (Grid.Dimension.X * w) + first + x] = r * 5;
    }

    // the coordinates of a thread index with two dimensions
    static void Plane(Index2D i, ArrayView<int> a, ArrayView<long> o, int width, int height)
    {
        var bytes = a.Cast<byte>();
        long r = bytes[i.X + 9] + 1000L * a[i.X + 3] + 77L * bytes[i.Y + i.X];
        o[i.Y * width + i.X] = r + i.X;
        if (i.Y == 2) o[width * height + i.X] = r - bytes[i.Y];
    }

    // elements of planes: read and written where the thread is, upside down, in a view of two dimensions, by some lanes, by the row alone, and the coordinates as numbers
    static void PlaneElements(Index2D i, ArrayView<int> p, ArrayView2D<long, Stride2D.DenseX> plane, ArrayView<long> o, int width, int height)
    {
        int at = i.Y * width + i.X, turned = (height - 1 - i.Y) * width + i.X;
        plane[i] = p[at] * 3L + i.Y;
        o[turned] = p[i.Y] + 10L * p[turned] + i.Y * 1000L;
        if ((i.X & 1) == 0) o[width * height + at] = p[at] - 7L * p[i.Y * width] + i.X;
        long sum = 0;
        for (int k = 0; k < 3; k++) sum = sum * 5 + p[(i.Y * width + i.X + k * width) % (width * height)] + p[(i.Y << 1) >> 1];
        o[2 * width * height + at] = sum;
        // a column of the turned plane: neighbours are not neighbours there
        o[3 * width * height + i.X * height + i.Y] = at;
    }

    static void SpaceElements(Index3D i, ArrayView<int> p, ArrayView<long> o, int width, int height, int depth)
    {
        int at = (i.Z * height + i.Y) * width + i.X, size = width * height * depth;
        o[at] = p[at] * 5L + i.Z;
        o[size + (i.Y * depth + i.Z) * width + i.X] = p[i.Z * width + i.Y] + 3L * p[(i.Z * height + (height - 1 - i.Y)) * width + i.X];
        if (i.Z == 1) o[2 * size + at] = i.X + 10L * i.Y;
    }

    // elements at an index plus or minus constants, near and far, of all lanes and of neighbours, in the loop and behind it
    static void IndexAndConstant(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = a.Cast<byte>(); var shorts = b.Cast<short>();
        long r = 0; int last = 0;
        for (int k = 4; k < 4 + n * 3; k += 3)
        {
            int next = k + 1;
            r = r * 3 + a[k] + 5L * a[next] - a[k + 2] + a[k - 4] * 7L + b[next + 1] + b[(long)k + 3];
            r = r * 5 + bytes[i + 2] + bytes[i - n + 14] + shorts[i + 5] * shorts[2 + i];
            r ^= bytes[(i + k) + 1] + 256L * bytes[(3 + k) + 9];
            last = next;
            if (last > 25) break;
        }
        // far apart, so other values take the locals in the meantime
        int at = a[7] & 15, at3 = at + 3;
        long x = at * 3L ^ r, y = x * 5 + n, z = y ^ x * 9, w = z * 7 - y;
        r += x * y + z * w + a[at3] + b[at3 + 2] * 3;
        int far = n + 3_000_000;
        r = r * 3 + a[last + 1] + a[far - 3_000_000] + a[far - 2_999_999] + a[(m - 1_000_000) + 1_000_002];
        o[i + 3] = r; o[i + 300] = r ^ i;
    }

    // the row and the column of a thread: rows that end within a warp, with it and long ones, elements of every size
    static void RowsAndColumns(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        var bytes = a.Cast<byte>(); var shorts = b.Cast<short>(); var ints = b.Cast<int>();
        int width = n == 12 ? 32 : n == 3 ? 13 : 203;
        int row = i / width, column = i % width, start = row * 3;
        long r = 0;
        for (int k = 0; k < 7; k++)
        {
            r = r * 3 + a[start + k] + 5L * a[row * 2 + k + 1] + b[k + row] + bytes[row * 7 + k] + shorts[(row << 2) + k];
            r = r * 5 + bytes[k + column] + a[(column & 31) + k] + shorts[column + 2 * k] + ints[row + k];
            if ((column + k) % 3 == 0) r ^= a[start + k + 2] - bytes[start - k + 9];
        }
        int back = i - row * width;                     // the column again
        r = r * 7 + bytes[back + m] + a[(40 - row) - (row + 1)] + bytes[(i - back) + 3 - row * width];
        o[i] = r;
        o[row * width + column + 203] = r ^ row;        // the thread's number again
        o[width == 13 ? 406 + (int)i : 406 + row] = width == 13 ? r : 9;
    }

    // rows that some lanes only read, or none: a row before the first one is outside, and no lane may read there
    static void RowsBefore(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        int width = n == 12 ? 16 : n == 3 ? 7 : 1;
        int t = i / width, c = i % width, w = 0; long r = 0;
        for (int j = 0; j < 4; j++)
        {
            int at = t - 3 + j;
            r = r * 3 + (at >= 0 ? a[(at * width + c) & 63] + b[at & 63] : -a[j]);
            if (at >= 0 && at < 9) r += a[at * 7 + j] * 5L;
            int far = at * 50_000_000;
            if (at > 1000) w += a[far];     // far outside: with a read by no lane the test would crash (the block has too little work to be jumped over)
            if (at >= 0 && at * width + c < 64) r -= b[at * width + c];
        }
        r += w;
        // quotients and remainders of negative numbers and of quotients, unsigned ones
        int low = i - 50, q = low / 9, p = low % 9;
        r = r * 5 + a[q + 7] + a[p + 11] + a[(t % 5) * 3 + Hundreds(t)] + a[(int)((uint)(int)i / 9u) + 2] + a[(int)((uint)(int)i % 9u) + 2];
        // one of the two rows ends within a warp of 4 or 8 lanes, the other one never does
        r = r * 3 + a[i / 16 + i / 13] + a[i / 13 * 2 + i / 16] + a[i % 16 + i / 13] + a[i % 13 + i / 16] + a[20 - i / 13] + a[20 - i / 16] + a[(i / 13 << 1) + 3];
        o[i] = r;
    }

    static int Hundreds(int t) => t / 100;

    // rows that change in a loop, and what is left of them behind it
    static void RowsInALoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        long r = 0; int last = 0;
        for (int width = 4; width < 4 + n * 2 + i % 3; width += 5)
        {
            int row = (i + width) / width, column = (i + width) % width;
            last = row;
            r = r * 3 + a[(row & 7) * 2] + a[column + 3];
            if (row < 20) r += a[row * 3 + 1] + b[row + column];
        }
        o[i] = r * 5 + (last < 60 ? a[last + 1] : 7) + last;
    }

    struct Pair { public long Sum; public int Turns; }

    // a structure as loop value
    static void StructureInALoop(Index1D i, ArrayView<int> a, ArrayView<long> b, ArrayView<long> o, int n, int m)
    {
        Pair p = default; p.Sum = i;
        while (p.Turns < i % 10) p = new Pair { Sum = p.Sum * 3 + a[p.Turns], Turns = p.Turns + 1 };
        o[i] = p.Sum * 31 + p.Turns;
    }

    #endregion

    static readonly (string Name, Kernel Kernel)[] Kernels =
    {
        (nameof(ChosenByLane), ChosenByLane),
        (nameof(ChosenByAll), ChosenByAll),
        (nameof(ArmWithoutLanes), ArmWithoutLanes),
        (nameof(CounterAfterLoop), CounterAfterLoop),
        (nameof(SteppedOrNot), SteppedOrNot),
        (nameof(SteppedAgain), SteppedAgain),
        (nameof(TwoExits), TwoExits),
        (nameof(ContinueByLane), ContinueByLane),
        (nameof(LeavesTwoLoops), LeavesTwoLoops),
        (nameof(StepsByLane), StepsByLane),
        (nameof(NestedUniformLoops), NestedUniformLoops),
        (nameof(Swapped), Swapped),
        (nameof(OldValues), OldValues),
        (nameof(OwnArray), OwnArray),
        (nameof(FunctionCalls), FunctionCalls),
        (nameof(Operations32), Operations32),
        (nameof(Operations64), Operations64),
        (nameof(Loads), Loads),
        (nameof(LeaveFromTheLatch), LeaveFromTheLatch),
        (nameof(SwappedAtTheLatch), SwappedAtTheLatch),
        (nameof(TwoWaysIntoTheLoop), TwoWaysIntoTheLoop),
        (nameof(EnteredInTurns), EnteredInTurns),
        (nameof(InnerTogetherOuterNot), InnerTogetherOuterNot),
        (nameof(LeftFromTheMiddle), LeftFromTheMiddle),
        (nameof(StructureInALoop), StructureInALoop),
        (nameof(LoopsWithoutLanes), LoopsWithoutLanes),
        (nameof(TwoWaysOut), TwoWaysOut),
        (nameof(LoopAfterLoop), LoopAfterLoop),
        (nameof(LeftFromAnArm), LeftFromAnArm),
        (nameof(NarrowLoads), NarrowLoads),
        (nameof(Neighbours), Neighbours),
        (nameof(NeighbourStores), NeighbourStores),
        (nameof(NeighboursAfterLoop), NeighboursAfterLoop),
        (nameof(NeighbourNumbers), NeighbourNumbers),
        (nameof(IndexAndConstant), IndexAndConstant),
        (nameof(RowsAndColumns), RowsAndColumns),
        (nameof(RowsBefore), RowsBefore),
        (nameof(RowsInALoop), RowsInALoop),
    };

    static (int[] A, long[] B) Input()
    {
        var random = new Random(4711);
        var a = new int[64];
        var b = new long[64];
        for (int k = 0; k < 64; k++)
        {
            a[k] = k % 3 == 0 ? random.Next(-40, 40) : random.Next(int.MinValue, int.MaxValue);
            b[k] = k % 4 == 0 ? random.Next(-9, 9) : random.NextInt64(long.MinValue, long.MaxValue);
        }
        a[5] = a[6] = int.MinValue;
        b[5] = b[6] = 12;
        a[40] = 0;
        return (a, b);
    }

    static async Task<string[]> Run(Accelerator accelerator, List<(string Name, long[] Output)> results)
    {
        var errors = new List<string>();
        var (a, b) = Input();
        foreach (var (name, kernel) in Kernels)
        {
            foreach (var (n, m) in new[] { (12, 7), (3, 2), (0, 0) })
            {
                using var bufferA = accelerator.Allocate1D(a);
                using var bufferB = accelerator.Allocate1D(b);
                using var output = accelerator.Allocate1D<long>(3 * Threads);
                output.MemSetToZero();
                try
                {
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int, int>(
                        ToAction(kernel))(Threads, bufferA.View, bufferB.View, output.View, n, m);
                    await accelerator.SynchronizeAsync();
                    results.Add(($"{name}({n}, {m})", await output.CopyToHostAsync<long>()));
                }
                catch (Exception e)
                {
                    errors.Add($"{name}({n}, {m}): {e.GetBaseException().GetType().Name}: {e.GetBaseException().Message}");
                    results.Add(($"{name}({n}, {m})", new long[3 * Threads]));
                }
            }
        }
        foreach (int size in new[] { 1, 3, 8, 13, 32 })
        {
            using var bufferA = accelerator.Allocate1D(a);
            using var output = accelerator.Allocate1D<long>(7 * size);
            output.MemSetToZero();
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<long>, int, int>(GroupKernel)((7, size), bufferA.View, output.View, 7, 0);
            await accelerator.SynchronizeAsync();
            results.Add(($"{nameof(GroupKernel)}, groups of {size}", await output.CopyToHostAsync<long>()));
        }
        foreach (var (x, y) in new[] { (1, 1), (5, 1), (8, 1), (20, 1), (32, 1), (8, 4), (4, 4), (3, 5), (16, 2), (12, 2), (5, 6) })
        {
            using var bufferA = accelerator.Allocate1D(a);
            using var output = accelerator.Allocate1D<long>(5 * x * (y + 1));
            output.MemSetToZero();
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<long>, int, int>(GroupRows)(new KernelConfig(new Index3D(5, 1, 1), new Index3D(x, y, 1)), bufferA.View, output.View, 7, 2);
            await accelerator.SynchronizeAsync();
            results.Add(($"{nameof(GroupRows)}, groups of {x} x {y}", await output.CopyToHostAsync<long>()));
        }
        foreach (var (x, y) in new[] { (37, 11), (8, 5), (3, 9), (16, 4), (1, 3) })
        {
            using var bufferA = accelerator.Allocate1D(a);
            using var output = accelerator.Allocate1D<long>(x * (y + 1));
            output.MemSetToZero();
            accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, ArrayView<long>, int, int>(Plane)(new Index2D(x, y), bufferA.View, output.View, x, y);
            await accelerator.SynchronizeAsync();
            results.Add(($"{nameof(Plane)} {x} x {y}", await output.CopyToHostAsync<long>()));
        }
        // (0: groups of the accelerator's choice)
        foreach (int group in new[] { 0, 5, 8 })
        {
            foreach (var (x, y) in new[] { (37, 11), (8, 5), (3, 9), (16, 4), (1, 3) })
            {
                using var bufferP = accelerator.Allocate1D(Enumerable.Range(0, x * y).Select(k => k * 7919 - 1000).ToArray());
                using var output = accelerator.Allocate1D<long>(5 * x * y);
                output.MemSetToZero();
                var kernel = group == 0 ? accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, ArrayView2D<long, Stride2D.DenseX>, ArrayView<long>, int, int>(PlaneElements)
                    : accelerator.LoadImplicitlyGroupedStreamKernel<Index2D, ArrayView<int>, ArrayView2D<long, Stride2D.DenseX>, ArrayView<long>, int, int>(PlaneElements, group);
                kernel(new Index2D(x, y), bufferP.View, output.View.SubView(0, x * y).As2DDenseXView(new LongIndex2D(x, y)), output.View.SubView(x * y, 4 * x * y), x, y);
                await accelerator.SynchronizeAsync();
                results.Add(($"{nameof(PlaneElements)} {x} x {y}, groups of {group}", await output.CopyToHostAsync<long>()));
            }
            foreach (var (x, y, z) in new[] { (13, 4, 3), (8, 3, 2), (3, 5, 4), (1, 2, 9) })
            {
                using var bufferP = accelerator.Allocate1D(Enumerable.Range(0, x * y * z + x * z + y).Select(k => k * 7919 - 1000).ToArray());
                using var output = accelerator.Allocate1D<long>(3 * x * y * z);
                output.MemSetToZero();
                var kernel = group == 0 ? accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<int>, ArrayView<long>, int, int, int>(SpaceElements)
                    : accelerator.LoadImplicitlyGroupedStreamKernel<Index3D, ArrayView<int>, ArrayView<long>, int, int, int>(SpaceElements, group);
                kernel(new Index3D(x, y, z), bufferP.View, output.View, x, y, z);
                await accelerator.SynchronizeAsync();
                results.Add(($"{nameof(SpaceElements)} {x} x {y} x {z}, groups of {group}", await output.CopyToHostAsync<long>()));
            }
        }
        return errors.ToArray();
    }

    static Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int, int> ToAction(Kernel kernel) =>
        kernel.Method.CreateDelegate<Action<Index1D, ArrayView<int>, ArrayView<long>, ArrayView<long>, int, int>>();

    static async Task MatchesTheCpu(VelocityDeviceType type)
    {
        var expected = new List<(string Name, long[] Output)>();
        using (var context = Context.Create(builder => builder.CPU()))
        using (var cpu = context.GetCPUDevice(0).CreateAccelerator(context))
        {
            var failed = await Run(cpu, expected);
            if (failed.Length > 0) throw new Exception("The CPU backend: " + string.Join("; ", failed));
        }
        var errors = new List<string>();
        foreach (var level in new[] { OptimizationLevel.O0, OptimizationLevel.O1, OptimizationLevel.O2 })
        {
            using var context = Context.Create(builder => builder.Velocity(type).Optimize(level));
            using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
            // the vectorized code, not the kernel's own .NET code
            accelerator.HostLaunchMaxThreads = 0;
            accelerator.AdaptiveHostLaunches = false;
            var got = new List<(string Name, long[] Output)>();
            foreach (var error in await Run(accelerator, got)) errors.Add($"{level} {error}");
            for (int k = 0; k < expected.Count; k++)
            {
                var (name, want) = expected[k];
                int wrong = 0, first = -1;
                for (int i = 0; i < want.Length; i++)
                    if (got[k].Output[i] != want[i] && wrong++ == 0) first = i;
                if (wrong > 0) errors.Add($"{level} {name}: {wrong} of {want.Length} threads, thread {first} has {got[k].Output[first]}, expected {want[first]}");
            }
        }
        if (errors.Count > 0) throw new Exception($"{errors.Count} differences: {string.Join("; ", errors)}");
    }

    static void RequireWidth(bool supported, string width)
    {
        if (!supported) throw new UnsupportedTestException($"This processor has no {width}-bit vectors");
    }

    [TestMethod]
    public Task VelocityUniformValues_MatchTheCpu_Scalar2() => MatchesTheCpu(VelocityDeviceType.Scalar2);

    [TestMethod]
    public Task VelocityUniformValues_MatchTheCpu_Vector128() => MatchesTheCpu(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task VelocityUniformValues_MatchTheCpu_Vector256()
    {
        RequireWidth(System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated, "256");
        return MatchesTheCpu(VelocityDeviceType.Vector256);
    }

    [TestMethod]
    public Task VelocityUniformValues_MatchTheCpu_Vector512()
    {
        RequireWidth(System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated, "512");
        return MatchesTheCpu(VelocityDeviceType.Vector512);
    }
}
