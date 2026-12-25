using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Which MEMORY a kernel works on, chosen at run time: `v = c ? a : b` with two buffers, `(from, to) = (to, from)` in a loop, a view of shared memory or of a buffer. CUDA, OpenCL, Wasm and
    // the CPU backends have pointers for it. WGSL and GLSL do not: until 5.4.99 WebGPU and WebGL refused these kernels, now each use is a branch for each memory (BranchOnChosenMemory).
    public abstract partial class BackendTestBase
    {
        public struct ChosenMemoryItem { public float X; public int Y; public int Z; public byte W; }
        public struct ChosenMemoryArguments { public ArrayView<int> A; public ArrayView<int> B; public int Limit; public ArrayView<int> C; }

        static void ChosenMemoryCopyKernel<T>(Index1D i, ArrayView<T> a, ArrayView<T> b, ArrayView<T> c, ArrayView<T> d, ArrayView<int> which) where T : unmanaged
        {
            var from = (which[i] & 1) == 0 ? a : b;
            var to = (which[i] & 2) == 0 ? c : d;
            to[i] = from[i ^ 1];
        }

        static async Task ChosenMemoryCopy<T>(Accelerator accelerator, Func<int, T> create) where T : unmanaged
        {
            const int n = 96;
            T[] a = Enumerable.Range(0, n).Select(create).ToArray(), b = Enumerable.Range(1000, n).Select(create).ToArray(), empty = new T[n];
            var which = Enumerable.Range(0, n).Select(i => i * 7 % 13).ToArray();
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(b);
            using var dc = accelerator.Allocate1D(empty);
            using var dd = accelerator.Allocate1D(empty);
            using var dw = accelerator.Allocate1D(which);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<T>, ArrayView<T>, ArrayView<T>, ArrayView<int>>(ChosenMemoryCopyKernel)(n, da.View, db.View, dc.View, dd.View, dw.View);
            await accelerator.SynchronizeAsync();
            var (c, d) = (await dc.CopyToHostAsync<T>(), await dd.CopyToHostAsync<T>());
            for (int i = 0; i < n; i++)
            {
                T want = ((which[i] & 1) == 0 ? a : b)[i ^ 1];
                bool first = (which[i] & 2) == 0;
                if (!(first ? c : d)[i].Equals(want) || !(first ? d : c)[i].Equals(default(T)))
                    throw new Exception($"{typeof(T).Name}, thread {i}: c = {c[i]}, d = {d[i]}, expected {want} in {(first ? "c" : "d")}");
            }
        }

        [TestMethod]
        public async Task ChosenMemory_ReadAndWritten_OfAllTypes() => await RunEmulatedTest(async accelerator =>
        {
            await ChosenMemoryCopy(accelerator, i => i * 3 - 7);
            await ChosenMemoryCopy(accelerator, i => i * 0.75f);
            await ChosenMemoryCopy(accelerator, i => (byte)(i * 5 + 1));
            await ChosenMemoryCopy(accelerator, i => (short)(i * 31 - 9000));
            await ChosenMemoryCopy(accelerator, i => (Half)(i * 0.5f));
            await ChosenMemoryCopy(accelerator, i => (i + 1L) << 33 | (uint)i);
            await ChosenMemoryCopy(accelerator, i => i * 1.375);   // exact as a pair of floats, too, which is what a double is on WebGL
            await ChosenMemoryCopy(accelerator, i => new ChosenMemoryItem { X = i * 0.5f, Y = -i, Z = i << 8, W = (byte)i });
        });

        // Two buffers change places in a loop, each thread in four elements of its own
        static void ChosenMemoryPingPongKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o, int passes)
        {
            var from = a.SubView(i * 4, 4);
            var to = b.SubView(i * 4, 4);
            for (int p = 0; p < passes + (i & 1); p++)
            {
                for (int k = 0; k < 4; k++) to[k] = (from[(k + 1) & 3] * 3 + p) & 0xffff;
                (from, to) = (to, from);
            }
            o[i] = from[0] + from[3] * 7 + from.IntLength * 100000;
        }

        [TestMethod]
        public async Task ChosenMemory_BuffersChangePlaces() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL stores one element of a view per thread");
            const int n = 40, passes = 3;
            var a = ChosenViewInput(n * 4);
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(new int[n * 4]);
            using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(ChosenMemoryPingPongKernel)(n, da.View, db.View, o.View, passes);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int[] from = a.AsSpan(i * 4, 4).ToArray(), to = new int[4];
                for (int p = 0; p < passes + (i & 1); p++)
                {
                    for (int k = 0; k < 4; k++) to[k] = (from[(k + 1) & 3] * 3 + p) & 0xffff;
                    (from, to) = (to, from);
                }
                int want = from[0] + from[3] * 7 + 400000;
                if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
            }
        });

        // Read and changed through the same choice, fields of elements, a view of the arguments' structure, three memories of different lengths, a choice of a choice
        static void ChosenMemoryManyKernel(Index1D i, ChosenMemoryArguments arguments, ArrayView<ChosenMemoryItem> items, ArrayView<ChosenMemoryItem> others, ArrayView<int> o)
        {
            ArrayView<int> v;
            if (i % 3 == 0) v = arguments.A;
            else if (i % 3 == 1) v = arguments.B.SubView(5, 20);
            else v = arguments.C.SubView(1);
            var w = i % 5 > arguments.Limit ? v.SubView(2, 6) : arguments.C;
            ref var field = ref ((i & 1) == 0 ? ref items[i].Y : ref others[i + 1].Y);
            var part = (i & 2) == 0 ? items : others;
            int number = v[i % 9] + w[i % 6] * 3 + v.IntLength * 1000 + w.IntLength * 100000;
            number += field + (int)part[i].X + (part[i].Z >> 8) + part[i].W;
            o[i] = number;
        }

        [TestMethod]
        public async Task ChosenMemory_FieldsLengthsAndChoicesOfChoices() => await RunEmulatedTest(async accelerator =>
        {
            const int n = 60, limit = 2;
            int[] a = Enumerable.Range(0, 11).Select(i => i * 3).ToArray(), b = Enumerable.Range(0, 30).Select(i => 500 - i).ToArray(), c = Enumerable.Range(0, 17).Select(i => i * i).ToArray();
            ChosenMemoryItem Item(int i) => new() { X = i * 2, Y = -i * 5, Z = (i + 3) << 8, W = (byte)(i * 11) };
            ChosenMemoryItem[] items = Enumerable.Range(0, n + 1).Select(Item).ToArray(), others = Enumerable.Range(700, n + 1).Select(Item).ToArray();
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(b);
            using var dc = accelerator.Allocate1D(c);
            using var di = accelerator.Allocate1D(items);
            using var dt = accelerator.Allocate1D(others);
            using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ChosenMemoryArguments, ArrayView<ChosenMemoryItem>, ArrayView<ChosenMemoryItem>, ArrayView<int>>(ChosenMemoryManyKernel)(
                n, new ChosenMemoryArguments { A = da.View, B = db.View, C = dc.View, Limit = limit }, di.View, dt.View, o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                var v = i % 3 == 0 ? a : i % 3 == 1 ? b[5..25] : c[1..];
                var w = i % 5 > limit ? v[2..8] : c;
                var part = ((i & 2) == 0 ? items : others)[i];
                int want = v[i % 9] + w[i % 6] * 3 + v.Length * 1000 + w.Length * 100000 + ((i & 1) == 0 ? items[i].Y : others[i + 1].Y) + (int)part.X + (part.Z >> 8) + part.W;
                if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
            }
        });

        // An address in an array of the kernel, a variable or a buffer, read and written; the view it comes from is chosen, too
        static void ChosenMemoryAddressKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o)
        {
            var own = new int[4];
            for (int k = 0; k < 4; k++) own[k] = i * 10 + k;
            int number = i * 1000;
            scoped ref int address = ref own[i & 3];
            if (i % 3 == 1) address = ref number;
            address += 7;
            var view = i % 5 < 3 ? a.SubView(2) : b;
            ref int read = ref (i % 7 < 3 ? ref own[(i + 1) & 3] : ref view[i]);
            o[i] = own[0] + own[1] * 3 + own[2] * 5 + own[3] * 7 + number + read;
        }

        [TestMethod]
        public async Task ChosenMemory_AddressInAnArrayAVariableOrABuffer() => await RunTest(async accelerator =>
        {
            const int n = 105;
            int[] a = Enumerable.Range(0, n + 2).Select(i => i * 11).ToArray(), b = Enumerable.Range(0, n).Select(i => -i * 13).ToArray();
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(b);
            using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(ChosenMemoryAddressKernel)(n, da.View, db.View, o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int[] own = Enumerable.Range(0, 4).Select(k => i * 10 + k).ToArray();
                int number = i * 1000;
                if (i % 3 == 1) number += 7; else own[i & 3] += 7;
                int read = i % 7 < 3 ? own[(i + 1) & 3] : i % 5 < 3 ? a[i + 2] : b[i];
                int want = own[0] + own[1] * 3 + own[2] * 5 + own[3] * 7 + number + read;
                if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
            }
        });

        // Atomics on the chosen memory, with and without the old value; shared memory, a local array and a buffer
        static void ChosenMemoryAtomicKernel(ArrayView<int> a, ArrayView<int> b, ArrayView<int> o)
        {
            var shared = SharedMemory.Allocate<int>(8);
            var own = LocalMemory.Allocate<int>(8);
            int me = Group.IdxX, i = Grid.GlobalIndex.X;
            shared[me] = 0;
            for (int k = 0; k < 8; k++) own[k] = i + k;
            Group.Barrier();
            var counters = (me & 1) == 0 ? a : b;
            var sums = me > 5 ? b : shared;
            int old = Atomic.Add(ref counters[me], i + 1);
            Atomic.Max(ref sums[2], i);
            Atomic.CompareExchange(ref counters[8 + me], me, i + 50);
            Group.Barrier();
            var read = (me & 3) == 0 ? shared : (me & 3) == 1 ? own : a.SubView(16, 8);
            o[i] = read[2] * 10 + (old >= 0 ? 1 : 0);
        }

        [TestMethod]
        public async Task ChosenMemory_AtomicsAndSharedMemory() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory and no atomics");
            const int groups = 4, n = groups * 8;
            int[] a = Enumerable.Range(0, 24).Select(i => i < 8 ? 0 : i < 16 ? i - 8 : i * 9).ToArray(), b = a.ToArray();
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(b);
            using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>>(ChosenMemoryAtomicKernel)(new KernelConfig(groups, 8), da.View, db.View, o.View);
            await accelerator.SynchronizeAsync();
            var (gotA, gotB, got) = (await da.CopyToHostAsync<int>(), await db.CopyToHostAsync<int>(), await o.CopyToHostAsync<int>());
            for (int me = 0; me < 8; me++)
            {
                int sum = Enumerable.Range(0, groups).Sum(g => g * 8 + me + 1);
                // threads 6 and 7 also write their number to b[2]
                int wantA = (me & 1) == 0 ? sum : 0, wantB = (me & 1) == 1 ? sum : me == 2 ? n - 1 : 0;
                if (gotA[me] != wantA || gotB[me] != wantB) throw new Exception($"counter {me}: {gotA[me]} and {gotB[me]}, expected {wantA} and {wantB}");
                var changed = (me & 1) == 0 ? gotA[8 + me] : gotB[8 + me];
                // the first group that comes finds its number and changes it, the others do not find it any more
                if ((changed - 50) % 8 != me || changed < 50 || changed >= 50 + n) throw new Exception($"exchanged {me}: {changed}");
                if (((me & 1) == 0 ? gotB : gotA)[8 + me] != me) throw new Exception($"exchanged {me}: the other buffer has changed, too");
            }
            for (int i = 0; i < n; i++)
            {
                int me = i & 7, read = (me & 3) == 0 ? i / 8 * 8 + 5 : (me & 3) == 1 ? i + 2 : 18 * 9;
                if (got[i] != read * 10 + 1) throw new Exception($"thread {i}: {got[i]}, expected {read * 10 + 1}");
            }
        });
    }
}
