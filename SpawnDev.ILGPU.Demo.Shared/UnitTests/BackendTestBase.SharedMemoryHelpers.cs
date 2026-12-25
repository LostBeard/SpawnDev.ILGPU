using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Helpers with shared memory of their own that are still calls when the inliner has used up its budget (reductions and scans always are). On WebGPU
    // the code generator wrote them into the kernel itself: field 1 of the helper's first parameter was field 1 of the KERNEL's first parameter
    // (Optimizer, 2026-12-25), and an early return ran the code behind it.
    public abstract partial class BackendTestBase
    {
        const int SharedHelperGroup = 16;

        public struct SharedHelperPair { public int Number; public long Wide; public int Other; }
        public struct SharedHelperArguments { public ArrayView<int> Data; public ArrayView<int> More; public int Scale; }

        // Its parameters have the numbers of other parameters of the kernel. Large: eight calls are more than the inliner's budget of 2,048 instructions.
        static int SharedHelper(SharedHelperPair pair, ArrayView<int> from, ArrayView<int> own, int rows, int cols, int bar)
        {
            var shared = SharedMemory.Allocate<int>(SharedHelperGroup);
            int me = Group.IdxX, size = Group.DimX;
            shared[me] = from[me] * 3 + (int)pair.Wide + own[size - 1 - me];
            Group.Barrier();
            int acc = (shared[(me + 1) % size] + from.IntLength * 7 + pair.Number) & 0x7fffffff;
            Group.Barrier();
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                {
                    acc = (acc * 1103515245 + 12345) & 0x7fffffff;
                    int v = (acc >> 8) % 1000;
                    if (v > bar) return pair.Other - r;
                    acc ^= v * (r + 1) * (c + 3);
                    acc &= 0x7fffffff;
                    int m0 = (acc ^ (acc >> 3)) & 0xffff, m1 = (acc ^ (acc >> 5)) & 0xffff, m2 = (acc ^ (acc >> 7)) & 0xffff;
                    int m3 = (m0 * 31 + m1 * 17 + m2 * 13) & 0xffff, m4 = (m1 * 29 + m2 * 11 + m0 * 7) & 0xffff;
                    int m5 = (m3 ^ m4) + (m0 & m2) - (m1 | 3), m6 = (m5 * 5 + m3 * 3 + m4) & 0xffff;
                    int m7 = (m6 ^ (m6 << 2)) & 0xffff, m8 = (m7 + m5 * 9 + m2 * 21) & 0xffff;
                    int m9 = (m8 ^ m7 ^ m6 ^ m5) & 0xffff, m10 = (m9 * 7 + m4 * 3 + m1) & 0xffff;
                    int m11 = (m10 + (m9 >> 1) + (m8 >> 2) + (m7 >> 3)) & 0xffff;
                    acc = (acc ^ (m11 << 7) ^ m10) & 0x7fffffff;
                }
            int tail = 0;
            for (int k = rows - 1; k >= 0; k--) tail = ((tail + ((acc >> k) & 15)) * 3 + k) & 0xffff;
            return tail;
        }

        static int SharedHelperRest(int acc, SharedHelperPair pair, int rows, int cols, int bar)
        {
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                {
                    acc = (acc * 1103515245 + 12345) & 0x7fffffff;
                    int v = (acc >> 8) % 1000;
                    if (v > bar) return pair.Other - r;
                    acc ^= v * (r + 1) * (c + 3);
                    acc &= 0x7fffffff;
                    int m0 = (acc ^ (acc >> 3)) & 0xffff, m1 = (acc ^ (acc >> 5)) & 0xffff, m2 = (acc ^ (acc >> 7)) & 0xffff;
                    int m3 = (m0 * 31 + m1 * 17 + m2 * 13) & 0xffff, m4 = (m1 * 29 + m2 * 11 + m0 * 7) & 0xffff;
                    int m5 = (m3 ^ m4) + (m0 & m2) - (m1 | 3), m6 = (m5 * 5 + m3 * 3 + m4) & 0xffff;
                    int m7 = (m6 ^ (m6 << 2)) & 0xffff, m8 = (m7 + m5 * 9 + m2 * 21) & 0xffff;
                    int m9 = (m8 ^ m7 ^ m6 ^ m5) & 0xffff, m10 = (m9 * 7 + m4 * 3 + m1) & 0xffff;
                    int m11 = (m10 + (m9 >> 1) + (m8 >> 2) + (m7 >> 3)) & 0xffff;
                    acc = (acc ^ (m11 << 7) ^ m10) & 0x7fffffff;
                }
            int tail = 0;
            for (int k = rows - 1; k >= 0; k--) tail = ((tail + ((acc >> k) & 15)) * 3 + k) & 0xffff;
            return tail;
        }

        static void SharedHelperKernel(SharedHelperArguments arguments, ArrayView<int> input, ArrayView<int> output, int rows, int cols, int bar)
        {
            var own = SharedMemory.Allocate<int>(SharedHelperGroup);
            int me = Group.IdxX, i = Grid.GlobalIndex.X;
            own[me] = me * 11 + arguments.Scale;
            Group.Barrier();
            var pair = new SharedHelperPair { Number = i % 5, Wide = i * 3L - 20, Other = -5 - i };
            int s = SharedHelper(pair, arguments.Data, own, rows, cols, bar);
            s += SharedHelper(pair, arguments.More, own, rows, cols, bar) * 3;
            s += SharedHelper(pair, input, own, rows, cols, bar) * 5;
            s += SharedHelper(pair, input.SubView(8, 40), own, rows, cols, bar) * 7;
            pair.Wide = (5L << 33) + i; pair.Other = 1000 + i;
            s += SharedHelper(pair, arguments.More.SubView(arguments.Scale, 20), own, rows, cols, bar) * 11;
            s += SharedHelper(pair, arguments.Data.SubView(1, 30), own, rows, cols, bar) * 13;
            s += SharedHelper(pair, input, own, cols, rows, bar) * 17;
            s += SharedHelper(pair, arguments.Data, own, cols, rows, bar) * 19;
            output[i] = s;
        }

        /// <summary>A helper with shared memory, a structure, views of buffers and of shared memory as parameters, and an early return, called eight times.</summary>
        [TestMethod]
        public async Task SharedMemory_InAHelper_ParametersAndEarlyReturn() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            const int groups = 3, size = SharedHelperGroup, rows = 4, cols = 5, bar = 960, scale = 9;
            int[] data = Enumerable.Range(0, 48).Select(k => k * 7 - 11).ToArray(), more = Enumerable.Range(0, 64).Select(k => 500 - k * k).ToArray(), input = Enumerable.Range(0, 56).Select(k => k * 37 % 101).ToArray();
            var expected = new int[groups * size]; int early = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                int group = i / size * size;
                int Call(int[] from, int start, int length, bool second, int r, int c)
                {
                    SharedHelperPair Pair(int t) => second ? new SharedHelperPair { Number = t % 5, Wide = (5L << 33) + t, Other = 1000 + t } : new SharedHelperPair { Number = t % 5, Wide = t * 3L - 20, Other = -5 - t };
                    int next = (i + 1) % size;      // what the next thread of the group wrote
                    int shared = from[start + next] * 3 + (int)Pair(group + next).Wide + (size - 1 - next) * 11 + scale;
                    int result = SharedHelperRest((shared + length * 7 + i % 5) & 0x7fffffff, Pair(i), r, c, bar);
                    if (result < 0 || second && result > 1000 + i - 5 && result <= 1000 + i) early++;
                    return result;
                }
                expected[i] = Call(data, 0, 48, false, rows, cols) + Call(more, 0, 64, false, rows, cols) * 3 + Call(input, 0, 56, false, rows, cols) * 5 + Call(input, 8, 40, false, rows, cols) * 7
                    + Call(more, scale, 20, true, rows, cols) * 11 + Call(data, 1, 30, true, rows, cols) * 13 + Call(input, 0, 56, true, cols, rows) * 17 + Call(data, 0, 48, true, cols, rows) * 19;
            }
            if (early < 20 || early > expected.Length * 8 - 20) throw new Exception($"the test needs early and normal returns ({early} early)");
            using var d = accelerator.Allocate1D(data); using var m = accelerator.Allocate1D(more); using var n = accelerator.Allocate1D(input); using var o = accelerator.Allocate1D<int>(expected.Length);
            accelerator.LoadStreamKernel<SharedHelperArguments, ArrayView<int>, ArrayView<int>, int, int, int>(SharedHelperKernel)(
                new KernelConfig(groups, size), new SharedHelperArguments { Data = d.View, More = m.View, Scale = scale }, n.View, o.View, rows, cols, bar);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync();
            for (int i = 0; i < expected.Length; i++) if (got[i] != expected[i]) throw new Exception($"thread {i}: {got[i]} instead of {expected[i]}");
        });

        static int SharedRing(int v, int me, int size)
        {
            var shared = SharedMemory.Allocate<int>(SharedHelperGroup);
            shared[me] = v;
            Group.Barrier();
            int got = shared[(me + 1) % size];
            Group.Barrier();
            return got * 2 + v;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedRings(int v, int me, int size) => SharedRing(v, me, size) * 5 + SharedRing(v + me, me, size);

        static void SharedRingsKernel(ArrayView<int> output)
        {
            int me = Group.IdxX, size = Group.DimX, i = Grid.GlobalIndex.X;
            output[i] = SharedRings(i * i, me, size) + SharedRing(i, me, size) * 100;
        }

        /// <summary>Shared memory in a helper that a function calls, and the kernel, too.</summary>
        [TestMethod]
        public async Task SharedMemory_InAHelperOfAFunction() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            const int groups = 3, size = SharedHelperGroup;
            using var o = accelerator.Allocate1D<int>(groups * size);
            accelerator.LoadStreamKernel<ArrayView<int>>(SharedRingsKernel)(new KernelConfig(groups, size), o.View);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync();
            for (int i = 0; i < got.Length; i++)
            {
                int me = i % size, next = i - me + (me + 1) % size;
                int expected = (next * next * 2 + i * i) * 5 + (next * next + next % size) * 2 + i * i + me + (next * 2 + i) * 100;
                if (got[i] != expected) throw new Exception($"thread {i}: {got[i]} instead of {expected}");
            }
        });

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedInAFunction(int v, int me, int size)
        {
            ref int sum = ref SharedMemory.Allocate<int>();
            var table = SharedMemory.AllocateDynamic<int>();
            if (me == 0) sum = 5;
            table[me] = v;
            Group.Barrier();
            Atomic.Add(ref sum, v);
            Group.Barrier();
            int got = table[(me + 1) % size] + sum * 3 + table.IntLength * 1000;
            Group.Barrier();
            return got;
        }

        static void SharedInAFunctionKernel(ArrayView<int> output, int seed)
        {
            int i = Grid.GlobalIndex.X;
            output[i] = SharedInAFunction(i + seed, Group.IdxX, Group.DimX);
        }

        /// <summary>
        /// A shared value and a dynamic shared array of a function, in many groups at the same time. On OpenCL all groups had ONE pointer to each: on a CPU a
        /// group could get the memory of another one.
        /// </summary>
        [TestMethod]
        public async Task SharedMemory_OfAFunction_ManyGroups() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            const int groups = 200, size = SharedHelperGroup, launches = 20, length = 20;
            using var o = accelerator.Allocate1D<int>(groups * size);
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, int>(SharedInAFunctionKernel);
            for (int launch = 0; launch < launches; launch++)
            {
                kernel(new KernelConfig(groups, size, SharedMemoryConfig.RequestDynamic<int>(length)), o.View, launch);
                await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync();
                for (int i = 0; i < got.Length; i++)
                {
                    int me = i % size, first = i - me, sum = 5 + size * (first + launch) + size * (size - 1) / 2;
                    int expected = first + (me + 1) % size + launch + sum * 3 + length * 1000;
                    if (got[i] != expected) throw new Exception($"launch {launch}, thread {i}: {got[i]} instead of {expected}");
                }
            }
        });
    }
}
