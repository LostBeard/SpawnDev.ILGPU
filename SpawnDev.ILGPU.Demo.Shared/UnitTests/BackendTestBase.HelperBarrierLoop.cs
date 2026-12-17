using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // A barrier inside a LOOP in a separate helper function. Wasm called such a helper (static barrier count + 1) times instead of
        // until it was done, and used the unfinished result (0) without an error (found 2026-12-16). In each pass a thread adds
        // what its neighbour wrote in the pass before, so a barrier that does not hold gives wrong sums.
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int BarrierLoopRing(ArrayView<int> shared, int me, int size, int passes)
        {
            int sum = 0;
            for (int k = 0; k < passes; k++)
            {
                shared[me] = me + k;
                Group.Barrier();
                sum += shared[(me + 1) % size];
                Group.Barrier();
            }
            return sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int BarrierLoopNested(ArrayView<int> shared, int me, int size, int passes)
        {
            int total = 0;
            for (int j = 1; j <= 3; j++)
                total = total * 3 + BarrierLoopRing(shared, me, size, passes + j);
            return total;
        }

        static void BarrierLoopVoid(ArrayView<int> shared, ArrayView<int> result, int at, int me, int size, int passes)
        {
            int sum = 0;
            for (int k = 0; k < passes; k++)
            {
                shared[me] = me * 2 + k;
                Group.Barrier();
                sum += shared[(me + 1) % size];
                Group.Barrier();
            }
            result[at] = sum;
        }

        // no loop at all: one block of code with a barrier in it
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int BarrierStraight(ArrayView<int> shared, int me, int size, int add)
        {
            shared[me] = me * 5 + add;
            Group.Barrier();
            return shared[(me + 1) % size] + add;
        }

        static void BarrierLoopHelpersKernel(ArrayView<int> result, int passes)
        {
            var shared = SharedMemory.Allocate<int>(8);
            int me = Group.IdxX, size = Group.DimX, i = Grid.GlobalIndex.X;
            int acc = 0;
            // the call is itself in a loop: the resume counter must start again for every call
            for (int rep = 0; rep < 2; rep++) acc = acc * 7 + BarrierLoopRing(shared, me, size, passes + rep);
            result[i * 4] = acc;
            result[i * 4 + 1] = BarrierLoopNested(shared, me, size, passes);
            BarrierLoopVoid(shared, result, i * 4 + 2, me, size, passes);
            result[i * 4 + 3] = BarrierStraight(shared, me, size, passes);
        }

        static int BarrierLoopRingHost(int me, int size, int passes, int scale)
        {
            int sum = 0;
            for (int k = 0; k < passes; k++) sum += (me + 1) % size * scale + k;
            return sum;
        }

        /// <summary>Helpers with barriers in a loop run every pass: called in a loop, nested, and returning nothing.</summary>
        [TestMethod]
        public async Task BarrierInLoopInsideHelper_EveryPassRuns() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no thread groups");
            const int groups = 3, size = 4;
            foreach (int passes in new[] { 1, 2, 17 })
            {
                using var r = accelerator.Allocate1D<int>(groups * size * 4);
                accelerator.LoadStreamKernel<ArrayView<int>, int>(BarrierLoopHelpersKernel)(new KernelConfig(groups, size), r.View, passes);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                for (int i = 0; i < groups * size; i++)
                {
                    int me = i % size, acc = 0, total = 0;
                    for (int rep = 0; rep < 2; rep++) acc = acc * 7 + BarrierLoopRingHost(me, size, passes + rep, 1);
                    for (int j = 1; j <= 3; j++) total = total * 3 + BarrierLoopRingHost(me, size, passes + j, 1);
                    int none = BarrierLoopRingHost(me, size, passes, 2);
                    if (got[i * 4] != acc || got[i * 4 + 1] != total || got[i * 4 + 2] != none || got[i * 4 + 3] != (me + 1) % size * 5 + passes * 2)
                        throw new Exception($"{passes} passes, thread {i}: in a loop {got[i * 4]} (expected {acc}), nested {got[i * 4 + 1]} ({total}), void {got[i * 4 + 2]} ({none}), straight {got[i * 4 + 3]} ({(me + 1) % size * 5 + passes * 2})");
                }
            }
        });
    }
}
