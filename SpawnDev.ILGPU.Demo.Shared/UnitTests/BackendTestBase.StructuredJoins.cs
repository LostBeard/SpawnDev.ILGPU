using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Blocks that several paths run into before the if they belong to is over (StructuredJoins). WGSL and GLSL have no goto: the
    // emitters write such a block once, behind a flag. Up to 5.4.95 only a plain chain of tests (`a || b || c`) had a flag; a
    // mixed condition copied the code after it into every path (Geordi, Codecs' Av1InterEncodeKernels.IntraPlane, 2026-12-23:
    // the rest of a loop body three times). Every shape is compared with the kernel run on the CPU accelerator, and on WebGPU and
    // WebGL a constant that stands once in the kernel must stand once in the shader.
    public abstract partial class BackendTestBase
    {
        const int JoinMark = 7654321, JoinMark2 = 7654323;

        // the shape of the report: a mixed condition in front of `continue`
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinMixedContinueKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int tries = d[i & 255] & 7, acc = 1;
            for (int k = 0; k < 12; k++)
            {
                int m = d[(i + k) & 255] & 7, dl = d[(i + k * 3) & 255] & 3;
                bool dir = m > 2;
                if (k < tries && (m == 7 || (!dir && dl != 0) || (dir && d[(m + 40) & 255] + dl * 3 > 180))) continue;
                acc = (acc ^ JoinMark) + m;
                for (int n = 0; n < dl + 1; n++) acc += d[(n + acc) & 255] >> 4;
            }
            o[i] = acc;
        }

        // two shared targets: `(a || b) && (c || d)` with an else
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinAndOfOrsKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i + 1) & 255], acc = i;
            if (((a & 3) == 0 || (b & 3) == 1) && ((a & 12) == 4 || b < 0))
            {
                acc = (acc ^ JoinMark) + a;
                for (int n = 0; n < (b & 7); n++) acc += d[(n + acc) & 255] >> 4;
            }
            else
            {
                acc = (acc ^ JoinMark2) - b;
                for (int n = 0; n < (a & 7); n++) acc ^= d[(n + acc) & 255] >> 5;
            }
            o[i] = acc;
        }

        // one shared block leads to the next one
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinTwoInARowKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i + 1) & 255], acc = i;
            if ((a & 1) == 0)
            {
                acc += 5;
                if ((b & 1) == 0) goto First;
                acc *= 3;
                if ((b & 2) == 0) goto Second;
                acc ^= a;
                goto End;
            }
            acc -= b;
            if ((b & 4) != 0) goto Second;
        First:
            acc = (acc ^ JoinMark) + a;
        Second:
            acc = (acc ^ JoinMark2) + b;
        End:
            o[i] = acc;
        }

        // cases of a switch that share a target and a tail
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinSwitchKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i + 1) & 255], acc = i;
            switch (a & 7)
            {
                case 0:
                case 3:
                    acc = (acc ^ JoinMark) + a;
                    for (int n = 0; n < (b & 7); n++) acc += d[(n + acc) & 255] >> 4;
                    goto case 5;
                case 1: acc += 9; break;
                case 2: acc -= b; goto case 5;
                case 4: if (b < 0) goto case 0; acc *= 3; break;
                case 5: acc = (acc ^ JoinMark2) * 5; break;
                case 6: acc ^= 77; break;
            }
            o[i] = acc;
        }

        // the same in a loop, with a case that leaves the loop and one that starts its next turn
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinSwitchInLoopKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i, n = (d[i & 255] & 7) + 3;
            while (n > 0)
            {
                n--;
                int v = d[(acc + n) & 255];
                switch (v & 7)
                {
                    case 0:
                    case 3: acc = (acc ^ JoinMark) + v; goto case 5;
                    case 1: acc += 9; continue;
                    case 2: acc -= v; goto case 5;
                    case 4: if (v < 0) goto case 0; acc *= 3; break;
                    case 5: acc = (acc ^ JoinMark2) * 5; break;
                    case 6: if (acc > 0) goto Done; break;
                }
                acc += 3;
            }
        Done:
            o[i] = acc;
        }

        // a `return` in a case of a switch that stands in one arm of an if: the code after the if must run on the other arm too
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinSwitchReturnInsideIfKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i + 1) & 255], acc = i;
            if ((a & 1) == 0)
            {
                switch (b & 3)
                {
                    case 0: o[i] = 12345; return;
                    case 1: acc += 9; break;
                    case 2: acc -= b; break;
                }
            }
            else
                acc = acc * 3 + b;
            acc = (acc ^ JoinMark) + a;
            for (int n = 0; n < (b & 7); n++) acc += d[(n + acc) & 255] >> 4;
            o[i] = acc;
        }

        // both arms fall into the same tail, one arm can also leave the loop, and one goes straight to the loop's condition
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinTailWithBreakKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i, n = (d[i & 255] & 15) + 1;
            while (n > 0)
            {
                n -= 1 + (d[(n + i) & 255] & 1);
                int v = d[(acc + n) & 255];
                if ((v & 1) == 0)
                    acc += 11;
                else
                {
                    if ((v & 0x70) == 0) break;
                    if ((v & 2) == 0) continue;
                    acc ^= v;
                }
                acc = (acc ^ JoinMark) + 3;
            }
            o[i] = acc;
        }

        // a shared block that returns, reached from both arms of an outer if, with other code after each test. (The end of a
        // function is only repeated when it is a handful of values, as `Fail` here.)
        static void JoinSharedReturnKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i + 1) & 255], acc = i;
            if ((a & 1) == 0)
            {
                acc += 7;
                if ((b & 6) == 0) goto Fail;
                acc *= 5;
                if ((b & 8) == 0) goto Tail;
                acc -= a;
            }
            else
            {
                acc ^= b;
                if ((b & 6) == 2) goto Fail;
                acc += 3;
                if ((b & 8) != 0) goto Tail;
                acc *= 7;
            }
            acc += 13;
        Tail:
            acc = (acc ^ JoinMark) + b;
            for (int n = 0; n < (a & 7); n++) acc += d[(n + acc) & 255] >> 4;
            o[i] = acc;
            return;
        Fail:
            o[i] = acc - 1000;
        }

        // the shared block is reached out of an inner loop as well
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinFromInnerLoopKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i;
            for (int k = 0; k < 6; k++)
            {
                int v = d[(i + k) & 255];
                if ((v & 1) == 0)
                {
                    for (int n = 0; n < (v & 7); n++)
                    {
                        acc += d[(acc + n) & 255] >> 3;
                        if ((acc & 15) == 3) goto Shared;
                    }
                    acc ^= 5;
                    if ((acc & 3) == 0) goto Next;
                }
                else if ((v & 6) == 2) goto Next;
                acc -= v;
            Shared:
                acc = (acc ^ JoinMark) + k;
            Next:
                acc = (acc ^ JoinMark2) * 3;
            }
            o[i] = acc;
        }

        // an inner loop that ends the outer loop's body and has a second way out: both ways set the outer loop's variables
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinInnerBreakEndsBodyKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = i, n = (a & 7) + 1;
            while (true)
            {
                if (--n < 0) break;
                b = (b ^ JoinMark) + a;
                int m = (b & 3) + 1;
                while (true)
                {
                    if (--m < 0) break;
                    a += d[(b + m) & 255] >> 3;
                    b = b * 5 - a;
                    if ((a & 3) == 1) break;
                }
            }
            o[i] = a ^ (b * 31);
        }

        // a function with an early return in front of a loop and another one in it
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int JoinReturnFunction(int i, int a)
        {
            int b = i * 77, acc = i;
            if ((a & 7) == 0) return acc - 5;
            for (int n = (a & 15) + 1; n > 0; n--)
            {
                acc = (acc ^ JoinMark) + b;
                b = b * 3 - acc;
                if ((acc & 31) == 7) return acc;
                if ((b & 15) == 3) break;
            }
            return acc ^ b;
        }

        static void JoinReturnFunctionKernel(Index1D i, ArrayView<int> d, ArrayView<int> o) => o[i] = JoinReturnFunction(i, d[i & 255]);

        // out of an inner loop straight to the next turn of the outer one: `Next` is empty, so the jump goes to the outer loop's start
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinNextTurnOfOuterLoopKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i, n = (d[i & 255] & 7) + 1;
            while (n > 0)
            {
                n--;
                int m = (acc & 3) + 1;
                do
                {
                    acc += d[(acc + m) & 255] >> 3;
                    if ((acc & 7) == 3) goto Next;
                    if ((acc & 31) == 9) goto Done;
                }
                while (--m > 0);
                acc = (acc ^ JoinMark) * 3;
            Next:;
            }
            acc -= 11;
        Done:
            o[i] = acc;
        }

        // the same out of a do-while in a switch in a do-while, and code after both
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinDoWhileKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i, n = (d[i & 255] & 3) + 2;
            do
            {
                int v = d[(acc + n) & 255], m = (v & 3) + 1;
                switch (v & 3)
                {
                    case 0:
                        do
                        {
                            acc += d[(acc + m) & 255] >> 4;
                            if ((acc & 7) == 5) goto Next;
                        }
                        while (--m > 0 && (acc & 31) != 9);
                        break;
                    case 1: acc -= v; continue;
                    case 2: if ((acc & 6) == 0) goto After; break;
                }
                acc = (acc ^ JoinMark) * 3;
            Next:;
            }
            while (--n > 0);
            acc += 21;
        After:
            o[i] = acc ^ JoinMark2;
        }

        // a `return` that stores first, out of a do-while in another loop
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinReturnOutOfDoWhileKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int acc = i, n = (d[i & 255] & 7) + 1;
            while (n > 0)
            {
                n--;
                int m = (acc & 3) + 1;
                do
                {
                    acc += d[(acc + m) & 255] >> 3;
                    if ((acc & 31) == 3) { o[i] = acc; return; }
                }
                while (--m > 0);
                acc = (acc ^ JoinMark) * 3;
            }
            o[i] = acc + 3;
        }

        // out of two loops to two places, and the first of them leads to the second
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinTwoPlacesOutOfTwoLoopsKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i * 7 + 3) & 255], n = (b & 3) + 1;
            while (true)
            {
                if (--n < 0) break;
                int m = (a & 3) + 1;
                do
                {
                    if ((b & 7) < 2) goto Second;
                    if (d[(a + m) & 255] < 0) goto First;
                }
                while (--m > 0 && (a & 8) != 0);
                b ^= 40;
            }
        First:
            b = (b ^ JoinMark) + i;
        Second:
            o[i] = a ^ (b * 31);
        }

        // out of two loops to the start of a third one
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinLoopAfterTwoLoopsKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], n = (a & 3) + 1, k = (i & 3) + 3;
            do
            {
                int m = (i & 3) + 1;
                do { if (((a + m) & 7) < 3) goto After; } while (--m > 0);
                a = a * 5 + 1;
            }
            while (--n > 0);
        After:
            do { a = (a ^ JoinMark) + i; } while (--k > 0 && (a & 7) < 5);
            o[i] = a;
        }

        // the step of the loop is reached from two places, and the second one comes after the first
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void JoinSharedStepKernel(Index1D i, ArrayView<int> d, ArrayView<int> o)
        {
            int a = d[i & 255], b = d[(i * 7 + 15) & 255], fuel = 12;
            for (; ; b = (b ^ JoinMark) * 7 - a)
            {
                if (--fuel > 0 && b > 5) continue;
                if (--fuel > 0 && (b & 3) == 0) continue;
                break;
            }
            o[i] = a ^ (b * 31);
        }

        // Kernels with a barrier have another writer on WebGPU (it keeps the conditions around a barrier uniform): the same
        // shapes behind a barrier. The kernels above are inlined here (as functions of their own they would have no barrier).
        static int BehindABarrier()
        {
            var shared = SharedMemory.Allocate1D<int>(16);
            shared[Group.IdxX] = Grid.IdxX;
            Group.Barrier();
            return shared[0] * Group.DimX + Group.IdxX;
        }

        static void BarrierMixedContinueKernel(ArrayView<int> d, ArrayView<int> o) => JoinMixedContinueKernel(BehindABarrier(), d, o);
        static void BarrierAndOfOrsKernel(ArrayView<int> d, ArrayView<int> o) => JoinAndOfOrsKernel(BehindABarrier(), d, o);
        static void BarrierTwoInARowKernel(ArrayView<int> d, ArrayView<int> o) => JoinTwoInARowKernel(BehindABarrier(), d, o);
        static void BarrierSwitchKernel(ArrayView<int> d, ArrayView<int> o) => JoinSwitchKernel(BehindABarrier(), d, o);
        static void BarrierSwitchInLoopKernel(ArrayView<int> d, ArrayView<int> o) => JoinSwitchInLoopKernel(BehindABarrier(), d, o);
        static void BarrierSwitchReturnInsideIfKernel(ArrayView<int> d, ArrayView<int> o) => JoinSwitchReturnInsideIfKernel(BehindABarrier(), d, o);
        static void BarrierTailWithBreakKernel(ArrayView<int> d, ArrayView<int> o) => JoinTailWithBreakKernel(BehindABarrier(), d, o);
        static void BarrierFromInnerLoopKernel(ArrayView<int> d, ArrayView<int> o) => JoinFromInnerLoopKernel(BehindABarrier(), d, o);
        static void BarrierInnerBreakEndsBodyKernel(ArrayView<int> d, ArrayView<int> o) => JoinInnerBreakEndsBodyKernel(BehindABarrier(), d, o);
        static void BarrierNextTurnOfOuterLoopKernel(ArrayView<int> d, ArrayView<int> o) => JoinNextTurnOfOuterLoopKernel(BehindABarrier(), d, o);
        static void BarrierDoWhileKernel(ArrayView<int> d, ArrayView<int> o) => JoinDoWhileKernel(BehindABarrier(), d, o);
        static void BarrierReturnOutOfDoWhileKernel(ArrayView<int> d, ArrayView<int> o) => JoinReturnOutOfDoWhileKernel(BehindABarrier(), d, o);
        static void BarrierTwoPlacesOutOfTwoLoopsKernel(ArrayView<int> d, ArrayView<int> o) => JoinTwoPlacesOutOfTwoLoopsKernel(BehindABarrier(), d, o);
        static void BarrierLoopAfterTwoLoopsKernel(ArrayView<int> d, ArrayView<int> o) => JoinLoopAfterTwoLoopsKernel(BehindABarrier(), d, o);
        static void BarrierSharedStepKernel(ArrayView<int> d, ArrayView<int> o) => JoinSharedStepKernel(BehindABarrier(), d, o);

        // a function that reads a view, with a goto into its loop: a loop with two entries
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int JoinIntoLoopFunction(int i, ArrayView<int> d)
        {
            int acc = i, n = (d[i & 255] & 7) + 2;
            if ((acc & 1) == 0) goto Middle;
        Top:
            acc = (acc ^ JoinMark) + d[(acc + n) & 255];
            if ((acc & 15) == 4) return acc;
        Middle:
            acc = (acc ^ JoinMark2) - (d[(acc * 3) & 255] >> 2);
            if (--n > 0) goto Top;
            return acc * 5;
        }

        static void JoinIntoLoopFunctionKernel(Index1D i, ArrayView<int> d, ArrayView<int> o) => o[i] = JoinIntoLoopFunction(i, d);

        // a barrier behind a mixed condition that reads memory: the same for all threads of the group, but Tint cannot see that
        static void JoinBarrierKernel(ArrayView<int> d, ArrayView<int> o)
        {
            var shared = SharedMemory.Allocate1D<int>(16);
            int t = Group.IdxX, g = Grid.IdxX, acc = t + 1;
            if (((d[g] & 1) == 0 || (d[g + 8] & 1) == 0) && ((d[g + 16] & 1) == 0 || (d[g + 24] & 1) == 0))
            {
                shared[t] = acc * 3 + g;
                Group.Barrier();
                acc += shared[(t + 1) % Group.DimX];
            }
            else if (d[g + 32] > 0)
                acc -= 100;
            o[g * Group.DimX + t] = acc;
        }

        static int[] ShaderCounts(string kernelName, bool webgl, int[] marks)
        {
            var method = typeof(BackendTestBase).GetMethod(kernelName, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static);
            var src = ShaderCompiler.Generate(method!, webgl ? CapabilityProfiles.WebGL2Baseline : CapabilityProfiles.WebGPUBaseline).Source ?? "";
            return marks.Select(mark =>
            {
                string needle = mark.ToString();
                int n = 0, at = 0;
                while ((at = src.IndexOf(needle, at, StringComparison.Ordinal)) >= 0) { n++; at += needle.Length; }
                return n;
            }).ToArray();
        }

        /// <summary>Runs the kernel for 512 threads and compares it with the CPU accelerator; on WebGPU and WebGL each of the
        /// constants <paramref name="marks"/> may stand in the shader once at most.</summary>
        async Task FlowCheck(Accelerator accelerator, Action<Index1D, ArrayView<int>, ArrayView<int>> kernelMethod, string name, int[]? marks)
        {
            bool webgl = accelerator.AcceleratorType == AcceleratorType.WebGL;
            string copies = "";
            if (marks != null && (webgl || accelerator.AcceleratorType == AcceleratorType.WebGPU))
            {
                // generated once: every generation has a context of its own, and the test page keeps some memory of each
                var counts = ShaderCounts(name, webgl, marks);
                for (int k = 0; k < marks.Length; k++)
                    if (counts[k] > 1) copies += $" {marks[k]} x{counts[k]}";
            }
            await ShortCircuitCheck(accelerator, kernelMethod, name, null);
            if (copies.Length > 0) throw new Exception($"{name}: right, but blocks are in the shader more than once:{copies}");
        }

        // Barriers that are not in the source: a broadcast is written with them, a shuffle where the device has no subgroups. The
        // loops' lengths come from a buffer, so WGSL takes only broadcast conditions around them.
        static void JoinBroadcastInLoopsKernel(ArrayView<int> d, ArrayView<int> o)
        {
            int acc = Group.IdxX + Grid.IdxX;
            for (int n = d[256]; n > 0; n--)
                for (int m = d[257]; m > 0; m >>= 1)
                {
                    acc += Group.Broadcast(acc ^ m, d[258]);
                    if ((n + m) % 5 == d[259]) break;
                }
            o[Grid.IdxX * Group.DimX + Group.IdxX] = acc;
        }

        /// <summary>The same for a kernel that runs <paramref name="kernelMethod"/> behind a barrier, in groups of up to 16.</summary>
        async Task FlowCheckBehindABarrier(Accelerator accelerator, Action<ArrayView<int>, ArrayView<int>> grouped, Action<Index1D, ArrayView<int>, ArrayView<int>> kernelMethod, string name)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                // Not inlined, the kernel would be a function without a barrier, and the other writer would be tested again.
                var src = ShaderCompiler.Generate(grouped.Method, CapabilityProfiles.WebGPUBaseline).Source ?? "";
                if (!src.Contains("workgroupBarrier();") || src.Contains("fn " + name)) throw new Exception($"{name}: not inlined into {grouped.Method.Name}");
            }
            const int n = 512;
            int size = 16;
            while (size > accelerator.MaxNumThreadsPerGroup) size >>= 1;
            var data = new int[256];
            var rnd = new Random(1109);
            for (int k = 0; k < data.Length; k++) data[k] = rnd.Next(int.MinValue, int.MaxValue);
            using var dData = accelerator.Allocate1D(data);
            using var dOut = accelerator.Allocate1D<int>(n);
            dOut.MemSetToZero();
            accelerator.LoadStreamKernel(grouped)(new KernelConfig(n / size, size), dData.View, dOut.View);
            var got = await dOut.CopyToHostAsync<int>();
            using var cpuContext = Context.Create(b => b.CPU());
            using var cpu = cpuContext.CreateCPUAccelerator(0);
            using var hData = cpu.Allocate1D(data);
            using var hOut = cpu.Allocate1D<int>(n);
            hOut.MemSetToZero();
            for (int t = 0; t < n; t++) kernelMethod(t, hData.View, hOut.View);
            var want = await hOut.CopyToHostAsync<int>();
            for (int t = 0; t < n; t++)
                if (got[t] != want[t]) throw new Exception($"{name} behind a barrier: o[{t}] = {got[t]}, host {want[t]}");
        }

        [TestMethod]
        public async Task StructuredJoins_MixedConditionBeforeContinue() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinMixedContinueKernel, nameof(JoinMixedContinueKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_AndOfOrsWithElse() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinAndOfOrsKernel, nameof(JoinAndOfOrsKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_OneLeadsToTheNext() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinTwoInARowKernel, nameof(JoinTwoInARowKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_SwitchCases() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinSwitchKernel, nameof(JoinSwitchKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_SwitchCasesInLoop() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinSwitchInLoopKernel, nameof(JoinSwitchInLoopKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_SwitchWithReturnInsideIf() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinSwitchReturnInsideIfKernel, nameof(JoinSwitchReturnInsideIfKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_LoopTailWithBreakInOneArm() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinTailWithBreakKernel, nameof(JoinTailWithBreakKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_SharedReturn() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinSharedReturnKernel, nameof(JoinSharedReturnKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_ReachedFromInnerLoop() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinFromInnerLoopKernel, nameof(JoinFromInnerLoopKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_InnerBreakEndsOuterBody() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinInnerBreakEndsBodyKernel, nameof(JoinInnerBreakEndsBodyKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_FunctionWithEarlyReturns() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinReturnFunctionKernel, nameof(JoinReturnFunctionKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_NextTurnOfOuterLoop() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinNextTurnOfOuterLoopKernel, nameof(JoinNextTurnOfOuterLoopKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_DoWhile() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinDoWhileKernel, nameof(JoinDoWhileKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_FunctionWithGotoIntoLoop() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinIntoLoopFunctionKernel, nameof(JoinIntoLoopFunctionKernel), new[] { JoinMark, JoinMark2 }));

        [TestMethod]
        public async Task StructuredJoins_ReturnOutOfDoWhile() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinReturnOutOfDoWhileKernel, nameof(JoinReturnOutOfDoWhileKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_TwoPlacesOutOfTwoLoops() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinTwoPlacesOutOfTwoLoopsKernel, nameof(JoinTwoPlacesOutOfTwoLoopsKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_LoopAfterTwoLoops() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinLoopAfterTwoLoopsKernel, nameof(JoinLoopAfterTwoLoopsKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_SharedStep() => await RunTest(async accelerator =>
            await FlowCheck(accelerator, JoinSharedStepKernel, nameof(JoinSharedStepKernel), new[] { JoinMark }));

        [TestMethod]
        public async Task StructuredJoins_BehindABarrier() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            await FlowCheckBehindABarrier(accelerator, BarrierMixedContinueKernel, JoinMixedContinueKernel, nameof(JoinMixedContinueKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierAndOfOrsKernel, JoinAndOfOrsKernel, nameof(JoinAndOfOrsKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierTwoInARowKernel, JoinTwoInARowKernel, nameof(JoinTwoInARowKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierSwitchKernel, JoinSwitchKernel, nameof(JoinSwitchKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierSwitchInLoopKernel, JoinSwitchInLoopKernel, nameof(JoinSwitchInLoopKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierSwitchReturnInsideIfKernel, JoinSwitchReturnInsideIfKernel, nameof(JoinSwitchReturnInsideIfKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierTailWithBreakKernel, JoinTailWithBreakKernel, nameof(JoinTailWithBreakKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierFromInnerLoopKernel, JoinFromInnerLoopKernel, nameof(JoinFromInnerLoopKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierInnerBreakEndsBodyKernel, JoinInnerBreakEndsBodyKernel, nameof(JoinInnerBreakEndsBodyKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierNextTurnOfOuterLoopKernel, JoinNextTurnOfOuterLoopKernel, nameof(JoinNextTurnOfOuterLoopKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierDoWhileKernel, JoinDoWhileKernel, nameof(JoinDoWhileKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierReturnOutOfDoWhileKernel, JoinReturnOutOfDoWhileKernel, nameof(JoinReturnOutOfDoWhileKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierTwoPlacesOutOfTwoLoopsKernel, JoinTwoPlacesOutOfTwoLoopsKernel, nameof(JoinTwoPlacesOutOfTwoLoopsKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierLoopAfterTwoLoopsKernel, JoinLoopAfterTwoLoopsKernel, nameof(JoinLoopAfterTwoLoopsKernel));
            await FlowCheckBehindABarrier(accelerator, BarrierSharedStepKernel, JoinSharedStepKernel, nameof(JoinSharedStepKernel));
        });

        [TestMethod]
        public async Task StructuredJoins_BroadcastInLoops() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no broadcast");
            const int groups = 4;
            int size = Math.Min(16, accelerator.MaxNumThreadsPerGroup);
            var data = new int[260];
            data[256] = 7; data[257] = 9; data[258] = size - 1; data[259] = 2;
            using var dData = accelerator.Allocate1D(data);
            using var dOut = accelerator.Allocate1D<int>(groups * size);
            dOut.MemSetToZero();
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(JoinBroadcastInLoopsKernel)(new KernelConfig(groups, size), dData.View, dOut.View);
            var got = await dOut.CopyToHostAsync<int>();
            for (int g = 0; g < groups; g++)
            {
                var acc = new int[size];
                for (int t = 0; t < size; t++) acc[t] = t + g;
                for (int n = data[256]; n > 0; n--)
                    for (int m = data[257]; m > 0; m >>= 1)
                    {
                        int sent = acc[data[258]] ^ m;
                        for (int t = 0; t < size; t++) acc[t] += sent;
                        if ((n + m) % 5 == data[259]) break;
                    }
                for (int t = 0; t < size; t++)
                    if (got[g * size + t] != acc[t]) throw new Exception($"group {g}, thread {t}: {got[g * size + t]}, expected {acc[t]}");
            }
        });

        [TestMethod]
        public async Task StructuredJoins_BarrierBehindMixedCondition() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no barriers");
            const int groups = 8;
            int size = Math.Min(16, accelerator.MaxNumThreadsPerGroup);
            var data = new int[40];
            var rnd = new Random(1223);
            for (int k = 0; k < data.Length; k++) data[k] = rnd.Next(-1000, 1000);
            using var dData = accelerator.Allocate1D(data);
            using var dOut = accelerator.Allocate1D<int>(groups * size);
            dOut.MemSetToZero();
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(JoinBarrierKernel);
            kernel(new KernelConfig(groups, size), dData.View, dOut.View);
            var got = await dOut.CopyToHostAsync<int>();
            for (int g = 0; g < groups; g++)
            {
                bool inside = ((data[g] & 1) == 0 || (data[g + 8] & 1) == 0) && ((data[g + 16] & 1) == 0 || (data[g + 24] & 1) == 0);
                for (int t = 0; t < size; t++)
                {
                    int want = t + 1;
                    if (inside) want += ((t + 1) % size + 1) * 3 + g;
                    else if (data[g + 32] > 0) want -= 100;
                    if (got[g * size + t] != want) throw new Exception($"group {g}, thread {t}: {got[g * size + t]}, expected {want}");
                }
            }
        });
    }
}
