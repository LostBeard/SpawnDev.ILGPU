using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs), 2026-12-07: a `return` inside a loop plus later early returns multiplied the WGSL: the same work is 5.4k
    // characters with no early return and 48k with both (Codecs' Opus AssembleKernel: 437k vs 24k with one exit; CELT stages
    // 0.5-0.9M; first use in Chrome tens of seconds). These kernels are his repro; each must compute the same answer on every
    // backend, and on WebGPU the shapes with early returns must not repeat the shared tail.
    public abstract partial class BackendTestBase
    {
        static int EarlyReturnWork(ArrayView<int> a, int k)
        {
            int s = 0;
            for (int i = 0; i < a.IntLength; i++) s += a[i] * (i + k);
            return s;
        }

        static void EarlyReturns0Kernel(Index1D _, ArrayView<int> a, ArrayView<int> o, int x)
        {
            int s = EarlyReturnWork(a, 1); s += EarlyReturnWork(a, 2); s += EarlyReturnWork(a, 3); s += EarlyReturnWork(a, 4); o[0] = s;
        }

        static void EarlyReturnInLoopKernel(Index1D _, ArrayView<int> a, ArrayView<int> o, int x)
        {
            for (int i = 0; i < x; i++) if (a[i] < 0) { o[0] = -3; return; }
            int s = EarlyReturnWork(a, 1); s += EarlyReturnWork(a, 2); s += EarlyReturnWork(a, 3); s += EarlyReturnWork(a, 4); o[0] = s;
        }

        static void EarlyReturnInBranchesKernel(Index1D _, ArrayView<int> a, ArrayView<int> o, int x)
        {
            int ptr = 0, tot = 0;
            if (x == 1) { tot = a[0] + 1; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
            else if (x == 2)
            {
                if (a[1] == a[0]) { tot = 2 * a[0]; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
                else { tot = a[0] + a[1]; if (tot > 9) { o[0] = -2; return; } ptr = 2; }
            }
            int s = EarlyReturnWork(a, 1); s += EarlyReturnWork(a, 2); s += EarlyReturnWork(a, 3); s += EarlyReturnWork(a, 4); o[ptr] = s + tot;
        }

        static void EarlyReturnInLoopAndBranchesKernel(Index1D _, ArrayView<int> a, ArrayView<int> o, int x)
        {
            for (int i = 0; i < x; i++) if (a[i] < 0) { o[0] = -3; return; }
            int ptr = 0, tot = 0;
            if (x == 1) { tot = a[0] + 1; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
            else if (x == 2)
            {
                if (a[1] == a[0]) { tot = 2 * a[0]; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
                else { tot = a[0] + a[1]; if (tot > 9) { o[0] = -2; return; } ptr = 2; }
            }
            if (x > 2) { tot += 2; if (tot > 9) { o[0] = -2; return; } ptr += 3; }
            int s = EarlyReturnWork(a, 1); s += EarlyReturnWork(a, 2); s += EarlyReturnWork(a, 3); s += EarlyReturnWork(a, 4); o[ptr] = s + tot;
        }

        // Host oracles, line for line.
        static int EarlyReturnWorkHost(int[] a, int k) { int s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * (i + k); return s; }
        static int EarlyReturnTailHost(int[] a) => EarlyReturnWorkHost(a, 1) + EarlyReturnWorkHost(a, 2) + EarlyReturnWorkHost(a, 3) + EarlyReturnWorkHost(a, 4);

        static void EarlyReturnBranchesHost(int[] a, int[] o, int x, int ptr0, int tot0, bool withTail3)
        {
            int ptr = ptr0, tot = tot0;
            if (x == 1) { tot = a[0] + 1; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
            else if (x == 2)
            {
                if (a[1] == a[0]) { tot = 2 * a[0]; if (tot > 9) { o[0] = -2; return; } ptr = 1; }
                else { tot = a[0] + a[1]; if (tot > 9) { o[0] = -2; return; } ptr = 2; }
            }
            if (withTail3 && x > 2) { tot += 2; if (tot > 9) { o[0] = -2; return; } ptr += 3; }
            o[ptr] = EarlyReturnTailHost(a) + tot;
        }

        static int[] EarlyReturnHost(string kernel, int[] a, int x)
        {
            var o = new int[8];
            bool loop = kernel.Contains("InLoop"), branches = kernel.Contains("Branches");
            if (loop)
                for (int i = 0; i < x; i++) if (a[i] < 0) { o[0] = -3; return o; }
            if (!branches) { o[0] = EarlyReturnTailHost(a); return o; }
            EarlyReturnBranchesHost(a, o, x, 0, 0, withTail3: loop);
            return o;
        }

        /// <summary>
        /// Every exit of the four shapes (the in-loop return, each branch's return, each `ptr` the fall-through writes) against
        /// the host, on every backend. On WebGPU the shape with both kinds of early return must emit the four Work loops once
        /// each (48,059 characters and 32 copies of them before the fix; 10,777 after).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task EarlyReturnDuplication_AllExits_MatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                var method = typeof(BackendTestBase).GetMethod(nameof(EarlyReturnInLoopAndBranchesKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static);
                var wgsl = ShaderCompiler.Generate(method!, CapabilityProfiles.WebGPUBaseline).Source ?? "";
                int loops = 0, i = 0;
                while ((i = wgsl.IndexOf("loop {", i, StringComparison.Ordinal)) >= 0) { loops++; i += 6; }
                if (loops != 5)
                    throw new Exception($"EarlyReturnInLoopAndBranchesKernel: {loops} WGSL loops, expected 5 (the early-return loop + the 4 Work loops once each); {wgsl.Length} characters");
            }

            const int n = 64;
            var baseData = new int[n];
            for (int k = 0; k < n; k++) baseData[k] = (k * 7 + 3) % 5;   // 0..4: small, non-negative
            var cases = new System.Collections.Generic.List<(string Name, int[] A, int X)>();
            foreach (int x in new[] { 0, 1, 2, 3, 6 })
            {
                cases.Add(($"x={x}", (int[])baseData.Clone(), x));                       // fall-through, ptr by x
                var eq = (int[])baseData.Clone(); eq[0] = 2; eq[1] = 2;
                cases.Add(($"x={x} a0==a1", eq, x));                                    // x==2: the equal arm
                var big = (int[])baseData.Clone(); big[0] = 9; big[1] = 4;
                cases.Add(($"x={x} big", big, x));                                      // tot > 9 returns
                var bigEq = (int[])baseData.Clone(); bigEq[0] = 5; bigEq[1] = 5;
                cases.Add(($"x={x} bigEq", bigEq, x));                                  // x==2 equal arm returns
                var neg = (int[])baseData.Clone(); neg[System.Math.Max(0, System.Math.Min(x, n) - 1)] = -1;
                cases.Add(($"x={x} neg", neg, x));                                      // the in-loop return (x > 0)
            }

            var kernels = new (string Name, Action<Index1D, ArrayView<int>, ArrayView<int>, int> Kernel)[]
            {
                (nameof(EarlyReturns0Kernel), accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(EarlyReturns0Kernel)),
                (nameof(EarlyReturnInLoopKernel), accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(EarlyReturnInLoopKernel)),
                (nameof(EarlyReturnInBranchesKernel), accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(EarlyReturnInBranchesKernel)),
                (nameof(EarlyReturnInLoopAndBranchesKernel), accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(EarlyReturnInLoopAndBranchesKernel)),
            };
            var seen = new System.Collections.Generic.HashSet<string>();
            foreach (var (kname, kernel) in kernels)
                foreach (var (cname, data, x) in cases)
                {
                    using var dA = accelerator.Allocate1D(data);
                    using var dO = accelerator.Allocate1D<int>(8); dO.MemSetToZero();     // a new buffer holds anything on CUDA and OpenCL
                    kernel(1, dA.View, dO.View, x);
                    var got = await dO.CopyToHostAsync<int>();
                    var want = EarlyReturnHost(kname, data, x);
                    for (int t = 0; t < 8; t++)
                        if (got[t] != want[t])
                            throw new Exception($"{kname} {cname}: o[{t}] = {got[t]}, host {want[t]}");
                    if (kname == nameof(EarlyReturnInLoopAndBranchesKernel))
                        seen.Add(want[0] == -3 ? "loop return" : want[0] == -2 ? "branch return" : $"ptr {System.Array.FindIndex(want, v => v != 0)}");
                }
            // the data must reach every exit of the combined shape: the loop return, a branch return, and ptr 0-3 (x 0, 1, 2, >2)
            foreach (var exit in new[] { "loop return", "branch return", "ptr 0", "ptr 1", "ptr 2", "ptr 3" })
                if (!seen.Contains(exit))
                    throw new Exception($"the cases never reached '{exit}' of EarlyReturnInLoopAndBranchesKernel (reached: {string.Join(", ", seen)})");
        });
    }
}
