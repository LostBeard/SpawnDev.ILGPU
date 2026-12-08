using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs VP8L, 2026-12-08, Dawn/Tint offline): a break / continue in the MIDDLE of a loop body whose condition reads
    // read_write storage (uniform in fact: the same value for every thread) was emitted plain when the loop has a barrier, and
    // Tint rejected the module ("'workgroupBarrier' must only be called from uniform control flow ... reading from read_write
    // storage buffer may result in a non-uniform value"). Only the loop HEADER's exit had the uniform flag. Codecs' four VP8L
    // group kernels never ran on browser WebGPU. On WebGPU a rejected module fails the dispatch, so these run on every lane.
    public abstract partial class BackendTestBase
    {
        // Geordi's minimal shape: barrier, then a mid-body break on a value from memory.
        static void MidBodyBreakAfterBarrierKernel(ArrayView<int> p, ArrayView<int> o)
        {
            var sh = SharedMemory.Allocate<int>(64);
            int n = p[0];
            int i = 0, acc = 0;
            while (true)
            {
                sh[Group.IdxX] = i + Group.IdxX;
                Group.Barrier();
                acc += sh[(Group.IdxX + 1) & 63];
                Group.Barrier();
                if (i == n) break;
                i++;
            }
            o[Grid.GlobalIndex.X] = acc * 1000 + i;
        }

        // continue that skips the rest of the iteration (a barrier after it) on a value from memory.
        static void MidBodyContinueKernel(ArrayView<int> p, ArrayView<int> o)
        {
            var sh = SharedMemory.Allocate<int>(64);
            int n = p[0], skipEvery = p[1];
            int acc = 0;
            for (int i = 0; i < n; i++)
            {
                if (p[2 + (i & 3)] == skipEvery) continue;
                sh[Group.IdxX] = i * 3 + Group.IdxX;
                Group.Barrier();
                acc += sh[(Group.IdxX + 5) & 63];
                Group.Barrier();
            }
            o[Grid.GlobalIndex.X] = acc;
        }

        // A TRUE mid-body exit: the loop has its own header condition, a barrier, then a break on a memory value, then more
        // work with a barrier (Geordi's VP8L shape: `if (s == maxS) break;` with maxS from job[5]).
        static void MidBodyBreakInForKernel(ArrayView<int> p, ArrayView<int> o)
        {
            var sh = SharedMemory.Allocate<int>(64);
            int n = p[0], stop = p[1];
            int acc = 0, i = 0;
            for (; i < n; i++)
            {
                sh[Group.IdxX] = i + Group.IdxX;
                Group.Barrier();
                if (p[2 + (i & 3)] == stop && i >= 3) break;
                acc += sh[(Group.IdxX + 2) & 63];
                Group.Barrier();
            }
            o[Grid.GlobalIndex.X] = acc * 1000 + i;
        }

        static int MidBodyHostBreakInFor(int[] p, int l)
        {
            int acc = 0, i = 0;
            for (; i < p[0]; i++)
            {
                if (p[2 + (i & 3)] == p[1] && i >= 3) break;
                acc += i + ((l + 2) & 63);
            }
            return acc * 1000 + i;
        }

        static int MidBodyHostBreak(int n, int l)
        {
            int i = 0, acc = 0;
            while (true) { acc += i + ((l + 1) & 63); if (i == n) break; i++; }
            return acc * 1000 + i;
        }

        static int MidBodyHostContinue(int[] p, int l)
        {
            int acc = 0;
            for (int i = 0; i < p[0]; i++)
            {
                if (p[2 + (i & 3)] == p[1]) continue;
                acc += i * 3 + ((l + 5) & 63);
            }
            return acc;
        }

        [TestMethod(Timeout = 120000)]
        public async Task MidBodyLoopExit_OnMemoryValue_WithBarriers_CompilesAndMatchesHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: no group barriers with more than one thread per group");
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                // the true mid-body break must take its condition from invocation 0 (the other two kernels' exits are lowered to
                // a header break / an ordinary if, which had the uniform path already; they run below as regression guards)
                var m = typeof(BackendTestBase).GetMethod(nameof(MidBodyBreakInForKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
                var wgsl = ShaderCompiler.Generate(m, CapabilityProfiles.WebGPUBaseline, null, explicitlyGrouped: true).Source ?? "";
                if (!wgsl.Contains("workgroupUniformLoad(&_uf_if_", StringComparison.Ordinal))
                    throw new Exception("MidBodyBreakInForKernel: the mid-body loop exit on a memory value is not taken through workgroupUniformLoad (Tint rejects the module)");
            }
            const int groups = 3, lanes = 64;
            var cfg = new KernelConfig(groups, lanes);
            var kb = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(MidBodyBreakAfterBarrierKernel);
            var kc = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(MidBodyContinueKernel);
            var kf = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(MidBodyBreakInForKernel);
            foreach (int n in new[] { 0, 5, 17 })
            {
                var pv = new[] { n, 7, 1, 7, 3, 7 };
                using var p = accelerator.Allocate1D(pv);
                using var o1 = accelerator.Allocate1D<int>(groups * lanes);
                using var o2 = accelerator.Allocate1D<int>(groups * lanes);
                using var o3 = accelerator.Allocate1D<int>(groups * lanes);
                kb(cfg, p.View, o1.View);
                kc(cfg, p.View, o2.View);
                kf(cfg, p.View, o3.View);
                var g1 = await o1.CopyToHostAsync<int>(); var g2 = await o2.CopyToHostAsync<int>(); var g3 = await o3.CopyToHostAsync<int>();
                for (int t = 0; t < groups * lanes; t++)
                {
                    int l = t % lanes;
                    if (g1[t] != MidBodyHostBreak(n, l)) throw new Exception($"break, n={n}, thread {t}: {g1[t]}, host {MidBodyHostBreak(n, l)}");
                    if (g2[t] != MidBodyHostContinue(pv, l)) throw new Exception($"continue, n={n}, thread {t}: {g2[t]}, host {MidBodyHostContinue(pv, l)}");
                    if (g3[t] != MidBodyHostBreakInFor(pv, l)) throw new Exception($"break in for, n={n}, thread {t}: {g3[t]}, host {MidBodyHostBreakInFor(pv, l)}");
                }
            }
        });
    }
}
