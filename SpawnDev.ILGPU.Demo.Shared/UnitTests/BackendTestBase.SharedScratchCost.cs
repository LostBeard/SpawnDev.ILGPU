using System;
using System.Diagnostics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs WebP, 2026-12-08): after [ExclusiveWordWrites] the RD stages are still ~2.4x CUDA on WebGPU, matching the
    // latency gap of plain int scratch in global memory. Does a per-lane scratch in WORKGROUP memory (var<workgroup>) close it?
    // Same dependent pointer chase as SubWordScratchCost, 22 groups x 32 lanes (his regime), each lane on its own 64-int region,
    // in shared vs global memory. REPORTS, does not gate on time; checks both results exactly.
    public abstract partial class BackendTestBase
    {
        const int SharedChaseLanes = 32, SharedChaseRegion = 64, SharedChaseRounds = 2048;

        static void SharedScratchChaseKernel(ArrayView<int> init, ArrayView<int> o)
        {
            var sh = SharedMemory.Allocate<int>(SharedChaseLanes * SharedChaseRegion);
            int l = Group.IdxX, g = Grid.IdxX;
            int b = l * SharedChaseRegion;
            int gb = (g * SharedChaseLanes + l) * SharedChaseRegion;
            for (int k = 0; k < SharedChaseRegion; k++) sh[b + k] = init[gb + k];
            Group.Barrier();
            int p = 0, acc = 0;
            for (int r = 0; r < SharedChaseRounds; r++)
                for (int j = 0; j < SharedChaseRegion; j++)
                {
                    int v = sh[b + p];
                    sh[b + ((p + 1) & (SharedChaseRegion - 1))] = (v + j) & 255;
                    p = (v + j + r) & (SharedChaseRegion - 1);
                    acc += v;
                }
            o[g * SharedChaseLanes + l] = acc;
        }

        static void GlobalScratchChaseKernel(ArrayView<int> s, ArrayView<int> o)
        {
            int l = Group.IdxX, g = Grid.IdxX;
            int b = (g * SharedChaseLanes + l) * SharedChaseRegion;
            int p = 0, acc = 0;
            for (int r = 0; r < SharedChaseRounds; r++)
                for (int j = 0; j < SharedChaseRegion; j++)
                {
                    int v = s[b + p];
                    s[b + ((p + 1) & (SharedChaseRegion - 1))] = (v + j) & 255;
                    p = (v + j + r) & (SharedChaseRegion - 1);
                    acc += v;
                }
            o[g * SharedChaseLanes + l] = acc;
        }

        [TestMethod(Timeout = 120000)]
        public async Task SharedScratchCost_SharedVsGlobalChase_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity or AcceleratorType.Wasm or AcceleratorType.WebGL)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: GPU-backend timing report (shared memory)");
            const int groups = 22, threads = groups * SharedChaseLanes;
            var init = new int[threads * SharedChaseRegion];
            for (int i = 0; i < init.Length; i++) init[i] = (i * 13 + 5) & 255;
            var ks = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SharedScratchChaseKernel);
            var kg = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(GlobalScratchChaseKernel);
            var cfg = new KernelConfig(groups, SharedChaseLanes);
            using var dInit = accelerator.Allocate1D(init);
            using var dGlobal = accelerator.Allocate1D(init);
            using var os = accelerator.Allocate1D<int>(threads);
            using var og = accelerator.Allocate1D<int>(threads);
            ks(cfg, dInit.View, os.View);
            kg(cfg, dGlobal.View, og.View);
            var gs = await os.CopyToHostAsync<int>();
            var gg = await og.CopyToHostAsync<int>();
            for (int t = 0; t < threads; t++)
                if (gs[t] != gg[t]) throw new Exception($"thread {t}: shared chase {gs[t]}, global chase {gg[t]}");
            async Task<double> Time(bool shared)
            {
                double best = double.MaxValue;
                for (int rep = 0; rep < 5; rep++)
                {
                    if (!shared) dGlobal.CopyFromCPU(init);   // same starting data every timed run
                    var sw = Stopwatch.StartNew();
                    if (shared) ks(cfg, dInit.View, os.View); else kg(cfg, dGlobal.View, og.View);
                    await accelerator.SynchronizeAsync();
                    best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                }
                return best;
            }
            double sharedMs = await Time(true), globalMs = await Time(false);
            Console.WriteLine($"[SharedChase] {accelerator.AcceleratorType}: {groups} groups x {SharedChaseLanes} lanes, {SharedChaseRounds * SharedChaseRegion} dependent load+store steps a lane (best of 5): " +
                $"shared {sharedMs:F2} ms, global {globalMs:F2} ms, global/shared {globalMs / sharedMs:F1}x");
        });
    }
}
