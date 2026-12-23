using System;
using System.Diagnostics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Host cost of one kernel launch (Geordi, 2026-12-07): Codecs' lossy WebP encodes a warm 512x352 frame in 1,362 tiny dispatches
    // (5 stage kernels per macroblock diagonal, explicitly grouped, ~7 views that are the same every launch + 2 ints that change).
    // Chrome (RTX 4070): ~128 us a dispatch, CUDA ~43 us; pacing (flush / sync frequency) does not change it, so it is host work per
    // launch. This reproduces the shape and reports wall time per launch and the WebGPU phase split. REPORTS, does not gate on time.
    public abstract partial class BackendTestBase
    {
        static void LaunchCost7Kernel(ArrayView<int> a, ArrayView<int> b, ArrayView<int> c, ArrayView<int> d,
            ArrayView<int> e, ArrayView<int> f, ArrayView<int> o, int p, int q)
        {
            int i = Grid.GlobalIndex.X;
            o[i] = a[i] + b[i] * p + c[i] - d[i] + e[i] * q + f[i];
        }

        static void LaunchCost1Kernel(ArrayView<int> o, int p, int q)
        {
            int i = Grid.GlobalIndex.X;
            o[i] = o[i] + p * q;
        }

        [TestMethod(Timeout = 120000)]
        public async Task LaunchCost_TinyExplicitlyGrouped_PerDispatchReport() => await RunTest(async accelerator =>
        {
            const int Threads = 64, Launches = 1024;
            var bufs = new MemoryBuffer1D<int, Stride1D.Dense>[7];
            for (int k = 0; k < bufs.Length; k++)
            {
                var init = new int[Threads];
                for (int i = 0; i < Threads; i++) init[i] = i + k;
                bufs[k] = accelerator.Allocate1D(init);
            }
            try
            {
                var k7 = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(LaunchCost7Kernel);
                var k1 = accelerator.LoadStreamKernel<ArrayView<int>, int, int>(LaunchCost1Kernel);
                var cfg = new KernelConfig(1, Threads);

                // warm: compile + first-dispatch costs out of the window
                k7(cfg, bufs[0].View, bufs[1].View, bufs[2].View, bufs[3].View, bufs[4].View, bufs[5].View, bufs[6].View, 1, 1);
                k1(cfg, bufs[6].View, 1, 1);
                await accelerator.SynchronizeAsync();

                async Task<(double LaunchUs, double DrainUs)> Measure(bool seven)
                {
                    var sw = Stopwatch.StartNew();
                    for (int n = 0; n < Launches; n++)
                    {
                        if (seven) k7(cfg, bufs[0].View, bufs[1].View, bufs[2].View, bufs[3].View, bufs[4].View, bufs[5].View, bufs[6].View, n, n + 1);
                        else k1(cfg, bufs[6].View, n, n + 1);
                        if ((n & 63) == 63) accelerator.Flush();
                    }
                    double launchMs = sw.Elapsed.TotalMilliseconds;
                    await accelerator.SynchronizeAsync();
                    double totalMs = sw.Elapsed.TotalMilliseconds;
                    return (launchMs * 1000.0 / Launches, (totalMs - launchMs) * 1000.0 / Launches);
                }

                // 5 rounds each, alternating: the first rounds carry the browser runtime's warm-up (interpreter tiering), so the
                // steady state is the later rounds, not one number
                var rounds7 = new System.Collections.Generic.List<string>();
                var rounds1 = new System.Collections.Generic.List<string>();
                for (int r = 0; r < 5; r++)
                {
                    var s7 = await Measure(true);
                    var s1 = await Measure(false);
                    rounds7.Add($"{s7.LaunchUs:F1}+{s7.DrainUs:F1}");
                    rounds1.Add($"{s1.LaunchUs:F1}+{s1.DrainUs:F1}");
                }
                Console.WriteLine($"[LaunchCost] {accelerator.AcceleratorType}: us/launch host+drain per round ({Launches} launches, flush every 64): " +
                    $"7 views + 2 ints [{string.Join(", ", rounds7)}]; 1 view + 2 ints [{string.Join(", ", rounds1)}]");

                if (accelerator is WebGPUAccelerator)
                {
                    // the argument layout reused (default) and worked out at every launch, alternating in this same warm run
                    var on = new System.Collections.Generic.List<string>();
                    var off = new System.Collections.Generic.List<string>();
                    bool prevReuse = WebGPUBackend.ReuseArgumentLayout;
                    try
                    {
                        for (int r = 0; r < 4; r++)
                        {
                            WebGPUBackend.ReuseArgumentLayout = false;
                            off.Add($"{(await Measure(true)).LaunchUs:F1}");
                            WebGPUBackend.ReuseArgumentLayout = true;
                            on.Add($"{(await Measure(true)).LaunchUs:F1}");
                        }
                    }
                    finally { WebGPUBackend.ReuseArgumentLayout = prevReuse; }
                    var directOn = new System.Collections.Generic.List<string>();
                    var directOff = new System.Collections.Generic.List<string>();
                    bool prevDirect = WebGPUBackend.DirectLaunch;
                    try
                    {
                        for (int r = 0; r < 4; r++)
                        {
                            WebGPUBackend.DirectLaunch = false;
                            directOff.Add($"{(await Measure(true)).LaunchUs:F1}/{(await Measure(false)).LaunchUs:F1}");
                            WebGPUBackend.DirectLaunch = true;
                            directOn.Add($"{(await Measure(true)).LaunchUs:F1}/{(await Measure(false)).LaunchUs:F1}");
                        }
                    }
                    finally { WebGPUBackend.DirectLaunch = prevDirect; }
                    Console.WriteLine($"[LaunchCost] WebGPU direct launch, us/launch (7 views / 1 view): on [{string.Join(", ", directOn)}], off [{string.Join(", ", directOff)}]");
                    Console.WriteLine($"[LaunchCost] WebGPU argument layout, us/launch (7 views): reused [{string.Join(", ", on)}], every launch [{string.Join(", ", off)}]");

                    WebGPUBackend.EnableDispatchProfiling = true;
                    try
                    {
                        WebGPUBackend.ResetDispatchProfiling();
                        await Measure(true);
                        long cnt = WebGPUBackend.ProfileCpuDispatchCount;
                        double sr = WebGPUBackend.ProfileCpuShaderResolveMs, ab = WebGPUBackend.ProfileCpuArgBuildMs,
                            bg = WebGPUBackend.ProfileCpuBindGroupMs, en = WebGPUBackend.ProfileCpuEncodeMs;
                        double per(double ms) => cnt > 0 ? ms * 1000.0 / cnt : 0;
                        Console.WriteLine($"[LaunchCost] WebGPU phases per dispatch (7 views, profiled, n={cnt}): shaderResolve {per(sr):F1} us, argPrep {per(ab):F1} us, " +
                            $"bindGroup {per(bg):F1} us (createBindGroup {per(WebGPUBackend.ProfileCpuBindGroupCreateMs):F1}), encode {per(en):F1} us, sum {per(sr + ab + bg + en):F1} us | " +
                            $"argPrep split: expand {per(WebGPUBackend.ProfileCpuArgsSplitMs[0]):F1}, views {per(WebGPUBackend.ProfileCpuArgsSplitMs[1]):F1}, scalars {per(WebGPUBackend.ProfileCpuArgsSplitMs[2]):F1} us | " +
                            $"batch submits {WebGPUBackend.ProfileBatchSubmitCount} = {WebGPUBackend.ProfileBatchSubmitMs:F1} ms | alloc {(cnt > 0 ? WebGPUBackend.ProfileCpuAllocBytes / cnt : 0)} B/dispatch");
                    }
                    finally
                    {
                        WebGPUBackend.EnableDispatchProfiling = false;
                        WebGPUBackend.ResetDispatchProfiling();
                    }
                }

                // the scalars of each launch reach the kernel: one more launch with known p, q, compared exactly
                k7(cfg, bufs[0].View, bufs[1].View, bufs[2].View, bufs[3].View, bufs[4].View, bufs[5].View, bufs[6].View, 3, 5);
                var o = await bufs[6].CopyToHostAsync<int>();
                for (int i = 0; i < Threads; i++)
                {
                    int want = (i + 0) + (i + 1) * 3 + (i + 2) - (i + 3) + (i + 4) * 5 + (i + 5);
                    if (o[i] != want) throw new Exception($"o[{i}] = {o[i]}, expected {want}");
                }
            }
            finally
            {
                foreach (var b in bufs) b.Dispose();
            }
        });
    }
}
