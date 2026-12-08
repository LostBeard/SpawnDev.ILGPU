using System;
using System.Diagnostics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // What a WRITTEN byte view costs on WebGPU (Geordi, 2026-12-07): every ArrayView<byte> a kernel stores to is declared
    // array<atomic<u32>>, so its stores are atomicOr + atomicAnd and every LOAD from it is an atomicLoad. Codecs' WebP stages run
    // their per-pixel prediction / reconstruction loops on such a per-macroblock byte scratch and measure 3-6x slower than PTX.
    // Same work on a byte scratch and on an int scratch (plain array<i32>), each thread on its own region: the ratio is what
    // a non-atomic path for word-exclusive byte stores could win. REPORTS, does not gate on time; checks both results exactly.
    public abstract partial class BackendTestBase
    {
        const int ScratchPerThread = 256, ScratchRounds = 8, ChaseRounds = 512;   // chase: enough steps that the kernel, not the browser's ~2 ms submit+wait floor, is timed

        static void SubWordScratchByteKernel(Index1D t, ArrayView<byte> s, ArrayView<int> o)
        {
            int b = t * ScratchPerThread;
            int acc = 0;
            for (int r = 0; r < ScratchRounds; r++)
                for (int j = 0; j < ScratchPerThread; j++)
                {
                    int v = s[b + ((j * 7 + r) & (ScratchPerThread - 1))] + j + r;
                    s[b + j] = (byte)v;
                    acc += v & 255;
                }
            o[t] = acc;
        }

        static void SubWordScratchIntKernel(Index1D t, ArrayView<int> s, ArrayView<int> o)
        {
            int b = t * ScratchPerThread;
            int acc = 0;
            for (int r = 0; r < ScratchRounds; r++)
                for (int j = 0; j < ScratchPerThread; j++)
                {
                    int v = s[b + ((j * 7 + r) & (ScratchPerThread - 1))] + j + r;
                    s[b + j] = v & 255;
                    acc += v & 255;
                }
            o[t] = acc;
        }

        // Latency-bound form (Geordi: the WebP passes are <= 22 workgroups of 16-64 lanes, each lane a serial dependent chain):
        // each load's address comes from the previous load (a pointer chase through the thread's own scratch) and a store
        // follows every step, so no access can overlap another and few warps hide nothing.
        static void SubWordChaseByteKernel(Index1D t, ArrayView<byte> s, ArrayView<int> o)
        {
            int b = t * ScratchPerThread;
            int p = 0, acc = 0;
            for (int r = 0; r < ChaseRounds; r++)
                for (int j = 0; j < ScratchPerThread; j++)
                {
                    int v = s[b + p];
                    s[b + ((p + 1) & (ScratchPerThread - 1))] = (byte)(v + j);
                    p = (v + j + r) & (ScratchPerThread - 1);
                    acc += v;
                }
            o[t] = acc;
        }

        // The byte chase with [ExclusiveWordWrites] (each thread's 256-byte region is word-aligned: no two threads share a word).
        static void SubWordChaseByteExclusiveKernel(Index1D t, [ExclusiveWordWrites] ArrayView<byte> s, ArrayView<int> o)
        {
            int b = t * ScratchPerThread;
            int p = 0, acc = 0;
            for (int r = 0; r < ChaseRounds; r++)
                for (int j = 0; j < ScratchPerThread; j++)
                {
                    int v = s[b + p];
                    s[b + ((p + 1) & (ScratchPerThread - 1))] = (byte)(v + j);
                    p = (v + j + r) & (ScratchPerThread - 1);
                    acc += v;
                }
            o[t] = acc;
        }

        static void SubWordChaseIntKernel(Index1D t, ArrayView<int> s, ArrayView<int> o)
        {
            int b = t * ScratchPerThread;
            int p = 0, acc = 0;
            for (int r = 0; r < ChaseRounds; r++)
                for (int j = 0; j < ScratchPerThread; j++)
                {
                    int v = s[b + p];
                    s[b + ((p + 1) & (ScratchPerThread - 1))] = (v + j) & 255;
                    p = (v + j + r) & (ScratchPerThread - 1);
                    acc += v;
                }
            o[t] = acc;
        }

        [TestMethod(Timeout = 120000)]
        public async Task SubWordScratchCost_LatencyBoundChase_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU || accelerator.AcceleratorType == AcceleratorType.Velocity || accelerator.AcceleratorType == AcceleratorType.Wasm)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: GPU-backend timing report");
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: the scratch loop stores several elements from one store site per thread, which transform feedback cannot capture (AcceleratorRequirements.RequiresScatterStores)");
            var kb = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(SubWordChaseByteKernel);
            var ki = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(SubWordChaseIntKernel);
            var kx = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(SubWordChaseByteExclusiveKernel);
            var report = new System.Collections.Generic.List<string>();
            foreach (int threads in new[] { 22 * 32, 64 })
            {
                var init = new byte[threads * ScratchPerThread];
                for (int i = 0; i < init.Length; i++) init[i] = (byte)(i * 13 + 5);
                var initInt = new int[init.Length];
                for (int i = 0; i < init.Length; i++) initInt[i] = init[i];
                using var sb = accelerator.Allocate1D(init);
                using var si = accelerator.Allocate1D(initInt);
                using var sx = accelerator.Allocate1D(init);
                using var ob = accelerator.Allocate1D<int>(threads);
                using var oi = accelerator.Allocate1D<int>(threads);
                using var ox = accelerator.Allocate1D<int>(threads);
                kb(threads, sb.View, ob.View);
                ki(threads, si.View, oi.View);
                kx(threads, sx.View, ox.View);
                var gb = await ob.CopyToHostAsync<int>();
                var gi = await oi.CopyToHostAsync<int>();
                var gx = await ox.CopyToHostAsync<int>();
                for (int t = 0; t < threads; t++)
                    if (gb[t] != gi[t] || gx[t] != gi[t]) throw new Exception($"{threads} threads, thread {t}: byte chase {gb[t]}, [ExclusiveWordWrites] byte chase {gx[t]}, int chase {gi[t]}");
                // fresh inputs per timed run are not needed: the chase is data-dependent either way, both kernels see the same data
                async Task<double> Time(int which)
                {
                    var best = double.MaxValue;
                    for (int rep = 0; rep < 5; rep++)
                    {
                        var sw = Stopwatch.StartNew();
                        if (which == 0) kb(threads, sb.View, ob.View); else if (which == 1) ki(threads, si.View, oi.View); else kx(threads, sx.View, ox.View);
                        await accelerator.SynchronizeAsync();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                    }
                    return best;
                }
                double byteMs = await Time(0), intMs = await Time(1), exclMs = await Time(2);
                report.Add($"{threads} threads: byte {byteMs:F2} ms, [ExclusiveWordWrites] byte {exclMs:F2} ms, int {intMs:F2} ms (byte/int {byteMs / intMs:F1}x, exclusive/int {exclMs / intMs:F1}x)");
            }
            Console.WriteLine($"[SubWordChase] {accelerator.AcceleratorType}: {ChaseRounds * ScratchPerThread} dependent load+store steps a thread (best of 5): {string.Join("; ", report)}");
        });

        [TestMethod(Timeout = 120000)]
        public async Task SubWordScratchCost_ByteVsIntScratch_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU || accelerator.AcceleratorType == AcceleratorType.Velocity || accelerator.AcceleratorType == AcceleratorType.Wasm)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: GPU-backend timing report");
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: the scratch loop stores several elements from one store site per thread, which transform feedback cannot capture (AcceleratorRequirements.RequiresScatterStores)");
            const int Threads = 8192;
            var init = new byte[Threads * ScratchPerThread];
            for (int i = 0; i < init.Length; i++) init[i] = (byte)(i * 13);
            var initInt = new int[init.Length];
            for (int i = 0; i < init.Length; i++) initInt[i] = init[i];

            var kb = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(SubWordScratchByteKernel);
            var ki = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(SubWordScratchIntKernel);
            using var sb = accelerator.Allocate1D(init);
            using var si = accelerator.Allocate1D(initInt);
            using var ob = accelerator.Allocate1D<int>(Threads);
            using var oi = accelerator.Allocate1D<int>(Threads);

            // one checked run each: same input, same result
            kb(Threads, sb.View, ob.View);
            ki(Threads, si.View, oi.View);
            var gb = await ob.CopyToHostAsync<int>();
            var gi = await oi.CopyToHostAsync<int>();
            for (int t = 0; t < Threads; t++)
                if (gb[t] != gi[t]) throw new Exception($"thread {t}: byte scratch {gb[t]}, int scratch {gi[t]}");

            async Task<double> Time(bool bytes)
            {
                var best = double.MaxValue;
                for (int rep = 0; rep < 5; rep++)
                {
                    var sw = Stopwatch.StartNew();
                    for (int n = 0; n < 4; n++)
                    {
                        if (bytes) kb(Threads, sb.View, ob.View); else ki(Threads, si.View, oi.View);
                    }
                    await accelerator.SynchronizeAsync();
                    best = Math.Min(best, sw.Elapsed.TotalMilliseconds / 4);
                }
                return best;
            }
            double byteMs = await Time(true), intMs = await Time(false);
            Console.WriteLine($"[SubWordScratch] {accelerator.AcceleratorType}: {Threads} threads x {ScratchRounds * ScratchPerThread} load+store on own scratch: " +
                $"byte view {byteMs:F2} ms, int view {intMs:F2} ms, ratio {byteMs / intMs:F1}x (best of 5)");
        });
    }
}
