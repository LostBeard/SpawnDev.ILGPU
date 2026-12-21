using System;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 2026-10-25 (SpawnDev.Codecs, found by Geordi): `view.CopyFromCPU(ref data[0], n)` uploaded the wrong bytes about
    // once in 4,550 CUDA uploads while another process loaded every core. The synchronous `ref T` overloads of
    // CopyFromCPU / CopyToCPU passed Unsafe.AsPointer(ref data) to the driver without pinning; the copy runs in a
    // P/Invoke (preemptive mode), where a compacting GC may move the managed array, so the driver read (or wrote)
    // memory the array no longer occupied. Fix: both overloads pin the data until the copy is consumed, like the
    // Span overloads. This test uploads and downloads fresh arrays through the ref overloads while another thread
    // forces blocking compacting collections. Desktop only: the browser backends copy synchronously in managed code.
    public abstract partial class BackendTestBase
    {
        [TestMethod(Timeout = 120000)]
        public async Task HostCopy_RefOverloads_UnderCompactingGc_CopyTheRightBytes() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm)
                throw new UnsupportedTestException("Browser backends copy host data synchronously in managed code (no P/Invoke, no second thread).");

            // Bounded by time: 20 s, at least 10 iterations (~800-1,000 run in 20 s). With collections back to back and nothing allocated between them,
            // an iteration took ~1 s (200 = ~220 s alone, 1,199 s of a 1,200 s limit in the 5.4.92 gate). Red checks 2026-12-21: download unpinned fails at
            // iteration 1, upload unpinned at iteration 21 (only with the junk fill below).
            const int maxIterations = 3000;
            const int minIterations = 10;
            var budget = TimeSpan.FromSeconds(20);
            const int length = 64 * 1024;
            using var deviceBuf = accelerator.Allocate1D<byte>(length);
            ArrayView<byte> view = deviceBuf.View;
            var check = new byte[length];

            using var stop = new CancellationTokenSource();
            var collector = Task.Run(() =>
            {
                while (!stop.IsCancellationRequested)
                {
                    // The fresh arrays live in gen 0, and a compacting gen 0 collection is what moves them.
                    GC.Collect(0, GCCollectionMode.Forced, blocking: true, compacting: true);
                    // overwrite the space the collection freed: an array it moved still has its old bytes there, so a copy through a stale
                    // pointer read the right bytes and an unpinned UPLOAD passed (red check 2026-12-21: CopyFromCPU unpinned, 10 / 10 passed)
                    var junk = new byte[length];
                    junk.AsSpan().Fill(0xEE);
                    GC.KeepAlive(junk);
                    Thread.Yield();
                }
            });
            var clock = System.Diagnostics.Stopwatch.StartNew();
            int done = 0, gc0 = GC.CollectionCount(0);
            var tFill = new System.Diagnostics.Stopwatch(); var tCopy = new System.Diagnostics.Stopwatch(); var tCheck = new System.Diagnostics.Stopwatch();
            try
            {
                for (int it = 0; it < maxIterations && (it < minIterations || clock.Elapsed < budget); it++)
                {
                    // Garbage first, so the fresh array sits behind dead objects and a compaction moves it.
                    for (int g = 0; g < 8; g++) GC.KeepAlive(new byte[1024 + g]);
                    tFill.Start();
                    var upload = new byte[length];
                    byte seed = (byte)(it * 31 + 7);
                    for (int k = 0; k < length; k++) upload[k] = (byte)(seed + k * 13);
                    tFill.Stop();

                    tCopy.Start();
                    view.CopyFromCPU(ref upload[0], length);
                    view.CopyToCPU(new Span<byte>(check));
                    tCopy.Stop();
                    tCheck.Start();
                    for (int k = 0; k < length; k++)
                        if (check[k] != upload[k])
                            throw new Exception($"CopyFromCPU(ref) on {BackendName}, iteration {it}, byte {k}: device has {check[k]}, uploaded {upload[k]}");

                    tCheck.Stop();
                    for (int g = 0; g < 8; g++) GC.KeepAlive(new byte[1024 + g]);
                    var download = new byte[length];
                    tCopy.Start();
                    view.CopyToCPU(ref download[0], length);
                    tCopy.Stop();
                    tCheck.Start();
                    for (int k = 0; k < length; k++)
                        if (download[k] != upload[k])
                            throw new Exception($"CopyToCPU(ref) on {BackendName}, iteration {it}, byte {k}: got {download[k]}, expected {upload[k]}");
                    tCheck.Stop();
                    done++;
                }
            }
            finally
            {
                stop.Cancel();
                await collector;
            }
            Console.WriteLine($"[report] HostCopyUnderGc {BackendName}: {done} iterations in {clock.Elapsed.TotalSeconds:F1} s, gen0 collections {GC.CollectionCount(0) - gc0}, " +
                $"fill {tFill.Elapsed.TotalSeconds:F1} s, copies {tCopy.Elapsed.TotalSeconds:F1} s, checks {tCheck.Elapsed.TotalSeconds:F1} s, heap {GC.GetTotalMemory(false) / (1 << 20)} MB");
        });
    }
}
