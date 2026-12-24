using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Two threads that launch the same kernel at the same time. An OpenCL kernel object keeps its arguments between clSetKernelArg and the launch, so each
    // thread got some of the other's: wrong numbers, no exception (Worf, 2026-12-23: 24 of 600 launches on an Intel HD 620). Two models that work at once do this.
    public abstract partial class BackendTestBase
    {
        static void ConcurrentLaunch_FillKernel(Index1D i, ArrayView<int> a, int value) => a[i] = value;

        static void ConcurrentLaunch_SumKernel(Index1D i, ArrayView<int> target, ArrayView<int> a, ArrayView<int> b, int factor, long offset) =>
            target[i] = a[i] * factor + b[i] + (int)offset;

        /// <summary>Each of four threads has its own buffers and values, and launches 300 times on the accelerator's own stream and 300 times on one of its own.</summary>
        [TestMethod]
        public async Task ConcurrentLaunches_OfOneKernel_KeepTheirArguments() => await RunTest(async accelerator =>
        {
            if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("a page has one thread");
            const int Length = 1024, Launches = 300, Threads = 4;
            var fill = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(ConcurrentLaunch_FillKernel);
            var sum = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, long>(ConcurrentLaunch_SumKernel);
            foreach (bool ownStream in new[] { false, true })
            {
                int wrong = 0;
                string? first = null;
                using var start = new Barrier(Threads);
                void Work(int id)
                {
                    var stream = ownStream ? accelerator.CreateStream() : accelerator.DefaultStream;
                    using var a = accelerator.Allocate1D<int>(Length);
                    using var b = accelerator.Allocate1D<int>(Length);
                    using var c = accelerator.Allocate1D<int>(Length);
                    var got = new int[Length];
                    if (!start.SignalAndWait(TimeSpan.FromSeconds(10))) throw new Exception("another thread failed before the start");
                    for (int n = 0; n < Launches; n++)
                    {
                        int x = id * 10_000 + n, y = id * 7 + n, factor = id + 2;
                        long offset = id * 1_000_000L;
                        fill(stream, Length, a.View, x);
                        fill(stream, Length, b.View, y);
                        sum(stream, Length, c.View, a.View, b.View, factor, offset);
                        c.View.CopyToCPU(stream, got);
                        stream.Synchronize();
                        int expected = x * factor + y + (int)offset, at = Array.FindIndex(got, v => v != expected);
                        if (at < 0) continue;
                        if (Interlocked.Increment(ref wrong) == 1) first = $"thread {id}, launch {n}: [{at}] is {got[at]}, expected {expected}";
                    }
                    if (ownStream) stream.Dispose();
                }
                await Task.WhenAll(Enumerable.Range(1, Threads).Select(id => Task.Factory.StartNew(() => Work(id), TaskCreationOptions.LongRunning)));
                if (wrong > 0)
                    throw new Exception($"{wrong} of {Threads * Launches} launches are wrong ({(ownStream ? "a stream each" : "one stream")}); first: {first}");
            }
        });
    }
}
