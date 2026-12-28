using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>How Velocity starts its launches: every thread runs once however short the launch, and what a launch costs beside its work.</summary>
public class VelocityLaunchTests
{
    static void CountKernel(Index1D i, ArrayView<int> runs) => runs[i]++;

    static void ScaleKernel(Index1D i, ArrayView<float> v) => v[i] = v[i] * 0.5f + 1f;

    static void WaitMicroseconds(double time)
    {
        long end = Stopwatch.GetTimestamp() + (long)(time * 1e-6 * Stopwatch.Frequency);
        while (Stopwatch.GetTimestamp() < end) Thread.SpinWait(4);
    }

    static VelocityAccelerator Open(Context context)
    {
        var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        return accelerator;
    }

    // Launches of all sizes at once after each other and after pauses around the time a worker waits before it sleeps (100 us)
    [TestMethod]
    public async Task VelocityLaunches_ManyShortOnes_RunEveryThreadOnce()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        using var accelerator = Open(context);
        const int most = 300;
        using var runs = accelerator.Allocate1D<int>(most);
        runs.MemSetToZero();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CountKernel);
        var expected = new int[most];
        var random = new Random(3);
        for (int round = 0; round < 60; round++)
        {
            for (int launch = 0; launch < 1000; launch++)
            {
                int threads = random.Next(1, most + 1);
                kernel(threads, runs.View);
                for (int i = 0; i < threads; i++) expected[i]++;
                if ((launch & 7) == 0) WaitMicroseconds(random.Next(0, 240));
            }
            await accelerator.SynchronizeAsync();
            var got = await runs.CopyToHostAsync<int>();
            for (int i = 0; i < most; i++)
                if (got[i] != expected[i]) throw new Exception($"after {(round + 1) * 1000} launches thread {i} ran {got[i]} times, expected {expected[i]}");
        }
    }

    // Accelerators are opened, used and closed while their workers wait, sleep or have never run
    [TestMethod]
    public async Task VelocityLaunches_AcceleratorsCloseAtAnyTime()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        var random = new Random(4);
        for (int round = 0; round < 60; round++)
        {
            using var accelerator = Open(context);
            using var runs = accelerator.Allocate1D<int>(100);
            runs.MemSetToZero();
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CountKernel);
            for (int launch = 0; launch < round % 4; launch++) kernel(100, runs.View);
            await accelerator.SynchronizeAsync();
            var got = await runs.CopyToHostAsync<int>();
            if (got.Any(n => n != round % 4)) throw new Exception($"round {round}: {got.First(n => n != round % 4)} runs, expected {round % 4}");
            WaitMicroseconds(random.Next(0, 240));
        }
    }

    // Hundreds of values that all live at the same time: a frame far larger than what the calling thread may have
    public struct Four { public long A, B, C, D; }
    public struct Sixteen { public Four A, B, C, D; }
    public struct Many { public Sixteen A, B, C, D, E, F, G, H; }

    static Four Next(Four v, long k) => new() { A = v.A * k + v.B, B = v.B * k + v.C, C = v.C * k + v.D, D = v.D * k + v.A };
    static Sixteen Next(Sixteen v, long k) => new() { A = Next(v.A, k), B = Next(v.B, k + 1), C = Next(v.C, k + 2), D = Next(v.D, k + 3) };
    static Many Next(Many v, long k) => new() { A = Next(v.B, k), B = Next(v.C, k), C = Next(v.D, k), D = Next(v.E, k), E = Next(v.F, k), F = Next(v.G, k), G = Next(v.H, k), H = Next(v.A, k) };
    static long Sum(Four v) => v.A ^ v.B ^ v.C ^ v.D;
    static long Sum(Sixteen v) => Sum(v.A) + Sum(v.B) + Sum(v.C) + Sum(v.D);
    static long Sum(Many v) => Sum(v.A) ^ Sum(v.B) * 3 ^ Sum(v.C) * 5 ^ Sum(v.D) * 7 ^ Sum(v.E) * 9 ^ Sum(v.F) * 11 ^ Sum(v.G) * 13 ^ Sum(v.H) * 15;

    static void ManyValuesKernel(Index1D i, ArrayView<Many> start, ArrayView<long> o, int n)
    {
        var a = start[0]; var b = start[1]; var c = start[2]; var d = start[3];
        for (int k = 0; k < n; k++) { var old = a; a = Next(b, i + k); b = Next(c, i - k); c = Next(d, i ^ k); d = Next(old, k); }
        o[i] = Sum(a) + Sum(b) * 3 + Sum(c) * 5 + Sum(d) * 7;
    }

    /// <summary>
    /// The calling thread works on launches of kernels with small frames only. This one has a small stack: a large frame on it ends the process.
    /// </summary>
    [TestMethod]
    public Task VelocityLaunches_FromAThreadWithASmallStack()
    {
        foreach (var type in new[] { VelocityDeviceType.Scalar2, VelocityDeviceType.Vector128, VelocityDeviceType.Vector256 })
        {
            if (type == VelocityDeviceType.Vector256 && !System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated) continue;
            using var context = Context.Create(builder => builder.Velocity(type));
            using var accelerator = Open(context);
            using var runs = accelerator.Allocate1D<int>(500); using var o = accelerator.Allocate1D<long>(500); using var start = accelerator.Allocate1D<Many>(4);
            runs.MemSetToZero(); start.MemSetToZero();
            // (compiled here: ILGPU's compiler needs a normal stack)
            var small = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(CountKernel);
            var large = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<Many>, ArrayView<long>, int>(ManyValuesKernel);
            Exception? error = null;
            var thread = new Thread(() =>
            {
                try { for (int launch = 0; launch < 40; launch++) { small(accelerator.DefaultStream, 500, runs.View); large(accelerator.DefaultStream, launch < 20 ? 4 : 500, start.View, o.View, 2); } }
                catch (Exception e) { error = e; }
            }, 256 << 10);
            thread.Start(); thread.Join();
            if (error != null) throw new Exception($"{type}: {error.Message}", error);
            accelerator.Synchronize();
            int smallFrame = ((VelocityKernel)small.GetKernel()).FrameBytes, largeFrame = ((VelocityKernel)large.GetKernel()).FrameBytes;
            Console.WriteLine($"{type}: frames of {smallFrame:N0} and {largeFrame:N0} bytes");
            if (smallFrame is < 100 or > 8192) throw new Exception($"{type}: a kernel of one line has a frame of {smallFrame:N0} bytes");
            // (the stack has 256 KB)
            if (largeFrame < type switch { VelocityDeviceType.Vector256 => 256 << 10, VelocityDeviceType.Vector128 => 100_000, _ => 0 }) throw new Exception($"{type}: the large kernel's frame has {largeFrame:N0} bytes: this test needs a larger one");
        }
        return Task.CompletedTask;
    }

    // Threads with much work in some launches and little in others: all of it is done
    static void WorkKernel(Index1D i, ArrayView<long> o, int turns)
    {
        long s = i;
        for (int k = 0; k < turns; k++) s = s * 31 + k;
        o[i] += s;
    }

    [TestMethod]
    public async Task VelocityLaunches_ShortAndLongByTurns()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        using var accelerator = Open(context);
        using var o = accelerator.Allocate1D<long>(256);
        o.MemSetToZero();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, int>(WorkKernel);
        var want = new long[256];
        var random = new Random(9);
        for (int launch = 0; launch < 3000; launch++)
        {
            int threads = random.Next(1, 257), turns = random.Next(4) switch { 0 => 0, 1 => 3, 2 => 100, _ => random.Next(5000) };
            kernel(threads, o.View, turns);
            for (int i = 0; i < threads; i++) { long s = i; for (int k = 0; k < turns; k++) s = s * 31 + k; want[i] += s; }
            if (launch % 5 == 0) WaitMicroseconds(random.Next(300));
        }
        await accelerator.SynchronizeAsync();
        var got = await o.CopyToHostAsync<long>();
        for (int i = 0; i < 256; i++) if (got[i] != want[i]) throw new Exception($"thread {i}: {got[i]}, expected {want[i]}");
    }

    [TestMethod]
    public async Task VelocityLaunches_Report()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        using var accelerator = Open(context);
        using var numbers = accelerator.Allocate1D<float>(1 << 20);
        numbers.MemSetToZero();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ScaleKernel);
        var parts = new List<string>();
        foreach (int threads in new[] { 8, 72, 1536, 65536, 1 << 20 })
            foreach (int pause in new[] { 0, 50, 400 })
            {
                var times = new double[threads > 100000 ? 300 : 2000];
                for (int i = -100; i < times.Length; i++)
                {
                    if (pause > 0) WaitMicroseconds(pause);
                    long start = Stopwatch.GetTimestamp();
                    kernel(threads, numbers.View);
                    await accelerator.SynchronizeAsync();
                    if (i >= 0) times[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                }
                parts.Add($"{threads switch { 8 => "single", 72 => "tiny", 1536 => "small", 65536 => "middle", _ => "large" }} {pause switch { 0 => "at once", 50 => "after a pause", _ => "after a long pause" }} {times.Order().ElementAt(times.Length / 2):F1} us");
            }
        Console.WriteLine($"[report] launch and Synchronize, medians, {Environment.ProcessorCount} processors, {string.Join(", ", parts)}");
    }
}
