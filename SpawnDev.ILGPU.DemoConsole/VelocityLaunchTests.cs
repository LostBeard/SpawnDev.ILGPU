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

    [TestMethod]
    public async Task VelocityLaunches_Report()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        using var accelerator = Open(context);
        using var numbers = accelerator.Allocate1D<float>(1 << 20);
        numbers.MemSetToZero();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ScaleKernel);
        var parts = new List<string>();
        foreach (int threads in new[] { 72, 1536, 65536, 1 << 20 })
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
                parts.Add($"{threads switch { 72 => "tiny", 1536 => "small", 65536 => "middle", _ => "large" }} {pause switch { 0 => "at once", 50 => "after a pause", _ => "after a long pause" }} {times.Order().ElementAt(times.Length / 2):F1} us");
            }
        Console.WriteLine($"[report] launch and Synchronize, medians, {Environment.ProcessorCount} processors, {string.Join(", ", parts)}");
    }
}
