using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;
using SpawnDev.UnitTesting;

public class CPUTests : BackendTestBase
{
    public CPUTests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "CPU";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = Context.Create(builder => builder
            .CPU()
            .EnableAlgorithms());
        var accelerator = context.GetCPUDevice(0).CreateCPUAccelerator(context);
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }

    // Threads of a group that return while others go on to a barrier, in both modes of the CPU backend, with one processor that runs all groups one after another. A hang is a result here:
    // no step of the work may take longer than StepLimit, and nothing is disposed after that (it would wait for the threads that hang).
    const int StepLimit = 10;
    static async Task WithOneProcessor(Action<Accelerator, Action<string>> work)
    {
        foreach (var mode in new[] { CPUAcceleratorMode.Sequential, CPUAcceleratorMode.Parallel })
        {
            string at = "the start";
            var step = System.Diagnostics.Stopwatch.StartNew();
            var time = System.Diagnostics.Stopwatch.StartNew();
            var run = Task.Factory.StartNew(() =>
            {
                using var context = Context.Create(builder => builder.CPU(new CPUDevice(4, 4, 1)));   // 4 warps of 4 threads
                using var accelerator = context.GetCPUDevice(0).CreateCPUAccelerator(context, mode);
                work(accelerator, where => { at = where; step.Restart(); });
            }, TaskCreationOptions.LongRunning);
            while (await Task.WhenAny(run, Task.Delay(200)) != run)
                if (step.Elapsed.TotalSeconds > StepLimit) throw new Exception($"{mode}: the threads wait for each other: nothing has happened for {StepLimit} s, at {at}, {time.Elapsed.TotalSeconds:F1} s after the start");
            try { await run; } catch (Exception e) { throw new Exception($"{mode}, at {at}: {e.Message}", e); }
            Console.WriteLine($"[report] {mode}: {time.Elapsed.TotalSeconds:F1} s");
        }
    }

    // 4 groups are all cases of Stay. More work is more launches, each a step of its own: 100 groups in one launch took a busy Windows machine up to 40 s (0.4 s a group: 16 threads have to get their turn one after another
    // at each barrier), which looked like threads that hang.
    const int Groups = 4, Launches = 8;
    static void InLaunches(Action<string> at, string what, Action launchAndCheck)
    {
        for (int launch = 1; launch <= Launches; launch++) { at($"{what}, launch {launch} of {Launches}"); launchAndCheck(); }
    }

    static int Stay(int g, int size) => (g % 4) switch { 0 => size / 2, 1 => size, 2 => 1, _ => size - 1 };

    static void AllocatesAfterTheReturnKernel(ArrayView<int> input, ArrayView<int> output)
    {
        int t = Group.IdxX, i = Grid.GlobalIndex.X, stay = Stay(Grid.IdxX, Group.DimX);
        if (t >= stay) return;
        var shared = SharedMemory.Allocate<int>(16);
        shared[t] = input[i];
        Group.Barrier();
        output[i] = shared[(t + 1) % stay];
    }

    [TestMethod]
    public Task CPU_Barrier_SharedMemoryAfterAnEarlyReturn() => WithOneProcessor((accelerator, at) =>
    {
        const int groups = Groups;
        foreach (int size in new[] { 16, 8, 6, 1 })
        {
            var input = Enumerable.Range(0, groups * size).Select(i => i * 7 % 1000 + 1).ToArray();
            using var ib = accelerator.Allocate1D(input);
            using var o = accelerator.Allocate1D<int>(input.Length);
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(AllocatesAfterTheReturnKernel);
            InLaunches(at, $"groups of {size}", () =>
            {
                o.MemSetToZero();
                kernel(new KernelConfig(groups, size), ib.View, o.View);
                accelerator.Synchronize();
                var got = o.GetAsArray1D();
                for (int g = 0; g < groups; g++)
                    for (int t = 0; t < size; t++)
                    {
                        int stay = Stay(g, size), expected = t >= stay ? 0 : input[g * size + (t + 1) % stay];
                        if (got[g * size + t] != expected) throw new Exception($"group {g}, thread {t} ({stay} of {size} stay): {got[g * size + t]}, expected {expected}");
                    }
            });
        }
    });

    static void CountsAfterTheReturnKernel(ArrayView<int> output)
    {
        int t = Group.IdxX, i = Grid.GlobalIndex.X;
        if (t >= Stay(Grid.IdxX, Group.DimX)) return;
        output[i] = Group.BarrierPopCount(t % 2 == 0) * 4 + (Group.BarrierAnd(t >= 0) ? 2 : 0) + (Group.BarrierOr(t < 0) ? 1 : 0);
    }

    [TestMethod]
    public Task CPU_Barrier_CountsTheThreadsThatAreLeft() => WithOneProcessor((accelerator, at) =>
    {
        const int groups = Groups, size = 16;
        using var o = accelerator.Allocate1D<int>(groups * size);
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>>(CountsAfterTheReturnKernel);
        InLaunches(at, "groups of 16", () =>
        {
            o.MemSetToZero();
            kernel(new KernelConfig(groups, size), o.View);
            accelerator.Synchronize();
            var got = o.GetAsArray1D();
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < size; t++)
                {
                    int stay = Stay(g, size), expected = t >= stay ? 0 : (stay + 1) / 2 * 4 + 2;
                    if (got[g * size + t] != expected) throw new Exception($"group {g}, thread {t} ({stay} of {size} stay): {got[g * size + t]}, expected {expected}");
                }
        });
    });

    static void WarpBarrierAfterTheReturnKernel(ArrayView<int> input, ArrayView<int> output)
    {
        var shared = SharedMemory.Allocate<int>(16);
        int t = Group.IdxX, i = Grid.GlobalIndex.X, lane = t % 4, stay = 1 + (Grid.IdxX + t / 4) % 4;   // 1 to 4 lanes of each warp
        if (lane >= stay) return;
        shared[t] = input[i];
        Warp.Barrier();
        output[i] = shared[t - lane + (lane + 1) % stay];
        Group.Barrier();
        output[i] += shared[t - lane];
    }

    [TestMethod]
    public Task CPU_WarpBarrier_LanesThatReturnAreNotWaitedFor() => WithOneProcessor((accelerator, at) =>
    {
        const int groups = Groups, size = 16;
        var input = Enumerable.Range(0, groups * size).Select(i => i * 13 % 1000 + 1).ToArray();
        using var ib = accelerator.Allocate1D(input);
        using var o = accelerator.Allocate1D<int>(input.Length);
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(WarpBarrierAfterTheReturnKernel);
        InLaunches(at, "groups of 16", () =>
        {
            o.MemSetToZero();
            kernel(new KernelConfig(groups, size), ib.View, o.View);
            accelerator.Synchronize();
            var got = o.GetAsArray1D();
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < size; t++)
                {
                    int lane = t % 4, stay = 1 + (g + t / 4) % 4, first = g * size + t - lane, expected = lane >= stay ? 0 : input[first + (lane + 1) % stay] + input[first];
                    if (got[g * size + t] != expected) throw new Exception($"group {g}, thread {t} ({stay} lanes stay): {got[g * size + t]}, expected {expected}");
                }
        });
    });

    // A thread that is done must not get the turn again. That takes a thread which is paused at the wrong moment, so: many launches on a machine whose processors are all busy.
    [TestMethod]
    public async Task CPU_Barrier_EarlyReturns_ManyLaunchesOnABusyMachine()
    {
        using var stop = new CancellationTokenSource();
        var busy = Enumerable.Range(0, Environment.ProcessorCount).Select(_ => new Thread(() => { while (!stop.IsCancellationRequested) Thread.SpinWait(50); }) { IsBackground = true }).ToArray();
        foreach (var thread in busy) thread.Start();
        try
        {
            await WithOneProcessor((accelerator, at) =>
            {
                const int size = 16;
                var input = Enumerable.Range(0, 4 * size).Select(i => i + 1).ToArray();
                using var ib = accelerator.Allocate1D(input);
                using var o = accelerator.Allocate1D<int>(input.Length);
                var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(AllocatesAfterTheReturnKernel);
                var time = System.Diagnostics.Stopwatch.StartNew();
                int launch = 0;
                double longest = 0;
                for (; time.Elapsed.TotalSeconds < 6; launch++)
                {
                    int groups = 1 + launch % 4;
                    at($"launch {launch}, {groups} groups");
                    double start = time.Elapsed.TotalSeconds;
                    kernel(new KernelConfig(groups, size), ib.View, o.View);
                    accelerator.Synchronize();
                    longest = Math.Max(longest, time.Elapsed.TotalSeconds - start);
                }
                Console.WriteLine($"[report] {launch} launches in {time.Elapsed.TotalSeconds:F1} s, the longest {longest * 1000:F0} ms");
            });
        }
        finally { stop.Cancel(); }
    }

}
