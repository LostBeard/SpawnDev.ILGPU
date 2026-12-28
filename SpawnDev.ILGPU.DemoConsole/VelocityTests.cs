using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

/// <summary>
/// The Velocity backend (SIMD CPU: four lanes per warp through <c>Vector128</c>, SSE / AVX / AdvSimd) as a test lane. The plain CPU backend is ILGPU's debugging
/// backend and runs kernels one lane at a time; Velocity is the candidate for a CPU backend that does real work.
/// </summary>
public class VelocityTests : BackendTestBase
{
    public VelocityTests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "Velocity";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = Context.Create(builder => builder
            .Velocity(VelocityDeviceType.Vector128)
            .EnableAlgorithms());
        var accelerator = context.GetVelocityDevice(0).CreateAccelerator(context);
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }

    // One thread per item running a long serial loop (data-dependent loads / stores, branches): the shape Velocity's
    // vectorized code runs ~60x slower than the IL backend at a few threads (SpawnDev.Codecs' VP9 parse, 2026-11-09).
    static void HostSerialKernel(Index1D i, ArrayView<int> data, ArrayView<int> output, int iters)
    {
        int acc = i;
        for (int k = 0; k < iters; k++)
        {
            int v = data[(acc + k) & 1023];
            if ((v & 1) != 0) acc = acc * 3 + v;
            else acc ^= v >> 2;
        }
        output[i] = acc;
    }

    static int HostSerialExpected(int i, int[] data, int iters)
    {
        int acc = i;
        for (int k = 0; k < iters; k++)
        {
            int v = data[(acc + k) & 1023];
            if ((v & 1) != 0) acc = acc * 3 + v;
            else acc ^= v >> 2;
        }
        return acc;
    }

    static void HostBarrierKernel(ArrayView<int> data, ArrayView<int> output)
    {
        var shared = SharedMemory.Allocate<int>(16);
        int t = Group.IdxX;
        shared[t] = data[Grid.GlobalIndex.X];
        Group.Barrier();
        output[Grid.GlobalIndex.X] = shared[(t + 1) % Group.DimX];
    }

    [TestMethod]
    public async Task HostLaunch_SmallLaunchesRunOnTheHost_SameResults() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        var data = new int[1024];
        var rnd = new Random(7);
        for (int i = 0; i < data.Length; i++) data[i] = rnd.Next();
        using var dData = accelerator.Allocate1D(data);
        using var dOut = accelerator.Allocate1D<int>(4096);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(HostSerialKernel);

        async Task Check(int threads, int iters, bool expectHost)
        {
            long before = velocity.HostLaunchCount;
            dOut.MemSetToZero();
            kernel(threads, dData.View, dOut.View, iters);
            await accelerator.SynchronizeAsync();
            long ran = velocity.HostLaunchCount - before;
            if (ran != (expectHost ? 1 : 0))
                throw new Exception($"{threads} threads (HostLaunchMaxThreads {velocity.HostLaunchMaxThreads}): {ran} host launch(es), expected {(expectHost ? 1 : 0)}");
            var got = await dOut.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
                if (got[i] != HostSerialExpected(i, data, iters))
                    throw new Exception($"{threads} threads: [{i}] = {got[i]}, expected {HostSerialExpected(i, data, iters)}");
        }

        await Check(1, 5000, expectHost: true);
        await Check(8, 2000, expectHost: true);
        await Check(4096, 50, expectHost: false);
        int saved = velocity.HostLaunchMaxThreads;
        velocity.HostLaunchMaxThreads = 0;
        try { await Check(1, 5000, expectHost: false); }
        finally { velocity.HostLaunchMaxThreads = saved; }

        // a single wide launch is the adaptive choice's first (untimed, Velocity) warm-up: still not on the host
        // (AdaptiveHostLaunch_WideLaunchesChooseAPath_SameResults covers the choice itself)

        // a kernel with a barrier + shared memory never takes the host path, however small
        using var bOut = accelerator.Allocate1D<int>(16);
        var barrierKernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(HostBarrierKernel);
        long beforeBarrier = velocity.HostLaunchCount;
        barrierKernel(new KernelConfig(1, 16), dData.View.SubView(0, 16), bOut.View);
        await accelerator.SynchronizeAsync();
        if (velocity.HostLaunchCount != beforeBarrier)
            throw new Exception("a barrier kernel took the host path");
        var b = await bOut.CopyToHostAsync<int>();
        for (int t = 0; t < 16; t++)
            if (b[t] != data[(t + 1) % 16]) throw new Exception($"barrier kernel [{t}] = {b[t]}, expected {data[(t + 1) % 16]}");
    });

    // Kernels for HostLaunch_RunsAnOptimizedCopyOfTheKernel (each loaded only there: the copy is made once per method).
    // Generic: T locals, INumber<T> operators through constrained calls, a method type argument for every token.
    static void HostCopyGenericKernel<T>(Index1D i, ArrayView<T> data, ArrayView<T> output, int iters) where T : unmanaged, System.Numerics.INumber<T>
    {
        T acc = data[i];
        for (int k = 0; k < iters; k++)
        {
            T v = data[(i + k) & 1023];
            if (v > acc) acc += v;
            else acc -= T.One;
        }
        output[i] = acc;
    }

    static T HostCopyGenericExpected<T>(int i, T[] data, int iters) where T : unmanaged, System.Numerics.INumber<T>
    {
        T acc = data[i];
        for (int k = 0; k < iters; k++)
        {
            T v = data[(i + k) & 1023];
            if (v > acc) acc += v;
            else acc -= T.One;
        }
        return acc;
    }

    static void HostCopySwitchKernel(Index1D i, ArrayView<int> data, ArrayView<int> output, int iters)
    {
        int acc = i;
        for (int k = 0; k < iters; k++)
        {
            switch (data[(acc + k) & 1023] & 7)
            {
                case 0: acc += 3; break;
                case 1: case 5: acc ^= k; break;
                case 2: acc = acc * 5 + 1; break;
                case 6: output[i] = -acc; return;
                default: acc -= 1; break;
            }
        }
        output[i] = acc;
    }

    static int HostCopySwitchExpected(int i, int[] data, int iters)
    {
        int acc = i;
        for (int k = 0; k < iters; k++)
        {
            switch (data[(acc + k) & 1023] & 7)
            {
                case 0: acc += 3; break;
                case 1: case 5: acc ^= k; break;
                case 2: acc = acc * 5 + 1; break;
                case 6: return -acc;
                default: acc -= 1; break;
            }
        }
        return acc;
    }

    /// <summary>
    /// A kernel on the host path runs an optimized copy of its method (VelocityAccelerator.OptimizedHostKernels; the
    /// method itself starts at tier 0 and stayed there for a large loop body: BranchCost_ByFunctionSize_Report). Checks
    /// that the copy is made for generic and switch kernels, that it computes what the host does, and that with the
    /// switch off a kernel runs its own method (no copy) with the same results.
    /// </summary>
    [TestMethod]
    public async Task HostLaunch_RunsAnOptimizedCopyOfTheKernel_SameResults() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        var rnd = new Random(11);
        var ints = new int[1024];
        var doubles = new double[1024];
        for (int k = 0; k < ints.Length; k++) { ints[k] = rnd.Next(-1000, 1000); doubles[k] = rnd.NextDouble() * 10 - 5; }
        using var dInts = accelerator.Allocate1D(ints);
        using var dDoubles = accelerator.Allocate1D(doubles);
        using var oInts = accelerator.Allocate1D<int>(8);
        using var oDoubles = accelerator.Allocate1D<double>(8);
        using var oLongs = accelerator.Allocate1D<long>(8);
        using var dLongs = accelerator.Allocate1D(Array.ConvertAll(ints, v => (long)v));
        const int iters = 3000;

        async Task Run<T>(string name, Action<Index1D, ArrayView<T>, ArrayView<T>, int> kernelMethod, MemoryBuffer1D<T, Stride1D.Dense> input,
            MemoryBuffer1D<T, Stride1D.Dense> output, Func<int, T> expected, bool expectCopy) where T : unmanaged, IEquatable<T>
        {
            int copiesBefore = VelocityAccelerator.OptimizedHostKernelCount;
            long hostBefore = velocity.HostLaunchCount;
            var kernel = accelerator.LoadAutoGroupedStreamKernel(kernelMethod);
            kernel(8, input.View, output.View, iters);
            await accelerator.SynchronizeAsync();
            if (velocity.HostLaunchCount - hostBefore != 1)
                throw new Exception($"{name}: did not run on the host path");
            int copies = VelocityAccelerator.OptimizedHostKernelCount - copiesBefore;
            if (copies != (expectCopy ? 1 : 0))
                throw new Exception($"{name}: {copies} optimized copies made, expected {(expectCopy ? 1 : 0)} (OptimizedHostKernels {velocity.OptimizedHostKernels})");
            var got = await output.CopyToHostAsync<T>();
            for (int t = 0; t < 8; t++)
                if (!got[t].Equals(expected(t)))
                    throw new Exception($"{name}: [{t}] = {got[t]}, expected {expected(t)}");
        }

        // off by default (the copy loses inlining of callees: VelocityAccelerator.OptimizedHostKernels); on for this test
        if (velocity.OptimizedHostKernels)
            throw new Exception("OptimizedHostKernels is on by default; it is meant to be opt-in");
        bool saved = velocity.OptimizedHostKernels;
        velocity.OptimizedHostKernels = true;
        await Run<int>("generic<int>", HostCopyGenericKernel<int>, dInts, oInts, t => HostCopyGenericExpected(t, ints, iters), expectCopy: true);
        await Run<double>("generic<double>", HostCopyGenericKernel<double>, dDoubles, oDoubles, t => HostCopyGenericExpected(t, doubles, iters), expectCopy: true);
        await Run<int>("switch", HostCopySwitchKernel, dInts, oInts, t => HostCopySwitchExpected(t, ints, iters), expectCopy: true);
        velocity.OptimizedHostKernels = false;
        try
        {
            var longs = Array.ConvertAll(ints, v => (long)v);
            await Run<long>("generic<long>, copies off", HostCopyGenericKernel<long>, dLongs, oLongs, t => HostCopyGenericExpected(t, longs, iters), expectCopy: false);
        }
        finally { velocity.OptimizedHostKernels = saved; }
    });

    static void TeamCountBarrierKernel(ArrayView<int> data, ArrayView<int> output)
    {
        var shared = SharedMemory.Allocate<int>(256);
        int t = Group.IdxX;
        int g = Grid.GlobalIndex.X;
        shared[t] = data[g];
        Group.Barrier();
        int v = shared[(t + 1) % Group.DimX];
        Group.Barrier();
        shared[t] = v * 3 + Grid.IdxX;
        Group.Barrier();
        output[g] = shared[(t + Group.DimX - 1) % Group.DimX];
    }

    // A barrier kernel whose groups do not divide the processors evenly measures one extra team of warps against the
    // teams that fit (VelocityAccelerator.AdaptiveTeamCount; SpawnDev.Codecs' VP9 loop filter on Vector256 84.1 -> 64.7 ms
    // per frame, 2026-11-11). Which count wins depends on the kernel and the machine, so this checks the mechanics: groups
    // of (processors - 1) warps (1 team vs 2), the right results on every launch while measuring and after, a decision
    // after the 8 measuring launches (a warm-up and 3 timed launches per count), none with the option off.
    [TestMethod]
    public async Task AdaptiveTeamCount_GroupsThatDoNotDivideTheProcessors_DecideAndKeepResults() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        int processors = velocity.NumMultiprocessors, warp = velocity.WarpSize;
        int warps = Math.Min(processors - 1, 256 / warp);
        if (warps < 2 || processors % warps == 0)
            throw new UnsupportedTestException($"{processors} processors: no group shape where an extra team differs");
        int groupSize = warps * warp, groups = 4, n = groupSize * groups;
        if (!velocity.AdaptiveTeamCount) throw new Exception("AdaptiveTeamCount is off by default");
        var data = new int[n];
        var rnd = new Random(12);
        for (int i = 0; i < n; i++) data[i] = rnd.Next(1 << 20);
        using var dData = accelerator.Allocate1D(data);
        using var dOut = accelerator.Allocate1D<int>(n);
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(TeamCountBarrierKernel);

        int Expected(int g)
        {
            int group = g / groupSize, t = g % groupSize;
            int prevT = (t + groupSize - 1) % groupSize;
            int v = data[group * groupSize + (prevT + 1) % groupSize];
            return v * 3 + group;
        }

        async Task Launch(int round)
        {
            dOut.MemSetToZero();
            kernel(new KernelConfig(groups, groupSize), dData.View, dOut.View);
            await accelerator.SynchronizeAsync();
            var got = await dOut.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
                if (got[g] != Expected(g))
                    throw new Exception($"launch {round} (groups of {warps} warps, {processors} processors): [{g}] = {got[g]}, expected {Expected(g)}");
        }

        long before = velocity.TeamCountDecisions;
        for (int r = 0; r < 8; r++)
        {
            await Launch(r);
            if (r < 7 && velocity.TeamCountDecisions != before)
                throw new Exception($"decided after {r + 1} launches, before measuring both team counts 3 times");
        }
        if (velocity.TeamCountDecisions != before + 1)
            throw new Exception($"{velocity.TeamCountDecisions - before} team-count decisions after 8 launches, expected 1");
        for (int r = 8; r < 12; r++) await Launch(r);

        velocity.AdaptiveTeamCount = false;
        try
        {
            long off = velocity.TeamCountDecisions;
            for (int r = 0; r < 9; r++) await Launch(100 + r);
            if (velocity.TeamCountDecisions != off) throw new Exception("with AdaptiveTeamCount off, a team count was still decided");
        }
        finally { velocity.AdaptiveTeamCount = true; }
    });

    // The first launches of a kernel with barriers against the later ones: what runs between a kernel's barriers has to be compiled well from the start. .NET compiles a method quickly
    // first and well after some 100 ms and 30 calls; ML's Q8_0 kernel with six barriers took 95 ms a launch in its first second and 55 after it (2026-12-28). In a process of its own.
    [TestMethod]
    public async Task BarrierWarmUp_Report() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        int groupSize = Math.Min(velocity.NumMultiprocessors, 256 / velocity.WarpSize) * velocity.WarpSize, groups = 2048, n = groupSize * groups;
        using var dData = accelerator.Allocate1D(new int[n]);
        using var dOut = accelerator.Allocate1D<int>(n);
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(TeamCountBarrierKernel);
        var blocks = new double[20];
        for (int block = 0; block < blocks.Length; block++)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            for (int r = 0; r < 10; r++) { kernel(new KernelConfig(groups, groupSize), dData.View, dOut.View); await accelerator.SynchronizeAsync(); }
            blocks[block] = clock.Elapsed.TotalMilliseconds / 10;
        }
        Console.WriteLine($"[report] {groups} groups of {groupSize / velocity.WarpSize} warps with 3 barriers, ms a launch, ten launches each: {string.Join(" ", blocks.Select(b => b.ToString("F2")))}");
    });

    // One thread in eight is long (with a warp of eight a trial's blocks are alike, with one of four every second block is empty), and every step of it is one of twelve cases, as in a parser: Velocity runs all twelve for the whole warp, the host one for one thread
    static void OneLaneInEightKernel(Index1D i, ArrayView<int> runs, ArrayView<int> output, int iterations)
    {
        runs[i] += 1;
        output[i] = OneLaneInEightExpected(i, iterations);
    }

    static int OneLaneInEightExpected(int i, int iterations)
    {
        int x = i + 1, y = i;
        for (int n = (i & 7) == 1 ? iterations : 1; n > 0; n--)
        {
            switch ((x & 0x7FFFFFF) % 12)
            {
                case 0: x = (x >> 1) ^ n; y += x; break;
                case 1: x = x * 3 + 1; break;
                case 2: x ^= 0x5A5A5A; y -= n; break;
                case 3: x += y * 7; break;
                case 4: y ^= x << 3; x += 11; break;
                case 5: x = x * 5 - y; break;
                case 6: x = (x << 2) ^ n; y++; break;
                case 7: x -= 0x1234567; break;
                case 8: y = y * 3 + x; x ^= y; break;
                case 9: x = ~x + n; break;
                case 10: x = x * 9 ^ y; break;
                default: x += 0x7654321; y ^= n; break;
            }
        }
        return x ^ y;
    }

    // Every launch on Velocity while the choice is open starts with a trial of both paths (VelocityKernel's Trial). A kernel whose
    // threads differ much in length is far slower on Velocity; its first launch has to find that out and go on on the host, not run
    // to its end (SpawnDev.Codecs' LZ4 StepKernel: 15 s instead of 0.1).
    [TestMethod]
    public async Task AdaptiveHostLaunch_TrialMovesASlowKernelToTheHostInItsFirstLaunch() => await RunTest(async accelerator =>
    {
        const int threads = 2048, iterations = 600_000;
        if (accelerator.WarpSize < 8) throw new UnsupportedTestException("With fewer than eight lanes Velocity is not clearly slower on this kernel");
        using var runs = accelerator.Allocate1D<int>(threads);
        using var output = accelerator.Allocate1D<int>(threads);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel);
        var velocityKernel = (VelocityKernel)((Delegate)kernel).Target!;
        for (int launch = 1; launch <= 2; launch++)
        {
            runs.MemSetToZero();
            kernel(accelerator.DefaultStream, threads, runs.View, output.View, iterations);
            await accelerator.SynchronizeAsync();
            var ran = await runs.CopyToHostAsync<int>();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
            {
                if (ran[i] != 1) throw new Exception($"launch {launch}: thread {i} ran {ran[i]} times");
                if (got[i] != OneLaneInEightExpected(i, iterations)) throw new Exception($"launch {launch}: [{i}] = {got[i]}");
            }
            if (velocityKernel.WideLaunchesOnHost != true || !velocityKernel.ChosenByTrial)
                throw new Exception($"launch {launch}: on the host {velocityKernel.WideLaunchesOnHost?.ToString() ?? "undecided"}, by a trial {velocityKernel.ChosenByTrial}; trials {velocityKernel.Trials}");
        }
    });

    // What a trial decides, with times given: nothing measured, so nothing to flicker
    [TestMethod]
    public async Task AdaptiveHostLaunch_TrialDecidesByItsMargins() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask;
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel);
        var velocityKernel = (VelocityKernel)((Delegate)kernel).Target!;
        const System.Reflection.BindingFlags Any = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        var decide = typeof(VelocityKernel).GetMethod("GetHostThreads", Any)!;
        var type = decide.GetParameters()[0].ParameterType;
        void Check(string what, double host, double velocity, int threads, bool restOnHost, bool? chosen)
        {
            var trial = Activator.CreateInstance(type, true)!;
            type.GetField("Block", Any)!.SetValue(trial, 8);
            type.GetField("HostSeconds", Any)!.SetValue(trial, 2 * host);      // each way has two blocks
            type.GetField("VelocitySeconds", Any)!.SetValue(trial, 2 * velocity);
            int got = (int)decide.Invoke(velocityKernel, new object[] { trial, threads })!, rest = threads - 32;
            if (got != (restOnHost ? rest : 0)) throw new Exception($"{what}: {got} threads on the host, expected {(restOnHost ? rest : 0)}");
            if (velocityKernel.WideLaunchesOnHost != chosen) throw new Exception($"{what}: chosen {velocityKernel.WideLaunchesOnHost?.ToString() ?? "nothing"}, expected {chosen?.ToString() ?? "nothing"}");
        }
        const int Many = 1 << 20;
        // A launch that is to measure the host: all of it where that costs little, else a slice of about a millisecond or a quarter of Velocity's time
        int Measured(double host, double velocity, int threads)
        {
            var trial = Activator.CreateInstance(type, true)!;
            type.GetField("Block", Any)!.SetValue(trial, 8);
            type.GetField("RestOnHost", Any)!.SetValue(trial, true);
            type.GetField("HostSeconds", Any)!.SetValue(trial, 2 * host);
            type.GetField("VelocitySeconds", Any)!.SetValue(trial, 2 * velocity);
            return (int)decide.Invoke(velocityKernel, new object[] { trial, threads })!;
        }
        double Seconds(int threads, double block) => threads / 8.0 * block / velocityKernel.VelocityAccelerator.NumMultiprocessors;
        void Slice(string what, double host, double velocity, double most)
        {
            int got = Measured(host, velocity, Many);
            if (got <= 0 || got % 8 != 0 || Seconds(got, host) > most + Seconds(8, host)) throw new Exception($"{what}: {got} threads on the host, {Seconds(got, host) * 1000:F2} ms, at most {most * 1000:F2} ms");
            if (velocityKernel.WideLaunchesOnHost != null) throw new Exception($"{what}: a choice is made");
        }
        if (Measured(0.0001, 0.00012, Many) != Many - 32) throw new Exception("a host as fast as Velocity does not run the whole launch");
        if (Measured(0.0001, 0.000001, 64) != 32) throw new Exception("a host that is slower, but done at once, does not run the whole launch");
        Slice("a host a hundred times slower", 0.0002, 0.000002, Math.Max(0.001, 0.25 * Seconds(Many, 0.000002)));
        Slice("a host three times slower, a long launch", 0.0030, 0.0010, 0.25 * Seconds(Many, 0.0010));
        Check("Velocity faster", 0.010, 0.005, Many, false, null);
        Check("a little slower", 0.010, 0.013, Many, false, null);
        Check("far slower, but too short to say", 0.0001, 0.0015, Many, false, null);
        Check("far slower, but nothing left to run", 0.001, 0.010, 32, false, null);
        Check("twice as slow", 0.010, 0.020, Many, true, null);
        Check("ten times slower", 0.010, 0.100, Many, true, true);
        if (!velocityKernel.ChosenByTrial) throw new Exception("not marked as chosen by a trial");
    });

    // A kernel that works in rounds: every second launch has nearly nothing to do. Launches measured in turn then compare empty ones on
    // Velocity with full ones on the host, and Velocity seems to win (SpawnDev.Codecs' LZ4 MiddleKernel had it the other way
    // round, 2026-12-24). The trials have both paths in the same launch.
    [TestMethod]
    public async Task AdaptiveHostLaunch_RoundsWithDifferentWorkDoNotMislead() => await RunTest(async accelerator =>
    {
        const int threads = 2048, full = 600_000;
        ((VelocityAccelerator)accelerator).HostKernelAfterSeconds = 0;      // (the first launch is the first one that measures)
        using var runs = accelerator.Allocate1D<int>(threads);
        using var output = accelerator.Allocate1D<int>(threads);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel);
        var velocityKernel = (VelocityKernel)((Delegate)kernel).Target!;
        for (int launch = 0; launch < 8; launch++)
        {
            int iterations = (launch & 1) == 0 ? 1 : full;      // Velocity measures the even ones
            runs.MemSetToZero();
            kernel(accelerator.DefaultStream, threads, runs.View, output.View, iterations);
            await accelerator.SynchronizeAsync();
            var ran = await runs.CopyToHostAsync<int>();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
            {
                if (ran[i] != 1) throw new Exception($"launch {launch}: thread {i} ran {ran[i]} times");
                if (got[i] != OneLaneInEightExpected(i, iterations)) throw new Exception($"launch {launch}: [{i}] = {got[i]}");
            }
        }
        if (velocityKernel.WideLaunchesOnHost != true)
            throw new Exception($"on the host: {velocityKernel.WideLaunchesOnHost?.ToString() ?? "undecided"}; the host is far faster for this kernel; trials {velocityKernel.Trials}");
    });

    // A launch divided between the paths runs every thread exactly once, whatever the number of threads and the group size, in every
    // one of the measuring launches; launches of two dimensions are not divided.
    [TestMethod]
    public async Task AdaptiveHostLaunch_DividedLaunchesRunEveryThreadOnce() => await RunTest(async accelerator =>
    {
        int warp = accelerator.WarpSize;
        // with probes, which divide a launch, too, and with trials from the first launch on (in this order: the accelerator keeps its kernels)
        foreach (double? after in new double?[] { 1000, 0, null })
        foreach (int threads in new[] { 65, 8 * warp - 1, 8 * warp, 8 * warp + 1, 1003, 4096 })
        {
            ((VelocityAccelerator)accelerator).HostKernelAfterSeconds = after;
            if (threads <= ((VelocityAccelerator)accelerator).HostLaunchMaxThreads) continue;
            using var runs = accelerator.Allocate1D<int>(threads);
            using var output = accelerator.Allocate1D<int>(threads);
            async Task Check(string what)
            {
                await accelerator.SynchronizeAsync();
                var ran = await runs.CopyToHostAsync<int>();
                for (int i = 0; i < threads; i++)
                    if (ran[i] != 1) throw new Exception($"{what}, {threads} threads: thread {i} ran {ran[i]} times");
                runs.MemSetToZero();
            }
            runs.MemSetToZero();
            var automatic = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel);
            var custom = accelerator.LoadImplicitlyGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel, 5);
            for (int launch = 0; launch < 10; launch++)
            {
                automatic(accelerator.DefaultStream, threads, runs.View, output.View, 20);
                await Check($"automatic groups, launch {launch}");
                custom(accelerator.DefaultStream, threads, runs.View, output.View, 20);
                await Check($"groups of 5, launch {launch}");
            }
            // without a trial nothing was divided, and the above says nothing about it
            foreach (var (kernel, group, name) in new[] { ((Delegate)automatic, 1, "automatic groups"), (custom, 5, "groups of 5") })
            {
                int block = (warp + group - 1) / group * group, trials = ((VelocityKernel)kernel.Target!).Trials.Count;
                if (after != null && trials > 0 != (after == 0 && threads >= 8 * block)) throw new Exception($"{name}, {threads} threads, blocks of {block}, host after {after} s: {trials} trials");
            }
        }
        using var plane = accelerator.Allocate1D<int>(37 * 41);
        plane.MemSetToZero();
        var twoD = accelerator.LoadAutoGroupedKernel<Index2D, ArrayView<int>>(CountPlaneKernel);
        for (int launch = 1; launch <= 10; launch++)
        {
            twoD(accelerator.DefaultStream, new Index2D(37, 41), plane.View);
            await accelerator.SynchronizeAsync();
            var ran = await plane.CopyToHostAsync<int>();
            for (int i = 0; i < ran.Length; i++)
                if (ran[i] != launch) throw new Exception($"two dimensions: after {launch} launches thread {i} ran {ran[i]} times");
        }
    });

    static void CountPlaneKernel(Index2D i, ArrayView<int> runs) => runs[i.Y * 37 + i.X] += 1;

    // Wide launches of a barrier-free kernel run on whichever path measures faster for that kernel
    // (VelocityAccelerator.AdaptiveHostLaunches; SpawnDev.Codecs' VP9 reconstruction 51.2 -> 9.6 ms per frame on
    // Vector256, 2026-11-10). Which path wins depends on the kernel and the machine, so this checks the mechanics, not the
    // winner: the first 8 wide launches measure (one untimed warm-up per path, then 3 timed per path, alternating: 4 on
    // the host), then the kernel has decided and the next launches all take the chosen path; every launch gives the same
    // results either way; with the option off, wide launches stay on Velocity.
    [TestMethod]
    public async Task AdaptiveHostLaunch_WideLaunchesChooseAPath_SameResults() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        var data = new int[1024];
        var rnd = new Random(11);
        for (int i = 0; i < data.Length; i++) data[i] = rnd.Next();
        const int threads = 4096, iters = 200;
        using var dData = accelerator.Allocate1D(data);
        using var dOut = accelerator.Allocate1D<int>(threads);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(HostSerialKernel);
        var velocityKernel = ((Delegate)kernel).Target as VelocityKernel
            ?? throw new Exception("the launcher delegate's target is not the VelocityKernel");
        if (!velocity.AdaptiveHostLaunches) throw new Exception("AdaptiveHostLaunches is off by default");
        velocity.HostKernelAfterSeconds = 0;        // (the first launch is the first one that measures)
        if (velocityKernel.WideLaunchesOnHost != null) throw new Exception("a fresh kernel has already chosen a path");

        async Task Launch(int round)
        {
            dOut.MemSetToZero();
            kernel(accelerator.DefaultStream, threads, dData.View, dOut.View, iters);
            await accelerator.SynchronizeAsync();
            var got = await dOut.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
                if (got[i] != HostSerialExpected(i, data, iters))
                    throw new Exception($"launch {round} (host launches so far {velocity.HostLaunchCount}): [{i}] = {got[i]}, expected {HostSerialExpected(i, data, iters)}");
        }

        long before = velocity.HostLaunchCount;
        for (int r = 0; r < 8; r++)
        {
            await Launch(r);
            if (r < 7 && velocityKernel.WideLaunchesOnHost != null)
                throw new Exception($"decided after {r + 1} wide launches, before measuring both paths 3 times");
        }
        var onHost = velocityKernel.WideLaunchesOnHost
            ?? throw new Exception("no path chosen after 8 wide launches");
        long measuring = velocity.HostLaunchCount - before;
        if (measuring != 4) throw new Exception($"{measuring} of the 8 measuring launches ran on the host, expected 4 (alternating)");
        for (int r = 8; r < 12; r++) await Launch(r);
        long chosen = velocity.HostLaunchCount - before - measuring;
        if (chosen != (onHost ? 4 : 0))
            throw new Exception($"chose {(onHost ? "the host" : "Velocity")}, but {chosen} of the next 4 launches ran on the host");

        velocity.AdaptiveHostLaunches = false;
        try
        {
            var other = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(HostSerialKernel);
            long off = velocity.HostLaunchCount;
            for (int r = 0; r < 3; r++)
            {
                other(accelerator.DefaultStream, threads, dData.View, dOut.View, iters);
                await accelerator.SynchronizeAsync();
            }
            if (velocity.HostLaunchCount != off) throw new Exception("with AdaptiveHostLaunches off, a wide launch ran on the host");
        }
        finally { velocity.AdaptiveHostLaunches = true; }
    });

    // A choice for the host holds for launches of up to four times the threads it was measured with: 72 threads are done on the
    // host before Velocity's workers are awake, and 1,536 threads of the same kernel then ran there for 1,485 launches, four
    // times slower than on Velocity (2026-12-28). A larger launch measures again, once: this kernel has work in one
    // lane of eight and is far faster on the host at every size, so the host is chosen again, for the larger launches too.
    [TestMethod]
    public async Task AdaptiveHostLaunch_ALargerLaunchMeasuresAgain() => await RunTest(async accelerator =>
    {
        var velocity = (VelocityAccelerator)accelerator;
        const int small = 256, most = 4 * small, larger = most + 1, iters = 100_000;
        using var dRuns = accelerator.Allocate1D<int>(larger);
        using var dOut = accelerator.Allocate1D<int>(larger);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(OneLaneInEightKernel);
        var velocityKernel = ((Delegate)kernel).Target as VelocityKernel
            ?? throw new Exception("the launcher delegate's target is not the VelocityKernel");
        velocity.HostKernelAfterSeconds = 0;        // (the first launch is the first one that measures)
        var expected = new int[larger];
        for (int i = 0; i < larger; i++) expected[i] = OneLaneInEightExpected(i, iters);

        async Task Launch(int threads, bool? choice, string what)
        {
            dOut.MemSetToZero();
            kernel(accelerator.DefaultStream, threads, dRuns.View, dOut.View, iters);
            await accelerator.SynchronizeAsync();
            var got = await dOut.CopyToHostAsync<int>();
            for (int i = 0; i < larger; i++)
                if (got[i] != (i < threads ? expected[i] : 0))
                    throw new Exception($"{what}: [{i}] = {got[i]}, expected {(i < threads ? expected[i] : 0)}");
            if (velocityKernel.WideLaunchesOnHost != choice)
                throw new Exception($"{what}, {threads} threads: on the host {velocityKernel.WideLaunchesOnHost?.ToString() ?? "undecided"}, expected {choice?.ToString() ?? "undecided"}");
        }

        for (int r = 0; r < 8 && velocityKernel.WideLaunchesOnHost == null; r++)
        {
            kernel(accelerator.DefaultStream, small, dRuns.View, dOut.View, iters);
            await accelerator.SynchronizeAsync();
        }
        await Launch(small, true, "after the choice");
        await Launch(most, true, "four times the threads");
        await Launch(larger, null, "more than four times the threads");
        for (int r = 0; r < 8 && velocityKernel.WideLaunchesOnHost == null; r++)
        {
            kernel(accelerator.DefaultStream, larger, dRuns.View, dOut.View, iters);
            await accelerator.SynchronizeAsync();
        }
        await Launch(larger, true, "after the second choice");
        await Launch(small, true, "few threads after the second choice");
        await Launch(larger, true, "many threads again");
    });
}
