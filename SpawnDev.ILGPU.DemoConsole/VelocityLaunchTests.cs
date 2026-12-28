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

    static void CurvesKernel(Index1D i, ArrayView<float> v) => v[i] = MathF.Exp(-v[i]) * 0.5f + MathF.Tanh(v[i]);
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

    // Launches of thousands of short threads, at once after each other: a thread takes several chunks at a time then, as many as are half a
    // microsecond of work, and the last ones may be fewer.
    [TestMethod]
    public async Task VelocityLaunches_SeveralChunksAtATime_RunEveryThreadOnce()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
        using var accelerator = Open(context);
        const int most = 9000;
        using var runs = accelerator.Allocate1D<int>(most);
        runs.MemSetToZero();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CountKernel);
        var expected = new int[most];
        var random = new Random(5);
        for (int round = 0; round < 30; round++)
        {
            for (int launch = 0; launch < 400; launch++)
            {
                int threads = random.Next(900, most + 1);
                kernel(threads, runs.View);
                for (int i = 0; i < threads; i++) expected[i]++;
                if ((launch & 31) == 0) WaitMicroseconds(random.Next(0, 240));
            }
            await accelerator.SynchronizeAsync();
            var got = await runs.CopyToHostAsync<int>();
            for (int i = 0; i < most; i++)
                if (got[i] != expected[i]) throw new Exception($"after {(round + 1) * 400} launches thread {i} ran {got[i]} times, expected {expected[i]}");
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

    // Every thread writes where it is, and whether its warp is where the group says
    static void WhereKernel(ArrayView<int> places, ArrayView<int> runs)
    {
        int at = Grid.IdxX * Group.Dimension.X + Group.IdxX;
        places[at] = Grid.IdxX * 1000 + Group.IdxX;
        runs[at]++;
    }

    /// <summary>
    /// Groups without barriers, smaller and larger than a warp and no multiple of it: the last warp of a group has fewer threads, and the next one starts a new group.
    /// </summary>
    [TestMethod]
    public async Task VelocityGroups_OfAnySize_RunEveryThreadOnce()
    {
        foreach (var type in new[] { VelocityDeviceType.Scalar2, VelocityDeviceType.Vector128, VelocityDeviceType.Vector256, VelocityDeviceType.Vector512 })
        {
            if (type == VelocityDeviceType.Vector256 && !System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated || type == VelocityDeviceType.Vector512 && !System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated) continue;
            using var context = Context.Create(builder => builder.Velocity(type));
            using var accelerator = Open(context);
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(WhereKernel);
            foreach (int size in new[] { 1, 2, 3, 5, 7, 8, 9, 12, 13, 20, 33, 100 })
                foreach (int groups in new[] { 1, 7, 50 })
                {
                    using var places = accelerator.Allocate1D<int>(size * groups); using var runs = accelerator.Allocate1D<int>(size * groups);
                    runs.MemSetToZero();
                    for (int launch = 0; launch < 2; launch++) kernel(new KernelConfig(groups, size), places.View, runs.View);
                    await accelerator.SynchronizeAsync();
                    var (place, ran) = (await places.CopyToHostAsync(), await runs.CopyToHostAsync());
                    for (int i = 0; i < place.Length; i++)
                    {
                        if (ran[i] != 2) throw new Exception($"{type}, {groups} groups of {size}: thread {i} ran {ran[i]} times in 2 launches");
                        if (place[i] != i / size * 1000 + i % size) throw new Exception($"{type}, {groups} groups of {size}: thread {i} is at {place[i]}");
                    }
                }
        }
    }

    static void Where3DKernel(ArrayView<int> places, ArrayView<int> runs)
    {
        Index3D grid = Grid.Index, group = Group.Index, groups = Grid.Dimension, size = Group.Dimension;
        int at = ((grid.Z * groups.Y + grid.Y) * groups.X + grid.X) * size.Size + (group.Z * size.Y + group.Y) * size.X + group.X;
        places[at] = ((((grid.X * 10 + grid.Y) * 10 + grid.Z) * 10 + group.X) * 10 + group.Y) * 10 + group.Z;
        runs[at]++;
    }

    /// <summary>
    /// Grids and groups of three dimensions: each thread has the six coordinates of its place.
    /// </summary>
    [TestMethod]
    public async Task VelocityGroups_OfThreeDimensions_HaveTheirCoordinates()
    {
        foreach (var type in new[] { VelocityDeviceType.Scalar2, VelocityDeviceType.Vector128, VelocityDeviceType.Vector256 })
        {
            if (type == VelocityDeviceType.Vector256 && !System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated) continue;
            using var context = Context.Create(builder => builder.Velocity(type));
            using var accelerator = Open(context);
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(Where3DKernel);
            foreach (var groups in new[] { new Index3D(1, 1, 1), new Index3D(9, 1, 1), new Index3D(1, 9, 1), new Index3D(1, 1, 9), new Index3D(5, 4, 3), new Index3D(2, 9, 7) })
                foreach (var size in new[] { new Index3D(1, 1, 1), new Index3D(3, 1, 1), new Index3D(9, 1, 1), new Index3D(1, 5, 1), new Index3D(1, 1, 6), new Index3D(3, 2, 1), new Index3D(4, 3, 5), new Index3D(8, 2, 2) })
                {
                    int threads = groups.Size * size.Size;
                    using var places = accelerator.Allocate1D<int>(threads); using var runs = accelerator.Allocate1D<int>(threads);
                    runs.MemSetToZero();
                    for (int launch = 0; launch < 2; launch++) kernel(new KernelConfig(groups, size), places.View, runs.View);
                    await accelerator.SynchronizeAsync();
                    var (place, ran) = (await places.CopyToHostAsync(), await runs.CopyToHostAsync());
                    for (int i = 0; i < threads; i++)
                    {
                        int g = i / size.Size, t = i % size.Size, expected = 0;
                        foreach (int c in new[] { g % groups.X, g / groups.X % groups.Y, g / groups.X / groups.Y, t % size.X, t / size.X % size.Y, t / size.X / size.Y }) expected = expected * 10 + c;
                        if (ran[i] != 2 || place[i] != expected) throw new Exception($"{type}, grid {groups}, groups of {size}: thread {i} ran {ran[i]} times in 2 launches and is at {place[i]:D6}, expected {expected:D6}");
                    }
                }
        }
    }

    static void PlaneKernel(Index2D i, ArrayView<float> v, int width) { int at = i.Y * width + i.X; v[at] = v[at] * 0.5f + 1f; }
    static void SpaceKernel(Index3D i, ArrayView<float> v, int width, int height) { int at = (i.Z * height + i.Y) * width + i.X; v[at] = v[at] * 0.5f + 1f; }
    static void GroupsKernel(ArrayView<float> v) { int at = Grid.IdxX * Group.Dimension.X + Group.IdxX; v[at] = v[at] * 0.5f + 1f; }
    static void GroupPlanesKernel(ArrayView<float> v)
    {
        int at = (Grid.IdxY * Grid.Dimension.X + Grid.IdxX) * Group.Dimension.Size + Group.IdxY * Group.Dimension.X + Group.IdxX;
        v[at] = v[at] * 0.5f + 1f;
    }

    /// <summary>What the indices of planes, spaces and groups cost: a million threads with next to no work.</summary>
    [TestMethod]
    public async Task VelocityLaunches_Indices_Report()
    {
        const int n = 1 << 20;
        foreach (var type in new[] { VelocityDeviceType.Vector128, VelocityDeviceType.Vector256 })
        {
            if (type == VelocityDeviceType.Vector256 && !System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated) continue;
            using var context = Context.Create(builder => builder.Velocity(type));
            using var accelerator = Open(context);
            accelerator.AdaptiveHostLaunches = false;
            using var numbers = accelerator.Allocate1D<float>(n);
            numbers.MemSetToZero();
            var line = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ScaleKernel);
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<float>, int>(PlaneKernel);
            var space = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<float>, int, int>(SpaceKernel);
            var groups = accelerator.LoadStreamKernel<ArrayView<float>>(GroupsKernel);
            var groupPlanes = accelerator.LoadStreamKernel<ArrayView<float>>(GroupPlanesKernel);
            var parts = new List<string>();
            foreach (var (name, launch) in new (string, Action)[]
            {
                ("line", () => line(n, numbers.View)), ("plane", () => plane(new Index2D(1024, 1024), numbers.View, 1024)),
                ("space", () => space(new Index3D(128, 128, 64), numbers.View, 128, 128)), ("groups of 64", () => groups(new KernelConfig(n / 64, 64), numbers.View)),
                ("planes in groups", () => groupPlanes(new KernelConfig(new Index2D(128, 128), new Index2D(8, 8)), numbers.View)),
            })
            {
                var times = new double[100];
                for (int i = -50; i < times.Length; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    launch();
                    await accelerator.SynchronizeAsync();
                    if (i >= 0) times[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                }
                parts.Add($"{accelerator.WarpSize} lanes {name} {times.Order().ElementAt(times.Length / 2):F0} us");
            }
            Console.WriteLine($"[report] a million threads, medians, {string.Join(", ", parts)}");
        }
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

    // Many different kernels: a type for each number
    public interface INumber { int Value { get; } }
    public struct Zero : INumber { public int Value => 0; }
    public struct After<T> : INumber where T : unmanaged, INumber { public int Value => default(T).Value + 1; }

    static void RowKernel<T>(Index1D i, ArrayView<float> a, ArrayView<float> b, ArrayView<float> o, int columns) where T : unmanaged, INumber
    {
        float s = default(T).Value;
        for (int k = 0; k < columns; k++) s += a[i * columns + k] * b[k];
        o[i] = s;
    }

    static void FirstLaunches<T>(VelocityAccelerator accelerator, ArrayView<float> a, ArrayView<float> b, ArrayView<float> o, int left, List<double[]> times) where T : unmanaged, INumber
    {
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int>(RowKernel<T>);
        var mine = new double[8];
        for (int launch = 0; launch < mine.Length; launch++)
        {
            long start = Stopwatch.GetTimestamp();
            kernel((int)o.Length, a, b, o, (int)b.Length);
            accelerator.Synchronize();
            mine[launch] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        times.Add(mine);
        if (left > 1) FirstLaunches<After<T>>(accelerator, a, b, o, left - 1, times);
    }

    /// <summary>What the first eight launches of 24 kernels take, as in the first prompt of a chat model: with the trials of the host and without.</summary>
    [TestMethod]
    public Task VelocityLaunches_FirstOnes_Report()
    {
        var parts = new List<string>();
        foreach (bool trials in new[] { false, true })
        {
            using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector128));
            using var accelerator = Open(context);
            accelerator.AdaptiveHostLaunches = trials;
            accelerator.HostLaunchMaxThreads = 64;      // (0 would switch the trials off)
            using var a = accelerator.Allocate1D<float>(512 * 512); using var b = accelerator.Allocate1D<float>(512); using var o = accelerator.Allocate1D<float>(512);
            a.MemSetToZero(); b.MemSetToZero();
            var times = new List<double[]>();
            FirstLaunches<Zero>(accelerator, a.View, b.View, o.View, 25, times);
            times.RemoveAt(0);      // (the first one warms up the compilers)
            string name = trials ? "with trials" : "without";
            if (!trials && accelerator.HostLaunchCount > 0) throw new Exception($"{name}: {accelerator.HostLaunchCount} launches on the host");
            for (int launch = 0; launch < 8; launch++) parts.Add($"{name} launch {launch + 1} {times.Average(t => t[launch]):F2} ms");
            parts.Add($"{name} all 24 kernels {times.Sum(t => t.Sum()):F0} ms");
        }
        Console.WriteLine($"[report] {string.Join(", ", parts)}");
        return Task.CompletedTask;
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
        // Launches of 3 to 10 us, one after the other: longer than it takes a worker that is awake, shorter than to wake one
        var curves = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(CurvesKernel);
        // Before .NET has compiled the launches themselves with optimization, 192 threads take twice as long as 768
        for (int round = 0; round < 3; round++)
        {
            for (var warm = Stopwatch.StartNew(); warm.ElapsedMilliseconds < 200;)
            {
                foreach (int threads in new[] { 8, 192, 1536, 65536 })
                {
                    kernel(threads, numbers.View); curves(threads, numbers.View);
                    await accelerator.SynchronizeAsync();
                }
                WaitMicroseconds(300);
            }
            await Task.Delay(200);
        }
        foreach (int threads in new[] { 192, 384, 576, 768, 1536, 3072 })
        {
            var times = new double[3000];
            for (int i = -700; i < times.Length; i++)
            {
                // First with pauses, in which the workers fall asleep: do the launches that follow each other then wake them?
                if (i < -400) WaitMicroseconds(400);
                long start = Stopwatch.GetTimestamp();
                curves(threads, numbers.View);
                await accelerator.SynchronizeAsync();
                if (i >= 0) times[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            }
            parts.Add($"curves {threads} threads {times.Order().ElementAt(times.Length / 2):F1} us");
        }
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
