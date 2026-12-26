using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

public class OpenCLTests : BackendTestBase
{
    public OpenCLTests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "OpenCL";

    // Tanh is the driver's own function, and OpenCL allows it 5 ulp (plus 1 for the reference): Intel's CPU driver is 4 ulp off on
    // an EPYC 7763 and stayed within 3 on processors with AVX-512. The other functions keep the stricter common limits.
    protected override int AccuracyFloatLimit(int f) => f == 8 ? 6 : base.AccuracyFloatLimit(f);

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        // what NVIDIA's driver is like, on a driver that has sub-groups (console-tests.yml)
        if (Environment.GetEnvironmentVariable("ILGPU_TEST_NO_SUBGROUPS") == "1")
            AppContext.SetSwitch(CLAccelerator.NoSubGroupsSwitch, true);
        // what AMD's driver is like
        if (Environment.GetEnvironmentVariable("ILGPU_TEST_NO_SUBGROUP_SHUFFLE") == "1")
            AppContext.SetSwitch(CLAccelerator.NoSubGroupShuffleSwitch, true);
        var context = Context.Create(builder => builder.AllAccelerators().EnableAlgorithms());
        var clDevices = context.GetCLDevices();
        if (clDevices.Count == 0)
        {
            context.Dispose();
            throw new UnsupportedTestException("No OpenCL devices found");
        }
        var accelerator = clDevices[0].CreateAccelerator(context);
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }

    /// <summary>
    /// The warp size and the subgroup support of a device are found out once per process. A later accelerator, in another context, has to
    /// get the same answers. (NVIDIA and AMD devices need no test program for the warp size, and NVIDIA's have no subgroups.)
    /// </summary>
    [TestMethod]
    public void OpenCL_LaterAcceleratorsHaveTheSameWarps()
    {
        var first = new Dictionary<string, string>();
        for (int round = 0; round < 3; round++)
        {
            using var context = Context.Create(builder => builder.OpenCL());
            var devices = context.GetCLDevices();
            if (devices.Count == 0)
                throw new UnsupportedTestException("No OpenCL devices found");
            for (int d = 0; d < devices.Count; d++)
            {
                using var accelerator = devices[d].CreateCLAccelerator(context);
                var capabilities = accelerator.Capabilities;
                string answers = $"warp {accelerator.WarpSize}, subgroups {capabilities.SubGroups}, shuffles {capabilities.SubGroupShuffle}";
                if (first.TryAdd($"{d} {accelerator.Name}", answers))
                    Console.WriteLine($"[report] OpenCL {accelerator.Name}: {answers}");
                else if (first[$"{d} {accelerator.Name}"] != answers)
                    throw new Exception($"{accelerator.Name}: {answers}; the first accelerator had {first[$"{d} {accelerator.Name}"]}");
            }
        }
    }

    static string? nothing;

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static int LengthOf(string? text) => text!.Length;

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static int Quotient(int a, int b) => a / b;

    static void TimesSpecializedKernel(Index1D i, ArrayView<int> o, SpecializedValue<int> factor) => o[i] = i * factor;

    /// <summary>
    /// .NET's own exceptions still work once an OpenCL driver is loaded. Intel's driver for processors replaced .NET's signal handlers on Linux when
    /// an accelerator was created: a null access or a division by zero then ended the process, caught or not (so this test has no result at all when it fails).
    /// </summary>
    [TestMethod]
    public async Task OpenCL_NullAccessAndDivisionByZero_StayExceptions() => await RunTest(async accelerator =>
    {
        void Faults(string when)
        {
            int caught = 0;
            try { Quotient(5, nothing == null ? 0 : 1); } catch (DivideByZeroException) { caught++; }
            try { LengthOf(nothing); } catch (NullReferenceException) { caught++; }
            if (caught != 2) throw new Exception($"{when}: {caught} of 2 exceptions");
        }
        Faults("after creating the accelerator");
        using var o = accelerator.Allocate1D<int>(1000);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, SpecializedValue<int>>(TimesSpecializedKernel);
        for (int factor = 3; factor < 6; factor++)     // three programs
        {
            kernel(1000, o.View, SpecializedValue.New(factor));
            Faults($"after launching program {factor - 2}");
            var got = await o.CopyToHostAsync<int>();
            if (got[999] != 999 * factor) throw new Exception($"program {factor - 2}: {got[999]}, expected {999 * factor}");
            Faults($"after program {factor - 2}");
        }
    });

    static void MarkFirstAndLastGroupKernel(ArrayView<int> marks)
    {
        if (Group.IdxX != Group.DimX - 1) return;
        if (Grid.IdxX == 0) marks[0] = 1;
        if (Grid.IdxX == Grid.DimX - 1) marks[1] = Grid.IdxX;
    }

    /// <summary>
    /// A launch with more than 2^31 and one with more than 2^32 threads in one dimension. OpenCL takes the number of threads, not of
    /// groups, and it was computed with 32 bits. The first came out negative, which kept an RTX 4070 busy without end (seen with the old code; do not
    /// run it as a red check), and the second as 256.
    /// </summary>
    [TestMethod]
    public async Task OpenCL_MoreThreadsThan32Bits() => await RunTest(async accelerator =>
    {
        int groupSize = Math.Min(256, accelerator.MaxNumThreadsPerGroup);
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>>(MarkFirstAndLastGroupKernel);
        foreach (long threads in new[] { (1L << 31) + 256, (1L << 32) + 256 })
        {
            int groups = (int)(threads / groupSize);
            using var marks = accelerator.Allocate1D(new int[2]);
            kernel(new KernelConfig(groups, groupSize), marks.View);
            var got = await marks.CopyToHostAsync<int>();
            if (got[0] != 1 || got[1] != groups - 1)
                throw new Exception($"{groups:N0} groups of {groupSize}: first group ran: {got[0] == 1}, last group {got[1]:N0}");
        }
    });

    static int PageLockValue(int i, int round) => i * 7 + (i >> 13) + round * 1_000_003;

    static void ExpectPageLockValues(ReadOnlySpan<int> got, int round, string what)
    {
        for (int i = 0; i < got.Length; i++)
        {
            if (got[i] != PageLockValue(i, round))
                throw new Exception($"{what}: element {i} is {got[i]}, expected {PageLockValue(i, round)}");
        }
    }

    /// <summary>
    /// Page-locked arrays on OpenCL, whose copies return before they are done: up and down, an array disposed right after its copy was started, an
    /// array locked twice (OpenCL leaves two buffers over the same host memory undefined, so the second is not locked), and one in the middle
    /// of an array that is locked as a whole. Integrated GPUs do not lock, and have to give the same results.
    /// </summary>
    [TestMethod]
    public async Task OpenCL_PageLocked_CopiesBothWays() => await RunTest(async accelerator =>
    {
        const int Length = 16 * 1024 * 1024;
        bool locks = !((CLAccelerator)accelerator).Device.HasUnifiedMemory;
        using var device = accelerator.Allocate1D<int>(Length);
        for (int round = 0; round < 4; round++)
        {
            // Up, and gone before the copy is done
            var up = accelerator.AllocatePageLocked1D<int>(Length, true);
            var span = up.Span;
            for (int i = 0; i < span.Length; i++) span[i] = PageLockValue(i, round);
            device.View.CopyFrom(up.ArrayView);
            up.Dispose();
            span.Clear();
            ExpectPageLockValues(device.GetAsArray1D(), round, $"round {round}, up");

            // Down
            using var down = accelerator.AllocatePageLocked1D<int>(Length, true);
            device.View.CopyTo(down.ArrayView);
            accelerator.Synchronize();
            ExpectPageLockValues(down.Span, round, $"round {round}, down");
        }

        // The same memory twice, and a part of it
        var pinned = GC.AllocateUninitializedArray<int>(Length, pinned: true);
        for (int i = 0; i < Length; i++) pinned[i] = PageLockValue(i, 9);
        using (var whole = accelerator.CreatePageLockFromPinned(pinned))
        using (var again = accelerator.CreatePageLockFromPinned(pinned))
        using (var part = accelerator.CreatePageLockFromPinned<int>(System.Runtime.InteropServices.Marshal.UnsafeAddrOfPinnedArrayElement(pinned, 1000), 5000))
        {
            if (locks != whole is CLPageLockScope<int>)
                throw new Exception($"the array is locked: {!locks}, expected: {locks}");
            if (again is CLPageLockScope<int> || part is CLPageLockScope<int>)
                throw new Exception("memory that is locked already was locked again");
            foreach (var (scope, start) in new[] { (whole, 0), (again, 0), (part, 1000) })
            {
                device.MemSetToZero();
                device.View.SubView(start, scope.Length).CopyFrom(scope.ArrayView);
                accelerator.Synchronize();
                var got = device.GetAsArray1D();
                for (int i = 0; i < scope.Length; i++)
                {
                    if (got[start + i] != PageLockValue(start + i, 9))
                        throw new Exception($"scope at {start}: element {i} is {got[start + i]}");
                }
            }
        }
        using (var after = accelerator.CreatePageLockFromPinned(pinned))
        {
            if (locks != after is CLPageLockScope<int>)
                throw new Exception("the memory cannot be locked again after its lock has ended");
        }
        ExpectPageLockValues(pinned, 9, "the array after its locks");
        await Task.CompletedTask;
    });

    /// <summary>
    /// The aggressive page-locking mode locks a caller's own array for each copy, and ends the lock when the copy has been started.
    /// </summary>
    [TestMethod]
    public void OpenCL_PageLocked_AggressiveMode()
    {
        using var context = Context.Create(builder => builder.OpenCL().PageLocking(PageLockingMode.Aggressive));
        if (context.GetCLDevices().Count == 0)
            throw new UnsupportedTestException("No OpenCL devices found");
        using var accelerator = context.GetCLDevices()[0].CreateCLAccelerator(context);
        const int Length = 4 * 1024 * 1024;
        using var device = accelerator.Allocate1D<int>(Length);
        var source = new int[Length];
        var target = new int[Length];
        for (int round = 0; round < 8; round++)
        {
            for (int i = 0; i < Length; i++) source[i] = PageLockValue(i, round);
            device.View.CopyFromCPU(source);
            Array.Clear(target);
            device.View.CopyToCPU(target);
            ExpectPageLockValues(target, round, $"round {round}");
        }
    }

    [TestMethod]
    public async Task OpenCL_Flush_StartsTheWork() => await RunTest(async accelerator =>
        Console.WriteLine($"[report] OpenCL {accelerator.Name}: {await FlushCheck.Run(accelerator)}"));

    static void TimesThreePlusOneKernel(Index1D i, ArrayView<int> from, ArrayView<int> to) => to[i] = from[i] * 3 + 1;

    /// <summary>
    /// Kernels and copies that need the one before them, on a stream of ILGPU's own (its queue keeps the order) and on one made from a queue that may run
    /// its commands in any order.
    /// </summary>
    [TestMethod]
    public async Task OpenCL_CommandsKeepTheirOrder() => await RunTest(async accelerator =>
    {
        var cl = (CLAccelerator)accelerator;
        const int Length = 1 << 20;
        const int Steps = 60;
        var expected = new int[Length];
        for (int i = 0; i < Length; i++)
        {
            int v = i;
            for (int s = 0; s < Steps; s++) v = v * 3 + 1;
            expected[i] = v;
        }
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>>(TimesThreePlusOneKernel);
        foreach (bool outOfOrder in new[] { false, true })
        {
            AcceleratorStream stream;
            if (outOfOrder)
            {
                var error = CLAPI.CurrentAPI.CreateCommandQueue(cl.PlatformVersion, cl.DeviceId, cl.NativePtr,
                    CLCommandQueueProperties.CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, out IntPtr queue);
                if (error != CLError.CL_SUCCESS)
                {
                    Console.WriteLine($"[report] OpenCL {accelerator.Name}: no queue without order ({error})");
                    continue;
                }
                stream = cl.CreateStream(queue, true);
            }
            else
            {
                stream = accelerator.CreateStream();
            }
            using (stream)
            using (var a = accelerator.Allocate1D<int>(Length))
            using (var b = accelerator.Allocate1D<int>(Length))
            using (var c = accelerator.Allocate1D<int>(Length))
            {
                for (int round = 0; round < 5; round++)
                {
                    a.MemSetToZero(stream);
                    a.View.CopyFromCPU(stream, Enumerable.Range(0, Length).ToArray());
                    for (int s = 0; s < Steps; s += 2)
                    {
                        kernel(stream, Length, a.View, b.View);
                        c.View.CopyFrom(stream, b.View);
                        b.MemSet(stream, 0x55);
                        kernel(stream, Length, c.View, a.View);
                    }
                    var got = a.View.GetAsArray1D(stream);
                    for (int i = 0; i < Length; i++)
                    {
                        if (got[i] != expected[i])
                            throw new Exception($"{(outOfOrder ? "queue without order" : "own queue")}, round {round}: element {i} is {got[i]}, expected {expected[i]}");
                    }
                }
            }
        }
        await Task.CompletedTask;
    });

    /// <summary>
    /// fp32 division and sqrt with and without -cl-fp32-correctly-rounded-divide-sqrt on every OpenCL device: with it
    /// (the default) the results must be bit-exact with .NET; without it the mismatch count is reported (0 on NVIDIA,
    /// which rounds correctly anyway; AMD RX 590 gave 24f / 48 = 0.49999997). The red-check of the option on a device
    /// that uses the slack: the "off" line must show mismatches there.
    /// </summary>
    [TestMethod]
    public async Task OpenCL_CorrectlyRoundedDivideSqrt_OnAndOff()
    {
        bool saved = CLAccelerator.CorrectlyRoundedFp32DivideSqrt;
        try
        {
            using var probe = Context.Create(builder => builder.OpenCL());
            int devices = probe.GetCLDevices().Count;
            if (devices == 0)
                throw new UnsupportedTestException("No OpenCL devices found");
            var failures = new List<string>();
            for (int d = 0; d < devices; d++)
            {
                foreach (bool on in new[] { false, true })
                {
                    CLAccelerator.CorrectlyRoundedFp32DivideSqrt = on;
                    using var context = Context.Create(builder => builder.OpenCL());
                    var device = context.GetCLDevices()[d];
                    using var accelerator = device.CreateAccelerator(context);
                    var (bad, detail) = await FloatDivisionCheckAsync(accelerator);
                    Console.WriteLine($"[report] OpenCL {device.Name}: correctly rounded divide/sqrt option {(on ? "on" : "off")} (device supports it: {device.SupportsCorrectlyRoundedDivideSqrt}): {bad} mismatches");
                    if (on && bad > 0 && device.SupportsCorrectlyRoundedDivideSqrt)
                        failures.Add(detail);
                }
            }
            if (failures.Count > 0)
                throw new Exception(string.Join("\n", failures));
        }
        finally
        {
            CLAccelerator.CorrectlyRoundedFp32DivideSqrt = saved;
        }
    }

    static void HalfAbsKernel(Index1D i, ArrayView<ILGPU.Half> a, ArrayView<ILGPU.Half> o) =>
        o[i] = (ILGPU.Half)Math.Abs((float)a[i]);

    // At O2 InferKernelAddressSpaces types buffer pointers `global float*` (generic at O1). The emulated Half load/store
    // passed that float pointer to vload_half / vstore_half, which convert it to the generic and the global half overload
    // alike: "call to 'vload_half' is ambiguous", CL_BUILD_PROGRAM_FAILURE (42 OpenCL Half tests in the O2 sweep of
    // 2026-10-27). The pointer is now cast to a half pointer in its own address space. Builds its own O2 context because
    // the lane's accelerator runs at the default level, which was O1 when this was written.
    [TestMethod]
    public async Task O2_EmulatedHalf_LoadStore_Builds()
    {
        using var context = Context.Create(builder => builder.OpenCL().Optimize(OptimizationLevel.O2));
        var clDevices = context.GetCLDevices();
        if (clDevices.Count == 0)
            throw new UnsupportedTestException("No OpenCL devices found");
        using var accelerator = clDevices[0].CreateAccelerator(context);
        var input = new[] { -1.5f, 2f, -0.25f, 0f, -65504f };
        using var dIn = accelerator.Allocate1D(input.Select(f => (ILGPU.Half)f).ToArray());
        using var dOut = accelerator.Allocate1D<ILGPU.Half>(input.Length);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ILGPU.Half>, ArrayView<ILGPU.Half>>(HalfAbsKernel)(
            input.Length, dIn.View, dOut.View);
        await accelerator.SynchronizeAsync();
        var got = await dOut.CopyToHostAsync<ILGPU.Half>();
        for (int i = 0; i < input.Length; i++)
            if ((float)got[i] != Math.Abs(input[i]))
                throw new Exception($"|{input[i]}| at O2 = {(float)got[i]}, expected {Math.Abs(input[i])}");
    }

    protected override void RequireFeature(Accelerator accelerator, string featureName, string? reason = null)
    {
        if (accelerator is not ILGPU.Runtime.OpenCL.CLAccelerator clAccel)
            return;

        if (featureName == "subgroups")
        {
            if (!clAccel.Capabilities.SubGroups)
                throw new UnsupportedTestException(reason ?? "Subgroup support not available on this OpenCL device");
        }
        else if (featureName == "subgroup_shuffle")
        {
            // without sub-groups a warp is one thread, which has nobody to exchange with
            if (clAccel.Capabilities is { SubGroups: true, SubGroupShuffle: false })
                throw new UnsupportedTestException(reason ?? "Subgroup shuffle (Warp.Shuffle) requires cl_intel_subgroups or cl_khr_subgroup_shuffle on this OpenCL device");
        }
    }
}
