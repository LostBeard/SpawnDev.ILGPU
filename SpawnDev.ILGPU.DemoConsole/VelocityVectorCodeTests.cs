using System.Collections.Concurrent;
using System.Diagnostics.Tracing;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// The vector operations Velocity's kernels are made of: that they compute what C# computes for each lane, and that the JIT still puts them into the kernel instead of
/// calling them. A call for each operation keeps every result right and makes a kernel many times slower, so no other test sees it.
/// </summary>
public class VelocityVectorCodeTests
{
    #region Shifts

    // Called directly: the C# compiler masks a shift count itself, so no kernel written in C# reaches an operation with a count outside the type's width.
    static void ShiftsMatchHost<TVector32, TVector64>(string width)
        where TVector32 : struct
        where TVector64 : struct
    {
        var operations = typeof(Context).Assembly.GetType($"ILGPU.Backends.Velocity.Vec{width}.Vec{width}Operations", throwOnError: true)!;
        MethodInfo Operation(string name) => operations.GetMethod(name, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
            ?? throw new Exception($"Vec{width}Operations has no {name}");
        int lanes = Unsafe.SizeOf<TVector32>() / sizeof(int);
        int[] counts = { 0, 1, 7, 31, 32, 33, 62, 63, 64, 65, 100, -1, -32, -33, int.MaxValue, int.MinValue, 16, 5 };
        long[] samples = { 0, 1, -1, 5, -5, int.MaxValue, int.MinValue, long.MaxValue, long.MinValue, 0x123456789ABCDEF, -0x123456789ABCDEF, 0x80000000, 0xFFFFFFFF };

        var value32 = new int[lanes];
        var count32 = new int[lanes];
        var value64 = new long[lanes];
        var count64 = new long[lanes];
        for (int round = 0; round < counts.Length * samples.Length; round++)
        {
            // every lane has its own value and its own count
            for (int lane = 0; lane < lanes; lane++)
            {
                value64[lane] = samples[(round + lane) % samples.Length];
                value32[lane] = (int)value64[lane];
                count32[lane] = counts[(round / samples.Length + lane) % counts.Length];
                count64[lane] = count32[lane];
            }

            void Check32(string name, Func<int, int, int> host)
            {
                var result = (TVector32)Operation(name).Invoke(null, new object[]
                {
                    MemoryMarshal.Read<TVector32>(MemoryMarshal.AsBytes(value32.AsSpan())),
                    MemoryMarshal.Read<TVector32>(MemoryMarshal.AsBytes(count32.AsSpan()))
                })!;
                var got = new int[lanes];
                MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan()), in result);
                for (int lane = 0; lane < lanes; lane++)
                    if (got[lane] != host(value32[lane], count32[lane]))
                        throw new Exception($"{name}, {width} bits, lane {lane}: {value32[lane]} by {count32[lane]} = {got[lane]}, expected {host(value32[lane], count32[lane])}");
            }

            void Check64(string name, Func<long, long, long> host)
            {
                int half = lanes / 2;
                (TVector64, TVector64) Pair(long[] a) => (
                    MemoryMarshal.Read<TVector64>(MemoryMarshal.AsBytes(a.AsSpan(0, half))),
                    MemoryMarshal.Read<TVector64>(MemoryMarshal.AsBytes(a.AsSpan(half))));
                var (low, high) = ((TVector64, TVector64))Operation(name).Invoke(null, new object[] { Pair(value64), Pair(count64) })!;
                var got = new long[lanes];
                MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan(0, half)), in low);
                MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan(half)), in high);
                for (int lane = 0; lane < lanes; lane++)
                    if (got[lane] != host(value64[lane], count64[lane]))
                        throw new Exception($"{name}, {width} bits, lane {lane}: {value64[lane]} by {count64[lane]} = {got[lane]}, expected {host(value64[lane], count64[lane])}");
            }

            Check32("ShlI32", (v, n) => v << n);
            Check32("ShlU32", (v, n) => (int)((uint)v << n));
            Check32("ShrI32", (v, n) => v >> n);
            Check32("ShrU32", (v, n) => (int)((uint)v >> n));
            Check64("ShlI64", (v, n) => v << (int)n);
            Check64("ShlU64", (v, n) => (long)((ulong)v << (int)n));
            Check64("ShrI64", (v, n) => v >> (int)n);
            Check64("ShrU64", (v, n) => (long)((ulong)v >> (int)n));
        }
    }

    [TestMethod]
    public void VelocityShifts_EveryLaneItsOwnCount_MatchHost_Vector128() => ShiftsMatchHost<Vector128<int>, Vector128<long>>("128");

    [TestMethod]
    public void VelocityShifts_EveryLaneItsOwnCount_MatchHost_Vector256() => ShiftsMatchHost<Vector256<int>, Vector256<long>>("256");

    [TestMethod]
    public void VelocityShifts_EveryLaneItsOwnCount_MatchHost_Vector512() => ShiftsMatchHost<Vector512<int>, Vector512<long>>("512");

    #endregion

    #region Inlining

    /// <summary>What the JIT says about each call in a method made at run time (a Velocity kernel is one): inlined, or why not.</summary>
    sealed class InliningListener : EventListener
    {
        const EventKeywords JitTracing = (EventKeywords)0x1000;
        public readonly ConcurrentQueue<string> Inlined = new();
        public readonly ConcurrentQueue<(string Method, string Reason)> Refused = new();

        protected override void OnEventSourceCreated(EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime") EnableEvents(source, EventLevel.Verbose, JitTracing);
        }

        protected override void OnEventWritten(EventWrittenEventArgs e)
        {
            if (e.EventName?.StartsWith("MethodJitInlining") != true || e.PayloadNames == null) return;
            string Field(string name)
            {
                int k = e.PayloadNames.IndexOf(name);
                return k < 0 ? "" : e.Payload![k]?.ToString() ?? "";
            }
            if (Field("MethodBeingCompiledNamespace") != "dynamicClass") return;
            if (e.EventName.StartsWith("MethodJitInliningSucceeded")) Inlined.Enqueue(Field("InlineeName"));
            else if (e.EventName.StartsWith("MethodJitInliningFailed")) Refused.Enqueue((Field("InlineeName"), Field("FailReason")));
        }
    }

    // 24 reads at addresses of their own, with shifts and sums between them: what a kernel over packed weights looks like
    static void ManyReadsKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o)
    {
        int s = a[i] + (b[i] << 3);
        s += a[i + 1] ^ (b[i + 1] >> 2);
        s += a[i + 2] ^ (b[i + 2] >> 3);
        s += a[i + 3] ^ (b[i + 3] >> 4);
        s += a[i + 4] ^ (b[i + 4] >> 5);
        s += a[i + 5] ^ (b[i + 5] >> 6);
        s += a[i + 6] ^ (b[i + 6] >> 7);
        s += a[i + 7] ^ (b[i + 7] >> 8);
        s += a[i + 8] ^ (b[i + 8] >> 9);
        s += a[i + 9] ^ (b[i + 9] >> 10);
        s += a[i + 10] ^ (b[i + 10] >> 11);
        s += a[i + 11] ^ (b[i + 11] >> 12);
        o[i] = s;
    }

    [TestMethod]
    public async Task VelocityKernel_ManyReads_JitStillInlinesTheOperations_Vector256()
    {
        const int n = 1000;
        var a = new int[n + 16];
        var b = new int[n + 16];
        for (int k = 0; k < a.Length; k++) { a[k] = k * 7919 - 100000; b[k] = k * -104729 + 5; }

        using var listener = new InliningListener();
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        using var bufferA = accelerator.Allocate1D(a);
        using var bufferB = accelerator.Allocate1D(b);
        using var output = accelerator.Allocate1D<int>(n);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(ManyReadsKernel)(n, bufferA.View, bufferB.View, output.View);
        await accelerator.SynchronizeAsync();
        var got = await output.CopyToHostAsync<int>();
        for (int i = 0; i < n; i++)
        {
            int want = a[i] + (b[i] << 3);
            for (int k = 1; k < 12; k++) want += a[i + k] ^ (b[i + k] >> (k + 1));
            if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
        }

        // The runtime hands its events over on a thread of its own
        for (int wait = 0; wait < 100 && listener.Inlined.Count(m => m == "Load32") < 24; wait++) await Task.Delay(50);
        int loads = listener.Inlined.Count(m => m == "Load32");
        var full = listener.Refused.Where(r => r.Reason == "too many locals").ToArray();
        if (full.Length > 0)
            throw new Exception($"The JIT stopped inlining, the kernel has too many locals: {full.Length} calls stay, the first is {full[0].Method}; {loads} of 24 reads are inlined");
        if (loads < 24) throw new Exception($"{loads} of 24 reads are inlined ({listener.Inlined.Count} calls inlined, {listener.Refused.Count} refused)");
    }

    #endregion

    #region Size

    /// <summary>How the JIT compiled the Velocity kernels of this process: "MinOptJitted" is without any optimization.</summary>
    sealed class KernelTierListener : EventListener
    {
        const EventKeywords Jit = (EventKeywords)0x10;
        public readonly ConcurrentQueue<(int Tier, uint Bytes)> Kernels = new();

        protected override void OnEventSourceCreated(EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime") EnableEvents(source, EventLevel.Verbose, Jit);
        }

        protected override void OnEventWritten(EventWrittenEventArgs e)
        {
            if (e.EventName?.StartsWith("MethodLoadVerbose") != true || e.PayloadNames == null) return;
            string Field(string name) => e.Payload![e.PayloadNames.IndexOf(name)]?.ToString() ?? "";
            if (Field("MethodNamespace") == "dynamicClass" && Field("MethodName") == "ILGPULauncher")
                Kernels.Enqueue(((int)(uint.Parse(Field("MethodFlags")) >> 7) & 7, uint.Parse(Field("MethodSize"))));
        }
    }

    const int MinOptJitted = 1;

    static float FourBytes(int w, int x, float scale) =>
        ((w << 24) >> 24) * scale + ((w << 16) >> 24) * (x >> 3) + ((w << 8) >> 24) * scale * (x >> 5) + (w >> 24) * (x >> 7);

    static float SixteenBytes(ArrayView<int> a, int i, int x, float scale) =>
        FourBytes(a[i], x, scale) + FourBytes(a[i + 1], x, scale) * 3f + FourBytes(a[i + 2], x, scale) * 5f + FourBytes(a[i + 3], x, scale) * 7f;

    // 16 words of packed bytes, unpacked by shifts
    static float Part(ArrayView<int> a, int i, int k, int x) =>
        SixteenBytes(a, i + k, x, 0.5f) + SixteenBytes(a, i + k + 4, x, 0.25f) + SixteenBytes(a, i + k + 8, x, 0.75f) + SixteenBytes(a, i + k + 12, x, 1.5f);

    static float SixParts(ArrayView<int> a, int i, int x) => Part(a, i, 0, x) + Part(a, i, 16, x) + Part(a, i, 32, x) + Part(a, i, 48, x) + Part(a, i, 64, x) + Part(a, i, 80, x);
    static void Parts6Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]);
    static void Parts7Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + Part(a, i, 96, a[i]);
    static void Parts8Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + Part(a, i, 96, a[i]) + Part(a, i, 112, a[i]);
    static void Parts9Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + Part(a, i, 96, a[i]) + Part(a, i, 112, a[i]) + Part(a, i, 128, a[i]);
    static void Parts11Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + Part(a, i, 96, a[i]) + Part(a, i, 112, a[i]) + Part(a, i, 128, a[i]) + Part(a, i, 144, a[i]) + Part(a, i, 160, a[i]);
    static void Parts18Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + SixParts(a, i + 96, a[i]) + SixParts(a, i + 192, a[i]);

    static float PartsExpected(int[] a, int i, int parts)
    {
        float Sixteen(int k, float scale) => FourBytes(a[k], a[i], scale) + FourBytes(a[k + 1], a[i], scale) * 3f + FourBytes(a[k + 2], a[i], scale) * 5f + FourBytes(a[k + 3], a[i], scale) * 7f;
        float One(int k) => Sixteen(i + k, 0.5f) + Sixteen(i + k + 4, 0.25f) + Sixteen(i + k + 8, 0.75f) + Sixteen(i + k + 12, 1.5f);
        float Six(int k) => One(k) + One(k + 16) + One(k + 32) + One(k + 48) + One(k + 64) + One(k + 80);
        float s = Six(0);
        if (parts == 18) return s + Six(96) + Six(192);
        for (int part = 6; part < parts; part++) s += One(16 * part);
        return s;
    }

    /// <summary>
    /// .NET's JIT compiles a method of more than 60,000 bytes of IL without any optimization and says nothing. ML's kernel for Q8_0 rows was such a method until 2026-12-28.
    /// </summary>
    static async Task LargeKernelIsOptimized(VelocityDeviceType width, Action<Index1D, ArrayView<int>, ArrayView<float>> kernel, int parts, bool tooLarge = false)
    {
        const int n = 1000;
        var a = new int[n + 16 * parts];
        for (int k = 0; k < a.Length; k++) a[k] = k * -1640531527 + 12345;

        var said = new StringWriter();
        using var trace = new System.Diagnostics.TextWriterTraceListener(said);
        System.Diagnostics.Trace.Listeners.Add(trace);
        using var listener = new KernelTierListener();
        using var context = Context.Create(builder => builder.Velocity(width));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        using var input = accelerator.Allocate1D(a);
        using var output = accelerator.Allocate1D<float>(n);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>>(kernel)(n, input.View, output.View);
        await accelerator.SynchronizeAsync();
        var got = await output.CopyToHostAsync<float>();
        for (int i = 0; i < n; i++)
        {
            float want = PartsExpected(a, i, parts);
            if (!(Math.Abs(got[i] - want) <= 1e-4f * Math.Abs(want) + 1f)) throw new Exception($"thread {i}: {got[i]}, expected {want}");
        }

        // The kernel is by far the largest; the others are launchers
        for (int wait = 0; wait < 100 && !listener.Kernels.Any(k => k.Bytes > 10_000); wait++) await Task.Delay(50);
        string all = string.Join("; ", listener.Kernels.Select(k => $"tier {k.Tier}, {k.Bytes:N0} bytes"));
        Console.WriteLine($"[report] {width}, {parts} parts: {all}");
        if (!listener.Kernels.Any(k => k.Bytes > 10_000)) throw new Exception($"the runtime did not say how it compiled the kernel ({all})");
        System.Diagnostics.Trace.Listeners.Remove(trace);
        bool warned = said.ToString().Contains("is too large for .NET's JIT");
        Console.WriteLine($"[report] {width}: {said.ToString().Trim()}");
        if (listener.Kernels.Any(k => k.Tier == MinOptJitted) != tooLarge) throw new Exception($"{(tooLarge ? "the JIT optimized a kernel that was to be too large for it" : "the kernel is compiled without optimization")}: {all}");
        if (warned != tooLarge) throw new Exception(tooLarge ? "nothing said that the kernel is too large" : $"a warning about a kernel that the JIT optimizes: {said}");
    }

    [TestMethod]
    public Task VelocityKernel_Large_JitStillOptimizes_Vector128() => LargeKernelIsOptimized(VelocityDeviceType.Vector128, Parts7Kernel, 7);

    [TestMethod]
    public Task VelocityKernel_Large_JitStillOptimizes_Vector256() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts7Kernel, 7);

    /// <summary>A kernel that is too large all the same says so, with its name, and computes the right numbers.</summary>
    [TestMethod]
    public Task VelocityKernel_TooLarge_SaysSo_Vector256() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts18Kernel, 18, tooLarge: true);

    [TestMethod] public Task Sizes_6() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts6Kernel, 6);
    [TestMethod] public Task Sizes_7() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts7Kernel, 7);
    [TestMethod] public Task Sizes_8() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts8Kernel, 8);
    [TestMethod] public Task Sizes_9() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts9Kernel, 9);
    [TestMethod] public Task Sizes_11() => LargeKernelIsOptimized(VelocityDeviceType.Vector256, Parts11Kernel, 11);

    #endregion

    #region Constant shifts

    static void ConstantShiftsKernel(Index1D i, ArrayView<int> a, ArrayView<long> o)
    {
        int v = a[i]; uint u = (uint)v; short s = (short)v; byte b = (byte)v; long l = v; sbyte c = (sbyte)v; ushort t = (ushort)v;
        int k = i * 24;
        o[k] = v << 0; o[k + 1] = v << 1; o[k + 2] = v << 31; o[k + 3] = v >> 0; o[k + 4] = v >> 1; o[k + 5] = v >> 31;
        o[k + 6] = u >> 1; o[k + 7] = u >> 31; o[k + 8] = u << 17; o[k + 9] = v >>> 9;
        o[k + 10] = (short)(s << 9); o[k + 11] = s >> 5; o[k + 12] = (byte)(b << 3); o[k + 13] = b >> 2; o[k + 14] = c >> 3; o[k + 15] = t >> 11;
        o[k + 16] = l << 40; o[k + 17] = l >> 7; o[k + 18] = (long)((ulong)l >> 33);
        // the same value stored once and used twice, and once in a branch
        int w = (v << 5) >> 9; o[k + 19] = w ^ w * 3;
        int z = v >> 4; if ((v & 1) != 0) z = z << 2; o[k + 20] = z;
        o[k + 21] = 1 << 7; o[k + 22] = (v << 24) >> 24; o[k + 23] = (u << 8) >> 24;
    }

    /// <summary>A shift by a constant is an instruction of its own: every type, the ends of the range, and values that stay on the stack.</summary>
    [TestMethod]
    public async Task VelocityShifts_ByAConstant_MatchHost()
    {
        const int n = 333;
        var a = new int[n];
        for (int k = 0; k < n; k++) a[k] = k * -1640531527 + 12345;
        a[0] = int.MinValue; a[1] = int.MaxValue; a[2] = -1; a[3] = 0;
        foreach (var width in new[] { VelocityDeviceType.Scalar2, VelocityDeviceType.Vector128, VelocityDeviceType.Vector256, VelocityDeviceType.Vector512 })
        {
            using var context = Context.Create(builder => builder.Velocity(width));
            using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
            accelerator.HostLaunchMaxThreads = 0;
            accelerator.AdaptiveHostLaunches = false;
            using var input = accelerator.Allocate1D(a);
            using var output = accelerator.Allocate1D<long>(24 * n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ConstantShiftsKernel)(n, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<long>();
            for (int i = 0; i < n; i++)
            {
                int v = a[i]; uint u = (uint)v; short s = (short)v; byte b = (byte)v; long l = v; sbyte c = (sbyte)v; ushort t = (ushort)v; int w = (v << 5) >> 9;
                long[] want = { v, v << 1, v << 31, v, v >> 1, v >> 31, u >> 1, u >> 31, u << 17, v >>> 9, (short)(s << 9), s >> 5, (byte)(b << 3), b >> 2, c >> 3, t >> 11,
                    l << 40, l >> 7, (long)((ulong)l >> 33), w ^ w * 3, (v & 1) != 0 ? (v >> 4) << 2 : v >> 4, 128, (sbyte)v, (u << 8) >> 24 };
                for (int k = 0; k < want.Length; k++)
                    if (got[24 * i + k] != want[k]) throw new Exception($"{width}: result {k} of {v}: {got[24 * i + k]}, expected {want[k]}");
            }
        }
    }

    #endregion
}
