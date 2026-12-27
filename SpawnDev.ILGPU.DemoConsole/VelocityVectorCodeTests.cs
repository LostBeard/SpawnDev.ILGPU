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
}
