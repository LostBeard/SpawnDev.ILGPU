using System.Collections.Concurrent;
using System.Diagnostics.Tracing;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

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

    #region Shuffles

    // Every lane takes the value of a lane of its choice; a number outside the warp is the first or the last lane.
    static void ShuffleMatchesHost<TVector32>(string width) where TVector32 : struct
    {
        var shuffle = typeof(Context).Assembly.GetType($"ILGPU.Backends.Velocity.Vec{width}.Vec{width}Operations", throwOnError: true)!
            .GetMethod("Shuffle32", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic) ?? throw new Exception($"Vec{width}Operations has no Shuffle32");
        int lanes = Unsafe.SizeOf<TVector32>() / sizeof(int);
        TVector32 Vector(int[] a) => MemoryMarshal.Read<TVector32>(MemoryMarshal.AsBytes(a.AsSpan()));
        var random = new Random(3);
        var value = Enumerable.Range(0, lanes).Select(k => k * -1640531527 + 77).ToArray();
        for (int round = 0; round < 200; round++)
        {
            var from = Enumerable.Range(0, lanes).Select(k => round < lanes ? k ^ round : round < 150 ? random.Next(lanes) : random.Next(5) == 0 ? (random.Next(2) == 0 ? int.MinValue : int.MaxValue) : random.Next(-3, lanes + 3)).ToArray();
            var got = new int[lanes];
            var result = (TVector32)shuffle.Invoke(null, new object[] { Vector(Enumerable.Repeat(-1, lanes).ToArray()), Vector(value), Vector(from) })!;
            MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan()), in result);
            for (int lane = 0; lane < lanes; lane++)
                if (got[lane] != value[Math.Clamp(from[lane], 0, lanes - 1)])
                    throw new Exception($"Shuffle32, {width} bits, lane {lane} from {from[lane]}: {got[lane]}, expected {value[Math.Clamp(from[lane], 0, lanes - 1)]}");
        }
    }

    [TestMethod]
    public void VelocityShuffle_AnyLane_MatchesHost_Vector128() => ShuffleMatchesHost<Vector128<int>>("128");

    [TestMethod]
    public void VelocityShuffle_AnyLane_MatchesHost_Vector256() => ShuffleMatchesHost<Vector256<int>>("256");

    [TestMethod]
    public void VelocityShuffle_AnyLane_MatchesHost_Vector512() => ShuffleMatchesHost<Vector512<int>>("512");

    // The dot product of 64 numbers for each group of one warp, as in attention: 64 / lanes products a lane, then the lanes are added with ShuffleXor.
    static void LaneSumKernel(ArrayView<float> a, ArrayView<float> b, ArrayView<float> o)
    {
        float s = 0f; int lanes = Group.Dimension.X;
        for (int k = Group.IdxX; k < 64; k += lanes) s = float.MultiplyAddEstimate(a[Grid.IdxX * 64 + k], b[k], s);
        for (int offset = lanes >> 1; offset > 0; offset >>= 1) s += Warp.ShuffleXor(s, offset);
        if (Group.IdxX == 0) o[Grid.IdxX] = s;
    }

    static async Task LaneSumReport(VelocityDeviceType width)
    {
        const int dots = 1 << 14;
        using var context = Context.Create(builder => builder.Velocity(width).EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.AdaptiveHostLaunches = false;
        float[] a = Enumerable.Range(0, dots * 64).Select(k => (float)(k * 7 % 17 - 8)).ToArray(), b = Enumerable.Range(0, 64).Select(k => (float)(k % 9 - 4)).ToArray();
        using var da = accelerator.Allocate1D(a); using var db = accelerator.Allocate1D(b); using var o = accelerator.Allocate1D<float>(dots);
        var kernel = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<float>>(LaneSumKernel);
        double best = double.MaxValue;
        for (int r = 0; r < 200; r++)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            kernel(new KernelConfig(dots, accelerator.WarpSize), da.View, db.View, o.View); await accelerator.SynchronizeAsync();
            best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
        }
        var got = await o.CopyToHostAsync();
        for (int i = 0; i < dots; i++)
        {
            float want = 0; for (int k = 0; k < 64; k++) want += a[i * 64 + k] * b[k];
            if (got[i] != want) throw new Exception($"dot {i}: {got[i]}, expected {want}");
        }
        Console.WriteLine($"[report] {accelerator.Name}, {Environment.ProcessorCount} processors: {dots} dot products of 64 numbers, lanes added with ShuffleXor, best of 200: {best * 1000:F0} us, {best * 1e6 / dots:F1} ns each");
    }

    // Every lane reads somewhere else: a table that numbers point into
    static void ScatteredKernel(Index1D i, ArrayView<int> places, ArrayView<float> table, ArrayView<float> o, int n)
    {
        float s = 0f;
        for (int k = 0; k < n; k++) s = s * 0.5f + table[places[(i + k * 61) & 16383]];
        o[i] = s;
    }

    static void ScatteredLongKernel(Index1D i, ArrayView<int> places, ArrayView<double> table, ArrayView<double> o, int n)
    {
        double s = 0;
        for (int k = 0; k < n; k++) s = s * 0.5 + table[places[(i + k * 61) & 16383]];
        o[i] = s;
    }

    // Two thirds of the lanes read
    static void ScatteredMaskKernel(Index1D i, ArrayView<int> places, ArrayView<float> table, ArrayView<float> o, int n)
    {
        float s = 0f;
        for (int k = 0; k < n; k++)
            if ((i + k) % 3 != 0) s = s * 0.5f + table[places[(i + k * 61) & 16383]];
        o[i] = s;
    }

    static async Task ScatteredReport(VelocityDeviceType type)
    {
        const int threads = 1 << 16, n = 64;
        using var context = Context.Create(builder => builder.Velocity(type));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.AdaptiveHostLaunches = false;
        var random = new Random(3);
        using var places = accelerator.Allocate1D(Enumerable.Range(0, 16384).Select(_ => random.Next(4096)).ToArray());
        async Task Time<T>(string name, Action<Index1D, ArrayView<int>, ArrayView<T>, ArrayView<T>, int> function, T[] values) where T : unmanaged
        {
            using var table = accelerator.Allocate1D(values); using var o = accelerator.Allocate1D<T>(threads);
            var kernel = accelerator.LoadAutoGroupedStreamKernel(function);
            double best = double.MaxValue;
            for (int r = 0; r < 40; r++)
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                kernel(threads, places.View, table.View, o.View, n);
                await accelerator.SynchronizeAsync();
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }
            Console.WriteLine($"[report] {name} {best:F2} ms");
        }
        await Time("scattered floats", ScatteredKernel, Enumerable.Range(0, 4096).Select(k => k * 0.25f).ToArray());
        await Time("scattered doubles", ScatteredLongKernel, Enumerable.Range(0, 4096).Select(k => k * 0.25).ToArray());
        await Time("scattered bytes", ScatteredBytesKernel, Enumerable.Range(0, 4096).Select(k => (byte)(k * 37)).ToArray());
        await Time<float>("scattered writes", (i, places, _, o, n) => ScatteredWriteKernel(i, places, o, n), new float[4096]);
        await Time("scattered floats for some lanes", ScatteredMaskKernel, Enumerable.Range(0, 4096).Select(k => k * 0.25f).ToArray());
    }

    static void ScatteredWriteKernel(Index1D i, ArrayView<int> places, ArrayView<float> o, int n)
    {
        // (4096 threads that follow each other have a part of their own: processors that write to the same places wait for each other)
        int part = i & ~4095;
        for (int k = 0; k < n; k++) o[part + places[(i + k * 61) & 16383]] = i;
    }

    static void ScatteredBytesKernel(Index1D i, ArrayView<int> places, ArrayView<byte> table, ArrayView<byte> o, int n)
    {
        int s = 0;
        for (int k = 0; k < n; k++) s = (s >> 1) + table[places[(i + k * 61) & 16383]];
        o[i] = (byte)s;
    }

    // Reads and writes in places of their own. A thread that must do neither has a place far outside the memory: whoever touches it for an inactive lane ends the process.
    static void ScatteredPlacesKernel<T>(Index1D i, ArrayView<int> places, ArrayView<T> table, ArrayView<T> all, ArrayView<T> some) where T : unmanaged
    {
        int at = places[i];
        all[at] = table[at ^ 5];
        long far = (i & 3) == 1 ? at * 2_000_000_000L + 4_000_000_000L : at;
        if ((i & 3) != 1) some[far] = table[far];
    }

    static async Task ScatteredPlaces(VelocityDeviceType type)
    {
        if (type == VelocityDeviceType.Vector512 && !System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated || type == VelocityDeviceType.Vector256 && !System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
            throw new UnsupportedTestException($"This processor has no {type}");
        const int count = 4096;
        using var context = Context.Create(builder => builder.Velocity(type));
        using var accelerator = context.GetVelocityDevice(0).CreateAccelerator(context);
        if (accelerator is VelocityAccelerator velocity) velocity.AdaptiveHostLaunches = false;
        var random = new Random(5);
        var order = Enumerable.Range(0, count).ToArray();
        random.Shuffle(order);
        using var places = accelerator.Allocate1D(order);
        async Task Check<T>(Func<int, T> number) where T : unmanaged
        {
            var values = Enumerable.Range(0, count).Select(number).ToArray();
            using var table = accelerator.Allocate1D(values);
            using var all = accelerator.Allocate1D<T>(count); using var some = accelerator.Allocate1D<T>(count);
            some.MemSetToZero();
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<T>, ArrayView<T>, ArrayView<T>>(ScatteredPlacesKernel)(count, places.View, table.View, all.View, some.View);
            await accelerator.SynchronizeAsync();
            var (gotAll, gotSome) = (await all.CopyToHostAsync(), await some.CopyToHostAsync());
            for (int i = 0; i < count; i++)
            {
                int at = order[i];
                T want = (i & 3) != 1 ? values[at] : default;
                if (!gotAll[at].Equals(values[at ^ 5])) throw new Exception($"{type}, {typeof(T).Name}, thread {i}, all lanes: {gotAll[at]}, expected {values[at ^ 5]}");
                if (!gotSome[at].Equals(want)) throw new Exception($"{type}, {typeof(T).Name}, thread {i}, some lanes: {gotSome[at]}, expected {want}");
            }
        }
        await Check(k => (byte)(k * 37 + 200)); await Check(k => (sbyte)(k * 37 + 200));
        await Check(k => (short)(k * 7919 + 40000)); await Check(k => (ushort)(k * 7919 + 40000));
        await Check(k => k * 1_000_003); await Check(k => k * 0.5f - 700);
        await Check(k => k * 1_000_000_000_039L); await Check(k => k * 0.25 - 300);
    }

    [TestMethod]
    public Task ScatteredPlaces_Scalar2() => ScatteredPlaces(VelocityDeviceType.Scalar2);

    [TestMethod]
    public Task ScatteredPlaces_Vector128() => ScatteredPlaces(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task ScatteredPlaces_Vector256() => ScatteredPlaces(VelocityDeviceType.Vector256);

    [TestMethod]
    public Task ScatteredPlaces_Vector512() => ScatteredPlaces(VelocityDeviceType.Vector512);

    [TestMethod]
    public Task Scattered_Report_Vector256() => ScatteredReport(VelocityDeviceType.Vector256);

    [TestMethod]
    public Task LaneSum_Report_Vector128() => LaneSumReport(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task LaneSum_Report_Vector256() => LaneSumReport(VelocityDeviceType.Vector256);

    #endregion

    #region 16-bit floats

    // Every code of Half and BFloat16 to float, and to both formats every float next to a code or to the middle of two, NaNs, and random ones: the bits of the C# conversions
    static void NarrowFloatsMatchHost<TVector32>(string width) where TVector32 : struct
    {
        var operations = typeof(Context).Assembly.GetType($"ILGPU.Backends.Velocity.Vec{width}.Vec{width}Operations", throwOnError: true)!;
        int lanes = Unsafe.SizeOf<TVector32>() / sizeof(int);
        void Compare(string name, int[] input, Func<int, int> expected)
        {
            var operation = (operations.GetMethod(name, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic) ?? throw new Exception($"no {name}")).CreateDelegate<Func<TVector32, TVector32>>();
            var got = new int[lanes];
            for (int i = 0; i + lanes <= input.Length; i += lanes)
            {
                MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan()), operation(MemoryMarshal.Read<TVector32>(MemoryMarshal.AsBytes(input.AsSpan(i, lanes)))));
                for (int k = 0; k < lanes; k++)
                    if (got[k] != expected(input[i + k])) throw new Exception($"{name}, {width} bits: 0x{input[i + k]:X8} gives 0x{got[k]:X8}, expected 0x{expected(input[i + k]):X8}");
            }
        }
        var codes = Enumerable.Range(0, 1 << 16).ToArray();
        Compare("DecodeNarrowF16", codes, c => BitConverter.SingleToInt32Bits((float)Half.FromRawBits((ushort)c)));
        Compare("DecodeNarrowBF16", codes, c => BitConverter.SingleToInt32Bits((float)BFloat16.FromRawBits((ushort)c)));
        var random = new Random(16);
        foreach (var (name, decode, encode) in new (string, Func<int, float>, Func<int, int>)[]
        {
            ("EncodeNarrowF16", c => (float)Half.FromRawBits((ushort)c), x => ((Half)BitConverter.Int32BitsToSingle(x)).RawValue),
            ("EncodeNarrowBF16", c => (float)BFloat16.FromRawBits((ushort)c), x => ((BFloat16)BitConverter.Int32BitsToSingle(x)).RawValue),
        })
        {
            var floats = new List<int>();
            foreach (int code in codes)
            {
                int bits = BitConverter.SingleToInt32Bits(decode(code)), next = BitConverter.SingleToInt32Bits(decode(code + 1)), middle = (int)(((uint)bits + (ulong)(uint)next) / 2);
                for (int d = -1; d <= 1; d++) { floats.Add(bits + d); floats.Add(middle + d); }
            }
            for (int k = 0; k < 2_000_000; k++) floats.Add(random.Next(int.MinValue, int.MaxValue));
            Compare(name, floats.ToArray(), encode);
        }
    }

    [TestMethod]
    public void VelocityNarrowFloats_EveryCode_MatchHost_Vector128() => NarrowFloatsMatchHost<Vector128<int>>("128");

    [TestMethod]
    public void VelocityNarrowFloats_EveryCode_MatchHost_Vector256() => NarrowFloatsMatchHost<Vector256<int>>("256");

    [TestMethod]
    public void VelocityNarrowFloats_EveryCode_MatchHost_Vector512() => NarrowFloatsMatchHost<Vector512<int>>("512");

    // Conversions between the integer types of a lane, and to and from float: every code of the lower 16 bits with different upper ones, the ends of the range, and random numbers. C#'s casts give the expected bits
    static void NarrowIntegersMatchHost<TVector32>(string width) where TVector32 : struct
    {
        var operations = typeof(Context).Assembly.GetType($"ILGPU.Backends.Velocity.Vec{width}.Vec{width}Operations", throwOnError: true)!;
        int lanes = Unsafe.SizeOf<TVector32>() / sizeof(int), compared = 0;
        var input = new List<int>();
        var random = new Random(8);
        for (int c = 0; c < 1 << 16; c++) { input.Add(c); input.Add(c | -65536); input.Add(c | random.Next() << 16); input.Add(BitConverter.SingleToInt32Bits(c - 32768f)); input.Add(BitConverter.SingleToInt32Bits((c - 32768) * 0.37f)); }
        foreach (var x in new[] { 0f, -0f, 0.99f, -0.99f, 2147483520f, 2147483648f, -2147483648f, -2147483904f, 4294967296f, 1e20f, -1e20f, float.NaN, -float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon }) input.Add(BitConverter.SingleToInt32Bits(x));
        while (input.Count < 1_000_000 || input.Count % 16 != 0) input.Add(random.Next(int.MinValue, int.MaxValue));
        var lane = input.ToArray(); var got = new int[lanes];
        var types = new (string Name, int Size, Func<int, int> Extend, Func<float, int> OfFloat)[]
        {
            ("Int8", 1, v => (sbyte)v, x => (sbyte)x), ("UInt8", 1, v => (byte)v, x => (byte)x), ("Int16", 2, v => (short)v, x => (short)x), ("UInt16", 2, v => (ushort)v, x => (ushort)x), ("Int32", 4, v => v, x => (int)x), ("UInt32", 4, v => v, x => (int)(uint)x),
        };
        void Compare(string name, Func<int, int> expected)
        {
            var operation = (operations.GetMethod(name, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic) ?? throw new Exception($"no {name}")).CreateDelegate<Func<TVector32, TVector32>>();
            for (int i = 0; i < lane.Length; i += lanes)
            {
                MemoryMarshal.Write(MemoryMarshal.AsBytes(got.AsSpan()), operation(MemoryMarshal.Read<TVector32>(MemoryMarshal.AsBytes(lane.AsSpan(i, lanes)))));
                for (int k = 0; k < lanes; k++)
                    if (got[k] != expected(lane[i + k])) throw new Exception($"{name}, {width} bits: 0x{lane[i + k]:X8} gives 0x{got[k]:X8}, expected 0x{expected(lane[i + k]):X8}");
            }
            compared++;
        }
        foreach (var source in types)
        {
            // (types of the same size share their lanes: nothing is converted)
            foreach (var target in types)
                if (source.Size != target.Size) Compare($"Convert{source.Name}To{target.Name}_32", v => target.Extend(source.Extend(v)));
            if (source.Size == 4) continue;
            Compare($"Convert{source.Name}ToFloat_32", v => BitConverter.SingleToInt32Bits((float)source.Extend(v)));
            Compare($"ConvertFloatTo{source.Name}_32", v => source.OfFloat(BitConverter.Int32BitsToSingle(v)));
        }
        Console.WriteLine($"[report] {width} bits: {compared} conversions of {lane.Length} numbers");
    }

    [TestMethod]
    public void VelocityNarrowIntegers_EveryCode_MatchHost_Vector128() => NarrowIntegersMatchHost<Vector128<int>>("128");

    [TestMethod]
    public void VelocityNarrowIntegers_EveryCode_MatchHost_Vector256() => NarrowIntegersMatchHost<Vector256<int>>("256");

    [TestMethod]
    public void VelocityNarrowIntegers_EveryCode_MatchHost_Vector512() => NarrowIntegersMatchHost<Vector512<int>>("512");

    // As in attention: a lane is a query of 64 numbers, and all lanes read the same key
    static void ScoresKernel<T>(ArrayView<float> queries, ArrayView<T> keys, ArrayView<float> o) where T : unmanaged, System.Numerics.INumber<T>
    {
        int lanes = Group.Dimension.X, lane = Group.IdxX, key = Grid.IdxX * 64;
        float s = 0f;
        for (int k = 0; k < 64; k++) s = float.MultiplyAddEstimate(queries[k * lanes + lane], PrecisionConvert.ConvertToSingle(keys[key + k]), s);
        o[Grid.IdxX * lanes + lane] = s;
    }

    // the same with BFloat16 as its bits, how ML reads them
    static void ScoresOfBitsKernel(ArrayView<float> queries, ArrayView<ushort> keys, ArrayView<float> o)
    {
        int lanes = Group.Dimension.X, lane = Group.IdxX, key = Grid.IdxX * 64;
        float s = 0f;
        for (int k = 0; k < 64; k++) s = float.MultiplyAddEstimate(queries[k * lanes + lane], Interop.IntAsFloat((uint)keys[key + k] << 16), s);
        o[Grid.IdxX * lanes + lane] = s;
    }

    static Task<double> ScoresTime<T>(VelocityAccelerator accelerator, Func<float, T> convert) where T : unmanaged, System.Numerics.INumber<T> => ScoresTime(accelerator, convert, ScoresKernel<T>);

    static async Task<double> ScoresTime<T>(VelocityAccelerator accelerator, Func<float, T> convert, Action<ArrayView<float>, ArrayView<T>, ArrayView<float>> scores) where T : unmanaged
    {
        const int keys = 1 << 12; int lanes = accelerator.WarpSize;
        float[] q = Enumerable.Range(0, 64 * lanes).Select(k => (float)(k * 5 % 13 - 6)).ToArray(), all = Enumerable.Range(0, keys * 64).Select(k => (float)(k * 7 % 17 - 8)).ToArray();
        using var queries = accelerator.Allocate1D(q); using var store = accelerator.Allocate1D(all.Select(convert).ToArray()); using var o = accelerator.Allocate1D<float>(keys * lanes);
        var kernel = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<T>, ArrayView<float>>(scores);
        double best = double.MaxValue;
        for (int r = 0; r < 200; r++)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            kernel(new KernelConfig(keys, lanes), queries.View, store.View, o.View); await accelerator.SynchronizeAsync();
            best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
        }
        var got = await o.CopyToHostAsync();
        for (int i = 0; i < got.Length; i++)
        {
            float want = 0; for (int k = 0; k < 64; k++) want += q[k * lanes + i % lanes] * all[i / lanes * 64 + k];
            if (got[i] != want) throw new Exception($"{typeof(T).Name}, score {i}: {got[i]}, expected {want}");
        }
        return best;
    }

    [TestMethod]
    public async Task NarrowStore_Report_Vector256()
    {
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256).EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.AdaptiveHostLaunches = false;
        double single = await ScoresTime(accelerator, x => x), brain = await ScoresTime(accelerator, x => (BFloat16)x), half = await ScoresTime(accelerator, x => (Half)x), bits = await ScoresTime(accelerator, x => ((BFloat16)x).RawValue, ScoresOfBitsKernel);
        Console.WriteLine($"[report] {accelerator.Name}: 8 queries times 4096 keys of 64 numbers, best of 200, store in float {single:F3} ms, BFloat16 {brain:F3} ms, Half {half:F3} ms, BFloat16 as ushort {bits:F3} ms");
    }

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
    static int ManyReads(int i, ArrayView<int> a, ArrayView<int> b)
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
        return s;
    }

    static void ManyReadsKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o) => o[i] = ManyReads(i, a, b);

    // the same at places that do not follow each other
    static void ScatteredReadsKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o) => o[i] = ManyReads(i ^ 1, a, b);

    [TestMethod]
    public Task VelocityKernel_ManyReads_JitStillInlinesTheOperations_Vector256() => ReadsAreInlined(ManyReadsKernel, "LoadLine32", i => i);

    [TestMethod]
    public Task VelocityKernel_ScatteredReads_JitStillInlinesTheOperations_Vector256() => ReadsAreInlined(ScatteredReadsKernel, "Load32", i => i ^ 1);

    static async Task ReadsAreInlined(Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> kernel, string read, Func<int, int> place)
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
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(kernel)(n, bufferA.View, bufferB.View, output.View);
        await accelerator.SynchronizeAsync();
        var got = await output.CopyToHostAsync<int>();
        for (int i = 0; i < n; i++)
        {
            int at = place(i), want = a[at] + (b[at] << 3);
            for (int k = 1; k < 12; k++) want += a[at + k] ^ (b[at + k] >> (k + 1));
            if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
        }

        // The runtime hands its events over on a thread of its own
        for (int wait = 0; wait < 100 && listener.Inlined.Count(m => m == read) < 24; wait++) await Task.Delay(50);
        int loads = listener.Inlined.Count(m => m == read);
        var full = listener.Refused.Where(r => r.Reason == "too many locals").ToArray();
        if (full.Length > 0)
            throw new Exception($"The JIT stopped inlining, the kernel has too many locals: {full.Length} calls stay, the first is {full[0].Method}; {loads} of 24 reads are inlined");
        if (loads < 24) throw new Exception($"{loads} of 24 reads are inlined as {read} ({listener.Inlined.Count} calls inlined, {listener.Refused.Count} refused)");
    }

    #endregion

    #region Many locals

    // SpawnDev.ILGPU.ML's recurrence of the Gated DeltaNet as it was on 12-28 (commit 08e343d7): a loop unrolled four times with a branch of four exp(log(1 + exp)) that these numbers never take. 103 of its operations stayed calls
    const int GatedLanes = 8, GatedMostKeys = 512;

    static float GatedSigmoid(float x) => x < -80f ? 0f : 1f / (1f + MathF.Exp(-x));

    static float Left(float x, float coefficient, float forget)
    {
        float g = forget < 0f ? forget * GatedSigmoid(coefficient * x) : coefficient * (x > 20f ? x : MathF.Log(1f + MathF.Exp(x)));
        return MathF.Exp(g);
    }

    static void GatedScanKernel(ArrayView<float> qkv, ArrayView<float> a, ArrayView<float> b, ArrayView<float> ssmA, ArrayView<float> ssmDt, ArrayView<float> outp, ArrayView<float> state, int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget)
    {
        int steps = (sideBySide >> 16) + 1; sideBySide &= 0xFFFF;
        int perHead = (headVDim + GatedLanes - 1) / GatedLanes, lane = Group.IdxX, hv = Grid.IdxX / perHead, first = (Grid.IdxX - hv * perHead) * GatedLanes, kh = hv / sideBySide % numKHeads;
        bool active = first + lane < headVDim; int vd = active ? first + lane : first;       // lanes past the last value do the first one's work again and store nothing
        int sBase = (hv * headVDim + vd) * headKDim, qDim = numKHeads * headKDim, vFrom = (1 + steps) * qDim, width = vFrom + steps * numVHeads * headVDim, paces = forget == 0f ? 1 : headKDim;
        float aCoeff = ssmA[hv], qScale = 1f / MathF.Sqrt(headKDim);
        var s = SharedMemory.Allocate<float>(GatedMostKeys * GatedLanes);
        for (int k = 0; k < headKDim; k++) s[k * GatedLanes + lane] = state[sBase + k];
        float learned = 0f; int kBefore = 0;       // of the step before: what its key adds to the state
        for (int n = 0; n < seq * steps; n++)
        {
            int t = n / steps, step = n - t * steps, pTok = (t * numVHeads + hv) * paces, qTok = t * width + kh * headKDim, kTok = qTok + (1 + step) * qDim;
            float left = step == 0 && paces == 1 ? Left(a[pTok] + ssmDt[hv], aCoeff, forget) : 1f, beta = 1f / (1f + MathF.Exp(-b[n * numVHeads + hv]));
            float kv0 = 0f, kv1 = 0f, kv2 = 0f, kv3 = 0f, sq0 = 0f, sq1 = 0f, sq2 = 0f, sq3 = 0f, kq0 = 0f, kq1 = 0f, kq2 = 0f, kq3 = 0f;
            for (int k = 0; k < headKDim; k += 4)
            {
                float s0 = float.MultiplyAddEstimate(qkv[kBefore + k], learned, s[k * GatedLanes + lane]) * left, s1 = float.MultiplyAddEstimate(qkv[kBefore + k + 1], learned, s[(k + 1) * GatedLanes + lane]) * left, s2 = float.MultiplyAddEstimate(qkv[kBefore + k + 2], learned, s[(k + 2) * GatedLanes + lane]) * left, s3 = float.MultiplyAddEstimate(qkv[kBefore + k + 3], learned, s[(k + 3) * GatedLanes + lane]) * left;
                if (paces > 1 && step == 0) { s0 *= Left(a[pTok + k] + ssmDt[hv * paces + k], aCoeff, forget); s1 *= Left(a[pTok + k + 1] + ssmDt[hv * paces + k + 1], aCoeff, forget); s2 *= Left(a[pTok + k + 2] + ssmDt[hv * paces + k + 2], aCoeff, forget); s3 *= Left(a[pTok + k + 3] + ssmDt[hv * paces + k + 3], aCoeff, forget); }
                s[k * GatedLanes + lane] = s0; s[(k + 1) * GatedLanes + lane] = s1; s[(k + 2) * GatedLanes + lane] = s2; s[(k + 3) * GatedLanes + lane] = s3;
                float k0 = qkv[kTok + k], k1 = qkv[kTok + k + 1], k2 = qkv[kTok + k + 2], k3 = qkv[kTok + k + 3], q0 = qkv[qTok + k], q1 = qkv[qTok + k + 1], q2 = qkv[qTok + k + 2], q3 = qkv[qTok + k + 3];
                kv0 = float.MultiplyAddEstimate(s0, k0, kv0); sq0 = float.MultiplyAddEstimate(s0, q0, sq0); kq0 = float.MultiplyAddEstimate(k0, q0, kq0);
                kv1 = float.MultiplyAddEstimate(s1, k1, kv1); sq1 = float.MultiplyAddEstimate(s1, q1, sq1); kq1 = float.MultiplyAddEstimate(k1, q1, kq1);
                kv2 = float.MultiplyAddEstimate(s2, k2, kv2); sq2 = float.MultiplyAddEstimate(s2, q2, sq2); kq2 = float.MultiplyAddEstimate(k2, q2, kq2);
                kv3 = float.MultiplyAddEstimate(s3, k3, kv3); sq3 = float.MultiplyAddEstimate(s3, q3, sq3); kq3 = float.MultiplyAddEstimate(k3, q3, kq3);
            }
            float kv = (kv0 + kv1) + (kv2 + kv3), sq = (sq0 + sq1) + (sq2 + sq3), kq = (kq0 + kq1) + (kq2 + kq3);
            learned = (qkv[t * width + vFrom + (step * numVHeads + hv) * headVDim + vd] - kv) * beta; kBefore = kTok;
            if (step == steps - 1 && active) outp[(t * numVHeads + hv) * headVDim + vd] = float.MultiplyAddEstimate(learned, kq, sq) * qScale;
        }
        if (active) for (int k = 0; k < headKDim; k++) state[sBase + k] = float.MultiplyAddEstimate(qkv[kBefore + k], learned, s[k * GatedLanes + lane]);
    }

    static async Task<(float[] Out, float[] State, double Best)> GatedScan(Accelerator accelerator, int rounds)
    {
        const int seq = 64, kHeads = 8, keys = 64, vHeads = 96, values = 32;
        const int steps = 3, side = 12 | ((steps - 1) << 16), row = (1 + steps) * kHeads * keys + steps * vHeads * values;
        var random = new Random(5);
        float[] Numbers(int n, float low, float high) { var x = new float[n]; for (int i = 0; i < n; i++) x[i] = low + (high - low) * random.NextSingle(); return x; }
        using var qkv = accelerator.Allocate1D(Numbers(seq * row, -0.1f, 0.1f));
        using var a = accelerator.Allocate1D(Numbers(seq * vHeads, -1, 1));
        using var b = accelerator.Allocate1D(Numbers(seq * steps * vHeads, -1, 1));
        using var ssmA = accelerator.Allocate1D(Numbers(vHeads, -0.5f, -0.1f));
        using var ssmDt = accelerator.Allocate1D(Numbers(vHeads, -1, 1));
        using var output = accelerator.Allocate1D<float>(seq * vHeads * values);
        using var state = accelerator.Allocate1D(Numbers(vHeads * values * keys, -0.1f, 0.1f));
        var start = await state.CopyToHostAsync<float>();
        var kernel = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int, int, int, int, int, float>(GatedScanKernel);
        double best = double.MaxValue;
        for (int r = 0; r < rounds; r++)
        {
            state.CopyFromCPU(start);
            await accelerator.SynchronizeAsync();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            kernel(new KernelConfig(vHeads * values / GatedLanes, GatedLanes), qkv.View, a.View, b.View, ssmA.View, ssmDt.View, output.View, state.View, seq, kHeads, keys, vHeads, values, side, 0f);
            await accelerator.SynchronizeAsync();
            best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
        }
        return (await output.CopyToHostAsync<float>(), await state.CopyToHostAsync<float>(), best);
    }

    [TestMethod]
    public async Task VelocityKernel_ManyLocals_JitStillInlinesTheOperations_Vector256()
    {
        using var listener = new InliningListener();
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256).CPU().EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        var got = await GatedScan(accelerator, 20);
        using var host = context.GetCPUDevice(0).CreateAccelerator(context);
        var want = await GatedScan(host, 1);
        double worst = 0;
        for (int i = 0; i < want.Out.Length; i++) worst = Math.Max(worst, Math.Abs(got.Out[i] - want.Out[i]));
        for (int i = 0; i < want.State.Length; i++) worst = Math.Max(worst, Math.Abs(got.State[i] - want.State[i]));

        // The runtime hands its events over on a thread of its own
        for (int last = -1; last != listener.Inlined.Count + listener.Refused.Count; await Task.Delay(300)) last = listener.Inlined.Count + listener.Refused.Count;
        Console.WriteLine($"[report] {accelerator.Name}: 64 tokens of a Gated DeltaNet, best of 20 {got.Best:F2} ms, largest difference from the CPU backend {worst:G3}; {listener.Inlined.Count} calls inlined, {listener.Refused.Count} refused");
        foreach (var reason in listener.Refused.GroupBy(r => r.Reason).OrderByDescending(g => g.Count()))
            Console.WriteLine($"[report] refused {reason.Count()} x {reason.Key}: {string.Join(", ", reason.GroupBy(r => r.Method).OrderByDescending(g => g.Count()).Take(14).Select(g => $"{g.Key} {g.Count()}"))}");
        Console.WriteLine($"[report] inlined {string.Join(", ", listener.Inlined.GroupBy(m => m).OrderByDescending(g => g.Count()).Take(40).Select(g => $"{g.Key} {g.Count()}"))}");
        if (!(worst < 1e-3)) throw new Exception($"largest difference from the CPU backend {worst}");
        var full = listener.Refused.Where(r => r.Reason == "too many locals" && r.Method != nameof(GatedScanKernel)).ToArray();     // (a method with more than 32 locals is itself not inlined, for the same reason by name)
        if (full.Length > 0) throw new Exception($"The JIT stopped inlining, the kernel has too many locals: {full.Length} calls stay, the first is {full[0].Method}");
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
    // 112 words: too large for the JIT before 2026-12-28, about 55,000 bytes of IL since. With 128 words it is too large still.
    static void Parts7Kernel(Index1D i, ArrayView<int> a, ArrayView<float> o) => o[i] = SixParts(a, i, a[i]) + Part(a, i, 96, a[i]);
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

    #region Speed

    // A matrix of signed bytes times M rows, eight outputs side by side (the words 4 k .. + 3 of eight matrix rows follow each other). The number of the input row is the same for all eight, but only the group form says so.
    static float RowsOfEight(ArrayView<float> x, ArrayView<int> w, int line, int group, int row, int K)
    {
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int j = 0; j < K / 4; j++)
        {
            int q = w[(group * (K / 4) + j) * 8 + row], k = line + j * 4;
            s0 = float.MultiplyAddEstimate(x[k], (q << 24) >> 24, s0);
            s1 = float.MultiplyAddEstimate(x[k + 1], (q << 16) >> 24, s1);
            s2 = float.MultiplyAddEstimate(x[k + 2], (q << 8) >> 24, s2);
            s3 = float.MultiplyAddEstimate(x[k + 3], q >> 24, s3);
        }
        return (s0 + s1) + (s2 + s3);
    }

    static void RowsByThreadKernel(Index1D i, ArrayView<float> x, ArrayView<int> w, ArrayView<float> o, int K, int N)
    {
        int m = i / N, n = i - m * N;
        o[i] = RowsOfEight(x, w, m * K, n / 8, n % 8, K);
    }

    static void RowsOneInputKernel(Index1D i, ArrayView<float> x, ArrayView<int> w, ArrayView<float> o, int K, int N) =>
        o[i] = RowsOfEight(x, w, 0, i / 8, i % 8, K);

    static void RowsByGroupKernel(ArrayView<float> x, ArrayView<int> w, ArrayView<float> o, int K, int N)
    {
        int m = Grid.IdxX / (N / 8), group = Grid.IdxX - m * (N / 8);
        o[Grid.IdxX * 8 + Group.IdxX] = RowsOfEight(x, w, m * K, group, Group.IdxX, K);
    }

    // ML's kernel for a matrix in rows of eight computes the number of the input row from the thread's own index, so every load of the input looks different in each lane (2026-12-28).
    static async Task RowsOfEightReport(VelocityDeviceType width)
    {
        using var context = Context.Create(builder => builder.Velocity(width).EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.AdaptiveHostLaunches = false;
        const int K = 896, N = 512, M = 64;      // 448 KB of weights: they stay in a processor's own cache
        var random = new Random(5);
        using var x = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => (float)random.Next(-8, 9)).ToArray());
        using var w = accelerator.Allocate1D(Enumerable.Range(0, N * K / 4).Select(_ => random.Next(int.MinValue, int.MaxValue)).ToArray());
        using var o = accelerator.Allocate1D<float>(M * N);
        var byThread = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>, int, int>(RowsByThreadKernel);
        var oneInput = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>, ArrayView<float>, int, int>(RowsOneInputKernel);
        var byGroup = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<int>, ArrayView<float>, int, int>(RowsByGroupKernel);
        async Task<double> Best(Action launch)
        {
            double best = double.MaxValue;
            for (int r = 0; r < 40; r++)
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                launch(); await accelerator.SynchronizeAsync();
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        double thread = await Best(() => byThread(M * N, x.View, w.View, o.View, K, N));
        var expected = await o.CopyToHostAsync();
        double group = await Best(() => byGroup(new KernelConfig(M * N / 8, 8), x.View, w.View, o.View, K, N));
        var got = await o.CopyToHostAsync();
        for (int i = 0; i < got.Length; i++)
            if (got[i] != expected[i]) throw new Exception($"output {i}: {got[i]} by group, {expected[i]} by thread");
        double one = await Best(() => { for (int m = 0; m < M; m++) oneInput(N, x.View, w.View, o.View, K, N); });
        float[] inputs = await x.CopyToHostAsync(), byHand = new float[M * N]; var weights = await w.CopyToHostAsync();
        double hand = await Best(() => Parallel.For(0, M * N / 8, g => RowsByHand(inputs, weights, byHand, g, K, N, width)));
        for (int i = 0; i < got.Length; i++)
            if (byHand[i] != expected[i]) throw new Exception($"output {i}: {byHand[i]} by hand, {expected[i]} by thread");
        double Speed(double ms) => (double)M * N * K / ms / 1e6;
        Console.WriteLine($"[report] {accelerator.Name}, {Environment.ProcessorCount} processors, {M} x {K} times {K} x {N}, best of 40: input row from the thread's index {thread:F2} ms ({Speed(thread):F1} billion multiply-adds a second), from the group's {group:F2} ms ({Speed(group):F1}), one input row a launch {one:F2} ms ({Speed(one):F1}), by hand {hand:F2} ms ({Speed(hand):F1})");
    }

    // The same loop by hand with .NET's vectors: eight lanes as one vector, or as two of four
    static void RowsByHand(float[] x, int[] w, float[] o, int g, int K, int N, VelocityDeviceType width)
    {
        int m = g / (N / 8), group = g - m * (N / 8);
        ref float input = ref x[m * K];
        ref int words = ref w[group * (K / 4) * 8];
        if (width == VelocityDeviceType.Vector256)
        {
            Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (int j = 0; j < K / 4; j++)
            {
                var q = Vector256.LoadUnsafe(ref words, (nuint)(j * 8)); ref float at = ref Unsafe.Add(ref input, j * 4);
                s0 = Vector256.FusedMultiplyAdd(Vector256.Create(at), Vector256.ConvertToSingle((q << 24) >> 24), s0);
                s1 = Vector256.FusedMultiplyAdd(Vector256.Create(Unsafe.Add(ref at, 1)), Vector256.ConvertToSingle((q << 16) >> 24), s1);
                s2 = Vector256.FusedMultiplyAdd(Vector256.Create(Unsafe.Add(ref at, 2)), Vector256.ConvertToSingle((q << 8) >> 24), s2);
                s3 = Vector256.FusedMultiplyAdd(Vector256.Create(Unsafe.Add(ref at, 3)), Vector256.ConvertToSingle(q >> 24), s3);
            }
            ((s0 + s1) + (s2 + s3)).CopyTo(o, g * 8);
            return;
        }
        for (int half = 0; half < 8; half += 4)
        {
            Vector128<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (int j = 0; j < K / 4; j++)
            {
                var q = Vector128.LoadUnsafe(ref words, (nuint)(j * 8 + half)); ref float at = ref Unsafe.Add(ref input, j * 4);
                s0 = Vector128.FusedMultiplyAdd(Vector128.Create(at), Vector128.ConvertToSingle((q << 24) >> 24), s0);
                s1 = Vector128.FusedMultiplyAdd(Vector128.Create(Unsafe.Add(ref at, 1)), Vector128.ConvertToSingle((q << 16) >> 24), s1);
                s2 = Vector128.FusedMultiplyAdd(Vector128.Create(Unsafe.Add(ref at, 2)), Vector128.ConvertToSingle((q << 8) >> 24), s2);
                s3 = Vector128.FusedMultiplyAdd(Vector128.Create(Unsafe.Add(ref at, 3)), Vector128.ConvertToSingle(q >> 24), s3);
            }
            ((s0 + s1) + (s2 + s3)).CopyTo(o, g * 8 + half);
        }
    }

    [TestMethod]
    public Task RowsOfEight_Report_Vector128() => RowsOfEightReport(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task RowsOfEight_Report_Vector256() => RowsOfEightReport(VelocityDeviceType.Vector256);

    #endregion
}
