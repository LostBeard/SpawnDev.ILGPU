using System.Diagnostics;
using System.Runtime.Intrinsics;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Velocity;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// exp, log, sin and their relatives of 32 bit floats as Velocity computes them, against the 64 bit functions of .NET rounded to a float: over the whole range of float, infinities, zeros and denormals included.
/// </summary>
public class VelocityMathTests
{
    // Every 641st float: 6.7 million of them. 1 takes all, some minutes
    const int Stride = 641;
    const int Part = 1 << 20;

    static float FloatAt(int i, int start) => Interop.IntAsFloat((uint)(start + i * Stride));

    // The exponent of a power: whole and broken numbers between -8 and 8
    static float Exponent(int i) => ((i * 7919) & 255) * 0.0625f - 8f;

    static void ExpKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Exp(FloatAt(i, start));
    static void Exp2Kernel(Index1D i, ArrayView<float> o, int start) => o[i] = XMath.Exp2(FloatAt(i, start));
    static void LogKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Log(FloatAt(i, start));
    static void Log2Kernel(Index1D i, ArrayView<float> o, int start) => o[i] = XMath.Log2(FloatAt(i, start));
    static void Log10Kernel(Index1D i, ArrayView<float> o, int start) => o[i] = XMath.Log10(FloatAt(i, start));
    static void SinKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Sin(FloatAt(i, start));
    static void CosKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Cos(FloatAt(i, start));
    static void TanhKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Tanh(FloatAt(i, start));
    static void PowKernel(Index1D i, ArrayView<float> o, int start) => o[i] = MathF.Pow(FloatAt(i, start), Exponent(i));

    static readonly (string Name, Action<Index1D, ArrayView<float>, int> Kernel, Func<float, int, double> Exact, Func<float, int, float> Single)[] Functions =
    {
        ("Exp", ExpKernel, (x, _) => Math.Exp(x), (x, _) => MathF.Exp(x)),
        ("Exp2", Exp2Kernel, (x, _) => Math.Pow(2, x), (x, _) => MathF.Pow(2, x)),
        ("Log", LogKernel, (x, _) => Math.Log(x), (x, _) => MathF.Log(x)),
        ("Log2", Log2Kernel, (x, _) => Math.Log2(x), (x, _) => MathF.Log2(x)),
        ("Log10", Log10Kernel, (x, _) => Math.Log10(x), (x, _) => MathF.Log10(x)),
        ("Sin", SinKernel, (x, _) => Math.Sin(x), (x, _) => MathF.Sin(x)),
        ("Cos", CosKernel, (x, _) => Math.Cos(x), (x, _) => MathF.Cos(x)),
        ("Tanh", TanhKernel, (x, _) => Math.Tanh(x), (x, _) => MathF.Tanh(x)),
        ("Pow", PowKernel, (x, i) => Math.Pow(x, Exponent(i)), (x, i) => MathF.Pow(x, Exponent(i))),
    };

    // Floats in order as whole numbers, both zeros at 0
    static long Place(float x) { int bits = BitConverter.SingleToInt32Bits(x); return bits < 0 ? int.MinValue - (long)bits : bits; }

    static long Steps(float got, float want) =>
        float.IsNaN(got) || float.IsNaN(want) ? (float.IsNaN(got) == float.IsNaN(want) ? 0 : long.MaxValue)
        : float.IsNegative(got) != float.IsNegative(want) ? long.MaxValue
        : Math.Abs(Place(got) - Place(want));

    static async Task MatchesDouble(VelocityDeviceType type)
    {
        if (!(type switch { VelocityDeviceType.Vector512 => Vector512.IsHardwareAccelerated, VelocityDeviceType.Vector256 => Vector256.IsHardwareAccelerated, _ => Vector128.IsHardwareAccelerated }))
            throw new UnsupportedTestException($"This processor has no {type}");
        using var context = Context.Create(builder => builder.Velocity(type).EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        using var output = accelerator.Allocate1D<float>(Part);
        long parts = ((1L << 32) / Stride + Part - 1) / Part;
        var wrong = new List<string>();
        foreach (var (name, function, exact, single) in Functions)
        {
            var kernel = accelerator.LoadAutoGroupedStreamKernel(function);
            long count = 0, other = 0, otherSingle = 0, most = 0, mostSingle = 0; string first = "";
            for (long part = 0; part < parts; part++)
            {
                int start = unchecked((int)(part * Part * Stride));
                kernel(Part, output.View, start);
                await accelerator.SynchronizeAsync();
                var got = await output.CopyToHostAsync<float>();
                var sync = new object();
                Parallel.For(0, 64, block =>
                {
                    long o = 0, os = 0, m = 0, ms = 0; string f = "";
                    for (int i = block * (Part / 64); i < (block + 1) * (Part / 64); i++)
                    {
                        float x = BitConverter.Int32BitsToSingle(unchecked(start + i * Stride)), want = (float)exact(x, i);
                        long d = Steps(got[i], want), ds = Steps(single(x, i), want);
                        if (d != 0) { o++; if (d > m) { m = d; f = $"{name}({x:G9}{(name == "Pow" ? $", {Exponent(i)}" : "")}) = {got[i]:G9}, expected {want:G9}"; } }
                        if (ds != 0) { os++; ms = Math.Max(ms, ds); }
                    }
                    lock (sync) { other += o; otherSingle += os; mostSingle = Math.Max(mostSingle, ms); if (m > most) { most = m; first = f; } }
                });
                count += Part;
            }
            Console.WriteLine($"[report] {accelerator.Name}, {name}: {other} of {count} are not the nearest float, {most} steps away at most (.NET's MathF: {otherSingle}, {mostSingle}). {first}");
            // Where the function for one lane is used (large angles, powers of negative numbers), its error is ours
            if (most > Math.Max(1, mostSingle)) wrong.Add(first);
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    }

    [TestMethod]
    public Task VelocityMath_MatchesDouble_Vector128() => MatchesDouble(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task VelocityMath_MatchesDouble_Vector256() => MatchesDouble(VelocityDeviceType.Vector256);

    [TestMethod]
    public Task VelocityMath_MatchesDouble_Vector512() => MatchesDouble(VelocityDeviceType.Vector512);

    static void ExpTimeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = MathF.Exp(-x[i]);
    static void LogTimeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = MathF.Log(x[i]);
    static void SinTimeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = MathF.Sin(x[i]);
    static void TanhTimeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = MathF.Tanh(x[i]);
    static void PowTimeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o) => o[i] = MathF.Pow(x[i], 2.2f);

    [TestMethod]
    public async Task VelocityMath_Report_Vector256()
    {
        const int n = 1 << 18;
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        var numbers = new float[n];
        for (int i = 0; i < n; i++) numbers[i] = 0.01f + i * (10f / n);
        using var x = accelerator.Allocate1D(numbers);
        using var o = accelerator.Allocate1D<float>(n);
        var times = new List<string>();
        foreach (var (name, function) in new (string, Action<Index1D, ArrayView<float>, ArrayView<float>>)[] { ("exp", ExpTimeKernel), ("log", LogTimeKernel), ("sin", SinTimeKernel), ("tanh", TanhTimeKernel), ("pow", PowTimeKernel) })
        {
            var kernel = accelerator.LoadAutoGroupedStreamKernel(function);
            double best = double.MaxValue;
            for (int r = 0; r < 60; r++)
            {
                var clock = Stopwatch.StartNew();
                kernel(n, x.View, o.View);
                await accelerator.SynchronizeAsync();
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }
            times.Add($"{name} {best:F3} ms");
        }
        Console.WriteLine($"[report] {accelerator.Name}: 262144 numbers, best of 60, {string.Join(", ", times)}");
    }

    // An arm no lane ever takes. With the reads the compiler cannot turn it into a choice between two values
    static void RareArmKernel(Index1D i, ArrayView<float> x, ArrayView<float> o, float limit)
    {
        float v = x[i];
        for (int k = 0; k < 16; k++)
        {
            v = v * 0.5f + 1f;
            if (v > limit)
            {
                float w = v + x[k];
                w = MathF.Pow(w, 1.1f) + MathF.Atan(w); w = MathF.Pow(w, 1.2f) + MathF.Atan(w);
                w = MathF.Pow(w, 1.3f) + MathF.Atan(w); w = MathF.Pow(w, 1.4f) + MathF.Atan(w);
                v = w;
            }
        }
        o[i] = v;
    }

    static void NoArmKernel(Index1D i, ArrayView<float> x, ArrayView<float> o, float limit)
    {
        float v = x[i];
        for (int k = 0; k < 16; k++) v = v * 0.5f + 1f;
        o[i] = v > limit ? limit : v;
    }

    [TestMethod]
    public async Task VelocityKernel_AnArmNoLaneTakes_CostsNoTime_Vector256()
    {
        const int n = 1 << 16;
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostLaunchMaxThreads = 0;
        accelerator.AdaptiveHostLaunches = false;
        using var x = accelerator.Allocate1D(Enumerable.Range(0, n).Select(i => i * (1f / n)).ToArray());
        using var o = accelerator.Allocate1D<float>(n);
        async Task<double> Time(Action<Index1D, ArrayView<float>, ArrayView<float>, float> function)
        {
            var kernel = accelerator.LoadAutoGroupedStreamKernel(function);
            double best = double.MaxValue;
            for (int r = 0; r < 100; r++)
            {
                var clock = Stopwatch.StartNew();
                kernel(n, x.View, o.View, 1000f);
                await accelerator.SynchronizeAsync();
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        double without = await Time(NoArmKernel), with = await Time(RareArmKernel);
        Console.WriteLine($"[report] {accelerator.Name}: 65536 threads, {without:F3} ms without the arm, {with:F3} ms with it");
        // Computed and thrown away, its functions take some hundred times as long as the rest
        if (with > 10 * without + 0.2) throw new Exception($"An arm no lane takes is computed: {with:F3} ms, {without:F3} ms without it");
    }

    static int CompareSingle(int i, ArrayView<float> x, ArrayView<int> y)
    {
        float a = x[i / 16], b = x[i % 16]; int r = 0;
        if (a < b) r |= 1; if (a <= b) r |= 2; if (a > b) r |= 4; if (a >= b) r |= 8; if (a == b) r |= 16; if (a != b) r |= 32;
        if (!(a < b)) r |= 64; if (!(a <= b)) r |= 128; if (!(a > b)) r |= 256; if (!(a >= b)) r |= 512; if (!(a == b)) r |= 1024; if (!(a != b)) r |= 2048;
        if (float.IsNaN(a)) r |= 4096; if (float.IsInfinity(a)) r |= 8192; if (float.IsFinite(a)) r |= 16384;
        // A branch with a read stays a branch, and is taken for the lanes the condition holds for
        if (!(a < b)) r += y[i % 16] << 16;
        if (a >= b) r += y[i / 16] << 20;
        return r;
    }

    static int CompareDouble(int i, ArrayView<double> x, ArrayView<int> y)
    {
        double a = x[i / 16], b = x[i % 16]; int r = 0;
        if (a < b) r |= 1; if (a <= b) r |= 2; if (a > b) r |= 4; if (a >= b) r |= 8; if (a == b) r |= 16; if (a != b) r |= 32;
        if (!(a < b)) r |= 64; if (!(a <= b)) r |= 128; if (!(a > b)) r |= 256; if (!(a >= b)) r |= 512; if (!(a == b)) r |= 1024; if (!(a != b)) r |= 2048;
        if (double.IsNaN(a)) r |= 4096; if (double.IsInfinity(a)) r |= 8192; if (double.IsFinite(a)) r |= 16384;
        // A branch with a read stays a branch, and is taken for the lanes the condition holds for
        if (!(a < b)) r += y[i % 16] << 16;
        if (a >= b) r += y[i / 16] << 20;
        return r;
    }

    static void CompareKernel(Index1D i, ArrayView<float> x, ArrayView<double> d, ArrayView<int> y, ArrayView<int> o, ArrayView<int> p)
    {
        o[i] = CompareSingle(i, x, y);
        p[i] = CompareDouble(i, d, y);
    }

    static async Task ComparisonsMatchTheHost(VelocityDeviceType type)
    {
        if (type == VelocityDeviceType.Vector512 && !Vector512.IsHardwareAccelerated || type == VelocityDeviceType.Vector256 && !Vector256.IsHardwareAccelerated)
            throw new UnsupportedTestException($"This processor has no {type}");
        float[] x = { float.NaN, -float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0f, -0f, 1f, -1f, float.Epsilon, -float.Epsilon, float.MaxValue, float.MinValue, 1.0000001f, 2f, -2f, BitConverter.UInt32BitsToSingle(0x7F800001) };
        var d = x.Select(v => (double)v).ToArray(); d[8] = double.Epsilon; d[10] = double.MaxValue; d[12] = 1.0000000000000002;
        var y = Enumerable.Range(0, 16).ToArray();
        using var context = Context.Create(builder => builder.Velocity(type).CPU());
        async Task<(int[], int[])> Run(Accelerator accelerator)
        {
            using var bx = accelerator.Allocate1D(x); using var bd = accelerator.Allocate1D(d); using var by = accelerator.Allocate1D(y);
            using var o = accelerator.Allocate1D<int>(256); using var p = accelerator.Allocate1D<int>(256);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<double>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(CompareKernel)(256, bx.View, bd.View, by.View, o.View, p.View);
            await accelerator.SynchronizeAsync();
            return (await o.CopyToHostAsync<int>(), await p.CopyToHostAsync<int>());
        }
        using var velocity = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        velocity.HostLaunchMaxThreads = 0;
        velocity.AdaptiveHostLaunches = false;
        using var cpu = context.GetCPUDevice(0).CreateAccelerator(context);
        var (single, twice) = await Run(velocity); var (singleCpu, twiceCpu) = await Run(cpu);
        for (int i = 0; i < 256; i++)
        {
            int host = CompareOnHost(x[i / 16], x[i % 16], y[i / 16], y[i % 16]), hostTwice = CompareOnHost(d[i / 16], d[i % 16], y[i / 16], y[i % 16]);
            if (single[i] != host || singleCpu[i] != host) throw new Exception($"float {x[i / 16]:G9} and {x[i % 16]:G9}: {single[i]:X}, CPU backend {singleCpu[i]:X}, expected {host:X}");
            if (twice[i] != hostTwice || twiceCpu[i] != hostTwice) throw new Exception($"double {d[i / 16]:G17} and {d[i % 16]:G17}: {twice[i]:X}, CPU backend {twiceCpu[i]:X}, expected {hostTwice:X}");
        }
    }

    // The same in plain C#
    static int CompareOnHost(double a, double b, int first, int second)
    {
        int r = (a < b ? 1 : 0) | (a <= b ? 2 : 0) | (a > b ? 4 : 0) | (a >= b ? 8 : 0) | (a == b ? 16 : 0) | (a != b ? 32 : 0)
            | (a < b ? 0 : 64) | (a <= b ? 0 : 128) | (a > b ? 0 : 256) | (a >= b ? 0 : 512) | (a == b ? 0 : 1024) | (a != b ? 0 : 2048)
            | (double.IsNaN(a) ? 4096 : 0) | (double.IsInfinity(a) ? 8192 : 0) | (double.IsFinite(a) ? 16384 : 0);
        return r + (a < b ? 0 : second << 16) + (a >= b ? first << 20 : 0);
    }

    [TestMethod]
    public Task VelocityComparisons_WithNaNs_MatchTheHost_Scalar2() => ComparisonsMatchTheHost(VelocityDeviceType.Scalar2);

    [TestMethod]
    public Task VelocityComparisons_WithNaNs_MatchTheHost_Vector128() => ComparisonsMatchTheHost(VelocityDeviceType.Vector128);

    [TestMethod]
    public Task VelocityComparisons_WithNaNs_MatchTheHost_Vector256() => ComparisonsMatchTheHost(VelocityDeviceType.Vector256);

    [TestMethod]
    public Task VelocityComparisons_WithNaNs_MatchTheHost_Vector512() => ComparisonsMatchTheHost(VelocityDeviceType.Vector512);

    // Made for vectors: the numbers are the same for all lanes
    static void SumsKernel(Index1D i, ArrayView<float> x, ArrayView<float> o)
    {
        float v = i * 1e-6f, sum = 0f;
        for (int k = 0; k < 2048; k++) sum = float.MultiplyAddEstimate(x[k], v, sum) * 0.999f;
        o[i] = sum;
    }

    // While Velocity finds out whether a kernel is faster as .NET code, no launch may take many times as long as it needs: matrix kernels of SpawnDev.ILGPU.ML ran four of their first eight launches
    // a hundred times slower, and a chat model's first prompt took three times as long
    [TestMethod]
    public async Task VelocityKernel_FirstLaunches_AreNotSlowedByTheTrials_Vector256()
    {
        const int n = 1 << 16;
        using var context = Context.Create(builder => builder.Velocity(VelocityDeviceType.Vector256));
        async Task<(double[] Times, float[] Output, long OnHost)> Launches(bool trials)
        {
            using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
            accelerator.AdaptiveHostLaunches = trials;
            accelerator.HostKernelAfterSeconds = 0;
            using var x = accelerator.Allocate1D(Enumerable.Range(0, 2048).Select(k => MathF.Sin(k)).ToArray());
            using var o = accelerator.Allocate1D<float>(n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(SumsKernel);
            var times = new double[10];
            for (int r = 0; r < times.Length; r++)
            {
                var clock = Stopwatch.StartNew();
                kernel(n, x.View, o.View);
                await accelerator.SynchronizeAsync();
                times[r] = clock.Elapsed.TotalMilliseconds;
            }
            return (times, await o.CopyToHostAsync<float>(), accelerator.HostLaunchCount);
        }
        var off = await Launches(false); var on = await Launches(true);
        string Show(double[] times) => string.Join(" ", times.Select(t => t.ToString("F1")));
        Console.WriteLine($"[report] first ten launches, trials off {off.Times.Sum():F1} ms, trials on {on.Times.Sum():F1} ms ({Show(off.Times)} | {Show(on.Times)})");
        for (int i = 0; i < n; i++)
            if (BitConverter.SingleToInt32Bits(on.Output[i]) != BitConverter.SingleToInt32Bits(off.Output[i])) throw new Exception($"thread {i}: {on.Output[i]}, expected {off.Output[i]}");
        if (on.OnHost < 4) throw new Exception($"{on.OnHost} launches tried the host, expected 4");
        // (the first launch of each compiles)
        double usual = off.Times.Skip(1).Order().ElementAt(4), slowest = on.Times.Skip(2).Order().ElementAt(5);
        if (slowest > 4 * usual + 5) throw new Exception($"With the trials a launch takes {slowest:F1} ms, {usual:F1} ms without");
    }

    static void SameExp(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Exp(x[k]); }
    static void SameExp2(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = XMath.Exp2(x[k]); }
    static void SameLog(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Log(x[k]); }
    static void SameLog2(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = XMath.Log2(x[k]); }
    static void SameLog10(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = XMath.Log10(x[k]); }
    static void SameSin(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Sin(x[k]); }
    static void SameCos(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Cos(x[k]); }
    static void SameTan(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Tan(x[k]); }
    static void SameSinh(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Sinh(x[k]); }
    static void SameCosh(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Cosh(x[k]); }
    static void SameTanh(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Tanh(x[k]); }
    static void SameAsin(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Asin(x[k]); }
    static void SameAcos(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Acos(x[k]); }
    static void SameAtan(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Atan(x[k]); }
    static void SameAtan2(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Atan2(x[k], x[l]); }
    static void SamePow(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Pow(x[k], x[l]); }
    static void SameSqrt(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Sqrt(x[k]); }
    static void SameRsqrt(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = XMath.Rsqrt(x[k]); }
    static void SameRcp(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = XMath.Rcp(x[k]); }
    static void SameRem(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = x[k] % x[l]; }
    static void SameRound(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Round(x[k]) + MathF.Floor(x[k]) * 3f + MathF.Truncate(x[l]); }
    static void SameFused(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.FusedMultiplyAdd(x[k], x[l], x[k]); }
    static void SameSum(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = x[k] * x[l] + x[k] / x[l] - x[l]; }
    static void SameMinMax(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = MathF.Max(x[k], x[l]) + MathF.Min(x[k], 3f); }
    static void SameExp64(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = (float)Math.Exp(x[k]); }
    static void SameSin64(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = (float)Math.Sin(x[k]); }
    static void SameExpHalf(Index1D i, ArrayView<float> x, ArrayView<float> o, int first, int step) { int k = (first + i * step) & 4095, l = (k * 7 + 3) & 4095; o[i] = (float)(ILGPU.Half)MathF.Exp((float)(ILGPU.Half)x[k]); }

    static readonly (string Name, Action<Index1D, ArrayView<float>, ArrayView<float>, int, int> Kernel)[] SameBitsFunctions =
    {
        ("Exp", SameExp),
        ("Exp2", SameExp2),
        ("Log", SameLog),
        ("Log2", SameLog2),
        ("Log10", SameLog10),
        ("Sin", SameSin),
        ("Cos", SameCos),
        ("Tan", SameTan),
        ("Sinh", SameSinh),
        ("Cosh", SameCosh),
        ("Tanh", SameTanh),
        ("Asin", SameAsin),
        ("Acos", SameAcos),
        ("Atan", SameAtan),
        ("Atan2", SameAtan2),
        ("Pow", SamePow),
        ("Sqrt", SameSqrt),
        ("Rsqrt", SameRsqrt),
        ("Rcp", SameRcp),
        ("Rem", SameRem),
        ("Round", SameRound),
        ("Fused", SameFused),
        ("Sum", SameSum),
        ("MinMax", SameMinMax),
        ("Exp64", SameExp64),
        ("Sin64", SameSin64),
        ("ExpHalf", SameExpHalf),
    };

    // The same number has the same result, bit for bit: in a small and in a large launch, in one that tries the host, and whatever numbers its neighbours in the vector have.
    // (Two identical runs of a language model differed, because the host's exp rounds differently from the vector one.)
    static async Task SameBits(VelocityDeviceType type)
    {
        if (type == VelocityDeviceType.Vector512 && !Vector512.IsHardwareAccelerated || type == VelocityDeviceType.Vector256 && !Vector256.IsHardwareAccelerated)
            throw new UnsupportedTestException($"This processor has no {type}");
        const int n = 4096;
        using var context = Context.Create(builder => builder.Velocity(type).EnableAlgorithms());
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        accelerator.HostKernelAfterSeconds = 0;
        var random = new Random(11);
        var numbers = new float[n];
        for (int i = 0; i < n; i++)
            numbers[i] = random.Next(24) switch
            {
                0 => (float)(random.NextDouble() * 4e7 - 2e7), 1 => -0f, 2 => 0f, 3 => random.Next(2) == 0 ? float.PositiveInfinity : float.NaN,
                < 12 => (float)(random.NextDouble() * 2 - 1), _ => (float)(random.NextDouble() * 40 - 12),
            };
        using var x = accelerator.Allocate1D(numbers); using var o = accelerator.Allocate1D<float>(16 * n);
        var wrong = new List<string>(); long before = accelerator.HostLaunchCount;
        foreach (var (name, function) in SameBitsFunctions)
        {
            var kernel = accelerator.LoadAutoGroupedStreamKernel(function);
            int?[] bits = new int?[n]; int differences = 0; string first = "";
            async Task Launch(int threads, int start, int step)
            {
                kernel(threads, x.View, o.View, start, step);
                await accelerator.SynchronizeAsync();
                var got = await o.View.SubView(0, threads).CopyToHostAsync();
                for (int i = 0; i < threads; i++)
                {
                    int k = (start + i * step) & (n - 1);
                    int now = float.IsNaN(got[i]) ? 0x7FC00000 : BitConverter.SingleToInt32Bits(got[i]);
                    if (bits[k] is not int then) bits[k] = now;
                    else if (then != now && differences++ == 0)
                        first = $"of {numbers[k]:R}: {BitConverter.Int32BitsToSingle(then):R}, then {got[i]:R} in a launch of {threads} threads, step {step}";
                }
            }
            for (int r = 0; r < 12; r++) await Launch(16 * n, r * 5, 1);        // the trials are here
            for (int r = 0; r < 12; r++) await Launch(n, r, 1021 + 2 * r);      // other neighbours
            for (int r = 0; r < 64; r++) await Launch(1 + r, r * 61, 3);        // small ones
            if (name is "Sin" or "Tan" or "Sinh" or "Tanh" or "Asin" or "Atan" or "Sqrt" && Enumerable.Range(0, n).Any(k => BitConverter.SingleToInt32Bits(numbers[k]) == int.MinValue && bits[k] != int.MinValue))
                wrong.Add($"{name} of -0 is not -0");
            if (differences > 0) wrong.Add($"{name} {first} ({differences} differences)");
        }
        Console.WriteLine($"[report] {type}: {accelerator.HostLaunchCount - before} launches on the host");
        if (accelerator.HostLaunchCount - before < 64) throw new Exception("The host ran nearly nothing: this test compares too little");
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} functions do not repeat their results: {string.Join("; ", wrong)}");
    }

    [TestMethod]
    public Task VelocityMath_SameNumber_SameBits_Scalar2() => SameBits(VelocityDeviceType.Scalar2);
    [TestMethod]
    public Task VelocityMath_SameNumber_SameBits_Vector128() => SameBits(VelocityDeviceType.Vector128);
    [TestMethod]
    public Task VelocityMath_SameNumber_SameBits_Vector256() => SameBits(VelocityDeviceType.Vector256);
    [TestMethod]
    public Task VelocityMath_SameNumber_SameBits_Vector512() => SameBits(VelocityDeviceType.Vector512);

    // A barrier in a branch only the first warp takes. Its block has enough work to be jumped over without lanes, and must not be: every warp takes part in every barrier
    static void BarrierInABranchKernel(ArrayView<int> input, ArrayView<int> output, int turns)
    {
        var shared = SharedMemory.Allocate<int>(1);
        int i = Group.IdxX, x = input[i];
        bool first = i < Warp.WarpSize;
        if (first)
        {
            x = (x * 3 + 1) ^ (x >> 2);
            x = (x * 5 + 7) ^ (x << 3);
            x = (x * 9 - i) ^ (x >> 1);
            Group.Barrier();
            x += 11;
        }
        if (first)
        {
            // the others would long be past their barrier
            for (int k = 0; k < turns; k++) x = x * 1664525 + 1013904223;
            if (i == 0) shared[0] = x | 1;
        }
        Group.Barrier();
        output[Grid.IdxX * Group.Dimension.X + i] = shared[0];
    }

    static async Task BarrierInABranch(VelocityDeviceType type)
    {
        const int groups = 6, turns = 3_000_000;
        using var context = Context.Create(builder => builder.Velocity(type));
        using var accelerator = (VelocityAccelerator)context.GetVelocityDevice(0).CreateAccelerator(context);
        int group = 4 * accelerator.WarpSize;
        using var input = accelerator.Allocate1D(Enumerable.Range(5, group).ToArray());
        using var output = accelerator.Allocate1D<int>(groups * group);
        accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, int>(BarrierInABranchKernel)(new KernelConfig(groups, group), input.View, output.View, turns);
        await accelerator.SynchronizeAsync();
        var got = await output.CopyToHostAsync<int>();
        int x = 5;
        unchecked
        {
            x = (x * 3 + 1) ^ (x >> 2);
            x = (x * 5 + 7) ^ (x << 3);
            x = (x * 9) ^ (x >> 1);
            x += 11;
            for (int k = 0; k < turns; k++) x = x * 1664525 + 1013904223;
        }
        for (int i = 0; i < got.Length; i++)
            if (got[i] != (x | 1)) throw new Exception($"thread {i} read {got[i]}, expected {x | 1}: it was past the barrier before the first warp had written");
    }

    [TestMethod]
    public Task VelocityKernel_ABarrierInABranch_IsForEveryWarp_Vector128() => BarrierInABranch(VelocityDeviceType.Vector128);
    [TestMethod]
    public Task VelocityKernel_ABarrierInABranch_IsForEveryWarp_Vector256() => BarrierInABranch(VelocityDeviceType.Vector256);
}
