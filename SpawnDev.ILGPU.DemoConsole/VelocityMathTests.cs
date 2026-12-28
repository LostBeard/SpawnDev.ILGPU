using System.Diagnostics;
using System.Runtime.Intrinsics;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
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
}
