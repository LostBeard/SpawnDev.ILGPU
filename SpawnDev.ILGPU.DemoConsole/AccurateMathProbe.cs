using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU;

/// <summary>
/// `accurate-math-probe [outDir]`: IntrinsicMath.Accurate on CUDA WITHOUT LibDevice against the same C# on the host,
/// for the inputs a GPU run disagreed on (BackendTestBase.MathAccuracy, 2026-12-13: Sinh(88.7f) NaN, Cosh(88.77113f)
/// inf on the GPU, finite on the host). Prints both and writes the kernel's PTX, so a difference can be read in the
/// generated code instead of guessed at.
/// </summary>
public static class AccurateMathProbe
{
    static readonly float[] Inputs = { 88.7f, 88.77113f, 50.0f, -88.7f, 1.0f, 89.5f, -89.5f, 0.5f };

    static void ProbeKernel(Index1D i, ArrayView<float> x, ArrayView<float> o)
    {
        int n = x.IntLength;
        o[i] = IntrinsicMath.Accurate.Sinh(x[i]);
        o[n + i] = IntrinsicMath.Accurate.Cosh(x[i]);
        o[2 * n + i] = IntrinsicMath.Accurate.Expm1(x[i]);
        o[3 * n + i] = IntrinsicMath.Accurate.Exp(x[i]);
    }

    public static async Task<int> Run(string[] args)
    {
        var outDir = args.Length > 1 ? args[1] : Path.Combine(Path.GetTempPath(), "accurate_math_probe");
        Directory.CreateDirectory(outDir);
        int mismatches = 0;
        foreach (var (label, algorithms) in new[] { ("no LibDevice", false), ("no LibDevice + Algorithms", true) })
        {
            using var context = Context.Create(b => { var c = b.Cuda().LibDevice("", ""); if (algorithms) c.EnableAlgorithms(); });
            if (context.GetCudaDevices().Count == 0)
            {
                Console.WriteLine("no CUDA device");
                return 2;
            }
            using var accelerator = context.CreateCudaAccelerator(0);
            var method = typeof(AccurateMathProbe).GetMethod(nameof(ProbeKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
            var ptx = ((PTXCompiledKernel)accelerator.CompileKernel(EntryPointDescription.FromImplicitlyGroupedKernel(method))).PTXAssembly;
            var ptxPath = Path.Combine(outDir, (algorithms ? "algorithms" : "core") + ".ptx");
            File.WriteAllText(ptxPath, ptx);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(ProbeKernel);
            int n = Inputs.Length;
            using var dX = accelerator.Allocate1D(Inputs);
            using var dO = accelerator.Allocate1D<float>(4 * n);
            kernel(n, dX.View, dO.View);
            var got = await dO.CopyToHostAsync<float>();
            Console.WriteLine($"[{label}] PTX: {ptxPath} ({ptx.Length} chars)");
            string[] names = { "Sinh", "Cosh", "Expm1", "Exp" };
            Func<float, float>[] host = { IntrinsicMath.Accurate.Sinh, IntrinsicMath.Accurate.Cosh, IntrinsicMath.Accurate.Expm1, IntrinsicMath.Accurate.Exp };
            for (int f = 0; f < 4; f++)
                for (int k = 0; k < n; k++)
                {
                    float g = got[f * n + k], h = host[f](Inputs[k]);
                    bool same = BitConverter.SingleToInt32Bits(g) == BitConverter.SingleToInt32Bits(h) || (float.IsNaN(g) && float.IsNaN(h));
                    if (!same) mismatches++;
                    if (!same) Console.WriteLine($"  {names[f]}({Inputs[k]:R}): GPU {g:R}, host {h:R}");
                }
        }
        Console.WriteLine(mismatches == 0 ? "GPU matches host bit for bit" : $"{mismatches} mismatches");
        return mismatches == 0 ? 0 : 1;
    }
}
