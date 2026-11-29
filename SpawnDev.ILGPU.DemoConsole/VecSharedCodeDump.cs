using System;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.OpenCL;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;

/// <summary>
/// `vec-shared-dump [outDir]`: the OpenCL C and PTX of the 16-byte shared-memory kernels of BackendTestBase.VecSharedMemory
/// (the vec and scalar tiled GEMM, the float array read through Cast&lt;F4&gt;), to see whether a 16-byte shared read is
/// one vector access (ld.shared.v4 / a float4 load) or four scalar ones. Needs an OpenCL and a CUDA device; compiles only.
/// </summary>
internal static class VecSharedCodeDump
{
    public static Task<int> Run(string[] args)
    {
        string outDir = args.Length > 1 ? args[1] : Path.Combine(Path.GetTempPath(), "vec_shared_dump");
        Directory.CreateDirectory(outDir);
        var kernels = new[] { "VecSharedGemmVecKernel", "VecSharedGemmScalarKernel", "VecSharedCastKernel" };
        foreach (var backend in new[] { "opencl", "cuda" })
        {
            using var context = backend == "opencl" ? Context.Create(b => b.OpenCL()) : Context.Create(b => b.Cuda());
            using Accelerator acc = backend == "opencl" ? context.CreateCLAccelerator(0) : context.CreateCudaAccelerator(0);
            foreach (var name in kernels)
            {
                var method = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;
                var compiled = acc.CompileKernel(EntryPointDescription.FromExplicitlyGroupedKernel(method));
                string text = compiled is PTXCompiledKernel ptx ? ptx.PTXAssembly : compiled is CLCompiledKernel cl ? cl.Source : "";
                string path = Path.Combine(outDir, $"{name}.{(backend == "opencl" ? "cl" : "ptx")}");
                File.WriteAllText(path, text);
                Console.WriteLine($"[vec-shared-dump] {acc.AcceleratorType} {name}: {text.Length} chars -> {path}");
            }
            Bench(acc);
        }
        return Task.FromResult(0);
    }

    // The vec-read and scalar-read GEMM (64x64 tiles, 256 threads) at 2048^3: ms per launch, median of 9.
    static void Bench(Accelerator acc)
    {
        const int M = 2048, N = 2048, K = 2048;
        using var a = acc.Allocate1D<float>(M * K);
        using var b = acc.Allocate1D<float>(K * N);
        using var c = acc.Allocate1D<float>(M * N);
        a.MemSetToZero();
        b.MemSetToZero();
        foreach (var name in new[] { "VecSharedGemmScalarKernel", "VecSharedGemmVecKernel" })
        {
            var method = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;
            var kernel = acc.LoadStreamKernel((Action<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>)
                Delegate.CreateDelegate(typeof(Action<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>), method));
            var config = new KernelConfig((M / 64) * (N / 64), 256);
            kernel(config, a.View, b.View, c.View, N, K);
            acc.Synchronize();
            var ms = new double[9];
            for (int r = 0; r < ms.Length; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                kernel(config, a.View, b.View, c.View, N, K);
                acc.Synchronize();
                ms[r] = sw.Elapsed.TotalMilliseconds;
            }
            Array.Sort(ms);
            Console.WriteLine($"[vec-shared-dump] {acc.AcceleratorType} {name} 2048^3: {ms[4]:F2} ms");
        }
    }
}
