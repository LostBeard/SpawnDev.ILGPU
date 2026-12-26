using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.CodeGen;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static readonly Regex TcShared = new(@"var<workgroup>\s+\w+\s*:\s*array<\w+,\s*(\d+)>", RegexOptions.Compiled);
        static readonly Regex TcDecl = new(@"var<workgroup>\s+(\w+)\s*:", RegexOptions.Compiled);
        static readonly Regex TcFn = new(@"fn\s+(\w+)\s*\(", RegexOptions.Compiled);
        static readonly Regex TcSize = new(@"@workgroup_size\((\d+)", RegexOptions.Compiled);
        static readonly Regex TcF16 = new(@"\bf16\b|(?<![\w.])(?:0[xX][0-9a-fA-F.]+(?:[pP][+-]?\d+)?|\d[\d.]*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)h\b", RegexOptions.CultureInvariant);
        static readonly Regex TcSub = new(@"\bsubgroup(?:_size|_invocation_id|_id|[A-Z]\w*\()", RegexOptions.Compiled);
        static readonly Regex TcFlag = new(@"\b_uf_if_\d+\b", RegexOptions.Compiled);
        static readonly Regex TcTemp = new(@"\b_broadcast_temp_\w+", RegexOptions.Compiled);

        static int TcRegistry(string w)
        {
            int n = TcSize.Match(w).Length;
            foreach (Match m in TcShared.Matches(w)) n += int.Parse(m.Groups[1].Value);
            foreach (Match m in TcDecl.Matches(w)) n += m.Groups[1].Value.Length;
            foreach (Match m in TcFn.Matches(w)) if (m.Groups[1].Value.StartsWith("i64_") || m.Groups[1].Value.StartsWith("u64_") || m.Groups[1].Value.StartsWith("f64_")) n++;
            n += w.Split('\n').Length;
            foreach (var s in new[] { "workgroupBarrier()", "storageBarrier()", "atomicAdd(", "atomicMax(", "atomicMin(", "atomicStore(", "atomicLoad(", "atomicCompareExchangeWeak(", "atomicAnd(", "atomicOr(", "atomicXor(", "atomicExchange(",
                "enable subgroups;", "_uf_group_iter", "_uf_tile_iter", "emu_i64", "emu_f64" }) if (w.Contains(s)) n++;
            return n;
        }

        [TestMethod]
        public async Task WgslTextCost_Report() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("WGSL only");
            await Task.CompletedTask;
            var texts = new List<(string Name, string Text, double At)>();
            var clock = Stopwatch.StartNew();
            Action<string, string, WGSLEntry> handler = (name, text, _) => texts.Add((name, text, clock.Elapsed.TotalMilliseconds));
            WebGPUBackend.OnShaderCompiled += handler;
            try
            {
                foreach (int round in new[] { 0, 1 })
                {
                    texts.Clear();
                    double start = clock.Elapsed.TotalMilliseconds;
                    if (round == 0)
                    {
                        accelerator.CreateRadixSort<int, Stride1D.Dense, AscendingInt32>();
                        accelerator.CreateScan<int, Stride1D.Dense, Stride1D.Dense, AddInt32>(ScanKind.Inclusive);
                        accelerator.CreateReduction<double, Stride1D.Dense, AddDouble>();
                    }
                    else
                    {
                        accelerator.CreateRadixSortPairs<uint, Stride1D.Dense, int, Stride1D.Dense, DescendingUInt32>();
                        accelerator.CreateRadixSort<double, Stride1D.Dense, AscendingDouble>();
                        accelerator.CreateScan<long, Stride1D.Dense, Stride1D.Dense, AddInt64>(ScanKind.Exclusive);
                        accelerator.CreateScan<float, Stride1D.Dense, Stride1D.Dense, AddFloat>(ScanKind.Inclusive);
                        accelerator.CreateReduction<float, Stride1D.Dense, MaxFloat>();
                        accelerator.CreateReduction<long, Stride1D.Dense, AddInt64>();
                    }
                    double total = clock.Elapsed.TotalMilliseconds - start;
                    var parts = new (string Name, Action<string> Run)[]
                    {
                        ("canonical names, new", t => ShaderCanonicalNames.Canonicalize(t, out _)),
                        ("canonical names, old", t => StNames(t, null)),
                        ("validation", t => WebGPUBackend.ValidateWGSL(t, "x")),
                        ("registry, old", t => TcRegistry(t)),
                        ("division", t => WGSLEmulationLibrary.ResolveF32CorrectlyRounded(t, false)),
                        ("f16 search, new", t => ShaderText.UsesF16(t)),
                        ("f16 search, old", t => TcF16.IsMatch(t)),
                        ("subgroup search", t => TcSub.IsMatch(t)),
                        ("flag searches", t => { TcFlag.Matches(t).Count.ToString(); TcTemp.Matches(t).Count.ToString(); }),
                    };
                    var kernels = texts.ToArray();
                    Console.WriteLine($"[report] round {round}: {kernels.Length} kernels, {kernels.Sum(k => k.Text.Length)} characters, loaded in {total:F1} ms");
                    foreach (var part in parts)
                    {
                        foreach (var k in kernels) part.Run(k.Text);
                        double a = clock.Elapsed.TotalMilliseconds;
                        for (int r = 0; r < 3; r++) foreach (var k in kernels) part.Run(k.Text);
                        double ms = (clock.Elapsed.TotalMilliseconds - a) / 3;
                        Console.WriteLine($"[report]   {part.Name}: {ms:F2} ms, {100 * ms / total:F1} % of the load");
                    }
                    double last = start;
                    foreach (var k in kernels) { Console.WriteLine($"[report]     {k.Name}: {k.Text.Length} characters, {k.At - last:F1} ms after the one before"); last = k.At; }
                }
            }
            finally { WebGPUBackend.OnShaderCompiled -= handler; }
        });
    }
}
