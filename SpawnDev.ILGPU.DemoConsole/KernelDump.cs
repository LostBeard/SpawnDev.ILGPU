using System;
using System.IO;
using System.Reflection;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using ILGPU;
using ILGPU.Algorithms;
using SpawnDev.ILGPU.Wasm;

// Offline shader dump for ANY static kernel method on BackendTestBase (public or private): writes
// the WGSL, GLSL and Wasm that the browser backends would compile, with no device or browser.
//   dotnet run -c Release --project SpawnDev.ILGPU.DemoConsole -- kernel-dump <MethodName> [outDir] [--ozaki] [--simd] [--verbose] [--no-narrow]
// --ptx writes the PTX for CUDA (an RTX 40, without libdevice) and nothing else. No driver is opened. To count instructions with NVIDIA's toolkit:
//   ptxas --arch sm_89 -o k.cubin <Method>.ptx && cuobjdump -sass k.cubin
// --ozaki switches the WGSL/GLSL f64 emulation from the default Dekker (vec2) to Ozaki (vec4).
// --verbose turns on the Wasm backend's codegen log (unhandled intrinsics, mappings).
// --simd forces the Wasm SIMD128 kernel_simd variant (the browser default; desktop reports no SIMD).
// Default outDir: %TEMP%\kernel_dump. Disassemble the .wasm with `wasm2wat --enable-threads`.
public static class KernelDump
{
    public static Task<int> Run(string[] args)
    {
        if (args.Length < 2)
        {
            Console.WriteLine("usage: kernel-dump <BackendTestBase static kernel method name> [outDir]");
            return Task.FromResult(1);
        }
        if (args[1] == "--all-browser")
            return Task.FromResult(DumpAllBrowser(args.Length > 2 ? args[2] : Path.Combine(Path.GetTempPath(), "kernel_dump_browser")));
        if (args[1] == "--all-wasm")
            return Task.FromResult(DumpAllWasm(args.Length > 2 ? args[2] : Path.Combine(Path.GetTempPath(), "kernel_dump_all")));
        if (args[1] == "--wasm-runtime" && args.Length > 2)
            return CompileThroughWasmAccelerator(args[2]);
        bool ptx = Array.IndexOf(args, "--ptx") >= 0;
        args = Array.FindAll(args, a => a != "--ptx");
        bool ozaki = Array.IndexOf(args, "--ozaki") >= 0;
        // --state-machine: WasmBackend.StructuredControlFlow = false (the A/B of WasmStructuredControlFlow.cs)
        if (Array.IndexOf(args, "--state-machine") >= 0)
            SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredControlFlow = false;
        args = Array.FindAll(args, a => a != "--state-machine");
        bool simd = Array.IndexOf(args, "--simd") >= 0;
        bool verbose = Array.IndexOf(args, "--verbose") >= 0;
        // --no-narrow keeps emulated 64-bit index arithmetic in the WGSL (WebGPUBackend.NarrowInt64LowWordArithmetic = false)
        if (Array.IndexOf(args, "--no-narrow") >= 0)
            SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.NarrowInt64LowWordArithmetic = false;
        args = Array.FindAll(args, a => a != "--ozaki" && a != "--simd" && a != "--verbose" && a != "--no-narrow");
        string name = args[1];
        var method = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).GetMethod(
            name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static)
            ?? throw new Exception($"static method '{name}' not found on BackendTestBase");
        string dir = args.Length > 2 ? args[2] : Path.Combine(Path.GetTempPath(), "kernel_dump");
        Directory.CreateDirectory(dir);
        if (ptx)
        {
            DumpPtx(method, dir);
            return Task.FromResult(0);
        }
        var spec = new KernelSpecialization(64, null);

        foreach (var (tag, baseProfile) in new[] { ("wgsl", CapabilityProfiles.WebGPUFull), ("baseline.wgsl", CapabilityProfiles.WebGPUBaseline), ("glsl", CapabilityProfiles.WebGL2Baseline) })
        {
            var profile = ozaki ? baseProfile with { Float64Mode = F64EmulationMode.Ozaki, Name = baseProfile.Name.Replace("Dekker", "Ozaki") } : baseProfile;
            var g = ShaderCompiler.Generate(method, profile, spec);
            var path = Path.Combine(dir, ozaki ? $"{name}.ozaki.{tag}" : $"{name}.{tag}");
            File.WriteAllText(path, g.Source);
            Console.WriteLine($"{tag}: {g.Source!.Length} chars -> {path}");
        }
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.ForceSimd = simd;
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = verbose;
        var w = ShaderCompiler.Generate(method, CapabilityProfiles.WasmDefault, spec);
        var wasmPath = Path.Combine(dir, $"{name}.wasm");
        File.WriteAllBytes(wasmPath, w.Binary!);
        Console.WriteLine($"wasm: {w.Binary!.Length} bytes -> {wasmPath}");
        return Task.FromResult(0);
    }

    static void DumpPtx(MethodInfo method, string dir)
    {
        using var context = Context.Create(builder => builder.EnableAlgorithms());
        using var backend = new global::ILGPU.Backends.PTX.PTXBackend(
            context, global::ILGPU.Runtime.Cuda.CudaArchitecture.SM_89, global::ILGPU.Runtime.Cuda.CudaInstructionSet.ISA_78, null!);
        var parameters = method.GetParameters();
        bool grouped = parameters.Length == 0 || !typeof(IIndex).IsAssignableFrom(parameters[0].ParameterType);
        var entry = grouped
            ? global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromExplicitlyGroupedKernel(method)
            : global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method);
        var kernel = (global::ILGPU.Backends.PTX.PTXCompiledKernel)backend.Compile(entry, KernelSpecialization.Empty);
        var path = Path.Combine(dir, method.Name + ".ptx");
        File.WriteAllText(path, kernel.PTXAssembly);
        Console.WriteLine($"ptx: {kernel.PTXAssembly.Length} chars -> {path}");
    }

    // kernel-dump --all-wasm [outDir]: every static void method of the test assembly whose parameters are all value
    // types is compiled to Wasm twice, with WasmBackend.StructuredControlFlow on (<name>.scf.wasm) and off
    // (<name>.sm.wasm); methods that are not kernels fail to compile and are skipped. index.tsv lists each kernel:
    // name, structured functions in the scf compile, scf bytes, sm bytes, scf error. Then run wasm-validate on them.
    // `kernel-dump --all-browser [outDir]`: every suite kernel through the WGSL (WebGPUFull) and GLSL (WebGL2Baseline)
    // generators; lists each call the generator could not implement ("// Call: X (Unmapped)", emitted as a zero) with
    // the kernels that reached it. Made 2026-11-18 to find what relies on that silent fallback before making it fail.
    // Each generated source is also written as <Type.Method>.wgsl / .glsl, for a before/after diff of a codegen change.
    // A kernel whose generator met an IR value it has no code for ("<Backend> backend: unhandled ...", and WebGL's
    // unresolvable view length) is listed as [KD-WGSL-UNHANDLED] / [KD-GLSL-UNHANDLED] and the exit code is 2.
    static int DumpAllBrowser(string dir)
    {
        Directory.CreateDirectory(dir);
        var asm = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).Assembly;
        var spec = new KernelSpecialization(64, null);
        var hits = new SortedDictionary<string, List<string>>();
        int kernels = 0, failed = 0, unhandled = 0;
        var seen = new HashSet<string>();
        var unmapped = new System.Text.RegularExpressions.Regex(@"// Call: (\S+) \(Unmapped\)");
        foreach (var type in asm.GetTypes())
        {
            if (type.ContainsGenericParameters) continue;
            foreach (var m in type.GetMethods(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (m.IsGenericMethodDefinition || m.ReturnType != typeof(void) || m.GetMethodBody() == null) continue;
                var ps = m.GetParameters();
                if (ps.Length == 0) continue;
                bool ok = true;
                foreach (var p in ps) if (!p.ParameterType.IsValueType || p.ParameterType.IsByRef) { ok = false; break; }
                if (!ok) continue;
                string name = $"{type.Name}.{m.Name}";
                if (!seen.Add(name)) name += "_" + m.MetadataToken.ToString("x");
                string fileName = name;
                foreach (char c in Path.GetInvalidFileNameChars()) fileName = fileName.Replace(c, '_');
                bool any = false;
                foreach (var (lang, profile) in new[] { ("wgsl", CapabilityProfiles.WebGPUFull), ("glsl", CapabilityProfiles.WebGL2Baseline) })
                {
                    string? src = null;
                    try
                    {
                        try { src = ShaderCompiler.Generate(m, profile, spec, explicitlyGrouped: false).Source; }
                        catch (NotSupportedException) { src = ShaderCompiler.Generate(m, profile, spec, explicitlyGrouped: true).Source; }
                    }
                    catch (Exception ex) when (ex.ToString().Contains("backend: unhandled") || ex.ToString().Contains("WebGL backend: the length of view"))
                    {
                        // the generator has no code for a value of this kernel: a kernel that does not compile, listed (not a skip)
                        Console.WriteLine($"[KD-{lang.ToUpperInvariant()}-UNHANDLED] {name}: {ex.GetBaseException().Message}");
                        unhandled++;
                    }
                    catch { failed++; }
                    if (src == null) continue;
                    any = true;
                    // every kernel's source on disk, so two builds can be diffed file by file
                    File.WriteAllText(Path.Combine(dir, fileName + "." + lang), src);
                    foreach (System.Text.RegularExpressions.Match match in unmapped.Matches(src))
                    {
                        string key = $"{lang} {match.Groups[1].Value}";
                        if (!hits.TryGetValue(key, out var list)) hits[key] = list = new List<string>();
                        if (!list.Contains(name)) list.Add(name);
                    }
                }
                // An Index1D/2D/3D-first kernel compiles implicitly above (LoadAutoGrouped*); it can also be loaded explicitly
                // (LoadStreamKernel, its first parameter then an ordinary argument): written as <name>.explicit.<lang> too.
                var first = ps[0].ParameterType;
                if (first == typeof(Index1D) || first == typeof(Index2D) || first == typeof(Index3D))
                {
                    foreach (var (lang, profile) in new[] { ("wgsl", CapabilityProfiles.WebGPUFull), ("glsl", CapabilityProfiles.WebGL2Baseline) })
                    {
                        string? src = null;
                        try { src = ShaderCompiler.Generate(m, profile, spec, explicitlyGrouped: true).Source; }
                        catch (Exception ex) when (ex.ToString().Contains("backend: unhandled") || ex.ToString().Contains("WebGL backend: the length of view"))
                        {
                            Console.WriteLine($"[KD-{lang.ToUpperInvariant()}-UNHANDLED] {name} (explicit): {ex.GetBaseException().Message}");
                            unhandled++;
                        }
                        catch { failed++; }
                        if (src != null)
                            File.WriteAllText(Path.Combine(dir, fileName + ".explicit." + lang), src);
                    }
                }
                if (any) kernels++;
            }
        }
        var report = new System.Text.StringBuilder();
        foreach (var (key, list) in hits)
            report.Append(key).Append('\t').Append(list.Count).Append('\t').Append(string.Join(", ", list)).Append('\n');
        File.WriteAllText(Path.Combine(dir, "unmapped.tsv"), report.ToString());
        Console.WriteLine($"kernels compiled {kernels} (generator exceptions {failed}, unhandled IR values {unhandled}); " +
            $"unmapped call kinds {hits.Count} -> {dir}");
        Console.Write(report.ToString());
        return unhandled == 0 ? 0 : 2;
    }

    static int DumpAllWasm(string dir)
    {
        Directory.CreateDirectory(dir);
        // KD_VERBOSE=1: the Wasm backend's codegen log (grep it for [Wasm-SM] / [Wasm-SCF] lines)
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.VerboseLogging = Environment.GetEnvironmentVariable("KD_VERBOSE") == "1";
        bool wgsl = Environment.GetEnvironmentVariable("KD_WGSL") == "1";
        if (wgsl) SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.VerboseLogging = true;
        // KD_SIMD=1: force the SIMD128 kernel_simd variant (the browser default; desktop reports no SIMD)
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.ForceSimd = Environment.GetEnvironmentVariable("KD_SIMD") == "1";
        var asm = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).Assembly;
        var spec = new KernelSpecialization(64, null);
        var rows = new System.Text.StringBuilder();
        int kernels = 0, structuredKernels = 0, scfErrors = 0, unhandled = 0;
        var seen = new HashSet<string>();
        foreach (var type in asm.GetTypes())
        {
            if (type.ContainsGenericParameters) continue;
            foreach (var m in type.GetMethods(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (m.IsGenericMethodDefinition || m.ReturnType != typeof(void) || m.GetMethodBody() == null) continue;
                var ps = m.GetParameters();
                if (ps.Length == 0) continue;
                bool ok = true;
                foreach (var p in ps) if (!p.ParameterType.IsValueType || p.ParameterType.IsByRef) { ok = false; break; }
                if (!ok) continue;
                string name = $"{type.Name}.{m.Name}";
                if (!seen.Add(name)) name += "_" + m.MetadataToken.ToString("x");
                foreach (char c in Path.GetInvalidFileNameChars()) name = name.Replace(c, '_');

                byte[]? sm = null;
                SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredControlFlow = false;
                try { sm = Compile(m, spec); }
                catch (Exception ex) when (ex.ToString().Contains("unhandled IR value type"))
                {
                    // the generator met an IR value it has no code for: a kernel that does not compile, listed (not a skip)
                    Console.WriteLine($"[KD-WASM-UNHANDLED] {name}: {ex.GetBaseException().Message}");
                    unhandled++;
                }
                catch { }
                if (sm == null) continue;   // not a kernel this path compiles
                kernels++;
                SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredControlFlow = true;
                int before = SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredFunctionCount;
                byte[]? scf = null;
                string err = "";
                try { scf = Compile(m, spec); }
                catch (Exception ex) { err = (ex.GetType().Name + ": " + ex.Message).Replace('\t', ' ').Replace('\n', ' ').Replace('\r', ' '); scfErrors++; }
                int structured = SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredFunctionCount - before;
                if (structured > 0) structuredKernels++;
                File.WriteAllBytes(Path.Combine(dir, name + ".sm.wasm"), sm);
                if (scf != null) File.WriteAllBytes(Path.Combine(dir, name + ".scf.wasm"), scf);
                if (wgsl)
                {
                    // KD_WGSL=1: also generate the WebGPU WGSL (its [WGSL-*] verbose lines name the path each kernel took)
                    try
                    {
                        try { ShaderCompiler.Generate(m, CapabilityProfiles.WebGPUFull, spec, explicitlyGrouped: false); }
                        catch (NotSupportedException) { ShaderCompiler.Generate(m, CapabilityProfiles.WebGPUFull, spec, explicitlyGrouped: true); }
                    }
                    catch (Exception ex) { Console.WriteLine($"[KD-WGSL] {name}: {ex.GetType().Name}: {ex.Message}"); }
                }
                rows.Append(name).Append('\t').Append(structured).Append('\t').Append(scf?.Length ?? -1).Append('\t').Append(sm.Length).Append('\t').Append(err).Append('\n');
            }
        }
        File.WriteAllText(Path.Combine(dir, "index.tsv"), rows.ToString());
        Console.WriteLine($"kernels {kernels}, with structured functions {structuredKernels}, structured compile errors {scfErrors}, " +
            $"unhandled IR values {unhandled} -> {dir}");
        return scfErrors == 0 && unhandled == 0 ? 0 : 2;
    }

    // kernel-dump --wasm-runtime <Method>: compiles the kernel through a real WasmAccelerator built exactly as the browser
    // WasmTests build theirs (Context.Create().EnableAlgorithms().EnableWasmAlgorithms().Wasm(), CreateWasmAcceleratorAsync),
    // as an implicitly grouped kernel, the way LoadAutoGroupedStreamKernel compiles it.
    static async Task<int> CompileThroughWasmAccelerator(string name)
    {
        var method = typeof(SpawnDev.ILGPU.Demo.Shared.UnitTests.BackendTestBase).GetMethod(
            name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static)
            ?? throw new Exception($"static method '{name}' not found on BackendTestBase");
        using var context = global::ILGPU.Context.Create()
            .EnableAlgorithms()
            .EnableWasmAlgorithms()
            .Wasm()
            .ToContext();
        using var accelerator = await context.CreateWasmAcceleratorAsync();
        var entry = global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method);
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.LastWasmBinary = null;
        accelerator.Backend.Compile(entry, default);
        Console.WriteLine($"wasm-runtime {name}: {SpawnDev.ILGPU.Wasm.Backend.WasmBackend.LastWasmBinary?.Length ?? -1} bytes");
        return 0;
    }

    static byte[] Compile(MethodInfo m, KernelSpecialization spec)
    {
        try { return ShaderCompiler.Generate(m, CapabilityProfiles.WasmDefault, spec, explicitlyGrouped: false).Binary!; }
        catch (NotSupportedException) { return ShaderCompiler.Generate(m, CapabilityProfiles.WasmDefault, spec, explicitlyGrouped: true).Binary!; }
    }
}
