using System;
using System.Reflection;
using System.Threading.Tasks;
using SpawnDev.ILGPU;

/// <summary>
/// `wasm-size-ext &lt;assembly.dll&gt; &lt;type&gt; &lt;method&gt; [groupSize]`: the size of the Wasm module ShaderCompiler generates for a
/// kernel method in ANY assembly (loaded by path), explicitly grouped. Made for Tuvok's CrossD80 (SpawnDev.ILGPU.ML.Kernels,
/// Trellis2 tiled attention), an 18 MB Wasm function past V8's 7,654,321-byte limit (Plans/wasm-barrier-kernel-function-size-2026-12-08.md).
/// </summary>
internal static class WasmSizeProbe
{
    public static Task<int> Run(string[] args)
    {
        if (args.Length < 4) { Console.WriteLine("usage: wasm-size-ext <assembly.dll> <type> <method> [groupSize]"); return Task.FromResult(1); }
        var asm = Assembly.LoadFrom(args[1]);
        var type = asm.GetType(args[2], throwOnError: true)!;
        var m = type.GetMethod(args[3], BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new MissingMethodException(args[2], args[3]);
        int groupSize = args.Length > 4 ? int.Parse(args[4]) : 256;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var r = ShaderCompiler.Generate(m, CapabilityProfiles.WasmDefault, new global::ILGPU.Runtime.KernelSpecialization(groupSize, null), explicitlyGrouped: true);
        Console.WriteLine($"[wasm-size] {type.Name}.{m.Name} (group {groupSize}): errors={r.HasErrors} wasm={r.Binary?.Length ?? 0:N0} bytes in {sw.ElapsedMilliseconds} ms (V8 function limit 7,654,321)");
        if (args.Length > 5 && r.Binary != null) { System.IO.File.WriteAllBytes(args[5], r.Binary); Console.WriteLine($"[wasm-size] wrote {args[5]}"); }
        return Task.FromResult(0);
    }
}
