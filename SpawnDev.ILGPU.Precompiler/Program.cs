using System;
using System.IO;
using System.Linq;
using System.Reflection;
using Mono.Cecil;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.Precompiler;

// ---------------------------------------------------------------------------------------
// SpawnDev.ILGPU.Precompiler - the spawnable build-time worker for precompiled-shaders
// Layer 2. The MSBuild .targets runs this after a consumer build (process isolation, per
// Plans/precompiled-shaders.md S11.6). It loads the just-built consuming assembly, then
// hands it to ShaderPrecompiler.Run (the actual logic lives in the library so it is unit-
// testable in-process; this is a thin host).
//
//   dotnet SpawnDev.ILGPU.Precompiler.dll <assemblyPath> <outputDir> [profiles;semicolon] [Content|Embedded|Both] [embedInto;semicolon] [context;semicolon]
//
// context: the consumer's ILGPU context settings, as the device key spells them without "ctx:" (fpcontract, math=Fast,
// opt=O1, ...). They change the generated code, so the shaders are generated (and keyed) with them.
//
// Embedded / Both: the shaders are added to each assembly in <embedInto> (default: <assemblyPath>) as the manifest
// resource EmbeddedShaderBundles.ResourceName, which SpawnDev.ILGPU registers by itself the first time one of the
// assembly's kernels is looked up. The .targets passes the output assembly AND the intermediate (obj) one, so pack,
// ProjectReference consumers and incremental builds all see it.
//
// Exit codes: 0 = success, 1 = a declared kernel failed to transpile / load or embed error, 2 = bad args.
// ---------------------------------------------------------------------------------------

if (args.Length < 2)
{
    Console.Error.WriteLine(
        "usage: SpawnDev.ILGPU.Precompiler <assemblyPath> <outputDir> [profiles;semicolon] [Content|Embedded|Both] [embedInto;semicolon] [context;semicolon]");
    return 2;
}

var assemblyPath = Path.GetFullPath(args[0]);
var outputDir = args[1];
string[]? profiles = args.Length > 2 && !string.IsNullOrWhiteSpace(args[2])
    ? args[2].Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    : null;
var packaging = args.Length > 3 && Enum.TryParse<ShaderPackagingMode>(args[3], ignoreCase: true, out var pm)
    ? pm
    : ShaderPackagingMode.Content;
var embedInto = args.Length > 4 && !string.IsNullOrWhiteSpace(args[4])
    ? args[4].Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(Path.GetFullPath).Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
    : new[] { assemblyPath };
string[]? contextSettings = args.Length > 5 && !string.IsNullOrWhiteSpace(args[5])
    ? args[5].Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    : null;

if (!File.Exists(assemblyPath))
{
    Console.Error.WriteLine($"[precompile] assembly not found: {assemblyPath}");
    return 1;
}

// Resolve the consumer assembly's OWN dependencies from its output directory. This fires only
// when default resolution fails - SpawnDev.ILGPU itself resolves to THIS tool's already-loaded
// copy (same package version), preserving PrecompiledKernelAttribute type identity across the
// boundary (the classic plugin-load pitfall, avoided).
var probeDir = Path.GetDirectoryName(assemblyPath)!;
AppDomain.CurrentDomain.AssemblyResolve += (_, e) =>
{
    var simpleName = new AssemblyName(e.Name).Name;
    if (string.IsNullOrEmpty(simpleName)) return null;
    var candidate = Path.Combine(probeDir, simpleName + ".dll");
    return File.Exists(candidate) ? Assembly.LoadFrom(candidate) : null;
};

// Embedding rewrites the assembly, and a loaded assembly's file is locked on Windows: load a copy.
string loadPath = assemblyPath;
string? tempDir = null;
if (packaging != ShaderPackagingMode.Content)
{
    tempDir = PrecompileWorkFolder.Create(Path.GetTempPath());
    loadPath = Path.Combine(tempDir, Path.GetFileName(assemblyPath));
    File.Copy(assemblyPath, loadPath);
}

try
{
    Assembly assembly;
    try
    {
        assembly = Assembly.LoadFrom(loadPath);
    }
    catch (Exception ex)
    {
        Console.Error.WriteLine($"[precompile] failed to load '{assemblyPath}': {ex.Message}");
        return 1;
    }

    ShaderPrecompileResult result;
    try
    {
        result = ShaderPrecompiler.Run(assembly, outputDir, profiles, packaging, contextSettings);
    }
    catch (Exception ex)
    {
        Console.Error.WriteLine($"[precompile] run failed: {ex}");
        return 1;
    }

    foreach (var w in result.Warnings) Console.WriteLine($"[precompile] warning: {w}");
    foreach (var er in result.Errors) Console.Error.WriteLine($"[precompile] error: {er}");
    Console.WriteLine(
        $"[precompile] {result.ArtifactsWritten} artifact(s) from {result.KernelsDiscovered} " +
        $"[PrecompiledKernel] method(s)" +
        (packaging != ShaderPackagingMode.Embedded ? $" -> {outputDir}" : "") +
        (result.ArtifactsWritten > 0 && packaging != ShaderPackagingMode.Embedded ? $"  (manifest: {result.ManifestPath})" : ""));
    if (!result.Success) return 1;

    if (result.Bundle is { } bundle)
    {
        var bytes = EmbeddedShaderBundles.Serialize(bundle);
        foreach (var target in embedInto)
        {
            if (!File.Exists(target)) { Console.WriteLine($"[precompile] embed: {target} not found, skipped"); continue; }
            var error = EmbedBundle(target, bytes);
            if (error is not null) { Console.Error.WriteLine($"[precompile] error: embedding into {target}: {error}"); return 1; }
            Console.WriteLine($"[precompile] embedded {bundle.Entries.Count} shader(s), {bytes.Length:N0} bytes -> {target} ({EmbeddedShaderBundles.ResourceName})");
        }
    }
    return 0;
}
finally
{
    if (tempDir is not null) { try { Directory.Delete(tempDir, recursive: true); } catch { /* Windows: the loaded copy stays locked until exit; a later run deletes it (PrecompileWorkFolder) */ } }
}

// Adds (or replaces, so a rebuild stays idempotent) the bundle resource in the assembly, keeping its symbols.
static string? EmbedBundle(string path, byte[] bundle)
{
    using var resolver = new DefaultAssemblyResolver();
    resolver.AddSearchDirectory(Path.GetDirectoryName(path)!);
    ModuleDefinition module;
    try
    {
        module = ModuleDefinition.ReadModule(path, new ReaderParameters
        {
            InMemory = true,   // read fully, so the same file can be written back
            ReadSymbols = true,
            SymbolReaderProvider = new Mono.Cecil.Cil.DefaultSymbolReaderProvider(throwIfNoSymbol: false),
            AssemblyResolver = resolver,
        });
    }
    catch (Exception ex) { return "could not read it: " + ex.Message; }
    using (module)
    {
        if ((module.Attributes & ModuleAttributes.StrongNameSigned) != 0)
            return "it is strong-name signed, and adding a resource after the build would invalidate the signature. Use Content packaging, or embed before signing.";
        for (int i = module.Resources.Count - 1; i >= 0; i--)
            if (module.Resources[i].Name is EmbeddedShaderBundles.ResourceName or "SpawnDev.ILGPU.PrecompiledShaders.json") module.Resources.RemoveAt(i);   // .json: written before 5.4.98
        module.Resources.Add(new EmbeddedResource(EmbeddedShaderBundles.ResourceName, Mono.Cecil.ManifestResourceAttributes.Public, bundle));
        try
        {
            module.Write(path, new WriterParameters { WriteSymbols = module.HasSymbols });
        }
        catch (Exception ex) { return "could not write it: " + ex.Message; }
    }
    return null;
}
