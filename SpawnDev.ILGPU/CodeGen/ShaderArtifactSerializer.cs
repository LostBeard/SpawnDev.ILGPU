using System.Diagnostics.CodeAnalysis;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU;

// ---------------------------------------------------------------------------------------
// Precompiled-shaders Layer 2 - cross-session serialization of a generated artifact to a
// sidecar (.meta.json) + a manifest, and back into a ShaderArtifact that Layer 3
// (ShaderArtifactCache) can register. The build-time worker WRITES these; the Blazor
// runtime loader READS them at startup.
//
// The shader TEXT/BYTES live in a separate file (.wgsl / .glsl / .wasm); the .meta.json
// carries only what is NOT recoverable from that file: the profile cache key, the kernel
// identity, the codegen version (for staleness), and the backend-specific CodegenMetadata
// (the dispatch info Layer 3 reconstructs from - none of which is in the shader text).
//
// DETERMINISM: all DTOs use stable property names and the serializer sorts nothing
// implicitly that would reorder (the lists preserve emit order), so (artifact -> json) is
// reproducible - a build invariant (see Plans/precompiled-shaders.md S11.4).
// ---------------------------------------------------------------------------------------

/// <summary>
/// JSON-friendly stand-in for a <c>(int ParamIdx, int FieldIdx)</c> tuple. System.Text.Json
/// does not serialize <see cref="ValueTuple"/> fields (they are fields, not properties), so
/// the i64-spinlock index list is mapped through this named record.
/// </summary>
public sealed class SpinlockIndexDto
{
    /// <summary>IR parameter index.</summary>
    public int ParamIdx { get; set; }
    /// <summary>Struct field index (0 for direct params).</summary>
    public int FieldIdx { get; set; }
}

/// <summary>
/// JSON-friendly stand-in for <see cref="DynamicSharedOverrideInfo"/>, which is an immutable
/// readonly struct (get-only props + a constructor). System.Text.Json deserializes a struct
/// via its implicit parameterless constructor and cannot then set get-only properties, so it
/// would silently round-trip to default values - this get/set DTO is mapped explicitly instead.
/// </summary>
public sealed class DynamicSharedOverrideDto
{
    /// <summary>The WGSL override constant name.</summary>
    public string ConstantName { get; set; } = "";
    /// <summary>The WGSL variable name for the shared-memory array.</summary>
    public string VariableName { get; set; } = "";
    /// <summary>The allocation index within ILGPU's dynamic shared allocation list.</summary>
    public int AllocaIndex { get; set; }
    /// <summary>The size of one element in bytes.</summary>
    public int ElementSize { get; set; }
}

/// <summary>
/// JSON-serializable form of <see cref="WebGPUBackend.WebGPUKernelMetadata"/> - the WebGPU
/// dispatch metadata Layer 3 needs to rebuild a compiled kernel from cached WGSL without the
/// transpiler. <see cref="ScalarPackingEntry"/>, <see cref="CoalesceGroupEntry"/> and
/// <see cref="DynamicSharedOverrideInfo"/> serialize directly (public get/set, or a
/// name-matching constructor for the readonly struct); only the i64-spinlock tuples need a DTO.
/// </summary>
public sealed class WebGpuKernelMetadataDto
{
    /// <summary>Expected storage-buffer binding count.</summary>
    public int ExpectedBindingCount { get; set; }
    /// <summary>Dynamic shared-memory overrides.</summary>
    public List<DynamicSharedOverrideDto> DynamicSharedOverrides { get; set; } = new();
    /// <summary>Scalar-packing manifest.</summary>
    public List<ScalarPackingEntry> ScalarPackingManifest { get; set; } = new();
    /// <summary>(param, field) indices using i64 spinlock companion buffers.</summary>
    public List<SpinlockIndexDto> I64SpinlockParamIndices { get; set; } = new();
    /// <summary>Coalesce-group manifest.</summary>
    public List<CoalesceGroupEntry> CoalesceManifest { get; set; } = new();
    /// <summary>Static shared-memory size, or null when not recorded (see WebGPUKernelMetadata.SharedMemoryStaticSize).</summary>
    public int? SharedMemoryStaticSize { get; set; }
    /// <summary>Whether the kernel uses dynamic shared memory.</summary>
    public bool SharedMemoryHasDynamic { get; set; }
}

/// <summary>
/// A session's compiled shaders, exported by <see cref="ShaderArtifactSerializer.ExportCache"/> for an app to persist
/// (e.g. a browser extension's own storage) and import into a later session with
/// <see cref="ShaderArtifactSerializer.ImportCache"/>.
/// </summary>
public sealed class ShaderCacheExport
{
    /// <summary>The SpawnDev.ILGPU build that generated the shaders; an import from any other build is ignored.</summary>
    public string LibraryVersion { get; set; } = "";
    /// <summary>The exported artifacts.</summary>
    public List<ShaderCacheExportEntry> Entries { get; set; } = new();
    /// <summary>Libraries' embedded shaders the session used: recorded (not their code: the library ships it) so the next
    /// visit builds their pipelines ahead (<see cref="EmbeddedShaderBundles"/>, 5.4.73).</summary>
    public List<EmbeddedUseEntry>? EmbeddedUsed { get; set; }
}

/// <summary>An embedded shader a session used (<see cref="ShaderCacheExport.EmbeddedUsed"/>).</summary>
public sealed class EmbeddedUseEntry
{
    /// <summary>The assembly whose embedded bundle holds it.</summary>
    public string Assembly { get; set; } = "";
    /// <summary>Kernel identity.</summary>
    public string KernelId { get; set; } = "";
    /// <summary>The device profile key it was used under.</summary>
    public string ProfileCacheKey { get; set; } = "";
    /// <summary>Its specialization key.</summary>
    public string SpecKey { get; set; } = "";
    /// <summary>Visits since it was last used (0 = the exporting session used it).</summary>
    public int UnusedVisits { get; set; }
    /// <summary>Group sizes other than the compiled one it was dispatched at ([x, y, z] each): their pipelines are built ahead too.</summary>
    public List<int[]>? GroupSizes { get; set; }
}

/// <summary>One exported artifact (WebGPU: WGSL + dispatch metadata) with its full cache key.</summary>
public sealed class ShaderCacheExportEntry
{
    /// <summary>Group sizes other than the compiled one it was dispatched at ([x, y, z] each): their pipelines are built ahead too.</summary>
    public List<int[]>? GroupSizes { get; set; }
    /// <summary>Kernel identity (<see cref="ShaderArtifactCache.KernelId"/>).</summary>
    public string KernelId { get; set; } = "";
    /// <summary>Device capability profile key.</summary>
    public string ProfileCacheKey { get; set; } = "";
    /// <summary>Kernel specialization key.</summary>
    public string SpecKey { get; set; } = "";
    /// <summary>Shader source.</summary>
    public string Source { get; set; } = "";
    /// <summary>WebGPU dispatch metadata.</summary>
    public WebGpuKernelMetadataDto WebGpu { get; set; } = new();
    /// <summary>The assemblies the shader was generated from (name + build id): an import uses the entry only while all of
    /// them are still the same build (5.4.54).</summary>
    public List<ShaderSourceAssemblyDto>? SourceAssemblies { get; set; }
    /// <summary>A hash of the static field values compiled into the shader (<see cref="ShaderArtifact.StaticValues"/>); absent when
    /// the kernel reads none (5.4.96).</summary>
    public string? StaticValues { get; set; }
    /// <summary>Visits in a row that ended without using the shader (0 when the exporting session used it). An export with
    /// a max-unused-visits limit leaves out the shaders past it, so kernels an app no longer uses age out (5.4.71).</summary>
    public int UnusedVisits { get; set; }
    /// <summary>The kernel's entry point name, the pipeline's label (5.4.72; absent from older exports).</summary>
    public string? EntryPointName { get; set; }
}

/// <summary>One assembly a shader was generated from (<see cref="SourceAssemblyStamp"/>).</summary>
public sealed class ShaderSourceAssemblyDto
{
    /// <summary>The assembly's simple name.</summary>
    public string Name { get; set; } = "";
    /// <summary>Its build id (manifest module MVID), 32 hex digits.</summary>
    public string Mvid { get; set; } = "";
}

/// <summary>Compact (unindented) JSON for <see cref="ShaderCacheExport"/>: it is stored, not read by people.</summary>
[JsonSourceGenerationOptions(WriteIndented = false, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, IncludeFields = false)]
[JsonSerializable(typeof(ShaderCacheExport))]
internal partial class ShaderCacheExportJsonContext : JsonSerializerContext { }

/// <summary>
/// The full sidecar record for one (kernel, profile) artifact - serialized to
/// <c>{kernelName}.{shorthash}.meta.json</c> next to its shader file.
/// </summary>
public sealed class ShaderArtifactMeta
{
    /// <summary>Backend (<see cref="AcceleratorType"/> name).</summary>
    public string Backend { get; set; } = "";
    /// <summary>The profile name (human label).</summary>
    public string ProfileName { get; set; } = "";
    /// <summary>The full profile cache key (the value actually matched at runtime).</summary>
    public string ProfileCacheKey { get; set; } = "";
    /// <summary>Stable kernel identity (<see cref="ShaderArtifactCache.KernelId"/>).</summary>
    public string KernelId { get; set; } = "";
    /// <summary>Codegen/profile-schema version stamp for staleness detection.</summary>
    public string CodegenVersion { get; set; } = "";
    /// <summary>Relative path (from the manifest) to the shader source/binary file.</summary>
    public string ArtifactFile { get; set; } = "";
    /// <summary>Content hash of the shader file (immutable-cache filename + integrity).</summary>
    public string ContentHash { get; set; } = "";
    /// <summary>WebGPU codegen metadata. Null for backends without reconstruct metadata (v1: Wasm/WebGL).</summary>
    public WebGpuKernelMetadataDto? WebGpu { get; set; }
    /// <summary>A hash of the static field values compiled into the shader on the build machine
    /// (<see cref="ShaderArtifact.StaticValues"/>); absent when the kernel reads none (5.4.96).</summary>
    public string? StaticValues { get; set; }
}

/// <summary>One manifest row: a kernel/profile artifact and where its files live.</summary>
public sealed class ShaderManifestEntry
{
    /// <summary>Stable kernel identity.</summary>
    public string KernelId { get; set; } = "";
    /// <summary>Backend name.</summary>
    public string Backend { get; set; } = "";
    /// <summary>Profile name (human label).</summary>
    public string ProfileName { get; set; } = "";
    /// <summary>Full profile cache key (matched at runtime).</summary>
    public string ProfileCacheKey { get; set; } = "";
    /// <summary>Device values this shader does not depend on (<see cref="ProfileKeyMatch"/>); null = exact match only.</summary>
    public List<string>? Wildcards { get; set; }
    /// <summary>The specialization key it is registered under (<see cref="PrecompiledKernelAttribute.GroupSize"/>); null = none.</summary>
    public string? SpecKey { get; set; }
    /// <summary>Relative path to the <c>.meta.json</c> sidecar.</summary>
    public string MetaFile { get; set; } = "";
    /// <summary>Relative path to the shader source/binary file.</summary>
    public string ArtifactFile { get; set; } = "";
    /// <summary>Content hash of the shader file.</summary>
    public string ContentHash { get; set; } = "";
}

/// <summary>The top-level manifest written to <c>wwwroot/_shaders/manifest.json</c>.</summary>
public sealed class ShaderManifest
{
    /// <summary>Codegen/profile-schema version this manifest was built at.</summary>
    public string CodegenVersion { get; set; } = "";
    /// <summary>All precompiled artifacts.</summary>
    public List<ShaderManifestEntry> Entries { get; set; } = new();
}

/// <summary>
/// Source-generated (trim / AOT safe) JSON context for <see cref="ShaderArtifactMeta"/> and
/// <see cref="ShaderManifest"/>, used by <see cref="ShaderArtifactSerializer"/>.
/// </summary>
[JsonSourceGenerationOptions(WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, IncludeFields = false)]
[JsonSerializable(typeof(ShaderArtifactMeta))]
[JsonSerializable(typeof(ShaderManifest))]
internal partial class ShaderArtifactJsonContext : JsonSerializerContext { }

/// <summary>
/// Serializes generated artifacts to/from the Layer 2 sidecar + manifest JSON, and maps the
/// WebGPU codegen metadata across the JSON boundary. Pure, deterministic, JS-free - usable in
/// the build-time worker AND the Blazor runtime loader.
/// </summary>
public static class ShaderArtifactSerializer
{
    /// <summary>The codegen version stamp baked into every artifact + manifest (= profile schema version).</summary>
    public static string CodegenVersion => $"v{CapabilityProfile.CurrentSchemaVersion}";

    // Source-generated (trim / AOT safe). ShaderArtifactJsonContext carries the same options the reflection
    // serializer used here before - WriteIndented, WhenWritingNull, no fields - so the JSON is byte-identical
    // and manifests written by older precompiler builds still load.

    // ---- meta.json (per-artifact sidecar) ----

    /// <summary>Serialize a sidecar record to indented JSON.</summary>
    public static string SerializeMeta(ShaderArtifactMeta meta) =>
        JsonSerializer.Serialize(meta, ShaderArtifactJsonContext.Default.ShaderArtifactMeta);

    /// <summary>Deserialize a sidecar record from JSON.</summary>
    public static ShaderArtifactMeta DeserializeMeta(string json) =>
        JsonSerializer.Deserialize(json, ShaderArtifactJsonContext.Default.ShaderArtifactMeta)
        ?? throw new FormatException("ShaderArtifactMeta JSON deserialized to null.");

    // ---- manifest.json ----

    /// <summary>Serialize the manifest to indented JSON.</summary>
    public static string SerializeManifest(ShaderManifest manifest) =>
        JsonSerializer.Serialize(manifest, ShaderArtifactJsonContext.Default.ShaderManifest);

    /// <summary>Deserialize the manifest from JSON.</summary>
    public static ShaderManifest DeserializeManifest(string json) =>
        JsonSerializer.Deserialize(json, ShaderArtifactJsonContext.Default.ShaderManifest)
        ?? throw new FormatException("ShaderManifest JSON deserialized to null.");

    // ---- WebGPU CodegenMetadata <-> DTO ----

    /// <summary>Map the runtime WebGPU metadata to its JSON DTO (build-time write path).</summary>
    public static WebGpuKernelMetadataDto ToDto(WebGPUBackend.WebGPUKernelMetadata meta) => new()
    {
        ExpectedBindingCount = meta.ExpectedBindingCount,
        DynamicSharedOverrides = meta.DynamicSharedOverrides
            .Select(d => new DynamicSharedOverrideDto
            {
                ConstantName = d.ConstantName,
                VariableName = d.VariableName,
                AllocaIndex = d.AllocaIndex,
                ElementSize = d.ElementSize,
            })
            .ToList(),
        ScalarPackingManifest = meta.ScalarPackingManifest.ToList(),
        I64SpinlockParamIndices = meta.I64SpinlockParamIndices
            .Select(t => new SpinlockIndexDto { ParamIdx = t.ParamIdx, FieldIdx = t.FieldIdx })
            .ToList(),
        CoalesceManifest = meta.CoalesceManifest.ToList(),
        SharedMemoryStaticSize = meta.SharedMemoryStaticSize,
        SharedMemoryHasDynamic = meta.SharedMemoryHasDynamic,
    };

    /// <summary>Map the JSON DTO back to the runtime WebGPU metadata (runtime read path).</summary>
    public static WebGPUBackend.WebGPUKernelMetadata FromDto(WebGpuKernelMetadataDto dto) => new()
    {
        ExpectedBindingCount = dto.ExpectedBindingCount,
        DynamicSharedOverrides = dto.DynamicSharedOverrides
            .Select(d => new DynamicSharedOverrideInfo(
                d.ConstantName, d.VariableName, d.AllocaIndex, d.ElementSize))
            .ToList(),
        ScalarPackingManifest = dto.ScalarPackingManifest,
        I64SpinlockParamIndices = dto.I64SpinlockParamIndices
            .Select(d => (d.ParamIdx, d.FieldIdx))
            .ToList(),
        CoalesceManifest = dto.CoalesceManifest,
        SharedMemoryStaticSize = dto.SharedMemoryStaticSize,
        SharedMemoryHasDynamic = dto.SharedMemoryHasDynamic,
    };

    // ---- session cache export / import (an app persists what a session compiled) ----

    /// <summary>
    /// This SpawnDev.ILGPU build's identity (informational version, which carries the source revision when built from
    /// a repository). Exported shaders are only ever imported into the SAME build: the generator or the dispatch
    /// metadata may change between builds, and a stale artifact must never be trusted.
    /// </summary>
    public static string LibraryVersion =>
        typeof(ShaderArtifactCache).Assembly
            .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion
        ?? typeof(ShaderArtifactCache).Assembly.GetName().Version?.ToString() ?? "unknown";

    /// <summary>
    /// Whether a kernel identity is the same in every session, so its artifact can be exported: any statically compiled
    /// kernel, and a DelegateSpecialization kernel (its dynamic assembly is named by a stable hash of the kernel and its
    /// targets). Other runtime-emitted kernels name a new dynamic assembly every session and could never hit again.
    /// </summary>
    public static bool IsExportable(string kernelId) =>
        !kernelId.Contains(")@", StringComparison.Ordinal)
        || kernelId.Contains(")@ILGPUDelegateSpec_", StringComparison.Ordinal);

    /// <summary>
    /// Exports the WebGPU artifacts this session compiled or imported, as compact JSON. Kernels emitted at runtime
    /// (their identity names a dynamic assembly, new every session) are left out: they could never hit again.
    /// </summary>
    public static string ExportCache() =>
        JsonSerializer.Serialize(BuildExport(int.MaxValue), ShaderCacheExportJsonContext.Default.ShaderCacheExport);

    /// <summary>
    /// <see cref="ExportCache"/> written as UTF-8 JSON straight into <paramref name="utf8Json"/> (an OPFS / file stream), without
    /// building the export as one string first: with many kernels that string is megabytes (4.35 MB measured in a test page with
    /// every kernel of SpawnDev.ILGPU.ML's suite), held twice over while it is encoded to UTF-8. The shader texts are written from
    /// the cache's own strings. The stream is not closed.
    /// </summary>
    public static void ExportCacheTo(System.IO.Stream utf8Json)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        JsonSerializer.Serialize(utf8Json, BuildExport(int.MaxValue), ShaderCacheExportJsonContext.Default.ShaderCacheExport);
    }

    /// <summary>
    /// <see cref="ExportCacheTo(System.IO.Stream)"/>, leaving out shaders that more than <paramref name="maxUnusedVisits"/>
    /// visits in a row ended without using (<see cref="ShaderCacheExportEntry.UnusedVisits"/>: 0 for a shader this session
    /// used, the imported count plus one otherwise, the same however many times a session exports).
    /// </summary>
    public static void ExportCacheTo(System.IO.Stream utf8Json, int maxUnusedVisits)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        JsonSerializer.Serialize(utf8Json, BuildExport(maxUnusedVisits), ShaderCacheExportJsonContext.Default.ShaderCacheExport);
    }

    /// <summary>
    /// <see cref="ExportCacheTo"/> for a stream that can only be written asynchronously (an OPFS file in the browser): the JSON is
    /// written in chunks as it is produced, so the export is never held whole in the .NET heap (the shader texts are written from
    /// the cache's own strings). The stream is not closed.
    /// </summary>
    public static System.Threading.Tasks.Task ExportCacheToAsync(System.IO.Stream utf8Json, System.Threading.CancellationToken cancellationToken = default)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        return JsonSerializer.SerializeAsync(utf8Json, BuildExport(int.MaxValue), ShaderCacheExportJsonContext.Default.ShaderCacheExport, cancellationToken);
    }

    /// <summary><see cref="ExportCacheToAsync(System.IO.Stream, System.Threading.CancellationToken)"/> with the
    /// <see cref="ExportCacheTo(System.IO.Stream, int)"/> age limit.</summary>
    public static System.Threading.Tasks.Task ExportCacheToAsync(System.IO.Stream utf8Json, int maxUnusedVisits, System.Threading.CancellationToken cancellationToken = default)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        return JsonSerializer.SerializeAsync(utf8Json, BuildExport(maxUnusedVisits), ShaderCacheExportJsonContext.Default.ShaderCacheExport, cancellationToken);
    }

    static List<int[]>? ToJsonSizes(List<(int X, int Y, int Z)>? sizes) =>
        sizes is null ? null : sizes.Select(g => new[] { g.X, g.Y, g.Z }).ToList();

    internal static List<(int X, int Y, int Z)>? FromJsonSizes(List<int[]>? sizes)
    {
        if (sizes is null || sizes.Count == 0) return null;
        var list = new List<(int, int, int)>(sizes.Count);
        foreach (var g in sizes) if (g is { Length: 3 } && g[0] > 0 && g[1] > 0 && g[2] > 0) list.Add((g[0], g[1], g[2]));
        return list.Count == 0 ? null : list;
    }

    private static ShaderCacheExport BuildExport(int maxUnusedVisits)
    {
        var export = new ShaderCacheExport { LibraryVersion = LibraryVersion };
        foreach (var (kernelId, profileKey, specKey, artifact) in ShaderArtifactCache.Snapshot())
        {
            if (artifact.Backend != AcceleratorType.WebGPU || artifact.PackedSource is null) continue;
            if (artifact.CodegenMetadata is not WebGPUBackend.WebGPUKernelMetadata meta) continue;
            if (!IsExportable(kernelId)) continue;
            // what the shader was generated from: carried over for an imported artifact, walked from the kernel's IL for one of
            // this session. A kernel whose code cannot be accounted for is not exported (an import could not tell it is stale).
            string? staticValues = artifact.StaticValues;
            var stamps = artifact.SourceAssemblies
                ?? (artifact.SourceMethod is { } sourceMethod ? KernelSourceStamps.TryCompute(sourceMethod, out staticValues) : null);
            if (stamps is null) continue;
            // a shader this session used starts over; an imported one it did not use is one visit older (from the imported
            // count, so repeated exports within one session agree)
            int unused = ShaderArtifactCache.WasUsedThisSession(artifact) ? 0 : artifact.UnusedVisits + 1;
            if (unused > maxUnusedVisits) continue;
            export.Entries.Add(new ShaderCacheExportEntry
            {
                KernelId = kernelId,
                ProfileCacheKey = profileKey,
                SpecKey = specKey,
                Source = artifact.Source,
                WebGpu = ToDto(meta),
                SourceAssemblies = stamps.Select(s => new ShaderSourceAssemblyDto { Name = s.Name, Mvid = s.Mvid.ToString("N") }).ToList(),
                StaticValues = staticValues,
                UnusedVisits = unused,
                EntryPointName = artifact.EntryPointName,
                GroupSizes = ToJsonSizes(ShaderArtifactCache.DispatchedGroupSizes(artifact.Source, artifact.DispatchedGroupSizes)),
            });
        }
        export.Entries.Sort((a, b) => string.CompareOrdinal(a.KernelId + a.SpecKey, b.KernelId + b.SpecKey));

        // embedded shaders: which this session used (0), and last visit's that it did not (one visit older, aged out like
        // the shaders above)
        var uses = new Dictionary<string, EmbeddedUseEntry>(StringComparer.Ordinal);
        foreach (var (kernelId, profileKey, specKey, artifact) in ShaderArtifactCache.Snapshot())
        {
            if (!artifact.Embedded || artifact.EmbeddedAssembly is null || !ShaderArtifactCache.WasEmbeddedUsed(artifact)) continue;
            var lastSizes = EmbeddedShaderBundles.LastVisitGroupSizes(artifact.EmbeddedAssembly, kernelId, profileKey, specKey);
            var u = new EmbeddedUseEntry { Assembly = artifact.EmbeddedAssembly, KernelId = kernelId, ProfileCacheKey = profileKey, SpecKey = specKey, UnusedVisits = 0,
                GroupSizes = ToJsonSizes(ShaderArtifactCache.DispatchedGroupSizes(artifact.Source, lastSizes)) };
            uses[u.Assembly + "|" + u.KernelId + "|" + u.ProfileCacheKey + "|" + u.SpecKey] = u;
        }
        foreach (var last in EmbeddedShaderBundles.LastVisitUses)
        {
            var k = last.Assembly + "|" + last.KernelId + "|" + last.ProfileCacheKey + "|" + last.SpecKey;
            if (uses.ContainsKey(k)) continue;
            int unused = last.UnusedVisits + 1;
            if (unused > maxUnusedVisits) continue;
            uses[k] = new EmbeddedUseEntry { Assembly = last.Assembly, KernelId = last.KernelId, ProfileCacheKey = last.ProfileCacheKey, SpecKey = last.SpecKey, UnusedVisits = unused, GroupSizes = last.GroupSizes };
        }
        if (uses.Count > 0)
        {
            export.EmbeddedUsed = uses.Values.ToList();
            export.EmbeddedUsed.Sort((a, b) => string.CompareOrdinal(a.Assembly + a.KernelId + a.SpecKey, b.Assembly + b.KernelId + b.SpecKey));
        }
        return export;
    }

    /// <summary>
    /// Registers the artifacts of an <see cref="ExportCache"/> JSON. Returns how many were registered: 0 when the JSON
    /// came from a different SpawnDev.ILGPU build (or is not an export). An entry for a device profile other than the
    /// active one simply never matches, so the runtime transpiler stays the fallback for anything not imported.
    /// </summary>
    public static int ImportCache(string json)
    {
        if (string.IsNullOrEmpty(json)) return 0;
        ShaderCacheExport? export;
        try { export = JsonSerializer.Deserialize(json, ShaderCacheExportJsonContext.Default.ShaderCacheExport); }
        catch (JsonException) { return 0; }
        return RegisterExport(export);
    }

    /// <summary><see cref="ImportCache(string)"/> from UTF-8 JSON in a stream (what <see cref="ExportCacheTo"/> wrote), without
    /// reading it into one string first. The stream is not closed.</summary>
    public static int ImportCacheFrom(System.IO.Stream utf8Json)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        ShaderCacheExport? export;
        try { export = JsonSerializer.Deserialize(utf8Json, ShaderCacheExportJsonContext.Default.ShaderCacheExport); }
        catch (JsonException) { return 0; }
        return RegisterExport(export);
    }

    /// <summary><see cref="ImportCacheFrom"/> reading the stream asynchronously (a browser file stream that cannot be read
    /// synchronously, such as an OPFS file opened for reading).</summary>
    public static async System.Threading.Tasks.Task<int> ImportCacheFromAsync(System.IO.Stream utf8Json, System.Threading.CancellationToken cancellationToken = default)
    {
        if (utf8Json is null) throw new ArgumentNullException(nameof(utf8Json));
        ShaderCacheExport? export;
        try { export = await JsonSerializer.DeserializeAsync(utf8Json, ShaderCacheExportJsonContext.Default.ShaderCacheExport, cancellationToken).ConfigureAwait(false); }
        catch (JsonException) { return 0; }
        return RegisterExport(export);
    }

    private static int RegisterExport(ShaderCacheExport? export)
    {
        if (export is null || export.LibraryVersion != LibraryVersion) return 0;
        EmbeddedShaderBundles.SetLastVisitUses(export.EmbeddedUsed);
        int count = 0;
        foreach (var e in export.Entries)
        {
            if (string.IsNullOrEmpty(e.Source)) continue;
            // an entry that does not say what it was generated from cannot be checked for staleness: not imported
            if (e.SourceAssemblies is not { Count: > 0 } sources) continue;
            var stamps = new List<SourceAssemblyStamp>(sources.Count);
            foreach (var s in sources)
                if (Guid.TryParseExact(s.Mvid, "N", out var mvid) && !string.IsNullOrEmpty(s.Name)) stamps.Add(new SourceAssemblyStamp(s.Name, mvid));
            if (stamps.Count != sources.Count) continue;
            ShaderArtifactCache.Register(e.KernelId, e.ProfileCacheKey, e.SpecKey, new ShaderArtifact
            {
                Backend = AcceleratorType.WebGPU,
                ProfileCacheKey = e.ProfileCacheKey,
                Source = e.Source,
                CodegenMetadata = FromDto(e.WebGpu),
                SourceAssemblies = stamps,
                StaticValues = e.StaticValues,
                UnusedVisits = Math.Max(0, e.UnusedVisits),
                EntryPointName = e.EntryPointName,
                DispatchedGroupSizes = FromJsonSizes(e.GroupSizes),
            });
            count++;
        }
        return count;
    }

    // ---- GeneratedKernel -> sidecar, and sidecar -> ShaderArtifact ----

    /// <summary>
    /// Build the sidecar record + the shader file payload from a <see cref="GeneratedKernel"/>.
    /// The caller writes <paramref name="artifactFileName"/> (the returned source/binary) and the
    /// <c>.meta.json</c> (<see cref="SerializeMeta"/> of the returned meta) to disk, then adds a
    /// manifest entry. <paramref name="contentHash"/> is the hash of the shader file content.
    /// </summary>
    public static ShaderArtifactMeta ToMeta(
        GeneratedKernel gen, string kernelId, string artifactFileName, string contentHash)
    {
        var meta = new ShaderArtifactMeta
        {
            Backend = gen.Backend.ToString(),
            ProfileName = gen.Profile.Name,
            ProfileCacheKey = gen.Profile.ToCacheKeyString(),
            KernelId = kernelId,
            CodegenVersion = CodegenVersion,
            ArtifactFile = artifactFileName,
            ContentHash = contentHash,
        };
        if (gen.CodegenMetadata is WebGPUBackend.WebGPUKernelMetadata wmeta)
            meta.WebGpu = ToDto(wmeta);
        return meta;
    }

    /// <summary>
    /// Reconstruct a <see cref="ShaderArtifact"/> from a sidecar record + the shader file content
    /// (one of <paramref name="source"/> / <paramref name="binary"/> per backend). Ready to hand to
    /// <see cref="ShaderArtifactCache.Register(string, string, ShaderArtifact)"/>.
    /// </summary>
    public static ShaderArtifact ToArtifact(ShaderArtifactMeta meta, string? source, byte[]? binary)
    {
        var backend = Enum.Parse<AcceleratorType>(meta.Backend);
        return new ShaderArtifact
        {
            Backend = backend,
            ProfileCacheKey = meta.ProfileCacheKey,
            Source = source,
            Binary = binary,
            CodegenMetadata = meta.WebGpu is { } dto ? FromDto(dto) : null,
            StaticValues = meta.StaticValues,
        };
    }
}
