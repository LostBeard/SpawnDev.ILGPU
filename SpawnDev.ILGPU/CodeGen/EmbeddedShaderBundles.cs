using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// The precompiled shaders a library ships INSIDE its own DLL (<c>&lt;SpawnDevPrecompilePackaging&gt;Embedded</c>): one
/// manifest resource, <see cref="ResourceName"/>, holding every (kernel x profile) artifact the build generated.
/// </summary>
public sealed class EmbeddedShaderBundle
{
    /// <summary>Codegen/profile-schema version the bundle was built at; a different running version ignores it.</summary>
    public string CodegenVersion { get; set; } = "";
    /// <summary>The artifacts.</summary>
    public List<EmbeddedShaderBundleEntry> Entries { get; set; } = new();
}

/// <summary>One artifact of an <see cref="EmbeddedShaderBundle"/>: its sidecar record and the shader itself.</summary>
public sealed class EmbeddedShaderBundleEntry
{
    /// <summary>The sidecar record (kernel id, backend, profile key, WebGPU metadata).</summary>
    public ShaderArtifactMeta Meta { get; set; } = new();
    /// <summary>Device values this shader does not depend on (<see cref="ProfileKeyMatch"/>); null = exact match only.</summary>
    public List<string>? Wildcards { get; set; }
    /// <summary>The specialization key it is registered under (<see cref="PrecompiledKernelAttribute.GroupSize"/>); null = none.</summary>
    public string? SpecKey { get; set; }
    /// <summary>The kernel's entry point name, the label its pipeline gets.</summary>
    public string? EntryPointName { get; set; }
    /// <summary>WGSL / GLSL source (text backends).</summary>
    public string? Source { get; set; }
    /// <summary>Wasm binary (base64 in JSON).</summary>
    public byte[]? Binary { get; set; }
}

[JsonSourceGenerationOptions(WriteIndented = false, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, IncludeFields = false)]
[JsonSerializable(typeof(EmbeddedShaderBundle))]
internal partial class EmbeddedShaderBundleJsonContext : JsonSerializerContext { }

/// <summary>
/// Registers a library's embedded precompiled shaders into <see cref="ShaderArtifactCache"/> with no setup: the first time a
/// kernel of assembly A is looked up for a device profile, A's bundle (if it has one) is read once and its artifacts for that
/// profile are registered, so the lookup hits instead of generating. Per assembly, so several libraries (and a library's
/// second kernel assembly) each ship their own; no fetch, no configuration, works in workers.
/// </summary>
public static class EmbeddedShaderBundles
{
    /// <summary>The manifest resource name the precompiler embeds and this loader reads.</summary>
    public const string ResourceName = "SpawnDev.ILGPU.PrecompiledShaders.json";

    static readonly ConcurrentDictionary<Assembly, EmbeddedShaderBundle?> s_bundles = new();

    /// <summary>
    /// Diagnostics: true logs (Console), once per (assembly, device profile), the device key and how many of the assembly's
    /// embedded shaders matched it; when none did, each shader's key and wildcards, so a miss explains itself.
    /// </summary>
    public static bool LogMatching { get; set; }

    /// <summary>Why <paramref name="assembly"/>'s embedded shaders do or do not serve a device of <paramref name="deviceProfileKey"/>: one line per shader.</summary>
    public static string Explain(Assembly assembly, string deviceProfileKey)
    {
        var bundle = Get(assembly);
        if (bundle is null)
            return $"{assembly.GetName().Name}: no embedded shader bundle (resource {ResourceName} missing, unreadable, or built by another codegen version than {ShaderArtifactSerializer.CodegenVersion})";
        var sb = new System.Text.StringBuilder();
        sb.Append(assembly.GetName().Name).Append(": device ").Append(deviceProfileKey).Append('\n');
        foreach (var e in bundle.Entries)
        {
            bool match = ProfileKeyMatch.Matches(deviceProfileKey, e.Meta.ProfileCacheKey, e.Wildcards);
            sb.Append(match ? "  MATCH " : "  miss  ").Append(e.Meta.KernelId).Append(" @ ").Append(e.Meta.ProfileName)
              .Append(": ").Append(e.Meta.ProfileCacheKey)
              .Append(" wildcards [").Append(string.Join(", ", e.Wildcards ?? new List<string>())).Append(']');
            if (!match)
                sb.Append("\n        device normalized: ").Append(ProfileKeyMatch.Normalize(deviceProfileKey, e.Wildcards))
                  .Append("\n        shader normalized: ").Append(ProfileKeyMatch.Normalize(e.Meta.ProfileCacheKey, e.Wildcards));
            sb.Append('\n');
        }
        return sb.ToString();
    }
    static readonly ConcurrentDictionary<(Assembly Assembly, string ProfileKey), bool> s_registered = new();

    /// <summary>Serializes a bundle (build time).</summary>
    public static byte[] Serialize(EmbeddedShaderBundle bundle) =>
        JsonSerializer.SerializeToUtf8Bytes(bundle, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle);

    /// <summary>Reads a bundle; null when the bytes are not one.</summary>
    public static EmbeddedShaderBundle? Deserialize(Stream utf8Json)
    {
        try { return JsonSerializer.Deserialize(utf8Json, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle); }
        catch (JsonException) { return null; }
    }

    /// <summary>The bundle embedded in <paramref name="assembly"/>, or null (none, unreadable, or another codegen version).</summary>
    public static EmbeddedShaderBundle? Get(Assembly assembly) => s_bundles.GetOrAdd(assembly ?? throw new ArgumentNullException(nameof(assembly)), static a =>
    {
        if (a.IsDynamic) return null;
        using var stream = a.GetManifestResourceStream(ResourceName);
        if (stream is null) return null;
        var bundle = Deserialize(stream);
        return bundle is not null && bundle.CodegenVersion == ShaderArtifactSerializer.CodegenVersion ? bundle : null;
    });

    /// <summary>
    /// Registers <paramref name="method"/>'s assembly's embedded artifacts for <paramref name="profileCacheKey"/>, once per
    /// (assembly, profile). Called by <see cref="ShaderArtifactCache"/> before a lookup; cheap after the first call.
    /// </summary>
    internal static void EnsureRegistered(MethodInfo method, string profileCacheKey) => EnsureRegistered(method.Module.Assembly, profileCacheKey);

    /// <summary>
    /// Registers the embedded shaders of every loaded assembly that matches <paramref name="profileCacheKey"/>, before any of
    /// their kernels is looked up, so their pipelines can be built ahead (<see cref="WebGPU.WebGPUAccelerator.PrecompileStoredShadersAsync"/>).
    /// </summary>
    // The embedded shaders the previous visit used (imported from the persistent store, ShaderCacheExport.EmbeddedUsed).
    static readonly object s_lastVisitGate = new();
    static List<EmbeddedUseEntry> s_lastVisit = new();
    static HashSet<string> s_lastVisitKeys = new(StringComparer.Ordinal);
    static string UseKey(string? assembly, string kernelId, string profileKey, string specKey) => assembly + "|" + kernelId + "|" + profileKey + "|" + specKey;

    /// <summary>Replaces the record of the embedded shaders the previous visit used (the store's import).</summary>
    internal static void SetLastVisitUses(List<EmbeddedUseEntry>? uses)
    {
        lock (s_lastVisitGate)
        {
            s_lastVisit = uses ?? new();
            s_lastVisitKeys = new HashSet<string>(s_lastVisit.Select(u => UseKey(u.Assembly, u.KernelId, u.ProfileCacheKey, u.SpecKey)), StringComparer.Ordinal);
        }
    }

    internal static IReadOnlyList<EmbeddedUseEntry> LastVisitUses { get { lock (s_lastVisitGate) return s_lastVisit; } }

    /// <summary>The group sizes the previous visit recorded for an embedded shader it used (null: none).</summary>
    internal static List<(int X, int Y, int Z)>? LastVisitGroupSizes(string? assembly, string kernelId, string profileKey, string specKey)
    {
        List<EmbeddedUseEntry> uses;
        lock (s_lastVisitGate) uses = s_lastVisit;
        foreach (var u in uses)
            if (u.Assembly == assembly && u.KernelId == kernelId && u.ProfileCacheKey == profileKey && u.SpecKey == specKey)
                return ShaderArtifactSerializer.FromJsonSizes(u.GroupSizes);
        return null;
    }

    internal static bool WasUsedLastVisit(string? assembly, string kernelId, string profileKey, string specKey)
    {
        lock (s_lastVisitGate) return s_lastVisitKeys.Contains(UseKey(assembly, kernelId, profileKey, specKey));
    }

    /// <summary>
    /// Registers, for the device, the bundles of the loaded assemblies the previous visit used embedded shaders from, and
    /// returns those uses (kernel id + spec key) for <paramref name="profileCacheKey"/>: the shaders whose pipelines
    /// <see cref="WebGPU.WebGPUAccelerator.PrecompileStoredShadersAsync"/> builds ahead.
    /// </summary>
    internal static Dictionary<(string KernelId, string SpecKey), List<(int X, int Y, int Z)>?> RegisterLastVisitUses(string profileCacheKey, bool includeUnusedLastVisit)
    {
        var used = new Dictionary<(string, string), List<(int X, int Y, int Z)>?>();
        List<EmbeddedUseEntry> uses;
        lock (s_lastVisitGate) uses = s_lastVisit;
        if (uses.Count == 0) return used;
        var loaded = AppDomain.CurrentDomain.GetAssemblies();
        foreach (var u in uses)
        {
            if (u.ProfileCacheKey != profileCacheKey) continue;
            if (!includeUnusedLastVisit && u.UnusedVisits > 0) continue;
            var asm = Array.Find(loaded, a => !a.IsDynamic && a.GetName().Name == u.Assembly);
            if (asm is null) continue;   // not loaded (yet): its kernels are built at their first dispatch
            EnsureRegistered(asm, profileCacheKey);
            used[(u.KernelId, u.SpecKey)] = ShaderArtifactSerializer.FromJsonSizes(u.GroupSizes);
        }
        return used;
    }

    public static void RegisterLoaded(string profileCacheKey)
    {
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            if (!assembly.IsDynamic) EnsureRegistered(assembly, profileCacheKey);
    }

    static void EnsureRegistered(Assembly assembly, string profileCacheKey)
    {
        if (assembly.IsDynamic || s_registered.ContainsKey((assembly, profileCacheKey))) return;
        var bundle = Get(assembly);
        if (LogMatching && bundle is not null)
        {
            int matched = 0;
            foreach (var e in bundle.Entries) if (ProfileKeyMatch.Matches(profileCacheKey, e.Meta.ProfileCacheKey, e.Wildcards)) matched++;
            Console.WriteLine(matched > 0
                ? $"[EmbeddedShaderBundles] {assembly.GetName().Name}: {matched} of {bundle.Entries.Count} embedded shaders match device {profileCacheKey}"
                : "[EmbeddedShaderBundles] NONE match. " + Explain(assembly, profileCacheKey));
        }
        if (bundle is not null)
        {
            foreach (var e in bundle.Entries)
            {
                var meta = e.Meta;
                if (!ProfileKeyMatch.Matches(profileCacheKey, meta.ProfileCacheKey, e.Wildcards)) continue;
                var specKey = e.SpecKey ?? ShaderArtifactCache.EmptySpecKey;
                if (ShaderArtifactCache.ContainsKey(meta.KernelId, profileCacheKey, specKey)) continue;   // the first match serves this device
                var source = Enum.Parse<AcceleratorType>(meta.Backend) == AcceleratorType.Wasm ? null : e.Source;
                var artifact = ShaderArtifactSerializer.ToArtifact(meta, source, e.Binary);
                // registered under THIS device's key: the shader is the one this device would generate
                ShaderArtifactCache.Register(meta.KernelId, profileCacheKey, specKey,
                    artifact with { ProfileCacheKey = profileCacheKey, EntryPointName = e.EntryPointName, Precompiled = true, Embedded = true, EmbeddedAssembly = assembly.GetName().Name });
            }
        }
        s_registered[(assembly, profileCacheKey)] = true;
    }

    /// <summary>Forgets what was registered (<see cref="ShaderArtifactCache.Clear"/> calls this), so the next lookup registers again.</summary>
    internal static void ForgetRegistrations() => s_registered.Clear();
}
