using System.Diagnostics.CodeAnalysis;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

// ---------------------------------------------------------------------------------------
// Precompiled-shaders Layer 2 - the build-time worker LOGIC. Reflects a built assembly for
// [PrecompiledKernel] methods, runs Layer 1 (ShaderCompiler.Generate) per (kernel x profile),
// and writes the artifacts + a manifest the runtime loader (ShaderArtifactManifestLoader)
// consumes. Pure desktop/CI code (reflection + file IO + Layer 1) - no device, no JS.
//
// This is the substance the MSBuild task (task #4) drives: the task spawns a thin console
// (SpawnDev.ILGPU.Precompiler) which calls ShaderPrecompiler.Run against the just-built
// consuming assembly. Keeping the logic here (not in the console) makes it unit-testable
// in-process against any loaded assembly.
// ---------------------------------------------------------------------------------------

/// <summary>How precompiled artifacts are packaged. Mirrors the csproj enum.</summary>
public enum ShaderPackagingMode
{
    /// <summary>Write blobs as wwwroot content files (default; lazily fetched, browser-cacheable).</summary>
    Content,
    /// <summary>Bake blobs into the assembly as embedded resources (single-DLL / non-browser).</summary>
    Embedded,
    /// <summary>Both content files and embedded resources.</summary>
    Both,
}

/// <summary>Outcome of a <see cref="ShaderPrecompiler.Run"/> pass.</summary>
public sealed class ShaderPrecompileResult
{
    /// <summary>Number of (kernel x profile) artifacts written.</summary>
    public int ArtifactsWritten { get; set; }
    /// <summary>Number of [PrecompiledKernel] methods discovered.</summary>
    public int KernelsDiscovered { get; set; }
    /// <summary>The bundle a library embeds in its DLL (<see cref="ShaderPackagingMode.Embedded"/> / <see cref="ShaderPackagingMode.Both"/>);
    /// null for <see cref="ShaderPackagingMode.Content"/>. Serialize with <see cref="EmbeddedShaderBundles.Serialize"/>.</summary>
    public EmbeddedShaderBundle? Bundle { get; set; }
    /// <summary>Fatal problems (a declared kernel that did not transpile, an unknown profile, ...).</summary>
    public List<string> Errors { get; } = new();
    /// <summary>Non-fatal notes.</summary>
    public List<string> Warnings { get; } = new();
    /// <summary>The written manifest path (empty if nothing was written).</summary>
    public string ManifestPath { get; set; } = "";
    /// <summary>True when no fatal errors occurred.</summary>
    public bool Success => Errors.Count == 0;
}

/// <summary>
/// Build-time precompiler (Layer 2 worker). See file header.
/// </summary>
public static class ShaderPrecompiler
{
    /// <summary>maxStorageBuffersPerShaderStage of common adapters (Chrome on an Apple Mac reports 10; WebGPU guarantees 8).</summary>
    private const int CommonStorageBufferLimit = 10;

    /// <summary>
    /// Reflect <paramref name="assembly"/> for <see cref="PrecompiledKernelAttribute"/> methods,
    /// generate each (kernel x profile) via <see cref="ShaderCompiler.Generate(MethodInfo, CapabilityProfile, KernelSpecialization?)"/>,
    /// and write the shader + <c>.meta.json</c> sidecars + a <c>manifest.json</c> under
    /// <paramref name="outputDir"/> (e.g. <c>wwwroot/_shaders</c>). Deterministic + device-free.
    /// </summary>
    /// <param name="assembly">The built consuming assembly to scan.</param>
    /// <param name="outputDir">Directory to write artifacts + manifest into (created if absent).</param>
    /// <param name="globalProfiles">
    /// Optional profile names (the <c>&lt;SpawnDevPrecompileProfiles&gt;</c> set) applied as ADDITIONAL
    /// targets to every <c>[PrecompiledKernel]</c> method, on top of its explicit attributes.
    /// </param>
    /// <param name="packaging">Content: the files under <paramref name="outputDir"/> (fetched with
    /// <see cref="ShaderArtifactManifestLoader"/>). Embedded: no files; <see cref="ShaderPrecompileResult.Bundle"/>, which the
    /// precompiler tool adds to the assembly as the <see cref="EmbeddedShaderBundles.ResourceName"/> resource
    /// (<see cref="EmbeddedShaderBundles"/> registers it by itself at runtime). Both: both.</param>
    [RequiresUnreferencedCode("Build-time shader precompiler: it scans every type of an assembly for kernels, which trimming cannot preserve. It runs in the precompiler worker / desktop tests against an untrimmed assembly and is never part of a trimmed browser app.")]
    public static ShaderPrecompileResult Run(
        Assembly assembly,
        string outputDir,
        IReadOnlyList<string>? globalProfiles = null,
        ShaderPackagingMode packaging = ShaderPackagingMode.Content,
        IReadOnlyList<string>? contextSettings = null)
    {
        // The consumer's ILGPU context settings (<SpawnDevPrecompileContext>, e.g. "fpcontract"): they change the generated
        // code and are part of the device key (ctx:...), so every preset is generated and keyed with them.
        var ctxFeatures = (contextSettings ?? Array.Empty<string>()).Select(c => c.StartsWith("ctx:", StringComparison.Ordinal) ? c : "ctx:" + c).ToArray();
        CapabilityProfile WithContext(CapabilityProfile p) => ctxFeatures.Length == 0 ? p : ProfileKeyMatch.With(p, addFeatures: ctxFeatures);
        if (assembly is null) throw new ArgumentNullException(nameof(assembly));
        if (string.IsNullOrWhiteSpace(outputDir)) throw new ArgumentException("outputDir required", nameof(outputDir));

        var result = new ShaderPrecompileResult();
        var manifest = new ShaderManifest { CodegenVersion = ShaderArtifactSerializer.CodegenVersion };
        bool writeContent = packaging != ShaderPackagingMode.Embedded;
        if (packaging != ShaderPackagingMode.Content) result.Bundle = new EmbeddedShaderBundle { CodegenVersion = ShaderArtifactSerializer.CodegenVersion };
        if (writeContent) Directory.CreateDirectory(outputDir);

        // Dedup (kernelId, profileCacheKey) so a kernel listed both explicitly and via the global
        // set is generated once. `shipped` drops a shader identical to one already shipped that serves the same devices
        // (a kernel that does not depend on f16 / subgroups generates the same code for every preset).
        var shipped = new HashSet<string>(StringComparer.Ordinal);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var warnedBindings = new HashSet<string>(StringComparer.Ordinal);

        foreach (var method in EnumerateKernelMethods(assembly))
        {
            var attrs = method.GetCustomAttributes<PrecompiledKernelAttribute>().ToList();
            if (attrs.Count == 0) continue;
            result.KernelsDiscovered++;

            // A group size: generated explicitly grouped at that size and keyed as the specialized load
            // (LoadStreamKernel(kernel, new KernelSpecialization(GroupSize))) is, so that load hits and its dispatches need no rewrite.
            int groupSize = attrs.Select(a => a.GroupSize).FirstOrDefault(g => g > 0);
            KernelSpecialization? spec = groupSize > 0 ? new KernelSpecialization(groupSize, null) : null;
            bool explicitlyGrouped = groupSize > 0;
            string? specKey = groupSize > 0
                ? ShaderArtifactCache.SpecKey(spec!.Value, ShaderArtifactCache.IsExplicitIndexFirst(global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromExplicitlyGroupedKernel(method)))
                : null;
            var entryPointName = global::ILGPU.Backends.EntryPoints.KernelNameAttribute.GetKernelName(method);

            // Static field values are constants in the shader, and a static readonly one can differ on the machine that runs it: the
            // runtime compares them (ShaderArtifact.StaticValues). Without them it could not, so such a kernel is not shipped.
            if (KernelSourceStamps.TryCompute(method, out var staticValues) is null)
            {
                result.Warnings.Add($"{KernelLabel(method)}: not precompiled, its source cannot be recorded ({KernelSourceStamps.LastFailure}); devices generate it at run time");
                continue;
            }

            // Explicit per-kernel targets, plus any global profiles applied to this kernel.
            var targets = new List<CapabilityProfile>();
            foreach (var attr in attrs)
            {
                var p = CapabilityProfiles.Resolve(attr.Profile);
                if (p is null) { result.Errors.Add($"{KernelLabel(method)}: unknown profile '{attr.Profile}'"); continue; }
                targets.Add(WithContext(p));
            }
            if (globalProfiles != null)
            {
                foreach (var name in globalProfiles)
                {
                    var p = CapabilityProfiles.Resolve(name);
                    if (p is null) { result.Warnings.Add($"global profile '{name}' is unknown - skipped"); continue; }
                    targets.Add(WithContext(p));
                }
            }

            foreach (var preset in targets)
            {
                var kernelId = ShaderArtifactCache.KernelId(method);
                if (!seen.Add(kernelId + "||" + preset.ToCacheKeyString() + "||" + specKey)) continue;

                GeneratedKernel baseGen;
                try
                {
                    baseGen = ShaderCompiler.Generate(method, preset, spec, explicitlyGrouped);
                }
                catch (Exception ex)
                {
                    result.Errors.Add($"{KernelLabel(method)} @ {preset.Name}: generation threw: {ex.Message}");
                    continue;
                }
                if (baseGen.HasErrors)
                {
                    var msg = string.Join("; ", baseGen.Diagnostics
                        .Where(d => d.Severity == GeneratedKernelDiagnosticSeverity.Error)
                        .Select(d => d.Message));
                    result.Errors.Add($"{KernelLabel(method)} @ {preset.Name}: {msg}");
                    continue;
                }

                // A kernel over the common limit builds here and fails on a device that allows no more (Codecs' SILK kernels, 11-12
                // bindings, failed only once they ran on a Mac).
                if (baseGen.Backend == AcceleratorType.WebGPU && warnedBindings.Add(kernelId))
                {
                    int bindings = System.Text.RegularExpressions.Regex.Matches(baseGen.Source ?? "", @"var<storage\b").Count;
                    if (bindings > CommonStorageBufferLimit)
                        result.Warnings.Add($"{KernelLabel(method)}: {bindings} storage buffer bindings; many devices (Apple Macs among them) allow {CommonStorageBufferLimit} per shader, so the kernel does not load there");
                }

                // Which device values does this kernel's code depend on (ProfileKeyMatch)? A value whose change leaves the
                // generated shader byte-identical is a wildcard; the others ship one shader per value.
                var wildcards = new List<string>();
                var variants = new List<(CapabilityProfile Profile, GeneratedKernel? Gen)> { (preset, baseGen) };
                var baseFingerprint = Fingerprint(baseGen);
                foreach (var dim in ProfileKeyMatch.Dimensions(preset))
                {
                    bool same = true;
                    foreach (var alt in dim.Alternatives(preset))
                    {
                        var g = TryGenerate(method, alt, spec, explicitlyGrouped);
                        if (g is null || Fingerprint(g) != baseFingerprint) { same = false; break; }
                    }
                    if (same) { foreach (var t in dim.Tokens) if (!wildcards.Contains(t)) wildcards.Add(t); continue; }
                    if (dim.Name is "f16" or "subgroups") continue;   // the preset list decides which of these is shipped
                    variants = variants.SelectMany(v => new[] { v }.Concat(dim.Alternatives(v.Profile).Select(a => (a, (GeneratedKernel?)null)))).ToList();
                }
                wildcards.Sort(StringComparer.Ordinal);

                foreach (var (profile, knownGen) in variants)
                {
                var profileKey = profile.ToCacheKeyString();
                if (profile != preset && !seen.Add(kernelId + "||" + profileKey + "||" + specKey)) continue;
                var gen = knownGen ?? TryGenerate(method, profile, spec, explicitlyGrouped);
                if (gen is null) { result.Warnings.Add($"{KernelLabel(method)} @ {preset.Name}: a device variant ({profileKey}) did not generate; that device generates at runtime"); continue; }
                if (!shipped.Add(kernelId + "||" + specKey + "||" + ProfileKeyMatch.Normalize(profileKey, wildcards) + "||" + Fingerprint(gen))) continue;

                var contentBytes = gen.Binary ?? Encoding.UTF8.GetBytes(gen.Source ?? "");
                var hash = ShortHash(contentBytes);
                var safe = SafeName(method);
                var rel = $"{profile.Name}/{safe}.{hash}.{gen.FileExtension}";
                var metaRel = $"{profile.Name}/{safe}.{hash}.meta.json";

                var meta = ShaderArtifactSerializer.ToMeta(gen, kernelId, rel, hash);
                meta.StaticValues = staticValues;
                if (writeContent)
                {
                    Directory.CreateDirectory(Path.Combine(outputDir, profile.Name));
                    File.WriteAllBytes(Path.Combine(outputDir, rel), contentBytes);
                    File.WriteAllText(Path.Combine(outputDir, metaRel), ShaderArtifactSerializer.SerializeMeta(meta));
                }
                result.Bundle?.Entries.Add(new EmbeddedShaderBundleEntry { Meta = meta, Wildcards = wildcards.Count > 0 ? wildcards : null, SpecKey = specKey, EntryPointName = entryPointName, Source = gen.Binary is null ? gen.Source : null, Binary = gen.Binary });

                manifest.Entries.Add(new ShaderManifestEntry
                {
                    KernelId = kernelId,
                    Backend = gen.Backend.ToString(),
                    ProfileName = profile.Name,
                    ProfileCacheKey = profileKey,
                    Wildcards = wildcards.Count > 0 ? wildcards : null,
                    SpecKey = specKey,
                    MetaFile = metaRel,
                    ArtifactFile = rel,
                    ContentHash = hash,
                });
                result.ArtifactsWritten++;
                }
            }
        }

        // Stable manifest ordering (determinism): sort entries by (kernelId, profile, backend).
        manifest.Entries.Sort((a, b) =>
        {
            int c = string.CompareOrdinal(a.KernelId, b.KernelId);
            if (c != 0) return c;
            c = string.CompareOrdinal(a.ProfileName, b.ProfileName);
            return c != 0 ? c : string.CompareOrdinal(a.Backend, b.Backend);
        });

        result.Bundle?.Entries.Sort((a, b) =>
        {
            int c = string.CompareOrdinal(a.Meta.KernelId, b.Meta.KernelId);
            if (c != 0) return c;
            c = string.CompareOrdinal(a.Meta.ProfileName, b.Meta.ProfileName);
            return c != 0 ? c : string.CompareOrdinal(a.Meta.Backend, b.Meta.Backend);
        });

        if (writeContent)
        {
            result.ManifestPath = Path.Combine(outputDir, "manifest.json");
            File.WriteAllText(result.ManifestPath, ShaderArtifactSerializer.SerializeManifest(manifest));
        }
        return result;
    }

    static GeneratedKernel? TryGenerate(MethodInfo method, CapabilityProfile profile, KernelSpecialization? spec, bool explicitlyGrouped)
    {
        try
        {
            var g = ShaderCompiler.Generate(method, profile, spec, explicitlyGrouped);
            return g.HasErrors ? null : g;
        }
        catch { return null; }
    }

    // what a device would run: the shader and the metadata that rebuilds its dispatch (not which profile it was made for)
    static string Fingerprint(GeneratedKernel g)
    {
        var meta = ShaderArtifactSerializer.ToMeta(g, "", "", "");
        meta.ProfileName = "";
        meta.ProfileCacheKey = "";
        return (g.Source ?? Convert.ToBase64String(g.Binary ?? Array.Empty<byte>())) + "\n" + ShaderArtifactSerializer.SerializeMeta(meta);
    }

    [RequiresUnreferencedCode("Build-time shader precompiler: it scans every type of an assembly for kernels, which trimming cannot preserve. It runs in the precompiler worker / desktop tests against an untrimmed assembly and is never part of a trimmed browser app.")]
    private static IEnumerable<MethodInfo> EnumerateKernelMethods(Assembly assembly)
    {
        Type[] types;
        try { types = assembly.GetTypes(); }
        catch (ReflectionTypeLoadException ex) { types = ex.Types.Where(t => t != null).Cast<Type>().ToArray(); }

        const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic |
                                   BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        foreach (var type in types)
        {
            MethodInfo[] methods;
            try { methods = type.GetMethods(flags); }
            catch { continue; }
            foreach (var m in methods)
                yield return m;
        }
    }

    private static string KernelLabel(MethodInfo m) =>
        (m.DeclaringType?.FullName ?? "<global>") + "." + m.Name;

    /// <summary>Filename-safe short name for a kernel method (the content hash makes it unique).</summary>
    private static string SafeName(MethodInfo m)
    {
        var raw = (m.DeclaringType?.Name ?? "Global") + "." + m.Name;
        return Regex.Replace(raw, "[^A-Za-z0-9._]", "_");
    }

    /// <summary>First 16 lowercase hex chars of the SHA-256 of the content (immutable-cache key).</summary>
    private static string ShortHash(byte[] content) =>
        Convert.ToHexString(SHA256.HashData(content)).ToLowerInvariant()[..16];
}
