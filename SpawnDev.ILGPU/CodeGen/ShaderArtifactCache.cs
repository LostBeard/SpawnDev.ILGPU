using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Reflection;
using System.Threading;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// A precompiled/generated shader artifact for one (kernel, profile, specialization) tuple.
/// </summary>
public sealed record ShaderArtifact
{
    /// <summary>The backend that produced this artifact.</summary>
    public required AcceleratorType Backend { get; init; }
    /// <summary>The capability-profile cache key this artifact was generated for.</summary>
    public required string ProfileCacheKey { get; init; }
    /// <summary>Generated shader SOURCE (WGSL/GLSL). Null for Wasm.</summary>
    public string? Source { get => PackedSource?.Value; init => PackedSource = value is null ? null : new(value); }
    /// <summary>Generated module BYTES (Wasm). Null for WebGPU/WebGL.</summary>
    public byte[]? Binary { get => PackedBinary?.Value; init => PackedBinary = value is null ? null : new(value); }
    /// <summary><see cref="Source"/> without reading it: a library's embedded shader is unpacked when it is first needed.</summary>
    internal LazyShaderData<string>? PackedSource { get; init; }
    /// <summary><see cref="Binary"/> without reading it.</summary>
    internal LazyShaderData<byte[]>? PackedBinary { get; init; }

    /// <summary>
    /// Opaque, backend-specific codegen metadata needed to RECONSTRUCT the compiled kernel
    /// without re-running the transpiler - e.g. for WebGPU the scalar-packing manifest, binding
    /// count, i64-spinlock indices, coalesce manifest, and dynamic-shared overrides that the
    /// DISPATCH path depends on (none of which are recoverable from the shader text alone). The
    /// backend that produced the artifact knows the concrete type and casts it back on a hit. For
    /// cross-session (Layer 2) the backend serializes this to a sidecar file alongside the shader.
    /// </summary>
    public object? CodegenMetadata { get; init; }

    /// <summary>
    /// The assemblies the shader was generated from (name + build id), for an artifact that came from another session
    /// (<see cref="ShaderArtifactSerializer.ImportCache"/>). A lookup uses it only while every one of them is still the same
    /// build; otherwise it is a miss (<see cref="ShaderArtifactCache.StaleRejected"/>) and the kernel is generated again.
    /// Null for an artifact of this session or of a build-time manifest, which cannot be stale.
    /// </summary>
    public System.Collections.Generic.IReadOnlyList<SourceAssemblyStamp>? SourceAssemblies { get; init; }

    /// <summary>
    /// A hash of the values of the static fields the kernel's code reads, for an artifact that another process generated (a store
    /// of an earlier session, a build-time manifest or bundle): they are constants in the shader, and a <c>static readonly</c>
    /// value can be computed at startup. A lookup uses the artifact only while the fields hold the same values. Null when the
    /// kernel reads no static field, and for an artifact of this session.
    /// </summary>
    public string? StaticValues { get; init; }

    /// <summary>The kernel a runtime-generated artifact came from: <see cref="ShaderArtifactSerializer.ExportCache"/> stamps
    /// the export from it.</summary>
    internal MethodBase? SourceMethod { get; init; }
    /// <summary>For an imported artifact: the visits in a row that ended without using it, as the export recorded it
    /// (<see cref="ShaderCacheExportEntry.UnusedVisits"/>). Ages it out of a persistent store (<see cref="PersistentShaderCache.MaxUnusedVisits"/>).</summary>
    internal int UnusedVisits { get; init; }
    /// <summary>The kernel's entry point name (<c>Kernel_...</c>), the label a dispatch gives the pipeline. Recorded so a pipeline
    /// built ahead of the first dispatch (<see cref="WebGPU.WebGPUAccelerator.PrecompileStoredShadersAsync"/>) carries the same
    /// label. Null for an artifact exported before 5.4.72.</summary>
    internal string? EntryPointName { get; init; }
    /// <summary>Shipped precompiled (an embedded bundle or a manifest), not generated this session: its pipeline may be
    /// built ahead (<see cref="WebGPU.WebGPUAccelerator.PrecompileStoredShadersAsync"/>).</summary>
    internal bool Precompiled { get; init; }
    /// <summary>From a library's embedded bundle (<see cref="EmbeddedShaderBundles"/>): every kernel the library ships, used or
    /// not, so its pipelines are built ahead only on request (<c>PrecompileStoredShadersAsync(includeEmbedded: true)</c>).</summary>
    internal bool Embedded { get; init; }
    /// <summary>The assembly whose embedded bundle this artifact came from (<see cref="Embedded"/>).</summary>
    internal string? EmbeddedAssembly { get; init; }
    /// <summary>Group sizes other than the compiled one that a previous visit dispatched this shader at (imported from the store):
    /// the warm-up builds their rewritten pipelines too.</summary>
    internal IReadOnlyList<(int X, int Y, int Z)>? DispatchedGroupSizes { get; init; }
}

/// <summary>
/// The runtime shader-artifact cache (precompiled-shaders Layer 3). Maps a (stable kernel id,
/// capability-profile key, specialization key) to a precompiled or runtime-generated
/// <see cref="ShaderArtifact"/>, so the kernel-compile path can use a ready artifact instead of
/// running the IL-&gt;shader transpiler.
///
/// POPULATED by two sources, identically:
/// - the build-time MSBuild manifest (Layer 2), which calls <see cref="Register(string, string, ShaderArtifact)"/>;
/// - the runtime warm path, which registers what it just transpiled (so repeated loads in a
///   session skip re-generation even without build-time precompilation).
///
/// CORRECTNESS (global Rule 1): the cache key must FULLY determine the generated shader, or it
/// silently serves the wrong kernel. The key has THREE segments, each closing a distinct
/// specialization-variant source (verified by Seven, 2026-06-11):
/// - <see cref="KernelId"/> = declaring type + name + **generic method arguments** + parameter
///   types + a **dynamic-assembly tag**. Generic args carry RadixSort's <c>TOperation</c> (sort
///   direction), invisible in the parameter list. The dynamic tag separates
///   <c>DelegateSpecializationRewriter</c> synthetic methods, which are NOMINAL TWINS (identical
///   type/method/param names) distinguished only by their emitted assembly.
/// - the full profile cache key (device capabilities the generator branches on).
/// - <see cref="SpecKey"/> = the explicit <see cref="KernelSpecialization"/> (workgroup size),
///   which the original code only ACCIDENTALLY captured by folding into the profile.
///
/// Kernels with <see cref="SpecializedValue{T}"/> parameters are NOT cacheable here
/// (<see cref="UsesRuntimeValueSpecialization"/>): the value is baked as an IR constant INSIDE
/// <c>SpecializationCache.SpecializeKernel</c>, upstream of and invisible to the backend
/// compile hook, so no complete key exists at the hook. Skipping is correct, not a workaround -
/// that higher cache already memoizes the compiled kernel per (accelerator, value).
///
/// KERNEL IDENTITY uses the method's full signature (NOT an MVID/metadata token, which differ per
/// build, and NEVER <see cref="object.GetHashCode"/>, a non-unique heuristic).
/// </summary>
public static class ShaderArtifactCache
{
    private static readonly ConcurrentDictionary<string, ShaderArtifact> Cache =
        new(StringComparer.Ordinal);

    private static long _hits;
    private static long _misses;
    private static long _irSkippedHits;
    private static long _staleRejected;
    // artifacts whose SourceAssemblies were checked against the loaded assemblies (by reference: one check per artifact)
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ShaderArtifact, object> s_verified = new();

    /// <summary>Number of cache hits since process start / last <see cref="ResetStats"/>.</summary>
    public static long Hits => Interlocked.Read(ref _hits);
    /// <summary>Number of cache misses since process start / last <see cref="ResetStats"/>.</summary>
    public static long Misses => Interlocked.Read(ref _misses);
    /// <summary>Number of registered artifacts.</summary>
    public static int Count => Cache.Count;
    /// <summary>
    /// Hits served BEFORE the kernel's IR was built (the backend's early hook; also counted in <see cref="Hits"/>):
    /// IR construction, IR optimization and shader generation were all skipped.
    /// </summary>
    public static long IrSkippedHits => Interlocked.Read(ref _irSkippedHits);
    /// <summary>
    /// Imported artifacts dropped because an assembly they were generated from is a different build now (the kernel, a helper
    /// it calls, or SpawnDev.ILGPU itself was rebuilt): each one was generated again instead of reusing a stale shader.
    /// </summary>
    public static long StaleRejected => Interlocked.Read(ref _staleRejected);

    /// <summary>False when <paramref name="artifact"/> came from another process and an assembly it was generated from, or the
    /// value of a static field its kernel reads, has changed since; then it is removed from the cache.</summary>
    private static bool IsCurrent(string key, ShaderArtifact artifact, MethodInfo method)
    {
        if ((artifact.SourceAssemblies is null && artifact.StaticValues is null) || s_verified.TryGetValue(artifact, out _)) return true;
        if ((artifact.SourceAssemblies is not { } stamps || KernelSourceStamps.Match(stamps))
            && (artifact.StaticValues is not { } values || KernelSourceStamps.StaticValuesMatch(method, values)))
        {
            s_verified.AddOrUpdate(artifact, true);
            return true;
        }
        Cache.TryRemove(new System.Collections.Generic.KeyValuePair<string, ShaderArtifact>(key, artifact));
        Interlocked.Increment(ref _staleRejected);
        return false;
    }

    /// <summary>
    /// True for a context that compiles the current values of MUTABLE static fields into its kernels
    /// (<see cref="StaticFieldMode"/> other than the default). They can change between two loads of one session, so no key and no
    /// one-time check covers them: such a context neither reads nor writes the cache.
    /// </summary>
    private static bool CompilesMutableStatics(CapabilityProfile profile)
    {
        foreach (var feature in profile.EnabledFeatures)
            if (feature.StartsWith(CodegenSettingsKey.StaticFieldsPrefix, StringComparison.Ordinal)) return true;
        return false;
    }

    /// <summary>
    /// True when this session used <paramref name="artifact"/>: generated it (no recorded source assemblies), or looked an
    /// imported one up and found it current (<see cref="IsCurrent"/> verifies an imported artifact on its first lookup).
    /// </summary>
    internal static bool WasUsedThisSession(ShaderArtifact artifact) =>
        artifact.SourceAssemblies is null || s_verified.TryGetValue(artifact, out _);

    // Embedded shaders this session looked up (a hit). They are not exported as shaders (the library ships them), but the
    // persistent store records WHICH were used, so the next visit's PrecompileStoredShadersAsync builds their pipelines and
    // no others (ML's heavy kernels come from its bundle since 5.4.72: unrecorded, their first dispatches built pipelines in
    // the queue again, ~5.5 s on a 2060 - Tuvok / Lore, 2026-12-11).
    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ShaderArtifact, object> s_embeddedUsed = new();

    // Group sizes other than the compiled one that this session dispatched a shader at, keyed by the shader's compiled WGSL
    // (the text a dispatch rewrites). Exported with the shader (ShaderCacheExportEntry / EmbeddedUseEntry.GroupSizes).
    static readonly ConcurrentDictionary<string, System.Collections.Generic.HashSet<(int X, int Y, int Z)>> s_dispatchedSizes = new(StringComparer.Ordinal);

    /// <summary>Records that a dispatch rewrote <paramref name="compiledSource"/> for group size (x, y, z); a new size has the
    /// persistent store rewritten once the page settles.</summary>
    internal static void NoteDispatchedGroupSize(string compiledSource, int x, int y, int z)
    {
        var set = s_dispatchedSizes.GetOrAdd(compiledSource, static _ => new());
        bool added;
        lock (set) added = set.Add((x, y, z));
        if (added) PersistentShaderCache.NoteMiss();
    }

    /// <summary>The group sizes to record for a shader: this session's, plus the ones it was imported with.</summary>
    internal static System.Collections.Generic.List<(int X, int Y, int Z)>? DispatchedGroupSizes(string? compiledSource, IReadOnlyList<(int X, int Y, int Z)>? imported)
    {
        var all = new System.Collections.Generic.HashSet<(int, int, int)>();
        if (imported is not null) foreach (var g in imported) all.Add(g);
        if (compiledSource is not null && s_dispatchedSizes.TryGetValue(compiledSource, out var set)) lock (set) all.UnionWith(set);
        return all.Count == 0 ? null : all.OrderBy(g => g.Item1).ThenBy(g => g.Item2).ThenBy(g => g.Item3).ToList();
    }
    internal static bool WasEmbeddedUsed(ShaderArtifact artifact) => s_embeddedUsed.TryGetValue(artifact, out _);
    static void NoteEmbeddedUse(string kernelId, string profileKey, string specKey, ShaderArtifact artifact)
    {
        if (!artifact.Embedded || s_embeddedUsed.TryGetValue(artifact, out _)) return;
        s_embeddedUsed.AddOrUpdate(artifact, true);
        // a use the store does not have yet: have it rewritten once the page settles (a used one is recorded already)
        if (!EmbeddedShaderBundles.WasUsedLastVisit(artifact.EmbeddedAssembly, kernelId, profileKey, specKey))
            PersistentShaderCache.NoteMiss();
    }

    /// <summary>Records a hit served by a backend's early (pre-IR) hook.</summary>
    internal static void CountIrSkippedHit()
    {
        Interlocked.Increment(ref _hits);
        Interlocked.Increment(ref _irSkippedHits);
    }

    /// <summary>Looks an artifact up WITHOUT counting a hit or a miss (a backend's early hook, which may decline).</summary>
    public static bool TryPeek(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, out ShaderArtifact artifact) =>
        TryPeek(method, profile, specialization, explicitIndexFirst: false, out artifact);

    /// <summary>
    /// <see cref="TryPeek(MethodInfo, CapabilityProfile, in KernelSpecialization, out ShaderArtifact)"/> for a load that
    /// knows its launch kind (<paramref name="explicitIndexFirst"/>: <see cref="IsExplicitIndexFirst"/>).
    /// </summary>
    public static bool TryPeek(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, bool explicitIndexFirst, out ShaderArtifact artifact)
    {
        if (method is null) throw new ArgumentNullException(nameof(method));
        artifact = null!;
        if (CompilesMutableStatics(profile)) return false;
        var profileKey = profile.ToCacheKeyString();
        EmbeddedShaderBundles.EnsureRegistered(method, profileKey);   // the kernel's own library may ship it precompiled
        var kernelId = KernelId(method);
        var specKey = SpecKey(specialization, explicitIndexFirst);
        var key = Key(kernelId, profileKey, specKey);
        bool found = Cache.TryGetValue(key, out artifact!) && IsCurrent(key, artifact, method);
        if (found) NoteEmbeddedUse(kernelId, profileKey, specKey, artifact);
        return found;
    }

    /// <summary>
    /// True for the one kernel shape the launch kind changes the shader of: an EXPLICITLY grouped load (LoadStreamKernel /
    /// LoadKernel) of a method whose first parameter is an Index1D / Index2D / Index3D. The same method loaded auto-grouped
    /// takes that parameter as the thread's index; loaded explicitly it is an ordinary argument. Its artifacts are keyed
    /// apart (<see cref="SpecKey(in KernelSpecialization, bool)"/>): with one key the second load of such a method in a
    /// session got the first load's shader (2026-12-01).
    /// </summary>
    public static bool IsExplicitIndexFirst(in global::ILGPU.Backends.EntryPoints.EntryPointDescription entry)
    {
        if (entry.IndexType != global::ILGPU.IndexType.KernelConfig || entry.MethodSource is not { } method)
            return false;
        var parameters = method.GetParameters();
        if (parameters.Length == 0)
            return false;
        var first = parameters[0].ParameterType;
        return first == typeof(global::ILGPU.Index1D) || first == typeof(global::ILGPU.Index2D) || first == typeof(global::ILGPU.Index3D);
    }

    /// <summary>
    /// Every registered artifact with its key parts, for EXPORT: an app persists what this session compiled (e.g. a
    /// browser extension keeps it in its own storage) and registers it again in a later session with
    /// <see cref="Register(string, string, string, ShaderArtifact)"/>, so those kernels skip the transpiler.
    /// </summary>
    public static IReadOnlyList<(string KernelId, string ProfileCacheKey, string SpecKey, ShaderArtifact Artifact)> Snapshot()
    {
        var list = new List<(string, string, string, ShaderArtifact)>(Cache.Count);
        foreach (var kv in Cache)
        {
            var parts = kv.Key.Split("||");
            if (parts.Length == 3) list.Add((parts[0], parts[1], parts[2], kv.Value));
        }
        return list;
    }

    /// <summary>Register an artifact under all three key parts (the inverse of <see cref="Snapshot"/>).</summary>
    public static void Register(string kernelId, string profileCacheKey, string specKey, ShaderArtifact artifact)
    {
        if (kernelId is null) throw new ArgumentNullException(nameof(kernelId));
        if (profileCacheKey is null) throw new ArgumentNullException(nameof(profileCacheKey));
        if (specKey is null) throw new ArgumentNullException(nameof(specKey));
        Cache[Key(kernelId, profileCacheKey, specKey)] = artifact ?? throw new ArgumentNullException(nameof(artifact));
    }

    /// <summary>Diagnostic: a snapshot of all current cache keys (kernelId||profile||spec), newline-joined.</summary>
    public static string KeysSnapshot() => string.Join(" ;; ", Cache.Keys.OrderBy(k => k, StringComparer.Ordinal));

    private static string TypeId(Type t) => t.FullName ?? t.Name;

    /// <summary>
    /// The stable, build-independent identity of a kernel method: declaring-type full name + method
    /// name + GENERIC METHOD ARGUMENTS + parameter type full names + a tag for dynamically-emitted
    /// methods. Identical between the build-time precompile task and the runtime load path for the
    /// same source. Non-generic, statically-emitted kernels (everything <c>[PrecompiledKernel]</c>
    /// targets) produce the same string as a plain signature, so existing manifests stay valid.
    /// </summary>
    public static string KernelId(MethodInfo method)
    {
        if (method is null) throw new ArgumentNullException(nameof(method));
        var paramSig = string.Join(",",
            method.GetParameters().Select(p => TypeId(p.ParameterType)));
        var declaring = method.DeclaringType?.FullName ?? "<global>";
        // Generic METHOD arguments are program identity (RadixSort's TOperation IS the sort
        // direction - AscendingInt32 vs DescendingInt32) but never appear in the parameter list.
        var genericSig = method.IsGenericMethod
            ? "<" + string.Join(",", method.GetGenericArguments().Select(TypeId)) + ">"
            : "";
        // Dynamically-emitted methods can be NOMINAL TWINS across emitted assemblies
        // (DelegateSpecializationRewriter names every variant's type "DelegateSpecKernel" and method
        // "<orig>_Specialized"); the emitted assembly name (a GUID) is the unique discriminator.
        // Static assemblies stay OUT of the id so build-time manifest ids remain stable across machines.
        var dynamicTag = method.Module.Assembly.IsDynamic
            ? "@" + method.Module.Assembly.GetName().Name
            : "";
        return $"{declaring}.{method.Name}{genericSig}({paramSig}){dynamicTag}";
    }

    /// <summary>
    /// The specialization segment of the cache key - the explicit <see cref="KernelSpecialization"/>
    /// (the whole struct is these two properties; ILGPU's own kernel key includes them all).
    /// </summary>
    public static string SpecKey(in KernelSpecialization s) =>
        (s.MaxNumThreadsPerGroup?.ToString() ?? "_") + "/" +
        (s.MinNumGroupsPerMultiprocessor?.ToString() ?? "_");

    /// <summary>
    /// The specialization segment with the launch kind: "/explicit" appended for an explicitly grouped load of an
    /// Index-first method (<see cref="IsExplicitIndexFirst"/>), so it never shares an artifact with the same method loaded
    /// auto-grouped. Every other key is <see cref="SpecKey(in KernelSpecialization)"/> unchanged (manifests stay valid).
    /// </summary>
    public static string SpecKey(in KernelSpecialization s, bool explicitIndexFirst) =>
        explicitIndexFirst ? SpecKey(s) + "/explicit" : SpecKey(s);

    /// <summary>
    /// The spec segment for a kernel compiled with no explicit specialization - the offline/manifest
    /// case and a plain auto-grouped load. Offline static kernels register under this; a static
    /// runtime load looks up under this, so an offline artifact still hits.
    /// </summary>
    public static readonly string EmptySpecKey = SpecKey(KernelSpecialization.Empty);

    /// <summary>
    /// True if the kernel has any <see cref="SpecializedValue{T}"/> parameter. Such kernels are
    /// NOT cacheable at the backend compile hook: the runtime value is baked into the IR upstream
    /// (in <c>SpecializationCache</c>), so two distinct values are indistinguishable here. The
    /// caller must skip both lookup and registration for them (zero loss - the value is memoized
    /// by the per-value compiled-kernel cache one level up, and such kernels are never
    /// offline-precompilable).
    /// </summary>
    public static bool UsesRuntimeValueSpecialization(MethodInfo method)
    {
        if (method is null) throw new ArgumentNullException(nameof(method));
        return method.GetParameters().Any(p =>
            p.ParameterType.IsGenericType &&
            p.ParameterType.GetGenericTypeDefinition() == typeof(SpecializedValue<>));
    }

    private static string Key(string kernelId, string profileCacheKey, string specKey) =>
        kernelId + "||" + profileCacheKey + "||" + specKey;

    /// <summary>
    /// Register an artifact by raw (kernel id, profile key) at the EMPTY specialization - used by the
    /// build-time manifest (offline static kernels carry no explicit specialization).
    /// </summary>
    public static void Register(string kernelId, string profileCacheKey, ShaderArtifact artifact)
    {
        if (kernelId is null) throw new ArgumentNullException(nameof(kernelId));
        if (profileCacheKey is null) throw new ArgumentNullException(nameof(profileCacheKey));
        Cache[Key(kernelId, profileCacheKey, EmptySpecKey)] = artifact ?? throw new ArgumentNullException(nameof(artifact));
    }

    /// <summary>Register an artifact for a method + profile at the EMPTY specialization (offline path).</summary>
    public static void Register(MethodInfo method, CapabilityProfile profile, ShaderArtifact artifact) =>
        Register(KernelId(method), profile.ToCacheKeyString(), artifact);

    /// <summary>
    /// Register an artifact for a method + profile + explicit specialization (the runtime warm path,
    /// which knows the real <see cref="KernelSpecialization"/>).
    /// </summary>
    public static void Register(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, ShaderArtifact artifact) =>
        Register(method, profile, specialization, explicitIndexFirst: false, artifact);

    /// <summary>
    /// <see cref="Register(MethodInfo, CapabilityProfile, in KernelSpecialization, ShaderArtifact)"/> for a load that knows
    /// its launch kind (<see cref="IsExplicitIndexFirst"/>).
    /// </summary>
    public static void Register(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, bool explicitIndexFirst, ShaderArtifact artifact)
    {
        if (method is null) throw new ArgumentNullException(nameof(method));
        if (profile is null) throw new ArgumentNullException(nameof(profile));
        if (CompilesMutableStatics(profile)) return;
        Cache[Key(KernelId(method), profile.ToCacheKeyString(), SpecKey(specialization, explicitIndexFirst))] =
            artifact ?? throw new ArgumentNullException(nameof(artifact));
    }

    /// <summary>Convenience: register a generated kernel's artifact for its profile (offline, EMPTY spec).</summary>
    public static void Register(MethodInfo method, GeneratedKernel generated) =>
        Register(method, generated.Profile, new ShaderArtifact
        {
            Backend = generated.Backend,
            ProfileCacheKey = generated.Profile.ToCacheKeyString(),
            Source = generated.Source,
            Binary = generated.Binary,
            CodegenMetadata = generated.CodegenMetadata,
        });

    /// <summary>
    /// Look up a cached artifact for a method + profile at the EMPTY specialization. Convenience for
    /// callers with no explicit specialization (offline-style lookups).
    /// </summary>
    public static bool TryGet(MethodInfo method, CapabilityProfile profile, out ShaderArtifact artifact) =>
        TryGet(method, profile, KernelSpecialization.Empty, out artifact);

    /// <summary>
    /// Look up a cached artifact for a method + profile + explicit specialization. Increments
    /// hit/miss counters. Returns false (miss) when no exact-tuple artifact exists - the caller then
    /// falls back to runtime generation.
    /// </summary>
    public static bool TryGet(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, out ShaderArtifact artifact) =>
        TryGet(method, profile, specialization, explicitIndexFirst: false, out artifact);

    /// <summary>
    /// <see cref="TryGet(MethodInfo, CapabilityProfile, in KernelSpecialization, out ShaderArtifact)"/> for a load that
    /// knows its launch kind (<see cref="IsExplicitIndexFirst"/>).
    /// </summary>
    public static bool TryGet(MethodInfo method, CapabilityProfile profile, in KernelSpecialization specialization, bool explicitIndexFirst, out ShaderArtifact artifact)
    {
        if (method is null) throw new ArgumentNullException(nameof(method));
        artifact = null!;
        if (!Enabled || CompilesMutableStatics(profile))
        {
            Interlocked.Increment(ref _misses);
            return false;
        }
        var profileKey = profile.ToCacheKeyString();
        EmbeddedShaderBundles.EnsureRegistered(method, profileKey);   // the kernel's own library may ship it precompiled
        var kernelId = KernelId(method);
        var specKey = SpecKey(specialization, explicitIndexFirst);
        var key = Key(kernelId, profileKey, specKey);
        bool found = Cache.TryGetValue(key, out artifact!) && IsCurrent(key, artifact, method);
        if (found) { Interlocked.Increment(ref _hits); NoteEmbeddedUse(kernelId, profileKey, specKey, artifact); }
        else
        {
            Interlocked.Increment(ref _misses);
            PersistentShaderCache.NoteMiss();   // a shader is about to be generated: the persistent store (opt-in) is rewritten once the page settles
        }
        return found;
    }

    /// <summary>True if an artifact exists for the method + profile at the EMPTY spec (no counters).</summary>
    public static bool Contains(MethodInfo method, CapabilityProfile profile) =>
        Cache.ContainsKey(Key(KernelId(method), profile.ToCacheKeyString(), EmptySpecKey));

    /// <summary>
    /// True if an artifact exists for a raw (kernel id, profile key) at the EMPTY spec - used by the
    /// Layer 2 manifest loader to skip re-fetching an already-registered artifact. No counters.
    /// </summary>
    public static bool ContainsKey(string kernelId, string profileCacheKey) =>
        Cache.ContainsKey(Key(kernelId, profileCacheKey, EmptySpecKey));

    /// <summary><see cref="ContainsKey(string, string)"/> at a given specialization key (<see cref="SpecKey(in KernelSpecialization, bool)"/>).</summary>
    public static bool ContainsKey(string kernelId, string profileCacheKey, string specKey) =>
        Cache.ContainsKey(Key(kernelId, profileCacheKey, specKey));

    /// <summary>Remove all cached artifacts.</summary>
    public static void Clear()
    {
        Cache.Clear();
        EmbeddedShaderBundles.ForgetRegistrations();   // the next lookup registers a library's embedded shaders again
    }

    /// <summary>Reset the hit/miss counters.</summary>
    public static void ResetStats()
    {
        Interlocked.Exchange(ref _hits, 0);
        Interlocked.Exchange(ref _misses, 0);
        Interlocked.Exchange(ref _irSkippedHits, 0);
        Interlocked.Exchange(ref _staleRejected, 0);
    }

    /// <summary>
    /// When false (default true), <see cref="TryGet"/> always reports a miss - a kill switch so a
    /// consumer can force pure runtime generation (debugging, A/B, or to bypass a suspect artifact).
    /// </summary>
    public static bool Enabled { get; set; } = true;
}
