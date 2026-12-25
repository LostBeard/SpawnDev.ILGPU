using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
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
    /// <summary>WGSL / GLSL source (text backends). In a bundle that was read from an assembly it is unpacked when it is first asked for.</summary>
    public string? Source { get => PackedSource?.Value; set => PackedSource = value is null ? null : new(value); }
    /// <summary>Wasm binary. In a bundle that was read from an assembly it is unpacked when it is first asked for.</summary>
    public byte[]? Binary { get => PackedBinary?.Value; set => PackedBinary = value is null ? null : new(value); }

    [JsonIgnore] internal LazyShaderData<string>? PackedSource { get; set; }
    [JsonIgnore] internal LazyShaderData<byte[]>? PackedBinary { get; set; }
}

/// <summary>A shader's text or module that is read when it is first needed, and kept from then on.</summary>
internal sealed class LazyShaderData<T> : IEquatable<LazyShaderData<T>> where T : class
{
    Func<T>? _read;
    T? _value;
    public LazyShaderData(T value) => _value = value;
    public LazyShaderData(Func<T> read) => _read = read;
    /// <summary>True when the data is in memory already.</summary>
    public bool IsRead => System.Threading.Volatile.Read(ref _value) is not null;
    public T Value
    {
        get
        {
            if (System.Threading.Volatile.Read(ref _value) is { } value) return value;
            var read = System.Threading.Volatile.Read(ref _read);
            // two threads may both read it: they read the same bytes, and one result stays
            value = read is null ? _value! : System.Threading.Interlocked.CompareExchange(ref _value, read(), null) ?? _value!;
            _read = null;
            return value;
        }
    }
    // a ShaderArtifact is a record: two of them with the same text are equal, as with a plain property
    public bool Equals(LazyShaderData<T>? other) => ReferenceEquals(this, other) || (other is not null && EqualityComparer<T>.Default.Equals(Value, other.Value));
    public override bool Equals(object? obj) => Equals(obj as LazyShaderData<T>);
    public override int GetHashCode() => Value.GetHashCode();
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
    public const string ResourceName = "SpawnDev.ILGPU.PrecompiledShaders.bin";

    /// <summary>The resource of a library that was built before 5.4.98: the whole bundle as JSON.</summary>
    internal const string JsonResourceName = "SpawnDev.ILGPU.PrecompiledShaders.json";

    // The resource, little endian: the magic; int32 length of the index; int32 number of entries; for each entry four int32: the text's packed length and its length as
    // UTF-8, the module's packed length and its length (packed length -1: it has none); the index, a bundle as JSON without texts and modules; the texts and modules in the
    // order of the entries. The index, every text and every module are gzip streams of their own, so that one shader is read without the others. (No brotli: .NET has
    // none in a browser.) A library can ship many megabytes of shaders, of which a device uses a few: SpawnDev.Codecs 1.1.20 has 82 of 22 MB together, 2.5 MB packed.
    static ReadOnlySpan<byte> Magic => "SDSHADE1"u8;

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

    /// <summary>Serializes a bundle (build time): <see cref="Deserialize"/> reads it.</summary>
    public static byte[] Serialize(EmbeddedShaderBundle bundle)
    {
        var index = new EmbeddedShaderBundle { CodegenVersion = bundle.CodegenVersion };
        using var table = new MemoryStream();
        using var data = new MemoryStream();
        void Add(byte[]? bytes)
        {
            var packed = bytes is null ? null : Pack(bytes);
            WriteInt32(table, packed?.Length ?? -1);
            WriteInt32(table, bytes?.Length ?? 0);
            if (packed is not null) data.Write(packed);
        }
        foreach (var e in bundle.Entries)
        {
            index.Entries.Add(new EmbeddedShaderBundleEntry { Meta = e.Meta, Wildcards = e.Wildcards, SpecKey = e.SpecKey, EntryPointName = e.EntryPointName });
            Add(e.Source is { } source ? System.Text.Encoding.UTF8.GetBytes(source) : null);
            Add(e.Binary);
        }
        var packedIndex = Pack(JsonSerializer.SerializeToUtf8Bytes(index, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle));
        using var all = new MemoryStream();
        all.Write(Magic);
        WriteInt32(all, packedIndex.Length);
        WriteInt32(all, bundle.Entries.Count);
        table.WriteTo(all);
        all.Write(packedIndex);
        data.WriteTo(all);
        return all.ToArray();
    }

    /// <summary>Reads a bundle: of <see cref="Serialize"/>, or the JSON of a version before 5.4.98. Null when the bytes are not one.</summary>
    public static EmbeddedShaderBundle? Deserialize(Stream stream)
    {
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        var bytes = copy.ToArray();
        return Read(() => new MemoryStream(bytes, writable: false));
    }

    /// <summary>Reads a bundle's index. <paramref name="open"/> is called again when a text or a module is first asked for, so nothing of them is held until then.</summary>
    internal static EmbeddedShaderBundle? Read(Func<Stream?> open)
    {
        using var stream = open();
        if (stream is null) return null;
        try
        {
            Span<byte> magic = stackalloc byte[8];
            if (stream.ReadAtLeast(magic, magic.Length, throwOnEndOfStream: false) < magic.Length) return null;
            if (!magic.SequenceEqual(Magic))
            {
                stream.Position = 0;
                return JsonSerializer.Deserialize(stream, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle);
            }
            int indexLength = ReadInt32(stream), count = ReadInt32(stream);
            long at = magic.Length + 8 + count * 16L;   // where the index starts
            if (indexLength <= 0 || count < 0 || at + indexLength > stream.Length) return null;
            var lengths = new int[count * 4];
            for (int i = 0; i < lengths.Length; i++) lengths[i] = ReadInt32(stream);
            EmbeddedShaderBundle? bundle;
            using (var index = new GZipStream(new MemoryStream(ReadBytes(stream, indexLength)), CompressionMode.Decompress))
                bundle = JsonSerializer.Deserialize(index, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle);
            if (bundle is null || bundle.Entries.Count != count) return null;
            at += indexLength;
            Func<byte[]>? Next(int packedLength, int length)
            {
                if (packedLength < 0) return null;
                long start = at;
                at += packedLength;
                return () => Unpack(open, start, packedLength, length);
            }
            for (int i = 0; i < count; i++)
            {
                if (Next(lengths[i * 4], lengths[i * 4 + 1]) is { } text) bundle.Entries[i].PackedSource = new(() => System.Text.Encoding.UTF8.GetString(text()));
                if (Next(lengths[i * 4 + 2], lengths[i * 4 + 3]) is { } module) bundle.Entries[i].PackedBinary = new(module);
            }
            return at == stream.Length ? bundle : null;
        }
        catch (Exception e) when (e is JsonException or InvalidDataException or EndOfStreamException) { return null; }
    }

    static byte[] Pack(byte[] bytes)
    {
        using var packed = new MemoryStream();
        using (var gzip = new GZipStream(packed, CompressionLevel.SmallestSize)) gzip.Write(bytes);
        return packed.ToArray();
    }

    static byte[] Unpack(Func<Stream?> open, long start, int packedLength, int length)
    {
        using var stream = open() ?? throw new InvalidDataException("the embedded shaders are gone");
        stream.Position = start;
        // only this shader's bytes: a GZipStream would go on with the next one
        using var gzip = new GZipStream(new MemoryStream(ReadBytes(stream, packedLength)), CompressionMode.Decompress);
        var bytes = new byte[length];
        gzip.ReadExactly(bytes);
        if (gzip.ReadByte() >= 0) throw new InvalidDataException("an embedded shader is longer than its index says");   // reading the end also checks the checksum
        return bytes;
    }

    static byte[] ReadBytes(Stream stream, int length)
    {
        var bytes = new byte[length];
        stream.ReadExactly(bytes);
        return bytes;
    }

    static int ReadInt32(Stream stream)
    {
        Span<byte> bytes = stackalloc byte[4];
        stream.ReadExactly(bytes);
        return System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(bytes);
    }

    static void WriteInt32(Stream stream, int value)
    {
        Span<byte> bytes = stackalloc byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
        stream.Write(bytes);
    }

    /// <summary>The bundle embedded in <paramref name="assembly"/>, or null (none, unreadable, or another codegen version).</summary>
    public static EmbeddedShaderBundle? Get(Assembly assembly) => s_bundles.GetOrAdd(assembly ?? throw new ArgumentNullException(nameof(assembly)), static a =>
    {
        if (a.IsDynamic) return null;
        var bundle = Read(() => a.GetManifestResourceStream(ResourceName)) ?? Read(() => a.GetManifestResourceStream(JsonResourceName));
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
                // not e.Source: a text is unpacked when its kernel is compiled
                var artifact = ShaderArtifactSerializer.ToArtifact(meta, null, null) with
                {
                    PackedSource = Enum.Parse<AcceleratorType>(meta.Backend) == AcceleratorType.Wasm ? null : e.PackedSource,
                    PackedBinary = e.PackedBinary,
                };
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
