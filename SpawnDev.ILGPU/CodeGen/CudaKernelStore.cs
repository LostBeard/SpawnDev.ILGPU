using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU;

/// <summary>
/// Keeps the PTX of compiled CUDA kernels on disk, so the next start of a program loads them instead of compiling them from IL
/// again. OFF by default: set <see cref="Enabled"/> before the first kernel is loaded. Desktop only (a no-op in a browser, where
/// <see cref="PersistentShaderCache"/> does this for WebGPU).
/// </summary>
/// <remarks>
/// One file per kernel, in the user's local application data. A file is used only when everything the PTX depends on is the same
/// as when it was written, else the kernel is compiled as before and the file replaced:
/// <list type="bullet">
/// <item>the kernel and its launch kind, the specialization, and the build of every assembly its code comes from;</item>
/// <item>the values of the static fields its code reads (they are compiled in as constants);</item>
/// <item>the context's settings, the intrinsics registered on it (<c>EnableAlgorithms</c>), the PTX backend mode;</item>
/// <item>the GPU's architecture, the PTX version, and the CUDA toolkit's LibDevice when the context uses it.</item>
/// </list>
/// Not stored: kernels with a <see cref="SpecializedValue{T}"/> parameter, kernels emitted at run time under a name that is new in
/// every session, contexts that compile mutable static fields into their kernels, and contexts with kernel information enabled.
/// <para>The driver still turns the PTX into machine code; it keeps its own cache for that.</para>
/// </remarks>
public static class CudaKernelStore
{
    private static readonly KernelFiles s_files = new("cuda-kernels", "build-", ".ptxk", "SDPTX001");
    private static readonly Store s_store = new();
    private static string? s_buildName;

    /// <summary>Whether CUDA kernels are read from and written to the store. Default off. Affects kernels loaded from now on.</summary>
    public static bool Enabled
    {
        get => ReferenceEquals(PTXBackend.KernelStore, s_store);
        set
        {
            if (value && !OperatingSystem.IsBrowser()) PTXBackend.KernelStore = s_store;
            else if (Enabled) PTXBackend.KernelStore = null;
        }
    }

    /// <summary>The folder that holds the store: by default <c>SpawnDev.ILGPU/cuda-kernels</c> in the user's local application data.
    /// Each library build uses its own folder in it.</summary>
    public static string Directory
    {
        get => s_files.Directory;
        set => s_files.Directory = value;
    }

    /// <summary>The most bytes this build's kernels may take on disk; past it the ones unused for the longest time are deleted.</summary>
    public static long MaxBytes { get => s_files.MaxBytes; set => s_files.MaxBytes = value; }

    /// <summary>A folder of another library build that no program has written to for this long is deleted.</summary>
    public static TimeSpan OtherBuildsMaxAge { get => s_files.OtherGroupsMaxAge; set => s_files.OtherGroupsMaxAge = value; }

    /// <summary>Kernels taken from the store in this process.</summary>
    public static int Hits => s_files.Hits;
    /// <summary>Kernels looked up and compiled instead (nothing stored, or what was stored is out of date).</summary>
    public static int Misses => s_files.Misses;
    /// <summary>Kernels written in this process.</summary>
    public static int Saved => s_files.Saved;
    /// <summary>Reads and writes that failed (the kernel was compiled as without a store). See <see cref="LastFailure"/>.</summary>
    public static int Failures => s_files.Failures;
    /// <summary>What the last failure was, or why the last kernel was not stored.</summary>
    public static string? LastFailure => s_files.LastFailure;

    /// <summary>Waits until every kernel compiled so far is on disk (writes run on a background thread).</summary>
    public static Task FlushAsync() => s_files.FlushAsync();

    /// <summary>Deletes every stored kernel, of all library builds, after the writes in progress.</summary>
    public static Task ClearAsync() => s_files.ClearAsync();

    /// <summary>This library build's folder.</summary>
    internal static string BuildDirectory => s_files.GroupFolder(s_buildName ??= KernelFiles.ShortHash(
        typeof(global::ILGPU.Context).Assembly.ManifestModule.ModuleVersionId + "|" +
        typeof(CudaKernelStore).Assembly.ManifestModule.ModuleVersionId));

    /// <summary>The file a kernel of this key is kept in.</summary>
    internal static string FileOf(string key) => s_files.FileOf(BuildDirectory, key);

    // ---- the key ----

    /// <summary>The part of the key that is the same for every kernel of one backend.</summary>
    private sealed record BackendKey(string? Text);

    private static readonly ConditionalWeakTable<PTXBackend, BackendKey> s_backendKeys = new();

    /// <summary>
    /// All that decides the generated PTX apart from the code itself, or null when this kernel is not one to store. The code (every
    /// assembly's build, the static values) is checked against the file, not named in the key: a rebuilt kernel replaces its file.
    /// </summary>
    internal static string? KeyOf(PTXBackend backend, in EntryPointDescription entry, in KernelSpecialization specialization)
    {
        if (entry.MethodSource is not { } method || ShaderArtifactCache.UsesRuntimeValueSpecialization(method)) return null;
        var kernelId = ShaderArtifactCache.KernelId(method);
        if (!ShaderArtifactSerializer.IsExportable(kernelId)) return null;
        // the generator's one process-wide switch is read per kernel, the rest once per backend
        var shared = s_backendKeys.GetValue(backend, static b => new BackendKey(ComputeBackendKey(b))).Text;
        if (shared is null) return null;
        var assembly = method.Module.Assembly;
        return $"kernel={kernelId}\nfrom={(assembly.IsDynamic ? "" : assembly.GetName().Name)}\n" +
            $"index={entry.IndexType}\nspec={ShaderArtifactCache.SpecKey(specialization)}\n" +
            $"div={PTXCodeGenerator.ReduceDivisionByPowerOfTwo}\n{shared}";
    }

    private static string? ComputeBackendKey(PTXBackend backend)
    {
        var settings = new SortedSet<string>(StringComparer.Ordinal);
        CodegenSettingsKey.AddContextSettings(backend.Context, settings);
        foreach (var setting in settings)
            if (setting.StartsWith(CodegenSettingsKey.StaticFieldsPrefix, StringComparison.Ordinal)) return null;   // mutable statics
        return $"arch={backend.Architecture}\nptx={backend.InstructionSet}\nf16={backend.Capabilities.Float16Native}\n" +
            $"mode={backend.Context.Properties.GetPTXBackendMode()}\nsettings={string.Join(",", settings)}\n" +
            $"intrinsics={backend.IntrinsicsFingerprint}\nlibdevice={LibDeviceKey(backend)}\n";
    }

    private static string LibDeviceKey(PTXBackend backend)
    {
        if (backend.NvvmAPI is not { } nvvm) return "none";
        nvvm.GetVersion(out int major, out int minor);
        nvvm.GetIRVersion(out int majorIR, out int minorIR, out _, out _);
        return $"{major}.{minor},{majorIR}.{minorIR},{Convert.ToHexString(SHA256.HashData(nvvm.LibDeviceBytes))}";
    }

    // ---- the content of a file ----

    /// <summary>What one file holds.</summary>
    internal sealed record Entry(string Key, IReadOnlyList<SourceAssemblyStamp> Sources, string? StaticValues,
        int SharedStaticSize, bool SharedHasDynamic, string Ptx);

    internal static byte[] Write(Entry entry)
    {
        using var body = new MemoryStream();
        using (var w = new BinaryWriter(body, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(entry.Key);
            w.Write(entry.Sources.Count);
            foreach (var source in entry.Sources) { w.Write(source.Name); w.Write(source.Mvid.ToByteArray()); }
            w.Write(entry.StaticValues ?? "");
            w.Write(entry.SharedStaticSize);
            w.Write(entry.SharedHasDynamic);
            w.Write(entry.Ptx);
        }
        return s_files.Seal(body.GetBuffer().AsSpan(0, (int)body.Length));
    }

    /// <summary>Null for a file that is cut short, damaged, or of another layout.</summary>
    internal static Entry? Read(byte[] file)
    {
        if (s_files.Open(file) is not { } content) return null;
        using var r = new BinaryReader(content, Encoding.UTF8);
        var key = r.ReadString();
        var sources = new SourceAssemblyStamp[r.ReadInt32()];
        for (int i = 0; i < sources.Length; i++) sources[i] = new SourceAssemblyStamp(r.ReadString(), new Guid(r.ReadBytes(16)));
        var statics = r.ReadString();
        return new Entry(key, sources, statics.Length == 0 ? null : statics, r.ReadInt32(), r.ReadBoolean(), r.ReadString());
    }

    // ---- the store ----

    private sealed class Store : IPTXKernelStore
    {
        public bool TryLoad(PTXBackend backend, in EntryPointDescription entry, in KernelSpecialization specialization, out PTXStoredKernel kernel)
        {
            kernel = default;
            string? path = null;
            try
            {
                var key = KeyOf(backend, entry, specialization);
                if (key is null) return false;      // not one of ours: neither hit nor miss
                path = FileOf(key);
                if (File.Exists(path)
                    && Read(KernelFiles.ReadFile(path)) is { } stored
                    && stored.Key == key
                    && KernelSourceStamps.Match(stored.Sources)
                    && (stored.StaticValues is null || KernelSourceStamps.StaticValuesMatch(entry.MethodSource!, stored.StaticValues)))
                {
                    kernel = new PTXStoredKernel(stored.Ptx, new SharedMemorySpecification(stored.SharedStaticSize, stored.SharedHasDynamic));
                    s_files.CountHit();
                    s_files.MarkUsed(path);
                    return true;
                }
            }
            catch (Exception e) { s_files.NoteFailure($"reading {path}: {e.GetType().Name}: {e.Message}"); }
            s_files.CountMiss();
            return false;
        }

        public void Save(PTXBackend backend, in EntryPointDescription entry, in KernelSpecialization specialization, in PTXStoredKernel kernel)
        {
            try
            {
                var key = KeyOf(backend, entry, specialization);
                if (key is null) return;
                var method = entry.MethodSource!;
                var ptx = kernel.PTXAssembly;
                var shared = kernel.SharedMemory;
                s_files.Enqueue(() =>
                {
                    // the walk through the kernel's IL is the expensive part, so it runs here and not in the caller's compile
                    if (KernelSourceStamps.TryCompute(method, out var staticValues) is not { } sources)
                    {
                        s_files.LastFailure = $"not stored: {KernelSourceStamps.LastFailure}";
                        return;
                    }
                    s_files.WriteFile(FileOf(key), Write(new Entry(key, sources, staticValues, shared.StaticSize, shared.HasDynamicMemory, ptx)));
                    s_files.CountSaved();
                });
            }
            catch (Exception e) { s_files.NoteFailure($"saving: {e.GetType().Name}: {e.Message}"); }
        }
    }

    /// <summary>Tests: runs on the writing thread before each write.</summary>
    internal static Action? BeforeWrite { get => s_files.BeforeWrite; set => s_files.BeforeWrite = value; }

    /// <summary>Tests: set the counters back.</summary>
    internal static void ResetCounters() => s_files.ResetCounters();
}
