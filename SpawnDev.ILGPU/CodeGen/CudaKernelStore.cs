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
    private const string FileExtension = ".ptxk";
    private const string BuildPrefix = "build-";
    private static readonly byte[] s_magic = "SDPTX001"u8.ToArray();   // raise the number when the layout changes
    private const int HashBytes = 32;

    private static readonly Store s_store = new();
    private static readonly object s_sync = new();
    private static Task s_writes = Task.CompletedTask;
    private static string? s_directory;
    private static string? s_buildName;
    private static bool s_exitHooked;
    private static int s_hits, s_misses, s_saved, s_failures;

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
        get => s_directory ??= Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.DoNotVerify),
            "SpawnDev.ILGPU", "cuda-kernels");
        set => s_directory = Path.GetFullPath(value ?? throw new ArgumentNullException(nameof(value)));
    }

    /// <summary>The most bytes this build's kernels may take on disk; past it the ones unused for the longest time are deleted.</summary>
    public static long MaxBytes { get; set; } = 512L * 1024 * 1024;

    /// <summary>A folder of another library build that no program has written to for this long is deleted.</summary>
    public static TimeSpan OtherBuildsMaxAge { get; set; } = TimeSpan.FromDays(30);

    /// <summary>Kernels taken from the store in this process.</summary>
    public static int Hits => Volatile.Read(ref s_hits);
    /// <summary>Kernels looked up and compiled instead (nothing stored, or what was stored is out of date).</summary>
    public static int Misses => Volatile.Read(ref s_misses);
    /// <summary>Kernels written in this process.</summary>
    public static int Saved => Volatile.Read(ref s_saved);
    /// <summary>Reads and writes that failed (the kernel was compiled as without a store). See <see cref="LastFailure"/>.</summary>
    public static int Failures => Volatile.Read(ref s_failures);
    /// <summary>What the last failure was, or why the last kernel was not stored.</summary>
    public static string? LastFailure { get; private set; }

    /// <summary>Waits until every kernel compiled so far is on disk (writes run on a background thread).</summary>
    public static Task FlushAsync() { lock (s_sync) return s_writes; }

    /// <summary>Deletes every stored kernel, of all library builds, after the writes in progress.</summary>
    public static async Task ClearAsync()
    {
        await FlushAsync().ConfigureAwait(false);
        foreach (var folder in BuildFolders()) DeleteBuildFolder(folder);
    }

    /// <summary>This library build's folder.</summary>
    internal static string BuildDirectory => Path.Combine(Directory, s_buildName ??= BuildPrefix + ShortHash(
        typeof(global::ILGPU.Context).Assembly.ManifestModule.ModuleVersionId + "|" +
        typeof(CudaKernelStore).Assembly.ManifestModule.ModuleVersionId));

    /// <summary>The file a kernel of this key is kept in.</summary>
    internal static string FileOf(string key) => Path.Combine(BuildDirectory, ShortHash(key) + FileExtension);

    private static string ShortHash(string text) =>
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)), 0, 16).ToLowerInvariant();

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

    // ---- the file: magic, SHA-256 of the rest, then the rest (BinaryWriter) ----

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
        var content = body.GetBuffer().AsSpan(0, (int)body.Length);
        var file = new byte[s_magic.Length + HashBytes + content.Length];
        s_magic.CopyTo(file, 0);
        SHA256.HashData(content, file.AsSpan(s_magic.Length, HashBytes));
        content.CopyTo(file.AsSpan(s_magic.Length + HashBytes));
        return file;
    }

    /// <summary>Null for a file that is cut short, damaged, or of another layout.</summary>
    internal static Entry? Read(byte[] file)
    {
        int start = s_magic.Length + HashBytes;
        if (file.Length < start || !file.AsSpan(0, s_magic.Length).SequenceEqual(s_magic)) return null;
        if (!SHA256.HashData(file.AsSpan(start)).AsSpan().SequenceEqual(file.AsSpan(s_magic.Length, HashBytes))) return null;
        using var r = new BinaryReader(new MemoryStream(file, start, file.Length - start, writable: false), Encoding.UTF8);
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
                    && Read(ReadFile(path)) is { } stored
                    && stored.Key == key
                    && KernelSourceStamps.Match(stored.Sources)
                    && (stored.StaticValues is null || KernelSourceStamps.StaticValuesMatch(entry.MethodSource!, stored.StaticValues)))
                {
                    kernel = new PTXStoredKernel(stored.Ptx, new SharedMemorySpecification(stored.SharedStaticSize, stored.SharedHasDynamic));
                    Interlocked.Increment(ref s_hits);
                    MarkUsed(path);
                    return true;
                }
            }
            catch (Exception e) { NoteFailure($"reading {path}: {e.GetType().Name}: {e.Message}"); }
            Interlocked.Increment(ref s_misses);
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
                Enqueue(() =>
                {
                    // the walk through the kernel's IL is the expensive part, so it runs here and not in the caller's compile
                    if (KernelSourceStamps.TryCompute(method, out var staticValues) is not { } sources)
                    {
                        LastFailure = $"not stored: {KernelSourceStamps.LastFailure}";
                        return;
                    }
                    WriteFile(FileOf(key), Write(new Entry(key, sources, staticValues, shared.StaticSize, shared.HasDynamicMemory, ptx)));
                    Interlocked.Increment(ref s_saved);
                });
            }
            catch (Exception e) { NoteFailure($"saving: {e.GetType().Name}: {e.Message}"); }
        }
    }

    private static void NoteFailure(string what)
    {
        LastFailure = what;
        Interlocked.Increment(ref s_failures);
    }

    /// <summary>Runs the action after all earlier ones, one at a time, off the caller's thread.</summary>
    private static void Enqueue(Action action)
    {
        lock (s_sync)
        {
            if (!s_exitHooked)
            {
                s_exitHooked = true;
                // a short program ends right after its last kernel: give the writes a moment, never hold the exit up for long
                AppDomain.CurrentDomain.ProcessExit += static (_, _) => { try { FlushAsync().Wait(2000); } catch { } };
                s_writes = s_writes.ContinueWith(static _ => RemoveOldBuilds(), TaskScheduler.Default);
            }
            s_writes = s_writes.ContinueWith(_ =>
            {
                try { BeforeWrite?.Invoke(); action(); }
                catch (Exception e) { NoteFailure($"writing: {e.GetType().Name}: {e.Message}"); }
            }, TaskScheduler.Default);
        }
    }

    /// <summary>Reads a file in a way that lets another process replace it meanwhile.</summary>
    private static byte[] ReadFile(string path)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var content = new byte[file.Length];
        file.ReadExactly(content);
        return content;
    }

    /// <summary>Another process may read the file at any time: write beside it, then replace it in one step.</summary>
    private static void WriteFile(string path, byte[] content)
    {
        var folder = Path.GetDirectoryName(path)!;
        System.IO.Directory.CreateDirectory(folder);
        var temporary = Path.Combine(folder, Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            File.WriteAllBytes(temporary, content);
            File.Move(temporary, path, overwrite: true);
        }
        catch
        {
            try { File.Delete(temporary); } catch { /* reported by the caller through the first error */ }
            throw;
        }
        Trim(folder, content.Length);
    }

    private static long s_knownBytes = -1;

    /// <summary>Counts what this process wrote; at the limit it measures the folder and deletes the longest unused files down to 80 %.</summary>
    private static void Trim(string folder, int added)
    {
        s_knownBytes = s_knownBytes < 0 ? Measure(folder) : s_knownBytes + added;
        if (s_knownBytes <= MaxBytes) return;
        var files = new List<FileInfo>(new DirectoryInfo(folder).EnumerateFiles("*" + FileExtension));
        files.Sort(static (a, b) => a.LastWriteTimeUtc.CompareTo(b.LastWriteTimeUtc));
        long total = 0;
        foreach (var file in files) total += file.Length;
        foreach (var file in files)
        {
            if (total <= MaxBytes / 5 * 4) break;
            try { long length = file.Length; file.Delete(); total -= length; } catch (IOException) { /* in use: next time */ }
        }
        s_knownBytes = total;
    }

    private static long Measure(string folder)
    {
        long total = 0;
        foreach (var file in new DirectoryInfo(folder).EnumerateFiles("*" + FileExtension)) total += file.Length;
        return total;
    }

    /// <summary>The file time is the last use, to the day: a write per kernel and start would cost more than it tells.</summary>
    private static void MarkUsed(string path)
    {
        if (DateTime.UtcNow - File.GetLastWriteTimeUtc(path) < TimeSpan.FromDays(1)) return;
        Enqueue(() => File.SetLastWriteTimeUtc(path, DateTime.UtcNow));
    }

    private static IEnumerable<string> BuildFolders() =>
        System.IO.Directory.Exists(Directory) ? System.IO.Directory.GetDirectories(Directory, BuildPrefix + "*") : [];

    /// <summary>A library update leaves its predecessor's folder behind: delete those nobody has used for a long time.</summary>
    private static void RemoveOldBuilds()
    {
        try
        {
            foreach (var folder in BuildFolders())
            {
                if (string.Equals(folder, BuildDirectory, StringComparison.OrdinalIgnoreCase)) continue;
                var newest = System.IO.Directory.GetLastWriteTimeUtc(folder);
                foreach (var file in new DirectoryInfo(folder).EnumerateFiles())
                    if (file.LastWriteTimeUtc > newest) newest = file.LastWriteTimeUtc;
                if (DateTime.UtcNow - newest > OtherBuildsMaxAge) DeleteBuildFolder(folder);
            }
        }
        catch (Exception e) { NoteFailure($"removing old builds: {e.GetType().Name}: {e.Message}"); }
    }

    /// <summary>Deletes only the files this class writes, then the folder if nothing else is in it.</summary>
    private static void DeleteBuildFolder(string folder)
    {
        foreach (var pattern in new[] { "*" + FileExtension, "*.tmp" })
            foreach (var file in System.IO.Directory.GetFiles(folder, pattern))
                try { File.Delete(file); } catch (IOException) { /* another process reads it */ } catch (UnauthorizedAccessException) { }
        try { System.IO.Directory.Delete(folder, recursive: false); } catch (IOException) { /* not empty */ }
        s_knownBytes = -1;
    }

    /// <summary>Tests: runs on the writing thread before each write.</summary>
    internal static Action? BeforeWrite;

    /// <summary>Tests: set the counters back.</summary>
    internal static void ResetCounters() { s_hits = s_misses = s_saved = s_failures = 0; LastFailure = null; }
}
