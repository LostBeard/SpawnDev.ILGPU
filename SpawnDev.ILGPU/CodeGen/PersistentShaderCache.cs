using System;
using System.IO;
using System.Reflection;
using System.Runtime.Versioning;
using System.Text;
using System.Threading.Tasks;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU;

/// <summary>
/// Keeps the WebGPU shaders one page visit generated for the next visit, in the browser's origin private file system (OPFS). Opt-in:
/// set <see cref="Enabled"/> before creating the WebGPU accelerator. Translating a kernel from .NET IL to WGSL runs in the page's .NET
/// and is most of a cold start; a kernel loaded from the store skips it (and ILGPU's IR). One store serves every library on the page
/// (an app that loads Codecs, ML and its own kernels keeps them all in one file).
/// </summary>
/// <remarks>
/// <para><b>When it runs.</b> <c>WebGPUAccelerator.CreateAsync</c> imports the stored file once per page (later accelerators await
/// the same import) before it returns, so no kernel of the caller loads ahead of it. After that, whenever ILGPU generates a shader
/// the store lacks, the store is rewritten in the background once no new shader has appeared for <see cref="ExportQuietMs"/>
/// (<see cref="FirstExportQuietMs"/> for a page's first export: a tab may close soon after its first result). An app that enables the
/// store after its accelerator exists calls <see cref="ImportOnceAsync"/> itself before loading kernels.</para>
/// <para><b>Staleness.</b> The file is named by a hash of the SpawnDev.ILGPU build and the entry assembly's NAME: another ILGPU
/// build starts a fresh file, and so does another app on the same origin (one OPFS serves every app of an origin, e.g. a GitHub
/// Pages user site); files under other names are deleted at the next export. A new deploy of the same app keeps its store (5.4.71;
/// the name used to include the app's build id, so every deploy started every visitor cold - Lore, SpawnGen). Inside the file every
/// shader records the build ids of the assemblies its kernel was generated from (the kernel's, every method in its call closure,
/// the generic arguments', SpawnDev.ILGPU's): a kernel whose code changed is generated again instead of loading its old shader
/// (<see cref="ShaderArtifactCache.StaleRejected"/>), and a shader that <see cref="MaxUnusedVisits"/> visits in a row did not use
/// (a kernel the app no longer has) is left out of the next export. Docs/precompiled-shaders.md.</para>
/// <para><b>Memory.</b> The file is streamed both ways in chunks of <see cref="ChunkBytes"/>: the import parses it as it is read
/// out of OPFS and the export writes the JSON to OPFS as it is produced, so the file is never held whole in the .NET heap (only
/// the shader texts themselves live there, as they do for every generated kernel).</para>
/// <para>Browser WebGPU only; a no-op on the desktop. What is exported is <see cref="ShaderArtifactSerializer.ExportCacheTo"/>: static
/// kernels and <c>DelegateSpecialization</c> kernels (a lambda with captured values has a new identity every session).</para>
/// </remarks>
public static class PersistentShaderCache
{
    private static volatile bool s_enabled;

    /// <summary>Off by default. On: the stored shaders are imported when a WebGPU accelerator is created, and new ones are stored in the
    /// background. Set it before creating the accelerator (or call <see cref="ImportOnceAsync"/> before loading kernels).</summary>
    public static bool Enabled { get => s_enabled; set => s_enabled = value; }

    /// <summary>The OPFS directory the store lives in.</summary>
    public const string DirectoryName = "spawndev-ilgpu-shaders";

    /// <summary>Kernels the last import registered (0: nothing stored, another build's file, or not imported).</summary>
    public static int LastImported { get; private set; }

    /// <summary>The last import's file size in bytes and its time (read + parse + register), 0 before one.</summary>
    public static long LastImportBytes { get; private set; }

    /// <inheritdoc cref="LastImportBytes"/>
    public static double LastImportMs { get; private set; }

    /// <summary>The last export's size in bytes (0: none yet).</summary>
    public static int LastExportBytes { get; private set; }

    /// <summary>How long no new shader must appear before the store is rewritten: a page that keeps compiling exports once it settles,
    /// not after every kernel (an export writes the whole set).</summary>
    public static int ExportQuietMs { get; set; } = 3000;

    /// <summary>The quiet period before a page's FIRST export: short, because a tab may close soon after its first result and a closing
    /// page cannot finish an asynchronous OPFS write.</summary>
    public static int FirstExportQuietMs { get; set; } = 250;

    /// <summary>The largest store written; a larger export is skipped and logged (the import time grows with the size: measured in
    /// SpawnDev.ILGPU.ML, 14.5 MB / 341 kernels imported in 650 ms on an RTX 2060, against ~35 ms a kernel to generate).</summary>
    public static int MaxBytes { get; set; } = 32 * 1024 * 1024;

    /// <summary>The size of each read from and write to OPFS (each crosses between JS and .NET once). Few large pieces: reading a
    /// store in the parser's own small pieces cost several times the import (measured in SpawnDev.ILGPU.ML, 2026-11-26).</summary>
    public const int ChunkBytes = 1 << 20;

    private static Task? s_import;
    private static Task? s_export;
    private static long s_exportedAtMisses = -1;
    private static bool s_exportedThisPage;
    private static int s_bytesPerKernel = 29 * 1024;
    private static string? s_key;

    /// <summary>The store's file name: a hash of the SpawnDev.ILGPU build and the entry assembly's name (see the remarks).</summary>
    public static string Key => s_key ??= ComputeKey();

    /// <summary>A stored shader that this many visits in a row ended without using is left out of the next export (a kernel the
    /// app no longer has would otherwise stay in the store for good). Default 10.</summary>
    public static int MaxUnusedVisits { get; set; } = 10;

    private static string ComputeKey()
    {
        var sb = new StringBuilder(ShaderArtifactSerializer.LibraryVersion);
        sb.Append('|').Append(Assembly.GetEntryAssembly()?.GetName().Name ?? "-");
        uint h = 2166136261u;
        foreach (char c in sb.ToString()) { h ^= c; h *= 16777619u; }
        return $"shaders-{h:x8}.json";
    }

    /// <summary>Imports the stored shaders once per page (later calls return the same task). A failure is logged and ignored: the
    /// shaders are then generated as before. A no-op when <see cref="Enabled"/> is off or outside the browser.</summary>
    public static Task ImportOnceAsync() => s_enabled && OperatingSystem.IsBrowser() ? s_import ??= ImportAsync() : Task.CompletedTask;

    [SupportedOSPlatform("browser")]
    private static async Task ImportAsync()
    {
        try
        {
            using var dir = await OpenDirectoryAsync().ConfigureAwait(false);
            if (dir == null) return;
            FileSystemFileHandle handle;
            try { handle = await dir.GetFileHandle(Key).ConfigureAwait(false); }
            catch { return; }   // nothing stored for this build yet
            var sw = System.Diagnostics.Stopwatch.StartNew();
            long size;
            using (handle)
            {
                // parsed as it is read: ChunkBytes at a time out of the OPFS file, never the whole file in the .NET heap
                var file = await handle.GetFile().ConfigureAwait(false);
                using var source = new BlobStream(file);   // owns the File
                size = source.Length;
                using var chunks = new BufferedStream(source, ChunkBytes);
                LastImported = await ShaderArtifactSerializer.ImportCacheFromAsync(chunks).ConfigureAwait(false);
            }
            LastImportBytes = size;
            LastImportMs = sw.Elapsed.TotalMilliseconds;
            Console.WriteLine($"[PersistentShaderCache] imported {LastImported} kernels ({size / 1024} KB) in {LastImportMs:F0} ms");
        }
        catch (Exception e) { Console.WriteLine($"[PersistentShaderCache] import failed, shaders will be generated: {e.GetType().Name}: {e.Message}"); }
        finally
        {
            // what is stored is what the page has now: export again only when it generates more
            s_exportedAtMisses = ShaderArtifactCache.Misses;
        }
    }

    /// <summary>Called by <see cref="ShaderArtifactCache"/> on a miss (a shader about to be generated). Cheap when the store is off.</summary>
    internal static void NoteMiss()
    {
        if (!s_enabled || !OperatingSystem.IsBrowser()) return;
        if (s_export is { IsCompleted: false }) return;   // a pending export re-checks the count when its quiet period ends
        s_export = ExportWhenQuietAsync();
    }

    [SupportedOSPlatform("browser")]
    private static async Task ExportWhenQuietAsync()
    {
        try
        {
            // never write before this page's import is in the cache: that export would hold fewer kernels than the file it replaces
            if (s_import != null) await s_import.ConfigureAwait(false);
            long seen;
            do { seen = ShaderArtifactCache.Misses; await Task.Delay(s_exportedThisPage ? ExportQuietMs : FirstExportQuietMs).ConfigureAwait(false); }
            while (ShaderArtifactCache.Misses != seen);
            if (seen == s_exportedAtMisses) return;
            s_exportedAtMisses = seen;
            // estimate first and build nothing MaxBytes would reject
            long estimate = (long)ShaderArtifactCache.Count * s_bytesPerKernel;
            if (estimate > MaxBytes)
            {
                Console.WriteLine($"[PersistentShaderCache] ~{estimate / 1024} KB of shaders ({ShaderArtifactCache.Count} kernels) exceeds MaxBytes ({MaxBytes / 1024} KB): not stored");
                return;
            }
            using var dir = await OpenDirectoryAsync().ConfigureAwait(false);
            if (dir == null) return;
            int kernels = ShaderArtifactCache.Count;
            long length;
            using (var handle = await dir.GetFileHandle(Key, create: true).ConfigureAwait(false))
            {
                // written as it is produced, ChunkBytes at a time, into OPFS's swap file: the export is never whole in the .NET heap.
                // CloseAsync commits (replaces the stored file in one step); AbortAsync discards the write and keeps the old file,
                // and so does a page closed mid-write.
                var target = await FileSystemHandleWritableStream.Create(handle).ConfigureAwait(false);
                bool committed = false;
                try
                {
                    var chunks = new BufferedStream(target, ChunkBytes);
                    await ShaderArtifactSerializer.ExportCacheToAsync(chunks, MaxUnusedVisits).ConfigureAwait(false);
                    await chunks.FlushAsync().ConfigureAwait(false);
                    length = target.Length;
                    if (length > MaxBytes)
                    {
                        Console.WriteLine($"[PersistentShaderCache] {length / 1024} KB of shaders exceeds MaxBytes ({MaxBytes / 1024} KB): not stored");
                        return;
                    }
                    await target.CloseAsync().ConfigureAwait(false);
                    committed = true;
                }
                finally
                {
                    if (!committed) await target.AbortAsync().ConfigureAwait(false);
                    target.Dispose();
                }
            }
            if (kernels > 0) s_bytesPerKernel = (int)Math.Max(1, length / kernels);
            LastExportBytes = (int)length;
            s_exportedThisPage = true;
            // files of other builds can never be imported again (their name no longer matches): remove them
            foreach (var name in await dir.KeysList().ConfigureAwait(false))
                if (name != Key) { try { await dir.RemoveEntry(name).ConfigureAwait(false); } catch { /* in use by another tab */ } }
        }
        catch (Exception e) { Console.WriteLine($"[PersistentShaderCache] export failed: {e.GetType().Name}: {e.Message}"); }
    }

    /// <summary>Waits for a background export in progress, quiet period included (tests, or a page about to close).</summary>
    public static Task FlushAsync() => s_export ?? Task.CompletedTask;

    /// <summary>Deletes every stored shader file (all builds' names) and forgets this page's import.</summary>
    public static async Task ClearAsync()
    {
        if (OperatingSystem.IsBrowser())
        {
            using var dir = await OpenDirectoryAsync().ConfigureAwait(false);
            if (dir != null)
                foreach (var name in await dir.KeysList().ConfigureAwait(false))
                    try { await dir.RemoveEntry(name).ConfigureAwait(false); } catch { /* in use by another tab */ }
        }
        ResetForTest();
    }

    /// <summary>Tests: forget this page's import and export state (the stored file is kept), so the next <see cref="ImportOnceAsync"/>
    /// reads the stored file again as a new visit would. Pair it with <see cref="ShaderArtifactCache.Clear"/> to simulate a return visit.</summary>
    public static void ResetForTest()
    {
        s_import = null; s_export = null; s_exportedAtMisses = -1; s_exportedThisPage = false;
        LastImported = 0; LastImportBytes = 0; LastImportMs = 0;
    }

    /// <summary>The store's directory (created when missing), or null when OPFS is unavailable (an insecure context, an old browser).</summary>
    [SupportedOSPlatform("browser")]
    private static async Task<FileSystemDirectoryHandle?> OpenDirectoryAsync()
    {
        try
        {
            using var navigator = SpawnJSRuntime.Instance.Get<Navigator>("navigator");
            using var storage = navigator.Storage;
            using var root = await storage.GetDirectory().ConfigureAwait(false);
            return await root.GetDirectoryHandle(DirectoryName, create: true).ConfigureAwait(false);
        }
        catch { return null; }
    }
}
